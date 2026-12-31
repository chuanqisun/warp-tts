// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/worker`: Off-Main-Thread Dedicated Web Worker Synthesizer.
// Implements `SpeechSynthesizer` symmetrically with `Synthesizer`.

import { SynthesisSession, makeSynthesizeResult, splitLongText, streamText } from "./session.js";
import {
  DEFAULT_SEED,
  TTS_SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type ResolvedBackend,
  type SpeechWord,
  type StreamOptions,
  type SynthesisSessionOptions,
  type SynthesizeOptions,
  type SynthesizeResult,
  type TextInput,
  type UnitSynthesizer,
} from "./types.js";
import { nowMs, resolveUrlString } from "./wasm-core.js";
import type { WorkerRequest, WorkerResponse } from "./worker.js";

export interface WorkerSynthesizerOptions {
  /** Which WASM backend to load in the worker. Defaults to `'auto'`. */
  backend?: BackendKind;
  /** Optional base directory URL containing the compiled `dist-wasm/*.wasm` binaries. */
  wasmBaseUrl?: string | URL;
  /** Pre-created `Worker` or factory (e.g. `() => new TtsWorker()` from `warp-tts/worker-host?worker`). */
  worker?: Worker | (() => Worker);
}

interface PendingJob {
  chunks: AudioChunk[];
  done: boolean;
  error: Error | null;
  notify: (() => void) | null;
}

function wakeJob(job: PendingJob, error?: Error): void {
  if (error) job.error = error;
  const notify = job.notify;
  job.notify = null;
  notify?.();
}

function resolveWorker(opt?: Worker | (() => Worker)): { worker: Worker; blobUrl: string | null } {
  if (opt) return { worker: typeof opt === "function" ? opt() : opt, blobUrl: null };
  const raw = new URL(/* @vite-ignore */ "./worker.js", import.meta.url);
  const url = raw.hostname === "esm.sh" ? new URL(/* @vite-ignore */ "./worker-host.mjs", import.meta.url) : raw;
  try {
    return { worker: new Worker(url, { type: "module" }), blobUrl: null };
  } catch {
    const blobUrl = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "application/javascript" }));
    return { worker: new Worker(blobUrl, { type: "module" }), blobUrl };
  }
}

/** Off-main-thread speech synthesizer communicating with `warp-tts/worker-host` over zero-copy transfers. */
export class WorkerSynthesizer implements UnitSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  readonly sampleRate = TTS_SAMPLE_RATE;

  private readonly worker: Worker;
  private readonly blobUrl: string | null;
  private readonly jobs = new Map<number, PendingJob>();
  private readonly encoder = new TextEncoder();
  private nextJobId = 1;
  private disposed = false;

  private constructor(worker: Worker, blobUrl: string | null, backend: ResolvedBackend, initMs: number) {
    this.worker = worker;
    this.blobUrl = blobUrl;
    this.backend = backend;
    this.initMs = initMs;
    this.worker.addEventListener("message", this.handleMessage);
    this.worker.addEventListener("error", this.handleError);
  }

  /** Spawn a dedicated module Worker and initialize the selected WASM backend inside it. */
  static async create(options: WorkerSynthesizerOptions = {}): Promise<WorkerSynthesizer> {
    const { worker, blobUrl } = resolveWorker(options.worker);
    const wasmBaseUrl = resolveUrlString(options.wasmBaseUrl);

    try {
      const ready = await new Promise<{ backend: ResolvedBackend; initMs: number }>((resolve, reject) => {
        const cleanup = () => {
          worker.removeEventListener("message", onMsg);
          worker.removeEventListener("error", onErr);
        };
        const onMsg = (ev: MessageEvent<WorkerResponse>) => {
          const d = ev.data;
          if (d.type === "ready" && d.id === 1) {
            cleanup();
            resolve({ backend: d.backend, initMs: d.initMs });
          } else if (d.type === "error" && d.id === 1) {
            cleanup();
            reject(new Error(d.message));
          }
        };
        const onErr = (err: ErrorEvent) => {
          cleanup();
          reject(new Error(err.message || "warp-tts worker failed to initialize"));
        };
        worker.addEventListener("message", onMsg);
        worker.addEventListener("error", onErr);
        worker.postMessage({ type: "init", id: 1, backend: options.backend, wasmBaseUrl } satisfies WorkerRequest);
      });

      return new WorkerSynthesizer(worker, blobUrl, ready.backend, ready.initMs);
    } catch (err) {
      worker.terminate();
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      throw err;
    }
  }

  private readonly handleMessage = (event: MessageEvent<WorkerResponse>): void => {
    const msg = event.data;
    if (!msg || typeof msg !== "object") return;
    const job = "jobId" in msg && msg.jobId !== undefined ? this.jobs.get(msg.jobId) : undefined;
    if (!job) return;
    if (msg.type === "chunk") job.chunks.push(msg.chunk);
    else if (msg.type === "done") job.done = true;
    else if (msg.type === "error") {
      job.done = true;
      return wakeJob(job, new Error(msg.message));
    }
    wakeJob(job);
  };

  private readonly handleError = (err: ErrorEvent): void => {
    const error = new Error(err.message || "warp-tts worker crashed");
    for (const job of this.jobs.values()) {
      job.done = true;
      wakeJob(job, error);
    }
    this.jobs.clear();
  };

  cancel(): void {
    if (this.disposed) return;
    this.worker.postMessage({ type: "cancel" } satisfies WorkerRequest);
    for (const job of this.jobs.values()) {
      job.done = true;
      wakeJob(job);
    }
    this.jobs.clear();
  }

  async synthesize(text: string, options: SynthesizeOptions = {}): Promise<SynthesizeResult> {
    const trimmed = text.trim();
    const t0 = nowMs();
    const f32Parts: Float32Array[] = [];
    const i16Parts: Int16Array[] = [];
    const timings: SpeechWord[] = [];
    let totalSamples = 0;

    if (trimmed && !options.signal?.aborted) {
      const baseSeed = (options.seed ?? DEFAULT_SEED) >>> 0;
      const invMs = 1000 / TTS_SAMPLE_RATE;
      let seq = 0;
      for (const seg of splitLongText(trimmed)) {
        if (options.signal?.aborted) break;
        const sampleBase = totalSamples;
        let segTimings: SpeechWord[] = [];
        for await (const chunk of this._streamUnit(seg.text, { seed: (baseSeed + seq++) >>> 0, signal: options.signal })) {
          if (chunk.pcm.length > 0) {
            f32Parts.push(chunk.pcm);
            i16Parts.push(chunk.pcm16);
            totalSamples += chunk.pcm.length;
          }
          if (chunk.timings?.length) segTimings = chunk.timings;
        }
        if (segTimings.length > 0) {
          const byteOff = seg.charOffset === 0 ? 0 : this.encoder.encode(trimmed.slice(0, seg.charOffset)).length;
          for (const t of segTimings) {
            const s0 = sampleBase + t.startSample;
            const s1 = sampleBase + t.endSample;
            timings.push({
              text: t.text,
              byteStart: byteOff + t.byteStart,
              byteEnd: byteOff + t.byteEnd,
              charStart: seg.charOffset + t.charStart,
              charEnd: seg.charOffset + t.charEnd,
              startSample: s0,
              endSample: s1,
              startMs: s0 * invMs,
              endMs: s1 * invMs,
            });
          }
        }
      }
    }

    const pcm = new Float32Array(totalSamples);
    const pcm16 = new Int16Array(totalSamples);
    for (let i = 0, off = 0; i < f32Parts.length; off += f32Parts[i++].length) {
      pcm.set(f32Parts[i], off);
      pcm16.set(i16Parts[i], off);
    }
    return makeSynthesizeResult(pcm, pcm16, timings, nowMs() - t0);
  }

  stream(input: TextInput, options?: StreamOptions): AsyncGenerator<AudioChunk, void, void> {
    return streamText(this, input, options);
  }

  createSession(options?: SynthesisSessionOptions): SynthesisSession {
    return new SynthesisSession(this, options);
  }

  /** @internal Single-utterance tile stream over Worker IPC. */
  async *_streamUnit(text: string, options: SynthesizeOptions = {}): AsyncGenerator<AudioChunk, void, void> {
    const trimmed = text.trim();
    const signal = options.signal;
    if (this.disposed || !trimmed || signal?.aborted) return;

    const jobId = this.nextJobId++;
    const job: PendingJob = { chunks: [], done: false, error: null, notify: null };
    this.jobs.set(jobId, job);

    const onAbort = () => {
      this.worker.postMessage({ type: "cancel", jobId } satisfies WorkerRequest);
      job.done = true;
      wakeJob(job);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    this.worker.postMessage({ type: "synthesize", jobId, text: trimmed, seed: options.seed } satisfies WorkerRequest);

    try {
      for (;;) {
        while (job.chunks.length > 0) {
          if (signal?.aborted) return;
          yield job.chunks.shift()!;
        }
        if (job.error) throw job.error;
        if (job.done || signal?.aborted) return;
        await new Promise<void>((r) => {
          job.notify = r;
        });
      }
    } finally {
      signal?.removeEventListener("abort", onAbort);
      this.jobs.delete(jobId);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cancel();
    this.worker.removeEventListener("message", this.handleMessage);
    this.worker.removeEventListener("error", this.handleError);
    this.worker.terminate();
    if (this.blobUrl) URL.revokeObjectURL(this.blobUrl);
  }
}
