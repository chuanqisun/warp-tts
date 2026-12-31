// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/worker`: Off-Main-Thread Dedicated Web Worker Synthesis Client

import { SpeechStream, makeSynthesizeResult, splitLongText, streamText } from './stream.js';
import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type ResolvedBackend,
  type SpeechStreamOptions,
  type StreamOptions,
  type SynthesizeOptions,
  type SynthesizeResult,
  type TextInput,
  type UnitSynthesizer,
  type WordTiming,
} from './types.js';
import { nowMs } from './wasm-core.js';
import type { WorkerRequest, WorkerResponse } from './worker.js';

export interface WorkerClientOptions {
  /** Which WASM backend to load in the worker. Defaults to `'auto'`. */
  backend?: BackendKind;
  /** Base URL containing the compiled `dist-wasm/*.wasm` binaries. */
  wasmBaseUrl?: string;
  /** Optional custom factory for bundler-created module Workers. */
  createWorker?: () => Worker;
}

interface PendingJob {
  chunks: AudioChunk[];
  done: boolean;
  error: Error | null;
  notify: (() => void) | null;
}

function createModuleWorker(): { worker: Worker; blobUrl: string | null } {
  try {
    return {
      worker: new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }),
      blobUrl: null,
    };
  } catch {
    const url = new URL('./worker.ts', import.meta.url);
    const blobUrl = URL.createObjectURL(
      new Blob([`import ${JSON.stringify(url.href)};`], { type: 'application/javascript' }),
    );
    return { worker: new Worker(blobUrl, { type: 'module' }), blobUrl };
  }
}

/**
 * Off-main-thread synthesis client communicating with `worker.ts` over zero-copy
 * transferable buffers. Implements `SpeechSynthesizer` symmetrically with `SpeechEngine`.
 */
export class WorkerClient implements UnitSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  readonly sampleRate = SAMPLE_RATE;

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
    this.worker.addEventListener('message', this.handleMessage);
  }

  /** Spawn a dedicated module Worker and initialize the selected WASM backend inside it. */
  static async create(options: WorkerClientOptions = {}): Promise<WorkerClient> {
    const { worker, blobUrl } = options.createWorker
      ? { worker: options.createWorker(), blobUrl: null }
      : createModuleWorker();

    const ready = await new Promise<{ backend: ResolvedBackend; initMs: number }>((resolve, reject) => {
      const cleanup = () => {
        worker.removeEventListener('message', onMsg);
        worker.removeEventListener('error', onErr);
      };
      const onMsg = (ev: MessageEvent<WorkerResponse>) => {
        const d = ev.data;
        if (d.type === 'ready' && d.id === 1) {
          cleanup();
          resolve({ backend: d.backend, initMs: d.initMs });
        } else if (d.type === 'error' && d.id === 1) {
          cleanup();
          reject(new Error(d.message));
        }
      };
      const onErr = (err: ErrorEvent) => {
        cleanup();
        reject(new Error(err.message || 'Web Worker failed to initialize'));
      };
      worker.addEventListener('message', onMsg);
      worker.addEventListener('error', onErr);
      worker.postMessage({
        type: 'init',
        id: 1,
        backend: options.backend,
        wasmBaseUrl: options.wasmBaseUrl,
      } satisfies WorkerRequest);
    });

    return new WorkerClient(worker, blobUrl, ready.backend, ready.initMs);
  }

  private readonly handleMessage = (event: MessageEvent<WorkerResponse>): void => {
    const msg = event.data;
    if (!msg || typeof msg !== 'object') return;
    const job = 'jobId' in msg && msg.jobId !== undefined ? this.jobs.get(msg.jobId) : undefined;
    if (!job) return;
    if (msg.type === 'chunk') job.chunks.push(msg.chunk);
    else if (msg.type === 'done') job.done = true;
    else if (msg.type === 'error') {
      job.error = new Error(msg.message);
      job.done = true;
    }
    const notify = job.notify;
    job.notify = null;
    notify?.();
  };

  cancel(): void {
    if (this.disposed) return;
    this.worker.postMessage({ type: 'cancel' } satisfies WorkerRequest);
    for (const job of this.jobs.values()) {
      job.done = true;
      job.notify?.();
      job.notify = null;
    }
    this.jobs.clear();
  }

  async synthesize(text: string, options: SynthesizeOptions = {}): Promise<SynthesizeResult> {
    const trimmed = text.trim();
    const t0 = nowMs();
    const f32Parts: Float32Array[] = [];
    const i16Parts: Int16Array[] = [];
    const timings: WordTiming[] = [];
    let totalSamples = 0;

    if (trimmed && !options.signal?.aborted) {
      const baseSeed = (options.seed ?? DEFAULT_SEED) >>> 0;
      const invMs = 1000 / SAMPLE_RATE;
      let seq = 0;
      for (const seg of splitLongText(trimmed)) {
        if (options.signal?.aborted) break;
        const sampleBase = totalSamples;
        let segTimings: WordTiming[] = [];
        for await (const chunk of this._streamUnit(seg.text, {
          seed: (baseSeed + seq++) >>> 0,
          signal: options.signal,
        })) {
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
    for (let i = 0, off = 0; i < f32Parts.length; i++) {
      pcm.set(f32Parts[i], off);
      pcm16.set(i16Parts[i], off);
      off += f32Parts[i].length;
    }
    return makeSynthesizeResult(pcm, pcm16, timings, nowMs() - t0);
  }

  stream(input: TextInput, options?: StreamOptions): AsyncGenerator<AudioChunk, void, void> {
    return streamText(this, input, options);
  }

  createStream(options?: SpeechStreamOptions): SpeechStream {
    return new SpeechStream(this, options);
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
      this.worker.postMessage({ type: 'cancel', jobId } satisfies WorkerRequest);
      job.done = true;
      job.notify?.();
      job.notify = null;
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    this.worker.postMessage({ type: 'synthesize', jobId, text: trimmed, seed: options.seed } satisfies WorkerRequest);

    try {
      while (true) {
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
      signal?.removeEventListener('abort', onAbort);
      this.jobs.delete(jobId);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cancel();
    this.worker.removeEventListener('message', this.handleMessage);
    this.worker.terminate();
    if (this.blobUrl) URL.revokeObjectURL(this.blobUrl);
  }
}
