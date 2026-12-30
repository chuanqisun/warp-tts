// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/worker`: Off-Main-Thread Dedicated Web Worker Synthesis Client

import { DuplexSession } from './duplex.js';
import {
  SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type DuplexOptions,
  type ResolvedBackend,
  type SpeechSynthesizer,
  type SynthesizeOptions,
  type SynthesizeResult,
  type WordTiming,
} from './types.js';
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
    // Cross-origin CDN fallback (e.g. esm.sh) via minimal module Blob shim
    const url = new URL('./worker.ts', import.meta.url);
    const blob = new Blob([`import ${JSON.stringify(url.href)};`], {
      type: 'application/javascript',
    });
    const blobUrl = URL.createObjectURL(blob);
    return { worker: new Worker(blobUrl, { type: 'module' }), blobUrl };
  }
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/**
 * Off-main-thread synthesis client communicating with `worker.ts` over zero-copy
 * transferable buffers. Implements the full `SpeechSynthesizer` contract symmetrically
 * with `SpeechEngine`.
 */
export class WorkerClient implements SpeechSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  readonly sampleRate = SAMPLE_RATE;

  private readonly worker: Worker;
  private readonly blobUrl: string | null;
  private readonly jobs = new Map<number, PendingJob>();
  private nextJobId = 1;
  private disposed = false;

  private constructor(
    worker: Worker,
    blobUrl: string | null,
    backend: ResolvedBackend,
    initMs: number,
  ) {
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

    const initId = 1;
    const ready = await new Promise<{ backend: ResolvedBackend; initMs: number }>(
      (resolve, reject) => {
        const cleanup = () => {
          worker.removeEventListener('message', onMsg);
          worker.removeEventListener('error', onErr);
        };
        const onMsg = (event: MessageEvent<WorkerResponse>) => {
          const data = event.data;
          if (data.type === 'ready' && data.id === initId) {
            cleanup();
            resolve({ backend: data.backend, initMs: data.initMs });
          } else if (data.type === 'error' && data.id === initId) {
            cleanup();
            reject(new Error(data.message));
          }
        };
        const onErr = (err: ErrorEvent) => {
          cleanup();
          reject(new Error(err.message || 'Web Worker failed to initialize'));
        };
        worker.addEventListener('message', onMsg);
        worker.addEventListener('error', onErr);
        const req: WorkerRequest = {
          type: 'init',
          id: initId,
          backend: options.backend,
          wasmBaseUrl: options.wasmBaseUrl,
        };
        worker.postMessage(req);
      },
    );

    return new WorkerClient(worker, blobUrl, ready.backend, ready.initMs);
  }

  private readonly handleMessage = (event: MessageEvent<WorkerResponse>): void => {
    const msg = event.data;
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'chunk') {
      const job = this.jobs.get(msg.jobId);
      if (!job) return;
      job.chunks.push(msg.chunk);
      job.notify?.();
      job.notify = null;
    } else if (msg.type === 'done') {
      const job = this.jobs.get(msg.jobId);
      if (!job) return;
      job.done = true;
      job.notify?.();
      job.notify = null;
    } else if (msg.type === 'error' && msg.jobId !== undefined) {
      const job = this.jobs.get(msg.jobId);
      if (!job) return;
      job.error = new Error(msg.message);
      job.done = true;
      job.notify?.();
      job.notify = null;
    }
  };

  /** Abort active worker synthesis immediately. */
  cancel(): void {
    if (this.disposed) return;
    const req: WorkerRequest = { type: 'cancel' };
    this.worker.postMessage(req);
    for (const job of this.jobs.values()) {
      job.done = true;
      job.notify?.();
      job.notify = null;
    }
    this.jobs.clear();
  }

  /** Synthesize an entire utterance off the main thread and collect the complete PCM result. */
  async synthesize(text: string, options: SynthesizeOptions = {}): Promise<SynthesizeResult> {
    const t0 = nowMs();
    const f32Parts: Float32Array[] = [];
    const i16Parts: Int16Array[] = [];
    let totalSamples = 0;
    let timings: WordTiming[] = [];

    for await (const chunk of this.synthesizeStream(text, options)) {
      if (chunk.pcm.length > 0) {
        f32Parts.push(chunk.pcm);
        i16Parts.push(chunk.pcm16);
        totalSamples += chunk.pcm.length;
      }
      if (chunk.timings && chunk.timings.length > 0) {
        timings = chunk.timings;
      }
    }

    const pcm = new Float32Array(totalSamples);
    const pcm16 = new Int16Array(totalSamples);
    let offset = 0;
    for (let i = 0; i < f32Parts.length; i++) {
      pcm.set(f32Parts[i], offset);
      pcm16.set(i16Parts[i], offset);
      offset += f32Parts[i].length;
    }

    const computeMs = nowMs() - t0;
    const audioSec = totalSamples / SAMPLE_RATE;
    const rtf = audioSec > 0 ? computeMs / 1000 / audioSec : 0;
    const xRealtime = computeMs > 0 && audioSec > 0 ? (audioSec * 1000) / computeMs : 0;

    return { pcm, pcm16, sampleRate: SAMPLE_RATE, timings, computeMs, audioSec, rtf, xRealtime };
  }

  /** Stream synthesized ~64 ms audio tiles from the dedicated Worker. */
  async *synthesizeStream(
    text: string,
    options: SynthesizeOptions = {},
  ): AsyncGenerator<AudioChunk, void, void> {
    const trimmed = text.trim();
    const signal = options.signal;
    if (this.disposed || !trimmed || signal?.aborted) return;

    const jobId = this.nextJobId++;
    const job: PendingJob = { chunks: [], done: false, error: null, notify: null };
    this.jobs.set(jobId, job);

    const onAbort = () => {
      const req: WorkerRequest = { type: 'cancel', jobId };
      this.worker.postMessage(req);
      job.done = true;
      job.notify?.();
      job.notify = null;
    };

    if (signal) signal.addEventListener('abort', onAbort, { once: true });

    const req: WorkerRequest = {
      type: 'synthesize',
      jobId,
      text: trimmed,
      seed: options.seed,
    };
    this.worker.postMessage(req);

    try {
      while (true) {
        while (job.chunks.length > 0) {
          if (signal?.aborted) return;
          yield job.chunks.shift()!;
        }
        if (job.error) throw job.error;
        if (job.done || signal?.aborted) return;
        await new Promise<void>((resolve) => {
          job.notify = resolve;
        });
      }
    } finally {
      if (signal) signal.removeEventListener('abort', onAbort);
      this.jobs.delete(jobId);
    }
  }

  /** Create a full-duplex text-to-audio streaming session backed by this Worker. */
  createDuplexStream(options?: DuplexOptions): DuplexSession {
    return new DuplexSession(this, options);
  }

  /** Terminate the Worker and release its Blob URL if one was created. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cancel();
    this.worker.removeEventListener('message', this.handleMessage);
    this.worker.terminate();
    if (this.blobUrl) URL.revokeObjectURL(this.blobUrl);
  }
}
