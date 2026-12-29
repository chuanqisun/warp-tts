// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Main-Thread Client for Dedicated Web Worker Synthesis

import { VeloxDuplexSession } from './duplex.js';
import type {
  AudioChunk,
  BackendKind,
  DuplexOptions,
  ResolvedBackend,
  StreamingSynthesizer,
  SynthesizeOptions,
} from './types.js';
import type { WorkerRequest, WorkerResponse } from './worker.js';

export interface VeloxWorkerClientOptions {
  backend?: BackendKind;
  wasmBaseUrl?: string;
  /** Optional factory to supply a bundler-created Worker (e.g. `() => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })`). */
  createWorker?: () => Worker;
}

interface PendingJob {
  chunks: AudioChunk[];
  done: boolean;
  error: Error | null;
  notify: (() => void) | null;
}

/**
 * Off-main-thread synthesis client communicating with `worker.ts` over zero-copy
 * `Transferable` Float32Array buffers. Implements `StreamingSynthesizer` so it plugs
 * directly into `VeloxDuplexSession`.
 */
export class VeloxWorkerClient implements StreamingSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;

  private readonly worker: Worker;
  private readonly jobs = new Map<number, PendingJob>();
  private nextJobId = 1;
  private disposed = false;

  private constructor(worker: Worker, backend: ResolvedBackend, initMs: number) {
    this.worker = worker;
    this.backend = backend;
    this.initMs = initMs;
    this.worker.addEventListener('message', this.handleMessage);
  }

  static async create(options: VeloxWorkerClientOptions = {}): Promise<VeloxWorkerClient> {
    const worker =
      options.createWorker?.() ??
      new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });

    const initId = 1;
    const ready = await new Promise<{ backend: ResolvedBackend; initMs: number }>(
      (resolve, reject) => {
        const onMsg = (event: MessageEvent<WorkerResponse>) => {
          const data = event.data;
          if (data.type === 'ready' && data.id === initId) {
            worker.removeEventListener('message', onMsg);
            worker.removeEventListener('error', onErr);
            resolve({ backend: data.backend, initMs: data.initMs });
          } else if (data.type === 'error' && data.id === initId) {
            worker.removeEventListener('message', onMsg);
            worker.removeEventListener('error', onErr);
            reject(new Error(data.message));
          }
        };
        const onErr = (err: ErrorEvent) => {
          worker.removeEventListener('message', onMsg);
          worker.removeEventListener('error', onErr);
          reject(new Error(err.message || 'Velox Web Worker failed to initialize'));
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

    return new VeloxWorkerClient(worker, ready.backend, ready.initMs);
  }

  private readonly handleMessage = (event: MessageEvent<WorkerResponse>): void => {
    const msg = event.data;
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'chunk') {
      const job = this.jobs.get(msg.jobId);
      if (!job) return;
      job.chunks.push({
        pcm: msg.pcm,
        pcm16: msg.pcm16,
        sampleRate: msg.sampleRate,
        chunkIndex: msg.chunkIndex,
        utteranceId: msg.utteranceId,
        text: msg.text,
        isFinal: msg.isFinal,
        computeMs: msg.computeMs,
        ...(msg.ttfaMs !== undefined ? { ttfaMs: msg.ttfaMs } : {}),
        ...(msg.timings !== undefined ? { timings: msg.timings } : {}),
        ...(msg.expectedTotalSamples !== undefined
          ? { expectedTotalSamples: msg.expectedTotalSamples }
          : {}),
      });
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

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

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

  createDuplexStream(options?: DuplexOptions): VeloxDuplexSession {
    return new VeloxDuplexSession(this, options);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cancel();
    this.worker.removeEventListener('message', this.handleMessage);
    this.worker.terminate();
  }
}
