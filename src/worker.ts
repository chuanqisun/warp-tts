// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Dedicated Web Worker for Off-Main-Thread WASM Synthesis with Instant Cancellation

import { VeloxEngine } from './engine.js';
import type { BackendKind, ResolvedBackend, WordTiming } from './types.js';

export type WorkerRequest =
  | { type: 'init'; id: number; backend?: BackendKind; wasmBaseUrl?: string }
  | { type: 'synthesize'; jobId: number; text: string; seed?: number }
  | { type: 'cancel'; jobId?: number };

export type WorkerResponse =
  | { type: 'ready'; id: number; backend: ResolvedBackend; initMs: number }
  | {
      type: 'chunk';
      jobId: number;
      pcm: Float32Array;
      pcm16: Int16Array;
      sampleRate: 24000;
      chunkIndex: number;
      utteranceId: number;
      text: string;
      isFinal: boolean;
      computeMs: number;
      ttfaMs?: number;
      timings?: WordTiming[];
      expectedTotalSamples?: number;
    }
  | { type: 'done'; jobId: number; cancelled: boolean }
  | { type: 'error'; id?: number; jobId?: number; message: string };

let engine: VeloxEngine | null = null;
let activeJobId = 0;
let activeAbort: AbortController | null = null;

// Fast ~0.03 ms macrotask yield via MessageChannel so incoming `cancel` messages
// preempt synthesis between every 64 ms audio tile without setTimeout(0)'s 4 ms clamp.
const yieldChannel = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;

function yieldMacrotask(): Promise<void> {
  if (!yieldChannel) return Promise.resolve();
  return new Promise((resolve) => {
    yieldChannel.port1.onmessage = () => resolve();
    yieldChannel.port2.postMessage(null);
  });
}

interface WorkerSelfScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

function post(msg: WorkerResponse, transfer: Transferable[] = []): void {
  (self as unknown as WorkerSelfScope).postMessage(msg, transfer);
}

self.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  if (!req || typeof req !== 'object') return;

  if (req.type === 'init') {
    void (async () => {
      try {
        activeAbort?.abort();
        activeAbort = null;
        engine?.cancel();
        engine = await VeloxEngine.create({
          backend: req.backend,
          wasmBaseUrl: req.wasmBaseUrl,
        });
        post({
          type: 'ready',
          id: req.id,
          backend: engine.backend,
          initMs: engine.initMs,
        });
      } catch (err) {
        post({
          type: 'error',
          id: req.id,
          message: err instanceof Error ? err.message : String(err),
        });
      }
    })();
    return;
  }

  if (req.type === 'cancel') {
    if (req.jobId === undefined || req.jobId === activeJobId) {
      activeAbort?.abort();
      activeAbort = null;
      engine?.cancel();
    }
    return;
  }

  if (req.type === 'synthesize') {
    if (!engine) {
      post({ type: 'error', jobId: req.jobId, message: 'Velox worker engine not initialized.' });
      return;
    }

    // Preempt any previous in-flight synthesis immediately
    activeAbort?.abort();
    engine.cancel();

    const jobId = req.jobId;
    activeJobId = jobId;
    const abort = new AbortController();
    activeAbort = abort;

    void (async () => {
      try {
        for await (const chunk of engine!.synthesizeStream(req.text, {
          seed: req.seed,
          signal: abort.signal,
        })) {
          if (abort.signal.aborted || activeJobId !== jobId) break;
          post(
            {
              type: 'chunk',
              jobId,
              pcm: chunk.pcm,
              pcm16: chunk.pcm16,
              sampleRate: chunk.sampleRate,
              chunkIndex: chunk.chunkIndex,
              utteranceId: chunk.utteranceId,
              text: chunk.text,
              isFinal: chunk.isFinal,
              computeMs: chunk.computeMs,
              ...(chunk.ttfaMs !== undefined ? { ttfaMs: chunk.ttfaMs } : {}),
              ...(chunk.timings !== undefined ? { timings: chunk.timings } : {}),
              ...(chunk.expectedTotalSamples !== undefined
                ? { expectedTotalSamples: chunk.expectedTotalSamples }
                : {}),
            },
            [chunk.pcm.buffer, chunk.pcm16.buffer],
          );
          await yieldMacrotask();
          if (abort.signal.aborted || activeJobId !== jobId) break;
        }
        post({ type: 'done', jobId, cancelled: abort.signal.aborted || activeJobId !== jobId });
      } catch (err) {
        if (!abort.signal.aborted) {
          post({
            type: 'error',
            jobId,
            message: err instanceof Error ? err.message : String(err),
          });
        } else {
          post({ type: 'done', jobId, cancelled: true });
        }
      } finally {
        if (activeAbort === abort) activeAbort = null;
      }
    })();
  }
});
