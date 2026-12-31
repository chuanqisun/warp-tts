// SPDX-License-Identifier: Apache-2.0
// Dedicated Web Worker for Off-Main-Thread WASM Synthesis with Instant Cancellation

import type { AudioChunk, BackendKind, ResolvedBackend } from './types.js';
import { WasmCore } from './wasm-core.js';

export type WorkerRequest =
  | { type: 'init'; id: number; backend?: BackendKind; wasmBaseUrl?: string }
  | { type: 'synthesize'; jobId: number; text: string; seed?: number }
  | { type: 'cancel'; jobId?: number };

export type WorkerResponse =
  | { type: 'ready'; id: number; backend: ResolvedBackend; initMs: number }
  | { type: 'chunk'; jobId: number; chunk: AudioChunk }
  | { type: 'done'; jobId: number; cancelled: boolean }
  | { type: 'error'; id?: number; jobId?: number; message: string };

let core: WasmCore | null = null;
let activeJobId = 0;
let activeAbort: AbortController | null = null;

// Fast ~0.03 ms macrotask yield so incoming `cancel` messages preempt synthesis between 64 ms tiles.
const yieldChannel = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;
const yieldMacrotask = (): Promise<void> =>
  yieldChannel
    ? new Promise((resolve) => {
        yieldChannel.port1.onmessage = () => resolve();
        yieldChannel.port2.postMessage(null);
      })
    : Promise.resolve();

const post = (msg: WorkerResponse, transfer: Transferable[] = []): void => {
  (self as unknown as { postMessage(m: unknown, t?: Transferable[]): void }).postMessage(msg, transfer);
};

self.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  if (!req || typeof req !== 'object') return;

  if (req.type === 'init') {
    void (async () => {
      try {
        activeAbort?.abort();
        activeAbort = null;
        core?.cancel();
        core = await WasmCore.create({ backend: req.backend, wasmBaseUrl: req.wasmBaseUrl });
        post({ type: 'ready', id: req.id, backend: core.backend, initMs: core.initMs });
      } catch (err) {
        post({ type: 'error', id: req.id, message: err instanceof Error ? err.message : String(err) });
      }
    })();
    return;
  }

  if (req.type === 'cancel') {
    if (req.jobId === undefined || req.jobId === activeJobId) {
      activeAbort?.abort();
      activeAbort = null;
      core?.cancel();
    }
    return;
  }

  if (req.type === 'synthesize') {
    if (!core) {
      post({ type: 'error', jobId: req.jobId, message: 'Worker engine not initialized.' });
      return;
    }

    activeAbort?.abort();
    core.cancel();
    const jobId = (activeJobId = req.jobId);
    const abort = (activeAbort = new AbortController());

    void (async () => {
      try {
        for await (const chunk of core!.streamUnit(req.text, { seed: req.seed, signal: abort.signal })) {
          if (abort.signal.aborted || activeJobId !== jobId) break;
          post({ type: 'chunk', jobId, chunk }, [chunk.pcm.buffer, chunk.pcm16.buffer]);
          await yieldMacrotask();
          if (abort.signal.aborted || activeJobId !== jobId) break;
        }
        post({ type: 'done', jobId, cancelled: abort.signal.aborted || activeJobId !== jobId });
      } catch (err) {
        if (!abort.signal.aborted) {
          post({ type: 'error', jobId, message: err instanceof Error ? err.message : String(err) });
        } else {
          post({ type: 'done', jobId, cancelled: true });
        }
      } finally {
        if (activeAbort === abort) activeAbort = null;
      }
    })();
  }
});
