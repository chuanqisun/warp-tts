// SPDX-License-Identifier: Apache-2.0
// Public Core Library API: WebAssembly SIMD Neural Speech Engine, Duplex Streaming, and Audio Playback

export {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type DuplexMode,
  type DuplexOptions,
  type EngineOptions,
  type ResolvedBackend,
  type RuntimeCapabilities,
  type StreamingSynthesizer,
  type SynthesizeOptions,
  type SynthesizeResult,
  type WasmBinaryLoader,
  type WordTiming,
} from './types.js';

export { detectCapabilities, resolveBackend } from './capabilities.js';
export { SpeechEngine, createEngine } from './engine.js';
export { DuplexSession } from './duplex.js';
export {
  AudioPlayer,
  type AudioPlayerOptions,
  type ClipPosition,
  type LoadClipOptions,
  type TimelinePosition,
} from './audio-player.js';
export { WorkerClient, type WorkerClientOptions } from './worker-client.js';
