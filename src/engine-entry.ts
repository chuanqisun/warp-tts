// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/engine`: Pure WebAssembly SIMD speech synthesis (zero Web Audio/DOM)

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
  type SpeechSynthesizer,
  type SynthesizeOptions,
  type SynthesizeResult,
  type WasmBinaryLoader,
  type WordTiming,
} from './types.js';

export { detectCapabilities, resolveBackend } from './capabilities.js';
export { SpeechEngine } from './engine.js';
export { DuplexSession } from './duplex.js';
