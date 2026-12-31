// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/engine`: Pure WebAssembly SIMD speech synthesis (zero Web Audio/DOM)

export {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type EngineOptions,
  type ResolvedBackend,
  type RuntimeCapabilities,
  type SpeechStreamOptions,
  type SpeechSynthesizer,
  type StreamOptions,
  type SynthesizeOptions,
  type SynthesizeResult,
  type TextInput,
  type WasmBinaryLoader,
  type WordTiming,
} from './types.js';

export { detectCapabilities, resolveBackend } from './capabilities.js';
export { SpeechEngine } from './engine.js';
export { SpeechStream } from './stream.js';
