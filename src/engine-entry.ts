// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/engine`: Pure WebAssembly SIMD speech synthesis (zero Web Audio/DOM).

export {
  DEFAULT_SEED,
  TTS_SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type ResolvedBackend,
  type SpeechSynthesizer,
  type SpeechWord,
  type StreamOptions,
  type SynthesisSessionOptions,
  type SynthesizeOptions,
  type SynthesizeResult,
  type SynthesizerOptions,
  type TextInput,
  type TtsCapabilities,
  type WasmLoader,
} from "./types.js";

export { getTtsCapabilities, resolveBackend } from "./capabilities.js";
export { Synthesizer } from "./engine.js";
export { SynthesisSession } from "./session.js";
