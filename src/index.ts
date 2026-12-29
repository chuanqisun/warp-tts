// SPDX-License-Identifier: Apache-2.0
// Velox TTS - High-Performance Duplex-Streaming WebAssembly SIMD TTS Engine

export {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type AudioChunk,
  type BackendKind,
  type DuplexMode,
  type DuplexOptions,
  type ResolvedBackend,
  type RuntimeCapabilities,
  type SentenceSegment,
  type StreamingSynthesizer,
  type SynthesizeOptions,
  type SynthesizeResult,
  type VeloxEngineOptions,
  type WasmBinaryLoader,
  type WordSegment,
  type WordTiming,
} from './types.js';

export { detectCapabilities, resolveBackend } from './capabilities.js';
export { VeloxEngine } from './engine.js';
export { VeloxDuplexSession } from './duplex.js';
export {
  VeloxAudioPlayer,
  type ClipPosition,
  type LoadClipOptions,
  type TimelinePosition,
  type VeloxAudioPlayerOptions,
} from './audio-player.js';
export { VeloxWorkerClient, type VeloxWorkerClientOptions } from './worker-client.js';
export {
  extractPhraseWindow,
  extractSingleWord,
  segmentDocument,
  segmentSentences,
  segmentWords,
  type SegmentedDocument,
} from './segmenter.js';
export {
  VeloxScrubber,
  computeElasticRate,
  mapTimingsToWords,
  refineSeekOnsets,
  type MappedWordTiming,
  type PrewarmProgress,
  type ScrubPlayerTarget,
  type ScrubberCacheMode,
  type ScrubberMetrics,
  type ScrubberMode,
  type ScrubberVisualState,
  type VeloxScrubberOptions,
} from './scrubber.js';
