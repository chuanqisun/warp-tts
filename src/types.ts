// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Public TypeScript Types & Constants

export const SAMPLE_RATE = 24000 as const;
export const DEFAULT_SEED = 0x5eed1234;

export type BackendKind =
  | 'auto'
  | 'wat-relaxed'
  | 'wat-simd128'
  | 'c-relaxed'
  | 'c-simd128';

export type ResolvedBackend = Exclude<BackendKind, 'auto'>;

export interface RuntimeCapabilities {
  simd128: boolean;
  relaxedSimd: boolean;
  audioWorklet: boolean;
  segmenter: boolean;
  webWorker: boolean;
}

export type WasmBinaryLoader = (filename: string) => Promise<ArrayBuffer | Uint8Array<ArrayBuffer>>;

export interface VeloxEngineOptions {
  /** Which WASM engine backend to load. Defaults to `'auto'` (prefers `wat-relaxed` -> `wat-simd128`). */
  backend?: BackendKind;
  /** Base URL or directory containing the compiled `dist-wasm/*.wasm` binaries. */
  wasmBaseUrl?: string | URL;
  /** Custom binary loader (overrides default `fetch` / Node `fs` resolution). */
  loadWasm?: WasmBinaryLoader;
}

export interface SynthesizeOptions {
  /** Deterministic PRNG seed for noise excitation. Defaults to `0x5EED1234`. */
  seed?: number;
  /** Optional AbortSignal for sub-millisecond mid-utterance cancellation. */
  signal?: AbortSignal;
}

export interface WordTiming {
  /** Exact source substring from the synthesized text. */
  text: string;
  /** UTF-8 byte start offset in the synthesized text. */
  byteStart: number;
  /** UTF-8 byte end offset (exclusive) in the synthesized text. */
  byteEnd: number;
  /** UTF-16 character start offset in the synthesized text. */
  charStart: number;
  /** UTF-16 character end offset (exclusive) in the synthesized text. */
  charEnd: number;
  /** Acoustic onset sample index at 24 kHz. */
  startSample: number;
  /** Acoustic offset sample index at 24 kHz (exclusive). */
  endSample: number;
  /** Acoustic onset time in milliseconds. */
  startMs: number;
  /** Acoustic offset time in milliseconds. */
  endMs: number;
}

export interface SynthesizeResult {
  /** Normalized mono Float32 PCM in `[-1, 1]` at 24 kHz. */
  pcm: Float32Array;
  /** Bit-exact raw signed 16-bit PCM at 24 kHz. */
  pcm16: Int16Array;
  sampleRate: typeof SAMPLE_RATE;
  /** Exact per-word timestamps derived from encoder durations. */
  timings: WordTiming[];
  /** Wall-clock compute time in milliseconds. */
  computeMs: number;
  /** Generated audio duration in seconds. */
  audioSec: number;
  /** Real-Time Factor (`computeSec / audioSec`; lower is faster). */
  rtf: number;
  /** Real-time speed multiplier (`audioSec / computeSec`; higher is faster). */
  xRealtime: number;
}

export interface AudioChunk {
  /** Normalized mono Float32 PCM in `[-1, 1]` at 24 kHz, ready for Web Audio. */
  pcm: Float32Array;
  /** Bit-exact raw signed 16-bit PCM at 24 kHz. */
  pcm16: Int16Array;
  sampleRate: typeof SAMPLE_RATE;
  /** Zero-based tile index within this utterance. */
  chunkIndex: number;
  /** Monotonic utterance identifier (useful for correlating chunks with cancellations). */
  utteranceId: number;
  /** Text phrase synthesized for this utterance. */
  text: string;
  /** True on the final chunk of this utterance. */
  isFinal: boolean;
  /** Compute time for this chunk in milliseconds. */
  computeMs: number;
  /** Time-to-first-audio in milliseconds (present on `chunkIndex === 0`). */
  ttfaMs?: number;
  /** Per-word acoustic timestamps (present on `chunkIndex === 0` and whenever a new piece starts). */
  timings?: WordTiming[];
  /** Expected total samples for synthesized piece(s) so far (present alongside `timings`). */
  expectedTotalSamples?: number;
}

export interface StreamingSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  synthesizeStream(text: string, options?: SynthesizeOptions): AsyncIterable<AudioChunk>;
  cancel(): void;
}

export type DuplexMode = 'stream' | 'scrub';

export interface DuplexOptions {
  /** Base PRNG seed. Defaults to `0x5EED1234`. */
  seed?: number;
  /**
   * `'stream'` (default): buffers incremental words/tokens into natural phrases and queues utterances smoothly.
   * `'scrub'`: ultra-low-latency mode optimized for word-hover scrubbing; each flush/replace preempts stale audio.
   */
  mode?: DuplexMode;
  /** Minimum complete words before flushing in `'stream'` mode when no punctuation is seen. Defaults to `4` (`1` in `'scrub'`). */
  minWords?: number;
  /** Maximum buffered characters before forcing a flush at a word boundary. Defaults to `140`. */
  maxBufferChars?: number;
  /** Debounce timeout (ms) to flush trailing buffered words if input pauses. Defaults to `80` (`0` in `'scrub'`). */
  flushDelayMs?: number;
  /** External AbortSignal that permanently closes the duplex session when aborted. */
  signal?: AbortSignal;
  /** Synchronous callback fired immediately whenever in-flight synthesis is cancelled (ideal for clearing AudioWorklet buffers). */
  onCancel?: () => void;
}

export interface WordSegment {
  /** Exact substring from source text. */
  segment: string;
  /** UTF-16 start offset in source text. */
  index: number;
  /** UTF-16 end offset in source text. */
  end: number;
  /** Whether `Intl.Segmenter` classifies this token as a word. */
  isWordLike: boolean;
  /** Zero-based index among word-like tokens (`-1` for whitespace/punctuation). */
  wordIndex: number;
}

export interface SentenceSegment {
  /** Zero-based index among speakable sentences in the document. */
  sentenceIndex: number;
  /** Trimmed sentence text ready for full-context synthesis. */
  text: string;
  /** UTF-16 start offset of `text` in the full document. */
  charStart: number;
  /** UTF-16 end offset (exclusive) of `text` in the full document. */
  charEnd: number;
  /** First global `wordIndex` contained in this sentence. */
  firstWordIndex: number;
  /** Last global `wordIndex` (inclusive) contained in this sentence. */
  lastWordIndex: number;
  /** Word-like `WordSegment`s belonging to this sentence in order. */
  words: WordSegment[];
}
