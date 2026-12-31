// SPDX-License-Identifier: Apache-2.0
// Core synthesis types and constants for warp-tts/engine (zero DOM or Web Audio dependencies)

import type { SpeechStream } from './stream.js';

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
  webWorker: boolean;
}

export type WasmBinaryLoader = (filename: string) => Promise<ArrayBuffer | Uint8Array<ArrayBuffer>>;

export interface EngineOptions {
  /** Which WASM backend to load. Defaults to `'auto'` (`wat-relaxed` -> `wat-simd128`). */
  backend?: BackendKind;
  /** Base URL or directory containing the compiled `dist-wasm/*.wasm` binaries. */
  wasmBaseUrl?: string | URL;
  /** Custom binary loader overriding default `fetch` / Node `fs` resolution. */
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
  /** Bit-exact signed 16-bit PCM at 24 kHz. */
  pcm16: Int16Array;
  sampleRate: typeof SAMPLE_RATE;
  /** Per-word acoustic timestamps derived from encoder phoneme durations. */
  timings: WordTiming[];
  /** Wall-clock synthesis compute time in milliseconds. */
  computeMs: number;
  /** Synthesized audio duration in seconds. */
  audioSec: number;
  /** Real-Time Factor (`computeSec / audioSec`; lower is faster). */
  rtf: number;
  /** Real-time speed multiplier (`audioSec / computeSec`; higher is faster). */
  xRealtime: number;
}

export interface AudioChunk {
  /** Normalized mono Float32 PCM in `[-1, 1]` at 24 kHz. */
  pcm: Float32Array;
  /** Bit-exact signed 16-bit PCM at 24 kHz. */
  pcm16: Int16Array;
  sampleRate: typeof SAMPLE_RATE;
  /** Zero-based tile index within this utterance. */
  chunkIndex: number;
  /** Monotonic utterance identifier for correlating chunks across cancellations. */
  utteranceId: number;
  /** Trimmed source text synthesized for this utterance. */
  text: string;
  /** True on the final chunk of this utterance. */
  isFinal: boolean;
  /** Compute time for this tile in milliseconds. */
  computeMs: number;
  /** Time-to-first-audio in milliseconds (present on `chunkIndex === 0`). */
  ttfaMs?: number;
  /** Per-word acoustic timestamps (present on `chunkIndex === 0` and on new pieces). */
  timings?: WordTiming[];
  /** Expected total samples for synthesized piece(s) so far (present alongside `timings`). */
  expectedTotalSamples?: number;
}

/** Complete string (Batch mode) or incremental text stream (Full-Duplex mode). */
export type TextInput = string | AsyncIterable<string> | ReadableStream<string>;

export interface SpeechStreamOptions {
  /** Base PRNG seed. Defaults to `0x5EED1234`. */
  seed?: number;
  /**
   * Minimum complete words before launching a cold-start mid-sentence phrase without punctuation.
   * Defaults to `2` (subsequent mid-sentence continuations launch at `1` word when pulled).
   */
  minWords?: number;
  /** Number of preceding in-sentence words carried as prosodic context across mid-sentence seams. Defaults to `5`. */
  contextWords?: number;
  /** External AbortSignal that permanently closes the stream when aborted. */
  signal?: AbortSignal;
  /** Synchronous callback fired immediately whenever `cancel()` clears active work. */
  onCancel?: () => void;
}

export type StreamOptions = SynthesizeOptions & SpeechStreamOptions;

/**
 * Common synthesis interface implemented symmetrically by both `SpeechEngine` (in-process)
 * and `WorkerClient` (dedicated Web Worker).
 */
export interface SpeechSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  readonly sampleRate: typeof SAMPLE_RATE;
  /** Batch synthesis of a complete string to full PCM buffers and exact per-word timings. */
  synthesize(text: string, options?: SynthesizeOptions): SynthesizeResult | Promise<SynthesizeResult>;
  /**
   * Progressive streaming synthesis:
   * - `string`: Batch mode (lazy sentence segmentation for unbounded text with O(1) TTFA).
   * - `AsyncIterable<string> | ReadableStream<string>`: Full-Duplex pull-driven streaming.
   */
  stream(input: TextInput, options?: StreamOptions): AsyncIterable<AudioChunk>;
  /** Create an imperative pull-driven Full-Duplex text-to-audio session (`push` / `flush` / `end` / `cancel`). */
  createStream(options?: SpeechStreamOptions): SpeechStream;
  cancel(): void;
  dispose(): void;
}

/** @internal Unit-level tile stream contract implemented by `SpeechEngine` and `WorkerClient`. */
export interface UnitSynthesizer extends SpeechSynthesizer {
  /** @internal Stream a single utterance unit directly through WASM without batch re-segmentation. */
  _streamUnit(text: string, options?: SynthesizeOptions): AsyncIterable<AudioChunk>;
}
