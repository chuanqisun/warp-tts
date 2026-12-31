// SPDX-License-Identifier: Apache-2.0
// Pure WebAssembly SIMD Neural Speech Synthesizer (WAT & C23 backends, zero DOM/Web Audio coupling).

import { SynthesisSession, makeSynthesizeResult, splitLongText, streamText } from "./session.js";
import {
  DEFAULT_SEED,
  TTS_SAMPLE_RATE,
  type AudioChunk,
  type ResolvedBackend,
  type SpeechWord,
  type StreamOptions,
  type SynthesisSessionOptions,
  type SynthesizeOptions,
  type SynthesizeResult,
  type SynthesizerOptions,
  type TextInput,
  type UnitSynthesizer,
} from "./types.js";
import { BACKEND_FILES, INV_I16, WasmCore, nowMs } from "./wasm-core.js";

/**
 * In-process WebAssembly SIMD neural speech synthesizer.
 * Produces raw 24 kHz Float32 and Int16 PCM plus exact per-word timings with zero
 * DOM or Web Audio dependencies. Runs in browsers, Web Workers, Node, Deno, and Bun.
 */
export class Synthesizer implements UnitSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  readonly sampleRate = TTS_SAMPLE_RATE;

  private readonly core: WasmCore;

  private constructor(core: WasmCore) {
    this.core = core;
    this.backend = core.backend;
    this.initMs = core.initMs;
  }

  /** Instantiate and initialize a WebAssembly neural speech synthesizer. */
  static async create(options?: SynthesizerOptions): Promise<Synthesizer> {
    return new Synthesizer(await WasmCore.create(options));
  }

  /** Return the compiled `.wasm` filenames required for a resolved backend. */
  static backendFiles(backend: ResolvedBackend): { host: string; kernels?: string } {
    return BACKEND_FILES[backend];
  }

  /** Immediately abort any active synthesis inside WASM. */
  cancel(): void {
    this.core.cancel();
  }

  /** Cancel any active work and release synthesizer state. */
  dispose(): void {
    this.cancel();
  }

  /** Synchronously synthesize an arbitrarily long utterance to Float32 and Int16 PCM buffers. */
  synthesize(text: string, options: SynthesizeOptions = {}): SynthesizeResult {
    const trimmed = text.trim();
    if (!trimmed || options.signal?.aborted) {
      return makeSynthesizeResult(new Float32Array(0), new Int16Array(0), [], 0);
    }

    const baseSeed = (options.seed ?? DEFAULT_SEED) >>> 0;
    const t0 = nowMs();
    const chunks: Int16Array[] = [];
    const timings: SpeechWord[] = [];
    let totalSamples = 0;
    let seq = 0;

    for (const seg of splitLongText(trimmed)) {
      if (options.signal?.aborted) {
        this.core.cancel();
        break;
      }
      const byteOffset = seg.charOffset === 0 ? 0 : this.core.encoder.encode(trimmed.slice(0, seg.charOffset)).length;
      totalSamples += this.core.synthesizeUnit(seg.text, (baseSeed + seq++) >>> 0, options.signal, totalSamples, seg.charOffset, byteOffset, chunks, timings);
    }

    const pcm16 = new Int16Array(totalSamples);
    const pcm = new Float32Array(totalSamples);
    for (let c = 0, offset = 0; c < chunks.length; c++) {
      const part = chunks[c];
      pcm16.set(part, offset);
      for (let i = 0; i < part.length; i++) pcm[offset + i] = part[i] * INV_I16;
      offset += part.length;
    }
    return makeSynthesizeResult(pcm, pcm16, timings, nowMs() - t0);
  }

  /**
   * Stream synthesized audio progressively (~64 ms tiles):
   * - `string`: Batch mode with lazy sentence segmentation and O(1) TTFA for unlimited length.
   * - `AsyncIterable<string> | ReadableStream<string>`: Full-Duplex pull-driven streaming.
   */
  stream(input: TextInput, options?: StreamOptions): AsyncGenerator<AudioChunk, void, void> {
    return streamText(this, input, options);
  }

  /** Create an imperative pull-driven Full-Duplex text-to-audio session (`push` / `flush` / `end` / `cancel` / `dispose`). */
  createSession(options?: SynthesisSessionOptions): SynthesisSession {
    return new SynthesisSession(this, options);
  }

  /** @internal Single-utterance WASM tile pull generator. */
  _streamUnit(text: string, options?: SynthesizeOptions): AsyncGenerator<AudioChunk, void, void> {
    return this.core.streamUnit(text, options);
  }

  /** Compute FNV-1a checksum over little-endian Int16 PCM inside WASM for bit-exact parity checks. */
  checksum(text: string, seed = DEFAULT_SEED): { samples: number; hash: number } {
    return this.core.checksum(text, seed);
  }
}
