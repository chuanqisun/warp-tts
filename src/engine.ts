// SPDX-License-Identifier: Apache-2.0
// Core Universal WebAssembly Speech Engine (WAT SIMD128/Relaxed and C23 SIMD128/Relaxed)

import { resolveBackend } from './capabilities.js';
import { DuplexSession } from './duplex.js';
import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type AudioChunk,
  type DuplexOptions,
  type EngineOptions,
  type ResolvedBackend,
  type StreamingSynthesizer,
  type SynthesizeOptions,
  type SynthesizeResult,
  type WasmBinaryLoader,
  type WordTiming,
} from './types.js';

interface TtsWasmExports {
  memory: WebAssembly.Memory;
  tts_init(): void;
  tts_text_ptr(): number;
  tts_pcm_ptr(): number;
  tts_word_count(): number;
  tts_word_timings_ptr(): number;
  tts_total_samples(): number;
  tts_piece_index(): number;
  tts_begin(textLen: number, seed: number): number;
  tts_step(): number;
  tts_cancel(): void;
  tts_checksum(textLen: number, seed: number, outSamplesPtr: number): number;
}

const WAT_MEMORY_PAGES = 48; // 3 MB linear memory (satisfies SIMD128=46 & Relaxed=37 page requirements)
const MAX_TEXT_BYTES = 16380;
const INV_I16 = 1 / 32768;

const BACKEND_FILES: Record<ResolvedBackend, { host: string; kernels?: string }> = {
  'wat-relaxed': {
    host: 'tts_wat_host_relaxed.wasm',
    kernels: 'wat_kernels_relaxed.wasm',
  },
  'wat-simd128': {
    host: 'tts_wat_host_simd128.wasm',
    kernels: 'wat_kernels_simd128.wasm',
  },
  'c-relaxed': { host: 'tts_c_relaxed.wasm' },
  'c-simd128': { host: 'tts_c_simd128.wasm' },
};

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function isNodeRuntime(): boolean {
  const proc = (globalThis as { process?: { versions?: { node?: string } } }).process;
  return typeof proc?.versions?.node === 'string';
}

function resolveAssetUrl(filename: string, baseUrl?: string | URL): URL {
  if (baseUrl instanceof URL) {
    const normalized = baseUrl.href.endsWith('/') ? baseUrl : new URL(`${baseUrl.href}/`);
    return new URL(filename, normalized);
  }
  if (typeof baseUrl === 'string') {
    const normalized = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    if (/^[a-zA-Z][a-zA-Z\d+\-.]*:/.test(normalized)) {
      return new URL(filename, normalized);
    }
    if (typeof globalThis.location !== 'undefined' && globalThis.location.href) {
      return new URL(`${normalized}${filename}`, globalThis.location.href);
    }
    return new URL(`${normalized}${filename}`, import.meta.url);
  }
  const defaultDir = new URL(/* @vite-ignore */ '../dist-wasm/', import.meta.url);
  return new URL(filename, defaultDir);
}

async function defaultLoadWasm(
  filename: string,
  baseUrl?: string | URL,
): Promise<Uint8Array<ArrayBuffer>> {
  const url = resolveAssetUrl(filename, baseUrl);
  if (url.protocol === 'file:' && isNodeRuntime()) {
    const fsSpec = 'node:fs/promises';
    const urlSpec = 'node:url';
    const [{ readFile }, { fileURLToPath }] = (await Promise.all([
      import(/* @vite-ignore */ fsSpec),
      import(/* @vite-ignore */ urlSpec),
    ])) as [
      { readFile(path: string): Promise<Uint8Array> },
      { fileURLToPath(u: URL): string },
    ];
    const buf = await readFile(fileURLToPath(url));
    const copy = new Uint8Array(buf.byteLength);
    copy.set(buf);
    return copy;
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch WASM binary ${url.href}: HTTP ${resp.status}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

function buildUtf8ByteToCharMap(text: string, utf8Len: number): Int32Array {
  const map = new Int32Array(utf8Len + 1);
  let byteIdx = 0;
  for (let charIdx = 0; charIdx < text.length && byteIdx < utf8Len; ) {
    const cp = text.codePointAt(charIdx)!;
    const charUnits = cp > 0xffff ? 2 : 1;
    const byteUnits = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    for (let b = 0; b < byteUnits && byteIdx <= utf8Len; b++) {
      map[byteIdx++] = charIdx;
    }
    charIdx += charUnits;
  }
  while (byteIdx <= utf8Len) {
    map[byteIdx++] = text.length;
  }
  return map;
}

export class SpeechEngine implements StreamingSynthesizer {
  readonly backend: ResolvedBackend;
  readonly initMs: number;

  private readonly exports: TtsWasmExports;
  private readonly encoder = new TextEncoder();
  private readonly textPtr: number;
  private readonly pcmPtr: number;
  private readonly timingsPtr: number;
  private utteranceCounter = 0;

  private constructor(
    backend: ResolvedBackend,
    exports: TtsWasmExports,
    initMs: number,
  ) {
    this.backend = backend;
    this.exports = exports;
    this.initMs = initMs;
    this.textPtr = exports.tts_text_ptr();
    this.pcmPtr = exports.tts_pcm_ptr();
    this.timingsPtr = exports.tts_word_timings_ptr();
  }

  /**
   * Instantiate and initialize a WebAssembly neural speech engine.
   */
  static async create(options: EngineOptions = {}): Promise<SpeechEngine> {
    const t0 = nowMs();
    const backend = resolveBackend(options.backend ?? 'auto');
    const files = BACKEND_FILES[backend];
    const loader: WasmBinaryLoader =
      options.loadWasm ?? ((file) => defaultLoadWasm(file, options.wasmBaseUrl));

    let exports: TtsWasmExports;

    if (files.kernels) {
      // Approach 1: Hand-written WAT SIMD kernels linked via shared WebAssembly.Memory
      const memory = new WebAssembly.Memory({ initial: WAT_MEMORY_PAGES });
      const [kernelBytes, hostBytes] = await Promise.all([
        loader(files.kernels),
        loader(files.host),
      ]);
      const kernelResult = await WebAssembly.instantiate(kernelBytes, {
        env: { memory },
      });
      const hostResult = await WebAssembly.instantiate(hostBytes, {
        env: { memory },
        wat: kernelResult.instance.exports as WebAssembly.ModuleImports,
      });
      exports = hostResult.instance.exports as unknown as TtsWasmExports;
    } else {
      // Approach 2: Modern C23 single-module WASM SIMD build
      const bytes = await loader(files.host);
      const result = await WebAssembly.instantiate(bytes, {});
      exports = result.instance.exports as unknown as TtsWasmExports;
    }

    exports.tts_init();
    return new SpeechEngine(backend, exports, nowMs() - t0);
  }

  /**
   * Return the compiled WASM filenames required for a given backend.
   */
  static getBackendFiles(backend: ResolvedBackend): { host: string; kernels?: string } {
    return BACKEND_FILES[backend];
  }

  private writeText(text: string): number {
    const utf8 = this.encoder.encode(text);
    const len = Math.min(utf8.length, MAX_TEXT_BYTES);
    const mem = new Uint8Array(this.exports.memory.buffer, this.textPtr, len);
    mem.set(len === utf8.length ? utf8 : utf8.subarray(0, len));
    return len;
  }

  private readWordTimings(text: string, utf8Len: number): WordTiming[] {
    const count = this.exports.tts_word_count();
    if (count <= 0) return [];
    const raw = new Int32Array(this.exports.memory.buffer, this.timingsPtr, count * 4);
    const isAscii = utf8Len === text.length;
    const byteToChar = isAscii ? null : buildUtf8ByteToCharMap(text, utf8Len);
    const timings: WordTiming[] = new Array(count);
    const invRateMs = 1000 / SAMPLE_RATE;

    for (let i = 0; i < count; i++) {
      const base = i * 4;
      const byteStart = Math.max(0, Math.min(utf8Len, raw[base]));
      const byteEnd = Math.max(byteStart, Math.min(utf8Len, raw[base + 1]));
      const startSample = raw[base + 2];
      const endSample = raw[base + 3];
      const charStart = byteToChar ? byteToChar[byteStart] : byteStart;
      const charEnd = byteToChar ? byteToChar[byteEnd] : byteEnd;
      timings[i] = {
        text: text.slice(charStart, charEnd),
        byteStart,
        byteEnd,
        charStart,
        charEnd,
        startSample,
        endSample,
        startMs: startSample * invRateMs,
        endMs: endSample * invRateMs,
      };
    }
    return timings;
  }

  /**
   * Immediately abort any active synthesis inside WASM.
   */
  cancel(): void {
    this.exports.tts_cancel();
  }

  /**
   * Synchronously synthesize an entire utterance to Float32 & Int16 PCM buffers.
   */
  synthesize(text: string, options: SynthesizeOptions = {}): SynthesizeResult {
    const trimmed = text.trim();
    if (!trimmed || options.signal?.aborted) {
      return {
        pcm: new Float32Array(0),
        pcm16: new Int16Array(0),
        sampleRate: SAMPLE_RATE,
        timings: [],
        computeMs: 0,
        audioSec: 0,
        rtf: 0,
        xRealtime: 0,
      };
    }

    const seed = (options.seed ?? DEFAULT_SEED) >>> 0;
    const t0 = nowMs();
    const len = this.writeText(trimmed);
    const rc = this.exports.tts_begin(len, seed);
    if (rc < 0) {
      return {
        pcm: new Float32Array(0),
        pcm16: new Int16Array(0),
        sampleRate: SAMPLE_RATE,
        timings: [],
        computeMs: nowMs() - t0,
        audioSec: 0,
        rtf: 0,
        xRealtime: 0,
      };
    }

    const chunks: Int16Array[] = [];
    let totalSamples = 0;

    while (true) {
      if (options.signal?.aborted) {
        this.exports.tts_cancel();
        break;
      }
      const n = this.exports.tts_step();
      if (n <= 0) break;
      const view = new Int16Array(this.exports.memory.buffer, this.pcmPtr, n);
      chunks.push(view.slice());
      totalSamples += n;
    }

    const timings = this.readWordTimings(trimmed, len);
    const pcm16 = new Int16Array(totalSamples);
    const pcm = new Float32Array(totalSamples);
    let offset = 0;
    for (const part of chunks) {
      pcm16.set(part, offset);
      for (let i = 0; i < part.length; i++) {
        pcm[offset + i] = part[i] * INV_I16;
      }
      offset += part.length;
    }

    const computeMs = nowMs() - t0;
    const audioSec = totalSamples / SAMPLE_RATE;
    const rtf = audioSec > 0 ? computeMs / 1000 / audioSec : 0;
    const xRealtime = computeMs > 0 && audioSec > 0 ? (audioSec * 1000) / computeMs : 0;

    return {
      pcm,
      pcm16,
      sampleRate: SAMPLE_RATE,
      timings,
      computeMs,
      audioSec,
      rtf,
      xRealtime,
    };
  }

  /**
   * Stream synthesized audio progressively (~64 ms tiles) with sub-millisecond cancellation.
   */
  async *synthesizeStream(
    text: string,
    options: SynthesizeOptions = {},
  ): AsyncGenerator<AudioChunk, void, void> {
    const trimmed = text.trim();
    const signal = options.signal;
    if (!trimmed || signal?.aborted) return;

    const utteranceId = ++this.utteranceCounter;
    const seed = (options.seed ?? DEFAULT_SEED) >>> 0;
    const tStart = nowMs();

    const len = this.writeText(trimmed);
    const rc = this.exports.tts_begin(len, seed);
    if (rc < 0) return;

    let lastPieceIdx = 0;

    const pullNext = (): {
      pcm16: Int16Array;
      pcm: Float32Array;
      computeMs: number;
      timings?: WordTiming[];
      expectedTotalSamples?: number;
    } | null => {
      const tStep = nowMs();
      const n = this.exports.tts_step();
      const computeMs = nowMs() - tStep;
      if (n <= 0) return null;
      const view = new Int16Array(this.exports.memory.buffer, this.pcmPtr, n);
      const pcm16 = view.slice();
      const pcm = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        pcm[i] = pcm16[i] * INV_I16;
      }
      const pieceIdx = this.exports.tts_piece_index();
      let timings: WordTiming[] | undefined;
      let expectedTotalSamples: number | undefined;
      if (pieceIdx !== lastPieceIdx) {
        lastPieceIdx = pieceIdx;
        timings = this.readWordTimings(trimmed, len);
        expectedTotalSamples = this.exports.tts_total_samples();
      }
      return { pcm16, pcm, computeMs, timings, expectedTotalSamples };
    };

    try {
      let current = pullNext();
      if (!current) return;
      const ttfaMs = nowMs() - tStart;
      let chunkIndex = 0;

      while (current) {
        if (signal?.aborted) {
          this.exports.tts_cancel();
          return;
        }
        // Peek one tile ahead (~0.2 ms compute) to provide an exact `isFinal` flag
        const next = pullNext();
        const isFinal = next === null;

        yield {
          pcm: current.pcm,
          pcm16: current.pcm16,
          sampleRate: SAMPLE_RATE,
          chunkIndex,
          utteranceId,
          text: trimmed,
          isFinal,
          computeMs: current.computeMs,
          ...(chunkIndex === 0 ? { ttfaMs } : {}),
          ...(current.timings !== undefined ? { timings: current.timings } : {}),
          ...(current.expectedTotalSamples !== undefined
            ? { expectedTotalSamples: current.expectedTotalSamples }
            : {}),
        };

        chunkIndex++;
        current = next;

        // Yield microtask so cancellation / AbortSignal can preempt between every 64 ms tile
        await Promise.resolve();
      }
    } finally {
      if (signal?.aborted) {
        this.exports.tts_cancel();
      }
    }
  }

  /**
   * Compute FNV-1a checksum over little-endian int16 PCM directly inside WASM
   * (matches upstream reference parity harness).
   */
  checksum(text: string, seed = DEFAULT_SEED): { samples: number; hash: number } {
    const len = this.writeText(text);
    // Reuse scratch tail of g_pcm_out for the 4-byte out_samples pointer
    const outSamplesPtr = this.pcmPtr;
    const hash = this.exports.tts_checksum(len, seed >>> 0, outSamplesPtr) >>> 0;
    const samples = new Int32Array(this.exports.memory.buffer, outSamplesPtr, 1)[0];
    return { samples, hash };
  }

  /**
   * Create a two-way (duplex) streaming session backed by this engine.
   */
  createDuplexStream(options?: DuplexOptions): DuplexSession {
    return new DuplexSession(this, options);
  }
}

export function createEngine(options?: EngineOptions): Promise<SpeechEngine> {
  return SpeechEngine.create(options);
}
