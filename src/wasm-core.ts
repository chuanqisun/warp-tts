// SPDX-License-Identifier: Apache-2.0
// Minimal WebAssembly SIMD host core (shared by Synthesizer and the dedicated Web Worker)

import { resolveBackend } from "./capabilities.js";
import {
  DEFAULT_SEED,
  TTS_SAMPLE_RATE,
  type AudioChunk,
  type ResolvedBackend,
  type SpeechWord,
  type SynthesizeOptions,
  type SynthesizerOptions,
  type WasmLoader,
} from "./types.js";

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

const WAT_MEMORY_PAGES = 48; // 3 MB linear memory (covers SIMD128=47 & Relaxed=38 pages)
const MAX_TEXT_BYTES = 16380;
export const INV_I16 = 1 / 32768;

export const BACKEND_FILES: Record<ResolvedBackend, { host: string; kernels?: string }> = {
  "wat-relaxed": { host: "tts_wat_host_relaxed.wasm", kernels: "wat_kernels_relaxed.wasm" },
  "wat-simd128": { host: "tts_wat_host_simd128.wasm", kernels: "wat_kernels_simd128.wasm" },
  "c-relaxed": { host: "tts_c_relaxed.wasm" },
  "c-simd128": { host: "tts_c_simd128.wasm" },
};

export function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

const ESM_SH_WASM_RE = /^(?:\/v\d+)?\/((?:@[^/]+\/)?[^/]+@[^/]+)\/(?:(?:es\d{4}|esnext|denonext|node)\/)?(?:.*\/)?dist-wasm\/(.+)$/;

export function normalizeCdnWasmUrl(url: URL): URL {
  if (url.hostname !== "esm.sh") return url;
  const match = url.pathname.match(ESM_SH_WASM_RE);
  return match ? new URL(`/${match[1]}/dist-wasm/${match[2]}`, url.origin) : url;
}

function runtimeBaseUrl(): string {
  return (typeof document !== "undefined" && document.baseURI) || (typeof location !== "undefined" && location.href) || import.meta.url;
}

export function resolveUrlString(url?: string | URL): string | undefined {
  if (!url) return undefined;
  if (url instanceof URL) return url.href;
  try {
    return new URL(url, runtimeBaseUrl()).href;
  } catch {
    return url;
  }
}

function resolveDefaultWasmUrl(filename: string): URL {
  switch (filename) {
    case "tts_wat_host_relaxed.wasm":
      return normalizeCdnWasmUrl(new URL("../dist-wasm/tts_wat_host_relaxed.wasm", import.meta.url));
    case "wat_kernels_relaxed.wasm":
      return normalizeCdnWasmUrl(new URL("../dist-wasm/wat_kernels_relaxed.wasm", import.meta.url));
    case "tts_wat_host_simd128.wasm":
      return normalizeCdnWasmUrl(new URL("../dist-wasm/tts_wat_host_simd128.wasm", import.meta.url));
    case "wat_kernels_simd128.wasm":
      return normalizeCdnWasmUrl(new URL("../dist-wasm/wat_kernels_simd128.wasm", import.meta.url));
    case "tts_c_relaxed.wasm":
      return normalizeCdnWasmUrl(new URL("../dist-wasm/tts_c_relaxed.wasm", import.meta.url));
    case "tts_c_simd128.wasm":
      return normalizeCdnWasmUrl(new URL("../dist-wasm/tts_c_simd128.wasm", import.meta.url));
    default:
      return normalizeCdnWasmUrl(new URL(`../dist-wasm/${filename}`, import.meta.url));
  }
}

function resolveAssetUrl(filename: string, baseUrl?: string | URL): URL {
  if (!baseUrl) return resolveDefaultWasmUrl(filename);
  if (baseUrl instanceof URL) {
    return new URL(filename, baseUrl.href.endsWith("/") ? baseUrl : new URL(`${baseUrl.href}/`));
  }
  const dir = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return new URL(filename, new URL(dir, runtimeBaseUrl()));
}

async function defaultLoadWasm(filename: string, baseUrl?: string | URL): Promise<Uint8Array<ArrayBuffer>> {
  const url = resolveAssetUrl(filename, baseUrl);
  const proc = (globalThis as { process?: { versions?: { node?: string } } }).process;
  if (url.protocol === "file:" && typeof proc?.versions?.node === "string") {
    const fsSpec = "node:fs/promises";
    const urlSpec = "node:url";
    const [{ readFile }, { fileURLToPath }] = (await Promise.all([import(/* @vite-ignore */ fsSpec), import(/* @vite-ignore */ urlSpec)])) as [
      { readFile(p: string): Promise<Uint8Array> },
      { fileURLToPath(u: URL): string },
    ];
    const buf = await readFile(fileURLToPath(url));
    const copy = new Uint8Array(buf.byteLength);
    copy.set(buf);
    return copy;
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch WASM binary ${url.href}: HTTP ${resp.status}`);
  return new Uint8Array(await resp.arrayBuffer());
}

function buildUtf8ByteToCharMap(text: string, utf8Len: number): Int32Array {
  const map = new Int32Array(utf8Len + 1);
  let byteIdx = 0;
  for (let charIdx = 0; charIdx < text.length && byteIdx < utf8Len;) {
    const cp = text.codePointAt(charIdx)!;
    const byteUnits = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    for (let b = 0; b < byteUnits && byteIdx <= utf8Len; b++) map[byteIdx++] = charIdx;
    charIdx += cp > 0xffff ? 2 : 1;
  }
  while (byteIdx <= utf8Len) map[byteIdx++] = text.length;
  return map;
}

/** @internal Pure WASM synthesis host without streaming orchestration (keeps Web Worker bundle minimal). */
export class WasmCore {
  readonly backend: ResolvedBackend;
  readonly initMs: number;
  readonly encoder = new TextEncoder();

  private readonly exports: TtsWasmExports;
  private readonly textPtr: number;
  private readonly pcmPtr: number;
  private readonly timingsPtr: number;
  private utteranceCounter = 0;

  private constructor(backend: ResolvedBackend, exports: TtsWasmExports, initMs: number) {
    this.backend = backend;
    this.exports = exports;
    this.initMs = initMs;
    this.textPtr = exports.tts_text_ptr();
    this.pcmPtr = exports.tts_pcm_ptr();
    this.timingsPtr = exports.tts_word_timings_ptr();
  }

  static async create(options: SynthesizerOptions = {}): Promise<WasmCore> {
    const t0 = nowMs();
    const backend = resolveBackend(options.backend ?? "auto");
    const files = BACKEND_FILES[backend];
    const loader: WasmLoader = options.loadWasm ?? ((file) => defaultLoadWasm(file, options.wasmBaseUrl));

    let exports: TtsWasmExports;
    if (files.kernels) {
      const memory = new WebAssembly.Memory({ initial: WAT_MEMORY_PAGES });
      const [kernelBytes, hostBytes] = await Promise.all([loader(files.kernels), loader(files.host)]);
      const kernel = await WebAssembly.instantiate(kernelBytes, { env: { memory } });
      const host = await WebAssembly.instantiate(hostBytes, {
        env: { memory },
        wat: kernel.instance.exports as WebAssembly.ModuleImports,
      });
      exports = host.instance.exports as unknown as TtsWasmExports;
    } else {
      const result = await WebAssembly.instantiate(await loader(files.host), {});
      exports = result.instance.exports as unknown as TtsWasmExports;
    }

    exports.tts_init();
    return new WasmCore(backend, exports, nowMs() - t0);
  }

  writeText(text: string): number {
    const utf8 = this.encoder.encode(text);
    const len = Math.min(utf8.length, MAX_TEXT_BYTES);
    new Uint8Array(this.exports.memory.buffer, this.textPtr, len).set(len === utf8.length ? utf8 : utf8.subarray(0, len));
    return len;
  }

  readWordTimings(text: string, utf8Len: number, sampleOffset = 0, charOffset = 0, byteOffset = 0): SpeechWord[] {
    const count = this.exports.tts_word_count();
    if (count <= 0) return [];
    const raw = new Int32Array(this.exports.memory.buffer, this.timingsPtr, count * 4);
    const map = utf8Len === text.length ? null : buildUtf8ByteToCharMap(text, utf8Len);
    const timings: SpeechWord[] = new Array(count);
    const invMs = 1000 / TTS_SAMPLE_RATE;

    for (let i = 0; i < count; i++) {
      const b = i * 4;
      const bs = Math.max(0, Math.min(utf8Len, raw[b]));
      const be = Math.max(bs, Math.min(utf8Len, raw[b + 1]));
      const s0 = sampleOffset + raw[b + 2];
      const s1 = sampleOffset + raw[b + 3];
      const cs = map ? map[bs] : bs;
      const ce = map ? map[be] : be;
      timings[i] = {
        text: text.slice(cs, ce),
        byteStart: byteOffset + bs,
        byteEnd: byteOffset + be,
        charStart: charOffset + cs,
        charEnd: charOffset + ce,
        startSample: s0,
        endSample: s1,
        startMs: s0 * invMs,
        endMs: s1 * invMs,
      };
    }
    return timings;
  }

  cancel(): void {
    this.exports.tts_cancel();
  }

  synthesizeUnit(
    text: string,
    seed: number,
    signal: AbortSignal | undefined,
    sampleOffset: number,
    charOffset: number,
    byteOffset: number,
    outChunks: Int16Array[],
    outTimings: SpeechWord[],
  ): number {
    const len = this.writeText(text);
    if (this.exports.tts_begin(len, seed) < 0) return 0;
    let added = 0;
    while (true) {
      if (signal?.aborted) {
        this.exports.tts_cancel();
        break;
      }
      const n = this.exports.tts_step();
      if (n <= 0) break;
      outChunks.push(new Int16Array(this.exports.memory.buffer, this.pcmPtr, n).slice());
      added += n;
    }
    const ts = this.readWordTimings(text, len, sampleOffset, charOffset, byteOffset);
    for (let i = 0; i < ts.length; i++) outTimings.push(ts[i]);
    return added;
  }

  async *streamUnit(text: string, options: SynthesizeOptions = {}): AsyncGenerator<AudioChunk, void, void> {
    const trimmed = text.trim();
    const signal = options.signal;
    if (!trimmed || signal?.aborted) return;

    const utteranceId = ++this.utteranceCounter;
    const seed = (options.seed ?? DEFAULT_SEED) >>> 0;
    const tStart = nowMs();
    const len = this.writeText(trimmed);
    if (this.exports.tts_begin(len, seed) < 0) return;

    let lastPieceIdx = 0;
    const pullNext = () => {
      const tStep = nowMs();
      const n = this.exports.tts_step();
      const computeMs = nowMs() - tStep;
      if (n <= 0) return null;
      const pcm16 = new Int16Array(this.exports.memory.buffer, this.pcmPtr, n).slice();
      const pcm = new Float32Array(n);
      for (let i = 0; i < n; i++) pcm[i] = pcm16[i] * INV_I16;

      const pieceIdx = this.exports.tts_piece_index();
      let timings: SpeechWord[] | undefined;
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
        const next = pullNext();
        yield {
          pcm: current.pcm,
          pcm16: current.pcm16,
          sampleRate: TTS_SAMPLE_RATE,
          chunkIndex,
          utteranceId,
          text: trimmed,
          isFinal: next === null,
          computeMs: current.computeMs,
          ...(chunkIndex === 0 ? { ttfaMs } : {}),
          ...(current.timings !== undefined ? { timings: current.timings } : {}),
          ...(current.expectedTotalSamples !== undefined ? { expectedTotalSamples: current.expectedTotalSamples } : {}),
        };
        chunkIndex++;
        current = next;
        await Promise.resolve();
      }
    } finally {
      if (signal?.aborted) this.exports.tts_cancel();
    }
  }

  checksum(text: string, seed = DEFAULT_SEED): { samples: number; hash: number } {
    const len = this.writeText(text);
    const hash = this.exports.tts_checksum(len, seed >>> 0, this.pcmPtr) >>> 0;
    const samples = new Int32Array(this.exports.memory.buffer, this.pcmPtr, 1)[0];
    return { samples, hash };
  }
}
