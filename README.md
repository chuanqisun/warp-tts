# Velox TTS

**High-performance, duplex-streaming WebAssembly SIMD128 & Relaxed SIMD text-to-speech engine for the modern web.**

Velox TTS is a greenfield, web-optimized neural TTS engine built from scratch in both **hand-written WebAssembly Text Format (`.wat`)** and **modern C23**, paired with a zero-dependency TypeScript duplex streaming SDK, dedicated Web Worker offload, lock-free `AudioWorklet` ring buffer, and an interactive `Intl.Segmenter` real-time word-scrubbing web demo.

It reuses the compact Apache-2.0 voice weights and CMUdict-derived English G2P lexicon from [kantiai/kanti-tts](https://github.com/kantiai/kanti-tts) while achieving **31.9× higher throughput** (**302.5× real-time**, **0.64 ms median TTFA**) and **50/50 bit-exact PCM parity** in **261.6 KB gzipped**.

---

## Verified Benchmarks

Measured via `npm run bench` on **Node v26.7.0 (V8 TurboFan)**, **AMD Ryzen AI 9 HX PRO 370 (Zen 5, x86-64 AVX-VNNI)** across the official 50-sentence parity corpus (**128.53 s** of 24 kHz mono speech, seed `0x5EED1234`, best of 5 warmed runs):

| Engine | Quality | Raw Size | Gzip Size | Parity | 50-Sent Time | Speed | vs `kanti-tts` | Median TTFA |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Velox WAT Relaxed SIMD** *(Approach 1B)* | Neural 24 kHz | 343.8 KB | **261.6 KB** | **50/50** | **424.9 ms** | **302.5× RT** | **31.9×** | **0.64 ms** |
| **Velox C23 Relaxed SIMD** *(Approach 2B)* | Neural 24 kHz | 355.6 KB | 261.9 KB | **50/50** | 445.5 ms | 288.5× RT | 30.5× | 0.68 ms |
| **Velox WAT Standard SIMD128** *(Approach 1A)* | Neural 24 kHz | 318.3 KB | **256.4 KB** | **50/50** | **673.2 ms** | **190.9× RT** | **20.2×** | **1.08 ms** |
| **Velox C23 Standard SIMD128** *(Approach 2A)* | Neural 24 kHz | 339.8 KB | 258.5 KB | **50/50** | 801.2 ms | 160.4× RT | 16.9× | 1.43 ms |
| `kanti-tts` v1.0.0 *(upstream `-Oz` scalar)* | Neural 24 kHz | 259.0 KB | 238.4 KB | 50/50 | 13,566.6 ms | 9.5× RT | 1.0× | 43.41 ms |
| `sam-js` v0.3.1 *(1982 retro formant JS)* | Formant 22 kHz | 20.9 KB | 10.0 KB | n/a | 147.6 ms | 1046.3× RT | non-neural | 1.44 ms |

**Notes:**
- The Velox TypeScript SDK (`dist/index.js`) adds only **8.8 KB gzipped**.
- **Median TTFA** is the median Time-To-First-Audio chunk across 10 short hover-scrubbing words/phrases (Velox streams 64 ms audio tiles progressively; `sam-js` synthesizes full phrases synchronously).
- Other browser TTS engines evaluated and excluded for exceeding the `<5 MB` web footprint or lacking modern ESM support: `espeak-ng` WASM (~19–25 MB), Piper ONNX voices (~15–65 MB), Kokoro ONNX (~80+ MB), and `mespeak` (legacy 2016 GPL global script).

---

## Two Engine Approaches: Hand-Written WAT vs Modern C23

Velox ships and benchmarks both approaches side-by-side with 100% bit-exact parity:

### Approach 1 — Modular Hand-Written WebAssembly Text Format (`.wat`)
- **Toolchain:** Zero-overhead macro/module assembler ([`scripts/wat-assemble.mjs`](scripts/wat-assemble.mjs)) piped directly into Bytecode Alliance [`wasm-tools` 1.264.0](https://github.com/bytecodealliance/wasm-tools) (`wasm-tools parse -` + `wasm-tools validate --features=simd[,relaxed-simd]`) — zero C middle-end or Binaryen passes on the hot kernels.
- **Modular layout (1,495 lines across 11 small files, down from 2,725 monolithic lines):**
  - Entry manifests: [`native/wat-engine/relaxed.wat`](native/wat-engine/relaxed.wat), [`native/wat-engine/simd128.wat`](native/wat-engine/simd128.wat) (linked over shared 48-page `WebAssembly.Memory`).
  - Shared modules (`native/wat-engine/common/`): `macros.wat` (inline `HSUM4`, `GELU4`, `S32_4`, `QUANT_ROUND4`), `math.wat`, `dwconv.wat`, `fft.wat`, `vocoder.wat`.
  - Target kernels: `native/wat-engine/relaxed/{gemm,quant}.wat` and `native/wat-engine/simd128/{gemm,quant}.wat`.
- **Why hand-written WAT beats Clang 23 (+19.0% on SIMD128, +4.8% on Relaxed SIMD):**
  1. **Zero XMM register spills in V8 TurboFan:** x86-64 exposes 15 allocatable XMM registers to V8. Keeping per-frame quantization scales (`sx0`/`sx1`) and zero-point biases (`bx0`/`bx1`) in scalar registers leaves `gemm_4x2` at strictly 11 live `v128` locals (and `gemm_up_gelu_max` at 13), completely eliminating stack spills in inner MAC loops.
  2. **L1D-resident loop interchange (`o` outer / `j` inner) in `gemm_4x2`:** Each 640 B–2.6 KB 4-output panel stays resident in L1D across all 8 tiled decoder frames, cutting L2 traffic 4×.
  3. **Zero-branch unrolled `K=160` decoder up-projection** with interleaved `GELU(u0)`/`GELU(u1)`, pure-SIMD table address calculation (`i32x4.add(i32x4.shl(idx, 3), splat(gpair))`), paired 64-bit `{val, diff}` table loads (`v128.load64_zero` + `v128.load64_lane`), and Relaxed SIMD instructions Clang 23 does not emit (`i32x4.relaxed_trunc_f32x4_s`, `i32x4.relaxed_laneselect`, and bit-exact power-of-two `f32x4.relaxed_madd(u, 64, 384)`).
  4. **Fused depthwise-conv + exact-order LayerNorm:** Unrolled `k=7` convolution accumulates `mu` on the fly (eliminating an entire pass over `tp`) and vectorizes mean-subtraction/squaring while preserving exact left-to-right IEEE-754 summation order.
  5. **Hand-inlined 4-wide SOA Radix-4 FFT & interleaved `f_exp4` spectral synthesis** avoiding V8 call-boundary overhead.

### Approach 2 — Modern C23 (`wasi-sdk-35.0` / Clang 23.1.6)
- **Toolchain:** `clang --target=wasm32 -nostdlib -ffreestanding -std=c23 -O3 -flto -msimd128 [-mrelaxed-simd] -mbulk-memory -mnontrapping-fptoint -msign-ext -ffp-contract=off`.
- **Files:** [`native/c-engine/velox_c.c`](native/c-engine/velox_c.c), [`native/c-engine/velox_math.h`](native/c-engine/velox_math.h).
- **Shared algorithmic wins across both approaches:**
  - 4-bit weights unpacked once at `velox_init()` into contiguous 4-row panels (`int8` biased `[0..15]` for `i32x4.relaxed_dot_i8x16_i7x16_add_s`, `int16` for `i32x4.dot_i16x8_s`).
  - Tile-batched vocoder (`J=8` frames per tile) using 4-wide SOA Radix-4 1024-pt FFTs, 4×4 SIMD transposes, zero-border skip, and vectorized OLA emission.
  - Pull-based streaming state machine (`velox_begin` / `velox_step` / `velox_cancel`) emitting ~64 ms PCM tiles for sub-millisecond mid-utterance cancellation.

---

## Duplex Streaming & Cancellation API

```ts
import {
  VeloxEngine,
  VeloxWorkerClient,
  VeloxAudioPlayer,
} from 'velox-tts';

// 1. Load fastest supported backend automatically (WAT Relaxed SIMD -> WAT SIMD128)
//    Use VeloxWorkerClient.create() in browsers to keep synthesis off the main thread.
const engine = await VeloxEngine.create({ backend: 'auto' });
const player = new VeloxAudioPlayer();
await player.unlock(); // call inside a user gesture

// 2. Open a two-way (duplex) text -> audio stream with instant cancellation
const duplex = engine.createDuplexStream({
  mode: 'stream', // or 'scrub' for instant hover preemption
  onCancel: () => player.clear(), // click-free 4 ms AudioWorklet fade-out
});

// Consume progressive 24 kHz audio chunks (AsyncIterable or Web Streams `duplex.readable`)
void (async () => {
  for await (const chunk of duplex) {
    player.enqueue(chunk.pcm, chunk.sampleRate, true);
  }
})();

// Push incremental words/tokens as they arrive (or pipeFrom(asyncIterable / ReadableStream))
duplex.push('Real-time ');
duplex.push('WebAssembly ');
duplex.push('speech streaming.');

// Cancel in-flight audio immediately (<1 ms) and jump to new text:
duplex.replace('Instant cancellation works cleanly!');

// Close cleanly when done
duplex.end();
```

### Lossless Real-Time `Intl.Segmenter` Speech Scrubbing & Host Word Timings

Velox exports exact per-word 24 kHz sample timestamps (`WordTiming[]`) from the encoder's own duration vector with zero SIMD kernel overhead, paired with an addressable `AudioWorklet` timeline supporting **pitch-preserving WSOLA time-scaling** (`0.55×..2.15×`, bit-exact `1.0×` COLA passthrough) and **18 ms equal-power crossfade seeks**:

```ts
import { VeloxWorkerClient, VeloxAudioPlayer, VeloxScrubber } from 'velox-tts';

const synth = await VeloxWorkerClient.create({ backend: 'auto' });
const player = new VeloxAudioPlayer();
await player.unlock();

const scrubber = new VeloxScrubber(synth, player, {
  baseRate: 1.0,
  elasticCatchUp: true, // smoothly speeds up 1..4 words ahead without chopping syllables
  onState: ({ playheadWordIndex, targetWordIndex, rate, mode }) => {
    // Sync 30 Hz spoken playhead highlight + elastic catch-up halo
  },
});

const doc = scrubber.setDocument('Hover any word to start speaking, then glide forward to scrub.');
scrubber.scrubToWord(0);                      // Streams full sentence + prefetches next sentence
scrubber.scrubToWord(3);                      // Elastic WSOLA catch-up (natural pitch, zero cuts)
scrubber.scrubToWord(1, { immediate: true }); // Instant 18 ms equal-power acoustic-valley crossfade
```

Low-level `synthesize()` / `synthesizeStream()` also expose exact `timings: WordTiming[]` (available on `chunkIndex === 0` alongside `expectedTotalSamples`).

---

## Quick Start

```bash
# Install dependencies
npm install

# Run all 27 Vitest tests (4-backend 50/50 parity, host word timings, WSOLA/crossfade DSP, scrubber, duplex streaming, Intl.Segmenter, WAT assembler)
npm test

# Run full benchmark suite against original kanti-tts and sam-js
npm run bench

# Build the TypeScript SDK (dist/)
npm run build:lib

# Launch the interactive Vite Vanilla TypeScript word-scrubbing web demo
npm run dev:demo

# Build the production web demo (demo/dist/)
npm run build:demo
```

To rebuild the `.wasm` binaries from C23 and `.wat` sources (downloads prebuilt Linux x86_64 `wasi-sdk-35.0`, `wasm-tools 1.264.0`, and `binaryen` into `.tools/`):

```bash
npm run setup:tools
npm run build:wasm
```

---

## Repository Structure

```text
velox-tts/
├── native/
│   ├── common/          # Apache-2.0 voice weights (kt_weights.h), CMUdict G2P, freestanding libc
│   ├── c-engine/        # Approach 2: Modern C23 SIMD128 & Relaxed SIMD engine
│   └── wat-engine/      # Approach 1: Modular hand-written WAT (common/, relaxed/, simd128/)
├── dist-wasm/           # Compiled & validated .wasm artifacts (all 4 backends)
├── src/                 # TypeScript SDK (engine, duplex, worker, AudioWorklet, Intl.Segmenter)
├── tests/               # Vitest suites + 50-sentence reference fixtures
├── benchmarks/          # Benchmark harness vs kanti-tts and sam-js
├── demo/                # Vite Vanilla TypeScript real-time hover scrubbing web app
├── scripts/             # Toolchain bootstrap, WAT macro assembler, & WASM build script
├── LICENSE              # Apache-2.0
├── NOTICE               # Upstream Kanti AI & CMUdict attribution
└── CMUDICT-LICENSE      # CMU Pronouncing Dictionary BSD-style notice
```

---

## License & Attribution

Velox TTS is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

This project reuses the Apache-2.0 licensed voice model weights (`native/common/kt_weights.h`) and English grapheme-to-phoneme lexicon/rules (`native/common/g2p*`) from **Kanti Tiny** ([https://github.com/kantiai/kanti-tts](https://github.com/kantiai/kanti-tts), Copyright 2026 Kanti AI) without using the Kanti name or logo.

The English pronunciation tables were derived from the **CMU Pronouncing Dictionary** (Copyright © 1993–2015 Carnegie Mellon University). Full attribution and required redistribution notices are preserved in [`NOTICE`](NOTICE) and [`CMUDICT-LICENSE`](CMUDICT-LICENSE).
