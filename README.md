# Velox TTS

**A duplex-streaming WebAssembly SIMD128 and Relaxed SIMD neural speech engine for the browser.**

Browser speech synthesis usually forces a trade-off between cloud latency and heavy local runtimes. Velox TTS closes that gap with a greenfield WebAssembly engine written in both **modular WebAssembly Text Format (`.wat`)** and **modern C23**, paired with a zero-dependency TypeScript SDK, Web Worker offload, and a pitch-preserving WSOLA `AudioWorklet`.

By reusing the Apache-2.0 voice weights and CMUdict-derived English lexicon from [kantiai/kanti-tts](https://github.com/kantiai/kanti-tts), Velox preserves **50/50 bit-exact PCM parity** while compressing into **261.6 KB gzipped**. On modern CPUs, it reaches **303× real time** (**31.9× faster** than upstream `kanti-tts`) and emits the first audio tile in **0.64 ms**.

---

## Verified Benchmarks

Every backend was benchmarked via `npm run bench` on **Node v26.7.0 (V8 TurboFan)** and an **AMD Ryzen AI 9 HX PRO 370 (Zen 5, x86-64 AVX-VNNI)**. Each run synthesized the official 50-sentence parity corpus (**128.53 s** of 24 kHz mono speech, seed `0x5EED1234`), reporting the fastest of five warmed passes:

| Engine | Quality | Raw Size | Gzip Size | Parity | 50-Sent Time | Speed | vs `kanti-tts` | Median TTFA |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Velox WAT Relaxed SIMD** *(Approach 1B)* | Neural 24 kHz | 343.8 KB | **261.6 KB** | **50/50** | **424.9 ms** | **302.5× RT** | **31.9×** | **0.64 ms** |
| **Velox C23 Relaxed SIMD** *(Approach 2B)* | Neural 24 kHz | 355.6 KB | 261.9 KB | **50/50** | 445.5 ms | 288.5× RT | 30.5× | 0.68 ms |
| **Velox WAT Standard SIMD128** *(Approach 1A)* | Neural 24 kHz | 318.3 KB | **256.4 KB** | **50/50** | **673.2 ms** | **190.9× RT** | **20.2×** | **1.08 ms** |
| **Velox C23 Standard SIMD128** *(Approach 2A)* | Neural 24 kHz | 339.8 KB | 258.5 KB | **50/50** | 801.2 ms | 160.4× RT | 16.9× | 1.43 ms |
| `kanti-tts` v1.0.0 *(upstream `-Oz` scalar)* | Neural 24 kHz | 259.0 KB | 238.4 KB | 50/50 | 13,566.6 ms | 9.5× RT | 1.0× | 43.41 ms |
| `sam-js` v0.3.1 *(1982 retro formant JS)* | Formant 22 kHz | 20.9 KB | 10.0 KB | n/a | 147.6 ms | 1046.3× RT | non-neural | 1.44 ms |

These figures reflect full end-to-end synthesis, including text normalization and G2P:
- **Median TTFA** measures time to the first playable audio chunk across ten short scrubbing phrases. Velox streams 64 ms tiles progressively, whereas `sam-js` renders complete phrases synchronously.
- **Excluded alternatives:** Other browser engines either exceed the `< 5 MB` web footprint or lack modern ESM support, including `espeak-ng` WASM (~19 to 25 MB), Piper ONNX voices (~15 to 65 MB), Kokoro ONNX (~80+ MB), and `mespeak` (legacy 2016 GPL global script).

---

## Two Engine Approaches: Hand-Written WAT vs. Modern C23

Velox builds, tests, and benchmarks two independent kernel implementations side by side, guaranteeing bit-exact output across all four targets.

### Approach 1: Modular Hand-Written WebAssembly Text Format (`.wat`)

Hand-written `.wat` gives direct control over V8 TurboFan register allocation and SIMD instruction selection. To keep the kernels maintainable without adding runtime overhead, a tiny macro assembler ([`scripts/wat-assemble.mjs`](scripts/wat-assemble.mjs)) merges eleven focused source files (1,495 lines total, down from 2,725 monolithic lines) and pipes the result straight into Bytecode Alliance [`wasm-tools` 1.264.0](https://github.com/bytecodealliance/wasm-tools) for parsing and validation:

- **Entry manifests:** [`native/wat-engine/relaxed.wat`](native/wat-engine/relaxed.wat) and [`native/wat-engine/simd128.wat`](native/wat-engine/simd128.wat), linked over a shared 48-page `WebAssembly.Memory`.
- **Shared modules (`native/wat-engine/common/`):** `macros.wat` (inline `HSUM4`, `GELU4`, `S32_4`, `QUANT_ROUND4`), `math.wat`, `dwconv.wat`, `fft.wat`, and `vocoder.wat`.
- **Target kernels:** `native/wat-engine/relaxed/{gemm,quant}.wat` and `native/wat-engine/simd128/{gemm,quant}.wat`.

This low-level layout outperforms Clang 23 by **19.0% on Standard SIMD128** and **4.8% on Relaxed SIMD** through five optimizations:

1. **Zero XMM register spills in V8 TurboFan:** Because x86-64 exposes 15 allocatable XMM registers, keeping per-frame quantization scales and zero-point biases in scalar registers holds `gemm_4x2` to 11 live `v128` locals (and `gemm_up_gelu_max` to 13), eliminating stack spills inside inner MAC loops.
2. **L1D-resident loop interchange:** Iterating output panels on the outer loop and tiled frames on the inner loop keeps each 640 B to 2.6 KB weight panel resident in L1D across all eight decoder frames, cutting L2 traffic fourfold.
3. **Unrolled `K=160` decoder up-projection:** Interleaving `GELU(u0)` and `GELU(u1)` with paired 64-bit `{val, diff}` lookup loads removes loop branches and exploits Relaxed SIMD instructions that Clang 23 omits (`i32x4.relaxed_trunc_f32x4_s`, `i32x4.relaxed_laneselect`, and bit-exact power-of-two `f32x4.relaxed_madd`).
4. **Fused depthwise convolution and LayerNorm:** Unrolling the `k=7` convolution accumulates the channel mean on the fly, dropping an entire pass over the activation buffer while preserving exact left-to-right IEEE-754 summation order.
5. **Inlined 4-wide SOA Radix-4 FFT and spectral synthesis:** Keeping the inner vocoder transforms inline removes V8 call-boundary overhead across every 8-frame tile.

### Approach 2: Modern C23 (`wasi-sdk-35.0` / Clang 23.1.6)

The C23 reference engine compiles [`native/c-engine/velox_c.c`](native/c-engine/velox_c.c) and [`native/c-engine/velox_math.h`](native/c-engine/velox_math.h) with freestanding flags (`-std=c23 -O3 -flto -msimd128 [-mrelaxed-simd] -mbulk-memory -mnontrapping-fptoint -msign-ext -ffp-contract=off`). Both approaches share the same algorithmic foundation:

- **One-time weight unpacking:** At `velox_init()`, 4-bit weights unpack into contiguous 4-row panels (`int8` biased `[0..15]` for `i32x4.relaxed_dot_i8x16_i7x16_add_s`, or `int16` for `i32x4.dot_i16x8_s`).
- **Tile-batched vocoder:** Each tile processes eight frames at once using 4-wide SOA Radix-4 1024-point FFTs, 4×4 SIMD transposes, zero-border skipping, and vectorized overlap-add emission.
- **Pull-based streaming state machine:** Exporting `velox_begin`, `velox_step`, and `velox_cancel` produces ~64 ms PCM tiles and enables sub-millisecond mid-utterance cancellation.
- **Exact cold host word timings:** Right after `encode()` predicts per-phoneme durations, four cold host exports (`velox_word_count`, `velox_word_timings_ptr`, `velox_total_samples`, `velox_piece_index`) expose every word's 24 kHz sample span with zero impact on SIMD kernel speed.

---

## TypeScript SDK

### Duplex Streaming and Instant Cancellation

Applications that stream incremental text tokens can pipe words into a duplex session while consuming 24 kHz audio chunks asynchronously:

```ts
import { VeloxEngine, VeloxAudioPlayer } from 'velox-tts';

// Loads WAT Relaxed SIMD when supported, falling back to WAT SIMD128.
// Use VeloxWorkerClient.create() in browsers to keep synthesis off the main thread.
const engine = await VeloxEngine.create({ backend: 'auto' });
const player = new VeloxAudioPlayer();
await player.unlock(); // invoke inside a user gesture

const duplex = engine.createDuplexStream({
  mode: 'stream', // or 'scrub' for immediate preemption
  onCancel: () => player.clear(), // click-free 4 ms AudioWorklet fade-out
});

void (async () => {
  for await (const chunk of duplex) {
    player.enqueue(chunk.pcm, chunk.sampleRate, true);
  }
})();

duplex.push('Real-time ');
duplex.push('WebAssembly ');
duplex.push('speech streaming.');

// Abort in-flight audio in under 1 ms and speak new text immediately:
duplex.replace('Instant cancellation works cleanly.');
duplex.end();
```

### Real-Time Scrubbable Speech (`VeloxScrubber`)

For interactive reading surfaces, `VeloxScrubber` pairs native `Intl.Segmenter` sentence boundaries with exact encoder word timestamps and a continuous `AudioWorklet` document timeline. Whole passages pre-warm silently in the background, so speech glides forward with pitch-preserving WSOLA (`1.15×` to `2.6×`), skims cleanly across lines with pause compression (`2.6×` to `6.2×`), and warps across entire documents in under 300 ms:

```ts
import { VeloxWorkerClient, VeloxAudioPlayer, VeloxScrubber } from 'velox-tts';

const synth = await VeloxWorkerClient.create({ backend: 'auto' });
const player = new VeloxAudioPlayer();
await player.unlock();

const scrubber = new VeloxScrubber(synth, player, {
  baseRate: 1.0,
  prewarm: true,
  onState: ({ playheadWordIndex, targetWordIndex, rate, mode }) => {
    // Drive synchronized playhead highlights at 30 to 60 Hz
  },
});

const doc = scrubber.setDocument('Neural speech becomes a live, scrubbable medium.');
scrubber.syncPlayer();
scrubber.scrubToWord(0, { immediate: true }); // Snap to word 0 with a 16 ms equal-power crossfade
scrubber.scrubToWord(4);                      // Smoothly accelerate via pitch-preserving WSOLA
```

Low-level calls to `synthesize()` and `synthesizeStream()` also expose exact `timings: WordTiming[]` (delivered immediately on `chunkIndex === 0` alongside `expectedTotalSamples`).

---

## Quick Start

```bash
# Install dependencies
npm install

# Run all 31 Vitest tests (4-backend parity, host word timings, WSOLA/warp DSP, scrubber, duplex, WAT assembler)
npm test

# Benchmark against upstream kanti-tts and sam-js
npm run bench

# Build the TypeScript SDK (dist/)
npm run build:lib

# Start the interactive Vite web demo
npm run dev:demo

# Build the production web demo (demo/dist/)
npm run build:demo
```

To recompile all four `.wasm` targets from C23 and `.wat` sources, bootstrap the prebuilt Linux x86_64 toolchain (`wasi-sdk-35.0`, `wasm-tools 1.264.0`, and `binaryen`) into `.tools/`:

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
├── dist-wasm/           # Compiled and validated .wasm artifacts (all 4 backends)
├── src/                 # TypeScript SDK (engine, duplex, worker, AudioWorklet, scrubber, segmenter)
├── tests/               # Vitest suites and 50-sentence parity fixtures
├── benchmarks/          # Benchmark harness vs. kanti-tts and sam-js
├── demo/                # Minimalist Vite Vanilla TypeScript scrubbable speech demo
├── scripts/             # Toolchain bootstrap, WAT macro assembler, and WASM build script
├── LICENSE              # Apache-2.0
├── NOTICE               # Upstream Kanti AI and CMUdict attribution
└── CMUDICT-LICENSE      # CMU Pronouncing Dictionary BSD-style notice
```

---

## License and Attribution

Velox TTS is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)) and hosted at [https://github.com/chuanqisun/velox-tts](https://github.com/chuanqisun/velox-tts).

The project reuses the Apache-2.0 acoustic weights (`native/common/kt_weights.h`) and English grapheme-to-phoneme tables (`native/common/g2p*`) from **Kanti Tiny** ([https://github.com/kantiai/kanti-tts](https://github.com/kantiai/kanti-tts), Copyright 2026 Kanti AI) without using the Kanti name or logo. Its pronunciation tables derive from the **CMU Pronouncing Dictionary** (Copyright © 1993 to 2015 Carnegie Mellon University). Full redistribution notices appear in [`NOTICE`](NOTICE) and [`CMUDICT-LICENSE`](CMUDICT-LICENSE).
