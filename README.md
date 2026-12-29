<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <img src="assets/logo.svg" alt="Warp" width="76" />
  </picture>
  <h1>Warp</h1>
  <p><strong>Faster-than-light speech synthesis for the web.</strong></p>
  <p>
    <img src="assets/hero-engine.jpg" alt="Warp 3D precision mechanical acoustic engine" width="760" />
  </p>
</div>

Warp is a local WebAssembly neural speech engine built for the browser. It synthesizes 24 kHz English voice at **300× real time** with **sub-millisecond time to first audio**, fits in **262 KB gzipped**, and streams audio progressively with zero server round trips.

---

## Getting Started

### Minimal Browser Page (`esm.sh`)

You can run Warp directly in a plain HTML page with no bundler or build step (see [`examples/minimal.html`](examples/minimal.html)):

```html
<!doctype html>
<html>
  <body>
    <textarea id="text">Faster-than-light speech synthesis running directly in your browser.</textarea>
    <br />
    <button id="speak">Speak</button>

    <script type="module">
      import { SpeechEngine, AudioPlayer } from 'https://esm.sh/warp-tts';

      const engine = await SpeechEngine.create();
      const player = new AudioPlayer();

      document.getElementById('speak').onclick = async () => {
        await player.unlock();
        player.clear();
        await player.playStream(engine.synthesizeStream(text.value));
      };
    </script>
  </body>
</html>
```

### Package Install and Duplex Streaming

Install the package when building with Vite, esbuild, or Node:

```bash
npm install warp-tts
```

When text arrives incrementally, open a duplex session to stream words in while audio tiles stream out. Calling `replace()` or `cancel()` aborts in-flight synthesis between 64 ms tiles and fades out the `AudioWorklet` cleanly:

```ts
import { SpeechEngine, AudioPlayer } from 'warp-tts';

const engine = await SpeechEngine.create();
const player = new AudioPlayer();
await player.unlock();

const duplex = engine.createDuplexStream({
  onCancel: () => player.clear(),
});

void (async () => {
  for await (const chunk of duplex) {
    player.enqueue(chunk.pcm, chunk.sampleRate, true);
  }
})();

duplex.push('Real-time speech ');
duplex.push('directly in the browser.');
duplex.end();
```

In browser apps that synthesize continuously alongside animations, swap `SpeechEngine.create()` for `WorkerClient.create()` to keep WebAssembly execution off the main thread.

---

## Nuance

### Two Independent Kernels, One Bit-Exact Output

Warp compiles and validates two separate WebAssembly SIMD engines against the same 4-bit quantized weights and English grapheme-to-phoneme lexicon:

1. **Modular hand-written WebAssembly Text Format (`.wat`):** Eleven small modules under `native/wat-engine/` assemble with zero overhead into `wat_kernels_{relaxed,simd128}.wasm`. Hand-tuned register budgets eliminate V8 TurboFan XMM spills inside 4×2 GEMM panels, interchange loops to keep weights L1D-resident across eight tiled frames, inline 4-wide SOA Radix-4 FFTs, and use Relaxed SIMD instructions that Clang 23 does not emit.
2. **Modern C23 (`wasi-sdk-35.0` / Clang 23.1.6):** A freestanding reference engine in `native/c-engine/tts_engine.c` shares the same weight unpacking, tile-batched vocoder, and pull-based streaming state machine.

At initialization, `SpeechEngine.create()` probes browser support for WebAssembly Relaxed SIMD and Standard SIMD128, selecting the fastest available backend automatically.

### Progressive Tiles, Exact Timings, and Clean Separation

Because synthesis runs as a pull-based state machine (`tts_begin`, `tts_step`, `tts_cancel`), audio emits in ~64 ms tiles rather than waiting for a full sentence. Right after the encoder predicts phoneme durations, the host exports exact 24 kHz word boundaries (`WordTiming[]`) on the very first chunk (`chunkIndex === 0`) without touching any SIMD kernel.

Browser playback runs through a self-contained `AudioWorklet` (`AudioPlayer`) that resamples 24 kHz PCM to the hardware output rate and supports ring-buffered streaming, pitch-preserving WSOLA playback rates (`0.45×` to `4.5×`), and equal-power crossfade seeks. Higher-level interactive features, such as `Intl.Segmenter` text splitting and real-time scrubbing, stay cleanly outside the core library inside [`demo/`](demo/).

### Browser Requirements and Trade-offs

- **SIMD128 required:** Warp targets modern browsers and runtimes with WebAssembly SIMD128 (Chrome 91+, Firefox 89+, Safari 16.4+, Node 16+), accelerating further when Relaxed SIMD is present.
- **English voice model:** The bundled 4-bit acoustic model and CMUdict-derived G2P lexicon are English-only and prioritize ultra-low footprint (~262 KB gzipped) and sub-millisecond latency over multi-speaker variety.
- **Audio autoplay policy:** Browsers require `await player.unlock()` inside a click or tap handler before emitting sound.

---

## Benchmarks

Measured via `npm run bench` on **Node v26.7.0 (V8 TurboFan)** and an **AMD Ryzen AI 9 HX PRO 370 (Zen 5, x86-64 AVX-VNNI)**. Every run synthesizes the official 50-sentence parity corpus (**128.53 s** of 24 kHz mono speech, seed `0x5EED1234`), reporting the fastest of five warmed passes:

| Engine | Quality | Raw Size | Gzip Size | Parity | 50-Sent Time | Speed | vs `kanti-tts` | Median TTFA |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Warp WAT Relaxed SIMD** *(Approach 1B)* | Neural 24 kHz | 343.8 KB | **261.6 KB** | **50/50** | **422.9 ms** | **303.9× RT** | **32.1×** | **0.64 ms** |
| **Warp C23 Relaxed SIMD** *(Approach 2B)* | Neural 24 kHz | 355.6 KB | 261.9 KB | **50/50** | 448.6 ms | 286.5× RT | 30.2× | 0.68 ms |
| **Warp WAT Standard SIMD128** *(Approach 1A)* | Neural 24 kHz | 318.3 KB | **256.4 KB** | **50/50** | **676.1 ms** | **190.1× RT** | **20.1×** | **1.08 ms** |
| **Warp C23 Standard SIMD128** *(Approach 2A)* | Neural 24 kHz | 339.8 KB | 258.5 KB | **50/50** | 822.4 ms | 156.3× RT | 16.5× | 1.43 ms |
| `kanti-tts` v1.0.0 *(upstream `-Oz` scalar)* | Neural 24 kHz | 259.0 KB | 238.4 KB | 50/50 | 13,566.6 ms | 9.5× RT | 1.0× | 43.41 ms |
| `sam-js` v0.3.1 *(1982 retro formant JS)* | Formant 22 kHz | 20.9 KB | 10.0 KB | n/a | 147.6 ms | 1046.3× RT | non-neural | 1.44 ms |

Median TTFA measures time to the first audio chunk across ten short phrases. Larger browser engines, including `espeak-ng` WASM (~19 to 25 MB), Piper ONNX voices (~15 to 65 MB), and Kokoro ONNX (~80+ MB), exceed the `< 5 MB` web footprint evaluated here.

---

## Development

```bash
npm install          # Install dev dependencies
npm test             # Run all 32 Vitest tests (4-backend parity, timings, WSOLA, duplex, demo)
npm run bench        # Run benchmark suite vs. kanti-tts and sam-js
npm run build:lib    # Build ESM library and TypeScript declarations (dist/)
npm run dev:demo     # Launch the interactive scrubbable speech demo
npm run build:demo   # Build the production demo (demo/dist/)
```

To rebuild all four `.wasm` binaries from C23 and `.wat` sources into `dist-wasm/`:

```bash
npm run setup:tools
npm run build:wasm
```

---

## License and Attribution

Warp is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

It reuses the Apache-2.0 voice weights (`native/common/kt_weights.h`) and English G2P tables (`native/common/g2p*`) from **Kanti Tiny** ([https://github.com/kantiai/kanti-tts](https://github.com/kantiai/kanti-tts), Copyright 2026 Kanti AI) without using the Kanti name or logo. Its pronunciation tables derive from the **CMU Pronouncing Dictionary** (Copyright © 1993 to 2015 Carnegie Mellon University). Full redistribution notices appear in [`NOTICE`](NOTICE) and [`CMUDICT-LICENSE`](CMUDICT-LICENSE).
