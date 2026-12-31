<p align="center">
  <img src="assets/hero-pipeline.jpg" alt="warp-tts: Faster-than-light speech synthesis for the web" width="100%" />
</p>

Warp TTS runs local neural speech synthesis directly in your browser using WebAssembly SIMD. It synthesizes 24 kHz English voice at **300× real time** with **sub-millisecond time to first audio**, fits in **262 KB gzipped**, and streams audio progressively with zero server round trips.

**[Live demo](https://chuanqisun.github.io/warp-tts/)**

## Getting Started

Read the **[API Reference](docs/API.md)** for full options, types, iOS audio guidance, and composition patterns.

### Minimal Browser Page (`esm.sh`)

To try Warp TTS with no bundler or build step, import directly from `esm.sh`. See [`minimal.html`](https://github.com/chuanqisun/warp-tts/blob/master/demo/public/minimal.html), or [try it live](https://chuanqisun.github.io/warp-tts/minimal.html).

```html
<!doctype html>
<html>
  <body>
    <textarea id="text">Faster-than-light speech synthesis running directly in your browser.</textarea>
    <br />
    <button id="speak">Speak</button>

    <script type="module">
      import { Synthesizer, Speaker } from "https://esm.sh/warp-tts";

      const tts = await Synthesizer.create();
      const speaker = new Speaker();

      document.getElementById("speak").onclick = () => {
        if ("audioSession" in navigator) navigator.audioSession.type = "playback";
        speaker.stop();
        void speaker.play(tts.stream(text.value));
      };
    </script>
  </body>
</html>
```

### Install and Modular Entry Points

For Vite, esbuild, or Node.js projects, install Warp TTS from npm:

```bash
npm install warp-tts
```

Warp TTS divides synthesis, audio playback, and worker orchestration into four focused subpaths (`warp-tts/engine`, `warp-tts/audio`, `warp-tts/worker`, and `warp-tts/worker-host`) plus the root `warp-tts` barrel, mirroring `warp-stt` with zero symbol collisions. Because `warp-tts/engine` has zero DOM or Web Audio dependencies, you can synthesize raw 24 kHz PCM in Node.js or route audio into your own Web Audio graph. Static `new URL(..., import.meta.url)` asset paths bundle automatically in Vite, resolve from disk in Node, and load natively from `esm.sh`.

When text arrives incrementally from an LLM, pass the `AsyncIterable<string>` directly to `tts.stream(tokens)`, or open an imperative `SynthesisSession` via `tts.createSession()` for manual `push()` and barge-in `cancel()`. Audio-clock backpressure in `Speaker.play()` coalesces fast token bursts into complete sentences while audio plays:

```ts
import { Synthesizer } from "warp-tts/engine";
import { Speaker } from "warp-tts/audio";

const tts = await Synthesizer.create();
const speaker = new Speaker();
await speaker.unlock();

const session = tts.createSession({ onCancel: () => speaker.stop() });
const playback = speaker.play(session);

session.push("Real-time speech ");
session.push("directly in the browser.");
session.end();

await playback;
session.dispose();
```

To keep WebAssembly off the main thread in interactive apps, swap `Synthesizer.create()` for `WorkerSynthesizer.create()`. Both classes implement the identical `SpeechSynthesizer` contract:

```ts
import { WorkerSynthesizer } from "warp-tts/worker";
import TtsWorker from "warp-tts/worker-host?worker";

const tts = await WorkerSynthesizer.create({ worker: () => new TtsWorker() });
```

## Architecture

### Two Independent Kernels, One Bit-Exact Output

Warp TTS compiles and validates two separate WebAssembly SIMD engines against the same 4-bit quantized weights and English grapheme-to-phoneme lexicon:

1. **Modular hand-written WebAssembly Text Format (`.wat`):** Eleven small modules under `native/wat-engine/` assemble with zero overhead into `wat_kernels_{relaxed,simd128}.wasm`. Hand-tuned register budgets eliminate V8 TurboFan XMM spills inside 4×2 GEMM panels, interchange loops to keep weights L1D-resident across eight tiled frames, inline 4-wide SOA Radix-4 FFTs, and use Relaxed SIMD instructions that Clang 23 does not emit.
2. **Modern C23 (`wasi-sdk-35.0` / Clang 23.1.6):** A freestanding reference engine in `native/c-engine/tts_engine.c` shares the same weight unpacking, tile-batched vocoder, and pull-based streaming state machine.

At initialization, `Synthesizer.create()` probes WebAssembly Relaxed SIMD and Standard SIMD128 support and selects the fastest available backend automatically.

### Progressive Tiles, Exact Timings, and Clean Separation

Because synthesis runs as a pull-based state machine (`tts_begin`, `tts_step`, `tts_cancel`), the engine emits ~64 ms tiles rather than waiting for a full sentence. Right after the encoder predicts phoneme durations, the host exports exact 24 kHz word boundaries (`SpeechWord[]`) on the first chunk (`chunkIndex === 0`) without touching any SIMD kernel.

Browser playback runs through `Speaker` (`warp-tts/audio`), a standalone Web Audio output sink backed by an inline `AudioWorklet`. It resamples PCM to the hardware output rate, exposes its Web Audio `output` node and custom `destination` routing, and provides scoped `Timeline` handles for pitch-preserving WSOLA playback (`0.45×` to `4.5×`) and equal-power crossfade seeks. Higher-level interactive UI features, such as `Intl.Segmenter` splitting and live scrubbing, stay outside the core library inside [`demo/`](demo/).

### Browser Requirements and Trade-offs

- **SIMD128 required:** Warp TTS targets modern browsers and runtimes with WebAssembly SIMD128 (Chrome 91+, Firefox 89+, Safari 16.4+, Node 16+) and accelerates further when Relaxed SIMD is present.
- **English voice model:** The bundled 4-bit acoustic model and CMUdict-derived G2P lexicon target English speech, prioritizing ultra-low footprint (~262 KB gzipped) and sub-millisecond latency over multi-speaker variety.
- **Audio autoplay policy:** Browsers require `await speaker.unlock()` or `speaker.play()` inside a click or tap handler before emitting sound.

## Benchmarks

Every engine below was measured single-threaded in WebAssembly on **Node v26.7.0 (V8 TurboFan)** and an **AMD Ryzen AI 9 HX PRO 370 (Zen 5, x86-64 AVX-VNNI)**. Warp TTS, `kanti-tts`, `espeak-ng`, Piper ONNX, and `sam-js` synthesized the full 50-sentence parity corpus (seed `0x5EED1234`), while Kokoro-82M `q8` ran ten evenly spaced sentences from the same corpus (`28.4 s` of 24 kHz audio).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-speed-light.svg" />
    <img src="assets/bench-speed.svg" alt="Neural WebAssembly TTS synthesis speed comparison: Warp at 303.9x real time versus kanti-tts (9.5x), Piper ONNX (6.4x), and Kokoro-82M ONNX (1.5x)" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-size-light.svg" />
    <img src="assets/bench-size.svg" alt="WebAssembly TTS browser download footprint comparison: Warp at 0.26 MB gzipped versus espeak-ng WASM (12.0 MB), Piper ONNX (60.0 MB), and Kokoro-82M ONNX (63.5 MB)" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-scatter-light.svg" />
    <img src="assets/bench-scatter.svg" alt="WebAssembly TTS download size versus synthesis speed scatter plot highlighting the favorable smaller-and-faster top-left quadrant" width="100%" />
  </picture>
</p>

| Engine                                        | Quality        | Raw Footprint | Gzip Footprint |         Speed | vs. Kokoro Speed |  vs. Kokoro Gzip | Median TTFA |
| :-------------------------------------------- | :------------- | ------------: | -------------: | ------------: | ---------------: | ---------------: | ----------: |
| **Warp WAT Relaxed SIMD** _(Approach 1B)_     | Neural 24 kHz  |  **343.8 KB** |   **261.6 KB** | **303.9× RT** |  **205× faster** | **248× smaller** | **0.64 ms** |
| **Warp C23 Relaxed SIMD** _(Approach 2B)_     | Neural 24 kHz  |      355.6 KB |       261.9 KB | **286.5× RT** |      194× faster |     248× smaller | **0.68 ms** |
| **Warp WAT Standard SIMD128** _(Approach 1A)_ | Neural 24 kHz  |      318.3 KB |   **256.4 KB** | **190.1× RT** |      128× faster |     253× smaller | **1.08 ms** |
| **Warp C23 Standard SIMD128** _(Approach 2A)_ | Neural 24 kHz  |      339.8 KB |       258.5 KB | **156.3× RT** |      106× faster |     251× smaller | **1.43 ms** |
| `kanti-tts` v1.0.0 _(upstream `-Oz` scalar)_  | Neural 24 kHz  |      259.0 KB |       238.4 KB |       9.5× RT |      6.4× faster |     273× smaller |    43.41 ms |
| **Piper ONNX WASM** _(`en_US-lessac-medium`)_ | Neural 22 kHz  |       75.7 MB |        60.0 MB |       6.4× RT |      4.3× faster |     1.1× smaller |    245.6 ms |
| **Kokoro-82M ONNX WASM** _(`q8` quantized)_   | Neural 24 kHz  |      104.0 MB |        63.5 MB |       1.5× RT |             1.0× |             1.0× |  1,108.4 ms |
| `espeak-ng` WASM _(v0.3.5, non-neural)_       | Formant 22 kHz |       23.7 MB |        12.0 MB |     967.6× RT |       non-neural |     5.3× smaller |     0.39 ms |
| `sam-js` v0.3.1 _(1982 retro, non-neural)_    | Formant 22 kHz |       20.9 KB |        10.0 KB |   1,046.3× RT |       non-neural |   6,500× smaller |     1.44 ms |

All four Warp backends match upstream `kanti-tts` across **50/50** bit-exact FNV-1a sentence checksums (`422.9 ms` for `128.53 s` of audio on WAT Relaxed, **32.1× faster** than `kanti-tts`). Because Warp compiles unrolled SIMD kernels alongside the same 4-bit voice weights, its gzipped binary is `23.2 KB` larger than scalar `kanti-tts` (`261.6 KB` vs. `238.4 KB`), while remaining **47× smaller** than `espeak-ng` WASM, **235× smaller** than Piper ONNX, and **248× smaller** than Kokoro-82M `q8`. Sizes use binary KB and MB (KiB and MiB). Piper and Kokoro totals include the `onnxruntime-web` WASM binary (`14.2 MB` raw, `3.7 MB` gzip) and `phonemizer` (`1.3 MB` raw, `0.7 MB` gzip); model weights alone are `60.3 MB` raw for Piper `en_US-lessac-medium` (Piper voices range from ~15 to 79 MB across languages), `88.6 MB` raw for Kokoro-82M `q8` (`311 MB` `fp32`), and `23.7 MB` raw for `espeak-ng` WASM (`19` to `25 MB` across Emscripten builds). Median TTFA measures time to the first emitted audio chunk across short interactive phrases.

## Development

```bash
npm install          # Install dev dependencies
npm test             # Run Vitest suite (4-backend parity, timings, WSOLA, duplex, live entry, demo UI)
npm run bench        # Run benchmark suite vs. kanti-tts and sam-js
npm run build:lib    # Build ESM library and TypeScript declarations (dist/)
npm run typecheck    # Typecheck library and tests
npm run dev:demo     # Launch the interactive scrubbable speech demo
npm run build:demo   # Build the production demo (demo/dist/)
```

To rebuild all four `.wasm` binaries from C23 and `.wat` sources into `dist-wasm/`:

```bash
npm run setup:tools
npm run build:wasm
```

## Citation

Machine-readable citation metadata lives in [`CITATION.cff`](CITATION.cff), which powers GitHub's "Cite this repository" button. If you use Warp in academic work or software, cite it with the following BibTeX entry:

```bibtex
@software{sun2026warp,
  author  = {Sun, Chuanqi},
  title   = {{Warp}: Faster-than-light speech synthesis for the web},
  year    = {2026},
  month   = dec,
  version = {0.1.0},
  license = {Apache-2.0},
  url     = {https://github.com/chuanqisun/warp-tts}
}
```

## License and Attribution

Warp is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

Warp reuses the Apache-2.0 voice weights (`native/common/kt_weights.h`) and English G2P tables (`native/common/g2p*`) from **Kanti Tiny** ([https://github.com/kantiai/kanti-tts](https://github.com/kantiai/kanti-tts), Copyright 2026 Kanti AI) without using the Kanti name or logo. Kanti Tiny focuses on ESP32 embedded systems, where targeting a microcontroller fundamentally limits available memory size and SIMD parallelism. Warp focuses exclusively on the web environment, where browsers lift those memory and vectorization limits, motivating a separate engine built from scratch for real-time web streaming.

Its pronunciation tables derive from the **CMU Pronouncing Dictionary** (Copyright © 1993 to 2015 Carnegie Mellon University). Full redistribution notices appear in [`NOTICE`](NOTICE) and [`CMUDICT-LICENSE`](CMUDICT-LICENSE).

## Warp Ecosystem

- **[warp-stt](https://github.com/chuanqisun/warp-stt)**: Local WebAssembly neural speech-to-text for the web. Pair `Synthesizer` and `Speaker` with `Transcriber` and `Microphone` to build offline, full-duplex voice loops with zero symbol collisions.

<p align="center">
  <img src="assets/footer-vfx.gif" alt="warp: Relativistic Doppler lensing ripple animation" width="100%" />
</p>
