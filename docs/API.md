# Warp TTS API Reference

Warp TTS separates speech synthesis, browser audio output, and worker orchestration into four tree-shakeable ESM entry points. Each subpath mirrors `warp-stt` symmetrically and carries zero symbol collisions when both packages run side by side.

## Entry Points

| Import Path            | Role                                                                              | Dependencies             | Runtime                          |
| :--------------------- | :-------------------------------------------------------------------------------- | :----------------------- | :------------------------------- |
| `warp-tts`             | Root barrel re-exporting `engine`, `audio`, and `worker`                          | Engine, Audio, Worker    | Browser, Node, `esm.sh`          |
| `warp-tts/engine`      | `Synthesizer`, `SynthesisSession`, `getTtsCapabilities`, `resolveBackend`         | Zero DOM, zero Web Audio | Browser, Node, Deno, Bun, Worker |
| `warp-tts/audio`       | `Speaker` and WSOLA `Timeline` Web Audio output                                   | Zero WASM, zero TTS      | Browser                          |
| `warp-tts/worker`      | Dedicated Web Worker client (`WorkerSynthesizer`)                                 | Web Worker and Engine    | Browser                          |
| `warp-tts/worker-host` | Worker host module for Vite `import TtsWorker from 'warp-tts/worker-host?worker'` | Engine                   | Web Worker                       |
| `warp-tts/wasm/*`      | Compiled WebAssembly Relaxed-SIMD and standard-SIMD binaries (`dist-wasm/*.wasm`) | Static binary asset      | Bundlers, CDN                    |

Import `warp-tts/engine` alone when your app processes raw 24 kHz PCM inside its own Web Audio graph, WebRTC track, media recorder, or Node.js service. Import `warp-tts/audio` alone when you want low-latency `AudioWorklet` resampling, WSOLA time-stretching, or equal-power crossfade scrubbing for any mono `Float32Array` source.

## Zero-Config Bundling

Initializing `Synthesizer` requires no manual `.wasm` copies and no path configuration:

```ts
import { Synthesizer } from "warp-tts/engine";

const tts = await Synthesizer.create();
```

Static `new URL(..., import.meta.url)` expressions let each runtime resolve the compiled `.wasm` binaries natively. Vite emits them automatically with full `base` path support, Node reads them directly from disk, and `esm.sh` serves them natively. Pass `wasmBaseUrl` or `loadWasm` only when serving binaries from custom CDN hosting.

## Three Execution Patterns

Both `Synthesizer` (in-process) and `WorkerSynthesizer` (dedicated Web Worker) implement the identical `SpeechSynthesizer` interface across Batch, pull streaming, and imperative session modes.

### 1. Batch Synthesis (`synthesize`)

`synthesize()` converts a string of any length into complete `Float32Array` and `Int16Array` 24 kHz mono PCM buffers alongside exact per-word timings (`SpeechWord[]`). Long inputs (> 500 characters) split cleanly at sentence boundaries, while shorter inputs run in one pass with bit-exact parity.

```ts
const res = tts.synthesize("Hello from WebAssembly.");
console.log(res.pcm.length, res.timings, `${res.xRealtime.toFixed(0)}x RT`);
```

### 2. Pull Streaming Pipeline (`stream`)

`stream()` emits ~64 ms audio tiles (`1536` samples at 24 kHz) with sub-millisecond `AbortSignal` cancellation:

- **`string` (Batch stream):** Segments long text lazily at sentence boundaries so tile 0 emits in O(1) (~1.5 ms TTFA) regardless of document length.
- **`AsyncIterable<string> | ReadableStream<string>` (Full-Duplex stream):** Pulls text on downstream demand, coalescing fast LLM token bursts into full sentences while bridging mid-sentence seams with sliding prosodic context and 7 ms valley crossfades.

```ts
const ac = new AbortController();
for await (const chunk of tts.stream("Streaming works tile by tile.", { signal: ac.signal })) {
  processPcm(chunk.pcm, chunk.sampleRate);
}

// Pipe an LLM token stream directly into Speaker with audio-clock backpressure:
await speaker.play(tts.stream(llmTokenStream));
```

### 3. Interactive Sessions (`createSession`)

Open a `SynthesisSession` when your app needs imperative `push()`, `flush()`, or barge-in `cancel()` calls. Each session implements `AsyncIterable<AudioChunk>` and exposes standard Web Streams (`readable` with `highWaterMark: 0` and `writable`). Call `session.dispose()` when finished to close both streams and release active work.

```ts
const session = tts.createSession({
  minWords: 2,
  onCancel: () => speaker.stop(),
});

const playback = speaker.play(session);
session.push("Real-time speech ");
session.push("arriving token by token.");
session.end();

await playback;
session.dispose();
```

#### `SynthesisSession` Properties and Methods

- `readable: ReadableStream<AudioChunk>`: Pull-driven Web Stream (`highWaterMark: 0`) of synthesized audio chunks.
- `writable: WritableStream<string>`: Standard Web Stream accepting incremental text chunks.
- `push(textChunk: string): void`: Appends text to the buffer for Just-In-Time synthesis on consumer pull.
- `flush(): void`: Requests immediate synthesis of buffered partial text on the next pull.
- `cancel(): void`: Aborts active synthesis, clears buffered text and continuation context, and calls `onCancel()` while keeping the session open for future `push()` calls.
- `end(): void`: Signals end of input so remaining text drains and closes `readable` cleanly.
- `dispose(): void`: Cancels active work and permanently closes both streams.
- `pipeFrom(source: AsyncIterable<string> | ReadableStream<string>): Promise<void>`: Pipes a text stream into the session and calls `end()` on completion.

## Off-Main-Thread Worker (`warp-tts/worker`)

`WorkerSynthesizer` executes `WasmCore` inside a dedicated module Web Worker and transfers PCM buffers back with zero copy. It implements the exact `SpeechSynthesizer` interface symmetrically with `Synthesizer`:

```ts
import { WorkerSynthesizer } from "warp-tts/worker";
import TtsWorker from "warp-tts/worker-host?worker";

const tts = await WorkerSynthesizer.create({
  worker: () => new TtsWorker(),
  backend: "auto",
});

const result = await tts.synthesize("Off the main thread.");
for await (const chunk of tts.stream("Streaming from a worker.")) {
  // chunk.pcm is transferred zero-copy
}
tts.dispose();
```

`WorkerSynthesizer.create(options?)` accepts `{ backend?, wasmBaseUrl?, worker?: Worker | (() => Worker) }`. When `worker` is omitted, it auto-spawns a module worker with a cross-origin `esm.sh` Blob shim fallback.

## Engine Reference (`warp-tts/engine`)

### `Synthesizer.create(options?: SynthesizerOptions): Promise<Synthesizer>`

| Option        | Type            | Default              | Description                                                               |
| :------------ | :-------------- | :------------------- | :------------------------------------------------------------------------ |
| `backend`     | `BackendKind`   | `'auto'`             | `'auto' \| 'wat-relaxed' \| 'wat-simd128' \| 'c-relaxed' \| 'c-simd128'`. |
| `wasmBaseUrl` | `string \| URL` | bundled `dist-wasm/` | Override base directory URL for compiled `.wasm` binaries.                |
| `loadWasm`    | `WasmLoader`    | -                    | Custom `(filename: string) => Promise<ArrayBuffer \| Uint8Array>` loader. |

### Static Helpers, Properties, and Core Types

- **`Synthesizer.backendFiles(backend)`**: Returns `{ host, kernels? }` `.wasm` filenames required for a resolved backend.
- **Instance properties:** `backend: ResolvedBackend`, `initMs: number`, `sampleRate: 24000` (`TTS_SAMPLE_RATE`).
- **Control methods:** `cancel()` aborts active synthesis inside WASM; `checksum(text, seed?)` computes deterministic FNV-1a hashes over Int16 PCM; `dispose()` cancels active work and releases state.
- **`getTtsCapabilities(): TtsCapabilities`**: Cached runtime probe returning `{ simd, relaxedSimd, audioWorklet, workers }`.
- **`resolveBackend(requested?: BackendKind): ResolvedBackend`**: Resolves `'auto'` (or falls back from Relaxed SIMD when unavailable) to the fastest supported backend.
- **Constants and types:** `TTS_SAMPLE_RATE` (`24000`), `DEFAULT_SEED` (`0x5eed1234`), `SpeechWord`, `SynthesizeResult`, `AudioChunk`, `TextInput`, `SynthesizeOptions`, `SynthesisSessionOptions`, `StreamOptions`, `SpeechSynthesizer`.

## Audio Output (`warp-tts/audio`)

`warp-tts/audio` carries zero WASM or engine imports and pairs cleanly with `warp-stt/audio` (`Microphone`) or any mono `Float32Array` audio producer.

### `Speaker`

```ts
import { Speaker } from "warp-tts/audio";

const speaker = new Speaker({
  sourceSampleRate: 24000, // default (TTS_SAMPLE_RATE)
  volume: 1.0, // 0..1
  audioContext: myCtx, // optional shared AudioContext (never closed on dispose())
  destination: myEffectIn, // optional custom downstream AudioNode
  onStateChange: ({ playing, bufferedMs }) => {},
});
```

#### Properties

- `context: AudioContext | null`: Active `AudioContext` once unlocked.
- `output: GainNode | null`: Master output `GainNode` once unlocked (tap with `speaker.output.connect(analyser)`).
- `sampleRate: number`: Hardware output sample rate in Hz (falls back to `sourceSampleRate` before `unlock()`).
- `sourceSampleRate: number`: Input PCM sample rate in Hz (default `24000`).
- `ready: boolean`: `true` once initialized and `ctx.state === 'running'`.
- `hasWorklet: boolean`: `true` when the `AudioWorkletNode` render path is active.
- `volume: number`: Linear output gain (`0` to `1`, readable and writable).
- `muted: boolean`: Soft mute state (readable and writable, symmetric with `Microphone.muted` in `warp-stt`).

#### Methods

- `unlock(): Promise<void>`: Idempotently creates or attaches to the `AudioContext`, calls `ctx.resume()` synchronously before any `await` (required by iOS Safari autoplay policy), and loads the inline `AudioWorklet`. Worklet registration is cached per `AudioContext` (`WeakSet`), so sharing or recreating `Speaker` on the same context never duplicate-registers the processor. `Speaker` never mutates `navigator.audioSession.type`, so apps combining TTS with microphone capture work out of the box on iOS Safari.
- `play(source: AudioSource, options?: PlayOptions): Promise<void>`: Unlocks audio and plays a `Float32Array`, `{ pcm, sampleRate? }`, `AsyncIterable`, or `ReadableStream` with audio-clock pull backpressure (`targetBufferMs`, default `250` ms).
- `enqueue(pcm: Float32Array, options?: { sampleRate?: number; transfer?: boolean }): void`: Pushes mono Float32 PCM into the lossless FIFO queue. If `ctx.state === 'suspended'` (for example after a sibling `getUserMedia()` call or iOS interruption), triggers a non-blocking `ctx.resume()` automatically.
- `stop(fadeMs?: number): void`: Smoothly fades out active audio (default `12` ms), clears queued buffers, and stops any in-flight `play()` loop or active timeline.
- `createTimeline(options?: TimelineOptions): Timeline`: Creates a scoped multi-segment timeline, superseding any previous timeline with an equal-power crossfade handoff.
- `setVolume(gain: number)` / `setMuted(muted: boolean)`: Smoothly adjusts gain or toggles mute without interrupting playback.
- `onStateChange(listener: (state: SpeakerState) => void): () => void`: Subscribes to playing and silent transitions.
- `dispose(): Promise<void>`: Stops playback, disconnects audio nodes, and closes the `AudioContext` only if owned by the speaker.

### `Timeline`

`speaker.createTimeline({ segments, rate, crossfadeMs })` returns a scoped handle for pitch-preserving WSOLA playback (`0.45×` to `4.5×`), smooth elastic catch-up and bounded-horizon warp across segments, and click-free equal-power crossfade seeking.

```ts
await speaker.unlock();
const timeline = speaker.createTimeline({ segments: 2, rate: 1.5, crossfadeMs: 16 });

timeline.onPosition(({ segmentIndex, sample, rate, warping }) => updatePlayhead(segmentIndex, sample, rate, warping));
timeline.onEnded(() => console.log("Finished"));

timeline.setSegment(0, firstPcm, { final: true });
timeline.setSegment(1, secondPcm, { final: true });
timeline.seek(0, 0);
timeline.glideTo(1, 12000);
```

- `active: boolean`: `true` while this timeline remains the speaker's active timeline and has not been disposed.
- `setSegment(index, pcm, options?)` / `appendSegment(index, pcm, options?)`: Populate or stream segment audio.
- `seek(segmentIndex, sample, options?)` / `glideTo(segmentIndex, sample, options?)`: Snap or smoothly steer the playhead.
- `setRate(rate)` / `stop(fadeMs?)` / `dispose()`: Control WSOLA speed, pause playback, or release listeners.
- `onPosition(cb)` / `onEnded(cb)` / `onNeedSegment(cb)`: Event subscriptions returning unsubscribe functions.

## Composition Recipes

### 1. Pure PCM in Node.js

```ts
import { writeFileSync } from "node:fs";
import { Synthesizer } from "warp-tts/engine";

const tts = await Synthesizer.create();
const { pcm16, sampleRate, timings } = tts.synthesize("Pure PCM with zero browser dependencies.");

writeFileSync("speech.s16le.pcm", new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength));
console.log(`Wrote ${pcm16.length} samples at ${sampleRate} Hz across ${timings.length} words.`);
```

### 2. Custom Web Audio Graph (Effects, Metering, or WebRTC)

```ts
import { Synthesizer } from "warp-tts/engine";
import { Speaker } from "warp-tts/audio";

const tts = await Synthesizer.create();
const audioContext = new AudioContext();
const compressor = audioContext.createDynamicsCompressor();
const analyser = audioContext.createAnalyser();

compressor.connect(analyser);
analyser.connect(audioContext.destination);

const speaker = new Speaker({ audioContext, destination: compressor });

button.onclick = () => {
  speaker.stop();
  void speaker.play(tts.stream("Routed through a custom Web Audio graph."));
};
```

### 3. Full-Duplex Voice Agents and iOS `navigator.audioSession` (`warp-tts` + `warp-stt`)

On iOS 17+ Safari, `navigator.audioSession` is a page-global singleton mapped to `AVAudioSession`. WebKit rejects `getUserMedia()` with `InvalidStateError` whenever `navigator.audioSession.type` is an output-only category (`"playback"`, `"ambient"`, `"transient"`, or `"transient-solo"`). Choose the app-level setting that matches your architecture:

| App Architecture                                                                                  | App-level `navigator.audioSession.type`   | Behavior                                                                                                   |
| :------------------------------------------------------------------------------------------------ | :---------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| **Playback-only** (`warp-tts` without mic)                                                        | Set `"playback"` once at app level        | Bypasses iPhone silent switch over speaker and A2DP Bluetooth.                                             |
| **Capture-only or zero-config full-duplex** (`warp-stt` alone, or `warp-stt` + `warp-tts`)        | Leave `"auto"` untouched                  | Neither library mutates `"auto"`; WebKit uses `PlayAndRecord` while mic is live and restores A2DP on stop. |
| **Long-running full-duplex** (`warp-stt` + `warp-tts` with silent-switch bypass before/after mic) | Set `"play-and-record"` once on Start tap | Neither library mutates `"play-and-record"`; zero category flapping; silent switch bypassed throughout.    |

Share one `AudioContext` between `Speaker` and `warp-stt`'s `Microphone` for continuous full-duplex conversations with zero symbol collisions and zero stop/restart glitches:

```ts
import { Transcriber, Microphone } from "warp-stt";
import { Synthesizer, Speaker } from "warp-tts";

const stt = await Transcriber.create();
const tts = await Synthesizer.create();

const audioContext = new AudioContext();
const mic = new Microphone({ audioContext });
const speaker = new Speaker({ audioContext });

startBtn.onclick = async () => {
  // Optional one-liner: bypasses the iPhone silent switch even before mic opens and after stop
  if ("audioSession" in navigator) navigator.audioSession.type = "play-and-record";

  await speaker.unlock();
  await mic.start();

  for await (const u of stt.stream(mic, { mode: "full-duplex" })) {
    renderTranscript(u.committed, u.pending);
  }
};

// Mute or unmute either direction mid-call without tearing down getUserMedia or iOS routing:
muteMicBtn.onclick = () => mic.setMuted(!mic.muted);
muteSpeakerBtn.onclick = () => speaker.setMuted(!speaker.muted);
```

## Operational Notes

- **Autoplay unlock:** Call `speaker.unlock()` or `speaker.play()` synchronously inside a click, tap, or keydown handler before unrelated `await` calls. Synchronous `enqueue()` and `Timeline` methods no-op until `unlock()` completes.
- **Zero-copy buffer transfer:** Passing `{ transfer: true }` to `enqueue()`, `setSegment()`, or `appendSegment()` detaches the caller's `ArrayBuffer` when `pcm` covers the entire buffer. Leave `transfer` at `false` if you need to read `pcm` afterward.
- **Lossless streaming vs. `Timeline`:** `Speaker.play()` and `enqueue()` use a lossless FIFO queue with 250 ms playback backpressure on async and Web streams. Use `Timeline` when you need addressable multi-segment WSOLA time-stretching (`0.45×` to `4.5×`) or interactive crossfade scrubbing.
