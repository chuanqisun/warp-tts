# Warp API Reference

Warp separates speech synthesis from audio playback into independent subpath modules. Import only what your system needs, or import from the root package when you want everything in one line.

## Package Entry Points

| Import Path       | Role                                                 | Dependencies             | Environments                     |
| :---------------- | :--------------------------------------------------- | :----------------------- | :------------------------------- |
| `warp-tts`        | Convenience barrel re-exporting all subpaths         | Engine + Player + Worker | Browser (ideal for `esm.sh`)     |
| `warp-tts/engine` | Pure WebAssembly SIMD synthesis and duplex streaming | Zero DOM, zero Web Audio | Browser, Node, Deno, Bun, Worker |
| `warp-tts/player` | Web Audio streaming and WSOLA timeline output        | Zero WASM, zero TTS      | Browser                          |
| `warp-tts/worker` | Dedicated Web Worker synthesis client                | Web Worker + Engine      | Browser                          |

Use `warp-tts/engine` alone when you process raw 24 kHz PCM inside your own Web Audio graph, WebRTC track, media recorder, or Node.js server. Use `warp-tts/player` alone when you want low-latency `AudioWorklet` resampling, WSOLA time-stretching, or equal-power crossfade scrubbing for any mono `Float32Array` audio source.

## Engine API (`warp-tts/engine`)

### `SpeechEngine`

In-process WebAssembly SIMD neural speech synthesizer. Runs synchronously or as an async tile stream with exact per-word acoustic timings and sub-millisecond cancellation.

#### `SpeechEngine.create(options?: EngineOptions): Promise<SpeechEngine>`

Probes runtime SIMD capabilities, loads the compiled `.wasm` module(s), and initializes the acoustic model.

```ts
import { SpeechEngine } from "warp-tts/engine";

const engine = await SpeechEngine.create({
  backend: "auto", // 'auto' | 'wat-relaxed' | 'wat-simd128' | 'c-relaxed' | 'c-simd128'
});
```

#### `SpeechEngine.getBackendFiles(backend: ResolvedBackend): { host: string; kernels?: string }`

Returns the `.wasm` filenames needed to serve or bundle a specific backend. Useful when hosting assets on a custom CDN or writing a `loadWasm` hook.

#### Properties

- `backend: ResolvedBackend`: Resolved active backend (`'wat-relaxed'`, `'wat-simd128'`, `'c-relaxed'`, or `'c-simd128'`).
- `initMs: number`: Wall-clock initialization time in milliseconds.
- `sampleRate: 24000`: Output PCM sample rate in Hz (`SAMPLE_RATE`).

#### `engine.synthesize(text: string, options?: SynthesizeOptions): SynthesizeResult`

Synchronously synthesizes an utterance into complete `Float32Array` and `Int16Array` 24 kHz mono PCM buffers alongside exact per-word timestamps.

```ts
const res = engine.synthesize("Hello from WebAssembly.");
console.log(res.pcm.length, res.timings, `${res.xRealtime.toFixed(0)}x RT`);
```

#### `engine.synthesizeStream(text: string, options?: SynthesizeOptions): AsyncGenerator<AudioChunk>`

Streams synthesized audio progressively in ~64 ms tiles (`1536` samples at 24 kHz). Yields microtasks between tiles so an `AbortSignal` or `engine.cancel()` aborts in-flight synthesis within sub-millisecond latency.

The first tile (`chunkIndex === 0`) includes `ttfaMs`, `timings`, and `expectedTotalSamples`.

```ts
const ac = new AbortController();
for await (const chunk of engine.synthesizeStream("Streaming works tile by tile.", { signal: ac.signal })) {
  processPcm(chunk.pcm, chunk.sampleRate);
}
```

#### `engine.createDuplexStream(options?: DuplexOptions): DuplexSession`

Creates a full-duplex text-to-audio streaming session backed by this engine.

#### `engine.cancel(): void`

Immediately aborts any active synthesis inside the WASM state machine.

#### `engine.checksum(text: string, seed?: number): { samples: number; hash: number }`

Computes the deterministic FNV-1a hash over little-endian Int16 PCM directly inside WASM for bit-exact parity testing.

#### `engine.dispose(): void`

Cancels any active synthesis and releases engine state. Symmetric with `WorkerClient.dispose()`.

### `DuplexSession`

Full-duplex incremental text-to-audio stream accepting partial tokens, words, or clauses while emitting synthesized `AudioChunk` tiles concurrently. Implements `AsyncIterable<AudioChunk>` and exposes standard Web Streams (`readable` and `writable`).

```ts
import { SpeechEngine } from "warp-tts/engine";

const engine = await SpeechEngine.create();
const duplex = engine.createDuplexStream({
  mode: "stream",
  minWords: 4,
  flushDelayMs: 80,
  onCancel: () => console.log("preempted"),
});

duplex.push("Real-time speech ");
duplex.push("arriving token by token.");
duplex.end();

for await (const chunk of duplex) {
  // Forward chunk.pcm or chunk.pcm16 into your audio pipeline
}
```

#### Properties

- `readable: ReadableStream<AudioChunk>`: Standard Web Stream of synthesized audio chunks.
- `writable: WritableStream<string>`: Standard Web Stream accepting incremental text chunks.

#### Methods

- `push(textChunk: string): void`: Appends text and flushes ready clauses at sentence breaks, commas, word thresholds, or `flushDelayMs` pauses.
- `replace(text: string): void`: Atomically cancels in-flight and queued audio, then immediately synthesizes `text`.
- `flush(): void`: Forces any buffered partial text into the synthesis queue immediately.
- `cancel(): void`: Aborts active synthesis, clears queued text, and triggers `onCancel()`. Keeps the session open for future `push()` or `replace()` calls.
- `end(): void`: Flushes remaining text and closes `readable` cleanly once all queued utterances drain.
- `close(): void`: Immediately cancels all work and permanently closes both streams.
- `pipeFrom(source: AsyncIterable<string> | ReadableStream<string>): Promise<void>`: Pipes any text stream into the session and calls `end()` on completion.

### Capability Detection

#### `detectCapabilities(): RuntimeCapabilities`

Probes and caches runtime support for WebAssembly SIMD128, Relaxed SIMD, `AudioWorkletNode`, and `Worker`.

#### `resolveBackend(requested?: BackendKind): ResolvedBackend`

Resolves `'auto'` (or a requested Relaxed SIMD backend) to the fastest supported backend on the current runtime. Throws if WebAssembly SIMD128 is unavailable.

### Engine Constants and Types

- `SAMPLE_RATE`: `24000` (Hz).
- `DEFAULT_SEED`: `0x5eed1234`.
- `BackendKind`: `'auto' | 'wat-relaxed' | 'wat-simd128' | 'c-relaxed' | 'c-simd128'`.
- `ResolvedBackend`: `Exclude<BackendKind, 'auto'>`.
- `EngineOptions`:
  - `backend?: BackendKind` (default `'auto'`)
  - `wasmBaseUrl?: string | URL` (base URL for `dist-wasm/*.wasm`)
  - `loadWasm?: WasmBinaryLoader` (custom binary loader `(filename: string) => Promise<ArrayBuffer | Uint8Array<ArrayBuffer>>`)
- `SynthesizeOptions`:
  - `seed?: number` (default `DEFAULT_SEED`)
  - `signal?: AbortSignal`
- `WordTiming`: `{ text, byteStart, byteEnd, charStart, charEnd, startSample, endSample, startMs, endMs }`.
- `SynthesizeResult`: `{ pcm, pcm16, sampleRate, timings, computeMs, audioSec, rtf, xRealtime }`.
- `AudioChunk`: `{ pcm, pcm16, sampleRate, chunkIndex, utteranceId, text, isFinal, computeMs, ttfaMs?, timings?, expectedTotalSamples? }`.
- `SpeechSynthesizer`: Common interface implemented by both `SpeechEngine` and `WorkerClient` (`backend`, `initMs`, `sampleRate`, `synthesize`, `synthesizeStream`, `createDuplexStream`, `cancel`, `dispose`).
- `DuplexOptions`: `{ seed?, mode?, minWords?, maxBufferChars?, flushDelayMs?, signal?, onCancel? }`.

## Player API (`warp-tts/player`)

Standalone browser PCM output sink built on `AudioWorklet` (with an `AudioBufferSourceNode` fallback). It has zero imports from `SpeechEngine` or WASM and works with any mono `Float32Array` audio producer.

### `AudioPlayer`

#### `new AudioPlayer(options?: AudioPlayerOptions)`

Constructs a player without touching Web Audio APIs yet (safe during page load or SSR).

```ts
import { AudioPlayer } from "warp-tts/player";

const player = new AudioPlayer({
  sourceSampleRate: 24000, // default
  volume: 1.0, // 0..1
  audioContext: myCtx, // optional shared AudioContext
  destination: myEffectIn, // optional custom downstream AudioNode
  onStateChange: ({ playing, bufferedMs }) => {},
});
```

#### Properties

- `context: AudioContext | null`: Active `AudioContext` (populated after `unlock()`).
- `output: GainNode | null`: Master output `GainNode` (populated after `unlock()`, tap with `player.output.connect(analyser)`).
- `sampleRate: number`: Hardware output sample rate in Hz (falls back to `sourceSampleRate` before `unlock()`).
- `sourceSampleRate: number`: Input PCM sample rate in Hz (default `24000`).
- `isReady: boolean`: `true` once initialized and the `AudioContext` is `'running'`.
- `hasWorklet: boolean`: `true` when the `AudioWorkletNode` render path is active.
- `volume: number`: Current linear gain (`0` to `1`).
- `muted: boolean`: Current mute state.

#### Methods

- `unlock(): Promise<void>`: Idempotently creates the `AudioContext`, calls `ctx.resume()` synchronously before any `await` (required by iOS Safari / WebKit autoplay policy), and loads the inline `AudioWorklet`. Call inside a click, tap, or keypress handler before synchronous `enqueue()` or timeline methods.
- `play(source: AudioSource): Promise<void>`: Unlocks audio automatically and plays a single `Float32Array`, an object carrying `{ pcm, sampleRate? }` (such as `SynthesizeResult` or `AudioChunk`), an `AsyncIterable`, or a `ReadableStream`. Calling `stop()` or another `play()` preempts any in-flight stream cleanly.
- `enqueue(pcm: Float32Array, options?: { sampleRate?: number; transfer?: boolean }): void`: Pushes mono Float32 PCM directly into the lock-free FIFO streaming ring buffer.
- `stop(fadeMs?: number): void`: Smoothly fades out active audio (default `12` ms), clears queued buffers, and cancels any in-flight `play()` loop or active timeline playback.
- `createTimeline(options?: TimelineOptions): AudioTimeline`: Creates a scoped addressable multi-segment timeline, superseding any previous timeline with an equal-power crossfade handoff.
- `setVolume(gain: number): void`: Smoothly sets linear gain (`0` to `1`).
- `setMuted(muted: boolean): void`: Smoothly mutes or unmutes output without interrupting playback.
- `onStateChange(listener: (state: PlayerState) => void): () => void`: Subscribes to playing/silent transitions and returns an unsubscribe function.
- `dispose(): Promise<void>`: Stops playback, disconnects audio nodes, revokes the worklet Blob URL, and closes the `AudioContext` if owned by the player.

### `AudioTimeline`

Scoped handle returned by `player.createTimeline({ segments, rate, crossfadeMs })`. Provides pitch-preserving WSOLA playback (`0.45×` to `4.5×`), smooth elastic catch-up and bounded-horizon warp across segments, and click-free equal-power crossfade seeking.

A single addressable clip is simply a timeline with `segments: 1`. Each timeline tracks its own identity internally, so callers never pass IDs or filter stale events from previous timelines.

```ts
await player.unlock();
const timeline = player.createTimeline({ segments: 2, rate: 1.5, crossfadeMs: 16 });

timeline.onPosition(({ segmentIndex, sample, rate, warping }) => {
  updatePlayhead(segmentIndex, sample, rate, warping);
});
timeline.onEnded(() => console.log("Finished"));

timeline.setSegment(0, firstPcm, { final: true });
timeline.setSegment(1, secondPcm, { final: true });
timeline.seek(0, 0); // instant equal-power crossfade start
timeline.glideTo(1, 12000); // pitch-preserving WSOLA glide or warp into segment 1
```

#### Properties and Methods

- `active: boolean`: `true` while this timeline remains the player's current timeline and has not been disposed.
- `setSegment(index: number, pcm: Float32Array, options?: SegmentWriteOptions): void`: Populates or replaces segment `index`.
- `appendSegment(index: number, pcm: Float32Array, options?: SegmentAppendOptions): void`: Appends streaming PCM tiles to segment `index`.
- `seek(segmentIndex: number, sample: number, options?: SeekOptions): void`: Snaps the playhead to `(segmentIndex, sample)` using an equal-power crossfade.
- `glideTo(segmentIndex: number, sample: number, options?: SeekOptions): void`: Smoothly steers the playhead toward `(segmentIndex, sample)` via continuous WSOLA or bounded-horizon warp.
- `setRate(rate: number): void`: Updates the base pitch-preserving WSOLA playback speed (`0.45` to `4.5`).
- `stop(fadeMs?: number): void`: Fades out and pauses playback without discarding buffered segments.
- `onPosition(listener: (pos: TimelinePosition) => void): () => void`: Subscribes to playhead updates (~30 Hz steady, ~60 Hz during catch-up/warp).
- `onEnded(listener: () => void): () => void`: Fires once playback finishes the final segment.
- `onNeedSegment(listener: (segmentIndex: number) => void): () => void`: Fires if playback reaches an unbuffered segment.
- `dispose(): void`: Stops playback if active and clears all listeners.

## Worker API (`warp-tts/worker`)

### `WorkerClient`

Runs `SpeechEngine` inside a dedicated module Web Worker and transfers PCM buffers back with zero copy. Implements the exact `SpeechSynthesizer` interface so you can swap between `SpeechEngine` and `WorkerClient` without changing downstream code.

```ts
import { WorkerClient } from "warp-tts/worker";

const client = await WorkerClient.create({
  backend: "auto",
  wasmBaseUrl: "/wasm/",
});

const result = await client.synthesize("Off the main thread.");
for await (const chunk of client.synthesizeStream("Streaming from a worker.")) {
  // chunk.pcm is transferred zero-copy
}
client.dispose();
```

#### `WorkerClient.create(options?: WorkerClientOptions): Promise<WorkerClient>`

Spawns a module Worker (falling back to a Blob shim on cross-origin CDNs like `esm.sh`) and initializes the WASM backend.

- `options.backend?: BackendKind` (default `'auto'`)
- `options.wasmBaseUrl?: string`
- `options.createWorker?: () => Worker` (custom factory for bundler-managed workers)

#### Methods and Properties

- `backend: ResolvedBackend`, `initMs: number`, `sampleRate: 24000`
- `synthesize(text: string, options?: SynthesizeOptions): Promise<SynthesizeResult>`
- `synthesizeStream(text: string, options?: SynthesizeOptions): AsyncGenerator<AudioChunk>`
- `createDuplexStream(options?: DuplexOptions): DuplexSession`
- `cancel(): void`
- `dispose(): void`: Cancels active work, terminates the Worker, and revokes any Blob URL.

## Recipes: Bringing Your Own Audio System

### 1. Pure PCM in Node.js (No Browser Dependencies)

Import from `warp-tts/engine` to synthesize raw 16-bit PCM buffers for WAV files, FFmpeg pipes, or server-side streaming without pulling in any Web Audio code:

```ts
import { writeFileSync } from "node:fs";
import { SpeechEngine } from "warp-tts/engine";

const engine = await SpeechEngine.create();
const { pcm16, sampleRate, timings } = engine.synthesize("Pure PCM with zero browser dependencies.");

// Raw signed 16-bit little-endian PCM at 24 kHz
writeFileSync("speech.s16le.pcm", new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength));
console.log(`Wrote ${pcm16.length} samples at ${sampleRate} Hz across ${timings.length} words.`);
```

### 2. Custom Web Audio Graph (Effects, Metering, or WebRTC)

Route `AudioPlayer` into your own `AudioContext` and effects chain using `destination`, or tap `player.output` with an `AnalyserNode`:

```ts
import { SpeechEngine } from "warp-tts/engine";
import { AudioPlayer } from "warp-tts/player";

const engine = await SpeechEngine.create();
const audioContext = new AudioContext();
const compressor = audioContext.createDynamicsCompressor();
const analyser = audioContext.createAnalyser();

compressor.connect(analyser);
analyser.connect(audioContext.destination);

const player = new AudioPlayer({ audioContext, destination: compressor });

button.onclick = () => {
  player.stop();
  void player.play(engine.synthesizeStream("Routed through a custom Web Audio graph."));
};
```

### 3. Streaming LLM Tokens Through `DuplexSession`

Pipe incremental text tokens into `DuplexSession` while feeding audio chunks straight into `AudioPlayer.play()`:

```ts
import { SpeechEngine } from "warp-tts/engine";
import { AudioPlayer } from "warp-tts/player";

const engine = await SpeechEngine.create();
const player = new AudioPlayer();

async function speakTokenStream(tokens: AsyncIterable<string>) {
  await player.unlock();
  const duplex = engine.createDuplexStream({
    onCancel: () => player.stop(),
  });
  const playback = player.play(duplex);
  await duplex.pipeFrom(tokens);
  await playback;
}
```

## Bundler Setup and Operational Limits

- **Serving `.wasm` assets in bundlers:** `SpeechEngine.create()` defaults to `new URL('../dist-wasm/<file>', import.meta.url)`. When bundlers rewrite asset paths, copy `node_modules/warp-tts/dist-wasm/*.wasm` into your static directory (served as `application/wasm`) and pass `{ wasmBaseUrl: '/wasm/' }`, or supply a custom `loadWasm` loader. Use `SpeechEngine.getBackendFiles(backend)` to inspect required filenames (`wat-relaxed` uses `tts_wat_host_relaxed.wasm` and `wat_kernels_relaxed.wasm`).
- **Vite with `WorkerClient`:** Add `optimizeDeps: { exclude: ['warp-tts'] }` in `vite.config.ts` so Vite preserves the internal module Worker URL, or pass a custom `createWorker` factory.
- **Browser autoplay unlock:** Invoke `player.unlock()` or `player.play()` synchronously inside a click, tap, or keydown handler before unrelated `await` calls. Synchronous `enqueue()` and `AudioTimeline` methods no-op until `unlock()` completes.
- **Text length and concurrency:** Each `synthesize()` or `synthesizeStream()` call accepts up to `16,380` UTF-8 bytes of English text and uses a single WASM utterance state per engine instance. Split long documents into sentences (for example with `Intl.Segmenter`) and cancel an active stream before starting another, or use `DuplexSession` for automatic queueing and preemption.
- **Ring buffer vs. `AudioTimeline`:** `AudioPlayer`'s FIFO ring buffer (`play` / `enqueue`) holds 8 seconds of 24 kHz PCM (`192,000` samples). Because Warp synthesizes at ~300× real time, feed long continuous passages via `AudioTimeline` (which grows segment buffers dynamically) or pace sentence playback.
- **Zero-copy buffer transfer:** Passing `{ transfer: true }` to `enqueue()`, `setSegment()`, or `appendSegment()` detaches the caller's `ArrayBuffer` when `pcm` covers the entire buffer. Leave `transfer` at its default (`false`) if you need to read `pcm` afterward.
