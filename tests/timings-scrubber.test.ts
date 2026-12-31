// SPDX-License-Identifier: Apache-2.0
// Tests for subpath modularity, WASM host timings, unified AudioWorklet WSOLA/Hyper-Warp DSP,
// scoped Timeline handles, and demo SpeechScrubber

import { describe, expect, it } from "vitest";
import { TTS_SAMPLE_RATE, Synthesizer, type ResolvedBackend, type SpeechSynthesizer, type StreamOptions, type TextInput } from "warp-tts/engine";
import { Speaker, Timeline, type TimelineOptions, type TimelinePosition } from "warp-tts/audio";
import { WorkerSynthesizer } from "warp-tts/worker";
import { PCM_WORKLET_CODE, PCM_WORKLET_NAME } from "../src/worklet-processor.js";
import { normalizeCdnWasmUrl } from "../src/wasm-core.js";
import { mapTimingsToWords, refineSeekOnsets } from "../demo/src/alignment.ts";
import { SpeechScrubber, type ScrubberVisualState, type TimelineHost } from "../demo/src/scrubber.ts";
import { segmentDocument } from "../demo/src/segmenter.ts";

// ---- Deterministic AudioWorklet test harness executing the actual PCM_WORKLET_CODE ----

interface WorkletInstance {
  port: {
    onmessage: ((event: { data: unknown }) => void) | null;
    postMessage(msg: unknown): void;
  };
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}

function createWorkletHarness(outputSampleRate = TTS_SAMPLE_RATE): {
  proc: WorkletInstance;
  send: (msg: unknown) => void;
  renderQuanta: (count: number) => Float32Array;
  outbound: Array<Record<string, unknown>>;
} {
  const outbound: Array<Record<string, unknown>> = [];
  let registeredCtor: (new (opts: unknown) => WorkletInstance) | null = null;

  class MockAudioWorkletProcessor {
    port = {
      onmessage: null as ((event: { data: unknown }) => void) | null,
      postMessage: (msg: unknown) => {
        outbound.push(msg as Record<string, unknown>);
      },
    };
  }

  const registerProcessor = (name: string, ctor: new (opts: unknown) => WorkletInstance) => {
    if (name === PCM_WORKLET_NAME) registeredCtor = ctor;
  };

  const factory = new Function("AudioWorkletProcessor", "registerProcessor", "sampleRate", PCM_WORKLET_CODE);
  factory(MockAudioWorkletProcessor, registerProcessor, outputSampleRate);

  if (!registeredCtor) {
    throw new Error("Failed to register AudioWorkletProcessor in test harness");
  }

  const proc = new (registeredCtor as new (opts: unknown) => WorkletInstance)({
    processorOptions: { sourceSampleRate: TTS_SAMPLE_RATE },
  });

  const send = (msg: unknown) => proc.port.onmessage?.({ data: msg });

  const renderQuanta = (count: number): Float32Array => {
    const out = new Float32Array(count * 128);
    const block = new Float32Array(128);
    for (let q = 0; q < count; q++) {
      block.fill(0);
      proc.process([], [[block]]);
      out.set(block, q * 128);
    }
    return out;
  };

  return { proc, send, renderQuanta, outbound };
}

function estimatePitchHz(signal: Float32Array, sr: number, minHz = 100, maxHz = 300): number {
  const start = Math.floor(signal.length * 0.2);
  const len = Math.min(4096, signal.length - start);
  let bestF = minHz;
  let bestMag = -1;
  for (let f = minHz; f <= maxHz; f += 2) {
    let re = 0;
    let im = 0;
    for (let i = 0; i < len; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / len));
      const ang = (2 * Math.PI * f * i) / sr;
      const s = signal[start + i] * w;
      re += s * Math.cos(ang);
      im -= s * Math.sin(ang);
    }
    const mag = Math.hypot(re, im);
    if (mag > bestMag) {
      bestMag = mag;
      bestF = f;
    }
  }
  return bestF;
}

function makeHarmonicVoice(freqHz: number, durationSec: number, sr = TTS_SAMPLE_RATE): Float32Array {
  const n = Math.round(durationSec * sr);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    out[i] =
      0.45 * Math.sin(2 * Math.PI * freqHz * t) + 0.28 * Math.sin(2 * Math.PI * freqHz * 2 * t + 0.4) + 0.16 * Math.sin(2 * Math.PI * freqHz * 3 * t + 1.1);
  }
  return out;
}

describe("Decoupled eigen subpaths & Timeline scoping", () => {
  it("exposes clean engine, player, and worker subpaths independently", () => {
    expect(typeof Synthesizer.create).toBe("function");
    expect(typeof Speaker).toBe("function");
    expect(typeof Timeline).toBe("function");
    expect(typeof WorkerSynthesizer.create).toBe("function");

    const player = new Speaker({ sourceSampleRate: 24000, volume: 0.75 });
    expect(player.volume).toBe(0.75);
    expect(player.sourceSampleRate).toBe(24000);
    expect(player.context).toBeNull();
    expect(player.output).toBeNull();

    const tl1 = player.createTimeline({ segments: 2, rate: 1.25 });
    expect(tl1.active).toBe(true);

    // Creating a second timeline automatically supersedes the first without ID bookkeeping
    const tl2 = player.createTimeline({ segments: 1, rate: 1.5 });
    expect(tl1.active).toBe(false);
    expect(tl2.active).toBe(true);
    tl2.dispose();
    expect(tl2.active).toBe(false);
  });

  it("routes Speaker output to a custom destination node and streams PCM via play()", async () => {
    const connections: Array<{ from: string; to: unknown }> = [];
    const createdBuffers: Float32Array[] = [];
    const customDest = { label: "custom-fx-bus" } as unknown as AudioNode;

    const mockGain = {
      gain: { value: 1, setTargetAtTime() {} },
      connect(dest: unknown) {
        connections.push({ from: "gain", to: dest });
      },
      disconnect() {},
    };

    const mockCtx = {
      sampleRate: TTS_SAMPLE_RATE,
      state: "running",
      currentTime: 0,
      destination: { label: "default-dest" },
      resume: async () => {},
      close: async () => {},
      createGain: () => mockGain,
      createBuffer: (_ch: number, len: number) => {
        const data = new Float32Array(len);
        createdBuffers.push(data);
        return { duration: len / TTS_SAMPLE_RATE, getChannelData: () => data };
      },
      createBufferSource: () => ({
        buffer: null as unknown,
        onended: null as (() => void) | null,
        connect(dest: unknown) {
          connections.push({ from: "source", to: dest });
        },
        start() {},
        stop() {},
      }),
    } as unknown as AudioContext;

    const player = new Speaker({ audioContext: mockCtx, destination: customDest, volume: 0.5 });
    await player.play(Float32Array.from([0.1, -0.2, 0.3, -0.4]));

    expect(player.context).toBe(mockCtx);
    expect(player.output).toBe(mockGain);
    expect(connections.some((c) => c.from === "gain" && c.to === customDest)).toBe(true);
    expect(createdBuffers.length).toBe(1);
    expect(Array.from(createdBuffers[0])).toEqual([Math.fround(0.1), Math.fround(-0.2), Math.fround(0.3), Math.fround(-0.4)]);

    await player.dispose();
  });
});

describe("WASM host word timings", () => {
  it("emits exact monotonic word timings on chunk 0 across all 4 WASM backends", async () => {
    const sentence = "At 7:45 on Tuesday morning, don\u2019t touch Wi-Fi or $12.50!";
    const backends: ResolvedBackend[] = ["wat-relaxed", "wat-simd128", "c-relaxed", "c-simd128"];
    let baseline: ReturnType<Synthesizer["synthesize"]> | null = null;

    for (const backend of backends) {
      const engine = await Synthesizer.create({ backend });
      const syncRes = engine.synthesize(sentence);

      expect(syncRes.timings.length).toBe(10);
      expect(syncRes.timings.map((t) => t.text)).toEqual(["At", "7:45", "on", "Tuesday", "morning", "don\u2019t", "touch", "Wi-Fi", "or", "$12.50"]);

      for (let i = 0; i < syncRes.timings.length; i++) {
        const t = syncRes.timings[i];
        expect(t.startSample).toBeGreaterThanOrEqual(0);
        expect(t.endSample).toBeGreaterThan(t.startSample);
        expect(t.endSample).toBeLessThanOrEqual(syncRes.pcm.length);
        expect(sentence.slice(t.charStart, t.charEnd)).toBe(t.text);
        if (i > 0) expect(t.startSample).toBeGreaterThanOrEqual(syncRes.timings[i - 1].startSample);
      }

      let firstTimings = undefined;
      let firstExpectedTotal = 0;
      let streamedSamples = 0;
      for await (const chunk of engine.stream(sentence)) {
        if (chunk.chunkIndex === 0) {
          firstTimings = chunk.timings;
          firstExpectedTotal = chunk.expectedTotalSamples ?? 0;
        }
        streamedSamples += chunk.pcm.length;
      }
      expect(firstTimings).toEqual(syncRes.timings);
      expect(firstExpectedTotal).toBe(streamedSamples);
      expect(streamedSamples).toBe(syncRes.pcm.length);

      if (!baseline) baseline = syncRes;
      else expect(syncRes.timings).toEqual(baseline.timings);
    }
  });

  it("snaps word seek onsets to low-energy phonetic valleys before plosives", async () => {
    const engine = await Synthesizer.create({ backend: "wat-relaxed" });
    const text = "stop pop top cop.";
    const res = engine.synthesize(text);
    const doc = segmentDocument(text, "en");
    expect(doc.sentences.length).toBe(1);

    const mapped = mapTimingsToWords(doc.sentences[0], res.timings, res.pcm.length);
    refineSeekOnsets(res.pcm, mapped);

    expect(mapped.length).toBe(4);
    for (let i = 0; i < mapped.length; i++) {
      expect(mapped[i].seekSample).toBeGreaterThanOrEqual(0);
      expect(mapped[i].seekSample).toBeLessThan(res.pcm.length);
      if (i > 0) expect(mapped[i].seekSample).toBeGreaterThan(mapped[i - 1].seekSample);
      const a = mapped[i].seekSample;
      const b = Math.min(res.pcm.length, a + Math.round(TTS_SAMPLE_RATE * 0.22));
      let e = 0;
      for (let s = a; s < b; s++) e += res.pcm[s] * res.pcm[s];
      expect(Math.sqrt(e / Math.max(1, b - a))).toBeGreaterThan(0.05);
    }
  });
});

describe("Unified AudioWorklet Timeline WSOLA & Equal-Power Crossfade DSP", () => {
  it("passes through bit-transparent audio at 1.0x COLA identity on a 1-segment timeline", () => {
    const { send, renderQuanta } = createWorkletHarness(TTS_SAMPLE_RATE);
    const src = makeHarmonicVoice(180, 0.3, TTS_SAMPLE_RATE);

    send({ type: "timelineReset", timelineId: 1, segments: 1, rate: 1.0 });
    send({ type: "timelineSegment", timelineId: 1, segmentIndex: 0, samples: src, final: true });
    send({ type: "timelineTarget", timelineId: 1, segmentIndex: 0, sample: 0, mode: "snap", rate: 1.0 });

    const out = renderQuanta(48);
    let maxErr = 0;
    for (let i = 200; i < 5000; i++) {
      const err = Math.abs(out[i] - src[i]);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(1e-5);
  });

  it("preserves fundamental pitch during WSOLA acceleration (1.5x) and slowdown (0.8x)", () => {
    const baseHz = 180;
    const src = makeHarmonicVoice(baseHz, 0.8, TTS_SAMPLE_RATE);

    for (const rate of [1.5, 0.8]) {
      const { send, renderQuanta, outbound } = createWorkletHarness(TTS_SAMPLE_RATE);
      send({ type: "timelineReset", timelineId: 1, segments: 1, rate });
      send({ type: "timelineSegment", timelineId: 1, segmentIndex: 0, samples: src, final: true });
      send({ type: "timelineTarget", timelineId: 1, segmentIndex: 0, sample: 0, mode: "snap", rate });

      const rendered = renderQuanta(220);
      expect(outbound.find((m) => m.type === "timelineEnded")).toBeDefined();

      let lastNonZero = rendered.length - 1;
      while (lastNonZero > 0 && Math.abs(rendered[lastNonZero]) < 1e-4) lastNonZero--;
      const expectedSamples = src.length / rate;
      expect(Math.abs(lastNonZero - expectedSamples) / expectedSamples).toBeLessThan(0.08);

      const active = rendered.subarray(0, Math.min(rendered.length, Math.floor(expectedSamples * 0.85)));
      const measuredHz = estimatePitchHz(active, TTS_SAMPLE_RATE);
      expect(Math.abs(measuredHz - baseHz) / baseHz).toBeLessThan(0.06);
    }
  });

  it("executes a click-free equal-power crossfade on mid-playback seek", () => {
    const { send, renderQuanta } = createWorkletHarness(TTS_SAMPLE_RATE);
    const src = new Float32Array(24000);
    src.fill(0.5, 0, 12000);
    src.fill(-0.5, 12000, 24000);

    send({ type: "timelineReset", timelineId: 1, segments: 1, rate: 1.0 });
    send({ type: "timelineSegment", timelineId: 1, segmentIndex: 0, samples: src, final: true });
    send({ type: "timelineTarget", timelineId: 1, segmentIndex: 0, sample: 0, mode: "snap", rate: 1.0 });

    const before = renderQuanta(10);
    expect(before[before.length - 1]).toBeCloseTo(0.5, 4);

    send({
      type: "timelineTarget",
      timelineId: 1,
      segmentIndex: 0,
      sample: 14000,
      mode: "snap",
      crossfadeMs: 18,
    });
    const after = renderQuanta(12);

    let prev = before[before.length - 1];
    let maxStep = 0;
    for (let i = 0; i < after.length; i++) {
      const step = Math.abs(after[i] - prev);
      if (step > maxStep) maxStep = step;
      prev = after[i];
    }
    expect(maxStep).toBeLessThan(0.02);
    expect(after[after.length - 1]).toBeCloseTo(-0.5, 4);
  });

  it("interpolates an extreme 30-second first-to-last-segment jump in <=300 ms and lands cleanly", () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(TTS_SAMPLE_RATE);
    send({ type: "timelineReset", timelineId: 1, segments: 10, rate: 1.0 });
    for (let s = 0; s < 10; s++) {
      send({
        type: "timelineSegment",
        timelineId: 1,
        segmentIndex: s,
        samples: makeHarmonicVoice(170 + s * 5, 3.0, TTS_SAMPLE_RATE),
        final: true,
      });
    }

    send({ type: "timelineTarget", timelineId: 1, segmentIndex: 0, sample: 0, mode: "snap", rate: 1.0 });
    renderQuanta(12);

    outbound.length = 0;
    send({
      type: "timelineTarget",
      timelineId: 1,
      segmentIndex: 9,
      sample: 24000,
      mode: "glide",
      crossfadeMs: 14,
    });
    const warpAudio = renderQuanta(80);

    const posEvents = outbound.filter((m) => m.type === "timelinePosition") as Array<{
      segmentIndex: number;
      sample: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;

    expect(posEvents.some((p) => p.warping && p.rate > 5)).toBe(true);
    expect(new Set(posEvents.map((p) => p.segmentIndex)).size).toBeGreaterThanOrEqual(4);
    const arrivalIdx = posEvents.findIndex((p) => p.segmentIndex === 9 && !p.chasing);
    expect(arrivalIdx).toBeGreaterThan(0);
    expect(posEvents[arrivalIdx].rate).toBeCloseTo(1.0, 2);

    let maxAbs = 0;
    let rmsSum = 0;
    for (let i = 0; i < warpAudio.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(warpAudio[i]));
      rmsSum += warpAudio[i] * warpAudio[i];
    }
    expect(maxAbs).toBeLessThanOrEqual(1.0);
    expect(Math.sqrt(rmsSum / warpAudio.length)).toBeGreaterThan(0.15);

    // Backward warp
    outbound.length = 0;
    send({
      type: "timelineTarget",
      timelineId: 1,
      segmentIndex: 1,
      sample: 4800,
      mode: "glide",
      crossfadeMs: 14,
    });
    renderQuanta(80);
    const revEvents = outbound.filter((m) => m.type === "timelinePosition") as Array<{
      segmentIndex: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;
    expect(revEvents.some((p) => p.warping && p.rate < -5)).toBe(true);
    expect(revEvents.some((p) => p.segmentIndex === 1 && !p.chasing)).toBe(true);
  });

  it("skims a 1-line (~4 s) forward jump at intelligible <=6.25x WSOLA without lossy warp", () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(TTS_SAMPLE_RATE);
    send({ type: "timelineReset", timelineId: 3, segments: 2, rate: 1.0 });
    send({ type: "timelineSegment", timelineId: 3, segmentIndex: 0, samples: makeHarmonicVoice(180, 4.0), final: true });
    send({ type: "timelineSegment", timelineId: 3, segmentIndex: 1, samples: makeHarmonicVoice(195, 4.0), final: true });

    send({ type: "timelineTarget", timelineId: 3, segmentIndex: 0, sample: 0, mode: "snap" });
    renderQuanta(8);

    outbound.length = 0;
    send({ type: "timelineTarget", timelineId: 3, segmentIndex: 1, sample: 4800, mode: "glide" });
    renderQuanta(240);

    const events = outbound.filter((m) => m.type === "timelinePosition") as Array<{
      segmentIndex: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;
    expect(events.some((e) => e.warping)).toBe(false);
    expect(events.some((e) => e.chasing && e.rate >= 2.5 && e.rate <= 6.25)).toBe(true);
    expect(events.some((e) => e.segmentIndex === 1 && !e.chasing && Math.abs(e.rate - 1.0) < 0.05)).toBe(true);
  });

  it("keeps active playhead anchored cleanly when earlier segments arrive out of order", () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(TTS_SAMPLE_RATE);
    send({ type: "timelineReset", timelineId: 2, segments: 3, rate: 1.0 });
    send({ type: "timelineSegment", timelineId: 2, segmentIndex: 2, samples: makeHarmonicVoice(200, 1.0), final: true });
    send({ type: "timelineTarget", timelineId: 2, segmentIndex: 2, sample: 4800, mode: "snap" });
    renderQuanta(10);

    outbound.length = 0;
    send({ type: "timelineSegment", timelineId: 2, segmentIndex: 0, samples: makeHarmonicVoice(150, 1.0), final: true });
    renderQuanta(10);

    const posEvents = outbound.filter((m) => m.type === "timelinePosition") as Array<{
      segmentIndex: number;
      sample: number;
    }>;
    expect(posEvents.length).toBeGreaterThan(0);
    for (const p of posEvents) {
      expect(p.segmentIndex).toBe(2);
      expect(p.sample).toBeGreaterThanOrEqual(4800);
    }
  });
  it("streams >10 seconds through the lossless FIFO queue without dropping samples and signals low-water backpressure", () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(TTS_SAMPLE_RATE);
    send({ type: "setLowWater", lowWaterMs: 250 });

    // Push 10 seconds of audio at once (exceeds old 8-second ring buffer limit!)
    const totalSamples = TTS_SAMPLE_RATE * 10;
    const chunkLen = 2400; // 100 ms chunks
    let seq = 0;
    for (let off = 0; off < totalSamples; off += chunkLen) {
      const chunk = new Float32Array(chunkLen);
      for (let i = 0; i < chunkLen; i++) chunk[i] = ((off + i) % 100) * 0.005;
      send({ type: "push", samples: chunk, seq: ++seq });
    }

    // Render all 10 seconds + margin in 128-sample quanta
    const rendered = renderQuanta(Math.ceil(totalSamples / 128) + 10);

    // Every sample from start through end must survive verbatim (zero overflow drops!)
    for (const idx of [0, 123, 24000, 192000, totalSamples - 1]) {
      expect(rendered[idx]).toBeCloseTo((idx % 100) * 0.005, 5);
    }

    // Low-water backpressure event must fire with the latest push sequence once bufferedMs <= 250
    const bufEvents = outbound.filter((m) => m.type === "buffer") as Array<{
      bufferedMs: number;
      seq: number;
    }>;
    expect(bufEvents.length).toBeGreaterThanOrEqual(1);
    expect(bufEvents[0].seq).toBe(seq);
    expect(bufEvents[0].bufferedMs).toBeLessThanOrEqual(250);
  });

  it("Speaker.play() applies pull backpressure at targetBufferMs and ignores stale seq notifications", async () => {
    const portMessages: Array<Record<string, unknown>> = [];
    const worklet: { onmessage: ((ev: MessageEvent) => void) | null } = { onmessage: null };
    const origNode = (globalThis as Record<string, unknown>).AudioWorkletNode;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;

    class MockWorkletNode {
      port = {
        set onmessage(fn: ((ev: MessageEvent) => void) | null) {
          worklet.onmessage = fn;
        },
        get onmessage() {
          return worklet.onmessage;
        },
        postMessage: (msg: Record<string, unknown>) => {
          portMessages.push(msg);
        },
      };
      connect() {}
      disconnect() {}
    }

    (globalThis as Record<string, unknown>).AudioWorkletNode = MockWorkletNode;
    URL.createObjectURL = () => "blob:mock-worklet";
    URL.revokeObjectURL = () => {};

    try {
      const mockCtx = {
        sampleRate: TTS_SAMPLE_RATE,
        state: "running",
        currentTime: 0,
        destination: {},
        resume: async () => {},
        close: async () => {},
        createGain: () => ({ gain: { value: 1, setTargetAtTime() {} }, connect() {}, disconnect() {} }),
        audioWorklet: { addModule: async () => {} },
      } as unknown as AudioContext;

      const player = new Speaker({ audioContext: mockCtx, sourceSampleRate: TTS_SAMPLE_RATE });

      let pulled = 0;
      async function* chunks() {
        for (let i = 0; i < 5; i++) {
          pulled++;
          yield new Float32Array(2400); // 100 ms per chunk
        }
      }

      const playDone = player.play(chunks(), { targetBufferMs: 250 });
      await new Promise((r) => setTimeout(r, 15));

      // Must stop pulling once bufferedMs reaches 300 ms (>= 250 ms targetBufferMs)
      expect(pulled).toBe(3);

      // Stale seq=1 notification must be ignored
      worklet.onmessage?.({ data: { type: "buffer", bufferedMs: 50, seq: 1 } } as MessageEvent);
      await new Promise((r) => setTimeout(r, 10));
      expect(pulled).toBe(3);

      // Matching seq=3 notification wakes play() to pull chunk 4 (now bufferedMs = 150 + 100 = 250 >= 250)
      worklet.onmessage?.({ data: { type: "buffer", bufferedMs: 150, seq: 3 } } as MessageEvent);
      await new Promise((r) => setTimeout(r, 10));
      expect(pulled).toBe(4);

      // Matching seq=4 notification wakes play() to pull final chunk 5 and complete
      worklet.onmessage?.({ data: { type: "buffer", bufferedMs: 100, seq: 4 } } as MessageEvent);
      await playDone;
      expect(pulled).toBe(5);

      await player.dispose();
    } finally {
      (globalThis as Record<string, unknown>).AudioWorkletNode = origNode;
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
    }
  });

  it("Speaker.unlock() never deadlocks when initial resume() hangs (iOS touchstart) and retries synchronously on next gesture", async () => {
    const origNode = (globalThis as Record<string, unknown>).AudioWorkletNode;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;

    class MockWorkletNode {
      port = { onmessage: null, postMessage() {} };
      connect() {}
      disconnect() {}
    }

    (globalThis as Record<string, unknown>).AudioWorkletNode = MockWorkletNode;
    URL.createObjectURL = () => "blob:mock-worklet";
    URL.revokeObjectURL = () => {};

    try {
      let state: AudioContextState = "suspended";
      let resumeCalls = 0;
      const addModuleUrls: string[] = [];

      const mockCtx = {
        sampleRate: TTS_SAMPLE_RATE,
        get state() {
          return state;
        },
        currentTime: 0,
        destination: {},
        resume: () => {
          resumeCalls++;
          if (resumeCalls === 1) {
            // Simulate iOS Safari touchstart: resume() returns a permanently pending Promise.
            return new Promise<void>(() => {});
          }
          state = "running";
          return Promise.resolve();
        },
        close: async () => {},
        createGain: () => ({ gain: { value: 1, setTargetAtTime() {} }, connect() {}, disconnect() {} }),
        audioWorklet: {
          addModule: async (url: string) => {
            addModuleUrls.push(url);
            if (url.startsWith("blob:")) throw new Error("WebKit rejected blob worklet URL");
          },
        },
      } as unknown as AudioContext;

      const player = new Speaker({ audioContext: mockCtx, sourceSampleRate: TTS_SAMPLE_RATE });

      // 1. First unlock() (simulating touchstart) must NOT hang even though resume() never resolves.
      await player.unlock();
      expect(resumeCalls).toBe(1);
      expect(player.ready).toBe(false);
      // Should also have fallen back cleanly from blob: URL to data: URI.
      expect(addModuleUrls.length).toBe(2);
      expect(addModuleUrls[0].startsWith("blob:")).toBe(true);
      expect(addModuleUrls[1].startsWith("data:text/javascript;charset=utf-8,")).toBe(true);
      expect(player.hasWorklet).toBe(true);

      // 2. Second unlock() (simulating touchend) must invoke ctx.resume() SYNCHRONOUSLY before awaiting.
      const secondUnlock = player.unlock();
      expect(resumeCalls).toBe(2);
      await secondUnlock;
      expect(player.ready).toBe(true);

      // 3. unlock() must never mutate the page-global navigator.audioSession.type (preserves getUserMedia / full-duplex on iOS Safari).
      const nav = globalThis.navigator as Navigator & { audioSession?: { type: string } };
      const hadSession = "audioSession" in nav;
      const prevSession = nav.audioSession;
      const mockSession = { type: "auto" };
      Object.defineProperty(nav, "audioSession", { value: mockSession, configurable: true, writable: true });
      try {
        await player.unlock();
        expect(mockSession.type).toBe("auto");
        mockSession.type = "play-and-record";
        await player.unlock();
        expect(mockSession.type).toBe("play-and-record");
      } finally {
        if (hadSession) Object.defineProperty(nav, "audioSession", { value: prevSession, configurable: true, writable: true });
        else delete (nav as { audioSession?: unknown }).audioSession;
      }

      await player.dispose();
    } finally {
      (globalThis as Record<string, unknown>).AudioWorkletNode = origNode;
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
    }
  });

  it("caches worklet module registration per shared AudioContext across dispose/recreate and resumes suspended context on enqueue()", async () => {
    const origNode = (globalThis as Record<string, unknown>).AudioWorkletNode;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;

    class MockWorkletNode {
      port = { onmessage: null, postMessage() {} };
      connect() {}
      disconnect() {}
    }

    (globalThis as Record<string, unknown>).AudioWorkletNode = MockWorkletNode;
    URL.createObjectURL = () => "blob:mock-worklet-shared";
    URL.revokeObjectURL = () => {};

    try {
      let state: AudioContextState | "interrupted" = "running";
      let addModuleCalls = 0;
      let resumeCalls = 0;
      let closeCalls = 0;

      const sharedCtx = {
        sampleRate: TTS_SAMPLE_RATE,
        get state() {
          return state;
        },
        currentTime: 0,
        destination: {},
        resume: async () => {
          resumeCalls++;
          state = "running";
        },
        close: async () => {
          closeCalls++;
          state = "closed";
        },
        createGain: () => ({ gain: { value: 1, setTargetAtTime() {} }, connect() {}, disconnect() {} }),
        audioWorklet: {
          addModule: async () => {
            addModuleCalls++;
            if (addModuleCalls > 1) {
              throw new DOMException("Duplicate AudioWorkletProcessor registration", "NotSupportedError");
            }
          },
        },
      } as unknown as AudioContext;

      const player1 = new Speaker({ audioContext: sharedCtx, sourceSampleRate: TTS_SAMPLE_RATE });
      await player1.unlock();
      expect(player1.hasWorklet).toBe(true);
      expect(addModuleCalls).toBe(1);

      await player1.dispose();
      expect(closeCalls).toBe(0);

      // Recreating Speaker on the same shared AudioContext must not call addModule() again
      const player2 = new Speaker({ audioContext: sharedCtx, sourceSampleRate: TTS_SAMPLE_RATE });
      await player2.unlock();
      expect(player2.hasWorklet).toBe(true);
      expect(addModuleCalls).toBe(1);

      // If getUserMedia() or an iOS interruption suspended/interrupted the context mid-stream, enqueue() triggers resume()
      state = "suspended";
      player2.enqueue(new Float32Array(256).fill(0.1));
      expect(resumeCalls).toBe(1);
      expect(sharedCtx.state).toBe("running");

      state = "interrupted";
      player2.enqueue(new Float32Array(256).fill(0.1));
      expect(resumeCalls).toBe(2);
      expect(sharedCtx.state).toBe("running");

      // Property setter symmetry (`muted` & `volume`) matches `Microphone.muted`
      player2.muted = true;
      expect(player2.muted).toBe(true);
      player2.volume = 0.4;
      expect(player2.volume).toBe(0.4);

      await player2.dispose();
      expect(closeCalls).toBe(0);
    } finally {
      (globalThis as Record<string, unknown>).AudioWorkletNode = origNode;
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
    }
  });

  it("WorkerSynthesizer cleans up worker on init failure, fails active streams on worker crash, and normalizes esm.sh WASM URLs", async () => {
    expect(normalizeCdnWasmUrl(new URL("https://esm.sh/warp-tts@0.2.0/es2022/dist-wasm/tts_wat_host_relaxed.wasm")).href).toBe(
      "https://esm.sh/warp-tts@0.2.0/dist-wasm/tts_wat_host_relaxed.wasm",
    );
    expect(normalizeCdnWasmUrl(new URL("file:///repo/dist-wasm/tts_c_simd128.wasm")).href).toBe("file:///repo/dist-wasm/tts_c_simd128.wasm");

    const makeMockWorker = (failInit: boolean) => {
      const listeners = new Map<string, Set<(ev: unknown) => void>>();
      let terminated = false;
      const emit = (type: string, ev: unknown) => {
        for (const fn of [...(listeners.get(type) ?? [])]) fn(ev);
      };
      const worker = {
        addEventListener: (type: string, fn: (ev: unknown) => void) => {
          let set = listeners.get(type);
          if (!set) listeners.set(type, (set = new Set()));
          set.add(fn);
        },
        removeEventListener: (type: string, fn: (ev: unknown) => void) => {
          listeners.get(type)?.delete(fn);
        },
        postMessage: (msg: { type: string; id?: number }) => {
          queueMicrotask(() => {
            if (msg.type === "init") {
              if (failInit) emit("message", { data: { type: "error", id: msg.id, message: "worker init boom" } });
              else emit("message", { data: { type: "ready", id: msg.id, backend: "wat-relaxed", initMs: 1 } });
            }
          });
        },
        terminate: () => {
          terminated = true;
        },
      } as unknown as Worker;
      return { worker, emit, isTerminated: () => terminated };
    };

    const failing = makeMockWorker(true);
    await expect(WorkerSynthesizer.create({ worker: () => failing.worker })).rejects.toThrow("worker init boom");
    expect(failing.isTerminated()).toBe(true);

    const live = makeMockWorker(false);
    const client = await WorkerSynthesizer.create({ worker: () => live.worker });
    const streamPromise = (async () => {
      for await (const _chunk of client.stream("Hello crash test.")) {
        // wait
      }
    })();
    await new Promise((r) => setTimeout(r, 10));
    live.emit("error", { message: "worker OOM" });
    await expect(streamPromise).rejects.toThrow("worker OOM");
    client.dispose();
    expect(live.isTerminated()).toBe(true);
  });

  it("Timeline.appendSegment() merges streamed chunks and plays full segment in fallback mode (no AudioWorklet)", async () => {
    const playedBuffers: Float32Array[] = [];
    const startedOffsets: number[] = [];

    const mockCtx = {
      sampleRate: TTS_SAMPLE_RATE,
      state: "running",
      currentTime: 0,
      destination: {},
      resume: async () => {},
      close: async () => {},
      createGain: () => ({ gain: { value: 1, setTargetAtTime() {} }, connect() {}, disconnect() {} }),
      createBuffer: (_ch: number, len: number) => {
        const data = new Float32Array(len);
        return {
          length: len,
          duration: len / TTS_SAMPLE_RATE,
          getChannelData: () => data,
        };
      },
      createBufferSource: () => {
        const src = {
          buffer: null as { getChannelData(ch: number): Float32Array } | null,
          playbackRate: { value: 1, setTargetAtTime() {} },
          onended: null as (() => void) | null,
          connect() {},
          start(_when?: number, offsetSec?: number) {
            if (src.buffer && src.buffer.getChannelData(0).length > 1) {
              playedBuffers.push(src.buffer.getChannelData(0).slice());
              startedOffsets.push(offsetSec ?? 0);
            }
          },
          stop() {},
        };
        return src;
      },
    } as unknown as AudioContext;

    const player = new Speaker({ audioContext: mockCtx, sourceSampleRate: TTS_SAMPLE_RATE });
    await player.unlock();
    expect(player.hasWorklet).toBe(false);

    const tl = player.createTimeline({ segments: 1, rate: 1.5 });
    const c0 = new Float32Array(1200).fill(0.25);
    const c1 = new Float32Array(2400).fill(0.5);

    tl.setSegment(0, c0, { final: false });
    tl.seek(0, 600);
    // Should wait until final chunk arrives instead of playing only the 50 ms prefix tile.
    expect(playedBuffers.length).toBe(0);

    tl.appendSegment(0, c1, { final: true });
    expect(playedBuffers.length).toBe(1);
    expect(playedBuffers[0].length).toBe(3600);
    expect(playedBuffers[0][0]).toBeCloseTo(0.25, 5);
    expect(playedBuffers[0][1200]).toBeCloseTo(0.5, 5);
    expect(startedOffsets[0]).toBeCloseTo(600 / TTS_SAMPLE_RATE, 5);

    await player.dispose();
  });
});

describe("Demo SpeechScrubber (live sentence synthesis atop Timeline)", () => {
  it("synthesizes one sentence on demand, glides within the active sentence, and chains cleanly", async () => {
    const engine = await Synthesizer.create({ backend: "wat-relaxed" });
    let synthCalls = 0;
    const countingSynth: SpeechSynthesizer = {
      backend: engine.backend,
      initMs: engine.initMs,
      sampleRate: engine.sampleRate,
      synthesize: (text, opts) => engine.synthesize(text, opts),
      stream: (input: TextInput, opts?: StreamOptions) => {
        synthCalls++;
        return engine.stream(input, opts);
      },
      createSession: (opts) => engine.createSession(opts),
      cancel: () => engine.cancel(),
      dispose: () => engine.dispose(),
    };

    const actions: Array<{ type: string; sample?: number; rate?: number }> = [];
    const hooks: { endCb: (() => void) | null; posCb: ((pos: TimelinePosition) => void) | null } = {
      endCb: null,
      posCb: null,
    };

    const mockHost: TimelineHost = {
      createTimeline(_opts?: TimelineOptions): Timeline {
        actions.push({ type: "createTimeline" });
        const tl = {
          active: true,
          setSegment: () => actions.push({ type: "setSegment" }),
          appendSegment: () => actions.push({ type: "appendSegment" }),
          seek: (_seg: number, sample: number) => actions.push({ type: "seek", sample }),
          glideTo: (_seg: number, sample: number) => actions.push({ type: "glideTo", sample }),
          setRate: (rate: number) => actions.push({ type: "setRate", rate }),
          stop: () => actions.push({ type: "stop" }),
          onPosition: (cb: (pos: TimelinePosition) => void) => {
            hooks.posCb = cb;
            return () => {
              hooks.posCb = null;
            };
          },
          onEnded: (cb: () => void) => {
            hooks.endCb = cb;
            return () => {
              hooks.endCb = null;
            };
          },
          onNeedSegment: () => () => {},
          dispose: () => {
            tl.active = false;
          },
        };
        return tl as unknown as Timeline;
      },
    };

    const states: ScrubberVisualState[] = [];
    const scrubber = new SpeechScrubber(countingSynth, mockHost, {
      baseRate: 1.5,
      onState: (s) => states.push(s),
    });

    const doc = scrubber.setDocument("First live sentence. Second live sentence.");
    expect(doc.sentences.length).toBe(2);

    // Zero pre-warming before user interaction
    await new Promise((r) => setTimeout(r, 30));
    expect(synthCalls).toBe(0);

    // 1. Click word 0 -> synthesizes sentence 0 live and reports latency + synthSeq
    scrubber.scrubToWord(0, { immediate: true });
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(1);
    expect(states.some((s) => s.synthSeq === 1 && (s.latencyMs ?? 0) > 0)).toBe(true);

    // 2. Hover word 2 inside the SAME active sentence -> WSOLA glide with zero re-synthesis
    scrubber.scrubToWord(2);
    expect(synthCalls).toBe(1);
    expect(actions[actions.length - 1].type).toBe("glideTo");

    // 3. Emit position inside sentence 0 -> tracks word highlight cleanly
    hooks.posCb?.({ segmentIndex: 0, sample: 6000, rate: 1.5, warping: false, chasing: false, playing: true });
    expect(states[states.length - 1].mode).toBe("reading");

    // 4. Natural sentence end -> automatically chains to sentence 1
    hooks.endCb?.();
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(2);
    expect(states.some((s) => s.synthSeq === 2 && s.sentenceIndex === 1)).toBe(true);

    scrubber.dispose();
  });
});
