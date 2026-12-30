// SPDX-License-Identifier: Apache-2.0
// Tests for subpath modularity, WASM host timings, unified AudioWorklet WSOLA/Hyper-Warp DSP,
// scoped AudioTimeline handles, and demo SpeechScrubber

import { describe, expect, it } from 'vitest';
import {
  SAMPLE_RATE,
  SpeechEngine,
  type ResolvedBackend,
  type SpeechSynthesizer,
  type SynthesizeOptions,
} from 'warp-tts/engine';
import {
  AudioPlayer,
  AudioTimeline,
  type TimelineOptions,
  type TimelinePosition,
} from 'warp-tts/player';
import { WorkerClient } from 'warp-tts/worker';
import { PCM_WORKLET_CODE, PCM_WORKLET_NAME } from '../src/worklet-processor.js';
import { mapTimingsToWords, refineSeekOnsets } from '../demo/src/alignment.ts';
import { SpeechScrubber, type ScrubberVisualState, type TimelineHost } from '../demo/src/scrubber.ts';
import { segmentDocument } from '../demo/src/segmenter.ts';

// ---- Deterministic AudioWorklet test harness executing the actual PCM_WORKLET_CODE ----

interface WorkletInstance {
  port: {
    onmessage: ((event: { data: unknown }) => void) | null;
    postMessage(msg: unknown): void;
  };
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}

function createWorkletHarness(outputSampleRate = SAMPLE_RATE): {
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

  const factory = new Function(
    'AudioWorkletProcessor',
    'registerProcessor',
    'sampleRate',
    PCM_WORKLET_CODE,
  );
  factory(MockAudioWorkletProcessor, registerProcessor, outputSampleRate);

  if (!registeredCtor) {
    throw new Error('Failed to register AudioWorkletProcessor in test harness');
  }

  const proc = new (registeredCtor as new (opts: unknown) => WorkletInstance)({
    processorOptions: { sourceSampleRate: SAMPLE_RATE },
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

function makeHarmonicVoice(freqHz: number, durationSec: number, sr = SAMPLE_RATE): Float32Array {
  const n = Math.round(durationSec * sr);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    out[i] =
      0.45 * Math.sin(2 * Math.PI * freqHz * t) +
      0.28 * Math.sin(2 * Math.PI * freqHz * 2 * t + 0.4) +
      0.16 * Math.sin(2 * Math.PI * freqHz * 3 * t + 1.1);
  }
  return out;
}

describe('Decoupled eigen subpaths & AudioTimeline scoping', () => {
  it('exposes clean engine, player, and worker subpaths independently', () => {
    expect(typeof SpeechEngine.create).toBe('function');
    expect(typeof AudioPlayer).toBe('function');
    expect(typeof AudioTimeline).toBe('function');
    expect(typeof WorkerClient.create).toBe('function');

    const player = new AudioPlayer({ sourceSampleRate: 24000, volume: 0.75 });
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

  it('routes AudioPlayer output to a custom destination node and streams PCM via play()', async () => {
    const connections: Array<{ from: string; to: unknown }> = [];
    const createdBuffers: Float32Array[] = [];
    const customDest = { label: 'custom-fx-bus' } as unknown as AudioNode;

    const mockGain = {
      gain: { value: 1, setTargetAtTime() {} },
      connect(dest: unknown) {
        connections.push({ from: 'gain', to: dest });
      },
      disconnect() {},
    };

    const mockCtx = {
      sampleRate: SAMPLE_RATE,
      state: 'running',
      currentTime: 0,
      destination: { label: 'default-dest' },
      resume: async () => {},
      close: async () => {},
      createGain: () => mockGain,
      createBuffer: (_ch: number, len: number) => {
        const data = new Float32Array(len);
        createdBuffers.push(data);
        return { duration: len / SAMPLE_RATE, getChannelData: () => data };
      },
      createBufferSource: () => ({
        buffer: null as unknown,
        onended: null as (() => void) | null,
        connect(dest: unknown) {
          connections.push({ from: 'source', to: dest });
        },
        start() {},
        stop() {},
      }),
    } as unknown as AudioContext;

    const player = new AudioPlayer({ audioContext: mockCtx, destination: customDest, volume: 0.5 });
    await player.play(Float32Array.from([0.1, -0.2, 0.3, -0.4]));

    expect(player.context).toBe(mockCtx);
    expect(player.output).toBe(mockGain);
    expect(connections.some((c) => c.from === 'gain' && c.to === customDest)).toBe(true);
    expect(createdBuffers.length).toBe(1);
    expect(Array.from(createdBuffers[0])).toEqual([
      Math.fround(0.1),
      Math.fround(-0.2),
      Math.fround(0.3),
      Math.fround(-0.4),
    ]);

    await player.dispose();
  });
});

describe('WASM host word timings', () => {
  it('emits exact monotonic word timings on chunk 0 across all 4 WASM backends', async () => {
    const sentence = 'At 7:45 on Tuesday morning, don\u2019t touch Wi-Fi or $12.50!';
    const backends: ResolvedBackend[] = ['wat-relaxed', 'wat-simd128', 'c-relaxed', 'c-simd128'];
    let baseline: ReturnType<SpeechEngine['synthesize']> | null = null;

    for (const backend of backends) {
      const engine = await SpeechEngine.create({ backend });
      const syncRes = engine.synthesize(sentence);

      expect(syncRes.timings.length).toBe(10);
      expect(syncRes.timings.map((t) => t.text)).toEqual([
        'At',
        '7:45',
        'on',
        'Tuesday',
        'morning',
        'don\u2019t',
        'touch',
        'Wi-Fi',
        'or',
        '$12.50',
      ]);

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
      for await (const chunk of engine.synthesizeStream(sentence)) {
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

  it('snaps word seek onsets to low-energy phonetic valleys before plosives', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    const text = 'stop pop top cop.';
    const res = engine.synthesize(text);
    const doc = segmentDocument(text, 'en');
    expect(doc.sentences.length).toBe(1);

    const mapped = mapTimingsToWords(doc.sentences[0], res.timings, res.pcm.length);
    refineSeekOnsets(res.pcm, mapped);

    expect(mapped.length).toBe(4);
    for (let i = 0; i < mapped.length; i++) {
      expect(mapped[i].seekSample).toBeGreaterThanOrEqual(0);
      expect(mapped[i].seekSample).toBeLessThan(res.pcm.length);
      if (i > 0) expect(mapped[i].seekSample).toBeGreaterThan(mapped[i - 1].seekSample);
      const a = mapped[i].seekSample;
      const b = Math.min(res.pcm.length, a + Math.round(SAMPLE_RATE * 0.22));
      let e = 0;
      for (let s = a; s < b; s++) e += res.pcm[s] * res.pcm[s];
      expect(Math.sqrt(e / Math.max(1, b - a))).toBeGreaterThan(0.05);
    }
  });
});

describe('Unified AudioWorklet Timeline WSOLA & Equal-Power Crossfade DSP', () => {
  it('passes through bit-transparent audio at 1.0x COLA identity on a 1-segment timeline', () => {
    const { send, renderQuanta } = createWorkletHarness(SAMPLE_RATE);
    const src = makeHarmonicVoice(180, 0.3, SAMPLE_RATE);

    send({ type: 'timelineReset', timelineId: 1, segments: 1, rate: 1.0 });
    send({ type: 'timelineSegment', timelineId: 1, segmentIndex: 0, samples: src, final: true });
    send({ type: 'timelineTarget', timelineId: 1, segmentIndex: 0, sample: 0, mode: 'snap', rate: 1.0 });

    const out = renderQuanta(48);
    let maxErr = 0;
    for (let i = 200; i < 5000; i++) {
      const err = Math.abs(out[i] - src[i]);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(1e-5);
  });

  it('preserves fundamental pitch during WSOLA acceleration (1.5x) and slowdown (0.8x)', () => {
    const baseHz = 180;
    const src = makeHarmonicVoice(baseHz, 0.8, SAMPLE_RATE);

    for (const rate of [1.5, 0.8]) {
      const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);
      send({ type: 'timelineReset', timelineId: 1, segments: 1, rate });
      send({ type: 'timelineSegment', timelineId: 1, segmentIndex: 0, samples: src, final: true });
      send({ type: 'timelineTarget', timelineId: 1, segmentIndex: 0, sample: 0, mode: 'snap', rate });

      const rendered = renderQuanta(220);
      expect(outbound.find((m) => m.type === 'timelineEnded')).toBeDefined();

      let lastNonZero = rendered.length - 1;
      while (lastNonZero > 0 && Math.abs(rendered[lastNonZero]) < 1e-4) lastNonZero--;
      const expectedSamples = src.length / rate;
      expect(Math.abs(lastNonZero - expectedSamples) / expectedSamples).toBeLessThan(0.08);

      const active = rendered.subarray(0, Math.min(rendered.length, Math.floor(expectedSamples * 0.85)));
      const measuredHz = estimatePitchHz(active, SAMPLE_RATE);
      expect(Math.abs(measuredHz - baseHz) / baseHz).toBeLessThan(0.06);
    }
  });

  it('executes a click-free equal-power crossfade on mid-playback seek', () => {
    const { send, renderQuanta } = createWorkletHarness(SAMPLE_RATE);
    const src = new Float32Array(24000);
    src.fill(0.5, 0, 12000);
    src.fill(-0.5, 12000, 24000);

    send({ type: 'timelineReset', timelineId: 1, segments: 1, rate: 1.0 });
    send({ type: 'timelineSegment', timelineId: 1, segmentIndex: 0, samples: src, final: true });
    send({ type: 'timelineTarget', timelineId: 1, segmentIndex: 0, sample: 0, mode: 'snap', rate: 1.0 });

    const before = renderQuanta(10);
    expect(before[before.length - 1]).toBeCloseTo(0.5, 4);

    send({
      type: 'timelineTarget',
      timelineId: 1,
      segmentIndex: 0,
      sample: 14000,
      mode: 'snap',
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

  it('interpolates an extreme 30-second first-to-last-segment jump in <=300 ms and lands cleanly', () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);
    send({ type: 'timelineReset', timelineId: 1, segments: 10, rate: 1.0 });
    for (let s = 0; s < 10; s++) {
      send({
        type: 'timelineSegment',
        timelineId: 1,
        segmentIndex: s,
        samples: makeHarmonicVoice(170 + s * 5, 3.0, SAMPLE_RATE),
        final: true,
      });
    }

    send({ type: 'timelineTarget', timelineId: 1, segmentIndex: 0, sample: 0, mode: 'snap', rate: 1.0 });
    renderQuanta(12);

    outbound.length = 0;
    send({
      type: 'timelineTarget',
      timelineId: 1,
      segmentIndex: 9,
      sample: 24000,
      mode: 'glide',
      crossfadeMs: 14,
    });
    const warpAudio = renderQuanta(80);

    const posEvents = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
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
      type: 'timelineTarget',
      timelineId: 1,
      segmentIndex: 1,
      sample: 4800,
      mode: 'glide',
      crossfadeMs: 14,
    });
    renderQuanta(80);
    const revEvents = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      segmentIndex: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;
    expect(revEvents.some((p) => p.warping && p.rate < -5)).toBe(true);
    expect(revEvents.some((p) => p.segmentIndex === 1 && !p.chasing)).toBe(true);
  });

  it('skims a 1-line (~4 s) forward jump at intelligible <=6.25x WSOLA without lossy warp', () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);
    send({ type: 'timelineReset', timelineId: 3, segments: 2, rate: 1.0 });
    send({ type: 'timelineSegment', timelineId: 3, segmentIndex: 0, samples: makeHarmonicVoice(180, 4.0), final: true });
    send({ type: 'timelineSegment', timelineId: 3, segmentIndex: 1, samples: makeHarmonicVoice(195, 4.0), final: true });

    send({ type: 'timelineTarget', timelineId: 3, segmentIndex: 0, sample: 0, mode: 'snap' });
    renderQuanta(8);

    outbound.length = 0;
    send({ type: 'timelineTarget', timelineId: 3, segmentIndex: 1, sample: 4800, mode: 'glide' });
    renderQuanta(240);

    const events = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      segmentIndex: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;
    expect(events.some((e) => e.warping)).toBe(false);
    expect(events.some((e) => e.chasing && e.rate >= 2.5 && e.rate <= 6.25)).toBe(true);
    expect(events.some((e) => e.segmentIndex === 1 && !e.chasing && Math.abs(e.rate - 1.0) < 0.05)).toBe(true);
  });

  it('keeps active playhead anchored cleanly when earlier segments arrive out of order', () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);
    send({ type: 'timelineReset', timelineId: 2, segments: 3, rate: 1.0 });
    send({ type: 'timelineSegment', timelineId: 2, segmentIndex: 2, samples: makeHarmonicVoice(200, 1.0), final: true });
    send({ type: 'timelineTarget', timelineId: 2, segmentIndex: 2, sample: 4800, mode: 'snap' });
    renderQuanta(10);

    outbound.length = 0;
    send({ type: 'timelineSegment', timelineId: 2, segmentIndex: 0, samples: makeHarmonicVoice(150, 1.0), final: true });
    renderQuanta(10);

    const posEvents = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      segmentIndex: number;
      sample: number;
    }>;
    expect(posEvents.length).toBeGreaterThan(0);
    for (const p of posEvents) {
      expect(p.segmentIndex).toBe(2);
      expect(p.sample).toBeGreaterThanOrEqual(4800);
    }
  });
});

describe('Demo SpeechScrubber (live sentence synthesis atop AudioTimeline)', () => {
  it('synthesizes one sentence on demand, glides within the active sentence, and chains cleanly', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    let synthCalls = 0;
    const countingSynth: SpeechSynthesizer = {
      backend: engine.backend,
      initMs: engine.initMs,
      sampleRate: engine.sampleRate,
      synthesize: (text, opts) => engine.synthesize(text, opts),
      synthesizeStream: (text: string, opts?: SynthesizeOptions) => {
        synthCalls++;
        return engine.synthesizeStream(text, opts);
      },
      createDuplexStream: (opts) => engine.createDuplexStream(opts),
      cancel: () => engine.cancel(),
      dispose: () => engine.dispose(),
    };

    const actions: Array<{ type: string; sample?: number; rate?: number }> = [];
    let endCb: (() => void) | null = null;
    let posCb: ((pos: TimelinePosition) => void) | null = null;

    const mockHost: TimelineHost = {
      createTimeline(_opts?: TimelineOptions): AudioTimeline {
        actions.push({ type: 'createTimeline' });
        const tl = {
          active: true,
          setSegment: () => actions.push({ type: 'setSegment' }),
          appendSegment: () => actions.push({ type: 'appendSegment' }),
          seek: (_seg: number, sample: number) => actions.push({ type: 'seek', sample }),
          glideTo: (_seg: number, sample: number) => actions.push({ type: 'glideTo', sample }),
          setRate: (rate: number) => actions.push({ type: 'setRate', rate }),
          stop: () => actions.push({ type: 'stop' }),
          onPosition: (cb: (pos: TimelinePosition) => void) => {
            posCb = cb;
            return () => {
              posCb = null;
            };
          },
          onEnded: (cb: () => void) => {
            endCb = cb;
            return () => {
              endCb = null;
            };
          },
          onNeedSegment: () => () => {},
          dispose: () => {
            tl.active = false;
          },
        };
        return tl as unknown as AudioTimeline;
      },
    };

    const states: ScrubberVisualState[] = [];
    const scrubber = new SpeechScrubber(countingSynth, mockHost, {
      baseRate: 1.5,
      onState: (s) => states.push(s),
    });

    const doc = scrubber.setDocument('First live sentence. Second live sentence.');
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
    expect(actions[actions.length - 1].type).toBe('glideTo');

    // 3. Emit position inside sentence 0 -> tracks word highlight cleanly
    posCb?.({ segmentIndex: 0, sample: 6000, rate: 1.5, warping: false, chasing: false, playing: true });
    expect(states[states.length - 1].mode).toBe('reading');

    // 4. Natural sentence end -> automatically chains to sentence 1
    endCb?.();
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(2);
    expect(states.some((s) => s.synthSeq === 2 && s.sentenceIndex === 1)).toBe(true);

    scrubber.dispose();
  });
});
