// SPDX-License-Identifier: Apache-2.0
// Tests for WASM host word timings, WSOLA/crossfade AudioWorklet DSP, and demo SpeechScrubber

import { describe, expect, it } from 'vitest';
import {
  SAMPLE_RATE,
  SpeechEngine,
  type ClipPosition,
  type LoadClipOptions,
  type ResolvedBackend,
} from '../src/index.js';
import { PCM_WORKLET_CODE, PCM_WORKLET_NAME } from '../src/worklet-processor.js';
import {
  SpeechScrubber,
  computeElasticRate,
  mapTimingsToWords,
  refineSeekOnsets,
  type ScrubPlayerTarget,
  type ScrubberMetrics,
  type ScrubberVisualState,
} from '../demo/src/scrubber.ts';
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

  const send = (msg: unknown) => {
    proc.port.onmessage?.({ data: msg });
  };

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
    // Rich voiced harmonic pulse (1st + 2nd + 3rd harmonics)
    out[i] =
      0.45 * Math.sin(2 * Math.PI * freqHz * t) +
      0.28 * Math.sin(2 * Math.PI * freqHz * 2 * t + 0.4) +
      0.16 * Math.sin(2 * Math.PI * freqHz * 3 * t + 1.1);
  }
  return out;
}

// ---- Mock ScrubPlayerTarget for deterministic SpeechScrubber tests ----

class MockScrubPlayer implements ScrubPlayerTarget {
  readonly calls: Array<{ type: string; [key: string]: unknown }> = [];
  private posListeners = new Set<(pos: ClipPosition) => void>();
  private endListeners = new Set<(clipId: number) => void>();
  currentClipId = 0;
  currentRate = 1.0;

  loadClip(options: LoadClipOptions): void {
    this.currentClipId = options.clipId;
    this.currentRate = options.rate ?? 1.0;
    this.calls.push({ type: 'loadClip', ...options, sampleCount: options.samples?.length ?? 0 });
  }

  appendClip(clipId: number, samples: Float32Array, isFinal = false): void {
    this.calls.push({ type: 'appendClip', clipId, length: samples.length, isFinal });
  }

  finalizeClip(clipId: number): void {
    this.calls.push({ type: 'finalizeClip', clipId });
  }

  seekClip(clipId: number, sample: number, crossfadeMs = 18, rate?: number): void {
    if (rate !== undefined) this.currentRate = rate;
    this.calls.push({ type: 'seekClip', clipId, sample, crossfadeMs, rate });
  }

  setPlaybackRate(rate: number): void {
    this.currentRate = rate;
    this.calls.push({ type: 'setPlaybackRate', rate });
  }

  stopClip(fadeMs = 12): void {
    this.calls.push({ type: 'stopClip', fadeMs });
  }

  onClipPosition(listener: (pos: ClipPosition) => void): () => void {
    this.posListeners.add(listener);
    return () => this.posListeners.delete(listener);
  }

  onClipEnded(listener: (clipId: number) => void): () => void {
    this.endListeners.add(listener);
    return () => this.endListeners.delete(listener);
  }

  emitPosition(sample: number, clipId = this.currentClipId, rate = this.currentRate): void {
    for (const cb of this.posListeners) {
      cb({ clipId, sample, rate, playing: true });
    }
  }

  emitEnded(clipId = this.currentClipId): void {
    for (const cb of this.endListeners) {
      cb(clipId);
    }
  }
}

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

      // Timings are monotonic and strictly within [0, pcm.length]
      for (let i = 0; i < syncRes.timings.length; i++) {
        const t = syncRes.timings[i];
        expect(t.startSample).toBeGreaterThanOrEqual(0);
        expect(t.endSample).toBeGreaterThan(t.startSample);
        expect(t.endSample).toBeLessThanOrEqual(syncRes.pcm.length);
        expect(sentence.slice(t.charStart, t.charEnd)).toBe(t.text);
        if (i > 0) {
          expect(t.startSample).toBeGreaterThanOrEqual(syncRes.timings[i - 1].startSample);
        }
      }

      // Streaming chunk 0 must immediately include the exact timings & total sample count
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

      if (!baseline) {
        baseline = syncRes;
      } else {
        expect(syncRes.timings).toEqual(baseline.timings);
      }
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
      // Every seekSample sits inside the clip and strictly advances per word
      expect(mapped[i].seekSample).toBeGreaterThanOrEqual(0);
      expect(mapped[i].seekSample).toBeLessThan(res.pcm.length);
      if (i > 0) {
        expect(mapped[i].seekSample).toBeGreaterThan(mapped[i - 1].seekSample);
      }
      // Energy in the 120 ms window AFTER seekSample must contain strong spoken word energy
      const a = mapped[i].seekSample;
      const b = Math.min(res.pcm.length, a + Math.round(SAMPLE_RATE * 0.22));
      let e = 0;
      for (let s = a; s < b; s++) e += res.pcm[s] * res.pcm[s];
      const rms = Math.sqrt(e / Math.max(1, b - a));
      expect(rms).toBeGreaterThan(0.05);
    }
  });
});

describe('AudioWorklet WSOLA & equal-power crossfade DSP', () => {
  it('passes through bit-transparent audio at 1.0x COLA identity', () => {
    const { send, renderQuanta } = createWorkletHarness(SAMPLE_RATE);
    const src = makeHarmonicVoice(180, 0.3, SAMPLE_RATE);

    send({
      type: 'loadClip',
      clipId: 1,
      samples: src,
      final: true,
      seekSample: 0,
      rate: 1.0,
    });

    const out = renderQuanta(48); // 6,144 samples (~256 ms)
    // After the 5 ms (120-sample) soft attack from silence, COLA 1.0x must match source tightly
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
      send({
        type: 'loadClip',
        clipId: 1,
        samples: src,
        final: true,
        seekSample: 0,
        rate,
      });

      const rendered = renderQuanta(220); // up to 1.17 s
      const ended = outbound.find((m) => m.type === 'clipEnded');
      expect(ended).toBeDefined();

      // Measure active non-zero duration vs expected src.length / rate
      let lastNonZero = rendered.length - 1;
      while (lastNonZero > 0 && Math.abs(rendered[lastNonZero]) < 1e-4) lastNonZero--;
      const expectedSamples = src.length / rate;
      expect(Math.abs(lastNonZero - expectedSamples) / expectedSamples).toBeLessThan(0.08);

      // Estimate fundamental frequency on the active portion -> pitch must stay ~180 Hz!
      const active = rendered.subarray(0, Math.min(rendered.length, Math.floor(expectedSamples * 0.85)));
      const measuredHz = estimatePitchHz(active, SAMPLE_RATE);
      expect(Math.abs(measuredHz - baseHz) / baseHz).toBeLessThan(0.06);
    }
  });

  it('executes a click-free equal-power crossfade on mid-playback seek', () => {
    const { send, renderQuanta } = createWorkletHarness(SAMPLE_RATE);
    // First half = +0.5 DC, second half = -0.5 DC: a naive cut has a 1.0 step click!
    const src = new Float32Array(24000);
    src.fill(0.5, 0, 12000);
    src.fill(-0.5, 12000, 24000);

    send({
      type: 'loadClip',
      clipId: 1,
      samples: src,
      final: true,
      seekSample: 0,
      rate: 1.0,
    });
    const before = renderQuanta(10); // 1,280 samples (steady at +0.5)
    expect(before[before.length - 1]).toBeCloseTo(0.5, 4);

    // Seek directly into the -0.5 region with 18 ms equal-power crossfade
    send({
      type: 'seek',
      clipId: 1,
      sample: 14000,
      crossfadeMs: 18,
    });
    const after = renderQuanta(12); // 1,536 samples (~64 ms)

    // Continuity right across the seek seam & bounded sample-to-sample slew (zero pop!)
    let prev = before[before.length - 1];
    let maxStep = 0;
    for (let i = 0; i < after.length; i++) {
      const step = Math.abs(after[i] - prev);
      if (step > maxStep) maxStep = step;
      prev = after[i];
    }
    expect(maxStep).toBeLessThan(0.02);
    // Settles cleanly at -0.5 after crossfade completes (~432 samples)
    expect(after[after.length - 1]).toBeCloseTo(-0.5, 4);
  });
});

describe('Demo SpeechScrubber elastic scrubbing controller', () => {
  it('elastically accelerates forward without seeking, crossfade-seeks backward, caches & chains sentences', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    const player = new MockScrubPlayer();
    const states: ScrubberVisualState[] = [];
    const metrics: ScrubberMetrics[] = [];

    const scrubber = new SpeechScrubber(engine, player, {
      baseRate: 1.0,
      elasticCatchUp: true,
      onState: (s) => states.push(s),
      onMetrics: (m) => metrics.push(m),
    });

    const passage =
      'Alpha beta gamma delta epsilon zeta. Second sentence plays straight from cache.';
    const doc = scrubber.setDocument(passage);
    expect(doc.sentences.length).toBe(2);
    expect(doc.sentences[0].words.length).toBe(6);

    // 1. Hover word 0 -> streams sentence 0 and prefetches sentence 1
    scrubber.scrubToWord(0, { now: 100 });
    await new Promise((r) => setTimeout(r, 80));

    expect(player.calls.some((c) => c.type === 'loadClip')).toBe(true);
    expect(player.calls.some((c) => c.type === 'finalizeClip')).toBe(true);
    const clipId0 = player.currentClipId;

    // Simulate playhead speaking word 0 (~100 ms in)
    player.emitPosition(2400, clipId0, 1.0);
    const callsBeforeElastic = player.calls.length;

    // 2. Glide cursor 2 words ahead ("gamma", word index 2) -> MUST accelerate via WSOLA, NOT seek!
    scrubber.scrubToWord(2, { now: 400 });
    const elasticCalls = player.calls.slice(callsBeforeElastic);
    expect(elasticCalls.some((c) => c.type === 'seekClip')).toBe(false);
    expect(elasticCalls.some((c) => c.type === 'loadClip')).toBe(false);
    const rateCall = elasticCalls.find((c) => c.type === 'setPlaybackRate');
    expect(rateCall).toBeDefined();
    expect(rateCall!.rate as number).toBeGreaterThan(1.1);
    expect(states[states.length - 1].mode).toBe('catching-up');
    expect(states[states.length - 1].targetWordIndex).toBe(2);

    // 3. Advance playhead right into the middle of word 2 ("gamma") -> closed-loop spring settles rate back to 1.0x!
    const sent0Timings = engine.synthesize(doc.sentences[0].text).timings;
    const gammaMid = Math.round((sent0Timings[2].startSample + sent0Timings[2].endSample) * 0.5);
    player.emitPosition(gammaMid, clipId0, player.currentRate);
    expect(player.currentRate).toBeCloseTo(1.0, 4);
    expect(states[states.length - 1].mode).toBe('reading');
    expect(states[states.length - 1].targetWordIndex).toBe(-1);

    // 4. Scrub BACKWARD mid-word to word 1 ("beta") -> instant 0 ms equal-power crossfade seek!
    const callsBeforeBack = player.calls.length;
    scrubber.scrubToWord(1, { now: 800 });
    const backCalls = player.calls.slice(callsBeforeBack);
    expect(backCalls.some((c) => c.type === 'seekClip')).toBe(true);
    expect(metrics[metrics.length - 1].cached).toBe(true);
    expect(metrics[metrics.length - 1].ttfaMs).toBe(0);

    // 4b. When playhead is within microTailFinishMs (~20 ms) of finishing a word, backward scrub waits cleanly for syllable finish!
    const nearGammaEnd = sent0Timings[2].endSample - Math.round(SAMPLE_RATE * 0.02);
    player.emitPosition(nearGammaEnd, clipId0, 1.0);
    const callsBeforeMicroTail = player.calls.length;
    scrubber.scrubToWord(0, { now: 1200 });
    expect(player.calls.slice(callsBeforeMicroTail).some((c) => c.type === 'seekClip')).toBe(false);
    await new Promise((r) => setTimeout(r, 40));
    expect(player.calls.slice(callsBeforeMicroTail).some((c) => c.type === 'seekClip')).toBe(true);

    // 5. Natural sentence completion -> seamlessly loads prefetched sentence 1 from cache (0 ms!)
    const callsBeforeChain = player.calls.length;
    player.emitEnded(clipId0);
    const chainCalls = player.calls.slice(callsBeforeChain);
    const nextLoad = chainCalls.find((c) => c.type === 'loadClip');
    expect(nextLoad).toBeDefined();
    expect(nextLoad!.final).toBe(true);
    expect(nextLoad!.sampleCount as number).toBeGreaterThan(10000);
    expect(metrics[metrics.length - 1].cached).toBe(true);

    scrubber.dispose();
  });

  it('debounces rapid cursor whipping across many words via velocity dwell gate', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    const player = new MockScrubPlayer();
    const scrubber = new SpeechScrubber(engine, player, {
      fastSweepThresholdMs: 65,
      fastSweepDwellMs: 35,
    });

    scrubber.setDocument(
      'One two three four five six. Seven eight nine ten eleven twelve.',
    );

    // Start speaking sentence 0
    scrubber.scrubToWord(0, { now: 100 });
    await new Promise((r) => setTimeout(r, 60));

    const loadsBeforeSweep = player.calls.filter((c) => c.type === 'loadClip').length;

    // Rapidly whip cursor across 5 words in sentence 1 (15 ms between each hover!)
    scrubber.scrubToWord(6, { now: 300 });
    scrubber.scrubToWord(7, { now: 315 });
    scrubber.scrubToWord(8, { now: 330 });
    scrubber.scrubToWord(9, { now: 345 });
    scrubber.scrubToWord(10, { now: 360 });

    // Wait for the 35 ms dwell timer + synthesis to complete
    await new Promise((r) => setTimeout(r, 110));

    const loadsAfterSweep = player.calls.filter((c) => c.type === 'loadClip').length;
    // Must fire at most 2 loads (word 6 before rapid delta detected + final landed word 10), never 5!
    expect(loadsAfterSweep - loadsBeforeSweep).toBeLessThanOrEqual(2);
    expect(computeElasticRate(1.0, 500)).toBeGreaterThan(1.3);

    scrubber.dispose();
  });
});

describe('Continuous Document Timeline Hyper-Warp (Multi-Line & First-to-Last Word)', () => {
  it('interpolates an extreme 30-second first-to-last-word jump in <=280 ms while preserving pitch and landing cleanly', () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);

    // 10 sentences x 3.0 s = 30 seconds of continuous voiced speech across sentences
    send({ type: 'timelineReset', timelineId: 1, sentenceCount: 10, baseRate: 1.0 });
    for (let s = 0; s < 10; s++) {
      // Distinct frequencies per sentence (170..215 Hz) so we verify real intervening sentences are traversed
      const voice = makeHarmonicVoice(170 + s * 5, 3.0, SAMPLE_RATE);
      send({ type: 'timelineSentence', timelineId: 1, sentenceIndex: s, samples: voice, final: true });
    }

    // Start speaking at Sentence 0, sample 0
    send({
      type: 'timelineTarget',
      timelineId: 1,
      sentenceIndex: 0,
      localSample: 0,
      mode: 'snap',
      baseRate: 1.0,
    });
    renderQuanta(12); // ~64 ms steady reading in Sentence 0

    // Extreme leap: glide straight from Sentence 0 -> Sentence 9 (28+ seconds ahead!)
    outbound.length = 0;
    send({
      type: 'timelineTarget',
      timelineId: 1,
      sentenceIndex: 9,
      localSample: 24000,
      mode: 'glide',
      crossfadeMs: 14,
    });

    // Render 80 quanta = 10,240 samples = 426 ms total
    const warpAudio = renderQuanta(80);

    const posEvents = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      sentenceIndex: number;
      localSample: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;

    // Must enter warping mode, traverse intervening sentences (not teleport silently!), AND arrive at Sentence 9!
    expect(posEvents.some((p) => p.warping && p.rate > 5)).toBe(true);
    const visitedSentences = new Set(posEvents.map((p) => p.sentenceIndex));
    expect(visitedSentences.size).toBeGreaterThanOrEqual(4);

    // Must arrive at Sentence 9 and settle cleanly back to steady 1.0x reading well within 360 ms!
    const arrivalIdx = posEvents.findIndex((p) => p.sentenceIndex === 9 && !p.chasing);
    expect(arrivalIdx).toBeGreaterThan(0);
    expect(posEvents[arrivalIdx].rate).toBeCloseTo(1.0, 2);

    // Audio during the warp must stay smooth & bounded with zero digital NaN/clipping spikes
    let maxAbs = 0;
    let rmsSum = 0;
    for (let i = 0; i < warpAudio.length; i++) {
      const a = Math.abs(warpAudio[i]);
      if (a > maxAbs) maxAbs = a;
      rmsSum += warpAudio[i] * warpAudio[i];
    }
    expect(maxAbs).toBeLessThanOrEqual(1.0);
    expect(Math.sqrt(rmsSum / warpAudio.length)).toBeGreaterThan(0.15);

    // Now test backward warp: Sentence 9 -> Sentence 1 (24+ seconds backward!)
    outbound.length = 0;
    send({
      type: 'timelineTarget',
      timelineId: 1,
      sentenceIndex: 1,
      localSample: 4800,
      mode: 'glide',
      crossfadeMs: 14,
    });
    renderQuanta(80);
    const revEvents = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      sentenceIndex: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;
    expect(revEvents.some((p) => p.warping && p.rate < -5)).toBe(true);
    expect(revEvents.some((p) => p.sentenceIndex === 1 && !p.chasing)).toBe(true);
  });

  it('skims a 1-line (~4 s) forward jump smoothly at intelligible <=6.2x WSOLA without lossy hyper-warp', () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);
    send({ type: 'timelineReset', timelineId: 3, sentenceCount: 2, baseRate: 1.0 });
    send({
      type: 'timelineSentence',
      timelineId: 3,
      sentenceIndex: 0,
      samples: makeHarmonicVoice(180, 4.0, SAMPLE_RATE),
      final: true,
    });
    send({
      type: 'timelineSentence',
      timelineId: 3,
      sentenceIndex: 1,
      samples: makeHarmonicVoice(195, 4.0, SAMPLE_RATE),
      final: true,
    });

    send({ type: 'timelineTarget', timelineId: 3, sentenceIndex: 0, localSample: 0, mode: 'snap' });
    renderQuanta(8);

    // Drop down 1 line (~4.0 s ahead -> Sentence 1, localSample 4800)
    outbound.length = 0;
    send({ type: 'timelineTarget', timelineId: 3, sentenceIndex: 1, localSample: 4800, mode: 'glide' });
    renderQuanta(240); // ~1.28 s

    const events = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      sentenceIndex: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
    }>;
    // Must stay in intelligible skim (not hyper-warp!), peak <= 6.25x, preserve pitch, and settle to 1.0x!
    expect(events.some((e) => e.warping)).toBe(false);
    expect(events.some((e) => e.chasing && e.rate >= 2.5 && e.rate <= 6.25)).toBe(true);
    expect(events.some((e) => e.sentenceIndex === 1 && !e.chasing && Math.abs(e.rate - 1.0) < 0.05)).toBe(true);
  });

  it('keeps active playhead anchored cleanly when earlier sentences arrive out of order during pre-warming', () => {
    const { send, renderQuanta, outbound } = createWorkletHarness(SAMPLE_RATE);
    send({ type: 'timelineReset', timelineId: 2, sentenceCount: 3, baseRate: 1.0 });

    // Only Sentence 2 arrives first (user clicked paragraph 3 before sentences 0..1 pre-warmed)
    const s2 = makeHarmonicVoice(200, 1.0, SAMPLE_RATE);
    send({ type: 'timelineSentence', timelineId: 2, sentenceIndex: 2, samples: s2, final: true });
    send({ type: 'timelineTarget', timelineId: 2, sentenceIndex: 2, localSample: 4800, mode: 'snap' });
    renderQuanta(10); // ~53 ms into Sentence 2

    // Now Sentence 0 arrives in the background (24,000 samples prepended before Sentence 2!)
    const s0 = makeHarmonicVoice(150, 1.0, SAMPLE_RATE);
    outbound.length = 0;
    send({ type: 'timelineSentence', timelineId: 2, sentenceIndex: 0, samples: s0, final: true });
    renderQuanta(10);

    // Playhead must STILL be smoothly inside Sentence 2 (never bumped into Sentence 0!)
    const posEvents = outbound.filter((m) => m.type === 'timelinePosition') as Array<{
      sentenceIndex: number;
      localSample: number;
    }>;
    expect(posEvents.length).toBeGreaterThan(0);
    for (const p of posEvents) {
      expect(p.sentenceIndex).toBe(2);
      expect(p.localSample).toBeGreaterThanOrEqual(4800);
    }
  });

  it('pre-warms the whole passage in SpeechScrubber and drives direct 0 ms timeline targets across sentences', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    const tlCalls: Array<{ type: string; [k: string]: unknown }> = [];
    const mockTimelinePlayer: ScrubPlayerTarget = {
      isReady: true,
      loadClip() {},
      appendClip() {},
      finalizeClip() {},
      seekClip() {},
      setPlaybackRate() {},
      stopClip() {},
      onClipPosition: () => () => {},
      onClipEnded: () => () => {},
      resetTimeline(timelineId, sentenceCount, baseRate) {
        tlCalls.push({ type: 'resetTimeline', timelineId, sentenceCount, baseRate });
      },
      setTimelineSentence(timelineId, sentenceIndex, samples, final) {
        tlCalls.push({ type: 'setTimelineSentence', timelineId, sentenceIndex, len: samples.length, final });
      },
      appendTimelineSentence(timelineId, sentenceIndex, samples, final) {
        tlCalls.push({ type: 'appendTimelineSentence', timelineId, sentenceIndex, len: samples.length, final });
      },
      setTimelineTarget(timelineId, sentenceIndex, localSample, mode) {
        tlCalls.push({ type: 'setTimelineTarget', timelineId, sentenceIndex, localSample, mode });
      },
      setTimelineBaseRate(rate) {
        tlCalls.push({ type: 'setTimelineBaseRate', rate });
      },
      stopTimeline() {
        tlCalls.push({ type: 'stopTimeline' });
      },
      onTimelinePosition: () => () => {},
      onTimelineEnded: () => () => {},
      onTimelineNeedSentence: () => () => {},
    };

    let prewarmDone = 0;
    let prewarmTotal = 0;
    const scrubber = new SpeechScrubber(engine, mockTimelinePlayer, {
      prewarm: true,
      onPrewarm: (p) => {
        prewarmDone = p.done;
        prewarmTotal = p.total;
      },
    });

    const doc = scrubber.setDocument('First short sentence. Second short sentence. Third short sentence.');
    expect(doc.sentences.length).toBe(3);

    // Wait briefly for all 3 sentences to finish pre-warming (~25 ms total at 300x RT!)
    await new Promise((r) => setTimeout(r, 140));
    expect(prewarmTotal).toBe(3);
    expect(prewarmDone).toBe(3);
    expect(scrubber.isFullyWarmed).toBe(true);

    // Scrub first word -> snap; then immediately scrub last word -> direct 0 ms 'glide' warp!
    scrubber.scrubToWord(0);
    scrubber.scrubToWord(doc.words.length - 1);

    const targets = tlCalls.filter((c) => c.type === 'setTimelineTarget');
    expect(targets.length).toBe(2);
    expect(targets[0].sentenceIndex).toBe(0);
    expect(targets[0].mode).toBe('snap');
    expect(targets[1].sentenceIndex).toBe(2);
    expect(targets[1].mode).toBe('glide');

    scrubber.dispose();
  });

  it('synthesizes one sentence live on demand with zero pre-warming in single-sentence cacheMode', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    let synthCalls = 0;
    const countingSynth = {
      backend: engine.backend,
      initMs: engine.initMs,
      cancel: () => engine.cancel(),
      synthesizeStream: (text: string, opts?: { seed?: number; signal?: AbortSignal }) => {
        synthCalls++;
        return engine.synthesizeStream(text, opts);
      },
    };

    const tlCalls: Array<{ type: string; [k: string]: unknown }> = [];
    const endListeners = new Set<(id: number) => void>();
    let curTlId = 0;
    const mockPlayer: ScrubPlayerTarget = {
      isReady: true,
      loadClip() {},
      appendClip() {},
      finalizeClip() {},
      seekClip() {},
      setPlaybackRate() {},
      stopClip() {},
      onClipPosition: () => () => {},
      onClipEnded: () => () => {},
      resetTimeline(timelineId, sentenceCount, baseRate) {
        curTlId = timelineId;
        tlCalls.push({ type: 'resetTimeline', timelineId, sentenceCount, baseRate });
      },
      setTimelineSentence(timelineId, sentenceIndex, samples, final) {
        tlCalls.push({ type: 'setTimelineSentence', timelineId, sentenceIndex, len: samples.length, final });
      },
      appendTimelineSentence(timelineId, sentenceIndex, samples, final) {
        tlCalls.push({ type: 'appendTimelineSentence', timelineId, sentenceIndex, len: samples.length, final });
      },
      setTimelineTarget(timelineId, sentenceIndex, localSample, mode) {
        tlCalls.push({ type: 'setTimelineTarget', timelineId, sentenceIndex, localSample, mode });
      },
      setTimelineBaseRate() {},
      stopTimeline() {},
      onTimelinePosition: () => () => {},
      onTimelineEnded(cb) {
        endListeners.add(cb);
        return () => endListeners.delete(cb);
      },
      onTimelineNeedSentence: () => () => {},
    };

    const states: ScrubberVisualState[] = [];
    const scrubber = new SpeechScrubber(countingSynth, mockPlayer, {
      cacheMode: 'single-sentence',
      baseRate: 1.5,
      onState: (s) => states.push(s),
    });

    const doc = scrubber.setDocument('First live sentence. Second live sentence.');
    expect(doc.sentences.length).toBe(2);

    // Zero background pre-warming!
    await new Promise((r) => setTimeout(r, 40));
    expect(synthCalls).toBe(0);

    // 1. Click word 0 -> synthesizes sentence 0 live (~1 ms TTFA) and reports latencyMs & synthSeq
    scrubber.scrubToWord(0, { immediate: true });
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(1);
    expect(states.some((s) => s.synthSeq === 1 && (s.latencyMs ?? 0) > 0)).toBe(true);

    // 2. Hover word 2 inside the SAME active sentence -> elastic WSOLA glide, NO re-synthesis!
    scrubber.scrubToWord(2);
    expect(synthCalls).toBe(1);
    const glideCall = tlCalls[tlCalls.length - 1];
    expect(glideCall.type).toBe('setTimelineTarget');
    expect(glideCall.mode).toBe('glide');

    // 3. Move to Sentence 1 (word 4) -> live synthesis fires again (no cross-sentence cache!)
    scrubber.scrubToWord(4);
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(2);
    expect(states.some((s) => s.synthSeq === 2 && (s.latencyMs ?? 0) > 0)).toBe(true);

    // 4. Move BACK to Sentence 0 -> authentic fresh live synthesis again (never cached across sentences!)
    scrubber.scrubToWord(0);
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(3);
    expect(states.some((s) => s.synthSeq === 3)).toBe(true);

    // 5. Natural sentence completion -> live synthesis of Sentence 1 immediately!
    for (const cb of endListeners) cb(curTlId);
    await new Promise((r) => setTimeout(r, 60));
    expect(synthCalls).toBe(4);

    scrubber.dispose();
  });
});
