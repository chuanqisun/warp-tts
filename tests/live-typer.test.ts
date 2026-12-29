// SPDX-License-Identifier: Apache-2.0
// Unit tests for demo live type-to-speak controller (caret-local commits, clean tails, multi-line jumps)

import { describe, expect, it } from 'vitest';
import {
  SpeechEngine,
  type AudioChunk,
  type ClipPosition,
  type LoadClipOptions,
  type StreamingSynthesizer,
  type SynthesizeOptions,
  type SynthesizeResult,
  type TimelinePosition,
  type WordTiming,
} from '../src/index.ts';
import {
  LiveTypeSpeaker,
  buildCleanWordTail,
  computeTextEdit,
} from '../demo/src/live-typer.ts';
import type { ScrubPlayerTarget, ScrubberVisualState } from '../demo/src/scrubber.ts';

class MockSynthesizer implements StreamingSynthesizer {
  readonly calls: string[] = [];

  async synthesize(text: string): Promise<SynthesizeResult> {
    const pcm = new Float32Array(2400);
    return { pcm, sampleRate: 24000, durationSec: 0.1, computeMs: 1, xRealtime: 100, text };
  }

  async *synthesizeStream(
    text: string,
    _options?: SynthesizeOptions,
  ): AsyncGenerator<AudioChunk, void, void> {
    this.calls.push(text);
    const words = [...text.matchAll(/[A-Za-z0-9'’]+/g)];
    const perWord = 4800; // 200 ms per word
    const total = Math.max(perWord, words.length * perWord) + 3600;
    const pcm = new Float32Array(total);
    for (let w = 0; w < words.length; w++) {
      const start = w * perWord + 400;
      const end = (w + 1) * perWord - 600;
      for (let s = start; s < end; s++) {
        pcm[s] = 0.25 * Math.sin((s / 24000) * 2 * Math.PI * 220);
      }
    }
    // Inject a simulated late vocoder artifact near the very end to prove forward tail trimming ignores it
    for (let s = total - 720; s < total - 120; s++) {
      pcm[s] = 0.22 * Math.sin((s / 24000) * 2 * Math.PI * 660);
    }

    const timings: WordTiming[] = words.map((m, idx) => ({
      charStart: m.index ?? 0,
      charEnd: (m.index ?? 0) + m[0].length,
      startSample: idx * perWord + 240,
      endSample: (idx + 1) * perWord - 480,
    }));

    yield {
      pcm,
      sampleRate: 24000,
      chunkIndex: 0,
      isFinal: true,
      computeMs: 1.5,
      ttfaMs: 1.5,
      timings,
      expectedTotalSamples: total,
    };
  }

  cancel(): void {}
}

class MockTimelinePlayer implements ScrubPlayerTarget {
  readonly isReady = true;
  readonly resets: Array<{ timelineId: number; sentenceCount: number; baseRate: number }> = [];
  readonly sentences: Array<{ timelineId: number; sentenceIndex: number; samples: Float32Array }> = [];
  readonly targets: Array<{
    timelineId: number;
    sentenceIndex: number;
    localSample: number;
    mode: 'glide' | 'snap';
  }> = [];
  readonly rates: number[] = [];
  stops = 0;

  private tlPosListeners: Array<(pos: TimelinePosition) => void> = [];
  private tlEndListeners: Array<(id: number) => void> = [];
  private stateListeners: Array<(state: { playing: boolean; bufferedMs: number }) => void> = [];

  loadClip(_options: LoadClipOptions): void {}
  appendClip(): void {}
  finalizeClip(): void {}
  seekClip(): void {}
  setPlaybackRate(): void {}
  stopClip(): void {}
  onClipPosition(_l: (pos: ClipPosition) => void): () => void {
    return () => {};
  }
  onClipEnded(_l: (clipId: number) => void): () => void {
    return () => {};
  }

  resetTimeline(timelineId: number, sentenceCount: number, baseRate = 1.0): void {
    this.resets.push({ timelineId, sentenceCount, baseRate });
  }

  setTimelineSentence(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
  ): void {
    this.sentences.push({ timelineId, sentenceIndex, samples: samples.slice() });
  }

  setTimelineTarget(
    timelineId: number,
    sentenceIndex: number,
    localSample: number,
    mode: 'glide' | 'snap' = 'glide',
  ): void {
    this.targets.push({ timelineId, sentenceIndex, localSample, mode });
  }

  setTimelineBaseRate(rate: number): void {
    this.rates.push(rate);
  }

  stopTimeline(): void {
    this.stops++;
  }

  onTimelinePosition(listener: (pos: TimelinePosition) => void): () => void {
    this.tlPosListeners.push(listener);
    return () => {};
  }

  onTimelineEnded(listener: (id: number) => void): () => void {
    this.tlEndListeners.push(listener);
    return () => {};
  }

  onStateChange(listener: (state: { playing: boolean; bufferedMs: number }) => void): () => void {
    this.stateListeners.push(listener);
    return () => {};
  }

  emitPosition(pos: TimelinePosition): void {
    for (const l of this.tlPosListeners) l(pos);
  }

  emitAudioState(playing: boolean): void {
    for (const l of this.stateListeners) l({ playing, bufferedMs: playing ? 100 : 0 });
  }
}

async function flushAsync(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 20));
}

describe('computeTextEdit & buildCleanWordTail', () => {
  it('computes exact caret-disambiguated insertions across multi-line edits', () => {
    const diff = computeTextEdit('First line\nSecond line', 'First hline\nSecond line', 7);
    expect(diff.prefixLen).toBe(6);
    expect(diff.inserted).toBe('h');
    expect(diff.deleted).toBe('');
  });

  it('trims forward from wordEndSample and ends in pure zero drain padding with zero late artifact', () => {
    const pcm = new Float32Array(12000);
    // Word audio from 400..4200
    for (let i = 400; i < 4200; i++) pcm[i] = 0.25 * Math.sin(i * 0.06);
    // Late noise artifact at 9000..11500
    for (let i = 9000; i < 11500; i++) pcm[i] = 0.3;

    const clean = buildCleanWordTail(pcm, 300, 4200, '', true);
    expect(clean.length).toBeLessThan(6500);
    // Last 768 samples (32 ms) must be exact 0.000 drain silence
    let tailPeak = 0;
    for (let i = clean.length - 768; i < clean.length; i++) {
      tailPeak = Math.max(tailPeak, Math.abs(clean[i]));
    }
    expect(tailPeak).toBe(0);
  });
});

describe('LiveTypeSpeaker', () => {
  it('speaks comma-terminated context after Space, catches up with WSOLA glide, and syncs highlights', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const states: ScrubberVisualState[] = [];

    const typer = new LiveTypeSpeaker(synth, player, {
      baseRate: 1.5,
      onState: (st) => states.push(st),
    });

    typer.start('');

    // Typing characters without Space must NOT trigger synthesis
    typer.updateText('W', 1);
    typer.updateText('Wa', 2);
    typer.updateText('War', 3);
    typer.updateText('Warp', 4);
    await flushAsync();
    expect(synth.calls).toEqual([]);

    // Pressing Space speaks with terminal comma for clean vocoder termination
    typer.updateText('Warp ', 5);
    await flushAsync();
    expect(synth.calls).toEqual(['Warp,']);
    expect(player.sentences).toHaveLength(1);
    expect(player.targets[0]?.mode).toBe('snap');
    expect(player.targets[0]?.sentenceIndex).toBe(0);
    expect(states[states.length - 1]?.playheadWordIndex).toBe(0);

    // Ensure the queued PCM ends in pure zero drain padding (zero late artifact)
    const sent0 = player.sentences[0].samples;
    let tailMax = 0;
    for (let i = sent0.length - 768; i < sent0.length; i++) {
      tailMax = Math.max(tailMax, Math.abs(sent0[i]));
    }
    expect(tailMax).toBe(0);

    // Typing word 1 + Space synthesizes with local context and engages WSOLA glide
    typer.updateText('Warp s', 6);
    typer.updateText('Warp speaks', 11);
    await flushAsync();
    expect(synth.calls).toEqual(['Warp,']);

    typer.updateText('Warp speaks ', 12);
    await flushAsync();
    expect(synth.calls).toEqual(['Warp,', 'Warp speaks,']);
    expect(player.sentences).toHaveLength(2);
    expect(player.targets[1]?.mode).toBe('glide');
    expect(player.targets[1]?.sentenceIndex).toBe(1);

    const activeTlId = player.resets[0].timelineId;
    player.emitPosition({
      timelineId: activeTlId,
      sentenceIndex: 1,
      localSample: 600,
      rate: 1.5,
      warping: false,
      chasing: false,
      playing: true,
    });
    expect(states[states.length - 1]?.playheadWordIndex).toBe(1);
    expect(states[states.length - 1]?.playing).toBe(true);

    typer.setBaseRate(2.0);
    expect(player.rates).toContain(2.0);

    typer.dispose();
  });

  it('NEVER pronounces individual letters when inserting newlines or jumping back into earlier lines', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const states: ScrubberVisualState[] = [];
    const typer = new LiveTypeSpeaker(synth, player, { onState: (s) => states.push(s) });

    // Start with an existing two-line passage
    typer.start('First line\nSecond line');

    // User jumps to line 1 after "First " (caret=6) and presses Enter without typing -> silent
    typer.notifyCursorMoved();
    typer.updateText('First \nline\nSecond line', 7);
    await flushAsync();
    expect(synth.calls).toEqual([]);

    // User types "hello" letter-by-letter on the new middle line while "line\nSecond line" sits below!
    typer.updateText('First \nh\nline\nSecond line', 8);
    typer.updateText('First \nhe\nline\nSecond line', 9);
    typer.updateText('First \nhel\nline\nSecond line', 10);
    typer.updateText('First \nhell\nline\nSecond line', 11);
    typer.updateText('First \nhello\nline\nSecond line', 12);
    await flushAsync();
    expect(synth.calls).toEqual([]); // ZERO individual letters spoken!

    // User presses Space after "hello" -> speaks ONLY "hello" (clean new-line sentence) and highlights word index 1!
    typer.updateText('First \nhello \nline\nSecond line', 13);
    await flushAsync();
    expect(synth.calls).toEqual(['hello,']);
    expect(player.sentences).toHaveLength(1);
    expect(states[states.length - 1]?.playheadWordIndex).toBe(1);

    // Pressing Space again or Enter on an empty line stays completely silent
    typer.updateText('First \nhello  \nline\nSecond line', 14);
    typer.updateText('First \nhello  \n\nline\nSecond line', 15);
    await flushAsync();
    expect(synth.calls).toEqual(['hello,']);

    typer.dispose();
  });

  it('produces artifact-free silence tails on real WASM SpeechEngine output', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    const player = new MockTimelinePlayer();
    const typer = new LiveTypeSpeaker(engine, player, { baseRate: 1.5 });

    typer.start('');
    typer.updateText('Hello', 5);
    typer.updateText('Hello ', 6);
    await new Promise((r) => setTimeout(r, 80));

    typer.updateText('Hello world', 11);
    typer.updateText('Hello world ', 12);
    await new Promise((r) => setTimeout(r, 80));

    expect(player.sentences).toHaveLength(2);
    for (const s of player.sentences) {
      expect(s.samples.length).toBeGreaterThan(2400);
      // Verify the final 32 ms drain cushion is pure silence (zero click/artifact)
      let tailPeak = 0;
      for (let i = s.samples.length - 768; i < s.samples.length; i++) {
        tailPeak = Math.max(tailPeak, Math.abs(s.samples[i]));
      }
      expect(tailPeak).toBe(0);
    }

    typer.dispose();
  });
});
