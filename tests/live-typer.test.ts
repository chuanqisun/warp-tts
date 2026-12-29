// SPDX-License-Identifier: Apache-2.0
// Unit tests for demo live type-to-speak controller (commit detection, queue catch-up, highlight sync)

import { describe, expect, it } from 'vitest';
import type {
  AudioChunk,
  ClipPosition,
  LoadClipOptions,
  StreamingSynthesizer,
  SynthesizeOptions,
  SynthesizeResult,
  TimelinePosition,
  WordTiming,
} from '../src/index.ts';
import { LiveTypeSpeaker, detectCommittedWords } from '../demo/src/live-typer.ts';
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
    const total = Math.max(perWord, words.length * perWord);
    const pcm = new Float32Array(total);
    // Populate voiced sine burst inside each word span so RMS onset detection finds voiced audio
    for (let w = 0; w < words.length; w++) {
      const start = w * perWord + 400;
      const end = (w + 1) * perWord - 600;
      for (let s = start; s < end; s++) {
        pcm[s] = 0.25 * Math.sin((s / 24000) * 2 * Math.PI * 220);
      }
    }
    const timings: WordTiming[] = words.map((m, idx) => ({
      charStart: m.index ?? 0,
      charEnd: (m.index ?? 0) + m[0].length,
      startSample: idx * perWord + 240,
      endSample: (idx + 1) * perWord - 240,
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
  readonly sentences: Array<{ timelineId: number; sentenceIndex: number; length: number }> = [];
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
    this.sentences.push({ timelineId, sentenceIndex, length: samples.length });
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
  await new Promise((resolve) => setTimeout(resolve, 15));
}

describe('detectCommittedWords', () => {
  it('commits words strictly after trailing whitespace and preserves punctuation/contractions', () => {
    expect(detectCommittedWords('').committedCount).toBe(0);
    expect(detectCommittedWords('Hello').committedCount).toBe(0);
    expect(detectCommittedWords('Hello ').committedCount).toBe(1);
    expect(detectCommittedWords('Hello wor').committedCount).toBe(1);
    expect(detectCommittedWords('Hello world ').committedCount).toBe(2);
    expect(detectCommittedWords("Don't stop! ").committedCount).toBe(2);
    expect(detectCommittedWords('Line one\n').committedCount).toBe(2);
  });
});

describe('LiveTypeSpeaker', () => {
  it('speaks immediately after Space, catches up with WSOLA glide on fast typing, and syncs highlights', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const states: ScrubberVisualState[] = [];

    const typer = new LiveTypeSpeaker(synth, player, {
      baseRate: 1.5,
      onState: (st) => states.push(st),
    });

    typer.start('');

    // Typing characters without Space must NOT trigger synthesis
    typer.updateText('Warp');
    await flushAsync();
    expect(synth.calls).toEqual([]);

    // Pressing Space immediately synthesizes word 0 and snaps onto slot 0
    typer.updateText('Warp ');
    await flushAsync();
    expect(synth.calls).toEqual(['Warp']);
    expect(player.sentences).toHaveLength(1);
    expect(player.targets[0]?.mode).toBe('snap');
    expect(player.targets[0]?.sentenceIndex).toBe(0);
    expect(states[states.length - 1]?.playheadWordIndex).toBe(0);

    // While word 0 is still playing, typing word 1 + Space synthesizes with context ("Warp speaks")
    // and engages WSOLA elastic glide onto slot 1
    typer.updateText('Warp speaks ');
    await flushAsync();
    expect(synth.calls).toEqual(['Warp', 'Warp speaks']);
    expect(player.sentences).toHaveLength(2);
    expect(player.targets[1]?.mode).toBe('glide');
    expect(player.targets[1]?.sentenceIndex).toBe(1);

    // Worklet reports playhead advancing to slot 1 -> highlighter moves cleanly to wordIndex 1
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

    // Speed changes propagate live to active timeline
    typer.setBaseRate(2.0);
    expect(player.rates).toContain(2.0);

    typer.dispose();
  });

  it('ignores backspacing inside an uncommitted word without stopping speech', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const typer = new LiveTypeSpeaker(synth, player);

    typer.start('');
    typer.updateText('Hello ');
    await flushAsync();
    const stopsBefore = player.stops;

    typer.updateText('Hello worl');
    typer.updateText('Hello wor');
    await flushAsync();
    expect(player.stops).toBe(stopsBefore);
    expect(synth.calls).toEqual(['Hello']);

    typer.dispose();
  });

  it('resumes cleanly on existing text without re-speaking previously typed words', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const typer = new LiveTypeSpeaker(synth, player);

    typer.start('Already written ');
    await flushAsync();
    expect(synth.calls).toEqual([]);

    typer.updateText('Already written now ');
    await flushAsync();
    expect(synth.calls).toEqual(['Already written now']);
    expect(player.sentences).toHaveLength(1);
    expect(player.sentences[0]?.sentenceIndex).toBe(0);

    typer.dispose();
  });
});
