// SPDX-License-Identifier: Apache-2.0
// Unit tests for demo live type-to-speak controller:
// caret-local commits, live punctuation & symbol speech without Space, contractions,
// dot/underscore-separated tokens, clean zero-padded tails, and multi-line cursor jumps.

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
import { SPOKEN_PUNCTUATION, segmentLiveTypeDocument } from '../demo/src/punctuation.ts';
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
    // Simulated late vocoder artifact near buffer end to prove forward tail trimming ignores it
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
  await new Promise((resolve) => setTimeout(resolve, 25));
}

async function typeCharByChar(typer: LiveTypeSpeaker, text: string, startText = ''): Promise<void> {
  let cur = startText;
  for (const ch of text) {
    cur += ch;
    typer.updateText(cur, cur.length);
  }
  await flushAsync();
}

describe('segmentLiveTypeDocument & punctuation table', () => {
  it('splits dot/underscore/symbol-joined strings while preserving contractions', () => {
    const dotted = segmentLiveTypeDocument('world.trade.center');
    expect(dotted.words.map((w) => w.segment)).toEqual(['world', '.', 'trade', '.', 'center']);
    expect(dotted.words.map((w) => w.isSymbol)).toEqual([false, true, false, true, false]);
    expect(dotted.words[1].spokenText).toBe('period');

    const question = segmentLiveTypeDocument('how about this?');
    expect(question.words.map((w) => w.segment)).toEqual(['how', 'about', 'this', '?']);
    expect(question.words[3].spokenText).toBe('question mark');

    const contraction = segmentLiveTypeDocument("don't stop!");
    expect(contraction.words.map((w) => w.segment)).toEqual(["don't", 'stop', '!']);
    expect(contraction.words[0].isSymbol).toBe(false);
    expect(contraction.words[2].spokenText).toBe('exclamation mark');

    const snake = segmentLiveTypeDocument('snake_case@host.com');
    expect(snake.words.map((w) => w.segment)).toEqual([
      'snake',
      '_',
      'case',
      '@',
      'host',
      '.',
      'com',
    ]);
  });

  it('covers all common English punctuation marks and basic symbols', () => {
    const required = [
      '.', '?', '!', ',', ';', ':', '"', "'", '(', ')', '[', ']', '{', '}',
      '-', '_', '/', '\\', '|', '@', '#', '$', '%', '&', '*', '+', '=', '<', '>', '~', '^', '`',
    ];
    for (const sym of required) {
      expect(SPOKEN_PUNCTUATION[sym], `missing mapping for ${sym}`).toBeTruthy();
    }
  });
});

describe('computeTextEdit & buildCleanWordTail', () => {
  it('computes exact caret-disambiguated insertions across multi-line edits', () => {
    const diff = computeTextEdit('First line\nSecond line', 'First hline\nSecond line', 7);
    expect(diff.prefixLen).toBe(6);
    expect(diff.inserted).toBe('h');
    expect(diff.deleted).toBe('');
  });

  it('trims forward from wordEndSample and ends in pure zero drain padding with zero late artifact', () => {
    const pcm = new Float32Array(12000);
    for (let i = 400; i < 4200; i++) pcm[i] = 0.25 * Math.sin(i * 0.06);
    for (let i = 9000; i < 11500; i++) pcm[i] = 0.3;

    const clean = buildCleanWordTail(pcm, 300, 4200, ',', true);
    expect(clean.length).toBeLessThan(6500);
    let tailPeak = 0;
    for (let i = clean.length - 768; i < clean.length; i++) {
      tailPeak = Math.max(tailPeak, Math.abs(clean[i]));
    }
    expect(tailPeak).toBe(0);
  });
});

describe('LiveTypeSpeaker', () => {
  it('triggers speech immediately on "?" and "." without Space and does not duplicate on trailing Space/Enter', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const states: ScrubberVisualState[] = [];

    const typer = new LiveTypeSpeaker(synth, player, {
      baseRate: 1.5,
      onState: (st) => states.push(st),
    });

    typer.start('');

    // Type "how about this?" without pressing Space after '?'
    await typeCharByChar(typer, 'how about this?');
    expect(synth.calls).toEqual([
      'how,',
      'how about,',
      'how about this?',
      'question mark,',
    ]);

    // Pressing Enter or Space immediately after '?' must stay silent (no duplicate!)
    typer.updateText('how about this?\n', 16);
    await flushAsync();
    expect(synth.calls).toEqual([
      'how,',
      'how about,',
      'how about this?',
      'question mark,',
    ]);

    // Now type "world.trade.center" without any spaces -> each '.' triggers word + "period" immediately!
    await typeCharByChar(typer, 'world.trade.center', 'how about this?\n');
    expect(synth.calls).toEqual([
      'how,',
      'how about,',
      'how about this?',
      'question mark,',
      'world,',
      'period,',
      'trade,',
      'period,',
    ]);
    // "center" is still uncommitted until Space or punctuation
    typer.updateText('how about this?\nworld.trade.center ', 35);
    await flushAsync();
    expect(synth.calls).toEqual([
      'how,',
      'how about,',
      'how about this?',
      'question mark,',
      'world,',
      'period,',
      'trade,',
      'period,',
      'center,',
    ]);

    // Verify playhead moves cleanly onto symbol tokens (e.g. '?' at token index 3)
    const activeTlId = player.resets[0].timelineId;
    player.emitPosition({
      timelineId: activeTlId,
      sentenceIndex: 3, // '?' slot
      localSample: 600,
      rate: 1.5,
      warping: false,
      chasing: false,
      playing: true,
    });
    expect(states[states.length - 1]?.playheadWordIndex).toBe(3);

    typer.dispose();
  });

  it('keeps contractions intact while speaking standalone quotes, brackets, and math/code symbols', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const typer = new LiveTypeSpeaker(synth, player);

    typer.start('');

    // Contraction: mid-word apostrophe must NOT trigger early
    await typeCharByChar(typer, "don't");
    expect(synth.calls).toEqual([]);
    typer.updateText("don't ", 6);
    await flushAsync();
    expect(synth.calls).toEqual(["don't,"]);

    // Standalone symbols & brackets trigger immediately without Space
    await typeCharByChar(typer, '(a+b)=50%!', "don't ");
    expect(synth.calls).toEqual([
      "don't,",
      'open parenthesis,',
      'a,',
      'plus,',
      'b,',
      'close parenthesis,',
      'equals,',
      '50,',
      'percent,',
      'exclamation mark,',
    ]);

    typer.dispose();
  });

  it('handles opening and closing single quotes cleanly', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const typer = new LiveTypeSpeaker(synth, player);

    typer.start('');
    await typeCharByChar(typer, "'hi'");
    // Opening quote spoke immediately; closing quote held until boundary in case it's a contraction
    expect(synth.calls).toEqual(['quote,']);

    typer.updateText("'hi' ", 5);
    await flushAsync();
    expect(synth.calls).toEqual(['quote,', 'hi,', 'quote,']);

    typer.dispose();
  });

  it('NEVER pronounces individual letters when inserting newlines or jumping back into earlier lines', async () => {
    const synth = new MockSynthesizer();
    const player = new MockTimelinePlayer();
    const states: ScrubberVisualState[] = [];
    const typer = new LiveTypeSpeaker(synth, player, { onState: (s) => states.push(s) });

    typer.start('First line\nSecond line');

    // Jump to line 1 after "First " and press Enter without typing -> silent
    typer.notifyCursorMoved();
    typer.updateText('First \nline\nSecond line', 7);
    await flushAsync();
    expect(synth.calls).toEqual([]);

    // Type "hello" letter-by-letter on the new middle line while lines exist below -> ZERO letters spoken!
    typer.updateText('First \nh\nline\nSecond line', 8);
    typer.updateText('First \nhe\nline\nSecond line', 9);
    typer.updateText('First \nhel\nline\nSecond line', 10);
    typer.updateText('First \nhell\nline\nSecond line', 11);
    typer.updateText('First \nhello\nline\nSecond line', 12);
    await flushAsync();
    expect(synth.calls).toEqual([]);

    // Press '?' mid-document without Space -> speaks ONLY "hello?" + "question mark" and highlights cleanly!
    typer.updateText('First \nhello?\nline\nSecond line', 13);
    await flushAsync();
    expect(synth.calls).toEqual(['hello?', 'question mark,']);
    expect(player.sentences).toHaveLength(2);

    typer.dispose();
  });

  it('produces artifact-free silence tails on real WASM SpeechEngine for words and spoken punctuation', async () => {
    const engine = await SpeechEngine.create({ backend: 'wat-relaxed' });
    const player = new MockTimelinePlayer();
    const typer = new LiveTypeSpeaker(engine, player, { baseRate: 1.5 });

    typer.start('');
    await typeCharByChar(typer, 'how about this?');
    await new Promise((r) => setTimeout(r, 150));

    expect(player.sentences).toHaveLength(4); // how, about, this, question mark
    for (const s of player.sentences) {
      expect(s.samples.length).toBeGreaterThan(2400);
      let tailPeak = 0;
      for (let i = s.samples.length - 768; i < s.samples.length; i++) {
        tailPeak = Math.max(tailPeak, Math.abs(s.samples[i]));
      }
      expect(tailPeak).toBe(0);
    }

    typer.dispose();
  });
});
