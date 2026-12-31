// SPDX-License-Identifier: Apache-2.0
// Unit tests for demo live Manual Entry controller built atop SpeechSynthesizer + Timeline

import { describe, expect, it } from "vitest";
import {
  TTS_SAMPLE_RATE,
  Synthesizer,
  SynthesisSession,
  type AudioChunk,
  type SynthesisSessionOptions,
  type SpeechSynthesizer,
  type SpeechWord,
  type StreamOptions,
  type SynthesizeResult,
  type TextInput,
} from "warp-tts/engine";
import type { SpeakerState, SeekOptions, SegmentAppendOptions, SegmentWriteOptions, Timeline, TimelineOptions, TimelinePosition } from "warp-tts/audio";
import { LiveTypeSpeaker, buildCleanWordTail, computeTextEdit, type LiveTypeHost } from "../demo/src/live-typer.ts";
import { SPOKEN_PUNCTUATION, segmentLiveTypeDocument } from "../demo/src/punctuation.ts";
import type { ScrubberVisualState } from "../demo/src/scrubber.ts";

class MockSynthesizer implements SpeechSynthesizer {
  readonly backend = "wat-relaxed" as const;
  readonly initMs = 1;
  readonly sampleRate = TTS_SAMPLE_RATE;
  readonly calls: string[] = [];

  synthesize(_text: string): SynthesizeResult {
    const pcm = new Float32Array(2400);
    return {
      pcm,
      pcm16: new Int16Array(2400),
      sampleRate: TTS_SAMPLE_RATE,
      timings: [],
      computeMs: 1,
      audioSec: 0.1,
      rtf: 0.01,
      xRealtime: 100,
    };
  }

  async *stream(input: TextInput, _options?: StreamOptions): AsyncGenerator<AudioChunk, void, void> {
    const text = typeof input === "string" ? input : "";
    this.calls.push(text);
    const words = [...text.matchAll(/[A-Za-z0-9'’]+/g)];
    const perWord = 4800;
    const total = Math.max(perWord, words.length * perWord) + 3600;
    const pcm = new Float32Array(total);
    for (let w = 0; w < words.length; w++) {
      const start = w * perWord + 400;
      const end = (w + 1) * perWord - 600;
      for (let s = start; s < end; s++) {
        pcm[s] = 0.25 * Math.sin((s / TTS_SAMPLE_RATE) * 2 * Math.PI * 220);
      }
    }
    // Simulated late vocoder artifact near buffer end
    for (let s = total - 720; s < total - 120; s++) {
      pcm[s] = 0.22 * Math.sin((s / TTS_SAMPLE_RATE) * 2 * Math.PI * 660);
    }

    const timings: SpeechWord[] = words.map((m, idx) => {
      const charStart = m.index ?? 0;
      const charEnd = charStart + m[0].length;
      const startSample = idx * perWord + 240;
      const endSample = (idx + 1) * perWord - 480;
      return {
        text: m[0],
        byteStart: charStart,
        byteEnd: charEnd,
        charStart,
        charEnd,
        startSample,
        endSample,
        startMs: (startSample / TTS_SAMPLE_RATE) * 1000,
        endMs: (endSample / TTS_SAMPLE_RATE) * 1000,
      };
    });

    yield {
      pcm,
      pcm16: new Int16Array(total),
      sampleRate: TTS_SAMPLE_RATE,
      chunkIndex: 0,
      utteranceId: this.calls.length,
      text,
      isFinal: true,
      computeMs: 1.5,
      ttfaMs: 1.5,
      timings,
      expectedTotalSamples: total,
    };
  }

  createSession(options?: SynthesisSessionOptions): SynthesisSession {
    return new SynthesisSession(this, options);
  }

  cancel(): void {}
  dispose(): void {}
}

class MockAudioHost implements LiveTypeHost {
  readonly segments: Array<{ index: number; samples: Float32Array }> = [];
  readonly targets: Array<{ index: number; sample: number; mode: "seek" | "glide" }> = [];
  readonly rates: number[] = [];
  timelinesCreated = 0;

  private activeTl: MockTimeline | null = null;
  private readonly stateListeners = new Set<(state: SpeakerState) => void>();

  createTimeline(options: TimelineOptions = {}): Timeline {
    this.timelinesCreated++;
    if (this.activeTl) this.activeTl._active = false;
    const tl = new MockTimeline(this, options.rate ?? 1.0);
    this.activeTl = tl;
    return tl as unknown as Timeline;
  }

  onStateChange(listener: (state: SpeakerState) => void): () => void {
    this.stateListeners.add(listener);
    return () => this.stateListeners.delete(listener);
  }

  emitPosition(pos: TimelinePosition): void {
    this.activeTl?.emitPosition(pos);
  }
}

class MockTimeline {
  _active = true;
  private readonly host: MockAudioHost;
  private readonly posListeners = new Set<(pos: TimelinePosition) => void>();
  private readonly endListeners = new Set<() => void>();

  constructor(host: MockAudioHost, _rate: number) {
    this.host = host;
  }

  get active(): boolean {
    return this._active;
  }

  setSegment(index: number, pcm: Float32Array, _opts?: SegmentWriteOptions): void {
    if (!this._active) return;
    this.host.segments.push({ index, samples: pcm.slice() });
  }

  appendSegment(_index: number, _pcm: Float32Array, _opts?: SegmentAppendOptions): void {}

  seek(segmentIndex: number, sample: number, _opts?: SeekOptions): void {
    if (!this._active) return;
    this.host.targets.push({ index: segmentIndex, sample, mode: "seek" });
  }

  glideTo(segmentIndex: number, sample: number, _opts?: SeekOptions): void {
    if (!this._active) return;
    this.host.targets.push({ index: segmentIndex, sample, mode: "glide" });
  }

  setRate(rate: number): void {
    if (this._active) this.host.rates.push(rate);
  }

  stop(): void {}

  onPosition(cb: (pos: TimelinePosition) => void): () => void {
    this.posListeners.add(cb);
    return () => this.posListeners.delete(cb);
  }

  onEnded(cb: () => void): () => void {
    this.endListeners.add(cb);
    return () => this.endListeners.delete(cb);
  }

  onNeedSegment(): () => void {
    return () => {};
  }

  dispose(): void {
    this._active = false;
    this.posListeners.clear();
    this.endListeners.clear();
  }

  emitPosition(pos: TimelinePosition): void {
    if (!this._active) return;
    for (const cb of this.posListeners) cb(pos);
  }
}

async function flushAsync(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 25));
}

async function typeCharByChar(typer: LiveTypeSpeaker, text: string, startText = ""): Promise<void> {
  let cur = startText;
  for (const ch of text) {
    cur += ch;
    typer.updateText(cur, cur.length);
  }
  await flushAsync();
}

describe("segmentLiveTypeDocument & punctuation table", () => {
  it("splits dot/underscore/symbol-joined strings while preserving contractions", () => {
    const dotted = segmentLiveTypeDocument("world.trade.center");
    expect(dotted.words.map((w) => w.segment)).toEqual(["world", ".", "trade", ".", "center"]);
    expect(dotted.words.map((w) => w.isSymbol)).toEqual([false, true, false, true, false]);
    expect(dotted.words[1].spokenText).toBe("period");

    const question = segmentLiveTypeDocument("how about this?");
    expect(question.words.map((w) => w.segment)).toEqual(["how", "about", "this", "?"]);
    expect(question.words[3].spokenText).toBe("question mark");

    const contraction = segmentLiveTypeDocument("don't stop!");
    expect(contraction.words.map((w) => w.segment)).toEqual(["don't", "stop", "!"]);
    expect(contraction.words[0].isSymbol).toBe(false);
    expect(contraction.words[2].spokenText).toBe("exclamation mark");

    const snake = segmentLiveTypeDocument("snake_case@host.com");
    expect(snake.words.map((w) => w.segment)).toEqual(["snake", "_", "case", "@", "host", ".", "com"]);
  });

  it("covers all common English punctuation marks and basic symbols", () => {
    const required = [
      ".",
      "?",
      "!",
      ",",
      ";",
      ":",
      '"',
      "'",
      "(",
      ")",
      "[",
      "]",
      "{",
      "}",
      "-",
      "_",
      "/",
      "\\",
      "|",
      "@",
      "#",
      "$",
      "%",
      "&",
      "*",
      "+",
      "=",
      "<",
      ">",
      "~",
      "^",
      "`",
    ];
    for (const sym of required) {
      expect(SPOKEN_PUNCTUATION[sym], `missing mapping for ${sym}`).toBeTruthy();
    }
  });
});

describe("computeTextEdit & buildCleanWordTail", () => {
  it("computes exact caret-disambiguated insertions across multi-line edits", () => {
    const diff = computeTextEdit("First line\nSecond line", "First hline\nSecond line", 7);
    expect(diff.prefixLen).toBe(6);
    expect(diff.inserted).toBe("h");
    expect(diff.deleted).toBe("");
  });

  it("trims forward from wordEndSample and ends in pure zero drain padding with zero late artifact", () => {
    const pcm = new Float32Array(12000);
    for (let i = 400; i < 4200; i++) pcm[i] = 0.25 * Math.sin(i * 0.06);
    for (let i = 9000; i < 11500; i++) pcm[i] = 0.3;

    const clean = buildCleanWordTail(pcm, 300, 4200, ",", true);
    expect(clean.length).toBeLessThan(6500);
    let tailPeak = 0;
    for (let i = clean.length - 768; i < clean.length; i++) {
      tailPeak = Math.max(tailPeak, Math.abs(clean[i]));
    }
    expect(tailPeak).toBe(0);
  });
});

describe("LiveTypeSpeaker", () => {
  it('triggers speech immediately on "?" and "." without Space and does not duplicate on trailing Space/Enter', async () => {
    const synth = new MockSynthesizer();
    const host = new MockAudioHost();
    const states: ScrubberVisualState[] = [];

    const typer = new LiveTypeSpeaker(synth, host, {
      baseRate: 1.5,
      onState: (st) => states.push(st),
    });

    typer.start("");
    await typeCharByChar(typer, "how about this?");
    expect(synth.calls).toEqual(["how,", "how about,", "how about this?", "question mark,"]);

    typer.updateText("how about this?\n", 16);
    await flushAsync();
    expect(synth.calls).toEqual(["how,", "how about,", "how about this?", "question mark,"]);

    await typeCharByChar(typer, "world.trade.center", "how about this?\n");
    expect(synth.calls).toEqual(["how,", "how about,", "how about this?", "question mark,", "world,", "period,", "trade,", "period,"]);

    typer.updateText("how about this?\nworld.trade.center ", 35);
    await flushAsync();
    expect(synth.calls[synth.calls.length - 1]).toBe("center,");

    host.emitPosition({
      segmentIndex: 3,
      sample: 600,
      rate: 1.5,
      warping: false,
      chasing: false,
      playing: true,
    });
    expect(states[states.length - 1]?.playheadWordIndex).toBe(3);

    typer.dispose();
  });

  it("keeps contractions intact while speaking standalone quotes, brackets, and math/code symbols", async () => {
    const synth = new MockSynthesizer();
    const host = new MockAudioHost();
    const typer = new LiveTypeSpeaker(synth, host);

    typer.start("");
    await typeCharByChar(typer, "don't");
    expect(synth.calls).toEqual([]);
    typer.updateText("don't ", 6);
    await flushAsync();
    expect(synth.calls).toEqual(["don't,"]);

    await typeCharByChar(typer, "(a+b)=50%!", "don't ");
    expect(synth.calls).toEqual(["don't,", "open parenthesis,", "a,", "plus,", "b,", "close parenthesis,", "equals,", "50,", "percent,", "exclamation mark,"]);

    typer.dispose();
  });

  it("handles opening and closing single quotes cleanly", async () => {
    const synth = new MockSynthesizer();
    const host = new MockAudioHost();
    const typer = new LiveTypeSpeaker(synth, host);

    typer.start("");
    await typeCharByChar(typer, "'hi'");
    expect(synth.calls).toEqual(["quote,"]);

    typer.updateText("'hi' ", 5);
    await flushAsync();
    expect(synth.calls).toEqual(["quote,", "hi,", "quote,"]);

    typer.dispose();
  });

  it("NEVER pronounces individual letters when inserting newlines or jumping back into earlier lines", async () => {
    const synth = new MockSynthesizer();
    const host = new MockAudioHost();
    const typer = new LiveTypeSpeaker(synth, host);

    typer.start("First line\nSecond line");
    typer.notifyCursorMoved();
    typer.updateText("First \nline\nSecond line", 7);
    await flushAsync();
    expect(synth.calls).toEqual([]);

    typer.updateText("First \nh\nline\nSecond line", 8);
    typer.updateText("First \nhe\nline\nSecond line", 9);
    typer.updateText("First \nhel\nline\nSecond line", 10);
    typer.updateText("First \nhell\nline\nSecond line", 11);
    typer.updateText("First \nhello\nline\nSecond line", 12);
    await flushAsync();
    expect(synth.calls).toEqual([]);

    typer.updateText("First \nhello?\nline\nSecond line", 13);
    await flushAsync();
    expect(synth.calls).toEqual(["hello?", "question mark,"]);
    expect(host.segments).toHaveLength(2);

    typer.dispose();
  });

  it("produces artifact-free silence tails on real WASM Synthesizer for words and spoken punctuation", async () => {
    const engine = await Synthesizer.create({ backend: "wat-relaxed" });
    const host = new MockAudioHost();
    const typer = new LiveTypeSpeaker(engine, host, { baseRate: 1.5 });

    typer.start("");
    await typeCharByChar(typer, "how about this?");
    await new Promise((r) => setTimeout(r, 150));

    expect(host.segments).toHaveLength(4);
    for (const seg of host.segments) {
      expect(seg.samples.length).toBeGreaterThan(2400);
      let tailPeak = 0;
      for (let i = seg.samples.length - 768; i < seg.samples.length; i++) {
        tailPeak = Math.max(tailPeak, Math.abs(seg.samples[i]));
      }
      expect(tailPeak).toBe(0);
    }

    typer.dispose();
  });
});
