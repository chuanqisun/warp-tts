// SPDX-License-Identifier: Apache-2.0
// Demo App: Live Single-Sentence Speech Scrubber built cleanly atop SpeechSynthesizer + AudioPlayer

import { DEFAULT_SEED, type SpeechSynthesizer, type WordTiming } from 'warp-tts/engine';
import type { AudioPlayer, AudioTimeline, TimelinePosition } from 'warp-tts/player';
import {
  concatFloat32,
  mapTimingsToWords,
  nowMs,
  refineSeekOnsets,
  type MappedWordTiming,
} from './alignment.ts';
import { segmentDocument, type SegmentedDocument, type SentenceSegment } from './segmenter.ts';

export type ScrubberMode = 'idle' | 'reading' | 'catching-up' | 'warping' | 'seeking';

export interface ScrubberVisualState {
  playheadWordIndex: number;
  targetWordIndex: number;
  sentenceIndex: number;
  rate: number;
  mode: ScrubberMode;
  playing: boolean;
  latencyMs?: number;
  synthSeq?: number;
}

export interface ScrubberOptions {
  baseRate?: number;
  crossfadeMs?: number;
  seed?: number;
  locale?: string;
  onState?: (state: ScrubberVisualState) => void;
}

/** Minimal slice of `AudioPlayer` needed by demo controllers (also easy to mock in unit tests). */
export type TimelineHost = Pick<AudioPlayer, 'createTimeline'>;

/**
 * Live sentence-on-demand speech scrubber.
 * - Within the active sentence: steers the `AudioTimeline` directly via WSOLA glide or crossfade seek.
 * - Across sentences: synthesizes the target sentence live with zero pre-warming while keeping the
 *   outgoing sentence playing, then hands off with an equal-power crossfade once the target word is ready.
 */
export class SpeechScrubber {
  private synth: SpeechSynthesizer;
  private readonly host: TimelineHost;
  private readonly locale: string;
  private readonly seed: number;
  private readonly crossfadeMs: number;
  private readonly onState?: (state: ScrubberVisualState) => void;

  private baseRate: number;
  private doc: SegmentedDocument = {
    segments: [],
    words: [],
    sentences: [],
    wordToSentence: new Int32Array(0),
  };

  private timeline: AudioTimeline | null = null;
  private liveSentenceIdx = -1;
  private liveTimings: MappedWordTiming[] = [];
  private inFlightSentenceIdx = -1;
  private inFlightTargetWord = -1;
  private inFlightTriggerMs = 0;
  private fgAbort: AbortController | null = null;

  private playheadWordIndex = -1;
  private targetWordIndex = -1;
  private liveRate: number;
  private playing = false;
  private mode: ScrubberMode = 'idle';
  private lastLatencyMs = 0;
  private synthSeq = 0;

  constructor(synth: SpeechSynthesizer, host: TimelineHost, options: ScrubberOptions = {}) {
    this.synth = synth;
    this.host = host;
    this.baseRate = Math.max(0.45, Math.min(4.5, options.baseRate ?? 1.5));
    this.liveRate = this.baseRate;
    this.crossfadeMs = options.crossfadeMs ?? 16;
    this.seed = options.seed ?? DEFAULT_SEED;
    this.locale = options.locale ?? 'en';
    this.onState = options.onState;
  }

  get document(): SegmentedDocument {
    return this.doc;
  }

  setSynthesizer(synth: SpeechSynthesizer): void {
    this.stop();
    this.synth = synth;
  }

  setDocument(text: string): SegmentedDocument {
    this.stop();
    this.doc = segmentDocument(text, this.locale);
    return this.doc;
  }

  setBaseRate(rate: number): void {
    this.baseRate = Math.max(0.45, Math.min(4.5, rate));
    this.timeline?.setRate(this.baseRate);
    if (!this.playing) this.liveRate = this.baseRate;
    this.emitState();
  }

  scrubToWord(wordIndex: number, options: { immediate?: boolean } = {}): void {
    if (wordIndex < 0 || wordIndex >= this.doc.words.length) return;
    const sentIdx = this.doc.wordToSentence[wordIndex];
    if (sentIdx === undefined || sentIdx < 0 || sentIdx >= this.doc.sentences.length) return;

    const immediate = Boolean(options.immediate);

    // Fast path 1: cursor stayed inside the active live sentence -> instant WSOLA glide or snap
    if (sentIdx === this.liveSentenceIdx && this.liveTimings.length > 0 && this.playing && this.timeline) {
      if (this.inFlightSentenceIdx >= 0 && this.inFlightSentenceIdx !== sentIdx) {
        this.abortSynthesis();
      }
      const timing = findTiming(this.liveTimings, wordIndex);
      const seekSample = timing ? timing.seekSample : 0;

      if (immediate) {
        this.playheadWordIndex = wordIndex;
        this.targetWordIndex = -1;
        this.mode = 'reading';
        this.liveRate = this.baseRate;
        this.timeline.seek(0, seekSample, { crossfadeMs: this.crossfadeMs, rate: this.baseRate });
      } else {
        this.targetWordIndex = wordIndex;
        this.mode = wordIndex === this.playheadWordIndex ? 'reading' : 'catching-up';
        this.timeline.glideTo(0, seekSample, { crossfadeMs: this.crossfadeMs, rate: this.baseRate });
      }
      this.emitState();
      return;
    }

    // Fast path 2: already synthesizing this sentence -> retarget without restarting
    if (sentIdx === this.inFlightSentenceIdx && this.fgAbort !== null) {
      this.inFlightTargetWord = wordIndex;
      this.inFlightTriggerMs = nowMs();
      this.targetWordIndex = wordIndex;
      this.emitState();
      return;
    }

    // New sentence: synthesize live on demand while keeping outgoing audio smooth until landing
    this.abortSynthesis();
    const sentence = this.doc.sentences[sentIdx];
    const abort = new AbortController();
    this.fgAbort = abort;
    this.inFlightSentenceIdx = sentIdx;
    this.inFlightTargetWord = wordIndex;
    this.inFlightTriggerMs = nowMs();

    if (!this.playing) {
      this.playheadWordIndex = wordIndex;
      this.mode = 'seeking';
    } else {
      this.targetWordIndex = wordIndex;
    }
    this.emitState();

    void this.streamSentenceLive(sentence, abort);
  }

  stop(): void {
    this.abortSynthesis();
    this.timeline?.dispose();
    this.timeline = null;
    this.liveSentenceIdx = -1;
    this.liveTimings = [];
    this.playheadWordIndex = -1;
    this.targetWordIndex = -1;
    this.liveRate = this.baseRate;
    this.playing = false;
    this.mode = 'idle';
    this.emitState();
  }

  dispose(): void {
    this.stop();
  }

  private abortSynthesis(): void {
    if (this.fgAbort) {
      this.fgAbort.abort();
      this.fgAbort = null;
      this.synth.cancel();
    }
    this.inFlightSentenceIdx = -1;
    this.inFlightTargetWord = -1;
  }

  private async streamSentenceLive(sentence: SentenceSegment, abort: AbortController): Promise<void> {
    const sentIdx = sentence.sentenceIndex;
    const pcmParts: Float32Array[] = [];
    let totalSamples = 0;
    let latestHostTimings: WordTiming[] = [];
    let mappedTimings: MappedWordTiming[] = [];
    let activeTl: AudioTimeline | null = null;

    try {
      for await (const chunk of this.synth.synthesizeStream(sentence.text, {
        seed: this.seed,
        signal: abort.signal,
      })) {
        if (abort.signal.aborted) return;

        totalSamples += chunk.pcm.length;
        pcmParts.push(chunk.pcm.slice());

        if (chunk.timings && chunk.timings.length > 0) {
          latestHostTimings = chunk.timings;
          const estTotal = chunk.expectedTotalSamples ?? Math.max(totalSamples, 24000);
          mappedTimings = mapTimingsToWords(sentence, latestHostTimings, estTotal);
          if (activeTl && this.timeline === activeTl) {
            this.liveTimings = mappedTimings;
          }
        }

        if (!activeTl) {
          const targetWord =
            this.inFlightTargetWord >= sentence.firstWordIndex &&
            this.inFlightTargetWord <= sentence.lastWordIndex
              ? this.inFlightTargetWord
              : sentence.firstWordIndex;
          const targetTiming = findTiming(mappedTimings, targetWord);
          const rawSeek = targetTiming ? targetTiming.seekSample : 0;
          if (!chunk.isFinal && totalSamples < rawSeek + 640) continue;

          const stagedPcm = concatFloat32(pcmParts, totalSamples);
          refineSeekOnsets(stagedPcm, mappedTimings);
          const seekSample = findTiming(mappedTimings, targetWord)?.seekSample ?? rawSeek;

          const tl = this.host.createTimeline({
            segments: 1,
            rate: this.baseRate,
            crossfadeMs: this.crossfadeMs,
          });
          tl.onPosition((pos) => this.handlePosition(tl, pos));
          tl.onEnded(() => this.handleEnded(tl));
          tl.setSegment(0, stagedPcm, { final: chunk.isFinal });
          tl.seek(0, seekSample, { crossfadeMs: this.crossfadeMs, rate: this.baseRate });

          this.timeline?.dispose();
          this.timeline = tl;
          activeTl = tl;
          this.liveSentenceIdx = sentIdx;
          this.liveTimings = mappedTimings;
          this.playheadWordIndex = targetWord;
          this.targetWordIndex = -1;
          this.playing = true;
          this.mode = 'reading';
          this.liveRate = this.baseRate;
          this.lastLatencyMs = Math.max(0.1, nowMs() - this.inFlightTriggerMs);
          this.synthSeq++;
          this.emitState();
        } else if (this.timeline === activeTl) {
          activeTl.appendSegment(0, chunk.pcm, {
            final: chunk.isFinal,
            expectedSamples: chunk.expectedTotalSamples,
          });
        }
      }

      if (abort.signal.aborted || !activeTl || this.timeline !== activeTl) return;

      const fullPcm = concatFloat32(pcmParts, totalSamples);
      const finalTimings = mapTimingsToWords(sentence, latestHostTimings, totalSamples);
      refineSeekOnsets(fullPcm, finalTimings);
      this.liveTimings = finalTimings;
    } finally {
      if (this.fgAbort === abort) {
        this.fgAbort = null;
        if (this.inFlightSentenceIdx === sentIdx) {
          this.inFlightSentenceIdx = -1;
          this.inFlightTargetWord = -1;
        }
      }
    }
  }

  private handlePosition(tl: AudioTimeline, pos: TimelinePosition): void {
    if (tl !== this.timeline || !this.playing) return;
    this.liveRate = pos.rate;
    const wordIdx = findWordAtSample(this.liveTimings, pos.sample);
    if (wordIdx >= 0) this.playheadWordIndex = wordIdx;

    if (pos.warping) this.mode = 'warping';
    else if (pos.chasing) this.mode = 'catching-up';
    else {
      this.mode = 'reading';
      if (this.inFlightSentenceIdx < 0) this.targetWordIndex = -1;
    }
    this.emitState();
  }

  private handleEnded(tl: AudioTimeline): void {
    if (tl !== this.timeline || !this.playing) return;
    const nextSentIdx = this.liveSentenceIdx + 1;
    if (nextSentIdx >= 0 && nextSentIdx < this.doc.sentences.length) {
      this.scrubToWord(this.doc.sentences[nextSentIdx].firstWordIndex, { immediate: true });
      return;
    }
    this.playing = false;
    this.mode = 'idle';
    this.targetWordIndex = -1;
    this.liveRate = this.baseRate;
    this.emitState();
  }

  private emitState(): void {
    this.onState?.({
      playheadWordIndex: this.playheadWordIndex,
      targetWordIndex: this.targetWordIndex,
      sentenceIndex: this.liveSentenceIdx,
      rate: this.liveRate,
      mode: this.mode,
      playing: this.playing,
      ...(this.synthSeq > 0 ? { latencyMs: this.lastLatencyMs, synthSeq: this.synthSeq } : {}),
    });
  }
}

function findTiming(timings: readonly MappedWordTiming[], wordIndex: number): MappedWordTiming | null {
  if (timings.length === 0) return null;
  const offset = wordIndex - timings[0].wordIndex;
  if (offset >= 0 && offset < timings.length && timings[offset].wordIndex === wordIndex) {
    return timings[offset];
  }
  return timings.find((t) => t.wordIndex === wordIndex) ?? null;
}

function findWordAtSample(timings: readonly MappedWordTiming[], sample: number): number {
  const n = timings.length;
  if (n === 0) return -1;
  if (sample < timings[0].seekSample) return timings[0].wordIndex;
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (timings[mid].seekSample <= sample) lo = mid;
    else hi = mid - 1;
  }
  return timings[lo].wordIndex;
}
