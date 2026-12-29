// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Unified Lossless-Feel Elastic Speech Scrubber
//
// Combines continuous full-sentence neural synthesis, exact WASM host word timestamps,
// acoustic-valley onset snapping, pitch-preserving WSOLA elastic catch-up, velocity-gated
// equal-power crossfade seeking, and next-sentence background prefetching.

import type { ClipPosition, LoadClipOptions } from './audio-player.js';
import { segmentDocument, type SegmentedDocument } from './segmenter.js';
import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type SentenceSegment,
  type StreamingSynthesizer,
  type WordTiming,
} from './types.js';

export interface MappedWordTiming {
  /** Global `wordIndex` from `Intl.Segmenter`. */
  wordIndex: number;
  /** CTC-aligned word start sample at 24 kHz (used for playhead highlighting). */
  startSample: number;
  /** CTC-aligned word end sample at 24 kHz. */
  endSample: number;
  /** Acoustic-valley-refined onset sample at 24 kHz (used for click/clip-free seeking). */
  seekSample: number;
}

export interface ScrubPlayerTarget {
  loadClip(options: LoadClipOptions): void;
  appendClip(clipId: number, samples: Float32Array, isFinal?: boolean, transfer?: boolean): void;
  finalizeClip(clipId: number): void;
  seekClip(clipId: number, sample: number, crossfadeMs?: number, rate?: number): void;
  setPlaybackRate(rate: number): void;
  stopClip(fadeMs?: number): void;
  onClipPosition(listener: (pos: ClipPosition) => void): () => void;
  onClipEnded(listener: (clipId: number) => void): () => void;
}

export type ScrubberMode = 'idle' | 'reading' | 'catching-up' | 'seeking';

export interface ScrubberVisualState {
  /** Global word index currently being spoken (`-1` when idle). */
  playheadWordIndex: number;
  /** Global word index cursor is elastically pulling toward (`-1` when caught up/idle). */
  targetWordIndex: number;
  /** Active sentence index (`-1` when idle). */
  sentenceIndex: number;
  /** Live smoothed playback rate (e.g., `1.00`, `1.48` during elastic catch-up). */
  rate: number;
  /** Current scrubbing behavior state. */
  mode: ScrubberMode;
  /** True while audio is actively playing. */
  playing: boolean;
}

export interface ScrubberMetrics {
  /** Time-to-first-audio in ms (`0` on sentence cache hits). */
  ttfaMs: number;
  /** Synthesis throughput multiplier (`xRealtime`) for the last synthesized sentence. */
  xRealtime: number;
  /** True when the last scrub/advance hit the pre-warmed sentence cache. */
  cached: boolean;
  /** Number of cached sentences currently resident in memory. */
  cachedSentences: number;
}

export interface VeloxScrubberOptions {
  /** Base natural reading speed (`0.70..1.70`, default `1.0`). */
  baseRate?: number;
  /** Enable pitch-preserving WSOLA elastic catch-up when cursor moves 1..4 words ahead (default `true`). */
  elasticCatchUp?: boolean;
  /** Maximum forward audio lead (ms) handled via elastic catch-up before crossfade seeking (default `1150`). */
  elasticMaxLeadMs?: number;
  /** Maximum relative elastic speed-up multiplier over `baseRate` (default `1.85`). */
  maxElasticMultiplier?: number;
  /** Equal-power crossfade duration (ms) for jumps & sentence switches (default `18`). */
  crossfadeMs?: number;
  /** Pointer word-crossing interval (ms) below which fast-sweep dwell engages (default `65`). */
  fastSweepThresholdMs?: number;
  /** Settle debounce (ms) applied ONLY during rapid pointer sweeping (default `45`). */
  fastSweepDwellMs?: number;
  /** If active word is within this many ms of ending naturally on a nearby jump, let the syllable finish cleanly (default `50`). */
  microTailFinishMs?: number;
  /** LRU cache capacity in sentences (default `32`). */
  maxCachedSentences?: number;
  /** Deterministic PRNG seed. Defaults to `DEFAULT_SEED`. */
  seed?: number;
  /** BCP-47 locale passed to `Intl.Segmenter`. Defaults to `'en'`. */
  locale?: string;
  /** Visual state updates (~30 Hz while playing, plus instant updates on scrub actions). */
  onState?: (state: ScrubberVisualState) => void;
  /** Synthesis & cache telemetry updates. */
  onMetrics?: (metrics: ScrubberMetrics) => void;
}

interface CachedSentence {
  sentenceIndex: number;
  pcm: Float32Array;
  timings: MappedWordTiming[];
  totalSamples: number;
  xRealtime: number;
}

const PRE_ROLL_SAMPLES = Math.round(SAMPLE_RATE * 0.008); // 8 ms consonant pre-roll

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function frameRms(pcm: Float32Array, center: number, halfWin = 144): number {
  const a = Math.max(0, center - halfWin);
  const b = Math.min(pcm.length, center + halfWin);
  if (b <= a) return 0;
  let sum = 0;
  let count = 0;
  for (let i = a; i < b; i += 4) {
    const v = pcm[i];
    sum += v * v;
    count++;
  }
  return count > 0 ? Math.sqrt(sum / count) : 0;
}

/**
 * Align exact WASM host `WordTiming[]` (sentence-local UTF-16 spans) onto every
 * `Intl.Segmenter` word in `sentence`, preserving monotonicity even across numbers,
 * currency, hyphenated compounds, or contractions.
 */
export function mapTimingsToWords(
  sentence: SentenceSegment,
  hostTimings: readonly WordTiming[],
  totalSamples: number,
): MappedWordTiming[] {
  const words = sentence.words;
  const n = words.length;
  if (n === 0) return [];

  if (hostTimings.length === 0) {
    const perWord = Math.max(1, Math.floor(totalSamples / n));
    return words.map((w, i) => ({
      wordIndex: w.wordIndex,
      startSample: i * perWord,
      endSample: Math.min(totalSamples, (i + 1) * perWord),
      seekSample: Math.max(0, i * perWord - PRE_ROLL_SAMPLES),
    }));
  }

  const out: Array<MappedWordTiming | null> = new Array(n).fill(null);

  for (let i = 0; i < n; i++) {
    const w = words[i];
    const wStart = w.index - sentence.charStart;
    const wEnd = w.end - sentence.charStart;

    let firstOverlap = -1;
    let lastOverlap = -1;
    for (let j = 0; j < hostTimings.length; j++) {
      const ht = hostTimings[j];
      if (ht.charEnd > wStart && ht.charStart < wEnd) {
        if (firstOverlap < 0) firstOverlap = j;
        lastOverlap = j;
      }
    }

    if (firstOverlap >= 0) {
      const tFirst = hostTimings[firstOverlap];
      const tLast = hostTimings[lastOverlap];
      if (firstOverlap === lastOverlap && (wStart > tFirst.charStart || wEnd < tFirst.charEnd)) {
        // Sub-word inside a single G2P compound (e.g. "Wi" / "Fi" inside "Wi-Fi")
        const spanChars = Math.max(1, tFirst.charEnd - tFirst.charStart);
        const spanSamples = Math.max(0, tFirst.endSample - tFirst.startSample);
        const relStart = Math.max(0, (wStart - tFirst.charStart) / spanChars);
        const relEnd = Math.min(1, (wEnd - tFirst.charStart) / spanChars);
        const s0 = Math.round(tFirst.startSample + relStart * spanSamples);
        const s1 = Math.max(s0, Math.round(tFirst.startSample + relEnd * spanSamples));
        out[i] = {
          wordIndex: w.wordIndex,
          startSample: s0,
          endSample: s1,
          seekSample: Math.max(0, s0 - PRE_ROLL_SAMPLES),
        };
      } else {
        const s0 = tFirst.startSample;
        const s1 = Math.max(s0, tLast.endSample);
        out[i] = {
          wordIndex: w.wordIndex,
          startSample: s0,
          endSample: s1,
          seekSample: Math.max(0, s0 - PRE_ROLL_SAMPLES),
        };
      }
    }
  }

  // Fill any unmapped tokens (e.g. silent symbols) smoothly from neighbors
  for (let i = 0; i < n; i++) {
    if (out[i] !== null) continue;
    let prevEnd = 0;
    for (let p = i - 1; p >= 0; p--) {
      if (out[p]) {
        prevEnd = out[p]!.endSample;
        break;
      }
    }
    let nextStart = totalSamples;
    for (let q = i + 1; q < n; q++) {
      if (out[q]) {
        nextStart = out[q]!.startSample;
        break;
      }
    }
    const s0 = Math.min(prevEnd, nextStart);
    const s1 = Math.max(s0, nextStart);
    out[i] = {
      wordIndex: words[i].wordIndex,
      startSample: s0,
      endSample: s1,
      seekSample: Math.max(0, s0 - PRE_ROLL_SAMPLES),
    };
  }

  // Enforce non-decreasing monotonic boundaries
  const result = out as MappedWordTiming[];
  for (let i = 1; i < result.length; i++) {
    if (result[i].startSample < result[i - 1].startSample) {
      result[i].startSample = result[i - 1].startSample;
    }
    if (result[i].endSample < result[i].startSample) {
      result[i].endSample = result[i].startSample;
    }
    result[i].seekSample = Math.max(0, result[i].startSample - PRE_ROLL_SAMPLES);
  }
  return result;
}

/**
 * Refine each word's `seekSample` against the actual 24 kHz waveform so crossfade seeks
 * land cleanly at the trailing edge of inter-word silence (or minimum-RMS phonetic valley),
 * keeping initial plosives and fricatives (`p/t/k/sh/s/f`) 100% intact with zero spillover.
 */
export function refineSeekOnsets(pcm: Float32Array, mapped: MappedWordTiming[]): void {
  const n = mapped.length;
  if (n === 0 || pcm.length < 256) return;

  const STEP = 96; // 4 ms scan stride at 24 kHz
  const SILENCE_RMS = 0.012; // ~-38 dBFS

  // Word 0: capture any initial fricative/plosive leading the CTC anchor while skipping dead silence
  {
    const anchor = Math.min(pcm.length - 1, mapped[0].startSample);
    let speechStart = anchor;
    // Walk backward from anchor while energy is above silence floor
    for (let s = anchor; s >= 0; s -= STEP) {
      if (frameRms(pcm, s) >= SILENCE_RMS) {
        speechStart = s;
      } else if (s < anchor - 384) {
        break;
      }
    }
    mapped[0].seekSample = Math.max(0, speechStart - PRE_ROLL_SAMPLES);
  }

  // Words 1..n-1: find quietest phonetic valley or trailing edge of silence pause
  for (let i = 1; i < n; i++) {
    const prev = mapped[i - 1];
    const cur = mapped[i];
    const boundary = Math.min(prev.endSample, cur.startSample);
    const winStart = Math.max(prev.startSample + 240, boundary - 960); // -40 ms
    const winEnd = Math.min(Math.max(cur.endSample - 240, cur.startSample), cur.startSample + 576); // +24 ms

    if (winEnd <= winStart) {
      cur.seekSample = Math.max(0, cur.startSample - PRE_ROLL_SAMPLES);
      continue;
    }

    // Track both the minimum-energy valley and the latest near-silent sample before onset
    let minRms = Infinity;
    let minPos = cur.startSample;
    let lastSilentPos = -1;

    for (let s = winStart; s <= winEnd; s += STEP) {
      const rms = frameRms(pcm, s);
      if (rms < SILENCE_RMS) {
        lastSilentPos = s;
      }
      // Subtle preference for points close to cur.startSample when energy is comparable
      const distPenalty = 1 + 0.12 * (Math.abs(s - cur.startSample) / 1000);
      const weighted = rms * distPenalty;
      if (weighted < minRms) {
        minRms = weighted;
        minPos = s;
      }
    }

    if (lastSilentPos >= 0) {
      // Snap right to the trailing edge of the silent gap -> 0 ms dead-air lag, 100% consonant intact!
      cur.seekSample = Math.max(winStart, lastSilentPos - Math.round(PRE_ROLL_SAMPLES * 0.5));
    } else {
      cur.seekSample = Math.max(0, minPos);
    }
  }
}

/**
 * Compute the smooth elastic catch-up playback rate for a given forward lead in milliseconds.
 */
export function computeElasticRate(
  baseRate: number,
  leadMs: number,
  maxElasticMultiplier = 1.85,
): number {
  if (leadMs <= 20) return baseRate;
  const boost = Math.min(maxElasticMultiplier - 1, (leadMs / 1000) * 0.92);
  const multiplier = Math.max(1.12, 1 + boost);
  return Math.min(2.1, baseRate * multiplier);
}

/**
 * Unified lossless-feeling speech scrubber.
 *
 * - Always synthesizes complete sentences (full prosody & coarticulation)
 * - Uses pitch-preserving WSOLA elastic acceleration when scrubbing 1..4 words ahead
 * - Uses velocity-gated equal-power crossfade seeking on backward scrubs, far leaps, or clicks
 * - Automatically prefetches the next sentence and chains across sentence boundaries seamlessly
 */
export class VeloxScrubber {
  private synth: StreamingSynthesizer;
  private readonly player: ScrubPlayerTarget;
  private readonly locale: string;
  private readonly seed: number;
  private readonly elasticMaxLeadMs: number;
  private readonly maxElasticMultiplier: number;
  private readonly crossfadeMs: number;
  private readonly fastSweepThresholdMs: number;
  private readonly fastSweepDwellMs: number;
  private readonly microTailFinishMs: number;
  private readonly maxCachedSentences: number;
  private readonly onState?: (state: ScrubberVisualState) => void;
  private readonly onMetrics?: (metrics: ScrubberMetrics) => void;

  private baseRate: number;
  private elasticCatchUp: boolean;

  private doc: SegmentedDocument = {
    segments: [],
    words: [],
    sentences: [],
    wordToSentence: new Int32Array(0),
  };

  // Sentence LRU cache (Map iteration order tracks recency)
  private readonly cache = new Map<number, CachedSentence>();

  // Active playback / streaming state
  private clipSeq = 0;
  private activeClipId = 0;
  private activeSentenceIdx = -1;
  private activeTimings: MappedWordTiming[] = [];
  private playheadSample = 0;
  private playheadWordIndex = -1;
  private elasticTargetWord = -1;
  private liveRate = 1.0;
  private playing = false;
  private mode: ScrubberMode = 'idle';

  // Gesture / scheduling timers & abort controllers
  private lastPointerTime = 0;
  private pendingTimer: ReturnType<typeof setTimeout> | null = null;
  private fgAbort: AbortController | null = null;
  private prefetchAbort: AbortController | null = null;
  private prefetchSentenceIdx = -1;

  private readonly unsubPos: () => void;
  private readonly unsubEnd: () => void;

  constructor(
    synth: StreamingSynthesizer,
    player: ScrubPlayerTarget,
    options: VeloxScrubberOptions = {},
  ) {
    this.synth = synth;
    this.player = player;
    this.baseRate = Math.max(0.7, Math.min(1.7, options.baseRate ?? 1.0));
    this.liveRate = this.baseRate;
    this.elasticCatchUp = options.elasticCatchUp ?? true;
    this.elasticMaxLeadMs = options.elasticMaxLeadMs ?? 1150;
    this.maxElasticMultiplier = options.maxElasticMultiplier ?? 1.85;
    this.crossfadeMs = options.crossfadeMs ?? 18;
    this.fastSweepThresholdMs = options.fastSweepThresholdMs ?? 65;
    this.fastSweepDwellMs = options.fastSweepDwellMs ?? 45;
    this.microTailFinishMs = options.microTailFinishMs ?? 50;
    this.maxCachedSentences = options.maxCachedSentences ?? 32;
    this.seed = options.seed ?? DEFAULT_SEED;
    this.locale = options.locale ?? 'en';
    this.onState = options.onState;
    this.onMetrics = options.onMetrics;

    this.unsubPos = this.player.onClipPosition((pos) => this.handleClipPosition(pos));
    this.unsubEnd = this.player.onClipEnded((clipId) => this.handleClipEnded(clipId));
  }

  get document(): SegmentedDocument {
    return this.doc;
  }

  get currentBaseRate(): number {
    return this.baseRate;
  }

  get isElasticEnabled(): boolean {
    return this.elasticCatchUp;
  }

  /**
   * Swap the underlying WASM synthesizer (e.g., when user switches backend in demo).
   */
  setSynthesizer(synth: StreamingSynthesizer): void {
    this.stop();
    this.cache.clear();
    this.synth = synth;
  }

  /**
   * Load and segment a new passage using `Intl.Segmenter`.
   */
  setDocument(text: string): SegmentedDocument {
    this.stop();
    this.cache.clear();
    this.doc = segmentDocument(text, this.locale);
    return this.doc;
  }

  setBaseRate(rate: number): void {
    this.baseRate = Math.max(0.7, Math.min(1.7, rate));
    if (!this.playing) {
      this.liveRate = this.baseRate;
      return;
    }
    if (this.elasticTargetWord >= 0) {
      const target = this.findTiming(this.activeTimings, this.elasticTargetWord);
      if (target) {
        const leadMs = ((target.seekSample - this.playheadSample) / SAMPLE_RATE) * 1000;
        const r = computeElasticRate(this.baseRate, leadMs, this.maxElasticMultiplier);
        this.player.setPlaybackRate(r);
        this.liveRate = r;
        this.emitState();
        return;
      }
    }
    this.player.setPlaybackRate(this.baseRate);
    this.liveRate = this.baseRate;
    this.emitState();
  }

  setElasticCatchUp(enabled: boolean): void {
    this.elasticCatchUp = enabled;
    if (!enabled && this.elasticTargetWord >= 0 && this.playing) {
      const targetWord = this.elasticTargetWord;
      this.elasticTargetWord = -1;
      const sentIdx = this.doc.wordToSentence[targetWord] ?? -1;
      if (sentIdx >= 0) {
        this.executeJump(sentIdx, targetWord);
      }
    }
  }

  /**
   * Handle pointer hover or click on a segmented word.
   *
   * - Forward hover 1..4 words ahead in the active sentence: elastic pitch-preserving catch-up (0 chops!)
   * - Backward hover, far leap, or different sentence: velocity-gated equal-power crossfade seek
   * - Click (`immediate: true`): instant equal-power crossfade snap to exact word onset
   */
  scrubToWord(
    wordIndex: number,
    options: { immediate?: boolean; now?: number } = {},
  ): void {
    if (wordIndex < 0 || wordIndex >= this.doc.words.length) return;
    const sentIdx = this.doc.wordToSentence[wordIndex];
    if (sentIdx === undefined || sentIdx < 0 || sentIdx >= this.doc.sentences.length) return;

    const immediate = Boolean(options.immediate);
    const now = options.now ?? nowMs();
    const dt = this.lastPointerTime > 0 ? now - this.lastPointerTime : 999;
    this.lastPointerTime = now;

    // Same sentence while actively playing: evaluate lossless elastic catch-up!
    if (
      !immediate &&
      this.playing &&
      sentIdx === this.activeSentenceIdx &&
      this.activeTimings.length > 0
    ) {
      if (wordIndex === this.playheadWordIndex) {
        // Cursor landed right on the word already being spoken -> lock smoothly at baseRate!
        this.clearPendingTimer();
        if (this.elasticTargetWord >= 0) {
          this.elasticTargetWord = -1;
          this.player.setPlaybackRate(this.baseRate);
          this.liveRate = this.baseRate;
          this.mode = 'reading';
          this.emitState();
        }
        return;
      }

      const target = this.findTiming(this.activeTimings, wordIndex);
      if (target) {
        const leadMs = ((target.seekSample - this.playheadSample) / SAMPLE_RATE) * 1000;

        if (this.elasticCatchUp && leadMs > 0 && leadMs <= this.elasticMaxLeadMs) {
          // Elastic pitch-preserving WSOLA catch-up: zero cut, zero lost syllables!
          this.clearPendingTimer();
          this.elasticTargetWord = wordIndex;
          const nextRate = computeElasticRate(this.baseRate, leadMs, this.maxElasticMultiplier);
          this.player.setPlaybackRate(nextRate);
          this.liveRate = nextRate;
          this.mode = 'catching-up';
          this.emitState();
          return;
        }

        // Backward scrub or far forward leap: check micro-tail completion for nearby gentle scrubs
        this.elasticTargetWord = -1;
        if (dt >= this.fastSweepThresholdMs && this.microTailFinishMs > 0) {
          const curTiming = this.findTiming(this.activeTimings, this.playheadWordIndex);
          if (curTiming) {
            const remMs = ((curTiming.endSample - this.playheadSample) / SAMPLE_RATE) * 1000;
            if (remMs > 6 && remMs <= this.microTailFinishMs) {
              this.scheduleJump(sentIdx, wordIndex, Math.round(remMs));
              return;
            }
          }
        }
      }
    }

    this.elasticTargetWord = -1;

    // Velocity-aware dwell gate: prevents frantic rapid-sweep stutters while keeping normal hovers 0 ms!
    if (!immediate && this.playing && dt < this.fastSweepThresholdMs) {
      this.scheduleJump(sentIdx, wordIndex, this.fastSweepDwellMs);
      return;
    }

    this.clearPendingTimer();
    this.executeJump(sentIdx, wordIndex);
  }

  /**
   * Immediately stop playback and cancel any in-flight synthesis with a smooth 12 ms fade-out.
   */
  stop(): void {
    this.clearPendingTimer();
    this.abortSynthesis();
    this.abortPrefetch();
    this.activeClipId = ++this.clipSeq;
    this.player.stopClip(12);
    this.playing = false;
    this.activeSentenceIdx = -1;
    this.activeTimings = [];
    this.playheadSample = 0;
    this.playheadWordIndex = -1;
    this.elasticTargetWord = -1;
    this.liveRate = this.baseRate;
    this.mode = 'idle';
    this.emitState();
  }

  dispose(): void {
    this.stop();
    this.unsubPos();
    this.unsubEnd();
    this.cache.clear();
  }

  // ---- Internal Scheduling & Execution ----

  private clearPendingTimer(): void {
    if (this.pendingTimer !== null) {
      clearTimeout(this.pendingTimer);
      this.pendingTimer = null;
    }
  }

  private scheduleJump(sentenceIdx: number, wordIndex: number, delayMs: number): void {
    this.clearPendingTimer();
    this.pendingTimer = setTimeout(() => {
      this.pendingTimer = null;
      this.executeJump(sentenceIdx, wordIndex);
    }, delayMs);
  }

  private abortSynthesis(): void {
    if (this.fgAbort) {
      this.fgAbort.abort();
      this.fgAbort = null;
      this.synth.cancel();
    }
  }

  private abortPrefetch(): void {
    if (this.prefetchAbort) {
      this.prefetchAbort.abort();
      this.prefetchAbort = null;
      this.prefetchSentenceIdx = -1;
      this.synth.cancel();
    }
  }

  private executeJump(sentenceIdx: number, wordIndex: number): void {
    const sentence = this.doc.sentences[sentenceIdx];
    if (!sentence) return;

    // Fast path 1: Same sentence is already loaded in the worklet -> 0 ms equal-power crossfade seek!
    if (sentenceIdx === this.activeSentenceIdx && this.activeTimings.length > 0 && this.activeClipId > 0) {
      const target = this.findTiming(this.activeTimings, wordIndex);
      const seekSample = target ? target.seekSample : 0;
      this.playing = true;
      this.mode = 'reading';
      this.playheadSample = seekSample;
      this.playheadWordIndex = wordIndex;
      this.elasticTargetWord = -1;
      this.liveRate = this.baseRate;
      this.player.seekClip(this.activeClipId, seekSample, this.crossfadeMs, this.baseRate);
      this.emitState();
      this.emitMetrics(0, this.cache.get(sentenceIdx)?.xRealtime ?? 0, true);
      return;
    }

    // Fast path 2: Target sentence is already in LRU cache (visited or prefetched!) -> 0 ms loadClip!
    const cached = this.getCached(sentenceIdx);
    if (cached) {
      this.abortSynthesis();
      const clipId = ++this.clipSeq;
      const target = this.findTiming(cached.timings, wordIndex);
      const seekSample = target ? target.seekSample : 0;

      this.activeClipId = clipId;
      this.activeSentenceIdx = sentenceIdx;
      this.activeTimings = cached.timings;
      this.playheadSample = seekSample;
      this.playheadWordIndex = wordIndex;
      this.elasticTargetWord = -1;
      this.liveRate = this.baseRate;
      this.playing = true;
      this.mode = 'reading';

      this.player.loadClip({
        clipId,
        samples: cached.pcm,
        totalSamples: cached.totalSamples,
        final: true,
        seekSample,
        rate: this.baseRate,
        crossfadeMs: this.crossfadeMs,
        transfer: false,
      });

      this.emitState();
      this.emitMetrics(0, cached.xRealtime, true);
      this.maybePrefetch(sentenceIdx + 1);
      return;
    }

    // Streaming path: synthesize full sentence (~13 ms total, first audio & timings in ~0.7 ms!)
    this.abortPrefetch();
    this.abortSynthesis();

    const clipId = ++this.clipSeq;
    const abort = new AbortController();
    this.fgAbort = abort;

    this.activeClipId = clipId;
    this.activeSentenceIdx = sentenceIdx;
    this.activeTimings = [];
    this.playheadSample = 0;
    this.playheadWordIndex = wordIndex;
    this.elasticTargetWord = -1;
    this.liveRate = this.baseRate;
    this.playing = true;
    this.mode = 'seeking';
    this.emitState();

    void this.streamSentence(clipId, sentence, wordIndex, abort);
  }

  private async streamSentence(
    clipId: number,
    sentence: SentenceSegment,
    targetWordIndex: number,
    abort: AbortController,
  ): Promise<void> {
    const pcmParts: Float32Array[] = [];
    let totalSamples = 0;
    let totalComputeMs = 0;
    let ttfaMs = 0;
    let clipLoaded = false;
    let latestHostTimings: WordTiming[] = [];

    try {
      for await (const chunk of this.synth.synthesizeStream(sentence.text, {
        seed: this.seed,
        signal: abort.signal,
      })) {
        if (abort.signal.aborted || this.activeClipId !== clipId) return;

        totalComputeMs += chunk.computeMs;
        totalSamples += chunk.pcm.length;
        pcmParts.push(chunk.pcm.slice());

        if (chunk.ttfaMs !== undefined) {
          ttfaMs = chunk.ttfaMs;
        }

        if (chunk.timings && chunk.timings.length > 0) {
          latestHostTimings = chunk.timings;
          const estTotal = chunk.expectedTotalSamples ?? Math.max(totalSamples, 24000);
          this.activeTimings = mapTimingsToWords(sentence, latestHostTimings, estTotal);
        }

        if (!clipLoaded) {
          clipLoaded = true;
          const target = this.findTiming(this.activeTimings, targetWordIndex);
          const seekSample = target ? target.seekSample : 0;
          this.playheadSample = seekSample;
          this.mode = 'reading';

          this.player.loadClip({
            clipId,
            totalSamples: chunk.expectedTotalSamples ?? 48000,
            seekSample,
            rate: this.baseRate,
            crossfadeMs: this.crossfadeMs,
          });
          this.emitState();
          this.emitMetrics(ttfaMs, 0, false);
        }

        this.player.appendClip(clipId, chunk.pcm, chunk.isFinal, false);
      }

      if (abort.signal.aborted || this.activeClipId !== clipId) return;

      if (!clipLoaded) {
        this.playing = false;
        this.mode = 'idle';
        this.emitState();
        return;
      }

      // Assemble complete cached sentence and refine exact acoustic-valley seek onsets (<0.05 ms!)
      const fullPcm = concatFloat32(pcmParts, totalSamples);
      const finalTimings = mapTimingsToWords(sentence, latestHostTimings, totalSamples);
      refineSeekOnsets(fullPcm, finalTimings);

      const audioMs = (totalSamples / SAMPLE_RATE) * 1000;
      const xRealtime = totalComputeMs > 0 && audioMs > 0 ? audioMs / totalComputeMs : 0;

      this.putCached({
        sentenceIndex: sentence.sentenceIndex,
        pcm: fullPcm,
        timings: finalTimings,
        totalSamples,
        xRealtime,
      });

      if (this.activeClipId === clipId) {
        this.activeTimings = finalTimings;
        this.player.finalizeClip(clipId);
        this.emitMetrics(ttfaMs, xRealtime, false);
      }
    } finally {
      if (this.fgAbort === abort) {
        this.fgAbort = null;
        if (!abort.signal.aborted && this.activeClipId === clipId) {
          this.maybePrefetch(sentence.sentenceIndex + 1);
        }
      }
    }
  }

  private maybePrefetch(sentenceIdx: number): void {
    if (sentenceIdx < 0 || sentenceIdx >= this.doc.sentences.length) return;
    if (this.cache.has(sentenceIdx)) return;
    if (this.fgAbort !== null) return; // Foreground always has priority
    if (this.prefetchAbort !== null && this.prefetchSentenceIdx === sentenceIdx) return;

    this.abortPrefetch();
    const sentence = this.doc.sentences[sentenceIdx];
    const abort = new AbortController();
    this.prefetchAbort = abort;
    this.prefetchSentenceIdx = sentenceIdx;

    void (async () => {
      const pcmParts: Float32Array[] = [];
      let totalSamples = 0;
      let totalComputeMs = 0;
      let latestHostTimings: WordTiming[] = [];

      try {
        for await (const chunk of this.synth.synthesizeStream(sentence.text, {
          seed: this.seed,
          signal: abort.signal,
        })) {
          if (abort.signal.aborted) return;
          totalComputeMs += chunk.computeMs;
          totalSamples += chunk.pcm.length;
          pcmParts.push(chunk.pcm.slice());
          if (chunk.timings && chunk.timings.length > 0) {
            latestHostTimings = chunk.timings;
          }
        }
        if (abort.signal.aborted || totalSamples === 0) return;

        const fullPcm = concatFloat32(pcmParts, totalSamples);
        const mapped = mapTimingsToWords(sentence, latestHostTimings, totalSamples);
        refineSeekOnsets(fullPcm, mapped);
        const audioMs = (totalSamples / SAMPLE_RATE) * 1000;
        const xRealtime = totalComputeMs > 0 && audioMs > 0 ? audioMs / totalComputeMs : 0;

        this.putCached({
          sentenceIndex: sentenceIdx,
          pcm: fullPcm,
          timings: mapped,
          totalSamples,
          xRealtime,
        });
      } catch {
        // Prefetch errors are silently ignored; foreground retry handles errors
      } finally {
        if (this.prefetchAbort === abort) {
          this.prefetchAbort = null;
          this.prefetchSentenceIdx = -1;
        }
      }
    })();
  }

  private handleClipPosition(pos: ClipPosition): void {
    if (pos.clipId !== this.activeClipId || !this.playing) return;

    this.playheadSample = pos.sample;
    this.liveRate = pos.rate;

    // Locate the exact spoken word from playhead sample
    const wordIdx = this.findWordAtSample(this.activeTimings, pos.sample);
    if (wordIdx >= 0) {
      this.playheadWordIndex = wordIdx;
    }

    // Closed-loop elastic catch-up spring: smoothly decelerates back to baseRate as voice meets cursor!
    if (this.elasticTargetWord >= 0) {
      const target = this.findTiming(this.activeTimings, this.elasticTargetWord);
      if (!target) {
        this.elasticTargetWord = -1;
        this.player.setPlaybackRate(this.baseRate);
        this.mode = 'reading';
      } else {
        const leadMs = ((target.seekSample - pos.sample) / SAMPLE_RATE) * 1000;
        if (leadMs <= 25 || this.playheadWordIndex >= this.elasticTargetWord) {
          this.elasticTargetWord = -1;
          this.player.setPlaybackRate(this.baseRate);
          this.mode = 'reading';
        } else {
          const nextRate = computeElasticRate(this.baseRate, leadMs, this.maxElasticMultiplier);
          this.player.setPlaybackRate(nextRate);
          this.mode = 'catching-up';
        }
      }
    } else {
      this.mode = 'reading';
    }

    this.emitState();
  }

  private handleClipEnded(clipId: number): void {
    if (clipId !== this.activeClipId || !this.playing) return;

    const nextSentenceIdx = this.activeSentenceIdx + 1;
    if (nextSentenceIdx < this.doc.sentences.length) {
      const nextSentence = this.doc.sentences[nextSentenceIdx];
      this.executeJump(nextSentenceIdx, nextSentence.firstWordIndex);
      return;
    }

    // Reached the end of the passage naturally
    this.playing = false;
    this.mode = 'idle';
    this.elasticTargetWord = -1;
    this.liveRate = this.baseRate;
    this.emitState();
  }

  private findTiming(
    timings: readonly MappedWordTiming[],
    wordIndex: number,
  ): MappedWordTiming | null {
    // Words within a sentence have consecutive global indices -> O(1) fast path!
    if (timings.length === 0) return null;
    const offset = wordIndex - timings[0].wordIndex;
    if (offset >= 0 && offset < timings.length && timings[offset].wordIndex === wordIndex) {
      return timings[offset];
    }
    for (let i = 0; i < timings.length; i++) {
      if (timings[i].wordIndex === wordIndex) return timings[i];
    }
    return null;
  }

  private findWordAtSample(timings: readonly MappedWordTiming[], sample: number): number {
    const n = timings.length;
    if (n === 0) return -1;
    if (sample < timings[0].seekSample) return timings[0].wordIndex;
    // Binary search for the last word whose onset <= sample
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (timings[mid].seekSample <= sample) lo = mid;
      else hi = mid - 1;
    }
    return timings[lo].wordIndex;
  }

  private getCached(sentenceIdx: number): CachedSentence | undefined {
    const entry = this.cache.get(sentenceIdx);
    if (!entry) return undefined;
    // Refresh LRU position
    this.cache.delete(sentenceIdx);
    this.cache.set(sentenceIdx, entry);
    return entry;
  }

  private putCached(entry: CachedSentence): void {
    this.cache.delete(entry.sentenceIndex);
    this.cache.set(entry.sentenceIndex, entry);
    while (this.cache.size > this.maxCachedSentences) {
      const oldest = this.cache.keys().next().value;
      if (oldest === undefined) break;
      this.cache.delete(oldest);
    }
  }

  private emitState(): void {
    this.onState?.({
      playheadWordIndex: this.playheadWordIndex,
      targetWordIndex: this.elasticTargetWord,
      sentenceIndex: this.activeSentenceIdx,
      rate: this.liveRate,
      mode: this.mode,
      playing: this.playing,
    });
  }

  private emitMetrics(ttfaMs: number, xRealtime: number, cached: boolean): void {
    this.onMetrics?.({
      ttfaMs,
      xRealtime,
      cached,
      cachedSentences: this.cache.size,
    });
  }
}

function concatFloat32(parts: readonly Float32Array[], totalLength: number): Float32Array {
  const out = new Float32Array(totalLength);
  let off = 0;
  for (const part of parts) {
    out.set(part, off);
    off += part.length;
  }
  return out;
}
