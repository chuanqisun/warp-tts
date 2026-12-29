// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Unified Lossless-Feel Elastic & Hyper-Warp Speech Scrubber
//
// Combines whole-document background pre-warming (~180 ms for a full passage at 300x RT),
// exact WASM host word timestamps, acoustic-valley onset snapping, and an on-thread
// AudioWorklet continuous document timeline with pitch-preserving WSOLA elastic catch-up
// and bounded-horizon hyper-warp across multi-line & whole-document leaps.

import type { ClipPosition, LoadClipOptions, TimelinePosition } from './audio-player.js';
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
  readonly isReady?: boolean;
  loadClip(options: LoadClipOptions): void;
  appendClip(clipId: number, samples: Float32Array, isFinal?: boolean, transfer?: boolean): void;
  finalizeClip(clipId: number): void;
  seekClip(clipId: number, sample: number, crossfadeMs?: number, rate?: number): void;
  setPlaybackRate(rate: number): void;
  stopClip(fadeMs?: number): void;
  onClipPosition(listener: (pos: ClipPosition) => void): () => void;
  onClipEnded(listener: (clipId: number) => void): () => void;
  // Optional unified continuous document timeline methods (implemented by VeloxAudioPlayer)
  resetTimeline?(
    timelineId: number,
    sentenceCount: number,
    baseRate?: number,
    crossfadeMs?: number,
  ): void;
  setTimelineSentence?(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    final?: boolean,
    transfer?: boolean,
  ): void;
  appendTimelineSentence?(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    final?: boolean,
    expectedSamples?: number,
    transfer?: boolean,
  ): void;
  setTimelineTarget?(
    timelineId: number,
    sentenceIndex: number,
    localSample: number,
    mode?: 'glide' | 'snap',
    crossfadeMs?: number,
    baseRate?: number,
  ): void;
  setTimelineBaseRate?(rate: number): void;
  stopTimeline?(fadeMs?: number): void;
  onTimelinePosition?(listener: (pos: TimelinePosition) => void): () => void;
  onTimelineEnded?(listener: (timelineId: number) => void): () => void;
  onTimelineNeedSentence?(listener: (timelineId: number, sentenceIndex: number) => void): () => void;
}

export type ScrubberMode = 'idle' | 'reading' | 'catching-up' | 'warping' | 'seeking';
export type ScrubberCacheMode = 'document' | 'single-sentence';

export interface ScrubberVisualState {
  /** Global word index currently being spoken (`-1` when idle). */
  playheadWordIndex: number;
  /** Global word index cursor is pulling toward (`-1` when caught up/idle). */
  targetWordIndex: number;
  /** Active sentence index (`-1` when idle). */
  sentenceIndex: number;
  /** Effective speed multiplier (negative during backward forward-grain warp). */
  rate: number;
  /** Current scrubbing behavior state. */
  mode: ScrubberMode;
  /** True while audio is actively playing. */
  playing: boolean;
  /** Live synthesis latency (ms) from trigger to audio onset for the active sentence. */
  latencyMs?: number;
  /** Monotonic counter incremented each time a fresh live synthesis lands. */
  synthSeq?: number;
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
  /** Total speakable sentences in the current document. */
  totalSentences: number;
}

export interface PrewarmProgress {
  done: number;
  total: number;
  ready: boolean;
  totalComputeMs: number;
}

export interface VeloxScrubberOptions {
  /** Base natural reading speed (`0.45..4.50`, default `1.0`). */
  baseRate?: number;
  /** Enable elastic WSOLA catch-up & continuous hyper-warp on hover/drag (default `true`). */
  elasticCatchUp?: boolean;
  /**
   * Caching strategy:
   * - `'document'` (default): silently pre-warms & caches all sentences into one continuous document timeline.
   * - `'single-sentence'`: authentic on-demand synthesis of one sentence at a time with zero pre-warming
   *   and zero cross-sentence caching; stages new sentences seamlessly while current audio plays.
   */
  cacheMode?: ScrubberCacheMode;
  /** Automatically pre-warm the whole passage in `'document'` mode (default `true`). */
  prewarm?: boolean;
  /** Maximum forward audio lead (ms) handled via elastic catch-up in legacy single-clip mode (default `1150`). */
  elasticMaxLeadMs?: number;
  /** Maximum relative elastic speed-up multiplier in legacy single-clip mode (default `1.85`). */
  maxElasticMultiplier?: number;
  /** Equal-power crossfade duration (ms) for snaps & landings (default `16`). */
  crossfadeMs?: number;
  /** Pointer word-crossing interval (ms) for dwell gating in legacy single-clip mode (default `65`). */
  fastSweepThresholdMs?: number;
  /** Settle debounce (ms) in legacy single-clip mode (default `45`). */
  fastSweepDwellMs?: number;
  /** Micro-tail syllable finish window (ms) in legacy single-clip mode (default `50`). */
  microTailFinishMs?: number;
  /** LRU cache capacity in sentences (default `64`). */
  maxCachedSentences?: number;
  /** Deterministic PRNG seed. Defaults to `DEFAULT_SEED`. */
  seed?: number;
  /** BCP-47 locale passed to `Intl.Segmenter`. Defaults to `'en'`. */
  locale?: string;
  /** Visual state updates (~30 Hz reading, ~60 Hz warping, plus instant updates on scrub actions). */
  onState?: (state: ScrubberVisualState) => void;
  /** Synthesis & cache telemetry updates. */
  onMetrics?: (metrics: ScrubberMetrics) => void;
  /** Background whole-document pre-warming progress updates. */
  onPrewarm?: (progress: PrewarmProgress) => void;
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
 * Refine each word's `seekSample` against the actual 24 kHz waveform so seeks and warp
 * landings hit the trailing edge of inter-word silence (or lowest-RMS phonetic valley),
 * keeping initial plosives and fricatives (`p/t/k/sh/s/f`) intact with zero spillover.
 */
export function refineSeekOnsets(pcm: Float32Array, mapped: MappedWordTiming[]): void {
  const n = mapped.length;
  if (n === 0 || pcm.length < 256) return;

  const STEP = 96; // 4 ms scan stride at 24 kHz
  const SILENCE_RMS = 0.012; // ~-38 dBFS

  {
    const anchor = Math.min(pcm.length - 1, mapped[0].startSample);
    let speechStart = anchor;
    for (let s = anchor; s >= 0; s -= STEP) {
      if (frameRms(pcm, s) >= SILENCE_RMS) {
        speechStart = s;
      } else if (s < anchor - 384) {
        break;
      }
    }
    mapped[0].seekSample = Math.max(0, speechStart - PRE_ROLL_SAMPLES);
  }

  for (let i = 1; i < n; i++) {
    const prev = mapped[i - 1];
    const cur = mapped[i];
    const boundary = Math.min(prev.endSample, cur.startSample);
    const winStart = Math.max(prev.startSample + 240, boundary - 960);
    const winEnd = Math.min(Math.max(cur.endSample - 240, cur.startSample), cur.startSample + 576);

    if (winEnd <= winStart) {
      cur.seekSample = Math.max(0, cur.startSample - PRE_ROLL_SAMPLES);
      continue;
    }

    let minRms = Infinity;
    let minPos = cur.startSample;
    let lastSilentPos = -1;

    for (let s = winStart; s <= winEnd; s += STEP) {
      const rms = frameRms(pcm, s);
      if (rms < SILENCE_RMS) {
        lastSilentPos = s;
      }
      const distPenalty = 1 + 0.12 * (Math.abs(s - cur.startSample) / 1000);
      const weighted = rms * distPenalty;
      if (weighted < minRms) {
        minRms = weighted;
        minPos = s;
      }
    }

    if (lastSilentPos >= 0) {
      cur.seekSample = Math.max(winStart, lastSilentPos - Math.round(PRE_ROLL_SAMPLES * 0.5));
    } else {
      cur.seekSample = Math.max(0, minPos);
    }
  }
}

/**
 * Compute smooth elastic catch-up playback rate for a given forward lead in ms.
 */
export function computeElasticRate(
  baseRate: number,
  leadMs: number,
  maxElasticMultiplier = 1.85,
): number {
  if (leadMs <= 20) return baseRate;
  const boost = Math.min(maxElasticMultiplier - 1, (leadMs / 1000) * 0.92);
  const multiplier = Math.max(1.12, 1 + boost);
  return Math.min(Math.max(2.4, baseRate * maxElasticMultiplier), baseRate * multiplier);
}

/**
 * Unified lossless-feeling speech scrubber.
 *
 * When backed by `VeloxAudioPlayer` (timeline-capable):
 * - Pre-warms the whole passage silently in the background (~180 ms total at 300x RT)
 * - Feeds all sentences into one continuous AudioWorklet document timeline
 * - Glides elastically (1.14x..2.5x WSOLA) for 1..4 words ahead and hyper-warps across
 *   multi-line, backward, or first-to-last-word leaps in <=210 ms with forward-oriented
 *   pitch-intact voice glimpses and crisp equal-power onset landing!
 */
export class VeloxScrubber {
  private synth: StreamingSynthesizer;
  private readonly player: ScrubPlayerTarget;
  private readonly useTimeline: boolean;
  private readonly cacheMode: ScrubberCacheMode;
  private readonly prewarmEnabled: boolean;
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
  private readonly onPrewarm?: (progress: PrewarmProgress) => void;

  private baseRate: number;
  private elasticCatchUp: boolean;

  private doc: SegmentedDocument = {
    segments: [],
    words: [],
    sentences: [],
    wordToSentence: new Int32Array(0),
  };

  private readonly cache = new Map<number, CachedSentence>();
  private readonly streamingTimings = new Map<number, MappedWordTiming[]>();

  // Unified timeline tracking
  private timelineId = 0;
  private syncedTimelineId = 0;
  private readonly syncedSentences = new Set<number>();
  private prewarmComputeMs = 0;
  private lastXRealtime = 0;

  // Authentic single-sentence on-demand tracking
  private liveSentenceIdx = -1;
  private liveTimings: MappedWordTiming[] = [];
  private inFlightSentenceIdx = -1;
  private inFlightTargetWord = -1;
  private inFlightTriggerMs = 0;
  private lastLatencyMs = 0;
  private synthSeq = 0;

  // Legacy single-clip tracking (when player lacks timeline API)
  private clipSeq = 0;
  private activeClipId = 0;
  private activeSentenceIdx = -1;
  private activeTimings: MappedWordTiming[] = [];
  private playheadSample = 0;

  // Shared live visual state
  private playheadWordIndex = -1;
  private elasticTargetWord = -1;
  private liveRate = 1.0;
  private playing = false;
  private mode: ScrubberMode = 'idle';

  // Scheduling & cancellation
  private lastPointerTime = 0;
  private pendingTimer: ReturnType<typeof setTimeout> | null = null;
  private fgAbort: AbortController | null = null;
  private prefetchAbort: AbortController | null = null;
  private prefetchSentenceIdx = -1;

  private readonly unsubPos: () => void;
  private readonly unsubEnd: () => void;
  private readonly unsubTlPos?: () => void;
  private readonly unsubTlEnd?: () => void;
  private readonly unsubTlNeed?: () => void;

  constructor(
    synth: StreamingSynthesizer,
    player: ScrubPlayerTarget,
    options: VeloxScrubberOptions = {},
  ) {
    this.synth = synth;
    this.player = player;
    this.useTimeline =
      typeof player.resetTimeline === 'function' &&
      typeof player.setTimelineSentence === 'function' &&
      typeof player.setTimelineTarget === 'function';
    this.baseRate = Math.max(0.45, Math.min(4.5, options.baseRate ?? 1.0));
    this.liveRate = this.baseRate;
    this.elasticCatchUp = options.elasticCatchUp ?? true;
    this.cacheMode = options.cacheMode ?? 'document';
    this.prewarmEnabled = this.cacheMode === 'document' && (options.prewarm ?? true);
    this.elasticMaxLeadMs = options.elasticMaxLeadMs ?? 1150;
    this.maxElasticMultiplier = options.maxElasticMultiplier ?? 1.85;
    this.crossfadeMs = options.crossfadeMs ?? 16;
    this.fastSweepThresholdMs = options.fastSweepThresholdMs ?? 65;
    this.fastSweepDwellMs = options.fastSweepDwellMs ?? 45;
    this.microTailFinishMs = options.microTailFinishMs ?? 50;
    this.maxCachedSentences = options.maxCachedSentences ?? 64;
    this.seed = options.seed ?? DEFAULT_SEED;
    this.locale = options.locale ?? 'en';
    this.onState = options.onState;
    this.onMetrics = options.onMetrics;
    this.onPrewarm = options.onPrewarm;

    this.unsubPos = this.player.onClipPosition((pos) => this.handleClipPosition(pos));
    this.unsubEnd = this.player.onClipEnded((clipId) => this.handleClipEnded(clipId));
    if (this.useTimeline) {
      this.unsubTlPos = this.player.onTimelinePosition?.((pos) => this.handleTimelinePosition(pos));
      this.unsubTlEnd = this.player.onTimelineEnded?.((id) => this.handleTimelineEnded(id));
      this.unsubTlNeed = this.player.onTimelineNeedSentence?.((id, sentIdx) =>
        this.handleTimelineNeedSentence(id, sentIdx),
      );
    }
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

  get isFullyWarmed(): boolean {
    return this.doc.sentences.length > 0 && this.cache.size >= this.doc.sentences.length;
  }

  setSynthesizer(synth: StreamingSynthesizer): void {
    this.stop();
    this.cache.clear();
    this.streamingTimings.clear();
    this.syncedSentences.clear();
    this.syncedTimelineId = 0;
    this.synth = synth;
    if (this.doc.sentences.length > 0) {
      this.timelineId++;
      this.prewarmComputeMs = 0;
      this.syncPlayer();
      if (this.useTimeline && this.prewarmEnabled) {
        this.startPrewarm(this.timelineId);
      }
    }
  }

  /**
   * Load and segment a new passage using `Intl.Segmenter` and immediately begin silent
   * whole-document pre-warming (when enabled) so multi-line & whole-document warps run at 0 ms.
   */
  setDocument(text: string): SegmentedDocument {
    this.stop();
    this.cache.clear();
    this.streamingTimings.clear();
    this.syncedSentences.clear();
    this.doc = segmentDocument(text, this.locale);
    this.timelineId++;
    this.syncedTimelineId = 0;
    this.prewarmComputeMs = 0;
    this.liveSentenceIdx = -1;
    this.liveTimings = [];
    this.inFlightSentenceIdx = -1;
    this.inFlightTargetWord = -1;

    if (this.cacheMode === 'document') {
      this.syncPlayer();
    }

    if (this.useTimeline && this.prewarmEnabled && this.doc.sentences.length > 0) {
      this.onPrewarm?.({
        done: 0,
        total: this.doc.sentences.length,
        ready: false,
        totalComputeMs: 0,
      });
      this.startPrewarm(this.timelineId);
    }
    return this.doc;
  }

  /**
   * Sync any already pre-warmed sentences into the audio player's Worklet timeline.
   * Call right after `await player.unlock()` so audio unlocked after page load gets the
   * entire pre-warmed document in <1 ms!
   */
  syncPlayer(): void {
    if (!this.useTimeline || this.cacheMode === 'single-sentence') return;
    if (this.player.isReady === false) return;
    const tlId = this.timelineId;
    if (tlId === 0 || this.doc.sentences.length === 0) return;

    if (this.syncedTimelineId !== tlId) {
      this.player.resetTimeline?.(tlId, this.doc.sentences.length, this.baseRate);
      this.syncedTimelineId = tlId;
      this.syncedSentences.clear();
    }

    for (const [sentIdx, entry] of this.cache) {
      if (!this.syncedSentences.has(sentIdx)) {
        this.syncedSentences.add(sentIdx);
        this.player.setTimelineSentence?.(tlId, sentIdx, entry.pcm, true, false);
      }
    }
  }

  setBaseRate(rate: number): void {
    this.baseRate = Math.max(0.45, Math.min(4.5, rate));
    if (this.useTimeline) {
      this.player.setTimelineBaseRate?.(this.baseRate);
      if (!this.playing) this.liveRate = this.baseRate;
      this.emitState();
      return;
    }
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
      this.scrubToWord(targetWord, { immediate: true });
    }
  }

  /**
   * Steer the speech playhead to `wordIndex`.
   *
   * - Hover / drag (`immediate: false`): smoothly accelerates via WSOLA (1..4 words ahead) or
   *   hyper-warps continuously across any multi-line, backward, or first-to-last-word leap in <=210 ms!
   * - Click / tap (`immediate: true`): instant equal-power crossfade snap directly onto word onset.
   */
  scrubToWord(
    wordIndex: number,
    options: { immediate?: boolean; now?: number } = {},
  ): void {
    if (wordIndex < 0 || wordIndex >= this.doc.words.length) return;
    const sentIdx = this.doc.wordToSentence[wordIndex];
    if (sentIdx === undefined || sentIdx < 0 || sentIdx >= this.doc.sentences.length) return;

    if (this.useTimeline) {
      if (this.cacheMode === 'single-sentence') {
        this.scrubSingleSentenceLive(sentIdx, wordIndex, Boolean(options.immediate));
        return;
      }
      this.scrubTimelineToWord(sentIdx, wordIndex, Boolean(options.immediate));
      return;
    }

    this.scrubLegacyClipToWord(sentIdx, wordIndex, options);
  }

  stop(): void {
    this.clearPendingTimer();
    this.abortSynthesis();
    this.abortPrefetch();
    if (this.useTimeline) {
      this.player.stopTimeline?.(12);
    } else {
      this.activeClipId = ++this.clipSeq;
      this.player.stopClip(12);
    }
    this.playing = false;
    this.activeSentenceIdx = -1;
    this.activeTimings = [];
    this.liveSentenceIdx = -1;
    this.liveTimings = [];
    this.inFlightSentenceIdx = -1;
    this.inFlightTargetWord = -1;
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
    this.unsubTlPos?.();
    this.unsubTlEnd?.();
    this.unsubTlNeed?.();
    this.cache.clear();
    this.streamingTimings.clear();
    this.syncedSentences.clear();
  }

  // ---- Authentic Single-Sentence Live Synthesis Path (Zero Pre-Warming, Zero Cross-Sentence Cache) ----

  private scrubSingleSentenceLive(
    sentIdx: number,
    wordIndex: number,
    immediate: boolean,
  ): void {
    // Fast path 1: Cursor moved within the 1 currently active live sentence -> instant WSOLA glide / seek!
    if (sentIdx === this.liveSentenceIdx && this.liveTimings.length > 0 && this.playing) {
      // Cancel any unrelated pending sentence switch if user returned to the active sentence
      if (this.inFlightSentenceIdx >= 0 && this.inFlightSentenceIdx !== sentIdx) {
        this.abortSynthesis();
        this.inFlightSentenceIdx = -1;
        this.inFlightTargetWord = -1;
      }
      const timing = this.findTiming(this.liveTimings, wordIndex);
      const seekSample = timing ? timing.seekSample : 0;
      const targetMode: 'glide' | 'snap' = immediate || !this.elasticCatchUp ? 'snap' : 'glide';

      if (targetMode === 'snap') {
        this.playheadWordIndex = wordIndex;
        this.elasticTargetWord = -1;
        this.mode = 'reading';
        this.liveRate = this.baseRate;
      } else {
        this.elasticTargetWord = wordIndex;
        this.mode = wordIndex === this.playheadWordIndex ? 'reading' : 'catching-up';
      }

      this.player.setTimelineTarget?.(
        this.timelineId,
        0,
        seekSample,
        targetMode,
        this.crossfadeMs,
        this.baseRate,
      );
      this.emitState();
      return;
    }

    // Fast path 2: Already synthesizing this exact sentence in-flight -> retarget cleanly without restarting!
    if (sentIdx === this.inFlightSentenceIdx && this.fgAbort !== null) {
      this.inFlightTargetWord = wordIndex;
      this.inFlightTriggerMs = nowMs();
      this.elasticTargetWord = wordIndex;
      this.emitState();
      return;
    }

    // New sentence: synthesize live on demand in the Web Worker!
    // While staging up to targetWord (~1..12 ms), the currently playing sentence keeps flowing seamlessly!
    this.abortSynthesis();

    const sentence = this.doc.sentences[sentIdx];
    const abort = new AbortController();
    this.fgAbort = abort;
    this.inFlightSentenceIdx = sentIdx;
    this.inFlightTargetWord = wordIndex;
    this.inFlightTriggerMs = nowMs();

    if (!this.playing) {
      this.playheadWordIndex = wordIndex;
      this.activeSentenceIdx = sentIdx;
      this.mode = 'seeking';
    } else {
      // Show target halo immediately while the current sentence bridges the ~1..12 ms synthesis window
      this.elasticTargetWord = wordIndex;
    }
    this.emitState();

    void this.streamSingleSentenceLive(sentence, abort);
  }

  private async streamSingleSentenceLive(
    sentence: SentenceSegment,
    abort: AbortController,
  ): Promise<void> {
    const sentIdx = sentence.sentenceIndex;
    const pcmParts: Float32Array[] = [];
    let totalSamples = 0;
    let totalComputeMs = 0;
    let ttfaMs = 0;
    let landed = false;
    let landedTlId = 0;
    let latestHostTimings: WordTiming[] = [];
    let mappedTimings: MappedWordTiming[] = [];

    try {
      for await (const chunk of this.synth.synthesizeStream(sentence.text, {
        seed: this.seed,
        signal: abort.signal,
      })) {
        if (abort.signal.aborted) return;

        totalComputeMs += chunk.computeMs;
        totalSamples += chunk.pcm.length;
        pcmParts.push(chunk.pcm.slice());
        if (chunk.ttfaMs !== undefined) ttfaMs = chunk.ttfaMs;

        if (chunk.timings && chunk.timings.length > 0) {
          latestHostTimings = chunk.timings;
          const estTotal = chunk.expectedTotalSamples ?? Math.max(totalSamples, 24000);
          mappedTimings = mapTimingsToWords(sentence, latestHostTimings, estTotal);
          if (landed && this.timelineId === landedTlId) {
            this.liveTimings = mappedTimings;
          }
        }

        if (!landed) {
          const targetWord =
            this.inFlightTargetWord >= sentence.firstWordIndex &&
            this.inFlightTargetWord <= sentence.lastWordIndex
              ? this.inFlightTargetWord
              : sentence.firstWordIndex;
          const targetTiming = this.findTiming(mappedTimings, targetWord);
          const rawSeek = targetTiming ? targetTiming.seekSample : 0;
          const targetReady = chunk.isFinal || totalSamples >= rawSeek + 640;

          if (targetReady) {
            // Refine onset against the synthesized audio prefix so plosives stay 100% crisp
            const stagedPcm = concatFloat32(pcmParts, totalSamples);
            refineSeekOnsets(stagedPcm, mappedTimings);
            const refined = this.findTiming(mappedTimings, targetWord);
            const seekSample = refined ? refined.seekSample : rawSeek;

            const latencyMs = Math.max(0.1, nowMs() - this.inFlightTriggerMs);
            landed = true;
            landedTlId = ++this.timelineId;
            this.liveSentenceIdx = sentIdx;
            this.liveTimings = mappedTimings;
            this.activeSentenceIdx = sentIdx;
            this.playheadWordIndex = targetWord;
            this.elasticTargetWord = -1;
            this.playing = true;
            this.mode = 'reading';
            this.liveRate = this.baseRate;
            this.lastLatencyMs = latencyMs;
            this.synthSeq++;

            // Equal-power crossfade cleanly from any outgoing sentence straight into this fresh sentence!
            this.player.resetTimeline?.(landedTlId, 1, this.baseRate, this.crossfadeMs);
            this.player.setTimelineSentence?.(landedTlId, 0, stagedPcm, chunk.isFinal, false);
            this.player.setTimelineTarget?.(
              landedTlId,
              0,
              seekSample,
              'snap',
              this.crossfadeMs,
              this.baseRate,
            );
            this.emitState();
            this.emitMetrics(latencyMs, 0, false);
          }
        } else if (this.timelineId === landedTlId) {
          this.player.appendTimelineSentence?.(
            landedTlId,
            0,
            chunk.pcm,
            chunk.isFinal,
            chunk.expectedTotalSamples,
            false,
          );
        }
      }

      if (abort.signal.aborted || !landed || this.timelineId !== landedTlId) return;

      // Refine full-sentence acoustic valleys once final chunk arrives (for crisp within-sentence scrubs)
      const fullPcm = concatFloat32(pcmParts, totalSamples);
      const finalTimings = mapTimingsToWords(sentence, latestHostTimings, totalSamples);
      refineSeekOnsets(fullPcm, finalTimings);
      this.liveTimings = finalTimings;

      const audioMs = (totalSamples / SAMPLE_RATE) * 1000;
      const xRealtime = totalComputeMs > 0 && audioMs > 0 ? audioMs / totalComputeMs : 0;
      this.lastXRealtime = xRealtime;
      this.emitMetrics(this.lastLatencyMs || ttfaMs, xRealtime, false);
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

  // ---- Unified Continuous Document Timeline Path ----

  private scrubTimelineToWord(sentIdx: number, wordIndex: number, immediate: boolean): void {
    this.syncPlayer();
    const tlId = this.timelineId;
    const targetMode: 'glide' | 'snap' =
      immediate || !this.elasticCatchUp || !this.playing ? 'snap' : 'glide';

    // Fast path: sentence is already pre-warmed in cache -> 0 ms direct Worklet steering!
    const cached = this.getCached(sentIdx);
    if (cached) {
      const timing = this.findTiming(cached.timings, wordIndex);
      const seekSample = timing ? timing.seekSample : 0;

      if (targetMode === 'snap') {
        this.playheadWordIndex = wordIndex;
        this.activeSentenceIdx = sentIdx;
        this.elasticTargetWord = -1;
        this.mode = 'reading';
        this.liveRate = this.baseRate;
      } else {
        this.elasticTargetWord = wordIndex;
        this.mode = wordIndex === this.playheadWordIndex ? 'reading' : 'catching-up';
      }
      this.playing = true;

      this.player.setTimelineTarget?.(
        tlId,
        sentIdx,
        seekSample,
        targetMode,
        this.crossfadeMs,
        this.baseRate,
      );
      this.emitState();
      this.emitMetrics(0, cached.xRealtime || this.lastXRealtime, true);
      return;
    }

    // Sentence not yet pre-warmed (user touched a later paragraph during first ~150 ms):
    // preempt background pre-warmer and stream this sentence immediately (<1 ms TTFA)!
    this.abortPrefetch();
    this.abortSynthesis();

    const sentence = this.doc.sentences[sentIdx];
    const abort = new AbortController();
    this.fgAbort = abort;

    this.playing = true;
    this.elasticTargetWord = targetMode === 'glide' ? wordIndex : -1;
    if (targetMode === 'snap') {
      this.playheadWordIndex = wordIndex;
      this.activeSentenceIdx = sentIdx;
    }
    this.mode = 'seeking';
    this.emitState();

    void this.streamTimelineSentence(tlId, sentence, wordIndex, targetMode, abort);
  }

  private async streamTimelineSentence(
    tlId: number,
    sentence: SentenceSegment,
    targetWordIndex: number,
    targetMode: 'glide' | 'snap',
    abort: AbortController,
  ): Promise<void> {
    const pcmParts: Float32Array[] = [];
    let totalSamples = 0;
    let totalComputeMs = 0;
    let ttfaMs = 0;
    let targeted = false;
    let latestHostTimings: WordTiming[] = [];

    try {
      for await (const chunk of this.synth.synthesizeStream(sentence.text, {
        seed: this.seed,
        signal: abort.signal,
      })) {
        if (abort.signal.aborted || this.timelineId !== tlId) return;

        totalComputeMs += chunk.computeMs;
        totalSamples += chunk.pcm.length;
        pcmParts.push(chunk.pcm.slice());

        if (chunk.ttfaMs !== undefined) ttfaMs = chunk.ttfaMs;

        if (chunk.timings && chunk.timings.length > 0) {
          latestHostTimings = chunk.timings;
          const estTotal = chunk.expectedTotalSamples ?? Math.max(totalSamples, 24000);
          this.streamingTimings.set(
            sentence.sentenceIndex,
            mapTimingsToWords(sentence, latestHostTimings, estTotal),
          );
        }

        this.syncPlayer();
        this.player.appendTimelineSentence?.(
          tlId,
          sentence.sentenceIndex,
          chunk.pcm,
          chunk.isFinal,
          chunk.expectedTotalSamples,
          false,
        );

        if (!targeted) {
          targeted = true;
          const mapped = this.streamingTimings.get(sentence.sentenceIndex) ?? [];
          const target = this.findTiming(mapped, targetWordIndex);
          const seekSample = target ? target.seekSample : 0;
          this.mode = 'reading';
          this.player.setTimelineTarget?.(
            tlId,
            sentence.sentenceIndex,
            seekSample,
            targetMode,
            this.crossfadeMs,
            this.baseRate,
          );
          this.emitState();
          this.emitMetrics(ttfaMs, 0, false);
        }
      }

      if (abort.signal.aborted || this.timelineId !== tlId || totalSamples === 0) return;

      const fullPcm = concatFloat32(pcmParts, totalSamples);
      const finalTimings = mapTimingsToWords(sentence, latestHostTimings, totalSamples);
      refineSeekOnsets(fullPcm, finalTimings);
      this.streamingTimings.delete(sentence.sentenceIndex);

      const audioMs = (totalSamples / SAMPLE_RATE) * 1000;
      const xRealtime = totalComputeMs > 0 && audioMs > 0 ? audioMs / totalComputeMs : 0;
      this.lastXRealtime = xRealtime;
      this.prewarmComputeMs += totalComputeMs;

      this.putCached({
        sentenceIndex: sentence.sentenceIndex,
        pcm: fullPcm,
        timings: finalTimings,
        totalSamples,
        xRealtime,
      });
      this.syncedSentences.add(sentence.sentenceIndex);
      this.player.setTimelineSentence?.(tlId, sentence.sentenceIndex, fullPcm, true, false);

      this.emitMetrics(ttfaMs, xRealtime, false);
      this.onPrewarm?.({
        done: this.cache.size,
        total: this.doc.sentences.length,
        ready: this.cache.size >= this.doc.sentences.length,
        totalComputeMs: this.prewarmComputeMs,
      });
    } finally {
      if (this.fgAbort === abort) {
        this.fgAbort = null;
        if (!abort.signal.aborted && this.timelineId === tlId && this.prewarmEnabled) {
          this.startPrewarm(tlId);
        }
      }
    }
  }

  private startPrewarm(tlId: number, prioritySentence = -1): void {
    if (!this.useTimeline || !this.prewarmEnabled) return;
    if (this.timelineId !== tlId || this.fgAbort !== null) return;
    if (this.cache.size >= this.doc.sentences.length) return;
    if (this.prefetchAbort !== null && prioritySentence < 0) return;

    if (prioritySentence >= 0) {
      this.abortPrefetch();
    }

    const abort = new AbortController();
    this.prefetchAbort = abort;

    void (async () => {
      try {
        while (!abort.signal.aborted && this.timelineId === tlId && this.fgAbort === null) {
          let nextIdx = -1;
          if (
            prioritySentence >= 0 &&
            prioritySentence < this.doc.sentences.length &&
            !this.cache.has(prioritySentence)
          ) {
            nextIdx = prioritySentence;
            prioritySentence = -1;
          } else {
            for (let i = 0; i < this.doc.sentences.length; i++) {
              if (!this.cache.has(i)) {
                nextIdx = i;
                break;
              }
            }
          }
          if (nextIdx < 0) break;

          this.prefetchSentenceIdx = nextIdx;
          const sentence = this.doc.sentences[nextIdx];
          const pcmParts: Float32Array[] = [];
          let totalSamples = 0;
          let totalComputeMs = 0;
          let latestHostTimings: WordTiming[] = [];

          for await (const chunk of this.synth.synthesizeStream(sentence.text, {
            seed: this.seed,
            signal: abort.signal,
          })) {
            if (abort.signal.aborted || this.timelineId !== tlId) return;
            totalComputeMs += chunk.computeMs;
            totalSamples += chunk.pcm.length;
            pcmParts.push(chunk.pcm.slice());
            if (chunk.timings && chunk.timings.length > 0) {
              latestHostTimings = chunk.timings;
            }
          }

          if (abort.signal.aborted || this.timelineId !== tlId || totalSamples === 0) return;

          const fullPcm = concatFloat32(pcmParts, totalSamples);
          const mapped = mapTimingsToWords(sentence, latestHostTimings, totalSamples);
          refineSeekOnsets(fullPcm, mapped);
          const audioMs = (totalSamples / SAMPLE_RATE) * 1000;
          const xRealtime = totalComputeMs > 0 && audioMs > 0 ? audioMs / totalComputeMs : 0;
          this.lastXRealtime = xRealtime;
          this.prewarmComputeMs += totalComputeMs;

          this.putCached({
            sentenceIndex: nextIdx,
            pcm: fullPcm,
            timings: mapped,
            totalSamples,
            xRealtime,
          });

          if (this.player.isReady !== false) {
            this.syncPlayer();
          }

          this.onPrewarm?.({
            done: this.cache.size,
            total: this.doc.sentences.length,
            ready: this.cache.size >= this.doc.sentences.length,
            totalComputeMs: this.prewarmComputeMs,
          });
        }
      } catch {
        // Silent background pre-warm errors are retried on demand
      } finally {
        if (this.prefetchAbort === abort) {
          this.prefetchAbort = null;
          this.prefetchSentenceIdx = -1;
        }
      }
    })();
  }

  private handleTimelinePosition(pos: TimelinePosition): void {
    if (pos.timelineId !== this.timelineId || !this.playing) return;

    this.playheadSample = pos.localSample;
    this.liveRate = pos.rate;

    if (this.cacheMode === 'single-sentence') {
      this.activeSentenceIdx = this.liveSentenceIdx;
      const wordIdx = this.findWordAtSample(this.liveTimings, pos.localSample);
      if (wordIdx >= 0) this.playheadWordIndex = wordIdx;
    } else {
      this.activeSentenceIdx = pos.sentenceIndex;
      const timings =
        this.cache.get(pos.sentenceIndex)?.timings ??
        this.streamingTimings.get(pos.sentenceIndex) ??
        [];
      const wordIdx = this.findWordAtSample(timings, pos.localSample);
      if (wordIdx >= 0) {
        this.playheadWordIndex = wordIdx;
      }
    }

    if (pos.warping) {
      this.mode = 'warping';
    } else if (pos.chasing) {
      this.mode = 'catching-up';
    } else {
      this.mode = 'reading';
      if (this.inFlightSentenceIdx < 0) {
        this.elasticTargetWord = -1;
      }
    }

    this.emitState();
  }

  private handleTimelineEnded(tlId: number): void {
    if (tlId !== this.timelineId || !this.playing) return;

    // In single-sentence live mode, seamlessly synthesize the next sentence on demand (~1 ms TTFA!)
    if (this.cacheMode === 'single-sentence') {
      const nextSentIdx = this.liveSentenceIdx + 1;
      if (nextSentIdx >= 0 && nextSentIdx < this.doc.sentences.length) {
        const nextSent = this.doc.sentences[nextSentIdx];
        this.scrubSingleSentenceLive(nextSentIdx, nextSent.firstWordIndex, true);
        return;
      }
    }

    this.playing = false;
    this.mode = 'idle';
    this.elasticTargetWord = -1;
    this.liveRate = this.baseRate;
    this.emitState();
  }

  private handleTimelineNeedSentence(tlId: number, sentenceIndex: number): void {
    if (tlId !== this.timelineId) return;
    if (this.cache.has(sentenceIndex) || this.fgAbort !== null) return;
    this.startPrewarm(tlId, sentenceIndex);
  }

  // ---- Legacy Single-Clip Fallback Path (for minimal custom ScrubPlayerTargets) ----

  private scrubLegacyClipToWord(
    sentIdx: number,
    wordIndex: number,
    options: { immediate?: boolean; now?: number },
  ): void {
    const immediate = Boolean(options.immediate);
    const now = options.now ?? nowMs();
    const dt = this.lastPointerTime > 0 ? now - this.lastPointerTime : 999;
    this.lastPointerTime = now;

    if (
      !immediate &&
      this.playing &&
      sentIdx === this.activeSentenceIdx &&
      this.activeTimings.length > 0
    ) {
      if (wordIndex === this.playheadWordIndex) {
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
          this.clearPendingTimer();
          this.elasticTargetWord = wordIndex;
          const nextRate = computeElasticRate(this.baseRate, leadMs, this.maxElasticMultiplier);
          this.player.setPlaybackRate(nextRate);
          this.liveRate = nextRate;
          this.mode = 'catching-up';
          this.emitState();
          return;
        }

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
    if (!immediate && this.playing && dt < this.fastSweepThresholdMs) {
      this.scheduleJump(sentIdx, wordIndex, this.fastSweepDwellMs);
      return;
    }

    this.clearPendingTimer();
    this.executeLegacyJump(sentIdx, wordIndex);
  }

  private executeLegacyJump(sentenceIdx: number, wordIndex: number): void {
    const sentence = this.doc.sentences[sentenceIdx];
    if (!sentence) return;

    if (
      sentenceIdx === this.activeSentenceIdx &&
      this.activeTimings.length > 0 &&
      this.activeClipId > 0
    ) {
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
      this.maybeLegacyPrefetch(sentenceIdx + 1);
      return;
    }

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

    void this.streamLegacySentence(clipId, sentence, wordIndex, abort);
  }

  private async streamLegacySentence(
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
        if (chunk.ttfaMs !== undefined) ttfaMs = chunk.ttfaMs;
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
          this.maybeLegacyPrefetch(sentence.sentenceIndex + 1);
        }
      }
    }
  }

  private maybeLegacyPrefetch(sentenceIdx: number): void {
    if (sentenceIdx < 0 || sentenceIdx >= this.doc.sentences.length) return;
    if (this.cache.has(sentenceIdx) || this.fgAbort !== null) return;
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
          if (chunk.timings && chunk.timings.length > 0) latestHostTimings = chunk.timings;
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
        // Ignore prefetch error
      } finally {
        if (this.prefetchAbort === abort) {
          this.prefetchAbort = null;
          this.prefetchSentenceIdx = -1;
        }
      }
    })();
  }

  private handleClipPosition(pos: ClipPosition): void {
    if (this.useTimeline || pos.clipId !== this.activeClipId || !this.playing) return;
    this.playheadSample = pos.sample;
    this.liveRate = pos.rate;

    const wordIdx = this.findWordAtSample(this.activeTimings, pos.sample);
    if (wordIdx >= 0) this.playheadWordIndex = wordIdx;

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
    if (this.useTimeline || clipId !== this.activeClipId || !this.playing) return;
    const nextSentenceIdx = this.activeSentenceIdx + 1;
    if (nextSentenceIdx < this.doc.sentences.length) {
      const nextSentence = this.doc.sentences[nextSentenceIdx];
      this.executeLegacyJump(nextSentenceIdx, nextSentence.firstWordIndex);
      return;
    }
    this.playing = false;
    this.mode = 'idle';
    this.elasticTargetWord = -1;
    this.liveRate = this.baseRate;
    this.emitState();
  }

  // ---- Shared Helpers ----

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
      this.executeLegacyJump(sentenceIdx, wordIndex);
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

  private findTiming(
    timings: readonly MappedWordTiming[],
    wordIndex: number,
  ): MappedWordTiming | null {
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
      ...(this.cacheMode === 'single-sentence' && this.synthSeq > 0
        ? { latencyMs: this.lastLatencyMs, synthSeq: this.synthSeq }
        : {}),
    });
  }

  private emitMetrics(ttfaMs: number, xRealtime: number, cached: boolean): void {
    this.onMetrics?.({
      ttfaMs,
      xRealtime,
      cached,
      cachedSentences: this.cache.size,
      totalSentences: this.doc.sentences.length,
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
