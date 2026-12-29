// SPDX-License-Identifier: Apache-2.0
// Demo App: Live Type-to-Speak Controller
//
// Speaks each newly committed word immediately after the user presses Space (or Enter),
// using local sentence context for natural prosody, trimming trailing silence for flow,
// engaging WSOLA elastic catch-up when typing outpaces speech, and emitting exact word
// indices compatible with the floating highlight pill UI.

import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type StreamingSynthesizer,
  type TimelinePosition,
  type WordTiming,
} from 'warp-tts';
import {
  mapTimingsToWords,
  refineSeekOnsets,
  type MappedWordTiming,
  type ScrubPlayerTarget,
  type ScrubberVisualState,
} from './scrubber.ts';
import { segmentDocument, type SegmentedDocument, type WordSegment } from './segmenter.ts';

export interface LiveTyperOptions {
  baseRate?: number;
  seed?: number;
  locale?: string;
  crossfadeMs?: number;
  /** Preceding words from the same sentence included as prosodic context (default 6). */
  contextWords?: number;
  onState?: (state: ScrubberVisualState) => void;
}

export interface CommittedWordBoundary {
  /** Number of leading `doc.words` committed (followed by whitespace). */
  committedCount: number;
  /** Full segmented document for the current input string. */
  doc: SegmentedDocument;
}

const MAX_LIVE_SLOTS = 512;
const FADE_IN_SAMPLES = Math.round(SAMPLE_RATE * 0.003); // 3 ms click-free edge
const FADE_OUT_SAMPLES = Math.round(SAMPLE_RATE * 0.005); // 5 ms click-free edge
const SILENCE_RMS = 0.012;
const SCAN_STEP = 96; // 4 ms stride at 24 kHz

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

function concatFloat32(parts: Float32Array[], totalLen: number): Float32Array {
  if (parts.length === 1 && parts[0].length === totalLen) return parts[0];
  const out = new Float32Array(totalLen);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

function applyEdgeFades(pcm: Float32Array, fadeIn: number, fadeOut: number): Float32Array {
  const n = pcm.length;
  if (n === 0) return pcm;
  const fi = Math.min(fadeIn, Math.floor(n / 3));
  for (let i = 0; i < fi; i++) {
    pcm[i] *= Math.sin((i / fi) * Math.PI * 0.5);
  }
  const fo = Math.min(fadeOut, Math.floor(n / 3));
  for (let i = 0; i < fo; i++) {
    pcm[n - 1 - i] *= Math.sin((i / fo) * Math.PI * 0.5);
  }
  return pcm;
}

/**
 * Compute how many leading words in `text` are committed (followed by at least one space,
 * tab, or newline so the user has finished typing that word).
 */
export function detectCommittedWords(text: string, locale = 'en'): CommittedWordBoundary {
  const doc = segmentDocument(text, locale);
  let committedCount = 0;
  for (let i = 0; i < doc.words.length; i++) {
    const w = doc.words[i];
    if (w.end < text.length && /\s/.test(text.slice(w.end))) {
      committedCount = i + 1;
    } else {
      break;
    }
  }
  return { committedCount, doc };
}

/**
 * Extract trailing punctuation directly attached to `word` before whitespace (e.g. `,`, `.`, `?`, `!`).
 */
function trailingPunctuation(text: string, word: WordSegment): string {
  let i = word.end;
  let out = '';
  while (i < text.length && !/\s/.test(text[i])) {
    const ch = text[i];
    if (/[.!?,;:]/.test(ch)) {
      out += ch;
      i++;
    } else {
      break;
    }
  }
  return out;
}

/**
 * Trim excess trailing silence at the end of a synthesized live word/burst while
 * preserving natural pauses for commas and sentence-ending punctuation.
 */
function trimTrailingSilence(pcm: Float32Array, trailingPunct: string): Float32Array {
  if (pcm.length <= 480) return pcm;
  let lastVoiced = pcm.length - 1;
  for (let s = pcm.length - 1; s >= 0; s -= SCAN_STEP) {
    if (frameRms(pcm, s) >= SILENCE_RMS) {
      lastVoiced = Math.min(pcm.length, s + SCAN_STEP);
      break;
    }
  }
  const padSamples = /[.!?]/.test(trailingPunct)
    ? Math.round(SAMPLE_RATE * 0.14) // 140 ms sentence cadence
    : /[,;:]/.test(trailingPunct)
      ? Math.round(SAMPLE_RATE * 0.085) // 85 ms clause pause
      : Math.round(SAMPLE_RATE * 0.03); // 30 ms crisp inter-word flow
  const end = Math.min(pcm.length, Math.max(480, lastVoiced + padSamples));
  return pcm.slice(0, end);
}

interface SlotWordMapping {
  wordIndex: number;
  sentenceIndex: number;
}

/**
 * Live type-to-speak orchestrator built on top of `StreamingSynthesizer` and `AudioPlayer`.
 *
 * Appends each newly Space-committed word onto an active Worklet timeline so:
 * - Typing slowly speaks each word within ~1-3 ms of pressing Space.
 * - Typing faster than speech smoothly accelerates via WSOLA catch-up and settles back
 *   to `baseRate` on the latest word without dropping a syllable.
 * - Playhead word highlights stay 100% synchronized with the existing floating highlight UI.
 */
export class LiveTypeSpeaker {
  private synth: StreamingSynthesizer;
  private readonly player: ScrubPlayerTarget & {
    onStateChange?: (listener: (state: { playing: boolean; bufferedMs: number }) => void) => () => void;
  };
  private readonly locale: string;
  private readonly seed: number;
  private readonly crossfadeMs: number;
  private readonly contextWords: number;
  private readonly onState?: (state: ScrubberVisualState) => void;

  private baseRate: number;
  private active = false;

  // Document & commitment tracking
  private currentText = '';
  private doc: SegmentedDocument = segmentDocument('', 'en');
  private desiredWordCount = 0;
  private synthesizedWordCount = 0;
  private committedTexts: string[] = [];

  // Timeline slot tracking
  private timelineId = 10000;
  private timelineInitialized = false;
  private nextSlot = 0;
  private readonly slotWords: SlotWordMapping[] = [];
  private readonly slotLengths: number[] = [];

  // Live playback & visual state
  private audioPlaying = false;
  private currentSlot = -1;
  private playheadWordIndex = -1;
  private targetWordIndex = -1;
  private activeSentenceIndex = -1;
  private liveRate = 1.0;
  private lastLatencyMs = 0;
  private synthSeq = 0;
  private lastTriggerMs = 0;

  // Async synthesis worker queue
  private draining = false;
  private synthAbort: AbortController | null = null;
  private idleFadeTimer: ReturnType<typeof setTimeout> | null = null;

  private readonly unsubTlPos?: () => void;
  private readonly unsubTlEnd?: () => void;
  private readonly unsubAudioState?: () => void;

  constructor(
    synth: StreamingSynthesizer,
    player: ScrubPlayerTarget & {
      onStateChange?: (listener: (state: { playing: boolean; bufferedMs: number }) => void) => () => void;
    },
    options: LiveTyperOptions = {},
  ) {
    this.synth = synth;
    this.player = player;
    this.baseRate = Math.max(0.45, Math.min(4.5, options.baseRate ?? 1.5));
    this.liveRate = this.baseRate;
    this.seed = options.seed ?? DEFAULT_SEED;
    this.locale = options.locale ?? 'en';
    this.crossfadeMs = options.crossfadeMs ?? 12;
    this.contextWords = options.contextWords ?? 6;
    this.onState = options.onState;

    this.unsubTlPos = this.player.onTimelinePosition?.((pos) => this.handleTimelinePosition(pos));
    this.unsubTlEnd = this.player.onTimelineEnded?.((id) => this.handleTimelineEnded(id));
    this.unsubAudioState = this.player.onStateChange?.((st) => this.handleAudioState(st.playing));
  }

  setSynthesizer(synth: StreamingSynthesizer): void {
    this.synth = synth;
  }

  setBaseRate(rate: number): void {
    this.baseRate = Math.max(0.45, Math.min(4.5, rate));
    if (this.active && this.timelineInitialized) {
      this.player.setTimelineBaseRate?.(this.baseRate);
      if (!this.audioPlaying) this.liveRate = this.baseRate;
      this.emitState();
    }
  }

  /**
   * Enter live typing mode initialized with `initialText`.
   * Any words already followed by whitespace in `initialText` are marked as already spoken
   * so resuming an existing draft speaks only newly typed words.
   */
  start(initialText: string): SegmentedDocument {
    this.stopAudioOnly();
    this.active = true;
    this.currentText = initialText;
    const { committedCount, doc } = detectCommittedWords(initialText, this.locale);
    this.doc = doc;
    this.desiredWordCount = committedCount;
    this.synthesizedWordCount = committedCount;
    this.committedTexts = doc.words.slice(0, committedCount).map((w) => w.segment);
    this.resetTimelineState();
    this.emitState();
    return doc;
  }

  /**
   * Stop speech and silence audio while staying in live typing mode, advancing the
   * commitment frontier to whatever is already typed so typing continues cleanly.
   */
  stopSpeech(): void {
    this.stopAudioOnly();
    const { committedCount, doc } = detectCommittedWords(this.currentText, this.locale);
    this.doc = doc;
    this.desiredWordCount = committedCount;
    this.synthesizedWordCount = committedCount;
    this.committedTexts = doc.words.slice(0, committedCount).map((w) => w.segment);
    this.resetTimelineState();
    this.emitState();
  }

  /**
   * Exit live typing mode completely and release playback ownership back to the scrubber.
   */
  deactivate(): void {
    this.stopAudioOnly();
    this.active = false;
    this.resetTimelineState();
    this.emitState();
  }

  /**
   * Process live text updates on every keystroke/paste.
   * Returns the updated `SegmentedDocument` so the mirrored text wall stays in lockstep.
   */
  updateText(text: string): SegmentedDocument {
    this.currentText = text;
    const { committedCount, doc } = detectCommittedWords(text, this.locale);
    this.doc = doc;

    if (!this.active) return doc;

    // Detect if the user edited or deleted inside previously committed words
    let commonPrefix = 0;
    const limit = Math.min(this.committedTexts.length, committedCount);
    while (
      commonPrefix < limit &&
      this.committedTexts[commonPrefix] === doc.words[commonPrefix].segment
    ) {
      commonPrefix++;
    }

    if (commonPrefix < this.committedTexts.length) {
      // User backspaced or edited an earlier committed word: align frontier cleanly
      this.committedTexts = doc.words.slice(0, commonPrefix).map((w) => w.segment);
      this.synthesizedWordCount = Math.min(this.synthesizedWordCount, commonPrefix);
      if (this.playheadWordIndex >= commonPrefix) {
        this.stopAudioOnly();
        this.resetTimelineState();
        this.emitState();
      }
    }

    this.desiredWordCount = committedCount;
    if (this.desiredWordCount > this.synthesizedWordCount) {
      this.lastTriggerMs = nowMs();
      this.targetWordIndex = this.desiredWordCount - 1;
      this.committedTexts = doc.words.slice(0, this.desiredWordCount).map((w) => w.segment);
      void this.drainQueue();
    }

    return doc;
  }

  dispose(): void {
    this.deactivate();
    this.unsubTlPos?.();
    this.unsubTlEnd?.();
    this.unsubAudioState?.();
  }

  // ---- Internal Synthesis Queue & Timeline Feeding ----

  private resetTimelineState(): void {
    this.timelineId++;
    this.timelineInitialized = false;
    this.nextSlot = 0;
    this.slotWords.length = 0;
    this.slotLengths.length = 0;
    this.currentSlot = -1;
    this.playheadWordIndex = -1;
    this.targetWordIndex = -1;
    this.activeSentenceIndex = -1;
    this.liveRate = this.baseRate;
    this.audioPlaying = false;
  }

  private stopAudioOnly(): void {
    this.clearIdleTimer();
    if (this.synthAbort) {
      this.synthAbort.abort();
      this.synthAbort = null;
      this.synth.cancel();
    }
    this.draining = false;
    if (this.timelineInitialized) {
      this.player.stopTimeline?.(10);
    }
    this.audioPlaying = false;
    this.playheadWordIndex = -1;
    this.targetWordIndex = -1;
    this.currentSlot = -1;
    this.liveRate = this.baseRate;
  }

  private clearIdleTimer(): void {
    if (this.idleFadeTimer !== null) {
      clearTimeout(this.idleFadeTimer);
      this.idleFadeTimer = null;
    }
  }

  private ensureTimelineReady(): void {
    if (this.timelineInitialized && this.nextSlot < MAX_LIVE_SLOTS - 32) return;
    this.timelineId++;
    this.timelineInitialized = true;
    this.nextSlot = 0;
    this.slotWords.length = 0;
    this.slotLengths.length = 0;
    this.currentSlot = -1;
    this.audioPlaying = false;
    this.player.resetTimeline?.(this.timelineId, MAX_LIVE_SLOTS, this.baseRate, this.crossfadeMs);
  }

  private async drainQueue(): Promise<void> {
    if (this.draining || !this.active) return;
    this.draining = true;

    try {
      while (this.active && this.synthesizedWordCount < this.desiredWordCount) {
        const startWordIdx = this.synthesizedWordCount;
        // Batch all newly committed words within the same sentence (usually 1 word on Space,
        // or a whole clause on paste/fast typing) for natural prosody in a single WASM call!
        const startSentIdx = this.doc.wordToSentence[startWordIdx] ?? 0;
        let endWordIdx = startWordIdx;
        while (
          endWordIdx + 1 < this.desiredWordCount &&
          this.doc.wordToSentence[endWordIdx + 1] === startSentIdx
        ) {
          endWordIdx++;
        }

        const sentence = this.doc.sentences[startSentIdx];
        if (!sentence) {
          this.synthesizedWordCount = endWordIdx + 1;
          continue;
        }

        // Build local prosodic context slice from earlier words in the same sentence
        const ctxStartIdx = Math.max(sentence.firstWordIndex, startWordIdx - this.contextWords);
        const firstWord = this.doc.words[ctxStartIdx];
        const lastWord = this.doc.words[endWordIdx];
        if (!firstWord || !lastWord) {
          this.synthesizedWordCount = endWordIdx + 1;
          continue;
        }

        const trailPunct = trailingPunctuation(this.currentText, lastWord);
        const sliceStartChar = firstWord.index;
        const sliceEndChar = lastWord.end + trailPunct.length;
        const synthText = this.currentText.slice(sliceStartChar, sliceEndChar).trim();

        // Advance cursor before await so concurrent keystrokes extend desiredWordCount cleanly
        this.synthesizedWordCount = endWordIdx + 1;
        if (!synthText) continue;

        const ctxWords = this.doc.words.slice(ctxStartIdx, endWordIdx + 1);
        const syntheticSentence = {
          sentenceIndex: startSentIdx,
          text: synthText,
          charStart: sliceStartChar,
          charEnd: sliceStartChar + synthText.length,
          firstWordIndex: ctxStartIdx,
          lastWordIndex: endWordIdx,
          words: ctxWords,
        };

        const abort = new AbortController();
        this.synthAbort = abort;
        const t0 = this.lastTriggerMs > 0 ? this.lastTriggerMs : nowMs();
        const pcmParts: Float32Array[] = [];
        let totalSamples = 0;
        let hostTimings: WordTiming[] = [];

        try {
          for await (const chunk of this.synth.synthesizeStream(synthText, {
            seed: this.seed,
            signal: abort.signal,
          })) {
            if (abort.signal.aborted || !this.active) return;
            if (chunk.pcm.length > 0) {
              pcmParts.push(chunk.pcm.slice());
              totalSamples += chunk.pcm.length;
            }
            if (chunk.timings && chunk.timings.length > 0) {
              hostTimings = chunk.timings;
            }
          }
        } catch {
          if (abort.signal.aborted || !this.active) return;
          continue;
        } finally {
          if (this.synthAbort === abort) this.synthAbort = null;
        }

        if (!this.active || totalSamples === 0) continue;

        const fullPcm = concatFloat32(pcmParts, totalSamples);
        const mapped: MappedWordTiming[] = mapTimingsToWords(
          syntheticSentence,
          hostTimings,
          totalSamples,
        );
        refineSeekOnsets(fullPcm, mapped);

        // Extract per-word slices strictly for the NEWLY committed words [startWordIdx..endWordIdx]
        const newOffset = startWordIdx - ctxStartIdx;
        const wordSlices: Array<{ wordIndex: number; pcm: Float32Array }> = [];

        for (let i = newOffset; i < mapped.length; i++) {
          const cur = mapped[i];
          const isLast = i === mapped.length - 1;
          const s0 = Math.max(0, Math.min(totalSamples - 1, cur.seekSample));
          const s1 = isLast
            ? totalSamples
            : Math.max(s0, Math.min(totalSamples, mapped[i + 1].seekSample));
          if (s1 - s0 < 160) continue;

          let slice = fullPcm.slice(s0, s1);
          if (isLast) {
            slice = trimTrailingSilence(slice, trailPunct);
          }
          // Apply gentle micro-edge fades so appended slots join smoothly with zero clicks
          applyEdgeFades(
            slice,
            i === newOffset ? FADE_IN_SAMPLES : 0,
            isLast ? FADE_OUT_SAMPLES : 0,
          );
          if (slice.length >= 160) {
            wordSlices.push({ wordIndex: cur.wordIndex, pcm: slice });
          }
        }

        if (wordSlices.length === 0) continue;

        const latencyMs = Math.max(0.1, nowMs() - t0);
        this.lastTriggerMs = 0;
        this.lastLatencyMs = latencyMs;
        this.synthSeq++;

        this.enqueueWordSlices(wordSlices, startSentIdx);
      }
    } finally {
      this.draining = false;
      if (this.active && this.synthesizedWordCount < this.desiredWordCount) {
        void this.drainQueue();
      }
    }
  }

  private enqueueWordSlices(
    wordSlices: Array<{ wordIndex: number; pcm: Float32Array }>,
    sentenceIndex: number,
  ): void {
    this.clearIdleTimer();
    this.ensureTimelineReady();

    const firstNewSlot = this.nextSlot;
    for (const item of wordSlices) {
      const slot = this.nextSlot++;
      this.slotWords[slot] = { wordIndex: item.wordIndex, sentenceIndex };
      this.slotLengths[slot] = item.pcm.length;
      this.player.setTimelineSentence?.(this.timelineId, slot, item.pcm, true, false);
    }
    const lastNewSlot = this.nextSlot - 1;

    if (!this.audioPlaying) {
      // Audio was idle/drained: snap cleanly onto sample 0 of the first newly committed word
      this.audioPlaying = true;
      this.currentSlot = firstNewSlot;
      this.playheadWordIndex = wordSlices[0].wordIndex;
      this.activeSentenceIndex = sentenceIndex;
      this.liveRate = this.baseRate;
      this.player.setTimelineTarget?.(
        this.timelineId,
        firstNewSlot,
        0,
        'snap',
        this.crossfadeMs,
        this.baseRate,
      );
      this.targetWordIndex = -1;
    } else {
      // Audio is actively playing an earlier word: engage WSOLA elastic catch-up straight
      // to the onset of the latest committed word so speech catches up immediately without chopping!
      const backlog = lastNewSlot - Math.max(0, this.currentSlot);
      if (backlog >= 1) {
        this.targetWordIndex = wordSlices[wordSlices.length - 1].wordIndex;
        this.player.setTimelineTarget?.(
          this.timelineId,
          lastNewSlot,
          0,
          'glide',
          this.crossfadeMs,
          this.baseRate,
        );
      }
    }

    this.emitState();
  }

  private handleTimelinePosition(pos: TimelinePosition): void {
    if (!this.active || !this.timelineInitialized || pos.timelineId !== this.timelineId) return;
    if (!pos.playing) return;

    this.clearIdleTimer();
    this.audioPlaying = true;
    this.currentSlot = pos.sentenceIndex;
    this.liveRate = pos.rate;

    const mapping = this.slotWords[pos.sentenceIndex];
    if (mapping) {
      this.playheadWordIndex = mapping.wordIndex;
      this.activeSentenceIndex = mapping.sentenceIndex;
    }

    if (!pos.chasing) {
      this.targetWordIndex = -1;
    }

    // Detect when the playhead reaches the very tail of the last queued slot so we fade out
    // cleanly if no new word arrives (the Worklet enters silent waitingForBuffer state).
    const isLastSlot = pos.sentenceIndex >= this.nextSlot - 1;
    const slotLen = this.slotLengths[pos.sentenceIndex] ?? 0;
    if (isLastSlot && slotLen > 0 && pos.localSample >= slotLen - 320) {
      this.scheduleIdleAfterTail(140);
    }

    this.emitState();
  }

  private handleTimelineEnded(tlId: number): void {
    if (!this.active || tlId !== this.timelineId) return;
    this.markDrained();
  }

  private handleAudioState(playing: boolean): void {
    if (!this.active || !this.timelineInitialized) return;
    if (!playing && this.audioPlaying) {
      this.scheduleIdleAfterTail(90);
    }
  }

  private scheduleIdleAfterTail(delayMs: number): void {
    this.clearIdleTimer();
    this.idleFadeTimer = setTimeout(() => {
      this.idleFadeTimer = null;
      if (this.active && this.synthesizedWordCount >= this.desiredWordCount) {
        this.markDrained();
      }
    }, delayMs);
  }

  private markDrained(): void {
    this.clearIdleTimer();
    this.audioPlaying = false;
    this.playheadWordIndex = -1;
    this.targetWordIndex = -1;
    this.liveRate = this.baseRate;
    this.emitState();
  }

  private emitState(): void {
    const chasing =
      this.audioPlaying &&
      this.targetWordIndex >= 0 &&
      this.playheadWordIndex >= 0 &&
      this.targetWordIndex > this.playheadWordIndex;
    this.onState?.({
      playheadWordIndex: this.audioPlaying ? this.playheadWordIndex : -1,
      targetWordIndex: chasing ? this.targetWordIndex : -1,
      sentenceIndex: this.audioPlaying ? this.activeSentenceIndex : -1,
      rate: this.liveRate,
      mode: !this.audioPlaying ? 'idle' : chasing ? 'catching-up' : 'reading',
      playing: this.audioPlaying,
      latencyMs: this.lastLatencyMs > 0 ? this.lastLatencyMs : undefined,
      synthSeq: this.synthSeq,
    });
  }
}
