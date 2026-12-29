// SPDX-License-Identifier: Apache-2.0
// Demo App: Live Type-to-Speak Controller
//
// Triggers strictly on caret-local word boundaries (Space, Enter) and live punctuation/symbols
// (e.g. `?` -> "question mark", `.` -> "period", `,` -> "comma", `@` -> "at", etc.) without
// requiring a trailing space, while keeping contractions (`don't`, `Warp's`) intact, eliminating
// vocoder tail artifacts via punctuated synthesis + zero-padded drain tails, and synchronizing
// every spoken word and symbol with the floating focus highlight pill.

import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type StreamingSynthesizer,
  type TimelinePosition,
  type WordTiming,
} from 'warp-tts';
import {
  getSpokenSymbol,
  isApostropheChar,
  isContractionApostrophe,
  isTriggerSymbolChar,
  segmentLiveTypeDocument,
  type LiveTypeDocument,
  type LiveTypeSegment,
} from './punctuation.ts';
import {
  mapTimingsToWords,
  refineSeekOnsets,
  type MappedWordTiming,
  type ScrubPlayerTarget,
  type ScrubberVisualState,
} from './scrubber.ts';

export interface LiveTyperOptions {
  baseRate?: number;
  seed?: number;
  locale?: string;
  crossfadeMs?: number;
  /** Preceding contiguous words in the same clause included as prosodic context (default 6). */
  contextWords?: number;
  onState?: (state: ScrubberVisualState) => void;
}

export interface TextEditDiff {
  prefixLen: number;
  suffixLen: number;
  inserted: string;
  deleted: string;
}

export interface QueuedWordBatch {
  kind: 'words';
  sentenceIndex: number;
  /** Exact text passed to the synthesizer (always punctuated for clean vocoder termination). */
  synthText: string;
  /** Character start of `synthText` (excluding any appended virtual comma) in `doc`. */
  sliceStartChar: number;
  /** Context + newly committed word tokens aligned to `synthText`. */
  ctxWords: LiveTypeSegment[];
  /** Offset into `ctxWords` where newly committed words begin. */
  newOffset: number;
  /** Prosodic punctuation hint (e.g. '?', '!', '.', ','). */
  prosodyPunct: string;
  /** Timestamp when the boundary keystroke happened (for live latency readout). */
  triggerMs: number;
}

export interface QueuedSymbolBatch {
  kind: 'symbol';
  sentenceIndex: number;
  /** Token `wordIndex` of the punctuation/symbol span in `#text-wall` so it highlights live. */
  tokenIndex: number;
  /** Spoken name synthesized for this symbol (e.g. `"question mark"`, `"period"`). */
  spokenName: string;
  /** Timestamp when the symbol keystroke happened. */
  triggerMs: number;
}

export type QueuedLiveBatch = QueuedWordBatch | QueuedSymbolBatch;

const MAX_LIVE_SLOTS = 512;
const FADE_IN_SAMPLES = Math.round(SAMPLE_RATE * 0.004); // 4 ms click-free onset
const FADE_OUT_SAMPLES = Math.round(SAMPLE_RATE * 0.014); // 14 ms smooth tail decay
// > winSize (640 samples) of pure zero padding guarantees AudioWorklet WSOLA olaPrevTail
// drains completely to 0.000 before entering silent wait, preventing any end-of-word pop.
const ZERO_DRAIN_PAD_SAMPLES = 768; // 32 ms at 24 kHz
const SILENCE_RMS = 0.008;
const SCAN_STEP = 96; // 4 ms stride at 24 kHz
const MAX_FORWARD_RELEASE_SAMPLES = Math.round(SAMPLE_RATE * 0.12); // 120 ms plosive release cap
const WORD_CHAR_RE = /[\p{L}\p{N}]/u;

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function frameRms(pcm: Float32Array, center: number, halfWin = 120): number {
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

/**
 * Compute the exact minimal single-region diff between `prevText` and `nextText`,
 * using `caretPos` (the post-edit `selectionStart`) to disambiguate repeated characters.
 */
export function computeTextEdit(
  prevText: string,
  nextText: string,
  caretPos?: number,
): TextEditDiff {
  const minLen = Math.min(prevText.length, nextText.length);
  const maxPrefix =
    caretPos !== undefined && caretPos >= 0
      ? Math.min(minLen, caretPos)
      : minLen;

  let prefixLen = 0;
  while (prefixLen < maxPrefix && prevText[prefixLen] === nextText[prefixLen]) {
    prefixLen++;
  }

  let suffixLen = 0;
  const maxSuffix = Math.min(prevText.length - prefixLen, nextText.length - prefixLen);
  while (
    suffixLen < maxSuffix &&
    prevText[prevText.length - 1 - suffixLen] === nextText[nextText.length - 1 - suffixLen]
  ) {
    suffixLen++;
  }

  if (caretPos !== undefined && caretPos >= 0 && caretPos <= nextText.length) {
    const diffEnd = nextText.length - suffixLen;
    if (caretPos < diffEnd && caretPos >= prefixLen) {
      const shift = diffEnd - caretPos;
      if (prefixLen >= shift) {
        prefixLen -= shift;
        suffixLen += shift;
      }
    }
  }

  return {
    prefixLen,
    suffixLen,
    inserted: nextText.slice(prefixLen, nextText.length - suffixLen),
    deleted: prevText.slice(prefixLen, prevText.length - suffixLen),
  };
}

/**
 * Find the exact clean end sample for the final word/symbol in a synthesized utterance by scanning
 * FORWARD from the host CTC `wordEndSample` (never backward from `pcm.length`, which avoids
 * late neural-vocoder tail artifacts), preserving final plosive releases, applying a smooth
 * cosine fade-out, and appending pure zero drain padding so the AudioWorklet stops click-free.
 */
export function buildCleanWordTail(
  fullPcm: Float32Array,
  startSample: number,
  wordEndSample: number,
  prosodyPunct: string,
  fadeIn: boolean,
): Float32Array {
  const n = fullPcm.length;
  const s0 = Math.max(0, Math.min(n - 1, startSample));
  const anchorEnd = Math.max(s0 + 240, Math.min(n, wordEndSample));
  const maxScan = Math.min(n, anchorEnd + MAX_FORWARD_RELEASE_SAMPLES);

  let speechEnd = anchorEnd;
  let quietRun = 0;
  for (let s = anchorEnd; s < maxScan; s += SCAN_STEP) {
    if (frameRms(fullPcm, s) >= SILENCE_RMS) {
      speechEnd = Math.min(n, s + SCAN_STEP);
      quietRun = 0;
    } else {
      quietRun += SCAN_STEP;
      if (quietRun >= 480) break;
    }
  }

  const voicedEnd = Math.min(n, Math.max(s0 + 240, speechEnd + 240));
  const voicedLen = voicedEnd - s0;
  if (voicedLen < 160) return new Float32Array(0);

  const punctPad = /[.!?]/.test(prosodyPunct)
    ? Math.round(SAMPLE_RATE * 0.06)
    : 0;
  const tailZeros = Math.max(ZERO_DRAIN_PAD_SAMPLES, punctPad + ZERO_DRAIN_PAD_SAMPLES);

  const out = new Float32Array(voicedLen + tailZeros);
  out.set(fullPcm.subarray(s0, voicedEnd), 0);

  if (fadeIn) {
    const fi = Math.min(FADE_IN_SAMPLES, Math.floor(voicedLen / 3));
    for (let i = 0; i < fi; i++) {
      out[i] *= Math.sin((i / fi) * Math.PI * 0.5);
    }
  }

  const fo = Math.min(FADE_OUT_SAMPLES, Math.floor(voicedLen / 3));
  for (let i = 0; i < fo; i++) {
    out[voicedLen - 1 - i] *= Math.sin((i / fo) * Math.PI * 0.5);
  }

  return out;
}

interface SlotWordMapping {
  wordIndex: number;
  sentenceIndex: number;
}

/**
 * Live type-to-speak orchestrator built strictly inside the demo app on top of
 * `StreamingSynthesizer` and `AudioPlayer`.
 *
 * Key invariants:
 * - Typing letters anywhere in a multi-line document NEVER triggers speech.
 * - Pressing Space or Enter after editing a word speaks ONLY that newly completed word.
 * - Typing any punctuation mark or basic symbol (`.`, `?`, `!`, `,`, `:`, `;`, `-`, `_`,
 *   `/`, `@`, `#`, `$`, `%`, `&`, `*`, `+`, `=`, brackets, quotes, etc.) commits any
 *   preceding freshly typed word AND immediately speaks the symbol's English name
 *   (e.g. `"question mark"`, `"period"`) without waiting for Space.
 * - Mid-word apostrophes (`don't`, `it's`, `Warp's`) stay silent so contractions flow naturally.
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

  // Document & caret-local dirty tracking
  private currentText = '';
  private doc: LiveTypeDocument = segmentLiveTypeDocument('', 'en');
  /** True while the user has actively typed/edited characters into an uncommitted word at the caret. */
  private dirtyWord = false;
  private readonly pendingBatches: QueuedLiveBatch[] = [];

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
   * Call when the user explicitly relocates the caret via click or navigation keys so
   * pressing Enter/Space after jumping onto an existing word does not re-speak it.
   */
  notifyCursorMoved(): void {
    this.dirtyWord = false;
  }

  start(initialText: string): LiveTypeDocument {
    this.stopAudioOnly();
    this.active = true;
    this.currentText = initialText;
    this.doc = segmentLiveTypeDocument(initialText, this.locale);
    this.dirtyWord = false;
    this.pendingBatches.length = 0;
    this.resetTimelineState();
    this.emitState();
    return this.doc;
  }

  stopSpeech(): void {
    this.stopAudioOnly();
    this.dirtyWord = false;
    this.pendingBatches.length = 0;
    this.resetTimelineState();
    this.emitState();
  }

  deactivate(): void {
    this.stopAudioOnly();
    this.active = false;
    this.dirtyWord = false;
    this.pendingBatches.length = 0;
    this.resetTimelineState();
    this.emitState();
  }

  /**
   * Process a live textarea edit using the exact caret position (`selectionStart`).
   * Returns the updated `LiveTypeDocument` so `#text-wall` spans stay pixel-synchronized.
   */
  updateText(nextText: string, caretPos?: number): LiveTypeDocument {
    const prevText = this.currentText;
    const prevDoc = this.doc;
    const nextDoc = segmentLiveTypeDocument(nextText, this.locale);

    this.currentText = nextText;
    this.doc = nextDoc;

    if (!this.active || nextText === prevText) {
      return nextDoc;
    }

    const diff = computeTextEdit(prevText, nextText, caretPos);
    this.remapActiveWordIndices(prevDoc, nextDoc, diff.prefixLen);

    // Pure deletion (Backspace / Delete / Cut): never trigger speech
    if (diff.inserted.length === 0) {
      if (nextDoc.words.length === 0) {
        this.stopAudioOnly();
        this.pendingBatches.length = 0;
        this.resetTimelineState();
        this.emitState();
      }
      return nextDoc;
    }

    // Check if the inserted text contains any boundary (whitespace or triggering symbol)
    const lastBoundaryRel = findLastTriggerIndex(nextText, diff.prefixLen, diff.inserted);

    if (lastBoundaryRel < 0) {
      // Pure word characters or word-internal contraction apostrophe (e.g. `don'`) -> stay silent!
      if (WORD_CHAR_RE.test(diff.inserted)) {
        this.dirtyWord = true;
      }
      return nextDoc;
    }

    const commitBatches = this.extractCommittedBatches(nextText, nextDoc, diff, lastBoundaryRel);

    // Track whether uncommitted word characters remain after the last boundary inside this edit
    const trailingAfterBoundary = diff.inserted.slice(lastBoundaryRel + 1);
    this.dirtyWord = WORD_CHAR_RE.test(trailingAfterBoundary);

    if (commitBatches.length > 0) {
      for (const batch of commitBatches) {
        this.pendingBatches.push(batch);
      }
      const lastBatch = commitBatches[commitBatches.length - 1];
      this.targetWordIndex =
        lastBatch.kind === 'symbol'
          ? lastBatch.tokenIndex
          : lastBatch.ctxWords[lastBatch.ctxWords.length - 1].wordIndex;
      void this.drainQueue();
    }

    return nextDoc;
  }

  dispose(): void {
    this.deactivate();
    this.unsubTlPos?.();
    this.unsubTlEnd?.();
    this.unsubAudioState?.();
  }

  // ---- Caret-Local Word & Punctuation Commit Extraction ----

  private extractCommittedBatches(
    text: string,
    doc: LiveTypeDocument,
    diff: TextEditDiff,
    lastBoundaryRel: number,
  ): QueuedLiveBatch[] {
    const triggerMs = nowMs();
    const boundaryEndAbs = diff.prefixLen + lastBoundaryRel + 1;

    // Collect every token that was newly committed by this edit:
    // 1. If dirtyWord was true before this edit, include the word ending right at diff.prefixLen
    //    (plus any held trailing closing apostrophe right before Space, e.g. `'hello' `).
    // 2. Include every token inside [diff.prefixLen, boundaryEndAbs) that finishes at or before
    //    a whitespace/symbol boundary (or IS a triggering symbol itself).
    const committedTokens: LiveTypeSegment[] = [];
    const seen = new Set<number>();

    const pushToken = (tok: LiveTypeSegment) => {
      if (seen.has(tok.wordIndex)) return;
      seen.add(tok.wordIndex);
      committedTokens.push(tok);
    };

    const insertedStartsWithBoundary = isBoundaryAt(text, diff.prefixLen);
    if (this.dirtyWord && diff.prefixLen > 0) {
      // Check if a closing single quote sits immediately before the newly inserted whitespace
      // (e.g. user typed `'hello'` -> held `'`, then pressed Space -> `'hello' `).
      const prevTok = findTokenEndingAt(doc.words, diff.prefixLen);
      if (
        prevTok &&
        prevTok.isSymbol &&
        isApostropheChar(prevTok.segment) &&
        insertedStartsWithBoundary
      ) {
        const wordBeforeQuote = doc.words[prevTok.wordIndex - 1];
        if (wordBeforeQuote && !wordBeforeQuote.isSymbol && wordBeforeQuote.end === prevTok.index) {
          pushToken(wordBeforeQuote);
        }
        pushToken(prevTok);
      } else if (insertedStartsWithBoundary) {
        // Word completed immediately by Space, Enter, or a triggering symbol (`this?`, `world.`)
        const wordTok = findTokenEndingAt(doc.words, diff.prefixLen);
        if (wordTok && !wordTok.isSymbol) {
          pushToken(wordTok);
        }
      } else {
        // Paste started mid-word (`hel` + `lo world `)
        const spanning = findTokenCovering(doc.words, diff.prefixLen);
        if (spanning && !spanning.isSymbol && spanning.end <= boundaryEndAbs) {
          pushToken(spanning);
        }
      }
    }

    // Add all newly inserted words and symbols up through boundaryEndAbs
    for (let i = 0; i < doc.words.length; i++) {
      const tok = doc.words[i];
      if (tok.end <= diff.prefixLen) continue;
      if (tok.index >= boundaryEndAbs) break;
      if (tok.end > boundaryEndAbs) break;
      // Only include a word token if it is actually closed by whitespace or a symbol <= boundaryEndAbs
      if (!tok.isSymbol && tok.end === boundaryEndAbs) continue;
      pushToken(tok);
    }

    if (committedTokens.length === 0) return [];

    // Group contiguous word runs into natural prosodic batches, emitting each symbol as its own
    // crisp spoken-name batch so highlights glide from word -> symbol cleanly.
    const batches: QueuedLiveBatch[] = [];
    let i = 0;
    while (i < committedTokens.length) {
      const tok = committedTokens[i];
      if (tok.isSymbol) {
        const spokenName = tok.spokenText ?? getSpokenSymbol(tok.segment);
        if (spokenName) {
          batches.push({
            kind: 'symbol',
            sentenceIndex: doc.wordToSentence[tok.wordIndex] ?? 0,
            tokenIndex: tok.wordIndex,
            spokenName,
            triggerMs,
          });
        }
        i++;
        continue;
      }

      // Contiguous run of plain words within the same sentence (separated only by spaces)
      const startRun = i;
      const sentIdx = doc.wordToSentence[tok.wordIndex] ?? 0;
      let endRun = i;
      while (
        endRun + 1 < committedTokens.length &&
        !committedTokens[endRun + 1].isSymbol &&
        (doc.wordToSentence[committedTokens[endRun + 1].wordIndex] ?? 0) === sentIdx &&
        committedTokens[endRun + 1].wordIndex === committedTokens[endRun].wordIndex + 1
      ) {
        endRun++;
      }

      // Peek whether the immediately following token in the document is `?` or `!` so the word
      // gets natural rising question / exclamation inflection right before saying "question mark"!
      const lastWordTok = committedTokens[endRun];
      const nextDocTok = doc.words[lastWordTok.wordIndex + 1];
      const prosodyPunct =
        nextDocTok &&
        nextDocTok.isSymbol &&
        nextDocTok.index === lastWordTok.end &&
        /[?!]/.test(nextDocTok.segment)
          ? nextDocTok.segment
          : ',';

      const batch = this.buildWordBatch(
        text,
        doc,
        committedTokens[startRun].wordIndex,
        lastWordTok.wordIndex,
        prosodyPunct,
        triggerMs,
      );
      if (batch) batches.push(batch);
      i = endRun + 1;
    }

    return batches;
  }

  private buildWordBatch(
    text: string,
    doc: LiveTypeDocument,
    startWordIdx: number,
    endWordIdx: number,
    prosodyPunct: string,
    triggerMs: number,
  ): QueuedWordBatch | null {
    const sentIdx = doc.wordToSentence[startWordIdx] ?? 0;

    // Gather up to `contextWords` immediately preceding plain words in the same space-separated
    // clause (stopping at any punctuation/symbol or newline so `world.trade` never glues across `.`).
    let ctxStartIdx = startWordIdx;
    let steps = 0;
    while (ctxStartIdx > 0 && steps < this.contextWords) {
      const prev = doc.words[ctxStartIdx - 1];
      const cur = doc.words[ctxStartIdx];
      if (!prev || prev.isSymbol) break;
      if ((doc.wordToSentence[prev.wordIndex] ?? 0) !== sentIdx) break;
      const gap = text.slice(prev.end, cur.index);
      if (gap.includes('\n')) break;
      ctxStartIdx--;
      steps++;
    }

    const firstWord = doc.words[ctxStartIdx];
    const lastWord = doc.words[endWordIdx];
    if (!firstWord || !lastWord) return null;

    const rawSlice = text.slice(firstWord.index, lastWord.end).trim();
    if (!rawSlice) return null;

    const synthText = `${rawSlice}${prosodyPunct}`;
    return {
      kind: 'words',
      sentenceIndex: sentIdx,
      synthText,
      sliceStartChar: firstWord.index,
      ctxWords: doc.words.slice(ctxStartIdx, endWordIdx + 1),
      newOffset: startWordIdx - ctxStartIdx,
      prosodyPunct,
      triggerMs,
    };
  }

  /**
   * Keep active highlight slot token indices accurate when edits shift token positions earlier
   * in the document while a word or symbol is still finishing playback.
   */
  private remapActiveWordIndices(
    prevDoc: LiveTypeDocument,
    nextDoc: LiveTypeDocument,
    editCharOffset: number,
  ): void {
    const deltaTokens = nextDoc.words.length - prevDoc.words.length;
    if (deltaTokens === 0) return;

    let editTokenIdx = prevDoc.words.length;
    for (let i = 0; i < prevDoc.words.length; i++) {
      if (prevDoc.words[i].end >= editCharOffset) {
        editTokenIdx = i;
        break;
      }
    }

    const remap = (idx: number): number => {
      if (idx < 0) return -1;
      const shifted = idx >= editTokenIdx ? idx + deltaTokens : idx;
      return shifted >= 0 && shifted < nextDoc.words.length ? shifted : -1;
    };

    for (let s = 0; s < this.slotWords.length; s++) {
      const m = this.slotWords[s];
      if (!m) continue;
      const nextIdx = remap(m.wordIndex);
      m.wordIndex = nextIdx;
      if (nextIdx >= 0) {
        m.sentenceIndex = nextDoc.wordToSentence[nextIdx] ?? m.sentenceIndex;
      }
    }

    this.playheadWordIndex = remap(this.playheadWordIndex);
    this.targetWordIndex = remap(this.targetWordIndex);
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
      while (this.active && this.pendingBatches.length > 0) {
        const batch = this.pendingBatches.shift()!;
        const synthText = batch.kind === 'symbol' ? `${batch.spokenName},` : batch.synthText;

        const abort = new AbortController();
        this.synthAbort = abort;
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
        const wordSlices: Array<{ wordIndex: number; pcm: Float32Array }> = [];

        if (batch.kind === 'symbol') {
          // Speak the full symbol name (e.g. "question mark", "period") as one clean highlightable slot
          const firstStart = hostTimings.length > 0 ? hostTimings[0].startSample : 0;
          const lastEnd =
            hostTimings.length > 0
              ? hostTimings[hostTimings.length - 1].endSample
              : totalSamples;
          // Scan slightly back from firstStart for crisp consonant onset
          let s0 = Math.max(0, firstStart - Math.round(SAMPLE_RATE * 0.01));
          for (let s = firstStart; s >= 0; s -= SCAN_STEP) {
            if (frameRms(fullPcm, s) >= SILENCE_RMS) {
              s0 = Math.max(0, s - Math.round(SAMPLE_RATE * 0.008));
            } else if (s < firstStart - 384) {
              break;
            }
          }
          const slice = buildCleanWordTail(fullPcm, s0, lastEnd, ',', true);
          if (slice.length >= 160) {
            wordSlices.push({ wordIndex: batch.tokenIndex, pcm: slice });
          }
        } else {
          const syntheticSentence = {
            sentenceIndex: batch.sentenceIndex,
            text: batch.synthText,
            charStart: batch.sliceStartChar,
            charEnd: batch.sliceStartChar + batch.synthText.length,
            firstWordIndex: batch.ctxWords[0].wordIndex,
            lastWordIndex: batch.ctxWords[batch.ctxWords.length - 1].wordIndex,
            words: batch.ctxWords,
          };
          const mapped: MappedWordTiming[] = mapTimingsToWords(
            syntheticSentence,
            hostTimings,
            totalSamples,
          );
          refineSeekOnsets(fullPcm, mapped);

          for (let i = batch.newOffset; i < mapped.length; i++) {
            const cur = mapped[i];
            const isFirstNew = i === batch.newOffset;
            const isLast = i === mapped.length - 1;
            const s0 = Math.max(0, Math.min(totalSamples - 1, cur.seekSample));

            let slice: Float32Array;
            if (isLast) {
              slice = buildCleanWordTail(
                fullPcm,
                s0,
                cur.endSample,
                batch.prosodyPunct,
                isFirstNew,
              );
            } else {
              const s1 = Math.max(s0, Math.min(totalSamples, mapped[i + 1].seekSample));
              if (s1 - s0 < 160) continue;
              slice = fullPcm.slice(s0, s1);
              if (isFirstNew) {
                const fi = Math.min(FADE_IN_SAMPLES, Math.floor(slice.length / 3));
                for (let k = 0; k < fi; k++) {
                  slice[k] *= Math.sin((k / fi) * Math.PI * 0.5);
                }
              }
            }

            if (slice.length >= 160) {
              wordSlices.push({ wordIndex: cur.wordIndex, pcm: slice });
            }
          }
        }

        if (wordSlices.length === 0) continue;

        this.lastLatencyMs = Math.max(0.1, nowMs() - batch.triggerMs);
        this.synthSeq++;
        this.enqueueWordSlices(wordSlices, batch.sentenceIndex);
      }
    } finally {
      this.draining = false;
      if (this.active && this.pendingBatches.length > 0) {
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
    if (mapping && mapping.wordIndex >= 0) {
      this.playheadWordIndex = mapping.wordIndex;
      this.activeSentenceIndex = mapping.sentenceIndex;
    }

    if (!pos.chasing) {
      this.targetWordIndex = -1;
    }

    const isLastSlot = pos.sentenceIndex >= this.nextSlot - 1;
    const slotLen = this.slotLengths[pos.sentenceIndex] ?? 0;
    if (isLastSlot && slotLen > 0 && pos.localSample >= slotLen - ZERO_DRAIN_PAD_SAMPLES) {
      this.scheduleIdleAfterTail(90);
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
      this.scheduleIdleAfterTail(60);
    }
  }

  private scheduleIdleAfterTail(delayMs: number): void {
    this.clearIdleTimer();
    this.idleFadeTimer = setTimeout(() => {
      this.idleFadeTimer = null;
      if (this.active && this.pendingBatches.length === 0) {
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
      this.targetWordIndex !== this.playheadWordIndex;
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

function isBoundaryAt(text: string, absIndex: number): boolean {
  const ch = text[absIndex];
  if (!ch) return false;
  if (/\s/.test(ch)) return true;
  if (!isTriggerSymbolChar(ch)) return false;
  if (isApostropheChar(ch) && isContractionApostrophe(text, absIndex, true)) return false;
  return true;
}

function findLastTriggerIndex(text: string, prefixLen: number, inserted: string): number {
  for (let i = inserted.length - 1; i >= 0; i--) {
    if (isBoundaryAt(text, prefixLen + i)) return i;
  }
  return -1;
}

function findTokenEndingAt(
  tokens: readonly LiveTypeSegment[],
  endChar: number,
): LiveTypeSegment | null {
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i].end === endChar) return tokens[i];
    if (tokens[i].end < endChar) break;
  }
  return null;
}

function findTokenCovering(
  tokens: readonly LiveTypeSegment[],
  charPos: number,
): LiveTypeSegment | null {
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i].index < charPos && tokens[i].end >= charPos) return tokens[i];
    if (tokens[i].end < charPos) break;
  }
  return null;
}
