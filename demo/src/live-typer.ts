// SPDX-License-Identifier: Apache-2.0
// Demo App: Live Type-to-Speak Controller
//
// Triggers strictly on caret-local word-boundary insertions (Space, Enter, or pasted phrases),
// never re-speaks later lines or individual keystrokes during mid-document edits, terminates
// live synthesis with punctuation + forward-anchored tail trimming to eliminate vocoder tail
// artifacts, and keeps the floating focus highlight pill synchronized with every spoken word.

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

export interface TextEditDiff {
  prefixLen: number;
  suffixLen: number;
  inserted: string;
  deleted: string;
}

export interface QueuedWordBatch {
  sentenceIndex: number;
  /** Exact text passed to the synthesizer (always punctuated for clean vocoder termination). */
  synthText: string;
  /** Character start of `synthText` (excluding any appended virtual comma) in `doc`. */
  sliceStartChar: number;
  /** Context + newly committed words aligned to `synthText`. */
  ctxWords: WordSegment[];
  /** Offset into `ctxWords` where newly committed words begin. */
  newOffset: number;
  /** Trailing punctuation actually present in the user's text (e.g. '.', '?', ','). */
  userPunct: string;
  /** Timestamp when the boundary keystroke happened (for live latency readout). */
  triggerMs: number;
}

const MAX_LIVE_SLOTS = 512;
const FADE_IN_SAMPLES = Math.round(SAMPLE_RATE * 0.004); // 4 ms click-free onset
const FADE_OUT_SAMPLES = Math.round(SAMPLE_RATE * 0.014); // 14 ms smooth tail decay
// > winSize (640 samples) of pure zero padding guarantees AudioWorklet WSOLA olaPrevTail
// drains completely to 0.000 before entering silent wait, preventing any end-of-word pop.
const ZERO_DRAIN_PAD_SAMPLES = 768; // 32 ms at 24 kHz
const SILENCE_RMS = 0.008;
const SCAN_STEP = 96; // 4 ms stride at 24 kHz
const MAX_FORWARD_RELEASE_SAMPLES = Math.round(SAMPLE_RATE * 0.12); // 120 ms plosive release cap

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
 * using `caretPos` (the post-edit `selectionStart`) to disambiguate repeated characters
 * such as repeated spaces or newlines.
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

  // When caretPos is known and the insertion occurred just before caretPos, pull prefixLen
  // left if repeated characters caused the diff window to sit right of the caret.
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
 * Find the exact clean end sample for the final word in a synthesized utterance by scanning
 * FORWARD from the host CTC `wordEndSample` (never backward from `pcm.length`, which avoids
 * any late neural-vocoder tail artifacts), preserving final plosive releases, applying a smooth
 * cosine fade-out, and appending pure zero drain padding so the AudioWorklet stops click-free.
 */
export function buildCleanWordTail(
  fullPcm: Float32Array,
  startSample: number,
  wordEndSample: number,
  userPunct: string,
  fadeIn: boolean,
): Float32Array {
  const n = fullPcm.length;
  const s0 = Math.max(0, Math.min(n - 1, startSample));
  const anchorEnd = Math.max(s0 + 240, Math.min(n, wordEndSample));
  const maxScan = Math.min(n, anchorEnd + MAX_FORWARD_RELEASE_SAMPLES);

  // Follow voiced/plosive energy forward from wordEndSample until 20 ms of quiet floor
  let speechEnd = anchorEnd;
  let quietRun = 0;
  for (let s = anchorEnd; s < maxScan; s += SCAN_STEP) {
    if (frameRms(fullPcm, s) >= SILENCE_RMS) {
      speechEnd = Math.min(n, s + SCAN_STEP);
      quietRun = 0;
    } else {
      quietRun += SCAN_STEP;
      if (quietRun >= 480) break; // 20 ms of quiet confirms word release is finished
    }
  }

  // Smooth fade-out right after natural word release
  const voicedEnd = Math.min(n, Math.max(s0 + 240, speechEnd + 240));
  const voicedLen = voicedEnd - s0;
  if (voicedLen < 160) return new Float32Array(0);

  // Natural rhythmic gap after punctuated words plus guaranteed zero drain cushion
  const punctPad = /[.!?]/.test(userPunct)
    ? Math.round(SAMPLE_RATE * 0.11)
    : /[,;:]/.test(userPunct)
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
 * Live type-to-speak orchestrator built on top of `StreamingSynthesizer` and `AudioPlayer`.
 *
 * Key invariants:
 * - Typing non-whitespace letters anywhere in a multi-line document NEVER triggers speech.
 * - Moving the cursor and pressing Space/Enter on already-existing text NEVER re-speaks old words.
 * - Pressing Space (or Enter) right after typing a word speaks ONLY that newly finished word
 *   (with local same-sentence prosodic context and terminal punctuation so the vocoder produces
 *   zero trailing noise artifacts), catching up smoothly via WSOLA when typing fast.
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
  private doc: SegmentedDocument = segmentDocument('', 'en');
  /** True only while the user has actively typed/edited characters into the word at the caret. */
  private dirtyWord = false;
  private readonly pendingBatches: QueuedWordBatch[] = [];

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

  /**
   * Enter live typing mode initialized with `initialText`.
   */
  start(initialText: string): SegmentedDocument {
    this.stopAudioOnly();
    this.active = true;
    this.currentText = initialText;
    this.doc = segmentDocument(initialText, this.locale);
    this.dirtyWord = false;
    this.pendingBatches.length = 0;
    this.resetTimelineState();
    this.emitState();
    return this.doc;
  }

  /**
   * Stop speech and silence audio while staying in live typing mode.
   */
  stopSpeech(): void {
    this.stopAudioOnly();
    this.dirtyWord = false;
    this.pendingBatches.length = 0;
    this.resetTimelineState();
    this.emitState();
  }

  /**
   * Exit live typing mode completely and release playback ownership back to the scrubber.
   */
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
   * Returns the updated `SegmentedDocument` so the mirrored text wall stays in lockstep.
   */
  updateText(nextText: string, caretPos?: number): SegmentedDocument {
    const prevText = this.currentText;
    const prevDoc = this.doc;
    const nextDoc = segmentDocument(nextText, this.locale);

    this.currentText = nextText;
    this.doc = nextDoc;

    if (!this.active || nextText === prevText) {
      return nextDoc;
    }

    const diff = computeTextEdit(prevText, nextText, caretPos);
    this.remapActiveWordIndices(prevDoc, nextDoc, diff.prefixLen);

    // Pure deletion (Backspace / Delete / Cut): never trigger speech!
    if (diff.inserted.length === 0) {
      if (diff.deleted.length > 0 && !/\s/.test(diff.deleted)) {
        // User is editing characters inside a word; keep dirtyWord false until they type new chars
        // or commit a newly edited word.
      }
      if (nextDoc.words.length === 0) {
        this.stopAudioOnly();
        this.pendingBatches.length = 0;
        this.resetTimelineState();
        this.emitState();
      }
      return nextDoc;
    }

    const hasWhitespace = /\s/.test(diff.inserted);
    const hasWordChar = /[\p{L}\p{N}]/u.test(diff.inserted);

    // Typing ordinary letters/punctuation without pressing Space or Enter: NEVER speak!
    if (!hasWhitespace) {
      if (hasWordChar) {
        this.dirtyWord = true;
      }
      return nextDoc;
    }

    // Inserted text contains whitespace (Space, Enter, Tab, or multi-word paste).
    // Determine which exact words inside/immediately before this edit were just committed.
    const commitBatches = this.extractCommittedBatches(nextText, nextDoc, diff, hasWordChar);

    // If trailing characters after the last inserted whitespace contain word chars (e.g. paste
    // ending mid-word "hello wor"), mark dirtyWord=true; otherwise clear it.
    const lastWsInInserted = findLastWhitespaceIndex(diff.inserted);
    const trailingAfterWs = diff.inserted.slice(lastWsInInserted + 1);
    this.dirtyWord = /[\p{L}\p{N}]/u.test(trailingAfterWs);

    if (commitBatches.length > 0) {
      for (const batch of commitBatches) {
        this.pendingBatches.push(batch);
      }
      const lastBatch = commitBatches[commitBatches.length - 1];
      const lastWord = lastBatch.ctxWords[lastBatch.ctxWords.length - 1];
      if (lastWord) {
        this.targetWordIndex = lastWord.wordIndex;
      }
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

  // ---- Caret-Local Word Commit Extraction ----

  private extractCommittedBatches(
    text: string,
    doc: SegmentedDocument,
    diff: TextEditDiff,
    insertedHasWordChars: boolean,
  ): QueuedWordBatch[] {
    const lastWsRel = findLastWhitespaceIndex(diff.inserted);
    if (lastWsRel < 0) return [];

    const commitBoundaryChar = diff.prefixLen + lastWsRel;
    const triggerMs = nowMs();

    // Case A: Pure whitespace keystroke (Space / Enter / Tab)
    if (!insertedHasWordChars) {
      // Only speak if the user actively typed/edited the word right before this whitespace
      // AND the character immediately preceding the whitespace is not itself whitespace.
      if (!this.dirtyWord || diff.prefixLen === 0) return [];
      if (/\s/.test(text[diff.prefixLen - 1])) return [];

      // Locate the single word ending immediately before diff.prefixLen (allowing attached punct)
      const wordIdx = findWordEndingBefore(text, doc.words, diff.prefixLen);
      if (wordIdx < 0) return [];

      const batch = this.buildBatchForWordRange(text, doc, wordIdx, wordIdx, triggerMs);
      return batch ? [batch] : [];
    }

    // Case B: Pasted or IME-committed text containing both word characters and whitespace.
    // Find all words intersecting [diff.prefixLen, commitBoundaryChar] that end <= commitBoundaryChar.
    let firstIdx = -1;
    let lastIdx = -1;
    for (let i = 0; i < doc.words.length; i++) {
      const w = doc.words[i];
      if (w.end <= diff.prefixLen) continue;
      if (w.end > commitBoundaryChar) break;
      if (firstIdx < 0) firstIdx = i;
      lastIdx = i;
    }

    // Also include a word completed across the left boundary if the paste started mid-word
    // (e.g. user typed "hel" then pasted "lo world ").
    if (diff.prefixLen > 0 && !/\s/.test(text[diff.prefixLen - 1])) {
      const boundaryWord = findWordContainingOrEndingAt(doc.words, diff.prefixLen);
      if (boundaryWord >= 0 && doc.words[boundaryWord].end <= commitBoundaryChar) {
        if (firstIdx < 0 || boundaryWord < firstIdx) firstIdx = boundaryWord;
        if (lastIdx < boundaryWord) lastIdx = boundaryWord;
      }
    }

    if (firstIdx < 0 || lastIdx < firstIdx) return [];

    // Group pasted words by sentence so prosody stays natural across sentence boundaries
    const batches: QueuedWordBatch[] = [];
    let curStart = firstIdx;
    while (curStart <= lastIdx) {
      const sentIdx = doc.wordToSentence[curStart] ?? 0;
      let curEnd = curStart;
      while (curEnd + 1 <= lastIdx && (doc.wordToSentence[curEnd + 1] ?? 0) === sentIdx) {
        curEnd++;
      }
      const batch = this.buildBatchForWordRange(text, doc, curStart, curEnd, triggerMs);
      if (batch) batches.push(batch);
      curStart = curEnd + 1;
    }
    return batches;
  }

  private buildBatchForWordRange(
    text: string,
    doc: SegmentedDocument,
    startWordIdx: number,
    endWordIdx: number,
    triggerMs: number,
  ): QueuedWordBatch | null {
    const sentIdx = doc.wordToSentence[startWordIdx] ?? 0;
    const sentence = doc.sentences[sentIdx];
    if (!sentence) return null;

    const ctxStartIdx = Math.max(sentence.firstWordIndex, startWordIdx - this.contextWords);
    const firstWord = doc.words[ctxStartIdx];
    const lastWord = doc.words[endWordIdx];
    if (!firstWord || !lastWord) return null;

    const userPunct = trailingPunctuation(text, lastWord);
    const sliceStartChar = firstWord.index;
    const sliceEndChar = lastWord.end + userPunct.length;
    const rawSlice = text.slice(sliceStartChar, sliceEndChar).trim();
    if (!rawSlice) return null;

    // Always terminate live synthesis with punctuation (',' for mid-sentence words, preserving
    // user punctuation otherwise). Without terminal punctuation, the neural vocoder emits a
    // late end-of-buffer noise burst ~150 ms after the word finishes.
    const hasTerminalPunct = /[.!?,;:]$/.test(rawSlice);
    const synthText = hasTerminalPunct ? rawSlice : `${rawSlice},`;

    return {
      sentenceIndex: sentIdx,
      synthText,
      sliceStartChar,
      ctxWords: doc.words.slice(ctxStartIdx, endWordIdx + 1),
      newOffset: startWordIdx - ctxStartIdx,
      userPunct,
      triggerMs,
    };
  }

  /**
   * Keep active highlight slot word indices accurate if the user inserts or deletes text
   * earlier in the document while a later word is still finishing playback.
   */
  private remapActiveWordIndices(
    prevDoc: SegmentedDocument,
    nextDoc: SegmentedDocument,
    editCharOffset: number,
  ): void {
    const deltaWords = nextDoc.words.length - prevDoc.words.length;
    if (deltaWords === 0) return;

    let editWordIdx = prevDoc.words.length;
    for (let i = 0; i < prevDoc.words.length; i++) {
      if (prevDoc.words[i].end >= editCharOffset) {
        editWordIdx = i;
        break;
      }
    }

    const remap = (wIdx: number): number => {
      if (wIdx < 0) return -1;
      const shifted = wIdx >= editWordIdx ? wIdx + deltaWords : wIdx;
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
        const syntheticSentence = {
          sentenceIndex: batch.sentenceIndex,
          text: batch.synthText,
          charStart: batch.sliceStartChar,
          charEnd: batch.sliceStartChar + batch.synthText.length,
          firstWordIndex: batch.ctxWords[0].wordIndex,
          lastWordIndex: batch.ctxWords[batch.ctxWords.length - 1].wordIndex,
          words: batch.ctxWords,
        };

        const abort = new AbortController();
        this.synthAbort = abort;
        const pcmParts: Float32Array[] = [];
        let totalSamples = 0;
        let hostTimings: WordTiming[] = [];

        try {
          for await (const chunk of this.synth.synthesizeStream(batch.synthText, {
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

        const wordSlices: Array<{ wordIndex: number; pcm: Float32Array }> = [];
        for (let i = batch.newOffset; i < mapped.length; i++) {
          const cur = mapped[i];
          const isFirstNew = i === batch.newOffset;
          const isLast = i === mapped.length - 1;
          const s0 = Math.max(0, Math.min(totalSamples - 1, cur.seekSample));

          let slice: Float32Array;
          if (isLast) {
            // Forward-anchored clean tail with fade-out and pure zero drain cushion
            slice = buildCleanWordTail(
              fullPcm,
              s0,
              cur.endSample,
              batch.userPunct,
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

    // Account for the pure zero drain cushion at the end of the final slot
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

function findLastWhitespaceIndex(str: string): number {
  for (let i = str.length - 1; i >= 0; i--) {
    if (/\s/.test(str[i])) return i;
  }
  return -1;
}

function findWordEndingBefore(
  text: string,
  words: readonly WordSegment[],
  boundaryChar: number,
): number {
  for (let i = words.length - 1; i >= 0; i--) {
    const w = words[i];
    if (w.end > boundaryChar) continue;
    const between = text.slice(w.end, boundaryChar);
    if (/^[.!?,;:'’")\]”]*$/.test(between)) {
      return i;
    }
    break;
  }
  return -1;
}

function findWordContainingOrEndingAt(
  words: readonly WordSegment[],
  charPos: number,
): number {
  for (let i = words.length - 1; i >= 0; i--) {
    const w = words[i];
    if (w.index < charPos && w.end >= charPos) return i;
    if (w.end < charPos) break;
  }
  return -1;
}
