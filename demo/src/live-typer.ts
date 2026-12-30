// SPDX-License-Identifier: Apache-2.0
// Demo App: Live Manual-Entry Controller built cleanly atop SpeechSynthesizer + AudioPlayer

import { DEFAULT_SEED, SAMPLE_RATE, type SpeechSynthesizer, type WordTiming } from 'warp-tts/engine';
import type { AudioPlayer, AudioTimeline, TimelinePosition } from 'warp-tts/player';
import {
  ZERO_DRAIN_PAD_SAMPLES,
  buildCleanWordTail,
  concatFloat32,
  frameRms,
  mapTimingsToWords,
  nowMs,
  refineSeekOnsets,
} from './alignment.ts';
import {
  getSpokenSymbol,
  isApostropheChar,
  isContractionApostrophe,
  isTriggerSymbolChar,
  segmentLiveTypeDocument,
  type LiveTypeDocument,
  type LiveTypeSegment,
} from './punctuation.ts';
import type { ScrubberVisualState } from './scrubber.ts';

export { buildCleanWordTail } from './alignment.ts';

export interface LiveTyperOptions {
  baseRate?: number;
  seed?: number;
  locale?: string;
  crossfadeMs?: number;
  contextWords?: number;
  onState?: (state: ScrubberVisualState) => void;
}

export interface TextEditDiff {
  prefixLen: number;
  suffixLen: number;
  inserted: string;
  deleted: string;
}

interface QueuedWordBatch {
  kind: 'words';
  sentenceIndex: number;
  synthText: string;
  sliceStartChar: number;
  ctxWords: LiveTypeSegment[];
  newOffset: number;
  prosodyPunct: string;
  triggerMs: number;
}

interface QueuedSymbolBatch {
  kind: 'symbol';
  sentenceIndex: number;
  tokenIndex: number;
  spokenName: string;
  triggerMs: number;
}

type QueuedLiveBatch = QueuedWordBatch | QueuedSymbolBatch;

export type LiveTypeHost = Pick<AudioPlayer, 'createTimeline' | 'onStateChange'>;

const MAX_LIVE_SLOTS = 512;
const FADE_IN_SAMPLES = Math.round(SAMPLE_RATE * 0.004);
const SILENCE_RMS = 0.008;
const SCAN_STEP = 96;
const WORD_CHAR_RE = /[\p{L}\p{N}]/u;

/**
 * Compute the minimal single-region diff between `prevText` and `nextText`,
 * using `caretPos` (`selectionStart`) to disambiguate repeated characters.
 */
export function computeTextEdit(prevText: string, nextText: string, caretPos?: number): TextEditDiff {
  const minLen = Math.min(prevText.length, nextText.length);
  const maxPrefix = caretPos !== undefined && caretPos >= 0 ? Math.min(minLen, caretPos) : minLen;

  let prefixLen = 0;
  while (prefixLen < maxPrefix && prevText[prefixLen] === nextText[prefixLen]) prefixLen++;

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
 * Caret-local live typing orchestrator built atop `SpeechSynthesizer` and `AudioTimeline`.
 * Speaks newly committed words on Space/Enter and speaks punctuation/symbols immediately
 * without Space, keeping contractions intact and ending every slice with clean zero padding.
 */
export class LiveTypeSpeaker {
  private synth: SpeechSynthesizer;
  private readonly host: LiveTypeHost;
  private readonly locale: string;
  private readonly seed: number;
  private readonly crossfadeMs: number;
  private readonly contextWords: number;
  private readonly onState?: (state: ScrubberVisualState) => void;

  private baseRate: number;
  private active = false;
  private currentText = '';
  private doc: LiveTypeDocument = segmentLiveTypeDocument('', 'en');
  private dirtyWord = false;
  private readonly pendingBatches: QueuedLiveBatch[] = [];

  private timeline: AudioTimeline | null = null;
  private nextSlot = 0;
  private readonly slotWords: Array<{ wordIndex: number; sentenceIndex: number }> = [];
  private readonly slotLengths: number[] = [];

  private audioPlaying = false;
  private currentSlot = -1;
  private playheadWordIndex = -1;
  private targetWordIndex = -1;
  private activeSentenceIndex = -1;
  private liveRate: number;
  private lastLatencyMs = 0;
  private synthSeq = 0;

  private draining = false;
  private synthAbort: AbortController | null = null;
  private idleFadeTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly unsubAudioState: () => void;

  constructor(synth: SpeechSynthesizer, host: LiveTypeHost, options: LiveTyperOptions = {}) {
    this.synth = synth;
    this.host = host;
    this.baseRate = Math.max(0.45, Math.min(4.5, options.baseRate ?? 1.5));
    this.liveRate = this.baseRate;
    this.seed = options.seed ?? DEFAULT_SEED;
    this.locale = options.locale ?? 'en';
    this.crossfadeMs = options.crossfadeMs ?? 12;
    this.contextWords = options.contextWords ?? 6;
    this.onState = options.onState;

    this.unsubAudioState = this.host.onStateChange((st) => {
      if (this.active && this.timeline && !st.playing && this.audioPlaying) {
        this.scheduleIdleAfterTail(60);
      }
    });
  }

  setSynthesizer(synth: SpeechSynthesizer): void {
    this.synth = synth;
  }

  setBaseRate(rate: number): void {
    this.baseRate = Math.max(0.45, Math.min(4.5, rate));
    if (this.active && this.timeline) {
      this.timeline.setRate(this.baseRate);
      if (!this.audioPlaying) this.liveRate = this.baseRate;
      this.emitState();
    }
  }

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

  updateText(nextText: string, caretPos?: number): LiveTypeDocument {
    const prevText = this.currentText;
    const prevDoc = this.doc;
    const nextDoc = segmentLiveTypeDocument(nextText, this.locale);

    this.currentText = nextText;
    this.doc = nextDoc;
    if (!this.active || nextText === prevText) return nextDoc;

    const diff = computeTextEdit(prevText, nextText, caretPos);
    this.remapActiveWordIndices(prevDoc, nextDoc, diff.prefixLen);

    if (diff.inserted.length === 0) {
      if (nextDoc.words.length === 0) {
        this.stopAudioOnly();
        this.pendingBatches.length = 0;
        this.resetTimelineState();
        this.emitState();
      }
      return nextDoc;
    }

    const lastBoundaryRel = findLastTriggerIndex(nextText, diff.prefixLen, diff.inserted);
    if (lastBoundaryRel < 0) {
      if (WORD_CHAR_RE.test(diff.inserted)) this.dirtyWord = true;
      return nextDoc;
    }

    const commitBatches = this.extractCommittedBatches(nextText, nextDoc, diff, lastBoundaryRel);
    this.dirtyWord = WORD_CHAR_RE.test(diff.inserted.slice(lastBoundaryRel + 1));

    if (commitBatches.length > 0) {
      this.pendingBatches.push(...commitBatches);
      const last = commitBatches[commitBatches.length - 1];
      this.targetWordIndex =
        last.kind === 'symbol' ? last.tokenIndex : last.ctxWords[last.ctxWords.length - 1].wordIndex;
      void this.drainQueue();
    }
    return nextDoc;
  }

  dispose(): void {
    this.deactivate();
    this.unsubAudioState();
  }

  private extractCommittedBatches(
    text: string,
    doc: LiveTypeDocument,
    diff: TextEditDiff,
    lastBoundaryRel: number,
  ): QueuedLiveBatch[] {
    const triggerMs = nowMs();
    const boundaryEndAbs = diff.prefixLen + lastBoundaryRel + 1;
    const committedTokens: LiveTypeSegment[] = [];
    const seen = new Set<number>();

    const pushToken = (tok: LiveTypeSegment) => {
      if (seen.has(tok.wordIndex)) return;
      seen.add(tok.wordIndex);
      committedTokens.push(tok);
    };

    const insertedStartsWithBoundary = isBoundaryAt(text, diff.prefixLen);
    if (this.dirtyWord && diff.prefixLen > 0) {
      const prevTok = findTokenEndingAt(doc.words, diff.prefixLen);
      if (prevTok && prevTok.isSymbol && isApostropheChar(prevTok.segment) && insertedStartsWithBoundary) {
        const wordBeforeQuote = doc.words[prevTok.wordIndex - 1];
        if (wordBeforeQuote && !wordBeforeQuote.isSymbol && wordBeforeQuote.end === prevTok.index) {
          pushToken(wordBeforeQuote);
        }
        pushToken(prevTok);
      } else if (insertedStartsWithBoundary) {
        if (prevTok && !prevTok.isSymbol) pushToken(prevTok);
      } else {
        const spanning = findTokenCovering(doc.words, diff.prefixLen);
        if (spanning && !spanning.isSymbol && spanning.end <= boundaryEndAbs) pushToken(spanning);
      }
    }

    for (const tok of doc.words) {
      if (tok.end <= diff.prefixLen) continue;
      if (tok.index >= boundaryEndAbs || tok.end > boundaryEndAbs) break;
      if (!tok.isSymbol && tok.end === boundaryEndAbs) continue;
      pushToken(tok);
    }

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

      const lastWordTok = committedTokens[endRun];
      const nextDocTok = doc.words[lastWordTok.wordIndex + 1];
      const prosodyPunct =
        nextDocTok && nextDocTok.isSymbol && nextDocTok.index === lastWordTok.end && /[?!]/.test(nextDocTok.segment)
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
    let ctxStartIdx = startWordIdx;
    for (let steps = 0; ctxStartIdx > 0 && steps < this.contextWords; steps++) {
      const prev = doc.words[ctxStartIdx - 1];
      const cur = doc.words[ctxStartIdx];
      if (!prev || prev.isSymbol) break;
      if ((doc.wordToSentence[prev.wordIndex] ?? 0) !== sentIdx) break;
      if (text.slice(prev.end, cur.index).includes('\n')) break;
      ctxStartIdx--;
    }

    const firstWord = doc.words[ctxStartIdx];
    const lastWord = doc.words[endWordIdx];
    if (!firstWord || !lastWord) return null;
    const rawSlice = text.slice(firstWord.index, lastWord.end).trim();
    if (!rawSlice) return null;

    return {
      kind: 'words',
      sentenceIndex: sentIdx,
      synthText: `${rawSlice}${prosodyPunct}`,
      sliceStartChar: firstWord.index,
      ctxWords: doc.words.slice(ctxStartIdx, endWordIdx + 1),
      newOffset: startWordIdx - ctxStartIdx,
      prosodyPunct,
      triggerMs,
    };
  }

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

    for (const m of this.slotWords) {
      if (!m) continue;
      m.wordIndex = remap(m.wordIndex);
      if (m.wordIndex >= 0) m.sentenceIndex = nextDoc.wordToSentence[m.wordIndex] ?? m.sentenceIndex;
    }
    this.playheadWordIndex = remap(this.playheadWordIndex);
    this.targetWordIndex = remap(this.targetWordIndex);
  }

  private resetTimelineState(): void {
    this.timeline?.dispose();
    this.timeline = null;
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
    this.timeline?.stop(10);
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

  private ensureTimelineReady(): AudioTimeline {
    if (this.timeline && this.timeline.active && this.nextSlot < MAX_LIVE_SLOTS - 32) {
      return this.timeline;
    }
    this.timeline?.dispose();
    this.nextSlot = 0;
    this.slotWords.length = 0;
    this.slotLengths.length = 0;
    this.currentSlot = -1;
    this.audioPlaying = false;

    const tl = this.host.createTimeline({
      segments: MAX_LIVE_SLOTS,
      rate: this.baseRate,
      crossfadeMs: this.crossfadeMs,
    });
    tl.onPosition((pos) => this.handleTimelinePosition(tl, pos));
    tl.onEnded(() => {
      if (this.active && tl === this.timeline) this.markDrained();
    });
    this.timeline = tl;
    return tl;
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
            if (chunk.timings && chunk.timings.length > 0) hostTimings = chunk.timings;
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
          const firstStart = hostTimings[0]?.startSample ?? 0;
          const lastEnd = hostTimings[hostTimings.length - 1]?.endSample ?? totalSamples;
          let s0 = Math.max(0, firstStart - Math.round(SAMPLE_RATE * 0.01));
          for (let s = firstStart; s >= 0; s -= SCAN_STEP) {
            if (frameRms(fullPcm, s, 120) >= SILENCE_RMS) {
              s0 = Math.max(0, s - Math.round(SAMPLE_RATE * 0.008));
            } else if (s < firstStart - 384) {
              break;
            }
          }
          const slice = buildCleanWordTail(fullPcm, s0, lastEnd, ',', true);
          if (slice.length >= 160) wordSlices.push({ wordIndex: batch.tokenIndex, pcm: slice });
        } else {
          const mapped = mapTimingsToWords(
            {
              sentenceIndex: batch.sentenceIndex,
              text: batch.synthText,
              charStart: batch.sliceStartChar,
              charEnd: batch.sliceStartChar + batch.synthText.length,
              firstWordIndex: batch.ctxWords[0].wordIndex,
              lastWordIndex: batch.ctxWords[batch.ctxWords.length - 1].wordIndex,
              words: batch.ctxWords,
            },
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
              slice = buildCleanWordTail(fullPcm, s0, cur.endSample, batch.prosodyPunct, isFirstNew);
            } else {
              const s1 = Math.max(s0, Math.min(totalSamples, mapped[i + 1].seekSample));
              if (s1 - s0 < 160) continue;
              slice = fullPcm.slice(s0, s1);
              if (isFirstNew) {
                const fi = Math.min(FADE_IN_SAMPLES, Math.floor(slice.length / 3));
                for (let k = 0; k < fi; k++) slice[k] *= Math.sin((k / fi) * Math.PI * 0.5);
              }
            }
            if (slice.length >= 160) wordSlices.push({ wordIndex: cur.wordIndex, pcm: slice });
          }
        }

        if (wordSlices.length === 0) continue;
        this.lastLatencyMs = Math.max(0.1, nowMs() - batch.triggerMs);
        this.synthSeq++;
        this.enqueueWordSlices(wordSlices, batch.sentenceIndex);
      }
    } finally {
      this.draining = false;
      if (this.active && this.pendingBatches.length > 0) void this.drainQueue();
    }
  }

  private enqueueWordSlices(
    wordSlices: Array<{ wordIndex: number; pcm: Float32Array }>,
    sentenceIndex: number,
  ): void {
    this.clearIdleTimer();
    const tl = this.ensureTimelineReady();

    const firstNewSlot = this.nextSlot;
    for (const item of wordSlices) {
      const slot = this.nextSlot++;
      this.slotWords[slot] = { wordIndex: item.wordIndex, sentenceIndex };
      this.slotLengths[slot] = item.pcm.length;
      tl.setSegment(slot, item.pcm, { final: true });
    }
    const lastNewSlot = this.nextSlot - 1;

    if (!this.audioPlaying) {
      this.audioPlaying = true;
      this.currentSlot = firstNewSlot;
      this.playheadWordIndex = wordSlices[0].wordIndex;
      this.activeSentenceIndex = sentenceIndex;
      this.liveRate = this.baseRate;
      this.targetWordIndex = -1;
      tl.seek(firstNewSlot, 0, { crossfadeMs: this.crossfadeMs, rate: this.baseRate });
    } else if (lastNewSlot - Math.max(0, this.currentSlot) >= 1) {
      this.targetWordIndex = wordSlices[wordSlices.length - 1].wordIndex;
      tl.glideTo(lastNewSlot, 0, { crossfadeMs: this.crossfadeMs, rate: this.baseRate });
    }

    this.emitState();
  }

  private handleTimelinePosition(tl: AudioTimeline, pos: TimelinePosition): void {
    if (!this.active || tl !== this.timeline || !pos.playing) return;
    this.clearIdleTimer();
    this.audioPlaying = true;
    this.currentSlot = pos.segmentIndex;
    this.liveRate = pos.rate;

    const mapping = this.slotWords[pos.segmentIndex];
    if (mapping && mapping.wordIndex >= 0) {
      this.playheadWordIndex = mapping.wordIndex;
      this.activeSentenceIndex = mapping.sentenceIndex;
    }
    if (!pos.chasing) this.targetWordIndex = -1;

    const slotLen = this.slotLengths[pos.segmentIndex] ?? 0;
    if (pos.segmentIndex >= this.nextSlot - 1 && slotLen > 0 && pos.sample >= slotLen - ZERO_DRAIN_PAD_SAMPLES) {
      this.scheduleIdleAfterTail(90);
    }
    this.emitState();
  }

  private scheduleIdleAfterTail(delayMs: number): void {
    this.clearIdleTimer();
    this.idleFadeTimer = setTimeout(() => {
      this.idleFadeTimer = null;
      if (this.active && this.pendingBatches.length === 0) this.markDrained();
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
  return !(isApostropheChar(ch) && isContractionApostrophe(text, absIndex, true));
}

function findLastTriggerIndex(text: string, prefixLen: number, inserted: string): number {
  for (let i = inserted.length - 1; i >= 0; i--) {
    if (isBoundaryAt(text, prefixLen + i)) return i;
  }
  return -1;
}

function findTokenEndingAt(tokens: readonly LiveTypeSegment[], endChar: number): LiveTypeSegment | null {
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i].end === endChar) return tokens[i];
    if (tokens[i].end < endChar) break;
  }
  return null;
}

function findTokenCovering(tokens: readonly LiveTypeSegment[], charPos: number): LiveTypeSegment | null {
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i].index < charPos && tokens[i].end >= charPos) return tokens[i];
    if (tokens[i].end < charPos) break;
  }
  return null;
}
