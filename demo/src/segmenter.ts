// SPDX-License-Identifier: Apache-2.0
// Demo App: Intl.Segmenter word, sentence, and phrase utilities for real-time text scrubbing

export interface WordSegment {
  /** Exact substring from source text. */
  segment: string;
  /** UTF-16 start offset in source text. */
  index: number;
  /** UTF-16 end offset in source text. */
  end: number;
  /** Whether `Intl.Segmenter` classifies this token as a word. */
  isWordLike: boolean;
  /** Zero-based index among word-like tokens (`-1` for whitespace/punctuation). */
  wordIndex: number;
}

export interface SentenceSegment {
  /** Zero-based index among speakable sentences in the document. */
  sentenceIndex: number;
  /** Trimmed sentence text ready for full-context synthesis. */
  text: string;
  /** UTF-16 start offset of `text` in the full document. */
  charStart: number;
  /** UTF-16 end offset (exclusive) of `text` in the full document. */
  charEnd: number;
  /** First global `wordIndex` contained in this sentence. */
  firstWordIndex: number;
  /** Last global `wordIndex` (inclusive) contained in this sentence. */
  lastWordIndex: number;
  /** Word-like `WordSegment`s belonging to this sentence in order. */
  words: WordSegment[];
}

const CLAUSE_BREAK_RE = /[.!?;:\n]/;

export interface SegmentedDocument {
  /** All word and non-word segments preserving the exact original text. */
  segments: WordSegment[];
  /** Only word-like segments indexed by `wordIndex`. */
  words: WordSegment[];
  /** Speakable sentences produced by `Intl.Segmenter` (`granularity: 'sentence'`). */
  sentences: SentenceSegment[];
  /** Lookup table mapping global `wordIndex` -> `sentenceIndex`. */
  wordToSentence: Int32Array;
}

/**
 * Segment text into exact substrings preserving whitespace and punctuation using
 * `Intl.Segmenter` (`granularity: 'word'`), with a clean regex fallback if unavailable.
 */
export function segmentWords(text: string, locale = 'en'): WordSegment[] {
  const out: WordSegment[] = [];
  let wordIndex = 0;

  if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function') {
    const segmenter = new Intl.Segmenter(locale, { granularity: 'word' });
    for (const part of segmenter.segment(text)) {
      const isWordLike = Boolean(part.isWordLike);
      out.push({
        segment: part.segment,
        index: part.index,
        end: part.index + part.segment.length,
        isWordLike,
        wordIndex: isWordLike ? wordIndex++ : -1,
      });
    }
    return out;
  }

  // Fallback for non-standard runtimes without Intl.Segmenter
  const re = /([\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*|[^\p{L}\p{N}]+)/gu;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    const seg = m[0];
    const isWordLike = /[\p{L}\p{N}]/u.test(seg);
    out.push({
      segment: seg,
      index: m.index,
      end: m.index + seg.length,
      isWordLike,
      wordIndex: isWordLike ? wordIndex++ : -1,
    });
  }
  return out;
}

function rawSentenceSpans(text: string, locale: string): Array<{ start: number; end: number }> {
  const spans: Array<{ start: number; end: number }> = [];

  if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function') {
    const seg = new Intl.Segmenter(locale, { granularity: 'sentence' });
    for (const part of seg.segment(text)) {
      const base = part.index;
      // Split paragraphs separated by blank lines even if a heading has no terminal period
      const subRe = /[^\n]+(?:\n(?!\n)[^\n]*)*/g;
      let m: RegExpExecArray | null;
      while ((m = subRe.exec(part.segment)) !== null) {
        spans.push({ start: base + m.index, end: base + m.index + m[0].length });
      }
    }
    return spans;
  }

  // Fallback sentence splitter
  const re = /[^.!?\n]+(?:[.!?]+(?=\s|$)|(?=\n|$))/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    spans.push({ start: m.index, end: m.index + m[0].length });
  }
  return spans;
}

/**
 * Segment a document into linked `Intl.Segmenter` words and sentences for lossless
 * sentence-context scrubbing.
 */
export function segmentDocument(text: string, locale = 'en'): SegmentedDocument {
  const segments = segmentWords(text, locale);
  const words: WordSegment[] = [];
  for (const s of segments) {
    if (s.isWordLike) words.push(s);
  }

  const wordToSentence = new Int32Array(words.length).fill(-1);
  const sentences: SentenceSegment[] = [];
  const rawSpans = rawSentenceSpans(text, locale);

  let wordCursor = 0;
  for (const raw of rawSpans) {
    // Trim surrounding whitespace to obtain exact synthesis offsets
    let sStart = raw.start;
    let sEnd = raw.end;
    while (sStart < sEnd && /\s/.test(text[sStart])) sStart++;
    while (sEnd > sStart && /\s/.test(text[sEnd - 1])) sEnd--;
    if (sEnd <= sStart) continue;

    while (wordCursor < words.length && words[wordCursor].end <= sStart) {
      wordCursor++;
    }
    const sentWords: WordSegment[] = [];
    let scan = wordCursor;
    while (scan < words.length && words[scan].index < sEnd) {
      sentWords.push(words[scan]);
      scan++;
    }
    if (sentWords.length === 0) continue;

    const sentenceIndex = sentences.length;
    for (const w of sentWords) {
      wordToSentence[w.wordIndex] = sentenceIndex;
    }

    sentences.push({
      sentenceIndex,
      text: text.slice(sStart, sEnd),
      charStart: sStart,
      charEnd: sEnd,
      firstWordIndex: sentWords[0].wordIndex,
      lastWordIndex: sentWords[sentWords.length - 1].wordIndex,
      words: sentWords,
    });
    wordCursor = scan;
  }

  // Ensure any stray word not caught by a sentence span is attached to nearest sentence
  if (sentences.length > 0) {
    for (let i = 0; i < wordToSentence.length; i++) {
      if (wordToSentence[i] < 0) {
        wordToSentence[i] = i > 0 && wordToSentence[i - 1] >= 0 ? wordToSentence[i - 1] : 0;
      }
    }
  }

  return { segments, words, sentences, wordToSentence };
}

/**
 * Segment text into speakable sentences with exact word index ranges.
 */
export function segmentSentences(text: string, locale = 'en'): SentenceSegment[] {
  return segmentDocument(text, locale).sentences;
}

/**
 * Extract a natural phrase starting from `startWordIndex`, continuing through the
 * current clause/sentence boundary (up to `maxWords` words).
 */
export function extractPhraseWindow(
  segments: readonly WordSegment[],
  startWordIndex: number,
  maxWords = 18,
): { text: string; wordIndices: number[] } {
  const startSegIdx = segments.findIndex((s) => s.wordIndex === startWordIndex);
  if (startSegIdx < 0) return { text: '', wordIndices: [] };

  let text = '';
  const wordIndices: number[] = [];

  for (let i = startSegIdx; i < segments.length; i++) {
    const seg = segments[i];
    if (seg.isWordLike) {
      if (wordIndices.length >= maxWords) break;
      wordIndices.push(seg.wordIndex);
      text += seg.segment;
      if (wordIndices.length >= maxWords) {
        // Attach immediately following sentence-ending punctuation if present, then stop cleanly
        const next = segments[i + 1];
        if (next && !next.isWordLike && /[.!?]/.test(next.segment)) {
          const punct = next.segment.trim();
          if (punct) text += punct[0];
        }
        break;
      }
    } else {
      text += seg.segment;
      if (wordIndices.length > 0 && CLAUSE_BREAK_RE.test(seg.segment)) {
        break;
      }
    }
  }

  return { text: text.trim(), wordIndices };
}

/**
 * Extract a single word (plus any immediately trailing sentence/clause punctuation
 * for natural prosody) at `wordIndex`.
 */
export function extractSingleWord(
  segments: readonly WordSegment[],
  wordIndex: number,
): string {
  const idx = segments.findIndex((s) => s.wordIndex === wordIndex);
  if (idx < 0) return '';
  let text = segments[idx].segment;
  const next = segments[idx + 1];
  if (next && !next.isWordLike) {
    const punct = next.segment.trim();
    if (punct && /^[.!?,;:]+$/.test(punct)) {
      text += punct[0];
    }
  }
  return text;
}
