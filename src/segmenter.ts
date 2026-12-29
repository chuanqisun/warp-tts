// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Intl.Segmenter word & phrase utilities for real-time text scrubbing

import type { WordSegment } from './types.js';

const CLAUSE_BREAK_RE = /[.!?;:\n]/;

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
