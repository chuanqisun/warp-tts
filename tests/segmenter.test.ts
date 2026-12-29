// SPDX-License-Identifier: Apache-2.0
// Demo App: Intl.Segmenter Word and Phrase Extraction Tests

import { describe, expect, it } from 'vitest';
import { extractPhraseWindow, extractSingleWord, segmentWords } from '../demo/src/segmenter.ts';

describe('Intl.Segmenter word scrubbing helpers', () => {
  const sample =
    "Don't stop now! Real-time WebAssembly speech—scrubbed word by word—feels instantaneous.";

  it('round-trips source text losslessly and assigns contiguous word indices', () => {
    const segs = segmentWords(sample, 'en');
    expect(segs.map((s) => s.segment).join('')).toBe(sample);

    const words = segs.filter((s) => s.isWordLike);
    expect(words.map((w) => w.segment)).toEqual([
      "Don't",
      'stop',
      'now',
      'Real',
      'time',
      'WebAssembly',
      'speech',
      'scrubbed',
      'word',
      'by',
      'word',
      'feels',
      'instantaneous',
    ]);
    expect(words.map((w) => w.wordIndex)).toEqual(words.map((_, i) => i));
  });

  it('extractSingleWord preserves immediately trailing sentence punctuation', () => {
    const segs = segmentWords(sample, 'en');
    expect(extractSingleWord(segs, 0)).toBe("Don't");
    expect(extractSingleWord(segs, 2)).toBe('now!');
    expect(extractSingleWord(segs, 12)).toBe('instantaneous.');
    expect(extractSingleWord(segs, 999)).toBe('');
  });

  it('extractPhraseWindow stops at sentence boundaries and respects maxWords', () => {
    const segs = segmentWords(sample, 'en');

    const firstClause = extractPhraseWindow(segs, 0, 12);
    expect(firstClause.text).toBe("Don't stop now!");
    expect(firstClause.wordIndices).toEqual([0, 1, 2]);

    const secondBounded = extractPhraseWindow(segs, 3, 4);
    expect(secondBounded.wordIndices).toEqual([3, 4, 5, 6]);
    expect(secondBounded.text).toBe('Real-time WebAssembly speech');

    const tail = extractPhraseWindow(segs, 11, 10);
    expect(tail.text).toBe('feels instantaneous.');
    expect(tail.wordIndices).toEqual([11, 12]);
  });
});
