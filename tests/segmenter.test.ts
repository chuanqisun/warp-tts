// SPDX-License-Identifier: Apache-2.0
// Demo App: Intl.Segmenter word and sentence segmentation tests

import { describe, expect, it } from 'vitest';
import { segmentDocument, segmentWords } from '../demo/src/segmenter.ts';

describe('Intl.Segmenter word and sentence segmentation', () => {
  const sample =
    "Don't stop now! Real-time WebAssembly speech, scrubbed word by word, feels instantaneous.";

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

  it('segments multi-paragraph documents into linked sentence ranges and word lookup tables', () => {
    const doc = segmentDocument('First sentence here.\n\nSecond paragraph starts. And ends!');
    expect(doc.sentences.length).toBe(3);
    expect(doc.sentences.map((s) => s.text)).toEqual([
      'First sentence here.',
      'Second paragraph starts.',
      'And ends!',
    ]);
    expect(doc.wordToSentence.length).toBe(doc.words.length);
    for (const s of doc.sentences) {
      for (let w = s.firstWordIndex; w <= s.lastWordIndex; w++) {
        expect(doc.wordToSentence[w]).toBe(s.sentenceIndex);
      }
    }
  });
});
