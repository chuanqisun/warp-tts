// SPDX-License-Identifier: Apache-2.0
// Demo App Only: Common English punctuation and symbol spoken mappings + live-type tokenizer.
// Kept strictly inside demo/ so the core speech engine library stays pure.

import { segmentWords, type SegmentedDocument, type SentenceSegment, type WordSegment } from './segmenter.ts';

/**
 * Spoken names for common English punctuation marks and basic symbols when typed live.
 * Compound words like "back slash" and "back tick" are spaced for crisp G2P pronunciation.
 */
export const SPOKEN_PUNCTUATION: Readonly<Record<string, string>> = {
  '.': 'period',
  '?': 'question mark',
  '!': 'exclamation mark',
  ',': 'comma',
  ';': 'semicolon',
  ':': 'colon',
  '"': 'quote',
  '\u201c': 'quote',
  '\u201d': 'quote',
  "'": 'quote',
  '\u2018': 'quote',
  '\u2019': 'quote',
  '(': 'open parenthesis',
  ')': 'close parenthesis',
  '[': 'open bracket',
  ']': 'close bracket',
  '{': 'open brace',
  '}': 'close brace',
  '-': 'dash',
  '\u2013': 'en dash',
  '\u2014': 'em dash',
  '_': 'underscore',
  '/': 'slash',
  '\\': 'back slash',
  '|': 'pipe',
  '@': 'at',
  '#': 'hash',
  '$': 'dollar',
  '%': 'percent',
  '&': 'ampersand',
  '*': 'asterisk',
  '+': 'plus',
  '=': 'equals',
  '<': 'less than',
  '>': 'greater than',
  '~': 'tilde',
  '^': 'caret',
  '`': 'back tick',
  '\u2026': 'ellipsis',
  '\u20ac': 'euro',
  '\u00a3': 'pound',
  '\u00a5': 'yen',
  '\u00a9': 'copyright',
  '\u00b0': 'degrees',
};

const APOSTROPHE_RE = /^['\u2018\u2019]$/;
const WORD_CHAR_RE = /[\p{L}\p{N}]/u;
/**
 * Characters that Intl.Segmenter may glue inside a single word segment (e.g. `world.trade.center`,
 * `snake_case`, `3.14`, `host.com`) that we split into individual highlightable live-type tokens.
 */
const SPLIT_INTERNAL_RE = /([._:/\-@#%&*+=<>~^`\\|()[\]{}",;!?$€£¥©°…—–])/u;

export function isApostropheChar(ch: string): boolean {
  return APOSTROPHE_RE.test(ch);
}

/**
 * Returns true when an apostrophe at `charIndex` in `text` acts as a word-internal contraction
 * or possessive (e.g. `don't`, `it's`, `Warp's`) rather than a standalone quote trigger.
 */
export function isContractionApostrophe(
  text: string,
  charIndex: number,
  assumeTrailingContraction = false,
): boolean {
  const ch = text[charIndex];
  if (!ch || !isApostropheChar(ch)) return false;
  const prev = charIndex > 0 ? text[charIndex - 1] : '';
  const next = charIndex + 1 < text.length ? text[charIndex + 1] : '';
  if (!WORD_CHAR_RE.test(prev)) return false;
  if (WORD_CHAR_RE.test(next)) return true;
  // While actively typing right after a letter (`don'|`), hold the apostrophe in case a letter follows
  return assumeTrailingContraction && (next === '' || !/\s/.test(next));
}

export function getSpokenSymbol(ch: string): string | undefined {
  return SPOKEN_PUNCTUATION[ch];
}

export function isTriggerSymbolChar(ch: string): boolean {
  return Object.prototype.hasOwnProperty.call(SPOKEN_PUNCTUATION, ch);
}

export interface LiveTypeSegment extends WordSegment {
  /** True when this token is a spoken punctuation mark or basic symbol (e.g. `.`, `?`, `@`). */
  isSymbol: boolean;
  /** Spoken phrase when `isSymbol` is true (e.g. `"period"`, `"question mark"`). */
  spokenText?: string;
}

export interface LiveTypeDocument extends SegmentedDocument {
  segments: LiveTypeSegment[];
  words: LiveTypeSegment[];
  sentences: Array<SentenceSegment & { words: LiveTypeSegment[] }>;
}

/**
 * Tokenize `text` for live typing mode:
 * - Preserves contractions like `don't` and `Warp's` as single word tokens.
 * - Splits dot-joined and underscore-joined identifiers (`world.trade.center`, `snake_case`,
 *   `user@host.com`, `3.14`) so every word and every punctuation mark gets its own highlightable
 *   span and `wordIndex`.
 * - Marks every recognized punctuation mark and basic symbol with `isWordLike: true` and
 *   `isSymbol: true` so the existing floating highlight pill seamlessly tracks spoken symbols too.
 */
export function segmentLiveTypeDocument(text: string, locale = 'en'): LiveTypeDocument {
  const baseSegments = segmentWords(text, locale);
  const outSegments: LiveTypeSegment[] = [];
  const tokens: LiveTypeSegment[] = [];
  let tokenIndex = 0;

  const pushPart = (part: string, start: number, wordLike: boolean) => {
    if (part.length === 0) return;

    if (wordLike) {
      // Split any glued internal symbols (., _, :, /, etc.) while preserving contractions like don't
      const pieces = part.split(SPLIT_INTERNAL_RE);
      let cursor = start;
      for (const piece of pieces) {
        if (piece.length === 0) continue;
        if (piece.length === 1 && isTriggerSymbolChar(piece) && !isApostropheChar(piece)) {
          const seg: LiveTypeSegment = {
            segment: piece,
            index: cursor,
            end: cursor + 1,
            isWordLike: true,
            wordIndex: tokenIndex++,
            isSymbol: true,
            spokenText: getSpokenSymbol(piece),
          };
          outSegments.push(seg);
          tokens.push(seg);
        } else {
          // Handle trailing standalone apostrophe like `dogs' ` -> keep `dogs` + `'` separate if followed by non-letter
          const trimmedApostrophe =
            piece.length > 1 &&
            isApostropheChar(piece[piece.length - 1]) &&
            !WORD_CHAR_RE.test(text[cursor + piece.length] ?? '');
          if (trimmedApostrophe) {
            const wordPart = piece.slice(0, -1);
            const apChar = piece[piece.length - 1];
            const wSeg: LiveTypeSegment = {
              segment: wordPart,
              index: cursor,
              end: cursor + wordPart.length,
              isWordLike: true,
              wordIndex: tokenIndex++,
              isSymbol: false,
            };
            outSegments.push(wSeg);
            tokens.push(wSeg);
            const aSeg: LiveTypeSegment = {
              segment: apChar,
              index: cursor + wordPart.length,
              end: cursor + piece.length,
              isWordLike: true,
              wordIndex: tokenIndex++,
              isSymbol: true,
              spokenText: getSpokenSymbol(apChar),
            };
            outSegments.push(aSeg);
            tokens.push(aSeg);
          } else {
            const seg: LiveTypeSegment = {
              segment: piece,
              index: cursor,
              end: cursor + piece.length,
              isWordLike: true,
              wordIndex: tokenIndex++,
              isSymbol: false,
            };
            outSegments.push(seg);
            tokens.push(seg);
          }
        }
        cursor += piece.length;
      }
      return;
    }

    // Non-word segment (whitespace and/or punctuation symbols): emit each symbol character individually
    let wsStart = -1;
    for (let i = 0; i < part.length; i++) {
      const ch = part[i];
      const absIdx = start + i;
      const isSym = isTriggerSymbolChar(ch) && !isContractionApostrophe(text, absIdx, false);
      if (isSym) {
        if (wsStart >= 0) {
          outSegments.push({
            segment: part.slice(wsStart, i),
            index: start + wsStart,
            end: absIdx,
            isWordLike: false,
            wordIndex: -1,
            isSymbol: false,
          });
          wsStart = -1;
        }
        const seg: LiveTypeSegment = {
          segment: ch,
          index: absIdx,
          end: absIdx + 1,
          isWordLike: true,
          wordIndex: tokenIndex++,
          isSymbol: true,
          spokenText: getSpokenSymbol(ch),
        };
        outSegments.push(seg);
        tokens.push(seg);
      } else if (wsStart < 0) {
        wsStart = i;
      }
    }
    if (wsStart >= 0) {
      outSegments.push({
        segment: part.slice(wsStart),
        index: start + wsStart,
        end: start + part.length,
        isWordLike: false,
        wordIndex: -1,
        isSymbol: false,
      });
    }
  };

  for (const s of baseSegments) {
    pushPart(s.segment, s.index, s.isWordLike);
  }

  // Group into lightweight line/sentence runs for local prosodic context
  const wordToSentence = new Int32Array(tokens.length).fill(0);
  const sentences: Array<SentenceSegment & { words: LiveTypeSegment[] }> = [];

  if (tokens.length > 0) {
    let runStart = 0;
    const flushRun = (endExclusive: number) => {
      if (endExclusive <= runStart) return;
      const slice = tokens.slice(runStart, endExclusive);
      const sentIdx = sentences.length;
      for (const t of slice) wordToSentence[t.wordIndex] = sentIdx;
      const cStart = slice[0].index;
      const cEnd = slice[slice.length - 1].end;
      sentences.push({
        sentenceIndex: sentIdx,
        text: text.slice(cStart, cEnd),
        charStart: cStart,
        charEnd: cEnd,
        firstWordIndex: slice[0].wordIndex,
        lastWordIndex: slice[slice.length - 1].wordIndex,
        words: slice,
      });
    };

    for (let i = 0; i < tokens.length; i++) {
      if (i > runStart) {
        const gap = text.slice(tokens[i - 1].end, tokens[i].index);
        if (gap.includes('\n')) {
          flushRun(i);
          runStart = i;
        }
      }
      if (tokens[i].isSymbol && /[.!?]/.test(tokens[i].segment)) {
        flushRun(i + 1);
        runStart = i + 1;
      }
    }
    flushRun(tokens.length);
  }

  return {
    segments: outSegments,
    words: tokens,
    sentences,
    wordToSentence,
  };
}
