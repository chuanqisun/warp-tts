// SPDX-License-Identifier: Apache-2.0
// Demo App: Shared PCM word-timing alignment, phonetic valley refinement, and clean tail trimming

import { SAMPLE_RATE, type WordTiming } from 'warp-tts/engine';
import type { SentenceSegment } from './segmenter.ts';

export interface MappedWordTiming {
  /** Global `wordIndex` from `Intl.Segmenter`. */
  wordIndex: number;
  /** Acoustic onset sample index at 24 kHz. */
  startSample: number;
  /** Acoustic offset sample index at 24 kHz. */
  endSample: number;
  /** Valley-refined onset sample at 24 kHz for click-free seeking. */
  seekSample: number;
}

const PRE_ROLL_SAMPLES = Math.round(SAMPLE_RATE * 0.008); // 8 ms consonant pre-roll
const FADE_IN_SAMPLES = Math.round(SAMPLE_RATE * 0.004); // 4 ms click-free onset
const FADE_OUT_SAMPLES = Math.round(SAMPLE_RATE * 0.014); // 14 ms smooth tail decay
// Exceeds WSOLA winSize (640 samples) so olaPrevTail drains to exact 0.000 before silence.
export const ZERO_DRAIN_PAD_SAMPLES = 768; // 32 ms at 24 kHz
const SILENCE_RMS = 0.008;
const VALLEY_SILENCE_RMS = 0.012;
const SCAN_STEP = 96; // 4 ms stride at 24 kHz
const MAX_FORWARD_RELEASE_SAMPLES = Math.round(SAMPLE_RATE * 0.12);

export function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

export function frameRms(pcm: Float32Array, center: number, halfWin = 144): number {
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

export function concatFloat32(parts: readonly Float32Array[], totalLength: number): Float32Array {
  if (parts.length === 1 && parts[0].length === totalLength) return parts[0];
  const out = new Float32Array(totalLength);
  let off = 0;
  for (const part of parts) {
    out.set(part, off);
    off += part.length;
  }
  return out;
}

/**
 * Align engine `WordTiming[]` (sentence-local UTF-16 spans) onto every `Intl.Segmenter` word
 * in `sentence`, preserving strict monotonicity across compounds, numbers, and contractions.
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
      let s0 = tFirst.startSample;
      let s1 = Math.max(s0, tLast.endSample);
      if (firstOverlap === lastOverlap && (wStart > tFirst.charStart || wEnd < tFirst.charEnd)) {
        const spanChars = Math.max(1, tFirst.charEnd - tFirst.charStart);
        const spanSamples = Math.max(0, tFirst.endSample - tFirst.startSample);
        const relStart = Math.max(0, (wStart - tFirst.charStart) / spanChars);
        const relEnd = Math.min(1, (wEnd - tFirst.charStart) / spanChars);
        s0 = Math.round(tFirst.startSample + relStart * spanSamples);
        s1 = Math.max(s0, Math.round(tFirst.startSample + relEnd * spanSamples));
      }
      out[i] = {
        wordIndex: w.wordIndex,
        startSample: s0,
        endSample: s1,
        seekSample: Math.max(0, s0 - PRE_ROLL_SAMPLES),
      };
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
    out[i] = {
      wordIndex: words[i].wordIndex,
      startSample: s0,
      endSample: Math.max(s0, nextStart),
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
 * Refine each word's `seekSample` against the 24 kHz waveform so seeks land on inter-word
 * silence or the lowest-RMS phonetic valley without clipping initial plosives or fricatives.
 */
export function refineSeekOnsets(pcm: Float32Array, mapped: MappedWordTiming[]): void {
  const n = mapped.length;
  if (n === 0 || pcm.length < 256) return;

  const anchor = Math.min(pcm.length - 1, mapped[0].startSample);
  let speechStart = anchor;
  for (let s = anchor; s >= 0; s -= SCAN_STEP) {
    if (frameRms(pcm, s) >= VALLEY_SILENCE_RMS) {
      speechStart = s;
    } else if (s < anchor - 384) {
      break;
    }
  }
  mapped[0].seekSample = Math.max(0, speechStart - PRE_ROLL_SAMPLES);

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

    for (let s = winStart; s <= winEnd; s += SCAN_STEP) {
      const rms = frameRms(pcm, s);
      if (rms < VALLEY_SILENCE_RMS) lastSilentPos = s;
      const weighted = rms * (1 + 0.12 * (Math.abs(s - cur.startSample) / 1000));
      if (weighted < minRms) {
        minRms = weighted;
        minPos = s;
      }
    }

    cur.seekSample =
      lastSilentPos >= 0
        ? Math.max(winStart, lastSilentPos - Math.round(PRE_ROLL_SAMPLES * 0.5))
        : Math.max(0, minPos);
  }
}

/**
 * Scan forward from a word's CTC `wordEndSample` (ignoring late neural-vocoder tail artifacts),
 * apply smooth cosine ramps, and append zero drain padding so WSOLA stops click-free.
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
    if (frameRms(fullPcm, s, 120) >= SILENCE_RMS) {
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

  const punctPad = /[.!?]/.test(prosodyPunct) ? Math.round(SAMPLE_RATE * 0.06) : 0;
  const tailZeros = Math.max(ZERO_DRAIN_PAD_SAMPLES, punctPad + ZERO_DRAIN_PAD_SAMPLES);

  const out = new Float32Array(voicedLen + tailZeros);
  out.set(fullPcm.subarray(s0, voicedEnd), 0);

  if (fadeIn) {
    const fi = Math.min(FADE_IN_SAMPLES, Math.floor(voicedLen / 3));
    for (let i = 0; i < fi; i++) out[i] *= Math.sin((i / fi) * Math.PI * 0.5);
  }

  const fo = Math.min(FADE_OUT_SAMPLES, Math.floor(voicedLen / 3));
  for (let i = 0; i < fo; i++) {
    out[voicedLen - 1 - i] *= Math.sin((i / fo) * Math.PI * 0.5);
  }

  return out;
}
