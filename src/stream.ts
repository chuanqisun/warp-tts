// SPDX-License-Identifier: Apache-2.0
// Pull-Driven Text-to-Audio Streaming Engine & Shared Linguistic Segmentation

import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  type AudioChunk,
  type SpeechStreamOptions,
  type SpeechSynthesizer,
  type StreamOptions,
  type SynthesizeResult,
  type TextInput,
  type UnitSynthesizer,
  type WordTiming,
} from './types.js';

const ABBREV = new Set([
  'dr', 'mr', 'mrs', 'ms', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'inc', 'ltd', 'co', 'eg', 'ie', 'fig', 'no', 'vol',
]);
const WORD_RE = /[\p{L}\p{N}]/u;
const TERM_RE = /[.!?]\s*$/;
const PUNCT_RE = /[.!?,;:]\s*$/;

const PRE_ROLL = Math.round(SAMPLE_RATE * 0.008); // 8 ms
const XFADE = Math.round(SAMPLE_RATE * 0.007); // 7 ms equal-power crossfade
const TILE = 1536; // 64 ms output tile

export function makeSynthesizeResult(
  pcm: Float32Array,
  pcm16: Int16Array,
  timings: WordTiming[],
  computeMs: number,
): SynthesizeResult {
  const audioSec = pcm.length / SAMPLE_RATE;
  return {
    pcm,
    pcm16,
    sampleRate: SAMPLE_RATE,
    timings,
    computeMs,
    audioSec,
    rtf: audioSec > 0 ? computeMs / 1000 / audioSec : 0,
    xRealtime: computeMs > 0 && audioSec > 0 ? (audioSec * 1000) / computeMs : 0,
  };
}

/** Find exclusive end index of the first complete sentence in `buf`, or `-1`. */
export function findSentenceBreak(buf: string, allowEof = false): number {
  const n = buf.length;
  for (let i = 0; i < n; i++) {
    const ch = buf[i];
    if (ch === '\n') {
      let end = i + 1;
      while (end < n && (buf[end] === '\n' || buf[end] === '\r')) end++;
      return end;
    }
    if (ch !== '.' && ch !== '!' && ch !== '?') continue;
    let j = i;
    while (j + 1 < n && (buf[j + 1] === '.' || buf[j + 1] === '!' || buf[j + 1] === '?')) j++;
    let after = j + 1;
    while (after < n && `'"\')]`.includes(buf[after])) after++;
    const atEnd = after >= n;
    if (atEnd ? !allowEof : !/\s/.test(buf[after])) {
      i = j;
      continue;
    }
    if (ch === '.' && j === i) {
      if (i > 0 && /\d/.test(buf[i - 1]) && after < n && /\d/.test(buf[after])) continue;
      let ws = i - 1;
      while (ws >= 0 && /[A-Za-z]/.test(buf[ws])) ws--;
      const word = buf.slice(ws + 1, i).toLowerCase();
      if (word.length === 1 || ABBREV.has(word)) continue;
    }
    while (after < n && buf[after] === ' ') after++;
    return after;
  }
  return -1;
}

/** Lazily yield sentence-aligned slices for arbitrarily long text (<= maxChars passes verbatim). */
export function* splitLongText(text: string, maxChars = 500): Generator<{ text: string; charOffset: number }> {
  const trimmed = text.trim();
  if (!trimmed) return;
  const lead = text.indexOf(trimmed);
  if (trimmed.length <= maxChars) {
    yield { text: trimmed, charOffset: lead };
    return;
  }
  for (let pos = 0, n = trimmed.length; pos < n; ) {
    while (pos < n && /\s/.test(trimmed[pos])) pos++;
    if (pos >= n) break;
    const winEnd = Math.min(n, pos + maxChars + 200);
    const slice = trimmed.slice(pos, winEnd);
    const cut = findSentenceBreak(slice, winEnd >= n);
    if (cut > 0 && cut <= maxChars) {
      const seg = slice.slice(0, cut).trim();
      if (seg) yield { text: seg, charOffset: lead + pos };
      pos += cut;
      continue;
    }
    const end = pos + maxChars >= n ? n : Math.max(pos + 1, trimmed.lastIndexOf(' ', pos + maxChars));
    const seg = trimmed.slice(pos, end > pos ? end : pos + maxChars).trim();
    if (seg) yield { text: seg, charOffset: lead + pos };
    pos = end > pos ? end + 1 : pos + maxChars;
  }
}

function countWords(s: string): number {
  const t = s.trim();
  return t ? t.split(/\s+/).length : 0;
}

function findPhoneticValley(pcm: Float32Array, prevEnd: number, nextStart: number, nextEnd: number): number {
  const winStart = Math.max(0, Math.min(prevEnd, nextStart) - 960);
  const winEnd = Math.min(pcm.length - 1, Math.min(Math.max(nextEnd - 240, nextStart), nextStart + 576));
  if (winEnd <= winStart) return Math.max(0, Math.min(pcm.length, nextStart - PRE_ROLL));

  let minRms = Infinity;
  let minPos = nextStart;
  let lastSilent = -1;
  for (let s = winStart; s <= winEnd; s += 96) {
    const a = Math.max(0, s - 144);
    const b = Math.min(pcm.length, s + 144);
    let sum = 0;
    let cnt = 0;
    for (let i = a; i < b; i += 4) {
      sum += pcm[i] * pcm[i];
      cnt++;
    }
    const r = cnt > 0 ? Math.sqrt(sum / cnt) : 0;
    if (r < 0.012) lastSilent = s;
    const weighted = r * (1 + 0.12 * (Math.abs(s - nextStart) / 1000));
    if (weighted < minRms) {
      minRms = weighted;
      minPos = s;
    }
  }
  return lastSilent >= 0 ? Math.max(winStart, lastSilent - (PRE_ROLL >> 1)) : Math.max(0, minPos);
}

function streamUnit(synth: SpeechSynthesizer, text: string, opts: { seed: number; signal: AbortSignal }) {
  const u = synth as Partial<UnitSynthesizer>;
  return typeof u._streamUnit === 'function' ? u._streamUnit(text, opts) : synth.stream(text, opts);
}

/**
 * Pull-driven Full-Duplex text-to-audio session.
 * Pulls text Just-In-Time on downstream demand so LLM streams coalesce into full sentences
 * while audio plays, and bridges mid-sentence seams via sliding prosodic context + valley crossfades.
 */
export class SpeechStream implements AsyncIterable<AudioChunk> {
  readonly readable: ReadableStream<AudioChunk>;
  readonly writable: WritableStream<string>;

  private readonly synth: SpeechSynthesizer;
  private readonly baseSeed: number;
  private readonly minWords: number;
  private readonly contextWords: number;
  private readonly onCancel?: () => void;
  private readonly externalSignal?: AbortSignal;
  private readonly onExternalAbort: () => void;

  private textBuffer = '';
  private generation = 0;
  private utteranceSeq = 0;
  private currentAbort: AbortController | null = null;
  private flushRequested = false;
  private ended = false;
  private closed = false;
  private wakeResolve: (() => void) | null = null;
  private sentenceCtxWords: string[] = [];
  private tailOverlap: Float32Array | null = null;
  private pullIter: AsyncGenerator<AudioChunk, void, void> | null = null;

  constructor(synth: SpeechSynthesizer, options: SpeechStreamOptions = {}) {
    this.synth = synth;
    this.baseSeed = (options.seed ?? DEFAULT_SEED) >>> 0;
    this.minWords = Math.max(1, options.minWords ?? 2);
    this.contextWords = Math.max(0, options.contextWords ?? 5);
    this.onCancel = options.onCancel;
    this.externalSignal = options.signal;

    this.readable = new ReadableStream<AudioChunk>(
      {
        pull: async (controller) => {
          if (!this.pullIter) this.pullIter = this.generate();
          try {
            const { value, done } = await this.pullIter.next();
            if (done) {
              try {
                controller.close();
              } catch {
                // already closed
              }
            } else {
              controller.enqueue(value);
            }
          } catch (err) {
            this.close();
            controller.error(err);
          }
        },
        cancel: () => this.close(),
      },
      { highWaterMark: 0 },
    );

    this.writable = new WritableStream<string>({
      write: (chunk) => this.push(chunk),
      close: () => this.end(),
      abort: () => this.close(),
    });

    this.onExternalAbort = () => this.close();
    if (this.externalSignal) {
      if (this.externalSignal.aborted) this.close();
      else this.externalSignal.addEventListener('abort', this.onExternalAbort, { once: true });
    }
  }

  push(textChunk: string): void {
    if (this.closed || this.ended || !textChunk) return;
    this.textBuffer += textChunk;
    this.wake();
  }

  flush(): void {
    if (this.closed) return;
    this.flushRequested = true;
    this.wake();
  }

  end(): void {
    if (this.closed || this.ended) return;
    this.ended = true;
    this.wake();
  }

  cancel(): void {
    this.generation++;
    this.textBuffer = '';
    this.flushRequested = false;
    this.sentenceCtxWords = [];
    this.tailOverlap = null;
    this.currentAbort?.abort();
    this.currentAbort = null;
    this.synth.cancel();
    this.onCancel?.();
    this.wake();
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.ended = true;
    this.cancel();
    this.externalSignal?.removeEventListener('abort', this.onExternalAbort);
    const it = this.pullIter;
    this.pullIter = null;
    if (it) void it.return();
  }

  async pipeFrom(source: AsyncIterable<string> | ReadableStream<string>): Promise<void> {
    if (typeof (source as ReadableStream<string>).getReader === 'function') {
      const reader = (source as ReadableStream<string>).getReader();
      try {
        while (!this.closed) {
          const { value, done } = await reader.read();
          if (done) break;
          if (value) this.push(value);
        }
      } finally {
        reader.releaseLock();
      }
    } else {
      for await (const chunk of source as AsyncIterable<string>) {
        if (this.closed) break;
        if (chunk) this.push(chunk);
      }
    }
    if (!this.closed) this.end();
  }

  async *[Symbol.asyncIterator](): AsyncGenerator<AudioChunk, void, void> {
    const reader = this.readable.getReader();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        yield value;
      }
    } finally {
      reader.releaseLock();
    }
  }

  private wake(): void {
    const r = this.wakeResolve;
    this.wakeResolve = null;
    r?.();
  }

  private popNextUnit(): { text: string; endsSentence: boolean; endsClause: boolean } | null {
    this.textBuffer = this.textBuffer.replace(/^[ \t]+/, '');
    if (!this.textBuffer) return null;

    const sentCut = findSentenceBreak(this.textBuffer, false);
    if (sentCut > 0) {
      const text = this.textBuffer.slice(0, sentCut).trim();
      this.textBuffer = this.textBuffer.slice(sentCut);
      return WORD_RE.test(text) ? { text, endsSentence: true, endsClause: true } : this.popNextUnit();
    }

    if (this.ended || this.flushRequested) {
      const text = this.textBuffer.trim();
      this.textBuffer = '';
      this.flushRequested = false;
      if (!text || !WORD_RE.test(text)) return null;
      return {
        text,
        endsSentence: TERM_RE.test(text) || this.ended,
        endsClause: PUNCT_RE.test(text) || this.ended,
      };
    }

    let clauseCut = -1;
    for (const m of this.textBuffer.matchAll(/[,;:]\s+/g)) {
      const cut = m.index! + m[0].length;
      if (countWords(this.textBuffer.slice(0, cut)) >= 2) clauseCut = cut;
    }
    if (clauseCut > 0) {
      const text = this.textBuffer.slice(0, clauseCut).trim();
      this.textBuffer = this.textBuffer.slice(clauseCut);
      if (WORD_RE.test(text)) return { text, endsSentence: false, endsClause: true };
    }

    const lastWs = Math.max(
      this.textBuffer.lastIndexOf(' '),
      this.textBuffer.lastIndexOf('\t'),
      this.textBuffer.lastIndexOf('\r'),
    );
    if (lastWs > 0) {
      const head = this.textBuffer.slice(0, lastWs).trim();
      const wc = countWords(head);
      if (wc >= (this.sentenceCtxWords.length > 0 ? 1 : this.minWords)) {
        if (wc > 36) {
          const words = head.split(/\s+/);
          this.textBuffer = `${words.slice(36).join(' ')}${this.textBuffer.slice(lastWs)}`;
          return { text: words.slice(0, 36).join(' '), endsSentence: false, endsClause: false };
        }
        this.textBuffer = this.textBuffer.slice(lastWs + 1);
        return { text: head, endsSentence: false, endsClause: false };
      }
    }
    return null;
  }

  private async *generate(): AsyncGenerator<AudioChunk, void, void> {
    while (!this.closed) {
      const unit = this.popNextUnit();
      if (!unit) {
        if (this.ended) break;
        await new Promise<void>((r) => {
          this.wakeResolve = r;
        });
        continue;
      }

      const myGen = this.generation;
      const abort = (this.currentAbort = new AbortController());
      const seed = (this.baseSeed + this.utteranceSeq++) >>> 0;
      const hasLeft = this.sentenceCtxWords.length > 0;
      const needsAnchor = !unit.endsSentence && !unit.endsClause;

      try {
        if (!hasLeft && !needsAnchor) {
          this.tailOverlap = null;
          for await (const chunk of streamUnit(this.synth, unit.text, { seed, signal: abort.signal })) {
            if (this.closed || myGen !== this.generation || abort.signal.aborted) break;
            yield chunk;
          }
        } else {
          const prefix = hasLeft ? `${this.sentenceCtxWords.join(' ')} ` : '';
          const synthText = needsAnchor ? `${prefix}${unit.text} to` : `${prefix}${unit.text}`;
          const c0 = prefix.length;
          const c1 = c0 + unit.text.length;

          const parts: Float32Array[] = [];
          let total = 0;
          let timings: WordTiming[] = [];
          let fi = -1;
          let li = -1;
          let ai = -1;
          let utteranceId = 0;

          for await (const chunk of streamUnit(this.synth, synthText, { seed, signal: abort.signal })) {
            if (this.closed || myGen !== this.generation || abort.signal.aborted) break;
            utteranceId = chunk.utteranceId;
            if (chunk.timings?.length) {
              timings = chunk.timings;
              fi = li = -1;
              for (let i = 0; i < timings.length; i++) {
                if (timings[i].charEnd > c0 && timings[i].charStart < c1) {
                  if (fi < 0) fi = i;
                  li = i;
                }
              }
              ai = needsAnchor && li >= 0 && li + 1 < timings.length ? li + 1 : -1;
            }
            parts.push(chunk.pcm);
            total += chunk.pcm.length;
            if (ai >= 0 && total >= timings[ai].startSample + 576 + XFADE + 256) {
              abort.abort();
              this.synth.cancel();
              break;
            }
          }

          if (this.closed || myGen !== this.generation || total === 0 || fi < 0) continue;

          const full = parts.length === 1 ? parts[0] : new Float32Array(total);
          if (parts.length > 1) {
            let off = 0;
            for (const p of parts) {
              full.set(p, off);
              off += p.length;
            }
          }

          const s0 = hasLeft
            ? fi > 0
              ? findPhoneticValley(full, timings[fi - 1].endSample, timings[fi].startSample, timings[fi].endSample)
              : Math.max(0, timings[fi].startSample - PRE_ROLL)
            : 0;

          let s1 = full.length;
          let nextOverlap: Float32Array | null = null;
          if (ai >= 0) {
            s1 = Math.max(
              s0,
              Math.min(full.length, findPhoneticValley(full, timings[li].endSample, timings[ai].startSample, timings[ai].endSample)),
            );
            const avail = Math.min(XFADE, full.length - s1);
            if (avail > 0) {
              nextOverlap = new Float32Array(XFADE);
              nextOverlap.set(full.subarray(s1, s1 + avail), 0);
            }
          }

          if (s1 > s0) {
            const slice = full.slice(s0, s1);
            if (hasLeft && this.tailOverlap) {
              const xl = Math.min(this.tailOverlap.length, slice.length);
              for (let i = 0; i < xl; i++) {
                const a = (i / xl) * Math.PI * 0.5;
                slice[i] = this.tailOverlap[i] * Math.cos(a) + slice[i] * Math.sin(a);
              }
            }
            for (let off = 0, idx = 0; off < slice.length; off += TILE, idx++) {
              if (this.closed || myGen !== this.generation) break;
              const end = Math.min(slice.length, off + TILE);
              const pcm = slice.subarray(off, end);
              const pcm16 = new Int16Array(pcm.length);
              for (let i = 0; i < pcm.length; i++) {
                const c = Math.round(pcm[i] * 32768);
                pcm16[i] = c > 32767 ? 32767 : c < -32768 ? -32768 : c;
              }
              yield {
                pcm,
                pcm16,
                sampleRate: SAMPLE_RATE,
                chunkIndex: idx,
                utteranceId,
                text: unit.text,
                isFinal: end === slice.length,
                computeMs: 0,
              };
            }
          }
          this.tailOverlap = needsAnchor ? nextOverlap : null;
        }

        if (myGen === this.generation) {
          if (unit.endsSentence) {
            this.sentenceCtxWords = [];
            this.tailOverlap = null;
          } else if (this.contextWords > 0) {
            this.sentenceCtxWords = [...this.sentenceCtxWords, ...unit.text.trim().split(/\s+/)].slice(-this.contextWords);
          }
        }
      } finally {
        if (this.currentAbort === abort) this.currentAbort = null;
      }
    }
  }
}

/** Unified streaming helper shared by `SpeechEngine.stream()` and `WorkerClient.stream()`. */
export async function* streamText(
  synth: UnitSynthesizer,
  input: TextInput,
  options: StreamOptions = {},
): AsyncGenerator<AudioChunk, void, void> {
  if (typeof input === 'string') {
    const signal = options.signal;
    if (signal?.aborted) return;
    const baseSeed = (options.seed ?? DEFAULT_SEED) >>> 0;
    let seq = 0;
    for (const seg of splitLongText(input)) {
      if (signal?.aborted) return;
      for await (const chunk of synth._streamUnit(seg.text, { seed: (baseSeed + seq++) >>> 0, signal })) {
        if (signal?.aborted) return;
        yield chunk;
      }
    }
    return;
  }

  const session = new SpeechStream(synth, options);
  const pipe = session.pipeFrom(input).catch(() => session.close());
  try {
    for await (const chunk of session) yield chunk;
  } finally {
    session.close();
    await pipe;
  }
}
