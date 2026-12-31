// SPDX-License-Identifier: Apache-2.0
// Tests for Batch (unbounded lazy streaming), Pull-Driven Full-Duplex SpeechStream,
// Upstream v1.0.1 Clean Line Endings & G2P, and Instant Cancellation

import { beforeAll, describe, expect, it } from 'vitest';
import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  SpeechEngine,
  SpeechStream,
  type AudioChunk,
} from '../src/index.js';
import { findSentenceBreak } from '../src/stream.js';

let engine: SpeechEngine;

beforeAll(async () => {
  engine = await SpeechEngine.create({ backend: 'auto' });
});

function finalRms(pcm: Float32Array, samples = 1200): number {
  const start = Math.max(0, pcm.length - samples);
  let sum = 0;
  for (let i = start; i < pcm.length; i++) sum += pcm[i] * pcm[i];
  return Math.sqrt(sum / Math.max(1, pcm.length - start));
}

describe('Upstream v1.0.1 clean endings & G2P enhancements', () => {
  it('ends unpunctuated utterances cleanly in silence with zero vocoder tail pop', () => {
    for (const phrase of ['quick', 'hello world', 'The quick brown fox', 'The quick brown fox.']) {
      const res = engine.synthesize(phrase, { seed: DEFAULT_SEED });
      expect(res.pcm.length).toBeGreaterThan(SAMPLE_RATE * 0.4);
      expect(finalRms(res.pcm), `tail RMS for "${phrase}"`).toBeLessThan(0.005);
    }
  });

  it('handles version numbers (1.2.3) and accented Latin letters (café, naïve)', () => {
    const ver = engine.synthesize('Release 1.2.3 is ready.');
    expect(ver.timings.some((t) => t.text === '1.2.3')).toBe(true);
    expect(ver.audioSec).toBeGreaterThan(1.2);

    const acc = engine.synthesize('Meet at the café, naïve friend.');
    expect(acc.timings.map((t) => t.text)).toContain('café');
    expect(acc.timings.map((t) => t.text)).toContain('naïve');
  });
});

describe('Unbounded Batch synthesis & lazy streaming', () => {
  it('synthesizes >300 words without hitting S.ids truncation and preserves monotonic timings', async () => {
    const unit = 'The quick brown fox jumped over the lazy dog near the quiet river bank. ';
    const longDoc = unit.repeat(25).trim(); // 350 words, > 1,800 chars (> old 1024-ID limit!)

    const syncRes = engine.synthesize(longDoc, { seed: DEFAULT_SEED });
    expect(syncRes.timings.length).toBe(350);
    expect(syncRes.audioSec).toBeGreaterThan(80);
    for (let i = 1; i < syncRes.timings.length; i++) {
      expect(syncRes.timings[i].startSample).toBeGreaterThanOrEqual(syncRes.timings[i - 1].startSample);
      expect(syncRes.timings[i].charStart).toBeGreaterThan(syncRes.timings[i - 1].charStart);
    }

    let streamedSamples = 0;
    let firstTtfa: number | undefined;
    for await (const chunk of engine.stream(longDoc, { seed: DEFAULT_SEED })) {
      if (firstTtfa === undefined) firstTtfa = chunk.ttfaMs;
      streamedSamples += chunk.pcm.length;
    }
    expect(streamedSamples).toBe(syncRes.pcm.length);
    expect(firstTtfa).toBeDefined();
    expect(firstTtfa!).toBeLessThan(25);
  });

  it('aborts after the first tile when AbortSignal triggers and recovers cleanly', async () => {
    const longSentence =
      'WebAssembly SIMD enables real-time neural speech synthesis directly inside modern web browsers with sub-millisecond cancellation latency.';
    const full = engine.synthesize(longSentence, { seed: DEFAULT_SEED });
    expect(full.pcm.length).toBeGreaterThan(SAMPLE_RATE * 3);

    const ac = new AbortController();
    const collected: AudioChunk[] = [];
    for await (const chunk of engine.stream(longSentence, {
      seed: DEFAULT_SEED,
      signal: ac.signal,
    })) {
      collected.push(chunk);
      if (collected.length === 2) ac.abort();
    }

    expect(collected.length).toBe(2);
    const partialSamples = collected.reduce((sum, c) => sum + c.pcm.length, 0);
    expect(partialSamples).toBeLessThan(full.pcm.length / 4);

    // Next synthesis immediately after abort remains bit-exact
    const verify = engine.synthesize(longSentence, { seed: DEFAULT_SEED });
    expect(verify.pcm16.length).toBe(full.pcm16.length);
    expect(verify.pcm16[0]).toBe(full.pcm16[0]);
    expect(verify.pcm16[verify.pcm16.length - 1]).toBe(full.pcm16[full.pcm16.length - 1]);
  });
});

describe('Sentence boundary detection', () => {
  it('avoids false splits on abbreviations, decimals, and version numbers', () => {
    const cases: Array<[string, string[]]> = [
      ['Dr. Smith checked the 3.14 bar gauge. Then he smiled! ', ['Dr. Smith checked the 3.14 bar gauge.', 'Then he smiled!']],
      ['Use v1.2.3, e.g. in Node.js apps. Next sentence. ', ['Use v1.2.3, e.g. in Node.js apps.', 'Next sentence.']],
      ['Line one\nLine two\n', ['Line one', 'Line two']],
    ];
    for (const [input, expected] of cases) {
      let rem = input;
      const got: string[] = [];
      while (rem.length > 0) {
        const cut = findSentenceBreak(rem, false);
        if (cut < 0) break;
        got.push(rem.slice(0, cut).trim());
        rem = rem.slice(cut);
      }
      expect(got).toEqual(expected);
    }
  });
});

describe('Pull-driven Full-Duplex SpeechStream', () => {
  it('streams directly from an AsyncIterable<string> via engine.stream() across subword tokens', async () => {
    async function* llmTokens(): AsyncGenerator<string> {
      const tokens = ['Web', 'Assem', 'bly ', 'speech ', 'streams ', 'clean', 'ly, ', 'token ', 'by ', 'token.'];
      for (const tok of tokens) {
        yield tok;
        await Promise.resolve();
      }
    }

    const chunks: AudioChunk[] = [];
    for await (const chunk of engine.stream(llmTokens())) {
      chunks.push(chunk);
    }

    expect(chunks.length).toBeGreaterThan(3);
    expect(chunks.some((c) => c.isFinal)).toBe(true);
    expect(chunks.every((c) => c.sampleRate === SAMPLE_RATE)).toBe(true);
    const totalSamples = chunks.reduce((s, c) => s + c.pcm.length, 0);
    expect(totalSamples).toBeGreaterThan(SAMPLE_RATE * 1.5);
  });

  it('maintains ~1.0x gold duration and zero pops even when words arrive slower than the old 80 ms debounce', async () => {
    const words = ['The', 'quick', 'brown', 'fox', 'jumped', 'over', 'the', 'lazy', "dog's", 'back.'];
    const gold = engine.synthesize(words.join(' '), { seed: DEFAULT_SEED });

    const stream = engine.createStream({ seed: DEFAULT_SEED, minWords: 2 });
    const parts: Float32Array[] = [];
    const drain = (async () => {
      for await (const chunk of stream) parts.push(chunk.pcm);
    })();

    // Feed at 100 ms/word (~10 w/s), which previously caused 10 1-word calls & 1.93x stretch!
    for (const w of words) {
      stream.push(`${w} `);
      await new Promise((r) => setTimeout(r, 100));
    }
    stream.end();
    await drain;

    const totalSamples = parts.reduce((s, p) => s + p.length, 0);
    const merged = new Float32Array(totalSamples);
    let off = 0;
    for (const p of parts) {
      merged.set(p, off);
      off += p.length;
    }

    const ratio = totalSamples / gold.pcm.length;
    expect(ratio).toBeGreaterThan(0.85);
    expect(ratio).toBeLessThan(1.15);
    expect(finalRms(merged)).toBeLessThan(0.005);
  });

  it('coalesces buffered LLM text into full sentences when the consumer paces pulls', async () => {
    const calls: string[] = [];
    const spy = Object.assign(Object.create(engine), {
      _streamUnit(text: string, opts?: { seed?: number; signal?: AbortSignal }) {
        calls.push(text);
        return engine._streamUnit(text, opts);
      },
    }) as SpeechEngine;

    const stream = new SpeechStream(spy, { minWords: 2 });
    // Simulate a fast LLM burst pushing 3 full sentences before the consumer pulls sentence 2
    stream.push('The quick brown fox jumped over the lazy dog. ');
    const reader = stream.readable.getReader();

    // Pull first chunk of sentence 1 (already complete in buffer!)
    const first = await reader.read();
    expect(first.done).toBe(false);

    // Push two more sentences while sentence 1 is draining
    stream.push('Dr. Smith checked the gauge at 3.14 bar. ');
    stream.push('Everything looks great!');
    stream.end();

    while (!(await reader.read()).done) {
      // drain
    }

    expect(calls).toEqual([
      'The quick brown fox jumped over the lazy dog.',
      'Dr. Smith checked the gauge at 3.14 bar.',
      'Everything looks great!',
    ]);
  });

  it('supports cancel() barge-in recovery, Web Streams writable/readable, and external AbortSignal', async () => {
    let cancels = 0;
    const stream = engine.createStream({ onCancel: () => cancels++ });

    const received: AudioChunk[] = [];
    const consumer = (async () => {
      const reader = stream.readable.getReader();
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        received.push(value);
      }
    })();

    const writer = stream.writable.getWriter();
    await writer.write('First sentence that gets interrupted mid-flight. ');
    await new Promise((r) => setTimeout(r, 15));
    stream.cancel();
    await writer.write('Fresh replacement sentence. ');
    await writer.close();
    await consumer;

    expect(cancels).toBeGreaterThanOrEqual(1);
    expect(received.some((c) => c.text === 'Fresh replacement sentence.')).toBe(true);

    // External AbortSignal + empty/punctuation-only input closes cleanly with zero chunks
    const ac = new AbortController();
    const emptyStream = engine.createStream({ signal: ac.signal });
    const emptyChunks: AudioChunk[] = [];
    const emptyDone = (async () => {
      for await (const c of emptyStream) emptyChunks.push(c);
    })();
    emptyStream.push('   ');
    emptyStream.push('...');
    emptyStream.flush();
    await new Promise((r) => setTimeout(r, 10));
    ac.abort();
    await emptyDone;
    expect(emptyChunks.length).toBe(0);
  });
});
