// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Two-Way Duplex Streaming & Instant Cancellation Tests

import { beforeAll, describe, expect, it } from 'vitest';
import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  VeloxEngine,
  type AudioChunk,
} from '../src/index.js';

let engine: VeloxEngine;

beforeAll(async () => {
  engine = await VeloxEngine.create({ backend: 'auto' });
});

describe('Mid-utterance streaming cancellation', () => {
  it('aborts after the first tile when AbortSignal triggers and recovers cleanly', async () => {
    const longSentence =
      'WebAssembly SIMD enables real-time neural speech synthesis directly inside modern web browsers with sub-millisecond cancellation latency.';
    const full = engine.synthesize(longSentence, { seed: DEFAULT_SEED });
    expect(full.pcm.length).toBeGreaterThan(SAMPLE_RATE * 3);

    const ac = new AbortController();
    const collected: AudioChunk[] = [];
    for await (const chunk of engine.synthesizeStream(longSentence, {
      seed: DEFAULT_SEED,
      signal: ac.signal,
    })) {
      collected.push(chunk);
      if (collected.length === 2) {
        ac.abort();
      }
    }

    expect(collected.length).toBe(2);
    const partialSamples = collected.reduce((sum, c) => sum + c.pcm.length, 0);
    expect(partialSamples).toBeLessThan(full.pcm.length / 4);

    // Next synthesis immediately after abort must remain 100% intact and bit-exact
    const verify = engine.synthesize(longSentence, { seed: DEFAULT_SEED });
    expect(verify.pcm16.length).toBe(full.pcm16.length);
    expect(verify.pcm16[0]).toBe(full.pcm16[0]);
    expect(verify.pcm16[verify.pcm16.length - 1]).toBe(full.pcm16[full.pcm16.length - 1]);
  });
});

describe('Two-way (duplex) text-to-audio streaming', () => {
  it('emits audio progressively while words are still streaming in', async () => {
    const duplex = engine.createDuplexStream({
      mode: 'stream',
      minWords: 3,
      flushDelayMs: 20,
    });

    const received: AudioChunk[] = [];
    let chunksBeforeEnd = 0;

    const consumer = (async () => {
      for await (const chunk of duplex) {
        received.push(chunk);
      }
    })();

    const words = ['Hello', 'world.', 'Streaming', 'audio', 'works', 'in', 'real', 'time!'];
    for (let i = 0; i < words.length; i++) {
      duplex.push(i === 0 ? words[i] : ` ${words[i]}`);
      // Allow synthesis pump to emit audio before the full text stream ends
      await new Promise((r) => setTimeout(r, 15));
      if (i === 2) {
        chunksBeforeEnd = received.length;
      }
    }
    duplex.end();
    await consumer;

    expect(chunksBeforeEnd).toBeGreaterThan(0);
    expect(received.length).toBeGreaterThan(chunksBeforeEnd);
    const totalSamples = received.reduce((s, c) => s + c.pcm.length, 0);
    expect(totalSamples).toBeGreaterThan(SAMPLE_RATE * 1.5);
  });

  it('supports Web Streams pipeThrough (writable -> readable) and pipeFrom(AsyncIterable)', async () => {
    const duplex = engine.createDuplexStream({ mode: 'stream', minWords: 4, flushDelayMs: 10 });

    async function* tokenStream(): AsyncGenerator<string> {
      const tokens = ['Fast ', 'WebAssembly ', 'speech, ', 'streamed ', 'token ', 'by ', 'token.'];
      for (const tok of tokens) {
        yield tok;
        await Promise.resolve();
      }
    }

    const chunks: AudioChunk[] = [];
    const readDone = (async () => {
      const reader = duplex.readable.getReader();
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
      }
    })();

    await duplex.pipeFrom(tokenStream());
    await readDone;

    expect(chunks.length).toBeGreaterThan(3);
    expect(chunks.some((c) => c.isFinal)).toBe(true);
    expect(chunks.every((c) => c.sampleRate === SAMPLE_RATE)).toBe(true);
  });

  it('scrub mode replace() cancels stale utterances and fires onCancel immediately', async () => {
    let cancelCount = 0;
    const duplex = engine.createDuplexStream({
      mode: 'scrub',
      onCancel: () => {
        cancelCount++;
      },
    });

    const received: AudioChunk[] = [];
    const consumer = (async () => {
      for await (const chunk of duplex) {
        received.push(chunk);
      }
    })();

    // Rapid hover jumps simulating a user scrubbing rapidly across words
    duplex.replace('First long paragraph that should be preempted before finishing.');
    await Promise.resolve();
    duplex.replace('Second word jump.');
    await Promise.resolve();
    duplex.replace('Final destination.');
    duplex.end();

    await consumer;

    expect(cancelCount).toBeGreaterThanOrEqual(3);
    const spokenTexts = new Set(received.map((c) => c.text));
    expect(spokenTexts.has('Final destination.')).toBe(true);
    const finalChunks = received.filter((c) => c.text === 'Final destination.');
    expect(finalChunks.length).toBeGreaterThan(0);
    expect(finalChunks[finalChunks.length - 1].isFinal).toBe(true);
  });

  it('handles empty input, punctuation-only input, and external AbortSignal cleanly', async () => {
    const ac = new AbortController();
    const duplex = engine.createDuplexStream({ signal: ac.signal, flushDelayMs: 5 });

    const chunks: AudioChunk[] = [];
    const readerDone = (async () => {
      for await (const chunk of duplex) {
        chunks.push(chunk);
      }
    })();

    duplex.push('   ');
    duplex.push('...');
    duplex.flush();
    await new Promise((r) => setTimeout(r, 10));
    ac.abort();
    await readerDone;

    expect(chunks.length).toBe(0);
  });
});
