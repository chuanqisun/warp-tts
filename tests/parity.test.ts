// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Bit-Exact 50-Sentence Parity Tests Across All 4 WASM Engines

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_SEED,
  SAMPLE_RATE,
  VeloxEngine,
  detectCapabilities,
  resolveBackend,
  type ResolvedBackend,
} from '../src/index.js';

const here = dirname(fileURLToPath(import.meta.url));
const sentences = readFileSync(resolve(here, 'fixtures/sentences.txt'), 'utf8')
  .trim()
  .split('\n');
const expected = readFileSync(resolve(here, 'fixtures/expected.txt'), 'utf8')
  .trim()
  .split('\n')
  .map((line) => {
    const [idx, samples, hash] = line.trim().split(/\s+/);
    return {
      idx: Number(idx),
      samples: Number(samples),
      hash: Number(hash) >>> 0,
    };
  });

function fnv1aInt16(chunks: readonly Int16Array[]): { samples: number; hash: number } {
  let hash = 2166136261 >>> 0;
  let samples = 0;
  for (const pcm16 of chunks) {
    const bytes = new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength);
    for (let i = 0; i < bytes.length; i++) {
      hash ^= bytes[i];
      hash = Math.imul(hash, 16777619) >>> 0;
    }
    samples += pcm16.length;
  }
  return { samples, hash };
}

describe('WebAssembly capability probes', () => {
  it('detects SIMD128 and resolves an optimal backend', () => {
    const caps = detectCapabilities();
    expect(caps.simd128).toBe(true);
    const chosen = resolveBackend('auto');
    expect(chosen).toBe(caps.relaxedSimd ? 'wat-relaxed' : 'wat-simd128');
  });
});

const BACKENDS: ResolvedBackend[] = [
  'wat-relaxed',
  'wat-simd128',
  'c-relaxed',
  'c-simd128',
];

describe('50-sentence bit-exact parity vs upstream reference', () => {
  const caps = detectCapabilities();

  for (const backend of BACKENDS) {
    const needsRelaxed = backend.endsWith('relaxed');
    const runner = needsRelaxed && !caps.relaxedSimd ? it.skip : it;

    runner(`${backend}: matches all 50 reference FNV-1a checksums bit-for-bit`, async () => {
      const engine = await VeloxEngine.create({ backend });
      expect(engine.backend).toBe(backend);
      expect(engine.initMs).toBeGreaterThanOrEqual(0);

      for (let i = 0; i < sentences.length; i++) {
        const res = engine.checksum(sentences[i], DEFAULT_SEED);
        expect(res.samples, `${backend} sentence #${i} sample count`).toBe(expected[i].samples);
        expect(res.hash, `${backend} sentence #${i} FNV-1a hash`).toBe(expected[i].hash);
      }
    });

    runner(`${backend}: streaming synthesizeStream() matches reference PCM bit-for-bit`, async () => {
      const engine = await VeloxEngine.create({ backend });

      // Spot-check short, medium, and long utterances via tile-by-tile streaming
      for (const i of [0, 7, 19, 34, 49]) {
        const pcm16Parts: Int16Array[] = [];
        let chunks = 0;
        let sawFinal = false;

        for await (const chunk of engine.synthesizeStream(sentences[i], { seed: DEFAULT_SEED })) {
          expect(chunk.sampleRate).toBe(SAMPLE_RATE);
          expect(chunk.chunkIndex).toBe(chunks);
          expect(chunk.pcm.length).toBe(chunk.pcm16.length);
          if (chunks === 0) {
            expect(chunk.ttfaMs).toBeDefined();
            expect(chunk.ttfaMs!).toBeGreaterThanOrEqual(0);
          } else {
            expect(chunk.ttfaMs).toBeUndefined();
          }
          if (chunk.isFinal) {
            expect(sawFinal).toBe(false);
            sawFinal = true;
          }
          pcm16Parts.push(chunk.pcm16);
          chunks++;
        }

        expect(chunks).toBeGreaterThan(1);
        expect(sawFinal).toBe(true);
        const { samples, hash } = fnv1aInt16(pcm16Parts);
        expect(samples).toBe(expected[i].samples);
        expect(hash).toBe(expected[i].hash);
      }
    });
  }

  it('synthesize() returns valid normalized Float32 PCM matching Int16 output', async () => {
    const engine = await VeloxEngine.create({ backend: 'auto' });
    const res = engine.synthesize(sentences[0], { seed: DEFAULT_SEED });
    expect(res.sampleRate).toBe(SAMPLE_RATE);
    expect(res.pcm.length).toBe(expected[0].samples);
    expect(res.pcm16.length).toBe(expected[0].samples);
    expect(res.audioSec).toBeCloseTo(expected[0].samples / SAMPLE_RATE, 4);
    expect(res.xRealtime).toBeGreaterThan(10);

    let peak = 0;
    for (let i = 0; i < res.pcm.length; i++) {
      const v = Math.abs(res.pcm[i]);
      if (v > peak) peak = v;
      expect(res.pcm[i]).toBeCloseTo(res.pcm16[i] / 32768, 5);
    }
    expect(peak).toBeGreaterThan(0.05);
    expect(peak).toBeLessThanOrEqual(1.0);
  });
});
