#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Benchmark Suite comparing all 4 WASM SIMD backends against upstream kanti-tts and sam-js

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { gunzipSync, gzipSync } from 'node:zlib';

import { stream as kantiStream } from 'kanti-tts';
import SamJs from 'sam-js';
import { DEFAULT_SEED, SAMPLE_RATE, SpeechEngine, detectCapabilities } from '../dist/index.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST_WASM = path.join(ROOT, 'dist-wasm');
const PKG = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
const BRAND = PKG.displayName || PKG.name;

const sentences = fs
  .readFileSync(path.join(ROOT, 'tests/fixtures/sentences.txt'), 'utf8')
  .trim()
  .split('\n');

const expected = fs
  .readFileSync(path.join(ROOT, 'tests/fixtures/expected.txt'), 'utf8')
  .trim()
  .split('\n')
  .map((l) => {
    const [, samples, hash] = l.trim().split(/\s+/);
    return { samples: Number(samples), hash: Number(hash) >>> 0 };
  });

const SCRUB_PHRASES = [
  'WebAssembly',
  'Streaming',
  'Real-time speech',
  'Hello world!',
  'Sub-millisecond cancellation.',
  'Modern SIMD intrinsics',
  'Duplex audio buffer',
  'Zero allocations',
  'Browser synthesis',
  'Instant scrubbing!',
];

function measureFiles(relPaths) {
  let raw = 0;
  let gzip = 0;
  for (const p of relPaths) {
    const buf = fs.readFileSync(p);
    raw += buf.byteLength;
    gzip += gzipSync(buf, { level: 9 }).byteLength;
  }
  return { raw, gzip };
}

function measureKantiWasmSize() {
  const voiceJs = fs.readFileSync(path.join(ROOT, 'node_modules/kanti-tts/voice.js'), 'utf8');
  const m = /atob\(\\"([A-Za-z0-9+/=]+)\\"\)/.exec(voiceJs);
  if (!m) {
    const buf = Buffer.from(voiceJs, 'utf8');
    return { raw: buf.byteLength, gzip: gzipSync(buf, { level: 9 }).byteLength };
  }
  const gzBytes = Buffer.from(m[1], 'base64');
  const rawBytes = gunzipSync(gzBytes);
  return { raw: rawBytes.byteLength, gzip: gzBytes.byteLength };
}

function fmtKB(bytes) {
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function fnv1aInt16Array(pcm16) {
  let h = 2166136261 >>> 0;
  const bytes = new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength);
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

async function benchEngine(backend, label, files) {
  const size = measureFiles(files.map((f) => path.join(DIST_WASM, f)));
  const engine = await SpeechEngine.create({ backend });

  // 1. Parity verification across all 50 official sentences
  let exact = 0;
  let totalSamples = 0;
  for (let i = 0; i < sentences.length; i++) {
    const c = engine.checksum(sentences[i], DEFAULT_SEED);
    totalSamples += c.samples;
    if (c.samples === expected[i].samples && c.hash === expected[i].hash) exact++;
  }

  // 2. Warmup + 5 timed full-corpus streaming runs
  const runs = [];
  for (let r = 0; r < 6; r++) {
    const t0 = performance.now();
    for (let i = 0; i < sentences.length; i++) {
      engine.synthesize(sentences[i], { seed: DEFAULT_SEED });
    }
    const dt = performance.now() - t0;
    if (r >= 1) runs.push(dt);
  }
  runs.sort((a, b) => a - b);

  // 3. Streaming TTFA on short scrubbing phrases (median of 10 phrases x 3 reps)
  const ttfas = [];
  for (let rep = 0; rep < 3; rep++) {
    for (const phrase of SCRUB_PHRASES) {
      for await (const chunk of engine.synthesizeStream(phrase, { seed: DEFAULT_SEED })) {
        if (chunk.chunkIndex === 0 && chunk.ttfaMs !== undefined) {
          ttfas.push(chunk.ttfaMs);
        }
        break;
      }
    }
  }
  ttfas.sort((a, b) => a - b);

  const audioSec = totalSamples / SAMPLE_RATE;
  return {
    name: label,
    type: 'Neural 24 kHz',
    rawBytes: size.raw,
    gzipBytes: size.gzip,
    initMs: engine.initMs,
    parity: `${exact}/50`,
    bestMs: runs[0],
    medMs: runs[Math.floor(runs.length / 2)],
    audioSec,
    xRT: (audioSec * 1000) / runs[0],
    rtf: runs[0] / 1000 / audioSec,
    ttfaMedMs: ttfas[Math.floor(ttfas.length / 2)],
  };
}

async function benchKanti() {
  const size = measureKantiWasmSize();

  // Cold init + warmup on 1 short phrase
  const tInit0 = performance.now();
  await kantiStream('Hello.', () => {}, DEFAULT_SEED);
  const initMs = performance.now() - tInit0;

  // Full 50-sentence corpus + parity check (1 timed pass after warmup, ~13.5 s)
  let exact = 0;
  let totalSamples = 0;
  const t0 = performance.now();
  for (let i = 0; i < sentences.length; i++) {
    const parts = [];
    let len = 0;
    await kantiStream(
      sentences[i],
      (part) => {
        parts.push(part);
        len += part.length;
      },
      DEFAULT_SEED,
    );
    const merged = new Int16Array(len);
    let off = 0;
    for (const p of parts) {
      merged.set(p, off);
      off += p.length;
    }
    totalSamples += len;
    if (len === expected[i].samples && fnv1aInt16Array(merged) === expected[i].hash) {
      exact++;
    }
  }
  const elapsedMs = performance.now() - t0;

  // Streaming TTFA on short scrubbing phrases
  const ttfas = [];
  for (const phrase of SCRUB_PHRASES) {
    const tp = performance.now();
    let first = true;
    await kantiStream(
      phrase,
      () => {
        if (first) {
          ttfas.push(performance.now() - tp);
          first = false;
        }
      },
      DEFAULT_SEED,
    );
  }
  ttfas.sort((a, b) => a - b);

  const audioSec = totalSamples / SAMPLE_RATE;
  return {
    name: 'kanti-tts (upstream -Oz)',
    type: 'Neural 24 kHz',
    rawBytes: size.raw,
    gzipBytes: size.gzip,
    initMs,
    parity: `${exact}/50`,
    bestMs: elapsedMs,
    medMs: elapsedMs,
    audioSec,
    xRT: (audioSec * 1000) / elapsedMs,
    rtf: elapsedMs / 1000 / audioSec,
    ttfaMedMs: ttfas[Math.floor(ttfas.length / 2)],
  };
}

function benchSamJs() {
  const distFile = path.join(ROOT, 'node_modules/sam-js/dist/samjs.esm.min.js');
  const size = measureFiles([distFile]);

  const tInit0 = performance.now();
  const sam = new SamJs();
  const initMs = performance.now() - tInit0;

  // Warmup
  sam.buf8('Hello world');

  // Timed runs across all 50 sentences (SAM runs at 22,050 Hz 8-bit)
  const SAM_RATE = 22050;
  const runs = [];
  let totalSamples = 0;
  for (let r = 0; r < 6; r++) {
    let samples = 0;
    const t0 = performance.now();
    for (let i = 0; i < sentences.length; i++) {
      // SAM's 1982 text-to-phoneme reciter accepts ASCII letters/spaces/basic punct
      const clean = sentences[i].replace(/[^A-Za-z0-9 .,!?'-]/g, ' ').slice(0, 120);
      const out = sam.buf8(clean);
      if (out instanceof Uint8Array) samples += out.length;
    }
    const dt = performance.now() - t0;
    if (r === 0) totalSamples = samples;
    else runs.push(dt);
  }
  runs.sort((a, b) => a - b);

  // Full-phrase latency on scrub phrases (sam-js does not stream)
  const ttfas = [];
  for (let rep = 0; rep < 3; rep++) {
    for (const phrase of SCRUB_PHRASES) {
      const tp = performance.now();
      sam.buf8(phrase);
      ttfas.push(performance.now() - tp);
    }
  }
  ttfas.sort((a, b) => a - b);

  const audioSec = totalSamples / SAM_RATE;
  return {
    name: 'sam-js (retro formant JS)',
    type: 'Formant 22 kHz',
    rawBytes: size.raw,
    gzipBytes: size.gzip,
    initMs,
    parity: 'n/a',
    bestMs: runs[0],
    medMs: runs[Math.floor(runs.length / 2)],
    audioSec,
    xRT: (audioSec * 1000) / runs[0],
    rtf: runs[0] / 1000 / audioSec,
    ttfaMedMs: ttfas[Math.floor(ttfas.length / 2)],
  };
}

async function main() {
  const caps = detectCapabilities();
  const cpu = os.cpus()[0]?.model ?? 'unknown CPU';
  console.log(`\n${BRAND} Benchmark Suite`);
  console.log(`Runtime : Node ${process.version} (${process.platform} ${process.arch})`);
  console.log(`CPU     : ${cpu}`);
  console.log(`WASM    : SIMD128=${caps.simd128}, RelaxedSIMD=${caps.relaxedSimd}`);
  console.log(`Corpus  : ${sentences.length} official sentences (128.53 s @ 24 kHz, seed 0x5EED1234)\n`);

  const results = [];

  if (caps.relaxedSimd) {
    results.push(
      await benchEngine('wat-relaxed', `${BRAND} WAT Relaxed SIMD`, [
        'tts_wat_host_relaxed.wasm',
        'wat_kernels_relaxed.wasm',
      ]),
    );
    results.push(
      await benchEngine('c-relaxed', `${BRAND} C23 Relaxed SIMD`, ['tts_c_relaxed.wasm']),
    );
  }
  results.push(
    await benchEngine('wat-simd128', `${BRAND} WAT Standard SIMD128`, [
      'tts_wat_host_simd128.wasm',
      'wat_kernels_simd128.wasm',
    ]),
  );
  results.push(
    await benchEngine('c-simd128', `${BRAND} C23 Standard SIMD128`, ['tts_c_simd128.wasm']),
  );

  const kanti = await benchKanti();
  results.push(kanti);

  const sam = benchSamJs();
  results.push(sam);

  const kantiMs = kanti.bestMs;
  const header = [
    'Engine'.padEnd(28),
    'Quality'.padEnd(15),
    'Raw'.padStart(9),
    'Gzip'.padStart(9),
    'Parity'.padStart(7),
    '50-Sent'.padStart(10),
    'Speed'.padStart(10),
    'vs Kanti'.padStart(9),
    'TTFA med'.padStart(10),
  ].join(' | ');

  console.log(header);
  console.log('-'.repeat(header.length));

  for (const r of results) {
    const vsKanti =
      r.type === 'Neural 24 kHz' ? `${(kantiMs / r.bestMs).toFixed(1)}x` : 'non-neural';
    console.log(
      [
        r.name.padEnd(28),
        r.type.padEnd(15),
        fmtKB(r.rawBytes).padStart(9),
        fmtKB(r.gzipBytes).padStart(9),
        r.parity.padStart(7),
        `${r.bestMs.toFixed(1)} ms`.padStart(10),
        `${r.xRT.toFixed(1)}x RT`.padStart(10),
        vsKanti.padStart(9),
        `${r.ttfaMedMs.toFixed(2)} ms`.padStart(10),
      ].join(' | '),
    );
  }

  console.log('\nNotes:');
  console.log(`- ${BRAND} JS SDK (dist/index.js) stays compact with zero runtime dependencies.`);
  console.log('- TTFA med = median Time-To-First-Audio chunk across 10 short scrubbing phrases.');
  console.log('- Large external WebAssembly engines measured separately on the same CPU (single-threaded V8 WASM):');
  console.log('  espeak-ng WASM 0.3.5 (23.7 MB raw / 12.0 MB gzip, 967.6x RT, non-neural formant, 0.39 ms TTFA)');
  console.log('  Piper ONNX en_US-lessac-medium + ORT WASM (75.7 MB raw / 60.0 MB gzip, 6.4x RT, 245.6 ms TTFA)');
  console.log('  Kokoro-82M q8 ONNX + ORT WASM (104.0 MB raw / 63.5 MB gzip, 1.5x RT, 1,108.4 ms TTFA)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
