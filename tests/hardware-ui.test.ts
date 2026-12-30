// SPDX-License-Identifier: Apache-2.0
// Unit tests for demo tactile hardware controls and real-time PCM formant spectrum analyzer

import { describe, expect, it } from 'vitest';
import { computeDragDetentIndex, detentIndexToAngle } from '../demo/src/controls.ts';
import { computePeakNormGain } from '../demo/src/haptics.ts';
import {
  SPECTRUM_BANDS,
  SPECTRUM_HOP,
  extractFormantFrames,
} from '../demo/src/spectrum.ts';

describe('Rotary dial detent math', () => {
  it('maps discrete speed stops symmetrically from -135 deg to +135 deg', () => {
    expect(detentIndexToAngle(0, 6, -135, 135)).toBe(-135);
    expect(detentIndexToAngle(5, 6, -135, 135)).toBe(135);
    expect(detentIndexToAngle(3, 6, -135, 135)).toBeCloseTo(27, 5);
    // Clamps out-of-range indices safely
    expect(detentIndexToAngle(-4, 6, -135, 135)).toBe(-135);
    expect(detentIndexToAngle(99, 6, -135, 135)).toBe(135);
  });

  it('computes clamped drag detent steps cleanly', () => {
    expect(computeDragDetentIndex(3, 0, 22, 6)).toBe(3);
    expect(computeDragDetentIndex(3, 24, 22, 6)).toBe(4);
    expect(computeDragDetentIndex(3, 200, 22, 6)).toBe(5);
    expect(computeDragDetentIndex(3, -50, 22, 6)).toBe(1);
    expect(computeDragDetentIndex(3, -500, 22, 6)).toBe(0);
  });
});

describe('Real-time PCM formant spectrum extraction', () => {
  it('returns zero energy for silence and peaks cleanly near a 680 Hz vowel formant', () => {
    const silence = new Float32Array(SPECTRUM_HOP * 2);
    const silentFrames = extractFormantFrames(silence);
    expect(silentFrames.length).toBe(SPECTRUM_BANDS * 2);
    expect(silentFrames.every((v) => v === 0)).toBe(true);

    // Synthesize a 680 Hz sine wave (center of band 2 at 24 kHz)
    const tone = new Float32Array(SPECTRUM_HOP * 2);
    for (let i = 0; i < tone.length; i++) {
      tone[i] = 0.6 * Math.sin((2 * Math.PI * 680 * i) / 24000);
    }
    const frames = extractFormantFrames(tone);
    const band2 = frames[2];
    const band7 = frames[7];
    expect(band2).toBeGreaterThan(150);
    expect(band2).toBeGreaterThan(band7 * 3);
  });
});

describe('Tactile soundpack peak normalization', () => {
  it('boosts quiet switch recordings cleanly without clipping or over-amplifying silence', () => {
    const quiet = Float32Array.from([0, 0.083, -0.04, 0.02]);
    expect(computePeakNormGain(quiet, 0.85, 6.0)).toBe(6.0);

    const medium = Float32Array.from([0, 0.34, -0.2, 0.1]);
    expect(computePeakNormGain(medium, 0.85, 6.0)).toBeCloseTo(2.5, 4);

    const silence = new Float32Array(32);
    expect(computePeakNormGain(silence, 0.85, 6.0)).toBe(1);
  });
});
