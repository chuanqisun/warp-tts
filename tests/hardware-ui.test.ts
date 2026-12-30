// SPDX-License-Identifier: Apache-2.0
// Unit tests for demo tactile hardware controls, AnalyserNode vocal band mapping, and SFX normalization

import { describe, expect, it } from 'vitest';
import {
  computeDragDetentIndex,
  detentIndexToAngle,
  pointerAngleToDetentIndex,
} from '../demo/src/controls.ts';
import { computePeakNormGain } from '../demo/src/haptics.ts';
import {
  SPECTRUM_COLS,
  computeLatencyLcdLayout,
  formatTelemetryDigits,
  mapFftBinsToBands,
} from '../demo/src/spectrum.ts';

describe('Rotary dial detent math', () => {
  it('maps discrete speed stops symmetrically from -135 deg to +135 deg', () => {
    expect(detentIndexToAngle(0, 6, -135, 135)).toBe(-135);
    expect(detentIndexToAngle(5, 6, -135, 135)).toBe(135);
    expect(detentIndexToAngle(3, 6, -135, 135)).toBeCloseTo(27, 5);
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

  it('tracks circular pointer angles around the dial without 6-o-clock wrap jumps', () => {
    expect(pointerAngleToDetentIndex(-40, 40, 6, 3)).toBe(0);
    expect(pointerAngleToDetentIndex(-40, 0, 6, 3)).toBe(1);
    expect(pointerAngleToDetentIndex(-18, -36, 6, 3)).toBe(2);
    expect(pointerAngleToDetentIndex(18, -36, 6, 2)).toBe(3);
    expect(pointerAngleToDetentIndex(40, 0, 6, 3)).toBe(4);
    expect(pointerAngleToDetentIndex(40, 40, 6, 3)).toBe(5);
    expect(pointerAngleToDetentIndex(-4, 40, 6, 5)).toBe(5);
    expect(pointerAngleToDetentIndex(4, 40, 6, 0)).toBe(0);
    expect(pointerAngleToDetentIndex(2, 2, 6, 3)).toBe(3);
  });
});

describe('AnalyserNode vocal spectrum band mapper', () => {
  it('returns zero levels for silence and peaks cleanly near a 680 Hz formant bin', () => {
    const fftSize = 512;
    const sampleRate = 48000;
    const bins = new Uint8Array(fftSize / 2);

    const silent = mapFftBinsToBands(bins, sampleRate, fftSize);
    expect(silent.length).toBe(SPECTRUM_COLS);
    expect(silent.every((v) => v === 0)).toBe(true);

    // Inject strong energy at ~680 Hz (bin ~7 at 93.75 Hz/bin)
    const targetBin = Math.round(680 / (sampleRate / fftSize));
    bins[targetBin] = 240;
    const bands = mapFftBinsToBands(bins, sampleRate, fftSize);

    let maxIdx = 0;
    for (let i = 1; i < bands.length; i++) {
      if (bands[i] > bands[maxIdx]) maxIdx = i;
    }
    expect(bands[maxIdx]).toBeGreaterThan(0.7);
    expect(maxIdx).toBeGreaterThanOrEqual(4);
    expect(maxIdx).toBeLessThanOrEqual(8);
    expect(bands[SPECTRUM_COLS - 1]).toBe(0);
  });

  it('formats 7-segment rate and latency telemetry digits cleanly across ranges', () => {
    expect(formatTelemetryDigits(1.5, null)).toEqual({
      rateChars: ['1', '5', '0'],
      rateDotAfter: 0,
      latChars: [' ', '-', '-'],
      latDotAfter: -1,
    });
    expect(formatTelemetryDigits(2.35, 0.64)).toEqual({
      rateChars: ['2', '3', '5'],
      rateDotAfter: 0,
      latChars: [' ', '0', '6'],
      latDotAfter: 1,
    });
    expect(formatTelemetryDigits(4.0, 9.96)).toEqual({
      rateChars: ['4', '0', '0'],
      rateDotAfter: 0,
      latChars: [' ', '1', '0'],
      latDotAfter: -1,
    });
    expect(formatTelemetryDigits(4.0, 19.4)).toEqual({
      rateChars: ['4', '0', '0'],
      rateDotAfter: 0,
      latChars: [' ', '1', '9'],
      latDotAfter: -1,
    });
  });

  it('keeps latency 7-segment digit pitch uniform and layout-stable for decimal and integer values', () => {
    for (const [w, h] of [
      [258, 32],
      [164, 26],
    ] as const) {
      const a = computeLatencyLcdLayout(w, h);
      const b = computeLatencyLcdLayout(w, h);
      expect(a).toEqual(b);
      expect(a.digitXs[1] - a.digitXs[0]).toBeCloseTo(a.digitXs[2] - a.digitXs[1], 6);
      expect(a.dotX).toBeGreaterThan(a.digitXs[1]);
      expect(a.dotX + a.dotSize).toBeLessThan(a.digitXs[2]);
      expect(a.unitX).toBeGreaterThan(a.digitXs[2]);
    }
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
