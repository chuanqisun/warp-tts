// SPDX-License-Identifier: Apache-2.0
// Real-time hot-pink dot-matrix vocal formant spectrum driven by actual synthesized 24 kHz PCM.

import {
  SAMPLE_RATE,
  type AudioPlayer,
  type ClipPosition,
  type LoadClipOptions,
  type TimelinePosition,
} from 'warp-tts';
import type { ScrubPlayerTarget } from './scrubber.ts';

export const SPECTRUM_BANDS = 8;
export const SPECTRUM_HOP = 256; // ~10.67 ms per frame at 24 kHz

// Vocal formant & sibilance center frequencies (Hz): F0 -> F1 -> F2 -> F3 -> fricatives
const BAND_FREQS_HZ = [190, 380, 680, 1120, 1750, 2550, 3700, 5400] as const;
const GOERTZEL_COEFFS = BAND_FREQS_HZ.map(
  (hz) => 2 * Math.cos((2 * Math.PI * hz) / SAMPLE_RATE),
);
const BAND_WEIGHTS = [0.85, 1.0, 1.15, 1.35, 1.55, 1.75, 2.0, 2.3] as const;

/**
 * Extract compact 8-band vocal formant envelopes (0..255 per band) from 24 kHz mono PCM.
 * Each hop of 256 samples (~10.7 ms) packs into 8 Uint8 values (~750 bytes/sec of speech).
 */
export function extractFormantFrames(pcm: Float32Array): Uint8Array {
  const numFrames = Math.ceil(pcm.length / SPECTRUM_HOP);
  const out = new Uint8Array(numFrames * SPECTRUM_BANDS);
  const n = SPECTRUM_HOP;

  for (let f = 0; f < numFrames; f++) {
    const start = f * SPECTRUM_HOP;
    const len = Math.min(n, pcm.length - start);
    if (len < 16) continue;

    // Quick RMS gate to avoid useless work on digital silence
    let energy = 0;
    for (let i = 0; i < len; i++) {
      const s = pcm[start + i];
      energy += s * s;
    }
    const rms = Math.sqrt(energy / len);
    if (rms < 1e-4) continue;

    const base = f * SPECTRUM_BANDS;
    for (let b = 0; b < SPECTRUM_BANDS; b++) {
      const coeff = GOERTZEL_COEFFS[b];
      let s1 = 0;
      let s2 = 0;
      for (let i = 0; i < len; i++) {
        // Lightweight triangular window trims spectral leakage
        const w = 1 - Math.abs((2 * i) / len - 1);
        const s0 = pcm[start + i] * w + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
      }
      const power = Math.max(0, s1 * s1 + s2 * s2 - coeff * s1 * s2);
      const mag = (Math.sqrt(power) / (len * 0.42)) * BAND_WEIGHTS[b];
      // Blend narrowband formant magnitude with local broadband speech energy so vowels reach 5-7 rows
      const boosted = mag * 46 + rms * 2.4 * (0.45 + 0.55 * (1 - b / SPECTRUM_BANDS));
      const norm = Math.min(1, Math.pow(Math.log1p(boosted) / Math.log1p(6.5), 0.82));
      out[base + b] = Math.max(0, Math.min(255, Math.round(norm * 255)));
    }
  }
  return out;
}

function concatUint8(a: Uint8Array | null, b: Uint8Array): Uint8Array {
  if (!a || a.length === 0) return b;
  const merged = new Uint8Array(a.length + b.length);
  merged.set(a, 0);
  merged.set(b, a.length);
  return merged;
}

export interface SpectrumSample {
  readonly bands: Float32Array;
  readonly active: boolean;
  readonly warping: boolean;
  readonly rate: number;
}

/**
 * Non-invasive proxy around `AudioPlayer` that captures compact 8-band spectral frames
 * before PCM buffers are transferred to the AudioWorklet, keeping core `src/` untouched.
 */
export class AudioMeterBridge implements ScrubPlayerTarget {
  private readonly inner: AudioPlayer;
  private timelineFrames: Array<Uint8Array | null> = [];
  private clipFrames: Uint8Array | null = null;
  private activeSource: 'none' | 'timeline' | 'clip' = 'none';
  private curSentence = -1;
  private curSample = 0;
  private playing = false;
  private warping = false;
  private rate = 1;
  private readonly liveBands = new Float32Array(SPECTRUM_BANDS);

  constructor(inner: AudioPlayer) {
    this.inner = inner;

    this.inner.onTimelinePosition((pos: TimelinePosition) => {
      this.activeSource = 'timeline';
      this.curSentence = pos.sentenceIndex;
      this.curSample = pos.localSample;
      this.playing = pos.playing;
      this.warping = pos.warping;
      this.rate = pos.rate;
    });
    this.inner.onTimelineEnded(() => {
      if (this.activeSource === 'timeline') {
        this.playing = false;
        this.warping = false;
      }
    });
    this.inner.onClipPosition((pos: ClipPosition) => {
      this.activeSource = 'clip';
      this.curSample = pos.sample;
      this.playing = pos.playing;
      this.warping = false;
      this.rate = pos.rate;
    });
    this.inner.onClipEnded(() => {
      if (this.activeSource === 'clip') {
        this.playing = false;
        this.warping = false;
      }
    });
    this.inner.onStateChange(({ playing }) => {
      if (!playing) {
        this.playing = false;
        this.warping = false;
      }
    });
  }

  get isReady(): boolean {
    return this.inner.isReady;
  }

  sampleSpectrum(): SpectrumSample {
    if (!this.playing) {
      this.liveBands.fill(0);
      return { bands: this.liveBands, active: false, warping: false, rate: this.rate };
    }

    const frames =
      this.activeSource === 'timeline'
        ? (this.timelineFrames[this.curSentence] ?? null)
        : this.activeSource === 'clip'
          ? this.clipFrames
          : null;

    if (!frames || frames.length < SPECTRUM_BANDS) {
      this.liveBands.fill(0);
      return { bands: this.liveBands, active: this.playing, warping: this.warping, rate: this.rate };
    }

    const maxFrame = Math.floor(frames.length / SPECTRUM_BANDS) - 1;
    const frameIdx = Math.max(0, Math.min(maxFrame, Math.floor(this.curSample / SPECTRUM_HOP)));
    const base = frameIdx * SPECTRUM_BANDS;
    for (let b = 0; b < SPECTRUM_BANDS; b++) {
      this.liveBands[b] = frames[base + b] / 255;
    }
    return {
      bands: this.liveBands,
      active: true,
      warping: this.warping,
      rate: this.rate,
    };
  }

  // ---- Forwarded ScrubPlayerTarget methods ----

  loadClip(options: LoadClipOptions): void {
    this.clipFrames =
      options.samples && options.samples.length > 0
        ? extractFormantFrames(options.samples)
        : null;
    this.inner.loadClip(options);
  }

  appendClip(clipId: number, samples: Float32Array, isFinal?: boolean, transfer?: boolean): void {
    if (samples.length > 0) {
      this.clipFrames = concatUint8(this.clipFrames, extractFormantFrames(samples));
    }
    this.inner.appendClip(clipId, samples, isFinal, transfer);
  }

  finalizeClip(clipId: number): void {
    this.inner.finalizeClip(clipId);
  }

  seekClip(clipId: number, sample: number, crossfadeMs?: number, rate?: number): void {
    this.curSample = sample;
    this.inner.seekClip(clipId, sample, crossfadeMs, rate);
  }

  setPlaybackRate(rate: number): void {
    this.rate = rate;
    this.inner.setPlaybackRate(rate);
  }

  stopClip(fadeMs?: number): void {
    this.playing = false;
    this.warping = false;
    this.inner.stopClip(fadeMs);
  }

  onClipPosition(listener: (pos: ClipPosition) => void): () => void {
    return this.inner.onClipPosition(listener);
  }

  onClipEnded(listener: (clipId: number) => void): () => void {
    return this.inner.onClipEnded(listener);
  }

  resetTimeline(
    timelineId: number,
    sentenceCount: number,
    baseRate?: number,
    crossfadeMs?: number,
  ): void {
    this.timelineFrames = new Array<Uint8Array | null>(sentenceCount).fill(null);
    this.curSentence = -1;
    this.curSample = 0;
    this.inner.resetTimeline(timelineId, sentenceCount, baseRate, crossfadeMs);
  }

  setTimelineSentence(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    final?: boolean,
    transfer?: boolean,
  ): void {
    if (sentenceIndex >= 0 && samples.length > 0) {
      this.timelineFrames[sentenceIndex] = extractFormantFrames(samples);
    }
    this.inner.setTimelineSentence(timelineId, sentenceIndex, samples, final, transfer);
  }

  appendTimelineSentence(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    final?: boolean,
    expectedSamples?: number,
    transfer?: boolean,
  ): void {
    if (sentenceIndex >= 0 && samples.length > 0) {
      this.timelineFrames[sentenceIndex] = concatUint8(
        this.timelineFrames[sentenceIndex] ?? null,
        extractFormantFrames(samples),
      );
    }
    this.inner.appendTimelineSentence(
      timelineId,
      sentenceIndex,
      samples,
      final,
      expectedSamples,
      transfer,
    );
  }

  setTimelineTarget(
    timelineId: number,
    sentenceIndex: number,
    localSample: number,
    mode?: 'glide' | 'snap',
    crossfadeMs?: number,
    baseRate?: number,
  ): void {
    this.inner.setTimelineTarget(timelineId, sentenceIndex, localSample, mode, crossfadeMs, baseRate);
  }

  setTimelineBaseRate(rate: number): void {
    this.inner.setTimelineBaseRate(rate);
  }

  stopTimeline(fadeMs?: number): void {
    this.playing = false;
    this.warping = false;
    this.inner.stopTimeline(fadeMs);
  }

  onTimelinePosition(listener: (pos: TimelinePosition) => void): () => void {
    return this.inner.onTimelinePosition(listener);
  }

  onTimelineEnded(listener: (timelineId: number) => void): () => void {
    return this.inner.onTimelineEnded(listener);
  }

  onTimelineNeedSentence(listener: (timelineId: number, sentenceIndex: number) => void): () => void {
    return this.inner.onTimelineNeedSentence(listener);
  }
}

/**
 * Renders the Module 04 inspired glowing hot-pink dot-matrix formant spectrum onto a `<canvas>`.
 */
export class DotMatrixSpectrum {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly meter: AudioMeterBridge;
  private readonly cols = 24;
  private readonly rows = 7;
  private readonly smoothed: Float32Array;
  private readonly peaks: Float32Array;
  private rafId: number | null = null;
  private phase = 0;

  constructor(canvas: HTMLCanvasElement, meter: AudioMeterBridge) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.meter = meter;
    this.smoothed = new Float32Array(this.cols);
    this.peaks = new Float32Array(this.cols);
    this.resize();
  }

  resize(): void {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width || 168));
    const h = Math.max(24, Math.round(rect.height || 34));
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    this.ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  start(): void {
    if (this.rafId !== null) return;
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      this.draw();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private draw(): void {
    const ctx = this.ctx;
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;
    if (w <= 0 || h <= 0) return;

    const sample = this.meter.sampleSpectrum();
    this.phase += sample.warping ? 0.42 : sample.active ? 0.14 : 0.03;

    // Interpolate 8 formant bands across 24 LED columns with sculpted symmetry & organic shimmer
    for (let c = 0; c < this.cols; c++) {
      let target = 0;
      if (sample.active) {
        const pos = (c / (this.cols - 1)) * (SPECTRUM_BANDS - 1);
        const i0 = Math.floor(pos);
        const i1 = Math.min(SPECTRUM_BANDS - 1, i0 + 1);
        const frac = pos - i0;
        const interp = sample.bands[i0] * (1 - frac) + sample.bands[i1] * frac;
        const warpRipple = sample.warping
          ? 0.22 * (0.5 + 0.5 * Math.sin(this.phase * 2.1 - c * 0.55 * Math.sign(sample.rate || 1)))
          : 0;
        target = Math.min(1, interp * 1.08 + warpRipple);
      }

      const prev = this.smoothed[c];
      const alpha = target > prev ? 0.46 : 0.16;
      const next = prev + (target - prev) * alpha;
      this.smoothed[c] = next < 0.01 ? 0 : next;

      if (next >= this.peaks[c]) {
        this.peaks[c] = next;
      } else {
        this.peaks[c] = Math.max(0, this.peaks[c] - 0.018);
      }
    }

    ctx.clearRect(0, 0, w, h);

    const padX = 2;
    const padY = 2;
    const cellW = (w - padX * 2) / this.cols;
    const cellH = (h - padY * 2) / this.rows;
    const radius = Math.max(1.1, Math.min(cellW, cellH) * 0.34);

    for (let c = 0; c < this.cols; c++) {
      const litRows = Math.round(this.smoothed[c] * this.rows);
      const peakRow = this.peaks[c] > 0.14 ? Math.min(this.rows - 1, Math.floor(this.peaks[c] * this.rows)) : -1;
      const cx = padX + (c + 0.5) * cellW;

      for (let r = 0; r < this.rows; r++) {
        // r = 0 is bottom row, rows - 1 is top row
        const cy = h - padY - (r + 0.5) * cellH;
        const isLit = r < litRows;
        const isPeak = !isLit && r === peakRow;

        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);

        if (isLit) {
          const hotness = r / Math.max(1, this.rows - 1);
          ctx.fillStyle = hotness > 0.72 ? '#ff69b4' : '#ff2e93';
          ctx.shadowColor = 'rgba(255, 46, 147, 0.75)';
          ctx.shadowBlur = hotness > 0.5 ? 5 : 2.5;
          ctx.fill();
          ctx.shadowBlur = 0;
        } else if (isPeak) {
          ctx.fillStyle = 'rgba(255, 130, 192, 0.85)';
          ctx.fill();
        } else {
          ctx.fillStyle = 'rgba(255, 46, 147, 0.11)';
          ctx.fill();
        }
      }
    }
  }
}
