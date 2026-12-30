// SPDX-License-Identifier: Apache-2.0
// Real-time vintage monochrome reflective TN LCD sound-level meter driven by synthesized 24 kHz PCM.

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
 * Renders a hyper-realistic vintage monochrome reflective TN LCD segmented sound-level
 * & vocal spectrum meter onto a `<canvas>` (zero accent color, physical backplane shadow).
 */
export class VintageLcdMeter {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly meter: AudioMeterBridge;
  private readonly cols = 16;
  private readonly rows = 6;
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
    const w = Math.max(120, Math.round(rect.width || 196));
    const h = Math.max(26, Math.round(rect.height || 36));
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

    let maxPeak = 0;
    for (let c = 0; c < this.cols; c++) {
      let target = 0;
      if (sample.active) {
        const pos = (c / (this.cols - 1)) * (SPECTRUM_BANDS - 1);
        const i0 = Math.floor(pos);
        const i1 = Math.min(SPECTRUM_BANDS - 1, i0 + 1);
        const frac = pos - i0;
        const interp = sample.bands[i0] * (1 - frac) + sample.bands[i1] * frac;
        const warpRipple = sample.warping
          ? 0.2 * (0.5 + 0.5 * Math.sin(this.phase * 2.1 - c * 0.65 * Math.sign(sample.rate || 1)))
          : 0;
        target = Math.min(1, interp * 1.06 + warpRipple);
      }

      const prev = this.smoothed[c];
      const alpha = target > prev ? 0.5 : 0.16;
      const next = prev + (target - prev) * alpha;
      this.smoothed[c] = next < 0.01 ? 0 : next;

      if (next >= this.peaks[c]) {
        this.peaks[c] = next;
      } else {
        this.peaks[c] = Math.max(0, this.peaks[c] - 0.016);
      }
      if (this.peaks[c] > maxPeak) maxPeak = this.peaks[c];
    }

    // 1. Reflective vintage silvery-olive twisted-nematic LCD substrate
    const bg = ctx.createLinearGradient(0, 0, w * 0.35, h);
    bg.addColorStop(0, '#9fa998');
    bg.addColorStop(0.55, '#8f9a88');
    bg.addColorStop(1, '#818c7b');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle reflective metallic horizontal scan sheen
    const sheen = ctx.createLinearGradient(0, 0, w, h);
    sheen.addColorStop(0, 'rgba(255, 255, 245, 0.14)');
    sheen.addColorStop(0.32, 'rgba(255, 255, 245, 0.02)');
    sheen.addColorStop(0.68, 'rgba(0, 0, 0, 0.0)');
    sheen.addColorStop(1, 'rgba(0, 0, 0, 0.08)');
    ctx.fillStyle = sheen;
    ctx.fillRect(0, 0, w, h);

    // 2. Layout: left annunciator column (LVL / PK) + 16x6 crisp rectangular LCD bar segments
    const leftReserve = w >= 150 ? 22 : 4;
    const padR = 5;
    const padTop = 4;
    const padBot = 5;
    const gridW = w - leftReserve - padR;
    const gridH = h - padTop - padBot;

    const gapX = 2;
    const gapY = 1.6;
    const segW = Math.max(2, (gridW - gapX * (this.cols - 1)) / this.cols);
    const segH = Math.max(1.8, (gridH - gapY * (this.rows - 1)) / this.rows);

    const INK_ON = 'rgba(20, 29, 20, 0.9)';
    const INK_PEAK = 'rgba(20, 29, 20, 0.68)';
    const INK_SHADOW = 'rgba(18, 28, 16, 0.22)';
    const INK_GHOST = 'rgba(20, 30, 18, 0.11)';

    // Left vintage LCD annunciators ("LVL" always on, "PK" lights above 78% peak)
    if (leftReserve >= 20) {
      ctx.font = '700 7px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textBaseline = 'top';
      ctx.fillStyle = 'rgba(20, 29, 20, 0.62)';
      ctx.fillText('LVL', 4, padTop);
      ctx.fillStyle = maxPeak > 0.78 ? INK_ON : INK_GHOST;
      ctx.fillText('PK', 4, h - padBot - 7.5);
    }

    // 3. Draw segmented LCD blocks with authentic glass-offset backplane shadow
    for (let c = 0; c < this.cols; c++) {
      const litRows = Math.round(this.smoothed[c] * this.rows);
      const peakRow =
        this.peaks[c] > 0.16
          ? Math.min(this.rows - 1, Math.floor(this.peaks[c] * this.rows))
          : -1;
      const sx = leftReserve + c * (segW + gapX);

      for (let r = 0; r < this.rows; r++) {
        // r = 0 is bottom segment, rows - 1 is top segment
        const sy = h - padBot - (r + 1) * segH - r * gapY;
        const isLit = r < litRows;
        const isPeak = !isLit && r === peakRow;

        if (isLit || isPeak) {
          // Physical drop shadow onto reflective foil ~1px behind the liquid-crystal layer
          ctx.fillStyle = INK_SHADOW;
          ctx.fillRect(sx + 1.1, sy + 1.2, segW, segH);
          ctx.fillStyle = isLit ? INK_ON : INK_PEAK;
          ctx.fillRect(sx, sy, segW, segH);
        } else {
          // Subtle ghosted unlit liquid-crystal segment
          ctx.fillStyle = INK_GHOST;
          ctx.fillRect(sx, sy, segW, segH);
        }
      }
    }

    // 4. Inner bezel recess polarizer cast shadow on top & left glass edges
    const topShadow = ctx.createLinearGradient(0, 0, 0, 5);
    topShadow.addColorStop(0, 'rgba(0, 0, 0, 0.34)');
    topShadow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = topShadow;
    ctx.fillRect(0, 0, w, 5);

    const leftShadow = ctx.createLinearGradient(0, 0, 4, 0);
    leftShadow.addColorStop(0, 'rgba(0, 0, 0, 0.24)');
    leftShadow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = leftShadow;
    ctx.fillRect(0, 0, 4, h);
  }
}

export { VintageLcdMeter as DotMatrixSpectrum };
