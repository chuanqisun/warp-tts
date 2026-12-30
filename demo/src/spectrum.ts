// SPDX-License-Identifier: Apache-2.0
// Real-time vintage monochrome reflective TN LCD sound-level meter driven directly
// by AudioPlayer's Web Audio `output` node via a native AnalyserNode (zero proxy wrapper).

import type { AudioPlayer } from 'warp-tts/player';

export const SPECTRUM_COLS = 16;

// Log-spaced vocal formant & sibilance band edges (Hz) spanning F0..fricatives
const MIN_HZ = 140;
const MAX_HZ = 6200;

/**
 * Map Web Audio `AnalyserNode` byte FFT bins (`0..255`) into `cols` perceptually weighted
 * normalized vocal level columns (`0..1`). Pure function for deterministic testing.
 */
export function mapFftBinsToBands(
  bins: Uint8Array,
  sampleRate: number,
  fftSize: number,
  cols = SPECTRUM_COLS,
  out = new Float32Array(cols),
): Float32Array {
  const hzPerBin = sampleRate / fftSize;
  const maxBin = Math.max(1, bins.length - 1);
  const logMin = Math.log(MIN_HZ);
  const logSpan = Math.log(MAX_HZ) - logMin;

  for (let c = 0; c < cols; c++) {
    const f0 = Math.exp(logMin + (c / cols) * logSpan);
    const f1 = Math.exp(logMin + ((c + 1) / cols) * logSpan);
    const b0 = Math.max(1, Math.min(maxBin, Math.floor(f0 / hzPerBin)));
    const b1 = Math.max(b0, Math.min(maxBin, Math.ceil(f1 / hzPerBin)));

    let peak = 0;
    let sum = 0;
    for (let b = b0; b <= b1; b++) {
      const v = bins[b];
      if (v > peak) peak = v;
      sum += v;
    }
    const mean = sum / (b1 - b0 + 1);
    const raw = (peak * 0.65 + mean * 0.35) / 255;
    // Gentle treble tilt so fricatives match vowel energy visually
    const tilt = 0.92 + 0.38 * (c / Math.max(1, cols - 1));
    out[c] = Math.max(0, Math.min(1, raw * tilt));
  }
  return out;
}

/**
 * Renders a realistic vintage monochrome reflective TN LCD segmented sound-level meter
 * onto a `<canvas>` (zero accent color, offset backplane drop shadows, `LVL`/`PK` annunciators).
 */
export class VintageLcdMeter {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly cols = SPECTRUM_COLS;
  private readonly rows = 6;
  private readonly bands = new Float32Array(SPECTRUM_COLS);
  private readonly smoothed = new Float32Array(SPECTRUM_COLS);
  private readonly peaks = new Float32Array(SPECTRUM_COLS);

  private analyser: AnalyserNode | null = null;
  private freqBins: Uint8Array<ArrayBuffer> | null = null;
  private attachedOutput: AudioNode | null = null;
  private rafId: number | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.resize();
  }

  /**
   * Tap `player.output` natively via a Web Audio `AnalyserNode` (idempotent; call after `player.unlock()`).
   */
  attach(player: AudioPlayer): void {
    const audioCtx = player.context;
    const output = player.output;
    if (!audioCtx || !output || output === this.attachedOutput) return;

    this.analyser?.disconnect();
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    analyser.minDecibels = -76;
    analyser.maxDecibels = -18;
    analyser.smoothingTimeConstant = 0.42;
    output.connect(analyser);

    this.analyser = analyser;
    this.freqBins = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
    this.attachedOutput = output;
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

    if (this.analyser && this.freqBins) {
      this.analyser.getByteFrequencyData(this.freqBins);
      mapFftBinsToBands(
        this.freqBins,
        this.analyser.context.sampleRate,
        this.analyser.fftSize,
        this.cols,
        this.bands,
      );
    } else {
      this.bands.fill(0);
    }

    let maxPeak = 0;
    for (let c = 0; c < this.cols; c++) {
      const target = this.bands[c];
      const prev = this.smoothed[c];
      const next = prev + (target - prev) * (target > prev ? 0.52 : 0.18);
      this.smoothed[c] = next < 0.01 ? 0 : next;

      this.peaks[c] = next >= this.peaks[c] ? next : Math.max(0, this.peaks[c] - 0.016);
      if (this.peaks[c] > maxPeak) maxPeak = this.peaks[c];
    }

    // 1. Reflective vintage silvery-olive twisted-nematic LCD substrate
    const bg = ctx.createLinearGradient(0, 0, w * 0.35, h);
    bg.addColorStop(0, '#9fa998');
    bg.addColorStop(0.55, '#8f9a88');
    bg.addColorStop(1, '#818c7b');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const sheen = ctx.createLinearGradient(0, 0, w, h);
    sheen.addColorStop(0, 'rgba(255, 255, 245, 0.14)');
    sheen.addColorStop(0.32, 'rgba(255, 255, 245, 0.02)');
    sheen.addColorStop(0.68, 'rgba(0, 0, 0, 0)');
    sheen.addColorStop(1, 'rgba(0, 0, 0, 0.08)');
    ctx.fillStyle = sheen;
    ctx.fillRect(0, 0, w, h);

    // 2. Layout: left annunciators + 16x6 segmented liquid-crystal bars
    const leftReserve = w >= 150 ? 22 : 4;
    const padR = 5;
    const padTop = 4;
    const padBot = 5;
    const gapX = 2;
    const gapY = 1.6;
    const segW = Math.max(2, (w - leftReserve - padR - gapX * (this.cols - 1)) / this.cols);
    const segH = Math.max(1.8, (h - padTop - padBot - gapY * (this.rows - 1)) / this.rows);

    const INK_ON = 'rgba(20, 29, 20, 0.9)';
    const INK_PEAK = 'rgba(20, 29, 20, 0.68)';
    const INK_SHADOW = 'rgba(18, 28, 16, 0.22)';
    const INK_GHOST = 'rgba(20, 30, 18, 0.11)';

    if (leftReserve >= 20) {
      ctx.font = '700 7px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textBaseline = 'top';
      ctx.fillStyle = 'rgba(20, 29, 20, 0.62)';
      ctx.fillText('LVL', 4, padTop);
      ctx.fillStyle = maxPeak > 0.78 ? INK_ON : INK_GHOST;
      ctx.fillText('PK', 4, h - padBot - 7.5);
    }

    for (let c = 0; c < this.cols; c++) {
      const litRows = Math.round(this.smoothed[c] * this.rows);
      const peakRow =
        this.peaks[c] > 0.16 ? Math.min(this.rows - 1, Math.floor(this.peaks[c] * this.rows)) : -1;
      const sx = leftReserve + c * (segW + gapX);

      for (let r = 0; r < this.rows; r++) {
        const sy = h - padBot - (r + 1) * segH - r * gapY;
        const isLit = r < litRows;
        const isPeak = !isLit && r === peakRow;
        if (isLit || isPeak) {
          ctx.fillStyle = INK_SHADOW;
          ctx.fillRect(sx + 1.1, sy + 1.2, segW, segH);
          ctx.fillStyle = isLit ? INK_ON : INK_PEAK;
          ctx.fillRect(sx, sy, segW, segH);
        } else {
          ctx.fillStyle = INK_GHOST;
          ctx.fillRect(sx, sy, segW, segH);
        }
      }
    }

    // 3. Inner bezel polarizer recess shadows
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
