// SPDX-License-Identifier: Apache-2.0
// Real-time vintage monochrome reflective TN LCD instruments:
//   1. `VintageLcdMeter`: 16x6 audio level & vocal formant bar meter tapped natively off `player.output`
//   2. `VintageTelemetryLcd`: 7-segment RATE + LATENCY precision LCD + 5x7 dot-matrix standby prompt

import type { AudioPlayer } from "warp-tts/player";

export const SPECTRUM_COLS = 16;

const MIN_HZ = 140;
const MAX_HZ = 6200;

const LCD_INK_ON = "rgba(18, 28, 18, 0.92)";
const LCD_INK_DIM = "rgba(18, 28, 18, 0.64)";
const LCD_INK_SHADOW = "rgba(16, 26, 14, 0.23)";
const LCD_INK_GHOST = "rgba(20, 30, 18, 0.11)";

/** Paint the shared vintage silvery-olive reflective TN LCD glass substrate + specular sheen. */
function paintLcdSubstrate(ctx: CanvasRenderingContext2D, w: number, h: number): void {
  const bg = ctx.createLinearGradient(0, 0, w * 0.35, h);
  bg.addColorStop(0, "#9fa998");
  bg.addColorStop(0.55, "#8f9a88");
  bg.addColorStop(1, "#818c7b");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const sheen = ctx.createLinearGradient(0, 0, w, h);
  sheen.addColorStop(0, "rgba(255, 255, 245, 0.15)");
  sheen.addColorStop(0.32, "rgba(255, 255, 245, 0.02)");
  sheen.addColorStop(0.68, "rgba(0, 0, 0, 0)");
  sheen.addColorStop(1, "rgba(0, 0, 0, 0.08)");
  ctx.fillStyle = sheen;
  ctx.fillRect(0, 0, w, h);
}

/** Paint the top & left inner bezel recess polarizer shadow over the LCD glass. */
function paintLcdBezelShadow(ctx: CanvasRenderingContext2D, w: number, h: number): void {
  const topShadow = ctx.createLinearGradient(0, 0, 0, 5);
  topShadow.addColorStop(0, "rgba(0, 0, 0, 0.34)");
  topShadow.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = topShadow;
  ctx.fillRect(0, 0, w, 5);

  const leftShadow = ctx.createLinearGradient(0, 0, 4, 0);
  leftShadow.addColorStop(0, "rgba(0, 0, 0, 0.24)");
  leftShadow.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = leftShadow;
  ctx.fillRect(0, 0, 4, h);
}

/**
 * Map Web Audio `AnalyserNode` byte FFT bins (`0..255`) into `cols` perceptually weighted
 * normalized vocal level columns (`0..1`). Pure function for deterministic testing.
 */
export function mapFftBinsToBands(bins: Uint8Array, sampleRate: number, fftSize: number, cols = SPECTRUM_COLS, out = new Float32Array(cols)): Float32Array {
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
    this.ctx = canvas.getContext("2d");
    this.resize();
  }

  /** Tap `player.output` natively via a Web Audio `AnalyserNode` (idempotent; call after `player.unlock()`). */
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
    const w = Math.max(108, Math.round(rect.width || 196));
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
      mapFftBinsToBands(this.freqBins, this.analyser.context.sampleRate, this.analyser.fftSize, this.cols, this.bands);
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

    paintLcdSubstrate(ctx, w, h);

    const leftReserve = w >= 150 ? 22 : 4;
    const padR = 5;
    const padTop = 4;
    const padBot = 5;
    const gapX = 2;
    const gapY = 1.6;
    const segW = Math.max(2, (w - leftReserve - padR - gapX * (this.cols - 1)) / this.cols);
    const segH = Math.max(1.8, (h - padTop - padBot - gapY * (this.rows - 1)) / this.rows);

    if (leftReserve >= 20) {
      ctx.font = "700 7px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "top";
      ctx.fillStyle = LCD_INK_DIM;
      ctx.fillText("LVL", 4, padTop);
      ctx.fillStyle = maxPeak > 0.78 ? LCD_INK_ON : LCD_INK_GHOST;
      ctx.fillText("PK", 4, h - padBot - 7.5);
    }

    for (let c = 0; c < this.cols; c++) {
      const litRows = Math.round(this.smoothed[c] * this.rows);
      const peakRow = this.peaks[c] > 0.16 ? Math.min(this.rows - 1, Math.floor(this.peaks[c] * this.rows)) : -1;
      const sx = leftReserve + c * (segW + gapX);

      for (let r = 0; r < this.rows; r++) {
        const sy = h - padBot - (r + 1) * segH - r * gapY;
        const isLit = r < litRows;
        const isPeak = !isLit && r === peakRow;
        if (isLit || isPeak) {
          ctx.fillStyle = LCD_INK_SHADOW;
          ctx.fillRect(sx + 1.1, sy + 1.2, segW, segH);
          ctx.fillStyle = isLit ? LCD_INK_ON : "rgba(18, 28, 18, 0.68)";
          ctx.fillRect(sx, sy, segW, segH);
        } else {
          ctx.fillStyle = LCD_INK_GHOST;
          ctx.fillRect(sx, sy, segW, segH);
        }
      }
    }

    paintLcdBezelShadow(ctx, w, h);
  }
}

// ============================================================================
// Vintage 7-Segment + Dot-Matrix Monochrome TN LCD Telemetry Instrument
// ============================================================================

export interface TelemetryLcdState {
  /** Standby/prompt text shown as authentic 5x7 dot-matrix LCD characters when non-null (e.g. `CLICK WORD`, `LOADING...`, `TYPE + SPC`). */
  prompt: string | null;
  /** Effective playback speed multiplier (negative during backward warp). */
  rate: number;
  /** Live synthesis latency in ms (`null` when no utterance synthesized yet). */
  latencyMs: number | null;
  /** True while audio is actively speaking. */
  playing: boolean;
  /** Direction of speed warp: -1 rewinding/slowing, 0 steady, +1 accelerating/warping ahead. */
  warpDir: -1 | 0 | 1;
  /** True briefly right after a fresh synthesis lands (lights `SYN` annunciator). */
  synthPulse: boolean;
}

// 7-segment bitmask: bit 0=a(top), 1=b(tr), 2=c(br), 3=d(bot), 4=e(bl), 5=f(tl), 6=g(mid)
const SEG_BITS: Readonly<Record<string, number>> = {
  "0": 0b0111111,
  "1": 0b0000110,
  "2": 0b1011011,
  "3": 0b1001111,
  "4": 0b1100110,
  "5": 0b1101101,
  "6": 0b1111101,
  "7": 0b0000111,
  "8": 0b1111111,
  "9": 0b1101111,
  "-": 0b1000000,
  " ": 0,
};

// Crisp 5x7 LCD dot-matrix bitmap glyphs for hardware standby/prompt characters
const DOT_FONT: Readonly<Record<string, readonly string[]>> = {
  A: ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
  C: ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
  D: ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
  E: ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
  G: ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
  I: ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
  K: ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
  L: ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
  N: ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
  O: ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
  P: ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
  R: ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
  S: ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
  T: ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
  W: ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
  Y: ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
  "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
  ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
  " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
};

/** Draw one mitered hexagonal LCD segment polygon with optional offset backplane shadow. */
function drawHexSegment(ctx: CanvasRenderingContext2D, pts: readonly [number, number][], lit: boolean): void {
  const trace = (ox: number, oy: number) => {
    ctx.beginPath();
    ctx.moveTo(pts[0][0] + ox, pts[0][1] + oy);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0] + ox, pts[i][1] + oy);
    ctx.closePath();
    ctx.fill();
  };
  if (lit) {
    ctx.fillStyle = LCD_INK_SHADOW;
    trace(0.95, 1.05);
    ctx.fillStyle = LCD_INK_ON;
    trace(0, 0);
  } else {
    ctx.fillStyle = LCD_INK_GHOST;
    trace(0, 0);
  }
}

/** Draw one slanted 7-segment LCD character (`0`-`9`, `-`, or blank) with ghosted `8` backdrop. */
function drawSevenSegDigit(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, ch: string): void {
  const mask = SEG_BITS[ch] ?? 0;
  const t = Math.max(1.5, Math.min(2.3, w * 0.21));
  const ht = t * 0.5;
  const g = Math.max(0.65, t * 0.34); // miter gap between segment tips
  const midY = y + h * 0.5;

  ctx.save();
  // Classic -6 deg instrument LCD slant anchored at digit center
  ctx.translate(x + w * 0.5, y + h * 0.5);
  ctx.transform(1, 0, -0.105, 1, 0, 0);
  ctx.translate(-(x + w * 0.5), -(y + h * 0.5));

  const x0 = x;
  const x1 = x + w;
  const y0 = y;
  const y1 = y + h;

  // a (top)
  drawHexSegment(
    ctx,
    [
      [x0 + g, y0],
      [x1 - g, y0],
      [x1 - t - g * 0.3, y0 + t],
      [x0 + t + g * 0.3, y0 + t],
    ],
    Boolean(mask & 1),
  );
  // b (top-right)
  drawHexSegment(
    ctx,
    [
      [x1, y0 + g],
      [x1, midY - g * 0.7],
      [x1 - ht, midY - g * 0.2],
      [x1 - t, midY - ht - g * 0.3],
      [x1 - t, y0 + t + g * 0.3],
    ],
    Boolean(mask & 2),
  );
  // c (bottom-right)
  drawHexSegment(
    ctx,
    [
      [x1 - ht, midY + g * 0.2],
      [x1, midY + g * 0.7],
      [x1, y1 - g],
      [x1 - t, y1 - t - g * 0.3],
      [x1 - t, midY + ht + g * 0.3],
    ],
    Boolean(mask & 4),
  );
  // d (bottom)
  drawHexSegment(
    ctx,
    [
      [x0 + t + g * 0.3, y1 - t],
      [x1 - t - g * 0.3, y1 - t],
      [x1 - g, y1],
      [x0 + g, y1],
    ],
    Boolean(mask & 8),
  );
  // e (bottom-left)
  drawHexSegment(
    ctx,
    [
      [x0, midY + g * 0.7],
      [x0 + ht, midY + g * 0.2],
      [x0 + t, midY + ht + g * 0.3],
      [x0 + t, y1 - t - g * 0.3],
      [x0, y1 - g],
    ],
    Boolean(mask & 16),
  );
  // f (top-left)
  drawHexSegment(
    ctx,
    [
      [x0, y0 + g],
      [x0 + t, y0 + t + g * 0.3],
      [x0 + t, midY - ht - g * 0.3],
      [x0 + ht, midY - g * 0.2],
      [x0, midY - g * 0.7],
    ],
    Boolean(mask & 32),
  );
  // g (middle)
  drawHexSegment(
    ctx,
    [
      [x0 + g, midY],
      [x0 + t, midY - ht],
      [x1 - t, midY - ht],
      [x1 - g, midY],
      [x1 - t, midY + ht],
      [x0 + t, midY + ht],
    ],
    Boolean(mask & 64),
  );

  ctx.restore();
}

function drawDecimalDot(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, lit: boolean): void {
  if (lit) {
    ctx.fillStyle = LCD_INK_SHADOW;
    ctx.fillRect(x + 0.9, y + 1.0, r, r);
    ctx.fillStyle = LCD_INK_ON;
    ctx.fillRect(x, y, r, r);
  } else {
    ctx.fillStyle = LCD_INK_GHOST;
    ctx.fillRect(x, y, r, r);
  }
}

/** Draw a pair of crisp geometric LCD double-chevrons (`<<` or `>>`) with backplane shadow. */
function drawLcdDoubleChevron(ctx: CanvasRenderingContext2D, x: number, cy: number, dir: -1 | 1, h: number, lit: boolean): void {
  const triW = h * 0.64;
  const gap = Math.max(0.9, h * 0.18);
  const halfH = h * 0.5;

  const tracePair = (ox: number, oy: number) => {
    ctx.beginPath();
    for (let k = 0; k < 2; k++) {
      const tx = x + k * (triW + gap) + ox;
      const y = cy + oy;
      if (dir === -1) {
        ctx.moveTo(tx, y);
        ctx.lineTo(tx + triW, y - halfH);
        ctx.lineTo(tx + triW, y + halfH);
      } else {
        ctx.moveTo(tx + triW, y);
        ctx.lineTo(tx, y - halfH);
        ctx.lineTo(tx, y + halfH);
      }
      ctx.closePath();
    }
    ctx.fill();
  };

  if (lit) {
    ctx.fillStyle = LCD_INK_SHADOW;
    tracePair(0.85, 0.95);
    ctx.fillStyle = LCD_INK_ON;
    tracePair(0, 0);
  } else {
    ctx.fillStyle = LCD_INK_GHOST;
    tracePair(0, 0);
  }
}

/** Draw a row of miniature segmented LCD gauge bars with ghosted unlit blocks + drop shadows. */
function drawMicroBar(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, segments: number, fillRatio: number): void {
  const gap = 1.5;
  const segW = Math.max(2, (w - gap * (segments - 1)) / segments);
  const lit = Math.round(Math.max(0, Math.min(1, fillRatio)) * segments);
  for (let i = 0; i < segments; i++) {
    const sx = x + i * (segW + gap);
    if (i < lit) {
      ctx.fillStyle = LCD_INK_SHADOW;
      ctx.fillRect(sx + 0.85, y + 0.95, segW, h);
      ctx.fillStyle = LCD_INK_ON;
      ctx.fillRect(sx, y, segW, h);
    } else {
      ctx.fillStyle = LCD_INK_GHOST;
      ctx.fillRect(sx, y, segW, h);
    }
  }
}

/**
 * Pure formatting helper for 3-digit 7-segment rate (`X.XX`) and latency (`X.X` or `XXX`).
 */
export function formatTelemetryDigits(
  rate: number,
  latencyMs: number | null,
): { rateChars: [string, string, string]; rateDotAfter: number; latChars: [string, string, string]; latDotAfter: number } {
  const absRate = Math.min(9.99, Math.max(0, Math.abs(rate)));
  const rStr = absRate.toFixed(2); // "1.50"
  const rateChars: [string, string, string] = [rStr[0], rStr[2], rStr[3]];

  if (latencyMs === null || !Number.isFinite(latencyMs)) {
    return { rateChars, rateDotAfter: 0, latChars: [" ", "-", "-"], latDotAfter: -1 };
  }
  if (latencyMs < 9.95) {
    const lStr = Math.max(0, latencyMs).toFixed(1); // "0.0" .. "9.9"
    return { rateChars, rateDotAfter: 0, latChars: [" ", lStr[0], lStr[2]], latDotAfter: 1 };
  }
  const rounded = Math.min(999, Math.round(latencyMs));
  const padded = String(rounded).padStart(3, " ");
  return {
    rateChars,
    rateDotAfter: 0,
    latChars: [padded[0], padded[1], padded[2]],
    latDotAfter: -1,
  };
}

/**
 * Fixed etched glass geometry for the 3-digit LATENCY LCD bay.
 * Coordinates depend solely on canvas dimensions so switching between `X.X ms`, `XX ms`,
 * `XXX ms`, and `-- ms` never shifts any digit, decimal electrode, or unit label.
 */
export function computeLatencyLcdLayout(w: number, h: number): { digitXs: [number, number, number]; dotX: number; dotSize: number; unitX: number } {
  const compact = w < 210;
  const midX = Math.round(w * (compact ? 0.53 : 0.52));
  const lBayX = midX + (compact ? 6 : 8);
  const digitH = compact ? Math.min(14.5, h - 9) : Math.min(17.5, h - 13.5);
  const digitW = digitH * 0.52;
  const latGap = compact ? 3.3 : 4.2;
  const latStep = digitW + latGap;
  const dotSize = Math.max(1.6, Math.min(2.05, digitH * 0.12));
  const latDigitsW = 2 * latStep + digitW;
  const msW = compact ? 10.5 : 12.5;
  const latAreaLeft = compact ? lBayX : lBayX + 22;
  const latAreaRight = w - (compact ? 5 : 8);
  const lStartX = latAreaLeft + Math.max(0, (latAreaRight - latAreaLeft - (latDigitsW + 2.5 + msW)) * 0.5);
  const slantBottomOffset = digitH * 0.5 * 0.105;

  const digitXs: [number, number, number] = [lStartX, lStartX + latStep, lStartX + 2 * latStep];
  const dotX = digitXs[1] + digitW - slantBottomOffset + (latGap - dotSize) * 0.5;
  const unitX = lStartX + latDigitsW + 2.5;
  return { digitXs, dotX, dotSize, unitX };
}

/**
 * Hyper-realistic vintage monochrome reflective TN LCD telemetry panel replacing plain text readouts:
 * - Active mode: true mitered 7-segment `RATE` (`X.XX×`) + `LAT` (`ms`) digits with ghosted `8`
 *   electrodes, physical backplane drop shadows, and segmented rate/latency micro-bar gauges.
 * - Standby mode: authentic 5x7 dot-matrix LCD prompt (`CLICK WORD`, `TAP WORD`, `TYPE + SPC`).
 */
export class VintageTelemetryLcd {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private state: TelemetryLcdState = {
    prompt: "LOADING...",
    rate: 1.5,
    latencyMs: null,
    playing: false,
    warpDir: 0,
    synthPulse: false,
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.resize();
    this.draw();
  }

  resize(): void {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(150, Math.round(rect.width || 256));
    const h = Math.max(26, Math.round(rect.height || 36));
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    this.ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  update(next: Partial<TelemetryLcdState>): void {
    Object.assign(this.state, next);
    this.draw();
  }

  private draw(): void {
    const ctx = this.ctx;
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;
    if (w <= 0 || h <= 0) return;

    paintLcdSubstrate(ctx, w, h);

    if (this.state.prompt) {
      this.drawDotMatrixPrompt(ctx, w, h, this.state.prompt);
    } else {
      this.drawDualSevenSegGauges(ctx, w, h);
    }

    paintLcdBezelShadow(ctx, w, h);
  }

  private drawDotMatrixPrompt(ctx: CanvasRenderingContext2D, w: number, h: number, text: string): void {
    const upper = text.toUpperCase();
    const slots = Math.max(10, Math.min(12, Math.floor((w - 16) / 14)));
    const padX = 8;
    const usableW = w - padX * 2;
    const cellW = usableW / slots;
    const dotGap = 0.7;
    const dotSize = Math.max(1.3, Math.min(2.3, (cellW - 2.6) / 5 - dotGap, (h - 10) / 7 - dotGap));
    const glyphW = 5 * (dotSize + dotGap) - dotGap;
    const glyphH = 7 * (dotSize + dotGap) - dotGap;
    const topY = (h - glyphH) * 0.5;

    const centered = upper.slice(0, slots);
    const startSlot = Math.max(0, Math.floor((slots - centered.length) * 0.5));

    for (let s = 0; s < slots; s++) {
      const ch = s >= startSlot && s < startSlot + centered.length ? centered[s - startSlot] : " ";
      const bitmap = DOT_FONT[ch] ?? DOT_FONT[" "];
      const gx = padX + s * cellW + (cellW - glyphW) * 0.5;

      for (let r = 0; r < 7; r++) {
        const row = bitmap[r];
        for (let c = 0; c < 5; c++) {
          const dx = gx + c * (dotSize + dotGap);
          const dy = topY + r * (dotSize + dotGap);
          if (row[c] === "1") {
            ctx.fillStyle = LCD_INK_SHADOW;
            ctx.fillRect(dx + 0.85, dy + 0.95, dotSize, dotSize);
            ctx.fillStyle = LCD_INK_ON;
            ctx.fillRect(dx, dy, dotSize, dotSize);
          } else {
            ctx.fillStyle = LCD_INK_GHOST;
            ctx.fillRect(dx, dy, dotSize, dotSize);
          }
        }
      }
    }
  }

  private drawDualSevenSegGauges(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    const compact = w < 210;
    const { rateChars, rateDotAfter, latChars, latDotAfter } = formatTelemetryDigits(this.state.rate, this.state.latencyMs);

    const midX = Math.round(w * (compact ? 0.53 : 0.52));
    const padX = compact ? 5 : 8;
    const digitH = compact ? Math.min(14.5, h - 9) : Math.min(17.5, h - 13.5);
    const digitW = digitH * 0.52;
    const digitStep = digitW + (compact ? 2.2 : 3.1);
    const dotSize = Math.max(1.6, digitH * 0.13);
    const digitY = compact ? (h - digitH) * 0.5 : 4.2;
    const digitCy = digitY + digitH * 0.5;
    const barY = h - 6.2;
    const barH = 2.6;

    // Hairline etched LCD bay divider
    ctx.fillStyle = "rgba(20, 30, 18, 0.20)";
    ctx.fillRect(midX, 4, 1, h - 8);

    // ---- Left Bay: RATE + symmetric << [X.XX×] >> + Speed Micro-Bar ----
    if (!compact) {
      ctx.font = "700 6.2px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "top";
      ctx.fillStyle = LCD_INK_DIM;
      ctx.fillText("RATE", padX, 4.2);
    }

    const chevH = compact ? 5.0 : 6.2;
    const chevW = chevH * 0.64 * 2 + Math.max(0.9, chevH * 0.18);
    const chevGap = compact ? 4.0 : 6.5;
    const rateDotGap = compact ? 1.8 : 2.1;
    const rateDigitsW = 2 * digitStep + digitW + rateDotGap;
    const unitGap = compact ? 1.8 : 2.5;
    const unitW = compact ? 5.5 : 6.5;
    const totalRateGroupW = chevW + chevGap + rateDigitsW + unitGap + unitW + chevGap + chevW;

    const rateAreaLeft = compact ? 4 : padX + 21;
    const rateAreaRight = midX - (compact ? 4 : 6);
    const groupX = rateAreaLeft + Math.max(0, (rateAreaRight - rateAreaLeft - totalRateGroupW) * 0.5);

    // Left chevron (`<<` for rewinding or slowing)
    drawLcdDoubleChevron(ctx, groupX, digitCy, -1, chevH, this.state.warpDir < 0);

    // 7-segment speed readout
    const rStartX = groupX + chevW + chevGap;
    for (let i = 0; i < 3; i++) {
      const dx = rStartX + i * digitStep + (i > 0 ? rateDotGap : 0);
      drawSevenSegDigit(ctx, dx, digitY, digitW, digitH, rateChars[i]);
      if (i === rateDotAfter) {
        drawDecimalDot(ctx, dx + digitW + 0.85, digitY + digitH - dotSize, dotSize, true);
      }
    }
    const rUnitX = rStartX + rateDigitsW + unitGap;
    ctx.font = `700 ${compact ? 8 : 9}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textBaseline = "bottom";
    ctx.fillStyle = LCD_INK_ON;
    ctx.fillText("×", rUnitX, digitY + digitH + 0.5);

    // Right chevron (`>>` for accelerating or warping forward)
    const rightChevX = rUnitX + unitW + chevGap;
    drawLcdDoubleChevron(ctx, rightChevX, digitCy, 1, chevH, this.state.warpDir > 0);

    if (!compact) {
      // Log-scaled speed micro-bar from 0.5x to 4.5x
      const absRate = Math.max(0.5, Math.min(4.5, Math.abs(this.state.rate)));
      const rateRatio = Math.log(absRate / 0.5) / Math.log(4.5 / 0.5);
      drawMicroBar(ctx, padX, barY, midX - padX - 8, barH, 12, rateRatio);
    }

    // ---- Right Bay: LATENCY 7-Segment + Latency Micro-Bar ----
    const lBayX = midX + (compact ? 6 : 8);
    if (!compact) {
      ctx.font = "700 6.2px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "top";
      ctx.fillStyle = LCD_INK_DIM;
      ctx.fillText("LAT", lBayX, 4.2);
      ctx.fillStyle = this.state.synthPulse ? LCD_INK_ON : LCD_INK_GHOST;
      ctx.fillText("SYN", lBayX, 14.2);
    }

    const { digitXs, dotX, dotSize: latDotSize, unitX: lUnitX } = computeLatencyLcdLayout(w, h);

    for (let i = 0; i < 3; i++) {
      drawSevenSegDigit(ctx, digitXs[i], digitY, digitW, digitH, latChars[i]);
    }
    drawDecimalDot(ctx, dotX, digitY + digitH - latDotSize, latDotSize, latDotAfter === 1);

    ctx.font = `700 ${compact ? 7 : 7.5}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textBaseline = "bottom";
    ctx.fillStyle = this.state.latencyMs !== null ? LCD_INK_ON : LCD_INK_DIM;
    ctx.fillText("ms", lUnitX, digitY + digitH - 0.5);

    if (!compact) {
      const latRatio = this.state.latencyMs !== null ? Math.min(1, Math.log1p(Math.max(0, this.state.latencyMs)) / Math.log1p(80)) : 0;
      drawMicroBar(ctx, lBayX, barY, w - lBayX - 8, barH, 12, latRatio);
    }
  }
}
