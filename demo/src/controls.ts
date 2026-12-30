// SPDX-License-Identifier: Apache-2.0
// Tactile hardware rotary dial controller with true circular polar-angle pointer tracking.

import type { TactileAudio } from './haptics.ts';

export interface RotaryDialOptions {
  /** Root element receiving pointer, wheel, and keyboard input. */
  element: HTMLElement;
  /** Inner rotating knob cap element (rotated via CSS `--knob-angle`). */
  capElement: HTMLElement;
  /** Optional individual detent tick elements around the perimeter. */
  tickElements?: HTMLElement[];
  /** Number of discrete detents (>= 2). */
  stepCount: number;
  /** Initial zero-based detent index. */
  initialIndex: number;
  /** Minimum angle in degrees (default -135, bottom-left). */
  minDeg?: number;
  /** Maximum angle in degrees (default +135, bottom-right). */
  maxDeg?: number;
  /** Minimum radius in px from knob center before angular tracking engages (default 8). */
  minDragRadiusPx?: number;
  /** Whether a single tap without dragging wraps to the next detent (default true). */
  tapStepsForward?: boolean;
  /** Tactile audio instance and sound profile. */
  haptics: TactileAudio;
  soundKind?: 'knob' | 'gain';
  /** Human-readable value formatter for `aria-valuetext`. */
  formatValue?: (index: number) => string;
  /** Fired whenever the detent index changes. */
  onChange: (index: number) => void;
}

/** Map a discrete detent index linearly across the rotary sweep arc (0 deg = 12 o'clock). */
export function detentIndexToAngle(
  index: number,
  stepCount: number,
  minDeg = -135,
  maxDeg = 135,
): number {
  if (stepCount <= 1) return (minDeg + maxDeg) * 0.5;
  const clamped = Math.max(0, Math.min(stepCount - 1, Math.round(index)));
  return minDeg + (clamped / (stepCount - 1)) * (maxDeg - minDeg);
}

/**
 * Map a pointer offset `(dx, dy)` relative to the dial center directly onto the nearest detent
 * along the circular sweep arc (`0 deg = 12 o'clock`, `-135 deg = min`, `+135 deg = max`).
 * Clamps cleanly in the lower dead-zone (`|angle| > 135 deg`) without wrapping jumps across 6 o'clock.
 */
export function pointerAngleToDetentIndex(
  dx: number,
  dy: number,
  stepCount: number,
  currentIndex: number,
  minDeg = -135,
  maxDeg = 135,
  minRadiusPx = 8,
): number {
  if (stepCount <= 1) return 0;
  if (Math.hypot(dx, dy) < minRadiusPx) return currentIndex;

  // 0 deg = straight up (12 o'clock), +90 = 3 o'clock, -90 = 9 o'clock, +/-180 = 6 o'clock
  const rawDeg = (Math.atan2(dx, -dy) * 180) / Math.PI;
  const midIdx = (stepCount - 1) * 0.5;

  let clampedDeg: number;
  if (rawDeg < minDeg) {
    // Inside lower-left dead-zone: prevent sudden wrap from max stop across 6 o'clock
    clampedDeg = currentIndex > midIdx && rawDeg < -150 ? maxDeg : minDeg;
  } else if (rawDeg > maxDeg) {
    // Inside lower-right dead-zone: prevent sudden wrap from min stop across 6 o'clock
    clampedDeg = currentIndex < midIdx && rawDeg > 150 ? minDeg : maxDeg;
  } else {
    clampedDeg = rawDeg;
  }

  const t = (clampedDeg - minDeg) / Math.max(1e-6, maxDeg - minDeg);
  return Math.max(0, Math.min(stepCount - 1, Math.round(t * (stepCount - 1))));
}

/** Legacy helper preserved for linear drag delta calculations. */
export function computeDragDetentIndex(
  startIndex: number,
  dragDeltaPx: number,
  pixelsPerStep: number,
  stepCount: number,
): number {
  const deltaSteps = Math.round(dragDeltaPx / Math.max(1, pixelsPerStep));
  return Math.max(0, Math.min(stepCount - 1, startIndex + deltaSteps));
}

export class RotaryDialController {
  private readonly el: HTMLElement;
  private readonly cap: HTMLElement;
  private readonly ticks: HTMLElement[];
  private readonly stepCount: number;
  private readonly minDeg: number;
  private readonly maxDeg: number;
  private readonly minDragRadiusPx: number;
  private readonly tapStepsForward: boolean;
  private readonly haptics: TactileAudio;
  private readonly soundKind: 'knob' | 'gain';
  private readonly formatValue?: (index: number) => string;
  private readonly onChange: (index: number) => void;

  private index: number;
  private dragging = false;
  private draggedMoved = false;
  private pointerId = -1;
  private startX = 0;
  private startY = 0;
  private centerX = 0;
  private centerY = 0;
  private wheelAccum = 0;

  constructor(opts: RotaryDialOptions) {
    this.el = opts.element;
    this.cap = opts.capElement;
    this.ticks = opts.tickElements ?? [];
    this.stepCount = opts.stepCount;
    this.minDeg = opts.minDeg ?? -135;
    this.maxDeg = opts.maxDeg ?? 135;
    this.minDragRadiusPx = opts.minDragRadiusPx ?? 8;
    this.tapStepsForward = opts.tapStepsForward ?? true;
    this.haptics = opts.haptics;
    this.soundKind = opts.soundKind ?? 'knob';
    this.formatValue = opts.formatValue;
    this.onChange = opts.onChange;
    this.index = Math.max(0, Math.min(this.stepCount - 1, opts.initialIndex));

    this.el.setAttribute('role', 'slider');
    this.el.setAttribute('aria-valuemin', '0');
    this.el.setAttribute('aria-valuemax', String(this.stepCount - 1));
    this.syncVisuals();
    this.attachEvents();
  }

  get currentIndex(): number {
    return this.index;
  }

  setIndex(nextIndex: number, opts: { silent?: boolean; notify?: boolean } = {}): void {
    const clamped = Math.max(0, Math.min(this.stepCount - 1, Math.round(nextIndex)));
    if (clamped === this.index) return;
    this.index = clamped;
    this.syncVisuals();
    if (!opts.silent) {
      this.haptics.playDetent(this.index / Math.max(1, this.stepCount - 1), this.soundKind);
    }
    if (opts.notify !== false) {
      this.onChange(this.index);
    }
  }

  private syncVisuals(): void {
    const angle = detentIndexToAngle(this.index, this.stepCount, this.minDeg, this.maxDeg);
    this.cap.style.setProperty('--knob-angle', `${angle.toFixed(1)}deg`);
    this.el.setAttribute('aria-valuenow', String(this.index));
    if (this.formatValue) {
      this.el.setAttribute('aria-valuetext', this.formatValue(this.index));
    }
    this.ticks.forEach((tick, i) => {
      tick.classList.toggle('is-active', i === this.index);
      tick.classList.toggle('is-passed', i <= this.index);
    });
  }

  private attachEvents(): void {
    this.el.addEventListener('pointerdown', (e: PointerEvent) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      e.preventDefault();
      const rect = this.el.getBoundingClientRect();
      this.centerX = rect.left + rect.width * 0.5;
      this.centerY = rect.top + rect.height * 0.5;
      this.dragging = true;
      this.draggedMoved = false;
      this.pointerId = e.pointerId;
      this.startX = e.clientX;
      this.startY = e.clientY;
      this.el.classList.add('is-grabbing');
      try {
        this.el.setPointerCapture(e.pointerId);
      } catch {
        // Ignore pointer capture errors on synthetic tests
      }
      this.el.focus({ preventScroll: true });
    });

    this.el.addEventListener('pointermove', (e: PointerEvent) => {
      if (!this.dragging || e.pointerId !== this.pointerId) return;
      if (!this.draggedMoved && Math.hypot(e.clientX - this.startX, e.clientY - this.startY) < 4) {
        return;
      }
      this.draggedMoved = true;

      const dx = e.clientX - this.centerX;
      const dy = e.clientY - this.centerY;
      const next = pointerAngleToDetentIndex(
        dx,
        dy,
        this.stepCount,
        this.index,
        this.minDeg,
        this.maxDeg,
        this.minDragRadiusPx,
      );
      if (next !== this.index) {
        this.setIndex(next);
      }
    });

    const finishDrag = (e: PointerEvent, allowTap: boolean) => {
      if (!this.dragging || e.pointerId !== this.pointerId) return;
      this.dragging = false;
      this.pointerId = -1;
      this.el.classList.remove('is-grabbing');
      try {
        if (this.el.hasPointerCapture(e.pointerId)) {
          this.el.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore release errors
      }
      if (allowTap && !this.draggedMoved) {
        const dx = e.clientX - this.centerX;
        const dy = e.clientY - this.centerY;
        const rect = this.el.getBoundingClientRect();
        const outerTapThreshold = rect.width * 0.24;
        if (Math.hypot(dx, dy) >= outerTapThreshold) {
          // Clicking directly on the outer rim points the indicator toward that spot
          const aimed = pointerAngleToDetentIndex(
            dx,
            dy,
            this.stepCount,
            this.index,
            this.minDeg,
            this.maxDeg,
            this.minDragRadiusPx,
          );
          if (aimed !== this.index) {
            this.setIndex(aimed);
            return;
          }
        }
        if (this.tapStepsForward) {
          this.setIndex((this.index + 1) % this.stepCount);
        }
      }
    };

    this.el.addEventListener('pointerup', (e) => finishDrag(e, true));
    this.el.addEventListener('pointercancel', (e) => finishDrag(e, false));

    this.el.addEventListener(
      'wheel',
      (e: WheelEvent) => {
        e.preventDefault();
        this.wheelAccum += -e.deltaY;
        if (Math.abs(this.wheelAccum) >= 24) {
          const dir = this.wheelAccum > 0 ? 1 : -1;
          this.wheelAccum = 0;
          this.setIndex(this.index + dir);
        }
      },
      { passive: false },
    );

    this.el.addEventListener('keydown', (e: KeyboardEvent) => {
      if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
        e.preventDefault();
        this.setIndex(this.index + 1);
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
        e.preventDefault();
        this.setIndex(this.index - 1);
      } else if (e.key === 'Home') {
        e.preventDefault();
        this.setIndex(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        this.setIndex(this.stepCount - 1);
      }
    });
  }
}
