// SPDX-License-Identifier: Apache-2.0
// Tactile hardware rotary dial and mechanical switch controllers.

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
  /** Minimum angle in degrees (default -135). */
  minDeg?: number;
  /** Maximum angle in degrees (default +135). */
  maxDeg?: number;
  /** Pixels of drag required to advance one detent (default 24). */
  pixelsPerStep?: number;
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

/** Map a discrete detent index linearly across the rotary sweep arc. */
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

/** Clamp a raw drag delta into the next valid detent index. */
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
  private readonly pixelsPerStep: number;
  private readonly tapStepsForward: boolean;
  private readonly haptics: TactileAudio;
  private readonly soundKind: 'knob' | 'gain';
  private readonly formatValue?: (index: number) => string;
  private readonly onChange: (index: number) => void;

  private index: number;
  private dragging = false;
  private draggedSteps = false;
  private pointerId = -1;
  private startX = 0;
  private startY = 0;
  private startIndex = 0;
  private wheelAccum = 0;

  constructor(opts: RotaryDialOptions) {
    this.el = opts.element;
    this.cap = opts.capElement;
    this.ticks = opts.tickElements ?? [];
    this.stepCount = opts.stepCount;
    this.minDeg = opts.minDeg ?? -135;
    this.maxDeg = opts.maxDeg ?? 135;
    this.pixelsPerStep = opts.pixelsPerStep ?? 24;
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
      this.dragging = true;
      this.draggedSteps = false;
      this.pointerId = e.pointerId;
      this.startX = e.clientX;
      this.startY = e.clientY;
      this.startIndex = this.index;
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
      // Moving up (-dy) or right (+dx) rotates clockwise cleanly
      const delta = (this.startY - e.clientY) + (e.clientX - this.startX) * 0.65;
      const next = computeDragDetentIndex(
        this.startIndex,
        delta,
        this.pixelsPerStep,
        this.stepCount,
      );
      if (next !== this.index) {
        this.draggedSteps = true;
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
      if (allowTap && !this.draggedSteps && this.tapStepsForward) {
        const dist = Math.hypot(e.clientX - this.startX, e.clientY - this.startY);
        if (dist < 6) {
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
