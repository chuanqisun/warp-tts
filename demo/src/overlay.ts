// SPDX-License-Identifier: Apache-2.0
// Demo App: Zero-reflow word geometry cache, GPU-composited highlight pills, hit-testing, and auto-scroll

import type { SegmentedDocument } from './segmenter.ts';

interface WordBox {
  x: number;
  y: number;
  w: number;
  h: number;
  lineIdx: number;
}

export interface FocusOverlayElements {
  displayStage: HTMLElement;
  proseSlot: HTMLElement;
  textWall: HTMLElement;
  focusPill: HTMLElement;
  focusGhost: HTMLElement;
  targetPill: HTMLElement;
}

/**
 * Owns word span rendering, bounding-box caching, smooth GPU-composited highlight pills,
 * line-wrap ghost fades, pointer hit-testing, and non-intrusive scroll tracking.
 */
export class FocusOverlay {
  private readonly el: FocusOverlayElements;
  private wordSpans: HTMLSpanElement[] = [];
  private wordBoxes: WordBox[] = [];

  private curFocusWord = -1;
  private curFocusBox: WordBox | null = null;
  private curTargetWord = -1;
  private focusVisible = false;
  private targetVisible = false;
  private lastUserScrollTime = 0;

  constructor(elements: FocusOverlayElements) {
    this.el = elements;
    this.el.displayStage.addEventListener(
      'wheel',
      () => {
        this.lastUserScrollTime = performance.now();
      },
      { passive: true },
    );
  }

  renderWords(doc: SegmentedDocument, rawText: string, preserveActiveInk = false): void {
    this.wordSpans = [];
    const frag = document.createDocumentFragment();
    for (const seg of doc.segments) {
      if (seg.isWordLike) {
        const span = document.createElement('span');
        span.className =
          preserveActiveInk && seg.wordIndex === this.curFocusWord ? 'word active-ink' : 'word';
        span.textContent = seg.segment;
        span.dataset.w = String(seg.wordIndex);
        this.wordSpans[seg.wordIndex] = span;
        frag.appendChild(span);
      } else {
        frag.appendChild(document.createTextNode(seg.segment));
      }
    }
    if (rawText.endsWith('\n')) frag.appendChild(document.createTextNode('\u200b'));
    this.el.textWall.replaceChildren(frag);
  }

  measure(): void {
    if (this.wordSpans.length === 0) {
      this.wordBoxes = [];
      return;
    }
    const slotRect = this.el.proseSlot.getBoundingClientRect();
    const nextBoxes: WordBox[] = new Array(this.wordSpans.length);
    let lineIdx = 0;
    let lastCenterY = Number.NaN;

    for (let i = 0; i < this.wordSpans.length; i++) {
      const span = this.wordSpans[i];
      if (!span) continue;
      const rects = span.getClientRects();
      const r = rects.length > 0 ? rects[0] : span.getBoundingClientRect();
      const x = r.left - slotRect.left - 3;
      const y = r.top - slotRect.top + 1;
      const w = r.width + 6;
      const h = Math.max(16, r.height - 2);
      const cy = y + h * 0.5;
      if (!Number.isNaN(lastCenterY) && Math.abs(cy - lastCenterY) > h * 0.48) lineIdx++;
      lastCenterY = cy;
      nextBoxes[i] = { x, y, w, h, lineIdx };
    }

    this.wordBoxes = nextBoxes;
    if (this.focusVisible && this.curFocusWord >= 0 && this.wordBoxes[this.curFocusWord]) {
      this.curFocusBox = this.wordBoxes[this.curFocusWord];
      applyBoxStyle(this.el.focusPill, this.curFocusBox, true);
    }
    if (this.targetVisible && this.curTargetWord >= 0 && this.wordBoxes[this.curTargetWord]) {
      applyBoxStyle(this.el.targetPill, this.wordBoxes[this.curTargetWord], true);
    }
  }

  findWordAtPoint(clientX: number, clientY: number): number {
    if (this.wordBoxes.length === 0) this.measure();
    const slotRect = this.el.proseSlot.getBoundingClientRect();
    const px = clientX - slotRect.left;
    const py = clientY - slotRect.top;

    let bestIdx = -1;
    let bestScore = Infinity;
    for (let i = 0; i < this.wordBoxes.length; i++) {
      const b = this.wordBoxes[i];
      if (!b || py < b.y - 26 || py > b.y + b.h + 26) continue;
      const dy = py < b.y ? b.y - py : py > b.y + b.h ? py - (b.y + b.h) : 0;
      const dx = px < b.x ? b.x - px : px > b.x + b.w ? px - (b.x + b.w) : 0;
      if (dx === 0 && dy === 0) return i;
      const score = dy * 4 + dx;
      if (score < bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    return bestScore < 64 ? bestIdx : -1;
  }

  moveFocus(wordIdx: number, rate: number, isWarp: boolean): void {
    const box = wordIdx >= 0 ? this.wordBoxes[wordIdx] : undefined;
    if (!box) {
      this.hideFocus();
      return;
    }

    if (this.curFocusWord >= 0 && this.curFocusWord !== wordIdx) {
      this.wordSpans[this.curFocusWord]?.classList.remove('active-ink');
    }
    this.wordSpans[wordIdx]?.classList.add('active-ink');

    const absRate = Math.abs(rate);
    const durMs = isWarp ? 44 : absRate > 2.2 ? 68 : 125;
    this.el.focusPill.style.setProperty('--pill-dur', `${durMs}ms`);
    this.el.focusPill.style.setProperty(
      '--pill-ease',
      isWarp ? 'linear' : 'cubic-bezier(0.22, 1, 0.36, 1)',
    );
    this.el.focusPill.classList.toggle('warping', isWarp);

    if (!this.focusVisible || !this.curFocusBox) {
      applyBoxStyle(this.el.focusPill, box, true);
      this.el.focusPill.style.opacity = '1';
      this.focusVisible = true;
      this.curFocusWord = wordIdx;
      this.curFocusBox = box;
      this.ensureVisible(box);
      return;
    }

    if (wordIdx === this.curFocusWord) return;

    const prev = this.curFocusBox;
    const dx = box.x - prev.x;
    const isWrapJump =
      box.lineIdx !== prev.lineIdx &&
      ((box.lineIdx > prev.lineIdx && dx < -110) || (box.lineIdx < prev.lineIdx && dx > 110));

    if (isWrapJump) {
      const dir = box.lineIdx > prev.lineIdx ? 1 : -1;
      applyBoxStyle(this.el.focusGhost, prev, true);
      this.el.focusGhost.style.opacity = '0.9';
      void this.el.focusGhost.offsetWidth;
      this.el.focusGhost.style.transform = `translate3d(${(prev.x + 14 * dir).toFixed(1)}px, ${prev.y.toFixed(1)}px, 0)`;
      this.el.focusGhost.style.opacity = '0';

      applyBoxStyle(this.el.focusPill, box, true, -14 * dir);
      this.el.focusPill.style.opacity = '0.2';
      void this.el.focusPill.offsetWidth;
      this.el.focusPill.style.transform = `translate3d(${box.x.toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
      this.el.focusPill.style.opacity = '1';
    } else {
      applyBoxStyle(this.el.focusPill, box, false);
      this.el.focusPill.style.opacity = '1';
    }

    this.curFocusWord = wordIdx;
    this.curFocusBox = box;
    this.ensureVisible(box);
  }

  hideFocus(): void {
    if (this.curFocusWord >= 0) this.wordSpans[this.curFocusWord]?.classList.remove('active-ink');
    this.el.focusPill.style.opacity = '0';
    this.el.focusGhost.style.opacity = '0';
    this.focusVisible = false;
    this.curFocusWord = -1;
    this.curFocusBox = null;
  }

  moveTarget(wordIdx: number): void {
    const box = wordIdx >= 0 ? this.wordBoxes[wordIdx] : undefined;
    if (!box) {
      this.hideTarget();
      return;
    }
    if (!this.targetVisible) {
      applyBoxStyle(this.el.targetPill, box, true);
      this.el.targetPill.style.opacity = '1';
      this.targetVisible = true;
      this.curTargetWord = wordIdx;
      return;
    }
    if (wordIdx === this.curTargetWord) return;
    const prev = this.curTargetWord >= 0 ? this.wordBoxes[this.curTargetWord] : null;
    const wrapJump = Boolean(prev && box.lineIdx !== prev.lineIdx && Math.abs(box.x - prev.x) > 140);
    applyBoxStyle(this.el.targetPill, box, wrapJump);
    this.el.targetPill.style.opacity = '1';
    this.curTargetWord = wordIdx;
  }

  hideTarget(): void {
    this.el.targetPill.style.opacity = '0';
    this.targetVisible = false;
    this.curTargetWord = -1;
  }

  hideAll(): void {
    this.hideFocus();
    this.hideTarget();
  }

  private ensureVisible(box: WordBox): void {
    if (performance.now() - this.lastUserScrollTime < 900) return;
    const stageRect = this.el.displayStage.getBoundingClientRect();
    const slotRect = this.el.proseSlot.getBoundingClientRect();
    const boxTop = slotRect.top - stageRect.top + box.y;
    const boxBot = boxTop + box.h;
    const pad = 28;

    if (boxTop < pad) {
      this.el.displayStage.scrollTo({
        top: Math.max(0, this.el.displayStage.scrollTop + boxTop - pad),
        behavior: 'smooth',
      });
    } else if (boxBot > stageRect.height - pad) {
      this.el.displayStage.scrollTo({
        top: this.el.displayStage.scrollTop + (boxBot - (stageRect.height - pad)),
        behavior: 'smooth',
      });
    }
  }
}

function applyBoxStyle(el: HTMLElement, box: WordBox, immediate: boolean, dx = 0): void {
  if (immediate) el.classList.add('no-anim');
  el.style.transform = `translate3d(${(box.x + dx).toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
  el.style.width = `${box.w.toFixed(1)}px`;
  el.style.height = `${box.h.toFixed(1)}px`;
  if (immediate) {
    void el.offsetWidth;
    el.classList.remove('no-anim');
  }
}
