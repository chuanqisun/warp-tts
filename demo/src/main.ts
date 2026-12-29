// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Minimalist Dark Lossless Scrubbing Demo
// Single GPU-animated focus pill + underline with line-wrap handoff, audible line-to-line skim,
// whole-document hyper-warp, zero-layout-shift in-place editing, and zero-conflict mobile touch.

import './style.css';
import {
  VeloxAudioPlayer,
  VeloxEngine,
  VeloxScrubber,
  VeloxWorkerClient,
  detectCapabilities,
  segmentDocument,
  type BackendKind,
  type ScrubberMetrics,
  type ScrubberVisualState,
  type SegmentedDocument,
  type StreamingSynthesizer,
} from 'velox-tts';
import { PASSAGES } from './passages.ts';

interface WordBox {
  x: number;
  y: number;
  w: number;
  h: number;
  lineIdx: number;
}

const BACKEND_SHORT: Record<Exclude<BackendKind, 'auto'>, string> = {
  'wat-relaxed': 'WAT Relaxed',
  'wat-simd128': 'WAT SIMD128',
  'c-relaxed': 'C23 Relaxed',
  'c-simd128': 'C23 SIMD128',
};

const SPEED_PRESETS = [0.85, 1.0, 1.25, 1.5] as const;

const caps = detectCapabilities();
const isCoarsePointer =
  typeof window !== 'undefined' &&
  typeof window.matchMedia === 'function' &&
  window.matchMedia('(pointer: coarse)').matches;
const wasmBaseUrl = new URL(`${import.meta.env.BASE_URL}wasm/`, window.location.href).href;

let synth: StreamingSynthesizer | null = null;
let workerClient: VeloxWorkerClient | null = null;
let scrubber: VeloxScrubber | null = null;
let currentBackend: BackendKind = 'auto';
let speedIdx = 1; // 1.0x
let baseRate = SPEED_PRESETS[speedIdx];
let audioUnlocked = false;
let muted = false;
let isEditing = false;
let lastRealtimeX = 0;

let activePassageIdx = 0;
let activeText = PASSAGES[0].body;
let doc: SegmentedDocument = segmentDocument(activeText, 'en');
let wordSpans: HTMLSpanElement[] = [];
let wordBoxes: WordBox[] = [];

// Focus box & gesture tracking
let curFocusWord = -1;
let curFocusBox: WordBox | null = null;
let curTargetWord = -1;
let focusVisible = false;
let targetVisible = false;
let lastScrubbedWord = -1;
let lastTouchEndTime = 0;

const player = new VeloxAudioPlayer({
  onStateChange: ({ playing }) => {
    if (!playing) {
      statusDot.classList.remove('speaking', 'warping');
      if (synth) statusDot.classList.add('ready');
    }
  },
});

// ---- Minimalist Box-Free DOM ----
const app = document.querySelector<HTMLDivElement>('#app')!;
app.innerHTML = `
  <header class="bar">
    <div class="bar-inner">
      <div class="bar-left">
        <span class="wordmark">Velox</span>
        <span class="dot" id="status-dot"></span>
        <button id="status-btn" class="status-btn needs-audio" type="button">
          ${isCoarsePointer ? 'Tap any word' : 'Click any word for audio'}
        </button>
      </div>
      <div class="bar-right">
        <div id="passage-tabs" style="display:flex;align-items:center;gap:1px"></div>
        <span class="sep"></span>
        <button id="speed-btn" class="ctl ctl-mono" type="button" title="Cycle reading speed">1.0×</button>
        <button id="edit-btn" class="ctl" type="button" title="Edit text in place">Edit</button>
        <button id="mute-btn" class="ctl hide-mobile" type="button" title="Mute audio">Mute</button>
        <button id="stop-btn" class="ctl" type="button" title="Stop speech (Esc)">Stop</button>
        <select id="backend-select" class="ctl-select" aria-label="WASM Engine Backend">
          <option value="auto">Auto</option>
          <option value="wat-relaxed">WAT Relaxed</option>
          <option value="wat-simd128">WAT SIMD128</option>
          <option value="c-relaxed">C23 Relaxed</option>
          <option value="c-simd128">C23 SIMD128</option>
        </select>
      </div>
    </div>
  </header>

  <main class="stage">
    <h1 class="title" id="passage-title"></h1>
    <div class="prose-slot" id="prose-slot">
      <div class="focus-layer" aria-hidden="true">
        <div class="focus-ghost" id="focus-ghost"></div>
        <div class="focus-pill" id="focus-pill"></div>
        <div class="target-pill" id="target-pill"></div>
      </div>
      <div class="prose" id="text-wall" aria-label="Interactive speech text"></div>
      <textarea
        class="prose editor hidden"
        id="text-editor"
        spellcheck="false"
        aria-label="Edit passage text"
      ></textarea>
    </div>

    <footer class="foot">
      <div class="foot-hint" id="foot-hint">
        ${
          isCoarsePointer
            ? 'Tap any word to read · swipe vertically to scroll · slide horizontally or hold 0.2s to scrub across lines'
            : 'Hover to glide · move down line by line to skim aloud · sweep far to hyper-warp · click to snap · Esc to stop'
        }
      </div>
      <div>
        Offline WebAssembly SIMD128 / Relaxed SIMD TTS · <code>Intl.Segmenter</code> + WSOLA AudioWorklet · Apache-2.0 ·
        Weights &amp; lexicon from <a href="https://github.com/kantiai/kanti-tts" target="_blank" rel="noreferrer">Kanti AI</a>
        &amp; <a href="https://github.com/cmusphinx/cmudict" target="_blank" rel="noreferrer">CMUdict</a> (see <code>NOTICE</code>).
      </div>
    </footer>
  </main>
`;

const statusDot = document.querySelector<HTMLSpanElement>('#status-dot')!;
const statusBtn = document.querySelector<HTMLButtonElement>('#status-btn')!;
const passageTabs = document.querySelector<HTMLDivElement>('#passage-tabs')!;
const speedBtn = document.querySelector<HTMLButtonElement>('#speed-btn')!;
const editBtn = document.querySelector<HTMLButtonElement>('#edit-btn')!;
const muteBtn = document.querySelector<HTMLButtonElement>('#mute-btn')!;
const stopBtn = document.querySelector<HTMLButtonElement>('#stop-btn')!;
const backendSelect = document.querySelector<HTMLSelectElement>('#backend-select')!;
const passageTitle = document.querySelector<HTMLHeadingElement>('#passage-title')!;
const proseSlot = document.querySelector<HTMLDivElement>('#prose-slot')!;
const focusGhost = document.querySelector<HTMLDivElement>('#focus-ghost')!;
const focusPill = document.querySelector<HTMLDivElement>('#focus-pill')!;
const targetPill = document.querySelector<HTMLDivElement>('#target-pill')!;
const textWall = document.querySelector<HTMLDivElement>('#text-wall')!;
const textEditor = document.querySelector<HTMLTextAreaElement>('#text-editor')!;

// ---- Zero-Reflow Word Box Geometry Cache (measured once per render/resize) ----

function measureWordBoxes(): void {
  if (isEditing || wordSpans.length === 0) return;
  const slotRect = proseSlot.getBoundingClientRect();
  const nextBoxes: WordBox[] = new Array(wordSpans.length);
  let lineIdx = 0;
  let lastCenterY = Number.NaN;

  for (let i = 0; i < wordSpans.length; i++) {
    const span = wordSpans[i];
    if (!span) continue;
    const rects = span.getClientRects();
    const r = rects.length > 0 ? rects[0] : span.getBoundingClientRect();
    const x = r.left - slotRect.left - 3;
    const y = r.top - slotRect.top + 1;
    const w = r.width + 6;
    const h = Math.max(16, r.height - 2);
    const cy = y + h * 0.5;

    if (!Number.isNaN(lastCenterY) && Math.abs(cy - lastCenterY) > h * 0.48) {
      lineIdx++;
    }
    lastCenterY = cy;
    nextBoxes[i] = { x, y, w, h, lineIdx };
  }

  wordBoxes = nextBoxes;

  // Keep active floating highlights pixel-locked after resize/reflow with zero glitch
  if (focusVisible && curFocusWord >= 0 && wordBoxes[curFocusWord]) {
    curFocusBox = wordBoxes[curFocusWord];
    applyBoxStyle(focusPill, curFocusBox, true);
  }
  if (targetVisible && curTargetWord >= 0 && wordBoxes[curTargetWord]) {
    applyBoxStyle(targetPill, wordBoxes[curTargetWord], true);
  }
}

function applyBoxStyle(el: HTMLElement, box: WordBox, immediate: boolean, dx = 0): void {
  if (immediate) el.classList.add('no-anim');
  el.style.transform = `translate3d(${(box.x + dx).toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
  el.style.width = `${box.w.toFixed(1)}px`;
  el.style.height = `${box.h.toFixed(1)}px`;
  if (immediate) {
    // Flush transform/dimensions synchronously before re-enabling transitions
    void el.offsetWidth;
    el.classList.remove('no-anim');
  }
}

/**
 * Seamlessly animate the single floating playhead pill & glowing underline.
 * - Same line: smooth horizontal glide & underline stretch
 * - Direct vertical line-to-line movement: smooth vertical glide
 * - Reading-order line wrap (right end of line k -> left start of line k+1, or reverse):
 *   outgoing ghost slips off the old line edge while the pill enters cleanly on the new line
 *   so it never slashes diagonally across the paragraph!
 */
function moveFocusPill(wordIdx: number, rate: number, isWarp: boolean): void {
  const box = wordIdx >= 0 ? wordBoxes[wordIdx] : undefined;
  if (!box) {
    hideFocusPill();
    return;
  }

  if (curFocusWord >= 0 && curFocusWord !== wordIdx) {
    wordSpans[curFocusWord]?.classList.remove('active-ink');
  }
  wordSpans[wordIdx]?.classList.add('active-ink');

  const absRate = Math.abs(rate);
  const durMs = isWarp ? 44 : absRate > 2.2 ? 68 : 125;
  focusPill.style.setProperty('--pill-dur', `${durMs}ms`);
  focusPill.style.setProperty(
    '--pill-ease',
    isWarp ? 'linear' : 'cubic-bezier(0.22, 1, 0.36, 1)',
  );
  focusPill.classList.toggle('warping', isWarp);

  if (!focusVisible || !curFocusBox) {
    applyBoxStyle(focusPill, box, true);
    focusPill.style.opacity = '1';
    focusVisible = true;
    curFocusWord = wordIdx;
    curFocusBox = box;
    return;
  }

  if (wordIdx === curFocusWord) return;

  const prev = curFocusBox;
  const lineChanged = box.lineIdx !== prev.lineIdx;
  const dx = box.x - prev.x;
  // Detect genuine reading-order line wrap (far right -> far left, or far left -> far right)
  const isWrapJump =
    lineChanged &&
    ((box.lineIdx > prev.lineIdx && dx < -110) ||
      (box.lineIdx < prev.lineIdx && dx > 110));

  if (isWrapJump) {
    const dir = box.lineIdx > prev.lineIdx ? 1 : -1;
    // 1. Outgoing ghost slips cleanly off the old line edge and fades out
    focusGhost.classList.add('no-anim');
    focusGhost.style.transform = `translate3d(${prev.x.toFixed(1)}px, ${prev.y.toFixed(1)}px, 0)`;
    focusGhost.style.width = `${prev.w.toFixed(1)}px`;
    focusGhost.style.height = `${prev.h.toFixed(1)}px`;
    focusGhost.style.opacity = '0.9';
    void focusGhost.offsetWidth;
    focusGhost.classList.remove('no-anim');
    focusGhost.style.transform = `translate3d(${(prev.x + 14 * dir).toFixed(1)}px, ${prev.y.toFixed(1)}px, 0)`;
    focusGhost.style.opacity = '0';

    // 2. Primary pill emerges smoothly from the new line's leading edge
    focusPill.classList.add('no-anim');
    focusPill.style.transform = `translate3d(${(box.x - 14 * dir).toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
    focusPill.style.width = `${box.w.toFixed(1)}px`;
    focusPill.style.height = `${box.h.toFixed(1)}px`;
    focusPill.style.opacity = '0.2';
    void focusPill.offsetWidth;
    focusPill.classList.remove('no-anim');
    focusPill.style.transform = `translate3d(${box.x.toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
    focusPill.style.opacity = '1';
  } else {
    // Same-line glide or direct vertical line-to-line scrub: one continuous motion!
    focusPill.style.transform = `translate3d(${box.x.toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
    focusPill.style.width = `${box.w.toFixed(1)}px`;
    focusPill.style.height = `${box.h.toFixed(1)}px`;
    focusPill.style.opacity = '1';
  }

  curFocusWord = wordIdx;
  curFocusBox = box;
}

function hideFocusPill(): void {
  if (curFocusWord >= 0) {
    wordSpans[curFocusWord]?.classList.remove('active-ink');
  }
  focusPill.style.opacity = '0';
  focusGhost.style.opacity = '0';
  focusVisible = false;
  curFocusWord = -1;
  curFocusBox = null;
}

function moveTargetPill(wordIdx: number): void {
  const box = wordIdx >= 0 ? wordBoxes[wordIdx] : undefined;
  if (!box) {
    hideTargetPill();
    return;
  }
  if (!targetVisible) {
    applyBoxStyle(targetPill, box, true);
    targetPill.style.opacity = '1';
    targetVisible = true;
    curTargetWord = wordIdx;
    return;
  }
  if (wordIdx === curTargetWord) return;
  const prev = curTargetWord >= 0 ? wordBoxes[curTargetWord] : null;
  const wrapJump =
    prev &&
    box.lineIdx !== prev.lineIdx &&
    Math.abs(box.x - prev.x) > 140;
  if (wrapJump) {
    applyBoxStyle(targetPill, box, true);
  } else {
    targetPill.style.transform = `translate3d(${box.x.toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
    targetPill.style.width = `${box.w.toFixed(1)}px`;
    targetPill.style.height = `${box.h.toFixed(1)}px`;
  }
  targetPill.style.opacity = '1';
  curTargetWord = wordIdx;
}

function hideTargetPill(): void {
  targetPill.style.opacity = '0';
  targetVisible = false;
  curTargetWord = -1;
}

// ---- Status & Visual Sync ----

function idleStatusText(): string {
  if (!synth) return 'Loading WASM…';
  if (!audioUnlocked) {
    return isCoarsePointer ? 'Tap any word' : 'Click any word for audio';
  }
  const name = BACKEND_SHORT[synth.backend];
  const rt = lastRealtimeX > 0 ? ` · ${lastRealtimeX.toFixed(0)}× RT` : '';
  return `${name}${rt} · ${baseRate.toFixed(2)}×`;
}

function updateStatusIdle(): void {
  statusDot.classList.remove('speaking', 'warping');
  if (synth) statusDot.classList.add('ready');
  statusBtn.classList.toggle('needs-audio', !audioUnlocked);
  statusBtn.classList.remove('live-rate');
  statusBtn.textContent = idleStatusText();
}

function applyVisualState(state: ScrubberVisualState): void {
  const isWarp = state.playing && state.mode === 'warping';
  const isElastic = state.playing && state.mode === 'catching-up';

  statusDot.classList.remove('ready', 'speaking', 'warping');
  if (isWarp) statusDot.classList.add('warping');
  else if (state.playing) statusDot.classList.add('speaking');
  else if (synth) statusDot.classList.add('ready');

  if (state.playing && state.playheadWordIndex >= 0) {
    moveFocusPill(state.playheadWordIndex, state.rate, isWarp);
  } else {
    hideFocusPill();
  }

  const nextTarget =
    state.playing && state.targetWordIndex >= 0 && state.targetWordIndex !== state.playheadWordIndex
      ? state.targetWordIndex
      : -1;
  if (nextTarget >= 0) moveTargetPill(nextTarget);
  else hideTargetPill();

  if (!audioUnlocked) return;
  statusBtn.classList.remove('needs-audio');

  if (!state.playing) {
    statusBtn.classList.remove('live-rate');
    statusBtn.textContent = idleStatusText();
    return;
  }

  if (isWarp) {
    const absRate = Math.abs(state.rate);
    const dir = state.rate < 0 ? '« ' : '» ';
    statusBtn.classList.add('live-rate');
    statusBtn.textContent = `${dir}${absRate.toFixed(1)}× warp`;
  } else if (isElastic && state.rate > baseRate + 0.05) {
    statusBtn.classList.add('live-rate');
    const tag = state.rate >= 2.6 ? 'skim' : 'elastic';
    statusBtn.textContent = `${state.rate.toFixed(2)}× ${tag}`;
  } else {
    statusBtn.classList.remove('live-rate');
    const rt = lastRealtimeX > 0 ? ` · ${lastRealtimeX.toFixed(0)}× RT` : '';
    const name = synth ? BACKEND_SHORT[synth.backend] : 'Velox';
    statusBtn.textContent = `${name}${rt} · ${state.rate.toFixed(2)}×`;
  }
}

function applyMetrics(metrics: ScrubberMetrics): void {
  if (metrics.xRealtime > 0) lastRealtimeX = metrics.xRealtime;
}

// ---- Passage Rendering & Zero-Layout-Shift In-Place Editing ----

function renderTextWall(title: string, text: string): void {
  activeText = text;
  passageTitle.textContent = title;
  hideFocusPill();
  hideTargetPill();
  lastScrubbedWord = -1;

  doc = scrubber ? scrubber.setDocument(text) : segmentDocument(text, 'en');
  wordSpans = [];

  const frag = document.createDocumentFragment();
  for (const seg of doc.segments) {
    if (seg.isWordLike) {
      const span = document.createElement('span');
      span.className = 'word';
      span.textContent = seg.segment;
      span.dataset.w = String(seg.wordIndex);
      wordSpans[seg.wordIndex] = span;
      frag.appendChild(span);
    } else {
      frag.appendChild(document.createTextNode(seg.segment));
    }
  }
  textWall.replaceChildren(frag);
  requestAnimationFrame(measureWordBoxes);
}

let editBaselineHeight = 0;

function autoSizeEditor(minHeightPx: number): void {
  textEditor.style.height = 'auto';
  textEditor.style.height = `${Math.max(minHeightPx, textEditor.scrollHeight)}px`;
}

function enterEditMode(): void {
  if (isEditing) return;
  scrubber?.stop();
  hideFocusPill();
  hideTargetPill();
  editBaselineHeight = textWall.getBoundingClientRect().height;
  textEditor.value = activeText;
  textEditor.classList.remove('hidden');
  textWall.classList.add('hidden');
  autoSizeEditor(editBaselineHeight);
  isEditing = true;
  editBtn.textContent = 'Done';
  editBtn.classList.add('accent');
  textEditor.focus();
}

function exitEditMode(applyChanges: boolean): void {
  if (!isEditing) return;
  isEditing = false;
  editBtn.textContent = 'Edit';
  editBtn.classList.remove('accent');

  const next = textEditor.value.trim();
  textEditor.classList.add('hidden');
  textWall.classList.remove('hidden');

  if (applyChanges && next && next !== activeText) {
    activePassageIdx = -1;
    updatePassageTabState();
    renderTextWall('Custom Text', next);
  } else {
    requestAnimationFrame(measureWordBoxes);
  }
}

// ---- Audio Unlock (Zero-Friction Synchronous Gesture Unlock) ----

async function ensureAudioUnlocked(): Promise<boolean> {
  if (audioUnlocked) return true;
  try {
    await player.unlock();
    audioUnlocked = true;
    scrubber?.syncPlayer();
    updateStatusIdle();
    return true;
  } catch {
    return false;
  }
}

// ---- Engine Initialization ----

function attachScrubber(): void {
  if (!synth) return;
  if (scrubber) {
    scrubber.setSynthesizer(synth);
    scrubber.syncPlayer();
    return;
  }
  scrubber = new VeloxScrubber(synth, player, {
    baseRate,
    elasticCatchUp: true,
    prewarm: true,
    onState: applyVisualState,
    onMetrics: applyMetrics,
  });
  doc = scrubber.setDocument(activeText);
  if (audioUnlocked) scrubber.syncPlayer();
}

async function initEngine(backend: BackendKind): Promise<void> {
  currentBackend = backend;
  statusBtn.textContent = 'Loading WASM…';
  scrubber?.stop();
  workerClient?.dispose();
  workerClient = null;
  synth = null;

  try {
    if (caps.webWorker) {
      const client = await VeloxWorkerClient.create({
        backend,
        wasmBaseUrl,
        createWorker: () =>
          new Worker(new URL('../../src/worker.ts', import.meta.url), { type: 'module' }),
      });
      workerClient = client;
      synth = client;
    } else {
      synth = await VeloxEngine.create({ backend, wasmBaseUrl });
    }
    attachScrubber();
    updateStatusIdle();
  } catch {
    try {
      synth = await VeloxEngine.create({ backend, wasmBaseUrl });
      attachScrubber();
      updateStatusIdle();
    } catch (fatal) {
      statusBtn.textContent = `Error: ${fatal instanceof Error ? fatal.message : String(fatal)}`;
    }
  }
}

// ---- Zero-Reflow Word Hit-Testing (Cached Geometry for Silky Touch & Hover) ----

function findWordAtPoint(clientX: number, clientY: number): number {
  if (wordBoxes.length === 0) measureWordBoxes();
  const slotRect = proseSlot.getBoundingClientRect();
  const px = clientX - slotRect.left;
  const py = clientY - slotRect.top;

  let bestIdx = -1;
  let bestScore = Infinity;
  for (let i = 0; i < wordBoxes.length; i++) {
    const b = wordBoxes[i];
    if (!b) continue;
    if (py < b.y - 26 || py > b.y + b.h + 26) continue;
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

// ---- Desktop Hover & Click ----

textWall.addEventListener('pointerover', (e) => {
  if (isEditing || e.pointerType === 'touch') return;
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  if (!target || target.dataset.w === undefined) return;
  const idx = Number(target.dataset.w);
  if (Number.isNaN(idx)) return;

  if (audioUnlocked && scrubber) {
    if (idx === lastScrubbedWord) return;
    lastScrubbedWord = idx;
    scrubber.scrubToWord(idx);
  } else {
    moveTargetPill(idx);
  }
});

textWall.addEventListener('pointerleave', () => {
  lastScrubbedWord = -1;
  if (!audioUnlocked) hideTargetPill();
});

textWall.addEventListener('click', (e) => {
  if (isEditing) return;
  if (performance.now() - lastTouchEndTime < 450) return;
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  const idx =
    target?.dataset.w !== undefined
      ? Number(target.dataset.w)
      : findWordAtPoint(e.clientX, e.clientY);

  void ensureAudioUnlocked().then((ok) => {
    if (ok && scrubber && idx >= 0 && !Number.isNaN(idx)) {
      lastScrubbedWord = idx;
      scrubber.scrubToWord(idx, { immediate: true });
    }
  });
});

// ---- Mobile Touch Gesture Engine (Zero Scroll Conflict) ----

let touchMode: 'none' | 'undecided' | 'scroll' | 'scrub' = 'none';
let touchStartX = 0;
let touchStartY = 0;
let touchStartWord = -1;
let holdTimer: ReturnType<typeof setTimeout> | null = null;

function clearTouchState(): void {
  if (holdTimer !== null) {
    clearTimeout(holdTimer);
    holdTimer = null;
  }
  touchMode = 'none';
  textWall.classList.remove('scrubbing');
}

textWall.addEventListener(
  'touchstart',
  (e) => {
    if (isEditing || e.touches.length !== 1) {
      clearTouchState();
      return;
    }
    void ensureAudioUnlocked();

    const t = e.touches[0];
    touchStartX = t.clientX;
    touchStartY = t.clientY;
    touchStartWord = findWordAtPoint(t.clientX, t.clientY);
    touchMode = 'undecided';

    if (holdTimer !== null) clearTimeout(holdTimer);
    holdTimer = setTimeout(() => {
      holdTimer = null;
      if (touchMode !== 'undecided') return;
      touchMode = 'scrub';
      textWall.classList.add('scrubbing');
      if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
        navigator.vibrate(10);
      }
      if (touchStartWord >= 0 && scrubber && audioUnlocked) {
        lastScrubbedWord = touchStartWord;
        scrubber.scrubToWord(touchStartWord);
      }
    }, 180);
  },
  { passive: true },
);

textWall.addEventListener(
  'touchmove',
  (e) => {
    if (isEditing || touchMode === 'none' || touchMode === 'scroll') return;
    if (e.touches.length !== 1) {
      clearTouchState();
      return;
    }

    const t = e.touches[0];
    const dx = Math.abs(t.clientX - touchStartX);
    const dy = Math.abs(t.clientY - touchStartY);

    if (touchMode === 'undecided') {
      if (dx < 8 && dy < 8) return;
      if (holdTimer !== null) {
        clearTimeout(holdTimer);
        holdTimer = null;
      }
      if (dx > dy * 1.15) {
        touchMode = 'scrub';
        textWall.classList.add('scrubbing');
      } else {
        touchMode = 'scroll';
        return;
      }
    }

    if (touchMode === 'scrub') {
      e.preventDefault();
      const idx = findWordAtPoint(t.clientX, t.clientY);
      if (idx >= 0 && idx !== lastScrubbedWord && scrubber) {
        lastScrubbedWord = idx;
        if (audioUnlocked) {
          scrubber.scrubToWord(idx);
        } else {
          void ensureAudioUnlocked().then((ok) => {
            if (ok && scrubber) scrubber.scrubToWord(idx);
          });
        }
      }
    }
  },
  { passive: false },
);

textWall.addEventListener('touchend', () => {
  if (isEditing) return;
  const wasTap = touchMode === 'undecided';
  const tapWord = touchStartWord;
  clearTouchState();
  lastTouchEndTime = performance.now();

  if (wasTap && tapWord >= 0) {
    void ensureAudioUnlocked().then((ok) => {
      if (ok && scrubber) {
        lastScrubbedWord = tapWord;
        scrubber.scrubToWord(tapWord, { immediate: true });
      }
    });
  }
});

textWall.addEventListener('touchcancel', () => {
  clearTouchState();
});

// ---- Compact Bar Controls ----

statusBtn.addEventListener('click', () => {
  if (!audioUnlocked) {
    void ensureAudioUnlocked().then((ok) => {
      if (ok && scrubber && doc.words.length > 0) {
        scrubber.scrubToWord(0, { immediate: true });
      }
    });
  }
});

speedBtn.addEventListener('click', () => {
  speedIdx = (speedIdx + 1) % SPEED_PRESETS.length;
  baseRate = SPEED_PRESETS[speedIdx];
  speedBtn.textContent = `${baseRate === 1.0 ? '1.0' : baseRate}×`;
  scrubber?.setBaseRate(baseRate);
  updateStatusIdle();
});

editBtn.addEventListener('click', () => {
  if (isEditing) exitEditMode(true);
  else enterEditMode();
});

textEditor.addEventListener('input', () => {
  autoSizeEditor(editBaselineHeight);
});

textEditor.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    e.preventDefault();
    exitEditMode(false);
  } else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    exitEditMode(true);
  }
});

muteBtn.addEventListener('click', () => {
  muted = !muted;
  player.setMuted(muted);
  muteBtn.textContent = muted ? 'Unmute' : 'Mute';
  muteBtn.classList.toggle('accent', muted);
});

stopBtn.addEventListener('click', () => {
  if (isEditing) {
    exitEditMode(false);
    return;
  }
  scrubber?.stop();
  hideFocusPill();
  hideTargetPill();
  lastScrubbedWord = -1;
  updateStatusIdle();
});

backendSelect.addEventListener('change', () => {
  const next = backendSelect.value as BackendKind;
  if (next !== currentBackend) void initEngine(next);
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !isEditing) {
    scrubber?.stop();
    hideFocusPill();
    hideTargetPill();
    lastScrubbedWord = -1;
    updateStatusIdle();
  }
});

const TAB_LABELS = ['SIMD', 'Voyager', 'Prosody'];

function updatePassageTabState(): void {
  const buttons = passageTabs.querySelectorAll<HTMLButtonElement>('button');
  buttons.forEach((b, idx) => b.classList.toggle('on', idx === activePassageIdx));
}

PASSAGES.forEach((passage, idx) => {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = idx === 0 ? 'ctl on' : 'ctl';
  btn.textContent = TAB_LABELS[idx] ?? passage.label;
  btn.addEventListener('click', () => {
    if (isEditing) exitEditMode(false);
    activePassageIdx = idx;
    updatePassageTabState();
    renderTextWall(passage.title, passage.body);
  });
  passageTabs.appendChild(btn);
});

// Keep word geometry cache synced on viewport resize or web-font swap
if (typeof ResizeObserver === 'function') {
  const ro = new ResizeObserver(() => measureWordBoxes());
  ro.observe(proseSlot);
}
if (typeof document !== 'undefined' && document.fonts?.ready) {
  void document.fonts.ready.then(() => measureWordBoxes());
}

// ---- Boot ----
renderTextWall(PASSAGES[0].title, PASSAGES[0].body);
void initEngine('auto');
