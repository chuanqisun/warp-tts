// SPDX-License-Identifier: Apache-2.0
// Interactive Scrubbable Speech Demo App (built on top of core speech engine + AudioPlayer)

import './style.css';
import {
  AudioPlayer,
  SpeechEngine,
  WorkerClient,
  detectCapabilities,
  type BackendKind,
  type StreamingSynthesizer,
} from 'warp-tts';
import { APP_META } from './meta.ts';
import { LiveTypeSpeaker } from './live-typer.ts';
import { PASSAGES } from './passages.ts';
import { segmentLiveTypeDocument } from './punctuation.ts';
import { SpeechScrubber, type ScrubberVisualState } from './scrubber.ts';
import { segmentDocument, type SegmentedDocument } from './segmenter.ts';

interface WordBox {
  x: number;
  y: number;
  w: number;
  h: number;
  lineIdx: number;
}

const SPEED_PRESETS = [0.5, 0.75, 1, 1.5, 2, 4] as const;

const caps = detectCapabilities();
const isCoarsePointer =
  typeof window !== 'undefined' &&
  typeof window.matchMedia === 'function' &&
  window.matchMedia('(pointer: coarse)').matches;
const wasmBaseUrl = new URL(`${import.meta.env.BASE_URL}wasm/`, window.location.href).href;

let synth: StreamingSynthesizer | null = null;
let workerClient: WorkerClient | null = null;
let scrubber: SpeechScrubber | null = null;
let liveTyper: LiveTypeSpeaker | null = null;
let currentBackend: BackendKind = 'auto';
let speedIdx = 3; // 1.5x default
let baseRate: number = SPEED_PRESETS[speedIdx];
let audioUnlocked = false;
// Armed only after an explicit click/tap; Stop / Esc disarms so hover never restarts accidentally
let scrubArmed = false;
let isTypingMode = false;

let activePassageIdx = 0;
let lastPresetPassageIdx = 0;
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
let lastSeenSynthSeq = 0;
let lastLiveLatencyMs: number | null = null;
let synthPulseTimer: ReturnType<typeof setTimeout> | null = null;

const player = new AudioPlayer({
  onStateChange: ({ playing }) => {
    if (!playing) {
      statusDot.classList.remove('speaking', 'warping');
      if (synth) statusDot.classList.add('ready');
    }
  },
});

document.title = APP_META.title;

// ---- Minimalist Pure-Black DOM ----
const app = document.querySelector<HTMLDivElement>('#app')!;
app.innerHTML = `
  <header class="bar">
    <div class="bar-inner">
      <div class="bar-left">
        <span class="brand-mark" aria-hidden="true">${APP_META.logoSvg}</span>
        <span class="wordmark">${APP_META.title}</span>
        <span class="dot" id="status-dot"></span>
        <button id="status-btn" class="status-btn needs-start" type="button">
          ${isCoarsePointer ? 'Tap any word' : 'Click any word'}
        </button>
      </div>
      <div class="bar-right">
        <div id="passage-tabs" style="display:flex;align-items:center;gap:1px"></div>
        <span class="sep"></span>
        <button id="speed-btn" class="ctl ctl-mono" type="button" title="Cycle reading speed">1.5×</button>
        <button id="type-btn" class="ctl" type="button" title="Live type-to-speak mode">Type</button>
        <button id="stop-btn" class="ctl" type="button" title="Stop speech (Esc)">Stop</button>
        <label class="ctl ctl-select-wrap" title="Select WebAssembly engine backend">
          <span id="backend-label">Auto</span>
          <svg class="ctl-caret" viewBox="0 0 10 6" aria-hidden="true">
            <path d="M1 1.25 5 4.75 9 1.25" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
          <select id="backend-select" class="ctl-select" aria-label="WASM Engine Backend">
            <option value="auto">Auto</option>
            <option value="wat-relaxed">WAT Relaxed</option>
            <option value="wat-simd128">WAT SIMD128</option>
            <option value="c-relaxed">C23 Relaxed</option>
            <option value="c-simd128">C23 SIMD128</option>
          </select>
        </label>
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
        placeholder="Start typing. Words and punctuation speak live as you go."
        aria-label="Live type to speak"
      ></textarea>
    </div>

    <footer class="foot">
      <a href="${APP_META.repoUrl}" target="_blank" rel="noreferrer">GitHub</a>
      <span>·</span>
      <span>${APP_META.license}</span>
      <span>·</span>
      <span>Weights &amp; lexicon from <a href="https://github.com/kantiai/kanti-tts" target="_blank" rel="noreferrer">Kanti AI</a> &amp; <a href="https://github.com/cmusphinx/cmudict" target="_blank" rel="noreferrer">CMUdict</a></span>
    </footer>
  </main>
`;

const statusDot = document.querySelector<HTMLSpanElement>('#status-dot')!;
const statusBtn = document.querySelector<HTMLButtonElement>('#status-btn')!;
const passageTabs = document.querySelector<HTMLDivElement>('#passage-tabs')!;
const speedBtn = document.querySelector<HTMLButtonElement>('#speed-btn')!;
const typeBtn = document.querySelector<HTMLButtonElement>('#type-btn')!;
const stopBtn = document.querySelector<HTMLButtonElement>('#stop-btn')!;
const backendLabel = document.querySelector<HTMLSpanElement>('#backend-label')!;
const backendSelect = document.querySelector<HTMLSelectElement>('#backend-select')!;
const passageTitle = document.querySelector<HTMLHeadingElement>('#passage-title')!;
const proseSlot = document.querySelector<HTMLDivElement>('#prose-slot')!;
const focusGhost = document.querySelector<HTMLDivElement>('#focus-ghost')!;
const focusPill = document.querySelector<HTMLDivElement>('#focus-pill')!;
const targetPill = document.querySelector<HTMLDivElement>('#target-pill')!;
const textWall = document.querySelector<HTMLDivElement>('#text-wall')!;
const textEditor = document.querySelector<HTMLTextAreaElement>('#text-editor')!;

// ---- Zero-Reflow Word Box Geometry Cache ----

function measureWordBoxes(): void {
  if (wordSpans.length === 0) {
    wordBoxes = [];
    return;
  }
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
    void el.offsetWidth;
    el.classList.remove('no-anim');
  }
}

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
  const isWrapJump =
    lineChanged &&
    ((box.lineIdx > prev.lineIdx && dx < -110) ||
      (box.lineIdx < prev.lineIdx && dx > 110));

  if (isWrapJump) {
    const dir = box.lineIdx > prev.lineIdx ? 1 : -1;
    focusGhost.classList.add('no-anim');
    focusGhost.style.transform = `translate3d(${prev.x.toFixed(1)}px, ${prev.y.toFixed(1)}px, 0)`;
    focusGhost.style.width = `${prev.w.toFixed(1)}px`;
    focusGhost.style.height = `${prev.h.toFixed(1)}px`;
    focusGhost.style.opacity = '0.9';
    void focusGhost.offsetWidth;
    focusGhost.classList.remove('no-anim');
    focusGhost.style.transform = `translate3d(${(prev.x + 14 * dir).toFixed(1)}px, ${prev.y.toFixed(1)}px, 0)`;
    focusGhost.style.opacity = '0';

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
  const wrapJump = prev && box.lineIdx !== prev.lineIdx && Math.abs(box.x - prev.x) > 140;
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

function formatLatency(ms: number): string {
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`;
}

function idleStatusText(): string {
  if (!synth) return 'Loading…';
  if (isTypingMode) {
    return lastLiveLatencyMs !== null
      ? `${baseRate.toFixed(2)}× · ${formatLatency(lastLiveLatencyMs)}`
      : 'Type + Space';
  }
  if (!scrubArmed) {
    return isCoarsePointer ? 'Tap any word' : 'Click any word';
  }
  return lastLiveLatencyMs !== null
    ? `${baseRate.toFixed(2)}× · ${formatLatency(lastLiveLatencyMs)}`
    : `${baseRate.toFixed(2)}×`;
}

function updateStatusIdle(): void {
  statusDot.classList.remove('speaking', 'warping');
  if (synth) statusDot.classList.add('ready');
  statusBtn.classList.toggle('needs-start', !scrubArmed && !isTypingMode);
  statusBtn.classList.remove('live-rate', 'synth-pulse');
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
  else if (scrubArmed || isTypingMode) hideTargetPill();

  if (!scrubArmed && !isTypingMode) {
    updateStatusIdle();
    return;
  }

  statusBtn.classList.remove('needs-start');

  if (state.latencyMs !== undefined) {
    lastLiveLatencyMs = state.latencyMs;
  }
  if (state.synthSeq !== undefined && state.synthSeq !== lastSeenSynthSeq) {
    lastSeenSynthSeq = state.synthSeq;
    statusBtn.classList.add('synth-pulse');
    if (synthPulseTimer !== null) clearTimeout(synthPulseTimer);
    synthPulseTimer = setTimeout(() => {
      synthPulseTimer = null;
      statusBtn.classList.remove('synth-pulse');
    }, 240);
  }

  if (!state.playing) {
    statusBtn.classList.remove('live-rate');
    statusBtn.textContent = idleStatusText();
    return;
  }

  const latSuffix = lastLiveLatencyMs !== null ? ` · ${formatLatency(lastLiveLatencyMs)}` : '';

  if (isWarp) {
    const absRate = Math.abs(state.rate);
    const dir = state.rate < 0 ? '« ' : '» ';
    statusBtn.classList.add('live-rate');
    statusBtn.textContent = `${dir}${absRate.toFixed(1)}×${latSuffix}`;
  } else if (isElastic && state.rate > baseRate + 0.05) {
    statusBtn.classList.add('live-rate');
    statusBtn.textContent = `${state.rate.toFixed(2)}×${latSuffix}`;
  } else {
    statusBtn.classList.remove('live-rate');
    statusBtn.textContent = `${state.rate.toFixed(2)}×${latSuffix}`;
  }
}

// ---- Stop / Disarm (Identical to Initial State) ----

function stopAndDisarm(): void {
  scrubArmed = false;
  lastLiveLatencyMs = null;
  scrubber?.stop();
  liveTyper?.stopSpeech();
  hideFocusPill();
  hideTargetPill();
  lastScrubbedWord = -1;
  updateStatusIdle();
}

// ---- Passage Rendering & Live Type-to-Speak Mirrored Overlay ----

function rebuildWordSpans(nextDoc: SegmentedDocument, rawText: string, preserveActiveInk = false): void {
  doc = nextDoc;
  wordSpans = [];

  const frag = document.createDocumentFragment();
  for (const seg of doc.segments) {
    if (seg.isWordLike) {
      const span = document.createElement('span');
      span.className =
        preserveActiveInk && seg.wordIndex === curFocusWord ? 'word active-ink' : 'word';
      span.textContent = seg.segment;
      span.dataset.w = String(seg.wordIndex);
      wordSpans[seg.wordIndex] = span;
      frag.appendChild(span);
    } else {
      frag.appendChild(document.createTextNode(seg.segment));
    }
  }
  // Keep trailing empty line height identical to textarea when text ends with a newline
  if (rawText.endsWith('\n')) {
    frag.appendChild(document.createTextNode('\u200b'));
  }
  textWall.replaceChildren(frag);
}

function renderTextWall(title: string, text: string): void {
  activeText = text;
  passageTitle.textContent = title;
  scrubArmed = false;
  hideFocusPill();
  hideTargetPill();
  lastScrubbedWord = -1;

  const nextDoc = scrubber ? scrubber.setDocument(text) : segmentDocument(text, 'en');
  rebuildWordSpans(nextDoc, text, false);
  updateStatusIdle();
  requestAnimationFrame(measureWordBoxes);
}

const LIVE_TYPE_MIN_HEIGHT = 220;

function syncEditorHeight(): void {
  textEditor.style.height = 'auto';
  const wallHeight = textWall.getBoundingClientRect().height;
  textEditor.style.height = `${Math.max(LIVE_TYPE_MIN_HEIGHT, wallHeight, textEditor.scrollHeight)}px`;
}

function enterTypeMode(): void {
  if (isTypingMode) return;
  void ensureAudioUnlocked();
  scrubber?.stop();
  scrubArmed = false;
  lastLiveLatencyMs = null;
  hideFocusPill();
  hideTargetPill();
  lastScrubbedWord = -1;

  const startFresh = activePassageIdx >= 0;
  if (startFresh) {
    lastPresetPassageIdx = activePassageIdx;
    activePassageIdx = -1;
    updatePassageTabState();
  }
  const initialText = startFresh ? '' : activeText;
  activeText = initialText;
  passageTitle.textContent = 'Type to Speak';

  isTypingMode = true;
  proseSlot.classList.add('typing-mode');
  textEditor.value = initialText;
  textEditor.classList.remove('hidden');
  typeBtn.textContent = 'Done';
  typeBtn.classList.add('accent');

  const nextDoc = liveTyper
    ? liveTyper.start(initialText)
    : segmentLiveTypeDocument(initialText, 'en');
  rebuildWordSpans(nextDoc, initialText, false);
  measureWordBoxes();
  syncEditorHeight();
  updateStatusIdle();

  textEditor.focus();
  const end = textEditor.value.length;
  textEditor.setSelectionRange(end, end);
}

function exitTypeMode(): void {
  if (!isTypingMode) return;
  isTypingMode = false;
  liveTyper?.deactivate();
  proseSlot.classList.remove('typing-mode');
  typeBtn.textContent = 'Type';
  typeBtn.classList.remove('accent');

  const typed = textEditor.value.trim();
  textEditor.classList.add('hidden');
  textEditor.style.height = '';

  if (typed) {
    activePassageIdx = -1;
    updatePassageTabState();
    renderTextWall('Typed Passage', typed);
  } else {
    const restoreIdx = Math.max(0, Math.min(PASSAGES.length - 1, lastPresetPassageIdx));
    activePassageIdx = restoreIdx;
    updatePassageTabState();
    renderTextWall(PASSAGES[restoreIdx].title, PASSAGES[restoreIdx].body);
  }
}

// ---- Audio Unlock & Arming ----

async function ensureAudioUnlocked(): Promise<boolean> {
  if (audioUnlocked) return true;
  try {
    await player.unlock();
    audioUnlocked = true;
    scrubber?.syncPlayer();
    return true;
  } catch {
    return false;
  }
}

async function armAndStartAt(wordIndex: number, immediate: boolean): Promise<void> {
  const ok = await ensureAudioUnlocked();
  if (!ok || !scrubber || wordIndex < 0) return;
  scrubArmed = true;
  lastScrubbedWord = wordIndex;
  updateStatusIdle();
  scrubber.scrubToWord(wordIndex, { immediate });
}

// ---- Engine Initialization ----

function attachScrubber(): void {
  if (!synth) return;
  if (liveTyper) {
    liveTyper.setSynthesizer(synth);
    if (isTypingMode) liveTyper.start(textEditor.value);
  } else {
    liveTyper = new LiveTypeSpeaker(synth, player, {
      baseRate,
      onState: (state) => {
        if (isTypingMode) applyVisualState(state);
      },
    });
    if (isTypingMode) liveTyper.start(textEditor.value);
  }
  if (scrubber) {
    scrubber.setSynthesizer(synth);
    scrubber.syncPlayer();
    return;
  }
  scrubber = new SpeechScrubber(synth, player, {
    baseRate,
    elasticCatchUp: true,
    cacheMode: 'single-sentence',
    onState: (state) => {
      if (!isTypingMode) applyVisualState(state);
    },
  });
  if (!isTypingMode) {
    doc = scrubber.setDocument(activeText);
  }
  if (audioUnlocked) scrubber.syncPlayer();
}

async function initEngine(backend: BackendKind): Promise<void> {
  currentBackend = backend;
  scrubArmed = false;
  statusBtn.textContent = 'Loading…';
  scrubber?.stop();
  workerClient?.dispose();
  workerClient = null;
  synth = null;

  try {
    if (caps.webWorker) {
      const client = await WorkerClient.create({
        backend,
        wasmBaseUrl,
        createWorker: () =>
          new Worker(new URL('../../src/worker.ts', import.meta.url), { type: 'module' }),
      });
      workerClient = client;
      synth = client;
    } else {
      synth = await SpeechEngine.create({ backend, wasmBaseUrl });
    }
    attachScrubber();
    updateStatusIdle();
  } catch {
    try {
      synth = await SpeechEngine.create({ backend, wasmBaseUrl });
      attachScrubber();
      updateStatusIdle();
    } catch (fatal) {
      statusBtn.textContent = `Error: ${fatal instanceof Error ? fatal.message : String(fatal)}`;
    }
  }
}

// ---- Zero-Reflow Word Hit-Testing ----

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
  if (isTypingMode || e.pointerType === 'touch') return;
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  if (!target || target.dataset.w === undefined) return;
  const idx = Number(target.dataset.w);
  if (Number.isNaN(idx)) return;

  if (scrubArmed && audioUnlocked && scrubber) {
    if (idx === lastScrubbedWord) return;
    lastScrubbedWord = idx;
    scrubber.scrubToWord(idx);
  } else {
    moveTargetPill(idx);
  }
});

textWall.addEventListener('pointerleave', () => {
  lastScrubbedWord = -1;
  if (!scrubArmed) hideTargetPill();
});

textWall.addEventListener('click', (e) => {
  if (isTypingMode) return;
  if (performance.now() - lastTouchEndTime < 450) return;
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  const idx =
    target?.dataset.w !== undefined
      ? Number(target.dataset.w)
      : findWordAtPoint(e.clientX, e.clientY);

  if (idx >= 0 && !Number.isNaN(idx)) {
    void armAndStartAt(idx, true);
  }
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
    if (isTypingMode || e.touches.length !== 1) {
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
      if (touchStartWord >= 0) {
        void armAndStartAt(touchStartWord, !scrubArmed);
      }
    }, 180);
  },
  { passive: true },
);

textWall.addEventListener(
  'touchmove',
  (e) => {
    if (isTypingMode || touchMode === 'none' || touchMode === 'scroll') return;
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
      if (idx >= 0 && idx !== lastScrubbedWord) {
        if (scrubArmed && audioUnlocked && scrubber) {
          lastScrubbedWord = idx;
          scrubber.scrubToWord(idx);
        } else {
          void armAndStartAt(idx, true);
        }
      }
    }
  },
  { passive: false },
);

textWall.addEventListener('touchend', () => {
  if (isTypingMode) return;
  const wasTap = touchMode === 'undecided';
  const tapWord = touchStartWord;
  clearTouchState();
  lastTouchEndTime = performance.now();

  if (wasTap && tapWord >= 0) {
    void armAndStartAt(tapWord, true);
  }
});

textWall.addEventListener('touchcancel', () => {
  clearTouchState();
});

// ---- Compact Bar Controls ----

statusBtn.addEventListener('click', () => {
  if (isTypingMode) {
    textEditor.focus();
    return;
  }
  if (!scrubArmed && doc.words.length > 0) {
    void armAndStartAt(0, true);
  }
});

speedBtn.addEventListener('click', () => {
  speedIdx = (speedIdx + 1) % SPEED_PRESETS.length;
  baseRate = SPEED_PRESETS[speedIdx];
  speedBtn.textContent = `${baseRate}×`;
  scrubber?.setBaseRate(baseRate);
  liveTyper?.setBaseRate(baseRate);
  updateStatusIdle();
});

typeBtn.addEventListener('click', () => {
  if (isTypingMode) exitTypeMode();
  else enterTypeMode();
});

textEditor.addEventListener('input', () => {
  if (!isTypingMode) return;
  const val = textEditor.value;
  const caret = textEditor.selectionStart ?? val.length;
  activeText = val;
  void ensureAudioUnlocked();
  const nextDoc = liveTyper
    ? liveTyper.updateText(val, caret)
    : segmentLiveTypeDocument(val, 'en');
  rebuildWordSpans(nextDoc, val, true);
  measureWordBoxes();
  syncEditorHeight();
});

textEditor.addEventListener('pointerdown', () => {
  if (isTypingMode) liveTyper?.notifyCursorMoved();
});

textEditor.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    e.preventDefault();
    exitTypeMode();
  } else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    exitTypeMode();
  } else {
    if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'ArrowUp' ||
      e.key === 'ArrowDown' ||
      e.key === 'Home' ||
      e.key === 'End' ||
      e.key === 'PageUp' ||
      e.key === 'PageDown'
    ) {
      liveTyper?.notifyCursorMoved();
    }
    void ensureAudioUnlocked();
  }
});

stopBtn.addEventListener('click', () => {
  if (isTypingMode) {
    liveTyper?.stopSpeech();
    hideFocusPill();
    hideTargetPill();
    lastLiveLatencyMs = null;
    updateStatusIdle();
    textEditor.focus();
    return;
  }
  stopAndDisarm();
});

backendSelect.addEventListener('change', () => {
  const next = backendSelect.value as BackendKind;
  backendLabel.textContent = backendSelect.selectedOptions[0]?.textContent ?? 'Auto';
  if (next !== currentBackend) void initEngine(next);
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !isTypingMode) {
    stopAndDisarm();
  }
});

const TAB_LABELS = PASSAGES.map((p) => p.label.split(' ')[0]);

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
    if (isTypingMode) {
      isTypingMode = false;
      liveTyper?.deactivate();
      proseSlot.classList.remove('typing-mode');
      typeBtn.textContent = 'Type';
      typeBtn.classList.remove('accent');
      textEditor.classList.add('hidden');
      textEditor.style.height = '';
    }
    activePassageIdx = idx;
    lastPresetPassageIdx = idx;
    updatePassageTabState();
    renderTextWall(passage.title, passage.body);
  });
  passageTabs.appendChild(btn);
});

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
