// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Minimalist Dark Lossless Hyper-Scrubbing Demo (Desktop + Mobile Touch)

import './style.css';
import {
  VeloxAudioPlayer,
  VeloxEngine,
  VeloxScrubber,
  VeloxWorkerClient,
  detectCapabilities,
  segmentDocument,
  type BackendKind,
  type PrewarmProgress,
  type ScrubberMetrics,
  type ScrubberVisualState,
  type SegmentedDocument,
  type StreamingSynthesizer,
} from 'velox-tts';
import { PASSAGES } from './passages.ts';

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

// O(1) DOM highlight tracking
let prevPlayheadWord = -1;
let prevTargetWord = -1;
let prevPlayheadWasWarp = false;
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
    <div class="warm-line"><div class="warm-fill" id="warm-fill"></div></div>
  </header>

  <main class="stage">
    <h1 class="title" id="passage-title"></h1>
    <div class="prose-slot">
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
            : 'Hover to glide · sweep fast across lines or paragraphs to hyper-warp · click to snap · Esc to stop'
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
const warmFill = document.querySelector<HTMLDivElement>('#warm-fill')!;
const passageTitle = document.querySelector<HTMLHeadingElement>('#passage-title')!;
const textWall = document.querySelector<HTMLDivElement>('#text-wall')!;
const textEditor = document.querySelector<HTMLTextAreaElement>('#text-editor')!;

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

function clearHighlights(): void {
  if (prevPlayheadWord >= 0) {
    wordSpans[prevPlayheadWord]?.classList.remove('playing', 'warping');
  }
  if (prevTargetWord >= 0) {
    wordSpans[prevTargetWord]?.classList.remove('cursor-target');
  }
  prevPlayheadWord = -1;
  prevTargetWord = -1;
  prevPlayheadWasWarp = false;
}

function applyVisualState(state: ScrubberVisualState): void {
  const isWarp = state.playing && state.mode === 'warping';
  const isElastic = state.playing && state.mode === 'catching-up';

  statusDot.classList.remove('ready', 'speaking', 'warping');
  if (isWarp) statusDot.classList.add('warping');
  else if (state.playing) statusDot.classList.add('speaking');
  else if (synth) statusDot.classList.add('ready');

  const nextPlay = state.playing ? state.playheadWordIndex : -1;
  if (nextPlay !== prevPlayheadWord || isWarp !== prevPlayheadWasWarp) {
    if (prevPlayheadWord >= 0) {
      wordSpans[prevPlayheadWord]?.classList.remove('playing', 'warping');
    }
    if (nextPlay >= 0) {
      wordSpans[nextPlay]?.classList.add(isWarp ? 'warping' : 'playing');
    }
    prevPlayheadWord = nextPlay;
    prevPlayheadWasWarp = isWarp;
  }

  const nextTarget =
    state.playing && state.targetWordIndex >= 0 && state.targetWordIndex !== nextPlay
      ? state.targetWordIndex
      : -1;
  if (nextTarget !== prevTargetWord) {
    if (prevTargetWord >= 0) wordSpans[prevTargetWord]?.classList.remove('cursor-target');
    if (nextTarget >= 0) wordSpans[nextTarget]?.classList.add('cursor-target');
    prevTargetWord = nextTarget;
  }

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
    statusBtn.textContent = `${state.rate.toFixed(2)}× elastic`;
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

function applyPrewarm(progress: PrewarmProgress): void {
  const pct = progress.total > 0 ? (progress.done / progress.total) * 100 : 100;
  warmFill.style.width = `${pct.toFixed(1)}%`;
  warmFill.classList.toggle('done', progress.ready);
  if (progress.ready && !audioUnlocked) {
    // Subtle refresh once engine finishes warming
    updateStatusIdle();
  }
}

// ---- Passage Rendering & Zero-Layout-Shift In-Place Editing ----

function renderTextWall(title: string, text: string): void {
  activeText = text;
  passageTitle.textContent = title;
  clearHighlights();
  lastScrubbedWord = -1;

  warmFill.classList.remove('done');
  warmFill.style.width = '0%';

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
}

function autoSizeEditor(minHeightPx: number): void {
  textEditor.style.height = 'auto';
  textEditor.style.height = `${Math.max(minHeightPx, textEditor.scrollHeight)}px`;
}

let editBaselineHeight = 0;

function enterEditMode(): void {
  if (isEditing) return;
  scrubber?.stop();
  clearHighlights();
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
    onPrewarm: applyPrewarm,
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

// ---- Word Hit-Testing (Exact + Space-Gap Tolerant for Smooth Finger Scrubbing) ----

function findWordAtPoint(clientX: number, clientY: number): number {
  const el = document.elementFromPoint(clientX, clientY) as HTMLElement | null;
  const direct = el?.closest<HTMLSpanElement>('.word');
  if (direct?.dataset.w !== undefined) {
    const idx = Number(direct.dataset.w);
    if (!Number.isNaN(idx)) return idx;
  }

  // Fallback for spaces/margins between words on touch drag: pick closest word on this line
  let bestIdx = -1;
  let bestScore = Infinity;
  for (let i = 0; i < wordSpans.length; i++) {
    const span = wordSpans[i];
    if (!span) continue;
    const r = span.getBoundingClientRect();
    if (r.bottom < clientY - 26 || r.top > clientY + 26) continue;
    const dy = clientY < r.top ? r.top - clientY : clientY > r.bottom ? clientY - r.bottom : 0;
    const dx = clientX < r.left ? r.left - clientX : clientX > r.right ? clientX - r.right : 0;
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
    if (prevTargetWord >= 0) wordSpans[prevTargetWord]?.classList.remove('cursor-target');
    wordSpans[idx]?.classList.add('cursor-target');
    prevTargetWord = idx;
  }
});

textWall.addEventListener('pointerleave', () => {
  lastScrubbedWord = -1;
});

textWall.addEventListener('click', (e) => {
  if (isEditing) return;
  if (performance.now() - lastTouchEndTime < 450) return; // Already handled by touch tap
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

// ---- Mobile Touch Gesture Engine (Zero Conflict With Native Vertical Scroll!) ----
//
// - Quick tap on any word -> unlocks audio & snaps immediately to that word
// - Vertical swipe -> native browser scroll (touch-action: pan-y, never blocked!)
// - Horizontal slide -> immediate 0 ms scrub lock along lines
// - Brief 180 ms hold -> 2D scrub lock (glide freely across lines & paragraphs!)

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
    // Synchronously initiate AudioContext unlock on the very first touch gesture!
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
        // Horizontal drag -> engage seamless scrub immediately!
        touchMode = 'scrub';
        textWall.classList.add('scrubbing');
      } else {
        // Vertical swipe -> hand off cleanly to native scrolling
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
  clearHighlights();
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
    clearHighlights();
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

// ---- Boot ----
renderTextWall(PASSAGES[0].title, PASSAGES[0].body);
void initEngine('auto');
