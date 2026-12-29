// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Unified Lossless Real-Time Speech Scrubbing Demo
// Uses Intl.Segmenter + WASM Host Word Timings + WSOLA Elastic Catch-Up + Equal-Power Crossfade Seek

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

const BACKEND_LABELS: Record<Exclude<BackendKind, 'auto'>, string> = {
  'wat-relaxed': 'WAT Relaxed SIMD',
  'wat-simd128': 'WAT Standard SIMD128',
  'c-relaxed': 'Modern C23 Relaxed SIMD',
  'c-simd128': 'Modern C23 SIMD128',
};

const SPEED_PRESETS = [0.85, 1.0, 1.25, 1.5] as const;

const caps = detectCapabilities();
const wasmBaseUrl = new URL(`${import.meta.env.BASE_URL}wasm/`, window.location.href).href;

let synth: StreamingSynthesizer | null = null;
let workerClient: VeloxWorkerClient | null = null;
let scrubber: VeloxScrubber | null = null;
let currentBackend: BackendKind = 'auto';
let baseRate = 1.0;
let elasticEnabled = true;
let audioUnlocked = false;
let muted = false;
let isPlaying = false;

let activePassageText = PASSAGES[0].body;
let doc: SegmentedDocument = segmentDocument(activePassageText, 'en');
let wordSpans: HTMLSpanElement[] = [];
let lastHoveredWord = -1;

// Active CSS class tracking for O(changed) DOM highlight updates at 30 Hz
let prevPlayheadWord = -1;
let prevTargetWord = -1;
let prevSentenceIdx = -1;
let prevCatchupRange: [number, number] = [-1, -1];

const player = new VeloxAudioPlayer({
  onStateChange: ({ playing }) => {
    isPlaying = playing;
    updateStatusDot();
  },
});

// ---- Build DOM ----
const app = document.querySelector<HTMLDivElement>('#app')!;
app.innerHTML = `
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <h1>Velox TTS</h1>
        <span class="badge" id="cap-badge">Probing WASM…</span>
      </div>
      <div class="controls">
        <select id="backend-select" aria-label="WASM Engine Backend">
          <option value="auto">Auto (Fastest Available)</option>
          <option value="wat-relaxed">WAT Relaxed SIMD (Hand-written)</option>
          <option value="wat-simd128">WAT Standard SIMD128 (Hand-written)</option>
          <option value="c-relaxed">Modern C23 Relaxed SIMD</option>
          <option value="c-simd128">Modern C23 Standard SIMD128</option>
        </select>
        <button id="mute-btn" type="button">Mute</button>
        <button id="stop-btn" type="button" title="Stop speech immediately (Esc)">Stop</button>
      </div>
    </header>

    <div class="toolbar">
      <div class="group" role="group" aria-label="Scrubbing Feel">
        <span class="group-label">Speed</span>
        <div id="speed-btns" class="group"></div>
        <button
          id="elastic-btn"
          type="button"
          class="active-toggle"
          title="Pitch-preserving WSOLA speeds up smoothly to catch your cursor 1–4 words ahead instead of cutting mid-word"
        >Elastic Catch-Up</button>
      </div>
      <div class="group" role="group" aria-label="Passage">
        <span class="group-label">Text</span>
        <div id="passage-btns" class="group"></div>
        <button id="edit-btn" type="button">Edit Text</button>
      </div>
    </div>

    <div class="editor-wrap" id="editor-wrap">
      <textarea id="custom-textarea" placeholder="Paste any English text to scrub seamlessly in real time…"></textarea>
      <div class="editor-actions">
        <button id="cancel-edit-btn" type="button">Cancel</button>
        <button id="apply-edit-btn" type="button" class="primary">Apply &amp; Segment</button>
      </div>
    </div>

    <section class="hud" aria-label="Live Engine Telemetry">
      <div class="metric">
        <span class="metric-label">Engine</span>
        <span class="metric-value" id="hud-engine"><span class="status-dot" id="status-dot"></span>Loading…</span>
      </div>
      <div class="metric">
        <span class="metric-label">Response / Cache</span>
        <span class="metric-value" id="hud-latency">—</span>
      </div>
      <div class="metric">
        <span class="metric-label">Voice Rate (WSOLA)</span>
        <span class="metric-value" id="hud-rate">1.00×</span>
      </div>
      <div class="metric">
        <span class="metric-label">Live Playhead</span>
        <span class="metric-value" id="hud-token">Hover any word…</span>
      </div>
    </section>

    <div class="unlock-banner" id="unlock-banner">
      <span><strong>Click anywhere on the text</strong> once to unlock Web Audio. Hover ahead to accelerate smoothly without cutting words, or sweep anywhere to crossfade-scrub in real time.</span>
      <button id="unlock-btn" type="button" class="primary">Enable Audio</button>
    </div>

    <main class="reader-card">
      <h2 class="passage-title" id="passage-title"></h2>
      <div class="text-wall" id="text-wall" aria-label="Lossless scrubbable text wall"></div>
    </main>

    <footer class="footer">
      <strong>Velox TTS</strong> — 100% offline WebAssembly SIMD128 / Relaxed SIMD speech engine
      combining native <code>Intl.Segmenter</code>, exact encoder word timestamps, pitch-preserving WSOLA
      elastic catch-up, and 18 ms equal-power crossfade seeking inside an <code>AudioWorklet</code>.
      Licensed under Apache-2.0. Reuses the Apache-2.0 voice weights and English G2P lexicon from
      <a href="https://github.com/kantiai/kanti-tts" target="_blank" rel="noreferrer">Kanti AI (kanti-tts)</a>
      and the <a href="https://github.com/cmusphinx/cmudict" target="_blank" rel="noreferrer">CMU Pronouncing Dictionary</a>
      (Copyright © 1993–2015 Carnegie Mellon University; see <code>NOTICE</code> &amp; <code>CMUDICT-LICENSE</code>).
    </footer>
  </div>
`;

const capBadge = document.querySelector<HTMLSpanElement>('#cap-badge')!;
const backendSelect = document.querySelector<HTMLSelectElement>('#backend-select')!;
const muteBtn = document.querySelector<HTMLButtonElement>('#mute-btn')!;
const stopBtn = document.querySelector<HTMLButtonElement>('#stop-btn')!;
const speedBtnsWrap = document.querySelector<HTMLDivElement>('#speed-btns')!;
const elasticBtn = document.querySelector<HTMLButtonElement>('#elastic-btn')!;
const passageBtnsWrap = document.querySelector<HTMLDivElement>('#passage-btns')!;
const editBtn = document.querySelector<HTMLButtonElement>('#edit-btn')!;
const editorWrap = document.querySelector<HTMLDivElement>('#editor-wrap')!;
const customTextarea = document.querySelector<HTMLTextAreaElement>('#custom-textarea')!;
const cancelEditBtn = document.querySelector<HTMLButtonElement>('#cancel-edit-btn')!;
const applyEditBtn = document.querySelector<HTMLButtonElement>('#apply-edit-btn')!;
const unlockBanner = document.querySelector<HTMLDivElement>('#unlock-banner')!;
const unlockBtn = document.querySelector<HTMLButtonElement>('#unlock-btn')!;
const hudEngine = document.querySelector<HTMLSpanElement>('#hud-engine')!;
const hudLatency = document.querySelector<HTMLSpanElement>('#hud-latency')!;
const hudRate = document.querySelector<HTMLSpanElement>('#hud-rate')!;
const hudToken = document.querySelector<HTMLSpanElement>('#hud-token')!;
const passageTitle = document.querySelector<HTMLHeadingElement>('#passage-title')!;
const textWall = document.querySelector<HTMLDivElement>('#text-wall')!;

function updateStatusDot(): void {
  const dot = document.querySelector<HTMLSpanElement>('#status-dot');
  if (!dot) return;
  dot.classList.remove('speaking', 'ready');
  if (isPlaying) dot.classList.add('speaking');
  else if (synth) dot.classList.add('ready');
}

function setCapBadge(): void {
  const parts: string[] = [];
  if (caps.relaxedSimd) parts.push('Relaxed SIMD');
  else if (caps.simd128) parts.push('SIMD128');
  else parts.push('No SIMD');
  if (caps.segmenter) parts.push('Intl.Segmenter');
  if (caps.audioWorklet) parts.push('WSOLA Worklet');
  capBadge.textContent = parts.join(' · ');
  if (caps.simd128) capBadge.classList.add('live');
}

function clearVisualHighlights(): void {
  if (prevSentenceIdx >= 0 && prevSentenceIdx < doc.sentences.length) {
    const sent = doc.sentences[prevSentenceIdx];
    for (let i = sent.firstWordIndex; i <= sent.lastWordIndex; i++) {
      wordSpans[i]?.classList.remove('sentence-active');
    }
  }
  if (prevCatchupRange[0] >= 0) {
    for (let i = prevCatchupRange[0]; i <= prevCatchupRange[1]; i++) {
      wordSpans[i]?.classList.remove('catchup-path');
    }
  }
  if (prevPlayheadWord >= 0) wordSpans[prevPlayheadWord]?.classList.remove('playing');
  if (prevTargetWord >= 0) wordSpans[prevTargetWord]?.classList.remove('cursor-target');

  prevPlayheadWord = -1;
  prevTargetWord = -1;
  prevSentenceIdx = -1;
  prevCatchupRange = [-1, -1];
}

function applyVisualState(state: ScrubberVisualState): void {
  isPlaying = state.playing;
  updateStatusDot();

  // 1. Update subtle sentence highlight only when active sentence changes
  const nextSent = state.playing ? state.sentenceIndex : -1;
  if (nextSent !== prevSentenceIdx) {
    if (prevSentenceIdx >= 0 && prevSentenceIdx < doc.sentences.length) {
      const oldSent = doc.sentences[prevSentenceIdx];
      for (let i = oldSent.firstWordIndex; i <= oldSent.lastWordIndex; i++) {
        wordSpans[i]?.classList.remove('sentence-active');
      }
    }
    if (nextSent >= 0 && nextSent < doc.sentences.length) {
      const newSent = doc.sentences[nextSent];
      for (let i = newSent.firstWordIndex; i <= newSent.lastWordIndex; i++) {
        wordSpans[i]?.classList.add('sentence-active');
      }
    }
    prevSentenceIdx = nextSent;
  }

  // 2. Update elastic catch-up trail between live playhead and cursor target
  const nextRange: [number, number] =
    state.playing &&
    state.mode === 'catching-up' &&
    state.playheadWordIndex >= 0 &&
    state.targetWordIndex > state.playheadWordIndex
      ? [state.playheadWordIndex + 1, state.targetWordIndex - 1]
      : [-1, -1];

  if (nextRange[0] !== prevCatchupRange[0] || nextRange[1] !== prevCatchupRange[1]) {
    if (prevCatchupRange[0] >= 0) {
      for (let i = prevCatchupRange[0]; i <= prevCatchupRange[1]; i++) {
        wordSpans[i]?.classList.remove('catchup-path');
      }
    }
    if (nextRange[0] >= 0 && nextRange[0] <= nextRange[1]) {
      for (let i = nextRange[0]; i <= nextRange[1]; i++) {
        wordSpans[i]?.classList.add('catchup-path');
      }
    }
    prevCatchupRange = nextRange;
  }

  // 3. Update live spoken playhead highlight
  const nextPlayhead = state.playing ? state.playheadWordIndex : -1;
  if (nextPlayhead !== prevPlayheadWord) {
    if (prevPlayheadWord >= 0) wordSpans[prevPlayheadWord]?.classList.remove('playing');
    if (nextPlayhead >= 0) wordSpans[nextPlayhead]?.classList.add('playing');
    prevPlayheadWord = nextPlayhead;
  }

  // 4. Update cursor catch-up target halo
  const nextTarget =
    state.playing && state.targetWordIndex >= 0 && state.targetWordIndex !== nextPlayhead
      ? state.targetWordIndex
      : -1;
  if (nextTarget !== prevTargetWord) {
    if (prevTargetWord >= 0) wordSpans[prevTargetWord]?.classList.remove('cursor-target');
    if (nextTarget >= 0) wordSpans[nextTarget]?.classList.add('cursor-target');
    prevTargetWord = nextTarget;
  }

  // 5. Update HUD voice rate & active token
  const isElasticBoost = state.playing && state.mode === 'catching-up' && state.rate > baseRate + 0.04;
  hudRate.textContent = isElasticBoost
    ? `${state.rate.toFixed(2)}× elastic`
    : `${state.rate.toFixed(2)}×`;
  hudRate.classList.toggle('elastic-active', isElasticBoost);

  if (!state.playing) {
    hudToken.textContent = 'Hover any word…';
  } else {
    const spoken = doc.words[state.playheadWordIndex]?.segment ?? '';
    if (nextTarget >= 0) {
      const targetWord = doc.words[nextTarget]?.segment ?? '';
      hudToken.textContent = `${spoken} → ${targetWord}`;
    } else {
      hudToken.textContent = spoken || '…';
    }
  }
}

function applyMetrics(metrics: ScrubberMetrics): void {
  if (metrics.cached) {
    const rt = metrics.xRealtime > 0 ? ` · ${metrics.xRealtime.toFixed(0)}× RT` : '';
    hudLatency.textContent = `0.0 ms cache${rt}`;
  } else if (metrics.xRealtime > 0) {
    hudLatency.textContent = `${metrics.ttfaMs.toFixed(1)} ms · ${metrics.xRealtime.toFixed(0)}× RT`;
  } else {
    hudLatency.textContent = `${metrics.ttfaMs.toFixed(1)} ms TTFA`;
  }
}

function renderPassage(title: string, text: string): void {
  activePassageText = text;
  passageTitle.textContent = title;

  clearVisualHighlights();
  doc = scrubber ? scrubber.setDocument(text) : segmentDocument(text, 'en');
  wordSpans = [];
  lastHoveredWord = -1;

  const frag = document.createDocumentFragment();
  for (const seg of doc.segments) {
    if (seg.isWordLike) {
      const span = document.createElement('span');
      span.className = 'word';
      span.textContent = seg.segment;
      span.dataset.wordIdx = String(seg.wordIndex);
      wordSpans[seg.wordIndex] = span;
      frag.appendChild(span);
    } else {
      frag.appendChild(document.createTextNode(seg.segment));
    }
  }
  textWall.replaceChildren(frag);
}

async function ensureAudioUnlocked(): Promise<boolean> {
  if (audioUnlocked) return true;
  try {
    await player.unlock();
    audioUnlocked = true;
    unlockBanner.classList.add('hidden');
    return true;
  } catch (err) {
    console.warn('AudioContext unlock deferred until user gesture:', err);
    return false;
  }
}

function stopSpeech(): void {
  scrubber?.stop();
  clearVisualHighlights();
  lastHoveredWord = -1;
  hudToken.textContent = 'Stopped';
  hudRate.textContent = `${baseRate.toFixed(2)}×`;
  hudRate.classList.remove('elastic-active');
}

function attachScrubber(): void {
  if (!synth) return;
  if (scrubber) {
    scrubber.setSynthesizer(synth);
    doc = scrubber.setDocument(activePassageText);
    return;
  }
  scrubber = new VeloxScrubber(synth, player, {
    baseRate,
    elasticCatchUp: elasticEnabled,
    onState: applyVisualState,
    onMetrics: applyMetrics,
  });
  doc = scrubber.setDocument(activePassageText);
}

async function initEngine(backend: BackendKind): Promise<void> {
  currentBackend = backend;
  hudEngine.innerHTML = `<span class="status-dot" id="status-dot"></span>Loading ${backend}…`;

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

    const label = BACKEND_LABELS[synth.backend];
    hudEngine.innerHTML = `<span class="status-dot ready" id="status-dot"></span>${label} (${synth.initMs.toFixed(0)} ms)`;
    attachScrubber();
  } catch (err) {
    console.warn('Worker init failed, falling back to main-thread WASM:', err);
    try {
      synth = await VeloxEngine.create({ backend, wasmBaseUrl });
      const label = BACKEND_LABELS[synth.backend];
      hudEngine.innerHTML = `<span class="status-dot ready" id="status-dot"></span>${label} (${synth.initMs.toFixed(0)} ms)`;
      attachScrubber();
    } catch (fatal) {
      hudEngine.textContent = `Error: ${fatal instanceof Error ? fatal.message : String(fatal)}`;
    }
  }
}

// ---- Wire Text Scrubbing Events ----
textWall.addEventListener('pointerover', (e) => {
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  if (!target || target.dataset.wordIdx === undefined) return;
  const idx = Number(target.dataset.wordIdx);
  if (Number.isNaN(idx)) return;

  if (audioUnlocked && scrubber) {
    if (idx === lastHoveredWord) return;
    lastHoveredWord = idx;
    scrubber.scrubToWord(idx);
  } else {
    // Visual hover preview before AudioContext unlock
    if (prevTargetWord >= 0) wordSpans[prevTargetWord]?.classList.remove('cursor-target');
    wordSpans[idx]?.classList.add('cursor-target');
    prevTargetWord = idx;
    const word = doc.words[idx]?.segment ?? '';
    hudToken.textContent = `${word} (click to enable audio)`;
  }
});

textWall.addEventListener('pointerleave', () => {
  // Allow re-entering the same word later to actively scrub again
  lastHoveredWord = -1;
});

textWall.addEventListener('click', (e) => {
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  void ensureAudioUnlocked().then((ok) => {
    if (ok && scrubber && target?.dataset.wordIdx !== undefined) {
      const idx = Number(target.dataset.wordIdx);
      if (!Number.isNaN(idx)) {
        lastHoveredWord = idx;
        scrubber.scrubToWord(idx, { immediate: true });
      }
    }
  });
});

unlockBtn.addEventListener('click', () => {
  void ensureAudioUnlocked();
});

// ---- Wire Controls ----
backendSelect.addEventListener('change', () => {
  const next = backendSelect.value as BackendKind;
  if (next !== currentBackend) {
    void initEngine(next);
  }
});

muteBtn.addEventListener('click', () => {
  muted = !muted;
  player.setMuted(muted);
  muteBtn.textContent = muted ? 'Unmute' : 'Mute';
  muteBtn.classList.toggle('active-toggle', muted);
});

stopBtn.addEventListener('click', () => {
  stopSpeech();
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') stopSpeech();
});

// Speed preset buttons
for (const preset of SPEED_PRESETS) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = `${preset === 1.0 ? '1.0' : preset}×`;
  btn.dataset.rate = String(preset);
  if (preset === baseRate) btn.classList.add('active-toggle');
  btn.addEventListener('click', () => {
    baseRate = preset;
    scrubber?.setBaseRate(baseRate);
    hudRate.textContent = `${baseRate.toFixed(2)}×`;
    for (const child of speedBtnsWrap.querySelectorAll('button')) {
      child.classList.toggle('active-toggle', child === btn);
    }
  });
  speedBtnsWrap.appendChild(btn);
}

// Elastic catch-up toggle
elasticBtn.addEventListener('click', () => {
  elasticEnabled = !elasticEnabled;
  elasticBtn.classList.toggle('active-toggle', elasticEnabled);
  elasticBtn.textContent = elasticEnabled ? 'Elastic Catch-Up' : 'Direct Crossfade';
  scrubber?.setElasticCatchUp(elasticEnabled);
});

// Passage switcher buttons
PASSAGES.forEach((passage, index) => {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = passage.label;
  if (index === 0) btn.classList.add('active-toggle');
  btn.addEventListener('click', () => {
    for (const child of passageBtnsWrap.querySelectorAll('button')) {
      child.classList.remove('active-toggle');
    }
    btn.classList.add('active-toggle');
    editorWrap.classList.remove('open');
    renderPassage(passage.title, passage.body);
  });
  passageBtnsWrap.appendChild(btn);
});

editBtn.addEventListener('click', () => {
  const opening = !editorWrap.classList.contains('open');
  editorWrap.classList.toggle('open', opening);
  if (opening) {
    customTextarea.value = activePassageText;
    customTextarea.focus();
  }
});

cancelEditBtn.addEventListener('click', () => {
  editorWrap.classList.remove('open');
});

applyEditBtn.addEventListener('click', () => {
  const nextText = customTextarea.value.trim();
  if (!nextText) return;
  for (const child of passageBtnsWrap.querySelectorAll('button')) {
    child.classList.remove('active-toggle');
  }
  editorWrap.classList.remove('open');
  renderPassage('Custom Passage', nextText);
});

// ---- Boot ----
setCapBadge();
renderPassage(PASSAGES[0].title, PASSAGES[0].body);
void initEngine('auto');
