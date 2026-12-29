// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Real-Time Hover Word-Scrubbing Demo using Intl.Segmenter + Duplex Streaming

import './style.css';
import {
  VeloxAudioPlayer,
  VeloxEngine,
  VeloxWorkerClient,
  detectCapabilities,
  extractPhraseWindow,
  extractSingleWord,
  segmentWords,
  type AudioChunk,
  type BackendKind,
  type StreamingSynthesizer,
  type VeloxDuplexSession,
  type WordSegment,
} from 'velox-tts';
import { PASSAGES } from './passages.ts';

type ScrubMode = 'word' | 'phrase';

const BACKEND_LABELS: Record<Exclude<BackendKind, 'auto'>, string> = {
  'wat-relaxed': 'WAT Relaxed SIMD',
  'wat-simd128': 'WAT Standard SIMD128',
  'c-relaxed': 'Modern C23 Relaxed SIMD',
  'c-simd128': 'Modern C23 SIMD128',
};

const caps = detectCapabilities();
const wasmBaseUrl = new URL(`${import.meta.env.BASE_URL}wasm/`, window.location.href).href;

let synth: StreamingSynthesizer | null = null;
let workerClient: VeloxWorkerClient | null = null;
let duplex: VeloxDuplexSession | null = null;
let currentBackend: BackendKind = 'auto';
let scrubMode: ScrubMode = 'word';
let audioUnlocked = false;
let muted = false;
let isPlaying = false;

let segments: WordSegment[] = [];
let wordSpans: HTMLSpanElement[] = [];
let lastWordIdx = -1;
let lastHoverTime = 0;
let activeHighlight: number[] = [];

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
        <button id="stop-btn" type="button" title="Cancel speech immediately (Esc)">Stop</button>
      </div>
    </header>

    <div class="toolbar">
      <div class="group" role="group" aria-label="Scrubbing Mode">
        <span class="group-label">Scrub Mode</span>
        <button id="mode-word" type="button" class="active-toggle">Word Glide</button>
        <button id="mode-phrase" type="button">Read From Cursor</button>
      </div>
      <div class="group" role="group" aria-label="Passage">
        <span class="group-label">Text</span>
        <div id="passage-btns" class="group"></div>
        <button id="edit-btn" type="button">Edit Text</button>
      </div>
    </div>

    <div class="editor-wrap" id="editor-wrap">
      <textarea id="custom-textarea" placeholder="Paste any English text to scrub word by word…"></textarea>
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
        <span class="metric-label">First Audio (TTFA)</span>
        <span class="metric-value" id="hud-ttfa">—</span>
      </div>
      <div class="metric">
        <span class="metric-label">Compute Speed</span>
        <span class="metric-value" id="hud-speed">—</span>
      </div>
      <div class="metric">
        <span class="metric-label">Active Scrub Token</span>
        <span class="metric-value" id="hud-token">Hover any word…</span>
      </div>
    </section>

    <div class="unlock-banner" id="unlock-banner">
      <span><strong>Click anywhere on the text</strong> (or press the button) once to unlock Web Audio, then hover words to scrub speech in real time.</span>
      <button id="unlock-btn" type="button" class="primary">Enable Audio</button>
    </div>

    <main class="reader-card">
      <h2 class="passage-title" id="passage-title"></h2>
      <div class="text-wall" id="text-wall" aria-label="Hoverable text wall"></div>
    </main>

    <footer class="footer">
      <strong>Velox TTS</strong> — 100% offline WebAssembly SIMD128 / Relaxed SIMD duplex-streaming speech engine
      using native <code>Intl.Segmenter</code> + <code>AudioWorklet</code> ring buffer.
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
const modeWordBtn = document.querySelector<HTMLButtonElement>('#mode-word')!;
const modePhraseBtn = document.querySelector<HTMLButtonElement>('#mode-phrase')!;
const passageBtnsWrap = document.querySelector<HTMLDivElement>('#passage-btns')!;
const editBtn = document.querySelector<HTMLButtonElement>('#edit-btn')!;
const editorWrap = document.querySelector<HTMLDivElement>('#editor-wrap')!;
const customTextarea = document.querySelector<HTMLTextAreaElement>('#custom-textarea')!;
const cancelEditBtn = document.querySelector<HTMLButtonElement>('#cancel-edit-btn')!;
const applyEditBtn = document.querySelector<HTMLButtonElement>('#apply-edit-btn')!;
const unlockBanner = document.querySelector<HTMLDivElement>('#unlock-banner')!;
const unlockBtn = document.querySelector<HTMLButtonElement>('#unlock-btn')!;
const hudEngine = document.querySelector<HTMLSpanElement>('#hud-engine')!;
const hudTtfa = document.querySelector<HTMLSpanElement>('#hud-ttfa')!;
const hudSpeed = document.querySelector<HTMLSpanElement>('#hud-speed')!;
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
  if (caps.audioWorklet) parts.push('AudioWorklet');
  capBadge.textContent = parts.join(' · ');
  if (caps.simd128) capBadge.classList.add('live');
}

function clearHighlights(): void {
  for (const idx of activeHighlight) {
    const el = wordSpans[idx];
    if (el) el.classList.remove('active', 'in-phrase');
  }
  activeHighlight = [];
}

function highlightWords(primaryIdx: number, phraseIndices: number[]): void {
  clearHighlights();
  for (const idx of phraseIndices) {
    const el = wordSpans[idx];
    if (el) el.classList.add('in-phrase');
  }
  const primary = wordSpans[primaryIdx];
  if (primary) primary.classList.add('active');
  activeHighlight = phraseIndices.includes(primaryIdx)
    ? [...phraseIndices]
    : [primaryIdx, ...phraseIndices];
}

function renderPassage(title: string, text: string): void {
  passageTitle.textContent = title;
  segments = segmentWords(text, 'en');
  wordSpans = [];
  activeHighlight = [];
  lastWordIdx = -1;

  const frag = document.createDocumentFragment();
  for (const seg of segments) {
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
  duplex?.cancel();
  player.clear();
  clearHighlights();
  lastWordIdx = -1;
  hudToken.textContent = 'Stopped';
}

function attachDuplex(): void {
  duplex?.close();
  if (!synth) return;

  const session =
    synth instanceof VeloxWorkerClient
      ? synth.createDuplexStream({
          mode: 'scrub',
          flushDelayMs: 0,
          onCancel: () => player.clear(),
        })
      : (synth as VeloxEngine).createDuplexStream({
          mode: 'scrub',
          flushDelayMs: 0,
          onCancel: () => player.clear(),
        });

  duplex = session;

  // Background audio output consumer piping chunks directly into the AudioWorklet ring buffer
  let uttComputeMs = 0;
  let uttSamples = 0;
  let uttId = -1;

  void (async () => {
    try {
      for await (const chunk of session as AsyncIterable<AudioChunk>) {
        if (chunk.utteranceId !== uttId) {
          uttId = chunk.utteranceId;
          uttComputeMs = 0;
          uttSamples = 0;
        }
        uttComputeMs += chunk.computeMs;
        uttSamples += chunk.pcm.length;

        if (chunk.ttfaMs !== undefined) {
          hudTtfa.textContent = `${chunk.ttfaMs.toFixed(1)} ms`;
        }
        if (uttComputeMs > 0 && uttSamples > 0) {
          const audioMs = (uttSamples / chunk.sampleRate) * 1000;
          hudSpeed.textContent = `${(audioMs / uttComputeMs).toFixed(0)}× RT`;
        }

        if (audioUnlocked) {
          player.enqueue(chunk.pcm, chunk.sampleRate, true);
        }
      }
    } catch (err) {
      console.error('Duplex audio stream error:', err);
    }
  })();
}

async function initEngine(backend: BackendKind): Promise<void> {
  currentBackend = backend;
  hudEngine.innerHTML = `<span class="status-dot" id="status-dot"></span>Loading ${backend}…`;

  duplex?.close();
  duplex = null;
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
    attachDuplex();
  } catch (err) {
    console.warn('Worker init failed, falling back to main-thread WASM:', err);
    try {
      synth = await VeloxEngine.create({ backend, wasmBaseUrl });
      const label = BACKEND_LABELS[synth.backend];
      hudEngine.innerHTML = `<span class="status-dot ready" id="status-dot"></span>${label} (${synth.initMs.toFixed(0)} ms)`;
      attachDuplex();
    } catch (fatal) {
      hudEngine.textContent = `Error: ${fatal instanceof Error ? fatal.message : String(fatal)}`;
    }
  }
}

function handleWordHover(wordIdx: number, force = false): void {
  if (!duplex || !audioUnlocked) return;
  if (!force && wordIdx === lastWordIdx) return;

  const now = performance.now();
  const isSequentialGlide =
    scrubMode === 'word' &&
    lastWordIdx >= 0 &&
    wordIdx > lastWordIdx &&
    wordIdx - lastWordIdx <= 2 &&
    now - lastHoverTime < 420;

  lastWordIdx = wordIdx;
  lastHoverTime = now;

  if (scrubMode === 'word') {
    const word = extractSingleWord(segments, wordIdx);
    if (!word) return;
    highlightWords(wordIdx, [wordIdx]);
    hudToken.textContent = word;

    if (isSequentialGlide) {
      // Smooth word-by-word duplex stream when gliding steadily forward across words
      duplex.push(`${word} `);
    } else {
      // Instant preemption when jumping to a non-adjacent word
      duplex.replace(word);
    }
  } else {
    const { text, wordIndices } = extractPhraseWindow(segments, wordIdx, 18);
    if (!text) return;
    highlightWords(wordIdx, wordIndices);
    hudToken.textContent = text.length > 34 ? `${text.slice(0, 33)}…` : text;
    duplex.replace(text);
  }
}

// ---- Wire Events ----
textWall.addEventListener('pointerover', (e) => {
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  if (!target || target.dataset.wordIdx === undefined) return;
  const idx = Number(target.dataset.wordIdx);
  if (Number.isNaN(idx)) return;
  if (audioUnlocked) {
    handleWordHover(idx);
  } else {
    // Visual hover preview even before AudioContext unlock
    highlightWords(idx, [idx]);
    hudToken.textContent = `${extractSingleWord(segments, idx)} (click to hear)`;
  }
});

textWall.addEventListener('click', (e) => {
  const target = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>('.word');
  void ensureAudioUnlocked().then((ok) => {
    if (ok && target?.dataset.wordIdx !== undefined) {
      handleWordHover(Number(target.dataset.wordIdx), true);
    }
  });
});

unlockBtn.addEventListener('click', () => {
  void ensureAudioUnlocked();
});

stopBtn.addEventListener('click', stopSpeech);

muteBtn.addEventListener('click', () => {
  muted = !muted;
  player.setMuted(muted);
  muteBtn.textContent = muted ? 'Unmute' : 'Mute';
  muteBtn.classList.toggle('active-toggle', muted);
});

modeWordBtn.addEventListener('click', () => {
  scrubMode = 'word';
  modeWordBtn.classList.add('active-toggle');
  modePhraseBtn.classList.remove('active-toggle');
  stopSpeech();
});

modePhraseBtn.addEventListener('click', () => {
  scrubMode = 'phrase';
  modePhraseBtn.classList.add('active-toggle');
  modeWordBtn.classList.remove('active-toggle');
  stopSpeech();
});

backendSelect.addEventListener('change', () => {
  const chosen = backendSelect.value as BackendKind;
  if (chosen !== currentBackend) {
    stopSpeech();
    void initEngine(chosen);
  }
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    stopSpeech();
  }
});

// Passage buttons
let activePassageId = PASSAGES[0].id;
const passageButtons = new Map<string, HTMLButtonElement>();
for (const p of PASSAGES) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = p.label;
  if (p.id === activePassageId) btn.classList.add('active-toggle');
  btn.addEventListener('click', () => {
    activePassageId = p.id;
    for (const [id, b] of passageButtons) {
      b.classList.toggle('active-toggle', id === p.id);
    }
    editorWrap.classList.remove('open');
    stopSpeech();
    renderPassage(p.title, p.body);
  });
  passageButtons.set(p.id, btn);
  passageBtnsWrap.appendChild(btn);
}

editBtn.addEventListener('click', () => {
  const isOpen = editorWrap.classList.toggle('open');
  if (isOpen) {
    customTextarea.value = segments.map((s) => s.segment).join('');
    customTextarea.focus();
  }
});

cancelEditBtn.addEventListener('click', () => {
  editorWrap.classList.remove('open');
});

applyEditBtn.addEventListener('click', () => {
  const custom = customTextarea.value.trim();
  if (!custom) return;
  for (const b of passageButtons.values()) b.classList.remove('active-toggle');
  stopSpeech();
  renderPassage('Custom Passage', custom);
  editorWrap.classList.remove('open');
});

// ---- Boot ----
setCapBadge();
renderPassage(PASSAGES[0].title, PASSAGES[0].body);
void initEngine('auto');
