// SPDX-License-Identifier: Apache-2.0
// Interactive Heavy Gunmetal Hardware Console Demo (built strictly atop core warp-tts + AudioPlayer)

import './style.css';
import {
  AudioPlayer,
  SpeechEngine,
  WorkerClient,
  detectCapabilities,
  type BackendKind,
  type StreamingSynthesizer,
} from 'warp-tts';
import guardedClosedUrl from './assets/hw/guarded-closed.png';
import guardedOpenUrl from './assets/hw/guarded-open.png';
import gunmetalSurfaceUrl from './assets/hw/gunmetal-surface.jpg';
import keycapGunmetalUrl from './assets/hw/keycap-gunmetal.png';
import killStopUrl from './assets/hw/kill-stop.png';
import knobGunmetalUrl from './assets/hw/knob-gunmetal.png';
import knobPinkBezelUrl from './assets/hw/knob-pink-bezel.png';
import knobPinkRotorUrl from './assets/hw/knob-pink-rotor.png';
import toggleDownUrl from './assets/hw/toggle-down.png';
import toggleUpUrl from './assets/hw/toggle-up.png';
import torxScrewUrl from './assets/hw/torx-screw.png';
import { RotaryDialController, detentIndexToAngle } from './controls.ts';
import { TactileAudio } from './haptics.ts';
import { LiveTypeSpeaker } from './live-typer.ts';
import { APP_META } from './meta.ts';
import { PASSAGES } from './passages.ts';
import { segmentLiveTypeDocument } from './punctuation.ts';
import { SpeechScrubber, type ScrubberVisualState } from './scrubber.ts';
import { segmentDocument, type SegmentedDocument } from './segmenter.ts';
import { AudioMeterBridge, DotMatrixSpectrum } from './spectrum.ts';

interface WordBox {
  x: number;
  y: number;
  w: number;
  h: number;
  lineIdx: number;
}

const SPEED_PRESETS = [0.5, 0.75, 1, 1.5, 2, 4] as const;
const GAIN_STEPS = 11; // 0% to 100% in 10% detents

interface CoreOption {
  readonly id: BackendKind;
  readonly short: string;
  readonly badge: string;
  readonly title: string;
}

const CORE_OPTIONS: readonly CoreOption[] = [
  { id: 'auto', short: 'AUTO', badge: 'AUTO·SIMD', title: 'Automatic fastest WebAssembly backend' },
  { id: 'wat-relaxed', short: 'WAT·R', badge: 'WAT·RLX', title: 'Hand-written WAT Relaxed SIMD' },
  { id: 'wat-simd128', short: 'WAT·S', badge: 'WAT·128', title: 'Hand-written WAT Standard SIMD128' },
  { id: 'c-relaxed', short: 'C23·R', badge: 'C23·RLX', title: 'Modern C23 Relaxed SIMD' },
  { id: 'c-simd128', short: 'C23·S', badge: 'C23·128', title: 'Modern C23 Standard SIMD128' },
];

const caps = detectCapabilities();
const isCoarsePointer =
  typeof window !== 'undefined' &&
  typeof window.matchMedia === 'function' &&
  window.matchMedia('(pointer: coarse)').matches;

const baseHref = import.meta.env.BASE_URL;
const wasmBaseUrl = new URL(`${baseHref}wasm/`, window.location.href).href;
const soundsBaseUrl = new URL(`${baseHref}sounds/btn/`, window.location.href).href;

const haptics = new TactileAudio(soundsBaseUrl);

let synth: StreamingSynthesizer | null = null;
let workerClient: WorkerClient | null = null;
let scrubber: SpeechScrubber | null = null;
let liveTyper: LiveTypeSpeaker | null = null;
let currentBackend: BackendKind = 'auto';
let speedIdx = 3; // 1.5x default
let baseRate: number = SPEED_PRESETS[speedIdx];
let gainStep = GAIN_STEPS - 1; // 100% default
let audioUnlocked = false;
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
      stopBtn.classList.remove('is-live');
      emitterGrille.classList.remove('is-emitting');
      if (synth) statusDot.classList.add('ready');
    }
  },
});
const meterBridge = new AudioMeterBridge(player);

document.title = APP_META.title.toLowerCase();

function buildRadialTicksHtml(): string {
  return SPEED_PRESETS.map((rate, i) => {
    const angle = detentIndexToAngle(i, SPEED_PRESETS.length, -135, 135);
    const rad = ((angle - 90) * Math.PI) / 180;
    const tx = 50 + Math.cos(rad) * 46.5;
    const ty = 50 + Math.sin(rad) * 45.5;
    const px = 50 + Math.cos(rad) * 35.8;
    const py = 50 + Math.sin(rad) * 35.8;
    const activeCls = i === speedIdx ? ' is-active' : '';
    return `
      <span class="dial-pip${activeCls}" data-pip="${i}" style="left:${px.toFixed(2)}%;top:${py.toFixed(2)}%"></span>
      <button
        type="button"
        class="dial-stop${activeCls}"
        data-speed-idx="${i}"
        style="left:${tx.toFixed(2)}%;top:${ty.toFixed(2)}%"
        aria-label="Set speed to ${rate}x"
      >${rate}×</button>
    `;
  }).join('');
}

function buildCoreButtonsHtml(): string {
  return CORE_OPTIONS.map((opt, idx) => {
    const activeCls = idx === 0 ? ' is-active' : '';
    return `
      <button
        type="button"
        class="core-key${activeCls}"
        role="radio"
        aria-checked="${idx === 0 ? 'true' : 'false'}"
        data-backend="${opt.id}"
        title="${opt.title}"
      >
        <img class="keycap-bg" src="${keycapGunmetalUrl}" alt="" draggable="false" />
        <span class="core-key-content">
          <span class="core-key-label">${opt.short}</span>
          <span class="core-key-led" aria-hidden="true"></span>
        </span>
      </button>
    `;
  }).join('');
}

function buildSpeakerHolesHtml(): string {
  const holes: string[] = [];
  for (let i = 0; i < 55; i++) {
    holes.push('<span class="grille-hole"></span>');
  }
  return holes.join('');
}

function screwHtml(posClass: string): string {
  return `<span class="screw-slot ${posClass}" aria-hidden="true"><img src="${torxScrewUrl}" alt="" draggable="false" /></span>`;
}

// ---- Photorealistic Heavy Gunmetal Hardware Console DOM ----
const app = document.querySelector<HTMLDivElement>('#app')!;
app.innerHTML = `
  <div class="desk">
    <section
      class="chassis"
      style="--gunmetal-tex: url('${gunmetalSurfaceUrl}')"
      aria-label="${APP_META.title} tactile gunmetal neural speech synthesizer"
    >
      ${screwHtml('screw-tl')}
      ${screwHtml('screw-tr')}
      ${screwHtml('screw-bl')}
      ${screwHtml('screw-br')}

      <header class="faceplate-head">
        <div class="brand-lockup">
          <span class="brand-mark" aria-hidden="true">${APP_META.logoSvg}</span>
          <span class="brand-wordmark">${APP_META.title}</span>
          <span class="brand-divider" aria-hidden="true"></span>
          <span class="silk-model">MODEL 01 · GUNMETAL EDITION</span>
        </div>
        <div class="faceplate-specs">
          <span class="silk-spec">24 kHz · 4-BIT WASM</span>
          <span class="core-badge" id="core-badge">AUTO·SIMD</span>
        </div>
      </header>

      <div class="display-bezel">
        <div class="display-screen">
          <div class="oled-bar">
            <div class="oled-left">
              <span class="led-jewel" id="status-dot" aria-hidden="true"></span>
              <button id="status-btn" class="oled-status needs-start" type="button">
                ${isCoarsePointer ? 'TAP ANY WORD' : 'CLICK ANY WORD'}
              </button>
              <span class="oled-mode-chip" id="oled-mode-chip">SCRUB</span>
            </div>
            <div class="oled-right">
              <div class="spectrum-frame" aria-hidden="true">
                <canvas id="spectrum-canvas" class="spectrum-canvas"></canvas>
              </div>
              <span class="oled-rate-tag" id="oled-rate-tag">1.5×</span>
            </div>
          </div>

          <main class="display-stage" id="display-stage">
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
          </main>
        </div>
      </div>

      <div class="deck" role="region" aria-label="Hardware controls">
        <!-- Bay 01: Heavy Gunmetal Sculpted Passage Keys -->
        <div class="bay bay-passages">
          <div class="bay-head">
            <span class="bay-idx">01</span>
            <span class="bay-name">PASSAGE</span>
          </div>
          <div class="key-well" id="passage-tabs" role="tablist" aria-label="Demo passages"></div>
        </div>

        <!-- Bay 02: Photorealistic CNC Diamond-Knurled Pink Rotary Dial -->
        <div class="bay bay-rate">
          <div class="bay-head">
            <span class="bay-idx">02</span>
            <span class="bay-name">SPEED</span>
            <span class="bay-readout" id="rate-readout">1.5×</span>
          </div>
          <div class="dial-stage">
            <div class="dial-scale" id="rate-scale">
              ${buildRadialTicksHtml()}
            </div>
            <div
              id="rate-knob"
              class="rotary-knob"
              tabindex="0"
              aria-label="Reading speed dial"
              title="Drag, scroll, or click to adjust reading speed"
            >
              <div class="knob-shadow"></div>
              <img class="knob-bezel-img" src="${knobPinkBezelUrl}" alt="" draggable="false" />
              <div class="knob-rotor" id="rate-knob-cap">
                <img class="knob-rotor-img" src="${knobPinkRotorUrl}" alt="" draggable="false" />
              </div>
              <div class="knob-fixed-sheen" aria-hidden="true"></div>
            </div>
          </div>
        </div>

        <!-- Bay 03: Prominent Aerospace Guarded Safety Switch (LIVE TYPE) -->
        <div class="bay bay-type">
          <div class="bay-head">
            <span class="bay-idx">03</span>
            <span class="bay-name">LIVE TYPE</span>
          </div>
          <div class="guarded-bay">
            <button
              id="mode-toggle"
              class="guarded-switch"
              type="button"
              role="switch"
              aria-checked="false"
              aria-label="Lift safety guard to toggle live type-to-speak mode"
              title="Flip safety cover to arm Live Type-to-Speak mode"
            >
              <span class="guarded-stage">
                <img class="guarded-img guarded-img-closed" src="${guardedClosedUrl}" alt="" draggable="false" />
                <img class="guarded-img guarded-img-open" src="${guardedOpenUrl}" alt="" draggable="false" />
              </span>
              <span class="guarded-caption">
                <span class="mini-led" id="type-led" aria-hidden="true"></span>
                <span id="type-guard-label">LIFT TO TYPE</span>
              </span>
            </button>
          </div>
        </div>

        <!-- Bay 04: Stop Kill Switch, UI SFX & Frosted WASM Core Bank -->
        <div class="bay bay-controls">
          <div class="bay-head">
            <span class="bay-idx">04</span>
            <span class="bay-name">CORE &amp; STOP</span>
          </div>

          <div class="actuator-row">
            <!-- Photorealistic CNC Recessed Concave Kill Switch (STOP) -->
            <div class="actuator-unit">
              <span class="unit-label">STOP</span>
              <button
                id="stop-btn"
                class="kill-btn"
                type="button"
                aria-label="Stop speech (Escape)"
                title="Stop speech (Esc)"
              >
                <span class="kill-halo" aria-hidden="true"></span>
                <img class="kill-img" src="${killStopUrl}" alt="" draggable="false" />
              </button>
              <span class="unit-sub">ESC</span>
            </div>

            <!-- Photorealistic Machined Steel Toggle (UI SFX ON/OFF) -->
            <div class="actuator-unit">
              <span class="unit-label">UI SFX</span>
              <button
                id="sfx-toggle"
                class="photo-toggle photo-toggle-sm is-on"
                type="button"
                role="switch"
                aria-checked="true"
                aria-label="Toggle tactile hardware sound effects"
                title="Toggle mechanical button and dial sounds"
              >
                <span class="toggle-side-lbl toggle-top">OFF</span>
                <span class="photo-toggle-stage">
                  <img class="toggle-img toggle-img-up" src="${toggleUpUrl}" alt="" draggable="false" />
                  <img class="toggle-img toggle-img-dn" src="${toggleDownUrl}" alt="" draggable="false" />
                </span>
                <span class="toggle-side-lbl toggle-bot">
                  <span class="mini-led mini-led-ok is-lit" id="sfx-led" aria-hidden="true"></span>
                  ON
                </span>
              </button>
            </div>
          </div>

          <div class="core-module">
            <div class="core-module-head">
              <span class="unit-label">WASM SILICON</span>
              <span class="core-module-hint" id="core-status-hint">SIMD</span>
            </div>
            <div
              id="backend-bank"
              class="core-bank"
              role="radiogroup"
              aria-label="WASM Engine Backend"
            >
              ${buildCoreButtonsHtml()}
            </div>
          </div>
        </div>

        <!-- Bay 05: Gunmetal Perforated Emitter Grille & CNC Level Micro-Knob -->
        <div class="bay bay-emitter">
          <div class="bay-head">
            <span class="bay-idx">05</span>
            <span class="bay-name">EMITTER</span>
          </div>

          <div class="speaker-grille" id="emitter-grille" aria-hidden="true">
            <div class="grille-chamber"></div>
            <div class="grille-grid">
              ${buildSpeakerHolesHtml()}
            </div>
          </div>

          <div class="gain-strip">
            <div class="gain-meta">
              <span class="unit-label">LEVEL</span>
              <span class="gain-val" id="gain-readout">100%</span>
            </div>
            <div
              id="gain-knob"
              class="mini-knob"
              tabindex="0"
              aria-label="Speech output level"
              title="Drag, scroll, or click to adjust speech volume"
            >
              <div class="mini-knob-shadow"></div>
              <div class="mini-knob-rotor" id="gain-knob-cap">
                <img class="mini-knob-img" src="${knobGunmetalUrl}" alt="" draggable="false" />
              </div>
              <div class="knob-fixed-sheen" aria-hidden="true"></div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <footer class="desk-foot">
      <a href="${APP_META.repoUrl}" target="_blank" rel="noreferrer">GitHub</a>
      <span>·</span>
      <span>${APP_META.license}</span>
      <span>·</span>
      <span>Weights from <a href="https://github.com/kantiai/kanti-tts" target="_blank" rel="noreferrer">Kanti AI</a> &amp; <a href="https://github.com/cmusphinx/cmudict" target="_blank" rel="noreferrer">CMUdict</a></span>
      <span>·</span>
      <span>Tactile SFX from <a href="https://buttons.joshwcomeau.com/" target="_blank" rel="noreferrer">Button Sounds</a> (MIT)</span>
    </footer>
  </div>
`;

const statusDot = document.querySelector<HTMLSpanElement>('#status-dot')!;
const statusBtn = document.querySelector<HTMLButtonElement>('#status-btn')!;
const oledModeChip = document.querySelector<HTMLSpanElement>('#oled-mode-chip')!;
const oledRateTag = document.querySelector<HTMLSpanElement>('#oled-rate-tag')!;
const coreBadge = document.querySelector<HTMLSpanElement>('#core-badge')!;
const coreStatusHint = document.querySelector<HTMLSpanElement>('#core-status-hint')!;
const spectrumCanvas = document.querySelector<HTMLCanvasElement>('#spectrum-canvas')!;
const emitterGrille = document.querySelector<HTMLDivElement>('#emitter-grille')!;

const passageTabs = document.querySelector<HTMLDivElement>('#passage-tabs')!;
const rateKnobEl = document.querySelector<HTMLDivElement>('#rate-knob')!;
const rateKnobCap = document.querySelector<HTMLDivElement>('#rate-knob-cap')!;
const rateReadout = document.querySelector<HTMLSpanElement>('#rate-readout')!;
const rateScale = document.querySelector<HTMLDivElement>('#rate-scale')!;

const modeToggle = document.querySelector<HTMLButtonElement>('#mode-toggle')!;
const typeLed = document.querySelector<HTMLSpanElement>('#type-led')!;
const typeGuardLabel = document.querySelector<HTMLSpanElement>('#type-guard-label')!;
const stopBtn = document.querySelector<HTMLButtonElement>('#stop-btn')!;
const sfxToggle = document.querySelector<HTMLButtonElement>('#sfx-toggle')!;
const sfxLed = document.querySelector<HTMLSpanElement>('#sfx-led')!;
const backendBank = document.querySelector<HTMLDivElement>('#backend-bank')!;

const gainKnobEl = document.querySelector<HTMLDivElement>('#gain-knob')!;
const gainKnobCap = document.querySelector<HTMLDivElement>('#gain-knob-cap')!;
const gainReadout = document.querySelector<HTMLSpanElement>('#gain-readout')!;

const displayStage = document.querySelector<HTMLElement>('#display-stage')!;
const passageTitle = document.querySelector<HTMLHeadingElement>('#passage-title')!;
const proseSlot = document.querySelector<HTMLDivElement>('#prose-slot')!;
const focusGhost = document.querySelector<HTMLDivElement>('#focus-ghost')!;
const focusPill = document.querySelector<HTMLDivElement>('#focus-pill')!;
const targetPill = document.querySelector<HTMLDivElement>('#target-pill')!;
const textWall = document.querySelector<HTMLDivElement>('#text-wall')!;
const textEditor = document.querySelector<HTMLTextAreaElement>('#text-editor')!;

const spectrum = new DotMatrixSpectrum(spectrumCanvas, meterBridge);
spectrum.start();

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

let lastUserScrollTime = 0;

displayStage.addEventListener(
  'wheel',
  () => {
    lastUserScrollTime = performance.now();
  },
  { passive: true },
);

/** Keep the currently spoken word inside the scrollable OLED viewport without overriding user wheel scroll. */
function ensureWordBoxVisible(box: WordBox, force = false): void {
  if (!force && performance.now() - lastUserScrollTime < 900) return;
  const stageRect = displayStage.getBoundingClientRect();
  const slotRect = proseSlot.getBoundingClientRect();
  const boxTopInStage = slotRect.top - stageRect.top + box.y;
  const boxBotInStage = boxTopInStage + box.h;
  const pad = 28;

  if (boxTopInStage < pad) {
    displayStage.scrollTo({
      top: Math.max(0, displayStage.scrollTop + boxTopInStage - pad),
      behavior: 'smooth',
    });
  } else if (boxBotInStage > stageRect.height - pad) {
    displayStage.scrollTo({
      top: displayStage.scrollTop + (boxBotInStage - (stageRect.height - pad)),
      behavior: 'smooth',
    });
  }
}

/** Keep the live typing caret visible inside `.display-stage` as new lines grow downward. */
function ensureTypingCaretVisible(): void {
  if (!isTypingMode) return;
  const val = textEditor.value;
  const caret = textEditor.selectionStart ?? val.length;
  const linesBefore = val.slice(0, caret).split('\n').length - 1;
  const totalLines = Math.max(1, val.split('\n').length);
  const style = getComputedStyle(textEditor);
  const lineH = parseFloat(style.lineHeight) || 29;
  const slotOffsetTop = proseSlot.offsetTop;

  // Estimate caret vertical position cleanly inside `.display-stage`
  const caretY =
    caret >= val.length - 1
      ? slotOffsetTop + proseSlot.offsetHeight - lineH * 0.4
      : slotOffsetTop + Math.min(totalLines - 1, linesBefore) * lineH + lineH * 0.5;

  const viewTop = displayStage.scrollTop;
  const viewH = displayStage.clientHeight;
  const margin = 36;
  if (caretY < viewTop + margin) {
    displayStage.scrollTop = Math.max(0, caretY - margin);
  } else if (caretY > viewTop + viewH - margin) {
    displayStage.scrollTop = caretY - (viewH - margin);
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
    ensureWordBoxVisible(box);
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
  ensureWordBoxVisible(box);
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

// ---- OLED Status & Hardware LED Sync ----

function formatLatency(ms: number): string {
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`;
}

function idleStatusText(): string {
  if (!synth) return 'BOOTING CORE…';
  if (isTypingMode) {
    return lastLiveLatencyMs !== null
      ? `${baseRate.toFixed(2)}× · ${formatLatency(lastLiveLatencyMs)}`
      : 'TYPE + SPACE';
  }
  if (!scrubArmed) {
    return isCoarsePointer ? 'TAP ANY WORD' : 'CLICK ANY WORD';
  }
  return lastLiveLatencyMs !== null
    ? `${baseRate.toFixed(2)}× · ${formatLatency(lastLiveLatencyMs)}`
    : `${baseRate.toFixed(2)}×`;
}

function updateStatusIdle(): void {
  statusDot.classList.remove('speaking', 'warping');
  stopBtn.classList.remove('is-live');
  emitterGrille.classList.remove('is-emitting');
  if (synth) statusDot.classList.add('ready');
  statusBtn.classList.toggle('needs-start', !scrubArmed && !isTypingMode);
  statusBtn.classList.remove('live-rate', 'synth-pulse');
  statusBtn.textContent = idleStatusText();
}

function applyVisualState(state: ScrubberVisualState): void {
  const isWarp = state.playing && state.mode === 'warping';
  const isElastic = state.playing && state.mode === 'catching-up';

  statusDot.classList.remove('ready', 'speaking', 'warping');
  stopBtn.classList.toggle('is-live', state.playing);
  emitterGrille.classList.toggle('is-emitting', state.playing);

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

// ---- Stop / Disarm ----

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

function rebuildWordSpans(
  nextDoc: SegmentedDocument,
  rawText: string,
  preserveActiveInk = false,
): void {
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
  displayStage.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });

  const nextDoc = scrubber ? scrubber.setDocument(text) : segmentDocument(text, 'en');
  rebuildWordSpans(nextDoc, text, false);
  updateStatusIdle();
  requestAnimationFrame(measureWordBoxes);
}

const LIVE_TYPE_MIN_HEIGHT = 240;

function syncEditorHeight(): void {
  const prevScroll = displayStage.scrollTop;
  textEditor.style.height = 'auto';
  const availH = Math.max(LIVE_TYPE_MIN_HEIGHT, displayStage.clientHeight - 88);
  const wallHeight = textWall.getBoundingClientRect().height;
  textEditor.style.height = `${Math.max(availH, wallHeight, textEditor.scrollHeight)}px`;
  displayStage.scrollTop = prevScroll;
}

function syncModeSwitchUI(typing: boolean): void {
  modeToggle.classList.toggle('is-on', typing);
  modeToggle.setAttribute('aria-checked', typing ? 'true' : 'false');
  typeLed.classList.toggle('is-lit', typing);
  typeGuardLabel.textContent = typing ? 'ARMED · LIVE' : 'LIFT TO TYPE';
  oledModeChip.textContent = typing ? 'LIVE TYPE' : 'SCRUB';
  oledModeChip.classList.toggle('is-type', typing);
}

function enterTypeMode(playSwitchSound = true): void {
  if (isTypingMode) return;
  if (playSwitchSound) haptics.playGuardedToggle(true);
  void ensureAudioUnlocked();
  scrubber?.stop();
  scrubArmed = false;
  lastLiveLatencyMs = null;
  hideFocusPill();
  hideTargetPill();
  lastScrubbedWord = -1;
  displayStage.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });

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
  syncModeSwitchUI(true);
  proseSlot.classList.add('typing-mode');
  textEditor.value = initialText;
  textEditor.classList.remove('hidden');

  const nextDoc = liveTyper
    ? liveTyper.start(initialText)
    : segmentLiveTypeDocument(initialText, 'en');
  rebuildWordSpans(nextDoc, initialText, false);
  measureWordBoxes();
  syncEditorHeight();
  updateStatusIdle();

  textEditor.focus({ preventScroll: true });
  const end = textEditor.value.length;
  textEditor.setSelectionRange(end, end);
  ensureTypingCaretVisible();
}

function exitTypeMode(playSwitchSound = true, restorePassage = true): void {
  if (!isTypingMode) return;
  if (playSwitchSound) haptics.playGuardedToggle(false);
  isTypingMode = false;
  syncModeSwitchUI(false);
  liveTyper?.deactivate();
  proseSlot.classList.remove('typing-mode');

  const typed = textEditor.value.trim();
  textEditor.classList.add('hidden');
  textEditor.style.height = '';

  if (!restorePassage) return;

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
  haptics.unlockSync();
  if (audioUnlocked) return true;
  try {
    await player.unlock();
    player.setVolume(gainStep / (GAIN_STEPS - 1));
    audioUnlocked = true;
    scrubber?.syncPlayer();
    return true;
  } catch {
    return false;
  }
}

async function armAndStartAt(wordIndex: number, immediate: boolean): Promise<void> {
  const wasArmed = scrubArmed;
  const ok = await ensureAudioUnlocked();
  if (!ok || !scrubber || wordIndex < 0) return;
  if (!wasArmed) haptics.playLatch(true);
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
    liveTyper = new LiveTypeSpeaker(synth, meterBridge, {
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
  scrubber = new SpeechScrubber(synth, meterBridge, {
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

function updateCoreBankUI(selected: BackendKind): void {
  const meta = CORE_OPTIONS.find((c) => c.id === selected) ?? CORE_OPTIONS[0];
  coreBadge.textContent = meta.badge;
  const buttons = backendBank.querySelectorAll<HTMLButtonElement>('.core-key');
  buttons.forEach((btn) => {
    const active = btn.dataset.backend === selected;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  });
}

async function initEngine(backend: BackendKind): Promise<void> {
  currentBackend = backend;
  updateCoreBankUI(backend);
  scrubArmed = false;
  statusBtn.textContent = 'BOOTING CORE…';
  coreStatusHint.textContent = 'LOADING';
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
    coreStatusHint.textContent = caps.relaxedSimd ? 'RELAXED' : 'SIMD128';
    attachScrubber();
    updateStatusIdle();
  } catch {
    try {
      synth = await SpeechEngine.create({ backend, wasmBaseUrl });
      coreStatusHint.textContent = caps.relaxedSimd ? 'RELAXED' : 'SIMD128';
      attachScrubber();
      updateStatusIdle();
    } catch (fatal) {
      coreStatusHint.textContent = 'FAULT';
      statusBtn.textContent = `ERR: ${fatal instanceof Error ? fatal.message : String(fatal)}`;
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

// ---- Hardware Control Deck Bindings ----

statusBtn.addEventListener('click', () => {
  if (isTypingMode) {
    textEditor.focus();
    return;
  }
  if (!scrubArmed && doc.words.length > 0) {
    void armAndStartAt(0, true);
  }
});

// 1. Photorealistic Diamond-Knurled Pink Rate Dial
const rateStopEls = Array.from(rateScale.querySelectorAll<HTMLButtonElement>('.dial-stop'));
const ratePipEls = Array.from(rateScale.querySelectorAll<HTMLSpanElement>('.dial-pip'));

function applySpeedIndex(idx: number): void {
  speedIdx = idx;
  baseRate = SPEED_PRESETS[speedIdx];
  const label = `${baseRate}×`;
  rateReadout.textContent = label;
  oledRateTag.textContent = label;
  ratePipEls.forEach((pip, i) => {
    pip.classList.toggle('is-active', i === speedIdx);
    pip.classList.toggle('is-passed', i <= speedIdx);
  });
  scrubber?.setBaseRate(baseRate);
  liveTyper?.setBaseRate(baseRate);
  updateStatusIdle();
}

const rateDial = new RotaryDialController({
  element: rateKnobEl,
  capElement: rateKnobCap,
  tickElements: rateStopEls,
  stepCount: SPEED_PRESETS.length,
  initialIndex: speedIdx,
  minDeg: -135,
  maxDeg: 135,
  minDragRadiusPx: 8,
  tapStepsForward: true,
  haptics,
  soundKind: 'knob',
  formatValue: (i) => `${SPEED_PRESETS[i]}x speed`,
  onChange: applySpeedIndex,
});

rateStopEls.forEach((stopEl) => {
  stopEl.addEventListener('click', () => {
    const idx = Number(stopEl.dataset.speedIdx);
    if (!Number.isNaN(idx)) rateDial.setIndex(idx);
  });
});

// 2. Photorealistic Gunmetal Level Micro-Knob (circular polar drag + scroll wheel)
function applyGainStep(step: number): void {
  gainStep = step;
  const pct = Math.round((step / (GAIN_STEPS - 1)) * 100);
  gainReadout.textContent = pct === 0 ? 'MUTE' : `${pct}%`;
  player.setVolume(step / (GAIN_STEPS - 1));
}

new RotaryDialController({
  element: gainKnobEl,
  capElement: gainKnobCap,
  stepCount: GAIN_STEPS,
  initialIndex: gainStep,
  minDeg: -135,
  maxDeg: 135,
  minDragRadiusPx: 6,
  tapStepsForward: false,
  haptics,
  soundKind: 'gain',
  formatValue: (i) => `${Math.round((i / (GAIN_STEPS - 1)) * 100)}% output level`,
  onChange: applyGainStep,
});

// 3. Machined Metal Bat-Handle Mode Toggle (SCRUB <-> TYPE)
modeToggle.addEventListener('click', () => {
  if (isTypingMode) exitTypeMode(true);
  else enterTypeMode(true);
});

// 4. Recessed Concave Kill-Switch (STOP)
haptics.bindPushButton(stopBtn, 'stop');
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

// 5. Machined Steel UI SFX Toggle
sfxToggle.addEventListener('click', () => {
  const next = !haptics.isEnabled;
  haptics.setEnabled(next, true);
  sfxToggle.classList.toggle('is-on', next);
  sfxToggle.setAttribute('aria-checked', next ? 'true' : 'false');
  sfxLed.classList.toggle('is-lit', next);
});

// 6. Recessed 5-Position Gunmetal WASM Core Selector
backendBank.querySelectorAll<HTMLButtonElement>('.core-key').forEach((btn) => {
  haptics.bindPushButton(btn, 'core');
  btn.addEventListener('click', () => {
    const next = btn.dataset.backend as BackendKind | undefined;
    if (next && next !== currentBackend) {
      void initEngine(next);
    }
  });
});

// 7. Live Type-to-Speak Editor Input & Subtle Mechanical Keystrokes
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
  ensureTypingCaretVisible();
});

textEditor.addEventListener('pointerdown', () => {
  if (isTypingMode) liveTyper?.notifyCursorMoved();
});

textEditor.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    e.preventDefault();
    exitTypeMode(true);
  } else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    exitTypeMode(true);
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
    } else if (!e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey) {
      if (e.key === ' ' || e.key === 'Enter') {
        haptics.playKeystroke(true);
      } else if (e.key.length === 1 || e.key === 'Backspace') {
        haptics.playKeystroke(false);
      }
    }
    void ensureAudioUnlocked();
  }
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !isTypingMode) {
    haptics.playLatch(false);
    stopAndDisarm();
  }
});

// 8. Heavy Gunmetal Sculpted Mechanical Passage Bank Keys
const PASSAGE_SHORT = PASSAGES.map((p) => p.label.split(' ')[0].toUpperCase());

function updatePassageTabState(): void {
  const buttons = passageTabs.querySelectorAll<HTMLButtonElement>('.mech-key');
  buttons.forEach((b, idx) => {
    const active = idx === activePassageIdx;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-selected', active ? 'true' : 'false');
  });
}

PASSAGES.forEach((passage, idx) => {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.role = 'tab';
  btn.className = idx === 0 ? 'mech-key is-active' : 'mech-key';
  btn.setAttribute('aria-selected', idx === 0 ? 'true' : 'false');
  btn.innerHTML = `
    <img class="keycap-bg" src="${keycapGunmetalUrl}" alt="" draggable="false" />
    <span class="mech-key-content">
      <span class="key-led" aria-hidden="true"></span>
      <span class="key-code">0${idx + 1}</span>
      <span class="key-name">${PASSAGE_SHORT[idx] ?? passage.label}</span>
    </span>
  `;
  haptics.bindPushButton(btn, 'passage');
  btn.addEventListener('click', () => {
    if (isTypingMode) {
      exitTypeMode(false, false);
    }
    activePassageIdx = idx;
    lastPresetPassageIdx = idx;
    updatePassageTabState();
    renderTextWall(passage.title, passage.body);
  });
  passageTabs.appendChild(btn);
});

if (typeof ResizeObserver === 'function') {
  const ro = new ResizeObserver(() => {
    measureWordBoxes();
    if (isTypingMode) syncEditorHeight();
    spectrum.resize();
  });
  ro.observe(proseSlot);
  ro.observe(displayStage);
  ro.observe(spectrumCanvas);
}
if (typeof document !== 'undefined' && document.fonts?.ready) {
  void document.fonts.ready.then(() => measureWordBoxes());
}

// Expose read-only diagnostics hook for automated audio/UI verification
(window as unknown as Record<string, unknown>).__warpHaptics = haptics;

// ---- Boot ----
renderTextWall(PASSAGES[0].title, PASSAGES[0].body);
void initEngine('auto');
