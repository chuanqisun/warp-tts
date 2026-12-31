// SPDX-License-Identifier: Apache-2.0
// Interactive Tactile Hardware Console Demo (Vintage Beige & Etched Gunmetal Editions)
// Built cleanly on warp-tts's decoupled subpath modules (`engine`, `player`, `worker`).

import "./style.css";
import { SpeechEngine, detectCapabilities, type BackendKind, type SpeechSynthesizer } from "warp-tts/engine";
import { AudioPlayer } from "warp-tts/player";
import { WorkerClient } from "warp-tts/worker";

import beigeSurfaceUrl from "./assets/hw/beige-surface.webp";
import gunmetalSurfaceUrl from "./assets/hw/gunmetal-surface.webp";
import keycapBeigeUrl from "./assets/hw/keycap-beige.webp";
import keycapGunmetalUrl from "./assets/hw/keycap-gunmetal.webp";
import killStopUrl from "./assets/hw/kill-stop.webp";
import killStopDownUrl from "./assets/hw/kill-stop-down.webp";
import knobGunmetalUrl from "./assets/hw/knob-gunmetal.webp";
import knobPinkBezelUrl from "./assets/hw/knob-pink-bezel.webp";
import knobPinkRotorUrl from "./assets/hw/knob-pink-rotor.webp";
import rockerMidUrl from "./assets/hw/rocker-mid.webp";
import rockerOffUrl from "./assets/hw/rocker-off.webp";
import rockerOnUrl from "./assets/hw/rocker-on.webp";
import toggleDownUrl from "./assets/hw/toggle-down.webp";
import toggleUpUrl from "./assets/hw/toggle-up.webp";
import torxScrewUrl from "./assets/hw/torx-screw.webp";

import { RotaryDialController, detentIndexToAngle } from "./controls.ts";
import { TactileAudio } from "./haptics.ts";
import { LiveTypeSpeaker } from "./live-typer.ts";
import { APP_META } from "./meta.ts";
import { FocusOverlay } from "./overlay.ts";
import { PASSAGES } from "./passages.ts";
import { segmentLiveTypeDocument } from "./punctuation.ts";
import { SpeechScrubber, type ScrubberVisualState } from "./scrubber.ts";
import { segmentDocument, type SegmentedDocument } from "./segmenter.ts";
import { VintageLcdMeter, VintageTelemetryLcd } from "./spectrum.ts";

type ChassisFinish = "beige" | "gunmetal";

const SPEED_PRESETS = [0.5, 0.75, 1, 1.5, 2, 4] as const;
const GAIN_STEPS = 11;
const FINISH_STORAGE_KEY = "warp-chassis-finish";

const CORE_OPTIONS: ReadonlyArray<{ id: BackendKind; short: string; title: string }> = [
  { id: "auto", short: "AUTO", title: "Automatic fastest WebAssembly backend" },
  { id: "wat-relaxed", short: "WAT·R", title: "Hand-written WAT Relaxed SIMD" },
  { id: "wat-simd128", short: "WAT·S", title: "Hand-written WAT Standard SIMD128" },
  { id: "c-relaxed", short: "C23·R", title: "Modern C23 Relaxed SIMD" },
  { id: "c-simd128", short: "C23·S", title: "Modern C23 Standard SIMD128" },
];

const GITHUB_ICON_SVG = `<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>`;

function resolveInitialFinish(): ChassisFinish {
  const param = new URLSearchParams(window.location.search).get("finish");
  if (param === "gunmetal" || param === "beige") return param;
  try {
    const saved = window.localStorage.getItem(FINISH_STORAGE_KEY);
    if (saved === "gunmetal" || saved === "beige") return saved;
  } catch {
    // Ignore restricted storage
  }
  return "beige";
}

const caps = detectCapabilities();
const isCoarsePointer = typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches;

const baseHref = import.meta.env.BASE_URL;
const wasmBaseUrl = new URL(`${baseHref}wasm/`, window.location.href).href;
const soundsBaseUrl = new URL(`${baseHref}sounds/btn/`, window.location.href).href;
const haptics = new TactileAudio(soundsBaseUrl);

let currentFinish: ChassisFinish = resolveInitialFinish();
let synth: SpeechSynthesizer | null = null;
let scrubber: SpeechScrubber | null = null;
let liveTyper: LiveTypeSpeaker | null = null;
let currentBackend: BackendKind = "auto";
let speedIdx = 3; // 1.5x default
let baseRate: number = SPEED_PRESETS[speedIdx];
let gainStep = GAIN_STEPS - 1; // 100% default
let audioUnlocked = false;
let meterAttached = false;
let scrubArmed = false;
let isTypingMode = false;

let activePassageIdx = 0;
let lastPresetPassageIdx = 0;
let activeText = PASSAGES[0].body;
let doc: SegmentedDocument = segmentDocument(activeText, "en");
let hoveredWord = -1;
let lastScrubbedWord = -1;
let lastTouchEndTime = 0;
let lastSeenSynthSeq = 0;
let lastLiveLatencyMs: number | null = null;
let liveDisplayRate: number = SPEED_PRESETS[speedIdx];
let liveSpeaking = false;
let liveWarping = false;
let synthPulseActive = false;
let synthPulseTimer: ReturnType<typeof setTimeout> | null = null;

const player = new AudioPlayer({
  onStateChange: ({ playing }) => {
    if (!playing) {
      liveSpeaking = false;
      liveWarping = false;
      liveDisplayRate = baseRate;
      statusDot.classList.remove("speaking", "warping");
      if (synth) statusDot.classList.add("ready");
      renderTelemetryLcd();
    }
  },
});

document.title = APP_META.title.toLowerCase();

function buildRadialTicksHtml(): string {
  return SPEED_PRESETS.map((rate, i) => {
    const angle = detentIndexToAngle(i, SPEED_PRESETS.length, -135, 135);
    const rad = ((angle - 90) * Math.PI) / 180;
    const tx = 50 + Math.cos(rad) * 47.0;
    const ty = 50 + Math.sin(rad) * 45.8;
    const px = 50 + Math.cos(rad) * 33.2;
    const py = 50 + Math.sin(rad) * 34.4;
    const activeCls = i === speedIdx ? " is-active" : "";
    return `
      <span class="dial-pip${activeCls}" data-pip="${i}" style="left:${px.toFixed(2)}%;top:${py.toFixed(2)}%"></span>
      <button type="button" class="dial-stop${activeCls}" data-speed-idx="${i}" style="left:${tx.toFixed(2)}%;top:${ty.toFixed(2)}%" aria-label="Set speed to ${rate}x">${rate}×</button>
    `;
  }).join("");
}

function buildGainTicksHtml(): string {
  const dots = Array.from({ length: GAIN_STEPS }, (_, i) => {
    const angle = detentIndexToAngle(i, GAIN_STEPS, -135, 135);
    const rad = ((angle - 90) * Math.PI) / 180;
    const cx = (38 + Math.cos(rad) * 32.5).toFixed(2);
    const cy = (38 + Math.sin(rad) * 32.5).toFixed(2);
    const hiCy = (38 + Math.sin(rad) * 32.5 + 0.65).toFixed(2);
    const activeCls = i === gainStep ? " is-active" : "";
    return `
      <g class="mini-pip-node${activeCls}" data-gain-pip="${i}">
        <circle class="mini-pip-hi" cx="${cx}" cy="${hiCy}" r="1.75" />
        <circle class="mini-pip-well" cx="${cx}" cy="${cy}" r="1.75" />
        <circle class="mini-pip-glow" cx="${cx}" cy="${cy}" r="5.6" fill="url(#gain-led-glow)" />
        <circle class="mini-pip-led" cx="${cx}" cy="${cy}" r="2.2" />
        <circle class="mini-pip-spec" cx="${cx}" cy="${(Number(cy) - 0.55).toFixed(2)}" r="0.65" />
      </g>
    `;
  }).join("");
  return `
    <svg class="mini-dial-svg" viewBox="0 0 76 76" aria-hidden="true">
      <defs>
        <radialGradient id="gain-led-glow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#ff2e93" stop-opacity="0.72" />
          <stop offset="60%" stop-color="#ff2e93" stop-opacity="0.22" />
          <stop offset="100%" stop-color="#ff2e93" stop-opacity="0" />
        </radialGradient>
      </defs>
      ${dots}
    </svg>
  `;
}

function buildSpeakerGrilleSvg(): string {
  const cols = 15;
  const rows = 5;
  const pitch = 8;
  const start = 13;
  const r = 1.8;
  const holes: string[] = [];
  for (let row = 0; row < rows; row++) {
    const cy = start + row * pitch;
    const hiCy = (cy + 0.65).toFixed(2);
    for (let col = 0; col < cols; col++) {
      const cx = start + col * pitch;
      holes.push(
        `<circle class="grille-hole-hi" cx="${cx}" cy="${hiCy}" r="${r}" />` +
          `<circle class="grille-hole-well" cx="${cx}" cy="${cy}" r="${r}" />` +
          `<circle cx="${cx}" cy="${cy}" r="${r}" fill="url(#grille-bore-depth)" />`,
      );
    }
  }
  return `
    <svg class="grille-svg" width="138" height="58" viewBox="0 0 138 58" shape-rendering="geometricPrecision" aria-hidden="true">
      <defs>
        <linearGradient id="grille-bore-depth" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#000000" stop-opacity="0.72" />
          <stop offset="48%" stop-color="#000000" stop-opacity="0.18" />
          <stop offset="100%" stop-color="#000000" stop-opacity="0" />
        </linearGradient>
      </defs>
      ${holes.join("")}
    </svg>
  `;
}

function buildCoreButtonsHtml(): string {
  return CORE_OPTIONS.map(
    (opt, idx) => `
      <button type="button" class="core-key${idx === 0 ? " is-active" : ""}" role="radio" aria-checked="${idx === 0}" data-backend="${opt.id}" title="${opt.title}">
        <span class="core-key-content">
          <span class="core-key-label">${opt.short}</span>
          <span class="core-key-led" aria-hidden="true"></span>
        </span>
      </button>
    `,
  ).join("");
}

const screwHtml = (pos: string) => `<span class="screw-slot ${pos}" aria-hidden="true"><img src="${torxScrewUrl}" alt="" draggable="false" /></span>`;

/**
 * Hardware-fabricated version of the 3-ring Doppler emblem matching the chassis material:
 * - `beige`: stamped/recessed satin charcoal grooves with lower rim catchlight + domed enamel jewel core.
 * - `metal`: precision brushed-titanium raised/inlaid rings with deep cast shadow + domed enamel jewel core.
 */
function buildHardwareEmblemSvg(variant: "beige" | "metal"): string {
  const p = `warp-emb-${variant}`;
  const isBeige = variant === "beige";
  const rings = `
    <circle cx="64" cy="64" r="54" />
    <circle cx="72.5" cy="64" r="37.5" />
    <circle cx="79.5" cy="64" r="22.5" />
  `;

  if (isBeige) {
    return `
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">
        <defs>
          <linearGradient id="${p}-ink" x1="20%" y1="0%" x2="80%" y2="100%">
            <stop offset="0%" stop-color="#14120e" />
            <stop offset="55%" stop-color="#28251f" />
            <stop offset="100%" stop-color="#3a362d" />
          </linearGradient>
          <radialGradient id="${p}-jewel" cx="35%" cy="28%" r="70%">
            <stop offset="0%" stop-color="#ffb8dc" />
            <stop offset="32%" stop-color="#ff2e93" />
            <stop offset="82%" stop-color="#b80d60" />
            <stop offset="100%" stop-color="#6e0537" />
          </radialGradient>
        </defs>
        <!-- Recessed lower catchlight lip (top-down studio light on ABS plastic) -->
        <g transform="translate(0, 4.2)" stroke="rgba(255, 253, 246, 0.9)" stroke-width="5.8">${rings}</g>
        <!-- Subtle upper cavity wall shadow -->
        <g transform="translate(0, -2.4)" stroke="rgba(22, 18, 12, 0.34)" stroke-width="5.8">${rings}</g>
        <!-- Deep stamped satin charcoal groove fill -->
        <g stroke="url(#${p}-ink)" stroke-width="5.6" stroke-opacity="0.92">${rings}</g>
        <!-- Countersunk enamel jewel pocket -->
        <circle cx="84.5" cy="67.5" r="10.8" fill="rgba(255, 253, 246, 0.85)" />
        <circle cx="84.5" cy="62.4" r="10.8" fill="rgba(24, 20, 14, 0.48)" />
        <!-- Domed glossy hot-pink enamel jewel inlay -->
        <circle cx="84.5" cy="64" r="9.4" fill="url(#${p}-jewel)" />
        <circle cx="84.5" cy="64" r="9.4" stroke="rgba(20, 14, 12, 0.35)" stroke-width="1.2" />
        <ellipse cx="81.6" cy="60.4" rx="2.7" ry="1.8" transform="rotate(-28 81.6 60.4)" fill="rgba(255, 255, 255, 0.78)" />
      </svg>
    `;
  }

  return `
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">
      <defs>
        <linearGradient id="${p}-metal" x1="15%" y1="0%" x2="85%" y2="100%">
          <stop offset="0%" stop-color="#ffffff" />
          <stop offset="38%" stop-color="#dde2ec" />
          <stop offset="72%" stop-color="#b4bccb" />
          <stop offset="100%" stop-color="#d5dce8" />
        </linearGradient>
        <radialGradient id="${p}-jewel" cx="35%" cy="28%" r="70%">
          <stop offset="0%" stop-color="#ffc2e1" />
          <stop offset="32%" stop-color="#ff2e93" />
          <stop offset="80%" stop-color="#b00c5b" />
          <stop offset="100%" stop-color="#5c032d" />
        </radialGradient>
      </defs>
      <!-- Deep cast shadow under machined metal inlay on textured gunmetal -->
      <g transform="translate(0, 5.2)" stroke="rgba(0, 0, 0, 0.94)" stroke-width="6.4">${rings}</g>
      <!-- Upper dark milled seating edge -->
      <g transform="translate(0, -2.4)" stroke="rgba(0, 0, 0, 0.62)" stroke-width="5.6">${rings}</g>
      <!-- Brushed titanium-silver machined Doppler rings -->
      <g stroke="url(#${p}-metal)" stroke-width="5.6">${rings}</g>
      <!-- Crisp upper specular bevel hairline -->
      <g transform="translate(0, -1.1)" stroke="rgba(255, 255, 255, 0.42)" stroke-width="1.6">${rings}</g>
      <!-- Countersunk dark bezel pocket for core jewel -->
      <circle cx="84.5" cy="67.8" r="11.2" fill="rgba(255, 255, 255, 0.14)" />
      <circle cx="84.5" cy="64" r="11.2" fill="rgba(0, 0, 0, 0.82)" />
      <!-- Domed glossy hot-pink ruby enamel jewel inlay -->
      <circle cx="84.5" cy="64" r="9.4" fill="url(#${p}-jewel)" />
      <circle cx="84.5" cy="64" r="9.4" stroke="rgba(0, 0, 0, 0.45)" stroke-width="1.2" />
      <ellipse cx="81.6" cy="60.4" rx="2.7" ry="1.8" transform="rotate(-28 81.6 60.4)" fill="rgba(255, 255, 255, 0.82)" />
    </svg>
  `;
}

document.querySelector<HTMLDivElement>("#app")!.innerHTML = `
  <div class="desk">
    <section
      id="chassis"
      class="chassis"
      data-finish="${currentFinish}"
      style="--tex-beige:url('${beigeSurfaceUrl}');--tex-gunmetal:url('${gunmetalSurfaceUrl}');--keycap-beige:url('${keycapBeigeUrl}');--keycap-gunmetal:url('${keycapGunmetalUrl}');"
      aria-label="${APP_META.title} tactile neural speech synthesizer"
    >
      ${screwHtml("screw-tl")}${screwHtml("screw-tr")}${screwHtml("screw-bl")}${screwHtml("screw-br")}

      <header class="faceplate-head">
        <div class="brand-lockup">
          <span class="brand-mark brand-mark-dark" aria-hidden="true">${buildHardwareEmblemSvg("metal")}</span>
          <span class="brand-mark brand-mark-light" aria-hidden="true">${buildHardwareEmblemSvg("beige")}</span>
          <span class="brand-wordmark">${APP_META.title}</span>
          <span class="brand-rule" aria-hidden="true"></span>
          <span class="brand-model">Speech Engine 01</span>
        </div>
        <div class="faceplate-actions">
          <div class="finish-switch" role="group" aria-label="Chassis finish">
            <button type="button" class="finish-btn" data-finish-opt="beige" aria-pressed="${currentFinish === "beige"}" title="Vintage Computer Beige finish">
              <span class="finish-swatch swatch-beige" aria-hidden="true"></span><span>BEIGE</span>
            </button>
            <button type="button" class="finish-btn" data-finish-opt="gunmetal" aria-pressed="${currentFinish === "gunmetal"}" title="Heavy Gunmetal finish">
              <span class="finish-swatch swatch-gunmetal" aria-hidden="true"></span><span>METAL</span>
            </button>
          </div>
          <a id="github-btn" class="github-btn" href="${APP_META.repoUrl}" target="_blank" rel="noreferrer" aria-label="Open GitHub repository">
            ${GITHUB_ICON_SVG}<span>GitHub</span>
          </a>
        </div>
      </header>

      <div class="display-bezel">
        <div class="display-screen">
          <div class="oled-bar">
            <div class="oled-left">
              <span class="led-jewel" id="status-dot" aria-hidden="true"></span>
              <button id="status-btn" class="lcd-btn" type="button" aria-label="Telemetry display and audio start">
                <span class="lcd-bezel lcd-bezel-telemetry">
                  <canvas id="telemetry-canvas" class="lcd-canvas"></canvas>
                </span>
              </button>
            </div>
            <div class="oled-right">
              <div class="lcd-bezel" aria-hidden="true"><canvas id="spectrum-canvas" class="lcd-canvas"></canvas></div>
            </div>
          </div>

          <div class="crt-viewport">
            <main class="display-stage" id="display-stage">
              <h1 class="title" id="passage-title"></h1>
              <div class="prose-slot" id="prose-slot">
                <div class="focus-layer" aria-hidden="true">
                  <div class="focus-ghost" id="focus-ghost"></div>
                  <div class="focus-pill" id="focus-pill"></div>
                  <div class="target-pill" id="target-pill"></div>
                </div>
                <div class="prose" id="text-wall" aria-label="Interactive speech text"></div>
                <textarea class="prose editor hidden" id="text-editor" spellcheck="false" placeholder="Start typing. Words and punctuation speak live as you go." aria-label="Manual entry"></textarea>
              </div>
            </main>
          </div>
        </div>
      </div>

      <div class="deck" role="region" aria-label="Hardware controls">
        <div class="bay bay-passages">
          <div class="bay-head"><span class="bay-name">PASSAGE</span></div>
          <div class="key-well" id="passage-tabs" role="tablist" aria-label="Demo passages"></div>
        </div>

        <div class="bay bay-rate">
          <div class="bay-head"><span class="bay-name">SPEED</span></div>
          <div class="dial-stage">
            <div class="dial-scale" id="rate-scale">${buildRadialTicksHtml()}</div>
            <div id="rate-knob" class="rotary-knob" tabindex="0" aria-label="Reading speed dial" title="Drag in a circle, scroll, or click to adjust speed">
              <div class="knob-shadow"></div>
              <img class="knob-bezel-img" src="${knobPinkBezelUrl}" alt="" draggable="false" />
              <div class="knob-rotor" id="rate-knob-cap"><img class="knob-rotor-img" src="${knobPinkRotorUrl}" alt="" draggable="false" /></div>
              <div class="knob-fixed-sheen" aria-hidden="true"></div>
            </div>
          </div>
        </div>

        <div class="bay bay-type">
          <div class="bay-head"><span class="bay-name">MANUAL ENTRY</span></div>
          <div class="rocker-bay">
            <button id="mode-toggle" class="rocker-switch" type="button" role="switch" aria-checked="false" aria-label="Toggle manual entry mode" title="Flip rocker switch for Manual Entry mode">
              <span class="rocker-stage">
                <img class="rocker-img rocker-img-off" src="${rockerOffUrl}" alt="" draggable="false" />
                <img class="rocker-img rocker-img-mid" src="${rockerMidUrl}" alt="" draggable="false" />
                <img class="rocker-img rocker-img-on" src="${rockerOnUrl}" alt="" draggable="false" />
              </span>
            </button>
          </div>
        </div>

        <div class="bay bay-controls">
          <div class="bay-head"><span class="bay-name">CONTROL</span></div>
          <div class="actuator-row">
            <div class="actuator-unit">
              <span class="unit-label">STOP</span>
              <button id="stop-btn" class="kill-btn" type="button" aria-label="Stop speech (Escape)" title="Stop speech (Esc)">
                <span class="kill-halo" aria-hidden="true"></span>
                <img class="kill-img kill-img-up" src="${killStopUrl}" alt="" draggable="false" />
                <img class="kill-img kill-img-dn" src="${killStopDownUrl}" alt="" draggable="false" />
              </button>
            </div>
            <div class="actuator-unit">
              <span class="unit-label">SFX</span>
              <button id="sfx-toggle" class="photo-toggle photo-toggle-sm is-on" type="button" role="switch" aria-checked="true" aria-label="Toggle mechanical UI sound effects" title="Toggle mechanical button and dial sounds">
                <span class="toggle-side-lbl toggle-top">OFF</span>
                <span class="photo-toggle-stage">
                  <img class="toggle-img toggle-img-up" src="${toggleUpUrl}" alt="" draggable="false" />
                  <img class="toggle-img toggle-img-dn" src="${toggleDownUrl}" alt="" draggable="false" />
                </span>
                <span class="toggle-side-lbl toggle-bot"><span class="mini-led mini-led-ok is-lit" id="sfx-led" aria-hidden="true"></span>ON</span>
              </button>
            </div>
          </div>
          <div class="core-module">
            <div class="core-module-head"><span class="unit-label">CORE</span></div>
            <div id="backend-bank" class="core-bank" role="radiogroup" aria-label="WASM Engine Backend">${buildCoreButtonsHtml()}</div>
          </div>
        </div>

        <div class="bay bay-emitter">
          <div class="bay-head"><span class="bay-name">OUTPUT</span></div>
          <div class="speaker-grille" aria-hidden="true">${buildSpeakerGrilleSvg()}</div>
          <div class="gain-strip">
            <span class="unit-label">LEVEL</span>
            <div class="mini-dial-stage" id="gain-scale">
              ${buildGainTicksHtml()}
              <div id="gain-knob" class="mini-knob" tabindex="0" aria-label="Speech output level" title="Drag in a circle or scroll to adjust speech volume">
                <div class="mini-knob-shadow"></div>
                <div class="mini-knob-rotor" id="gain-knob-cap"><img class="mini-knob-img" src="${knobGunmetalUrl}" alt="" draggable="false" /></div>
                <div class="knob-fixed-sheen" aria-hidden="true"></div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <footer class="desk-foot">
      <span>${APP_META.license}</span><span>·</span>
      <span>Weights from <a href="https://github.com/kantiai/kanti-tts" target="_blank" rel="noreferrer">Kanti AI</a> &amp; <a href="https://github.com/cmusphinx/cmudict" target="_blank" rel="noreferrer">CMUdict</a></span><span>·</span>
      <span>SFX from <a href="https://buttons.joshwcomeau.com/" target="_blank" rel="noreferrer">Button Sounds</a> (MIT)</span>
    </footer>
  </div>
`;

const $ = <T extends Element>(sel: string) => document.querySelector<T>(sel)!;
const chassisEl = $<HTMLElement>("#chassis");
const finishBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".finish-btn"));
const githubBtn = $<HTMLAnchorElement>("#github-btn");
const statusDot = $<HTMLSpanElement>("#status-dot");
const statusBtn = $<HTMLButtonElement>("#status-btn");
const telemetryCanvas = $<HTMLCanvasElement>("#telemetry-canvas");
const spectrumCanvas = $<HTMLCanvasElement>("#spectrum-canvas");
const passageTabs = $<HTMLDivElement>("#passage-tabs");
const rateKnobEl = $<HTMLDivElement>("#rate-knob");
const rateKnobCap = $<HTMLDivElement>("#rate-knob-cap");
const rateScale = $<HTMLDivElement>("#rate-scale");
const modeToggle = $<HTMLButtonElement>("#mode-toggle");
const stopBtn = $<HTMLButtonElement>("#stop-btn");
const sfxToggle = $<HTMLButtonElement>("#sfx-toggle");
const sfxLed = $<HTMLSpanElement>("#sfx-led");
const backendBank = $<HTMLDivElement>("#backend-bank");
const gainScale = $<HTMLDivElement>("#gain-scale");
const gainKnobEl = $<HTMLDivElement>("#gain-knob");
const gainKnobCap = $<HTMLDivElement>("#gain-knob-cap");
const displayStage = $<HTMLElement>("#display-stage");
const passageTitle = $<HTMLHeadingElement>("#passage-title");
const proseSlot = $<HTMLDivElement>("#prose-slot");
const textWall = $<HTMLDivElement>("#text-wall");
const textEditor = $<HTMLTextAreaElement>("#text-editor");

const overlay = new FocusOverlay({
  displayStage,
  proseSlot,
  textWall,
  focusPill: $<HTMLDivElement>("#focus-pill"),
  focusGhost: $<HTMLDivElement>("#focus-ghost"),
  targetPill: $<HTMLDivElement>("#target-pill"),
});

const telemetryLcd = new VintageTelemetryLcd(telemetryCanvas);
const lcdMeter = new VintageLcdMeter(spectrumCanvas);
lcdMeter.start();

// ---- Chassis Finish Switcher ----

function applyFinish(finish: ChassisFinish): void {
  currentFinish = finish;
  chassisEl.dataset.finish = finish;
  finishBtns.forEach((btn) => {
    const active = btn.dataset.finishOpt === finish;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  try {
    window.localStorage.setItem(FINISH_STORAGE_KEY, finish);
  } catch {
    // Ignore storage errors
  }
}

applyFinish(currentFinish);
finishBtns.forEach((btn) => {
  haptics.bindPushButton(btn, "core");
  btn.addEventListener("click", () => {
    const next = btn.dataset.finishOpt as ChassisFinish | undefined;
    if (next && next !== currentFinish) applyFinish(next);
  });
});
haptics.bindPushButton(githubBtn, "core");

// ---- OLED Status & Monochrome Telemetry LCD Sync ----

function currentPromptText(): string | null {
  if (!synth) return "LOADING...";
  if (isTypingMode) {
    return lastLiveLatencyMs === null && !liveSpeaking ? "TYPE + SPC" : null;
  }
  if (!scrubArmed) return isCoarsePointer ? "TAP WORD" : "CLICK WORD";
  return null;
}

function renderTelemetryLcd(): void {
  const prompt = currentPromptText();
  const rate = liveSpeaking ? liveDisplayRate : baseRate;
  let warpDir: -1 | 0 | 1 = 0;
  if (liveSpeaking) {
    if (liveWarping) warpDir = rate < 0 ? -1 : 1;
    else if (rate < baseRate - 0.08) warpDir = -1;
    else if (rate > baseRate + 0.08) warpDir = 1;
  }
  telemetryLcd.update({
    prompt,
    rate,
    latencyMs: lastLiveLatencyMs,
    playing: liveSpeaking,
    warpDir,
    synthPulse: synthPulseActive,
  });
  statusBtn.setAttribute(
    "aria-label",
    prompt ? prompt : `Speed ${Math.abs(rate).toFixed(2)}x${lastLiveLatencyMs !== null ? `, latency ${Math.round(lastLiveLatencyMs)} ms` : ""}`,
  );
}

function updateStatusIdle(): void {
  liveSpeaking = false;
  liveWarping = false;
  liveDisplayRate = baseRate;
  statusDot.classList.remove("speaking", "warping");
  if (synth) statusDot.classList.add("ready");
  statusBtn.classList.toggle("needs-start", !scrubArmed && !isTypingMode);
  renderTelemetryLcd();
}

function applyVisualState(state: ScrubberVisualState): void {
  const isWarp = state.playing && state.mode === "warping";
  liveSpeaking = state.playing;
  liveWarping = isWarp;
  liveDisplayRate = state.playing ? state.rate : baseRate;

  statusDot.classList.remove("ready", "speaking", "warping");
  if (isWarp) statusDot.classList.add("warping");
  else if (state.playing) statusDot.classList.add("speaking");
  else if (synth) statusDot.classList.add("ready");

  if (state.playing && state.playheadWordIndex >= 0) {
    overlay.moveFocus(state.playheadWordIndex, state.rate, isWarp);
  } else {
    overlay.hideFocus();
  }

  // Keep the hover reticle locked 1:1 to the physical pointer; only drive it from state in typing mode.
  if (isTypingMode) {
    const nextTarget = state.playing && state.targetWordIndex >= 0 && state.targetWordIndex !== state.playheadWordIndex ? state.targetWordIndex : -1;
    if (nextTarget >= 0) overlay.moveTarget(nextTarget);
    else overlay.hideTarget();
  }

  if (!scrubArmed && !isTypingMode) {
    updateStatusIdle();
    return;
  }

  statusBtn.classList.remove("needs-start");
  if (state.latencyMs !== undefined) lastLiveLatencyMs = state.latencyMs;
  if (state.synthSeq !== undefined && state.synthSeq !== lastSeenSynthSeq) {
    lastSeenSynthSeq = state.synthSeq;
    synthPulseActive = true;
    if (synthPulseTimer !== null) clearTimeout(synthPulseTimer);
    synthPulseTimer = setTimeout(() => {
      synthPulseTimer = null;
      synthPulseActive = false;
      renderTelemetryLcd();
    }, 240);
  }

  renderTelemetryLcd();
}

function stopAndDisarm(): void {
  scrubArmed = false;
  lastLiveLatencyMs = null;
  scrubber?.stop();
  liveTyper?.stopSpeech();
  overlay.hideFocus();
  if (hoveredWord < 0) overlay.hideTarget();
  lastScrubbedWord = -1;
  updateStatusIdle();
}

// ---- Passage Rendering & Manual Entry Overlay ----

function renderTextWall(title: string, text: string): void {
  activeText = text;
  passageTitle.textContent = title;
  scrubArmed = false;
  hoveredWord = -1;
  overlay.hideAll();
  lastScrubbedWord = -1;
  displayStage.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });

  doc = scrubber ? scrubber.setDocument(text) : segmentDocument(text, "en");
  overlay.renderWords(doc, text, false);
  updateStatusIdle();
  requestAnimationFrame(() => overlay.measure());
}

function syncEditorHeight(): void {
  const prevScroll = displayStage.scrollTop;
  textEditor.style.height = "auto";
  const availH = Math.max(200, displayStage.clientHeight - 88);
  const wallH = textWall.getBoundingClientRect().height;
  textEditor.style.height = `${Math.max(availH, wallH, textEditor.scrollHeight)}px`;
  displayStage.scrollTop = prevScroll;
}

function ensureTypingCaretVisible(): void {
  if (!isTypingMode) return;
  const val = textEditor.value;
  const caret = textEditor.selectionStart ?? val.length;
  const linesBefore = val.slice(0, caret).split("\n").length - 1;
  const totalLines = Math.max(1, val.split("\n").length);
  const lineH = parseFloat(getComputedStyle(textEditor).lineHeight) || 29;
  const caretY =
    caret >= val.length - 1
      ? proseSlot.offsetTop + proseSlot.offsetHeight - lineH * 0.4
      : proseSlot.offsetTop + Math.min(totalLines - 1, linesBefore) * lineH + lineH * 0.5;
  const margin = 36;
  if (caretY < displayStage.scrollTop + margin) {
    displayStage.scrollTop = Math.max(0, caretY - margin);
  } else if (caretY > displayStage.scrollTop + displayStage.clientHeight - margin) {
    displayStage.scrollTop = caretY - (displayStage.clientHeight - margin);
  }
}

function syncModeSwitchUI(typing: boolean): void {
  modeToggle.classList.toggle("is-on", typing);
  modeToggle.setAttribute("aria-checked", String(typing));
}

function enterTypeMode(playSwitchSound = true): void {
  if (isTypingMode) return;
  if (playSwitchSound) haptics.playRocker(true);
  void ensureAudioUnlocked();
  scrubber?.stop();
  scrubArmed = false;
  lastLiveLatencyMs = null;
  hoveredWord = -1;
  overlay.hideAll();
  lastScrubbedWord = -1;
  displayStage.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });

  const startFresh = activePassageIdx >= 0;
  if (startFresh) {
    lastPresetPassageIdx = activePassageIdx;
    activePassageIdx = -1;
    updatePassageTabState();
  }
  const initialText = startFresh ? "" : activeText;
  activeText = initialText;
  passageTitle.textContent = "Manual Entry";

  isTypingMode = true;
  syncModeSwitchUI(true);
  proseSlot.classList.add("typing-mode");
  textEditor.value = initialText;
  textEditor.classList.remove("hidden");

  doc = liveTyper ? liveTyper.start(initialText) : segmentLiveTypeDocument(initialText, "en");
  overlay.renderWords(doc, initialText, false);
  overlay.measure();
  syncEditorHeight();
  updateStatusIdle();

  textEditor.focus({ preventScroll: true });
  textEditor.setSelectionRange(initialText.length, initialText.length);
  ensureTypingCaretVisible();
}

function exitTypeMode(playSwitchSound = true, restorePassage = true): void {
  if (!isTypingMode) return;
  if (playSwitchSound) haptics.playRocker(false);
  isTypingMode = false;
  syncModeSwitchUI(false);
  liveTyper?.deactivate();
  proseSlot.classList.remove("typing-mode");
  window.getSelection()?.removeAllRanges();

  const typed = textEditor.value.trim();
  textEditor.classList.add("hidden");
  textEditor.style.height = "";
  if (!restorePassage) return;

  if (typed) {
    activePassageIdx = -1;
    updatePassageTabState();
    renderTextWall("Typed Passage", typed);
  } else {
    activePassageIdx = Math.max(0, Math.min(PASSAGES.length - 1, lastPresetPassageIdx));
    updatePassageTabState();
    renderTextWall(PASSAGES[activePassageIdx].title, PASSAGES[activePassageIdx].body);
  }
}

// ---- Audio Unlock & Engine Initialization ----

async function ensureAudioUnlocked(): Promise<boolean> {
  // This demo is playback-only (no mic), so opt into iOS 17+ playback session to bypass the hardware mute switch.
  try {
    const session = (navigator as Navigator & { audioSession?: { type: string } }).audioSession;
    if (session && session.type === "auto") session.type = "playback";
  } catch {
    // Ignore unsupported audioSession
  }
  haptics.unlockSync();
  if (player.isReady && meterAttached) {
    audioUnlocked = true;
    return true;
  }
  try {
    await player.unlock();
    player.setVolume(gainStep / (GAIN_STEPS - 1));
    if (!meterAttached) {
      lcdMeter.attach(player);
      meterAttached = true;
    }
    audioUnlocked = player.isReady;
    return player.isReady;
  } catch {
    audioUnlocked = false;
    return false;
  }
}

async function armAndStartAt(wordIndex: number, immediate: boolean): Promise<void> {
  const wasArmed = scrubArmed;
  if (!(await ensureAudioUnlocked()) || !scrubber || wordIndex < 0) return;
  if (!wasArmed) haptics.playLatch(true);
  scrubArmed = true;
  lastScrubbedWord = wordIndex;
  updateStatusIdle();
  scrubber.scrubToWord(wordIndex, { immediate });
}

function attachControllers(): void {
  if (!synth) return;
  if (liveTyper) {
    liveTyper.setSynthesizer(synth);
    if (isTypingMode) liveTyper.start(textEditor.value);
  } else {
    liveTyper = new LiveTypeSpeaker(synth, player, {
      baseRate,
      onState: (s) => isTypingMode && applyVisualState(s),
    });
    if (isTypingMode) liveTyper.start(textEditor.value);
  }

  if (scrubber) {
    scrubber.setSynthesizer(synth);
    return;
  }
  scrubber = new SpeechScrubber(synth, player, {
    baseRate,
    onState: (s) => !isTypingMode && applyVisualState(s),
  });
  if (!isTypingMode) doc = scrubber.setDocument(activeText);
}

function updateCoreBankUI(selected: BackendKind): void {
  backendBank.querySelectorAll<HTMLButtonElement>(".core-key").forEach((btn) => {
    const active = btn.dataset.backend === selected;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", String(active));
  });
}

async function initEngine(backend: BackendKind): Promise<void> {
  currentBackend = backend;
  updateCoreBankUI(backend);
  scrubArmed = false;
  scrubber?.stop();
  synth?.dispose();
  synth = null;
  renderTelemetryLcd();

  try {
    synth = caps.webWorker
      ? await WorkerClient.create({
          backend,
          wasmBaseUrl,
          createWorker: () => new Worker(new URL("../../src/worker.ts", import.meta.url), { type: "module" }),
        })
      : await SpeechEngine.create({ backend, wasmBaseUrl });
    attachControllers();
    updateStatusIdle();
  } catch {
    try {
      synth = await SpeechEngine.create({ backend, wasmBaseUrl });
      attachControllers();
      updateStatusIdle();
    } catch (fatal) {
      telemetryLcd.update({ prompt: "LOAD ERR" });
      statusBtn.setAttribute("aria-label", `Error: ${fatal instanceof Error ? fatal.message : String(fatal)}`);
    }
  }
}

// ---- Pointer & Touch Scrubbing (Zero Selection in Non-Typing Mode) ----

displayStage.addEventListener("selectstart", (e) => {
  if (!isTypingMode) e.preventDefault();
});

let touchMode: "none" | "undecided" | "scroll" | "scrub" = "none";
let touchStartX = 0;
let touchStartY = 0;
let touchStartWord = -1;
let touchScrubWord = -1;
let holdTimer: ReturnType<typeof setTimeout> | null = null;
let mouseDragging = false;
let handledPointerDownTime = 0;

function clearTouchState(): void {
  if (holdTimer !== null) {
    clearTimeout(holdTimer);
    holdTimer = null;
  }
  touchMode = "none";
  touchScrubWord = -1;
  textWall.classList.remove("scrubbing");
}

textWall.addEventListener("contextmenu", (e) => {
  if (!isTypingMode && (isCoarsePointer || touchMode !== "none")) e.preventDefault();
});

function wordIndexFromEvent(e: { target: EventTarget | null; clientX: number; clientY: number }): number {
  const span = (e.target as HTMLElement | null)?.closest<HTMLSpanElement>(".word");
  if (span?.dataset.w !== undefined) {
    const idx = Number(span.dataset.w);
    if (!Number.isNaN(idx)) return idx;
  }
  return overlay.findWordAtPoint(e.clientX, e.clientY);
}

textWall.addEventListener("pointerdown", (e) => {
  if (isTypingMode || e.pointerType === "touch" || e.button !== 0) return;
  e.preventDefault();
  window.getSelection()?.removeAllRanges();
  mouseDragging = true;
  handledPointerDownTime = performance.now();
  const idx = wordIndexFromEvent(e);
  if (idx >= 0) {
    hoveredWord = idx;
    overlay.moveTarget(idx);
    void armAndStartAt(idx, true);
  }
});

textWall.addEventListener("pointermove", (e) => {
  if (isTypingMode || e.pointerType === "touch") return;
  const idx = wordIndexFromEvent(e);
  if (idx >= 0) {
    if (idx !== hoveredWord) {
      hoveredWord = idx;
      overlay.moveTarget(idx);
    }
    if (scrubArmed && audioUnlocked && scrubber && idx !== lastScrubbedWord) {
      lastScrubbedWord = idx;
      scrubber.scrubToWord(idx);
    }
  }
});

window.addEventListener("pointermove", (e) => {
  if (!mouseDragging || isTypingMode || e.pointerType === "touch") return;
  if ((e.buttons & 1) === 0) {
    mouseDragging = false;
    return;
  }
  const idx = overlay.findWordAtPoint(e.clientX, e.clientY);
  if (idx >= 0) {
    if (idx !== hoveredWord) {
      hoveredWord = idx;
      overlay.moveTarget(idx);
    }
    if (idx !== lastScrubbedWord) {
      if (scrubArmed && audioUnlocked && scrubber) {
        lastScrubbedWord = idx;
        scrubber.scrubToWord(idx);
      } else {
        void armAndStartAt(idx, true);
      }
    }
  }
});

window.addEventListener("pointerup", () => {
  mouseDragging = false;
});
window.addEventListener("pointercancel", () => {
  mouseDragging = false;
});

textWall.addEventListener("pointerleave", () => {
  if (mouseDragging) return;
  hoveredWord = -1;
  lastScrubbedWord = -1;
  overlay.hideTarget();
});

textWall.addEventListener("click", (e) => {
  if (isTypingMode) return;
  if (performance.now() - lastTouchEndTime < 450) return;
  if (performance.now() - handledPointerDownTime < 450) return;
  const idx = wordIndexFromEvent(e);
  if (idx >= 0) void armAndStartAt(idx, true);
});

textWall.addEventListener(
  "touchstart",
  (e) => {
    if (isTypingMode || e.touches.length !== 1) {
      clearTouchState();
      return;
    }
    // Do NOT unlock AudioContext inside touchstart: iOS Safari only grants Web Audio activation on
    // completed gestures (touchend / click) and leaves touchstart resume() pending.
    const t = e.touches[0];
    touchStartX = t.clientX;
    touchStartY = t.clientY;
    touchStartWord = wordIndexFromEvent({ target: e.target, clientX: t.clientX, clientY: t.clientY });
    touchScrubWord = touchStartWord;
    touchMode = "undecided";

    if (holdTimer !== null) clearTimeout(holdTimer);
    holdTimer = setTimeout(() => {
      holdTimer = null;
      if (touchMode !== "undecided") return;
      touchMode = "scrub";
      textWall.classList.add("scrubbing");
      if (typeof navigator.vibrate === "function") navigator.vibrate(10);
      if (touchStartWord >= 0) {
        overlay.moveTarget(touchStartWord);
        if (player.isReady) void armAndStartAt(touchStartWord, !scrubArmed);
      }
    }, 180);
  },
  { passive: true },
);

textWall.addEventListener(
  "touchmove",
  (e) => {
    if (isTypingMode || touchMode === "none" || touchMode === "scroll") return;
    if (e.touches.length !== 1) {
      clearTouchState();
      return;
    }
    const t = e.touches[0];
    const dx = Math.abs(t.clientX - touchStartX);
    const dy = Math.abs(t.clientY - touchStartY);

    if (touchMode === "undecided") {
      if (dx < 8 && dy < 8) return;
      if (holdTimer !== null) {
        clearTimeout(holdTimer);
        holdTimer = null;
      }
      if (dx > dy * 1.15) {
        touchMode = "scrub";
        textWall.classList.add("scrubbing");
      } else {
        touchMode = "scroll";
        return;
      }
    }

    if (touchMode === "scrub") {
      e.preventDefault();
      const idx = overlay.findWordAtPoint(t.clientX, t.clientY);
      if (idx >= 0) {
        touchScrubWord = idx;
        overlay.moveTarget(idx);
        if (idx !== lastScrubbedWord && player.isReady) {
          if (scrubArmed && scrubber) {
            lastScrubbedWord = idx;
            scrubber.scrubToWord(idx);
          } else {
            void armAndStartAt(idx, true);
          }
        }
      }
    }
  },
  { passive: false },
);

textWall.addEventListener("touchend", () => {
  if (isTypingMode) return;
  const wasTap = touchMode === "undecided";
  const wasScrub = touchMode === "scrub";
  const tapWord = touchStartWord;
  const scrubWord = touchScrubWord >= 0 ? touchScrubWord : tapWord;
  clearTouchState();
  overlay.hideTarget();
  lastTouchEndTime = performance.now();
  if (wasTap && tapWord >= 0) {
    void armAndStartAt(tapWord, true);
  } else if (wasScrub && scrubWord >= 0 && (!player.isReady || !scrubArmed)) {
    void armAndStartAt(scrubWord, true);
  }
});
textWall.addEventListener("touchcancel", () => {
  clearTouchState();
  overlay.hideTarget();
});

// ---- Hardware Control Deck Bindings ----

statusBtn.addEventListener("click", () => {
  if (isTypingMode) {
    textEditor.focus();
  } else if (!scrubArmed && doc.words.length > 0) {
    void armAndStartAt(0, true);
  }
});

const rateStopEls = Array.from(rateScale.querySelectorAll<HTMLButtonElement>(".dial-stop"));
const ratePipEls = Array.from(rateScale.querySelectorAll<HTMLSpanElement>(".dial-pip"));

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
  soundKind: "knob",
  formatValue: (i) => `${SPEED_PRESETS[i]}x speed`,
  onChange: (idx) => {
    speedIdx = idx;
    baseRate = SPEED_PRESETS[speedIdx];
    ratePipEls.forEach((pip, i) => {
      pip.classList.toggle("is-active", i === speedIdx);
      pip.classList.toggle("is-passed", i <= speedIdx);
    });
    scrubber?.setBaseRate(baseRate);
    liveTyper?.setBaseRate(baseRate);
    if (!liveSpeaking) liveDisplayRate = baseRate;
    renderTelemetryLcd();
  },
});

rateStopEls.forEach((stopEl) => {
  stopEl.addEventListener("click", () => {
    const idx = Number(stopEl.dataset.speedIdx);
    if (!Number.isNaN(idx)) rateDial.setIndex(idx);
  });
});

const gainPipEls = Array.from(gainScale.querySelectorAll<SVGGElement>(".mini-pip-node"));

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
  soundKind: "gain",
  formatValue: (i) => `${Math.round((i / (GAIN_STEPS - 1)) * 100)}% output level`,
  onChange: (step) => {
    gainStep = step;
    gainPipEls.forEach((pip, i) => pip.classList.toggle("is-active", i === gainStep));
    player.setVolume(step / (GAIN_STEPS - 1));
  },
});

// Track keyboard vs pointer modality so focus cues stay strictly keyboard-only
document.addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Tab" || e.key.startsWith("Arrow")) {
      document.documentElement.dataset.inputModality = "keyboard";
    }
  },
  { capture: true },
);
document.addEventListener(
  "pointerdown",
  () => {
    delete document.documentElement.dataset.inputModality;
  },
  { capture: true },
);

modeToggle.addEventListener("click", () => {
  if (isTypingMode) exitTypeMode(true);
  else enterTypeMode(true);
});

haptics.bindPushButton(stopBtn, "stop");
stopBtn.addEventListener("click", () => {
  if (isTypingMode) {
    liveTyper?.stopSpeech();
    overlay.hideAll();
    lastLiveLatencyMs = null;
    updateStatusIdle();
    textEditor.focus();
    return;
  }
  stopAndDisarm();
});

sfxToggle.addEventListener("click", () => {
  const next = !haptics.isEnabled;
  haptics.setEnabled(next, true);
  sfxToggle.classList.toggle("is-on", next);
  sfxToggle.setAttribute("aria-checked", String(next));
  sfxLed.classList.toggle("is-lit", next);
});

backendBank.querySelectorAll<HTMLButtonElement>(".core-key").forEach((btn) => {
  haptics.bindPushButton(btn, "core");
  btn.addEventListener("click", () => {
    const next = btn.dataset.backend as BackendKind | undefined;
    if (next && next !== currentBackend) void initEngine(next);
  });
});

textEditor.addEventListener("input", () => {
  if (!isTypingMode) return;
  const val = textEditor.value;
  const caret = textEditor.selectionStart ?? val.length;
  activeText = val;
  void ensureAudioUnlocked();
  doc = liveTyper ? liveTyper.updateText(val, caret) : segmentLiveTypeDocument(val, "en");
  overlay.renderWords(doc, val, true);
  overlay.measure();
  syncEditorHeight();
  ensureTypingCaretVisible();
});

textEditor.addEventListener("pointerdown", () => {
  if (isTypingMode) liveTyper?.notifyCursorMoved();
});

const NAV_KEYS = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"]);

textEditor.addEventListener("keydown", (e) => {
  if (e.key === "Escape" || (e.key === "Enter" && (e.metaKey || e.ctrlKey))) {
    e.preventDefault();
    exitTypeMode(true);
    return;
  }
  if (NAV_KEYS.has(e.key)) {
    liveTyper?.notifyCursorMoved();
  } else if (!e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey) {
    if (e.key === " " || e.key === "Enter") haptics.playKeystroke(true);
    else if (e.key.length === 1 || e.key === "Backspace") haptics.playKeystroke(false);
  }
  void ensureAudioUnlocked();
});

let stopPressTimer: number | null = null;

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !isTypingMode) {
    stopBtn.classList.add("is-pressed");
    if (stopPressTimer !== null) window.clearTimeout(stopPressTimer);
    stopPressTimer = window.setTimeout(() => {
      stopBtn.classList.remove("is-pressed");
      stopPressTimer = null;
    }, 120);
    haptics.playLatch(false);
    stopAndDisarm();
  }
});

const PASSAGE_SHORT = PASSAGES.map((p) => p.label.split(" ")[0].toUpperCase());

function updatePassageTabState(): void {
  passageTabs.querySelectorAll<HTMLButtonElement>(".mech-key").forEach((b, idx) => {
    const active = idx === activePassageIdx;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-selected", String(active));
  });
}

PASSAGES.forEach((passage, idx) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.role = "tab";
  btn.className = idx === 0 ? "mech-key is-active" : "mech-key";
  btn.setAttribute("aria-selected", String(idx === 0));
  btn.innerHTML = `<span class="mech-key-content"><span class="key-led" aria-hidden="true"></span><span class="key-name">${PASSAGE_SHORT[idx] ?? passage.label}</span></span>`;
  haptics.bindPushButton(btn, "passage");
  btn.addEventListener("click", () => {
    if (isTypingMode) exitTypeMode(false, false);
    activePassageIdx = idx;
    lastPresetPassageIdx = idx;
    updatePassageTabState();
    renderTextWall(passage.title, passage.body);
  });
  passageTabs.appendChild(btn);
});

if (typeof ResizeObserver === "function") {
  const ro = new ResizeObserver(() => {
    overlay.measure();
    if (isTypingMode) syncEditorHeight();
    telemetryLcd.resize();
    lcdMeter.resize();
  });
  ro.observe(proseSlot);
  ro.observe(displayStage);
  ro.observe(telemetryCanvas);
  ro.observe(spectrumCanvas);
}
if (document.fonts?.ready) {
  void document.fonts.ready.then(() => overlay.measure());
}

(window as unknown as Record<string, unknown>).__warpHaptics = haptics;

renderTextWall(PASSAGES[0].title, PASSAGES[0].body);
void initEngine("auto");
