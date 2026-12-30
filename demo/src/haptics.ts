// SPDX-License-Identifier: Apache-2.0
// Rock-solid native Web Audio API tactile hardware SFX engine using Josh W. Comeau's
// MIT-licensed `button-sounds` multi-sampled MP3 sprites (zero Howler / suspended-context flakiness).

import { SPRITE_DATA, type SoundName } from 'button-sounds';

const PRELOAD_SOUNDS: readonly SoundName[] = [
  'hi75-knob',
  'guitar-toggle-on',
  'guitar-toggle-off',
  'raddy-medium',
  'kvm-switch',
  'camera-latch',
  'lock-open',
  'lock-closed',
  'hi75-soft',
  'hi75-space',
];

type SpriteEntry = readonly [number, number]; // [offsetMs, durationMs]

interface DecodedSound {
  buffer: AudioBuffer;
  downs: SpriteEntry[];
  ups: SpriteEntry[];
  peakGain: number; // normalization gain so quiet recordings (e.g. kvm-switch) match studio level
}

function jitter(base: number, spread: number): number {
  return base + (Math.random() * 2 - 1) * spread;
}

function pickRandom<T>(items: readonly T[]): T | undefined {
  if (items.length === 0) return undefined;
  return items[Math.floor(Math.random() * items.length)];
}

/**
 * Compute a safe linear normalization multiplier targeting `targetPeak` (default 0.85)
 * across an array of PCM samples, clamped so background noise is never over-amplified.
 */
export function computePeakNormGain(
  samples: Float32Array,
  targetPeak = 0.85,
  maxBoost = 6.0,
): number {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-4) return 1;
  return Math.min(maxBoost, Math.max(0.5, targetPeak / peak));
}

function computeBufferNormGain(buffer: AudioBuffer, targetPeak = 0.85): number {
  let peak = 0;
  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < data.length; i++) {
      const a = Math.abs(data[i]);
      if (a > peak) peak = a;
    }
  }
  if (peak < 1e-4) return 1;
  return Math.min(6.0, Math.max(0.5, targetPeak / peak));
}

function parseSprites(name: SoundName): { downs: SpriteEntry[]; ups: SpriteEntry[] } {
  const raw = SPRITE_DATA[name] as Record<string, [number, number]> | undefined;
  const downs: SpriteEntry[] = [];
  const ups: SpriteEntry[] = [];
  if (!raw) return { downs, ups };

  const entries = Object.entries(raw).sort(([a], [b]) => {
    const na = Number(/\d+$/.exec(a)?.[0] ?? 0);
    const nb = Number(/\d+$/.exec(b)?.[0] ?? 0);
    return na - nb;
  });
  for (const [key, range] of entries) {
    if (key.startsWith('down')) downs.push(range);
    else if (key.startsWith('up')) ups.push(range);
  }
  return { downs, ups };
}

function pulseVibrate(ms: number): void {
  if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
    try {
      navigator.vibrate(ms);
    } catch {
      // Ignore vibration permission or unsupported hardware errors
    }
  }
}

export class TactileAudio {
  private readonly baseUrl: string;
  private enabled = true;
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private readonly rawBytes = new Map<SoundName, Promise<ArrayBuffer | null>>();
  private readonly decoded = new Map<SoundName, DecodedSound>();
  private readonly decoding = new Map<SoundName, Promise<DecodedSound | null>>();
  private unlockListenersBound = false;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    // Eagerly fetch all 10 small MP3 buffers immediately at boot (zero AudioContext required!)
    this.prefetchBytes();
    this.bindGlobalUnlock();
  }

  get isEnabled(): boolean {
    return this.enabled;
  }

  get isUnlocked(): boolean {
    return this.ctx !== null && this.ctx.state === 'running';
  }

  get loadedCount(): number {
    return this.decoded.size;
  }

  setEnabled(next: boolean, playConfirmation = false): void {
    if (next) {
      this.enabled = true;
      this.unlockSync();
      if (playConfirmation) this.playToggle(true);
    } else {
      if (playConfirmation && this.enabled) this.playToggle(false);
      this.enabled = false;
    }
  }

  /**
   * Synchronously create and resume the Web Audio `AudioContext` inside a user gesture call stack,
   * then begin decoding all pre-fetched MP3 sprites immediately.
   */
  unlockSync(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    const AudioCtx =
      globalThis.AudioContext ??
      (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;

    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1.0;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state !== 'running') {
      void this.ctx.resume().catch(() => {});
    }
    this.decodeAll();
    return this.ctx;
  }

  preload(): void {
    this.prefetchBytes();
    if (this.ctx) this.decodeAll();
  }

  private bindGlobalUnlock(): void {
    if (this.unlockListenersBound || typeof window === 'undefined') return;
    this.unlockListenersBound = true;
    const onGesture = () => {
      this.unlockSync();
    };
    // Capture-phase listeners run synchronously before any component handler
    window.addEventListener('pointerdown', onGesture, { capture: true, passive: true });
    window.addEventListener('keydown', onGesture, { capture: true, passive: true });
    window.addEventListener('touchstart', onGesture, { capture: true, passive: true });
  }

  private prefetchBytes(): void {
    if (typeof fetch !== 'function') return;
    for (const name of PRELOAD_SOUNDS) {
      if (this.rawBytes.has(name)) continue;
      const url = `${this.baseUrl}${name}.mp3`;
      const p = fetch(url)
        .then((res) => (res.ok ? res.arrayBuffer() : null))
        .catch(() => null);
      this.rawBytes.set(name, p);
    }
  }

  private decodeAll(): void {
    for (const name of PRELOAD_SOUNDS) {
      void this.ensureDecoded(name);
    }
  }

  private ensureDecoded(name: SoundName): Promise<DecodedSound | null> {
    const ready = this.decoded.get(name);
    if (ready) return Promise.resolve(ready);

    const inflight = this.decoding.get(name);
    if (inflight) return inflight;

    const ctx = this.ctx;
    if (!ctx) return Promise.resolve(null);

    if (!this.rawBytes.has(name)) this.prefetchBytes();
    const bytesPromise = this.rawBytes.get(name);
    if (!bytesPromise) return Promise.resolve(null);

    const task = bytesPromise
      .then(async (raw) => {
        if (!raw || !this.ctx) return null;
        // Slice before decodeAudioData so the original buffer can never be detached twice
        const buf = await this.ctx.decodeAudioData(raw.slice(0));
        const { downs, ups } = parseSprites(name);
        const entry: DecodedSound = {
          buffer: buf,
          downs,
          ups,
          peakGain: computeBufferNormGain(buf, 0.88),
        };
        this.decoded.set(name, entry);
        return entry;
      })
      .catch(() => null)
      .finally(() => {
        this.decoding.delete(name);
      });

    this.decoding.set(name, task);
    return task;
  }

  private scheduleSprite(
    entry: DecodedSound,
    variant: 'press' | 'release',
    volume: number,
    playbackRate: number,
    delaySec = 0,
  ): void {
    const ctx = this.ctx;
    const dest = this.masterGain;
    if (!ctx || !dest) return;

    const pool = variant === 'press' ? entry.downs : entry.ups;
    const sprite = pickRandom(pool) ?? pickRandom(entry.downs) ?? pickRandom(entry.ups);
    if (!sprite) return;

    const [offsetMs, durationMs] = sprite;
    const offsetSec = Math.max(0, offsetMs / 1000);
    const maxDur = Math.max(0.02, entry.buffer.duration - offsetSec);
    const durSec = Math.min(durationMs / 1000, maxDur);

    const src = ctx.createBufferSource();
    src.buffer = entry.buffer;
    src.playbackRate.value = playbackRate;

    const gain = ctx.createGain();
    gain.gain.value = Math.min(2.2, volume * entry.peakGain);

    src.connect(gain);
    gain.connect(dest);

    const when = ctx.currentTime + Math.max(0, delaySec);
    try {
      src.start(when, offsetSec, durSec);
    } catch {
      // Ignore rare start errors if context is closing
    }
  }

  private trigger(
    name: SoundName,
    variant: 'press' | 'release',
    volume: number,
    playbackRate: number,
    delaySec = 0,
  ): void {
    if (!this.enabled) return;
    const ctx = this.unlockSync();
    if (!ctx) return;

    const ready = this.decoded.get(name);
    if (ready) {
      if (ctx.state === 'running') {
        this.scheduleSprite(ready, variant, volume, playbackRate, delaySec);
      } else {
        void ctx
          .resume()
          .then(() => {
            if (this.enabled) this.scheduleSprite(ready, variant, volume, playbackRate, delaySec);
          })
          .catch(() => {});
      }
      return;
    }

    // First-click cold decode path (~8 ms): schedule immediately once decoded
    void this.ensureDecoded(name).then((entry) => {
      if (!entry || !this.enabled || !this.ctx) return;
      if (this.ctx.state !== 'running') {
        void this.ctx
          .resume()
          .then(() => {
            if (this.enabled) this.scheduleSprite(entry, variant, volume, playbackRate, delaySec);
          })
          .catch(() => {});
      } else {
        this.scheduleSprite(entry, variant, volume, playbackRate, delaySec);
      }
    });
  }

  /**
   * Bind crisp press + release hardware sounds to a mechanical button.
   * Uses nested pointerup so release click always pairs with down click.
   */
  bindPushButton(
    element: HTMLElement,
    role: 'passage' | 'stop' | 'core',
  ): () => void {
    const soundName: SoundName =
      role === 'stop' ? 'kvm-switch' : role === 'core' ? 'camera-latch' : 'raddy-medium';
    const volume = role === 'stop' ? 0.72 : role === 'core' ? 0.62 : 0.64;
    const spread = role === 'stop' ? 0.03 : 0.045;

    const onDown = (e: PointerEvent) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      if (!this.enabled) return;
      this.trigger(soundName, 'press', volume, jitter(1, spread));
      pulseVibrate(role === 'stop' ? 12 : 6);

      const onUp = () => {
        if (!this.enabled) return;
        this.trigger(soundName, 'release', volume * 0.88, jitter(1, spread));
      };
      window.addEventListener('pointerup', onUp, { once: true });
      window.addEventListener('pointercancel', onUp, { once: true });
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || (e.key !== 'Enter' && e.key !== ' ')) return;
      if (!this.enabled) return;
      this.trigger(soundName, 'press', volume, jitter(1, spread));
      this.trigger(soundName, 'release', volume * 0.85, jitter(1, spread), 0.045);
    };

    element.addEventListener('pointerdown', onDown);
    element.addEventListener('keydown', onKeyDown);
    return () => {
      element.removeEventListener('pointerdown', onDown);
      element.removeEventListener('keydown', onKeyDown);
    };
  }

  /** Play a crisp detented mechanical rotary encoder click. */
  playDetent(normalizedPos: number, kind: 'knob' | 'gain' = 'knob'): void {
    if (!this.enabled) return;
    const clamped = Math.max(0, Math.min(1, normalizedPos));
    const baseRate = kind === 'gain' ? 1.06 + clamped * 0.18 : 0.92 + clamped * 0.22;
    this.trigger('hi75-knob', 'press', kind === 'gain' ? 0.56 : 0.68, jitter(baseRate, 0.025));
    pulseVibrate(4);
  }

  /** Play a full two-stage heavy metallic toggle switch throw (latch + crisp spring snap). */
  playToggle(on: boolean): void {
    if (!this.enabled) return;
    const name: SoundName = on ? 'guitar-toggle-on' : 'guitar-toggle-off';
    const rate = jitter(1, 0.03);
    this.trigger(name, 'press', 0.58, rate, 0);
    this.trigger(name, 'release', 0.72, rate, 0.032);
    pulseVibrate(10);
  }

  /** Play an aerospace guarded safety switch flip: hinged cover snap + heavy steel toggle throw. */
  playGuardedToggle(open: boolean): void {
    if (!this.enabled) return;
    const rate = jitter(1, 0.025);
    if (open) {
      this.trigger('camera-latch', 'press', 0.62, rate * 1.05, 0);
      this.trigger('guitar-toggle-on', 'press', 0.56, rate, 0.048);
      this.trigger('guitar-toggle-on', 'release', 0.76, rate, 0.082);
      pulseVibrate(14);
    } else {
      this.trigger('guitar-toggle-off', 'release', 0.68, rate, 0);
      this.trigger('lock-closed', 'release', 0.62, rate * 0.96, 0.052);
      pulseVibrate(10);
    }
  }

  /** Play a crisp mechanical relay latch when arming or disarming speech playback. */
  playLatch(armed: boolean): void {
    if (!this.enabled) return;
    const name: SoundName = armed ? 'lock-open' : 'lock-closed';
    this.trigger(name, armed ? 'press' : 'release', 0.52, jitter(1, 0.03));
    pulseVibrate(armed ? 8 : 5);
  }

  /** Play a gentle mechanical keystroke during live type mode. */
  playKeystroke(isSpace: boolean): void {
    if (!this.enabled) return;
    const name: SoundName = isSpace ? 'hi75-space' : 'hi75-soft';
    this.trigger(name, 'press', isSpace ? 0.34 : 0.26, jitter(1, 0.045));
  }
}
