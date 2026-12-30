// SPDX-License-Identifier: Apache-2.0
// Tactile hardware SFX and micro-haptics powered by Josh W. Comeau's MIT `button-sounds` pack.

import { load, press, release, setPath, type SoundName } from 'button-sounds';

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

export type HardwareSoundRole =
  | 'passage'
  | 'stop'
  | 'core'
  | 'knob'
  | 'gain'
  | 'toggle-on'
  | 'toggle-off'
  | 'arm'
  | 'disarm'
  | 'key'
  | 'space';

function jitter(base: number, spread: number): number {
  return base + (Math.random() * 2 - 1) * spread;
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
  private enabled = true;
  private preloaded = false;

  constructor(baseUrl: string) {
    setPath(baseUrl);
  }

  get isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(next: boolean, playConfirmation = false): void {
    if (next) {
      this.enabled = true;
      this.preload();
      if (playConfirmation) this.playToggle(true);
    } else {
      if (playConfirmation && this.enabled) this.playToggle(false);
      this.enabled = false;
    }
  }

  preload(): void {
    if (this.preloaded) return;
    this.preloaded = true;
    for (const name of PRELOAD_SOUNDS) {
      load(name);
    }
  }

  /**
   * Bind nested press + release samples to a physical hardware button so release clicks
   * always pair cleanly even if the pointer leaves the control before release.
   */
  bindPushButton(
    element: HTMLElement,
    role: 'passage' | 'stop' | 'core',
  ): () => void {
    const soundName: SoundName =
      role === 'stop' ? 'kvm-switch' : role === 'core' ? 'camera-latch' : 'raddy-medium';
    const volume = role === 'stop' ? 0.42 : role === 'core' ? 0.34 : 0.36;
    const spread = role === 'stop' ? 0.03 : 0.045;

    const onDown = (e: PointerEvent) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      if (!this.enabled) return;
      this.preload();
      const rate = jitter(1, spread);
      press(soundName, { volume, playbackRate: rate });
      pulseVibrate(role === 'stop' ? 12 : 6);

      const onUp = () => {
        if (!this.enabled) return;
        release(soundName, { volume: volume * 0.85, playbackRate: jitter(1, spread) });
      };
      window.addEventListener('pointerup', onUp, { once: true });
      window.addEventListener('pointercancel', onUp, { once: true });
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || (e.key !== 'Enter' && e.key !== ' ')) return;
      if (!this.enabled) return;
      this.preload();
      press(soundName, { volume, playbackRate: jitter(1, spread) });
    };

    element.addEventListener('pointerdown', onDown);
    element.addEventListener('keydown', onKeyDown);
    return () => {
      element.removeEventListener('pointerdown', onDown);
      element.removeEventListener('keydown', onKeyDown);
    };
  }

  /** Play a single detented rotary encoder click scaled subtly by detent index. */
  playDetent(normalizedPos: number, kind: 'knob' | 'gain' = 'knob'): void {
    if (!this.enabled) return;
    this.preload();
    const clamped = Math.max(0, Math.min(1, normalizedPos));
    const baseRate = kind === 'gain' ? 1.06 + clamped * 0.18 : 0.92 + clamped * 0.22;
    press('hi75-knob', {
      volume: kind === 'gain' ? 0.28 : 0.38,
      playbackRate: jitter(baseRate, 0.025),
    });
    pulseVibrate(4);
  }

  /** Play a metallic bat-handle hardware toggle throw. */
  playToggle(on: boolean): void {
    if (!this.enabled) return;
    this.preload();
    const name: SoundName = on ? 'guitar-toggle-on' : 'guitar-toggle-off';
    press(name, { volume: 0.4, playbackRate: jitter(1, 0.03) });
    pulseVibrate(9);
  }

  /** Play a crisp mechanical latch when arming or disarming audio playback. */
  playLatch(armed: boolean): void {
    if (!this.enabled) return;
    this.preload();
    const name: SoundName = armed ? 'lock-open' : 'lock-closed';
    press(name, { volume: 0.3, playbackRate: jitter(1, 0.03) });
    pulseVibrate(armed ? 8 : 5);
  }

  /** Play a whisper-quiet mechanical keystroke during live type mode. */
  playKeystroke(isSpace: boolean): void {
    if (!this.enabled) return;
    this.preload();
    const name: SoundName = isSpace ? 'hi75-space' : 'hi75-soft';
    press(name, {
      volume: isSpace ? 0.2 : 0.15,
      playbackRate: jitter(1, 0.045),
    });
  }
}
