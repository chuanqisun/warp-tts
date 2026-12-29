// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Browser Web Audio Streaming & Scrubbing Timeline Player (AudioWorklet + Fallback)

import { SAMPLE_RATE, type AudioChunk } from './types.js';
import { VELOX_WORKLET_CODE, VELOX_WORKLET_NAME } from './worklet-processor.js';

export interface ClipPosition {
  clipId: number;
  /** Exact source sample index (at 24 kHz) currently playing. */
  sample: number;
  /** Current smoothed WSOLA playback rate. */
  rate: number;
  playing: boolean;
}

export interface LoadClipOptions {
  clipId: number;
  /** Expected total sample count at 24 kHz (for zero-realloc preallocation). */
  totalSamples?: number;
  /** Optional complete or initial Float32 PCM buffer at 24 kHz. */
  samples?: Float32Array;
  /** True if `samples` already contains the complete clip. */
  final?: boolean;
  /** Starting sample offset at 24 kHz. Defaults to `0`. */
  seekSample?: number;
  /** Initial WSOLA playback rate (`0.55..2.15`, default `1.0`). */
  rate?: number;
  /** Equal-power crossfade duration in milliseconds (default `18`). */
  crossfadeMs?: number;
  /** Transfer `samples.buffer` when safe (default `false` so caller caches stay intact). */
  transfer?: boolean;
}

export interface VeloxAudioPlayerOptions {
  /** Optional existing AudioContext to attach to. */
  audioContext?: AudioContext;
  /** Output gain (`0..1`, default `1`). */
  gain?: number;
  /** Callback invoked when playback transitions between playing and idle. */
  onStateChange?: (state: { playing: boolean; bufferedMs: number }) => void;
  /** ~30 Hz callback reporting exact playhead sample and smoothed rate during clip playback. */
  onClipPosition?: (pos: ClipPosition) => void;
  /** Callback fired when an addressable clip finishes draining naturally. */
  onClipEnded?: (clipId: number) => void;
}

type WorkletOutboundMessage =
  | { type: 'state'; playing: boolean; bufferedMs: number }
  | { type: 'position'; clipId: number; sample: number; rate: number; playing: boolean }
  | { type: 'clipEnded'; clipId: number; sample: number };

/**
 * Low-latency browser audio output sink for both duplex streaming (`enqueue`/`clear`)
 * and lossless speech scrubbing (`loadClip`/`appendClip`/`seekClip`/`setPlaybackRate`).
 *
 * Uses an `AudioWorkletNode` with real-time pitch-preserving WSOLA time-scaling and
 * 18 ms equal-power crossfade seeks, falling back gracefully to `AudioBufferSourceNode`
 * if `AudioWorklet` is unavailable.
 */
export class VeloxAudioPlayer {
  private ctx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private workletBlobUrl: string | null = null;
  private readonly externalCtx?: AudioContext;
  private readonly stateListeners = new Set<(state: { playing: boolean; bufferedMs: number }) => void>();
  private readonly positionListeners = new Set<(pos: ClipPosition) => void>();
  private readonly endedListeners = new Set<(clipId: number) => void>();
  private volume: number;
  private muted = false;
  private initialized = false;
  private initPromise: Promise<void> | null = null;

  // Fallback scheduled source tracking when AudioWorklet is unavailable
  private fallbackNextTime = 0;
  private readonly fallbackSources = new Set<AudioBufferSourceNode>();
  private fallbackClipId = 0;
  private fallbackClipChunks: Float32Array[] = [];
  private fallbackClipRate = 1.0;
  private fallbackClipSeekSample = 0;
  private fallbackClipStartCtxTime = 0;
  private fallbackClipSource: AudioBufferSourceNode | null = null;
  private fallbackTimer: ReturnType<typeof setInterval> | null = null;

  constructor(options: VeloxAudioPlayerOptions = {}) {
    this.externalCtx = options.audioContext;
    this.volume = options.gain ?? 1;
    if (options.onStateChange) this.stateListeners.add(options.onStateChange);
    if (options.onClipPosition) this.positionListeners.add(options.onClipPosition);
    if (options.onClipEnded) this.endedListeners.add(options.onClipEnded);
  }

  get sampleRate(): number {
    return this.ctx?.sampleRate ?? SAMPLE_RATE;
  }

  get isReady(): boolean {
    return this.initialized && this.ctx?.state === 'running';
  }

  get hasWorklet(): boolean {
    return this.workletNode !== null;
  }

  onStateChange(listener: (state: { playing: boolean; bufferedMs: number }) => void): () => void {
    this.stateListeners.add(listener);
    return () => this.stateListeners.delete(listener);
  }

  onClipPosition(listener: (pos: ClipPosition) => void): () => void {
    this.positionListeners.add(listener);
    return () => this.positionListeners.delete(listener);
  }

  onClipEnded(listener: (clipId: number) => void): () => void {
    this.endedListeners.add(listener);
    return () => this.endedListeners.delete(listener);
  }

  private emitState(state: { playing: boolean; bufferedMs: number }): void {
    for (const cb of this.stateListeners) cb(state);
  }

  private emitPosition(pos: ClipPosition): void {
    for (const cb of this.positionListeners) cb(pos);
  }

  private emitClipEnded(clipId: number): void {
    for (const cb of this.endedListeners) cb(clipId);
  }

  /**
   * Initialize and resume the `AudioContext` (call inside a user click/pointer gesture).
   */
  async unlock(): Promise<void> {
    if (!this.initPromise) {
      this.initPromise = this.initAudio();
    }
    await this.initPromise;
    if (this.ctx && this.ctx.state !== 'running') {
      await this.ctx.resume();
    }
  }

  private async initAudio(): Promise<void> {
    const AudioCtx =
      globalThis.AudioContext ??
      (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) {
      throw new Error('Web Audio API (AudioContext) is not available in this environment.');
    }

    const ctx = this.externalCtx ?? new AudioCtx();
    this.ctx = ctx;

    const gain = ctx.createGain();
    gain.gain.value = this.muted ? 0 : this.volume;
    gain.connect(ctx.destination);
    this.gainNode = gain;

    if (ctx.audioWorklet && typeof AudioWorkletNode === 'function') {
      try {
        const blob = new Blob([VELOX_WORKLET_CODE], { type: 'application/javascript' });
        this.workletBlobUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(this.workletBlobUrl);
        const node = new AudioWorkletNode(ctx, VELOX_WORKLET_NAME, {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          processorOptions: { sourceSampleRate: SAMPLE_RATE },
        });
        node.port.onmessage = (event: MessageEvent<WorkletOutboundMessage>) => {
          const data = event.data;
          if (!data || typeof data !== 'object') return;
          if (data.type === 'state') {
            this.emitState({
              playing: data.playing,
              bufferedMs: data.bufferedMs,
            });
          } else if (data.type === 'position') {
            this.emitPosition({
              clipId: data.clipId,
              sample: data.sample,
              rate: data.rate,
              playing: data.playing,
            });
          } else if (data.type === 'clipEnded') {
            this.emitClipEnded(data.clipId);
          }
        };
        node.connect(gain);
        this.workletNode = node;
      } catch {
        this.workletNode = null;
      }
    }

    this.initialized = true;
  }

  // ---- Ring-Buffer Streaming API ----

  /**
   * Push a 24 kHz Float32 PCM buffer for immediate continuous playback.
   */
  enqueue(pcm: Float32Array, sampleRate = SAMPLE_RATE, transfer = false): void {
    if (!this.initialized || !this.ctx || !this.gainNode || pcm.length === 0) return;

    if (this.workletNode) {
      const payload =
        transfer && pcm.byteOffset === 0 && pcm.byteLength === pcm.buffer.byteLength
          ? pcm
          : pcm.slice();
      this.workletNode.port.postMessage(
        { type: 'push', samples: payload },
        [payload.buffer],
      );
      return;
    }

    const buf = this.ctx.createBuffer(1, pcm.length, sampleRate);
    buf.getChannelData(0).set(pcm);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.gainNode);

    const now = this.ctx.currentTime;
    const startAt = Math.max(now + 0.005, this.fallbackNextTime);
    src.start(startAt);
    this.fallbackNextTime = startAt + buf.duration;

    this.fallbackSources.add(src);
    this.emitState({ playing: true, bufferedMs: (this.fallbackNextTime - now) * 1000 });
    src.onended = () => {
      this.fallbackSources.delete(src);
      if (this.fallbackSources.size === 0) {
        this.emitState({ playing: false, bufferedMs: 0 });
      }
    };
  }

  /**
   * Flush all queued audio with a click-free fade-out.
   */
  clear(): void {
    this.stopFallbackClip();
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'clear' });
      return;
    }
    for (const src of this.fallbackSources) {
      try {
        src.stop();
      } catch {
        // already stopped
      }
    }
    this.fallbackSources.clear();
    this.fallbackNextTime = 0;
    this.emitState({ playing: false, bufferedMs: 0 });
  }

  // ---- Addressable Scrub Clip Timeline API ----

  /**
   * Load (or start streaming) an addressable sentence clip for lossless scrubbing.
   */
  loadClip(options: LoadClipOptions): void {
    if (!this.initialized || !this.ctx || !this.gainNode) return;

    if (this.workletNode) {
      let payload: Float32Array | undefined;
      const transferables: Transferable[] = [];
      if (options.samples && options.samples.length > 0) {
        payload =
          options.transfer &&
          options.samples.byteOffset === 0 &&
          options.samples.byteLength === options.samples.buffer.byteLength
            ? options.samples
            : options.samples.slice();
        transferables.push(payload.buffer);
      }
      this.workletNode.port.postMessage(
        {
          type: 'loadClip',
          clipId: options.clipId,
          totalSamples: options.totalSamples,
          samples: payload,
          final: options.final,
          seekSample: options.seekSample ?? 0,
          rate: options.rate ?? 1.0,
          crossfadeMs: options.crossfadeMs ?? 18,
        },
        transferables,
      );
      return;
    }

    // Fallback when AudioWorklet is unavailable
    this.stopFallbackClip();
    this.fallbackClipId = options.clipId;
    this.fallbackClipChunks = options.samples ? [options.samples.slice()] : [];
    this.fallbackClipRate = options.rate ?? 1.0;
    this.fallbackClipSeekSample = options.seekSample ?? 0;
    if (options.final && this.fallbackClipChunks.length > 0) {
      this.playFallbackClip(this.fallbackClipSeekSample);
    }
  }

  /**
   * Append streaming 24 kHz PCM samples to an active addressable clip.
   */
  appendClip(clipId: number, samples: Float32Array, isFinal = false, transfer = false): void {
    if (!this.initialized || !this.ctx) return;

    if (this.workletNode) {
      const payload =
        transfer && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength
          ? samples
          : samples.slice();
      this.workletNode.port.postMessage(
        {
          type: 'appendClip',
          clipId,
          samples: payload,
          final: isFinal,
        },
        [payload.buffer],
      );
      return;
    }

    if (clipId !== this.fallbackClipId) return;
    if (samples.length > 0) this.fallbackClipChunks.push(samples.slice());
    if (isFinal) {
      this.playFallbackClip(this.fallbackClipSeekSample);
    }
  }

  /**
   * Mark an active streaming clip as finalized (no more chunks coming).
   */
  finalizeClip(clipId: number): void {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'finalizeClip', clipId });
      return;
    }
    if (clipId === this.fallbackClipId && !this.fallbackClipSource) {
      this.playFallbackClip(this.fallbackClipSeekSample);
    }
  }

  /**
   * Equal-power crossfade seek within the currently loaded clip.
   */
  seekClip(clipId: number, sample: number, crossfadeMs = 18, rate?: number): void {
    if (!this.initialized || !this.ctx) return;
    if (this.workletNode) {
      this.workletNode.port.postMessage({
        type: 'seek',
        clipId,
        sample: Math.max(0, Math.round(sample)),
        crossfadeMs,
        ...(rate !== undefined ? { rate } : {}),
      });
      return;
    }
    if (clipId !== this.fallbackClipId) return;
    if (rate !== undefined) this.fallbackClipRate = rate;
    this.fallbackClipSeekSample = Math.max(0, Math.round(sample));
    if (this.fallbackClipChunks.length > 0) {
      this.playFallbackClip(this.fallbackClipSeekSample);
    }
  }

  /**
   * Smoothly adjust pitch-preserving WSOLA playback rate (`0.55..2.15`).
   */
  setPlaybackRate(rate: number): void {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'setRate', rate });
      return;
    }
    this.fallbackClipRate = Math.max(0.55, Math.min(2.15, rate));
    if (this.fallbackClipSource && this.ctx) {
      this.fallbackClipSource.playbackRate.setTargetAtTime(
        this.fallbackClipRate,
        this.ctx.currentTime,
        0.02,
      );
    }
  }

  /**
   * Stop addressable clip playback with a smooth cosine fade-out.
   */
  stopClip(fadeMs = 12): void {
    this.stopFallbackClip();
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'stopClip', fadeMs });
    }
  }

  private stopFallbackClip(): void {
    if (this.fallbackTimer !== null) {
      clearInterval(this.fallbackTimer);
      this.fallbackTimer = null;
    }
    if (this.fallbackClipSource) {
      this.fallbackClipSource.onended = null;
      try {
        this.fallbackClipSource.stop();
      } catch {
        // already stopped
      }
      this.fallbackClipSource = null;
      this.emitState({ playing: false, bufferedMs: 0 });
    }
  }

  private playFallbackClip(startSample: number): void {
    if (!this.ctx || !this.gainNode) return;
    this.stopFallbackClip();
    let total = 0;
    for (const c of this.fallbackClipChunks) total += c.length;
    if (total === 0) return;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of this.fallbackClipChunks) {
      merged.set(c, off);
      off += c.length;
    }
    const clamped = Math.max(0, Math.min(total - 1, startSample));
    const buf = this.ctx.createBuffer(1, total, SAMPLE_RATE);
    buf.getChannelData(0).set(merged);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = this.fallbackClipRate;
    src.connect(this.gainNode);

    const clipId = this.fallbackClipId;
    this.fallbackClipSource = src;
    this.fallbackClipSeekSample = clamped;
    this.fallbackClipStartCtxTime = this.ctx.currentTime;
    src.start(0, clamped / SAMPLE_RATE);
    this.emitState({ playing: true, bufferedMs: ((total - clamped) / SAMPLE_RATE) * 1000 });

    this.fallbackTimer = setInterval(() => {
      if (!this.ctx || !this.fallbackClipSource) return;
      const elapsed = this.ctx.currentTime - this.fallbackClipStartCtxTime;
      const sample = Math.min(
        total,
        Math.round(this.fallbackClipSeekSample + elapsed * SAMPLE_RATE * this.fallbackClipRate),
      );
      this.emitPosition({
        clipId,
        sample,
        rate: this.fallbackClipRate,
        playing: true,
      });
    }, 33);

    src.onended = () => {
      if (this.fallbackClipSource !== src) return;
      this.stopFallbackClip();
      this.emitClipEnded(clipId);
    };
  }

  // ---- Volume & Lifecycle ----

  setVolume(gain: number): void {
    this.volume = Math.max(0, Math.min(1, gain));
    if (this.gainNode && this.ctx && !this.muted) {
      this.gainNode.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.005);
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.gainNode && this.ctx) {
      this.gainNode.gain.setTargetAtTime(muted ? 0 : this.volume, this.ctx.currentTime, 0.005);
    }
  }

  /**
   * Consume an AsyncIterable or ReadableStream of `AudioChunk`s into the audio player.
   */
  async playStream(
    source: AsyncIterable<AudioChunk> | ReadableStream<AudioChunk>,
  ): Promise<void> {
    await this.unlock();
    if (typeof (source as ReadableStream<AudioChunk>).getReader === 'function') {
      const reader = (source as ReadableStream<AudioChunk>).getReader();
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          this.enqueue(value.pcm, value.sampleRate, true);
        }
      } finally {
        reader.releaseLock();
      }
      return;
    }
    for await (const chunk of source as AsyncIterable<AudioChunk>) {
      this.enqueue(chunk.pcm, chunk.sampleRate, true);
    }
  }

  async dispose(): Promise<void> {
    this.clear();
    if (this.workletNode) {
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.gainNode) {
      this.gainNode.disconnect();
      this.gainNode = null;
    }
    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
    if (this.ctx && !this.externalCtx) {
      await this.ctx.close();
    }
    this.ctx = null;
    this.initialized = false;
    this.initPromise = null;
  }
}
