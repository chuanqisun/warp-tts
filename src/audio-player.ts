// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Browser Web Audio Streaming Player (AudioWorklet + Fallback)

import { SAMPLE_RATE, type AudioChunk } from './types.js';
import { VELOX_WORKLET_CODE, VELOX_WORKLET_NAME } from './worklet-processor.js';

export interface VeloxAudioPlayerOptions {
  /** Optional existing AudioContext to attach to. */
  audioContext?: AudioContext;
  /** Output gain (`0..1`, default `1`). */
  gain?: number;
  /** Callback invoked when playback transitions between playing and idle. */
  onStateChange?: (state: { playing: boolean; bufferedMs: number }) => void;
}

/**
 * Low-latency browser audio output sink for streaming 24 kHz Float32 PCM chunks.
 * Uses an `AudioWorkletNode` ring buffer with linear-interpolation resampling and
 * click-free 4 ms fade-out on `clear()`, falling back cleanly to scheduled
 * `AudioBufferSourceNode`s if `AudioWorklet` is unavailable.
 */
export class VeloxAudioPlayer {
  private ctx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private workletBlobUrl: string | null = null;
  private readonly externalCtx?: AudioContext;
  private readonly onStateChange?: (state: { playing: boolean; bufferedMs: number }) => void;
  private volume: number;
  private muted = false;
  private initialized = false;
  private initPromise: Promise<void> | null = null;

  // Fallback scheduled source tracking when AudioWorklet is unavailable
  private fallbackNextTime = 0;
  private readonly fallbackSources = new Set<AudioBufferSourceNode>();

  constructor(options: VeloxAudioPlayerOptions = {}) {
    this.externalCtx = options.audioContext;
    this.volume = options.gain ?? 1;
    this.onStateChange = options.onStateChange;
  }

  get sampleRate(): number {
    return this.ctx?.sampleRate ?? SAMPLE_RATE;
  }

  get isReady(): boolean {
    return this.initialized && this.ctx?.state === 'running';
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
        node.port.onmessage = (event: MessageEvent<{ type: string; playing: boolean; bufferedMs: number }>) => {
          if (event.data?.type === 'state') {
            this.onStateChange?.({
              playing: event.data.playing,
              bufferedMs: event.data.bufferedMs,
            });
          }
        };
        node.connect(gain);
        this.workletNode = node;
      } catch {
        // Fall back silently to AudioBufferSourceNode scheduler
        this.workletNode = null;
      }
    }

    this.initialized = true;
  }

  /**
   * Push a 24 kHz Float32 PCM buffer for immediate continuous playback.
   * Transfers the underlying ArrayBuffer when `transfer` is true (default).
   */
  enqueue(pcm: Float32Array, sampleRate = SAMPLE_RATE, transfer = false): void {
    if (!this.initialized || !this.ctx || !this.gainNode || pcm.length === 0) return;

    if (this.workletNode) {
      const payload = transfer && pcm.byteOffset === 0 && pcm.byteLength === pcm.buffer.byteLength
        ? pcm
        : pcm.slice();
      this.workletNode.port.postMessage(
        { type: 'push', samples: payload },
        [payload.buffer],
      );
      return;
    }

    // Fallback path: schedule seamless AudioBufferSourceNode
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
    this.onStateChange?.({ playing: true, bufferedMs: (this.fallbackNextTime - now) * 1000 });
    src.onended = () => {
      this.fallbackSources.delete(src);
      if (this.fallbackSources.size === 0) {
        this.onStateChange?.({ playing: false, bufferedMs: 0 });
      }
    };
  }

  /**
   * Flush all queued audio with a click-free 4 ms fade-out (ideal on cancel / hover jump).
   */
  clear(): void {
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
    this.onStateChange?.({ playing: false, bufferedMs: 0 });
  }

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
