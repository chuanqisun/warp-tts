// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Browser Web Audio Streaming, Clip & Continuous Document Timeline Player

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

export interface TimelinePosition {
  timelineId: number;
  sentenceIndex: number;
  localSample: number;
  /** Effective speed multiplier (negative during backward forward-grain warp). */
  rate: number;
  /** True during bounded-horizon high-speed warp (>2.5x or reverse). */
  warping: boolean;
  /** True while actively chasing a cursor target. */
  chasing: boolean;
  playing: boolean;
}

export interface LoadClipOptions {
  clipId: number;
  totalSamples?: number;
  samples?: Float32Array;
  final?: boolean;
  seekSample?: number;
  rate?: number;
  crossfadeMs?: number;
  transfer?: boolean;
}

export interface VeloxAudioPlayerOptions {
  audioContext?: AudioContext;
  gain?: number;
  onStateChange?: (state: { playing: boolean; bufferedMs: number }) => void;
  onClipPosition?: (pos: ClipPosition) => void;
  onClipEnded?: (clipId: number) => void;
  onTimelinePosition?: (pos: TimelinePosition) => void;
  onTimelineEnded?: (timelineId: number) => void;
  onTimelineNeedSentence?: (timelineId: number, sentenceIndex: number) => void;
}

type WorkletOutboundMessage =
  | { type: 'state'; playing: boolean; bufferedMs: number }
  | { type: 'position'; clipId: number; sample: number; rate: number; playing: boolean }
  | { type: 'clipEnded'; clipId: number; sample: number }
  | {
      type: 'timelinePosition';
      timelineId: number;
      sentenceIndex: number;
      localSample: number;
      rate: number;
      warping: boolean;
      chasing: boolean;
      playing: boolean;
    }
  | { type: 'timelineEnded'; timelineId: number }
  | { type: 'timelineNeedSentence'; timelineId: number; sentenceIndex: number };

/**
 * Low-latency browser audio output sink supporting:
 * - Ring-buffered duplex streaming (`enqueue` / `clear`)
 * - Single addressable clips (`loadClip` / `seekClip` / `setPlaybackRate`)
 * - Unified continuous document timeline (`resetTimeline` / `setTimelineSentence` / `setTimelineTarget`)
 *   with on-thread pitch-preserving WSOLA and bounded-horizon hyper-warp across any distance.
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
  private readonly tlPositionListeners = new Set<(pos: TimelinePosition) => void>();
  private readonly tlEndedListeners = new Set<(timelineId: number) => void>();
  private readonly tlNeedListeners = new Set<(timelineId: number, sentenceIndex: number) => void>();
  private volume: number;
  private muted = false;
  private initialized = false;
  private initPromise: Promise<void> | null = null;

  // Fallback state when AudioWorklet is unavailable
  private fallbackNextTime = 0;
  private readonly fallbackSources = new Set<AudioBufferSourceNode>();
  private fallbackClipId = 0;
  private fallbackClipChunks: Float32Array[] = [];
  private fallbackClipRate = 1.0;
  private fallbackClipSeekSample = 0;
  private fallbackClipStartCtxTime = 0;
  private fallbackClipSource: AudioBufferSourceNode | null = null;
  private fallbackTimer: ReturnType<typeof setInterval> | null = null;

  // Fallback document timeline cache when AudioWorklet is unavailable
  private fallbackTlId = 0;
  private fallbackTlBuffers: Array<Float32Array | null> = [];
  private fallbackTlRate = 1.0;
  private fallbackTlSent = -1;

  constructor(options: VeloxAudioPlayerOptions = {}) {
    this.externalCtx = options.audioContext;
    this.volume = options.gain ?? 1;
    if (options.onStateChange) this.stateListeners.add(options.onStateChange);
    if (options.onClipPosition) this.positionListeners.add(options.onClipPosition);
    if (options.onClipEnded) this.endedListeners.add(options.onClipEnded);
    if (options.onTimelinePosition) this.tlPositionListeners.add(options.onTimelinePosition);
    if (options.onTimelineEnded) this.tlEndedListeners.add(options.onTimelineEnded);
    if (options.onTimelineNeedSentence) this.tlNeedListeners.add(options.onTimelineNeedSentence);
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

  onTimelinePosition(listener: (pos: TimelinePosition) => void): () => void {
    this.tlPositionListeners.add(listener);
    return () => this.tlPositionListeners.delete(listener);
  }

  onTimelineEnded(listener: (timelineId: number) => void): () => void {
    this.tlEndedListeners.add(listener);
    return () => this.tlEndedListeners.delete(listener);
  }

  onTimelineNeedSentence(listener: (timelineId: number, sentenceIndex: number) => void): () => void {
    this.tlNeedListeners.add(listener);
    return () => this.tlNeedListeners.delete(listener);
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

  private emitTimelinePosition(pos: TimelinePosition): void {
    for (const cb of this.tlPositionListeners) cb(pos);
  }

  private emitTimelineEnded(timelineId: number): void {
    for (const cb of this.tlEndedListeners) cb(timelineId);
  }

  private emitTimelineNeedSentence(timelineId: number, sentenceIndex: number): void {
    for (const cb of this.tlNeedListeners) cb(timelineId, sentenceIndex);
  }

  /**
   * Initialize and resume the `AudioContext` (call synchronously inside a user pointer/touch gesture).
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

    // Trigger resume() synchronously inside the user gesture call stack BEFORE any async await
    // (required by iOS Safari / WebKit autoplay policy so the very first tap unlocks audio).
    const initialResume = ctx.state !== 'running' ? ctx.resume().catch(() => {}) : null;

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
            this.emitState({ playing: data.playing, bufferedMs: data.bufferedMs });
          } else if (data.type === 'position') {
            this.emitPosition({
              clipId: data.clipId,
              sample: data.sample,
              rate: data.rate,
              playing: data.playing,
            });
          } else if (data.type === 'clipEnded') {
            this.emitClipEnded(data.clipId);
          } else if (data.type === 'timelinePosition') {
            this.emitTimelinePosition({
              timelineId: data.timelineId,
              sentenceIndex: data.sentenceIndex,
              localSample: data.localSample,
              rate: data.rate,
              warping: data.warping,
              chasing: data.chasing,
              playing: data.playing,
            });
          } else if (data.type === 'timelineEnded') {
            this.emitTimelineEnded(data.timelineId);
          } else if (data.type === 'timelineNeedSentence') {
            this.emitTimelineNeedSentence(data.timelineId, data.sentenceIndex);
          }
        };
        node.connect(gain);
        this.workletNode = node;
      } catch {
        this.workletNode = null;
      }
    }

    if (initialResume) await initialResume;
    this.initialized = true;
  }

  // ---- Ring-Buffer Streaming API ----

  enqueue(pcm: Float32Array, sampleRate = SAMPLE_RATE, transfer = false): void {
    if (!this.initialized || !this.ctx || !this.gainNode || pcm.length === 0) return;

    if (this.workletNode) {
      const payload =
        transfer && pcm.byteOffset === 0 && pcm.byteLength === pcm.buffer.byteLength
          ? pcm
          : pcm.slice();
      this.workletNode.port.postMessage({ type: 'push', samples: payload }, [payload.buffer]);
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

  // ---- Single Addressable Clip API ----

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

    this.stopFallbackClip();
    this.fallbackClipId = options.clipId;
    this.fallbackClipChunks = options.samples ? [options.samples.slice()] : [];
    this.fallbackClipRate = options.rate ?? 1.0;
    this.fallbackClipSeekSample = options.seekSample ?? 0;
    if (options.final && this.fallbackClipChunks.length > 0) {
      this.playFallbackClip(this.fallbackClipSeekSample);
    }
  }

  appendClip(clipId: number, samples: Float32Array, isFinal = false, transfer = false): void {
    if (!this.initialized || !this.ctx) return;

    if (this.workletNode) {
      const payload =
        transfer && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength
          ? samples
          : samples.slice();
      this.workletNode.port.postMessage(
        { type: 'appendClip', clipId, samples: payload, final: isFinal },
        [payload.buffer],
      );
      return;
    }

    if (clipId !== this.fallbackClipId) return;
    if (samples.length > 0) this.fallbackClipChunks.push(samples.slice());
    if (isFinal) this.playFallbackClip(this.fallbackClipSeekSample);
  }

  finalizeClip(clipId: number): void {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'finalizeClip', clipId });
      return;
    }
    if (clipId === this.fallbackClipId && !this.fallbackClipSource) {
      this.playFallbackClip(this.fallbackClipSeekSample);
    }
  }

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

  setPlaybackRate(rate: number): void {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'setRate', rate });
      return;
    }
    this.fallbackClipRate = Math.max(0.45, Math.min(4.5, rate));
    if (this.fallbackClipSource && this.ctx) {
      this.fallbackClipSource.playbackRate.setTargetAtTime(
        this.fallbackClipRate,
        this.ctx.currentTime,
        0.02,
      );
    }
  }

  stopClip(fadeMs = 12): void {
    this.stopFallbackClip();
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'stopClip', fadeMs });
    }
  }

  // ---- Unified Continuous Document Timeline API ----

  resetTimeline(timelineId: number, sentenceCount: number, baseRate = 1.0, crossfadeMs = 16): void {
    this.fallbackTlId = timelineId;
    this.fallbackTlBuffers = new Array<Float32Array | null>(sentenceCount).fill(null);
    this.fallbackTlRate = baseRate;
    this.fallbackTlSent = -1;

    if (this.workletNode) {
      this.workletNode.port.postMessage({
        type: 'timelineReset',
        timelineId,
        sentenceCount,
        baseRate,
        crossfadeMs,
      });
      return;
    }
    this.stopFallbackClip();
  }

  setTimelineSentence(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    final = true,
    transfer = false,
  ): void {
    if (timelineId === this.fallbackTlId && sentenceIndex < this.fallbackTlBuffers.length) {
      this.fallbackTlBuffers[sentenceIndex] = samples;
    }
    if (!this.workletNode || samples.length === 0) return;

    const payload =
      transfer && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength
        ? samples
        : samples.slice();
    this.workletNode.port.postMessage(
      {
        type: 'timelineSentence',
        timelineId,
        sentenceIndex,
        samples: payload,
        final,
      },
      [payload.buffer],
    );
  }

  appendTimelineSentence(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    final = false,
    expectedSamples?: number,
    transfer = false,
  ): void {
    if (!this.workletNode) return;
    const payload =
      transfer && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength
        ? samples
        : samples.slice();
    this.workletNode.port.postMessage(
      {
        type: 'timelineAppend',
        timelineId,
        sentenceIndex,
        samples: payload,
        final,
        expectedSamples,
      },
      [payload.buffer],
    );
  }

  setTimelineTarget(
    timelineId: number,
    sentenceIndex: number,
    localSample: number,
    mode: 'glide' | 'snap' = 'glide',
    crossfadeMs = 16,
    baseRate?: number,
  ): void {
    if (!this.initialized || !this.ctx) return;

    if (this.workletNode) {
      this.workletNode.port.postMessage({
        type: 'timelineTarget',
        timelineId,
        sentenceIndex,
        localSample: Math.max(0, Math.round(localSample)),
        mode,
        crossfadeMs,
        ...(baseRate !== undefined ? { baseRate } : {}),
      });
      return;
    }

    // Fallback when AudioWorklet is unavailable
    if (timelineId !== this.fallbackTlId) return;
    if (baseRate !== undefined) this.fallbackTlRate = baseRate;
    const buf = this.fallbackTlBuffers[sentenceIndex];
    if (!buf) return;
    this.fallbackTlSent = sentenceIndex;
    this.playFallbackTimelineSentence(timelineId, sentenceIndex, buf, localSample);
  }

  setTimelineBaseRate(rate: number): void {
    this.fallbackTlRate = Math.max(0.45, Math.min(4.5, rate));
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'timelineSetBaseRate', rate });
      return;
    }
    if (this.fallbackClipSource && this.ctx) {
      this.fallbackClipSource.playbackRate.setTargetAtTime(
        this.fallbackTlRate,
        this.ctx.currentTime,
        0.02,
      );
    }
  }

  stopTimeline(fadeMs = 12): void {
    this.stopFallbackClip();
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'timelineStop', fadeMs });
    }
  }

  // ---- Fallback Helpers ----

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
      this.emitPosition({ clipId, sample, rate: this.fallbackClipRate, playing: true });
    }, 33);

    src.onended = () => {
      if (this.fallbackClipSource !== src) return;
      this.stopFallbackClip();
      this.emitClipEnded(clipId);
    };
  }

  private playFallbackTimelineSentence(
    timelineId: number,
    sentenceIndex: number,
    samples: Float32Array,
    startSample: number,
  ): void {
    if (!this.ctx || !this.gainNode || samples.length === 0) return;
    this.stopFallbackClip();
    const clamped = Math.max(0, Math.min(samples.length - 1, Math.round(startSample)));
    const buf = this.ctx.createBuffer(1, samples.length, SAMPLE_RATE);
    buf.getChannelData(0).set(samples);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = this.fallbackTlRate;
    src.connect(this.gainNode);

    this.fallbackClipSource = src;
    this.fallbackClipSeekSample = clamped;
    this.fallbackClipStartCtxTime = this.ctx.currentTime;
    src.start(0, clamped / SAMPLE_RATE);
    this.emitState({
      playing: true,
      bufferedMs: ((samples.length - clamped) / SAMPLE_RATE) * 1000,
    });

    this.fallbackTimer = setInterval(() => {
      if (!this.ctx || !this.fallbackClipSource) return;
      const elapsed = this.ctx.currentTime - this.fallbackClipStartCtxTime;
      const localSample = Math.min(
        samples.length,
        Math.round(this.fallbackClipSeekSample + elapsed * SAMPLE_RATE * this.fallbackTlRate),
      );
      this.emitTimelinePosition({
        timelineId,
        sentenceIndex,
        localSample,
        rate: this.fallbackTlRate,
        warping: false,
        chasing: false,
        playing: true,
      });
    }, 33);

    src.onended = () => {
      if (this.fallbackClipSource !== src) return;
      const next = this.fallbackTlSent + 1;
      if (next < this.fallbackTlBuffers.length && this.fallbackTlBuffers[next]) {
        this.fallbackTlSent = next;
        this.playFallbackTimelineSentence(timelineId, next, this.fallbackTlBuffers[next]!, 0);
      } else {
        this.stopFallbackClip();
        this.emitTimelineEnded(timelineId);
      }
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
