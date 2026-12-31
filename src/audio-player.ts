// SPDX-License-Identifier: Apache-2.0
// Subpath entry `warp-tts/player`: Pure Web Audio PCM Streaming & WSOLA Timeline Player
// Zero coupling to SpeechEngine, WASM, or TTS concepts.

import { PCM_WORKLET_CODE, PCM_WORKLET_NAME } from "./worklet-processor.js";

const DEFAULT_SOURCE_SAMPLE_RATE = 24000;
const DEFAULT_TARGET_BUFFER_MS = 250;

/** Mono Float32 PCM buffer or object carrying `{ pcm, sampleRate? }` (including `AudioChunk` & `SynthesizeResult`). */
export type PcmFrame = Float32Array | { pcm: Float32Array; sampleRate?: number };

/** Single PCM buffer or async/Web stream accepted by `AudioPlayer.play()`. */
export type AudioSource = PcmFrame | AsyncIterable<PcmFrame> | ReadableStream<PcmFrame>;

export interface PlayOptions {
  /**
   * Playback headroom (ms) before `play()` applies audio-clock pull backpressure on async/Web streams.
   * Pass `0` or `Infinity` to disable backpressure. Defaults to `250`.
   */
  targetBufferMs?: number;
}

export interface PlayerState {
  playing: boolean;
  bufferedMs: number;
}

export interface AudioPlayerOptions {
  /** Reuse an existing `AudioContext` (for example, your app's shared Web Audio graph). */
  audioContext?: AudioContext;
  /** Custom downstream `AudioNode` (defaults to `audioContext.destination`). */
  destination?: AudioNode;
  /** Source PCM sample rate in Hz. Defaults to `24000`. */
  sourceSampleRate?: number;
  /** Initial linear output gain (`0` to `1`). Defaults to `1`. */
  volume?: number;
  /** Listener invoked whenever playback transitions between playing and silent. */
  onStateChange?: (state: PlayerState) => void;
}

export interface TimelineOptions {
  /** Number of addressable segments on the continuous timeline. Defaults to `1`. */
  segments?: number;
  /** Initial WSOLA playback rate (`0.45` to `4.5`). Defaults to `1.0`. */
  rate?: number;
  /** Default equal-power crossfade duration (ms) on seeks or handoffs. Defaults to `16`. */
  crossfadeMs?: number;
}

export interface TimelinePosition {
  segmentIndex: number;
  sample: number;
  rate: number;
  warping: boolean;
  chasing: boolean;
  playing: boolean;
}

export interface SegmentWriteOptions {
  final?: boolean;
  transfer?: boolean;
}

export interface SegmentAppendOptions extends SegmentWriteOptions {
  expectedSamples?: number;
}

export interface SeekOptions {
  crossfadeMs?: number;
  rate?: number;
}

type WorkletOutboundMessage =
  | { type: "state"; playing: boolean; bufferedMs: number; seq?: number }
  | { type: "buffer"; bufferedMs: number; seq: number }
  | ({ type: "timelinePosition"; timelineId: number } & TimelinePosition)
  | { type: "timelineEnded"; timelineId: number }
  | { type: "timelineNeedSegment"; timelineId: number; segmentIndex: number };

function transferBuffer(samples: Float32Array, transfer: boolean): [Float32Array, Transferable[]] {
  const payload = transfer && samples.byteOffset === 0 && samples.byteLength === samples.buffer.byteLength ? samples : samples.slice();
  return [payload, [payload.buffer]];
}

function unwrapFrame(frame: PcmFrame, fallbackRate: number): { pcm: Float32Array; sampleRate: number } {
  return frame instanceof Float32Array ? { pcm: frame, sampleRate: fallbackRate } : { pcm: frame.pcm, sampleRate: frame.sampleRate ?? fallbackRate };
}

function waitWithTimeout(promise: Promise<unknown>, ms: number): Promise<void> {
  return new Promise<void>((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(done, ms);
    void promise.then(done, done);
  });
}

const clampRate = (rate: number): number => Math.max(0.45, Math.min(4.5, rate));

/** Scoped addressable multi-segment playback handle created by `AudioPlayer.createTimeline()`. */
export class AudioTimeline {
  private readonly player: AudioPlayer;
  private readonly id: number;
  private readonly defaultCrossfadeMs: number;
  private disposed = false;

  private readonly posListeners = new Set<(pos: TimelinePosition) => void>();
  private readonly endListeners = new Set<() => void>();
  private readonly needListeners = new Set<(segmentIndex: number) => void>();

  /** @internal */
  constructor(player: AudioPlayer, id: number, crossfadeMs: number) {
    this.player = player;
    this.id = id;
    this.defaultCrossfadeMs = crossfadeMs;
  }

  get active(): boolean {
    return !this.disposed && this.player._isActiveTimeline(this.id);
  }

  setSegment(index: number, pcm: Float32Array, options: SegmentWriteOptions = {}): void {
    if (!this.active || pcm.length === 0) return;
    this.player._writeSegment(this.id, index, pcm, options.final ?? true, options.transfer ?? false);
  }

  appendSegment(index: number, pcm: Float32Array, options: SegmentAppendOptions = {}): void {
    if (!this.active) return;
    this.player._appendSegment(this.id, index, pcm, options.final ?? false, options.transfer ?? false, options.expectedSamples);
  }

  seek(segmentIndex: number, sample: number, options: SeekOptions = {}): void {
    if (this.active) {
      this.player._target(this.id, segmentIndex, sample, "snap", options.crossfadeMs ?? this.defaultCrossfadeMs, options.rate);
    }
  }

  glideTo(segmentIndex: number, sample: number, options: SeekOptions = {}): void {
    if (this.active) {
      this.player._target(this.id, segmentIndex, sample, "glide", options.crossfadeMs ?? this.defaultCrossfadeMs, options.rate);
    }
  }

  setRate(rate: number): void {
    if (this.active) this.player._setTimelineRate(this.id, rate);
  }

  stop(fadeMs = 12): void {
    if (this.active) this.player._stopTimeline(this.id, fadeMs);
  }

  onPosition(listener: (pos: TimelinePosition) => void): () => void {
    this.posListeners.add(listener);
    return () => this.posListeners.delete(listener);
  }

  onEnded(listener: () => void): () => void {
    this.endListeners.add(listener);
    return () => this.endListeners.delete(listener);
  }

  onNeedSegment(listener: (segmentIndex: number) => void): () => void {
    this.needListeners.add(listener);
    return () => this.needListeners.delete(listener);
  }

  dispose(): void {
    if (this.disposed) return;
    if (this.active) this.player._stopTimeline(this.id, 12);
    this.disposed = true;
    this.posListeners.clear();
    this.endListeners.clear();
    this.needListeners.clear();
  }

  /** @internal */
  _emitPosition(pos: TimelinePosition): void {
    if (this.active) for (const cb of this.posListeners) cb(pos);
  }
  /** @internal */
  _emitEnded(): void {
    if (this.active) for (const cb of this.endListeners) cb();
  }
  /** @internal */
  _emitNeedSegment(segmentIndex: number): void {
    if (this.active) for (const cb of this.needListeners) cb(segmentIndex);
  }
}

/**
 * Pure Web Audio PCM output player supporting:
 * - Lossless, audio-clock backpressured streaming playback (`play`, `enqueue`, `stop`)
 * - Addressable multi-segment WSOLA & crossfade scrubbing (`createTimeline`)
 * - Custom Web Audio graph integration (`audioContext`, `destination`, `output`)
 */
export class AudioPlayer {
  readonly sourceSampleRate: number;

  private ctx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private workletBlobUrl: string | null = null;
  private readonly externalCtx?: AudioContext;
  private readonly customDestination?: AudioNode;
  private readonly stateListeners = new Set<(state: PlayerState) => void>();

  private _volume: number;
  private _muted = false;
  private initialized = false;
  private initPromise: Promise<void> | null = null;
  private initialResumePromise: Promise<void> | null = null;
  private iosWarmedUp = false;
  private playGeneration = 0;

  private pushSeq = 0;
  private queueBufferedMs = 0;
  private bufferWaitResolve: (() => void) | null = null;
  private bufferWaitTimer: ReturnType<typeof setTimeout> | null = null;

  private activeTimelineId = 0;
  private activeTimeline: AudioTimeline | null = null;

  // Fallback state when AudioWorklet is unavailable
  private fallbackNextTime = 0;
  private readonly fallbackSources = new Set<AudioBufferSourceNode>();
  private fallbackSegments: Array<Float32Array | null> = [];
  private fallbackSegmentFinal: boolean[] = [];
  private fallbackPendingSeek: { segmentIndex: number; sample: number } | null = null;
  private fallbackRate = 1.0;
  private fallbackSegIdx = -1;
  private fallbackSource: AudioBufferSourceNode | null = null;
  private fallbackTimer: ReturnType<typeof setInterval> | null = null;

  constructor(options: AudioPlayerOptions = {}) {
    this.externalCtx = options.audioContext;
    this.customDestination = options.destination;
    this.sourceSampleRate = options.sourceSampleRate ?? DEFAULT_SOURCE_SAMPLE_RATE;
    this._volume = Math.max(0, Math.min(1, options.volume ?? 1));
    if (options.onStateChange) this.stateListeners.add(options.onStateChange);
  }

  get context(): AudioContext | null {
    return this.ctx;
  }
  get output(): GainNode | null {
    return this.gainNode;
  }
  get sampleRate(): number {
    return this.ctx?.sampleRate ?? this.sourceSampleRate;
  }
  get isReady(): boolean {
    return this.initialized && this.ctx?.state === "running";
  }
  get hasWorklet(): boolean {
    return this.workletNode !== null;
  }
  get volume(): number {
    return this._volume;
  }
  get muted(): boolean {
    return this._muted;
  }

  onStateChange(listener: (state: PlayerState) => void): () => void {
    this.stateListeners.add(listener);
    return () => this.stateListeners.delete(listener);
  }

  /** Initialize the Web Audio graph and resume the `AudioContext` (call inside a user gesture). */
  async unlock(): Promise<void> {
    // Opt out of iOS 17+ "ambient" audio session so speech plays even when the hardware silent switch is on.
    try {
      const session = (globalThis.navigator as { audioSession?: { type: string } } | undefined)?.audioSession;
      if (session && session.type !== "playback") session.type = "playback";
    } catch {
      // Ignore unsupported or restricted audioSession
    }

    let resumePromise: Promise<void> | null = null;
    if (!this.initPromise) {
      this.initPromise = this.initAudio().catch((err) => {
        this.initPromise = null;
        throw err;
      });
      resumePromise = this.initialResumePromise;
    } else if (this.ctx && this.ctx.state !== "running") {
      // Invoke resume() synchronously inside this gesture call stack BEFORE awaiting initPromise (iOS/WebKit).
      resumePromise = this.resumeSync(this.ctx);
    }

    await this.initPromise;
    if (this.ctx && this.ctx.state !== "running") {
      await waitWithTimeout(resumePromise ?? this.resumeSync(this.ctx), 120);
    }
  }

  /**
   * Play a PCM buffer, `SynthesizeResult`, `AudioChunk`, `AsyncIterable`, or `ReadableStream`.
   * Applies audio-clock pull backpressure (`targetBufferMs`, default 250 ms) on async/Web streams.
   */
  async play(source: AudioSource, options: PlayOptions = {}): Promise<void> {
    const gen = ++this.playGeneration;
    this.wakeBufferWaiter();
    await this.unlock();
    if (gen !== this.playGeneration) return;

    if (source instanceof Float32Array || ("pcm" in source && source.pcm instanceof Float32Array)) {
      const { pcm, sampleRate } = unwrapFrame(source, this.sourceSampleRate);
      this.enqueue(pcm, { sampleRate });
      return;
    }

    const rawTarget = options.targetBufferMs ?? DEFAULT_TARGET_BUFFER_MS;
    const targetMs = rawTarget > 0 && Number.isFinite(rawTarget) ? rawTarget : 0;
    this.workletNode?.port.postMessage({ type: "setLowWater", lowWaterMs: targetMs });

    const feed = async (frame: PcmFrame): Promise<void> => {
      const { pcm, sampleRate } = unwrapFrame(frame, this.sourceSampleRate);
      if (pcm.length === 0) return;
      this.enqueue(pcm, { sampleRate, transfer: true });
      if (targetMs > 0 && gen === this.playGeneration) await this.waitForBufferRoom(gen, targetMs);
    };

    if (typeof (source as ReadableStream<PcmFrame>).getReader === "function") {
      const reader = (source as ReadableStream<PcmFrame>).getReader();
      try {
        while (gen === this.playGeneration) {
          const { value, done } = await reader.read();
          if (done || gen !== this.playGeneration) break;
          await feed(value);
        }
      } finally {
        reader.releaseLock();
      }
      return;
    }

    for await (const frame of source as AsyncIterable<PcmFrame>) {
      if (gen !== this.playGeneration) break;
      await feed(frame);
    }
  }

  /** Push a mono Float32 PCM buffer into the lossless FIFO streaming queue. */
  enqueue(pcm: Float32Array, options: { sampleRate?: number; transfer?: boolean } = {}): void {
    if (!this.initialized || !this.ctx || !this.gainNode || pcm.length === 0) return;

    const rate = options.sampleRate ?? this.sourceSampleRate;
    if (this.workletNode) {
      const seq = ++this.pushSeq;
      this.queueBufferedMs += (pcm.length / rate) * 1000;
      const [payload, xfer] = transferBuffer(pcm, options.transfer ?? false);
      this.workletNode.port.postMessage({ type: "push", samples: payload, seq }, xfer);
      return;
    }

    const buf = this.ctx.createBuffer(1, pcm.length, rate);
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
      if (this.fallbackSources.size === 0) this.emitState({ playing: false, bufferedMs: 0 });
    };
  }

  /** Fade out active playback cleanly and clear any queued stream or active timeline playback. */
  stop(fadeMs = 12): void {
    this.playGeneration++;
    this.queueBufferedMs = 0;
    this.wakeBufferWaiter();
    this.stopFallback(true);
    this.workletNode?.port.postMessage({ type: "clear", fadeMs });
  }

  /** Create a scoped addressable multi-segment timeline (superseding any previous timeline cleanly). */
  createTimeline(options: TimelineOptions = {}): AudioTimeline {
    this.playGeneration++;
    this.queueBufferedMs = 0;
    this.wakeBufferWaiter();
    const segments = Math.max(1, options.segments ?? 1);
    const rate = clampRate(options.rate ?? 1.0);
    const crossfadeMs = options.crossfadeMs ?? 16;

    const id = ++this.activeTimelineId;
    const timeline = new AudioTimeline(this, id, crossfadeMs);
    this.activeTimeline = timeline;
    this.fallbackSegments = new Array<Float32Array | null>(segments).fill(null);
    this.fallbackSegmentFinal = new Array<boolean>(segments).fill(false);
    this.fallbackPendingSeek = null;
    this.fallbackRate = rate;
    this.fallbackSegIdx = -1;

    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "timelineReset", timelineId: id, segments, rate, crossfadeMs });
    } else {
      this.stopFallback(false);
    }
    return timeline;
  }

  setVolume(gain: number): void {
    this._volume = Math.max(0, Math.min(1, gain));
    if (this.gainNode && this.ctx && !this._muted) {
      this.gainNode.gain.setTargetAtTime(this._volume, this.ctx.currentTime, 0.005);
    }
  }

  setMuted(muted: boolean): void {
    this._muted = muted;
    if (this.gainNode && this.ctx) {
      this.gainNode.gain.setTargetAtTime(muted ? 0 : this._volume, this.ctx.currentTime, 0.005);
    }
  }

  async dispose(): Promise<void> {
    this.stop(0);
    this.activeTimeline?.dispose();
    this.activeTimeline = null;
    this.activeTimelineId++;
    this.workletNode?.disconnect();
    this.workletNode = null;
    this.gainNode?.disconnect();
    this.gainNode = null;
    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
    if (this.ctx && !this.externalCtx) await this.ctx.close();
    this.ctx = null;
    this.initialized = false;
    this.initPromise = null;
    this.initialResumePromise = null;
    this.iosWarmedUp = false;
  }

  // ---- Internal bridge for AudioTimeline ----

  /** @internal */
  _isActiveTimeline(id: number): boolean {
    return id === this.activeTimelineId && this.activeTimeline !== null;
  }

  /** @internal */
  _post(msg: Record<string, unknown>, transfer?: Transferable[]): void {
    if (!this.workletNode) return;
    if (transfer) this.workletNode.port.postMessage(msg, transfer);
    else this.workletNode.port.postMessage(msg);
  }

  /** @internal */
  _writeSegment(id: number, index: number, pcm: Float32Array, final: boolean, transfer: boolean): void {
    if (index >= 0 && index < this.fallbackSegments.length) {
      this.fallbackSegments[index] = pcm;
      this.fallbackSegmentFinal[index] = final;
    }
    if (!this.workletNode) {
      if (final && this.fallbackPendingSeek?.segmentIndex === index && pcm.length > 0) {
        const { sample } = this.fallbackPendingSeek;
        this.fallbackPendingSeek = null;
        this.playFallbackSegment(index, pcm, sample);
      }
      return;
    }
    const [payload, xfer] = transferBuffer(pcm, transfer);
    this._post({ type: "timelineSegment", timelineId: id, segmentIndex: index, samples: payload, final }, xfer);
  }

  /** @internal */
  _appendSegment(id: number, index: number, pcm: Float32Array, final: boolean, transfer: boolean, expectedSamples?: number): void {
    if (!this.workletNode) {
      if (index < 0 || index >= this.fallbackSegments.length) return;
      if (pcm.length > 0) {
        const prev = this.fallbackSegments[index];
        if (!prev || prev.length === 0) {
          this.fallbackSegments[index] = pcm.slice();
        } else {
          const merged = new Float32Array(prev.length + pcm.length);
          merged.set(prev, 0);
          merged.set(pcm, prev.length);
          this.fallbackSegments[index] = merged;
        }
      }
      if (final) {
        this.fallbackSegmentFinal[index] = true;
        const full = this.fallbackSegments[index];
        if (this.fallbackPendingSeek?.segmentIndex === index && full && full.length > 0) {
          const { sample } = this.fallbackPendingSeek;
          this.fallbackPendingSeek = null;
          this.playFallbackSegment(index, full, sample);
        }
      }
      return;
    }
    const [payload, xfer] = transferBuffer(pcm, transfer);
    this._post(
      {
        type: "timelineAppend",
        timelineId: id,
        segmentIndex: index,
        samples: payload,
        final,
        expectedSamples,
      },
      xfer,
    );
  }

  /** @internal */
  _target(id: number, segmentIndex: number, sample: number, mode: "glide" | "snap", crossfadeMs: number, rate?: number): void {
    if (!this.initialized || !this.ctx) return;
    if (this.workletNode) {
      this._post({
        type: "timelineTarget",
        timelineId: id,
        segmentIndex,
        sample: Math.max(0, Math.round(sample)),
        mode,
        crossfadeMs,
        ...(rate !== undefined ? { rate } : {}),
      });
      return;
    }
    if (rate !== undefined) this.fallbackRate = clampRate(rate);
    const buf = this.fallbackSegments[segmentIndex];
    if (buf && this.fallbackSegmentFinal[segmentIndex]) {
      this.fallbackPendingSeek = null;
      this.playFallbackSegment(segmentIndex, buf, sample);
    } else {
      this.fallbackPendingSeek = { segmentIndex, sample: Math.max(0, Math.round(sample)) };
    }
  }

  /** @internal */
  _setTimelineRate(id: number, rate: number): void {
    this.fallbackRate = clampRate(rate);
    if (this.workletNode) this._post({ type: "timelineSetRate", timelineId: id, rate });
    else if (this.fallbackSource && this.ctx) {
      this.fallbackSource.playbackRate.setTargetAtTime(this.fallbackRate, this.ctx.currentTime, 0.02);
    }
  }

  /** @internal */
  _stopTimeline(id: number, fadeMs: number): void {
    this.fallbackPendingSeek = null;
    this.stopFallback(false);
    this._post({ type: "timelineStop", timelineId: id, fadeMs });
  }

  // ---- Audio Graph Initialization & Fallback ----

  private resumeSync(ctx: AudioContext): Promise<void> {
    if (ctx.state === "running") return Promise.resolve();
    // Warm up iOS/WebKit audio hardware synchronously inside the gesture stack once while suspended.
    if (!this.iosWarmedUp && typeof ctx.createBuffer === "function" && typeof ctx.createBufferSource === "function") {
      this.iosWarmedUp = true;
      try {
        const silent = ctx.createBuffer(1, 1, this.sourceSampleRate);
        const src = ctx.createBufferSource();
        src.buffer = silent;
        src.connect(this.gainNode ?? ctx.destination);
        src.start(0);
      } catch {
        // Ignore if context is closing or mocked
      }
    }
    return ctx.resume().catch(() => {});
  }

  private async initAudio(): Promise<void> {
    let ctx = this.externalCtx;
    if (!ctx) {
      const AudioCtx = globalThis.AudioContext ?? (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) throw new Error("Web Audio API (AudioContext) is not available in this environment.");
      ctx = new AudioCtx();
    }
    this.ctx = ctx;

    const gain = ctx.createGain();
    gain.gain.value = this._muted ? 0 : this._volume;
    gain.connect(this.customDestination ?? ctx.destination);
    this.gainNode = gain;

    // Trigger resume() synchronously inside the gesture call stack before any await (iOS/WebKit).
    // Do NOT await this promise inside initAudio(): on iOS Safari, resume() called during a non-activating
    // event (such as touchstart) stays pending forever and would deadlock subsequent unlock() calls.
    this.initialResumePromise = this.resumeSync(ctx);

    if (ctx.audioWorklet && typeof AudioWorkletNode === "function") {
      try {
        try {
          this.workletBlobUrl = URL.createObjectURL(new Blob([PCM_WORKLET_CODE], { type: "application/javascript" }));
          await ctx.audioWorklet.addModule(this.workletBlobUrl);
        } catch {
          // WebKit/iOS Safari can reject blob: URLs in AudioWorklet.addModule(); retry with a data: URI.
          if (this.workletBlobUrl) {
            URL.revokeObjectURL(this.workletBlobUrl);
            this.workletBlobUrl = null;
          }
          await ctx.audioWorklet.addModule(`data:text/javascript;charset=utf-8,${encodeURIComponent(PCM_WORKLET_CODE)}`);
        }
        const node = new AudioWorkletNode(ctx, PCM_WORKLET_NAME, {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          processorOptions: { sourceSampleRate: this.sourceSampleRate },
        });
        node.port.onmessage = ({ data: msg }: MessageEvent<WorkletOutboundMessage>) => {
          if (!msg || typeof msg !== "object") return;
          if (msg.type === "buffer") {
            if (msg.seq === this.pushSeq) {
              this.queueBufferedMs = msg.bufferedMs;
              this.wakeBufferWaiter();
            }
          } else if (msg.type === "state") {
            if (msg.seq === this.pushSeq) {
              this.queueBufferedMs = msg.bufferedMs;
              if (!msg.playing) this.wakeBufferWaiter();
            }
            this.emitState({ playing: msg.playing, bufferedMs: msg.bufferedMs });
          } else if (msg.timelineId === this.activeTimelineId) {
            if (msg.type === "timelinePosition") this.activeTimeline?._emitPosition(msg);
            else if (msg.type === "timelineEnded") this.activeTimeline?._emitEnded();
            else if (msg.type === "timelineNeedSegment") this.activeTimeline?._emitNeedSegment(msg.segmentIndex);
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

  private emitState(state: PlayerState): void {
    for (const cb of this.stateListeners) cb(state);
  }

  private wakeBufferWaiter(): void {
    if (this.bufferWaitTimer !== null) {
      clearTimeout(this.bufferWaitTimer);
      this.bufferWaitTimer = null;
    }
    const r = this.bufferWaitResolve;
    this.bufferWaitResolve = null;
    r?.();
  }

  private waitForBufferRoom(gen: number, targetMs: number): Promise<void> {
    if (gen !== this.playGeneration) return Promise.resolve();
    if (this.workletNode) {
      return this.queueBufferedMs < targetMs
        ? Promise.resolve()
        : new Promise<void>((r) => {
            this.bufferWaitResolve = r;
          });
    }
    const bufferedMs = this.ctx ? Math.max(0, (this.fallbackNextTime - this.ctx.currentTime) * 1000) : 0;
    if (bufferedMs < targetMs) return Promise.resolve();
    return new Promise<void>((resolve) => {
      this.bufferWaitResolve = resolve;
      this.bufferWaitTimer = setTimeout(() => {
        this.bufferWaitTimer = null;
        if (this.bufferWaitResolve === resolve) {
          this.bufferWaitResolve = null;
          resolve();
        }
      }, bufferedMs - targetMs);
    });
  }

  private stopFallback(includeStream: boolean): void {
    if (this.fallbackTimer !== null) {
      clearInterval(this.fallbackTimer);
      this.fallbackTimer = null;
    }
    if (this.fallbackSource) {
      this.fallbackSource.onended = null;
      try {
        this.fallbackSource.stop();
      } catch {
        // already stopped
      }
      this.fallbackSource = null;
      this.emitState({ playing: false, bufferedMs: 0 });
    }
    if (includeStream) {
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
  }

  private playFallbackSegment(segmentIndex: number, samples: Float32Array, startSample: number): void {
    if (!this.ctx || !this.gainNode || samples.length === 0) return;
    this.stopFallback(false);
    const clamped = Math.max(0, Math.min(samples.length - 1, Math.round(startSample)));
    const buf = this.ctx.createBuffer(1, samples.length, this.sourceSampleRate);
    buf.getChannelData(0).set(samples);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = this.fallbackRate;
    src.connect(this.gainNode);

    const startCtxTime = this.ctx.currentTime;
    this.fallbackSegIdx = segmentIndex;
    this.fallbackSource = src;
    src.start(0, clamped / this.sourceSampleRate);
    this.emitState({ playing: true, bufferedMs: ((samples.length - clamped) / this.sourceSampleRate) * 1000 });

    this.fallbackTimer = setInterval(() => {
      if (!this.ctx || !this.fallbackSource) return;
      const sample = Math.min(samples.length, Math.round(clamped + (this.ctx.currentTime - startCtxTime) * this.sourceSampleRate * this.fallbackRate));
      this.activeTimeline?._emitPosition({
        segmentIndex: this.fallbackSegIdx,
        sample,
        rate: this.fallbackRate,
        warping: false,
        chasing: false,
        playing: true,
      });
    }, 33);

    src.onended = () => {
      if (this.fallbackSource !== src) return;
      this.stopFallback(false);
      const next = this.fallbackSegIdx + 1;
      const nextBuf = next < this.fallbackSegments.length ? this.fallbackSegments[next] : null;
      if (nextBuf) this.playFallbackSegment(next, nextBuf, 0);
      else this.activeTimeline?._emitEnded();
    };
  }
}
