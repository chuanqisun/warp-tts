// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Self-contained AudioWorkletProcessor with Ring Buffer, WSOLA Time-Scale, and Crossfade Seek

/**
 * Self-contained AudioWorkletProcessor loaded via a Blob URL so it works identically
 * in Vite dev, Vite production builds, and standalone ESM consumers with zero extra
 * asset path configuration.
 *
 * Dual-mode architecture:
 * 1. Ring-Buffer Mode (`push` / `clear`): 8-second lock-free FIFO with 4 ms click-free fade-out
 *    (100% backwards-compatible with duplex streaming).
 * 2. Addressable Scrub Clip Mode (`loadClip` / `appendClip` / `seek` / `setRate` / `stopClip`):
 *    - Streaming-capable addressable sentence buffer at 24 kHz
 *    - Real-time WSOLA (Waveform Similarity Overlap-Add) pitch-preserving playback rate (0.6x..2.1x)
 *      with mathematically bit-exact 1.0x COLA identity bypass (zero coloration, 0% correlation CPU)
 *    - 18 ms equal-power (cos/sin) dual-readhead crossfade on seek, clip switch, and stop
 *    - ~30 Hz exact source-sample playhead telemetry back to the main thread
 */
export const VELOX_WORKLET_NAME = 'velox-pcm-ring-processor';

export const VELOX_WORKLET_CODE = /* js */ `
class VeloxPcmRingProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.srcRate = opts.sourceSampleRate || 24000;
    this.step = this.srcRate / sampleRate;

    // ---- Mode 1: Streaming Ring Buffer (backwards-compatible) ----
    this.mode = 'ring';
    this.cap = this.srcRate * 8;
    this.ring = new Float32Array(this.cap);
    this.readPos = 0;
    this.writePos = 0;
    this.count = 0;
    this.frac = 0;
    this.lastSample = 0;
    this.fadeRemaining = 0;
    this.fadeTotal = Math.max(32, Math.round(sampleRate * 0.004));
    this.fadeStartVal = 0;
    this.isPlaying = false;

    // ---- Mode 2: Addressable Clip Timeline + WSOLA + Equal-Power Crossfade ----
    this.winSize = 640;  // 26.67 ms at 24 kHz
    this.hopSyn = 320;   // 13.33 ms (50% COLA overlap)
    this.maxLag = 128;   // +-5.33 ms pitch search range (~94 Hz..500 Hz)
    this.corrLen = 224;  // ~9.3 ms waveform similarity template
    this.hann = new Float32Array(this.winSize);
    for (let i = 0; i < this.winSize; i++) {
      this.hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / this.winSize));
    }

    this.clipId = 0;
    this.clipBuf = new Float32Array(this.srcRate * 4);
    this.clipWritten = 0;
    this.clipFinal = false;
    this.clipPlaying = false;
    this.waitingForBuffer = false;
    this.flushedTail = false;

    this.rate = 1.0;
    this.targetRate = 1.0;
    this.analysisPos = 0;
    this.prevSrcPos = -1;
    this.grainSrcStart = 0;
    this.olaOut = new Float32Array(this.hopSyn);
    this.olaPrevTail = new Float32Array(this.hopSyn);
    this.olaLen = 0;
    this.olaRead = 0;

    // 24 kHz -> native sampleRate linear interpolator state for clip mode
    this.clipFrac = 0;
    this.clipCurS = 0;
    this.clipNextS = 0;
    this.clipPrimed = false;

    // Equal-power dual-readhead crossfade buffer (24 kHz domain, up to 40 ms)
    this.maxXfade = Math.round(this.srcRate * 0.04);
    this.xfadeBuf = new Float32Array(this.maxXfade);
    this.xfadePos = 0;
    this.xfadeTotal = 0;
    this.xfadeActive = false;

    // Smooth 5 ms sine attack when entering from silence / buffer wait
    this.attackTotal = Math.max(32, Math.round(this.srcRate * 0.005));
    this.attackRemaining = 0;

    // Periodic ~30 Hz playhead reporting counter (in process() quanta)
    this.posReportEvery = Math.max(1, Math.round(sampleRate / (128 * 30)));
    this.posReportCounter = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      switch (msg.type) {
        case 'push':
          this.mode = 'ring';
          this.clipPlaying = false;
          if (msg.samples && msg.samples.length > 0) {
            this._enqueue(msg.samples);
          }
          break;
        case 'clear':
          this.mode = 'ring';
          this.clipPlaying = false;
          this.xfadeActive = false;
          if (this.isPlaying || Math.abs(this.lastSample) > 1e-4) {
            this.fadeStartVal = this.lastSample;
            this.fadeRemaining = this.fadeTotal;
          }
          this.readPos = 0;
          this.writePos = 0;
          this.count = 0;
          this.frac = 0;
          break;
        case 'loadClip':
          this._onLoadClip(msg);
          break;
        case 'appendClip':
          this._onAppendClip(msg);
          break;
        case 'finalizeClip':
          if (msg.clipId === this.clipId) {
            this.clipFinal = true;
          }
          break;
        case 'seek':
          this._onSeek(msg);
          break;
        case 'setRate':
          if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
            this.targetRate = Math.max(0.55, Math.min(2.15, msg.rate));
          }
          break;
        case 'stopClip':
          this._onStopClip(msg);
          break;
      }
    };
  }

  _enqueue(samples) {
    const n = samples.length;
    if (n >= this.cap) {
      const tail = samples.subarray(n - (this.cap - 1));
      this.ring.set(tail, 0);
      this.readPos = 0;
      this.writePos = tail.length;
      this.count = tail.length;
      this.frac = 0;
      return;
    }
    const free = this.cap - 1 - this.count;
    if (n > free) {
      const drop = n - free;
      this.readPos = (this.readPos + drop) % this.cap;
      this.count -= drop;
    }
    const first = Math.min(n, this.cap - this.writePos);
    this.ring.set(samples.subarray(0, first), this.writePos);
    if (first < n) {
      this.ring.set(samples.subarray(first), 0);
    }
    this.writePos = (this.writePos + n) % this.cap;
    this.count += n;
  }

  _ensureClipCapacity(needed) {
    if (needed <= this.clipBuf.length) return;
    let nextCap = Math.max(this.clipBuf.length, this.srcRate * 2);
    while (nextCap < needed) nextCap *= 2;
    const grown = new Float32Array(nextCap);
    if (this.clipWritten > 0) {
      grown.set(this.clipBuf.subarray(0, this.clipWritten), 0);
    }
    this.clipBuf = grown;
  }

  /**
   * Snapshot the natural acoustic continuation from the active clip playhead
   * so seeks / clip switches / stops crossfade smoothly with zero click or dip.
   */
  _snapshotCrossfadeTail(crossfadeMs) {
    if (!this.clipPlaying && !this.xfadeActive) return;
    const len = Math.max(
      48,
      Math.min(this.maxXfade, Math.round((this.srcRate * (crossfadeMs || 18)) / 1000)),
    );
    let filled = 0;

    if (this.clipPlaying && !this.waitingForBuffer && this.olaLen > 0) {
      // First drain remaining already-synthesized samples in olaOut
      for (let i = this.olaRead; i < this.olaLen && filled < len; i++) {
        this.xfadeBuf[filled++] = this.olaOut[i];
      }
      // Continue naturally from clipBuf right past the current grain
      const contStart = this.grainSrcStart + this.olaLen;
      for (let k = 0; filled < len; k++) {
        const idx = contStart + k;
        this.xfadeBuf[filled++] = idx < this.clipWritten ? this.clipBuf[idx] : 0;
      }
    } else if (this.xfadeActive && this.xfadePos < this.xfadeTotal) {
      // Already mid-crossfade: smoothly carry forward the remaining faded tail
      const rem = this.xfadeTotal - this.xfadePos;
      for (let i = 0; i < len; i++) {
        if (i < rem) {
          const oldT = (this.xfadePos + i) / this.xfadeTotal;
          this.xfadeBuf[i] = this.xfadeBuf[this.xfadePos + i] * Math.cos(oldT * 1.5707963268);
        } else {
          this.xfadeBuf[i] = 0;
        }
      }
      filled = len;
    } else {
      return;
    }

    // Check if the snapshot actually has audible energy
    let peak = 0;
    for (let i = 0; i < filled; i++) {
      const a = Math.abs(this.xfadeBuf[i]);
      if (a > peak) peak = a;
    }
    if (peak > 1e-4) {
      this.xfadePos = 0;
      this.xfadeTotal = filled;
      this.xfadeActive = true;
    }
  }

  _resetWsolaAt(samplePos, softAttack) {
    this.analysisPos = Math.max(0, samplePos);
    this.prevSrcPos = -1;
    this.grainSrcStart = Math.max(0, Math.round(samplePos));
    this.olaLen = 0;
    this.olaRead = 0;
    this.olaPrevTail.fill(0);
    this.flushedTail = false;
    this.waitingForBuffer = false;
    this.attackRemaining = softAttack && !this.xfadeActive ? this.attackTotal : 0;
  }

  _onLoadClip(msg) {
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 18;
    const wasPlaying = this.mode === 'clip' && (this.clipPlaying || this.xfadeActive);
    if (wasPlaying) {
      this._snapshotCrossfadeTail(crossfadeMs);
    }

    this.mode = 'clip';
    this.clipId = msg.clipId | 0;
    const expected = Math.max(
      this.srcRate,
      (msg.totalSamples | 0) || (msg.samples ? msg.samples.length : this.srcRate * 4),
    );
    if (msg.samples && msg.samples.length > 0) {
      this._ensureClipCapacity(msg.samples.length);
      this.clipBuf.set(msg.samples, 0);
      this.clipWritten = msg.samples.length;
      this.clipFinal = msg.final !== false;
    } else {
      this.clipWritten = 0;
      this._ensureClipCapacity(expected);
      this.clipFinal = Boolean(msg.final);
    }

    if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
      this.targetRate = Math.max(0.55, Math.min(2.15, msg.rate));
      this.rate = this.targetRate;
    }

    const seekSample = Math.max(0, msg.seekSample | 0);
    this.clipPlaying = true;
    this._resetWsolaAt(seekSample, !wasPlaying);
    if (!wasPlaying) {
      this.clipFrac = 0;
      this.clipCurS = 0;
      this.clipNextS = 0;
      this.clipPrimed = false;
    }
    this.posReportCounter = this.posReportEvery;
  }

  _onAppendClip(msg) {
    if (this.mode !== 'clip' || (msg.clipId | 0) !== this.clipId) return;
    const samples = msg.samples;
    if (samples && samples.length > 0) {
      this._ensureClipCapacity(this.clipWritten + samples.length);
      this.clipBuf.set(samples, this.clipWritten);
      this.clipWritten += samples.length;
    }
    if (msg.final) {
      this.clipFinal = true;
    }
  }

  _onSeek(msg) {
    if (this.mode !== 'clip' || (msg.clipId | 0) !== this.clipId) return;
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 18;
    const wasPlaying = this.clipPlaying || this.xfadeActive;
    if (wasPlaying) {
      this._snapshotCrossfadeTail(crossfadeMs);
    }
    if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
      this.targetRate = Math.max(0.55, Math.min(2.15, msg.rate));
      this.rate = this.targetRate;
    }
    const targetSample = Math.max(0, msg.sample | 0);
    this.clipPlaying = true;
    this._resetWsolaAt(targetSample, !wasPlaying);
    this.posReportCounter = this.posReportEvery;
  }

  _onStopClip(msg) {
    if (this.mode !== 'clip') return;
    const fadeMs = typeof msg.fadeMs === 'number' ? msg.fadeMs : 12;
    if (this.clipPlaying) {
      this._snapshotCrossfadeTail(fadeMs);
    }
    this.clipPlaying = false;
    this.waitingForBuffer = false;
  }

  _finishClip() {
    const finishedId = this.clipId;
    this.clipPlaying = false;
    this.waitingForBuffer = false;
    this.olaLen = 0;
    this.olaRead = 0;
    this.port.postMessage({
      type: 'clipEnded',
      clipId: finishedId,
      sample: this.clipWritten,
    });
  }

  _synthNextGrain() {
    if (!this.clipPlaying) return false;
    const W = this.winSize;
    const Hs = this.hopSyn;
    const buf = this.clipBuf;
    const written = this.clipWritten;

    // Smooth playback rate per 13.3 ms grain (~45 ms time constant)
    this.rate += (this.targetRate - this.rate) * 0.28;
    if (Math.abs(this.rate - this.targetRate) < 0.002) {
      this.rate = this.targetRate;
    }

    // First grain after loadClip or seek: emit immediately with 0 ms extra latency
    if (this.prevSrcPos < 0) {
      const start = Math.max(0, Math.round(this.analysisPos));
      if (!this.clipFinal && start + W > written) {
        this.waitingForBuffer = true;
        return false;
      }
      this.waitingForBuffer = false;
      if (start >= written && this.clipFinal) {
        this._finishClip();
        return false;
      }
      for (let i = 0; i < Hs; i++) {
        const idx = start + i;
        this.olaOut[i] = idx < written ? buf[idx] : 0;
        const tidx = start + Hs + i;
        this.olaPrevTail[i] = (tidx < written ? buf[tidx] : 0) * this.hann[Hs + i];
      }
      this.grainSrcStart = start;
      this.prevSrcPos = start;
      this.analysisPos = start + Hs * this.rate;
      this.olaLen = Hs;
      this.olaRead = 0;
      return true;
    }

    const target = Math.round(this.analysisPos);
    if (target >= written) {
      if (this.clipFinal) {
        if (!this.flushedTail) {
          this.flushedTail = true;
          for (let i = 0; i < Hs; i++) {
            this.olaOut[i] = this.olaPrevTail[i];
            this.olaPrevTail[i] = 0;
          }
          this.grainSrcStart = Math.min(written, this.prevSrcPos + Hs);
          this.olaLen = Hs;
          this.olaRead = 0;
          return true;
        }
        this._finishClip();
        return false;
      }
      this.waitingForBuffer = true;
      return false;
    }

    const naturalPos = this.prevSrcPos + Hs;
    const atUnityRate = Math.abs(this.rate - 1.0) < 0.008;
    const isIdentity = atUnityRate && Math.abs(target - naturalPos) <= 2;

    let bestPos = target;
    if (isIdentity) {
      bestPos = naturalPos;
      if (!this.clipFinal && bestPos + W > written) {
        this.waitingForBuffer = true;
        return false;
      }
    } else {
      const lag = this.maxLag;
      const corrLen = this.corrLen;
      if (!this.clipFinal && target + lag + W > written) {
        this.waitingForBuffer = true;
        return false;
      }
      const minCand = Math.max(0, target - lag);
      const maxCand = Math.min(written - W, target + lag);

      if (maxCand > minCand && naturalPos + corrLen <= written) {
        let bestScore = -1e30;
        let bestCand = Math.max(minCand, Math.min(maxCand, target));

        // Coarse normalized cross-correlation (stride 4 in lag & samples)
        for (let c = minCand; c <= maxCand; c += 4) {
          let dot = 0;
          let energy = 1e-9;
          for (let k = 0; k < corrLen; k += 4) {
            const ref = buf[naturalPos + k];
            const val = buf[c + k];
            dot += ref * val;
            energy += val * val;
          }
          const score = dot / Math.sqrt(energy);
          if (score > bestScore) {
            bestScore = score;
            bestCand = c;
          }
        }

        // Fine refinement (+-3 samples around best coarse match)
        const rMin = Math.max(minCand, bestCand - 3);
        const rMax = Math.min(maxCand, bestCand + 3);
        for (let c = rMin; c <= rMax; c++) {
          let dot = 0;
          let energy = 1e-9;
          for (let k = 0; k < corrLen; k += 2) {
            const ref = buf[naturalPos + k];
            const val = buf[c + k];
            dot += ref * val;
            energy += val * val;
          }
          const score = dot / Math.sqrt(energy);
          if (score > bestScore) {
            bestScore = score;
            bestCand = c;
          }
        }
        bestPos = bestCand;
      } else {
        bestPos = Math.max(0, Math.min(Math.max(0, written - 1), target));
      }
    }

    this.waitingForBuffer = false;
    for (let i = 0; i < Hs; i++) {
      const idx = bestPos + i;
      const s = idx < written ? buf[idx] : 0;
      this.olaOut[i] = this.olaPrevTail[i] + s * this.hann[i];
      const tidx = bestPos + Hs + i;
      const st = tidx < written ? buf[tidx] : 0;
      this.olaPrevTail[i] = st * this.hann[Hs + i];
    }

    this.grainSrcStart = bestPos;
    this.prevSrcPos = bestPos;
    if (atUnityRate) {
      // Lock cleanly into bit-exact 1.0x COLA identity on the next grain
      this.analysisPos = bestPos + Hs;
    } else {
      this.analysisPos += Hs * this.rate;
    }
    this.olaLen = Hs;
    this.olaRead = 0;
    return true;
  }

  /**
   * Pull one 24 kHz sample from the clip timeline with equal-power crossfade blending.
   * Returns null when idle / waiting with no active crossfade tail.
   */
  _pullClipSample24k() {
    let hasNew = false;
    let newS = 0;

    if (this.clipPlaying) {
      if (this.olaRead >= this.olaLen) {
        this._synthNextGrain();
      }
      if (this.olaRead < this.olaLen) {
        newS = this.olaOut[this.olaRead++];
        hasNew = true;
        if (this.attackRemaining > 0) {
          const a = 1 - this.attackRemaining / this.attackTotal;
          newS *= Math.sin(a * 1.5707963268);
          this.attackRemaining--;
        }
      }
    }

    if (this.xfadeActive) {
      const t = this.xfadePos / this.xfadeTotal;
      const oldS = this.xfadeBuf[this.xfadePos++];
      if (this.xfadePos >= this.xfadeTotal) {
        this.xfadeActive = false;
      }
      const gOut = Math.cos(t * 1.5707963268);
      if (hasNew) {
        const gIn = Math.sin(t * 1.5707963268);
        return oldS * gOut + newS * gIn;
      }
      // New clip is still streaming or we stopped: smooth cosine fade-out + prime soft attack
      if (this.clipPlaying) {
        this.attackRemaining = this.attackTotal;
      }
      return oldS * gOut;
    }

    return hasNew ? newS : null;
  }

  _processClip(ch0) {
    const frames = ch0.length;
    let anyAudio = false;

    for (let i = 0; i < frames; i++) {
      if (!this.clipPrimed) {
        const s0 = this._pullClipSample24k();
        if (s0 === null) {
          ch0[i] = 0;
          this.lastSample = 0;
          continue;
        }
        const s1 = this._pullClipSample24k();
        this.clipCurS = s0;
        this.clipNextS = s1 === null ? s0 : s1;
        this.clipFrac = 0;
        this.clipPrimed = true;
      }

      const out = this.clipCurS + (this.clipNextS - this.clipCurS) * this.clipFrac;
      ch0[i] = out;
      this.lastSample = out;
      anyAudio = true;

      this.clipFrac += this.step;
      while (this.clipFrac >= 1) {
        this.clipFrac -= 1;
        const nxt = this._pullClipSample24k();
        if (nxt === null) {
          this.clipCurS = this.clipNextS;
          this.clipNextS = 0;
          this.clipPrimed = false;
          this.clipFrac = 0;
          break;
        }
        this.clipCurS = this.clipNextS;
        this.clipNextS = nxt;
      }
    }

    // Periodic ~30 Hz exact playhead telemetry while active
    if (this.clipPlaying && !this.waitingForBuffer) {
      if (++this.posReportCounter >= this.posReportEvery) {
        this.posReportCounter = 0;
        const playhead = Math.min(this.clipWritten, this.grainSrcStart + this.olaRead);
        this.port.postMessage({
          type: 'position',
          clipId: this.clipId,
          sample: playhead,
          rate: this.rate,
          playing: true,
        });
      }
    }

    return anyAudio;
  }

  _processRing(ch0) {
    const frames = ch0.length;
    let anyAudio = false;
    for (let i = 0; i < frames; i++) {
      let sample = 0;
      if (this.fadeRemaining > 0) {
        this.fadeRemaining--;
        const gain = this.fadeRemaining / this.fadeTotal;
        sample = this.fadeStartVal * gain;
        anyAudio = true;
      } else if (this.count > 0) {
        const idx0 = this.readPos;
        const s0 = this.ring[idx0];
        const s1 = this.count > 1 ? this.ring[(idx0 + 1) % this.cap] : s0;
        sample = s0 + (s1 - s0) * this.frac;
        this.frac += this.step;
        const adv = this.frac | 0;
        if (adv > 0) {
          const take = adv < this.count ? adv : this.count;
          this.readPos = (this.readPos + take) % this.cap;
          this.count -= take;
          this.frac -= adv;
          if (this.count === 0) this.frac = 0;
        }
        anyAudio = true;
      }
      ch0[i] = sample;
      this.lastSample = sample;
    }
    return anyAudio;
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const ch0 = output[0];

    const anyAudio =
      this.mode === 'clip' ? this._processClip(ch0) : this._processRing(ch0);

    for (let c = 1; c < output.length; c++) {
      output[c].set(ch0);
    }

    if (anyAudio !== this.isPlaying) {
      this.isPlaying = anyAudio;
      const bufferedSamples =
        this.mode === 'clip'
          ? Math.max(0, this.clipWritten - (this.grainSrcStart + this.olaRead))
          : this.count;
      this.port.postMessage({
        type: 'state',
        playing: anyAudio,
        bufferedMs: (bufferedSamples / this.srcRate) * 1000,
      });
    }
    return true;
  }
}

registerProcessor('${VELOX_WORKLET_NAME}', VeloxPcmRingProcessor);
`;
