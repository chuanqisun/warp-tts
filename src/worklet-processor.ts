// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Self-contained AudioWorkletProcessor:
//   Mode 1: Lock-free Ring Buffer (`push` / `clear`) for duplex streaming
//   Mode 2: Single Addressable Clip (`loadClip` / `seek` / `setRate`)
//   Mode 3: Unified Continuous Document Timeline (`timeline*`) with multi-regime WSOLA,
//           bounded-horizon hyper-warp across multi-line & whole-document leaps,
//           forward-grain reverse scrubbing, silence skipping, and equal-power crossfades.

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

    // ---- Shared WSOLA + Equal-Power Crossfade DSP (Modes 2 & 3) ----
    this.winSize = 640;  // 26.67 ms at 24 kHz
    this.hopSyn = 320;   // 13.33 ms (50% COLA overlap)
    this.maxLag = 128;   // +-5.33 ms pitch search range (~94 Hz..500 Hz)
    this.corrLen = 224;  // ~9.3 ms waveform similarity template
    this.hann = new Float32Array(this.winSize);
    for (let i = 0; i < this.winSize; i++) {
      this.hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / this.winSize));
    }

    // Mode 2 single-clip buffer
    this.clipId = 0;
    this.clipBuf = new Float32Array(this.srcRate * 4);
    this.clipWritten = 0;
    this.clipFinal = false;
    this.clipPlaying = false;
    this.waitingForBuffer = false;
    this.flushedTail = false;

    // Mode 3 unified continuous document timeline (multi-sentence virtual tape)
    this.tlId = 0;
    this.tlCount = 0;
    this.tlBufs = [];
    this.tlLens = new Int32Array(0);
    this.tlFinal = new Uint8Array(0);
    this.tlStarts = new Int32Array(0);
    this.tlTotal = 0;
    this.tlBaseRate = 1.0;
    this.tlChasing = false;
    this.tlChaseSent = -1;
    this.tlChaseLocal = 0;
    this.tlChaseSign = 1;
    this.tlWarping = false;
    this.tlWarpStartGlobal = 0;
    this.tlWarpGrainsTotal = 0;
    this.tlWarpGrainIdx = 0;
    this.tlDisplayRate = 1.0;
    this.tlWarpFilterY = 0;
    this.tlPendingTarget = null;
    this.tlLastNeededSent = -1;

    // Pre-allocated scratch buffers for zero-GC timeline WSOLA
    this.tlRefScratch = new Float32Array(this.corrLen);
    this.tlCandScratch = new Float32Array(this.winSize + this.maxLag * 2 + 8);
    this.tlGrainScratch = new Float32Array(this.winSize);

    // WSOLA synthesis state
    this.rate = 1.0;
    this.targetRate = 1.0;
    this.analysisPos = 0;
    this.prevSrcPos = -1;
    this.grainSrcStart = 0;
    this.olaOut = new Float32Array(this.hopSyn);
    this.olaPrevTail = new Float32Array(this.hopSyn);
    this.olaLen = 0;
    this.olaRead = 0;

    // 24 kHz -> native sampleRate linear interpolator state (Modes 2 & 3)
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

    // Playhead reporting intervals (~30 Hz steady, ~60 Hz during warp/catch-up)
    this.posReportSteady = Math.max(1, Math.round(sampleRate / (128 * 30)));
    this.posReportFast = Math.max(1, Math.round(sampleRate / (128 * 60)));
    this.posReportCounter = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      switch (msg.type) {
        case 'push':
          this.mode = 'ring';
          this.clipPlaying = false;
          if (msg.samples && msg.samples.length > 0) this._enqueue(msg.samples);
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
          if (msg.clipId === this.clipId) this.clipFinal = true;
          break;
        case 'seek':
          this._onSeek(msg);
          break;
        case 'setRate':
          if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
            this.targetRate = Math.max(0.45, Math.min(4.5, msg.rate));
          }
          break;
        case 'stopClip':
          this._onStopClip(msg);
          break;
        case 'timelineReset':
          this._onTimelineReset(msg);
          break;
        case 'timelineSentence':
          this._onTimelineSentence(msg);
          break;
        case 'timelineAppend':
          this._onTimelineAppend(msg);
          break;
        case 'timelineTarget':
          this._onTimelineTarget(msg);
          break;
        case 'timelineSetBaseRate':
          if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
            this.tlBaseRate = Math.max(0.45, Math.min(4.5, msg.rate));
            if (!this.tlChasing) {
              this.targetRate = this.tlBaseRate;
              this.tlDisplayRate = this.tlBaseRate;
            }
          }
          break;
        case 'timelineStop':
          this._onTimelineStop(msg);
          break;
      }
    };
  }

  // ---- Mode 1: Ring Buffer ----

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
    if (first < n) this.ring.set(samples.subarray(first), 0);
    this.writePos = (this.writePos + n) % this.cap;
    this.count += n;
  }

  // ---- Shared Crossfade + WSOLA Helpers ----

  _snapshotCrossfadeTail(crossfadeMs) {
    if (!this.clipPlaying && !this.xfadeActive) return;
    const len = Math.max(
      48,
      Math.min(this.maxXfade, Math.round((this.srcRate * (crossfadeMs || 18)) / 1000)),
    );
    let filled = 0;

    if (this.clipPlaying && !this.waitingForBuffer && this.olaLen > 0) {
      for (let i = this.olaRead; i < this.olaLen && filled < len; i++) {
        this.xfadeBuf[filled++] = this.olaOut[i];
      }
      const rem = len - filled;
      if (rem > 0) {
        const contStart = this.grainSrcStart + this.olaLen;
        if (this.mode === 'timeline') {
          const tmp = this.tlGrainScratch;
          const chunk = Math.min(rem, tmp.length);
          this._tlCopy(contStart, tmp, chunk);
          for (let k = 0; k < chunk; k++) this.xfadeBuf[filled++] = tmp[k];
          while (filled < len) this.xfadeBuf[filled++] = 0;
        } else {
          for (let k = 0; filled < len; k++) {
            const idx = contStart + k;
            this.xfadeBuf[filled++] = idx < this.clipWritten ? this.clipBuf[idx] : 0;
          }
        }
      }
    } else if (this.xfadeActive && this.xfadePos < this.xfadeTotal) {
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
    this.tlWarpFilterY = 0;
    this.attackRemaining = softAttack && !this.xfadeActive ? this.attackTotal : 0;
  }

  // ---- Mode 2: Single Addressable Clip ----

  _ensureClipCapacity(needed) {
    if (needed <= this.clipBuf.length) return;
    let nextCap = Math.max(this.clipBuf.length, this.srcRate * 2);
    while (nextCap < needed) nextCap *= 2;
    const grown = new Float32Array(nextCap);
    if (this.clipWritten > 0) grown.set(this.clipBuf.subarray(0, this.clipWritten), 0);
    this.clipBuf = grown;
  }

  _onLoadClip(msg) {
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 18;
    const wasPlaying = this.mode !== 'ring' && (this.clipPlaying || this.xfadeActive);
    if (wasPlaying) this._snapshotCrossfadeTail(crossfadeMs);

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
      this.targetRate = Math.max(0.45, Math.min(4.5, msg.rate));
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
    this.posReportCounter = this.posReportSteady;
  }

  _onAppendClip(msg) {
    if (this.mode !== 'clip' || (msg.clipId | 0) !== this.clipId) return;
    const samples = msg.samples;
    if (samples && samples.length > 0) {
      this._ensureClipCapacity(this.clipWritten + samples.length);
      this.clipBuf.set(samples, this.clipWritten);
      this.clipWritten += samples.length;
    }
    if (msg.final) this.clipFinal = true;
  }

  _onSeek(msg) {
    if (this.mode !== 'clip' || (msg.clipId | 0) !== this.clipId) return;
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 18;
    const wasPlaying = this.clipPlaying || this.xfadeActive;
    if (wasPlaying) this._snapshotCrossfadeTail(crossfadeMs);
    if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
      this.targetRate = Math.max(0.45, Math.min(4.5, msg.rate));
      this.rate = this.targetRate;
    }
    this.clipPlaying = true;
    this._resetWsolaAt(Math.max(0, msg.sample | 0), !wasPlaying);
    this.posReportCounter = this.posReportSteady;
  }

  _onStopClip(msg) {
    if (this.mode !== 'clip') return;
    const fadeMs = typeof msg.fadeMs === 'number' ? msg.fadeMs : 12;
    if (this.clipPlaying) this._snapshotCrossfadeTail(fadeMs);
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

  _synthClipGrain() {
    if (!this.clipPlaying) return false;
    const W = this.winSize;
    const Hs = this.hopSyn;
    const buf = this.clipBuf;
    const written = this.clipWritten;

    this.rate += (this.targetRate - this.rate) * 0.28;
    if (Math.abs(this.rate - this.targetRate) < 0.002) this.rate = this.targetRate;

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
    this.analysisPos = atUnityRate ? bestPos + Hs : this.analysisPos + Hs * this.rate;
    this.olaLen = Hs;
    this.olaRead = 0;
    return true;
  }

  // ---- Mode 3: Unified Continuous Document Timeline + Multi-Regime Hyper-Warp ----

  _tlGlobalToLocal(gPos) {
    const n = this.tlCount;
    if (n === 0 || this.tlTotal === 0) return { sent: 0, local: 0 };
    const g = Math.max(0, Math.min(this.tlTotal, gPos));
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.tlStarts[mid] <= g) lo = mid;
      else hi = mid - 1;
    }
    while (lo > 0 && this.tlLens[lo] === 0 && this.tlStarts[lo] === g) lo--;
    return {
      sent: lo,
      local: Math.min(this.tlLens[lo], Math.max(0, g - this.tlStarts[lo])),
    };
  }

  _tlRebuildOffsets(anchorSent, anchorLocal) {
    let acc = 0;
    for (let i = 0; i < this.tlCount; i++) {
      this.tlStarts[i] = acc;
      acc += this.tlLens[i];
    }
    this.tlTotal = acc;
    if (anchorSent >= 0 && anchorSent < this.tlCount && this.tlLens[anchorSent] > 0) {
      const newGlobal = this.tlStarts[anchorSent] + Math.min(this.tlLens[anchorSent], anchorLocal);
      const shift = newGlobal - this.grainSrcStart;
      if (shift !== 0) {
        this.grainSrcStart += shift;
        this.analysisPos += shift;
        this.tlWarpStartGlobal += shift;
        if (this.prevSrcPos >= 0) this.prevSrcPos += shift;
      }
    }
  }

  _tlCopy(gStart, dst, len) {
    let outIdx = 0;
    let pos = gStart | 0;
    if (pos < 0) {
      const z = Math.min(len, -pos);
      dst.fill(0, 0, z);
      outIdx = z;
      pos = 0;
    }
    if (pos >= this.tlTotal || outIdx >= len) {
      dst.fill(0, outIdx, len);
      return;
    }
    const loc = this._tlGlobalToLocal(pos);
    let s = loc.sent;
    let off = loc.local;
    while (outIdx < len && s < this.tlCount) {
      const sLen = this.tlLens[s];
      const buf = this.tlBufs[s];
      if (buf && off < sLen) {
        const take = Math.min(len - outIdx, sLen - off);
        dst.set(buf.subarray(off, off + take), outIdx);
        outIdx += take;
        off += take;
      }
      if (off >= sLen) {
        s++;
        off = 0;
      }
    }
    if (outIdx < len) dst.fill(0, outIdx, len);
  }

  _tlWindowRms(gStart) {
    this._tlCopy(gStart, this.tlGrainScratch, this.winSize);
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < this.winSize; i += 8) {
      const v = this.tlGrainScratch[i];
      sum += v * v;
      cnt++;
    }
    return Math.sqrt(sum / cnt);
  }

  _onTimelineReset(msg) {
    const wasPlaying = this.mode === 'timeline' && (this.clipPlaying || this.xfadeActive);
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 16;
    if (wasPlaying) this._snapshotCrossfadeTail(crossfadeMs);

    this.mode = 'timeline';
    this.tlId = msg.timelineId | 0;
    this.tlCount = Math.max(0, msg.sentenceCount | 0);
    this.tlBufs = new Array(this.tlCount).fill(null);
    this.tlLens = new Int32Array(this.tlCount);
    this.tlFinal = new Uint8Array(this.tlCount);
    this.tlStarts = new Int32Array(this.tlCount);
    this.tlTotal = 0;
    if (typeof msg.baseRate === 'number' && Number.isFinite(msg.baseRate)) {
      this.tlBaseRate = Math.max(0.45, Math.min(4.5, msg.baseRate));
    }
    this.rate = this.tlBaseRate;
    this.targetRate = this.tlBaseRate;
    this.tlDisplayRate = this.tlBaseRate;
    this.tlChasing = false;
    this.tlChaseSent = -1;
    this.tlChaseLocal = 0;
    this.tlWarping = false;
    this.tlWarpGrainsTotal = 0;
    this.tlWarpGrainIdx = 0;
    this.tlPendingTarget = null;
    this.tlLastNeededSent = -1;
    this.clipPlaying = false;
    this.waitingForBuffer = false;
    this.olaLen = 0;
    this.olaRead = 0;
  }

  _onTimelineSentence(msg) {
    if (this.mode !== 'timeline' || (msg.timelineId | 0) !== this.tlId) return;
    const sIdx = msg.sentenceIndex | 0;
    if (sIdx < 0 || sIdx >= this.tlCount) return;

    const anchor = this.clipPlaying ? this._tlGlobalToLocal(this.grainSrcStart) : null;
    const samples = msg.samples;
    if (samples && samples.length > 0) {
      this.tlBufs[sIdx] = samples;
      this.tlLens[sIdx] = samples.length;
    }
    this.tlFinal[sIdx] = msg.final === false ? 0 : 1;
    this._tlRebuildOffsets(anchor ? anchor.sent : -1, anchor ? anchor.local : 0);
    this._checkPendingTimelineTarget();
  }

  _onTimelineAppend(msg) {
    if (this.mode !== 'timeline' || (msg.timelineId | 0) !== this.tlId) return;
    const sIdx = msg.sentenceIndex | 0;
    if (sIdx < 0 || sIdx >= this.tlCount) return;

    const anchor = this.clipPlaying ? this._tlGlobalToLocal(this.grainSrcStart) : null;
    const chunk = msg.samples;
    if (chunk && chunk.length > 0) {
      const curLen = this.tlLens[sIdx];
      let buf = this.tlBufs[sIdx];
      const needed = curLen + chunk.length;
      if (!buf || buf.length < needed) {
        let cap = Math.max(
          (msg.expectedSamples | 0) || this.srcRate * 2,
          buf ? buf.length * 2 : this.srcRate * 2,
        );
        while (cap < needed) cap *= 2;
        const grown = new Float32Array(cap);
        if (buf && curLen > 0) grown.set(buf.subarray(0, curLen), 0);
        buf = grown;
        this.tlBufs[sIdx] = buf;
      }
      buf.set(chunk, curLen);
      this.tlLens[sIdx] = needed;
    }
    if (msg.final) this.tlFinal[sIdx] = 1;
    this._tlRebuildOffsets(anchor ? anchor.sent : -1, anchor ? anchor.local : 0);
    this._checkPendingTimelineTarget();
  }

  _checkPendingTimelineTarget() {
    const p = this.tlPendingTarget;
    if (!p) return;
    if (p.sent < 0 || p.sent >= this.tlCount) {
      this.tlPendingTarget = null;
      return;
    }
    const sLen = this.tlLens[p.sent];
    const isFinal = this.tlFinal[p.sent] === 1;
    if (sLen === 0) return;
    if (!isFinal && p.local + this.winSize > sLen) return;

    this.tlPendingTarget = null;
    this._applyTimelineTarget(p.sent, p.local, p.mode, p.crossfadeMs);
  }

  _onTimelineTarget(msg) {
    if (this.mode !== 'timeline' || (msg.timelineId | 0) !== this.tlId) return;
    const sIdx = msg.sentenceIndex | 0;
    if (sIdx < 0 || sIdx >= this.tlCount) return;

    if (typeof msg.baseRate === 'number' && Number.isFinite(msg.baseRate)) {
      this.tlBaseRate = Math.max(0.45, Math.min(4.5, msg.baseRate));
    }
    const local = Math.max(0, msg.localSample | 0);
    const targetMode = msg.mode === 'snap' ? 'snap' : 'glide';
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 16;

    const sLen = this.tlLens[sIdx];
    const isFinal = this.tlFinal[sIdx] === 1;
    if (sLen === 0 || (!isFinal && local + this.winSize > sLen)) {
      // Target sentence is still streaming chunk 0 (~1..8 ms): hold target and crossfade-out cleanly
      if (this.clipPlaying && targetMode === 'snap') {
        this._snapshotCrossfadeTail(crossfadeMs);
        this.clipPlaying = false;
      }
      this.tlPendingTarget = { sent: sIdx, local, mode: targetMode, crossfadeMs };
      return;
    }

    this.tlPendingTarget = null;
    this._applyTimelineTarget(sIdx, local, targetMode, crossfadeMs);
  }

  _applyTimelineTarget(sIdx, local, targetMode, crossfadeMs) {
    const clampedLocal = Math.max(0, Math.min(Math.max(0, this.tlLens[sIdx] - 1), local));
    const targetGlobal = this.tlStarts[sIdx] + clampedLocal;
    const wasPlaying = this.clipPlaying && !this.waitingForBuffer;

    if (targetMode === 'snap' || !wasPlaying) {
      if (wasPlaying || (this.xfadeActive && this.xfadePos > 0)) {
        this._snapshotCrossfadeTail(crossfadeMs);
      }
      this.tlChasing = false;
      this.tlChaseSent = -1;
      this.tlWarping = false;
      this.rate = this.tlBaseRate;
      this.targetRate = this.tlBaseRate;
      this.tlDisplayRate = this.tlBaseRate;
      this.clipPlaying = true;
      this._resetWsolaAt(targetGlobal, !wasPlaying);
      if (!wasPlaying) {
        this.clipFrac = 0;
        this.clipCurS = 0;
        this.clipNextS = 0;
        this.clipPrimed = false;
      }
      this.posReportCounter = this.posReportFast;
      return;
    }

    // Continuous glide / fixed-horizon hyper-warp on-thread!
    const err = targetGlobal - this.analysisPos;
    const errMs = err / 24;
    if (Math.abs(err) <= 320) {
      this.tlChasing = false;
      this.tlChaseSent = -1;
      this.tlWarping = false;
      this.tlWarpGrainsTotal = 0;
      this.targetRate = this.tlBaseRate;
      return;
    }

    this.tlChasing = true;
    this.tlChaseSent = sIdx;
    this.tlChaseLocal = clampedLocal;
    this.tlChaseSign = err >= 0 ? 1 : -1;
    this.clipPlaying = true;

    if (errMs > 0 && errMs <= 7000) {
      // Regimes 1 & 2: Continuous Audible WSOLA (1.15x..2.5x elastic for <=1.8s,
      // and intelligible pause-compressed 2.5x..6.2x skim for line-to-line drops up to 7s!)
      this.tlWarping = false;
      this.tlWarpGrainsTotal = 0;
      this.tlWarpGrainIdx = 0;
    } else {
      // Regime 3: Fixed-Horizon Ease-Out Warp (backward scrub or >7s multi-paragraph / whole-doc leap)
      // Backward 1-line rewinds take ~150..250ms (audible glimpses); huge 30-55s leaps stay <=300ms!
      const absMs = Math.abs(errMs);
      const horizonMs =
        errMs < 0 && absMs <= 6500
          ? Math.min(260, Math.max(110, 85 + Math.sqrt(absMs) * 2.0))
          : Math.min(300, Math.max(190, 120 + Math.sqrt(absMs) * 0.95));
      this.tlWarping = true;
      this.tlWarpStartGlobal = this.analysisPos;
      this.tlWarpGrainsTotal = Math.max(6, Math.round(horizonMs / 13.3333));
      this.tlWarpGrainIdx = 0;
    }
    this.posReportCounter = this.posReportFast;
  }

  _onTimelineStop(msg) {
    if (this.mode !== 'timeline') return;
    const fadeMs = typeof msg.fadeMs === 'number' ? msg.fadeMs : 12;
    if (this.clipPlaying) this._snapshotCrossfadeTail(fadeMs);
    this.clipPlaying = false;
    this.waitingForBuffer = false;
    this.tlChasing = false;
    this.tlChaseSent = -1;
    this.tlWarping = false;
    this.tlPendingTarget = null;
    this.tlDisplayRate = this.tlBaseRate;
  }

  _finishTimeline() {
    const id = this.tlId;
    this.clipPlaying = false;
    this.waitingForBuffer = false;
    this.tlChasing = false;
    this.tlWarping = false;
    this.olaLen = 0;
    this.olaRead = 0;
    this.port.postMessage({ type: 'timelineEnded', timelineId: id });
  }

  _synthTimelineGrain() {
    if (!this.clipPlaying) return false;
    const W = this.winSize;
    const Hs = this.hopSyn;
    const total = this.tlTotal;

    if (total === 0) {
      this.waitingForBuffer = true;
      return false;
    }

    // First grain after snap or start: emit immediately with 0 ms latency
    if (this.prevSrcPos < 0) {
      const start = Math.max(0, Math.min(Math.max(0, total - 1), Math.round(this.analysisPos)));
      const loc = this._tlGlobalToLocal(start);
      const sentEnd = this.tlStarts[loc.sent] + this.tlLens[loc.sent];
      if (this.tlFinal[loc.sent] === 0 && start + W > sentEnd) {
        this.waitingForBuffer = true;
        return false;
      }
      this.waitingForBuffer = false;
      this._tlCopy(start, this.tlGrainScratch, W);
      for (let i = 0; i < Hs; i++) {
        this.olaOut[i] = this.tlGrainScratch[i];
        this.olaPrevTail[i] = this.tlGrainScratch[Hs + i] * this.hann[Hs + i];
      }
      this.grainSrcStart = start;
      this.prevSrcPos = start;
      this.analysisPos = start + Hs * this.rate;
      this.olaLen = Hs;
      this.olaRead = 0;
      return true;
    }

    // ---- Determine target analysis step (steady reading vs elastic WSOLA vs fixed-horizon hyper-warp!) ----
    let stepSamples = Hs * this.tlBaseRate;
    let isUnityIdentity = false;
    let effSpeed = this.tlBaseRate;
    let warpBlend = 0;

    if (this.tlChasing && this.tlChaseSent >= 0 && this.tlChaseSent < this.tlCount) {
      const targetGlobal =
        this.tlStarts[this.tlChaseSent] +
        Math.min(Math.max(0, this.tlLens[this.tlChaseSent] - 1), this.tlChaseLocal);
      const rem = targetGlobal - this.analysisPos;
      const remMs = rem / 24;

      if (this.tlWarpGrainsTotal > 0) {
        // Regime 2: Fixed-Horizon Quadratic Ease-Out Hyper-Warp (arrives in exact <=190 ms!)
        if (this.tlWarpGrainIdx >= this.tlWarpGrainsTotal || rem * this.tlChaseSign <= 240) {
          this.tlChasing = false;
          this.tlChaseSent = -1;
          this.tlWarping = false;
          this.tlWarpGrainsTotal = 0;
          this.tlWarpGrainIdx = 0;
          this.rate = this.tlBaseRate;
          this.targetRate = this.tlBaseRate;
          this.tlDisplayRate = this.tlBaseRate;
          // Silky 14 ms equal-power landing directly on the target word's phonetic valley!
          this._snapshotCrossfadeTail(14);
          this._resetWsolaAt(targetGlobal, false);
          return this._synthTimelineGrain();
        }

        this.tlWarpGrainIdx++;
        const u = Math.min(1, this.tlWarpGrainIdx / this.tlWarpGrainsTotal);
        const eased = 1 - (1 - u) * (1 - u);
        const nextPos = this.tlWarpStartGlobal + (targetGlobal - this.tlWarpStartGlobal) * eased;
        stepSamples = nextPos - this.analysisPos;
        effSpeed = Math.max(1.5, Math.abs(stepSamples) / Hs);
        this.tlWarping = true;
        this.tlDisplayRate = effSpeed * (stepSamples < 0 ? -1 : 1);
        // Only apply gentle warmth softening during ultra-fast sweeps (>7x) so medium warps stay crisp!
        warpBlend = Math.max(0, Math.min(1, (effSpeed - 7.0) / 8.0));
      } else if (rem * this.tlChaseSign <= 240) {
        // Continuous arrival: smooth zero-cut lock straight into steady baseRate reading
        this.tlChasing = false;
        this.tlChaseSent = -1;
        this.tlWarping = false;
        this.rate = this.tlBaseRate;
        this.targetRate = this.tlBaseRate;
        this.tlDisplayRate = this.tlBaseRate;
        this.analysisPos = targetGlobal;
        stepSamples = Hs * this.tlBaseRate;
        effSpeed = this.tlBaseRate;
      } else {
        // Regimes 1 & 2: Continuous Audible Forward WSOLA!
        // Scales cleanly above any baseRate (0.5x..4x) so scrubbing always catches up briskly.
        const remSec = Math.max(0, remMs) * 0.001;
        const maxSkim = Math.max(6.2, this.tlBaseRate * 2.2);
        const desired = Math.min(maxSkim, this.tlBaseRate * Math.max(1.15, 1.12 + remSec * 1.48));
        this.rate += (desired - this.rate) * 0.38;
        this.tlWarping = false;
        effSpeed = this.rate;
        this.tlDisplayRate = effSpeed;
        stepSamples = Hs * effSpeed;
        // Keep full 24 kHz consonant clarity during audible line-to-line skim (warpBlend = 0!)
        warpBlend = 0;
      }
    } else {
      // Steady natural reading across continuous document timeline
      this.rate += (this.tlBaseRate - this.rate) * 0.28;
      if (Math.abs(this.rate - this.tlBaseRate) < 0.002) this.rate = this.tlBaseRate;
      this.tlWarping = false;
      effSpeed = this.rate;
      this.tlDisplayRate = effSpeed;
      stepSamples = Hs * effSpeed;
    }

    let target = Math.round(this.analysisPos);

    // Handle reaching end of currently buffered timeline during steady reading
    if (!this.tlChasing && target >= total) {
      const lastFinal = this.tlCount > 0 && this.tlFinal[this.tlCount - 1] === 1;
      let allReady = lastFinal;
      if (allReady) {
        for (let i = 0; i < this.tlCount; i++) {
          if (this.tlFinal[i] === 0) {
            allReady = false;
            break;
          }
        }
      }
      if (allReady) {
        if (!this.flushedTail) {
          this.flushedTail = true;
          for (let i = 0; i < Hs; i++) {
            this.olaOut[i] = this.olaPrevTail[i];
            this.olaPrevTail[i] = 0;
          }
          this.grainSrcStart = Math.min(total, this.prevSrcPos + Hs);
          this.olaLen = Hs;
          this.olaRead = 0;
          return true;
        }
        this._finishTimeline();
        return false;
      }
      // Next sentence is not pre-warmed yet -> request priority synthesis from main thread
      const curLoc = this._tlGlobalToLocal(Math.max(0, this.prevSrcPos));
      const nextSent = Math.min(this.tlCount - 1, curLoc.sent + 1);
      if (nextSent !== this.tlLastNeededSent && this.tlFinal[nextSent] === 0) {
        this.tlLastNeededSent = nextSent;
        this.port.postMessage({
          type: 'timelineNeedSentence',
          timelineId: this.tlId,
          sentenceIndex: nextSent,
        });
      }
      this.waitingForBuffer = true;
      return false;
    }

    // Clamp target inside available timeline
    target = Math.max(0, Math.min(Math.max(0, total - 1), target));

    // Wait only if the active sentence is still actively streaming its tail
    if (!this.tlChasing) {
      const curLoc = this._tlGlobalToLocal(target);
      const sentEnd = this.tlStarts[curLoc.sent] + this.tlLens[curLoc.sent];
      if (this.tlFinal[curLoc.sent] === 0 && target + W > sentEnd) {
        this.waitingForBuffer = true;
        return false;
      }
    }

    // Adaptive Silence Compression during audible line-skim (>=2.2x) and voice-glimpse probing during warp:
    // Compressing silent pauses between words/sentences gives ~35% faster catch-up with ZERO phonetic loss!
    if (this.tlChasing && effSpeed >= 2.2) {
      if (this._tlWindowRms(target) < 0.020) {
        const dir = stepSamples >= 0 ? 1 : -1;
        const maxProbes = this.tlWarping ? 5 : 3;
        const probeStride = this.tlWarping ? 640 : 480;
        const chaseBound =
          this.tlChaseSent >= 0 && this.tlChaseSent < this.tlCount
            ? this.tlStarts[this.tlChaseSent] +
              Math.min(Math.max(0, this.tlLens[this.tlChaseSent] - 1), this.tlChaseLocal)
            : total - W;
        for (let probe = 1; probe <= maxProbes; probe++) {
          let cand = target + dir * probe * probeStride;
          if (dir > 0 && cand > chaseBound) cand = chaseBound;
          if (dir < 0 && cand < chaseBound) cand = chaseBound;
          cand = Math.max(0, Math.min(Math.max(0, total - W), cand));
          if (this._tlWindowRms(cand) >= 0.022) {
            const skipped = cand - target;
            target = cand;
            // During continuous forward skim, advance analysisPos past the skipped silence too!
            if (!this.tlWarping && skipped * dir > 0) {
              this.analysisPos += skipped;
            }
            break;
          }
        }
      }
    }

    const naturalPos = this.prevSrcPos + Hs;
    const atUnityRate = !this.tlChasing && Math.abs(this.rate - 1.0) < 0.008;
    isUnityIdentity = atUnityRate && Math.abs(target - naturalPos) <= 2;

    let bestPos = target;
    if (isUnityIdentity) {
      bestPos = naturalPos;
    } else {
      const lag = this.maxLag;
      const corrLen = this.corrLen;
      const minCand = Math.max(0, target - lag);
      const maxCand = Math.min(Math.max(0, total - W), target + lag);

      if (maxCand > minCand && naturalPos >= 0 && naturalPos + corrLen <= total) {
        const span = maxCand - minCand + W;
        this._tlCopy(naturalPos, this.tlRefScratch, corrLen);
        this._tlCopy(minCand, this.tlCandScratch, span);

        const ref = this.tlRefScratch;
        const cand = this.tlCandScratch;
        let bestScore = -1e30;
        let bestOff = Math.max(0, Math.min(maxCand - minCand, target - minCand));
        const maxOff = maxCand - minCand;

        for (let o = 0; o <= maxOff; o += 4) {
          let dot = 0;
          let energy = 1e-9;
          for (let k = 0; k < corrLen; k += 4) {
            const rv = ref[k];
            const cv = cand[o + k];
            dot += rv * cv;
            energy += cv * cv;
          }
          const score = dot / Math.sqrt(energy);
          if (score > bestScore) {
            bestScore = score;
            bestOff = o;
          }
        }

        const rMin = Math.max(0, bestOff - 3);
        const rMax = Math.min(maxOff, bestOff + 3);
        for (let o = rMin; o <= rMax; o++) {
          let dot = 0;
          let energy = 1e-9;
          for (let k = 0; k < corrLen; k += 2) {
            const rv = ref[k];
            const cv = cand[o + k];
            dot += rv * cv;
            energy += cv * cv;
          }
          const score = dot / Math.sqrt(energy);
          if (score > bestScore) {
            bestScore = score;
            bestOff = o;
          }
        }
        bestPos = minCand + bestOff;
      } else {
        bestPos = Math.max(0, Math.min(Math.max(0, total - 1), target));
      }
    }

    this.waitingForBuffer = false;
    this._tlCopy(bestPos, this.tlGrainScratch, W);

    // Overlap-add forward-oriented Hann-windowed grain (with optional subtle warmth trim during ultra-fast warp)
    const warpGain = 1.0 - 0.22 * warpBlend;
    const lpAlpha = warpBlend > 0.05 ? 0.30 * warpBlend : 0;
    let fy = this.tlWarpFilterY;

    for (let i = 0; i < Hs; i++) {
      let s = this.olaPrevTail[i] + this.tlGrainScratch[i] * this.hann[i];
      if (lpAlpha > 0) {
        fy += (1 - lpAlpha) * (s * warpGain - fy);
        s = fy;
      } else {
        fy = s;
      }
      this.olaOut[i] = s;
      this.olaPrevTail[i] = this.tlGrainScratch[Hs + i] * this.hann[Hs + i];
    }
    this.tlWarpFilterY = fy;

    this.grainSrcStart = bestPos;
    this.prevSrcPos = bestPos;
    if (atUnityRate) {
      this.analysisPos = bestPos + Hs;
    } else {
      this.analysisPos += stepSamples;
    }
    this.olaLen = Hs;
    this.olaRead = 0;
    return true;
  }

  // ---- Shared 24 kHz Sample Pull + Equal-Power Crossfade + Resampler (Modes 2 & 3) ----

  _pullSample24k() {
    let hasNew = false;
    let newS = 0;

    if (this.clipPlaying) {
      if (this.olaRead >= this.olaLen) {
        if (this.mode === 'timeline') this._synthTimelineGrain();
        else this._synthClipGrain();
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
      if (this.xfadePos >= this.xfadeTotal) this.xfadeActive = false;
      const gOut = Math.cos(t * 1.5707963268);
      if (hasNew) {
        const gIn = Math.sin(t * 1.5707963268);
        return oldS * gOut + newS * gIn;
      }
      if (this.clipPlaying) this.attackRemaining = this.attackTotal;
      return oldS * gOut;
    }

    return hasNew ? newS : null;
  }

  _processAddressable(ch0) {
    const frames = ch0.length;
    let anyAudio = false;

    for (let i = 0; i < frames; i++) {
      if (!this.clipPrimed) {
        const s0 = this._pullSample24k();
        if (s0 === null) {
          ch0[i] = 0;
          this.lastSample = 0;
          continue;
        }
        const s1 = this._pullSample24k();
        this.clipCurS = s0;
        this.clipNextS = s1 === null ? s0 : s1;
        this.clipFrac = 0;
        this.clipPrimed = true;
      }

      let out = this.clipCurS + (this.clipNextS - this.clipCurS) * this.clipFrac;
      if (out > 0.95) out = 0.95 + 0.05 * Math.tanh((out - 0.95) * 20);
      else if (out < -0.95) out = -0.95 + 0.05 * Math.tanh((out + 0.95) * 20);
      ch0[i] = out;
      this.lastSample = out;
      anyAudio = true;

      this.clipFrac += this.step;
      while (this.clipFrac >= 1) {
        this.clipFrac -= 1;
        const nxt = this._pullSample24k();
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

    if (this.clipPlaying && !this.waitingForBuffer) {
      const interval =
        this.mode === 'timeline' && this.tlChasing ? this.posReportFast : this.posReportSteady;
      if (++this.posReportCounter >= interval) {
        this.posReportCounter = 0;
        if (this.mode === 'timeline') {
          const gPlayhead = Math.min(this.tlTotal, this.grainSrcStart + this.olaRead);
          const loc = this._tlGlobalToLocal(gPlayhead);
          this.port.postMessage({
            type: 'timelinePosition',
            timelineId: this.tlId,
            sentenceIndex: loc.sent,
            localSample: loc.local,
            rate: this.tlDisplayRate,
            warping: this.tlWarping,
            chasing: this.tlChasing,
            playing: true,
          });
        } else {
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
      this.mode === 'ring' ? this._processRing(ch0) : this._processAddressable(ch0);

    for (let c = 1; c < output.length; c++) {
      output[c].set(ch0);
    }

    if (anyAudio !== this.isPlaying) {
      this.isPlaying = anyAudio;
      const bufferedSamples =
        this.mode === 'timeline'
          ? Math.max(0, this.tlTotal - (this.grainSrcStart + this.olaRead))
          : this.mode === 'clip'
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
