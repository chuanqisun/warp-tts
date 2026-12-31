// SPDX-License-Identifier: Apache-2.0
// Self-contained AudioWorkletProcessor with two focused modes:
//   1. `queue`: Lossless FIFO streaming resampler with low-water backpressure (`push` / `clear`)
//   2. `timeline`: Unified addressable multi-segment WSOLA, bounded-horizon warp,
//      silence compression, and equal-power crossfade seeking (a single clip is 1 segment).

export const PCM_WORKLET_NAME = 'warp-pcm-processor';

export const PCM_WORKLET_CODE: string = /* js */ `
class WarpPcmProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.srcRate = opts.sourceSampleRate || 24000;
    this.step = this.srcRate / sampleRate;

    // Mode 1: Lossless FIFO chunk queue with low-water backpressure signaling
    this.mode = 'queue';
    this.q = [];
    this.qIdx = 0;
    this.qOff = 0;
    this.qSamples = 0;
    this.qLowWater = 0;
    this.qPushSeq = 0;
    this.qLowArmed = false;
    this.frac = 0;
    this.lastSample = 0;
    this.fadeRemaining = 0;
    this.fadeTotal = Math.max(32, Math.round(sampleRate * 0.004));
    this.fadeStartVal = 0;
    this.isPlaying = false;

    // Mode 2: Unified continuous multi-segment timeline + WSOLA DSP
    this.winSize = 640;  // 26.67 ms at 24 kHz
    this.hopSyn = 320;   // 13.33 ms (50% Hann COLA overlap)
    this.maxLag = 128;   // +-5.33 ms pitch search range (~94..500 Hz)
    this.corrLen = 224;  // ~9.3 ms waveform similarity template
    this.hann = new Float32Array(this.winSize);
    for (let i = 0; i < this.winSize; i++) {
      this.hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / this.winSize));
    }

    this.tlId = 0;
    this.tlCount = 0;
    this.tlBufs = [];
    this.tlLens = new Int32Array(0);
    this.tlFinal = new Uint8Array(0);
    this.tlStarts = new Int32Array(0);
    this.tlTotal = 0;
    this.tlBaseRate = 1.0;
    this.tlPlaying = false;
    this.waitingForBuffer = false;
    this.flushedTail = false;
    this._clearChase();
    this.tlDisplayRate = 1.0;
    this.tlWarpStartGlobal = 0;
    this.tlWarpFilterY = 0;
    this.tlPendingTarget = null;
    this.tlLastNeededSeg = -1;

    this.refScratch = new Float32Array(this.corrLen);
    this.candScratch = new Float32Array(this.winSize + this.maxLag * 2 + 8);
    this.grainScratch = new Float32Array(this.winSize);

    this.rate = 1.0;
    this.analysisPos = 0;
    this.prevSrcPos = -1;
    this.grainSrcStart = 0;
    this.olaOut = new Float32Array(this.hopSyn);
    this.olaPrevTail = new Float32Array(this.hopSyn);
    this.olaLen = 0;
    this.olaRead = 0;

    this.tlFrac = 0;
    this.tlCurS = 0;
    this.tlNextS = 0;
    this.tlPrimed = false;

    this.maxXfade = Math.round(this.srcRate * 0.04);
    this.xfadeBuf = new Float32Array(this.maxXfade);
    this.xfadePos = 0;
    this.xfadeTotal = 0;
    this.xfadeActive = false;

    this.attackTotal = Math.max(32, Math.round(this.srcRate * 0.005));
    this.attackRemaining = 0;

    this.posReportSteady = Math.max(1, Math.round(sampleRate / (128 * 30)));
    this.posReportFast = Math.max(1, Math.round(sampleRate / (128 * 60)));
    this.posReportCounter = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      switch (msg.type) {
        case 'push':
          this.mode = 'queue';
          this.tlPlaying = false;
          if (msg.samples && msg.samples.length > 0) this._enqueue(msg.samples, msg.seq);
          break;
        case 'setLowWater':
          this.qLowWater = Math.max(0, Math.round((this.srcRate * (Number(msg.lowWaterMs) || 0)) / 1000));
          if (this.qLowWater > 0) this.qLowArmed = true;
          break;
        case 'clear':
          this._onClear(msg);
          break;
        case 'timelineReset':
          this._onTimelineReset(msg);
          break;
        case 'timelineSegment':
          this._onTimelineSegment(msg);
          break;
        case 'timelineAppend':
          this._onTimelineAppend(msg);
          break;
        case 'timelineTarget':
          this._onTimelineTarget(msg);
          break;
        case 'timelineSetRate':
          if (
            this.mode === 'timeline' &&
            (msg.timelineId === undefined || (msg.timelineId | 0) === this.tlId) &&
            typeof msg.rate === 'number' &&
            Number.isFinite(msg.rate)
          ) {
            this.tlBaseRate = Math.max(0.45, Math.min(4.5, msg.rate));
            if (!this.tlChasing) this.tlDisplayRate = this.tlBaseRate;
          }
          break;
        case 'timelineStop':
          this._onTimelineStop(msg);
          break;
      }
    };
  }

  _clearChase() {
    this.tlChasing = false;
    this.tlChaseSeg = -1;
    this.tlChaseSample = 0;
    this.tlChaseSign = 1;
    this.tlWarping = false;
    this.tlWarpGrainsTotal = 0;
    this.tlWarpGrainIdx = 0;
  }

  _correlate(ref, cand, offset, stride) {
    let dot = 0;
    let energy = 1e-9;
    for (let k = 0; k < this.corrLen; k += stride) {
      const rv = ref[k];
      const cv = cand[offset + k];
      dot += rv * cv;
      energy += cv * cv;
    }
    return dot / Math.sqrt(energy);
  }

  // ---- Mode 1: Lossless FIFO Chunk Queue ----

  _enqueue(samples, seq) {
    this.q.push(samples);
    this.qSamples += samples.length;
    if (typeof seq === 'number') this.qPushSeq = seq;
    this.qLowArmed = true;
  }

  _onClear(msg) {
    if (this.mode === 'timeline' && this.tlPlaying) {
      this._snapshotCrossfadeTail(typeof msg.fadeMs === 'number' ? msg.fadeMs : 12);
      this.tlPlaying = false;
      this.waitingForBuffer = false;
      this._clearChase();
      this.tlPendingTarget = null;
      return;
    }
    this.mode = 'queue';
    this.tlPlaying = false;
    this.xfadeActive = false;
    if (this.isPlaying || Math.abs(this.lastSample) > 1e-4) {
      this.fadeStartVal = this.lastSample;
      this.fadeRemaining = this.fadeTotal;
    }
    this.q.length = 0;
    this.qIdx = 0;
    this.qOff = 0;
    this.qSamples = 0;
    this.qLowArmed = false;
    this.frac = 0;
  }

  // ---- Mode 2: Unified Multi-Segment Timeline + WSOLA ----

  _snapshotCrossfadeTail(crossfadeMs) {
    if (!this.tlPlaying && !this.xfadeActive) return;
    const len = Math.max(48, Math.min(this.maxXfade, Math.round((this.srcRate * (crossfadeMs || 16)) / 1000)));
    let filled = 0;

    if (this.tlPlaying && !this.waitingForBuffer && this.olaLen > 0) {
      for (let i = this.olaRead; i < this.olaLen && filled < len; i++) this.xfadeBuf[filled++] = this.olaOut[i];
      const rem = len - filled;
      if (rem > 0) {
        const chunk = Math.min(rem, this.grainScratch.length);
        this._tlCopy(this.grainSrcStart + this.olaLen, this.grainScratch, chunk);
        for (let k = 0; k < chunk; k++) this.xfadeBuf[filled++] = this.grainScratch[k];
        while (filled < len) this.xfadeBuf[filled++] = 0;
      }
    } else if (this.xfadeActive && this.xfadePos < this.xfadeTotal) {
      const rem = this.xfadeTotal - this.xfadePos;
      for (let i = 0; i < len; i++) {
        this.xfadeBuf[i] =
          i < rem ? this.xfadeBuf[this.xfadePos + i] * Math.cos(((this.xfadePos + i) / this.xfadeTotal) * 1.5707963268) : 0;
      }
      filled = len;
    } else {
      return;
    }

    let peak = 0;
    for (let i = 0; i < filled; i++) peak = Math.max(peak, Math.abs(this.xfadeBuf[i]));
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

  _tlGlobalToLocal(gPos) {
    const n = this.tlCount;
    if (n === 0 || this.tlTotal === 0) return { seg: 0, sample: 0 };
    const g = Math.max(0, Math.min(this.tlTotal, gPos));
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.tlStarts[mid] <= g) lo = mid;
      else hi = mid - 1;
    }
    while (lo > 0 && this.tlLens[lo] === 0 && this.tlStarts[lo] === g) lo--;
    return { seg: lo, sample: Math.min(this.tlLens[lo], Math.max(0, g - this.tlStarts[lo])) };
  }

  _tlRebuildOffsets(anchorSeg, anchorSample) {
    let acc = 0;
    for (let i = 0; i < this.tlCount; i++) {
      this.tlStarts[i] = acc;
      acc += this.tlLens[i];
    }
    this.tlTotal = acc;
    if (anchorSeg >= 0 && anchorSeg < this.tlCount && this.tlLens[anchorSeg] > 0) {
      const shift = this.tlStarts[anchorSeg] + Math.min(this.tlLens[anchorSeg], anchorSample) - this.grainSrcStart;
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
      outIdx = Math.min(len, -pos);
      dst.fill(0, 0, outIdx);
      pos = 0;
    }
    if (pos >= this.tlTotal || outIdx >= len) {
      dst.fill(0, outIdx, len);
      return;
    }
    let { seg: s, sample: off } = this._tlGlobalToLocal(pos);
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
    this._tlCopy(gStart, this.grainScratch, this.winSize);
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < this.winSize; i += 8) {
      const v = this.grainScratch[i];
      sum += v * v;
      cnt++;
    }
    return Math.sqrt(sum / cnt);
  }

  _onTimelineReset(msg) {
    if (this.mode === 'timeline' && (this.tlPlaying || this.xfadeActive)) {
      this._snapshotCrossfadeTail(typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 16);
    }
    this.mode = 'timeline';
    this.tlId = msg.timelineId | 0;
    this.tlCount = Math.max(0, msg.segments | 0);
    this.tlBufs = new Array(this.tlCount).fill(null);
    this.tlLens = new Int32Array(this.tlCount);
    this.tlFinal = new Uint8Array(this.tlCount);
    this.tlStarts = new Int32Array(this.tlCount);
    this.tlTotal = 0;
    if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
      this.tlBaseRate = Math.max(0.45, Math.min(4.5, msg.rate));
    }
    this.rate = this.tlBaseRate;
    this.tlDisplayRate = this.tlBaseRate;
    this._clearChase();
    this.tlPendingTarget = null;
    this.tlLastNeededSeg = -1;
    this.tlPlaying = false;
    this.waitingForBuffer = false;
    this.olaLen = 0;
    this.olaRead = 0;
  }

  _onTimelineSegment(msg) {
    if (this.mode !== 'timeline' || (msg.timelineId | 0) !== this.tlId) return;
    const sIdx = msg.segmentIndex | 0;
    if (sIdx < 0 || sIdx >= this.tlCount) return;
    const anchor = this.tlPlaying ? this._tlGlobalToLocal(this.grainSrcStart) : null;
    if (msg.samples && msg.samples.length > 0) {
      this.tlBufs[sIdx] = msg.samples;
      this.tlLens[sIdx] = msg.samples.length;
    }
    this.tlFinal[sIdx] = msg.final === false ? 0 : 1;
    this._tlRebuildOffsets(anchor ? anchor.seg : -1, anchor ? anchor.sample : 0);
    this._checkPendingTimelineTarget();
  }

  _onTimelineAppend(msg) {
    if (this.mode !== 'timeline' || (msg.timelineId | 0) !== this.tlId) return;
    const sIdx = msg.segmentIndex | 0;
    if (sIdx < 0 || sIdx >= this.tlCount) return;
    const anchor = this.tlPlaying ? this._tlGlobalToLocal(this.grainSrcStart) : null;
    const chunk = msg.samples;
    if (chunk && chunk.length > 0) {
      const curLen = this.tlLens[sIdx];
      let buf = this.tlBufs[sIdx];
      const needed = curLen + chunk.length;
      if (!buf || buf.length < needed) {
        let cap = Math.max((msg.expectedSamples | 0) || this.srcRate * 2, buf ? buf.length * 2 : this.srcRate * 2);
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
    this._tlRebuildOffsets(anchor ? anchor.seg : -1, anchor ? anchor.sample : 0);
    this._checkPendingTimelineTarget();
  }

  _checkPendingTimelineTarget() {
    const p = this.tlPendingTarget;
    if (!p) return;
    if (p.seg < 0 || p.seg >= this.tlCount) {
      this.tlPendingTarget = null;
      return;
    }
    const sLen = this.tlLens[p.seg];
    if (sLen === 0 || (this.tlFinal[p.seg] === 0 && p.sample + this.winSize > sLen)) return;
    this.tlPendingTarget = null;
    this._applyTimelineTarget(p.seg, p.sample, p.mode, p.crossfadeMs);
  }

  _onTimelineTarget(msg) {
    if (this.mode !== 'timeline' || (msg.timelineId | 0) !== this.tlId) return;
    const sIdx = msg.segmentIndex | 0;
    if (sIdx < 0 || sIdx >= this.tlCount) return;
    if (typeof msg.rate === 'number' && Number.isFinite(msg.rate)) {
      this.tlBaseRate = Math.max(0.45, Math.min(4.5, msg.rate));
    }
    const sample = Math.max(0, msg.sample | 0);
    const targetMode = msg.mode === 'snap' ? 'snap' : 'glide';
    const crossfadeMs = typeof msg.crossfadeMs === 'number' ? msg.crossfadeMs : 16;
    const sLen = this.tlLens[sIdx];

    if (sLen === 0 || (this.tlFinal[sIdx] === 0 && sample + this.winSize > sLen)) {
      if (this.tlPlaying && targetMode === 'snap') {
        this._snapshotCrossfadeTail(crossfadeMs);
        this.tlPlaying = false;
      }
      this.tlPendingTarget = { seg: sIdx, sample, mode: targetMode, crossfadeMs };
      return;
    }
    this.tlPendingTarget = null;
    this._applyTimelineTarget(sIdx, sample, targetMode, crossfadeMs);
  }

  _applyTimelineTarget(sIdx, sample, targetMode, crossfadeMs) {
    const clampedSample = Math.max(0, Math.min(Math.max(0, this.tlLens[sIdx] - 1), sample));
    const targetGlobal = this.tlStarts[sIdx] + clampedSample;
    const wasPlaying = this.tlPlaying && !this.waitingForBuffer;

    if (targetMode === 'snap' || !wasPlaying) {
      if (wasPlaying || (this.xfadeActive && this.xfadePos > 0)) this._snapshotCrossfadeTail(crossfadeMs);
      this._clearChase();
      this.rate = this.tlBaseRate;
      this.tlDisplayRate = this.tlBaseRate;
      this.tlPlaying = true;
      this._resetWsolaAt(targetGlobal, !wasPlaying);
      if (!wasPlaying) {
        this.tlFrac = 0;
        this.tlCurS = 0;
        this.tlNextS = 0;
        this.tlPrimed = false;
      }
      this.posReportCounter = this.posReportFast;
      return;
    }

    const err = targetGlobal - this.analysisPos;
    const errMs = (err / this.srcRate) * 1000;
    if (Math.abs(err) <= 320) {
      this._clearChase();
      return;
    }

    this.tlChasing = true;
    this.tlChaseSeg = sIdx;
    this.tlChaseSample = clampedSample;
    this.tlChaseSign = err >= 0 ? 1 : -1;
    this.tlPlaying = true;

    if (errMs > 0 && errMs <= 7000) {
      this.tlWarping = false;
      this.tlWarpGrainsTotal = 0;
      this.tlWarpGrainIdx = 0;
    } else {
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
    if (msg.timelineId !== undefined && (msg.timelineId | 0) !== this.tlId) return;
    if (this.tlPlaying) this._snapshotCrossfadeTail(typeof msg.fadeMs === 'number' ? msg.fadeMs : 12);
    this.tlPlaying = false;
    this.waitingForBuffer = false;
    this._clearChase();
    this.tlPendingTarget = null;
    this.tlDisplayRate = this.tlBaseRate;
  }

  _finishTimeline() {
    const id = this.tlId;
    this.tlPlaying = false;
    this.waitingForBuffer = false;
    this._clearChase();
    this.olaLen = 0;
    this.olaRead = 0;
    this.port.postMessage({ type: 'timelineEnded', timelineId: id });
  }

  _synthTimelineGrain() {
    if (!this.tlPlaying) return false;
    const W = this.winSize;
    const Hs = this.hopSyn;
    const total = this.tlTotal;

    if (total === 0) {
      this.waitingForBuffer = true;
      return false;
    }

    if (this.prevSrcPos < 0) {
      const start = Math.max(0, Math.min(Math.max(0, total - 1), Math.round(this.analysisPos)));
      const loc = this._tlGlobalToLocal(start);
      if (this.tlFinal[loc.seg] === 0 && start + W > this.tlStarts[loc.seg] + this.tlLens[loc.seg]) {
        this.waitingForBuffer = true;
        return false;
      }
      this.waitingForBuffer = false;
      this._tlCopy(start, this.grainScratch, W);
      for (let i = 0; i < Hs; i++) {
        this.olaOut[i] = this.grainScratch[i];
        this.olaPrevTail[i] = this.grainScratch[Hs + i] * this.hann[Hs + i];
      }
      this.grainSrcStart = start;
      this.prevSrcPos = start;
      this.analysisPos = start + Hs * this.rate;
      this.olaLen = Hs;
      this.olaRead = 0;
      return true;
    }

    let stepSamples = Hs * this.tlBaseRate;
    let effSpeed = this.tlBaseRate;
    let warpBlend = 0;

    if (this.tlChasing && this.tlChaseSeg >= 0 && this.tlChaseSeg < this.tlCount) {
      const targetGlobal =
        this.tlStarts[this.tlChaseSeg] + Math.min(Math.max(0, this.tlLens[this.tlChaseSeg] - 1), this.tlChaseSample);
      const rem = targetGlobal - this.analysisPos;
      const remMs = (rem / this.srcRate) * 1000;

      if (this.tlWarpGrainsTotal > 0) {
        if (this.tlWarpGrainIdx >= this.tlWarpGrainsTotal || rem * this.tlChaseSign <= 240) {
          this._clearChase();
          this.rate = this.tlBaseRate;
          this.tlDisplayRate = this.tlBaseRate;
          this._snapshotCrossfadeTail(14);
          this._resetWsolaAt(targetGlobal, false);
          return this._synthTimelineGrain();
        }
        this.tlWarpGrainIdx++;
        const u = Math.min(1, this.tlWarpGrainIdx / this.tlWarpGrainsTotal);
        const nextPos = this.tlWarpStartGlobal + (targetGlobal - this.tlWarpStartGlobal) * (1 - (1 - u) * (1 - u));
        stepSamples = nextPos - this.analysisPos;
        effSpeed = Math.max(1.5, Math.abs(stepSamples) / Hs);
        this.tlWarping = true;
        this.tlDisplayRate = effSpeed * (stepSamples < 0 ? -1 : 1);
        warpBlend = Math.max(0, Math.min(1, (effSpeed - 7.0) / 8.0));
      } else if (rem * this.tlChaseSign <= 240) {
        this._clearChase();
        this.rate = this.tlBaseRate;
        this.tlDisplayRate = this.tlBaseRate;
        this.analysisPos = targetGlobal;
      } else {
        const desired = Math.min(
          Math.max(6.2, this.tlBaseRate * 2.2),
          this.tlBaseRate * Math.max(1.15, 1.12 + Math.max(0, remMs) * 0.00148),
        );
        this.rate += (desired - this.rate) * 0.38;
        this.tlWarping = false;
        effSpeed = this.rate;
        this.tlDisplayRate = effSpeed;
        stepSamples = Hs * effSpeed;
      }
    } else {
      this.rate += (this.tlBaseRate - this.rate) * 0.28;
      if (Math.abs(this.rate - this.tlBaseRate) < 0.002) this.rate = this.tlBaseRate;
      this.tlWarping = false;
      effSpeed = this.rate;
      this.tlDisplayRate = effSpeed;
      stepSamples = Hs * effSpeed;
    }

    let target = Math.round(this.analysisPos);

    if (!this.tlChasing && target >= total) {
      let allReady = this.tlCount > 0 && this.tlFinal[this.tlCount - 1] === 1;
      for (let i = 0; allReady && i < this.tlCount; i++) {
        if (this.tlFinal[i] === 0) allReady = false;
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
      const nextSeg = Math.min(this.tlCount - 1, this._tlGlobalToLocal(Math.max(0, this.prevSrcPos)).seg + 1);
      if (nextSeg !== this.tlLastNeededSeg && this.tlFinal[nextSeg] === 0) {
        this.tlLastNeededSeg = nextSeg;
        this.port.postMessage({ type: 'timelineNeedSegment', timelineId: this.tlId, segmentIndex: nextSeg });
      }
      this.waitingForBuffer = true;
      return false;
    }

    target = Math.max(0, Math.min(Math.max(0, total - 1), target));

    if (!this.tlChasing) {
      const curLoc = this._tlGlobalToLocal(target);
      if (this.tlFinal[curLoc.seg] === 0 && target + W > this.tlStarts[curLoc.seg] + this.tlLens[curLoc.seg]) {
        this.waitingForBuffer = true;
        return false;
      }
    }

    if (this.tlChasing && effSpeed >= 2.2 && this._tlWindowRms(target) < 0.02) {
      const dir = stepSamples >= 0 ? 1 : -1;
      const maxProbes = this.tlWarping ? 5 : 3;
      const probeStride = this.tlWarping ? 640 : 480;
      const chaseBound =
        this.tlChaseSeg >= 0 && this.tlChaseSeg < this.tlCount
          ? this.tlStarts[this.tlChaseSeg] + Math.min(Math.max(0, this.tlLens[this.tlChaseSeg] - 1), this.tlChaseSample)
          : total - W;
      for (let probe = 1; probe <= maxProbes; probe++) {
        let cand = target + dir * probe * probeStride;
        if (dir > 0 && cand > chaseBound) cand = chaseBound;
        if (dir < 0 && cand < chaseBound) cand = chaseBound;
        cand = Math.max(0, Math.min(Math.max(0, total - W), cand));
        if (this._tlWindowRms(cand) >= 0.022) {
          const skipped = cand - target;
          target = cand;
          if (!this.tlWarping && skipped * dir > 0) this.analysisPos += skipped;
          break;
        }
      }
    }

    const naturalPos = this.prevSrcPos + Hs;
    const atUnityRate = !this.tlChasing && Math.abs(this.rate - 1.0) < 0.008;
    let bestPos = target;

    if (atUnityRate && Math.abs(target - naturalPos) <= 2) {
      bestPos = naturalPos;
    } else {
      const minCand = Math.max(0, target - this.maxLag);
      const maxCand = Math.min(Math.max(0, total - W), target + this.maxLag);
      if (maxCand > minCand && naturalPos >= 0 && naturalPos + this.corrLen <= total) {
        this._tlCopy(naturalPos, this.refScratch, this.corrLen);
        this._tlCopy(minCand, this.candScratch, maxCand - minCand + W);

        const maxOff = maxCand - minCand;
        let bestScore = -1e30;
        let bestOff = Math.max(0, Math.min(maxOff, target - minCand));
        for (let o = 0; o <= maxOff; o += 4) {
          const score = this._correlate(this.refScratch, this.candScratch, o, 4);
          if (score > bestScore) {
            bestScore = score;
            bestOff = o;
          }
        }
        for (let o = Math.max(0, bestOff - 3); o <= Math.min(maxOff, bestOff + 3); o++) {
          const score = this._correlate(this.refScratch, this.candScratch, o, 2);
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
    this._tlCopy(bestPos, this.grainScratch, W);

    const warpGain = 1.0 - 0.22 * warpBlend;
    const lpAlpha = warpBlend > 0.05 ? 0.30 * warpBlend : 0;
    let fy = this.tlWarpFilterY;
    for (let i = 0; i < Hs; i++) {
      let s = this.olaPrevTail[i] + this.grainScratch[i] * this.hann[i];
      fy = lpAlpha > 0 ? fy + (1 - lpAlpha) * (s * warpGain - fy) : s;
      this.olaOut[i] = fy;
      this.olaPrevTail[i] = this.grainScratch[Hs + i] * this.hann[Hs + i];
    }
    this.tlWarpFilterY = fy;

    this.grainSrcStart = bestPos;
    this.prevSrcPos = bestPos;
    this.analysisPos = atUnityRate ? bestPos + Hs : this.analysisPos + stepSamples;
    this.olaLen = Hs;
    this.olaRead = 0;
    return true;
  }

  _pullSampleSrc() {
    let hasNew = false;
    let newS = 0;

    if (this.tlPlaying) {
      if (this.olaRead >= this.olaLen) this._synthTimelineGrain();
      if (this.olaRead < this.olaLen) {
        newS = this.olaOut[this.olaRead++];
        hasNew = true;
        if (this.attackRemaining > 0) {
          newS *= Math.sin((1 - this.attackRemaining / this.attackTotal) * 1.5707963268);
          this.attackRemaining--;
        }
      }
    }

    if (this.xfadeActive) {
      const t = this.xfadePos / this.xfadeTotal;
      const oldS = this.xfadeBuf[this.xfadePos++];
      if (this.xfadePos >= this.xfadeTotal) this.xfadeActive = false;
      const gOut = Math.cos(t * 1.5707963268);
      if (hasNew) return oldS * gOut + newS * Math.sin(t * 1.5707963268);
      if (this.tlPlaying) this.attackRemaining = this.attackTotal;
      return oldS * gOut;
    }

    return hasNew ? newS : null;
  }

  _processTimeline(ch0) {
    const frames = ch0.length;
    let anyAudio = false;

    for (let i = 0; i < frames; i++) {
      if (!this.tlPrimed) {
        const s0 = this._pullSampleSrc();
        if (s0 === null) {
          ch0[i] = 0;
          this.lastSample = 0;
          continue;
        }
        const s1 = this._pullSampleSrc();
        this.tlCurS = s0;
        this.tlNextS = s1 === null ? s0 : s1;
        this.tlFrac = 0;
        this.tlPrimed = true;
      }

      let out = this.tlCurS + (this.tlNextS - this.tlCurS) * this.tlFrac;
      if (out > 0.95) out = 0.95 + 0.05 * Math.tanh((out - 0.95) * 20);
      else if (out < -0.95) out = -0.95 + 0.05 * Math.tanh((out + 0.95) * 20);
      ch0[i] = out;
      this.lastSample = out;
      anyAudio = true;

      this.tlFrac += this.step;
      while (this.tlFrac >= 1) {
        this.tlFrac -= 1;
        const nxt = this._pullSampleSrc();
        if (nxt === null) {
          this.tlCurS = this.tlNextS;
          this.tlNextS = 0;
          this.tlPrimed = false;
          this.tlFrac = 0;
          break;
        }
        this.tlCurS = this.tlNextS;
        this.tlNextS = nxt;
      }
    }

    if (this.tlPlaying && !this.waitingForBuffer) {
      const interval = this.tlChasing ? this.posReportFast : this.posReportSteady;
      if (++this.posReportCounter >= interval) {
        this.posReportCounter = 0;
        const loc = this._tlGlobalToLocal(Math.min(this.tlTotal, this.grainSrcStart + this.olaRead));
        this.port.postMessage({
          type: 'timelinePosition',
          timelineId: this.tlId,
          segmentIndex: loc.seg,
          sample: loc.sample,
          rate: this.tlDisplayRate,
          warping: this.tlWarping,
          chasing: this.tlChasing,
          playing: true,
        });
      }
    }

    return anyAudio;
  }

  _processQueue(ch0) {
    let anyAudio = false;
    for (let i = 0; i < ch0.length; i++) {
      let sample = 0;
      if (this.fadeRemaining > 0) {
        sample = this.fadeStartVal * (--this.fadeRemaining / this.fadeTotal);
        anyAudio = true;
      } else if (this.qSamples > 0) {
        let cur = this.q[this.qIdx];
        const s0 = cur[this.qOff];
        const s1 = this.qOff + 1 < cur.length ? cur[this.qOff + 1] : this.qIdx + 1 < this.q.length ? this.q[this.qIdx + 1][0] : s0;
        sample = s0 + (s1 - s0) * this.frac;
        this.frac += this.step;
        let adv = this.frac | 0;
        if (adv > 0) {
          this.frac -= adv;
          if (adv >= this.qSamples) {
            this.q.length = this.qIdx = this.qOff = this.qSamples = this.frac = 0;
          } else {
            this.qSamples -= adv;
            while (adv >= cur.length - this.qOff) {
              adv -= cur.length - this.qOff;
              this.q[this.qIdx++] = null;
              this.qOff = 0;
              cur = this.q[this.qIdx];
            }
            this.qOff += adv;
            if (this.qIdx >= 32) {
              this.q = this.q.slice(this.qIdx);
              this.qIdx = 0;
            }
          }
        }
        anyAudio = true;
      }
      ch0[i] = this.lastSample = sample;
    }
    return anyAudio;
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const ch0 = output[0];

    const anyAudio = this.mode === 'queue' ? this._processQueue(ch0) : this._processTimeline(ch0);
    for (let c = 1; c < output.length; c++) output[c].set(ch0);

    if (this.mode === 'queue' && this.qLowArmed && this.qLowWater > 0 && this.qSamples <= this.qLowWater) {
      this.qLowArmed = false;
      this.port.postMessage({
        type: 'buffer',
        bufferedMs: (this.qSamples / this.srcRate) * 1000,
        seq: this.qPushSeq,
      });
    }

    if (anyAudio !== this.isPlaying) {
      this.isPlaying = anyAudio;
      const bufferedSamples =
        this.mode === 'timeline' ? Math.max(0, this.tlTotal - (this.grainSrcStart + this.olaRead)) : this.qSamples;
      this.port.postMessage({
        type: 'state',
        playing: anyAudio,
        bufferedMs: (bufferedSamples / this.srcRate) * 1000,
        ...(this.mode === 'queue' ? { seq: this.qPushSeq } : {}),
      });
    }
    return true;
  }
}

registerProcessor('${PCM_WORKLET_NAME}', WarpPcmProcessor);
`;
