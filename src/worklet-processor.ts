// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Self-contained AudioWorkletProcessor source for ring-buffered 24 kHz playback

/**
 * Self-contained AudioWorkletProcessor loaded via a Blob URL so it works identically
 * in Vite dev, Vite production builds, and standalone ESM consumers with zero extra
 * asset path configuration.
 *
 * Features:
 * - 8-second Float32 ring buffer at 24 kHz (192,000 samples)
 * - Continuous fractional-phase linear interpolation resampling (24 kHz -> native AudioContext rate)
 * - Click-free 4 ms linear fade-out on `clear()` / cancellation to eliminate scrubbing pops
 */
export const VELOX_WORKLET_NAME = 'velox-pcm-ring-processor';

export const VELOX_WORKLET_CODE = /* js */ `
class VeloxPcmRingProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.srcRate = opts.sourceSampleRate || 24000;
    this.step = this.srcRate / sampleRate;
    // 8 seconds of 24 kHz audio (192,000 samples)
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

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      if (msg.type === 'push') {
        const samples = msg.samples;
        if (samples && samples.length > 0) {
          this._enqueue(samples);
        }
      } else if (msg.type === 'clear') {
        // Trigger click-free 4 ms fade from last emitted sample and flush queued audio
        if (this.isPlaying || Math.abs(this.lastSample) > 1e-4) {
          this.fadeStartVal = this.lastSample;
          this.fadeRemaining = this.fadeTotal;
        }
        this.readPos = 0;
        this.writePos = 0;
        this.count = 0;
        this.frac = 0;
      }
    };
  }

  _enqueue(samples) {
    const n = samples.length;
    // Drop oldest audio if ring overflows (keeps scrubbing ultra-fresh)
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

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const ch0 = output[0];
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

    // Mirror mono output across any extra output channels
    for (let c = 1; c < output.length; c++) {
      output[c].set(ch0);
    }

    if (anyAudio !== this.isPlaying) {
      this.isPlaying = anyAudio;
      this.port.postMessage({
        type: 'state',
        playing: anyAudio,
        bufferedMs: (this.count / this.srcRate) * 1000,
      });
    }
    return true;
  }
}

registerProcessor('${VELOX_WORKLET_NAME}', VeloxPcmRingProcessor);
`;
