// SPDX-License-Identifier: Apache-2.0
// Velox TTS - Zero-dependency WebAssembly SIMD128 & Relaxed SIMD feature probes

import type { BackendKind, ResolvedBackend, RuntimeCapabilities } from './types.js';

/**
 * Minimal valid WASM module containing `(v128.const i32x4 0 0 0 0)`.
 * Verified with `wasm-tools parse`.
 */
const SIMD128_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1,
  20, 0, 253, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11,
]);

/**
 * Minimal valid WASM module probing all Relaxed SIMD instructions used by Velox:
 * `i32x4.relaxed_dot_i8x16_i7x16_add_s`, `f32x4.relaxed_madd`,
 * `i32x4.relaxed_trunc_f32x4_s`, and `i32x4.relaxed_laneselect`.
 * Verified with `wasm-tools parse`.
 */
const RELAXED_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 123, 123, 123, 1, 123, 3, 2, 1,
  0, 10, 30, 1, 28, 0, 32, 0, 32, 1, 32, 2, 253, 147, 2, 32, 0, 32, 1, 32, 2,
  253, 133, 2, 253, 129, 2, 32, 2, 253, 139, 2, 11,
]);

let cachedCapabilities: RuntimeCapabilities | null = null;

function validateWasm(bytes: Uint8Array<ArrayBuffer>): boolean {
  try {
    return typeof WebAssembly !== 'undefined' && WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

export function detectCapabilities(): RuntimeCapabilities {
  if (cachedCapabilities) return cachedCapabilities;
  const simd128 = validateWasm(SIMD128_PROBE);
  const relaxedSimd = simd128 && validateWasm(RELAXED_SIMD_PROBE);
  const audioWorklet =
    typeof globalThis !== 'undefined' &&
    typeof (globalThis as { AudioWorkletNode?: unknown }).AudioWorkletNode === 'function';
  const segmenter =
    typeof Intl !== 'undefined' &&
    typeof (Intl as { Segmenter?: unknown }).Segmenter === 'function';
  const webWorker =
    typeof globalThis !== 'undefined' &&
    typeof (globalThis as { Worker?: unknown }).Worker === 'function';

  cachedCapabilities = { simd128, relaxedSimd, audioWorklet, segmenter, webWorker };
  return cachedCapabilities;
}

export function resolveBackend(requested: BackendKind = 'auto'): ResolvedBackend {
  const caps = detectCapabilities();
  if (!caps.simd128) {
    throw new Error(
      'WebAssembly SIMD128 is required by Velox TTS, but this runtime does not support it.',
    );
  }
  if (requested === 'auto') {
    return caps.relaxedSimd ? 'wat-relaxed' : 'wat-simd128';
  }
  if ((requested === 'wat-relaxed' || requested === 'c-relaxed') && !caps.relaxedSimd) {
    // Gracefully downgrade Relaxed SIMD requests to the matching SIMD128 engine.
    return requested === 'wat-relaxed' ? 'wat-simd128' : 'c-simd128';
  }
  return requested;
}
