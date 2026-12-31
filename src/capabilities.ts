// SPDX-License-Identifier: Apache-2.0
// Zero-dependency WebAssembly SIMD128 and Relaxed SIMD feature probes.

import type { BackendKind, ResolvedBackend, TtsCapabilities } from "./types.js";

const SIMD128_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1, 20, 0, 253, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11,
]);

const RELAXED_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 123, 123, 123, 1, 123, 3, 2, 1, 0, 10, 30, 1, 28, 0, 32, 0, 32, 1, 32, 2, 253, 147, 2, 32, 0, 32, 1, 32, 2, 253,
  133, 2, 253, 129, 2, 32, 2, 253, 139, 2, 11,
]);

let cachedCapabilities: TtsCapabilities | null = null;

function validateWasm(bytes: Uint8Array<ArrayBuffer>): boolean {
  try {
    return typeof WebAssembly !== "undefined" && WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

export function getTtsCapabilities(): TtsCapabilities {
  if (cachedCapabilities) return cachedCapabilities;
  const simd = validateWasm(SIMD128_PROBE);
  const relaxedSimd = simd && validateWasm(RELAXED_SIMD_PROBE);
  const audioWorklet = typeof globalThis !== "undefined" && typeof (globalThis as { AudioWorkletNode?: unknown }).AudioWorkletNode === "function";
  const workers = typeof globalThis !== "undefined" && typeof (globalThis as { Worker?: unknown }).Worker === "function";

  cachedCapabilities = { simd, relaxedSimd, audioWorklet, workers };
  return cachedCapabilities;
}

export function resolveBackend(requested: BackendKind = "auto"): ResolvedBackend {
  const caps = getTtsCapabilities();
  if (!caps.simd) throw new Error("WebAssembly SIMD128 is required, but this runtime does not support it.");
  if (requested === "auto") return caps.relaxedSimd ? "wat-relaxed" : "wat-simd128";
  if ((requested === "wat-relaxed" || requested === "c-relaxed") && !caps.relaxedSimd) {
    return requested === "wat-relaxed" ? "wat-simd128" : "c-simd128";
  }
  return requested;
}
