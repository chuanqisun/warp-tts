;; SPDX-License-Identifier: Apache-2.0
;; WASM SIMD TTS - Modular Hand-Written WAT Entry Manifest (Standard SIMD128)
;; Assembled by `scripts/wat-assemble.mjs` and compiled directly with `wasm-tools parse`.

(module
  (import "env" "memory" (memory 1))

  ;;@include "common/macros.wat"
  ;;@include "common/math.wat"
  ;;@include "simd128/gemm.wat"
  ;;@include "simd128/quant.wat"
  ;;@include "common/dwconv.wat"
  ;;@include "common/fft.wat"
  ;;@include "common/vocoder.wat"
)
