#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="$ROOT/.tools"
CLANG="$TOOLS/wasi-sdk-35.0-x86_64-linux/bin/clang"
WASM_TOOLS="$TOOLS/wasm-tools-1.264.0-x86_64-linux/wasm-tools"
WASM_OPT="$TOOLS/binaryen-version_134.a/bin/wasm-opt"

OUT="$ROOT/dist-wasm"
mkdir -p "$OUT"

COMMON_FLAGS=(
  --target=wasm32
  -nostdlib -ffreestanding
  -std=c23 -O3 -flto
  -mbulk-memory -mnontrapping-fptoint -msign-ext
  -ffp-contract=off
  -I"$ROOT/native/common"
  -I"$ROOT/native/common/bare"
  -I"$ROOT/native/c-engine"
)

LD_FLAGS=(
  -Wl,--no-entry,--strip-all,--export-memory,-z,stack-size=262144
)

SRCS=(
  "$ROOT/native/c-engine/velox_c.c"
  "$ROOT/native/common/g2p.c"
  "$ROOT/native/common/bare/string.c"
)

echo "Building Approach 2A: Modern C23 + Standard WASM SIMD128..."
"$CLANG" "${COMMON_FLAGS[@]}" -msimd128 "${SRCS[@]}" "${LD_FLAGS[@]}" -o "$OUT/velox_c_simd128.wasm"

echo "Building Approach 2B: Modern C23 + WASM Relaxed SIMD..."
"$CLANG" "${COMMON_FLAGS[@]}" -msimd128 -mrelaxed-simd -DVELOX_RELAXED "${SRCS[@]}" "${LD_FLAGS[@]}" -o "$OUT/velox_c_relaxed.wasm"

if [ -f "$ROOT/native/wat-engine/kernels_simd128.wat" ]; then
  echo "Building Approach 1A: Hand-written WAT (Standard SIMD128) + Host..."
  "$WASM_TOOLS" parse "$ROOT/native/wat-engine/kernels_simd128.wat" -o "$OUT/wat_kernels_simd128.wasm"
  "$WASM_TOOLS" validate --features=simd "$OUT/wat_kernels_simd128.wasm"
  "$CLANG" "${COMMON_FLAGS[@]}" -msimd128 -DVELOX_WAT_KERNELS "${SRCS[@]}" "${LD_FLAGS[@]}" -Wl,--import-memory -o "$OUT/velox_wat_host_simd128.raw.wasm"
  "$WASM_OPT" -O4 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    "$OUT/velox_wat_host_simd128.raw.wasm" -o "$OUT/velox_wat_host_simd128.wasm"
  rm -f "$OUT/velox_wat_host_simd128.raw.wasm"
fi

if [ -f "$ROOT/native/wat-engine/kernels_relaxed.wat" ]; then
  echo "Building Approach 1B: Hand-written WAT (Relaxed SIMD) + Host..."
  "$WASM_TOOLS" parse "$ROOT/native/wat-engine/kernels_relaxed.wat" -o "$OUT/wat_kernels_relaxed.wasm"
  "$WASM_TOOLS" validate --features=simd,relaxed-simd "$OUT/wat_kernels_relaxed.wasm"
  "$CLANG" "${COMMON_FLAGS[@]}" -msimd128 -mrelaxed-simd -DVELOX_RELAXED -DVELOX_WAT_KERNELS "${SRCS[@]}" "${LD_FLAGS[@]}" -Wl,--import-memory -o "$OUT/velox_wat_host_relaxed.raw.wasm"
  "$WASM_OPT" -O4 --enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    "$OUT/velox_wat_host_relaxed.raw.wasm" -o "$OUT/velox_wat_host_relaxed.wasm"
  rm -f "$OUT/velox_wat_host_relaxed.raw.wasm"
fi

ls -lh "$OUT"/*.wasm
