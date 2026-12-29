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

WAT_ASM="$ROOT/scripts/wat-assemble.mjs"

if [ -f "$ROOT/native/wat-engine/simd128.wat" ]; then
  echo "Building Approach 1A: Hand-written Modular WAT (Standard SIMD128) + Host..."
  node "$WAT_ASM" "$ROOT/native/wat-engine/simd128.wat" | "$WASM_TOOLS" parse - -o "$OUT/wat_kernels_simd128.wasm"
  "$WASM_TOOLS" validate --features=simd "$OUT/wat_kernels_simd128.wasm"
  "$CLANG" "${COMMON_FLAGS[@]}" -msimd128 -DVELOX_WAT_KERNELS "${SRCS[@]}" "${LD_FLAGS[@]}" -Wl,--import-memory -o "$OUT/velox_wat_host_simd128.wasm"
fi

if [ -f "$ROOT/native/wat-engine/relaxed.wat" ]; then
  echo "Building Approach 1B: Hand-written Modular WAT (Relaxed SIMD) + Host..."
  node "$WAT_ASM" "$ROOT/native/wat-engine/relaxed.wat" | "$WASM_TOOLS" parse - -o "$OUT/wat_kernels_relaxed.wasm"
  "$WASM_TOOLS" validate --features=simd,relaxed-simd "$OUT/wat_kernels_relaxed.wasm"
  "$CLANG" "${COMMON_FLAGS[@]}" -msimd128 -mrelaxed-simd -DVELOX_RELAXED -DVELOX_WAT_KERNELS "${SRCS[@]}" "${LD_FLAGS[@]}" -Wl,--import-memory -o "$OUT/velox_wat_host_relaxed.wasm"
fi

ls -lh "$OUT"/*.wasm
