#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="$ROOT/.tools"
mkdir -p "$TOOLS"

WASI_VER="35"
WASI_DIR="$TOOLS/wasi-sdk-${WASI_VER}.0-x86_64-linux"
WASM_TOOLS_VER="1.264.0"
WASM_TOOLS_DIR="$TOOLS/wasm-tools-${WASM_TOOLS_VER}-x86_64-linux"
BINARYEN_VER="version_134.a"
BINARYEN_DIR="$TOOLS/binaryen-${BINARYEN_VER}"

if [ ! -x "$WASI_DIR/bin/clang" ]; then
  echo "Downloading wasi-sdk ${WASI_VER}.0..."
  curl -fsSL "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-${WASI_VER}/wasi-sdk-${WASI_VER}.0-x86_64-linux.tar.gz" | tar -xz -C "$TOOLS"
fi

if [ ! -x "$WASM_TOOLS_DIR/wasm-tools" ]; then
  echo "Downloading wasm-tools v${WASM_TOOLS_VER}..."
  curl -fsSL "https://github.com/bytecodealliance/wasm-tools/releases/download/v${WASM_TOOLS_VER}/wasm-tools-${WASM_TOOLS_VER}-x86_64-linux.tar.gz" | tar -xz -C "$TOOLS"
fi

if [ ! -x "$BINARYEN_DIR/bin/wasm-opt" ]; then
  echo "Downloading binaryen ${BINARYEN_VER}..."
  curl -fsSL "https://github.com/WebAssembly/binaryen/releases/download/${BINARYEN_VER}/binaryen-${BINARYEN_VER}-x86_64-linux.tar.gz" | tar -xz -C "$TOOLS"
fi

echo "Toolchains ready:"
"$WASI_DIR/bin/clang" --version | head -n 1
"$WASM_TOOLS_DIR/wasm-tools" --version
"$BINARYEN_DIR/bin/wasm-opt" --version
