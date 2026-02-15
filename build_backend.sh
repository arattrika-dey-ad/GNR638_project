#!/usr/bin/env bash
set -euo pipefail

# Build the C++ backend as a shared library.
# macOS: produces mydl/conv_backend.dylib
# Linux: produces mydl/conv_backend.so

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP="${ROOT_DIR}/mydl/cpp/conv_backend.cpp"
OUT_DIR="${ROOT_DIR}/mydl"

UNAME="$(uname -s)"
if [[ "$UNAME" == "Darwin" ]]; then
  OUT="${OUT_DIR}/conv_backend.dylib"
  CXX="${CXX:-clang++}"
  $CXX -O3 -std=c++17 -shared -fPIC "$CPP" -o "$OUT"
  echo "✅ Built: $OUT"
else
  OUT="${OUT_DIR}/conv_backend.so"
  CXX="${CXX:-g++}"
  $CXX -O3 -std=c++17 -shared -fPIC "$CPP" -o "$OUT"
  echo "✅ Built: $OUT"
fi
