#!/usr/bin/env bash
# Builds Animus on its own, with its tests. Usage: ./build.sh [clean] [debug] [test]
set -euo pipefail
cd "$(dirname "$0")"
BUILD_DIR=build TYPE=RelWithDebInfo CLEAN=0 TEST=0
for a in "$@"; do
  case "$a" in
    clean) CLEAN=1 ;; debug) TYPE=Debug ;; test) TEST=1 ;;
    *) echo "unknown option: $a (clean, debug, test)" >&2; exit 1 ;;
  esac
done
if [ "$CLEAN" = 1 ]; then rm -rf "$BUILD_DIR"; fi
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$TYPE"
cmake --build "$BUILD_DIR" -j"$(nproc)"
if [ "$TEST" = 1 ]; then ctest --test-dir "$BUILD_DIR" --output-on-failure; fi
