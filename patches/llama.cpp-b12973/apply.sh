#!/bin/bash
# Apply the Qwen4 Metal kernel patch series to llama.cpp (commit 59b716523, build b12973) and build llama-server.
# Usage: apply.sh [LLAMA_CPP_DIR] [BUILD_DIR]
#   LLAMA_CPP_DIR  an existing llama.cpp git checkout, or a path to clone into (default: ./llama.cpp)
#   BUILD_DIR      where CMake builds (default: <LLAMA_CPP_DIR>/build-qwen4-metal)
# Optional env:
#   APPLY_TARGETS  space-separated CMake targets to build (default: "llama-server")
# Needs: macOS on Apple Silicon, Xcode Command Line Tools (clang, Metal), git, cmake; ninja is used if installed.
# The checkout is switched to a new branch "qwen4-tuned-b12973" at commit 59b716523 and must be clean.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIG_PWD="$(pwd)"
SRC_ARG="${1:-./llama.cpp}"
BUILD_ARG="${2:-}"
BASE_COMMIT=59b716523f1ba73be12a9f0f51eb4c072b7fa523
BRANCH=qwen4-tuned-b12973

resolve_from_orig() {
  case "$1" in
    /*) printf '%s
' "$1" ;;
    *)  printf '%s/%s
' "$ORIG_PWD" "$1" ;;
  esac
}

SRC="$(resolve_from_orig "$SRC_ARG")"
if [ -n "$BUILD_ARG" ]; then
  BUILD="$(resolve_from_orig "$BUILD_ARG")"
else
  BUILD="$SRC/build-qwen4-metal"
fi

if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
fi
SRC="$(cd "$SRC" && pwd)"

cd "$SRC"
[ -z "$(git status --porcelain)" ] || { echo "$SRC has uncommitted changes; use a clean checkout" >&2; exit 1; }
git rev-parse --verify -q "$BASE_COMMIT^{commit}" >/dev/null || git fetch origin "$BASE_COMMIT"
git checkout -q -b "$BRANCH" "$BASE_COMMIT"
# git am needs a committer identity; the patches keep their own authors and Written-by trailers
git config user.name  >/dev/null || export GIT_COMMITTER_NAME="${GIT_COMMITTER_NAME:-llama.cpp patch applier}"
git config user.email >/dev/null || export GIT_COMMITTER_EMAIL="${GIT_COMMITTER_EMAIL:-applier@localhost}"
git am "$HERE"/00*.patch
echo "applied $(git rev-list --count "$BASE_COMMIT..HEAD") patches on ${BASE_COMMIT:0:9}; head $(git rev-parse --short HEAD)"

GEN=(); command -v ninja >/dev/null && GEN=(-G Ninja)
cmake -S "$SRC" -B "$BUILD" "${GEN[@]}"   -DCMAKE_BUILD_TYPE=Release   -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON   -DCMAKE_INSTALL_RPATH=@loader_path
# shellcheck disable=SC2206
TARGETS=(${APPLY_TARGETS:-llama-server})
cmake --build "$BUILD" --target "${TARGETS[@]}" -j"$(sysctl -n hw.ncpu)"
"$BUILD/bin/llama-server" --version
echo "built $BUILD/bin/llama-server"
