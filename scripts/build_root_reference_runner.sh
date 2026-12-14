#!/usr/bin/env bash
set -euo pipefail

ROOT_TAG="${1:-v6-36-08}"
ROOT_REF_DIR="${ROOT_REF_DIR:-third_party/root_ref}"
ROOT_BUILD_DIR="${ROOT_BUILD_DIR:-third_party/root_ref_build/minuit2}"
RUNNER_BUILD_DIR="${RUNNER_BUILD_DIR:-third_party/root_ref_build/ref_runner}"
ROOT_CMAKE_EXTRA_ARGS="${ROOT_CMAKE_EXTRA_ARGS:-}"
RUNNER_CMAKE_EXTRA_ARGS="${RUNNER_CMAKE_EXTRA_ARGS:-}"
# Release compiler flags of both builds. A second value measures ROOT's own spread.
ROOT_OPT_FLAGS="${ROOT_OPT_FLAGS:--O3 -DNDEBUG}"

REPO_URL="https://github.com/root-project/root.git"

mkdir -p "$(dirname "$ROOT_REF_DIR")"

BUILD_JOBS=(-j)
if [[ -n "${ROOT_EXPECTED_COMMIT:-}" ]]; then
  if [[ ! -d "$ROOT_REF_DIR/.git" ]]; then
    git clone --depth=1 --filter=blob:none --single-branch --branch "$ROOT_TAG" \
      --no-checkout "$REPO_URL" "$ROOT_REF_DIR"
  else
    git -C "$ROOT_REF_DIR" fetch --depth=1 --no-tags --force origin \
      "refs/tags/$ROOT_TAG:refs/tags/$ROOT_TAG"
  fi
  ROOT_COMMIT=$(git -C "$ROOT_REF_DIR" rev-parse "refs/tags/$ROOT_TAG^{commit}")
  if [[ "$ROOT_COMMIT" != "$ROOT_EXPECTED_COMMIT" ]]; then
    echo "ROOT $ROOT_TAG is $ROOT_COMMIT, expected $ROOT_EXPECTED_COMMIT" >&2
    exit 1
  fi
  BUILD_JOBS=(--parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-3}")
else
  if [[ ! -d "$ROOT_REF_DIR/.git" ]]; then
    git clone --filter=blob:none --no-checkout "$REPO_URL" "$ROOT_REF_DIR"
  fi
  git -C "$ROOT_REF_DIR" fetch --tags --force origin "$ROOT_TAG"
  ROOT_COMMIT="$ROOT_TAG"
fi

git -C "$ROOT_REF_DIR" sparse-checkout init --no-cone
# Standalone Minuit2 references these paths in ROOT tree layout.
git -C "$ROOT_REF_DIR" sparse-checkout set \
  /math/minuit2 \
  /math/mathcore/inc/Fit \
  /math/mathcore/inc/Math \
  /math/mathcore/src \
  /core/foundation/inc/ROOT \
  /rootx/src/rootx.cxx \
  /LICENSE \
  /LGPL2_1.txt

git -C "$ROOT_REF_DIR" checkout -f "$ROOT_COMMIT"

rm -rf "$ROOT_BUILD_DIR"
cmake -S "$ROOT_REF_DIR/math/minuit2" -B "$ROOT_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="$ROOT_OPT_FLAGS" -Dminuit2_inroot=ON -Dminuit2_standalone=ON ${ROOT_CMAKE_EXTRA_ARGS} \
  -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
cmake --build "$ROOT_BUILD_DIR" --target Minuit2 "${BUILD_JOBS[@]}"

ROOT_BUILD_DIR_ABS="$(cd "$ROOT_BUILD_DIR" && pwd)"

rm -rf "$RUNNER_BUILD_DIR"
cmake -S tools/ref_runner_cpp -B "$RUNNER_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="$ROOT_OPT_FLAGS" -DMinuit2_DIR="$ROOT_BUILD_DIR_ABS" ${RUNNER_CMAKE_EXTRA_ARGS} \
  -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
cmake --build "$RUNNER_BUILD_DIR" --target ref_runner "${BUILD_JOBS[@]}"

echo "$RUNNER_BUILD_DIR/ref_runner"
