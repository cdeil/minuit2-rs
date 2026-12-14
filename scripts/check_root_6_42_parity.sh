#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT_TAG=v6-42-00
ROOT_COMMIT=ee60383227ba1b4eae87494b483c1c274c06b204
REPORT_DIR="$PWD/target/root-$ROOT_TAG"
export ROOT_REF_DIR="${ROOT_REF_DIR:-$REPORT_DIR/source}"
export ROOT_BUILD_DIR="${ROOT_BUILD_DIR:-$REPORT_DIR/minuit2}"
export RUNNER_BUILD_DIR="${RUNNER_BUILD_DIR:-$REPORT_DIR/runner}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-3}"

ROOT_EXPECTED_COMMIT="$ROOT_COMMIT" scripts/build_root_reference_runner.sh "$ROOT_TAG"
cmake --build "$RUNNER_BUILD_DIR" --target analytical_curvature_probe
"$RUNNER_BUILD_DIR/analytical_curvature_probe"

# Apply the existing workload tolerances and waivers without recalibration.
# Give the new comparison its own manifest with the actual runner provenance.
WORKLOADS="$REPORT_DIR/workloads.json"
mkdir -p "$REPORT_DIR"
python3 -I - "$WORKLOADS" "$ROOT_TAG" "$ROOT_COMMIT" <<'PYTHON'
import json
from pathlib import Path
import sys

output, tag, commit = sys.argv[1:]
manifest = json.loads(Path("verification/workloads/root_minuit2_v6_36_08.json").read_text())
manifest["reference"].update(tag=tag, commit=commit)
Path(output).write_text(json.dumps(manifest, indent=2) + "\n")
PYTHON

python3 -I scripts/compare_ref_vs_rust.py --workloads "$WORKLOADS" \
    --ref-bin "$RUNNER_BUILD_DIR/ref_runner" \
    --rust-cmd 'cargo run --quiet --locked --no-default-features --bin ref_compare_runner -- --workload' \
    --report-dir "$REPORT_DIR" --fail-on-mismatch
python3 -I scripts/parity_ulp.py --workloads "$WORKLOADS" \
    --ref-dir "$REPORT_DIR/raw/ref" --rust-dir "$REPORT_DIR/raw/rust" \
    --report "$REPORT_DIR/parity_ulp.json"
cargo test --locked --no-default-features --test analytical_seed_g2 --test bounded_analytic_curvature
cargo test --locked --no-default-features --lib seed_escape_keeps_hessian_g2
