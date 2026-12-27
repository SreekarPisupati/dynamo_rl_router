#!/usr/bin/env bash
# AIKosh 5GB (aikosh-5g) Rust compile & unit-test gate for dynamo-kv-router.
set -euo pipefail

export GPU_TIER="aikosh-5g"
export MAX_VRAM_MB="4200"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
DYNAMO_DIR="${DYNAMO_DIR:-$HOME/dynamo}"

echo "[aikosh-5g] Running standalone Rust unit tests on rust/straggler_scoring.rs..."
rustc --test -O "$ROOT_DIR/rust/straggler_scoring.rs" -o /tmp/straggler_scoring_test
/tmp/straggler_scoring_test

if [[ -d "$DYNAMO_DIR/lib/kv-router" ]]; then
  echo "[aikosh-5g] Applying patch to $DYNAMO_DIR and running cargo test -p dynamo-kv-router..."
  cp "$ROOT_DIR/rust/straggler_scoring.rs" "$DYNAMO_DIR/lib/kv-router/src/straggler_scoring.rs"
  if ! grep -q "straggler_scoring" "$DYNAMO_DIR/lib/kv-router/src/lib.rs"; then
    printf "\npub mod straggler_scoring;\npub use straggler_scoring::{select_straggler_aware_worker, StragglerRouterConfig, WorkerScoreInput};\n" >> "$DYNAMO_DIR/lib/kv-router/src/lib.rs"
  fi
  (cd "$DYNAMO_DIR" && timeout 900 cargo test -p dynamo-kv-router)
else
  echo "[aikosh-5g] Note: $DYNAMO_DIR not found; clone ai-dynamo/dynamo to run full workspace cargo test."
fi
