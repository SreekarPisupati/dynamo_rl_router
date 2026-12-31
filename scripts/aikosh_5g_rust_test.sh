#!/usr/bin/env bash
# AIKosh 5GB (aikosh-5g) Rust compile & unit-test gate for dynamo-kv-router.
set -euo pipefail

export GPU_TIER="aikosh-5g"
export MAX_VRAM_MB="4200"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
DYNAMO_DIR="${DYNAMO_DIR:-$HOME/dynamo}"
PATCH="$ROOT_DIR/patches/dynamo-kv-router-straggler.patch"

echo "[aikosh-5g] Running standalone Rust unit tests on rust/straggler_scoring.rs..."
rustc --test -O "$ROOT_DIR/rust/straggler_scoring.rs" -o /tmp/straggler_scoring_test
/tmp/straggler_scoring_test

KV_REL=""
if [[ -d "$DYNAMO_DIR/lib/router/kv-router" ]]; then
  KV_REL="lib/router/kv-router"
elif [[ -d "$DYNAMO_DIR/lib/kv-router" ]]; then
  KV_REL="lib/kv-router"
fi

if [[ -n "$KV_REL" ]]; then
  echo "[aikosh-5g] Applying patch to $DYNAMO_DIR ($KV_REL) and running cargo test -p dynamo-kv-router --lib..."
  if (cd "$DYNAMO_DIR" && git apply --check "$PATCH" 2>/dev/null); then
    (cd "$DYNAMO_DIR" && git apply "$PATCH")
  else
    echo "[aikosh-5g] Patch did not apply cleanly (upstream drift or already applied); copying module and wiring mod entry directly."
    install -m 644 "$ROOT_DIR/rust/straggler_scoring.rs" "$DYNAMO_DIR/$KV_REL/src/straggler_scoring.rs"
    if ! grep -q "straggler_scoring" "$DYNAMO_DIR/$KV_REL/src/lib.rs"; then
      printf "\npub mod straggler_scoring;\npub use straggler_scoring::{select_straggler_aware_worker, StragglerRouterConfig, WorkerScoreInput};\n" >> "$DYNAMO_DIR/$KV_REL/src/lib.rs"
    fi
  fi
  (cd "$DYNAMO_DIR" && timeout 900 cargo test -p dynamo-kv-router --lib)
else
  echo "[aikosh-5g] Note: $DYNAMO_DIR not found; clone ai-dynamo/dynamo to run full workspace cargo test."
fi
