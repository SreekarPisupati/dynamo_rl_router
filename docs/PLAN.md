# P3 Implementation Plan: Dynamo KV-Aware RL Rollout Router & Stale-Prefix Simulator

> **For agentic workers:** Follow `test-driven-development` and `verification-before-completion` for each task.

**Goal:** Build a Mooncake-format GRPO trace generator, a discrete-event FPM/prefix-cache simulator with straggler-aware KV routing and disaggregated P:D / lifecycle drills, and a standalone Rust scoring module plus proposed `dynamo-kv-router` patch with AIKosh Linux verification scripts.

**Architecture:** Python 3.13 package `p3_router` implements the Mooncake JSONL trace generator, block-level radix-tree KV cache, FPM timing model, discrete-event simulator (`select_and_reserve`, `get_overlap_scores`, `1P3D`–`3P1D`, `step_flush`, `worker_kill`), and Pareto sweep CLI. A standalone Rust scoring module (`rust/straggler_scoring.rs`) plus proposed patch (`patches/dynamo-kv-router-straggler.patch`) ports the `straggler_aware` scoring rule into `ai-dynamo/dynamo` (`lib/router/kv-router`), paired with `aikosh-5g` (standalone `rustc --test` run; local WSL2 full-workspace `cargo test -p dynamo-kv-router --lib` passed 160 tests at `5386f0b`) and `aikosh-20g` (2-worker vLLM sleep/reset/wake + SIGKILL health check, unrun) shell scripts.

**Tech Stack:** Python 3.13, `pytest`, Rust (`dynamo-kv-router` patch), Bash scripts for AIKosh Linux tiers.

**Spec:** [SPEC.md](file:///c:/dev/p3-dynamo-rl-router/docs/SPEC.md)

## GPU Tier Gate Pre-Code Contract
- **Target tier:** `local-4050` / `cpu-fallback` (Windows local; run; WSL2 Ubuntu 24.04 ran the Rust workspace patch check, 160 passed), `aikosh-5g` (standalone Rust `rustc --test`, run; full-workspace `cargo test` run locally in WSL2, not rerun on AIKosh), `aikosh-20g` (2-worker vLLM lifecycle script prepared, unrun).
- **Tensor shapes & dtypes:** Discrete-event simulator operates on integer token/block counts (`int64`) and float latencies (`float64`); no GPU tensor allocations locally.
- **Batch bounds:** Local trace sweeps capped at `G <= 32`, `num_groups <= 200`, `num_workers <= 16` (`B <= 16` equivalent).
- **Peak VRAM estimate:** `0 MB` GPU locally (`< 4800 MB` `local-4050` cap); `< 4200 MB` on `aikosh-5g`; `< 18000 MB` on `aikosh-20g`.
- **Exact numerical tolerance:** Deterministic seed reproducibility (`atol=0.0` on discrete counts/hashes, `rtol=1e-9` on float latencies).

## Global Constraints
- Zero Linux-only imports (`nixl`, `nccl`, `vllm`, `sglang`, `zmq`) at import time in `p3_router`.
- Every reported metric carries an `04-evidence-policy.md` tag (`Measured`, `Reproduced`, `Analytical`, or `Projected`).
- `python c:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto` must exit `0`.

## Tasks

### Task 1: Package Scaffold & Mooncake GRPO Trace Generator (`trace_gen.py`)
- **Files:** `pyproject.toml`, `src/p3_router/__init__.py`, `src/p3_router/trace_gen.py`, `tests/test_trace_gen.py`
- **Tests:** Mooncake JSONL schema (`timestamp`, `input_length`, `output_length`, `hash_ids`), shared prefix block-hash identity across group rollouts ($G \in \{8, 16, 32\}$), heavy-tailed completion variance, bimodal agentic bursts, and synchronous `step_flush` / `worker_kill` lifecycle events.

### Task 2: Radix-Tree KV Cache & FPM Analytical Timing Model (`radix.py`, `fpm.py`)
- **Files:** `src/p3_router/radix.py`, `src/p3_router/fpm.py`, `tests/test_radix_fpm.py`
- **Tests:** `get_overlap_scores` exact block-prefix matching, LRU eviction under `num_gpu_blocks` capacity, `invalidate_all()` on `step_flush`, FPM TTFT/TPOT monotonicity and P→D transfer cost.

### Task 3: Discrete-Event Simulator & Routing Policies (`router.py`, `simulator.py`)
- **Files:** `src/p3_router/router.py`, `src/p3_router/simulator.py`, `tests/test_simulator.py`
- **Tests:** Atomic `/select_and_reserve` booking & release conservation, `round_robin` vs `cache_sticky` vs `queue_only` vs `straggler_aware` ($P_{\text{tail}}(g) = N_{\text{finished}}/G$), `straggler_aware` beating `cache_sticky` on $p_{99}$ group latency under skewed load, `1P3D`–`3P1D` disaggregated pools, `step_flush` post-flush TTFT spike, and `SIGKILL` worker failover recovery.

### Task 4: Pareto Sweep CLI & Ablation Artifacts (`sweep.py`, `results/`)
- **Files:** `src/p3_router/sweep.py`, `tests/test_sweep.py`, `results/pareto_sweep.csv`, `results/lifecycle_drills.json`, `results/SUMMARY.md`
- **Tests:** End-to-end CLI generates deterministic Pareto CSV + lifecycle JSON + tagged `SUMMARY.md`.

### Task 5: Rust `dynamo-kv-router` Patch & AIKosh Linux Bundles (`patches/`, `scripts/`)
- **Files:** `patches/dynamo-kv-router-straggler.patch`, `scripts/aikosh_5g_rust_test.sh`, `scripts/aikosh_20g_live_cal.sh`, `README.md`
- **Tests:** Verify patch syntax/diff headers and run `pytest` + `verify_tier.py --tier auto`. Patch applied cleanly to `ai-dynamo/dynamo` `5386f0b` in WSL2; `cargo test -p dynamo-kv-router --lib` passed 160 tests (2 `straggler_scoring`).
