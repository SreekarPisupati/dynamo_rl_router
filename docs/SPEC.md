# P3 Specification: Dynamo KV-Aware RL Rollout Router & Stale-Prefix Simulator

## 1. Intent & Why
In group-based RL rollouts (e.g., GRPO with $G \in \{8, 16, 32\}$ rollouts per prompt), a group update blocks until all $G$ rollouts finish—so a single straggler determines group step latency ($p_{99}$). Existing LLM routers face a three-way tension:
1. **Pure prefix-sticky routing** overloads hot workers holding shared long prefixes (4K–32K tokens), creating severe queue-depth stragglers.
2. **Naive load balancing (round-robin / least-loaded)** destroys prefix cache hits, inflating prefill compute and TTFT.
3. **Synchronous step-boundary weight updates** invalidate stale KV blocks across workers (`pause → weight refresh → KV flush → resume`), causing post-refresh TTFT spikes and radix-tree cold-start transients.

Project 3 builds a **Mooncake-format GRPO trace generator**, a **discrete-event FPM/prefix-cache simulator** modeling NVIDIA Dynamo's `get_overlap_scores` and `/select_and_reserve` across aggregated and disaggregated (`1P3D`–`3P1D`) pools, and a **standalone Rust scoring module plus proposed `dynamo-kv-router` patch** targeting `ai-dynamo/dynamo` (`lib/router/kv-router`, `dynamo#17439`, `DEP #15457`). Local simulation, standalone Rust unit tests, and a full-workspace `cargo test -p dynamo-kv-router --lib` run with the patch applied (WSL2, 160 passed) are complete; live GPU calibration is still pending.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Mooncake GRPO Trace Generator:** Emit standard `kvcache-ai/Mooncake` JSONL traces (`timestamp`, `input_length`, `output_length`, `hash_ids`) plus a companion lifecycle event stream (`step_flush`, `worker_kill`) covering:
  - Group sizes $G \in \{8, 16, 32\}$, shared prefixes of 4K–32K tokens, heavy-tailed completion lengths, and bimodal agentic bursts.
- **Discrete-Event FPM/Prefix-Cache Simulator:**
  - Model worker radix-tree KV caches (configurable block size, LRU eviction), continuous batching prefill/decode queues, and atomic `/select_and_reserve` leases + `get_overlap_scores` queries.
  - Implement and ablate routing policies: `round_robin`, `cache_sticky`, `queue_only`, and **`straggler_aware`** (balancing prefix-cache overlap, active queue depth, and remaining group completion pressure).
  - Support disaggregated pool sweeps (`1P3D`, `2P2D`, `3P1D`, plus aggregated baseline) and lifecycle drills (`pause → weight refresh → KV flush → resume → mid-step SIGKILL worker failover`).
  - Output Pareto frontiers of **prefix-hit-rate vs. $p_{99}$ group completion latency**, post-flush TTFT spike (ms), and failover recovery time (s).
- **Rust `dynamo-kv-router` Patch + AIKosh Bundles:**
  - Clean, unit-tested Rust patch against `ai-dynamo/dynamo` (`lib/router/kv-router`) adding the straggler-aware scoring module; it compiles and passes crate tests in the full workspace, and is not yet wired into `select_and_reserve`.
  - Prepared `aikosh-5g` (standalone `rustc --test`, then `cargo test` when a Dynamo checkout exists) and `aikosh-20g` (2-worker vLLM sleep/reset/wake timing + SIGKILL health-check drill) execution scripts; the full-workspace `cargo test` was also run locally in WSL2.

### Non-Goals
- Training an actual RL policy or modifying vLLM/SGLang CUDA attention kernels.
- Compiling `ai-dynamo/dynamo` natively on Windows (handled on `aikosh-5g` / Linux).
- Full cluster-wide Kubernetes/Envoy deployment (live validation targets 2-worker `aikosh-20g` or spot nodes).

### Anti-Goals
- Hardcoding Linux-only imports (`nixl`, `nccl`, `vllm`, `sglang`, `zmq`) at import time in the Windows Python package.
- Reporting simulated FPM numbers as live GPU measurements (every metric must carry its `04-evidence-policy.md` tag: **Measured**, **Reproduced**, **Analytical**, or **Projected**).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. Python-first local simulator + Rust patch/bundle for Linux** | Build Mooncake trace gen, discrete-event FPM/prefix-cache simulator, ablations, and `pytest` suite natively in Python on Windows; deliver a standalone Rust scoring module + proposed `dynamo-kv-router` patch with AIKosh scripts (`aikosh-5g` standalone `rustc --test` run; live vLLM script unrun). | Zero Windows build friction; fast local iteration & Pareto sweeps; standalone Rust unit tests passed on `aikosh-5g` Linux, and the patch compiled and passed crate tests in a WSL2 Dynamo checkout. | **Selected** |
| **2. Rust-first on Windows** | Install `rustup` on Windows, clone `ai-dynamo/dynamo`, and build `dynamo-kv-router` + `dynamo-mocker` natively on Windows first. | Exercises Rust types locally, but risks Windows C-binding / Linux-crate friction in Dynamo's workspace before any trace/sweep results exist. | Rejected |

---

## 4. Hardware Tier & Evidence Contract (`gpu-tier-gate`)

| Tier | Environment | Role in P3 | Peak VRAM Budget |
|---|---|---|---|
| `local-4050` / `cpu-fallback` | Windows, RTX 4050 6 GB (SM 8.9); WSL2 Ubuntu 24.04 for Rust | Trace generator, discrete-event FPM/prefix-cache simulator, P:D & policy Pareto sweeps, `pytest` + `verify_tier.py --tier auto` (run); Rust workspace patch check in WSL2 (`cargo test -p dynamo-kv-router --lib`, 160 passed at `5386f0b`). | `0 MB` GPU (CPU discrete-event; `< 4800 MB` cap) |
| `aikosh-5g` | Linux, A100 MIG `1g.5gb` | Standalone `rustc --test rust/straggler_scoring.rs` ran (2 passed); full `ai-dynamo/dynamo` workspace `cargo test` passed locally in WSL2, not rerun on AIKosh (repo was absent on the box). | `< 4200 MB` |
| `aikosh-20g` / `spot-h100-b200` | Linux, A100 MIG `3g.20gb` / Spot | 2-worker vLLM sleep/reset/wake timing + SIGKILL health check (`scripts/aikosh_20g_live_cal.sh`); full Dynamo/SGLang FPM calibration not yet implemented. Script prepared, not executed; no live numbers reported. | `< 18000 MB` (`aikosh-20g`) |

---

## 5. Architecture & Component Design

### 5.1 Mooncake GRPO Trace Generator (`src/p3_router/trace_gen.py`)
- **Output format:**
  - Primary JSONL (`*.jsonl`): strict `kvcache-ai/Mooncake` fields (`timestamp`, `input_length`, `output_length`, `hash_ids`), with configurable `block_size` (default `512` tokens, also supporting `16`/`64` for fine-grained radix tests).
  - Companion RL metadata / lifecycle JSONL (`*.events.jsonl`) or optional sidecar fields (`request_id`, `group_id`, `step_id`, `event_type`: `request | step_flush | worker_kill | worker_recover`) so standard Mooncake consumers ignore metadata while our simulator replays group barriers and lifecycle faults.
- **Workload distributions:**
  - **Shared prefixes:** `4096`–`32768` tokens per prompt group, hashed deterministically into cumulative block `hash_ids`.
  - **Group rollouts:** $G \in \{8, 16, 32\}$ rollouts per prompt arriving within a configurable burst window.
  - **Heavy-tailed completions:** Log-normal / Pareto output lengths to induce realistic stragglers within each group.
  - **Bimodal agentic bursts:** Mixture of short tool-call turns and long reasoning turns, plus synchronous step-boundary `step_flush` events after all $G$ rollouts in a step complete.

### 5.2 Discrete-Event FPM/Prefix-Cache Simulator (`src/p3_router/simulator.py`, `fpm.py`, `radix.py`)
- **FPM Analytical Timing Model (`fpm.py`):**
  - Analytical (hand-set defaults, not yet calibrated against live vLLM/SGLang) per-iteration forward-pass latency model:
    - $\text{TTFT} = t_{\text{queue}} + t_{\text{prefill}}(\text{uncached\_tokens}) + t_{\text{kv\_transfer}}$ (non-zero when disaggregated P→D handoff occurs).
    - $\text{TPOT} = \alpha + \beta \cdot \text{active\_decode\_tokens} + \gamma \cdot \text{active\_seqs}$ (linear/piecewise-linear batching model, tunable from live FPM logs).
- **Worker & Radix Cache Model (`radix.py`):**
  - Per-worker block-level radix/prefix cache with configurable capacity (`num_gpu_blocks`) and LRU eviction.
  - Exposes `get_overlap_scores(hash_ids)` returning matched block counts per worker, and atomic `select_and_reserve(req, worker_id)` booking active prefill/decode slots and KV blocks.
  - Supports **aggregated** workers and **disaggregated** `P` (prefill) + `D` (decode) pools (`1P3D`, `2P2D`, `3P1D`) with P-to-D KV transfer delay.
- **Lifecycle & Fault Injection:**
  - `step_flush`: Pauses ingress, simulates weight-refresh duration $T_{\text{refresh}}$, clears/invalidates stale KV radix blocks across workers, and resumes—capturing post-flush TTFT spike (ms) and radix-tree warm-up convergence.
  - `worker_kill`: Simulates mid-step `SIGKILL` of a worker, drops its in-flight reservations/cache, re-dispatches affected requests, and records failover re-dispatch time (SIGKILL to retried prefill start) and failover recovery time (SIGKILL to last retried request finish).

### 5.3 Straggler-Aware Routing Policy (`src/p3_router/router.py`)
Policies evaluated under identical traces:
1. `round_robin`: Cycles workers uniformly.
2. `cache_sticky`: Maximizes `overlap_blocks` (breaks ties by lowest queue depth).
3. `queue_only`: Minimizes active queue depth / estimated wait time.
4. `straggler_aware`: Scores each candidate worker $w$ for request $r$ in group $g$:
   $$\text{Score}(w, r) = \lambda_{\text{cache}} \cdot \hat{c}_{\text{saved}}(w, r) - \lambda_{\text{queue}} \cdot \hat{q}_{\text{wait}}(w) - \lambda_{\text{group}} \cdot P_{\text{tail}}(g) \cdot \hat{q}_{\text{wait}}(w)$$
   where $\hat{c}_{\text{saved}}$ is normalized prefix-cache prefill savings from `get_overlap_scores`, $\hat{q}_{\text{wait}}$ is normalized queued + in-flight token/sequence load, and $P_{\text{tail}}(g) = \min(1, N_{\text{dispatched}}(g)/G) \in [0, 1]$ is the group tail-completion pressure. At group start ($P_{\text{tail}} \approx 0$), shared-prefix cache affinity dominates; as the group fills up ($P_{\text{tail}} \to 1$), queue balance dominates to prevent head-of-line blocking. Simulator workers also accept per-worker speed multipliers (`worker_speeds`) and per-worker prefill slots (`max_prefill_concurrency`).

### 5.4 Builder Decisions (Locked)
- **Stateless `group_pressure` in Rust:** the scoring module takes `group_pressure: Option<f64>` per request rather than maintaining stateful group tables inside `lib/router/kv-router`; wiring it into `select_and_reserve` / `RouterConfig` is still to be done.
- **Disaggregated `1P3D`–`3P1D` ownership:** Two-stage `P` → `D` handoff. `P` workers own prefix radix caches (`get_overlap_scores`) and retain prefix blocks after KV transfer; `D` workers are scheduled by active decode load (`active_seqs` / KV blocks used).
- **Lifecycle fault semantics:** `step_flush` drains in-flight rollouts at the synchronous GRPO step barrier before pausing, refreshing weights, and flushing KV radix caches. Mid-step `worker_kill` (`SIGKILL`) re-dispatches affected requests to surviving $N-1$ workers (re-prefilling `prompt + generated_so_far`); failover re-dispatch time is measured from `SIGKILL` to retried prefill start, and failover recovery time from `SIGKILL` to the last retried request finishing.
- **Live `aikosh-20g` target:** `scripts/aikosh_20g_live_cal.sh` runs 2 vLLM workers through `sleep` / `reset_prefix_cache` / `wake_up` timing and a SIGKILL health-check drill. Full Dynamo FPM timing calibration is future work. `aikosh-5g` ran the standalone Rust unit tests; the patch was then applied to a local WSL2 `ai-dynamo/dynamo` clone (`5386f0b`) where `cargo test -p dynamo-kv-router --lib` passed 160 tests.

### 5.5 Rust `dynamo-kv-router` Patch & Linux Verification (`patches/`, `scripts/`)
- **Patch (`patches/dynamo-kv-router-straggler.patch`):**
  - Adds `straggler_scoring` to `lib/router/kv-router` and re-exports `select_straggler_aware_worker`, `StragglerRouterConfig`, and `WorkerScoreInput`; the scoring function takes `group_pressure: Option<f64>` and reduces to cache-vs-queue scoring when it is `None` or `0.0`. The patch does not yet modify `select_and_reserve` / `RouterConfig`. Verified in a local WSL2 clone of `ai-dynamo/dynamo` at `5386f0b`: `git apply --check` passed and `cargo test -p dynamo-kv-router --lib` passed 160 tests (2 `straggler_scoring`).
  - `rust/straggler_scoring.rs` includes two `#[cfg(test)]` unit tests (cache affinity at group start vs. queue at tail; zero-pressure equivalence to default scoring).
- **Remote Tier Scripts:**
  - `scripts/aikosh_5g_rust_test.sh`: Runs standalone `rustc --test rust/straggler_scoring.rs`; if a Dynamo checkout exists at `$DYNAMO_DIR`, applies `patches/dynamo-kv-router-straggler.patch` to `lib/router/kv-router` (falling back to copying the module for pre-move checkouts) and runs `cargo test -p dynamo-kv-router --lib` with `GPU_TIER=aikosh-5g MAX_VRAM_MB=4200`.
  - `scripts/aikosh_20g_live_cal.sh`: Launches 2 vLLM workers (`GPU_TIER=aikosh-20g MAX_VRAM_MB=18000`), times `sleep` / `reset_prefix_cache` / `wake_up`, and runs a SIGKILL worker health-check drill. It does not yet run Dynamo or compute FPM-vs-live calibration error.

---

## 6. Verification & Proof Bar
- **Local (`local-4050` / `cpu-fallback`):**
  - `pytest` passes all unit & property tests (Mooncake schema validity, radix LRU + `step_flush` invalidation, `/select_and_reserve` conservation, `straggler_aware` beating `cache_sticky` on $p_{99}$ group latency under skewed load, `SIGKILL` failover completion).
  - `python .agents/skills/gpu-tier-gate/scripts/verify_tier.py --tier auto` exits `0`.
  - Sweeps emit Pareto data (`results/pareto_sweep.csv`, `results/lifecycle_drills.json`) and summary tables tagged `Analytical` / `Simulated`.
- **Rust workspace check (WSL2 Ubuntu 24.04 on the local RTX 4050 laptop):**
  - `git apply --check` passed on `ai-dynamo/dynamo` `5386f0b`; after applying the patch, `cargo test -p dynamo-kv-router --lib` passed 160 tests including the 2 `straggler_scoring` tests (Rust 1.96.1). Log: `results/local_wsl/p3_rust_test.log`.
- **Cloud (`aikosh-5g` & `aikosh-20g`) - pending:**
  - Standalone `rustc --test rust/straggler_scoring.rs` passed 2 tests on `aikosh-5g` (`results/aikosh_5g/p3_rust_test.log`); the full workspace `cargo test` has not been rerun on AIKosh (no Dynamo checkout there yet).
  - Live FPM calibration error (%), post-flush TTFT spike (ms), and `SIGKILL` failover recovery time (s) have not been measured yet; all reported numbers remain Analytical/Simulated.

---

## 7. Left to the Builder
- Exact package layout under `c:\dev\p3-dynamo-rl-router` (`pyproject.toml`, `src/p3_router/`, `tests/`, `patches/`, `scripts/`).
- Hyperparameter grid defaults for $(\lambda_{\text{cache}}, \lambda_{\text{queue}}, \lambda_{\text{group}})$ in the Pareto sweep.
- Pinned `ai-dynamo/dynamo` commit SHA used for the local workspace check: `5386f0b4a176f91b5bf8b94ee96afe0a4f1f5040` (crate at `lib/router/kv-router`); re-pin when upstream moves.
