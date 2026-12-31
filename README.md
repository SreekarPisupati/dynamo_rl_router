# P3: Dynamo KV-Aware RL Rollout Router & Stale-Prefix Simulator

A discrete-event simulator and routing-policy testbed for the GRPO rollout problem in
`ai-dynamo/dynamo` (`lib/router/kv-router`, #17439, DEP #15457; upstream moved the crate under
`lib/router/`): prefix-cache affinity vs queue-depth
balance, P:D disaggregation, and step-boundary KV invalidation.

I built this because in group-based RL every group step waits for its slowest rollout, so a
router that maximizes prefix hits can still lose badly if it piles a whole group onto one
worker. The repo gives a reproducible Mooncake-format trace, a radix-cache + FPM latency
simulator, four routing policies, lifecycle drills, and a Rust scoring function proposed for
`lib/router/kv-router`.

## What is in the repo

- `src/p3_router/trace_gen.py` - Mooncake JSONL trace generator (`timestamp`, `input_length`,
  `output_length`, `hash_ids`) plus RL lifecycle events (`step_flush`, `worker_kill`).
- `src/p3_router/radix.py` - per-worker prefix radix tree with LRU eviction and
  `get_overlap_scores`.
- `src/p3_router/fpm.py` - analytical FPM model for TTFT, TPOT, and P->D KV transfer.
- `src/p3_router/router.py` - `round_robin`, `cache_sticky`, `queue_only`, `straggler_aware`.
- `src/p3_router/simulator.py` - discrete-event simulator: per-worker prefill slots
  (`max_prefill_concurrency`), worker speed multipliers, `1P3D`-`3P1D` pools, step flush,
  mid-step `SIGKILL` failover with retry.
- `src/p3_router/sweep.py` - regenerates `results/pareto_sweep.csv`, `policy_summary.csv`,
  `lifecycle_drills.json`, and `SUMMARY.md`.
- `scripts/plot_results.py` - redraws the figures under `results/figures/`.
- `rust/straggler_scoring.rs` and `patches/dynamo-kv-router-straggler.patch` - the scoring
  function + two unit tests, and a proposed patch against `lib/router/kv-router`.
- `scripts/aikosh_5g_rust_test.sh`, `scripts/aikosh_20g_live_cal.sh` - Linux tier bundles.

## Results (Analytical/Simulated)

Everything in this section comes from the local discrete-event simulator, 5 seeds (42-46),
mean across seeds for prefix-hit rate and TTFT, median for p99 group latency. FPM constants are
hand-set analytical defaults and are **not** calibrated against live vLLM/SGLang yet. Files:
`results/SUMMARY.md`, `results/policy_summary.csv`, `results/lifecycle_drills.json`.

Trace: 3 steps x 6 groups x 16 rollouts = 288 requests, 8K-16K shared prefix tokens, Pareto
heavy-tailed outputs (up to 4096 tokens, 35% agentic burst), 4 workers, 512-token blocks.

| Topology / profile | Policy | Prefix hit | Mean TTFT | p99 group latency |
|---|---|---|---|---|
| agg-4, homogeneous | round_robin | 0.810 | 676.7 ms | 748,021.7 ms |
| agg-4, homogeneous | cache_sticky | 0.946 | 634.1 ms | 1,342,089.5 ms |
| agg-4, homogeneous | queue_only | 0.810 | 676.7 ms | 756,016.5 ms |
| agg-4, homogeneous | straggler_aware | 0.810 | 678.3 ms | 786,645.2 ms |
| agg-4, worker 0 at 0.5x | round_robin | 0.810 | 855.7 ms | 1,335,274.5 ms |
| agg-4, worker 0 at 0.5x | cache_sticky | 0.946 | 1,187.7 ms | 2,588,898.8 ms |
| agg-4, worker 0 at 0.5x | queue_only | 0.810 | 754.5 ms | 903,798.2 ms |
| agg-4, worker 0 at 0.5x | straggler_aware | 0.810 | 756.8 ms | 929,066.4 ms |

Other drills:
- **Step flush:** median post-flush TTFT spike `102.6 ms` across 5 seeds.
- **SIGKILL failover:** re-dispatch starts `0.288 s` after the kill (250 ms detect delay +
  queue), affected requests finish `67.9 s` later (median); `128/128` requests completed in
  every seed.
- **Disaggregated pools:** `1P3D` is identical across policies because there is only one P
  worker to route to. With 2-3 P workers routing moves TTFT (e.g. `3P1D` with slow P0:
  straggler_aware `834.4 ms` vs cache_sticky `1,206.6 ms` mean TTFT), while p99 group latency
  is set by the single decode worker.

### What I actually take from this

- `cache_sticky`'s `0.946` prefix-hit rate is not free. It packs all 16 rollouts of a group onto
  the worker holding the prefix; decode TPOT scales with concurrent sequences and KV tokens,
  so p99 group latency is **1.7x-2.8x worse** than spreading the group (`41.4%` reduction
  homogeneous, `64.1%` with one 0.5x worker).
- `queue_only` is a strong p99 baseline in this saturated burst trace, and `straggler_aware`
  is within ~4% but does **not** beat it (`786.6 s` vs `756.0 s` homogeneous; `929.1 s` vs
  `903.8 s` with a slow worker). I'm reporting that as a negative result for the hybrid
  instead of tuning it until it wins. The `lambda_group` sweep (0.2-2.0) stays in a
  `781.4-792.5 s` band with prefix hit `0.810-0.823`.
- The practical conclusion is that cache affinity needs a tail-pressure cap, not that the
  specific weighted score in `router.py` is optimal on every trace.

## Rust module and workspace status

- `rust/straggler_scoring.rs` mirrors the Python scoring rule and compiles standalone with
  `rustc --test`; the run log in `results/aikosh_5g/p3_rust_test.log` shows `2 passed`
  on `aikosh-5g`.
- I also applied `patches/dynamo-kv-router-straggler.patch` to a shallow clone of
  `ai-dynamo/dynamo` (`5386f0b`, where the crate lives at `lib/router/kv-router`) in WSL2
  Ubuntu 24.04 with Rust 1.96.1. The patch adds the module and re-exports
  `select_straggler_aware_worker`, `StragglerRouterConfig`, and `WorkerScoreInput` from
  `dynamo-kv-router`; it does not yet wire the scoring function into the live
  `select_and_reserve` request path. `git apply --check` passed and
  `cargo test -p dynamo-kv-router --lib` passed **160 tests** (including the 2
  `straggler_scoring` tests; a targeted rerun filtered out the other 158). Log:
  `results/local_wsl/p3_rust_test.log`.
- `scripts/aikosh_20g_live_cal.sh` is prepared for a 2-worker vLLM sleep/reset/wake timing and
  SIGKILL health-check drill, but it has **not** been run; live FPM calibration is still
  pending. No live GPU/latency numbers are reported here.

## Reproduce

```powershell
python -m pytest -q                                  # 13 tests
$env:PYTHONPATH="src"; python -m p3_router.sweep --out-dir results --seed 42 --seed-count 5
python scripts/plot_results.py                       # needs matplotlib
```

Rust:
```bash
rustc --test -O rust/straggler_scoring.rs -o /tmp/straggler_scoring_test && /tmp/straggler_scoring_test
# with an ai-dynamo/dynamo checkout at the pinned commit:
git -C "$DYNAMO_DIR" apply --check "$PWD/patches/dynamo-kv-router-straggler.patch"
git -C "$DYNAMO_DIR" apply "$PWD/patches/dynamo-kv-router-straggler.patch"
cargo test --manifest-path "$DYNAMO_DIR/Cargo.toml" -p dynamo-kv-router --lib
```

## Figures

- `results/figures/p3_pareto_topology.png` - p99 group latency by policy/topology for both
  worker profiles.
- `results/figures/p3_lambda_group_sweep.png` - `lambda_group` vs p99 and prefix hit rate.
- `results/figures/p3_hit_vs_tail.png` - cache affinity vs tail latency across all rows.

## References

- `ai-dynamo/dynamo` `lib/router/kv-router` (`get_overlap_scores`, `/select_and_reserve`, #17439, DEP #15457)
- `kvcache-ai/Mooncake` JSONL trace schema
- `docs/SPEC.md` for the design contract and `docs/PLAN.md` for the original build plan.
