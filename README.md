# P3: Dynamo KV-Aware RL Rollout Router & Stale-Prefix Simulator

Addresses GRPO rollout ($G \in \{8, 16, 32\}$) straggler tail latency, cache-affinity vs. queue-depth imbalance (`ai-dynamo/dynamo` `lib/kv-router`, `#17439`, `DEP #15457`), and step-boundary KV invalidation spikes.

## Structure
- `src/p3_router/trace_gen.py`: `kvcache-ai/Mooncake` JSONL (`timestamp`, `input_length`, `output_length`, `hash_ids`) + RL lifecycle (`step_flush`, `worker_kill`) generator.
- `src/p3_router/radix.py`: Per-worker prefix radix tree with LRU eviction & `get_overlap_scores`.
- `src/p3_router/fpm.py`: Analytical FPM TTFT/TPOT + disaggregated P→D KV transfer model.
- `src/p3_router/router.py`: `round_robin`, `cache_sticky`, `queue_only`, and `straggler_aware` ($P_{\text{tail}}(g)$) policies.
- `src/p3_router/simulator.py`: Discrete-event simulator (`/select_and_reserve`, `1P3D`–`3P1D`, `step_flush`, `SIGKILL` failover).
- `src/p3_router/sweep.py`: Generates `results/pareto_sweep.csv`, `results/lifecycle_drills.json`, and `results/SUMMARY.md`.
- `rust/straggler_scoring.rs` & `patches/dynamo-kv-router-straggler.patch`: Unit-tested Rust extension for `ai-dynamo/dynamo` (`lib/kv-router`).
- `scripts/aikosh_5g_rust_test.sh` & `scripts/aikosh_20g_live_cal.sh`: Linux AIKosh verification & live vLLM calibration bundles.

## Quickstart (Local Windows)
```powershell
pytest -v
$env:PYTHONPATH="src"; python -m p3_router.sweep --out-dir results
python C:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto
```
