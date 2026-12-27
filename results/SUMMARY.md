# P3 Simulation & Pareto Sweep Summary

> **Evidence Tag:** All numbers below are **Analytical/Simulated** (local Windows discrete-event FPM/Mocker). Live GPU numbers are collected via `scripts/aikosh_20g_live_cal.sh`.

- **agg-4 `p99` group latency reduction (`straggler_aware` vs `cache_sticky`):** `46.71%` (`654735.6 ms` vs `1228735.2 ms`)
- **Post-flush TTFT spike:** `112.2 ms`
- **SIGKILL failover recovery:** `0.25 s`

## Policy x Topology Sweep

| Policy | Topology | Prefix Hit Rate | Mean TTFT (ms) | p99 Group Latency (ms) | Tag |
|---|---|---|---|---|---|
| round_robin | agg-4 | 0.8081 | 729.47 | 667792.92 | Analytical/Simulated |
| cache_sticky | agg-4 | 0.9437 | 833.98 | 1228735.2 | Analytical/Simulated |
| queue_only | agg-4 | 0.8081 | 729.47 | 667007.24 | Analytical/Simulated |
| straggler_aware | agg-4 | 0.8081 | 731.19 | 654735.6 | Analytical/Simulated |
| round_robin | 1P3D | 0.9437 | 1499.99 | 860549.49 | Analytical/Simulated |
| cache_sticky | 1P3D | 0.9437 | 1499.99 | 860549.49 | Analytical/Simulated |
| queue_only | 1P3D | 0.9437 | 1499.99 | 860549.49 | Analytical/Simulated |
| straggler_aware | 1P3D | 0.9437 | 1499.99 | 860549.49 | Analytical/Simulated |
| round_robin | 2P2D | 0.8985 | 978.69 | 1268528.24 | Analytical/Simulated |
| cache_sticky | 2P2D | 0.9437 | 852.88 | 1267646.16 | Analytical/Simulated |
| queue_only | 2P2D | 0.8985 | 978.69 | 1268529.85 | Analytical/Simulated |
| straggler_aware | 2P2D | 0.8985 | 980.89 | 1268491.29 | Analytical/Simulated |
| round_robin | 3P1D | 0.8532 | 825.49 | 2476726.24 | Analytical/Simulated |
| cache_sticky | 3P1D | 0.9437 | 852.88 | 2476213.66 | Analytical/Simulated |
| queue_only | 3P1D | 0.8532 | 825.46 | 2476743.17 | Analytical/Simulated |
| straggler_aware | 3P1D | 0.871 | 789.14 | 2476639.05 | Analytical/Simulated |
