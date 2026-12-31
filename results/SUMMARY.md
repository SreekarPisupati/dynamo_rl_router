# P3 Simulation & Pareto Sweep Summary

> **Evidence Tag:** All numbers below are **Analytical/Simulated** (local discrete-event FPM/prefix-cache simulator, 5 seeds; mean across seeds for prefix-hit/TTFT, median for p99 group latency). Live GPU FPM calibration is pending; scripts/aikosh_20g_live_cal.sh holds an unrun 2-worker vLLM lifecycle/SIGKILL script.

## Headline results

- **agg-4 p99 group latency, homogeneous workers:** straggler_aware 786645.21 ms vs cache_sticky 1342089.47 ms (**41.39%** lower); queue_only 756016.51 ms.
- **agg-4 p99 group latency, one 0.5x straggler worker:** straggler_aware 929066.4 ms vs cache_sticky 2588898.81 ms (**64.11%** lower); queue_only 903798.2 ms.
- **Post-flush TTFT spike:** 102.6 ms (median).
- **SIGKILL failover:** re-dispatch starts in 0.288 s; affected requests finish in 67.858 s (median, includes 250 ms detect delay).

## Policy x Topology Sweep - homogeneous workers

| Policy | Topology | Prefix Hit Rate | Mean TTFT (ms) | p99 TTFT (ms) | p99 Group Latency (ms) | Tag |
|---|---|---|---|---|---|---|
| round_robin | agg-4 | 0.8104 | 676.68 | 1751.35 | 748021.68 | Analytical/Simulated |
| cache_sticky | agg-4 | 0.9464 | 634.06 | 1585.43 | 1342089.47 | Analytical/Simulated |
| queue_only | agg-4 | 0.8104 | 676.68 | 1751.36 | 756016.51 | Analytical/Simulated |
| straggler_aware | agg-4 | 0.8103 | 678.32 | 1753.14 | 786645.21 | Analytical/Simulated |
| round_robin | 1P3D | 0.9464 | 1166.95 | 3099.26 | 985850.58 | Analytical/Simulated |
| cache_sticky | 1P3D | 0.9464 | 1166.95 | 3099.26 | 985850.58 | Analytical/Simulated |
| queue_only | 1P3D | 0.9464 | 1166.95 | 3099.26 | 985850.58 | Analytical/Simulated |
| straggler_aware | 1P3D | 0.9464 | 1166.95 | 3099.26 | 985850.58 | Analytical/Simulated |
| round_robin | 2P2D | 0.9011 | 850.0 | 2214.37 | 1454949.49 | Analytical/Simulated |
| cache_sticky | 2P2D | 0.9464 | 652.98 | 1605.9 | 1454174.51 | Analytical/Simulated |
| queue_only | 2P2D | 0.9011 | 849.98 | 2214.77 | 1454954.47 | Analytical/Simulated |
| straggler_aware | 2P2D | 0.901 | 851.68 | 2214.65 | 1454963.26 | Analytical/Simulated |
| round_robin | 3P1D | 0.8557 | 746.99 | 1918.19 | 2850127.96 | Analytical/Simulated |
| cache_sticky | 3P1D | 0.9464 | 652.98 | 1605.9 | 2849621.17 | Analytical/Simulated |
| queue_only | 3P1D | 0.8557 | 746.95 | 1918.9 | 2850127.34 | Analytical/Simulated |
| straggler_aware | 3P1D | 0.8556 | 750.12 | 1918.71 | 2850138.04 | Analytical/Simulated |

## Policy x Topology Sweep - one 0.5x worker

| Policy | Topology | Prefix Hit Rate | Mean TTFT (ms) | p99 TTFT (ms) | p99 Group Latency (ms) | Tag |
|---|---|---|---|---|---|---|
| round_robin | agg-4 | 0.8104 | 855.71 | 3467.45 | 1335274.53 | Analytical/Simulated |
| cache_sticky | agg-4 | 0.9464 | 1187.71 | 3044.53 | 2588898.81 | Analytical/Simulated |
| queue_only | agg-4 | 0.8104 | 754.45 | 2579.89 | 903798.2 | Analytical/Simulated |
| straggler_aware | agg-4 | 0.8103 | 756.82 | 2625.29 | 929066.4 | Analytical/Simulated |
| round_robin | 1P3D | 0.9464 | 2518.58 | 6179.16 | 988820.47 | Analytical/Simulated |
| cache_sticky | 1P3D | 0.9464 | 2518.58 | 6179.16 | 988820.47 | Analytical/Simulated |
| queue_only | 1P3D | 0.9464 | 2518.58 | 6179.16 | 988820.47 | Analytical/Simulated |
| straggler_aware | 1P3D | 0.9464 | 2518.58 | 6179.16 | 988820.47 | Analytical/Simulated |
| round_robin | 2P2D | 0.9011 | 1314.64 | 4375.48 | 1457095.6 | Analytical/Simulated |
| cache_sticky | 2P2D | 0.9464 | 1206.64 | 3064.03 | 1454174.51 | Analytical/Simulated |
| queue_only | 2P2D | 0.9011 | 1112.89 | 2940.68 | 1455623.41 | Analytical/Simulated |
| straggler_aware | 2P2D | 0.901 | 1111.91 | 2940.26 | 1455630.51 | Analytical/Simulated |
| round_robin | 3P1D | 0.8557 | 1008.52 | 3794.71 | 2850127.96 | Analytical/Simulated |
| cache_sticky | 3P1D | 0.9464 | 1206.64 | 3064.03 | 2849621.17 | Analytical/Simulated |
| queue_only | 3P1D | 0.8618 | 842.18 | 2175.63 | 2850534.53 | Analytical/Simulated |
| straggler_aware | 3P1D | 0.8646 | 834.37 | 2147.17 | 2850338.97 | Analytical/Simulated |

## lambda_group sweep (agg-4, homogeneous)

| lambda_group | Prefix Hit Rate | Mean TTFT (ms) | p99 Group Latency (ms) | Tag |
|---|---|---|---|---|
| 0.2 | 0.8228 | 650.06 | 782543.36 | Analytical/Simulated |
| 0.5 | 0.8103 | 679.002 | 792495.19 | Analytical/Simulated |
| 1.2 | 0.8103 | 677.984 | 782810.32 | Analytical/Simulated |
| 2.0 | 0.8104 | 677.14 | 781446.96 | Analytical/Simulated |

## Reading the numbers

- cache_sticky packs a whole GRPO group onto the worker holding its prefix. Prefix hit rate is high (~0.94) but one worker absorbs 16 concurrent long decodes, so decode TPOT and group tail latency blow up.
- queue_only spreads a group across workers and is the strongest p99 baseline here; straggler_aware is within ~3-5% on p99 and keeps the same hit rate because queue ties break toward cached workers. The cache-pressure trade-off shows up mainly in TTFT and in the lambda_group sweep, not as a p99 win over queue_only in this saturated burst trace.
- In disaggregated pools with one prefill worker (1P3D) every routing policy gives the same result because there is no P worker choice; with 2-3 P workers routing moves TTFT (e.g. 3P1D with a slow P0), while p99 is dominated by the decode pool size.
