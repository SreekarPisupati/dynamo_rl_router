//! Straggler-aware KV scoring extension for NVIDIA Dynamo `lib/router/kv-router`.
//!
//! Balances `get_overlap_scores` prefix cache savings against excess worker queue load
//! and stateless per-request `group_pressure` ($P_{\text{tail}}(g) \in [0, 1]$).

use std::collections::BTreeMap;

/// Tunable weights for straggler-aware worker selection in `select_and_reserve`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StragglerRouterConfig {
    pub lambda_cache: f64,
    pub lambda_queue: f64,
    pub lambda_group: f64,
}

impl Default for StragglerRouterConfig {
    fn default() -> Self {
        Self {
            lambda_cache: 1.0,
            lambda_queue: 0.35,
            lambda_group: 0.85,
        }
    }
}

/// Candidate worker load & prefix overlap snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkerScoreInput {
    pub worker_id: u64,
    pub overlap_blocks: usize,
    pub queue_load_norm: f64,
}

/// Select the optimal worker using straggler-aware KV + excess-queue scoring.
///
/// When `group_pressure` is `None` or `0.0`, reduces to static cache-vs-queue scoring.
pub fn select_straggler_aware_worker(
    candidates: &[WorkerScoreInput],
    total_blocks: usize,
    group_pressure: Option<f64>,
    cfg: StragglerRouterConfig,
) -> Option<u64> {
    if candidates.is_empty() {
        return None;
    }

    let denom = total_blocks.max(1) as f64;
    let p_tail = group_pressure.unwrap_or(0.0).clamp(0.0, 1.0);
    let min_q = candidates
        .iter()
        .map(|c| c.queue_load_norm)
        .fold(f64::INFINITY, f64::min);

    let mut ordered: BTreeMap<u64, f64> = BTreeMap::new();
    for c in candidates {
        let c_saved = (c.overlap_blocks as f64) / denom;
        let q_excess = (c.queue_load_norm - min_q).max(0.0);
        let score =
            cfg.lambda_cache * c_saved - (cfg.lambda_queue + cfg.lambda_group * p_tail) * q_excess;
        ordered.insert(c.worker_id, score);
    }

    ordered
        .into_iter()
        .max_by(|(id_a, sc_a), (id_b, sc_b)| {
            sc_a.total_cmp(sc_b).then_with(|| id_b.cmp(id_a))
        })
        .map(|(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_affinity_wins_at_group_start_and_queue_wins_at_tail() {
        let candidates = [
            WorkerScoreInput {
                worker_id: 0,
                overlap_blocks: 16,
                queue_load_norm: 0.9,
            },
            WorkerScoreInput {
                worker_id: 1,
                overlap_blocks: 0,
                queue_load_norm: 0.1,
            },
        ];
        let cfg = StragglerRouterConfig {
            lambda_cache: 1.0,
            lambda_queue: 0.4,
            lambda_group: 2.5,
        };

        // Start of group (p_tail = 0.0): cache affinity keeps request on worker 0
        assert_eq!(
            select_straggler_aware_worker(&candidates, 16, Some(0.0), cfg),
            Some(0)
        );
        // Tail of group (p_tail = 0.9): straggler pressure spills to worker 1
        assert_eq!(
            select_straggler_aware_worker(&candidates, 16, Some(0.9), cfg),
            Some(1)
        );
    }

    #[test]
    fn test_zero_or_none_group_pressure_equivalence() {
        let candidates = [
            WorkerScoreInput {
                worker_id: 0,
                overlap_blocks: 8,
                queue_load_norm: 0.2,
            },
            WorkerScoreInput {
                worker_id: 1,
                overlap_blocks: 4,
                queue_load_norm: 0.1,
            },
        ];
        let cfg = StragglerRouterConfig::default();
        assert_eq!(
            select_straggler_aware_worker(&candidates, 16, None, cfg),
            select_straggler_aware_worker(&candidates, 16, Some(0.0), cfg)
        );
    }
}
