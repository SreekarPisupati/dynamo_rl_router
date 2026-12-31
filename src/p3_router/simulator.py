"""Discrete-event FPM/prefix-cache simulator for GRPO rollouts, P:D pools, and fault drills."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from p3_router.fpm import FpmConfig, FpmModel
from p3_router.radix import RadixClusterIndex
from p3_router.router import RouterConfig, RoutingPolicy, StragglerAwareRouter
from p3_router.trace_gen import LifecycleEvent, RolloutRequest


@dataclass(frozen=True)
class PoolTopology:
    """Aggregated (prefill_workers=0) or disaggregated P:D worker split."""

    prefill_workers: int = 0
    decode_workers: int = 0

    @property
    def is_disaggregated(self) -> bool:
        return self.prefill_workers > 0 and self.decode_workers > 0


@dataclass(frozen=True)
class SimulatorConfig:
    """Configuration for the discrete-event FPM/prefix-cache simulator."""

    num_workers: int = 4
    capacity_blocks_per_worker: int = 512
    block_size: int = 512
    max_prefill_concurrency: int = 1
    policy: RoutingPolicy = RoutingPolicy.STRAGGLER_AWARE
    lambda_cache: float = 1.0
    lambda_queue: float = 0.35
    lambda_group: float = 0.85
    topology: PoolTopology = field(default_factory=PoolTopology)
    fpm: FpmConfig = field(default_factory=FpmConfig)
    failover_detect_ms: float = 250.0
    # Per-worker throughput multipliers in worker_id order (e.g. (0.6, 1, 1, 1) for one
    # slow straggler worker). Empty means all workers at 1.0.
    worker_speeds: tuple[float, ...] = ()


@dataclass(frozen=True)
class SimulationResult:
    """Summary metrics from a discrete-event simulation run."""

    policy: str
    topology_label: str
    completed_requests: int
    prefix_hit_rate: float
    mean_ttft_ms: float
    p99_ttft_ms: float
    mean_tpot_ms: float
    p50_group_latency_ms: float
    p99_group_latency_ms: float
    flush_count: int
    post_flush_ttft_spike_ms: float
    failover_events: int
    failover_redispatch_s: float
    failover_recovery_s: float
    failover_detect_ms: float


@dataclass
class _WorkerState:
    worker_id: int
    role: str  # "agg", "P", "D"
    speed: float = 1.0
    alive: bool = True
    prefill_slots_free_at_ms: list[float] = field(default_factory=list)
    active_decode_seqs: int = 0
    active_decode_kv_tokens: int = 0
    reserved_requests: set[str] = field(default_factory=set)


@dataclass
class _InFlightRequest:
    flight_id: int
    req: RolloutRequest
    prefill_worker: int
    decode_worker: int
    arrival_ms: float
    prefill_start_ms: float
    first_token_ms: float
    finish_ms: float
    ttft_ms: float
    prefill_ms: float
    tpot_ms: float
    cached_tokens: int
    is_post_flush: bool = False


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def simulate_trace(
    requests: list[RolloutRequest],
    events: list[LifecycleEvent],
    cfg: SimulatorConfig,
) -> SimulationResult:
    """Run discrete-event simulation over Mooncake GRPO requests and lifecycle events."""
    if cfg.max_prefill_concurrency < 1:
        raise ValueError("max_prefill_concurrency must be >= 1")
    if cfg.topology.is_disaggregated:
        total_w = cfg.topology.prefill_workers + cfg.topology.decode_workers
    else:
        total_w = cfg.num_workers
    if cfg.worker_speeds and len(cfg.worker_speeds) < total_w:
        raise ValueError(
            f"worker_speeds needs >= {total_w} entries, got {len(cfg.worker_speeds)}"
        )
    def speed_for(wid: int) -> float:
        if not cfg.worker_speeds:
            return 1.0
        value = float(cfg.worker_speeds[wid])
        if value <= 0.0:
            raise ValueError("worker speeds must be positive")
        return value

    if cfg.topology.is_disaggregated:
        workers: dict[int, _WorkerState] = {}
        for i in range(cfg.topology.prefill_workers):
            workers[i] = _WorkerState(
                worker_id=i,
                role="P",
                speed=speed_for(i),
                prefill_slots_free_at_ms=[0.0] * cfg.max_prefill_concurrency,
            )
        for j in range(cfg.topology.decode_workers):
            wid = cfg.topology.prefill_workers + j
            workers[wid] = _WorkerState(
                worker_id=wid,
                role="D",
                speed=speed_for(wid),
                # Decode workers keep prefill slots so they can take over as a
                # fallback prefill worker if every P worker is killed.
                prefill_slots_free_at_ms=[0.0] * cfg.max_prefill_concurrency,
            )
        topo_label = f"{cfg.topology.prefill_workers}P{cfg.topology.decode_workers}D"
    else:
        workers = {
            i: _WorkerState(
                worker_id=i,
                role="agg",
                speed=speed_for(i),
                prefill_slots_free_at_ms=[0.0] * cfg.max_prefill_concurrency,
            )
            for i in range(total_w)
        }
        topo_label = f"agg-{total_w}"

    radix = RadixClusterIndex(
        num_workers=total_w,
        capacity_blocks_per_worker=cfg.capacity_blocks_per_worker,
    )
    fpm = FpmModel(cfg.fpm)
    router = StragglerAwareRouter(
        RouterConfig(
            policy=cfg.policy,
            lambda_cache=cfg.lambda_cache,
            lambda_queue=cfg.lambda_queue,
            lambda_group=cfg.lambda_group,
        )
    )

    # Track group progress for P_tail(g)
    group_total: dict[str, int] = {}
    group_dispatched: dict[str, int] = {}
    group_finished: dict[str, int] = {}
    group_arrival: dict[str, float] = {}
    group_last_finish: dict[str, float] = {}
    for r in requests:
        group_total[r.group_id] = r.group_size
        group_dispatched.setdefault(r.group_id, 0)
        group_finished.setdefault(r.group_id, 0)

    # Build priority queue of timeline events: (time_ms, seq, kind, payload)
    pq: list[tuple[float, int, str, object]] = []
    seq = 0
    for r in requests:
        heapq.heappush(pq, (float(r.timestamp), seq, "arrive", r))
        seq += 1
    for e in events:
        heapq.heappush(pq, (float(e.timestamp), seq, e.event_type, e))
        seq += 1

    in_flight: dict[str, _InFlightRequest] = {}
    pending_next_step: list[RolloutRequest] = []
    current_step_id = min((r.step_id for r in requests), default=0)
    ttfts: list[float] = []
    tpots: list[float] = []
    warm_prefills: list[float] = []
    post_flush_prefills: list[float] = []
    total_prompt_tokens = 0
    total_cached_tokens = 0
    flush_count = 0
    failover_events = 0
    failover_kill_ts: dict[int, float] = {}
    failover_last_redispatch: dict[int, float] = {}
    failover_last_finish: dict[int, float] = {}
    failover_retry: dict[tuple[str, int], int] = {}
    flight_seq = 0

    post_flush_window_remaining = 0
    pause_until_ms = 0.0

    def _alive_ids(role: str) -> set[int]:
        return {wid for wid, w in workers.items() if w.alive and w.role == role}

    def _dispatch_request(
        req: RolloutRequest,
        now_ms: float,
        extra_prompt_tokens: int = 0,
        remaining_output_tokens: int | None = None,
    ) -> _InFlightRequest:
        nonlocal seq, flight_seq, total_prompt_tokens, total_cached_tokens
        nonlocal post_flush_window_remaining

        effective_now = max(now_ms, pause_until_ms)
        if req.group_id not in group_arrival:
            group_arrival[req.group_id] = effective_now
        else:
            group_arrival[req.group_id] = min(group_arrival[req.group_id], effective_now)
        if cfg.topology.is_disaggregated:
            p_ids = _alive_ids("P")
            d_ids = _alive_ids("D")
            if not p_ids or not d_ids:
                # Fallback to any alive worker if a pool is exhausted
                p_ids = p_ids or {wid for wid, w in workers.items() if w.alive}
                d_ids = d_ids or p_ids
        else:
            p_ids = _alive_ids("agg")
            d_ids = p_ids

        overlap = radix.get_overlap_scores(req.hash_ids, active_workers=p_ids)
        queue_norm = {
            w: (
                max(0.0, min(workers[w].prefill_slots_free_at_ms) - effective_now) / 150.0
                + workers[w].active_decode_seqs / 6.0
            )
            for w in p_ids
        }
        g_tot = max(1, group_total[req.group_id])
        # Tail pressure rises as the group fills up: the last arrivals can decide
        # whether one worker becomes the group's straggler, so queue balance
        # grows in weight while early arrivals still prefer a warm cache.
        p_tail = min(1.0, group_dispatched[req.group_id] / g_tot)
        p_wid = router.select_worker(
            overlap_blocks=overlap,
            total_blocks=len(req.hash_ids),
            queue_load_norm=queue_norm,
            group_tail_pressure=p_tail,
        )
        group_dispatched[req.group_id] += 1

        if cfg.topology.is_disaggregated:
            d_wid = min(
                d_ids,
                key=lambda w: (
                    (workers[w].active_decode_seqs + 1) / workers[w].speed,
                    workers[w].active_decode_kv_tokens,
                    w,
                ),
            )
        else:
            d_wid = p_wid

        # Atomic /select_and_reserve
        p_state = workers[p_wid]
        d_state = workers[d_wid]
        matched_blocks = overlap.get(p_wid, 0)
        prompt_tokens = req.input_length + extra_prompt_tokens
        cached_tokens = min(req.input_length, matched_blocks * cfg.block_size)
        uncached_tokens = max(1, prompt_tokens - cached_tokens)

        total_prompt_tokens += prompt_tokens
        total_cached_tokens += cached_tokens

        slots = p_state.prefill_slots_free_at_ms
        slot_idx = min(range(len(slots)), key=lambda i: slots[i])
        prefill_start = max(effective_now, slots[slot_idx])
        queue_wait = prefill_start - effective_now
        other_active = sum(
            1 for i, free_at in enumerate(slots) if i != slot_idx and free_at > prefill_start
        )
        prefill_dur = (
            fpm.prefill_ms(
                uncached_tokens=uncached_tokens,
                active_prefill_tokens=other_active * 2048,
            )
            / p_state.speed
        )
        slots[slot_idx] = prefill_start + prefill_dur
        kv_xfer = fpm.kv_transfer_ms(prompt_tokens) if p_wid != d_wid else 0.0
        ttft = queue_wait + prefill_dur + kv_xfer
        first_tok = effective_now + ttft

        # Retain prefix blocks in P worker radix cache
        radix.insert(p_wid, req.hash_ids, now_ms=first_tok)

        out_tokens = (
            remaining_output_tokens if remaining_output_tokens is not None else req.output_length
        )
        d_state.active_decode_seqs += 1
        d_state.active_decode_kv_tokens += prompt_tokens + out_tokens
        d_state.reserved_requests.add(req.request_id)

        tpot = (
            fpm.tpot_ms(
                active_seqs=d_state.active_decode_seqs,
                active_kv_tokens=d_state.active_decode_kv_tokens,
            )
            / d_state.speed
        )
        finish_ms = first_tok + out_tokens * tpot

        is_post_flush = post_flush_window_remaining > 0
        if is_post_flush:
            post_flush_window_remaining -= 1

        flight_seq += 1
        flight = _InFlightRequest(
            flight_id=flight_seq,
            req=req,
            prefill_worker=p_wid,
            decode_worker=d_wid,
            arrival_ms=effective_now,
            prefill_start_ms=prefill_start,
            first_token_ms=first_tok,
            finish_ms=finish_ms,
            ttft_ms=ttft,
            prefill_ms=prefill_dur,
            tpot_ms=tpot,
            cached_tokens=cached_tokens,
            is_post_flush=is_post_flush,
        )
        in_flight[req.request_id] = flight
        heapq.heappush(pq, (finish_ms, seq, "finish", (req.request_id, flight.flight_id)))
        seq += 1
        return flight

    while pq:
        now_ms, _, kind, payload = heapq.heappop(pq)

        if kind == "arrive":
            req = payload  # type: ignore[assignment]
            if req.step_id > current_step_id:
                pending_next_step.append(req)
                continue
            _dispatch_request(req, now_ms=now_ms)

        elif kind == "finish":
            req_id, flight_id = payload  # type: ignore[misc]
            flight = in_flight.get(req_id)
            if flight is None or flight.flight_id != flight_id:
                continue  # Stale finish from a flight cancelled by worker_kill
            in_flight.pop(req_id, None)
            d_state = workers[flight.decode_worker]
            d_state.active_decode_seqs = max(0, d_state.active_decode_seqs - 1)
            d_state.active_decode_kv_tokens = max(
                0,
                d_state.active_decode_kv_tokens
                - (flight.req.input_length + flight.req.output_length),
            )
            d_state.reserved_requests.discard(req_id)

            retry_key = (req_id, flight_id)
            if retry_key in failover_retry:
                kid = failover_retry.pop(retry_key)
                failover_last_finish[kid] = max(
                    failover_last_finish.get(kid, 0.0), float(now_ms)
                )

            ttfts.append(flight.ttft_ms)
            tpots.append(flight.tpot_ms)
            if flight.is_post_flush:
                post_flush_prefills.append(flight.prefill_ms)
            elif flight.cached_tokens > 0:
                warm_prefills.append(flight.prefill_ms)

            gid = flight.req.group_id
            group_finished[gid] += 1
            group_last_finish[gid] = max(group_last_finish.get(gid, 0.0), flight.finish_ms)

        elif kind == "step_flush":
            evt = payload  # type: ignore[assignment]
            # Synchronous GRPO barrier: wait for current in-flight to drain before flushing
            drain_time = max([now_ms] + [f.finish_ms for f in in_flight.values()])
            if drain_time > now_ms and any(f.req.step_id <= evt.step_id for f in in_flight.values()):
                # Re-schedule flush right after drain
                heapq.heappush(pq, (drain_time + 1e-3, seq, "step_flush", evt))
                seq += 1
                continue
            flush_count += 1
            radix.flush_all()
            pause_until_ms = max(pause_until_ms, now_ms + evt.duration_ms)
            post_flush_window_remaining = max(8, cfg.num_workers * 2)
            current_step_id = evt.step_id + 1
            # Release next-step requests held at the synchronous barrier
            still_future: list[RolloutRequest] = []
            for p_req in pending_next_step:
                if p_req.step_id <= current_step_id:
                    heapq.heappush(
                        pq,
                        (max(pause_until_ms, float(p_req.timestamp)), seq, "arrive", p_req),
                    )
                    seq += 1
                else:
                    still_future.append(p_req)
            pending_next_step = still_future

        elif kind == "worker_kill":
            evt = payload  # type: ignore[assignment]
            wid = evt.worker_id if evt.worker_id is not None else 0
            if wid in workers and workers[wid].alive:
                failover_events += 1
                kid = failover_events
                failover_kill_ts[kid] = float(now_ms)
                workers[wid].alive = False
                radix.flush_worker(wid)

                affected = [
                    f
                    for f in list(in_flight.values())
                    if f.decode_worker == wid or f.prefill_worker == wid
                ]
                for f in affected:
                    in_flight.pop(f.req.request_id, None)
                    d_old = workers[f.decode_worker]
                    d_old.active_decode_seqs = max(0, d_old.active_decode_seqs - 1)
                    d_old.active_decode_kv_tokens = max(
                        0,
                        d_old.active_decode_kv_tokens
                        - (f.req.input_length + f.req.output_length),
                    )
                    d_old.reserved_requests.discard(f.req.request_id)

                    # Estimate generated tokens so far and re-prefill prompt + generated_so_far
                    elapsed_decode = max(0.0, now_ms - f.first_token_ms)
                    gen_so_far = min(
                        f.req.output_length - 1,
                        max(0, int(elapsed_decode / max(1e-3, f.tpot_ms))),
                    )
                    rem_out = max(1, f.req.output_length - gen_so_far)
                    new_flight = _dispatch_request(
                        f.req,
                        now_ms=now_ms + cfg.failover_detect_ms,
                        extra_prompt_tokens=gen_so_far,
                        remaining_output_tokens=rem_out,
                    )
                    failover_retry[(f.req.request_id, new_flight.flight_id)] = kid
                    failover_last_redispatch[kid] = max(
                        failover_last_redispatch.get(kid, 0.0), float(new_flight.prefill_start_ms)
                    )

    group_latencies = [
        group_last_finish[gid] - group_arrival[gid]
        for gid in group_last_finish
        if gid in group_arrival
    ]
    baseline_warm = sum(warm_prefills) / len(warm_prefills) if warm_prefills else 0.0
    post_flush_peak = max(post_flush_prefills) if post_flush_prefills else baseline_warm
    spike_ms = max(0.0, post_flush_peak - baseline_warm)

    recovery_ms: list[float] = []
    redispatch_ms: list[float] = []
    for kid, kill_ts in failover_kill_ts.items():
        if kid in failover_last_finish:
            recovery_ms.append(max(0.0, failover_last_finish[kid] - kill_ts))
            redispatch_ms.append(max(0.0, failover_last_redispatch.get(kid, kill_ts) - kill_ts))
    mean_recovery_ms = sum(recovery_ms) / len(recovery_ms) if recovery_ms else 0.0
    mean_redispatch_ms = sum(redispatch_ms) / len(redispatch_ms) if redispatch_ms else 0.0

    return SimulationResult(
        policy=cfg.policy.value,
        topology_label=topo_label,
        completed_requests=len(ttfts),
        prefix_hit_rate=total_cached_tokens / max(1, total_prompt_tokens),
        mean_ttft_ms=sum(ttfts) / max(1, len(ttfts)),
        p99_ttft_ms=_percentile(ttfts, 99.0),
        mean_tpot_ms=sum(tpots) / max(1, len(tpots)),
        p50_group_latency_ms=_percentile(group_latencies, 50.0),
        p99_group_latency_ms=_percentile(group_latencies, 99.0),
        flush_count=flush_count,
        post_flush_ttft_spike_ms=spike_ms,
        failover_events=failover_events,
        failover_redispatch_s=mean_redispatch_ms / 1000.0,
        failover_recovery_s=mean_recovery_ms / 1000.0,
        failover_detect_ms=float(cfg.failover_detect_ms),
    )
