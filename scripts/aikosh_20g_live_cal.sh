#!/usr/bin/env bash
# AIKosh 20GB (aikosh-20g) live 2-worker Dynamo + vLLM calibration & lifecycle drill.
set -euo pipefail

export GPU_TIER="aikosh-20g"
export MAX_VRAM_MB="18000"

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
TRACE_JSONL="${TRACE_JSONL:-results/grpo_trace.jsonl}"

echo "[aikosh-20g] Starting 2 vLLM workers with prefix caching (VRAM cap ${MAX_VRAM_MB} MB)..."
timeout 1800 python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --port 8001 --enable-prefix-caching --gpu-memory-utilization 0.42 &
W1_PID=$!
timeout 1800 python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --port 8002 --enable-prefix-caching --gpu-memory-utilization 0.42 &
W2_PID=$!

cleanup() {
  kill -9 "$W1_PID" "$W2_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[aikosh-20g] Waiting for workers..."
for port in 8001 8002; do
  until curl -sf "http://localhost:${port}/health" >/dev/null; do sleep 2; done
done

echo "[aikosh-20g] Running step-boundary pause -> reset_prefix_cache -> wake_up drill..."
T_START=$(date +%s%3N)
curl -sf -X POST "http://localhost:8001/sleep?level=1" || true
curl -sf -X POST "http://localhost:8002/sleep?level=1" || true
curl -sf -X POST "http://localhost:8001/reset_prefix_cache" || true
curl -sf -X POST "http://localhost:8002/reset_prefix_cache" || true
curl -sf -X POST "http://localhost:8001/wake_up" || true
curl -sf -X POST "http://localhost:8002/wake_up" || true
T_END=$(date +%s%3N)
echo "[aikosh-20g] Flush+wake duration_ms=$((T_END - T_START))"

echo "[aikosh-20g] Running SIGKILL worker-0 failover drill..."
KILL_START=$(date +%s%3N)
kill -9 "$W1_PID" || true
until curl -sf "http://localhost:8002/health" >/dev/null; do sleep 0.1; done
KILL_END=$(date +%s%3N)
echo "[aikosh-20g] Surviving worker health check recovery_ms=$((KILL_END - KILL_START))"
