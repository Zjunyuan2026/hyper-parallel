#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed to in writing, software is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
set -euo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$scripts/../../../.." && pwd)
experiment=${1:?Usage: run_experiment.sh EXPERIMENT [50] [--dry-run|--profile]}
shift
steps=50
if (( $# )) && [[ $1 =~ ^[0-9]+$ ]]; then steps=$1; shift; fi
[[ $steps =~ ^[1-9][0-9]*$ ]] || exit 2
python "$repo/rl/a3_experiments/verify.py" --root "$repo" --experiment "$experiment"
if [[ ${1:-} == --dry-run ]]; then exit 0; fi
profile=()
if [[ ${1:-} == --profile || ${1:-} == --fixed-workload ]]; then profile=("$1"); shift; fi
if (( $# )); then echo 'Unexpected arguments; edit the explicit recipe instead of hidden overrides' >&2; exit 2; fi
case "$experiment" in
  dense_grpo|dense_batch|dense_full_g4) model_name=Qwen3-4B ;;
  moe_grpo|moe_batch|moe_full_g4|moe_nonshared_g4_g2|moe_full_g8|moe_full_g16) model_name=Qwen3-30B-A3B ;;
  *) exit 2 ;;
esac
model=$(realpath -- "${GSM8K_MODEL:-/models/$model_name}")
data=$(realpath -- "${GSM8K_DATA:-/data/gsm8k}")
for file in "$model/config.json" "$data/train.parquet" "$data/test.parquet"; do
  [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
result="${GSM8K_RESULTS:-/results}/$experiment-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p -- "$(dirname -- "$result")"
mkdir -- "$result"
result=$(realpath -- "$result")
exec > >(tee "$result/train.log") 2>&1
export A3_EXPERIMENT_ID="$experiment" A3_EXPERIMENT_OUTPUT="$result"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export VLLM_PLUGINS=ascend,hyper_rl,a3_experiments VLLM_BATCH_INVARIANT=0 VLLM_ASCEND_ENABLE_NZ=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export VLLM_SERVER_DEV_MODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-64600}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-64600-64799}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2} HYPER_RL_VLLM_CPU_THREADS=${HYPER_RL_VLLM_CPU_THREADS:-1}
export HYPER_RL_FAILURE_DIR="$result" A3_BATCH_POLICY=0 A3_NATIVE_BATCH=0
unset HYPER_RL_CONSISTENCY_PROFILE HYPER_RL_UNIFIED_EXECUTION
case "$experiment" in
  *_grpo) unset HCCL_DETERMINISTIC LCCL_DETERMINISTIC ;;
  *_batch) export A3_BATCH_POLICY=1 A3_NATIVE_BATCH=1 HCCL_DETERMINISTIC=true ;;
  *) export A3_BATCH_POLICY=1 HCCL_DETERMINISTIC=true ;;
esac
site="$result/runtime-site"
mkdir -- "$site"
export A3_RUNTIME_SITE="$site" A3_SOURCE_ROOT="$repo/rl" A3_SOURCE_RUNTIME=1
cd "$result"
unset PYTHONPATH
# Rebuild the vendor environment after clearing inherited Python paths. The CANN
# acl bindings are supplied through PYTHONPATH, not the Python installation.
set +u
source /usr/local/Ascend/cann/set_env.sh
set -u
# Install only binary dependencies; both RL modules execute from the read-only source mount.
python -m pip install --no-index --no-deps --target "$site" \
  "$repo"/wheels/hyper_parallel-*.whl \
  "$repo"/wheels/flash_attn_npu-*.whl "$repo"/wheels/runtime/*.whl
export PYTHONPATH="$repo/rl:$site${PYTHONPATH:+:$PYTHONPATH}"
python "$repo/rl/a3_experiments/check_vllm.py" --output "$result"
python "$repo/rl/a3_experiments/preflight.py" --root "$repo" --model "$model" --family "$model_name" --data "$data" --output "$result"
config="$repo/rl/examples/gsm8k/configs/$experiment.yaml"
threads=$(python -m hyper_rl.utils.cpu_threads --config "$config" --local-world-size 16 --report "$result/cpu-threads.json")
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
monitor_resources() {
  while true; do
    date --iso-8601=seconds
    awk '/^(MemTotal|MemAvailable|SwapFree):/' /proc/meminfo
    npu-smi info || true
    sleep 10
  done
}
monitor_resources > "$result/resources.log" 2>&1 &
monitor_pid=$!
finish() {
  status=$?
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  printf '%s\n' "$status" > "$result/exit_code"
}
trap finish EXIT
python -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nnodes=1 --nproc-per-node=16 \
  --module a3_experiments.run "$config" --output "$result" "${profile[@]}" \
  "--model.weights_path=$model" "--model.tokenizer_path=$model" \
  "--data.train_path=$data/train.parquet" "--data.test_path=$data/test.parquet" \
  "--train.max_steps=$steps" "--train.checkpoint.output_dir=$result/checkpoints"
