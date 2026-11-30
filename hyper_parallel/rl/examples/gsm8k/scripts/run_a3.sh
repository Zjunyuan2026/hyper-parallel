#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed to in writing, software is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
set -euo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$scripts/../../../../.." && pwd)
experiment=${1:?Usage: run_a3.sh EXPERIMENT [50] [--dry-run|--profile]; run_a3.sh all 2}
shift
if [[ $experiment == all ]]; then
  if (( $# == 0 )); then set -- 2; fi
  for entry in dense_grpo dense_batch dense_full_g4 moe_grpo moe_batch moe_full_g4 \
               moe_nonshared_g4_g2 moe_full_g8 moe_full_g16; do
    echo "Starting experiment: $entry"
    bash "$scripts/run_a3.sh" "$entry" "$@"
  done
  exit 0
fi
case "$experiment" in
  dense_grpo|dense_batch|dense_full_g4) model_name=Qwen3-4B ;;
  moe_grpo|moe_batch|moe_full_g4|moe_nonshared_g4_g2|moe_full_g8|moe_full_g16) model_name=Qwen3-30B-A3B ;;
  *) echo "Unknown experiment: $experiment" >&2; exit 2 ;;
esac
steps=50
if (( $# )) && [[ $1 =~ ^[0-9]+$ ]]; then steps=$1; shift; fi
[[ $steps =~ ^[1-9][0-9]*$ ]] || exit 2
image=${GSM8K_IMAGE:-hyper-rl:consistency-v0.30.0-cann9.2.1-a3-runtime-arm64}
share=${GSM8K_SHARE_ROOT:-/mnt/share/zjy1}
model=${GSM8K_MODEL:-$share/models/$model_name}
data=${GSM8K_DATA:-$share/datasets/gsm8k/prepared-6400-500}
results=${GSM8K_RESULTS:-$share/rl-nine-experiments}
command=(docker run --rm --network host --ipc host --privileged --shm-size 64g
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
  -v "$repo:/source:ro" -v "$model:/models/$model_name:ro" -v "$data:/data/gsm8k:ro"
  -v "$results:/results" -w /tmp
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
  "$image" bash -c
  'set -eo pipefail; source /usr/local/Ascend/cann/set_env.sh; exec bash /source/hyper_parallel/rl/examples/gsm8k/scripts/run_experiment.sh "$@"'
  a3 "$experiment" "$steps")
if [[ ${1:-} == --dry-run ]]; then
  printf '%q ' "${command[@]}"; printf '\n'; exit 0
fi
if (( $# )); then
  [[ $# == 1 && ( $1 == --profile || $1 == --fixed-workload ) ]] || { echo 'Only --profile, --fixed-workload or --dry-run is supported' >&2; exit 2; }
  command+=("$1")
fi
[[ -d "$model" ]] || { echo "Missing $model" >&2; exit 1; }
bash "$scripts/prepare_data.sh"
mkdir -p -- "$results"
# Preserve the original A3 launcher's strict process-table occupancy check.
npu-smi info | python3 "$repo/a3_experiments/device_table.py"
exec "${command[@]}"
