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
share=${GSM8K_SHARE_ROOT:-/mnt/share/zjy1}
data=${GSM8K_DATA:-$share/datasets/gsm8k/prepared-6400-500}
image=${GSM8K_IMAGE:-hyper-rl:consistency-v0.30.0-cann9.2.1-a3-runtime-arm64}
if [[ -f "$data/train.parquet" && -f "$data/test.parquet" ]]; then
  echo "Reusing $data; training preflight checks row counts and records hashes"
  exit 0
fi
source_data=${GSM8K_SOURCE_DATA:-}
if [[ -z "$source_data" && -f "$share/datasets/gsm8k/prepared/train.parquet" && -f "$share/datasets/gsm8k/prepared/test.parquet" ]]; then
  source_data=$share/datasets/gsm8k/prepared
fi
options=()
arguments=(--destination /prepared)
if [[ -n "$source_data" ]]; then
  [[ -f "$source_data/train.parquet" && -f "$source_data/test.parquet" ]] || { echo "Missing full source splits: $source_data" >&2; exit 1; }
  source_data=$(realpath -- "$source_data")
  options+=(-v "$source_data:/full:ro" --network none)
  arguments+=(--source /full)
else
  cache=${GSM8K_CACHE_ROOT:-$share/cache}/huggingface
  mkdir -p -- "$cache"
  cache=$(realpath -- "$cache")
  options+=(-v "$cache:/cache" -e HF_HOME=/cache --network host
            -e HF_ENDPOINT -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY)
  arguments+=(--revision "${GSM8K_DATA_REVISION:-main}")
fi
mkdir -p -- "$data"
data=$(realpath -- "$data")
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$repo/a3_experiments:/adapter:ro" -v "$data:/prepared" \
  "${options[@]}" --entrypoint python "$image" /adapter/prepare_data.py "${arguments[@]}"
