# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Validate every real recipe through upstream parsing without starting a job."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch


def main() -> None:
    """Use explicit model metadata paths; mocked device count is config-only evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import yaml
    from a3_experiments.verify import verify_sources
    from a3_experiments.hooks import install_training_hooks
    from hyper_rl.algorithm import build_algorithm
    from hyper_rl.config.resolve import resolve_unified_execution_config
    from hyper_rl.config.limits import resolve_vllm_automatic_limits
    from hyper_rl.config.validate import validate_config

    verify_sources(args.root)
    base = args.root / "hyper_parallel/rl/examples/gsm8k"
    rows = json.loads((base / "matrix.json").read_text())
    results = []
    for row in rows:
        os.environ["A3_EXPERIMENT_ID"] = row["id"]
        install_training_hooks()
        config = yaml.safe_load((base / row["config"]).read_text())
        train = config["train"]["accelerator"]
        infer = config["rollout"]["vllm"]
        if (train["tp"], train["dp_shard"], train["sequence_parallel"], infer["tensor_parallel_size"],
                infer["data_parallel_size"], infer["sequence_parallel"]) != (4, 4, True, 2, 8, False):
            raise ValueError(f"Matrix topology drift: {row['id']}")
        if config["train"]["prompt_batch_size"] * train["dp_shard"] != 128:
            raise ValueError("Global prompt batch changed")
        config["model"].update(weights_path=str(args.models / row["model"]),
                                tokenizer_path=str(args.models / row["model"]))
        config["data"].update(train_path=str(args.data / "train.parquet"), test_path=str(args.data / "test.parquet"))
        config = resolve_vllm_automatic_limits(resolve_unified_execution_config(config))
        with patch.object(torch.accelerator, "current_accelerator", return_value=torch.device("npu")), \
                patch.object(torch.npu, "device_count", return_value=16):
            validate_config(config, build_algorithm(config["algorithm"]))
        negative = deepcopy(config)
        negative["train"]["accelerator"]["cp"] = 2
        if row["plain_sp"]:
            try:
                with patch.object(torch.accelerator, "current_accelerator", return_value=torch.device("npu")):
                    validate_config(negative, build_algorithm(negative["algorithm"]))
            except ValueError:
                pass
            else:
                raise AssertionError("The ordinary-SP adapter accepted an unsupported CP topology")
        results.append({"id": row["id"], "upstream_config_validation": "passed",
                        "hardware_execution": "not_run", "device_count_mocked_for_config_check": True})
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
