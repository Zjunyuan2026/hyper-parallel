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
"""Check real hardware, isolated import origins and full checkpoint identity."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform


def main() -> None:
    """Fail closed before distributed initialization on incompatible environments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=["Qwen3-4B", "Qwen3-30B-A3B"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch
    import torch_npu
    import hyper_parallel
    import hyper_rl
    import pandas as pd

    del torch_npu
    site = Path(os.environ["A3_RUNTIME_SITE"]).resolve()
    source = (args.root / "rl").resolve()
    for module, directory in [(hyper_parallel, site), (hyper_rl, source / "hyper_rl")]:
        if not Path(module.__file__).resolve().is_relative_to(directory):
            raise RuntimeError(f"Runtime source shadowing: {module.__file__}")
    lock = json.loads((args.root / "vendor/hyper-rl/UPSTREAM_LOCK.json").read_text())
    for name, expected in lock["files"].items():
        if name.startswith("hyper_rl/") and name.endswith(".py"):
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Upstream source differs: {name}")
    config = json.loads((args.model / "config.json").read_text())
    expected_type = "qwen3" if args.family == "Qwen3-4B" else "qwen3_moe"
    if config.get("model_type") != expected_type:
        raise ValueError("Checkpoint model type does not match the selected experiment")
    expected_layers = 36 if args.family == "Qwen3-4B" else 48
    if config.get("num_hidden_layers") != expected_layers:
        raise ValueError(f"Expected full {args.family}: {expected_layers} layers")
    if expected_type == "qwen3_moe" and config.get("num_experts") != 128:
        raise ValueError("Expected the full 128-expert MoE checkpoint")
    datasets = {}
    for split, expected in [("train", 6400), ("test", 500)]:
        file = args.data / f"{split}.parquet"
        frame = pd.read_parquet(file)
        if len(frame) != expected or not {"prompt", "extra_info"}.issubset(frame.columns):
            raise ValueError(f"Expected the fixed {expected}-question {split} split with prompt/extra_info")
        datasets[split] = {"questions": expected, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    if torch.npu.device_count() != 16:
        raise RuntimeError("The production recipes require exactly 16 visible logical NPUs")
    versions = {name: version(name) for name in ["torch", "torch-npu", "hyper_parallel", "vllm", "vllm-ascend", "flash-attn-npu"]}
    if versions["hyper_parallel"] != "1.2.0.dev20261128+gcb2dabb5":
        raise RuntimeError("The official Hyper-RL pinned wheel is required")
    for name in ["vllm", "vllm-ascend"]:
        if versions[name].split("+")[0] != "0.30.0":
            raise RuntimeError(f"Expected {name} 0.30.0")
    evidence = {"architecture": platform.machine(), "versions": versions, "datasets": datasets,
                "hyper_parallel_import": hyper_parallel.__file__, "hyper_rl_import": hyper_rl.__file__,
                "layers": expected_layers, "device_count": torch.npu.device_count(),
                "device_names": [torch.npu.get_device_name(i) for i in range(16)],
                "a3_validation_status": "requires_actual_completed_run"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "environment.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
