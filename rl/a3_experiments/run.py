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
"""Run one declared experiment directly from unchanged upstream Hyper-RL source."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path


def main() -> None:
    """Load explicit YAML and install fork-owned adapters before model construction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fixed-workload", action="store_true")
    args, overrides = parser.parse_known_args()
    import torch
    import hyper_parallel
    import hyper_rl
    from hyper_rl.config.loader import load_config
    from a3_experiments.hooks import install_training_hooks
    from a3_experiments.recording import attach_recording

    expected = "1.2.0.dev20261128+gcb2dabb5"
    if version("hyper_parallel") != expected:
        raise RuntimeError(f"Expected pinned HyperParallel wheel {expected}")
    site = Path(os.environ["A3_RUNTIME_SITE"]).resolve()
    source = Path(os.environ["A3_SOURCE_ROOT"]).resolve()
    for module, directory in [(hyper_parallel, site), (hyper_rl, source / "hyper_rl")]:
        if not Path(module.__file__).resolve().is_relative_to(directory):
            raise RuntimeError(f"Runtime source shadowing: {module.__file__}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    install_training_hooks()
    from hyper_rl.trainer.build import build_trainer

    config = load_config(str(args.config), overrides)
    if args.fixed_workload:
        if args.profile:
            raise ValueError("Run profiler and fixed-workload timing separately")
        config["rollout"]["ignore_eos"] = True
        config["rollout"]["vllm"]["enable_prefix_caching"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        (args.output / "resolved_config.json").write_text(json.dumps(config, indent=2))
        (args.output / "imports.json").write_text(json.dumps({"hyper_parallel": hyper_parallel.__file__,
                    "hyper_rl": hyper_rl.__file__, "hyper_parallel_version": expected,
                    "a3_validated": False, "experiment": os.environ["A3_EXPERIMENT_ID"]}, indent=2))
    trainer = build_trainer(config)
    if args.fixed_workload:
        from a3_experiments.benchmark import run_benchmark
        run_benchmark(trainer, config, args.output)
        return
    strict = os.environ["A3_EXPERIMENT_ID"].split("_", 1)[1].startswith("full_")
    attach_recording(trainer, args.output, strict=strict)
    if args.profile:
        from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler
        from torch.profiler import schedule
        original = trainer._train_step
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU], record_shapes=True,
                     profile_memory=True, schedule=schedule(wait=2, warmup=1, active=3, repeat=1),
                     on_trace_ready=tensorboard_trace_handler(str(args.output / "profiler"))) as trace:
            def profiled(batch):
                result = original(batch)
                trace.step()
                return result
            trainer._train_step = profiled
            trainer.train()
    else:
        trainer.train()
    if rank == 0:
        from a3_experiments.aggregate import aggregate_result
        if os.environ.get("A3_SAVE_RAW", "1") == "1":
            aggregate_result(args.output)
        (args.output / "completed.json").write_text(json.dumps({"completed_steps": trainer.state.global_step,
              "requested_steps": config["train"]["max_steps"], "strict_probability_gate": strict,
              "profile_run_exclude_from_latency": args.profile, "a3_validated": False}, indent=2))
        from a3_experiments.plot import render
        render([args.output], args.output / "learning-and-cost.png")


if __name__ == "__main__":
    main()
