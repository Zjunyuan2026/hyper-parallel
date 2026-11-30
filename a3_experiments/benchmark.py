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
"""Fixed-weight rollout cost with repeated prompts and enforced output length."""
from __future__ import annotations

import json
from pathlib import Path


def run_benchmark(trainer, config: dict, output: Path) -> None:
    """Measure six repeats, excluding two warmups, without policy updates."""
    import torch
    import torch.distributed as dist
    from a3_experiments.recording import append_json

    rank = dist.get_rank()
    batch = next(iter(trainer.train_dataloader))
    trainer.residency.release()
    trainer.residency.move(offload=True)
    trainer.rollout_engine.prepare_for_rollout()
    rows = []
    try:
        for index in range(6):
            timings = {}
            _, rollout = trainer._generate_training_rollout(batch, timings)
            expected = config["rollout"]["max_new_tokens"]
            real = [row for row in rollout.trajectories if not row.metadata.get("dp_padding", False)]
            if not real or any(int(row.action_mask.sum()) != expected for row in real):
                raise RuntimeError("Fixed-workload requests did not produce exactly the requested token budget")
            totals = torch.tensor([sum(int(row.action_mask.sum()) for row in real)],
                                  device=trainer.device, dtype=torch.float64)
            elapsed = totals.new_tensor([timings["gen"]])
            if trainer.parallel_dims.dp_size > 1:
                dist.all_reduce(totals, group=trainer._dp_group_info.group)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=trainer._dp_group_info.group)
            row = {"repeat": index, "warmup": index < 2, "policy_version": trainer.state.global_step,
                   "output_tokens": int(totals.item()), "rollout_seconds": elapsed.item(),
                   "output_tokens_per_second": totals.item() / elapsed.item()}
            if rank == 0:
                append_json(output / "fixed-workload.jsonl", row)
                rows.append(row)
    finally:
        trainer.lifecycle.close()
    if rank == 0:
        measured = rows[2:]
        (output / "benchmark-summary.json").write_text(json.dumps({
            "scope": "rollout only; fixed weights/prompts/output lengths; prefix cache disabled",
            "measured_repeats": len(measured),
            "tokens_per_second": sum(row["output_tokens"] for row in measured) /
                                 sum(row["rollout_seconds"] for row in measured),
        }, indent=2))
