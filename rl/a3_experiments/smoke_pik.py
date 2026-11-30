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
"""Two-device evidence for shared-G invariance and the explicit G2 perturbation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    """Compare TP1/TP2 at each G, then check the real ablation hook's arithmetic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    from torch import nn
    from hyper_parallel.components.parallelism_invariant.row_parallel_linear import PikPlan, prepare_pik, pik_linear
    from hyper_rl.unified_execution.modules.row_parallel_linear import PikLinear

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(902)
        full_x = torch.randn(19, 256).bfloat16().to("npu")
        full_w = torch.randn(64, 256).bfloat16().to("npu")
        local_x = full_x[:, rank * 128:(rank + 1) * 128].contiguous()
        local_w = full_w[:, rank * 128:(rank + 1) * 128].contiguous()
        observed = []
        for leaves in [4, 8, 16]:
            context = prepare_pik(256, 64, plan=PikPlan(leaves), group=dist.group.WORLD)
            reference = prepare_pik(256, 64, plan=PikPlan(leaves), group=None)
            actual = pik_linear(local_x, local_w, context=context)
            expected = pik_linear(full_x, full_w, context=reference)
            if not torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
                raise AssertionError(f"PIK TP1/TP2 changed bytes at G{leaves}")
            observed.append({"g": leaves, "tp1_tp2_byte_equal": True})
        original_context = prepare_pik(256, 64, plan=PikPlan(4), group=dist.group.WORLD)
        module = nn.Linear(128, 64, bias=False, device="npu", dtype=torch.bfloat16)
        with torch.no_grad():
            module.weight.copy_(local_w)
        model = nn.Sequential(PikLinear(module, original_context))
        os.environ.update(A3_EXPERIMENT_ID="moe_nonshared_g4_g2", A3_EXPERIMENT_OUTPUT=str(args.output))
        from a3_experiments.hooks import install_worker_hooks
        from hyper_rl.unified_execution.vllm import qwen3
        install_worker_hooks()
        qwen3.optimize_rollout_projections(model)
        if model[0].pik_context.plan.num_leaves != 2 or model[0].compute_projection is not pik_linear:
            raise AssertionError("The ablation hook did not install generic G2 arithmetic")
        context2 = prepare_pik(256, 64, plan=PikPlan(2), group=dist.group.WORLD)
        with torch.no_grad():
            actual = model(local_x)
            expected = pik_linear(local_x, local_w, context=context2)
        if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
            raise AssertionError("Ablated projection differs from the independent G2 reference")
        (args.output / f"rank{rank}.json").write_text(json.dumps({
            "shared_g_checks": observed, "nonshared_hook_actual_g": 2,
            "nonshared_hook_matches_g2_reference": True, "scope": "A2 operator check, not full-model/A3 acceptance",
        }, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
