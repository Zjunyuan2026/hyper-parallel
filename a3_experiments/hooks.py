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
"""Explicit, process-local experiment hooks over the unchanged upstream runtime.

Ordinary SP uses HP's declared Shard(1)/Partial boundaries, without PIK.
The unequal-G ablation deliberately perturbs inference PIK after the normal
structure audit. Its actual arithmetic is logged separately from the upstream
shared-plan fingerprint, which is NOT evidence of equality for this ablation.
"""
from __future__ import annotations

from copy import deepcopy
from functools import wraps
import json
import logging
import os
from pathlib import Path

_LOG = logging.getLogger(__name__)


def _enabled() -> bool:
    return os.environ.get("A3_EXPERIMENT_ID") in {
        "dense_grpo", "dense_batch", "dense_full_g4", "moe_grpo", "moe_batch",
        "moe_full_g4", "moe_nonshared_g4_g2", "moe_full_g8", "moe_full_g16",
    }


def initialize_policy() -> dict:
    """Install the same official Level 3 policy after selecting the NPU."""
    from hyper_rl.unified_execution.batch_invariant import initialize_batch_invariant

    state = initialize_batch_invariant({"fill_uninitialized_memory": False})
    _LOG.info("EXPERIMENT_BATCH_POLICY %s", state)
    return state


def install_training_hooks() -> None:
    """Enable the narrowly scoped ordinary-SP experiment and native batch policy."""
    if not _enabled():
        raise RuntimeError("Experimental hooks require an explicit matrix experiment ID")
    import hyper_rl.config.validate as validation
    from hyper_rl.trainer.build import _TrainerBuilder
    import hyper_rl.trainer.build as builder

    original = validation._validate_accelerator_options
    if getattr(original, "_a3_hook", False):
        return

    @wraps(original)
    def validate(train, accelerator, config, algorithm):
        native = config["rollout"]["vllm"].get("model_implementation") == "native"
        if not native or not accelerator.get("sequence_parallel", False):
            return original(train, accelerator, config, algorithm)
        if (algorithm.name != "grpo" or accelerator.get("cp", 1) != 1
                or accelerator.get("pp", 1) != 1 or accelerator.get("tp") != 4
                or train.get("token_log_probs_mode") != "dense" or "consistency" in config):
            raise ValueError("Ordinary SP adapter only supports the declared TP4/CP1/PP1 dense-logprob GRPO")
        entries = train.get("plan_overrides", [])
        serialized = json.dumps(entries)
        if "pik" in serialized.lower() or "unified_execution" in serialized:
            raise ValueError("The native SP controls must not contain PIK or unified model replacements")
        # Upstream rejects SP without PIK as an integration boundary. Validate
        # every other option unchanged; the real builder retains SP=True.
        checked = deepcopy(accelerator)
        checked["sequence_parallel"] = False
        original(train, checked, config, algorithm)
        _LOG.info("EXPERIMENT_ORDINARY_SP using HP native layout boundaries; PIK disabled")

    validate._a3_hook = True
    validation._validate_accelerator_options = validate
    original_build = _TrainerBuilder._build_actor_model

    @wraps(original_build)
    def build_actor(self, train_config, unified):
        if os.environ.get("A3_BATCH_POLICY") == "1" and unified is None:
            initialize_policy()
        return original_build(self, train_config, unified)

    _TrainerBuilder._build_actor_model = build_actor
    original_role = builder.build_role_model

    @wraps(original_role)
    def build_role(runtime_config, distributed_setup, **kwargs):
        model = original_role(runtime_config, distributed_setup, **kwargs)
        mesh = distributed_setup.mesh_context
        native = os.environ.get("A3_EXPERIMENT_ID", "").endswith(("_grpo", "_batch"))
        if mesh.sequence_parallel and native:
            from a3_experiments.native_sp import bind_native_sp
            bind_native_sp(model, mesh.tp_size)
        return model

    builder.build_role_model = build_role


def install_worker_hooks() -> None:
    """Run through vLLM's plugin lifecycle in each independent inference worker."""
    if not _enabled():
        return
    if os.environ.get("A3_NATIVE_BATCH") == "1":
        from vllm_ascend.worker.worker import NPUWorker

        original = NPUWorker.load_model
        if not getattr(original, "_a3_hook", False):
            @wraps(original)
            def load_model(self, *args, **kwargs):
                state = initialize_policy()
                directory = Path(os.environ["A3_EXPERIMENT_OUTPUT"])
                directory.mkdir(parents=True, exist_ok=True)
                (directory / f"native-policy-worker-{os.getpid()}.json").write_text(
                    json.dumps({"pid": os.getpid(), "policy": state}, default=str, indent=2), encoding="utf-8")
                return original(self, *args, **kwargs)
            load_model._a3_hook = True
            NPUWorker.load_model = load_model
    if os.environ.get("A3_EXPERIMENT_ID") == "moe_nonshared_g4_g2":
        from hyper_rl.unified_execution.vllm import qwen3
        from hyper_parallel.components.parallelism_invariant.row_parallel_linear import PikPlan, prepare_pik, pik_linear
        from hyper_rl.unified_execution.modules.row_parallel_linear import PikLinear

        original = qwen3.optimize_rollout_projections
        if getattr(original, "_a3_hook", False):
            return

        @wraps(original)
        def perturb(model):
            actual = []
            for name, module in model.named_modules():
                if not isinstance(module, PikLinear):
                    continue
                context = module.pik_context
                if context.plan.num_leaves != 4 or context.world_size != 2:
                    raise ValueError("Unequal-G ablation requires original G4 and inference TP2")
                module.pik_context = prepare_pik(
                    context.global_k, context.output_features,
                    plan=PikPlan(num_leaves=2, leaf_layout=context.plan.leaf_layout), group=context.group,
                    sequence_parallel=context.sequence_parallel, sequence_dim=context.sequence_dim,
                    transport=context.transport, policy={"fill_uninitialized_memory": False},
                )
                actual.append({"module": name, "declared_shared_g": 4, "actual_rollout_g": 2,
                               "two_leaf_fast_path": False})
            if not actual:
                raise RuntimeError("Unequal-G ablation found no inference PIK modules")
            directory = Path(os.environ["A3_EXPERIMENT_OUTPUT"])
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"ablation-worker-{os.getpid()}.json").write_text(
                json.dumps({"contract_intentionally_perturbed": True, "modules": actual}, indent=2),
                encoding="utf-8",
            )
            _LOG.warning("EXPERIMENT_NUMERICAL_ABLATION actual inference G2; upstream shared-plan G4 is not equality evidence")
            result = original(model)
            # Isolate leaf count: do not introduce the G=TP=2 inference shortcut.
            for module in model.modules():
                if isinstance(module, PikLinear):
                    module.compute_projection = pik_linear
            return result

        perturb._a3_hook = True
        qwen3.optimize_rollout_projections = perturb
