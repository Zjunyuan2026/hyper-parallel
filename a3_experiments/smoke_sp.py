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
"""Four-device A2 integration smoke: native SP, real forward/backward, no rollout."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    """Create a separate tiny checkpoint or exercise the actual HP native-SP path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=["dense", "moe"], required=True)
    parser.add_argument("--method", choices=["grpo", "batch", "full_g4"], default="grpo")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    import yaml
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    checkpoint = args.checkpoint or args.output / "checkpoint"
    if args.create:
        torch.manual_seed(1207)
        values = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=4, head_dim=128,
                      max_position_embeddings=4096, attention_dropout=0., tie_word_embeddings=False)
        if args.family == "moe":
            values.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256)
            config = Qwen3MoeConfig(**values)
            model = Qwen3MoeForCausalLM(config)
        else:
            config = Qwen3Config(**values)
            model = Qwen3ForCausalLM(config)
        model.save_pretrained(checkpoint)
        if args.family == "moe":
            config_path = checkpoint / "config.json"
            metadata = json.loads(config_path.read_text())
            metadata["num_experts"] = 8
            config_path.write_text(json.dumps(metadata))
        return
    os.environ["A3_EXPERIMENT_ID"] = f"{args.family}_{args.method}"
    os.environ["A3_BATCH_POLICY"] = "1" if args.method == "batch" else "0"
    from a3_experiments.hooks import install_training_hooks
    install_training_hooks()
    from hyper_rl.trainer.build import build_trainer

    config = yaml.safe_load((args.root / "hyper_parallel/rl/examples/gsm8k/configs" /
                             f"{args.family}_{args.method}.yaml").read_text())
    config["model"].update(weights_path=str(checkpoint), tokenizer_path="/models/Qwen3-30B-A3B",
                            registry_name=f"native_sp_smoke_{args.family}")
    config["data"].update(train_path="/data/gsm8k/train.parquet", test_path="/data/gsm8k/test.parquet",
                           max_train_samples=2, max_prompt_length=32)
    config["evaluation"]["enabled"] = False
    config["algorithm"]["kl_coef"] = 0.
    train = config["train"]
    train.update(max_steps=1, prompt_batch_size=1, micro_batch_size=1, response_mini_batch_size=2)
    train["accelerator"].update(dp_shard=1, ep=4 if args.family == "moe" else 1, edp_shard=1,
                                offload_during_rollout=False, activation_checkpoint="full")
    train["checkpoint"].update(save_final=False, output_dir=str(args.output / "unused-checkpoints"))
    train["optimizer"]["lr"] = .001
    config["rollout"]["num_return_sequences"] = 2
    config["rollout"]["vllm"].update(data_parallel_size=2, tensor_parallel_size=2)
    if args.family == "moe" and args.method == "full_g4":
        config["rollout"]["vllm"]["expert_parallel_size"] = 4
    trainer = build_trainer(config)
    try:
        torch.manual_seed(517)
        ids = torch.randint(1, 500, (2, 19), device=trainer.device)
        mask = torch.ones_like(ids)
        mask[0, -3:] = 0
        with torch.no_grad():
            scores = trainer.actor.sequence_log_probs(ids, mask)
        if tuple(scores.shape) != (2, 18) or not bool(scores.isfinite().all()):
            raise AssertionError("Native SP did not restore full logical token coordinates")
        from hyper_rl.data.contracts import ExperienceBatch
        actions = mask.clone()
        actions[:, :4] = 0
        rewards = torch.tensor([1., -1.], device=trainer.device)
        experience = ExperienceBatch(trajectories=(), sequences=ids, attention_mask=mask, action_mask=actions,
                                     rewards=rewards, old_log_probs=scores.detach(), responses=("", ""),
                                     generation_seconds=0., advantages=rewards[:, None].expand_as(scores).clone())
        def local(parameter):
            return parameter.to_local() if hasattr(parameter, "to_local") else parameter
        before = {name: local(parameter).detach().cpu().clone()
                  for name, parameter in trainer.actor.actor_model.named_parameters()}
        metrics = trainer.actor.update(experience)
        if not torch.isfinite(torch.tensor(metrics.gradient_norm)) or metrics.gradient_norm <= 0:
            raise AssertionError("The production Actor update did not observe a finite nonzero gradient")
        changed = any(not torch.equal(before[name], local(parameter).detach().cpu())
                      for name, parameter in trainer.actor.actor_model.named_parameters())
        if not changed:
            raise AssertionError("The production Actor optimizer did not update parameters")
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"rank{dist.get_rank()}.json").write_text(json.dumps({
            "family": args.family, "method": args.method, "tp": 4, "sp": True, "ep": 4 if args.family == "moe" else 1,
            "scores_shape": list(scores.shape), "gradient_norm": metrics.gradient_norm, "parameters_changed": changed,
            "scope": "tiny A2 TP4/SP forward and Actor update; not full-model/A3 acceptance",
        }, indent=2))
    finally:
        trainer.lifecycle.close()


if __name__ == "__main__":
    main()
