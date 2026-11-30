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
"""Independent pre-update evidence and original upstream metric capture."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time


def append_json(path: Path, value: dict) -> None:
    """Write finite JSON evidence without fabricating missing measurements."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


class Tracker:
    """Retain upstream training, timing and evaluation metrics unchanged."""

    def __init__(self, tracker, output: Path) -> None:
        self.tracker = tracker
        self.output = output

    def __getattr__(self, name):
        return getattr(self.tracker, name)

    def log(self, metrics, *, step, **kwargs) -> None:
        self.tracker.log(metrics, step=step, **kwargs)
        if int(os.environ.get("RANK", "0")) == 0:
            append_json(self.output / "metrics.jsonl", {"step": step, **metrics})


def attach_recording(trainer, output: Path, *, strict: bool) -> None:
    """Compare real sampled probabilities with the same-version Actor anchor."""
    import torch

    output.mkdir(parents=True, exist_ok=True)
    trainer._tracker = Tracker(trainer._tracker, output)
    original = trainer.targets.prepare
    rank = int(os.environ.get("RANK", "0"))
    raw = output / "raw" / f"rank{rank}"
    raw.mkdir(parents=True, exist_ok=True)

    def observe(experience, metrics, rollout, timings):
        if trainer.state.global_step == 0:
            worker_count = (trainer.resolved_config["rollout"]["vllm"]["data_parallel_size"] *
                            trainer.resolved_config["rollout"]["vllm"]["tensor_parallel_size"])
            if os.environ.get("A3_NATIVE_BATCH") == "1":
                if len(list(output.glob("native-policy-worker-*.json"))) < worker_count:
                    raise RuntimeError("Not all native inference workers installed the Batch policy")
            if os.environ.get("A3_EXPERIMENT_ID") == "moe_nonshared_g4_g2":
                if len(list(output.glob("ablation-worker-*.json"))) < worker_count:
                    raise RuntimeError("Not all inference workers reported the intended G2 ablation")
        started = time.perf_counter()
        if trainer.targets.old_log_prob_source != "actor":
            raise RuntimeError("The matrix requires the independent pre-update Actor anchor")
        version = int(trainer.state.global_step)
        if rollout.worker_policy_version != version:
            raise RuntimeError(f"Policy versions differ: sampler={rollout.worker_policy_version}, actor={version}")
        if experience.rollout_log_probs is None:
            raise RuntimeError("Missing independent sampler log-probabilities")
        mask = experience.loss_action_mask.detach().bool().cpu()
        actor_raw = experience.old_log_probs.detach().cpu()
        sampler_raw = experience.rollout_log_probs.detach().cpu()
        actor, sampler = actor_raw[mask].double(), sampler_raw[mask].double()
        if not bool(actor.isfinite().all() and sampler.isfinite().all()):
            raise RuntimeError("Nonfinite probability evidence")
        count = actor.numel()
        delta = actor - sampler
        ratio = delta.exp()
        if not bool(ratio.isfinite().all()):
            raise RuntimeError("FP64 importance-ratio overflow; raw log ratios require separate analysis")
        nonzero = int((delta != 0).sum())
        byte_mismatch = None
        if actor_raw.dtype == sampler_raw.dtype:
            first = actor_raw[mask].contiguous().view(torch.uint8)
            second = sampler_raw[mask].contiguous().view(torch.uint8)
            byte_mismatch = int((first != second).sum())
        values = {"step": version + 1, "rank": rank, "actor_version": version,
                  "sampler_version": rollout.worker_policy_version, "valid_tokens": count,
                  "logprob_byte_mismatches": byte_mismatch, "full_logits_bytes": "not_measured_by_this_observer"}
        if count:
            quantiles = torch.tensor([0., .01, .05, .5, .95, .99, 1.], dtype=torch.float64)
            edges = torch.linspace(-4., 4., 129, dtype=torch.float64)
            histogram = torch.histogram(delta, bins=edges)
            values.update({"k3_impl": float((torch.expm1(delta) - delta).mean()),
                           "actor_logprob_mean": float(actor.mean()), "sampler_logprob_mean": float(sampler.mean()),
                           "logprob_diff_mean": float(delta.abs().mean()), "logprob_diff_max": float(delta.abs().max()),
                           "logprob_diff_signed_mean": float(delta.mean()),
                           "logprob_diff_nonzero_fraction": nonzero / count,
                           "ratio_quantiles": torch.quantile(ratio, quantiles).tolist(),
                           "ratio_quantile_levels": quantiles.tolist(),
                           "ratio_histogram_edges": edges.exp().tolist(),
                           "ratio_histogram_counts": histogram.hist.tolist(),
                           "ratio_histogram_underflow": int((delta < -4).sum()),
                           "ratio_histogram_overflow": int((delta > 4).sum()),
                           "ess": float(ratio.sum().square() / ratio.square().sum())})
        dp_padding = [bool(row.metadata.get("dp_padding", False)) for row in experience.trajectories]
        payload = {"sequences": experience.sequences.detach().cpu(), "action_mask": mask,
                   "actor_logprobs": actor_raw, "sampler_logprobs": sampler_raw,
                   "actor_version": version, "sampler_version": rollout.worker_policy_version,
                   "dp_padding": dp_padding,
                   "trajectory_ids": [row.trajectory_id for row in experience.trajectories],
                   "prompt_ids": [row.prompt_id for row in experience.trajectories],
                   "group_ids": [row.group_id for row in experience.trajectories]}
        if trainer.parallel_dims.tp_rank == 0:
            if os.environ.get("A3_SAVE_RAW", "1") == "1":
                torch.save(payload, raw / f"step{version + 1:04d}.pt")
            append_json(output / f"numerics-rank{rank}.jsonl", values)
        if strict and count and byte_mismatch != 0:
            raise RuntimeError("Full-method sampled-logprob byte acceptance failed")
        # The official diagnostics perform DP-global count/max reduction.
        if strict and rank == 0:
            valid = metrics.get("training/log_probs_valid_tokens", 0)
            if (valid <= 0 or metrics.get("training/rollout_probs_diff_valid") != 1
                    or metrics.get("training/rollout_log_probs_diff_max") != 0):
                raise RuntimeError("Full-method same-version probability acceptance failed")
        timings["experiment_observer"] = time.perf_counter() - started
        return experience, metrics

    def prepare(rollout, collect_diagnostics, timings):
        from hyper_rl.trainer.distributed import run_synchronized
        experience, metrics = original(rollout, collect_diagnostics, timings)
        return run_synchronized("experiment pre-update evidence",
                                lambda: observe(experience, metrics, rollout, timings))

    trainer.targets.prepare = prepare
