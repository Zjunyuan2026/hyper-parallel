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
"""Meaningful CPU checks for independent scores, rank-zero gating and masking."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from a3_experiments.aggregate import aggregate_result
from a3_experiments.recording import attach_recording


def trainer_and_rollout(difference=0., metrics=None, tp_rank=0):
    """Build independent sampled and Actor tensors with one excluded token."""
    experience = SimpleNamespace(old_log_probs=torch.tensor([[-1. + difference, -2.]]),
        rollout_log_probs=torch.tensor([[-1., -2.]]), loss_action_mask=torch.tensor([[True, False]]),
        sequences=torch.tensor([[1, 2, 3]]),
        trajectories=(SimpleNamespace(metadata={}, trajectory_id="t0", prompt_id="p0", group_id="g0"),))
    if metrics is None:
        metrics = {"training/log_probs_valid_tokens": 1, "training/rollout_probs_diff_valid": 1,
                   "training/rollout_log_probs_diff_max": abs(difference)}
    trainer = SimpleNamespace(_tracker=Mock(), state=SimpleNamespace(global_step=0),
        parallel_dims=SimpleNamespace(tp_rank=tp_rank),
        resolved_config={"rollout": {"vllm": {"data_parallel_size": 8, "tensor_parallel_size": 2}}},
        targets=SimpleNamespace(old_log_prob_source="actor", prepare=lambda *_: (experience, metrics)))
    return trainer, SimpleNamespace(worker_policy_version=0), experience


class RecordingTests(unittest.TestCase):
    def test_raw_scores_remain_independent_and_masked(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"RANK": "0",
                "A3_EXPERIMENT_ID": "dense_grpo", "A3_NATIVE_BATCH": "0"}), patch(
                "hyper_rl.trainer.distributed.run_synchronized", side_effect=lambda _, callback: callback()):
            trainer, rollout, original = trainer_and_rollout(.1)
            attach_recording(trainer, Path(directory), strict=False)
            trainer.targets.prepare(rollout, True, {})
            aggregate_result(Path(directory))
            raw = torch.load(Path(directory) / "raw/rank0/step0001.pt", weights_only=True)
            self.assertTrue(torch.equal(raw["sampler_logprobs"], original.rollout_log_probs))
            self.assertFalse(torch.equal(raw["sampler_logprobs"], raw["actor_logprobs"]))
            summary = json.loads((Path(directory) / "numerics-global.jsonl").read_text())
            self.assertEqual(summary["valid_tokens"], 1)
            self.assertGreater(summary["k3_impl"], 0)

    def test_nonzero_difference_fails_full_gate(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"RANK": "0",
                "A3_EXPERIMENT_ID": "dense_full_g4", "A3_NATIVE_BATCH": "0"}), patch(
                "hyper_rl.trainer.distributed.run_synchronized", side_effect=lambda _, callback: callback()):
            trainer, rollout, _ = trainer_and_rollout(.1)
            attach_recording(trainer, Path(directory), strict=True)
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                trainer.targets.prepare(rollout, True, {})

    def test_nonzero_rank_does_not_require_rank_zero_metrics(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"RANK": "1",
                "A3_EXPERIMENT_ID": "dense_full_g4", "A3_NATIVE_BATCH": "0"}), patch(
                "hyper_rl.trainer.distributed.run_synchronized", side_effect=lambda _, callback: callback()):
            trainer, rollout, _ = trainer_and_rollout(metrics={}, tp_rank=1)
            attach_recording(trainer, Path(directory), strict=True)
            trainer.targets.prepare(rollout, True, {})
            self.assertFalse(list((Path(directory) / "raw/rank1").glob("*.pt")))

    def test_wrong_policy_version_rejected(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"RANK": "0",
                "A3_EXPERIMENT_ID": "dense_grpo", "A3_NATIVE_BATCH": "0"}), patch(
                "hyper_rl.trainer.distributed.run_synchronized", side_effect=lambda _, callback: callback()):
            trainer, rollout, _ = trainer_and_rollout()
            rollout.worker_policy_version = 1
            attach_recording(trainer, Path(directory), strict=False)
            with self.assertRaisesRegex(RuntimeError, "Policy versions differ"):
                trainer.targets.prepare(rollout, True, {})


if __name__ == "__main__":
    unittest.main()
