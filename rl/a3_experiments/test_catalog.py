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
"""Device-free acceptance of the explicit scientific comparisons and source lock."""
import json
from pathlib import Path
import unittest

import yaml

from a3_experiments.verify import verify_sources

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "rl/examples/gsm8k"


class CatalogTests(unittest.TestCase):
    """Reject accidental control-variable drift before allocating hardware."""

    def test_sources_and_preserved_a3_artifacts(self):
        self.assertFalse((ROOT / "hyper_parallel").exists())
        self.assertFalse((ROOT / "setup.py").exists())
        lock = verify_sources(ROOT)
        self.assertEqual(lock["commit"], "71e2ad9cb16f680dffb9ba54a2a17ab5c003bc39")

    def test_nine_topologies_and_batch_semantics(self):
        rows = json.loads((EXAMPLES / "matrix.json").read_text())
        self.assertEqual(len(rows), 9)
        self.assertEqual(len(list((EXAMPLES / "configs").glob("*.yaml"))), 9)
        for row in rows:
            with self.subTest(experiment=row["id"]):
                config = yaml.safe_load((EXAMPLES / row["config"]).read_text())
                train = config["train"]
                accelerator = train["accelerator"]
                infer = config["rollout"]["vllm"]
                self.assertEqual(accelerator["tp"] * accelerator["dp_shard"], 16)
                self.assertEqual(infer["tensor_parallel_size"] * infer["data_parallel_size"], 16)
                self.assertEqual((accelerator["tp"], accelerator["dp_shard"], accelerator["cp"],
                                  accelerator["pp"]), (4, 4, 1, 1))
                self.assertEqual((infer["tensor_parallel_size"], infer["data_parallel_size"],
                                  infer["context_parallel_size"], infer["decode_context_parallel_size"]), (2, 8, 1, 1))
                self.assertTrue(accelerator["sequence_parallel"])
                self.assertFalse(infer["sequence_parallel"])
                self.assertEqual(train["prompt_batch_size"] * accelerator["dp_shard"], 128)
                self.assertEqual(config["rollout"]["num_return_sequences"], 8)
                self.assertEqual(train["max_steps"], 50)
                self.assertEqual(config["data"]["max_train_samples"], 6400)
                self.assertEqual(config["evaluation"]["max_samples"], 500)
                self.assertEqual(train["old_log_prob_source"], "actor")
                self.assertTrue(config["rollout"]["collect_log_probs"])
                self.assertEqual(config["logging"]["log_steps"], 1)
                self.assertTrue(config["evaluation"]["enabled"])
                self.assertEqual(train["router_replay"]["mode"], "disabled")
                if row["model"] == "Qwen3-4B":
                    self.assertEqual(accelerator["ep"], 1)
                    self.assertNotIn("enable_expert_parallel", infer)
                    self.assertNotIn("expert_parallel_size", infer)
                else:
                    self.assertEqual(accelerator["ep"], 8)
                    self.assertEqual(accelerator["edp_shard"], 2)
                    if infer["model_implementation"] == "native":
                        self.assertTrue(infer["enable_expert_parallel"])
                    else:
                        self.assertEqual(infer["expert_parallel_size"], 16)
                if row["train_g"]:
                    leaves = [entry["replace"]["implementation"]["num_leaves"]
                              for entry in train["plan_overrides"]
                              if "num_leaves" in entry.get("replace", {}).get("implementation", {})]
                    self.assertTrue(leaves)
                    self.assertEqual(set(leaves), {row["train_g"]})
                    self.assertEqual(row["train_g"] % accelerator["tp"], 0)
                    self.assertEqual(row["rollout_g"] % infer["tensor_parallel_size"], 0)
                else:
                    self.assertNotIn("consistency", config)
                    self.assertNotIn("pik", json.dumps(train["plan_overrides"]).lower())

    def test_training_controls_are_identical(self):
        rows = json.loads((EXAMPLES / "matrix.json").read_text())
        for model in ["Qwen3-4B", "Qwen3-30B-A3B"]:
            configs = [yaml.safe_load((EXAMPLES / row["config"]).read_text()) for row in rows if row["model"] == model]
            for config in configs[1:]:
                for key in ["data", "algorithm", "evaluation"]:
                    self.assertEqual(config[key], configs[0][key])
                for key in ["accelerator", "optimizer", "prompt_batch_size", "micro_batch_size",
                            "response_mini_batch_size", "policy_update_epochs", "seed", "old_log_prob_source"]:
                    self.assertEqual(config["train"][key], configs[0]["train"][key])


if __name__ == "__main__":
    unittest.main()
