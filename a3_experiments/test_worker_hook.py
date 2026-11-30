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
"""Check the installed vLLM-Ascend worker lifecycle without loading a model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class WorkerHookTests(unittest.TestCase):
    def test_native_policy_runs_before_the_real_load_boundary(self):
        from vllm_ascend.worker.worker import NPUWorker
        from a3_experiments.hooks import install_worker_hooks

        order = []
        def policy():
            order.append("policy")
            return {"level": 3}
        def load(worker, *args, **kwargs):
            del worker, args, kwargs
            order.append("load")
            return "loaded"
        with TemporaryDirectory() as directory, patch.dict("os.environ", {
                "A3_EXPERIMENT_ID": "dense_batch", "A3_NATIVE_BATCH": "1",
                "A3_EXPERIMENT_OUTPUT": directory}), patch.object(NPUWorker, "load_model", load), patch(
                "a3_experiments.hooks.initialize_policy", side_effect=policy):
            install_worker_hooks()
            self.assertEqual(NPUWorker.load_model(object()), "loaded")
            self.assertEqual(order, ["policy", "load"])
            evidence, = Path(directory).glob("native-policy-worker-*.json")
            self.assertEqual(json.loads(evidence.read_text())["policy"]["level"], 3)


if __name__ == "__main__":
    unittest.main()
