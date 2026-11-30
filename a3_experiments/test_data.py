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
"""Check ordered sampling against the unchanged upstream preparation script."""
from pathlib import Path
import os
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from a3_experiments.prepare_data import prepare


class DataTests(unittest.TestCase):
    """Preserve source row order, split independence and existing artifacts."""

    def test_upstream_parquet_identity_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "full"
            source.mkdir()
            for split, count in [("train", 7473), ("test", 1319)]:
                pd.DataFrame({"prompt": [f"{split} question {i}" for i in range(count)],
                              "extra_info": [f"#### {i}" for i in range(count)]}).to_parquet(
                                  source / f"{split}.parquet", index=False)
            destination = root / "sampled"
            manifest = prepare(destination, source)
            repository = Path(os.environ.get("A3_SOURCE_ROOT", Path(__file__).resolve().parents[1]))
            upstream = repository / "vendor/hyper-rl/examples/gsm8k/scripts/prepare_50step_data.py"
            self.assertTrue(upstream.exists(), "Provide A3_SOURCE_ROOT when testing an isolated installation")
            reference = root / "reference"
            subprocess.run([sys.executable, str(upstream), str(source), str(reference)], check=True)
            for split, full, count in [("train", 7473, 6400), ("test", 1319, 500)]:
                self.assertEqual(manifest["source_indices"][split], random.Random(42).sample(range(full), count))
                self.assertEqual((destination / f"{split}.parquet").read_bytes(),
                                 (reference / f"{split}.parquet").read_bytes())
            with self.assertRaises(ValueError):
                prepare(destination, source)


if __name__ == "__main__":
    unittest.main()
