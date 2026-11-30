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
"""Acquire GSM8K and reproduce upstream's ordered, seed-42 6400/500 sampling."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile

import pandas as pd


def prepare(destination: Path, source: Path | None = None, revision: str = "main") -> dict:
    """Use full RL-format inputs or fetch official raw parquets, without overwriting data."""
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Preparation requires an empty destination; existing data is never overwritten")
    if source is not None and source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    manifest = {"seed": 42, "source": str(source) if source else "openai/gsm8k:main",
                "source_revision": None, "counts": {}, "source_indices": {},
                "source_sha256": {}, "split_sha256": {}}
    if source is None:
        # Download dependencies are optional for an offline full-RL-format source.
        from huggingface_hub import HfApi, hf_hub_download

        revision = HfApi().dataset_info("openai/gsm8k", revision=revision).sha
        manifest["source_revision"] = revision
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        for split, full_count, count in [("train", 7473, 6400), ("test", 1319, 500)]:
            if source is not None:
                file = source / f"{split}.parquet"
            else:
                file = Path(hf_hub_download(repo_id="openai/gsm8k", repo_type="dataset", revision=revision,
                                           filename=f"main/{split}-00000-of-00001.parquet"))
            frame = pd.read_parquet(file)
            if len(frame) != full_count:
                raise ValueError(f"Expected {full_count} full {split} rows, found {len(frame)}")
            if source is None:
                if not {"question", "answer"}.issubset(frame.columns):
                    raise ValueError("Official GSM8K parquet lacks question/answer")
                # The unchanged upstream loader appends its configured instruction
                # and extracts the numeric target after #### from this answer.
                frame = frame.rename(columns={"question": "prompt", "answer": "extra_info"})
            if not {"prompt", "extra_info"}.issubset(frame.columns):
                raise ValueError("Full RL-format inputs require prompt/extra_info columns")
            indices = random.Random(42).sample(range(len(frame)), count)
            sampled = Path(temporary) / f"{split}.parquet"
            frame.iloc[indices].to_parquet(sampled, index=False)
            manifest["counts"][split] = count
            manifest["source_indices"][split] = indices
            manifest["source_sha256"][split] = hashlib.sha256(file.read_bytes()).hexdigest()
            manifest["split_sha256"][split] = hashlib.sha256(sampled.read_bytes()).hexdigest()
        for split in ("train", "test"):
            (Path(temporary) / f"{split}.parquet").replace(destination / f"{split}.parquet")
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    """Prepare both fixed splits once, retaining source identity and draw order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    result = prepare(args.destination, args.source, args.revision)
    print("GSM8K_DATA_READY", json.dumps({key: result[key] for key in ["source", "source_revision", "counts"]}))


if __name__ == "__main__":
    main()
