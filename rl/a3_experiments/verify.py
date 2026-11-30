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
"""Device-free source/wheel identity and nine-experiment matrix verification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def verify_sources(root: Path) -> dict:
    """Reject any byte change to vendored upstream or preserved A3 wheels/scripts."""
    vendor = root / "vendor/hyper-rl"
    lock = json.loads((vendor / "UPSTREAM_LOCK.json").read_text())
    for name, expected in lock["files"].items():
        source = vendor / name
        if name.startswith("hyper_rl/"):
            source = root / "rl" / name
        elif name.endswith(".whl"):
            source = root / "wheels" / Path(name).name
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Upstream file modified: {name}")
    for line in (root / "wheels/SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"A3 wheel identity changed: {name}")
    for name, expected in json.loads((root / "a3_support/LEGACY_SHA256.json").read_text()).items():
        if hashlib.sha256((root / "a3_support/legacy_gsm8k" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Preserved A3 support file changed: {name}")
    return lock


def main() -> None:
    """Print one immutable plan or validate the complete active catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment")
    args = parser.parse_args()
    lock = verify_sources(args.root)
    examples = args.root / "rl/examples/gsm8k"
    matrix = json.loads((examples / "matrix.json").read_text())
    if len(matrix) != 9 or len({row["id"] for row in matrix}) != 9:
        raise ValueError("The active catalog must contain exactly nine experiments")
    if {path.name for path in (examples / "configs").glob("*.yaml")} != {
            Path(row["config"]).name for row in matrix}:
        raise ValueError("Configuration files differ from the nine-experiment catalog")
    rows = matrix if args.experiment is None else [row for row in matrix if row["id"] == args.experiment]
    if not rows:
        raise ValueError(f"Unknown experiment: {args.experiment}")
    print(json.dumps({"upstream_commit": lock["commit"], "source_identity_verified": True,
                      "experiments": rows, "a3_acceptance": "not_run"}, indent=2))


if __name__ == "__main__":
    main()
