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
"""Aggregate trusted local raw evidence across DP shards, without TP duplication."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path


def aggregate_result(result: Path) -> None:
    """Recompute global step statistics from independent sampled-token scores."""
    import torch

    steps = defaultdict(list)
    for file in sorted((result / "raw").glob("rank*/step*.pt")):
        steps[file.stem].append(file)
    if not steps:
        raise ValueError("No raw probability evidence")
    with (result / "numerics-global.jsonl").open("w", encoding="utf-8") as stream:
        for step, files in sorted(steps.items()):
            actors, samplers = [], []
            versions = set()
            byte_mismatches = 0
            byte_comparable = True
            for file in files:
                batch = torch.load(file, map_location="cpu", weights_only=True)
                if batch["actor_version"] != batch["sampler_version"]:
                    raise ValueError("Mixed weight versions in raw evidence")
                versions.add(batch["actor_version"])
                mask = batch["action_mask"].bool()
                first = batch["actor_logprobs"][mask].contiguous()
                second = batch["sampler_logprobs"][mask].contiguous()
                if first.dtype == second.dtype:
                    byte_mismatches += int((first.view(torch.uint8) != second.view(torch.uint8)).sum())
                else:
                    byte_comparable = False
                actors.append(first.double())
                samplers.append(second.double())
            if len(versions) != 1:
                raise ValueError("DP shards disagree about policy version")
            actor, sampler = torch.cat(actors), torch.cat(samplers)
            if not actor.numel():
                raise ValueError("No valid action tokens")
            delta = actor - sampler
            ratio = delta.exp()
            if not bool(actor.isfinite().all() and sampler.isfinite().all() and ratio.isfinite().all()):
                raise ValueError("Nonfinite global probability evidence")
            levels = torch.tensor([0., .01, .05, .5, .95, .99, 1.], dtype=torch.float64)
            edges = torch.linspace(-4., 4., 129, dtype=torch.float64)
            row = {"step": int(step[4:]), "valid_tokens": delta.numel(), "dp_shards": len(files),
                   "k3_impl": float((torch.expm1(delta) - delta).mean()),
                   "logprob_diff_mean": float(delta.abs().mean()), "logprob_diff_max": float(delta.abs().max()),
                   "logprob_diff_signed_mean": float(delta.mean()),
                   "logprob_diff_nonzero_fraction": float((delta != 0).double().mean()),
                   "logprob_byte_mismatches": byte_mismatches if byte_comparable else None,
                   "actor_logprob_mean": float(actor.mean()), "sampler_logprob_mean": float(sampler.mean()),
                   "ratio_quantiles": torch.quantile(ratio, levels).tolist(),
                   "ratio_quantile_levels": levels.tolist(),
                   "ratio_histogram_edges": edges.exp().tolist(),
                   "ratio_histogram_counts": torch.histogram(delta, bins=edges).hist.tolist(),
                   "ratio_histogram_underflow": int((delta < -4).sum()),
                   "ratio_histogram_overflow": int((delta > 4).sum()),
                   "ess": float(ratio.sum().square() / ratio.square().sum())}
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def main() -> None:
    """Read trusted local evidence and write token-weighted global summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    aggregate_result(args.result)


if __name__ == "__main__":
    main()
