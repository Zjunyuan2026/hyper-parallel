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
"""Render recorded reward/accuracy/numerical/cost curves without synthetic data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(results: list[Path], output: Path) -> None:
    """Overlay actual per-step series; leave unmeasured panels explicitly empty."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(15, 8), constrained_layout=True)
    axes = figure.subplots(2, 3).flatten()
    fields = [("reward/mean", "Reward"), ("validation/accuracy", "GSM8K accuracy"),
              ("k3_impl", "Same-version implementation K3"),
              ("training/rollout_log_probs_diff_max", "Maximum absolute log-probability difference"),
              ("timing_s/step", "Instrumented seconds per step"),
              ("rollout/tokens_per_second", "Rollout output tokens/s")]
    drawn = [False] * len(fields)
    for directory in results:
        merged = {}
        for filename in ["metrics.jsonl", "numerics-global.jsonl"]:
            file = directory / filename
            if not file.exists():
                continue
            for line in file.read_text().splitlines():
                row = json.loads(line)
                merged.setdefault(row["step"], {}).update(row)
        config_file = directory / "resolved_config.json"
        label = json.loads(config_file.read_text())["logging"]["experiment_name"] if config_file.exists() else directory.name
        for index, (key, title) in enumerate(fields):
            points = [(step, row[key]) for step, row in sorted(merged.items()) if key in row]
            if points:
                axes[index].plot([item[0] for item in points], [item[1] for item in points], label=label)
                drawn[index] = True
    for index, (_, title) in enumerate(fields):
        axes[index].set_title(title)
        axes[index].set_xlabel("Step")
        axes[index].grid(alpha=.2)
        if drawn[index]:
            axes[index].legend(fontsize=8)
        else:
            axes[index].text(.5, .5, "Not measured", ha="center", transform=axes[index].transAxes)
    output.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure).print_png(str(output))


def main() -> None:
    """Render one run or compare multiple completed runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.results, args.output)


if __name__ == "__main__":
    main()
