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
"""Check vLLM platform, worker imports and CLI before loading weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    """Fail with a separate readable log before launching sixteen training ranks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "vllm-preflight.log"
    check = (
        "import acl; "
        "from acl.rt import memcpy; "
        "from vllm.platforms import current_platform; "
        "from vllm.config import DeviceConfig; "
        "from vllm.plugins import load_plugins_by_group, load_general_plugins; "
        "assert current_platform.device_type == 'npu', repr(current_platform); "
        "assert DeviceConfig().device_type == 'npu'; "
        "p = load_plugins_by_group('vllm.general_plugins'); "
        "assert {'hyper_rl', 'a3_experiments'}.issubset(p); "
        "from vllm_ascend.worker.worker import NPUWorker; "
        "load_general_plugins(); "
        "load_general_plugins(); "
        "from matplotlib.backends.backend_agg import FigureCanvasAgg; "
        "from matplotlib.figure import Figure; "
        "FigureCanvasAgg(Figure()).draw(); "
        "print('CANN_ACL_PATH', acl.__file__, flush=True); "
        "print('VLLM_ASCEND_SOURCE_PREFLIGHT_OK', flush=True)"
    )
    commands = [[sys.executable, "-c", check],
                [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "--help"]]
    with log.open("w", encoding="utf-8") as stream:
        for command in commands:
            try:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                stream.flush()
                print(log.read_text(), file=sys.stderr)
                raise RuntimeError(f"vLLM platform/worker/CLI preflight failed; see {log}") from error
    (args.output / "vllm-preflight.json").write_text(json.dumps({
        "platform": "npu", "worker_import": "passed", "acl_import": "passed",
        "general_plugin_activation": "passed", "plot_backend": "passed",
        "cli_serve_parser": "passed", "model_execution": "not_tested"}, indent=2))
    print("vLLM Ascend platform, worker imports and serve CLI preflight passed", flush=True)


if __name__ == "__main__":
    main()
