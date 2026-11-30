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
"""Check source plugin discovery without any installed Hyper-RL distribution."""
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from a3_experiments.source_plugins import install_source_plugins


class SourcePluginTests(unittest.TestCase):
    """Preserve platform discovery while replacing old installed general hooks."""

    def test_registers_once_preserves_other_plugins_and_filters(self):
        entries = metadata.EntryPoints([
            metadata.EntryPoint(name="ascend", value="vllm_ascend:register", group="vllm.platform_plugins"),
            metadata.EntryPoint(name="hyper_rl", value="obsolete:hook", group="vllm.general_plugins"),
            metadata.EntryPoint(name="other", value="other:hook", group="vllm.general_plugins")])
        with patch.object(metadata, "entry_points", lambda **parameters: entries.select(**parameters)):
            install_source_plugins()
            registered = metadata.entry_points
            install_source_plugins()
            self.assertIs(metadata.entry_points, registered)
            selected = metadata.entry_points(group="vllm.general_plugins")
            self.assertEqual(sorted(entry.name for entry in selected), ["a3_experiments", "hyper_rl", "other"])
            platform, = metadata.entry_points(group="vllm.platform_plugins")
            self.assertEqual(platform.name, "ascend")
            hyper, = metadata.entry_points(group="vllm.general_plugins", name="hyper_rl")
            self.assertEqual(hyper.value, "hyper_rl.rollout.vllm_plugin:install_runtime_hooks")

    def test_child_process_bootstraps_from_source(self):
        source = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, A3_SOURCE_RUNTIME="1", VLLM_PLUGINS="ascend,hyper_rl,a3_experiments")
        environment["PYTHONPATH"] = str(source) + os.pathsep + environment.get("PYTHONPATH", "")
        command = (
            "from importlib import metadata; import hyper_rl; from pathlib import Path; "
            f"assert Path(hyper_rl.__file__).resolve().is_relative_to(Path({str(source)!r})); "
            "entries = metadata.entry_points(group='vllm.general_plugins'); "
            "assert sum(e.name == 'hyper_rl' for e in entries) == 1; "
            "assert sum(e.name == 'a3_experiments' for e in entries) == 1; "
            "assert metadata.entry_points(group='vllm.platform_plugins'); "
            "from vllm.platforms import current_platform; "
            "from vllm.config import DeviceConfig; "
            "assert current_platform.device_type == 'npu'; "
            "assert DeviceConfig().device_type == 'npu'"
        )
        subprocess.run([sys.executable, "-c", command], env=environment, cwd="/tmp", check=True)

    def test_vllm_loader_resolves_both_source_functions(self):
        # vLLM is an optional test dependency, supplied by the acceptance image.
        from vllm.plugins import load_plugins_by_group

        with patch.dict(os.environ, {"VLLM_PLUGINS": "ascend,hyper_rl,a3_experiments"}):
            plugins = load_plugins_by_group("vllm.general_plugins")
            self.assertEqual(set(plugins), {"hyper_rl", "a3_experiments"})
            self.assertEqual(plugins["hyper_rl"].__module__, "hyper_rl.rollout.vllm_plugin")
            self.assertEqual(plugins["a3_experiments"].__module__, "a3_experiments.hooks")
