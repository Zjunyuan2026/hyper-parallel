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
"""Register vLLM source hooks in memory without building/installing distributions."""
from functools import wraps
from importlib import metadata


def install_source_plugins() -> None:
    """Expose source hooks at the normal plugin lifecycle boundary in each process."""
    original = metadata.entry_points
    if getattr(original, "_a3_source_plugins", False):
        return
    group = "vllm.general_plugins"
    sources = [metadata.EntryPoint(name="hyper_rl", value="hyper_rl.rollout.vllm_plugin:install_runtime_hooks",
                                   group=group),
               metadata.EntryPoint(name="a3_experiments", value="a3_experiments.hooks:install_worker_hooks",
                                   group=group)]

    @wraps(original)
    def entry_points(**parameters):
        # Ignore installed copies of these two hooks so the source runtime owns
        # one registration each; preserve every unrelated platform/plugin entry.
        existing = original()
        if isinstance(existing, dict):
            existing = [entry for entries in existing.values() for entry in entries]
        entries = [entry for entry in existing
                   if not (entry.group == group and entry.name in {"hyper_rl", "a3_experiments"})]
        return metadata.EntryPoints([*entries, *sources]).select(**parameters)

    entry_points._a3_source_plugins = True
    metadata.entry_points = entry_points
