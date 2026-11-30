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
"""Business-neutral Agentic RL contracts and runtime orchestration."""

# Public names are resolved lazily by __getattr__, not bound at import time.
__all__ = list((
    "Action",
    "AgentAction",
    "AgentProgram",
    "AgentRunner",
    "AgentSession",
    "ENVIRONMENTS",
    "Environment",
    "EpisodeContext",
    "EpisodeResult",
    "INTERACTION_PROTOCOLS",
    "InteractionMode",
    "InteractionProtocol",
    "JsonFunctionCallProtocol",
    "Observation",
    "OpenAIToolCallProtocol",
    "ParsedAction",
    "ProgramAgentRunner",
    "ResponseParser",
    "RewardFunction",
    "RewardResult",
    "TerminationReason",
    "Tool",
    "ToolCall",
    "ToolEnvironment",
    "ToolExecutor",
    "ToolExecutorProtocol",
    "ToolHandler",
    "ToolRegistry",
    "ToolResult",
    "Transition",
    "TurnContext",
    "TurnResult",
    "compute_rule_reward",
    "extract_answer",
    "load_agentic_module",
))

from importlib import import_module
from typing import Any


_EXPORTS = {
    "Action": ("hyper_rl.agentic.core.types", "Action"),
    "AgentAction": ("hyper_rl.agentic.core.types", "AgentAction"),
    "AgentProgram": ("hyper_rl.agentic.core.program_runner", "AgentProgram"),
    "AgentRunner": ("hyper_rl.agentic.core.trajectory_runner", "AgentRunner"),
    "AgentSession": ("hyper_rl.agentic.core.session", "AgentSession"),
    "ENVIRONMENTS": ("hyper_rl.agentic.envs.environment", "ENVIRONMENTS"),
    "Environment": ("hyper_rl.agentic.envs.environment", "Environment"),
    "EpisodeContext": ("hyper_rl.agentic.core.types", "EpisodeContext"),
    "EpisodeResult": ("hyper_rl.agentic.core.types", "EpisodeResult"),
    "INTERACTION_PROTOCOLS": ("hyper_rl.agentic.tools", "INTERACTION_PROTOCOLS"),
    "InteractionMode": ("hyper_rl.agentic.core.types", "InteractionMode"),
    "InteractionProtocol": ("hyper_rl.agentic.tools", "InteractionProtocol"),
    "JsonFunctionCallProtocol": ("hyper_rl.agentic.tools", "JsonFunctionCallProtocol"),
    "Observation": ("hyper_rl.agentic.core.types", "Observation"),
    "OpenAIToolCallProtocol": ("hyper_rl.agentic.tools", "OpenAIToolCallProtocol"),
    "ParsedAction": ("hyper_rl.agentic.tools", "ParsedAction"),
    "ProgramAgentRunner": ("hyper_rl.agentic.core.program_runner", "ProgramAgentRunner"),
    "ResponseParser": ("hyper_rl.agentic.tools", "ResponseParser"),
    "RewardFunction": ("hyper_rl.agentic.envs.environment", "RewardFunction"),
    "RewardResult": ("hyper_rl.agentic.core.types", "RewardResult"),
    "TerminationReason": ("hyper_rl.agentic.core.types", "TerminationReason"),
    "Tool": ("hyper_rl.agentic.tools", "Tool"),
    "ToolCall": ("hyper_rl.agentic.core.types", "ToolCall"),
    "ToolEnvironment": ("hyper_rl.agentic.envs.environment", "ToolEnvironment"),
    "ToolExecutor": ("hyper_rl.agentic.tools", "ToolExecutor"),
    "ToolExecutorProtocol": ("hyper_rl.agentic.tools", "ToolExecutorProtocol"),
    "ToolHandler": ("hyper_rl.agentic.tools", "ToolHandler"),
    "ToolRegistry": ("hyper_rl.agentic.tools", "ToolRegistry"),
    "ToolResult": ("hyper_rl.agentic.core.types", "ToolResult"),
    "Transition": ("hyper_rl.agentic.core.types", "Transition"),
    "TurnContext": ("hyper_rl.agentic.core.types", "TurnContext"),
    "TurnResult": ("hyper_rl.agentic.core.types", "TurnResult"),
    "compute_rule_reward": ("hyper_rl.algorithm.reward", "compute_rule_reward"),
    "extract_answer": ("hyper_rl.algorithm.reward", "extract_answer"),
    "load_agentic_module": ("hyper_rl.agentic.envs.environment", "load_agentic_module"),
}


# PEP 562 requires these exact names to keep optional harness imports lazy.
def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Load public agentic symbols only when a caller requests them."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:  # pylint: disable=invalid-name
    """Expose lazy public symbols to interactive callers."""
    return sorted((*globals(), *_EXPORTS))
