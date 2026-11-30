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
"""Preserve global training mask metadata across native HP SP boundaries.

HF otherwise builds a query mask from the SP-local embedding length while HP
GQA gathers the full query sequence. The original NPU Attention kernel remains
unchanged; this adapter supplies the original global validity mask to that kernel.
"""
from __future__ import annotations

from functools import partial
import inspect


def _prepare(module, args, kwargs, *, signature):
    del module
    arguments = signature.bind_partial(*args, **kwargs).arguments
    if arguments.get("past_key_values") is not None or arguments.get("use_cache"):
        raise ValueError("Native training SP adapter does not support a KV cache")
    inputs = arguments.get("input_ids")
    if inputs is None:
        inputs = arguments["inputs_embeds"]
    extra = arguments.pop("kwargs", {})
    valid = arguments.get("attention_mask")
    import torch
    if valid is None:
        valid = torch.ones(inputs.shape[:2], dtype=torch.bool, device=inputs.device)
    if valid.ndim != 2 or tuple(valid.shape) != tuple(inputs.shape[:2]):
        raise ValueError("Native SP requires the original global two-dimensional validity mask")
    if arguments.get("position_ids") is None:
        raise ValueError("Native SP requires explicit global positions")
    extra["a3_native_valid_mask"] = valid.bool()
    width = valid.shape[-1]
    causal = torch.ones((width, width), device=valid.device, dtype=torch.bool).tril()
    # Both HF Dense and MoE accept an explicit 4-D mask. MoE does not accept
    # Dense's {"full_attention": ...} dictionary convention.
    allowed = valid.bool()[:, None, None, :] & causal[None, None, :, :]
    arguments.update(extra, attention_mask=allowed, use_cache=False)
    return (), arguments


def _attention(module, query, key, value, attention_mask, *, original, **kwargs):
    del attention_mask
    valid = kwargs.pop("a3_native_valid_mask", None)
    if valid is None or valid.shape[-1] != key.shape[2] or query.shape[2] != key.shape[2]:
        raise ValueError("Native SP lost the full logical Attention mask")
    return original(module, query, key, value, valid, **kwargs)


def bind_native_sp(model, tp: int) -> None:
    """Keep ordinary reductions and Attention kernels; repair only SP metadata."""
    from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import GroupedQueryAttentionModule

    decoder = model.model
    layers = [module for module in decoder.modules() if isinstance(module, GroupedQueryAttentionModule)]
    if not layers:
        raise ValueError("Native SP requires the HP GQA replacements declared in the recipe")
    for module in layers:
        if module.attention_interface is None:
            raise ValueError("Native SP cannot infer an unbound Attention implementation")
        module.attention_interface = partial(_attention, original=module.attention_interface)
    decoder.register_forward_pre_hook(partial(_prepare, signature=inspect.signature(decoder.forward)), with_kwargs=True)
    model.unified_sequence_multiple = tp
