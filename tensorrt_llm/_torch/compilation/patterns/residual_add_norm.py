# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from operator import getitem

import torch
from torch._higher_order_ops.auto_functionalize import auto_functionalized
from torch._inductor.pattern_matcher import (MULTIPLE, CallFunction, KeywordArg,
                                             Match, MultiOutputPattern,
                                             PatternMatcherPass)

from ..utils import ADD_NORM_WRITEBACK, add_norm_aliases, get_arg
from . import _register_pattern_replacement

aten = torch.ops.aten


def mark_add_norm_aliases(graph: torch.fx.Graph) -> None:
    """Record storage relationships before the matcher replaces operands."""
    writes = {}
    for norm in graph.find_nodes(
            op="call_function",
            target=torch.ops.trtllm.flashinfer_rmsnorm.default,
            sort=False):
        add = get_arg(norm, 0, "input")
        if (not isinstance(add, torch.fx.Node) or add.target != aten.add.Tensor
                or len(add.args) < 2):
            continue
        hidden, residual = add.args[:2]
        if isinstance(hidden, torch.fx.Node) and isinstance(
                residual, torch.fx.Node):
            writes[add] = (hidden, residual)
    for add, aliases in add_norm_aliases(graph, writes).items():
        add.meta["trtllm_add_norm_aliases"] = aliases


def _read_after(operand: torch.fx.Node, add: torch.fx.Node) -> bool:
    for user in operand.users:
        if user <= add:
            continue
        # A user copy can overwrite a live result if fusion reuses its destination.
        if (user.target in (aten.copy.default, aten.copy_.default)
                and len(user.args) >= 2 and user.args[0] is operand
                and user.args[1] is not operand
                and user.meta.get("custom", {}).get(ADD_NORM_WRITEBACK)):
            continue
        return True
    return False


def _can_fuse_add(match: Match, pattern: CallFunction, *,
                  quantized: bool) -> bool:
    add = match.ctx.pattern_to_node[pattern]
    if not isinstance(add, torch.fx.Node) or len(add.args) < 2:
        return False
    # The replacement runs at the add. Its weight and scale must already exist.
    if any(
            isinstance(arg, torch.fx.Node) and arg > add
            for arg in match.kwargs.values()):
        return False
    hidden, residual = add.args[:2]
    if not isinstance(hidden, torch.fx.Node) or not isinstance(
            residual, torch.fx.Node):
        return False
    # The quantized kernel writes its own output and only overwrites the residual.
    hidden_alias, residual_alias = add.meta.get("trtllm_add_norm_aliases",
                                                (True, True))
    if hidden is residual or residual_alias or _read_after(residual, add):
        return False
    return quantized or (not hidden_alias and not _read_after(hidden, add))


def register_add_norm(custom_pass: PatternMatcherPass):
    residual = KeywordArg("residual")
    add_Tensor = CallFunction(aten.add.Tensor,
                              KeywordArg("input"),
                              residual,
                              _users=MULTIPLE)
    flashinfer_norm_default = CallFunction(
        torch.ops.trtllm.flashinfer_rmsnorm.default,
        add_Tensor,
        KeywordArg("norm_weight"),
        KeywordArg("eps"),
        _users=MULTIPLE)
    add_norm_pattern = MultiOutputPattern([flashinfer_norm_default, add_Tensor])

    def target_pattern(
        input: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.nn.Parameter,
        eps: float,
    ):
        at = auto_functionalized(
            torch.ops.trtllm.flashinfer_fused_add_rmsnorm.default,
            input=input,
            residual=residual,
            weight=norm_weight,
            eps=eps)
        return at[1], at[2]

    def extra_check(match: Match) -> bool:
        return _can_fuse_add(match, add_Tensor, quantized=False)

    _register_pattern_replacement(add_norm_pattern,
                                  target_pattern,
                                  custom_pass,
                                  extra_check=extra_check)


def register_add_norm_quant(custom_pass: PatternMatcherPass):
    residual_out = CallFunction(aten.add.Tensor,
                                KeywordArg("input"),
                                KeywordArg("residual"),
                                _users=MULTIPLE)

    flashinfer_norm_default = CallFunction(
        torch.ops.trtllm.flashinfer_rmsnorm.default,
        residual_out,
        KeywordArg("norm_weight"),
        KeywordArg("eps"),
        _users=1)

    static_quantize = CallFunction(
        torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor.default,
        flashinfer_norm_default,
        KeywordArg("scale"),
        _users=1)

    quant_out = CallFunction(getitem, static_quantize, 0, _users=1)
    add_norm_quant_pattern = MultiOutputPattern([quant_out, residual_out])

    def target_pattern(
        input: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.nn.Parameter,
        scale: torch.Tensor,
        eps: float,
    ):
        out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
        at = auto_functionalized(
            torch.ops.trtllm.flashinfer_fused_add_rmsnorm_quant.default,
            out=out,
            input=input,
            residual=residual,
            weight=norm_weight,
            scale=scale,
            eps=eps,
        )
        # at[1]=out (fp8 quant), at[2]=residual (updated)
        return at[1], at[2]

    def extra_check(match: Match) -> bool:
        return _can_fuse_add(match, residual_out, quantized=True)

    _register_pattern_replacement(add_norm_quant_pattern,
                                  target_pattern,
                                  custom_pass,
                                  extra_check=extra_check)
