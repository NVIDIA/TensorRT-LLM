# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from operator import add

import torch
from torch.fx import GraphModule

from .utils import (ADD_NORM_WRITEBACK, add_norm_aliases, get_arg,
                    is_call_function)


def recover_pass(gm: GraphModule) -> GraphModule:
    """Split fused add and RMSNorm calls that can safely forward both writes."""
    graph = gm.graph
    fused = torch.ops.trtllm.flashinfer_fused_add_rmsnorm
    writes = {
        node: (get_arg(node, 0, 'input'), get_arg(node, 1, 'residual'))
        for node in graph.nodes
        if is_call_function(node, [fused, fused.default])
    }
    aliases = add_norm_aliases(graph, writes)
    candidates = []
    kept_inputs = set()
    for node, operands in writes.items():
        if any(aliases[node]) or get_arg(node, 2, 'weight') in operands:
            # Preserve the full sequence of mutations to a graph input.
            kept_inputs.update(arg for arg in operands
                               if arg.op == "placeholder")
        else:
            candidates.append(node)

    writebacks = {}
    for node in candidates:
        if any(arg in kept_inputs for arg in writes[node]):
            continue
        # Earlier splits redirect the operands of later calls.
        hidden = get_arg(node, 0, 'input')
        residual = get_arg(node, 1, 'residual')
        weight = get_arg(node, 2, 'weight')
        eps = get_arg(node, 3, 'eps')
        with graph.inserting_before(node):
            new_add = graph.call_function(add, (hidden, residual))
            new_norm = graph.call_function(
                torch.ops.trtllm.flashinfer_rmsnorm.default,
                (new_add, weight, eps))
        hidden.replace_all_uses_with(new_norm, lambda user: user > node)
        residual.replace_all_uses_with(new_add, lambda user: user > node)
        for operand, result in zip(writes[node], (new_norm, new_add)):
            if operand.op == "placeholder":
                writebacks[operand] = result
        graph.erase_node(node)

    # Dynamo can omit a mutated input from the outputs. An allreduce fusion
    # returns fresh storage, so preserve the final write to that input.
    if writebacks:
        output = next(iter(reversed(graph.nodes)))
        with graph.inserting_before(output):
            for operand, result in writebacks.items():
                if output not in result.users:
                    writeback = graph.call_function(
                        torch.ops.aten.copy_.default, (operand, result))
                    # AOT preserves custom metadata when it functionalizes copy_.
                    writeback.meta["custom"] = {ADD_NORM_WRITEBACK: True}

    gm.recompile()
    return gm
