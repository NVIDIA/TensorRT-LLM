# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
from collections import defaultdict
from typing import Callable, List, Optional, Union

import torch
from torch.fx import Graph, Node
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._pytree import tree_leaves

from ..cuda_tile_utils import IS_CUDA_TILE_AVAILABLE

ADD_NORM_WRITEBACK = "trtllm_add_norm_writeback"


def get_symint_val(i: Union[torch.SymInt | int]):
    if isinstance(i, int):
        return i
    elif isinstance(i, torch.SymInt):
        node = i.node
        expr = node.expr
        shape_env: ShapeEnv = node.shape_env
        var_val = shape_env.var_to_val.get(expr, None) or expr.xreplace(
            shape_env.var_to_val)
        return var_val
    else:
        raise Exception("Only support int or torch.SymInt")


def get_arg(node, idx, arg_name):
    return node.args[idx] if len(node.args) > idx else node.kwargs[arg_name]


def _example_value(node: Node):
    # AOT uses val. Dynamo uses example_value.
    return node.meta.get("val", node.meta.get("example_value"))


def _storages(node: Node) -> set[torch.UntypedStorage | None]:
    value = _example_value(node)
    # A missing result can hide a view. Ignore control nodes without tensor inputs.
    if value is None and any(
            isinstance(_example_value(arg), torch.Tensor)
            for arg in node.all_input_nodes):
        return {None}
    return {
        t.untyped_storage() if t.layout == torch.strided else None
        for t in tree_leaves(value) if isinstance(t, torch.Tensor)
    }


def add_norm_aliases(
        graph: Graph,
        writes: dict[Node, tuple[Node, Node]]) -> dict[Node, tuple[bool, bool]]:
    """Find live aliases of the hidden and residual operands before any rewrite."""
    if not writes:
        return {}
    live: dict[Node, set[torch.UntypedStorage | None]] = {}
    readers: dict[torch.UntypedStorage | None, set[Node]] = defaultdict(set)
    aliases = {}

    def may_have_alias(operand: Node, write: Node) -> bool:
        if operand.op == "get_attr":
            return True
        value = _example_value(operand)
        if not isinstance(value, torch.Tensor):
            return operand.op != "placeholder" or any(user < write
                                                      for user in operand.users)
        if value.layout != torch.strided or readers[None]:
            return True
        return any(other is not operand
                   for other in readers[value.untyped_storage()])

    def mark_live(node: Node) -> None:
        if node not in live:
            live[node] = _storages(node)
            for storage in live[node]:
                readers[storage].add(node)

    # Callers can observe writes through views of inputs and module state
    # even after the last FX use of the base tensor.
    for node in graph.nodes:
        if node.op in ("placeholder", "get_attr"):
            mark_live(node)

    # Walk backward from the last use of each value to its definition.
    for node in reversed(graph.nodes):
        for storage in live.pop(node, ()):
            readers[storage].remove(node)
        if node in writes:
            hidden, residual = writes[node]
            if hidden is residual or _storages(hidden) & _storages(residual):
                aliases[node] = (True, True)
            else:
                aliases[node] = (may_have_alias(hidden, node),
                                 may_have_alias(residual, node))
        for arg in node.all_input_nodes:
            mark_live(arg)
    return aliases


def is_call_function(node: Node, target: Union[List[Callable], Callable]):
    if isinstance(target, list):
        return node.op == "call_function" and node.target in target
    else:
        return node.op == "call_function" and node.target == target


def get_optional_trtllm_op(op_name: str) -> Optional[Callable]:
    # A "<namespace>::<name>" op_name is looked up in that namespace instead of
    # torch.ops.trtllm (a modeling_v2 target registers its ops in its own).
    namespace, _, name = op_name.rpartition("::")
    try:
        return getattr(getattr(torch.ops, namespace or "trtllm"), name).default
    except AttributeError:
        return None


# The modeling_v2 MiniMax-M3.1 sm_107 targets that copy the MiniMax-M3
# attention boundary op and fused sparse QKV producer into their own op
# namespaces (``modeling_v2._native.namespace_of``).
_MINIMAX_M31_TARGET_OPS = (
    ("mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_107_tp2ctx",
     "m31_tp2ctx_sm107"),
    ("mv2_minimax_m3_minimax_m3_1_flash_nvfp4_sm_107_dep2ctx",
     "m31_dep2ctx_sm107"),
)


def minimax_m31_target_op_names(op_suffix: str) -> List[str]:
    """The qualified names of every M3.1 target's copy of ``op_suffix``."""
    return [
        f"{namespace}::{prefix}_{op_suffix}"
        for namespace, prefix in _MINIMAX_M31_TARGET_OPS
    ]


_enable_piecewise_cuda_graph_capture = False


def set_capture_piecewise_cuda_graph_flag(enable: bool):
    global _enable_piecewise_cuda_graph_capture
    _enable_piecewise_cuda_graph_capture = enable


def get_capture_piecewise_cuda_graph_flag() -> bool:
    global _enable_piecewise_cuda_graph_capture
    return _enable_piecewise_cuda_graph_capture


@contextlib.contextmanager
def capture_piecewise_cuda_graph(enable: bool):
    prev_enable = get_capture_piecewise_cuda_graph_flag()
    set_capture_piecewise_cuda_graph_flag(enable)
    try:
        yield
    finally:
        set_capture_piecewise_cuda_graph_flag(prev_enable)


def inplace_info():
    """Map functionalized mutation outputs to their original argument names."""
    inplace_map = {
        torch.ops.trtllm.flashinfer_fused_add_rmsnorm.default: {
            1: "input",
            2: "residual"
        },
        torch.ops.trtllm.flashinfer_fused_add_rmsnorm_quant.default: {
            1: "out",
            2: "residual"
        },
        torch.ops.trtllm.deepseek_v4_q_norm_fused_fp8.default: {
            1: "quant_q_out",
            2: "q_pe_out"
        },
        torch.ops.trtllm.fused_qk_norm_rope.default: {
            1: "qkv"
        },
        torch.ops.trtllm.fused_dit_qk_norm_rope.default: {
            1: "qkv"
        },
        torch.ops.trtllm.fused_dit_split_norm_rope.default: {
            1: "tensor"
        },
        torch.ops.trtllm.fused_dit_split_norm.default: {
            1: "tensor"
        },
        torch.ops.trtllm.flashinfer_apply_rope_with_cos_sin_cache_inplace.default:
        {
            1: "query",
            2: "key"
        },
        torch.ops.trtllm.logits_bitmask.default: {
            1: "logits"
        },
        torch.ops.trtllm.moe_unpermute_inplace.default: {
            1: "output"
        },
        torch.ops.trtllm.moe_output_memset_inplace.default: {
            1: "input"
        },
        torch.ops.trtllm.moe_output_memset_from_expert_counts_inplace.default: {
            1: "input"
        },
        torch.ops.trtllm.megamoe_prepare.default: {
            1: "x_out",
            2: "x_sf_out",
            3: "topk_idx_out",
            4: "topk_weights_out"
        },
        torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell.default:
        {
            1: "output"
        },
        torch.ops.trtllm.pp_recv_tensors.default: {
            1: "tensors"
        },
        torch.ops.trtllm.pp_send_tensors.default: {
            1: "tensors"
        },
        torch.ops.trtllm.cute_dsl_fp8_bmm_blackwell.default: {
            1: "output"
        },
        torch.ops.trtllm.cute_dsl_bf16_bmm_blackwell.default: {
            1: "output"
        },
        torch.ops.trtllm.cute_dsl_bf16_gemm_blackwell.default: {
            1: "output"
        },
        torch.ops.trtllm.compressor_paged_kv_compress.default: {
            1: "paged_kv",
            2: "paged_score",
            3: "output"
        },
        torch.ops.trtllm.compressor_prefill_reduction.default: {
            1: "paged_kv",
            2: "paged_score",
            3: "output"
        },
        # Must list every mutable argument of the op schema, in order:
        # remove_copy_pass rebuilds the call from these names only.
        torch.ops.trtllm.compressor_postprocess_scatter.default: {
            1: "kv_out",
            2: "kv_cache",
            3: "kv_cache_scale",
            4: "quant_output",
            5: "scale_output"
        },
        torch.ops.trtllm.mhc_big_fuse.default: {
            1: "post_mix",
            2: "comb_mix",
            3: "layer_input",
            4: "pre_mix_out"
        },
        torch.ops.trtllm.mhc_gemm_sqrsum_fma.default: {
            1: "y",
            2: "r"
        },
        torch.ops.trtllm.mhc_hc_head_apply.default: {
            1: "out"
        },
        torch.ops.trtllm.mhc_post_mapping.default: {
            1: "out"
        },
        torch.ops.trtllm.mhc_fused_hc.default: {
            1: "residual_cur",
            2: "post_mix_cur",
            3: "comb_mix_cur",
            4: "layer_input_cur",
            5: "y_acc_workspace",
            6: "r_acc_workspace",
            7: "done_counter_workspace",
            8: "pre_mix_out"
        },
        torch.ops.trtllm.inplace_slice_copy.default: {
            1: "dest"
        },
        # kda_decode mutates three conv caches, the recurrent state and its
        # output. Keys follow the ``Tensor(a!)..Tensor(e!)`` declaration order,
        # not the positional argument index.
        torch.ops.trtllm.kda_decode.default: {
            1: "conv_state_q",
            2: "conv_state_k",
            3: "conv_state_v",
            4: "state",
            5: "output"
        },
        torch.ops.trtllm.verify_dynamic_tree_rejection_out_op.default: {
            5: "acceptIndex",
            6: "acceptTokenNum",
            7: "acceptToken"
        }
    }
    optional_inplace_infos = {
        "attn_custom_op_inplace": {
            1: "output",
            2: "output_sf"
        },
        "mla_custom_op_inplace": {
            1: "output"
        },
        # These return a placeholder (index 0) when given the output buffer.
        "fp8_block_scale_moe_runner": {
            1: "output"
        },
        "mxe4m3_mxe2m1_block_scale_moe_runner": {
            1: "output"
        },
        "mla_dsa_attn_inplace": {
            1: "output"
        },
        "gdn_custom_op_inplace": {
            1: "output"
        },
        # Registered lazily: the op only exists once mamba2_mixer is imported
        # (Mamba2/NemotronH family). Void boundary op mutating ssm_out:
        # auto_functionalized returns (None, ssm_out), hence index 1.
        "mamba2_custom_op_inplace": {
            1: "ssm_out"
        },
        # Registered lazily: the op only exists once mamba2_mixer is
        # imported (Mamba2/NemotronH family). Void op mutating (state, out):
        # auto_functionalized returns (None, state, out), hence indices 1/2.
        # Without this entry the pass leaves the functionalization clone of
        # the full per-layer SSM state cache in every decode graph.
        "flashinfer_selective_state_update": {
            1: "state",
            2: "out"
        },
        "minimax_m3_attn_custom_op_inplace": {
            1: "output"
        },
        "modeling_v2_m3_prefill_attention": {
            1: "output"
        },
        # The ordinary outputs are compact Q/index-Q; the next
        # three outputs of auto_functionalized are the mutated paged caches.
        "minimax_m3_fused_sparse_qkv_producer": {
            2: "kv_cache",
            3: "index_k_cache",
            4: "kv_scale_cache"
        },
        # The MiniMax-M3.1 targets' own copies of the two ops above (each
        # registered only when its target is imported); without these entries
        # the functionalization clones the whole paged caches.
        **{
            name: {
                1: "output"
            }
            for name in minimax_m31_target_op_names("attn_custom_op_inplace")
        },
        **{
            name: {
                2: "kv_cache",
                3: "index_k_cache",
                4: "kv_scale_cache"
            }
            for name in minimax_m31_target_op_names("fused_sparse_qkv_producer")
        },
        "fused_sigmoid_mul_inplace": {
            1: "attention_output"
        },
        "flashinfer_gemma_fused_add_rmsnorm": {
            1: "input",
            2: "residual"
        },
        "bmm_out": {
            1: "out"
        },
        "fp8_block_scaling_bmm_out": {
            1: "out"
        },
        "cute_dsl_bf16_bmm_rubin": {
            1: "output"
        },
        "cute_dsl_bf16_gemm_rubin": {
            1: "output"
        },
        "cute_dsl_bf16_gemm_locality_domain_inplace_rubin": {
            1: "output"
        },
        "cute_dsl_bf16_bmm_locality_domain_inplace_rubin": {
            1: "output"
        },
        "cute_dsl_fp8_bmm_rubin": {
            1: "output"
        },
        "cute_dsl_nvfp4_gemm_inplace_rubin": {
            1: "output_tensor"
        },
        "cute_dsl_nvfp4_gemm_locality_domain_inplace_rubin": {
            1: "output_tensor"
        },
        "gate_forward": {
            1: "out_weights",
            2: "out_indices"
        },
        "group_rms_norm_base": {
            1: "outputs"
        },
        "group_rms_norm_large_batch": {
            1: "outputs"
        },
        "group_rms_norm_heuristic": {
            1: "outputs"
        },
        "mla_rope_inplace": {
            1: "data"
        },
        "mla_rope_generation": {
            1: "fused_q",
            2: "q_pe"
        },
        # Registered lazily: the op only exists once fused_shared_expert is
        # imported (Qwen3-Next family). Omitting this entry is a correctness
        # bug, not just perf: the following allreduce would consume the
        # functionalization clone instead of the allocate_output
        # symmetric-heap buffer.
        "fused_sigmoid_gate_mul_add_": {
            1: "output"
        },
    }
    for op_name, mutates_args in optional_inplace_infos.items():
        op = get_optional_trtllm_op(op_name)
        if op is not None:
            inplace_map[op] = mutates_args
    if IS_CUDA_TILE_AVAILABLE:
        # cuda.tile availability depends on GPU capability thus runtime check.
        inplace_map[
            torch.ops.trtllm.cuda_tile_rms_norm_fuse_residual_.default] = {
                1: "x",
                2: "residual"
            }
    return inplace_map
