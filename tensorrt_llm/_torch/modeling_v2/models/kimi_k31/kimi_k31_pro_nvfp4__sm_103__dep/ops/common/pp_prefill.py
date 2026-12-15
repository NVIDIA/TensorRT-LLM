# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target-local PP4 prefill stage planning, boundary-spill ownership, and AttnRes-MX handoffs.

Keeps PP4-only stage policy, packet buffers, spill scheduling, and 8K context AttnRes-MX op
handoffs separate from ``modeling.py`` so PP1 decode and PP4 prefill paths stay cleanly decoupled.
"""

from __future__ import annotations

import math
import os
import sys
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional

import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from tensorrt_llm._torch import nccl_window_tensor_scope
from tensorrt_llm._torch.distributed import communicator
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm.mapping import Mapping

from ....config import FROZEN_PP4_MOE_EP_SIZES, PP4_PREFILL_EP_SIZES
from ....ops.attention.dsa_prefill_share import disagg_role
from ....ops.gemm.mxfp8_linear import MXFP8_LOWM_MAX_M, mxfp8_lowm_enabled
from ....ops.norm.rubin_attn_res_add_rmsnorm_persistent_x import (
    rubin_attn_res_add_rmsnorm_persistent_x,
)
from ....ops.ssm.kda_prefill_conv import PP_KDA_CHUNK_ROWS
from ..gemm.ctx_cublas_mxfp8 import ctx_cublas_rows

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

#: Override the row policy for fused KDA prefill gated RMSNorm -> MXFP8 o_proj.
#: Default: near-full 8K, 10K, 12K and 16K chunks on PP4 context workers; set to "1" for all rows
#: above MXFP8_LOWM_MAX_M or "0" to disable.
ENV_KDA_FUSED_GNQ = "TRTLLM_K31_KDA_FUSED_GNQ"
_ENV_KDA_FUSED_GNQ_ALIAS = "TLLM_K31_FZ1_GNQ"

#: Opt-out switch (default "1") for PP4 8K context persistent AttnRes + MXFP8 fusion into KDA.
#: Set to "0" to disable.
ENV_PP_PREFILL_MX_MIX = "TRTLLM_K31_PP_PREFILL_MX_MIX"

#: Opt-in switch (default "0") for post-attention AttnRes + MXFP8 directly into shared experts
#: on PP4 8K context steps. Set to "1" to enable.
ENV_PP_POST_ATTN_MX = "TRTLLM_K31_PP_POST_ATTN_MX"

#: Opt-out switch (default "1") for overlapping shared experts with MegaMoE on eligible PP4 8K
#: context steps (EP8 additionally requires TRTLLM_K31_PP_EP8_SHARED_OVERLAP=1).
ENV_PP_MOE_SHARED_OVERLAP = "TRTLLM_K31_PP_MOE_SHARED_OVERLAP"

#: Opt-in switch (default "0") for EP8 wide-step shared-expert overlap and compact ring workspace
#: on PP4 8K context workers. Set to "1" to enable.
ENV_PP_EP8_SHARED_OVERLAP = "TRTLLM_K31_PP_EP8_SHARED_OVERLAP"

#: Opt-in switch (default ""/"0") for spilling boundary MoE blocks onto the next PP stage on
#: disaggregated context workers. Pass "1" (legacy layer 71 when on a boundary) or comma-separated
#: boundary global layer indices (e.g. "23,47").
ENV_PP_MOE_SPILL = "TRTLLM_K31_PP_MOE_SPILL"


def resolved_moe_ep_size(mapping: Mapping | None) -> int:
    """Resolve effective MoE EP size, matching ``K31Nvfp4MoE._select_moe_tp_ep``."""
    if mapping is None:
        return 1
    if getattr(mapping, "moe_tp_ep_user_specified", False):
        return int(mapping.moe_ep_size)
    return int(mapping.tp_size)


def is_pp4_context(mapping: Mapping | None) -> bool:
    return (
        mapping is not None
        and mapping.pp_size == 4
        and mapping.enable_attention_dp
        and resolved_moe_ep_size(mapping) in PP4_PREFILL_EP_SIZES
        and disagg_role() == "context"
    )


def uses_pp4_attention(model_config: ModelConfig) -> bool:
    """Select the PP4 context query, indexer and retained KDA convolution paths."""
    mapping = model_config.mapping
    return is_pp4_context(mapping) or (
        mapping.pp_size == 4
        and (
            mapping.tp_size in (2, 4)
            or (mapping.tp_size == 5 and os.environ.get("TRTLLM_K31_PP_EP5_ATTENTION") == "1")
        )
        and mapping.cp_size == 1
        and mapping.enable_attention_dp
        and resolved_moe_ep_size(mapping) == mapping.tp_size
        and model_config.moe_load_balancer is None
        and getattr(model_config.sparse_attention_config, "indexer_k_dtype", None) == "fp8"
        and model_config.max_num_tokens == 8192
        and not model_config.use_cuda_graph
        and disagg_role() == "context"
    )


def is_moe_layer(cfg: Any, layer_idx: int) -> bool:
    return (
        cfg.num_experts is not None
        and layer_idx >= cfg.first_k_dense_replace
        and layer_idx % getattr(cfg, "moe_layer_freq", 1) == 0
    )


def kda_fused_gnq_rows(mapping: Mapping | None) -> range | frozenset[int]:
    """Row range using fused KDA prefill gated RMSNorm -> MXFP8 o_proj."""
    for name in (ENV_KDA_FUSED_GNQ, _ENV_KDA_FUSED_GNQ_ALIAS):
        val = os.environ.get(name)
        if val is not None:
            if val.strip().lower() in ("1", "true", "yes", "on"):
                return range(MXFP8_LOWM_MAX_M + 1, sys.maxsize)
            return range(0)
    if is_pp4_context(mapping):
        return PP_KDA_CHUNK_ROWS
    return range(0)


def pp_prefill_mix_enabled(mapping: Mapping) -> bool:
    return (
        is_pp4_context(mapping)
        and os.environ.get(ENV_PP_PREFILL_MX_MIX, "1") == "1"
        and torch.cuda.is_available()
        and ctx_cublas_rows(8128)
    )


def pp_shared_mx_enabled(prefill_mix: bool) -> bool:
    return prefill_mix and mxfp8_lowm_enabled() and os.environ.get(ENV_PP_POST_ATTN_MX, "0") == "1"


def pp_moe_shared_overlap_enabled(
    model_config: Any,
    routed_mapping: Mapping,
    shared_mxfp8: bool,
    moe_shared_stream: Optional[torch.cuda.Stream],
) -> bool:
    config = model_config.moe_load_balancer
    ep = routed_mapping.moe_ep_size
    split_wide_step = (
        model_config.max_num_tokens == 10240
        and config is None
        and ep in (9, 10)
        and os.environ.get("TRTLLM_K31_PP_10K_SHARED_OVERLAP") == "1"
        and not os.environ.get("TRTLLM_K31_NV_CTX_MOE_CHUNK", "").strip()
        and not os.environ.get("TRTLLM_K31_NV_CTX_MOE_RING", "").strip()
        and os.environ.get("TRTLLM_K31_NV_CTX_MOE_TACTIC", "").strip() in ("", "1")
    )
    return (
        model_config.mapping.pp_size == 4
        and (model_config.max_num_tokens == 8192 or split_wide_step)
        and (
            (ep in FROZEN_PP4_MOE_EP_SIZES and config is None)
            or (
                config is not None
                and config.layer_updates_per_iter > 0
                and (
                    (ep == 8 and config.num_slots in (904, 912))
                    or (ep == 9 and config.num_slots in (900, 909, 918))
                )
            )
        )
        and shared_mxfp8
        and model_config.mapping.enable_attention_dp
        and not model_config.use_cuda_graph
        and moe_shared_stream is not None
        and disagg_role() == "context"
        and mxfp8_lowm_enabled()
        and ctx_cublas_rows(8192)
        and os.environ.get(ENV_PP_MOE_SHARED_OVERLAP, "1") == "1"
        and (ep != 8 or os.environ.get(ENV_PP_EP8_SHARED_OVERLAP, "0") == "1")
    )


def pp_moe_spills(
    mapping: Mapping,
    cfg: Any,
    *,
    skipped_layers: frozenset[int] = frozenset(),
) -> frozenset[int]:
    """Resolve global MoE indices spilled across PP boundaries.

    Excludes any layer in ``skipped_layers`` on both peers so a skipped boundary never sends an
    unwritten normalized-input packet row to the downstream stage.
    """
    raw = os.environ.get(ENV_PP_MOE_SPILL, "").strip()
    if raw in ("", "0") or not mapping.enable_attention_dp or disagg_role() != "context":
        return frozenset()
    try:
        layers = {71} if raw == "1" else {int(field) for field in raw.split(",")}
    except ValueError as exc:
        raise ValueError(
            f"{ENV_PP_MOE_SPILL} expects comma-separated boundary layer indices"
        ) from exc
    count = cfg.num_hidden_layers
    active: set[int] = set()
    for layer in layers:
        if (
            not 0 <= layer < count - 1
            or mapping.pp_rank_of_layer(layer, count) == mapping.pp_rank_of_layer(layer + 1, count)
            or not is_moe_layer(cfg, layer)
        ):
            if raw == "1":
                return frozenset()
            raise ValueError(
                f"Cannot spill layer {layer}: expected a routed MoE at a non-final PP boundary"
            )
        if layer not in skipped_layers:
            active.add(layer)
    return frozenset(active)


class PPStagePlan(NamedTuple):
    layer_indices: list[int]
    in_snapshots: int
    packet_rows: int
    prefill_mix: bool
    shared_mx: bool
    spill_in: bool
    spill_out: bool


def build_pp_stage_plan(
    mapping: Mapping,
    cfg: Any,
    *,
    skipped_layers: frozenset[int] = frozenset(),
) -> PPStagePlan:
    """Resolve local PP stage layer ownership, boundary spills, and packet sizing once at load."""
    prefill_mix = pp_prefill_mix_enabled(mapping)
    shared_mx = pp_shared_mx_enabled(prefill_mix)
    layer_indices = list(mapping.pp_layers(cfg.num_hidden_layers))
    spill = pp_moe_spills(mapping, cfg, skipped_layers=skipped_layers)
    first_local, last_local = layer_indices[0], layer_indices[-1]
    spill_in = (first_local - 1) in spill
    spill_out = last_local in spill

    def snapshots_before(stop: int) -> int:
        return sum(layer not in skipped_layers for layer in range(0, stop, cfg.attn_res_block_size))

    in_snapshots = snapshots_before(first_local)
    out_snapshots = snapshots_before(last_local + 1)
    packet_rows = 1 + max(in_snapshots + spill_in, out_snapshots + spill_out)
    return PPStagePlan(
        layer_indices=layer_indices,
        in_snapshots=in_snapshots,
        packet_rows=packet_rows,
        prefill_mix=prefill_mix,
        shared_mx=shared_mx,
        spill_in=spill_in,
        spill_out=spill_out,
    )


class PPBoundaryBuffer:
    """Eager BF16 packet backing. Callers may keep a returned prefix or a view of it."""

    def __init__(self, size: int, device: torch.device) -> None:
        self.data = torch.empty(size, dtype=torch.bfloat16, device=device)
        self.done = torch.cuda.Event()
        self.lease: Optional[StorageWeakRef] = None

    def acquire(self, shape: tuple[int, int, int]) -> torch.Tensor:
        self.done.wait()
        self.data.record_stream(torch.cuda.current_stream())
        # A distinct StorageImpl lets every tensor view of this packet share its lease,
        # including views made in inference_mode. Slicing untyped storage aliases its bytes.
        storage = self.data.untyped_storage()[:]
        self.lease = StorageWeakRef(storage)
        return self.data.new_empty(0).set_(storage, 0, shape)


def acquire_pp_packet(
    buffers: list[PPBoundaryBuffer],
    packet_rows: int,
    hidden_size: int,
    ref: torch.Tensor,
) -> tuple[torch.Tensor, Optional[PPBoundaryBuffer]]:
    shape = (packet_rows, ref.shape[0], hidden_size)
    if torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
        # Keep this allocation in the graph pool for its full replay lifetime.
        return torch.empty(shape, dtype=torch.bfloat16, device=ref.device), None
    size = math.prod(shape)
    fallback_index = None
    for index, buf in enumerate(buffers):
        if buf.lease is None or buf.lease.expired():
            if buf.done.query():
                if buf.data.numel() < size or buf.data.device != ref.device:
                    buf = buffers[index] = PPBoundaryBuffer(size, ref.device)
                return buf.acquire(shape), buf
            if fallback_index is None:
                fallback_index = index
    if len(buffers) < 2:
        buf = PPBoundaryBuffer(size, ref.device)
        buffers.append(buf)
        return buf.acquire(shape), buf
    if fallback_index is not None:
        buf = buffers[fallback_index]
        if buf.data.numel() < size or buf.data.device != ref.device:
            buf = buffers[fallback_index] = PPBoundaryBuffer(size, ref.device)
        return buf.acquire(shape), buf
    buf = PPBoundaryBuffer(size, ref.device)
    return buf.acquire(shape), buf


def send_pp_packet(mapping: Mapping, packet: torch.Tensor, buf: Optional[PPBoundaryBuffer]) -> None:
    comm = communicator._pp_comm
    dest = mapping.next_pp_rank()
    if isinstance(comm, communicator.PPCommNCCL):
        # Issue ncclSend on the current compute stream (the same stream as pp_recv).
        comm.nccl_comm.send(packet, dest)
        if buf is not None:
            buf.done.record()
    else:
        work = comm.pg.send([packet], comm.pg_group.index(dest), tag=0)
        work.block_current_stream()
        if buf is not None:
            buf.done.record()


def _aligned_16(*tensors: Optional[torch.Tensor]) -> bool:
    return all(
        t is None or (t.is_cuda and t.is_contiguous() and t.data_ptr() % 16 == 0) for t in tensors
    )


def try_pp_pre_attn_kda_mx(
    pending_prefix: torch.Tensor,
    pending_routed: torch.Tensor,
    pending_shared: torch.Tensor,
    valid_block_residual: torch.Tensor,
    operands: tuple,
) -> Optional[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]:
    """Fuse MoE residual add + AttnRes + RMSNorm + MXFP8 quant for 8K PP4 prefill KDA via OpWrapper."""
    rows = pending_prefix.shape[0]
    if not (8128 <= rows <= 8192):
        return None
    if not (
        pending_routed.shape == pending_prefix.shape
        and pending_shared.shape == pending_prefix.shape
        and pending_routed.dtype == pending_prefix.dtype == pending_shared.dtype == torch.bfloat16
        and _aligned_16(
            pending_prefix,
            pending_routed,
            pending_shared,
            valid_block_residual,
            *operands[:3],
        )
    ):
        return None
    mix = rubin_attn_res_add_rmsnorm_persistent_x(
        pending_prefix,
        pending_routed,
        pending_shared,
        valid_block_residual,
        *operands,
        mx=True,
    )
    return (mix.updated, mix.output), (mix.codes, mix.scales)


def try_pp_post_attn_shared_mx(
    prefix: torch.Tensor,
    addend: Optional[torch.Tensor],
    valid_block_residual: torch.Tensor,
    operands: Optional[tuple],
) -> Optional[tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]]:
    """Fuse post-attention AttnRes + RMSNorm + MXFP8 quant for 8K PP4 shared experts via OpWrapper."""
    if operands is None:
        return None
    if addend is not None and (addend.shape != prefix.shape or addend.dtype != prefix.dtype):
        return None
    if not _aligned_16(prefix, addend, valid_block_residual, *operands[:3]):
        return None
    mix = rubin_attn_res_add_rmsnorm_persistent_x(
        prefix,
        addend,
        None,
        valid_block_residual,
        *operands,
        mx=True,
    )
    return mix.updated, mix.output, (mix.codes, mix.scales)


def _only_eager_window_scope(layer: nn.Module, native_layer_forward: Optional[Callable]) -> bool:
    """Whether the engine's eager tensor lease scope is the only observer of the native forward."""
    if native_layer_forward is None:
        return False
    forward = layer.__dict__.get("forward")
    wrapped = getattr(forward, "__wrapped__", None)
    return (
        getattr(forward, "__globals__", None) is vars(nccl_window_tensor_scope)
        and getattr(wrapped, "__self__", None) is layer
        and getattr(wrapped, "__func__", None) is native_layer_forward
        and not layer._forward_pre_hooks
        and not layer._forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
        and not nn.modules.module._global_forward_hooks
    )


def run_pp_backbone(
    text_model: Any,
    attn_metadata: Any,
    *,
    input_ids: Optional[torch.IntTensor] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    spec_metadata: Any = None,
    is_skipped_layer: Callable[[nn.Module], bool],
    needs_module_call: Callable[[nn.Module], bool],
    run_layer: Callable[..., tuple[Any, int]],
    pending_moe_cls: type,
    settle_moe_parts: Callable[[Any], torch.Tensor],
    apply_attn_res: Callable[..., torch.Tensor],
    apply_attn_res_and_rmsnorm: Callable[..., torch.Tensor],
    native_layer_forward: Optional[Callable] = None,
) -> torch.Tensor:
    """Run local PP stage layers of ``text_model`` with zero-copy contiguous AttnRes packets."""
    mapping = text_model._mapping
    if mapping.is_first_pp_rank():
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        hidden_states = (
            text_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        packet, buf = text_model._pp_packet(hidden_states)
    else:
        ref = input_ids if input_ids is not None else inputs_embeds
        if ref is None:
            raise ValueError("Non-first PP stage requires input_ids or inputs_embeds for shape")
        packet, buf = text_model._pp_packet(ref)
        communicator.pp_recv(packet[: 1 + text_model._pp_in_snapshots + text_model._pp_spill_in])
        hidden_states = packet[0]

    num_snapshots = text_model._pp_in_snapshots
    block_residual = packet[1:]
    is_last = mapping.is_last_pp_rank()
    capture_set = (
        getattr(spec_metadata, "_capture_layer_set", None)
        if spec_metadata is not None and is_last
        else None
    )
    local_indices = text_model._pp_layer_indices
    if is_last and capture_set:
        first_local = local_indices[0]
        missing = sorted(lid for lid in capture_set if lid < first_local)
        if missing:
            raise ValueError(
                f"PP last stage starts at layer {first_local}, which cannot capture "
                f"speculative hidden states for earlier layer(s) {missing}; adjust "
                "pp_partition so the last PP stage covers every capture layer."
            )
    if text_model._pp_spill_in:
        moe = text_model.layers[local_indices[0] - 1].block_sparse_moe
        routed, shared = moe(
            block_residual[num_snapshots],
            getattr(attn_metadata, "all_rank_num_tokens", None),
            return_parts=True,
        )
        hidden_states = settle_moe_parts(pending_moe_cls(hidden_states, routed, shared))
    last_pos = len(local_indices) - 1
    prefill_mix = (
        getattr(text_model, "_pp_prefill_mix", False)
        and 8128 <= packet.shape[1] <= 8192
        and attn_metadata.num_ctx_tokens == attn_metadata.num_tokens == packet.shape[1]
        and not torch.compiler.is_compiling()
        and not is_in_breakable_cuda_graph()
        and not torch.cuda.is_current_stream_capturing()
    )
    prev_layer_idx: Optional[int] = None
    for pos, layer_idx in enumerate(local_indices):
        layer = text_model.layers[layer_idx]
        if is_skipped_layer(layer):
            if pos == last_pos and not is_last and text_model._pp_spill_out:
                raise RuntimeError(
                    f"Cannot skip PP spill-out boundary layer {layer_idx}: "
                    "exclude skipped layers from TRTLLM_K31_PP_MOE_SPILL on both peers."
                )
            continue
        capture = (
            (spec_metadata, prev_layer_idx)
            if (
                spec_metadata is not None
                and is_last
                and prev_layer_idx is not None
                and (capture_set is None or prev_layer_idx in capture_set)
            )
            else None
        )
        layer_out = packet[0] if pos == last_pos and not is_last else None
        defer_moe = (
            prefill_mix and pos < last_pos and text_model.layers[local_indices[pos + 1]].is_kda
        )
        if needs_module_call(layer):
            options = {}
            if prefill_mix and _only_eager_window_scope(layer, native_layer_forward):
                options = {"defer_prefill_moe": defer_moe}
            elif prefill_mix and isinstance(hidden_states, pending_moe_cls):
                hidden_states = settle_moe_parts(hidden_states)
            hidden_states, num_snapshots = layer(
                hidden_states,
                block_residual,
                num_snapshots,
                attn_metadata,
                capture=capture,
                output=layer_out,
                **options,
            )
        else:
            hidden_states, num_snapshots = run_layer(
                layer,
                hidden_states,
                block_residual,
                num_snapshots,
                attn_metadata,
                capture,
                output=layer_out,
                defer_prefill_moe=defer_moe,
                fuse_shared_mx=prefill_mix and text_model._pp_shared_mx,
            )
        prev_layer_idx = layer.layer_idx

    if isinstance(hidden_states, pending_moe_cls):
        hidden_states = settle_moe_parts(hidden_states)

    if not is_last:
        if hidden_states.data_ptr() != packet[0].data_ptr():
            packet[0].copy_(hidden_states)
            hidden_states = packet[0]
        text_model._pp_send(packet[: 1 + num_snapshots + text_model._pp_spill_out], buf)
        return hidden_states

    if spec_metadata is not None and prev_layer_idx is not None:
        if capture_set is None or prev_layer_idx in capture_set:
            tail = (
                apply_attn_res(
                    hidden_states,
                    block_residual[:num_snapshots],
                    text_model.output_attn_res_proj,
                    text_model.output_attn_res_norm,
                )
                if num_snapshots > 0
                else hidden_states
            )
            spec_metadata.maybe_capture_hidden_states(prev_layer_idx, tail, None)

    result = apply_attn_res_and_rmsnorm(
        hidden_states,
        block_residual[:num_snapshots],
        text_model.output_attn_res_proj,
        text_model.output_attn_res_norm,
        text_model.norm,
    )
    if buf is not None:
        buf.done.record()
    return result
