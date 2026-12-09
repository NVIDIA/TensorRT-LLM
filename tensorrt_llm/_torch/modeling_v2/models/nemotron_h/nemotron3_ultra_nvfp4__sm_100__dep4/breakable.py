# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-row ADP4 prefill graphs with live attention and recurrent-state boundaries.

Projections, normalization and MoE transport operate on the same token bucket on
every rank. Attention and Mamba consume current unpadded metadata in eager
boundaries, including on generation-only and idle ranks. They fully write their
fixed outputs, so a smaller following batch cannot inherit old bucket rows.
"""

from dataclasses import dataclass

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
from tensorrt_llm.logger import logger

from ..breakable_step import BreakableStepLayout, make_breakable_step_layout
from .attention import ATTENTION_CONSTANTS, attention_step_args
from .modeling import (
    _DT_LIMIT,
    _FUSED_CONTEXT_MAX_TOKENS,
    _PAD_SLOT_ID,
    _Attention,
    _compact_routed_experts,
    _layer_views,
    _Mamba,
    _rounding_args,
    _rounding_seeds,
    _routed_experts,
    _verify_mamba,
    allgather,
    cake_ssd_fp32,
    causal_conv1d_fwd,
    causal_conv1d_update,
    cublas_mm,
    cublas_scaled_mm,
    flashinfer_fused_add_rmsnorm,
    flashinfer_rmsnorm,
    flashinfer_ssu,
    gather_initial_state_fp32,
    mamba_chunk_scan_combined,
    reducescatter,
    relu2_static_fp8,
    rms_norm_gated_grouped,
    selective_state_update,
    static_quantize_e4m3_per_tensor,
    stochastic_state_store,
    thop_attention,
)


@dataclass(frozen=True)
class _Step:
    metadata: AttentionMetadata
    layout: BreakableStepLayout
    verify: bool


class BreakablePrefillTarget:
    """Bucket-shaped arithmetic with metadata refreshed before every body replay."""

    def __init__(self, core):
        self.core = core
        self._layers = _layer_views(core)
        self._eps = core.model_config.pretrained_config.layer_norm_epsilon
        self._norm0 = core.w["l0_norm"]
        self._step: _Step | None = None

    def begin_step(self, md: AttentionMetadata, spec_metadata) -> None:
        """Run in the causal-LM shell, outside the captured decoder body."""
        verify = spec_metadata is not None and spec_metadata.runtime_draft_len > 0
        layout = make_breakable_step_layout(
            md.num_contexts, md.num_ctx_tokens, md.num_seqs, md.num_tokens, verify=verify
        )
        self._step = _Step(md, layout, verify)

    def _current_step(self) -> _Step:
        if self._step is None:
            raise RuntimeError("Ultra breakable body requires begin_step before every forward")
        return self._step

    def _attention_core(self, qkv: torch.Tensor, out: torch.Tensor, layer_idx: int) -> None:
        """Read the current sequence lengths, pool pointers and speculative metadata."""
        step = self._current_step()
        md, layout = step.metadata, step.layout
        if layout.active_tokens > qkv.shape[0] or layout.active_tokens > out.shape[0]:
            raise ValueError("Ultra breakable attention rows exceed the captured bucket")
        out.zero_()
        if not layout.active_tokens:
            return
        core, d = self.core, self.core.dims
        thop_attention(
            q=qkv[: layout.active_tokens],
            output=out[: layout.active_tokens],
            local_layer_idx=core._bound.pool_row[layer_idx],
            num_heads=d.q_heads_r,
            num_kv_heads=d.kv_heads,
            head_size=d.head_dim,
            attention_window_size=md.max_seq_len,
            kv_scale_orig_quant=core.kv_unit_scale,
            kv_scale_quant_orig=core.kv_unit_scale,
            **attention_step_args(md),
            **ATTENTION_CONSTANTS,
        )

    def _mamba_core(
        self,
        zxbcdt: torch.Tensor,
        out: torch.Tensor,
        seeds: torch.Tensor | None,
        layer_idx: int,
    ) -> None:
        """Refresh context/generation splits, carry flags and replay state each call."""
        step = self._current_step()
        md, layout = step.metadata, step.layout
        core, d = self.core, self.core.dims
        bound = core._bound
        layer = self._layers[layer_idx][0]
        nc, nct, nt = layout.context_requests, layout.context_tokens, layout.active_tokens
        if nt > zxbcdt.shape[0] or nt > out.shape[0]:
            raise ValueError("Ultra breakable Mamba rows exceed the captured bucket")
        out.zero_()
        if not nt:
            return
        mm = md.mamba_metadata
        si = mm.state_indices
        conv_state, ssm_state = bound.conv[layer_idx], bound.ssm[layer_idx]
        din, gn, conv_c = d.d_inner_r, d.gn_r, d.conv_r
        heads, hd, groups, st = d.heads_r, d.head_dim_ssm, d.groups_r, d.ssm_state
        xbc = zxbcdt[:nt, din : din + conv_c]
        dt = zxbcdt[:nt, din + conv_c :]
        if nc:
            si_ctx = si[:nc]
            hi, qsl = mm.has_initial_states[:nc], mm.query_start_loc[: nc + 1]
            xbc_ctx = causal_conv1d_fwd(
                xbc[:nct].t(),
                layer.conv_w,
                layer.conv_b,
                conv_state,
                qsl,
                si_ctx,
                hi,
                True,
                _PAD_SLOT_ID,
                torch.empty([nct, conv_c], dtype=out.dtype, device=out.device).t(),
            ).t()
            xs = xbc_ctx[:, :din].reshape(1, nct, heads, hd)
            bm = xbc_ctx[:, din : din + gn].reshape(1, nct, groups, st)
            cm = xbc_ctx[:, din + gn :].reshape(1, nct, groups, st)
            initial = None
            if mm.use_initial_states:
                if core.ssm_init_fusion:
                    initial = gather_initial_state_fp32(ssm_state, si_ctx, hi)
                    logger.info_once(
                        "Ultra Modeling V2 ADP4 breakable SSM initial-state fusion executed",
                        key="ultra_breakable_ssm_init_fusion_executed",
                    )
                else:
                    initial = ssm_state[si_ctx].to(torch.float32)
                    initial.masked_fill_(~hi.view(nc, 1, 1, 1), 0)
            if core.cake_ssd and nct <= _FUSED_CONTEXT_MAX_TOKENS and mm.chunk_size == 128:
                _, final = cake_ssd_fp32(
                    xs,
                    dt[:nct].unsqueeze(0),
                    layer.A,
                    bm,
                    cm,
                    layer.D_cake,
                    layer.dt_bias,
                    initial,
                    qsl,
                    out[:nct].view(1, nct, heads, hd),
                )
                logger.info_once(
                    "Ultra Modeling V2 ADP4 breakable Cake SSD prefill executed: "
                    "BF16 D, FP32 initial/final state",
                    key="ultra_breakable_cake_ssd_prefill_executed",
                )
            else:
                final = mamba_chunk_scan_combined(
                    xs,
                    dt[:nct].unsqueeze(0),
                    layer.A,
                    bm,
                    cm,
                    mm.chunk_size,
                    layer.D,
                    None,
                    layer.dt_bias,
                    initial,
                    mm.seq_idx,
                    mm.chunk_indices,
                    mm.chunk_offsets,
                    qsl,
                    True,
                    _DT_LIMIT,
                    out[:nct].view(1, nct, heads, hd),
                    False,
                    True,
                    torch.float32,
                )
            if seeds is None:
                ssm_state[si_ctx] = final.to(ssm_state.dtype)
            else:
                stochastic_state_store(ssm_state, si_ctx, final, seeds[:1], bound.philox_rounds)
        if layout.generation_requests:
            si_gen = si[nc : nc + layout.generation_requests]
            seed = None if seeds is None else seeds[1:]
            if step.verify:
                _verify_mamba(
                    xbc[nct:nt],
                    dt[nct:nt],
                    layer,
                    bound,
                    layer_idx,
                    si_gen,
                    md,
                    out[nct:nt],
                    d,
                    seed,
                )
            else:
                xbc_gen = causal_conv1d_update(
                    xbc[nct:nt],
                    conv_state,
                    layer.conv_w,
                    layer.conv_b,
                    True,
                    None,
                    si_gen,
                    _PAD_SLOT_ID,
                )
                ng = layout.generation_tokens
                dt_gen = dt[nct:nt]
                if seed is not None:
                    dt_gen = dt_gen.to(layer.D.dtype)
                update = selective_state_update if seed is None else flashinfer_ssu
                update(
                    ssm_state,
                    xbc_gen[:, :din].reshape(ng, heads, hd),
                    dt_gen[:, :, None].expand(ng, heads, hd),
                    layer.A_hd,
                    xbc_gen[:, din : din + gn].reshape(ng, groups, st),
                    xbc_gen[:, din + gn :].reshape(ng, groups, st),
                    D=layer.D_hd,
                    z=None,
                    dt_bias=layer.dt_bias_hd,
                    dt_softplus=True,
                    state_batch_indices=si_gen,
                    pad_slot_id=_PAD_SLOT_ID,
                    out=out[nct:nt],
                    **_rounding_args(seed, bound.philox_rounds),
                )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core, d = self.core, self.core.dims
        h = (
            nn.functional.embedding(input_ids, core.w["embed"])
            if inputs_embeds is None
            else inputs_embeds
        )
        num_tokens = h.shape[0]
        if self._current_step().layout.active_tokens > num_tokens:
            raise ValueError("Ultra breakable bucket is smaller than the active token rows")
        if any(int(count) != num_tokens for count in attn_metadata.all_rank_num_tokens):
            raise ValueError("Ultra breakable prefill requires one common padded ADP token bucket")
        if core.unpad_prefill_moe:
            raise ValueError("Ultra breakable prefill does not support unpadded MoE exchange")
        logger.info_once(
            "Ultra Modeling V2 ADP4 breakable prefill body executed",
            key="ultra_breakable_prefill_body_executed",
        )
        norm_fp8 = core.mamba_norm_fp8 and num_tokens <= _FUSED_CONTEXT_MAX_TOKENS
        shared_fp8 = core.shared_relu2_fp8 and num_tokens <= _FUSED_CONTEXT_MAX_TOKENS
        seeds = _rounding_seeds(core._bound, len(self._layers), 2, h.device)
        attention_out = torch.empty([num_tokens, d.q_width_r], dtype=h.dtype, device=h.device)
        x = flashinfer_rmsnorm(h, self._norm0, self._eps)
        residual = h
        for index, (layer, norm_next) in enumerate(self._layers):
            if isinstance(layer, _Mamba):
                xq = static_quantize_e4m3_per_tensor(x, layer.in_is)
                projected = cublas_scaled_mm(
                    xq, layer.in_w, layer.in_is, layer.in_ws, out_dtype=torch.bfloat16
                )
                y = torch.empty(
                    [num_tokens, d.heads_r, d.head_dim_ssm], dtype=h.dtype, device=h.device
                )
                seed = None if seeds is None else seeds[index]
                eager_on_graph(projected, y, seed, index, inner=self._mamba_core)
                normalized = rms_norm_gated_grouped(
                    y.reshape(num_tokens, d.d_inner_r),
                    projected[:, : d.d_inner_r],
                    layer.gnorm,
                    self._eps,
                    d.norm_group,
                    fp8_scale=layer.out_is if norm_fp8 else None,
                )
                quantized = (
                    normalized
                    if norm_fp8
                    else static_quantize_e4m3_per_tensor(normalized, layer.out_is)
                )
                out = cublas_scaled_mm(
                    quantized, layer.out_w, layer.out_is, layer.out_ws, out_dtype=torch.bfloat16
                )
            elif isinstance(layer, _Attention):
                qkv = cublas_mm(x, layer.qkv)
                eager_on_graph(qkv, attention_out, index, inner=self._attention_core)
                out = cublas_mm(attention_out, layer.o)
            else:
                side, main = core.side_stream, torch.cuda.current_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    sq = static_quantize_e4m3_per_tensor(x, layer.sh_up_is)
                    up = cublas_scaled_mm(
                        sq, layer.sh_up, layer.sh_up_is, layer.sh_up_ws, out_dtype=torch.bfloat16
                    )
                    aq = (
                        relu2_static_fp8(up, layer.sh_down_is)
                        if shared_fp8
                        else (
                            static_quantize_e4m3_per_tensor(
                                torch.square(torch.relu(up)), layer.sh_down_is
                            )
                        )
                    )
                    shared = cublas_scaled_mm(
                        aq,
                        layer.sh_down,
                        layer.sh_down_is,
                        layer.sh_down_ws,
                        out_dtype=torch.bfloat16,
                    )
                if core.compact_moe:
                    partial = _compact_routed_experts(
                        layer, x, d, core.model_config.mapping, layout=None
                    )
                else:
                    gathered = allgather(x.contiguous(), None, core.dp_group, core.dp_process_group)
                    partial = _routed_experts(layer, gathered, d, core.moe_backend)
                latent = reducescatter(partial, None, core.dp_group, core.dp_process_group)
                out = cublas_mm(latent[:num_tokens], layer.fc2_lat)
                main.wait_stream(side)
                x, residual = core.moe_output_norm(
                    out, shared, residual, norm_next, self._eps, "breakable"
                )
                continue
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, self._eps)
        return x
