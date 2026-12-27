# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live Mamba and attention boundaries for the two Ultra prefill graphs."""

from dataclasses import dataclass

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention

from .attention import ATTENTION_CONSTANTS, attention_step_args
from .breakable_step import BreakableStepLayout, make_breakable_step_layout
from .checkpoint import rms_norm_epsilon
from .ops.ssm.causal_conv1d_fwd import causal_conv1d_fwd
from .ops.ssm.causal_conv1d_update import causal_conv1d_update
from .ops.ssm.mamba_chunk_scan_combined import store_final_state
from .ops.ssm.prefill import prefill_scan
from .ops.ssm.selective_state_update import selective_state_update
from .ops.ssm.stochastic_state_store import stochastic_state_store
from .ops.ssm.verify_mamba import verify_mamba

_PAD_SLOT_ID = -1


@dataclass(frozen=True)
class _Step:
    metadata: AttentionMetadata
    layout: BreakableStepLayout
    verify: bool


class BreakableBoundaries:
    """Refresh all variable-length inputs outside the captured projections and collectives."""

    def __init__(self, core, layers: list) -> None:
        self.core = core
        self._layers = layers
        self._eps = rms_norm_epsilon(core.model_config.pretrained_config)
        self._norm0 = core.w["l0_norm"]
        self._step: _Step | None = None

    def begin_step(self, md: AttentionMetadata, spec_metadata) -> None:
        """Run in the causal-LM shell, outside the captured decoder body."""
        draft_len = spec_metadata.runtime_draft_len if spec_metadata is not None else 0
        generation_lengths = (
            md.seq_lens[md.num_contexts : md.num_seqs].tolist()
            if md.num_seqs > md.num_contexts
            else ()
        )
        layout = make_breakable_step_layout(
            md.num_contexts,
            md.num_ctx_tokens,
            md.num_seqs,
            md.num_tokens,
            runtime_draft_len=draft_len,
            generation_lengths=generation_lengths,
        )
        self._step = _Step(md, layout, draft_len > 0)

    def _current_step(self) -> _Step:
        if self._step is None:
            raise RuntimeError("Ultra breakable body requires begin_step before every forward")
        return self._step

    def _attention_core(
        self, qkv: torch.Tensor, out: torch.Tensor, layer_idx: int, kv_heads: int
    ) -> None:
        """Read the current sequence lengths, pool pointers and speculative metadata."""
        step = self._current_step()
        md, layout = step.metadata, step.layout
        if layout.active_tokens > qkv.shape[0] or layout.active_tokens > out.shape[0]:
            raise ValueError("Ultra breakable attention rows exceed the captured bucket")
        # Attention overwrites the live prefix. Downstream projections also
        # read the rest of this bucket, which may contain a longer prior step.
        if layout.active_tokens < out.shape[0]:
            out[layout.active_tokens :].zero_()
        if not layout.active_tokens:
            return
        core, d = self.core, self.core.dims
        thop_attention(
            q=qkv[: layout.active_tokens],
            output=out[: layout.active_tokens],
            local_layer_idx=core._bound.pool_row[layer_idx],
            num_heads=d.q_heads_r,
            num_kv_heads=kv_heads,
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
        # Context and generation write adjacent slices covering [0, nt).
        if nt < out.shape[0]:
            out[nt:].zero_()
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
                initial = core.initial_state(ssm_state, si_ctx, hi)
            final = prefill_scan(
                xs,
                dt[:nct].unsqueeze(0),
                layer.A,
                bm,
                cm,
                layer.D,
                layer.dt_bias,
                initial,
                qsl,
                out[:nct].view(1, nct, heads, hd),
                mm,
                cake_d=layer.D_cake,
                runners=core.cake_runners,
            )
            if seeds is None:
                store_final_state(ssm_state, si_ctx, final)
            else:
                stochastic_state_store(ssm_state, si_ctx, final, seeds[:1], bound.philox_rounds)
        if layout.generation_requests:
            si_gen = si[nc : nc + layout.generation_requests]
            seed = None if seeds is None else seeds[1:]
            if step.verify:
                verify_mamba(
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
                selective_state_update(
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
                    attn_metadata=md,
                    rand_seed=seed,
                    philox_rounds=bound.philox_rounds,
                )
