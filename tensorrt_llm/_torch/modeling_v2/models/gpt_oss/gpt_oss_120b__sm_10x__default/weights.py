# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table: gpt-oss-120b / sm_10x / default.

One `W` per standalone weight role and one `MoEWeightsSpec` tying the six routed-expert
projections to ``build_moe_weight_layout("trtllm_gen_mxfp4", ...)`` and packing them
through ``moe/core/trtllm_gen/mxfp4.py``. Every share is computed once, in `dims`, from
the engine's `Mapping`; on one rank every share is the whole tensor. Storage layout for
non-MoE weights is HF [out, in] row-major.

* **Attention heads** are split over the attention TP group, which is the
  whole TP group without attention DP and a group of one with it. A rank holds
  its q heads and its kv heads, the matching sink logits, and the matching
  o_proj input columns. o_proj's bias is loaded on every rank and added on
  attention TP rank 0 only (see modeling.py), as the built-in row-parallel
  Linear does.

* **Experts** are split over the MoE EP group: a rank holds the contiguous id
  window `[expert_offset, expert_offset + local_experts)`.

* **The expert intermediate** is split over the MoE TP group according to the
  ``trtllm_gen_mxfp4`` ``MoEWeightLayout`` alignments (``pad_before_tp`` when the
  per-rank slice is not a whole number of 32-element MXFP4 scale groups, otherwise
  logical slice + local padding to 128). FC2's bias is divided by moe_tp: every
  MoE TP rank adds it, and the partial sums meet in the allreduce or
  reduce-scatter that follows.

Everything else -- embedding, norms, router -- is replicated. lm_head is the
shell's: vocab-parallel under TP, whole under attention DP; `load` below
slices it to whatever the shell built.

The parity trap in the MXFP4 expert operands: this checkpoint's `2I` axis
runs (gate, up, gate, up, ...) -- HF reads `gate = gate_up[..., ::2]`, `up =
gate_up[..., 1::2]` -- while the ``trtllm_gen_mxfp4`` layout specifies
``up_gate`` interleaved as ``2i = up i, 2i+1 = gate i``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import torch
import torch.nn as nn

from tensorrt_llm._torch.modeling_v2.catalog.weight_layout import transform as wt
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.registry import (
    build_moe_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.spec import (
    MoEAlignments,
    MoEWeightLayout,
    prepare_logical_fc1,
    prepare_logical_fc2,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.trtllm_gen import (
    build_trtllm_gen_mxfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.mxfp4 import (
    TrtllmGenMxfp4Weights,
    pack_trtllm_gen_mxfp4_fc1_bias,
    pack_trtllm_gen_mxfp4_fc1_scale,
    pack_trtllm_gen_mxfp4_fc1_weight,
    pack_trtllm_gen_mxfp4_fc2_bias,
    pack_trtllm_gen_mxfp4_fc2_scale,
    pack_trtllm_gen_mxfp4_fc2_weight,
)

#: `layers=ALL_LAYERS` is the common case and the default. A sentinel rather
#: than a lambda so the table reads as data, and rather than `True` so the
#: field has one type of answer: which layers.
ALL_LAYERS = object()


@dataclass(frozen=True)
class W:
    """One weight role: what it is, where its bytes come from, what happens on the way.

    `shape` takes the dimension bundle and returns the declared shape at this
    rank's share.

    `src` says where the bytes come from, in one of two forms:

    * a checkpoint key template, with `{p}` standing for the layer prefix;
    * a callable `(d, i) -> [(key, index), ...]`, taking the dimension bundle
      and the layer index. A `key` may itself be a tuple, meaning the
      transform is handed those tensors together (q, k and v feed one packed
      parameter through one transform).

    `layers` says which layers carry this weight: `ALL_LAYERS` for every one,
    or `None` for a weight that is not per-layer at all.

    `transform` runs on the source tensor before the copy, on the
    destination's device, and is where a rank cuts its share. `None` means
    the checkpoint tensor is already the declared shape (a replicated weight).
    """

    name: str
    shape: Callable[[Any], tuple[int, ...]]
    src: str | Callable
    dtype: torch.dtype | None = None
    transform: Callable | None = None
    layers: object | None = ALL_LAYERS

    def layer_indices(self, d: SimpleNamespace) -> list[int] | None:
        """The layers this weight exists on, or None if it is not per-layer."""
        if self.layers is None:
            return None
        return list(range(d.num_layers))

    def sources(self, d: SimpleNamespace, i: int | None, prefix: str) -> list[tuple[Any, Any]]:
        """`[(checkpoint key or key tuple, index into the param | None), ...]`."""
        if callable(self.src):
            return list(self.src(d, i))
        return [(self.src.format(p=prefix), None)]


SCALE_BLOCK = 32  # mxfp4: one E8M0 exponent per 32 elements along K

# Default reference layout alignments (mirrored on dims.moe_load_layout.alignments).
_DEFAULT_ALIGNMENTS = build_moe_weight_layout("trtllm_gen_mxfp4", with_bias=True).alignments
FC1_K_ALIGN = _DEFAULT_ALIGNMENTS.fc1_k
WEIGHT_ALIGN = _DEFAULT_ALIGNMENTS.fc1_n


def intermediate_shard(
    inter: int,
    moe_tp: int,
    moe_tp_rank: int,
    *,
    align: MoEAlignments | None = None,
) -> tuple[int, int, int]:
    """`(start, valid, padded)` of this rank's slice of the expert intermediate.

    Derived from the ``trtllm_gen_mxfp4`` ``MoEWeightLayout`` alignments: whole
    32-value scale-group shards slice at logical offsets and pad locally;
    otherwise the global intermediate axis is aligned to ``fc1_n * moe_tp``
    before computing each rank's slice.
    """
    if align is None:
        align = build_moe_weight_layout(
            "trtllm_gen_mxfp4",
            inter_part=inter // moe_tp,
            tp_size=moe_tp,
            intermediate_size=inter,
            with_bias=True,
        ).alignments
    if moe_tp == 1:
        return 0, inter, wt.round_up(inter, align.fc1_n)
    if not align.pad_before_tp:
        per = inter // moe_tp
        return moe_tp_rank * per, per, wt.round_up(per, align.fc1_n)
    global_pad = wt.round_up(inter, align.fc1_n * moe_tp)
    per = global_pad // moe_tp
    start = moe_tp_rank * per
    valid = max(0, min(inter, start + per) - start)
    return start, valid, per


def _split_gate_up(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the checkpoint's interleaved `2I` axis (dim 1) into (up, gate)."""
    return t[:, 1::2], t[:, 0::2]


def _experts(t: torch.Tensor, d) -> torch.Tensor:
    """This rank's expert window, dim 0."""
    return t[d.expert_offset : d.expert_offset + d.local_experts]


def _prep_fc1_weight(blocks: torch.Tensor, core) -> torch.Tensor:
    """[E, 2I, H/32, 16] uint8 blocks -> this rank's kernel FC1 operand."""
    d = core.dims
    layout = d.moe_load_layout
    align = layout.alignments
    b = _experts(blocks, d).reshape(d.local_experts, 2 * d.inter, d.hidden // 2)
    up, gate = _split_gate_up(b)
    row_align = d.inter_pad if d.moe_tp == 1 else align.fc1_n
    logical = prepare_logical_fc1(
        up,
        gate,
        half_order=layout.fc1_half_order,
        row_align=row_align,
        col_align=align.fc1_k // 2,
        tp_size=d.moe_tp,
        tp_rank=d.moe_tp_rank,
        pad_before_tp=align.pad_before_tp,
    )
    return pack_trtllm_gen_mxfp4_fc1_weight(logical)


def _prep_fc1_scale(scales: torch.Tensor, core) -> torch.Tensor:
    """[E, 2I, H/32] uint8 E8M0 scales -> this rank's kernel FC1 scale operand."""
    d = core.dims
    layout = d.moe_load_layout
    align = layout.alignments
    up, gate = _split_gate_up(_experts(scales, d))
    row_align = d.inter_pad if d.moe_tp == 1 else align.fc1_n
    logical = prepare_logical_fc1(
        up,
        gate,
        half_order=layout.fc1_half_order,
        row_align=row_align,
        col_align=align.fc1_k // SCALE_BLOCK,
        tp_size=d.moe_tp,
        tp_rank=d.moe_tp_rank,
        pad_before_tp=align.pad_before_tp,
    )
    return pack_trtllm_gen_mxfp4_fc1_scale(logical)


def _prep_fc1_bias(bias: torch.Tensor, core) -> torch.Tensor:
    """[E, 2I] bf16 biases -> this rank's fp32 kernel FC1 bias."""
    d = core.dims
    layout = d.moe_load_layout
    align = layout.alignments
    up, gate = _split_gate_up(_experts(bias, d).float())
    row_align = d.inter_pad if d.moe_tp == 1 else align.fc1_n
    logical = prepare_logical_fc1(
        up.unsqueeze(-1),
        gate.unsqueeze(-1),
        half_order=layout.fc1_half_order,
        row_align=row_align,
        col_align=1,
        tp_size=d.moe_tp,
        tp_rank=d.moe_tp_rank,
        pad_before_tp=align.pad_before_tp,
    ).squeeze(-1)
    return pack_trtllm_gen_mxfp4_fc1_bias(logical)


def _prep_fc2_weight(blocks: torch.Tensor, core) -> torch.Tensor:
    """[E, H, I/32, 16] uint8 blocks -> this rank's kernel FC2 operand."""
    d = core.dims
    layout = d.moe_load_layout
    align = layout.alignments
    w = _experts(blocks, d).reshape(d.local_experts, d.hidden, d.inter // 2)
    col_align = d.inter_pad if d.moe_tp == 1 else align.fc2_k
    logical = prepare_logical_fc2(
        w,
        row_align=align.fc2_n,
        col_align=col_align // 2,
        tp_size=d.moe_tp,
        tp_rank=d.moe_tp_rank,
        pad_before_tp=align.pad_before_tp,
    )
    return pack_trtllm_gen_mxfp4_fc2_weight(logical)


def _prep_fc2_scale(scales: torch.Tensor, core) -> torch.Tensor:
    """[E, H, I/32] uint8 E8M0 scales -> this rank's kernel FC2 scale operand."""
    d = core.dims
    layout = d.moe_load_layout
    align = layout.alignments
    col_align = d.inter_pad if d.moe_tp == 1 else align.fc2_k
    logical = prepare_logical_fc2(
        _experts(scales, d),
        row_align=align.fc2_n,
        col_align=col_align // SCALE_BLOCK,
        tp_size=d.moe_tp,
        tp_rank=d.moe_tp_rank,
        pad_before_tp=align.pad_before_tp,
    )
    return pack_trtllm_gen_mxfp4_fc2_scale(logical)


def _prep_fc2_bias(bias: torch.Tensor, core) -> torch.Tensor:
    """[E, H] bf16 biases -> this rank's fp32 kernel FC2 bias, divided by moe_tp."""
    d = core.dims
    align = d.moe_load_layout.alignments
    b = _experts(bias, d).float() / d.moe_tp
    pad_rows = (-b.shape[-1]) % align.fc2_n
    if pad_rows:
        b = torch.nn.functional.pad(b, (0, pad_rows))
    return pack_trtllm_gen_mxfp4_fc2_bias(b)


@dataclass(frozen=True)
class MoEWeightsSpec:
    """Bind the six MoE parameter entries to a single ``MoEWeightLayout`` contract."""

    layout_method: str = "trtllm_gen_mxfp4"
    fc1_weight_name: str = "fc1_w"
    fc1_scale_name: str = "fc1_s"
    fc1_bias_name: str = "fc1_b"
    fc2_weight_name: str = "fc2_w"
    fc2_scale_name: str = "fc2_s"
    fc2_bias_name: str = "fc2_b"
    fc1_weight_src: str = "{p}.mlp.experts.gate_up_proj_blocks"
    fc1_scale_src: str = "{p}.mlp.experts.gate_up_proj_scales"
    fc1_bias_src: str = "{p}.mlp.experts.gate_up_proj_bias"
    fc2_weight_src: str = "{p}.mlp.experts.down_proj_blocks"
    fc2_scale_src: str = "{p}.mlp.experts.down_proj_scales"
    fc2_bias_src: str = "{p}.mlp.experts.down_proj_bias"

    def build_layouts(
        self,
        *,
        hidden: int,
        inter: int,
        moe_tp: int,
        moe_tp_rank: int,
        local_experts: int,
    ) -> tuple[MoEWeightLayout, MoEWeightLayout, tuple[int, int, int]]:
        """Build the loading and launch ``MoEWeightLayout``s plus shard bounds."""
        load_layout = build_moe_weight_layout(
            self.layout_method,
            hidden_size=hidden,
            inter_part=inter // moe_tp,
            tp_size=moe_tp,
            intermediate_size=inter,
            num_experts=local_experts,
            with_bias=True,
        )
        inter_start, inter_valid, inter_pad = intermediate_shard(
            inter, moe_tp, moe_tp_rank, align=load_layout.alignments
        )
        launch_layout = build_trtllm_gen_mxfp4_launch_layout(
            hidden,
            inter_pad,
            is_gated=True,
            with_fc1_bias=True,
            with_fc2_bias=True,
        )
        return load_layout, launch_layout, (inter_start, inter_valid, inter_pad)

    def entries(self) -> tuple[W, ...]:
        """Expand the bound MoE group into flat ``W`` entries for ``ParameterDict``."""
        return (
            W(
                self.fc1_weight_name,
                shape=lambda d: (d.local_experts, d.fc1_rows, d.fc1_k_pad // 2),
                dtype=torch.uint8,
                src=self.fc1_weight_src,
                transform=_prep_fc1_weight,
            ),
            W(
                self.fc1_scale_name,
                shape=lambda d: (d.local_experts, d.fc1_rows, d.fc1_k_pad // SCALE_BLOCK),
                dtype=torch.uint8,
                src=self.fc1_scale_src,
                transform=_prep_fc1_scale,
            ),
            W(
                self.fc1_bias_name,
                shape=lambda d: (d.local_experts, d.fc1_rows),
                dtype=torch.float32,
                src=self.fc1_bias_src,
                transform=_prep_fc1_bias,
            ),
            W(
                self.fc2_weight_name,
                shape=lambda d: (d.local_experts, d.fc2_rows_pad, d.inter_pad // 2),
                dtype=torch.uint8,
                src=self.fc2_weight_src,
                transform=_prep_fc2_weight,
            ),
            W(
                self.fc2_scale_name,
                shape=lambda d: (d.local_experts, d.fc2_rows_pad, d.inter_pad // SCALE_BLOCK),
                dtype=torch.uint8,
                src=self.fc2_scale_src,
                transform=_prep_fc2_scale,
            ),
            W(
                self.fc2_bias_name,
                shape=lambda d: (d.local_experts, d.fc2_rows_pad),
                dtype=torch.float32,
                src=self.fc2_bias_src,
                transform=_prep_fc2_bias,
            ),
        )

    def bind_layer(
        self,
        w: nn.ParameterDict,
        d: SimpleNamespace,
        layer_idx: int,
        *,
        fc1_alpha: torch.Tensor,
        fc1_beta: torch.Tensor,
        fc1_clamp_limit: torch.Tensor,
    ) -> TrtllmGenMxfp4Weights:
        """Bind layer ``layer_idx``'s loaded MoE parameters and layout contract."""
        return TrtllmGenMxfp4Weights(
            fc1_weight=w[f"l{layer_idx}_{self.fc1_weight_name}"],
            fc1_weight_scale=w[f"l{layer_idx}_{self.fc1_scale_name}"],
            fc2_weight=w[f"l{layer_idx}_{self.fc2_weight_name}"],
            fc2_weight_scale=w[f"l{layer_idx}_{self.fc2_scale_name}"],
            fc1_bias=w[f"l{layer_idx}_{self.fc1_bias_name}"],
            fc2_bias=w[f"l{layer_idx}_{self.fc2_bias_name}"],
            fc1_alpha=fc1_alpha,
            fc1_beta=fc1_beta,
            fc1_clamp_limit=fc1_clamp_limit,
            hidden_size=d.hidden,
            intermediate_size_per_partition=d.inter_pad,
            valid_intermediate_size_per_partition=d.inter_valid,
            layout=d.moe_launch_layout,
        )


def _qkv_rows(t: tuple[torch.Tensor, torch.Tensor, torch.Tensor], core) -> torch.Tensor:
    """(q, k, v) projections, weights or biases -> this rank's packed
    `[q_local; k_local; v_local]` along dim 0."""
    d = core.dims
    q, k, v = t
    hd = d.head_dim
    q_rows = slice(d.attn_tp_rank * d.q_width, (d.attn_tp_rank + 1) * d.q_width)
    kv_rows = slice(d.attn_tp_rank * d.kv_width, (d.attn_tp_rank + 1) * d.kv_width)
    assert q.shape[0] == d.heads_q_total * hd and k.shape[0] == d.heads_kv_total * hd
    return torch.cat([q[q_rows], k[kv_rows], v[kv_rows]], dim=0).contiguous()


def _sinks(t: torch.Tensor, core) -> torch.Tensor:
    """bf16 per-head sink logits -> this rank's heads, fp32 (the attention op
    reads the buffer as raw fp32)."""
    d = core.dims
    return t[d.attn_tp_rank * d.heads_q : (d.attn_tp_rank + 1) * d.heads_q].float().contiguous()


def _o_cols(t: torch.Tensor, core) -> torch.Tensor:
    """o_proj `[H, Hq * hd]` -> this rank's input columns."""
    d = core.dims
    return t[:, d.attn_tp_rank * d.q_width : (d.attn_tp_rank + 1) * d.q_width].contiguous()


def _qkv_src(kind: str):
    """Source for the packed qkv row: the three projections, handed to `_qkv_rows` together."""

    def src(d, i):
        p = f"model.layers.{i}.self_attn"
        return [((f"{p}.q_proj.{kind}", f"{p}.k_proj.{kind}", f"{p}.v_proj.{kind}"), None)]

    return src


class GptOssDefaultWeights:
    """gpt-oss-120b / sm_10x / default.

    The table, and the passes over it: `dims` computes this rank's share and
    binds `moe_load_layout` / `moe_launch_layout`, `declare` allocates every
    weight the table names at that share, `manifest` maps checkpoint keys onto
    them, `load` fills them, and `moe_weights` binds each layer's packed MoE
    operands into a `TrtllmGenMxfp4Weights`.
    """

    MOE_SPEC = MoEWeightsSpec()

    WEIGHTS: tuple[W, ...] = (
        W("norm1", shape=lambda d: (d.hidden,), src="{p}.input_layernorm.weight"),
        W(
            "qkv",
            shape=lambda d: (d.q_width + 2 * d.kv_width, d.hidden),
            src=_qkv_src("weight"),
            transform=_qkv_rows,
        ),
        W(
            "qkv_bias",
            shape=lambda d: (d.q_width + 2 * d.kv_width,),
            src=_qkv_src("bias"),
            transform=_qkv_rows,
        ),
        W(
            "sinks",
            shape=lambda d: (d.heads_q,),
            dtype=torch.float32,
            src="{p}.self_attn.sinks",
            transform=_sinks,
        ),
        W(
            "o",
            shape=lambda d: (d.hidden, d.q_width),
            src="{p}.self_attn.o_proj.weight",
            transform=_o_cols,
        ),
        W("o_bias", shape=lambda d: (d.hidden,), src="{p}.self_attn.o_proj.bias"),
        W("norm2", shape=lambda d: (d.hidden,), src="{p}.post_attention_layernorm.weight"),
        W("router", shape=lambda d: (d.num_experts, d.hidden), src="{p}.mlp.router.weight"),
        W("router_bias", shape=lambda d: (d.num_experts,), src="{p}.mlp.router.bias"),
        *MOE_SPEC.entries(),
        W("final_norm", shape=lambda d: (d.hidden,), src="model.norm.weight", layers=None),
        W(
            "embed",
            shape=lambda d: (d.vocab, d.hidden),
            src="model.embed_tokens.weight",
            layers=None,
        ),
    )

    RELEASE_AFTER = "_fc2_b"

    def dims(self, core) -> SimpleNamespace:
        """Every per-rank width, from the config and the engine's Mapping."""
        cfg = core.model_config.pretrained_config
        m = core.model_config.mapping
        attention_dp = bool(m.enable_attention_dp)
        attn_tp = 1 if attention_dp else m.tp_size
        attn_tp_rank = 0 if attention_dp else m.tp_rank
        assert cfg.num_attention_heads % attn_tp == 0, (cfg.num_attention_heads, attn_tp)
        assert cfg.num_key_value_heads % attn_tp == 0, (
            f"{cfg.num_key_value_heads} kv heads do not split over attention TP {attn_tp}; "
            "replicating kv heads is not implemented"
        )
        assert cfg.num_local_experts % m.moe_ep_size == 0, (cfg.num_local_experts, m.moe_ep_size)
        heads_q = cfg.num_attention_heads // attn_tp
        heads_kv = cfg.num_key_value_heads // attn_tp
        local_experts = cfg.num_local_experts // m.moe_ep_size
        moe_load_layout, moe_launch_layout, (inter_start, inter_valid, inter_pad) = (
            self.MOE_SPEC.build_layouts(
                hidden=cfg.hidden_size,
                inter=cfg.intermediate_size,
                moe_tp=m.moe_tp_size,
                moe_tp_rank=m.moe_tp_rank,
                local_experts=local_experts,
            )
        )
        assert inter_valid > 0, (
            f"moe_tp rank {m.moe_tp_rank} of {m.moe_tp_size} holds only padding "
            f"of intermediate {cfg.intermediate_size}"
        )
        align = moe_load_layout.alignments
        return SimpleNamespace(
            num_layers=cfg.num_hidden_layers,
            hidden=cfg.hidden_size,
            head_dim=cfg.head_dim,
            heads_q_total=cfg.num_attention_heads,
            heads_kv_total=cfg.num_key_value_heads,
            attention_dp=attention_dp,
            attn_tp=attn_tp,
            attn_tp_rank=attn_tp_rank,
            heads_q=heads_q,
            heads_kv=heads_kv,
            q_width=heads_q * cfg.head_dim,
            kv_width=heads_kv * cfg.head_dim,
            num_experts=cfg.num_local_experts,
            local_experts=local_experts,
            expert_offset=m.moe_ep_rank * local_experts,
            moe_tp=m.moe_tp_size,
            moe_tp_rank=m.moe_tp_rank,
            inter=cfg.intermediate_size,
            inter_start=inter_start,
            inter_valid=inter_valid,
            inter_pad=inter_pad,
            fc1_rows=2 * inter_pad,
            fc1_k_pad=wt.round_up(cfg.hidden_size, align.fc1_k),
            fc2_rows_pad=wt.round_up(cfg.hidden_size, align.fc2_n),
            moe_load_layout=moe_load_layout,
            moe_launch_layout=moe_launch_layout,
            vocab=cfg.vocab_size,
            dtype=core.model_config.torch_dtype,
        )

    def moe_weights(
        self,
        core,
        layer_idx: int,
        *,
        fc1_alpha: torch.Tensor,
        fc1_beta: torch.Tensor,
        fc1_clamp_limit: torch.Tensor,
    ) -> TrtllmGenMxfp4Weights:
        """Assemble layer ``layer_idx``'s bound ``TrtllmGenMxfp4Weights`` view."""
        return self.MOE_SPEC.bind_layer(
            core.w,
            core.dims,
            layer_idx,
            fc1_alpha=fc1_alpha,
            fc1_beta=fc1_beta,
            fc1_clamp_limit=fc1_clamp_limit,
        )

    def declare(self, d: SimpleNamespace) -> nn.ParameterDict:
        """Allocate every weight the table declares, at this rank's share.

        Meta-init intercepts `torch.empty` here -- real CUDA storage arrives
        when the engine materializes the registry.
        """
        w = nn.ParameterDict()
        for entry in self.WEIGHTS:
            dtype = entry.dtype or d.dtype
            for key, _, _ in self._targets(entry, d):
                w[key] = nn.Parameter(
                    torch.empty(*entry.shape(d), dtype=dtype), requires_grad=False
                )
        return w

    def _targets(self, entry: W, d: SimpleNamespace) -> list[tuple[str, int | None, str]]:
        """`[(param key, layer index | None, checkpoint layer prefix), ...]`.

        One place decides which parameters an entry declares, so `declare` and
        `manifest` cannot disagree about whether a weight exists.
        """
        layers = entry.layer_indices(d)
        if layers is None:
            return [(entry.name, None, "")]
        return [(f"l{i}_{entry.name}", i, f"model.layers.{i}") for i in layers]

    def manifest(self, core) -> dict[str, list[tuple[Any, Any, Callable | None]]]:
        """param key -> [(checkpoint key or key tuple, index | None, transform | None)]."""
        d = core.dims
        rows: dict[str, list[tuple[Any, Any, Callable | None]]] = {}
        for entry in self.WEIGHTS:
            for key, i, prefix in self._targets(entry, d):
                rows[key] = [
                    (ckpt, index, entry.transform) for ckpt, index in entry.sources(d, i, prefix)
                ]
        return rows

    def load(self, model, weights) -> None:
        """Fill every declared weight from the checkpoint, and lm_head.

        Beyond a one-to-one copy, two things: multi-key rows (q, k and v feed
        one parameter through one transform) and a vocab-parallel lm_head.

        Every rank reads every checkpoint tensor whole and slices on device.
        A rank that holds a quarter of the experts still reads all of them;
        reading only the window from the lazy slice would cut load time, and
        is left for later.
        """
        core = model.model
        manifest = self.manifest(core)
        consumed: set[str] = set()

        def fill(param: nn.Parameter, ckpt_key, index, transform) -> None:
            keys = ckpt_key if isinstance(ckpt_key, tuple) else (ckpt_key,)
            for key in keys:
                assert key in weights, f"checkpoint key missing: {key}"
            dst = param.data if index is None else param.data[index]
            # [:] materializes the lazy slice.
            src_all = tuple(weights[key][:].to(dst.device, non_blocking=True) for key in keys)
            if transform is not None:
                src = transform(src_all if isinstance(ckpt_key, tuple) else src_all[0], core)
            else:
                assert len(src_all) == 1, "a multi-key row needs a transform"
                src = src_all[0]
            assert dst.shape == src.shape, (ckpt_key, tuple(dst.shape), tuple(src.shape))
            assert src.dtype == dst.dtype, (ckpt_key, src.dtype, dst.dtype)
            dst.copy_(src, non_blocking=True)
            consumed.update(keys)

        assert set(manifest.keys()) == set(core.w.keys()), (
            "manifest/parameter drift",
            set(manifest.keys()) ^ set(core.w.keys()),
        )
        for param_key, sources in manifest.items():
            for ckpt_key, index, transform in sources:
                fill(core.w[param_key], ckpt_key, index, transform)
            if param_key.endswith(self.RELEASE_AFTER):
                torch.cuda.empty_cache()

        # The shell builds lm_head vocab-parallel under TP and whole under
        # attention DP; take the rows it built. A vocab that does not split
        # evenly leaves zero rows at the end of the last shard, as the
        # built-in LMHead pads them.
        lm_head = model.lm_head.weight
        rows = lm_head.shape[0]
        vocab = core.dims.vocab
        tp_rank = 0 if rows == vocab else core.model_config.mapping.tp_rank
        start = tp_rank * rows
        assert rows == vocab or rows * core.model_config.mapping.tp_size >= vocab, (rows, vocab)

        def _lm_head_rows(t: torch.Tensor, core) -> torch.Tensor:
            shard = t[start : min(start + rows, vocab)]
            if shard.shape[0] == rows:
                return shard.contiguous()
            out = torch.zeros(rows, t.shape[1], dtype=t.dtype, device=t.device)
            out[: shard.shape[0]] = shard
            return out

        fill(lm_head, "lm_head.weight", None, _lm_head_rows)

        torch.cuda.synchronize()
        # Every key in this checkpoint is one the table names; nothing is meant
        # to be left untouched, on any rank.
        leftover = set(weights.keys()) - consumed
        assert not leftover, f"unconsumed checkpoint keys: {sorted(leftover)[:8]}"


MODEL_WEIGHTS = GptOssDefaultWeights()
