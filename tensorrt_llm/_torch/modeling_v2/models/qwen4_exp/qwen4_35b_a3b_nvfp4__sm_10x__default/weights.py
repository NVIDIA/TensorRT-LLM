# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table: Qwen4-35B-A3B NVFP4 / sm_10x / default.

The roles this ModelCore declares, at one rank's share, and their relayouts into its kernels'
layouts; the table type, the loader and its coverage checks, and the roles shared across
Qwen4-35B-A3B checkpoints live in `common/weight_table.py`. Storage is HF `[out, in]`; GEMM views,
grouped-norm slices, fp32 gating params and NVFP4 scalars are derived in `modeling.py` after load.

**Checkpoint.** ModelOpt `MIXED_PRECISION` (`nvidia/Qwen4-35B-A3B-NVFP4`):

* Trunk routed experts (`layers.{0..39}.mlp.experts.{0..255}`): per-expert unfused NVFP4 (`uint8`
  packed e2m1 weights, `float8_e4m3fn` 1x16 `weight_scale`, scalar `float32` `weight_scale_2` and
  static `input_scale`), relaid into `trtllm-gen`'s interleaved 32-row block-shuffled layout with
  128x4 swizzled scales.
* MTP layer 0 routed experts (`mtp.layers.0.mlp.experts`): unquantized fused 3D BF16 stacks
  (`gate_up_proj` `[E, 2I, H]` and `down_proj` `[E, H, I]`, or TRT-LLM-oriented), relaid into
  `bf16_moe_runner`'s BlockMajorK shuffled layout.
* PLE n-gram table (`layers.1.ple.ple_embedding.ngram_embedding`): 128 `float8_e4m3fn` shards
  sharing one per-tensor `weight_scale` (stored as `float32` in the NVFP4 export; cast to the
  activation `bf16` dtype on load) plus three int64 id-space metadata tensors.
* Everything else (attention, Gated-DeltaNet, shared experts, routers, hyper-connections, vision
  tower, `embed_tokens`, `lm_head`, non-expert MTP tensors): bf16.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import torch

from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import (
    pack_trtllm_gen_nvfp4_fc1_scale,
    pack_trtllm_gen_nvfp4_fc1_weight,
    pack_trtllm_gen_nvfp4_fc2_scale,
    pack_trtllm_gen_nvfp4_fc2_weight,
)
from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size

from ..common import weight_table as _table
from ..common.weight_table import ALL_LAYERS, W
from ..ops.moe import bf16_moe_runner as _bf16_moe

#: NVFP4 block-scale group size (1x16 along K).
SF_VEC = 16

#: The n-gram table is kept as stored (per-tensor FP8); the gather dequantizes the rows it reads.
PLE_TABLE_DTYPE = torch.float8_e4m3fn

#: Rows after the shared expert's gate|up rows in its fused operand: the per-token gate's
#: one row, then zeros, so the GEMM's output row stays a whole number of 16-byte vectors.
SH_GATE_ROWS = 8

#: `in_proj_w` rows are padded to a multiple of this (`d.in_proj_rows`): FlashInfer's low-M warp
#: split-K GEMM needs 16 | N. The checkpoint fills `sum(d.in_proj_split)` rows; the core zeroes
#: the rest after load.
IN_PROJ_ROW_ALIGN = 16

u8, f32 = torch.uint8, torch.float32

#: The six per-tensor NVFP4 scalars every trunk routed expert carries.
_EXPERT_SCALARS = (
    ("e_isc1", "gate_proj.input_scale"),
    ("e_isc1_up", "up_proj.input_scale"),
    ("e_ws2_1", "gate_proj.weight_scale_2"),
    ("e_ws2_1_up", "up_proj.weight_scale_2"),
    ("e_isc2", "down_proj.input_scale"),
    ("e_ws2_2", "down_proj.weight_scale_2"),
)

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_NVFP4_EXPERT_TENSORS = tuple(f"{p}.{s}" for p in _PROJECTIONS for s in ("weight", "weight_scale"))


# --- relayouts, on the rank's cut ---


def _qkv_blocks(d) -> tuple[tuple[slice, tuple], ...]:
    """(destination rows, checkpoint cut) of this rank's q, k and v blocks, in conv-pool order."""
    return (
        (slice(0, d.key_dim), _table.key_rows(d, 0)),
        (slice(d.key_dim, 2 * d.key_dim), _table.key_rows(d, 1)),
        (slice(2 * d.key_dim, d.conv_dim), _table.value_rows(d, 2 * d.key_dim_total)),
    )


def _in_proj(d, i):
    """GDN input projections at this rank's heads, in `in_proj_w`'s row order
    `[q | k | v (conv_dim) | z (value_dim) | a | b]` (`d.in_proj_split`)."""
    p = f"{_table.LM}.layers.{i}.linear_attn"
    out = [(f"{p}.in_proj_qkv.weight", (rows,), cut) for rows, cut in _qkv_blocks(d)]
    row = d.conv_dim
    out.append((f"{p}.in_proj_z.weight", (_table.span(row, d.value_dim),), _table.value_rows(d)))
    row += d.value_dim
    for name in ("in_proj_a", "in_proj_b"):
        out.append(
            (f"{p}.{name}.weight", (_table.span(row, d.num_v_heads),), _table.value_head_rows(d))
        )
        row += d.num_v_heads
    return out


def _conv(d, i):
    """The depthwise conv's `[q | k | v]` channels of this rank's heads."""
    key = f"{_table.LM}.layers.{i}.linear_attn.conv1d.weight"
    return [(key, (rows,), cut) for rows, cut in _qkv_blocks(d)]


def _cat_rows(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    """(gate, up, gate logit) -> `[gate ; up ; logit ; zeros]`, one GEMM for gate|up and the logit.

    Gate first: the half order `flashinfer_silu_and_mul` reads.
    """
    gate, up, sh_gate = t
    pad = sh_gate.new_zeros(SH_GATE_ROWS - 1, sh_gate.shape[-1])
    return torch.cat((gate, up, sh_gate, pad), dim=0).contiguous()


def _attn_in_w(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    """(q_proj, k_proj, v_proj, index_qk_proj) at this rank's cut -> `[q|k|v|gate|index|pad]`.

    `q_proj` rows are `[heads, 2, head_dim]` (q, then gate). q goes first so the GEMM output
    leads with the `[q | k | v]` the fused norm+rope rewrites in place.
    """
    q, k, v, idx = t
    heads, head_dim, hidden = d.heads_q, d.head_dim, q.shape[-1]
    qg = q.reshape(heads, 2, head_dim, hidden)
    pad = q.new_zeros(d.index_head_dim, hidden)
    rows = (qg[:, 0].reshape(heads * head_dim, hidden), k, v)
    rows += (qg[:, 1].reshape(heads * head_dim, hidden), idx, pad)
    return torch.cat(rows, dim=0).contiguous()


def _expert_fc1_w(t: tuple[torch.Tensor, ...], d: SimpleNamespace) -> torch.Tensor:
    """(up, gate) packed nibbles -> one expert's FC1 operand."""
    up, gate = t
    return pack_trtllm_gen_nvfp4_fc1_weight(up, gate)


def _expert_fc1_s(t: tuple[torch.Tensor, ...], d: SimpleNamespace) -> torch.Tensor:
    """(up, gate) e4m3 scales -> one expert's FC1 scale operand: row perm, then 128x4 swizzle."""
    up, gate = t
    return pack_trtllm_gen_nvfp4_fc1_scale(up, gate)


def _expert_fc2_w(t: torch.Tensor, d: SimpleNamespace) -> torch.Tensor:
    """`down_proj` packed nibbles -> one expert's FC2 operand (32-row block shuffle)."""
    return pack_trtllm_gen_nvfp4_fc2_weight(t)


def _expert_fc2_s(t: torch.Tensor, d: SimpleNamespace) -> torch.Tensor:
    """`down_proj` e4m3 scales -> one expert's FC2 scale operand (row perm, then 128x4 swizzle)."""
    return pack_trtllm_gen_nvfp4_fc2_scale(t)


def _ple_tscale(t: torch.Tensor, d: SimpleNamespace) -> torch.Tensor:
    """Accept `float32` (NVFP4 export) or activation dtype (`bf16`) for the PLE table scale."""
    if t.dtype not in (torch.float32, d.dtype):
        raise ValueError(f"PLE weight_scale has dtype {t.dtype}; expected float32 or {d.dtype}")
    return t.to(d.dtype)


# --- the roles this ModelCore packs ---


def _shared_expert(tag, prefix, layers):
    """The replicated bf16 shared expert; its gate logit shares the gate|up operand."""
    return (
        W(
            f"{tag}sh_gu",
            shape=lambda d: (2 * d.shared_inter + SH_GATE_ROWS, d.hidden),
            src=lambda d, i: [
                (
                    (
                        f"{prefix(i)}.shared_expert.gate_proj.weight",
                        f"{prefix(i)}.shared_expert.up_proj.weight",
                        f"{prefix(i)}.shared_expert_gate.weight",
                    ),
                    None,
                )
            ],
            transform=_cat_rows,
            layers=layers,
        ),
        W(
            f"{tag}sh_dn",
            shape=lambda d: (d.hidden, d.shared_inter),
            src=lambda d, i: [(f"{prefix(i)}.shared_expert.down_proj.weight", None)],
            layers=layers,
        ),
    )


def _experts(prefix, *suffixes: str, window=_table.window):
    """One source per expert of `window(d)`, written at its local index."""

    def build(d, i):
        start, count = window(d)
        base = prefix(i)
        out = []
        for local in range(count):
            keys = tuple(f"{base}.experts.{start + local}.{s}" for s in suffixes)
            out.append((keys if len(keys) > 1 else keys[0], (local,)))
        return out

    return build


def _routing_space(d) -> tuple[int, int]:
    """Every expert in the routing space (replicated scalars)."""
    return 0, d.num_experts


def _trunk_nvfp4_experts() -> tuple[W, ...]:
    """One trunk MoE layer's NVFP4 routed experts at this rank's window, plus replicated scalars."""
    return (
        W(
            "fc1_w",
            shape=lambda d: (d.local_experts, 2 * d.moe_inter, d.hidden // 2),
            dtype=u8,
            src=_experts(_table.trunk_mlp, "up_proj.weight", "gate_proj.weight"),
            transform=_expert_fc1_w,
        ),
        W(
            "fc1_s",
            shape=lambda d: (d.local_experts, 2 * d.moe_inter, d.hidden // SF_VEC),
            dtype=u8,
            src=_experts(_table.trunk_mlp, "up_proj.weight_scale", "gate_proj.weight_scale"),
            transform=_expert_fc1_s,
        ),
        W(
            "fc2_w",
            shape=lambda d: (d.local_experts, d.hidden, d.moe_inter // 2),
            dtype=u8,
            src=_experts(_table.trunk_mlp, "down_proj.weight"),
            transform=_expert_fc2_w,
        ),
        W(
            "fc2_s",
            shape=lambda d: (d.local_experts, d.hidden, d.moe_inter // SF_VEC),
            dtype=u8,
            src=_experts(_table.trunk_mlp, "down_proj.weight_scale"),
            transform=_expert_fc2_s,
        ),
        *(
            W(
                name,
                shape=lambda d: (d.num_experts,),
                dtype=f32,
                src=_experts(_table.trunk_mlp, suffix, window=_routing_space),
            )
            for name, suffix in _EXPERT_SCALARS
        ),
    )


def _stacked_experts(prefix, name):
    """This rank's window of a stacked `[E, ...]` BF16 expert tensor (MTP layer 0)."""

    def build(d, i):
        start, count = _table.window(d)
        return [(f"{prefix(i)}.experts.{name}", None, (slice(start, start + count),))]

    return build


def _orient_expert_stack(t: torch.Tensor, rows: int, cols: int, name: str) -> torch.Tensor:
    """Normalize an expert stack slice from HF `[E, rows, cols]` or TRT-LLM `[E, cols, rows]`."""
    if t.ndim == 3 and tuple(t.shape[1:]) == (rows, cols):
        return t
    if t.ndim == 3 and tuple(t.shape[1:]) == (cols, rows):
        return t.transpose(-1, -2).contiguous()
    raise ValueError(
        f"MoE {name} slice has shape {tuple(t.shape)}; expected "
        f"[E, {rows}, {cols}] or [E, {cols}, {rows}]"
    )


def _mtp_bf16_experts() -> tuple[W, ...]:
    """MTP layer 0's unquantized fused 3D BF16 experts in `bf16_moe_runner`'s layout."""
    return (
        W(
            "mtp_fc1_w",
            shape=lambda d: (
                d.local_experts,
                d.hidden // _bf16_moe.BLOCK_K,
                2 * d.moe_inter,
                _bf16_moe.BLOCK_K,
            ),
            src=_stacked_experts(_table.mtp_mlp, "gate_up_proj"),
            transform=lambda t, d: _bf16_moe.gemm1_weights_from_checkpoint(
                _orient_expert_stack(t, 2 * d.moe_inter, d.hidden, "gate_up_proj")
            ),
            layers=_table.mtp_only,
        ),
        W(
            "mtp_fc2_w",
            shape=lambda d: (
                d.local_experts,
                d.moe_inter // _bf16_moe.BLOCK_K,
                d.hidden,
                _bf16_moe.BLOCK_K,
            ),
            src=_stacked_experts(_table.mtp_mlp, "down_proj"),
            transform=lambda t, d: _bf16_moe.gemm2_weights_from_checkpoint(
                _orient_expert_stack(t, d.hidden, d.moe_inter, "down_proj")
            ),
            layers=_table.mtp_only,
        ),
    )


class Qwen435bA3bNvfp4Weights(_table.WeightTable):
    """The NVFP4 checkpoint's table (`WEIGHTS`) at one rank's share (`dims`)."""

    WEIGHTS: tuple[W, ...] = (
        # --- the two per-layer hyper-connection gates: every trunk layer, replicated ---
        *_table.hyper_connections("", "{p}", ALL_LAYERS),
        # --- the gated GQA layers and their QSA index branch ---
        W(
            "attn_in_w",
            shape=lambda d: (d.attn_in_rows, d.hidden),
            src=_table.attn_in_sources,
            transform=_attn_in_w,
            layers=_table.attn_layers,
        ),
        *_table.attention_out_and_norms("", "{p}.self_attn", _table.attn_layers),
        *_table.index_branch("", "{p}.self_attn.indexer", _table.attn_layers),
        # --- the Gated-DeltaNet layers, at this rank's key and value heads ---
        W(
            "in_proj_w",
            shape=lambda d: (d.in_proj_rows, d.hidden),
            src=_in_proj,
            layers=_table.gdn_layers,
        ),
        *_table.GDN_GATING,
        W(
            "conv_w",
            shape=lambda d: (d.conv_dim, 1, d.conv_kernel),
            src=_conv,
            layers=_table.gdn_layers,
        ),
        *_table.GDN_OUTPUT,
        # --- MoE on every trunk layer: NVFP4 routed-expert window, bf16 router & shared expert ---
        _table.ROUTER,
        *_trunk_nvfp4_experts(),
        *_shared_expert("", _table.trunk_mlp, ALL_LAYERS),
        # --- not per-layer: the stack-final mixer, which is also the final norm ---
        *_table.mixer("fhc", f"{_table.LM}.hyper_connection_mixer", None),
        _table.EMBED,
        # --- PLE, on its one decoder layer (the n-gram table itself is declared at load) ---
        *_table.PLE_ROWS,
        W(
            "ple_tscale",
            shape=lambda d: (1,),
            src=lambda d, i: [(f"{_table.ngram_prefix(d.ple_layer)}.weight_scale", None)],
            transform=_ple_tscale,
            layers=None,
        ),
        # --- the vision tower ---
        *_table.VISION_ROWS,
        # --- the MTP draft module, at layer index num_hidden_layers, only when live ---
        *_table.MTP_FRONT,
        *_table.hyper_connections("mtp_", _table.MTP_LAYER, _table.mtp_only),
        W(
            "mtp_attn_in_w",
            shape=lambda d: (d.attn_in_rows, d.hidden),
            src=_table.mtp_attn_in_sources,
            transform=_attn_in_w,
            layers=_table.mtp_only,
        ),
        *_table.attention_out_and_norms("mtp_", f"{_table.MTP_LAYER}.self_attn", _table.mtp_only),
        *_table.index_branch("mtp_", f"{_table.MTP_LAYER}.self_attn.indexer", _table.mtp_only),
        _table.MTP_ROUTER,
        *_mtp_bf16_experts(),
        *_shared_expert("mtp_", _table.mtp_mlp, _table.mtp_only),
        *_table.mixer("mtp_fhc", f"{_table.MTP}.hyper_connection_mixer", _table.mtp_only),
    )

    RELEASE_AFTER = ("_fc1_w", "_fc1_s", "_fc2_w", "_fc2_s", "ple_table")

    def dims(self, core) -> SimpleNamespace:
        """This rank's `rank_dims` bundle; `core.vision_config` must be set before `declare`."""
        return rank_dims(
            core.model_config.pretrained_config,
            core.vision_config,
            core.model_config.mapping,
            mtp_enabled=core.model_config.spec_config is not None,
            vision_enabled=not getattr(core, "disable_mm_encoder", False),
            dtype=core.model_config.torch_dtype,
        )

    def expected_unconsumed(self, d: SimpleNamespace, keys) -> set:
        """Keys this rank leaves unread: off-window trunk experts' NVFP4 weights/scales,
        `model.visual.*` with `disable_mm_encoder`, and `mtp.*` without MTP."""
        out = set()
        start, count = _table.window(d)
        mine = range(start, start + count)
        for i in range(d.num_layers):
            base = _table.trunk_mlp(i)
            for e in range(d.num_experts):
                if e in mine:
                    continue
                for suffix in _NVFP4_EXPERT_TENSORS:
                    out.add(f"{base}.experts.{e}.{suffix}")
        if not d.vision_enabled:
            out.update(k for k in keys if k.startswith(f"{_table.VISUAL}."))
        if not d.mtp_enabled:
            out.update(k for k in keys if k.startswith(f"{_table.MTP}."))
        return out


MODEL_WEIGHTS = Qwen435bA3bNvfp4Weights()


class Nvfp4ExpertWindow(NamedTuple):
    """`fp4_block_scale_moe_renorm_routed` operands of one trunk MoE layer at this rank."""

    fc1_w: torch.Tensor
    fc1_s: torch.Tensor
    fc2_w: torch.Tensor
    fc2_s: torch.Tensor
    moe_gscale: torch.Tensor
    out1_scale: torch.Tensor
    out1_gate_scale: torch.Tensor
    out2_scale: torch.Tensor
    offset: int
    count: int


class Bf16ExpertWindow(NamedTuple):
    """`bf16_moe_runner` operands of the MTP layer's unquantized BF16 experts at this rank."""

    fc1_w: torch.Tensor
    fc2_w: torch.Tensor
    offset: int
    count: int


def mtp_expert_window(w, d: SimpleNamespace) -> Bf16ExpertWindow:
    """Routed-expert operands of the MTP module at `d.num_layers`."""
    assert d.mtp_enabled, "MTP module is not loaded"
    p = f"l{d.num_layers}_mtp_"
    start, count = _table.window(d)
    return Bf16ExpertWindow(w[f"{p}fc1_w"], w[f"{p}fc2_w"], start, count)


#: An NVFP4 tensor's global scale is `NVFP4_AMAX_TO_GLOBAL / amax`: e2m1's largest value (6) times
#: e4m3's (448), so the block scales stay inside e4m3's range.
NVFP4_AMAX_TO_GLOBAL = 448.0 * 6.0


def mtp_experts_to_nvfp4(fc1_w, fc2_w, d: SimpleNamespace, chunk: int = 32) -> tuple:
    """Quantize the MTP module's bf16 experts (this rank's window, `bf16_moe_runner` layout) to
    NVFP4 in the trunk's trtllm-gen layout (`_expert_fc1_w/_s`, `_expert_fc2_w/_s`).

    Per expert and projection (FC1's up and gate share one, as the fused FC1's alpha requires):
    the global scale `NVFP4_AMAX_TO_GLOBAL / amax`, then `fp4_quantize` (16-element blocks, e4m3
    block scales, linear order) and the trunk's pack. Returns `(fc1_w [E, 2I, H/2], fc1_s
    [E, 2I, H/16], fc2_w [E, H, I/2], fc2_s [E, H, I/16])` uint8 and the fp32 `[E]` weight global
    scales `(g1, g2)`: a weight's value is its NVFP4 reconstruction over its global scale."""
    experts = fc1_w.shape[0]
    two_i, hidden = 2 * d.moe_inter, d.hidden
    inter = d.moe_inter
    dev = fc1_w.device
    u8 = torch.uint8
    out = (
        torch.empty(experts, two_i, hidden // 2, dtype=u8, device=dev),
        torch.empty(experts, two_i, hidden // SF_VEC, dtype=u8, device=dev),
        torch.empty(experts, hidden, inter // 2, dtype=u8, device=dev),
        torch.empty(experts, hidden, inter // SF_VEC, dtype=u8, device=dev),
    )
    g1 = torch.empty(experts, dtype=torch.float32, device=dev)
    g2 = torch.empty(experts, dtype=torch.float32, device=dev)
    for e0 in range(0, experts, chunk):
        e1 = min(e0 + chunk, experts)
        # `[E, 2I, H]` gate rows first, and `[E, H, I]`: the checkpoint's orientation.
        gate_up = _bf16_moe.gate_up_from_gemm1_weights(fc1_w[e0:e1])
        down = _bf16_moe.down_from_gemm2_weights(fc2_w[e0:e1])
        g1[e0:e1] = NVFP4_AMAX_TO_GLOBAL / gate_up.float().abs().amax(dim=(1, 2)).clamp_min(1e-30)
        g2[e0:e1] = NVFP4_AMAX_TO_GLOBAL / down.float().abs().amax(dim=(1, 2)).clamp_min(1e-30)
        for j, e in enumerate(range(e0, e1)):
            gate, up = gate_up[j, :inter], gate_up[j, inter:]
            qg, sg = torch.ops.trtllm.fp4_quantize(
                gate.contiguous(), g1[e : e + 1], SF_VEC, False, False
            )
            qu, su = torch.ops.trtllm.fp4_quantize(
                up.contiguous(), g1[e : e + 1], SF_VEC, False, False
            )
            sg = sg.view(inter, hidden // SF_VEC)
            su = su.view(inter, hidden // SF_VEC)
            out[0][e] = _expert_fc1_w((qu, qg), d)
            out[1][e] = _expert_fc1_s((su, sg), d)
            q, sc = torch.ops.trtllm.fp4_quantize(
                down[j].contiguous(), g2[e : e + 1], SF_VEC, False, False
            )
            out[2][e] = _expert_fc2_w(q, d)
            out[3][e] = _expert_fc2_s(sc.view(hidden, inter // SF_VEC), d)
        del gate_up, down
    return (*out, g1, g2)


def attention_tp_size(mapping) -> int:
    """Ranks attention and K/V pool heads split over: the TP group, or 1 under attention DP."""
    return 1 if mapping.enable_attention_dp else mapping.tp_size


def _heads(total: int, ranks: int, rank: int) -> tuple[int, int]:
    """(heads on `rank`, first head); with more ranks than heads, neighbours repeat a head."""
    assert total % ranks == 0 or ranks % total == 0, (total, ranks)
    return -(-total // ranks), rank * total // ranks


def rank_dims(
    cfg, vcfg, mapping, *, mtp_enabled: bool, dtype: torch.dtype, vision_enabled: bool = True
) -> SimpleNamespace:
    """Every width the table declares at rank `mapping.rank`, and the shares behind them."""
    hidden = cfg.hidden_size
    head_dim = cfg.head_dim
    index_heads, index_kv_heads = cfg.indexer_n_heads, cfg.indexer_kv_heads

    assert mapping.tp_size == mapping.world_size, (mapping.tp_size, mapping.world_size)

    attn_tp = attention_tp_size(mapping)
    attn_rank = mapping.tp_rank if attn_tp > 1 else 0
    heads_q, q_head_start = _heads(cfg.num_attention_heads, attn_tp, attn_rank)
    heads_kv, kv_head_start = _heads(cfg.num_key_value_heads, attn_tp, attn_rank)

    state_tp = mamba_effective_tp_size(mapping)
    state_rank = mapping.tp_rank if state_tp > 1 else 0
    num_k_heads, k_head_start = _heads(cfg.linear_num_key_heads, state_tp, state_rank)
    num_v_heads, v_head_start = _heads(cfg.linear_num_value_heads, state_tp, state_rank)
    key_dim = num_k_heads * cfg.linear_key_head_dim
    value_dim = num_v_heads * cfg.linear_value_head_dim

    num_experts = cfg.num_experts
    moe_inter = cfg.moe_intermediate_size
    assert mapping.moe_tp_size * mapping.moe_ep_size == mapping.tp_size, (
        mapping.moe_tp_size,
        mapping.moe_ep_size,
        mapping.tp_size,
    )
    assert num_experts % mapping.tp_size == 0, (num_experts, mapping.tp_size)
    assert moe_inter % 128 == 0 and hidden % 128 == 0, (moe_inter, hidden)
    assert moe_inter % SF_VEC == 0 and hidden % SF_VEC == 0, (moe_inter, hidden)
    local_experts = num_experts // mapping.tp_size

    ngram_heads = cfg.heads_per_ngram * (cfg.ngram_size - 1)
    v_hidden = vcfg.hidden_size
    return SimpleNamespace(
        num_layers=cfg.num_hidden_layers,
        is_attn=[t == "full_attention" for t in cfg.layer_types],
        hidden=hidden,
        hc_count=cfg.hc_count,
        hc_lowrank=cfg.hc_lowrank,
        stream=cfg.hc_count * hidden,
        tp_rank=mapping.tp_rank,
        head_dim=head_dim,
        heads_q=heads_q,
        q_head_start=q_head_start,
        heads_kv=heads_kv,
        kv_head_start=kv_head_start,
        q_width=heads_q * head_dim,
        kv_width=heads_kv * head_dim,
        index_head_dim=cfg.indexer_head_dim,
        attn_in_rows=2 * heads_q * head_dim
        + 2 * heads_kv * head_dim
        + (index_heads + index_kv_heads + 1) * cfg.indexer_head_dim,
        num_k_heads=num_k_heads,
        k_head_start=k_head_start,
        num_v_heads=num_v_heads,
        v_head_start=v_head_start,
        head_k_dim=cfg.linear_key_head_dim,
        head_v_dim=cfg.linear_value_head_dim,
        key_dim=key_dim,
        key_dim_total=cfg.linear_num_key_heads * cfg.linear_key_head_dim,
        value_dim=value_dim,
        conv_dim=2 * key_dim + value_dim,
        in_proj_split=(2 * key_dim + value_dim, value_dim, num_v_heads, num_v_heads),
        in_proj_rows=-(-(2 * key_dim + 2 * value_dim + 2 * num_v_heads) // IN_PROJ_ROW_ALIGN)
        * IN_PROJ_ROW_ALIGN,
        conv_kernel=cfg.linear_conv_kernel_dim,
        num_experts=num_experts,
        local_experts=local_experts,
        expert_offset=local_experts * mapping.tp_rank,
        moe_inter=moe_inter,
        shared_inter=cfg.shared_expert_intermediate_size,
        vocab=cfg.vocab_size,
        ple_layer=list(cfg.ple_layer_ids)[0] - 1,
        ple_embed_dim=cfg.ple_embed_dim,
        ple_conv_kernel=cfg.ple_conv_kernel_size,
        ngram_size=cfg.ngram_size,
        ngram_heads=ngram_heads,
        ple_head_dim=cfg.ple_embed_dim // ngram_heads,
        ple_shards=cfg.split_ngram_parts,
        ngram_vocab_divisor=cfg.make_ngram_vocab_size_divisible_by,
        ple_table_dtype=PLE_TABLE_DTYPE,
        v_depth=vcfg.depth,
        v_hidden=v_hidden,
        v_inter=vcfg.intermediate_size,
        v_channels=vcfg.in_channels,
        v_tpatch=vcfg.temporal_patch_size,
        v_patch=vcfg.patch_size,
        v_pos_rows=vcfg.num_position_embeddings,
        v_merge_dim=v_hidden * vcfg.spatial_merge_size * vcfg.spatial_merge_size,
        vision_enabled=vision_enabled,
        mtp_enabled=mtp_enabled,
        dtype=dtype,
    )
