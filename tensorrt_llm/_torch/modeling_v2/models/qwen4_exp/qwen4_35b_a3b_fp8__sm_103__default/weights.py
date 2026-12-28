# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table: Qwen4-35B-A3B FP8 / sm_103 / default.

The roles this ModelCore declares, at one rank's share, and their relayouts into its kernels'
layouts; the table type, the loader and its coverage checks, and the roles both Qwen4-35B-A3B
checkpoints store as they are read are the family's (`common/weight_table.py`). Storage
is HF `[out, in]`; GEMM views, grouped-norm slices and fp32 gating params are derived in
`modeling.py` after load.

**Checkpoint.** Block FP8 (`weight_block_size: [128, 128]`, dynamic activations; the engine's
`FP8_BLOCK_SCALES`). Only the routed experts (trunk 40 x 256, MTP 256) are quantized: per
expert and unfused, e4m3 `gate_proj` / `up_proj` / `down_proj` with one fp32
`weight_scale_inv` per 128x128 block and no per-tensor scalars. Everything else is bf16,
except the PLE n-gram table (e4m3, one bf16 per-tensor `weight_scale`) and its three int64
id-space tensors. There is no `model.language_model.norm.weight`: the stack-final
hyper-connection mixer is the final norm. `mtp.*` is loaded only with a `speculative_config`.

**Shares** (`rank_dims`, from the engine's `Mapping`: tp1, tp2, tep2, dep2, tp4, tep4, dep4).
Rank `r` of `t` holds:

* attention (the attention TP group; one rank under attention DP): q heads
  `[16r / t, 16(r + 1) / t)`, i.e. their `q_proj` rows (q and output gate interleave per
  head) and `o_proj` input columns, and KV head `r * 2 // t` (split at two ranks, repeated at
  four, as `duplicate_kv_weight` and the K/V pool do). The QSA indexer and q/k norms are
  replicated;
* Gated-DeltaNet (`mamba_effective_tp_size`, as the recurrent pools): key heads
  `[16r / t, 16(r + 1) / t)` and value heads `[32r / t, 32(r + 1) / t)`;
* routed experts, trunk and draft: experts `[256r / t, 256(r + 1) / t)` over the whole TP
  group, each at its whole 512-row intermediate; the cut ignores `moe_tp_size` /
  `moe_ep_size`. An off-window slot adds nothing, so the windows' partial outputs sum to the
  layer's;
* with the block-major decode copy (`rank_dims(moe_tpb=True)`, tp4 and tep4,
  `modeling.moe_tpb_enabled`), also one 128-row intermediate block of every expert, plus this
  rank's slice of the shared expert (`_block_experts`, `_block_shared`).

The MTP layer is cut like a trunk attention layer. Everything else is replicated; `lm_head`
is the shell's (vocab-parallel under attention TP, whole under attention DP and at tp1).
"""

from types import SimpleNamespace
from typing import NamedTuple

import torch

from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size

from ..common import weight_table as _table
from ..common.weight_table import ALL_LAYERS, W

#: FP8 block edge: 128x128 expert weight-scale blocks, 1x128 activation quantization.
FP8_BLOCK = 128

#: The n-gram table is kept as stored (per-tensor FP8); the gather dequantizes the rows it reads.
PLE_TABLE_DTYPE = torch.float8_e4m3fn

#: Expert block-scale dtype the runner takes, the dtype the checkpoint stores.
EXPERT_SCALE_DTYPE = torch.float32

#: Rows after the shared expert's gate|up rows in its fused operand: the per-token gate's
#: one row, then zeros, so the GEMM's output row stays a whole number of 16-byte vectors.
SH_GATE_ROWS = 8

#: `in_proj_w` rows are padded to a multiple of this (`d.in_proj_rows`): FlashInfer's low-M warp
#: split-K GEMM needs 16 | N. The checkpoint fills `sum(d.in_proj_split)` rows; the core zeroes
#: the rest after load.
IN_PROJ_ROW_ALIGN = 16

f8, i64 = torch.float8_e4m3fn, torch.int64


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


def _expert_fc1_w(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    """(up, gate) e4m3 codes -> one expert's FC1 operand `[up ; gate]`, plain row-major."""
    up, gate = t
    return torch.cat([up, gate], dim=0).contiguous()


def _expert_fc1_s(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    """(up, gate) block scales -> one expert's `[up ; gate]` FC1 scales in fp32."""
    up, gate = t
    return torch.cat([up, gate], dim=0).to(EXPERT_SCALE_DTYPE).contiguous()


def _expert_fc2_s(t: torch.Tensor, d) -> torch.Tensor:
    """`down_proj` block scales -> fp32; FC2's e4m3 codes are used as stored."""
    return t.to(EXPERT_SCALE_DTYPE).contiguous()


# --- the block-major decode copy (`rank_dims(moe_tpb=True)`) ---


def tpb_blocks(d) -> list[tuple[int, int]]:
    """(expert, intermediate block) of the blocks this rank's block-major copy holds, in the
    kernel's order (`moe_tpb_decode.block_ids`): block (rank - e) % 4 of every expert e, the
    four 128-row blocks of an expert dealt over the four ranks."""
    assert d.moe_inter == 4 * FP8_BLOCK, d.moe_inter
    return [(e, (d.tp_rank - e) % 4) for e in range(d.num_experts)]


def _tpb_experts(prefix, suffixes, cut):
    """One source per block of `tpb_blocks(d)`, at its block index, read through `cut(b)`."""

    def build(d, i):
        base = prefix(i)
        out = []
        for j, (e, b) in enumerate(tpb_blocks(d)):
            keys = tuple(f"{base}.experts.{e}.{s}" for s in suffixes)
            c = cut(b)
            out.append((keys, (j,), (c,) * len(keys)) if len(keys) > 1 else (keys[0], (j,), c))
        return out

    return build


def _tpb_fc1_w(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    up, gate = t
    return torch.cat([up, gate], dim=0).contiguous()


def _tpb_fc1_s(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    """(up, gate) block-scale rows of one block -> `[2, hidden / 128]` fp32."""
    up, gate = t
    return torch.cat([up, gate], dim=0).to(EXPERT_SCALE_DTYPE).contiguous()


def _tpb_fc2_s(t: torch.Tensor, d) -> torch.Tensor:
    """down_proj's block-scale column of one block -> `[hidden / 128]` fp32."""
    return t.reshape(-1).to(EXPERT_SCALE_DTYPE).contiguous()


def _tpb_sh_gu(t: tuple[torch.Tensor, ...], d) -> torch.Tensor:
    """(gate, up) rows of one 32-column shared-expert item -> `[64, hidden]`.

    8 groups of 4 columns, each `[gate 4 ; up 4]` (`moe_tpb_decode.SharedBlocks`).
    """
    gate, up = t
    return (
        torch.stack([gate.reshape(8, 4, -1), up.reshape(8, 4, -1)], dim=1)
        .reshape(64, -1)
        .contiguous()
    )


def _tpb_layers(layers):
    """`layers` when the block-major copy is on (`d.moe_tpb`), else none."""

    def pick(d):
        if not d.moe_tpb:
            return []
        return range(d.num_layers) if layers is ALL_LAYERS else list(layers(d))

    return pick


def _block_shared(tag, prefix, layers):
    """This rank's TP slice of a MoE layer's bf16 shared expert (`moe_tpb_decode.SharedBlocks`).

    Columns `[rank * w, (rank + 1) * w)` (w = shared_inter / 4) in w / 32 items of 32 (four):
    gate / up rows interleaved by 4 (`tpb_sh_gu [items, 64, hidden]`) and down_proj columns
    (`tpb_sh_dn [items, hidden, 32]`).
    """
    cols = 32

    def items(d):
        return d.shared_inter // 4 // cols

    def lo(d, sb):
        return d.tp_rank * (d.shared_inter // 4) + cols * sb

    return (
        W(
            f"{tag}tpb_sh_gu",
            shape=lambda d: (items(d), 64, d.hidden),
            src=lambda d, i: [
                (
                    (
                        f"{prefix(i)}.shared_expert.gate_proj.weight",
                        f"{prefix(i)}.shared_expert.up_proj.weight",
                    ),
                    (sb,),
                    ((slice(lo(d, sb), lo(d, sb) + cols),), (slice(lo(d, sb), lo(d, sb) + cols),)),
                )
                for sb in range(items(d))
            ],
            transform=_tpb_sh_gu,
            layers=_tpb_layers(layers),
        ),
        W(
            f"{tag}tpb_sh_dn",
            shape=lambda d: (items(d), d.hidden, cols),
            src=lambda d, i: [
                (
                    f"{prefix(i)}.shared_expert.down_proj.weight",
                    (sb,),
                    (slice(None), slice(lo(d, sb), lo(d, sb) + cols)),
                )
                for sb in range(items(d))
            ],
            layers=_tpb_layers(layers),
        ),
    )


def _block_experts(tag, prefix, layers):
    """One MoE layer's routed experts block-major, one entry per `tpb_blocks(d)`."""
    rows = lambda b: (slice(FP8_BLOCK * b, FP8_BLOCK * (b + 1)),)  # noqa: E731
    srow = lambda b: (slice(b, b + 1),)  # noqa: E731
    cols = lambda b: (slice(None), slice(FP8_BLOCK * b, FP8_BLOCK * (b + 1)))  # noqa: E731
    scol = lambda b: (slice(None), slice(b, b + 1))  # noqa: E731
    n = lambda d: len(tpb_blocks(d))  # noqa: E731
    return (
        W(
            f"{tag}tpb_w1",
            shape=lambda d: (n(d), 2 * FP8_BLOCK, d.hidden),
            dtype=f8,
            src=_tpb_experts(prefix, ("up_proj.weight", "gate_proj.weight"), rows),
            transform=_tpb_fc1_w,
            layers=_tpb_layers(layers),
        ),
        W(
            f"{tag}tpb_s1",
            shape=lambda d: (n(d), 2, d.hidden // FP8_BLOCK),
            dtype=EXPERT_SCALE_DTYPE,
            src=_tpb_experts(
                prefix, ("up_proj.weight_scale_inv", "gate_proj.weight_scale_inv"), srow
            ),
            transform=_tpb_fc1_s,
            layers=_tpb_layers(layers),
        ),
        W(
            f"{tag}tpb_w2",
            shape=lambda d: (n(d), d.hidden, FP8_BLOCK),
            dtype=f8,
            src=_tpb_experts(prefix, ("down_proj.weight",), cols),
            layers=_tpb_layers(layers),
        ),
        W(
            f"{tag}tpb_s2",
            shape=lambda d: (n(d), d.hidden // FP8_BLOCK),
            dtype=EXPERT_SCALE_DTYPE,
            src=_tpb_experts(prefix, ("down_proj.weight_scale_inv",), scol),
            transform=_tpb_fc2_s,
            layers=_tpb_layers(layers),
        ),
    )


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


def _experts(prefix, *suffixes):
    """One source per expert of this rank's window, at its local index."""

    def build(d, i):
        start, count = _table.window(d)
        base = prefix(i)
        out = []
        for local in range(count):
            keys = tuple(f"{base}.experts.{start + local}.{s}" for s in suffixes)
            out.append((keys if len(keys) > 1 else keys[0], (local,)))
        return out

    return build


def _routed_experts(tag, prefix, layers):
    """One MoE layer's routed experts at this rank's window, as `fp8_block_scale_moe_runner`
    takes them.

    Plain row-major e4m3 (no shuffle, swizzle or padding) with one fp32 scale per 128x128
    block; whole experts only, no cut reaches the intermediate.
    """
    return (
        W(
            f"{tag}fc1_w",
            shape=lambda d: (d.local_experts, 2 * d.moe_inter, d.hidden),
            dtype=f8,
            src=_experts(prefix, "up_proj.weight", "gate_proj.weight"),
            transform=_expert_fc1_w,
            layers=layers,
        ),
        W(
            f"{tag}fc1_s",
            shape=lambda d: (
                d.local_experts,
                (2 * d.moe_inter) // FP8_BLOCK,
                d.hidden // FP8_BLOCK,
            ),
            dtype=EXPERT_SCALE_DTYPE,
            src=_experts(prefix, "up_proj.weight_scale_inv", "gate_proj.weight_scale_inv"),
            transform=_expert_fc1_s,
            layers=layers,
        ),
        W(
            f"{tag}fc2_w",
            shape=lambda d: (d.local_experts, d.hidden, d.moe_inter),
            dtype=f8,
            src=_experts(prefix, "down_proj.weight"),
            layers=layers,
        ),
        W(
            f"{tag}fc2_s",
            shape=lambda d: (d.local_experts, d.hidden // FP8_BLOCK, d.moe_inter // FP8_BLOCK),
            dtype=EXPERT_SCALE_DTYPE,
            src=_experts(prefix, "down_proj.weight_scale_inv"),
            transform=_expert_fc2_s,
            layers=layers,
        ),
    )


#: One routed expert's checkpoint tensors, left unread by a rank outside its window.
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_EXPERT_TENSORS = tuple(f"{p}.{s}" for p in _PROJECTIONS for s in ("weight", "weight_scale_inv"))


class Qwen435bA3bFp8Weights(_table.WeightTable):
    """The FP8 checkpoint's table (`WEIGHTS`) at one rank's share (`dims`)."""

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
        # Stored `[conv_dim, 1, width]`; the core takes the `[conv_dim, width]` view after load.
        W(
            "conv_w",
            shape=lambda d: (d.conv_dim, 1, d.conv_kernel),
            src=_conv,
            layers=_table.gdn_layers,
        ),
        *_table.GDN_OUTPUT,
        # --- MoE on every layer: routed-expert window, replicated router and shared expert ---
        _table.ROUTER,
        *_routed_experts("", _table.trunk_mlp, ALL_LAYERS),
        *_block_experts("", _table.trunk_mlp, ALL_LAYERS),
        *_block_shared("", _table.trunk_mlp, ALL_LAYERS),
        *_shared_expert("", _table.trunk_mlp, ALL_LAYERS),
        # --- not per-layer: the stack-final mixer, which is also the final norm ---
        *_table.mixer("fhc", f"{_table.LM}.hyper_connection_mixer", None),
        _table.EMBED,
        # --- PLE, on its one decoder layer (the n-gram table itself is declared at load) ---
        *_table.PLE_ROWS,
        # The table's scale is on `ngram_embedding` with the shards, not on `ple_embedding`.
        W(
            "ple_tscale",
            shape=lambda d: (1,),
            src=lambda d, i: [(f"{_table.ngram_prefix(d.ple_layer)}.weight_scale", None)],
            layers=None,
        ),
        # --- the vision tower ---
        *_table.VISION_ROWS,
        # --- the MTP draft module, at layer index num_hidden_layers, only when live ---
        # A trunk full-attention layer plus a two-branch front end; keys carry no `{p}`.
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
        *_routed_experts("mtp_", _table.mtp_mlp, _table.mtp_only),
        *_block_experts("mtp_", _table.mtp_mlp, _table.mtp_only),
        *_block_shared("mtp_", _table.mtp_mlp, _table.mtp_only),
        *_shared_expert("mtp_", _table.mtp_mlp, _table.mtp_only),
        # The module's own stack-final mixer, which is its `shared_head`.
        *_table.mixer("mtp_fhc", f"{_table.MTP}.hyper_connection_mixer", _table.mtp_only),
    )

    RELEASE_AFTER = ("_fc1_w", "_fc1_s", "_fc2_w", "_fc2_s", "ple_table")

    def dims(self, core) -> SimpleNamespace:
        """This rank's `rank_dims` bundle; `core.vision_config` and `core.moe_tpb` must be set
        before `declare`."""
        return rank_dims(
            core.model_config.pretrained_config,
            core.vision_config,
            core.model_config.mapping,
            mtp_enabled=core.model_config.spec_config is not None,
            vision_enabled=not getattr(core, "disable_mm_encoder", False),
            dtype=core.model_config.torch_dtype,
            moe_tpb=core.moe_tpb,
        )

    def expected_unconsumed(self, d: SimpleNamespace, keys) -> set:
        """Keys this rank leaves unread: off-window experts (none with the block-major copy,
        which reads a block of every expert), `model.visual.*` with `disable_mm_encoder`, and
        `mtp.*` without MTP."""
        start, count = _table.window(d)
        off_window = (
            [] if d.moe_tpb else [e for e in range(d.num_experts) if not start <= e < start + count]
        )
        out = {
            f"{_table.trunk_mlp(i)}.experts.{e}.{t}"
            for i in range(d.num_layers)
            for e in off_window
            for t in _EXPERT_TENSORS
        }
        if not d.vision_enabled:
            out.update(k for k in keys if k.startswith(f"{_table.VISUAL}."))
        if not d.mtp_enabled:
            return out | {k for k in keys if k.startswith(f"{_table.MTP}.")}
        out.update(
            f"{_table.mtp_mlp(None)}.experts.{e}.{t}" for e in off_window for t in _EXPERT_TENSORS
        )
        return out


MODEL_WEIGHTS = Qwen435bA3bFp8Weights()


class ExpertWindow(NamedTuple):
    """`fp8_block_scale_moe_runner` operands of one MoE layer at this rank's window.

    `offset` / `count` are `local_expert_offset` / `local_num_experts`.
    """

    fc1_w: torch.Tensor  # [count, 2 * moe_inter, hidden] e4m3, rows `[up ; gate]`
    fc1_s: torch.Tensor  # [count, 2 * moe_inter / 128, hidden / 128] fp32
    fc2_w: torch.Tensor  # [count, hidden, moe_inter] e4m3
    fc2_s: torch.Tensor  # [count, hidden / 128, moe_inter / 128] fp32
    offset: int
    count: int
    #: the layer's block-major copy (`rank_dims(moe_tpb=True)`), or None
    blocks: "BlockWindow | None" = None


class BlockWindow(NamedTuple):
    """One MoE layer's block-major routed experts and shared-expert slice at this rank."""

    w1: torch.Tensor  # [256, 256, hidden] e4m3, a block's rows `[up ; gate]` (`tpb_blocks`)
    s1: torch.Tensor  # [256, 2, hidden / 128] fp32
    w2: torch.Tensor  # [256, hidden, 128] e4m3
    s2: torch.Tensor  # [256, hidden / 128] fp32
    rank: int
    sh_gu: torch.Tensor  # [4, 64, hidden] bf16: the slice's gate / up items
    sh_gl: torch.Tensor  # [hidden] bf16: the gate-logit row
    sh_dn: torch.Tensor  # [4, hidden, 32] bf16: the slice's down items


def _block_window(w, d: SimpleNamespace, layer: int) -> BlockWindow | None:
    if not d.moe_tpb:
        return None
    p = f"l{layer}_mtp_" if layer == d.num_layers else f"l{layer}_"
    return BlockWindow(
        w[f"{p}tpb_w1"],
        w[f"{p}tpb_s1"],
        w[f"{p}tpb_w2"],
        w[f"{p}tpb_s2"],
        d.tp_rank,
        w[f"{p}tpb_sh_gu"],
        w[f"{p}sh_gu"][2 * d.shared_inter],
        w[f"{p}tpb_sh_dn"],
    )


def expert_window(w, d: SimpleNamespace, layer: int) -> ExpertWindow:
    """Routed-expert operands of decoder layer `layer`, or of the MTP module at `d.num_layers`."""
    assert 0 <= layer < d.num_layers or (layer == d.num_layers and d.mtp_enabled), (
        f"layer {layer}: the trunk has {d.num_layers} MoE layers"
        f"{' and the MTP module is not loaded' if layer == d.num_layers else ''}"
    )
    p = f"l{layer}_mtp_" if layer == d.num_layers else f"l{layer}_"
    start, count = _table.window(d)
    return ExpertWindow(
        w[f"{p}fc1_w"],
        w[f"{p}fc1_s"],
        w[f"{p}fc2_w"],
        w[f"{p}fc2_s"],
        start,
        count,
        _block_window(w, d, layer),
    )


def attention_tp_size(mapping) -> int:
    """Ranks attention and K/V pool heads split over: the TP group, or 1 under attention DP."""
    return 1 if mapping.enable_attention_dp else mapping.tp_size


def _heads(total: int, ranks: int, rank: int) -> tuple[int, int]:
    """(heads on `rank`, first head); with more ranks than heads, neighbours repeat a head."""
    assert total % ranks == 0 or ranks % total == 0, (total, ranks)
    return -(-total // ranks), rank * total // ranks


def rank_dims(
    cfg,
    vcfg,
    mapping,
    *,
    mtp_enabled: bool,
    dtype: torch.dtype,
    moe_tpb: bool,
    vision_enabled: bool = True,
) -> SimpleNamespace:
    """Every width the table declares at rank `mapping.rank`, and the shares behind them.

    `moe_tpb`: whether this deployment holds the block-major decode copy
    (`modeling.moe_tpb_enabled`, fixed at load)."""
    hidden = cfg.hidden_size
    head_dim = cfg.head_dim
    index_heads, index_kv_heads = cfg.indexer_n_heads, cfg.indexer_kv_heads

    # Every member spans its whole world in one TP group (routing admits no other).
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

    # Routed experts: whole-expert windows over the TP group, whatever the MoE TP / EP split.
    num_experts = cfg.num_experts
    moe_inter = cfg.moe_intermediate_size
    assert mapping.moe_tp_size * mapping.moe_ep_size == mapping.tp_size, (
        mapping.moe_tp_size,
        mapping.moe_ep_size,
        mapping.tp_size,
    )
    assert num_experts % mapping.tp_size == 0, (num_experts, mapping.tp_size)
    assert moe_inter % FP8_BLOCK == 0 and hidden % FP8_BLOCK == 0, (moe_inter, hidden)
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
        # --- attention, at this rank's heads ---
        head_dim=head_dim,
        heads_q=heads_q,
        q_head_start=q_head_start,
        heads_kv=heads_kv,
        kv_head_start=kv_head_start,
        q_width=heads_q * head_dim,
        kv_width=heads_kv * head_dim,
        index_head_dim=cfg.indexer_head_dim,
        # [q | k | v | gate | index q, k | pad of one index head]
        attn_in_rows=2 * heads_q * head_dim
        + 2 * heads_kv * head_dim
        + (index_heads + index_kv_heads + 1) * cfg.indexer_head_dim,
        # --- Gated-DeltaNet, at this rank's key and value heads ---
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
        # --- MoE: window `[expert_offset, expert_offset + local_experts)`, whole `moe_inter` ---
        num_experts=num_experts,
        local_experts=local_experts,
        expert_offset=local_experts * mapping.tp_rank,
        moe_tpb=moe_tpb,
        moe_inter=moe_inter,
        shared_inter=cfg.shared_expert_intermediate_size,
        vocab=cfg.vocab_size,
        ple_layer=list(cfg.ple_layer_ids)[0] - 1,  # one-based in the config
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
