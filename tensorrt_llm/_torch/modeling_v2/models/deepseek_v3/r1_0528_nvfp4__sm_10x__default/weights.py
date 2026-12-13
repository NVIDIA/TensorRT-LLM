# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight manifest and loader: deepseek-r1-0528-nvfp4 / sm_10x / default.

Every weight role of the checkpoint, declared at this rank's share. Every share
is computed once, in `dims`, from the engine's `Mapping`:

* **Attention heads** are split over the attention TP group, which is the
  whole TP group without attention DP and a group of one with it. A rank
  holds its heads' rows of `q_b_proj` and `kv_b_proj` and the matching input
  columns of `o_proj`, as the built-in MLA's column- and row-parallel Linears
  do. `q_a_proj` and `kv_a_proj_with_mqa` are replicated: their outputs are
  the per-token latents every head reads, and the latent KV cache is the same
  on every rank.

* **The dense MLPs** (layers 0-2) **and the shared expert** are split over the
  same group along their intermediate: a rank holds a slice of the gate and up
  rows and the matching down columns, and its output is a partial sum.

* **Experts** sit in slots, split evenly over the MoE EP group: a rank holds
  `local_slots` slots from global slot `slot_offset` on, and `slots[i]` names
  the expert each of them holds at layer `i`. Without EPLB each expert has one
  slot and a rank's slots are the contiguous window of experts
  `[slot_offset, slot_offset + local_slots)`; under EPLB
  (`moe_config.load_balancer`) the placement is the load balancer's, and a
  hot expert can sit in several slots, on one rank or on several. Everything a
  slot holds of its expert -- the NVFP4 operands, their block scales and the
  three output scales the runner takes per slot -- is a slot weight, read from
  that expert's checkpoint tensors (`_ExpertWindow`).

* **The expert intermediate** is split over the MoE TP group, along the FC1
  output rows and the FC2 input columns. At this geometry (I=2048, one e4m3
  scale per 16 values) every split up to 8 lands on whole scale groups and
  on the kernel's 128-row alignment, so no padding is needed.

Under attention DP the attention and MLP groups are one rank, so those three
families are whole and only the experts are split.

Everything else -- embedding, norms, `q_a`/`kv_a`, router and bias, every
per-tensor NVFP4 scalar -- is replicated. lm_head is the shell's:
vocab-parallel under TP, whole under attention DP; `load` reads the rows the
shell built.

**A rank reads only its share.** Each split weight carries a `cut`: the rows
or columns of the checkpoint tensor this rank holds, applied to the lazy
safetensors entry at read time, so the bytes of every other rank's share are
never read. Materializing whole tensors and cutting after is what a 4-rank
tray cannot afford here: under moe_tp every rank would read all 256 experts
at full width, and under attention TP the whole dense MLP, shared expert and
attention projections, several times the rank's share of host memory.

After the cut, the transforms are the kernels' relayouts (`kv_b_proj` row
regroup, swizzled dense scales, the expert interleave / shuffle / swizzle),
run on the rank's share. At world size 1 the cut is the whole tensor, so a
rank's operands are the single-rank relayout of its slice. The order is not
free: the swizzle and the shuffle permute within blocks of rows, so cutting
after them would cut through blocks.

**The MTP module** is layer `num_hidden_layers` of the same checkpoint and of
the same KV pool, loaded only under a `speculative_config`. Its attention
block, norms, router and bias are a trunk layer's rows one layer further
along, cut the same way. What it has of its own is replicated -- `enorm`,
`hnorm`, `eh_proj` and `shared_head.norm` -- or bf16 where the trunk is
NVFP4: `hf_quant_config.json` excludes `model.layers.61*` from quantization,
so its shared expert is split over the attention TP group like the trunk's
and its routed experts are cut by moe_ep and moe_tp like the trunk's, but
need none of the interleave / shuffle / swizzle. They land in `fused_moe`'s
layout: `[E, 2I, H]` with the **up** rows first, `[E, H, I]` for FC2. Its
`embed_tokens` and `shared_head.head` are bitwise copies of the trunk's
embedding and `lm_head`, which the draft model reads instead.

**Under online EPLB** the load balancer moves experts between slots while the
engine serves, copying them from host memory. `load` therefore also reads this
rank's share of every MoE layer's experts (`EplbLayer.host_experts`) through the
same cuts and transforms as a slot, and hands them to the balancer
(`EplbLayer.share_experts`), one layer at a time.

Loading contract: `load(model, weights)` consumes the engine-provided
checkpoint dict, fills every declared parameter exactly once, and asserts
bidirectional coverage -- every target parameter written, and every checkpoint
key either consumed (a key read through a cut is consumed) or in the two
predicted non-load sets (the experts none of this rank's slots holds or, under
online EPLB, keeps a host copy of, and what the MTP layer leaves: all of it
without MTP, its two aliased keys with it).
"""

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator

import torch
import torch.nn as nn

from tensorrt_llm._torch.attention.core.mla import (
    MlaAttentionWeights,
    bind_mla_attention_weights,
    pack_mla_kv_b_proj,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import eplb_mode, eplb_slots
from tensorrt_llm._torch.modeling_v2.weight_layout.attention.mla import (
    assert_mla_attention_weights_match_layout,
    build_mla_attention_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.attention.spec import MlaWeightLayout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutlass import (
    assert_cutlass_unquantized_weights_match_layout,
    build_cutlass_unquantized_launch_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.gated_mlp import (
    assert_nvfp4_gated_mlp_weights_match_layout,
    assert_unquantized_gated_mlp_weights_match_layout,
    build_nvfp4_gated_mlp_layout,
    build_unquantized_gated_mlp_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import MoEWeightLayout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.trtllm_gen import (
    assert_trtllm_gen_nvfp4_weights_match_layout,
    build_trtllm_gen_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.cutlass.unquantized import (
    CutlassUnquantizedMoEWeights,
    pack_cutlass_unquantized_fc1_weight,
    validate_cutlass_unquantized_packed_layout,
)
from tensorrt_llm._torch.moe.core.gated_mlp import (
    Nvfp4GatedMlpWeights,
    UnquantizedGatedMlpWeights,
    bind_unquantized_gated_mlp_weights,
    pack_nvfp4_gated_mlp_fc1_scale,
    pack_nvfp4_gated_mlp_fc1_weight,
    pack_nvfp4_gated_mlp_fc2_scale,
    pack_unquantized_gated_mlp_fc1_weight,
    validate_nvfp4_gated_mlp_packed_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import (
    TrtllmGenNvfp4Weights,
    pack_trtllm_gen_nvfp4_fc1_scale,
    pack_trtllm_gen_nvfp4_fc1_weight,
    pack_trtllm_gen_nvfp4_fc2_scale,
    pack_trtllm_gen_nvfp4_fc2_weight,
    validate_trtllm_gen_nvfp4_packed_layout,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen

#: `layers=ALL_LAYERS` is the common case and the default. A sentinel rather
#: than a lambda so the table reads as data, and rather than `True` so the
#: field has one type of answer: which layers.
ALL_LAYERS = object()

#: An index into a checkpoint tensor: a tuple of slices, one per leading axis.
Cut = tuple[slice, ...]


@dataclass(frozen=True)
class W:
    """One weight role: what it is, where its bytes come from, what happens on the way.

    `shape` takes the dimension bundle and returns the declared shape -- this
    rank's share, every width derived from the config and the mapping.

    `src` says where the bytes come from, in one of two forms:

    * a checkpoint key template, for a weight that is not per-layer;
    * a callable `(d, i) -> [(key, index), ...]`, taking the dimension bundle
      and the layer index. A `key` may itself be a tuple, meaning the
      transform is handed those tensors together.

    `layers` says which layers carry this weight: `ALL_LAYERS` for every one,
    `None` for a weight that is not per-layer at all, or a callable
    `d -> iterable[int]` when only some layers have it.

    `cut` takes the dimension bundle and returns this rank's rows or columns of
    each checkpoint tensor, read from the lazy entry so nothing else is read;
    the same cut applies to every key of a multi-key row. `None` reads the
    tensor whole.

    `transform` runs on the cut tensor(s) before the copy, on the destination's
    device: the kernels' relayouts, with no slicing of their own. `None` means
    the cut is already the declared shape.
    """

    name: str
    shape: Callable[[Any], tuple[int, ...]]
    src: str | Callable
    dtype: torch.dtype | None = None
    cut: Callable[[Any], Cut] | None = None
    transform: Callable | None = None
    layers: object | None = ALL_LAYERS

    def layer_indices(self, d: SimpleNamespace) -> list[int] | None:
        """The layers this weight exists on, or None if it is not per-layer."""
        if self.layers is None:
            return None
        if self.layers is ALL_LAYERS:
            return list(range(d.num_layers))
        return list(self.layers(d))

    def sources(self, d: SimpleNamespace, i: int | None) -> list[tuple[Any, Any]]:
        """`[(checkpoint key or key tuple, index into the param | None), ...]`."""
        if callable(self.src):
            return list(self.src(d, i))
        return [(self.src, None)]


SF_BLOCK = 16  # NVFP4: one e4m3 scale per 16 elements along K

# Every per-rank NVFP4 width is a multiple of this: the 128-row tile of the
# swizzled scale layout, which also covers the 32-row expert shuffle and the
# 4-column scale tile (128 / 16 = 8).
_ROW_ALIGN = 128


# --- cuts: this rank's block of rows or columns, read from the lazy entry ---


def _rows(block: Callable[[Any], tuple[int, int]]) -> Callable[[Any], Cut]:
    """Rows `[rank * span, (rank + 1) * span)`, with `block(d) -> (rank, span)`."""

    def cut(d) -> Cut:
        rank, span = block(d)
        return (slice(rank * span, (rank + 1) * span),)

    return cut


def _cols(block: Callable[[Any], tuple[int, int]]) -> Callable[[Any], Cut]:
    """Columns `[rank * span, (rank + 1) * span)`, every row."""

    def cut(d) -> Cut:
        rank, span = block(d)
        return (slice(None), slice(rank * span, (rank + 1) * span))

    return cut


def _read(entry, cut: Cut | None) -> torch.Tensor:
    """Realize one checkpoint entry, reading only `cut` of it.

    `entry[cut]` on a lazy safetensors slice reads those rows or columns and
    nothing else; on a plain tensor it is the same view. Uncut, `[:]` reads it
    whole -- but a 0-dim tensor (every NVFP4 per-tensor scalar and every KV
    scale) rejects that index, and no 0-dim entry has a cut."""
    if cut is None:
        return entry if getattr(entry, "ndim", 1) == 0 else entry[:]
    return entry[cut[0]] if len(cut) == 1 else entry[cut]


# The runner's three per-slot output scales. The checkpoint stores reciprocals
# (`input_scale` = 1/g_act, `weight_scale_2` = 1/g_w), so each is a product of
# them. FC1's activation scale is the shared expert's `input_scale` -- one
# quantization of the hidden states feeds every expert on every rank, so it has
# to be a single value, and the shared expert's is the max over every routed
# one -- and FC2's is the slot's expert's own. FC1's two halves dequantize with
# their own projection's `weight_scale_2`: the gate's in the gate scale, the up's
# in the scale that also requantizes for FC2.


def _out1_gate_scale(t: tuple[torch.Tensor, ...], core) -> torch.Tensor:
    """FC1's gate dequantization: (shared expert FC1 `input_scale`, expert gate
    `weight_scale_2`)."""
    isc1, ws2_1 = t
    return isc1 * ws2_1


def _out1_scale(t: tuple[torch.Tensor, ...], core) -> torch.Tensor:
    """FC1's up dequantization and FC2's requantization: (shared expert FC1 `input_scale`,
    expert up `weight_scale_2`, expert FC2 `input_scale`)."""
    isc1, ws2_1_up, isc2 = t
    return isc1 * ws2_1_up / isc2


def _out2_scale(t: tuple[torch.Tensor, ...], core) -> torch.Tensor:
    """FC2's dequantization: (expert FC2 `input_scale`, expert down `weight_scale_2`)."""
    isc2, ws2_2 = t
    return isc2 * ws2_2


# --- the shares, as (rank, span) in checkpoint rows or columns ---


def _q_b_block(d):
    """Each head's `qk` rows are contiguous, so a rank's heads are one block."""
    return d.attn_tp_rank, d.heads * d.qk_dim


def _kv_b_block(d):
    """Per-head `[k_nope | v]` rows, so a rank's heads are one block."""
    return d.attn_tp_rank, d.heads * (d.nope + d.v_dim)


def _o_block(d):
    """The input columns of this rank's heads (row-parallel)."""
    return d.attn_tp_rank, d.heads * d.v_dim


def _expert_rows(d):
    """FC1 output rows of this rank's moe_tp slice, the same for up and gate."""
    return d.moe_tp_rank, d.moe_inter


def _expert_cols_w(d):
    """FC2 input columns of this rank's moe_tp slice, two values per byte."""
    return d.moe_tp_rank, d.moe_inter // 2


def _expert_cols_s(d):
    """FC2 scale columns of this rank's moe_tp slice, one per 16 values."""
    return d.moe_tp_rank, d.moe_inter // SF_BLOCK


def _expert_cols_bf16(d):
    """FC2 input columns of this rank's moe_tp slice, one value per element (the
    MTP layer's bf16 experts)."""
    return d.moe_tp_rank, d.moe_inter


def _shared_rows(d):
    """Gate and up rows of this rank's slice of a shared expert's intermediate."""
    return d.mlp_tp_rank, d.shared_inter


def _shared_cols(d):
    """Down input columns of the same slice, one value per element (bf16)."""
    return d.mlp_tp_rank, d.shared_inter


def _attn_layers(d):
    """Every trunk layer, plus the MTP module when it is live.

    The MTP module is layer `num_hidden_layers` of the same checkpoint and of the
    same KV pool, and its attention block and norms are a trunk layer's exactly --
    same shape, same key template, same cut and transform. They are those weights,
    one layer further along, not a second family that happens to look alike.
    """
    return range(d.num_layers + (1 if d.mtp_enabled else 0))


def _router_layers(d):
    """Layers with a router: the trunk's MoE layers, plus MTP when live."""
    return range(d.dense_layers, d.num_layers + (1 if d.mtp_enabled else 0))


def _moe_layers(d):
    """Trunk layers with NVFP4 routed experts and an NVFP4 shared expert. MTP is
    excluded: its experts are bf16, so they are different weights rather than
    these at another layer."""
    return range(d.dense_layers, d.num_layers)


def _mtp_only(d):
    """The MTP module alone, and nothing at all when it is not live."""
    return [d.num_layers] if d.mtp_enabled else []


def _dense_mlp_layers(d):
    """The leading dense layers, whose MLP is the checkpoint's own `mlp`."""
    return range(d.dense_layers)


def _one(template):
    """A single checkpoint key, no index into the destination."""
    return lambda d, i, t=template: [(t.format(i=i), None)]


def _scalar(template):
    """A per-tensor scalar, written to element 0 of a one-element parameter."""
    return lambda d, i, t=template: [(t.format(i=i), (0,))]


def _pair(a, b):
    """Two checkpoint tensors handed to the transform together."""
    return lambda d, i, x=a, y=b: [((x.format(i=i), y.format(i=i)), None)]


@dataclass(frozen=True)
class _ExpertWindow:
    """The source of a slot weight: one source per slot of this rank, each the checkpoint
    tensor(s) of the expert the slot holds.

    Slot `local` of layer `i` holds expert `d.slots[i].slot_experts[local]`. The
    checkpoint key depends on the rank and, under EPLB, on the layer, which is
    why the source is computed rather than templated. `keys(i, expert)` is the
    key, or key tuple, of any expert, which is also how `load` reads the host
    copies online EPLB keeps of the experts in `EplbLayer.host_experts`.
    """

    keys: Callable[[int, int], str | tuple[str, ...]]

    def __call__(
        self, d: SimpleNamespace, i: int
    ) -> list[tuple[str | tuple[str, ...], tuple[int]]]:
        return [
            (self.keys(i, expert), (local,)) for local, expert in enumerate(d.slots[i].slot_experts)
        ]


def _expert_key(i: int, expert: int, suffix: str) -> str:
    """Routed expert `expert`'s `suffix` tensor of layer `i` in the checkpoint."""
    return f"model.layers.{i}.mlp.experts.{expert}.{suffix}"


def _expert_window(*suffixes) -> _ExpertWindow:
    """An expert's tensor, or with several suffixes its tensors in that order, handed to
    the transform together."""

    def keys(i, expert):
        if len(suffixes) == 1:
            return _expert_key(i, expert, suffixes[0])
        return tuple(_expert_key(i, expert, x) for x in suffixes)

    return _ExpertWindow(keys)


def _expert_scale(*suffixes) -> _ExpertWindow:
    """Per-tensor scalars combined into one per-slot scale: `shared_experts.<x>` names the
    layer's shared expert's scalar, `<x>` alone the slot's expert's."""

    def keys(i, expert):
        return tuple(
            f"model.layers.{i}.mlp.{x}"
            if x.startswith("shared_experts.")
            else _expert_key(i, expert, x)
            for x in suffixes
        )

    return _ExpertWindow(keys)


def _expert_scalars(suffix):
    """A per-tensor scalar replicated over the whole routing space, not windowed.

    The routed FC1 activation scale is the shared expert's `input_scale`, which
    is the max over every routed expert, so all of them are present on every rank.
    """
    return lambda d, i: [(_expert_key(i, e, suffix), (e,)) for e in range(d.num_experts)]


#: The six per-tensor NVFP4 scalars every MLP and every routed expert carries, as
#: (parameter suffix, checkpoint suffix). The checkpoint stores reciprocals.
_MLP_SCALARS = (
    ("isc1", "gate_proj.input_scale"),
    ("isc1_up", "up_proj.input_scale"),
    ("ws2_1", "gate_proj.weight_scale_2"),
    ("ws2_1_up", "up_proj.weight_scale_2"),
    ("isc2", "down_proj.input_scale"),
    ("ws2_2", "down_proj.weight_scale_2"),
)


@dataclass(frozen=True)
class MlaAttentionWeightsSpec:
    """Group an MLA attention layer's parameter declarations, kv_b regrouping, and bundle view."""

    qa_name: str = "qa"
    q_norm_name: str = "q_norm"
    qb_name: str = "qb"
    kva_name: str = "kva"
    kv_norm_name: str = "kv_norm"
    kvb_name: str = "kvb"
    o_name: str = "o"

    def entries(self) -> tuple[W, ...]:
        """Expand into the flat ``W`` entries for every MLA attention layer (trunk + MTP)."""
        return (
            W(
                self.qa_name,
                shape=lambda d: (d.q_lora, d.hidden),
                src=_one("model.layers.{i}.self_attn.q_a_proj.weight"),
                layers=_attn_layers,
            ),
            W(
                self.q_norm_name,
                shape=lambda d: (d.q_lora,),
                src=_one("model.layers.{i}.self_attn.q_a_layernorm.weight"),
                layers=_attn_layers,
            ),
            W(
                self.qb_name,
                shape=lambda d: (d.heads * d.qk_dim, d.q_lora),
                src=_one("model.layers.{i}.self_attn.q_b_proj.weight"),
                cut=_rows(_q_b_block),
                layers=_attn_layers,
            ),
            W(
                self.kva_name,
                shape=lambda d: (d.lat_dim, d.hidden),
                src=_one("model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight"),
                layers=_attn_layers,
            ),
            W(
                self.kv_norm_name,
                shape=lambda d: (d.kv_lora,),
                src=_one("model.layers.{i}.self_attn.kv_a_layernorm.weight"),
                layers=_attn_layers,
            ),
            W(
                self.kvb_name,
                shape=lambda d: (d.heads * (d.nope + d.v_dim), d.kv_lora),
                src=_one("model.layers.{i}.self_attn.kv_b_proj.weight"),
                cut=_rows(_kv_b_block),
                transform=lambda t, core: pack_mla_kv_b_proj(
                    t,
                    num_heads=core.dims.heads,
                    qk_nope_head_dim=core.dims.nope,
                    v_head_dim=core.dims.v_dim,
                    kv_lora_rank=core.dims.kv_lora,
                ),
                layers=_attn_layers,
            ),
            W(
                self.o_name,
                shape=lambda d: (d.hidden, d.heads * d.v_dim),
                src=_one("model.layers.{i}.self_attn.o_proj.weight"),
                cut=_cols(_o_block),
                layers=_attn_layers,
            ),
        )

    def build_layout(self, d: SimpleNamespace) -> MlaWeightLayout:
        """Build the post-TP ``MlaWeightLayout`` contract for rank-local MLA layers."""
        return build_mla_attention_weight_layout(
            hidden_size=d.hidden,
            num_heads=d.heads,
            q_lora_rank=d.q_lora,
            kv_lora_rank=d.kv_lora,
            qk_nope_head_dim=d.nope,
            qk_rope_head_dim=d.rope_dim,
            v_head_dim=d.v_dim,
            dtype=d.dtype,
        )

    def bind_layer(
        self,
        w: nn.ParameterDict,
        d: SimpleNamespace,
        layer_idx: int,
    ) -> MlaAttentionWeights:
        """Bind layer `layer_idx`'s MLA projections, absorption views, and layout contract."""
        attn_layout = getattr(d, "attn_layout", None)
        if attn_layout is None:
            attn_layout = self.build_layout(d)
        attn = bind_mla_attention_weights(
            q_a_proj=w[f"l{layer_idx}_{self.qa_name}"],
            q_a_layernorm=w[f"l{layer_idx}_{self.q_norm_name}"],
            q_b_proj=w[f"l{layer_idx}_{self.qb_name}"],
            kv_a_proj_with_mqa=w[f"l{layer_idx}_{self.kva_name}"],
            kv_a_layernorm=w[f"l{layer_idx}_{self.kv_norm_name}"],
            kv_b_regrouped=w[f"l{layer_idx}_{self.kvb_name}"],
            o_proj=w[f"l{layer_idx}_{self.o_name}"],
            hidden_size=d.hidden,
            num_heads=d.heads,
            q_lora_rank=d.q_lora,
            kv_lora_rank=d.kv_lora,
            qk_nope_head_dim=d.nope,
            qk_rope_head_dim=d.rope_dim,
            v_head_dim=d.v_dim,
            layout=attn_layout,
        )
        assert_mla_attention_weights_match_layout(attn, attn_layout)
        return attn


@dataclass(frozen=True)
class Nvfp4GatedMlpWeightsSpec:
    """Group an NVFP4 SwiGLU MLP / shared-expert layer's entries, packing, and bundle view."""

    key: str = "mlp"

    def entries(
        self,
        prefix: str,
        inter: Callable[[SimpleNamespace], int],
        layers: Callable[[SimpleNamespace], Iterable[int]],
    ) -> tuple[W, ...]:
        """Expand into the ten flat ``W`` entries for an NVFP4 SwiGLU MLP over ``layers``."""
        return (
            W(
                f"{self.key}_gu_w",
                shape=lambda d: (2 * inter(d), d.hidden // 2),
                dtype=torch.uint8,
                src=_pair(f"{prefix}.gate_proj.weight", f"{prefix}.up_proj.weight"),
                cut=_rows(lambda d: (d.mlp_tp_rank, inter(d))),
                transform=lambda t, core: pack_nvfp4_gated_mlp_fc1_weight(t[0], t[1]),
                layers=layers,
            ),
            W(
                f"{self.key}_gu_s",
                shape=lambda d: (2 * inter(d) * (d.hidden // SF_BLOCK),),
                dtype=torch.uint8,
                src=_pair(f"{prefix}.gate_proj.weight_scale", f"{prefix}.up_proj.weight_scale"),
                cut=_rows(lambda d: (d.mlp_tp_rank, inter(d))),
                transform=lambda t, core: pack_nvfp4_gated_mlp_fc1_scale(t[0], t[1]),
                layers=layers,
            ),
            W(
                f"{self.key}_dn_w",
                shape=lambda d: (d.hidden, inter(d) // 2),
                dtype=torch.uint8,
                src=_one(f"{prefix}.down_proj.weight"),
                cut=_cols(lambda d: (d.mlp_tp_rank, inter(d) // 2)),
                layers=layers,
            ),
            W(
                f"{self.key}_dn_s",
                shape=lambda d: (d.hidden * (inter(d) // SF_BLOCK),),
                dtype=torch.uint8,
                src=_one(f"{prefix}.down_proj.weight_scale"),
                cut=_cols(lambda d: (d.mlp_tp_rank, inter(d) // SF_BLOCK)),
                transform=lambda t, core: pack_nvfp4_gated_mlp_fc2_scale(t),
                layers=layers,
            ),
            *(
                W(
                    f"{self.key}_{n}",
                    shape=lambda d: (1,),
                    dtype=torch.float32,
                    src=_scalar(f"{prefix}.{s}"),
                    layers=layers,
                )
                for n, s in _MLP_SCALARS
            ),
        )

    def build_layout(self, *, hidden: int, inter: int) -> MoEWeightLayout:
        """Build the post-TP ``MoEWeightLayout`` contract for NVFP4 ``[gate ; up]`` MLPs."""
        return build_nvfp4_gated_mlp_layout(hidden, inter)

    def bind_layer(
        self,
        w: nn.ParameterDict,
        d: SimpleNamespace,
        layer_idx: int,
    ) -> Nvfp4GatedMlpWeights:
        """Bind layer `layer_idx`'s dense MLP or shared-expert NVFP4 bundle."""
        is_dense = layer_idx < d.dense_layers
        inter = d.dense_inter if is_dense else d.shared_inter
        mlp_layout = getattr(d, "dense_mlp_layout" if is_dense else "shared_mlp_layout", None)
        if mlp_layout is None:
            mlp_layout = self.build_layout(hidden=d.hidden, inter=inter)
        isc1 = w[f"l{layer_idx}_{self.key}_isc1"]
        isc2 = w[f"l{layer_idx}_{self.key}_isc2"]
        mlp = Nvfp4GatedMlpWeights(
            fc1_weight=w[f"l{layer_idx}_{self.key}_gu_w"],
            fc1_weight_scale=w[f"l{layer_idx}_{self.key}_gu_s"],
            fc2_weight=w[f"l{layer_idx}_{self.key}_dn_w"],
            fc2_weight_scale=w[f"l{layer_idx}_{self.key}_dn_s"],
            fc1_input_quant_scale=(1.0 / isc1).contiguous(),
            fc1_alpha=(isc1 * w[f"l{layer_idx}_{self.key}_ws2_1"]).contiguous(),
            fc2_input_quant_scale=(1.0 / isc2).contiguous(),
            fc2_alpha=(isc2 * w[f"l{layer_idx}_{self.key}_ws2_2"]).contiguous(),
            hidden_size=d.hidden,
            intermediate_size_per_partition=inter,
            layout=mlp_layout,
        )
        validate_nvfp4_gated_mlp_packed_layout(mlp)
        assert_nvfp4_gated_mlp_weights_match_layout(mlp, mlp_layout)
        return mlp


@dataclass(frozen=True)
class MtpMoEWeightsSpec:
    """Group the MTP layer's BF16 routed-expert declarations, packing, and bundle view."""

    fc1_weight_name: str = "fc1"
    fc2_weight_name: str = "fc2"

    def entries(self) -> tuple[W, ...]:
        """Expand into the flat ``W`` entries for the MTP layer's BF16 routed slots."""
        return (
            W(
                self.fc1_weight_name,
                shape=lambda d: (d.local_slots, 2 * d.moe_inter, d.hidden),
                src=_expert_window("up_proj.weight", "gate_proj.weight"),
                cut=_rows(_expert_rows),
                transform=lambda t, core: pack_cutlass_unquantized_fc1_weight(t[0], t[1]),
                layers=_mtp_only,
            ),
            W(
                self.fc2_weight_name,
                shape=lambda d: (d.local_slots, d.hidden, d.moe_inter),
                src=_expert_window("down_proj.weight"),
                cut=_cols(_expert_cols_bf16),
                layers=_mtp_only,
            ),
        )

    def build_launch_layout(
        self, *, hidden: int, moe_inter: int, dtype: torch.dtype = torch.bfloat16
    ) -> MoEWeightLayout:
        """Build the post-TP ``MoEWeightLayout`` contract for BF16 MTP routed experts."""
        return build_cutlass_unquantized_launch_layout(
            hidden,
            moe_inter,
            act_dtype=dtype,
            is_gated=True,
            with_fc1_bias=False,
            with_fc2_bias=False,
        )

    def bind_layer(
        self,
        w: nn.ParameterDict,
        d: SimpleNamespace,
        layer_idx: int,
    ) -> CutlassUnquantizedMoEWeights:
        """Bind MTP layer `layer_idx`'s BF16 routed-expert bundle and layout contract."""
        launch_layout = getattr(d, "mtp_moe_launch_layout", None)
        if launch_layout is None:
            launch_layout = self.build_launch_layout(
                hidden=d.hidden, moe_inter=d.moe_inter, dtype=d.dtype
            )
        moe = CutlassUnquantizedMoEWeights(
            fc1_weight=w[f"l{layer_idx}_{self.fc1_weight_name}"],
            fc2_weight=w[f"l{layer_idx}_{self.fc2_weight_name}"],
            hidden_size=d.hidden,
            intermediate_size_per_partition=d.moe_inter,
            dtype=d.dtype,
            layout=launch_layout,
        )
        validate_cutlass_unquantized_packed_layout(moe, is_gated=True)
        assert_cutlass_unquantized_weights_match_layout(moe, launch_layout)
        return moe


@dataclass(frozen=True)
class MtpSharedMlpWeightsSpec:
    """Group the MTP layer's BF16 shared-expert declarations, packing, and bundle view."""

    fc1_weight_name: str = "sh_gu"
    fc2_weight_name: str = "sh_dn"

    def entries(self) -> tuple[W, ...]:
        """Expand into the flat ``W`` entries for the MTP layer's BF16 shared expert."""
        return (
            W(
                self.fc1_weight_name,
                shape=lambda d: (2 * d.shared_inter, d.hidden),
                src=_pair(
                    "model.layers.{i}.mlp.shared_experts.gate_proj.weight",
                    "model.layers.{i}.mlp.shared_experts.up_proj.weight",
                ),
                cut=_rows(_shared_rows),
                transform=lambda t, core: pack_unquantized_gated_mlp_fc1_weight(t[0], t[1]),
                layers=_mtp_only,
            ),
            W(
                self.fc2_weight_name,
                shape=lambda d: (d.hidden, d.shared_inter),
                src=_one("model.layers.{i}.mlp.shared_experts.down_proj.weight"),
                cut=_cols(_shared_cols),
                layers=_mtp_only,
            ),
        )

    def build_layout(
        self, *, hidden: int, shared_inter: int, dtype: torch.dtype = torch.bfloat16
    ) -> MoEWeightLayout:
        """Build the post-TP ``MoEWeightLayout`` contract for the BF16 MTP shared expert."""
        return build_unquantized_gated_mlp_layout(hidden, shared_inter, act_dtype=dtype)

    def bind_layer(
        self,
        w: nn.ParameterDict,
        d: SimpleNamespace,
        layer_idx: int,
    ) -> UnquantizedGatedMlpWeights:
        """Bind MTP layer `layer_idx`'s BF16 shared-expert bundle and layout contract."""
        shared_layout = getattr(d, "mtp_shared_layout", None)
        if shared_layout is None:
            shared_layout = self.build_layout(
                hidden=d.hidden, shared_inter=d.shared_inter, dtype=d.dtype
            )
        shared = bind_unquantized_gated_mlp_weights(
            fc1_gate_up=w[f"l{layer_idx}_{self.fc1_weight_name}"],
            fc2_down=w[f"l{layer_idx}_{self.fc2_weight_name}"],
            hidden_size=d.hidden,
            intermediate_size_per_partition=d.shared_inter,
            layout=shared_layout,
        )
        assert_unquantized_gated_mlp_weights_match_layout(shared, shared_layout)
        return shared


@dataclass(frozen=True)
class MoEWeightsSpec:
    """Group a trunk MoE layer's slot parameter declarations, packing transforms, and bundle view.

    `entries()` expands to flat `W` rows so `ParameterDict`, streaming `load`,
    `RELEASE_AFTER`, and `slot_weights` keep their flat per-layer layout, while
    `bind_layer()` constructs and validates `TrtllmGenNvfp4Weights` from the same
    parameter names without duplicating keys or FP8 scale views across files.
    """

    fc1_weight_name: str = "fc1_w"
    fc1_scale_name: str = "fc1_s"
    fc2_weight_name: str = "fc2_w"
    fc2_scale_name: str = "fc2_s"
    out1_scale_name: str = "out1_scale"
    out1_gate_scale_name: str = "out1_gate_scale"
    out2_scale_name: str = "out2_scale"
    act_input_scale_name: str = "mlp_isc1"

    def entries(self) -> tuple[W, ...]:
        """Expand into the flat `W` entries for a trunk MoE layer's routed slots."""
        # `_expert_window` yields its tensors in the order named: up_proj (w3 / fc3),
        # then gate_proj (w1 / fc1).
        return (
            W(
                self.fc1_weight_name,
                shape=lambda d: (d.local_slots, 2 * d.moe_inter, d.hidden // 2),
                dtype=torch.uint8,
                src=_expert_window("up_proj.weight", "gate_proj.weight"),
                cut=_rows(_expert_rows),
                transform=lambda t, core: pack_trtllm_gen_nvfp4_fc1_weight(
                    up=t[0], gate=t[1], cache=getattr(core, "_load_permute_cache", None)
                ),
                layers=_moe_layers,
            ),
            W(
                self.fc1_scale_name,
                shape=lambda d: (d.local_slots, 2 * d.moe_inter, d.hidden // SF_BLOCK),
                dtype=torch.uint8,
                src=_expert_window("up_proj.weight_scale", "gate_proj.weight_scale"),
                cut=_rows(_expert_rows),
                transform=lambda t, core: pack_trtllm_gen_nvfp4_fc1_scale(
                    up=t[0], gate=t[1], cache=getattr(core, "_load_permute_cache", None)
                ),
                layers=_moe_layers,
            ),
            W(
                self.fc2_weight_name,
                shape=lambda d: (d.local_slots, d.hidden, d.moe_inter // 2),
                dtype=torch.uint8,
                src=_expert_window("down_proj.weight"),
                cut=_cols(_expert_cols_w),
                transform=lambda t, core: pack_trtllm_gen_nvfp4_fc2_weight(
                    t, cache=getattr(core, "_load_permute_cache", None)
                ),
                layers=_moe_layers,
            ),
            W(
                self.fc2_scale_name,
                shape=lambda d: (d.local_slots, d.hidden, d.moe_inter // SF_BLOCK),
                dtype=torch.uint8,
                src=_expert_window("down_proj.weight_scale"),
                cut=_cols(_expert_cols_s),
                transform=lambda t, core: pack_trtllm_gen_nvfp4_fc2_scale(
                    t, cache=getattr(core, "_load_permute_cache", None)
                ),
                layers=_moe_layers,
            ),
            W(
                self.out1_scale_name,
                shape=lambda d: (d.local_slots,),
                dtype=torch.float32,
                src=_expert_scale(
                    "shared_experts.gate_proj.input_scale",
                    "up_proj.weight_scale_2",
                    "down_proj.input_scale",
                ),
                transform=_out1_scale,
                layers=_moe_layers,
            ),
            W(
                self.out1_gate_scale_name,
                shape=lambda d: (d.local_slots,),
                dtype=torch.float32,
                src=_expert_scale(
                    "shared_experts.gate_proj.input_scale",
                    "gate_proj.weight_scale_2",
                ),
                transform=_out1_gate_scale,
                layers=_moe_layers,
            ),
            W(
                self.out2_scale_name,
                shape=lambda d: (d.local_slots,),
                dtype=torch.float32,
                src=_expert_scale("down_proj.input_scale", "down_proj.weight_scale_2"),
                transform=_out2_scale,
                layers=_moe_layers,
            ),
        )

    def build_launch_layout(self, *, hidden: int, moe_inter: int) -> MoEWeightLayout:
        """Build the post-TP ``MoEWeightLayout`` contract for trunk MoE layers."""
        return build_trtllm_gen_nvfp4_launch_layout(
            hidden,
            moe_inter,
            act_type=ActType_TrtllmGen.SwiGlu,
            with_fc1_bias=False,
            with_fc2_bias=False,
        )

    def bind_layer(
        self,
        w: nn.ParameterDict,
        d: SimpleNamespace,
        layer_idx: int,
    ) -> TrtllmGenNvfp4Weights:
        """Bind trunk MoE layer `layer_idx`'s packed operands, scales, and launch layout."""
        launch_layout = getattr(d, "moe_launch_layout", None)
        if launch_layout is None:
            launch_layout = self.build_launch_layout(hidden=d.hidden, moe_inter=d.moe_inter)
        isc1 = w[f"l{layer_idx}_{self.act_input_scale_name}"]
        # fc1_* packs the fused up (w3 / legacy fc3) and gate (w1 / legacy fc1) matrices.
        moe = TrtllmGenNvfp4Weights(
            fc1_weight=w[f"l{layer_idx}_{self.fc1_weight_name}"],
            fc1_weight_scale=w[f"l{layer_idx}_{self.fc1_scale_name}"].view(torch.float8_e4m3fn),
            fc2_weight=w[f"l{layer_idx}_{self.fc2_weight_name}"],
            fc2_weight_scale=w[f"l{layer_idx}_{self.fc2_scale_name}"].view(torch.float8_e4m3fn),
            fc1_alpha=w[f"l{layer_idx}_{self.out1_gate_scale_name}"],
            fc1_scale_c=w[f"l{layer_idx}_{self.out1_scale_name}"],
            fc2_alpha=w[f"l{layer_idx}_{self.out2_scale_name}"],
            hidden_size=d.hidden,
            intermediate_size_per_partition=d.moe_inter,
            input_quant_scale=(1.0 / isc1).contiguous(),
            layout=launch_layout,
        )
        validate_trtllm_gen_nvfp4_packed_layout(moe)
        assert_trtllm_gen_nvfp4_weights_match_layout(moe, launch_layout)
        return moe


class DeepseekV3DefaultWeights:
    """deepseek-r1-0528-nvfp4 / sm_10x / default.

    The table, and the passes over it: `declare` allocates every weight it names,
    `manifest` maps checkpoint keys onto them, `read` turns one manifest source into
    the tensor to copy, `load` fills them, and `attn_weights` / `mlp_weights` /
    `moe_weights` / `mtp_moe_weights` / `mtp_shared_weights` bind each layer's
    packed operands into typed weight bundles tagged with their layout contracts.
    `declare` and `manifest` share one "which parameters exist" decision
    (`_targets`), so they cannot disagree about a weight.
    """

    ATTN_SPEC = MlaAttentionWeightsSpec()
    MLP_SPEC = Nvfp4GatedMlpWeightsSpec()
    MOE_SPEC = MoEWeightsSpec()
    MTP_MOE_SPEC = MtpMoEWeightsSpec()
    MTP_SHARED_SPEC = MtpSharedMlpWeightsSpec()
    RELEASE_AFTER = f"_{MOE_SPEC.fc2_scale_name}"

    WEIGHTS: tuple[W, ...] = (
        # --- attention and the two layer norms: every trunk layer, and MTP ---
        W(
            "norm1",
            shape=lambda d: (d.hidden,),
            src=_one("model.layers.{i}.input_layernorm.weight"),
            layers=_attn_layers,
        ),
        *ATTN_SPEC.entries(),
        # The fp8 KV-cache scales sit under the k/v projections this MLA checkpoint does
        # not otherwise have.
        W(
            "k_scale",
            shape=lambda d: (1,),
            dtype=torch.float32,
            src=_scalar("model.layers.{i}.self_attn.k_proj.k_scale"),
            layers=_attn_layers,
        ),
        W(
            "v_scale",
            shape=lambda d: (1,),
            dtype=torch.float32,
            src=_scalar("model.layers.{i}.self_attn.v_proj.v_scale"),
            layers=_attn_layers,
        ),
        W(
            "norm2",
            shape=lambda d: (d.hidden,),
            src=_one("model.layers.{i}.post_attention_layernorm.weight"),
            layers=_attn_layers,
        ),
        # --- the NVFP4 MLP: the same parameter key over two layer families ---
        *MLP_SPEC.entries("model.layers.{i}.mlp", lambda d: d.dense_inter, _dense_mlp_layers),
        *MLP_SPEC.entries(
            "model.layers.{i}.mlp.shared_experts",
            lambda d: d.shared_inter,
            _moe_layers,
        ),
        # --- routing: the trunk's MoE layers, and MTP ---
        W(
            "router",
            shape=lambda d: (d.num_experts, d.hidden),
            src=_one("model.layers.{i}.mlp.gate.weight"),
            layers=_router_layers,
        ),
        W(
            "router_bias",
            shape=lambda d: (d.num_experts,),
            dtype=torch.float32,
            src=_one("model.layers.{i}.mlp.gate.e_score_correction_bias"),
            layers=_router_layers,
        ),
        # --- this rank's routed experts, NVFP4, at its moe_tp slice ---
        *MOE_SPEC.entries(),
        # --- every routed expert's per-tensor scalars, on every rank. The forward does not
        # read them; they are read whole so that every expert's scalars are consumed and
        # `load`'s leftover keys are exactly the unheld experts' tensors ---
        *(
            W(
                f"e_{n}",
                shape=lambda d: (d.num_experts,),
                dtype=torch.float32,
                src=_expert_scalars(s),
                layers=_moe_layers,
            )
            for n, s in _MLP_SCALARS
        ),
        # --- the MTP module's own weights: the ones a trunk layer has no counterpart for ---
        W(
            "enorm",
            shape=lambda d: (d.hidden,),
            src=_one("model.layers.{i}.enorm.weight"),
            layers=_mtp_only,
        ),
        W(
            "hnorm",
            shape=lambda d: (d.hidden,),
            src=_one("model.layers.{i}.hnorm.weight"),
            layers=_mtp_only,
        ),
        # Replicated: every rank holds the whole residual stream it mixes into.
        W(
            "eh",
            shape=lambda d: (d.hidden, 2 * d.hidden),
            src=_one("model.layers.{i}.eh_proj.weight"),
            layers=_mtp_only,
        ),
        W(
            "head_norm",
            shape=lambda d: (d.hidden,),
            src=_one("model.layers.{i}.shared_head.norm.weight"),
            layers=_mtp_only,
        ),
        # bf16, not NVFP4, so a weight of its own rather than the trunk's `mlp_*`
        # at another layer: gate rows first, the half order the dense gate_up reads.
        *MTP_SHARED_SPEC.entries(),
        # This rank's EP window of the bf16 routed experts, at its moe_tp slice.
        *MTP_MOE_SPEC.entries(),
        # --- not per-layer ---
        W("final_norm", shape=lambda d: (d.hidden,), src="model.norm.weight", layers=None),
        W(
            "embed",
            shape=lambda d: (d.vocab, d.hidden),
            src="model.embed_tokens.weight",
            layers=None,
        ),
    )

    def declare(self, d: SimpleNamespace) -> nn.ParameterDict:
        """Allocate every weight the table declares, at this rank's share.

        Meta-init intercepts `torch.empty` here -- real CUDA storage arrives
        when the engine materializes the registry.
        """
        w = nn.ParameterDict()
        for entry in self.WEIGHTS:
            dtype = entry.dtype or d.dtype
            for key, _ in self._targets(entry, d):
                w[key] = nn.Parameter(
                    torch.empty(*entry.shape(d), dtype=dtype), requires_grad=False
                )
        return w

    def _targets(self, entry: W, d: SimpleNamespace) -> list[tuple[str, int | None]]:
        """`[(param key, layer index | None), ...]`.

        One place decides which parameters an entry declares, so `declare` and
        `manifest` cannot disagree about whether a weight exists.
        """
        layers = entry.layer_indices(d)
        if layers is None:
            return [(entry.name, None)]
        return [(f"l{i}_{entry.name}", i) for i in layers]

    def manifest(self, core) -> dict[str, list[tuple[Any, Any, Cut | None, Callable | None]]]:
        """param key -> [(checkpoint key, index into the param | None, cut | None,
        transform | None)]."""
        d = core.dims
        rows: dict[str, list[tuple[Any, Any, Cut | None, Callable | None]]] = {}
        for entry in self.WEIGHTS:
            cut = entry.cut(d) if entry.cut is not None else None
            for key, i in self._targets(entry, d):
                rows[key] = [
                    (ckpt, index, cut, entry.transform) for ckpt, index in entry.sources(d, i)
                ]
        return rows

    def read(self, weights, ckpt_key, cut: Cut | None, transform, core, device=None):
        """One manifest source -> the tensor its destination receives.

        Every key of the source is read through the same `cut` -- only this rank's
        rows or columns leave the checkpoint -- moved to `device`, and handed to
        `transform`. The one path `load` takes, so the shard test drives it directly.
        """
        keys = ckpt_key if isinstance(ckpt_key, tuple) else (ckpt_key,)
        for key in keys:
            assert key in weights, f"checkpoint key missing: {key}"
        src_all = tuple(_read(weights[key], cut) for key in keys)
        if device is not None:
            src_all = tuple(t.to(device, non_blocking=True) for t in src_all)
        if transform is not None:
            return transform(src_all if isinstance(ckpt_key, tuple) else src_all[0], core)
        assert len(src_all) == 1, "a multi-key row needs a transform"
        return src_all[0]

    def expected_unconsumed(self, core, weights) -> set:
        return _unheld_expert_keys(core) | _mtp_keys(core, weights)

    def load(self, model, weights) -> None:
        """Fill every declared weight from the checkpoint. Each source is read through
        its cut, multi-key rows feed their transform several tensors at once, and
        coverage is asserted in both directions, not only checkpoint-side.

        Keys leave the engine's dict (`mark_consumed_keys`) as early as they can, as
        the built-in models release what they consume: the keys this rank never reads
        at the start, every other key after its last read. The engine can back many
        tensors with one read-ahead buffer, which is freed only when all of its keys
        are gone; held to the end of the load, every rank would keep the checkpoint
        files it touches in host memory, beside the host copies online EPLB keeps of
        the experts."""
        core = model.model
        moved = [i for i, eplb in core.eplb_layers.items() if eplb.online and eplb.bound]
        if moved:
            raise NotImplementedError(
                "reloading the weights under online EPLB: the load balancer may have moved "
                f"experts between the slots of layers {moved} since they were loaded, and "
                "`load` would fill each slot with the expert it held at load time"
            )
        manifest = self.manifest(core)
        consumed: set = set()
        checkpoint_keys = set(weights.keys())
        expected = self.expected_unconsumed(core, weights)
        reads = Counter(
            key
            for sources in manifest.values()
            for ckpt_key, _, _, _ in sources
            for key in (ckpt_key if isinstance(ckpt_key, tuple) else (ckpt_key,))
        )
        reads.update(self._host_copy_keys(core))
        reads["lm_head.weight"] += 1
        mark_consumed = getattr(weights, "mark_consumed_keys", None)
        if mark_consumed is not None:
            mark_consumed(sorted(expected))

        def done(keys: Iterable[str]) -> None:
            """Count one read of each of `keys`; release the ones read for the last time."""
            consumed.update(keys)
            last = []
            for key in keys:
                reads[key] -= 1
                if reads[key] == 0:
                    last.append(key)
            if mark_consumed is not None and last:
                mark_consumed(last)

        def fill(param: torch.nn.Parameter, ckpt_key, index, cut, transform) -> None:
            dst = param.data if index is None else param.data[index]
            src = self.read(weights, ckpt_key, cut, transform, core, dst.device)
            assert dst.shape == src.shape, (ckpt_key, tuple(dst.shape), tuple(src.shape))
            assert src.dtype == dst.dtype, (ckpt_key, src.dtype, dst.dtype)
            dst.copy_(src, non_blocking=True)
            done(ckpt_key if isinstance(ckpt_key, tuple) else (ckpt_key,))

        assert set(manifest.keys()) == set(core.w.keys()), (
            "manifest/parameter drift",
            set(manifest.keys()) ^ set(core.w.keys()),
        )
        core._load_permute_cache = {}
        try:
            for param_key, sources in manifest.items():
                for ckpt_key, index, cut, transform in sources:
                    fill(core.w[param_key], ckpt_key, index, cut, transform)
                # The expert relayouts allocate per-expert scratch once per local expert
                # per layer; release it before the next parameter so peak load memory
                # stays one layer deep.
                if param_key.endswith(self.RELEASE_AFTER):
                    torch.cuda.empty_cache()

            self._share_experts(core, weights, done)

            # The shell builds lm_head vocab-parallel under TP and whole under
            # attention DP; read the rows it built and nothing else.
            mapping = core.model_config.mapping
            cut, pad = lm_head_share(
                model.lm_head.weight.shape[0], core.dims.vocab, mapping.tp_rank
            )
            fill(model.lm_head.weight, "lm_head.weight", None, cut, pad)
            # Parameter-side coverage, the other direction: the shell's construction
            # is topology-dependent, so name every registered parameter outside the
            # target's own ParameterDict instead of assuming lm_head is the only one.
            shell = {n for n, _ in model.named_parameters() if not n.startswith("model.w.")}
            assert shell == {"lm_head.weight"}, f"unfed shell parameters: {sorted(shell)}"

            torch.cuda.synchronize()
        finally:
            core._load_permute_cache = None
        leftover = checkpoint_keys - consumed
        assert leftover == expected, (
            "checkpoint coverage: leftover keys are not exactly this rank's "
            f"unheld experts plus what the MTP layer leaves; unexpected "
            f"{sorted(leftover - expected)[:8]}, missed {sorted(expected - leftover)[:8]}"
        )

    def slot_weights(self, core, i: int) -> dict[str, nn.Parameter]:
        """MoE layer `i`'s slot weights by name: every weight with one source per slot."""
        d = core.dims
        return {
            entry.name: core.w[f"l{i}_{entry.name}"]
            for entry in self.WEIGHTS
            if isinstance(entry.src, _ExpertWindow) and i in entry.layer_indices(d)
        }

    def attn_weights(self, core, i: int) -> MlaAttentionWeights:
        """Bind layer `i`'s MLA projections, absorption views, and layout contract."""
        return self.ATTN_SPEC.bind_layer(core.w, core.dims, i)

    def mlp_weights(self, core, i: int) -> Nvfp4GatedMlpWeights:
        """Bind trunk layer `i`'s dense MLP or shared-expert NVFP4 bundle."""
        return self.MLP_SPEC.bind_layer(core.w, core.dims, i)

    def moe_weights(self, core, i: int) -> TrtllmGenNvfp4Weights:
        """Bind trunk MoE layer `i`'s packed operands and per-slot scales."""
        return self.MOE_SPEC.bind_layer(core.w, core.dims, i)

    def mtp_moe_weights(self, core, i: int) -> CutlassUnquantizedMoEWeights:
        """Bind MTP layer `i`'s BF16 routed-expert operands and layout contract."""
        return self.MTP_MOE_SPEC.bind_layer(core.w, core.dims, i)

    def mtp_shared_weights(self, core, i: int) -> UnquantizedGatedMlpWeights:
        """Bind MTP layer `i`'s BF16 shared-expert operands and layout contract."""
        return self.MTP_SHARED_SPEC.bind_layer(core.w, core.dims, i)

    def _host_copy_keys(self, core) -> Iterator[str]:
        """The checkpoint keys `_share_experts` reads, one per read."""
        d = core.dims
        for i, eplb in core.eplb_layers.items():
            if not eplb.online:
                continue
            for entry in self.WEIGHTS:
                if isinstance(entry.src, _ExpertWindow) and i in entry.layer_indices(d):
                    for expert in eplb.host_experts:
                        key = entry.src.keys(i, expert)
                        yield from key if isinstance(key, tuple) else (key,)

    def _share_experts(self, core, weights, done: Callable[[Iterable[str]], None]) -> None:
        """Under online EPLB, hand each MoE layer's load-balancer handle this rank's host
        copies of its share of the experts (`EplbLayer.share_experts`): every slot weight
        of each, read through the same cut and transform as a slot's, on the slots'
        device. A no-op otherwise."""
        d = core.dims
        by_name = {entry.name: entry for entry in self.WEIGHTS}
        for i, eplb in core.eplb_layers.items():
            slot_weights = self.slot_weights(core, i)

            def expert_weight(name, expert, i=i, device=next(iter(slot_weights.values())).device):
                entry = by_name[name]
                key = entry.src.keys(i, expert)
                cut = entry.cut(d) if entry.cut is not None else None
                t = self.read(weights, key, cut, entry.transform, core, device)
                done(key if isinstance(key, tuple) else (key,))
                return t

            eplb.share_experts(slot_weights, expert_weight)

    def dims(self, core) -> SimpleNamespace:
        """Every per-rank width, from the config and the engine's Mapping."""
        cfg = core.model_config.pretrained_config
        m = core.model_config.mapping
        mtp_enabled = getattr(core.model_config, "spec_config", None) is not None
        assert not mtp_enabled or int(getattr(cfg, "num_nextn_predict_layers", 0) or 0) >= 1, (
            "a speculative_config needs the checkpoint's MTP layer"
        )
        attention_dp = bool(m.enable_attention_dp)
        attn_tp = 1 if attention_dp else m.tp_size
        attn_tp_rank = 0 if attention_dp else m.tp_rank
        heads_total = cfg.num_attention_heads
        assert heads_total % attn_tp == 0, (heads_total, attn_tp)
        # Each routed MoE layer's slots on this rank, in the order the layers run:
        # the trunk's, then the MTP layer's. Every layer has the same number of
        # slots; under EPLB the expert each slot holds differs by layer.
        moe_layers = range(cfg.first_k_dense_replace, cfg.num_hidden_layers + int(mtp_enabled))
        slots = {i: eplb_slots(core.model_config, i, cfg.n_routed_experts) for i in moe_layers}
        layout = slots[cfg.first_k_dense_replace]
        shared_full = cfg.moe_intermediate_size * cfg.n_shared_experts
        # The built-in model sizes the dense MLP's TP down when it would cross
        # nodes (`_compute_mlp_tp_size`); this target splits it over the whole
        # attention TP group, and the allreduce that follows spans the group
        # either way.
        widths = {
            "dense": (cfg.intermediate_size, attn_tp),
            "shared": (shared_full, attn_tp),
            "expert": (cfg.moe_intermediate_size, m.moe_tp_size),
        }
        for name, (full, parts) in widths.items():
            assert full % parts == 0 and (full // parts) % _ROW_ALIGN == 0, (
                f"{name} intermediate {full} does not split {parts} ways on "
                f"{_ROW_ALIGN}-row NVFP4 tiles"
            )
        dense_inter = cfg.intermediate_size // attn_tp
        shared_inter = shared_full // attn_tp
        moe_inter = cfg.moe_intermediate_size // m.moe_tp_size
        heads = heads_total // attn_tp
        dtype = core.model_config.torch_dtype
        attn_layout = build_mla_attention_weight_layout(
            hidden_size=cfg.hidden_size,
            num_heads=heads,
            q_lora_rank=cfg.q_lora_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim,
            dtype=dtype,
        )
        dense_mlp_layout = self.MLP_SPEC.build_layout(hidden=cfg.hidden_size, inter=dense_inter)
        shared_mlp_layout = self.MLP_SPEC.build_layout(hidden=cfg.hidden_size, inter=shared_inter)
        moe_launch_layout = (
            self.MOE_SPEC.build_launch_layout(hidden=cfg.hidden_size, moe_inter=moe_inter)
            if cfg.hidden_size % 256 == 0
            else None
        )
        mtp_moe_launch_layout = (
            self.MTP_MOE_SPEC.build_launch_layout(
                hidden=cfg.hidden_size, moe_inter=moe_inter, dtype=dtype
            )
            if mtp_enabled
            else None
        )
        mtp_shared_layout = (
            self.MTP_SHARED_SPEC.build_layout(
                hidden=cfg.hidden_size, shared_inter=shared_inter, dtype=dtype
            )
            if mtp_enabled
            else None
        )
        return SimpleNamespace(
            num_layers=cfg.num_hidden_layers,
            hidden=cfg.hidden_size,
            heads_total=heads_total,
            attention_dp=attention_dp,
            attn_tp=attn_tp,
            attn_tp_rank=attn_tp_rank,
            heads=heads,
            nope=cfg.qk_nope_head_dim,
            rope_dim=cfg.qk_rope_head_dim,
            v_dim=cfg.v_head_dim,
            kv_lora=cfg.kv_lora_rank,
            q_lora=cfg.q_lora_rank,
            qk_dim=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
            lat_dim=cfg.kv_lora_rank + cfg.qk_rope_head_dim,
            vocab=cfg.vocab_size,
            dense_layers=cfg.first_k_dense_replace,
            num_experts=cfg.n_routed_experts,
            mlp_tp=attn_tp,
            mlp_tp_rank=attn_tp_rank,
            dense_inter=dense_inter,
            shared_inter=shared_inter,
            moe_tp=m.moe_tp_size,
            moe_tp_rank=m.moe_tp_rank,
            moe_inter=moe_inter,
            attn_layout=attn_layout,
            dense_mlp_layout=dense_mlp_layout,
            shared_mlp_layout=shared_mlp_layout,
            moe_launch_layout=moe_launch_layout,
            mtp_moe_launch_layout=mtp_moe_launch_layout,
            mtp_shared_layout=mtp_shared_layout,
            moe_ep=m.moe_ep_size,
            moe_ep_rank=m.moe_ep_rank,
            eplb=eplb_mode(core.model_config),
            slots=slots,
            num_slots=layout.num_slots,
            local_slots=layout.local_slots,
            slot_offset=layout.slot_offset,
            mtp_enabled=mtp_enabled,
            dtype=dtype,
        )


MODEL_WEIGHTS = DeepseekV3DefaultWeights()


def lm_head_share(rows: int, vocab: int, tp_rank: int) -> tuple[Cut, Callable]:
    """The cut and the pad that fill an lm_head the shell built with `rows` rows.

    Whole under attention DP (`rows == vocab`); a vocab-parallel shard under TP.
    A vocab that does not split evenly leaves the last shard short, and its
    missing rows are zero, as the built-in LMHead pads them -- so the cut stops
    at `vocab` and the pad fills the rest.
    """
    start = 0 if rows == vocab else tp_rank * rows
    stop = min(start + rows, vocab)
    assert start < stop, (rows, vocab, tp_rank)

    def pad(t: torch.Tensor, core) -> torch.Tensor:
        if t.shape[0] == rows:
            return t.contiguous()
        out = torch.zeros(rows, t.shape[1], dtype=t.dtype, device=t.device)
        out[: t.shape[0]] = t
        return out

    return (slice(start, stop),), pad


def _unheld_expert_keys(core) -> set:
    """The first predicted non-load: the weight/scale tensors of every routed
    expert that none of this rank's slots holds and, under online EPLB, that
    this rank keeps no host copy of. Their per-tensor scalars are consumed on
    every rank, so nothing else of theirs is left over.

    The trunk's MoE layers store six such tensors per expert (NVFP4 data plus
    block scales); the MTP layer's are bf16, so when it is live its unheld
    experts leave three each and no `weight_scale`."""
    d = core.dims
    eplb_layers = core.eplb_layers
    keys = set()
    for i in _router_layers(d):
        quantized = i < d.num_layers
        held = set(d.slots[i].slot_experts)
        if i in eplb_layers:
            held.update(eplb_layers[i].host_experts)
        for e in range(d.num_experts):
            if e in held:
                continue
            for proj in ("gate_proj", "up_proj", "down_proj"):
                keys.add(_expert_key(i, e, f"{proj}.weight"))
                if quantized:
                    keys.add(_expert_key(i, e, f"{proj}.weight_scale"))
    return keys


def _mtp_keys(core, weights) -> set:
    """The second predicted non-load: what the MTP layers the checkpoint ships
    past `num_hidden_layers` leave behind. Read off the checkpoint by layer
    index rather than enumerated, so a key belonging to a real layer can never
    land here.

    Without MTP that is those layers whole -- on this checkpoint layer 61's 790
    keys. With MTP the table consumes all but two per rank (and the experts
    this rank's slots do not hold, which the family above names): `embed_tokens` and
    `shared_head.head` are bitwise copies of the trunk's embedding and
    `lm_head`, which the draft model reads instead of loading them twice."""
    cfg = core.model_config.pretrained_config
    n = cfg.num_hidden_layers
    extra = int(getattr(cfg, "num_nextn_predict_layers", 0) or 0)
    prefixes = tuple(f"model.layers.{i}." for i in range(n, n + extra))
    if not prefixes:
        return set()
    keys = {k for k in weights if k.startswith(prefixes)}
    if not core.dims.mtp_enabled:
        return keys
    aliased = (".embed_tokens.weight", ".shared_head.head.weight")
    return {k for k in keys if k.endswith(aliased)}
