# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The latent MoE block of the Kimi K3 MXFP4 dep16 ModelCore (``K3MoE``).

Every MoE layer: the router over 896 experts (sigmoid scores plus a correction bias, top-16, renormalized), the routed
experts in a 3584-wide latent space (down projection, MXFP4 experts of width 3072 with SiTU-GLU, RMSNorm, up
projection) over MoE EP16, and two shared experts (6144 wide, SiTU) on every rank. ``forward`` returns the routed plus
the shared output; the caller adds the residual.

A step whose busiest rank has at most ``MAX_TOKENS_PER_RANK`` tokens runs the decode sequence, all CuTe DSL kernels:

* entry: the fused router (``ops/moe/k3_router``, up to ``ROUTER_MAX_ROWS`` rows; above, the FP32 gate GEMM and
  ``noaux_tc``) and the latent down projection with the MXFP8 quantization (``ops/moe/k3_latent_down``); above
  ``ENTRY_UNDER_MAX_ROWS`` rows (multi-stream) on two entry streams one priority level below the top;
* routed path: the counted-write dispatch (``ops/moe/k3_cute_a2a``), the routing plan (``ops/moe/k3_routing_plan``),
  FC1 with SiTU-GLU and MXFP8 (``ops/moe/k3_fc1``), FC2 with the finalize into the combine payload
  (``ops/moe/k3_fc2_finalize``), the combine fused with the latent RMSNorm;
* shared path, on the MoE aux stream (multi-stream): it starts when the dispatch launches and its down GEMM waits
  until the combine launches; the CuTe DSL gate/up and down GEMMs up to ``SHARED_MAX_ROWS`` rows
  (``ops/moe/k3_shared_expert``), cuBLAS and the SiTU kernel above;
* tail: the latent up projection with the shared output added in its epilogue (``ops/moe/k3_latent_up``); up to
  the op's ``SPLITK_ROWS`` rows its weight stages load before the combine finishes.

Fine-grained sync (``fgs.on``; the edge windows are ``fgs``'s):

* ``moe.mix_latent``: the pre-MoE mix writes the MoE input into a -0 armed slot (:func:`mix_out`) and the latent
  down projection checks every chunk it reads;
* ``moe.fc1_fc2``: FC1 writes act / act_sf into a slot pair armed 0x80 / 0xFF by TMA store, FC2 checks every act
  chunk with a TMA ``report_valid`` load and every scale word, and stores the padded rows it used into the pair's rows
  word;
* ``moe.recv_norm``: the combine pushes into the peers' -0 armed Lamport inboxes and the reduce checks each row.

The mix slots and the FC1 -> FC2 pairs are re-armed by the next MoE layer's producer (the mix, FC1): two slots
alternate by MoE-layer ordinal, a third serves the last layer of an odd count, so neighbouring layers never share
one. With FGS off the same kernels run without the edges and the combine takes the counted-write receive region.

A step with more tokens on its busiest rank runs the prefill sequence: the FP32 gate GEMM, ``noaux_tc``, the latent
down GEMM, the MXFP8 quantization, the engine's one-sided all-to-all and the TRTLLM-Gen W4A8_MXFP4_MXFP8 runner
(``ops/moe/w4a8_moe_runner``), the latent RMSNorm, the up GEMM, and the shared experts beside them.

The token exchange and its workspace are ``ops/moe/ep_dispatch_combine.K3EpAllToAll``, one per process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization import QuantAlgo

from ..common.multi_stream import do_multi_stream, maybe_execute_in_parallel
from ..ops.activation.situ_and_mul import situ_and_mul
from ..ops.activation.sm107_mlp import GatedMlp
from ..ops.norm.sm107_norm import RMSNormWeight, rms_norm
from . import fgs
from .kernels.moe import shared_expert as shared_expert_kernel
from .kernels.moe.plan import ExpertWeights, RoutingPlan, bucket_rows, max_permuted, tile_n_for
from .ops.moe.ep_dispatch_combine import K3EpAllToAll, create_ep_all_to_all
from .ops.moe.k3_cute_a2a import k3_cute_combine_norm, k3_cute_dispatch
from .ops.moe.k3_fc1 import k3_moe_fc1
from .ops.moe.k3_fc2_finalize import k3_moe_fc2_finalize
from .ops.moe.k3_latent_down import k3_moe_latent_down
from .ops.moe.k3_latent_up import k3_moe_latent_up
from .ops.moe.k3_router import k3_moe_router
from .ops.moe.k3_routing_plan import k3_moe_routing_plan
from .ops.moe.k3_shared_expert import CTAS as SHARED_CTAS
from .ops.moe.k3_shared_expert import k3_moe_shared_down, k3_moe_shared_gate_up
from .ops.moe.mxfp4_expert_pack import (
    EXPERT_WEIGHT_DTYPE,
    expert_weight_shapes,
    intermediate_size_lean,
)
from .ops.moe.w4a8_moe_runner import k3_runner_moe
from .weights import expert_ckpt_spec

MODEL_HIDDEN = 7168
LATENT = 3584
INTER = 3072
TOP_K = 16
NUM_EXPERTS = 896
SF_VEC = 32
#: Steps with at most this many tokens on the busiest rank run the decode sequence.
MAX_TOKENS_PER_RANK = 128
#: Rows per rank the fc1_fc2 and recv_norm edges can serve.
FGS_MAX_ROWS = 128
#: Rows up to which the fused router runs; the FP32 gate GEMM and noaux_tc above. It covers every decode step
#: (``MAX_TOKENS_PER_RANK``), so the two paths, whose logits differ in precision, never split one decode batch size.
ROUTER_MAX_ROWS = 128
#: Rows of a mix slot (the mix_latent window ends here).
MIX_MAX_ROWS = 64
#: Width of the two shared experts the CuTe DSL shared-expert kernels serve.
SHARED_INTER = 6144
#: Rows up to which the CuTe DSL shared expert runs.
SHARED_MAX_ROWS = 32
#: Rows up to which the entry kernels run on the calling stream, one after the other.
ENTRY_UNDER_MAX_ROWS = 16
#: Hidden alignment of the routed-expert input quantization (the TRTLLM-Gen W4A8 weights' K alignment).
INPUT_HIDDEN_ALIGNMENT = 512

EDGE_MIX_LATENT = "moe.mix_latent"
EDGE_FC1_FC2 = "moe.fc1_fc2"
EDGE_RECV_NORM = "moe.recv_norm"

#: ``model_config.extra_attrs`` keys of the state every MoE layer of the model shares.
_CHAIN_ATTR = "kimi_k3_mxfp4_dep16_moe_chain"
_WORKSPACE_ATTR = "kimi_k3_mxfp4_dep16_ep_workspaces"

_ROUTED_QUANT_ALGO = QuantAlgo.W4A8_MXFP4_MXFP8


def situ_caps(cfg) -> Tuple[float, float]:
    """``(gate cap, linear cap)`` of the SiTU experts: ``activation_situ_beta`` (1 when unset) and
    ``activation_situ_linear_beta``."""
    beta = getattr(cfg, "activation_situ_beta", None)
    beta = 1.0 if beta is None else beta
    linear_beta = getattr(cfg, "activation_situ_linear_beta", None)
    if linear_beta is None:
        raise ValueError("Kimi K3 routed SiTU experts need activation_situ_linear_beta")
    if beta <= 0 or linear_beta <= 0:
        raise ValueError(f"Kimi K3 SiTU caps must be positive; got {beta} and {linear_beta}")
    return float(beta), float(linear_beta)


def _slot_index(ordinal: int, count: int) -> int:
    """The slot of the ``ordinal``-th of ``count`` MoE layers: neighbouring layers, including the last and the next
    forward's first, never share one (two alternate; an odd count gives the last layer a third)."""
    return 2 if count % 2 and ordinal == count - 1 else ordinal % 2


def _slots_of(ordinal: int, count: int) -> Tuple[int, int]:
    """The slot of MoE layer ``ordinal`` and the previous layer's slot, which its producer re-arms. A forward runs
    every MoE layer in order, so the previous layer of the first is the last."""
    return _slot_index(ordinal, count), _slot_index((ordinal - 1) % count, count)


@dataclass
class MixSlot:
    """The pre-MoE mix output slot of one forward and the mix's ``rearm_prev`` ``(previous slot, this slot's rows
    word, the previous slot's rows word or None)``: the mix re-arms the previous slot after its own stores, the rows
    it writes, or, as a forward's first MoE layer, the rows the previous slot's word holds."""

    tensor: torch.Tensor
    rearm_prev: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]


class _ExpertWorkspace:
    """Expert-path buffers of one tile size: the routing plan and FC1 / FC2 outputs for up to ``max_rows`` received
    rows. Layers run in stream order and share them."""

    def __init__(self, device: torch.device, max_rows: int, num_local: int, tile_n: int):
        p = max_permuted(max_rows, num_local, tile_n)
        self.max_rows = max_rows
        self.plan = RoutingPlan.empty(device, max_rows, num_local, tile_n)
        self.act = torch.empty(p, INTER, dtype=torch.float8_e4m3fn, device=device)
        self.act_sf = torch.empty(p, INTER // SF_VEC, dtype=torch.uint8, device=device)
        self.y = torch.empty(p, LATENT, dtype=torch.bfloat16, device=device)


class _Fc1Pairs:
    """The FC1 -> FC2 slot pairs, armed here once (act 0x80, act_sf 0xFF) with their rows words."""

    def __init__(self, device: torch.device, rows: int, pairs: int):
        self.act = torch.full((pairs, rows, INTER), 0x80, dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )
        self.act_sf = torch.full(
            (pairs, rows, INTER // SF_VEC), 0xFF, dtype=torch.uint8, device=device
        )
        self.rows_used = torch.zeros(pairs, dtype=torch.int32, device=device)

    def pair(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.act[i], self.act_sf[i], self.rows_used[i : i + 1]


class _MixSlots:
    """The pre-MoE mix slots (BF16 -0.0), armed here once, with their rows words."""

    def __init__(self, device: torch.device, slots: int):
        self.x = torch.full(
            (slots, MIX_MAX_ROWS, MODEL_HIDDEN), -0x8000, dtype=torch.int16, device=device
        ).view(torch.bfloat16)
        self.rows_used = torch.zeros(slots, dtype=torch.int32, device=device)

    def holds(self, t: torch.Tensor) -> bool:
        base = self.x.data_ptr()
        return base <= t.data_ptr() < base + self.x.numel() * self.x.element_size()


class _EntryBuffers:
    """Outputs of the entry kernels for up to ``MAX_TOKENS_PER_RANK`` tokens: the routing and the MXFP8 latent the
    dispatch sends (fixed addresses for the captured graphs)."""

    def __init__(self, device: torch.device):
        rows = MAX_TOKENS_PER_RANK
        self.ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=device)
        self.weights = torch.empty(rows, TOP_K, dtype=torch.bfloat16, device=device)
        self.x = torch.empty(rows, LATENT, dtype=torch.float8_e4m3fn, device=device)
        self.x_sf = torch.empty(rows, LATENT // SF_VEC, dtype=torch.uint8, device=device)


class _MoEChain:
    """State the MoE layers of one model share: their order, the slot buffers of the FGS edges, the expert-path
    workspaces and the entry streams. Buffers are allocated by the first eager forward that needs them (the model can
    be built on the meta device) and never reallocated, so captured graphs keep their addresses."""

    def __init__(self) -> None:
        self.layers: List["K3MoE"] = []
        self.fc1_pairs: Optional[_Fc1Pairs] = None
        self.mix_slots: Optional[_MixSlots] = None
        self.entry: Optional[_EntryBuffers] = None
        self.workspaces: Dict[int, _ExpertWorkspace] = {}
        prio = torch.cuda.Stream.priority_range()[1] + 1
        # One priority level below the top: a dispatch launched ahead on a top-priority stream gets its CTAs
        # resident first while it waits for the entry kernels' outputs.
        self.entry_streams = (torch.cuda.Stream(priority=prio), torch.cuda.Stream(priority=prio))

    @property
    def count(self) -> int:
        return len(self.layers)

    @staticmethod
    def _allocating(what: str) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Kimi K3 MoE: {what} are allocated by an eager forward, before graph capture"
            )

    def _need_two_layers(self, edge: str) -> None:
        # With one MoE layer its producer would re-arm the slot it writes.
        if self.count < 2:
            raise ValueError(f"{edge} needs two or more MoE layers")

    def entry_buffers(self, device: torch.device) -> _EntryBuffers:
        if self.entry is None:
            self._allocating("the entry buffers")
            self.entry = _EntryBuffers(device)
        return self.entry

    def workspace(
        self, device: torch.device, rows: int, num_local: int, max_rows: int
    ) -> _ExpertWorkspace:
        """The workspace of ``rows`` received rows: one per tile size, sized for the largest R of its tile."""
        tile_n = tile_n_for(rows, NUM_EXPERTS)
        ws = self.workspaces.get(tile_n)
        if ws is None:
            self._allocating(f"the tile-{tile_n} expert-path buffers")
            ws = self.workspaces[tile_n] = _ExpertWorkspace(
                device, bucket_rows(rows, NUM_EXPERTS, max_rows), num_local, tile_n
            )
        return ws

    def fc1_pair_slots(self, device: torch.device, rows: int) -> _Fc1Pairs:
        """The FC1 -> FC2 pairs, ``rows`` act rows each (the largest workspace's)."""
        if self.fc1_pairs is None:
            self._allocating("the fc1_fc2 slot pairs")
            self._need_two_layers(EDGE_FC1_FC2)
            self.fc1_pairs = _Fc1Pairs(device, rows, 2 + self.count % 2)
        return self.fc1_pairs

    def mix(self, device: torch.device) -> _MixSlots:
        if self.mix_slots is None:
            self._allocating("the mix_latent slots")
            self._need_two_layers(EDGE_MIX_LATENT)
            self.mix_slots = _MixSlots(device, 2 + self.count % 2)
        return self.mix_slots


class K3MoEGate(nn.Module):
    """The router: FP32 weight ``[896, 7168]`` and correction bias ``[896]``."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.routed_scaling_factor = float(cfg.routed_scaling_factor)
        self.weight = nn.Parameter(
            torch.empty(cfg.num_experts, cfg.hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(cfg.num_experts, dtype=torch.float32), requires_grad=False
        )


class K3RoutedExperts(nn.Module):
    """This rank's routed experts (EP16, MoE TP 1: whole experts ``[slot_start, slot_start + local)``) in the
    TRTLLM-Gen W4A8_MXFP4_MXFP8 layout (``ops/moe/mxfp4_expert_pack``), which the runner and the CuTe DSL FC1 / FC2
    read in place, and the per-expert SiTU caps the runner reads."""

    def __init__(
        self,
        mapping: Mapping,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        caps: Tuple[float, float],
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.tp_size, self.tp_rank = 1, 0
        local = num_experts // mapping.moe_ep_size
        self.expert_size_per_partition = local
        self.slot_start = mapping.moe_ep_rank * local
        self.initial_local_expert_ids = list(range(self.slot_start, self.slot_start + local))
        self.caps = caps
        shapes = expert_weight_shapes(local, intermediate_size, hidden_size, self.tp_size)
        for name, shape in shapes._asdict().items():
            self.register_parameter(
                name,
                nn.Parameter(torch.empty(shape, dtype=EXPERT_WEIGHT_DTYPE), requires_grad=False),
            )
        # Slots the expert loader filled (it checks them all after the load).
        self._packed_mxfp4_loaded_slots: set = set()
        self.intermediate_size_padded = self.w3_w1_weight.shape[1] // 2
        self.intermediate_size_lean = intermediate_size_lean(
            intermediate_size, self.tp_size, self.tp_rank
        )
        self.act_alpha: Optional[torch.Tensor] = None
        self.act_beta: Optional[torch.Tensor] = None
        self.expert_weights: Optional[ExpertWeights] = None

    def post_load_weights(self) -> None:
        """The SiTU caps on the weights' device (configuration, not checkpoint tensors) and the CuTe DSL kernels'
        view of the weights."""
        device = self.w3_w1_weight.device
        local = self.expert_size_per_partition
        self.act_alpha = torch.full((local,), self.caps[0], dtype=torch.float32, device=device)
        self.act_beta = torch.full((local,), self.caps[1], dtype=torch.float32, device=device)
        self.expert_weights = ExpertWeights(
            self.w3_w1_weight,
            self.w3_w1_weight_scale,
            self.w2_weight,
            self.w2_weight_scale,
            self.slot_start,
            local,
            self.caps[0],
            self.caps[1],
        )


def split_chunk(rows: int, chunks: int) -> List[int]:
    """``rows`` split into ``chunks`` chunks as evenly as possible (the larger chunks first)."""
    size, extra = divmod(rows, chunks)
    return [size + 1] * extra + [size] * (chunks - extra)


@dataclass
class _ChunkPlan:
    #: This rank's rows per chunk.
    sizes: List[int]
    #: Per chunk, every rank's row count the exchange is given.
    exchange_rows: List[List[int]]
    #: Per chunk, whether its output is this rank's (False: an empty chunk that ran the rank's first chunk again).
    used: List[bool]


def chunk_plan(chunks: int, rows_per_rank: List[int], rank: int) -> _ChunkPlan:
    """How a prefill call runs in ``chunks`` chunks: every rank's rows split alike; the one-sided all-to-all cannot
    take a rank without rows, so a 0 count is given as 1, and a rank's empty chunk runs its first chunk again."""
    per_rank = [split_chunk(r, chunks) for r in rows_per_rank]
    exchange_rows = [[sizes[c] for sizes in per_rank] for c in range(chunks)]
    exchange_rows = [[1 if r == 0 else r for r in counts] for counts in exchange_rows]
    sizes = per_rank[rank]
    for c in range(chunks):
        for r, own in enumerate(per_rank):
            if own[c] == 0:
                exchange_rows[c][r] = own[0]
    return _ChunkPlan(sizes, exchange_rows, [n != 0 for n in sizes])


class K3MoE(nn.Module):
    """One MoE layer of the Kimi K3 MXFP4 dep16 ModelCore (see the module docstring).

    ``aux_stream_dict`` is shared by every layer of the model: its streams are borrowed. The first layer built
    creates the token exchange (collective over the EP group)."""

    def __init__(
        self,
        model_config: ModelConfig,
        cfg,
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_token
        self.moe_hidden_size = cfg.routed_expert_hidden_size
        if (self.hidden_size, self.num_experts, self.top_k, self.moe_hidden_size) != (
            MODEL_HIDDEN,
            NUM_EXPERTS,
            TOP_K,
            LATENT,
        ):
            raise ValueError(
                "Kimi K3 MoE kernels serve hidden 7168, 896 experts, top-16 and a 3584 latent; got "
                f"{self.hidden_size}, {self.num_experts}, {self.top_k}, {self.moe_hidden_size}"
            )
        if not getattr(cfg, "latent_moe_use_norm", False):
            raise ValueError("Kimi K3 MoE expects latent_moe_use_norm=True")
        shared_width = cfg.moe_intermediate_size * cfg.num_shared_experts
        if shared_width != SHARED_INTER:
            raise ValueError(
                f"Kimi K3 shared-expert kernels serve a {SHARED_INTER}-wide shared expert; got {shared_width}"
            )
        mapping = model_config.mapping
        self.caps = situ_caps(cfg)
        dtype = torch.bfloat16

        self.gate = K3MoEGate(cfg)
        self.expert_ckpt_spec = expert_ckpt_spec(_ROUTED_QUANT_ALGO)
        self.routed_experts = K3RoutedExperts(
            mapping, self.num_experts, self.moe_hidden_size, cfg.moe_intermediate_size, self.caps
        )
        self.local_expert_ids = tuple(self.routed_experts.initial_local_expert_ids)
        # Checkpoint expert of each local routed-expert slot (identity placement).
        self.ckpt_expert_ids = self.local_expert_ids
        self.ep_size = mapping.moe_ep_size
        self.ep_rank = mapping.moe_ep_rank
        self.shared_experts = GatedMlp(
            cfg.hidden_size,
            cfg.moe_intermediate_size * cfg.num_shared_experts,
            activation="situ",
            beta=self.caps[0],
            linear_beta=self.caps[1],
            dtype=dtype,
            mapping=Mapping(),
            reduce_output=False,
        )
        self.routed_expert_down_proj = nn.Linear(
            cfg.hidden_size, self.moe_hidden_size, bias=False, dtype=dtype
        )
        self.routed_expert_up_proj = nn.Linear(
            self.moe_hidden_size, cfg.hidden_size, bias=False, dtype=dtype
        )
        self.routed_expert_norm = RMSNormWeight(self.moe_hidden_size, cfg.rms_norm_eps, dtype=dtype)

        self.moe_max_num_tokens = model_config.moe_max_num_tokens
        if _CHAIN_ATTR not in model_config.extra_attrs:
            model_config.extra_attrs[_CHAIN_ATTR] = _MoEChain()
        self._chain: _MoEChain = model_config.extra_attrs[_CHAIN_ATTR]
        self._ordinal = len(self._chain.layers)
        self._chain.layers.append(self)
        # Received rows R are ep x the busiest rank's tokens, at most this on the decode sequence.
        self._max_rows = self.ep_size * MAX_TOKENS_PER_RANK
        # The act rows of the largest expert-path workspace any decode step uses (the FC1 -> FC2 slot rows).
        self._fc1_slot_rows = max(
            max_permuted(
                bucket_rows(self.ep_size * rows, NUM_EXPERTS, self._max_rows),
                self.routed_experts.expert_size_per_partition,
                tile_n_for(self.ep_size * rows, NUM_EXPERTS),
            )
            for rows in range(1, FGS_MAX_ROWS + 1)
        )
        lamport_rows = (
            MAX_TOKENS_PER_RANK
            if any(fgs.on(EDGE_RECV_NORM, r) for r in range(1, FGS_MAX_ROWS + 1))
            else 0
        )
        self.a2a: K3EpAllToAll = create_ep_all_to_all(
            mapping,
            self.num_experts,
            self.top_k,
            model_config.max_num_tokens,
            self.moe_hidden_size,
            dtype,
            bool(model_config.use_low_precision_moe_combine),
            cute_max_tokens=MAX_TOKENS_PER_RANK,
            lamport_rows=lamport_rows,
            workspace_cache=model_config.extra_attrs.setdefault(_WORKSPACE_ATTR, {}),
        )
        self.shared_stream = aux_stream_dict[AuxStreamType.MoeShared]
        self.moe_main_event = torch.cuda.Event()
        self.moe_shared_event = torch.cuda.Event()
        # Recorded when the dispatch / the combine launches; the shared gate/up and the shared down wait on them.
        self.shared_gate_event = torch.cuda.Event()
        self.shared_down_event = torch.cuda.Event()
        self.entry_events = (torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event())

    def post_load_weights(self) -> None:
        self.routed_experts.post_load_weights()
        # Every shared-expert scratch size up front: a later, larger one would free buffers a graph captured.
        shared_expert_kernel.reserve(self.gate.weight.device, SHARED_CTAS, SHARED_MAX_ROWS)

    def mix_out(self, rows: int) -> Optional[MixSlot]:
        """The slot the pre-MoE mix writes this layer's input into when ``moe.mix_latent`` runs at ``rows``, else
        None (the mix's plain buffer)."""
        if not (1 <= rows <= MIX_MAX_ROWS and fgs.on(EDGE_MIX_LATENT, rows)):
            return None
        slots = self._chain.mix(self.gate.weight.device)
        mine, prev = _slots_of(self._ordinal, self._chain.count)
        return MixSlot(
            slots.x[mine][:rows],
            (
                slots.x[prev],
                slots.rows_used[mine : mine + 1],
                slots.rows_used[prev : prev + 1] if self._ordinal == 0 else None,
            ),
        )

    def forward(
        self, hidden_states: torch.Tensor, all_rank_num_tokens: Optional[List[int]] = None
    ) -> torch.Tensor:
        """``hidden_states [rows, 7168]`` BF16 -> the routed plus shared output ``[rows, 7168]`` BF16.
        ``all_rank_num_tokens``: every rank's token count this step."""
        counts = (
            list(all_rank_num_tokens)
            if all_rank_num_tokens is not None
            else [hidden_states.shape[0]]
        )
        if max(counts) <= MAX_TOKENS_PER_RANK:
            return self._forward_decode(hidden_states, counts)
        return self._forward_prefill(hidden_states, counts)

    def _forward_decode(self, x: torch.Tensor, counts: List[int]) -> torch.Tensor:
        m = x.shape[0]
        runtime_max = max(counts)
        device = x.device
        chain = self._chain
        bufs = chain.entry_buffers(device)
        ids, weights, xq, x_sf = bufs.ids[:m], bufs.weights[:m], bufs.x[:m], bufs.x_sf[:m]
        slots = chain.mix_slots
        slot_wait = slots is not None and fgs.on(EDGE_MIX_LATENT, m) and slots.holds(x)
        fused_router = m <= ROUTER_MAX_ROWS
        gate = self.gate
        multi_stream = do_multi_stream()

        def run_router() -> Optional[torch.Tensor]:
            if m == 0:
                return None
            if fused_router:
                k3_moe_router(
                    x,
                    gate.weight,
                    gate.e_score_correction_bias,
                    ids,
                    weights,
                    gate.routed_scaling_factor,
                )
                return None
            return F.linear(x.float(), gate.weight)

        def run_latent() -> None:
            k3_moe_latent_down(x, self.routed_expert_down_proj.weight, xq, x_sf, slot_wait)

        if m > ENTRY_UNDER_MAX_ROWS and (multi_stream or torch.cuda.is_current_stream_capturing()):
            fork, router_done, latent_done = self.entry_events
            router_stream, latent_stream = chain.entry_streams
            fork.record()
            with torch.cuda.stream(router_stream):
                fork.wait()
                router_logits = run_router()
                router_done.record()
            with torch.cuda.stream(latent_stream):
                fork.wait()
                run_latent()
                latent_done.record()
            router_done.wait()
            latent_done.wait()
        else:
            router_logits = run_router()
            run_latent()

        a2a = self.a2a.cute
        experts = self.routed_experts
        norm = self.routed_expert_norm

        def routed() -> torch.Tensor:
            route_ids, route_weights = ids, weights
            if router_logits is not None:
                route_weights, route_ids = noaux_tc_op(
                    router_logits,
                    gate.e_score_correction_bias,
                    1,
                    1,
                    TOP_K,
                    gate.routed_scaling_factor,
                )
                # The dispatch payload widths must match on every rank: the fused router's ranks send BF16 weights.
                route_ids, route_weights = (
                    route_ids.to(torch.int32),
                    route_weights.to(torch.bfloat16),
                )
            if multi_stream:
                self.shared_gate_event.record()
            recv_x, recv_sf, recv_ids, recv_w = k3_cute_dispatch(
                a2a, xq, x_sf, route_ids, route_weights, counts
            )
            rows = recv_x.shape[0]
            ws = chain.workspace(device, rows, experts.expert_size_per_partition, self._max_rows)
            act, act_sf, rows_used, rearm_prev = ws.act, ws.act_sf, None, None
            if 1 <= runtime_max <= FGS_MAX_ROWS and fgs.on(EDGE_FC1_FC2, runtime_max):
                pairs = chain.fc1_pair_slots(device, self._fc1_slot_rows)
                mine, prev = _slots_of(self._ordinal, chain.count)
                act, act_sf, rows_used = pairs.pair(mine)
                act, act_sf = act[: ws.act.shape[0]], act_sf[: ws.act.shape[0]]
                rearm_prev = pairs.pair(prev)
            topk_w = recv_w if recv_w.dtype == torch.bfloat16 else recv_w.to(torch.bfloat16)
            payload = a2a.combine_payload()
            weights_e = experts.expert_weights
            k3_moe_routing_plan(
                recv_ids, experts.slot_start, experts.expert_size_per_partition, ws.plan
            )
            k3_moe_fc1(
                recv_x,
                recv_sf.view(torch.uint8),
                weights_e,
                ws.plan,
                act,
                act_sf,
                rows_used is not None,
                rearm_prev,
            )
            k3_moe_fc2_finalize(act, act_sf, weights_e, ws.plan, topk_w, payload, ws.y, rows_used)
            if multi_stream:
                self.shared_down_event.record()
            inbox = (
                a2a.side is not None
                and runtime_max <= a2a.lamport_rows
                and fgs.on(EDGE_RECV_NORM, runtime_max)
            )
            out = torch.empty(m, LATENT, dtype=torch.bfloat16, device=device)
            return k3_cute_combine_norm(
                a2a, payload, norm.weight, norm.variance_epsilon, out, inbox
            )

        def shared() -> torch.Tensor:
            mlp = self.shared_experts
            if multi_stream:
                self.shared_gate_event.wait()
            if m == 0:
                return x.new_empty(0, MODEL_HIDDEN)
            if m <= SHARED_MAX_ROWS:
                h = torch.empty(m, mlp.intermediate_size, dtype=torch.bfloat16, device=device)
                k3_moe_shared_gate_up(x, mlp.gate_up_proj.weight, h, SHARED_CTAS, *self.caps)
                if multi_stream:
                    self.shared_down_event.wait()
                y = torch.empty(m, MODEL_HIDDEN, dtype=torch.bfloat16, device=device)
                return k3_moe_shared_down(h, mlp.down_proj.weight, y, SHARED_CTAS)
            h = situ_and_mul(F.linear(x, mlp.gate_up_proj.weight), *self.caps)
            if multi_stream:
                self.shared_down_event.wait()
            return F.linear(h, mlp.down_proj.weight)

        routed_out, shared_out = maybe_execute_in_parallel(
            routed,
            shared,
            self.moe_main_event,
            self.moe_shared_event,
            self.shared_stream,
            disable_on_compile=True,
        )
        out = torch.empty_like(shared_out)
        return k3_moe_latent_up(routed_out, self.routed_expert_up_proj.weight, out, shared_out)

    def _forward_prefill(self, x: torch.Tensor, counts: List[int]) -> torch.Tensor:
        router_logits = F.linear(x.float(), self.gate.weight)
        norm = self.routed_expert_norm

        def routed() -> torch.Tensor:
            routed_in = F.linear(x, self.routed_expert_down_proj.weight)
            y = self._routed_prefill(routed_in, router_logits, counts)
            y = rms_norm(y, norm.weight, norm.variance_epsilon)
            return F.linear(y, self.routed_expert_up_proj.weight)

        def shared() -> torch.Tensor:
            return self.shared_experts(x)

        routed_out, shared_out = maybe_execute_in_parallel(
            routed,
            shared,
            self.moe_main_event,
            self.moe_shared_event,
            self.shared_stream,
            disable_on_compile=True,
        )
        return routed_out + shared_out

    def _routed_prefill(
        self, x: torch.Tensor, router_logits: torch.Tensor, counts: List[int]
    ) -> torch.Tensor:
        """The routed latent of this rank's rows over the one-sided all-to-all: a rank without rows makes every rank
        pad its rows to the largest count (zero rows), and the call runs in ``ceil(ranks x largest count /
        moe_max_num_tokens)`` chunks, each rank's rows split alike."""
        rows = x.shape[0]
        max_rows = max(counts)
        rows_per_rank = counts
        if any(c == 0 for c in counts):
            rows_per_rank = [max_rows] * len(counts)
            if rows < max_rows:
                pad = max_rows - rows
                x = torch.cat([x, x.new_zeros((pad, x.shape[1]))], dim=0)
                router_logits = torch.cat(
                    [router_logits, router_logits.new_zeros((pad, router_logits.shape[1]))], dim=0
                )
        chunks = (
            len(rows_per_rank) * max_rows + self.moe_max_num_tokens - 1
        ) // self.moe_max_num_tokens
        if chunks == 1:
            out = self._routed_chunk(x, router_logits, rows_per_rank)
        else:
            plan = chunk_plan(chunks, rows_per_rank, self.ep_rank)
            x_chunks = x.split(plan.sizes)
            logit_chunks = router_logits.split(plan.sizes)
            outputs = []
            for c in range(chunks):
                # An empty chunk runs the first chunk's rows again; its output is dropped.
                own = c if plan.used[c] else 0
                y = self._routed_chunk(x_chunks[own], logit_chunks[own], plan.exchange_rows[c])
                if plan.used[c]:
                    outputs.append(y)
            out = torch.cat(outputs)
        return out[:rows]

    def _routed_chunk(
        self, x: torch.Tensor, router_logits: torch.Tensor, rows_per_rank: List[int]
    ) -> torch.Tensor:
        """One exchange: routing, MXFP8 quantization, dispatch, this rank's experts written into the combine payload,
        combine."""
        experts = self.routed_experts
        gate = self.gate
        weights, ids = noaux_tc_op(
            router_logits, gate.e_score_correction_bias, 1, 1, TOP_K, gate.routed_scaling_factor
        )
        ids = ids.to(torch.int32)
        weights = weights.to(torch.bfloat16)
        x_fp8, x_sf = mxfp8_quantize(x, False, INPUT_HIDDEN_ALIGNMENT)
        x_sf = x_sf.view(x_fp8.shape[0], -1)
        recv_x, recv_sf, recv_ids, recv_w = self.a2a.dispatch(
            x_fp8, x_sf, ids, weights, rows_per_rank
        )
        output = self.a2a.combine_payload(self.moe_hidden_size, torch.bfloat16)
        k3_runner_moe(
            recv_x,
            recv_sf,
            recv_ids,
            recv_w,
            experts.w3_w1_weight,
            experts.w3_w1_weight_scale,
            experts.act_alpha,
            experts.act_beta,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.intermediate_size_padded,
            experts.intermediate_size_lean,
            experts.slot_start,
            experts.expert_size_per_partition,
            self.moe_max_num_tokens,
            True,
            output,
        )
        return self.a2a.combine(output, max(rows_per_rank), payload_in_workspace=True)


def mix_out(moe: K3MoE, rows: int) -> Optional[MixSlot]:
    """``moe.mix_out(rows)``: the pre-MoE mix's output slot of this MoE layer, or None."""
    return moe.mix_out(rows)


__all__ = [
    "K3MoE",
    "K3RoutedExperts",
    "MixSlot",
    "mix_out",
    "situ_caps",
]
