# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which fast paths a DEP rank of this target is built with, decided once at construction.

A DEP rank (attention data-parallel over 4, 8 or 16 ranks, the experts expert-parallel over
the same ranks) holds every attention head and one window of expert slots per MoE layer. Its
decode MoE call routes its own rows, maps each expert id to a slot of the static expert
placement (``placement.py``; the built-in load balancer's table), sends each row to the rank
holding that slot, runs the experts on the rows it received and sends the finalized partial
sums back (``moe.py``).

``FAST_PATHS`` names every lever of the target. A composition (``TargetPaths``) is the set
served at one ``CompositionKey`` (the GPU architecture and the attention-DP size), with the
topology it is written for (``DepTopology``: four GPUs per node, the ranks of the group on
``size / 4`` whole nodes). It applies to a decoding server only (``MUSESPARK_OPEN_LEVER__ROLE``
``gen`` or ``agg``) on an NVFP4 checkpoint, with or without speculative decoding (the drafter,
the sampler and the head run as built). A context server has no composition: the target
serves no context path, so it runs the built-in forward under ``modeling_v2="auto"``
(``NO_PATHS``) and raises under ``require``.

Every TEP fast path is unserved here (``known_levers`` lists them for the knob grammar only):
the TEP target's tensor-parallel families (``TP_ONLY_FAMILIES``: the pooled routing and
direct transports, the finalize all-reduce transports, the replicated experts and their
census, the prologue, the projection publish and gathers, the post-attention hops, the
replicated embedding and the sharded head and samplers) have no meaning on a rank that runs
whole attention on its own requests, and a knob that sets one ``on`` raises ("does not
serve").

The levers of this target are on only through their switch (``KNOB_ONLY``), which sets every
lever knob: ``MUSESPARK_OPEN_DEP_FAST_PATHS=on`` turns on every lever of ``FAST_PATHS``
(``master_snapshot``), and ``MUSESPARK_OPEN_DEP_DRAFT_GLUE_FOLD=off`` then leaves out the
glue region's drafter folds. The per-lever knobs ``MUSESPARK_OPEN_LEVER_DEP_*`` are retired
and raise. The MoE levers change
the MoE call's numerics (lossless-numeric: the fused pre-expert quantization, the FP32 routing
weights, the finalize store), and their accuracy gate (the one-node ``dep_ep4_decode`` L3
against the built-in DEP4 call, then golden AL and GSM8K on the deployed config) has not run.
The attention levers (``ATTENTION_PATHS``, ``attention.py``) change the full-attention decode
FMHA's numerics (a KV-split merge; ``multi_request_split_kv``'s E4M3 P and FP16 partials); their
gate is golden AL and GSM8K on the deployed config. The levers of ``BITWISE_PATHS`` change no
value: ``dep_preattn_prep`` runs the decode step's pre-attention prep as one op whose outputs
are the built-in chain's bits, ``dep_router_overlap`` runs the router on a side stream,
``dep_logits_bf16`` drops the target logits' separate FP32 widening copy, ``dep_prep_append``
(with ``dep_prep_append_swa`` on the sliding-window layers too) writes the generation
preprocess outputs in the decode prep, ``dep_cute_experts`` runs the decode expert call on
CuTe DSL kernels whose rows are the built-in op's bits.
Without the switch a DEP rank runs the built-in model with the placement check of ``weights.py``.

Agreement over the TP group (the attention-DP ranks), with the TEP target's
``agreed_union`` / ``agreed_install``: the composition decision first, in one collective every
rank enters whatever its own decision, then the plan, then each install.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch.retired_env import check_retired_env
from tensorrt_llm.logger import logger

from ._tep import levers as _levers
from ._tep import tep_dispatch as _tep_dispatch

#: The log tag of this target.
TAG = "[musespark_open dep]"

#: GPUs per node: one compute tray of an NVL72 rack.
GPUS_PER_NODE = 4

#: The attention-DP / expert-parallel sizes this target is written for.
RANKS: Tuple[int, ...] = (4, 8, 16)

#: The TEP target's tensor-parallel fast-path families. None is served here (every TEP name
#: is unserved); the list pins, by name, the families whose absence the design relies on, so
#: a rename on the TEP side shows up in this target's tests.
TP_ONLY_FAMILIES: Tuple[str, ...] = (
    "pool_into_route",
    "finalize_two_shot",
    "finalize_transport",
    "wide_finalize_transport",
    "wide_moe_allreduce",
    "replicated_experts",
    "hot_replicas",
    "half_window_experts",
    "three_window_placement",
    "moe_prologue",
    "wide_prologue",
    "early_expert_ids",
    "projection_publish",
    "projection_gathers",
    "post_attention_hop",
    "wide_post_attention_hop",
    "multi_request_post_attention_hop",
    "replicated_embedding",
    "vocab_parallel_head",
    "rejection_sampler",
    "draft_head_sampled",
)


@dataclasses.dataclass(frozen=True)
class FastPath:
    """One lever of this target: what it changes, the levers it builds on, and when it installs.

    ``hook`` is ``construct`` (the shell's constructor, on the built model) or ``load``
    (after the weights load).
    """

    name: str
    summary: str
    hook: str
    depends_on: Tuple[str, ...] = ()


#: Every fast path of this target.
FAST_PATHS: Tuple[FastPath, ...] = (
    FastPath(
        "dep_decode_moe",
        "a decode MoE call as one target-owned sequence: router and routing on the rank's own "
        "rows, the static slot route of the expert placement, pool, dispatch, the built-in "
        "experts over the rank's slot window on the received rows, finalize, combine, unpool",
        "construct",
    ),
    FastPath(
        "dep_expert_quant",
        "the pre-expert RMSNorm fused with the NVFP4 quantization (linear block scales) ahead "
        "of the dispatch, as a TEP4 rank runs it",
        "construct",
        ("dep_decode_moe",),
    ),
    FastPath(
        "dep_finalize_into_combine",
        "the sparse-slot finalize stores the BF16 partial sums straight into the one-sided "
        "combine's payload region; the combine skips its staging copy",
        "construct",
        ("dep_decode_moe",),
    ),
    FastPath(
        "dep_decode_fmha",
        "the full-attention layers' decode steps on flashinfer's trtllm-gen decode FMHA "
        "(selected in front of the built-in FMHA libraries), whose KV split follows "
        "TRTLLM_GEN_DECODE_SM_SCALE; the sliding-window layers keep the built-in selection",
        "construct",
    ),
    FastPath(
        "dep_full_attention_mr",
        "the full-attention layers' decode FMHA of steps of 2 to 32 sequences as "
        "multi_request_split_kv over four head groups of 4 KV heads (128 pseudo-requests at "
        "most): balanced page-split partials and a combine",
        "construct",
        ("dep_decode_fmha",),
    ),
    FastPath(
        "dep_preattn_prep",
        "a decode step's pre-attention prep (the query / gate split, the weightless per-head "
        "query and key RMSNorms, the query pre-scale, the interleaved RoPE and the fused-QKV "
        "concat) as the TEP target's preattn_prep op, one launch per layer",
        "construct",
    ),
    FastPath(
        "dep_router_overlap",
        "the decode MoE call's router GEMM, routing and slot route on a side stream, beside "
        "the pool projection and the pre-expert quantization on the layer's stream",
        "construct",
        ("dep_decode_moe",),
    ),
    FastPath(
        "dep_logits_bf16",
        "the target LM head's BF16 logits go straight into the soft-cap kernel, which widens "
        "them as it loads, instead of through a separate FP32 copy",
        "construct",
    ),
    FastPath(
        "dep_dense_gemm_pin",
        "the decode step's QKV, attention output, pool and unpool projections at the row counts "
        "of the pin table on pinned split-K-1 cuBLASLt algorithms, bitwise F.linear's "
        "(dense_pin.py)",
        "construct",
    ),
    FastPath(
        "dep_finalize_skip_pad",
        "the sparse-slot finalize into the combine payload leaves the padding rows (no local "
        "expert; no reader reads them) unwritten (finalize_pad.py)",
        "construct",
        ("dep_finalize_into_combine",),
    ),
    FastPath(
        "dep_router_feed",
        "the post-attention residual join also writes the MoE input widened to FP32 in its "
        "kernel, and the router's FP32 path reads it instead of a separate cast (router_feed.py)",
        "construct",
        ("dep_decode_moe",),
    ),
    FastPath(
        "dep_prep_append",
        "the full-attention layers' decode preprocess (FP8 K/V append, E4M3 query, FMHA scale "
        "words, cumulative query lengths) written by the decode prep as the TEP target's "
        "multi_request_prep_append op; the generation preprocess launches are skipped "
        "(prep_fold.py)",
        "construct",
        ("dep_preattn_prep", "dep_decode_fmha"),
    ),
    # Installed after the weights load (the kernels compile over the loaded weight tensors),
    # before any graph capture.
    FastPath(
        "dep_cute_experts",
        "the decode MoE call's experts over the rank's slot window on the Rubin CuTe DSL grouped "
        "GEMMs at tile 128 (moe_sort, gather + FC1 + SwiGLU + NVFP4, FC2), reading the layer's "
        "TRTLLM-gen weight tensors; the BF16 layers keep the built-in call (cute_experts.py)",
        "load",
        ("dep_decode_moe",),
    ),
    # Launch options of dep_cute_experts' kernels, installed with it.
    FastPath(
        "dep_cute_pdl",
        "dep_cute_experts' FC1 kernel triggers its dependent right after its grid-dependency wait "
        "and the FC2 kernel launches with PDL after an L2 prefetch of its first weight k-tiles, "
        "so FC2's prologue overlaps FC1's last wave; the same rows (cute_experts.py)",
        "load",
        ("dep_cute_experts",),
    ),
    # A per-M-tile hand-off between dep_cute_pdl's kernels, installed with them.
    FastPath(
        "dep_cute_handoff",
        "dep_cute_pdl's FC2 kernel reads each M tile as soon as the FC1 kernel has stored it "
        "(a release / acquire counter per M tile) instead of after the whole FC1 grid, so FC2 "
        "tiles run on the SMs FC1's last wave leaves; the same rows (cute_experts.py)",
        "load",
        ("dep_cute_pdl",),
    ),
    FastPath(
        "dep_prep_append_swa",
        "dep_prep_append on the sliding-window layers too: flashinfer's trtllm-gen FMHA in front "
        "of their libraries (a trtllm-gen sliding-window kernel, as the built-in selection "
        "launches; the same output bits), and their decode preprocess written by the decode "
        "prep (prep_fold.py)",
        "construct",
        ("dep_prep_append",),
    ),
    # The decode-step megakernel regions (``mk/``): the front projections of a decoder layer,
    # its full-attention decode and the step-level glue outside the layers. Each region and
    # sub-lever is installed by ``mk_<region>.py`` (``mk/registry.py``).
    FastPath(
        "dep_mk_front_prep",
        "the QKV projection and the folded decode prep (dep_prep_append's multi_request_prep_append) of "
        "a folded layer as one elected 2-CTA pair GEMM whose epilogue writes the prep's outputs; bitwise "
        "the unfused path's at every taken row count (mk/front/prep_fuse.py)",
        "construct",
        ("dep_prep_append",),
    ),
    # An instruction and store form of dep_mk_front_prep's kernel, chosen when it compiles
    # after the weights load.
    FastPath(
        "dep_mk_front_prep_x2",
        "dep_mk_front_prep's epilogue with each adjacent element pair rounded to BF16 by one "
        "cvt.rn.bf16x2.f32, its FP32 multiplies, adds and FMAs as .f32x2 pairs, and its stores "
        "staged through shared memory and issued row-contiguous: the same operations in the same "
        "order on the same values and the same bytes to the same addresses, proven bitwise against "
        "the projection and the op like the lever (mk/front/prep_fuse.py)",
        "construct",
        ("dep_mk_front_prep",),
    ),
    FastPath(
        "dep_mk_front_join",
        "a decode layer's FFN-side residual join with the next prenorm as dep_mk_join2, a one-round-trip "
        "latency kernel that lets the next QKV + prep launch start under it and whose outputs are the "
        "built-in Triton kernel's bits, proven on the device after the weights load (mk/front/join_fast.py)",
        "construct",
    ),
    FastPath(
        "dep_mk_attn",
        "the megakernel attention region: the full-attention split-KV kernel with its combine "
        "on the call's own operands",
        "construct",
    ),
    FastPath(
        "dep_mk_glue",
        "the megakernel step-level glue: the step's launches outside the layer regions (the "
        "draft head's shard top-k) in fewer kernels with the same values",
        "construct",
    ),
    FastPath(
        "dep_mk_glue_draft",
        "dep_mk_glue with the drafter folds that move a rounding point",
        "construct",
        ("dep_mk_glue",),
    ),
)

#: The name of every fast path.
FAST_PATH_NAMES: FrozenSet[str] = frozenset(path.name for path in FAST_PATHS)

_BY_NAME: Dict[str, FastPath] = {path.name: path for path in FAST_PATHS}

#: Every lever of this target and the levers it builds on, in ``FAST_PATHS`` order.
DEPENDS_ON: Mapping[str, Tuple[str, ...]] = {path.name: path.depends_on for path in FAST_PATHS}

_UNGATED = (
    "lossless-numeric (fused pre-expert quantization, FP32 routing weights across the "
    "transport, the finalize's BF16 store): on only by its knob until the dep_ep4_decode L3 "
    "and the deployed config's golden AL and GSM8K gates hold"
)

_UNGATED_ATTENTION = (
    "numeric (the decode FMHA's KV-split merge; multi_request_split_kv's E4M3 P and FP16 "
    "partials): on only by its knob until the deployed config's golden AL and GSM8K gates hold"
)

_BITWISE = (
    "bit-identical to the built-in decode step (the same values from fewer launches, or the "
    "same kernels on two streams): on only by its knob, like every lever of this target"
)

_PINNED = (
    "bitwise (split-K-1 cuBLASLt algorithms whose products dense_pin.check proves equal to "
    "F.linear's on the device at install): on only by its knob"
)

#: The attention levers of this target (``attention.py``).
ATTENTION_PATHS: FrozenSet[str] = frozenset({"dep_decode_fmha", "dep_full_attention_mr"})

#: The levers of this target that change no value: ``dep_preattn_prep`` (``attention.py``),
#: ``dep_router_overlap`` (``moe.py``), ``dep_logits_bf16`` (``logits.py``),
#: ``dep_finalize_skip_pad`` (``finalize_pad.py``; no value any reader reads),
#: ``dep_router_feed`` (``router_feed.py``), ``dep_prep_append`` (``prep_fold.py``:
#: the built-in preprocess's bytes, written by the prep), ``dep_prep_append_swa`` (the same
#: on the sliding-window layers, whose FMHA library change gives the same output bits on decode
#: steps whose host-side maximum KV length is past the window, as every captured decode graph's
#: is; ``prep_fold.py``) and ``dep_cute_experts`` with its launch options (``cute_experts.py``:
#: the built-in expert op's rows from other kernels).
BITWISE_PATHS: FrozenSet[str] = frozenset(
    {
        "dep_preattn_prep",
        "dep_router_overlap",
        "dep_logits_bf16",
        "dep_finalize_skip_pad",
        "dep_router_feed",
        "dep_prep_append",
        "dep_prep_append_swa",
        "dep_cute_experts",
        "dep_cute_pdl",
        "dep_cute_handoff",
    }
)

#: The dense projection levers of this target (``dense_pin.py``).
DENSE_PATHS: FrozenSet[str] = frozenset({"dep_dense_gemm_pin"})

#: The megakernel region levers (``mk/``), and the region each belongs to (its installer
#: module ``mk_<region>.py``).
MK_REGIONS: Tuple[str, ...] = ("front", "attn", "glue")
MK_PATHS: FrozenSet[str] = frozenset(name for name in FAST_PATH_NAMES if name.startswith("dep_mk_"))


def mk_region(name: str) -> str:
    """The region of megakernel lever ``name`` (``dep_mk_<region>[_<sub>]``).

    Raises:
        KeyError: for a name that is not a megakernel lever.
    """
    if name not in MK_PATHS:
        raise KeyError(f"{TAG} not a megakernel lever: {name!r}")
    return name[len("dep_mk_") :].split("_", 1)[0]


_MK = (
    "megakernel region: on only through MUSESPARK_OPEN_DEP_FAST_PATHS; a region lever changes "
    "no value (bit-identical to the built-in decode step), a sub-lever that moves a rounding "
    "point needs the deployment's accuracy gates"
)

#: Levers of this target that are on only by their knob: no TEP rule exists for them, and
#: the numeric ones have no accuracy gate yet (the dense pins are bitwise, but a new lever of
#: a served shell still starts off).
KNOB_ONLY: Mapping[str, str] = {
    name: (
        _BITWISE
        if name in BITWISE_PATHS
        else _UNGATED_ATTENTION
        if name in ATTENTION_PATHS
        else _PINNED
        if name in DENSE_PATHS
        else _MK
        if name in MK_PATHS
        else _UNGATED
    )
    for name in FAST_PATH_NAMES
}


def closure(names: Iterable[str]) -> FrozenSet[str]:
    """``names`` and every fast path they build on, transitively.

    Raises:
        KeyError: for a name that is not a fast path of this target.
    """
    seen = set()
    stack = list(names)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(_BY_NAME[name].depends_on)
    return frozenset(seen)


@functools.lru_cache(maxsize=None)
def known_levers() -> Mapping[str, Tuple[str, ...]]:
    """The registry the knob grammar reads: this target's levers (``DEPENDS_ON``), then every
    TEP fast path name, served nowhere here."""
    tep_names = sorted(_tep_dispatch.FAST_PATH_NAMES - FAST_PATH_NAMES)
    return {**DEPENDS_ON, **{name: () for name in tep_names}}


@dataclasses.dataclass(frozen=True)
class DepTopology:
    """Attention data parallelism over ``ranks`` ranks on ``ranks / GPUS_PER_NODE`` whole nodes,
    the experts expert-parallel over the same ranks (one slot window each)."""

    ranks: int
    description: str

    def holds(self, mapping: Any) -> bool:
        """Whether ``mapping`` is this DEP layout on whole nodes of four GPUs."""
        if mapping is None or getattr(mapping, "gpus_per_node", None) != GPUS_PER_NODE:
            return False
        if not getattr(mapping, "enable_attention_dp", False):
            return False
        if int(getattr(mapping, "tp_size", 1)) != self.ranks:
            return False
        if int(getattr(mapping, "moe_ep_size", 1)) != self.ranks:
            return False
        if int(getattr(mapping, "moe_tp_size", 1)) != 1:
            return False
        if int(getattr(mapping, "pp_size", 1)) != 1 or int(getattr(mapping, "cp_size", 1)) != 1:
            return False
        group = list(getattr(mapping, "tp_group", ()) or ())
        if len(group) != self.ranks:
            return False
        nodes: Dict[int, int] = {}
        for rank in group:
            nodes[rank // GPUS_PER_NODE] = nodes.get(rank // GPUS_PER_NODE, 0) + 1
        return len(nodes) == self.ranks // GPUS_PER_NODE and all(
            count == GPUS_PER_NODE for count in nodes.values()
        )


#: The DEP layouts: one node, two nodes, four nodes of one NVLink domain.
ONE_NODE_DEP4 = DepTopology(4, "attention DP 4 and EP 4 on one node of 4")
TWO_NODE_DEP8 = DepTopology(8, "attention DP 8 and EP 8 on two nodes of 4")
FOUR_NODE_DEP16 = DepTopology(16, "attention DP 16 and EP 16 on four nodes of 4")


def describe_topology(mapping: Any) -> str:
    """The topology facts ``DepTopology.holds`` reads, in words."""
    if mapping is None:
        return "no mapping"
    group = list(getattr(mapping, "tp_group", ()) or ())
    nodes = len({rank // GPUS_PER_NODE for rank in group}) if group else 0
    return (
        f"{getattr(mapping, 'gpus_per_node', None)} GPUs per node, tp {mapping.tp_size} over "
        f"{nodes} node(s), attention DP {bool(getattr(mapping, 'enable_attention_dp', False))}, "
        f"moe_ep {getattr(mapping, 'moe_ep_size', None)}, moe_tp "
        f"{getattr(mapping, 'moe_tp_size', None)}"
    )


#: What a composition is keyed by: the GPU architecture as an SM number and the
#: tensor-parallel size (the attention-DP group size here).
CompositionKey = Tuple[int, int]

sm_of = _tep_dispatch.sm_of
nvfp4_checkpoint = _tep_dispatch.nvfp4_checkpoint


@dataclasses.dataclass(frozen=True)
class TargetPaths:
    """A composition: the fast paths served at one ``CompositionKey``, closed under
    ``depends_on``, and the topology they are written for.

    Raises:
        ValueError: at construction, for a name that is not a fast path or a fast path
            whose dependency is not served.
    """

    served: FrozenSet[str]
    topology: DepTopology

    def __post_init__(self) -> None:
        unknown = sorted(set(self.served) - FAST_PATH_NAMES)
        if unknown:
            raise ValueError(f"{TAG} not fast paths: {unknown}")
        missing = sorted(closure(self.served) - set(self.served))
        if missing:
            raise ValueError(f"{TAG} a served fast path builds on unserved {missing}")


@dataclasses.dataclass(frozen=True)
class Plan:
    """The levers a model is built with: a whole composition's table, or none (``NO_PATHS``).

    ``levers`` is the table ``compose`` resolved (None for ``NO_PATHS`` and for a plan built
    from names); ``rank0`` whether this rank logs the per-deployment lines; ``composed``
    whether the deployment has a composition (a composed plan can hold no fast path: every
    lever is knob-only).

    Raises:
        ValueError: at construction, for a name that is not a fast path or a fast path
            whose dependency is not in the plan.
    """

    paths: FrozenSet[str] = frozenset()
    levers: Optional[Any] = dataclasses.field(default=None, compare=False)
    rank0: bool = dataclasses.field(default=True, compare=False)
    composed: bool = dataclasses.field(default=False, compare=False)
    #: Lever -> (installed, why not), as the installers reported (``installed``).
    reports: Dict[str, Tuple[bool, str]] = dataclasses.field(
        default_factory=dict, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        unknown = sorted(set(self.paths) - FAST_PATH_NAMES)
        if unknown:
            raise ValueError(f"{TAG} not fast paths: {unknown}")
        missing = sorted(closure(self.paths) - set(self.paths))
        if missing:
            raise ValueError(f"{TAG} a fast path of the plan builds on {missing}, not in it")

    def enabled(self, path: str) -> bool:
        """Whether ``path`` is one of the plan's fast paths.

        Raises:
            KeyError: for a name that is not a fast path of this target.
        """
        if path not in FAST_PATH_NAMES:
            raise KeyError(f"{TAG} not a fast path: {path!r}")
        return path in self.paths

    def installed(self, name: str, ok: bool, why: str = "") -> None:
        """An installer's report on lever ``name``.

        A refusal of a lever its knob set ``on`` raises; any other refusal is a warning.

        Raises:
            ValueError: for a refusal of a lever set ``on`` by its knob.
        """
        self.reports[name] = (bool(ok), why)
        if ok:
            return
        decision = self.levers.decisions.get(name) if self.levers is not None else None
        message = f"{TAG} lever {name} is not installed: {why}"
        if decision is not None and decision.source == "knob":
            raise ValueError(f"{message} ({FAST_PATHS_KNOB}=on)")
        if self.rank0:
            logger.warning(f"{message}; the model runs without it")

    def report(self) -> str:
        """The installed lever table as one JSON line (``levers.LeverTable.as_json``)."""
        if self.levers is None:
            return "{}"
        return self.levers.as_json({name: ok for name, (ok, _) in self.reports.items()})

    def __bool__(self) -> bool:
        return bool(self.paths)

    def describe(self) -> str:
        """The plan's fast paths in ``FAST_PATHS`` order, for the log line."""
        names = [path.name for path in FAST_PATHS if path.name in self.paths]
        return f"{len(names)} fast paths: {', '.join(names)}" if names else "no fast path"


#: The plan of a deployment with no composition.
NO_PATHS = Plan()


def plan_of(*names: str) -> Plan:
    """The plan of ``names`` and every fast path they build on."""
    return Plan(closure(names), composed=True)


@dataclasses.dataclass(frozen=True)
class DepDeployment(_levers.Deployment):
    """The ``levers.Deployment`` of a DEP rank: also the (query, KV) heads every rank runs."""

    heads: Tuple[int, int] = (0, 0)

    def describe(self) -> str:
        return (
            f"sm{self.sm} dep{self.tp}, {self.role.value} ({self.role_source}), max_batch_size "
            f"{_count(self.max_batch_size)} per rank, max_num_tokens "
            f"{_count(self.max_num_tokens)} per rank, {self.heads[0]} / {self.heads[1]} heads per "
            "rank"
        )

    def as_dict(self) -> dict:
        out = super().as_dict()
        out.update(attention_dp=True, heads=list(self.heads))
        return out


def _count(value: Optional[int]) -> str:
    return "unknown" if value is None else str(value)


def structural_rules(
    served: FrozenSet[str], deployment: DepDeployment, knob_modes: Mapping[str, str]
) -> Mapping[str, str]:
    """What a DEP rank's knobs exclude: each served ``KNOB_ONLY`` lever whose knob is not
    ``on``, and why. Pure."""
    return {
        name: why
        for name, why in KNOB_ONLY.items()
        if name in served and knob_modes.get(name) != _levers.ON
    }


#: The server roles a composition applies to: the ones that run decode steps.
DECODING_ROLES = (_levers.Role.GEN.value, _levers.Role.AGG.value)


def composition(
    model_config: Any,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
    snapshot: Mapping[str, str],
) -> Optional[TargetPaths]:
    """The composition this rank is served with, or None. Pure: reads its arguments only.

    A decoding server (the role hint ``levers.ROLE_KNOB`` is ``gen`` or ``agg`` in
    ``snapshot``) on an NVFP4 checkpoint, at a key and topology of ``compositions``.
    """
    if _levers.role_hint(snapshot) not in DECODING_ROLES:
        return None
    mapping = getattr(model_config, "mapping", None)
    if mapping is None or not nvfp4_checkpoint(model_config):
        return None
    served = compositions.get((sm_of(compute_capability), int(mapping.tp_size)))
    if served is None or not served.topology.holds(mapping):
        return None
    return served


def served_compositions(compositions: Mapping[CompositionKey, TargetPaths]) -> str:
    """The compositions this target serves, in words."""
    keys = (
        ", ".join(
            f"sm{sm} tp {tp} as {compositions[sm, tp].topology.description}"
            for sm, tp in sorted(compositions)
        )
        or "none"
    )
    return f"{keys}, on a decoding server ({_levers.ROLE_KNOB}=gen or agg) and an NVFP4 checkpoint"


def unserved_reason(
    model_config: Any,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
    snapshot: Mapping[str, str],
) -> str:
    """Why ``composition`` found none for this deployment, naming every fact it read."""
    mapping = getattr(model_config, "mapping", None)
    arch = "no CUDA device" if compute_capability is None else f"sm{sm_of(compute_capability)}"
    return (
        f"{arch}, {describe_topology(mapping)}, role hint {_levers.role_hint(snapshot)}, NVFP4 "
        f"checkpoint {nvfp4_checkpoint(model_config)}; the fast paths are served at "
        + served_compositions(compositions)
    )


@dataclasses.dataclass(frozen=True)
class Decision:
    """The composition the ranks are served with, as they agreed (``agreed_composition``)."""

    served: Optional[TargetPaths]
    reason: str = ""
    split: bool = False


def _decision_key(model_config: Any, compute_capability: Optional[Tuple[int, int]], served) -> str:
    if served is None:
        return "none"
    return f"sm{sm_of(compute_capability)} tp{int(model_config.mapping.tp_size)}"


#: The prefix of a rank's composition key carried through the agreement.
_COMPOSITION = "composition: "


def agreed_composition(
    model_config: Any,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
    snapshot: Mapping[str, str],
) -> Decision:
    """The composition decision every rank of the TP group agrees on (collective).

    Every rank calls it once, at the same point (the shell's constructor, before the built-in
    constructor). Ranks that disagree all get ``Decision(None, split=True)``.
    """
    served = composition(model_config, compositions, compute_capability, snapshot)
    mapping = getattr(model_config, "mapping", None)
    key = _decision_key(model_config, compute_capability, served)
    everyone = agreed_union(mapping, [_COMPOSITION + key])
    if len(everyone) != 1:
        return Decision(
            None, f"the ranks disagree on the composition ({'; '.join(everyone)})", True
        )
    if served is None:
        return Decision(
            None, unserved_reason(model_config, compositions, compute_capability, snapshot)
        )
    return Decision(served)


#: The switch of this target's decode fast paths. ``on`` (or ``1``) builds a DEP rank with
#: every lever of ``FAST_PATHS``, as if each lever knob were ``on``; unset, empty, ``off`` or
#: ``0`` builds none, and the rank runs the built-in model. It changes numerics: the MoE levers
#: (fused pre-expert quantization, FP32 routing weights, the finalize store) and the attention
#: levers (``ATTENTION_PATHS``: a KV-split merge with E4M3 P and FP16 partials) move rounding
#: points, and most other levers build on them. ``off`` is the reference.
FAST_PATHS_KNOB = "MUSESPARK_OPEN_DEP_FAST_PATHS"
#: The drafter folds of the glue region (``dep_mk_glue_draft``: a BF16 MMA with another
#: accumulation order). It acts only under ``FAST_PATHS_KNOB=on``: unset, empty, ``on`` or
#: ``1`` keeps the lever, ``off`` or ``0`` leaves it out (nothing builds on it). It changes
#: numerics; ``off`` is the reference.
DRAFT_GLUE_FOLD_KNOB = "MUSESPARK_OPEN_DEP_DRAFT_GLUE_FOLD"
#: The lever ``DRAFT_GLUE_FOLD_KNOB`` selects.
DRAFT_GLUE_FOLD = "dep_mk_glue_draft"
#: The prefix of the retired per-lever knobs of this target (``MUSESPARK_OPEN_LEVER_DEP_*``).
RETIRED_LEVER_PREFIX = _levers.PREFIX + "DEP_"


def _switch(environ: Mapping[str, str], name: str, default: bool) -> bool:
    raw = environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in (_levers.ON, "1"):
        return True
    if raw in (_levers.OFF, "0"):
        return False
    raise ValueError(f"{TAG} {name}={environ[name]!r}: expected on or off")


def selected_fast_paths(environ: Optional[Mapping[str, str]] = None) -> FrozenSet[str]:
    """The levers ``FAST_PATHS_KNOB`` and ``DRAFT_GLUE_FOLD_KNOB`` select in ``environ``.

    ``environ`` defaults to ``os.environ``. The set is closed under ``depends_on``.

    Raises:
        ValueError: for a value outside on / off.
    """
    environ = os.environ if environ is None else environ
    fold = _switch(environ, DRAFT_GLUE_FOLD_KNOB, True)
    if not _switch(environ, FAST_PATHS_KNOB, False):
        return frozenset()
    return frozenset(name for name in FAST_PATH_NAMES if fold or name != DRAFT_GLUE_FOLD)


def master_snapshot(
    snapshot: Mapping[str, str], environ: Optional[Mapping[str, str]] = None
) -> Dict[str, str]:
    """``snapshot`` (``levers.environment``) with the lever knobs the switches select set ``on``.

    The resolver, the TP agreement and the installers then read the result as they read lever
    knobs: every selected lever resolves from the ``knob`` source.

    Raises:
        RetiredEnvError: when ``snapshot`` sets a retired ``MUSESPARK_OPEN_LEVER_DEP_*`` knob.
        ValueError: as ``selected_fast_paths``.
    """
    check_retired_env(
        {},
        snapshot,
        prefixes={
            RETIRED_LEVER_PREFIX: f"{FAST_PATHS_KNOB}=on (and {DRAFT_GLUE_FOLD_KNOB}=off to "
            f"leave out {DRAFT_GLUE_FOLD})"
        },
        context=TAG,
    )
    out = dict(snapshot)
    for name in selected_fast_paths(environ):
        out[_levers.knob_name(name)] = _levers.ON
    return out


def lever_environment() -> Mapping[str, str]:
    """The lever environment as this rank sees it now: the ``MUSESPARK_OPEN_LEVER_*``
    snapshot with the levers ``FAST_PATHS_KNOB`` selects (``master_snapshot``)."""
    return master_snapshot(_levers.environment())


def require_served(
    model_config: Any,
    mode: ModelingV2Mode,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
    snapshot: Optional[Mapping[str, str]] = None,
    decision: Optional[Decision] = None,
) -> None:
    """Raise under ``require`` when the deployment has no composition; before any construction.

    Raises:
        ValueError: under ``modeling_v2="require"`` when the agreed decision has no
            composition (on every rank alike).
    """
    if mode is not ModelingV2Mode.REQUIRE:
        return
    snapshot = lever_environment() if snapshot is None else snapshot
    if decision is None:
        decision = agreed_composition(model_config, compositions, compute_capability, snapshot)
    if decision.served is None:
        raise ValueError(
            f"modeling_v2='require': {TAG} serves no fast path for this deployment: "
            + decision.reason
        )


def deployment_of(
    model_config: Any, compute_capability, engine_facts: Any, snapshot: Mapping[str, str]
) -> DepDeployment:
    """The ``DepDeployment`` of a rank: its mapping and shape, the device and the engine.

    The arena is ``levers.Arena.NONE``: no drafter lever exists here (the drafter, if any,
    runs as built).

    Raises:
        ValueError: as ``levers.role_of``.
    """
    major, minor = compute_capability
    role, source = _levers.role_of(snapshot, getattr(engine_facts, "disaggregated", None))
    mapping = model_config.mapping
    pretrained = model_config.pretrained_config
    return DepDeployment(
        sm=10 * int(major) + int(minor),
        tp=int(mapping.tp_size),
        max_batch_size=getattr(engine_facts, "max_batch_size", None),
        max_num_tokens=getattr(engine_facts, "max_num_tokens", None),
        role=role,
        role_source=source,
        arena=_levers.Arena.NONE,
        facts=_levers.facts_of(snapshot),
        heads=(int(pretrained.num_attention_heads), int(pretrained.num_key_value_heads)),
    )


def _resolve(deployment: DepDeployment, served: FrozenSet[str], snapshot: Mapping[str, str]):
    knobs = _levers.parse_knobs(snapshot, known_levers())
    return _levers.resolve(
        deployment,
        served,
        structural_rules(served, deployment, knobs.modes),
        snapshot,
        known_levers(),
    )


def table_for(
    compositions: Mapping[CompositionKey, TargetPaths],
    sm: int,
    tp: int,
    heads: Tuple[int, int],
    max_batch_size: Optional[int],
    role: str,
    knobs: Optional[Mapping[str, str]] = None,
    max_num_tokens: Optional[int] = None,
    facts: Optional[Any] = None,
) -> Any:
    """The lever table ``compose`` resolves for a rank, without a model or a device.

    For tests and for reviewing a deployment's levers. ``role`` is a ``levers.Role`` value;
    ``knobs`` the lever environment (names under ``levers.PREFIX``).

    Raises:
        KeyError: for a key no composition serves.
        ValueError: as ``levers.resolve``.
    """
    served = compositions[(sm, tp)].served
    role = _levers.Role(role)
    deployment = DepDeployment(
        sm=sm,
        tp=tp,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        role=role,
        role_source=(
            "hint" if role in (_levers.Role.CTX, _levers.Role.GEN) else "no cache transceiver"
        ),
        arena=_levers.Arena.NONE,
        facts=facts or _levers.Facts(),
        heads=tuple(heads),
    )
    return _resolve(deployment, served, dict(knobs or {}))


#: The prefix of a rank's lever error carried through the agreement.
_LEVER_ERROR = "lever table: "


def agreed_install(mapping, install, refusals=(ValueError,)):
    """``install()``'s result, or its refusal raised on every rank of the TP group alike.

    The TEP target's agreement (``dispatch.agreed_install``), over the attention-DP ranks.
    """
    return _tep_dispatch.agreed_install(mapping, install, refusals)


def agreed_union(mapping, local: List[str]) -> List[str]:
    """Every item some rank of the TP group lists, the same list on every rank (collective).

    The TEP target's agreement (``dispatch.agreed_union``), over the attention-DP ranks.
    """
    return _tep_dispatch.agreed_union(mapping, local)


def compose(
    text_model: Any,
    model_config: Any,
    mode: ModelingV2Mode,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
    *,
    facts: Any = None,
    snapshot: Optional[Mapping[str, str]] = None,
    decision: Optional[Decision] = None,
) -> Plan:
    """The plan this rank is built with: its composition's lever table, or ``NO_PATHS``.

    Call after the built-in constructor and before anything is installed. Without a
    composition: ``NO_PATHS`` under ``auto``, a raise under ``require``. Otherwise the lever
    table, the lever environment and any rank's lever error, agreed over the TP group in one
    collective.

    Raises:
        ValueError: under ``require`` without a composition; under any mode for a lever
            error or ranks that disagree on the lever environment (on every rank alike).
    """
    snapshot = lever_environment() if snapshot is None else snapshot
    if decision is None:
        decision = agreed_composition(model_config, compositions, compute_capability, snapshot)
    served = decision.served
    mapping = getattr(model_config, "mapping", None)
    if served is None:
        require_served(
            model_config, mode, compositions, compute_capability, snapshot, decision=decision
        )
        notes = _levers.no_composition_notes(snapshot, known_levers())
        if decision.split:
            logger.warning(f"{TAG} {decision.reason}; every rank runs the built-in model")
        logger.info(
            f"{TAG} no fast path for this deployment ({decision.reason}); running the built-in "
            "model"
        )
        for note in notes:
            logger.info(f"{TAG} {note}")
        return NO_PATHS
    table = None
    local: List[str] = []
    try:
        deployment = deployment_of(model_config, compute_capability, facts, snapshot)
        table = _resolve(deployment, served.served, snapshot)
    except ValueError as error:
        local.append(f"{_LEVER_ERROR}{error}")
    tags = list(_levers.tagged(snapshot))
    agreed = agreed_union(mapping, local + tags)
    own = set(tags)
    split = [item for item in agreed if item.startswith(_levers.AGREEMENT_TAG) and item not in own]
    errors = [item[len(_LEVER_ERROR) :] for item in agreed if item.startswith(_LEVER_ERROR)]
    rank = int(getattr(mapping, "tp_rank", 0) or 0)
    composed = (
        f"{TAG} sm{sm_of(compute_capability)} dep{mapping.tp_size} rank {rank} on "
        f"{served.topology.description}"
    )
    if split:
        raise ValueError(
            f"{composed}: the ranks disagree on the lever environment: " + "; ".join(split)
        )
    if errors:
        raise ValueError(f"{composed}: " + "; ".join(errors))
    plan = Plan(table.paths(), levers=table, rank0=rank == 0, composed=True)
    logger.info(f"{composed}: {plan.describe()}")
    if plan.rank0:
        for line in table.describe():
            logger.info(f"{TAG} {line}")
        for warning in table.warnings:
            logger.warning(f"{TAG} lever warning: {warning}")
    return plan
