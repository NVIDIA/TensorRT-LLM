# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which fast paths a model of this target is built with, decided once at construction.

``FAST_PATHS`` names every fast path of the target, the shell hook that installs it
and the fast paths it builds on (``depends_on``). A composition (``TargetPaths``) is
the set of fast paths served at one ``CompositionKey`` -- the GPU architecture and the
speculative-decoding mode -- closed under ``depends_on``, with the GPU topology it was
validated on and the preconditions of the composition itself. The parallel layout is
fixed by the target's identity (attention data-parallel over eight ranks, experts
expert-parallel over the same eight), so it is not a key; ``composition`` still checks
it, with the topology, the speculative mode and the NVFP4 checkpoint. Those facts are
structural: a deployment that misses one has no composition, and runs the built-in
modules through the target under ``modeling_v2="auto"`` (``NO_PATHS``) or raises under
``require``. Nothing reads the environment to pick or trim a composition.

``compose`` then checks the public preconditions the planned fast paths and the
composition are written against (``PRECONDITIONS`` and the composition's own), once,
agreed over the TP group, which under attention data parallelism is all eight ranks. A
missing one, on any rank, raises ``ValueError`` naming each one, under ``auto`` as
under ``require``: a composition is never served in part and never dropped because of
a setting. The installers ask the resulting ``Plan`` per fast path (``Plan.enabled``).

A fast path enters a composition in its own commit, once its gates have passed; a
composition with no fast path is served (the built-in modules run through the
target's ``PrefillTarget`` and ``DecodeTarget``) and is the identity every later
fast path is measured against.
"""

from __future__ import annotations

import dataclasses
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
)

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.logger import logger

#: The log tag of this family.
TAG = "[musespark_open]"

#: The shell hooks a fast path can be installed from: ``construct`` (the shell's
#: constructor, on the built model: ``layers.CONSTRUCT_INSTALLERS``), ``load`` (after the
#: target weights load: ``weights.LOAD_INSTALLERS``) and ``executor`` (the executor
#: hooks the shell declares: ``runtime.EXECUTOR_INSTALLERS``).
HOOKS: Tuple[str, ...] = ("construct", "load", "executor")


@dataclasses.dataclass(frozen=True)
class FastPath:
    """One fast path: what it replaces, the shell hook that installs it, the paths it builds on.

    Raises:
        ValueError: at construction, for a hook that is not one of ``HOOKS``.
    """

    name: str
    summary: str
    hook: str
    depends_on: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.hook not in HOOKS:
            raise ValueError(
                f"{TAG} fast path {self.name!r}: hook {self.hook!r} is not one of {HOOKS}"
            )


#: Every fast path of this target. Each is added here, with its installer, in the commit
#: that adds it to a composition.
FAST_PATHS: Tuple[FastPath, ...] = (
    FastPath(
        "adp_context_admission",
        "every attention-DP rank holds its context requests (never a generation request) until "
        "each rank has a full context step or a limit is hit, so a burst runs as one full step "
        "per rank: the engine's RuntimeHooks.context_admission (runtime.AdpContextAdmission)",
        "executor",
    ),
    FastPath(
        "preattn_prep",
        "the pre-attention prep (Q/gate split, weightless Q/K RMSNorms, query pre-scale, GPT-J "
        "RoPE on the sliding-window layers, fused-QKV concat) in one launch per layer, bitwise "
        "the built-in unfused prep at every row count: the catalog preattn_prep "
        "(attention.Dep8Attention.preprocess_qkv)",
        "construct",
    ),
    FastPath(
        "attention_norm_gate",
        "the attention output's per-head RMSNorm and BF16 sigmoid gate as two target-owned ops, "
        "the built-in model's bands bitwise: norm_gate_retiled (16 (row, head) pairs per program) "
        "at 1..128 rows, rmsnorm_gate (the built-in CuTe kernel) above "
        "(attention.Dep8Attention.apply_output_gate)",
        "construct",
    ),
    FastPath(
        "global_decode_splitkv",
        "the 16 global (NoPE) layers' pure decode steps: one Triton launch appends the step's "
        "K/V to the paged FP8 cache and quantizes Q to e4m3 (decode_append_q8), then the "
        "split-KV CuTe-DSL paged GQA kernel (flashinfer's, copied with the fp8-P scale) reads "
        "the KV cache manager V2 pool in place, kv splits per batch size "
        "(global_decode_splitkv.SPLITS_BY_BATCH; attention.Dep8Attention._attn_impl)",
        "construct",
    ),
    FastPath(
        "swa_persist",
        "the 46 sliding-window layers' pure decode steps (1..32 requests, outside breakable prefill graphs) "
        "as one k_swaf launch per layer: q/k RMSNorm, query pre-scale, GPT-J RoPE and the e4m3 Q (the "
        "catalog preattn_prep's statements), the K/V append, the window attention over the paged FP8 cache "
        "(f16 probabilities, balanced (request, KV head, page) units, a deterministic two-CTA merge) and the "
        "output norm-gate (norm_gate_retiled's statements); the S1 path (preattn_prep, the built-in attention "
        "op, attention_norm_gate) on every other call; not bitwise the S1 FMHA (accuracy-gated; JIT library "
        "ops/attention/_swa_persist; kernels/swa_persist)",
        "construct",
        depends_on=("preattn_prep", "attention_norm_gate"),
    ),
    FastPath(
        "flat_moe",
        "the MoE block of every NVFP4 layer as one explicit call sequence on the built-in module's "
        "parameters and communication object -- router, top-8, pool, pre-expert norm, dispatch, "
        "expert runner, finalize, combine, unpool -- instead of ConfigurableMoE's scheduler, "
        "bitwise the built-in layer; a step needing more than one MoE chunk runs the built-in "
        "forward (moe.Dep8MoE)",
        "construct",
    ),
    FastPath(
        "router_bf16x3",
        "the flat MoE chain's router: a BF16x3 tensor-core split-K kernel and a fixed-order PDL "
        "reduce at 3..32 rows (ops/moe/router_bf16x3), the built-in CuTe BF16x3 router GEMM "
        "with split-K >= 4 above 128 rows, above 32 on sm103 (ops/moe/router_bf16x3_large); not bitwise the "
        "built-in TF32x3 router (accuracy-gated)",
        "construct",
        depends_on=("flat_moe",),
    ),
    FastPath(
        "fast_route",
        "the flat MoE chain's top-8 at 1..128 rows in one PDL launch (8 exact max-reductions over "
        "64-bit (rank, 255 - id) keys, the built-in weight-sum tree) writing the BF16 routing "
        "scales, bitwise the built-in routing kernel + the scheduler's cast (ops/moe/fast_route)",
        "construct",
        depends_on=("flat_moe",),
    ),
    FastPath(
        "preexpert_quant",
        "the flat MoE chain's pre-expert RMSNorm fused with the NVFP4 quantization in one CuTe-DSL "
        "kernel (flashinfer's, the gain loaded before the PDL wait), handed to the dispatch as the "
        "quantized rows on every step without a zero-token rank; not bitwise the built-in BF16 "
        "norm + quant under a MoE communication (accuracy-gated; ops/moe/preexpert_quant)",
        "construct",
        depends_on=("flat_moe",),
    ),
    FastPath(
        "router_pool_overlap",
        "at 1..128 local rows the flat MoE chain runs pool + pre-expert quant on the current stream "
        "(the previous kernel's in-stream PDL successor) and router + top-8 on the layer's side "
        "stream, joined before the dispatch; placement only, bitwise (moe.Dep8MoE)",
        "construct",
        depends_on=("flat_moe", "preexpert_quant"),
    ),
    FastPath(
        "expert_tactics",
        "the flat MoE chain's expert runner takes a named tactic per tuning bucket of the "
        "dispatched rows (the catalog fp4_block_scale_moe_runner with tactic=; rank 0's tuned "
        "picks, bucket 32 [32, 236]) instead of each rank's own autotuner pick; the table holds every "
        "bucket the layer's rule can return, else the path refuses at load (kernels/expert_tactics)",
        "load",
        depends_on=("flat_moe",),
    ),
    FastPath(
        "cute_experts",
        "the flat MoE chain's expert runner at rounds of 640..8192 tokens per rank (agreed from the "
        "dispatched rows; the bucket under a prefill graph) on the image's Rubin CuTe DSL grouped GEMMs "
        "(moe_sort, gather + FC1 + SwiGLU + NVFP4 quant, FC2 storing one BF16 row per permuted row) over "
        "the leaf's served tensors, with the MMA instruction K of the named tactic's cubins per bucket, "
        "bitwise the TRTLLM-Gen call; kernels compiled at load, agreed; every other round keeps the "
        "TRTLLM-Gen runner (kernels/cute_experts, ops/moe/cute_experts)",
        "load",
        depends_on=("flat_moe", "expert_tactics"),
    ),
    FastPath(
        "finalize_in_workspace",
        "the flat MoE chain's finalize stores its FP32 sum once as BF16 (the built-in's tile / "
        "sparse kernels, the sparse band hoisted at 160..512 dispatched rows) straight into the "
        "one-sided combine's workspace region, which the combine then reads in place; the "
        "BF16-expert layers' finalize the same through the built-in scheduler's finalize hook "
        "(moe.WorkspaceFinalize); bitwise the built-in finalize + cast + staging copy "
        "(ops/moe/finalize_bf16)",
        "construct",
        depends_on=("flat_moe",),
    ),
    FastPath(
        "static_expert_placement",
        "every MoE layer's experts relabelled at load by the shipped placement (new expert id j "
        "is checkpoint expert new_to_old[j]: router rows, expert bias, this rank's expert tensors "
        "and every per-expert scale), so that each EP rank holds the experts the placement assigns "
        "it; the target's own text loader (weights.load_text_placed), not bitwise (the combine's "
        "per-rank partial sums regroup; accuracy-gated)",
        "load",
    ),
    FastPath(
        "dense_gemm_table",
        "every layer's qkv+gate, attention output, pooler and unpooler projections at 1..32 rows on "
        "the kernel DENSE_GEMM_TABLE names for (site, rows), the same on every rank, no autotuner: "
        "the built-in low-M runners by name (ops/gemm/low_m_named) and, for qkv+gate at 8..32 rows, "
        "the row-balanced one-wave kernel (ops/gemm/rowk_gemm); above 32 rows the built-in Linear "
        "(kernels/dense_gemm_table.Dep8DenseLinear)",
        "construct",
    ),
    FastPath(
        "fused_softcap",
        "the logits epilogue (FP32 cast, metap multiplier, tanh soft cap) as one kernel, bitwise "
        "the built-in five ops on every BF16 value (ops/head/softcap; head.Dep8LogitsProcessor)",
        "construct",
    ),
    FastPath(
        "vocab_parallel_head",
        "the LM head's vocabulary split over the eight ranks, the full head freed at load: per "
        "round a gather of every rank's head rows (MNNVL), one cuBLAS GEMM of the 8 ranks' rows "
        "against the rank's 25,256-row shard (catalog cublas_mm), a push exchange through the "
        "fused_softcap epilogue table; rounds agreed from all_rank_num_tokens or one host "
        "all-gather (kernels/vocab_parallel_head; JIT library ops/head/_lm_head)",
        "load",
        depends_on=("fused_softcap",),
    ),
    FastPath(
        "a2a_decode",
        "every MoE layer's communication (all 62, re-classed as comm.Dep8NVLinkOneSided after the "
        "weights load) runs each round of 1..128 tokens per rank whose payload rows fit an LL row "
        "on the v2 protocol: one dispatch kernel (routing per CTA, deterministic slots, LL rows, "
        "fused sanitize) and one pull combine kernel (the stock reduction tree, bitwise), "
        "synchronised by device epochs in a symmetric sync region; the protocol is chosen inside "
        "the communication object from runtime_max_tokens_per_rank and the layer's rows, so every "
        "rank takes the same one; other rounds the stock kernels (kernels/a2a_decode; JIT library "
        "ops/comm/_a2a)",
        "load",
        depends_on=("flat_moe",),
    ),
    FastPath(
        "a2a_context_combine",
        "every MoE layer's stock-protocol rounds of >= 129 tokens per rank (prefill and mixed steps, "
        "the prefill-graph buckets) combine as one persistent-grid kernel (the resident CTAs, one "
        "readiness barrier each, all contributions in flight) instead of one CTA per token, when "
        "the BF16 payload is in the combine workspace; the stock protocol's flags and words and the "
        "stock reduction tree, so bitwise and wire-compatible with the stock combine "
        "(kernels/a2a_context_combine; JIT library ops/comm/_a2a)",
        "load",
        depends_on=("a2a_decode",),
    ),
    FastPath(
        "a2a_stack",
        "the 60 NVFP4 layers' rounds of 20..128 tokens per rank (EP8: dispatched rows in the sparse finalize band) "
        "on the composed decode stack, a round protocol ahead of a2a_decode's in the communication object: a "
        "one-hop dispatch straight into the experts' input with their routing metadata (no routing kernel), the "
        "TRTLLM-Gen FC1 / FC2 on that metadata through the prerouted glue with one persistent buffer set, the "
        "sparse finalize's arithmetic pushing each row into its source's combine-in buffer, and a polling combine "
        "with the stock reduction tree; value-exact (a payload word equal to the dispatch's sentinel arrives as 0: "
        "the sign of a zero; accuracy-gated); other rounds a2a_decode / the stock kernels (kernels/a2a_stack; JIT "
        "libraries ops/comm/_a2a, ops/moe/_prerouted)",
        "load",
        depends_on=("a2a_decode", "expert_tactics"),
    ),
    FastPath(
        "context_gen_fmha",
        "the 16 global (NoPE) layers' pure context steps on a long cached prefix: the trtllm-gen "
        "generation kernel (the 8 query heads of a KV head x 16 tokens per 128-row tile, no "
        "per-head query padding) through flashinfer's trtllm-gen entry on the engine's own context "
        "preprocess, where the route's cost model predicts a gain, the built-in "
        "context kernel otherwise (kernels/context_gen_fmha; attention.Dep8Attention._attn_impl)",
        "construct",
    ),
    FastPath(
        "kv_slot_colocate",
        "the executor builds the KV cache manager V2 with the co-located K/V slot order of the "
        "declared engine edits E1/E2 (V = K + 128 KiB, so a head pair's K "
        "and V live on one die): the engine's RuntimeHooks.kv_cache_manager_class "
        "(kernels.kv_slot_colocate.KvSlotColocate); the attention ops address the layer by the K page "
        "offset column the rebuilt attention op reads",
        "executor",
    ),
    FastPath(
        "global_decode_dielocal",
        "the 16 global layers' pure decode steps at 16..32 requests on the die-local kernel: "
        "decode_append_q8 appends the step's K/V and copies Q as BF16, then one persistent grid "
        "(k2::k_attnK, one CTA per SM, per-die ticket queues) reads every KV granule from an SM of "
        "the die that owns it -- the co-located slot order puts a head pair's K and V on one die -- "
        "and merges the partials in its epilogue (one kernel node per layer, bitwise the split k_attnD + "
        "k_merge11 pair), its producer prefetching to L2 two blocks ahead on some boards only (chosen "
        "per GPU from the board part number) (global_decode_dielocal, JIT library "
        "ops/attention/_dielocal); per rank and pool, only with die tables learned and validated at "
        "the first eager decode step, else global_decode_splitkv",
        "construct",
        depends_on=("global_decode_splitkv", "kv_slot_colocate"),
    ),
    FastPath(
        "context_fuse_fmha",
        "on the calls context_gen_fmha takes, the owned FUSE kernel first (a persistent tcgen05 "
        "kernel over (request, KV head, 32 new tokens) units, queries folded as e4m3(Q * s * log2 e), "
        "one f16x2 add per softmax step, the K = 64 FP8 MMA) where its cost model predicts a gain over "
        "the context route's other choices; the engine's own context preprocess and postprocess "
        "around it (kernels/context_fuse_fmha)",
        "construct",
        depends_on=("context_gen_fmha",),
    ),
    FastPath(
        "dwdp_joins",
        "a DWDP instance's decoder layers run the built-in TP1 context forward with both residual joins "
        "above 128 rows as target-owned ops, four tokens per program: the attention side also writes "
        "the router's FP32 input, the FFN side DFlash's BF16 capture (decoder.DwdpDecoderLayer, "
        "ops/fusions/residual_join; bitwise the built-in MUSESPARK_OPEN_CTX_FUSIONS joins)",
        "construct",
    ),
    FastPath(
        "dwdp_routing",
        "every MoE layer's routing (sigmoid, bias for selection, top 8, renormalize) on the target's fused op at "
        "every row count, sorted at 1..128 rows and in the installed torch.topk accumulation order by eight "
        "max-extractions above, with the built-in memo (dwdp_routing.DwdpRoutingMethod, ops/fusions/routing; "
        "bitwise the built-in MUSESPARK_OPEN_FULL_ROUTING_* / CTX_FUSIONS routing)",
        "construct",
    ),
    FastPath(
        "dwdp_moe",
        "a DWDP instance's MoE blocks run the built-in TP1 forward (router and pool, the built-in experts call "
        "with DWDP's per-layer hooks, the routing memo's weights, finalize, cast, unpooler) with the finalize on "
        "the target's op: the tile kernel below 160 tokens, the sparse-slot kernel with the per-slot gain reload "
        "from 160, the activation dtype at the store (dwdp_moe.DwdpMoE, ops/fusions/finalize; bitwise the built-in "
        "MUSESPARK_OPEN_FINALIZE_BF16_OUT / LARGE_FINALIZE_SPARSE / CTX_FUSIONS finalize)",
        "construct",
    ),
)

#: The name of every fast path.
FAST_PATH_NAMES: FrozenSet[str] = frozenset(path.name for path in FAST_PATHS)

_BY_NAME: Dict[str, FastPath] = {path.name: path for path in FAST_PATHS}


def closure(names: Iterable[str]) -> FrozenSet[str]:
    """``names`` and every fast path they build on, transitively.

    Raises:
        KeyError: for a name that is not a fast path.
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


def dependents(names: Iterable[str]) -> FrozenSet[str]:
    """``names`` and every fast path that builds on one of them, transitively."""
    names = frozenset(names)
    return frozenset(path for path in FAST_PATH_NAMES if closure((path,)) & names)


def hook_paths(paths: Iterable[str], hook: str) -> FrozenSet[str]:
    """The fast paths of ``paths`` that ``hook`` installs."""
    return frozenset(name for name in paths if _BY_NAME[name].hook == hook)


def uninstallable(
    paths: Iterable[str], hook: str, installers: Sequence[Tuple[str, Callable[..., Any]]]
) -> List[str]:
    """The fast paths of ``paths`` installed by ``hook`` that ``installers`` has no entry for."""
    have = {name for name, _ in installers}
    return sorted(hook_paths(paths, hook) - have)


# --------------------------------------------------------------------------
# Topology, layout and the composition key
# --------------------------------------------------------------------------

#: GPUs per node: one compute tray of an NVL72 rack, whose GPUs all share one NVLink domain.
GPUS_PER_TRAY = 4


def tp_group_nodes(mapping: Any) -> int:
    """How many nodes ``mapping``'s TP group spans (the built-in model's own count)."""
    return len({rank // mapping.gpus_per_node for rank in mapping.tp_group})


def describe_topology(mapping: Any) -> str:
    """The topology facts ``Topology.holds`` reads, in words."""
    if mapping is None:
        return "no mapping"
    return (
        f"{mapping.gpus_per_node} GPUs per node, the TP group over "
        f"{tp_group_nodes(mapping)} node(s)"
    )


@dataclasses.dataclass(frozen=True)
class Topology:
    """Where the ranks of a TP group sit: ``nodes`` nodes of four GPUs.

    The nodes are compute trays of one NVLink domain: the MNNVL allocations the fast
    paths need hold only there.
    """

    description: str
    nodes: int

    def holds(self, mapping: Any) -> bool:
        """Whether ``mapping``'s TP group spans exactly ``nodes`` nodes of four GPUs."""
        return (
            getattr(mapping, "gpus_per_node", None) == GPUS_PER_TRAY
            and tp_group_nodes(mapping) == self.nodes
        )


#: The TP group on one node of four GPUs (DEP4; the TEP target's ``ONE_TRAY_OF_4``).
ONE_TRAY_OF_4 = Topology("one node of 4 in one NVLink domain", 1)


@dataclasses.dataclass(frozen=True)
class DwdpTopology(Topology):
    """A DWDP TP1 context instance: its TP group is the one GPU it runs on, whatever the GPUs per node the
    instance sees (each DWDP rank sees one). The group's NVLink domain is DWDP's own fact (its fabric handles)."""

    def holds(self, mapping: Any) -> bool:
        """Whether ``mapping`` is one TP1 instance."""
        return int(getattr(mapping, "tp_size", 0) or 0) == 1 and tp_group_nodes(mapping) == 1


#: One DWDP TP1 context instance (``dwdp_size``).
ONE_DWDP_INSTANCE = DwdpTopology("one DWDP TP1 instance", 1)
#: The TP group over two nodes of four GPUs in one NVLink domain.
TWO_TRAYS_OF_4 = Topology("two nodes of 4 in one NVLink domain", 2)
#: The TP group over four nodes of four GPUs in one NVLink domain (DEP16).
FOUR_TRAYS_OF_4 = Topology("four nodes of 4 in one NVLink domain", 4)

#: The attention-DP sizes this target serves (``dep_size``): eight ranks (DEP8, two nodes of four), four ranks
#: (DEP4, one node of four) and sixteen ranks (DEP16, four nodes of four). Each size has its own compositions
#: (``modeling.TARGET_PATHS`` / ``modeling.TARGET_PATHS_DEP4`` / ``modeling.TARGET_PATHS_DEP16``); a composition
#: states its size (``TargetPaths.ep_size``).
DEP_SIZES = (8, 4, 16)


def dep_size(mapping: Any) -> Optional[int]:
    """N when attention is data-parallel over N ranks with the experts expert-parallel over the same N (N in
    ``DEP_SIZES``; moe_tp 1, pp 1, cp 1), else None.

    The layouts this target's identity names (its routing branch checks the same facts);
    read again here so a class built without routing does not compose on another layout.
    """
    if mapping is None:
        return None
    size = mapping.world_size
    served = (
        size in DEP_SIZES
        and mapping.tp_size == size
        and mapping.moe_ep_size == size
        and mapping.moe_tp_size == 1
        and mapping.pp_size == 1
        and mapping.cp_size == 1
        and bool(mapping.enable_attention_dp)
    )
    return int(size) if served else None


#: The ``TargetPaths.ep_size`` of the DWDP compositions: no expert parallelism (the instance pulls its peers' experts).
DWDP_EP_SIZE = 1


def dwdp_size(mapping: Any) -> Optional[int]:
    """N when ``mapping`` is one TP1 context instance of a DWDP group of N (all heads and, after the pull, all
    experts on this GPU; ws = tp = moe_ep = moe_tp = pp = cp = 1, no attention DP, ``dwdp_size`` N > 1), else None."""
    if mapping is None:
        return None
    size = int(getattr(mapping, "dwdp_size", 1) or 1)
    served = (
        size > 1
        and mapping.world_size == 1
        and mapping.tp_size == 1
        and mapping.moe_ep_size == 1
        and mapping.moe_tp_size == 1
        and mapping.pp_size == 1
        and mapping.cp_size == 1
        and not bool(mapping.enable_attention_dp)
    )
    return size if served else None


def dep8_layout(mapping: Any) -> bool:
    """Attention data-parallel over eight ranks, experts expert-parallel over the same eight (``dep_size`` 8)."""
    return dep_size(mapping) == 8


def describe_layout(mapping: Any) -> str:
    """The layout facts ``dep_size`` reads, in words."""
    if mapping is None:
        return "no mapping"
    return (
        f"ws={mapping.world_size} tp={mapping.tp_size} moe_ep={mapping.moe_ep_size} "
        f"moe_tp={mapping.moe_tp_size} pp={mapping.pp_size} cp={mapping.cp_size} "
        f"attention_dp={mapping.enable_attention_dp}"
    )


#: The speculative-decoding key of a deployment without speculation.
NO_SPECULATION = "none"

#: What a composition is keyed by: the GPU architecture as an SM number (``sm_of``: 107
#: for sm_107) and the speculative-decoding mode (``speculation_of``).
CompositionKey = Tuple[int, str]


def sm_of(compute_capability: Optional[Tuple[int, int]]) -> Optional[int]:
    """The SM number of ``compute_capability`` (``(10, 7)`` -> 107), or None without one."""
    if compute_capability is None:
        return None
    major, minor = compute_capability
    return 10 * int(major) + int(minor)


def speculation_of(spec_config: Any) -> str:
    """The speculative-decoding key: ``"none"`` without speculation, else the mode and draft length.

    The mode is the config's ``spec_dec_mode`` name in lower case (its class name when it
    has none), followed by ``max_draft_len`` when the config states one, e.g. ``dflash7``.
    """
    if spec_config is None:
        return NO_SPECULATION
    mode = getattr(spec_config, "spec_dec_mode", None)
    name = str(getattr(mode, "name", None) or type(spec_config).__name__).lower()
    draft_len = getattr(spec_config, "max_draft_len", None)
    return f"{name}{draft_len}" if draft_len else name


def describe_quantization(model_config: Any) -> str:
    """The checkpoint quantization ``nvfp4_checkpoint`` reads, in words."""
    quant_config = getattr(model_config, "quant_config", None)
    algo = getattr(quant_config, "quant_algo", None)
    return str(getattr(algo, "name", algo))


def nvfp4_checkpoint(model_config: Any) -> bool:
    """Whether the checkpoint is NVFP4 (``hf_quant_config.json`` ``quant_algo``)."""
    from tensorrt_llm.quantization.mode import QuantAlgo

    quant_config = getattr(model_config, "quant_config", None)
    return getattr(quant_config, "quant_algo", None) == QuantAlgo.NVFP4


# --------------------------------------------------------------------------
# Compositions and plans
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TargetPaths:
    """A composition: the fast paths served at one ``CompositionKey``, closed under
    ``depends_on``, the topology they were validated on, and the preconditions of the
    composition beyond its paths' own (``PRECONDITIONS``).

    Raises:
        ValueError: at construction, for a name that is not a fast path or a fast
            path whose dependency is not served.
    """

    served: FrozenSet[str]
    topology: Topology
    preconditions: Tuple["Precondition", ...] = ()
    #: The attention-DP size the composition serves (``dep_size``): 8 (DEP8), 4 (DEP4) or 16 (DEP16).
    ep_size: int = 8

    def __post_init__(self) -> None:
        unknown = sorted(set(self.served) - FAST_PATH_NAMES)
        if unknown:
            raise ValueError(f"{TAG} not fast paths: {unknown}")
        missing = sorted(closure(self.served) - set(self.served))
        if missing:
            raise ValueError(f"{TAG} a served fast path builds on unserved {missing}")
        if self.ep_size not in DEP_SIZES + (DWDP_EP_SIZE,):
            raise ValueError(
                f"{TAG} a composition for attention DP over {self.ep_size} ranks; sizes {DEP_SIZES}"
            )


@dataclasses.dataclass(frozen=True)
class Plan:
    """The fast paths a model is built with: a whole composition, or none (``NO_PATHS``).

    Closed under ``depends_on`` like a composition (``plan_of`` closes a set). A test
    harness builds a ``Plan`` itself and hands it to the installers; serving always
    builds the shell, whose plan is ``compose``'s.

    Raises:
        ValueError: at construction, for a name that is not a fast path or a fast
            path whose dependency is not in the plan.
    """

    paths: FrozenSet[str] = frozenset()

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
            KeyError: for a name that is not a fast path.
        """
        if path not in FAST_PATH_NAMES:
            raise KeyError(f"{TAG} not a fast path: {path!r}")
        return path in self.paths

    def __bool__(self) -> bool:
        return bool(self.paths)

    def describe(self) -> str:
        """The plan's fast paths in ``FAST_PATHS`` order, for the log line."""
        names = [path.name for path in FAST_PATHS if path.name in self.paths]
        if not names:
            return "0 fast paths (the built-in modules run through the target)"
        return f"{len(names)} fast paths: {', '.join(names)}"


#: The plan of a deployment with no composition; also the plan of a composition that
#: serves no fast path yet.
NO_PATHS = Plan()


def plan_of(*names: str) -> Plan:
    """The plan of ``names`` and every fast path they build on."""
    return Plan(closure(names))


def served_compositions(compositions: Mapping[CompositionKey, TargetPaths]) -> str:
    """The compositions this target serves, in words."""
    keys = (
        ", ".join(
            f"sm{sm} speculation {spec} on {compositions[sm, spec].topology.description}"
            for sm, spec in sorted(compositions)
        )
        or "none"
    )
    sizes = (
        " or ".join(
            str(n) for n in sorted({c.ep_size for c in compositions.values()}, reverse=True)
        )
        or "8"
    )
    return (
        f"{keys}, each with an NVFP4 checkpoint and attention data-parallel over {sizes} ranks with "
        f"the experts expert-parallel over the same {sizes} (moe_tp 1, pp 1, cp 1)"
    )


def composition(
    model_config: Any,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
) -> Optional[TargetPaths]:
    """The composition this deployment is served with, or None. Pure: reads its arguments only.

    Every fact read here is structural: the GPU architecture (``compute_capability``,
    read once from the device by the caller, as ``route`` gets it), the parallel
    layout (``dep_size``), where its ranks sit (``Topology``), the speculative
    mode (``speculation_of``) and the checkpoint quantization. An architecture or a
    speculative mode without an entry has no composition, and neither has a layout
    whose size is not the entry's (``TargetPaths.ep_size``).
    """
    mapping = getattr(model_config, "mapping", None)
    size = DWDP_EP_SIZE if dwdp_size(mapping) is not None else None
    if size is None or not nvfp4_checkpoint(model_config):
        return None
    key = (sm_of(compute_capability), speculation_of(getattr(model_config, "spec_config", None)))
    served = compositions.get(key)
    if served is None or served.ep_size != size or not served.topology.holds(mapping):
        return None
    return served


def unserved_reason(
    model_config: Any,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
) -> str:
    """Why ``composition`` found none for this deployment, naming every fact it read."""
    mapping = getattr(model_config, "mapping", None)
    spec = speculation_of(getattr(model_config, "spec_config", None))
    arch = "no CUDA device" if compute_capability is None else f"sm{sm_of(compute_capability)}"
    return (
        f"{arch}, {describe_layout(mapping)}, {describe_topology(mapping)}, speculation {spec}, "
        f"checkpoint quantization {describe_quantization(model_config)}; the compositions are "
        + served_compositions(compositions)
    )


def require_served(
    model_config: Any,
    mode: ModelingV2Mode,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
) -> None:
    """Raise under ``require`` when the deployment has no composition; before any construction.

    Raises:
        ValueError: under ``modeling_v2="require"`` when ``composition`` is None.
    """
    if (
        mode is ModelingV2Mode.REQUIRE
        and composition(model_config, compositions, compute_capability) is None
    ):
        raise ValueError(
            f"modeling_v2='require': {TAG} the dep8 target has no composition for this "
            "deployment: " + unserved_reason(model_config, compositions, compute_capability)
        )


# --------------------------------------------------------------------------
# Preconditions
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Precondition:
    """A public setting the fast paths are written against, and how a built model shows it.

    ``holds(text_model, model_config)`` reads the built text model and its config, or
    the public helper the built-in model reads the setting through; never the
    environment directly. ``needed_by`` names the fast paths written against it; empty
    means every composition.
    """

    requirement: str
    holds: Callable[[Any, Any], bool]
    needed_by: Tuple[str, ...] = ()

    def needed(self, paths: FrozenSet[str]) -> bool:
        """Whether a model built with ``paths`` needs this precondition."""
        return not self.needed_by or bool(set(self.needed_by) & set(paths))


def _pdl_enabled(text_model, model_config) -> bool:
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    return bool(get_env_enable_pdl())


def _builtin_switch(name: str, on: bool) -> Callable[[Any, Any], bool]:
    """A built-in model switch, read through the built-in module's own helper ``name``."""

    def holds(text_model, model_config) -> bool:
        from tensorrt_llm._torch.models import modeling_musespark_open as builtin

        return bool(getattr(builtin, name)()) == on

    return holds


def _nvlink_one_sided_on_every_moe_layer(text_model, model_config) -> bool:
    from .comm import every_moe_layer_on_nvlink_one_sided

    return every_moe_layer_on_nvlink_one_sided(text_model)


def _kv_cache_manager_v2(text_model, model_config) -> bool:
    from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
        MuseSparkOpenOmniForConditionalGeneration,
    )

    pretrained = getattr(model_config, "pretrained_config", None)
    return bool(MuseSparkOpenOmniForConditionalGeneration.requires_kv_cache_manager_v2(pretrained))


#: Where the delivered py_executor.py reads and calls the hook: each method's source must
#: name ``_context_admission`` and the text after it (the image's names neither).
_EXECUTOR_HOOK_SITES: Tuple[Tuple[str, str], ...] = (
    ("__init__", "runtime_hooks_of("),
    ("_schedule", ".admit("),
    ("_pad_empty_attention_dp_batch", ".idle_hold("),
)


def _context_admission_hook(text_model, model_config) -> bool:
    """Both delivered engine files are the loaded ones.

    ``runtime_hooks.py``: ``RuntimeHooks`` has the ``context_admission`` field.
    ``py_executor.py``: the executor module reads the model's hooks through this
    ``runtime_hooks_of`` (the image's neither imports it nor reads any hook), and its
    ``__init__``, ``_schedule`` and ``_pad_empty_attention_dp_batch`` read and call the
    admission (``_EXECUTOR_HOOK_SITES``). Without the source to read, it does not hold.
    """
    import inspect

    from tensorrt_llm._torch.pyexecutor import py_executor, runtime_hooks

    if "context_admission" not in {f.name for f in dataclasses.fields(runtime_hooks.RuntimeHooks)}:
        return False
    if getattr(py_executor, "runtime_hooks_of", None) is not runtime_hooks.runtime_hooks_of:
        return False
    for method, call in _EXECUTOR_HOOK_SITES:
        try:
            source = inspect.getsource(getattr(py_executor.PyExecutor, method))
        except (AttributeError, OSError, TypeError):
            return False
        if "_context_admission" not in source or call not in source:
            return False
    return True


#: The KV cache manager V2, which the built-in model requires: the admission's held
#: requests keep the capacity scheduling grew, and its router-parity latch reads the V2
#: cursor.
KV_CACHE_MANAGER_V2 = Precondition(
    "KV cache manager V2 (the built-in model's requires_kv_cache_manager_v2)",
    _kv_cache_manager_v2,
    needed_by=(
        "adp_context_admission",
        "global_decode_splitkv",
        "swa_persist",
        "kv_slot_colocate",
        "global_decode_dielocal",
    ),
)

#: The engine's context-admission hook: RuntimeHooks.context_admission and the executor
#: that reads it (runtime_hooks_of in PyExecutor.__init__) and calls it (_schedule,
#: _pad_empty_attention_dp_batch), a declared edit of the two engine files this target is
#: delivered with (tensorrt_llm/_torch/pyexecutor/runtime_hooks.py and py_executor.py).
#: Read off both loaded modules (``_context_admission_hook``); the executor's own "armed"
#: log line shows the call ran.
CONTEXT_ADMISSION_HOOK = Precondition(
    "the engine's context-admission hook (RuntimeHooks.context_admission, read by PyExecutor.__init__ "
    "through runtime_hooks_of and called in _schedule and _pad_empty_attention_dp_batch: the declared "
    "edit of tensorrt_llm/_torch/pyexecutor/runtime_hooks.py and py_executor.py delivered with this target)",
    _context_admission_hook,
    needed_by=("adp_context_admission",),
)


def _kv_manager_class_hook(text_model, model_config) -> bool:
    """Both delivered engine files are the loaded ones.

    ``runtime_hooks.py``: ``RuntimeHooks`` has the ``kv_cache_manager_class`` field.
    ``_util.py``: the module reads the model's hooks through this ``runtime_hooks_of`` and
    ``KvCacheCreator._get_model_kv_cache_manager_cls`` (which resolves the class of every
    manager the creator builds) asks the hook. Without the source to read, it does not hold.
    """
    import inspect

    from tensorrt_llm._torch.pyexecutor import _util, runtime_hooks

    if "kv_cache_manager_class" not in {
        f.name for f in dataclasses.fields(runtime_hooks.RuntimeHooks)
    }:
        return False
    if getattr(_util, "runtime_hooks_of", None) is not runtime_hooks.runtime_hooks_of:
        return False
    try:
        source = inspect.getsource(_util.KvCacheCreator._get_model_kv_cache_manager_cls)
    except (AttributeError, OSError, TypeError):
        return False
    return ".kv_cache_manager_class" in source and "runtime_hooks_of(" in source


def _k_page_offset_column(text_model, model_config) -> bool:
    from .kernels.kv_slot_colocate import engine_reads_k_page_offset

    return engine_reads_k_page_offset()


#: The engine's KV-cache-manager-class hook: RuntimeHooks.kv_cache_manager_class, asked by
#: KvCacheCreator for every manager it builds, a declared edit of the two engine files this
#: target is delivered with (tensorrt_llm/_torch/pyexecutor/runtime_hooks.py and _util.py).
KV_MANAGER_CLASS_HOOK = Precondition(
    "the engine's KV-cache-manager-class hook (RuntimeHooks.kv_cache_manager_class, asked by "
    "KvCacheCreator._get_model_kv_cache_manager_cls through runtime_hooks_of: the declared edit of "
    "tensorrt_llm/_torch/pyexecutor/runtime_hooks.py and _util.py delivered with this target)",
    _kv_manager_class_hook,
    needed_by=("kv_slot_colocate",),
)

#: The rebuilt TensorRT-LLM libraries of the declared engine edits E1 (libtensorrt_llm.so: the
#: slot order on request) and E2 (libth_common.so: the attention op takes a layer's K page
#: offset from the pool mapping's third column). Read off the loaded libth_common.so (its ABI
#: probe op); that libtensorrt_llm.so reordered the slot is checked when the manager is built
#: (kernels.kv_slot_colocate.manager), and the mounted files' digests by the run's provenance.
KV_SLOT_ORDER_LIBRARIES = Precondition(
    "the rebuilt TensorRT-LLM libraries of engine edits E1/E2 (libth_common.so reads the K page offset "
    "column: torch.ops.trtllm.kv_pool_mapping_k_page_offset_abi; mounted with its libtensorrt_llm.so)",
    _k_page_offset_column,
    needed_by=("kv_slot_colocate",),
)


def _trtllm_attention_backend(text_model, model_config) -> bool:
    return getattr(model_config, "attn_backend", None) == "TRTLLM"


def _builtin_prep_kernels(text_model, model_config) -> bool:
    from .attention import builtin_prep_kernel_mismatch

    return builtin_prep_kernel_mismatch() is None


def _default_qkv_weight_layout(text_model, model_config) -> bool:
    """The built-in attention keeps the checkpoint's QKV weight layout on every layer."""
    return all(
        not getattr(getattr(layer, "self_attn", None), "_qkv_weight_layout", False)
        and getattr(getattr(layer, "self_attn", None), "_qkv_layout_inverse", None) is None
        for layer in getattr(text_model, "layers", ())
    )


def _cute_dsl(text_model, model_config) -> bool:
    from .attention import cute_dsl_available

    return cute_dsl_available()


def _trtllm_gen_context_route(text_model, model_config) -> bool:
    from .kernels.context_gen_fmha import route

    return route.engine_entries_missing() is None


def _fp8_kv_cache(text_model, model_config) -> bool:
    """The KV cache is FP8 (on sm107 an NVFP4 request falls back to FP8 before construction)."""
    algo = getattr(getattr(model_config, "quant_config", None), "kv_cache_quant_algo", None)
    return str(getattr(algo, "value", algo)) == "FP8"


#: The attention fast paths (``attention.Dep8Attention``).
_ATTENTION_PATHS: Tuple[str, ...] = (
    "preattn_prep",
    "attention_norm_gate",
    "global_decode_splitkv",
    "swa_persist",
    "context_gen_fmha",
    "global_decode_dielocal",
    "context_fuse_fmha",
)


#: The FP8 KV cache the decode kernel and the append, and the generation-kernel context route,
#: are written for.
FP8_KV_CACHE = Precondition(
    "the FP8 KV cache (kv_cache_quant_algo FP8)",
    _fp8_kv_cache,
    needed_by=(
        "global_decode_splitkv",
        "swa_persist",
        "context_gen_fmha",
        "kv_slot_colocate",
        "global_decode_dielocal",
        "context_fuse_fmha",
    ),
)

#: The engine entries the generation-kernel context route calls: the fused context preprocess
#: and postprocess bindings (thop) and flashinfer's trtllm-gen generation entry with variable
#: query lengths, the log2 scale word and a caller's multi-CTA-KV counter buffer.
TRTLLM_GEN_CONTEXT_ROUTE = Precondition(
    "the trtllm-gen context route's engine entries (thop.trtllm_gen_context_preprocess / "
    "_postprocess and flashinfer.decode.trtllm_batch_decode_with_kv_cache with cum_seq_lens_q)",
    _trtllm_gen_context_route,
    needed_by=("context_gen_fmha",),
)

#: The TRTLLM attention backend: the fused-QKV operand the prep writes and the paged KV
#: cache the decode path reads are this backend's.
TRTLLM_ATTENTION_BACKEND = Precondition(
    "the TRTLLM attention backend (attn_backend TRTLLM)",
    _trtllm_attention_backend,
    needed_by=_ATTENTION_PATHS,
)

#: The built-in prep's kernels are the ones ``preattn_prep`` reproduces bit for bit.
BUILTIN_PREP_KERNELS = Precondition(
    "the built-in prep on flashinfer's CuTe-DSL RMSNorm and cos/sin-cache RoPE (flashinfer "
    "available, FLASHINFER_USE_CUDA_NORM unset)",
    _builtin_prep_kernels,
    needed_by=("preattn_prep",),
)

#: The checkpoint's QKV weight layout (the low-latency layout permutes the projection).
DEFAULT_QKV_WEIGHT_LAYOUT = Precondition(
    "the checkpoint's QKV weight layout (MUSESPARK_OPEN_LL_QKV_WEIGHT_LAYOUT off, its default)",
    _default_qkv_weight_layout,
    needed_by=("preattn_prep",),
)

#: The CuTe DSL (``cutlass``, ``cuda.bindings``) imports: the CuTe-DSL kernels build here.
CUTE_DSL = Precondition(
    "the CuTe DSL (cutlass and cuda.bindings import)",
    _cute_dsl,
    needed_by=(
        "attention_norm_gate",
        "global_decode_splitkv",
        "router_bf16x3",
        "preexpert_quant",
        "dense_gemm_table",
        "cute_experts",
    ),
)


def _bf16_expert_layers(text_model, model_config) -> List[int]:
    """The decoder layers whose experts the checkpoint leaves unquantized (BF16): the built-in
    constructor's own test, ``quant_config.is_module_excluded_from_quantization``."""
    from .kernels.flat_moe import bf16_expert_layer

    return [
        index
        for index in range(len(getattr(text_model, "layers", ())))
        if bf16_expert_layer(index, getattr(model_config, "quant_config", None))
    ]


def _nvfp4_leaf_on_every_nvfp4_layer(text_model, model_config) -> bool:
    from .kernels.flat_moe import nvfp4_leaf_class

    bf16 = set(_bf16_expert_layers(text_model, model_config))
    layers = list(getattr(text_model, "layers", ()))
    nvfp4 = [layer for index, layer in enumerate(layers) if index not in bf16]
    leaf = nvfp4_leaf_class()
    return bool(nvfp4) and all(
        type(
            getattr(getattr(getattr(layer, "feed_forward", None), "experts", None), "backend", None)
        )
        is leaf
        for layer in nvfp4
    )


def _no_moe_load_balancer(text_model, model_config) -> bool:
    if getattr(model_config, "moe_load_balancer", None) is not None:
        return False
    return all(
        getattr(
            getattr(getattr(layer, "feed_forward", None), "experts", None),
            "layer_load_balancer",
            None,
        )
        is None
        for layer in getattr(text_model, "layers", ())
    )


#: The TRTLLM-Gen NVFP4 MoE leaf on every MoE layer the checkpoint quantizes (the BF16-expert
#: layers keep the built-in call): the leaf whose expert call the flat chain makes.
NVFP4_LEAF_ON_EVERY_NVFP4_LAYER = Precondition(
    "the TRTLLM-Gen NVFP4 MoE leaf on every NVFP4 MoE layer (moe_config.backend TRTLLM)",
    _nvfp4_leaf_on_every_nvfp4_layer,
    needed_by=("flat_moe",),
)

#: No MoE load balancer: the flat chain has no load-balancer hooks, and a static expert
#: placement relabels the experts the balancer would move.
NO_MOE_LOAD_BALANCER = Precondition(
    "no MoE load balancer (moe_config.load_balancer unset)",
    _no_moe_load_balancer,
    needed_by=("flat_moe", "static_expert_placement"),
)

#: The built-in pre-expert norm + NVFP4 quant fusion on (its default): the built-in's own
#: fusion leg, which ``preexpert_quant`` extends to the layers with a MoE communication; a
#: deployment that turns it off asks for the unfused numerics and is refused.
FUSED_PRE_EXPERT_QUANT = Precondition(
    "the built-in pre-expert norm + NVFP4 quant fusion (MUSESPARK_OPEN_FUSED_PRE_EXPERT_QUANT on, "
    "its default)",
    _builtin_switch("_fused_pre_expert_quant_enabled", True),
    needed_by=("preexpert_quant",),
)


def _jit_toolchain(text_model, model_config) -> bool:
    from .toolchain import jit_toolchain_available

    return jit_toolchain_available()


def _mnnvl(text_model, model_config) -> bool:
    from .toolchain import mnnvl_available

    return mnnvl_available()


def _vocab_parallel_config(text_model, model_config) -> bool:
    from .head import vocab_parallel_config_refusal

    return vocab_parallel_config_refusal(model_config) is None


#: The all-to-all fast paths (``comm.Dep8NVLinkOneSided``'s kernels, JIT-built CUDA libraries; the stack's
#: prerouted MoE glue is a host-code library built by the same toolchain's host compiler).
_A2A_PATHS: Tuple[str, ...] = ("a2a_decode", "a2a_context_combine", "a2a_stack")

#: ninja and nvcc, which torch's extension loader builds the target's CUDA libraries with (the
#: A2A libraries, the head's, the die-local attention's, the sliding-window kernel's and the owned
#: context FMHA's): one precondition for every path that builds one, read through the one helper
#: (``toolchain.jit_toolchain_available``).
JIT_TOOLCHAIN = Precondition(
    "ninja and nvcc for the JIT-built CUDA libraries (torch.utils.cpp_extension)",
    _jit_toolchain,
    needed_by=_A2A_PATHS
    + ("vocab_parallel_head", "global_decode_dielocal", "swa_persist", "context_fuse_fmha"),
)

#: MNNVL fabric memory on the eight-rank group: the v2 protocol's symmetric sync region, the stack
#: protocol's LX and hop regions, and the head's gather and exchange buffers.
MNNVL_FABRIC = Precondition(
    "MNNVL fabric memory across the eight ranks (MnnvlMemory.supports_mnnvl)",
    _mnnvl,
    needed_by=_A2A_PATHS + ("vocab_parallel_head",),
)

#: The head the vocab-parallel path is written for: untied, no LoRA, a vocabulary that splits
#: into whole 8-element vectors over eight ranks.
VOCAB_PARALLEL_CONFIG = Precondition(
    "an untied LM head without LoRA whose vocabulary is a multiple of 64",
    _vocab_parallel_config,
    needed_by=("vocab_parallel_head",),
)

#: Every public precondition of a fast path, in the order they are reported.
PRECONDITIONS: Tuple[Precondition, ...] = (
    Precondition("programmatic dependent launch (TRTLLM_ENABLE_PDL=1)", _pdl_enabled),
    KV_CACHE_MANAGER_V2,
    CONTEXT_ADMISSION_HOOK,
    TRTLLM_ATTENTION_BACKEND,
    BUILTIN_PREP_KERNELS,
    DEFAULT_QKV_WEIGHT_LAYOUT,
    CUTE_DSL,
    FP8_KV_CACHE,
    NVFP4_LEAF_ON_EVERY_NVFP4_LAYER,
    NO_MOE_LOAD_BALANCER,
    FUSED_PRE_EXPERT_QUANT,
    JIT_TOOLCHAIN,
    MNNVL_FABRIC,
    VOCAB_PARALLEL_CONFIG,
    TRTLLM_GEN_CONTEXT_ROUTE,
    KV_MANAGER_CLASS_HOOK,
    KV_SLOT_ORDER_LIBRARIES,
)

#: On sm107, the built-in model's SM103-measured fused kernels, which this target's
#: compositions run (the built-in boundary kernels) and build on.
SM107_FUSED_KERNELS = Precondition(
    "the built-in fused kernels on sm107 (MUSESPARK_OPEN_SM107_FUSED_KERNELS=1)",
    _builtin_switch("_sm107_fused_kernels_enabled", True),
)

#: The built-in fused residual join (its default): every decoder layer's gated residual
#: join runs as the built-in's one Triton kernel, the rounding every composition of
#: this target is written and measured against.
FUSED_RESIDUAL = Precondition(
    "the built-in fused residual join (MUSESPARK_OPEN_FUSED_RESIDUAL on, its default)",
    _builtin_switch("_fused_residual_enabled", True),
)

#: The built-in unfused pre-attention prep (its default). The built-in's opt-in fused
#: pre-attention (MUSESPARK_OPEN_FUSED_PREATTN) stays off by the built-in's own account
#: until its open streamed-versus-unstreamed canary failure is traced; a deployment that
#: sets it is refused, not served, whatever fast paths the composition carries.
UNFUSED_PREATTENTION = Precondition(
    "the built-in unfused pre-attention prep (MUSESPARK_OPEN_FUSED_PREATTN off, its default)",
    _builtin_switch("_fused_preattention_enabled", False),
)

#: The one-sided NVLink MoE communication on every MoE layer: the communication factory's
#: choice under attention DP with moe_tp 1 when TRTLLM_FORCE_COMM_METHOD does not name
#: another. Every dispatch and combine of this target goes through those objects.
NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER = Precondition(
    "the NVLinkOneSided MoE communication on every MoE layer (attention DP, moe_tp 1, "
    "TRTLLM_FORCE_COMM_METHOD unset)",
    _nvlink_one_sided_on_every_moe_layer,
)


def preconditions(paths: FrozenSet[str], served: TargetPaths) -> Tuple[Precondition, ...]:
    """The preconditions of a model built with ``paths`` from composition ``served``."""
    return tuple(p for p in PRECONDITIONS if p.needed(paths)) + tuple(served.preconditions)


def missing_preconditions(
    text_model: Any, model_config: Any, required: Iterable[Precondition]
) -> List[str]:
    """The requirements of ``required`` this rank's built model does not meet. Changes nothing."""
    return [p.requirement for p in required if not p.holds(text_model, model_config)]


# --------------------------------------------------------------------------
# Capacity gates (machinery; no fast path of this target is capacity-gated)
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CapacityGate:
    """A served fast path left out above a request capacity, because of what it costs.

    ``path`` (and every fast path built on it) is in the plan only when the engine's
    ``max_batch_size`` is at most ``most_requests``; an unknown ``max_batch_size``
    leaves it out. ``cost`` says in words what the path takes from the deployment.
    """

    path: str
    most_requests: int
    cost: str


#: The fast paths a plan carries only at a few concurrent requests: none.
CAPACITY_GATES: Tuple[CapacityGate, ...] = ()


def capacity_gated(
    paths: FrozenSet[str], max_batch_size: Optional[int]
) -> Tuple[FrozenSet[str], List[CapacityGate]]:
    """``paths`` without the gates closed at ``max_batch_size``, and the gates that closed.

    A gate closes when its path is in ``paths`` and ``max_batch_size`` is None or above
    its ``most_requests``; the path and its dependents leave the set, which stays closed
    under ``depends_on``. Changes nothing.
    """
    closed = [
        gate
        for gate in CAPACITY_GATES
        if gate.path in paths and (max_batch_size is None or max_batch_size > gate.most_requests)
    ]
    if not closed:
        return paths, closed
    return paths - dependents(gate.path for gate in closed), closed


def compose(
    text_model: Any,
    model_config: Any,
    mode: ModelingV2Mode,
    compositions: Mapping[CompositionKey, TargetPaths],
    compute_capability: Optional[Tuple[int, int]],
    max_batch_size: Optional[int] = None,
) -> Plan:
    """The plan this model is built with: its composition's fast paths, or ``NO_PATHS``.

    Call after the built-in constructor and before anything is installed. A deployment
    without a composition (``composition``, structural) gets ``NO_PATHS`` under
    ``auto`` and raises under ``require``. Otherwise the plan is the composition's fast
    paths less those a capacity gate closes at the engine's ``max_batch_size`` (none
    is gated), and the preconditions of those paths and of the composition are checked
    once, agreed over the TP group (collective; every rank returns the same plan or
    raises the same error). The composition line is logged either way.

    Raises:
        ValueError: under ``modeling_v2="require"`` when the deployment has no
            composition; under any mode when a precondition is missing on some rank.
    """
    served = composition(model_config, compositions, compute_capability)
    if served is None:
        require_served(model_config, mode, compositions, compute_capability)
        reason = unserved_reason(model_config, compositions, compute_capability)
        logger.info(
            f"{TAG} dep8: no composition for this deployment ({reason}); running the built-in "
            "modules through the target"
        )
        return NO_PATHS
    mapping = getattr(model_config, "mapping", None)
    paths, gated = capacity_gated(frozenset(served.served), max_batch_size)
    local = missing_preconditions(text_model, model_config, preconditions(paths, served))
    missing = agreed_union(mapping, local)
    composed = (
        f"{TAG} sm{sm_of(compute_capability)} dwdp{dwdp_size(mapping)} on "
        f"{served.topology.description}, speculation "
        f"{speculation_of(getattr(model_config, 'spec_config', None))}"
    )
    if missing:
        raise ValueError(f"{composed}: the composition needs " + "; ".join(missing))
    plan = Plan(paths)
    for gate in gated:
        composed += (
            f" without {gate.path} (max_batch_size {max_batch_size} above {gate.most_requests};"
            f" it costs {gate.cost})"
        )
    logger.info(f"{composed}: {plan.describe()}")
    return plan


# --------------------------------------------------------------------------
# Install refusals agreed over the TP group (all eight ranks under attention DP)
# --------------------------------------------------------------------------
_T = TypeVar("_T")


def group_size(mapping) -> int:
    """The TP group size of ``mapping`` (1 for None or an object without ``tp_size``)."""
    return int(getattr(mapping, "tp_size", 1) or 1) if mapping is not None else 1


def agreed_refusal(mapping, local: Optional[str]) -> Optional[str]:
    """``local`` (this rank's reason to refuse, or None) as all of ``mapping``'s TP group agrees.

    Collective over the TP group when it has more than one rank: every rank of the
    group must call it at the same point, whatever its own reason. A group of one
    returns ``local``. Returns None when no rank refuses; the reason itself when every
    rank gives the same one; otherwise the distinct reasons, followed by the TP ranks
    that gave one. Changes nothing.
    """
    if group_size(mapping) <= 1:
        return local
    everyone = Distributed.get(mapping).tp_allgather(local, small_payload=True)
    refused = [(rank, why) for rank, why in enumerate(everyone) if why is not None]
    if not refused:
        return None
    reasons = sorted({why for _, why in refused})
    if len(refused) == len(everyone) and len(reasons) == 1:
        return reasons[0]
    ranks = [rank for rank, _ in refused]
    return f"{'; '.join(reasons)} (on TP ranks {ranks} of {len(everyone)})"


def agreed_install(
    mapping,
    install: Callable[[], _T],
    refusals: Tuple[Type[Exception], ...] = (ValueError,),
) -> _T:
    """``install()``'s result, or its refusal raised on every rank of ``mapping``'s TP group.

    For an installer that runs no collective itself: a ``refusals`` exception it raises
    on this rank is held, every rank's outcome is agreed (``agreed_refusal``, collective
    when the group has more than one rank, so every rank calls this at the same point),
    and every rank raises the agreed reason as a ``ValueError`` when any rank refused.
    An exception outside ``refusals`` propagates unagreed.
    """
    result = None
    held: Optional[Exception] = None
    try:
        result = install()
    except refusals as error:
        held = error
    reason = agreed_refusal(mapping, None if held is None else (str(held) or type(held).__name__))
    if reason is not None:
        raise ValueError(reason) from held
    return result


def agreed_union(mapping, local: Sequence[str]) -> List[str]:
    """Every item some rank of ``mapping``'s TP group lists, the same list on every rank.

    Collective over the TP group when it has more than one rank: every rank of the group
    must call it at the same point, whatever it lists. An item only some ranks list
    names those ranks. Changes nothing.
    """
    if group_size(mapping) <= 1:
        return list(dict.fromkeys(local))
    everyone = Distributed.get(mapping).tp_allgather(list(local), small_payload=True)
    ranks: dict = {}
    for rank, items in enumerate(everyone):
        for item in items:
            ranks.setdefault(item, []).append(rank)
    return [
        item if len(seen) == len(everyone) else f"{item} (on TP ranks {seen} of {len(everyone)})"
        for item, seen in ranks.items()
    ]
