# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights this target expects: the Muse Spark Open NVFP4 checkpoint, as the built-in loads it.

The target's module tree is the built-in model's, so the built-in loader maps every
checkpoint tensor: the open-format renames, the stacked NVFP4 experts and their scales,
the head-interleaved query and output-gate projection, and the perception towers when
they are built. Under attention data parallelism every rank loads every attention
weight and the head unsharded, and its own 32 of the 256 experts.

``install_loaded_features`` then runs the installers of the plan's load-hook fast paths
(``LOAD_INSTALLERS``) on a model whose weights are final, collectively, before any
CUDA graph is captured. Each installer is idempotent, because the loader's post-load
walks reach the shell again (``post_load_weights``, ``cache_derived_state``):
``static_expert_placement`` checks that the load was the placed one, ``expert_tactics`` checks
its table against each flat MoE layer's loaded geometry, ``vocab_parallel_head``
(``install_vocab_parallel_head``) keeps the rank's vocab shard of the loaded head, swaps the
vocab-parallel head in and frees the full head, so the KV-cache estimation that follows the
load sees the memory free, and ``a2a_decode`` / ``a2a_context_combine`` re-class every MoE
layer's communication object and load their CUDA libraries (agreed) and the symmetric sync
region (collective); ``a2a_stack`` then puts the stack protocol ahead of the v2 one on the
flat-chain layers, with its two libraries (agreed), its two symmetric regions and one persistent
expert buffer set (collective).

No expert placement ships: a placement fitted offline and frozen is static EPLB, which this target
does not use. ``PLACEMENT_FILES`` and ``GEN_PLACEMENTS``
are empty, no composition serves ``static_expert_placement`` and ``GEN_PLACEMENT_ENV`` is refused,
so the built-in loader and expert order serve. The placed text loader (``load_text_placed`` /
``load_layer_placed``: the built-in text loader with each MoE layer's router / expert-bias / expert
block relabelled by a placement file) is kept but unreached. Every other step reuses the built-in
loader's helpers by import; the built-in module functions are never patched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch

from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import dispatch as _dispatch


def _mapping(shell: Any) -> Any:
    return getattr(getattr(shell, "model_config", None), "mapping", None)


def install_expert_tactics(shell: Any, plan: "_dispatch.Plan") -> None:
    """``expert_tactics``: every flat MoE layer's expert call names its tactic per tuning bucket
    (``kernels.expert_tactics.table``), checked against the catalog entry's declared domain for the
    layer's loaded geometry (``check_table``, once per distinct geometry), on every rank, the
    refusal agreed. Idempotent.

    Raises:
        ValueError: if no layer runs the flat chain, the table lacks a bucket a layer's rule can
            return (e.g. ``max_num_tokens`` above 8192 per rank), or a table entry is outside the
            catalog entry's domain for a layer's geometry.
    """
    from tensorrt_llm.logger import logger

    from .kernels.expert_tactics.table import ExpertTactics, check_table, domain_text
    from .kernels.flat_moe import expert_arguments
    from .moe import Dep8MoE

    moes = [
        (index, layer.feed_forward)
        for index, layer in enumerate(shell.llm.model.layers)
        if isinstance(layer.feed_forward, Dep8MoE)
    ]
    if moes and all(moe._d8_tactics is not None for _, moe in moes):
        return

    def install():
        if not moes:
            raise ValueError(
                f"{_dispatch.TAG} dep8 expert_tactics: no layer runs the flat MoE chain"
            )
        tables, refusals = [], []
        checked: Dict[Tuple, list] = {}  # the check reads only the call's sizes: once per geometry
        for index, moe in moes:
            arguments = expert_arguments(moe.experts.backend)
            tactics = ExpertTactics.for_call(arguments)
            geometry = (moe.expert_hidden_size, moe.top_k) + tuple(
                (name, int(value))
                for name, value in sorted(arguments.items())
                if isinstance(value, (bool, int))
            )
            if geometry not in checked:
                checked[geometry] = check_table(
                    arguments, moe.expert_hidden_size, moe.top_k, tactics
                )
            bad = checked[geometry]
            if bad:
                refusals.append(f"layer {index}: " + "; ".join(bad))
            tables.append((moe, tactics))
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 expert_tactics cannot serve " + " | ".join(refusals)
            )
        for moe, tactics in tables:
            moe._d8_tactics = tactics
        return tables[0][1]

    tactics = _dispatch.agreed_install(_mapping(shell), install)
    logger.info(
        f"{_dispatch.TAG} dep8 expert_tactics installed: the expert runner of the {len(moes)} flat MoE "
        f"layers takes the named tactic of its tuning bucket ({len(tactics.table)} buckets, "
        f"{min(tactics.table)}..{max(tactics.table)}; bucket 32 {list(tactics.table[32])}), "
        f"checked against the catalog entry's declared domain ({domain_text(tactics.sm)}) and holding every bucket "
        "the layers' rule can return"
    )


def install_cute_experts(shell: Any, plan: "_dispatch.Plan") -> None:
    """``cute_experts``: every flat MoE layer's expert call of a prefill round runs on the Rubin CuTe
    DSL grouped GEMMs (``kernels.cute_experts.install``: the layers' facts checked, the kernels of
    every K form compiled on every rank, the refusal agreed). Idempotent.

    Raises:
        ValueError: if some rank is not sm107, has no flat-chain layer, refuses a layer or cannot
            build the kernels (agreed).
    """
    from tensorrt_llm.logger import logger

    from .kernels import cute_experts
    from .moe import Dep8MoE

    moes = [
        (index, layer.feed_forward)
        for index, layer in enumerate(shell.llm.model.layers)
        if isinstance(layer.feed_forward, Dep8MoE)
    ]
    if moes and all(moe._d8_cute is not None for _, moe in moes):
        return
    cute_experts.install(moes, _mapping(shell))
    logger.info(
        f"{_dispatch.TAG} dep8 cute_experts installed: the expert runner of the {len(moes)} flat MoE layers "
        f"runs rounds of {cute_experts.MIN_TOKENS_PER_RANK}..{cute_experts.MAX_TOKENS_PER_RANK} tokens per rank "
        f"on the CuTe DSL grouped GEMMs (K forms per bucket {sorted(cute_experts.BUCKET_K_FORMS.items())})"
    )


def install_static_expert_placement(shell: Any, plan: "_dispatch.Plan") -> None:
    """``static_expert_placement``: the relabelling happens inside ``load`` (before the weights are
    transformed); this checks, on every rank and agreed, that the load this shell ran was the
    placed one -- a load path that skipped ``load_weights`` would serve the checkpoint's expert
    order under a composition that names the placement. Idempotent.

    Raises:
        ValueError: if the shell's weights were not loaded with the placement.
    """

    def install():
        placement = getattr(shell, "_d8_placement_applied", None)
        if placement is None:
            raise ValueError(
                f"{_dispatch.TAG} dep8 static_expert_placement: the weights were not loaded through "
                "load_text_placed (a load path that skips the shell's load_weights)"
            )
        return placement.sha256

    _dispatch.agreed_install(_mapping(shell), install)


def install_vocab_parallel_head(shell: Any, plan: "_dispatch.Plan") -> None:
    """``vocab_parallel_head``: replace the loaded full LM head by the rank's vocab shard.

    Collective over the eight ranks, in this order on every rank: the refusal, agreed; the
    head library's build and load, agreed; the MNNVL workspace (its allocation is collective);
    the shard copy; the swap of ``shell.llm.lm_head``; the full head's release and the
    allocator's cache, so the memory is free before the KV-cache estimation. The epilogue
    table is built here, eagerly, from the processor's ``softcap`` op (``fused_softcap``).
    Idempotent: a shell whose head is already vocab-parallel is left as it is.

    Raises:
        ValueError: if a rank's head cannot be vocab-parallel (agreed over the TP group).
        RuntimeError: if the library fails to load on a rank (agreed).
    """
    import gc

    from .kernels.vocab_parallel_head import head as _head
    from .ops.head._lm_head import library as _library

    lm = shell.llm
    full = lm.lm_head
    if getattr(full, "dep8_vocab_parallel", False):
        return
    model_config = getattr(lm, "model_config", None) or shell.model_config
    mapping = model_config.mapping
    local = _head.refusal(full, model_config)
    if local is None and not hasattr(lm.logits_processor, "epilogue"):
        local = "the logits processor has no fused_softcap epilogue"
    refused = _dispatch.agreed_refusal(mapping, local)
    if refused is not None:
        raise ValueError(f"{_dispatch.TAG} dep8 vocab_parallel_head cannot serve: {refused}")
    lib = _library.load_agreed(mapping)
    weight = full.weight
    device = weight.device
    head = _head.Dep8VocabParallelHead(
        int(full.num_embeddings), int(full.embedding_dim), weight.dtype, mapping, lib, device
    )
    with torch.no_grad():
        head.weight.copy_(weight[head.vocab_start : head.vocab_start + head.vocab_per_rank])
    head.set_epilogue(lm.logits_processor.epilogue)
    freed = weight.numel() * weight.element_size()
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    lm.lm_head = head
    if hasattr(lm, "epilogue"):
        lm.epilogue = [head if m is full else m for m in lm.epilogue]
    del full, weight
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    _head.log_install(head, freed, before - torch.cuda.memory_allocated(device))


def install_a2a_decode(shell: Any, plan: "_dispatch.Plan") -> None:
    """``a2a_decode``: every MoE layer's communication re-classed with the v2 round protocol
    (``kernels.a2a_decode.install``: refusal agreed, library loaded agreed, sync region allocated
    collectively). Idempotent."""
    from .kernels import a2a_decode

    a2a_decode.install(shell, plan)


def install_a2a_context_combine(shell: Any, plan: "_dispatch.Plan") -> None:
    """``a2a_context_combine``: every MoE layer's communication gets the persistent-grid combine for
    the stock protocol's large rounds (``kernels.a2a_context_combine.install``: refusal agreed,
    library loaded agreed; after ``a2a_decode``'s re-class). Idempotent."""
    from .kernels import a2a_context_combine

    a2a_context_combine.install(shell, plan)


def install_a2a_stack(shell: Any, plan: "_dispatch.Plan") -> None:
    """``a2a_stack``: every NVFP4 layer's communication takes the composed stack ahead of the v2 protocol
    (``kernels.a2a_stack.install``: refusal agreed, both libraries loaded agreed, regions and the persistent expert
    buffers allocated per shared workspace, the protocol on the 60 flat-chain layers; after ``a2a_decode``'s
    re-class and ``expert_tactics``' tables). Idempotent."""
    from .kernels import a2a_stack

    a2a_stack.install(shell, plan)


#: ``(fast path, install(shell, plan))`` for every fast path the ``load`` hook installs, in
#: install order. Each install is collective over the eight ranks and idempotent.
LOAD_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan"], None]], ...] = (
    ("static_expert_placement", install_static_expert_placement),
    ("expert_tactics", install_expert_tactics),
    ("cute_experts", install_cute_experts),
    ("vocab_parallel_head", install_vocab_parallel_head),
    ("a2a_decode", install_a2a_decode),
    ("a2a_context_combine", install_a2a_context_combine),
    ("a2a_stack", install_a2a_stack),
)


def load(
    shell: Any,
    weights: Any,
    weight_mapper: Optional[Any] = None,
    plan: Optional["_dispatch.Plan"] = None,
) -> Dict[str, int]:
    """Load the checkpoint ``weights`` into ``shell``: the built-in loader, or, when ``plan`` carries
    ``static_expert_placement``, the built-in perception loaders and this target's text loader
    ``load_text_placed`` with the shipped placement (the order the built-in omni loader uses).

    Returns the loader's key-accounting summary.
    """
    if plan is None or not plan.enabled("static_expert_placement"):
        if (os.environ.get(GEN_PLACEMENT_ENV) or "").strip():
            raise ValueError(
                f"{_dispatch.TAG} dep8 {GEN_PLACEMENT_ENV} refused: it names the placement of static_expert_placement, "
                "and the plan has no static_expert_placement"
            )
        return MuseSparkOpenOmniForConditionalGeneration.load_weights(shell, weights, weight_mapper)
    from tensorrt_llm._torch.models.checkpoints.hf import musespark_open_weight_mapper as wm
    from tensorrt_llm.logger import logger

    mapping = _mapping(shell)
    placement = read_placement(
        *placement_file(ep_size=int(getattr(mapping, "moe_ep_size", 8) or 8))
    )
    if shell.mm_encoder is None:
        summary = load_text_placed(shell.llm, weights, placement)
    else:
        open_format = wm.rename_open_format_weights(weights)
        audio_encoder = getattr(shell, "audio_encoder", None)
        accounting = wm.classify_keys(
            list(weights.keys()),
            shell.config.num_hidden_layers,
            load_vision=True,
            load_audio=audio_encoder is not None,
        )
        if audio_encoder is not None:
            wm.load_musespark_open_audio_weights(audio_encoder, weights, accounting)
        wm.load_musespark_open_vision_weights(
            shell.vision_tower, weights, accounting, open_format=open_format
        )
        summary = load_text_placed(
            shell.llm, weights, placement, accounting, open_format=open_format
        )
        logger.info(f"MuseSparkOpenOmni weight accounting: {summary}")
    shell._d8_placement_applied = placement
    return summary


# --------------------------------------------------------------------------------------------
# static_expert_placement: the text loader with the experts relabelled
# --------------------------------------------------------------------------------------------

#: Where a placement file would be read from (``placement/``); no file ships (see the module docstring).
PLACEMENT_FILE = Path(__file__).resolve().parent / "placement" / "ep8_pooled_nogen.json"
#: The shipped placement per EP size: none (static EPLB; see the module docstring).
PLACEMENT_FILES: Dict[int, Path] = {}
#: Names a placement file of ``GEN_PLACEMENTS`` on a generation server; refused, as no composition serves
#: ``static_expert_placement`` and ``GEN_PLACEMENTS`` is empty.
GEN_PLACEMENT_ENV = "MUSESPARK_OPEN_DEP8_GEN_PLACEMENT"
#: The server role the renders state (``ctx`` / ``gen`` / ``agg``); a generation placement needs ``gen``.
ROLE_ENV = "MUSESPARK_OPEN_DEP8_SERVER_ROLE"
ROLES: Tuple[str, ...] = ("ctx", "gen", "agg")


def role(environ: Mapping[str, str] = os.environ) -> Optional[str]:
    """The server role ``ROLE_ENV`` states, or None when unset.

    Raises:
        ValueError: for a value that is not a role.
    """
    value = (environ.get(ROLE_ENV) or "").strip().lower()
    if not value:
        return None
    if value not in ROLES:
        raise ValueError(f"{_dispatch.TAG} dep8 {ROLE_ENV}={value!r}: not one of {list(ROLES)}")
    return value


#: The placement files a generation server may name, each with the sha256 its bytes must have: none (static
#: EPLB; see the module docstring), so ``GEN_PLACEMENT_ENV`` is refused.
GEN_PLACEMENTS: Dict[str, str] = {}


@dataclasses.dataclass(frozen=True)
class Placement:
    """A static expert placement: per layer, ``new_to_old[j]`` is the checkpoint expert that new
    expert id ``j`` is; EP rank ``r`` owns new ids ``[r * E / ep, (r + 1) * E / ep)``."""

    sha256: str
    ep_size: int
    num_experts: int
    new_to_old: Dict[int, torch.Tensor]
    name: str = ""


def placement_file(
    environ: Mapping[str, str] = os.environ, ep_size: int = 8
) -> Tuple[Path, Optional[str]]:
    """The placement file this server loads and the sha256 its bytes must have (None: the shipped file, unpinned):
    ``PLACEMENT_FILES[ep_size]`` unless ``GEN_PLACEMENT_ENV`` names a file of ``GEN_PLACEMENTS``, which only a server
    whose ``MUSESPARK_OPEN_DEP8_SERVER_ROLE`` is ``gen`` may do (a file of another EP size is refused where it is
    applied: ``placement_refusal``).

    Raises:
        ValueError: ``GEN_PLACEMENT_ENV`` set on a server whose role is not ``gen`` (unset included), or naming a
            file that is not in ``GEN_PLACEMENTS``; an EP size without a shipped placement.
    """
    name = (environ.get(GEN_PLACEMENT_ENV) or "").strip()
    if not name:
        if ep_size not in PLACEMENT_FILES:
            raise ValueError(
                f"{_dispatch.TAG} dep8 static_expert_placement: no shipped placement for EP {ep_size} "
                f"(the sizes are {sorted(PLACEMENT_FILES)})"
            )
        return PLACEMENT_FILES[ep_size], None
    server_role = role(environ)
    if server_role != "gen":
        raise ValueError(
            f"{_dispatch.TAG} dep8 {GEN_PLACEMENT_ENV}={name!r}: a generation-server placement; needs "
            f"{ROLE_ENV}=gen, got {server_role!r}"
        )
    if name not in GEN_PLACEMENTS:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {GEN_PLACEMENT_ENV}={name!r}: not one of {sorted(GEN_PLACEMENTS)}"
        )
    return PLACEMENT_FILE.parent / name, GEN_PLACEMENTS[name]


def read_placement(path: Path = PLACEMENT_FILE, sha256: Optional[str] = None) -> Placement:
    """Read and check a placement file: its bytes have ``sha256`` (when given), every listed layer
    gives every expert an owner rank, and every rank owns ``num_experts / ep_size`` experts (kept in
    ascending checkpoint order).

    Raises:
        ValueError: for other bytes than ``sha256``, another format, a layer without an owner per
            expert, or unequal ranks.
    """
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if sha256 is not None and digest != sha256:
        raise ValueError(f"{_dispatch.TAG} placement {path}: sha256 {digest}, want {sha256}")
    doc = json.loads(raw)
    if doc.get("format") != "dep8_eplb/v1":
        raise ValueError(
            f"{_dispatch.TAG} placement {path}: format {doc.get('format')!r}, want 'dep8_eplb/v1'"
        )
    num_experts, ep_size = int(doc["num_experts"]), int(doc["ep_size"])
    if ep_size < 2 or num_experts % ep_size:
        raise ValueError(
            f"{_dispatch.TAG} placement {path}: {num_experts} experts over {ep_size} ranks"
        )
    per_rank = num_experts // ep_size
    new_to_old = {}
    for key, owner in doc["layers"].items():
        owner = [int(r) for r in owner]
        if len(owner) != num_experts or any(not 0 <= r < ep_size for r in owner):
            raise ValueError(
                f"{_dispatch.TAG} placement {path}: layer {key}: need {num_experts} owner ranks"
            )
        ranks = [[e for e in range(num_experts) if owner[e] == r] for r in range(ep_size)]
        if any(len(ids) != per_rank for ids in ranks):
            raise ValueError(
                f"{_dispatch.TAG} placement {path}: layer {key}: every rank must own {per_rank} experts, "
                f"got {[len(ids) for ids in ranks]}"
            )
        new_to_old[int(key)] = torch.tensor([e for ids in ranks for e in ids], dtype=torch.long)
    return Placement(
        sha256=digest,
        ep_size=ep_size,
        num_experts=num_experts,
        new_to_old=new_to_old,
        name=Path(path).name,
    )


def placement_refusal(moe: Any, num_experts: int, placement: Placement) -> Optional[str]:
    """Why ``placement`` cannot relabel this MoE layer, or None: its experts must be expert-parallel
    over the file's EP size, with no load balancer, one slot per expert and the default contiguous
    ownership (the facts the relabelling is exact under)."""
    experts = moe.experts
    ep_size = int(getattr(experts, "ep_size", 1) or 1)
    start, end = getattr(experts, "slot_start", None), getattr(experts, "slot_end", None)
    reasons = []
    if ep_size != placement.ep_size:
        reasons.append(f"moe ep_size {ep_size} != placement ep_size {placement.ep_size}")
    if num_experts != placement.num_experts:
        reasons.append(f"num_experts {num_experts} != {placement.num_experts}")
    if getattr(experts, "layer_load_balancer", None) is not None:
        reasons.append("an MoE load balancer is configured")
    if int(getattr(experts, "num_slots", num_experts)) != num_experts:
        reasons.append("num_slots != num_experts")
    if start is None or list(getattr(experts, "initial_local_expert_ids", None) or []) != list(
        range(start, end)
    ):
        reasons.append("expert ownership is not the default contiguous range")
    return "; ".join(reasons) or None


def load_text_placed(
    model: Any,
    weights: Any,
    placement: Placement,
    accounting: Any = None,
    open_format: Optional[bool] = None,
) -> Dict[str, int]:
    """``load_musespark_open_weights`` (the built-in text loader), copied, each layer loaded by
    ``load_layer_placed``. Every other step is the built-in's own helper, imported."""
    from tensorrt_llm._torch.models.checkpoints.hf import musespark_open_weight_mapper as wm
    from tensorrt_llm.logger import logger

    config = model.config
    if open_format is None:
        open_format = wm.rename_open_format_weights(weights)
    if accounting is None:
        accounting = wm.classify_keys(list(weights.keys()), config.num_hidden_layers)

    wm._load_linear(
        model.model.embed_tokens, wm._materialize(weights, "model.embed_tokens.weight", accounting)
    )
    wm._copy_param(
        model.model.norm.weight, wm._materialize(weights, "model.norm.weight", accounting)
    )
    wm._load_linear(model.lm_head, wm._materialize(weights, "lm_head.weight", accounting))

    relabelled = []
    for layer_idx, layer in enumerate(model.model.layers):
        if load_layer_placed(
            model, layer, layer_idx, weights, accounting, placement, open_format=open_format
        ):
            relabelled.append(layer_idx)

    unexpected = wm._unaccounted_keys(weights, accounting)
    if unexpected:
        raise ValueError(
            f"MuseSparkOpen checkpoint has {len(unexpected)} text tensors this "
            f"model never consumed, e.g. {sorted(unexpected)[:8]}"
        )
    summary = accounting.summary()
    logger.info(f"MuseSparkOpen weight accounting: {summary}")
    logger.info(
        f"{_dispatch.TAG} dep8 static_expert_placement: placement {placement.sha256[:16]} relabelled "
        f"{len(relabelled)} MoE layers ({relabelled[0] if relabelled else '-'}.."
        f"{relabelled[-1] if relabelled else '-'}); file {placement.name or '-'} sha256 {placement.sha256}"
    )
    return summary


def load_layer_placed(
    model: Any,
    layer: Any,
    layer_idx: int,
    weights: Any,
    accounting: Any,
    placement: Placement,
    open_format: bool = False,
) -> bool:
    """``load_layer`` (the built-in), copied; the router / expert-bias / expert block relabels the
    layer's experts by the placement (new expert id ``j`` is checkpoint expert ``new_to_old[j]``):
    the router's expert rows and the bias are permuted, this rank's experts are read from the lazy
    slices of their old ids, and all per-expert global and input scales are permuted. Returns
    whether the layer was relabelled (a layer the placement does not list loads as the built-in).

    Raises:
        ValueError: if the placement lists the layer and cannot apply to it (``placement_refusal``).
    """
    from tensorrt_llm._torch.models.checkpoints.hf import musespark_open_weight_mapper as wm

    config = model.config
    prefix = f"model.layers.{layer_idx}"
    attn_prefix = f"{prefix}.self_attn"
    ffn_prefix = f"{prefix}.feed_forward"

    wm._copy_param(
        layer.pre_qkv_proj_norm.weight,
        wm._materialize(weights, f"{attn_prefix}.pre_qkv_proj_norm.weight", accounting),
    )

    q_weight = wm._materialize(weights, f"{attn_prefix}.q_proj.weight", accounting)
    gate_weight = wm._materialize(weights, f"{attn_prefix}.o_gate_proj.weight", accounting)
    k_weight = wm._materialize(weights, f"{attn_prefix}.k_proj.weight", accounting)
    v_weight = wm._materialize(weights, f"{attn_prefix}.v_proj.weight", accounting)
    if open_format:
        q_weight = wm.interleave_rope_rows(q_weight, config.head_dim)
        k_weight = wm.interleave_rope_rows(k_weight, config.head_dim)
    q_gate = wm.head_interleaved_q_gate(
        q_weight, gate_weight, config.num_attention_heads, config.head_dim
    )
    layer.self_attn.qkv_proj.load_weights(
        [
            {"weight": q_gate},
            {"weight": k_weight},
            {"weight": v_weight},
        ]
    )
    layer.self_attn.prepare_qkv_weight_layout()
    del q_weight, gate_weight, q_gate

    wm._load_linear(
        layer.self_attn.o_proj, wm._materialize(weights, f"{attn_prefix}.o_proj.weight", accounting)
    )

    wm._copy_param(
        layer.add_attn.gate, wm._materialize(weights, f"{prefix}.add_attn.gate", accounting)
    )
    wm._copy_param(
        layer.add_ffn.gate, wm._materialize(weights, f"{prefix}.add_ffn.gate", accounting)
    )
    wm._copy_param(
        layer.pre_ffn_norm.weight,
        wm._materialize(weights, f"{prefix}.pre_ffn_norm.weight", accounting),
    )
    wm._copy_param(
        layer.post_ffn_norm.weight,
        wm._materialize(weights, f"{prefix}.post_ffn_norm.weight", accounting),
    )

    moe = layer.feed_forward
    # -- the relabelled block (the only change from the built-in load_layer) ------------------
    new_to_old = placement.new_to_old.get(layer_idx)
    if new_to_old is not None:
        why = placement_refusal(moe, config.num_experts, placement)
        if why is not None:
            raise ValueError(
                f"{_dispatch.TAG} dep8 static_expert_placement cannot relabel layer {layer_idx}: {why}"
            )
    router_weight = wm._materialize(weights, f"{ffn_prefix}.router.weight", accounting)
    expert_bias = wm._materialize(weights, f"{ffn_prefix}.expert_bias", accounting)
    if new_to_old is not None:
        router_weight = _permute_router(router_weight, new_to_old, config.num_experts)
        expert_bias = expert_bias.index_select(0, new_to_old.to(expert_bias.device))
    wm._load_router(moe, router_weight, config.num_experts, config.hidden_size)
    wm._copy_param(moe.expert_bias, expert_bias)
    # -------------------------------------------------------------------------------------------
    wm._load_linear(moe.pooler, wm._materialize(weights, f"{ffn_prefix}.pooler.weight", accounting))
    wm._load_linear(
        moe.unpooler, wm._materialize(weights, f"{ffn_prefix}.unpooler.weight", accounting)
    )
    wm._copy_param(
        moe.pre_expert_norm.weight,
        wm._materialize(weights, f"{ffn_prefix}.pre_expert_norm.weight", accounting),
    )
    wm._copy_param(
        moe.post_expert_norm_weight,
        wm._materialize(weights, f"{ffn_prefix}.post_expert_norm.weight", accounting),
    )

    experts_prefix = f"{ffn_prefix}.experts"
    is_quantized = f"{experts_prefix}.w13_weight_scale" in weights
    expert_start, expert_end = wm._local_expert_range(moe.experts, config.num_experts)
    # -- the relabelled block -------------------------------------------------------------------
    if not is_quantized and getattr(
        getattr(moe.experts, "backend", moe.experts), "has_nvfp4", False
    ):
        # BF16 experts in the checkpoint, built NVFP4: the checkpoint and the model disagree.
        raise ValueError(
            f"{_dispatch.TAG} dep8: layer {layer_idx}'s experts are BF16 in the checkpoint but were built NVFP4"
        )
    elif new_to_old is None:
        expert_weights = wm.build_expert_weights(
            weights,
            experts_prefix,
            expert_start,
            expert_end,
            config.num_experts,
            config.intermediate_size,
            is_quantized,
            accounting,
        )
    else:
        expert_weights = _build_expert_weights_placed(
            weights,
            experts_prefix,
            expert_start,
            expert_end,
            config.num_experts,
            config.intermediate_size,
            is_quantized,
            accounting,
            new_to_old,
        )
    # -------------------------------------------------------------------------------------------
    moe.experts.load_weights([expert_weights])
    expert_weights.clear()
    return new_to_old is not None


def _permute_router(
    weight: torch.Tensor, new_to_old: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """The router weight with its expert axis permuted (either export orientation; the built-in
    ``_load_router`` then checks and orients it)."""
    if weight.ndim == 2 and weight.shape[0] == num_experts:
        return weight.index_select(0, new_to_old.to(weight.device))
    if weight.ndim == 2 and weight.shape[1] == num_experts:
        return weight.index_select(1, new_to_old.to(weight.device))
    raise ValueError(
        f"{_dispatch.TAG} router weight shape {tuple(weight.shape)} has no expert axis"
    )


def _take_experts(weights: Any, key: str, old_ids, accounting: Any) -> torch.Tensor:
    """Rows ``old_ids`` (in that order) of a stacked expert tensor; contiguous runs read as one
    lazy slice each."""
    accounting.consumed.add(key)
    value = weights[key]
    parts, i = [], 0
    while i < len(old_ids):
        j = i + 1
        while j < len(old_ids) and old_ids[j] == old_ids[j - 1] + 1:
            j += 1
        parts.append(value[old_ids[i] : old_ids[j - 1] + 1])
        i = j
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _build_expert_weights_placed(
    weights: Any,
    prefix: str,
    expert_start: int,
    expert_end: int,
    num_experts: int,
    intermediate_size: int,
    is_quantized: bool,
    accounting: Any,
    new_to_old: torch.Tensor,
) -> Dict[str, Any]:
    """``build_expert_weights`` (the built-in) with expert id ``j`` filled from checkpoint expert
    ``new_to_old[j]``: this rank's weights and block scales, and every expert's global and input
    scales."""
    from tensorrt_llm._torch.models.checkpoints.hf import musespark_open_weight_mapper as wm

    old_local = [int(e) for e in new_to_old[expert_start:expert_end]]
    entries: Dict[str, Any] = {}
    w13 = _take_experts(weights, f"{prefix}.w13_weight", old_local, accounting)
    w2 = _take_experts(weights, f"{prefix}.w2_weight", old_local, accounting)
    for local_idx, expert_id in enumerate(range(expert_start, expert_end)):
        entries[f"{expert_id}.w1.weight"] = w13[local_idx, :intermediate_size]
        entries[f"{expert_id}.w3.weight"] = w13[local_idx, intermediate_size:]
        entries[f"{expert_id}.w2.weight"] = w2[local_idx]

    if not is_quantized:
        return entries

    w13_scale = _take_experts(weights, f"{prefix}.w13_weight_scale", old_local, accounting)
    w2_scale = _take_experts(weights, f"{prefix}.w2_weight_scale", old_local, accounting)
    for local_idx, expert_id in enumerate(range(expert_start, expert_end)):
        entries[f"{expert_id}.w1.weight_scale"] = w13_scale[local_idx, :intermediate_size]
        entries[f"{expert_id}.w3.weight_scale"] = w13_scale[local_idx, intermediate_size:]
        entries[f"{expert_id}.w2.weight_scale"] = w2_scale[local_idx]

    w13_scale_2 = wm._materialize(weights, f"{prefix}.w13_weight_scale_2", accounting)
    w2_scale_2 = wm._materialize(weights, f"{prefix}.w2_weight_scale_2", accounting)
    w13_input_scale = wm._materialize(weights, f"{prefix}.w13_input_scale", accounting)
    w2_input_scale = wm._materialize(weights, f"{prefix}.w2_input_scale", accounting)
    for expert_id in range(num_experts):
        old = int(new_to_old[expert_id])
        entries[f"{expert_id}.w1.weight_scale_2"] = w13_scale_2[old, 0]
        entries[f"{expert_id}.w3.weight_scale_2"] = w13_scale_2[old, 1]
        entries[f"{expert_id}.w2.weight_scale_2"] = w2_scale_2[old]
        entries[f"{expert_id}.w1.input_scale"] = w13_input_scale[old, 0]
        entries[f"{expert_id}.w3.input_scale"] = w13_input_scale[old, 1]
        entries[f"{expert_id}.w2.input_scale"] = w2_input_scale[old]
    return entries


def install_loaded_features(shell: Any, plan: "_dispatch.Plan") -> None:
    """Install the plan's load-hook fast paths on a shell whose weights are final, in order.

    Raises:
        ValueError: if the plan carries a load-hook fast path without an installer, or an
            installer refuses (agreed over the eight ranks).
    """
    missing = _dispatch.uninstallable(plan.paths, "load", LOAD_INSTALLERS)
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no load installer for {missing}")
    for name, install in LOAD_INSTALLERS:
        if plan.enabled(name):
            install(shell, plan)
