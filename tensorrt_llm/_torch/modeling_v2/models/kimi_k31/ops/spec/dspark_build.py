# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The load-time build of the family's DSpark drafter (``ops/spec/dspark_drafter``) and its worker.

The general target, the Helix target and the ``tep`` perf target (on a context server that stores the drafter's
rows) build the same drafter. They give different workers, ``context_kv_only`` values and Helix mappings.
:func:`build_dspark_drafter` is the one build for all of them. :func:`dspark_helix_mapping` is the drafter's Helix
mapping on a Helix TP x CP deployment.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.config import text_config_of
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_prefill_share import (
    disagg_role,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_config import (
    DSPARK_GENERATION_CONTEXT_NOTE,
    dspark_checkpoint_config,
    dspark_sliding_window,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
    K31DSparkDraftModel,
)
from tensorrt_llm._torch.speculative import should_use_separate_draft_kv_cache
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType, Mapping


def dspark_helix_mapping(draft_config: ModelConfig) -> Optional[Mapping]:
    """The DSpark drafter's Helix mapping, which shards its context rows by page over the CP ranks, or None.

    The target's Helix layout, TP x CP: on a Helix deployment the rank with CP rank ``r`` keeps the global pages
    ``g % cp_size == r`` of the one context row per token, as it keeps the target's pages, so every CP group holds
    the whole context and its ranks merge their partials among themselves; the query heads split over the TP
    ranks. ``draft_config.mapping`` (shared with the KV cache creator) becomes that mapping.
    """
    mapping = draft_config.mapping
    if mapping.has_cp_helix():
        mapping = mapping.repurpose_helix_cp_to_tp()
    cp_size = mapping.helix_repurposed_cp_size
    if cp_size <= 1:
        return None
    if mapping.enable_attention_dp or mapping.pp_size != 1 or mapping.tp_size % cp_size:
        raise ValueError(
            "DSpark Helix requires TP x CP ranks without attention DP or pipeline parallelism, got "
            f"tp_size {mapping.tp_size} (CP {cp_size} repurposed), pp_size {mapping.pp_size}, "
            f"attention DP {mapping.enable_attention_dp}."
        )
    sharded = Mapping(
        world_size=mapping.world_size,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        cp_size=cp_size,
        cp_config={"cp_type": CpType.HELIX},
        tp_size=mapping.tp_size // cp_size,
        pp_size=1,
        moe_tp_size=mapping.moe_tp_size,
        moe_ep_size=mapping.moe_ep_size,
        moe_cluster_size=mapping.moe_cluster_size,
        enable_lm_head_tp_in_adp=mapping.enable_lm_head_tp_in_adp,
    )
    frozen, draft_config._frozen = draft_config._frozen, False
    draft_config.mapping = sharded
    draft_config._frozen = frozen
    logger.info(
        f"DSpark context rows are page-sharded over Helix CP{sharded.cp_size} (TP{sharded.tp_size}); "
        f"rank {sharded.rank} owns global pages g % {sharded.cp_size} == {sharded.cp_rank}"
    )
    return sharded


def build_dspark_drafter(
    target: Any,
    model_config: ModelConfig,
    spec_config: Any,
    *,
    make_draft_config: Callable[[ModelConfig, Any], ModelConfig],
    worker_cls: type,
    context_kv_only: bool,
    helix_mapping: Optional[Callable[[ModelConfig], Optional[Mapping]]] = None,
    helix_worker_cls: Optional[type] = None,
    helix_exchange_mapping: Optional[Mapping] = None,
) -> Tuple[K31DSparkDraftModel, Any]:
    """Build the drafter's config, the family's GQA DSpark drafter and the worker, and append the drafter and the
    worker to the epilogue of ``target`` in that order.

    The build sets ``draft_config``, ``use_separate_draft_kv_cache``, ``draft_model`` and ``spec_worker`` on
    ``target``. The drafted block is ``max_draft_len`` wide under the ``shift_label`` convention of the drafter,
    else one wider. The ``block_size`` of the checkpoint does not change it.

    Args:
        target: the causal LM that owns the drafter and the worker.
        model_config: the target's config.
        spec_config: the speculative config.
        make_draft_config: the target's function that makes the drafter's config from ``model_config`` and
            ``spec_config``: its checkpoint under the target's execution layout and KV dtype.
        worker_cls: the worker class when the drafter has no Helix mapping, and also when it has one and
            ``helix_worker_cls`` is None.
        context_kv_only: a disaggregated context server's drafter, which only stores the prompt's context rows.
        helix_mapping: the function that gives the drafter's Helix mapping from its config, or None when the
            drafter keeps its context rows whole on every rank.
        helix_worker_cls: the worker class when the drafter has a Helix mapping.
        helix_exchange_mapping: the target's Helix CP mapping. With it, the drafter's block decode exchanges the
            ranks' partials by head shard over the target's transport. None: the drafter all-gathers them.

    Returns:
        The drafter and the worker.

    Raises:
        ValueError: when the checkpoint has no readable ``config.json``, or when a drafter that drafts has a mask
            token that is not a row of the target's embedding.
    """
    raw = dspark_checkpoint_config(spec_config.speculative_model)
    if raw is None:
        raise ValueError(
            f"The Kimi K3.1 DSpark drafter {spec_config.speculative_model!r} has no readable config.json."
        )
    # The drafter's context lives in the worker's ring or in the unified draft cache of the KV cache manager, as
    # the DFlash2 drafter's does. Thus the engine must build no separate draft KV cache manager for it. The model
    # loader turns the flag off before the KV caches are built (runtime hook ``standalone_dspark_owns_context``)
    # where the target's hooks ask for it. This line covers the other cases.
    spec_config._allow_separate_draft_kv_cache = False
    draft_config = make_draft_config(model_config, spec_config)
    target.draft_config = draft_config
    target.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(spec_config)
    window = dspark_sliding_window(raw)
    helix = None if helix_mapping is None else helix_mapping(draft_config)
    draft_model = K31DSparkDraftModel(
        draft_config,
        max_draft_len=spec_config.max_draft_len,
        window=window,
        mask_token_id=spec_config.mask_token_id,
        context_kv_only=context_kv_only,
        helix_mapping=helix,
        helix_exchange_mapping=helix_exchange_mapping,
    )
    if not context_kv_only:
        vocab_size = text_config_of(model_config.pretrained_config).vocab_size
        if not 0 <= draft_model.mask_token_id < vocab_size:
            # The block's masked slots are looked up in the target's embedding, which has no row past its
            # vocabulary. A context-only drafter does not draft, so it never looks the mask token up.
            raise ValueError(
                f"The DSpark drafter's mask token {draft_model.mask_token_id} is not a row of the Kimi K3.1 "
                f"embedding ({vocab_size} rows); set speculative_config.mask_token_id."
            )
    draft_model.logits_processor = target.logits_processor
    target.draft_model = draft_model
    target.epilogue.append(draft_model)
    # A Helix-sharded drafter context lives in the engine's unified draft cache (the Helix worker).
    if helix is not None and helix_worker_cls is not None:
        worker_cls = helix_worker_cls
    spec_worker = worker_cls(
        spec_config,
        model_config.mapping.mapping_for_full_rows(),
        target.use_separate_draft_kv_cache,
    )
    spec_worker.set_draft_model(draft_model)
    spec_worker.set_target_model(target)
    target.spec_worker = spec_worker
    target.epilogue.append(spec_worker)
    return draft_model, spec_worker


def log_dspark_drafter_build(draft_model: Any, spec_worker: Any) -> None:
    """Log the drafter and the worker that :func:`build_dspark_drafter` built. On a generation server, also log
    which context server can register with it."""
    logger.info(
        f"K3.1 DSpark: drafter {type(draft_model).__name__} (block {draft_model.block_size}) and worker "
        f"{type(spec_worker).__name__}"
    )
    if disagg_role() == "generation":
        # A context server that keeps the engine's GQA drafter's K / V planes is refused at registration.
        logger.info(DSPARK_GENERATION_CONTEXT_NOTE)


__all__ = ["build_dspark_drafter", "dspark_helix_mapping", "log_dspark_drafter_build"]
