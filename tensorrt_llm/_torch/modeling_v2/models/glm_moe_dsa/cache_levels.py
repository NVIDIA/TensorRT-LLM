# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels for the GLM-5.2 targets: a low-precision GPU cache level, read where it is.

A KV cache manager can be built with two GPU cache levels (main's mixed-precision KV dtype as the first N /
last N level method, or cold-page compression with ``cold_page_v2``): level 0 holds the FP8 latent rows the
kernels read, the low level holds 352-byte records of them. A block of a request is in exactly one of the two,
and nothing is moved back in order to be read. The engine's DSA attention metadata, which every target of this
family runs on, already splits the step's page table by level (its ``cache_levels`` state, built when the manager
carries the DSA family's reader). What a target has to do is what this module holds:

- **attention** (:func:`selected_rows`): after top-k, and after the step's new latent rows were appended to
  level 0, every selected row is copied (level 0) or dequantized (low level) into an FP8 scratch. The target's
  sparse MLA kernel takes that scratch as its KV pool and the returned rows as its global row indices: the
  kernel is unchanged and reads rows prepared for it.
- **indexer, generation** (:func:`decode_logits`): the keys are scored once per level, each pass through that
  level's key view and page table, and merged by the level each block is in.
- **indexer, prefill** (:func:`context_keys`): the keys of a chunk are gathered from level 0 and the keys of
  the blocks in the low level are filled in.

A kernel that forms pool rows itself from the block table (base rows plus a layer offset, the union and the
dense-causal kernels, the cached-prefix gathers of the non-absorbed context attention) reads level 0 only. A
target must not take such a route while :func:`cache_levels_state` answers a state.

**How a target is on.** The KV cache manager class its model class names for the cache levels
(``cache_levels_kv_cache_manager_cls``; the engine builds it only when the levels are on for the executor) is a
subclass of :class:`GlmMoeDsaCacheLevelsCacheManager` that says, in its own body,
``cache_levels_modeling_v2_reader = "gather"``. That line is the one place: without it the cache-levels resolution
keeps the general reason "a Modeling V2 target was selected", the method is inactive and the manager is built
with one GPU level, as before. With nothing configured no reader exists, :func:`cache_levels_state` answers None
and none of this runs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Optional

import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import KIND_GATHER
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.sparse_dsa import cache_levels_of
from tensorrt_llm.logger import logger

#: The name of the declaration (read from the class's own body by the cache-levels resolution; not inherited).
READER_DECLARATION = "cache_levels_modeling_v2_reader"
#: The reader kind the targets of this family are wired to: the gather after top-k.
READER_KIND = KIND_GATHER

_said: set[str] = set()


def _say_once(message: str) -> None:
    if message not in _said:
        _said.add(message)
        logger.info(message)


def cache_levels_state(md: object) -> Optional[object]:
    """The two-level read state of the step's attention metadata, or None when the forward reads one GPU
    level: nothing configured, a manager without a low GPU level, or a forward on another manager than the
    one the state was built for (the draft layers on a separate draft KV cache manager)."""
    return cache_levels_of(md)


class _Layer:
    """What the reader asks of an attention layer: the model layer and its place in the manager."""

    __slots__ = ("layer_idx",)
    #: The targets score the generation keys with the CuTe DSL paged MQA logits op.
    use_cute_dsl_paged_mqa_logits = True

    def __init__(self, layer_idx: int) -> None:
        self.layer_idx = int(layer_idx)

    def get_local_layer_idx(self, metadata: object) -> int:
        return metadata.kv_cache_manager.layer_offsets[self.layer_idx]


def selected_rows(
    state: object, md: object, layer_idx: int, positions: torch.Tensor, is_generation: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows one layer's sparse MLA reads for its selection, each from the GPU level its block is in.

    Called after the layer appended the step's new latent rows to level 0 and before its sparse MLA kernel.
    ``positions`` are the ``[query rows, top-k]`` int32 KV positions each query row selected (-1 padded), of the
    generation rows or the context rows (``is_generation``). Returns ``(pool, rows)``: the FP8 scratch of 576-byte
    rows the kernel takes as its KV pool, and each selected position's row in it (-1 where ``positions`` is -1).
    Raises RuntimeError when the reader did not leave the rows in that scratch.
    """
    args = SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None))
    rows = state.gather_rows(_Layer(layer_idx), md, positions, args, is_generation)
    pool = md.nvfp4_mla_fp8_scratch if is_generation else md.nvfp4_mla_context_fp8_scratch
    base = args.sparse_runtime_params.aux_kv_cache_pool_ptr
    if pool is None or base != pool.data_ptr():
        raise RuntimeError(
            f"Cache levels read: layer {layer_idx}: the rows of the "
            f"{'generation' if is_generation else 'context'} selection were not gathered into the scratch; a "
            "Modeling V2 target's sparse MLA kernel takes one pool tensor and reads nothing else"
        )
    _say_once(
        f"Cache levels read: Modeling V2 target on {type(md.kv_cache_manager).__name__}: the sparse MLA kernels "
        "of the target read the rows the 'gather' reader prepares after top-k (the scratch as their KV pool, "
        "global row indices)"
    )
    return pool, rows


def decode_logits(
    state: object,
    md: object,
    layer_idx: int,
    run_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    key_pool: torch.Tensor,
    page_table: torch.Tensor,
) -> torch.Tensor:
    """The indexer's logits of the generation rows against the keys of both GPU levels: ``run_logits(key view,
    page table)`` is the target's paged MQA logits call, called once per level; ``key_pool`` / ``page_table`` are
    the layer's level-0 key view and the requests' level-0 key page table."""
    return state.decode_logits(_Layer(layer_idx), md, run_logits, key_pool, page_table)


def context_keys(
    state: object,
    md: object,
    layer_idx: int,
    gather: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    key_pool: torch.Tensor,
    k_token_start: int,
    num_k_tokens: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The indexer keys and scales of one prefill chunk (``num_k_tokens`` from ``k_token_start``), each read from
    the GPU level its block is in: ``gather`` is the target's key gather of level 0 (its full-KV slot mappings skip
    the tokens of the low level, which are filled in from gpu.lo)."""
    layer = _Layer(layer_idx)
    keys, scales = gather(
        key_pool,
        md.slot_mapping_fp8_fullkv,
        md.slot_mapping_scale_fullkv,
        k_token_start,
        num_k_tokens,
        head_dim,
    )
    return state.merge_context_keys(layer, md, keys, scales, k_token_start, num_k_tokens, head_dim)


class GlmMoeDsaCacheLevelsCacheManager(DSACacheManagerV2):
    """The base of the KV cache manager classes the GLM-5.2 Modeling V2 targets declare.

    The DSA family's manager, unchanged. What it adds is about a low-precision GPU cache level only, and runs
    only when the manager has one: the reader it attaches is the DSA family's (kind "gather"), whose rows the
    targets' kernels take from its scratch as ONE pool tensor with row indices.

    A subclass is ON when its own body says ``cache_levels_modeling_v2_reader = "gather"`` (see the module
    docstring); this base class does not say it.
    """

    def attach_cache_levels_reader(self, codec_provider: object) -> Optional[object]:
        reader = super().attach_cache_levels_reader(codec_provider)
        if reader is None:
            return None
        declared = type(self).__dict__.get(READER_DECLARATION)
        if reader.kind != READER_KIND or declared not in (None, reader.kind):
            raise RuntimeError(
                f"Cache levels read: {type(self).__name__} declares the reader kind {declared!r} "
                f"({READER_DECLARATION}); the reader attached is of kind {reader.kind!r}"
            )
        return reader
