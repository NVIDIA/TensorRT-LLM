# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix for the GLM-5.2 targets: a low-precision GPU cache level, read where it is.

A KV cache manager can be built with two GPU cache levels (``kv_cache_compression_config`` names a level
method, such as first N / last N): level 0 holds the FP8 latent rows the kernels read, the low level holds
352-byte records of them. A block of a request is in exactly one of the two, and nothing is moved back in
order to be read. The engine's DSA attention metadata, which every target of this family runs on, already
splits the step's page table by level (its ``level_mix`` state, built when the manager carries the DSA
family's reader). What a target has to do is what this module holds:

- **attention** (:func:`selected_rows`): after top-k, and after the step's new latent rows were appended to
  level 0, every selected row is copied (level 0) or dequantized (low level) into an FP8 scratch. The target's
  sparse MLA kernel takes that scratch as its KV pool and the returned rows as its global row indices. This is
  the default connection of the reader interface: the kernel is unchanged and reads rows prepared for it.
- **indexer, generation** (:func:`decode_logits`): the keys are scored once per level, each pass through that
  level's key view and page table, and merged by the level each block is in.
- **indexer, prefill** (:func:`context_keys`): the keys of a chunk are gathered from level 0 and the keys of
  the blocks in the low level are filled in.

A kernel that forms pool rows itself from the block table (base rows plus a layer offset, the union and the
dense-causal kernels, the cached-prefix gathers of the non-absorbed context attention) reads level 0 only. A
target must not take such a route while :func:`level_mix_state` answers a state.

**How a target is on.** The KV cache manager class its model class names for the cache levels
(``level_mix_kv_cache_manager_cls``; the engine builds it only when the levels are on for the executor) is a
subclass of :class:`GlmMoeDsaLevelMixCacheManager` that says, in its own body,
``level_mix_modeling_v2_reader = "gather"``. That line is the one place: without it the level-mix resolution
keeps the general reason "a Modeling V2 target was selected", the method is inactive and the manager is built
with one GPU level, as before. With nothing configured no reader exists, :func:`level_mix_state` answers None
and none of this runs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Optional

import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.attention.backends.sparse.dsa.level_mix import level_mix_of
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import KIND_GATHER, READ_CONVERT
from tensorrt_llm.logger import logger

#: The name of the declaration (read from the class's own body by the level-mix resolution; not inherited).
READER_DECLARATION = "level_mix_modeling_v2_reader"
#: The reader kind the targets of this family are wired to: the gather after top-k.
READER_KIND = KIND_GATHER

_said: set[str] = set()


def _say_once(message: str) -> None:
    if message not in _said:
        _said.add(message)
        logger.info(message)


def level_mix_state(md: object) -> Optional[object]:
    """The two-level read state of the step's attention metadata, or None when the forward reads one GPU
    level: nothing configured, a manager without a low GPU level, or a forward on another manager than the
    one the state was built for (the draft layers on a separate draft KV cache manager)."""
    return level_mix_of(md)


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

    Call it after the layer appended the step's new latent rows to level 0 (the rows are copied from there)
    and before its sparse MLA kernel.

    Args:
        state: :func:`level_mix_state` of the step (not None).
        md: The step's attention metadata.
        layer_idx: The model layer.
        positions: ``[query rows, top-k]`` int32, contiguous: the KV positions each query row selected in its
            request, a valid prefix followed by -1. The generation rows of the step, or its context rows.
        is_generation: Which of the two ``positions`` are.

    Returns:
        ``(pool, rows)``: ``pool`` is a contiguous FP8 tensor of 576-byte rows that the kernel takes as its KV
        pool, ``rows`` ``[query rows, top-k]`` int32 the row of each selected position in it (the kernel's
        global row indices), -1 where ``positions`` is -1.

    Raises:
        RuntimeError: The reader did not leave the rows in the scratch of the default connection.
    """
    args = SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None))
    rows = state.gather_rows(_Layer(layer_idx), md, positions, args, is_generation)
    pool = md.nvfp4_mla_fp8_scratch if is_generation else md.nvfp4_mla_context_fp8_scratch
    base = args.sparse_runtime_params.aux_kv_cache_pool_ptr
    if pool is None or base != pool.data_ptr():
        raise RuntimeError(
            f"Level-mix read: layer {layer_idx}: the rows of the "
            f"{'generation' if is_generation else 'context'} selection were not gathered into the scratch of "
            f"the default connection (the reader's connection is {getattr(state, 'mode', None)!r}); a "
            "Modeling V2 target's sparse MLA kernel takes one pool tensor and reads nothing else"
        )
    _say_once(
        f"Level-mix read: Modeling V2 target on {type(md.kv_cache_manager).__name__}: the sparse MLA kernels "
        "of the target read the rows the 'gather' reader prepares after top-k (the scratch as their KV pool, "
        f"global row indices); connection {state.mode!r}"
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
    """The indexer's scores of the generation rows against the keys of both GPU levels.

    Args:
        state: :func:`level_mix_state` of the step (not None).
        md: The step's attention metadata.
        layer_idx: The model layer of the indexer.
        run_logits: ``(key view, page table [sequences, blocks]) -> logits [query rows, KV positions]``: the
            target's paged MQA logits call with every other argument bound. It is called once per level (the
            returned buffer may be the same one each time).
        key_pool: The layer's level-0 key view.
        page_table: The generation requests' level-0 key page table (the blocks of the low level are page 0
            in it), one row per sequence.

    Returns:
        The logits of every (query row, KV position), each from the level its block is in.
    """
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
    """The indexer keys and scales of one prefill chunk, each read from the GPU level its block is in.

    Args:
        state: :func:`level_mix_state` of the step (not None).
        md: The step's attention metadata (its full-KV slot mappings skip the tokens of the low level).
        layer_idx: The model layer of the indexer.
        gather: The target's key gather: ``(key view, fp8 mapping, scale mapping, first token, tokens, key
            bytes) -> (keys [tokens, key bytes] fp8, scales [tokens, 1] fp32)``.
        key_pool: The layer's level-0 key view.
        k_token_start: First context KV token of the chunk.
        num_k_tokens: KV tokens of the chunk.
        head_dim: Key bytes per token.

    Returns:
        ``(keys, scales)`` as ``gather`` returns them, with the tokens of the low level filled in.
    """
    layer = _Layer(layer_idx)
    one_pass = state.gather_context_keys(layer, md, k_token_start, num_k_tokens, head_dim)
    if one_pass is not None:
        return one_pass
    keys, scales = gather(
        key_pool,
        md.slot_mapping_fp8_fullkv,
        md.slot_mapping_scale_fullkv,
        k_token_start,
        num_k_tokens,
        head_dim,
    )
    return state.merge_context_keys(layer, md, keys, scales, k_token_start, num_k_tokens, head_dim)


class GlmMoeDsaLevelMixCacheManager(DSACacheManagerV2):
    """The base of the KV cache manager classes the GLM-5.2 Modeling V2 targets declare.

    The DSA family's manager, unchanged. What it adds is about a low-precision GPU cache level only, and runs
    only when a level method is configured: the reader it attaches (the DSA family's, kind "gather") offers
    the default connection alone. The targets' kernels take ONE pool tensor with row indices, so the rows
    always come from the reader's scratch; ``direct`` (level-0 rows where they lie, counted from an address
    below both) is not offered and a deployment that asks for it runs the default connection.

    A subclass is ON when its own body says ``level_mix_modeling_v2_reader = "gather"`` (see the module
    docstring); this base class does not say it.
    """

    def attach_level_mix_reader(self, codec_provider: object) -> Optional[object]:
        reader = super().attach_level_mix_reader(codec_provider)
        if reader is None:
            return None
        declared = type(self).__dict__.get(READER_DECLARATION)
        if reader.kind != READER_KIND or declared not in (None, reader.kind):
            raise RuntimeError(
                f"Level-mix read: {type(self).__name__} declares the reader kind {declared!r} "
                f"({READER_DECLARATION}); the reader attached is of kind {reader.kind!r}"
            )
        convert_only = frozenset({READ_CONVERT})
        if reader.connections != convert_only:
            reader.connections = convert_only
            reader.decide_from_environment()
            # Say again which connection reads the low GPU level, now with what this class offers.
            reader.attach(self)
        return reader
