# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import weakref
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from tensorrt_llm._device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.custom_ops import inplace_slice_copy
from tensorrt_llm._utils import env_switch, maybe_pin_memory, prefer_pinned
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends import AttentionMetadata
from ..modules.logits_processor import LogitsProcessor
from ..pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from ..pyexecutor.kv_cache.standalone_draft_cache import DeferredDraftHistory
from ..pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from ..pyexecutor.resource_manager import (
    BaseResourceManager,
    ResourceManagerType,
    SpeculativeAcceptance,
)
from .accept_stats import maybe_create_recorder
from .dflash_attention import (
    DFLASH_FOLDED_DECODE_LOWERING,
    get_dflash_paged_append,
    validate_dflash_fa4_runtime,
    validate_dflash_trtllm_gen_runtime,
)
from .interface import SpecMetadata, SpecWorkerBase
from .spec_tail_kernels import (
    DraftBlockPlacement,
    decode_draft_block_table,
    dflash_paged_latent_prepare,
    draft_history_values,
    store_context_latents,
)
from .vocab_parallel import VocabParallelHead, VocabShardedLogits


def _block_counts_are_full_rows(draft_kv_cache_manager) -> bool:
    """Whether every row of the draft block table counts full in ``_ctx_block_counts``.

    ``KVCacheManagerV2.copy_batch_block_offsets`` fills the table with one
    ``copyBatchBlockOffsetsToDevice`` launch, which writes ``BAD_PAGE_INDEX`` as
    0 and every page as ``scale * index`` (kvCacheManagerV2Utils.cu), so no entry
    is negative and every row's count is the table width. A subclass that
    overrides the copy, or the per-layer page-table path, may leave placeholders
    negative, so neither counts as full.
    """
    return (
        isinstance(draft_kv_cache_manager, KVCacheManagerV2)
        and type(draft_kv_cache_manager).copy_batch_block_offsets
        is KVCacheManagerV2.copy_batch_block_offsets
        and not getattr(draft_kv_cache_manager, "_use_per_layer_page_tables", True)
    )


def host_counted_block_width(attn_metadata) -> Optional[int]:
    """Width of each row of ``draft_kv_cache_block_offsets`` that the drafter's refresh counts, when the host can
    tell; else None.

    ``_refresh_ctx_block_tables`` counts one past the last entry ``>= 0`` in each row. When the draft manager's copy
    leaves no negative entry (``_block_counts_are_full_rows``) and the host and device rows have equal width, that
    count is the row width. Any other writer returns None, where only the device knows the count.
    """
    offsets = getattr(attn_metadata, "draft_kv_cache_block_offsets", None)
    manager = getattr(attn_metadata, "draft_kv_cache_manager", None)
    if offsets is None or not _block_counts_are_full_rows(manager):
        return None
    host = getattr(manager, "host_kv_cache_block_offsets", None)
    if host is None or host.dim() != 4 or offsets.dim() != 4 or host.size(-1) != offsets.size(-1):
        return None
    return int(offsets.size(-1))


# Backends that keep the draft's private context K/V in a paged HND pool.
# They share the pool layout, page table and paged append op
_PAGED_ATTENTION_BACKENDS = ("TRTLLM", "FA4")

if TYPE_CHECKING:
    from ...llmapi.llm_args import DFlashDecodingConfig
    from ..pyexecutor.resource_manager import ResourceManager


def dflash_context_dtype(draft_model: nn.Module) -> torch.dtype:
    """Use projection activations for the context cache, not packed weight storage."""
    projection = getattr(draft_model, "fc", None)
    if projection is None:
        return torch.bfloat16
    return getattr(projection, "dtype", projection.weight.dtype)


def last_accepted_hidden(projected_rows: torch.Tensor, num_accepted: torch.Tensor) -> torch.Tensor:
    """Select the target row that predicted each newly committed anchor.

    Rows are [requests, verification tokens, hidden], after the target projection
    and hidden normalization: hidden_norm(fc(target_hidden)). Accepted counts
    include the target's bonus token, so its predicting row is at count minus one.
    """
    indices = (num_accepted - 1).clamp_min(0).long()
    return projected_rows.gather(
        1, indices[:, None, None].expand(-1, 1, projected_rows.shape[-1])
    ).squeeze(1)


def compute_dflash_ctx_buffer_bytes(
    max_batch_size: int,
    max_ctx_len: int,
    block_size: int,
    num_attn_layers: int,
    num_kv_heads_per_rank: int,
    head_dim: int,
    dtype_bytes: int = 2,
    attention_backend: str = "VANILLA",
    page_size: int = 32,
    kv_factor: int = 2,
    paged: Optional[bool] = None,
    extra_request_slots: int = 0,
) -> int:
    """Per-GPU bytes ``_lazy_init_ctx_buffers`` will allocate for the DFlash
    pooled-context K/V buffers.

    Mirrors the allocation exactly: ``max_batch_size + extra_request_slots + 1``
    slots (one scratch slot for padding/warmup dummies), capacity ``max_ctx_len + block_size``
    per slot, ``kv_factor`` halves for every drafter attention layer (K and V,
    so 2; the MLA drafter keeps one latent and no V, so 1). The dense layout
    holds ``kv_factor`` contiguous ``[slots, L, capacity, Hkv, D]`` tensors;
    the paged layout holds one ``[L, pages, kv_factor, Hkv, page, D]`` tensor
    whose per-slot capacity is rounded up to whole pages.

    ``paged`` selects the layout. At runtime the caller passes the resolved
    ``_ctx_paged`` flag (the backend's kernels are paged, or the drafter opts
    into pages itself). When ``None`` -- the config-time estimate, which has
    no drafter to ask -- it falls back to whether ``attention_backend`` is a
    paged backend.
    """
    num_slots = max_batch_size + extra_request_slots + 1
    capacity = max_ctx_len + block_size
    if paged is None:
        paged = attention_backend in _PAGED_ATTENTION_BACKENDS
    if paged:
        pages_per_slot = (capacity + page_size - 1) // page_size
        capacity = pages_per_slot * page_size
    per_slot_elems = kv_factor * num_attn_layers * capacity * num_kv_heads_per_rank * head_dim
    return num_slots * per_slot_elems * dtype_bytes


# Per-GPU bytes held by things the weight/KV accounting cannot see: the CUDA
# context, NCCL buffers, and other non-torch allocations. Observed at ~4 GiB
# per rank on multi-GPU serves ("Memory used after loading model weights
# (outside torch)"); a central estimate, not a bound.
_DFLASH_BUDGET_RUNTIME_OVERHEAD_BYTES = 4 * 1024**3

# Pool-first budget (KV-cache estimation skipped): multiplicative headroom
# for what still lands between KV-pool commit and the lazy buffer
# allocation: autotuner/warmup transients and allocator fragmentation
# (~1.6 GiB consumed between the arena's K and V tensor allocations in live
# validation), the on-disk-vs-resident weight gap (~9% observed:
# quantization scales and workspace load with the weights), and rank 0
# running ~0.7 GiB behind its peers (it hosts the launcher/server process).
# The reported "largest max_batch_size" must be bootable on the WORST rank,
# so the estimate errs low. Live validation on a 4-GPU serve
# (free_gpu_memory_fraction 0.8, max_seq_len 69632): 0.9 and 0.85 OOM'd at
# the arena allocation itself; 0.80 and 0.75 allocated the arena but died
# 0.1-0.2 GiB short during post-arena warmup (CUDA graph capture) -- the
# post-arena consumers are 2-4 GiB and NOT monotone in batch size, so the
# top of the range is razor-thin everywhere. 0.70 buys ~1.4 GiB of real
# margin at ~94% of the empirical ceiling. The value reported is still an
# ESTIMATE of the largest bootable batch size, not a guarantee; the refusal
# message says so and points at free_gpu_memory_fraction as the robust
# lever.
_DFLASH_BUDGET_SAFETY_FACTOR = 0.70

# Arena-first budget (KV-cache estimation runs, the default): additive
# per-GPU reserve for everything that shares the pre-pool headroom with the
# arena and is not the KV pool itself: the activation peak of the profiling
# forward (the arena is allocated inside that forward, so both are resident
# at once), CUDA-graph capture and autotuner workspaces, and allocator
# fragmentation. The post-arena consumers measured 2-4 GiB and the
# fragmentation ~1.6 GiB in the live validation above; 6 GiB covers their
# sum. Additive rather than a fraction: on a 100+ GiB headroom a 0.7 factor
# would discard 30+ GiB the arena can actually use, while the consumers it
# guards against do not scale with headroom.
_DFLASH_BUDGET_ACTIVATION_RESERVE_BYTES = 6 * 1024**3

_WEIGHT_SHARD_SUFFIXES = (".safetensors", ".bin")


def estimate_checkpoint_weight_bytes(checkpoint_dir) -> Optional[int]:
    """Total bytes of the checkpoint's weight shards on disk, or ``None``.

    Serves as a config-time estimate of the resident weight footprint (summed
    over ranks): for the quantized checkpoints this validator sees, weights
    load at their on-disk width, so disk bytes track resident bytes closely.
    ``None`` when the path is not a local directory or holds no recognizable
    shards -- callers must treat the estimate as unavailable, not zero.
    """
    try:
        if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
            return None
        # Many checkpoints ship BOTH .safetensors and .bin copies of the same
        # weights; summing both double-counts and shrinks the budget. Prefer
        # .safetensors when any is present and fall back to .bin only
        # otherwise. Walk subdirectories so sharded layouts are not missed.
        for suffix in _WEIGHT_SHARD_SUFFIXES:
            total = 0
            for root, _dirs, files in os.walk(checkpoint_dir):
                for name in files:
                    if name.endswith(suffix):
                        path = os.path.join(root, name)
                        if os.path.isfile(path):
                            total += os.path.getsize(path)
            if total:
                return total
        return None
    except OSError:
        return None


def derive_dflash_ctx_memory_budget_bytes(
    total_device_memory: int,
    kv_fraction: float,
    per_rank_weight_bytes: Optional[int] = None,
    *,
    arena_before_pool: bool,
) -> int:
    """Estimated per-GPU bytes the pooled-context arena can occupy.

    Which memory the arena competes for depends on when it is allocated
    relative to the KV-cache pool, and ``arena_before_pool`` selects that:

    * ``True`` (KV-cache estimation runs; the default executor path): the
      arena is allocated inside the estimation forward, BEFORE the pool is
      sized, and the pool then takes ``kv_fraction`` of whatever is left.
      The arena only has to fit ``total - runtime overhead - weights``
      minus a reserve for the activations, CUDA graphs and fragmentation
      that share that headroom (``_DFLASH_BUDGET_ACTIVATION_RESERVE_BYTES``).
      ``kv_fraction`` does not bound the arena here; it bounds the pool.
      A config whose arena fits but leaves the pool too small fails later
      with a KV-capacity error, which is clear rather than a bare OOM.
    * ``False`` (estimation skipped: ``TRTLLM_SKIP_KV_CACHE_ESTIMATION``,
      target ``attn_backend == "VANILLA"``, context parallelism): the pool
      is sized from post-load free memory without a forward and commits
      first, so the arena finds ``(1 - kv_fraction)`` of the post-load
      memory, scaled by ``_DFLASH_BUDGET_SAFETY_FACTOR`` for the warmup
      transients that land in the same window.

    ``per_rank_weight_bytes`` (estimated; see
    ``estimate_checkpoint_weight_bytes``) is subtracted when available;
    without it the bound stays optimistic but is still tightened by the
    runtime-overhead and reserve/safety terms.
    """
    usable = total_device_memory - _DFLASH_BUDGET_RUNTIME_OVERHEAD_BYTES
    if per_rank_weight_bytes is not None:
        usable -= per_rank_weight_bytes
    usable = max(0, usable)
    if arena_before_pool:
        return max(0, usable - _DFLASH_BUDGET_ACTIVATION_RESERVE_BYTES)
    return int((1.0 - kv_fraction) * usable * _DFLASH_BUDGET_SAFETY_FACTOR)


def validate_dflash_ctx_buffer_budget(
    *,
    max_batch_size: Optional[int],
    max_num_tokens: Optional[int],
    max_seq_len: Optional[int],
    max_draft_len: int,
    attention_backend: str,
    draft_config: Optional[dict] = None,
    tp_size: int = 1,
    memory_budget_bytes: Optional[int] = None,
    arena_before_pool: bool = True,
    gen_preemption_enabled: bool = False,
    seq_slot_micro_batches: int = 1,
) -> None:
    """Config-time checks for failure modes DFlash otherwise hits late.

    Two late failures become errors here, at engine init, before any memory
    pool commits:

    1. Token budget: every generation request submits ``1 + max_draft_len``
       tokens to the target per step, so
       ``max_batch_size * (1 + max_draft_len)`` must fit in
       ``max_num_tokens``. A violation is not reported at runtime; it
       corrupts memory at engine init instead.
    2. Pooled-context K/V buffers: ``_lazy_init_ctx_buffers`` allocates them
       lazily on the first forward. With KV-cache estimation (the default)
       that is the estimation forward itself, before the pool is sized;
       with estimation skipped it is warmup, after the pool has committed.
       Either way an oversized ``max_batch_size`` dies as a bare CUDA OOM.
       The buffer capacity is ``min(max_seq_len, max_position_embeddings)``
       -- the same clamp ``_lazy_init_ctx_buffers`` applies at allocation
       time, so this estimate matches what it allocates.

    Args:
        max_batch_size: Configured maximum batch size (``None`` skips both
            checks).
        max_num_tokens: Configured token budget per step (``None`` skips the
            token-budget check).
        max_seq_len: Configured maximum sequence length; the buffer capacity
            when set (the drafter's ``max_position_embeddings`` is used only
            as a fallback).
        max_draft_len: Draft tokens per step (K).
        attention_backend: DFlash pooled-context attention backend
            (``VANILLA`` or ``TRTLLM``).
        draft_config: The drafter checkpoint's ``config.json`` contents;
            ``None`` or missing geometry keys skip the buffer check.
        tp_size: Tensor-parallel size; KV heads are sharded across it.
        memory_budget_bytes: Per-GPU byte budget the buffers must fit in
            (``None`` skips the buffer check).
        arena_before_pool: Which headroom ``memory_budget_bytes`` describes
            (see ``derive_dflash_ctx_memory_budget_bytes``); only affects
            the wording and remedy of the refusal.
        gen_preemption_enabled: Reserve private-arena rows for paused requests.
        seq_slot_micro_batches: Micro-batches of ``max_batch_size`` the
            executor's seq-slot pool holds, which the arena spans
            (``pp_size`` under pipeline parallelism). The overlap headroom's
            second micro-batch depends on the target model and the resolved
            KV cache manager, which are unknown here; the arena check in
            ``_lazy_init_ctx_buffers`` sees the resolved pool.

    Raises:
        ValueError: On a token-budget violation or when the pooled-context
            buffers cannot fit the budget, with the fitting value named. For
            the TRTLLM backend, which normally binds the managed pool but can
            fall back to the private arena, an over-budget estimate is warned
            rather than raised.
    """
    if max_batch_size is None:
        return

    K = max_draft_len
    tokens_per_req = 1 + K
    if max_num_tokens is not None:
        tokens_needed = max_batch_size * tokens_per_req
        if tokens_needed > max_num_tokens:
            raise ValueError(
                f"DFlash: max_batch_size ({max_batch_size}) x (1 + max_draft_len "
                f"({K})) = {tokens_needed} exceeds max_num_tokens "
                f"({max_num_tokens}). Every generation request submits "
                "1 + max_draft_len tokens to the target per step, and a "
                "violated token budget fails at engine init without a clear "
                f"error. Set max_num_tokens >= {tokens_needed}, or lower "
                f"max_batch_size to at most {max_num_tokens // tokens_per_req}."
            )

    draft_config = draft_config or {}

    trained_block_size = draft_config.get("block_size") or (
        draft_config.get("dflash_config") or {}
    ).get("block_size")
    if trained_block_size is not None and K < trained_block_size - 1:
        logger.warning(
            f"DFlash: max_draft_len={K} is below the drafter's trained width "
            f"({trained_block_size - 1}): the non-causal draft block runs "
            "narrower than it was trained, which changes every draft "
            "position's prediction and typically lowers acceptance. Set "
            f"max_draft_len={trained_block_size - 1} to draft at the trained "
            "width."
        )

    # The pooled-context buffer capacity is min(max_seq_len,
    # max_position_embeddings). max_seq_len is often unset at config time (it
    # is resolved later from the model config and not written back to the args
    # here), and falling back to the drafter's max_position_embeddings -- often
    # ~1M -- would size the buffers off a length the serve never reaches and
    # refuse every batch size. Skip the buffer-fit check in that case; the
    # token-budget check above still applies.
    if max_seq_len is None:
        return
    if memory_budget_bytes is None:
        return
    num_layers = draft_config.get("num_hidden_layers")
    num_kv_heads = draft_config.get("num_key_value_heads") or draft_config.get(
        "num_attention_heads"
    )
    head_dim = draft_config.get("head_dim")
    if head_dim is None:
        hidden_size = draft_config.get("hidden_size")
        num_heads = draft_config.get("num_attention_heads")
        if hidden_size is not None and num_heads:
            head_dim = hidden_size // num_heads
    if not (num_layers and num_kv_heads and head_dim):
        return

    # Mirror _lazy_init_ctx_buffers' capacity resolution exactly: it clamps
    # with min(runtime max_seq_len, drafter max_position_embeddings), so the
    # config-time estimate here must take the same min or it would approve a
    # budget the lazy allocation never uses (or vice versa). Sizing off
    # max_position_embeddings alone made 1M-position drafters refuse batch
    # sizes their actual serve shape fits with room to spare.
    _ctx_candidates = [
        c for c in (max_seq_len, draft_config.get("max_position_embeddings")) if c is not None
    ]
    max_ctx = min(_ctx_candidates) if _ctx_candidates else 8192
    num_kv_heads_per_rank = (num_kv_heads + tp_size - 1) // tp_size
    # Config-time approximations of the real allocation's inputs: the lazy
    # allocation reads dflash_context_dtype() and _draft_block_width()
    # (both subclass-overridable), whereas here dtype_bytes is derived from
    # config["torch_dtype"] and the block width is hardcoded to K + 1.
    dtype_bytes = 4 if draft_config.get("torch_dtype") in ("float32", "float") else 2
    block_size = K + 1

    from ..pyexecutor.scheduler.gen_preemption import paused_cap

    def _headroom(batch: int) -> int:
        return paused_cap(batch) if gen_preemption_enabled else 0

    # The arena spans the executor's seq-slot pool (compute_max_num_sequences).
    extra_slots = _headroom(max_batch_size)
    pool_batch_slots = max_batch_size * seq_slot_micro_batches
    num_slots = pool_batch_slots + extra_slots + 1
    required = compute_dflash_ctx_buffer_bytes(
        pool_batch_slots,
        max_ctx,
        block_size,
        num_layers,
        num_kv_heads_per_rank,
        head_dim,
        dtype_bytes=dtype_bytes,
        attention_backend=attention_backend,
        extra_request_slots=extra_slots,
    )
    if required <= memory_budget_bytes:
        return
    per_slot = required // num_slots
    fitting_slots = memory_budget_bytes // per_slot
    lo, hi = 0, max(0, int(fitting_slots) - 1)  # one scratch slot
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid * seq_slot_micro_batches + _headroom(mid) + 1 <= fitting_slots:
            lo = mid
        else:
            hi = mid - 1
    fitting = lo
    gib = 1024**3
    if arena_before_pool:
        budget_desc = (
            f"the estimated {memory_budget_bytes / gib:.2f} GiB left free "
            "once the model weights and runtime overhead are resident, less "
            "a reserve for activations and CUDA graphs. These buffers are "
            "allocated inside the KV-cache estimation forward, before the "
            "pool is sized (the pool then takes free_gpu_memory_fraction of "
            "what remains), so an oversized max_batch_size otherwise fails "
            "there with a bare CUDA OOM."
        )
        near_bound_lever = "lower max_batch_size or max_seq_len"
    else:
        budget_desc = (
            f"the estimated {memory_budget_bytes / gib:.2f} GiB left free "
            "once the model weights are resident and the KV-cache pool "
            "commits. With KV-cache estimation skipped these buffers are "
            "allocated lazily during warmup, after the KV cache commits its "
            "pool, so an oversized max_batch_size otherwise fails late with "
            "a bare CUDA OOM."
        )
        near_bound_lever = "lower kv_cache_config.free_gpu_memory_fraction"
    remedy = (
        f"the largest max_batch_size estimated to fit is {fitting} (an "
        "estimate, not a guarantee: CUDA-graph capture and warmup workspaces "
        "also draw on the same headroom; if a config near this bound still "
        f"OOMs, {near_bound_lever})"
        if fitting >= 1
        else "no max_batch_size fits; lower max_seq_len or the drafter context"
    )
    batch_term = (
        f"{seq_slot_micro_batches} x max_batch_size"
        if seq_slot_micro_batches > 1
        else "max_batch_size"
    )
    slot_formula = (
        f"{batch_term} + resident_headroom + 1 slots"
        if gen_preemption_enabled
        else f"{batch_term} + 1 slots"
    )
    message = (
        f"DFlash: the pooled-context K/V buffers for max_batch_size="
        f"{max_batch_size} need {required / gib:.2f} GiB per GPU, exceeding "
        f"{budget_desc} Size formula: "
        f"2 (K and V) x ({slot_formula}) x num_layers x "
        "(max_ctx + block_size) x kv_heads_per_rank x head_dim x dtype_bytes "
        f"= 2 x {num_slots} x {num_layers} x ({max_ctx} + "
        f"{block_size}) x {num_kv_heads_per_rank} x {head_dim} x "
        f"{dtype_bytes}. With the current settings, {remedy}."
    )
    if attention_backend == "TRTLLM":
        # TRTLLM normally binds the KV-cache manager's paged pool and reserves
        # no private arena, so this estimate is usually a false alarm and a
        # hard raise would refuse the common managed-pool config. But the pool
        # is not guaranteed: when it is unavailable (no draft manager, or an
        # incompatible pool/block-table) _lazy_init_ctx_buffers falls back to
        # allocating exactly this private arena. Warn rather than raise so the
        # managed-pool case is not refused while the fallback OOM is not
        # silent; skip_ctx_buffer_budget_check suppresses the warning.
        logger.warning(
            f"{message} TRTLLM normally uses the managed KV-cache pool and "
            "never allocates this arena; if warmup instead falls back to the "
            "private arena, that allocation can exceed the budget and fail."
        )
        return
    raise ValueError(message)


def dflash_draft_slot_ids(
    num_gens: int,
    block_size: int,
    num_draft_tokens: int,
    shift_label: bool,
    device="cuda",
) -> torch.Tensor:
    """Flat indices into the [num_gens * block_size] drafter block outputs
    whose hidden states produce the K draft-token logits per request.

    Plain DFlash (K2.7 convention, shift_label off): the hidden state at
    mask slot j (j = 1..K) predicts draft token j; slot 0 (which holds the
    anchor/bonus token) is unused.

    DSpark shift_label convention (DeepSpec: labels for a block anchored at
    position p are input_ids[p+1 .. p+block_size], so the hidden state at
    block slot j predicts the token at position p+1+j): slots 0..K-1 are
    used, and slot 0 — the anchor token slot — predicts the first draft
    token.
    """
    request_bases = torch.arange(num_gens, dtype=torch.long, device=device) * block_size
    offsets = torch.arange(num_draft_tokens, dtype=torch.long, device=device)
    first_slot = 0 if shift_label else 1
    return (request_bases.unsqueeze(1) + first_slot + offsets.unsqueeze(0)).flatten()


def dflash_noise_block_embedding(
    embed_tokens: nn.Module,
    bonus: torch.Tensor,
    mask_token_id: int,
    block_size: int,
    trained_mask_embedding: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The drafter's input block per request, [len(bonus), block_size, hidden]: slot 0 the bonus token's embedding,
    every other slot the mask token's.

    The mask row is the drafter's own trained one when it has one (``trained_mask_embedding``); otherwise the shared
    lookup's. Both rows go through ``embed_tokens.forward`` (NOT ``.weight[...]``) so TP-sharded vocabs mask out
    ranks that don't own the token id and all-reduce, the mask row included, so every rank makes the same call.

    ``trained_mask_embedding`` ([hidden]) is used as given: the drafter casts it to its own dtype and device at load.
    """
    num_gens = bonus.shape[0]
    mask_tok = torch.full((1,), int(mask_token_id), dtype=torch.long, device=bonus.device)
    combined_embed = embed_tokens(torch.cat([bonus, mask_tok], dim=0))
    embed_bonus = combined_embed[:num_gens]
    embed_mask = combined_embed[num_gens]
    if trained_mask_embedding is not None:
        embed_mask = trained_mask_embedding
    noise_embed_2d = embed_mask.expand(num_gens, block_size, -1).clone()
    noise_embed_2d[:, 0, :] = embed_bonus
    return noise_embed_2d


def dflash_position_ceiling(max_ctx: int, block_size: int, max_draft_len: int) -> int:
    """Positions a drafter that indexes absolute positions must be able to encode.

    The forward reads two position sets past the accumulated context, both
    starting from a ctx_len clamped to ``max_ctx``:

      * block decode  ``ctx_len + num_accepted + j``, ``j in [0, block_size)``
      * context KV    ``ctx_len + [0, max_draft_len]``

    so the largest index is ``max_ctx + max(block_size, max_draft_len + 1) - 1``
    and a table needs one entry more than that. Derived from the runtime
    ``max_ctx`` rather than from model_config: py_executor_creator raises the
    engine's max_seq_len past the configured value and never writes it back, so
    any config-derived reconstruction drifts from what ctx_len is clamped to.
    """
    return int(max_ctx) + max(int(block_size), int(max_draft_len) + 1)


def dflash_allocated_ctx_limit(
    block_counts: torch.Tensor, page_size: int, block_size: int
) -> torch.Tensor:
    """Context length a request may advertise, given the pages it holds.

    ``block_counts`` is each row's extent: one past its last backed entry
    (``decode_draft_block_table``), so positions are absolute even when a
    sliding window released the low entries.

    Leaves ``block_size`` positions of room: the MLA path writes the block's own
    latents at ``ctx_len .. ctx_len + block_size``, so stopping at exactly the
    allocation puts the first of them on an unallocated page, whose table entry
    ``_refresh_ctx_block_tables`` clamped to 0 -- another request's block. A
    silent cross-request write, not a fault.

    Per-request only on the ``python`` V2 backend, which propagates
    ``BAD_PAGE_INDEX``. The default ``cpp`` one maps it to 0
    (kvCacheManagerV2Utils.cu), every row counts full, and this degenerates to
    the block-table-width bound upstream already applied. Do not read a
    per-request guarantee into it there.
    """
    return (block_counts * page_size - block_size).clamp(min=0)


def dflash_windows_span_a_page(windows: Optional[List[Optional[int]]], page_size: int) -> bool:
    """Whether every attention window of a draft pool spans at least a page.

    ``None`` (for the list or an entry) is a layer without a window, which
    keeps every page it was given.
    """
    return all(window >= page_size for window in windows or () if window is not None)


def dflash_rebased_ctx_rows(rows: torch.Tensor, base_pages: torch.Tensor) -> torch.Tensor:
    """Block-table rows shifted left by ``base_pages`` entries each.

    Entry ``j`` of the result names the page entry ``j + base`` of the input
    row named, so a reader that numbers positions from ``base * page_size``
    reaches the same physical pages as one numbering from 0 and never
    addresses an entry below ``base``. Entries shifted in from past the row's
    end repeat the last entry; a reader never dereferences them because its
    sequence length is shortened by the same ``base * page_size``.
    """
    width = rows.size(1)
    index = torch.arange(width, device=rows.device).unsqueeze(0) + base_pages.view(-1, 1)
    return rows.gather(1, index.clamp_(max=width - 1))


def dflash_rebased_ctx_view(
    rows: torch.Tensor, base_pages: torch.Tensor, num_ctx: torch.Tensor, page_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-table rows and context lengths the block decode reads for slots
    whose first ``base_pages`` pages hold no drafter K/V (see
    ``DFlashWorker._ctx_base_pages``).

    The context length is shortened by the base, so the decode never reads
    below it. The decode also writes the block's own K/V through the returned
    rows, at rebased positions ``num_ctx .. num_ctx + block_size``, so entry 0
    of a row has to name a page the request holds. While the context is
    shorter than the base (the first tokens stored inside the rounded-up page)
    it reads nothing and the row is shifted only to the page holding the
    context length, which is the page those tokens were written to. From
    ``base * page_size`` on the shift is the base itself.
    """
    rebase_pages = torch.minimum(base_pages, num_ctx // page_size)
    num_ctx = (num_ctx - base_pages * page_size).clamp(min=0)
    return dflash_rebased_ctx_rows(rows, rebase_pages), num_ctx


@dataclass
class _CaptureWindowPlan:
    total_ctx_tokens: int
    total_kept: int
    single_slice: Optional[tuple[int, int]]
    row_indices_cuda: Optional[torch.Tensor]
    req_slices: list[tuple[int, int]]
    # The kept rows of the step as ascending [lo, hi) ranges, one per request that keeps rows: a
    # tap given exactly these rows, in order, is not sliced again.
    row_ranges: tuple[tuple[int, int], ...] = ()


@dataclass
class DFlashSpecMetadata(SpecMetadata):
    """Metadata for DFlash speculative decoding.

    Captures hidden states from specific target model layers during the target
    forward pass, which are then projected through fc + hidden_norm and fed to
    the DFlash draft model as cross-attention context.
    """

    batch_indices_cuda: Optional[torch.Tensor] = None
    spec_resource_manager: Optional[BaseResourceManager] = None

    # Hidden state capture fields
    layers_to_capture: Optional[List[int]] = None
    hidden_size: int = 0
    max_num_tokens: int = 0
    dtype: torch.dtype = torch.bfloat16
    captured_hidden_states: Optional[torch.Tensor] = None
    # Fold the drafter's capture projection (fc) into the capture: each captured
    # layer adds its fc column block's product to one FP32 [max_num_tokens,
    # fc out_features] accumulator (projected_captures) instead of keeping
    # [max_num_tokens, hidden_size] per layer. For a drafter that reads the
    # captures only through fc, such as a context-KV-only drafter. The
    # projection is bound before every forward (bind_capture_projection); a
    # drafter that cannot provide one gets the plain capture buffer.
    project_captures: bool = False
    projected_captures: Optional[torch.Tensor] = None

    def __post_init__(self):
        self.num_seq_slots = self.num_seq_slots or self.max_num_requests
        self._batch_indices_buffer = DeviceCopyBuffer(
            torch.empty([self.max_num_requests], dtype=torch.int, device="cuda"),
            pin_memory=prefer_pinned(),
        )
        self.batch_indices_cuda = self._batch_indices_buffer.tensor

        self.is_spec_dec_tree = False
        self.is_spec_dec_dynamic_tree = False
        # Log the capture-dtype notice once per metadata object, not once per
        # layer per forward.
        self._warned_capture_dtype = False
        # Per captured layer, the fc column block project_captures multiplies by.
        self._capture_projection: Optional[List[torch.Tensor]] = None
        self._capture_window_plan: Optional[_CaptureWindowPlan] = None
        # projected_captures by width (and rows, when not max_num_tokens), shared
        # with the shallow copies that create_cuda_graph_metadata makes, so every
        # graph bucket accumulates into one buffer whichever metadata binds the
        # projection first.
        if getattr(self, "_projected_captures_by_width", None) is None:
            self._projected_captures_by_width: dict = {}

        # Set up hidden state capture buffer
        if self.layers_to_capture is not None and len(self.layers_to_capture) > 0:
            self.layers_to_capture = sorted(list(self.layers_to_capture))
            self.num_capture_layers = len(self.layers_to_capture)
            # O(1) lookups for is_layer_capture() and maybe_capture_hidden_states()
            self._capture_layer_set = frozenset(self.layers_to_capture)
            self._layer_to_idx = {lid: i for i, lid in enumerate(self.layers_to_capture)}
            if not self.project_captures:
                self._allocate_capture_buffer()
        else:
            self.num_capture_layers = 0
            self._capture_layer_set = frozenset()
            self._layer_to_idx = {}

    def _allocate_capture_buffer(self) -> None:
        # Graph metadata is shallow-copied and initialized for each bucket.
        # Keep the full token-budget scratch buffer shared: model forwards
        # and their consumers are ordered on the same execution stream.
        expected_shape = (self.max_num_tokens, self.hidden_size * self.num_capture_layers)
        if (
            self.captured_hidden_states is None
            or self.captured_hidden_states.shape != expected_shape
            or self.captured_hidden_states.dtype != self.dtype
            or self.captured_hidden_states.device != self.batch_indices_cuda.device
        ):
            self.captured_hidden_states = torch.empty(
                expected_shape, dtype=self.dtype, device=self.batch_indices_cuda.device
            )
            logger.info(
                f"DFlash: capturing hidden states from layers {self.layers_to_capture}, "
                f"buffer shape {self.captured_hidden_states.shape}"
            )

    # A model may own the per-tap projection while metadata owns its retained rows.
    _project_capture_tap = None

    def bind_capture_projection(
        self, blocks: Optional[List[torch.Tensor]], rows: Optional[int] = None, *, project_tap=None
    ) -> None:
        """Set the fc column blocks ``project_captures`` accumulates with.

        Called before every forward, so a reloaded fc weight is picked up. A
        no-op unless ``project_captures`` is set.

        Args:
            blocks: One ``[out_features, hidden_size]`` weight block per
                captured layer, in ``layers_to_capture`` order, such that the
                projection of the concatenated captures is
                ``sum_i hidden_i @ blocks[i].T``. None keeps the plain capture
                buffer.
            rows: The accumulator's rows; ``max_num_tokens`` when None. A
                context-parallel target whose ranks each capture only their own
                rows of the step sizes it to a rank's share.
            project_tap: Optional model implementation that accumulates one retained tap.
        """
        if not self.project_captures or self.num_capture_layers == 0:
            return
        self._project_capture_tap = project_tap
        if blocks is None:
            self._capture_projection = None
            self._allocate_capture_buffer()
            return
        if len(blocks) != self.num_capture_layers or any(
            block.shape[1] != self.hidden_size for block in blocks
        ):
            raise ValueError(
                f"DFlash: the capture projection has {len(blocks)} blocks of "
                f"{[tuple(block.shape) for block in blocks]}, expected "
                f"{self.num_capture_layers} of [*, {self.hidden_size}]."
            )
        out_features = blocks[0].shape[0]
        rows = self.max_num_tokens if rows is None else rows
        key = out_features if rows == self.max_num_tokens else (out_features, rows)
        projected = self._projected_captures_by_width.get(key)
        if projected is None:
            projected = torch.empty(
                (rows, out_features),
                dtype=torch.float32,
                device=self.batch_indices_cuda.device,
            )
            self._projected_captures_by_width[key] = projected
            logger.info(
                f"DFlash: projecting the captures of layers {self.layers_to_capture} "
                f"into an FP32 buffer of shape {tuple(projected.shape)}"
            )
        self.projected_captures = projected
        self._capture_projection = list(blocks)

    def get_projected_captures(self, num_tokens: int) -> Optional[torch.Tensor]:
        """FP32 ``[num_tokens, out_features]`` fc of this forward's captures.

        None unless ``project_captures`` bound a projection; the captures are
        then in ``get_hidden_states`` instead.
        """
        if self._capture_projection is None:
            return None
        plan = getattr(self, "_capture_window_plan", None)
        if plan is not None and num_tokens == plan.total_ctx_tokens:
            return self.projected_captures[: plan.total_kept]
        return self.projected_captures[:num_tokens]

    def prepare(self):
        assert self.request_ids is not None

        num_seqs = len(self.request_ids)
        self._batch_indices_buffer.update(torch.arange(num_seqs, dtype=torch.int))

        # Update slot mapping for DFlash context buffers
        worker = getattr(self, "_dflash_worker", None)
        if worker is not None and worker._ctx_buf_inited:
            # Requests paused in place (GEN slot preemption) keep their slot.
            current = set(self.request_ids) | getattr(self, "paused_in_place_ids", frozenset())
            # Slot lengths (and bases) written in one batch: evicted slots are
            # emptied, newly assigned ones seeded below.
            updates, bases = {}, {}
            for rid in list(worker._req_to_slot.keys()):
                if rid not in current:
                    slot = worker._req_to_slot.pop(rid)
                    updates[slot] = 0
                    worker._req_ctx_pos.pop(rid, None)
                    worker._free_slots.append(slot)

            # A disagg generation worker receives prompt KV instead of
            # prefilling, so _store_prefill_context -- the only other assigner --
            # never runs and every request would land on the dummy slot. The
            # same holds for a request whose slot was evicted above. Each such
            # slot starts empty at its row's absolute position, on a page
            # boundary (_seed_generation_slot).
            num_contexts = max(0, len(self.request_ids) - self.num_generations)
            row_starts = None
            for row, rid in enumerate(self.request_ids[num_contexts:], start=num_contexts):
                if (
                    rid != ATTENTION_DP_DUMMY_REQUEST_ID
                    and rid < worker._graph_dummy_id_floor
                    and rid not in worker._req_to_slot
                ):
                    slot = worker._assign_slot(rid, updates=updates, bases=bases)
                    if slot is None:
                        # Not fatal -- spec dec is lossless, so the dummy-slot
                        # fallback only costs acceptance. Warn so it is not silent.
                        logger.warning(
                            f"DFlash: no free drafter slot for generation request {rid}; "
                            "it shares the dummy slot and will draft poorly."
                        )
                        continue
                    if self.host_position_ids is None or self.seq_lens is None:
                        raise RuntimeError(
                            f"DFlash: no host positions to seed the slot of generation request {rid}"
                        )
                    if row_starts is None:
                        row_starts = [0]
                        for seq_len in self.seq_lens:
                            row_starts.append(row_starts[-1] + int(seq_len))
                    position = int(self.host_position_ids[row_starts[row]])
                    worker._seed_generation_slot(slot, position, updates, bases)
            worker._write_ctx_len(updates, bases)
            if self.is_cuda_graph and self.is_warmup and worker._ctx_unified_cache:
                worker._reseed_warmup_generation_slots(self)

            # Route unknown request IDs (cuda graph padding or warmup dummies)
            # to dummy slot to avoid corrupting real request's context. A
            # generation row with the idle id is a dummy even when a context
            # warmup stored a prompt under that id: its length is not this row's.
            mapping = torch.tensor(
                [
                    worker._dummy_slot
                    if i >= num_contexts and rid == ATTENTION_DP_DUMMY_REQUEST_ID
                    else worker._req_to_slot.get(rid, worker._dummy_slot)
                    for i, rid in enumerate(self.request_ids)
                ],
                dtype=torch.long,
            )
            worker._batch_to_slot_buffer.update(mapping)

    def is_layer_capture(self, layer_id: int) -> bool:
        return layer_id in self._capture_layer_set

    def maybe_capture_hidden_states(
        self, layer_id: int, hidden_states: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> None:
        """Capture hidden states from a target model layer into the buffer.

        The ``residual`` convention is model-specific: Qwen3/Llama-style callers
        pass the pre-add pair and this folds them, while K3 hands in an
        already-mixed aggregated stream value and passes ``residual=None``
        (see the DSpark tap in ``modeling_kimi_linear.py``).

        The buffer is allocated in the target's ``torch_dtype``; a model may
        tap a wider stream (e.g. an FP32 residual folded into a bf16 buffer),
        so convert to the buffer dtype on capture. The drafter consumes
        buffer-dtype-rounded values, so capturing anything wider would shift
        acceptance length.

        With a bound ``project_captures`` projection the layer's fc partial is
        accumulated instead. Captured layers run in ascending order, so the
        first one overwrites the accumulator and the others add to it.
        """
        if self._capture_projection is not None:
            i = self._layer_to_idx.get(layer_id)
            if i is None:
                return
            plan = getattr(self, "_capture_window_plan", None)
            if plan is not None:
                if hidden_states.shape[0] < plan.total_ctx_tokens:
                    raise ValueError("Capture tap has fewer rows than the context window plan")
                hidden_states = hidden_states[: plan.total_ctx_tokens]
                if residual is not None:
                    if residual.shape[0] < plan.total_ctx_tokens:
                        raise ValueError(
                            "Capture residual has fewer rows than the context window plan"
                        )
                    residual = residual[: plan.total_ctx_tokens]
                if plan.total_kept == 0:
                    return
                to_save = hidden_states + residual if residual is not None else hidden_states
                if plan.total_kept < to_save.shape[0]:
                    if plan.single_slice is not None:
                        s0, s1 = plan.single_slice
                        to_save = to_save[s0:s1]
                    elif plan.row_indices_cuda is not None:
                        to_save = to_save.index_select(0, plan.row_indices_cuda)
            else:
                to_save = hidden_states + residual if residual is not None else hidden_states
            block = self._capture_projection[i]
            out = self.projected_captures[: to_save.shape[0]]
            if self._project_capture_tap is not None:
                self._project_capture_tap(to_save, block, out, i == 0)
                return
            to_save = to_save.to(block.dtype)
            # FP32 output of the BF16 GEMM, summed in FP32 across the captured
            # layers in the GEMM epilogue: the single fc GEMM's accumulation,
            # in another order.
            torch.addmm(
                out,
                to_save,
                block.t(),
                out_dtype=torch.float32,
                beta=0 if i == 0 else 1,
                out=out,
            )
            return
        if self.captured_hidden_states is None:
            if self.project_captures and layer_id in self._capture_layer_set:
                raise RuntimeError(
                    "DFlash: project_captures needs bind_capture_projection before the "
                    "first forward."
                )
            return
        i = self._layer_to_idx.get(layer_id)
        if i is not None:
            to_save = hidden_states + residual if residual is not None else hidden_states
            if to_save.dtype != self.captured_hidden_states.dtype:
                if not self._warned_capture_dtype:
                    logger.info(
                        f"DFlash: capture tap for layer {layer_id} is "
                        f"{to_save.dtype}, buffer is "
                        f"{self.captured_hidden_states.dtype}; converting on "
                        f"capture."
                    )
                    self._warned_capture_dtype = True
                to_save = to_save.to(self.captured_hidden_states.dtype)
            inplace_slice_copy(
                self.captured_hidden_states,
                to_save,
                i * self.hidden_size,
                (i + 1) * self.hidden_size,
            )

    def get_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Get captured hidden states (all layers concatenated)."""
        if self.captured_hidden_states is None:
            return None
        return self.captured_hidden_states[
            :num_tokens, : self.hidden_size * self.num_capture_layers
        ]


# Greedy draft tokens from ``[num_gens, K, shard]`` shard block logits:
# ``(draft_model, local_block, inputs) -> [num_gens, K]`` int32.
VocabParallelDraftTokens = Callable[[nn.Module, torch.Tensor, dict], torch.Tensor]


@dataclass
class VocabParallelSelection:
    """The tokens a DFlash worker selects from this rank's vocab shard of the
    target LM head instead of from the gathered logits.

    It exists when the target LM head is an evenly vocab-sharded, gathered TP
    head (:meth:`VocabParallelHead.supports`) and the deployment has neither
    occurrence penalties nor a guided decoder, which both edit the full target
    logits. The target tokens of greedy batches, and of temperature-only
    batches when :attr:`samples`, then come from the shard, and so do greedy
    draft tokens when :attr:`draft_tokens` is set.
    """

    head: VocabParallelHead
    # Temperature-only sampling verified by exact match (no rejection
    # sampling, no top-k/top-p) is drawn from the shard too: the same
    # distribution as the gathered sampler (see VocabParallelHead.sample), but
    # another random stream, so seeded token sequences need not match it.
    samples: bool
    # How greedy draft tokens come from the shard; None when the drafter does
    # not draft through the target's head. Set by
    # :meth:`DFlashWorker.bind_draft_lm_head` after loading, once the drafter
    # has taken over the target's head.
    draft_tokens: Optional[VocabParallelDraftTokens] = None


def check_draft_logits_processor(draft_model) -> None:
    """Require the plain logits processor on a drafter that declares a logit transform.

    The worker applies the transform a drafter's `dflash_config` declares to
    the logits of the drafter's own processor, so that processor must be the
    plain `LogitsProcessor`. One that transforms the logits itself, such as a
    target's, would get the transform a second time.
    """
    declares = (
        getattr(draft_model, "logit_multiplier", 1.0) != 1.0
        or getattr(draft_model, "logit_softcap", None) is not None
    )
    processor = getattr(draft_model, "logits_processor", None)
    if declares and type(processor) is not LogitsProcessor:
        raise RuntimeError(
            "The DFlash drafter declares a logit transform (output_multiplier "
            f"{draft_model.logit_multiplier}, final_logit_softcapping {draft_model.logit_softcap}), "
            f"which assumes the plain LogitsProcessor; got {type(processor).__name__}"
        )


class DFlashWorker(SpecWorkerBase):
    """
    Worker for DFlash speculative decoding.

    DFlash uses the draft model with mask tokens to predict multiple
    draft tokens in parallel. The DFlash draft model uses cross-attention
    to target model hidden states captured from specific layers.

    The target features are projected through fc + hidden_norm and fed
    to the draft model as K/V context in cross-attention. The context
    accumulates across steps - each step adds newly accepted tokens'
    projected hidden states to a per-request buffer, giving the draft
    model the full history of target features.

    Reference: https://arxiv.org/pdf/2602.06036
    """

    # Whether the block decode reads _ctx_block_tables_read, the per-slot view
    # rebased past _ctx_base_pages. Only then can a slot on the managed pool
    # start at an absolute position other than 0 (_ctx_store_start,
    # _seed_generation_slot); a subclass with its own generation-step
    # preparation that reads _ctx_block_tables directly sets it False and
    # numbers every slot from 0.
    _ctx_reads_rebased_view = True
    # Whether the context store builds its per-row allocation on the host where the host knows it
    # (enable_host_ctx_alloc, called by the model that owns the worker). Off, it is read back from the device.
    _host_ctx_alloc_enabled = False
    supports_cp_rejection_sampling = False
    _pending_history = None
    # Whether the bound draft pool releases pages behind a sliding window, and
    # how many tokens it keeps below each window (kv_cache_manager_v2's
    # draft_slot_trail_tokens). Set in _lazy_init_ctx_buffers.
    _ctx_pool_windowed = False
    _ctx_pool_trail = 0

    # A model's opt-ins (the enable_* methods): lean glue, and its one-launch
    # replacements of stock steps (None keeps the stock lines). Class-level so
    # workers built without __init__ take the stock lines.
    _lean_glue = False
    _fused_ctx_store = None
    _fused_prefill_store = None
    _fused_block_refresh = None
    _fused_drafter_inputs = None
    _fused_ctx_advance = None
    _fused_kv_rewind = None
    # The arming model's log tag while its fused store / advance take the int32 accept counts (None: int64).
    _int32_accept_counts = None
    # Width of the draft block table last decoded, and whether every row of
    # it counts full (see _ctx_alloc_tokens): then the per-request allocation
    # the prefill store caps at is known on the host, with no device sync.
    _ctx_table_width = 0
    _ctx_counts_full_row = False

    def __init__(
        self,
        spec_config: "DFlashDecodingConfig",
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
    ):
        super().__init__(use_separate_draft_kv_cache)
        self.spec_config = spec_config
        self.mapping = mapping
        self._resolved_mask_token_id = None
        self._resolved_block_size = None
        self._compute_block_size = None

        # Pre-allocated per-slot context K/V buffers, built lazily on the
        # first forward. Fixed-size so slot-indexed reads/writes are CUDA
        # graph compatible.
        self._ctx_buf_inited = False
        self._ctx_len = None
        # Host shadows of _ctx_len and of each request's prompt progress.
        self._ctx_len_host = None
        self._ctx_position_offset = None
        self._managed_cache_bindings = {}
        self._managed_request_ids = ()
        self._managed_snapshot_slots = None
        self._managed_context_histories: dict[int, tuple[int, int]] = {}
        self._saved_ctx_position_offset = None
        self._req_ctx_pos = {}
        # Snapshot for rolling back in-place _ctx_len updates when a forward
        # fails (or after warmup). See _ensure_spec_dec_state_restored.
        self._saved_ctx_len = None
        self._saved_ctx_len_host = None
        self._saved_req_ctx_pos = None
        self._ctx_len_restore_pending = False
        # Deferred kv_lens_cuda rewind state (see _prepare_kv_for_draft_forward,
        # _apply_kv_rewind_after_draft, _ensure_spec_dec_state_restored).
        self._kv_rewind_pending = False
        self._kv_rewind_amount = None
        self._kv_rewind_nc = None
        self._kv_rewind_bs = None
        self._batch_to_slot_buffer = None
        self._max_ctx = 0
        self._ctx_k_buf = None  # [max_batch+1, L, max_ctx+block, nkv, hd]
        self._ctx_v_buf = None
        # Set by _lazy_init_ctx_buffers; every context write switches on the
        # cache layout rather than on which kernel reads it.
        self._ctx_paged = False
        # [L, pages, K/V, nkv, page, hd] when privately allocated, or the draft
        # KV cache manager's per-layer pool views when bound to it.
        self._ctx_kv_buf = None
        # [L] int64 base addresses of the manager's per-layer pool views.
        self._ctx_kv_ptrs = None
        # Whether a generation step's drafter inputs can be prepared by
        # _prepare_paged_latent_gen_inputs; decided with the pool binding.
        self._paged_latent_prepare = False
        # The manager _ctx_kv_buf is borrowed from, so a swap can be detected.
        self._ctx_kv_manager = None
        # Static per-slot page table for the private arena. When bound to the
        # manager it is replaced by _ctx_block_tables, refreshed per iteration.
        self._ctx_page_table = None
        self._ctx_block_tables = None  # [max_batch+1, max_blocks_per_seq] int32
        # The block table the block decode reads: each row of _ctx_block_tables
        # shifted left by that slot's _ctx_base_pages, so pages below the first
        # position the drafter stored are not addressable.
        self._ctx_block_tables_read = None
        # [max_batch+1] pages below a slot's first stored position: the slot
        # holds no drafter K/V there (a prompt this worker did not prefill, or
        # a prefix the target reused from an unpaired pool). Host shadow and
        # pre-forward snapshots as for _ctx_len.
        self._ctx_base_pages = None
        self._ctx_base_host = None
        self._saved_ctx_base = None
        self._saved_ctx_base_host = None
        self._ctx_block_indptr = None
        # Extent of the pages the manager handed this request (one past its
        # last backed entry), per batch row. Saturates at the table width on
        # the default backend -- dflash_allocated_ctx_limit.
        self._ctx_block_counts = None
        # Host copy of _ctx_block_counts' first rows when this iteration's
        # counts were built on the host (None: read the device tensor).
        self._ctx_block_counts_host: Optional[List[int]] = None
        self._ctx_pool_idx = 0
        self._ctx_layer_ids = None
        self._ctx_unified_cache = False
        self._ctx_block_offset = 0
        self._ctx_block_divisor = 1  # encoded offset -> raw pool block index
        self._ctx_kv_indptr = None
        self._ctx_kv_last_page_len = None
        self._ctx_page_size = 32
        self._ctx_pages_per_slot = 0
        self._ctx_paged_append = None
        # True only when the drafter reads the draft KV cache manager's pool
        # AND that manager joins the target's reuse protocol, which is what
        # makes a reused prefix's drafter K/V still addressable. Set in
        # _lazy_init_ctx_buffers; read by _store_prefill_context.
        self._ctx_reuse_addressable = False
        # Whether a seeded slot may start at the first position of the page
        # holding its row's position (_seed_generation_slot): true when every
        # window of the bound draft pool spans at least a page. Set in
        # _lazy_init_ctx_buffers.
        self._ctx_seed_page_aligned = False
        self._history_window: Optional[int] = None
        self._history_retention: Optional[int] = None
        self._dflash_attention_backend = spec_config.attention_backend
        # Set by bind_target_lm_head.
        self._vocab_parallel: Optional[VocabParallelSelection] = None
        # Set by set_target_model and set_draft_model.
        self._target_model_ref: Optional[weakref.ref] = None
        self._draft_model_ref: Optional[weakref.ref] = None

        # Slot management (Python, updated in prepare() and eager mode)
        self._req_to_slot = {}  # request_id -> slot index
        self._free_slots = deque()  # available slot indices
        self._dummy_slot = None  # for cudagraph padding or warmup dummy requests
        self._graph_dummy_id_floor = 1 << 62

        # Opt-in acceptance-statistics recorder (None unless
        # TLLM_DFLASH_ACCEPT_STATS_DIR is set; see accept_stats.py). Only
        # consulted behind `is not None` checks — zero overhead when off.
        self._accept_stats = maybe_create_recorder(
            spec_config.max_draft_len, getattr(mapping, "rank", 0) or 0
        )
        if self._accept_stats is not None:
            logger.info(
                f"DFlash: acceptance-statistics recording enabled -> {self._accept_stats.path}"
            )

        # type(self), not a literal: a subclass reaches this through super(),
        # so a hardcoded name reports the base class and the log cannot
        # evidence which worker a run actually used.
        logger.info(
            f"{type(self).__name__} initialized with "
            f"use_separate_draft_kv_cache={use_separate_draft_kv_cache}"
        )

    @property
    def max_draft_len(self) -> int:
        return self.spec_config.max_draft_len

    @property
    def _draft_tokens_per_req(self) -> int:
        """Target-forward tokens per gen request: K drafts + 1 bonus.

        Previously this was 2K (K+1 accepted + K-1 mask fillers), but the
        fillers contribute nothing beyond the K+1 prefix the acceptance
        check and context store consume, so carrying them through every
        target layer is wasted work that dominates step time at large batch.
        """
        return self.max_draft_len + 1

    def _validate_draft_attention_backend(self, draft_model) -> None:
        draft_model_dflash_attention_backend = getattr(
            draft_model, "dflash_attention_backend", None
        )
        if draft_model_dflash_attention_backend is None:
            raise ValueError("DFlash draft model is missing dflash_attention_backend.")
        if self._dflash_attention_backend == "AUTO":
            # The draft model resolved AUTO against its own family and this
            # build; adopt that, because _lazy_init_ctx_buffers keys paging and
            # the trtllm-gen shape checks off the concrete value.
            self._dflash_attention_backend = draft_model_dflash_attention_backend
            return
        if draft_model_dflash_attention_backend != self._dflash_attention_backend:
            raise ValueError(
                "DFlash worker and draft model attention backends must match; "
                f"worker={self._dflash_attention_backend}, "
                f"model={draft_model_dflash_attention_backend}."
            )

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)
        self._validate_draft_attention_backend(draft_model)
        # Non-owning: the draft model is a sibling module of this worker.
        self._draft_model_ref = weakref.ref(draft_model)
        # The DFlash 2 selector indexes full-vocab codebooks by draft-token
        # id, so a d2t-remapped draft vocab would score the wrong tokens.
        if self._d2t is not None and getattr(draft_model, "is_dflash2", False):
            raise NotImplementedError(
                "DFlash 2 candidate selection requires a shared draft/target vocab "
                "(d2t vocab mapping is not supported)."
            )
        lilicorr = getattr(draft_model, "lilicorr", None)
        if lilicorr is not None:
            if self._d2t is not None:
                raise NotImplementedError("LiLiCorr requires a shared draft/target vocabulary")
            if self.max_draft_len >= lilicorr.block_size:
                raise ValueError(
                    f"LiLiCorr checkpoint was trained with block_size={lilicorr.block_size}. "
                    f"Set max_draft_len to at most {lilicorr.block_size - 1}; "
                    f"got {self.max_draft_len}."
                )
            if not self.spec_config.target_layer_ids:
                raise ValueError(
                    "LiLiCorr requires nonempty target_layer_ids to capture target hidden states."
                )

    def set_target_model(self, target_model: nn.Module) -> None:
        # Non-owning: the target model owns this worker.
        self._target_model_ref = weakref.ref(target_model)

    def bind_target_lm_head(self, lm_head: nn.Module, logits_processor: nn.Module) -> None:
        """Decide the :class:`VocabParallelSelection` over the target LM head.

        The shard logits are ``lm_head(hidden_states)``, which are the target's
        logits only when its logits processor is the plain
        :class:`LogitsProcessor`; a custom one (a final norm or head transform
        before the LM head) keeps the gathered logits. Binding the same head
        again keeps its selection.
        """
        if (
            self.guided_decoder is not None
            or self.spec_config.enable_penalty
            or type(logits_processor) is not LogitsProcessor
            or not VocabParallelHead.supports(lm_head)
        ):
            self._vocab_parallel = None
            return
        if self._vocab_parallel is not None and self._vocab_parallel.head.lm_head is lm_head:
            return
        self._vocab_parallel = VocabParallelSelection(
            head=VocabParallelHead(lm_head),
            samples=(
                not self.spec_config.use_rejection_sampling
                and self.spec_config.advanced_sampling_mode == AdvancedSamplingMode.NO_TOPK_NO_TOPP
            ),
        )

    def bind_draft_lm_head(self, draft_model) -> None:
        """Decide the draft side of the :class:`VocabParallelSelection`."""
        if self._vocab_parallel is not None:
            self._vocab_parallel.draft_tokens = self._vocab_parallel_draft_tokens(draft_model)

    def setup_aliases(self) -> None:
        """Post-load hook: decide the vocab-parallel selection, the target side
        and then the draft side.

        The model loader runs it after loading: the target model's logits
        processor is final (models install a custom one after the base
        constructor), and the drafter has taken over the target modules it
        shares (``load_weights_from_target_model``).
        """
        target_model = None if self._target_model_ref is None else self._target_model_ref()
        if target_model is not None:
            self.bind_target_lm_head(target_model.lm_head, target_model.logits_processor)
        if self._draft_model_ref is not None:
            draft_model = self._draft_model_ref()
            check_draft_logits_processor(draft_model)
            self.bind_draft_lm_head(draft_model)

    def post_load_weights(self) -> None:
        self.setup_aliases()

    def set_guided_decoder(self, guided_decoder) -> bool:
        # The guided decoder masks the full target logits.
        self._vocab_parallel = None
        return super().set_guided_decoder(guided_decoder)

    @property
    def target_vocab_parallel_head(self) -> Optional[VocabParallelHead]:
        return None if self._vocab_parallel is None else self._vocab_parallel.head

    def target_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        logits_processor,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        """This rank's vocab shard (``VocabShardedLogits``) once the target
        head is bound for vocab-parallel selection, the gathered logits
        otherwise."""
        head = self.target_vocab_parallel_head
        if head is not None:
            return head.shard_logits(hidden_states)
        return super().target_logits(
            hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
        )

    def _vocab_parallel_draft_tokens(self, draft_model) -> Optional[VocabParallelDraftTokens]:
        """How greedy draft tokens come from the vocab shard, or None.

        The drafter must draft through the target's head object, without a d2t
        vocab map or a LiLiCorr / DFlash 2 path selector. Plain DFlash takes the
        per-position argmax of the block logits.
        """
        if (
            draft_model.lm_head is not self._vocab_parallel.head.lm_head
            or self._d2t is not None
            or getattr(draft_model, "lilicorr", None) is not None
            or draft_model.has_candidate_selector
        ):
            return None
        return self._argmax_block_tokens

    def _argmax_block_tokens(
        self, draft_model, local_block: torch.Tensor, inputs: dict
    ) -> torch.Tensor:
        del draft_model, inputs
        num_gens, block_len, shard = local_block.shape
        return self._vocab_parallel.head.argmax(
            local_block.reshape(-1, shard), out_dtype=torch.int32
        ).view(num_gens, block_len)

    def get_draft_kv_cache_manager(
        self, resource_manager: Optional["ResourceManager"]
    ) -> Optional[BaseResourceManager]:
        if resource_manager is not None:
            manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
            if bool(getattr(manager, "has_standalone_draft_cache", False)):
                return manager
        return super().get_draft_kv_cache_manager(resource_manager)

    def _has_unified_draft_cache(self) -> bool:
        return bool(
            getattr(getattr(self, "_ctx_kv_manager", None), "has_standalone_draft_cache", False)
        )

    def _prepare_managed_history(self, request_ids: list[int]) -> list[int]:
        """Restore newly resident histories without rewinding overlapping iterations."""
        self._issue_pending_history()
        self._managed_context_histories = {}
        updates = {self._dummy_slot: 0}
        offsets = {self._dummy_slot: 0}
        restore_rows = []
        real_request_ids = {
            request_id
            for request_id in request_ids
            if request_id != ATTENTION_DP_DUMMY_REQUEST_ID
            and request_id < self._graph_dummy_id_floor
            and request_id not in self._ctx_kv_manager._draft_dummy_request_ids
        }
        for request_id in list(self._req_to_slot):
            if request_id not in real_request_ids:
                slot = self._req_to_slot.pop(request_id)
                updates[slot] = 0
                offsets[slot] = 0
                self._req_ctx_pos.pop(request_id, None)
                self._managed_cache_bindings.pop(request_id, None)
                self._free_slots.append(slot)
        for row, request_id in enumerate(request_ids):
            if request_id in real_request_ids:
                self._assign_slot(request_id)
            slot = self._req_to_slot.get(request_id)
            if slot is not None:
                cache = self._ctx_kv_manager.kv_cache_map[request_id]
                if self._managed_cache_bindings.get(request_id) is cache:
                    continue
                history = self._ctx_kv_manager.get_draft_history(request_id)
                if history is None:
                    updates[slot] = 0
                elif self._history_window is not None:
                    # A windowed history keeps its last valid_length entries before position;
                    # the context is numbered by position, which addresses the pages.
                    held = min(history.position, self._history_window)
                    updates[slot] = (
                        history.valid_length
                        if history.valid_length < held
                        else min(history.position, self._max_ctx)
                    )
                else:
                    updates[slot] = history.valid_length
                self._req_ctx_pos[request_id] = history.position if history is not None else 0
                offsets[slot] = self._req_ctx_pos[request_id] - updates[slot]
                self._managed_cache_bindings[request_id] = cache
                restore_rows.append(row)
        self._write_ctx_len(updates)
        self._write_slot_values(self._ctx_position_offset, offsets)
        self._rebuild_batch_to_slot(request_ids)
        self._managed_request_ids = tuple(
            request_id for request_id in request_ids if request_id in real_request_ids
        )
        # Each upload owns fresh host storage. PyTorch's pinned allocator defers
        # recycling it until the asynchronous copy completes.
        self._managed_snapshot_slots[: len(self._managed_request_ids)].copy_(
            torch.tensor(
                [self._req_to_slot[request_id] for request_id in self._managed_request_ids],
                dtype=torch.long,
                device="cpu",
                pin_memory=prefer_pinned(),
            ),
            non_blocking=True,
        )
        return restore_rows

    def _bind_capture_projection(self, draft_model, spec_metadata) -> None:
        """Bind fc's per-capture blocks for ``speculative_config.context_kv_only``.

        The target's capture hooks then project the captures; this runs before every
        target forward, so a reloaded fc is picked up. A drafter that is not
        context-KV-only (no ``capture_projection_blocks``) is refused: it would draft on
        the context server.
        """
        if not isinstance(spec_metadata, DFlashSpecMetadata) or not spec_metadata.project_captures:
            return
        if getattr(draft_model, "context_kv_only", False) is not True or not callable(
            getattr(draft_model, "capture_projection_blocks", None)
        ):
            raise ValueError(
                f"DFlash: speculative_config.context_kv_only is set, but "
                f"{type(draft_model).__name__} is not a context-KV-only drafter (no "
                "capture_projection_blocks): it would run the full drafter on the context "
                "server. Unset context_kv_only or use a drafter that supports it."
            )
        spec_metadata.bind_capture_projection(
            draft_model.capture_projection_blocks(spec_metadata.num_capture_layers),
            project_tap=getattr(draft_model, "project_capture_tap", None),
        )

    def _plan_capture_window(self, draft_model, spec_metadata, attn_metadata) -> None:
        """Restrict context capture projection to each request's retained sliding window."""
        if not isinstance(spec_metadata, DFlashSpecMetadata):
            return
        spec_metadata._capture_window_plan = None
        if (
            not getattr(draft_model, "window_taps", True)
            or not spec_metadata.project_captures
            or self._history_window is None
            or self._history_retention is None
            or getattr(attn_metadata, "is_cuda_graph", False)
            or attn_metadata.num_generations > 0
            or attn_metadata.num_contexts <= 0
            or attn_metadata.num_ctx_tokens <= 0
        ):
            return
        cap_rows_fn = getattr(draft_model, "capture_projection_rows", None)
        if cap_rows_fn is not None and cap_rows_fn(spec_metadata.max_num_tokens) is not None:
            return
        num_contexts = attn_metadata.num_contexts
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        retention = self._history_retention
        req_slices: list[tuple[int, int]] = []
        ranges: list[tuple[int, int]] = []
        offset = 0
        compact_offset = 0
        for i in range(num_contexts):
            slen = int(attn_metadata._seq_lens[i])
            kept = min(slen, retention) if slen > 0 else 0
            req_slices.append((compact_offset, kept))
            if kept > 0:
                ranges.append((offset + slen - kept, offset + slen))
            compact_offset += kept
            offset += slen
        if offset != num_ctx_tokens or compact_offset >= num_ctx_tokens:
            return
        single_slice: Optional[tuple[int, int]] = None
        row_indices_cuda: Optional[torch.Tensor] = None
        if len(ranges) == 1:
            single_slice = ranges[0]
        elif ranges:
            idx = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in ranges])
            row_indices_cuda = torch.from_numpy(idx).to(
                device=spec_metadata.batch_indices_cuda.device, non_blocking=True
            )
        spec_metadata._capture_window_plan = _CaptureWindowPlan(
            total_ctx_tokens=num_ctx_tokens,
            total_kept=compact_offset,
            single_slice=single_slice,
            row_indices_cuda=row_indices_cuda,
            req_slices=req_slices,
            row_ranges=tuple(ranges),
        )

    def prepare_managed_draft_cache(
        self, draft_model, spec_metadata, attn_metadata, resource_manager
    ) -> None:
        """Refresh managed inputs before eager execution, capture, or graph replay."""
        if isinstance(spec_metadata, DFlashSpecMetadata):
            spec_metadata._capture_window_plan = None
        self._bind_capture_projection(draft_model, spec_metadata)
        manager = self.get_draft_kv_cache_manager(resource_manager)
        if not getattr(manager, "has_standalone_draft_cache", False):
            return
        self._lazy_init_ctx_buffers(draft_model, spec_metadata, attn_metadata, manager)
        spec_metadata._dflash_worker = self
        self._prepare_managed_history(spec_metadata.request_ids)
        self._refresh_ctx_block_tables(
            attn_metadata, attn_metadata.num_seqs, spec_metadata.request_ids
        )
        self._plan_capture_window(draft_model, spec_metadata, attn_metadata)

    def _write_slot_values(self, target: torch.Tensor, values: dict[int, int]) -> None:
        """Scatter a slot-to-value mapping into a device tensor with one upload."""
        if not values:
            return
        self._issue_pending_history()
        slots, vals = zip(*values.items())
        pinned = prefer_pinned()
        target.index_copy_(
            0,
            torch.tensor(slots, dtype=torch.long, pin_memory=pinned).to(
                target.device, non_blocking=True
            ),
            torch.tensor(vals, dtype=target.dtype, pin_memory=pinned).to(
                target.device, non_blocking=True
            ),
        )

    def snapshot_managed_draft_history(self) -> DeferredDraftHistory | None:
        """Publish known context histories and record the iteration's device readback.

        Nothing is queued here. The gathers run on the execution stream when the executor issues
        the update (once the iteration's sampling is queued) or, at the latest, before this
        worker's next write to the state they read, so they precede every write after this
        forward in stream order. The executor publishes after completion.
        """
        if not self._has_unified_draft_cache() or not self._managed_request_ids:
            return None
        # The manager may retire windowed prefix pages before the readback is published.
        for request_id, (length, position) in self._managed_context_histories.items():
            self._ctx_kv_manager.set_draft_history(request_id, length, position)
        self._managed_context_histories.clear()
        self._issue_pending_history()
        slots = self._managed_snapshot_slots[: len(self._managed_request_ids)]
        ctx_len, position_offset = self._ctx_len, self._ctx_position_offset
        window = self._history_window

        def read() -> torch.Tensor:
            return draft_history_values(ctx_len, position_offset, slots, max_length=window)

        self._pending_history = DeferredDraftHistory(
            self._ctx_kv_manager, self._managed_request_ids, read
        )
        return self._pending_history

    def _issue_pending_history(self) -> None:
        """Queue the last snapshot's gathers before a write to the state they read."""
        pending = self._pending_history
        if pending is not None:
            pending.issue()
            self._pending_history = None

    def _check_ctx_arena_fits(self, capacity, num_slots, L, nkv, hd, dtype, kv_factor=2):
        """Fail with the arithmetic before allocating the drafter context arena.

        The arena is dense in max_seq_len and lands *after* the KV cache manager
        has already carved its pool, so free_gpu_memory_fraction does not bound
        it. Sized off an unpinned max_seq_len it reaches hundreds of GiB, and the
        bare torch.zeros that follows reports only the failed allocation, naming
        neither the buffer nor the knob that controls it.
        """
        itemsize = torch.tensor([], dtype=dtype).element_size()
        # Reuse the allocation-sizing helper so this runtime check and the
        # config-time estimate cannot drift. num_slots and capacity are already
        # resolved here, so feed them directly (max_batch_size = num_slots - 1,
        # block_size = 0, dtype_bytes = itemsize); kv_factor and the resolved
        # paged flag carry the drafter-specific layout.
        arena = compute_dflash_ctx_buffer_bytes(
            num_slots - 1,
            capacity,
            0,
            L,
            nkv,
            hd,
            dtype_bytes=itemsize,
            attention_backend=self._dflash_attention_backend,
            page_size=self._ctx_page_size,
            kv_factor=kv_factor,
            paged=self._ctx_paged,
        )

        # mem_get_info() excludes the caching allocator's reserved-but-unused
        # segments, which torch.zeros() below can serve from.
        free = torch.cuda.mem_get_info()[0] + (
            torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        )
        gib = 1 << 30
        logger.info(
            f"DFlash: drafter ctx arena needs {arena / gib:.2f} GiB "
            f"(slots={num_slots}, layers={L}, capacity={capacity}, "
            f"kv_heads={nkv}, head_dim={hd}), {free / gib:.2f} GiB free"
        )
        if arena >= free:
            # Warn, not raise: this estimate has under-reported real
            # headroom, and torch.zeros below is the authority.
            logger.warning(
                f"DFlash drafter context arena needs {arena / gib:.2f} GiB but only "
                f"{free / gib:.2f} GiB is free. It is dense in sequence length: "
                f"slots={num_slots} x layers={L} x capacity={capacity} x "
                f"kv_heads={nkv} x head_dim={hd} x {itemsize}B x {kv_factor} halves. "
                f"capacity comes from max_seq_len (+{self._resolved_block_size} "
                f"block slack), so pass an explicit max_seq_len matching the "
                f"sequences you actually serve instead of letting it fall back to "
                f"the drafter's max_position_embeddings; lowering max_batch_size "
                f"scales it down linearly too."
            )

    def _managed_ctx_pool(self, draft_kv_cache_manager, L, nkv, hd, dtype, kv_factor=2):
        """Per-layer views of the draft KV cache manager's pool, or None.

        The manager already funds a pool sized from the drafter's own config
        (K3 at TP8: 5 layers x 2 x 2 kv heads x 64 x 2B = 2560 B/token), and
        ``get_buffers(..., "HND")`` hands back exactly the per-layer shape the
        private arena uses, so nothing but the ownership of the memory changes.

        A list, not one stacked tensor: only the two consumers that index it by
        layer need it, and the two managers disagree on what a stack would mean.
        V1 slices one page-major allocation, so the layers are strided views of
        a shared storage; V2 wraps each layer's pool base address in its own
        tensor. Everything downstream indexes ``[layer_idx]`` first anyway.

        Note the page count is not the drafter's to interpret: a V2 view spans
        the whole interleaved pool, not this layer's slice, so only shape[1:] is
        checked here and the index space is settled in _init_ctx_block_tables.
        """
        if draft_kv_cache_manager is None:
            # No separate draft KV cache. Attention DP alone does NOT disable
            # it: _util.py skips that bail for an external drafter, which is
            # what DSpark is, so this drafter does get a manager under DP.
            return None
        draft_layer_ids = tuple(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
        layer_ids = draft_layer_ids if draft_layer_ids else tuple(range(L))
        if len(layer_ids) != L:
            logger.warning(
                f"DFlash: KV cache manager exposes {len(layer_ids)} draft layers "
                f"but the drafter has {L}; using the private ctx arena."
            )
            return None
        self._ctx_layer_ids = layer_ids
        layers = [
            draft_kv_cache_manager.get_buffers(layer_id, kv_layout="HND") for layer_id in layer_ids
        ]
        base = layers[0]
        # kv_factor 1 is the MLA drafter's SELFKONLY pool: one latent, no V.
        expected = (kv_factor, nkv, base.size(-2), hd)
        for i, layer in enumerate(layers):
            if tuple(layer.shape[1:]) != expected or layer.dtype != dtype:
                # Fall back rather than fail: the private arena is what every
                # DFlash model shipped with, so an unrecognized pool costs the
                # old memory footprint, not the run.
                logger.warning(
                    f"DFlash: draft KV pool layer {i} is {tuple(layer.shape)} / {layer.dtype}, "
                    f"not {('pages',) + expected} / {dtype}; using the private ctx arena."
                )
                return None
        logger.info(
            f"DFlash: binding the drafter ctx cache to the draft KV cache manager pool: "
            f"{L} x {tuple(base.shape)} {base.dtype}, page_size={base.size(-2)}"
        )
        return layers

    def _init_ctx_block_tables(
        self, draft_kv_cache_manager, pool, num_slots, L, nkv, hd, page_size
    ) -> bool:
        """Size the per-iteration block table and the offset decode constant.

        ``kv_cache_block_offsets`` entries are ``pool_block_index *
        num_pool_layers * kv_factor`` plus the K/V field index. What that has to
        be divided by to index a ``get_buffers`` view depends on the manager --
        see the stride check below;
        ``append_mla_latent_cache_generation_cuda_graph_safe`` hardcodes the V1
        divisor and is not a general contract.
        """
        mgr = draft_kv_cache_manager
        pool_mapping = mgr.kv_cache_pool_mapping
        first_layer_id = self._ctx_layer_ids[0] if self._ctx_layer_ids is not None else 0
        layer_offset = mgr.layer_offsets[first_layer_id]
        self._ctx_pool_idx = int(pool_mapping[layer_offset, 0])
        per_layer_tables = bool(getattr(mgr, "_use_per_layer_page_tables", False))
        num_pool_layers = int((pool_mapping[:, 0] == self._ctx_pool_idx).sum())
        self._ctx_block_offset = 0
        if isinstance(mgr, KVCacheManagerV2):
            converter = mgr.impl.get_page_index_converter(layer_offset, Role.KEY)
            layer_group_id = mgr.layer_to_pool_mapping_dict[layer_offset]
            unsupported = None
            if mgr.enable_swa_scratch_reuse:
                unsupported = "DFlash managed context does not support SWA scratch pages"
            for layer_id in self._ctx_layer_ids:
                local_id = mgr.layer_offsets[layer_id]
                if (
                    mgr.layer_to_pool_mapping_dict[local_id] != layer_group_id
                    or mgr.get_layer_page_index_scale(layer_id) != converter.scale
                ):
                    unsupported = (
                        "DFlash's shared context block table requires draft layers "
                        "with the same lifecycle and page-index scale"
                    )
                    break
            if unsupported is not None:
                # A unified manager was selected for this layout, so the drafter
                # cannot move to private storage without breaking allocation,
                # reuse and transfer. A separate manager keeps the private arena.
                if self._ctx_unified_cache:
                    raise NotImplementedError(unsupported)
                logger.warning(f"{unsupported}; using the private ctx arena.")
                return False
            if per_layer_tables:
                # Attention tables address the physical pool origin, whereas
                # get_buffers() starts at this layer's own K buffer.
                self._ctx_block_offset = int(converter.layer_offset)
        elif num_pool_layers != L:
            logger.warning(
                f"DFlash: draft KV pool {self._ctx_pool_idx} spans {num_pool_layers} layers but "
                f"the drafter has {L}; using the private ctx arena."
            )
            return False
        # V1 slices a page-major pool, so stride(0) spans every layer; V2 wraps
        # the layer base in a dense view over interleaved pages, so stride(0) is
        # one layer slot. Guessing wrong is silent: acceptance quietly drops.
        manager_kv_factor = (
            mgr.get_layer_kv_factor(first_layer_id)
            if hasattr(mgr, "get_layer_kv_factor")
            else mgr.kv_factor
        )
        if manager_kv_factor != getattr(self, "_ctx_kv_factor", manager_kv_factor):
            logger.warning(
                "DFlash: draft KV layer factor does not match the drafter; "
                "using the private ctx arena."
            )
            return False
        layer_block_elems = manager_kv_factor * nkv * page_size * hd
        stride0 = pool[0].stride(0)
        if stride0 == layer_block_elems:
            self._ctx_block_divisor = manager_kv_factor
        elif stride0 == num_pool_layers * layer_block_elems:
            self._ctx_block_divisor = num_pool_layers * manager_kv_factor
        else:
            logger.warning(
                f"DFlash: draft KV pool layer stride {stride0} matches neither V1's "
                f"page-major slice ({num_pool_layers * layer_block_elems}) nor V2's "
                f"interleaved view ({layer_block_elems}); using the private ctx arena "
                f"rather than guessing block indices."
            )
            return False
        max_blocks = (
            mgr.draft_max_blocks_per_seq
            if self._has_unified_draft_cache()
            else mgr.max_blocks_per_seq
        )
        self._ctx_block_tables = torch.zeros(
            (num_slots, max_blocks), dtype=torch.int32, device="cuda"
        )
        self._ctx_block_tables_read = torch.zeros_like(self._ctx_block_tables)
        self._ctx_block_indptr = torch.arange(
            0, (num_slots + 1) * max_blocks, max_blocks, dtype=torch.int32, device="cuda"
        )
        self._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_counts_full_row = _block_counts_are_full_rows(mgr)
        self._ctx_block_counts_host = None
        logger.info(
            f"DFlash: ctx block tables {tuple(self._ctx_block_tables.shape)}, "
            f"pool_idx={self._ctx_pool_idx}, divisor={self._ctx_block_divisor}, "
            f"view_pages={pool[0].size(0)}"
        )
        return True

    @staticmethod
    def _check_block_within_allocation(
        num_ctx: torch.Tensor, allocated_ctx_limit: torch.Tensor, block_size: int
    ) -> None:
        """Raise when a request's drafter block would leave its allocated pages.

        The shared manager sizes the request, so a shortfall there would have the
        block's scratch write land on the last context position, or on another
        request's page. Asynchronous, so it adds no host sync and is safe to
        capture in a CUDA graph; on the device it traps instead of raising.
        """
        torch._assert_async(
            (num_ctx <= allocated_ctx_limit).all(),
            f"DFlash: the drafter's block of {block_size} positions falls outside the "
            "pages the shared KV cache manager allocated for the request",
        )

    def _refresh_ctx_block_tables(
        self, attn_metadata, num_seqs: int, request_ids: list[int] | None = None
    ) -> bool:
        """Decode this iteration's draft block table into the persistent buffer.

        In place and fixed-shape so a captured graph keeps reading the same
        tensor. Returns False when there is no table to fill, i.e. every path
        that stayed on the private arena.

        Counts built on the host are also kept in ``_ctx_block_counts_host``;
        a table decoded on the device leaves it None.
        """
        self._ctx_block_counts_host = None
        if self._ctx_block_tables is None or num_seqs <= 0:
            return False
        if self._has_unified_draft_cache() and request_ids is not None:
            if self._device_draft_tables and self._refresh_unified_block_tables(
                attn_metadata, num_seqs, request_ids
            ):
                return True
            table = self._ctx_kv_manager.get_draft_block_table(request_ids[:num_seqs])
            # Pinned: a pageable upload would wait for the step in flight.
            table = maybe_pin_memory(table)
            self._ctx_block_tables[:num_seqs].copy_(table, non_blocking=True)
            counts = [
                self._ctx_kv_manager.get_draft_num_blocks(rid) for rid in request_ids[:num_seqs]
            ]
            self._ctx_block_counts[:num_seqs].copy_(
                torch.tensor(counts, dtype=torch.long, device="cpu", pin_memory=prefer_pinned()),
                non_blocking=True,
            )
            self._ctx_block_counts_host = counts
            return True
        offsets_name = (
            "kv_cache_block_offsets" if self._ctx_unified_cache else "draft_kv_cache_block_offsets"
        )
        src = getattr(attn_metadata, offsets_name, None)
        if src is None:
            # The table is bound but unfillable. Leaving it at zeros would send
            # every request's every layer to pool block 0 -- silently.
            raise RuntimeError(
                "DFlash: bound to the draft KV pool but "
                f"{type(attn_metadata).__name__} carries no "
                f"{offsets_name} this iteration."
            )
        # Field 0 of the K/V pair: both name the same block for a kv_factor=2
        # pool, and the drafter addresses blocks, not planes. The block count
        # is taken before the clamp erases the placeholders; it is informative
        # only on the python V2 backend, the cpp one already mapped
        # BAD_PAGE_INDEX to 0.
        self._ctx_table_width = int(src.shape[-1])
        # A target's one-launch refresh (enable_fused_block_refresh) is taken
        # only where every row counts full (_block_counts_are_full_rows): its
        # count of entries >= 0 is then the extent decode_draft_block_table
        # writes, and no per-layer block offset applies.
        if (
            self._fused_block_refresh is not None
            and self._ctx_counts_full_row
            and self._ctx_block_offset == 0
            and self._fused_block_refresh(
                src,
                self._ctx_pool_idx,
                num_seqs,
                self._ctx_block_divisor,
                self._ctx_block_tables,
                self._ctx_block_counts,
            )
        ):
            return True
        decode_draft_block_table(
            src[self._ctx_pool_idx, :num_seqs, 0],
            self._ctx_block_divisor,
            self._ctx_block_tables,
            self._ctx_block_counts,
            block_offset=self._ctx_block_offset,
        )
        return True

    def _init_unified_draft_tables(self, manager) -> None:
        """Choose how the unified pool's block table is built each iteration."""
        self._device_draft_tables = False
        layer = manager.draft_layer_ids[0]
        pool = manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer]]
        if (
            getattr(manager, "_helix_cp_size", 1) != 1
            or getattr(manager, "_draft_page_expansion", 1) != 1
            or getattr(manager, "enable_swa_scratch_reuse", False)
            or getattr(manager, "_use_per_layer_page_tables", False)
            or manager._index_scale_ints[pool] != manager.get_layer_page_index_scale(layer)
        ):
            logger.warning(
                "DFlash: the draft pool's block offsets cannot be decoded on the device; "
                "building draft block tables on the host."
            )
            return
        self._ctx_pool_idx = pool
        self._ctx_block_divisor = manager.get_layer_kv_factor(layer)
        self._device_draft_tables = True
        self._draft_table_checks_left = 8
        logger.info(
            f"DFlash: draft block tables decoded on the device from pool {pool} "
            f"(divisor {self._ctx_block_divisor})"
        )

    def _refresh_unified_block_tables(
        self, attn_metadata, num_seqs: int, request_ids: list[int]
    ) -> bool:
        """Decode the draft pool's rows of the target's device block offsets."""
        src = getattr(attn_metadata, "kv_cache_block_offsets", None)
        if src is None or src.size(0) <= self._ctx_pool_idx:
            return False
        width = min(src.size(-1), self._ctx_block_tables.size(1))
        encoded = src[self._ctx_pool_idx, :num_seqs, 0, :width]
        decoded = torch.div(encoded.clamp(min=0), self._ctx_block_divisor, rounding_mode="floor")
        self._ctx_block_tables[:num_seqs, :width].copy_(decoded)
        cache_map = self._ctx_kv_manager.kv_cache_map
        counts = []
        for request_id in request_ids[:num_seqs]:
            cache = cache_map.get(request_id)
            counts.append(cache.num_blocks if cache is not None else 0)
        self._ctx_block_counts[:num_seqs].copy_(
            torch.tensor(counts, dtype=torch.long, pin_memory=prefer_pinned()),
            non_blocking=True,
        )
        if self._draft_table_checks_left > 0 and not torch.cuda.is_current_stream_capturing():
            self._draft_table_checks_left -= 1
            if not self._check_device_block_tables(num_seqs, request_ids, counts):
                return False
        self._ctx_block_counts_host = counts
        return True

    def _check_device_block_tables(
        self, num_seqs: int, request_ids: list[int], counts: list[int]
    ) -> bool:
        """Compare device-decoded rows with the manager's page lists (startup only)."""
        manager = self._ctx_kv_manager
        rows = []
        for row, request_id in enumerate(request_ids[:num_seqs]):
            cache = manager.kv_cache_map.get(request_id)
            if counts[row] > 0 and cache is not None and cache.is_active:
                rows.append(row)
        if not rows:
            return True
        expected = manager.get_batch_cache_indices(
            [request_ids[row] for row in rows], manager.draft_layer_ids[0]
        )
        device_rows = self._ctx_block_tables[rows].cpu()
        for k, row in enumerate(rows):
            got = device_rows[k, : counts[row]].tolist()
            want = expected[k][: counts[row]]
            if any(w >= 0 and g != w for g, w in zip(got, want)):
                logger.error(
                    "DFlash: device-decoded draft block table disagrees with the manager "
                    f"for request {request_ids[row]}; building draft tables on the host."
                )
                self._device_draft_tables = False
                return False
        return True

    def _reads_shared_manager_offsets(self, draft_kv_cache_manager, attn_metadata) -> bool:
        """Whether the drafter's context layers live in the target's KV cache manager and are
        addressed through its block offsets (``kv_cache_block_offsets``): the draft KV cache manager
        is the target's. A subclass whose drafter keeps its own block tables there says no.
        """
        return draft_kv_cache_manager is not None and draft_kv_cache_manager is getattr(
            attn_metadata, "kv_cache_manager", None
        )

    def _uses_fused_paged_latent_prepare(self, draft_model, kv_factor: int) -> bool:
        """Whether the fused paged-latent preparation prepares this drafter's steps.

        It stores single-latent context entries projected from the captured target
        features through ``fc`` and ``hidden_norm`` (which every loaded DFlash drafter
        owns), as the eager path does, and embeds the block from the drafter's token
        embedding. LiLiCorr drafters keep the eager path, as does a subclass whose
        drafter projects or embeds otherwise.
        """
        return kv_factor == 1 and not draft_model._uses_lilicorr

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        self._validate_draft_attention_backend(draft_model)
        # Read before any fallback below drops the manager: the scheduler pairs
        # the two pools on this flag whatever the drafter ends up reading.
        joins_reuse = bool(getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False))
        self._ctx_unified_cache = self._reads_shared_manager_offsets(
            draft_kv_cache_manager, attn_metadata
        )
        offsets_name = (
            "kv_cache_block_offsets" if self._ctx_unified_cache else "draft_kv_cache_block_offsets"
        )
        standalone = bool(getattr(draft_kv_cache_manager, "has_standalone_draft_cache", False))
        if (
            draft_kv_cache_manager is not None
            and not standalone
            and not hasattr(attn_metadata, offsets_name)
        ):
            if self._ctx_unified_cache:
                raise NotImplementedError(
                    f"DFlash unified KV requires {offsets_name} in attention metadata"
                )
            logger.warning(
                f"DFlash: {type(attn_metadata).__name__} carries no draft KV block offsets; "
                "using the private ctx arena."
            )
            draft_kv_cache_manager = None

        if self._ctx_buf_inited:
            if self._ctx_kv_manager is draft_kv_cache_manager:
                return
            # KV cache estimation swaps a probe manager for the real one.
            # Holding the old pool's tensors across that writes freed memory.
            logger.info("DFlash: draft KV cache manager replaced, rebinding the ctx cache.")
            self._ctx_buf_inited = False
            self._dspark_ctx_store = None
            self._dspark_ctx_store_manager = None
            self._dspark_ctx_store_ptrs = None

        # checkpoint's trained block width
        self._resolved_block_size = getattr(draft_model, "block_size", None) or (
            self.max_draft_len + 1
        )
        # what the draft forward actually computes
        self._compute_block_size = self._draft_block_width(draft_model)
        if self._compute_block_size > self._resolved_block_size:
            slack = self._compute_block_size - self.max_draft_len
            raise ValueError(
                f"DFlash checkpoint was trained with block_size={self._resolved_block_size}."
                f"Lower max_draft_len to at most {self._resolved_block_size - slack}."
                f"Current max_draft_len={self.max_draft_len}."
            )
        if self._ctx_unified_cache:
            reserved = getattr(draft_kv_cache_manager, "_shared_draft_block_width", 0)
            if self._compute_block_size > reserved:
                raise ValueError(
                    f"Drafter block width {self._compute_block_size} exceeds the "
                    f"{reserved} positions reserved by the shared KV cache manager. "
                    "The manager must reserve the drafter's resolved block width."
                )

        # Recorded even when the buffers stay private, so that the estimation
        # pass falling back to the arena still rebinds once the real pool lands.
        self._ctx_kv_manager = draft_kv_cache_manager
        self._ctx_block_tables = None
        self._ctx_block_tables_read = None
        self._ctx_block_counts = None
        self._ctx_block_counts_host = None
        self._history_window = self._history_retention = None
        self._paged_latent_prepare = False
        self._ctx_reuse_addressable = False

        # ctx_len is 1:1 with the target's positions, so max_seq_len bounds it.
        # max_position_embeddings does not: K3's drafter advertises 1048576,
        # which sizes the arena at hundreds of GiB.
        config = getattr(draft_model, "config", None)
        max_pos = getattr(config, "max_position_embeddings", None) if config else None
        # Take the served length from the KV cache manager, which every backend
        # carries on the metadata base class. A `max_seq_len` attribute is only
        # declared by some metadata classes (TrtllmAttentionMetadata has one --
        # a wrapper returning this same manager value; the base class and
        # FlashInferAttentionMetadata do not), so reading the attribute alone
        # lets max_position_embeddings win the min() below and sizes the arena
        # for the advertised positions instead of the served length. The
        # attribute stays as the fallback for no-cache attention, where it is
        # set by hand and there is no manager to ask.
        cache_manager = getattr(attn_metadata, "kv_cache_manager", None)
        runtime_max = getattr(cache_manager, "max_seq_len", None)
        if runtime_max is None:
            runtime_max = getattr(attn_metadata, "max_seq_len", None)
        candidates = [c for c in (runtime_max, max_pos) if c is not None]
        self._max_ctx = min(candidates) if candidates else 8192
        # py_executor_creator inflates max_seq_len by at most this much for spec
        # dec (one term is overlap-only), so compare against what is served.
        from .utils import get_num_extra_kv_tokens

        spec_slack = 2 * (self.spec_config.tokens_per_gen_step - 1) + get_num_extra_kv_tokens(
            self.spec_config
        )
        if runtime_max is not None and self._max_ctx < runtime_max - spec_slack:
            # Warn, not raise: the per-request skip in _store_prefill_context
            # keeps an oversized request from taking the executor down.
            logger.warning(
                f"DFlash drafter covers {self._max_ctx} positions but the engine serves "
                f"up to {runtime_max - spec_slack}. max_position_embeddings={max_pos} is "
                "the binding constraint, so requests past it will draft nothing."
            )

        dtype = dflash_context_dtype(draft_model)

        # Real requests draw slots 0..num_req_slots-1; the next slot is a
        # scratch slot for padding/unknown dummies, so dummy writes can't
        # corrupt a real request's context. The slots are allocated once and
        # reused for every later batch shape, so they span the executor's whole
        # seq-slot pool, which already counts requests paused in place by GEN
        # slot preemption and, under pipeline parallelism or overlap headroom,
        # more than one micro-batch. max_num_requests is no bound: it is the
        # captured bucket on CUDA graph metadata.
        num_req_slots = spec_metadata.num_seq_slots
        self._dummy_slot = num_req_slots
        num_slots = num_req_slots + 1
        # CUDA-graph padding uses ids counting down from
        # CUDA_GRAPH_DUMMY_REQUEST_ID, one per runtime draft length and padding
        # variant; the lowest of them separates the dummies from real ids.
        # Imported lazily to avoid an import cycle.
        from ..pyexecutor.cuda_graph_runner import cuda_graph_dummy_request_id

        self._graph_dummy_id_floor = cuda_graph_dummy_request_id(
            self.max_draft_len, variant=1, max_draft_len=self.max_draft_len
        )

        self._ctx_len = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_len_host = [0] * num_slots
        self._ctx_position_offset = torch.zeros_like(self._ctx_len) if standalone else None
        self._managed_snapshot_slots = (
            torch.empty(num_req_slots, dtype=torch.long, device="cuda") if standalone else None
        )
        self._managed_cache_bindings = {}
        self._managed_request_ids = ()
        self._ctx_base_pages = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_base_host = [0] * num_slots
        self._batch_to_slot_buffer = DeviceCopyBuffer(
            torch.zeros(num_req_slots, dtype=torch.long, device="cuda"),
            pin_memory=prefer_pinned(),
        )

        self._free_slots = deque(range(num_req_slots))
        self._req_to_slot = {}
        self._req_ctx_pos = {}

        # +block_size slack lets each backend append the per-iteration noise
        # K/V after the accumulated request context.
        assert hasattr(draft_model, "_build_fused_kv_buffers"), (
            "DFlash draft model must define _build_fused_kv_buffers."
        )
        draft_model._build_fused_kv_buffers()
        L = draft_model._num_attn_layers
        nh = draft_model._num_heads
        nkv = draft_model._num_kv_heads
        hd = draft_model._head_dim
        kv_factor = getattr(draft_model, "_kv_factor", 2)
        self._ctx_kv_factor = kv_factor
        capacity = self._max_ctx + self._compute_block_size
        # Published before any drafter table is built, so a drafter may read it
        # instead of its config cap. _max_ctx is attn_metadata.max_seq_len, which
        # py_executor_creator raises past model_config.max_seq_len and never
        # writes back. _compute_block_size: the block decode's j runs over it.
        draft_model._runtime_position_ceiling = dflash_position_ceiling(
            self._max_ctx, self._compute_block_size, self.max_draft_len
        )
        # TRTLLM and FA4 need pages because their kernels are paged; a drafter
        # can also ask for them on its own (the MLA one does, to get its
        # footprint under free_gpu_memory_fraction) while still reading them
        # eagerly.
        use_paged = self._dflash_attention_backend in _PAGED_ATTENTION_BACKENDS or getattr(
            draft_model, "_paged_ctx_cache", False
        )
        self._ctx_paged = use_paged
        if use_paged:
            # FA4 pages, but on the private arena with its own kernel.
            pool = (
                None
                if self._dflash_attention_backend == "FA4"
                else self._managed_ctx_pool(draft_kv_cache_manager, L, nkv, hd, dtype, kv_factor)
            )
            # The manager's page size wins when bound to it: its pool is already
            # carved, so the drafter adopts the geometry rather than imposing one.
            page_size = self._ctx_page_size if pool is None else pool[0].size(-2)
            self._ctx_page_size = page_size
            if self._dflash_attention_backend == "TRTLLM" and getattr(
                draft_model, "_uses_worker_attention_backend", True
            ):
                # All supported masks lower to decode, including full non-causal
                # attention with block queries folded into the query heads.
                lowerings = draft_model.validate_block_attention_windows()
                validate_dflash_trtllm_gen_runtime(
                    dtype=dtype,
                    num_heads=nh,
                    num_kv_heads=nkv,
                    head_dim=hd,
                    tokens_per_block=page_size,
                    folded_block_size=(
                        self._compute_block_size
                        if DFLASH_FOLDED_DECODE_LOWERING in lowerings
                        else None
                    ),
                )
            elif self._dflash_attention_backend == "FA4":
                validate_dflash_fa4_runtime(dtype=dtype, head_dim=hd)
            # Settle the block table before committing to the pool: it is the
            # last thing that can rule the pool out, and falling back after
            # taking the pool branch would leave no buffer allocated at all.
            if pool is not None and not self._init_ctx_block_tables(
                draft_kv_cache_manager, pool, num_slots, L, nkv, hd, page_size
            ):
                pool = None
            if pool is None:
                if self._ctx_unified_cache:
                    raise ValueError("DFlash could not bind the unified manager's draft KV layers")
                # Per-slot reservation is an arena-only notion; the pool path
                # takes its pages from the manager one iteration at a time.
                self._ctx_pages_per_slot = (capacity + page_size - 1) // page_size
                total_pages = num_slots * self._ctx_pages_per_slot
                self._check_ctx_arena_fits(capacity, num_slots, L, nkv, hd, dtype, kv_factor)
                # HND layout consumed by both FlashInfer's paged append and the
                # TRTLLM-Gen launcher: [L, pages, K/V, Hkv, page, D].
                self._ctx_kv_buf = torch.zeros(
                    (L, total_pages, kv_factor, nkv, page_size, hd),
                    dtype=dtype,
                    device="cuda",
                )
                self._ctx_page_table = torch.arange(
                    total_pages, dtype=torch.int32, device="cuda"
                ).view(num_slots, self._ctx_pages_per_slot)
                self._ctx_kv_indptr = torch.arange(
                    0,
                    total_pages + 1,
                    self._ctx_pages_per_slot,
                    dtype=torch.int32,
                    device="cuda",
                )
            else:
                # Nothing reserved: pages come from the manager's per-request
                # block table one iteration at a time, so the footprint follows
                # the sequences served rather than max_batch x max_seq_len.
                self._ctx_kv_buf = pool
                self._ctx_kv_ptrs = torch.tensor(
                    [layer.data_ptr() for layer in pool], dtype=torch.int64, device="cuda"
                )
                self._paged_latent_prepare = (
                    self._uses_fused_paged_latent_prepare(draft_model, kv_factor)
                    and pool[0].dtype == dtype
                )
                if self._has_unified_draft_cache():
                    self._init_unified_draft_tables(draft_kv_cache_manager)
                    self._history_window = draft_kv_cache_manager.draft_window_size
                    self._history_retention = draft_kv_cache_manager.draft_retention_window_size
                # Only a manager that publishes and matches its own blocks can
                # hand back a reused prefix's drafter K/V; the private arena and
                # an unpaired draft pool both start every request at 0.
                self._ctx_reuse_addressable = self._ctx_unified_cache or bool(
                    getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False)
                )
                # A slot seeded on a page boundary trails its request by less
                # than a page; a windowed pool backs that trail only when it
                # keeps a page below its windows (kv_cache_manager_v2's
                # draft_slot_trail_tokens; a V1 pool does not).
                windows = getattr(draft_kv_cache_manager, "max_attention_window_vec", None)
                max_seq_len = getattr(draft_kv_cache_manager, "max_seq_len", None)
                self._ctx_pool_windowed = any(
                    window is not None and (max_seq_len is None or window < max_seq_len)
                    for window in windows or ()
                )
                self._ctx_pool_trail = getattr(draft_kv_cache_manager, "draft_slot_trail_tokens", 0)
                if (
                    not self._ctx_reads_rebased_view
                    and self._ctx_pool_windowed
                    and getattr(draft_kv_cache_manager, "is_disagg", False)
                ):
                    # A disaggregated generation worker seeds every slot past
                    # position 0 (_seed_generation_slot).
                    raise ValueError(
                        f"{type(self).__name__} numbers drafter slots from 0 and cannot serve a "
                        "disaggregated worker with a sliding-window draft KV pool."
                    )
                self._ctx_seed_page_aligned = dflash_windows_span_a_page(windows, page_size) and (
                    all(window is None for window in windows or ())
                    or getattr(draft_kv_cache_manager, "draft_slot_trail_tokens", 0) >= page_size
                )
            self._ctx_kv_last_page_len = torch.full(
                (num_slots,), page_size, dtype=torch.int32, device="cuda"
            )
        else:  # dense private arena (VANILLA, unpaged)
            self._check_ctx_arena_fits(capacity, num_slots, L, nkv, hd, dtype, kv_factor)
            kv_shape = (num_slots, L, capacity, nkv, hd)
            self._ctx_k_buf = torch.zeros(kv_shape, dtype=dtype, device="cuda")
            # An MLA drafter stores one latent per token; leaving _ctx_v_buf as
            # None is what tells the write paths below there is no V half.
            self._ctx_v_buf = (
                torch.zeros(kv_shape, dtype=dtype, device="cuda") if kv_factor == 2 else None
            )
        # Marked inited only once the check passes, so a forward that survives
        # the error repeats it rather than serving unreadable prefixes.
        self._check_ctx_reuse_addressable(joins_reuse)
        self._ctx_buf_inited = True
        joint_fallback = not self._ctx_reuse_addressable and joins_reuse
        self._report_prefix_reuse(cache_manager, joint_fallback)

        logger.info(
            f"DFlash: allocated ctx buffers: request_slots={num_req_slots}, "
            f"max_ctx={self._max_ctx}, dtype={dtype}, "
            f"dflash_attention_backend={self._dflash_attention_backend}, "
            f"reuse_addressable={self._ctx_reuse_addressable}"
        )

    def _report_prefix_reuse(
        self, target_cache_manager: Optional[BaseResourceManager], joint_fallback: bool
    ) -> None:
        """Report, once, how this drafter's context is served on KV-cache prefix hits.

        Without a recomputed prompt tail (``context_recompute_tail``), a cache
        hit drafts from only the uncached tail of the prompt on an unpaired
        pool; a pool paired with the target's block reuse hands the reused
        prefix's drafter K/V back, but acceptance can still drop on hits, so
        both warn. ``joint_fallback``: the caller already warned that a paired
        pool fell back to a private arena.
        """
        if not getattr(target_cache_manager, "enable_block_reuse", False):
            return
        name = type(self).__name__
        tail = getattr(target_cache_manager, "spec_recompute_tail", 0)
        if tail:
            span = "the whole prompt" if tail < 0 else f"a {tail}-token prompt tail"
            logger.info_once(
                f"{name}: prefix-cache hits recompute {span} for the drafter "
                "(context_recompute_tail), unless the KV cache manager disables it "
                "with a warning on its first context batch.",
                key="dflash_prefix_reuse_report",
            )
            return
        if joint_fallback:
            return
        # The target skips the reused prefix, so _store_prefill_context only
        # ever sees the uncached tail; nothing else reports the loss.
        requested = getattr(self.spec_config, "context_recompute_tail", 0)
        if requested:
            why = (
                f"the KV cache manager disabled context_recompute_tail={requested} "
                "(see its warning for why)"
            )
        else:
            why = (
                "context_recompute_tail is 0 (set it to the drafter's attention "
                "window -- null resolves it -- or -1 to recompute on hits)"
            )
        if self._ctx_reuse_addressable:
            loss = (
                "the paired draft pool hands the reused prefix's drafter K/V back, "
                "but acceptance can still drop on prefix-cache hits; a recomputed "
                "tail trades TTFT for acceptance."
            )
        else:
            loss = (
                "the drafter's context K/V are not kept where a prefix-cache hit can "
                "hand them back, so a cache-hit request drafts from only the uncached "
                "tail of its prompt and acceptance drops on every hit."
            )
        logger.warning_once(
            f"{name}: KV-cache block reuse is on and {why}: {loss}",
            key="dflash_prefix_reuse_report",
        )

    def _check_ctx_reuse_addressable(self, joins_reuse: bool) -> None:
        """Flag a drafter that cannot read a reused prefix's K/V from its paired pool.

        Every fallback in _lazy_init_ctx_buffers (no draft block offsets, shape
        or stride mismatch, pool layer count) logs its own reason and then costs
        only memory -- except under a paired draft pool, where the scheduler
        goes on matching prefixes the drafter can no longer read. That shows in
        no metric but acceptance length, so helix context parallelism raises
        rather than serve at a silently lower acceptance rate.
        """
        if self._ctx_reuse_addressable or not joins_reuse:
            return
        message = (
            f"{type(self).__name__}: the draft KV cache manager joins block reuse but "
            "the drafter fell back to a private ctx arena, so a reused prefix's "
            "drafter K/V stays unreachable and acceptance length drops as if unpaired."
        )
        # The worker gets the mapping repurpose_helix_cp_to_tp() returns, which
        # drops cp_size to 1 and keeps the Helix CP size in helix_repurposed_cp_size.
        if self.mapping is not None and (
            self.mapping.has_cp_helix() or self.mapping.helix_repurposed_cp_size > 1
        ):
            raise ValueError(
                f"{message} Helix context parallelism with block reuse needs the drafter "
                "to read the draft KV cache manager's pool, but it fell back to a private "
                f"context arena (attention backend {self._dflash_attention_backend}; any "
                "fallback reason is logged above). Set kv_cache_config.enable_block_reuse=False "
                "to run without reuse."
            )
        logger.warning(message)

    def _ctx_paged_index_args(self):
        """(kv_indices, kv_indptr) for the append op, and what ``rows`` means.

        Bound to the manager the page table is per-request and refreshed every
        iteration, so rows are batch positions; on the private arena it is the
        static per-slot table and rows are slots. Both are dense and uniformly
        strided, so kv_indptr is the same arange either way -- only the width
        differs.
        """
        if self._ctx_block_tables is not None:
            table = self._ctx_block_tables
            indptr = self._ctx_block_indptr
        else:
            table = self._ctx_page_table
            indptr = self._ctx_kv_indptr
        return table.flatten().contiguous(), indptr

    def _ctx_store_start(self, cur: int, first_pos: int) -> Optional[int]:
        """Position at which a context chunk's drafter K/V is stored, or None
        when this worker cannot store it.

        ``cur`` is the slot's stored length, ``first_pos`` the chunk's first
        target position. They differ only when the target skipped
        [0, first_pos) (block reuse, or a prefix computed elsewhere), so just
        the tail reaches the capture buffer.

        On the managed pool the block table is indexed by target position, so
        the tail is stored at ``first_pos``: always on a pool paired with the
        target's reuse, which holds the prefix's drafter K/V below it, and on
        an unpaired pool when the worker reads the rebased view, which hides
        the empty prefix. Otherwise (the private arena, or an unpaired pool
        read from position 0) every request numbers from 0, where the tail is
        all the context there is -- except on a sliding-window pool more than
        its trailing page past position 0 (None).
        """
        if (
            cur == 0
            and first_pos > 0
            and self._ctx_block_tables is not None
            and (self._ctx_reuse_addressable or self._ctx_reads_rebased_view)
        ):
            return first_pos
        if (
            cur == 0
            and first_pos > self._ctx_pool_trail
            and self._ctx_block_tables is not None
            and self._ctx_pool_windowed
        ):
            # A slot numbered from 0 lags the request's absolute positions by
            # first_pos, and the manager keeps pages only from the absolute
            # position less the window and trail: past the trail, the slot's
            # window reaches entries without a page once the request outgrows it.
            return None
        return cur

    def _ctx_base_for_store(self, cur: int, start: int) -> Optional[int]:
        """Pages the block decode must not read for a slot whose first stored
        position is ``start``, or None when the slot numbers from ``cur``.

        A pool paired with the target's reuse holds the prefix's drafter K/V
        below ``start``, so it stays readable. An unpaired pool holds no drafter
        K/V there: the block decode is handed the slot's block-table row shifted
        past those pages (``dflash_rebased_ctx_rows``) and a context length
        shortened by the same amount, so a tail shorter than the drafter's
        window attends only to itself. ``start`` is rounded up to a page
        boundary; the tail tokens inside that page stay stored but unread.
        """
        if start == cur or self._ctx_reuse_addressable:
            return None
        return -(-start // self._ctx_page_size)

    def _seed_generation_slot(self, slot: int, position: int, updates: dict, bases: dict) -> None:
        """Record the context length and base of a slot newly assigned to a
        generation row whose first token sits at absolute ``position``.

        Bound to the draft KV cache manager, the slot addresses the request's
        mirror, whose positions are absolute (the target's). The slot holds no
        drafter K/V for the positions before ``position`` -- a disaggregated
        generation worker received only the target's prompt KV, and a request
        that lost its slot lost its context -- whether or not the pool joins
        block reuse: the mirror of such a request never looked a prefix up.
        The slot therefore starts with an empty context on a page boundary,
        and the block decode reads from its base, never below it:

        * at the first position of the page holding ``position``. The slot's
          positions then trail the absolute ones by less than a page, and the
          mirror keeps one page below each window for that trail
          (``_draft_slot_trail_tokens`` in kv_cache_manager_v2), so every
          entry the window reads stays on a page the request holds. Taken
          when every window of the pool spans a page
          (``_ctx_seed_page_aligned``); the slot reads what it stores from
          its first step;
        * otherwise at ``position`` itself, with the base rounded up to the
          next page: the slot reads nothing until its context reaches it.

        The private arena is slot-addressed and starts at 0, as does a worker
        that does not read the rebased view (_ctx_reads_rebased_view).

        A unified manager (_ctx_unified_cache) is the exception: the draft
        layers live in the target's manager and travel with the target's
        prompt KV, so the slot holds drafter K/V for every position below
        ``position`` and reads from base 0.
        """
        if self._ctx_block_tables is None or position <= 0:
            updates[slot] = 0
            return
        position = min(position, self._max_ctx)
        if self._ctx_unified_cache:
            updates[slot] = position
            bases[slot] = 0
            return
        if not self._ctx_reads_rebased_view:
            updates[slot] = 0
            return
        page = self._ctx_page_size
        if self._ctx_seed_page_aligned:
            bases[slot] = position // page
            updates[slot] = bases[slot] * page
        else:
            bases[slot] = -(-position // page)
            updates[slot] = position

    def _assign_slot(
        self,
        req_id: int,
        reset: bool = False,
        updates: Optional[dict] = None,
        bases: Optional[dict] = None,
    ) -> Optional[int]:
        """Get (or refresh) this request's context slot; None when none is free.

        ``reset`` recycles an existing slot, which is how a reused request id is
        told apart from a continuation. Pass ``updates`` (and ``bases``, which
        then gets the base-page resets) to defer the length resets into a
        caller's batch instead of writing _ctx_len per request; either way the
        host mirror stays in step with the device tensor.
        """

        def clear(slot: int) -> None:
            if updates is None:
                self._write_ctx_len({slot: 0})
            else:
                updates[slot] = 0
                if bases is not None:
                    bases[slot] = 0

        if reset and req_id in self._req_to_slot:
            old_slot = self._req_to_slot.pop(req_id)
            clear(old_slot)
            self._free_slots.append(old_slot)
        if req_id not in self._req_to_slot:
            if not self._free_slots:
                return None
            slot = self._free_slots.popleft()
            self._req_to_slot[req_id] = slot
            if self._has_unified_draft_cache():
                self._managed_cache_bindings.pop(req_id, None)
                self._issue_pending_history()
                self._ctx_position_offset[slot].zero_()
            clear(slot)
        return self._req_to_slot[req_id]

    # MV2-EXCEPTION(op): DFlashWorker.enable_* (window-capped decode, fused AR + norm, fc split, lean glue, fused
    # context store / prefill store / context advance, int32 accept counts, forward indices, QK norm + RoPE (+ append),
    # attention PDL, drafter inputs, KV rewind, block refresh) - the M3.1 targets' DSpark workers turn their family's
    # fused drafter ops on through these per-instance methods at load; the shared worker and drafter have no protected
    # method around each stock site that a model-owned subclass could override. A worker that calls none keeps every
    # stock path.
    def enable_window_capped_decode(self, draft_model, max_batch: int) -> None:
        """Bound the drafter's windowed block decode max_seq_len by the window (batches of at most ``max_batch``
        requests; 0 = off, the default). See DFlashForCausalLM._decode_max_seq_len."""
        if hasattr(draft_model, "_dflash_window_cap_max_batch"):
            draft_model._dflash_window_cap_max_batch = int(max_batch)

    def enable_fused_ar_norm(self, draft_model, enabled: bool = True) -> bool:
        """Fuse each drafter layer's row-parallel all-reduce (o_proj, down_proj) with the add + RMSNorm after it. Off
        by default. Returns whether it is on: it needs a TP group, no block convolutions, plain (non-Gemma) RMSNorms and
        Linears that own their all-reduce."""
        if not hasattr(draft_model, "_dflash_fused_ar_norm"):
            return False
        draft_model._dflash_fused_ar_norm = False
        model = getattr(draft_model, "model", None)
        layers = list(getattr(model, "layers", []) or [])
        if (
            not enabled
            or self.mapping.tp_size <= 1
            or not layers
            or getattr(draft_model, "has_block_conv", False)
        ):
            return False
        norms = [model.norm] + [
            n for layer in layers for n in (layer.input_layernorm, layer.post_attention_layernorm)
        ]
        linears = [m for layer in layers for m in (layer.self_attn.o_proj, layer.mlp.down_proj)]
        if any(getattr(n, "use_gemma", False) or getattr(n, "weight", None) is None for n in norms):
            return False
        if any(getattr(m, "all_reduce", None) is None for m in linears):
            return False
        draft_model._dflash_fused_ar_norm = True
        return True

    def enable_fused_ar_norm_op(self, draft_model, op) -> bool:
        """Install a target's one-launch all-reduce + add + RMSNorm for the fused AR + norm (None, the default, keeps
        each Linear's own fused all-reduce). Only while the fused AR + norm is on (enable_fused_ar_norm).

        ``op(partial, residual, norm_weight, eps)`` must return (normed, residual + reduced) under the fused AR + norm's
        contract (the reduced sum is not rounded before the add), identical on every TP rank, or None for
        operands it does not take (decided by shapes / layouts only, so every rank agrees), and then the Linear's
        all-reduce runs."""
        if not hasattr(draft_model, "_dflash_fused_ar_norm_op"):
            return False
        draft_model._dflash_fused_ar_norm_op = (
            op if getattr(draft_model, "_dflash_fused_ar_norm", False) else None
        )
        return draft_model._dflash_fused_ar_norm_op is not None

    def enable_fc_tp_split(self, draft_model, enabled: bool = True) -> bool:
        """Split the drafter's replicated fc row-parallel over the TP group: each rank reads 1/TP of its weight, and one
        fp32 all-reduce sums the partials. Off by default; collective (every rank, outside capture). Returns whether it
        is on: it needs a TP group, no attention DP, a plain fc, an input width the TP size divides and a draft model
        that reads the split (``_dflash_fc_split``)."""
        fc = getattr(draft_model, "fc", None)
        if fc is None or not hasattr(draft_model, "_dflash_fc_split"):
            return False
        draft_model._dflash_fc_split = None
        tp, rank = self.mapping.tp_size, self.mapping.tp_rank
        if (
            not enabled
            or tp <= 1
            or getattr(self.mapping, "enable_attention_dp", False)
            or getattr(fc, "bias", None) is not None
        ):
            return False
        k = fc.weight.shape[1]
        if k % tp:
            return False
        from tensorrt_llm.functional import AllReduceStrategy

        from ..distributed import AllReduce

        ks = k // tp
        shard = fc.weight.detach()[:, rank * ks : (rank + 1) * ks].contiguous()
        # MNNVL by name, with the fp32 dtype it needs to set up: its one-shot / two-shot kernels sum the partials in
        # rank order, so every rank gets the same bits. AUTO would leave the choice to the autotuned all-reduce,
        # whose tactic is picked per process start.
        draft_model._dflash_fc_split = (
            rank * ks,
            (rank + 1) * ks,
            shard,
            AllReduce(mapping=self.mapping, strategy=AllReduceStrategy.MNNVL, dtype=torch.float32),
        )
        return True

    def _get_ctx_paged_append(self) -> Callable[..., None]:
        """flashinfer paged append, shared by the TRTLLM and FA4 backends."""
        if self._ctx_paged_append is None:
            self._ctx_paged_append = get_dflash_paged_append()
        return self._ctx_paged_append

    def enable_lean_glue(self, draft_model, enabled: bool = True) -> None:
        """Skip the drafter's copies whose consumer reads strided views (worker and draft model); off by default.
        The values are bitwise the same; only the copies go."""
        self._lean_glue = bool(enabled)
        if hasattr(draft_model, "_dflash_lean_glue"):
            draft_model._dflash_lean_glue = bool(enabled)

    def enable_fused_ctx_store(self, store) -> bool:
        """Install a target's one-launch context K / V store (None, the default, keeps the stock path).

        ``store(draft_model, projected, positions, num_accepted, request_rows, cols, block_table, kv_buf,
        tokens_per_request)`` must write exactly what precompute_context_kv + the accept mask + _store_context_kv_paged
        write, and return False (writing nothing) for a drafter or cache it does not reproduce. It is first called with
        ``cols`` None and the keywords ``capacity_counts`` (bound pool: pages per block-table row) / ``max_col`` (the
        private arena's last column), to derive each row's column from its position as the stock clamp does."""
        self._fused_ctx_store = store
        return store is not None

    def enable_fused_prefill_store(self, store) -> bool:
        """Install a target's per-chunk prefill context K / V store (None, the default, keeps the stock path).

        ``store(draft_model, projected, start, end, row, block_table, kv_buf)`` must write exactly what
        ``precompute_context_kv(projected, arange(start, end))`` + ``_store_context_kv_paged(k, v, full(row),
        arange(start, end))`` write for one context chunk (``projected``: its ``end - start`` fc + hidden_norm'd rows;
        ``row``: its block-table row; the stock caller has already checked ``end`` against the row's allocation), and
        return False (writing nothing) for a drafter or cache it does not reproduce. It runs after the target's
        decoder body, outside any capture (breakable prefill CUDA graphs capture only the layer forward); a store must
        still decline, not allocate, if it ever finds the stream capturing."""
        self._fused_prefill_store = store
        return store is not None

    def enable_fused_ctx_advance(self, advance) -> bool:
        """Install a target's one-launch context advance + read view on a bound draft pool (None, the default, keeps
        the stock path).

        ``advance(slots, rows, num_accepted, ctx_len, max_ctx, dummy_slot, block_counts, base_pages, tables,
        tables_read, page_size, block_size)`` must leave ``ctx_len`` and ``tables_read[rows]`` exactly as
        _advance_ctx_len and the read view below do and return the advertised context lengths, or None (writing
        nothing) for a layout it does not reproduce."""
        self._fused_ctx_advance = advance
        return advance is not None

    def enable_int32_accept_counts(self, tag: Optional[str]) -> bool:
        """Hand the generation rows' accept counts to the installed fused context store and advance as the int32
        tensor they arrive in (None, the default, keeps the int64 copy).

        Both fused ops must read int32 and int64 counts alike (the same integers), so this is taken only with both
        installed; any stock path below converts on first use. ``tag`` names the arming target in its engagement
        line."""
        if tag is None or self._fused_ctx_store is None or self._fused_ctx_advance is None:
            self._int32_accept_counts = None
            return False
        self._int32_accept_counts = tag
        return True

    def enable_fused_forward_indices(self, draft_model, indices) -> bool:
        """Install a target's one-launch index prelude for the draft model's paged block decode (None, the default,
        keeps the stock lines).

        ``indices(num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size)`` must return the int32
        (cache_seqlens, cache_batch_idx, seq_lens_after, kv_indptr, kv_last_page_len, append_positions,
        query_positions_flat) exactly as the stock lines of dflash_forward compute them, or None for a layout it does
        not reproduce."""
        if not hasattr(draft_model, "_dflash_fused_indices"):
            return False
        draft_model._dflash_fused_indices = indices
        return indices is not None

    def enable_fused_qk_norm_rope(self, draft_model, fused) -> bool:
        """Install a target's one-launch q / k RMSNorm + RoPE for the draft model's flashinfer-RoPE branch (None, the
        default, keeps the stock lines).

        ``fused(qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox)`` must return new
        (q, k) exactly as the stock q_norm / k_norm + flashinfer RoPE lines leave them, or None for a layout it does
        not reproduce."""
        if not hasattr(draft_model, "_dflash_fused_qk_norm_rope"):
            return False
        draft_model._dflash_fused_qk_norm_rope = fused
        return fused is not None

    def enable_fused_qk_norm_rope_append(self, draft_model, fused) -> bool:
        """Install a target's one-launch q / k RMSNorm + RoPE that also appends the block's K / V into the layer's
        paged cache, for the draft model's flashinfer-RoPE branch on the TRTLLM backend (None, the default, keeps the
        stock lines).

        ``fused(qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox, paged_kv_cache,
        append_batch_indices, append_positions, kv_indices, kv_indptr)`` must return new (q, k) exactly as
        ``enable_fused_qk_norm_rope``'s op does AND leave the cache exactly as flashinfer's append_paged_kv_cache of
        that K / V would; or return None (nothing computed or written), and the stock lines run."""
        if not hasattr(draft_model, "_dflash_fused_qk_norm_rope_append"):
            return False
        draft_model._dflash_fused_qk_norm_rope_append = fused
        return fused is not None

    def enable_attention_pdl(self, draft_model, enabled: bool) -> bool:
        """Launch the draft model's TRTLLM-backend block attention (trtllm-gen decode / context) with programmatic
        dependent launch: the same kernel and inputs, launched to overlap the previous kernel's tail (it waits for that
        grid before reading). Off by default."""
        if not hasattr(draft_model, "_dflash_attn_pdl"):
            return False
        draft_model._dflash_attn_pdl = bool(enabled)
        return draft_model._dflash_attn_pdl

    def enable_fused_drafter_inputs(self, inputs) -> bool:
        """Install a target's one-launch drafter step inputs (None, the default, keeps the stock path).

        ``inputs(embed_tokens, accepted_tokens, num_accepted, slots, ctx_len, max_ctx, mask_token_id,
        trained_mask_embedding, block_size, tokens_per_request)`` must return exactly the stock (bonus,
        query_position_ids, ctx_position_ids, noise block) of prepare_1st_drafter_inputs' generation branch, or None
        (computing nothing) for an embedding or layout it does not reproduce."""
        self._fused_drafter_inputs = inputs
        return inputs is not None

    def enable_fused_kv_rewind(self, rewind) -> bool:
        """Install a target's one-launch draft-forward KV bookkeeping (None, the default, keeps the stock lines).

        ``rewind(num_accepted, kv_lens, nc, bs)`` must leave ``kv_lens[nc:bs]`` incremented by one and return the
        tensor ``1 - num_accepted[nc:bs]`` (the same values and dtype), exactly as _prepare_kv_for_draft_forward's
        two lines, or None (writing nothing) for operands it does not take."""
        self._fused_kv_rewind = rewind
        return rewind is not None

    def enable_fused_block_refresh(self, refresh) -> bool:
        """Install a target's one-launch block-table refresh (None, the default, keeps the stock path).

        ``refresh(offsets, pool_idx, num_seqs, divisor, tables, counts)`` must write exactly what
        _refresh_ctx_block_tables writes into ``tables[:num_seqs]`` and ``counts[:num_seqs]``, and return False
        (writing nothing) for a layout it does not reproduce."""
        self._fused_block_refresh = refresh
        return refresh is not None

    def _store_context_kv_paged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        if v is None:
            # Single-latent (MLA) cache: one vector per token per layer, so
            # there is no K/V interleave for append_paged_kv_cache to do and the
            # write is a plain scatter into the page the block table names.
            table = (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            )
            page_size = self._ctx_page_size
            pages = table[rows.long(), positions.long() // page_size].long()
            offsets = positions.long() % page_size
            for layer_idx in range(k.size(1)):
                self._ctx_kv_buf[layer_idx][pages, 0, 0, offsets] = k[:, layer_idx, 0]
            return
        append_paged_kv_cache = self._get_ctx_paged_append()

        # Convert at most once and reuse for every layer. Calling ``.to()`` in
        # the op call would allocate converted tensors once per layer when the
        # inputs are not already int32.
        rows_i32 = rows.to(torch.int32)
        positions_i32 = positions.to(torch.int32)
        kv_indices, kv_indptr = self._ctx_paged_index_args()
        for layer_idx in range(k.size(1)):
            # Lean glue: flashinfer's append is stride-aware (last dim contiguous), so the per-layer slices go
            # in as views; the values written are bitwise the same.
            append_paged_kv_cache(
                append_key=k[:, layer_idx] if self._lean_glue else k[:, layer_idx].contiguous(),
                append_value=v[:, layer_idx] if self._lean_glue else v[:, layer_idx].contiguous(),
                batch_indices=rows_i32,
                positions=positions_i32,
                paged_kv_cache=self._ctx_kv_buf[layer_idx],
                kv_indices=kv_indices,
                kv_indptr=kv_indptr,
                kv_last_page_len=self._ctx_kv_last_page_len,
                kv_layout="HND",
            )

    def _prepare_attn_metadata_for_dflash(self, attn_metadata, spec_metadata):
        """Save attn_metadata fields that DFlash modifies during forward."""
        is_capturing = torch.cuda.is_current_stream_capturing()

        if spec_metadata.is_cuda_graph and not is_capturing:
            # Only TRTLLM attention metadata keeps device-side KV lengths; on
            # other backends (FlashInfer) there is nothing to save.
            fields = ["_seq_lens", "_seq_lens_cuda"]
            if hasattr(attn_metadata, "kv_lens_cuda"):
                fields.append("kv_lens_cuda")
            attn_metadata.prepare_for_spec_dec(*fields)
        else:
            attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda")

    def _draft_reads_target_metadata(self) -> bool:
        return True

    def _prepare_kv_for_draft_forward(
        self,
        attn_metadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ):
        """Adjust kv_lens_cuda so the draft model sees correct RoPE positions."""
        if hasattr(attn_metadata, "kv_lens_cuda"):
            # A target's one-launch bookkeeping: the same rewind amount and kv_lens increment as the lines below.
            fused = (
                self._fused_kv_rewind(
                    num_accepted_tokens, attn_metadata.kv_lens_cuda, num_contexts, batch_size
                )
                if self._fused_kv_rewind is not None and batch_size > num_contexts
                else None
            )
            if fused is not None:
                self._kv_rewind_amount = fused
            else:
                self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size

            if fused is None and batch_size > num_contexts:
                attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True

            if self._draft_reads_target_metadata():
                attn_metadata.update_for_spec_dec()
            else:
                attn_metadata.update_for_spec_dec(refresh_device_metadata=False)

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        """Apply the deferred kv_lens rewind after the draft forward."""
        self._kv_rewind_pending = False
        is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        if is_warmup:
            # kv_lens_cuda was saved by prepare_for_spec_dec in this mode and
            # is restored wholesale, so no rewind is needed.
            return

        if self._kv_rewind_amount is not None and hasattr(attn_metadata, "kv_lens_cuda"):
            nc = self._kv_rewind_nc
            bs = self._kv_rewind_bs
            attn_metadata.kv_lens_cuda[nc:bs] -= self._kv_rewind_amount
            attn_metadata.kv_lens_cuda[nc:bs].clamp_(min=0)

    def _reseed_warmup_generation_slots(self, spec_metadata: "DFlashSpecMetadata") -> None:
        """Seed every generation row's slot from this batch's positions; CUDA-graph warmup only.

        The warmup's dummy requests reuse ids across graph batches, so a slot keeps
        the previous batch's length -- which the replay after each capture advances
        for good -- while this batch may give the same id far fewer pages. A unified
        cache's allocation check then traps. Run by prepare(), so the seeds are in
        place for the batch's eager forwards, its capture and the replay after it.
        """
        request_ids = spec_metadata.request_ids or []
        num_contexts = max(0, len(request_ids) - spec_metadata.num_generations)
        updates = {}
        for request_idx, rid in enumerate(request_ids[num_contexts:], num_contexts):
            slot = self._req_to_slot.get(rid)
            if slot is None or rid == ATTENTION_DP_DUMMY_REQUEST_ID:
                continue
            token_offset = sum(spec_metadata.seq_lens[:request_idx])
            updates[slot] = min(int(spec_metadata.host_position_ids[token_offset]), self._max_ctx)
        self._write_ctx_len(updates)

    def _advance_ctx_len(self, slots: torch.Tensor, num_accepted: torch.Tensor) -> None:
        """Add this step's accepted tokens to the context lengths of ``slots``, on the device.

        Padding, warmup and attention-DP dummy rows share the dummy slot, which no request owns
        or frees. Emptying it right after the add keeps it at 0 between steps: those rows attend
        no context, and their next context K / V starts at column 0, inside the padding
        request's own pages (past them, its page-table row maps page 0, another request's).
        The store is to a fixed slot, so a captured step replays it.
        """
        self._ctx_len[slots] += num_accepted
        if (
            getattr(getattr(self, "_ctx_kv_manager", None), "_shared_draft_cache_enabled", False)
            is True
        ):
            self._ctx_position_offset[slots] += (self._ctx_len[slots] - self._max_ctx).clamp_min(0)
            self._ctx_position_offset[self._dummy_slot].zero_()
        self._ctx_len.clamp_(max=self._max_ctx)
        self._ctx_len[self._dummy_slot].zero_()

    def _rebuild_batch_to_slot(self, request_ids: List[int]) -> None:
        mapping = [self._req_to_slot.get(rid, self._dummy_slot) for rid in request_ids]
        self._batch_to_slot_buffer.update(torch.tensor(mapping, dtype=torch.long))

    def _write_ctx_len(
        self, updates: dict[int, int], base_updates: Optional[dict[int, int]] = None
    ) -> None:
        """Apply slot-to-length (and slot-to-base-page) mappings in one async
        scatter each. A slot reset to length 0 also drops its base pages, and
        that reset wins over a base recorded for the same slot in
        ``base_updates`` (a chunk's base is recorded before the overflow check
        that may reset the slot)."""
        if not updates and not base_updates:
            return
        bases = dict(base_updates or {})
        bases.update({slot: 0 for slot, value in updates.items() if value == 0})
        for slot, value in updates.items():  # Update host side mirror
            self._ctx_len_host[slot] = value
        for slot, value in bases.items():
            self._ctx_base_host[slot] = value

        self._write_slot_values(self._ctx_len, updates)
        self._write_slot_values(self._ctx_base_pages, bases)

    def _restore_ctx_len_host(self) -> None:
        """Roll the host shadows back to their pre-forward snapshot."""
        if self._saved_ctx_len_host is not None:
            self._ctx_len_host = list(self._saved_ctx_len_host)
        if self._saved_ctx_base_host is not None:
            self._ctx_base_host = list(self._saved_ctx_base_host)
        if self._saved_req_ctx_pos is not None:
            self._req_ctx_pos = dict(self._saved_req_ctx_pos)

    def _restore_ctx_len_device(self) -> None:
        """Roll _ctx_len and _ctx_base_pages back to their pre-forward snapshot."""
        self._ctx_len.copy_(self._saved_ctx_len)
        if self._saved_ctx_base is not None:
            self._ctx_base_pages.copy_(self._saved_ctx_base)
        if self._saved_ctx_position_offset is not None:
            self._ctx_position_offset.copy_(self._saved_ctx_position_offset)

    # MV2-EXCEPTION(op): DFlashWorker.enable_host_ctx_alloc - the M3.1 targets turn the host-side drafter context
    # allocation on for their own worker at load (m31_engine_features.arm_at_load); the computation sits in the shared
    # worker's _ctx_alloc_tokens, and the targets that build this worker through the shared one-model speculative model
    # own no subclass of it. Off by default.
    def enable_host_ctx_alloc(self, enabled: bool = True) -> bool:
        """Build the context store's per-row allocation on the host where it is known (called at load
        by the model that owns this worker); off by default. ``TRTLLM_DFLASH_DISABLE_HOST_CTX_ALLOC=1``
        keeps the device read-back. Returns whether it is on."""
        killed = env_switch("TRTLLM_DFLASH_DISABLE_HOST_CTX_ALLOC") is True
        self._host_ctx_alloc_enabled = bool(enabled) and not killed
        return self._host_ctx_alloc_enabled

    def _ctx_alloc_tokens(self, attn_metadata, num_contexts: int) -> List[int]:
        """Tokens addressable through each context row of the block table.

        That is ``_ctx_block_counts[:num_contexts] * page_size``, read back from the
        device: a device sync once per context chunk, so the host waits for the
        target's whole chunk forward. With ``enable_host_ctx_alloc`` the list is
        built on the host when the host can tell what the refresh counted: every
        row counts full (``_block_counts_are_full_rows``), or the draft block
        table comes from the manager's shared-page-table copy
        (``host_counted_block_width``).
        """
        if self._host_ctx_alloc_enabled:
            width = None
            if self._ctx_counts_full_row and self._ctx_table_width > 0:
                width = self._ctx_table_width
            elif not self._ctx_unified_cache:
                # A unified cache decodes the target's own offsets, which this
                # host check does not describe.
                width = host_counted_block_width(attn_metadata)
            if width is not None:
                return [width * self._ctx_page_size] * num_contexts
        return (self._ctx_block_counts[:num_contexts] * self._ctx_page_size).tolist()

    def _store_prefill_context(
        self,
        draft_model,
        spec_metadata: "DFlashSpecMetadata",
        attn_metadata,
        position_ids: torch.Tensor,
        total_target_tokens: int,
    ):
        """Capture prefill hidden states and store as initial accumulated context.

        During prefill (context requests), the target model processes all prompt
        tokens.  We project their captured hidden states through fc + hidden_norm
        and store them per-request so the draft model can use the full prompt
        as cross-attention context on subsequent gen steps.
        """
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        if num_ctx_tokens == 0:
            return

        plan = (
            getattr(spec_metadata, "_capture_window_plan", None)
            if isinstance(spec_metadata, DFlashSpecMetadata)
            else None
        )
        projected = (
            spec_metadata.get_projected_captures(num_ctx_tokens)
            if isinstance(spec_metadata, DFlashSpecMetadata)
            else None
        )
        if projected is not None:
            # A context-KV-only drafter: the capture already summed fc over the
            # captured layers (_bind_capture_projection); finish with hidden_norm.
            ctx_proj = draft_model.finish_capture_projection(projected)
            if plan is not None and ctx_proj.shape[0] != plan.total_kept:
                plan = None
        else:
            plan = None
            if not callable(getattr(draft_model, "project_target_hidden", None)):
                return
            captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
            if captured_hs is None:
                return
            # Project context tokens through fc + hidden_norm
            ctx_proj = draft_model.project_target_hidden(captured_hs[:num_ctx_tokens])

        # Split by request and store/append accumulated context.
        # Context requests may arrive in chunks (chunked prefill), so we must
        # APPEND successive chunks for the same request rather than overwriting.
        # A chunk is only an append if it starts where the last one ended

        # Scalar (non-rope) token indices on the host. The device tensor holds
        # the same values, but reading it costs a D2H sync per request.
        host_pos = spec_metadata.host_position_ids
        ctx_len_updates = {}
        ctx_base_updates = {}
        offset = 0
        num_contexts = attn_metadata.num_contexts
        # A context write addresses pages through row i of the block table, so
        # it must fit that row's allocation as well as the arena's length.
        # Counts built on the host this iteration are read from their host
        # copy; a table decoded on the device takes one tolist() (a sync on the
        # forward pass in flight) for the whole loop. The lengths come from
        # _ctx_len_host, so the loop body below stays sync-free.
        counts_host = getattr(self, "_ctx_block_counts_host", None)
        if self._ctx_block_tables is None:
            ctx_alloc = None
        elif counts_host is not None and len(counts_host) >= num_contexts:
            ctx_alloc = [count * self._ctx_page_size for count in counts_host[:num_contexts]]
        else:
            ctx_alloc = self._ctx_alloc_tokens(attn_metadata, num_contexts)
        fast_store = (
            getattr(self, "_dspark_ctx_store", None)
            if (
                self._ctx_paged
                and getattr(draft_model, "fast_context_store", True)
                and callable(getattr(draft_model, "store_projected_context", None))
            )
            else None
        )
        fused_prefill = self._fused_prefill_store if self._ctx_paged else None
        batched_projs: list[torch.Tensor] = []
        batched_rows_np: list[np.ndarray] = []
        batched_pos_np: list[np.ndarray] = []
        for i in range(num_contexts):
            req_id = spec_metadata.request_ids[i]
            slen = int(attn_metadata._seq_lens[i])
            if plan is not None:
                c_off, c_len = plan.req_slices[i]
                compact_proj = ctx_proj[c_off : c_off + c_len].detach()
                chunk_proj = None
            else:
                compact_proj = None
                chunk_proj = ctx_proj[offset : offset + slen].detach()
            chunk_pos = position_ids[offset : offset + slen].long().detach()

            if slen == 0:
                first_pos = 0
            elif host_pos is not None:
                first_pos = int(host_pos[offset])
            elif chunk_pos is None:
                first_pos = int(position_ids[offset].item())
            else:
                first_pos = chunk_pos[0].item()

            # A chunk continues what we already stored only if it starts exactly
            # where the previous one ended. Everything else -- a fresh request, a
            # request id reused after completion, a prefill restarted after
            # preemption -- has to start from a clean slot.
            reset = self._req_ctx_pos.get(req_id) != first_pos
            if (
                self._assign_slot(
                    req_id, reset=reset, updates=ctx_len_updates, bases=ctx_base_updates
                )
                is None
            ):
                logger.warning("DFlash: no free slots, skipping context store")
                self._req_ctx_pos.pop(req_id, None)
                offset += slen
                continue

            slot = self._req_to_slot[req_id]
            cur = ctx_len_updates.get(slot, self._ctx_len_host[slot])
            cap = self._max_ctx if ctx_alloc is None else min(self._max_ctx, ctx_alloc[i])
            # A paired pool still holds the prefix K/V below the tail
            # (precompute_context_kv is per-token in (hidden, p)); an unpaired
            # one does not, so the slot reads from a base above it.
            start = self._ctx_store_start(cur, first_pos)
            if start is None:
                # Request-level, like the overflow below: the slot is released
                # rather than failing the batch's forward.
                logger.warning(
                    f"DFlash: {type(self).__name__} numbers drafter slots from 0 and cannot store "
                    f"the context chunk at position {first_pos} of request {req_id} on a "
                    "sliding-window draft KV pool; skipping its context store."
                )
                self._req_to_slot.pop(req_id, None)
                self._req_ctx_pos.pop(req_id, None)
                ctx_len_updates[slot] = 0
                self._free_slots.append(slot)
                offset += slen
                continue
            base = self._ctx_base_for_store(cur, start)
            if base is not None:
                ctx_base_updates[slot] = base
            cur = start
            if cur + slen > cap:
                if self._drop_overflowing_chunk(req_id, slot, first_pos + slen, ctx_len_updates):
                    offset += slen
                    continue
                # Request-level, like the no-free-slots path above: truncating
                # would silently draft from a stale prefix, but killing the
                # forward would take every other in-flight request with it.
                logger.warning(
                    f"DFlash: ctx overflow on slot {slot} "
                    f"({cur} + {slen} > {cap}); skipping its context "
                    "store, so this request drafts nothing."
                )
                self._req_to_slot.pop(req_id, None)
                self._req_ctx_pos.pop(req_id, None)
                ctx_len_updates[slot] = 0
                self._free_slots.append(slot)
                offset += slen
                continue
            end = cur + slen
            actual = end - cur
            # Anchor to the true position rather than accumulating, and advance
            # even when the slot is full so the next chunk still reads as a
            # continuation.
            self._req_ctx_pos[req_id] = first_pos + slen
            if actual > 0:
                cache_dtype = (
                    self._ctx_kv_buf[0].dtype if self._ctx_paged else self._ctx_k_buf.dtype
                )
                ctx_len_updates[slot] = end
                # Manager block tables are keyed by batch position, the
                # private arena's by slot. See _ctx_paged_index_args.
                # Precompute post-norm/post-RoPE K,V for this prefill chunk
                # so decode iters can read without re-projecting.
                #
                # RoPE positions must be slot-local (cur..end), NOT the
                # target-forward positions in chunk_pos: gen-time appends and
                # draft queries number positions from _ctx_len, so the stored
                # keys must share that numbering. Without KV-block reuse the
                # two coincide, but on a prefix-cache hit chunk_pos starts at
                # the reused-token count, which would offset every stored key
                # from the numbering the queries use (RoPE attention depends
                # only on position differences, so the uniform slot-local
                # renumbering is exact).
                start = cur
                if self._history_window is not None:
                    start = max(cur, end - self._history_retention)
                if compact_proj is not None:
                    kept_proj = compact_proj.to(cache_dtype)
                else:
                    kept_proj = chunk_proj[start - cur : actual].to(cache_dtype)
                if (
                    fast_store is None
                    and compact_proj is None
                    and start == cur
                    and fused_prefill is not None
                    and fused_prefill(
                        draft_model,
                        kept_proj,
                        cur,
                        end,
                        i if self._ctx_block_tables is not None else slot,
                        self._ctx_block_tables
                        if self._ctx_block_tables is not None
                        else self._ctx_page_table,
                        self._ctx_kv_buf,
                    )
                ):
                    self._after_context_chunk(req_id, slot, end)
                    offset += slen
                    continue
                if fast_store is not None:
                    row = i if self._ctx_block_tables is not None else slot
                    count = end - start
                    if count > 0:
                        batched_projs.append(kept_proj)
                        batched_rows_np.append(np.full(count, row, dtype=np.int64))
                        batched_pos_np.append(np.arange(start, end, dtype=np.int64))
                else:
                    local_pos = torch.arange(start, end, dtype=torch.long, device=kept_proj.device)
                    chunk_k, chunk_v = draft_model.precompute_context_kv(kept_proj, local_pos)
                    # chunk_k/v: [end - start, L, nkv, hd] → [L, end - start, nkv, hd]
                    if self._ctx_paged:
                        # Manager block tables are keyed by batch position, the
                        # private arena's by slot. See _ctx_paged_index_args.
                        row = i if self._ctx_block_tables is not None else slot
                        self._store_context_kv_paged(
                            chunk_k,
                            chunk_v,
                            torch.full((end - start,), row, dtype=torch.long, device="cuda"),
                            local_pos,
                        )
                    else:  # VANILLA DFlash backend (FlashAttention)
                        self._ctx_k_buf[slot, :, cur:end] = chunk_k.permute(1, 0, 2, 3)
                        if chunk_v is not None:
                            self._ctx_v_buf[slot, :, cur:end] = chunk_v.permute(1, 0, 2, 3)
            self._after_context_chunk(req_id, slot, end)
            offset += slen

        if fast_store is not None and batched_projs:
            proj_all = (
                batched_projs[0] if len(batched_projs) == 1 else torch.cat(batched_projs, dim=0)
            )
            dev = proj_all.device
            rows_cpu = torch.from_numpy(
                batched_rows_np[0] if len(batched_rows_np) == 1 else np.concatenate(batched_rows_np)
            )
            pos_cpu = torch.from_numpy(
                batched_pos_np[0] if len(batched_pos_np) == 1 else np.concatenate(batched_pos_np)
            )
            rows_dev = maybe_pin_memory(rows_cpu).to(dev, non_blocking=True)
            pos_dev = maybe_pin_memory(pos_cpu).to(dev, non_blocking=True)
            table = (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            )
            page_size = self._ctx_page_size
            pages = table[rows_dev, pos_dev // page_size].to(torch.int32)
            offsets = (pos_dev % page_size).to(torch.int32)
            mask = torch.ones((pos_dev.shape[0],), dtype=torch.int32, device=dev)
            positions = pos_dev.to(torch.int32)
            draft_model.store_projected_context(
                fast_store, proj_all, positions, pages, offsets, mask
            )

        self._write_ctx_len(ctx_len_updates, ctx_base_updates)

    def _drop_overflowing_chunk(
        self, req_id: int, slot: int, chunk_end: int, ctx_len_updates: dict
    ) -> bool:
        """Keep a managed request at the end of its dropped chunk with an empty history."""
        if not self._has_unified_draft_cache() or req_id not in self._managed_request_ids:
            return False
        ctx_len_updates[slot] = 0
        self._req_ctx_pos.pop(req_id, None)
        self._record_managed_context(req_id, slot, 0, chunk_end)
        return True

    def _after_context_chunk(self, req_id: int, slot: int, end: int) -> None:
        """Record the absolute progress of a successfully stored managed context chunk."""
        if self._has_unified_draft_cache() and req_id in self._managed_request_ids:
            self._record_managed_context(req_id, slot, end, self._req_ctx_pos[req_id])

    def _record_managed_context(self, req_id: int, slot: int, end: int, position: int) -> None:
        self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
        length = min(end, self._history_window) if self._history_window is not None else end
        self._managed_context_histories[req_id] = (length, position)
        if position != end:
            # Slot-local history can start after a dropped or reused prefix.
            self._write_slot_values(self._ctx_position_offset, {slot: position - end})

    def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
        # Restore first (in warmup mode kv_lens_cuda was saved and comes back
        # wholesale), then apply any pending rewind for the other modes so a
        # failed draft forward does not leave kv_lens_cuda incremented.
        super()._ensure_spec_dec_state_restored(attn_metadata, spec_metadata)
        if (
            getattr(self, "_kv_rewind_pending", False)
            and attn_metadata is not None
            and spec_metadata is not None
        ):
            self._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)
        if (
            getattr(self, "_ctx_len_restore_pending", False)
            and self._ctx_len is not None
            and self._saved_ctx_len is not None
        ):
            # A failed forward must not keep this iteration's in-place
            # _ctx_len updates: roll back to the pre-forward snapshot.
            self._restore_ctx_len_device()
            self._restore_ctx_len_host()
            self._ctx_len_restore_pending = False

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts

        raw_logits = logits
        logits_vocab_shard = False
        K = spec_metadata.runtime_draft_len
        if isinstance(logits, VocabShardedLogits):
            if K > 0 and (spec_metadata.is_all_greedy_sample or self._vocab_parallel.samples):
                # The target tokens come from the shard: this step returns
                # the shard, which the engine gathers only for a logits
                # post-processor.
                raw_logits = logits.local
                logits_vocab_shard = True
            else:
                logits = raw_logits = logits.gather()

        if K == 0:
            return self.skip_drafting(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
            )

        # Lazy init buffers and attach worker reference for prepare()
        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)
        previous_ctx_len = self._ctx_len
        self._lazy_init_ctx_buffers(
            draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
        )
        spec_metadata._dflash_worker = self
        if (
            self._ctx_unified_cache
            and self._ctx_len is not previous_ctx_len
            and spec_metadata.request_ids
        ):
            # New buffers clear request slots; seed them before generation.
            spec_metadata.prepare()
        # Before any store: prefill and decode both address pages through it.
        # Returning False here means an empty batch -- the missing-offsets case
        # raises inside, with the metadata type in the message.
        self._refresh_ctx_block_tables(attn_metadata, batch_size)

        # Save context lengths so both warmup and a failed forward can roll
        # back the in-place _ctx_len updates made during drafting.
        is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        if not torch.cuda.is_current_stream_capturing():
            # Never allocate the snapshot while capturing a CUDA graph: the
            # clone would live in the graph memory pool, and its replay-time
            # writes could alias blocks reused by later captures. Rollback is
            # only meaningful for eager/warmup forwards anyway; a failure
            # during capture aborts the graph itself, and captured ops do not
            # mutate _ctx_len until replay.
            self._saved_ctx_len = self._ctx_len.clone()
            self._saved_ctx_len_host = list(self._ctx_len_host)
            if self._has_unified_draft_cache():
                self._saved_ctx_position_offset = self._ctx_position_offset.clone()
            self._saved_ctx_base = self._ctx_base_pages.clone()
            self._saved_ctx_base_host = list(self._ctx_base_host)
            self._saved_req_ctx_pos = dict(self._req_ctx_pos)
            self._ctx_len_restore_pending = True
        if is_warmup:
            self._save_warmup_state()

        self._execute_guided_decoder_if_present(logits)

        accepted_tokens, num_accepted_tokens = self.sample_and_accept_draft_tokens(
            logits, attn_metadata, spec_metadata
        )

        # Opt-in acceptance recording (env-gated; eager-mode measurement
        # runs only). Skipped for CUDA-graph batches (capture/replay/warmup
        # use synthetic requests and forbid the host sync).
        if (
            self._accept_stats is not None
            and num_gens > 0
            and not spec_metadata.is_cuda_graph
            and not torch.cuda.is_current_stream_capturing()
            and spec_metadata.request_ids is not None
        ):
            self._accept_stats.on_accept(
                spec_metadata.request_ids[num_contexts:batch_size],
                num_accepted_tokens[num_contexts:batch_size].tolist(),
            )

        # Update GDN/Mamba recurrent states to the accepted token's state.
        self._commit_accepted_base_state(
            SpeculativeAcceptance(
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                num_contexts=num_contexts,
                num_gens=num_gens,
            )
        )

        self._prepare_attn_metadata_for_dflash(attn_metadata, spec_metadata)
        self._prepare_kv_for_draft_forward(
            attn_metadata, num_accepted_tokens, num_contexts, batch_size
        )

        # Collapse mrope [3, 1, N] to 1D by taking the first (temporal) dimension.
        # The draft model uses standard 1D RoPE, so only scalar positions are needed.
        if position_ids.ndim == 3:
            position_ids = position_ids[0, 0]
        else:
            position_ids = position_ids.squeeze(0)

        # Get total tokens processed by target model (for hidden state extraction)
        total_target_tokens = input_ids.shape[0]

        # Capture prefill (context) hidden states for future gen steps.
        # This gives the draft model the full prompt context, not just gen tokens.
        if num_contexts > 0:
            self._store_prefill_context(
                draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens
            )
            # Rebuild batch_to_slot after prefill assigns new slots
            if self._ctx_buf_inited and spec_metadata.request_ids:
                self._rebuild_batch_to_slot(spec_metadata.request_ids)

        inputs = self.prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            accepted_tokens=accepted_tokens,
            num_accepted_tokens=num_accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
            total_target_tokens=total_target_tokens,
        )

        if num_gens > 0:
            with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager):
                if hasattr(draft_model, "_dflash_cache_rows"):
                    # Lean glue: in bound mode the cache rows are the contiguous
                    # gen rows, so the block table is a slice.
                    draft_model._dflash_cache_rows = (
                        (num_contexts, num_contexts + num_gens)
                        if self._lean_glue and self._ctx_block_tables is not None
                        else None
                    )
                hidden_states_out = self._draft_block_forward(
                    draft_model,
                    attn_metadata,
                    noise_embedding=inputs["noise_embedding"],
                    query_positions=inputs["query_positions"],
                    num_ctx_per_req=inputs["num_ctx_per_req"],
                    ctx_k_cache=inputs["ctx_k_cache"],
                    ctx_v_cache=inputs["ctx_v_cache"],
                    ctx_cache_batch_idx=inputs["ctx_cache_batch_idx"],
                    ctx_kv_cache=inputs["ctx_kv_cache"],
                    ctx_page_table=inputs["ctx_page_table"],
                    block_placement=inputs["block_placement"],
                )

                # Gather K logits per gen request from the block outputs.
                # hidden_states_out is flat: [num_gens * block_size, hidden_dim].
                # Which block slots carry them is a drafter-family convention,
                # resolved through _draft_slot_ids.
                block_size = self._compute_block_size
                if (
                    self._lean_glue
                    and self._draft_slots_are_identity(draft_model, block_size, K)
                    and hidden_states_out.shape[0] == num_gens * block_size
                ):
                    # Lean glue: under shift_label with block_size == K the slot
                    # ids are arange(num_gens * K), so the gather is the identity.
                    gen_hidden_states = hidden_states_out
                else:
                    gen_gather_ids = self._draft_slot_ids(draft_model, num_gens, block_size, K)
                    # Shields only the last request: at block_size == K with
                    # shift_label off, slots run 1..K, so every request reads the
                    # next one's slot 0 and the last overruns. Degrades, never raises.
                    gen_gather_ids = gen_gather_ids.clamp(max=hidden_states_out.shape[0] - 1)
                    gen_hidden_states = hidden_states_out[gen_gather_ids]
                vocab_parallel = self._vocab_parallel
                if (
                    vocab_parallel is not None
                    and vocab_parallel.draft_tokens is not None
                    and not spec_metadata.wants_advanced_draft_sampling
                ):
                    # Greedy draft tokens straight from this rank's vocab shard
                    # of the block logits, bit-identical to refining the
                    # gathered logits and taking the per-position argmax.
                    local_block = vocab_parallel.head.local_logits(gen_hidden_states)
                    gen_draft_tokens = vocab_parallel.draft_tokens(
                        draft_model, local_block.view(num_gens, K, -1), inputs
                    )
                    vocab_size = vocab_parallel.head.vocab_size
                else:
                    # A model's one-launch head + refinement, or None for the
                    # stock lines below.
                    gen_logits = self._try_fused_draft_head_and_refine(
                        draft_model,
                        gen_hidden_states,
                        attn_metadata,
                        inputs,
                        spec_metadata,
                        num_gens,
                        K,
                    )
                    logits_refined = gen_logits is not None
                    if gen_logits is None:
                        gen_logits = draft_model.logits_processor(
                            gen_hidden_states, draft_model.lm_head, attn_metadata, True
                        )
                        # The drafter shares the target's LM head but not its logits
                        # processor, so apply the transform its config declares,
                        # before any refinement: a DSpark Markov bias is added to
                        # the transformed logits.
                        gen_logits = draft_model.apply_draft_logit_transform(gen_logits)

                        vocab_size = gen_logits.shape[-1]
                        gen_logits = gen_logits.reshape(num_gens, K, vocab_size)

                    gen_draft_tokens, vocab_size = self._sample_block_draft_tokens(
                        draft_model,
                        gen_logits,
                        gen_hidden_states,
                        inputs,
                        spec_metadata,
                        num_contexts,
                        batch_size,
                        logits_refined=logits_refined,
                    )

                # Opt-in confidence-calibration recording (env-gated). The
                # confidence values come from an optional provider on the
                # recorder (None by default -> no calibration rows collected;
                # see accept_stats.py). Guarded off for CUDA-graph batches
                # and d2t vocab-mapped drafters.
                if (
                    self._accept_stats is not None
                    and self._accept_stats.confidence_provider is not None
                    and not spec_metadata.is_cuda_graph
                    and not torch.cuda.is_current_stream_capturing()
                    and spec_metadata.request_ids is not None
                    and self._d2t is None
                ):
                    self._accept_stats.record_draft_confidence(
                        spec_metadata.request_ids[num_contexts:batch_size],
                        draft_model,
                        gen_hidden_states.reshape(num_gens, K, -1),
                        inputs["first_prev_tokens"],
                        gen_draft_tokens,
                    )

                self._on_block_drafted(
                    draft_model,
                    num_contexts,
                    gen_hidden_states.reshape(num_gens, K, -1),
                    inputs["first_prev_tokens"],
                    gen_draft_tokens,
                )

        else:
            gen_draft_tokens = torch.empty((0, K), dtype=torch.int32, device="cuda")

        # Context requests are not drafted by the block worker (zero placeholder
        # token); fill their draft-prob slot rows with a one-hot placeholder so
        # they are a legal distribution when they become gen requests next iter.
        gen_vocab = vocab_size if num_gens > 0 else None
        self.write_context_onehot_draft_probs(spec_metadata, num_contexts, num_gens, K, gen_vocab)

        if num_contexts > 0 and num_gens > 0:
            ctx_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
            next_draft_tokens = torch.cat([ctx_draft_tokens, gen_draft_tokens], dim=0)
        elif num_contexts > 0:
            next_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
        else:
            next_draft_tokens = gen_draft_tokens

        self._restore_attn_metadata_from_spec_dec(attn_metadata)
        self._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

        self._rollback_guided_decoder_after_verify(num_accepted_tokens)

        next_new_tokens = self._prepare_next_new_tokens(
            accepted_tokens,
            next_draft_tokens,
            spec_metadata.batch_indices_cuda,
            batch_size,
            num_accepted_tokens,
        )

        # Restore context lengths after warmup; real runs keep the updates.
        if is_warmup:
            self._restore_ctx_len_device()
            self._restore_ctx_len_host()
            self._restore_warmup_state()
        self._ctx_len_restore_pending = False

        return {
            # The gathered float32 target logits, or this rank's vocab shard
            # when the target tokens were selected from it.
            "logits": raw_logits,
            "logits_vocab_shard": logits_vocab_shard,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }

    def _save_warmup_state(self) -> None:
        """Hook run before a warmup forward drafts.

        The context lengths are saved by the caller; a subclass saves any other
        state the forward writes. A no-op here.
        """

    def _restore_warmup_state(self) -> None:
        """Hook run after a warmup forward: undo what :meth:`_save_warmup_state` saved."""

    def _on_block_drafted(
        self,
        draft_model,
        num_contexts: int,
        block_hidden: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Hook run once the generation requests' next block is drafted.

        ``block_hidden`` is the block output at the K draft slots
        (``[num_gens, K, hidden]``), ``first_prev_tokens`` each request's
        anchor and ``draft_tokens`` the ``[num_gens, K]`` proposals. A no-op
        here; a drafter family with a confidence head scores the block.
        """

    def _gen_target_rows(
        self,
        captured_hs: torch.Tensor,
        spec_metadata: SpecMetadata,
        gen_start: int,
        num_gens: int,
    ) -> torch.Tensor:
        """The ``K + 1`` captured target rows of every generation request, request-major.

        A ragged verify step packs fewer rows per request; a request's rows
        past its window then repeat its last one. Their context K/V is never
        stored, since no more tokens are accepted than were verified.
        """
        width = self._draft_tokens_per_req
        if not getattr(spec_metadata, "is_ragged_verify", False):
            return captured_hs[gen_start : gen_start + num_gens * width]
        first = gen_start + spec_metadata.qo_indptr[:num_gens].long()
        last = spec_metadata.verify_lens[:num_gens].long() - 1
        offsets = torch.arange(width, dtype=torch.long, device=first.device)
        rows = first.unsqueeze(1) + torch.minimum(offsets.unsqueeze(0), last.unsqueeze(1))
        return captured_hs.index_select(0, rows.reshape(-1))

    def _draft_block_width(self, draft_model) -> int:
        """Block slots the draft forward must compute for K draft tokens.

        Plain DFlash reads slots 1..K, so slot 0 is pure overhead and the
        forward needs K+1. Families whose slot convention differs override
        this alongside :meth:`_draft_slot_ids` — the two must agree, since
        the width bounds the slots the gather is allowed to name.
        """
        return self.block_width_for(self.spec_config)

    @staticmethod
    def block_width_for(spec_config) -> int:
        """Block slots a worker of this family computes for ``spec_config``."""
        return spec_config.max_draft_len + 1

    def _draft_slot_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int
    ) -> torch.Tensor:
        """Block-output slots whose hidden states produce the K draft logits.

        Plain DFlash uses the K2.7 convention: mask slots 1..K. Drafter
        families with another convention override this — see
        :meth:`DSparkWorker._draft_slot_ids` for the shift_label
        variant, which reads slots 0..K-1 instead.
        """
        return dflash_draft_slot_ids(num_gens, block_size, num_draft_tokens, False, device="cuda")

    def _draft_slots_are_identity(
        self, draft_model, block_size: int, num_draft_tokens: int
    ) -> bool:
        """Whether :meth:`_draft_slot_ids` is ``arange(num_gens * block_size)``.

        Never for plain DFlash, whose slots run 1..K.
        """
        return False

    def _try_fused_draft_head_and_refine(
        self, draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
    ):
        """A model's one-launch draft head and block refinement, or None (the stock lines run).

        Returns the ``[num_gens, k, vocab]`` block logits exactly as the logits processor,
        ``apply_draft_logit_transform`` and :meth:`_refine_block_logits` give them for
        ``hidden``. A worker subclass of a model that ships such a kernel overrides it.
        """
        return None

    def _draft_block_embedding(
        self,
        draft_model,
        bonus: torch.Tensor,
        mask_token_id: int,
        block_size: int,
        trained_mask_embedding: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The drafter's input block per request, ``[len(bonus), block_size, hidden]``.

        The accepted anchor token, then mask tokens, through the drafter's token
        embedding (:func:`dflash_noise_block_embedding`). A subclass whose drafter
        embeds its block otherwise overrides this.
        """
        return dflash_noise_block_embedding(
            draft_model.draft_model_full.model.embed_tokens,
            bonus,
            mask_token_id,
            block_size,
            trained_mask_embedding,
        )

    def _draft_block_forward(self, draft_model, attn_metadata, **block_inputs) -> torch.Tensor:
        """Run the drafter's block forward over this step's generation requests.

        A subclass whose drafter's forward depends on the step's attention metadata
        overrides this.
        """
        return draft_model.dflash_forward(**block_inputs)

    def _refine_block_logits(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        inputs: dict,
        spec_metadata,
    ) -> torch.Tensor:
        """Refine the block logits between the draft forward and sampling.

        Plain DFlash proposes the backbone's logits unchanged. Drafter
        families carrying extra heads override this — see
        :meth:`DSparkWorker._refine_block_logits` for the Markov
        intra-block bias.
        """
        return gen_logits

    def _sample_block_draft_tokens(
        self,
        draft_model: nn.Module,
        gen_logits: torch.Tensor,
        gen_hidden_states: torch.Tensor,
        inputs: dict,
        spec_metadata: SpecMetadata,
        num_contexts: int,
        batch_size: int,
        logits_refined: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Turn the raw ``[num_gens, K, vocab]`` block logits into ``[num_gens, K]`` int32 drafts.

        Also returns the vocab width of the logits the stored proposals use.
        Plain DFlash refines the logits (:meth:`_refine_block_logits`, the
        DFlash 2 candidate scorers) and draws every position with the shared
        block sampler; a family whose positions condition on the previous
        draft overrides this (``DSparkWorker``). ``logits_refined`` marks
        logits a model's fused head already refined
        (:meth:`_try_fused_draft_head_and_refine`), so the refinement is skipped.
        """
        num_gens, K = gen_logits.shape[:2]
        if not logits_refined:
            gen_logits = self._refine_block_logits(draft_model, gen_logits, inputs, spec_metadata)

        # DFlash 2: replace the independent per-position picks with one
        # coherent path through the block (absent for plain DFlash).
        if getattr(draft_model, "lilicorr", None) is not None:
            gen_logits = self._apply_lilicorr(
                draft_model,
                gen_logits,
                gen_hidden_states.reshape(num_gens, K, -1),
                inputs["lilicorr_anchor"],
                spec_metadata,
            )
        elif getattr(draft_model, "has_candidate_selector", False):
            gen_logits = self._apply_dflash2_selector(
                draft_model,
                gen_logits,
                gen_hidden_states.reshape(num_gens, K, -1),
                inputs["first_prev_tokens"],
                spec_metadata,
            )

        tokens = self.sample_draft_tokens(
            gen_logits, spec_metadata, batch_size, num_contexts=num_contexts
        )
        return tokens, gen_logits.shape[-1]

    def _apply_dflash2_selector(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        block_hidden_states: torch.Tensor,
        anchor_tokens: torch.Tensor,
        spec_metadata,
    ) -> torch.Tensor:
        """Replace DFlash's independent per-position picks with the DFlash 2
        candidate selector's chosen path.

        Returns full-vocab ``[num_gens, K, vocab]`` logits carrying only each
        position's top-k candidates, scored under the predecessor the walk
        settled on. Downstream sampling is unchanged and stays lossless: each
        row is the distribution its draft token was drawn from.

        The walk always chains through the greedy successor, so under sampling
        a draft token can differ from the predecessor the next position was
        scored under. That costs acceptance rate, not correctness.
        """
        selector = draft_model.candidate_selector
        candidate_ids, unary_logits, block_logits = self._dflash2_global_top_k(
            gen_logits,
            spec_metadata,
            top_k=selector.top_k,
            full_vocab=selector.predecessor_codebook.shape[0],
        )
        return draft_model.select_candidate_path(
            block_logits,
            candidate_ids,
            unary_logits,
            block_hidden_states,
            anchor_tokens.long(),
        )

    def _apply_lilicorr(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        draft_hidden: torch.Tensor,
        anchor_hidden: torch.Tensor,
        spec_metadata,
    ) -> torch.Tensor:
        if anchor_hidden is None:
            raise RuntimeError(
                "LiLiCorr requires the projected target row that predicted the anchor"
            )
        full_vocab = draft_model.config.vocab_size
        candidate_ids, unary_logits, block_logits = self._dflash2_global_top_k(
            gen_logits, spec_metadata, draft_model.lilicorr.candidate_topk, full_vocab
        )
        # Candidate features use probabilities normalized over the entire vocabulary,
        # including the mass outside top-k and on other tensor-parallel ranks.
        log_normalizer = torch.logsumexp(gen_logits.float(), dim=-1, keepdim=True)
        if gen_logits.shape[-1] != full_vocab:
            from ..distributed.ops import allgather

            log_normalizer = torch.logsumexp(
                allgather(log_normalizer, self.mapping, dim=-1), dim=-1, keepdim=True
            )
        proposal = draft_model.select_lilicorr_path(
            candidate_ids, unary_logits.float() - log_normalizer, draft_hidden, anchor_hidden
        )
        block_logits.fill_(float("-inf"))
        block_logits.scatter_(-1, candidate_ids, proposal.to(block_logits.dtype))
        return block_logits

    def _dflash2_global_top_k(
        self,
        gen_logits: torch.Tensor,
        spec_metadata,
        top_k: int,
        full_vocab: int,
    ):
        """Per-position global top-k candidates, and the tensor to score into.

        The selector indexes full-vocab codebooks, so candidate ids must be
        global. A vocab-sharded draft head is reduced by all-gathering only each
        rank's local (id, value) pairs — 2 * top_k per position instead of the
        whole vocabulary. Every rank then writes identical rows, so downstream
        sampling needs no further collective.

        Returns ``(candidate_ids, unary_logits, block_logits)``, where
        ``block_logits`` is ``gen_logits`` rewritten in place when it is already
        full-vocab (the common single-rank case) and a fresh tensor otherwise.
        """
        shard = gen_logits.shape[-1]
        if shard == full_vocab:
            unary_logits, candidate_ids = torch.topk(gen_logits, top_k, dim=-1)
            return candidate_ids, unary_logits, gen_logits

        mapping = self.mapping
        if not (
            self._draft_logits_are_sharded(gen_logits, spec_metadata)
            and mapping is not None
            and shard * mapping.tp_size == full_vocab
        ):
            raise NotImplementedError(
                f"DFlash 2 candidate selection needs the drafter's full vocab "
                f"({full_vocab}) or a plain TP column shard of it; got draft "
                f"logits of width {shard}."
            )

        from ..distributed.ops import allgather

        local_values, local_ids = torch.topk(gen_logits, top_k, dim=-1)
        local_ids = local_ids + mapping.tp_rank * shard
        # Interleaved (id, value) pairs, matching _get_local_max_and_combined.
        combined = torch.stack([local_ids.float(), local_values.float()], dim=-1).flatten(-2)
        gathered = allgather(combined, mapping, dim=-1)
        unary_logits, selected = torch.topk(gathered[..., 1::2], top_k, dim=-1)
        candidate_ids = gathered[..., 0::2].gather(-1, selected).long()
        block_logits = gen_logits.new_full((*gen_logits.shape[:-1], full_vocab), float("-inf"))
        return candidate_ids, unary_logits, block_logits

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
        total_target_tokens: int = 0,
    ):
        """Prepare inputs for DFlash's draft forward.

        For gen requests, builds:
        - noise_embedding: token embeddings for [accepted + mask] tokens
        - query_positions: position IDs for the query tokens
        - num_ctx_per_req: per-request context length in the pool
        - ctx_k_cache / ctx_v_cache / ctx_cache_batch_idx: slot-indexed
          views of the persistent per-layer K/V pool.
        """
        num_contexts = attn_metadata.num_contexts
        batch_size = attn_metadata.num_seqs
        num_gens = batch_size - num_contexts

        # Resolve mask_token_id and block_size once, cache for subsequent calls
        if self._resolved_mask_token_id is None:
            if (
                hasattr(self.spec_config, "mask_token_id")
                and self.spec_config.mask_token_id is not None
            ):
                self._resolved_mask_token_id = self.spec_config.mask_token_id
            elif hasattr(draft_model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.mask_token_id
            elif hasattr(draft_model.model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.model.mask_token_id
            else:
                raise ValueError(
                    "DFlash requires mask_token_id to be set. Please set it in DFlashDecodingConfig "
                    "or ensure the draft model config has 'dflash_config.mask_token_id' or 'mask_token_id'."
                )
        mask_token_id = self._resolved_mask_token_id

        hidden_dim = (
            spec_metadata.hidden_size if spec_metadata.hidden_size > 0 else hidden_states.shape[-1]
        )
        lilicorr_anchor = None
        # The drafter's own trained mask row, if it kept one for the mask id in use.
        trained_mask_embedding = (
            getattr(draft_model, "mask_token_embedding", None)
            if mask_token_id == getattr(draft_model, "mask_token_id", None)
            else None
        )

        if num_gens > 0 and self._fused_gen_prepare_applies(spec_metadata):
            return self._prepare_paged_latent_gen_inputs(
                accepted_tokens,
                num_accepted_tokens,
                attn_metadata,
                spec_metadata,
                draft_model,
                total_target_tokens,
                mask_token_id,
                trained_mask_embedding,
            )

        if num_gens > 0:
            gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
            gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]

            total_tokens_per_req = self._draft_tokens_per_req  # K+1
            K = spec_metadata.runtime_draft_len

            # Get captured multi-layer hidden states from spec_metadata
            captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
            has_target_features = captured_hs is not None and callable(
                getattr(draft_model, "project_target_hidden", None)
            )

            # Use cached block_size (resolved once on first call)
            block_size = self._compute_block_size
            query_tokens_per_req = block_size

            # Get slots for gen requests from pre-computed mapping
            slots = self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens]
            gen_rows_out = torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
            )

            K_plus_1 = K + 1
            offsets_kp1 = torch.arange(K_plus_1, dtype=torch.long, device="cuda")

            # A model's one-launch step inputs (enable_fused_drafter_inputs): the
            # same bonus, positions and noise block as the stock lines below.
            fused_inputs = (
                self._fused_drafter_inputs(
                    draft_model.draft_model_full.model.embed_tokens,
                    gen_accepted_tokens,
                    gen_num_accepted,
                    slots,
                    self._ctx_len,
                    self._max_ctx,
                    mask_token_id,
                    trained_mask_embedding,
                    query_tokens_per_req,
                    K_plus_1,
                )
                if self._fused_drafter_inputs is not None
                else None
            )
            if fused_inputs is not None:
                bonus, query_position_ids, ctx_position_ids, noise_embed_2d = fused_inputs
                ctx_len_gen = None
            else:
                bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
                bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()

                ctx_len_gen = self._ctx_len[slots]
                j_block = torch.arange(query_tokens_per_req, dtype=torch.long, device="cuda")

                # _ctx_len is clamped to _max_ctx only AFTER this step's accepted
                # tokens are folded in (see the update below), so the running length
                # used here has to be clamped on its own -- otherwise a request that
                # already sits at the ceiling indexes num_accepted positions past
                # any position the sequence can legitimately reach.
                ctx_len_now = (ctx_len_gen + gen_num_accepted.long()).clamp_(max=self._max_ctx)
                query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
                ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)

                noise_embed_2d = self._draft_block_embedding(
                    draft_model, bonus, mask_token_id, query_tokens_per_req, trained_mask_embedding
                )

            # Accumulate new accepted features into context buffers
            fused_num_ctx = None
            if has_target_features:
                gen_start = attn_metadata.num_ctx_tokens
                # The K+1 target rows per gen req are the full set we need to project.
                gen_hs = self._gen_target_rows(captured_hs, spec_metadata, gen_start, num_gens)
                gen_hs_to_project = gen_hs.reshape(-1, gen_hs.shape[-1])
                projected_to_store = draft_model.project_target_hidden(gen_hs_to_project)
                if getattr(draft_model, "lilicorr", None) is not None:
                    # The last accepted output is predicted by the corresponding input
                    # row; the newly committed token itself has no target row yet.
                    projected_rows = projected_to_store.reshape(num_gens, K_plus_1, -1)
                    lilicorr_anchor = last_accepted_hidden(projected_rows, gen_num_accepted)
                # enable_int32_accept_counts: the fused store / advance take the
                # int32 counts as they are; the stock lines convert on first use.
                int32_counts = self._int32_accept_counts is not None
                fused_counts = gen_num_accepted if int32_counts else gen_num_accepted.long()
                gen_num_accepted_long = None if int32_counts else fused_counts
                # A model's fused store (enable_fused_ctx_store) first derives each
                # row's column from its position itself (the stock clamp below), so
                # the column glue runs only when it declines.
                fused_stored = False
                if self._fused_ctx_store is not None and self._ctx_paged:
                    bound = self._ctx_block_tables is not None
                    fused_stored = self._fused_ctx_store(
                        draft_model,
                        projected_to_store.to(self._ctx_kv_buf[0].dtype),
                        ctx_position_ids.long().reshape(-1),
                        fused_counts,
                        gen_rows_out if bound else slots,
                        None,
                        self._ctx_block_tables if bound else self._ctx_page_table,
                        self._ctx_kv_buf,
                        K + 1,
                        capacity_counts=self._ctx_block_counts if bound else None,
                        max_col=None if bound else self._max_ctx - 1,
                    )
                if not fused_stored:
                    if gen_num_accepted_long is None:
                        gen_num_accepted_long = gen_num_accepted.long()
                    if ctx_len_gen is None:
                        ctx_len_gen = self._ctx_len[slots]
                    col_idx = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
                    write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
                    if self._ctx_block_tables is not None:
                        # Bound by what the manager handed THIS request: the masked
                        # entries below are still written (fixed-size, for graph
                        # safety) and a placeholder page resolves to another's.
                        gen_capacity = self._ctx_block_counts[gen_rows_out] * self._ctx_page_size
                        col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(
                            min=0
                        )
                    else:
                        col_idx = col_idx.clamp(max=self._max_ctx - 1)

                    # Fixed-size writes for CUDA graph compatibility:
                    # Write ALL entries but zero out invalid ones. Invalid
                    # writes land at clamped column indices beyond valid
                    # _ctx_len range, so they're harmless.
                    slot_flat = slots.unsqueeze(1).expand(-1, K + 1).reshape(-1)
                    col_flat = col_idx.reshape(-1)
                    proj_flat = projected_to_store  # already [num_gens*(K+1), proj_dim]
                    pos_flat = ctx_position_ids.long().reshape(-1)
                    mask_1d = write_mask.reshape(-1)

                    # Fast path: store the pre-projected/pre-RoPE'd K/V.
                    # dflash_forward reads these directly via cache_batch_idx.
                    cache_dtype = (
                        self._ctx_kv_buf[0].dtype if self._ctx_paged else self._ctx_k_buf.dtype
                    )
                    # The fused store with the stock columns: the K / V epilogue,
                    # the accept mask and the paged write in one launch.
                    fused_stored = (
                        self._fused_ctx_store is not None
                        and self._ctx_paged
                        and self._fused_ctx_store(
                            draft_model,
                            proj_flat.to(cache_dtype),
                            pos_flat,
                            gen_num_accepted_long,
                            gen_rows_out if self._ctx_block_tables is not None else slots,
                            col_flat,
                            self._ctx_block_tables
                            if self._ctx_block_tables is not None
                            else self._ctx_page_table,
                            self._ctx_kv_buf,
                            K + 1,
                        )
                    )
                    if not fused_stored:
                        k_new, v_new = draft_model.precompute_context_kv(
                            proj_flat.to(cache_dtype), pos_flat
                        )
                        mask_bc = mask_1d.view(-1, 1, 1, 1).to(k_new.dtype)
                        k_new.mul_(mask_bc)
                        if v_new is not None:
                            v_new.mul_(mask_bc)
                        slot_long = slot_flat.long()
                        col_long = col_flat.long()
                        if self._ctx_paged:
                            if self._ctx_block_tables is not None:
                                # Batch positions of the gen requests, matching the
                                # per-request block table's row order.
                                rows_long = gen_rows_out.unsqueeze(1).expand(-1, K + 1).reshape(-1)
                            else:
                                rows_long = slot_long
                            self._store_context_kv_paged(k_new, v_new, rows_long, col_long)
                        else:  # VANILLA DFlash backend (FlashAttention)
                            self._ctx_k_buf[slot_long, :, col_long] = k_new
                            if v_new is not None:
                                self._ctx_v_buf[slot_long, :, col_long] = v_new

                # A model's one-launch advance + read view (enable_fused_ctx_advance):
                # the stock lines' context lengths and read rows, or None. Not for a
                # unified cache, whose read also checks the allocation below.
                if (
                    self._fused_ctx_advance is not None
                    and self._ctx_block_tables is not None
                    and not self._ctx_unified_cache
                ):
                    fused_num_ctx = self._fused_ctx_advance(
                        slots,
                        gen_rows_out,
                        fused_counts,
                        self._ctx_len,
                        self._max_ctx,
                        self._dummy_slot,
                        self._ctx_block_counts,
                        self._ctx_base_pages,
                        self._ctx_block_tables,
                        self._ctx_block_tables_read,
                        self._ctx_page_size,
                        block_size,
                    )
                if fused_num_ctx is None:
                    if gen_num_accepted_long is None:
                        gen_num_accepted_long = gen_num_accepted.long()
                    self._advance_ctx_len(slots, gen_num_accepted_long)

            # A model's fused advance (above) already gave the read lengths and rows.
            num_ctx_per_req_t = self._ctx_len[slots] if fused_num_ctx is None else fused_num_ctx
            ctx_page_table = self._ctx_page_table
            if fused_num_ctx is not None:
                ctx_page_table = self._ctx_block_tables_read
            elif self._ctx_block_tables is not None:
                # The write above clamps columns to the request's allocation, so
                # a context that outruns it has its tail written over the last
                # valid slot. Truncate what is advertised to match, or the read
                # attends that clobbered value -- or another request's page.
                allocated = dflash_allocated_ctx_limit(
                    self._ctx_block_counts, self._ctx_page_size, block_size
                )
                if self._ctx_unified_cache:
                    self._check_block_within_allocation(
                        num_ctx_per_req_t, allocated[gen_rows_out], block_size
                    )
                num_ctx_per_req_t = torch.minimum(num_ctx_per_req_t, allocated[gen_rows_out])
                # Pages below a slot's base hold no drafter K/V: the read
                # numbers from the base instead (dflash_rebased_ctx_view).
                # Writes above keep the absolute table.
                self._ctx_block_tables_read[gen_rows_out], num_ctx_per_req_t = (
                    dflash_rebased_ctx_view(
                        self._ctx_block_tables[gen_rows_out],
                        self._ctx_base_pages[slots],
                        num_ctx_per_req_t,
                        self._ctx_page_size,
                    )
                )
                ctx_page_table = self._ctx_block_tables_read
            noise_embedding = noise_embed_2d
            query_positions = query_position_ids.long()

            # Update seq_lens for gen requests to K+1 (the number of tokens
            # the target forward actually processed).
            attn_metadata._seq_lens_cuda[num_contexts : num_contexts + num_gens] = (
                total_tokens_per_req
            )
            attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = total_tokens_per_req
        else:
            noise_embedding = hidden_states.new_empty(0, 0, hidden_dim)
            query_positions = torch.empty(0, 0, dtype=torch.long, device="cuda")
            num_ctx_per_req_t = torch.empty(0, dtype=torch.long, device="cuda")
            slots = torch.empty(0, dtype=torch.long, device="cuda")
            gen_rows_out = slots
            bonus = torch.empty(0, dtype=torch.long, device="cuda")
            ctx_page_table = (
                self._ctx_block_tables_read
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            )

        return {
            "lilicorr_anchor": lilicorr_anchor,
            "noise_embedding": noise_embedding,
            "query_positions": query_positions,
            "num_ctx_per_req": num_ctx_per_req_t,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            # Slots index the private arena; the manager's block table is keyed
            # by batch position, so the drafter reads its own rows there.
            "ctx_cache_batch_idx": gen_rows_out if self._ctx_block_tables is not None else slots,
            # Anchor token per gen request (block slot 0): last accepted
            # token. The dspark Markov chain conditions its first step on it.
            "first_prev_tokens": bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            # The manager-bound table is the read view rebased per slot above.
            "ctx_page_table": ctx_page_table,
            "block_placement": None,
        }

    def _fused_gen_prepare_applies(self, spec_metadata) -> bool:
        """Whether :meth:`_prepare_paged_latent_gen_inputs` covers this step: a
        drafter it supports (``_paged_latent_prepare``), captured target
        features, drafting from all ``K + 1`` target tokens."""
        return (
            self._paged_latent_prepare
            # Shared allocations require the generic path's strict capacity
            # check; the fused preparation silently caps the context length.
            and not self._ctx_unified_cache
            and spec_metadata.runtime_draft_len + 1 == self._draft_tokens_per_req
            and spec_metadata.captured_hidden_states is not None
        )

    def _prepare_paged_latent_gen_inputs(
        self,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
        total_target_tokens: int,
        mask_token_id: int,
        trained_mask_embedding: Optional[torch.Tensor],
    ) -> dict:
        """:meth:`prepare_1st_drafter_inputs` for the generation requests of a
        step (context requests may precede them) whose drafter context is a
        paged single-latent cache.

        Same inputs and side effects (context latents stored, ``_ctx_len``
        advanced, ``seq_lens`` set) with the per-request bookkeeping in one
        kernel and the latent store of every layer in another; also places the
        block's own positions in the pages for the drafter's block decode.
        """
        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        width = self._draft_tokens_per_req
        block_size = self._compute_block_size
        prep = dflash_paged_latent_prepare(
            num_accepted_tokens,
            accepted_tokens,
            self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens],
            self._ctx_len,
            self._ctx_base_pages,
            self._ctx_block_counts,
            self._ctx_block_tables,
            attn_metadata._seq_lens_cuda,
            num_contexts,
            self._dummy_slot,
            self._max_ctx,
            self._ctx_page_size,
            block_size,
            width,
        )
        attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = width

        noise_embedding = dflash_noise_block_embedding(
            draft_model.draft_model_full.model.embed_tokens,
            prep.bonus,
            mask_token_id,
            block_size,
            trained_mask_embedding,
        )
        gen_start = attn_metadata.num_ctx_tokens
        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        gen_hs = self._gen_target_rows(captured_hs, spec_metadata, gen_start, num_gens)
        projected = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
        latent, _ = draft_model.precompute_context_kv(
            projected.to(self._ctx_kv_buf[0].dtype), prep.ctx_positions
        )
        store_context_latents(
            latent[:, :, 0],
            self._ctx_kv_buf,
            self._ctx_kv_ptrs,
            prep.store_pages,
            prep.store_offsets,
            prep.store_mask,
        )
        # The block decode reads each row shifted past the slot's base, as the
        # eager path's dflash_rebased_ctx_view; the kernel already placed the
        # block and advertised the context in those rebased positions.
        gen_rows = torch.arange(
            num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
        )
        self._ctx_block_tables_read[gen_rows] = dflash_rebased_ctx_rows(
            self._ctx_block_tables[gen_rows], prep.rebase_pages
        )
        return {
            "lilicorr_anchor": None,
            "noise_embedding": noise_embedding,
            "query_positions": prep.query_positions,
            "num_ctx_per_req": prep.num_ctx,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": gen_rows,
            "first_prev_tokens": prep.bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_block_tables_read,
            "block_placement": DraftBlockPlacement(
                prep.blk_pages, prep.blk_offsets, prep.blk_seq_lens, prep.blk_kv_bounds
            ),
        }
