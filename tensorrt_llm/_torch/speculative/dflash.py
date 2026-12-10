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
from typing import TYPE_CHECKING, Callable, List, Optional

import torch
from torch import nn

from tensorrt_llm._device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.custom_ops import inplace_slice_copy
from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends import AttentionMetadata
from ..modules.logits_processor import LogitsProcessor
from ..pyexecutor.input_commit import stage_or_copy, stage_scatter
from ..pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManager
from ..pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from ..pyexecutor.resource_manager import BaseResourceManager, ResourceManagerType
from ..pyexecutor.standalone_draft_cache import DraftHistoryUpdate
from .accept_stats import maybe_create_recorder
from .dflash_attention import (
    HelixDraftShard,
    get_dflash_paged_append,
    to_draft_fp8,
    validate_dflash_fa4_runtime,
    validate_dflash_trtllm_gen_runtime,
)
from .dspark_ar_sites import draft_ar_push_enabled, draft_embed_site
from .dspark_draft3 import draft3_glue_enabled
from .dspark_draft_gemm import draft_gemm
from .dspark_glue_kernels import (
    glue_fusion_enabled,
    kv_prepare_for_draft,
    next_new_tokens_and_rewind,
)
from .force_replay import apply_replay_drafts
from .interface import SpecMetadata, SpecWorkerBase
from .spec_tail_kernels import (
    BLOCK_TABLE_CHUNK,
    TAIL_V2_MAX_GENS,
    DraftBlockPlacement,
    ctx_side_stream_enabled,
    decode_draft_block_table,
    decode_draft_block_table_parallel,
    dflash_ctx_positions,
    dflash_paged_latent_prepare,
    fused_select_accept,
    kv_prepare_one_launch_enabled,
    kv_store_one_launch_enabled,
    store_context_latents,
    store_kv_planes,
    tail_v2_enabled,
    vocab_shard_embedding,
)
from .vocab_parallel import VocabParallelHead, VocabShardedLogits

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
) -> int:
    """Per-GPU bytes ``_lazy_init_ctx_buffers`` will allocate for the DFlash
    pooled-context K/V buffers.

    Mirrors the allocation exactly: ``max_batch_size + 1`` slots (one scratch
    slot for padding/warmup dummies), capacity ``max_ctx_len + block_size``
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
    num_slots = max_batch_size + 1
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

    required = compute_dflash_ctx_buffer_bytes(
        max_batch_size,
        max_ctx,
        block_size,
        num_layers,
        num_kv_heads_per_rank,
        head_dim,
        dtype_bytes=dtype_bytes,
        attention_backend=attention_backend,
    )
    if required <= memory_budget_bytes:
        return
    per_slot = required // (max_batch_size + 1)
    fitting = int(memory_budget_bytes // per_slot) - 1  # one slot is scratch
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
    message = (
        f"DFlash: the pooled-context K/V buffers for max_batch_size="
        f"{max_batch_size} need {required / gib:.2f} GiB per GPU, exceeding "
        f"{budget_desc} Size formula: "
        "2 (K and V) x (max_batch_size + 1 slots) x num_layers x "
        "(max_ctx + block_size) x kv_heads_per_rank x head_dim x dtype_bytes "
        f"= 2 x {max_batch_size + 1} x {num_layers} x ({max_ctx} + "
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
    embed_ids = torch.cat([bonus, mask_tok], dim=0)
    combined_embed = None
    if draft_ar_push_enabled() or glue_fusion_enabled("embed"):
        # TLLM_DSPARK_AR_PUSH or the glue piece "embed": owner-rank multicast of each token's row
        # instead of the all-reduce (bitwise the vocab-sharded lookup + all-reduce).
        combined_embed = draft_embed_site(embed_tokens, embed_ids)
    if combined_embed is None:
        # One lookup kernel when the embedding is vocab-sharded (same values).
        combined_embed = vocab_shard_embedding(embed_tokens, embed_ids)
    if combined_embed is None:
        combined_embed = embed_tokens(embed_ids)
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
    # captures only through fc -- a context-KV-only drafter. The projection is
    # bound before the first forward (bind_capture_projection); a drafter that
    # cannot provide one gets the plain capture buffer then.
    project_captures: bool = False
    projected_captures: Optional[torch.Tensor] = None

    def __post_init__(self):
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
        # Per captured layer, the fc column block ``project_captures`` multiplies by.
        self._capture_projection: Optional[List[torch.Tensor]] = None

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

    def bind_capture_projection(self, blocks: Optional[List[torch.Tensor]]) -> None:
        """Set the fc column blocks ``project_captures`` accumulates with.

        Called before every forward, so a reloaded fc weight is picked up. A
        no-op unless ``project_captures`` is set.

        Args:
            blocks: one ``[out_features, hidden_size]`` weight block per
                captured layer, in ``layers_to_capture`` order, such that the
                projection of the concatenated captures is
                ``sum_i hidden_i @ blocks[i].T`` (see
                ``DFlashForCausalLM.capture_projection_blocks``). None keeps
                the plain capture buffer.
        """
        if not self.project_captures or self.num_capture_layers == 0:
            return
        if blocks is None:
            self._capture_projection = None
            if self.captured_hidden_states is None:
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
        if self.projected_captures is None or self.projected_captures.shape[1] != out_features:
            self.projected_captures = torch.empty(
                (self.max_num_tokens, out_features), dtype=torch.float32, device="cuda"
            )
            logger.info(
                f"DFlash: projecting the captures of layers {self.layers_to_capture} "
                f"into an FP32 buffer of shape {tuple(self.projected_captures.shape)}"
            )
        self._capture_projection = list(blocks)

    def get_projected_captures(self, num_tokens: int) -> Optional[torch.Tensor]:
        """FP32 ``[num_tokens, out_features]`` fc of this forward's captures.

        None unless ``project_captures`` bound a projection; the captures are
        then in ``get_hidden_states`` instead.
        """
        if self._capture_projection is None:
            return None
        return self.projected_captures[:num_tokens]

    def prepare(self):
        assert self.request_ids is not None

        num_seqs = len(self.request_ids)
        self._batch_indices_buffer.update(torch.arange(num_seqs, dtype=torch.int))

        # Update slot mapping for DFlash context buffers
        worker = getattr(self, "_dflash_worker", None)
        if worker is not None and worker._ctx_buf_inited and not worker._has_unified_draft_cache():
            current = set(self.request_ids)
            evicted = {}
            for rid in list(worker._req_to_slot.keys()):
                if rid not in current:
                    slot = worker._req_to_slot.pop(rid)
                    evicted[slot] = 0
                    worker._req_ctx_pos.pop(rid, None)
                    worker._free_slots.append(slot)
            worker._write_ctx_len(evicted)

            # A disagg generation worker receives prompt KV instead of
            # prefilling, so _store_prefill_context -- the only other assigner --
            # never runs and every request would land on the dummy slot.
            num_contexts = max(0, len(self.request_ids) - self.num_generations)
            for rid in self.request_ids[num_contexts:]:
                if (
                    rid != ATTENTION_DP_DUMMY_REQUEST_ID
                    and rid < worker._graph_dummy_id_floor
                    and rid not in worker._req_to_slot
                ):
                    if worker._assign_slot(rid) is None:
                        # Not fatal -- spec dec is lossless, so the dummy-slot
                        # fallback only costs acceptance. Warn so it is not silent.
                        logger.warning(
                            f"DFlash: no free drafter slot for generation request {rid}; "
                            "it shares the dummy slot and will draft poorly."
                        )

            # Route unknown request IDs (cuda graph padding or warmup dummies)
            # to dummy slot to avoid corrupting real request's context
            mapping = torch.tensor(
                [worker._req_to_slot.get(rid, worker._dummy_slot) for rid in self.request_ids],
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
        i = self._layer_to_idx.get(layer_id)
        if i is None:
            return
        if self._capture_projection is not None:
            to_save = hidden_states + residual if residual is not None else hidden_states
            block = self._capture_projection[i]
            to_save = to_save.to(block.dtype)
            out = self.projected_captures[: to_save.shape[0]]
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
            if self.project_captures:
                raise RuntimeError(
                    "DFlash: project_captures needs bind_capture_projection before the "
                    "first forward."
                )
            return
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

    # Whether _prepare_paged_latent_gen_inputs serves a drafter with separate K
    # and V pages; decided with the pool binding (a class default, so a worker
    # built without __init__ takes the eager path).
    _paged_kv_prepare = False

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
        self._ctx_position_offset = None
        self._managed_cache_bindings = {}
        self._managed_request_ids = ()
        self._managed_snapshot_slots: Optional[torch.Tensor] = None
        # Host shadows of _ctx_len and of each request's prompt progress.
        self._ctx_len_host = None
        self._req_ctx_pos = {}
        # Decode the manager draft pool's device block offsets instead of
        # building the table on the host (see _refresh_unified_block_tables).
        self._device_draft_tables = False
        self._draft_table_checks_left = 0
        # Snapshot for rolling back in-place _ctx_len updates when a forward
        # fails (or after warmup). See _ensure_spec_dec_state_restored.
        self._saved_ctx_len = None
        self._saved_ctx_position_offset = None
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
        # [L] int64 base addresses of the per-layer pools (the manager's views or
        # the private arena's layers).
        self._ctx_kv_ptrs = None
        # Whether a generation step's drafter inputs can be prepared by
        # _prepare_paged_latent_gen_inputs; decided with the pool binding.
        self._paged_latent_prepare = False
        self._paged_kv_prepare = False
        # The manager _ctx_kv_buf is borrowed from, so a swap can be detected.
        self._ctx_kv_manager = None
        # Static per-slot page table for the private arena. When bound to the
        # manager it is replaced by _ctx_block_tables, refreshed per iteration.
        self._ctx_page_table = None
        self._ctx_block_tables = None  # [max_batch+1, max_blocks_per_seq] int32
        self._ctx_block_indptr = None
        # Pages the manager handed this request, per batch row. Saturates at
        # the table width on the default backend -- dflash_allocated_ctx_limit.
        self._ctx_block_counts = None
        # Host copy of _ctx_block_counts' first rows when this iteration's
        # counts were built on the host (unified draft cache); None when only
        # the device has them.
        self._ctx_block_counts_host = None
        # Fused tail (tail_v2_enabled): per-chunk block counts of the parallel table decode.
        self._ctx_block_partial = None
        self._ctx_pool_idx = 0
        self._ctx_block_divisor = 1  # encoded offset -> raw pool block index
        # Unified draft pool under Helix: draft pages per ledger block, and
        # their offsets within it (see _init_unified_draft_tables).
        self._ctx_page_expansion = 1
        self._ctx_subpage_offsets = None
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
        self._dflash_attention_backend = spec_config.attention_backend
        # Set by bind_target_lm_head.
        self._vocab_parallel: Optional[VocabParallelSelection] = None
        # Set by set_target_model and set_draft_model.
        self._target_model_ref: Optional[weakref.ref] = None
        self._draft_model_ref: Optional[weakref.ref] = None

        # Glue fusion (glue_fusion_enabled): the step's remaining bookkeeping chains run as the
        # fused kernels of dspark_glue_kernels (same values).
        self._glue = {
            piece: glue_fusion_enabled(piece) for piece in ("kv", "next", "gather", "spec_meta")
        }
        # Per-shape constant block gather ids (built outside graph capture).
        self._gather_id_cache = {}
        # Set per forward: the draft forward reads none of the target's attention metadata
        # (a single-latent MLA drafter on its own paged context pool and kernels).
        self._draft_reads_no_attn_metadata = False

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

        # type(self), not a literal: DSparkWorker does not override
        # __init__, so a hardcoded name reports the base class and the log
        # cannot evidence which worker a run actually used.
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
        self._helix_mapping = getattr(draft_model, "_helix_mapping", None)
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

    def _helix_shard(self) -> Optional[HelixDraftShard]:
        """This rank's share of the context pages when the drafter is helix-sharded."""
        helix = getattr(self, "_helix_mapping", None)
        if helix is None:
            return None
        return HelixDraftShard(helix.cp_size, helix.cp_rank, self._ctx_page_size)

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
        samples = (
            not self.spec_config.use_rejection_sampling
            and self.spec_config.advanced_sampling_mode == AdvancedSamplingMode.NO_TOPK_NO_TOPP
        )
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
            samples=samples,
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
            self.bind_draft_lm_head(self._draft_model_ref())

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

    def _local_draft_tokens(self, draft_model) -> Optional[VocabParallelDraftTokens]:
        """How greedy draft tokens come from the drafter's own full-vocab LM head
        output on this rank when there is no vocab-parallel selection (e.g. under
        attention DP), or None for the logits path. Plain DFlash has none."""
        del draft_model
        return None

    def _argmax_block_tokens(
        self, draft_model, local_block: torch.Tensor, inputs: dict
    ) -> torch.Tensor:
        del draft_model, inputs
        num_gens, block_len, shard = local_block.shape
        return self._vocab_parallel.head.argmax(
            local_block.reshape(-1, shard), out_dtype=torch.int32
        ).view(-1, block_len)

    def get_draft_kv_cache_manager(
        self, resource_manager: Optional["ResourceManager"]
    ) -> Optional[BaseResourceManager]:
        if resource_manager is not None:
            manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
            if bool(getattr(manager, "draft_layer_ids", ())):
                return manager
        return super().get_draft_kv_cache_manager(resource_manager)

    def _has_unified_draft_cache(self) -> bool:
        return bool(getattr(self._ctx_kv_manager, "draft_layer_ids", ()))

    def _prepare_managed_history(self, request_ids: list[int]) -> list[int]:
        """Restore newly resident histories without rewinding overlapping iterations."""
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
                # The slot's length reset joins this step's one upload of ``updates``.
                self._assign_slot(request_id, updates=updates)
            slot = self._req_to_slot.get(request_id)
            if slot is not None:
                cache = self._ctx_kv_manager.kv_cache_map[request_id]
                if self._managed_cache_bindings.get(request_id) is cache:
                    continue
                history = self._ctx_kv_manager.get_draft_history(request_id)
                updates[slot] = history.valid_length if history is not None else 0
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
        stage_or_copy(
            self._managed_snapshot_slots[: len(self._managed_request_ids)],
            torch.tensor(
                [self._req_to_slot[request_id] for request_id in self._managed_request_ids],
                dtype=torch.long,
                device="cpu",
                pin_memory=prefer_pinned(),
            ),
        )
        return restore_rows

    def _gather_managed_context(self, request_ids: list[int], restore_rows: list[int]) -> None:
        """Refresh VANILLA's dense staging; manager pages remain authoritative."""
        # A drafter that reads the pages itself (MLA) has no dense staging.
        if self._dflash_attention_backend != "VANILLA" or self._ctx_k_buf is None:
            return
        for row in restore_rows:
            request_id = request_ids[row]
            slot = self._req_to_slot.get(request_id)
            if slot is None:
                continue
            length = self._ctx_len_host[slot]
            positions = torch.arange(length, device=self._ctx_k_buf.device)
            pages = self._ctx_block_tables[row, positions // self._ctx_page_size].long()
            offsets = positions % self._ctx_page_size
            for layer_idx, pool in enumerate(self._ctx_kv_buf):
                self._ctx_k_buf[slot, layer_idx, :length] = pool[pages, 0, :, offsets, :]
                self._ctx_v_buf[slot, layer_idx, :length] = pool[pages, 1, :, offsets, :]

    def prepare_managed_draft_cache(
        self, draft_model, spec_metadata, attn_metadata, resource_manager
    ) -> None:
        """Refresh managed inputs before eager execution, capture, or graph replay."""
        if isinstance(spec_metadata, DFlashSpecMetadata) and spec_metadata.project_captures:
            # Before the target forward: its capture hooks multiply by these.
            spec_metadata.bind_capture_projection(
                draft_model.capture_projection_blocks(spec_metadata.num_capture_layers)
            )
        manager = self.get_draft_kv_cache_manager(resource_manager)
        if not getattr(manager, "draft_layer_ids", ()):
            return
        self._lazy_init_ctx_buffers(draft_model, spec_metadata, attn_metadata, manager)
        spec_metadata._dflash_worker = self
        restore_rows = self._prepare_managed_history(spec_metadata.request_ids)
        self._refresh_ctx_block_tables(
            attn_metadata, attn_metadata.num_seqs, spec_metadata.request_ids
        )
        self._gather_managed_context(spec_metadata.request_ids, restore_rows)

    def _write_slot_values(self, target: torch.Tensor, values: dict[int, int]) -> None:
        """Scatter a slot-to-value mapping into a device tensor with one upload."""
        if not values:
            return
        slots, vals = zip(*values.items())
        if stage_scatter(target, slots, vals):
            return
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

    def snapshot_managed_draft_history(self) -> DraftHistoryUpdate | None:
        """Queue iteration-owned readback; the executor publishes after completion."""
        if not self._has_unified_draft_cache() or not self._managed_request_ids:
            return None
        # Preparation, forward, snapshot gathers and the next preparation run
        # on the execution stream, so its next upload cannot overtake this read.
        slots = self._managed_snapshot_slots[: len(self._managed_request_ids)]
        lengths = self._ctx_len[slots]
        positions = lengths + self._ctx_position_offset[slots]
        return DraftHistoryUpdate.capture(
            self._ctx_kv_manager,
            self._managed_request_ids,
            torch.stack((lengths, positions), dim=1),
        )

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

    def _managed_ctx_pool(
        self,
        draft_kv_cache_manager: BaseResourceManager | None,
        L: int,
        nkv: int,
        hd: int,
        dtype: torch.dtype,
        kv_factor: int = 2,
    ) -> list[torch.Tensor] | None:
        """Per-layer views of the draft KV cache manager's pool, or None.

        The manager's buffer accessor supplies the same per-layer HND shape
        as the private arena. Unified storage uses ``get_draft_buffers`` and
        requires the pool to match the drafter and the manager's page size;
        legacy storage uses ``get_buffers`` and may fall back to the arena.

        A list, not one stacked tensor: only the two consumers that index it by
        layer need it, and the two managers disagree on what a stack would mean.
        V1 slices one page-major allocation, so the layers are strided views of
        a shared storage; V2 wraps each layer's pool base address in its own
        tensor. Everything downstream indexes ``[layer_idx]`` first anyway.

        Note the page count is not the drafter's to interpret: a V2 view spans
        the whole interleaved pool, not this layer's slice, so only shape[1:] is
        checked here. Legacy offsets are settled in _init_ctx_block_offsets;
        unified storage supplies draft block indices directly.
        """
        if draft_kv_cache_manager is None:
            # No separate draft KV cache. Attention DP alone does NOT disable
            # it: _util.py skips that bail for an external drafter, which is
            # what DSpark is, so this drafter does get a manager under DP.
            return None
        unified = bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
        get_buffers = (
            draft_kv_cache_manager.get_draft_buffers
            if unified
            else draft_kv_cache_manager.get_buffers
        )
        layers = [get_buffers(i, kv_layout="HND") for i in range(L)]
        base = layers[0]
        page_size = draft_kv_cache_manager.tokens_per_block if unified else base.size(-2)
        # kv_factor 1 is the MLA drafter's SELFKONLY pool: one latent, no V.
        expected = (kv_factor, nkv, page_size, hd)
        # A unified pool may store the drafter's K/V in FP8; writes convert.
        allowed_dtypes = (dtype, torch.float8_e4m3fn) if unified else (dtype,)
        for i, layer in enumerate(layers):
            if tuple(layer.shape[1:]) != expected or layer.dtype not in allowed_dtypes:
                if unified:
                    raise ValueError(
                        "Unified DSpark draft pool does not match the drafter KV layout"
                    )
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

    def _init_ctx_block_offsets(self, draft_kv_cache_manager, pool, L, nkv, hd, page_size) -> bool:
        """Validate the legacy pool layout and resolve its offset decode constant.

        ``kv_cache_block_offsets`` entries are ``pool_block_index *
        num_pool_layers * kv_factor`` plus the K/V field index. What that has to
        be divided by to index a ``get_buffers`` view depends on the manager --
        see the stride check below; attention_backend/utils.py hardcodes the V1
        divisor and is not a general contract.
        """
        mgr = draft_kv_cache_manager
        pool_mapping = mgr.kv_cache_pool_mapping
        layer_offset = mgr.layer_offsets[0]
        self._ctx_pool_idx = int(pool_mapping[layer_offset, 0])
        num_pool_layers = int((pool_mapping[:, 0] == self._ctx_pool_idx).sum())
        if num_pool_layers != L:
            logger.warning(
                f"DFlash: draft KV pool {self._ctx_pool_idx} spans {num_pool_layers} layers but "
                f"the drafter has {L}; using the private ctx arena."
            )
            return False
        # V1 slices a page-major pool, so stride(0) spans every layer; V2 wraps
        # the layer base in a dense view over interleaved pages, so stride(0) is
        # one layer slot. Guessing wrong is silent: acceptance quietly drops.
        layer_block_elems = mgr.kv_factor * nkv * page_size * hd
        stride0 = pool[0].stride(0)
        if stride0 == layer_block_elems:
            self._ctx_block_divisor = mgr.kv_factor
        elif stride0 == num_pool_layers * layer_block_elems:
            self._ctx_block_divisor = num_pool_layers * mgr.kv_factor
        else:
            logger.warning(
                f"DFlash: draft KV pool layer stride {stride0} matches neither V1's "
                f"page-major slice ({num_pool_layers * layer_block_elems}) nor V2's "
                f"interleaved view ({layer_block_elems}); using the private ctx arena "
                f"rather than guessing block indices."
            )
            return False
        logger.info(
            f"DFlash: ctx block offsets pool_idx={self._ctx_pool_idx}, "
            f"divisor={self._ctx_block_divisor}, view_pages={pool[0].size(0)}"
        )
        return True

    def _init_ctx_block_tables(self, num_slots: int, max_blocks: int) -> None:
        self._ctx_block_tables = torch.zeros(
            (num_slots, max_blocks), dtype=torch.int32, device="cuda"
        )
        self._ctx_block_indptr = torch.arange(
            0, (num_slots + 1) * max_blocks, max_blocks, dtype=torch.int32, device="cuda"
        )
        self._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_block_partial = torch.zeros(
            num_slots * ((max_blocks + BLOCK_TABLE_CHUNK - 1) // BLOCK_TABLE_CHUNK),
            dtype=torch.int32,
            device="cuda",
        )
        logger.info(f"DFlash: ctx block tables {tuple(self._ctx_block_tables.shape)}")

    def _refresh_ctx_block_tables(
        self, attn_metadata, num_seqs: int, request_ids: list[int] | None = None
    ) -> bool:
        """Decode this iteration's draft block table into the persistent buffer.

        In place and fixed-shape so a captured graph keeps reading the same
        tensor. Returns False when there is no table to fill, i.e. every path
        that stayed on the private arena.
        """
        self._ctx_block_counts_host = None
        if self._ctx_block_tables is None or num_seqs <= 0:
            return False
        if self._has_unified_draft_cache():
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
            self._ctx_block_counts_host = counts
            self._ctx_block_counts[:num_seqs].copy_(
                torch.tensor(
                    counts,
                    dtype=torch.long,
                    device="cpu",
                    pin_memory=prefer_pinned(),
                ),
                non_blocking=True,
            )
            return True
        src = getattr(attn_metadata, "draft_kv_cache_block_offsets", None)
        if src is None:
            # The table is bound but unfillable. Leaving it at zeros would send
            # every request's every layer to pool block 0 -- silently.
            raise RuntimeError(
                "DFlash: bound to the draft KV pool but "
                f"{type(attn_metadata).__name__} carries no "
                "draft_kv_cache_block_offsets this iteration."
            )
        # Field 0 of the K/V pair: both name the same block for a kv_factor=2
        # pool, and the drafter addresses blocks, not planes. The block count
        # is taken before the clamp erases the placeholders; it is informative
        # only on the python V2 backend, the cpp one already mapped
        # BAD_PAGE_INDEX to 0.
        if tail_v2_enabled():
            # Same table and counts, a row's columns spread over programs.
            decode_draft_block_table_parallel(
                src[self._ctx_pool_idx, :num_seqs, 0],
                self._ctx_block_divisor,
                self._ctx_block_tables,
                self._ctx_block_counts,
                self._ctx_block_partial,
            )
            return True
        decode_draft_block_table(
            src[self._ctx_pool_idx, :num_seqs, 0],
            self._ctx_block_divisor,
            self._ctx_block_tables,
            self._ctx_block_counts,
        )
        return True

    def _init_unified_draft_tables(self, manager) -> None:
        """Choose how the unified pool's block table is built each iteration."""
        self._device_draft_tables = False
        layer = manager.draft_layer_ids[0]
        pool = manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer]]
        if getattr(manager, "enable_swa_scratch_reuse", False) or (
            manager._index_scale_ints[pool] != manager.get_layer_page_index_scale(layer)
        ):
            logger.warning(
                "DFlash: the draft pool's block offsets cannot be decoded on the device; "
                "building draft block tables on the host."
            )
            return
        self._ctx_pool_idx = pool
        # Under Helix each ledger block holds several draft pages, addressed by
        # KEY page as in the host table (get_draft_block_indices). Otherwise a
        # block is one page of the draft view, holding both K/V planes.
        self._ctx_page_expansion = manager._draft_page_expansion
        if self._ctx_page_expansion > 1:
            self._ctx_block_divisor = 1
            self._ctx_subpage_offsets = torch.arange(
                self._ctx_page_expansion, dtype=torch.int32, device="cuda"
            )
        else:
            self._ctx_block_divisor = manager.get_layer_kv_factor(layer)
        self._device_draft_tables = True
        self._draft_table_checks_left = 8
        logger.info(
            f"DFlash: draft block tables decoded on the device from pool {pool} "
            f"(divisor {self._ctx_block_divisor}, {self._ctx_page_expansion} pages per block)"
        )

    def _refresh_unified_block_tables(
        self, attn_metadata, num_seqs: int, request_ids: list[int]
    ) -> bool:
        """Decode the draft pool's rows of the target's device block offsets.

        The target metadata already uploads every pool's offsets for this
        batch, so the draft rows need one device divide plus the per-request
        block counts, rather than a host table rebuilt from page lists. Under
        Helix each ledger block also expands to its consecutive draft pages.
        Returns False when the host path must build this iteration's table.
        """
        src = getattr(attn_metadata, "kv_cache_block_offsets", None)
        if src is None or src.size(0) <= self._ctx_pool_idx:
            return False
        expansion = self._ctx_page_expansion
        width = min(src.size(-1), self._ctx_block_tables.size(1) // expansion)
        encoded = src[self._ctx_pool_idx, :num_seqs, 0, :width]
        decoded = torch.div(encoded.clamp(min=0), self._ctx_block_divisor, rounding_mode="floor")
        if expansion > 1:
            decoded = (decoded.unsqueeze(-1) * expansion + self._ctx_subpage_offsets).flatten(1)
        self._ctx_block_tables[:num_seqs, : width * expansion].copy_(decoded)
        cache_map = self._ctx_kv_manager.kv_cache_map
        counts = []
        for request_id in request_ids[:num_seqs]:
            cache = cache_map.get(request_id)
            counts.append(cache.num_blocks * expansion if cache is not None else 0)
        stage_or_copy(
            self._ctx_block_counts[:num_seqs],
            torch.tensor(counts, dtype=torch.long, pin_memory=prefer_pinned()),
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
        """Compare device-decoded rows with the host path's page lists (startup only)."""
        manager = self._ctx_kv_manager
        rows = []
        for row, request_id in enumerate(request_ids[:num_seqs]):
            cache = manager.kv_cache_map.get(request_id)
            if counts[row] > 0 and cache is not None and cache.is_active:
                rows.append(row)
        if not rows:
            return True
        expected = manager.get_draft_block_indices([request_ids[row] for row in rows])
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

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        self._validate_draft_attention_backend(draft_model)
        unified = bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ()))
        # Only TrtllmAttentionMetadata builds draft_kv_cache_block_offsets.
        # Without it the table stays all-zero and every request would read and
        # write pool block 0 -- silently, at acceptance 1.0. Unified storage
        # builds its table from the manager's draft block indices instead.
        if (
            not unified
            and draft_kv_cache_manager is not None
            and not hasattr(attn_metadata, "draft_kv_cache_block_offsets")
        ):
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

        # Recorded even when the buffers stay private, so that the estimation
        # pass falling back to the arena still rebinds once the real pool lands.
        self._ctx_kv_manager = draft_kv_cache_manager
        self._ctx_block_tables = None
        self._ctx_block_counts = None
        self._ctx_block_counts_host = None
        self._ctx_block_partial = None
        self._paged_latent_prepare = False
        self._paged_kv_prepare = False
        max_batch = spec_metadata.max_num_requests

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

        # Reserve slot index max_batch as a scratch slot for padding/unknown
        # dummies; real requests only draw slots 0..max_batch-1, so dummy
        # writes land here and can't corrupt a real request's context.
        self._dummy_slot = max_batch
        num_slots = max_batch + 1
        # CUDA-graph padding uses ids counting down from
        # CUDA_GRAPH_DUMMY_REQUEST_ID; a floor of one draft block separates them
        # from real ids. Imported lazily to avoid an import cycle.
        from ..pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID

        self._graph_dummy_id_floor = CUDA_GRAPH_DUMMY_REQUEST_ID - self.max_draft_len

        self._ctx_len = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_position_offset = torch.zeros_like(self._ctx_len)
        self._ctx_len_host = [0] * num_slots
        self._batch_to_slot_buffer = DeviceCopyBuffer(
            torch.zeros(max_batch, dtype=torch.long, device="cuda"),
            pin_memory=prefer_pinned(),
        )
        self._managed_snapshot_slots = (
            torch.empty(max_batch, dtype=torch.long, device="cuda") if unified else None
        )

        self._free_slots = deque(range(max_batch))
        self._req_to_slot = {}
        self._req_ctx_pos = {}
        self._managed_cache_bindings = {}
        self._managed_request_ids = ()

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
        self._ctx_paged = unified or use_paged
        if self._ctx_paged:
            if unified and self._dflash_attention_backend == "FA4":
                raise ValueError(
                    "Unified DSpark draft cache does not support the FA4 drafter backend"
                )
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
                # Gated on the drafter that actually runs the trtllm-gen ops:
                # one paging its own block decode the same way is not shaped
                # like them. No non-causal sliding window there either.
                draft_model.validate_block_attention_windows()
                has_context_attention = any(
                    not draft_model._get_attention_mask_args(layer_idx)[0] for layer_idx in range(L)
                )
                validate_dflash_trtllm_gen_runtime(
                    dtype=dtype,
                    num_heads=nh,
                    num_kv_heads=nkv,
                    head_dim=hd,
                    tokens_per_block=page_size,
                    has_context_attention=has_context_attention,
                )
            elif self._dflash_attention_backend == "FA4":
                validate_dflash_fa4_runtime(dtype=dtype, head_dim=hd)
            # Settle the block table before committing to the pool: it is the
            # last thing that can rule the pool out, and falling back after
            # taking the pool branch would leave no buffer allocated at all.
            if (
                not unified
                and pool is not None
                and not self._init_ctx_block_offsets(
                    draft_kv_cache_manager, pool, L, nkv, hd, page_size
                )
            ):
                pool = None
            if pool is None:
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
                self._ctx_kv_ptrs = torch.tensor(
                    [self._ctx_kv_buf[layer].data_ptr() for layer in range(L)],
                    dtype=torch.int64,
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
                # The fused preparation stores single-latent context entries
                # projected from the captured target features through fc and
                # hidden_norm (which every loaded DFlash drafter owns), as the
                # eager path does; LiLiCorr drafters keep the eager path.
                # Its latent store writes the drafter's dtype or, for an FP8
                # unified pool, saturated FP8 (to_draft_fp8), as eagerly.
                self._paged_latent_prepare = (
                    kv_factor == 1
                    and not draft_model._uses_lilicorr
                    and pool[0].dtype in (dtype, torch.float8_e4m3fn)
                )
                # The same preparation for a drafter with separate K and V
                # pages (TLLM_DFLASH_KV_PREPARE_ONE_LAUNCH=1), where the eager
                # path already stores by direct page writes: an FP8 pool read
                # by the TRTLLM block decode, not helix-sharded.
                self._paged_kv_prepare = (
                    kv_factor == 2
                    and kv_prepare_one_launch_enabled()
                    and not draft_model._uses_lilicorr
                    and pool[0].dtype == torch.float8_e4m3fn
                    and self._dflash_attention_backend == "TRTLLM"
                    and getattr(draft_model, "_helix_mapping", None) is None
                )
                if self._paged_kv_prepare:
                    logger.info(
                        "DFlash: generation steps prepare the drafter's separate K and V "
                        "pages in one launch."
                    )
                max_blocks = (
                    draft_kv_cache_manager.draft_max_blocks_per_seq
                    if unified
                    else draft_kv_cache_manager.max_blocks_per_seq
                )
                self._init_ctx_block_tables(num_slots, max_blocks)
                if unified:
                    self._init_unified_draft_tables(draft_kv_cache_manager)
                # Only a manager that publishes and matches its own blocks can
                # hand back a reused prefix's drafter K/V; the private arena and
                # an unpaired draft pool both start every request at 0.
                if not unified:
                    self._ctx_reuse_addressable = bool(
                        getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False)
                    )
            self._ctx_kv_last_page_len = torch.full(
                (num_slots,), page_size, dtype=torch.int32, device="cuda"
            )
        if not use_paged:
            if not unified:
                self._check_ctx_arena_fits(capacity, num_slots, L, nkv, hd, dtype, kv_factor)
            kv_shape = (num_slots, L, capacity, nkv, hd)
            self._ctx_k_buf = torch.zeros(kv_shape, dtype=dtype, device="cuda")
            # An MLA drafter stores one latent per token; leaving _ctx_v_buf as
            # None is what tells the write paths below there is no V half.
            self._ctx_v_buf = (
                torch.zeros(kv_shape, dtype=dtype, device="cuda") if kv_factor == 2 else None
            )
        self._ctx_buf_inited = True

        if (
            not unified
            and not self._ctx_reuse_addressable
            and getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False)
        ):
            # Every fallback above (shape mismatch, stride mismatch, pool layer
            # count) logs its own reason and then costs only memory -- except
            # this one, where the scheduler goes on matching prefixes the
            # drafter can no longer read. Silent, and it looks exactly like the
            # unpaired build in every metric but acceptance length.
            logger.warning(
                "DFlash: the draft KV cache manager joins block reuse but the drafter "
                "fell back to a private ctx arena, so a reused prefix's drafter K/V "
                "stays unreachable and acceptance length drops as if unpaired."
            )

        logger.info(
            f"DFlash: allocated ctx buffers: max_batch={max_batch}, "
            f"max_ctx={self._max_ctx}, dtype={dtype}, "
            f"dflash_attention_backend={self._dflash_attention_backend}, "
            f"reuse_addressable={self._ctx_reuse_addressable}"
        )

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

    def _assign_slot(self, req_id: int, reset: bool = False, updates: Optional[dict] = None):
        """Get (or refresh) this request's context slot; None when none is free.

        ``reset`` recycles an existing slot, which is how a reused request id is
        told apart from a continuation. Pass ``updates`` to defer the length
        resets into a caller's batch instead of writing _ctx_len per request;
        either way the host mirror stays in step with the device tensor.
        """

        def clear(slot: int) -> None:
            if updates is None:
                self._write_ctx_len({slot: 0})
            else:
                updates[slot] = 0

        if reset and req_id in self._req_to_slot:
            old_slot = self._req_to_slot.pop(req_id)
            clear(old_slot)
            self._free_slots.append(old_slot)
        if req_id not in self._req_to_slot:
            if not self._free_slots:
                if self._has_unified_draft_cache():
                    raise RuntimeError("Unified DSpark has no free request staging slot")
                return None
            slot = self._free_slots.popleft()
            self._req_to_slot[req_id] = slot
            if self._has_unified_draft_cache():
                self._managed_cache_bindings.pop(req_id, None)
                self._ctx_position_offset[slot].zero_()
            clear(slot)
        return self._req_to_slot[req_id]

    def _get_ctx_paged_append(self) -> Callable[..., None]:
        """flashinfer paged append, shared by the TRTLLM and FA4 backends."""
        if self._ctx_paged_append is None:
            self._ctx_paged_append = get_dflash_paged_append()
        return self._ctx_paged_append

    def _store_context_kv_paged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        owned: Optional[torch.Tensor] = None,
    ) -> None:
        """Write K/V at rank-local ``positions``.

        ``owned`` (helix): False entries rewrite their slot's current value,
        which keeps a fixed-size, CUDA-graph-safe store.
        """
        fp8_cache = self._ctx_kv_buf[0].dtype == torch.float8_e4m3fn
        helix = getattr(self, "_helix_mapping", None) is not None
        if v is None or self._dflash_attention_backend == "VANILLA" or fp8_cache or helix:
            # VANILLA, single-latent (MLA) and FP8 caches use direct page writes.
            table = (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            )
            page_size = self._ctx_page_size
            pages = table[rows.long(), positions.long() // page_size].long()
            offsets = positions.long() % page_size
            if (
                v is not None
                and kv_store_one_launch_enabled()
                and self._ctx_kv_ptrs is not None
                and (fp8_cache or self._ctx_kv_buf[0].dtype == k.dtype)
            ):
                # Every layer's K and V rows in one launch: the same writes as the
                # per-layer, per-plane loop below (an FP8 pool saturates).
                logger.info_once(
                    "DFlash: context K and V rows of every layer stored in one launch.",
                    key="dflash_ctx_kv_store_one_launch",
                )
                store_kv_planes(
                    k,
                    v,
                    [self._ctx_kv_buf[layer_idx] for layer_idx in range(k.size(1))],
                    pages,
                    offsets,
                    pool_ptrs=self._ctx_kv_ptrs,
                    keep=owned,
                )
                return
            keep = None if owned is None else owned.view(-1, *([1] * (k.dim() - 2)))
            for layer_idx in range(k.size(1)):
                pool = self._ctx_kv_buf[layer_idx]
                # Byte views for FP8: index_put support varies across builds.
                view = pool.view(torch.uint8) if fp8_cache else pool
                for plane, new in ((0, k), (1, v)):
                    if new is None:
                        continue
                    if fp8_cache and v is None:
                        # The MLA latent saturates (to_draft_fp8), as its block
                        # decode quantizes the query it is read with.
                        new = to_draft_fp8(new[:, layer_idx])
                    else:
                        new = new[:, layer_idx].to(pool.dtype)
                    if fp8_cache:
                        new = new.view(torch.uint8)
                    if keep is not None:
                        new = torch.where(keep, new, view[pages, plane, :, offsets])
                    view[pages, plane, :, offsets] = new
            return
        append_paged_kv_cache = self._get_ctx_paged_append()

        # Convert at most once and reuse for every layer. Calling ``.to()`` in
        # the op call would allocate converted tensors once per layer when the
        # inputs are not already int32.
        rows_i32 = rows.to(torch.int32)
        positions_i32 = positions.to(torch.int32)
        kv_indices, kv_indptr = self._ctx_paged_index_args()
        for layer_idx in range(k.size(1)):
            pool = self._ctx_kv_buf[layer_idx]
            append_paged_kv_cache(
                append_key=k[:, layer_idx].to(pool.dtype).contiguous(),
                append_value=v[:, layer_idx].to(pool.dtype).contiguous(),
                batch_indices=rows_i32,
                positions=positions_i32,
                paged_kv_cache=pool,
                kv_indices=kv_indices,
                kv_indptr=kv_indptr,
                kv_last_page_len=self._ctx_kv_last_page_len,
                kv_layout="HND",
            )

    def _prepare_attn_metadata_for_dflash(self, attn_metadata, spec_metadata):
        """Save attn_metadata fields that DFlash modifies during forward."""
        is_capturing = torch.cuda.is_current_stream_capturing()

        if spec_metadata.is_cuda_graph and not is_capturing:
            attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda", "kv_lens_cuda")
        else:
            attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda")

    def _prepare_kv_for_draft_forward(
        self,
        attn_metadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ):
        """Adjust kv_lens_cuda so the draft model sees correct RoPE positions."""
        if hasattr(attn_metadata, "kv_lens_cuda"):
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size
            if self._glue["kv"]:
                # Glue fusion: both updates in one launch.
                self._kv_rewind_amount = kv_prepare_for_draft(
                    attn_metadata.kv_lens_cuda, num_accepted_tokens, num_contexts, batch_size
                )
            else:
                self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
                if batch_size > num_contexts:
                    attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True
            self._update_metadata_for_draft(attn_metadata)

    def _update_metadata_for_draft(self, attn_metadata) -> None:
        """Refresh the attention metadata after the draft forward's kv_lens prep."""
        if self._glue["spec_meta"] and self._draft_reads_no_attn_metadata:
            # Glue fusion: the drafter decodes against its own context pool
            # with its own kernels and reads no target attention metadata, and the next
            # step rebuilds the device metadata: refresh only the host-side state.
            from ..attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata

            if type(attn_metadata) is DSAtrtllmAttentionMetadata:
                attn_metadata.update_for_spec_dec(refresh_device_metadata=False)
                return
        attn_metadata.update_for_spec_dec()

    def _fused_select_accept(self, logits, attn_metadata, spec_metadata):
        """Fused tail (``tail_v2_enabled``): target selection, strict acceptance, the KDA replay
        record and the drafter's KV-length prep in one kernel (``fused_select_accept``).

        Writes what ``sample_and_accept_draft_tokens``, the hybrid cache manager's
        ``update_mamba_states``, ``_prepare_attn_metadata_for_dflash`` and
        ``_prepare_kv_for_draft_forward`` write, with the same values: the selected
        index is the unique argmax / draw of the exchanged pairs and the rest is integer
        bookkeeping. ``_prepare_attn_metadata_for_dflash`` runs before the kernel since
        it saves ``kv_lens_cuda``, which the kernel advances. Returns ``(accepted,
        num_accepted)``, or None to take the unfused path.
        """
        if not tail_v2_enabled() or not isinstance(logits, VocabShardedLogits):
            return None
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts
        if num_gens > TAIL_V2_MAX_GENS or spec_metadata.is_ragged_verify:
            return None
        if getattr(spec_metadata, "enable_penalty", False):
            return None
        if num_gens > 0 and self._can_use_rejection_sampling(spec_metadata):
            return None
        kda_replay = None
        mgr = attn_metadata.kv_cache_manager
        if num_gens > 0 and isinstance(mgr, MambaHybridCacheManager):
            operands = getattr(mgr, "kda_replay_record_operands", None)
            operands = (
                None if operands is None else operands(attn_metadata.mamba_metadata.state_indices)
            )
            if operands is None:
                return None
            kda_replay = operands or None
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        if kv_lens is not None and (kv_lens.dim() != 1 or kv_lens.stride(0) != 1):
            return None
        draft_tokens = self._reshape_draft_tokens_for_accept(spec_metadata, num_gens, logits.device)
        if num_gens > 0 and draft_tokens.stride(-1) != 1:
            return None
        pairs = logits.select_pairs(spec_metadata)
        self._prepare_attn_metadata_for_dflash(attn_metadata, spec_metadata)
        draft_len = draft_tokens.shape[-1]
        force = self._force_accept_kernel_args(draft_len, spec_metadata, logits.device, num_gens)
        replay = self._force_replay_tables(force, num_gens, draft_len)
        accepted, num_accepted, rewind = fused_select_accept(
            pairs,
            draft_tokens,
            num_contexts,
            batch_size,
            force,
            kda_replay=kda_replay,
            kv_lens=kv_lens,
            replay=replay,
        )
        # TLLM_SPEC_DECODE_FORCE_REPLAY: the step's next-new-tokens launch puts the recorded
        # drafts in (see _take_force_replay).
        self._force_replay_pending = (
            (replay, num_contexts, num_gens) if replay is not None else None
        )
        if kv_lens is not None:
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size
            self._kv_rewind_amount = rewind
            self._kv_rewind_pending = True
            self._update_metadata_for_draft(attn_metadata)
        return accepted, num_accepted

    def _launch_ctx_side(self, draft_model, spec_metadata, attn_metadata, total_target_tokens):
        """``ctx_side_stream_enabled``: start the step's
        context latents on a side stream.

        The context latents of a generation-only step (the TP-sharded ``fc`` with its
        all-reduce + ``hidden_norm``, then ``precompute_context_kv`` at ``ctx_len[slot] +
        j``) need only the captured target hidden states, so they run concurrently with
        the target-token selection and acceptance. The all-reduce runs over a private
        MNNVL workspace (``PrivateMNNVLAllReduce``, the same fused kernel) since the main
        stream's all-reduces are in flight meanwhile. Same kernels and inputs as
        :meth:`_prepare_paged_latent_gen_inputs`, so the same values.

        Returns ``(latent [N, L, 1, D], positions-read event, done event)``, or None when
        the path does not apply (the main stream then computes the latents).
        """
        if not ctx_side_stream_enabled() or draft_model is None:
            return None
        num_gens = attn_metadata.num_seqs
        if attn_metadata.num_contexts != 0 or num_gens == 0 or num_gens > TAIL_V2_MAX_GENS:
            return None
        if getattr(draft_model, "context_kv_only", False) or not self._fused_gen_prepare_applies(
            spec_metadata
        ):
            return None
        if not self._paged_latent_prepare:
            # The side stream carries one latent per layer; a drafter with separate
            # K and V pages (``_paged_kv_prepare``) projects on the main stream.
            return None
        shard_of = getattr(draft_model, "sharded_context_projection", None)
        shard = None if shard_of is None else shard_of()
        if shard is None:
            return None
        fc, fc_slice, mapping = shard
        if mapping.enable_attention_dp:
            return None
        width = self._draft_tokens_per_req
        tokens = num_gens * width
        hidden = fc.weight.shape[0]
        ar = getattr(self, "_ctx_side_ar", None)
        if ar is None or not ar.fits(tokens, hidden):
            if torch.cuda.is_current_stream_capturing():
                return None
            from .private_mnnvl_allreduce import PrivateMNNVLAllReduce

            # Collective over the TP group: every rank reaches it at the same warmup step.
            ar = PrivateMNNVLAllReduce(mapping, fc.weight.dtype, max(tokens, 256), hidden)
            self._ctx_side_ar = ar
            self._ctx_side_stream = torch.cuda.Stream()
            logger.info(
                f"DSpark context latents on a side stream: tp={mapping.tp_size}, "
                f"up to {ar.max_tokens} tokens x {hidden}"
            )
        main = torch.cuda.current_stream()
        side = self._ctx_side_stream
        fork = torch.cuda.Event()
        fork.record(main)
        side.wait_event(fork)
        positions_read = torch.cuda.Event()
        done = torch.cuda.Event()
        with torch.cuda.stream(side):
            slots = self._batch_to_slot_buffer.tensor[:num_gens]
            positions = dflash_ctx_positions(self._ctx_len, slots, width)
            positions_read.record(side)
            captured = spec_metadata.get_hidden_states(total_target_tokens)[:tokens]
            captured = captured.to(fc.weight.dtype)
            partial = fc(captured[:, fc_slice])
            projected = ar.rms_norm(
                partial, draft_model.hidden_norm.weight, draft_model.hidden_norm.eps
            )
            latent_dtype = self._ctx_kv_buf[0].dtype
            if latent_dtype == torch.float8_e4m3fn:
                # Project in the drafter's weight dtype; the store quantizes.
                latent_dtype = projected.dtype
            latent, _ = draft_model.precompute_context_kv(projected.to(latent_dtype), positions)
            done.record(side)
        # Consumed on the main stream after it waits on ``done``.
        latent.record_stream(main)
        return latent, positions_read, done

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

    def _advance_ctx_len(self, slots: torch.Tensor, num_accepted: torch.Tensor) -> None:
        """Add this step's accepted tokens to the context lengths of ``slots``, on the device.

        Padding, warmup and attention-DP dummy rows share the dummy slot, which no request owns
        or frees. Emptying it right after the add keeps it at 0 between steps: those rows attend
        no context, and their next context K / V starts at column 0, inside the padding
        request's own pages (past them, its page-table row maps page 0, another request's).
        The store is to a fixed slot, so a captured step replays it.
        """
        self._ctx_len[slots] += num_accepted
        if self._has_unified_draft_cache():
            # Positions keep advancing past the capped history length.
            self._ctx_position_offset[slots] += (self._ctx_len[slots] - self._max_ctx).clamp_min(0)
        self._ctx_len.clamp_(max=self._max_ctx)
        self._ctx_len[self._dummy_slot].zero_()

    def _rebuild_batch_to_slot(self, request_ids: List[int]) -> None:
        mapping = [self._req_to_slot.get(rid, self._dummy_slot) for rid in request_ids]
        self._batch_to_slot_buffer.update(torch.tensor(mapping, dtype=torch.long))

    def _write_ctx_len(self, updates: dict[int, int]) -> None:
        """Apply a slot-to-length mapping to _ctx_len in one async scatter."""
        if not updates:
            return
        for slot, value in updates.items():  # Update host side mirror
            self._ctx_len_host[slot] = value

        slots, values = zip(*updates.items())
        if stage_scatter(self._ctx_len, slots, values):
            return
        pinned = prefer_pinned()
        slots_pinned = torch.tensor(slots, dtype=torch.long, pin_memory=pinned)
        vals_pinned = torch.tensor(values, dtype=torch.long, pin_memory=pinned)
        self._ctx_len.index_copy_(
            0,
            slots_pinned.to("cuda", non_blocking=True),
            vals_pinned.to("cuda", non_blocking=True),
        )

    def _restore_ctx_len_host(self) -> None:
        """Roll the host shadows back to their pre-forward snapshot."""
        if self._saved_ctx_len_host is not None:
            self._ctx_len_host = list(self._saved_ctx_len_host)
        if self._saved_req_ctx_pos is not None:
            self._req_ctx_pos = dict(self._saved_req_ctx_pos)
        if self._has_unified_draft_cache() and self._saved_ctx_position_offset is not None:
            self._ctx_position_offset.copy_(self._saved_ctx_position_offset)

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
        if not hasattr(draft_model, "fc") or not hasattr(draft_model, "hidden_norm"):
            return

        num_ctx_tokens = attn_metadata.num_ctx_tokens
        if num_ctx_tokens == 0:
            return

        projected = (
            spec_metadata.get_projected_captures(num_ctx_tokens)
            if isinstance(spec_metadata, DFlashSpecMetadata)
            else None
        )
        if projected is not None:
            # The capture already summed fc over the layers; finish with hidden_norm.
            ctx_proj = draft_model.finish_capture_projection(projected)
        else:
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
        # Without them (callers that build the metadata themselves), a context
        # chunk starts at the request's cached-token count, also on the host.
        kv_params = getattr(attn_metadata, "kv_cache_params", None)
        cached_tokens = getattr(kv_params, "num_cached_tokens_per_seq", None)
        ctx_len_updates = {}
        # Uploaded once after the loop, like ctx_len_updates (no per-request sync).
        position_offset_updates = {}
        offset = 0
        num_contexts = attn_metadata.num_contexts
        # A context write addresses pages through row i of the block table, so
        # it must fit that row's allocation as well as the arena's length.
        # The unified draft cache builds the counts on the host; only the
        # device-decoded table of a non-unified pool needs one tolist() for the
        # whole loop. The lengths come from _ctx_len_host, so the loop body
        # below stays sync-free.
        counts_host = self._ctx_block_counts_host
        if self._ctx_block_tables is None:
            ctx_alloc = None
        elif counts_host is not None and len(counts_host) >= num_contexts:
            ctx_alloc = [count * self._ctx_page_size for count in counts_host[:num_contexts]]
        else:
            ctx_alloc = (self._ctx_block_counts[:num_contexts] * self._ctx_page_size).tolist()
        for i in range(num_contexts):
            req_id = spec_metadata.request_ids[i]
            slen = int(attn_metadata._seq_lens[i])
            chunk_proj = ctx_proj[offset : offset + slen].detach()
            chunk_pos = position_ids[offset : offset + slen].long().detach()

            if slen == 0:
                first_pos = 0
            elif host_pos is not None:
                first_pos = int(host_pos[offset])
            elif cached_tokens is not None and i < len(cached_tokens):
                first_pos = int(cached_tokens[i])
            else:
                first_pos = chunk_pos[0].item()

            # A chunk continues what we already stored only if it starts exactly
            # where the previous one ended. Everything else -- a fresh request, a
            # request id reused after completion, a prefill restarted after
            # preemption -- has to start from a clean slot. Managed (unified)
            # preparation already binds fresh histories and records their
            # snapshot slots; keep those slots stable through the forward pass.
            reset = (
                not self._has_unified_draft_cache() and self._req_ctx_pos.get(req_id) != first_pos
            )
            if self._assign_slot(req_id, reset=reset, updates=ctx_len_updates) is None:
                logger.warning("DFlash: no free slots, skipping context store")
                self._req_ctx_pos.pop(req_id, None)
                offset += slen
                continue

            slot = self._req_to_slot[req_id]
            cur = ctx_len_updates.get(slot, self._ctx_len_host[slot])
            cap = self._max_ctx if ctx_alloc is None else min(self._max_ctx, ctx_alloc[i])
            if cur == 0 and first_pos > 0 and self._ctx_reuse_addressable:
                # Reuse let the target skip [0, first_pos), so only the tail
                # reaches the capture buffer. The prefix K/V are still in the
                # paired pool: precompute_context_kv is per-token in (hidden, p).
                cur = first_pos
            if cur + slen > cap:
                if self._has_unified_draft_cache():
                    # The managed history cannot hold this chunk: drop it and
                    # keep the absolute position so later chunks stay aligned.
                    ctx_len_updates[slot] = 0
                    self._req_ctx_pos.pop(req_id, None)
                    position_offset_updates[slot] = first_pos + slen
                    self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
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
                if cache_dtype == torch.float8_e4m3fn:
                    # The K/V projection runs in the drafter's weight dtype;
                    # the store converts its outputs to the cache dtype.
                    cache_dtype = chunk_proj.dtype
                chunk_proj_cast = chunk_proj[:actual].to(cache_dtype)
                ctx_len_updates[slot] = end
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
                local_pos = torch.arange(cur, end, dtype=torch.long, device="cuda")
                chunk_k, chunk_v = draft_model.precompute_context_kv(chunk_proj_cast, local_pos)
                # chunk_k/v: [actual, L, nkv, hd] → [L, actual, nkv, hd]
                if self._ctx_paged:
                    # Manager block tables are keyed by batch position, the
                    # private arena's by slot. See _ctx_paged_index_args.
                    row = i if self._ctx_block_tables is not None else slot
                    positions = local_pos
                    store_k, store_v = chunk_k, chunk_v
                    shard = self._helix_shard()
                    if shard is not None:
                        # Eager prefill: keep only this rank's pages.
                        positions, owned = shard.local_slots(positions)
                        positions, store_k = positions[owned], chunk_k[owned]
                        store_v = None if chunk_v is None else chunk_v[owned]
                    self._store_context_kv_paged(
                        store_k,
                        store_v,
                        torch.full((positions.numel(),), row, dtype=torch.long, device="cuda"),
                        positions,
                    )
                if self._ctx_k_buf is not None:
                    self._ctx_k_buf[slot, :, cur:end] = chunk_k.permute(1, 0, 2, 3)
                    if chunk_v is not None:
                        self._ctx_v_buf[slot, :, cur:end] = chunk_v.permute(1, 0, 2, 3)
            if self._has_unified_draft_cache():
                position_offset_updates[slot] = self._req_ctx_pos[req_id] - end
                self._managed_cache_bindings[req_id] = self._ctx_kv_manager.kv_cache_map[req_id]
            offset += slen
        self._write_ctx_len(ctx_len_updates)
        self._write_slot_values(self._ctx_position_offset, position_offset_updates)

    def _check_no_real_generation(self, spec_metadata, num_contexts: int, batch_size: int):
        """Reject a generation request on a context-KV-only drafter.

        Only dummies reach a context server's generation rows: warmup and
        attention-DP padding requests (tracked by the KV cache manager) and
        CUDA-graph padding. A real one means the server is not context-only.
        """
        dummy_ids = self._ctx_kv_manager._draft_dummy_request_ids
        real = [
            request_id
            for request_id in spec_metadata.request_ids[num_contexts:batch_size]
            if request_id != ATTENTION_DP_DUMMY_REQUEST_ID
            and request_id < self._graph_dummy_id_floor
            and request_id not in dummy_ids
        ]
        if real:
            raise RuntimeError(
                f"Generation requests {real[:4]} reached a DSpark drafter built with "
                "speculative_config.context_kv_only, which never drafts; set it only "
                "on disaggregated context servers."
            )

    def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
        # Restore first (in warmup mode kv_lens_cuda was saved and comes back
        # wholesale), then apply any pending rewind for the other modes so a
        # failed draft forward does not leave kv_lens_cuda incremented.
        super()._ensure_spec_dec_state_restored(attn_metadata, spec_metadata)
        side = getattr(self, "_ctx_side", None)
        if side is not None:
            # Context latents launched on the side stream but not consumed (a failed
            # forward): join them so no later main-stream write races their reads.
            self._ctx_side = None
            torch.cuda.current_stream().wait_event(side[2])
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
            self._ctx_len.copy_(self._saved_ctx_len)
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

        draft_kv_cache_manager = self.get_draft_kv_cache_manager(resource_manager)
        if bool(getattr(draft_kv_cache_manager, "draft_layer_ids", ())):
            if not self._ctx_buf_inited or self._ctx_kv_manager is not draft_kv_cache_manager:
                raise RuntimeError("Unified DSpark draft inputs must be prepared before forward")
        else:
            self._lazy_init_ctx_buffers(
                draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
            )
            spec_metadata._dflash_worker = self
            # Before any store: prefill and decode both address pages through it.
            # Returning False here means an empty batch -- the missing-offsets case
            # raises inside, with the metadata type in the message.
            self._refresh_ctx_block_tables(attn_metadata, batch_size, spec_metadata.request_ids)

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
            if self._has_unified_draft_cache():
                self._saved_ctx_position_offset = self._ctx_position_offset.clone()
            self._saved_ctx_len_host = list(self._ctx_len_host)
            self._saved_req_ctx_pos = dict(self._req_ctx_pos)
            self._ctx_len_restore_pending = True

        # The paged single-latent (MLA) DSpark drafter decodes from its own context pages and
        # inputs with its own kernels (modeling_dspark reads no attention metadata).
        self._draft_reads_no_attn_metadata = (
            self._ctx_paged
            and self._paged_latent_prepare
            and getattr(draft_model, "_kv_factor", 2) == 1
        )

        self._ctx_side = self._launch_ctx_side(
            draft_model, spec_metadata, attn_metadata, input_ids.shape[0]
        )

        self._execute_guided_decoder_if_present(logits)

        fused_accept = self._fused_select_accept(logits, attn_metadata, spec_metadata)
        bookkeeping_done = fused_accept is not None
        if bookkeeping_done:
            accepted_tokens, num_accepted_tokens = fused_accept
        else:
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
        if (
            not bookkeeping_done
            and num_gens > 0
            and isinstance(attn_metadata.kv_cache_manager, MambaHybridCacheManager)
        ):
            attn_metadata.kv_cache_manager.update_mamba_states(
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                state_indices=attn_metadata.mamba_metadata.state_indices,
            )

        if not bookkeeping_done:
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

        # A context-KV-only drafter (disaggregated context server) stores the
        # prompt's drafter context above and never drafts.
        drafts = not draft_model.context_kv_only
        if not drafts and num_gens > 0:
            self._check_no_real_generation(spec_metadata, num_contexts, batch_size)
        inputs = (
            self.prepare_1st_drafter_inputs(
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
            if drafts
            else None
        )

        vocab_size = None
        if num_gens > 0 and drafts:
            with self.draft_kv_cache_context(
                attn_metadata, None if self._has_unified_draft_cache() else draft_kv_cache_manager
            ):
                hidden_states_out = draft_model.dflash_forward(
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
                # draft3_glue_enabled: a contiguous row range of the block output
                # (one request) is read in place instead of gathered.
                rows = (
                    self._block_gather_range(draft_model, num_gens, K, hidden_states_out.shape[0])
                    if draft3_glue_enabled()
                    else None
                )
                if rows is not None:
                    gen_hidden_states = hidden_states_out[rows[0] : rows[1]]
                else:
                    gen_gather_ids = self._block_gather_ids(
                        draft_model, num_gens, block_size, K, hidden_states_out.shape[0]
                    )
                    gen_hidden_states = hidden_states_out[gen_gather_ids]
                vocab_parallel = self._vocab_parallel
                local_tokens = (
                    self._local_draft_tokens(draft_model)
                    if vocab_parallel is None and not spec_metadata.wants_advanced_draft_sampling
                    else None
                )
                if (
                    vocab_parallel is not None
                    and vocab_parallel.draft_tokens is not None
                    and not spec_metadata.wants_advanced_draft_sampling
                ):
                    # Greedy draft tokens straight from this rank's vocab shard
                    # of the block logits, bit-identical to refining the
                    # gathered logits and taking the per-position argmax.
                    head = vocab_parallel.head
                    local_block = (
                        draft_gemm(gen_hidden_states, head.lm_head.weight, "lm_head")
                        if getattr(head.lm_head, "bias", None) is None
                        else None
                    )
                    if local_block is None:
                        local_block = head.local_logits(gen_hidden_states)
                    gen_draft_tokens = vocab_parallel.draft_tokens(
                        draft_model, local_block.view(-1, K, local_block.shape[-1]), inputs
                    )
                    vocab_size = vocab_parallel.head.vocab_size
                elif local_tokens is not None:
                    # Greedy draft tokens from the full-vocab LM head output in its
                    # own dtype, bit-identical to the logits path below (the same
                    # GEMM, then the refinement and the per-position argmax).
                    local_block = draft_model.lm_head(gen_hidden_states)
                    vocab_size = local_block.shape[-1]
                    gen_draft_tokens = local_tokens(
                        draft_model, local_block.view(num_gens, K, vocab_size), inputs
                    )
                else:
                    gen_logits = draft_model.logits_processor(
                        gen_hidden_states, draft_model.lm_head, attn_metadata, True
                    )

                    vocab_size = gen_logits.shape[-1]
                    gen_logits = gen_logits.reshape(num_gens, K, vocab_size)

                    gen_logits = self._refine_block_logits(
                        draft_model, gen_logits, inputs, spec_metadata
                    )

                    # DFlash 2: replace the independent per-position picks with
                    # one coherent path through the block (absent for plain
                    # DFlash).
                    if getattr(draft_model, "lilicorr", None) is not None:
                        gen_logits = self._apply_lilicorr(
                            draft_model,
                            gen_logits,
                            gen_hidden_states.reshape(num_gens, K, -1),
                            inputs["lilicorr_anchor"],
                            spec_metadata,
                        )
                        vocab_size = gen_logits.shape[-1]
                    elif getattr(draft_model, "has_candidate_selector", False):
                        gen_logits = self._apply_dflash2_selector(
                            draft_model,
                            gen_logits,
                            gen_hidden_states.reshape(num_gens, K, -1),
                            inputs["first_prev_tokens"],
                            spec_metadata,
                        )
                        vocab_size = gen_logits.shape[-1]

                    gen_draft_tokens = self.sample_draft_tokens(
                        gen_logits,
                        spec_metadata,
                        batch_size,
                        num_contexts=num_contexts,
                    )

                # Opt-in confidence-calibration recording (env-gated). The
                # confidence values come from an optional provider on the
                # recorder (None here -> no calibration rows collected; the
                # DSpark confidence-scheduled verification MR supplies the
                # real provider, see accept_stats.py). Guarded off for
                # CUDA-graph batches and d2t vocab-mapped drafters.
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

        else:
            # Warmup and attention-DP padding rows of a context-KV-only drafter
            # get the same zero placeholder as context requests.
            gen_draft_tokens = torch.zeros((num_gens, K), dtype=torch.int32, device="cuda")

        # Context requests are not drafted by the block worker (zero placeholder
        # token); fill their draft-prob slot rows with a one-hot placeholder so
        # they are a legal distribution when they become gen requests next iter.
        self.write_context_onehot_draft_probs(spec_metadata, num_contexts, num_gens, K, vocab_size)

        if num_contexts > 0 and num_gens > 0:
            ctx_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
            next_draft_tokens = torch.cat([ctx_draft_tokens, gen_draft_tokens], dim=0)
        elif num_contexts > 0:
            next_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
        else:
            next_draft_tokens = gen_draft_tokens

        self._restore_attn_metadata_from_spec_dec(attn_metadata)
        next_new_tokens = self._fused_rewind_and_next_new_tokens(
            attn_metadata,
            spec_metadata,
            accepted_tokens,
            next_draft_tokens,
            num_accepted_tokens,
            batch_size,
        )
        if next_new_tokens is None:
            self._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

            self._rollback_guided_decoder_after_verify(num_accepted_tokens)

            pending_replay = self._take_force_replay()
            if pending_replay is not None:
                apply_replay_drafts(next_draft_tokens, *pending_replay)
            next_new_tokens = self._prepare_next_new_tokens(
                accepted_tokens,
                next_draft_tokens,
                spec_metadata.batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )

        # Restore context lengths after warmup; real runs keep the updates.
        if is_warmup:
            self._ctx_len.copy_(self._saved_ctx_len)
            self._restore_ctx_len_host()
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

    def _block_gather_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int, num_rows: int
    ) -> torch.Tensor:
        """Block-output rows whose hidden states give the K draft logits.

        Shape-only: with the glue fusion they are built once per shape (outside
        graph capture) and reused.
        """
        key = (num_gens, block_size, num_draft_tokens, num_rows)
        if self._glue["gather"] and key in self._gather_id_cache:
            return self._gather_id_cache[key]
        ids = self._draft_slot_ids(draft_model, num_gens, block_size, num_draft_tokens)
        # Shields only the last request: at block_size == K with shift_label off, slots
        # run 1..K, so every request reads the next one's slot 0 and the last overruns.
        # Degrades, never raises.
        ids = ids.clamp(max=num_rows - 1)
        if self._glue["gather"] and not torch.cuda.is_current_stream_capturing():
            self._gather_id_cache[key] = ids
        return ids

    def _fused_rewind_and_next_new_tokens(
        self,
        attn_metadata,
        spec_metadata,
        accepted_tokens,
        next_draft_tokens,
        num_accepted_tokens,
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        """``_apply_kv_rewind_after_draft`` + ``_prepare_next_new_tokens`` in one launch
        (glue fusion), or None (nothing done) where the fusion does not apply."""
        batch_indices = spec_metadata.batch_indices_cuda
        if (
            not self._glue["next"]
            or self.guided_decoder is not None
            or batch_indices is None
            or accepted_tokens.dim() != 2
            or accepted_tokens.stride(-1) != 1
            or next_draft_tokens.stride(-1) != 1
            or next_draft_tokens.dtype != accepted_tokens.dtype
            or next_draft_tokens.shape[0] != batch_size
            or accepted_tokens.shape[1] != next_draft_tokens.shape[1] + 1
        ):
            return None
        self._kv_rewind_pending = False
        is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        rewind = (
            not is_warmup
            and self._kv_rewind_amount is not None
            and hasattr(attn_metadata, "kv_lens_cuda")
        )
        if rewind and (
            self._kv_rewind_amount.dim() != 1
            or self._kv_rewind_amount.shape[0] != self._kv_rewind_bs - self._kv_rewind_nc
        ):
            self._kv_rewind_pending = True
            return None
        return next_new_tokens_and_rewind(
            accepted_tokens,
            next_draft_tokens,
            batch_indices,
            num_accepted_tokens,
            batch_size,
            kv_lens=attn_metadata.kv_lens_cuda if rewind else None,
            rewind=self._kv_rewind_amount if rewind else None,
            num_contexts=self._kv_rewind_nc if rewind else 0,
            replay=self._take_force_replay(),
        )

    def _draft_block_width(self, draft_model) -> int:
        """Block slots the draft forward must compute for K draft tokens.

        Plain DFlash reads slots 1..K, so slot 0 is pure overhead and the
        forward needs K+1. Families whose slot convention differs override
        this alongside :meth:`_draft_slot_ids` — the two must agree, since
        the width bounds the slots the gather is allowed to name.
        """
        return self.max_draft_len + 1

    def _draft_first_slot(self, draft_model) -> int:
        """The block slot whose hidden state predicts the first draft token
        (``_draft_slot_ids`` takes slots ``first .. first + K - 1`` of each block)."""
        return 1

    def _block_gather_range(
        self, draft_model, num_gens: int, num_draft_tokens: int, num_rows: int
    ) -> Optional[tuple]:
        """``(start, stop)`` when the gathered block rows are one contiguous range
        (one request), else None."""
        if num_gens != 1:
            return None
        first = self._draft_first_slot(draft_model)
        stop = first + num_draft_tokens
        return (first, stop) if stop <= num_rows else None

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
        scored under. That costs acceptance rate, not correctness — same
        trade-off as ``_apply_dspark_markov_bias``.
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

    @staticmethod
    def _blk_owned_mask(blk_owned: torch.Tensor) -> torch.Tensor:
        """The ``[gens, block, 1]`` bool ownership mask of the prep kernel's 0 / 1 int8 rows:
        reinterpreted in place under ``draft3_glue_enabled`` (same bytes as the conversion),
        else converted."""
        if draft3_glue_enabled() and blk_owned.dtype in (torch.int8, torch.uint8):
            return blk_owned.view(torch.bool).unsqueeze(-1)
        return blk_owned.bool().unsqueeze(-1)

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

        # Get the embed_tokens layer from the draft model
        embed_tokens = draft_model.draft_model_full.model.embed_tokens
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
            has_target_features = (
                captured_hs is not None
                and hasattr(draft_model, "fc")
                and hasattr(draft_model, "hidden_norm")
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

            bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
            bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()

            ctx_len_gen = self._ctx_len[slots]
            j_block = torch.arange(query_tokens_per_req, dtype=torch.long, device="cuda")
            offsets_kp1 = torch.arange(K_plus_1, dtype=torch.long, device="cuda")

            query_position = (ctx_len_gen + gen_num_accepted.long()).clamp(max=self._max_ctx)
            query_position_ids = query_position.unsqueeze(1) + j_block.unsqueeze(0)
            ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)

            noise_embed_2d = dflash_noise_block_embedding(
                embed_tokens, bonus, mask_token_id, query_tokens_per_req, trained_mask_embedding
            )

            # Accumulate new accepted features into context buffers
            if has_target_features:
                gen_start = attn_metadata.num_ctx_tokens
                # Target now processes exactly K+1 tokens per gen req, so the
                # captured slice is already the full set we need to project.
                gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
                gen_hs_to_project = gen_hs.reshape(-1, gen_hs.shape[-1])
                projected_to_store = draft_model.project_target_hidden(gen_hs_to_project)
                if getattr(draft_model, "lilicorr", None) is not None:
                    # The last accepted output is predicted by the corresponding input
                    # row; the newly committed token itself has no target row yet.
                    projected_rows = projected_to_store.reshape(num_gens, K_plus_1, -1)
                    lilicorr_anchor = last_accepted_hidden(projected_rows, gen_num_accepted)
                gen_num_accepted_long = gen_num_accepted.long()
                col_idx = self._ctx_len[slots].unsqueeze(1) + offsets_kp1.unsqueeze(0)
                write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
                owned = None
                shard = self._helix_shard()
                if shard is not None:
                    assert K + 1 <= shard.page_size, "helix alias slots must lie outside the write"
                    col_idx, owned = shard.local_slots(col_idx)
                    owned = owned.reshape(-1)
                if self._ctx_block_tables is not None:
                    # Bound by what the manager handed THIS request: the masked
                    # entries below are still written (fixed-size, for graph
                    # safety) and a placeholder page resolves to another's.
                    gen_capacity = self._ctx_block_counts[gen_rows_out] * self._ctx_page_size
                    col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(min=0)
                if self._ctx_block_tables is None or self._ctx_k_buf is not None:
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
                if cache_dtype == torch.float8_e4m3fn:
                    # Project in the drafter's weight dtype; the store converts.
                    cache_dtype = proj_flat.dtype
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
                    self._store_context_kv_paged(k_new, v_new, rows_long, col_long, owned)
                if self._ctx_k_buf is not None:
                    self._ctx_k_buf[slot_long, :, col_long] = k_new
                    if v_new is not None:
                        self._ctx_v_buf[slot_long, :, col_long] = v_new

                self._advance_ctx_len(slots, gen_num_accepted_long)

            num_ctx_per_req_t = self._ctx_len[slots]
            if self._ctx_block_tables is not None:
                # The write above clamps columns to the request's allocation, so
                # a context that outruns it has its tail written over the last
                # valid slot. Truncate what is advertised to match, or the read
                # attends that clobbered value -- or another request's page.
                shard = self._helix_shard()
                if shard is None:
                    allocated = dflash_allocated_ctx_limit(
                        self._ctx_block_counts, self._ctx_page_size, block_size
                    )
                else:
                    # Local page k holds global page k * cp_size + cp_rank and is
                    # the alias of every other page in that span, so k local pages
                    # cover k * cp_size global pages.
                    allocated = (
                        self._ctx_block_counts * shard.cp_size * self._ctx_page_size - block_size
                    ).clamp(min=0)
                num_ctx_per_req_t = torch.minimum(num_ctx_per_req_t, allocated[gen_rows_out])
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

        return {
            "lilicorr_anchor": lilicorr_anchor,
            "noise_embedding": noise_embedding,
            "query_positions": query_positions,
            "num_ctx_per_req": num_ctx_per_req_t,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            # Slots index the private arena; the manager's block table is keyed
            # by batch position, so the drafter reads its own rows there.
            "ctx_cache_batch_idx": (
                gen_rows_out
                if self._ctx_block_tables is not None and self._ctx_k_buf is None
                else slots
            ),
            # Anchor token per gen request (block slot 0): last accepted
            # token. The dspark Markov chain conditions its first step on it.
            "first_prev_tokens": bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            ),
            "block_placement": None,
        }

    def _fused_gen_prepare_applies(self, spec_metadata) -> bool:
        """Whether :meth:`_prepare_paged_latent_gen_inputs` covers this step: a
        drafter it supports (``_paged_latent_prepare`` or
        ``_paged_kv_prepare``), captured target features, drafting from all
        ``K + 1`` target tokens."""
        return (
            (self._paged_latent_prepare or self._paged_kv_prepare)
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
        paged single-latent cache, or separate K and V pages
        (``_paged_kv_prepare``).

        Same inputs and side effects (context latents or K/V stored,
        ``_ctx_len`` advanced, ``seq_lens`` set) with the per-request
        bookkeeping in one kernel and the store of every layer in another; also
        places the block's own positions in the pages for the drafter's block
        decode.
        """
        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        width = self._draft_tokens_per_req
        block_size = self._compute_block_size
        shard = self._helix_shard()
        side = getattr(self, "_ctx_side", None)
        self._ctx_side = None
        if side is not None:
            # The side stream has read _ctx_len before the prep advances it.
            torch.cuda.current_stream().wait_event(side[1])
        prep = dflash_paged_latent_prepare(
            num_accepted_tokens,
            accepted_tokens,
            self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens],
            self._ctx_len,
            self._ctx_block_counts,
            self._ctx_block_tables,
            attn_metadata._seq_lens_cuda,
            num_contexts,
            self._dummy_slot,
            self._max_ctx,
            self._ctx_page_size,
            block_size,
            width,
            position_offset=self._ctx_position_offset if self._has_unified_draft_cache() else None,
            cp_size=1 if shard is None else shard.cp_size,
            cp_rank=0 if shard is None else shard.cp_rank,
        )
        attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = width

        noise_embedding = dflash_noise_block_embedding(
            draft_model.draft_model_full.model.embed_tokens,
            prep.bonus,
            mask_token_id,
            block_size,
            trained_mask_embedding,
        )
        value = None
        if side is not None:
            # Computed on the side stream from the same captured hidden states and the
            # same positions (ctx_len[slot] + j).
            torch.cuda.current_stream().wait_event(side[2])
            latent = side[0]
        else:
            gen_start = attn_metadata.num_ctx_tokens
            captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
            gen_hs = captured_hs[gen_start : gen_start + num_gens * width]
            projected = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
            latent_dtype = self._ctx_kv_buf[0].dtype
            if latent_dtype == torch.float8_e4m3fn:
                # Project in the drafter's weight dtype; the store quantizes.
                latent_dtype = projected.dtype
            latent, value = draft_model.precompute_context_kv(
                projected.to(latent_dtype), prep.ctx_positions
            )
        if self._paged_kv_prepare:
            # K and V of every layer in one launch; an unaccepted token's row is
            # stored zeroed, as the eager fixed-size write does.
            store_kv_planes(
                latent,
                value,
                [self._ctx_kv_buf[layer_idx] for layer_idx in range(latent.size(1))],
                prep.store_pages,
                prep.store_offsets,
                pool_ptrs=self._ctx_kv_ptrs,
                mask=prep.store_mask,
            )
            return self._paged_gen_inputs(prep, noise_embedding, num_contexts, num_gens, shard)
        store_args = (
            latent[:, :, 0],
            self._ctx_kv_buf,
            self._ctx_kv_ptrs,
            prep.store_pages,
            prep.store_offsets,
            prep.store_mask,
        )
        side_launch = getattr(draft_model, "draft3_side_launch", None)
        if draft3_glue_enabled() and side_launch is not None:
            # The store runs beside the drafter's first projections; dflash_forward
            # joins it before its first draft-pool write (the store's masked rows
            # zero slots the block latents then take).
            side_launch(
                lambda: store_context_latents(*store_args),
                keep=(latent, prep.store_pages, prep.store_offsets, prep.store_mask),
            )
        else:
            store_context_latents(*store_args)
        return self._paged_gen_inputs(prep, noise_embedding, num_contexts, num_gens, shard)

    def _paged_gen_inputs(self, prep, noise_embedding, num_contexts, num_gens, shard) -> dict:
        """The drafter inputs of :meth:`_prepare_paged_latent_gen_inputs`."""
        return {
            "lilicorr_anchor": None,
            "noise_embedding": noise_embedding,
            "query_positions": prep.query_positions,
            "num_ctx_per_req": prep.num_ctx,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
            ),
            "first_prev_tokens": prep.bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_block_tables,
            "block_placement": DraftBlockPlacement(
                prep.blk_pages,
                prep.blk_offsets,
                prep.blk_seq_lens,
                prep.blk_kv_bounds,
                None if shard is None else self._blk_owned_mask(prep.blk_owned),
            ),
        }
