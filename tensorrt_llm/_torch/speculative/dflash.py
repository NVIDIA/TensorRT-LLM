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
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional

import torch
from torch import nn

from tensorrt_llm._torch.custom_ops import inplace_slice_copy
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends import AttentionMetadata
from ..disaggregation.draft_kv import (
    FALLBACK_CTX_OVERFLOW,
    FALLBACK_NO_FREE_SLOT,
    SEED_DUMMY,
    SEED_WINDOW,
    DraftWindowCounters,
    gen_window_seed,
)
from ..pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from ..pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManager
from ..pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from ..pyexecutor.resource_manager import BaseResourceManager
from .accept_stats import maybe_create_recorder
from .dflash_attention import (
    dflash_trtllm_gen_unavailability_reason,
    get_dflash_paged_append,
    validate_dflash_fa4_runtime,
    validate_dflash_trtllm_gen_runtime,
)
from .dflash_kv_storage import (
    fp8_draft_kv_requested,
    is_storage_only_dtype,
    kv_compute_dtype,
    to_kv_storage,
)
from .interface import SpecMetadata, SpecWorkerBase, context_draft_enabled

# Backends that keep the draft's private context K/V in a paged HND pool.
# They share the pool layout, page table and paged append op
_PAGED_ATTENTION_BACKENDS = ("TRTLLM", "FA4")

# Opt-in: bound the dense (VANILLA) context arena by the drafter's sliding
# window instead of max_seq_len. Every draft layer must carry a finite
# window; the arena then keeps only the most recent window tokens per slot.
_WINDOWED_CTX_ARENA_ENV = "TRTLLM_DFLASH_WINDOWED_CTX_ARENA"


def windowed_ctx_arena_enabled() -> bool:
    return os.environ.get(_WINDOWED_CTX_ARENA_ENV, "0") == "1"


# Opt-in (``TRTLLM_DFLASH_BATCH_PREFILL_STORE=1``): the prefill context store runs
# precompute_context_kv and the paged append once for all the context requests of a pass instead
# of once per request (paged context cache only).
_BATCH_PREFILL_STORE_ENV = "TRTLLM_DFLASH_BATCH_PREFILL_STORE"
# A chunk of fewer tokens keeps the per-request store when batching: the fused K/V GEMM and the
# input norm's mean take another kernel configuration at another row count, so a small batched
# chunk's stored K / V can differ from the per-request store's by one bf16 ulp.
_BATCH_STORE_MIN_TOKENS = 33


def batch_prefill_store_enabled() -> bool:
    return os.environ.get(_BATCH_PREFILL_STORE_ENV, "0") == "1"


def context_draft_start(
    num_contexts: int, last_chunk: Optional[List[bool]], stored_rows: Optional[set]
) -> int:
    """First batch row of the context rows drafted in this pass; ``num_contexts`` for none.

    The drafted context rows are the longest run at the end of the context block whose rows all
    end their prompt in this pass (``last_chunk[i]``) and had their context stored
    (``i in stored_rows``). The batch lists a pass's continuing chunks before its last chunks, so
    that run is every drafted row in a normal pass; with the generation rows after it, the drafter
    takes one contiguous range of rows. Host values only.
    """
    if stored_rows is None or last_chunk is None or len(last_chunk) != num_contexts:
        return num_contexts
    start = num_contexts
    while start > 0 and last_chunk[start - 1] and (start - 1) in stored_rows:
        start -= 1
    return start


def drafter_config_window(draft_config: Optional[dict]) -> Optional[int]:
    """Context window every draft layer applies, read from a drafter config.

    ``dflash_config.use_swa`` / ``swa_window_size`` win; otherwise a top-level
    ``sliding_window`` counts only when ``use_sliding_window`` is not False
    and every entry of ``layer_types`` is a sliding layer. ``None`` when any
    layer could attend beyond a window.
    """
    if not draft_config:
        return None
    dflash_config = draft_config.get("dflash_config") or {}
    if dflash_config.get("use_swa") and dflash_config.get("swa_window_size"):
        return int(dflash_config["swa_window_size"])
    if draft_config.get("use_sliding_window") is False:
        return None
    window = draft_config.get("sliding_window")
    layer_types = draft_config.get("layer_types") or []
    if (
        isinstance(window, int)
        and window > 0
        and layer_types
        and all("sliding" in str(t) for t in layer_types)
    ):
        return window
    return None


def resolve_dflash_auto_attention_backend(draft_config: Optional[dict]) -> str:
    """What AUTO means for a DFlash drafter's config.json; DSpark drafters keep their own AUTO."""
    # TRTLLM runs an unwindowed non-causal layer on its context kernel, 2-9x slower than VANILLA.
    if drafter_config_window(draft_config) is None:
        return "VANILLA"
    if (reason := dflash_trtllm_gen_unavailability_reason()) is not None:
        logger.info_once(
            f"DFlash attention_backend AUTO keeps VANILLA: TRTLLM is unavailable ({reason}).",
            key="dflash_auto_trtllm_unavailable",
        )
        return "VANILLA"
    return "TRTLLM"


if TYPE_CHECKING:
    from ...llmapi.llm_args import DFlashDecodingConfig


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
    if windowed_ctx_arena_enabled() and attention_backend == "VANILLA":
        # The windowed arena keeps the window plus one step of accepted
        # tokens; see _lazy_init_ctx_buffers.
        window = drafter_config_window(draft_config)
        if window is not None:
            max_ctx = min(max_ctx, window + K + 1)
    num_kv_heads_per_rank = (num_kv_heads + tp_size - 1) // tp_size
    # Config-time approximations of the real allocation's inputs: the lazy
    # allocation reads draft_model.fc.weight.dtype and _draft_block_width()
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

    ``block_counts`` is the extent of each request's allocation (last valid
    table entry + 1), not the number of valid entries: a sliding window's
    evicted pages precede its live tail. Per-request only on the ``python`` V2
    backend, which propagates ``BAD_PAGE_INDEX``. The default ``cpp`` one maps
    it to 0 (kvCacheManagerV2Utils.cu), every row spans its full width, and this
    degenerates to the block-table-width bound upstream already applied. Do not
    read a per-request guarantee into it there.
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

    def __post_init__(self):
        self.batch_indices_cuda = torch.empty(
            [self.max_num_requests],
            dtype=torch.int,
            device="cuda",
        )

        self.is_spec_dec_tree = False
        self.is_spec_dec_dynamic_tree = False
        # Log the capture-dtype notice once per metadata object, not once per
        # layer per forward.
        self._warned_capture_dtype = False

        # Set up hidden state capture buffer
        if self.layers_to_capture is not None and len(self.layers_to_capture) > 0:
            self.layers_to_capture = sorted(list(self.layers_to_capture))
            self.num_capture_layers = len(self.layers_to_capture)
            # O(1) lookups for is_layer_capture() and maybe_capture_hidden_states()
            self._capture_layer_set = frozenset(self.layers_to_capture)
            self._layer_to_idx = {lid: i for i, lid in enumerate(self.layers_to_capture)}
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
        else:
            self.num_capture_layers = 0
            self._capture_layer_set = frozenset()
            self._layer_to_idx = {}

    def prepare(self):
        assert self.request_ids is not None

        num_seqs = len(self.request_ids)
        batch_indices = torch.arange(
            num_seqs, dtype=torch.int, device="cpu", pin_memory=prefer_pinned()
        )
        stager = self.step_input_stager
        if stager is None or not stager.copy(self.batch_indices_cuda[:num_seqs], batch_indices):
            self.batch_indices_cuda[:num_seqs].copy_(batch_indices, non_blocking=True)

        # Update slot mapping for DFlash context buffers
        worker = getattr(self, "_dflash_worker", None)
        if worker is not None and worker._ctx_buf_inited:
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
            assigned = {}
            for request_idx, rid in enumerate(self.request_ids[num_contexts:], num_contexts):
                if (
                    rid != ATTENTION_DP_DUMMY_REQUEST_ID
                    and rid < worker._graph_dummy_id_floor
                    and rid not in worker._req_to_slot
                ):
                    slot = worker._assign_slot(rid, updates=assigned)
                    if slot is None:
                        # Not fatal -- spec dec is lossless, so the dummy-slot
                        # fallback only costs acceptance. Warn so it is not silent.
                        logger.warning(
                            f"DFlash: no free drafter slot for generation request {rid}; "
                            "it shares the dummy slot and will draft poorly."
                        )
                        worker._draft_window_counters_get().record_seed(SEED_DUMMY)
                    else:
                        # On the unified cache the drafter's prompt K/V arrived in the
                        # request's own pages with the target's KV (disagg draft window):
                        # number the context to the prompt end. New requests have no
                        # in-flight predecessor; subsequent accepted tokens advance the
                        # device length during replay. Elsewhere the window starts empty.
                        position = 0
                        if worker._ctx_unified_cache:
                            token_offset = sum(self.seq_lens[:request_idx])
                            position = int(self.host_position_ids[token_offset])
                        ctx_len, seed = gen_window_seed(
                            worker._ctx_unified_cache, position, worker._max_ctx
                        )
                        if seed == SEED_WINDOW:
                            assigned[slot] = ctx_len
                        worker._draft_window_counters_get().record_seed(seed, ctx_len)
            worker._write_ctx_len(assigned)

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
                device="cpu",
                pin_memory=prefer_pinned(),
            )
            if stager is None or not stager.copy(worker._batch_to_slot[:num_seqs], mapping):
                worker._batch_to_slot[:num_seqs].copy_(mapping, non_blocking=True)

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
        """
        if self.captured_hidden_states is None:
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

    # TRTLLM_DFLASH_CTX_NO_HOST_SYNC state; class-level defaults (off) for workers built without __init__.
    _ctx_alloc_mode = "off"
    _ctx_alloc_plan = None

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
        self._req_ctx_pos = {}
        # Windowed arena: _ctx_len counts logical context tokens (and numbers
        # RoPE positions); _ctx_base is the logical index held in physical
        # column 0, so a slot's columns are [0, _ctx_len - _ctx_base).
        # _ctx_keep is the number of most recent tokens kept, 0 when the
        # arena is not windowed. _ctx_base is None unless the arena may be
        # windowed (then it stays 0 while _ctx_keep is 0).
        self._ctx_base = None
        self._ctx_base_host = None
        self._ctx_keep = 0
        # Whether the dense context arena may keep only a window per slot
        # (TRTLLM_DFLASH_WINDOWED_CTX_ARENA=1), decided once.
        self.windowed_ctx_arena = windowed_ctx_arena_enabled()
        # Snapshot for rolling back in-place _ctx_len updates when a forward
        # fails (or after warmup). See _ensure_spec_dec_state_restored.
        self._saved_ctx_len = None
        self._saved_ctx_len_host = None
        self._saved_ctx_base = None
        self._saved_ctx_base_host = None
        self._saved_req_ctx_pos = None
        self._ctx_len_restore_pending = False
        # Batch rows whose prefill context the current pass stored (TRTLLM_DFLASH_CONTEXT_DRAFT).
        self._ctx_stored_rows = None
        # Deferred kv_lens_cuda rewind state (see _prepare_kv_for_draft_forward,
        # _apply_kv_rewind_after_draft, _ensure_spec_dec_state_restored).
        self._kv_rewind_pending = False
        self._kv_rewind_amount = None
        self._kv_rewind_nc = None
        self._kv_rewind_bs = None
        self._batch_to_slot = None
        self._max_ctx = 0
        self._ctx_k_buf = None  # [max_batch+1, L, max_ctx+block, nkv, hd]
        self._ctx_v_buf = None
        # Set by _lazy_init_ctx_buffers; every context write switches on the
        # cache layout rather than on which kernel reads it.
        self._ctx_paged = False
        # [L, pages, K/V, nkv, page, hd] when privately allocated, or the draft
        # KV cache manager's per-layer pool views when bound to it.
        self._ctx_kv_buf = None
        # The manager _ctx_kv_buf is borrowed from, so a swap can be detected.
        self._ctx_kv_manager = None
        # The drafter's activation dtype, which its context K/V are computed in.
        # The pool may store them in a narrower dtype (``dflash_kv_storage``).
        self._ctx_compute_dtype = None
        # Static per-slot page table for the private arena. When bound to the
        # manager it is replaced by _ctx_block_tables, refreshed per iteration.
        self._ctx_page_table = None
        self._ctx_block_tables = None  # [max_batch+1, max_blocks_per_seq] int32
        self._ctx_block_indptr = None
        # Pages the manager's allocation spans for this request (last valid
        # entry + 1), per batch row. Saturates at the table width on the
        # default backend -- dflash_allocated_ctx_limit.
        self._ctx_block_counts = None
        self._ctx_block_cols = None  # 1..max_blocks_per_seq, for the extent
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
        self._dflash_attention_backend = spec_config.attention_backend
        # Disagg draft-window evidence (disaggregation/draft_kv.py), created on first use.
        self._draft_window_counters = None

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
        # The DFlash 2 selector indexes full-vocab codebooks by draft-token
        # id, so a d2t-remapped draft vocab would score the wrong tokens.
        if self._d2t is not None and getattr(draft_model, "is_dflash2", False):
            raise NotImplementedError(
                "DFlash 2 candidate selection requires a shared draft/target vocab "
                "(d2t vocab mapping is not supported)."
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

        Every layer must have one dtype: ``dtype`` (the drafter's activation
        dtype), or, with ``TRTLLM_DFLASH_FP8_DRAFT_KV=1`` (opt-in, off by
        default), FP8 E4M3 for a BF16 drafter whose draft layers the target's
        manager stores in FP8 (``dflash_kv_storage``).
        """
        if draft_kv_cache_manager is None:
            # No separate draft KV cache. Attention DP alone does NOT disable
            # it: _util.py skips that bail for an external drafter, which is
            # what DSpark is, so this drafter does get a manager under DP. The
            # reachable cases are the two-model paths, which never build one.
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
        pool_dtype = base.dtype
        if not (
            pool_dtype == dtype
            or (
                pool_dtype == torch.float8_e4m3fn
                and dtype == torch.bfloat16
                and kv_factor == 2
                and fp8_draft_kv_requested()
            )
        ):
            pool_dtype = dtype
        for i, layer in enumerate(layers):
            if tuple(layer.shape[1:]) != expected or layer.dtype != pool_dtype:
                # Fall back rather than fail: the private arena is what every
                # DFlash model shipped with, so an unrecognized pool costs the
                # old memory footprint, not the run.
                logger.warning(
                    f"DFlash: draft KV pool layer {i} is {tuple(layer.shape)} / {layer.dtype}, "
                    f"not {('pages',) + expected} / {pool_dtype}; using the private ctx arena."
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
        see the stride check below; attention_backend/utils.py hardcodes the V1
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
        max_blocks = mgr.max_blocks_per_seq
        self._ctx_block_tables = torch.zeros(
            (num_slots, max_blocks), dtype=torch.int32, device="cuda"
        )
        self._ctx_block_indptr = torch.arange(
            0, (num_slots + 1) * max_blocks, max_blocks, dtype=torch.int32, device="cuda"
        )
        self._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long, device="cuda")
        self._ctx_block_cols = torch.arange(1, max_blocks + 1, dtype=torch.long, device="cuda")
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

    def _refresh_ctx_block_tables(self, attn_metadata, num_seqs: int) -> bool:
        """Decode this iteration's draft block table into the persistent buffer.

        In place and fixed-shape so a captured graph keeps reading the same
        tensor. Returns False when there is no table to fill, i.e. every path
        that stayed on the private arena.
        """
        if self._ctx_block_tables is None or num_seqs <= 0:
            return False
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
        # pool, and the drafter addresses blocks, not planes.
        # clone(): .to() is a no-op for an int64 source, and the in-place ops
        # below would then edit attn_metadata's own tensor.
        encoded = src[self._ctx_pool_idx, :num_seqs, 0].to(torch.int64).clone()
        encoded.sub_(self._ctx_block_offset)
        # Before the clamp erases the placeholders: the allocation's extent,
        # i.e. last valid entry + 1. Not the number of valid entries -- a
        # sliding-window layer's evicted pages are placeholders BEFORE its live
        # tail (per-layer tables of a unified cache), so a count stops at the
        # window and caps every longer context there. Informative only on the
        # python V2 backend; the cpp one already mapped BAD_PAGE_INDEX to 0.
        valid_cols = (encoded >= 0) * self._ctx_block_cols[: encoded.size(1)]
        self._ctx_block_counts[:num_seqs].copy_(valid_cols.amax(dim=1))
        decoded = encoded.clamp_(min=0).div_(self._ctx_block_divisor, rounding_mode="floor")
        self._ctx_block_tables[:num_seqs].copy_(decoded.to(torch.int32))
        return True

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        self._validate_draft_attention_backend(draft_model)
        self._ctx_unified_cache = (
            draft_kv_cache_manager is not None
            and draft_kv_cache_manager is getattr(attn_metadata, "kv_cache_manager", None)
        )
        offsets_name = (
            "kv_cache_block_offsets" if self._ctx_unified_cache else "draft_kv_cache_block_offsets"
        )
        if draft_kv_cache_manager is not None and not hasattr(attn_metadata, offsets_name):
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

        # Recorded even when the buffers stay private, so that the estimation
        # pass falling back to the arena still rebinds once the real pool lands.
        self._ctx_kv_manager = draft_kv_cache_manager
        self._ctx_block_tables = None
        self._ctx_block_counts = None
        self._ctx_block_cols = None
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

        dtype = draft_model.fc.weight.dtype if hasattr(draft_model, "fc") else torch.bfloat16
        # The context K/V are computed in this dtype; a pool may store them narrower.
        self._ctx_compute_dtype = dtype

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
        self._ctx_len_host = [0] * num_slots
        if self.windowed_ctx_arena:
            self._ctx_base = torch.zeros(num_slots, dtype=torch.long, device="cuda")
            self._ctx_base_host = [0] * num_slots
        self._ctx_keep = 0
        self._batch_to_slot = torch.zeros(max_batch, dtype=torch.long, device="cuda")

        self._free_slots = deque(range(max_batch))
        self._req_to_slot = {}
        self._req_ctx_pos = {}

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
                # Gated on the drafter that actually runs the trtllm-gen ops:
                # one paging its own block decode the same way is not shaped
                # like them.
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
                # Only a manager that publishes and matches its own blocks can
                # hand back a reused prefix's drafter K/V; the private arena and
                # an unpaired draft pool both start every request at 0.
                self._ctx_reuse_addressable = self._ctx_unified_cache or bool(
                    getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False)
                )
            self._ctx_kv_last_page_len = torch.full(
                (num_slots,), page_size, dtype=torch.int32, device="cuda"
            )
        else:  # dense private arena (VANILLA, unpaged)
            self._ctx_keep = self._windowed_ctx_keep(draft_model, L)
            if self._ctx_keep:
                # Columns needed at once: the kept window, this step's
                # accepted tokens (written before compaction), and the
                # noise block the draft forward appends after them.
                capacity = min(
                    capacity, self._ctx_keep + self.max_draft_len + 1 + self._compute_block_size
                )
                logger.info(
                    f"DFlash: windowed ctx arena keeps the last {self._ctx_keep} context "
                    f"tokens per slot (capacity={capacity}, logical max_ctx={self._max_ctx})"
                )
            self._check_ctx_arena_fits(capacity, num_slots, L, nkv, hd, dtype, kv_factor)
            kv_shape = (num_slots, L, capacity, nkv, hd)
            self._ctx_k_buf = torch.zeros(kv_shape, dtype=dtype, device="cuda")
            # An MLA drafter stores one latent per token; leaving _ctx_v_buf as
            # None is what tells the write paths below there is no V half.
            self._ctx_v_buf = (
                torch.zeros(kv_shape, dtype=dtype, device="cuda") if kv_factor == 2 else None
            )
        self._ctx_buf_inited = True

        if not self._ctx_reuse_addressable and getattr(
            draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False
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

    def _windowed_ctx_keep(self, draft_model, num_layers: int) -> int:
        """Context tokens the dense arena must keep per slot, 0 to keep all.

        Bounded only when opted in and every draft layer attends through a
        finite left window: a query at block row i sits at column
        ``phys + i`` and reaches back ``window_left`` columns, so the last
        ``window_left + 1`` context tokens cover every row's key set.
        """
        if not self.windowed_ctx_arena:
            return 0
        resolve = getattr(draft_model, "_resolve_block_attention", None)
        if resolve is None:
            logger.warning("DFlash: windowed ctx arena requested but the drafter has no windows.")
            return 0
        lefts = [resolve(layer_idx)[1][0] for layer_idx in range(num_layers)]
        if not lefts or min(lefts) < 0:
            logger.warning(
                f"DFlash: windowed ctx arena requested but draft layer windows are {lefts}; "
                "keeping the full context."
            )
            return 0
        keep = max(lefts) + 1
        return keep if keep < self._max_ctx else 0

    def _compact_ctx_window(self, slots: torch.Tensor) -> None:
        """Shift each slot's columns left so at most ``_ctx_keep`` remain.

        Fixed-shape gather over the slot rows, so it is CUDA-graph safe; a
        slot already within the window shifts by 0. Duplicate (dummy) slots
        compute identical rows, so their concurrent writes agree.
        """
        phys = self._ctx_len[slots] - self._ctx_base[slots]
        shift = (phys - self._ctx_keep).clamp_(min=0)
        capacity = self._ctx_k_buf.size(2)
        cols = torch.arange(capacity, dtype=torch.long, device=slots.device)
        src = (cols.unsqueeze(0) + shift.unsqueeze(1)).clamp_(max=capacity - 1)
        for buf in (self._ctx_k_buf, self._ctx_v_buf):
            if buf is None:
                continue
            rows = buf[slots]  # [G, L, C, nkv, hd]
            index = src.view(src.size(0), 1, capacity, 1, 1).expand_as(rows)
            buf[slots] = rows.gather(2, index)
        self._ctx_base[slots] += shift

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

    def _ctx_alloc_tokens(self, request_ids) -> List[int]:
        """Each context row's allocated length in tokens, in whole ctx pages.

        Read from the KV cache manager's host-side capacity, which it sized
        before this forward. The device block-table extent
        (``_ctx_block_counts``) holds the same bound, but reading it back is a
        D2H copy that waits for every kernel queued ahead of it, i.e. the
        whole context forward, and so serializes the host with the GPU on
        every context iteration. A manager without a host-side capacity keeps
        that read.
        """
        kv_cache_map = getattr(self._ctx_kv_manager, "kv_cache_map", None)
        page = self._ctx_page_size
        if kv_cache_map is not None:
            caches = [kv_cache_map.get(req_id) for req_id in request_ids]
            if all(cache is not None for cache in caches):
                return [-(-cache.capacity // page) * page for cache in caches]
        return (self._ctx_block_counts[: len(request_ids)] * page).tolist()

    def _draft_window_counters_get(self) -> DraftWindowCounters:
        """This worker's draft-window counters (``disaggregation/draft_kv.py``)."""
        counters = getattr(self, "_draft_window_counters", None)
        if counters is None:
            counters = DraftWindowCounters(role="unified" if self._ctx_unified_cache else "private")
            self._draft_window_counters = counters
        return counters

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
                return None
            slot = self._free_slots.popleft()
            self._req_to_slot[req_id] = slot
            clear(slot)
        return self._req_to_slot[req_id]

    def _get_ctx_paged_append(self) -> Callable[..., None]:
        """flashinfer paged append, shared by the TRTLLM and FA4 backends."""
        if self._ctx_paged_append is None:
            self._ctx_paged_append = get_dflash_paged_append()
        return self._ctx_paged_append

    def _ctx_store_compute_dtype(self) -> torch.dtype:
        """The dtype the context K/V are computed in before they are stored.

        The context cache's dtype, except for a storage-only one (an FP8 draft
        pool), whose K/V are computed in the drafter's activation dtype and cast
        on store (``_store_context_kv_paged``).
        """
        cache_dtype = self._ctx_kv_buf[0].dtype if self._ctx_paged else self._ctx_k_buf.dtype
        if not is_storage_only_dtype(cache_dtype):
            return cache_dtype
        return kv_compute_dtype(cache_dtype, self._ctx_compute_dtype)

    def _store_context_kv_paged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        strided: bool = False,
    ) -> None:
        """Append the context K/V ``[rows, L, nkv, hd]`` into the paged context, per layer.

        K/V in the pool's dtype are appended as they are; a storage-only pool
        (FP8) gets them through ``to_kv_storage``'s saturating cast. With ``strided``
        each layer's view is passed as is when its last dim is contiguous.
        """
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
            cache = self._ctx_kv_buf[layer_idx]
            key = to_kv_storage(k[:, layer_idx], cache.dtype)
            value = to_kv_storage(v[:, layer_idx], cache.dtype)
            if not strided or key.stride(-1) != 1 or value.stride(-1) != 1:
                key, value = key.contiguous(), value.contiguous()
            append_paged_kv_cache(
                append_key=key,
                append_value=value,
                batch_indices=rows_i32,
                positions=positions_i32,
                paged_kv_cache=cache,
                kv_indices=kv_indices,
                kv_indptr=kv_indptr,
                kv_last_page_len=self._ctx_kv_last_page_len,
                kv_layout="HND",
            )

    def _prepare_attn_metadata_for_dflash(self, attn_metadata, spec_metadata):
        """Save attn_metadata fields that DFlash modifies during forward."""
        is_capturing = torch.cuda.is_current_stream_capturing()

        if spec_metadata.is_cuda_graph and not is_capturing:
            # kv_lens_cuda is a TRTLLM-metadata attribute; other backends
            # (e.g. FlashInfer) keep no device-side KV lengths on the target
            # metadata, so there is nothing to save there. The kv-length
            # bump/rewind sites below hasattr-guard the same field.
            fields = ["_seq_lens", "_seq_lens_cuda"]
            if hasattr(attn_metadata, "kv_lens_cuda"):
                fields.append("kv_lens_cuda")
            attn_metadata.prepare_for_spec_dec(*fields)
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
            self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size

            if batch_size > num_contexts:
                attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True

            attn_metadata.update_for_spec_dec()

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
        """Seed every generation row's slot from this batch's positions; warmup only.

        Only CUDA-graph warmup runs a graph batch eagerly. Its dummy requests reuse
        ids across batches, so a slot keeps the previous batch's length -- which the
        replay after each capture advances for good -- while this batch may give the
        same id far fewer pages. A unified cache's allocation check then traps.
        """
        request_ids = spec_metadata.request_ids or []
        num_contexts = max(0, len(request_ids) - spec_metadata.num_generations)
        seq_lens = spec_metadata.seq_lens
        token_offset = sum(seq_lens[:num_contexts])
        updates = {}
        for rid, seq_len in zip(request_ids[num_contexts:], seq_lens[num_contexts:]):
            slot = self._req_to_slot.get(rid)
            if slot is not None and rid != ATTENTION_DP_DUMMY_REQUEST_ID:
                position = int(spec_metadata.host_position_ids[token_offset])
                updates[slot] = min(position, self._max_ctx)
            token_offset += seq_len
        self._write_ctx_len(updates)

    def _advance_ctx_len(self, slots: torch.Tensor, num_accepted: torch.Tensor) -> None:
        """Add this step's accepted tokens to the context lengths of ``slots``, on the device.

        Padding, warmup and attention-DP dummy rows share the dummy slot, which no request owns
        or frees. Emptying it right after the add keeps it at 0 between steps: those rows attend
        no context, and their next context K / V starts at column 0, inside the padding
        request's own pages (past them, its page-table row maps page 0, another request's).
        The store is to a fixed slot, so a captured step replays it. A unified cache's
        allocation check relies on it: a dummy row's pages are the padding request's.
        """
        self._ctx_len[slots] += num_accepted
        self._ctx_len.clamp_(max=self._max_ctx)
        self._empty_dummy_slot()

    def _empty_dummy_slot(self) -> None:
        """Empty the dummy slot, as ``_advance_ctx_len`` does after every add."""
        self._ctx_len[self._dummy_slot].zero_()
        if self._ctx_base is not None:
            # The windowed arena's base moves with the length; empty is (0, 0).
            self._ctx_base[self._dummy_slot].zero_()

    def _store_step_context(
        self,
        draft_model,
        gen_hs: torch.Tensor,
        slots: torch.Tensor,
        rows: torch.Tensor,
        ctx_len: torch.Tensor,
        num_accepted: Optional[torch.Tensor] = None,
    ) -> None:
        """Store the drafter context K/V of each request's ``K + 1`` captured target rows.

        Row ``r`` of a request goes to position ``ctx_len + r`` of its context: by batch row
        (``rows``) in the KV cache manager's pages, else by slot. Rows at or past
        ``num_accepted`` are zeroed but still written; without ``num_accepted`` every row is
        stored as computed.
        """
        offsets = torch.arange(gen_hs.shape[0] // slots.shape[0], dtype=torch.long, device="cuda")
        projected_to_store = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
        if self._ctx_base is None:
            col_idx = ctx_len.unsqueeze(1) + offsets.unsqueeze(0)
        else:
            # Windowed arena: physical columns.
            col_idx = (ctx_len - self._ctx_base[slots]).unsqueeze(1) + offsets.unsqueeze(0)
        if self._ctx_block_tables is not None:
            # Bound by what the manager handed THIS request: the masked
            # entries below are still written (fixed-size, for graph
            # safety) and a placeholder page resolves to another's.
            gen_capacity = self._ctx_block_counts[rows] * self._ctx_page_size
            col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(min=0)
        elif self._ctx_keep:
            col_idx = col_idx.clamp(max=self._ctx_k_buf.size(2) - 1)
        else:
            col_idx = col_idx.clamp(max=self._max_ctx - 1)
        col_long = col_idx.reshape(-1)
        pos_flat = (ctx_len.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)

        # Fast path: store the pre-projected/pre-RoPE'd K/V.
        # dflash_forward reads these directly via cache_batch_idx.
        compute_dtype = self._ctx_store_compute_dtype()
        k_new, v_new = draft_model.precompute_context_kv(
            projected_to_store.to(compute_dtype), pos_flat
        )
        if num_accepted is not None:
            # Fixed-size writes for CUDA graph compatibility:
            # Write ALL entries but zero out invalid ones. Invalid
            # writes land at clamped column indices beyond valid
            # _ctx_len range, so they're harmless.
            write_mask = offsets.unsqueeze(0) < num_accepted.unsqueeze(1)
            mask_bc = write_mask.view(-1, 1, 1, 1).to(k_new.dtype)
            k_new.mul_(mask_bc)
            if v_new is not None:
                v_new.mul_(mask_bc)
        if self._ctx_paged:
            # Batch positions of the gen requests key the manager's
            # per-request block table; slots key the private one.
            keys = rows if self._ctx_block_tables is not None else slots
            rows_long = keys.unsqueeze(1).expand_as(col_idx).reshape(-1)
            self._store_context_kv_paged(k_new, v_new, rows_long, col_long)
        else:  # VANILLA DFlash backend (FlashAttention)
            slot_long = slots.unsqueeze(1).expand_as(col_idx).reshape(-1)
            self._ctx_k_buf[slot_long, :, col_long] = k_new
            if v_new is not None:
                self._ctx_v_buf[slot_long, :, col_long] = v_new

    def _commit_context(
        self, slots: torch.Tensor, num_accepted: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        """Commit a step's stored context: advance the lengths, then ``_settle_context``."""
        self._advance_ctx_len(slots, num_accepted)
        return self._settle_context(slots, rows)

    def _settle_context(self, slots: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Compact a windowed arena's slots to their window; return the lengths the drafter reads."""
        if self._ctx_keep and not self._ctx_paged:
            self._compact_ctx_window(slots)
        return self._drafter_context_lengths(slots, rows)

    def _drafter_context_lengths(self, slots: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """The context each request's draft block appends after and attends over."""
        if self._ctx_base is None:
            num_ctx = self._ctx_len[slots]
        else:
            # Windowed arena: the physical length the draft forward appends
            # after and attends over.
            num_ctx = self._ctx_len[slots] - self._ctx_base[slots]
        if self._ctx_block_tables is not None:
            # The store clamps columns to the request's allocation, so a
            # context that outruns it has its tail written over the last
            # valid slot. Truncate what is advertised to match, or the read
            # attends that clobbered value -- or another request's page.
            block_size = self._compute_block_size
            allocated = dflash_allocated_ctx_limit(
                self._ctx_block_counts, self._ctx_page_size, block_size
            )[rows]
            if self._ctx_unified_cache:
                self._check_block_within_allocation(num_ctx, allocated, block_size)
            num_ctx = torch.minimum(num_ctx, allocated)
        return num_ctx

    def _drafter_inputs(
        self,
        noise_embedding: torch.Tensor,
        query_positions: torch.Tensor,
        num_ctx_per_req: torch.Tensor,
        slots: torch.Tensor,
        rows: torch.Tensor,
        first_prev_tokens: torch.Tensor,
    ) -> dict:
        """The draft forward's inputs, ``prepare_1st_drafter_inputs``' result."""
        return {
            "noise_embedding": noise_embedding,
            "query_positions": query_positions,
            "num_ctx_per_req": num_ctx_per_req,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            # Slots index the private arena; the manager's block table is keyed
            # by batch position, so the drafter reads its own rows there.
            "ctx_cache_batch_idx": rows if self._ctx_block_tables is not None else slots,
            # Anchor token per gen request (block slot 0): last accepted
            # token. The dspark Markov chain conditions its first step on it.
            "first_prev_tokens": first_prev_tokens,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            ),
        }

    def _write_ctx_len(
        self, updates: dict[int, int], base_updates: Optional[dict[int, int]] = None
    ) -> None:
        """Apply a slot-to-length mapping to _ctx_len in one async scatter.

        A slot's _ctx_base comes from ``base_updates``; without an entry it
        is 0 for a slot reset to length 0 and otherwise unchanged.
        """
        if not updates:
            return
        if self._ctx_base is None:
            for slot, value in updates.items():  # Update host side mirror
                self._ctx_len_host[slot] = value

            slots, values = zip(*updates.items())
            pinned = prefer_pinned()
            slots_pinned = torch.tensor(slots, dtype=torch.long, pin_memory=pinned)
            vals_pinned = torch.tensor(values, dtype=torch.long, pin_memory=pinned)
            self._ctx_len.index_copy_(
                0,
                slots_pinned.to("cuda", non_blocking=True),
                vals_pinned.to("cuda", non_blocking=True),
            )
            return
        # Windowed arena: each slot's base moves with its length.
        base_updates = base_updates or {}
        bases = {}
        for slot, value in updates.items():  # Update host side mirror
            self._ctx_len_host[slot] = value
            if slot in base_updates:
                bases[slot] = base_updates[slot]
            elif value == 0:
                bases[slot] = 0
            else:
                bases[slot] = self._ctx_base_host[slot]
            self._ctx_base_host[slot] = bases[slot]

        slots, values = zip(*updates.items())
        pinned = prefer_pinned()
        slots_pinned = torch.tensor(slots, dtype=torch.long, pin_memory=pinned)
        vals_pinned = torch.tensor(values, dtype=torch.long, pin_memory=pinned)
        bases_pinned = torch.tensor(
            [bases[slot] for slot in slots], dtype=torch.long, pin_memory=pinned
        )
        slots_cuda = slots_pinned.to("cuda", non_blocking=True)
        self._ctx_len.index_copy_(0, slots_cuda, vals_pinned.to("cuda", non_blocking=True))
        self._ctx_base.index_copy_(0, slots_cuda, bases_pinned.to("cuda", non_blocking=True))

    def _restore_ctx_len_host(self) -> None:
        """Roll the host shadows back to their pre-forward snapshot."""
        if self._saved_ctx_len_host is not None:
            self._ctx_len_host = list(self._saved_ctx_len_host)
        if self._saved_ctx_base_host is not None:
            self._ctx_base_host = list(self._saved_ctx_base_host)
        if self._saved_req_ctx_pos is not None:
            self._req_ctx_pos = dict(self._saved_req_ctx_pos)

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
        # Rows stored by this call, for the context-pass draft; none until a row is stored.
        self._ctx_stored_rows = set() if context_draft_enabled() else None
        if not hasattr(draft_model, "fc") or not hasattr(draft_model, "hidden_norm"):
            return

        num_ctx_tokens = attn_metadata.num_ctx_tokens
        if num_ctx_tokens == 0:
            return

        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        if captured_hs is None:
            return

        # Project context tokens through fc + hidden_norm
        ctx_hs = captured_hs[:num_ctx_tokens]
        ctx_proj = draft_model.project_target_hidden(ctx_hs)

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
        ctx_alloc = (
            self._ctx_alloc_tokens(spec_metadata.request_ids[:num_contexts])
            if self._ctx_block_tables is not None
            else None
        )
        # Paged store of the whole pass: the loop only does the host bookkeeping and lists
        # each stored chunk of at least _BATCH_STORE_MIN_TOKENS as (offset in ctx_proj,
        # tokens, first position, row); the others are stored in the loop, one by one.
        pending = [] if batch_prefill_store_enabled() and self._ctx_paged else None
        for i in range(num_contexts):
            req_id = spec_metadata.request_ids[i]
            slen = int(attn_metadata._seq_lens[i])
            chunk_proj = ctx_proj[offset : offset + slen].detach()
            # Only the first position of a chunk is read from the device positions, and only
            # without host positions; the batched store builds its own.
            chunk_pos = None
            if pending is None:
                chunk_pos = position_ids[offset : offset + slen].long().detach()

            if slen == 0:
                first_pos = 0
            elif host_pos is not None:
                first_pos = int(host_pos[offset])
            elif chunk_pos is None:
                first_pos = position_ids[offset].item()
            else:
                first_pos = chunk_pos[0].item()

            # A chunk continues what we already stored only if it starts exactly
            # where the previous one ended. Everything else -- a fresh request, a
            # request id reused after completion, a prefill restarted after
            # preemption -- has to start from a clean slot.
            prev_pos = self._req_ctx_pos.get(req_id)
            reset = prev_pos != first_pos
            if self._assign_slot(req_id, reset=reset, updates=ctx_len_updates) is None:
                logger.warning("DFlash: no free slots, skipping context store")
                self._draft_window_counters_get().record_fallback(
                    FALLBACK_NO_FREE_SLOT, f"request={req_id}"
                )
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
                # Request-level, like the no-free-slots path above: truncating
                # would silently draft from a stale prefix, but killing the
                # forward would take every other in-flight request with it.
                logger.warning(
                    f"DFlash: ctx overflow on slot {slot} "
                    f"({cur} + {slen} > {cap}); skipping its context "
                    "store, so this request drafts nothing."
                )
                self._draft_window_counters_get().record_fallback(
                    FALLBACK_CTX_OVERFLOW, f"request={req_id} cur={cur} len={slen} cap={cap}"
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
            if self._ctx_stored_rows is not None and actual > 0:
                self._ctx_stored_rows.add(i)
            chunk_proj_cast = None
            if pending is not None and actual >= _BATCH_STORE_MIN_TOKENS:
                ctx_len_updates[slot] = end
                # Manager block tables are keyed by batch position, the private
                # arena's by slot. See _ctx_paged_index_args.
                pending.append(
                    (offset, actual, cur, i if self._ctx_block_tables is not None else slot)
                )
            elif actual > 0:
                cast_dtype = (
                    self._ctx_store_compute_dtype()
                    if pending is None
                    else self._ctx_kv_buf[0].dtype
                )
                chunk_proj_cast = chunk_proj[:actual].to(cast_dtype)
            if chunk_proj_cast is not None:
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
                    self._store_context_kv_paged(
                        chunk_k,
                        chunk_v,
                        torch.full((actual,), row, dtype=torch.long, device="cuda"),
                        local_pos,
                    )
                elif self._ctx_keep:  # VANILLA, windowed arena
                    # A slot reset this iteration holds nothing yet: its first
                    # physical column is logical position `cur` (non-zero when
                    # block reuse skipped a prefix), so any stale base from the
                    # slot's previous occupant must not be used.
                    reset_now = ctx_len_updates.get(slot) == 0
                    base_cur = (
                        cur if reset_now else ctx_base_updates.get(slot, self._ctx_base_host[slot])
                    )
                    phys_cur = cur - base_cur
                    if phys_cur < 0:
                        logger.warning(
                            f"DFlash windowed arena: slot {slot} (req {req_id}) has base "
                            f"{base_cur} > ctx_len {cur} (first_pos={first_pos}, "
                            f"prev_pos={prev_pos}, reset={reset}, "
                            f"pending_len={ctx_len_updates.get(slot)}, "
                            f"host_len={self._ctx_len_host[slot]}, "
                            f"host_base={self._ctx_base_host[slot]}); restarting the "
                            f"slot window at {cur}."
                        )
                        base_cur = cur
                        phys_cur = 0
                    n_keep = min(actual, self._ctx_keep)
                    drop = max(0, phys_cur + n_keep - self._ctx_keep)
                    if drop > 0:
                        # Older columns no window can reach any more.
                        kept = phys_cur - drop
                        self._ctx_k_buf[slot, :, :kept] = self._ctx_k_buf[
                            slot, :, drop:phys_cur
                        ].clone()
                        if self._ctx_v_buf is not None:
                            self._ctx_v_buf[slot, :, :kept] = self._ctx_v_buf[
                                slot, :, drop:phys_cur
                            ].clone()
                        phys_cur = kept
                    tail_k = chunk_k[actual - n_keep :].permute(1, 0, 2, 3)
                    self._ctx_k_buf[slot, :, phys_cur : phys_cur + n_keep] = tail_k
                    if chunk_v is not None:
                        tail_v = chunk_v[actual - n_keep :].permute(1, 0, 2, 3)
                        self._ctx_v_buf[slot, :, phys_cur : phys_cur + n_keep] = tail_v
                    ctx_base_updates[slot] = end - (phys_cur + n_keep)
                else:  # VANILLA DFlash backend (FlashAttention)
                    self._ctx_k_buf[slot, :, cur:end] = chunk_k.permute(1, 0, 2, 3)
                    if chunk_v is not None:
                        self._ctx_v_buf[slot, :, cur:end] = chunk_v.permute(1, 0, 2, 3)
            offset += slen

        if pending:
            self._store_prefill_chunks(draft_model, ctx_proj, pending)
        self._write_ctx_len(ctx_len_updates, ctx_base_updates)

    def _store_prefill_chunks(
        self, draft_model, ctx_proj: torch.Tensor, chunks: List[tuple]
    ) -> None:
        """Store the context K/V of ``chunks`` in one pass over the paged pool.

        ``chunks`` is a list of ``(offset in ctx_proj, tokens, first position, row)``, one per
        stored request of at least ``_BATCH_STORE_MIN_TOKENS`` tokens. Every step is per row
        (norms, RoPE position, page and offset) apart from the K/V GEMM, whose rows come out
        the same in a call of the whole pass as in a call of their own chunk.
        """
        total = sum(tokens for _, tokens, _, _ in chunks)
        first = chunks[0][0]
        last = chunks[-1][0] + chunks[-1][1]
        if last - first == total:  # consecutive slices: no request in between was skipped
            chunk_proj = ctx_proj[first:last]
        else:
            chunk_proj = torch.cat([ctx_proj[o : o + n] for o, n, _, _ in chunks])
        chunk_proj = chunk_proj.detach().to(self._ctx_kv_buf[0].dtype)
        # Rows and slot-local positions (see _store_prefill_context) from one host buffer, in
        # one async copy: [0] the rows, [1] the positions.
        index = torch.empty((2, total), dtype=torch.int32, pin_memory=prefer_pinned())
        start = 0
        for _, tokens, cur, row in chunks:
            index[0, start : start + tokens] = row
            torch.arange(cur, cur + tokens, out=index[1, start : start + tokens])
            start += tokens
        rows, local_pos = index.to(ctx_proj.device, non_blocking=True)
        chunk_k, chunk_v = draft_model.precompute_context_kv(chunk_proj, local_pos)
        self._store_context_kv_paged(chunk_k, chunk_v, rows, local_pos, strided=True)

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
            self._ctx_len.copy_(self._saved_ctx_len)
            if self._saved_ctx_base is not None:
                self._ctx_base.copy_(self._saved_ctx_base)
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
        K = spec_metadata.runtime_draft_len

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
        if (
            self._ctx_unified_cache
            and spec_metadata.is_cuda_graph
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._reseed_warmup_generation_slots(spec_metadata)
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
            if self._ctx_base is not None:
                self._saved_ctx_base = self._ctx_base.clone()
                self._saved_ctx_base_host = list(self._ctx_base_host)
            self._saved_req_ctx_pos = dict(self._req_ctx_pos)
            self._ctx_len_restore_pending = True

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
        if num_gens > 0 and isinstance(attn_metadata.kv_cache_manager, MambaHybridCacheManager):
            attn_metadata.kv_cache_manager.update_mamba_states(
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                state_indices=attn_metadata.mamba_metadata.state_indices,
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
                num_seqs = len(spec_metadata.request_ids)
                mapping = [
                    self._req_to_slot.get(rid, self._dummy_slot)
                    for rid in spec_metadata.request_ids
                ]
                self._batch_to_slot[:num_seqs].copy_(
                    torch.tensor(
                        mapping, dtype=torch.long, device="cpu", pin_memory=prefer_pinned()
                    ),
                    non_blocking=True,
                )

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

        # The drafter takes rows [first_drafted, batch_size): the generation rows, and with
        # TRTLLM_DFLASH_CONTEXT_DRAFT=1 the context rows ending their prompt in this pass.
        first_drafted = num_contexts
        if context_draft_enabled() and num_contexts > 0:
            first_drafted = self._context_draft_start(spec_metadata, num_contexts)
            if first_drafted < num_contexts:
                inputs = self._with_context_rows(
                    inputs, accepted_tokens, first_drafted, num_contexts, num_gens, draft_model
                )
        num_drafted = batch_size - first_drafted

        if num_drafted > 0:
            with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager):
                hidden_states_out = draft_model.dflash_forward(
                    noise_embedding=inputs["noise_embedding"],
                    query_positions=inputs["query_positions"],
                    num_ctx_per_req=inputs["num_ctx_per_req"],
                    ctx_k_cache=inputs["ctx_k_cache"],
                    ctx_v_cache=inputs["ctx_v_cache"],
                    ctx_cache_batch_idx=inputs["ctx_cache_batch_idx"],
                    ctx_kv_cache=inputs["ctx_kv_cache"],
                    ctx_page_table=inputs["ctx_page_table"],
                )

                # Gather K logits per gen request from the block outputs.
                # hidden_states_out is flat: [num_drafted * block_size, hidden_dim].
                # Which block slots carry them is a drafter-family convention,
                # resolved through _draft_slot_ids.
                block_size = self._compute_block_size
                gen_gather_ids = self._draft_slot_ids(draft_model, num_drafted, block_size, K)
                # Shields only the last request: at block_size == K with
                # shift_label off, slots run 1..K, so every request reads the
                # next one's slot 0 and the last overruns. Degrades, never raises.
                gen_gather_ids = gen_gather_ids.clamp(max=hidden_states_out.shape[0] - 1)

                gen_hidden_states = hidden_states_out[gen_gather_ids]
                gen_logits = draft_model.logits_processor(
                    gen_hidden_states, draft_model.lm_head, attn_metadata, True
                )
                # The drafter shares the target's lm_head but not its logits
                # processor; apply the logit transform its config declares.
                apply_logit_transform = getattr(draft_model, "apply_draft_logit_transform", None)
                if apply_logit_transform is not None:
                    gen_logits = apply_logit_transform(gen_logits)

                vocab_size = gen_logits.shape[-1]
                gen_logits = gen_logits.reshape(num_drafted, K, vocab_size)

                gen_logits = self._refine_block_logits(
                    draft_model, gen_logits, inputs, spec_metadata
                )

                # DFlash 2: replace the independent per-position picks with one
                # coherent path through the block (absent for plain DFlash).
                has_selector = getattr(draft_model, "has_candidate_selector", False)
                if has_selector and spec_metadata.wants_advanced_draft_sampling:
                    gen_draft_tokens, vocab_size = self._sample_dflash2_block(
                        draft_model,
                        gen_logits,
                        gen_hidden_states.reshape(num_drafted, K, -1),
                        inputs["first_prev_tokens"],
                        spec_metadata,
                        first_drafted,
                        batch_size,
                    )
                else:
                    if has_selector:
                        gen_logits = self._apply_dflash2_selector(
                            draft_model,
                            gen_logits,
                            gen_hidden_states.reshape(num_drafted, K, -1),
                            inputs["first_prev_tokens"],
                            spec_metadata,
                        )
                        vocab_size = gen_logits.shape[-1]
                    gen_draft_tokens = self.sample_draft_tokens(
                        gen_logits,
                        spec_metadata,
                        batch_size,
                        num_contexts=first_drafted,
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
                        spec_metadata.request_ids[first_drafted:batch_size],
                        draft_model,
                        gen_hidden_states.reshape(num_drafted, K, -1),
                        inputs["first_prev_tokens"],
                        gen_draft_tokens,
                    )

        else:
            gen_draft_tokens = torch.empty((0, K), dtype=torch.int32, device="cuda")

        # Context requests the block worker does not draft (zero placeholder
        # token); fill their draft-prob slot rows with a one-hot placeholder so
        # they are a legal distribution when they become gen requests next iter.
        # Written after the drafted rows' scatter, at its vocab width.
        gen_vocab = vocab_size if num_drafted > 0 else None
        self.write_context_onehot_draft_probs(
            spec_metadata, first_drafted, num_drafted, K, gen_vocab
        )
        if context_draft_enabled() and num_contexts > 0:
            self._mark_context_rows(spec_metadata, first_drafted, num_contexts)

        if first_drafted > 0 and num_drafted > 0:
            ctx_draft_tokens = torch.zeros((first_drafted, K), dtype=torch.int32, device="cuda")
            next_draft_tokens = torch.cat([ctx_draft_tokens, gen_draft_tokens], dim=0)
        elif first_drafted > 0:
            next_draft_tokens = torch.zeros((first_drafted, K), dtype=torch.int32, device="cuda")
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
            self._ctx_len.copy_(self._saved_ctx_len)
            if self._ctx_base is not None:
                self._ctx_base.copy_(self._saved_ctx_base)
            self._restore_ctx_len_host()
        self._ctx_len_restore_pending = False

        return {
            "logits": raw_logits,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }

    def _context_draft_start(self, spec_metadata, num_contexts: int) -> int:
        """First context row the drafter takes in this pass (``context_draft_start``), host-side.

        Eager passes only: a CUDA-graph pass has no context rows, and a pass run inside a
        capture keeps the placeholder.
        """
        if spec_metadata.is_cuda_graph or torch.cuda.is_current_stream_capturing():
            return num_contexts
        return context_draft_start(
            num_contexts, getattr(spec_metadata, "context_last_chunk", None), self._ctx_stored_rows
        )

    def _drafter_position_limit(self, draft_model) -> Optional[int]:
        """Largest position the drafter's RoPE table holds, or None when it has no table."""
        if not getattr(draft_model, "_rope_initialized", True):
            draft_model._init_rope()
        table = getattr(draft_model, "_rotary_cos_sin", None)
        return None if table is None else table.shape[0] - 1

    def _with_context_rows(
        self,
        inputs: dict,
        accepted_tokens: torch.Tensor,
        first: int,
        num_contexts: int,
        num_gens: int,
        draft_model,
    ) -> dict:
        """The draft forward's inputs with context rows ``[first, num_contexts)`` before the gens.

        A context row is laid out as a generation row whose anchor is the token the
        target sampled for it in this pass: the block's slot 0 holds that token at
        position ``ctx_len`` (the prompt's stored context length, which has no feature
        for the anchor yet), the mask slots follow at ``ctx_len + j``, and the block
        attends over the context the prefill store just wrote, addressed by batch row
        (the manager's block table) or by slot (the private arena) as the store wrote it.
        Nothing is stored or committed for it here. The positions are clamped to the
        drafter's RoPE table, which leaves every position inside it unchanged.
        """
        count = num_contexts - first
        rows = torch.arange(first, num_contexts, dtype=torch.long, device="cuda")
        slots = self._batch_to_slot[first:num_contexts]
        anchor = accepted_tokens[first:num_contexts, 0].long()
        block_size = self._compute_block_size
        j_block = torch.arange(block_size, dtype=torch.long, device="cuda")
        ctx_len = self._ctx_len[slots].clamp(max=self._max_ctx)
        positions = ctx_len.unsqueeze(1) + j_block.unsqueeze(0)
        limit = self._drafter_position_limit(draft_model)
        if limit is not None:
            positions.clamp_(max=limit)
        num_ctx = self._drafter_context_lengths(slots, rows)

        embed_tokens = draft_model.draft_model_full.model.embed_tokens
        mask_tok = torch.full(
            (1,), int(self._resolved_mask_token_id), dtype=torch.long, device="cuda"
        )
        combined_embed = embed_tokens(torch.cat([anchor, mask_tok], dim=0))
        noise = combined_embed[count].expand(count, block_size, -1).clone()
        noise[:, 0, :] = combined_embed[:count]
        keys = rows if self._ctx_block_tables is not None else slots

        merged = dict(inputs)
        if num_gens > 0:
            noise = torch.cat([noise, inputs["noise_embedding"]], dim=0)
            positions = torch.cat([positions, inputs["query_positions"]], dim=0)
            num_ctx = torch.cat([num_ctx, inputs["num_ctx_per_req"]], dim=0)
            keys = torch.cat([keys, inputs["ctx_cache_batch_idx"]], dim=0)
            anchor = torch.cat([anchor, inputs["first_prev_tokens"]], dim=0)
        merged["noise_embedding"] = noise
        merged["query_positions"] = positions
        merged["num_ctx_per_req"] = num_ctx
        merged["ctx_cache_batch_idx"] = keys
        merged["first_prev_tokens"] = anchor
        return merged

    def _mark_context_rows(self, spec_metadata, first: int, num_contexts: int) -> None:
        """Hand the slots of the drafted context rows to the next step's padding one-hot.

        ``SpecMetadata.write_padding_onehot_draft_probs`` must leave their draft-prob rows alone:
        they hold the distribution the drafts were drawn from.
        """
        host_slots = getattr(spec_metadata, "context_row_slot_ids", None)
        state = getattr(spec_metadata, "context_draft_state", None)
        if state is not None and host_slots is not None and len(host_slots) == num_contexts:
            state["drafted_slots"] = frozenset(host_slots[first:num_contexts])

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

    def _sample_dflash2_block(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        block_hidden_states: torch.Tensor,
        anchor_tokens: torch.Tensor,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, int]:
        """Sample DFlash 2 drafts ancestrally for rejection sampling.

        Each position is drawn under the token drawn before it, and the distribution it was
        drawn from is stored in ``draft_probs``. Returns the ``[num_gens, K]`` int32 tokens and
        the vocab size.
        """
        selector = draft_model.candidate_selector
        full_vocab = selector.predecessor_codebook.shape[0]
        candidate_ids, unary_logits, _ = self._dflash2_global_top_k(
            gen_logits, spec_metadata, top_k=selector.top_k, full_vocab=full_vocab
        )
        gen = slice(num_contexts, batch_size)
        sampling_params = (
            spec_metadata.request_temperatures[gen],
            spec_metadata.request_top_ks[gen],
            spec_metadata.request_top_ps[gen],
            spec_metadata.request_min_ps[gen],
        )

        def sample_step(step: int, scores: torch.Tensor):
            # CUDA-graph padding rows can be NaN; neutralize them so every draw stays in the row.
            scores = scores.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            seed, offset = self._rng_state_per_request(
                spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_draft_slot(step)
            )
            return self._sample_from_logits_with_probs(
                spec_metadata.advanced_sampling_mode,
                scores,
                *sampling_params,
                seed=seed,
                offset=offset,
            )

        tokens, proposal = draft_model.sample_candidate_path(
            candidate_ids, unary_logits, block_hidden_states, anchor_tokens.long(), sample_step
        )
        compact = getattr(spec_metadata, "compact_draft_probs", None)
        if compact is not None:
            # TRTLLM_RS_COMPACT_DRAFT_PROBS: the same rows as records.
            compact.write_rows(
                spec_metadata.batch_slot_ids[gen], candidate_ids, proposal, full_vocab
            )
            spec_metadata.draft_probs_last_dim = full_vocab
        elif spec_metadata.draft_probs is not None:
            draft_probs = spec_metadata.draft_probs
            slots = spec_metadata.batch_slot_ids[gen]
            num_steps = tokens.shape[1]
            # A device-side zero: CUDA graph capture rejects copying a Python scalar.
            draft_probs[slots, :num_steps, :full_vocab] = draft_probs.new_zeros(())
            steps = torch.arange(num_steps, device=tokens.device)
            draft_probs[slots[:, None, None], steps[:, None], candidate_ids] = proposal
            spec_metadata.draft_probs_last_dim = full_vocab
        # DFlash 2 drafters share the target vocabulary, so there is no d2t to apply.
        return tokens.to(torch.int32), full_vocab

    def _apply_dflash2_selector(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        block_hidden_states: torch.Tensor,
        anchor_tokens: torch.Tensor,
        spec_metadata,
    ) -> torch.Tensor:
        """Replace DFlash's independent per-position picks with the DFlash 2
        candidate selector's chosen path, for argmax drafting.

        Returns full-vocab ``[num_gens, K, vocab]`` logits carrying only each
        position's top-k candidates, scored under the predecessor the walk
        settled on. Sampled drafts go through ``_sample_dflash2_block``.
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

        # Get the embed_tokens layer from the draft model
        embed_tokens = draft_model.draft_model_full.model.embed_tokens
        hidden_dim = (
            spec_metadata.hidden_size if spec_metadata.hidden_size > 0 else hidden_states.shape[-1]
        )

        if num_gens > 0:
            gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
            gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]

            total_tokens_per_req = self._draft_tokens_per_req  # K+1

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
            slots = self._batch_to_slot[num_contexts : num_contexts + num_gens]
            gen_rows_out = torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device="cuda"
            )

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

            # Go through embed_tokens.forward (NOT .weight[...]) so TP-sharded
            # vocabs mask out ranks that don't own the token id and all-reduce.
            mask_tok = torch.full((1,), int(mask_token_id), dtype=torch.long, device="cuda")
            combined_embed = embed_tokens(torch.cat([bonus, mask_tok], dim=0))
            embed_bonus = combined_embed[:num_gens]
            embed_mask = combined_embed[num_gens]
            noise_embed_2d = embed_mask.expand(num_gens, query_tokens_per_req, -1).clone()
            noise_embed_2d[:, 0, :] = embed_bonus

            # Accumulate new accepted features into context buffers
            if has_target_features:
                gen_start = attn_metadata.num_ctx_tokens
                # Target now processes exactly K+1 tokens per gen req, so the
                # captured slice is already the full set we need to project.
                gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
                gen_num_accepted_long = gen_num_accepted.long()
                self._store_step_context(
                    draft_model, gen_hs, slots, gen_rows_out, ctx_len_gen, gen_num_accepted_long
                )
                num_ctx_per_req_t = self._commit_context(slots, gen_num_accepted_long, gen_rows_out)
            else:
                num_ctx_per_req_t = self._drafter_context_lengths(slots, gen_rows_out)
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

        return self._drafter_inputs(
            noise_embedding, query_positions, num_ctx_per_req_t, slots, gen_rows_out, bonus
        )
