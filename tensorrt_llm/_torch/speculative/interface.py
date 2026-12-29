# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy
import functools
import itertools
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import IntEnum
from typing import (TYPE_CHECKING, Callable, ClassVar, List, Optional, Protocol,
                    Type)

import numpy as np
import torch
from packaging.version import Version
from torch import nn

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.sampling_params import LogprobMode

from ..._utils import get_sm_version, maybe_pin_memory, prefer_pinned
from ..attention.backends.interface import AttentionMetadata
from ..attention.backends.trtllm import (AttentionBackend, TrtllmAttention,
                                         TrtllmAttentionMetadata)
from ..distributed import AllReduceStrategy
from ..flashinfer_utils import IS_FLASHINFER_AVAILABLE
from ..modules.bf16_draft_head import BF16DraftHead, build_bf16_draft_head
from ..modules.logits_processor import LogitsProcessor
from ..pyexecutor import device_copy, step_inputs
from ..pyexecutor.device_copy import CopySite
from ..pyexecutor.resource_manager import (ResourceManagerType,
                                           SpeculativeAcceptance,
                                           SpeculativeAcceptancePhase)

if TYPE_CHECKING:
    from ..pyexecutor.guided_decoder import CapturableGuidedDecoder
    from ..pyexecutor.llm_request import LlmRequest

if IS_FLASHINFER_AVAILABLE:
    import flashinfer

from tensorrt_llm.llmapi.llm_args import (AdvancedSamplingMode,
                                          RejectionSampleMethod)

from ...watermark.sampling import gumbel_sample_from_probs, keyed_recovery
from ..pyexecutor.sampler import penalties as penalty_ops
from ..pyexecutor.sampler.ops import custom as fused_sampling
from ..pyexecutor.sampler.ops import flashinfer as flashinfer_sampling
from ..pyexecutor.sampler.ops.vanilla import (GREEDY_TEMPERATURE_THRESHOLD,
                                              greedy_search_sampling_batch)
from ..pyexecutor.sampler.sampler_common import (request_random_seed,
                                                 slot_owner_ref)
from ..pyexecutor.sampler.seed_manager import \
    DEFAULT_SAMPLING_SEED as DEFAULT_SAMPLING_SEED
from ..pyexecutor.sampler.seed_manager import _SeedManager
from ..pyexecutor.sampler.watermark import WatermarkSpecState
from . import logit_edits
from .block_verification import block_verify, counter_uniforms
from .fused_accept import (MAX_DRAFT_LEN, fused_strict_accept,
                           sample_and_strict_accept)
from .greedy_argmax import greedy_argmax
from .received_proposals import fixed_rows_onehot
from .sampler_rows import (chain_sampling_from_slot_rows, copy_skipped_rows_,
                           fill_padding_rows_, gather_slot_rows,
                           sample_into_slot_rows, scatter_slot_rows_)
from .spec_tail_kernels import strict_accept
from .target_logprobs import publish_target_logprobs
from .vocab_parallel import (VocabParallelHead, VocabShardedLogits,
                             is_vocab_sharded_lm_head, key_exchange_takes,
                             sharded_greedy_argmax, tp_pair_exchange,
                             vocab_parallel_temperature_enabled)


def _watermark_active(spec_metadata) -> bool:
    """Whether text watermarking is configured and prepared on this metadata.

    Metadata objects that predate the feature have no ``watermark_ready``; they are not
    watermarked.
    """
    return getattr(spec_metadata, "watermark_ready", False) is True


def supports_sharded_target_sampling(spec_config, mapping) -> bool:
    """Whether a one-model MTP-Eagle worker samples its target tokens on
    vocabulary-sharded logits where a batch allows it: TP > 1 without
    attention DP, strict acceptance (the TP key exchange then decides per
    batch). Temperature-only batches (sampled rows with temperature only, no
    top-k / top-p / min-p and no seed of their own) then replay their own
    CUDA graph variant, which draws the target tokens by Gumbel-max in the key
    exchange instead of the all-gather, the fp32 cast and the stock sampler.
    """
    return (spec_config is not None
            and spec_config.spec_dec_mode.is_mtp_eagle_one_model()
            and not getattr(spec_config, "use_relaxed_acceptance_for_thinking",
                            False) and mapping is not None
            and mapping.tp_size > 1 and not mapping.enable_attention_dp)


def _temperature_only(spec_metadata, temperature_capable: bool) -> bool:
    """Graph key bit of the temperature-only variant: the variant is captured,
    the batch samples, every sampled row can be drawn on the sharded logits
    (temperature only, no seed of its own, a temperature at or above the
    greedy threshold), and the batch takes neither
    rejection sampling nor penalties. Seeded rows keep main's per-row Philox
    streams on the stock sampler."""
    return bool(spec_metadata.temperature_only_graphs and temperature_capable
                and not spec_metadata.is_all_greedy_sample
                and not spec_metadata.use_rejection_sampling
                and not spec_metadata.enable_penalty)


def _set_temperature_only(spec_metadata, all_temperature_only: bool) -> None:
    """Set both temperature-only graph key bits from a sampling scan's values;
    ``is_all_greedy_sample`` already holds the group-synchronized value."""
    spec_metadata.temperature_only = _temperature_only(spec_metadata,
                                                       all_temperature_only)
    all_temperature_only = (all_temperature_only
                            and spec_metadata.shard_temperature_only_graphs)
    spec_metadata.local_all_temperature_only = all_temperature_only
    if spec_metadata.group_all_temperature_only is not None:
        all_temperature_only = spec_metadata.group_all_temperature_only
    spec_metadata.is_all_temperature_only = (
        spec_metadata.samples_from_vocab_shards and all_temperature_only
        and not spec_metadata.is_all_greedy_sample)


_scan_serials: itertools.count = itertools.count()


def _scan_serial(request: "LlmRequest") -> Optional[int]:
    """A number no other request object of this process ever has, or None when the object cannot carry one.

    ``id(request)`` is not enough: once a request is freed its address, and with it the id, can go to the next
    request created, which then looks like the old one to a cache that kept only the id.
    """
    serial = getattr(request, "_scan_serial", None)
    if serial is None:
        serial = next(_scan_serials)
        try:
            request._scan_serial = serial
        except AttributeError:
            return None
    return serial


def _sampling_scan_cache_key(spec_metadata, requests: list["LlmRequest"]):
    """Key under which ``SpecMetadata._scan_one_model_sampling`` may reuse its
    last result, or None to scan.

    Ragged verification is never cached (a request's row count can change
    between steps), nor are batches holding warmup / attention-DP dummy
    requests: those reuse request ids across CUDA graph capture passes with
    different sampling params. The CUDA graph padding request keeps its id and
    its greedy params, so it does not prevent caching.
    """
    if spec_metadata.is_ragged_verify:
        return None
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    entries = []
    for request in requests:
        if (getattr(request, "is_dummy_request", False)
                and not getattr(request, "is_cuda_graph_dummy", False)):
            return None
        serial = _scan_serial(request)
        if serial is None:
            return None
        entries.append((request.py_request_id, serial,
                        request.state == LlmRequestState.GENERATION_IN_PROGRESS,
                        request.py_seq_slot))
    return (tuple(entries), spec_metadata.runtime_draft_len,
            spec_metadata.group_all_greedy_sample, spec_metadata.dummy_slot_row)


# Logit given to token 0 of a CUDA-graph padding row (see
# SpecWorkerBase._zero_padding_rows). Finite in
# every logits dtype, and large enough that softmax is exactly one-hot at any
# temperature a row can carry (<= the 1.0 a non-greedy row resolves to).
_PADDING_ONEHOT_LOGIT = 1.0e4
# Whether padding rows take that one-hot logits row and get their uniform probs back after the
# filters (_uniform_padding_probs) instead of being only zeroed. Off by default; a model opts in
# with set_cheap_padding_rows.
_CHEAP_PADDING_ROWS = False


# MV2-EXCEPTION(op): set_cheap_padding_rows / set_chain_speculative_sampling_override /
# set_chain_speculative_sampling_slot_override / set_padding_rows_fill_override - the M3.1 targets install their
# rejection-sampling and padding-row ops for the shared SpecWorkerBase methods that call them; those methods have no
# protected seam a model-owned worker could override. Unset keeps the stock calls.
def set_cheap_padding_rows(enabled: bool) -> None:
    """Give CUDA-graph padding rows a one-hot logits row (and uniform probs after the filters)
    instead of zeroed logits. Only the padding rows change: their outputs are discarded."""
    global _CHEAP_PADDING_ROWS
    _CHEAP_PADDING_ROWS = bool(enabled)


# An optional replacement of the tensor-seeded deterministic chain sampler,
# installed by a model at load time: it takes the op's arguments and returns
# its (accepted_tokens, num_tokens), or None to keep the stock op for that
# input. None (the default) leaves rejection_sampling_one_model unchanged.
_ChainSpecOverride = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Optional[tuple[torch.Tensor, torch.Tensor]]]
_CHAIN_SPEC_OVERRIDE: Optional[_ChainSpecOverride] = None

# A target's slot-indexed form of the chain speculative sampling (rejection) op:
# fn(draft_buf, slot_ids, num_draft, draft_token_ids, target_probs, seed, offset)
# reads request r's draft distributions in place at draft_buf[slot_ids[r],
# :num_draft, :vocab] (the spec metadata's slot-indexed buffer) instead of a
# gathered copy, and returns the same (accepted_tokens, num_tokens), or None
# (the gathered copy and rejection_sampling_one_model then run). None (the
# default) keeps the gather.
_ChainSpecSlotOverride = Callable[[
    torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, torch.
    Tensor, torch.Tensor
], Optional[tuple[torch.Tensor, torch.Tensor]]]
_CHAIN_SPEC_SLOT_OVERRIDE: Optional[_ChainSpecSlotOverride] = None


def set_chain_speculative_sampling_slot_override(
        fn: Optional[_ChainSpecSlotOverride]) -> None:
    """Install (or, with None, remove) the slot-indexed chain speculative
    sampling override (see _ChainSpecSlotOverride)."""
    global _CHAIN_SPEC_SLOT_OVERRIDE
    _CHAIN_SPEC_SLOT_OVERRIDE = fn


def set_chain_speculative_sampling_override(
        fn: Optional[_ChainSpecOverride]) -> None:
    """Install (or, with None, remove) the chain speculative sampling override
    used by ``rejection_sampling_one_model``."""
    global _CHAIN_SPEC_OVERRIDE
    _CHAIN_SPEC_OVERRIDE = fn


# A target's in-place fill of the CUDA-graph padding rows, installed at load
# time: fn(rows, is_padding, value, col0_value) sets each row of the 2-D
# ``rows`` that ``is_padding`` marks to ``value`` (its column 0 to
# ``col0_value`` when that is not None), leaves the other rows untouched, and
# returns ``rows``, or None (the stock masked fills then run). The padding rows
# get exactly the stock fills' values. _zero_padding_rows hands it a copy of
# the logits, so the caller's logits stay unchanged; _uniform_padding_probs
# hands it the probs it fills in place. None (the default) keeps the stock
# fills.
_PaddingFillOverride = Callable[
    [torch.Tensor, torch.Tensor, float, Optional[float]],
    Optional[torch.Tensor]]
_PADDING_FILL_OVERRIDE: Optional[_PaddingFillOverride] = None


def set_padding_rows_fill_override(fn: Optional[_PaddingFillOverride]) -> None:
    """Install (or, with None, remove) the padding-row fill override used by
    ``SpecWorkerBase._zero_padding_rows`` and ``_uniform_padding_probs``."""
    global _PADDING_FILL_OVERRIDE
    _PADDING_FILL_OVERRIDE = fn


def rejection_sampling_one_model(
    draft_probs: torch.Tensor,
    draft_token_ids: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify each request's linear draft against the target distribution.

    Args:
        draft_probs: ``[batch, D, vocab]`` float32 proposal distributions.
        draft_token_ids: ``[batch, D]`` int32 draft tokens.
        target_probs: ``[batch, D + 1, vocab]`` float32 target distributions.
        seed, offset: ``[batch]`` int64 Philox state, one per request; the
            offset names the request's own subsequence.
    Returns:
        ``accepted_tokens [batch, D + 1]`` (the accepted draft tokens, the
        corrected or bonus token, then ``-1``) and the number of tokens each
        request emits, ``[batch]``.
    """
    # A model's replacement of the op (set_chain_speculative_sampling_override)
    # returns the same outputs, or None to keep the stock op for this input.
    if _CHAIN_SPEC_OVERRIDE is not None:
        overridden = _CHAIN_SPEC_OVERRIDE(draft_probs, draft_token_ids,
                                          target_probs, seed, offset)
        if overridden is not None:
            return overridden
    return torch.ops.trtllm.chain_speculative_sampling(draft_probs,
                                                       draft_token_ids,
                                                       target_probs, seed,
                                                       offset)


# Environment variable name for forcing the number of accepted tokens in speculative decoding
FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR = "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"

# Prompt token IDs are nonnegative. Use a distinct value for positions without
# a valid prompt lookahead token so CUDA-graph replay can select the sampled
# token without a separate validity buffer.
INVALID_PROMPT_LOOKAHEAD_TOKEN = -1

# RNG pool configuration for the fractional (probabilistic) component of the
# synthetic acceptance rate. Pool size MUST be a power of two so we can use
# a bitmask (`& (pool_size - 1)`) for wrap-around — this stays cheap and
# keeps tensor shapes static for CUDA graph capture. The fixed seed is what
# guarantees identical random draws on every TP rank (so all ranks accept the
# same number of tokens per iteration and downstream collectives stay in
# lock-step). The two stride primes mix the per-call counter with the
# per-slot index so consecutive calls / consecutive slots map to decorrelated
# pool entries.
_FORCE_ACCEPT_RNG_POOL_SIZE = 1 << 16  # 65536 entries (256 KiB float32)
_FORCE_ACCEPT_RNG_SEED = 0xACCE9D
_FORCE_ACCEPT_RNG_COUNTER_STRIDE = 6007
_FORCE_ACCEPT_RNG_SLOT_STRIDE = 1009


def should_use_separate_draft_kv_cache(spec_config) -> bool:
    """
    Check if separate draft KV cache should be used for one-engine speculative decoding.
    """
    if spec_config is None:
        return False
    if not spec_config.spec_dec_mode.use_one_engine():
        return False
    if spec_config._use_shared_kv_cache:
        return False
    # Only TRTLLM attention borrows the managed paged context pool. VANILLA
    # and FA4 keep context KV in worker-owned buffers; a second cache would
    # reserve unused pages and impose an unrelated scheduler admission limit.
    if (spec_config.spec_dec_mode.is_dflash()
            and spec_config.attention_backend in ("VANILLA", "FA4")):
        return False
    # Embedded DSpark uses worker-owned windows on V4 and target-owned pages
    # on V4.1. Standalone DSpark uses the DFlash-style draft cache.
    if (spec_config.spec_dec_mode.is_dspark()
            and spec_config.draft_is_embedded_in_target):
        return False
    # Suffix automaton (SA) drafts from a dedicated suffix-automaton state pool
    # and never reads a paged draft KV cache manager, so it needs no separate
    # draft KV cache despite reaching this one-engine path.
    if spec_config.spec_dec_mode.is_sa():
        return False
    return spec_config._allow_separate_draft_kv_cache


def draft_prompt_lookahead(spec_config) -> Optional[int]:
    """Prompt tokens past position ``i`` that a one-model draft consumes at ``i``:
    Eagle reads the shift-by-1 input ids, vanilla MTP chains ``D`` layers.

    Read by the context-chunk tail token (``_prepare_context_input_ids``) and by a
    separate draft pool's ``reuse_match_backoff``. ``None`` = span not established.
    """
    if spec_config is None:
        return None
    spec_mode = spec_config.spec_dec_mode
    if not spec_mode.use_one_engine():
        # Drafter-based modes keep no draft KV in the target's request view,
        # so nothing here is shifted against the target prompt.
        return None
    if spec_mode.is_mtp_vanilla():
        # Known limitation: an internal chunk lacks target_hidden[i + k], so reuse
        # can attach draft KV an unchunked prefill would not produce. Acceptance only.
        return spec_config.max_draft_len
    if spec_mode.is_eagle_one_model():
        return 1
    if spec_mode.is_pard():
        # PARDWorker feeds the drafter input_ids[:num_ctx_tokens] verbatim, so
        # its draft state at i is a function of tokens [0, i] like the target's.
        return 0
    if spec_mode.is_dflash() or spec_mode.is_dspark():
        # precompute_context_kv(projected_hidden, positions) writes the drafter's
        # OWN post-norm post-RoPE K/V, one entry per context token, and the
        # target hidden at i already depends on exactly tokens [0, i]. Same
        # dependency face as the target's own KV, so raw-prompt keys describe it
        # and no chunk-tail lookahead token is needed. The paged pool then makes
        # a matched prefix addressable again (dflash.py _store_prefill_context).
        return 0
    # DraftTargetOneModel likely shifts by 1 but is unvalidated upstream.
    return None


def prepare_attn_metadata_for_draft_replay(attn_metadata,
                                           draft_kv_cache_manager):
    """
    Prepare attention metadata for a draft forward or CUDA graph replay when using a
    separate draft KV cache. Swaps cache-layout-dependent buffers, refreshes FlashMLA
    block IDs outside capture, and (for DSA) re-prepares indexer slot mappings
    for the current batch.
    Call restore_attn_metadata_after_draft_replay in a finally block.
    Returns saved state or None if no-op.
    """
    if (draft_kv_cache_manager is None
            or draft_kv_cache_manager is attn_metadata.kv_cache_manager):
        return None
    if not isinstance(attn_metadata, TrtllmAttentionMetadata):
        return None
    draft_block_offsets = getattr(attn_metadata, 'draft_kv_cache_block_offsets',
                                  None)
    if draft_block_offsets is None:
        return None

    # Marks that a swap happened and carries the backend's state for its
    # restore hook; swap_for_draft records the originals on attn_metadata.
    saved = {}
    if attn_metadata.enable_flash_mla:
        if (attn_metadata.draft_block_ids_per_seq is None
                or attn_metadata.draft_kv_block_ids_per_seq is None):
            raise RuntimeError(
                "FlashMLA separate draft KV cache requires dedicated draft block-ID buffers"
            )
        attn_metadata.swap_for_draft('block_ids_per_seq',
                                     attn_metadata.draft_block_ids_per_seq)
        attn_metadata.swap_for_draft('kv_block_ids_per_seq',
                                     attn_metadata.draft_kv_block_ids_per_seq)
    attn_metadata.swap_for_draft('kv_cache_manager', draft_kv_cache_manager)
    attn_metadata.swap_for_draft('kv_cache_block_offsets',
                                 attn_metadata.draft_kv_cache_block_offsets)
    attn_metadata.swap_for_draft(
        'host_kv_cache_block_offsets',
        draft_kv_cache_manager.host_kv_cache_block_offsets)
    # The mixed-precision high page table and the dense block-offset copy are
    # the draft manager's own too (None when its layers take no mixed precision).
    attn_metadata.swap_for_draft(
        'mixed_precision_high_block_table',
        attn_metadata.draft_mixed_precision_high_block_table)
    attn_metadata.swap_for_draft(
        'mixed_precision_low_block_offsets',
        attn_metadata.draft_mixed_precision_low_block_offsets)
    if attn_metadata.enable_flash_mla:
        attn_metadata.prepare_flash_mla()

    # Backends select any additional draft-forward state, such as native DSA
    # indexer buffers or DeepSeek-V4 sparse tables and pool pointers.
    backend_saved = attn_metadata.prepare_for_draft_forward()
    if backend_saved is not None:
        saved['saved_backend_state'] = backend_saved
    return saved


def restore_attn_metadata_after_draft_replay(attn_metadata, saved_state):
    """Restore attention metadata after draft replay. No-op if saved_state is None."""
    if saved_state is None:
        return
    attn_metadata.restore_draft_swaps()
    if attn_metadata.enable_flash_mla:
        # Target and draft block-ID buffers are independent. Restoring only
        # needs to invalidate the scheduler metadata; refreshing the unchanged
        # target buffers would repeat request-specific H2D work.
        attn_metadata._flash_mla_metadata_valid = False
    attn_metadata.restore_after_draft_forward(
        saved_state.get('saved_backend_state'))


def advance_draft_runtime_kv_lens(attn_metadata, num_rows: int) -> None:
    """Advance the host KV lengths of the first ``num_rows`` rows by one token.

    A draft loop advances the device lengths (``kv_lens_cuda``) after each draft
    step. The single-token decode kernels size their shared memory from the
    largest host length (``kv_lens_runtime``) and index it with the device
    lengths, so the host lengths have to move with them and stay an upper bound.

    After the verification step a generation row's device length can also grow
    by one, when all its draft tokens and the bonus token were accepted, so the
    first draft step advances every row, not only the context rows.

    The lengths stay within ``max_seq_len``, the longest sequence the KV cache holds, which also
    bounds the device lengths. The host lengths are preset to that bound for the draft layers that
    attend over a window, and advancing them past it would make a CUDA graph capture bake a bound
    longer than the window.

    This advance is in place. The attention metadata caches the host maximum for each forward as
    ``generation_max_kv_len``. The cache key is the identity of the tensor, so the cache does not
    see this change. Call ``attn_metadata.update_for_spec_dec()`` after this function to refresh it.
    """
    runtime = getattr(attn_metadata, "kv_lens_runtime", None)
    if runtime is None:
        return
    rows = runtime[:num_rows]
    rows += 1
    max_seq_len = getattr(attn_metadata, "max_seq_len", None)
    if isinstance(max_seq_len, int):
        rows.clamp_(max=max_seq_len)


def get_force_num_accepted_tokens() -> int:
    """
    Read and parse the TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS environment
    variable as an integer.

    Used by speculative decoding paths that operate on Python lists/slices and
    therefore require an integer count (e.g. draft-token verification in
    ``TorchSampler``). For the one-model path, see
    :func:`get_force_num_accepted_tokens_float`, which supports fractional
    synthetic acceptance rates.

    Returns:
        int: The forced number of accepted tokens, or 0 if not set or invalid.
    """
    env_value = os.environ.get(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, "0")
    try:
        return int(env_value)
    except ValueError:
        logger.warning(
            f"{FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR} must be a valid integer, "
            f"got '{env_value}'. Using default value 0.")
        return 0


def get_force_num_accepted_tokens_float() -> float:
    """
    Read and parse the TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS environment
    variable as a (possibly fractional) float.

    On eligible rows, the integer part sets the draft count. The fraction
    gives the probability of accepting one additional draft. For example,
    2.6 selects two drafts plus a third with probability 0.6. Rows marked
    as placeholders keep their natural count.

    Returns:
        float: The forced (possibly fractional) number of accepted draft
        tokens, or 0.0 if not set or invalid.
    """
    env_value = os.environ.get(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, "0")
    try:
        return float(env_value)
    except ValueError:
        logger.warning(
            f"{FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR} must be a valid number "
            f"(int or float), got '{env_value}'. Using default value 0.0.")
        return 0.0


DISABLE_DRAFT_ROW_PICK_ENV_VAR = "TLLM_SPEC_DISABLE_DRAFT_ROW_PICK"


def draft_layer_picks_rows(layer: nn.Module | None,
                           mapping: Mapping | None = None) -> bool:
    """Whether ``layer`` is fed the rows to keep after its attention.

    A draft layer opts in with ``supports_pick_rows = True`` and a
    ``pick_rows`` forward argument (``[n]`` indices into its input rows).
    Given ``pick_rows``, the layer's attention still runs on every input row
    (writing the draft KV of each of them), and the rest of the layer (the
    residual, norms, MLP / MoE and final norm, all per-token) runs on those
    ``n`` rows only, so it returns ``n`` rows: the input rows ``pick_rows``
    would have selected from the full output. Under attention DP the caller
    passes the per-rank picked row counts as ``all_rank_num_tokens``, which a
    supporting layer uses only after the pick.

    Declined: context parallelism (sharded attention outputs) and layers
    without the attribute. A subclass of a supporting layer that overrides
    ``forward`` without ``pick_rows``, or keeps its own row selection, sets
    ``supports_pick_rows = False``. ``TLLM_SPEC_DISABLE_DRAFT_ROW_PICK=1``
    turns picking off.
    """
    if layer is None or not getattr(layer, "supports_pick_rows", False):
        return False
    if mapping is not None and mapping.cp_size > 1:
        return False
    return os.environ.get(DISABLE_DRAFT_ROW_PICK_ENV_VAR, "0") != "1"


class DraftRowPick:
    """A worker's ``draft_layer_picks_rows`` decision for its draft layers,
    resolved again (and logged) whenever their classes or the decline reason
    change: a model may re-class its draft layers after the worker is built."""

    def __init__(self, layers_name: str) -> None:
        self._layers_name = layers_name
        self._key: tuple[tuple[type, ...], str | None] | None = None
        self._picks_rows = False

    def resolve(self,
                layers: list[nn.Module | None],
                mapping: Mapping | None = None,
                decline: str | None = None) -> bool:
        """``decline``: the reason this worker cannot pick (None: it can)."""
        layer_classes = tuple(type(layer) for layer in layers)
        if (layer_classes, decline) != self._key:
            self._key = (layer_classes, decline)
            self._picks_rows = (decline is None and len(layers) > 0 and all(
                draft_layer_picks_rows(layer, mapping) for layer in layers))
            names = ", ".join(sorted({c.__name__
                                      for c in layer_classes})) or "none"
            logger.info(
                f"{self._layers_name} ({names}) run after attention on " +
                ("one row per request" if self._picks_rows else "every row") +
                (f" ({decline})" if decline is not None else ""))
        return self._picks_rows


class SpeculativeDecodingMode(IntEnum):
    # Values are explicit and must stay stable: this enum is in the
    # cross-process serialization allowlist (see llmapi/serialization.py), so a
    # peer or a persisted config may carry an integer produced by a different
    # build. Renumbering would let an old value decode as a different mode.
    # 2, 4 and 8 are retired (the two-model MTP_EAGLE, EAGLE3 and DRAFT_TARGET
    # modes) and must not be reused.
    MTP = 1
    MTP_EAGLE_ONE_MODEL = 3
    EAGLE3_ONE_MODEL = 5
    NGRAM = 6
    SA = 7
    DRAFT_TARGET_ONE_MODEL = 9
    USER_PROVIDED = 10
    SAVE_HIDDEN_STATES = 11
    PARD = 12
    DFLASH = 13
    DSPARK = 14
    NONE = 15
    AUTO = 16

    def is_mtp_one_model(self):
        # Union: covers vanilla MTP and MTP_EAGLE_ONE_MODEL. Use is_mtp_vanilla()
        # when only the vanilla MTP variant should match.
        return (self == SpeculativeDecodingMode.MTP
                or self == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL)

    def is_mtp_eagle_one_model(self):
        return self == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL

    def is_mtp_vanilla(self):
        return self == SpeculativeDecodingMode.MTP

    # Asked per request and per pass; the answer is fixed per mode.
    @functools.cache
    def use_one_engine(self):
        return self.is_eagle3_one_model() or self.is_mtp_one_model(
        ) or self.is_external_drafter() or self.is_sa()

    def is_eagle3_one_model(self):
        return self == SpeculativeDecodingMode.EAGLE3_ONE_MODEL

    def is_eagle_one_model(self):
        """Whether MTP-Eagle or EAGLE3 uses the unified one-model worker."""
        return self.is_mtp_eagle_one_model() or self.is_eagle3_one_model()

    def is_pard(self):
        return self == SpeculativeDecodingMode.PARD

    def is_dflash(self):
        return self == SpeculativeDecodingMode.DFLASH

    def is_dspark(self):
        return self == SpeculativeDecodingMode.DSPARK

    def is_parallel_draft(self):
        return self.is_pard() or self.is_dflash() or self.is_dspark()

    def drafts_context_requests(self) -> bool:
        """Whether every context step drafts; parallel-draft workers draft only
        ``DSparkSpecMetadata.context_draft_ids``."""
        return not self.is_parallel_draft()

    def is_ngram(self):
        return self == SpeculativeDecodingMode.NGRAM

    def is_sa(self):
        return self == SpeculativeDecodingMode.SA

    def is_user_provided(self):
        return self == SpeculativeDecodingMode.USER_PROVIDED

    def is_none(self):
        return self == SpeculativeDecodingMode.NONE

    def is_draft_target_one_model(self):
        return self == SpeculativeDecodingMode.DRAFT_TARGET_ONE_MODEL

    def is_save_hidden_states(self):
        return self == SpeculativeDecodingMode.SAVE_HIDDEN_STATES

    def is_external_drafter(self):
        return self.is_parallel_draft() or self.is_draft_target_one_model()

    def without_logits(self):
        return self.is_mtp_one_model() or self.is_eagle3_one_model(
        ) or self.is_external_drafter() or self.is_sa()

    def needs_kv_cache_rewind(self):
        return self.is_mtp_one_model() or self.is_eagle3_one_model(
        ) or self.is_ngram() or self.is_sa() or self.is_external_drafter()

    def support_overlap_scheduler(self):
        return self.is_mtp_one_model() or self.is_eagle3_one_model(
        ) or self.is_sa() or self.is_external_drafter()

    def support_guided_decoder(self):
        return self.is_none() or self.has_spec_drafter()

    def support_capturable_guided_decoder(self):
        return self.is_mtp_one_model() or self.is_eagle3_one_model(
        ) or self.is_external_drafter() or self.is_sa()

    def support_dynamic_draft_len(self):
        return self.is_mtp_one_model() or self.is_eagle3_one_model(
        ) or self.is_mtp_eagle_one_model() or self.is_pard() or self.is_dflash(
        ) or self.is_dspark() or self.is_draft_target_one_model() or self.is_sa(
        )

    def need_load_draft_weights(self):
        """
        Whether the draft model and target model are in the same model engine,
        and the draft model needs to load weights from the separate checkpoint.
        """
        return self.is_eagle3_one_model() or self.is_external_drafter()

    def has_spec_decoder(self):
        return self.is_mtp_one_model() or self.is_eagle3_one_model(
        ) or self.is_external_drafter() or self.is_sa()

    def has_spec_drafter(self):
        return self.is_ngram() or self.is_user_provided()

    def extend_ctx(self, attention_backend: Type[AttentionBackend]):
        """
        If true, treat generation requests with draft tokens as
        chunked context requests at the kernel level.
        """

        if self.use_one_engine():
            # 1-model has separate logic for handling draft tokens
            return False

        xqa_supported = get_sm_version() < 120
        return not issubclass(attention_backend,
                              TrtllmAttention) or not xqa_supported

    def attention_need_spec_dec_mode(
        self,
        attention_backend: Type[AttentionBackend],
    ):
        """
        If true, the attention backend kernel needs to run in spec-dec mode (multi-token query mode).
        Args:
            attention_backend: the attention backend.
        """
        is_trtllm_attention = issubclass(attention_backend, TrtllmAttention)

        # Always use the multi-token query mode for 1-model if the kernels are available.
        use_case_1 = self.use_one_engine()
        # For modes that do not run in one engine (NGram, user-provided drafts),
        # the target model verifies multiple draft tokens per step and needs the
        # multi-token query kernel.
        use_case_2 = not self.use_one_engine() and is_trtllm_attention

        return use_case_1 or use_case_2

    @staticmethod
    def from_string(name: Optional[str]) -> "SpeculativeDecodingMode":
        if name is None:
            return SpeculativeDecodingMode.NONE
        return SpeculativeDecodingMode[name.upper()]


# Key of the worker outputs flagging the requests whose verify rows held NaN or
# +-inf: bool ``[B]``, in output-row order.
NONFINITE_REQUEST_FLAGS_KEY = "nonfinite_request_flags"

# Philox offsets between consecutive slots of an offset window. The fused
# kernel and the acceptance kernels need only distinct offsets, but the
# flashinfer ops read a single offset and draw several values per row from it,
# so each slot leaves them room before the next one starts.
_RNG_SLOT_SPAN = 32

# RuntimeHooks.spec_tail_bookkeep (``SpecMetadata.tail_bookkeep``): the
# per-token buffers a single decode request's rows are read from, with the
# dtype ``populate_sampling_params_for_one_model`` /
# ``_populate_request_rng_state`` allocate them with.
_TAIL_BOOKKEEP_ROW_BUFFERS = (
    ("temperatures", torch.float32),
    ("top_ks", torch.int32),
    ("top_ps", torch.float32),
    ("min_ps", torch.float32),
    ("seeds", torch.int64),
    ("offsets", torch.int64),
)


def tail_bookkeep_log_once(item: str, message: str) -> None:
    """Log a tail bookkeeping item's engagement line once per process."""
    logger.info_once(f"Spec tail bookkeeping {item}: {message}",
                     key=f"spec_tail_bookkeep_{item}")


def tail_bookkeep_draft_len(spec_metadata, num_contexts: int,
                            batch_size: Optional[int]) -> int:
    """The draft length when one request owns the per-token rows, else 0.

    ``K`` when this step's one request owns rows ``[0, K]`` of the per-token
    sampling and Philox buffers.

    ``SpecMetadata._scan_one_model_sampling`` lays the per-token buffers out as
    ``[ctx: 1 row, gen: 1 + runtime_draft_len rows]`` per request, and
    ``populate_sampling_params_for_one_model`` /
    ``_populate_request_rng_state`` fill a generation request's rows with its
    per-request values: the same normalized temperature / top-k / top-p / min-p
    as ``request_*``, its seed, and offsets ``request_offsets + r *
    _RNG_SLOT_SPAN`` for row ``r``. Both layouts are kept current on every
    sampled step (the Philox state is uploaded together; the parameters'
    signature check only skips a refill that would write the same values). So
    with tail bookkeeping on, a decode-only step of one request (no tree, no
    ragged verification, the static draft length) can read its draft block's
    parameters and Philox state from those rows instead of expanding the
    per-request buffers.

    Host state and shapes only (no device read), so it is fixed per captured
    graph.
    """
    if not getattr(spec_metadata, "tail_bookkeep", False):
        return 0
    if num_contexts != 0 or batch_size != 1:
        return 0
    if (spec_metadata.is_spec_dec_tree or spec_metadata.is_spec_dec_dynamic_tree
            or spec_metadata.is_ragged_verify):
        return 0
    draft_len = spec_metadata.max_draft_len
    if draft_len < 1 or spec_metadata.runtime_draft_len != draft_len:
        return 0
    for name, dtype in _TAIL_BOOKKEEP_ROW_BUFFERS:
        buf = getattr(spec_metadata, name, None)
        if (not isinstance(buf, torch.Tensor) or buf.dim() != 1
                or buf.dtype != dtype or buf.numel() < draft_len + 1
                or not buf.is_contiguous()):
            return 0
    for name in ("request_seeds", "request_offsets"):
        buf = getattr(spec_metadata, name, None)
        if (not isinstance(buf, torch.Tensor) or buf.dim() != 1
                or buf.dtype != torch.int64 or buf.numel() < 1):
            return 0
    return draft_len


# SamplingConfig and the CUDA kernels both represent temperatures in float32.
_SHARD_TEMPERATURE_MIN = float(np.float32(GREEDY_TEMPERATURE_THRESHOLD))


@dataclass(frozen=True, slots=True)
class OneModelSamplingParams:
    """A request's normalized one-model sampling parameters, cached on it.

    The config is fixed per request and each binding read copies all of it.
    """
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    is_greedy: bool
    # Sampled with a temperature alone: no top-k, top-p or min-p filter.
    is_temperature_only: bool
    # The user's ``SamplingParams.seed``, None when unset.
    seed: Optional[int]

    @property
    def is_shard_sampleable(self) -> bool:
        """Temperature-only and unseeded: a row the vocabulary-sharded samplers may draw. A seeded
        row stays on the stock sampler, so its tokens do not depend on the rest of the batch."""
        return (self.is_temperature_only and self.seed is None
                and self.temperature >= _SHARD_TEMPERATURE_MIN)

    @classmethod
    def of_request(cls, request: "LlmRequest") -> "OneModelSamplingParams":
        params = request.py_spec_sampling_params
        if params is None:
            params = cls._normalize(request)
            request.py_spec_sampling_params = params
        return params

    @classmethod
    def _normalize(cls, request: "LlmRequest") -> "OneModelSamplingParams":
        from tensorrt_llm._torch.pyexecutor.sampler.sampling_resolution import (
            SamplingMode, resolve_row_params)

        sampling_config = request.sampling_config
        # Interpreted as TorchSampler does; min_p takes part, so a min_p-only
        # request is not greedy (this flag also picks the CUDA graph variant).
        row = resolve_row_params(temperature=sampling_config.temperature,
                                 top_k=sampling_config.top_k,
                                 top_p=sampling_config.top_p,
                                 min_p=sampling_config.min_p)
        is_greedy = row.mode is SamplingMode.GREEDY
        # Greedy rows get a sentinel below the samplers' greedy threshold
        # (GREEDY_TEMPERATURE_THRESHOLD; the fused sampler takes the exact
        # argmax for rows at or below it); it must not reach a non-greedy row.
        disable_temperature = GREEDY_TEMPERATURE_THRESHOLD / 10
        # Very large values disable top-k.
        no_top_k = torch.iinfo(torch.int32).max
        top_k = row.top_k if row.top_k > 0 else no_top_k
        return cls(
            temperature=disable_temperature if is_greedy else row.temperature,
            top_k=top_k,
            top_p=row.top_p,
            min_p=row.min_p,
            is_greedy=is_greedy,
            is_temperature_only=(not is_greedy and top_k == no_top_k
                                 and row.top_p >= 1.0 and row.min_p <= 0.0),
            seed=request_random_seed(request),
        )


def target_logprob_divisor(request: "LlmRequest",
                           params: OneModelSamplingParams) -> float:
    """The divisor of the target-logprob kernel for ``request``.

    0.0 when the request asked for no logprobs (the kernel then skips it), 1.0 for ``LogprobMode.RAW`` and the
    request's temperature for ``LogprobMode.PROCESSED``.
    """
    if not getattr(request, "py_return_log_probs", False):
        return 0.0
    if request.py_logprobs_mode == LogprobMode.RAW:
        return 1.0
    return params.temperature


def one_model_sampling_mode(requests, spec_metadata: "SpecMetadata") -> int:
    """A batch's sampling mode as attention-DP ranks exchange it: bit 0 when every request is greedy and none asks
    for logprobs, bit 1 when every request is greedy or unseeded temperature-only and none asks for logprobs (the two flags of
    ``_scan_one_model_sampling``, with its sampling_variants gates)."""
    greedy = spec_metadata.greedy_graphs
    temperature_only = spec_metadata.shard_temperature_only_graphs
    for request in requests:
        params = OneModelSamplingParams.of_request(request)
        # A request scoring its tokens needs the dense target logits, which the greedy and the vocabulary-sharded
        # temperature variants do not materialise.
        wants_logprobs = getattr(request, "py_return_log_probs", False)
        greedy &= params.is_greedy and not wants_logprobs
        temperature_only &= ((params.is_greedy or params.is_shard_sampleable)
                             and not wants_logprobs)
    return int(greedy) | int(temperature_only) << 1


def _upload_host_values(dst: torch.Tensor,
                        values: np.ndarray,
                        pack: bool = False,
                        site: Optional[CopySite] = None) -> None:
    """Copy ``values`` into the head of ``dst`` without blocking.

    With ``site``, a model that declares a copy plan (an active copier) may merge the copy. Otherwise ``pack`` lets the
    copy move to the open step-input pack's flush (a plain copy when no pack is open).
    """
    src = maybe_pin_memory(torch.from_numpy(values))
    if site is not None and device_copy.current() is not None:
        device_copy.copy(site, dst[:len(values)], src)
    elif pack:
        step_inputs.copy_(dst[:len(values)], src)
    else:
        dst[:len(values)].copy_(src, non_blocking=True)


@dataclass
class SpecMetadata:
    """
    Metadata for speculative decoding.
    """
    # Whether prepare() reads only the fields the steady one-model MTP decode
    # prepare sets (pyexecutor/steady_spec_prepare.py).
    supports_steady_prepare: ClassVar[bool] = False
    # The max number of requests in a single batch.
    max_num_requests: int
    # The number of draft layers. (Also the number of draft tokens for the linear tree.)
    max_draft_len: int
    # The max number of draft tokens for the dynamic tree.
    max_total_draft_tokens: int
    # The number of gen-phase sequences in the batch.
    num_generations: int = 0
    # Whether CUDA graph is enabled.
    is_cuda_graph: bool = field(default=False, repr=False)
    # Whether this step is a warmup forward. Its dummy requests reuse request ids across
    # batches, so an id does not identify one request's state. Set before prepare().
    is_warmup: bool = field(default=False, repr=False)
    # The mode of speculative decoding.
    spec_dec_mode: SpeculativeDecodingMode = SpeculativeDecodingMode.NONE
    # Draft tokens.
    draft_tokens: Optional[torch.Tensor] = None
    # The length of the draft tokens.
    draft_lens: Optional[torch.Tensor] = None
    # Forced acceptance only: whether each generation row, in batch order,
    # verifies drafts the drafter made. False marks placeholder drafts, such
    # as those of a request's first generation step after a context step of a
    # parallel-draft mode or after a disaggregated handoff. Graph padding
    # stays eligible at positive widths. Shape [max_num_requests].
    # None leaves the generation rows unmasked.
    real_draft_rows: Optional[torch.Tensor] = None
    # Number of positions with a local proposal distribution per generation row.
    draft_prob_lens: Optional[torch.Tensor] = None
    # Immediate prompt token following each context request's current chunk.
    # Shape: [max_num_requests]. Final-chunk rows contain
    # INVALID_PROMPT_LOOKAHEAD_TOKEN.
    context_prompt_lookahead_tokens: Optional[torch.Tensor] = None
    # The request ID of each sequence in the batch.
    # The shape is (batch_size).
    request_ids: Optional[List[int]] = None
    # Sequence length for each request.
    seq_lens: Optional[List[int]] = None
    # Pinned copy of scalar position ids. These are sequential token indices regardless
    # of rope flavor, so drafters can read a token's position without a D2H sync
    host_position_ids: Optional[torch.Tensor] = None
    # The gather ids for logits.
    gather_ids: Optional[torch.Tensor] = None
    # Prompt-embedding rows of the step-0 draft input: (dst [K] int64 rows of
    # the context draft input, rows [K, hidden]). Row r of the context draft
    # input reads the prompt token at r's position + 1. Set by each full input
    # preparation (fast paths carry no context rows). The worker takes it off
    # at the start of each forward and hands it to draft step 0.
    prompt_embeds_draft_rows: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    # The number of tokens for speculative model/layer
    num_tokens: int = 0
    # The number of tokens for speculative model/layer of different rank
    all_rank_num_tokens: Optional[List[int]] = None

    # The number of sequences for speculative model/layer of different rank
    all_rank_num_seqs: Optional[List[int]] = None
    # The number of generation requests for the speculative model/layer of each
    # rank (num_seqs - num_contexts). Used by external drafters (e.g. DSpark)
    # whose draft forward processes only generation requests and must size a
    # FUSED_COMM MoE (DeepGEMM MegaMoE) chunk loop identically across EP ranks.
    all_rank_num_gens: Optional[List[int]] = None
    # The draft length each rank runs this step with. Attention-DP ranks pick
    # it from their own batch, so it can differ across ranks.
    all_rank_draft_lens: Optional[List[int]] = None
    # The number of extra kv tokens
    # Some speculative decoding methods need to use different kv lengths for the
    # draft/target layers. But KVCacheManager can only support kv caches with the
    # same kv lengths for different layers. Add extra kv token in kv cache manager
    # to handle this issue.
    num_extra_kv_tokens: Optional[int] = 0  # Number of layers in target model
    # The number of layers
    num_layers: int = 0

    # whether the spec-dec mode is a tree.
    # NOTE: The linear tree is not treated as a tree here: for the linear tree,
    # NOTE: is_spec_dec_tree == False and is_spec_dec_dynamic_tree == False.
    is_spec_dec_tree: bool = False
    # whether the spec-dec mode is a dynamic tree.
    is_spec_dec_dynamic_tree: bool = False

    # The draft length used for the current iteration.
    # With dynamic draft length enabled, this varies per batch based on
    # draft_len_schedule.  Otherwise it equals max_draft_len (the static max).
    # Always set by model_engine.forward() before any downstream code reads it.
    runtime_draft_len: int = 0
    # Total runtime tokens per generation request for the current iteration,
    # Normally, it equals 1 + runtime_draft_len. But for PARD, it equals 2 * runtime_draft_len.
    runtime_tokens_per_gen_step: int = 1

    # Ragged (per-request) verification split, set only when
    # confidence-scheduled verification runs in ragged mode:
    #
    #   verify_lens  [num_gen]      positions verified per generation request
    #   qo_indptr    [num_gen + 1]  exclusive prefix sum; request r owns
    #                               [qo_indptr[r], qo_indptr[r + 1])
    #
    # Both stay None on every other path. Built by
    # ``_torch/speculative/ragged_helpers.RaggedVerifyLayout``.
    verify_lens: Optional[torch.Tensor] = None
    qo_indptr: Optional[torch.Tensor] = None
    # Host-side ``sum(verify_lens)`` (reading it off the tensor would sync).
    # Equals the captured token bucket after ``RaggedVerifyLayout.fill_bucket``.
    total_verify_tokens: Optional[int] = None

    @property
    def is_ragged_verify(self) -> bool:
        """Whether this iteration uses per-request verify lengths.

        This property implies that generation rows use the packed layout.
        """
        return self.verify_lens is not None

    # Auto-detected per step from populated sampling params:
    # True if every request is greedy (no temp/top_k/top_p/min_p), none asks for logprobs, and we can take
    # the argmax fast-path. False if any request needs sampling or scoring.
    # Used as part of the CUDA graph key so we capture two variants
    # (greedy fast-path vs advanced sampling) and dispatch at replay.
    # Defaults to True so non-one-engine paths (where populate is a no-op)
    # never accidentally select the advanced graph variant.
    is_all_greedy_sample: bool = True
    # Group-synchronized override for ``is_all_greedy_sample`` (AND over the
    # TP group's local flags; None = no group sync configured, use the local
    # value). Under ADP + LM-head TP with rejection sampling, the greedy-vs-
    # advanced choice gates group collectives, so all ranks must take the same
    # path even though their batches (and thus local flags) differ. Set by
    # ``sync_group_all_greedy_sample`` before the CUDA graph key is built and
    # re-applied by ``_scan_one_model_sampling`` on every rescan. AND is safe:
    # a greedy rank pulled onto the advanced path still samples greedily via
    # its sentinel params.
    group_all_greedy_sample: Optional[bool] = None
    # This rank's batch has only greedy and temperature-only rows (the scan's local value), and
    # its group-synchronized AND when attention-DP ranks sample from shards of a shared head
    # (``sync_group_all_greedy_sample``; None = no group sync).
    local_all_temperature_only: bool = False
    group_all_temperature_only: Optional[bool] = None
    # Deploy-time: the worker samples greedy and temperature-only target rows from this
    # rank's LM-head columns; temperature-only steps are a CUDA graph variant of their own.
    samples_from_vocab_shards: bool = False
    # Part of the CUDA graph key: the batch is not all greedy, every sampled row sets
    # only a temperature and no seed, and the worker samples such rows from vocabulary shards.
    is_all_temperature_only: bool = False
    # Whether to use rejection sampling for one-model speculative decoding.
    use_rejection_sampling: bool = False
    # Whether this step's target logits are this rank's vocabulary shard (set
    # by SpecWorkerBase.target_logits), so the worker samples the target
    # tokens with a cross-rank argmax (Gumbel-max for the temperature rows of
    # a temperature_only batch).
    sharded_target_logits: bool = False
    # Whether the temperature-only CUDA graph variant is captured (see
    # supports_sharded_target_sampling), and the graph key bit that selects it
    # for the current batch (see _temperature_only).
    temperature_only_graphs: bool = False
    temperature_only: bool = False
    # Whether all-greedy batches have CUDA graphs of their own; without them they take the sampled path.
    greedy_graphs: bool = True
    # Whether the vocabulary-shard sampler's temperature-only batches (is_all_temperature_only) have
    # CUDA graphs of their own; without them they take the advanced path.
    shard_temperature_only_graphs: bool = True
    # Skip the Philox seed and offset uploads on all-greedy batches (deploy-time;
    # from the model's RuntimeHooks). The argmax path never reads them, and the
    # next sampled batch rewrites every row it reads.
    skip_greedy_rng_upload: bool = False
    # Verification rule of the rejection path (deploy-time; from
    # DecodingBaseConfig.rejection_sample_method): "standard" (token-level) or
    # "block" (block verification, see block_verification.py).
    rejection_sample_method: RejectionSampleMethod = "standard"
    # Stage the per-step Philox seed/offset uploads into the engine's step-input
    # pack (RuntimeHooks.pack_spec_rng_uploads) instead of copying each one.
    pack_rng_uploads: bool = False
    # Drop the sampler tail's no-op bookkeeping launches, bitwise the same
    # outputs (RuntimeHooks.spec_tail_bookkeep; see tail_bookkeep_draft_len).
    tail_bookkeep: bool = False
    # Write the one-hot draft-prob rows (write_padding_onehot_draft_probs,
    # write_context_onehot_draft_probs) with index_fill_ instead of the
    # advanced-index put (RuntimeHooks.context_onehot_index_fill, set by the
    # decoder runner).
    context_onehot_index_fill: bool = False
    # With context_onehot_index_fill: write each padding slot's one-hot rows
    # with fills of a basic-indexed view instead of a slot upload
    # (RuntimeHooks.padding_onehot_fills, set by the decoder runner).
    padding_onehot_fills: bool = False
    # Verify a generation-only step's hidden states without the row gather
    # (deploy-time; RuntimeHooks.skip_verify_row_gather).
    skip_verify_row_gather: bool = False
    # Advanced-sampling specialization (deploy-time; from DecodingBaseConfig.advanced_sampling_mode).
    advanced_sampling_mode: AdvancedSamplingMode = AdvancedSamplingMode.FULL
    # Whether the occurrence penalties are enabled (deploy-time; from
    # DecodingBaseConfig.enable_penalty). Gates the occurrence workspace allocation.
    enable_penalty: bool = False
    # Text watermarking: set from TorchLlmArgs.watermark_config, None when it is off. Its device
    # state is allocated by prepare_watermark_buffers.
    watermark: Optional[WatermarkSpecState] = None
    # Occurrence-penalty device state; None until prepare_penalty_buffers runs.
    # See penalty_ops.PenaltyState for what each buffer holds and why the prompt is
    # split from generated tokens.
    penalty_state: Optional["penalty_ops.PenaltyState"] = None
    # Per-slot embedding-bias and bad-words tables; None until prepare_logit_edit_buffers
    # runs. Gated by enable_penalty like the occurrence penalties: both rewrite the target
    # logits ahead of acceptance, which the deploy must opt into.
    logit_edit_state: Optional["logit_edits.LogitEditState"] = None
    # Whether any request in the current batch has a penalty. Diagnostic only: it
    # must NOT gate the apply pass, because decode steps replay a CUDA graph
    # captured during warmup, when the flag is necessarily False. Whether a row is
    # actually penalized is decided on device by ``penalty_active``.
    #
    # Held in a list rather than a plain bool because create_cuda_graph_metadata
    # shallow-copies this object and both views must observe the same value; same
    # reasoning as _sampling_params_signature below.
    _batch_uses_penalty: list = field(default_factory=lambda: [False],
                                      repr=False)

    @property
    def batch_uses_penalty(self) -> bool:
        return self._batch_uses_penalty[0]

    @batch_uses_penalty.setter
    def batch_uses_penalty(self, value: bool) -> None:
        self._batch_uses_penalty[0] = value

    # Sampling parameters for non-greedy sampling (per-request)
    temperatures: Optional[torch.Tensor] = None
    top_ks: Optional[torch.Tensor] = None
    top_ps: Optional[torch.Tensor] = None
    min_ps: Optional[torch.Tensor] = None
    # Pre-computed top_k_max scalar (CPU-side) to avoid CUDA-graph-incompatible
    # dynamic boolean tensor indexing inside verify_dynamic_tree_rejection_from_logits_out.
    top_k_max: int = 0
    # Sampling parameters indexed per request.
    request_temperatures: Optional[torch.Tensor] = None
    request_top_ks: Optional[torch.Tensor] = None
    request_top_ps: Optional[torch.Tensor] = None
    request_min_ps: Optional[torch.Tensor] = None
    # Per-request divisor of the target-logprob kernel (target_logprob_divisor), in batch order; zero rows are
    # skipped by the kernel.
    request_logprob_divisors: Optional[torch.Tensor] = None
    # [0] the values last uploaded to request_logprob_divisors, [1] the values the last scan found. A list for
    # the reason _sampling_params_signature is one: the graph views share the tensor.
    _logprob_state: list = field(default_factory=lambda: [None, None],
                                 repr=False)
    # Describe what the sampling-parameter buffers currently hold, so a step
    # that reproduces them can skip the refill. Two entries because the two
    # buffer groups depend on different things:
    #   [0] request_* -- the per-request values, in batch order.
    #   [1] the expanded per-token buffers, which additionally depend on each
    #       request's token count (a context request contributing one row
    #       instead of draft_len + 1 shifts every later request's offset).
    # A context->generation transition therefore invalidates [1] while leaving
    # [0] valid. See _sampling_params_buffers_need_update.
    #
    # Held in a list rather than plain fields because
    # create_cuda_graph_metadata shallow-copies this object: the graph views
    # and the eager view write the *same* tensors, so they must agree on what
    # those tensors hold. Plain fields would give each view its own stale
    # answer and let one skip a fill another view invalidated.
    _sampling_params_signature: list = field(
        default_factory=lambda: [None, None], repr=False)
    # Last result of _scan_one_model_sampling with its key (see
    # _sampling_scan_cache_key).
    _sampling_scan_cache: Optional[tuple] = field(default=None, repr=False)
    # Per-row Philox state for user-specified ``SamplingParams.seed``, laid out
    # to match the logits rows the sampling kernels consume.
    #
    # ``request_seeds`` carries the request's own seed (the engine-wide seed
    # for unseeded requests). ``request_offsets`` carries how far that
    # request's stream has advanced, which is what separates one step from the
    # next: with a fixed user seed the offset is the only thing that changes,
    # and taking it from the request's own progress -- rather than a global
    # step counter -- keeps a seeded request reproducible regardless of which
    # batch it lands in.
    #
    # The fused kernel, the acceptance kernels and the flashinfer ops behind
    # the non-fused advanced sampling modes all honor these per row. The
    # flashinfer ops also use the row index as the Philox subsequence, so under
    # those modes a seeded request's tokens still depend on its batch position.
    request_seeds: Optional[torch.Tensor] = None
    request_offsets: Optional[torch.Tensor] = None
    # Shared Philox RNG state manager (same lifecycle logic as TorchSampler):
    # seeded requests are tracked per (py_seq_slot, py_request_id) and reset on
    # slot reuse; unseeded and dummy requests draw from one monotonically
    # advancing counter starting at UNSEEDED_OFFSET_BASE.
    #
    # Held as one object so create_cuda_graph_metadata's shallow copy keeps
    # graph and eager views sharing the exact same per-slot and unseeded
    # counters. Deliberately does NOT read request.py_decoding_iter because the
    # overlap scheduler populates this state before _update_requests increments
    # that field.
    _rng_state: _SeedManager = field(
        default_factory=lambda: _SeedManager(global_seed=DEFAULT_SAMPLING_SEED),
        repr=False,
    )
    # The same state expanded to one entry per logits row, mirroring the
    # temperatures / top_ks / top_ps / min_ps layout, for the sampling calls that
    # consume rows rather than requests.
    seeds: Optional[torch.Tensor] = None
    offsets: Optional[torch.Tensor] = None
    # Whether to use sampling parameters when sampling draft tokens.
    use_sampling_params_for_draft_tokens: bool = False
    # Vocab size used for draft_probs buffer allocation.
    vocab_size: int = 0
    # Size of the SeqSlotManager pool. py_seq_slot values range over
    # [0, num_seq_slots); DeepSeek-V4 overlap can use 2 * max_batch_size,
    # larger than max_num_requests (== max_batch_size).
    # Slot-indexed buffers (draft_probs) must span this full range.
    # 0 falls back to max_num_requests.
    num_seq_slots: int = 0
    # Draft-model vocab size. full_draft_probs is allocated only when it differs
    # from vocab_size; 0 (unknown) or a value equal to vocab_size means shared
    # vocab and skips the buffer.
    draft_vocab_size: int = 0
    # Draft probabilities buffer for rejection sampling, indexed by py_seq_slot
    # so per-request data is stable across iterations regardless of batch
    # composition shifts (chunking ctx, gen completion, new ctx joining).
    # Shape: [num_seq_slots, max_draft_len, vocab_size].
    draft_probs: Optional[torch.Tensor] = None
    draft_probs_vocab_size: int = 0
    # Scratch row index that dummy/padding requests (py_seq_slot is None) route
    # to, captured when draft_probs is allocated so it tracks the buffer's real
    # size. It must NOT be re-derived from max_num_requests at use time:
    # create_cuda_graph_metadata shrinks max_num_requests to the graph bucket
    # size while sharing the full-size buffer, so a bucket-relative index would
    # collide with a real request's slot row and overwrite its draft probs.
    dummy_slot_row: int = 0
    # Last dimension size of the draft logits/probs stored in draft_probs.
    draft_probs_last_dim: int = 0
    # Per-request slot ids (py_seq_slot) for the current batch, in batch order.
    # Used to scatter draft probs by slot at write time and gather them by slot
    # at the next iter's verify. Shape: [max_num_requests], dtype=long.
    batch_slot_ids: Optional[torch.Tensor] = None
    # Draft probs expanded to the target vocab size. Zero-filled once at
    # prepare(); each rejection iter overwrites only the d2t-selected positions
    # (or [:draft_vocab] when there is no d2t).
    # Shape: [max_num_requests, max_draft_len, vocab_size].
    full_draft_probs: Optional[torch.Tensor] = None
    # Cached d2t-projected target vocab indices, computed once on first use.
    # Shape: [draft_vocab_size], dtype long.
    d2t_target_indices: Optional[torch.Tensor] = None

    def __post_init__(self):
        pass

    def allocate_context_prompt_lookahead(self) -> None:
        """Allocate a CUDA-graph-stable prompt lookahead buffer."""
        self.context_prompt_lookahead_tokens = torch.full(
            (self.max_num_requests, ),
            INVALID_PROMPT_LOOKAHEAD_TOKEN,
            dtype=torch.int32,
            device="cuda",
        )

    def populate_context_prompt_lookahead(self,
                                          lookahead_tokens: List[int]) -> None:
        """Populate immediate prompt lookahead for this batch's context rows."""
        if self.context_prompt_lookahead_tokens is None:
            return

        num_contexts = len(lookahead_tokens)
        if num_contexts == 0:
            return
        assert num_contexts <= self.context_prompt_lookahead_tokens.shape[0], (
            f"Context batch size {num_contexts} exceeds prompt lookahead "
            f"capacity {self.context_prompt_lookahead_tokens.shape[0]}")

        tokens_cpu = torch.tensor(
            lookahead_tokens,
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self.context_prompt_lookahead_tokens[:num_contexts].copy_(
            tokens_cpu, non_blocking=True)

    @property
    def _rng_target_slots(self) -> int:
        return (self.max_total_draft_tokens +
                1 if self.is_spec_dec_tree else self.max_draft_len + 1)

    def rng_draft_slot(self, draft_step: int) -> int:
        """Window slot of a draft launch, or of a block sampler's first row."""
        return self._rng_target_slots + draft_step

    @property
    def rng_accept_slot(self) -> int:
        """Window slot of the acceptance kernel."""
        return self._rng_target_slots + self.max_draft_len

    def _populate_request_rng_state(
        self,
        requests: list["LlmRequest"],
        per_request_normalized: list[tuple[float, int, float, float, int]],
        defer_rows: Optional[int] = None
    ) -> Optional[tuple[list[int], list[int]]]:
        """Fill the Philox seed/offset buffers for this batch.

        A request's seed is fixed for its lifetime, so the offset is what has
        to advance between steps -- otherwise every step of a seeded request
        would draw the same numbers. A seeded request takes it from its own
        slot's window counter, rather than a shared one, which ties the stream
        to how far that request has decoded instead of to when it was
        scheduled.

        Both layouts are produced: ``request_*`` with one entry per request,
        and ``seeds`` / ``offsets`` expanded to one entry per logits row (the
        temperatures / top_ks / top_ps / min_ps layout), because the sampling calls
        take one or the other.

        A request that specified no seed gets ``DEFAULT_SAMPLING_SEED`` and an
        offset window from the counter shared by all unseeded requests. Each of
        its rows takes its own slot of that window, so its streams are separated
        from each other and from every other unseeded request's, including its
        own earlier steps -- unseeded requests sample independently of each
        other, just reproducibly for a given traffic history.

        An all-greedy batch, which draws no random numbers, only advances the
        window counters.
        """
        user_seeds = [
            OneModelSamplingParams.of_request(request).seed
            for request in requests
        ]
        window = (self.rng_accept_slot + 1) * _RNG_SLOT_SPAN
        request_seeds, request_offsets = self._rng_state.take_request_windows(
            requests, window_size=window, user_seeds=user_seeds)
        num_tokens_per_request = np.array(
            [n for *_, n in per_request_normalized], dtype=np.int64)
        num_rows = int(num_tokens_per_request.sum())

        # A batch wider than the buffers would silently truncate the copies
        # below, so assert rather than grow: CUDA graph batch sizes are already
        # clamped to the executor's batch size (filter_cuda_graph_batch_sizes),
        # and graph padding refuses to cross it, so exceeding it here means the
        # invariant broke upstream and should surface.
        assert len(requests) <= self.max_num_requests, (
            f"batch has {len(requests)} requests but max_num_requests is "
            f"{self.max_num_requests}")
        # Allocated on greedy steps too: sampled graphs keep these addresses.
        if (self.request_seeds is None
                or self.request_seeds.numel() < self.max_num_requests):
            self.request_seeds = torch.zeros(self.max_num_requests,
                                             dtype=torch.int64,
                                             device='cuda')
            self.request_offsets = torch.zeros(self.max_num_requests,
                                               dtype=torch.int64,
                                               device='cuda')
        if self.seeds is None or self.seeds.numel() < num_rows:
            # Match the per-token buffers' capacity so a later batch with more
            # rows does not reallocate mid-stream.
            capacity = max(
                num_rows,
                self.temperatures.numel()
                if self.temperatures is not None else 0)
            self.seeds = torch.zeros(capacity, dtype=torch.int64, device='cuda')
            self.offsets = torch.zeros(capacity,
                                       dtype=torch.int64,
                                       device='cuda')

        # An all-greedy batch runs the argmax graph, which reads none of these
        # buffers. The offset windows above still advance, so skipping the
        # copies changes no later batch's streams. A temperature-only batch
        # still uploads: a target head the worker cannot shard (vocab padding)
        # samples it on the stock path, which reads them.
        if self.is_all_greedy_sample:
            return None

        if (defer_rows is not None and num_tokens_per_request.size and bool(
            (num_tokens_per_request == defer_rows).all())):
            # The steady MTP stager writes the four buffers from these values in
            # its one kernel: request_* as given, and row j of request r as
            # (seed_r, offset_r + j * _RNG_SLOT_SPAN), the expansion below.
            return request_seeds, request_offsets

        request_seeds = np.array(request_seeds, dtype=np.int64)
        request_offsets = np.array(request_offsets, dtype=np.int64)
        # Row r of a request's window draws from slot r.
        flat_seeds = np.repeat(request_seeds, num_tokens_per_request)
        row_starts = np.cumsum(num_tokens_per_request) - num_tokens_per_request
        row_in_request = (np.arange(num_rows, dtype=np.int64) -
                          np.repeat(row_starts, num_tokens_per_request))
        flat_offsets = (np.repeat(request_offsets, num_tokens_per_request) +
                        row_in_request * _RNG_SLOT_SPAN)

        # The forward is the first reader of these buffers.
        pack = self.pack_rng_uploads
        _upload_host_values(self.request_seeds, request_seeds, pack,
                            CopySite.SPEC_RNG_REQUEST_SEEDS)
        _upload_host_values(self.request_offsets, request_offsets, pack,
                            CopySite.SPEC_RNG_REQUEST_OFFSETS)
        _upload_host_values(self.seeds, flat_seeds, pack,
                            CopySite.SPEC_RNG_SEEDS)
        _upload_host_values(self.offsets, flat_offsets, pack,
                            CopySite.SPEC_RNG_OFFSETS)

    def prepare_rejection_sampling_buffers(self):
        """
        Allocate slot state and batch scratch for one-model rejection sampling.

        Idempotent and gated on ``use_rejection_sampling``.
        """
        if not self.use_rejection_sampling:
            return

        # Slot-indexed buffers span the full SeqSlotManager pool: py_seq_slot
        # can range over [0, num_seq_slots), which under DeepSeek-V4 overlap
        # exceeds max_num_requests. Fall back to max_num_requests when the pool
        # size is unknown (0). One extra scratch row at index ``slot_capacity``
        # absorbs CUDA-graph dummy/padding requests (``py_seq_slot is None``).
        slot_capacity = self.num_seq_slots or self.max_num_requests
        num_slot_rows = slot_capacity + 1

        if self.draft_probs is None and self.vocab_size > 0:
            # [slot, draft_step, vocab]: scatter/gather by stable slot id.
            self.draft_probs = torch.empty(
                (num_slot_rows, self.max_draft_len, self.vocab_size),
                dtype=torch.float32,
                device='cuda')
            self.draft_probs_vocab_size = self.vocab_size
            # Dummy requests route to the extra scratch row (the buffer's last
            # row at index ``slot_capacity``). Capture it here against the real
            # allocation size so it stays correct on graph copies that shrink
            # max_num_requests and under overlap where slot_capacity exceeds it.
            self.dummy_slot_row = slot_capacity
        if self.batch_slot_ids is None and self.max_num_requests > 0:
            self.batch_slot_ids = torch.empty((self.max_num_requests, ),
                                              dtype=torch.long,
                                              device='cuda')
        # full_draft_probs (d2t-expanded) is read only when draft and target
        # vocabularies differ; skip it otherwise. Zero-filled once.
        # This scratch is indexed by generation batch position after gathering
        # draft_probs by slot, so it needs neither the slot pool nor a dummy row.
        if (self.full_draft_probs is None and self.vocab_size > 0
                and self.draft_vocab_size not in (0, self.vocab_size)):
            self.full_draft_probs = torch.zeros(
                (self.max_num_requests, self.max_draft_len, self.vocab_size),
                dtype=torch.float32,
                device='cuda')

    @property
    def has_logprob_request(self) -> bool:
        """Whether the last scan found a request that asks for target logprobs."""
        return self._logprob_state[1] is not None

    @property
    def can_hold_logprob_request(self) -> bool:
        """Whether this step's graph variant can serve a logprob request. A batch with one never takes the greedy
        or the temperature-only variants (``one_model_sampling_mode``), so those publish no scores."""
        return not (self.is_all_greedy_sample or self.temperature_only
                    or self.is_all_temperature_only)

    def prepare_logprob_buffers(self) -> None:
        """Allocate the per-request divisors of the target-logprob kernel. Idempotent; a no-op without a GPU.

        Allocated before any graph is captured, so every captured variant that can score its tokens reads one
        stable address (see ``populate_sampling_params_for_one_model``).
        """
        if (self.request_logprob_divisors is None and self.max_num_requests > 0
                and torch.cuda.is_available()):
            self.request_logprob_divisors = torch.zeros(self.max_num_requests,
                                                        dtype=torch.float32,
                                                        device='cuda')
            self._logprob_state[0] = None

    def _populate_logprob_params(self) -> None:
        """Upload the per-request divisors found by the last scan, only when they changed.

        A step without logprob requests after another step without any compares two Nones and does nothing; a
        step that follows one with requests zeroes the buffer once, so no stale row is scored.
        """
        found = self._logprob_state[1]
        uploaded = self._logprob_state[0]
        buffer = self.request_logprob_divisors
        if buffer is None or found is uploaded or found == uploaded:
            return
        values = np.zeros(buffer.numel(), dtype=np.float32)
        if found is not None:
            values[:len(found)] = found
        _upload_host_values(buffer, values, site=CopySite.SPEC_LOGPROB_DIVISORS)
        self._logprob_state[0] = found

    def prepare_penalty_buffers(self):
        """Allocate the occurrence-penalty state. Idempotent; no-op when disabled.

        Sized and indexed exactly like the rejection buffers -- see
        ``prepare_rejection_sampling_buffers`` for why the slot pool is
        ``num_seq_slots`` (not ``max_num_requests``) and why one scratch row is
        appended for dummy/padding requests.
        """
        if not self.enable_penalty or self.vocab_size <= 0:
            return
        slot_capacity = self.num_seq_slots or self.max_num_requests
        if slot_capacity <= 0:
            return

        if self.penalty_state is None:
            self.penalty_state = penalty_ops.PenaltyState.create(
                slot_capacity=slot_capacity, vocab_size=self.vocab_size)
        # The scratch row padding requests route to. Normally published by
        # prepare_rejection_sampling_buffers, which returns early when rejection
        # sampling is off -- leaving it at 0, a live request's row -- so publish it
        # here too. Both buffers append their scratch row at the same index, so the
        # single value stays correct for either consumer.
        self.dummy_slot_row = slot_capacity
        if self.batch_slot_ids is None and self.max_num_requests > 0:
            # Normally allocated by prepare_rejection_sampling_buffers; the penalties
            # need the same row -> slot table even when rejection sampling is off.
            self.batch_slot_ids = torch.empty((self.max_num_requests, ),
                                              dtype=torch.long,
                                              device='cuda')

    def prepare_logit_edit_buffers(self):
        """Allocate the embedding-bias and bad-words tables. Idempotent; no-op when disabled.

        Sized and indexed like the penalty buffers (see ``prepare_penalty_buffers``), which
        also publishes the scratch row and the row -> slot table these tables share.
        """
        if (not self.enable_penalty or self.vocab_size <= 0
                or self.logit_edit_state is not None):
            return
        slot_capacity = self.num_seq_slots or self.max_num_requests
        if slot_capacity <= 0:
            return
        self.logit_edit_state = logit_edits.LogitEditState.create(
            slot_capacity=slot_capacity, vocab_size=self.vocab_size)

    def prepare_watermark_buffers(self):
        """Allocate the watermark state. Idempotent; no-op when watermarking is off.

        Sized and indexed like the penalty buffers (see ``prepare_penalty_buffers``): the slot
        pool is ``num_seq_slots`` plus one scratch row for dummy/padding requests.
        """
        if self.watermark is None or self.watermark.ready:
            return
        slot_capacity = self.num_seq_slots or self.max_num_requests
        self.watermark.prepare(
            num_slots=slot_capacity,
            max_num_requests=self.max_num_requests,
            max_draft_len=self.max_draft_len,
            use_rejection_sampling=self.use_rejection_sampling)
        if not self.watermark.ready:
            return
        self.dummy_slot_row = slot_capacity
        if self.batch_slot_ids is None and self.max_num_requests > 0:
            self.batch_slot_ids = torch.empty((self.max_num_requests, ),
                                              dtype=torch.long,
                                              device='cuda')

    @property
    def watermark_ready(self) -> bool:
        """Whether the watermark's device state exists (it is configured and prepared)."""
        return self.watermark is not None and self.watermark.ready

    def _populate_watermark_params(self, requests):
        """Reset the state of new slot occupants and flag which requests carry a watermark.

        Runs on the host before the forward. A request that is still prefilling in chunks
        samples nothing in this step and must not advance its context.
        """
        state = self.watermark
        if not self.watermark_ready:
            return
        handler = state.handler
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

        def samples_a_token(request) -> bool:
            if request.py_seq_slot is None:
                return False
            return (request.state == LlmRequestState.GENERATION_IN_PROGRESS
                    or request.is_last_context_chunk)

        sampling = [r for r in requests if samples_a_token(r)]
        handler.observe(sampling)
        flags = [
            samples_a_token(r) and handler.is_enabled(r.py_seq_slot)
            for r in requests
        ]
        flags += [False] * (state.enabled.shape[0] - len(flags))
        state.enabled.copy_(torch.tensor(flags,
                                         dtype=torch.bool,
                                         pin_memory=prefer_pinned()),
                            non_blocking=True)

    @staticmethod
    def _request_tokens(request):
        """The token ids the request holds, or None when they are unavailable.

        Its prompt, followed by every token it generated before it took its slot:
        on a disaggregated context worker, or before a pause it replays.
        """
        get_tokens = getattr(request, "get_tokens", None)
        if get_tokens is None:
            return None
        tokens = get_tokens(0)
        if not len(tokens):
            return None
        return torch.tensor(tokens,
                            dtype=torch.int64,
                            pin_memory=prefer_pinned())

    @staticmethod
    def _penalty_value(sampling_config, name: str, default: float) -> float:
        """Read one penalty parameter, which the C++ SamplingConfig holds as an
        optional singleton list. Missing / empty / None all mean "not set"."""
        if sampling_config is None:
            return default
        values = getattr(sampling_config, name, None)
        if values is None:
            return default
        if isinstance(values, (list, tuple)):
            if len(values) == 0 or values[0] is None:
                return default
            return float(values[0])
        return float(values)

    def _populate_penalty_params(self, requests):
        """Write each request's penalty parameters into its slot row.

        Only the rows of the requests in this batch are touched; a slot keeps its
        values for the request's lifetime, and ``penalty_active`` is rewritten every
        step so a slot whose new occupant has no penalties stops being penalized
        (slot reuse would otherwise inherit the previous request's parameters).

        Counts for a newly admitted slot are zeroed here as well, for the same
        reason. Requests without a slot (CUDA-graph dummies) are skipped; their
        rows keep the no-op defaults.
        """
        state = self.penalty_state
        if not self.enable_penalty or state is None:
            return

        slots: list[int] = []
        repetition: list[float] = []
        presence: list[float] = []
        frequency: list[float] = []
        active: list[bool] = []
        reset_slots: list[int] = []
        seed_requests: list[tuple] = []
        num_rows = state.counts.size(0)

        for request in requests:
            slot = getattr(request, "py_seq_slot", None)
            # Live rows only: a negative slot would wrap onto another request's
            # row, and the last row is the CUDA-graph padding scratch row.
            if slot is None or not 0 <= slot < num_rows - 1:
                continue
            config = getattr(request, "sampling_config", None)
            rep = self._penalty_value(config, "repetition_penalty", 1.0)
            pre = self._penalty_value(config, "presence_penalty", 0.0)
            freq = self._penalty_value(config, "frequency_penalty", 0.0)
            ignore_len = int(
                self._penalty_value(config, "prompt_ignore_length", 0.0))
            slots.append(slot)
            repetition.append(rep)
            presence.append(pre)
            frequency.append(freq)
            active.append(rep != 1.0 or pre != 0.0 or freq != 0.0)
            # A request is starting its sequence in this slot: drop whatever the
            # slot's previous occupant accumulated, then seed the tokens this one
            # starts from. Only penalized requests are seeded -- reading the tokens
            # costs a host-side copy that an unpenalized request would never consult.
            #
            # A context request starts at its LAST chunk, not merely in the context
            # state. Under chunked prefill ``is_context_init_state`` stays true for
            # every chunk. Resetting on each one would wipe the state the earlier
            # chunks built and re-seed the prompt several times.
            # A disaggregated generation request reaches the slot without a context
            # step. It starts when it first holds the slot.
            owner = state.slot_owner[slot]
            if getattr(request, "is_context_init_state", False):
                starts = getattr(request, "is_last_context_chunk", True)
            else:
                starts = owner is None or owner() is not request
            if starts:
                state.slot_owner[slot] = slot_owner_ref(request)
                reset_slots.append(slot)
                if active[-1]:
                    seed_requests.append((slot, request, ignore_len))

        # Host-side gate for the apply pass: with no penalized request in the batch,
        # the whole vocab-sized rewrite is a no-op worth skipping.
        self.batch_uses_penalty = any(active)

        if not slots:
            return

        slots_cuda = torch.tensor(slots,
                                  dtype=torch.long,
                                  pin_memory=prefer_pinned()).to(
                                      'cuda', non_blocking=True)
        params = torch.tensor([repetition, presence, frequency],
                              dtype=torch.float32,
                              pin_memory=prefer_pinned()).to('cuda',
                                                             non_blocking=True)
        state.repetition.index_copy_(0, slots_cuda, params[0])
        state.presence.index_copy_(0, slots_cuda, params[1])
        state.frequency.index_copy_(0, slots_cuda, params[2])
        state.active.index_copy_(
            0, slots_cuda,
            torch.tensor(active, dtype=torch.bool,
                         pin_memory=prefer_pinned()).to('cuda',
                                                        non_blocking=True))
        if reset_slots:
            reset_cuda = torch.tensor(reset_slots,
                                      dtype=torch.long,
                                      pin_memory=prefer_pinned()).to(
                                          'cuda', non_blocking=True)
            state.counts.index_fill_(0, reset_cuda, 0)
            # The prompt bitmask is per-sequence too: a reused slot must not inherit
            # the previous occupant's prompt.
            state.prompt_mask.index_fill_(0, reset_cuda, 0)

        # Seeded after the reset above, or the clear would wipe what we just wrote.
        for slot, request, ignore_len in seed_requests:
            tokens = self._request_tokens(request)
            # The ignored prefix stays within the prompt as submitted, never the
            # tokens generated after it (a paused request's prompt grows to hold them).
            prompt_len = getattr(request, "orig_prompt_len", None)
            if prompt_len is not None:
                ignore_len = min(ignore_len, prompt_len)
            # Under disaggregated Helix each CP rank holds only its slice of the
            # prompt (merge_helix_requests, which also sets py_helix_prompt_tail).
            # The ranks sample the same logits and must stay in step, so only the
            # tokens generated after the prompt, the same on every rank, are seeded.
            if tokens is not None and getattr(request, "py_helix_prompt_tail",
                                              None) is not None:
                if prompt_len is not None and len(tokens) > prompt_len:
                    tokens = tokens[prompt_len:]
                    ignore_len = 0
                else:
                    tokens = None
            if tokens is not None:
                penalty_ops.seed_prompt(self, slot, tokens, ignore_len)

    def write_padding_onehot_draft_probs(self, padding_slot_ids, draft_len):
        """Write a one-hot draft-prob row (prob 1.0 at draft-vocab token id 0,
        the placeholder token) into each padding gen request's stable slot row.

        Padding requests are gen requests that entered this iteration with 0 real
        draft tokens (e.g. a runtime_draft_len K->0->K dynamic-draft-len toggle).
        Their slot's draft_probs row was never scattered by the draft sampler, so
        the next iteration's (possibly CUDA-graph-captured) rejection kernel would
        read a stale/uninitialized distribution. Writing a legal one-hot row makes
        acceptance reject the placeholder and resample from the target (equivalent
        to strict acceptance) for those rows. Written eagerly before graph replay
        into the stable draft_probs buffer, so the replayed kernel reads it.

        Idempotent w.r.t. context->gen transitions whose row was already one-hot'd
        by write_context_onehot_draft_probs. The width matches the value already
        published in draft_probs_last_dim (what acceptance reads), so it is NOT
        overwritten here. No-op unless rejection is enabled and slots exist.
        Static shapes -> CUDA-graph safe.
        """
        if (not padding_slot_ids
                or not getattr(self, "use_rejection_sampling", False)
                or self.draft_probs is None):
            return
        onehot_vocab = (self.draft_probs_last_dim if self.draft_probs_last_dim
                        > 0 else self.draft_probs_vocab_size)
        # The last draft_probs row is the shared scratch row (dummy_slot_row).
        bad = [s for s in padding_slot_ids if s < 0 or s >= self.dummy_slot_row]
        if bad:
            # Writing a different row would leave the real slot's distribution
            # stale and break lossless acceptance, so fail loudly instead.
            raise RuntimeError(
                f"rejection sampling: padding slot ids {bad[:8]} outside "
                f"slot rows [0, {self.dummy_slot_row}) "
                f"(num_seq_slots={self.num_seq_slots}, "
                f"max_num_requests={self.max_num_requests}, "
                f"is_cuda_graph={self.is_cuda_graph})")
        if getattr(self, "context_onehot_index_fill", False):
            if self.padding_onehot_fills:
                # Fills of a basic-indexed row take the value as a kernel argument.
                for slot in padding_slot_ids:
                    rows = self.draft_probs[slot, :draft_len]
                    rows[:, :onehot_vocab].fill_(0.0)
                    rows[:, 0].fill_(1.0)
                return
            # A device tensor built from a list blocks the host until the
            # stream drains; a pinned upload does not.
            slots = torch.tensor(padding_slot_ids,
                                 dtype=torch.long,
                                 pin_memory=prefer_pinned()).to(
                                     self.draft_probs.device, non_blocking=True)
            _fill_onehot_draft_prob_rows(self.draft_probs, slots, draft_len,
                                         onehot_vocab)
            return
        slots = torch.tensor(padding_slot_ids,
                             dtype=torch.long,
                             device=self.draft_probs.device)
        self.draft_probs[slots, :draft_len, :onehot_vocab] = 0.0
        self.draft_probs[slots, :draft_len, 0] = 1.0

    def write_real_draft_rows(self, real_draft_rows: List[bool],
                              draft_prob_lens: List[int]) -> None:
        """Write which generation rows verify drafts the drafter made.

        Forced acceptance reads ``real_draft_rows``, possibly in a captured CUDA
        graph, so the buffer is allocated once and written eagerly before the
        forward. Rows past this batch keep stale values that nothing reads.
        """
        if self.real_draft_rows is None:
            self.real_draft_rows = torch.ones((self.max_num_requests, ),
                                              dtype=torch.bool,
                                              device='cuda')
        if real_draft_rows:
            _upload_host_values(self.real_draft_rows,
                                np.asarray(real_draft_rows, dtype=np.bool_),
                                site=CopySite.SPEC_REAL_DRAFT_ROWS)
        if not self.use_rejection_sampling:
            return
        if self.draft_prob_lens is None:
            self.draft_prob_lens = torch.zeros(
                self.max_num_requests,
                dtype=torch.int32,
                device=self.real_draft_rows.device)
        if draft_prob_lens:
            _upload_host_values(self.draft_prob_lens,
                                np.asarray(draft_prob_lens, dtype=np.int32),
                                site=CopySite.SPEC_DRAFT_PROB_LENS)

    def dp_num_tokens(self) -> int:
        """Return the attention-DP token count for the current batch.

        Some modes publish a count that differs from the scheduled
        ``num_tokens`` (the draft-verification positions are excluded). Both
        consumers read it from here so they cannot drift apart:
        ``prepare()``, which rewrites ``self.num_tokens`` into this shape, and
        the attention-DP allgather in ``model_engine``, which runs *before*
        ``prepare()``. The allgathered value is what overrides
        ``attn_metadata.all_rank_num_tokens`` on the step-0 draft forward,
        which is why each mode's convention is load-bearing.

        Contract: reads ``self.num_tokens`` and ``self.num_generations``, so
        both must already be set for this batch, and it must be called before
        ``prepare()`` rewrites ``num_tokens`` -- it is not idempotent for the
        modes that subtract. The base metadata keeps the count as-is.
        """
        return self.num_tokens

    def prepare(self):
        """
        Hook to be called before the forward step of the model.
        """
        self.prepare_rejection_sampling_buffers()

    def create_cuda_graph_metadata(self, max_batch_size: int):
        """
        Creates metadata for CUDA graph execution.
        """
        if self.is_cuda_graph:
            return self

        # Slot-indexed state persists across steps that may run eagerly or under
        # different graphs, so every view must share one allocation: allocate it
        # here before the shallow copy rather than lazily in each view.
        self.prepare_rejection_sampling_buffers()
        self.prepare_logprob_buffers()
        self.prepare_penalty_buffers()
        self.prepare_logit_edit_buffers()
        self.prepare_watermark_buffers()
        cuda_graph_metadata = copy.copy(self)
        cuda_graph_metadata.is_cuda_graph = True
        cuda_graph_metadata.max_num_requests = max_batch_size
        # NB: the shallow copy deliberately keeps sharing
        # _sampling_params_signature with this object. Both views write the
        # same sampling-parameter tensors, so the record of what those tensors
        # hold has to be shared too.
        cuda_graph_metadata.__post_init__()
        return cuda_graph_metadata

    def is_layer_capture(self, layer_id: int):
        """
        Whether the layer should be captured (eg for Eagle3).
        By default, does nothing.
        """
        return False

    def maybe_capture_hidden_states(self, layer_id: int,
                                    hidden_states: torch.Tensor,
                                    residual: torch.Tensor) -> None:
        """
        Some spec decode algorithms require hidden states from the target
        model. Use this method to record them. By default, does nothing.
        """

    def _scan_one_model_sampling(
        self, requests: list["LlmRequest"]
    ) -> tuple[list[tuple[float, int, float, float, int]], list[int]]:
        """Single source of truth for one-engine sampling-param detection.

        Scans the batch's sampling configs and sets skip_*/is_all_greedy_sample
        (honoring the group-synchronized value, see below). Returns
        ``(per_request_normalized, per_request_slot_ids)`` for buffer
        population. Does NOT allocate or fill GPU buffers, so it is safe to call
        before the CUDA graph key is built.
        """
        from tensorrt_llm._torch.pyexecutor.llm_request import (
            LlmRequestState, get_request_tokens_per_gen_step)

        # Phase 1: collect per-request flags and normalized values.
        # Run twice per step: the last result is reused for the same requests,
        # states, slots, draft length and group override (a request's sampling
        # config is fixed for its lifetime).
        scan_key = _sampling_scan_cache_key(self, requests)
        if scan_key is not None:
            cached = self._sampling_scan_cache
            if cached is not None and cached[0] == scan_key:
                (_, per_request_normalized, per_request_slot_ids,
                 self.is_all_greedy_sample, all_temperature_only,
                 self._logprob_state[1]) = cached
                _set_temperature_only(self, all_temperature_only)
                return per_request_normalized, per_request_slot_ids

        per_request_normalized: list[tuple[float, int, float, float, int]] = []
        has_non_greedy_requests = False
        all_temperature_only = True
        per_request_slot_ids: list[int] = []
        logprob_divisors: list[float] = []
        ragged_verify = self.is_ragged_verify
        default_generation_tokens = 1 + self.runtime_draft_len

        for request in requests:
            params = OneModelSamplingParams.of_request(request)

            # Generation requests contribute one row per verified position,
            # per-request under ragged verification: the buffers are indexed
            # by flat token position, so a fixed stride would apply request
            # r's sampling params to request r+1's tokens.
            if request.state == LlmRequestState.GENERATION_IN_PROGRESS:
                num_tokens = (get_request_tokens_per_gen_step(
                    request, default_generation_tokens)
                              if ragged_verify else default_generation_tokens)
            else:
                num_tokens = 1

            logprob_divisor = target_logprob_divisor(request, params)
            logprob_divisors.append(logprob_divisor)
            # A request scoring its tokens needs the dense target logits, which the greedy and the
            # vocabulary-sharded temperature variants do not materialise (see one_model_sampling_mode).
            wants_logprobs = logprob_divisor != 0.0
            has_non_greedy_requests |= not params.is_greedy or wants_logprobs
            all_temperature_only &= ((params.is_greedy
                                      or params.is_shard_sampleable)
                                     and not wants_logprobs)

            per_request_normalized.append(
                (params.temperature, params.top_k, params.top_p, params.min_p,
                 num_tokens))
            # py_seq_slot is a stable per-request id used to scatter/gather draft
            # probs across iterations. Dummy/padding requests (py_seq_slot is
            # None) route to the scratch row captured at allocation time (the
            # buffer's real last row), not max_num_requests, which a graph copy
            # shrinks to the bucket size and would alias a real request's slot.
            per_request_slot_ids.append(
                request.py_seq_slot if request.
                py_seq_slot is not None else self.dummy_slot_row)

        # Used in the CUDA graph key to pick the argmax / advanced variant.
        # All-greedy iff EVERY request is greedy and none asks for logprobs -- note a non-greedy request
        # may still enable no filter (e.g. temperature=1.0 with top_k/top_p
        # unset), so this cannot be derived from which filters are in use.
        # Without greedy graphs, greedy rows take the sampled path and still decode greedily.
        self.is_all_greedy_sample = not has_non_greedy_requests and self.greedy_graphs

        # Apply the group-synchronized value last (semantics: see the
        # ``group_all_greedy_sample`` field comment). Local contract: rescans
        # (e.g. populate after the graph key) must converge to the synced
        # value rather than resurrect the local value.
        if self.group_all_greedy_sample is not None:
            self.is_all_greedy_sample = self.group_all_greedy_sample
        _set_temperature_only(self, all_temperature_only)
        # None when no request asks, so a batch without logprob requests compares equal by identity.
        self._logprob_state[1] = (tuple(logprob_divisors)
                                  if any(logprob_divisors) else None)
        if scan_key is not None:
            self._sampling_scan_cache = (scan_key, per_request_normalized,
                                         per_request_slot_ids,
                                         self.is_all_greedy_sample,
                                         all_temperature_only,
                                         self._logprob_state[1])
        return per_request_normalized, per_request_slot_ids

    @property
    def wants_advanced_draft_sampling(self) -> bool:
        """Whether the current batch takes the advanced (rejection) draft
        path: rejection sampling enabled AND not an all-greedy batch.

        Single source of truth for the greedy-vs-advanced decision: the
        sampler branch (``sample_draft_tokens``) and the worker's LM-head-TP
        bypass (``_forward_linear_draft_loop``) must agree exactly -- a
        divergence feeds the wrong logits layout to the sampler -- so both
        read this property instead of re-deriving the predicate.
        """
        return self.use_rejection_sampling and not self.is_all_greedy_sample

    def update_is_all_greedy_sample(self, requests: list["LlmRequest"]) -> None:
        """Refresh ``is_all_greedy_sample`` for the *current* batch.

        Must be called BEFORE the CUDA graph key is built (the key includes
        ``is_all_greedy_sample`` to choose the argmax vs advanced-sampling graph
        variant), so the selected graph stays consistent with the buffers
        ``populate_sampling_params_for_one_model`` fills later.
        """
        if not self.spec_dec_mode.use_one_engine():
            return
        # The synchronized group decision belongs to the previous iteration.
        # Clear it before deriving this iteration's local flag; the caller
        # immediately recomputes the group decision before graph-key lookup.
        self.group_all_greedy_sample = None
        self.group_all_temperature_only = None
        self._scan_one_model_sampling(requests)

    def populate_sampling_params_for_one_model(
        self,
        requests: list["LlmRequest"],
        defer_rng_rows: Optional[int] = None
    ) -> Optional[tuple[list[int], list[int]]]:
        """
        Set up topp/topk/temperatures for 1-model sampler.

        Scans sampling configs to set skip_*/is_all_greedy_sample flags. When
        any request needs sampling, also builds per-token/per-request lists
        and copies them to GPU buffers; all-greedy batches skip this entirely.

        Args:
            requests: The batch's requests.
            defer_rng_rows: The logits rows per request of a caller that writes
                the Philox buffers itself (the steady MTP stager). When every
                request has that many rows, their values are returned instead
                of uploaded.

        Returns:
            The deferred Philox state, (request_seeds, request_offsets) in batch
            order, or None when the buffers were uploaded or not needed.
        """
        if not self.spec_dec_mode.use_one_engine():
            return None

        # Allocate the rejection buffers before copying py_seq_slot values into
        # batch_slot_ids below; this runs earlier than prepare() in the
        # model-engine flow. No-op unless use_rejection_sampling is set.
        self.prepare_rejection_sampling_buffers()
        self.prepare_logprob_buffers()
        # Likewise for the occurrence-penalty workspace. No-op unless enable_penalty.
        self.prepare_penalty_buffers()
        # And the embedding-bias and bad-words tables, under the same flag.
        self.prepare_logit_edit_buffers()
        # And the watermark's per-slot context state. No-op unless watermark_config is set.
        self.prepare_watermark_buffers()

        if self.temperatures is None:
            # Ensures determinism across ranks.
            torch.manual_seed(0)

        per_request_normalized, per_request_slot_ids = (
            self._scan_one_model_sampling(requests))

        tokens_per_request = (self.max_total_draft_tokens + 1 if
                              self.is_spec_dec_tree else self.max_draft_len + 1)
        # Warmup batches may exceed max_num_requests * tokens_per_request (e.g.
        # when CUDA-graph warmup passes use max_batch_size > max_num_requests).
        actual_flat_size = sum(num_tokens
                               for *_, num_tokens in per_request_normalized)
        required_flat_size = max(tokens_per_request * self.max_num_requests,
                                 actual_flat_size)

        if self.temperatures is None or self.temperatures.numel(
        ) < required_flat_size:
            # Fresh tensors hold none of the recorded values.
            self.invalidate_sampling_params_cache()
            # Allocate once; the captured graph reads from these stable addresses.
            self.temperatures = torch.ones(required_flat_size,
                                           dtype=torch.float32,
                                           device='cuda')
            self.top_ks = torch.zeros(required_flat_size,
                                      dtype=torch.int32,
                                      device='cuda')
            self.top_ps = torch.ones(required_flat_size,
                                     dtype=torch.float32,
                                     device='cuda')
            # zeros, not ones: min_p's neutral value is 0.0 where top_p's is 1.0.
            self.min_ps = torch.zeros(required_flat_size,
                                      dtype=torch.float32,
                                      device='cuda')
            self.request_temperatures = torch.ones(self.max_num_requests,
                                                   dtype=torch.float32,
                                                   device='cuda')
            self.request_top_ks = torch.zeros(self.max_num_requests,
                                              dtype=torch.int32,
                                              device='cuda')
            self.request_top_ps = torch.ones(self.max_num_requests,
                                             dtype=torch.float32,
                                             device='cuda')
            self.request_min_ps = torch.zeros(self.max_num_requests,
                                              dtype=torch.float32,
                                              device='cuda')

        deferred_rng_state = self._populate_request_rng_state(
            requests, per_request_normalized, defer_rng_rows)

        # Always-populate the per-request slot id table when rejection sampling
        # is configured: it's tiny (max_num_requests longs) and needed at
        # draft-sampler time to scatter draft probs by slot. The penalties need the
        # same table to map logits rows back to their slot, so they enable it too.
        if (self.use_rejection_sampling or self.enable_penalty
                or self.watermark_ready) and self.batch_slot_ids is not None:
            device_copy.copy(
                CopySite.SPEC_BATCH_SLOT_IDS,
                self.batch_slot_ids[:len(per_request_slot_ids)],
                torch.tensor(
                    per_request_slot_ids,
                    dtype=torch.long,
                    pin_memory=prefer_pinned() and
                    not device_copy.merges_now(CopySite.SPEC_BATCH_SLOT_IDS),
                ),
            )

        # Penalties are independent of the greedy/advanced split -- they rewrite the
        # logits before sampling, so an all-greedy batch is penalized too (its argmax
        # is taken over the penalized logits). Filled before the early return below.
        self._populate_penalty_params(requests)
        # Likewise the embedding bias and the bad words of requests new to their slot.
        if self.logit_edit_state is not None:
            self.logit_edit_state.observe(requests)
        # Likewise the watermark: a greedy request is simply not flagged.
        self._populate_watermark_params(requests)

        # Logprob requests never share a batch variant with the all-greedy one, and the divisors are the only
        # per-request input of the target-logprob kernel.
        self._populate_logprob_params()

        # All-greedy: sampler takes the argmax branch (and rejection sampling
        # is also bypassed for all-greedy), so the per-token buffers are never
        # read. Skip the heavier H->D copies.
        if self.is_all_greedy_sample:
            return deferred_rng_state

        # Phase 2: build per-token / per-request lists and copy to GPU.
        #
        # Sampling params are fixed for a request's lifetime, so a steady-state
        # decode batch reproduces the buffers it already holds. Both the host
        # expansion and the copies sit on the critical path ahead of the
        # forward, so skip whichever group is already current.
        need_update_sampler_param, need_update_expanded_sampler_param = (
            self._sampling_params_buffers_need_update(per_request_normalized))
        fill_min_p = self.advanced_sampling_mode.is_fused
        if not (need_update_sampler_param
                or need_update_expanded_sampler_param):
            return deferred_rng_state

        # Columns: temperature, top_k, top_p, min_p. float64 holds every int32
        # top_k exactly and narrows to float32 like torch.tensor does.
        params = np.array([entry[:4] for entry in per_request_normalized],
                          dtype=np.float64).reshape(-1, 4)
        request_temperatures = params[:, 0].astype(np.float32)
        request_top_ks = params[:, 1].astype(np.int32)
        request_top_ps = params[:, 2].astype(np.float32)
        request_min_ps = params[:, 3].astype(np.float32)

        if need_update_sampler_param:
            _upload_host_values(self.request_temperatures, request_temperatures)
            _upload_host_values(self.request_top_ks, request_top_ks)
            _upload_host_values(self.request_top_ps, request_top_ps)
            if fill_min_p:
                _upload_host_values(self.request_min_ps, request_min_ps)

            # Pre-compute top_k_max on the CPU so CUDA-graph capture does not
            # encounter boolean-tensor indexing (dynamic size) or .item()
            # calls. INT32_MAX is the "top-k disabled" sentinel. Derived from
            # the same values as the per-request buffers, so it is refreshed
            # exactly when they are.
            enabled_top_ks = request_top_ks[
                (request_top_ks > 0)
                & (request_top_ks < torch.iinfo(torch.int32).max)]
            self.top_k_max = int(
                enabled_top_ks.max()) if enabled_top_ks.size else 0

        if need_update_expanded_sampler_param:
            num_tokens = np.array([n for *_, n in per_request_normalized],
                                  dtype=np.int64)
            _upload_host_values(self.temperatures,
                                np.repeat(request_temperatures, num_tokens))
            _upload_host_values(self.top_ks,
                                np.repeat(request_top_ks, num_tokens))
            _upload_host_values(self.top_ps,
                                np.repeat(request_top_ps, num_tokens))
            if fill_min_p:
                _upload_host_values(self.min_ps,
                                    np.repeat(request_min_ps, num_tokens))
        return deferred_rng_state

    def _sampling_params_buffers_need_update(
        self, per_request_normalized: list[tuple[float, int, float, float, int]]
    ) -> tuple[bool, bool]:
        """Report which sampling-parameter buffers this step has to refill.

        Returns ``(need_update_sampler_param,
        need_update_expanded_sampler_param)`` for the per-request buffers and
        the expanded per-token buffers respectively, recording the new
        signatures as a side effect.

        Both signatures are built from ``per_request_normalized``, which every
        consumer reads by batch position -- so its order already encodes the
        batch ordering and a reshuffle changes the signature on its own. Slot
        ids are deliberately absent: they index ``batch_slot_ids`` (copied
        separately for the rejection path), never these buffers, so including
        them would only force refills when a slot changes hands between
        requests that happen to sample identically.

        The expanded buffers additionally depend on each request's token count,
        which sets their layout, so they can need a refill while the
        per-request buffers stay valid -- a context request becoming a
        generation request grows its span from one row to ``draft_len + 1`` and
        shifts every later request. Whenever the per-request buffers need an
        update the expanded ones do too.

        ``top_k_max`` derives from the same values as the per-request buffers,
        so it stays valid for as long as they do.
        """
        values = tuple(
            (temp, top_k, top_p, min_p)
            for temp, top_k, top_p, min_p, _ in per_request_normalized)
        num_tokens = tuple(n for *_, n in per_request_normalized)

        request_signature = values
        expanded_signature = (values, num_tokens)

        need_update_sampler_param = (self._sampling_params_signature[0]
                                     != request_signature)
        need_update_expanded_sampler_param = (self._sampling_params_signature[1]
                                              != expanded_signature)

        self._sampling_params_signature[0] = request_signature
        self._sampling_params_signature[1] = expanded_signature
        return need_update_sampler_param, need_update_expanded_sampler_param

    def invalidate_sampling_params_cache(self) -> None:
        """Force the next populate call to refill both buffer groups.

        Needed whenever the buffers stop reflecting the recorded signatures,
        e.g. after reallocating them.
        """
        self._sampling_params_signature[0] = None
        self._sampling_params_signature[1] = None

    def remap_expanded_sampling_params(self, req_idx: torch.Tensor,
                                       num_tokens: int) -> None:
        """Repack per-logits-row sampling state after device window selection.

        Device window selection can redistribute a fixed token budget among
        requests immediately before replay. The expanded sampling buffers must
        follow the resulting token owners.
        """
        if num_tokens <= 0:
            return
        owners = req_idx[:num_tokens].to(torch.long)
        pairs = (
            (self.request_temperatures, self.temperatures),
            (self.request_top_ks, self.top_ks),
            (self.request_top_ps, self.top_ps),
            (self.request_min_ps, self.min_ps),
            (self.request_seeds, self.seeds),
            (self.request_offsets, self.offsets),
        )
        for request_values, expanded_values in pairs:
            if request_values is None or expanded_values is None:
                continue
            if expanded_values.numel() < num_tokens:
                raise RuntimeError(
                    "device-selected DSpark layout exceeds the captured "
                    "sampling-parameter buffer")
            torch.index_select(request_values,
                               0,
                               owners,
                               out=expanded_values[:num_tokens])

        if self.request_offsets is not None and self.offsets is not None:
            if self.qo_indptr is None:
                raise RuntimeError(
                    "device-selected DSpark sampling requires ragged row starts"
                )
            row_slots = torch.arange(num_tokens,
                                     device=owners.device,
                                     dtype=torch.int64)
            row_slots -= self.qo_indptr.index_select(0, owners)
            self.offsets[:num_tokens].add_(row_slots * _RNG_SLOT_SPAN)

        # The expanded cache now follows the device-selected layout. Force the
        # next host-prepared iteration to restore its own row expansion.
        self._sampling_params_signature[1] = None


class AuxiliarySpeculativeStateHandler(Protocol):
    """Model-side state that verification writes once per draft token.

    Only some draft tokens are accepted. The commit keeps the state written
    for the accepted ones and undoes the rest.
    """

    def commit_speculative_states(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        num_contexts: int,
    ) -> None:
        ...


def _padded_gen_draft_tokens(spec_metadata: SpecMetadata, num_gens: int,
                             runtime_draft_len: int) -> torch.Tensor:
    """Unpack ragged-packed draft tokens into ``[num_gens, runtime_draft_len]``.

    The overlap path packs draft tokens by each request's own window, so the
    buffer holds ``sum(verify_lens) - num_gens`` entries rather than a
    ``num_gens x runtime_draft_len`` rectangle. Acceptance is naturally
    rectangular, so scatter back out; positions past a request's window are
    padding and get masked by ``count_accepted_ragged``.
    """
    from .ragged_helpers import build_qo_indptr, scatter_ragged_to_padded

    # verify_lens counts tokens (bonus position + drafts); the draft buffer
    # only holds the drafts.
    verify_lens = spec_metadata.verify_lens
    total_verify_tokens = spec_metadata.total_verify_tokens
    if verify_lens is None or total_verify_tokens is None:
        raise RuntimeError("ragged verification metadata is incomplete")
    draft_lens = verify_lens - 1
    packed_len = total_verify_tokens - num_gens
    return scatter_ragged_to_padded(
        spec_metadata.draft_tokens[:packed_len],
        verify_lens=draft_lens,
        qo_indptr=build_qo_indptr(draft_lens),
        max_len=runtime_draft_len,
    ).to(torch.int32)


def _fill_onehot_draft_prob_rows(draft_probs: torch.Tensor, slots: torch.Tensor,
                                 draft_len: int, vocab: int) -> None:
    """Set ``draft_probs[slots, :draft_len]`` to the one-hot distribution on
    token 0 over the first ``vocab`` entries
    (SpecMetadata.context_onehot_index_fill)."""
    # index_fill_ takes the value as a kernel argument. Assigning a Python
    # scalar through an advanced index stages it as a pageable host tensor and
    # blocks the host until the stream drains.
    draft_probs[:, :draft_len, :vocab].index_fill_(0, slots, 0.0)
    draft_probs[:, :draft_len, 0].index_fill_(0, slots, 1.0)


def _skip_nonfinite_check(spec_metadata: object, reason: str) -> None:
    """Say once per reason that a step's verify rows were not checked (warmup steps stay quiet)."""
    if getattr(spec_metadata, "is_warmup", False):
        return
    logger.warning_once(
        f"non-finite verify rows are not checked on this speculative step: {reason}",
        key=("spec_nonfinite_check", reason))


def _nonfinite_row_flags(
    hidden_states: object,
    attn_metadata: object,
    spec_metadata: object,
    mapping: Optional[Mapping] = None,
    exchange: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]] = None,
    stock_gather: bool = True,
) -> Optional[torch.Tensor]:
    """Flag the verify rows holding NaN, +inf or -inf: bool ``[R]``, without a host sync.

    The verify rows are ``hidden_states[spec_metadata.gather_ids]``, one per
    verified token, checked by ``_flag_nonfinite_rows`` (``stock_gather`` as
    there). Returns None when the shapes do not show that every id indexes
    ``hidden_states`` (gather ids are built below ``num_tokens``).

    The metadata fields are read with defaults: model shells and their tests
    pass their own metadata types, and a step the check cannot read is
    skipped, never failed.
    """
    if not isinstance(hidden_states, torch.Tensor):
        _skip_nonfinite_check(spec_metadata, "no hidden states")
        return None
    if hidden_states.dim() != 2:
        _skip_nonfinite_check(spec_metadata,
                              "hidden states are not one row per token")
        return None
    gather_ids = getattr(spec_metadata, "gather_ids", None)
    num_tokens = getattr(attn_metadata, "num_tokens", None)
    if (not isinstance(gather_ids, torch.Tensor)
            or not isinstance(num_tokens, int)
            or hidden_states.shape[0] < num_tokens
            or gather_ids.shape[0] > num_tokens):
        _skip_nonfinite_check(
            spec_metadata, "no gather ids or token count, or they do not fit")
        return None
    if (getattr(spec_metadata, "skip_verify_row_gather", False)
            and getattr(attn_metadata, "num_contexts", None) == 0
            and gather_ids.shape[0] == hidden_states.shape[0]):
        # A generation-only step gathers every row in order.
        rows = hidden_states
    else:
        rows = hidden_states[gather_ids]
    return _flag_nonfinite_rows(rows, mapping, exchange, stock_gather)


def _flag_nonfinite_rows(
    rows: torch.Tensor,
    mapping: Optional[Mapping] = None,
    exchange: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]] = None,
    stock_gather: bool = True,
) -> Optional[torch.Tensor]:
    """Flag the rows of ``rows`` holding NaN, +inf or -inf: bool ``[R]``, without a host sync.

    When every rank of ``mapping``'s TP group serves the same requests, each
    rank checks its own copy of the rows. A row is flagged when any rank flags
    it, so all ranks fail the same requests. ``exchange`` may OR the flags
    across the group instead; without ``stock_gather`` its declines give None.
    """
    # x * 0 is 0 for finite x and NaN for NaN or +-inf, and a sum of zeros cannot overflow.
    flags = (rows * 0).sum(dim=-1).isnan()
    if (mapping is None or mapping.tp_size <= 1
            or not mapping.tp_group_shares_requests):
        return flags
    if exchange is not None:
        shared = exchange(flags)
        if shared is not None:
            return shared
    if not stock_gather:
        return None
    from ..distributed.ops import allgather
    gathered = allgather(flags, mapping, dim=0)
    assert isinstance(gathered, torch.Tensor)
    return gathered.view(mapping.tp_size, -1).any(dim=0)


def _publish_nonfinite_request_flags(
        outputs: dict,
        row_flags: Optional[torch.Tensor],
        spec_metadata: object,
        num_contexts: Optional[int],
        verified_width: Optional[int] = None) -> None:
    """Flag each request owning a flagged verify row as ``outputs[NONFINITE_REQUEST_FLAGS_KEY]``.

    ``row_flags`` is bool ``[R]`` from ``_nonfinite_row_flags``; the result is
    bool ``[B]``, one per output row. Rows come one per context request, then
    per generation request. A generation request owns its ``qo_indptr`` window
    on a ragged step, else a uniform count (verify width or tree size), of
    which only the first ``verified_width`` rows count when given. A step
    whose rows match neither publishes nothing.
    """
    if row_flags is None or num_contexts is None:
        return
    batch = outputs["new_tokens_lens"].shape[0]
    gens = batch - num_contexts
    gen_rows = row_flags.shape[0] - num_contexts
    if gens < 0 or gen_rows < 0:
        _skip_nonfinite_check(spec_metadata,
                              "fewer verify rows than context requests")
        return
    gen_row_flags = row_flags[num_contexts:]
    qo_indptr = getattr(spec_metadata, "qo_indptr", None)
    if getattr(spec_metadata, "verify_lens", None) is not None:
        if not isinstance(qo_indptr,
                          torch.Tensor) or qo_indptr.shape[0] != gens + 1:
            _skip_nonfinite_check(spec_metadata,
                                  "ragged windows do not match the batch")
            return
        # Generation request r owns rows [qo_indptr[r], qo_indptr[r + 1]);
        # rows past the last window land in the dropped slot ``gens``.
        owner = torch.searchsorted(qo_indptr[1:],
                                   torch.arange(gen_rows,
                                                device=qo_indptr.device,
                                                dtype=qo_indptr.dtype),
                                   right=True)
        gen_flags = torch.zeros(gens + 1,
                                dtype=torch.int32,
                                device=row_flags.device).index_add_(
                                    0, owner, gen_row_flags.int())[:gens] > 0
    elif gens == 0:
        if gen_rows:
            _skip_nonfinite_check(spec_metadata,
                                  "verify rows without generation requests")
            return
        gen_flags = gen_row_flags
    else:
        widths = (outputs["new_tokens"].shape[1],
                  getattr(spec_metadata, "runtime_tokens_per_gen_step", 0))
        if gen_rows not in [gens * w for w in widths if w > 0]:
            _skip_nonfinite_check(spec_metadata,
                                  "verify rows match no generation width")
            return
        gen_flags = gen_row_flags.view(gens, -1)[:, :verified_width].any(dim=1)
    outputs[NONFINITE_REQUEST_FLAGS_KEY] = (gen_flags if num_contexts == 0 else
                                            torch.cat((row_flags[:num_contexts],
                                                       gen_flags)))


def _real_draft_rows(
    spec_metadata: Optional[SpecMetadata],
    num_gens: int,
    eligible: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Select generation rows with enough drafts and any required device state.

    Without a mask, all rows qualify. An allocated mask with no generation
    rows gives an empty slice.
    """
    rows = getattr(spec_metadata, "real_draft_rows", None)
    if rows is None:
        return eligible
    rows = rows[:num_gens]
    return rows if eligible is None else rows & eligible


def _force_accept_params(
        worker: "SpecWorkerBase", runtime_draft_len: int,
        spec_metadata: Optional[SpecMetadata],
        device: torch.device) -> Optional[tuple[int, int, float]]:
    """Prime fractional draws on the verifier device before graph capture."""
    force = getattr(worker, "force_num_accepted_tokens", None)
    if not force:
        return None
    limit = runtime_draft_len + 1
    whole = int(force)
    base = min(whole + 1, limit)
    if base < limit and force != whole:
        worker._ensure_force_accept_rng_state(device)
    if (spec_metadata is not None and spec_metadata.is_cuda_graph
            and not torch.cuda.is_current_stream_capturing()):
        # Warmup must keep the natural counts and leave the counter unchanged.
        return None
    return base, limit, force - whole if base < limit else 0.0


class SpecWorkerBase(nn.Module, ABC):
    """
    Base class for speculative decoding workers.
    Provides common functionality for sampling and token handling.
    """

    # Declared by the model: a temperature verify step on the key exchange's
    # four-draws Gumbel noise bumps the seed, samples and accepts in one launch
    # (fused_accept.sample_and_strict_accept; same outputs).
    fused_sample_accept: bool = False
    # A worker that drafts during prefill declares this capability at load.
    supports_context_draft: bool = False
    # A verifier can decline a step by returning None.
    _slot_verifier: Optional[Callable[
        [torch.Tensor, torch.Tensor, SpecMetadata, torch.Tensor, torch.Tensor],
        Optional[tuple[torch.Tensor, torch.Tensor]]]] = None

    #: Whether the target logits may stay in the LM head's dtype (no fp32
    #: copy). The acceptance helpers compute in fp32 either way; a worker opts
    #: in only if its other uses of the logits are dtype-safe too.
    reads_lm_head_dtype_logits: bool = False
    # Per-worker target-installed collective; None retains the stock gather.
    _draft_logits_gather_op: Optional[Callable[[torch.Tensor],
                                               Optional[torch.Tensor]]] = None
    # Per-worker target-installed OR of the non-finite row flags across the TP group; None keeps the all-gather.
    _nonfinite_flags_op: Optional[Callable[[torch.Tensor],
                                           Optional[torch.Tensor]]] = None
    # Side stream of a non-finite check run beside the worker's passes; None checks on the main stream.
    _nonfinite_stream: Optional[torch.cuda.Stream] = None
    # Per-worker target-installed source of a step's non-finite request flags computed with its verify head
    # (enable_carried_nonfinite_flags); None checks the rows here.
    _carried_nonfinite_flags: Optional[Callable[[torch.Tensor, object, object],
                                                Optional[torch.Tensor]]] = None
    # Keep a block sampler's int32 tokens as int32 when no d2t map applies
    # (skips an int32 -> int64 -> int32 round trip); False keeps the widening.
    _block_tokens_keep_int32: bool = False

    # Whether the worker's acceptance reads the target logits of a greedy or
    # temperature-only batch only through ``_sample_tokens_for_batch``, so
    # that ``target_logits`` may hand it this rank's vocab shard instead (see
    # ``enable_vocab_parallel_argmax``). The tree workers (their verification
    # reads every tree node's logits) and DFlash / DSpark (their own
    # VocabParallelHead selection) leave it False.
    verifies_on_target_shard: ClassVar[bool] = False

    def __init__(self,
                 use_separate_draft_kv_cache: bool = False,
                 key_exchange=None):
        """``key_exchange``: the TP key exchange (``ll_exchange.TPKeyExchange``)
        that samples greedy and temperature-only tokens of vocabulary-sharded
        logits, or None (NCCL all-gather)."""
        super().__init__()
        self.key_exchange = key_exchange
        # Set by enable_vocab_parallel_argmax: greedy target tokens come from
        # this rank's vocab shard of the target logits, through the key
        # exchange, or through the NCCL pair exchange where the key exchange
        # cannot take the rows.
        self._vocab_parallel_argmax = False
        self._target_pair_exchange = None
        # Whether temperature-only batches also select their target tokens
        # from the shard (Gumbel-max in the key exchange); only workers that
        # capture the temperature-only CUDA graph variant set it.
        self._samples_sharded_temperature = False
        # Mapping of the target LM head whose shard target_logits returns:
        # its TP rank places the shard in the vocab.
        self._target_head_mapping: Optional[Mapping] = None
        # Shard paths already reported in the log (see _log_shard_path_once).
        self._logged_shard_paths: set = set()
        self.guided_decoder: Optional["CapturableGuidedDecoder"] = None
        self.force_num_accepted_tokens: float = get_force_num_accepted_tokens_float(
        )
        # One-model speculative sampling goes through flashinfer unconditionally
        # (sample_from_logits_op), so flashinfer>=0.6.4 is a hard
        # dependency here. Fail at construction with a clear error instead of
        # crashing mid-inference on the first non-greedy sampling step.
        if not IS_FLASHINFER_AVAILABLE or Version(
                flashinfer.__version__) < Version("0.6.4"):
            raise ImportError(
                "Speculative decoding requires flashinfer>=0.6.4, please install "
                "the version pinned in requirements.txt.")
        self.use_separate_draft_kv_cache = use_separate_draft_kv_cache
        # Static draft->target vocab offset map, cached once the draft model is
        # loaded (see set_draft_model). None when draft and target share a vocab.
        self._d2t: Optional[torch.Tensor] = None
        # Allocate the fixed-seed pool and device counter before graph capture.
        # Every tensor-parallel rank advances the same counter on replay.
        self._force_accept_rng_pool: Optional[torch.Tensor] = None
        self._force_accept_rng_counter: Optional[torch.Tensor] = None
        # Device step counter seeding the temperature-only target sampling
        # with the key exchange (allocated in cache_derived_state).
        self._gumbel_seed: Optional[torch.Tensor] = None
        self._auxiliary_state_handlers: list[
            AuxiliarySpeculativeStateHandler] = []
        # Fused BF16 LM head + argmax + key exchange for greedy draft steps
        # (see build_fused_draft_head); None keeps the GEMM path.
        self.fused_draft_head: Optional[BF16DraftHead] = None

    def cache_derived_state(self) -> None:
        if self.key_exchange is not None and self._gumbel_seed is None:
            self._gumbel_seed = torch.zeros(1,
                                            dtype=torch.int64,
                                            device=torch.device(
                                                "cuda",
                                                torch.cuda.current_device()))

    def post_load_weights(self) -> None:
        # The loader's default post-load walk calls post_load_weights only.
        self.cache_derived_state()

    def prepare_vocab_sharded_sampling(self, lm_head: nn.Module) -> None:
        """Set up target sampling from ``lm_head``'s vocabulary shards; called once after load.

        Collective over the tensor-parallel group: every rank calls it at the same point.
        """

    def before_verify_head(self, attn_metadata, spec_metadata) -> None:
        """Called once the target's layers have run and before its verify head: the worker may
        start work that does not depend on the head beside it."""

    def takes_vocab_sharded_target_logits(self, attn_metadata,
                                          spec_metadata) -> bool:
        """Whether this step's target logits stay this rank's LM-head columns.

        When True the model passes those columns with ``vocab_sharded_logits=True``.
        """
        return False

    def vocab_sharded_head(self, lm_head: nn.Module, spec_metadata):
        """The head that gives this rank's columns of the target logits when
        :meth:`takes_vocab_sharded_target_logits` holds: ``lm_head`` without its gather."""
        return lm_head.local_logits

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Whether greedy and temperature-only target rows are sampled from vocabulary shards;
        temperature-only steps are a CUDA graph variant (``SpecMetadata.is_all_temperature_only``)."""
        return False

    @property
    def samples_fused_target_temperature(self) -> bool:
        """Whether replicated temperature-only decode steps take a fused Gumbel-Max target head
        and should capture the ``temperature_only`` CUDA graph variant."""
        return False

    def takes_fused_target_head(self, lm_head: nn.Module, attn_metadata,
                                spec_metadata) -> bool:
        """Whether this replicated verify step computes target tokens inside a fused LM-head
        epilogue without materializing full logits."""
        return False

    def fused_target_head(self, lm_head: nn.Module, spec_metadata):
        """The callable passed to ``logits_processor.forward`` when
        :meth:`takes_fused_target_head` holds."""
        return lm_head

    def prewarm_fused_heads(
        self,
        lm_head: nn.Module,
        max_rows: int,
        max_requests: Optional[int] = None,
    ) -> int:
        """JIT-compile reachable fused target/draft head kernels up to ``max_rows`` tokens
        (and ``max_requests`` requests for per-request draft heads).

        Called at startup through :meth:`SpecDecOneEngineForCausalLM.prewarm_decode_kernels`
        so eager serving steps never compile inline while peer ranks wait in collectives.
        """
        return 0

    def register_auxiliary_state_handler(
            self, handler: AuxiliarySpeculativeStateHandler) -> None:
        """Register one model-owned state handler without re-parenting the module."""
        if not any(registered is handler
                   for registered in self._auxiliary_state_handlers):
            self._auxiliary_state_handlers.append(handler)

    def commit_auxiliary_speculative_states(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        num_contexts: int,
    ) -> None:
        """Promote registered model-side states using accepted token counts."""
        for handler in self._auxiliary_state_handlers:
            handler.commit_speculative_states(num_accepted_tokens,
                                              state_indices, num_contexts)

    def prepare_capture(self, draft_model: object,
                        spec_metadata: SpecMetadata) -> None:
        """Bind any drafter projection before the target captures this step's hidden states."""

    def prepare_managed_draft_cache(self, draft_model, spec_metadata,
                                    attn_metadata, resource_manager) -> None:
        """Runtime hook before each forward (eager, CUDA graph capture or replay) for a worker whose
        drafter keeps its context KV in the target's KV cache manager; a no-op by default."""

    def snapshot_managed_draft_history(self) -> None:
        """Runtime hook after each non-warmup forward for such a worker; a no-op by default."""

    def release_ctx_buffers(self) -> None:
        """Release worker-owned context cache arenas on terminal executor teardown; a no-op by default."""

    def _commit_accepted_base_state(self,
                                    acceptance: SpeculativeAcceptance) -> None:
        """Have the cache keep the state written for the accepted tokens."""
        manager = acceptance.attn_metadata.kv_cache_manager
        if manager is not None and acceptance.num_gens > 0:
            manager.on_speculative_acceptance(
                acceptance, SpeculativeAcceptancePhase.BASE_STATE)

    def _commit_accepted_auxiliary_state(
            self, acceptance: SpeculativeAcceptance) -> None:
        """Commit the state that registered handlers and the cache keep beside it."""
        if self._auxiliary_state_handlers:
            batch_size = acceptance.num_contexts + acceptance.num_gens
            mamba_metadata = acceptance.attn_metadata.mamba_metadata
            self.commit_auxiliary_speculative_states(
                acceptance.num_accepted_tokens,
                mamba_metadata.state_indices[:batch_size],
                acceptance.num_contexts)
        manager = acceptance.attn_metadata.kv_cache_manager
        if manager is not None:
            manager.on_speculative_acceptance(
                acceptance, SpeculativeAcceptancePhase.AUXILIARY_STATE)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "forward" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not override SpecWorkerBase.forward; "
                f"implement _forward_impl instead. SpecWorkerBase.forward "
                f"guarantees spec-dec attn-metadata cleanup when a forward "
                f"fails (https://nvbugs/6442074).")

    def target_logprobs_unsupported_reason(self) -> Optional[str]:
        """Why this worker may hand ``forward`` logits the target-logprob scorer cannot read, or None.

        Answered for the whole deploy and conservatively: a worker whose verify path can pass no logits, a
        vocabulary shard of another kind or a fused result on some steps (the form may change per step) must
        say so here, because admission cannot know which steps a request will meet.
        """
        return None

    def forward(self, *args, **kwargs):
        """Run _forward_impl with guaranteed spec-dec metadata cleanup.

        Tolerated forward failures (e.g. an OOM during the max-shape general
        warmup, or an error-budget-tolerated serving exception) must not leak
        the attn-metadata state saved by prepare_for_spec_dec: a stale save
        fails every subsequent forward at the pairing assert.
        https://nvbugs/6442074

        Every step also checks the verify rows of ``hidden_states`` for NaN
        and +-inf, and publishes per-request flags under
        ``NONFINITE_REQUEST_FLAGS_KEY``. SpecSampler fails the flagged
        requests. When the TP ranks serve the same requests, the check adds
        one all-gather per step, so every rank fails the same requests.
        The check runs on every step, even on dummy weights: a CUDA graph
        captured then keeps serving after an RLHF refit turns failing on.
        The rows are the worker's input, so a non-finite value that the LM
        head creates from finite rows is missed. So is one from a further
        norm or collapse before the head (DeepSeek-V4, Qwen4-Exp, Step3.7, ...).
        A target whose verify head already flagged the rows hands the flags
        over instead (``enable_carried_nonfinite_flags``).
        """
        attn_metadata = kwargs.get("attn_metadata")
        spec_metadata = kwargs.get("spec_metadata")
        if attn_metadata is None or spec_metadata is None:
            for a in args:
                if attn_metadata is None and isinstance(a, AttentionMetadata):
                    attn_metadata = a
                elif spec_metadata is None and isinstance(a, SpecMetadata):
                    spec_metadata = a
        # Read before the worker's passes, which may leave the field changed.
        num_contexts = (attn_metadata.num_contexts
                        if attn_metadata is not None else None)
        # Workers take (input_ids, position_ids, hidden_states, ...) when called positionally.
        hidden_states = kwargs.get("hidden_states",
                                   args[2] if len(args) > 2 else None)
        # The worker's own mapping is the group its collectives use (Helix repurposes CP as TP there).
        # Not every worker has one (SAWorker); those run on the engine's.
        mapping = getattr(self, "mapping", None) or getattr(
            attn_metadata, "mapping", None)
        carried = self._carried_flags(hidden_states, attn_metadata,
                                      spec_metadata)
        side = (self._nonfinite_side_stream(hidden_states)
                if carried is None else None)
        main = torch.cuda.current_stream() if side is not None else None
        nonfinite = None
        try:
            if side is not None:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    nonfinite = _nonfinite_row_flags(hidden_states,
                                                     attn_metadata,
                                                     spec_metadata,
                                                     mapping,
                                                     self._nonfinite_flags_op,
                                                     stock_gather=False)
                if nonfinite is None:
                    # A skipped step, or flags the exchange declines: the stock all-gather keeps the main stream.
                    main.wait_stream(side)
                    side = None
            if side is None and carried is None:
                nonfinite = _nonfinite_row_flags(hidden_states, attn_metadata,
                                                 spec_metadata, mapping,
                                                 self._nonfinite_flags_op)
            try:
                outputs = self._forward_impl(*args, **kwargs)
            finally:
                self._ensure_spec_dec_state_restored(attn_metadata,
                                                     spec_metadata)
            if (spec_metadata is not None
                    and spec_metadata.sharded_target_logits
                    and isinstance(outputs, dict)):
                # The engine gathers the step's shard target_logits for any logits post-processor.
                outputs['logits_vocab_shard'] = True
            if isinstance(outputs, dict):
                logits = kwargs.get("logits")
                gathered = outputs.get("logits")
                if (isinstance(gathered, torch.Tensor)
                        and not isinstance(logits, torch.Tensor)
                        and not outputs.get("logits_vocab_shard")):
                    # The worker already gathered the shards: score those dense logits, no second all-gather.
                    logits = gathered
                publish_target_logprobs(outputs, logits, spec_metadata,
                                        num_contexts)
                if carried is not None:
                    outputs[NONFINITE_REQUEST_FLAGS_KEY] = carried
                elif nonfinite is not None:
                    with (torch.cuda.stream(side)
                          if side is not None else nullcontext()):
                        _publish_nonfinite_request_flags(
                            outputs, nonfinite, spec_metadata, num_contexts,
                            self._verified_rows_per_request(spec_metadata))
                    flags = outputs.get(NONFINITE_REQUEST_FLAGS_KEY)
                    if side is not None and flags is not None:
                        # Made on the side stream, read on the main one by SpecSampler's copy.
                        flags.record_stream(main)
        finally:
            if side is not None:
                # The flags, and the side stream's reads of hidden_states, precede the step's later work.
                main.wait_stream(side)
        return outputs

    def _carried_flags(self, hidden_states: object, attn_metadata: object,
                       spec_metadata: object) -> Optional[torch.Tensor]:
        """The step's request flags from the target's verify head (``enable_carried_nonfinite_flags``), or None."""
        source = self._carried_nonfinite_flags
        if (source is None or not isinstance(hidden_states, torch.Tensor)
                or attn_metadata is None or spec_metadata is None):
            return None
        return source(hidden_states, attn_metadata, spec_metadata)

    def _nonfinite_side_stream(
            self, hidden_states: object) -> Optional[torch.cuda.Stream]:
        """The side stream of a check enabled beside the worker's passes
        (``enable_nonfinite_flags_op``), for rows on its device; else None."""
        side = self._nonfinite_stream
        if (side is None or not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device != side.device):
            return None
        return side

    def _verified_rows_per_request(self,
                                   spec_metadata: object) -> Optional[int]:
        """How many leading rows of each generation request's window the verifier reads; None: all."""
        return None

    @abstractmethod
    def _forward_impl(self, *args, **kwargs):
        """Worker-specific forward logic, called by SpecWorkerBase.forward."""

    def target_logits(self, hidden_states: torch.Tensor, lm_head,
                      logits_processor, attn_metadata, spec_metadata,
                      draft_model) -> torch.Tensor:
        """The target logits of the gathered rows ``hidden_states``, which
        the model hands to ``forward`` as ``logits``: fp32 [rows, vocab].

        A worker whose acceptance reads another layout overrides this. If its
        ``forward`` then returns this TP rank's vocabulary shard as
        ``"logits"``, it also returns ``"logits_vocab_shard": True``, and the
        engine gathers the logits (on every TP rank together, so not under
        attention DP) before any logits post-processor sees them; the
        post-processors get a read-only view, since the acceptance already
        ran inside ``forward``. Such a worker applies a guided decoder's
        bitmask to its shard at the shard's column offset, or rejects guided
        decoding.

        Where :meth:`_selects_target_from_shard` allows it, this is instead
        this rank's vocabulary shard ([rows, V / tp] in the LM head's output
        dtype) and ``spec_metadata.sharded_target_logits`` is set: the target
        tokens then come from a cross-rank argmax (:meth:`_sharded_argmax`)
        without the all-gather and the fp32 cast, and ``forward`` marks the
        returned logits as the shard.
        """
        if (spec_metadata is None or not self.verifies_on_target_shard
                or not (self._vocab_parallel_argmax
                        or self._samples_sharded_temperature)):
            # A worker without a shard path never marks the metadata.
            return logits_processor.forward(hidden_states, lm_head,
                                            attn_metadata, True)
        spec_metadata.sharded_target_logits = False
        if self._selects_target_from_shard(hidden_states.shape[0], lm_head,
                                           logits_processor, spec_metadata):
            spec_metadata.sharded_target_logits = True
            rows = hidden_states.shape[0]
            self._log_shard_path_once(
                ("target", spec_metadata.is_all_greedy_sample,
                 key_exchange_takes(self.key_exchange, rows)), lambda:
                (f"target tokens of "
                 f"{'greedy' if spec_metadata.is_all_greedy_sample else 'temperature-only'}"
                 " batches selected vocab-parallel from the LM head "
                 f"shard (tp={lm_head.mapping.tp_size}, "
                 f"exchange={self._shard_exchange_name(rows)})"))
            return lm_head(hidden_states, gather_output=False)
        return logits_processor.forward(hidden_states, lm_head, attn_metadata,
                                        True)

    def enable_vocab_parallel_argmax(self, lm_head, key_exchange) -> bool:
        """Select the greedy target tokens of this worker from the vocab
        shard of ``lm_head`` (and greedy draft tokens of a vocab-sharded draft
        head through ``key_exchange``) instead of the gathered logits. With a
        key exchange and ``TLLM_SPEC_VOCAB_PARALLEL_TEMPERATURE=1`` (opt-in),
        the target tokens of temperature-only batches are drawn on the shard
        too (Gumbel-max in the exchange, see
        :meth:`_sample_sharded_temperature`), unless the acceptance reads more
        than the selected target tokens.

        Collective over the TP group: every rank calls it at construction,
        with the same arguments. ``key_exchange`` is the TP group's
        ``ll_exchange.TPKeyExchange`` or None (its setup agrees on failure
        across the group); the NCCL pair exchange takes the greedy rows it
        cannot. Returns whether the worker takes the path; it does not for a
        worker whose acceptance reads the logits otherwise
        (``verifies_on_target_shard``) or a head that is not vocab-sharded.
        """
        if not (self.verifies_on_target_shard
                and is_vocab_sharded_lm_head(lm_head)):
            return False
        if self.key_exchange is None:
            self.key_exchange = key_exchange
        self._target_head_mapping = lm_head.mapping
        # The pairs carry vocab ids as float32 and must sum exactly. NCCL is
        # exact and takes the same path on every rank; the AUTO strategy may
        # pick a one-shot kernel per rank.
        self._target_pair_exchange = tp_pair_exchange(lm_head.mapping,
                                                      AllReduceStrategy.NCCL)
        self._vocab_parallel_argmax = True
        if (self.key_exchange is not None
                and vocab_parallel_temperature_enabled()
                and self._verifies_target_by_argmax()):
            self._samples_sharded_temperature = True
        logger.info(
            f"{type(self).__name__}: vocab-parallel greedy argmax enabled "
            f"(tp={lm_head.mapping.tp_size}, shard={lm_head.out_features}, "
            f"key exchange="
            f"{'none' if self.key_exchange is None else self.key_exchange.transport}, "
            f"temperature-only sampling on the shard="
            f"{self._samples_sharded_temperature})")
        return True

    @property
    def samples_sharded_temperature(self) -> bool:
        """Whether temperature-only batches may draw their target tokens on
        the vocab shard, so the engine captures the temperature-only CUDA
        graph variant (``SpecMetadata.temperature_only_graphs``). Identical
        on every TP rank."""
        return self._samples_sharded_temperature

    def _shard_selection_allowed(self, spec_metadata) -> bool:
        """Whether this batch's sampling lets the target tokens come from the
        vocab shard: greedy batches, and temperature-only batches where the
        worker draws them by Gumbel-max in the key exchange. Host-side flags
        that every TP rank shares; ``is_all_greedy_sample`` and
        ``temperature_only`` are CUDA graph key bits, so a captured graph
        keeps the decision it was captured with."""
        if spec_metadata.is_all_greedy_sample:
            # A worker that samples temperature-only batches on the shard
            # takes greedy ones there too.
            return (self._vocab_parallel_argmax
                    or self._samples_sharded_temperature)
        return (self._samples_sharded_temperature
                and spec_metadata.temperature_only)

    def _verifies_target_by_argmax(self) -> bool:
        """Whether the configured acceptance compares draft tokens with the
        target's selected tokens only (strict acceptance). Workers with
        acceptance modes that read the target distribution (e.g. relaxed
        acceptance's top-k) override this."""
        return True

    def _selects_target_from_shard(self, rows: int, lm_head, logits_processor,
                                   spec_metadata) -> bool:
        """Whether ``target_logits`` returns this rank's vocab shard for this
        step. Every input is host-side and identical on all TP ranks (same
        batch, same configuration), so the ranks agree on the path and on the
        exchange collective that follows."""
        if not (self._vocab_parallel_argmax
                or self._samples_sharded_temperature):
            return False
        if not self._shard_selection_allowed(spec_metadata):
            return False
        # Penalties and guided decoding rewrite the full-vocab logits.
        if spec_metadata.enable_penalty or self.guided_decoder is not None:
            return False
        if not self._verifies_target_by_argmax():
            return False
        # A custom logits processor transforms the head output; only the plain
        # one makes the shard of lm_head(hidden_states) the target logits.
        if (type(logits_processor) is not LogitsProcessor
                or not is_vocab_sharded_lm_head(lm_head)):
            return False
        if key_exchange_takes(self.key_exchange, rows):
            return True
        # The Gumbel-max draw runs in the key exchange only.
        return (spec_metadata.is_all_greedy_sample and rows >= 1
                and self._target_pair_exchange is not None)

    def _log_shard_path_once(self, key: tuple, message) -> None:
        """Log ``message()`` the first time this worker takes the shard path
        ``key``; later steps cost one set lookup and format nothing."""
        if key not in self._logged_shard_paths:
            self._logged_shard_paths.add(key)
            logger.info(f"{type(self).__name__}: {message()}")

    def _shard_exchange_name(self, rows: int) -> str:
        if key_exchange_takes(self.key_exchange, rows):
            return f"key exchange ({self.key_exchange.transport})"
        return "NCCL pair exchange"

    def _sharded_argmax(self, logits: torch.Tensor) -> torch.Tensor:
        """Global greedy tokens (int32) of this rank's vocab shard ``logits``
        [rows, V / tp] of the target LM head (see
        ``vocab_parallel.sharded_greedy_argmax``)."""
        return sharded_greedy_argmax(logits,
                                     self._target_head_mapping.tp_rank *
                                     logits.shape[-1],
                                     self.key_exchange,
                                     self._target_pair_exchange,
                                     channel=1)

    def _fused_draft_lm_head(self, draft_model) -> Optional[nn.Module]:
        """The vocab-sharded LM head whose greedy draft tokens the fused draft
        head may produce in this worker's draft loop, or None. Workers whose
        draft loop calls :meth:`_fused_draft_head_for` override this."""
        del draft_model
        return None

    def build_fused_draft_head(self, draft_model) -> None:
        """(Re)build :attr:`fused_draft_head` from the current weights of the
        draft LM head (``trtllm::lm_head_argmax``: the shard GEMV, argmax and
        key exchange in one launch, no draft logits), where the vocab-parallel
        greedy argmax is enabled and the worker's draft head allows it.

        Every TP rank reaches the same decision (configuration and device
        type); the head reuses the key exchange's peer buffers.

        A head built for the same LM head is kept: it reads the weights at
        every call, and captured CUDA graphs hold its scratch (whose CTA
        counter each launch leaves at zero), which must outlive a refit."""
        lm_head = None
        if self._vocab_parallel_argmax and draft_model is not None:
            lm_head = self._fused_draft_lm_head(draft_model)
        head = self.fused_draft_head
        if head is not None and lm_head is not None and head.serves(lm_head):
            return
        self.fused_draft_head = None
        if lm_head is not None and is_vocab_sharded_lm_head(lm_head):
            self.fused_draft_head = build_bf16_draft_head(
                lm_head, self.key_exchange)

    def _fused_draft_head_for(self, rows: int,
                              spec_metadata) -> Optional[BF16DraftHead]:
        """The fused draft head when this draft step can take it: argmax
        draft tokens (no advanced draft sampling), no guided decoding (it
        masks the full draft logits) and at most the kernel's rows. Host-side
        and identical on every TP rank."""
        head = self.fused_draft_head
        if (head is None or spec_metadata.wants_advanced_draft_sampling
                or self.guided_decoder is not None or not head.supports(rows)):
            return None
        logger.info_once(
            f"{type(self).__name__}: greedy draft tokens from the fused BF16 "
            f"draft head (lm_head_argmax, up to {head.max_rows} rows)",
            key=("spec_fused_draft_head", type(self).__name__))
        return head

    def _fused_draft_tokens(self,
                            head: BF16DraftHead,
                            hidden_states: torch.Tensor,
                            out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Greedy draft tokens (int32, target vocab) of ``hidden_states``
        ``[rows, hidden]`` from the fused head, d2t applied; into ``out`` when
        given."""
        if self._d2t is None:
            return head.sample(hidden_states, out=out)
        tokens = head.sample(hidden_states)
        tokens = (self._d2t[tokens] + tokens).to(torch.int32)
        if out is None:
            return tokens
        out.copy_(tokens)
        return out

    def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
        """Restore attn-metadata spec-dec state if a failure skipped it.

        No-op on the success path: workers restore at their preferred point
        and this sees no saved state. Subclasses with extra transient state
        (e.g. the deferred kv_lens rewind in PARD/DFlash) extend this.
        """
        if attn_metadata is not None and attn_metadata.has_spec_dec_saved_state:
            logger.warning(
                "Spec-dec worker forward failed between prepare_for_spec_dec "
                "and restore_from_spec_dec; restoring attn metadata state.")
            self._restore_attn_metadata_from_spec_dec(attn_metadata)

    @property
    @abstractmethod
    def max_draft_len(self) -> int:
        """
        Returns the maximum draft length for this worker.
        Subclasses should override this property.
        """

    def skip_forward(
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
        """Skip spec dec for non-last rank (PP). Returns placeholder outputs.

        ``resource_manager`` is accepted but unused; it appears in the
        ``forward()`` signature of one-model workers (Eagle3 / MTP-Eagle) and
        the caller in ``modeling_speculative.py`` forwards it unconditionally,
        so the skip path must accept it as well.
        """
        batch_size = attn_metadata.num_seqs
        accepted_tokens = torch.empty((batch_size, (self.max_draft_len + 1)),
                                      dtype=torch.int,
                                      device=logits.device)
        num_accepted_tokens = torch.ones(batch_size,
                                         dtype=torch.int,
                                         device=logits.device)
        next_draft_tokens = torch.empty((batch_size, self.max_draft_len),
                                        dtype=torch.int,
                                        device=logits.device)
        next_new_tokens = torch.empty((batch_size, (self.max_draft_len + 1)),
                                      dtype=torch.int,
                                      device=logits.device)
        return {
            'logits': logits,
            'new_tokens': accepted_tokens,
            'new_tokens_lens': num_accepted_tokens,
            'next_draft_tokens': next_draft_tokens,
            'next_new_tokens': next_new_tokens
        }

    def skip_drafting(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        """
        Used when speculation is disabled for dynamic draft length (e.g., large batch size).
        """
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts

        self._execute_guided_decoder_if_present(logits)

        # The requests' logits edits, as _accept_draft_tokens applies them: one row per
        # request and no drafts ahead of it. The step's ``logits`` output stays the
        # model's own scores.
        edits_logits = getattr(spec_metadata, "enable_penalty", False) is True
        sampled_logits = logits
        if edits_logits and isinstance(logits, torch.Tensor):
            sampled_logits = self._edit_target_logits(
                logits.unsqueeze(0) if logits.dim() == 1 else logits,
                torch.empty((batch_size - num_contexts, 0),
                            dtype=torch.int,
                            device=logits.device), num_contexts, batch_size,
                spec_metadata)

        if _watermark_active(spec_metadata):
            target_tokens, watermark_plans = self._sample_tokens_and_watermark_plans(
                sampled_logits, spec_metadata, num_contexts, batch_size)
        else:
            watermark_plans = None
            target_tokens = self._sample_tokens_for_batch(
                sampled_logits, spec_metadata, num_contexts, batch_size)

        accepted_tokens = torch.empty((batch_size, 1),
                                      dtype=torch.int,
                                      device=logits.device)
        accepted_tokens[:, 0] = target_tokens

        num_accepted_tokens = torch.ones(batch_size,
                                         dtype=torch.int,
                                         device=logits.device)
        if edits_logits:
            self._commit_accepted_tokens((accepted_tokens, num_accepted_tokens),
                                         batch_size, spec_metadata)
        if watermark_plans is not None:
            self._commit_watermark(spec_metadata,
                                   watermark_plans,
                                   accepted_tokens,
                                   num_accepted_tokens,
                                   num_contexts,
                                   batch_size,
                                   has_drafts=False)

        manager = attn_metadata.kv_cache_manager
        if (batch_size > num_contexts and manager is not None
                and manager.commits_every_generation_step):
            self._commit_accepted_base_state(
                SpeculativeAcceptance(attn_metadata=attn_metadata,
                                      num_accepted_tokens=num_accepted_tokens,
                                      num_contexts=num_contexts,
                                      num_gens=batch_size - num_contexts))

        next_draft_tokens = torch.zeros((batch_size, 0),
                                        dtype=torch.int,
                                        device=logits.device)

        next_new_tokens = torch.empty((batch_size, 1),
                                      dtype=torch.int,
                                      device=logits.device)
        next_new_tokens[:, 0] = target_tokens

        return {
            'logits': logits,
            'new_tokens': accepted_tokens,
            'new_tokens_lens': num_accepted_tokens,
            'next_draft_tokens': next_draft_tokens,
            'next_new_tokens': next_new_tokens
        }

    def set_guided_decoder(self,
                           guided_decoder: "CapturableGuidedDecoder") -> bool:
        self.guided_decoder = guided_decoder
        return True

    def set_draft_model(self, draft_model) -> None:
        """Cache the static draft->target vocab offset map (``d2t``) once the
        draft model is loaded. ``d2t`` is a model-static parameter present only
        when the draft and target vocabularies differ; stays None otherwise.
        """
        self._d2t = getattr(getattr(draft_model, "model", None), "d2t", None)

    def set_target_model(self, target_model: nn.Module) -> None:
        """Called at construction with the target model that owns this worker.

        Workers that select target tokens from a vocab-sharded head override
        this and decide after loading; see :attr:`target_vocab_parallel_head`.
        """
        del target_model

    @property
    def target_vocab_parallel_head(self) -> Optional[VocabParallelHead]:
        """The head whose vocab-shard logits this worker's
        :meth:`target_logits` returns, as :class:`VocabShardedLogits`, in
        place of the gathered target logits. None to receive gathered logits."""
        return None

    def _prepare_attn_metadata_for_spec_dec(self, attn_metadata):
        """
        Prepare attention metadata before speculative decoding draft token generation.
        Saves current state for later restoration.
        """
        attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda")

    def _restore_attn_metadata_from_spec_dec(self, attn_metadata):
        """
        Restore attention metadata after speculative decoding draft token generation.
        """
        attn_metadata.restore_from_spec_dec()
        attn_metadata.on_update()

    def _ensure_force_accept_rng_state(self, device: torch.device) -> None:
        """Use the same seed on every rank. Keep the counter mutable across replays."""
        if self._force_accept_rng_pool is not None:
            return
        with torch.inference_mode(False):
            cpu_gen = torch.Generator(device="cpu")
            cpu_gen.manual_seed(_FORCE_ACCEPT_RNG_SEED)
            pool = torch.rand(_FORCE_ACCEPT_RNG_POOL_SIZE,
                              dtype=torch.float32,
                              device="cpu",
                              generator=cpu_gen).to(device=device)
            counter = torch.zeros(1, dtype=torch.int64, device=device)
        self._force_accept_rng_pool, self._force_accept_rng_counter = pool, counter

    def _apply_force_accepted_tokens(
            self,
            num_accepted_tokens: torch.Tensor,
            num_contexts: int,
            runtime_draft_len: int,
            spec_metadata: Optional[SpecMetadata] = None,
            tree_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply the configured synthetic acceptance count to eligible rows.

        A row keeps its natural count after parallel prefill, a short handoff,
        or an increase in draft width. Dynamic trees also require a valid tree.
        The host width cannot detect a suffix match that fails on the device.

        Fractional forcing draws for every generation row. The mask never shifts
        another row's draw. The fixed seed and device counter keep tensor-parallel
        ranks in sync across graph replays.

        Args:
            num_accepted_tokens: Tensor of shape [batch_size] with current
                accepted counts (target token + accepted draft tokens).
            num_contexts: Number of context (prefill) requests in the batch.
            runtime_draft_len: The draft length for the current iteration.
            spec_metadata: The row mask excludes placeholders. During eager
                graph warmup, dummy requests have no KV or draft buffers for
                additional tokens. Skip forcing for that batch.
            tree_valid: Optional per-generation validity from the tree slots.

        Returns:
            Modified num_accepted_tokens tensor.
        """
        params = _force_accept_params(self, runtime_draft_len, spec_metadata,
                                      num_accepted_tokens.device)
        if params is None:
            return num_accepted_tokens
        base_total, max_total, frac_part = params
        if frac_part > 0.0:
            # ``num_gens`` is fixed at CUDA-graph capture time (graphs are
            # captured for a specific batch shape with ``num_contexts``
            # typically 0), so all of the ops below have static shapes.
            num_gens = num_accepted_tokens.shape[0] - num_contexts

            # In-place counter bump is captured by the graph and replayed on
            # every iteration, so each replay yields fresh draws from the
            # pool. All TP ranks bump in lock-step → identical indices.
            self._force_accept_rng_counter += 1

            slot_ids = torch.arange(num_gens,
                                    device=num_accepted_tokens.device,
                                    dtype=torch.int64)
            # Hash (counter, slot) → pool index. ``& (pool_size - 1)`` is a
            # cheap power-of-two modulo. The two stride primes are coprime
            # to ``pool_size`` so consecutive calls and consecutive slots
            # land on decorrelated pool entries.
            indices = (self._force_accept_rng_counter *
                       _FORCE_ACCEPT_RNG_COUNTER_STRIDE +
                       slot_ids * _FORCE_ACCEPT_RNG_SLOT_STRIDE) & (
                           _FORCE_ACCEPT_RNG_POOL_SIZE - 1)
            rand = self._force_accept_rng_pool[indices]
            extra = (rand < frac_part).to(num_accepted_tokens.dtype)
            # ``base_total + extra`` is at most ``int_part + 2``; clamp so we
            # never exceed the available draft slots.
            force_total_tokens = (base_total + extra).clamp_(max=max_total)
        else:
            force_total_tokens = base_total

        real_rows = _real_draft_rows(
            spec_metadata, num_accepted_tokens.shape[0] - num_contexts,
            tree_valid)
        if real_rows is None:
            num_accepted_tokens[num_contexts:] = force_total_tokens
        else:
            # Static shapes: one in-place select, not a filtered write.
            gen = num_accepted_tokens[num_contexts:]
            if isinstance(force_total_tokens, torch.Tensor):
                torch.where(real_rows, force_total_tokens, gen, out=gen)
            else:
                gen.masked_fill_(real_rows, force_total_tokens)
        return num_accepted_tokens

    def _fused_force_params(self, runtime_draft_len: int,
                            spec_metadata: Optional[SpecMetadata],
                            device: torch.device) -> Optional[tuple]:
        """Pack the forced count and RNG state for fused acceptance."""
        params = _force_accept_params(self, runtime_draft_len, spec_metadata,
                                      device)
        if params is None:
            return None
        base_total, max_total, frac_part = params
        if frac_part > 0.0:
            return (base_total, max_total, frac_part,
                    self._force_accept_rng_pool, self._force_accept_rng_counter,
                    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                    _FORCE_ACCEPT_RNG_SLOT_STRIDE, _FORCE_ACCEPT_RNG_POOL_SIZE)
        return (base_total, max_total, 0.0, None, None,
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE, _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE)

    def _sample_and_accept_in_one_launch(
            self, logits: torch.Tensor, draft_tokens: torch.Tensor,
            num_contexts: int, batch_size: int,
            spec_metadata: "SpecMetadata") -> Optional[tuple]:
        """The sharded temperature sample (``_sample_sharded_temperature``)
        and the strict acceptance below as one launch, or None where the
        launches below run: another sampling mode, a ragged verify, the eager
        warmup of a forced run, a shape the launch does not take, watermarking."""
        if (spec_metadata is None or spec_metadata.is_ragged_verify
                or _watermark_active(spec_metadata)
                or not isinstance(logits, torch.Tensor)
                or spec_metadata.is_all_greedy_sample
                or not spec_metadata.sharded_target_logits
                or self.key_exchange is None or self._gumbel_seed is None
                or draft_tokens.shape[-1] > MAX_DRAFT_LEN):
            return None
        force = self._fused_force_params(draft_tokens.shape[-1], spec_metadata,
                                         logits.device)
        if force is None and getattr(self, "force_num_accepted_tokens", None):
            return None
        real_rows = _real_draft_rows(spec_metadata, batch_size - num_contexts)
        from ..pyexecutor.sampler.ops.vanilla import \
            GREEDY_TEMPERATURE_THRESHOLD
        return sample_and_strict_accept(
            self.key_exchange,
            logits,
            self._target_head_mapping.tp_rank * logits.shape[-1],
            spec_metadata.temperatures[:logits.shape[0]],
            self._gumbel_seed,
            GREEDY_TEMPERATURE_THRESHOLD,
            draft_tokens,
            num_contexts,
            batch_size,
            force,
            channel=1,
            real_draft_rows=real_rows)

    def _sample_and_accept_draft_tokens_base(
        self,
        logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        spec_metadata,
    ):
        """
        Base implementation for sampling and accepting draft tokens.
        Uses strict acceptance (token equality with cumulative product).

        This is the common logic shared between Eagle3 and MTP (when relaxed
        acceptance is disabled).

        Args:
            logits: [num_tokens, vocab_size] - Target model logits, or their
                vocab shard as ``VocabShardedLogits``
            draft_tokens: [num_gens, runtime_draft_len] - Previously predicted draft tokens
            num_contexts: Number of context requests
            batch_size: Total number of requests
            spec_metadata: Speculative decoding metadata

        Returns:
            accepted_tokens: [batch_size, runtime_draft_len + 1] - Accepted tokens (padded)
            num_accepted_tokens: [batch_size] - Number of accepted tokens per request
        """
        # Derive draft length from the actual draft_tokens shape rather than
        # spec_metadata.runtime_draft_len, because callers may slice a wider
        # runtime token layout down to the K draft tokens used for acceptance.
        runtime_draft_len = draft_tokens.shape[-1]

        if isinstance(logits, torch.Tensor) and logits.dim() == 1:
            logits = logits.unsqueeze(0)

        if self.fused_sample_accept:
            fused = self._sample_and_accept_in_one_launch(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata)
            if fused is not None:
                return fused

        # Sample tokens using per-request sampling parameters
        if _watermark_active(spec_metadata):
            target_tokens, watermark_plans = self._sample_tokens_and_watermark_plans(
                logits, spec_metadata, num_contexts, batch_size, draft_tokens)
        else:
            watermark_plans = None
            target_tokens = self._sample_tokens_for_batch(
                logits, spec_metadata, num_contexts, batch_size)

        if spec_metadata is None or not spec_metadata.is_ragged_verify:
            force = self._fused_force_params(runtime_draft_len, spec_metadata,
                                             target_tokens.device)
            if force is not None and runtime_draft_len <= MAX_DRAFT_LEN:
                # Forced acceptance in the acceptance launch (same draws as
                # _apply_force_accepted_tokens).
                accepted_tokens, num_accepted_tokens = fused_strict_accept(
                    target_tokens,
                    draft_tokens,
                    num_contexts,
                    batch_size,
                    force,
                    real_draft_rows=_real_draft_rows(spec_metadata,
                                                     batch_size - num_contexts))
                if watermark_plans is not None:
                    self._commit_watermark(spec_metadata,
                                           watermark_plans,
                                           accepted_tokens,
                                           num_accepted_tokens,
                                           num_contexts,
                                           batch_size,
                                           has_drafts=True)
                return accepted_tokens, num_accepted_tokens
            # Context requests accept the sampled token only; generation
            # requests count the leading draft tokens equal to the target's.
            accepted_tokens, num_accepted_tokens = strict_accept(
                target_tokens, draft_tokens, num_contexts, batch_size)
            num_accepted_tokens = self._apply_force_accepted_tokens(
                num_accepted_tokens,
                num_contexts,
                runtime_draft_len,
                spec_metadata=spec_metadata)
            if watermark_plans is not None:
                self._commit_watermark(spec_metadata,
                                       watermark_plans,
                                       accepted_tokens,
                                       num_accepted_tokens,
                                       num_contexts,
                                       batch_size,
                                       has_drafts=True)
            return accepted_tokens, num_accepted_tokens

        accepted_tokens = torch.empty((batch_size, runtime_draft_len + 1),
                                      dtype=torch.int,
                                      device=logits.device)
        num_accepted_tokens = torch.ones(batch_size,
                                         dtype=torch.int,
                                         device=logits.device)

        # Context requests: only accept the sampled token (no draft tokens yet)
        accepted_tokens[:num_contexts, 0] = target_tokens[:num_contexts]

        # Generation requests: verify the ragged draft windows
        from .ragged_helpers import (count_accepted_ragged,
                                     scatter_ragged_to_padded)
        verify_lens = spec_metadata.verify_lens
        total = spec_metadata.total_verify_tokens
        qo_indptr = spec_metadata.qo_indptr
        if verify_lens is None or total is None or qo_indptr is None:
            raise RuntimeError("ragged verification metadata is incomplete")
        gen_target_tokens = scatter_ragged_to_padded(
            target_tokens[num_contexts:num_contexts + total],
            verify_lens=verify_lens,
            qo_indptr=qo_indptr,
            max_len=runtime_draft_len + 1)
        # verify_lens counts tokens (bonus position included), so a
        # request drafted verify_lens - 1 positions. Masking past that is
        # what stops a stale padded slot from comparing equal and crediting
        # an acceptance the target never made.
        num_accepted_tokens[num_contexts:] += count_accepted_ragged(
            draft_tokens=draft_tokens,
            target_tokens=gen_target_tokens[:, :runtime_draft_len],
            verify_lens=verify_lens - 1)
        accepted_tokens[num_contexts:, :runtime_draft_len +
                        1] = gen_target_tokens

        # Apply force override if set
        num_accepted_tokens = self._apply_force_accepted_tokens(
            num_accepted_tokens,
            num_contexts,
            runtime_draft_len,
            spec_metadata=spec_metadata)

        # The synthetic-acceptance override caps at the batch-wide
        # runtime_draft_len; under ragged a request may have verified
        # fewer positions, and accepting past its window would commit
        # tokens the target never produced.
        num_accepted_tokens[num_contexts:] = torch.minimum(
            num_accepted_tokens[num_contexts:],
            spec_metadata.verify_lens.to(num_accepted_tokens.dtype))
        return accepted_tokens, num_accepted_tokens

    def _edit_target_logits(self, logits: torch.Tensor,
                            draft_tokens: torch.Tensor, num_contexts: int,
                            batch_size: int,
                            spec_metadata: SpecMetadata) -> torch.Tensor:
        """Return the target logits acceptance should read, with the requests' logits
        edits applied.

        The edits are each request's embedding bias, the occurrence penalties and its
        bad words, in the order ``TorchSampler`` applies them. No-op unless the deploy
        enabled them (``enable_penalty``). ``logits`` must already be in the normalized
        layout after ``_reshape_logits_for_accept``: one row per context plus
        either ``draft_len + 1`` rows per generation request (uniform) or each
        request's packed ``verify_lens`` rows (ragged). This is also what makes
        PARD's wider raw layout fit the same mapping.

        Returns the logits acceptance should read: an edited copy when the
        edits apply, otherwise the caller's tensor unchanged.
        """
        if not getattr(spec_metadata, "enable_penalty", False):
            return logits
        # NB: deliberately NOT gated on batch_uses_penalty. Decode steps replay a
        # captured CUDA graph, so a host-side skip decided at capture time would be
        # baked in permanently -- and capture happens during warmup, when no real
        # request is resident and the flag is False. The pass must always be
        # captured; whether it changes anything is decided on device by the per-slot
        # state (``penalty_active``, the bias and ban tables), which the replayed
        # kernels re-read every step.
        draft_len = draft_tokens.shape[1] if draft_tokens.dim() > 1 else 0
        mapping = penalty_ops.build_row_mapping(spec_metadata,
                                                num_contexts,
                                                batch_size,
                                                draft_len,
                                                draft_tokens,
                                                logits.device,
                                                num_logit_rows=logits.shape[0])
        if mapping is None:
            return logits
        row_slots, intra_tokens, intra_valid = mapping
        if row_slots.numel() != logits.shape[0]:
            # The caller's row layout is not the one this mapping describes (tree
            # modes); editing against it would charge the wrong request.
            return logits
        edit_state = getattr(spec_metadata, "logit_edit_state", None)
        if edit_state is not None and logits.size(-1) != edit_state.vocab_size:
            # The token tables are sized by the model config's vocabulary.
            # Admission accepts embedding_bias and bad_words on this deploy, so
            # decoding without them here would drop them silently.
            raise ValueError(
                f"The target logits have {logits.size(-1)} columns, but "
                "'enable_penalty: true' sized the embedding_bias and bad_words "
                f"tables for a vocabulary of {edit_state.vocab_size} tokens "
                "(the model config's vocab_size). Disable enable_penalty in "
                "the speculative decoding config for this model.")
        # Copy first: the edits rewrite in place, and the caller keeps this
        # tensor as the step's reported logits. Editing it directly would feed
        # the edited scores back to logprobs and to the next step's consumers.
        # fp32 whatever the logits' dtype.
        edited = logits.to(torch.float32, copy=True)
        if edit_state is not None:
            logit_edits.apply_embedding_bias(edited, edit_state, row_slots)
        penalty_ops.apply_penalties(edited, spec_metadata, row_slots,
                                    intra_tokens, intra_valid)
        if edit_state is not None:
            logit_edits.apply_bad_words(edited, edit_state, row_slots,
                                        intra_tokens, intra_valid)
        return self._shift_edited_logits(edited, edit_state, row_slots)

    @staticmethod
    def _shift_edited_logits(
        edited: torch.Tensor,
        edit_state: Optional[logit_edits.LogitEditState],
        row_slots: torch.Tensor,
    ) -> torch.Tensor:
        # The samplers divide by the temperature before normalizing. Below 1, that
        # overflows a logit near float32 max to inf, and the softmax turns NaN. So rows
        # sampled below 1, greedy ones included, are shifted by their maximum. The shift
        # changes no argmax and leaves every logit at or below zero. It changes no
        # softmax either. A logit more than float32 max below the maximum becomes -inf,
        # but its probability at such a temperature is already zero. Dividing a finite
        # float32 by 1 or more cannot overflow, so those rows stay as they are. A row
        # with no finite maximum (every token banned) is left as it is. Without the edit
        # tables (no vocabulary size), every other row is shifted.
        row_max = edited.amax(dim=-1, keepdim=True)
        shift = torch.isfinite(row_max)
        if edit_state is not None:
            shift &= edit_state.shift_rows[row_slots]
        edited -= torch.where(shift, row_max, 0.0)
        return edited

    def _accept_draft_tokens(self, logits, draft_tokens, num_contexts,
                             batch_size, spec_metadata):
        """
        Accept draft tokens with optional rejection sampling support.

        Mixed batches (num_contexts > 0) are supported: context rows take the
        first sampled target token via the base logic, and rejection sampling
        runs on the gen subset. Draft probs for the gen subset are gathered
        from the slot-indexed buffer by `py_seq_slot`.

        The requests' logits edits (embedding bias, occurrence penalties, bad words)
        are applied to the target logits first, so both the strict and the rejection
        branch verify against the edited distribution.
        They are applied to a copy: the caller keeps a reference to this tensor and
        returns it as the step's ``logits`` output (Eagle3's ``raw_logits``), which
        feeds logprobs and other consumers that must see the model's own scores.
        The draft distribution is deliberately left unedited: rejection sampling
        stays unbiased either way (it only requires draft_probs to match how the
        draft tokens were actually drawn), so this costs acceptance rate rather
        than correctness. A draft token the edits ban has target probability zero
        and is never accepted.
        """
        raw_logits = logits
        logits = self._edit_target_logits(logits, draft_tokens, num_contexts,
                                          batch_size, spec_metadata)
        num_gens = batch_size - num_contexts
        if num_gens > 0 and self._can_use_rejection_sampling(spec_metadata):
            draft_len = draft_tokens.shape[1]
            stored_vocab = (spec_metadata.draft_probs_last_dim
                            if spec_metadata.draft_probs_last_dim > 0 else
                            spec_metadata.draft_probs_vocab_size)
            # Fail closed: run the rejection kernel only when every buffer is
            # present and correctly shaped; otherwise fall back to strict
            # acceptance.
            if self._rejection_buffers_valid(draft_tokens, draft_len,
                                             stored_vocab, num_contexts,
                                             batch_size, logits, spec_metadata):
                # Padding can write in place only on the private edited copy.
                if (self._slot_verifier is not None and num_contexts == 0
                        and logits is not raw_logits and logits.is_cuda
                        and logits.ndim == 2 and stored_vocab == logits.shape[1]
                        and self._d2t is None
                        and spec_metadata.advanced_sampling_mode.is_fused
                        and spec_metadata.rejection_sample_method == "block"
                        and not spec_metadata.is_ragged_verify
                        and not spec_metadata.is_spec_dec_tree
                        and not spec_metadata.is_spec_dec_dynamic_tree
                        and not _watermark_active(spec_metadata)
                        and _PADDING_FILL_OVERRIDE is None
                        and not _CHEAP_PADDING_ROWS):
                    seed, offset = self._rng_state_per_request(
                        spec_metadata,
                        slot=spec_metadata.rng_accept_slot,
                        end=batch_size)
                    result = self._slot_verifier(logits, draft_tokens,
                                                 spec_metadata, seed, offset)
                    if result is not None:
                        # The verifier owns both outputs. No context rows
                        # require separate result buffers.
                        tokens, counts = result
                        self._fill_forced_drafts(tokens, draft_tokens,
                                                 spec_metadata)
                        counts = self._apply_force_accepted_tokens(
                            counts,
                            num_contexts,
                            draft_len,
                            spec_metadata=spec_metadata)
                        return self._commit_accepted_tokens(
                            (tokens, counts), batch_size, spec_metadata)

                # Gather the gen subset's slot rows, filled at the previous draft
                # step indexed by py_seq_slot.
                gen_slot_ids = spec_metadata.batch_slot_ids[
                    num_contexts:batch_size]
                # The stock chain op reads the rows in place where no model op
                # replaces it and they need no expansion or ragged padding. One
                # request keeps its gathered rows for the single-request kernels.
                stock_in_place = (_CHAIN_SPEC_OVERRIDE is None and num_gens > 1
                                  and stored_vocab == logits.shape[-1]
                                  and not spec_metadata.is_ragged_verify
                                  and self._d2t is None
                                  and spec_metadata.draft_probs.is_cuda)
                if ((_CHAIN_SPEC_SLOT_OVERRIDE is not None or stock_in_place)
                        and not _watermark_active(spec_metadata)):
                    # Gathered only if the slot-indexed op cannot take them
                    # (the watermark's keyed recovery reads the gathered rows).
                    draft_probs = None
                    slot_rows = (spec_metadata.draft_probs, gen_slot_ids,
                                 draft_len, stored_vocab)
                    probs_fixed = False
                else:
                    slot_rows = None
                    draft_probs, probs_fixed = self._gather_draft_prob_rows(
                        spec_metadata, gen_slot_ids, draft_tokens, stored_vocab,
                        logits.shape[-1])
                accepted = self._sample_and_accept_draft_tokens_rejection(
                    logits,
                    draft_tokens,
                    draft_probs,
                    num_contexts,
                    batch_size,
                    spec_metadata,
                    draft_probs_slot_rows=slot_rows,
                    draft_probs_fixed=probs_fixed)
                return self._commit_accepted_tokens(accepted, batch_size,
                                                    spec_metadata)
        accepted = self._sample_and_accept_draft_tokens_base(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata)
        return self._commit_accepted_tokens(accepted, batch_size, spec_metadata)

    @staticmethod
    def _gather_draft_prob_rows(spec_metadata: "SpecMetadata",
                                gen_slot_ids: torch.Tensor,
                                draft_tokens: torch.Tensor, stored_vocab: int,
                                target_vocab: int) -> tuple[torch.Tensor, bool]:
        """The gen requests' stored proposals ``draft_probs[slots, :K, :V]``,
        and whether their fixed positions already hold the point masses."""
        draft_len = draft_tokens.shape[1]
        prob_lens = spec_metadata.draft_prob_lens
        # Only without vocabulary expansion or a ragged layout does the
        # rejection step fix these same rows.
        fix = (prob_lens is not None and stored_vocab == target_vocab
               and not spec_metadata.is_ragged_verify)
        gathered = gather_slot_rows(
            spec_metadata.draft_probs,
            gen_slot_ids,
            draft_len,
            stored_vocab,
            tokens=draft_tokens.to(torch.int32).contiguous() if fix else None,
            prob_lens=prob_lens if fix else None)
        if gathered is not None:
            return gathered, fix
        return spec_metadata.draft_probs[
            gen_slot_ids, :draft_len, :stored_vocab], False

    def _commit_accepted_tokens(
            self, accepted: tuple[torch.Tensor, torch.Tensor], batch_size: int,
            spec_metadata: SpecMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """Record the tokens this step accepted, so later steps penalize them and match
        bad words against them.

        Rejected speculative tokens never entered the sequence and are excluded by
        ``num_accepted_tokens``. Passes ``accepted`` straight through so callers can
        keep returning in one expression.
        """
        if not getattr(spec_metadata, "enable_penalty", False):
            return accepted
        accepted_tokens, num_accepted_tokens = accepted
        slot_ids = spec_metadata.batch_slot_ids
        if slot_ids is None:
            return accepted
        slot_rows = slot_ids[:batch_size].to(torch.int64)
        penalty_ops.update_penalty_counts(spec_metadata, slot_rows,
                                          accepted_tokens, num_accepted_tokens)
        edit_state = getattr(spec_metadata, "logit_edit_state", None)
        if edit_state is not None:
            logit_edits.advance_tails(edit_state, slot_rows, accepted_tokens,
                                      num_accepted_tokens)
        return accepted

    def _draft_logits_are_sharded(self, logits, spec_metadata):
        """Whether the draft logits are vocab-sharded and need a TP gather.

        Sharded when tp_size>1 and the logits' last dim is narrower than the
        DRAFT head's own full vocab -- either plain TP (no attention DP) or the
        ADP + LM-head-TP mode, both of which produce vocab-sharded draft logits.
        Replicated full-vocab logits (borrowed/gathered LM head, plain attention
        DP, or a single rank) are not sharded.

        The reference width is the draft head's own full vocab (``draft_vocab_size``,
        falling back to ``vocab_size`` when unknown/shared), NOT the target
        ``vocab_size``: an Eagle3 reduced-vocab draft head produces full,
        replicated ``[tokens, draft_vocab_size]`` logits that are narrower than the
        target vocab; comparing against the target vocab would misclassify those as
        sharded and gather identical copies (overflowing the d2t table).
        """
        mapping = self.mapping
        if mapping is None or getattr(mapping, "tp_size", 1) <= 1:
            return False
        # Under attention DP every rank is data-parallel -- it owns a distinct
        # set of requests -- so the draft logits must NOT be cross-rank gathered,
        # whether they are replicated full-vocab (plain ADP) or vocab-sharded
        # (ADP + LM-head TP). A per-rank argmax on the rank's own logits is the
        # correct proposal (verified later); a gather would splice in a
        # mismatched collective across ranks that hold different token counts,
        # desyncing them into a hang / DeepEP launch failure. Only plain TP
        # (tp>1 without ADP), where all ranks share the same tokens sharded over
        # the vocab dim, needs the gather.
        if getattr(mapping, "enable_attention_dp", False):
            return False
        draft_full_vocab = (getattr(spec_metadata, "draft_vocab_size", 0)
                            or getattr(spec_metadata, "vocab_size", 0) or 0)
        return bool(draft_full_vocab) and logits.shape[-1] < draft_full_vocab

    def maybe_gather_sharded_draft_logits(self,
                                          logits,
                                          spec_metadata,
                                          mapping_lm_head_tp=None):
        """All-gather TP-sharded draft logits to full vocab before advanced sampling.

        Advanced (non-greedy) draft sampling needs the full-vocab distribution.
        Gathers shards only for a non-greedy batch when the logits are sharded
        (see ``_draft_logits_are_sharded``); replicated full-vocab logits are
        returned unchanged.

        Plain TP gathers vocab shards over ``self.mapping``. The LM-head-TP
        stacked/sharded layout never reaches this path: an advanced-sampling
        batch bypasses the LM-head-TP fast path in the worker and computes
        full-vocab logits locally from the (ADP-replicated) lm_head weight, so
        ``mapping_lm_head_tp`` is only ever passed alongside greedy sampling.
        """
        assert mapping_lm_head_tp is None, (
            "Advanced draft sampling must not receive LM-head-TP "
            "stacked/sharded logits; the worker bypasses the LM-head-TP fast "
            "path for non-all-greedy batches (see _forward_linear_draft_loop)")
        if (spec_metadata is None or spec_metadata.is_all_greedy_sample
                or not self._draft_logits_are_sharded(logits, spec_metadata)):
            return logits

        # Only plain TP (no attention DP) reaches here -- ADP variants return
        # early via _draft_logits_are_sharded, since their ranks are
        # data-parallel and must not gather draft logits across ranks.
        op = self._draft_logits_gather_op
        if op is not None:
            gathered = op(logits)
            if gathered is not None:
                return gathered
        from ..distributed.ops import allgather
        return allgather(logits, self.mapping, dim=-1)

    # MV2-EXCEPTION(op): DeepSeek-V4.1 targets install their flags exchange or side stream here; no other seam exists.
    def enable_nonfinite_flags_op(self,
                                  op,
                                  *,
                                  beside_passes: bool = False) -> bool:
        """Install ``op`` on every rank: all ranks' ``[R]`` non-finite flags OR-ed, or None (by shape) to all-gather.
        ``beside_passes``: check on a side stream; ``op`` then must use nothing ``_forward_impl`` launches on."""
        self._nonfinite_flags_op = op
        self._nonfinite_stream = torch.cuda.Stream() if beside_passes else None
        return op is not None

    # MV2-EXCEPTION(op): the DeepSeek-V4.1 tep8 target hands over the flags its TP16 verify head gathers; no other seam
    # exists.
    def enable_carried_nonfinite_flags(self, source) -> None:
        """Take a step's non-finite request flags from ``source(hidden_states, attn_metadata, spec_metadata)``: int32
        ``[B]``, the verify rows' flags OR-ed over the TP group (a buffer valid until the next step), or None to check
        the rows here."""
        self._carried_nonfinite_flags = source

    # MV2-EXCEPTION(op): SpecWorkerBase.enable_draft_logits_gather_op - the M3.1 TP2 / TP8 targets hand their worker the
    # family draft-logits all-gather op at load; the stock all-gather call has no protected seam. None keeps the stock
    # all-gather.
    def enable_draft_logits_gather_op(self, op) -> bool:
        """Install a target's all-gather of the vocab-sharded draft logits
        (None, the default, keeps ``allgather(logits, mapping, dim=-1)``).

        ``op(logits)`` must return ``torch.cat(all_gather(logits), -1)`` bit
        for bit, identical on every TP rank, or None for operands it does not
        take (decided by shapes / dtypes only, so every rank agrees), and then
        the stock all-gather runs. Collective: every rank installs the same."""
        self._draft_logits_gather_op = op
        return op is not None

    @staticmethod
    def _sample_from_logits(
        advanced_sampling_mode: AdvancedSamplingMode,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: Optional[torch.Tensor],
        top_ps: Optional[torch.Tensor],
        min_ps: Optional[torch.Tensor],
        *,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if advanced_sampling_mode.is_fused:
            return fused_sampling.fused_sample_from_logits(
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset,
                greedy_threshold=GREEDY_TEMPERATURE_THRESHOLD)
        # The flashinfer chain computes in its input dtype. It draws a greedy
        # row at the sentinel temperature, so exactly tied logits are drawn at
        # random there; only the fused sampler (FULL) takes the exact argmax.
        logits = logits.float()
        top_ks, top_ps = flashinfer_sampling.resolve_advanced_sampling_filters(
            advanced_sampling_mode, top_ks, top_ps)
        return flashinfer_sampling.sample_from_logits_op(logits,
                                                         temperatures,
                                                         top_ks,
                                                         top_ps,
                                                         seed=seed,
                                                         offset=offset)

    @staticmethod
    def _sample_from_logits_with_probs(
        advanced_sampling_mode: AdvancedSamplingMode,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: Optional[torch.Tensor],
        top_ps: Optional[torch.Tensor],
        min_ps: Optional[torch.Tensor],
        *,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if advanced_sampling_mode.is_fused:
            return fused_sampling.fused_sample_from_logits_with_probs(
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset,
                greedy_threshold=GREEDY_TEMPERATURE_THRESHOLD)
        logits = logits.float()
        top_ks, top_ps = flashinfer_sampling.resolve_advanced_sampling_filters(
            advanced_sampling_mode, top_ks, top_ps)
        return flashinfer_sampling.sampling_batch_spec_dec_one_model_for_rejection(
            logits, temperatures, top_ks, top_ps, seed=seed, offset=offset)

    @staticmethod
    def _compute_probs_from_logits(
        advanced_sampling_mode: AdvancedSamplingMode,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if advanced_sampling_mode.is_fused:
            return fused_sampling.fused_compute_probs_from_logits(
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                greedy_threshold=GREEDY_TEMPERATURE_THRESHOLD)
        logits = logits.float()
        top_ks, top_ps = flashinfer_sampling.resolve_advanced_sampling_filters(
            advanced_sampling_mode, top_ks, top_ps)
        return flashinfer_sampling.compute_probs_from_logits(
            logits, temperatures, top_ks, top_ps)

    @staticmethod
    def _padding_row_mask(
            spec_metadata,
            num_rows: int,
            num_contexts: int,
            batch_size: int,
            rows_per_request: int,
            *,
            packed_verify: bool = False) -> Optional[torch.Tensor]:
        """Bool mask over ``num_rows`` rows marking the CUDA-graph padding
        requests of ``_zero_padding_rows``, or None where it is a no-op."""
        slot_ids = getattr(spec_metadata, "batch_slot_ids", None)
        dummy_slot_row = getattr(spec_metadata, "dummy_slot_row", 0)
        num_gens = batch_size - num_contexts
        if slot_ids is None or dummy_slot_row <= 0 or num_gens <= 0:
            return None
        is_padding = slot_ids[num_contexts:batch_size] == dummy_slot_row
        if packed_verify and spec_metadata.is_ragged_verify:
            lens = spec_metadata.verify_lens
            if (lens is None or lens.dim() != 1 or lens.numel() != num_gens
                    or spec_metadata.total_verify_tokens != num_rows):
                raise ValueError(
                    "ragged padding rows do not match the verification layout")
            return torch.repeat_interleave(is_padding,
                                           lens.to(torch.long),
                                           output_size=num_rows)
        if num_rows != num_gens * rows_per_request:
            return None
        if rows_per_request > 1:
            is_padding = is_padding.repeat_interleave(rows_per_request)
        return is_padding

    @staticmethod
    def _zero_padding_rows(logits: torch.Tensor,
                           spec_metadata,
                           num_contexts: int,
                           batch_size: int,
                           rows_per_request: int,
                           *,
                           packed_verify: bool = False) -> torch.Tensor:
        """Zero the logits rows belonging to CUDA-graph padding requests.

        A padding request decodes from an uninitialized KV/hidden state, so its
        logits can be non-finite and its probs NaN, which no acceptance kernel
        can sample from. Zeroed logits are legal.

        Padding requests are the ones ``populate_sampling_params_for_one_model``
        routed to ``dummy_slot_row`` (``py_seq_slot is None``), so this needs no
        extra host-side state. Shapes are static: CUDA-graph safe. No-op while
        ``dummy_slot_row`` is still 0, which is a live request's row rather than
        a padding marker; ``prepare_rejection_sampling_buffers`` and
        ``prepare_penalty_buffers`` are the two places that publish it.

        Args:
            logits: ``[num_generation_tokens, vocab]``.
            rows_per_request: logits rows each request contributes.
            packed_verify: use the ragged verification lengths for target logits;
                draft-step logits retain their uniform layout.
        Returns:
            ``logits`` with the padding requests' rows zeroed: the caller's
            tensor where the row kernel takes it (no consumer reads a padding
            row), else a copy.
        """
        is_padding = SpecWorkerBase._padding_row_mask(
            spec_metadata,
            logits.shape[0],
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify)
        if is_padding is None:
            return logits
        if _PADDING_FILL_OVERRIDE is not None:
            filled = _PADDING_FILL_OVERRIDE(
                logits.clone(), is_padding, 0.0,
                _PADDING_ONEHOT_LOGIT if _CHEAP_PADDING_ROWS else None)
            if filled is not None:
                return filled
        elif fill_padding_rows_(
                logits, is_padding, 0.0,
                _PADDING_ONEHOT_LOGIT if _CHEAP_PADDING_ROWS else None):
            return logits
        logits = logits.masked_fill(is_padding.unsqueeze(-1), 0.0)
        if _CHEAP_PADDING_ROWS:
            logits[:, 0].masked_fill_(is_padding, _PADDING_ONEHOT_LOGIT)
        return logits

    @staticmethod
    def _uniform_padding_probs(probs: torch.Tensor,
                               spec_metadata,
                               num_contexts: int,
                               batch_size: int,
                               rows_per_request: int,
                               *,
                               packed_verify: bool = False) -> torch.Tensor:
        """Give padding rows the uniform probs zeroed logits would have produced.

        Pairs with ``_zero_padding_rows``, after the filters ran on its one-hot
        rows: rejection then sees uniform target and draft probs for a padding
        row and accepts whatever stale draft token it carries. In place.
        """
        if not _CHEAP_PADDING_ROWS:
            return probs
        is_padding = SpecWorkerBase._padding_row_mask(
            spec_metadata,
            probs.shape[0],
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify)
        if is_padding is not None:
            value = 1.0 / probs.shape[-1]
            if _PADDING_FILL_OVERRIDE is not None:
                filled = _PADDING_FILL_OVERRIDE(probs, is_padding, value,
                                                None) is not None
            else:
                filled = fill_padding_rows_(probs, is_padding, value)
            if not filled:
                probs.masked_fill_(is_padding.unsqueeze(-1), value)
        return probs

    @staticmethod
    def _draft_sampling_params(
        spec_metadata: "SpecMetadata",
        start: int = 0,
        end: Optional[int] = None,
        repeat: int = 1,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor],
               Optional[torch.Tensor]]:
        """Per-row ``(temperatures, top_ks, top_ps, min_ps)`` for drawing drafts.

        The request's own parameters. ``start`` / ``end`` select the requests;
        ``repeat`` expands each to the rows a block sampler flattens.
        """
        temperatures = spec_metadata.request_temperatures[start:end]
        top_ks = spec_metadata.request_top_ks[start:end]
        top_ps = spec_metadata.request_top_ps[start:end]
        min_ps = spec_metadata.request_min_ps[start:end]
        if repeat > 1:
            temperatures, top_ks, top_ps, min_ps = [
                None if t is None else t.repeat_interleave(repeat)
                for t in (temperatures, top_ks, top_ps, min_ps)
            ]
        return temperatures, top_ks, top_ps, min_ps

    @staticmethod
    def _unfiltered_sampling_params(
        advanced_sampling_mode: AdvancedSamplingMode,
        like: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor],
               Optional[torch.Tensor]]:
        """Per-row ``(top_ks, top_ps, min_ps)`` that apply no filter.

        ``like`` gives the row count and device (e.g. the temperatures).

        The fused kernel reads its per-row disable values (device-side fills:
        CUDA graph capture rejects host-scalar copies); the flashinfer ops skip
        the kernel of a ``None`` filter, so the draw is the temperature-only
        softmax on either backend.
        """
        if not advanced_sampling_mode.is_fused:
            return None, None, None
        return (torch.full_like(like,
                                torch.iinfo(torch.int32).max,
                                dtype=torch.int32), torch.ones_like(like),
                torch.zeros_like(like))

    def advanced_sample_draft(self,
                              logits: torch.Tensor,
                              spec_metadata: "SpecMetadata",
                              batch_size: int,
                              draft_step: Optional[int] = None):
        """Per-step advanced (non-greedy) draft sampler for step workers
        (MTP, DraftTarget).

        With rejection enabled and a ``draft_step``, samples via
        ``sampling_batch_spec_dec_one_model_for_rejection`` and scatters this
        step's proposal distribution into the slot-indexed ``draft_probs``
        buffer; otherwise uses ``sample_from_logits_op`` (tokens
        only). Returns tokens in draft-vocab space (the caller applies d2t).
        Expects 2D ``[batch_size, vocab]`` logits (one row per request).
        """
        temperatures, top_ks, top_ps, min_ps = self._draft_sampling_params(
            spec_metadata, end=batch_size)

        # One row per request here, as _draft_sampling_params returns them.
        # Callers that do not pass a draft_step run this sampler once per step
        # and take the first draft slot.
        seed, offset = self._rng_state_per_request(
            spec_metadata,
            end=batch_size,
            slot=spec_metadata.rng_draft_slot(draft_step or 0))
        if spec_metadata.use_rejection_sampling and draft_step is not None:
            # The proposal stored below is read back by next iteration's
            # rejection kernel, so a padding row must not poison it either.
            logits = self._zero_padding_rows(logits, spec_metadata, 0,
                                             batch_size, 1)
            draft_tokens, probs = self._sample_from_logits_with_probs(
                spec_metadata.advanced_sampling_mode,
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset)
            probs = self._uniform_padding_probs(probs, spec_metadata, 0,
                                                batch_size, 1)
            # Scatter probs into the slot-indexed buffer so each request's data
            # lands at its stable py_seq_slot row regardless of batch shifts.
            assert spec_metadata.batch_slot_ids is not None, (
                "batch_slot_ids must be populated by "
                "populate_sampling_params_for_one_model before draft probs "
                "storage")
            batch_slots = spec_metadata.batch_slot_ids[:batch_size]
            vocab = probs.shape[-1]
            spec_metadata.draft_probs[batch_slots, draft_step, :vocab] = probs
            spec_metadata.draft_probs_last_dim = vocab
            if (_watermark_active(spec_metadata)
                    and spec_metadata.watermark.keys_drafts):
                draft_tokens = self._watermark_draft_step(
                    spec_metadata, batch_size, draft_step, draft_tokens, probs)
        else:
            draft_tokens = self._sample_from_logits(
                spec_metadata.advanced_sampling_mode,
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset)

        return draft_tokens.type(torch.int32)

    def _reshape_draft_tokens_for_accept(self, spec_metadata, num_gens, device):
        """Reshape the stored draft tokens to ``[num_gens, runtime_draft_len]``
        for acceptance. Default assumes one draft token per step (DraftTarget,
        DFlash); workers with a different buffer layout (e.g. PARD's 2K-1
        entries) override this.
        """
        runtime_draft_len = spec_metadata.runtime_draft_len
        if spec_metadata.draft_tokens is None:
            return torch.zeros((num_gens, runtime_draft_len),
                               dtype=torch.int,
                               device=device)
        if spec_metadata.is_ragged_verify:
            # Packed by per-request windows, not a rectangle; a plain reshape
            # can happen to divide and silently attribute one request's drafts
            # to another.
            return _padded_gen_draft_tokens(spec_metadata, num_gens,
                                            runtime_draft_len)
        return spec_metadata.draft_tokens.reshape(num_gens, runtime_draft_len)

    def _reshape_logits_for_accept(self, logits, num_contexts, num_gens,
                                   spec_metadata):
        """Reshape target logits to the ``[num_contexts + num_gens*(K+1), vocab]``
        layout expected by acceptance. Default is identity (target already emits
        one logit per accepted position); workers that emit extra positions
        (e.g. PARD's 2K per gen request) override this.
        """
        return logits

    def sample_and_accept_draft_tokens(self, logits, attn_metadata,
                                       spec_metadata):
        """Sample the golden token and verify previously proposed draft tokens.

        Default implementation for one-model workers whose acceptance differs
        only in how draft tokens / target logits are reshaped (DraftTarget,
        PARD, DFlash): unpack batch sizes, reshape via the overridable hooks,
        then route through ``_accept_draft_tokens`` (strict or rejection). Workers
        with a materially different acceptance path (MTP, Eagle3: relaxed /
        THOP / extra ``input_ids``) override this method entirely.
        """
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts
        draft_tokens = self._reshape_draft_tokens_for_accept(
            spec_metadata, num_gens, logits.device)
        logits = self._reshape_logits_for_accept(logits, num_contexts, num_gens,
                                                 spec_metadata)
        return self._accept_draft_tokens(logits, draft_tokens, num_contexts,
                                         batch_size, spec_metadata)

    def _rejection_buffers_valid(self, draft_tokens, draft_len, stored_vocab,
                                 num_contexts, batch_size, logits,
                                 spec_metadata) -> bool:
        """Fail-closed guard: return True only when the slot-indexed draft-prob
        buffers exist and every shape the rejection path dereferences is valid;
        otherwise the caller falls back to strict acceptance. Inspects only
        host-side tensor shapes -- no ``.item()`` / value read on CUDA tensors --
        so it stays CUDA-graph-capture safe.
        """
        draft_probs = spec_metadata.draft_probs
        batch_slot_ids = spec_metadata.batch_slot_ids
        if draft_probs is None or batch_slot_ids is None:
            return False
        if stored_vocab <= 0:
            return False
        num_gens = batch_size - num_contexts
        # draft_probs must cover the slice [:, :draft_len, :stored_vocab].
        if draft_probs.dim() != 3:
            return False
        if draft_probs.shape[1] < draft_len or draft_probs.shape[
                2] < stored_vocab:
            return False
        if draft_tokens.dim() != 2 or draft_tokens.shape[0] != num_gens:
            return False
        # logits must cover context rows (1 each) + however many gen rows the
        # target was actually given: under ragged verification that is
        # `total_verify_tokens`, not `num_gens * (draft_len + 1)`.
        logits_rows = logits.shape[0] if logits.dim() > 1 else 1
        if spec_metadata.is_ragged_verify:
            # Fail closed on a half-built ragged layout: the branch below
            # dereferences all three of these.
            total_verify_tokens = spec_metadata.total_verify_tokens
            if (total_verify_tokens is None or spec_metadata.verify_lens is None
                    or spec_metadata.qo_indptr is None):
                return False
            required_gen_rows = int(total_verify_tokens)
        else:
            required_gen_rows = num_gens * (draft_len + 1)
        if logits_rows < num_contexts + required_gen_rows:
            return False
        # Slot ids for the gen subset must exist (range safety is guaranteed by
        # construction).
        if batch_slot_ids.shape[0] < batch_size:
            return False
        if batch_slot_ids[num_contexts:batch_size].shape[0] != num_gens:
            return False
        return True

    def _can_use_rejection_sampling(self, spec_metadata: SpecMetadata) -> bool:
        # Skip rejection sampling when the whole batch is greedy: the accepted
        # result is identical to argmax and the base path is cheaper. Mixed
        # batches (context + gen) are handled via slot-indexed draft probs and
        # are split inside _sample_and_accept_draft_tokens_rejection.
        return (spec_metadata.use_rejection_sampling
                and not spec_metadata.is_all_greedy_sample)

    def _sample_and_accept_draft_tokens_rejection(
        self,
        logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_probs: Optional[torch.Tensor],
        num_contexts: int,
        batch_size: int,
        spec_metadata,
        draft_probs_slot_rows: Optional[tuple] = None,
        draft_probs_fixed: bool = False,
    ):
        """
        Rejection-sampling acceptance for one-model speculative decoding.

        Mixed batches are handled by treating the two subsets separately:
          - context rows (first `num_contexts`) take the target's sampled first
            token; no draft tokens to verify.
          - generation rows (`[num_contexts:batch_size]`) run the rejection
            sampling kernel on slot-gathered draft probs.

        Per-token sampling-parameter tensors (`temperatures / top_ks / top_ps / min_ps`)
        are laid out as `[ctx (1 each), gen (draft_len+1 each)]`, matching the
        logits layout, so slicing is symmetric for both subsets.
        ``draft_probs_fixed`` says the gathered ``draft_probs`` already carry the
        point masses of the positions past each request's proposal length.
        """
        device = logits.device
        vocab_size = logits.shape[-1]
        num_gens = batch_size - num_contexts
        runtime_draft_len = draft_tokens.shape[1]

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        # On a decode-only step with tail bookkeeping the acceptance kernel's
        # outputs are the whole result, so they are returned as they are (see
        # below) and the result buffers are allocated only if they cannot be.
        defer_outputs = (getattr(spec_metadata, "tail_bookkeep", False)
                         and num_contexts == 0 and num_gens > 0)
        if defer_outputs:
            accepted_tokens = num_accepted_tokens = None
        else:
            accepted_tokens = torch.empty((batch_size, runtime_draft_len + 1),
                                          dtype=torch.int,
                                          device=device)
            num_accepted_tokens = torch.ones(batch_size,
                                             dtype=torch.int,
                                             device=device)

        # === Context subset: sample target's first token directly ===
        context_plan = generation_plan = None
        if num_contexts > 0:
            if _watermark_active(spec_metadata):
                ctx_target_tokens, context_plans = (
                    self._sample_tokens_and_watermark_plans(
                        logits[:num_contexts], spec_metadata, num_contexts,
                        num_contexts))
                context_plan = context_plans[0] if context_plans else None
            else:
                ctx_target_tokens = self._sample_tokens_for_batch(
                    logits[:num_contexts], spec_metadata, num_contexts,
                    num_contexts)
            accepted_tokens[:num_contexts, 0] = ctx_target_tokens

        # === Generation subset: rejection sampling on the gen slice ===
        if num_gens > 0:
            is_ragged = spec_metadata.is_ragged_verify
            # The per-token sampling-parameter buffers are packed by the same
            # per-request windows as the logits (see
            # _scan_one_model_sampling), so one flat total covers both.
            num_gen_logits = (spec_metadata.total_verify_tokens if is_ragged
                              else num_gens * (runtime_draft_len + 1))
            gen_logits = logits[num_contexts:num_contexts + num_gen_logits]
            gen_start = num_contexts
            gen_end = num_contexts + num_gen_logits

            temperatures = spec_metadata.temperatures[gen_start:gen_end]
            gen_logits = self._zero_padding_rows(gen_logits,
                                                 spec_metadata,
                                                 num_contexts,
                                                 batch_size,
                                                 runtime_draft_len + 1,
                                                 packed_verify=True)
            # The target distribution of the acceptance ratio p / q: the
            # request's own filters, computed by the same backend selection on
            # the same mode as the stored draft probs q (see
            # advanced_sample_draft). A backend mismatch corrupts acceptance
            # silently rather than raising.
            target_probs_flat = self._compute_probs_from_logits(
                spec_metadata.advanced_sampling_mode, gen_logits, temperatures,
                spec_metadata.top_ks[gen_start:gen_end],
                spec_metadata.top_ps[gen_start:gen_end],
                spec_metadata.min_ps[gen_start:gen_end])
            target_probs_flat = self._uniform_padding_probs(target_probs_flat,
                                                            spec_metadata,
                                                            num_contexts,
                                                            batch_size,
                                                            runtime_draft_len +
                                                            1,
                                                            packed_verify=True)
            if is_ragged:
                from .ragged_helpers import (fill_padded_rows_onehot,
                                             scatter_ragged_to_padded)
                target_probs = scatter_ragged_to_padded(
                    target_probs_flat,
                    verify_lens=spec_metadata.verify_lens,
                    qo_indptr=spec_metadata.qo_indptr,
                    max_len=runtime_draft_len + 1)
                fill_padded_rows_onehot(target_probs,
                                        verify_lens=spec_metadata.verify_lens)
            else:
                target_probs = target_probs_flat.reshape(
                    num_gens, runtime_draft_len + 1, vocab_size)

            # Slot-indexed draft probs (draft_probs None): kept in place for the
            # slot-indexed op when no expansion / padding needs a copy anyway,
            # else gathered here exactly as the caller would have.
            prob_lens = getattr(spec_metadata, "draft_prob_lens", None)
            slot_rows = None
            if draft_probs is None:
                buf, slot_ids, slot_draft_len, slot_vocab = draft_probs_slot_rows
                # The stock slot op fixes the positions past the proposal
                # lengths itself; a model's slot op does not.
                if ((prob_lens is None or _CHAIN_SPEC_SLOT_OVERRIDE is None)
                        and slot_vocab == vocab_size and not is_ragged
                        and self._d2t is None
                        and slot_draft_len == runtime_draft_len
                        and slot_ids.shape[0] == num_gens):
                    slot_rows = (buf, slot_ids)
                else:
                    draft_probs = buf[slot_ids, :slot_draft_len, :slot_vocab]
            if slot_rows is not None:
                # Kept in place: no tensor stands for these rows here (they are
                # read by the slot call, or gathered below if it declines).
                full_draft_probs = None
            else:
                draft_vocab_size = draft_probs.shape[-1]
                assert draft_probs.shape[0] == num_gens, (
                    f"draft_probs batch mismatch: {draft_probs.shape[0]} != "
                    f"num_gens={num_gens}")
                assert draft_probs.shape[1] == runtime_draft_len, (
                    f"draft_probs draft length mismatch: {draft_probs.shape[1]} != "
                    f"{runtime_draft_len}")
                d2t = self._d2t.data if self._d2t is not None else None
                if draft_vocab_size != vocab_size:
                    if spec_metadata.full_draft_probs is not None:
                        # Slice to runtime_draft_len so the max_draft_len buffer
                        # never passes stale extra rows to the rejection kernel.
                        full_draft_probs = spec_metadata.full_draft_probs[:
                                                                          num_gens, :
                                                                          runtime_draft_len]
                    else:
                        # Buffer not pre-allocated (e.g. rejection off at prepare()):
                        # fall back to a per-iter allocation.
                        full_draft_probs = torch.zeros(
                            (num_gens, runtime_draft_len, vocab_size),
                            dtype=torch.float32,
                            device=device)
                    if d2t is not None:
                        assert d2t.numel() == draft_vocab_size, (
                            f"d2t size mismatch: {d2t.numel()} != {draft_vocab_size}"
                        )
                        # d2t is model-static; compute target_indices once and
                        # cache on spec_metadata to skip the arange + add + mod
                        # kernel sequence on every iter.
                        target_indices = spec_metadata.d2t_target_indices
                        if target_indices is None:
                            source_indices = torch.arange(draft_vocab_size,
                                                          device=device,
                                                          dtype=torch.long)
                            target_indices = (source_indices + d2t.to(
                                device=device)) % vocab_size
                            spec_metadata.d2t_target_indices = target_indices
                        full_draft_probs[:, :runtime_draft_len,
                                         target_indices] = draft_probs
                    else:
                        assert draft_vocab_size < vocab_size
                        full_draft_probs[:, :runtime_draft_len, :
                                         draft_vocab_size] = (draft_probs)
                else:
                    full_draft_probs = draft_probs

            if is_ragged:
                # Missing draft IDs are zero, so their proposal must be a
                # point mass at target token 0. At the request-local bonus,
                # acceptance emits 0 with probability q[0]; rejection samples
                # q conditioned on a nonzero token. Together they sample q.
                # Pad after d2t expansion, on private storage: target token 0
                # need not have a draft mapping and must not leak into reused
                # buffers.
                full_draft_probs = full_draft_probs.clone()
                draft_lens = spec_metadata.verify_lens - 1
                fill_padded_rows_onehot(full_draft_probs,
                                        verify_lens=draft_lens)

            full_draft_tokens = draft_tokens.to(torch.int32).contiguous()
            if (prob_lens is not None and not draft_probs_fixed
                    and slot_rows is None):
                # Received IDs and unwritten suffixes are fixed proposals. Select
                # them after vocabulary expansion because a submitted target ID
                # can be absent from the draft vocabulary. Keep reusable rows intact.
                full_draft_probs = fixed_rows_onehot(full_draft_probs,
                                                     full_draft_tokens,
                                                     prob_lens)

            # One entry per gen request.
            seed, offset = self._rng_state_per_request(
                spec_metadata,
                num_contexts,
                batch_size,
                slot=spec_metadata.rng_accept_slot)

            use_block = spec_metadata.rejection_sample_method == "block"
            slot_out = None
            if slot_rows is not None and _CHAIN_SPEC_SLOT_OVERRIDE is None:
                if not use_block:
                    slot_out = chain_sampling_from_slot_rows(
                        slot_rows[0], slot_rows[1], full_draft_tokens,
                        target_probs, seed, offset, prob_lens)
                if slot_out is None:
                    # Block verification, or outside the slot op's contract:
                    # the rows as gathered without it.
                    full_draft_probs, fixed = self._gather_draft_prob_rows(
                        spec_metadata, slot_rows[1], draft_tokens, vocab_size,
                        vocab_size)
                    if prob_lens is not None and not fixed:
                        full_draft_probs = fixed_rows_onehot(
                            full_draft_probs, full_draft_tokens, prob_lens)
                else:
                    logger.info_once(
                        "Rejection sampling: chain verification reads the "
                        "proposals in place from their slot rows",
                        key="rejection_slot_rows_verify")
            elif slot_rows is not None:
                if not use_block:
                    slot_out = _CHAIN_SPEC_SLOT_OVERRIDE(
                        slot_rows[0], slot_rows[1], runtime_draft_len,
                        full_draft_tokens, target_probs, seed, offset)
                if slot_out is None:
                    # Declined, or block verification: the gathered copy, as
                    # without the override.
                    full_draft_probs = slot_rows[0][
                        slot_rows[1], :runtime_draft_len, :vocab_size]
            if slot_out is not None:
                gen_accepted, gen_num_accepted = slot_out
            elif use_block:
                # Ragged layouts come only from DSpark confidence scheduling,
                # which admits no request this path verifies, and the config
                # rejects 'block' with it.
                assert not is_ragged, (
                    "block verification of a ragged verify layout")
                gen_accepted, gen_num_accepted = self._block_verify(
                    spec_metadata, full_draft_tokens, full_draft_probs,
                    target_probs, seed, offset)
            else:
                gen_accepted, gen_num_accepted = rejection_sampling_one_model(
                    draft_probs=full_draft_probs,
                    draft_token_ids=full_draft_tokens,
                    target_probs=target_probs,
                    seed=seed,
                    offset=offset,
                )

            if _watermark_active(spec_metadata):
                # The kernel decides which drafts are accepted and draws the token that
                # follows them. Redraw that token under the watermark's second key so the
                # output distribution stays the target's (see keyed_recovery).
                _, generation_plan = self._plan_watermark(spec_metadata,
                                                          num_contexts,
                                                          batch_size,
                                                          draft_tokens,
                                                          plan_contexts=False)
                gen_accepted = keyed_recovery(gen_accepted, gen_num_accepted,
                                              target_probs, full_draft_probs,
                                              generation_plan.seeds_secondary,
                                              generation_plan.active)

            self._fill_forced_drafts(gen_accepted, full_draft_tokens,
                                     spec_metadata)

            if defer_outputs and self._tail_bookkeep_takes_outputs(
                    gen_accepted, gen_num_accepted, batch_size,
                    runtime_draft_len, device):
                # Exact: with no context rows the two copies below overwrite
                # every element of same-shape, same-dtype buffers (the ones
                # fill included), and the kernel's outputs are fresh tensors
                # nothing else holds, so the in-place updates after this point
                # (forced acceptance, the ragged clamp) see the same values.
                accepted_tokens = gen_accepted
                num_accepted_tokens = gen_num_accepted
            else:
                if defer_outputs:
                    accepted_tokens = torch.empty(
                        (batch_size, runtime_draft_len + 1),
                        dtype=torch.int,
                        device=device)
                    num_accepted_tokens = torch.ones(batch_size,
                                                     dtype=torch.int,
                                                     device=device)
                accepted_tokens[num_contexts:] = gen_accepted
                num_accepted_tokens[num_contexts:] = gen_num_accepted

        num_accepted_tokens = self._apply_force_accepted_tokens(
            num_accepted_tokens,
            num_contexts,
            runtime_draft_len,
            spec_metadata=spec_metadata)

        if num_gens > 0 and spec_metadata.is_ragged_verify:
            # The kernel walks the padded rectangle, so a request whose whole
            # window was accepted keeps going into padding. verify_lens is the
            # hard ceiling: accepting past it commits tokens the target never
            # scored.
            num_accepted_tokens[num_contexts:] = torch.minimum(
                num_accepted_tokens[num_contexts:],
                spec_metadata.verify_lens.to(num_accepted_tokens.dtype))
        if _watermark_active(spec_metadata):
            self._commit_watermark(spec_metadata,
                                   (context_plan, generation_plan),
                                   accepted_tokens,
                                   num_accepted_tokens,
                                   num_contexts,
                                   batch_size,
                                   has_drafts=True)
        return accepted_tokens, num_accepted_tokens

    def _fill_forced_drafts(self, accepted: torch.Tensor, drafts: torch.Tensor,
                            spec_metadata: SpecMetadata) -> None:
        """Fill the draft suffix only on rows eligible for forced acceptance."""
        if not getattr(self, "force_num_accepted_tokens", None):
            return
        # The decoder can read beyond the accepted prefix when the forced
        # count grows. The slice bounds are static during CUDA graph capture.
        suffix = accepted[:, 1:drafts.shape[1] + 1]
        real_rows = _real_draft_rows(spec_metadata, drafts.shape[0])
        if real_rows is None:
            suffix.copy_(drafts)
        elif drafts.dtype == suffix.dtype:
            # Rows it does not force keep the kernel's tokens, written in place.
            torch.where(real_rows.unsqueeze(1), drafts, suffix, out=suffix)
        else:
            suffix.copy_(torch.where(real_rows.unsqueeze(1), drafts, suffix))

    @staticmethod
    def _tail_bookkeep_takes_outputs(gen_accepted, gen_num_accepted,
                                     batch_size: int, runtime_draft_len: int,
                                     device: torch.device) -> bool:
        """Whether the acceptance kernel's outputs can be the accept's result.

        True when they are exactly the buffers the decode-only rejection accept
        would copy them into: contiguous int32 ``[batch_size,
        runtime_draft_len + 1]`` tokens and ``[batch_size]`` counts on
        ``device``. Checks metadata only, never values.
        """
        outputs = ((gen_accepted, (batch_size, runtime_draft_len + 1)),
                   (gen_num_accepted, (batch_size, )))
        for t, shape in outputs:
            if (t.dtype != torch.int or tuple(t.shape) != shape
                    or not t.is_contiguous() or t.device != device):
                return False
        return True

    def _block_emission_sampler(
            self, spec_metadata: SpecMetadata, seed: torch.Tensor,
            offset: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Sample the residual using the request's acceptance-slot RNG state."""

        def sample_emitted(weights: torch.Tensor) -> torch.Tensor:
            mode = spec_metadata.advanced_sampling_mode
            ones = torch.ones(weights.shape[0],
                              dtype=torch.float32,
                              device=weights.device)
            return self._sample_from_logits(mode,
                                            weights.log(),
                                            ones,
                                            *self._unfiltered_sampling_params(
                                                mode, ones),
                                            seed=seed,
                                            offset=offset)

        return sample_emitted

    def _block_verify(
            self, spec_metadata: SpecMetadata, draft_tokens: torch.Tensor,
            draft_probs: torch.Tensor, target_probs: torch.Tensor,
            seed: torch.Tensor,
            offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Block verification of the gen subset (``rejection_sampling_one_model`` contract).

        The acceptance uniforms (``counter_uniforms``) and the emitted token
        (seeded sampler on the residual) are both keyed by the request's
        acceptance-slot RNG state, identical on every rank.
        """
        num_drafts = draft_tokens.shape[1]
        uniforms = counter_uniforms(seed, offset, num_drafts)

        sample_emitted = SpecWorkerBase._block_emission_sampler(
            self, spec_metadata, seed, offset)
        return block_verify(draft_tokens,
                            draft_probs,
                            target_probs,
                            uniforms,
                            sample_emitted=sample_emitted)

    def _rng_state_per_request(
        self,
        spec_metadata: SpecMetadata,
        start: int = 0,
        end: Optional[int] = None,
        repeat: int = 1,
        *,
        slot: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Philox (seed, offset) laid out one entry per request row.

        ``start`` / ``end`` select the request subset the caller samples (e.g.
        the gen slice); ``repeat`` expands each request to the ``K`` rows a
        block sampler flattens it into.

        ``slot`` picks the slot of this step's offset window the rows draw from
        (see ``SpecMetadata._populate_request_rng_state``); the ``repeat`` rows of
        one request take consecutive slots from there.
        """
        seeds = spec_metadata.request_seeds[start:end]
        offsets = (spec_metadata.request_offsets[start:end] +
                   slot * _RNG_SLOT_SPAN)
        if repeat > 1:
            seeds = seeds.repeat_interleave(repeat)
            row_slots = torch.arange(repeat,
                                     dtype=torch.int64,
                                     device=offsets.device)
            offsets = (offsets.repeat_interleave(repeat) +
                       row_slots.repeat(offsets.numel()) * _RNG_SLOT_SPAN)
        return seeds, offsets

    def _rng_state_per_token(
        self,
        spec_metadata: SpecMetadata,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Philox (seed, offset) laid out one entry per logits row.

        Mirrors how ``temperatures`` / ``top_ks`` / ``top_ps`` / ``min_ps`` are sliced at
        the same call sites.
        """
        return spec_metadata.seeds[:
                                   num_tokens], spec_metadata.offsets[:
                                                                      num_tokens]

    def _draft_sampler_greedy(self, logits: torch.Tensor):
        """
        Simple greedy draft token sampling using argmax.

        Args:
            logits: [num_tokens, vocab_size] - Draft model logits

        Returns:
            draft_tokens: [num_tokens] - Sampled draft token ids (int32)
        """
        draft_tokens = greedy_search_sampling_batch(logits,
                                                    return_probs=False)[0]

        # Apply the cached draft->target vocab offset map.
        if self._d2t is not None:
            draft_tokens = self._d2t[draft_tokens] + draft_tokens

        return draft_tokens.type(torch.int32)

    def _get_local_max_and_combined(self, logits, mapping_lm_tp=None):
        """Pack each rank's local (global_argmax_index, max_value) for a
        distributed argmax over a vocab-sharded draft LM head.
        """
        local_max_values, local_argmax = torch.max(logits, dim=-1, keepdim=True)
        vocab_per_rank = logits.shape[-1]
        mapping_lm_tp = mapping_lm_tp if mapping_lm_tp is not None else self.mapping
        max_index_per_rank = local_argmax.type(
            torch.int32) + (mapping_lm_tp.tp_rank * vocab_per_rank)
        max_index_per_rank_float = max_index_per_rank.float()
        local_max_values_float32 = local_max_values.float()
        # Interleaved layout: [idx0, val0, idx1, val1, ...] after all-gather.
        combined = torch.stack(
            [max_index_per_rank_float, local_max_values_float32],
            dim=-1).flatten(-2)
        return combined

    @torch.compile(options={"max-autotune": True})
    def _get_draft_tokens_from_gathered(self, gathered):
        """Pick the global-argmax token id from the all-gathered per-rank
        (index, value) pairs produced by ``_get_local_max_and_combined``.
        """
        gathered_indices_float = gathered[..., 0::2]
        gathered_values_float = gathered[..., 1::2]
        max_indices = torch.argmax(gathered_values_float, dim=-1, keepdim=True)
        draft_tokens = torch.gather(gathered_indices_float, -1,
                                    max_indices).squeeze(-1).type(torch.int32)
        return draft_tokens

    def greedy_sample_draft_with_tp_gather(
            self,
            logits: torch.Tensor,
            spec_metadata=None,
            mapping_lm_head_tp=None,
            tokens_out=None,
            vocab_sharded: Optional[bool] = None):
        """Greedy draft-token sampling with a TP all-gather of the argmax.

        When the draft LM head is vocab-sharded under plain tensor parallelism,
        a per-rank argmax disagrees across ranks and desyncs speculative
        decoding. Gather only each rank's local (index, value) and pick the
        global argmax. Falls back to plain argmax when the logits are not
        vocab-sharded (see ``_draft_logits_are_sharded``) -- e.g. a borrowed or
        gathered full-vocab draft head. Returns tokens in draft-vocab space (the
        caller applies d2t). Expects 2D ``[num_tokens, vocab_shard]`` logits.
        ``vocab_sharded``: whether the caller produced this rank's vocab shard
        of the draft head (plain TP); None to infer it from the logits width.

        ``tokens_out`` (int32 ``[num_tokens]``, optional, not with
        ``mapping_lm_head_tp``): the tokens are written there and it is
        returned (the one-launch LL exchange writes it directly). Overrides
        take the same parameters (``sample_draft_tokens`` passes
        ``tokens_out`` and ``vocab_sharded`` by keyword, only when it has
        them) and return ``tokens_out`` when given; see ``_tokens_into``.

        Under ADP + LM-head TP (``mapping_lm_head_tp`` given) the logits are the
        LM-head-TP group's row-stacked batch (``tp_size`` segments of
        ``max_num_requests`` padded rows, all-gathered along dim 0 by the MTP
        shared head) with the vocab sharded across the group. The global argmax
        must combine the group's vocab shards, and each rank must read its own
        row segment at offset ``tp_rank * max_num_requests`` -- NOT rows
        ``[:batch]``, which belong to group rank 0.
        """
        if (mapping_lm_head_tp is not None
                and getattr(mapping_lm_head_tp, "tp_size", 1) > 1):
            from ..distributed.ops import allgather
            combined = self._get_local_max_and_combined(logits,
                                                        mapping_lm_head_tp)
            gathered = allgather(combined, mapping_lm_head_tp, dim=-1)
            group_size = mapping_lm_head_tp.tp_size
            local_rows = logits.shape[0] // group_size
            own_segment = gathered.view(group_size, local_rows,
                                        -1)[mapping_lm_head_tp.tp_rank]
            return self._get_draft_tokens_from_gathered(own_segment)
        mapping = self.mapping
        sharded = (self._draft_logits_are_sharded(logits, spec_metadata)
                   if vocab_sharded is None else vocab_sharded)
        if (sharded and mapping is not None
                and getattr(mapping, "tp_size", 1) > 1
                and not mapping.enable_attention_dp):
            # Row maxima, (value, index) key packing and the LL exchange over
            # peer memory in one launch instead of the NCCL all-gather; same
            # tokens (global argmax, lowest index on ties).
            exchange = self.key_exchange
            use_key_exchange = (exchange is not None
                                and 1 <= logits.shape[0] <= exchange.MAX_ROWS)
            self._log_shard_path_once(("draft", use_key_exchange), lambda: (
                "greedy draft tokens selected vocab-parallel from "
                "the draft LM head shard (exchange="
                f"{'key exchange' if use_key_exchange else 'NCCL pair all-gather'})"
            ))
            if use_key_exchange:
                if logits.stride(-1) == 1:
                    return exchange.argmax_logits(logits,
                                                  mapping.tp_rank *
                                                  logits.shape[-1],
                                                  tokens_out=tokens_out,
                                                  channel=0)
                local_max, local_argmax = torch.max(logits, dim=-1)
                return exchange.argmax_tokens(local_max,
                                              local_argmax,
                                              mapping.tp_rank *
                                              logits.shape[-1],
                                              tokens_out=tokens_out,
                                              channel=0)
            from ..distributed.ops import allgather
            combined = self._get_local_max_and_combined(logits)
            gathered = allgather(combined, mapping, dim=-1)
            return self._tokens_into(
                self._get_draft_tokens_from_gathered(gathered), tokens_out)
        # No cross-rank gather for plain attention-DP: each rank owns its own
        # requests with replicated full-vocab logits, so a per-rank argmax is
        # the correct proposal and a gather would desync the ranks (see
        # _draft_logits_are_sharded). Plain argmax; caller applies d2t.
        return self._tokens_into(
            greedy_argmax(logits,
                          torch.int32,
                          small_rows=spec_metadata is not None
                          and spec_metadata.is_cuda_graph), tokens_out)

    @staticmethod
    def _tokens_into(tokens: torch.Tensor,
                     tokens_out: Optional[torch.Tensor]) -> torch.Tensor:
        """``tokens``, or ``tokens_out`` holding them when given."""
        if tokens_out is None:
            return tokens
        tokens_out.copy_(tokens)
        return tokens_out

    def _watermark_draft_step(self, spec_metadata: "SpecMetadata",
                              batch_size: int, draft_step: int,
                              draft_tokens: torch.Tensor,
                              probs: torch.Tensor) -> torch.Tensor:
        """Draw one draft token per request under the watermark key.

        ``probs`` is the draft distribution the token was sampled from. Its columns are
        draft-vocabulary ids, but the random numbers are indexed by target-vocabulary id (what
        the detector sees), so the draft-to-target map is passed along.
        """
        handler = spec_metadata.watermark.handler
        slots = spec_metadata.batch_slot_ids[:batch_size]
        enabled = spec_metadata.watermark.enabled[:batch_size]
        seeds, active = handler.plan_draft_step(
            slots, enabled,
            spec_metadata.watermark.drafts[:batch_size, :draft_step],
            spec_metadata.watermark.draft_seeds[:batch_size, :draft_step])
        id_map = None
        if self._d2t is not None:
            id_map = self._d2t.data.to(torch.int64) + torch.arange(
                probs.shape[-1], device=probs.device)
        keyed = gumbel_sample_from_probs(probs, seeds, active, id_map)
        tokens = torch.where(active, keyed, draft_tokens.to(keyed.dtype))
        target_ids = tokens.to(torch.int64)
        if id_map is not None:
            target_ids = id_map[target_ids]
        spec_metadata.watermark.drafts[:batch_size, draft_step] = target_ids
        spec_metadata.watermark.draft_seeds[:batch_size, draft_step] = seeds
        return tokens

    @staticmethod
    def _store_block_draft_probs(draft_probs, slot_ids, probs) -> None:
        """Store each request's block proposal at its stable slot."""
        _, K, vocab = probs.shape
        if not scatter_slot_rows_(draft_probs, slot_ids, probs):
            draft_probs[slot_ids, :K, :vocab] = probs

    def _sample_block_into_slots(self, spec_metadata: "SpecMetadata",
                                 flat_logits: torch.Tensor, temps, top_ks,
                                 top_ps, min_ps, seed, offset,
                                 num_contexts: int, batch_size: int,
                                 K: int) -> Optional[torch.Tensor]:
        """The fused block sampler's tokens with its proposals written straight
        into their slot rows, padding rows as the stock store leaves them; None
        where the stock lines run."""
        slot_ids = spec_metadata.batch_slot_ids
        # A worker's own block store keeps precedence over the in-place writes.
        if (type(self)._store_block_draft_probs
                is not SpecWorkerBase._store_block_draft_probs
                or spec_metadata.draft_probs is None or slot_ids is None
                or not spec_metadata.advanced_sampling_mode.is_fused
                or spec_metadata.dummy_slot_row <= 0):
            return None
        dummy = spec_metadata.dummy_slot_row
        slot_ids = slot_ids[num_contexts:batch_size]
        out = sample_into_slot_rows(flat_logits, temps, top_ks, top_ps, min_ps,
                                    seed, offset, GREEDY_TEMPERATURE_THRESHOLD,
                                    spec_metadata.draft_probs, slot_ids, K,
                                    dummy)
        if out is None:
            return None
        logger.info_once(
            "Rejection sampling: the draft sampler writes its proposals in "
            "place to their slot rows",
            key="rejection_slot_rows_draft")
        tokens, dense = out
        dense = self._uniform_padding_probs(dense, spec_metadata, num_contexts,
                                            batch_size, K)
        copy_skipped_rows_(spec_metadata.draft_probs, slot_ids, dense, K, dummy)
        return tokens

    def _block_sampling_params(self, spec_metadata: "SpecMetadata",
                               num_contexts: int, batch_size: int, K: int):
        """Per-row sampling parameters of a block sampler: each gen request's
        temperature / top_k / top_p / min_p repeated ``K`` times to line up with
        the flattened ``[num_gens*K, vocab]`` logits, and its Philox (seed,
        offset) for the step's ``K`` draft slots. Returns ``(temps, top_ks,
        top_ps, min_ps, seed, offset)``, each ``[num_gens*K]``. Model workers
        may override it with an equivalent implementation."""
        if K >= 1 and tail_bookkeep_draft_len(spec_metadata, num_contexts,
                                              batch_size) == K:
            # With tail bookkeeping, the one request's per-token rows already
            # hold its values K times (tail_bookkeep_draft_len), so read-only
            # views replace the four repeats. The rejection accept reads the
            # same buffers' views.
            temps = spec_metadata.temperatures[:K]
            top_ks = spec_metadata.top_ks[:K]
            top_ps = spec_metadata.top_ps[:K]
            min_ps = spec_metadata.min_ps[:K]
        else:
            # Take the gen slice and repeat each request's value K times to
            # line up with the flattened [num_gens*K, vocab] logits (K rows per
            # request).
            temps, top_ks, top_ps, min_ps = self._draft_sampling_params(
                spec_metadata, num_contexts, batch_size, repeat=K)

        seed, offset = self._rng_state_per_request(
            spec_metadata,
            num_contexts,
            batch_size,
            repeat=K,
            slot=spec_metadata.rng_draft_slot(0))
        return temps, top_ks, top_ps, min_ps, seed, offset

    def advanced_sample_draft_block(self, gen_logits: torch.Tensor,
                                    spec_metadata: "SpecMetadata",
                                    num_contexts: int, batch_size: int):
        """Block counterpart of ``advanced_sample_draft`` for gen-only workers
        (PARD, DFLASH): produces all ``K`` draft positions per gen request in one
        forward from ``[num_gens, K, vocab]`` logits.

        With rejection enabled, samples via
        ``sampling_batch_spec_dec_one_model_for_rejection`` and scatters the K
        proposal rows into ``draft_probs[gen_slot_ids, 0:K, :]``; otherwise uses
        ``sample_from_logits_op`` (tokens only). Only called for a
        non-greedy batch (the all-greedy path is handled by the caller). Returns
        ``[num_gens, K]`` int32 tokens in draft-vocab space (the caller applies
        d2t); stored probs likewise stay in draft-vocab space.
        """
        num_gens, K, vocab = gen_logits.shape
        if num_gens == 0:
            return torch.empty((0, K),
                               dtype=torch.int32,
                               device=gen_logits.device)

        flat_logits = gen_logits.reshape(num_gens * K, vocab)
        # A block sampler emits all K draft positions in one launch; they take
        # the step's K draft slots.
        assert K <= spec_metadata.max_draft_len, (
            f"{K} draft rows per request exceed max_draft_len="
            f"{spec_metadata.max_draft_len}")
        temps, top_ks, top_ps, min_ps, seed, offset = (
            self._block_sampling_params(spec_metadata, num_contexts, batch_size,
                                        K))

        if getattr(spec_metadata, "use_rejection_sampling", False):
            flat_logits = self._zero_padding_rows(flat_logits, spec_metadata,
                                                  num_contexts, batch_size, K)
            flat_tokens = self._sample_block_into_slots(
                spec_metadata, flat_logits, temps, top_ks, top_ps, min_ps, seed,
                offset, num_contexts, batch_size, K)
            if flat_tokens is not None:
                spec_metadata.draft_probs_last_dim = vocab
                return flat_tokens.reshape(num_gens, K).type(torch.int32)
            flat_tokens, flat_probs = self._sample_from_logits_with_probs(
                spec_metadata.advanced_sampling_mode,
                flat_logits,
                temps,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset)
            flat_probs = self._uniform_padding_probs(flat_probs, spec_metadata,
                                                     num_contexts, batch_size,
                                                     K)
            # Scatter the K prob rows per gen request into its stable slot row.
            if spec_metadata.draft_probs is not None:
                assert spec_metadata.batch_slot_ids is not None, (
                    "batch_slot_ids must be populated before block draft prob "
                    "storage")
                gen_slot_ids = spec_metadata.batch_slot_ids[
                    num_contexts:batch_size]
                probs = flat_probs.reshape(num_gens, K, vocab)
                self._store_block_draft_probs(spec_metadata.draft_probs,
                                              gen_slot_ids, probs)
                spec_metadata.draft_probs_last_dim = vocab
        else:
            flat_tokens = self._sample_from_logits(
                spec_metadata.advanced_sampling_mode,
                flat_logits,
                temps,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset)

        return flat_tokens.reshape(num_gens, K).type(torch.int32)

    def write_context_onehot_draft_probs(self,
                                         spec_metadata,
                                         num_contexts,
                                         num_gens,
                                         draft_len,
                                         gen_vocab=None):
        """Write a one-hot draft-prob distribution (prob 1.0 at draft-vocab token
        id 0, the placeholder draft token) into each context request's stable
        slot row, so the row is a legal distribution when the context request
        becomes a generation request next iteration and rejection acceptance
        reads ``draft_probs[slot, :draft_len, :stored_vocab]``.

        Block workers (PARD/DFlash) do not draft context requests (they get a
        zero placeholder token), leaving their slot rows unwritten. Mixed
        iterations reuse the vocab width the gen scatter just set (``gen_vocab``);
        pure-context iterations have no gen logits, so use the buffer's full
        draft-vocab width and publish it via ``draft_probs_last_dim`` (acceptance
        next iter reads this scalar). No-op unless rejection is enabled and the
        slot-indexed buffers exist. Static shapes -> CUDA-graph safe.
        """
        if (num_contexts <= 0
                or not getattr(spec_metadata, "use_rejection_sampling", False)
                or spec_metadata.draft_probs is None):
            return
        ctx_slot_ids = spec_metadata.batch_slot_ids[:num_contexts]
        if num_gens > 0:
            onehot_vocab = gen_vocab  # matches the gen scatter's width
        else:
            onehot_vocab = spec_metadata.draft_probs_vocab_size
            spec_metadata.draft_probs_last_dim = onehot_vocab
        if getattr(spec_metadata, "context_onehot_index_fill", False):
            _fill_onehot_draft_prob_rows(spec_metadata.draft_probs,
                                         ctx_slot_ids, draft_len, onehot_vocab)
            return
        spec_metadata.draft_probs[ctx_slot_ids, :draft_len, :onehot_vocab] = 0.0
        spec_metadata.draft_probs[ctx_slot_ids, :draft_len, 0] = 1.0

    def sample_draft_tokens(self,
                            logits,
                            spec_metadata,
                            batch_size,
                            *,
                            num_contexts=0,
                            draft_step=None,
                            mapping_lm_head_tp=None,
                            out=None,
                            vocab_sharded: Optional[bool] = None):
        """Unified draft-token production entry for all one-model workers.

        Branches by logits rank: 3D ``[num_gens, K, vocab]`` is the block form
        (gen-only workers emitting all K positions in one forward, e.g.
        PARD/DFlash); 2D ``[num_tokens, vocab]`` is the per-step form
        (autoregressive workers called once per draft step, e.g. MTP/
        DraftTarget). ``draft_step`` applies only to the step form and
        ``num_contexts`` only to the block form. d2t is read from ``self._d2t``.
        ``vocab_sharded`` (greedy drafts only): the caller projected this
        rank's vocab shard of the draft head; None infers it from the width.

        In a mixed (context + generation) batch the block form receives
        gen-only logits (context requests draft from accepted tokens they do not
        have yet), so ``num_contexts`` slices the full-batch per-request metadata
        down to the gen segment. The step form receives full-batch logits
        (context requests draft from target hidden states already available), so
        no slicing is needed.

        ``out`` (int32 ``[num_tokens]``, optional, step form): the tokens are
        written there and ``out`` is returned; the greedy sampler writes it
        directly when there is no d2t map or LM-head TP gather.
        """
        is_block = logits.dim() == 3

        # Draft tokens use argmax unless rejection sampling is engaged for a
        # non-greedy batch. Rejection sampling is the only path that needs the
        # draft's stochastic proposal distribution (stored in draft_probs); every
        # other path (all-greedy, or non-greedy with strict/exact-match
        # acceptance) accepts a draft token only when it equals the target's
        # choice, and there argmax maximizes the acceptance rate (E[accept] =
        # max_i p_i >= sum_i p_i^2 = E[accept] for a stochastic draft). This
        # matches sglang/vLLM, which draft with argmax/top-k by default and apply
        # sampling params only on the target/acceptance side.
        advanced = spec_metadata.wants_advanced_draft_sampling
        tokens_out = None

        # All samplers below return tokens in draft-vocab space; d2t is applied
        # once after the branch.
        if not advanced:
            # greedy_sample_draft_with_tp_gather expects 2D [tokens, vocab];
            # flatten the block form and restore its shape (step form is 2D).
            batch_shape = logits.shape[:-1]
            if (out is not None and not is_block and self._d2t is None
                    and mapping_lm_head_tp is None and out.dtype == torch.int32
                    and out.is_contiguous() and out.numel() == logits.shape[0]):
                tokens_out = out
            flat_logits = logits.reshape(-1, logits.shape[-1])
            sampler_kwargs = {}
            if tokens_out is not None:
                sampler_kwargs["tokens_out"] = tokens_out
            if vocab_sharded is not None:
                sampler_kwargs["vocab_sharded"] = vocab_sharded
            tokens = self.greedy_sample_draft_with_tp_gather(
                flat_logits, spec_metadata, mapping_lm_head_tp,
                **sampler_kwargs)
            # The contract is that the sampler returns tokens_out; hold an
            # override that returned its own tensor to it.
            if tokens_out is not None and tokens is not tokens_out:
                tokens = self._tokens_into(tokens.reshape(-1), tokens_out)
            if mapping_lm_head_tp is None:
                tokens = tokens.reshape(batch_shape)
            # else: ADP+LM-head-TP (2D step form only) -- the sampler returned
            # this rank's own row segment, 1/tp_size of the stacked input rows,
            # so the input batch shape no longer applies. Keep as-is; the
            # caller trims the max_num_requests padding to token_count.
        else:
            # Advanced sampling gathers the vocab-sharded draft logits to full
            # vocab, then samples (scattering this step's proposal distribution
            # into draft_probs).
            logits = self.maybe_gather_sharded_draft_logits(
                logits, spec_metadata, mapping_lm_head_tp)
            if is_block:
                tokens = self.advanced_sample_draft_block(
                    logits, spec_metadata, num_contexts, batch_size)
                # With no d2t map the int64 widening only feeds the int32 cast
                # below (an identity on int32), which then returns the
                # sampler's fresh tokens as is.
                tail_int32 = (getattr(spec_metadata, "tail_bookkeep", False)
                              and tokens.dtype == torch.int32
                              and tokens.is_contiguous())
                if not (self._d2t is None and
                        (self._block_tokens_keep_int32 or tail_int32)):
                    tokens = tokens.long()
            else:
                tokens = self.advanced_sample_draft(logits,
                                                    spec_metadata,
                                                    batch_size,
                                                    draft_step=draft_step)

        # Map draft-vocab token ids to target vocab (no-op for shared vocab).
        if self._d2t is not None:
            tokens = self._d2t[tokens] + tokens

        tokens = tokens.type(torch.int32)
        if out is not None and tokens_out is None:
            out.copy_(tokens)
            return out
        return tokens

    def _execute_guided_decoder_if_present(self, logits):
        """Execute the guided decoder on the target logits, if configured.

        ``CapturableGuidedDecoder.execute`` drains its own CUDA host functions
        before returning (see ``_drain_host_functions``). Every one-engine
        drafter runs a draft forward immediately after this, and a host
        function still pending when that forward enters a GIL-holding native
        extension call deadlocks the rank.
        """
        if self.guided_decoder is not None:
            self.guided_decoder.execute(logits)

    def _rollback_guided_decoder_after_verify(self, num_accepted_tokens):
        """Restore the accepted grammar prefix after a one-shot draft step.

        ``execute`` advances every matcher through the golden token and the
        draft tokens the grammar accepts. Workers that draft through
        ``execute_draft_batch(draft_step=0)`` undo the rejected suffix there.
        Workers that draft in one shot never enter that loop, so they must
        roll back here; otherwise their matchers keep tokens the target
        rejected and the next target step masks from the wrong state.

        Call this after the native drafting kernels are enqueued: the
        rollback's host callbacks need the GIL, and a native call that
        synchronizes the stream while holding it would stall against them.
        """
        if self.guided_decoder is not None:
            self.guided_decoder.rollback_rejected_batch(num_accepted_tokens)

    def _prepare_next_new_tokens(self, accepted_tokens, next_draft_tokens,
                                 batch_indices_cuda, batch_size,
                                 num_accepted_tokens):
        """
        Prepare next_new_tokens for overlap scheduler support.

        Args:
            accepted_tokens: [batch_size, max_draft_len + 1] - Accepted tokens
            next_draft_tokens: [batch_size, runtime_draft_len] - Predicted draft tokens (NOT padded)
            batch_indices_cuda: Batch indices tensor
            batch_size: Number of requests
            num_accepted_tokens: [batch_size] - Number of accepted tokens per request

        Returns:
            next_new_tokens: [batch_size, runtime_draft_len + 1] - Input tokens for next iteration
        """
        next_new_tokens = accepted_tokens[batch_indices_cuda[:batch_size],
                                          num_accepted_tokens - 1].unsqueeze(1)
        next_new_tokens = torch.concat([next_new_tokens, next_draft_tokens],
                                       dim=1)
        return next_new_tokens

    def _prepare_context_input_ids(
        self,
        input_ids,
        num_ctx_tokens,
        gather_ids,
        accepted_tokens,
        num_contexts,
        prompt_lookahead_tokens=None,
    ):
        """
        Prepare context input IDs for draft model forward.
        Shifts input IDs left by 1 (``draft_prompt_lookahead == 1``), leaving one
        hole per request at the chunk's last position.

        Args:
            input_ids: Original input IDs tensor
            num_ctx_tokens: Number of context tokens
            gather_ids: Indices for placing accepted tokens (last token positions)
            accepted_tokens: [batch_size, max_draft_len + 1] - Accepted tokens
            num_contexts: Number of context requests
            prompt_lookahead_tokens: Optional immediate prompt token following
                each current context chunk. Shape: [max_num_requests].

        Returns:
            input_ids_ctx: Prepared context input IDs
        """
        if num_ctx_tokens > 0:
            input_prompt_ids = input_ids[:num_ctx_tokens]
            input_ids_ctx = torch.empty_like(input_prompt_ids,
                                             dtype=torch.int32,
                                             device="cuda")
            input_ids_ctx[:-1].copy_(input_prompt_ids[1:])
            context_tail_tokens = accepted_tokens[:num_contexts, 0]
            if prompt_lookahead_tokens is not None:
                lookahead_tokens = prompt_lookahead_tokens[:num_contexts]
                context_tail_tokens = torch.where(
                    lookahead_tokens != INVALID_PROMPT_LOOKAHEAD_TOKEN,
                    lookahead_tokens,
                    context_tail_tokens,
                )
            input_ids_ctx[gather_ids[:num_contexts]] = context_tail_tokens
            return input_ids_ctx
        else:
            return torch.empty(0, dtype=torch.int32, device="cuda")

    def get_draft_kv_cache_manager(self, resource_manager):
        """
        Get the draft KV cache manager if using separate KV cache layouts.
        """
        if self.use_separate_draft_kv_cache and resource_manager is not None:
            draft = resource_manager.get_resource_manager(
                ResourceManagerType.DRAFT_KV_CACHE_MANAGER)
            if draft is not None:
                return draft
        if resource_manager is not None:
            target = resource_manager.get_resource_manager(
                ResourceManagerType.KV_CACHE_MANAGER)
            get_view = getattr(target, "get_draft_kv_cache_view", None)
            if get_view is not None:
                return get_view()
        return None

    @contextmanager
    def draft_kv_cache_context(
            self,
            attn_metadata,
            draft_kv_cache_manager,
            enable_draft_locality_domain_forkjoin: bool = False):
        """
        Context manager for the draft sub-forward in one-engine speculative decoding.

        TRTLLM metadata temporarily swaps its manager and cache-layout-dependent
        buffers, including DSA indexer offsets and slot mappings.
        FlashInfer uses an independently planned metadata view because its page
        tables and kernel wrappers are manager-specific.

        When the caller opts in, keep fork-join/two-stream attention enabled.
        For separate-draft topology, also swap
        ``locality_domain_kv_cache_block_offsets`` to the draft cache's
        per-locality domain offsets so kernels address the draft KV layout.
        """

        # draft_kv_cache_manager is None if using two-engine speculative decoding
        # or not enabling separate draft KV cache.
        if (draft_kv_cache_manager is None
                or draft_kv_cache_manager is attn_metadata.kv_cache_manager):
            if (enable_draft_locality_domain_forkjoin or not getattr(
                    attn_metadata, 'locality_domain_enabled', False)):
                yield attn_metadata
                return
            # Draft workers that rewrite seq_lens/num_contexts in place (dynamic
            # trees) leave the per-domain splits stale; without an explicit
            # opt-in the draft sub-forward runs unpartitioned.
            attn_metadata.locality_domain_enabled = False
            try:
                yield attn_metadata
            finally:
                attn_metadata.locality_domain_enabled = True
            return

        from ..attention.backends.flashinfer import FlashInferAttentionMetadata
        if isinstance(attn_metadata, FlashInferAttentionMetadata):
            yield attn_metadata.get_draft_metadata(draft_kv_cache_manager)
            return

        if not isinstance(attn_metadata, TrtllmAttentionMetadata):
            yield attn_metadata
            return

        saved_state = prepare_attn_metadata_for_draft_replay(
            attn_metadata, draft_kv_cache_manager)
        saved_locality_attrs = []

        def patch_locality_metadata(name, value):
            saved_locality_attrs.append((name, getattr(attn_metadata, name)))
            setattr(attn_metadata, name, value)

        draft_manager_supports_locality_domain_forkjoin = getattr(
            draft_kv_cache_manager, 'fork_join_attn', False)
        using_separate_draft_cache = saved_state is not None
        try:
            if attn_metadata.locality_domain_enabled:
                if not enable_draft_locality_domain_forkjoin:
                    patch_locality_metadata('locality_domain_enabled', False)
                elif using_separate_draft_cache:
                    if draft_manager_supports_locality_domain_forkjoin:
                        draft_locality_domain_block_offsets = (
                            attn_metadata.
                            draft_locality_domain_kv_cache_block_offsets)
                        if draft_locality_domain_block_offsets is None:
                            raise RuntimeError(
                                "locality domain fork-join is enabled for the draft KV "
                                "cache, but draft_locality_domain_kv_cache_block_offsets "
                                "was not prepared.")
                        patch_locality_metadata(
                            'locality_domain_kv_cache_block_offsets',
                            draft_locality_domain_block_offsets)
                    else:
                        patch_locality_metadata('locality_domain_enabled',
                                                False)
            yield attn_metadata
        finally:
            for name, value in reversed(saved_locality_attrs):
                setattr(attn_metadata, name, value)
            restore_attn_metadata_after_draft_replay(attn_metadata, saved_state)

    def _sample_sharded_temperature(self, logits: torch.Tensor,
                                    temperatures: torch.Tensor) -> torch.Tensor:
        """Target tokens of a temperature-only batch from this rank's
        vocabulary shard of the logits.

        Gumbel-max over the shard + LL key exchange is an exact temperature
        sample (rows below GREEDY_TEMPERATURE_THRESHOLD stay greedy), in one
        launch. The seed is a device counter advanced inside the captured
        graph, so every step draws fresh noise; every rank replays the same
        graphs, so all ranks pass the same seed, as the exchange requires. A
        row's noise follows its batch position, not its request: such batches
        hold no seeded request (see _temperature_only).
        """
        from ..pyexecutor.sampler.ops.vanilla import \
            GREEDY_TEMPERATURE_THRESHOLD
        self._gumbel_seed.add_(1)
        return self.key_exchange.argmax_logits(
            logits,
            vocab_offset=self._target_head_mapping.tp_rank * logits.shape[-1],
            temperature=temperatures,
            seed=self._gumbel_seed,
            greedy_threshold=GREEDY_TEMPERATURE_THRESHOLD,
            channel=1)

    def _sample_tokens_for_batch(
        self,
        logits: torch.Tensor,
        spec_metadata: SpecMetadata,
        num_contexts: int,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Sample tokens from logits using per-request sampling parameters.
        Supports both greedy and non-greedy sampling.

        Args:
            logits: [num_tokens, vocab_size] - Logits to sample from, or their
                vocab shard as ``VocabShardedLogits`` when the worker selects
                tokens vocab-parallel for this batch's sampling mode
            spec_metadata: Metadata containing sampling parameters
            num_contexts: Number of context requests in the batch
            batch_size: Number of requests in the batch

        Returns:
            sampled_tokens: [num_tokens] - Sampled token ids
        """
        if isinstance(logits, VocabShardedLogits):
            return logits.select_tokens(spec_metadata)
        if not spec_metadata.is_all_greedy_sample:
            # Use logits.shape[0] directly: for PARD under CUDA graph capture
            # runtime_draft_len may reflect the PARD-max while the captured
            # graph was built for a shorter draft_len, causing a shape mismatch
            # in sample_from_logits_op (which is torch.compiled).
            num_tokens = logits.shape[0]

            temperatures = spec_metadata.temperatures[:num_tokens]
            if spec_metadata.sharded_target_logits:
                # Temperature-only batch: the logits are this rank's
                # vocabulary shard.
                return self._sample_sharded_temperature(logits, temperatures)
            top_ks = spec_metadata.top_ks[:num_tokens]
            top_ps = spec_metadata.top_ps[:num_tokens]
            min_ps = spec_metadata.min_ps[:num_tokens]

            # One row per logits row here, the same slice the per-token
            # sampling params above use.
            seed, offset = self._rng_state_per_token(spec_metadata, num_tokens)
            sampled_tokens = self._sample_from_logits(
                spec_metadata.advanced_sampling_mode,
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset)
        elif spec_metadata.sharded_target_logits:
            # The logits are this rank's vocabulary shard; global greedy
            # tokens, the same as torch.argmax over the gathered logits.
            sampled_tokens = self._sharded_argmax(logits)
        else:
            sampled_tokens = greedy_argmax(
                logits, small_rows=spec_metadata.is_cuda_graph)

        return sampled_tokens

    @staticmethod
    def _reject_watermark(spec_metadata: SpecMetadata) -> None:
        """Refuse a watermark on a sampling path that cannot commit it.

        A watermarked sample must be committed to the slot's context state by whoever accepts
        the tokens, which callers of ``_sample_tokens_for_batch`` do not do. Rejecting the
        configuration at the first forward (warmup or CUDA-graph capture) matters: a
        per-request check would run once, at capture, and a later watermarked request would
        replay the captured unwatermarked sampler.
        """
        if _watermark_active(spec_metadata):
            raise NotImplementedError(
                "this model's speculative sampling path does not support text watermarking: "
                "remove watermark_config")

    def _sample_tokens_and_watermark_plans(
        self,
        logits: torch.Tensor,
        spec_metadata: SpecMetadata,
        num_contexts: int,
        batch_size: int,
        draft_tokens: Optional[torch.Tensor] = None,
    ):
        """``_sample_tokens_for_batch`` for a batch that carries a watermark.

        Callers use it only when ``_watermark_active``; other batches keep calling
        ``_sample_tokens_for_batch``. ``draft_tokens`` ([num_gens, k]) are the drafts verified by the generation rows, whose
        logits rows follow the ``num_contexts`` context rows; None means one row per request.
        Returns the sampled tokens and, when a watermark is in play, the plans to hand to
        ``_commit_watermark`` once the accepted tokens are known (else None).
        """
        watermark_plans = None
        if isinstance(logits, VocabShardedLogits):
            # A sampled, watermarked row needs the whole distribution, not this rank's shard.
            if spec_metadata.is_all_greedy_sample:
                return logits.select_tokens(spec_metadata), None
            logits = logits.gather()
        if not spec_metadata.is_all_greedy_sample:
            # Use logits.shape[0] directly: for PARD under CUDA graph capture
            # runtime_draft_len may reflect the PARD-max while the captured
            # graph was built for a shorter draft_len, causing a shape mismatch
            # in sample_from_logits_op (which is torch.compiled).
            num_tokens = logits.shape[0]

            temperatures = spec_metadata.temperatures[:num_tokens]
            if spec_metadata.sharded_target_logits:
                # Temperature-only batch: the logits are this rank's
                # vocabulary shard.
                return self._sample_sharded_temperature(logits,
                                                        temperatures), None
            top_ks = spec_metadata.top_ks[:num_tokens]
            top_ps = spec_metadata.top_ps[:num_tokens]
            min_ps = spec_metadata.min_ps[:num_tokens]

            # One row per logits row here, the same slice the per-token
            # sampling params above use.
            seed, offset = self._rng_state_per_token(spec_metadata, num_tokens)
            sampled_tokens = self._sample_from_logits(
                spec_metadata.advanced_sampling_mode,
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset)
            # Rows of watermarked requests replace the ordinary draw by the keyed
            # Gumbel-max draw over the same filtered distribution.
            watermark_plans = self._plan_watermark(spec_metadata, num_contexts,
                                                   batch_size, draft_tokens)
            planned = [plan for plan in watermark_plans if plan is not None]
            seeds = torch.cat([(plan.seeds if plan.draw_seeds is None else
                                plan.draw_seeds).reshape(-1)
                               for plan in planned])
            active = torch.cat([plan.active.reshape(-1) for plan in planned])
            assert seeds.shape[0] == num_tokens, (
                "watermark windows do not match the sampled rows")
            probs = self._compute_probs_from_logits(
                spec_metadata.advanced_sampling_mode, logits, temperatures,
                top_ks, top_ps, min_ps)
            keyed = gumbel_sample_from_probs(probs, seeds, active)
            sampled_tokens = torch.where(active, keyed, sampled_tokens)
        elif spec_metadata.sharded_target_logits:
            # The logits are this rank's vocabulary shard; global greedy
            # tokens, the same as torch.argmax over the gathered logits.
            sampled_tokens = self._sharded_argmax(logits)
        else:
            sampled_tokens = greedy_argmax(
                logits, small_rows=spec_metadata.is_cuda_graph)

        return sampled_tokens, watermark_plans

    @staticmethod
    def _plan_watermark(spec_metadata: SpecMetadata,
                        num_contexts: int,
                        batch_size: int,
                        draft_tokens: Optional[torch.Tensor],
                        plan_contexts: bool = True):
        """Seeds for every position the batch samples: ``(first_plan, second_plan)``.

        With ``draft_tokens`` the context requests (one position each) and the generation
        requests (``1 + k`` positions each) are planned separately, in the order of their
        logits rows (``plan_contexts=False`` skips the contexts, for a caller that planned
        them already). Without drafts every request has one position and the first plan
        covers the whole batch.
        """
        if spec_metadata.is_ragged_verify:
            raise NotImplementedError(
                "text watermarking is not supported with ragged speculative verification"
            )
        handler = spec_metadata.watermark.handler
        slots = spec_metadata.batch_slot_ids[:batch_size]
        enabled = spec_metadata.watermark.enabled[:batch_size]
        if draft_tokens is None:
            return handler.plan(slots, enabled), None
        context_plan = generation_plan = None
        if num_contexts > 0 and plan_contexts:
            context_plan = handler.plan(slots[:num_contexts],
                                        enabled[:num_contexts])
        if batch_size > num_contexts:
            generation_plan = handler.plan(slots[num_contexts:],
                                           enabled[num_contexts:], draft_tokens)
        return context_plan, generation_plan

    @staticmethod
    def _commit_watermark(spec_metadata: SpecMetadata, watermark_plans,
                          accepted_tokens: torch.Tensor,
                          num_accepted_tokens: torch.Tensor, num_contexts: int,
                          batch_size: int, has_drafts: bool) -> None:
        """Advance the watermark context of every request by the tokens it accepted."""
        if watermark_plans is None:
            return
        handler = spec_metadata.watermark.handler
        first, second = watermark_plans
        if not has_drafts:
            # One position per request.
            handler.commit(first, accepted_tokens[:batch_size, :1],
                           num_accepted_tokens[:batch_size])
            return
        if first is not None:
            handler.commit(first, accepted_tokens[:num_contexts, :1],
                           num_accepted_tokens[:num_contexts])
        if second is not None:
            window = second.seeds.shape[1]
            handler.commit(second,
                           accepted_tokens[num_contexts:batch_size, :window],
                           num_accepted_tokens[num_contexts:batch_size])
