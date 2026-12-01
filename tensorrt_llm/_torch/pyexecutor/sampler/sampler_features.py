# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Small sampling features that do not warrant a module of their own.

Four groups, each self-contained and free of ``TorchSampler`` state:

* **Step indexing** -- ``_PackedStepIndexer`` / ``_UnpackedStepIndexer`` and
  their bases, translating between the packed layout the model emits (one row
  per generated token, variable per request) and the rectangular per-slot
  buffers the sampler scatters results into.
* **Stop criteria** -- the ``meet_*`` / ``handle_stop_criteria`` predicates
  deciding when a request is finished.
* **Logit adjustments** -- embedding bias and the fused greedy sampling kernel.
* **Async D2H** -- ``AsyncWorkerMixin`` (used by ``TorchSampler``), its
  private side-stream copier, and the ``SamplerEvent`` that bundles the
  resulting worker futures / CUDA events for callers to await.

Anything here that outgrows a few dozen lines, or acquires per-slot state of
its own, should move to its own module -- as beam search, penalties, token bans
and top-p decay already have.
"""

import enum
import math
import operator
import struct
import sys
from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent import futures
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, cast

import torch

from tensorrt_llm._utils import (
    CudaStreamScope,
    current_cuda_stream,
    nvtx_range,
    prefer_pinned,
    wait_event,
)
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.sampling_params import EmbeddingBias

from ..llm_request import LlmRequest
from .ops.triton import _SPARSE_BIAS_BLOCK, apply_sparse_embedding_bias
from .sampler_common import DEFAULT_BEAM_IDX

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

__all__ = [
    "AsyncWorkerMixin",
    "SamplerEvent",
    "_PackedStepIndexer",
    "_StepIndexTranslator",
    "_StridedStepIndexTranslator",
    "_UnpackedStepIndexer",
    "EmbeddingBiasCache",
    "check_stop_words_length",
    "fast_greedy_sample_kernel",
    "first_stop_reason",
    "handle_stop_criteria",
    "max_token_room",
    "meet_max_token_stop_criteria",
    "meet_stop_token_criteria",
    "scatter_new_tokens",
]

# --------------------------------------------------------------------------
# Step indexing
# --------------------------------------------------------------------------


# Helper class for _PackedStepIndexer and _UnpackedStepIndexer, facilitating the
# selection of memory locations of tokens associated with given sets of requests.
class _StepIndexTranslator(ABC):
    def __init__(
        self,
        *,
        num_steps: torch.Tensor,
        req_offsets: Optional[torch.Tensor] = None,
        max_steps: Optional[int] = None,
        index_dtype: Optional[torch.dtype] = None,
    ):
        """Build the index.

        Arguments:
            index_dtype: torch.dtype to use for indices (defaults to torch.int32).
            num_steps (index_dtype): Number of steps/tokens for each request
            req_offsets (index_dtype): Index offset at which the data for each request starts.
                                       If not provided, it is computed using calculate_request_offsets(),
                                       which assumes dense packing.
            max_steps (int): The largest value allowed to occur in num_steps.
                             If not provided, it is computed from num_steps.
        """
        if req_offsets is None:
            req_offsets, _ = self.calculate_request_offsets(num_steps)
        if max_steps is None:
            max_steps = cast(int, num_steps.max().item())
        self._index_map, self._index_mask = self._build_index(
            req_offsets=req_offsets,
            num_steps=num_steps,
            max_steps=max_steps,
            index_dtype=(index_dtype or torch.int32),
        )

    @staticmethod
    def calculate_request_offsets(
        req_num_steps: torch.Tensor,
        pin_memory: bool = False,
    ) -> tuple[torch.Tensor, int]:
        if req_num_steps.numel():
            req_offsets = torch.cumsum(req_num_steps, 0)
            sum_steps = int(req_offsets[-1].item())
            req_offsets_rolled = torch.empty_like(req_offsets, pin_memory=pin_memory)
            req_offsets_rolled[1:] = req_offsets[:-1]
            req_offsets_rolled[0] = 0
            req_offsets = req_offsets_rolled
        else:
            req_offsets = torch.empty_like(req_num_steps, pin_memory=pin_memory)
            sum_steps = 0
        return req_offsets, sum_steps

    def _build_index(
        self,
        req_offsets: torch.Tensor,
        num_steps: torch.Tensor,
        max_steps: int,
        index_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        steps_dim = torch.arange(max_steps, device=num_steps.device, dtype=index_dtype)
        valid_mask = steps_dim.unsqueeze(0) < num_steps.unsqueeze(-1)
        indices = self._compute_index_map(
            index_dtype=index_dtype,
            steps_dim=steps_dim,
            req_offsets=req_offsets,
        )
        # NB: steps_dim and req_offsets may have been overwritten by this point.
        return indices, valid_mask

    @abstractmethod
    def _compute_index_map(
        self,
        index_dtype: torch.dtype,
        steps_dim: torch.Tensor,
        req_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute full tensor index map.

        Should return a tensor of shape (len(num_steps), max_steps) containing the linear
        token index (index_dtype) corresponding to a given request and decoding step.
        Each row corresponds to a request (same ordering as 'req_offsets' and 'num_steps'),
        and the columns correspond to decoding steps 0, ..., num_steps[i]. Entries corresponding
        to decoding steps which are invalid for the given request are masked elsewhere within
        _StepIndexTranslator.

        This method is allowed to repurpose/overwrite 'steps_dim' and 'req_offsets'.

        Arguments:
            num_steps (index_dtype): Number of steps/tokens for each request
            req_offsets (index_dtype): Index offset at which the data for each request starts.
            steps_dim (index_dtype): arange(max_steps)
            index_dtype: torch.dtype to use for indices
        """

    def __getitem__(self, req_indices: Any) -> torch.Tensor:
        """Gather indices for a given set of requests.

        Arguments:
            req_indices: Any 1d torch-compatible indexing expression to select requests, corresponds
                         to the linear indices of the entries in 'num_steps' and 'req_offsets' (cf. __init__).
        Returns:
            Array of linear indices (index_dtype) selecting the tokens/steps associated
            with the requests identified by req_indices, in the same order as
            req_indices.
        """
        indices = self._index_map[req_indices].view(-1)
        mask = self._index_mask[req_indices].view(-1)
        # NB: Return value has dynamic shape (depends on mask nnz), which
        #     implies stream sync if CUDA is used.
        return indices[mask]


# Helper class for _PackedStepIndexer and _UnpackedStepIndexer, facilitating the
# selection of memory locations of tokens associated with given sets of requests,
# for memory layouts that can be parametrized via request offsets and step stride.
class _StridedStepIndexTranslator(_StepIndexTranslator):
    def __init__(
        self,
        *,
        num_steps: torch.Tensor,
        req_offsets: Optional[torch.Tensor] = None,
        max_steps: Optional[int] = None,
        index_dtype: Optional[torch.dtype] = None,
        step_stride: Optional[int] = None,
    ):
        """Build the index.

        Allows to specify a custom stride for steps dimension.

        Arguments:
            index_dtype: torch.dtype to use for indices (defaults to torch.int32).
            num_steps (index_dtype): Number of steps/tokens for each request
            req_offsets (index_dtype): Index offset at which the data for each request starts.
                                       If not provided, it is computed using calculate_request_offsets(),
                                       assuming dense packing of tokens (grouped by request). Overriding
                                       this also allows for "request major" indexing into rectangular
                                       tensors.
            max_steps (int): The largest value allowed to occur in num_steps.
                             If not provided, it is computed from 'num_steps'.
            step_stride: Additional stride to multiply 'steps_dim' with (defaults to 1). Allows,
                         e.g., "step major" indexing into rectangular tensors.
        """
        self._step_stride = step_stride
        super().__init__(
            num_steps=num_steps,
            req_offsets=req_offsets,
            max_steps=max_steps,
            index_dtype=index_dtype,
        )

    @override
    def _compute_index_map(
        self,
        index_dtype: torch.dtype,
        steps_dim: torch.Tensor,
        req_offsets: torch.Tensor,
    ) -> torch.Tensor:
        if self._step_stride is not None:
            steps_dim *= self._step_stride  # in-place OK
        return req_offsets.unsqueeze(-1) + steps_dim.unsqueeze(0)


# In sample_async(), each request contains a different number of output positions
# (a.k.a. 'steps') and 'logits_cuda' (and other tensors derived from it) packs those
# tokens into a single contiguous array, with the 'step' axis being the rapidly
# changing one.
#
# The class below builds an index to simplify selecting the linear indices of the
# tokens associated with a given set of requests.
#
# NB: Consider switching to torch.nested (cf. https://github.com/pytorch/pytorch/issues/80577)
class _PackedStepIndexer(_StridedStepIndexTranslator):
    def __init__(
        self,
        *,
        num_steps: torch.Tensor,
        req_offsets: Optional[torch.Tensor] = None,
        max_steps: Optional[int] = None,
        index_dtype: Optional[torch.dtype] = None,
    ):
        """Build the index.

        Arguments:
            index_dtype: torch.dtype to use for indices (defaults to torch.int32).
            num_steps (index_dtype): Number of steps/tokens for each request
            req_offsets (index_dtype): Index offset at which the data for each request starts.
                                       If not provided, it is computed using calculate_request_offsets().
            max_steps (int): The largest value allowed to occur in num_steps.
                             If not provided, it is computed from 'num_steps'.
        """
        super().__init__(
            num_steps=num_steps,
            req_offsets=req_offsets,
            max_steps=max_steps,
            index_dtype=index_dtype,
        )


# After gathering results with _PackedStepIndexer in TorchSampler._sample_batched_by_strategy,
# they need to be scattered into result buffers in TorchSampler._unbatch_sampling_results.
# This helper class provides the translation from linear packed request + step/token indices
# to unpacked / rectangular-tensor (but still linearized) request + step/token indices.
#
# NB: Consider switching to torch.nested (cf. https://github.com/pytorch/pytorch/issues/80577)
class _UnpackedStepIndexer(_StridedStepIndexTranslator):
    class DimOrder(enum.Enum):
        SLOT_MAJOR = enum.auto()
        STEP_MAJOR = enum.auto()

    def __init__(
        self,
        *,
        seq_slots: torch.Tensor,
        num_steps: torch.Tensor,
        dim_order: DimOrder = DimOrder.SLOT_MAJOR,
        steps_dim_size: int,
        slots_dim_size: Optional[int] = None,
        index_dtype: Optional[torch.dtype] = None,
    ):
        """Build the index.

        Arguments:
            index_dtype: torch.dtype to use for indices (defaults to torch.int32).
            seq_slots (index_dtype): Request indices in unpacked tensor, enumerated in packed tensor
                                     request order.
            num_steps (index_dtype): Number of steps/tokens for each request
            dim_order: Memory layout of indexed tensor.
            steps_dim_size (int): The extent of the step dimension in the unpacked tensor.
            slots_dim_size (int): The extent of the slot dimension in the unpacked tensor.
                                  Required if dim_order is DimOrder.STEP_MAJOR.
        """
        if dim_order is self.DimOrder.SLOT_MAJOR:
            super().__init__(
                num_steps=num_steps,
                req_offsets=(steps_dim_size * seq_slots),
                max_steps=steps_dim_size,
                index_dtype=index_dtype,
            )
        elif dim_order is self.DimOrder.STEP_MAJOR:
            if slots_dim_size is None:
                raise ValueError("slots_dim_size required for step-major order")
            super().__init__(
                num_steps=num_steps,
                req_offsets=seq_slots,  # no need for stride here
                max_steps=steps_dim_size,
                index_dtype=index_dtype,
                step_stride=slots_dim_size,
            )
        else:
            raise ValueError(f"Invalid dim_order: {dim_order}")


# --------------------------------------------------------------------------
# Stop criteria
# --------------------------------------------------------------------------


def meet_max_token_stop_criteria(
    request: LlmRequest, max_seq_len: int, beam_idx: int = DEFAULT_BEAM_IDX
) -> bool:
    num_tokens = request.get_num_tokens(beam_idx)
    # Wrap in bool(): the operands come from C++ bindings (get_num_tokens,
    # py_orig_prompt_len, py_max_new_tokens) and are Any-typed, so the
    # comparison expression is inferred as Any rather than bool.
    return bool(
        (num_tokens - request.py_orig_prompt_len >= request.py_max_new_tokens)
        or (num_tokens >= max_seq_len)
    )


def max_token_room(request: LlmRequest, max_seq_len: int, beam_idx: int = DEFAULT_BEAM_IDX) -> int:
    """How many more tokens ``request`` can take before ``meet_max_token_stop_criteria``.

    Its ``n``-th new token meets it exactly when ``n >=`` this value, read before the first.
    """
    num_tokens = request.get_num_tokens(beam_idx)
    return cast(
        int,
        min(
            request.py_max_new_tokens - (num_tokens - request.py_orig_prompt_len),
            max_seq_len - num_tokens,
        ),
    )


def meet_stop_token_criteria(
    request: LlmRequest, new_token: int, beam_idx: int = DEFAULT_BEAM_IDX
) -> bool:
    if request.py_stop_words_list:
        assert isinstance(request.py_stop_words_list, list), (
            "request.py_stop_words_list should be a list"
        )
        stop_words_list = request.py_stop_words_list

        # Fast path: all stop words are single tokens
        if all(len(word) == 1 for word in stop_words_list):
            return any(word[0] == new_token for word in stop_words_list)

        # Slow path: at least one multi-token stop word exists
        tokens = request.get_tokens(beam_idx)
        for stop_word in stop_words_list:
            if len(stop_word) > len(tokens):
                continue
            if tokens[-len(stop_word) :] == stop_word:
                return True
    return False


def handle_stop_criteria(
    request: LlmRequest, new_token: int, *, max_seq_len: int, beam_idx: int
) -> bool:
    """Handle stop criteria and set appropriate finish reasons and state.
    Returns True if generation should stop."""
    if new_token == request.py_end_id:
        request.finish_by(FinishReason.END_ID, beam_idx)
        return True

    if meet_max_token_stop_criteria(request, max_seq_len, beam_idx):
        request.finish_by(FinishReason.LENGTH, beam_idx)
        return True

    if meet_stop_token_criteria(request, new_token, beam_idx):
        request.finish_by(FinishReason.STOP_WORDS, beam_idx)
        return True

    return False


def first_stop_reason(
    request: LlmRequest,
    new_token: int,
    *,
    num_generated_tokens: int,
    num_tokens: int,
    max_seq_len: Optional[int],
    stop_word_history: Callable[[int], list[int]],
) -> Optional[FinishReason]:
    """The reason ``new_token`` ends ``request``, without appending it.

    Applies the checks of ``handle_stop_criteria`` in its order: END_ID,
    LENGTH, STOP_WORDS. Meant for a token checked outside the per-step
    sampler path, which keeps its own inlined checks.

    Args:
        request: The request ``new_token`` would extend.
        new_token: The token to check.
        num_generated_tokens: Generated tokens, ``new_token`` included.
        num_tokens: Sequence length, ``new_token`` included.
        max_seq_len: The engine's sequence length limit; None leaves it
            unchecked.
        stop_word_history: Returns the last ``n`` tokens before
            ``new_token``; called only when a multi-token stop word needs
            them.

    Returns:
        The finish reason, or None if ``new_token`` does not end the request.
    """
    if new_token == request.py_end_id:
        return FinishReason.END_ID
    if num_generated_tokens >= request.py_max_new_tokens or (
        max_seq_len is not None and num_tokens >= max_seq_len
    ):
        return FinishReason.LENGTH
    stop_words = request.py_stop_words_list
    if not stop_words:
        return None
    if all(len(word) == 1 for word in stop_words):
        matched = any(word[0] == new_token for word in stop_words)
    else:
        tokens = list(stop_word_history(max(len(word) for word in stop_words) - 1))
        tokens.append(new_token)
        matched = any(
            len(word) <= len(tokens) and tokens[-len(word) :] == word for word in stop_words
        )
    return FinishReason.STOP_WORDS if matched else None


def check_stop_words_length(request: LlmRequest) -> bool:
    """Check if the stop words length is greater than 1"""
    # TODO: cache this on the request (e.g. as `request._py_has_multi_token_stop_words`)
    # so we don't recompute it per step from `py_stop_words_list`.
    if request.py_stop_words_list is not None:
        return any(len(word) > 1 for word in request.py_stop_words_list)
    return False


# --------------------------------------------------------------------------
# Logit adjustments
# --------------------------------------------------------------------------


def scatter_new_tokens(
    next_tokens: torch.Tensor,
    new_tokens_cuda: torch.Tensor,
    batch_dest_indices: torch.Tensor,
    max_beam_width: int,
) -> None:
    """Scatter one sampled token per row into the new-tokens buffer, in place.

    Every beam of a slot receives the same token: the tiers that use this sample
    a single token per request, so the beam dimension is a broadcast rather than
    a per-beam result. Pure device work, hence safe under CUDA graph capture.
    """
    batch_dest_indices_expanded = batch_dest_indices.unsqueeze(1).expand(-1, max_beam_width)
    next_tokens_expanded = next_tokens.unsqueeze(1).expand(-1, max_beam_width)
    new_tokens_cuda.view(-1, *new_tokens_cuda.shape[2:]).scatter_(
        0, batch_dest_indices_expanded, next_tokens_expanded
    )


@nvtx_range("fast_greedy_sample_kernel")
def fast_greedy_sample_kernel(
    logits_cuda: torch.Tensor,
    new_tokens_cuda: torch.Tensor,
    batch_dest_indices: torch.Tensor,
    max_beam_width: int,
) -> torch.Tensor:
    """Applies fast greedy sampling to the logits.

    Performs argmax and scatters tokens into the output buffer. All operations
    are in-place.
    """
    # Simple argmax for greedy sampling
    next_tokens = torch.argmax(logits_cuda, dim=-1).to(dtype=new_tokens_cuda.dtype)

    # Scatter tokens into output buffer
    scatter_new_tokens(next_tokens, new_tokens_cuda, batch_dest_indices, max_beam_width)
    return next_tokens


def embedding_bias_overflow_threshold(dtype: torch.dtype | None) -> float:
    """Return the smallest non-negative float64 magnitude that rounds to ``inf`` in ``dtype``.

    Under IEEE-754 round-to-nearest-even, ``finfo.max`` has an all-ones significand (odd
    LSB), so the exact tie ``finfo.max + 0.5 * ulp(finfo.max)`` rounds up to ``inf`` while
    strictly smaller magnitudes convert to finite values. Returns ``math.inf`` for
    ``float64`` or when ``dtype`` is unknown (preserving finite values until observed).
    """
    if dtype is None or dtype == torch.float64:
        return math.inf
    info = torch.finfo(dtype)
    top_pow2 = math.ldexp(1.0, int(math.floor(math.log2(info.max))))
    return top_pow2 * (2.0 - 0.5 * info.eps)


_FLOAT32_OVERFLOW_THRESHOLD = embedding_bias_overflow_threshold(torch.float32)


def validate_embedding_bias_max_abs(
    max_abs_val: float,
    *,
    overflow_threshold: float,
    value_dtype: torch.dtype = torch.float32,
) -> float:
    """Validate a request's maximum bias magnitude against ``value_dtype`` and target overflow.

    For ``float32`` storage (used for FP32/FP16/BF16 logits), checking
    ``round_f32(max_i |v_i|)`` once per request is exact because IEEE-754 ``float32``
    rounding is monotonically non-decreasing in magnitude. For ``float64`` storage, Python
    ``float`` is already IEEE-754 ``float64`` so no narrowing occurs.
    """
    if not math.isfinite(max_abs_val):
        raise ValueError("Embedding bias values must be finite")
    if value_dtype == torch.float64:
        if max_abs_val >= overflow_threshold:
            raise ValueError("Embedding bias values must be finite")
        return max_abs_val
    if max_abs_val >= _FLOAT32_OVERFLOW_THRESHOLD:
        raise ValueError("Embedding bias values must be finite")
    f32_max_abs = struct.unpack("<f", struct.pack("<f", max_abs_val))[0]
    if f32_max_abs >= overflow_threshold:
        raise ValueError("Embedding bias values must be finite")
    return f32_max_abs


@dataclass(slots=True)
class _CachedBiasPayload:
    indices: torch.Tensor
    values: torch.Tensor
    idx_ptr: int
    val_ptr: int
    length: int
    max_idx: int
    max_abs_val: float
    alloc_stream_id: int
    upload_event: torch.cuda.Event
    is_fp64: bool
    recorded_streams: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _MetaRingSlot:
    buf: torch.Tensor
    done_event: torch.cuda.Event
    alloc_stream_id: int
    last_stream_id: int | None = None
    recorded_streams: set[int] = field(default_factory=set)


class EmbeddingBiasCache:
    """Sparse, deduplicated CUDA cache for per-request embedding biases.

    Each distinct ``EmbeddingBias`` owns an independent contiguous
    ``(indices: int32, values: float32 or float64)`` CUDA tensor pair allocated lazily on
    first use (pre-staged per request at admission via ``prepare_request`` so
    an allocation OOM preserves live payloads in the cache and lets admission
    reject the incoming request). Per-launch metadata is copied into a lazily
    pre-allocated stream-event-gated ring of device workspaces (allocated with
    the first biased payload and freed when the cache empties) so steady-state
    ``apply_bias`` within ``max_meta_rows`` performs zero device allocations
    and concurrent slot rebinding on another stream cannot overwrite metadata
    read by an in-flight kernel. Live requests keep their payloads pinned by
    reference count across both active sampling and recompute pauses; inactive
    payloads are evicted in LRU order whenever total cached entries or inactive
    distinct biases exceed their inactive-eviction thresholds, without copying
    surviving biases or allocating GPU memory during request release.
    """

    # Inactive-eviction thresholds on total cached sparse entries (~8 MiB at
    # int32 + float32) and inactive distinct biases retained for reuse across
    # consecutive requests. Live payloads remain pinned while referenced.
    _MAX_CACHED_ENTRIES = 1 << 20
    _MAX_CACHED_BIASES = 256
    _META_RING_SLOTS = 2

    @staticmethod
    def _storage_value_dtype(logit_dtype: torch.dtype | None) -> torch.dtype:
        return (
            torch.float64 if logit_dtype is None or logit_dtype == torch.float64 else torch.float32
        )

    def __init__(
        self,
        *,
        logit_dtype: torch.dtype | None = None,
        vocab_size: int | None = None,
        max_seq_slots: int,
        device: torch.device,
        max_meta_rows: int | None = None,
        max_cached_entries: int = _MAX_CACHED_ENTRIES,
        max_cached_biases: int = _MAX_CACHED_BIASES,
    ):
        """Initialize an empty lazy embedding-bias cache.

        Args:
            logit_dtype: Expected floating-point dtype of the logits tensor, or ``None`` to bind
                on the first ``apply_bias`` call (values are stored in ``float64`` when
                ``logit_dtype`` is ``None`` or ``float64`` and ``float32`` otherwise).
            vocab_size: Unpadded vocabulary width of the logits tensor's last dimension, or
                ``None`` to bind on the first ``apply_bias`` call.
            max_seq_slots: Upper bound on request sequence slot indices (``[0, max_seq_slots)``).
            device: Target CUDA device for cached bias payloads.
            max_meta_rows: Row capacity for each pre-allocated per-launch metadata ring slot;
                defaults to ``max_seq_slots``.
            max_cached_entries: Inactive-eviction entry threshold across cached sparse entries;
                must be positive. Live referenced biases are never evicted.
            max_cached_biases: Maximum number of unreferenced (inactive) distinct biases retained
                in LRU order for reuse; must be positive.
        """
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError(f"EmbeddingBiasCache requires a CUDA device, got {resolved_device}")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        if vocab_size is not None and vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if max_seq_slots <= 0:
            raise ValueError(f"max_seq_slots must be positive, got {max_seq_slots}")
        resolved_meta_rows = max_seq_slots if max_meta_rows is None else max_meta_rows
        if resolved_meta_rows <= 0:
            raise ValueError(f"max_meta_rows must be positive, got {resolved_meta_rows}")
        if max_cached_entries <= 0:
            raise ValueError(f"max_cached_entries must be positive, got {max_cached_entries}")
        if max_cached_biases <= 0:
            raise ValueError(f"max_cached_biases must be positive, got {max_cached_biases}")

        self._device = resolved_device
        self._logit_dtype = logit_dtype
        self._vocab_size = vocab_size
        self._max_seq_slots = max_seq_slots
        self._max_meta_rows = resolved_meta_rows
        self._max_cached_entries = max_cached_entries
        self._max_cached_biases = max_cached_biases

        self._next_bias_id = 0
        self._total_entries = 0

        # Pre-allocated stream-event-gated ring of [5, max_meta_rows] int64 metadata
        # workspaces; created lazily with the first biased payload so unbiased steps
        # allocate zero GPU memory and cleared when all cached payloads are evicted.
        self._meta_ring: list[_MetaRingSlot] = []

        # Content deduplication maps EmbeddingBias -> bias_id only on cache misses so
        # steady-state steps never hash or compare large bias tuples.
        self._bias_payloads: dict[int, _CachedBiasPayload] = {}
        self._num_fp64_payloads = 0
        self._bias_to_id: dict[EmbeddingBias, int] = {}
        self._id_to_bias: dict[int, EmbeddingBias] = {}

        # Requests pre-staged at admission or preserved across recompute pauses:
        # request_id -> bias_id.
        self._admitted_requests: dict[int, int] = {}
        # Requests marked to retain admitted bias ownership across the next release_request call.
        self._paused_requests: set[int] = set()
        # Slots can be reused, but request_id is quasi unique (cf. MIN_GLOBAL_ID).
        # Tracks (request_id, bias_id) per slot without retaining per-slot tuple copies.
        self._slot_to_request: dict[int, tuple[int, int]] = {}
        # Reference count of active owners (admitted + bound slots) per bias_id (present iff > 0),
        # and LRU-ordered inactive bias_ids eligible for immediate eviction.
        self._bias_refcounts: dict[int, int] = {}
        self._inactive_bias_ids: OrderedDict[int, int] = OrderedDict()

    def _validate_slot(self, seq_slot: int | None) -> int:
        if seq_slot is None or seq_slot < 0 or seq_slot >= self._max_seq_slots:
            raise ValueError(
                f"Embedding bias sequence slot must be in [0, {self._max_seq_slots - 1}], "
                f"got {seq_slot}"
            )
        return seq_slot

    def _is_cached(self, req: LlmRequest) -> bool:
        # NB: LlmRequest.py_request_id is set from .request_id, which is an integer.
        entry = self._slot_to_request.get(req.py_seq_slot)
        return entry is not None and entry[0] == req.py_request_id

    def _inc_bias_ref(self, bias_id: int) -> None:
        prev = self._bias_refcounts.get(bias_id, 0)
        self._bias_refcounts[bias_id] = prev + 1
        if prev == 0:
            self._inactive_bias_ids.pop(bias_id, None)

    def _dec_bias_ref(self, bias_id: int) -> None:
        prev = self._bias_refcounts[bias_id]
        if prev == 1:
            del self._bias_refcounts[bias_id]
            self._inactive_bias_ids[bias_id] = self._bias_payloads[bias_id].length
        else:
            self._bias_refcounts[bias_id] = prev - 1

    def _evict_inactive(self, *, force_all: bool = False) -> None:
        """Drop LRU inactive payloads without GPU allocation or copying live biases."""
        while self._inactive_bias_ids and (
            force_all
            or self._total_entries > self._max_cached_entries
            or len(self._inactive_bias_ids) > self._max_cached_biases
        ):
            evicted_id, evicted_len = self._inactive_bias_ids.popitem(last=False)
            evicted_payload = self._bias_payloads.pop(evicted_id)
            if evicted_payload.is_fp64:
                self._num_fp64_payloads -= 1
            evicted_bias = self._id_to_bias.pop(evicted_id)
            del self._bias_to_id[evicted_bias]
            self._total_entries -= evicted_len
        if not self._bias_payloads and self._meta_ring:
            self._meta_ring.clear()

    def _allocate_meta_ring(self) -> list[_MetaRingSlot]:
        """Allocate contiguous 1-D metadata ring buffers without mutating ``self._meta_ring``."""
        if self._meta_ring:
            return self._meta_ring
        alloc_stream_id = torch.cuda.current_stream(self._device).cuda_stream
        with torch.inference_mode(False):
            return [
                _MetaRingSlot(
                    buf=torch.empty(
                        5 * self._max_meta_rows, dtype=torch.int64, device=self._device
                    ),
                    done_event=torch.cuda.Event(),
                    alloc_stream_id=alloc_stream_id,
                )
                for _ in range(self._META_RING_SLOTS)
            ]

    def _bind_slot(self, seq_slot: int, request_id: int, bias_id: int) -> None:
        admitted_bias_id = self._admitted_requests.pop(request_id, None)
        old_entry = self._slot_to_request.get(seq_slot)
        if old_entry is not None:
            old_bias_id = old_entry[1]
            if old_bias_id == bias_id:
                self._slot_to_request[seq_slot] = (request_id, bias_id)
                if admitted_bias_id is not None:
                    self._dec_bias_ref(admitted_bias_id)
                return
            self._dec_bias_ref(old_bias_id)
        self._slot_to_request[seq_slot] = (request_id, bias_id)
        if admitted_bias_id == bias_id:
            # Transfer the existing admission reference directly to the slot binding.
            return
        if admitted_bias_id is not None:
            self._dec_bias_ref(admitted_bias_id)
        self._inc_bias_ref(bias_id)

    def release_slot(self, seq_slot: int, *, request_id: int | None = None) -> None:
        """Drop any cached bias association for ``seq_slot`` without allocating GPU memory."""
        if request_id is not None:
            admitted_bias_id = self._admitted_requests.pop(request_id, None)
            if admitted_bias_id is not None:
                self._dec_bias_ref(admitted_bias_id)
        entry = self._slot_to_request.get(seq_slot)
        if entry is None:
            if request_id is not None:
                self._evict_inactive()
            return
        if request_id is not None and entry[0] != request_id:
            self._evict_inactive()
            return
        del self._slot_to_request[seq_slot]
        self._dec_bias_ref(entry[1])
        self._evict_inactive()

    def pause_request(self, request_id: int, *, seq_slot: int | None = None) -> None:
        """Preserve ``request_id``'s bias across its upcoming pause/recompute resource release."""
        self._paused_requests.add(request_id)
        if seq_slot is not None:
            entry = self._slot_to_request.get(seq_slot)
            if entry is not None and entry[0] == request_id:
                del self._slot_to_request[seq_slot]
                if request_id in self._admitted_requests:
                    self._dec_bias_ref(entry[1])
                else:
                    # Transfer the live slot reference back to admission ownership.
                    self._admitted_requests[request_id] = entry[1]

    def release_request(self, request_id: int, *, seq_slot: int | None = None) -> None:
        """Drop or pause bias ownership for ``request_id`` without allocating GPU memory."""
        if request_id in self._paused_requests:
            self._paused_requests.discard(request_id)
            if seq_slot is not None:
                entry = self._slot_to_request.get(seq_slot)
                if entry is not None and entry[0] == request_id:
                    del self._slot_to_request[seq_slot]
                    if request_id in self._admitted_requests:
                        self._dec_bias_ref(entry[1])
                    else:
                        self._admitted_requests[request_id] = entry[1]
            return
        if seq_slot is not None:
            self.release_slot(seq_slot, request_id=request_id)
            return
        admitted_bias_id = self._admitted_requests.pop(request_id, None)
        if admitted_bias_id is not None:
            self._dec_bias_ref(admitted_bias_id)
            self._evict_inactive()

    def _validate_bias_entries(
        self,
        req_bias: EmbeddingBias,
        *,
        overflow_threshold: float,
        value_dtype: torch.dtype,
    ) -> tuple[EmbeddingBias, list[int], list[float], int, float]:
        """Validate every ``(idx, val)`` pair before cache lookup or upload."""
        norm_pairs: list[tuple[int, float]] = []
        indices: list[int] = []
        values: list[float] = []
        max_idx = -1
        max_abs_val = 0.0
        vocab_size = self._vocab_size
        for logit_idx, bias_value in req_bias:
            if isinstance(logit_idx, bool):
                raise ValueError("Embedding bias token indices must be integers, not bool")
            if type(logit_idx) is int:
                norm_idx = logit_idx
            else:
                try:
                    norm_idx = operator.index(logit_idx)
                except TypeError as e:
                    raise ValueError(
                        f"Embedding bias token indices must be integers, got {logit_idx!r}"
                    ) from e
            if norm_idx < 0 or (vocab_size is not None and norm_idx >= vocab_size):
                if vocab_size is not None:
                    raise ValueError(f"Embedding bias index must be in [0, {vocab_size - 1}]")
                raise ValueError("Embedding bias index must be non-negative")
            norm_val = float(bias_value)
            abs_val = abs(norm_val)
            if not math.isfinite(norm_val) or abs_val >= overflow_threshold:
                raise ValueError("Embedding bias values must be finite")
            if norm_idx > max_idx:
                max_idx = norm_idx
            if abs_val > max_abs_val:
                max_abs_val = abs_val
            norm_pairs.append((norm_idx, norm_val))
            indices.append(norm_idx)
            values.append(norm_val)
        max_abs_val = validate_embedding_bias_max_abs(
            max_abs_val, overflow_threshold=overflow_threshold, value_dtype=value_dtype
        )
        return tuple(norm_pairs), indices, values, max_idx, max_abs_val

    def _upload_payloads(
        self,
        new_biases: list[tuple[EmbeddingBias, int, int, float]],
        flat_indices: list[int],
        flat_values: list[float],
        *,
        value_dtype: torch.dtype,
    ) -> list[tuple[EmbeddingBias, int, _CachedBiasPayload]]:
        """Upload new payloads into independent ``(int32, value_dtype)`` CUDA buffers."""
        alloc_stream = torch.cuda.current_stream(self._device)
        alloc_stream_id = alloc_stream.cuda_stream
        uploaded: list[tuple[EmbeddingBias, int, _CachedBiasPayload]] = []
        if not new_biases:
            return uploaded

        with torch.inference_mode(False):
            indices_host = torch.tensor(flat_indices, pin_memory=prefer_pinned(), dtype=torch.int32)
            values_host = torch.tensor(flat_values, pin_memory=prefer_pinned(), dtype=value_dtype)
            is_fp64 = value_dtype == torch.float64
            offset = 0
            for bias, bias_id, max_idx, max_abs_val in new_biases:
                length = len(bias)
                idx_buf = torch.empty(length, dtype=torch.int32, device=self._device)
                val_buf = torch.empty(length, dtype=value_dtype, device=self._device)
                idx_buf.copy_(indices_host[offset : offset + length], non_blocking=True)
                val_buf.copy_(values_host[offset : offset + length], non_blocking=True)
                upload_event = torch.cuda.Event()
                upload_event.record(alloc_stream)
                uploaded.append(
                    (
                        bias,
                        bias_id,
                        _CachedBiasPayload(
                            indices=idx_buf,
                            values=val_buf,
                            idx_ptr=idx_buf.data_ptr(),
                            val_ptr=val_buf.data_ptr(),
                            length=length,
                            max_idx=max_idx,
                            max_abs_val=max_abs_val,
                            alloc_stream_id=alloc_stream_id,
                            upload_event=upload_event,
                            is_fp64=is_fp64,
                        ),
                    )
                )
                offset += length
        return uploaded

    def prepare_request(self, req: LlmRequest, *, logit_dtype: torch.dtype | None = None) -> None:
        """Pre-allocate and pin a request's bias payload and launch workspace at admission.

        Called per incoming request during synchronized admission so an OOM under
        live-bias memory pressure preserves existing live payloads in the cache
        and lets admission reject only the incoming request (subsequent cross-rank
        progress and error delivery remain subject to the executor's distributed
        transport). When ``logit_dtype`` is not yet known, values are staged in
        ``float64`` at admission so first-step observation requires zero GPU
        re-allocation and preserves full FP64 precision and range.
        """
        req_bias = req.py_embedding_bias
        if not req_bias:
            return
        req_id = req.py_request_id
        if req_id in self._admitted_requests:
            return
        effective_dtype = self._logit_dtype or logit_dtype
        value_dtype = self._storage_value_dtype(effective_dtype)
        overflow_threshold = embedding_bias_overflow_threshold(effective_dtype)
        norm_bias, indices, values, max_idx, max_abs_val = self._validate_bias_entries(
            req_bias, overflow_threshold=overflow_threshold, value_dtype=value_dtype
        )
        meta_ring: list[_MetaRingSlot] = self._meta_ring
        uploaded: list[tuple[EmbeddingBias, int, _CachedBiasPayload]] = []
        bias_id = self._next_bias_id
        for attempt in range(2):
            existing_id = self._bias_to_id.get(norm_bias)
            try:
                meta_ring = self._allocate_meta_ring()
                if existing_id is not None:
                    self._meta_ring = meta_ring
                    self._admitted_requests[req_id] = existing_id
                    self._inc_bias_ref(existing_id)
                    self._evict_inactive()
                    return
                bias_id = self._next_bias_id
                uploaded = self._upload_payloads(
                    [(norm_bias, bias_id, max_idx, max_abs_val)],
                    indices,
                    values,
                    value_dtype=value_dtype,
                )
                break
            except torch.OutOfMemoryError:
                if attempt == 0 and self._inactive_bias_ids:
                    self._evict_inactive(force_all=True)
                    continue
                raise

        self._meta_ring = meta_ring
        for bias, bid, payload in uploaded:
            self._bias_payloads[bid] = payload
            if payload.is_fp64:
                self._num_fp64_payloads += 1
            self._bias_to_id[bias] = bid
            self._id_to_bias[bid] = bias
            self._total_entries += payload.length
        self._next_bias_id = bias_id + 1
        self._admitted_requests[req_id] = bias_id
        self._inc_bias_ref(bias_id)
        self._evict_inactive()

    def _update(
        self,
        req_slots: list[tuple[LlmRequest, int]],
        *,
        overflow_threshold: float,
        value_dtype: torch.dtype,
    ) -> None:
        reqs_needing_update: list[tuple[LlmRequest, int]] = []
        for req, seq_slot in req_slots:
            if not self._is_cached(req):
                reqs_needing_update.append((req, seq_slot))

        if not reqs_needing_update:
            return

        # Plan and validate all misses locally before allocating or mutating state,
        # so an invalid bias or allocation failure leaves the cache untouched.
        meta_ring: list[_MetaRingSlot] = self._meta_ring
        uploaded: list[tuple[EmbeddingBias, int, _CachedBiasPayload]] = []
        req_bias_ids: list[tuple[LlmRequest, int, int]] = []
        next_bias_id = self._next_bias_id
        for attempt in range(2):
            pending_bias_to_id: dict[EmbeddingBias, int] = {}
            next_bias_id = self._next_bias_id
            new_biases: list[tuple[EmbeddingBias, int, int, float]] = []
            req_bias_ids = []
            flat_indices: list[int] = []
            flat_values: list[float] = []

            for req, seq_slot in reqs_needing_update:
                admitted_id = self._admitted_requests.get(req.py_request_id)
                if admitted_id is not None:
                    payload = self._bias_payloads[admitted_id]
                    if self._vocab_size is not None and payload.max_idx >= self._vocab_size:
                        raise ValueError(
                            f"Embedding bias index must be in [0, {self._vocab_size - 1}]"
                        )
                    validate_embedding_bias_max_abs(
                        payload.max_abs_val,
                        overflow_threshold=overflow_threshold,
                        value_dtype=value_dtype,
                    )
                    req_bias_ids.append((req, seq_slot, admitted_id))
                    continue

                req_bias = req.py_embedding_bias
                assert req_bias is not None
                # Validate index types and value finiteness before dictionary lookup so
                # non-int indices like True or 1.0 cannot reuse a cached int entry.
                norm_bias, indices, values, max_idx, max_abs_val = self._validate_bias_entries(
                    req_bias, overflow_threshold=overflow_threshold, value_dtype=value_dtype
                )
                existing_id = self._bias_to_id.get(norm_bias)
                if existing_id is not None:
                    bias_id = existing_id
                elif norm_bias in pending_bias_to_id:
                    bias_id = pending_bias_to_id[norm_bias]
                else:
                    flat_indices.extend(indices)
                    flat_values.extend(values)
                    bias_id = next_bias_id
                    next_bias_id += 1
                    pending_bias_to_id[norm_bias] = bias_id
                    new_biases.append((norm_bias, bias_id, max_idx, max_abs_val))
                req_bias_ids.append((req, seq_slot, bias_id))

            try:
                meta_ring = self._allocate_meta_ring()
                uploaded = self._upload_payloads(
                    new_biases, flat_indices, flat_values, value_dtype=value_dtype
                )
                break
            except torch.OutOfMemoryError:
                if attempt == 0 and self._inactive_bias_ids:
                    # Drain unreferenced cached payloads and re-plan/retry once; if live
                    # biases alone exhaust memory, the retry raises without partial commit.
                    self._evict_inactive(force_all=True)
                    continue
                raise

        # Commit only after all validations, allocations, and uploads succeed.
        self._meta_ring = meta_ring
        for bias, bias_id, payload in uploaded:
            self._bias_payloads[bias_id] = payload
            if payload.is_fp64:
                self._num_fp64_payloads += 1
            self._bias_to_id[bias] = bias_id
            self._id_to_bias[bias_id] = bias
            self._total_entries += payload.length
        self._next_bias_id = next_bias_id

        for req, seq_slot, bias_id in req_bias_ids:
            self._bind_slot(seq_slot, req.py_request_id, bias_id)

        self._evict_inactive()

    def _select_meta_slot(
        self,
        *,
        num_biased_rows: int,
        current_stream: torch.cuda.Stream,
        current_stream_id: int,
    ) -> _MetaRingSlot | None:
        """Pick an idle/same-stream ring slot, or order reuse of slot 0 via wait_event."""
        needed = 5 * num_biased_rows
        eligible: list[_MetaRingSlot] = [
            slot for slot in self._meta_ring if slot.buf.numel() >= needed
        ]
        if not eligible:
            return None
        for candidate in eligible:
            if (
                candidate.last_stream_id is None
                or candidate.last_stream_id == current_stream_id
                or candidate.done_event.query()
            ):
                return candidate
        # All pre-allocated ring slots are currently in flight on other streams: order
        # GPU reuse of slot 0 after its recorded event with zero device allocation.
        slot = eligible[0]
        current_stream.wait_event(slot.done_event)
        return slot

    def apply_bias(
        self,
        logits: torch.Tensor,
        requests: list[LlmRequest],
        request_rows: torch.Tensor,
        *,
        invalid_requests: list[tuple[int, str]] | None = None,
    ) -> None:
        """Apply embedding bias (aka logit bias) to CUDA logits in place.

        Args:
            logits: 2-D CUDA logits tensor of shape ``[num_logit_rows, vocab_size]``.
            requests: Requests corresponding to contiguous row groups in ``logits``.
            request_rows: 1-D tensor giving the number of rows in ``logits`` belonging to each
                request (``steps * beam_width`` per generation request, matching
                ``SamplingRequestsMetadata.req_num_generated_tokens``).
            invalid_requests: Optional output list ``[(request_id, error_msg), ...]``. When
                provided (batched sampler dispatch), any cold-admitted request whose bias
                violates the newly observed ``logits`` width or dtype is skipped, released,
                and recorded here instead of raising and failing unrelated peers in the batch.
        """
        if not logits.is_cuda or logits.device != self._device:
            raise ValueError(
                f"EmbeddingBiasCache.apply_bias requires CUDA logits on {self._device}, "
                f"got {logits.device}"
            )
        if logits.ndim != 2 or logits.size(-1) <= 0:
            raise ValueError(f"Expected 2-D logits tensor, got {tuple(logits.shape)}")
        if self._logit_dtype is None:
            self._logit_dtype = logits.dtype
        elif logits.dtype != self._logit_dtype:
            raise ValueError(f"Expected logits with dtype {self._logit_dtype}, got {logits.dtype}")
        if self._vocab_size is None:
            self._vocab_size = logits.size(-1)
        elif logits.size(-1) != self._vocab_size:
            raise ValueError(
                f"Expected logits with shape [rows, {self._vocab_size}], got {tuple(logits.shape)}"
            )

        value_dtype = self._storage_value_dtype(logits.dtype)
        overflow_threshold = embedding_bias_overflow_threshold(logits.dtype)
        # NB: row offsets index rows of 'logits', not requests: each request contributes
        #     'num_rows' consecutive rows (steps * beam_width, > 1 under speculative decoding
        #     or beam search), so the offset accumulates 'num_rows'.
        num_logit_rows = logits.size(0)
        request_rows_list = request_rows.tolist()
        biased_req_slots: list[tuple[LlmRequest, int]] = []
        row_indices: list[int] = []
        row_slots: list[int] = []

        row_offset = 0
        for req, num_rows in zip(requests, request_rows_list, strict=True):
            if num_rows < 0:
                raise ValueError(f"Expected non-negative request rows, got {num_rows}")
            req_bias = req.py_embedding_bias
            if req_bias:
                seq_slot = self._validate_slot(req.py_seq_slot)
                if num_rows > 0:
                    if row_offset + num_rows > num_logit_rows:
                        raise ValueError(
                            f"Embedding bias rows [{row_offset}, {row_offset + num_rows}) "
                            f"exceed logits height {num_logit_rows}"
                        )
                    # Check whether this specific LlmRequest instance was already rejected
                    # (keyed on the object rather than numeric request_id, so a later request
                    # reusing a disaggregated ID never inherits an older rejection while an
                    # already-forwarded overlap batch containing the retired request skips it
                    # when invalid_requests is supplied; direct callers without invalid_requests
                    # still receive the saved ValueError).
                    rejected_err = getattr(req, "_embedding_bias_rejected_error", None)
                    if rejected_err is not None:
                        if invalid_requests is None:
                            raise ValueError(rejected_err)
                        invalid_requests.append((req.py_request_id, rejected_err))
                        row_offset += num_rows
                        continue
                    # When batched sampling provides invalid_requests, isolate any cold-admitted
                    # request whose payload exceeds the first-observed logits width or dtype.
                    if invalid_requests is not None:
                        admitted_id = self._admitted_requests.get(req.py_request_id)
                        if admitted_id is not None:
                            payload = self._bias_payloads[admitted_id]
                            err_msg: str | None = None
                            if payload.max_idx >= self._vocab_size:
                                err_msg = (
                                    f"Embedding bias index must be in [0, {self._vocab_size - 1}]"
                                )
                            else:
                                try:
                                    validate_embedding_bias_max_abs(
                                        payload.max_abs_val,
                                        overflow_threshold=overflow_threshold,
                                        value_dtype=value_dtype,
                                    )
                                except ValueError as e:
                                    err_msg = str(e)
                            if err_msg is not None:
                                self.release_request(req.py_request_id, seq_slot=seq_slot)
                                req._embedding_bias_rejected_error = err_msg
                                invalid_requests.append((req.py_request_id, err_msg))
                                row_offset += num_rows
                                continue
                    biased_req_slots.append((req, seq_slot))
                    for row_idx in range(row_offset, row_offset + num_rows):
                        row_indices.append(row_idx)
                        row_slots.append(seq_slot)
            row_offset += num_rows

        if not row_indices:
            return

        self._update(
            biased_req_slots,
            overflow_threshold=overflow_threshold,
            value_dtype=value_dtype,
        )

        # Build immutable per-launch metadata copied into a contiguous prefix of a
        # pre-allocated ring slot so batched sampling performs zero CUDA allocations.
        row_lengths: list[int] = []
        row_idx_ptrs: list[int] = []
        row_val_ptrs: list[int] = []
        tile_prefix_sums: list[int] = []
        running_tiles = 0
        current_stream = torch.cuda.current_stream(self._device)
        current_stream_id = current_stream.cuda_stream
        for seq_slot in row_slots:
            bias_id = self._slot_to_request[seq_slot][1]
            payload = self._bias_payloads[bias_id]
            row_lengths.append(payload.length)
            row_idx_ptrs.append(payload.idx_ptr)
            row_val_ptrs.append(payload.val_ptr)
            running_tiles += (payload.length + _SPARSE_BIAS_BLOCK - 1) // _SPARSE_BIAS_BLOCK
            tile_prefix_sums.append(running_tiles)
            # On a foreign reader stream's first use of this payload, wait for the
            # non-blocking upload event (ordering the kernel read after H2D copies)
            # and call record_stream once per (payload, stream) so deallocation waits
            # for all reads on that stream, while same-stream reads need no additional
            # wait or record_stream.
            if (
                current_stream_id != payload.alloc_stream_id
                and current_stream_id not in payload.recorded_streams
            ):
                current_stream.wait_event(payload.upload_event)
                payload.indices.record_stream(current_stream)
                payload.values.record_stream(current_stream)
                payload.recorded_streams.add(current_stream_id)

        num_fp64 = self._num_fp64_payloads
        if num_fp64 == 0:
            launch_bias_dtype: torch.dtype | None = torch.float32
        elif num_fp64 == len(self._bias_payloads):
            launch_bias_dtype = torch.float64
        else:
            has_fp32 = False
            has_fp64 = False
            signed_lengths: list[int] = []
            for seq_slot, length in zip(row_slots, row_lengths, strict=True):
                if self._bias_payloads[self._slot_to_request[seq_slot][1]].is_fp64:
                    has_fp64 = True
                    signed_lengths.append(-length)
                else:
                    has_fp32 = True
                    signed_lengths.append(length)
            if has_fp64 and has_fp32:
                launch_bias_dtype = None
                row_lengths = signed_lengths
            elif has_fp64:
                launch_bias_dtype = torch.float64
            else:
                launch_bias_dtype = torch.float32

        num_biased_rows = len(row_indices)
        meta_host = torch.tensor(
            [row_indices, row_lengths, row_idx_ptrs, row_val_ptrs, tile_prefix_sums],
            pin_memory=prefer_pinned(),
            dtype=torch.int64,
        )
        ring_slot = self._select_meta_slot(
            num_biased_rows=num_biased_rows,
            current_stream=current_stream,
            current_stream_id=current_stream_id,
        )
        if ring_slot is not None:
            meta_cuda = ring_slot.buf[: 5 * num_biased_rows].view(5, num_biased_rows)
            meta_cuda.copy_(meta_host, non_blocking=True)
            if (
                current_stream_id != ring_slot.alloc_stream_id
                and current_stream_id not in ring_slot.recorded_streams
            ):
                ring_slot.buf.record_stream(current_stream)
                ring_slot.recorded_streams.add(current_stream_id)
        else:
            meta_cuda = meta_host.to(logits.device, non_blocking=True)

        apply_sparse_embedding_bias(
            logits=logits,
            row_indices=meta_cuda[0],
            row_lengths=meta_cuda[1],
            row_bias_idx_ptrs=meta_cuda[2],
            row_bias_val_ptrs=meta_cuda[3],
            tile_prefix_sums=meta_cuda[4],
            total_tiles=running_tiles,
            bias_dtype=launch_bias_dtype,
        )
        if ring_slot is not None:
            ring_slot.last_stream_id = current_stream_id
            ring_slot.done_event.record(current_stream)


# --------------------------------------------------------------------------
# Async D2H
# --------------------------------------------------------------------------


@dataclass(kw_only=True)
class SamplerEvent:
    cuda_event: torch.cuda.Event
    # Side-stream D2H completion, synced host-side without gating the main stream.
    side_stream_event: Optional[torch.cuda.Event] = None
    worker_futures: Optional[list[futures.Future[Any]]] = None

    def synchronize(self) -> None:
        if self.worker_futures:
            futures.wait(self.worker_futures)
        self.cuda_event.synchronize()
        if self.side_stream_event is not None:
            wait_event(self.side_stream_event)


class _SideStreamCopier:
    """Batch non-blocking D2H copies onto a private side stream.

    Inside the `with` block, stage_copy_to_host(src) stages a copy and
    returns a pinned-CPU destination. commit() then issues all staged
    copies on the side stream in a single stream-context and records
    (and returns) an event after them, or None when nothing was staged.

    Caller contract: src must not be mutated on the main stream, and
    the returned host tensor must not be read, until the event has
    been synced host-side. Each copier is single-use.
    """

    def __init__(
        self,
        side_stream: torch.cuda.Stream,
        side_stream_ctx: torch.cuda.StreamContext | CudaStreamScope,
    ) -> None:
        self._side_stream = side_stream
        self._side_stream_ctx = side_stream_ctx
        self._tasks: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.event: torch.cuda.Event | None = None

    def stage_copy_to_host(self, src: torch.Tensor) -> torch.Tensor:
        """Stage a non-blocking D2H copy of src and return its pinned-CPU dst.

        The copy is not issued until `commit()` runs; the returned host
        tensor is only valid after the resulting event has been synced.
        """
        dst = torch.empty_like(src, device="cpu", pin_memory=prefer_pinned())
        self._tasks.append((dst, src))
        return dst

    def commit(self) -> torch.cuda.Event | None:
        """Issue all staged copies and record (and return) an event after them, or None if none were staged."""
        if not self._tasks:
            self.event = None
            return None
        self._side_stream.wait_stream(current_cuda_stream())
        with self._side_stream_ctx:
            for dst, src in self._tasks:
                # Prevent the caching allocator from giving this memory back to the main
                # stream before the copy finishes.
                src.record_stream(self._side_stream)
                dst.copy_(src, non_blocking=True)
        self._tasks.clear()
        event = torch.cuda.Event()
        event.record(self._side_stream)
        self.event = event
        return event


class AsyncWorkerMixin:
    """
    Mixin that adds the ability to fork off operations to run on a worker
    thread (particularly D2H copies). If the async worker isn't active,
    operations will seamlessly run on the main thread.

    Also owns a lazily-allocated private D2H side stream, handed out via
    _make_side_stream_copier for batched non-blocking D2H copies.
    """

    MAX_WORKERS = 1

    def _async_worker_active(self) -> bool:
        return getattr(self, "_async_worker", None) is not None

    def _async_worker_init(self, enable_async_worker: bool) -> None:
        self._enable_async_worker = enable_async_worker
        self._async_worker: futures.ThreadPoolExecutor | None = None
        self._async_worker_futures: list[futures.Future[Any]] = []
        # Private D2H side stream + cached stream context shared by all
        # speculative beam-history copiers.
        self._d2h_side_stream: torch.cuda.Stream = torch.cuda.Stream()
        self._d2h_side_stream_ctx = CudaStreamScope(self._d2h_side_stream)

    def async_worker_enabled(self) -> bool:
        return getattr(self, "_enable_async_worker", False)

    def async_worker_start(self) -> None:
        assert self.async_worker_enabled()
        if not self._async_worker_active():

            def _async_worker_initializer(device_id: int) -> None:
                # The current device is set per thread, so we need to set it
                # again here
                torch.cuda.set_device(device_id)
                # Submit the host copies in a separate stream to prevent the
                # blocking copies from gating subsequent async work
                torch.cuda.set_stream(torch.cuda.Stream())

            self._async_worker = futures.ThreadPoolExecutor(
                max_workers=self.MAX_WORKERS,
                initializer=_async_worker_initializer,
                initargs=(torch.cuda.current_device(),),
            )

    def async_worker_stop(self) -> None:
        assert self.async_worker_enabled()
        if self._async_worker_active():
            assert self._async_worker is not None
            self._async_worker.shutdown(wait=True)
            self._async_worker = None

    @torch.inference_mode()
    def _async_copy_to_host(
        self, copy_ready: torch.cuda.Event, dest: torch.Tensor, src: torch.Tensor
    ) -> None:
        # Make sure the async work takes place after all prior operations on
        # the primary stream. synchronize() is intentionally chosen instead of
        # wait() here; otherwise, blocking copies will stall subsequent CUDA
        # API calls on the main stream/thread
        copy_ready.synchronize()

        # Note that the omission of non_blocking=True here is intentional; Work
        # submitted to the async worker is expected to block at the end,
        # consistent with the semantics of futures
        dest.copy_(src)

    def _copy_to_host(self, src: torch.Tensor) -> torch.Tensor:
        dest = torch.empty_like(src, device="cpu", pin_memory=prefer_pinned())
        if self._async_worker_active():
            # Create a snapshot of the source on the main stream, so as to
            # guarantee that the tensor data hasn't been modified before the
            # copy. This precaution is only needed because the copy will
            # execute on a side stream and thus there is no guarantee that
            # future operations on the main stream won't race to modify the
            # tensor data before we copy it.
            src_snapshot = src.clone()

            # Record an event on the main thread/stream that we will
            # synchronize with on the worker thread/stream
            copy_ready = torch.cuda.Event()
            copy_ready.record()

            # Submit the copy to the async worker thread
            assert self._async_worker is not None
            result = self._async_worker.submit(
                self._async_copy_to_host, copy_ready, dest, src_snapshot
            )

            # Save the future, so that we can await it later
            self._async_worker_futures.append(result)
        else:
            # If the async worker is not in use, just copy as usual
            dest.copy_(src, non_blocking=True)
        return dest

    @contextmanager
    def _make_side_stream_copier(self) -> Iterator[_SideStreamCopier]:
        """Yield a fresh copier bound to the shared D2H side stream.

        Staged copies are committed on normal exit; the resulting event
        is exposed as `copier.event` (`None` if nothing was staged or if
        the `with` body raised).
        """
        copier = _SideStreamCopier(self._d2h_side_stream, self._d2h_side_stream_ctx)
        yield copier
        copier.commit()

    def _record_sampler_event(
        self, side_stream_event: torch.cuda.Event | None = None
    ) -> SamplerEvent:
        """Record a SamplerEvent on the main stream.

        side_stream_event, if given, is forwarded so SamplerEvent.synchronize
        also awaits the side-stream copies host-side.
        """
        cuda_event = torch.cuda.Event()
        cuda_event.record()

        # Transfer ownership to worker_futures and re-initialize
        if self._async_worker_active():
            worker_futures = self._async_worker_futures
            self._async_worker_futures = []
        else:
            worker_futures = None

        return SamplerEvent(
            cuda_event=cuda_event,
            side_stream_event=side_stream_event,
            worker_futures=worker_futures,
        )
