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


def _is_bool_like_index(value: object) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, torch.Tensor) and value.dtype == torch.bool:
        return True
    return getattr(getattr(value, "dtype", None), "kind", None) == "b"


def validate_embedding_bias(
    bias: EmbeddingBias,
    *,
    vocab_size: int | None = None,
    logit_dtype: torch.dtype | None = None,
    return_arrays: bool = True,
) -> tuple[EmbeddingBias, list[int], list[float], int, float]:
    """Validate and normalize a sparse embedding bias in one shared pass.

    Rejects boolean (Python ``bool``, NumPy ``bool_``, or boolean ``torch.Tensor``) or
    non-integral token indices, out-of-range indices, duplicate token indices (ensuring each
    ``(row, token)`` output has a single writer in the sparse kernel), non-finite values, and
    values that overflow ``logit_dtype`` (or ``float32`` storage for FP32/FP16/BF16 logits).
    """
    overflow_threshold = embedding_bias_overflow_threshold(logit_dtype)
    value_dtype = (
        torch.float64 if logit_dtype is None or logit_dtype == torch.float64 else torch.float32
    )
    if type(bias) is not tuple:
        bias = tuple(bias)
    _isfinite = math.isfinite
    has_vocab = vocab_size is not None
    check_overflow = overflow_threshold != math.inf
    norm_pairs: list[tuple[int, float]] | None = None
    indices: list[int] = []
    values: list[float] = []
    max_idx = -1
    prev_idx = -1
    strictly_increasing = True
    max_abs_val = 0.0
    for pos, entry in enumerate(bias):
        logit_idx, bias_value = entry
        if type(logit_idx) is int:
            norm_idx = logit_idx
            idx_exact = True
        else:
            idx_exact = False
            if _is_bool_like_index(logit_idx):
                raise ValueError("Embedding bias token indices must be integers, not bool")
            try:
                norm_idx = operator.index(logit_idx)
            except TypeError as e:
                raise ValueError(
                    f"Embedding bias token indices must be integers, got {logit_idx!r}"
                ) from e
        if norm_idx < 0 or (has_vocab and norm_idx >= vocab_size):
            if vocab_size is not None:
                raise ValueError(f"Embedding bias index must be in [0, {vocab_size - 1}]")
            raise ValueError("Embedding bias index must be non-negative")
        if type(bias_value) is float:
            norm_val = bias_value
            val_exact = True
        else:
            val_exact = False
            norm_val = float(bias_value)
        abs_val = -norm_val if norm_val < 0.0 else norm_val
        if not _isfinite(norm_val) or (check_overflow and abs_val >= overflow_threshold):
            raise ValueError("Embedding bias values must be finite")
        if norm_idx > prev_idx:
            prev_idx = norm_idx
        else:
            strictly_increasing = False
            if prev_idx > max_idx:
                max_idx = prev_idx
            if norm_idx > max_idx:
                max_idx = norm_idx
        if abs_val > max_abs_val:
            max_abs_val = abs_val
        if norm_pairs is not None:
            norm_pairs.append((norm_idx, norm_val))
        elif not (idx_exact and val_exact and type(entry) is tuple):
            norm_pairs = list(bias[:pos])
            norm_pairs.append((norm_idx, norm_val))
        if return_arrays:
            indices.append(norm_idx)
            values.append(norm_val)
    if strictly_increasing:
        max_idx = prev_idx
    elif prev_idx > max_idx:
        max_idx = prev_idx
    result_bias = bias if norm_pairs is None else tuple(norm_pairs)
    if not strictly_increasing:
        seen: set[int] = set()
        for idx, _ in result_bias:
            if idx in seen:
                raise ValueError(f"Duplicate embedding bias token index: {idx}")
            seen.add(idx)
    max_abs_val = validate_embedding_bias_max_abs(
        max_abs_val, overflow_threshold=overflow_threshold, value_dtype=value_dtype
    )
    return result_bias, indices, values, max_idx, max_abs_val


@dataclass(slots=True)
class _CachedBiasPayload:
    indices: torch.Tensor
    values: torch.Tensor
    idx_ptr: int
    val_ptr: int
    length: int
    alloc_stream_id: int
    upload_event: torch.cuda.Event
    recorded_streams: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _HostBiasPayload:
    indices: torch.Tensor
    values: torch.Tensor
    length: int


@dataclass(slots=True)
class _StreamScratch:
    indices: torch.Tensor
    values: torch.Tensor
    idx_ptr: int
    val_ptr: int
    capacity: int
    alloc_stream_id: int
    alloc_event: torch.cuda.Event
    done_event: torch.cuda.Event
    last_stream_id: int | None = None
    recorded_streams: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _MetaRingSlot:
    buf: torch.Tensor
    done_event: torch.cuda.Event
    alloc_stream_id: int
    alloc_event: torch.cuda.Event
    last_stream_id: int | None = None
    recorded_streams: set[int] = field(default_factory=set)


class EmbeddingBiasCache:
    """Sparse, deduplicated, memory-bounded CUDA cache for per-request embedding biases.

    Each distinct ``EmbeddingBias`` that fits within ``max_cached_entries`` owns an
    independent contiguous ``(indices: int32, values: float32 or float64)`` CUDA tensor pair
    allocated lazily on first use. Total GPU-resident payload entries (live + inactive
    combined) are hard-capped at ``max_cached_entries`` (~8 MiB at ``int32 + float32``,
    ~12 MiB at ``int32 + float64``): biases that overflow the GPU cache budget (or cannot be
    uploaded due to GPU memory pressure) stay deduplicated on CPU and stream through a
    bounded reusable ``<= 512 KiB`` (``<= 768 KiB`` for FP64) scratch buffer in chunks,
    keeping worst-case GPU memory strictly bounded even under thousands of concurrent
    distinct dense biases. Per-launch metadata is copied into a lazily pre-allocated
    stream-event-gated ring of device workspaces (capped under 1 MiB per slot and freed when
    the cache empties) so steady-state ``apply_bias`` performs zero device allocations and
    concurrent slot rebinding on another stream cannot overwrite metadata read by an
    in-flight kernel.
    """

    # Hard cap on total GPU-resident sparse entries (live + inactive combined, ~8 MiB at
    # int32 + float32) and inactive LRU distinct-bias retention cap.
    _MAX_CACHED_ENTRIES = 1 << 20
    _MAX_CACHED_BIASES = 256
    _META_RING_SLOTS = 2
    # Cap each metadata ring slot to 5 * 16384 * 8 = 640 KiB (< 1 MiB small-pool limit).
    _MAX_META_RING_ROWS = 16384
    # Reusable chunked streaming scratch for host-backed overflow biases (65536 * 8 = 512 KiB
    # at FP32, 768 KiB at FP64, strictly < 1 MiB small-pool limit).
    _STREAM_CHUNK_ENTRIES = 65536
    _STREAM_CHUNK_FALLBACKS = (65536, 16384, 4096, 1024)
    _MIN_STREAM_FALLBACKS = (1024, 512, 256, 64, 1)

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
        stream_chunk_entries: int = _STREAM_CHUNK_ENTRIES,
    ):
        """Initialize an empty lazy embedding-bias cache.

        Args:
            logit_dtype: Expected floating-point dtype of the logits tensor, or ``None`` to bind
                on the first ``apply_bias`` call (values are stored in ``float64`` for ``float64``
                logits and ``float32`` otherwise).
            vocab_size: Unpadded vocabulary width of the logits tensor's last dimension, or
                ``None`` to bind on the first ``apply_bias`` call.
            max_seq_slots: Upper bound on request sequence slot indices (``[0, max_seq_slots)``).
            device: Target CUDA device for cached bias payloads.
            max_meta_rows: Row capacity for each pre-allocated per-launch metadata ring slot;
                defaults to ``max_seq_slots`` (capped to ``_MAX_META_RING_ROWS``).
            max_cached_entries: Hard cap on total GPU-resident sparse entries across live and
                inactive cached payloads; overflow biases stream from CPU; must be positive.
            max_cached_biases: Maximum number of unreferenced (inactive) distinct biases retained
                in LRU order for reuse; must be positive.
            stream_chunk_entries: Entry capacity of the reusable GPU streaming scratch buffer
                allocated lazily for host-backed overflow biases; must be positive.
        """
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError(f"EmbeddingBiasCache requires a CUDA device, got {resolved_device}")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        if max_seq_slots <= 0:
            raise ValueError(f"max_seq_slots must be positive, got {max_seq_slots}")
        resolved_meta_rows = max_seq_slots if max_meta_rows is None else max_meta_rows
        if resolved_meta_rows <= 0:
            raise ValueError(f"max_meta_rows must be positive, got {resolved_meta_rows}")
        if max_cached_entries <= 0:
            raise ValueError(f"max_cached_entries must be positive, got {max_cached_entries}")
        if max_cached_biases <= 0:
            raise ValueError(f"max_cached_biases must be positive, got {max_cached_biases}")
        if stream_chunk_entries <= 0:
            raise ValueError(f"stream_chunk_entries must be positive, got {stream_chunk_entries}")

        self._device = resolved_device
        self._logit_dtype: torch.dtype | None = None
        self._vocab_size: int | None = None
        self.bind_logits_format(logit_dtype=logit_dtype, vocab_size=vocab_size)
        self._max_seq_slots = max_seq_slots
        self._max_meta_rows = min(resolved_meta_rows, self._MAX_META_RING_ROWS)
        self._max_cached_entries = max_cached_entries
        self._max_cached_biases = max_cached_biases
        self._stream_chunk_entries = stream_chunk_entries

        self._next_bias_id = 0
        self._total_entries = 0
        self._live_entries = 0

        # Pre-allocated stream-event-gated ring of [5, max_meta_rows] int64 metadata
        # workspaces; created lazily with the first biased payload so unbiased steps
        # allocate zero GPU memory and cleared when all payloads are released.
        self._meta_ring: list[_MetaRingSlot] = []

        # Content deduplication maps EmbeddingBias -> bias_id only on cache misses so
        # steady-state steps never hash or compare large bias tuples. Each bias_id lives
        # either in _bias_payloads (GPU-resident, bounded by _max_cached_entries) or in
        # _host_payloads (CPU-resident overflow, active only, streamed via _stream_scratch).
        self._bias_payloads: dict[int, _CachedBiasPayload] = {}
        self._host_payloads: dict[int, _HostBiasPayload] = {}
        self._min_stream_scratch: _StreamScratch | None = None
        self._stream_scratch: _StreamScratch | None = None
        self._bias_to_id: dict[EmbeddingBias, int] = {}
        self._id_to_bias: dict[int, EmbeddingBias] = {}

        # Slots can be reused, but request_id is quasi unique (cf. MIN_GLOBAL_ID).
        # Tracks (request_id, bias_id) per slot without retaining per-slot tuple copies.
        self._slot_to_request: dict[int, tuple[int, int]] = {}
        # Reference count of active bound slots per bias_id (present iff > 0),
        # and LRU-ordered inactive GPU bias_ids eligible for immediate eviction.
        self._bias_refcounts: dict[int, int] = {}
        self._inactive_bias_ids: OrderedDict[int, int] = OrderedDict()

    def bind_logits_format(
        self,
        *,
        logit_dtype: torch.dtype | None = None,
        vocab_size: int | None = None,
    ) -> None:
        """Bind logits dtype and vocabulary width once, raising on any conflicting rebind."""
        if logit_dtype is not None:
            if self._logit_dtype is None:
                self._logit_dtype = logit_dtype
            elif logit_dtype != self._logit_dtype:
                raise ValueError(
                    f"Expected logits with dtype {self._logit_dtype}, got {logit_dtype}"
                )
        if vocab_size is not None:
            if vocab_size <= 0:
                raise ValueError(f"vocab_size must be positive, got {vocab_size}")
            if self._vocab_size is None:
                self._vocab_size = vocab_size
            elif vocab_size != self._vocab_size:
                raise ValueError(
                    f"Expected logits with shape [rows, {self._vocab_size}], got vocab {vocab_size}"
                )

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
            payload = self._bias_payloads.get(bias_id)
            if payload is not None:
                self._live_entries += payload.length

    def _dec_bias_ref(self, bias_id: int) -> None:
        prev = self._bias_refcounts[bias_id]
        if prev == 1:
            del self._bias_refcounts[bias_id]
            payload = self._bias_payloads.get(bias_id)
            if payload is not None:
                self._live_entries -= payload.length
                self._inactive_bias_ids[bias_id] = payload.length
            else:
                self._host_payloads.pop(bias_id, None)
                evicted_bias = self._id_to_bias.pop(bias_id, None)
                if evicted_bias is not None:
                    self._bias_to_id.pop(evicted_bias, None)
                if not self._host_payloads:
                    self._stream_scratch = None
                if not self._bias_payloads and not self._host_payloads:
                    self._meta_ring.clear()
                    self._min_stream_scratch = None
        else:
            self._bias_refcounts[bias_id] = prev - 1

    def _evict_inactive(
        self,
        *,
        force_all: bool = False,
        preserve_meta_ring: bool = False,
        target_max_entries: int | None = None,
        protected_ids: set[int] | None = None,
    ) -> None:
        """Drop LRU inactive GPU payloads without GPU allocation or copying live biases."""
        max_entries = self._max_cached_entries if target_max_entries is None else target_max_entries
        if self._inactive_bias_ids:
            evict_candidates = [
                bid
                for bid in self._inactive_bias_ids
                if protected_ids is None or bid not in protected_ids
            ]
            for evicted_id in evict_candidates:
                if not force_all and (
                    self._total_entries <= max_entries
                    and len(self._inactive_bias_ids) <= self._max_cached_biases
                ):
                    break
                evicted_len = self._inactive_bias_ids.pop(evicted_id)
                del self._bias_payloads[evicted_id]
                evicted_bias = self._id_to_bias.pop(evicted_id)
                del self._bias_to_id[evicted_bias]
                self._total_entries -= evicted_len
        if not preserve_meta_ring and not self._bias_payloads and not self._host_payloads:
            self._meta_ring.clear()
            self._min_stream_scratch = None
            self._stream_scratch = None

    def _allocate_meta_ring(self) -> list[_MetaRingSlot]:
        """Allocate contiguous 1-D metadata ring buffers without mutating ``self._meta_ring``."""
        if self._meta_ring:
            return self._meta_ring
        alloc_stream = torch.cuda.current_stream(self._device)
        alloc_stream_id = alloc_stream.cuda_stream
        with torch.inference_mode(False):
            slots: list[_MetaRingSlot] = []
            buf: torch.Tensor | None = None
            try:
                for _ in range(self._META_RING_SLOTS):
                    buf = torch.empty(
                        5 * self._max_meta_rows, dtype=torch.int64, device=self._device
                    )
                    alloc_event = torch.cuda.Event()
                    alloc_event.record(alloc_stream)
                    slots.append(
                        _MetaRingSlot(
                            buf=buf,
                            done_event=torch.cuda.Event(),
                            alloc_stream_id=alloc_stream_id,
                            alloc_event=alloc_event,
                        )
                    )
                    buf = None
            except torch.OutOfMemoryError:
                buf = None
                slots.clear()
                raise
            return slots

    def _alloc_stream_scratch_cap(
        self,
        cap: int,
        *,
        value_dtype: torch.dtype,
        alloc_stream: torch.cuda.Stream,
        alloc_stream_id: int,
    ) -> _StreamScratch:
        """Allocate one ``cap``-entry scratch buffer pair, freeing any partial buffer on OOM."""
        idx_buf: torch.Tensor | None = None
        val_buf: torch.Tensor | None = None
        try:
            with torch.inference_mode(False):
                idx_buf = torch.empty(cap, dtype=torch.int32, device=self._device)
                val_buf = torch.empty(cap, dtype=value_dtype, device=self._device)
                alloc_event = torch.cuda.Event()
                alloc_event.record(alloc_stream)
                return _StreamScratch(
                    indices=idx_buf,
                    values=val_buf,
                    idx_ptr=idx_buf.data_ptr(),
                    val_ptr=val_buf.data_ptr(),
                    capacity=cap,
                    alloc_stream_id=alloc_stream_id,
                    alloc_event=alloc_event,
                    done_event=torch.cuda.Event(),
                )
        except torch.OutOfMemoryError as e:
            # Release any partial allocation (e.g. idx_buf when val_buf OOMed) and detach
            # the traceback before draining inactive payloads or trying smaller capacities.
            idx_buf = None
            val_buf = None
            raise e.with_traceback(None) from None

    def _ensure_min_stream_scratch(
        self,
        *,
        value_dtype: torch.dtype,
        protected_ids: set[int] | None = None,
    ) -> _StreamScratch:
        """Reserve a minimum streaming scratch buffer during biased cache use, stepping down on OOM."""
        if self._min_stream_scratch is not None:
            return self._min_stream_scratch
        min_target = min(self._stream_chunk_entries, self._STREAM_CHUNK_FALLBACKS[-1])
        caps: list[int] = [min_target]
        for fallback in self._MIN_STREAM_FALLBACKS:
            if fallback < min_target:
                caps.append(fallback)
        alloc_stream = torch.cuda.current_stream(self._device)
        alloc_stream_id = alloc_stream.cuda_stream
        for cap_idx, cap in enumerate(caps):
            is_last_cap = cap_idx == len(caps) - 1
            for attempt in range(2):
                try:
                    return self._alloc_stream_scratch_cap(
                        cap,
                        value_dtype=value_dtype,
                        alloc_stream=alloc_stream,
                        alloc_stream_id=alloc_stream_id,
                    )
                except torch.OutOfMemoryError:
                    has_evictable = any(
                        protected_ids is None or bid not in protected_ids
                        for bid in self._inactive_bias_ids
                    )
                    if attempt == 0 and has_evictable:
                        self._evict_inactive(
                            force_all=True,
                            preserve_meta_ring=True,
                            protected_ids=protected_ids,
                        )
                        continue
                    if is_last_cap:
                        raise
                    break
        raise AssertionError("unreachable")

    def _maybe_alloc_stream_scratch(
        self,
        *,
        value_dtype: torch.dtype,
        min_capacity: int | None = None,
        protected_ids: set[int] | None = None,
    ) -> _StreamScratch | None:
        """Best-effort allocate a larger streaming scratch buffer, falling back to minimum."""
        if self._stream_scratch is not None:
            return self._stream_scratch
        min_cap = (
            min_capacity
            if min_capacity is not None
            else min(self._stream_chunk_entries, self._STREAM_CHUNK_FALLBACKS[-1])
        )
        caps: list[int] = []
        if self._stream_chunk_entries > min_cap:
            caps.append(self._stream_chunk_entries)
        for fallback in self._STREAM_CHUNK_FALLBACKS:
            if min_cap < fallback < self._stream_chunk_entries:
                caps.append(fallback)
        if not caps:
            return None
        alloc_stream = torch.cuda.current_stream(self._device)
        alloc_stream_id = alloc_stream.cuda_stream
        for cap in caps:
            for attempt in range(2):
                try:
                    return self._alloc_stream_scratch_cap(
                        cap,
                        value_dtype=value_dtype,
                        alloc_stream=alloc_stream,
                        alloc_stream_id=alloc_stream_id,
                    )
                except torch.OutOfMemoryError:
                    has_evictable = any(
                        protected_ids is None or bid not in protected_ids
                        for bid in self._inactive_bias_ids
                    )
                    if attempt == 0 and has_evictable:
                        self._evict_inactive(
                            force_all=True,
                            preserve_meta_ring=True,
                            protected_ids=protected_ids,
                        )
                        continue
                    break
        return None

    def _bind_slots(self, req_bias_ids: list[tuple[LlmRequest, int, int]]) -> None:
        """Bind all updated slots with acquire-before-release refcounting.

        Incrementing every incoming reference before decrementing any outgoing one ensures
        moving or swapping a host-backed (or GPU-backed) bias between slots in one batch
        never deletes a payload before its destination slot acquires it.
        """
        old_bias_ids_to_release: list[int] = []
        for req, seq_slot, bias_id in req_bias_ids:
            old_entry = self._slot_to_request.get(seq_slot)
            if old_entry is not None:
                old_bias_id = old_entry[1]
                if old_bias_id == bias_id:
                    self._slot_to_request[seq_slot] = (req.py_request_id, bias_id)
                    continue
                old_bias_ids_to_release.append(old_bias_id)
            self._slot_to_request[seq_slot] = (req.py_request_id, bias_id)
            self._inc_bias_ref(bias_id)
        for old_bias_id in old_bias_ids_to_release:
            self._dec_bias_ref(old_bias_id)

    def release_slot(self, seq_slot: int, *, request_id: int | None = None) -> None:
        """Drop any cached bias association for ``seq_slot`` without allocating GPU memory."""
        entry = self._slot_to_request.get(seq_slot)
        if entry is None:
            return
        if request_id is not None and entry[0] != request_id:
            return
        del self._slot_to_request[seq_slot]
        self._dec_bias_ref(entry[1])
        self._evict_inactive()

    def _upload_payloads(
        self,
        new_biases: list[tuple[EmbeddingBias, int]],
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
            indices_host = torch.tensor(
                flat_indices, pin_memory=prefer_pinned(), dtype=torch.int32, device="cpu"
            )
            values_host = torch.tensor(
                flat_values, pin_memory=prefer_pinned(), dtype=value_dtype, device="cpu"
            )
            offset = 0
            try:
                for bias, bias_id in new_biases:
                    length = len(bias)
                    idx_buf: torch.Tensor | None = None
                    val_buf: torch.Tensor | None = None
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
                                alloc_stream_id=alloc_stream_id,
                                upload_event=upload_event,
                            ),
                        )
                    )
                    offset += length
            except torch.OutOfMemoryError:
                idx_buf = None
                val_buf = None
                uploaded.clear()
                raise
        return uploaded

    def _validate_request_bias(
        self,
        req: LlmRequest,
        *,
        overflow_threshold: float,
        value_dtype: torch.dtype,
    ) -> tuple[EmbeddingBias, list[int] | None, list[float] | None]:
        req_bias = req.py_embedding_bias
        assert req_bias is not None
        validated_meta = getattr(req, "_validated_embedding_bias_meta", None)
        if validated_meta is not None and validated_meta[0] is req_bias:
            # Trust request already validated at admission via validate_embedding_bias;
            # only check observed vocab width and target-dtype overflow in O(1).
            _, max_idx, max_abs_val = validated_meta
            if self._vocab_size is not None and max_idx >= self._vocab_size:
                raise ValueError(f"Embedding bias index must be in [0, {self._vocab_size - 1}]")
            validate_embedding_bias_max_abs(
                max_abs_val,
                overflow_threshold=overflow_threshold,
                value_dtype=value_dtype,
            )
            return req_bias, None, None
        norm_bias, indices, values, _, _ = validate_embedding_bias(
            req_bias,
            vocab_size=self._vocab_size,
            logit_dtype=self._logit_dtype,
        )
        return norm_bias, indices, values

    def _commit_payloads(
        self,
        uploaded: list[tuple[EmbeddingBias, int, _CachedBiasPayload]],
        next_bias_id: int,
    ) -> None:
        for bias, bias_id, payload in uploaded:
            self._bias_payloads[bias_id] = payload
            self._bias_to_id[bias] = bias_id
            self._id_to_bias[bias_id] = bias
            self._total_entries += payload.length
        self._next_bias_id = next_bias_id

    def _commit_host_payloads(
        self,
        host_uploaded: list[tuple[EmbeddingBias, int, _HostBiasPayload]],
        next_bias_id: int,
    ) -> None:
        for bias, bias_id, payload in host_uploaded:
            self._host_payloads[bias_id] = payload
            self._bias_to_id[bias] = bias_id
            self._id_to_bias[bias_id] = bias
        self._next_bias_id = next_bias_id

    @staticmethod
    def _build_host_payload(
        bias: EmbeddingBias,
        indices: list[int] | None,
        values: list[float] | None,
        *,
        value_dtype: torch.dtype,
    ) -> _HostBiasPayload:
        if indices is None or values is None:
            idx_list = [idx for idx, _ in bias]
            val_list = [val for _, val in bias]
        else:
            idx_list = indices
            val_list = values
        return _HostBiasPayload(
            indices=torch.tensor(idx_list, dtype=torch.int32, device="cpu"),
            values=torch.tensor(val_list, dtype=value_dtype, device="cpu"),
            length=len(bias),
        )

    def _update(
        self,
        req_slots: list[tuple[LlmRequest, int]],
        *,
        overflow_threshold: float,
        value_dtype: torch.dtype,
        invalid_requests: list[tuple[int, str]] | None = None,
    ) -> set[int]:
        rejected_slots: set[int] = set()
        reqs_needing_update: list[tuple[LlmRequest, int]] = []
        for req, seq_slot in req_slots:
            if not self._is_cached(req):
                reqs_needing_update.append((req, seq_slot))

        if not reqs_needing_update:
            return rejected_slots

        validated_reqs: list[
            tuple[LlmRequest, int, EmbeddingBias, list[int] | None, list[float] | None]
        ] = []
        for req, seq_slot in reqs_needing_update:
            if invalid_requests is None:
                norm_bias, indices, values = self._validate_request_bias(
                    req,
                    overflow_threshold=overflow_threshold,
                    value_dtype=value_dtype,
                )
            else:
                try:
                    norm_bias, indices, values = self._validate_request_bias(
                        req,
                        overflow_threshold=overflow_threshold,
                        value_dtype=value_dtype,
                    )
                except ValueError as e:
                    err_msg = str(e)
                    invalid_requests.append((req.py_request_id, err_msg))
                    rejected_slots.add(seq_slot)
                    continue
            validated_reqs.append((req, seq_slot, norm_bias, indices, values))

        if not validated_reqs:
            return rejected_slots

        # Plan all misses before mutating cache state. Total GPU-resident entries
        # (live + inactive combined) stay strictly <= _max_cached_entries; biases that
        # do not fit on GPU (or whose GPU upload OOMs after draining inactive payloads)
        # fall back to deduplicated CPU storage streamed through _stream_scratch.
        pending_bias_to_id: dict[EmbeddingBias, int] = {}
        next_bias_id = self._next_bias_id
        req_bias_ids: list[tuple[LlmRequest, int, int]] = []
        reactivated_ids: set[int] = set()
        unique_new: list[tuple[EmbeddingBias, int, list[int] | None, list[float] | None]] = []

        for req, seq_slot, norm_bias, indices, values in validated_reqs:
            existing_id = self._bias_to_id.get(norm_bias)
            if existing_id is not None:
                bias_id = existing_id
                if existing_id in self._inactive_bias_ids:
                    reactivated_ids.add(existing_id)
            elif norm_bias in pending_bias_to_id:
                bias_id = pending_bias_to_id[norm_bias]
            else:
                bias_id = next_bias_id
                next_bias_id += 1
                pending_bias_to_id[norm_bias] = bias_id
                unique_new.append((norm_bias, bias_id, indices, values))
            req_bias_ids.append((req, seq_slot, bias_id))

        effective_live_entries = self._live_entries + sum(
            self._inactive_bias_ids[bid] for bid in reactivated_ids
        )
        gpu_new: list[tuple[EmbeddingBias, int, list[int] | None, list[float] | None]] = []
        host_new: list[tuple[EmbeddingBias, int, list[int] | None, list[float] | None]] = []
        planned_gpu_entries = 0
        for item in unique_new:
            length = len(item[0])
            if effective_live_entries + planned_gpu_entries + length <= self._max_cached_entries:
                gpu_new.append(item)
                planned_gpu_entries += length
            else:
                host_new.append(item)

        meta_ring: list[_MetaRingSlot] = self._meta_ring
        min_stream_scratch = self._min_stream_scratch
        stream_scratch = self._stream_scratch
        uploaded: list[tuple[EmbeddingBias, int, _CachedBiasPayload]] = []
        host_uploaded: list[tuple[EmbeddingBias, int, _HostBiasPayload]] = []
        try:
            for attempt in range(2):
                try:
                    meta_ring = self._allocate_meta_ring()
                    break
                except torch.OutOfMemoryError:
                    has_evictable = any(
                        bid not in reactivated_ids for bid in self._inactive_bias_ids
                    )
                    if attempt == 0 and has_evictable:
                        self._evict_inactive(
                            force_all=True,
                            preserve_meta_ring=True,
                            protected_ids=reactivated_ids,
                        )
                        continue
                    raise

            # Reserve minimum streaming scratch alongside _meta_ring during biased use so
            # later overflow or GPU-upload OOM can always stream without mutating live payloads.
            min_scratch_existed = self._min_stream_scratch is not None
            min_stream_scratch = self._ensure_min_stream_scratch(
                value_dtype=value_dtype, protected_ids=reactivated_ids
            )

            # When the batch already requires host streaming, attempt the larger fast
            # scratch buffer before optional GPU uploads (falling back to min_stream_scratch).
            # If the initial reservation just stepped down below min_target, larger sizes are
            # already known not to fit in this update unless inactive eviction frees memory.
            min_target = min(self._stream_chunk_entries, self._STREAM_CHUNK_FALLBACKS[-1])
            tried_fast_scratch = (
                not min_scratch_existed and min_stream_scratch.capacity < min_target
            )
            if host_new and stream_scratch is None and not tried_fast_scratch:
                tried_fast_scratch = True
                stream_scratch = self._maybe_alloc_stream_scratch(
                    value_dtype=value_dtype,
                    min_capacity=min_stream_scratch.capacity,
                    protected_ids=reactivated_ids,
                )

            if gpu_new:
                if self._total_entries + planned_gpu_entries > self._max_cached_entries:
                    evicted_before = self._total_entries
                    self._evict_inactive(
                        target_max_entries=self._max_cached_entries - planned_gpu_entries,
                        preserve_meta_ring=True,
                        protected_ids=reactivated_ids,
                    )
                    if self._total_entries < evicted_before:
                        tried_fast_scratch = False
                gpu_pairs = [(bias, bias_id) for bias, bias_id, _, _ in gpu_new]
                flat_indices: list[int] = []
                flat_values: list[float] = []
                for bias, _, indices, values in gpu_new:
                    if indices is None or values is None:
                        flat_indices.extend(idx for idx, _ in bias)
                        flat_values.extend(val for _, val in bias)
                    else:
                        flat_indices.extend(indices)
                        flat_values.extend(values)
                for attempt in range(2):
                    try:
                        uploaded = self._upload_payloads(
                            gpu_pairs, flat_indices, flat_values, value_dtype=value_dtype
                        )
                        break
                    except torch.OutOfMemoryError:
                        has_evictable = any(
                            bid not in reactivated_ids for bid in self._inactive_bias_ids
                        )
                        if attempt == 0 and has_evictable:
                            evicted_before = self._total_entries
                            self._evict_inactive(
                                force_all=True,
                                preserve_meta_ring=True,
                                protected_ids=reactivated_ids,
                            )
                            if self._total_entries < evicted_before:
                                tried_fast_scratch = False
                            continue
                        # Demote payloads that could not upload to host-backed chunked
                        # streaming rather than crashing the executor on OOM.
                        host_new = gpu_new + host_new
                        uploaded = []
                        break

            if host_new:
                if stream_scratch is None and not tried_fast_scratch:
                    stream_scratch = self._maybe_alloc_stream_scratch(
                        value_dtype=value_dtype,
                        min_capacity=min_stream_scratch.capacity,
                        protected_ids=reactivated_ids,
                    )
                for bias, bias_id, indices, values in host_new:
                    host_uploaded.append(
                        (
                            bias,
                            bias_id,
                            self._build_host_payload(
                                bias, indices, values, value_dtype=value_dtype
                            ),
                        )
                    )
        except Exception:
            if not self._bias_payloads and not self._host_payloads:
                self._meta_ring.clear()
                self._min_stream_scratch = None
                self._stream_scratch = None
            meta_ring = []
            min_stream_scratch = None
            stream_scratch = None
            uploaded.clear()
            host_uploaded.clear()
            raise

        self._meta_ring = meta_ring
        self._min_stream_scratch = min_stream_scratch
        if host_new:
            self._stream_scratch = stream_scratch
        self._commit_payloads(uploaded, next_bias_id)
        self._commit_host_payloads(host_uploaded, next_bias_id)
        self._bind_slots(req_bias_ids)
        self._evict_inactive()
        return rejected_slots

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
            if candidate.last_stream_id is None:
                if current_stream_id != candidate.alloc_stream_id:
                    current_stream.wait_event(candidate.alloc_event)
                return candidate
            if candidate.last_stream_id == current_stream_id or candidate.done_event.query():
                return candidate
        # All pre-allocated ring slots are currently in flight on other streams: order
        # GPU reuse of slot 0 after its recorded event with zero device allocation.
        slot = eligible[0]
        current_stream.wait_event(slot.done_event)
        return slot

    def _dispatch_sparse_kernel(
        self,
        *,
        logits: torch.Tensor,
        row_indices: list[int],
        row_lengths: list[int],
        row_idx_ptrs: list[int],
        row_val_ptrs: list[int],
        value_dtype: torch.dtype,
        current_stream: torch.cuda.Stream,
        current_stream_id: int,
    ) -> None:
        """Dispatch ``apply_sparse_embedding_bias`` in chunks that fit ``_meta_ring``."""
        total_rows = len(row_indices)
        chunk_rows = self._max_meta_rows
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            chunk_row_indices = row_indices[start:end]
            chunk_row_lengths = row_lengths[start:end]
            chunk_idx_ptrs = row_idx_ptrs[start:end]
            chunk_val_ptrs = row_val_ptrs[start:end]
            tile_prefix_sums: list[int] = []
            running_tiles = 0
            for length in chunk_row_lengths:
                running_tiles += (length + _SPARSE_BIAS_BLOCK - 1) // _SPARSE_BIAS_BLOCK
                tile_prefix_sums.append(running_tiles)
            num_chunk_rows = end - start
            meta_host = torch.tensor(
                [
                    chunk_row_indices,
                    chunk_row_lengths,
                    chunk_idx_ptrs,
                    chunk_val_ptrs,
                    tile_prefix_sums,
                ],
                pin_memory=prefer_pinned(),
                dtype=torch.int64,
                device="cpu",
            )
            ring_slot = self._select_meta_slot(
                num_biased_rows=num_chunk_rows,
                current_stream=current_stream,
                current_stream_id=current_stream_id,
            )
            if ring_slot is not None:
                meta_cuda = ring_slot.buf[: 5 * num_chunk_rows].view(5, num_chunk_rows)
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
                bias_dtype=value_dtype,
            )
            if ring_slot is not None:
                ring_slot.last_stream_id = current_stream_id
                ring_slot.done_event.record(current_stream)

    def _apply_host_biases(
        self,
        *,
        logits: torch.Tensor,
        host_groups: dict[int, list[int]],
        value_dtype: torch.dtype,
        current_stream: torch.cuda.Stream,
        current_stream_id: int,
    ) -> None:
        """Stream host-backed overflow biases through the active streaming scratch buffer."""
        scratch = (
            self._stream_scratch if self._stream_scratch is not None else self._min_stream_scratch
        )
        assert scratch is not None
        val_elem_bytes = 8 if value_dtype == torch.float64 else 4
        packed_idx: list[torch.Tensor] = []
        packed_val: list[torch.Tensor] = []
        flush_rows: list[int] = []
        flush_lengths: list[int] = []
        flush_offsets: list[int] = []
        used = 0

        def _flush() -> None:
            nonlocal used
            if used == 0:
                return
            idx_host = packed_idx[0] if len(packed_idx) == 1 else torch.cat(packed_idx)
            val_host = packed_val[0] if len(packed_val) == 1 else torch.cat(packed_val)
            if (
                current_stream_id != scratch.alloc_stream_id
                and current_stream_id not in scratch.recorded_streams
            ):
                current_stream.wait_event(scratch.alloc_event)
                scratch.indices.record_stream(current_stream)
                scratch.values.record_stream(current_stream)
                scratch.recorded_streams.add(current_stream_id)
            if scratch.last_stream_id is not None and scratch.last_stream_id != current_stream_id:
                current_stream.wait_event(scratch.done_event)
            scratch.indices[:used].copy_(idx_host)
            scratch.values[:used].copy_(val_host)
            idx_ptrs = [scratch.idx_ptr + off * 4 for off in flush_offsets]
            val_ptrs = [scratch.val_ptr + off * val_elem_bytes for off in flush_offsets]
            self._dispatch_sparse_kernel(
                logits=logits,
                row_indices=flush_rows,
                row_lengths=flush_lengths,
                row_idx_ptrs=idx_ptrs,
                row_val_ptrs=val_ptrs,
                value_dtype=value_dtype,
                current_stream=current_stream,
                current_stream_id=current_stream_id,
            )
            scratch.last_stream_id = current_stream_id
            scratch.done_event.record(current_stream)
            packed_idx.clear()
            packed_val.clear()
            flush_rows.clear()
            flush_lengths.clear()
            flush_offsets.clear()
            used = 0

        for bias_id, target_rows in host_groups.items():
            payload = self._host_payloads[bias_id]
            pos = 0
            while pos < payload.length:
                if used == scratch.capacity:
                    _flush()
                take = min(payload.length - pos, scratch.capacity - used)
                packed_idx.append(payload.indices[pos : pos + take])
                packed_val.append(payload.values[pos : pos + take])
                for r_idx in target_rows:
                    flush_rows.append(r_idx)
                    flush_lengths.append(take)
                    flush_offsets.append(used)
                used += take
                pos += take
        _flush()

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
                provided (batched sampler dispatch), deterministic request-specific bias
                validation errors discovered once logits dtype/width are known (such as
                target-dtype overflow or width mismatch) are isolated to the offending
                requests and recorded here so healthy peers in the batch still sample.
        """
        if not logits.is_cuda or logits.device != self._device:
            raise ValueError(
                f"EmbeddingBiasCache.apply_bias requires CUDA logits on {self._device}, "
                f"got {logits.device}"
            )
        if logits.ndim != 2 or logits.size(-1) <= 0:
            raise ValueError(f"Expected 2-D logits tensor, got {tuple(logits.shape)}")
        self.bind_logits_format(logit_dtype=logits.dtype, vocab_size=logits.size(-1))

        value_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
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
                    rejected_err = getattr(req, "_embedding_bias_rejected_error", None)
                    if isinstance(rejected_err, str):
                        if invalid_requests is None:
                            raise ValueError(rejected_err)
                        invalid_requests.append((req.py_request_id, rejected_err))
                        row_offset += num_rows
                        continue
                    biased_req_slots.append((req, seq_slot))
                    for row_idx in range(row_offset, row_offset + num_rows):
                        row_indices.append(row_idx)
                        row_slots.append(seq_slot)
            row_offset += num_rows

        if not row_indices:
            return

        rejected_slots = self._update(
            biased_req_slots,
            overflow_threshold=overflow_threshold,
            value_dtype=value_dtype,
            invalid_requests=invalid_requests,
        )
        if rejected_slots:
            filtered_indices: list[int] = []
            filtered_slots: list[int] = []
            for r_idx, slot in zip(row_indices, row_slots, strict=True):
                if slot not in rejected_slots:
                    filtered_indices.append(r_idx)
                    filtered_slots.append(slot)
            row_indices = filtered_indices
            row_slots = filtered_slots
            if not row_indices:
                return

        gpu_rows: list[int] = []
        gpu_lengths: list[int] = []
        gpu_idx_ptrs: list[int] = []
        gpu_val_ptrs: list[int] = []
        host_groups: dict[int, list[int]] = {}
        current_stream = torch.cuda.current_stream(self._device)
        current_stream_id = current_stream.cuda_stream
        for r_idx, seq_slot in zip(row_indices, row_slots, strict=True):
            bias_id = self._slot_to_request[seq_slot][1]
            payload = self._bias_payloads.get(bias_id)
            if payload is not None:
                gpu_rows.append(r_idx)
                gpu_lengths.append(payload.length)
                gpu_idx_ptrs.append(payload.idx_ptr)
                gpu_val_ptrs.append(payload.val_ptr)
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
            else:
                group = host_groups.get(bias_id)
                if group is None:
                    host_groups[bias_id] = [r_idx]
                else:
                    group.append(r_idx)

        if gpu_rows:
            self._dispatch_sparse_kernel(
                logits=logits,
                row_indices=gpu_rows,
                row_lengths=gpu_lengths,
                row_idx_ptrs=gpu_idx_ptrs,
                row_val_ptrs=gpu_val_ptrs,
                value_dtype=value_dtype,
                current_stream=current_stream,
                current_stream_id=current_stream_id,
            )
        if host_groups:
            self._apply_host_biases(
                logits=logits,
                host_groups=host_groups,
                value_dtype=value_dtype,
                current_stream=current_stream,
                current_stream_id=current_stream_id,
            )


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
