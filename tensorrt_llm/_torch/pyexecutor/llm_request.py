# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python extensions for executor requests."""

import itertools
import os
from copy import copy, deepcopy
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (TYPE_CHECKING, Any, Dict, Hashable, List, Optional, Union,
                    cast)

import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.prefix_pull import \
    prefix_pull_enabled
from tensorrt_llm._torch.pyexecutor.kv_cache.subagent_idle_drop import \
    subagent_idle_drop_requested
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings import executor as tllm_executor
from tensorrt_llm.executor.result import SimpleTokenLogprobs, TokenLogprobs
from tensorrt_llm.inputs.multimodal import strip_mm_encoder_inputs
from tensorrt_llm.inputs.registry import get_multimodal_encoder_item_metadata
from tensorrt_llm.sampling_params import LogprobMode

SamplingConfig = tllm_executor.SamplingConfig

MAX_SPEC_DECODE_POSITIONS = 16
'''
CONTEXT_INIT: typing.ClassVar[LlmRequestState]  # value = <LlmRequestState.CONTEXT_INIT: 2>
ENCODER_INIT: typing.ClassVar[LlmRequestState]  # value = <LlmRequestState.ENCODER_INIT: 1>
GENERATION_COMPLETE: typing.ClassVar[
    LlmRequestState]  # value = <LlmRequestState.GENERATION_COMPLETE: 5>
GENERATION_IN_PROGRESS: typing.ClassVar[
    LlmRequestState]  # value = <LlmRequestState.GENERATION_IN_PROGRESS: 3>
GENERATION_TO_COMPLETE: typing.ClassVar[
    LlmRequestState]  # value = <LlmRequestState.GENERATION_TO_COMPLETE: 4>
UNKNOWN: typing.ClassVar[LlmRequestState]  # value = <LlmRequestState.UNKNOWN: 0>
'''
LlmRequestState = tensorrt_llm.bindings.LlmRequestState
LlmRequestType = tensorrt_llm.bindings.internal.batch_manager.LlmRequestType

ExecutorRequest = tllm_executor.Request
ExecutorResponse = tllm_executor.Response
FinishReason = tllm_executor.FinishReason

REQUEST_TYPE_MAPPING = {
    tllm_executor.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION:
    LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION,
    tllm_executor.RequestType.REQUEST_TYPE_CONTEXT_ONLY:
    LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
    tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY:
    LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
}

# Internal request id for the attention-DP padding dummy. Generated real
# request ids do not use 0; disaggregated global ids use a separate high range.
ATTENTION_DP_DUMMY_REQUEST_ID = 0
# The request id of each attention-DP rank's padding reserve: the KV cache
# of a generation dummy, held for the executor's lifetime, under which every
# reserve use (``py_from_adp_pad_reserve``) pads an empty batch
# (``PyExecutor._acquire_adp_pad_reserve``). Below the KV manager's guard page id
# (``CUDA_GRAPH_DUMMY_REQUEST_ID - (1 << 20)``), outside the CUDA-graph dummy
# window.
ADP_PAD_RESERVE_REQUEST_ID = (1 << 64) - 1 - (1 << 21)


def is_adp_pad_request_id(request_id: int) -> bool:
    """Whether a batch row with this id is an attention-DP padding row.

    The pad builds every such row under one of two ids: the empty-batch dummy
    (``is_attention_dp_dummy``) under ``ATTENTION_DP_DUMMY_REQUEST_ID`` and each
    use of the padding reserve (``py_from_adp_pad_reserve``) under
    ``ADP_PAD_RESERVE_REQUEST_ID``; no real request is given either. For code
    that sees request ids but not requests (speculative metadata). Warmup
    context dummies also use id 0.
    """
    return request_id == ATTENTION_DP_DUMMY_REQUEST_ID or request_id == ADP_PAD_RESERVE_REQUEST_ID


# TRTLLM_DISAGG_GEN_ADMIT_FAST=1 (default off): a generation-only request
# (disaggregated GEN admission) hands its prompt to the LlmRequest constructor
# as an int32 array of the executor request's tokens (one memcpy), which the
# constructor memcpy's. The default path reads ``input_token_ids`` (a new
# Python list, one PyLong per token) and the constructor casts that list back
# element by element; both are linear in the prompt length on the GIL-held
# merge step of the owning rank. The tokens stored in the request are the same either way. Needs the
# ``input_token_ids_array`` binding; without it the default path is taken.
_DISAGG_GEN_ADMIT_FAST = os.environ.get("TRTLLM_DISAGG_GEN_ADMIT_FAST") == "1"


class MultimodalEncoderRequestError(ValueError):
    """A request-scoped MM encoder state or output contract violation."""


class MultimodalEncoderProgress(Enum):
    """Python-only progress derived from request-local MM item outputs.

    Only `READY` gates control flow today (`is_multimodal_encoder_ready`);
    `PENDING`/`PARTIAL` are the intermediate states the item-level chunked
    MM prefill follow-up will consume (per-chunk readiness) and document the
    FCFS priority in the meantime."""

    PENDING = auto()
    """No MM item of the request has an encoder output yet."""

    PARTIAL = auto()
    """Some but not all items are encoded; the request must continue on the
    item-scheduling path until every item has an output."""

    READY = auto()
    """No further encoder work is needed: every item is encoded, a
    precomputed embedding was supplied, or the request has no MM payload."""


class _Unset:
    """Sentinel for a memo that has not been computed yet.

    Distinct from `None`, which is a real result: the request cannot build
    stable cache keys and its items always encode.
    """


_UNSET = _Unset()


@dataclass
class MultimodalEncoderRequestState:
    """Per-item MM encoder bookkeeping owned by one request.

    Created at admission by `initialize_multimodal_encoder_request` for
    requests whose raw MM payloads run through the item scheduler; the
    request's `py_mm_encoder_state` is `None` otherwise. Items are written by
    the single `record()` writer from two sources — fresh encoder outputs and
    read-through encoder-cache hits — so validation cannot diverge between
    them.

    The request's embeddings live in **one contiguous buffer**, sized from the
    declared item lengths and allocated by the first `record()` (the point at
    which the encoder's row shape, dtype and device become known). Each item
    is copied into its own row range, so the buffer is the request's *final*
    storage: it neither aliases the encoder's batch output nor a cache entry
    that could be evicted under it, and the prefill path consumes it as-is
    rather than concatenating per-item tensors into a second full copy.

    That one allocation is the whole of the request's residency, so the byte
    budget charges it once, from its first item until the request is
    stripped. The scheduler derives the budget from live states each tick,
    which makes clearing the state *the* release; there is no release call to
    forget or replay.

    The state is rank-local and never crosses a serialization boundary:
    schedule distribution carries request/item IDs only, and every rank
    constructs its own state at admission.
    """

    embedding_lengths: List[int]
    """Declared embedding row count of each atomic item, in prompt order.
    `record()` validates incoming tensors against these."""

    encoder_token_lengths: List[int]
    """Validated encoder attention-token cost of each atomic item.

    Admission copies these values from the request metadata so scheduling
    never has to re-validate user input inside the scheduler loop.
    """

    recorded: List[bool]
    """Whether each atomic item has been written into `embeddings`, in prompt
    order."""

    cache_item_keys: Union[List[Hashable], None, "_Unset"] = _UNSET
    """Memoized per-item encoder cache keys, or `None` once known to be
    unkeyable. Derived from the request's content hashes and item metadata,
    both fixed at admission, so this never goes stale and is computed on the
    first iteration that schedules any of the request's items rather than on
    every one. `_UNSET` distinguishes "not computed yet" from "computed, and
    this request cannot participate in the cache"."""

    embeddings: Optional[torch.Tensor] = None
    """Contiguous ``[sum(embedding_lengths), ...]`` storage for every item of
    this request, allocated by the first `record()`. Published by reference at
    `finalize()` and released when the request is stripped, so its
    presence is exactly what the byte budget charges."""

    @classmethod
    def from_embedding_lengths(
        cls,
        embedding_lengths: List[int],
        *,
        encoder_token_lengths: Optional[List[int]] = None
    ) -> "MultimodalEncoderRequestState":
        if encoder_token_lengths is None:
            encoder_token_lengths = embedding_lengths
        return cls(embedding_lengths=list(embedding_lengths),
                   encoder_token_lengths=list(encoder_token_lengths),
                   recorded=[False] * len(embedding_lengths))

    def __post_init__(self) -> None:
        if not (len(self.embedding_lengths) == len(self.encoder_token_lengths)
                == len(self.recorded)):
            raise ValueError("MM encoder token and embedding lengths must have "
                             "exactly one entry per item slot")
        # Row offsets are fixed once the declared lengths are known, so derive
        # them here rather than re-summing the prefix on every `record()`
        # (quadratic in the item count, and every caller now routes through
        # `record`). Has one extra entry so `_row_starts[i + 1]` is the end of
        # item `i`; the last is the buffer's total row count.
        self._row_starts = list(
            itertools.accumulate(self.embedding_lengths, initial=0))

    @property
    def num_items(self) -> int:
        return len(self.recorded)

    @property
    def has_storage(self) -> bool:
        """Whether this request's embedding buffer is allocated.

        The scheduler reads this to charge the byte budget once per request:
        the first scheduled item allocates storage for *all* of them, so
        later items of the same request cost nothing more.
        """
        return self.embeddings is not None

    @property
    def progress(self) -> MultimodalEncoderProgress:
        if all(self.recorded):
            return MultimodalEncoderProgress.READY
        if any(self.recorded):
            return MultimodalEncoderProgress.PARTIAL
        return MultimodalEncoderProgress.PENDING

    def pending_item_indices(self) -> List[int]:
        """Indices of items that still need an encoder output, prompt order."""
        return [
            item_idx for item_idx, done in enumerate(self.recorded) if not done
        ]

    def record(self, item_idx: int, output: torch.Tensor) -> None:
        """Copy one item's encoder output into its row range of the buffer.

        The first call allocates the buffer for every item of the request,
        which is why it is deferred to here: the row shape, dtype and device
        only become known with the first encoder output. ``output`` may be a
        view of a batched encoder output or a read-through cache entry, and
        the copy is the single choke point that keeps the request from
        retaining the whole batch allocation through a view or aliasing a
        cache entry that can be evicted under it.

        Raises when the tensor does not match the item's declared row count,
        when the item was already recorded, or when it disagrees with the
        buffer on trailing shape/dtype/device (items of one request share one
        contiguous embedding).
        """
        expected_rows = self.embedding_lengths[item_idx]
        if output.shape[0] != expected_rows:
            raise MultimodalEncoderRequestError(
                f"MM item {item_idx} produced {output.shape[0]} embeddings; "
                f"expected {expected_rows}")
        if self.recorded[item_idx]:
            raise MultimodalEncoderRequestError(
                f"MM item {item_idx} was already recorded; items are "
                "encoded at most once per request")
        if self.embeddings is None:
            self.embeddings = torch.empty(
                (self._row_starts[-1], *output.shape[1:]),
                dtype=output.dtype,
                device=output.device)
        elif (self.embeddings.shape[1:] != output.shape[1:]
              or self.embeddings.dtype != output.dtype
              or self.embeddings.device != output.device):
            raise MultimodalEncoderRequestError(
                "MM encoder items for one request must have matching "
                "output shape, dtype, and device")
        start = self._row_starts[item_idx]
        self.embeddings[start:start + expected_rows].copy_(output.detach())
        self.recorded[item_idx] = True

    def resident_output_bytes(self, bytes_per_encoder_embedding: int) -> int:
        """Bytes of encoder output this request holds on the device.

        The scheduler sums this over live states every tick to derive the
        occupied share of the encoder output byte budget; there is no
        separate accounting to keep in sync.

        The buffer covers every item from the first `record()` onward, so a
        partially encoded request already charges its full footprint — which
        is what it actually occupies — and keeps charging it after
        `finalize()` until the request is stripped post-prefill.
        """
        if self.embeddings is None:
            return 0
        return self._row_starts[-1] * bytes_per_encoder_embedding

    def finalize(self, multimodal_data: Dict[str, Any]) -> bool:
        """Publish the request's embedding once every item is recorded.

        Attaches the buffer as ``multimodal_embedding`` and drops the raw
        pre-encoder inputs. The buffer is already the contiguous form the
        prefill path wants, so publishing is a reference — nothing is copied
        here and nothing downstream concatenates the items back together.

        The state keeps its own reference so `resident_output_bytes()` still
        charges the rows, which stay resident until the request is stripped
        post-prefill. Both references die together at that strip.
        No-op returning ``False`` while any item is still pending.
        """
        if not self.recorded or not all(self.recorded):
            return False
        multimodal_data["multimodal_embedding"] = self.embeddings
        strip_mm_encoder_inputs(multimodal_data)
        return True


if TYPE_CHECKING:
    from .sampler.sampler_strategy import Strategy


@dataclass(slots=True)
class PerfTimingInfo:
    """Stores performance timing information for a request."""
    # Per-step metrics list (generation phase)
    step_metrics: List[Dict] = field(default_factory=list)
    # Per-chunk metrics list (context/prefill phase, similar to step_metrics)
    # Non-chunked prefill = single-element list. Each entry stores CPU times and GPU events.
    ctx_chunk_metrics: List[Dict] = field(default_factory=list)
    # Temporary step timing (current iteration)
    forward_start_time: Optional[float] = None
    forward_end_time: Optional[float] = None
    sample_start_time: Optional[float] = None
    sample_end_time: Optional[float] = None
    # GPU events for current step/chunk timing
    gpu_forward_start_event: Optional[torch.cuda.Event] = None
    gpu_forward_end_event: Optional[torch.cuda.Event] = None
    gpu_sample_end_event: Optional[torch.cuda.Event] = None
    # Context phase GPU timing totals (ms) - sum of all chunks
    ctx_gpu_forward_time: Optional[float] = None
    ctx_gpu_sample_time: Optional[float] = None
    # Flag: set after the last ctx chunk is saved (py_decoding_iter == 1)
    ctx_chunks_complete: bool = False
    # The attention-DP rank that ran the request (PerfMetricsManager.dp_rank; None without attention DP): the final
    # response's time_breakdown_metrics["dp_rank"], so a perf_metrics row says which rank decoded it.
    dp_rank: Optional[int] = None


def time_breakdown_metrics_of(
        timing: Optional[PerfTimingInfo]) -> Optional[Dict]:
    """A final response's time_breakdown_metrics from the request's PerfTimingInfo: its step and context-chunk
    metrics (copies), its context GPU totals and, with attention DP, the rank that ran it (dp_rank); None without
    timing or without any of them."""
    if timing is None:
        return None
    out = {}
    if timing.step_metrics:
        out['step_metrics'] = timing.step_metrics.copy()
    if timing.ctx_chunk_metrics:
        out['ctx_chunk_metrics'] = timing.ctx_chunk_metrics.copy()
    if timing.ctx_gpu_forward_time is not None:
        out['ctx_gpu_forward_time'] = timing.ctx_gpu_forward_time
    if timing.ctx_gpu_sample_time is not None:
        out['ctx_gpu_sample_time'] = timing.ctx_gpu_sample_time
    if getattr(timing, 'dp_rank', None) is not None:
        out['dp_rank'] = int(timing.dp_rank)
    return out or None


class LogitsStorage:

    def __init__(
        self,
        *,
        seq_length: int,
        use_device_memory=True,
        extra_token_for_overlap_scheduler=False,
        use_chunked_generation_logits=False,
        chunk_size=8
    ):  # logic adpted from HandleGenerationLogits.cpp to use chunked transfer
        if extra_token_for_overlap_scheduler:
            # Exclude last logits is used when overlap scheduler is used, that generates one extra token,
            # so we should make sure there's memory for that extra +1.
            seq_length += 1
        self.seq_length = seq_length
        self.use_device_memory = use_device_memory
        self.use_chunked_generation_logits = use_chunked_generation_logits
        self.chunk_size = chunk_size
        self._logits_indices: list[tuple[int, int]] = []

        # Lazily initialized by _init() upon first append()
        self._storage: torch.Tensor | None = None
        self.beam_width = -1
        self.vocab_size = -1

        # Chunked mode: device-side fragments
        if use_chunked_generation_logits:
            self._device_fragments: List[torch.Tensor] = []
            self._current_position = 0

    def _init(self, logits: torch.Tensor):
        _, self.beam_width, self.vocab_size = logits.shape

        if self.use_device_memory:
            self._storage = torch.empty(
                (self.seq_length, self.beam_width, self.vocab_size),
                dtype=logits.dtype,
                device='cuda',
                requires_grad=False)
        else:
            self._storage = torch.empty(
                (self.seq_length, self.beam_width, self.vocab_size),
                dtype=logits.dtype,
                device='cpu',
                pin_memory=prefer_pinned(),
                requires_grad=False)

    def _init_chunked_storage(self, logits: torch.Tensor):
        # with chunked mode, we only use cpu memory
        _, self.beam_width, self.vocab_size = logits.shape

        self._storage = torch.empty(
            (self.seq_length, self.beam_width, self.vocab_size),
            dtype=logits.dtype,
            device='cpu',
            pin_memory=prefer_pinned(),
            requires_grad=False)

    def append(self, logits: torch.Tensor):
        if logits.ndim == 2:
            logits = logits.unsqueeze(1)
        assert logits.ndim == 3, f"Bad logits shape, expect [num_tokens, beam_width, vocab_size], got {logits.shape}"

        if self.use_chunked_generation_logits:
            if self.beam_width == -1:
                self._init_chunked_storage(logits)
            self._add_fragment(logits)
        else:
            if self.beam_width == -1:
                self._init(logits)

            assert logits.size(1) == self.beam_width, "Beam width mismatch"

            position = 0 if not self._logits_indices else self._logits_indices[
                -1][1]
            new_position = logits.size(0) + position
            if new_position > self.seq_length:
                raise ValueError(
                    f"LogitsStorage overflow. This storage can only hold {self.seq_length} logits "
                    f"({position} already filled) but trying to append {logits.size(0)} more logits"
                )

            self._storage[position:new_position].copy_(logits,
                                                       non_blocking=True)
            self._logits_indices.append((position, new_position))

    def get(self, all_logits: bool, exclude_last: bool) -> torch.Tensor | None:
        """Returns the used logits storage if there are any, otherwise, returns None.

        Args:
            all_logits: If True, return all logits; if False, return only the last chunk of logits.
            exclude_last: If True, drop the entire last chunk. Requires at least 2 chunks to have been appended.
                This is used when overlap scheduler is enabled to discard the extra iteration's logits.
        """
        if self._storage is None:
            return None

        try:
            # When exclude_last=True, we expect at least 2 chunks and drop the whole last chunk
            last = -2 if exclude_last else -1
            start = 0 if all_logits else self._logits_indices[last][0]
            end = self._logits_indices[last][1]
            return self._storage[start:end]
        except IndexError:
            return None

    def _add_fragment(self, logits: torch.Tensor):
        """Add a logits fragment to device storage"""
        self._device_fragments.append(logits.clone())

        # Streaming mode: transfer immediately after each fragment (self.chunk_size=1).
        # Non-streaming mode: batch transfer every chunk_size steps.
        if len(self._device_fragments) == self.chunk_size:
            self._transfer_chunk_to_host()

    def _transfer_chunk_to_host(self):
        """Transfer accumulated fragments to host"""
        if not self._device_fragments:
            return

        # Allocate host storage if needed
        assert self._storage is not None, "Storage should be initialized"

        # Merge fragments on device first
        merged_logits = torch.cat(self._device_fragments, dim=0)

        # Copy to host (device-to-host transfer)
        end_pos = self._current_position + len(self._device_fragments)
        self._storage[self._current_position:end_pos].copy_(merged_logits,
                                                            non_blocking=True)

        # Update position and clear fragments
        self._logits_indices.append((self._current_position, end_pos))
        self._current_position = end_pos
        self._device_fragments.clear()

    def finalize_chunked_transfer(self):
        """Force transfer of any remaining fragments to host (for chunked mode)"""
        if self.use_chunked_generation_logits and self._device_fragments:
            self._transfer_chunk_to_host()


class LogProbStorage:
    beam_width: int = -1
    log_probs: list[TokenLogprobs] | list[SimpleTokenLogprobs]
    cum_log_probs: list[float]

    def _init(self, first_input: list[TokenLogprobs]
              | list[SimpleTokenLogprobs]):
        self.beam_width = len(first_input)
        self.log_probs = [[] for _ in range(self.beam_width)]
        self.cum_log_probs = [0 for _ in range(self.beam_width)]

    def append(self,
               new_probs: list[TokenLogprobs] | list[SimpleTokenLogprobs],
               cum_log_probs: Optional[list[float]] = None):
        """
        new_probs: [beam_width, num_tokens]; per-token entry is either a
            ``dict[int, Logprob]`` (default) or a ``float`` (simple format).
        cum_log_probs: [beam_width]
        """
        if self.beam_width == -1:
            self._init(new_probs)

        assert len(new_probs) == self.beam_width, "Beam width mismatch"
        for beam_idx, probs in enumerate(new_probs):
            self.log_probs[beam_idx].extend(probs)
            if cum_log_probs is not None:
                self.cum_log_probs[beam_idx] = cum_log_probs[beam_idx]
            elif probs:
                if isinstance(probs[0], dict):
                    # FIXME: This relies on the ordering of LogProb's in the dictionary.
                    #        TorchSampler ensures that the sampled logprob is in the
                    #        first position.
                    self.cum_log_probs[beam_idx] += sum(
                        next(iter(prob.values())).logprob for prob in probs)
                else:
                    # Simple format: probs is SimpleTokenLogprobs (list[float]).
                    self.cum_log_probs[beam_idx] += sum(probs)

    def set_log_probs(self, log_probs: list[TokenLogprobs]
                      | list[SimpleTokenLogprobs], cum_log_probs: list[float]):
        """
        Reset the storage and refill it with new values
        log_probs: [beam_width, num_tokens]
        cum_log_probs: [beam_width]
        """
        # reinitialize the storage to clear the lists
        self._init(log_probs)
        # append the new values
        self.append(log_probs, cum_log_probs)


class PyResult:
    """PyResult reimplements some features of `bindings.executor.Result` in Python"""

    @dataclass
    class Diff:
        """
        Diff is used to track the changes of the PyResult.
        It is designed to incrementally sync the PyResult to other ranks
        by `get_diff` on one rank and `apply_diff` on other ranks.
        """
        exclude_last_generation_logits: bool | None = None
        context_logits_list: list[torch.Tensor] = field(default_factory=list)
        generation_logits_list: list[torch.Tensor] = field(default_factory=list)
        reset_log_probs: tuple[list[TokenLogprobs] | list[SimpleTokenLogprobs],
                               list[float] | None] | None = None
        first_gen_log_probs: TokenLogprobs | None = None
        mm_embeddings: list[dict[str, Any] | None] = None
        mrope_position_ids: dict[str, Any] | None = None
        mrope_position_deltas: dict[str, Any] | None = None
        additional_context_outputs_list: list[tuple[str, torch.Tensor]] = field(
            default_factory=list)
        additional_generation_outputs_list: list[tuple[str,
                                                       torch.Tensor]] = field(
                                                           default_factory=list)
        encoder_output: torch.Tensor | None = None

    def __init__(self,
                 *,
                 prompt_len: int,
                 max_new_tokens: int,
                 use_device_memory=True,
                 streaming=False,
                 return_log_probs: bool = False,
                 return_context_logits: bool = False,
                 return_generation_logits: bool = False,
                 exclude_last_generation_logits: bool = False,
                 use_chunked_generation_logits: bool = True,
                 chunk_size: int = 8,
                 additional_outputs: Optional[List[str]] = None):
        if streaming and use_chunked_generation_logits:
            assert chunk_size == 1, "chunk_size must be 1 in streaming mode"
        self._streaming = streaming
        self._chunk_size = chunk_size
        self._exclude_last_generation_logits = exclude_last_generation_logits

        # Note that in C++ implemnetation both context logits and generation logits are stored on host memory.
        # Here we only use host memory for generation logits if in chunked model.
        self._context_logits = LogitsStorage(
            seq_length=prompt_len,
            use_device_memory=use_device_memory,
            extra_token_for_overlap_scheduler=False,
            use_chunked_generation_logits=False
        ) if return_context_logits else None
        self._generation_logits = LogitsStorage(
            seq_length=max_new_tokens,
            use_device_memory=use_device_memory,
            extra_token_for_overlap_scheduler=exclude_last_generation_logits,
            use_chunked_generation_logits=use_chunked_generation_logits,
            chunk_size=self._chunk_size) if return_generation_logits else None
        self._log_probs = LogProbStorage() if return_log_probs else None
        self._first_gen_log_probs: Optional[TokenLogprobs] = None
        self._mm_embeddings: Optional[List[Dict[str, Any]]] = None
        self._mrope_position_ids = None
        self._mrope_position_deltas = None
        self._additional_context_outputs = {
            name: []
            for name in additional_outputs
        } if additional_outputs else None
        self._additional_generation_outputs = {
            name: []
            for name in additional_outputs
        } if additional_outputs else None
        self._encoder_output: Optional[torch.Tensor] = None
        self.diff = PyResult.Diff()

    def reset_diff(self):
        self.diff = PyResult.Diff()

    def get_diff(self) -> Diff:
        for i, context_logits in enumerate(self.diff.context_logits_list):
            self.diff.context_logits_list[i] = context_logits.to("cpu")
        for i, generation_logits in enumerate(self.diff.generation_logits_list):
            self.diff.generation_logits_list[i] = generation_logits.to("cpu")
        if self.diff.encoder_output is not None:
            self.diff.encoder_output = self.diff.encoder_output.detach().cpu()
        return self.diff

    def apply_diff(self, diff: Diff):
        if diff.exclude_last_generation_logits is not None:
            self._exclude_last_generation_logits = diff.exclude_last_generation_logits
        if len(diff.context_logits_list) > 0:
            for context_logits in diff.context_logits_list:
                self._context_logits.append(context_logits)
        if len(diff.generation_logits_list) > 0:
            for generation_logits in diff.generation_logits_list:
                self._generation_logits.append(generation_logits)
        if diff.reset_log_probs is not None:
            self._log_probs.set_log_probs(*diff.reset_log_probs)
        if diff.first_gen_log_probs is not None:
            self._first_gen_log_probs = diff.first_gen_log_probs
        if diff.mm_embeddings is not None:
            self._mm_embeddings = diff.mm_embeddings
        if diff.mrope_position_ids is not None:
            self._mrope_position_ids = diff.mrope_position_ids
            self._mrope_position_deltas = diff.mrope_position_deltas
        if diff.encoder_output is not None:
            self._encoder_output = diff.encoder_output
        if len(diff.additional_context_outputs_list) > 0:
            for name, additional_context_outputs in diff.additional_context_outputs_list:
                self._additional_context_outputs[name].append(
                    additional_context_outputs)
        if len(diff.additional_generation_outputs_list) > 0:
            for name, additional_generation_outputs in diff.additional_generation_outputs_list:
                self._additional_generation_outputs[name].append(
                    additional_generation_outputs)

    def set_exclude_last_generation_logits(
            self, exclude_last_generation_logits: bool):
        self._exclude_last_generation_logits = exclude_last_generation_logits
        self.diff.exclude_last_generation_logits = exclude_last_generation_logits

    def append_context_logits(self, context_logits: torch.Tensor):
        if self._context_logits:
            self._context_logits.append(context_logits)
            self.diff.context_logits_list.append(context_logits)

    def append_generation_logits(self, generation_logits: torch.Tensor):
        if self._generation_logits:
            self._generation_logits.append(generation_logits)
            self.diff.generation_logits_list.append(generation_logits)

    def append_log_probs(self,
                         log_probs: list[TokenLogprobs]
                         | list[SimpleTokenLogprobs],
                         cum_log_probs: Optional[list[float]] = None):
        if self._log_probs:
            self._log_probs.append(log_probs, cum_log_probs)

    def append_mm_embeddings(
        self,
        mm_embeddings: torch.Tensor,
        mm_embedding_lengths: List[int],
        mm_embedding_metadata: list[dict[str, list[int]]]
        | None = None) -> None:
        """Split concatenated embeddings by per-item lengths and create handles.

        Args:
            mm_embeddings: Concatenated multimodal embeddings tensor of shape
                [total_tokens, hidden_dim].
            mm_embedding_lengths: Per-item encoder-output embedding lengths.
            mm_embedding_metadata: Optional per-item layout data for prefill.
        """
        if mm_embedding_metadata is not None and len(
                mm_embedding_metadata) != len(mm_embedding_lengths):
            raise ValueError(
                "Embedding metadata must have one entry per multimodal item")
        split_embeddings = torch.split(mm_embeddings,
                                       mm_embedding_lengths,
                                       dim=0)

        self._mm_embeddings = [
            SharedTensorContainer.from_tensor(emb).dump_to_dict()
            for emb in split_embeddings
        ]
        if mm_embedding_metadata is not None:
            for handle, metadata in zip(self._mm_embeddings,
                                        mm_embedding_metadata,
                                        strict=True):
                handle["metadata"] = metadata
        self.diff.mm_embeddings = self._mm_embeddings

    def set_mrope_position(
        self,
        mrope_position_ids: torch.Tensor,
        mrope_position_deltas: torch.Tensor,
    ):
        self._mrope_position_ids = SharedTensorContainer.from_tensor(
            mrope_position_ids).dump_to_dict()
        self._mrope_position_deltas = SharedTensorContainer.from_tensor(
            mrope_position_deltas).dump_to_dict()
        self.diff.mrope_position_ids = self._mrope_position_ids
        self.diff.mrope_position_deltas = self._mrope_position_deltas

    def set_encoder_output(self, encoder_output: torch.Tensor):
        self._encoder_output = encoder_output
        self.diff.encoder_output = encoder_output

    def transfer_remaining_device_logits(self):
        """Finalize any remaining generation logits transfers (for chunked mode)"""
        if self._generation_logits:
            self._generation_logits.finalize_chunked_transfer()

    def append_additional_context_outputs(
            self, name: str, additional_context_outputs: torch.Tensor):
        self._additional_context_outputs[name].append(
            additional_context_outputs.to("cpu", non_blocking=True))
        self.diff.additional_context_outputs_list.append(
            (name, self._additional_context_outputs[name][-1]))

    def append_additional_generation_outputs(
            self, name: str, additional_generation_outputs: torch.Tensor):
        self._additional_generation_outputs[name].append(
            additional_generation_outputs.to("cpu", non_blocking=True))
        self.diff.additional_generation_outputs_list.append(
            (name, self._additional_generation_outputs[name][-1]))

    def set_log_probs(self, log_probs: list[TokenLogprobs]
                      | list[SimpleTokenLogprobs], cum_log_probs: list[float]):
        """
        Set log_probs and cum_log_probs to the new values
        log_probs: [beam_width, num_tokens]
        cum_log_probs: [beam_width]
        """
        if self._log_probs:
            self._log_probs.set_log_probs(log_probs, cum_log_probs)
            self.diff.reset_log_probs = (log_probs, cum_log_probs)

    def set_first_gen_log_probs(self, log_probs: TokenLogprobs):
        self._first_gen_log_probs = log_probs
        self.diff.first_gen_log_probs = log_probs

    @property
    def context_logits(self) -> torch.Tensor | None:
        if self._context_logits is None or (storage := self._context_logits.get(
                all_logits=True, exclude_last=False)) is None:
            return None
        return storage[:, 0]  # remove beam_width axis for context

    @property
    def generation_logits(self) -> torch.Tensor | None:
        # Internal storage: [seq_length, beam_width, vocab_size]
        # API expect: [beam_width, seq_length, vocab_size]
        if not self._generation_logits:
            return None

        storage = self._generation_logits.get(
            all_logits=not self._streaming,
            exclude_last=self._exclude_last_generation_logits)
        if storage is None:
            return None
        return storage.transpose(0, 1)

    def get_latest_logits_unexcluded(self) -> torch.Tensor | None:
        """Read the latest logits chunk, bypassing exclude_last_generation_logits.

        Unlike the generation_logits property, this always returns the most
        recent chunk regardless of the exclusion flag.  Callers are responsible
        for ensuring the timing is correct (e.g. calling before the next
        forward pass appends new logits).
        """
        if not self._generation_logits:
            return None
        storage = self._generation_logits.get(all_logits=False,
                                              exclude_last=False)
        if storage is None:
            return None
        return storage.transpose(0, 1)

    @property
    def log_probs(
            self) -> list[TokenLogprobs] | list[SimpleTokenLogprobs] | None:
        if not self._log_probs or not hasattr(self._log_probs, 'log_probs'):
            return None
        return self._log_probs.log_probs

    @property
    def cum_log_probs(self) -> list[float] | None:
        if not self._log_probs or not hasattr(self._log_probs, 'cum_log_probs'):
            return None
        return self._log_probs.cum_log_probs

    @property
    def first_gen_log_probs(self) -> TokenLogprobs | None:
        return self._first_gen_log_probs

    @property
    def mm_embedding_handles(self) -> List[Dict[str, Any]] | None:
        """Returns a list of SharedTensorContainer handles, one per multimodal item."""
        return self._mm_embeddings

    @property
    def mrope_position_ids_handle(self) -> Dict[str, Any] | None:
        # NOTE: when populated, the returned `dict` contains the information necessary to rebuild
        # the `SharedTensorContainer` using the `from_dict` class method.
        return self._mrope_position_ids

    @property
    def mrope_position_deltas_handle(self) -> Dict[str, Any] | None:
        # NOTE: when populated, the returned `dict` contains the information necessary to rebuild
        # the `SharedTensorContainer` using the `from_dict` class method.
        return self._mrope_position_deltas

    @property
    def additional_context_outputs(self) -> Dict[str, torch.Tensor] | None:
        if self._additional_context_outputs is None:
            return None
        outputs = {}
        for name, output_list in self._additional_context_outputs.items():
            if len(output_list) == 0:
                continue
            outputs[name] = torch.cat(
                output_list, dim=0) if len(output_list) > 1 else output_list[0]
        return outputs

    @property
    def additional_generation_outputs(self) -> Dict[str, torch.Tensor] | None:
        if self._additional_generation_outputs is None:
            return None
        outputs = {}
        for name, output_list in self._additional_generation_outputs.items():
            if len(output_list) == 0:
                continue
            outputs[name] = torch.cat(
                output_list, dim=0) if len(output_list) > 1 else output_list[0]
        return outputs

    @property
    def encoder_output(self) -> torch.Tensor | None:
        return self._encoder_output


class LlmResult:
    """LlmResult wraps `bindings.executor.Result` but detour some features to Python implementation"""
    py_result_properties = frozenset(
        ('context_logits', 'generation_logits', 'log_probs', 'cum_log_probs',
         'first_gen_log_probs', 'mm_embedding_handles',
         'additional_context_outputs', 'additional_generation_outputs',
         'encoder_output', 'mrope_position_ids_handle',
         'mrope_position_deltas_handle'))

    def __init__(self,
                 result: Union[bytes, tensorrt_llm.bindings.executor.Result],
                 py_result: PyResult,
                 is_final: bool = False,
                 time_breakdown_metrics: Optional[Dict] = None):
        self._result = result
        self._py_result = py_result
        self.is_final = is_final
        self.cached_tokens = 0
        # Cumulative (accepted, drafted) speculative-decoding draft-token
        # totals from the PyTorch executor; used to backfill
        # RequestPerfMetrics.speculative_decoding on the client side
        # (GenerationResultBase._handle_sequence). None when no drafting ran.
        self.spec_dec_totals = None
        # Context-worker usage for gen-first disagg, delivered via the
        # KV-transfer aux buffer (see _maybe_attach_ctx_usage).
        self.ctx_usage = None
        # Time breakdown metrics for performance analysis
        # Contains: step_metrics (list), ctx_gpu_forward_time (float), ctx_gpu_sample_time (float)
        self.time_breakdown_metrics = time_breakdown_metrics

    def __getattr__(self, item):
        if item in self.py_result_properties:
            return getattr(self._py_result, item)
        if item == 'is_final':
            return object.__getattribute__(self, 'is_final')
        result = object.__getattribute__(self, '_result')
        return getattr(result, item)

    def deserialize(self):
        self._result = tensorrt_llm.bindings.executor.deserialize_result(
            self._result)

    def get_result(self):
        if tmp_res := tensorrt_llm.bindings.executor.deserialize_result(
                self._result):
            return tmp_res
        return None


@dataclass
class LlmResponse:
    request_id: int
    error_msg: Optional[str] = None
    result: Optional[LlmResult] = None
    client_id: Optional[int] = None

    def has_error(self):
        return self.error_msg is not None

    def clear_context_logits(self):
        """Clear context logits from the response result.

        This is used to drop context logits after prompt_logprobs have been computed
        when the user didn't explicitly request them.
        """
        if self.result and hasattr(self.result, '_py_result'):
            py_result = self.result._py_result
            if hasattr(py_result, '_context_logits'):
                py_result._context_logits = None


class LlmRequest(tensorrt_llm.bindings.internal.batch_manager.LlmRequest):
    """LlmRequest wraps `bindings.internal.batch_manager.LlmRequest`
    but detour some features to Python implementation"""

    def __init__(
            self,
            *args,
            # Detour handling of some parameters
            client_id: int = None,
            return_log_probs: bool = False,
            return_context_logits: bool = False,
            return_generation_logits: bool = False,
            return_logits_device_memory: bool = True,
            exclude_last_generation_logits: bool = False,
            additional_outputs: Optional[List[str]] = None,
            return_perf_metrics: bool = False,
            stop_words_list: list[list[int]] | None = None,
            llm_request: Optional[
                tensorrt_llm.bindings.internal.batch_manager.LlmRequest] = None,
            is_draft: bool = False,
            seq_slot: Optional[int] = None,
            target_seq_slot: Optional[int] = None,
            num_logprobs: int = 0,
            is_first_draft: bool = False,
            use_chunked_generation_logits: bool = True,
            logits_chunk_size: int = 8,
            logprobs_mode: LogprobMode = LogprobMode.RAW,
            logprobs_simple_format: bool = False,
            return_routed_experts: bool = False,
            **kwargs):
        self.py_sampling_strategy: "Strategy | None" = None

        self.py_logits_post_processors = kwargs.pop("py_logits_post_processors",
                                                    None)
        # Owned entirely on the Python side: the TorchSampler is the only
        # consumer, so the C++ request no longer carries a copy.
        self.py_embedding_bias: Optional[torch.Tensor] = kwargs.pop(
            "embedding_bias", None)
        self.py_position_ids: list[int] | None = kwargs.pop(
            "position_ids", None)
        self.py_guided_decoding_params = kwargs.pop("guided_decoding_params",
                                                    None)
        self.py_end_id: Optional[int] = kwargs.pop("end_id", None)
        self.py_lora_path: str | None = kwargs.pop("py_lora_path", None)
        # Multimodal data
        self.py_multimodal_data = kwargs.pop("py_multimodal_data", None)
        self.py_mm_item_order = kwargs.pop("py_mm_item_order", None)
        # Per-item MM encoder state, created at admission by
        # `initialize_multimodal_encoder_request` when raw MM payloads must
        # run through the item scheduler; `None` otherwise (also the
        # request-kind signal: state presence == item-scheduling request).
        self.py_mm_encoder_state: Optional[MultimodalEncoderRequestState] = None
        encoder_input_tokens = kwargs.get("encoder_input_tokens")
        encoder_output_len = kwargs.get("encoder_output_len")
        # Python-side handle to the encoder feature tensor (audio enc-dec
        # models): the C++ binding takes the kwarg but exposes no getter, so
        # the encoder step reads it here. Kept for the request's lifetime —
        # pause() re-enters ENCODER_INIT and re-runs the encoder from it.
        self.py_encoder_input_features = kwargs.get("encoder_input_features")
        return_encoder_output = bool(kwargs.get("return_encoder_output", False))
        if return_encoder_output:
            kwargs["return_encoder_output"] = False
        if (llm_request is None and encoder_input_tokens is not None
                and encoder_output_len is None):
            encoder_output_len = len(encoder_input_tokens)
            kwargs["encoder_output_len"] = encoder_output_len

        # Cross-iter MM encoder prefetch event: stamped by the side-stream
        # producer in `modeling_multimodal_mixin._dispatch_cross_iter_prefetch`
        # and consumed (then cleared) in `DecoderRunner._prepare_inputs` when
        # the request is next scheduled.
        self.py_mm_encoder_event: Optional[torch.cuda.Event] = None

        if llm_request is not None:
            super().__init__(llm_request)
        else:
            super().__init__(*args,
                             client_id=client_id,
                             return_log_probs=return_log_probs,
                             return_context_logits=False,
                             return_generation_logits=False,
                             return_perf_metrics=return_perf_metrics,
                             **kwargs)
        if encoder_output_len is not None and not hasattr(
                self, "encoder_output_len"):
            self.encoder_output_len = int(encoder_output_len)
        if encoder_input_tokens is not None and not hasattr(
                self, "encoder_tokens"):
            encoder_tokens = (encoder_input_tokens.tolist() if hasattr(
                encoder_input_tokens, "tolist") else list(encoder_input_tokens))
            self.encoder_tokens = encoder_tokens
        self.py_return_encoder_output = return_encoder_output
        self.py_client_id = client_id
        self.py_request_id = self.request_id
        self.py_llm_request_type = self.llm_request_type
        self.py_min_length = self.sampling_config.min_tokens
        self.py_helix_is_inactive_rank = False
        # Manager-owned helix decode-step counter; see
        # KVCacheManagerV2._set_helix_rank_fields.
        self.py_helix_decode_group_index = 0
        self.py_draft_logits = None
        self.py_target_probs = None
        self.py_per_pos_drafted = [0] * MAX_SPEC_DECODE_POSITIONS
        self.py_per_pos_accepted = [0] * MAX_SPEC_DECODE_POSITIONS
        # Cumulative spec-decode counters backing
        # RequestPerfMetrics.speculative_decoding for return_perf_metrics. The
        # C++ runtime fills that section in updateNumTokensPerIteration(),
        # which the PyTorch flow (TorchSampler) never calls, so the PyTorch
        # executor accumulates these instead (exact, unlike the per-pos arrays
        # capped at MAX_SPEC_DECODE_POSITIONS) and attaches them to the
        # response (see PyExecutor._handle_responses / LlmResult.spec_dec_totals).
        self.py_total_draft_tokens = 0
        self.py_total_accepted_draft_tokens = 0
        self.is_attention_dp_dummy = False
        self.is_cuda_graph_dummy = False
        self.py_kv_transfer_start_time = None
        self.py_kv_transfer_timed_out = False
        # Disagg gen: True only when the received KV range is verified as
        # written (attested byte coverage of the published destination on
        # every rank). Gates reuse-tree admission, fail-closed; see
        # KvCacheTransceiverV2.commit_blocks_for_reuse.
        self.py_kv_transfer_verified = False
        # Prevent recreation after a send session drops peer registration.
        self.py_kv_send_session_retired = False

        # Encoder-decoder runtime state. ``py_encoder_output`` holds the
        # packed encoder hidden states produced by the encoder iteration as
        # a GPU buffer for cross-attention projection and fallback paths.
        # ``py_encoder_output_ready_event`` is
        # recorded on the encoder stream when those hidden states become
        # available; the scheduler queries it before admitting the request
        # to a decoder context step. ``py_skip_cross_kv_projection`` controls
        # whether the decoder's cross-attention projects K/V from
        # ``encoder_output`` (False on the first context step, the only step
        # that writes the cross pool) or reads cross-KV without projection
        # (True on later decoder steps and chunks). All three are unused for
        # decoder-only models.
        self.py_encoder_output: Optional[torch.Tensor] = None
        self.py_encoder_output_ready_event: Optional[torch.cuda.Event] = None
        self.py_skip_cross_kv_projection: bool = False

        # Performance timing info (step metrics, GPU events, context GPU timing)
        # Lazily created only when return_perf_metrics is enabled to avoid
        # overhead for every request.
        self.py_perf_timing: Optional[PerfTimingInfo] = None

        self.py_num_logprobs = num_logprobs
        self.py_return_log_probs = return_log_probs
        self.py_logprobs_simple_format = logprobs_simple_format
        # Router Replay: attach routed_experts to this request's output.
        self.py_return_routed_experts = return_routed_experts
        self.py_return_context_logits = return_context_logits
        self.py_return_generation_logits = return_generation_logits
        self.py_return_logits_device_memory = return_logits_device_memory
        self.py_additional_outputs = additional_outputs

        self.py_beam_width = cast(int, self.sampling_config.beam_width)
        self.py_is_draft = is_draft
        # If the request is a draft request, target_seq_slot is the sequence slot ID of its target request.
        self.py_target_seq_slot = target_seq_slot
        self.use_draft_model = is_draft
        # Whether the request is for the first forward of the draft model.
        self.py_is_first_draft = is_first_draft
        self.d2t = None
        self.py_disable_speculative_decoding = False

        # Chunked logits parameters
        self.py_use_chunked_generation_logits = use_chunked_generation_logits
        self.py_logits_chunk_size = logits_chunk_size if not self.streaming else 1

        self._initialize_execution_state(seq_slot=seq_slot,
                                         orig_prompt_len=self.orig_prompt_len)

        # Keep py_stop_words_list as a python list, rather than a tensor.
        self.py_stop_words_list = stop_words_list

        self.py_logprobs_mode = LogprobMode(
            logprobs_mode)  # handle passed a raw string
        self.py_disaggregated_params = None
        self.py_conversation_params = None

        self.py_num_connector_matched_tokens = 0

        # Destination pages are reported once per allocation. Destroying the
        # allocation clears this flag so replay can report its new pages.
        self.py_connector_allocation_reported = False

        # End of the connector prefix retained by this allocation, or 0. This
        # depth survives async parking; local reuse cannot reconstruct it.
        self.py_connector_served_position = 0

        self.py_result = PyResult(
            prompt_len=self.py_prompt_len,
            max_new_tokens=self.py_max_new_tokens,
            use_device_memory=return_logits_device_memory,
            streaming=self.streaming,
            return_log_probs=return_log_probs,
            return_context_logits=return_context_logits,
            return_generation_logits=return_generation_logits,
            exclude_last_generation_logits=exclude_last_generation_logits,
            use_chunked_generation_logits=self.py_use_chunked_generation_logits,
            chunk_size=self.py_logits_chunk_size,
            additional_outputs=additional_outputs)
        self.child_requests = []

    def get_beam_width_by_iter(self, for_next_iteration: bool = False) -> int:
        """Beam width of the current (or next) decoding step.

        Mirrors the C++ binding for Variable-Beam-Width-Search, clamping the
        decoding-iteration index with the array's own length so that decoding
        past the end of the array holds its last width.

        Indexed with ``py_decoding_iter``, the counter the Python sampling loop
        advances, rather than the C++ ``decoding_iter``. Under the overlap
        scheduler ``_handle_responses`` copies the former into the latter only
        once the step has been sampled, so reading ``decoding_iter`` here trails
        by one step exactly where the width is consumed: a widening schedule
        repeats a width instead of advancing, and the run ends narrower than
        beam_width_array asks for. The two counters are equal wherever the C++
        side reads the width -- the micro-batch scheduler runs before the
        sampler advances ``py_decoding_iter`` -- so the clamping formula still
        agrees with llmRequest.cpp; test_vbws_cpp_formula_matches_past_array_end
        pins that with the counters held in sync.

        The C++ implementation used to clamp with the global
        kMaxBeamWidthArrayLength constant instead, reading past the end of
        the user array and returning arbitrary widths; that is fixed in
        llmRequest.cpp and the two now agree. This override is kept because
        the C++ method is neither virtual nor trampolined, so Python callers
        would otherwise bind to whatever libtensorrt_llm.so happens to
        provide -- including a prebuilt one from before that fix, against
        which the mismatch starves the request in the micro-batch scheduler
        and decoding hangs.

        An empty array falls through to the base implementation rather than
        indexing it, matching the emptiness guard the C++ side checks before
        reading element 0.
        """
        beam_width_array = self.sampling_config.beam_width_array
        if beam_width_array:
            iteration = self.py_decoding_iter + (1 if for_next_iteration else 0)
            index = max(min(iteration, len(beam_width_array)) - 1, 0)
            return int(beam_width_array[index])
        return super().get_beam_width_by_iter(for_next_iteration)

    def set_exclude_last_generation_logits(
            self, exclude_last_generation_logits: bool):
        self.py_result.set_exclude_last_generation_logits(
            exclude_last_generation_logits)

    @property
    def cached_tokens(self) -> int:
        return self._cached_tokens

    @cached_tokens.setter
    def cached_tokens(self, value: int):
        if not self._cached_tokens_set:
            self._cached_tokens = value
            self._cached_tokens_set = True

    def _initialize_execution_state(self,
                                    *,
                                    seq_slot: Optional[int],
                                    orig_prompt_len: int,
                                    clear_draft_tokens: bool = False) -> None:
        self.py_prompt_len = self.prompt_len
        self.py_orig_prompt_len = orig_prompt_len
        self.py_max_new_tokens = self.max_new_tokens
        # CP sequence lengths are relevant to helix parallelism.
        self.seqlen_this_rank_cp = self.prompt_len
        self.total_input_len_cp = self.prompt_len
        self.py_batch_idx = None
        # The request's sequence slot ID, an index between 0 (inclusive) and max_batch_size (exclusive).
        self.py_seq_slot = seq_slot
        self.py_draft_pages_allocated = 0
        self.py_rewind_len = 0
        # Tokens physically evicted by KV-cache compression; deducted in the engine.
        self.py_num_compressed_tokens = 0
        if clear_draft_tokens:
            self.draft_tokens = []
            self.py_draft_tokens = []
        else:
            self.py_draft_tokens = ([] if self.draft_tokens is None else
                                    self.draft_tokens)
        # Number of real draft tokens installed for the upcoming step,
        # recorded by Drafter.pad_draft_tokens_for_cuda_graph before it pads
        # py_draft_tokens to the static max. None when no drafter recorded a
        # count (e.g. one-model flow, which tracks lengths in its sample
        # state instead).
        self.py_draft_tokens_effective_len = None
        self.py_last_context_chunk = (None, None)
        self.py_last_draft_tokens = None
        self.py_num_accepted_draft_tokens = 0
        # Denominator paired with py_num_accepted_draft_tokens: the number of
        # genuinely proposed draft tokens the sampler verified in the step it
        # wrote that numerator for (CUDA-graph padding excluded). Written by
        # the samplers' update_requests, consumed (and reset to 0) by
        # PyExecutor._accumulate_spec_dec_stats so each verified step is
        # counted exactly once. py_draft_tokens itself cannot serve as the
        # denominator: it is padded for CUDA graphs and, in the one-model
        # flow, already holds the NEXT step's drafts by response time.
        self.py_num_draft_tokens_verified = 0
        # One-model rejection: set per-iteration by _handle_dynamic_draft_len when
        # this gen request produced 0 real draft tokens, so _prepare_tp_inputs
        # one-hots its stale draft_probs slot. Consumed (and cleared) there.
        self.py_needs_onehot_draft_probs = False
        self.py_num_accepted_draft_tokens_indices = []
        self.py_rewind_draft_token_separate_adjustment = 0
        self.py_decoding_iter = 0
        self.py_ctx_pre_resize_cap = None
        self._cached_tokens = 0
        self._cached_tokens_set = False

    def reset_for_recompute(self, max_input_len: int) -> None:
        """Reset Python-side execution state so the request can replay prefill."""
        self.pause(max_input_len)
        self._initialize_execution_state(seq_slot=None,
                                         orig_prompt_len=self.prompt_len,
                                         clear_draft_tokens=True)

    @property
    def is_generation_only_request(self):
        # Must stay a property: the C++ base exposes this as a read-only
        # property (nanobind/batch_manager/bindings.cpp), and a plain method
        # here shadows it with something always-truthy for any caller that
        # reads it as an attribute.
        return self.py_llm_request_type == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY

    def create_response(self,
                        use_fast_logits=False,
                        mpi_world_rank=0) -> LlmResponse | None:
        """Create an LlmResponse from the current request state.

        This method generates a response containing the request's execution results,
        including generated tokens, logits, and completion status. It wraps the
        parent class's serialized result in a PyTorch-specific LlmResponse object.

        Args:
            use_fast_logits (bool, optional, default=False): Only applicable for TRT-backend with speculative decoding enabled. When returning generation logits under speculative decoding,
            `use_fast_logits=True` replaces tensor payloads with tiny metadata so the target pulls logits
            directly (zero-copy/IPC), reducing overhead; ignored on PyTorch.
            mpi_world_rank (int, optional, default=0): Only applicable for TRT-backend, with speculative decoding
            enabled, and `use_fast_logits=True`. Contains the MPI world rank of the process containing the draft
            model, that produces the generation logits. This helps transfer logits from the draft model to the
            target model without going through the serialization/transport path.

        Returns:
            LlmResponse | None: An LlmResponse object containing the request results
            if there is valid output, otherwise None.
            The response includes:
            - request_id: The request identifier (parent ID for child requests)
            - result: LlmResult wrapping both serialized and PyTorch-specific results
            - client_id: The client identifier for request routing

        Note:
            Returns None if the serialized result is empty (len(result) == 0),
            indicating no output was generated for this request iteration.
        """
        result, is_final = super().create_serialized_result(
            use_fast_logits, mpi_world_rank)

        # When using beam search we cannot incrementically update the logprobs in the result.
        # Instead we need to update all logprobs. In that case no deep copy is needed.
        need_deep_copy_logprobs = self.py_result.log_probs and self.py_beam_width <= 1
        need_deep_copy_generation_logits = self.py_result._generation_logits is not None
        need_any_deep_copy = need_deep_copy_logprobs or need_deep_copy_generation_logits
        # Performs a deep copy of py_result._log_probs or py_result._generation_logits to eliminate race conditions
        # that may occur between IPC communication and the overriding of newly generated log_probs
        # or the updating of py_result._generation_logits._logits_indices in streaming mode.
        if self.streaming and need_any_deep_copy:
            py_result = copy(self.py_result)
            # Move _log_probs to py_result and create a new empty LogProbStorage in self.py_result
            # This avoids performing a deepcopy
            if need_deep_copy_logprobs:
                py_result._log_probs = self.py_result._log_probs
                self.py_result._log_probs = LogProbStorage()
                # Initialize the storage and adjust the cum_log_probs to the previous value
                self.py_result._log_probs._init(py_result.log_probs)
                self.py_result._log_probs.cum_log_probs = py_result.cum_log_probs

            # Perform copies of py_result._generation_logits
            if need_deep_copy_generation_logits:
                # shallow copy of generation_logits to avoid copying the logits tensor
                py_result._generation_logits = copy(
                    self.py_result._generation_logits)
                # deep copy the indices to avoid the race condition
                # In streaming mode LogitsStorage only accesses either the last
                # or second to last pair of indices. Therefore, copying only these two pairs is sufficient.
                py_result._generation_logits._logits_indices = py_result._generation_logits._logits_indices[
                    -2:]
        else:
            py_result = self.py_result

        # Only include time_breakdown_metrics in the final response to avoid O(N²) overhead
        # during streaming (copying all step_metrics for every token is very expensive)
        time_breakdown_metrics = time_breakdown_metrics_of(
            self.py_perf_timing) if is_final else None

        response = LlmResponse(
            request_id=self.py_request_id
            if not self.is_child else self.parent_request_id,
            result=LlmResult(result,
                             py_result,
                             is_final,
                             time_breakdown_metrics=time_breakdown_metrics),
            client_id=self.py_client_id) if len(result) > 0 else None
        if response is not None:
            response.result.cached_tokens = self.cached_tokens
        return response

    @property
    def is_dummy(self):
        return self.is_attention_dp_dummy or self.is_cuda_graph_dummy or self.is_dummy_request

    def finish_by(self, reason: FinishReason, beam: int) -> None:
        """CPP finish by reason does not support beam_width > 1"""
        self.state = LlmRequestState.GENERATION_COMPLETE
        self.set_finished_reason(reason, beam)

    def create_child_request(self, child_id):
        child = super().create_child_request(child_id)
        py_request = LlmRequest(llm_request=child)

        # Copy all py_* attributes from parent to child
        for attr_name, attr_value in self.__dict__.items():
            if attr_name.startswith('py_'):
                attr_value = getattr(self, attr_name)
                setattr(py_request, attr_name, deepcopy(attr_value))
            elif attr_name in [
                    'is_attention_dp_dummy', 'is_cuda_graph_dummy',
                    'encoder_tokens', 'encoder_output_len'
            ]:
                setattr(py_request, attr_name, attr_value)

        # Rewrite specific attributes that should use child_request values.
        py_request.py_request_id = child.request_id
        py_request.py_batch_idx = None
        py_request.py_seq_slot = None

        py_request.child_requests = []

        assert py_request.is_child
        assert py_request.request_id == child.request_id
        assert py_request.parent_request_id == self.request_id
        assert py_request.sampling_config.seed != self.sampling_config.seed

        self.child_requests.append(py_request)


def _validate_optional_int_list(values: Any,
                                field_name: str) -> Optional[List[int]]:
    if values is None:
        return None
    if not isinstance(values, list):
        raise TypeError(f"{field_name} must be a list")
    if not all(isinstance(value, int) for value in values):
        raise TypeError(f"{field_name} must contain only integers")
    return values


def get_multimodal_embedding_lengths(
        request: LlmRequest) -> Optional[List[int]]:
    """Return explicit per-item encoder-output lengths for a multimodal request."""
    py_multimodal_data = request.py_multimodal_data
    if py_multimodal_data is not None and not isinstance(
            py_multimodal_data, dict):
        raise TypeError("py_multimodal_data must be a dict")
    # `multimodal_embedding_lengths` is Python-side layout metadata, not a
    # nanobind request field, so validate the flat handoff contract here.
    multimodal_embedding_lengths = _validate_optional_int_list(
        py_multimodal_data.get("multimodal_embedding_lengths")
        if py_multimodal_data is not None else None,
        "multimodal_embedding_lengths")
    if multimodal_embedding_lengths is None:
        return None

    if any(length < 0 for length in multimodal_embedding_lengths):
        raise ValueError("multimodal_embedding_lengths must be non-negative")
    multimodal_lengths = request.multimodal_lengths
    if multimodal_lengths is not None:
        if len(multimodal_embedding_lengths) != len(multimodal_lengths):
            raise ValueError("multimodal_embedding_lengths length must match "
                             "multimodal_lengths")
        for item_idx, (embedding_length, prompt_length) in enumerate(
                zip(multimodal_embedding_lengths, multimodal_lengths)):
            if embedding_length > prompt_length:
                raise ValueError(
                    f"multimodal_embedding_lengths[{item_idx}] exceeds "
                    f"multimodal_lengths[{item_idx}]")

    return multimodal_embedding_lengths


def get_multimodal_encoder_token_lengths(
        request: LlmRequest) -> Optional[List[int]]:
    """Return per-item physical encoder attention-token costs.

    Field-level validation happens inside
    `get_multimodal_encoder_item_metadata`; only the request-level
    cross-check against `multimodal_embedding_lengths` lives here.
    """
    item_metadata = get_multimodal_encoder_item_metadata(
        request.py_multimodal_data)
    if item_metadata is None:
        return None
    embedding_lengths = get_multimodal_embedding_lengths(request)
    if embedding_lengths is None:
        raise ValueError("Multimodal encoder item scheduling requires "
                         "multimodal_embedding_lengths")
    if item_metadata.output_embedding_lengths != embedding_lengths:
        raise ValueError("Multimodal encoder item output lengths must match "
                         "multimodal_embedding_lengths")
    return item_metadata.encoder_token_lengths


def format_multimodal_encoder_output_budget_error(
    required_bytes: int,
    budget_bytes: int,
    effective_encoder_max_num_tokens: int,
    *,
    request_id: Optional[int] = None,
) -> str:
    """Format guidance for a request that exceeds the MM output budget."""
    request_label = ("Multimodal request" if request_id is None else
                     f"Multimodal request {request_id}")
    return (
        f"{request_label} needs {required_bytes} bytes of resident encoder "
        f"output but the encoder output budget is only {budget_bytes} bytes; "
        "effective encoder_max_num_tokens is "
        f"{effective_encoder_max_num_tokens} (it falls back to max_num_tokens "
        "when unset); raise encoder_max_num_tokens to serve inputs of this size"
    )


def initialize_multimodal_encoder_request(
        request: LlmRequest,
        max_num_tokens: int,
        *,
        max_output_bytes: Optional[int] = None,
        bytes_per_encoder_embedding: int = 0) -> None:
    """Initialize immutable request kind and mutable per-item encoder state.

    Raises `ValueError` (failing only this request) when raw encoder inputs
    have missing or empty item metadata, an atomic item is larger than the
    effective encoder token budget, or — when the encoder-output budget is
    supplied — the request's complete embedding footprint could never fit.
    Prefill currently waits for every item, so the complete footprint must
    remain resident until the request becomes LLM-eligible.
    """
    mm_data = request.py_multimodal_data
    has_raw_payload = isinstance(mm_data, dict) and any(
        isinstance(mm_data.get(modality), dict)
        for modality in ("image", "video", "audio"))
    has_full_embedding = (isinstance(mm_data, dict)
                          and mm_data.get("multimodal_embedding") is not None)
    needs_item_encoding = has_raw_payload and not has_full_embedding
    token_lengths = (get_multimodal_encoder_token_lengths(request)
                     if needs_item_encoding else None)
    if needs_item_encoding and token_lengths is None:
        raise ValueError(
            "Raw multimodal payload requires multimodal_encoder_item_metadata "
            "when item-level encoder scheduling is enabled")
    if needs_item_encoding and not token_lengths:
        raise ValueError(
            "Raw multimodal payload must declare at least one encoder item "
            "when item-level encoder scheduling is enabled")
    if token_lengths is not None:
        largest = max(token_lengths, default=0)
        if largest > max_num_tokens:
            raise ValueError(
                f"Multimodal item requires {largest} encoder tokens, exceeding "
                f"the effective startup maximum {max_num_tokens}")

    request.py_mm_encoder_state = None
    if token_lengths is not None:
        embedding_lengths = get_multimodal_embedding_lengths(request)
        if embedding_lengths is None:
            raise ValueError("Multimodal item scheduling requires "
                             "multimodal_embedding_lengths")
        if (max_output_bytes is not None and bytes_per_encoder_embedding > 0):
            total_bytes = (sum(embedding_lengths) * bytes_per_encoder_embedding)
            if total_bytes > max_output_bytes:
                raise ValueError(
                    format_multimodal_encoder_output_budget_error(
                        total_bytes,
                        max_output_bytes,
                        max_num_tokens,
                        request_id=request.py_request_id,
                    ))
        request.py_mm_encoder_state = (
            MultimodalEncoderRequestState.from_embedding_lengths(
                embedding_lengths, encoder_token_lengths=token_lengths))


def is_multimodal_encoder_ready(request: LlmRequest) -> bool:
    """Return whether this request needs no further MM encoder work.

    Readiness is purely a function of the request's encoder item state: a
    request without one (text-only, precomputed embedding, or a model
    outside item scheduling) needs no encoder work; otherwise the request
    is ready once every item slot is filled (finer-grained progress lives
    on `MultimodalEncoderRequestState.progress`).
    """
    state = request.py_mm_encoder_state
    return state is None or state.progress is MultimodalEncoderProgress.READY


# Generation-only prompt tokens as the executor request's int32 array (default OFF).
# A disaggregated generation server builds every generation-only request from its prompt tokens; the list getter
# materializes O(ISL) Python ints under the GIL (milliseconds for a long prompt), the int32 array is one memcpy each
# way. Opt-in: TRTLLM_DISAGG_GEN_TOKEN_ARRAY=1, and only where the binding has the accessor; the LlmRequest
# holds the same tokens either way (its constructor memcpys a contiguous int32 array, else casts the sequence).
_GEN_TOKEN_ARRAY_ENV = "TRTLLM_DISAGG_GEN_TOKEN_ARRAY"  # nosec B105
_GEN_TOKEN_ARRAY: Optional[bool] = None


def gen_token_array_enabled() -> bool:
    """Whether generation-only requests take the int32 prompt-token path in this process (read once)."""
    global _GEN_TOKEN_ARRAY
    if _GEN_TOKEN_ARRAY is None:
        _GEN_TOKEN_ARRAY = (os.environ.get(_GEN_TOKEN_ARRAY_ENV,
                                           "0").strip().lower()
                            in ("1", "true", "on", "yes")
                            and hasattr(ExecutorRequest, "input_token_ids_np"))
    return _GEN_TOKEN_ARRAY


# The same int32 path for every other request type (context-only on a disaggregated context server, or context and
# generation), opt-in: TRTLLM_CTX_TOKEN_ARRAY=1. A context server builds each new request from prompts of 0.1-1M tokens
# (merge_requests, milliseconds per admission on the executor thread); the LlmRequest holds the same tokens either
# way. Requested on a binding without the accessor: fail loudly at the first request.
_CTX_TOKEN_ARRAY_ENV = "TRTLLM_CTX_TOKEN_ARRAY"  # nosec B105
#: Keep the int32 prompt array on the LlmRequest for the Mooncake store's hash chain (see
#: connectors/mooncake_store/scheduler.py HASH_FROM_ARRAY_ENV; default off).
_HASH_FROM_ARRAY = os.environ.get("TRTLLM_MOONCAKE_STORE_HASH_FROM_ARRAY",
                                  "0") == "1"
_CTX_TOKEN_ARRAY: Optional[bool] = None


def ctx_token_array_enabled() -> bool:
    """Whether non-generation-only requests take the int32 prompt-token path in this process (read once)."""
    global _CTX_TOKEN_ARRAY
    if _CTX_TOKEN_ARRAY is None:
        requested = os.environ.get(_CTX_TOKEN_ARRAY_ENV,
                                   "0").strip().lower() in ("1", "true", "on",
                                                            "yes")
        if requested and not hasattr(ExecutorRequest, "input_token_ids_np"):
            raise RuntimeError(
                f"{_CTX_TOKEN_ARRAY_ENV}=1 needs ExecutorRequest.input_token_ids_np "
                "(a binding that exposes the accessor)")
        if requested:
            from tensorrt_llm.logger import logger
            logger.info(
                f"[CTX_TOKEN_ARRAY] engaged: non-generation-only requests are built from the int32 "
                "prompt array (input_token_ids_np)")
        _CTX_TOKEN_ARRAY = requested
    return _CTX_TOKEN_ARRAY


def _gen_only_input_tokens(executor_request: ExecutorRequest):
    """The executor request's prompt tokens for LlmRequest: the int32 array for a generation-only request when the
    path is enabled (for any other request type with TRTLLM_CTX_TOKEN_ARRAY=1), else the list."""
    if executor_request.request_type == tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY:
        if gen_token_array_enabled():
            return executor_request.input_token_ids_np
    elif ctx_token_array_enabled():
        return executor_request.input_token_ids_np
    return executor_request.input_token_ids


def probe_fast_input_tokens() -> Optional[str]:
    """Build a small LlmRequest from an int32 prompt array.

    Returns None if the bindings' ``Request.input_token_ids_array`` and the LlmRequest constructor give the
    prompt back, else a description of what failed (e.g. bindings without input_token_ids_array).
    """
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    try:
        request = ExecutorRequest(prompt, 1)
        tokens = request.input_token_ids_array
        if str(tokens.dtype) != "int32" or tokens.tolist() != prompt:
            return f"input_token_ids_array returned {tokens!r}"
        llm_request = executor_request_to_llm_request(0,
                                                      request,
                                                      None,
                                                      False,
                                                      fast_input_tokens=True)
        if llm_request.get_tokens(0) != prompt:
            return "the LlmRequest built from the array holds other tokens"
    except (AttributeError, RuntimeError, TypeError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    return None


def executor_request_to_llm_request(
        req_id: int,
        executor_request: ExecutorRequest,
        child_req_ids: List[int],
        exclude_last_generation_logits: bool,
        input_token_ids: Optional[List] = None,
        position_ids: Optional[List] = None,
        fast_input_tokens: bool = False) -> LlmRequest:
    """Build the LlmRequest of an executor request.

    With ``fast_input_tokens`` (and no ``input_token_ids``), the prompt reaches the LlmRequest
    constructor as an int32 array (one copy each way) instead of a Python list (one Python int per token,
    converted back in the constructor); the LlmRequest is the same.
    """
    sampling_config = executor_request.sampling_config

    if input_token_ids is not None:
        input_tokens = input_token_ids
    elif fast_input_tokens:
        input_tokens = executor_request.input_token_ids_array
    elif (_DISAGG_GEN_ADMIT_FAST and executor_request.request_type
          == tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY
          and hasattr(ExecutorRequest, "input_token_ids_array")):
        input_tokens = executor_request.input_token_ids_array
    else:
        input_tokens = _gen_only_input_tokens(executor_request)

    llm_request_type = REQUEST_TYPE_MAPPING[executor_request.request_type]
    # Kept in its native list[list[int]] form, like py_bad_words. The
    # [tokens, prefix_sum] layout convert_wordlist produced was the input format
    # of the removed C++ stop-words kernel; every reader here just undid it.
    stop_words_list = [list(word) for word in executor_request.stop_words
                       ] if executor_request.stop_words else None

    # Extract multimodal fields from executor request
    multimodal_hashes = None
    multimodal_positions = None
    multimodal_lengths = None
    multimodal_uuids = None
    multimodal_item_run_cu_offsets = None
    multimodal_run_positions = None
    multimodal_run_lengths = None
    if executor_request.multimodal_input is not None:
        multimodal_hashes = executor_request.multimodal_input.multimodal_hashes
        multimodal_positions = executor_request.multimodal_input.multimodal_positions
        multimodal_lengths = executor_request.multimodal_input.multimodal_lengths
        multimodal_uuids = executor_request.multimodal_input.multimodal_uuids
        multimodal_item_run_cu_offsets = (
            executor_request.multimodal_input.multimodal_item_run_cu_offsets)
        multimodal_run_positions = (
            executor_request.multimodal_input.multimodal_run_positions)
        multimodal_run_lengths = (
            executor_request.multimodal_input.multimodal_run_lengths)

    # Python multimodal data is the canonical source for mRoPE model inputs.
    # Preserve input-processor values and fill only missing entries when a
    # directly constructed executor request carries the public MropeConfig.
    py_multimodal_data = getattr(executor_request, "py_multimodal_data", None)
    if executor_request.mrope_config is not None:
        if py_multimodal_data is None:
            py_multimodal_data = {}
        mrope_config = py_multimodal_data.setdefault("mrope_config", {})
        mrope_config.setdefault(
            "mrope_rotary_cos_sin",
            executor_request.mrope_config.mrope_rotary_cos_sin)
        mrope_position_deltas = executor_request.mrope_config.mrope_position_deltas
        if not isinstance(mrope_position_deltas, torch.Tensor):
            mrope_position_deltas = torch.tensor([mrope_position_deltas],
                                                 dtype=torch.int32)
        mrope_config.setdefault("mrope_position_deltas", mrope_position_deltas)

    agent_hierarchy = None
    # Opt-in (TLLM_KV_SUBAGENT_IDLE_DROP_S or TLLM_KV_SUBAGENT_PARENT_RESUME_DROP_S):
    # the parent-session id (SchedulingParams.subagent_affinity_id) of a child
    # request, which the idle drop's chain key and the KV round trip family key read; off
    # leaves the request without the attribute.
    track_subagent_affinity = subagent_idle_drop_requested()
    subagent_affinity_id = None
    if getattr(executor_request, "py_scheduling_params", None) is not None:
        agent_hierarchy = executor_request.py_scheduling_params.agent_hierarchy
        if track_subagent_affinity:
            subagent_affinity_id = getattr(
                executor_request.py_scheduling_params, "subagent_affinity_id",
                None)

    # Audio encoder-decoder models (e.g. Whisper) carry the encoder input as a
    # feature tensor, not encoder token ids. Route it into the request's native
    # encoder_input_features / encoder_output_len fields so the C++ state machine
    # admits it to the encoder step and cross-KV sizing sees the post-encoder
    # length rather than a token count.
    encoder_input_features = None
    encoder_output_len = None
    py_mm_data = py_multimodal_data or {}
    audio_mm_data = py_mm_data.get("audio") or {}
    if isinstance(audio_mm_data, dict):
        # Only enc-dec input processors emit encoder_input_features (decoder-only
        # audio models use the generic HF input_features), so its presence is a
        # safe routing signal.
        encoder_input_features = audio_mm_data.get("encoder_input_features")
        if encoder_input_features is not None:
            if "encoder_output_len" not in audio_mm_data:
                raise ValueError(
                    "multimodal_data['audio'] carries encoder_input_features "
                    "without encoder_output_len; encoder-decoder input "
                    "processors must emit both (the post-encoder length "
                    "sizes the cross-KV cache).")
            encoder_output_len = int(audio_mm_data["encoder_output_len"])

    llm_request = LlmRequest(
        request_id=req_id,
        max_new_tokens=executor_request.max_tokens,
        input_tokens=input_tokens,
        sampling_config=sampling_config,
        is_streaming=executor_request.streaming,
        end_id=executor_request.end_id,
        embedding_bias=executor_request.embedding_bias,
        stop_words_list=stop_words_list,
        position_ids=position_ids,
        prompt_embedding_table=None if executor_request.prompt_tuning_config
        is None else executor_request.prompt_tuning_config.embedding_table,
        prompt_vocab_size=None if executor_request.prompt_tuning_config is None
        else executor_request.prompt_tuning_config.embedding_table.shape[0],
        multimodal_hashes=multimodal_hashes,
        multimodal_positions=multimodal_positions,
        multimodal_lengths=multimodal_lengths,
        multimodal_uuids=multimodal_uuids,
        multimodal_item_run_cu_offsets=multimodal_item_run_cu_offsets,
        multimodal_run_positions=multimodal_run_positions,
        multimodal_run_lengths=multimodal_run_lengths,
        lora_task_id=executor_request.lora_config.task_id
        if executor_request.lora_config is not None else None,
        lora_weights=executor_request.lora_config.weights
        if executor_request.lora_config is not None else None,
        lora_config=executor_request.lora_config.config
        if executor_request.lora_config is not None else None,
        py_lora_path=getattr(executor_request, "py_lora_path", None),
        return_log_probs=executor_request.output_config.return_log_probs,
        num_logprobs=getattr(executor_request, "py_num_logprobs", 0),
        return_context_logits=executor_request.output_config.
        return_context_logits,
        return_perf_metrics=executor_request.output_config.return_perf_metrics,
        return_generation_logits=executor_request.output_config.
        return_generation_logits,
        exclude_last_generation_logits=exclude_last_generation_logits,
        additional_outputs=[
            output.name for output in
            executor_request.output_config.additional_model_outputs
        ] if executor_request.output_config.additional_model_outputs is not None
        else None,
        draft_tokens=getattr(executor_request, "draft_tokens", None),
        exclude_input_from_output=executor_request.output_config.
        exclude_input_from_output,
        guided_decoding_params=executor_request.guided_decoding_params,
        py_logits_post_processors=getattr(executor_request,
                                          "py_logits_post_processors", None),
        encoder_input_tokens=executor_request.encoder_input_token_ids,
        encoder_input_features=encoder_input_features,
        encoder_output_len=encoder_output_len,
        return_encoder_output=executor_request.output_config.
        return_encoder_output,
        client_id=executor_request.client_id
        if executor_request.client_id is not None else req_id,
        priority=executor_request.priority,
        llm_request_type=llm_request_type,
        context_phase_params=executor_request.context_phase_params,
        cache_salt=executor_request.cache_salt,
        arrival_time=getattr(executor_request, "py_arrival_time", None),
        py_multimodal_data=py_multimodal_data,
        py_mm_item_order=getattr(executor_request, "py_mm_item_order", None),
        kv_cache_retention_config=executor_request.kv_cache_retention_config,
        agent_hierarchy=agent_hierarchy,
        logprobs_mode=getattr(executor_request, "py_logprobs_mode",
                              LogprobMode.RAW),
        logprobs_simple_format=getattr(executor_request,
                                       "py_logprobs_simple_format", False),
        return_routed_experts=getattr(executor_request,
                                      "py_return_routed_experts", False),
    )

    # Bad-words list for the TorchSampler path, kept in its native
    # list[list[int]] form (single- and multi-token words). This is the
    # TorchSampler's own input and is independent of any other sampler.
    llm_request.py_bad_words = [
        list(word) for word in executor_request.bad_words
    ] if executor_request.bad_words else None

    # No-repeat-ngram size for the TorchSampler path, normalized once here so
    # the per-step sampler gate is a plain attribute read. The C++
    # SamplingConfig rejects negative values up front and 0 means disabled
    # (same convention as the former C++ ban-repeat-ngram kernel), so falsy == off.
    ngram_size = executor_request.sampling_config.no_repeat_ngram_size
    llm_request.py_no_repeat_ngram_size = ngram_size if ngram_size else None

    llm_request.py_original_end_id = getattr(executor_request,
                                             "py_original_end_id",
                                             llm_request.py_end_id)
    llm_request.py_disaggregated_params = getattr(executor_request,
                                                  "py_disaggregated_params",
                                                  None)
    llm_request.py_conversation_params = getattr(executor_request,
                                                 "py_conversation_params", None)
    if track_subagent_affinity:
        llm_request.py_subagent_affinity_id = subagent_affinity_id
    if prefix_pull_enabled():
        # Opt-in (TLLM_KV_PREFIX_PULL): the frontend's prefix-source hint
        # (SchedulingParams.prefix_source) and, for a request the waiting queue
        # parked, how its prefix import ended.
        llm_request.py_prefix_source = getattr(
            getattr(executor_request, "py_scheduling_params", None),
            "prefix_source", None)
        llm_request.py_prefix_pull_outcome = getattr(executor_request,
                                                     "py_prefix_pull_outcome",
                                                     None)
    if child_req_ids:
        for child_id in child_req_ids:
            llm_request.create_child_request(child_id)

    if (_HASH_FROM_ARRAY and input_token_ids is None
            and type(input_tokens).__name__ == "ndarray"):
        # TRTLLM_MOONCAKE_STORE_HASH_FROM_ARRAY: the connector hashes the prompt from this int32 copy instead of
        # converting `get_tokens(0)` to a list (only set when the int32 path built the request).
        llm_request.py_prompt_tokens_i32 = input_tokens

    return llm_request


def rewind_context_after_cache_drop(request: LlmRequest,
                                    tokens_per_block: int) -> None:
    """Reset context progress after callers release the request's KV caches."""
    if getattr(request, "py_bind_prefetch", False) is True:
        # A bind-time prefetch (scheduler TRTLLM_SCHED_BIND_PREFETCH) whose cache was dropped (failed-load restart,
        # release) is a fresh first chunk that recomputes.
        request.py_bind_prefetch = False
    request.set_prepopulated_prompt_len(0, tokens_per_block)
    # Clearing prepopulation does not rewind the native context cursor.
    request.context_current_position = 0
    request.context_chunk_size = request.prompt_len
    request.estimated_reusable_tokens = 0
    request.py_ctx_pre_resize_cap = None


def get_draft_token_length(request: LlmRequest) -> int:
    """Get the length of draft tokens for a given request.

    Args:
        request: The LlmRequest to get draft token length for

    Returns:
        The number of draft tokens, or 0 if no draft tokens exist
    """
    if request.py_draft_tokens is not None:
        return len(request.py_draft_tokens)
    return 0


def get_request_tokens_per_gen_step(request: LlmRequest,
                                    runtime_tokens_per_gen_step: int) -> int:
    """How many tokens this request contributes to one generation step.

    Uniform speculation gives every request the batch-wide
    ``runtime_tokens_per_gen_step`` (1 accepted token + ``runtime_draft_len``
    draft positions). Ragged verification -- where a scheduler hands each
    request its own verify window -- records the per-request draft length in
    ``py_verify_len``.

    ``py_verify_len`` is set only by the ragged path, so every other
    speculation mode gets the batch-wide value back unchanged.
    """
    verify_len = getattr(request, "py_verify_len", None)
    if verify_len is None:
        return runtime_tokens_per_gen_step
    return 1 + int(verify_len)
