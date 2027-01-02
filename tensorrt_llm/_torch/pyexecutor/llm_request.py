# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python extensions for executor requests."""

import itertools
import operator
from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import (TYPE_CHECKING, Any, Dict, Iterable, List, Literal, Optional,
                    Sequence, Union, cast)

import numpy as np
import torch

import tensorrt_llm.bindings
from tensorrt_llm._startup_errors import out_of_memory_kind
from tensorrt_llm._torch.host_completion import host_completion_event
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings import executor as tllm_executor
from tensorrt_llm.executor.logprobs import SimpleTokenLogprobs, TokenLogprobs
from tensorrt_llm.inputs.multimodal import (
    _MM_SPAN_FIELDS, _MM_TOKEN_LAYOUT_FIELDS, MultimodalEncoderRequestState,
    MultimodalParams, _conflicting_mm_field, _mm_token_layout,
    _validate_multimodal_positions_and_lengths, _validate_multimodal_run_order,
    _validate_multimodal_runs, get_multimodal_item_metadata, own_storage)
from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds
from tensorrt_llm.kv_hints.protocol import KvHintsSnapshot
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import EmbeddingBias, LogprobMode

from .request_inputs import ExecutorRequest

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


class MultimodalEncoderRequestError(ValueError):
    """A request-scoped MM encoder state or output contract violation."""

    def __init__(self,
                 message: str,
                 *,
                 request_ids: Optional[Iterable[int]] = None) -> None:
        super().__init__(message)
        # A shared cache-entry failure may need to fail multiple requests.
        self.request_ids = frozenset(request_ids or ())


def make_mm_encoder_transient_cache_key(request_id: int,
                                        item_idx: int) -> tuple[str, int, int]:
    """Return a request-local cache key for an item without a stable key."""
    return ("mm_transient", request_id, item_idx)


if TYPE_CHECKING:
    from ..disaggregation.orchestration.cancellation import ReceiveCancellation
    from ..speculative.interface import OneModelSamplingParams
    from ..tensor_lru_cache import TensorLRUCache
    from .kv_cache.kv_cache_manager_v2 import (ConnectorAdmissionOffer,
                                               _MmRunMetadata)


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


class LogitsStorage:
    _cpu_fallback: bool = False
    _fallback_warning_key: str = "context_logits_host_fallback"
    _fallback_warning_message: str = (
        "Not enough GPU memory for complete context logits; storing them "
        "in host memory, so RequestOutput.context_logits is a CPU tensor.")

    def __init__(
        self,
        *,
        seq_length: int,
        use_device_memory: bool = True,
        extra_token_for_overlap_scheduler: bool = False,
        use_chunked_generation_logits: bool = False,
        chunk_size: int = 8,
        cpu_fallback: bool = False,
        fallback_warning_key: str = "context_logits_host_fallback",
        fallback_warning_message: str = (
            "Not enough GPU memory for complete context logits; storing them "
            "in host memory, so RequestOutput.context_logits is a CPU tensor."),
    ) -> None:  # logic adpted from HandleGenerationLogits.cpp to use chunked transfer
        if extra_token_for_overlap_scheduler:
            # Exclude last logits is used when overlap scheduler is used, that generates one extra token,
            # so we should make sure there's memory for that extra +1.
            seq_length += 1
        self.seq_length = seq_length
        self.use_device_memory = use_device_memory
        self.use_chunked_generation_logits = use_chunked_generation_logits
        self.chunk_size = chunk_size
        self._cpu_fallback = cpu_fallback
        self._fallback_warning_key = fallback_warning_key
        self._fallback_warning_message = fallback_warning_message
        self._logits_indices: list[tuple[int, int]] = []

        # Lazily initialized by _init() upon first append()
        self._storage: torch.Tensor | None = None
        self.beam_width = -1
        self.vocab_size = -1

        # Chunked mode: device-side fragments and append-only host chunks that
        # grow geometrically without migrating/copying prior rows on the executor thread.
        if use_chunked_generation_logits:
            self._device_fragments: List[torch.Tensor] = []
            self._current_position = 0
            self._host_chunks: list[tuple[int, torch.Tensor]] = []
            self._total_host_capacity = 0
            self._copy_event: torch.cuda.Event | None = None

    def _allocate_host_storage(
        self,
        shape: tuple[int, int, int],
        dtype: torch.dtype,
        *,
        pin_memory: bool,
    ) -> torch.Tensor:
        if not pin_memory or not prefer_pinned():
            return torch.empty(shape,
                               dtype=dtype,
                               device="cpu",
                               requires_grad=False)
        try:
            return torch.empty(shape,
                               dtype=dtype,
                               device="cpu",
                               pin_memory=prefer_pinned(),
                               requires_grad=False)
        except RuntimeError as exc:
            if out_of_memory_kind(exc) is None:
                raise
            logger.warning_once(
                "Not enough pinned host memory for logits storage; falling back "
                "to pageable host memory.",
                key="logits_host_pin_fallback")
            return torch.empty(shape,
                               dtype=dtype,
                               device="cpu",
                               requires_grad=False)

    def _allocate_storage(
        self,
        shape: tuple[int, int, int],
        dtype: torch.dtype,
        device: torch.device | str,
        *,
        cpu_fallback: bool,
        pin_host_memory: bool,
    ) -> torch.Tensor:
        target_device = torch.device(device)
        if self.use_device_memory and target_device.type != "cpu":
            try:
                return torch.empty(shape,
                                   dtype=dtype,
                                   device=target_device,
                                   requires_grad=False)
            except torch.OutOfMemoryError:
                if not cpu_fallback:
                    raise
                logger.warning_once(self._fallback_warning_message,
                                    key=self._fallback_warning_key)
                # Large complete outputs need not consume pinned host memory.
                return self._allocate_host_storage(shape,
                                                   dtype,
                                                   pin_memory=False)
        return self._allocate_host_storage(shape,
                                           dtype,
                                           pin_memory=pin_host_memory)

    def prepare(self,
                vocab_size: int,
                dtype: torch.dtype,
                device: torch.device,
                *,
                cpu_fallback: bool = False) -> None:
        """Allocate one-beam context storage, optionally falling back to host RAM."""
        if self._storage is not None:
            return
        shape = (self.seq_length, 1, vocab_size)
        self._storage = self._allocate_storage(shape,
                                               dtype,
                                               device,
                                               cpu_fallback=cpu_fallback
                                               or self._cpu_fallback,
                                               pin_host_memory=False)
        self.beam_width = 1
        self.vocab_size = vocab_size

    def _init(self, logits: torch.Tensor):
        _, beam_width, vocab_size = logits.shape
        shape = (self.seq_length, beam_width, vocab_size)
        device = logits.device if logits.device.type == "cuda" else "cuda"
        self._storage = self._allocate_storage(shape,
                                               logits.dtype,
                                               device,
                                               cpu_fallback=self._cpu_fallback,
                                               pin_host_memory=prefer_pinned())
        self.beam_width = beam_width
        self.vocab_size = vocab_size

    def _init_chunked_storage(self, logits: torch.Tensor) -> None:
        # With chunked mode, store transferred chunks in append-only host buffers
        # that grow geometrically on demand without migrating prior rows.
        _, beam_width, vocab_size = logits.shape
        initial_capacity = min(self.seq_length,
                               max(self.chunk_size, logits.size(0)))
        shape = (initial_capacity, beam_width, vocab_size)
        first_chunk = self._allocate_host_storage(shape,
                                                  logits.dtype,
                                                  pin_memory=prefer_pinned())
        self._storage = first_chunk
        self._host_chunks = [(0, first_chunk)]
        self._total_host_capacity = initial_capacity
        self.beam_width = beam_width
        self.vocab_size = vocab_size

    def _ensure_chunked_capacity(self, required_pos: int,
                                 dtype: torch.dtype) -> None:
        assert self._storage is not None, "Storage should be initialized"
        if required_pos <= self._total_host_capacity:
            return
        remaining = self.seq_length - self._total_host_capacity
        needed = required_pos - self._total_host_capacity
        # Each new chunk matches the combined capacity of all earlier chunks
        # (capped at remaining seq_length), avoiding any copy of prior rows.
        chunk_cap = min(remaining, max(needed, self._total_host_capacity))
        new_chunk = self._allocate_host_storage(
            (chunk_cap, self.beam_width, self.vocab_size),
            dtype,
            pin_memory=self._host_chunks[-1][1].is_pinned())
        self._host_chunks.append((self._total_host_capacity, new_chunk))
        self._total_host_capacity += chunk_cap

    def append(self, logits: torch.Tensor, *, reusable: bool = False):
        if logits.ndim == 2:
            logits = logits.unsqueeze(1)
        assert logits.ndim == 3, f"Bad logits shape, expect [num_tokens, beam_width, vocab_size], got {logits.shape}"

        if self.use_chunked_generation_logits:
            if self.beam_width == -1:
                self._init_chunked_storage(logits)
            assert logits.size(1) == self.beam_width, "Beam width mismatch"
            filled = self._current_position + sum(
                frag.size(0) for frag in self._device_fragments)
            if filled + logits.size(0) > self.seq_length:
                raise ValueError(
                    f"LogitsStorage overflow. This storage can only hold {self.seq_length} logits "
                    f"({filled} already filled) but trying to append {logits.size(0)} more logits"
                )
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
                                                       non_blocking=not reusable
                                                       or self._storage.is_cuda)
            self._logits_indices.append((position, new_position))

    def _get_slices(self, all_logits: bool,
                    exclude_last: bool) -> list[torch.Tensor] | None:
        if self._storage is None:
            return None

        try:
            # When exclude_last=True, we expect at least 2 chunks and drop the whole last chunk
            last = -2 if exclude_last else -1
            start = 0 if all_logits else self._logits_indices[last][0]
            end = self._logits_indices[last][1]
            if not self.use_chunked_generation_logits or len(
                    self._host_chunks) <= 1:
                return [self._storage[start:end]]
            slices: list[torch.Tensor] = []
            for base, chunk in self._host_chunks:
                chunk_end = base + chunk.size(0)
                if chunk_end <= start:
                    continue
                if base >= end:
                    break
                lo = max(start, base) - base
                hi = min(end, chunk_end) - base
                slices.append(chunk[lo:hi])
            return slices
        except IndexError:
            return None

    def wait_for_copy(self) -> None:
        if self.use_chunked_generation_logits and self._copy_event is not None:
            self._copy_event.synchronize()
            self._copy_event = None

    def get_chunks(self, all_logits: bool,
                   exclude_last: bool) -> list[torch.Tensor] | None:
        """Return contiguous chunk slices covering the requested range without concatenating."""
        self.finalize_chunked_transfer()
        self.wait_for_copy()
        return self._get_slices(all_logits, exclude_last)

    def get(self, all_logits: bool, exclude_last: bool) -> torch.Tensor | None:
        """Returns the used logits storage if there are any, otherwise, returns None.

        Args:
            all_logits: If True, return all logits; if False, return only the last chunk of logits.
            exclude_last: If True, drop the entire last chunk. Requires at least 2 chunks to have been appended.
                This is used when overlap scheduler is enabled to discard the extra iteration's logits.
        """
        slices = self.get_chunks(all_logits, exclude_last)
        if not slices:
            return None
        if len(slices) == 1:
            return slices[0]
        return torch.cat(slices, dim=0)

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

        assert self._storage is not None, "Storage should be initialized"

        # Merge fragments on device first
        merged_logits = torch.cat(self._device_fragments, dim=0)

        # Copy to host (device-to-host transfer) across append-only host chunks
        # without synchronizing or migrating earlier chunks on the executor thread.
        end_pos = self._current_position + merged_logits.size(0)
        self._ensure_chunked_capacity(end_pos, merged_logits.dtype)
        pos = self._current_position
        src_offset = 0
        async_cuda_copy = False
        for base, chunk in self._host_chunks:
            chunk_end = base + chunk.size(0)
            if chunk_end <= pos:
                continue
            if base >= end_pos:
                break
            lo = pos - base
            take = min(end_pos, chunk_end) - pos
            chunk[lo:lo + take].copy_(merged_logits[src_offset:src_offset +
                                                    take],
                                      non_blocking=True)
            if merged_logits.is_cuda and not chunk.is_cuda:
                async_cuda_copy = True
            pos += take
            src_offset += take

        if async_cuda_copy:
            self._copy_event = host_completion_event("result")
            self._copy_event.record()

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
        context_logits_on_cpu: bool = False
        prompt_logprob_rows: list[torch.Tensor] = field(default_factory=list)
        prompt_last_logprobs: torch.Tensor | None = None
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

        # Context logits live on device when they fit (falling back to CPU storage
        # on CUDA OOM); chunked generation logits accumulate on host memory.
        # Prompt logprobs reduced on the executor (``reduce_prompt_logprobs``
        # rows); the worker builds the user-facing values from them.
        self.context_prompt_logprob_rows: list[torch.Tensor] | None = None
        self.context_prompt_last_logprobs: torch.Tensor | None = None
        self._context_logits = LogitsStorage(
            seq_length=prompt_len,
            use_device_memory=use_device_memory,
            extra_token_for_overlap_scheduler=False,
            use_chunked_generation_logits=False,
            cpu_fallback=True,
        ) if return_context_logits else None
        self._context_logits_copy_event: torch.cuda.Event | None = None
        # Rows already stored before a beam-search pause; replay skips them so
        # re-running prefill does not overflow the prompt-sized context buffer.
        self._context_logits_skip_rows = 0
        self._generation_logits = LogitsStorage(
            seq_length=max_new_tokens,
            use_device_memory=use_device_memory,
            extra_token_for_overlap_scheduler=exclude_last_generation_logits,
            use_chunked_generation_logits=use_chunked_generation_logits,
            chunk_size=self._chunk_size,
            cpu_fallback=True,
            fallback_warning_key="generation_logits_host_fallback",
            fallback_warning_message=
            ("Not enough GPU memory for generation logits; storing them "
             "in host memory, so CompletionOutput.generation_logits is a CPU tensor."
             ),
        ) if return_generation_logits else None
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
        self._additional_context_output_lengths: dict[str, int] | None = None
        self._additional_generation_output_lengths: dict[str, int] | None = None
        self._encoder_output: Optional[torch.Tensor] = None
        self.diff = PyResult.Diff()

    def can_pack_stream_update(self) -> bool:
        """Keep tensors, exported handles and log probabilities on the normal delivery path."""
        return (self._streaming and self._context_logits is None
                and self._generation_logits is None and self._log_probs is None
                and self._first_gen_log_probs is None
                and self.context_prompt_logprob_rows is None
                and self.context_prompt_last_logprobs is None
                and self._mm_embeddings is None
                and self._mrope_position_ids is None
                and self._mrope_position_deltas is None
                and self._additional_context_outputs is None
                and self._additional_generation_outputs is None
                and self._encoder_output is None)

    def snapshot(self, *, beam_width: int) -> "PyResult":
        """Freeze output containers while sharing append-only tensor storage.

        Single-sequence streaming logprobs move to the response, preserving
        cumulative totals in fresh request storage. Beam search publishes full
        histories, so it copies their lists instead of consuming them. Additional
        outputs share their lists with response-time lengths for reads and IPC.

        Retaining an in-process response keeps the shared additional-output
        dictionaries and lists alive, including tensors appended after its
        captured lengths. An early response can therefore retain outputs for
        the entire stream even after the request is released. Reads and
        serialized state still include only the captured prefixes.
        """
        self._wait_for_context_logits_copy()
        if self._generation_logits is not None:
            if not self._streaming:
                self._generation_logits.finalize_chunked_transfer()
            self._generation_logits.wait_for_copy()
        result = copy(self)
        if self.context_prompt_logprob_rows is not None:
            result.context_prompt_logprob_rows = self.context_prompt_logprob_rows.copy(
            )
        del result.diff
        if self._log_probs is not None:
            if self._streaming and beam_width <= 1 and self.log_probs:
                self._log_probs = LogProbStorage()
                self._log_probs._init(result.log_probs)
                self._log_probs.cum_log_probs = result.cum_log_probs.copy()
            else:
                result._log_probs = copy(self._log_probs)
                if self.log_probs is not None:
                    result._log_probs.log_probs = [
                        probs.copy() for probs in self.log_probs
                    ]
                    result._log_probs.cum_log_probs = self.cum_log_probs.copy()
        if self._context_logits is not None:
            result._context_logits = copy(self._context_logits)
            result._context_logits._logits_indices = self._context_logits._logits_indices.copy(
            )
        if self._generation_logits is not None:
            result._generation_logits = copy(self._generation_logits)
            result._generation_logits._copy_event = None
            result._generation_logits._logits_indices = (
                self._generation_logits._logits_indices[-2:] if self._streaming
                else self._generation_logits._logits_indices.copy())
            if self._generation_logits.use_chunked_generation_logits:
                result._generation_logits._device_fragments = self._generation_logits._device_fragments.copy(
                )
                result._generation_logits._host_chunks = self._generation_logits._host_chunks.copy(
                )
        if self._additional_context_outputs is not None:
            result._additional_context_output_lengths = {
                name: len(outputs)
                for name, outputs in self._additional_context_outputs.items()
            }
        if self._additional_generation_outputs is not None:
            result._additional_generation_output_lengths = {
                name: len(outputs)
                for name, outputs in
                self._additional_generation_outputs.items()
            }
        return result

    @staticmethod
    def _bounded_additional_outputs(
        outputs: dict[str, list[torch.Tensor]] | None,
        lengths: dict[str, int] | None,
    ) -> dict[str, list[torch.Tensor]] | None:
        if outputs is None or lengths is None:
            return outputs
        return {
            name: outputs[name][:length]
            for name, length in lengths.items()
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # Queued responses may be serialized after the request appends more outputs.
        state.update(
            _additional_context_outputs=self._bounded_additional_outputs(
                self._additional_context_outputs,
                self._additional_context_output_lengths),
            _additional_generation_outputs=self._bounded_additional_outputs(
                self._additional_generation_outputs,
                self._additional_generation_output_lengths),
            _additional_context_output_lengths=None,
            _additional_generation_output_lengths=None)
        return state

    def reset_diff(self):
        self.diff = PyResult.Diff()

    def get_diff(self) -> Diff:
        self._wait_for_context_logits_copy()
        if self._generation_logits is not None:
            self._generation_logits.wait_for_copy()
        if self._context_logits is not None and self._context_logits._storage is not None:
            self.diff.context_logits_on_cpu = self.context_logits_on_cpu
        for i, context_logits in enumerate(self.diff.context_logits_list):
            if (not context_logits.is_cuda
                    and context_logits.untyped_storage().nbytes()
                    > context_logits.nbytes):
                # Clone partial views of a larger host-fallback buffer so PP
                # pickling relays only this chunk's rows, not the full prompt buffer.
                self.diff.context_logits_list[i] = context_logits.clone()
            else:
                self.diff.context_logits_list[i] = context_logits.to("cpu")
        for i, generation_logits in enumerate(self.diff.generation_logits_list):
            self.diff.generation_logits_list[i] = generation_logits.to("cpu")
        if self.diff.encoder_output is not None:
            self.diff.encoder_output = self.diff.encoder_output.detach().cpu()
        return self.diff

    def apply_diff(self, diff: Diff):
        if diff.prompt_logprob_rows:
            if self.context_prompt_logprob_rows is None:
                self.context_prompt_logprob_rows = []
            self.context_prompt_logprob_rows.extend(diff.prompt_logprob_rows)
        if diff.prompt_last_logprobs is not None:
            self.context_prompt_last_logprobs = diff.prompt_last_logprobs
        if diff.exclude_last_generation_logits is not None:
            self._exclude_last_generation_logits = diff.exclude_last_generation_logits
        if len(diff.context_logits_list) > 0:
            first = diff.context_logits_list[0]
            # Preserve host fallback, including when only the receiving rank
            # lacks space for the complete result.
            device = torch.device(
                "cpu" if diff.context_logits_on_cpu else "cuda")
            self._context_logits.prepare(first.shape[-1],
                                         first.dtype,
                                         device,
                                         cpu_fallback=True)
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

    def prepare_context_logits(self, vocab_size: int,
                               device: torch.device) -> None:
        """Allocate the complete FP32 context-logits storage before projection.

        Args:
            vocab_size: Full (gathered) vocabulary size of each stored row.
            device: Preferred device; GPU allocation failure falls back to
                host memory.
        """
        assert self._context_logits is not None
        self._context_logits.prepare(vocab_size,
                                     torch.float32,
                                     device,
                                     cpu_fallback=True)

    @property
    def context_logits_on_cpu(self) -> bool:
        assert self._context_logits is not None and self._context_logits._storage is not None
        return self._context_logits._storage.device.type == "cpu"

    def append_prompt_logprobs(self, rows: torch.Tensor) -> None:
        """Record reduced prompt logprobs of consecutive prompt tokens.

        Args:
            rows: ``[tokens, columns]`` FP64 host tensor from
                ``reduce_prompt_logprobs``; row ``t`` scores the prompt token
                that follows the ``t``-th consumed context position.
        """
        if self.context_prompt_logprob_rows is None:
            self.context_prompt_logprob_rows = []
        self.context_prompt_logprob_rows.append(rows)
        self.diff.prompt_logprob_rows.append(rows)

    def set_prompt_last_logprobs(self, logprobs: torch.Tensor) -> None:
        """Retain the last prompt position's normalized log probabilities.

        The worker scores the first generated token with this row once it is
        known, without normalizing it again.

        Args:
            logprobs: ``[1, vocab]`` FP32 host tensor of log-softmax values,
                normalized on the device that produced the logits.
        """
        self.context_prompt_last_logprobs = logprobs
        self.diff.prompt_last_logprobs = logprobs

    def append_context_logits(self,
                              context_logits: torch.Tensor,
                              *,
                              reusable: bool = False,
                              retain_owned: bool = False) -> None:
        """Store context logits and record the current chunk for rank updates.

        A pending host copy completes before ``context_logits`` is read or
        ``snapshot``, ``get_diff``, or ``drop_context_logits`` returns.

        Args:
            context_logits: Logits with shape [tokens, vocab] or
                [tokens, beam_width, vocab].
            reusable: The source can be overwritten immediately after this
                call, so a host copy must complete before returning.
            retain_owned: Keep the stored destination view in the rank diff.
        """
        if self._context_logits:
            if self._context_logits_skip_rows > 0:
                rows = context_logits.size(0)
                if rows <= self._context_logits_skip_rows:
                    self._context_logits_skip_rows -= rows
                    return
                context_logits = context_logits[self._context_logits_skip_rows:]
                self._context_logits_skip_rows = 0
            self._context_logits.append(context_logits, reusable=reusable)
            stored = self._context_logits.get(all_logits=False,
                                              exclude_last=False)
            assert stored is not None
            if not reusable and context_logits.is_cuda and not stored.is_cuda:
                # Later chunks on the same stream finish after earlier copies.
                self._context_logits_copy_event = host_completion_event(
                    "result")
                self._context_logits_copy_event.record()
            if reusable or retain_owned:
                context_logits = stored[:, 0]
            self.diff.context_logits_list.append(context_logits)

    def _wait_for_context_logits_copy(self) -> None:
        if self._context_logits_copy_event is not None:
            self._context_logits_copy_event.synchronize()
            self._context_logits_copy_event = None

    def append_generation_logits(self,
                                 generation_logits: torch.Tensor,
                                 *,
                                 record_diff: bool = True) -> None:
        """Append generation logits to storage.

        Args:
            generation_logits: Logits tensor for the generated token(s).
            record_diff: Also append the rows to ``self.diff`` for PP relay;
                pass ``False`` when no pipeline rank consumes it or every PP
                rank stores the rows locally.
        """
        if self._generation_logits:
            self._generation_logits.append(generation_logits)
            if record_diff:
                if (generation_logits.is_cuda
                        and generation_logits.untyped_storage().nbytes()
                        > generation_logits.nbytes):
                    # Detach narrow views (such as the last context token) from a
                    # full prefill logits buffer so the diff does not pin it on GPU.
                    generation_logits = generation_logits.clone()
                self.diff.generation_logits_list.append(generation_logits)

    def reset_generation_logits(self) -> None:
        """Replace generation logits storage with a fresh empty buffer.

        Existing response snapshots may still reference the old ``_storage``,
        so a new ``LogitsStorage`` is allocated rather than mutating in place.
        """
        old = self._generation_logits
        if old is not None:
            old.wait_for_copy()
            self._generation_logits = LogitsStorage(
                seq_length=old.seq_length,
                use_device_memory=old.use_device_memory,
                extra_token_for_overlap_scheduler=False,
                use_chunked_generation_logits=old.use_chunked_generation_logits,
                chunk_size=old.chunk_size,
                cpu_fallback=old._cpu_fallback,
                fallback_warning_key=old._fallback_warning_key,
                fallback_warning_message=old._fallback_warning_message,
            )
            self.diff.generation_logits_list = []

    def prepare_context_logits_for_beam_replay(self) -> None:
        """Record already-stored context rows so beam replay skips them."""
        if self._context_logits is not None and self._context_logits._logits_indices:
            self._context_logits_skip_rows = self._context_logits._logits_indices[
                -1][1]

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
        # Each handle carries only its item: a handle to a view of the
        # forward's whole output would map, and serialize, all of it. Copy
        # every item before exporting any, so a failed copy exports nothing.
        split_embeddings = [
            own_storage(emb)
            for emb in torch.split(mm_embeddings, mm_embedding_lengths, dim=0)
        ]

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

    def release_exports(self) -> None:
        """Consume the handles this result exported; no response will deliver them."""
        release_exported_handles(self)
        self._mm_embeddings = None
        self._mrope_position_ids = None
        self._mrope_position_deltas = None
        self.diff.mm_embeddings = None
        self.diff.mrope_position_ids = None
        self.diff.mrope_position_deltas = None

    def drop_context_logits(self) -> None:
        """Drop the stored context logits; no response will deliver them."""
        self._wait_for_context_logits_copy()
        self._context_logits = None
        self.diff.context_logits_list = []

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
        self._wait_for_context_logits_copy()
        return storage[:, 0]  # remove beam_width axis for context

    @property
    def generation_logits_chunks(self) -> list[torch.Tensor] | None:
        """Chunk slices ``[seq_chunk, beam_width, vocab_size]`` without joining."""
        if not self._generation_logits:
            return None
        return self._generation_logits.get_chunks(
            all_logits=not self._streaming,
            exclude_last=self._exclude_last_generation_logits)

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
        outputs = self._bounded_additional_outputs(
            self._additional_context_outputs,
            self._additional_context_output_lengths)
        if outputs is None:
            return None
        return {
            name: torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
            for name, chunks in outputs.items() if chunks
        }

    @property
    def additional_generation_outputs(self) -> Dict[str, torch.Tensor] | None:
        outputs = self._bounded_additional_outputs(
            self._additional_generation_outputs,
            self._additional_generation_output_lengths)
        if outputs is None:
            return None
        return {
            name: torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
            for name, chunks in outputs.items() if chunks
        }

    @property
    def encoder_output(self) -> torch.Tensor | None:
        return self._encoder_output


def release_exported_handles(result: "PyResult | LlmResult") -> None:
    """Consume a result's shared tensor handles that no consumer will open.

    The producer cannot free an exported allocation until each of its handles is opened
    and released, or consumed here.
    """
    handles = [
        *(result.mm_embedding_handles or ()),
        result.mrope_position_ids_handle,
        result.mrope_position_deltas_handle,
    ]
    for handle in handles:
        if handle is not None:
            try:
                SharedTensorContainer.release_dict(handle)
            except (KeyError, ValueError, TypeError, OSError,
                    RuntimeError) as exc:
                logger.warning("Could not release exported tensor handle: %s",
                               exc)


def release_undelivered_response(response: Any) -> None:
    """Consume the exported handles of a response that no client will receive.

    Handles both native responses and responses decoded from the ZMQ wire.
    """
    has_error = getattr(response, "has_error", None)
    if callable(has_error) and has_error():
        return
    result = getattr(response, "result", None)
    if isinstance(result, LlmResult):
        release_exported_handles(result)
    elif result is not None:
        from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResult
        from tensorrt_llm.executor.zmq_wire.tensor_handles import (
            release_external_tensor_handle, result_tensor_handles)

        if isinstance(result, ZmqStepResult):
            for handle in result_tensor_handles(result):
                release_external_tensor_handle(handle)


class LlmResult:
    """LlmResult wraps `bindings.executor.Result` but detour some features to Python implementation"""
    if TYPE_CHECKING:
        ctx_computed_tokens: int
        ctx_first_begin: int
        ctx_num_chunks: int
        generation_logits: torch.Tensor | None

    py_result_properties = frozenset(
        ('context_logits', 'context_prompt_logprob_rows',
         'context_prompt_last_logprobs', 'generation_logits', 'log_probs',
         'cum_log_probs', 'first_gen_log_probs', 'mm_embedding_handles',
         'additional_context_outputs', 'additional_generation_outputs',
         'encoder_output', 'mrope_position_ids_handle',
         'mrope_position_deltas_handle'))

    @property
    def generation_logits_chunks(self) -> list[torch.Tensor] | None:
        if 'generation_logits' in self.__dict__:
            return None
        return self._py_result.generation_logits_chunks

    def __init__(self,
                 result: Union[bytes, tensorrt_llm.bindings.executor.Result],
                 py_result: PyResult,
                 is_final: bool = False,
                 time_breakdown_metrics: Optional[Dict] = None):
        self._result = result
        self._py_result = py_result
        self.is_final = is_final
        # Whether the request ended after its context (prefill) pass.
        self.ends_after_context = False
        # Whether the request asked for perf metrics.
        self.return_perf_metrics = False
        self.cached_tokens = 0
        # The generation limit the request runs with, after admission.
        self.admitted_max_tokens: Optional[int] = None
        # Cumulative (accepted, drafted) speculative-decoding draft-token
        # totals from the PyTorch executor; used to backfill
        # RequestPerfMetrics.speculative_decoding on the client side
        # (GenerationResultBase._handle_sequence). None when no drafting ran.
        self.per_pos_drafted: Optional[List[int]] = None
        self.per_pos_accepted: Optional[List[int]] = None
        self.spec_dec_totals = None
        # Context-worker usage for gen-first disagg, delivered via the
        # KV-transfer aux buffer (see _maybe_attach_ctx_usage).
        self.ctx_usage = None
        # Explicit context-to-generation remote-tail replay boundary.
        self.remote_tail_start: Optional[int] = None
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

    def __setstate__(self, state):
        # Unpickling looks __setstate__ up on every LlmResult it rebuilds (each
        # response on the RPC / IPC path). Without this definition the lookup
        # falls into __getattr__ above, which raises AttributeError on the
        # half-built object after a Python frame and a failed delegation.
        self.__dict__.update(state)

    def deserialize(self):
        self._result = tensorrt_llm.bindings.executor.deserialize_result(
            self._result)

    def get_result(self):
        if tmp_res := tensorrt_llm.bindings.executor.deserialize_result(
                self._result):
            return tmp_res
        return None


@dataclass
class SequenceGroupState:
    """State shared by the sequences of one request, parent and children."""

    # The group's client result ends with its first error response.
    error_sent: bool = False
    # Sequences in the group, and the request ids of those already retired.
    size: int = 1
    retired: set[int] = field(default_factory=set)

    def retire(self, request_id: int) -> bool:
        """Record that a sequence retired.

        Args:
            request_id: The retired sequence's request id.

        Returns:
            Whether every sequence of the group has retired.
        """
        self.retired.add(request_id)
        return len(self.retired) == self.size


@dataclass
class LlmResponse:
    request_id: int
    error_msg: Optional[str] = None
    result: Optional[LlmResult] = None
    client_id: Optional[int] = None
    # An error that ends an n>1 group, whose other sequences may still publish.
    ends_sequence_group: bool = False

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


# Creation order of requests, which is the order they arrive in.
_ARRIVAL_SEQ = itertools.count()


class LlmRequest(tensorrt_llm.bindings.internal.batch_manager.LlmRequest):
    """LlmRequest wraps `bindings.internal.batch_manager.LlmRequest`
    but detour some features to Python implementation"""

    if TYPE_CHECKING:
        _disagg_diagnostics_kv_deferral_count: int
        _disagg_diagnostics_kv_rollback_counts: dict[str, int]
        _scan_serial: int
        paged_kv_block_ids: list[int]
        py_connector_delivered: bool
        py_connector_load_async: bool
        py_connector_prefix_end: int | None
        py_connector_prefix_start: int | None
        py_ctx_computed_tokens: int
        py_ctx_first_begin: int
        py_ctx_num_chunks: int
        py_first_gen_tokens: list[int]
        py_helix_prompt_tail: list[int]
        py_kv_cache_xfer_bytes: int
        py_kv_reuse_poisoned: bool
        py_midchunk_pass_point: int | None
        py_midchunk_snapshot_alignment: int | None
        py_mm_run_metadata: _MmRunMetadata | None
        py_mrope_delta_cache_slot: int | None
        py_mrope_position_delta: torch.Tensor | None
        py_verify_len: int | None

        # Exposed by the native base class.
        def _register_child_request(
            self, child: tensorrt_llm.bindings.internal.batch_manager.LlmRequest
        ) -> None:
            ...

        @property
        def _native_child_requests(
            self
        ) -> list[tensorrt_llm.bindings.internal.batch_manager.LlmRequest]:
            ...

        # Read-only property exposed by the native base class.
        @property
        def kv_cache_retention_config(
                self) -> "tllm_executor.KvCacheRetentionConfig | None":
            ...

    def __init__(
            self,
            *args,
            # Detour handling of some parameters
            client_id: int = None,
            return_log_probs: bool = False,
            return_context_logits: bool = False,
            context_logits_explicit: bool = True,
            prompt_logprobs: int | None = None,
            prompt_logprobs_simple_format: bool = False,
            return_generation_logits: bool = False,
            return_logits_device_memory: bool = True,
            exclude_last_generation_logits: bool = False,
            additional_outputs: Optional[List[str]] = None,
            return_perf_metrics: bool = False,
            stop_words_list: list[list[int]] | None = None,
            llm_request: Optional[
                tensorrt_llm.bindings.internal.batch_manager.LlmRequest] = None,
            parent_request: Optional["LlmRequest"] = None,
            child_id: Optional[int] = None,
            seq_slot: Optional[int] = None,
            num_logprobs: int = 0,
            use_chunked_generation_logits: bool = True,
            logits_chunk_size: int = 8,
            logprobs_mode: LogprobMode = LogprobMode.RAW,
            logprobs_simple_format: bool = False,
            embedding_bias: EmbeddingBias | None = None,
            return_routed_experts: bool = False,
            watermarking: Optional[bool] = None,
            locality_domain_id: Optional[int] = None,
            _validation_error: Exception | None = None,
            **kwargs):
        # Cached by OneModelSamplingParams.of_request.
        self.py_spec_sampling_params: "OneModelSamplingParams | None" = None

        self.py_logits_post_processors = kwargs.pop("py_logits_post_processors",
                                                    None)
        # Owned entirely on the Python side: the TorchSampler and the one-model
        # speculative logit edits consume it, so the C++ request carries no copy.
        self.py_embedding_bias = embedding_bias
        self.py_position_ids: list[int] | np.ndarray | None = kwargs.pop(
            "position_ids", None)
        self.py_guided_decoding_params = kwargs.pop("guided_decoding_params",
                                                    None)
        self.py_end_id: Optional[int] = kwargs.pop("end_id", None)
        self.py_lora_path: str | None = kwargs.pop("py_lora_path", None)
        self.py_lora_ckpt_source: str | None = kwargs.pop(
            "py_lora_ckpt_source", None)
        # The request owns one MM aggregate. Compatibility properties below
        # expose the existing field names without duplicate data or state.
        mm_data = kwargs.pop("py_multimodal_data", None)
        self.py_multimodal_params: MultimodalParams | None = (MultimodalParams(
            multimodal_data=mm_data) if mm_data is not None else None)
        # Per-item MM encoder state, created at admission by
        # `initialize_multimodal_encoder_request` when raw MM payloads must
        # run through the item scheduler; `None` otherwise (also the
        # request-kind signal: state presence == item-scheduling request).
        self.py_mm_encoder_state: Optional[MultimodalEncoderRequestState] = None
        encoder_input_tokens = kwargs.get("encoder_input_tokens")
        encoder_output_len = kwargs.get("encoder_output_len")
        # Python owns the feature payload; native scheduling only needs its
        # length. Keep the payload across pause() so the encoder can run again.
        encoder_input_features = kwargs.pop("encoder_input_features", None)
        self.py_encoder_input_features: Optional[
            torch.Tensor] = encoder_input_features
        if encoder_input_features is not None:
            kwargs["encoder_input_length"] = encoder_input_features.shape[0]
        return_encoder_output = bool(kwargs.pop("return_encoder_output", False))
        if (llm_request is None and encoder_input_tokens is not None
                and self.py_encoder_input_features is None
                and encoder_output_len is None):
            encoder_output_len = len(encoder_input_tokens)
            kwargs["encoder_output_len"] = encoder_output_len

        # Cross-iter MM encoder prefetch event: stamped by the side-stream
        # producer in `modeling_multimodal_mixin._dispatch_cross_iter_prefetch`
        # and consumed (then cleared) in `DecoderInputPreparer.prepare_inputs`
        # when the request is next scheduled.
        self.py_mm_encoder_event: Optional[torch.cuda.Event] = None

        if parent_request is not None:
            if llm_request is not None or child_id is None:
                raise ValueError(
                    "Child construction requires a parent and child_id only.")
            super().__init__(parent_request, child_id)
        elif llm_request is not None:
            super().__init__(llm_request)
        else:
            super().__init__(*args,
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
        self.reset_teardown_state(clear_terminal_intent=True)
        self.py_client_id = client_id
        self.py_request_id = self.request_id
        self.py_arrival_seq = next(_ARRIVAL_SEQ)
        self.py_llm_request_type = self.llm_request_type
        self.py_min_length = self.sampling_config.min_tokens
        # Whether the sampler's in-graph fast tier can sample this request;
        # decided on first use (TorchSampler._can_use_fast_path) because it
        # depends only on parameters that never change after admission.
        self.py_fast_path_ok: Optional[bool] = None
        self.py_per_pos_drafted = [0] * MAX_SPEC_DECODE_POSITIONS
        self.py_per_pos_accepted = [0] * MAX_SPEC_DECODE_POSITIONS
        # Cumulative spec-decode counters backing
        # RequestPerfMetrics.speculative_decoding for return_perf_metrics. The
        # PyTorch executor owns and accumulates these exact counters and
        # attaches them to the response; unlike these counters, the per-pos
        # arrays are capped at MAX_SPEC_DECODE_POSITIONS. See
        # PyExecutor._handle_responses and LlmResult.spec_dec_totals.
        self.py_total_draft_tokens = 0
        self.py_total_accepted_draft_tokens = 0
        self.is_attention_dp_dummy = False
        self.is_cuda_graph_dummy = False
        self.py_kv_transfer_start_time = None
        self.py_kv_transfer_timed_out = False
        # Set by the transceiver when a received prompt is verified as written.
        self.py_kv_transfer_verified = False
        # Set when the request's logits held NaN or +inf; it is failing and
        # must not hand off or save its KV.
        self.py_nonfinite_logits = False
        # Transfer evidence for accounting, never permission to release KV.
        # A peer cancellation counts as an error only without a matching client abort.
        self.py_kv_transfer_committed_cause: Optional[Literal[
            "timeout", "error", "peer_cancel"]] = None
        # Set once a received generation request's first token is found not
        # to end it, so the executor does not recheck it while it waits.
        self.py_first_token_checked = False
        # Python-side locality domain ownership. ``None`` is used for non-localized
        # execution; localized requests must pass a concrete value at creation.
        self.py_locality_domain_id = locality_domain_id
        # Prevent recreation after a send session drops peer registration.
        self.py_kv_send_session_retired = False
        # Written once by the receive owner after closure; duplicate-call
        # outcome, not independent evidence that memory may be released.
        self.py_kv_receive_cancel_outcome: "ReceiveCancellation | None" = None
        # Legacy rank-local logical disposition, independent of physical
        # retirement. Group cancellation keeps its decision with its owner.
        self.py_kv_receive_cancel_disposition: "ReceiveCancellation | None" = None

        # Encoder-decoder handoff, set by PyExecutor._scatter_encoder_output
        # when the encoder output is published:
        # * py_encoder_output: this request's view of the packed encoder
        #   output, dropped once the first context step has projected cross-KV
        #   or when the request terminates.
        # * py_encoder_output_ready_event: completes when the output is ready;
        #   schedulers hold the context step until then, and the executor
        #   drops it when it attaches the output to the execution stream.
        # * py_skip_cross_kv_projection: False until the first context step
        #   has written cross-KV, then True for later chunks and decode steps.
        #   Read only for context requests: by the cross-attention projection,
        #   the V1 and V2 cross-KV reservation and the CUDA graph key.
        # All three are unused for decoder-only models.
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
        # SamplingParams.watermarking: None/True requests a watermark, False opts out.
        self.py_watermarking = watermarking
        # Cached by TorchSampler: the request filters nothing but its temperature.
        self.py_watermark_neutral: Optional[bool] = None
        # Router Replay: attach routed_experts to this request's output.
        self.py_return_routed_experts = return_routed_experts
        self.py_return_context_logits = return_context_logits
        self.py_context_logits_explicit = context_logits_explicit
        self.py_prompt_logprobs = prompt_logprobs
        self.py_prompt_logprobs_simple_format = prompt_logprobs_simple_format
        self.py_return_generation_logits = return_generation_logits
        self.py_return_logits_device_memory = return_logits_device_memory
        self.py_additional_outputs = additional_outputs

        self.py_beam_width = cast(int, self.sampling_config.beam_width)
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
        # Prompt tokens beyond the conversation's previous turn, set by the
        # conversation-aware attention-DP router; None when not estimated.
        self.py_uncached_prefill_tokens: int | None = None
        # Set once the V2 scheduler has checked that estimate against the prefix cache.
        self.py_uncached_prefill_probed = False
        # Held batch-wait iterations; set past limit on release.
        self.py_batch_wait_iters = 0
        self.py_original_end_id = self.py_end_id
        self.py_bad_words = None
        self.py_no_repeat_ngram_size = None
        self.py_kv_hints: Optional[KvHintsSnapshot] = None
        # Precomputed rows for some prompt positions; read-only and shared
        # with child requests.
        self.py_prompt_embeds: Optional[PromptEmbeds] = None
        # The V2 KV cache manager's per-row block keys, filled on first use:
        # (row positions, per-row keys or None).
        self.py_prompt_embeds_key_memo: Optional[tuple[
            list[int], list[Optional[bytes]]]] = None
        # The largest id of a prompt the prompt-tail transport restored
        # (llmapi/engine_client/prompt_tail.py) when recorded; None: admission scans it.
        self.py_prompt_token_bound: Optional[int] = None
        # Set once decoder-tail batching has held this context's final window for a pass.
        self.py_ctx_decoder_held = False

        # In-forward Mamba snapshot point P the scheduler let this context
        # chunk run past (the GDN cache manager consumes it).
        self.py_mamba_inforward_snapshot_point: Optional[int] = None
        # Whether the first GEN step of a generation-only request was streamed.
        self.py_gen_first_emitted = False
        # KVCacheV2Scheduler context ordering: the scheduler iteration the
        # request was first pending.
        self.py_ctx_sched_since_iter: Optional[int] = None

        self.py_num_connector_matched_tokens = 0

        # Destination pages are reported once per allocation. Destroying the
        # allocation clears this flag so replay can report its new pages.
        self.py_connector_allocation_reported = False

        # Survives allocation resets so a failed external read cannot keep
        # restarting the request while the store still advertises its keys.
        self.py_connector_load_failed: bool = False

        # The connector's answer for this allocation when the scheduler asked
        # at admission (kv_connector_config.admission_query), so
        # prepare_resources uses it instead of asking again. Cleared when read
        # and when the allocation is released.
        self.py_connector_admission_offer: Optional[
            "ConnectorAdmissionOffer"] = None

        # End of the prefix served from outside the manager (a KV cache
        # connector's load, or a staging fetch the request resumes from) retained
        # by this allocation, or 0. This depth survives async parking; local reuse
        # cannot reconstruct it.
        self.py_served_prefix_end = 0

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
        self.py_sequence_group = SequenceGroupState()

        self._validation_error = _validation_error

    # NB: Not overriding validate(), because that appears not to be used.
    def raise_if_validation_failed(self) -> None:
        if self._validation_error is not None:
            raise self._validation_error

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
        agrees with llmRequest.cpp; test_vbws_beam_width_by_iter_follows_array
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

    def reset_teardown_state(self, *, clear_terminal_intent: bool) -> None:
        """Start an allocation lifetime with fresh release and PP-vote state.

        Resource release and PP agreement apply to one allocation and reset on
        every replay. Terminal intent and completed teardown belong to the
        request: recompute preserves them so a failed victim cannot replay.
        Construction and legacy pause explicitly start a nonterminal lifetime.
        """
        self.py_request_resources_released = False
        self.py_request_pp_termination_agreed = False
        if clear_terminal_intent:
            self.py_request_termination_requested = False
            self.py_request_terminated = False

    def _initialize_execution_state(self,
                                    *,
                                    seq_slot: Optional[int],
                                    orig_prompt_len: int,
                                    clear_draft_tokens: bool = False) -> None:
        self.reset_teardown_state(clear_terminal_intent=False)
        self.py_prompt_len = self.prompt_len
        self.py_orig_prompt_len = orig_prompt_len
        self.py_max_new_tokens = self.max_new_tokens
        # CP sequence lengths are relevant to helix parallelism.
        self.seqlen_this_rank_cp = self.prompt_len
        self.total_input_len_cp = self.prompt_len
        self.py_helix_is_inactive_rank = False
        # Manager-owned helix decode-step counter; see
        # KVCacheManagerV2._set_helix_rank_fields.
        self.py_helix_decode_group_index = 0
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
        # Established only after the Global cache claim succeeds. The physical
        # replay prefix is additional compute, never logical context progress.
        self.py_ced_replay = None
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
        # this gen request produced 0 real draft tokens, so _pack_extend_requests
        # one-hots its stale draft_probs slot. Consumed (and cleared) there.
        self.py_needs_onehot_draft_probs = False
        # When forcing is active, input preparation and disaggregated receive
        # record the draft width before padding for the next verification.
        self.py_real_draft_len = 0
        # The receive buffer has IDs but no local proposal distributions.
        self.py_received_draft_len: int | None = None
        self.py_num_accepted_draft_tokens_indices = []
        self.py_rewind_draft_token_separate_adjustment = 0
        self.py_decoding_iter = 0
        self.py_ctx_pre_resize_cap = None
        self.py_draft_ctx_pre_resize_cap = None
        self.py_csa2_remote_tail_mode = None
        self.py_csa2_remote_tail_start = None
        self.py_csa2_remote_tail_split = None
        self._cached_tokens = 0
        self._cached_tokens_set = False

    def pause(self, max_input_len: int) -> None:
        """Pause the request; for beam search, drop stale generation logits that replay will regenerate."""
        super().pause(max_input_len)
        if getattr(self, "py_beam_width", 1) > 1 and getattr(
                self, "py_result", None) is not None:
            self.py_result.reset_generation_logits()
            self.py_result.prepare_context_logits_for_beam_replay()

    def reset_for_recompute(self, max_input_len: int) -> None:
        """Reset Python-side execution state so the request can replay prefill."""
        self.pause(max_input_len)
        self._initialize_execution_state(seq_slot=None,
                                         orig_prompt_len=self.prompt_len,
                                         clear_draft_tokens=True)
        # The replay prefills against the prefix cache as it is now.
        self.py_uncached_prefill_probed = False

    @property
    def py_admitted_max_tokens(self) -> int:
        """The generation limit the request runs with, counted from its original prompt.

        A replay (``reset_for_recompute``) moves the generated tokens into the
        prompt and leaves the rest of the budget in ``py_max_new_tokens``.
        """
        return self.py_max_new_tokens + self.py_orig_prompt_len - self.orig_prompt_len

    @property
    def is_generation_only_request(self):
        # Must stay a property: the C++ base exposes this as a read-only
        # property (nanobind/batch_manager/bindings.cpp), and a plain method
        # here shadows it with something always-truthy for any caller that
        # reads it as an attribute.
        return self.py_llm_request_type == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY

    @property
    def context_remaining_length(self):
        """Context rows left on this worker, accounting for remote-tail handoff."""
        if getattr(self, "py_csa2_remote_tail_mode", None) == "source":
            end = self.py_csa2_remote_tail_start
            if end is not None:
                # An empty transferred prefix still needs a schedulable source
                # step. Run the prompt through the encoder only; the generation
                # worker replays the full prompt from position zero.
                if end == 0:
                    end = self.prompt_len
                return max(0, end - self.context_current_position)
        return super().context_remaining_length

    @property
    def is_last_context_chunk(self):
        """Whether this chunk reaches this worker's effective context end."""
        if getattr(self, "py_csa2_remote_tail_mode", None) == "source":
            end = self.py_csa2_remote_tail_start
            if end is not None:
                if end == 0:
                    end = self.prompt_len
                return self.context_current_position + self.context_chunk_size == end
        return super().is_last_context_chunk

    def create_response(self) -> LlmResponse | None:
        """Create an LlmResponse from the current request state.

        This method generates a response containing the request's execution results,
        including generated tokens, logits, and completion status. It wraps the
        parent class's serialized result in a PyTorch-specific LlmResponse object.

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
        result, is_final = super().create_serialized_result()

        if len(result) == 0:
            return None
        py_result = self.py_result.snapshot(beam_width=self.py_beam_width)

        # Only include time_breakdown_metrics in the final response to avoid O(N²) overhead
        # during streaming (copying all step_metrics for every token is very expensive)
        time_breakdown_metrics = None
        if is_final and self.py_perf_timing is not None:
            time_breakdown_metrics = {}
            if self.py_perf_timing.step_metrics:
                time_breakdown_metrics[
                    'step_metrics'] = self.py_perf_timing.step_metrics.copy()
            if self.py_perf_timing.ctx_chunk_metrics:
                time_breakdown_metrics[
                    'ctx_chunk_metrics'] = self.py_perf_timing.ctx_chunk_metrics.copy(
                    )
            if self.py_perf_timing.ctx_gpu_forward_time is not None:
                time_breakdown_metrics[
                    'ctx_gpu_forward_time'] = self.py_perf_timing.ctx_gpu_forward_time
            if self.py_perf_timing.ctx_gpu_sample_time is not None:
                time_breakdown_metrics[
                    'ctx_gpu_sample_time'] = self.py_perf_timing.ctx_gpu_sample_time
            # Only set if there's actual data
            if not time_breakdown_metrics:
                time_breakdown_metrics = None

        llm_result = LlmResult(
            result,
            py_result,
            is_final,
            time_breakdown_metrics=time_breakdown_metrics,
        )
        if getattr(self, "py_csa2_remote_tail_mode", None) == "source":
            llm_result.remote_tail_start = self.py_csa2_remote_tail_start
        llm_result.cached_tokens = self.cached_tokens
        if is_final and not self.is_generation_only_request:
            # A generation-only request runs no context pass here.
            llm_result.ends_after_context = self.py_decoding_iter <= 1
        llm_result.return_perf_metrics = self.return_perf_metrics
        return LlmResponse(
            request_id=self.py_request_id
            if not self.is_child else self.parent_request_id,
            result=llm_result,
            client_id=self.py_client_id,
        )

    @property
    def is_dummy(self):
        return self.is_attention_dp_dummy or self.is_cuda_graph_dummy or self.is_dummy_request

    def finish_by(self, reason: FinishReason, beam: int) -> None:
        """CPP finish by reason does not support beam_width > 1"""
        self.state = LlmRequestState.GENERATION_COMPLETE
        self.set_finished_reason(reason, beam)

    @property
    def py_multimodal_data(self) -> dict[str, Any] | None:
        """Request-owned processed payload, e.g. ``{"image": {"pixel_values": tensor}}``.

        The same dict stores the common item record under
        ``MULTIMODAL_ENCODER_ITEM_METADATA_KEY`` and model-specific auxiliary data.
        """
        params = self.py_multimodal_params
        return params.multimodal_data if params is not None else None

    @py_multimodal_data.setter
    def py_multimodal_data(self, data: dict[str, Any] | None) -> None:
        if self.py_multimodal_params is None:
            if data is not None:
                self.py_multimodal_params = MultimodalParams(
                    multimodal_data=data)
        else:
            self.py_multimodal_params.multimodal_data = data

    @property
    def py_mm_encoder_state(self) -> MultimodalEncoderRequestState | None:
        """Item-encoding progress and cache references owned by the request Params.

        Set at encoder admission and cleared by request cleanup. Inline encoding
        and requests with precomputed embeddings leave it unset.
        """
        params = self.py_multimodal_params
        return params.encoder_state if params is not None else None

    @py_mm_encoder_state.setter
    def py_mm_encoder_state(
            self, state: MultimodalEncoderRequestState | None) -> None:
        if self.py_multimodal_params is None:
            if state is None:
                return
            self.py_multimodal_params = MultimodalParams()
        self.py_multimodal_params.encoder_state = state

    @property
    def py_mm_encoder_event(self) -> torch.cuda.Event | None:
        """Completion event for encoder work queued on the prefetch CUDA stream.

        Consumers wait before reading the staged payload or embeddings; the
        executor clears the event after that work is consumed or cleaned up.
        """
        params = self.py_multimodal_params
        return params.encoder_event if params is not None else None

    @py_mm_encoder_event.setter
    def py_mm_encoder_event(self, event: torch.cuda.Event | None) -> None:
        if self.py_multimodal_params is None:
            if event is None:
                return
            self.py_multimodal_params = MultimodalParams()
        self.py_multimodal_params.encoder_event = event

    def create_child_request(self, child_id: int) -> None:
        """Construct a child with copied inputs and fresh execution/output state.

        Mutable Python inputs are copied independently. Logits processor lists
        are shallow-copied to preserve callable identity and user-owned state.
        Encoder features and native tensor inputs are shared read-only; clone
        before mutation.
        Runtime events, cache ownership, sampler progress, and result history
        are initialized by the constructor rather than inherited from a parent.
        """
        if (self.py_mm_encoder_state is not None
                or self.py_mm_encoder_event is not None):
            raise RuntimeError(
                "Child requests must be created before MM encoder admission")
        child = LlmRequest(
            parent_request=self,
            child_id=child_id,
            client_id=self.py_client_id,
            return_log_probs=self.py_return_log_probs,
            return_context_logits=self.py_return_context_logits,
            context_logits_explicit=self.py_context_logits_explicit,
            prompt_logprobs=self.py_prompt_logprobs,
            prompt_logprobs_simple_format=self.py_prompt_logprobs_simple_format,
            return_generation_logits=self.py_return_generation_logits,
            return_logits_device_memory=self.py_return_logits_device_memory,
            exclude_last_generation_logits=self.py_result.
            _exclude_last_generation_logits,
            additional_outputs=deepcopy(self.py_additional_outputs),
            return_perf_metrics=self.return_perf_metrics,
            return_encoder_output=self.py_return_encoder_output,
            stop_words_list=deepcopy(self.py_stop_words_list),
            num_logprobs=self.py_num_logprobs,
            use_chunked_generation_logits=self.py_use_chunked_generation_logits,
            logits_chunk_size=self.py_logits_chunk_size,
            logprobs_mode=self.py_logprobs_mode,
            logprobs_simple_format=self.py_logprobs_simple_format,
            return_routed_experts=self.py_return_routed_experts,
            watermarking=self.py_watermarking,
            embedding_bias=deepcopy(self.py_embedding_bias),
            position_ids=deepcopy(self.py_position_ids),
            guided_decoding_params=deepcopy(self.py_guided_decoding_params),
            end_id=self.py_end_id,
            py_lora_path=self.py_lora_path,
            py_lora_ckpt_source=self.py_lora_ckpt_source,
            py_logits_post_processors=(self.py_logits_post_processors.copy()
                                       if self.py_logits_post_processors
                                       is not None else None),
            py_multimodal_data=deepcopy(
                self.py_multimodal_data,
                _shared_attachment_memo(self.py_multimodal_data)),
            encoder_input_features=self.py_encoder_input_features,
            locality_domain_id=self.py_locality_domain_id,
            _validation_error=self._validation_error,
        )
        child.py_bad_words = deepcopy(self.py_bad_words)
        child.py_no_repeat_ngram_size = self.py_no_repeat_ngram_size
        child.py_original_end_id = self.py_original_end_id
        child.py_disaggregated_params = deepcopy(self.py_disaggregated_params)
        child.py_conversation_params = deepcopy(self.py_conversation_params)
        child.py_kv_hints = self.py_kv_hints
        child.py_prompt_embeds = self.py_prompt_embeds
        child.py_uncached_prefill_tokens = self.py_uncached_prefill_tokens
        child.py_disable_speculative_decoding = self.py_disable_speculative_decoding
        child.is_attention_dp_dummy = self.is_attention_dp_dummy
        child.is_cuda_graph_dummy = self.is_cuda_graph_dummy
        child.py_sequence_group = self.py_sequence_group

        # Register only after all input copies and Python initialization succeed.
        self._register_child_request(child)
        self.child_requests.append(child)
        self.py_sequence_group.size += 1


def _validate_optional_int_sequence(values: Any,
                                    field_name: str) -> Optional[Sequence[int]]:
    if values is None:
        return None
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{field_name} must be a list or tuple")
    if not all(isinstance(value, int) for value in values):
        raise TypeError(f"{field_name} must contain only integers")
    return values


def get_multimodal_embedding_lengths(
        request: LlmRequest) -> Optional[Sequence[int]]:
    """Read output rows from the request's common item metadata."""
    item_metadata = get_multimodal_item_metadata(request.py_multimodal_data)
    multimodal_embedding_lengths = (item_metadata.output_embedding_lengths
                                    if item_metadata is not None else None)
    # Output rows are Python-side metadata, not a nanobind request field.
    multimodal_embedding_lengths = _validate_optional_int_sequence(
        multimodal_embedding_lengths, "output_embedding_lengths")
    if multimodal_embedding_lengths is None:
        return None

    if any(length < 0 for length in multimodal_embedding_lengths):
        raise ValueError("output_embedding_lengths must be non-negative")
    multimodal_lengths = request.multimodal_lengths
    if multimodal_lengths is not None:
        if len(multimodal_embedding_lengths) != len(multimodal_lengths):
            raise ValueError("output_embedding_lengths length must match "
                             "multimodal_lengths")
        for item_idx, (embedding_length, prompt_length) in enumerate(
                zip(multimodal_embedding_lengths, multimodal_lengths)):
            if embedding_length > prompt_length:
                raise ValueError(
                    f"output_embedding_lengths[{item_idx}] exceeds "
                    f"multimodal_lengths[{item_idx}]")

    return multimodal_embedding_lengths


def get_multimodal_encoder_token_lengths(
        request: LlmRequest) -> Optional[Sequence[int]]:
    """Return per-item physical encoder attention-token costs.

    Validate item metadata and check output rows against the request's
    prompt spans.
    """
    item_metadata = get_multimodal_item_metadata(request.py_multimodal_data)
    if item_metadata is None:
        return None
    item_metadata.validate()
    if item_metadata.encoder_token_lengths is None:
        return None
    if get_multimodal_embedding_lengths(request) is None:
        raise ValueError("Multimodal encoder item scheduling requires "
                         "output_embedding_lengths")
    return item_metadata.encoder_token_lengths


def format_multimodal_encoder_output_budget_error(
    required_bytes: int,
    budget_bytes: int,
    effective_encoder_max_num_tokens: int,
    *,
    request_id: Optional[int] = None,
    whole_request_output_resident: bool = False,
) -> str:
    """Format guidance for a request that exceeds the MM output budget."""
    request_label = ("Multimodal request" if request_id is None else
                     f"Multimodal request {request_id}")
    chunking_hint = (
        "; or enable chunked prefill so that only the items of the current "
        "prompt window must be resident"
        if whole_request_output_resident else "")
    return (
        f"{request_label} needs {required_bytes} bytes of resident encoder "
        f"output but the encoder output budget is only {budget_bytes} bytes; "
        "effective encoder_max_num_tokens is "
        f"{effective_encoder_max_num_tokens} (it falls back to max_num_tokens "
        "when unset); raise encoder_max_num_tokens to serve inputs of this size"
        f"{chunking_hint}")


def _shared_attachment_memo(
        mm_data: Optional[Dict[str, Any]]) -> Dict[int, torch.Tensor]:
    """Return a deepcopy memo that shares attached embedding tensors.

    Prefill only reads the attachment, so the sequences of an n>1 request can
    share it instead of each holding a copy.
    """
    embedding = (mm_data.get("multimodal_embedding") if isinstance(
        mm_data, dict) else None)
    tensors = embedding if isinstance(embedding, (list, tuple)) else [embedding]
    return {
        id(tensor): tensor
        for tensor in tensors if isinstance(tensor, torch.Tensor)
    }


def get_mm_max_resident_embeddings(
        request: LlmRequest, embedding_lengths: List[int],
        context_chunk_unit_size: Optional[int]) -> int:
    """Return the most encoder output rows that prefill needs resident at once.

    Without context chunking, or without `multimodal_embed_mask_cumsum` to
    place item rows in the prompt, prefill uses every item at once. Otherwise
    prefill holds only the items of its current chunk and releases each item
    after consuming it. A chunk can end at any multiple of
    `context_chunk_unit_size`, so the items that share one unit of the prompt
    are the ones that must be resident together.
    """
    mm_data = request.py_multimodal_data
    cumsum = (mm_data.get("multimodal_embed_mask_cumsum") if isinstance(
        mm_data, dict) else None)
    if context_chunk_unit_size is None or cumsum is None:
        return sum(embedding_lengths)
    first_rows, last_rows, lengths = [], [], []
    row_end = 0
    for length in embedding_lengths:
        if length > 0:
            first_rows.append(row_end + 1)
            last_rows.append(row_end + length)
            lengths.append(length)
        row_end += length
    # The prompt position of a row is the first position whose cumsum reaches it.
    positions = torch.searchsorted(
        cumsum, torch.tensor(first_rows + last_rows,
                             dtype=cumsum.dtype)).tolist()
    unit_ranges = [(first // context_chunk_unit_size,
                    last // context_chunk_unit_size) for first, last in zip(
                        positions[:len(lengths)], positions[len(lengths):])]
    # A unit shared by several items is the last unit of the first of them.
    return max((sum(length
                    for (first, last), length in zip(unit_ranges, lengths)
                    if first <= unit <= last) for _, unit in unit_ranges),
               default=0)


def needs_multimodal_item_encoding(mm_data: Optional[dict]) -> bool:
    """Whether a request's multimodal data has raw inputs for the encoder.

    Data that carries the full embedding needs no encoder work.
    """
    has_raw_payload = isinstance(mm_data, dict) and any(
        isinstance(mm_data.get(modality), dict)
        for modality in ("image", "video", "audio"))
    has_full_embedding = (isinstance(mm_data, dict)
                          and mm_data.get("multimodal_embedding") is not None)
    return has_raw_payload and not has_full_embedding


def initialize_multimodal_encoder_request(
        request: LlmRequest,
        max_num_tokens: int,
        *,
        max_output_bytes: Optional[int] = None,
        bytes_per_encoder_embedding: int = 0,
        context_chunk_unit_size: Optional[int] = None) -> None:
    """Initialize immutable request kind and mutable per-item encoder state.

    Raises `ValueError` (failing only this request) when raw encoder inputs
    have missing or empty item metadata, an atomic item is larger than the
    effective encoder token budget, the items' embedding rows do not match
    the prompt's embedding slots, or — when the encoder-output budget is
    supplied — the outputs that must be resident at once could never fit
    (see `get_mm_max_resident_embeddings`), or attached precomputed
    embeddings do not fill exactly the prompt's embedding slots, which
    prefill slices them by.
    """
    mm_data = request.py_multimodal_data
    has_full_embedding = (isinstance(mm_data, dict)
                          and mm_data.get("multimodal_embedding") is not None)
    needs_item_encoding = needs_multimodal_item_encoding(mm_data)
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

    if has_full_embedding:
        assert isinstance(mm_data, dict)
        cumsum = mm_data.get("multimodal_embed_mask_cumsum")
        embedding = mm_data["multimodal_embedding"]
        tensors = (embedding if isinstance(embedding,
                                           (list, tuple)) else [embedding])
        if cumsum is not None and all(
                isinstance(tensor, torch.Tensor) for tensor in tensors):
            rows = sum(tensor.shape[0] for tensor in tensors)
            slots = int(cumsum[-1]) if len(cumsum) else 0
            if rows != slots:
                raise ValueError(
                    f"Attached multimodal embeddings have {rows} rows but the "
                    f"prompt has {slots} multimodal embedding slots")

    request.py_mm_encoder_state = None
    if token_lengths is not None:
        embedding_lengths = get_multimodal_embedding_lengths(request)
        if embedding_lengths is None:
            raise ValueError("Multimodal item scheduling requires "
                             "output_embedding_lengths")
        # Prefill slices the cached item outputs by the prompt's embedding
        # slots, so the items must declare exactly one row per slot.
        embed_mask_cumsum = mm_data.get("multimodal_embed_mask_cumsum")
        if embed_mask_cumsum is not None:
            num_embedding_slots = int(embed_mask_cumsum[-1])
            if sum(embedding_lengths) != num_embedding_slots:
                raise ValueError(
                    f"Multimodal items declare {sum(embedding_lengths)} "
                    "embedding rows but the prompt has "
                    f"{num_embedding_slots} embedding slots")
        if (max_output_bytes is not None and bytes_per_encoder_embedding > 0):
            resident_bytes = get_mm_max_resident_embeddings(
                request, embedding_lengths,
                context_chunk_unit_size) * bytes_per_encoder_embedding
            if resident_bytes > max_output_bytes:
                raise ValueError(
                    format_multimodal_encoder_output_budget_error(
                        resident_bytes,
                        max_output_bytes,
                        max_num_tokens,
                        request_id=request.py_request_id,
                        whole_request_output_resident=(context_chunk_unit_size
                                                       is None),
                    ))
        request.py_mm_encoder_state = MultimodalEncoderRequestState(
            item_metadata=get_multimodal_item_metadata(mm_data),
            item_ready=[False] * len(embedding_lengths))


def get_mm_context_chunk_start(request: LlmRequest) -> int:
    """Return confirmed prefill progress, including actually reused KV tokens."""
    return request.context_current_position


def get_mm_items_for_chunk(request: LlmRequest, chunk_start: int,
                           chunk_end: int) -> List[int]:
    """Return the MM items whose encoder rows a prompt range uses, in prompt order.

    Without `multimodal_embed_mask_cumsum` the prompt rows of an item are
    unknown, so every item is returned.
    """
    state = request.py_mm_encoder_state
    if state is None or chunk_start >= chunk_end:
        return []
    mm_data = request.py_multimodal_data
    cumsum = (mm_data.get("multimodal_embed_mask_cumsum") if isinstance(
        mm_data, dict) else None)
    if cumsum is None:
        return list(range(state.num_items))
    num_positions = len(cumsum)
    chunk_start = min(chunk_start, num_positions)
    chunk_end = min(chunk_end, num_positions)
    row_begin = int(cumsum[chunk_start - 1]) if chunk_start > 0 else 0
    row_end = int(cumsum[chunk_end - 1]) if chunk_end > 0 else 0
    if row_begin >= row_end:
        return []
    item_indices = []
    item_end = 0
    for item_idx, length in enumerate(state.embedding_lengths):
        item_begin, item_end = item_end, item_end + length
        if item_begin >= row_end:
            break
        if item_end > row_begin:
            item_indices.append(item_idx)
    return item_indices


def get_mm_pending_items(
        request: LlmRequest,
        context_chunk_unit_size: Optional[int] = None) -> List[int]:
    """Return unready items during local prefill and an empty list otherwise.

    The search starts at the confirmed prefill position, including reused KV
    tokens. Estimated reuse cannot skip encoder work.

    Args:
        request: The request whose encoder items are checked.
        context_chunk_unit_size: With None, search the remaining prompt.
            Otherwise use the current chunk size, falling back to one unit
            when that size is zero after a chunk completes.
    """
    state = request.py_mm_encoder_state
    if state is None or not request.is_context_init_state:
        return []
    begin = get_mm_context_chunk_start(request)
    if context_chunk_unit_size is None:
        end = request.prompt_len
    else:
        # A completed chunk resets its size before the next scheduling pass.
        end = begin + (request.context_chunk_size or context_chunk_unit_size)
    return [
        item_idx for item_idx in get_mm_items_for_chunk(request, begin, end)
        if not state.item_ready[item_idx]
    ]


def is_mm_context_chunk_ready(request: LlmRequest,
                              begin: Optional[int] = None) -> bool:
    """Return whether the MM outputs the next context chunk uses are ready.

    The chunk starts at `begin`, or at the request's confirmed KV position.
    """
    state = request.py_mm_encoder_state
    if state is None:
        return True
    if begin is None:
        begin = get_mm_context_chunk_start(request)
    return all(state.item_ready[item_idx]
               for item_idx in get_mm_items_for_chunk(
                   request, begin, begin + request.context_chunk_size))


def release_consumed_mm_items(
        request: LlmRequest, encoder_cache: Optional["TensorLRUCache"]) -> None:
    """Release the cache entries of items behind confirmed prefill progress."""
    state = request.py_mm_encoder_state
    if state is None:
        return
    unconsumed_items = set(
        get_mm_items_for_chunk(request, request.context_current_position,
                               request.prompt_len))
    for item_idx, cache_key in enumerate(state.item_cache_keys):
        if cache_key is None or item_idx in unconsumed_items:
            continue
        if encoder_cache is None:
            raise RuntimeError("MM request state requires an encoder cache")
        encoder_cache.release(state.clear_item_cache_key(item_idx))


def is_multimodal_encoder_ready(request: LlmRequest) -> bool:
    """Return whether all items needed for the current local prefill are ready.

    Requests outside local prefill or without encoder item state report ready.
    """
    return not get_mm_pending_items(request)


# From this prompt length on, one reduction over the received ids costs less than the full admission scan.
_PROMPT_BOUND_MIN_IDS = 128 * 1024  # 128K


def _restore_trimmed_prompt(tail_tokens, trimmed_prefix: int) -> np.ndarray:
    """Full-length prompt ids from a sent tail and the number of ids left out before it."""
    tail = np.asarray(tail_tokens, dtype=np.int32)
    # A zeroed allocation can use untouched pages; only the tail is written.
    tokens = np.zeros(trimmed_prefix + tail.size, dtype=np.int32)
    tokens[trimmed_prefix:] = tail
    return tokens


def _normalize_embedding_bias(embedding_bias: torch.Tensor | None,
                              vocab_size: int | None) -> EmbeddingBias | None:
    if embedding_bias is None:
        return None

    embedding_bias = embedding_bias.squeeze()
    if embedding_bias.ndim != 1:
        raise ValueError("Embedding bias tensors must be 1-dimensional.")
    embedding_bias_list = embedding_bias.tolist()

    if vocab_size is not None and len(embedding_bias_list) != vocab_size:
        raise ValueError(
            f"Length of embedding bias tensor must match vocabulary size ({vocab_size})."
        )

    return tuple([(idx, val) for idx, val in enumerate(embedding_bias_list)
                  if val != 0])


def _check_mm_identity(req: LlmRequest, prompt_len: int) -> None:
    """Validate the supplied media identity and its placement in the decoder prompt."""
    hashes = req.multimodal_hashes
    params = req.py_disaggregated_params
    layout = params.multimodal_input_layout if params is not None else None
    # The KV key reads the spans the request binds. A request without spans is
    # checked against the handoff layout.
    source = req if req.multimodal_positions is not None or layout is None else layout
    bound = _mm_token_layout(source)
    positions, lengths, offsets, starts, sizes = (getattr(
        bound, name) for name in _MM_TOKEN_LAYOUT_FIELDS)
    if params is not None:
        conflict = _conflicting_mm_field(req, params, _MM_SPAN_FIELDS)
        if params.multimodal_hashes is not None and hashes is not None and params.multimodal_hashes != hashes:
            conflict = "multimodal_hashes"
        elif layout is not None and conflict is None:
            conflict = (_conflicting_mm_field(bound, layout) or
                        _conflicting_mm_field(params, layout, _MM_SPAN_FIELDS))
        if conflict:
            raise ValueError(
                f"Multimodal handoff differs from the bound identity: {conflict}"
            )

    if positions is not None and lengths is not None:
        _validate_multimodal_positions_and_lengths(
            positions, lengths,
            len(hashes) if hashes else len(positions), "multimodal items")
        # Run fields come all together or not at all, as the KV key needs.
        _validate_multimodal_runs(len(positions), lengths, offsets, starts,
                                  sizes, "multimodal items")
    _validate_multimodal_run_order(positions, offsets, starts, sizes,
                                   prompt_len)
    if starts is None or sizes is None:
        return

    data = req.py_multimodal_data or {}
    cumsum = data.get("multimodal_embed_mask_cumsum")
    if cumsum is not None:
        slots = np.zeros(prompt_len, dtype=bool)
        for start, size in zip(starts, sizes):
            slots[start:start + size] = True
        specials = data.get("special_token_offsets")
        if specials is not None and len(specials):
            slots[np.flatnonzero(slots)[specials]] = False
        if not np.array_equal(cumsum, slots.cumsum()):
            raise ValueError(
                "Multimodal token runs do not cover the prompt embedding slots")


def executor_request_to_llm_request(
    req_id: int,
    executor_request: ExecutorRequest | tllm_executor.Request,
    child_req_ids: List[int],
    exclude_last_generation_logits: bool,
    input_token_ids: list[int] | np.ndarray | None = None,
    position_ids: list[int] | np.ndarray | None = None,
    track_unique_tokens: bool = True,
    locality_domain_id: Optional[int] = None,
    *,
    vocab_size: int | None = None,
) -> LlmRequest:
    envelope = ExecutorRequest.adapt(executor_request)
    inputs = envelope.inputs
    executor_request = envelope.request
    sampling_config = executor_request.sampling_config

    # The int32 array skips a Python int per prompt token.
    input_tokens = (input_token_ids if input_token_ids is not None else
                    executor_request.get_input_token_ids_array())
    # A frontend may have sent only the prompt tail (llmapi/engine_client/prompt_tail.py); the
    # ids delivered to an attention-DP owner rank are that same tail.
    trimmed_prefix = inputs.prompt_trimmed_prefix
    prompt_token_bound = None
    if trimmed_prefix:
        if position_ids is not None:
            raise ValueError(
                "A request with a left-out prompt prefix cannot take split "
                "input_token_ids")
        received = np.asarray(input_tokens, dtype=np.int32)
        if received.size and (trimmed_prefix + received.size
                              >= _PROMPT_BOUND_MIN_IDS):
            # The largest id read as unsigned, so a negative id is out of range.
            prompt_token_bound = int(received.view(np.uint32).max())
        input_tokens = _restore_trimmed_prompt(received, trimmed_prefix)
    if position_ids is None:
        position_ids = executor_request.position_ids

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
    py_multimodal_data = inputs.multimodal_data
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
    if inputs.scheduling_params is not None:
        agent_hierarchy = inputs.scheduling_params.agent_hierarchy

    # Audio encoder-decoder models (e.g. Whisper) carry the encoder input as a
    # feature tensor, not encoder token ids. Python owns the payload; native
    # encoder input/output lengths drive admission and post-encoder cross-KV
    # sizing.
    encoder_input_features = executor_request.encoder_input_features
    encoder_output_len = executor_request.encoder_output_length
    py_mm_data = py_multimodal_data or {}
    audio_mm_data = py_mm_data.get("audio") or {}
    if isinstance(audio_mm_data, dict):
        # Only enc-dec input processors emit encoder_input_features (decoder-only
        # audio models use the generic HF input_features), so its presence is a
        # safe routing signal.
        mm_encoder_input_features = audio_mm_data.get("encoder_input_features")
        if mm_encoder_input_features is not None:
            if encoder_input_features is not None:
                raise ValueError(
                    "Specify encoder_input_features either directly or in "
                    "multimodal_data['audio'], not both.")
            if "encoder_output_len" not in audio_mm_data:
                raise ValueError(
                    "multimodal_data['audio'] carries encoder_input_features "
                    "without encoder_output_len; encoder-decoder input "
                    "processors must emit both (the post-encoder length "
                    "sizes the cross-KV cache).")
            mm_encoder_output_len = int(audio_mm_data["encoder_output_len"])
            if (encoder_output_len is not None
                    and encoder_output_len != mm_encoder_output_len):
                raise ValueError(
                    "encoder_output_length conflicts with "
                    "multimodal_data['audio']['encoder_output_len'].")
            encoder_input_features = mm_encoder_input_features
            encoder_output_len = mm_encoder_output_len

    # NB: Because this is called from PyExecutor._fetch_and_activate_new_requests, which does
    #     not provide per-request error handling, validation errors are deferred until
    #     raise_if_validation_failed() is called.
    embedding_bias = inputs.sparse_embedding_bias
    validation_error = None
    try:
        if embedding_bias is None:
            embedding_bias = _normalize_embedding_bias(
                executor_request.embedding_bias, vocab_size)
    except Exception as e:
        validation_error = e

    llm_request = LlmRequest(
        request_id=req_id,
        max_new_tokens=executor_request.max_tokens,
        input_tokens=input_tokens,
        sampling_config=sampling_config,
        is_streaming=executor_request.streaming,
        end_id=executor_request.end_id,
        embedding_bias=embedding_bias,
        stop_words_list=stop_words_list,
        position_ids=position_ids,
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
        py_lora_path=inputs.lora_path,
        py_lora_ckpt_source=inputs.lora_ckpt_source,
        return_log_probs=executor_request.output_config.return_log_probs,
        num_logprobs=inputs.num_logprobs,
        return_context_logits=executor_request.output_config.
        return_context_logits,
        context_logits_explicit=inputs.context_logits_explicit,
        prompt_logprobs=inputs.prompt_logprobs,
        prompt_logprobs_simple_format=inputs.prompt_logprobs_simple_format,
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
        py_logits_post_processors=inputs.logits_post_processors,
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
        track_unique_tokens=track_unique_tokens,
        arrival_time=inputs.arrival_time,
        py_multimodal_data=py_multimodal_data,
        kv_cache_retention_config=executor_request.kv_cache_retention_config,
        agent_hierarchy=agent_hierarchy,
        logprobs_mode=inputs.logprobs_mode,
        logprobs_simple_format=inputs.logprobs_simple_format,
        return_routed_experts=inputs.return_routed_experts,
        watermarking=inputs.watermarking,
        locality_domain_id=locality_domain_id,
        _validation_error=validation_error,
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

    llm_request.py_original_end_id = inputs.original_end_id
    llm_request.py_disaggregated_params = inputs.disaggregated_params
    llm_request.py_conversation_params = inputs.conversation_params
    # Published by the attention-DP router before this conversion, if at all.
    llm_request.py_uncached_prefill_tokens = inputs.uncached_prefill_tokens
    llm_request.py_kv_hints = inputs.kv_hints
    llm_request.py_prompt_embeds = inputs.prompt_embeds
    llm_request.py_prompt_token_bound = prompt_token_bound
    if child_req_ids:
        for child_id in child_req_ids:
            llm_request.create_child_request(child_id)

    return llm_request


def rewind_context_after_cache_drop(request: LlmRequest,
                                    tokens_per_block: int) -> None:
    """Reset context progress after callers release the request's KV caches."""
    # The setter requires prepopulated < promptLen. A Helix CP rank that holds
    # none of the prompt has promptLen 0, so there is nothing to reset.
    if request.prompt_len > 0:
        request.set_prepopulated_prompt_len(0, tokens_per_block)
    # Clearing prepopulation does not rewind the native context cursor.
    request.context_current_position = 0
    request.context_chunk_size = request.prompt_len
    request.estimated_reusable_tokens = 0
    request.py_ctx_pre_resize_cap = None
    request.py_draft_ctx_pre_resize_cap = None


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


def get_effective_draft_token_length(request: LlmRequest,
                                     actual_draft_len: Optional[int] = None
                                     ) -> int:
    """Get the pre-padding draft token count for a request, clamped to its buffer.

    Drafter-fed flows may pad ``py_draft_tokens`` to the static max for CUDA
    graphs and record the real proposal count in
    ``py_draft_tokens_effective_len``. Clamping to ``actual_draft_len`` guards
    against a stale count when the draft buffer was cleared.

    Args:
        request: The LlmRequest to inspect.
        actual_draft_len: Optional precomputed ``get_draft_token_length(request)``.

    Returns:
        The effective draft token count for this step.
    """
    draft_len = (get_draft_token_length(request)
                 if actual_draft_len is None else actual_draft_len)
    effective_len = request.py_draft_tokens_effective_len
    return (min(effective_len, draft_len)
            if effective_len is not None else draft_len)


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


# The request fields generation_progress reads, fetched together.
_GENERATION_PROGRESS_FIELDS = operator.attrgetter(
    "is_attention_dp_dummy", "is_cuda_graph_dummy",
    "py_num_accepted_draft_tokens", "py_max_new_tokens", "py_orig_prompt_len",
    "max_beam_num_tokens")


def generation_progress(requests: List[LlmRequest], start: int,
                        stop: int) -> tuple[int, int, int]:
    """Progress of the generation requests ``requests[start:stop]``.

    Returns their unused max-new-token budget, the number of real requests
    (the padding dummies left out) and the tokens they accept per
    step (one plus the draft tokens accepted at their last step), each summed.
    The budget remaining uses confirmed host token lengths, with the same
    prompt boundary as the sampler's max-token stop condition. In overlap
    execution this does not include an in-flight step not yet consumed on host.
    """
    remaining = 0
    count = 0
    accepted_tokens = 0
    for dp_dummy, graph_dummy, drafts, max_new, prompt_len, num_tokens in map(
            _GENERATION_PROGRESS_FIELDS, requests[start:stop]):
        if dp_dummy or graph_dummy:
            continue
        accepted = 1 + drafts
        left = max_new - (num_tokens - prompt_len)
        if left > 0:
            remaining += left
        accepted_tokens += accepted
        count += 1
    return remaining, count, accepted_tokens
