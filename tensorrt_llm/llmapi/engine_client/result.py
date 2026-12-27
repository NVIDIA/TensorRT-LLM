# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import dataclasses
import json
import math
import os
import threading
import time
import traceback
import weakref
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Literal,
                    NamedTuple, Optional, Union)
from weakref import WeakMethod

import torch

from tensorrt_llm.llmapi import tracing

from ..._utils import nvtx_range_debug
from ...bindings import executor as tllm
from ...disaggregated_params import DisaggregatedParams
from ...executor.logprobs import (Logprob, LogProbsResult, SimpleTokenLogprobs,
                                  TokenLogprobs, compute_prompt_logprobs,
                                  prompt_logprobs_from_reduced,
                                  reduce_prompt_logprobs)
from ...executor.utils import (EngineDeadError, ErrorResponse, ResponseWrapper,
                               _build_perf_metrics_dict, get_metrics_dict,
                               has_event_loop, is_llm_response,
                               is_wrapped_result)
from ...logger import logger
from ...metrics import MetricNames, RequestEventTiming
from ...metrics.perf import (FINISH_REASON_LABEL, PerfMetricsCollector,
                             PerfMetricsRecord)
from ...metrics.perf_utils import \
    process_req_perf_metrics as _process_req_perf_metrics
from ...sampling_params import LogprobParams, SamplingParams
from ...tokenizer import TransformersTokenizer
from ..tracer import global_tracer
from ..utils import AsyncQueue, print_traceback_on_error
from .postprocessor_hook import (PostProcessorHook, apply_post_processor_hook,
                                 end_post_processor_hook)

# Re-export the shared logprob types from the result module.
_REEXPORTS = (
    LogProbsResult,
    compute_prompt_logprobs,
    prompt_logprobs_from_reduced,
    reduce_prompt_logprobs,
    get_metrics_dict,
)

if TYPE_CHECKING:
    from ...executor.request import GenerationRequest, PostprocParams
    from ...executor.utils import RawResponse
    from .executor import GenerationExecutor
    from .postproc_worker import PostprocWorker

__all__ = [
    "CompletionOutput",
    "GenerationResultBase",
    "DetokenizedGenerationResultBase",
    "GenerationResult",
    "IterationResult",
]


class _SpecDecCounters(NamedTuple):
    """Speculative-decoding counters reported by the request behind one sequence.

    Field names match the executor response so a formatter can read either.
    """
    per_pos_drafted: Optional[List[int]] = None
    per_pos_accepted: Optional[List[int]] = None
    spec_dec_totals: Optional[tuple[int, int]] = None


@dataclass(slots=True)
class CompletionOutput:
    """The output data of one completion output of a request.

    Args:
        index (int): The index of the output in the request.
        text (str): The generated output text. Defaults to "".
        token_ids (List[int], optional): The token ids of the generated output text. Defaults to [].
        cumulative_logprob (float, optional): The cumulative log probability of the generated output text. Defaults to None.
        logprobs (TokenLogprobs | SimpleTokenLogprobs, optional): The log probabilities of the top probability words at each position if the logprobs are requested. Defaults to None.
        prompt_logprobs (TokenLogprobs | SimpleTokenLogprobs, optional): The log probabilities per prompt token. Defaults to None.
        finish_reason (Literal['stop', 'length', 'timeout', 'cancelled'], optional): The reason why the sequence is finished. Defaults to None.
        stop_reason (int, str, optional): The stop string or token id that caused the completion to stop, None if the completion finished for some other reason. Defaults to None.
        generation_logits (torch.Tensor, optional): The logits on the generated output token ids. Defaults to None.
        additional_context_outputs (Dict[str, torch.Tensor], optional): The additional context outputs. Defaults to None.
        additional_generation_outputs (Dict[str, torch.Tensor], optional): The additional generation outputs. Defaults to None.
        disaggregated_params (tensorrt_llm.disaggregated_params.DisaggregatedParams, optional): Parameters needed for disaggregated serving. Includes the type of request, the first generated tokens, the context request id and the any additional state needing to be transferred from context and generation instances. Defaults to None.
        request_perf_metrics (tensorrt_llm.bindings.executor.RequestPerfMetrics, optional): Performance metrics for the request. Defaults to None.

    Attributes:
        length (int): The number of generated tokens.
        token_ids_diff (List[int]): Newly generated token ids.
        logprobs_diff (TokenLogprobs | SimpleTokenLogprobs): Logprobs of newly generated tokens.
        text_diff (str): Newly generated tokens.
        routed_experts (Optional[torch.Tensor]): Per-token pre-EPLB logical top-k MoE expert ids (Router Replay / R3), or None when not requested.
        postprocess_result (Any): What the post-processor returned for this output when post-processing ran in a postproc worker; None otherwise.
    """
    index: int
    text: str = ""
    token_ids: Optional[List[int]] = field(default_factory=list)
    cumulative_logprob: Optional[float] = None
    logprobs: Optional[TokenLogprobs
                       | SimpleTokenLogprobs] = field(default_factory=list)
    prompt_logprobs: Optional[TokenLogprobs
                              | SimpleTokenLogprobs] = field(
                                  default_factory=list)
    finish_reason: Optional[Literal['stop', 'length', 'timeout',
                                    'cancelled']] = None
    stop_reason: Optional[Union[int, str]] = None
    generation_logits: Optional[torch.Tensor] = None
    additional_context_outputs: Optional[Dict[str, torch.Tensor]] = None
    additional_generation_outputs: Optional[Dict[str, torch.Tensor]] = None
    disaggregated_params: Optional[DisaggregatedParams] = None
    request_perf_metrics: Optional[tllm.RequestPerfMetrics] = None

    # hidden fields for tracking the diffs
    _last_text_len: int = field(default=0, init=False, repr=False)
    _last_token_ids_len: int = field(default=0, init=False, repr=False)
    _last_logprobs_len: int = field(default=0, init=False, repr=False)
    _incremental_states: Optional[dict] = field(default=None,
                                                init=False,
                                                repr=False)
    _wire_prompt_len: int = field(default=0, init=False, repr=False)
    _wire_prompt_text: Optional[str] = field(default=None,
                                             init=False,
                                             repr=False)
    _text_append_only: bool = field(default=True, init=False, repr=False)
    # Streamed text held back because it may be the start of a stop string.
    _held_text: str = field(default="", init=False, repr=False)
    # the result of result_handler passed to postprocess workers
    _postprocess_result: Any = None
    # this sequence's own spec-decode counters; see _handle_sequence
    _spec_dec_counters: Optional[_SpecDecCounters] = field(default=None,
                                                           init=False,
                                                           repr=False)

    def __getstate__(self) -> dict:
        # _incremental_states holds a tokenizers.DecodeStream (a Rust object,
        # not picklable) used for process-local incremental detokenization.
        # Receivers never need it, so drop it when this output crosses a
        # process boundary — e.g. a PostprocWorker streaming a raw
        # CompletionOutput (no postproc_params) back over IPC.
        # Built explicitly from __slots__ (walking the MRO) rather than via
        # object.__getstate__, which does not exist on Python 3.10.
        state = {
            name: getattr(self, name)
            for klass in type(self).__mro__
            for name in getattr(klass, "__slots__", ()) if hasattr(self, name)
        }
        state["_incremental_states"] = None
        state.pop("_text_append_only", None)
        state.pop("_held_text", None)
        if (self._wire_prompt_len, self._wire_prompt_text) == (0, None):
            state.pop("_wire_prompt_len", None)
            state.pop("_wire_prompt_text", None)
        return state

    def __setstate__(self, state: dict) -> None:
        state.setdefault("_wire_prompt_len", 0)
        state.setdefault("_wire_prompt_text", None)
        state.setdefault("_text_append_only", True)
        state.setdefault("_held_text", "")
        for name, value in state.items():
            object.__setattr__(self, name, value)

    @property
    def length(self) -> int:
        return max(0, len(self.token_ids) - self._wire_prompt_len)

    @property
    def routed_experts(self) -> Optional[torch.Tensor]:
        """Per-token pre-EPLB logical top-k MoE expert ids (Router Replay / R3).

        Shape ``[seq_len - 1, num_moe_layers, top_k]`` when requested via
        ``SamplingParams.return_routed_experts`` (with the engine-level
        ``enable_return_routed_experts``); ``None`` otherwise. Surfaced from
        ``additional_generation_outputs["routed_experts"]``.
        """
        outs = self.additional_generation_outputs
        if not outs or "routed_experts" not in outs:
            return None
        val = outs["routed_experts"]
        if isinstance(val, (list, tuple)):
            if not val:
                return None
            return val[0] if len(val) == 1 else torch.cat(list(val), dim=0)
        return val

    @property
    def text_diff(self) -> str:
        return self.text[self._last_text_len:]

    @property
    def token_ids_diff(self) -> List[int]:
        return self.token_ids[self._last_token_ids_len:]

    @property
    def logprobs_diff(self) -> TokenLogprobs | SimpleTokenLogprobs:
        return self.logprobs[self._last_logprobs_len:]

    @property
    def postprocess_result(self) -> Any:
        """The post-processor's return value stored by a postproc worker.

        None when post-processing did not run in a postproc worker.
        """
        return self._postprocess_result


def _apply_completion_delta(
    target: CompletionOutput,
    delta: "PostprocWorker.CompletionDelta",
) -> CompletionOutput:
    target.index = delta.index
    target.text += delta.text_delta
    target.token_ids.extend(delta.token_ids_delta)
    if delta.logprobs_delta:
        if target.logprobs is None:
            target.logprobs = list(delta.logprobs_delta)
        else:
            target.logprobs.extend(delta.logprobs_delta)
    target._last_text_len = delta.last_text_len
    target._last_token_ids_len = delta.last_token_ids_len
    target._last_logprobs_len = delta.last_logprobs_len
    target.cumulative_logprob = delta.cumulative_logprob
    target.prompt_logprobs = delta.prompt_logprobs
    target.finish_reason = delta.finish_reason
    target.stop_reason = delta.stop_reason
    target.generation_logits = delta.generation_logits
    target.additional_context_outputs = delta.additional_context_outputs
    target.additional_generation_outputs = delta.additional_generation_outputs
    target.disaggregated_params = delta.disaggregated_params
    target.request_perf_metrics = delta.request_perf_metrics
    target._wire_prompt_len = delta.wire_prompt_len
    target._wire_prompt_text = delta.wire_prompt_text
    target._spec_dec_counters = delta.spec_dec_counters
    return target


class GenerationResultBase:
    """This holds the core logic of the GenerationResult class."""

    _multimodal_hashes: list[list[int]] | None = None

    def __init__(self,
                 id: int,
                 sampling_params: SamplingParams,
                 background_error_handler: Optional[Callable] = None,
                 postproc_params: "Optional[PostprocParams]" = None):
        self.id = id
        self.sampling_params = sampling_params
        self.postproc_params = postproc_params
        self._error_msg: Optional[str] = None
        self._disaggregated_params = None
        self.decoding_iter = 0
        self.cached_tokens = 0
        self.ctx_computed_tokens = 0
        self.ctx_first_begin = -1
        self.ctx_num_chunks = 0
        self.per_pos_drafted = None
        self.per_pos_accepted = None
        # Cumulative (accepted, drafted) draft-token totals attached by the
        # PyTorch executor (LlmResult.spec_dec_totals); backfills
        # RequestPerfMetrics.speculative_decoding in _handle_sequence.
        self.spec_dec_totals = None
        # Average decoded tokens per runtime iteration; set when the first LLM response arrives.
        # None indicates not yet available (e.g., before first step/stream).
        self.avg_decoded_tokens_per_iter: Optional[float] = None
        self._done = False
        # Sticky terminal exception (e.g. EngineDeadError). Once set, the result
        # is permanently failed: result()/aresult()/_exception() re-raise it on
        # every subsequent call instead of looking successful.
        self._terminal_error: Optional[BaseException] = None
        self._prompt_logprob_tail_id: int | None = None
        self._aborted = False
        # Per-output string stop reasons matched during detokenization.
        self._str_stopped_outputs: Dict[int, str] = {}
        self.metrics_dict = {}
        self.candidate_metrics: list[dict] = []
        self.candidate_metric_records: list[PerfMetricsRecord] = []
        self.trace_headers: Optional[dict[str, str]] = None
        # Multi-beam search (including variable-width schedules that widen
        # beyond 1 via beam_width_array, matching C++ checkBeamWidthArray)
        # reports tokens/logprobs cumulatively rather than incrementally.
        beam_width_array = getattr(sampling_params, "beam_width_array", None)
        base_beam_width = (sampling_params.best_of
                           if sampling_params.use_beam_search else 1)
        effective_beam_width = max(
            base_beam_width,
            max(beam_width_array) if beam_width_array else 1,
        )
        self._logprobs_reported_cumulatively = effective_beam_width > 1

        if has_event_loop():
            self.aqueue = AsyncQueue()
            self.queue = self.aqueue.sync_q
        else:
            self.queue = Queue()
            self.aqueue = None

        # In Sampling mode, the Executor runtime will return best_of sequences
        # in total, which the LLM API will select the n-best sequences among
        # them based on their cumulative log probabilities.
        self._outputs: List[CompletionOutput] = [
            CompletionOutput(i) for i in range(self.sampling_params.best_of)
        ]
        self._context_logits: Optional[torch.Tensor] = None
        # Request-level time breakdown (PyTorch backend); not on CompletionOutput to avoid API churn.
        self.time_breakdown_metrics: Optional[Dict] = None

        self._background_error_handler = None
        if background_error_handler is not None:
            if not isinstance(background_error_handler, WeakMethod):
                self._background_error_handler = WeakMethod(
                    background_error_handler)
            else:
                self._background_error_handler = background_error_handler

        # This is used for avoid duplicate transmission the sampling_params for a
        # request. SamplingParams is necessary for creating dummy
        # GenerationResultBase instances on postprocess worker processes.
        self._params_transmitted = False

    def abort(self) -> None:
        """Abort the generation request.

        Base implementation sets the aborted flag. Subclasses with executor
        access (e.g. GenerationResult) override to also cancel on the executor.
        """
        self._aborted = True

    def aborted(self) -> bool:
        """Return whether the generation request is aborted.

        Returns:
            bool: whether the generation request is aborted.
        """
        return self._aborted

    @property
    def outputs(self) -> List[CompletionOutput]:
        sampling_param = self.sampling_params
        if (sampling_param.use_beam_search
                or sampling_param.n == sampling_param.best_of):
            return self._outputs[:sampling_param.n]
        # Pick the top-n outputs, sorted by cumulative log probs.
        sorted_outputs = sorted(
            self._outputs,
            key=lambda x:
            (x.cumulative_logprob
             if x.cumulative_logprob is not None else float('-inf')),
            reverse=True)
        # Reindex the sequence.
        for i, sorted_out in enumerate(sorted_outputs):
            sorted_out.index = i
        return sorted_outputs[:sampling_param.n]

    @property
    def context_logits(self) -> Optional[torch.Tensor]:
        return self._context_logits

    @property
    def disaggregated_params(self) -> Optional[DisaggregatedParams]:
        """Returns the disaggregated params."""
        return self._disaggregated_params

    @property
    def error(self) -> Optional[str]:
        """Return the error message if this result completed with an error."""
        return self._error_msg

    @property
    def finished(self) -> bool:
        """Whether the whole request has finished. A read-only view of ``_done``."""
        return self._done

    def _maybe_fill_spec_dec_perf_metrics(
            self, perf_metrics: "tllm.RequestPerfMetrics") -> None:
        """Backfill RequestPerfMetrics.speculative_decoding in the PyTorch flow.

        Nothing populates that section runtime-side, so it arrives zeroed even
        when drafting ran. The PyTorch executor instead attaches cumulative
        (accepted, drafted) totals to the response (LlmResult.spec_dec_totals,
        stashed on self in _handle_response); fill the section from them.
        No-op when no drafting occurred.
        """
        if not self.spec_dec_totals:
            return
        accepted, drafted = self.spec_dec_totals
        if drafted <= 0:
            return
        spec_dec = tllm.SpeculativeDecodingMetrics()
        spec_dec.total_accepted_draft_tokens = accepted
        spec_dec.total_draft_tokens = drafted
        spec_dec.acceptance_rate = accepted / drafted
        perf_metrics.speculative_decoding = spec_dec

    def _handle_sequence(self,
                         finish_reasons,
                         response_tensors,
                         sequence_index,
                         logprobs_result=None,
                         req_perf_metrics_dict: Optional[dict[str,
                                                              float]] = None,
                         *,
                         output_token_ids=None,
                         request_perf_metrics=None):
        """Handle a single sequence in the response.

        ``output_token_ids`` and ``request_perf_metrics`` are the
        corresponding ``response_tensors`` attributes, pre-read by the caller
        so a per-beam loop does not re-read (and re-convert) them per beam.
        """
        seq_idx = sequence_index
        src_idx = sequence_index if self.sampling_params.use_beam_search else 0
        if output_token_ids is None:
            output_token_ids = response_tensors.output_token_ids
        if request_perf_metrics is None:
            request_perf_metrics = response_tensors.request_perf_metrics

        output = self._outputs[seq_idx]
        output.disaggregated_params = self.disaggregated_params
        str_stopped = self.__dict__.get('_str_stopped_outputs')
        if (not self.sampling_params.use_beam_search and str_stopped
                and id(output) in str_stopped):
            output._last_token_ids_len = len(output.token_ids)
            output._last_logprobs_len = len(output.logprobs)
            output._last_text_len = len(output.text)
            output.finish_reason = 'stop'
            output.stop_reason = str_stopped[id(output)]
            if request_perf_metrics is not None:
                output.request_perf_metrics = request_perf_metrics
                self._maybe_fill_spec_dec_perf_metrics(
                    output.request_perf_metrics)
            sequence_is_finished = (
                finish_reasons and finish_reasons[src_idx]
                != tllm.FinishReason.NOT_FINISHED and finish_reasons[src_idx]
                != tllm.FinishReason.CANCELLED) or self._done
            if sequence_is_finished:
                self.record_stats(output, req_perf_metrics_dict, seq_idx)
            if self._done:
                self.do_tracing(output, req_perf_metrics_dict)
            return
        output._last_token_ids_len = len(output.token_ids)
        output._last_logprobs_len = len(output.logprobs)
        output._spec_dec_counters = _SpecDecCounters()
        decoder_output_prefix = ()
        prompt_prefix = ()
        wire_generated_only = bool(
            getattr(getattr(self, "_generation_request", None),
                    "_wire_generated_only", False))
        # A sequence cancelled before its first token reports no output, so
        # it gets no forced decoder prefix (and no prefix logprob to match).
        cancelled_without_tokens = (finish_reasons and finish_reasons[src_idx]
                                    == tllm.FinishReason.CANCELLED
                                    and not output.token_ids
                                    and not output_token_ids[src_idx])
        if (not cancelled_without_tokens and
            (self.sampling_params.exclude_input_from_output
             or getattr(self, "_streaming", False) or wire_generated_only)):
            decoder_output_prefix = \
                self.sampling_params._decoder_output_token_prefix
        if ((not cancelled_without_tokens
             or not getattr(self, "_streaming", False))
                and not self.sampling_params.exclude_input_from_output
                and wire_generated_only):
            prompt_prefix = getattr(self, "prompt_token_ids", ())
            # When the forced decoder prefix (e.g. BART/mBART BOS) is already
            # the tail of prompt_token_ids, strip it from the echoed prompt so
            # decoder_output_prefix emits it once and keeps it counted in
            # output.length and output.logprobs.
            if (decoder_output_prefix
                    and len(prompt_prefix) >= len(decoder_output_prefix)
                    and tuple(prompt_prefix[-len(decoder_output_prefix):])
                    == tuple(decoder_output_prefix)):
                prompt_prefix = prompt_prefix[:-len(decoder_output_prefix)]
            output._wire_prompt_len = len(prompt_prefix)
        if self._logprobs_reported_cumulatively:
            # Beam search enforces returning all generated tokens
            previous_token_ids = output.token_ids
            output.token_ids = [
                *prompt_prefix,
                *decoder_output_prefix,
                *output_token_ids[src_idx],
            ]
            if prompt_prefix or previous_token_ids:
                common_len = 0
                for prev_id, cur_id in zip(previous_token_ids,
                                           output.token_ids):
                    if prev_id != cur_id:
                        break
                    common_len += 1
                output._last_token_ids_len = min(output._last_token_ids_len,
                                                 common_len)
                output._last_logprobs_len = min(
                    output._last_logprobs_len,
                    max(0, common_len - output._wire_prompt_len))
        else:
            if not output.token_ids:
                output.token_ids.extend(prompt_prefix)
                output.token_ids.extend(decoder_output_prefix)
            output.token_ids.extend(output_token_ids[src_idx])

        # Sampler logprobs belong to the Python result. Native results carry
        # token/lifecycle metadata and can also reach this response handler.
        has_sampler_outputs = not isinstance(response_tensors, tllm.Result)
        if has_sampler_outputs and (cum_log_probs :=
                                    response_tensors.cum_log_probs) is not None:
            output.cumulative_logprob = cum_log_probs[src_idx]

        # prompt logprobs handling
        if logprobs_result and logprobs_result.prompt is not None:
            output.prompt_logprobs = logprobs_result.prompt
        # The last prompt row targets the first generated token, even when
        # a stop sequence later hides it from the visible completion.
        if (seq_idx == 0 and output.prompt_logprobs
                and self._prompt_logprob_tail_id is None):
            idx = output._wire_prompt_len + len(decoder_output_prefix)
            if idx < len(output.token_ids):
                self._prompt_logprob_tail_id = output.token_ids[idx]
        # Generation logprobs are computed by the sampler.
        if has_sampler_outputs and (log_probs :=
                                    response_tensors.log_probs) is not None:
            # handle logprobs directly from response tensors given by sampler
            if decoder_output_prefix and self._logprobs_reported_cumulatively:
                output.logprobs = [
                    *self._get_decoder_output_prefix_logprobs(),
                    *log_probs[src_idx],
                ]
            elif self._logprobs_reported_cumulatively:
                assert output._last_logprobs_len <= len(log_probs[src_idx]), (
                    f"_last_logprobs_len ({output._last_logprobs_len}) > log_probs length ("
                    f"{len(log_probs[src_idx])})")
                output.logprobs = list(log_probs[src_idx])
            else:
                if decoder_output_prefix and not output.logprobs:
                    output.logprobs.extend(
                        self._get_decoder_output_prefix_logprobs())
                output.logprobs += log_probs[src_idx]

            if finish_reasons[src_idx] != tllm.FinishReason.CANCELLED:
                if self._logprobs_reported_cumulatively and len(
                        output.logprobs) > output.length:
                    # LlmResult holds a reference to LogProbStorage, which may be updated by the worker before the result is serialized.
                    # Therefore, we treat extra logprobs/logits as expected and only consume what's needed.
                    output.logprobs = output.logprobs[:output.length]

                is_generation_only = (self.disaggregated_params is not None
                                      and self.disaggregated_params.request_type
                                      == "generation_only")
                if is_generation_only:
                    assert len(output.logprobs) >= output.length - 1, (
                        f"logprobs length: {len(output.logprobs)} < "
                        f"output.length - 1: {output.length - 1}")
                    if len(output.logprobs) < output.length:
                        logger.warning(
                            "Disaggregated serving: the response contains "
                            "%d logprob entries instead of %d because "
                            "logprobs for the first generated token were "
                            "not transferred from the context server. "
                            "Enable logprobs on both the prefill and "
                            "decode servers to receive complete results.",
                            len(output.logprobs), output.length)
                else:
                    assert len(output.logprobs) == output.length, (
                        f"logprobs length: {len(output.logprobs)} != "
                        f"output.length: {output.length}")

        if not isinstance(response_tensors, tllm.Result):
            # With n > 1 each candidate is its own child request with its own
            # counters, while the request-level copies on self are overwritten by
            # every candidate's response. Capture this sequence's here so a choice
            # never reports whichever candidate happened to respond last.
            output._spec_dec_counters = _SpecDecCounters(
                per_pos_drafted=response_tensors.per_pos_drafted,
                per_pos_accepted=response_tensors.per_pos_accepted,
                spec_dec_totals=response_tensors.spec_dec_totals)

            if (generation_logits :=
                    response_tensors.generation_logits) is not None:
                output.generation_logits = generation_logits[
                    src_idx, :output.length]

            if (additional_context_outputs :=
                    response_tensors.additional_context_outputs) is not None:
                output.additional_context_outputs = additional_context_outputs

            if (additional_generation_outputs :=
                    response_tensors.additional_generation_outputs) is not None:
                output.additional_generation_outputs = additional_generation_outputs

            if (time_breakdown_metrics :=
                    response_tensors.time_breakdown_metrics) is not None:
                self.time_breakdown_metrics = time_breakdown_metrics

        # when sampling_params.n > 1 and is cancelled, make sure all the outputs
        # be marked as cancelled.
        if finish_reasons and finish_reasons[
                src_idx] == tllm.FinishReason.CANCELLED:
            output.finish_reason = 'cancelled'

        if request_perf_metrics is not None:
            output.request_perf_metrics = request_perf_metrics
            self._maybe_fill_spec_dec_perf_metrics(output.request_perf_metrics)

        # Check if this specific sequence is finished (not just if the entire request is done)
        # This is important for best_of > n sampling where sequences finish at different times
        sequence_is_finished = (finish_reasons and finish_reasons[src_idx]
                                != tllm.FinishReason.NOT_FINISHED
                                and finish_reasons[src_idx]
                                != tllm.FinishReason.CANCELLED) or self._done

        if sequence_is_finished:
            if finish_reasons[src_idx] == tllm.FinishReason.END_ID:
                output.finish_reason = 'stop'
            elif finish_reasons[src_idx] == tllm.FinishReason.STOP_WORDS:
                output.finish_reason = 'stop'
                prompt_ids = getattr(self, "prompt_token_ids", None)
                min_tokens = self.sampling_params.min_tokens or 0
                for stop_reason, stop_ids in self.sampling_params._get_stop_reasons_and_words(
                ):
                    if not stop_ids:
                        continue
                    if len(stop_ids) == 1 and output.length - 1 < min_tokens:
                        continue
                    trim_len = 0
                    if output.length >= len(stop_ids) and output.token_ids[
                            -len(stop_ids):] == stop_ids:
                        trim_len = len(stop_ids)
                    elif (prompt_ids and 0 < output.length < len(stop_ids)
                          and len(prompt_ids) + output.length >= len(stop_ids)):
                        prompt_part = len(stop_ids) - output.length
                        gen_part = output.length
                        if (list(prompt_ids[-prompt_part:])
                                == stop_ids[:prompt_part]
                                and output.token_ids[-gen_part:]
                                == stop_ids[prompt_part:]):
                            trim_len = gen_part
                    if trim_len:
                        output.stop_reason = stop_reason
                        if not self.sampling_params.include_stop_str_in_output:
                            self._trim_stop_word_outputs(output, trim_len)
                        break
            elif finish_reasons[src_idx] == tllm.FinishReason.LENGTH:
                output.finish_reason = 'length'
            elif finish_reasons[src_idx] == tllm.FinishReason.TIMED_OUT:
                output.finish_reason = 'timeout'
            # For disaggregated serving, finish reason might be NOT_FINISHED which is ok
            elif finish_reasons[
                    src_idx] == tllm.FinishReason.NOT_FINISHED and self.disaggregated_params is not None and self.disaggregated_params.request_type == "context_only":
                output.finish_reason = 'not_finished'
            elif finish_reasons[src_idx] == tllm.FinishReason.CANCELLED:
                pass
            else:
                raise ValueError(
                    f"Unknown finish reason: {finish_reasons[src_idx]}")

        # Record per-candidate metrics as each sequence finishes so that
        # GENERATION_TOKENS and TPOT are captured for every candidate when
        # sampling_params.n > 1.
        if sequence_is_finished:
            self.record_stats(output, req_perf_metrics_dict, seq_idx)

        # Tracing is recorded once when the entire request is done.
        if self._done:
            self.do_tracing(output, req_perf_metrics_dict)

    @staticmethod
    def _trim_stop_word_outputs(output: CompletionOutput,
                                num_stop_ids: int) -> None:
        """Drop the trailing stop-word tokens and their per-token outputs.

        ``logprobs``, ``generation_logits`` and every value of
        ``additional_generation_outputs`` are indexed along their first axis by
        the same positions as ``token_ids``, so trimming only ``token_ids``
        leaves them one entry per stop token too long and breaks every consumer
        that zips them together -- e.g. the OpenAI server's
        ``create_logprobs``, which turns the mismatch into a 400 for the whole
        request. ``additional_context_outputs`` is prompt-aligned and is left
        alone.
        """
        output.token_ids = output.token_ids[:-num_stop_ids]
        if output.logprobs:
            output.logprobs = output.logprobs[:-num_stop_ids]
        if output.generation_logits is not None:
            output.generation_logits = output.generation_logits[:-num_stop_ids]
        if output.additional_generation_outputs:
            # HandleAdditionalOutputs concatenates one [1, beam_width, ...]
            # slice per generated token, so axis 0 is the token axis for every
            # entry regardless of the output's name or beam width.
            output.additional_generation_outputs = {
                name: value[:-num_stop_ids]
                for name, value in output.additional_generation_outputs.items()
            }

    def _get_decoder_output_prefix_logprobs(
            self) -> TokenLogprobs | SimpleTokenLogprobs:
        prefix = self.sampling_params._decoder_output_token_prefix
        if self.sampling_params.logprobs_simple_format:
            return [0.0] * len(prefix)
        return [{token_id: Logprob(logprob=0.0, rank=1)} for token_id in prefix]

    @print_traceback_on_error
    @nvtx_range_debug("handle_response",
                      color="red",
                      category="GenerationResultBase")
    def _handle_response(self,
                         response: Union["PostprocWorker.Output", "RawResponse",
                                         ResponseWrapper, ErrorResponse]):
        """Update outputs, completion state, and handoff metadata from a response.

        Args:
            response: Executor or postprocessing result for this request.
        """
        req_perf_metrics_dict = None
        if isinstance(response, ResponseWrapper):
            req_perf_metrics_dict = response.request_perf_metrics
            logprobs_result = response.logprobs
            response = response._response
        else:
            logprobs_result = None

        if isinstance(response, PostprocWorker.Output):
            self._done = response.is_final
            self.decoding_iter = response.decoding_iter
            self.avg_decoded_tokens_per_iter = (
                response.avg_decoded_tokens_per_iter)
            self.cached_tokens = response.cached_tokens
            self.ctx_computed_tokens = getattr(response, 'ctx_computed_tokens',
                                               0)
            self.ctx_first_begin = getattr(response, 'ctx_first_begin', -1)
            self.ctx_num_chunks = getattr(response, 'ctx_num_chunks', 0)
            target_output = self._outputs[0]
            if isinstance(response.res, PostprocWorker.SequenceOutputs):
                for seq_idx, seq_output in enumerate(response.res.outputs):
                    if isinstance(seq_output, PostprocWorker.CompletionDelta):
                        _apply_completion_delta(self._outputs[seq_idx],
                                                seq_output)
                    else:
                        self._outputs[seq_idx] = seq_output
                active_idx = response.res.active_index
                target_output = (self._outputs[active_idx]
                                 if 0 <= active_idx < len(self._outputs) else
                                 self._outputs[0])
            elif isinstance(response.res, PostprocWorker.CompletionDelta):
                _apply_completion_delta(self._outputs[0], response.res)
                target_output = self._outputs[0]
            elif isinstance(response.res, CompletionOutput):
                seq_output = response.res
                seq_idx = seq_output.index if self.postproc_params is None else 0
                for idx, sibling in enumerate(self._outputs):
                    if idx != seq_idx:
                        sibling._last_token_ids_len = len(sibling.token_ids)
                        sibling._last_logprobs_len = len(sibling.logprobs)
                        sibling._last_text_len = len(sibling.text)
                self._outputs[seq_idx] = seq_output
                target_output = seq_output
            else:
                target_output._postprocess_result = response.res

            if getattr(response, 'context_logits', None) is not None:
                self._context_logits = response.context_logits

            if not isinstance(response.res, PostprocWorker.SequenceOutputs):
                target_output.request_perf_metrics = response.request_perf_metrics
            if not target_output.disaggregated_params:
                disaggregated_params = response.disaggregated_params

                # Generation only response has no disaggregated_params attached
                if not disaggregated_params:
                    disaggregated_params = self.disaggregated_params

                target_output.disaggregated_params = disaggregated_params

            if response.metrics:
                self.metrics_dict.update(response.metrics)
                # The postprocess worker's record carries no prompt, so it cannot
                # count prompt tokens. It reports cached tokens only for a
                # request's finished first candidate, which is where
                # `record_stats` counts the prompt too.
                prompt_token_ids = getattr(self, "prompt_token_ids", None)
                if (MetricNames.PROMPT_CACHE_CACHED_TOKENS in response.metrics
                        and MetricNames.PROMPT_TOKENS not in self.metrics_dict
                        and prompt_token_ids):
                    self.metrics_dict[MetricNames.PROMPT_TOKENS] = len(
                        prompt_token_ids)

            if self._done:
                req_perf_metrics_dict = _build_perf_metrics_dict(
                    response.request_perf_metrics)
                # On the non-streaming path, response.res is not a CompletionOutput, so
                # token_ids/finish_reason must be carried separately and applied here.
                if not isinstance(
                        response.res,
                    (CompletionOutput, PostprocWorker.CompletionDelta,
                     PostprocWorker.SequenceOutputs)):
                    if response.finish_reason is not None:
                        self._outputs[0].finish_reason = response.finish_reason
                    if response.num_generated_tokens is not None:
                        self._outputs[0].token_ids = [
                            -1
                        ] * response.num_generated_tokens  # placeholder for tracing token_ids.length
                self.do_tracing(target_output, req_perf_metrics_dict)

            if response.abort_sent:
                self._aborted = True
            elif response.should_abort and not self._aborted:
                self.abort()

        elif is_llm_response(response):
            if response.has_error():
                self._error_msg = response.error_msg
                self._done = True
                if self._background_error_handler is not None and (
                        handler := self._background_error_handler()):
                    handler(response.error_msg)
                return  # Never fall through to response.result

            response_result = response.result
            if is_wrapped_result(response_result) and isinstance(
                    response_result._result, bytes):
                response_result.deserialize()

            self._done = response_result.is_final
            context_phase_params = response_result.context_phase_params
            self.decoding_iter = response_result.decoding_iter
            self.cached_tokens = getattr(response_result, 'cached_tokens', 0)
            ctx_computed_tokens = getattr(response_result,
                                          'ctx_computed_tokens', 0)
            ctx_first_begin = getattr(response_result, 'ctx_first_begin', -1)
            ctx_num_chunks = getattr(response_result, 'ctx_num_chunks', 0)
            if (ctx_num_chunks > 0 or ctx_computed_tokens > 0
                    or ctx_first_begin >= 0):
                self.ctx_computed_tokens = ctx_computed_tokens
                self.ctx_first_begin = ctx_first_begin
                self.ctx_num_chunks = ctx_num_chunks
            self.per_pos_drafted = getattr(response_result, 'per_pos_drafted',
                                           None)
            self.per_pos_accepted = getattr(response_result, 'per_pos_accepted',
                                            None)
            self.spec_dec_totals = getattr(response_result, 'spec_dec_totals',
                                           None)
            self.avg_decoded_tokens_per_iter = response_result.avg_decoded_tokens_per_iter
            # Expose gen-first ctx usage so the postprocessor
            # (_ctx_usage_from_outputs) can adopt the context-side accounting.
            # ctx_usage only exists on the Python LlmResult wrapper; the raw C++
            # bindings.executor.Result (non-disagg / benchmark path) does not
            # have it, so fall back to None as with cached_tokens above.
            ctx_usage = getattr(response_result, 'ctx_usage', None)
            if ctx_usage is not None:
                self._disaggregated_params = dataclasses.replace(
                    self._disaggregated_params or DisaggregatedParams(),
                    ctx_usage=ctx_usage,
                )
            if isinstance(context_phase_params, DisaggregatedParams):
                self._disaggregated_params = context_phase_params
            elif context_phase_params is not None:
                existing_disagg_params = self.disaggregated_params
                remote_tail_start = getattr(response_result,
                                            "remote_tail_start", None)
                # Use `replace` to preserve things like `mrope_position_ids_handle` and
                # `mrope_position_deltas_handle`. However, explicitly set
                # `multimodal_embedding_handles=None` since they should no longer be needed.
                self._disaggregated_params = dataclasses.replace(
                    existing_disagg_params or DisaggregatedParams(),
                    request_type="context_only",
                    first_gen_tokens=[] if remote_tail_start is not None else
                    context_phase_params.first_gen_tokens,
                    ctx_request_id=context_phase_params.req_id,
                    opaque_state=context_phase_params.opaque_state,
                    draft_tokens=[] if remote_tail_start is not None else
                    context_phase_params.draft_tokens,
                    ctx_dp_rank=context_phase_params.ctx_dp_rank,
                    ctx_info_endpoint=context_phase_params.disagg_info_endpoint,
                    remote_tail_start=remote_tail_start,
                    multimodal_embedding_handles=None,
                    multimodal_input_layout=None,
                    prompt_embeds=getattr(
                        getattr(self, "_generation_request", None),
                        "prompt_embeds", None)
                    or getattr(existing_disagg_params, "prompt_embeds", None),
                )

            finish_reasons = response_result.finish_reasons
            # output_token_ids = (beams, tokens). Read the attribute once: on
            # the C++-backed result every access converts the whole
            # per-beam vector of vectors, which the per-beam loop below would
            # otherwise repeat beam_width times.
            output_token_ids = response_result.output_token_ids
            request_perf_metrics = response_result.request_perf_metrics
            if self.sampling_params.use_beam_search:
                for beam_idx in range(len(output_token_ids)):
                    self._handle_sequence(
                        finish_reasons,
                        response_result,
                        beam_idx,
                        logprobs_result,
                        req_perf_metrics_dict,
                        output_token_ids=output_token_ids,
                        request_perf_metrics=request_perf_metrics)
            else:
                for idx, other_output in enumerate(self._outputs):
                    if idx != response_result.sequence_index:
                        other_output._last_token_ids_len = len(
                            other_output.token_ids)
                        other_output._last_logprobs_len = len(
                            other_output.logprobs)
                self._handle_sequence(finish_reasons,
                                      response_result,
                                      response_result.sequence_index,
                                      logprobs_result,
                                      req_perf_metrics_dict,
                                      output_token_ids=output_token_ids,
                                      request_perf_metrics=request_perf_metrics)

            # For context_only responses, carry the first gen token's
            # logprobs and generation logits so the generation_only side
            # can prepend them.
            if (context_phase_params is not None and
                    not isinstance(context_phase_params, DisaggregatedParams)
                    and self._disaggregated_params is not None
                    and self._disaggregated_params.remote_tail_start is None):
                first_gen_lp = getattr(response_result, "first_gen_log_probs",
                                       None)
                if first_gen_lp is None:
                    first_gen_lp = [
                        out.logprobs[0] for out in self._outputs if out.logprobs
                    ]
                if first_gen_lp:
                    self._disaggregated_params.first_gen_log_probs = \
                        first_gen_lp

                first_gen_logits = getattr(response_result, "first_gen_logits",
                                           None)
                if not first_gen_logits:
                    first_gen_logits = [
                        out.generation_logits for out in self._outputs
                        if out.generation_logits is not None
                    ]
                if first_gen_logits:
                    self._disaggregated_params.first_gen_logits = \
                        first_gen_logits

            if not isinstance(response_result, tllm.Result) and (
                    context_logits :=
                    response_result.context_logits) is not None:
                self._context_logits = context_logits

            if (mm_embedding_handles :=
                    getattr(response_result, "mm_embedding_handles",
                            None)) is not None:
                if self._disaggregated_params is not None:
                    self._disaggregated_params.multimodal_embedding_handles = mm_embedding_handles
                    self._disaggregated_params.multimodal_hashes = self._multimodal_hashes
                else:
                    self._disaggregated_params = DisaggregatedParams(
                        multimodal_embedding_handles=mm_embedding_handles,
                        multimodal_hashes=self._multimodal_hashes)

            # Handle mrope handles for both:
            # 1. Regular mm_embedding case (disaggregated_params was just created/updated above)
            # 2. Prefill-only EPD requests (mm_embedding_handle is None because embeddings
            #    were already computed in encode phase, but mrope still needs forwarding)
            if (getattr(response_result, "mrope_position_ids_handle", None)
                    is not None and self.disaggregated_params is not None):
                self._disaggregated_params.mrope_position_ids_handle = (
                    response_result.mrope_position_ids_handle)
                self._disaggregated_params.mrope_position_deltas_handle = (
                    getattr(response_result, "mrope_position_deltas_handle",
                            None))

            # Processing background errors here ASAF during generation.
            if self._background_error_handler and (
                    handler := self._background_error_handler()):
                handler()
        elif isinstance(response, ErrorResponse):
            self._error_msg = str(response.error_msg)
            self._done = True
            if self._background_error_handler is not None and (
                    handler := self._background_error_handler()):
                handler(response.error_msg)
        else:
            raise ValueError(f"Unknown response type: {response}")

    def _num_prompt_tokens(self) -> int:
        """Prompt length without expanding an int32-buffer prompt into a list."""
        num = getattr(getattr(self, "_generation_request", None),
                      "num_prompt_tokens", None)
        if isinstance(num, int):
            return num
        prompt_token_ids = getattr(self, "prompt_token_ids", None)
        return len(prompt_token_ids) if prompt_token_ids is not None else 0

    def record_stats(self,
                     output: CompletionOutput,
                     stats: Optional[dict[str, float]] = None,
                     sequence_index: int = 0) -> None:
        """Record the stats of the generation result.

        Called once per candidate when it finishes.  When ``n > 1`` each
        candidate has its own timestamps so TPOT and GENERATION_TOKENS are
        computed independently per candidate.  PROMPT_TOKENS are only recorded
        for ``sequence_index == 0`` to avoid double-counting the shared prompt.

        Args:
            output (CompletionOutput): The output of the generation result.
            stats (Optional[dict[str, float]]): The stats of the generation result. Defaults to None.
            sequence_index (int): Index of this candidate (0 for the first / only sequence). Defaults to 0.
        """
        if not stats:
            return
        metrics_stats = {}
        if output.finish_reason:
            metrics_stats.update({FINISH_REASON_LABEL: output.finish_reason})
        processed_metrics_stat = _process_req_perf_metrics(stats, output.length)
        # Count the transfer once on the generation endpoint.
        if sequence_index != 0 or (self.disaggregated_params is not None
                                   and self.disaggregated_params.request_type
                                   == "context_only"):
            processed_metrics_stat.pop(MetricNames.KV_CACHE_TRANSFER_TIME, None)
            processed_metrics_stat.pop(MetricNames.KV_CACHE_TRANSFER_BYTES,
                                       None)
        if processed_metrics_stat:
            metrics_stats.update(processed_metrics_stat)
        # Record prompt tokens only for the first candidate to avoid
        # double-counting the shared prompt across n candidates.
        if output.finish_reason and sequence_index == 0:
            num_prompt_tokens = self._num_prompt_tokens()
            if num_prompt_tokens > 0:
                metrics_stats[MetricNames.PROMPT_TOKENS] = num_prompt_tokens

        # Request-scoped metrics: only record for the first candidate to avoid
        # double-counting across n candidates.
        if output.finish_reason and sequence_index == 0:
            metrics_stats[MetricNames.PROMPT_CACHE_CACHED_TOKENS] = \
                self.cached_tokens

            spec_dec_logged = False
            if self.per_pos_drafted is not None and any(
                    d > 0 for d in self.per_pos_drafted):
                metrics_stats[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = (
                    list(self.per_pos_accepted)
                    if self.per_pos_accepted is not None else None)
                metrics_stats[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = list(
                    self.per_pos_drafted)
                spec_dec_logged = True
            if not spec_dec_logged and output.request_perf_metrics is not None:
                spec_dec = output.request_perf_metrics.speculative_decoding
                if spec_dec is not None and spec_dec.total_draft_tokens > 0:
                    metrics_stats[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = \
                        [spec_dec.total_accepted_draft_tokens]
                    metrics_stats[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = \
                        [spec_dec.total_draft_tokens]

            # The ids themselves are needed only here, for prompt logprobs.
            prompt_token_ids = (getattr(self, "prompt_token_ids", None)
                                if output.prompt_logprobs else None)
            if output.prompt_logprobs and prompt_token_ids:
                try:
                    prompt_lps = []
                    # Each row predicts the next token. The last row
                    # predicts the first token that the engine generates.
                    for pos, entry in enumerate(output.prompt_logprobs, 1):
                        if pos > len(prompt_token_ids):
                            break
                        if isinstance(entry, dict):
                            token_id = (prompt_token_ids[pos]
                                        if pos < len(prompt_token_ids) else
                                        self._prompt_logprob_tail_id)
                            if token_id is not None and token_id in entry:
                                lp_obj = entry[token_id]
                                lp = lp_obj.logprob if hasattr(
                                    lp_obj, 'logprob') else float(lp_obj)
                                prompt_lps.append(lp)
                        elif isinstance(entry, (int, float)):
                            prompt_lps.append(float(entry))
                    if prompt_lps:
                        mean_lp = sum(prompt_lps) / len(prompt_lps)
                        ppl = math.exp(-mean_lp)
                        if math.isfinite(ppl):
                            metrics_stats[MetricNames.PREFILL_PERPLEXITY] = ppl
                except (ValueError, TypeError, OverflowError):
                    logger.debug("Failed to compute prefill perplexity:\n"
                                 f"{traceback.format_exc()}")

        # Candidate-scoped metric: generation perplexity is computed per candidate
        # from this candidate's logprobs.
        num_gen_tokens = output.length
        if output.finish_reason and num_gen_tokens > 0:
            gen_ppl = None
            if output.cumulative_logprob is not None:
                gen_ppl = math.exp(-output.cumulative_logprob / num_gen_tokens)
            elif output.logprobs:
                try:
                    gen_lps = []
                    for i, entry in enumerate(output.logprobs):
                        if isinstance(entry, dict):
                            idx = i + output._wire_prompt_len
                            token_id = output.token_ids[idx] if idx < len(
                                output.token_ids) else None
                            if token_id is not None and token_id in entry:
                                lp_obj = entry[token_id]
                                lp = lp_obj.logprob if hasattr(
                                    lp_obj, 'logprob') else float(lp_obj)
                                gen_lps.append(lp)
                        elif isinstance(entry, (int, float)):
                            gen_lps.append(float(entry))
                    if gen_lps:
                        mean_lp = sum(gen_lps) / len(gen_lps)
                        gen_ppl = math.exp(-mean_lp)
                except (ValueError, TypeError):
                    logger.debug("Failed to compute generation perplexity:\n"
                                 f"{traceback.format_exc()}")
            if gen_ppl is not None and math.isfinite(gen_ppl):
                metrics_stats[MetricNames.GENERATION_PERPLEXITY] = gen_ppl

        record = PerfMetricsCollector.collect_request(metrics_stats)
        self.candidate_metric_records.append(record)
        self.candidate_metrics.append(metrics_stats)
        self.metrics_dict.update(metrics_stats)

    def do_tracing(
        self,
        output: CompletionOutput,
        req_perf_metrics_dict: Optional[dict[str, float]] = None,
    ) -> None:
        """Perform distributed tracing for the generation request.

        Args:
            output (CompletionOutput): The output of the generation result.
            req_perf_metrics_dict (Optional[dict[str, float]]): Request performance metrics. Defaults to None.
        """
        if not tracing.global_otlp_tracer():
            return

        metrics_dict = self.metrics_dict
        if not metrics_dict or not req_perf_metrics_dict:
            # Insufficient request metrics available; trace generation aborted.
            tracing.insufficient_request_metrics_warning()
            return

        trace_context = tracing.extract_trace_context(self.trace_headers)
        sampling_params = self.sampling_params

        # Since arrival_time and other timing metrics are based on different time origins,
        # we need to apply corrections to align them with absolute timestamps
        time_correction = time.time() - time.monotonic()
        arrival_time = req_perf_metrics_dict.get(
            RequestEventTiming.ARRIVAL_TIME, 0)

        with tracing.global_otlp_tracer().start_as_current_span(
                "llm_request",
                kind=tracing.SpanKind.SERVER,
                context=trace_context,
                start_time=int((arrival_time + time_correction) * 1e9),
        ) as span:

            def safe_set_attr(span, attr, value):
                if value is not None:
                    span.set_attribute(attr, value)

            safe_set_attr(span,
                          tracing.SpanAttributes.GEN_AI_REQUEST_TEMPERATURE,
                          sampling_params.temperature)
            safe_set_attr(span, tracing.SpanAttributes.GEN_AI_REQUEST_TOP_P,
                          sampling_params.top_p)
            safe_set_attr(span, tracing.SpanAttributes.GEN_AI_REQUEST_TOP_K,
                          sampling_params.top_k)
            safe_set_attr(
                span,
                tracing.SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS,
                sampling_params.max_tokens,
            )
            safe_set_attr(span, tracing.SpanAttributes.GEN_AI_REQUEST_N,
                          sampling_params.n)
            safe_set_attr(span, tracing.SpanAttributes.GEN_AI_REQUEST_ID,
                          self.id)
            if num_prompt_tokens := self._num_prompt_tokens():
                safe_set_attr(span,
                              tracing.SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS,
                              num_prompt_tokens)
            safe_set_attr(span,
                          tracing.SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS,
                          output.length)
            safe_set_attr(
                span, tracing.SpanAttributes.GEN_AI_LATENCY_TIME_TO_FIRST_TOKEN,
                metrics_dict.get(MetricNames.TTFT, -1))
            safe_set_attr(span, tracing.SpanAttributes.GEN_AI_LATENCY_E2E,
                          metrics_dict.get(MetricNames.E2E, -1))
            safe_set_attr(span,
                          tracing.SpanAttributes.GEN_AI_LATENCY_TIME_IN_QUEUE,
                          metrics_dict.get(MetricNames.REQUEST_QUEUE_TIME, -1))
            safe_set_attr(
                span, tracing.SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS,
                json.dumps([output.finish_reason])
                if output.finish_reason else None)
            safe_set_attr(
                span,
                tracing.SpanAttributes.GEN_AI_LATENCY_KV_CACHE_TRANSFER_TIME,
                req_perf_metrics_dict.get(
                    RequestEventTiming.KV_CACHE_TRANSFER_END, 0.0) -
                req_perf_metrics_dict.get(
                    RequestEventTiming.KV_CACHE_TRANSFER_START, 0.0))

            if req_perf_metrics_dict.get(
                    RequestEventTiming.KV_CACHE_TRANSFER_START,
                    0) and req_perf_metrics_dict.get(
                        RequestEventTiming.KV_CACHE_TRANSFER_END, 0):
                tracing.add_event(
                    tracing.SpanEvents.KV_CACHE_TRANSFER_START,
                    timestamp=int((req_perf_metrics_dict.get(
                        RequestEventTiming.KV_CACHE_TRANSFER_START, 0.0) +
                                   time_correction) * 1e9))
                tracing.add_event(
                    tracing.SpanEvents.KV_CACHE_TRANSFER_END,
                    attributes={
                        "kv_cache_size":
                        req_perf_metrics_dict.get(
                            RequestEventTiming.KV_CACHE_SIZE, 0)
                    },
                    timestamp=int((req_perf_metrics_dict.get(
                        RequestEventTiming.KV_CACHE_TRANSFER_END, 0.0) +
                                   time_correction) * 1e9))


class DetokenizedGenerationResultBase(GenerationResultBase):
    """The base class for the generation result with detokenization support."""
    # import once and avoid cyclic import
    from .postproc_worker import PostprocWorker

    # Frontend postprocessing can retain the original prompt locally.
    _generation_request: Optional["GenerationRequest"] = None

    @property
    def prompt_token_ids(self) -> List[int]:
        request = self._generation_request
        return request.prompt_token_ids if request is not None else []

    def __init__(self,
                 id: int,
                 sampling_params: SamplingParams,
                 tokenizer: Optional[Callable] = None,
                 streaming: bool = False,
                 background_error_handler: Optional[Callable] = None,
                 postproc_params: Optional["PostprocParams"] = None,
                 post_processor_hook: Optional[PostProcessorHook] = None):
        super().__init__(
            id,
            sampling_params,
            background_error_handler=background_error_handler,
            postproc_params=postproc_params,
        )
        self.tokenizer = tokenizer
        self._streaming = streaming
        # User post-processing hook, threaded in alongside the
        # tokenizer by this result's creator; None when unconfigured.
        self._post_processor_hook = post_processor_hook

    def _stop_holdback_strings(self) -> tuple[str, ...]:
        """Stop strings whose start the stream holds back until the text rules them out."""
        stops = self.__dict__.get('_stop_holdback')
        if stops is None:
            stops = ()
            if (self._streaming and not self.sampling_params.use_beam_search
                    and not self.sampling_params.include_stop_str_in_output):
                stop_opt = self.sampling_params.stop
                candidates = ([stop_opt] if isinstance(stop_opt, str) else
                              (stop_opt or ()))
                stops = tuple(s for s in candidates if isinstance(s, str))
            self.__dict__['_stop_holdback'] = stops
        return stops

    def _hold_stop_prefix(self, output: CompletionOutput) -> None:
        """Hold back the end of the streamed text that may start a stop string.

        A delta cannot take text back, so text that a later response may cut
        stays out of the deltas. The next response puts it back. Then the stop
        check cuts it, this method holds it again, or that response's delta
        sends it.
        """
        stops = self._stop_holdback_strings()
        if not stops or self._done or output.finish_reason is not None:
            return
        text = output.text
        new_len = len(text) - output._last_text_len
        hold = 0
        for stop in stops:
            for size in range(min(len(stop) - 1, new_len), hold, -1):
                if text.endswith(stop[:size]):
                    hold = size
                    break
        if hold:
            output._held_text = text[-hold:]
            output.text = text[:-hold]

    def _abort_on_local_stop(self) -> None:
        executor_ref = getattr(self, '_executor', None)
        if hasattr(self, '_executor') and (executor_ref is None
                                           or executor_ref() is None):
            self._aborted = True
            return
        self.abort()

    def _handle_response(
        self, response: Union["PostprocWorker.Output", "RawResponse",
                              ResponseWrapper, ErrorResponse]
    ) -> None:
        raw_response = (response._response if isinstance(
            response, ResponseWrapper) else response)
        try:
            GenerationResultBase._handle_response(self, response)
        finally:
            # An executor error ends this owner's request without a final chunk,
            # whether its background error handler returns or raises.
            if (not isinstance(raw_response, PostprocWorker.Output)
                    and self._error_msg is not None):
                end_post_processor_hook(self._post_processor_hook, self.id,
                                        "error")

        # The postprocess has been performed, return directly
        if isinstance(raw_response, PostprocWorker.Output):
            return
        if isinstance(raw_response,
                      ErrorResponse) or (is_llm_response(raw_response)
                                         and raw_response.has_error()):
            return
        if self._error_msg is not None:
            return

        kwargs = {
            'skip_special_tokens':
            self.sampling_params.skip_special_tokens,
            'spaces_between_special_tokens':
            self.sampling_params.spaces_between_special_tokens
        }
        # Detokenize when the client asked for text, OR whenever a post-processing
        # hook is configured: the hook runs on every response regardless of the
        # client's ``detokenize`` flag, else it could be bypassed with
        # ``detokenize=False``.
        if (self.sampling_params.detokenize or self._post_processor_hook
                is not None) and self.tokenizer is not None:
            str_stopped = self.__dict__.setdefault('_str_stopped_outputs', {})
            updated_indices = None
            if is_llm_response(raw_response):
                response_result = raw_response.result
                if self.sampling_params.use_beam_search:
                    updated_indices = set(
                        range(len(response_result.output_token_ids)))
                else:
                    updated_indices = {response_result.sequence_index}

            can_decode_incrementally = (
                hasattr(self.tokenizer, 'decode_incrementally')
                and self._streaming and not self.sampling_params.use_beam_search
                and not self._logprobs_reported_cumulatively)
            hold_trailing_ws = self.__dict__.get('_hold_trailing_whitespace')
            if hold_trailing_ws is None:
                # Hold whitespace-only tokens when an excluded stop string starts
                # with whitespace, so streaming deltas do not leak its prefix.
                stop_opt = self.sampling_params.stop
                stops = ([stop_opt] if isinstance(stop_opt, str) else
                         (stop_opt or ()))
                tok_cls = type(self.tokenizer)
                hold_trailing_ws = (
                    can_decode_incrementally
                    and not self.sampling_params.include_stop_str_in_output
                    and any(
                        isinstance(s, str) and bool(s) and s[0].isspace()
                        for s in stops)
                    and getattr(tok_cls, 'decode_incrementally', None)
                    is TransformersTokenizer.decode_incrementally
                    and getattr(tok_cls, 'trtllm_decode_incrementally', None)
                    is TransformersTokenizer.trtllm_decode_incrementally)
                self.__dict__['_hold_trailing_whitespace'] = hold_trailing_ws
            incremental_kwargs = ({
                **kwargs, 'hold_trailing_whitespace': True
            } if hold_trailing_ws else kwargs)
            # Outputs that may hold back a stop-string start after the hook,
            # and the held text each one put back into this response.
            to_hold, released = [], []
            for seq_idx, beam_output in enumerate(self._outputs):
                output_key = id(beam_output)
                if (not self.sampling_params.use_beam_search
                        and output_key in str_stopped):
                    beam_output._last_text_len = len(beam_output.text)
                    beam_output.finish_reason = 'stop'
                    beam_output.stop_reason = str_stopped[output_key]
                    continue
                beam_output._last_text_len = len(beam_output.text)
                if beam_output._held_text:
                    # Part of this response's delta, unless a stop string cuts it.
                    released.append((beam_output, beam_output._held_text))
                    beam_output.text += beam_output._held_text
                    beam_output._held_text = ""
                if (updated_indices is not None
                        and seq_idx not in updated_indices):
                    if (self._done and can_decode_incrementally
                            and beam_output._incremental_states is not None):
                        (beam_output.text, beam_output._incremental_states) = (
                            self.tokenizer.decode_incrementally(
                                [],
                                prev_text=beam_output.text,
                                states=beam_output._incremental_states,
                                flush=True,
                                stream_interval=self.sampling_params.
                                _stream_interval,
                                **incremental_kwargs))
                    to_hold.append(beam_output)
                    continue
                # A stop word matched by token id is trimmed from token_ids in
                # _handle_sequence. If some of its ids came in earlier streamed
                # responses, the incremental decoder has already turned them
                # into text, or holds the lead bytes of a character that the
                # final flush would emit as U+FFFD. Decode the kept ids afresh
                # instead, as the non-streaming path does.
                trimmed_streamed_ids = (len(beam_output.token_ids)
                                        < beam_output._last_token_ids_len)
                use_incremental = (can_decode_incrementally
                                   and not trimmed_streamed_ids)
                token_ids = beam_output.token_ids_diff if use_incremental else beam_output.token_ids
                if (self.sampling_params._omit_chat_eos
                        and not self.sampling_params.skip_special_tokens
                        and not self.sampling_params.include_stop_str_in_output
                        and beam_output.finish_reason == 'stop'
                        and beam_output.stop_reason is None and token_ids
                        and token_ids[-1] == self.sampling_params.end_id
                        and token_ids[-1] == self.tokenizer.eos_token_id):
                    token_ids = token_ids[:-1]
                previous_text = beam_output.text
                if use_incremental:
                    beam_output.text, beam_output._incremental_states = self.tokenizer.decode_incrementally(
                        token_ids,
                        prev_text=beam_output.text,
                        states=beam_output._incremental_states,
                        flush=(self._done
                               or beam_output.finish_reason is not None),
                        stream_interval=self.sampling_params._stream_interval,
                        **incremental_kwargs)
                    beam_output._text_append_only = True
                else:
                    beam_output.text = self.tokenizer.decode(
                        token_ids, **kwargs)
                    beam_output._text_append_only = False
                    if trimmed_streamed_ids:
                        # Drop the pending flush, and move the watermark to the
                        # kept ids so that later responses for sibling
                        # candidates (n > 1) do not decode this output again.
                        beam_output._incremental_states = None
                        beam_output._last_token_ids_len = len(
                            beam_output.token_ids)

                is_generating = not self._done
                is_finished_with_stop_or_length = (
                    beam_output.finish_reason == 'stop'
                    or beam_output.finish_reason == 'length')

                allow_stop_check = is_generating or is_finished_with_stop_or_length
                if self.sampling_params.use_beam_search:
                    # With multi-beam search, hypotheses can swap beam slots
                    # until the engine finishes; only check visible beams and
                    # wait for engine completion when best_of > 1.
                    allow_stop_check = (seq_idx < self.sampling_params.n and
                                        (self._done or len(self._outputs) == 1)
                                        and allow_stop_check)

                if beam_output._wire_prompt_len:
                    if beam_output._wire_prompt_text is None:
                        beam_output._wire_prompt_text = self.tokenizer.decode(
                            beam_output.token_ids[:beam_output.
                                                  _wire_prompt_len], **kwargs)
                    if self.sampling_params.use_beam_search:
                        beam_output._last_text_len = len(
                            os.path.commonprefix(
                                (previous_text, beam_output.text)))
                if allow_stop_check:
                    prompt_text_len = len(
                        os.path.commonprefix((beam_output._wire_prompt_text
                                              or "", beam_output.text)))
                    for stop_reason, _ in self.sampling_params._get_stop_reasons_and_words(
                    ):
                        if not isinstance(stop_reason, str):
                            continue
                        stop_pos = beam_output.text.find(
                            stop_reason, prompt_text_len)
                        if stop_pos != -1:
                            if not self.sampling_params.include_stop_str_in_output:
                                beam_output.text = beam_output.text[:stop_pos]
                            else:
                                beam_output.text = beam_output.text[:stop_pos +
                                                                    len(stop_reason
                                                                        )]

                            beam_output.finish_reason = 'stop'
                            beam_output.stop_reason = stop_reason
                            if self.sampling_params.use_beam_search:
                                if len(self._outputs) == 1:
                                    self._done = True
                            else:
                                str_stopped[output_key] = stop_reason
                            break
                to_hold.append(beam_output)

            if (not self.sampling_params.use_beam_search and str_stopped
                    and not self._done
                    and all(output.finish_reason not in (None, 'not_finished')
                            for output in self._outputs)):
                self._done = True
                if not self._aborted:
                    self._abort_on_local_stop()

            self._apply_post_processor_hook(released)
            # Hold back after the hook, so that its verdict on this response
            # also covers the text held back.
            for beam_output in to_hold:
                self._hold_stop_prefix(beam_output)

    def _apply_post_processor_hook(self, released=()):
        """Run the user post-processing hook at the detok chokepoint.

        Runs after detok populated ``text``/``text_diff`` and before any
        per-endpoint formatter reads them. The hook instance is threaded in via
        ``post_processor_hook`` (``None`` when unconfigured) so independent
        ``LLM`` instances stay isolated.
        """
        hook = self._post_processor_hook
        if hook is None:
            return
        # Text held back by an earlier response went through the hook in that
        # response. Leave the part that is still in place out of this
        # response's text_diff, so the hook judges each piece of text once.
        # A fresh decode, after a stop word matched by ids, can replace it
        # with text the hook removed: the hook judges that text again.
        skipped = []
        for output, held_text in released:
            start = output._last_text_len
            size = len(
                os.path.commonprefix(
                    (output.text[start:start + len(held_text)], held_text)))
            output._last_text_len += size
            skipped.append((output, size))
        try:
            apply_post_processor_hook(hook, self, streaming=self._streaming)
        finally:
            for output, size in skipped:
                output._last_text_len -= size


# alias
PostprocWorker = DetokenizedGenerationResultBase.PostprocWorker


class GenerationResult(GenerationResultBase):
    """The result of a generation request. It can be used to wait for the completion of the request.

    Args:
        generation_request (GenerationRequest): The generation request object.
        background_error_handler (Callable, optional): The error handler to process the errors from the background threads/processes. Defaults to None.
        executor (GenerationExecutor, optional): The executor that created this result. Defaults to None.
    """

    _cached_prompt_logprobs: TokenLogprobs | SimpleTokenLogprobs | None

    def __init__(
        self,
        generation_request: "GenerationRequest",
        background_error_handler: Optional[Callable] = None,
        executor: Optional["GenerationExecutor"] = None,
        disaggregated_params: Optional[DisaggregatedParams] = None,
        logprob_params: Optional[LogprobParams] = None,
    ) -> None:
        super().__init__(
            generation_request.id,
            generation_request.sampling_params,
            background_error_handler,
            postproc_params=generation_request.postproc_params,
        )
        self._generation_request = generation_request
        self._streaming = generation_request.streaming
        self._disaggregated_params = disaggregated_params
        # minimal sampling params needed for logprob calculation
        self._logprob_params = logprob_params
        self.trace_headers = generation_request.trace_headers

        # for aborting the request
        self._executor: Optional[weakref.ReferenceType[
            "GenerationExecutor"]] = weakref.ref(executor) if executor else None
        self._postproc_terminal_published: Optional[threading.Event] = None

        mm_input = getattr(
            getattr(generation_request, "multimodal_params", None),
            "multimodal_input", None)
        self._multimodal_hashes = getattr(mm_input, "multimodal_hashes", None)
        mm_positions = getattr(mm_input, "multimodal_positions", None)
        mm_lengths = getattr(mm_input, "multimodal_lengths", None)
        if (self._disaggregated_params is not None
                and self._disaggregated_params.request_type == "context_only"
                and mm_positions is not None):
            # Seed before postprocessing workers receive the request metadata.
            self._disaggregated_params = dataclasses.replace(
                self._disaggregated_params,
                multimodal_positions=list(mm_positions),
                multimodal_lengths=list(mm_lengths),
            )

    @property
    def request_id(self) -> int:
        return self._generation_request.id

    @property
    def prompt_token_ids(self) -> List[int]:
        return self._generation_request.prompt_token_ids

    def abort(self) -> None:
        """Abort the generation request.
        """
        assert self._executor is not None, "The executor is not set for this result."
        self._executor().abort_request(self.request_id)
        super().abort()

    def clear_logprob_params(self) -> None:
        # Remove temporary attribute used in executor
        # for a cleaner external-facing output.
        if hasattr(self, "_logprob_params"):
            del self._logprob_params

    def _result_step(self, timeout: Optional[float] = None):
        # Honor `timeout`: a bounded `queue.get()` lets the caller regain control if the executor
        # worker dies silently without pushing a terminal response, instead of blocking potentially
        # indefinitely.
        # Raises `queue.Empty` on timeout; `result()` turns that into a `TimeoutError`.
        response = self.queue.get(timeout=timeout)
        # Fast-fail: when a worker dies, the proxy enqueues EngineDeadError onto
        # every pending result so this get() unblocks instead of hanging forever
        # on a queue whose producer is gone. Record it as the sticky terminal
        # error and mark the result done before raising, so subsequent
        # result()/aresult()/_exception() calls keep surfacing the failure
        # instead of re-blocking on an empty queue or looking successful.
        if isinstance(response, EngineDeadError):
            self._terminal_error = response
            self._done = True
            raise response
        self._handle_response(response)

    async def _aresult_step(self):
        assert self.aqueue is not None, "The asyncio event loop was not present during initialization, so async operations are not available."
        response = await self.aqueue.get()
        global_tracer().log_instant("result_step.get")
        if isinstance(response, EngineDeadError):
            self._terminal_error = response
            self._done = True
            raise response
        self._handle_response(response)

    def result(self, timeout: Optional[float] = None) -> "GenerationResult":
        """Wait for the completion of the request, and return the result.

        Args:
            timeout (float, optional): The maximum number of seconds to wait for the request to
                complete. `None` (default) waits indefinitely.
                The timeout is a total budget across all streaming steps, not per-step.

        Returns:
            tensorrt_llm.llmapi.engine_client.result.GenerationResult: generation result.

        Raises:
            TimeoutError: If the request does not complete within `timeout` seconds. Bounding the
                wait prevents a silently-dead executor worker from hanging the caller forever.
        """
        if self._terminal_error is not None:
            raise self._terminal_error
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._done:
            remaining = (None if deadline is None else max(
                0.0, deadline - time.monotonic()))
            try:
                self._result_step(remaining)
            except Empty:
                raise TimeoutError(
                    f"Request {self.request_id} did not complete within "
                    f"{timeout} seconds.") from None
        return self

    async def aresult(self) -> "GenerationResult":
        """Wait for the completion of the request, and return the result.

        Returns:
            tensorrt_llm.llmapi.engine_client.result.GenerationResult: generation result.
        """
        if self._terminal_error is not None:
            raise self._terminal_error
        while not self._done:
            await self._aresult_step()
        return self

    def __await__(self):
        return self.aresult().__await__()

    def __iter__(self):
        return self

    def __next__(self):
        if self._terminal_error is not None:
            raise self._terminal_error
        if self._done:
            raise StopIteration

        self._result_step()
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._terminal_error is not None:
            raise self._terminal_error
        if self._done:
            raise StopAsyncIteration

        await self._aresult_step()
        return self

    def _exception(self, timeout: Optional[float] = None):
        try:
            self.result(timeout)
        except RuntimeError as e:
            return e

    def _repr_fields(self):
        return [
            'request_id',
            'prompt_token_ids',
            'outputs',
            'finished',
            "context_logits",
            "disaggregated_params",
        ]

    def __repr__(self) -> str:
        repr = []
        for field in self._repr_fields():
            value = getattr(self, field)
            if isinstance(value, str):
                repr.append(f"{field}={value!r}")
            else:
                repr.append(f"{field}={value}")
        repr = ", ".join(repr)
        repr = f"{self.__class__.__name__}({repr})"
        return repr

    def __hash__(self):
        return hash(self.request_id)


class IterationResult:
    """Runtime results for all available iterations.
    """

    def __init__(self):
        self._done = False
        self._timeout = 2

        if has_event_loop():
            self.aqueue = AsyncQueue()
            self.queue = self.aqueue.sync_q
        else:
            self.queue = Queue()
            self.aqueue = None

    def set_timeout(self, timeout: float):
        self._timeout = timeout

    def mark_undone(self):
        # should be called when new prompts are submitted
        self._done = False

    def get_results(self) -> List[dict]:
        """Return all runtime results in the queue.
        """
        results = []
        while not self._done:
            try:
                data = self.queue.get(timeout=self._timeout)
                results.append(json.loads(data))
            except Empty:
                self._done = True
        return results

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._done:
            raise StopAsyncIteration

        assert self.aqueue is not None, "The asyncio event loop was not present during initialization, so async operations are not available."

        try:
            data = await self.aqueue.get(timeout=self._timeout)
            return json.loads(data)
        except asyncio.TimeoutError:
            self._done = True
            raise StopAsyncIteration
