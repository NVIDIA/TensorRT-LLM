# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import traceback
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from typing import (TYPE_CHECKING, Any, Callable, List, NamedTuple, Optional,
                    Union)

import zmq

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ..._utils import nvtx_range_debug
from ...bindings import executor as tllm
from ...executor.ipc import IpcSendState, ZeroMqQueue
from ...executor.packed_postproc import PackedPostprocDelivery
from ...executor.request import PostprocArgs, PostprocParams
from ...executor.utils import (ErrorResponse, PostprocWorkerConfig,
                               bucket_responses_by_frontend, is_llm_response)
from ...logger import logger
from ...sampling_params import SamplingParams
from ..tokenizer import TransformersTokenizer, load_hf_tokenizer
from ..utils import print_traceback_on_error
from .postprocessor_hook import (end_post_processor_hook,
                                 load_post_processor_hook)

# Re-export PostprocArgs from the postprocessing worker module.
_REEXPORTS = (PostprocArgs, )

if TYPE_CHECKING:
    from ...disaggregated_params import DisaggregatedParams
    from ...executor.request import GenerationRequest
    from ...executor.utils import ResponseWrapper
    from ...executor.zmq_wire.codec import ZmqStepResponse
    from .result import CompletionOutput, DetokenizedGenerationResultBase

__all__ = [
    "PostprocWorker",
    "PostprocWorkerConfig",
    "postproc_worker_main",
]


class PostprocProcessor:
    """Transform responses for IPC workers and frontend shards.

    Non-streaming formatters receive metadata for buffered sequences.
    Only the frame that invokes the formatter can supply new tensor exports.
    """

    def __init__(
        self,
        tokenizer_dir: Optional[str],
        record_creator: Callable[
            ["PostprocWorker.Input", Optional[TransformersTokenizer]], Any],
        post_processor_hook: Optional[str] = None,
        *,
        allow_logits: bool = False,
        tokenizer: Optional[TransformersTokenizer] = None,
    ) -> None:
        self._records: dict[int, DetokenizedGenerationResultBase] = {}
        self._record_creator = record_creator
        self._allow_logits = allow_logits
        # Prefer an explicitly supplied in-memory tokenizer (preserves
        # --custom_tokenizer and trust_remote_code settings); otherwise load
        # from tokenizer_dir. Guard against None tokenizer_dir because
        # transformers' PreTrainedConfig._get_config_dict coerces it via
        # str(None) -> "None" and issues a HEAD request to huggingface.co.
        self._tokenizer = (tokenizer if tokenizer is not None else
                           (load_hf_tokenizer(tokenizer_dir)
                            if tokenizer_dir is not None else None))

        # Build the user post-processing hook once, like the
        # tokenizer above; threaded onto each record in ``_handle_record``.
        self._post_processor_hook = (
            load_post_processor_hook(post_processor_hook)
            if post_processor_hook else None)

    def _handle_record(
        self, input: "PostprocWorker.Input", req_id: int,
        request: Optional["GenerationRequest"]
    ) -> tuple[Any, Optional[dict[str, float]], Any, Any] | None:
        ''' Handle a single response from await_response worker. '''
        response = input.rsp
        assert not isinstance(response, ErrorResponse)
        result = response.result
        if (not getattr(self, "_allow_logits", False)
                and not isinstance(result, tllm.Result)
                and (result.context_logits is not None
                     or result.generation_logits is not None)):
            raise ValueError(
                "Context logits or generation logits are not supposed to be "
                "sent to postprocessing workers.")

        with nvtx_range_debug("handle_input",
                              color="yellow",
                              category="Postproc"):
            if req_id not in self._records:
                # TODO: support variant creation later
                self._records[req_id] = self._record_creator(
                    input, self._tokenizer)
                if request is not None:
                    self._records[req_id]._generation_request = request
                # Thread the hook onto the record here rather than
                # via record_creator, so custom record_creators keep working.
                self._records[
                    req_id]._post_processor_hook = self._post_processor_hook
                if input.disaggregated_params is not None:
                    self._records[req_id]._disaggregated_params = copy(
                        input.disaggregated_params)

            record = self._records[req_id]
            record._handle_response(input.rsp)  # inplace
            # Left the result_handler determine the final output dtype.
            # NOTE: This will change the CompletionOutput._postprocess_result
            metrics_dict = record.metrics_dict
            perf_metrics = None
            disaggregated_params = None
            outputs = record.outputs if record.postproc_params else record._outputs
            seq_idx = 0 if record.postproc_params else getattr(
                result, "sequence_index", 0)
            if outputs:
                candidate = (outputs[seq_idx]
                             if 0 <= seq_idx < len(outputs) else outputs[0])
                perf_metrics = candidate.request_perf_metrics
                disaggregated_params = candidate.disaggregated_params
            if postproc_params := record.postproc_params:
                # Internal streaming can deliver several steps for a single
                # non-streaming result. Detokenize each step, then format once.
                if not record._streaming and not record._done:
                    return None
                result_handler, args = postproc_params.post_processor, postproc_params.postproc_args
                args.tokenizer = self._tokenizer
                out = result_handler(record, args)
            else:
                # Keep the physical sequence order. record.outputs may sort
                # and reindex best-of candidates for presentation.
                active_idx = seq_idx if 0 <= seq_idx < len(outputs) else 0
                out = (outputs[0]
                       if len(outputs) == 1 else PostprocWorker.SequenceOutputs(
                           tuple(outputs), active_idx))

            # TODO: Keep only the diff token_ids and text in streaming mode when
            # result_handler is not set
            return out, metrics_dict, perf_metrics, disaggregated_params

    def end_record(self, client_id: int, reason: str) -> None:
        """Drop the record of a request that ends without a final response.

        The post-processing hook gets no final chunk for such a request, so it
        is told through its optional ``on_request_end`` instead; otherwise any
        per-request state the hook keeps would live as long as the worker.
        """
        record = self._records.pop(client_id, None)
        if record is not None:
            end_post_processor_hook(self._post_processor_hook, record.id,
                                    reason)

    def close_records(self) -> None:
        for client_id in list(self._records):
            self.end_record(client_id, "shutdown")

    def process(
        self,
        inp: "PostprocWorker.Input",
        client_id: int,
        *,
        request: Optional["GenerationRequest"] = None
    ) -> "PostprocWorker.Output | ErrorResponse | None":
        # ErrorResponse has no 'result' attribute; pass it through
        # directly so the proxy handles it via its ErrorResponse path.
        if isinstance(inp.rsp, ErrorResponse):
            self.end_record(client_id, "error")
            return inp.rsp
        try:
            response_result = inp.rsp.result if is_llm_response(
                inp.rsp) else None
            is_final = getattr(response_result, "is_final", True)
            # Capture output ownership before the record merges request metadata.
            embeddings = getattr(response_result, "mm_embedding_handles", None)
            ids = getattr(response_result, "mrope_position_ids_handle", None)
            deltas = getattr(response_result, "mrope_position_deltas_handle",
                             None)
            handles = tuple(handle
                            for handle in (*(embeddings or ()), ids, deltas)
                            if handle is not None)
            if handles and client_id in self._records:
                # Earlier frontend chunks can still reference the previous handoff.
                record = self._records[client_id]
                record._disaggregated_params = copy(record.disaggregated_params)
            processed = self._handle_record(inp, client_id, request)
            if processed is None:
                if handles:
                    # The caller releases this frame before the formatter runs.
                    # The record and its active sequence share a private handoff.
                    params = self._records[client_id].disaggregated_params
                    if params is not None:
                        if params.multimodal_embedding_handles is embeddings:
                            params.multimodal_embedding_handles = None
                        if params.mrope_position_ids_handle is ids:
                            params.mrope_position_ids_handle = None
                        if params.mrope_position_deltas_handle is deltas:
                            params.mrope_position_deltas_handle = None
                return None
            res, metrics, perf_metrics, disaggregated_params = processed
            record = self._records.get(client_id)
            # A `terminate` verdict forces the record done;
            # honor it so the stream stops and the record is popped without
            # waiting for the engine's own is_final.
            if record is not None and record._done:
                is_final = True
            should_abort = record._aborted if record else False
            str_stopped = (record.__dict__.get("_str_stopped_outputs")
                           if record is not None else None)
            stop_string_matched = isinstance(str_stopped,
                                             dict) and bool(str_stopped)
            outputs = []
            if record is not None:
                outputs = record.outputs if record.postproc_params else record._outputs
            seq_idx = (0 if record is None or record.postproc_params else
                       getattr(response_result, "sequence_index", 0))
            candidate = (outputs[seq_idx]
                         if outputs and 0 <= seq_idx < len(outputs) else
                         (outputs[0] if outputs else None))
            finish_reason = candidate.finish_reason if candidate is not None else None
            num_generated_tokens = candidate.length if candidate is not None else None
            context_logits = (record._context_logits if record is not None
                              and getattr(self, "_allow_logits", False) else
                              None)
            if handles and record is not None:
                disaggregated_params = record.disaggregated_params
            output = PostprocWorker.Output(
                output_handles=handles,
                client_id=client_id,
                res=res,
                is_final=is_final,
                metrics=metrics,
                request_perf_metrics=perf_metrics,
                disaggregated_params=disaggregated_params,
                should_abort=should_abort,
                finish_reason=finish_reason,
                num_generated_tokens=num_generated_tokens,
                decoding_iter=getattr(response_result, "decoding_iter", 0),
                avg_decoded_tokens_per_iter=getattr(
                    response_result, "avg_decoded_tokens_per_iter", None),
                cached_tokens=getattr(response_result, "cached_tokens", 0),
                ctx_computed_tokens=getattr(response_result,
                                            "ctx_computed_tokens", 0),
                ctx_first_begin=getattr(response_result, "ctx_first_begin", -1),
                ctx_num_chunks=getattr(response_result, "ctx_num_chunks", 0),
                context_logits=context_logits,
                stop_string_matched=stop_string_matched,
            )
            if is_final:
                self._records.pop(client_id, None)
            return output
        except Exception as e:
            logger.error(f"Postprocessing error for client {client_id}: {e}\n"
                         f"{traceback.format_exc()}")
            self.end_record(client_id, "postprocessing_error")
            return ErrorResponse(
                client_id=client_id,
                error_msg=f"Postprocessing error: {e}",
                request_id=getattr(inp.rsp, 'request_id', -1),
            )


class PostprocWorker(PostprocProcessor):
    '''
    The worker to postprocess the responses from the executor's await_response.
    '''

    @dataclass
    class Input:
        rsp: Union["tllm.Response", "ResponseWrapper", "ZmqStepResponse",
                   ErrorResponse]

        # The information necessary for creating a GenerationResult in the first Input for each request
        sampling_params: Optional[SamplingParams] = None
        postproc_params: Optional[PostprocParams] = None
        disaggregated_params: Optional["DisaggregatedParams"] = None
        streaming: Optional[bool] = None

    class CompletionDelta(NamedTuple):
        index: int
        text_delta: str
        token_ids_delta: list[int]
        logprobs_delta: Any
        last_text_len: int
        last_token_ids_len: int
        last_logprobs_len: int
        cumulative_logprob: Optional[float]
        prompt_logprobs: Any
        finish_reason: Optional[str]
        stop_reason: Any
        generation_logits: Any
        additional_context_outputs: Any
        additional_generation_outputs: Any
        disaggregated_params: Any
        request_perf_metrics: Any
        wire_prompt_len: int
        wire_prompt_text: Optional[str]
        spec_dec_counters: Any

        @property
        def text_diff(self) -> str:
            return self.text_delta

        @property
        def token_ids_diff(self) -> list[int]:
            return self.token_ids_delta

        @property
        def logprobs_diff(self) -> Any:
            return self.logprobs_delta

    class SequenceOutputs(NamedTuple):
        outputs: tuple[Union["CompletionOutput",
                             "PostprocWorker.CompletionDelta"], ...]
        active_index: int = 0

    class Output(NamedTuple):
        client_id: int
        res: Any
        is_final: bool
        metrics: Optional[dict[str, float]] = None
        request_perf_metrics: Any = None
        disaggregated_params: Any = None
        should_abort: bool = False
        finish_reason: Optional[str] = None
        num_generated_tokens: Optional[int] = None
        decoding_iter: int = 0
        avg_decoded_tokens_per_iter: Optional[float] = None
        cached_tokens: int = 0
        ctx_computed_tokens: int = 0
        ctx_first_begin: int = -1
        ctx_num_chunks: int = 0
        abort_sent: bool = False
        context_logits: Any = None
        stop_string_matched: bool = False
        output_handles: tuple[dict, ...] = ()

    _MAX_LOCALLY_FINISHED_CLIENT_IDS = 1024

    def __init__(
        self,
        pull_pipe_addr: tuple[str, Optional[bytes]],
        push_pipe_addrs: List[tuple[str, Optional[bytes]]],
        tokenizer_dir: str,
        record_creator: Callable[
            ["PostprocWorker.Input", Optional[TransformersTokenizer]], Any],
        post_processor_hook: Optional[str] = None,
    ):
        super().__init__(tokenizer_dir, record_creator, post_processor_hook)
        self._locally_finished_client_ids: OrderedDict[int,
                                                       None] = OrderedDict()
        self._pull_pipe = ZeroMqQueue(address=pull_pipe_addr,
                                      is_async=True,
                                      is_server=False,
                                      name="postprocess_pull_pipe")
        self._push_pipes = [
            ZeroMqQueue(address=addr,
                        is_async=True,
                        is_server=False,
                        socket_type=zmq.PUSH,
                        name=f"postprocess_push_pipe_{i}")
            for i, addr in enumerate(push_pipe_addrs)
        ]
        self._to_stop = asyncio.Event()

    @staticmethod
    def default_record_creator(
        inp: "PostprocWorker.Input", tokenizer: Optional[TransformersTokenizer]
    ) -> "DetokenizedGenerationResultBase":
        from .result import DetokenizedGenerationResultBase
        assert inp.sampling_params is not None
        return DetokenizedGenerationResultBase(
            inp.rsp.client_id,
            sampling_params=inp.sampling_params,
            postproc_params=inp.postproc_params,
            streaming=inp.streaming,
            tokenizer=tokenizer)

    async def _handle_input(
        self, input: "PostprocWorker.Input"
    ) -> tuple[Any, Optional[dict[str, float]], Any, Any] | None:
        return PostprocProcessor._handle_record(self, input,
                                                input.rsp.client_id, None)

    async def _batched_put(self):
        ''' Batched IPC send. '''
        async for batch in self._mainloop():
            if batch is None:
                # notify the dispatch_result coroutine in every frontend to
                # quit
                for pipe in self._push_pipes:
                    await pipe.put_async(None)
                break
            assert isinstance(batch, list)
            batches = ([batch] if len(self._push_pipes) == 1
                       else bucket_responses_by_frontend(
                           batch, len(self._push_pipes)))
            for frontend_id, sub_batch in enumerate(batches):
                if sub_batch:
                    state = IpcSendState()
                    try:
                        await self._push_pipes[frontend_id].put_async(
                            sub_batch, send_state=state)
                    except BaseException:
                        # A queued frame can still arrive after cancellation.
                        first_unsent = frontend_id + int(state.submitted)
                        for unsent in batches[first_unsent:]:
                            for output in unsent:
                                release_undelivered_response(output)
                        raise

    async def _mainloop(self):
        ''' The loop for handle_response and keep producing outputs. '''

        def handle_single_input(
                inp: PostprocWorker.Input,
                batch: list[PostprocWorker.Output | ErrorResponse]) -> None:
            assert isinstance(
                inp, PostprocWorker.Input
            ), f"Expect PostprocWorker.Input, got {type(inp)}."
            client_id = inp.rsp.client_id
            locally_finished = self.__dict__.setdefault(
                "_locally_finished_client_ids", OrderedDict())
            if client_id in locally_finished:
                if inp.sampling_params is not None:
                    locally_finished.pop(client_id, None)
                else:
                    if isinstance(inp.rsp, ErrorResponse):
                        locally_finished.pop(client_id, None)
                        return
                    response_result = inp.rsp.result if is_llm_response(
                        inp.rsp) else None
                    if response_result is None or response_result.is_final:
                        locally_finished.pop(client_id, None)
                    release_undelivered_response(inp.rsp)
                    return
            transferred = False
            try:
                output = self.process(inp, client_id)
                if output is None:
                    return
                batch.append(output)
                transferred = isinstance(output, PostprocWorker.Output)
            finally:
                if not transferred and is_llm_response(inp.rsp):
                    release_undelivered_response(inp.rsp)
            if (isinstance(output, PostprocWorker.Output)
                    and output.is_final and not getattr(
                        getattr(inp.rsp, "result", None), "is_final", True)):
                locally_finished[client_id] = None
                while len(locally_finished
                          ) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                    locally_finished.popitem(last=False)

        while not self._to_stop.is_set():
            batch: list[PostprocWorker.Output | ErrorResponse] = []
            inputs = await self._pull_pipe.get_async()
            pending = iter(inputs if isinstance(inputs, list) else [inputs])
            try:
                for inp in pending:
                    if inp is None:
                        self._to_stop.set()
                        break
                    if isinstance(inp, PackedPostprocDelivery):
                        responses = iter(inp.responses())
                        try:
                            for response in responses:
                                handle_single_input(
                                    PostprocWorker.Input(response,
                                                         streaming=True), batch)
                        finally:
                            for response in responses:
                                release_undelivered_response(response)
                    else:
                        handle_single_input(inp, batch)
            except BaseException:
                # No pipe owns this batch until the yield below.
                for output in batch:
                    release_undelivered_response(output)
                raise
            finally:
                for inp in pending:
                    if isinstance(inp, PackedPostprocDelivery):
                        for response in inp.responses():
                            release_undelivered_response(response)
                    elif isinstance(inp, PostprocWorker.Input):
                        release_undelivered_response(inp.rsp)

            if batch or not self._to_stop.is_set():
                yield batch
            if self._to_stop.is_set():
                yield None
                return

    def start(self):
        ''' Start the workflow in the current thread. '''

        async def main():
            await asyncio.gather(self._batched_put())

        try:
            asyncio.run(main())
        except Exception as e:
            print(traceback.format_exc())
            raise e


@print_traceback_on_error
def postproc_worker_main(feedin_ipc_addr: tuple[str, Optional[bytes]],
                         feedout_ipc_addrs: List[tuple[str, Optional[bytes]]],
                         tokenizer_dir: str,
                         record_creator: Callable,
                         post_processor_hook: Optional[str] = None):
    # Pass the hook import path; PostprocWorker builds it once.
    worker = PostprocWorker(feedin_ipc_addr,
                            feedout_ipc_addrs,
                            tokenizer_dir=tokenizer_dir,
                            record_creator=record_creator,
                            post_processor_hook=post_processor_hook)
    worker.start()
