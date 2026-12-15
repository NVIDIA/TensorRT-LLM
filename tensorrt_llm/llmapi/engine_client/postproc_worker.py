# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import os
import signal
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from typing import (TYPE_CHECKING, Any, Callable, List, NamedTuple, Optional,
                    Union)

import zmq
import zmq.asyncio

from ..._utils import nvtx_range_debug
from ...bindings import executor as tllm
# yapf: disable
from ...executor.direct_postproc import (FRAME_DIRECT_RESPONSES,
                                         _estimate_batch_bytes,
                                         assert_non_wildcard_tcp_endpoint,
                                         decode_reg_fp_dp, decode_response_item,
                                         unpack_direct_frame,
                                         wrap_direct_postproc_response,
                                         write_private_text)
# yapf: enable
from ...executor.ipc import HmacVerificationError, ZeroMqQueue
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
    """Stateful response transformation shared by IPC workers and frontend shards."""

    def __init__(
        self,
        tokenizer_dir: Optional[str],
        record_creator: Callable[
            ["PostprocWorker.Input", Optional[TransformersTokenizer]], Any],
        post_processor_hook: Optional[str] = None,
        *,
        allow_logits: bool = False,
    ) -> None:
        self._records: dict[int, DetokenizedGenerationResultBase] = {}
        self._record_creator = record_creator
        self._allow_logits = allow_logits
        # Load the tokenizer and share in all records.
        # Guard against a None tokenizer_dir: transformers'
        # PreTrainedConfig._get_config_dict coerces it via str(None) → "None",
        # which then becomes a HEAD request to huggingface.co/None/...
        self._tokenizer = load_hf_tokenizer(
            tokenizer_dir) if tokenizer_dir is not None else None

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
                    self._records[
                        req_id]._disaggregated_params = input.disaggregated_params

            record = self._records[req_id]
            record._handle_response(input.rsp)  # inplace
            # Left the result_handler determine the final output dtype.
            # NOTE: This will change the CompletionOutput._postprocess_result
            metrics_dict = record.metrics_dict
            perf_metrics = None
            disaggregated_params = None
            outputs = record.outputs if record.postproc_params else record._outputs
            if outputs:
                perf_metrics = outputs[0].request_perf_metrics
                disaggregated_params = outputs[0].disaggregated_params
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
                out = (outputs[0] if len(outputs) == 1 else
                       PostprocWorker.SequenceOutputs(tuple(outputs)))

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
            processed = self._handle_record(inp, client_id, request)
            if processed is None:
                return None
            res, metrics, perf_metrics, disaggregated_params = processed
            record = self._records.get(client_id)
            # A `terminate` verdict forces the record done;
            # honor it so the stream stops and the record is popped without
            # waiting for the engine's own is_final.
            if record is not None and record._done:
                is_final = True
            should_abort = record._aborted if record else False
            outputs = []
            if record is not None:
                outputs = record.outputs if record.postproc_params else record._outputs
            finish_reason = outputs[0].finish_reason if outputs else None
            num_generated_tokens = outputs[0].length if outputs else None
            context_logits = (record._context_logits if record is not None
                              and getattr(self, "_allow_logits", False) else
                              None)
            output = PostprocWorker.Output(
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
            )
            if is_final:
                self._records.pop(client_id, None)
            return output
        except Exception as e:
            logger.error(f"Postprocessing error for client {client_id}: {e}\n"
                         f"{traceback.format_exc()}")
            self.end_record(client_id, "postprocessing_error")
            raw_res = inp.rsp.result if is_llm_response(inp.rsp) else None
            non_final = raw_res is not None and not getattr(
                raw_res, "is_final", True)
            return ErrorResponse(
                client_id=client_id,
                error_msg=f"Postprocessing error: {e}",
                request_id=getattr(inp.rsp, 'request_id', -1),
                should_abort=non_final,
            )


def _fast_pp_input(rsp, sp=None, pp=None, dp=None, streaming=None):
    inp = PostprocWorker.Input.__new__(PostprocWorker.Input)
    inp.rsp, inp.sampling_params, inp.postproc_params = rsp, sp, pp
    inp.disaggregated_params, inp.streaming = dp, streaming
    return inp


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

    _MAX_LOCALLY_FINISHED_CLIENT_IDS = 1024
    _MAX_PENDING_DIRECT_JOINS = 65536
    _MAX_PENDING_CHUNKS_PER_CLIENT = 1024
    _MAX_PENDING_DIRECT_BYTES = 128 * 1024 * 1024

    def __init__(
        self,
        pull_pipe_addr: tuple[str, Optional[bytes]],
        push_pipe_addrs: List[tuple[str, Optional[bytes]]],
        tokenizer_dir: str,
        record_creator: Callable[
            ["PostprocWorker.Input", Optional[TransformersTokenizer]], Any],
        post_processor_hook: Optional[str] = None,
        direct_pull_hmac: Optional[bytes] = None,
        direct_bind_ip: Optional[str] = None,
        direct_port_file: Optional[str] = None,
        meta_ipc_addr: Optional[tuple[str, Optional[bytes]]] = None,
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
        self._direct_pull_ctx = self._direct_pull_sock = None
        self._direct_pull_hmac = self._direct_pull_endpoint = None
        self._meta_pull_pipe: Optional[ZeroMqQueue] = None
        self._pre_reg_fp: OrderedDict[int, tuple] = OrderedDict()
        self._pending_direct: OrderedDict[int, list] = OrderedDict()
        self._pending_direct_bytes: int = 0
        self._pending_direct_client_bytes: dict[int, int] = {}
        self._direct_errored_cids: OrderedDict[int, bool] = OrderedDict()
        self._direct_return_perf_metrics: set[int] = set()
        if direct_pull_hmac is not None and meta_ipc_addr is not None:
            if not direct_bind_ip:
                raise ValueError("direct_bind_ip must be a non-wildcard IPv4")
            ep = f"tcp://{direct_bind_ip}:*"
            assert_non_wildcard_tcp_endpoint(ep)
            try:
                self._direct_pull_ctx = zmq.asyncio.Context()
                self._direct_pull_sock = self._direct_pull_ctx.socket(zmq.PULL)
                self._direct_pull_sock.setsockopt(zmq.RCVHWM, 4096)
                self._direct_pull_sock.bind(ep)
                self._direct_pull_endpoint = (
                    self._direct_pull_sock.getsockopt_string(zmq.LAST_ENDPOINT))
                self._direct_pull_hmac = direct_pull_hmac
                self._meta_pull_pipe = ZeroMqQueue(
                    address=meta_ipc_addr,
                    is_async=True,
                    is_server=True,
                    socket_type=zmq.PULL,
                    name="postprocess_meta_pull_pipe")
                if direct_port_file:
                    write_private_text(
                        direct_port_file,
                        self._direct_pull_endpoint.rsplit(":", 1)[1])
            except Exception:
                self._close_direct_pipes()
                raise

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

    def _close_direct_pipes(self) -> None:
        if self._direct_pull_sock is not None:
            self._direct_pull_sock.setsockopt(zmq.LINGER, 0)
            self._direct_pull_sock.close()
            self._direct_pull_sock = None
        if self._direct_pull_ctx is not None:
            self._direct_pull_ctx.term()
            self._direct_pull_ctx = None
        if self._meta_pull_pipe is not None:
            if self._meta_pull_pipe.socket is not None:
                self._meta_pull_pipe.socket.setsockopt(zmq.LINGER, 0)
            self._meta_pull_pipe.close()
            self._meta_pull_pipe = None

    def _release_pending_direct_bytes(self, client_id: int) -> None:
        freed = self._pending_direct_client_bytes.pop(client_id, 0)
        if freed:
            self._pending_direct_bytes = max(0,
                                             self._pending_direct_bytes - freed)

    def _cleanup_direct_client(self,
                               client_id: int,
                               *,
                               mark_errored: bool = False,
                               mark_locally_finished: bool = False) -> None:
        self._pre_reg_fp.pop(client_id, None)
        self._pending_direct.pop(client_id, None)
        self._release_pending_direct_bytes(client_id)
        self._direct_return_perf_metrics.discard(client_id)
        if mark_errored:
            self._direct_errored_cids[client_id] = True
            self._direct_errored_cids.move_to_end(client_id)
            while len(self._direct_errored_cids
                      ) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                self._direct_errored_cids.popitem(last=False)
        if mark_locally_finished:
            lf = self.__dict__.setdefault("_locally_finished_client_ids",
                                          OrderedDict())
            lf[client_id] = None
            lf.move_to_end(client_id)
            while len(lf) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                lf.popitem(last=False)

    async def _batched_put(self):
        ''' Batched IPC send. '''
        gen = self._mainloop()
        try:
            async for batch in gen:
                if batch is None:
                    # notify the dispatch_result coroutine in every frontend to
                    # quit
                    for pipe in self._push_pipes:
                        await pipe.put_async(None)
                    break
                assert isinstance(batch, list)
                if len(self._push_pipes) == 1:
                    await self._push_pipes[0].put_async(batch)
                    continue
                for frontend_id, sub_batch in enumerate(
                        bucket_responses_by_frontend(batch,
                                                     len(self._push_pipes))):
                    if sub_batch:
                        await self._push_pipes[frontend_id].put_async(sub_batch)
        finally:
            await gen.aclose()

    async def _mainloop(self):
        ''' The loop for handle_response and keep producing outputs. '''

        async def handle_single_input(inp: PostprocWorker.Input,
                                      batch: List[PostprocWorker.Output]):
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
                    return
            output = self.process(inp, client_id)
            if output is None:
                return
            batch.append(output)
            if isinstance(output, ErrorResponse):
                raw_res = (getattr(inp.rsp, "result", None)
                           if is_llm_response(inp.rsp) else None)
                non_final = (raw_res is not None
                             and not getattr(raw_res, "is_final", True))
                self._cleanup_direct_client(client_id,
                                            mark_errored=True,
                                            mark_locally_finished=non_final)
            elif isinstance(output, PostprocWorker.Output) and output.is_final:
                self._direct_return_perf_metrics.discard(client_id)
                if not getattr(getattr(inp.rsp, "result", None), "is_final",
                               True):
                    locally_finished[client_id] = None
                    locally_finished.move_to_end(client_id)
                    while len(locally_finished
                              ) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                        locally_finished.popitem(last=False)

        if self._direct_pull_sock is not None and self._meta_pull_pipe is not None:
            direct_gen = self._direct_mainloop(handle_single_input)
            try:
                async for batch in direct_gen:
                    yield batch
            finally:
                await direct_gen.aclose()
            return

        while not self._to_stop.is_set():
            batch = []
            try:
                inputs: Optional[List[PostprocWorker.Input]
                                 | PostprocWorker.
                                 Input] = await self._pull_pipe.get_async()
            except HmacVerificationError as exc:
                logger.warning(f"Dropped invalid postproc frame: {exc}")
                continue

            if not isinstance(inputs, list):
                inputs = [inputs]

            for inp in inputs:
                if inp is None:
                    self._to_stop.set()
                    yield None
                    break
                await handle_single_input(inp, batch)

            yield batch

    async def _direct_mainloop(self, handle_input):
        sock, meta, key = (self._direct_pull_sock, self._meta_pull_pipe,
                           self._direct_pull_hmac)
        assert sock is not None and meta is not None and key is not None

        async def _on_rsp(rsp, batch):
            if isinstance(rsp, ErrorResponse):
                batch.append(rsp)
                self.end_record(rsp.client_id, "error")
                self._cleanup_direct_client(rsp.client_id, mark_errored=True)
                return
            cid = rsp.client_id
            if cid in self._records or cid in self._locally_finished_client_ids:
                w = wrap_direct_postproc_response(
                    rsp, None, None, cid in self._direct_return_perf_metrics)
                await handle_input(_fast_pp_input(w), batch)
                if isinstance(w, ErrorResponse):
                    non_final = not getattr(getattr(rsp, "result", None),
                                            "is_final", True)
                    self._cleanup_direct_client(cid,
                                                mark_errored=True,
                                                mark_locally_finished=non_final)
            elif (fp := self._pre_reg_fp.pop(cid, None)) is not None:
                sp, pp, dp, st, pids = fp
                pm = bool(getattr(sp, "return_perf_metrics", False))
                if pm:
                    self._direct_return_perf_metrics.add(cid)
                w = wrap_direct_postproc_response(rsp, sp, pids, pm)
                if isinstance(w, ErrorResponse):
                    await handle_input(_fast_pp_input(w), batch)
                    non_final = not getattr(getattr(rsp, "result", None),
                                            "is_final", True)
                    self._cleanup_direct_client(cid,
                                                mark_errored=True,
                                                mark_locally_finished=non_final)
                else:
                    await handle_input(_fast_pp_input(w, sp, pp, dp, st), batch)
            else:
                pend_list = self._pending_direct.setdefault(cid, [])
                if len(pend_list) >= self._MAX_PENDING_CHUNKS_PER_CLIENT:
                    logger.error(
                        f"PostprocWorker pending direct chunk cap "
                        f"({self._MAX_PENDING_CHUNKS_PER_CLIENT}) exceeded for "
                        f"unmatched client {cid}; aborting request")
                    batch.append(
                        ErrorResponse(
                            cid,
                            "PostprocWorker pending direct chunk capacity exceeded",
                            getattr(rsp, "request_id", -1),
                            should_abort=True,
                        ))
                    self._cleanup_direct_client(cid,
                                                mark_errored=True,
                                                mark_locally_finished=True)
                    return
                chunk_bytes = max(1, _estimate_batch_bytes([(0, rsp)]))
                if chunk_bytes > self._MAX_PENDING_DIRECT_BYTES:
                    logger.error(
                        f"PostprocWorker pending direct byte cap "
                        f"({self._MAX_PENDING_DIRECT_BYTES}B) exceeded by single "
                        f"chunk ({chunk_bytes}B) for client {cid}; aborting request"
                    )
                    batch.append(
                        ErrorResponse(
                            cid,
                            "PostprocWorker pending direct byte capacity exceeded",
                            getattr(rsp, "request_id", -1),
                            should_abort=True,
                        ))
                    self._cleanup_direct_client(cid,
                                                mark_errored=True,
                                                mark_locally_finished=True)
                    return
                pend_list.append(rsp)
                self._pending_direct.move_to_end(cid)
                self._pending_direct_client_bytes[cid] = (
                    self._pending_direct_client_bytes.get(cid, 0) + chunk_bytes)
                self._pending_direct_bytes += chunk_bytes
                while (len(
                        self._pending_direct) > self._MAX_PENDING_DIRECT_JOINS
                       or self._pending_direct_bytes
                       > self._MAX_PENDING_DIRECT_BYTES):
                    evicted_cid, evicted_rsps = self._pending_direct.popitem(
                        last=False)
                    self._release_pending_direct_bytes(evicted_cid)
                    evicted_rid = (getattr(evicted_rsps[0], "request_id", -1)
                                   if evicted_rsps else -1)
                    logger.error(
                        f"PostprocWorker pending direct response cap "
                        f"({self._MAX_PENDING_DIRECT_JOINS} clients / "
                        f"{self._MAX_PENDING_DIRECT_BYTES}B) exceeded; "
                        f"aborting oldest unmatched client {evicted_cid}")
                    batch.append(
                        ErrorResponse(
                            evicted_cid,
                            "PostprocWorker pending direct join capacity exceeded",
                            evicted_rid,
                            should_abort=True,
                        ))
                    self._cleanup_direct_client(evicted_cid,
                                                mark_errored=True,
                                                mark_locally_finished=True)

        async def _on_meta(m_in, batch):
            for it in (m_in if isinstance(m_in, list) else [m_in]):
                if type(it) is not tuple or not it:
                    continue
                if it[0] == "DEREG_FP" and len(it) >= 2:
                    self._cleanup_direct_client(int(it[1]), mark_errored=True)
                    continue
                if it[0] != "REG_FP":
                    continue
                _, cid, sp, pp, dp, st = it[:6]
                if self._direct_errored_cids.pop(cid, False):
                    self._pending_direct.pop(cid, None)
                    self._release_pending_direct_bytes(cid)
                    continue
                dp, pids = decode_reg_fp_dp(dp), it[6] if len(it) > 6 else None
                pend = self._pending_direct.pop(cid, None)
                self._release_pending_direct_bytes(cid)
                if not pend:
                    self._pre_reg_fp[cid] = (sp, pp, dp, st, pids)
                    self._pre_reg_fp.move_to_end(cid)
                    while len(
                            self._pre_reg_fp) > self._MAX_PENDING_DIRECT_JOINS:
                        evicted_cid, _ = self._pre_reg_fp.popitem(last=False)
                        logger.error(
                            f"PostprocWorker pre-registered metadata cap "
                            f"({self._MAX_PENDING_DIRECT_JOINS}) exceeded; "
                            f"aborting oldest unmatched client {evicted_cid}")
                        batch.append(
                            ErrorResponse(
                                evicted_cid,
                                "PostprocWorker pending metadata capacity exceeded",
                                -1,
                                should_abort=True,
                            ))
                        self._cleanup_direct_client(evicted_cid,
                                                    mark_errored=True,
                                                    mark_locally_finished=True)
                    continue
                pm = bool(getattr(sp, "return_perf_metrics", False))
                if pm:
                    self._direct_return_perf_metrics.add(cid)
                for i, rsp in enumerate(pend):
                    f = i == 0 and cid not in self._records
                    w = wrap_direct_postproc_response(rsp, sp if f else None,
                                                      pids if f else None, pm)
                    if isinstance(w, ErrorResponse):
                        await handle_input(_fast_pp_input(w), batch)
                        non_final = not getattr(getattr(rsp, "result", None),
                                                "is_final", True)
                        self._cleanup_direct_client(
                            cid,
                            mark_errored=True,
                            mark_locally_finished=non_final)
                        break
                    inp = (_fast_pp_input(w, sp, pp, dp, st)
                           if f else _fast_pp_input(w))
                    await handle_input(inp, batch)

        async def _dispatch_direct(raw, batch):
            try:
                ft, body = unpack_direct_frame(raw, key)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Dropped invalid direct frame: {exc}")
                return
            if ft != FRAME_DIRECT_RESPONSES or not isinstance(body, list):
                return
            for enc in body:
                try:
                    rsp = decode_response_item(enc)[1]
                except Exception as exc:
                    logger.warning(f"Dropped invalid direct item: {exc}")
                    continue
                try:
                    await _on_rsp(rsp, batch)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        f"Failed handling direct response item: {exc}")

        t_leg = asyncio.create_task(self._pull_pipe.get_async())
        t_meta = asyncio.create_task(meta.get_async())
        t_dir: asyncio.Future[Any] = asyncio.ensure_future(sock.recv())
        try:
            while not self._to_stop.is_set():
                done, _ = await asyncio.wait(
                    {t_leg, t_meta, t_dir}, return_when=asyncio.FIRST_COMPLETED)
                batch = []
                if t_meta in done:
                    try:
                        await _on_meta(t_meta.result(), batch)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(f"Dropped invalid meta frame: {exc}")
                    for _ in range(63):
                        if meta.socket is None:
                            break
                        try:
                            raw_m = zmq.Socket.recv(meta.socket,
                                                    flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        except Exception as exc:
                            logger.warning(
                                f"Meta socket non-blocking recv error: {exc}")
                            break
                        try:
                            await _on_meta(meta._parse_data(raw_m), batch)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.warning(f"Dropped invalid meta frame: {exc}")
                    t_meta = asyncio.create_task(meta.get_async())
                if t_dir in done:
                    try:
                        first_raw = t_dir.result()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            f"Direct socket recv error (dropping): {exc}")
                    else:
                        await _dispatch_direct(first_raw, batch)
                        for _ in range(63):
                            try:
                                extra_raw = zmq.Socket.recv(sock,
                                                            flags=zmq.NOBLOCK)
                            except zmq.Again:
                                break
                            except Exception as exc:
                                logger.warning(
                                    f"Direct socket non-blocking recv error: {exc}"
                                )
                                break
                            await _dispatch_direct(extra_raw, batch)
                    t_dir = asyncio.ensure_future(sock.recv())
                if t_leg in done:
                    try:
                        l_in = t_leg.result()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(f"Dropped invalid legacy frame: {exc}")
                        l_in = []
                    saw_stop = False
                    for inp in (l_in if isinstance(l_in, list) else [l_in]):
                        if inp is None:
                            saw_stop = True
                            self._to_stop.set()
                            if batch:
                                yield batch
                            yield None
                            break
                        await handle_input(inp, batch)
                    if saw_stop:
                        return
                    t_leg = asyncio.create_task(self._pull_pipe.get_async())
                if batch and not self._to_stop.is_set():
                    yield batch
        finally:
            pending_tasks = []
            for t in (t_leg, t_meta, t_dir):
                if not t.done():
                    t.cancel()
                    pending_tasks.append(t)
                elif not t.cancelled():
                    t.exception()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            self._close_direct_pipes()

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


def _run_offnode_postproc_worker() -> None:
    """Entrypoint for an offloaded PostprocWorker spawned on the coordinator node."""
    if ppid_raw := os.environ.pop("TLLM_OFFLOAD_PARENT_PID", None):
        from ...executor.direct_postproc import arm_parent_death_signal
        arm_parent_death_signal(int(ppid_raw))
    if not (spec_raw := os.environ.pop("TLLM_OFFNODE_PPW_SPEC", None)):
        raise RuntimeError("TLLM_OFFNODE_PPW_SPEC is required")
    spec = json.loads(spec_raw)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    d_hmac = bytes.fromhex(
        spec["direct_pull_hmac"]) if spec.get("direct_pull_hmac") else None
    m_hmac = bytes.fromhex(
        spec["meta_hmac"]) if spec.get("meta_hmac") else d_hmac
    worker = PostprocWorker(
        (spec["feedin_addr"], bytes.fromhex(spec["feedin_hmac"])),
        [(a, bytes.fromhex(k)) for a, k in spec["feedout_addrs"]],
        tokenizer_dir=spec["tokenizer_dir"],
        record_creator=PostprocWorker.default_record_creator,
        post_processor_hook=spec.get("post_processor_hook"),
        direct_pull_hmac=d_hmac,
        direct_bind_ip=spec.get("direct_bind_ip"),
        direct_port_file=spec.get("direct_port_file"),
        meta_ipc_addr=(spec["meta_ipc_addr"],
                       m_hmac) if spec.get("meta_ipc_addr") else None,
    )
    if ready_fd := os.environ.pop("TLLM_PPW_READY_FD", None):
        os.write(int(ready_fd), b"R")
        os.close(int(ready_fd))
    worker.start()
