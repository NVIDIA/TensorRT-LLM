# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import os
import pickle  # nosec B403
import signal
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple,
                    Optional, Union)

import zmq

from .._utils import nvtx_range_debug
from ..bindings import executor as tllm
from ..llmapi.tokenizer import TransformersTokenizer, load_hf_tokenizer
from ..llmapi.utils import print_traceback_on_error
from ..logger import logger
from ..sampling_params import SamplingParams
from .ipc import HmacVerificationError, ZeroMqQueue
from .postprocessor_hook import (end_post_processor_hook,
                                 load_post_processor_hook)
from .request import PostprocArgs, PostprocParams
from .utils import (ErrorResponse, PostprocWorkerConfig,
                    bucket_responses_by_frontend, is_llm_response)

# Re-exported for callers that import PostprocArgs from executor.postproc_worker.
_REEXPORTS = (PostprocArgs, )

if TYPE_CHECKING:
    from ..disaggregated_params import DisaggregatedParams
    from .result import DetokenizedGenerationResultBase, GenerationResult
    from .utils import ResponseWrapper

__all__ = [
    "PackedPostprocBucket",
    "PackedPostprocDelivery",
    "PostprocWorker",
    "PostprocWorkerConfig",
]


def _reconstruct_fast_pp_input_short(rsp):
    inp = PostprocWorker.Input.__new__(PostprocWorker.Input)
    inp.rsp = rsp
    inp.sampling_params = None
    inp.postproc_params = None
    inp.disaggregated_params = None
    inp.streaming = None
    return inp


def _reconstruct_fast_pp_input_full(rsp, sp, pp, dp, streaming):
    inp = PostprocWorker.Input.__new__(PostprocWorker.Input)
    inp.rsp = rsp
    inp.sampling_params = sp
    inp.postproc_params = pp
    inp.disaggregated_params = dp
    inp.streaming = streaming
    return inp


def _reconstruct_packed_bucket(wid, meta, raw_rsps):
    obj = PackedPostprocBucket.__new__(PackedPostprocBucket)
    obj.wid = wid
    obj.meta = meta
    obj.raw_rsps = raw_rsps
    return obj


class PackedPostprocBucket:
    """Pre-bucketed serialized LlmResponse blob sent from non-root ADP ranks to Rank 0."""

    __slots__ = ("wid", "meta", "raw_rsps")

    def __init__(self, wid: int, meta: List[tuple], raw_rsps: bytes):
        self.wid = wid
        self.meta = meta
        self.raw_rsps = raw_rsps

    def __reduce__(self):
        return (_reconstruct_packed_bucket, (self.wid, self.meta,
                                             self.raw_rsps))


def _reconstruct_packed_delivery(raw_rsps, first_params):
    obj = PackedPostprocDelivery.__new__(PackedPostprocDelivery)
    obj.raw_rsps = raw_rsps
    obj.first_params = first_params
    return obj


class PackedPostprocDelivery:
    """Zero-re-pickle passthrough chunk delivered to a PostprocWorker."""

    __slots__ = ("raw_rsps", "first_params")

    def __init__(self, raw_rsps: bytes, first_params: Optional[List[tuple]]):
        self.raw_rsps = raw_rsps
        self.first_params = first_params

    def __reduce__(self):
        return (_reconstruct_packed_delivery, (self.raw_rsps,
                                               self.first_params))


class PostprocWorker:
    '''
    The worker to postprocess the responses from the executor's await_response.
    '''

    @dataclass
    class Input:
        rsp: Union["tllm.Response", "ResponseWrapper"]

        # The information necessary for creating a GenerationResult in the first Input for each request
        sampling_params: Optional[SamplingParams] = None
        postproc_params: Optional[PostprocParams] = None
        disaggregated_params: Optional["DisaggregatedParams"] = None
        streaming: Optional[bool] = None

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

    _MAX_LOCALLY_FINISHED_CLIENT_IDS = 1024

    def __init__(
        self,
        pull_pipe_addr: tuple[str, Optional[bytes]],
        push_pipe_addrs: List[tuple[str, Optional[bytes]]],
        tokenizer_dir: str,
        record_creator: Callable[
            ["PostprocWorker.Input", TransformersTokenizer], Any],
        post_processor_hook: Optional[str] = None,
        direct_pull_hmac: Optional[bytes] = None,
        direct_port_file: Optional[str] = None,
        meta_ipc_addr: Optional[tuple[str, Optional[bytes]]] = None,
    ):
        '''
        Args:
            pull_pipe_addr (tuple[str, Optional[bytes]]): The address and HMAC key of the input IPC.
            push_pipe_addrs: The addresses and HMAC keys of the output IPC
                lanes, one per frontend (a single-element list in
                single-frontend mode).
            tokenizer_dir (str): The directory to load tokenizer.
            record_creator (Callable[["ResponsePostprocessWorker.Input"], Any]): A creator for creating a record for a request.
            result_handler (Optional[Callable[[GenerationResultBase], Any]]): A callback handles the final result.
            post_processor_hook (Optional[str]): Import path of the user post-processing hook; built once and threaded onto each record.
            direct_pull_hmac: Optional HMAC key enabling a TCP PULL endpoint for direct per-ADP-rank response push.
            direct_port_file: Optional path where the bound TCP PULL port is written atomically.
            meta_ipc_addr: Optional local IPC PULL address for pre-registered frontend request metadata (REG_FP).
        '''

        self._records: Dict[int, GenerationResult] = {}
        self._locally_finished_client_ids: OrderedDict[int,
                                                       None] = OrderedDict()
        self._record_creator = record_creator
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
        self._direct_pull_pipe: Optional[ZeroMqQueue] = None
        self._meta_pull_pipe: Optional[ZeroMqQueue] = None
        self._pre_reg_fp: Dict[int, tuple] = {}
        self._pending_direct: Dict[int, list] = {}
        self._fp_sp_table: Dict[int, SamplingParams] = {}
        if direct_pull_hmac is not None and meta_ipc_addr is not None:
            self._direct_pull_pipe = ZeroMqQueue(
                address=("tcp://0.0.0.0:*", direct_pull_hmac),
                is_async=True,
                is_server=True,
                socket_type=zmq.PULL,
                name="postprocess_direct_pull_pipe",
            )
            self._meta_pull_pipe = ZeroMqQueue(
                address=meta_ipc_addr,
                is_async=True,
                is_server=True,
                socket_type=zmq.PULL,
                name="postprocess_meta_pull_pipe",
            )
            if direct_port_file:
                direct_port = self._direct_pull_pipe.address[0].rsplit(":",
                                                                       1)[1]
                tmp_port_file = f"{direct_port_file}.{os.getpid()}.tmp"
                with open(tmp_port_file, "w", encoding="utf-8") as port_handle:
                    port_handle.write(direct_port)
                os.replace(tmp_port_file, direct_port_file)

        # Load the tokenizer and share in all records.
        # Guard against a None tokenizer_dir: transformers'
        # PreTrainedConfig._get_config_dict coerces it via str(None) → "None",
        # which then becomes a HEAD request to huggingface.co/None/...
        self._tokenizer = load_hf_tokenizer(
            tokenizer_dir) if tokenizer_dir is not None else None

        # Build the user post-processing hook once, like the
        # tokenizer above; threaded onto each record in ``_handle_input``.
        self._post_processor_hook = (
            load_post_processor_hook(post_processor_hook)
            if post_processor_hook else None)

    @staticmethod
    def default_record_creator(
            inp: "PostprocWorker.Input", tokenizer: TransformersTokenizer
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
        self, input: Union["PostprocWorker.Input", "ResponseWrapper"]
    ) -> [Any, Optional[dict[str, float]]]:
        ''' Handle a single response from await_response worker. '''
        result = input.rsp.result
        if not isinstance(result, tllm.Result) and (
                result.context_logits is not None
                or result.generation_logits is not None):
            raise ValueError(
                "Context logits or generation logits are not supposed to be "
                "sent to postprocessing workers.")

        with nvtx_range_debug("handle_input",
                              color="yellow",
                              category="Postproc"):
            req_id = input.rsp.client_id
            if req_id not in self._records:
                # TODO: support variant creation later
                self._records[req_id] = self._record_creator(
                    input, self._tokenizer)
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
            if record.outputs:
                perf_metrics = record.outputs[0].request_perf_metrics
                disaggregated_params = record.outputs[0].disaggregated_params
            if postproc_params := record.postproc_params:
                result_handler, args = postproc_params.post_processor, postproc_params.postproc_args
                args.tokenizer = self._tokenizer
                out = result_handler(record, args)
            else:
                # This should only be called in streaming mode, and each time it
                # produces a single output.
                out = record.outputs[0]

            # TODO: Keep only the diff token_ids and text in streaming mode when
            # result_handler is not set
            return out, metrics_dict, perf_metrics, disaggregated_params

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
            if len(self._push_pipes) == 1:
                await self._push_pipes[0].put_async(batch)
                continue
            for frontend_id, sub_batch in enumerate(
                    bucket_responses_by_frontend(batch, len(self._push_pipes))):
                if sub_batch:
                    await self._push_pipes[frontend_id].put_async(sub_batch)

    def _end_record(self, client_id: int, reason: str) -> None:
        """Drop the record of a request that ends without a final response.

        The post-processing hook gets no final chunk for such a request, so it
        is told through its optional ``on_request_end`` instead; otherwise any
        per-request state the hook keeps would live as long as the worker.
        """
        record = self._records.pop(client_id, None)
        if record is not None:
            end_post_processor_hook(self._post_processor_hook, record.id,
                                    reason)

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
            # ErrorResponse has no 'result' attribute; pass it through
            # directly so the proxy handles it via its ErrorResponse path.
            if isinstance(inp.rsp, ErrorResponse):
                batch.append(inp.rsp)
                self._end_record(client_id, "error")
                return
            try:
                response_result = inp.rsp.result if is_llm_response(
                    inp.rsp) else None
                engine_is_final = (response_result.is_final
                                   if response_result else True)
                is_final = engine_is_final
                res, metrics, perf_metrics, disaggregated_params = await self._handle_input(
                    inp)
                record = self._records.get(client_id)
                # A `terminate` verdict forces the record done;
                # honor it so the stream stops and the record is popped without
                # waiting for the engine's own is_final.
                if record is not None and record._done:
                    is_final = True
                should_abort = record._aborted if record else False
                finish_reason = record.outputs[0].finish_reason if (
                    record and record.outputs
                ) else None  # pass this through for _handle_response
                num_generated_tokens = len(record.outputs[0].token_ids) if (
                    record and record.outputs) else None
                batch.append(
                    PostprocWorker.Output(
                        client_id=client_id,
                        res=res,
                        is_final=is_final,
                        metrics=metrics,
                        request_perf_metrics=perf_metrics,
                        disaggregated_params=disaggregated_params,
                        should_abort=should_abort,
                        finish_reason=finish_reason,
                        num_generated_tokens=num_generated_tokens,
                        decoding_iter=getattr(response_result, "decoding_iter",
                                              0),
                        avg_decoded_tokens_per_iter=getattr(
                            response_result, "avg_decoded_tokens_per_iter",
                            None),
                        cached_tokens=getattr(response_result, "cached_tokens",
                                              0),
                        ctx_computed_tokens=getattr(response_result,
                                                    "ctx_computed_tokens", 0),
                        ctx_first_begin=getattr(response_result,
                                                "ctx_first_begin", -1),
                        ctx_num_chunks=getattr(response_result,
                                               "ctx_num_chunks", 0),
                    ))
                if is_final:
                    self._records.pop(client_id, None)
                    if not engine_is_final:
                        locally_finished[client_id] = None
                        locally_finished.move_to_end(client_id)
                        while len(locally_finished
                                  ) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                            locally_finished.popitem(last=False)
            except Exception as e:
                logger.error(
                    f"Postprocessing error for client {client_id}: {e}\n"
                    f"{traceback.format_exc()}")
                batch.append(
                    ErrorResponse(
                        client_id=client_id,
                        error_msg=f"Postprocessing error: {e}",
                        request_id=getattr(inp.rsp, 'request_id', -1),
                    ))
                self._end_record(client_id, "postprocessing_error")

        def _decode_reg_fp(sp, pp, dp, st):
            sp_tbl = self.__dict__.setdefault("_fp_sp_table", {})
            if type(sp) is tuple and sp:
                if sp[0] == "R":
                    sp = sp_tbl[sp[1]]
                elif sp[0] == "D":
                    sp_tbl[sp[1]] = sp[2]
                    sp = sp[2]
            if type(dp) is tuple and dp and dp[0] == "GD":
                from ..disaggregated_params import DisaggregatedParams
                dp = DisaggregatedParams(
                    request_type="generation_only",
                    first_gen_tokens=dp[1],
                    ctx_request_id=dp[2],
                    opaque_state=None,
                    disagg_request_id=dp[3],
                )
            return (sp, pp, dp, st)

        def _maybe_wrap_direct_prompt_logprobs(rsp, sp, prompt_token_ids):
            result = getattr(rsp, "result", None)
            if (sp is None or prompt_token_ids is None
                    or getattr(sp, "prompt_logprobs", None) is None
                    or result is None):
                return rsp
            context_logits = getattr(result, "context_logits", None)
            compact_rows = getattr(result, "context_prompt_logprob_rows", None)
            if context_logits is None and compact_rows is None:
                return rsp
            import torch

            from .logprobs import (LogProbsResult, compute_prompt_logprobs,
                                   prompt_logprobs_from_reduced,
                                   reduce_prompt_logprobs)
            from .utils import ResponseWrapper

            cpp_res = result.get_result()
            if cpp_res is None:
                return rsp
            first_gen_tok = cpp_res.output_token_ids[0][:1]
            if not first_gen_tok:
                return rsp
            shifted_prompt = list(prompt_token_ids[1:]) + list(first_gen_tok)
            simple_fmt = getattr(sp, "prompt_logprobs_simple_format", False)
            if compact_rows is not None:
                rows = torch.cat(compact_rows)
                tail = getattr(result, "context_prompt_last_logprobs", None)
                if rows.shape[0] + 1 == len(
                        shifted_prompt) and tail is not None:
                    reduced_tail = reduce_prompt_logprobs(
                        tail,
                        first_gen_tok,
                        sp.prompt_logprobs,
                        normalized=True,
                    )
                    rows = torch.cat([
                        rows,
                        reduced_tail.to(device=rows.device, dtype=rows.dtype),
                    ])
                    lp = LogProbsResult(prompt=prompt_logprobs_from_reduced(
                        rows, shifted_prompt, sp.prompt_logprobs, simple_fmt))
                    py_res = getattr(result, "_py_result", None)
                    if py_res is not None:
                        if hasattr(py_res, "_context_prompt_logprob_rows"):
                            py_res._context_prompt_logprob_rows = None
                        elif hasattr(py_res, "context_prompt_logprob_rows"):
                            py_res.context_prompt_logprob_rows = None
                        if hasattr(py_res, "_context_prompt_last_logprobs"):
                            py_res._context_prompt_last_logprobs = None
                        elif hasattr(py_res, "context_prompt_last_logprobs"):
                            py_res.context_prompt_last_logprobs = None
                    return ResponseWrapper(rsp, lp)
                return rsp
            lp = compute_prompt_logprobs(
                sp.prompt_logprobs,
                context_logits,
                shifted_prompt,
                simple_prompt_logprobs=simple_fmt,
            )
            if hasattr(rsp, "clear_context_logits"):
                rsp.clear_context_logits()
            py_res = getattr(result, "_py_result", None)
            if py_res is not None and not hasattr(py_res, "_context_logits"):
                if hasattr(py_res, "context_logits"):
                    py_res.context_logits = None
            return ResponseWrapper(rsp, lp)

        async def _handle_direct_rsp(rsp, batch):
            pre_reg = self.__dict__.setdefault("_pre_reg_fp", {})
            pending_map = self.__dict__.setdefault("_pending_direct", {})
            locally_finished = self.__dict__.setdefault(
                "_locally_finished_client_ids", OrderedDict())
            if isinstance(rsp, ErrorResponse):
                batch.append(rsp)
                self._end_record(rsp.client_id, "error")
                pre_reg.pop(rsp.client_id, None)
                pending_map.pop(rsp.client_id, None)
                return
            cid = rsp.client_id
            if cid in self._records or cid in locally_finished:
                await handle_single_input(_reconstruct_fast_pp_input_short(rsp),
                                          batch)
                return
            fp = pre_reg.pop(cid, None)
            if fp is not None:
                sp, pp, dp, st, prompt_ids = fp
                wrapped = _maybe_wrap_direct_prompt_logprobs(
                    rsp, sp, prompt_ids)
                await handle_single_input(
                    _reconstruct_fast_pp_input_full(wrapped, sp, pp, dp, st),
                    batch)
                return
            pending_map.setdefault(cid, []).append(rsp)

        async def _handle_reg_fp_msg(msg, batch):
            pre_reg = self.__dict__.setdefault("_pre_reg_fp", {})
            pending_map = self.__dict__.setdefault("_pending_direct", {})
            if len(msg) >= 7:
                _, cid, sp, pp, dp, st, prompt_ids = msg[:7]
            else:
                _, cid, sp, pp, dp, st = msg
                prompt_ids = None
            dec_sp, dec_pp, dec_dp, dec_st = _decode_reg_fp(sp, pp, dp, st)
            fp = (dec_sp, dec_pp, dec_dp, dec_st, prompt_ids)
            pending = pending_map.pop(cid, None)
            if pending:
                for idx_p, rsp in enumerate(pending):
                    if idx_p == 0 and cid not in self._records:
                        wrapped = _maybe_wrap_direct_prompt_logprobs(
                            rsp, dec_sp, prompt_ids)
                        await handle_single_input(
                            _reconstruct_fast_pp_input_full(
                                wrapped, dec_sp, dec_pp, dec_dp, dec_st), batch)
                    else:
                        await handle_single_input(
                            _reconstruct_fast_pp_input_short(rsp), batch)
            else:
                pre_reg[cid] = fp

        _MAX_META_DRAIN_PER_TURN = 64
        direct_pipe = getattr(self, "_direct_pull_pipe", None)
        meta_pipe = getattr(self, "_meta_pull_pipe", None)
        if direct_pipe is not None and meta_pipe is not None:
            t_leg = asyncio.create_task(self._pull_pipe.get_async())
            t_meta = asyncio.create_task(meta_pipe.get_async())
            t_dir = asyncio.create_task(direct_pipe.get_async())
            try:
                while not self._to_stop.is_set():
                    done, _ = await asyncio.wait(
                        {t_leg, t_meta, t_dir},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    batch = []
                    # Drain pre-registered metadata (REG_FP) with a per-turn bound
                    # BEFORE scheduling the next single t_meta reader task so ready
                    # direct responses or legacy shutdowns are never starved and two
                    # coroutines never read meta_pipe concurrently.
                    if t_meta in done:
                        try:
                            m_in = t_meta.result()
                        except HmacVerificationError as hmac_err:
                            logger.warning(
                                f"PostprocWorker dropped unauthenticated metadata frame: {hmac_err}"
                            )
                            m_in = []
                        for item in (m_in
                                     if isinstance(m_in, list) else [m_in]):
                            if type(item
                                    ) is tuple and item and item[0] == "REG_FP":
                                await _handle_reg_fp_msg(item, batch)
                        drained_meta = 1
                        while (drained_meta < _MAX_META_DRAIN_PER_TURN and
                               getattr(meta_pipe, "socket", None) is not None
                               and meta_pipe.socket.get(zmq.EVENTS)
                               & zmq.POLLIN):
                            try:
                                m_in = await meta_pipe.get_async()
                            except HmacVerificationError as hmac_err:
                                logger.warning(
                                    f"PostprocWorker dropped unauthenticated metadata frame: {hmac_err}"
                                )
                                drained_meta += 1
                                continue
                            for item in (m_in
                                         if isinstance(m_in, list) else [m_in]):
                                if type(item) is tuple and item and item[
                                        0] == "REG_FP":
                                    await _handle_reg_fp_msg(item, batch)
                            drained_meta += 1
                        t_meta = asyncio.create_task(meta_pipe.get_async())
                    if t_dir in done:
                        try:
                            d_in = t_dir.result()
                        except HmacVerificationError as hmac_err:
                            logger.warning(
                                f"PostprocWorker dropped unauthenticated direct frame: {hmac_err}"
                            )
                            d_in = []
                        t_dir = asyncio.create_task(direct_pipe.get_async())
                        for item in (d_in
                                     if isinstance(d_in, list) else [d_in]):
                            if type(item) is PackedPostprocDelivery:
                                for rsp in pickle.loads(
                                        item.raw_rsps):  # nosec B301
                                    await _handle_direct_rsp(rsp, batch)
                            elif type(item) is tuple and item and item[
                                    0] == "REG_FP":
                                await _handle_reg_fp_msg(item, batch)
                            elif isinstance(item, ErrorResponse):
                                await _handle_direct_rsp(item, batch)
                            elif item is not None:
                                await handle_single_input(item, batch)
                    if t_leg in done:
                        try:
                            l_in = t_leg.result()
                        except HmacVerificationError as hmac_err:
                            logger.warning(
                                f"PostprocWorker dropped unauthenticated legacy frame: {hmac_err}"
                            )
                            l_in = []
                        t_leg = asyncio.create_task(self._pull_pipe.get_async())
                        for inp in (l_in if isinstance(l_in, list) else [l_in]):
                            if inp is None:
                                self._to_stop.set()
                                if batch:
                                    yield batch
                                yield None
                                break
                            if type(inp) is PackedPostprocDelivery:
                                rsps = pickle.loads(inp.raw_rsps)  # nosec B301
                                fp_map = dict(inp.first_params
                                              ) if inp.first_params else None
                                for idx, rsp in enumerate(rsps):
                                    if fp_map is not None and idx in fp_map:
                                        sp, pp, dp, st = _decode_reg_fp(
                                            *fp_map[idx])
                                        pp_inp = _reconstruct_fast_pp_input_full(
                                            rsp, sp, pp, dp, st)
                                    else:
                                        pp_inp = _reconstruct_fast_pp_input_short(
                                            rsp)
                                    await handle_single_input(pp_inp, batch)
                                continue
                            await handle_single_input(inp, batch)
                    if batch and not self._to_stop.is_set():
                        yield batch
            finally:
                pending_tasks = []
                for task in (t_leg, t_meta, t_dir):
                    if not task.done():
                        task.cancel()
                        pending_tasks.append(task)
                if pending_tasks:
                    await asyncio.gather(*pending_tasks, return_exceptions=True)
                if hasattr(direct_pipe, "close"):
                    direct_pipe.close()
                if hasattr(meta_pipe, "close"):
                    meta_pipe.close()
            return

        while not self._to_stop.is_set():
            batch = []
            inputs: Optional[List[PostprocWorker.Input]
                             | PostprocWorker.
                             Input] = await self._pull_pipe.get_async()

            if not isinstance(inputs, list):
                inputs = [inputs]

            for inp in inputs:
                if inp is None:
                    self._to_stop.set()
                    yield None
                    break
                if type(inp) is PackedPostprocDelivery:
                    rsps = pickle.loads(inp.raw_rsps)  # nosec B301
                    fp_map = dict(
                        inp.first_params) if inp.first_params else None
                    for idx, rsp in enumerate(rsps):
                        if fp_map is not None and idx in fp_map:
                            sp, pp, dp, st = _decode_reg_fp(*fp_map[idx])
                            pp_inp = _reconstruct_fast_pp_input_full(
                                rsp, sp, pp, dp, st)
                        else:
                            pp_inp = _reconstruct_fast_pp_input_short(rsp)
                        await handle_single_input(pp_inp, batch)
                    continue
                await handle_single_input(inp, batch)

            yield batch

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
    spec_raw = os.environ.pop("TLLM_OFFNODE_PPW_SPEC", None)
    if not spec_raw:
        raise RuntimeError(
            "TLLM_OFFNODE_PPW_SPEC is required for offloaded PostprocWorker")
    spec = json.loads(spec_raw)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))

    feedin_addr = (spec["feedin_addr"], bytes.fromhex(spec["feedin_hmac"]))
    feedout_addrs = [(addr, bytes.fromhex(hkey))
                     for addr, hkey in spec["feedout_addrs"]]
    direct_hmac = (bytes.fromhex(spec["direct_pull_hmac"])
                   if spec.get("direct_pull_hmac") else None)
    meta_addr = ((spec["meta_ipc_addr"],
                  direct_hmac) if spec.get("meta_ipc_addr") else None)
    worker = PostprocWorker(
        feedin_addr,
        feedout_addrs,
        tokenizer_dir=spec["tokenizer_dir"],
        record_creator=PostprocWorker.default_record_creator,
        post_processor_hook=spec.get("post_processor_hook"),
        direct_pull_hmac=direct_hmac,
        direct_port_file=spec.get("direct_port_file"),
        meta_ipc_addr=meta_addr,
    )
    ready_fd = os.environ.pop("TLLM_PPW_READY_FD", None)
    if ready_fd:
        fd = int(ready_fd)
        os.write(fd, b"R")
        os.close(fd)
    worker.start()
