# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import os
import secrets
import signal
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from typing import (TYPE_CHECKING, Any, Awaitable, Callable, List, NamedTuple,
                    Optional, Union)

import zmq
import zmq.asyncio

from ..._utils import nvtx_range_debug
from ...bindings import executor as tllm
# yapf: disable
from ...executor._direct_codec import (FRAME_DIRECT_ACK, FRAME_DIRECT_RESPONSES,
                                       decode_reg_fp_dp, decode_response_item,
                                       is_terminal_response, pack_direct_frame,
                                       peek_direct_item_envelope,
                                       response_item_sequence,
                                       unpack_direct_frame,
                                       unpack_reg_fp_prompt_ids,
                                       wrap_direct_postproc_response)
from ...executor._offload_session import (OFFLOAD_REMOTE_ZMQ_HWM,
                                          assert_non_wildcard_tcp_endpoint,
                                          configure_feedin_client,
                                          offload_tcp_keepalive_socket_options,
                                          write_private_text)
# yapf: enable
from ...executor.ipc import HmacVerificationError, ZeroMqQueue
from ...executor.packed_postproc import PackedPostprocDelivery
from ...executor.request import PostprocArgs, PostprocParams
from ...executor.utils import (ErrorResponse, PostprocWorkerConfig,
                               bucket_responses_by_frontend, get_attach_epoch,
                               get_frontend_id, is_llm_response)
from ...logger import logger
from ...sampling_params import SamplingParams
from ..tokenizer import TransformersTokenizer, load_hf_tokenizer
from ..utils import print_traceback_on_error
from ._offload_output import FrontendOutput, OffloadNotReadyError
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
        tokenizer: Optional[TransformersTokenizer] = None,
        trust_remote_code: Optional[bool] = None,
    ) -> None:
        self._records: dict[int, DetokenizedGenerationResultBase] = {}
        self._record_creator = record_creator
        self._allow_logits = allow_logits
        # An attached gRPC frontend already owns a configured tokenizer.
        if tokenizer is not None or tokenizer_dir is None:
            self._tokenizer = tokenizer
        elif trust_remote_code is None:
            self._tokenizer = load_hf_tokenizer(tokenizer_dir)
        else:
            self._tokenizer = load_hf_tokenizer(
                tokenizer_dir, trust_remote_code=bool(trust_remote_code))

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
                stop_string_matched=stop_string_matched,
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


@dataclass(slots=True)
class _DirectMetadata:
    """Per-request state retained between a PPW grant and the terminal chunk."""

    first: Optional[tuple]
    return_metrics: bool
    prompt_params: Any = None
    prompt_ids: Any = None
    scored: Optional[set[int]] = None
    candidates: int = 1
    next_sequence: int = 1

    @classmethod
    def from_registration(cls, sp, pp, dp, streaming, packed_ids=None):
        state = cls((sp, pp, decode_reg_fp_dp(dp), streaming),
                    bool(getattr(sp, "return_perf_metrics", False)))
        if packed_ids is not None and getattr(sp, "prompt_logprobs",
                                              None) is not None:
            state.prompt_params = sp
            state.prompt_ids = unpack_reg_fp_prompt_ids(packed_ids)
            state.scored = set()
            if not getattr(sp, "use_beam_search", False):
                n = getattr(sp, "best_of", None) or getattr(sp, "n", 1)
                state.candidates = max(1, int(n or 1))
        return state

    def prepare_input(self, rsp):
        first, self.first = self.first, None
        wrapped = wrap_direct_postproc_response(rsp,
                                                self.prompt_params,
                                                self.prompt_ids,
                                                self.return_metrics,
                                                scored_seq_indices=self.scored)
        if self.scored is not None and len(self.scored) >= self.candidates:
            self.prompt_ids = self.prompt_params = self.scored = None
        if isinstance(wrapped, ErrorResponse):
            return wrapped
        return _fast_pp_input(wrapped, *
                              first) if first else _fast_pp_input(wrapped)


class _PostprocRouter:
    """Two-frame DEALER messages with one asynchronous wait per receive burst."""

    def __init__(self, sock: zmq.asyncio.Socket):
        self._sock = sock

    async def receive(self) -> tuple[bytes, bytes]:
        identity, frame = await self._sock.recv_multipart()
        return identity, frame

    def drain(self, completed: Optional[asyncio.Future[Any]]):
        """Include any async receive that won a race with shutdown."""
        if completed is not None and not completed.cancelled():
            try:
                yield completed.result()
            except Exception as exc:
                logger.warning(f"Dropped invalid postprocessing frame: {exc}")
        # Call the base methods on the asyncio socket. recv_multipart and
        # send_multipart otherwise dispatch to async methods and create Futures.
        for _ in range(63):
            try:
                identity = zmq.Socket.recv(self._sock, flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if not self._sock.getsockopt(zmq.RCVMORE):
                continue
            frame = zmq.Socket.recv(self._sock, flags=zmq.NOBLOCK)
            if not self._sock.getsockopt(zmq.RCVMORE):
                yield identity, frame
                continue
            while self._sock.getsockopt(zmq.RCVMORE):
                zmq.Socket.recv(self._sock, flags=zmq.NOBLOCK)

    def reply(self, identity: bytes, frame: bytes) -> None:
        try:
            zmq.Socket.send(self._sock,
                            identity,
                            flags=zmq.NOBLOCK | zmq.SNDMORE)
            zmq.Socket.send(self._sock, frame, flags=zmq.NOBLOCK)
        except zmq.ZMQError as exc:
            # The sender retains the outstanding request until ACK or timeout.
            logger.warning(f"Postprocessing reply failed: {exc}")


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

    _MAX_LOCALLY_FINISHED_CLIENT_IDS = 1024
    _MAX_REGISTRATIONS = 65536
    _direct_pull_sock: Optional[zmq.asyncio.Socket] = None
    _coordinator_managed: bool = False
    _feedin_epoch: Optional[int] = None
    _shutdown_drain_grace_s: float = 5.0
    _on_feedin_ready: Optional[Callable[[], None]] = None
    _feedin_ready_fired: bool = False
    _startup_batch: Any = None
    _hard_stop: bool = False
    _legacy_close_drain_s: float = 5.0

    _PUSH_PIPE_SNDHWM = OFFLOAD_REMOTE_ZMQ_HWM
    _PUSH_PIPE_SNDTIMEO_MS = 5000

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
        trust_remote_code: Optional[bool] = None,
        coordinator_managed: bool = False,
        shutdown_drain_grace_s: float = 5.0,
        on_feedin_ready: Optional[Callable[[], None]] = None,
        ppw_index: Optional[int] = None,
        launcher_heartbeat_interval_s: float = 0.3,
        feedin_epoch: Optional[int] = None,
    ):
        super().__init__(tokenizer_dir,
                         record_creator,
                         post_processor_hook,
                         trust_remote_code=trust_remote_code)
        self._locally_finished_client_ids: OrderedDict[int,
                                                       None] = OrderedDict()
        self._coordinator_managed = bool(coordinator_managed)
        self._shutdown_drain_grace_s = float(shutdown_drain_grace_s)
        self._on_feedin_ready = on_feedin_ready
        self._feedin_ready_fired = False
        self._startup_batch = None
        self._ppw_index = ppw_index
        self._launcher_heartbeat_interval_s = float(
            launcher_heartbeat_interval_s)
        self._ppw_instance_id = secrets.token_hex(8)
        self._pull_pipe_is_remote = pull_pipe_addr[0].startswith("tcp://")
        pull_opts: Optional[dict[int, int]] = None
        if self._pull_pipe_is_remote:
            pull_opts = {
                zmq.RCVHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                zmq.SNDHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                **offload_tcp_keepalive_socket_options(),
            }
        self._pull_pipe: Optional[ZeroMqQueue] = ZeroMqQueue(
            address=pull_pipe_addr,
            is_async=True,
            is_server=False,
            socket_options=pull_opts,
            name="postprocess_pull_pipe")
        self._feedin_epoch = feedin_epoch
        if feedin_epoch is not None:
            if not self._pull_pipe_is_remote or not pull_pipe_addr[1]:
                raise ValueError("Offloaded PPW requires a TCP feed-in and key")
            configure_feedin_client(self._pull_pipe.socket, pull_pipe_addr[1],
                                    feedin_epoch)
        self._push_pipes = [
            ZeroMqQueue(
                address=addr,
                is_async=True,
                is_server=False,
                socket_type=zmq.PUSH,
                socket_options={
                    zmq.SNDHWM:
                    self._PUSH_PIPE_SNDHWM,
                    zmq.SNDTIMEO:
                    self._PUSH_PIPE_SNDTIMEO_MS,
                    **(offload_tcp_keepalive_socket_options()
                       if addr[0].startswith("tcp://") else {}),
                } if coordinator_managed else None,
                name=f"postprocess_push_pipe_{i}")
            for i, addr in enumerate(push_pipe_addrs)
        ]
        self._to_stop = asyncio.Event()
        self._to_drain = asyncio.Event()
        self._hard_stop = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._legacy_close_drain_s: float = 5.0
        self._direct_pull_ctx = self._direct_pull_sock = None
        self._direct_pull_hmac = self._direct_pull_endpoint = None
        self._meta_pull_pipe: Optional[ZeroMqQueue] = None
        self._direct_metadata: dict[int, _DirectMetadata] = {}
        self._direct_errored_cids: OrderedDict[int, str] = OrderedDict()
        self._direct_dereg_cids: OrderedDict[int, bool] = OrderedDict()
        self._retired_frontend_epochs: set[tuple[int, int]] = set()
        self._launcher_push_monitor: Optional[Any] = None
        self._launcher_push_disconnected: bool = False
        self._recent_launcher0_final_cids: OrderedDict[int,
                                                       None] = OrderedDict()
        if direct_pull_hmac is not None and meta_ipc_addr is not None:
            if not direct_bind_ip:
                raise ValueError("direct_bind_ip must be a non-wildcard IPv4")
            ep = f"tcp://{direct_bind_ip}:*"
            assert_non_wildcard_tcp_endpoint(ep)
            try:
                self._direct_pull_ctx = zmq.asyncio.Context()
                self._direct_pull_sock = self._direct_pull_ctx.socket(
                    zmq.ROUTER)
                self._direct_pull_sock.setsockopt(zmq.ROUTER_MANDATORY, 1)
                self._direct_pull_sock.setsockopt(zmq.RCVHWM, 4096)
                self._direct_pull_sock.setsockopt(zmq.SNDHWM, 4096)
                self._direct_pull_sock.setsockopt(zmq.LINGER, 0)
                for opt_k, opt_v in offload_tcp_keepalive_socket_options(
                ).items():
                    self._direct_pull_sock.setsockopt(opt_k, opt_v)
                self._direct_pull_sock.bind(ep)
                self._direct_pull_endpoint = (
                    self._direct_pull_sock.getsockopt_string(zmq.LAST_ENDPOINT))
                self._direct_pull_hmac = direct_pull_hmac
                self._meta_pull_pipe = ZeroMqQueue(
                    address=meta_ipc_addr,
                    is_async=True,
                    is_server=True,
                    socket_type=zmq.ROUTER,
                    socket_options={
                        zmq.ROUTER_MANDATORY: 1,
                        zmq.RCVHWM: 4096,
                        zmq.SNDHWM: 4096,
                    },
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

    def _close_legacy_pull_pipe(self) -> None:
        pipe = self._pull_pipe
        self._pull_pipe = None
        if pipe is not None:
            try:
                if pipe.socket is not None:
                    pipe.socket.setsockopt(zmq.LINGER, 0)
            except Exception:
                pass
            try:
                pipe.close()
            except Exception:
                pass

    def _close_launcher_push_monitor(self) -> None:
        mon = getattr(self, "_launcher_push_monitor", None)
        self._launcher_push_monitor = None
        if mon is None:
            return
        try:
            pipes = getattr(self, "_push_pipes", None)
            if pipes and pipes[0].socket is not None:
                pipes[0].socket.disable_monitor()
        except Exception:
            pass
        try:
            mon.close(linger=0)
        except Exception:
            pass

    def _record_launcher0_final(self, client_id: int) -> None:
        if not getattr(self, "_coordinator_managed", False):
            return
        if get_frontend_id(client_id) != 0:
            return
        recent = getattr(self, "_recent_launcher0_final_cids", None)
        if recent is None:
            return
        recent[client_id] = None
        recent.move_to_end(client_id)
        while len(recent) > 4096:
            recent.popitem(last=False)

    def _fail_open_launcher0_records(self, batch: List[Any]) -> int:
        """Fail launcher-0 records after a push-pipe TCP reset so launcher waiters unblock."""
        open_cids: list[int] = []
        seen: set[int] = set()
        for mapping in (
                getattr(self, "_records", {}),
                getattr(self, "_direct_metadata", {}),
        ):
            for cid in list(mapping.keys()):
                if cid not in seen and get_frontend_id(cid) == 0:
                    seen.add(cid)
                    open_cids.append(cid)
        errored_cids = getattr(self, "_direct_errored_cids", {})
        emitted = 0
        for cid in open_cids:
            if errored_cids.get(cid) != "terminal":
                batch.append(
                    ErrorResponse(
                        cid,
                        OffloadNotReadyError(
                            "PostprocWorker connection to launcher 0 reset before delivering final response"
                        ),
                        -1,
                        should_abort=True,
                    ))
                emitted += 1
            self.end_record(cid, "launcher_push_reset")
            self._cleanup_direct_client(cid,
                                        mark_errored=True,
                                        mark_locally_finished=True,
                                        terminal_error=True)
        recent = getattr(self, "_recent_launcher0_final_cids", None)
        if recent:
            for cid in list(recent.keys()):
                recent.pop(cid, None)
                if cid in seen:
                    continue
                batch.append(
                    ErrorResponse(
                        cid,
                        OffloadNotReadyError(
                            "PostprocWorker connection to launcher 0 reset before final delivery was confirmed"
                        ),
                        -1,
                        should_abort=False,
                    ))
                emitted += 1
        return emitted

    def _handle_launcher_push_monitor_frames(self, frames: list[bytes],
                                             batch: List[Any]) -> None:
        if not frames or len(frames[0]) < 6:
            return
        ev_id = int.from_bytes(frames[0][:2], byteorder="little", signed=False)
        handshake_ev = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                               zmq.EVENT_CONNECTED)
        if ev_id == zmq.EVENT_DISCONNECTED:
            self._launcher_push_disconnected = True
        elif ev_id == handshake_ev or (handshake_ev == zmq.EVENT_CONNECTED
                                       and ev_id == zmq.EVENT_CONNECTED):
            if self._launcher_push_disconnected:
                self._launcher_push_disconnected = False
                self._fail_open_launcher0_records(batch)

    def _sweep_retired_frontend_epoch(self, frontend_id: int,
                                      attach_epoch: int) -> int:
        """Retire ``(frontend_id, attach_epoch)`` and sweep only its slots."""
        key = (int(frontend_id), int(attach_epoch))
        self._retired_frontend_epochs.add(key)
        cids = [
            cid for cid in self._direct_metadata
            if (get_frontend_id(cid), get_attach_epoch(cid)) == key
        ]
        for cid in cids:
            self.end_record(cid, "frontend_retired")
            self._cleanup_direct_client(cid,
                                        mark_errored=True,
                                        mark_locally_finished=True,
                                        terminal_error=True)
        return len(cids)

    def request_stop(self, *, hard: bool = False) -> None:
        """Signal the worker loop to exit immediately after synchronous drain."""
        if hard:
            self._hard_stop = True
        loop = getattr(self, "_loop", None)
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._to_stop.set)
                return
            except RuntimeError:
                pass
        self._to_stop.set()

    def request_graceful_drain(self) -> None:
        """Signal a direct worker loop to drain open waiters up to its grace bound."""
        loop = getattr(self, "_loop", None)
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._to_drain.set)
                return
            except RuntimeError:
                pass
        self._to_drain.set()

    def _tcp_launcher_pipe(self) -> Optional[ZeroMqQueue]:
        if not self._push_pipes:
            return None
        pipe = self._push_pipes[0]
        return pipe if pipe.address_endpoint.startswith("tcp://") else None

    async def _connect_and_confirm_feedin(self,
                                          timeout_s: float = 10.0) -> None:
        """Connect offload feed-in and launcher pipes before reporting ready."""
        if self._feedin_ready_fired:
            return
        pull_pipe = self._pull_pipe
        if pull_pipe is None:
            return
        if not self._coordinator_managed:
            return

        async def _connect_and_wait(
                queue: ZeroMqQueue,
                *,
                keep_monitor: bool = False) -> Optional[Any]:
            if queue._setup_done:
                return None
            sock = queue.socket
            mon = None
            handshake_ev = zmq.EVENT_HANDSHAKE_SUCCEEDED
            mask = handshake_ev
            if keep_monitor:
                mask |= zmq.EVENT_DISCONNECTED
            if sock is not None and queue.address_endpoint.startswith("tcp://"):
                mon = queue.get_monitor_socket(mask)
            kept = False
            try:
                queue.setup_lazily()
                if mon is None:
                    return None
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    rem = max(0.05, deadline - time.monotonic())
                    try:
                        frames = await asyncio.wait_for(mon.recv_multipart(),
                                                        timeout=min(rem, 0.5))
                    except asyncio.TimeoutError:
                        if self._to_stop.is_set():
                            return None
                        continue
                    if not frames or len(frames[0]) < 6:
                        continue
                    ev_id = int.from_bytes(frames[0][:2],
                                           byteorder="little",
                                           signed=False)
                    if ev_id == handshake_ev:
                        if keep_monitor:
                            kept = True
                            return mon
                        return None
                raise TimeoutError(
                    f"Timed out connecting {queue.name} to {queue.address_endpoint}"
                )
            finally:
                if mon is not None and not kept:
                    try:
                        if sock is not None:
                            sock.disable_monitor()
                    except Exception:
                        pass
                    try:
                        mon.close(linger=0)
                    except Exception:
                        pass

        await _connect_and_wait(pull_pipe)
        launcher = self._tcp_launcher_pipe()
        if launcher is not None:
            self._launcher_push_monitor = await _connect_and_wait(
                launcher, keep_monitor=True)
        if self._to_stop.is_set():
            return
        if self._on_feedin_ready is not None:
            if self._feedin_epoch is None:
                await asyncio.to_thread(self._on_feedin_ready)
            else:
                self._startup_batch = await asyncio.wait_for(
                    self._receive_feedin(pull_pipe, probe=True), timeout_s)
                # A reset can lose the first echo before GEN observes it.
                # Continue answering probes while the readiness RPC waits.
                # Keep a single reader and hand any early batch to the loop.
                confirm = asyncio.create_task(
                    asyncio.to_thread(self._on_feedin_ready))
                try:
                    while not confirm.done() and self._startup_batch is None:
                        if await pull_pipe.socket.poll(25, zmq.POLLIN):
                            self._startup_batch = await self._receive_feedin(
                                pull_pipe, probe=True)
                finally:
                    await confirm
        self._feedin_ready_fired = True

    async def _receive_feedin(self,
                              pipe: ZeroMqQueue,
                              *,
                              probe: bool = False) -> Any:
        """Echo the token only after the authenticated batch arrives."""
        if self._startup_batch is not None:
            batch, self._startup_batch = self._startup_batch, None
            return batch
        while True:
            message = await pipe.get_async()
            if self._feedin_epoch is None or not isinstance(message, tuple):
                return message
            epoch, token, batch = message
            if epoch != self._feedin_epoch:
                continue
            await pipe.socket.send(token, flags=zmq.NOBLOCK)
            if batch is not None or probe:
                return batch

    def _cleanup_direct_client(self,
                               client_id: int,
                               *,
                               mark_errored: bool = False,
                               mark_locally_finished: bool = False,
                               terminal_error: bool = False) -> None:
        self._direct_metadata.pop(client_id, None)
        if terminal_error or mark_errored:
            errored = self.__dict__.setdefault("_direct_errored_cids",
                                               OrderedDict())
            dereg = self.__dict__.setdefault("_direct_dereg_cids",
                                             OrderedDict())
            # Terminal errors live in _direct_errored_cids and suppress late
            # direct frames, cancellation finals, and duplicate errors.
            # Rollback deregistrations (mark_errored=True, terminal_error=False)
            # are tracked separately so they cannot evict or be conflated with
            # terminal error suppression markers.
            if terminal_error:
                dereg.pop(client_id, None)
                errored[client_id] = "terminal"
                errored.move_to_end(client_id)
                cap = max(65536, self._MAX_LOCALLY_FINISHED_CLIENT_IDS)
                while len(errored) > cap:
                    errored.popitem(last=False)
            elif errored.get(client_id) != "terminal":
                dereg[client_id] = True
                dereg.move_to_end(client_id)
                # A single reset can revoke every active registration.
                while len(dereg) > self._MAX_REGISTRATIONS:
                    dereg.popitem(last=False)
        if mark_locally_finished:
            lf = self.__dict__.setdefault("_locally_finished_client_ids",
                                          OrderedDict())
            lf[client_id] = None
            lf.move_to_end(client_id)
            while len(lf) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                lf.popitem(last=False)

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

    async def _send_offload_outputs(self):
        launcher = self._tcp_launcher_pipe()
        source = None
        if launcher is not None and self._ppw_index is not None:
            source = (self._ppw_index, self._ppw_instance_id)
        outputs = [
            FrontendOutput(pipe,
                           index,
                           self.request_stop,
                           launcher_source=source if index == 0 else None)
            for index, pipe in enumerate(self._push_pipes)
        ]

        async def _launcher_heartbeat_loop() -> None:
            interval = max(0.05, self._launcher_heartbeat_interval_s)
            while not self._to_stop.is_set():
                if self._feedin_ready_fired:
                    outputs[0].send([])
                try:
                    await asyncio.wait_for(self._to_stop.wait(),
                                           timeout=interval)
                    break
                except asyncio.TimeoutError:
                    continue

        hb_task = None
        if source is not None:
            hb_task = asyncio.create_task(_launcher_heartbeat_loop())

        gen = self._mainloop()
        try:
            async for batch in gen:
                # Sibling PPWs share the same receivers. Never send EOF here.
                if batch is None:
                    break
                for fid, items in enumerate(
                        bucket_responses_by_frontend(batch, len(outputs))):
                    if items:
                        outputs[fid].send(items)
        finally:
            if hb_task is not None:
                hb_task.cancel()
                await asyncio.gather(hb_task, return_exceptions=True)
            try:
                await gen.aclose()
                timeout = 0.0 if self._hard_stop else 2.0
                errors = await asyncio.gather(*(out.finish(timeout)
                                                for out in outputs),
                                              return_exceptions=True)
                for err in errors:
                    if isinstance(err, BaseException):
                        raise err
            finally:
                self._close_launcher_push_monitor()
                for pipe in self._push_pipes:
                    if pipe.socket is not None:
                        pipe.socket.setsockopt(zmq.LINGER,
                                               0 if self._hard_stop else 500)
                    pipe.close()

    @staticmethod
    def _snapshot_output(
            previous: "PostprocWorker.Output") -> "PostprocWorker.Output":
        """Freeze the previous step before this client updates its record in place."""
        from .frontend_postproc import _snapshot_formatter_output
        try:
            res = _snapshot_formatter_output(previous.res)
        except Exception:
            # Protocol 5 can copy buffers that deepcopy cannot handle.
            # Keep the fallback restricted to data that needs no class imports.
            from .. import serialization
            res = serialization.loads(
                serialization.dumps(previous.res, protocol=5))
        return previous._replace(
            res=res,
            metrics=(previous.metrics.copy()
                     if previous.metrics is not None else None))

    async def _mainloop(self):
        ''' The loop for handle_response and keep producing outputs. '''

        direct = self._direct_pull_sock is not None
        managed = self._coordinator_managed
        pending_indices: dict[int, int] = {}

        async def handle_single_input(inp: PostprocWorker.Input,
                                      batch: List[PostprocWorker.Output]):
            assert isinstance(
                inp, PostprocWorker.Input
            ), f"Expect PostprocWorker.Input, got {type(inp)}."
            client_id = inp.rsp.client_id
            if (direct
                    and self._direct_errored_cids.get(client_id) == "terminal"
                    and inp.sampling_params is None):
                return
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
            # process() updates the record in place. Snapshot the previous
            # step only if this batch contains another step for the client.
            if (index := pending_indices.pop(client_id, None)) is not None:
                try:
                    batch[index] = self._snapshot_output(batch[index])
                except Exception:
                    # Keep the indices of other clients in this batch stable.
                    self._emit_terminal_error(
                        client_id,
                        ErrorResponse(client_id,
                                      "Cannot snapshot streaming output",
                                      getattr(inp.rsp, "request_id", -1),
                                      should_abort=True),
                        batch,
                        reason="postprocessing_error",
                        replace_at=index)
                    return
            output = self.process(inp, client_id)
            if output is None:
                return
            batch.append(output)
            if isinstance(output, ErrorResponse) and (direct or managed):
                self._record_launcher0_final(client_id)
                raw_res = (getattr(inp.rsp, "result", None)
                           if is_llm_response(inp.rsp) else None)
                non_final = (raw_res is not None
                             and not getattr(raw_res, "is_final", True))
                self._cleanup_direct_client(client_id,
                                            mark_errored=True,
                                            mark_locally_finished=non_final,
                                            terminal_error=True)
            elif isinstance(output, PostprocWorker.Output):
                if not output.is_final:
                    pending_indices[client_id] = len(batch) - 1
                    return
                if managed:
                    self._record_launcher0_final(client_id)
                if direct:
                    self._direct_metadata.pop(client_id, None)
                if not getattr(getattr(inp.rsp, "result", None), "is_final",
                               True):
                    locally_finished[client_id] = None
                    locally_finished.move_to_end(client_id)
                    while len(locally_finished
                              ) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
                        locally_finished.popitem(last=False)

        if direct:
            direct_gen = self._direct_mainloop(handle_single_input)
            try:
                async for batch in direct_gen:
                    pending_indices.clear()
                    yield batch
            finally:
                await direct_gen.aclose()
            return

        if managed:
            await self._connect_and_confirm_feedin()

        lmon = getattr(self, "_launcher_push_monitor", None)
        t_pull: Optional[asyncio.Task[Any]] = None
        t_lmon: Optional[asyncio.Future[Any]] = (asyncio.ensure_future(
            lmon.recv_multipart()) if lmon is not None else None)
        t_stop: Optional[asyncio.Task[Any]] = (asyncio.create_task(
            self._to_stop.wait()) if lmon is not None else None)
        try:
            while not self._to_stop.is_set():
                pull_pipe = self._pull_pipe
                if pull_pipe is None:
                    await self._to_stop.wait()
                    yield None
                    break
                batch: List[Any] = []
                pending_indices.clear()
                if t_lmon is not None and t_stop is not None:
                    if t_pull is None:
                        t_pull = asyncio.create_task(
                            self._receive_feedin(pull_pipe))
                    done, _ = await asyncio.wait(
                        {t_pull, t_lmon, t_stop},
                        return_when=asyncio.FIRST_COMPLETED)
                    if t_lmon in done:
                        try:
                            frames = t_lmon.result()
                            self._handle_launcher_push_monitor_frames(
                                frames, batch)
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            lmon = None
                        t_lmon = (asyncio.ensure_future(lmon.recv_multipart())
                                  if lmon is not None else None)
                    if t_stop in done:
                        if batch:
                            yield batch
                        yield None
                        break
                    if t_pull not in done:
                        if batch:
                            yield batch
                        continue
                    done_pull = t_pull
                    t_pull = None
                    try:
                        inputs: Optional[List[PostprocWorker.Input]
                                         | PostprocWorker.
                                         Input] = done_pull.result()
                    except HmacVerificationError as exc:
                        if getattr(self, "_pull_pipe_is_remote", False):
                            logger.warning(
                                f"Dropped invalid postproc frame: {exc}")
                            if batch:
                                yield batch
                            continue
                        raise
                else:
                    try:
                        inputs = await self._receive_feedin(pull_pipe)
                    except HmacVerificationError as exc:
                        if getattr(self, "_pull_pipe_is_remote", False):
                            logger.warning(
                                f"Dropped invalid postproc frame: {exc}")
                            continue
                        raise

                if not isinstance(inputs, list):
                    inputs = [inputs]

                saw_eof = False
                for inp in inputs:
                    if inp is None:
                        saw_eof = True
                        break
                    if isinstance(inp, PackedPostprocDelivery):
                        for response in inp.responses():
                            await handle_single_input(
                                PostprocWorker.Input(response, streaming=True),
                                batch)
                    else:
                        await handle_single_input(inp, batch)

                if saw_eof:
                    if self._coordinator_managed:
                        # Close only the legacy feed-in input without broadcasting
                        # EOF to shared frontend receivers.
                        self._close_legacy_pull_pipe()
                        if batch:
                            yield batch
                        await self._to_stop.wait()
                        yield None
                        break
                    self._to_stop.set()
                    yield None
                    break

                yield batch
        finally:
            pending_tasks = []
            for t in (t_pull, t_lmon, t_stop):
                if t is None:
                    continue
                if not t.done():
                    t.cancel()
                    pending_tasks.append(t)
                elif not t.cancelled():
                    t.exception()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            self._close_launcher_push_monitor()

    def _register_direct(self, message: tuple, draining: bool) -> tuple:
        """Commit the metadata before granting permission to submit to GEN."""
        cid = message[1]
        if draining:
            return "REJECT", cid, "PostprocWorker shutting down"
        if (get_frontend_id(cid),
                get_attach_epoch(cid)) in self._retired_frontend_epochs:
            return "REJECT", cid, "Frontend epoch retired"
        if cid in self._direct_errored_cids or cid in self._direct_dereg_cids:
            return "REJECT", cid, "Request already terminated"
        if cid in self._records or cid in self._direct_metadata:
            return "REJECT", cid, "Duplicate registration"
        if len(self._direct_metadata) >= self._MAX_REGISTRATIONS:
            return "REJECT", cid, "PostprocWorker registration capacity exhausted"
        try:
            self._direct_metadata[cid] = _DirectMetadata.from_registration(
                *message[2:])
        except Exception as exc:
            return "REJECT", cid, f"Invalid postprocessing metadata: {exc}"
        return "GRANT", cid

    def _emit_terminal_error(self,
                             cid: int,
                             err_rsp: ErrorResponse,
                             batch: List[Any],
                             *,
                             reason: str = "error",
                             replace_at: Optional[int] = None) -> None:
        if self._direct_errored_cids.get(cid) == "terminal":
            return
        self._record_launcher0_final(cid)
        if replace_at is None:
            batch.append(err_rsp)
        else:
            batch[replace_at] = err_rsp
        self.end_record(cid, reason)
        self._cleanup_direct_client(cid,
                                    mark_errored=True,
                                    mark_locally_finished=True,
                                    terminal_error=True)

    async def _handle_direct_response(self,
                                      rsp,
                                      batch,
                                      handle_input,
                                      sequence: Optional[int] = None):
        cid = rsp.client_id
        if cid in self._direct_errored_cids or cid in self._direct_dereg_cids:
            return
        if (get_frontend_id(cid),
                get_attach_epoch(cid)) in self._retired_frontend_epochs:
            return
        if cid in self._locally_finished_client_ids:
            if getattr(getattr(rsp, "result", None), "is_final", False):
                self._locally_finished_client_ids.pop(cid, None)
            return
        # Synthetic decode failures have no trusted wire sequence.
        if isinstance(rsp, ErrorResponse) and sequence is None:
            self._emit_terminal_error(cid, rsp, batch)
            return
        # GEN dispatch requires GRANT, so an unknown response cannot be
        # joined to a later registration.
        state = self._direct_metadata.get(cid)
        if state is None:
            self._emit_terminal_error(
                cid,
                ErrorResponse(cid,
                              "Missing direct request registration",
                              getattr(rsp, "request_id", -1),
                              should_abort=True), batch)
            return
        if sequence != state.next_sequence:
            self._emit_terminal_error(
                cid,
                ErrorResponse(
                    cid,
                    f"Direct response sequence mismatch for client {cid}: "
                    f"expected {state.next_sequence}, got {sequence}",
                    rsp.request_id,
                    should_abort=not is_terminal_response(rsp),
                ), batch)
            return
        if isinstance(rsp, ErrorResponse):
            self._emit_terminal_error(cid, rsp, batch)
            return
        state.next_sequence += 1
        inp = state.prepare_input(rsp)
        if isinstance(inp, ErrorResponse):
            self._emit_terminal_error(cid,
                                      inp,
                                      batch,
                                      reason="postprocessing_error")
            return
        await handle_input(inp, batch)

    def _handle_direct_metadata(self, message: tuple,
                                draining: bool) -> Optional[tuple]:
        """Apply one authenticated registration command before returning its reply."""
        if not isinstance(message, tuple) or not message:
            return None
        tag = message[0]
        if tag == "SHUTDOWN":
            self._to_stop.set()
        elif tag == "SWEEP_FRONTEND" and len(message) >= 3:
            fid, epoch = int(message[1]), int(message[2])
            self._sweep_retired_frontend_epoch(fid, epoch)
            return "SWEEP_ACK", fid, epoch
        elif tag == "DEREG_FP_SYNC" and len(message) == 2:
            cid = int(message[1])
            self.end_record(cid, "deregistered")
            self._cleanup_direct_client(cid, mark_errored=True)
            return "DEREG_ACK", cid
        elif tag == "REG_FP_SYNC" and len(message) in (6, 7):
            return self._register_direct(message, draining)
        return None

    async def _process_direct_frame(self, raw: bytes, key: bytes,
                                    batch: List[Any],
                                    handle_input) -> Optional[bytes]:
        """Process one response batch and acknowledge only its terminal records."""
        try:
            ft, body = unpack_direct_frame(raw, key)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Dropped invalid direct frame: {exc}")
            return
        if ft != FRAME_DIRECT_RESPONSES or not isinstance(body, list):
            return
        acked_finals: list[int] = []
        for enc in body:
            try:
                sequence = response_item_sequence(enc)
                rsp = decode_response_item(enc)[1]
            except Exception as exc:
                logger.warning(f"Failed decoding direct item: {exc}")
                env = peek_direct_item_envelope(enc)
                if env is not None:
                    cid, req_id, is_final = env
                    if (self._direct_errored_cids.get(cid) != "terminal"
                            and cid not in self._locally_finished_client_ids):
                        err_rsp = ErrorResponse(
                            cid,
                            f"Failed to decode direct response: {exc}",
                            req_id,
                            should_abort=not is_final,
                        )
                        await self._handle_direct_response(
                            err_rsp, batch, handle_input)
                    if is_final:
                        acked_finals.append(int(cid))
                continue
            is_terminal_item = is_terminal_response(rsp)
            cid_item = getattr(rsp, "client_id", None)
            try:
                await self._handle_direct_response(rsp, batch, handle_input,
                                                   sequence)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Failed handling direct response item: {exc}")
                if isinstance(cid_item, int):
                    self._emit_terminal_error(
                        cid_item,
                        ErrorResponse(
                            cid_item,
                            f"Postprocessing error: {exc}",
                            getattr(rsp, "request_id", -1),
                            should_abort=not is_terminal_item,
                        ),
                        batch,
                        reason="postprocessing_error",
                    )
            if is_terminal_item and isinstance(cid_item, int):
                acked_finals.append(int(cid_item))
        if acked_finals:
            return pack_direct_frame(FRAME_DIRECT_ACK, acked_finals, key)
        return None

    async def _direct_mainloop(
        self,
        handle_input: Callable[["PostprocWorker.Input", List[Any]],
                               Awaitable[None]],
    ):
        sock, meta, key = (self._direct_pull_sock, self._meta_pull_pipe,
                           self._direct_pull_hmac)
        assert sock is not None and meta is not None and key is not None

        draining = False

        assert meta.socket is not None
        metadata = _PostprocRouter(meta.socket)
        responses = _PostprocRouter(sock)

        def _has_open_waiters() -> bool:
            return bool(self._records or self._direct_metadata)

        def _fail_open_waiters(batch, reason="PostprocWorker shutting down"):
            for cid in self._records.keys() | self._direct_metadata.keys():
                err = ErrorResponse(cid, reason, -1, should_abort=False)
                self._emit_terminal_error(cid, err, batch, reason="shutdown")

        def _consume_metadata(completed):
            for identity, raw in metadata.drain(completed):
                try:
                    incoming = meta._parse_data(raw)
                    for item in incoming if isinstance(incoming,
                                                       list) else (incoming, ):
                        reply = self._handle_direct_metadata(item, draining)
                        if reply is not None:
                            metadata.reply(identity, meta._prepare_data(reply))
                except Exception as exc:
                    logger.warning(f"Dropped invalid meta frame: {exc}")

        async def _consume_responses(completed, batch):
            for identity, raw in responses.drain(completed):
                ack = await self._process_direct_frame(raw, key, batch,
                                                       handle_input)
                if ack is not None:
                    responses.reply(identity, ack)

        async def _cancel_and_drain_direct(cur_meta, cur_dir, batch):
            # Stop pending receives before NOBLOCK reads on the same sockets.
            pending = [
                f for f in (cur_meta, cur_dir)
                if f is not None and not f.done()
            ]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            _consume_metadata(cur_meta)
            await _consume_responses(cur_dir, batch)

        async def _consume_leg_task(completed_leg: asyncio.Task[Any],
                                    batch: List[Any]) -> bool:
            try:
                l_in = completed_leg.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Dropped invalid legacy frame: {exc}")
                return False
            for inp in (l_in if isinstance(l_in, list) else [l_in]):
                if inp is None:
                    return True
                await handle_input(inp, batch)
            return False

        await self._connect_and_confirm_feedin()

        lmon = getattr(self, "_launcher_push_monitor", None)
        t_lmon: Optional[asyncio.Future[Any]] = (asyncio.ensure_future(
            lmon.recv_multipart()) if lmon is not None else None)
        t_leg: Optional[asyncio.Task[Any]] = None
        if self._pull_pipe is not None:
            t_leg = asyncio.create_task(self._receive_feedin(self._pull_pipe))
        t_meta: Optional[asyncio.Task[Any]] = asyncio.create_task(
            metadata.receive())
        t_dir: Optional[asyncio.Future[Any]] = asyncio.create_task(
            responses.receive())
        t_stop: asyncio.Task[Any] = asyncio.create_task(self._to_stop.wait())
        t_drain: Optional[asyncio.Task[Any]] = asyncio.create_task(
            self._to_drain.wait())
        legacy_closed = t_leg is None
        legacy_drain_deadline: Optional[float] = None
        shutdown_drain_deadline: Optional[float] = None
        loop = asyncio.get_running_loop()
        try:
            while True:
                wait_set = {
                    f
                    for f in (t_stop, t_drain, t_lmon, t_meta, t_dir, t_leg)
                    if f is not None
                }
                active_deadlines = [
                    dl
                    for dl in (legacy_drain_deadline, shutdown_drain_deadline)
                    if dl is not None
                ]
                wait_timeout: Optional[float] = None
                if active_deadlines:
                    wait_timeout = max(0.0, min(active_deadlines) - loop.time())
                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=wait_timeout,
                    return_when=asyncio.FIRST_COMPLETED)
                lmon_done = t_lmon if (t_lmon is not None
                                       and t_lmon in done) else None
                meta_done = t_meta if (t_meta is not None
                                       and t_meta in done) else None
                dir_done = t_dir if (t_dir is not None
                                     and t_dir in done) else None
                leg_done = t_leg if (t_leg is not None
                                     and t_leg in done) else None
                drain_done = t_drain is not None and t_drain in done
                done = None
                batch: Optional[List[Any]] = []
                if lmon_done is not None:
                    t_lmon = None
                    try:
                        frames = lmon_done.result()
                        self._handle_launcher_push_monitor_frames(frames, batch)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        lmon = None
                    lmon_done = None
                    if lmon is not None:
                        t_lmon = asyncio.ensure_future(lmon.recv_multipart())
                if meta_done is not None:
                    t_meta = None
                    _consume_metadata(meta_done)
                    meta_done = None
                    t_meta = asyncio.create_task(metadata.receive())
                if dir_done is not None:
                    t_dir = None
                    await _consume_responses(dir_done, batch)
                    dir_done = None
                    t_dir = asyncio.create_task(responses.receive())
                if leg_done is not None:
                    t_leg = None
                    saw_none = await _consume_leg_task(leg_done, batch)
                    leg_done = None
                    if saw_none:
                        legacy_closed = True
                        if self._coordinator_managed:
                            # Coordinator-managed workers isolate legacy EOF to
                            # the legacy input only so sibling PPWs and peer
                            # ADP direct streams remain live until supervisor
                            # shutdown after attached frontends drain.
                            self._close_legacy_pull_pipe()
                        else:
                            # Classic/in-process direct worker: keep serving
                            # in-flight direct traffic until waiters complete
                            # or the bounded drain grace expires.
                            await _cancel_and_drain_direct(t_meta, t_dir, batch)
                            t_meta = None
                            t_dir = None
                            if not _has_open_waiters():
                                self._to_stop.set()
                            else:
                                t_meta = asyncio.create_task(metadata.receive())
                                t_dir = asyncio.create_task(responses.receive())
                                legacy_drain_deadline = (
                                    loop.time() + self._legacy_close_drain_s)
                    elif self._pull_pipe is not None:
                        t_leg = asyncio.create_task(
                            self._receive_feedin(self._pull_pipe))

                if drain_done:
                    draining = True
                    t_drain = None
                    if not _has_open_waiters():
                        self._to_stop.set()
                    elif shutdown_drain_deadline is None:
                        shutdown_drain_deadline = (loop.time() +
                                                   self._shutdown_drain_grace_s)

                if draining and not _has_open_waiters():
                    self._to_stop.set()
                elif (shutdown_drain_deadline is not None
                      and loop.time() >= shutdown_drain_deadline):
                    self._to_stop.set()

                if (not self._coordinator_managed and legacy_closed
                        and not _has_open_waiters()):
                    self._to_stop.set()
                elif (legacy_drain_deadline is not None
                      and loop.time() >= legacy_drain_deadline):
                    self._to_stop.set()

                if self._to_stop.is_set():
                    await _cancel_and_drain_direct(t_meta, t_dir, batch)
                    t_meta = None
                    t_dir = None
                    _fail_open_waiters(batch)
                    if batch:
                        yield batch
                        batch = None
                    yield None
                    return

                if batch:
                    yield batch
                batch = None
        finally:
            pending_tasks = []
            for t in (t_lmon, t_leg, t_meta, t_dir, t_stop, t_drain):
                if t is None:
                    continue
                if not t.done():
                    t.cancel()
                    pending_tasks.append(t)
                elif not t.cancelled():
                    t.exception()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            self._close_launcher_push_monitor()
            self._close_direct_pipes()

    def start(self):
        ''' Start the workflow in the current thread. '''

        async def main():
            self._loop = asyncio.get_running_loop()
            try:
                if self._coordinator_managed:
                    await self._send_offload_outputs()
                else:
                    await self._batched_put()
            finally:
                self._loop = None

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
    ppid_raw = os.environ.pop("TLLM_OFFLOAD_PARENT_PID", None)
    expected_ppid = int(ppid_raw) if ppid_raw else None
    if not (spec_raw := os.environ.pop("TLLM_OFFNODE_PPW_SPEC", None)):
        raise RuntimeError("TLLM_OFFNODE_PPW_SPEC is required")
    spec = json.loads(spec_raw)
    if not isinstance(spec.get("trust_remote_code"), bool):
        raise ValueError(
            "TLLM_OFFNODE_PPW_SPEC must include an explicit boolean 'trust_remote_code'"
        )
    d_hmac = bytes.fromhex(
        spec["direct_pull_hmac"]) if spec.get("direct_pull_hmac") else None
    m_hmac = bytes.fromhex(
        spec["meta_hmac"]) if spec.get("meta_hmac") else d_hmac
    is_direct = bool(d_hmac is not None and spec.get("meta_ipc_addr"))

    from ...executor._offload_session import arm_parent_death_signal
    if is_direct:
        # Use SIGUSR2 for parent death so ordinary/supervisor SIGTERM can drain
        # Launcher 0's open waiters while actual parent death exits on a single
        # signal both during slow tokenizer init (default SIGUSR2 terminates)
        # and while running (hard stop + failsafe timer).
        signal.signal(signal.SIGUSR2, signal.SIG_DFL)
        if expected_ppid is not None:
            arm_parent_death_signal(expected_ppid, sig=signal.SIGUSR2)
    else:
        # Non-direct offloaded workers block only on the remote feed-in receive
        # and cannot wake on a Python event. Restore default terminating SIGTERM
        # before arming parent-death notification so normal stop and parent
        # death both terminate on the first signal.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        if expected_ppid is not None:
            arm_parent_death_signal(expected_ppid, sig=signal.SIGTERM)

    ready_fd_raw = os.environ.pop("TLLM_PPW_READY_FD", None)
    ready_fd = int(ready_fd_raw) if ready_fd_raw else None
    rpc_addr = spec.get("rpc_addr")
    rpc_hmac_hex = spec.get("rpc_hmac_key")
    session_nonce = spec.get("session_nonce")
    attach_epoch = spec.get("attach_epoch")
    ppw_idx = spec.get("ppw_idx")
    if type(attach_epoch) is not int or attach_epoch <= 0:
        raise ValueError("Offloaded PPW requires a positive attach_epoch")

    def _confirm_feedin_and_signal_ready() -> None:
        if (isinstance(rpc_addr, str) and rpc_addr
                and isinstance(rpc_hmac_hex, str) and rpc_hmac_hex
                and isinstance(session_nonce, str) and session_nonce
                and isinstance(attach_epoch, int) and isinstance(ppw_idx, int)):
            from ...executor.rpc import RPCClient
            client = RPCClient(rpc_addr,
                               hmac_key=bytes.fromhex(rpc_hmac_hex),
                               force_router=True)
            try:
                deadline = time.monotonic() + 10.0
                last_err: Optional[Exception] = None
                while time.monotonic() < deadline:
                    try:
                        rem = max(0.25, min(2.0, deadline - time.monotonic()))
                        st = client.get_offload_feedin_status(
                            session_nonce).remote(timeout=rem)
                        connected = (st.get("connected") if isinstance(
                            st, dict) else None)
                        ok = (isinstance(st, dict)
                              and st.get("epoch") == int(attach_epoch)
                              and isinstance(connected, list)
                              and 0 <= int(ppw_idx) < len(connected)
                              and bool(connected[int(ppw_idx)]))
                        if ok:
                            last_err = None
                            break
                        last_err = RuntimeError(
                            f"Feed-in owner {ppw_idx} has not observed PPW connection yet"
                        )
                    except Exception as exc:
                        last_err = exc
                    time.sleep(0.05)
                if last_err is not None:
                    raise RuntimeError(
                        f"Failed to confirm feed-in connection for PPW {ppw_idx}: {last_err}"
                    ) from last_err
            finally:
                try:
                    client.close()
                except Exception:
                    pass
        else:
            raise ValueError("Missing PPW feed-in RPC identity")
        if ready_fd is not None:
            os.write(ready_fd, b"R")
            os.close(ready_fd)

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
        trust_remote_code=spec["trust_remote_code"],
        coordinator_managed=True,
        on_feedin_ready=_confirm_feedin_and_signal_ready,
        ppw_index=ppw_idx if isinstance(ppw_idx, int) else None,
        feedin_epoch=attach_epoch,
    )

    if is_direct:
        sigterm_count = 0
        pdeath_armed = False

        def _hard_parent_death_stop() -> None:
            nonlocal pdeath_armed
            if not pdeath_armed:
                pdeath_armed = True
                timer = threading.Timer(2.0, os._exit, args=(0, ))
                timer.daemon = True
                timer.start()
            worker.request_stop(hard=True)

        def _on_sigterm(*_args) -> None:
            nonlocal sigterm_count
            if expected_ppid is not None and os.getppid() != expected_ppid:
                _hard_parent_death_stop()
                return
            sigterm_count += 1
            if sigterm_count == 1:
                worker.request_graceful_drain()
            elif sigterm_count == 2:
                worker.request_stop(hard=True)
            else:
                os._exit(0)

        def _on_pdeathsig(*_args) -> None:
            _hard_parent_death_stop()

        signal.signal(signal.SIGTERM, _on_sigterm)
        signal.signal(signal.SIGUSR2, _on_pdeathsig)
        if expected_ppid is not None and os.getppid() != expected_ppid:
            os._exit(0)

    worker.start()
