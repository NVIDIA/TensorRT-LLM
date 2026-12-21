# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import os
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
from ...executor.direct_postproc import (FRAME_DIRECT_RESPONSES,
                                         OFFLOAD_REMOTE_ZMQ_HWM,
                                         _estimate_batch_bytes,
                                         assert_non_wildcard_tcp_endpoint,
                                         decode_reg_fp_dp, decode_response_item,
                                         offload_tcp_keepalive_socket_options,
                                         peek_direct_item_envelope,
                                         unpack_direct_frame,
                                         unpack_reg_fp_prompt_ids,
                                         wrap_direct_postproc_response,
                                         write_private_text)
# yapf: enable
from ...executor.ipc import HmacVerificationError, ZeroMqQueue
from ...executor.request import PostprocArgs, PostprocParams
from ...executor.utils import (ErrorResponse, PostprocWorkerConfig,
                               bucket_responses_by_frontend, get_attach_epoch,
                               get_frontend_id, is_llm_response)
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
        trust_remote_code: Optional[bool] = None,
    ) -> None:
        self._records: dict[int, DetokenizedGenerationResultBase] = {}
        self._record_creator = record_creator
        self._allow_logits = allow_logits
        # Load the tokenizer and share in all records.
        # Guard against a None tokenizer_dir: transformers'
        # PreTrainedConfig._get_config_dict coerces it via str(None) → "None",
        # which then becomes a HEAD request to huggingface.co/None/...
        if tokenizer_dir is None:
            self._tokenizer = None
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
    _coordinator_managed: bool = False
    _shutdown_drain_grace_s: float = 5.0
    _on_feedin_ready: Optional[Callable[[], None]] = None
    _feedin_ready_fired: bool = False
    _hard_stop: bool = False
    _legacy_close_drain_s: float = 5.0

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
        self._push_pipes = [
            ZeroMqQueue(
                address=addr,
                is_async=True,
                is_server=False,
                socket_type=zmq.PUSH,
                socket_options=(offload_tcp_keepalive_socket_options()
                                if addr[0].startswith("tcp://") else None),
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
        self._pre_reg_fp: OrderedDict[int, tuple] = OrderedDict()
        self._pending_direct: OrderedDict[int, list] = OrderedDict()
        self._pending_direct_bytes: int = 0
        self._pending_direct_client_bytes: dict[int, int] = {}
        self._pending_direct_tail_error: dict[int, ErrorResponse] = {}
        self._direct_errored_cids: OrderedDict[int, str] = OrderedDict()
        self._direct_dereg_cids: OrderedDict[int, bool] = OrderedDict()
        # Maps client_id -> [sampling_params, unpacked_prompt_ids | None,
        #                    scored_seq_indices, expected_candidate_count].
        self._direct_prompt_info: dict[int, list[Any]] = {}
        self._direct_return_perf_metrics: set[int] = set()
        self._retired_frontend_epochs: set[tuple[int, int]] = set()
        if direct_pull_hmac is not None and meta_ipc_addr is not None:
            if not direct_bind_ip:
                raise ValueError("direct_bind_ip must be a non-wildcard IPv4")
            ep = f"tcp://{direct_bind_ip}:*"
            assert_non_wildcard_tcp_endpoint(ep)
            try:
                self._direct_pull_ctx = zmq.asyncio.Context()
                self._direct_pull_sock = self._direct_pull_ctx.socket(zmq.PULL)
                self._direct_pull_sock.setsockopt(zmq.RCVHWM, 4096)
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

    def _release_pending_direct_bytes(self, client_id: int) -> None:
        freed = self._pending_direct_client_bytes.pop(client_id, 0)
        if freed:
            self._pending_direct_bytes = max(0,
                                             self._pending_direct_bytes - freed)

    def _init_direct_prompt_info(self, client_id: int, sp: Any,
                                 packed_pids: Any) -> None:
        if (sp is None or packed_pids is None
                or getattr(sp, "prompt_logprobs", None) is None):
            return
        if getattr(sp, "use_beam_search", False):
            expected = 1
        else:
            raw_expected = getattr(sp, "best_of", None)
            if raw_expected is None:
                raw_expected = getattr(sp, "n", 1)
            expected = max(1, int(raw_expected or 1))
        self._direct_prompt_info[client_id] = [
            sp,
            unpack_reg_fp_prompt_ids(packed_pids),
            set(),
            expected,
        ]

    def _sweep_retired_frontend_epoch(self, frontend_id: int,
                                      attach_epoch: int) -> int:
        """Retire ``(frontend_id, attach_epoch)`` and sweep only its slots."""
        key = (int(frontend_id), int(attach_epoch))
        self._retired_frontend_epochs.add(key)
        cids: set[int] = set()
        for mapping in (self._pre_reg_fp, self._pending_direct,
                        self._pending_direct_tail_error,
                        self._direct_prompt_info, self._records):
            for cid in list(mapping.keys()):
                if (get_frontend_id(cid), get_attach_epoch(cid)) == key:
                    cids.add(cid)
        for cid in list(self._direct_return_perf_metrics):
            if (get_frontend_id(cid), get_attach_epoch(cid)) == key:
                cids.add(cid)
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

        async def _connect_and_wait(queue: ZeroMqQueue) -> None:
            if queue._setup_done:
                return
            sock = queue.socket
            mon = None
            handshake_ev = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                                   zmq.EVENT_CONNECTED)
            mask = handshake_ev | zmq.EVENT_CONNECTED
            if sock is not None and queue.address_endpoint.startswith("tcp://"):
                try:
                    get_mon = getattr(queue, "get_monitor_socket", None)
                    mon = (get_mon(mask) if callable(get_mon) else
                           sock.get_monitor_socket(mask))
                except Exception:
                    mon = None
            try:
                queue.setup_lazily()
                if mon is None:
                    return
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    rem = max(0.05, deadline - time.monotonic())
                    try:
                        frames = await asyncio.wait_for(mon.recv_multipart(),
                                                        timeout=min(rem, 0.5))
                    except asyncio.TimeoutError:
                        if self._to_stop.is_set():
                            return
                        continue
                    if not frames or len(frames[0]) < 6:
                        continue
                    ev_id = int.from_bytes(frames[0][:2],
                                           byteorder="little",
                                           signed=False)
                    if ev_id == handshake_ev or (
                            handshake_ev == zmq.EVENT_CONNECTED
                            and ev_id == zmq.EVENT_CONNECTED):
                        return
                raise TimeoutError(
                    f"Timed out connecting {queue.name} to {queue.address_endpoint}"
                )
            finally:
                if mon is not None:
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
        if self._push_pipes and self._push_pipes[0].address_endpoint.startswith(
                "tcp://"):
            await _connect_and_wait(self._push_pipes[0])
        self._feedin_ready_fired = True
        if self._on_feedin_ready is not None:
            await asyncio.to_thread(self._on_feedin_ready)

    def _cleanup_direct_client(self,
                               client_id: int,
                               *,
                               mark_errored: bool = False,
                               mark_locally_finished: bool = False,
                               terminal_error: bool = False) -> None:
        pre_reg = getattr(self, "_pre_reg_fp", None)
        if pre_reg is not None:
            pre_reg.pop(client_id, None)
        pending = getattr(self, "_pending_direct", None)
        if pending is not None:
            pending.pop(client_id, None)
        tail_err = getattr(self, "_pending_direct_tail_error", None)
        if tail_err is not None:
            tail_err.pop(client_id, None)
        prompt_info = getattr(self, "_direct_prompt_info", None)
        if prompt_info is not None:
            prompt_info.pop(client_id, None)
        if hasattr(self, "_pending_direct_client_bytes"):
            self._release_pending_direct_bytes(client_id)
        ret_pm = getattr(self, "_direct_return_perf_metrics", None)
        if ret_pm is not None:
            ret_pm.discard(client_id)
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
                while len(dereg) > self._MAX_LOCALLY_FINISHED_CLIENT_IDS:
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
        gen = self._mainloop()
        try:
            async for batch in gen:
                if batch is None:
                    # Notify the dispatch_result coroutine in every frontend to
                    # quit for classic workers. Coordinator-managed workers
                    # share receiver lanes across sibling PPWs and must never
                    # broadcast EOF to shared receivers.
                    if not self._coordinator_managed:
                        for pipe in self._push_pipes:
                            await pipe.put_async(None)
                    break
                assert isinstance(batch, list)
                to_drain = getattr(self, "_to_drain", None)
                stopping = (self._coordinator_managed
                            and (self._to_stop.is_set() or
                                 (to_drain is not None and to_drain.is_set())))
                if len(self._push_pipes) == 1:
                    if stopping:
                        try:
                            await asyncio.wait_for(
                                self._push_pipes[0].put_async(batch),
                                timeout=2.0)
                        except asyncio.TimeoutError:
                            logger.warning(
                                "Timed out flushing postproc batch to "
                                "push pipe 0 during shutdown")
                    else:
                        await self._push_pipes[0].put_async(batch)
                    continue
                for frontend_id, sub_batch in enumerate(
                        bucket_responses_by_frontend(batch,
                                                     len(self._push_pipes))):
                    if sub_batch:
                        if stopping:
                            try:
                                await asyncio.wait_for(
                                    self._push_pipes[frontend_id].put_async(
                                        sub_batch),
                                    timeout=2.0)
                            except asyncio.TimeoutError:
                                logger.warning(
                                    f"Timed out flushing postproc batch to "
                                    f"frontend {frontend_id} during shutdown")
                        else:
                            await self._push_pipes[frontend_id].put_async(
                                sub_batch)
        finally:
            await gen.aclose()
            if self._coordinator_managed:
                linger_ms = 0 if self._hard_stop else 500
                for pipe in self._push_pipes:
                    try:
                        if pipe.socket is not None:
                            pipe.socket.setsockopt(zmq.LINGER, linger_ms)
                        pipe.close()
                    except Exception:
                        pass

    async def _mainloop(self):
        ''' The loop for handle_response and keep producing outputs. '''

        async def handle_single_input(inp: PostprocWorker.Input,
                                      batch: List[PostprocWorker.Output]):
            assert isinstance(
                inp, PostprocWorker.Input
            ), f"Expect PostprocWorker.Input, got {type(inp)}."
            client_id = inp.rsp.client_id
            errored_cids = getattr(self, "_direct_errored_cids", None)
            if (errored_cids is not None
                    and errored_cids.get(client_id) == "terminal"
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
                                            mark_locally_finished=non_final,
                                            terminal_error=True)
            elif isinstance(output, PostprocWorker.Output) and output.is_final:
                ret_pm = getattr(self, "_direct_return_perf_metrics", None)
                if ret_pm is not None:
                    ret_pm.discard(client_id)
                prompt_info = getattr(self, "_direct_prompt_info", None)
                if prompt_info is not None:
                    prompt_info.pop(client_id, None)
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

        await self._connect_and_confirm_feedin()

        while not self._to_stop.is_set():
            pull_pipe = self._pull_pipe
            if pull_pipe is None:
                await self._to_stop.wait()
                yield None
                break
            batch = []
            try:
                inputs: Optional[List[PostprocWorker.Input]
                                 | PostprocWorker.
                                 Input] = await pull_pipe.get_async()
            except HmacVerificationError as exc:
                if getattr(self, "_pull_pipe_is_remote", False):
                    logger.warning(f"Dropped invalid postproc frame: {exc}")
                    continue
                raise

            if not isinstance(inputs, list):
                inputs = [inputs]

            saw_eof = False
            for inp in inputs:
                if inp is None:
                    saw_eof = True
                    break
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

    async def _direct_mainloop(
        self,
        handle_input: Callable[["PostprocWorker.Input", List[Any]],
                               Awaitable[None]],
    ):
        sock, meta, key = (self._direct_pull_sock, self._meta_pull_pipe,
                           self._direct_pull_hmac)
        assert sock is not None and meta is not None and key is not None

        def _send_meta_reply(identity: Optional[bytes], reply: Any) -> None:
            if identity is None or meta.socket is None:
                return
            try:
                zmq.Socket.send_multipart(
                    meta.socket, [identity, meta._prepare_data(reply)],
                    flags=zmq.NOBLOCK)
            except zmq.ZMQError as exc:
                logger.debug(
                    f"Meta reply {reply[0] if isinstance(reply, tuple) and reply else reply!r} "
                    f"send failed: {exc}")

        def _emit_terminal_error(cid: int,
                                 err_rsp: ErrorResponse,
                                 batch: List[Any],
                                 *,
                                 reason: str = "error") -> None:
            if self._direct_errored_cids.get(cid) == "terminal":
                return
            batch.append(err_rsp)
            self.end_record(cid, reason)
            self._cleanup_direct_client(cid,
                                        mark_errored=True,
                                        mark_locally_finished=True,
                                        terminal_error=True)

        async def _wrap_and_handle(
            cid: int,
            rsp: Any,
            first_sp: Any,
            pp: Any,
            dp: Any,
            st: bool,
            pm: bool,
            is_first: bool,
            batch: List[Any],
        ) -> bool:
            """Wrap and process one response, isolating any exception to ``cid``."""
            try:
                pinfo = self._direct_prompt_info.get(cid)
                sp_arg = pinfo[0] if pinfo is not None else first_sp
                pids_arg = pinfo[1] if pinfo is not None else None
                scored_arg = pinfo[2] if pinfo is not None else None
                w = wrap_direct_postproc_response(
                    rsp,
                    sp_arg,
                    pids_arg,
                    pm,
                    scored_seq_indices=scored_arg,
                )
                if (pinfo is not None and pinfo[1] is not None
                        and len(pinfo[2]) >= pinfo[3]):
                    pinfo[1] = None
                pids_arg = None
                pinfo = None
                if isinstance(w, ErrorResponse):
                    _emit_terminal_error(cid,
                                         w,
                                         batch,
                                         reason="postprocessing_error")
                    return False
                inp = (_fast_pp_input(w, sp_arg, pp, dp, st)
                       if is_first else _fast_pp_input(w))
                await handle_input(inp, batch)
                return self._direct_errored_cids.get(cid) != "terminal"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                is_final = bool(
                    getattr(getattr(rsp, "result", None), "is_final", True))
                err_rsp = ErrorResponse(
                    cid,
                    f"Postprocessing error: {exc}",
                    getattr(rsp, "request_id", -1),
                    should_abort=not is_final,
                )
                _emit_terminal_error(cid,
                                     err_rsp,
                                     batch,
                                     reason="postprocessing_error")
                return False

        async def _on_rsp(rsp, batch):
            cid = rsp.client_id
            if isinstance(rsp, ErrorResponse):
                _emit_terminal_error(cid, rsp, batch, reason="error")
                return
            if self._direct_errored_cids.get(cid) == "terminal":
                return
            if (get_frontend_id(cid),
                    get_attach_epoch(cid)) in self._retired_frontend_epochs:
                return
            if cid in self._locally_finished_client_ids:
                if getattr(getattr(rsp, "result", None), "is_final", False):
                    self._locally_finished_client_ids.pop(cid, None)
                return
            if cid in self._records:
                await _wrap_and_handle(
                    cid,
                    rsp,
                    None,
                    None,
                    None,
                    False,
                    cid in self._direct_return_perf_metrics,
                    False,
                    batch,
                )
            elif (fp := self._pre_reg_fp.pop(cid, None)) is not None:
                sp, pp, dp, st, packed_pids = fp
                fp = None
                pm = bool(getattr(sp, "return_perf_metrics", False))
                if pm:
                    self._direct_return_perf_metrics.add(cid)
                self._init_direct_prompt_info(cid, sp, packed_pids)
                packed_pids = None
                await _wrap_and_handle(
                    cid,
                    rsp,
                    sp,
                    pp,
                    dp,
                    st,
                    pm,
                    True,
                    batch,
                )
            else:
                pend_list = self._pending_direct.setdefault(cid, [])
                if len(pend_list) >= self._MAX_PENDING_CHUNKS_PER_CLIENT:
                    logger.error(
                        f"PostprocWorker pending direct chunk cap "
                        f"({self._MAX_PENDING_CHUNKS_PER_CLIENT}) exceeded for "
                        f"unmatched client {cid}; aborting request")
                    _emit_terminal_error(
                        cid,
                        ErrorResponse(
                            cid,
                            "PostprocWorker pending direct chunk capacity exceeded",
                            getattr(rsp, "request_id", -1),
                            should_abort=True,
                        ),
                        batch,
                    )
                    return
                chunk_bytes = max(1, _estimate_batch_bytes([(0, rsp)]))
                if chunk_bytes > self._MAX_PENDING_DIRECT_BYTES:
                    logger.error(
                        f"PostprocWorker pending direct byte cap "
                        f"({self._MAX_PENDING_DIRECT_BYTES}B) exceeded by single "
                        f"chunk ({chunk_bytes}B) for client {cid}; aborting request"
                    )
                    _emit_terminal_error(
                        cid,
                        ErrorResponse(
                            cid,
                            "PostprocWorker pending direct byte capacity exceeded",
                            getattr(rsp, "request_id", -1),
                            should_abort=True,
                        ),
                        batch,
                    )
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
                    saved_err = self._pending_direct_tail_error.pop(
                        evicted_cid, None)
                    self._release_pending_direct_bytes(evicted_cid)
                    evicted_rid = (getattr(evicted_rsps[0], "request_id", -1)
                                   if evicted_rsps else -1)
                    logger.error(
                        f"PostprocWorker pending direct response cap "
                        f"({self._MAX_PENDING_DIRECT_JOINS} clients / "
                        f"{self._MAX_PENDING_DIRECT_BYTES}B) exceeded; "
                        f"aborting oldest unmatched client {evicted_cid}")
                    err_rsp = saved_err or ErrorResponse(
                        evicted_cid,
                        "PostprocWorker pending direct join capacity exceeded",
                        evicted_rid,
                        should_abort=True,
                    )
                    _emit_terminal_error(evicted_cid, err_rsp, batch)

        draining = False

        async def _on_meta(m_in, batch, identity: Optional[bytes] = None):
            items = m_in if isinstance(m_in, list) else [m_in]
            m_in = None
            for it in items:
                if type(it) is not tuple or not it:
                    continue
                tag = it[0]
                if tag == "SHUTDOWN":
                    self._to_stop.set()
                    continue
                if tag == "SWEEP_FRONTEND" and len(it) >= 3:
                    fid, ep = int(it[1]), int(it[2])
                    self._sweep_retired_frontend_epoch(fid, ep)
                    _send_meta_reply(identity, ("SWEEP_ACK", fid, ep))
                    continue
                if tag in ("DEREG_FP", "DEREG_FP_SYNC") and len(it) >= 2:
                    cid = int(it[1])
                    self._cleanup_direct_client(cid,
                                                mark_errored=True,
                                                terminal_error=False)
                    if tag == "DEREG_FP_SYNC":
                        _send_meta_reply(identity, ("DEREG_ACK", cid))
                    continue
                if tag not in ("REG_FP", "REG_FP_SYNC") or len(it) < 6:
                    continue
                is_sync = tag == "REG_FP_SYNC"
                _, cid, sp, pp, dp, st = it[:6]
                packed_pids = it[6] if len(it) > 6 else None
                it = None
                try:
                    if (get_frontend_id(cid), get_attach_epoch(cid)
                        ) in self._retired_frontend_epochs:
                        self._pending_direct.pop(cid, None)
                        self._pending_direct_tail_error.pop(cid, None)
                        self._release_pending_direct_bytes(cid)
                        if is_sync:
                            _send_meta_reply(
                                identity,
                                ("REJECT", cid, "Frontend epoch retired"))
                        continue
                    if is_sync and draining:
                        _send_meta_reply(
                            identity,
                            ("REJECT", cid, "PostprocWorker shutting down"))
                        continue
                    if self._direct_errored_cids.get(cid) == "terminal":
                        self._pending_direct.pop(cid, None)
                        self._pending_direct_tail_error.pop(cid, None)
                        self._release_pending_direct_bytes(cid)
                        if is_sync:
                            _send_meta_reply(
                                identity,
                                ("REJECT", cid, "Request already terminated"))
                        continue
                    if self._direct_dereg_cids.pop(cid, False):
                        self._pending_direct.pop(cid, None)
                        self._pending_direct_tail_error.pop(cid, None)
                        self._release_pending_direct_bytes(cid)
                        if is_sync:
                            _send_meta_reply(
                                identity,
                                ("REJECT", cid, "Request already deregistered"))
                        continue
                    dp = decode_reg_fp_dp(dp)
                    pend = self._pending_direct.pop(cid, None)
                    tail_err = self._pending_direct_tail_error.pop(cid, None)
                    self._release_pending_direct_bytes(cid)
                    if not pend:
                        if (is_sync and cid not in self._pre_reg_fp
                                and len(self._pre_reg_fp)
                                >= self._MAX_PENDING_DIRECT_JOINS):
                            _send_meta_reply(identity, (
                                "REJECT", cid,
                                "PostprocWorker pending metadata capacity exceeded"
                            ))
                            continue
                        self._pre_reg_fp[cid] = (sp, pp, dp, st, packed_pids)
                        self._pre_reg_fp.move_to_end(cid)
                        packed_pids = None
                        if is_sync:
                            _send_meta_reply(identity, ("GRANT", cid))
                        else:
                            while len(self._pre_reg_fp
                                      ) > self._MAX_PENDING_DIRECT_JOINS:
                                evicted_cid, _ = self._pre_reg_fp.popitem(
                                    last=False)
                                logger.error(
                                    f"PostprocWorker pre-registered metadata cap "
                                    f"({self._MAX_PENDING_DIRECT_JOINS}) exceeded; "
                                    f"aborting oldest unmatched client {evicted_cid}"
                                )
                                _emit_terminal_error(
                                    evicted_cid,
                                    ErrorResponse(
                                        evicted_cid,
                                        "PostprocWorker pending metadata capacity exceeded",
                                        -1,
                                        should_abort=True,
                                    ),
                                    batch,
                                )
                        if tail_err is not None:
                            _emit_terminal_error(cid, tail_err, batch)
                        continue
                    if is_sync:
                        _send_meta_reply(identity, ("GRANT", cid))
                    pm = bool(getattr(sp, "return_perf_metrics", False))
                    if pm:
                        self._direct_return_perf_metrics.add(cid)
                    self._init_direct_prompt_info(cid, sp, packed_pids)
                    packed_pids = None
                    for i, rsp in enumerate(pend):
                        if self._direct_errored_cids.get(cid) == "terminal":
                            break
                        if cid in self._locally_finished_client_ids:
                            if any(
                                    getattr(getattr(r, "result", None),
                                            "is_final", False)
                                    for r in pend[i:]):
                                self._locally_finished_client_ids.pop(cid, None)
                            break
                        f = i == 0 and cid not in self._records
                        ok = await _wrap_and_handle(
                            cid,
                            rsp,
                            sp if f else None,
                            pp if f else None,
                            dp if f else None,
                            st,
                            pm,
                            f,
                            batch,
                        )
                        if not ok:
                            break
                    if (tail_err is not None
                            and self._direct_errored_cids.get(cid) != "terminal"
                            and cid not in self._locally_finished_client_ids):
                        _emit_terminal_error(cid, tail_err, batch)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    err_rsp = ErrorResponse(
                        cid,
                        f"Postprocessing metadata error: {exc}",
                        -1,
                        should_abort=True,
                    )
                    _emit_terminal_error(cid,
                                         err_rsp,
                                         batch,
                                         reason="postprocessing_error")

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
                    logger.warning(f"Failed decoding direct item: {exc}")
                    env = peek_direct_item_envelope(enc)
                    if env is not None:
                        cid, req_id, is_final = env
                        if (self._direct_errored_cids.get(cid) != "terminal" and
                                cid not in self._locally_finished_client_ids):
                            err_rsp = ErrorResponse(
                                cid,
                                f"Failed to decode direct response: {exc}",
                                req_id,
                                should_abort=not is_final,
                            )
                            if cid in self._pending_direct:
                                self._pending_direct_tail_error.setdefault(
                                    cid, err_rsp)
                            else:
                                await _on_rsp(err_rsp, batch)
                    continue
                try:
                    await _on_rsp(rsp, batch)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        f"Failed handling direct response item: {exc}")
                    cid = getattr(rsp, "client_id", None)
                    if isinstance(cid, int):
                        is_final = bool(
                            getattr(getattr(rsp, "result", None), "is_final",
                                    True))
                        _emit_terminal_error(
                            cid,
                            ErrorResponse(
                                cid,
                                f"Postprocessing error: {exc}",
                                getattr(rsp, "request_id", -1),
                                should_abort=not is_final,
                            ),
                            batch,
                            reason="postprocessing_error",
                        )

        async def _recv_meta_item() -> tuple[Optional[bytes], bytes]:
            assert meta.socket is not None
            if meta.socket_type == zmq.ROUTER:
                parts = await meta.socket.recv_multipart()
                if len(parts) < 2:
                    raise ValueError(
                        f"Malformed ROUTER meta message ({len(parts)} frames)")
                return parts[0], parts[-1]
            return None, await meta.socket.recv()

        def _drain_meta_noblock() -> list[tuple[Optional[bytes], bytes]]:
            out: list[tuple[Optional[bytes], bytes]] = []
            if meta.socket is None:
                return out
            # Call the Cython base zmq.Socket.recv directly instead of
            # zmq.Socket.recv_multipart, which dispatches to self.recv() and
            # spawns unawaited asyncio Futures on zmq.asyncio.Socket.
            for _ in range(63):
                try:
                    if meta.socket_type == zmq.ROUTER:
                        first = zmq.Socket.recv(meta.socket, flags=zmq.NOBLOCK)
                        parts = [first]
                        while meta.socket.getsockopt(zmq.RCVMORE):
                            parts.append(
                                zmq.Socket.recv(meta.socket, flags=zmq.NOBLOCK))
                        if len(parts) >= 2:
                            out.append((parts[0], parts[-1]))
                    else:
                        out.append((None,
                                    zmq.Socket.recv(meta.socket,
                                                    flags=zmq.NOBLOCK)))
                except zmq.Again:
                    break
                except Exception as exc:
                    logger.warning(
                        f"Meta socket non-blocking recv error: {exc}")
                    break
            return out

        def _drain_direct_noblock() -> list[bytes]:
            out: list[bytes] = []
            for _ in range(63):
                try:
                    out.append(zmq.Socket.recv(sock, flags=zmq.NOBLOCK))
                except zmq.Again:
                    break
                except Exception as exc:
                    logger.warning(
                        f"Direct socket non-blocking recv error: {exc}")
                    break
            return out

        def _has_open_waiters() -> bool:
            return bool(self._records or self._pending_direct
                        or self._pre_reg_fp)

        def _fail_open_waiters(
                batch: List[Any],
                reason: str = "PostprocWorker shutting down") -> None:
            open_cids: list[int] = []
            seen: set[int] = set()
            for mapping in (self._records, self._pending_direct,
                            self._pre_reg_fp):
                for cid in list(mapping.keys()):
                    if cid not in seen:
                        seen.add(cid)
                        open_cids.append(cid)
            for cid in open_cids:
                saved_err = self._pending_direct_tail_error.pop(cid, None)
                pend_rsps = self._pending_direct.get(cid)
                rid = (getattr(pend_rsps[0], "request_id", -1)
                       if pend_rsps else -1)
                err_rsp = saved_err or ErrorResponse(
                    cid, reason, rid, should_abort=False)
                _emit_terminal_error(cid, err_rsp, batch, reason="shutdown")

        async def _cancel_and_drain_direct(
            cur_meta: Optional[asyncio.Task[Any]],
            cur_dir: Optional[asyncio.Future[Any]],
            batch: List[Any],
        ) -> None:
            # Cancel pending async recv futures before synchronous NOBLOCK
            # drains so pyzmq does not leave unretrieved zmq.Again futures.
            for fut, kind in ((cur_meta, "meta"), (cur_dir, "dir")):
                if fut is None:
                    continue
                if fut.done():
                    if not fut.cancelled():
                        try:
                            res = fut.result()
                        except Exception as exc:
                            logger.warning(
                                f"Dropped {kind} frame during drain: {exc}")
                        else:
                            if kind == "meta":
                                ident, raw_m = res
                                try:
                                    await _on_meta(meta._parse_data(raw_m),
                                                   batch,
                                                   identity=ident)
                                except Exception as exc:
                                    logger.warning(
                                        f"Dropped invalid meta frame: {exc}")
                            else:
                                await _dispatch_direct(res, batch)
                else:
                    fut.cancel()
                    try:
                        await fut
                    except (asyncio.CancelledError, Exception):
                        pass
            for ident, raw_m in _drain_meta_noblock():
                try:
                    await _on_meta(meta._parse_data(raw_m),
                                   batch,
                                   identity=ident)
                except Exception as exc:
                    logger.warning(f"Dropped invalid meta frame: {exc}")
            for extra_raw in _drain_direct_noblock():
                await _dispatch_direct(extra_raw, batch)

        async def _consume_meta_task(completed_meta: asyncio.Task[Any],
                                     batch: List[Any]) -> None:
            try:
                ident, raw_m = completed_meta.result()
                await _on_meta(meta._parse_data(raw_m), batch, identity=ident)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Dropped invalid meta frame: {exc}")
            for ident, raw_m in _drain_meta_noblock():
                try:
                    await _on_meta(meta._parse_data(raw_m),
                                   batch,
                                   identity=ident)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(f"Dropped invalid meta frame: {exc}")

        async def _consume_dir_future(completed_dir: asyncio.Future[Any],
                                      batch: List[Any]) -> None:
            try:
                first_raw = completed_dir.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Direct socket recv error (dropping): {exc}")
                return
            await _dispatch_direct(first_raw, batch)
            for extra_raw in _drain_direct_noblock():
                await _dispatch_direct(extra_raw, batch)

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

        t_leg: Optional[asyncio.Task[Any]] = (asyncio.create_task(
            self._pull_pipe.get_async()) if self._pull_pipe is not None else
                                              None)
        t_meta: Optional[asyncio.Task[Any]] = asyncio.create_task(
            _recv_meta_item())
        t_dir: Optional[asyncio.Future[Any]] = asyncio.ensure_future(
            sock.recv())
        t_stop: asyncio.Task[Any] = asyncio.create_task(self._to_stop.wait())
        t_drain: Optional[asyncio.Task[Any]] = asyncio.create_task(
            self._to_drain.wait())
        legacy_closed = t_leg is None
        legacy_drain_deadline: Optional[float] = None
        shutdown_drain_deadline: Optional[float] = None
        loop = asyncio.get_running_loop()
        try:
            while True:
                wait_set: set[asyncio.Future[Any]] = {t_stop}
                if t_drain is not None:
                    wait_set.add(t_drain)
                if t_meta is not None:
                    wait_set.add(t_meta)
                if t_dir is not None:
                    wait_set.add(t_dir)
                if t_leg is not None:
                    wait_set.add(t_leg)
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
                meta_done = t_meta if (t_meta is not None
                                       and t_meta in done) else None
                dir_done = t_dir if (t_dir is not None
                                     and t_dir in done) else None
                leg_done = t_leg if (t_leg is not None
                                     and t_leg in done) else None
                drain_done = t_drain is not None and t_drain in done
                done = None
                batch: Optional[List[Any]] = []
                if meta_done is not None:
                    t_meta = None
                    await _consume_meta_task(meta_done, batch)
                    meta_done = None
                    t_meta = asyncio.create_task(_recv_meta_item())
                if dir_done is not None:
                    t_dir = None
                    await _consume_dir_future(dir_done, batch)
                    dir_done = None
                    t_dir = asyncio.ensure_future(sock.recv())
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
                                t_meta = asyncio.create_task(_recv_meta_item())
                                t_dir = asyncio.ensure_future(sock.recv())
                                legacy_drain_deadline = (
                                    loop.time() + self._legacy_close_drain_s)
                    elif self._pull_pipe is not None:
                        t_leg = asyncio.create_task(self._pull_pipe.get_async())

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
            for t in (t_leg, t_meta, t_dir, t_stop, t_drain):
                if t is None:
                    continue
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
            self._loop = asyncio.get_running_loop()
            try:
                await asyncio.gather(self._batched_put())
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

    from ...executor.direct_postproc import arm_parent_death_signal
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
                        ok = client.confirm_offload_feedin_ready(
                            session_nonce,
                            int(attach_epoch),
                            int(ppw_idx),
                        ).remote(timeout=rem)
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
