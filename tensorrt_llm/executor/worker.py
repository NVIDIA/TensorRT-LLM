# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import multiprocessing
import os
import pickle  # nosec B403
import socket
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from queue import Empty
from typing import Any, List, Optional

import zmq

from tensorrt_llm.logger import logger

from .._startup_errors import (StartupErrorInfo, classify_startup_error,
                               wrap_worker_startup_error)
from .._utils import mpi_comm, mpi_rank, print_all_stacks
from ..llmapi.engine_client.postproc_worker import (PostprocWorker,
                                                    postproc_worker_main)
from ..llmapi.llm_args import BaseLlmArgs, TorchLlmArgs
from ..llmapi.tokenizer import TokenizerBase
from ..llmapi.tracer import VizTracer, set_global_tracer
from ..llmapi.utils import ManagedThread, logger_debug, print_traceback_on_error
from ._load_balance_env import (LAUNCH_QUEUES_ENV, configure_moe_launch_queues,
                                uses_collective_shutdown)
from ._offload_session import (OFFLOAD_REMOTE_ZMQ_HWM, OffloadFeedinAuth,
                               assert_non_wildcard_tcp_endpoint,
                               offload_tcp_keepalive_socket_options,
                               poll_zmq_monitor_events, read_offload_ppw_ready,
                               write_offload_gen_error)
from .base_worker import BaseWorker, _init_hf_modules, pack_final_responses
from .direct_postproc import Rank0DirectControlServer
from .ipc import (FusedIpcQueue, HmacVerificationError, IpcQueue,
                  RawServeEngineFrame)
from .mpi_session import set_mpi_session_cpp
from .packed_postproc import pack_postproc_responses, streaming_clients
from .request import (CancellingRequest, GenerationRequest, StartProfileRequest,
                      StopProfileRequest)
from .rpc_worker_mixin import RpcWorkerMixin
from .utils import (ErrorResponse, IntraProcessQueue, OffloadWorkerConfig,
                    PostprocWorkerConfig, RequestError, RequestRejectedError,
                    SupervisedWorkerConfig, WorkerCommIpcAddrs,
                    _check_collective_rpc_guard)
from .worker_process_monitor import capture_worker_process_identity
from .zmq_wire.transport import StrictProtoWireError, get_zmq_wire_mode

__all__ = [
    "GenerationExecutorWorker",
]

# Home of the architecture registries, imported on demand: a worker that never
# touches the PyTorch model zoo should not pay for it.
_MODELING_UTILS_MODULE = "tensorrt_llm._torch.models.modeling_utils"

# Probed (not imported) in shutdown() so a non-MegaMoE run does not pull in
# the MoE stack just to release an empty cache. Must stay in sync with the
# real module path -- a mismatch silently degrades the release to a no-op.
_MEGA_MOE_DEEPGEMM_MODULE = (
    "tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_deepgemm")
_MEGA_MOE_CUTEDSL_MODULE = (
    "tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op")
_PY_EXECUTOR_MODULE = "tensorrt_llm._torch.pyexecutor.py_executor"

# Serializes the lazy check-then-start of ManagedThread in start_thread().
# Kept module-level because unit tests bind start_thread() onto lightweight
# worker stubs without running GenerationExecutorWorker.__init__.
_START_THREAD_LOCK = threading.Lock()


class GenerationExecutorWorker(RpcWorkerMixin, BaseWorker):

    def __init__(
        self,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
        hf_model_dir: Optional[Path] = None,
        tokenizer: Optional[TokenizerBase] = None,
        llm_args: Optional[BaseLlmArgs] = None,
        rpc_addr: Optional[str] = None,
        hmac_key: bytes = b"",
        defer_start_worker: bool = False,
        offload_force_router_rpc: bool = False,
    ) -> None:
        super().__init__(
            postproc_worker_config=postproc_worker_config,
            is_llm_executor=is_llm_executor,
            hf_model_dir=hf_model_dir,
            tokenizer=tokenizer,
            llm_args=llm_args,
            defer_start_worker=defer_start_worker,
        )
        self.rpc_server = None
        self._offload_force_router_rpc = bool(offload_force_router_rpc)
        self._offload_session_identity: Optional[dict] = None
        self._offload_attach_epoch_lock = threading.Lock()
        self._offload_attach_epoch: int = 0
        self._offload_feedin_lock = threading.Lock()
        self._offload_feedin_auth: list[OffloadFeedinAuth] = []
        self._offload_feedin_cfg: Optional[OffloadWorkerConfig] = None
        self._offload_feedin_count: int = 0
        self._offload_feedin_epoch: int = 0
        self._offload_feedin_peer_fds: list[set[int]] = []
        self._offload_feedin_owner_fds: list[Optional[int]] = []
        # A handshake adds a lane with None until GEN sends its challenge.
        self._offload_feedin_probes: dict[int, bytes | None] = {}
        self._offload_feedin_pending: list[deque[tuple[bytes, float,
                                                       list[int]]]] = []
        self._offload_feedin_monitors: list[zmq.Socket] = []
        self._offload_feedin_queues: list = []
        self._offload_session_fatal_callback = None

        if (self.llm_args is not None
                and getattr(self.llm_args, "enable_resource_governor", False)):
            self._resource_governor_queue = IntraProcessQueue()

        self.setup_engine()

        # Setup RPC server for stats (skip init_rpc_worker to keep IPC response queue)
        # Only set up if rpc_addr is provided (for stats RPC support)
        if rpc_addr is not None:
            assert hmac_key, "hmac_key is required when rpc_addr is set"
            self.rpc_addr = rpc_addr
            self.hmac_key = hmac_key
            self.start_rpc_server()  # Reuse from RpcWorkerMixin

        self.await_response_thread = ManagedThread(
            self.await_response_task,
            error_queue=self._error_queue,
            name="await_response_thread")

    def get_offload_session_identity(self) -> Optional[dict]:
        """Authenticated session identity probed by the coordinator before attach."""
        return self._offload_session_identity

    def claim_offload_attach_epoch(self, session_nonce: str) -> dict:
        """Verify live GEN session identity and mint a monotonically increasing attach epoch."""
        import hmac as _hmac

        ident = self._offload_session_identity
        if not isinstance(ident, dict):
            return {"matched": False}
        expected_nonce = str(ident.get("session_nonce", ""))
        if not expected_nonce or not _hmac.compare_digest(
                expected_nonce, str(session_nonce)):
            return {"matched": False}
        with self._offload_attach_epoch_lock:
            self._offload_attach_epoch += 1
            epoch = self._offload_attach_epoch
            feedin_lock = getattr(self, "_offload_feedin_lock", None)
            if feedin_lock is not None:
                with feedin_lock:
                    for auth in self._offload_feedin_auth:
                        auth.allow_epoch(epoch)
                    self._offload_feedin_epoch = epoch
                    # Existing connections belong to the previous epoch.
                    self._offload_feedin_peer_fds = [
                        set() for _ in range(self._offload_feedin_count)
                    ]
                    self._offload_feedin_probes.clear()
                    self._offload_feedin_owner_fds = [
                        None
                    ] * self._offload_feedin_count
        return {
            "matched": True,
            "session_nonce": expected_nonce,
            "req_addr": ident.get("req_addr"),
            "deployment_id": ident.get("deployment_id"),
            "attach_epoch": epoch,
        }

    def start_offload_feedin_monitor(
        self,
        result_queues: list,
        monitors: Optional[list] = None,
    ) -> None:
        """Let the response publisher own both directions of each PAIR socket."""
        queues = [getattr(q, "queue", q) for q in result_queues]
        if monitors is None:
            monitors = [
                q.get_monitor_socket(zmq.EVENT_ACCEPTED
                                     | zmq.EVENT_HANDSHAKE_SUCCEEDED
                                     | zmq.EVENT_DISCONNECTED) for q in queues
            ]
        with self._offload_feedin_lock:
            self._offload_feedin_count = len(queues)
            self._offload_feedin_peer_fds = [set() for _ in queues]
            self._offload_feedin_owner_fds = [None] * len(queues)
            self._offload_feedin_probes = {}
            self._offload_feedin_pending = [deque() for _ in queues]
            self._offload_feedin_monitors = monitors
            self._offload_feedin_queues = queues

    def _poll_offload_feedin(self) -> None:
        """Process receipts even when the engine has no more responses."""
        retired: list[int] = []
        with self._offload_feedin_lock:
            epoch = self._offload_feedin_epoch
            probes = self._offload_feedin_probes
            for idx, q in enumerate(self._offload_feedin_queues):
                pending = self._offload_feedin_pending[idx]
                peers = self._offload_feedin_peer_fds[idx]
                mon = self._offload_feedin_monitors[idx]
                for ev, fd in poll_zmq_monitor_events(mon):
                    if ev == zmq.EVENT_ACCEPTED:
                        peers.add(fd)
                    elif ev == zmq.EVENT_HANDSHAKE_SUCCEEDED:
                        # POLLOUT can refer to the old pipe. Only a new CURVE
                        # handshake starts a fresh round trip after a reset.
                        if self._offload_feedin_owner_fds[idx] is None:
                            probes[idx] = None
                    elif ev == zmq.EVENT_DISCONNECTED:
                        peers.discard(fd)
                        if self._offload_feedin_owner_fds[idx] == fd:
                            self._offload_feedin_owner_fds[idx] = None
                        if not peers:
                            probes.pop(idx, None)

                # CURVE authenticates the peer. Echoing the random token proves
                # delivery on this PAIR pipe and identifies the actual peer FD.
                while q.socket.poll(0, zmq.POLLIN):
                    frame = q.socket.recv(zmq.NOBLOCK, copy=False)
                    token = frame.bytes
                    if token == probes.get(idx):
                        fd = frame.get(zmq.SRCFD)
                        if fd in peers:
                            self._offload_feedin_owner_fds[idx] = fd
                            del probes[idx]
                    elif pending and token == pending[0][0]:
                        retired.extend(pending.popleft()[2])

                if pending:
                    if self._offload_feedin_owner_fds[idx] is None:
                        raise RuntimeError(
                            f"PostprocWorker {idx} feed-in disconnected with "
                            "unacknowledged responses")
                    if time.monotonic() >= pending[0][1]:
                        raise TimeoutError(
                            f"PostprocWorker {idx} feed-in ACK timed out")
                if epoch and peers and idx in probes and probes[idx] is None:
                    token = os.urandom(16)
                    try:
                        q.put_nowait((epoch, token, None))
                    except zmq.Again:
                        continue
                    probes[idx] = token

        for cid in retired:
            self._pop_result(cid)

    def stop_offload_feedin_monitor(self) -> None:
        # ZeroMqQueue.close owns the monitor sockets. Do not touch the
        # publisher's sockets from the shutdown thread.
        with self._offload_feedin_lock:
            self._offload_feedin_queues = []
            self._offload_feedin_owner_fds = [None] * self._offload_feedin_count

    def get_offload_feedin_status(self,
                                  session_nonce: Optional[str] = None) -> dict:
        """Return per-PPW live feed-in handshake status for the active attach epoch."""
        import hmac as _hmac

        ident = self._offload_session_identity
        if session_nonce is not None:
            if not isinstance(ident, dict):
                return {
                    "ready": False,
                    "epoch": 0,
                    "connected": [],
                    "expected": 0,
                }
            expected_nonce = str(ident.get("session_nonce", ""))
            if not expected_nonce or not _hmac.compare_digest(
                    expected_nonce, str(session_nonce)):
                return {
                    "ready": False,
                    "epoch": 0,
                    "connected": [],
                    "expected": 0,
                }
        with self._offload_feedin_lock:
            n = self._offload_feedin_count
            connected = [
                fd is not None for fd in self._offload_feedin_owner_fds
            ]
            epoch = self._offload_feedin_epoch
        ready = (n == 0) or (epoch > 0 and all(connected))
        cfg = getattr(self, "_offload_feedin_cfg", None)
        # PPWs probe "connected" before the coordinator publishes "ready".
        # Keep shared filesystem I/O outside the monitor lock.
        if ready and cfg is not None:
            ready = read_offload_ppw_ready(
                os.path.dirname(cfg.direct_ppw_endpoints_file),
                auth_key=cfg.auth_key,
                expected_session_nonce=cfg.session_nonce,
                expected_deployment_id=cfg.deployment_id,
                expected_num_ppw=n,
                expected_attach_epoch=epoch)
            with self._offload_feedin_lock:
                if epoch != self._offload_feedin_epoch or (
                        None in self._offload_feedin_owner_fds):
                    ready = False
        return {
            "ready": ready,
            "epoch": epoch,
            "connected": connected,
            "expected": n,
        }

    def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: Optional[dict] = None,
        non_block: bool = False,
        unique_reply_rank: Optional[int] = None,
        target_ranks: int | list[int] | None = None,
    ) -> list:
        """Call a worker method directly and return its result in a list.

        Only blocking calls without rank selection are supported. Runtime-memory
        methods coordinate multi-rank execution internally; other methods require
        a single-rank deployment, as with the MPI proxy dispatchers.
        """
        _check_collective_rpc_guard(self.llm_args.parallel_config.world_size,
                                    unique_reply_rank,
                                    target_ranks,
                                    method=method)
        if non_block:
            raise NotImplementedError(
                "GenerationExecutorWorker collective_rpc only supports blocking calls."
            )
        return [getattr(self, method)(*args, **(kwargs or {}))]

    def start_thread(self, thread: ManagedThread) -> None:
        is_reload_leader = getattr(self, "_is_forward_hot_reload_leader", None)
        if not (self.engine.can_enqueue_requests()
                or self._is_checkpoint_leader() or
                (callable(is_reload_leader) and is_reload_leader())):
            return
        if thread.is_alive():
            return
        with _START_THREAD_LOCK:
            if thread.is_alive():
                return
            if thread.ident is not None:
                # Already exited: either stop() at shutdown (nothing to surface) or
                # an engine event-loop crash, where restarting masks it into a peer
                # MPI-collective hang. Wrap, since start() runs on every submit().
                err = getattr(self.engine, "_event_loop_error", None)
                if err is not None:
                    raise RequestError(str(err)) from err
                return
            thread.start()

    supervised_config: Optional[SupervisedWorkerConfig] = None
    publisher_failure: Optional[Future] = None
    _publisher_stop_timed_out = False
    _tokenizer_dir: Optional[str] = None

    def await_response_task(self) -> bool:
        if self.publisher_failure is None:
            if getattr(self, "_offload_feedin_queues", None):
                try:
                    self._poll_offload_feedin()
                except (RuntimeError, TimeoutError, zmq.ZMQError) as exc:
                    self.stop_offload_feedin_monitor()
                    self._await_response_helper._fail_offload_postproc_session(
                        exc)
                    return False
            return self._await_response_helper()
        try:
            if self._await_response_helper():
                return True
            error = getattr(self.engine, "_event_loop_error", None)
            raise RuntimeError(
                "Supervised publisher stopped unexpectedly") from error
        except Exception as exc:
            # Return False so ManagedThread cannot retry a failed publication.
            self.publisher_failure.set_exception(exc)
            return False

    def start(self):
        # Stats and KV events are now fetched on-demand via RPC,
        # so we only need to start the response thread
        self.start_thread(self.await_response_thread)

    def shutdown(self):

        if getattr(self, "doing_shutdown", False):
            return
        if not uses_collective_shutdown(getattr(self, "llm_args", None)):
            self._shutdown_rank_local()
            return
        self.doing_shutdown = True
        shutdown_succeeded = False

        try:
            logger_debug(f'Worker {mpi_rank()} shutdown...\n', "yellow")

            shutdown_error = None
            # The server references this worker; a long-lived worker process would
            # otherwise keep one server, its threads and sockets per LLM it hosted.
            if self.rpc_server is not None:
                try:
                    self.rpc_server.shutdown()
                    self.rpc_server = None
                except BaseException as error:
                    shutdown_error = error
            try:
                self.stop_offload_feedin_monitor()
            except BaseException:
                pass
            # Reach the engine only through self.engine: a local reference or
            # bound method would keep it alive through the gc.collect() below.
            if self.engine is not None:
                local_safe = bool(
                    getattr(self, "_engine_shutdown_completed", False))
                if not local_safe:
                    try:
                        thread = getattr(self, "await_response_thread", None)
                        if thread is not None and thread.is_alive():
                            if self._publisher_stop_timed_out:
                                raise RuntimeError(
                                    "Response publisher is still running")
                            thread.stop()
                            thread.join()

                        self.engine.shutdown()
                        self._engine_shutdown_completed = True
                        local_safe = True
                    except BaseException as error:
                        shutdown_error = error
                try:
                    if getattr(self.engine, "terminal_cleanup",
                               None) is not None:
                        if getattr(self.engine, "shutdown_all_ranks", False):
                            self.engine.terminal_cleanup(local_safe=local_safe)
                        elif local_safe:
                            self.engine.terminal_cleanup()
                except BaseException as error:
                    if shutdown_error is None:
                        shutdown_error = error

                if (self.llm_args.backend == "pytorch"
                        and hasattr(self, "checkpoint_loader")
                        and self.checkpoint_loader is not None
                        and shutdown_error is None):
                    try:
                        self.checkpoint_loader.cleanup()
                    except BaseException as error:
                        shutdown_error = error
                    else:
                        self.checkpoint_loader = None

            # Keep every rank aligned before entering the next collective phase.
            # A rank-local engine or checkpoint failure must prevent peers from
            # advancing to symmetric-buffer release and process-group teardown.
            shutdown_failures = mpi_comm().allgather(
                None if shutdown_error is
                None else f"{type(shutdown_error).__name__}: {shutdown_error}")
            shutdown_failures = [
                f"rank {rank}: {failure}"
                for rank, failure in enumerate(shutdown_failures)
                if failure is not None
            ]
            if shutdown_failures:
                if shutdown_error is not None:
                    raise shutdown_error
                raise RuntimeError("Worker shutdown failed: " +
                                   "; ".join(shutdown_failures))

            # MegaMoE's NVLink symmetric-memory activation workspaces are
            # rendezvoused over the EP group, so they must go before the
            # destroy_process_group() below.
            mega_moe = sys.modules.get(_MEGA_MOE_DEEPGEMM_MODULE)
            symm_release_error = None
            if mega_moe is not None:
                try:
                    mega_moe.release_symm_buffer_cache()
                except BaseException as error:
                    symm_release_error = error
            cutedsl_megamoe = sys.modules.get(_MEGA_MOE_CUTEDSL_MODULE)
            if (cutedsl_megamoe is not None
                    and cutedsl_megamoe.IS_MEGAMOE_OP_AVAILABLE):
                try:
                    py_executor_mod = sys.modules.get(_PY_EXECUTOR_MODULE)
                    if not (py_executor_mod is not None
                            and py_executor_mod.has_live_py_executors()):
                        cutedsl_megamoe.release_megamoe_caches()
                except BaseException as error:
                    if symm_release_error is None:
                        symm_release_error = error
            # No rank may destroy its process group while a peer still needs that
            # group to retry symmetric-buffer destruction.
            symm_release_failures = mpi_comm().allgather(
                None if symm_release_error is None else
                f"{type(symm_release_error).__name__}: {symm_release_error}")
            symm_release_failures = [
                f"rank {rank}: {failure}"
                for rank, failure in enumerate(symm_release_failures)
                if failure is not None
            ]
            if symm_release_failures:
                if symm_release_error is not None:
                    raise symm_release_error
                raise RuntimeError("MegaMoE symm-buffer release failed: " +
                                   "; ".join(symm_release_failures))

            # Destroy torch distributed process groups so that NCCL communicators
            # are torn down cleanly before MPI session shutdown and process exit.
            # This is done here (not in PyExecutor.shutdown()) because the MPI
            # worker owns the process group. In the Ray path the process group
            # belongs to RayWorkerWrapper and must not be destroyed by the engine.
            import torch.distributed
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()

            # Forward any direct-sender / engine drain error recorded during
            # engine.shutdown() into _error_queue before dropping self.engine
            # without masking an earlier background error.
            if self.engine is not None:
                eng_err = getattr(self.engine, "_event_loop_error", None)
                err_q = getattr(self, "_error_queue", None)
                if eng_err is not None and err_q is not None and err_q.empty():
                    err_q.put(eng_err)

            # Every step a retry would repeat has succeeded, so drop the engine
            # now: the gc.collect() below can free it only once nothing
            # references it.
            self.engine = None
            self._engine_shutdown_completed = False

            # Return this rank's GPU memory to the driver. Under an external MPI
            # launch (mpirun/srun, e.g. CI), the worker process is long-lived and
            # shared across successive LLM instances: a new GenerationExecutorWorker
            # is built for each LLM, but the OS process -- and with it the CUDA
            # context and PyTorch caching allocator -- persists.
            gc.collect()
            torch.cuda.empty_cache()

            shutdown_succeeded = True
            logger_debug(f"Worker {mpi_rank()} shutdown done.\n", "yellow")

            # Raise background-thread errors only after the commit above, which
            # every rank has reached, so a retry cannot re-enter collectives.
            self._handle_background_error()
        finally:
            # A failed collective shutdown can be retried only explicitly.
            self._collective_shutdown_failed = not shutdown_succeeded
            if not shutdown_succeeded:
                self.doing_shutdown = False

    def _shutdown_rank_local(self):
        """Best-effort teardown for configurations without collective EP resources."""
        self.doing_shutdown = True

        logger_debug(f'Worker {mpi_rank()} shutdown...\n', "yellow")

        # The server references this worker; a long-lived worker process would
        # otherwise keep one server, its threads and sockets per LLM it hosted.
        if self.rpc_server is not None:
            self.rpc_server.shutdown()
            self.rpc_server = None
        try:
            self.stop_offload_feedin_monitor()
        except BaseException:
            pass

        if self.engine is not None:
            thread = getattr(self, "await_response_thread", None)
            if thread is not None and thread.is_alive():
                if self._publisher_stop_timed_out:
                    raise RuntimeError("Response publisher is still running")
                thread.stop()
                thread.join()

            self.engine.shutdown()
            eng_err = getattr(self.engine, "_event_loop_error", None)
            err_q = getattr(self, "_error_queue", None)
            if eng_err is not None and err_q is not None and err_q.empty():
                err_q.put(eng_err)
            # Call the hook without binding it to a local: a bound method
            # would keep the engine reachable through the gc.collect() below,
            # so its reference cycles, and the GPU memory they hold, would
            # outlive this shutdown.
            if getattr(self.engine, "local_cleanup", None) is not None:
                self.engine.local_cleanup()
            self.engine = None

            if (self.llm_args.backend == "pytorch"
                    and hasattr(self, "checkpoint_loader")
                    and self.checkpoint_loader is not None):
                self.checkpoint_loader.cleanup()
                self.checkpoint_loader = None

        # MegaMoE's NVLink symmetric-memory activation workspaces are
        # rendezvoused over the EP group, so they must go before the
        # destroy_process_group() below. Never let a failure here escape:
        # doing_shutdown is already set, so a retry would no-op, and skipping
        # the teardown below would leave NCCL communicators alive -- turning a
        # MegaMoE-only failure into a worker teardown hang.
        mega_moe = sys.modules.get(_MEGA_MOE_DEEPGEMM_MODULE)
        if mega_moe is not None:
            try:
                mega_moe.release_symm_buffer_cache()
            except Exception as e:
                logger.error(
                    f"Failed to release MegaMoE symm buffers on shutdown: {e}")
        cutedsl_megamoe = sys.modules.get(_MEGA_MOE_CUTEDSL_MODULE)
        if (cutedsl_megamoe is not None
                and cutedsl_megamoe.IS_MEGAMOE_OP_AVAILABLE):
            try:
                py_executor_mod = sys.modules.get(_PY_EXECUTOR_MODULE)
                if not (py_executor_mod is not None
                        and py_executor_mod.has_live_py_executors()):
                    cutedsl_megamoe.release_megamoe_caches()
            except Exception as e:
                logger.error(
                    f"Failed to release CuteDSL MegaMoE caches on shutdown: {e}"
                )

        # Destroy torch distributed process groups so that NCCL communicators
        # are torn down cleanly before MPI session shutdown and process exit.
        # This is done here (not in PyExecutor.shutdown()) because the MPI
        # worker owns the process group. In the Ray path the process group
        # belongs to RayWorkerWrapper and must not be destroyed by the engine.
        import torch.distributed
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

        # Return this rank's GPU memory to the driver. Under an external MPI
        # launch (mpirun/srun, e.g. CI), the worker process is long-lived and
        # shared across successive LLM instances, so the previous model's
        # reservation would otherwise carry into the next LLM in this process.
        gc.collect()
        torch.cuda.empty_cache()

        # Check if there are any errors from the threads before shutdown.
        self._handle_background_error()

        logger_debug(f"Worker {mpi_rank()} shutdown done.\n", "yellow")

    def block_subordinates(self):
        if self.rank != 0:
            from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
            from tensorrt_llm._torch.pyexecutor.scheduled_encoder_executor import \
                ScheduledEncoderExecutor
            if isinstance(self.engine, (PyExecutor, ScheduledEncoderExecutor)):
                self.engine.wait_shutdown()


def _supervised_requests(request_queue: IpcQueue, owner_queue: IpcQueue,
                         worker: GenerationExecutorWorker) -> Iterator[object]:
    """Wake intake on publisher failure even if both ZMQ sockets stay idle."""
    failure = worker.publisher_failure
    assert failure is not None
    reader, writer = socket.socketpair()
    with reader, writer:
        # Closing the writer makes the reader ready without sharing a ZMQ socket.
        failure.add_done_callback(lambda _: writer.close())
        yield from _poll_supervised_requests(request_queue, owner_queue, worker,
                                             reader.fileno(), failure)


def _poll_supervised_requests(request_queue: IpcQueue, owner_queue: IpcQueue,
                              worker: GenerationExecutorWorker, wake_fd: int,
                              failure: Future) -> Iterator[object]:
    from .zmq_wire.transport import (ChannelTag, FrameFormatError,
                                     unpack_raw_frame)
    from .zmq_wire.worker_bridge import (FrontendPermissionError,
                                         worker_decode_raw_frame)

    poller = zmq.Poller()
    poller.register(wake_fd, zmq.POLLIN)
    poller.register(request_queue.socket, zmq.POLLIN)
    poller.register(owner_queue.socket, zmq.POLLIN)
    while True:
        # Hold no request while the next poll() blocks.
        frame = items = item = payload = None
        ready = dict(poller.poll())
        if failure.done():
            failure.result()
        try:
            if owner_queue.socket in ready:
                frame = owner_queue.get(timeout=0)
                tag, sub_tag, payload = unpack_raw_frame(frame.data,
                                                         owner_queue.hmac_key,
                                                         verify_hmac=False)
                if (tag, sub_tag, payload) == (ChannelTag.SHUTDOWN_SENTINEL, 0,
                                               b""):
                    return
            if request_queue.socket not in ready:
                continue
            frame = request_queue.get(timeout=0)
            items = worker_decode_raw_frame(frame.data,
                                            request_queue.hmac_key,
                                            worker=worker,
                                            strict=True,
                                            verify_hmac=False)
        except Empty:
            continue
        except (FrameFormatError, StrictProtoWireError,
                FrontendPermissionError) as exc:
            logger.warning(str(exc))
            continue
        for item in items:
            if failure.done():
                failure.result()
            if item is None:
                return
            yield item


def _incoming_requests(
    request_queue: IpcQueue,
    worker: BaseWorker | None = None,
    serve_engine_wire_mode: str = "off",
    *,
    ignore_hmac_errors: bool = False,
    fatal_check: Optional[Callable[[], Optional[Exception]]] = None,
) -> Iterator[object]:
    """Yield the proxy's requests until its shutdown sentinel arrives.

    With TRTLLM_PROXY_BATCH_REQUESTS=1 the proxy sends a burst of requests as
    one list of pickled requests. ``request_queue.get()`` has already
    authenticated that message, and with it every payload inside.

    With TLLM_ENGINE_PROTO_MODE=auto|strict the proxy may also send
    serve_engine.v1 frames, which ``request_queue.get()`` returns as
    RawServeEngineFrame after checking their HMAC; in strict mode it sends
    nothing else. A request in such a frame that cannot be rebuilt is yielded
    as the ErrorResponse that fails only that request.
    """
    strict = serve_engine_wire_mode == "strict"
    auth_errs: tuple[type[Exception], ...] = (HmacVerificationError, )
    if ignore_hmac_errors:
        from .zmq_wire.transport import FrameAuthError, FrameFormatError
        auth_errs = (HmacVerificationError, FrameAuthError, FrameFormatError)
    while True:
        if fatal_check is not None:
            fatal_err = fatal_check()
            if fatal_err is not None:
                raise fatal_err
        try:
            msg = request_queue.get()
        except Empty:
            if fatal_check is None:
                raise
            fatal_err = fatal_check()
            if fatal_err is not None:
                raise fatal_err
            continue
        except zmq.Again:
            if fatal_check is not None:
                fatal_err = fatal_check()
                if fatal_err is not None:
                    raise fatal_err
            continue
        except auth_errs as exc:
            if ignore_hmac_errors:
                logger.warning(
                    f"Rank 0 dropped unauthenticated request frame: {exc}")
                continue
            raise
        if msg is None:
            break
        if isinstance(msg, RawServeEngineFrame):
            from .zmq_wire.worker_bridge import worker_decode_raw_frame
            for item in worker_decode_raw_frame(msg.data,
                                                request_queue.hmac_key,
                                                worker=worker,
                                                strict=strict,
                                                verify_hmac=False):
                if item is None:
                    return
                yield item
        elif strict:
            from .zmq_wire.transport import StrictProtoWireError
            raise StrictProtoWireError(
                "Strict serve_engine ZMQ mode rejected a pickled request "
                f"message ({type(msg).__name__})")
        elif isinstance(msg, list):
            for payload in msg:
                yield pickle.loads(payload)  # nosec B301
        else:
            yield msg
        # Hold no request while the next get() blocks.
        msg = item = payload = None


_AWAIT_RESPONSE_STOP_TIMEOUT_S = 60.0
_RELAY_QUIT_SHUTDOWN_TIMEOUT_S = 5.0


def _run_worker_pre_barrier_prelude(llm_args: Optional[BaseLlmArgs]) -> None:
    """Replay env overrides, configure MoE launch queues, and sync MPI ranks.

    Keep in sync with the inline pre-barrier prelude in ``worker_main`` (kept
    inline there so ``worker_main`` retains its standalone launch-queue flow).
    """
    launch_queues = os.environ.get(LAUNCH_QUEUES_ENV)
    if llm_args is not None and llm_args.env_overrides:
        # MPI may have cached the parent's environment before this worker was
        # spawned, so replay overrides before any rebalance state is inspected.
        os.environ.update(llm_args.env_overrides)

    # Configure per-layer dynamic EPLB before MPI or CUDA state is created.
    if llm_args is not None and llm_args.backend == "pytorch":
        queue_overrides = configure_moe_launch_queues(
            getattr(llm_args, "moe_config", None),
            llm_args.env_overrides,
            initial_setting=launch_queues)
        if queue_overrides is not llm_args.env_overrides:
            llm_args.env_overrides = queue_overrides

    def _print_stacks() -> None:
        counter = 0
        while True:
            time.sleep(print_stacks_period)
            counter += 1
            logger.error(f"Printing stacks {counter} times")
            print_all_stacks()

    print_stacks_period = int(
        os.getenv("TRTLLM_WORKER_PRINT_STACKS_PERIOD", "-1"))
    if print_stacks_period > 0:
        print_stacks_thread = threading.Thread(target=_print_stacks,
                                               daemon=True)
        print_stacks_thread.start()

    mpi_comm().barrier()


def _run_worker_post_barrier_prelude(
    llm_args: Optional[BaseLlmArgs],
    tracer_init_kwargs: Optional[dict[str, object]],
    torch_external_model_modules: Optional[dict[str, str]],
    *,
    entry_name: str,
) -> bool:
    """Run post-barrier setup shared by ``worker_main`` and ``direct_worker_main``."""
    if llm_args is not None and llm_args.trust_remote_code:
        _init_hf_modules()

    logger_debug(f"Worker {mpi_rank()} entering {entry_name}...\n", "green")

    is_leader: bool = mpi_rank() == 0
    if tracer_init_kwargs is not None and is_leader:
        tracer = VizTracer(**tracer_init_kwargs)
        tracer.register_exit()
        tracer.start()
        set_global_tracer(tracer)

    # Architectures the driver registered from outside the built-in zoo, as
    # module names. Declaring them leaves this process's zoo lazy: the one
    # module behind an architecture is imported when that architecture is
    # looked up, not because the driver happened to have imported it. An empty
    # declaration is still worth making once the registries exist, so a worker
    # reused by a driver without custom modules releases the previous driver's
    # providers; before that there is nothing registered to release.
    if torch_external_model_modules or _MODELING_UTILS_MODULE in sys.modules:
        from tensorrt_llm._torch.models.modeling_utils import \
            register_external_model_modules
        register_external_model_modules(torch_external_model_modules or {})

    return is_leader


def _classify_and_log_startup_error(error: Exception) -> StartupErrorInfo:
    """Classify a worker construction failure and log its summary and traceback."""
    info = classify_startup_error(error, rank=mpi_rank())
    stage = f" during {info.stage}" if info.stage else ""
    logger.error(f"Failed to initialize executor on rank {mpi_rank()}"
                 f"{stage}: {info.summary}")
    logger.error(traceback.format_exc())
    logger_debug(f"error: {traceback.format_exc()}", "red")
    return info


def _maybe_disable_worker_gc() -> None:
    """Disable Python GC (and dynamo post-compile GC) when configured via env."""
    if os.getenv("TRTLLM_WORKER_DISABLE_GC", "0") == "1":
        gc.disable()
        # With automatic GC off, dynamo's post-compile gc.collect(1) walks every
        # object allocated since the previous compile (seconds per recompile).
        if "TORCH_DYNAMO_RUN_GC_AFTER_COMPILE" not in os.environ:
            import torch._dynamo.config
            torch._dynamo.config.run_gc_after_compile = False


def _postproc_pool_context() -> Optional[multiprocessing.context.BaseContext]:
    """Return the multiprocessing context of the postprocess worker pool.

    A postprocess worker must be a forked copy of this process. With another
    start method, each worker is a new interpreter that imports the package
    again in the environment of an MPI rank. On a platform that has no
    ``fork`` start method, return ``None``, which selects the default context.
    """
    if "fork" in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("fork")
    return None


def _terminate_postproc_pools(pools: Sequence[ProcessPoolExecutor]) -> None:
    """Terminate child processes in the given postprocess pools without blocking shutdown."""
    for pool in pools:
        procs = list((getattr(pool, "_processes", None) or {}).values())
        for proc in procs:
            try:
                proc.terminate()
            except OSError:
                pass
        for proc in procs:
            try:
                proc.join(timeout=1.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=0.5)
            except OSError:
                pass
        pool.shutdown(wait=False, cancel_futures=True)


def _start_relay_postproc_pools(
    shm_relay: Any,
    result_queues: Sequence[Any],
    proxy_result_addrs: Sequence[tuple[str, Optional[bytes]]],
    postproc_worker_config: PostprocWorkerConfig,
    is_shutting_down: Callable[[], bool],
) -> tuple[list[ProcessPoolExecutor], list[Future[Any]]]:
    """Spawn one single-worker ``ProcessPoolExecutor`` per lane for crash isolation."""
    pools: list[ProcessPoolExecutor] = []
    futures: list[Future[Any]] = []
    mp_context = _postproc_pool_context()
    try:
        for wid in range(postproc_worker_config.num_postprocess_workers):
            pool = ProcessPoolExecutor(max_workers=1, mp_context=mp_context)
            pools.append(pool)
            fut = pool.submit(
                postproc_worker_main,
                result_queues[wid].address,
                proxy_result_addrs,
                postproc_worker_config.postprocess_tokenizer_dir,
                PostprocWorker.default_record_creator,
                postproc_worker_config.post_processor_hook,
            )

            def _on_done(done_fut: Future[Any], lane_id: int = wid) -> None:
                if is_shutting_down() or done_fut.cancelled():
                    return
                try:
                    exc: Optional[BaseException] = done_fut.exception()
                except BaseException as err:
                    exc = err
                if exc is not None:
                    logger.error(
                        f"Postprocess worker lane {lane_id} exited with error: {exc}"
                    )
                else:
                    logger.warning(
                        f"Postprocess worker lane {lane_id} exited unexpectedly"
                    )
                shm_relay.mark_lane_faulted(lane_id)

            fut.add_done_callback(_on_done)
            futures.append(fut)
    except BaseException:
        _terminate_postproc_pools(pools)
        raise
    return pools, futures


def _start_deferred_worker(engine: object) -> None:
    """Start a deferred PyExecutor worker, preserving delayed store_host_donor registration."""
    if (hasattr(engine, "start_worker")
            and not getattr(engine, "worker_started", True)):
        donor = getattr(engine, "store_host_donor", None)
        if donor is not None and getattr(donor, "late_delay_seconds", 0) > 0:
            donor.schedule_late()
        engine.start_worker()


@print_traceback_on_error
def worker_main(
    worker_queues: WorkerCommIpcAddrs,
    log_level: str,
    worker_cls: type = GenerationExecutorWorker,
    tracer_init_kwargs: Optional[dict] = None,
    _torch_external_model_modules: Optional[dict] = None,
    postproc_worker_config: Optional[PostprocWorkerConfig] = None,
    ready_signal: Optional[str] = None,
    worker_process_identities_signal: Optional[bytes] = None,
    is_llm_executor: Optional[
        bool] = True,  # whether it's the main executor instance
    hf_model_dir: Optional[Path] = None,
    tokenizer: Optional[TokenizerBase] = None,
    llm_args: Optional[BaseLlmArgs] = None,
    rpc_addr: Optional[str] = None,
    hmac_key: bytes = b"",
    control_addr: Optional[str] = None,
    tokenizer_dir: Optional[Path] = None,
) -> None:

    # Keep this inline pre-barrier prelude in sync with
    # ``_run_worker_pre_barrier_prelude`` (used by ``direct_worker_main``).
    launch_queues = os.environ.get(LAUNCH_QUEUES_ENV)
    if llm_args is not None and llm_args.env_overrides:
        # MPI may have cached the parent's environment before this worker was
        # spawned, so replay overrides before any rebalance state is inspected.
        os.environ.update(llm_args.env_overrides)

    # Configure per-layer dynamic EPLB before MPI or CUDA state is created.
    if llm_args is not None and llm_args.backend == "pytorch":
        queue_overrides = configure_moe_launch_queues(
            getattr(llm_args, "moe_config", None),
            llm_args.env_overrides,
            initial_setting=launch_queues)
        if queue_overrides is not llm_args.env_overrides:
            llm_args.env_overrides = queue_overrides

    def _print_stacks():
        counter = 0
        while True:
            time.sleep(print_stacks_period)
            counter += 1
            logger.error(f"Printing stacks {counter} times")
            print_all_stacks()

    print_stacks_period = int(
        os.getenv("TRTLLM_WORKER_PRINT_STACKS_PERIOD", "-1"))
    if print_stacks_period > 0:
        print_stacks_thread = threading.Thread(target=_print_stacks,
                                               daemon=True)
        print_stacks_thread.start()

    mpi_comm().barrier()

    is_leader = _run_worker_post_barrier_prelude(
        llm_args=llm_args,
        tracer_init_kwargs=tracer_init_kwargs,
        torch_external_model_modules=_torch_external_model_modules,
        entry_name="worker_main",
    )

    request_queue: Optional[IpcQueue] = None
    result_queue: Optional[IpcQueue] = None
    result_queues: Optional[List[IpcQueue]] = None
    resource_governor_queue: Optional[IpcQueue] = None
    rank0_ctrl_server: Optional[Rank0DirectControlServer] = None

    postproc_worker_config = postproc_worker_config or PostprocWorkerConfig()

    raw_offload = getattr(worker_queues, "offload_config", None)
    offload_cfg = (raw_offload
                   if isinstance(raw_offload, OffloadWorkerConfig) else None)
    # Multi-frontend serving: the worker binds the request ingress (PULL)
    # and pushes responses to per-frontend result lanes.
    multi_frontend_addrs = worker_queues.frontend_result_queue_addrs
    frontend_result_queues: Optional[List[FusedIpcQueue]] = None

    set_mpi_session_cpp(mpi_comm())

    raw_supervised = getattr(worker_queues, "supervised_config", None)
    supervised = (raw_supervised if isinstance(
        raw_supervised, SupervisedWorkerConfig) else None)
    owner_queue = None
    if supervised is not None:
        if postproc_worker_config.enabled:
            raise StrictProtoWireError(
                "Supervised workers cannot use postprocess workers")
        if (not multi_frontend_addrs or worker_process_identities_signal is None
                or not hmac_key or not control_addr
                or worker_queues.result_queue_addr != multi_frontend_addrs[0]
                or worker_queues.resource_governor_queue_addr is not None):
            raise ValueError("Invalid supervised worker queue mapping")
        # The general pickle RPC server exposes shutdown. Use only the typed control RPCs.
        rpc_addr = None
    serve_engine_wire_mode = "strict" if supervised is not None else get_zmq_wire_mode(
    )
    if (is_leader and serve_engine_wire_mode == "strict"
            and postproc_worker_config.enabled):
        raise StrictProtoWireError(
            "Strict serve_engine ZMQ mode cannot run with postprocess workers "
            "enabled (disable postproc_worker_config or use "
            "TLLM_ENGINE_PROTO_MODE=auto/off).")
    if is_leader and serve_engine_wire_mode != "off":
        from .zmq_wire.worker_bridge import reset_worker_wire_state
        reset_worker_wire_state()

    # Synchronous ack channel back to the proxy for control requests
    # (start_profile / stop_profile). Connected on first use rather
    # than at startup: the proxy only binds its end when profiling is
    # actually requested, and it passes the address on the request,
    # so a deployment that never profiles never creates this socket.
    profile_ack_queue = None

    def send_profile_ack(
        kind: str,
        err: str | ValueError | None,
        req: StartProfileRequest | StopProfileRequest,
    ) -> None:
        nonlocal profile_ack_queue
        addr = getattr(req, "ack_addr", None)
        if addr is None:
            return
        if profile_ack_queue is None:
            profile_ack_queue = IpcQueue(
                addr,
                is_server=False,
                name="worker_profile_ack_queue",
                serve_engine_wire_enabled=(serve_engine_wire_mode != "off"),
                serve_engine_wire_strict=(serve_engine_wire_mode == "strict"))
        request_id = getattr(req, "request_id", None)
        if serve_engine_wire_mode != "off":
            from .zmq_wire.worker_bridge import send_profile_ack_frame
            if send_profile_ack_frame(
                    profile_ack_queue,
                    kind,
                    err,
                    request_id=request_id,
                    strict=(serve_engine_wire_mode == "strict")):
                return
        profile_ack_queue.put((kind, err, request_id))

    worker_init_status_queue: Any = None
    request_queue: Any = None
    shm_relay: Any = None
    relay_postproc_pools: list[ProcessPoolExecutor] = []
    postproc_worker_pool: Optional[ProcessPoolExecutor] = None
    postprocess_worker_futures: list[Future[Any]] = []
    proxy_result_addrs: Optional[List[tuple[str, Optional[bytes]]]] = None
    offload_feedin_monitors: Optional[list] = None
    feedin_auth: list[OffloadFeedinAuth] = []
    if is_leader:
        # Only set the log level for the leader process, the other processes will
        # inherit the log level from "TLLM_LOG_LEVEL" environment variable
        logger.set_level(log_level)
    if is_leader and supervised is None:
        if offload_cfg is not None:
            req_bind = f"tcp://{offload_cfg.bind_ip}:*"
            assert_non_wildcard_tcp_endpoint(req_bind)
            req_addr = (req_bind, worker_queues.request_queue_addr[1])
        else:
            req_addr = worker_queues.request_queue_addr
        request_queue = IpcQueue(
            req_addr,
            is_server=multi_frontend_addrs is not None,
            socket_type=zmq.PULL
            if multi_frontend_addrs is not None else zmq.PAIR,
            name="worker_request_queue",
            recv_timeout=0.5 if offload_cfg is not None else None,
            socket_options=({
                zmq.RCVHWM: OFFLOAD_REMOTE_ZMQ_HWM,
            } if offload_cfg is not None else None),
            serve_engine_wire_enabled=serve_engine_wire_mode != "off",
            serve_engine_wire_strict=serve_engine_wire_mode == "strict")
        worker_init_status_queue = IpcQueue(
            worker_queues.worker_init_status_queue_addr,
            is_server=False,
            socket_type=zmq.DEALER,
            name="worker_init_status_queue")
        resource_governor_queue = IpcQueue(
            worker_queues.resource_governor_queue_addr,
            is_server=False,
            name="worker_resource_governor_queue"
        ) if worker_queues.resource_governor_queue_addr else None
        if postproc_worker_config.enabled:
            # IPC queues for sending inputs to the postprocess parallel
            # processes, each one is a PAIR zmq socket
            if offload_cfg is not None:
                ppw_bind = f"tcp://{offload_cfg.bind_ip}:*"
                assert_non_wildcard_tcp_endpoint(ppw_bind)
                feedin_auth = [
                    OffloadFeedinAuth(key)
                    for key in offload_cfg.ppw_feedin_hmacs
                ]
                result_queues = [
                    FusedIpcQueue(address=(ppw_bind,
                                           offload_cfg.ppw_feedin_hmacs[i]),
                                  is_server=True,
                                  socket_setup=feedin_auth[i].configure,
                                  fuse_message=False,
                                  socket_options={
                                      zmq.SNDHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                                      zmq.RCVHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                                      zmq.SNDTIMEO: 5000,
                                      **offload_tcp_keepalive_socket_options(),
                                  },
                                  name=f"postprocess_{i}_feedin_queue") for i in
                    range(postproc_worker_config.num_postprocess_workers)
                ]
                _mon_mask = (zmq.EVENT_ACCEPTED | zmq.EVENT_HANDSHAKE_SUCCEEDED
                             | zmq.EVENT_DISCONNECTED)
                offload_feedin_monitors = [
                    (inner.get_monitor_socket(_mon_mask) if callable(
                        getattr(inner, "get_monitor_socket", None)) else
                     sock.get_monitor_socket(_mon_mask)) for q in result_queues
                    if (inner := getattr(q, "queue", q)) is not None and (
                        sock := getattr(inner, "socket", None)) is not None
                ]
            proxy_result_addrs = (multi_frontend_addrs
                                  if multi_frontend_addrs is not None else
                                  [worker_queues.result_queue_addr])
            if offload_cfg is None and os.environ.get(
                    "TRTLLM_SHM_POSTPROC_RELAY", "").strip():
                from .shm_postproc_relay import (
                    ShmPostprocRelay, get_shm_postproc_relay_capacity_mb,
                    is_shm_postproc_relay_enabled)
                try:
                    if is_shm_postproc_relay_enabled():
                        cap_mb = get_shm_postproc_relay_capacity_mb()
                        shm_relay = ShmPostprocRelay(
                            postproc_worker_config.num_postprocess_workers,
                            cap_mb,
                            proxy_result_addrs=proxy_result_addrs,
                        )
                        result_queues = shm_relay.proxy_queues
                        logger.info(
                            f"Opt-in POSIX SHM postproc relay active (shm={shm_relay.shm_name})"
                        )
                except (OSError, RuntimeError, ValueError, TimeoutError,
                        zmq.ZMQError) as relay_err:
                    logger.warning(
                        f"SHM postproc relay init failed ({relay_err}); falling back to FusedIpcQueue"
                    )
                    shm_relay = None
            if result_queues is None:
                result_queues = [
                    FusedIpcQueue(is_server=True,
                                  fuse_message=False,
                                  name=f"postprocess_{i}_feedin_queue") for i in
                    range(postproc_worker_config.num_postprocess_workers)
                ]
        elif multi_frontend_addrs is not None:
            # One PUSH lane per frontend (see base_worker._send_rsp).
            frontend_result_queues = [
                FusedIpcQueue(addr,
                              is_server=False,
                              fuse_message=False,
                              socket_type=zmq.PUSH,
                              name=f"worker_result_queue_{i}")
                for i, addr in enumerate(multi_frontend_addrs)
            ]
        else:
            # IPC queue for sending results back to the proxy, and let the
            # Proxy process to handle the postprocess
            result_queue = FusedIpcQueue(worker_queues.result_queue_addr,
                                         is_server=False,
                                         fuse_message=False,
                                         name="worker_result_queue")

    worker: Optional[GenerationExecutorWorker] = None
    notified_proxy_threads = False
    response_shm_token: Optional[str] = None
    worker_publisher_stopped = False
    all_result_lanes_failed = False
    owner_stopped = False

    def close_supervised_queues(*, publisher_stopped: bool) -> None:
        if owner_queue is None:
            return
        with closing(owner_queue):
            try:
                owner_identity = getattr(
                    getattr(owner_queue, "queue", owner_queue),
                    "_last_identity", None)
                if owner_stopped and publisher_stopped and owner_identity is not None:
                    from .zmq_wire.worker_bridge import send_shutdown_sentinel
                    if not send_shutdown_sentinel(
                            owner_queue, sub_tag=1, strict=True):
                        logger.warning("Owner shutdown ACK delivery failed")
            finally:
                try:
                    request_queue.close()
                finally:
                    try:
                        worker_init_status_queue.close()
                    finally:
                        if frontend_result_queues is not None:
                            if publisher_stopped:
                                first_err: Optional[BaseException] = None
                                for lane in frontend_result_queues:
                                    try:
                                        lane.close()
                                    except Exception as exc:
                                        if first_err is None:
                                            first_err = exc
                                if first_err is not None:
                                    raise first_err
                            else:
                                for lane in frontend_result_queues:
                                    abandon = getattr(lane, "abandon_on_del",
                                                      None)
                                    if callable(abandon):
                                        abandon()

    postproc_shutting_down = False

    def stop_relay_postproc_workers() -> None:
        nonlocal postproc_shutting_down, worker_publisher_stopped
        postproc_shutting_down = True
        assert shm_relay is not None
        pub_stopped = True
        resp_t = getattr(worker, "await_response_thread",
                         None) if worker is not None else None
        if resp_t is not None and resp_t.is_alive():
            try:
                resp_t.stop()
                resp_t.join(timeout=_AWAIT_RESPONSE_STOP_TIMEOUT_S)
            except (RuntimeError, OSError) as err:
                logger.warning(f"Failed stopping await_response_thread: {err}")
            pub_stopped = not resp_t.is_alive()
            worker_publisher_stopped = pub_stopped
        if not pub_stopped:
            if worker is not None:
                worker._publisher_stop_timed_out = True
            logger.error(
                "await_response_thread did not stop within the shutdown "
                "timeout; skipping postproc quit sentinels and terminating "
                "relay postproc pools.")
            _terminate_postproc_pools(relay_postproc_pools)
            relay_postproc_pools.clear()
            return
        if (rc := shm_relay.is_child_dead()) is not None:
            logger.warning(
                f"SHM postproc relay child already exited (rc={rc}); "
                "skipping quit sentinels and terminating postproc pools.")
            _terminate_postproc_pools(relay_postproc_pools)
            relay_postproc_pools.clear()
            return
        quit_deadline = time.monotonic() + _RELAY_QUIT_SHUTDOWN_TIMEOUT_S
        failed_wids: set[int] = set()
        num_queues = len(result_queues or ())
        for wid in range(num_queues):
            rem_s = quit_deadline - time.monotonic()
            if rem_s <= 0.0:
                failed_wids.update(range(wid, num_queues))
                break
            rem_ms = max(1, int(rem_s * 1000))
            try:
                shm_relay.send_quit(wid, timeout_ms=rem_ms)
            except (RuntimeError, OSError):
                failed_wids.add(wid)
        unfinished_wids: set[int] = set(failed_wids)
        if len(failed_wids) < num_queues:
            # Active requests are aborted before shutdown; wait briefly for
            # healthy lanes to consume quit sentinels without hanging teardown.
            healthy_futs = [
                fut for idx, fut in enumerate(postprocess_worker_futures)
                if idx not in failed_wids
            ]
            if healthy_futs:
                rem_s = max(0.0, quit_deadline - time.monotonic())
                _, not_done = wait_futures(healthy_futs, timeout=rem_s)
                if not_done:
                    for idx, fut in enumerate(postprocess_worker_futures):
                        if fut in not_done:
                            unfinished_wids.add(idx)
        if unfinished_wids:
            logger.warning(
                f"Postproc quit incomplete (unfinished={sorted(unfinished_wids)}); "
                "terminating unfinished pools.")
            _terminate_postproc_pools([
                relay_postproc_pools[idx] for idx in sorted(unfinished_wids)
                if idx < len(relay_postproc_pools)
            ])
        for idx, pool in enumerate(relay_postproc_pools):
            if idx not in unfinished_wids:
                pool.shutdown(wait=False, cancel_futures=False)
        relay_postproc_pools.clear()

    def notify_proxy_threads_to_quit(raise_on_failure: bool = True) -> None:
        nonlocal notified_proxy_threads, worker_publisher_stopped, all_result_lanes_failed
        if notified_proxy_threads:
            return
        notified_proxy_threads = True
        wire = serve_engine_wire_mode != "off" and (
            result_queue is not None or frontend_result_queues is not None)
        # A gated publisher can already own the last batch when intake sees
        # shutdown. Wake it before joining and transferring its sockets.
        if worker is not None and runtime_config is not None and runtime_config.rank0_io_gate_ms:
            if (gate := worker.engine._r0_io_gate) is not None:
                gate.resume(shutdown=True)
        if shm_relay is not None:
            stop_relay_postproc_workers()
            return
        if wire or offload_cfg is not None or (
                runtime_config is not None and
            (runtime_config.rank0_io_gate_ms
             or runtime_config.packed_postproc)):
            publisher_stopped = True
            stop_err_detail: Optional[str] = None
            if worker is not None:
                resp_thread = getattr(worker, "await_response_thread", None)
                if resp_thread is not None and resp_thread.is_alive():
                    try:
                        resp_thread.stop()
                        resp_thread.join(timeout=_AWAIT_RESPONSE_STOP_TIMEOUT_S)
                    except Exception as stop_err:
                        stop_err_detail = str(stop_err)
                        logger.warning(
                            f"Failed to stop await_response_thread cleanly "
                            f"before notifying proxy threads: {stop_err}")
                    publisher_stopped = not resp_thread.is_alive()
            worker_publisher_stopped = publisher_stopped
            if not publisher_stopped:
                if worker is not None:
                    worker._publisher_stop_timed_out = True
                if wire:
                    from .zmq_wire.worker_bridge import \
                        dump_wire_stats_if_configured
                    dump_wire_stats_if_configured()
                # The publisher still owns every lane, including healthy ones.
                skipped = (
                    "serve_engine shutdown sentinel and wire state reset"
                    if wire else
                    "shutdown sentinels for all postprocessing and result queues"
                )
                msg = (
                    f"await_response_thread did not stop within the shutdown timeout. "
                    f"Skipping {skipped} to avoid concurrent ZMQ socket access. "
                    "The worker world must be restarted.")
                if stop_err_detail:
                    msg = f"{msg} ({stop_err_detail})"
                logger.error(msg)
                if raise_on_failure:
                    raise RuntimeError(msg)
                return

        def _handoff_socket_owner(q_obj: object) -> None:
            # libzmq requires a full barrier before migrating a socket.
            zmq_q = getattr(q_obj, "queue", q_obj)
            transfer = getattr(zmq_q, "transfer_thread_ownership", None)
            if callable(transfer):
                transfer()

        if wire:
            from .zmq_wire.worker_bridge import (dump_wire_stats_if_configured,
                                                 reset_worker_wire_state,
                                                 send_shutdown_sentinel)
            if supervised is not None:
                # The owner drains and stops all frontends before shutdown.
                dump_wire_stats_if_configured()
                reset_worker_wire_state()
                return
            strict = serve_engine_wire_mode == "strict"
            failed_lanes: list[str] = []

            try:
                if result_queue is not None:
                    try:
                        _handoff_socket_owner(result_queue)
                        if not send_shutdown_sentinel(result_queue,
                                                      strict=strict):
                            failed_lanes.append("result_queue")
                    except Exception as send_err:
                        failed_lanes.append(f"result_queue ({send_err})")
                else:
                    for frontend_id, q in enumerate(frontend_result_queues):
                        try:
                            _handoff_socket_owner(q)
                            if not send_shutdown_sentinel(
                                    q, sub_tag=frontend_id, strict=strict):
                                failed_lanes.append(f"lane {frontend_id}")
                        except Exception as send_err:
                            failed_lanes.append(
                                f"lane {frontend_id} ({send_err})")
            finally:
                dump_wire_stats_if_configured()
                reset_worker_wire_state()
            if failed_lanes:
                msg = ("Failed to deliver serve_engine shutdown sentinel to "
                       f"{', '.join(failed_lanes)}")
                # In multi-frontend mode an already-exited or never-attached
                # frontend leaves its PUSH lane without a peer. Warn on partial
                # delivery so normal shutdown still completes for active
                # frontends, and only fail when every lane (or the single
                # result_queue) could not be notified.
                is_partial_multilane = (frontend_result_queues is not None
                                        and len(frontend_result_queues) > 0
                                        and len(failed_lanes)
                                        < len(frontend_result_queues))
                all_result_lanes_failed = not is_partial_multilane
                if is_partial_multilane:
                    logger.warning(
                        f"{msg} (some multi-frontend lanes were unreachable or "
                        "already exited; remaining frontends were notified)")
                else:
                    logger.error(msg)
                    if raise_on_failure:
                        raise RuntimeError(msg)
            return
        queues = ([result_queue]
                  if result_queue is not None else frontend_result_queues
                  if frontend_result_queues is not None else result_queues)
        assert queues is not None
        for idx, q in enumerate(queues):
            if worker_publisher_stopped:
                _handoff_socket_owner(q)
            if offload_cfg is None:
                q.put(None)
                continue
            socket = getattr(getattr(q, "queue", q), "socket", None)
            if socket is not None:
                socket.setsockopt(zmq.SNDTIMEO, 500)
            try:
                q.put(None)
            except zmq.Again:
                logger.warning(
                    f"Timed out sending shutdown sentinel to offloaded "
                    f"postproc feed-in queue {idx} (peer likely exited)")

    relay_entered_main_try = False
    try:
        if is_leader and postproc_worker_config.enabled and offload_cfg is None:
            logger_debug(f"initiate postprocess workers...", "yellow")

            assert proxy_result_addrs is not None
            assert result_queues is not None
            # A reused worker process may still hold cyclic garbage from the LLM it
            # hosted before, including CUDA objects. Collect it here: a forked
            # postprocess worker that finalizes them aborts on CUDA.
            gc.collect()
            if shm_relay is not None:
                relay_postproc_pools, postprocess_worker_futures = (
                    _start_relay_postproc_pools(
                        shm_relay,
                        result_queues,
                        proxy_result_addrs,
                        postproc_worker_config,
                        lambda: postproc_shutting_down,
                    ))
            else:
                postproc_worker_pool = ProcessPoolExecutor(
                    max_workers=postproc_worker_config.num_postprocess_workers,
                    mp_context=_postproc_pool_context())
                for i in range(postproc_worker_config.num_postprocess_workers):
                    fut = postproc_worker_pool.submit(
                        postproc_worker_main,
                        result_queues[i].address,
                        proxy_result_addrs,
                        postproc_worker_config.postprocess_tokenizer_dir,
                        PostprocWorker.default_record_creator,
                        postproc_worker_config.post_processor_hook,
                    )
                    postprocess_worker_futures.append(fut)

        # Error handling in the Worker/MPI process
        #   1. During Executor initialization, the errors will be captured and
        #      send back via request_error_queue.
        #   2. During execution, the errors will be captured by ManagedThreads
        #      a) For per-request error, the error will be send back via
        #         result_queue, and eventually raised in handle_response() in
        #         the main thread.
        #      b) For system error, the error will be raised in the MPI process
        #         and handled by future.done_callback, that will propagate the
        #         error to the error_queue in the main thread.

        mpi_comm().barrier()
        worker_process_identities = mpi_comm().allgather(
            capture_worker_process_identity(mpi_rank()))

        # Publish the process identities before backend construction begins. Model
        # construction can load weights for several minutes, and an externally
        # killed worker may not complete its MPI future. Registering the workers at
        # this point lets the proxy observe such a death while it is still waiting
        # for the READY signal.
        if is_leader and worker_process_identities_signal is not None:
            identities_msg = (worker_process_identities_signal, None,
                              worker_process_identities)
            if supervised is not None:
                with ExitStack() as resources:
                    worker_init_status_queue = resources.enter_context(
                        closing(
                            IpcQueue(
                                worker_queues.worker_init_status_queue_addr,
                                is_server=False,
                                socket_type=zmq.DEALER,
                                name="worker_init_status_queue")))
                    delivered, reply = worker_init_status_queue.notify_with_retry_reply(
                        identities_msg,
                        match=lambda ack: isinstance(ack, tuple) and len(ack) ==
                        2 and ack[0] == "IDENTITIES_ACK" and isinstance(
                            ack[1], tuple))
                    if not delivered:
                        raise RuntimeError(
                            "Missing rank-zero owner credentials")
                    owner_queue = resources.enter_context(
                        closing(
                            IpcQueue(reply[1],
                                     is_server=True,
                                     socket_type=zmq.ROUTER,
                                     name="worker_owner_shutdown_queue",
                                     serve_engine_wire_strict=True)))
                    request_queue = resources.enter_context(
                        closing(
                            IpcQueue(
                                worker_queues.request_queue_addr,
                                is_server=True,
                                socket_type=zmq.PULL,
                                name="worker_request_queue",
                                serve_engine_wire_strict=True,
                                socket_options={zmq.RCVHWM:
                                                supervised.rcvhwm})))
                    frontend_result_queues = [
                        resources.enter_context(
                            closing(
                                FusedIpcQueue(addr,
                                              is_server=False,
                                              socket_type=zmq.PUSH,
                                              name=f"worker_result_queue_{i}",
                                              serve_engine_wire_strict=True,
                                              socket_options={
                                                  zmq.SNDHWM: supervised.sndhwm,
                                                  zmq.IMMEDIATE: 1,
                                                  zmq.LINGER: 0
                                              })))
                        for i, addr in enumerate(multi_frontend_addrs)
                    ]
                    resources.pop_all()
            elif not worker_init_status_queue.notify_with_retry(identities_msg):
                # The failed status queue cannot report its own failure. Let this
                # escape through the MPI future so the proxy can observe it.
                raise RuntimeError(
                    "Failed to deliver worker process identities to proxy")

        logger_debug(f"Worker {mpi_rank()} ready to setup backend...\n",
                     "green")

        ctrl_addr_pair = None
        if offload_cfg is not None and mpi_comm().Get_size() > 1:
            ctrl_err: Optional[str] = None
            if is_leader:
                try:
                    rank0_ctrl_server = Rank0DirectControlServer(
                        offload_cfg.bind_ip)
                    ctrl_addr_pair = (rank0_ctrl_server.address,
                                      rank0_ctrl_server.hmac_key)
                except Exception as exc:
                    ctrl_err = f"{type(exc).__name__}: {exc}"
            ctrl_addr_pair, ctrl_err = mpi_comm().bcast(
                (ctrl_addr_pair, ctrl_err), root=0)
            if ctrl_err is not None:
                raise RuntimeError(
                    f"Rank 0 failed starting Rank0DirectControlServer: {ctrl_err}"
                )

        worker_extra_kwargs = ({
            "defer_start_worker": True,
            "offload_force_router_rpc": True,
        } if offload_cfg is not None else {})
        try:
            worker = worker_cls(postproc_worker_config=postproc_worker_config,
                                is_llm_executor=is_llm_executor,
                                hf_model_dir=hf_model_dir,
                                tokenizer=tokenizer,
                                llm_args=llm_args,
                                rpc_addr=rpc_addr,
                                hmac_key=hmac_key,
                                **worker_extra_kwargs)
        except Exception as e:
            # Classify here: the cause chain and traceback are lost once the
            # exception is pickled to the proxy.
            info = _classify_and_log_startup_error(e)
            startup_error = wrap_worker_startup_error(
                "Executor worker returned error", info)
            if not is_leader:
                # Only the leader has a status queue. The proxy sees a non-leader's
                # failure through the rank's MPI future, or through the launcher,
                # which forwards only the type and message of a raised exception.
                raise startup_error from None
            # Send error message with confirmation
            error_msg = (e, traceback.format_exc(), info)
            try:
                if supervised is not None:
                    delivered, _ = worker_init_status_queue.notify_with_retry_reply(
                        error_msg, match=lambda ack: ack == "ERROR_ACK")
                else:
                    delivered = worker_init_status_queue.notify_with_retry(
                        error_msg)
                if not delivered:
                    logger.error("Failed to deliver error message to proxy")
            finally:
                close_supervised_queues(publisher_stopped=True)
            raise startup_error from None

        # The leader sends responses straight to the proxy unless it post-processes
        # them, routes them to frontends, or encodes them as serve_engine.v1 frames,
        # so the other ranks can pack the final responses of their prefill-only requests.
        if (not postproc_worker_config.enabled and multi_frontend_addrs is None
                and serve_engine_wire_mode == "off"):
            worker.engine.peer_response_packer = pack_final_responses

        runtime_config = (llm_args.executor_runtime_config if isinstance(
            llm_args, TorchLlmArgs) else None)
        if (offload_cfg is None and runtime_config is not None
                and runtime_config.packed_postproc
                and postproc_worker_config.enabled
                and worker.engine.enable_attention_dp):
            worker.engine.peer_response_packer = partial(
                pack_postproc_responses,
                lanes=postproc_worker_config.num_postprocess_workers)
            if is_leader:
                worker.engine._response_channel.ordered_postproc = True
                worker._streaming_clients = streaming_clients()

        _maybe_disable_worker_gc()

        relay_entered_main_try = True
    finally:
        if is_leader and not relay_entered_main_try:
            if rank0_ctrl_server is not None:
                rank0_ctrl_server.close()
            postproc_shutting_down = True
            if shm_relay is not None:
                shm_relay.close(close_error_queues=True)
                shm_relay = None
            if relay_postproc_pools:
                _terminate_postproc_pools(relay_postproc_pools)
                relay_postproc_pools.clear()

    offload_fatal_lock = threading.Lock()
    offload_fatal_error: list[Optional[Exception]] = [None]

    def _record_offload_fatal(exc: Exception) -> None:
        with offload_fatal_lock:
            if offload_fatal_error[0] is not None:
                return
            offload_fatal_error[0] = exc
        if worker is not None:
            eng = getattr(worker, "engine", None)
            if eng is not None and getattr(eng, "_event_loop_error",
                                           None) is None:
                eng._event_loop_error = exc
            if worker._error_queue.empty():
                worker._error_queue.put(exc)
        if offload_cfg is not None:
            offload_dir = os.path.dirname(offload_cfg.direct_ppw_endpoints_file)
            write_offload_gen_error(
                offload_dir,
                auth_key=offload_cfg.auth_key,
                session_nonce=offload_cfg.session_nonce,
                deployment_id=offload_cfg.deployment_id,
                error_msg=str(exc),
            )

    def _check_offload_fatal() -> Optional[Exception]:
        if offload_fatal_error[0] is not None:
            return offload_fatal_error[0]
        if worker is not None:
            eng = getattr(worker, "engine", None)
            if eng is not None:
                eng_err = getattr(eng, "_event_loop_error", None)
                if eng_err is not None:
                    return eng_err
            if worker._has_background_error():
                try:
                    return worker._error_queue.get_nowait()
                except Exception:
                    return RuntimeError("Worker background error")
        if rank0_ctrl_server is not None and rank0_ctrl_server.fatal_error is not None:
            return rank0_ctrl_server.fatal_error
        return None

    control_server = None
    try:
        with worker:
            if offload_cfg is not None and worker.engine is not None:
                worker._offload_session_fatal_callback = _record_offload_fatal
                setup_err: Optional[str] = None
                setup_exc: Optional[BaseException] = None
                try:
                    supports_direct = getattr(worker.engine,
                                              "supports_direct_postproc", None)
                    can_direct = supports_direct is not None and supports_direct(
                    )
                    if can_direct:

                        def _safe_on_fallback(
                                rsps: List[tuple[int, object]]) -> None:
                            eng = getattr(worker, "engine", None)
                            if eng is None:
                                return
                            eng._deliver_remote_fallback_responses(rsps)

                        if is_leader and rank0_ctrl_server is not None:
                            rank0_ctrl_server.set_handlers(
                                worker._retire_direct_client_ids,
                                _safe_on_fallback,
                                on_fatal=_record_offload_fatal)
                        worker.engine.set_direct_postproc_config(
                            offload_cfg,
                            on_retire_client_ids=(
                                worker._retire_direct_client_ids
                                if is_leader else None),
                            rank0_control_addr=None
                            if is_leader else ctrl_addr_pair,
                            on_error=_record_offload_fatal)
                        if is_leader:
                            worker._direct_postproc_enabled = bool(
                                getattr(worker.engine, "uses_direct_postproc",
                                        False))
                    elif rank0_ctrl_server is not None:
                        rank0_ctrl_server.close()
                        rank0_ctrl_server = None
                except BaseException as exc:
                    setup_exc = exc
                    setup_err = f"rank {mpi_rank()}: {type(exc).__name__}: {exc}"
                    if rank0_ctrl_server is not None:
                        rank0_ctrl_server.close()
                        rank0_ctrl_server = None
                if mpi_comm().Get_size() > 1:
                    all_errs = [
                        e for e in mpi_comm().allgather(setup_err)
                        if e is not None
                    ]
                    if all_errs:
                        if rank0_ctrl_server is not None:
                            rank0_ctrl_server.close()
                            rank0_ctrl_server = None
                        if setup_exc is not None and not isinstance(
                                setup_exc, Exception):
                            raise setup_exc
                        raise RuntimeError(
                            "Direct postproc setup failed across ranks: " +
                            "; ".join(all_errs))
                elif setup_err is not None:
                    if rank0_ctrl_server is not None:
                        rank0_ctrl_server.close()
                        rank0_ctrl_server = None
                    if setup_exc is not None and not isinstance(
                            setup_exc, Exception):
                        raise setup_exc
                    raise RuntimeError(
                        f"Direct postproc setup failed: {setup_err}")
                _start_deferred_worker(worker.engine)

            try:
                worker.block_subordinates()

                if is_leader:
                    if postproc_worker_config.enabled:
                        worker.set_postproc_queues(result_queues)
                        if serve_engine_wire_mode == "strict":
                            # Strict mode rejects postprocess workers when publishing.
                            worker._await_response_helper.serve_engine_wire_mode = (
                                "strict")
                        elif serve_engine_wire_mode == "auto":
                            # Postprocess workers read pickled batches over paired
                            # IPC queues; keep the helper off the proto wire and
                            # record one fallback instead of retrying on every step.
                            from .zmq_wire.worker_bridge import _bump_stat
                            _bump_stat("pickle_fallbacks")
                    elif frontend_result_queues is not None:
                        if serve_engine_wire_mode != "off":
                            from .zmq_wire.worker_bridge import \
                                init_worker_response_shm_token
                            response_shm_token = init_worker_response_shm_token(
                            )
                        if supervised is not None:
                            worker.supervised_config = supervised
                            worker._tokenizer_dir = tokenizer_dir
                            worker.publisher_failure = Future()
                        worker.set_frontend_result_queues(
                            frontend_result_queues)
                        # Only these ZeroMQ IPC result queues carry serve_engine.v1 frames.
                        worker._await_response_helper.serve_engine_wire_mode = (
                            serve_engine_wire_mode)
                    else:
                        if serve_engine_wire_mode != "off":
                            from .zmq_wire.worker_bridge import \
                                init_worker_response_shm_token
                            response_shm_token = init_worker_response_shm_token(
                            )
                        worker.set_result_queue(result_queue)
                        worker.proxy_holds_results = True
                        # Only these ZeroMQ IPC result queues carry serve_engine.v1 frames.
                        worker._await_response_helper.serve_engine_wire_mode = (
                            serve_engine_wire_mode)

                    if control_addr is not None and serve_engine_wire_mode != "off":
                        from .zmq_wire.control import ZmqControlServer

                        control_server = ZmqControlServer(
                            worker, control_addr, hmac_key)
                        if supervised is not None:
                            control_server.prepare_metadata()
                        control_server.start()
                    offload_ready_ep: Optional[dict] = None
                    if offload_cfg is not None:
                        assert request_queue is not None and worker.rpc_server is not None
                        worker._offload_feedin_auth = feedin_auth
                        worker._offload_feedin_cfg = offload_cfg
                        worker._offload_session_identity = {
                            "session_nonce": offload_cfg.session_nonce,
                            "req_addr": request_queue.address[0],
                            "deployment_id": offload_cfg.deployment_id,
                        }
                        if result_queues:
                            worker.start_offload_feedin_monitor(
                                result_queues, monitors=offload_feedin_monitors)
                            offload_feedin_monitors = None
                            # Probe the PPW before admitting the first request.
                            worker.start()
                        offload_ready_ep = {
                            "kv_cache_enable_block_reuse":
                            getattr(worker.engine, "enable_kv_cache_reuse",
                                    None),
                            "gen_ip":
                            offload_cfg.bind_ip,
                            "request_addr":
                            request_queue.address[0],
                            "rpc_addr":
                            worker.rpc_server.address,
                            "ppw_feedin_addrs":
                            [q.address[0] for q in (result_queues or [])],
                            "direct_postproc_active":
                            bool(
                                getattr(worker, "_direct_postproc_enabled",
                                        False)),
                        }

                    # Send ready signal with confirmation
                    if offload_ready_ep is not None:
                        ready_msg = (ready_signal, None,
                                     worker_process_identities,
                                     response_shm_token, offload_ready_ep)
                    elif response_shm_token is not None:
                        ready_msg = (ready_signal, None,
                                     worker_process_identities,
                                     response_shm_token)
                    else:
                        ready_msg = (ready_signal, None,
                                     worker_process_identities)
                    if supervised is not None:
                        delivered, _ = worker_init_status_queue.notify_with_retry_reply(
                            ready_msg, match=lambda ack: ack == "READY_ACK")
                        if not delivered:
                            raise RuntimeError(
                                "Controller did not acknowledge READY")
                    elif not worker_init_status_queue.notify_with_retry(
                            ready_msg):
                        logger.warning(
                            "Failed to deliver ready signal to proxy, continuing anyway"
                        )
                    if resource_governor_queue is not None:
                        # Swap rank 0 to the proxy IPC queue after construction.
                        # The resource-governor flag is already enabled on all
                        # ranks.
                        worker.engine.set_resource_governor_queue(
                            resource_governor_queue)
                    assert request_queue is not None
                    if (runtime_config is not None
                            and runtime_config.rank0_io_gate_ms
                            and worker.engine._r0_io_gate is not None):
                        request_queue.authenticated_parse_gate = worker.engine.wait_for_r0_io_window
                        worker._await_response_helper.io_gate = worker.engine.wait_for_r0_io_window
                    elif (isinstance(llm_args, TorchLlmArgs)
                          and llm_args.enable_client_io_during_gpu_wait):
                        # Parse each received request while the executor waits on the GPU.
                        request_queue.parse_gate = worker.engine.wait_for_intake_window

                    requests = (
                        _supervised_requests(request_queue, owner_queue, worker)
                        if owner_queue is not None else _incoming_requests(
                            request_queue,
                            worker,
                            serve_engine_wire_mode,
                            ignore_hmac_errors=offload_cfg is not None,
                            fatal_check=(_check_offload_fatal
                                         if offload_cfg is not None else None)))
                    for req in requests:
                        if isinstance(req, CancellingRequest):
                            worker.abort_request(req.id)
                        elif isinstance(req, StartProfileRequest):
                            ack_err: str | ValueError | None = None
                            try:
                                worker.start_profile(
                                    output_dir=req.output_dir,
                                    num_steps=req.num_steps,
                                    start_step=req.start_step,
                                    activities=req.activities,
                                    with_stack=req.with_stack,
                                    record_shapes=req.record_shapes,
                                    profile_memory=req.profile_memory,
                                    profile_prefix=req.profile_prefix,
                                )
                            except (RequestError, ValueError, TypeError,
                                    RuntimeError, OSError) as e:
                                logger.warning(f"start_profile rejected: {e}")
                                ack_err = ValueError(str(e)) if isinstance(
                                    e, ValueError) else str(e)
                            send_profile_ack("start", ack_err, req)
                        elif isinstance(req, StopProfileRequest):
                            # Acknowledge only after the executor finishes flushing.
                            ack_err = None
                            try:
                                worker.stop_profile()
                            except (RequestError, ValueError, TypeError,
                                    RuntimeError, OSError) as e:
                                logger.warning(f"stop_profile rejected: {e}")
                                ack_err = ValueError(str(e)) if isinstance(
                                    e, ValueError) else str(e)
                            send_profile_ack("stop", ack_err, req)
                        elif isinstance(req, ErrorResponse):
                            # A serve_engine.v1 request that could not be rebuilt:
                            # only that client gets the error. Ensure the response
                            # thread is running even if this is the very first request.
                            worker.start()
                            worker._await_response_helper.temp_error_responses.put(
                                req)
                        elif isinstance(req, GenerationRequest):
                            if (fatal_err := getattr(worker, "_fatal_error",
                                                     None)) is not None:
                                raise fatal_err
                            if (offload_cfg is not None and getattr(
                                    req, "arrival_time", None) is not None):
                                from ..bindings import steady_clock_now
                                req.arrival_time = steady_clock_now()
                            try:
                                worker.submit(req)
                            except RequestError as e:
                                from .base_worker import _send_submit_error

                                rejected = isinstance(e, RequestRejectedError)
                                if rejected:
                                    # A client error; the server logs it.
                                    logger.debug(
                                        f"Request {req.id} rejected: {e}")
                                else:
                                    logger.error(f"submit request failed: {e}")
                                    logger.error(traceback.format_exc())
                                # A fresh rejection, as e's traceback would keep
                                # req alive; no local outlives this block.
                                _send_submit_error(
                                    worker,
                                    ErrorResponse(
                                        req.id,
                                        RequestRejectedError(str(e))
                                        if rejected else e, req.id))
                                # Nor does the loop hold it until the next request.
                                del req
                        else:
                            raise ValueError(
                                f"Unknown request type: {type(req)}")

                    notify_proxy_threads_to_quit()
                    if supervised is not None:
                        if worker.publisher_failure.done():
                            worker.publisher_failure.result()

            except GenerationExecutorWorker.WorkerExit as e:
                # This will capture by the with-statement and exit normally.
                raise e

            except Exception as e:  # other critical errors
                if is_leader:
                    notify_proxy_threads_to_quit(raise_on_failure=False)
                logger.error(traceback.format_exc())
                # This will be captured by mpi4py and handled by future.done_callback
                raise e
            finally:
                # Release bound methods before worker.__exit__ collects the
                # engine. MPI workers can host another engine in this process.
                if is_leader and request_queue is not None:
                    if (isinstance(llm_args, TorchLlmArgs)
                            and llm_args.enable_client_io_during_gpu_wait):
                        request_queue.parse_gate = None
                    if runtime_config is not None and runtime_config.rank0_io_gate_ms:
                        worker._await_response_helper.io_gate = None
                        request_queue.authenticated_parse_gate = None
                if control_server is not None:
                    # Drain control RPCs while the worker context still owns the engine.
                    control_server.close()
        if is_leader and supervised is not None:
            owner_stopped = True
    finally:
        if offload_feedin_monitors is not None:
            for mon in offload_feedin_monitors:
                try:
                    mon.close(linger=0)
                except Exception:
                    pass
            offload_feedin_monitors = None
        if worker is not None:
            try:
                worker.stop_offload_feedin_monitor()
            except Exception:
                pass
        resp_thread = getattr(worker, "await_response_thread", None)
        publisher_stopped = worker_publisher_stopped or (
            resp_thread is None or not resp_thread.is_alive())
        if is_leader and shm_relay is not None:
            shm_relay.close(close_error_queues=(
                resp_thread is None or not resp_thread.is_alive()))
            shm_relay = None
        if is_leader and relay_postproc_pools:
            postproc_shutting_down = True
            _terminate_postproc_pools(relay_postproc_pools)
            relay_postproc_pools.clear()
        close_supervised_queues(publisher_stopped=publisher_stopped)
        if rank0_ctrl_server is not None:
            rank0_ctrl_server.close()
        if is_leader and response_shm_token is not None:
            if publisher_stopped:
                # Sweep rank 0's response SHM token only when no proxy consumer
                # can still be draining buffered frames (all result lanes failed
                # or worker exited before notifying proxy threads). Under normal
                # TLLM_SPAWN_PROXY_PROCESS=1 shutdown the proxy may still be
                # reading tail frames before the sentinel arrives.
                if owner_stopped or all_result_lanes_failed or not notified_proxy_threads:
                    from .zmq_wire.worker_bridge import \
                        sweep_worker_response_shm
                    sweep_worker_response_shm(response_shm_token)
                if not notified_proxy_threads:
                    from .zmq_wire.worker_bridge import reset_worker_wire_state
                    reset_worker_wire_state()


@print_traceback_on_error
def direct_worker_main(
    log_level: str,
    leader_runner: Optional[Callable[[GenerationExecutorWorker], None]],
    worker_cls: Callable[...,
                         GenerationExecutorWorker] = GenerationExecutorWorker,
    tracer_init_kwargs: Optional[dict[str, object]] = None,
    _torch_external_model_modules: Optional[dict[str, str]] = None,
    is_llm_executor: Optional[bool] = True,
    hf_model_dir: Optional[Path] = None,
    tokenizer: Optional[TokenizerBase] = None,
    llm_args: Optional[BaseLlmArgs] = None,
) -> None:
    """Run an MPI worker rank in direct in-process mode without ZMQ IPC.

    Rank 0 runs ``leader_runner(worker)`` in-process; subordinate ranks block
    in ``worker.block_subordinates()`` until rank 0 shuts the worker down.

    Args:
        log_level: Logger level applied on rank 0.
        leader_runner: Rank-0 callable invoked with the initialized worker
            (required on rank 0; may be ``None`` on subordinate ranks).
        worker_cls: Worker class or factory to instantiate.
        tracer_init_kwargs: Optional VizTracer kwargs for rank 0.
        _torch_external_model_modules: Optional external model architecture map.
        is_llm_executor: Whether this worker is the main LLM executor.
        hf_model_dir: Optional HuggingFace model directory.
        tokenizer: Optional tokenizer passed to ``worker_cls``.
        llm_args: Optional engine configuration passed to ``worker_cls``.
    """
    _run_worker_pre_barrier_prelude(llm_args)
    is_leader: bool = mpi_rank() == 0
    err = ("Direct worker mode requires a callable leader_runner on rank 0."
           if is_leader and not callable(leader_runner) else None)
    if errs := [e for e in mpi_comm().allgather(err) if e]:
        raise ValueError(errs[0])

    _run_worker_post_barrier_prelude(
        llm_args=llm_args,
        tracer_init_kwargs=tracer_init_kwargs,
        torch_external_model_modules=_torch_external_model_modules,
        entry_name="direct_worker_main",
    )
    set_mpi_session_cpp(mpi_comm())
    if is_leader:
        logger.set_level(log_level)

    try:
        worker = worker_cls(
            postproc_worker_config=PostprocWorkerConfig(),
            is_llm_executor=is_llm_executor,
            hf_model_dir=hf_model_dir,
            tokenizer=tokenizer,
            llm_args=llm_args,
            rpc_addr=None,
            hmac_key=b"",
        )
    except Exception as e:
        info = _classify_and_log_startup_error(e)
        raise wrap_worker_startup_error("Executor worker returned error",
                                        info) from None

    _maybe_disable_worker_gc()
    with worker:
        worker.block_subordinates()
        if is_leader and leader_runner is not None:
            leader_runner(worker)
