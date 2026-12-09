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
"""Test-owned observers and bounded gates around the real serving implementation.

The gate blocks a sender worker after a lifecycle-owned fallback NIXL submission.
It does not block device DMA. The test checks unrelated GEN computation, not
other transfers on that CTX worker, fencing, or safe replacement.
"""

import asyncio
import atexit
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import psutil
import torch
from test_common.serve.context_cancellation import (
    CAPTURE_FILE,
    CHECKPOINT_FILE,
    GATE_TIMEOUT_SECONDS,
    HANDOFF_GATE_FILE,
    PROBE_DIR_ENV,
    PROBE_ROLE_ENV,
    RANK_IDENTITY_FILE,
    SUBMISSION_GATE,
    SUBMISSION_GATE_FILE,
)

import tensorrt_llm
from tensorrt_llm._torch.disaggregation import diagnostics
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.executor.mpi_session import MpiSession
from tensorrt_llm.executor.utils import PostprocWorkerConfig
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

_CAPTURE_STOP = threading.Event()
_capture_thread: threading.Thread | None = None


def _directory() -> Path:
    """Return this test's process-shared artifact directory."""
    return Path(os.environ[PROBE_DIR_ENV])


def emit(event: str, pair_id: int | None = None, **fields: Any) -> None:
    """Use the production diagnostic stream for test-owned gates and checkpoints.

    Args:
        event: Observed production boundary.
        pair_id: Original disaggregated pairing identity, when available.
        **fields: Snapshot fields obtained at that boundary.
    """
    role = os.environ[PROBE_ROLE_ENV]
    rank = mpi_rank() if role != "coordinator" else 0
    diagnostics.emit_event(event, side=role, request_id=pair_id, rank=rank, **fields)


def _start_capture() -> None:
    """Capture one loss-accounted diagnostic stream per owned serving process."""
    global _capture_thread
    role = os.environ[PROBE_ROLE_ENV]
    rank = mpi_rank() if role != "coordinator" else 0
    path = _directory() / CAPTURE_FILE.format(role=role, rank=rank, pid=os.getpid())

    def capture(record: diagnostics.DiagnosticRecord) -> None:
        # The diagnostic writer sends the probe the same records it writes to stdout.
        with path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    def submitted(pair_id: int, _instance_rank: int, peer_rank: int, slice_id: int | None) -> None:
        if slice_id is not None:
            _wait_gate(pair_id, peer_rank, slice_id)

    diagnostics.install_qualification_observers(capture, submitted)
    _CAPTURE_STOP.clear()
    emit("qualification_capture_ready")

    def checkpoints() -> None:
        previous = None
        with diagnostics.suppress_diagnostic_errors():
            while not _CAPTURE_STOP.wait(0.02):
                marker = _directory() / CHECKPOINT_FILE
                if not marker.exists():
                    continue
                token = marker.read_text()
                if token and token != previous:
                    emit("qualification_checkpoint", checkpoint=token)
                    previous = token

    _capture_thread = threading.Thread(target=checkpoints, daemon=True)
    _capture_thread.start()
    atexit.register(_stop_capture)


def _stop_capture() -> None:
    """Remove test observers only after the owned server has stopped work."""
    _CAPTURE_STOP.set()
    if _capture_thread is not None:
        _capture_thread.join(timeout=1)
    diagnostics.install_qualification_observers(None)


def _wait_gate(pair_id: int, peer_rank: int, slice_id: int) -> None:
    """Hold the sender worker for a lifecycle-owned fallback KV submission.

    Other sends and control messages assigned to this worker wait behind the
    gate. Direct transfers and unowned fallback transfers do not bind the gate.

    Args:
        pair_id: Exact request whose sender is delayed.
        peer_rank: Destination rank of the submitted KV operation.
        slice_id: Source KV slice, not an AUX operation.

    Raises:
        TimeoutError: The parent did not release the bounded gate.
    """
    gate = _directory() / SUBMISSION_GATE_FILE.format(pair_id=pair_id)
    if not gate.exists():
        return
    fields = dict(hold_id=uuid.uuid4().hex, peer_rank=peer_rank, slice_id=slice_id)
    emit(SUBMISSION_GATE, pair_id, **fields)
    expires = time.monotonic() + GATE_TIMEOUT_SECONDS
    while gate.exists():
        if time.monotonic() >= expires:
            emit("gate_expired", pair_id, gate=SUBMISSION_GATE)
            raise TimeoutError(f"Qualification gate {gate} did not release")
        time.sleep(0.01)
    emit("gate_released", pair_id, gate=SUBMISSION_GATE, **fields)


class CancellationProbeWorker(GenerationExecutorWorker):
    """Start capture before ordinary engine setup, then report each ready TP rank."""

    def setup_engine(self) -> None:
        """Construct the real engine with reliable semantic-event capture."""
        process = psutil.Process()
        identity = _directory() / RANK_IDENTITY_FILE.format(pid=process.pid)
        temporary = identity.with_suffix(".tmp")
        temporary.write_text(json.dumps([process.pid, process.create_time()]))
        temporary.replace(identity)
        _start_capture()
        super().setup_engine()
        engine = self.engine
        assert isinstance(engine, PyExecutor)
        manager = engine.kv_cache_manager
        assert isinstance(manager, KVCacheManagerV2)
        assert engine.kv_connector_manager is None
        transceiver = engine.kv_cache_transceiver
        assert isinstance(transceiver, KvCacheTransceiverV2)
        assert transceiver.supports_logical_context_cancellation()
        assert transceiver.supports_group_receive_cancellation()
        emit(
            "worker_ready",
            world_size=engine.dist.world_size,
            manager=type(manager).__name__,
            transceiver=type(transceiver).__name__,
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            trtllm_version=tensorrt_llm.__version__,
            binding_path=tensorrt_llm.bindings.__file__,
        )


def _create_executor(
    worker_kwargs: dict,
    model_world_size: int,
    mpi_session: MpiSession | None,
    postproc_worker_config: PostprocWorkerConfig,
    is_llm_executor: bool,
    use_worker: bool = False,
) -> GenerationExecutorProxy:
    """Use the normal IPC/MPI worker path with observation installed per rank.

    Args:
        worker_kwargs: Original worker constructor arguments.
        model_world_size: Number of actual model ranks.
        mpi_session: Existing MPI session, or None for normal construction.
        postproc_worker_config: Original postprocessing configuration.
        is_llm_executor: Original executor-role selection.
        use_worker: Must be false for this IPC qualification path.

    Returns:
        The real proxy, using the observing worker subclass on each rank.
    """
    assert not use_worker
    return GenerationExecutorProxy(
        worker_kwargs,
        model_world_size=model_world_size,
        mpi_session=mpi_session,
        worker_cls=CancellationProbeWorker,
        postproc_worker_config=postproc_worker_config,
        is_llm_executor=is_llm_executor,
    )


def _install_handoff_gate() -> None:
    """Observe coordinator dispatch and optionally delay the CTX-to-GEN handoff."""
    from tensorrt_llm.serve.openai_client import OpenAIClient
    from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService
    from tensorrt_llm.serve.openai_protocol import (
        CompletionResponse,
        UCompletionRequest,
        UCompletionResponse,
    )
    from tensorrt_llm.serve.responses_utils import ResponseHooks, UCompletionResponseOrGenerator

    verify = OpenAIDisaggregatedService._verify_ctx_response
    send = OpenAIClient.send_request

    async def verify_response(
        service: OpenAIDisaggregatedService, ctx_response: UCompletionResponse
    ) -> None:
        """Keep real validation and its result; delay only the selected handoff."""
        await verify(service, ctx_response)
        gate = _directory() / HANDOFF_GATE_FILE
        if not gate.exists():
            return
        assert isinstance(ctx_response, CompletionResponse)
        params = ctx_response.choices[0].disaggregated_params
        assert params is not None
        pair_id = params.disagg_request_id
        emit("handoff_held", pair_id)
        expires = time.monotonic() + GATE_TIMEOUT_SECONDS
        try:
            while gate.exists():
                if time.monotonic() >= expires:
                    emit("gate_expired", pair_id, gate="handoff")
                    raise TimeoutError("Handoff qualification gate did not release")
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            emit("handoff_cancelled", pair_id)
            raise

    async def send_request(
        client: OpenAIClient,
        request: UCompletionRequest,
        server: str | None = None,
        hooks: ResponseHooks | None = None,
        req_id: int | None = None,
    ) -> UCompletionResponseOrGenerator:
        """Observe every real GEN dispatch without changing HTTP handling."""
        params = request.disaggregated_params
        if params is not None and params.request_type == "generation_only":
            emit("gen_dispatched", params.disagg_request_id)
        return await send(client, request, server, hooks, req_id)

    OpenAIDisaggregatedService._verify_ctx_response = verify_response
    OpenAIClient.send_request = send_request


def main() -> None:
    """Install test-only instrumentation, then invoke the official serving CLI."""
    if sys.argv[1] == "disaggregated":
        _start_capture()
        _install_handoff_gate()
    else:
        GenerationExecutor._create_ipc_executor = staticmethod(_create_executor)
    from tensorrt_llm.commands.serve import main as serve

    try:
        serve()
    finally:
        _stop_capture()


if __name__ == "__main__":
    main()
