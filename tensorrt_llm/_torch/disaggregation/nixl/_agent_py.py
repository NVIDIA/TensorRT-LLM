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

import importlib
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum

from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.logger import logger

# Import base classes for type compatibility
from ..base.agent import (
    BaseTransferAgent,
    MemoryDescs,
    RegMemoryDescs,
    TransferRequest,
    TransferStatus,
)

# The PyPI ``nixl`` meta-package provides a top-level ``nixl`` shim that
# redirects to ``nixl_cu13`` or ``nixl_cu12``. When only ``nixl-cu13`` (or
# ``nixl-cu12``) is installed without the meta-package, ``import nixl`` fails.
# Try the CUDA-specific packages first, then fall back to the meta-package.
_nixl_mod = None
for _candidate in ("nixl_cu13", "nixl_cu12", "nixl"):
    try:
        _nixl_mod = importlib.import_module(_candidate)
        break
    except ImportError:
        continue
if _nixl_mod is None:
    raise ImportError(
        "Could not find a NIXL Python package. "
        "Install ``nixl-cu13`` (CUDA 13) or ``nixl-cu12`` (CUDA 12)."
    )
nixl_agent = _nixl_mod.nixl_agent
nixl_agent_config = _nixl_mod.nixl_agent_config
nixl_xfer_handle = _nixl_mod.nixl_xfer_handle


class TransferState(Enum):
    PENDING = "PENDING"
    PROCESSING = "PROC"
    DONE = "DONE"
    ERROR = "ERROR"


class NixlTransferStatus(TransferStatus):
    def __init__(
        self,
        agent: nixl_agent,
        handle: nixl_xfer_handle,
        on_terminal: Callable[["NixlTransferStatus"], None] | None = None,
    ) -> None:
        self.agent = agent
        self.handle = handle
        self._on_terminal = on_terminal
        self._lock = threading.Lock()
        self._state = TransferState.PENDING

    def _poll(self) -> TransferState:
        # The caller and the drain can poll the same handle concurrently.
        with self._lock:
            if self._state in (TransferState.DONE, TransferState.ERROR):
                return self._state
            try:
                result = self.agent.check_xfer_state(self.handle)
            except Exception as exc:
                # NIXL 1.6 maps terminal errors to distinct direct subclasses of Exception.
                self._state = TransferState.ERROR
                result = f"{type(exc).__name__}: {exc}"
            else:
                self._state = TransferState.ERROR if result == "ERR" else TransferState(result)
            if self._state in (TransferState.DONE, TransferState.ERROR) and self._on_terminal:
                self._on_terminal(self)
                self._on_terminal = None
            if self._state == TransferState.ERROR:
                logger.error("NIXL transfer failed (agent=%s): %s", self.agent.name, result)
            return self._state

    def is_completed(self) -> bool:
        return self._poll() == TransferState.DONE

    def wait(self, timeout_ms: int | None = None) -> bool:
        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        sleep_time = 0.0001
        while True:
            status = self._poll()
            if status == TransferState.DONE:
                return True
            if status == TransferState.ERROR:
                return False
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning("NIXL transfer wait timed out after %s ms.", timeout_ms)
                    return False
                sleep_time = min(sleep_time, remaining)
            time.sleep(sleep_time)
            sleep_time = min(sleep_time * 2, 0.01)


class NixlTransferAgent(BaseTransferAgent):
    """NixlTransferAgent using Python nixl library."""

    _DRAIN_TIMEOUT_MS = 5000
    _PRUNE_INTERVAL = 64

    def __init__(
        self,
        name: str,
        use_prog_thread: bool = True,
        num_threads: int = 1,
        rank: int | None = None,
        world_size: int | None = None,
        agent_buffer_size_mb: int = 0,
        agent_bounce_params: dict[str, str] | None = None,
        progress_thread_delay_us: int = 0,
        num_workers: int | None = None,
        enable_numa_affinity: bool = False,
        numa_node: int | None = None,
        **kwargs,
    ):
        """Initialize NixlTransferAgent.

        :param name: Name of the agent.
        :param use_prog_thread: Whether to enable the progress thread, if available.
        :param num_threads: Specify number of threads for the supported multi-threaded backends.
        :param rank: Process rank, used only to keep the shared agent interface consistent.
        :param world_size: Process count, used only to keep the shared agent interface consistent.
        :param agent_buffer_size_mb: Accepted for interface consistency; this agent has no
            transfer-agent bounce buffer, so a positive size is ignored with a warning.
        :param agent_bounce_params: Accepted for interface consistency; ignored alongside
            agent_buffer_size_mb.
        :param progress_thread_delay_us: Accepted for interface consistency; ignored by the
            pure-Python agent.
        :param num_workers: Accepted for interface consistency; ignored by the pure-Python agent.
        :param enable_numa_affinity: Accepted for interface consistency; ignored by the
            pure-Python agent.
        :param numa_node: Accepted for interface consistency; ignored by the pure-Python agent.
        """
        if agent_buffer_size_mb > 0:
            logger.warning(
                "kv_cache_bounce_size_mb > 0 requests the transfer-agent bounce buffer, which "
                "the pure-Python NIXL agent does not implement; ignoring it and any "
                "agent_bounce_params (standard NIXL transfers are used)"
            )
        if num_workers is not None or numa_node is not None:
            logger.warning(
                "Pure-Python NIXL agent ignores C++ transfer-agent options "
                f"(num_workers={num_workers}, numa_node={numa_node})"
            )
        if (rank is None) != (world_size is None):
            raise ValueError("rank and world_size must be specified together")
        if rank is not None:
            assert world_size is not None
            if world_size <= 0 or rank < 0 or rank >= world_size:
                raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

        self.name = name
        self.backends = ["UCX"]
        agent_config = nixl_agent_config(
            enable_prog_thread=use_prog_thread, backends=self.backends, num_threads=num_threads
        )
        self.agent = nixl_agent(name, agent_config)

        self._activity = threading.Condition(threading.Lock())
        self._active_transfers: set[NixlTransferStatus] = set()
        self._submitting = 0
        self._draining = False
        self._until_prune = self._PRUNE_INTERVAL

    @property
    def has_active_transfers(self) -> bool:
        """Return whether a transfer can still access registered memory."""
        with self._activity:
            return bool(self._submitting or self._active_transfers)

    def _retire_transfer(self, status: NixlTransferStatus) -> None:
        with self._activity:
            self._active_transfers.discard(status)

    @contextmanager
    def _pause_submissions(self) -> Iterator[None]:
        # Keep admission closed from the snapshot through the backend call.
        with self._activity:
            if self._draining:
                raise RuntimeError("NIXL teardown is already in progress")
            self._draining = True
        try:
            yield
        finally:
            with self._activity:
                self._draining = False

    def _drain_active_transfers(self, timeout_ms: int | None = None) -> None:
        """Wait for pending submissions and transfers under one deadline."""
        if timeout_ms is None:
            timeout_ms = self._DRAIN_TIMEOUT_MS
        deadline = time.monotonic() + timeout_ms / 1000
        with self._activity:
            # A submitter can be inside transfer() before it publishes the handle.
            self._activity.wait_for(lambda: not self._submitting, deadline - time.monotonic())
            active = tuple(self._active_transfers)
        for status in active:
            remaining_ms = math.ceil((deadline - time.monotonic()) * 1000)
            if remaining_ms > 0:
                status.wait(timeout_ms=remaining_ms)
            else:
                status.is_completed()
        # A terminal error and a timeout both return False. Only a timeout retains the handle.
        if self.has_active_transfers:
            message = (
                f"NIXL agent {self.name} still has in-flight transfers after {timeout_ms} ms. "
                "Retaining the agent and registered memory."
            )
            logger.warning(message)
            raise RuntimeError(message)

    def shutdown(self) -> None:
        if getattr(self, "agent", None) is None:
            return
        with self._pause_submissions():
            self._drain_active_transfers()
            self.agent = None

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()

    def _get_validated_reg_descs(self, descs: RegMemoryDescs):
        if not descs.descs:
            raise ValueError("descs.descs must not be empty")
        if isinstance(descs.descs[0], tuple) and len(descs.descs[0]) != 4:
            raise ValueError(
                f"Expected 4 elements per desc, got {len(descs.descs[0])}: {descs.descs[0]}"
            )
        reg_descs = self.agent.get_reg_descs(descs.descs, descs.type)
        if reg_descs is None:
            raise RuntimeError(
                f"nixl get_reg_descs returned None for type={descs.type}, count={len(descs.descs)}"
            )
        return reg_descs

    def register_memory(self, descs: RegMemoryDescs):
        self.agent.register_memory(self._get_validated_reg_descs(descs))

    def deregister_memory(self, descs: RegMemoryDescs) -> None:
        with self._pause_submissions():
            self._drain_active_transfers()
            self.agent.deregister_memory(self._get_validated_reg_descs(descs))

    def load_remote_agent(self, name: str, agent_desc: bytes):
        self.agent.add_remote_agent(agent_desc)

    def get_local_agent_desc(self):
        return self.agent.get_agent_metadata()

    def invalidate_remote_agent(self, name: str):
        self.agent.remove_remote_agent(name)

    def check_remote_descs(self, name: str, memory_descs: MemoryDescs) -> bool:
        if len(memory_descs.descs) == 0:
            return self.agent.check_remote_metadata(name)
        descs = self.agent.get_xfer_descs(memory_descs.descs, memory_descs.type)
        if descs is None:
            raise RuntimeError("nixl get_xfer_descs returned None for remote descriptors")
        return self.agent.check_remote_metadata(name, descs)

    def set_scatter_order_stream(self, stream_handle: int) -> bool:
        """No transfer-agent bounce here, so there are no receive scatters to order."""
        return False

    def notify_sync_message(self, name: str, sync_message: str):
        raise NotImplementedError

    @nvtx_range("NixlTransferAgent.submit_transfer_requests")
    def submit_transfer_requests(self, request: TransferRequest) -> NixlTransferStatus:
        with self._activity:
            if self.agent is None or self._draining:
                raise RuntimeError("Cannot submit during NIXL teardown or after shutdown")
            # Reclaim handles that callers stopped polling. Amortize scans over submissions.
            self._until_prune -= 1
            active = ()
            if not self._until_prune:
                active = tuple(self._active_transfers)
                self._until_prune = max(self._PRUNE_INTERVAL, len(active))
            self._submitting += 1
        try:
            for status in active:
                status.is_completed()
            return self._submit_transfer(request)
        finally:
            with self._activity:
                self._submitting -= 1
                if not self._submitting:
                    self._activity.notify_all()

    def _submit_transfer(self, request: TransferRequest) -> NixlTransferStatus:
        src_xfer_descs = self.agent.get_xfer_descs(request.src_descs.descs, request.src_descs.type)
        if src_xfer_descs is None:
            raise RuntimeError(
                f"nixl get_xfer_descs returned None for src type={request.src_descs.type}"
            )
        dst_xfer_descs = self.agent.get_xfer_descs(request.dst_descs.descs, request.dst_descs.type)
        if dst_xfer_descs is None:
            raise RuntimeError(
                f"nixl get_xfer_descs returned None for dst type={request.dst_descs.type}"
            )
        sync_message = "" if request.sync_message is None else request.sync_message
        handle = self.agent.initialize_xfer(
            request.op,
            src_xfer_descs,
            dst_xfer_descs,
            request.remote_name,
            sync_message,
        )
        status = self.agent.transfer(handle)
        if status == "ERROR":
            raise RuntimeError(
                f"NIXL transfer failed: op={request.op}, remote={request.remote_name}"
            )
        if status == "DONE":
            return NixlTransferStatus(self.agent, handle)
        transfer = NixlTransferStatus(self.agent, handle, self._retire_transfer)
        with self._activity:
            self._active_transfers.add(transfer)
        return transfer
