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

import os
import time
from collections.abc import Callable

from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.logger import logger
from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (  # noqa: E402
    AgentDesc,
    BaseAgentConfig,
    MemoryDescs,
    MemoryType,
    TransferState,
)
from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (
    NixlTransferAgent as CppNixlTransferAgent,
)
from tensorrt_llm.tensorrt_llm_transfer_agent_binding import TransferStatus as CppTransferStatus

from ..base.agent import BaseTransferAgent, RegMemoryDescs, TransferRequest, TransferStatus
from .bounce_knobs import effective_agent_bounce_params

# NIXL's UCX progress thread (nixlUcxSharedThread) casts pthrDelay to int before poll(), so
# values above INT_MAX would turn negative and block indefinitely.
_MAX_PROGRESS_THREAD_DELAY_US = (1 << 31) - 1
_MAX_UINT32 = (1 << 32) - 1


class BindingsNixlTransferStatus(TransferStatus):
    """TransferStatus wrapper using C++ bindings with GIL release."""

    def __init__(self, cpp_status, agent_name: str = "?"):
        self._cpp_status = cpp_status
        self._agent_name = agent_name
        self.in_progress = True

    def is_completed(self) -> bool:
        """Check if transfer is completed (releases GIL)."""
        return self._cpp_status.is_completed()

    @nvtx_range("BindingsNixlTransferStatus.wait")
    def wait(self, timeout_ms=None, *, stop_requested: Callable[[], bool] | None = None) -> bool:
        """Poll a transfer, optionally stopping when its agent is fenced.

        A False result can still be IN_PROGRESS. Callers must retain the handle
        and its memory until a later wait observes a terminal native result.
        """
        start_time = time.time()
        if timeout_ms is None:
            timeout_ms = -1
        if stop_requested is None:
            result = self._cpp_status.wait(timeout_ms)
        else:
            deadline = None if timeout_ms < 0 else time.monotonic() + timeout_ms / 1000
            result = TransferState.IN_PROGRESS
            while not stop_requested():
                poll_ms = 100
                if deadline is not None:
                    poll_ms = max(0, min(poll_ms, int((deadline - time.monotonic()) * 1000)))
                result = self._cpp_status.wait(poll_ms)
                if result != TransferState.IN_PROGRESS or (
                    deadline is not None and time.monotonic() >= deadline
                ):
                    break
        self.in_progress = result == TransferState.IN_PROGRESS
        if result != TransferState.SUCCESS:
            log = logger.debug if self.in_progress else logger.error
            log(
                f"NIXL (cpp binding) wait returned non-SUCCESS state={result} "
                f"after {time.time() - start_time:.3f}s (agent={self._agent_name})."
            )
        return result == TransferState.SUCCESS

    def wait_for_bounce_scatter_drain(self, timeout_ms: int) -> bool:
        wait = getattr(self._cpp_status, "wait_for_bounce_scatter_drain", None)
        return wait is not None and wait(timeout_ms)

    def last_status_str(self) -> str:
        get = getattr(self._cpp_status, "get_last_status_str", None)
        return get() if get is not None else "<unavailable>"

    def last_status(self) -> int:
        get = getattr(self._cpp_status, "get_last_status", None)
        return int(get()) if get is not None else -1

    def release(self) -> bool:
        """Release the backend request handle (releases GIL).

        Returns:
            True if the backend accepted the release. For NIXL, calls after a
            successful release return True without reaching the backend.
        """
        return self._cpp_status.release()

    def __del__(self):
        """Release the handle without the GIL before the C++ status is destroyed.

        Releasing waits for the NIXL agent's lock, which load_remote_agent holds
        for the whole metadata load. The C++ destructor that runs next finds
        nothing left to release, so it cannot stop every Python thread while
        it waits.
        """
        if getattr(self, "_cpp_status", None) is not None:
            self.release()


class BindingsNixlTransferAgent(BaseTransferAgent):
    """NixlTransferAgent using C++ bindings with GIL release support.

    This implementation uses the standalone nixl_bindings C++ module which releases
    the GIL during blocking operations like wait().

    The nixl_bindings module is independent from the main trtllm bindings,
    so trtllm can function normally even without NIXL.
    """

    supports_handle_retirement = hasattr(CppTransferStatus, "release")

    @staticmethod
    def normalize_backend(backend: str) -> str:
        normalize = getattr(CppNixlTransferAgent, "normalize_backend", None)
        if normalize is None:
            # Older bindings support these same two native backends.
            return "LIBFABRIC" if backend == "LIBFABRIC" else "UCX"
        return normalize(backend)

    def __init__(
        self,
        name: str,
        use_prog_thread: bool = True,
        num_threads: int = 1,
        enable_telemetry: bool = False,
        rank: int | None = None,
        world_size: int | None = None,
        agent_buffer_size_mb: int = 0,
        agent_bounce_params: dict[str, str] | None = None,
        progress_thread_delay_us: int = 0,
        num_workers: int | str | None = None,
        enable_numa_affinity: bool = False,
        numa_node: int | None = None,
        enable_fabric_d2d_transfer: bool = False,
        **kwargs,
    ):
        """Initialize a C++ NIXL transfer agent via nanobind bindings.

        Args:
            progress_thread_delay_us: Event-wait timeout in microseconds for the NIXL progress
                thread (0..INT_MAX). Default 0 keeps zero-timeout polling.
            num_workers: Total UCX worker count passed directly to ``BaseAgentConfig.num_workers``
                (matching legacy direct callers and ``TRTLLM_NIXL_NUM_WORKERS``). Accepts a
                positive int or decimal string; ``None`` defers to ``TRTLLM_NIXL_NUM_WORKERS`` or
                the backend default. Note: ``CacheTransceiverConfig.nixl_num_workers`` specifies
                shared UCX workers and is converted to total workers in ``_create_nixl_agent``.
            enable_numa_affinity: Temporarily pin NIXL agent/backend initialization to the GPU's
                local host NUMA node (intersected with the calling thread's CPU mask). Defaults
                to ``False``.
            numa_node: Optional explicit host NUMA node override used when
                ``enable_numa_affinity`` is ``True``; ``None`` auto-detects from the active GPU.
        """
        if (
            isinstance(progress_thread_delay_us, bool)
            or not isinstance(progress_thread_delay_us, int)
            or progress_thread_delay_us < 0
            or progress_thread_delay_us > _MAX_PROGRESS_THREAD_DELAY_US
        ):
            raise ValueError(
                f"progress_thread_delay_us must be an int in [0, {_MAX_PROGRESS_THREAD_DELAY_US}], "
                f"got {progress_thread_delay_us!r}"
            )

        parsed_num_workers: int | None = None
        if num_workers is not None:
            if isinstance(num_workers, bool):
                raise ValueError(f"num_workers must be a positive integer, got {num_workers!r}")
            if isinstance(num_workers, str):
                stripped = num_workers.strip()
                if not stripped or not stripped.isascii() or not stripped.isdigit():
                    raise ValueError(f"num_workers must be a positive integer, got {num_workers!r}")
                parsed_num_workers = int(stripped)
            elif isinstance(num_workers, int):
                parsed_num_workers = num_workers
            else:
                raise ValueError(f"num_workers must be a positive integer, got {num_workers!r}")
            if parsed_num_workers <= 0 or parsed_num_workers > _MAX_UINT32:
                raise ValueError(
                    f"num_workers must be a positive 32-bit integer, got {num_workers!r}"
                )

        backend_params = kwargs
        for key, value in backend_params.items():
            backend_params[key] = str(value)
        backend_params["num_threads"] = str(num_threads)

        # Bounce config stays OUT of backend_params: backend_params is forwarded verbatim to the
        # NIXL backend plugin, while the bounce knobs ride their own BaseAgentConfig fields.
        agent_bounce_params = effective_agent_bounce_params(agent_bounce_params)
        # Resolve total UCX workers for BaseAgentConfig::numWorkers: explicit num_workers
        # (raw plugin total, preserving legacy direct-caller units) > TRTLLM_NIXL_NUM_WORKERS
        # env var (raw plugin total) > backend default (0 -> unset).
        resolved_num_workers = 0
        if parsed_num_workers is not None:
            resolved_num_workers = parsed_num_workers
        else:
            nixl_num_workers = os.environ.get("TRTLLM_NIXL_NUM_WORKERS")
            if nixl_num_workers is not None:
                try:
                    workers = int(nixl_num_workers)
                except ValueError:
                    workers = 0
                if 0 < workers <= _MAX_UINT32:
                    resolved_num_workers = workers
                else:
                    logger.warning(
                        f"Ignoring invalid TRTLLM_NIXL_NUM_WORKERS={nixl_num_workers!r} "
                        f"(expected an integer in [1, {_MAX_UINT32}])"
                    )

        # Agent-level tuning knobs ride their own BaseAgentConfig fields rather than
        # backend_params (which is forwarded verbatim to the NIXL backend plugin).
        # Omit enable_fabric_d2d_transfer when False so pre-existing C++ bindings without that
        # keyword continue to start standard NIXL without raising TypeError.
        config_kwargs: dict[str, object] = {
            "multi_thread": False,
            "use_listen_thread": False,
            "enable_telemetry": enable_telemetry,
            "backend_params": backend_params,
            "rank": rank,
            "world_size": world_size,
            "agent_buffer_size_mb": agent_buffer_size_mb,
            "bounce_params": agent_bounce_params or {},
            "progress_thread_delay_us": progress_thread_delay_us,
            "num_workers": resolved_num_workers,
            "enable_numa_affinity": enable_numa_affinity,
            "numa_node": numa_node,
        }
        if enable_fabric_d2d_transfer:
            config_kwargs["enable_fabric_d2d_transfer"] = True
        config = BaseAgentConfig(name, use_prog_thread, **config_kwargs)
        self._cpp_agent = CppNixlTransferAgent(config)
        self._fabric_d2d_quiesced_after_shutdown = True
        self.name = name
        logger.info(
            f"BindingsNixlTransferAgent init: agent={name} "
            f"use_prog_thread={use_prog_thread} num_threads={num_threads} "
            f"enable_telemetry={enable_telemetry} backend_params={backend_params} "
            f"agent_buffer_size_mb={agent_buffer_size_mb} "
            f"agent_bounce_params={agent_bounce_params or {}} "
            f"progress_thread_delay_us={progress_thread_delay_us} "
            f"num_workers={resolved_num_workers or 'default'} "
            f"enable_numa_affinity={enable_numa_affinity} "
            f"numa_node={self.numa_node} "
            f"enable_fabric_d2d_transfer={enable_fabric_d2d_transfer} "
            f"UCX_TLS={os.environ.get('UCX_TLS', '<unset>')} "
            f"UCX_LOG_LEVEL={os.environ.get('UCX_LOG_LEVEL', '<unset>')}"
        )

    def shutdown(self):
        cpp_agent = getattr(self, "_cpp_agent", None)
        if cpp_agent is None:
            return
        # Mark non-quiesced before clearing _cpp_agent so concurrent readers during
        # shutdown never observe the initial True default while DMA may still be active.
        self._fabric_d2d_quiesced_after_shutdown = False
        # Null out first so a re-entrant call after a raise is a no-op; errors propagate.
        self._cpp_agent = None
        try:
            cpp_agent.shutdown()
        finally:
            quiesced = bool(getattr(cpp_agent, "fabric_d2d_quiesced", True))
            self._fabric_d2d_quiesced_after_shutdown = quiesced
            if not quiesced:
                # Retain the C++ transport owner until a retry proves DMA quiescence.
                self._unquiesced_cpp_agent = cpp_agent

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.shutdown()

    def register_memory(self, descs: RegMemoryDescs):
        """Register memory regions."""
        cpp_descs = self._convert_reg_memory_descs(descs)
        self._cpp_agent.register_memory(cpp_descs)

    def deregister_memory(self, descs: RegMemoryDescs):
        """Deregister memory regions."""
        cpp_descs = self._convert_reg_memory_descs(descs)
        self._cpp_agent.deregister_memory(cpp_descs)

    def load_remote_agent(self, name: str, agent_desc: bytes):
        """Load a remote agent by its descriptor (bytes)."""
        cpp_desc = AgentDesc.deserialize(agent_desc)
        self._cpp_agent.load_remote_agent(name, cpp_desc)

    def load_remote_agent_by_connection(self, name: str, connection_info: str):
        """Load a remote agent by connection info."""
        self._cpp_agent.load_remote_agent_by_connection(name, connection_info)

    def peer_supports_bounce(self, name: str) -> bool:
        supports = getattr(self._cpp_agent, "peer_supports_bounce", None)
        return self.bounce_enabled if supports is None else supports(name)

    @property
    def bounce_enabled(self) -> bool:
        """Whether the NIXL bounce v2 fast path is active on this agent."""
        return self._cpp_agent.bounce_enabled

    def set_scatter_order_stream(self, stream_handle: int) -> bool:
        """Order bounce receive scatters on the CUDA stream ``stream_handle`` (0 = private streams).

        Returns whether the stream is in effect (False when bounce is inactive, the
        ``scatter_on_order_stream`` knob is off, or the stream is on another device).
        """
        return bool(self._cpp_agent.set_scatter_order_stream(int(stream_handle)))

    @property
    def bounce_submit_count(self) -> int:
        """Number of transfer requests routed to the bounce fast path so far."""
        return self._cpp_agent.bounce_submit_count

    @property
    def bounce_reject_count(self) -> int:
        """Number of transfer requests the bounce admission gate declined (bounce enabled)."""
        return self._cpp_agent.bounce_reject_count

    @property
    def bounce_reject_counts(self) -> dict[str, int]:
        """Per-reason rejection counts, keyed by the C++ BounceRejectReason snake_case name."""
        return self._cpp_agent.bounce_reject_counts

    @property
    def fabric_d2d_enabled(self) -> bool:
        """Whether the opt-in PostXfer Fabric D2D fast path is active on this agent."""
        return bool(getattr(self._cpp_agent, "fabric_d2d_enabled", False))

    @property
    def fabric_d2d_quiesced(self) -> bool:
        """Whether the PostXfer Fabric D2D copy stream is proven quiescent."""
        cpp_agent = getattr(self, "_cpp_agent", None)
        if cpp_agent is None:
            unquiesced = getattr(self, "_unquiesced_cpp_agent", None)
            if unquiesced is not None:
                quiesced = bool(getattr(unquiesced, "fabric_d2d_quiesced", True))
                if quiesced:
                    self._fabric_d2d_quiesced_after_shutdown = True
                    self._unquiesced_cpp_agent = None
                return quiesced
            return getattr(self, "_fabric_d2d_quiesced_after_shutdown", True)
        return bool(getattr(cpp_agent, "fabric_d2d_quiesced", True))

    def peer_supports_fabric_d2d(self, name: str) -> bool:
        """Whether remote peer `name` has published fabric regions ready for D2D writes."""
        supports = getattr(self._cpp_agent, "peer_supports_fabric_d2d", None)
        return False if supports is None else bool(supports(name))

    def peer_fabric_d2d_failed(self, name: str) -> bool:
        """Whether asynchronous fabric import for remote peer `name` failed."""
        failed = getattr(self._cpp_agent, "peer_fabric_d2d_failed", None)
        return False if failed is None else bool(failed(name))

    @property
    def fabric_d2d_submit_count(self) -> int:
        """Number of transfer requests executed via the PostXfer Fabric D2D path."""
        return int(getattr(self._cpp_agent, "fabric_d2d_submit_count", 0))

    @property
    def fabric_d2d_fallback_count(self) -> int:
        """Number of eligible VRAM writes that fell back to standard NIXL while fabric D2D was on."""
        return int(getattr(self._cpp_agent, "fabric_d2d_fallback_count", 0))

    @property
    def fabric_d2d_bytes(self) -> int:
        """Total bytes transferred via the PostXfer Fabric D2D path."""
        return int(getattr(self._cpp_agent, "fabric_d2d_bytes", 0))

    @property
    def progress_thread_delay_us(self) -> int:
        """Configured NIXL progress thread event-wait delay in microseconds."""
        return self._cpp_agent.progress_thread_delay_us

    @property
    def num_workers(self) -> int:
        """Effective number of shared UCX workers configured on this agent (0 if unsupported)."""
        return self._cpp_agent.num_workers

    @property
    def numa_node(self) -> int | None:
        """Effective host NUMA node applied during agent initialization, if any."""
        return self._cpp_agent.numa_node

    def get_local_agent_desc(self) -> bytes:
        """Get the local agent descriptor as bytes."""
        agent_desc = self._cpp_agent.get_local_agent_desc()
        return (
            agent_desc.serialize()
        )  # Serialize structured AgentDesc to opaque bytes for transport

    def get_local_connection_info(self) -> str:
        """Get the local connection info."""
        return self._cpp_agent.get_local_connection_info()

    def invalidate_remote_agent(self, name: str):
        """Invalidate a remote agent."""
        self._cpp_agent.invalidate_remote_agent(name)

    def check_remote_descs(self, name: str, memory_descs: MemoryDescs) -> bool:
        """Check if remote descriptors are available.

        memory_descs should be C++ MemoryDescs type.
        """
        return self._cpp_agent.check_remote_descs(name, memory_descs)

    def notify_sync_message(self, name: str, sync_message: str):
        """Send a sync message to a remote agent."""
        self._cpp_agent.notify_sync_message(name, sync_message)

    def get_notified_sync_messages(self):
        """Get notified sync messages."""
        return self._cpp_agent.get_notified_sync_messages()

    @nvtx_range("BindingsNixlTransferAgent.submit_transfer_requests")
    def submit_transfer_requests(self, request: TransferRequest) -> BindingsNixlTransferStatus:
        """Submit transfer requests and return status.

        request should be a C++ TransferRequest (from tensorrt_llm_transfer_agent_binding).
        """
        cpp_status = self._cpp_agent.submit_transfer_requests(request)
        if cpp_status is None:
            raise RuntimeError("NIXL could not create a transfer request")
        return BindingsNixlTransferStatus(cpp_status, agent_name=self.name)

    def _convert_reg_memory_descs(self, descs: RegMemoryDescs) -> "MemoryDescs":
        """Convert Python RegMemoryDescs to C++ MemoryDescs.

        RegMemoryDescs.descs is List[Tuple[int, int, int, str]] = (ptr, size, device_id, name)
        Extract first 3 elements for C++ batch constructor.
        """
        mem_type = self._convert_memory_type(descs.type)
        # Extract (ptr, size, device_id) from 4-tuple, discard name
        tuples = [(d[0], d[1], d[2]) for d in descs.descs]
        return MemoryDescs(mem_type, tuples)

    def _convert_memory_type(self, py_type: str) -> "MemoryType":
        """Convert Python memory type string to C++ MemoryType."""
        type_map = {
            "DRAM": MemoryType.DRAM,
            "VRAM": MemoryType.VRAM,
            "GPU": MemoryType.VRAM,
            "BLK": MemoryType.BLK,
            "OBJ": MemoryType.OBJ,
            "FILE": MemoryType.FILE,
        }
        return type_map.get(py_type.upper(), MemoryType.VRAM)
