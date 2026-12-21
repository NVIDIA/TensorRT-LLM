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
import time
from enum import Enum
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import DirectPeerCopyConfig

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
    def __init__(self, agent: nixl_agent, handle: nixl_xfer_handle):
        self.agent = agent
        self.handle = handle

    def is_completed(self):
        status = TransferState(self.agent.check_xfer_state(self.handle))
        return status == TransferState.DONE

    def wait(self, timeout_ms=None):
        start_time = time.time()
        status = TransferState.PENDING
        sleep_time = 0.0001  # 0.1ms in seconds
        max_sleep_time = 0.01  # 10ms in seconds

        timeout = timeout_ms / 1000 if timeout_ms is not None else None

        while status in (TransferState.PENDING, TransferState.PROCESSING):
            status = TransferState(self.agent.check_xfer_state(self.handle))
            if status == TransferState.ERROR:
                logger.error("NIXL transfer entered ERROR state (agent=%s).", self.agent.name)
                return False
            if timeout is not None and (time.time() - start_time > timeout):
                logger.warning("NIXL transfer wait timed out after %s ms.", timeout_ms)
                return False
            time.sleep(sleep_time)
            sleep_time = min(sleep_time * 2, max_sleep_time)
        return status == TransferState.DONE

    def is_unquiesced(self) -> bool:
        """This agent has no direct peer copy, so no transfer is unquiesced."""
        return False


class NixlTransferAgent(BaseTransferAgent):
    """NixlTransferAgent using Python nixl library."""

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
        direct_peer_copy: "DirectPeerCopyConfig | None" = None,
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
        :param direct_peer_copy: Accepted for interface consistency; this agent has no direct
            peer copy, so a config is ignored with a warning.
        """
        if agent_buffer_size_mb > 0:
            logger.warning(
                "kv_cache_bounce_size_mb > 0 requests the transfer-agent bounce buffer, which "
                "the pure-Python NIXL agent does not implement; ignoring it and any "
                "agent_bounce_params (standard NIXL transfers are used)"
            )
        if direct_peer_copy is not None:
            logger.warning_once(
                "direct_peer_copy is only supported by the C++ NIXL agent binding; the "
                "pure-Python NIXL agent ignores it (standard NIXL transfers are used)",
                key="direct_peer_copy_pure_python_agent",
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

    def shutdown(self):
        if getattr(self, "agent", None) is None:
            return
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

    def deregister_memory(self, descs: RegMemoryDescs):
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

    @property
    def direct_peer_copy_enabled(self) -> bool:
        """This agent has no direct peer copy."""
        return False

    def direct_peer_copy_stop(self) -> bool:
        """This agent has no direct peer copy, so no copy is in flight."""
        return True

    def direct_peer_copy_retire_mapping(self, name: str) -> None:
        """This agent has no direct peer copy, so it maps no peer."""

    def notify_sync_message(self, name: str, sync_message: str):
        raise NotImplementedError

    @nvtx_range("NixlTransferAgent.submit_transfer_requests")
    def submit_transfer_requests(self, request: TransferRequest) -> TransferStatus:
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
        return NixlTransferStatus(self.agent, handle)
