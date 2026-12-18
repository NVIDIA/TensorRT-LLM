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
"""NCCL EP utilities backed by the embedded ``nccl.ep`` facade and nccl4py's
shared ``nccl`` namespace.

Owns the long-lived NCCL EP resources (communicator, group, persistent receive
NDTensors) for the MoE NcclEP communication strategy. Per-step dispatch handles
are created in ``communication/nccl_ep.py``. ``use_internal_fp8_dispatch`` gates allocation of
the persistent FP8 scales receive buffer.
"""

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch
from packaging.version import InvalidVersion, Version

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from .moe_comm_timeout_guard import (
    register_moe_comm_timeout_proxy,
    unregister_moe_comm_timeout_proxy,
)

if TYPE_CHECKING:
    from mpi4py.MPI import Comm as MpiComm
    from nccl.core import Communicator, UniqueId
    from nccl.ep import Group

_MIN_NCCL_EP_INT32_TOPK_VERSION = "0.2"
_NCCL_RUNTIME_ERRORS = (RuntimeError, OSError)
_NCCL_AVAILABILITY_ERRORS = (ImportError,) + _NCCL_RUNTIME_ERRORS

_nccl_ep_installed: Optional[bool] = None


_EpCommKey = tuple[tuple[int, ...], int]


class _EpCommState(NamedTuple):
    """A pending communicator or a cached capability decision."""

    comm: "Communicator | None" = None
    mpi: "MpiComm | None" = None
    reason: str | None = None


_ep_comm_cache: dict[_EpCommKey, _EpCommState] = {}
_ep_nvlink_p2p_cache: dict[_EpCommKey, str | None] = {}


def _ep_comm_key(mapping: Mapping) -> _EpCommKey:
    return (tuple(mapping.moe_ep_group), torch.cuda.current_device())


def _create_ep_mpi_comm(mapping: Mapping) -> "MpiComm | None":
    """Create an MPI communicator scoped to ``mapping.moe_ep_group``, or None when MPI is disabled."""
    from tensorrt_llm._utils import mpi_comm, mpi_disabled

    if mpi_disabled():
        return None
    # Lazy recreation involves only dispatching EP members, not every pipeline stage.
    group = mpi_comm().Get_group()
    try:
        ep_group = group.Incl(mapping.moe_ep_group)
        try:
            return mpi_comm().Create_group(ep_group)
        finally:
            ep_group.Free()
    finally:
        group.Free()


def _get_local_host_id() -> str | None:
    """Return an identifier shared by processes running on the same physical host."""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        if boot_id:
            return boot_id
    except OSError:
        pass
    return None


def _ep_allgather(mapping: Mapping, ep_mpi_comm: "MpiComm | None", value: object) -> list[object]:
    """All-gather a small JSON-serializable payload across the EP group.

    Avoids ``torch.empty`` so it remains safe under ``MetaInitMode`` on Ray workers.
    """
    if ep_mpi_comm is not None:
        return list(ep_mpi_comm.allgather(value))

    import torch.distributed as dist

    pg = mapping.moe_ep_group_pg
    world_size = dist.get_world_size(pg)
    use_cuda = dist.get_backend(pg) == "nccl"
    device = torch.cuda.current_device() if use_cuda else None

    encoded = json.dumps(value).encode("utf-8")
    size_buf = torch.frombuffer(
        bytearray(len(encoded).to_bytes(8, sys.byteorder, signed=True)),
        dtype=torch.int64,
    )
    size_recv = [torch.frombuffer(bytearray(8), dtype=torch.int64) for _ in range(world_size)]
    if use_cuda:
        size_buf = size_buf.to(device)
        size_recv = [buf.to(device) for buf in size_recv]
    dist.all_gather(size_recv, size_buf, group=pg)
    lengths = [int(buf.cpu().item()) for buf in size_recv]
    max_len = max(lengths, default=0)
    if max_len == 0:
        return [None for _ in range(world_size)]

    send_raw = bytearray(max_len)
    send_raw[: len(encoded)] = encoded
    send_buf = torch.frombuffer(send_raw, dtype=torch.uint8)
    recv_bufs = [torch.frombuffer(bytearray(max_len), dtype=torch.uint8) for _ in range(world_size)]
    if use_cuda:
        send_buf = send_buf.to(device)
        recv_bufs = [buf.to(device) for buf in recv_bufs]
    dist.all_gather(recv_bufs, send_buf, group=pg)
    return [
        json.loads(buf.cpu().numpy().tobytes()[:length].decode("utf-8"))
        for buf, length in zip(recv_bufs, lengths)
    ]


def _check_local_nvlink_p2p(local_uuid: str, colocated_peer_uuids: list[str]) -> str | None:
    """Verify NVLink P2P from ``local_uuid`` to every colocated EP peer GPU."""
    try:
        import pynvml
    except ImportError as exc:
        return f"pynvml unavailable for colocated EP NVLink P2P check: {exc}"

    try:
        try:
            pynvml.nvmlDeviceGetCount()
        except pynvml.NVMLError:
            pynvml.nvmlInit()

        self_handle = pynvml.nvmlDeviceGetHandleByUUID(local_uuid)
        for peer_uuid in colocated_peer_uuids:
            peer_handle = pynvml.nvmlDeviceGetHandleByUUID(peer_uuid)
            status = pynvml.nvmlDeviceGetP2PStatus(
                self_handle,
                peer_handle,
                pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
            )
            if status != pynvml.NVML_P2P_STATUS_OK:
                return (
                    f"colocated EP peers {local_uuid} and {peer_uuid} lack NVLink P2P "
                    f"(NVML P2P status={status})"
                )
    except Exception as exc:
        return f"NVML NVLink P2P query failed for colocated EP peers: {exc}"
    return None


def get_nccl_ep_colocated_nvlink_unavailable_reason(mapping: Mapping) -> str | None:
    """Return why AUTO should skip ``NcclEP`` due to missing colocated NVLink P2P, or None.

    Requires NVLink P2P between every pair of EP peers on the same physical host.
    Preserves bridged NVLink islands (when all colocated EP peers lie within the
    same NVLink bridge) and 1-GPU/node multi-node GIN deployments (where no EP
    peers are colocated on a host).
    """
    if not is_nccl_ep_installed():
        return "nccl.ep is unavailable"
    if mapping.moe_ep_size <= 1:
        return None

    key = _ep_comm_key(mapping)
    if key in _ep_nvlink_p2p_cache:
        return _ep_nvlink_p2p_cache[key]

    from tensorrt_llm._torch.utils import get_device_uuid
    from tensorrt_llm._utils import mpi_disabled

    operational_errors: tuple[type[BaseException], ...] = (RuntimeError, OSError)
    if not mpi_disabled():
        from mpi4py.MPI import Exception as MpiException

        operational_errors += (MpiException,)

    local_host = _get_local_host_id()
    local_uuid: str | None = None
    local_reason: str | None = None
    if local_host is None:
        local_reason = (
            "unable to determine physical host identity for colocated EP NVLink P2P check"
        )
    else:
        try:
            local_uuid = get_device_uuid(torch.cuda.current_device())
        except (RuntimeError, OSError) as exc:
            local_reason = (
                f"failed to query CUDA device UUID for colocated EP NVLink P2P check: {exc}"
            )

    ep_mpi_comm = None
    try:
        ep_mpi_comm = _create_ep_mpi_comm(mapping)
        peers = _ep_allgather(mapping, ep_mpi_comm, (local_host, local_uuid))
        if local_reason is None:
            assert local_uuid is not None
            colocated_peer_uuids = sorted(
                {
                    peer_uuid
                    for peer_host, peer_uuid in peers
                    if peer_host == local_host and peer_uuid is not None and peer_uuid != local_uuid
                }
            )
            if colocated_peer_uuids:
                local_reason = _check_local_nvlink_p2p(local_uuid, colocated_peer_uuids)
        reasons = _ep_allgather(mapping, ep_mpi_comm, local_reason)
    except Exception as exc:
        if ep_mpi_comm is not None:
            logger.warning(
                "Leaving the EP MPI communicator allocated until worker exit after NVLink P2P check failure."
            )
        if not isinstance(exc, operational_errors):
            raise
        raise RuntimeInitError(f"NCCL EP colocated NVLink P2P check failed: {exc!r}") from exc

    if ep_mpi_comm is not None:
        try:
            ep_mpi_comm.Free()
        except Exception as exc:
            logger.warning(f"NCCL EP MPI communicator cleanup failed: {exc!r}")

    reason = next((r for r in reasons if r is not None), None)
    if reason is not None:
        logger.info(f"NCCL EP disabled for AUTO selection: {reason}")
    _ep_nvlink_p2p_cache[key] = reason
    return reason


def _release_ep_nccl_comm(comm: "Communicator | None", ep_mpi_comm: "MpiComm | None") -> None:
    """Release resources during coordinated teardown on all EP ranks.

    NCCL and MPI bindings use unrelated exception classes, so each native release
    must tolerate any Exception to let the remaining resources be released.
    """
    cleanup = [] if comm is None else [comm.finalize, comm.destroy]
    if ep_mpi_comm is not None:
        cleanup.append(ep_mpi_comm.Free)
    for release in cleanup:
        try:
            release()
        except Exception as e:
            logger.warning(f"NCCL EP communicator cleanup failed: {e!r}")


def _abort_ep_nccl_comm(comm: "Communicator | None", ep_mpi_comm: "MpiComm | None") -> None:
    """Abort failed initialization without entering normal collective teardown."""
    if comm is not None:
        try:
            comm.abort()
        except Exception as exc:
            # Best-effort abort must not replace the original initialization error.
            logger.warning(f"NCCL EP communicator abort failed: {exc!r}")
    if ep_mpi_comm is not None:
        logger.warning(
            "Leaving the EP MPI communicator allocated until worker exit after initialization failure."
        )


def _broadcast_ep_unique_id(mapping: Mapping, ep_mpi_comm: "MpiComm | None") -> "UniqueId":
    """Broadcast the unique ID or a root-failure sentinel in the same message."""
    import nccl.core as nccl_core

    rank = mapping.moe_ep_rank
    unique_id = None
    error: Exception | None = None
    if rank == 0:
        try:
            unique_id = nccl_core.get_unique_id()
        except Exception as exc:
            # Every root failure must send the sentinel before model loading aborts.
            error = exc
            logger.error(f"NCCL EP unique ID creation failed: {exc!r}")
    if ep_mpi_comm is not None:
        unique_id = ep_mpi_comm.bcast(unique_id, root=0)
    else:
        # Ray actors have singleton MPI worlds; bootstrap from their torch EP group.
        import torch.distributed as dist

        pg = mapping.moe_ep_group_pg
        payload = (
            unique_id.as_bytes
            if unique_id is not None
            else bytes(len(nccl_core.UniqueId().as_bytes))
        )
        wire = torch.frombuffer(
            bytearray([unique_id is not None]) + bytearray(payload), dtype=torch.uint8
        )
        if dist.get_backend(pg) == "nccl":
            wire = wire.to(torch.cuda.current_device())
        dist.broadcast(wire, src=dist.get_process_group_ranks(pg)[0], group=pg)
        payload = wire.cpu().numpy().tobytes()
        unique_id = nccl_core.UniqueId.from_bytes(payload[1:]) if payload[0] else None
    if unique_id is None:
        # Peers have received the failure sentinel, so no rank may retry model initialization.
        raise RuntimeInitError(
            "NCCL EP rank 0 could not create a communicator unique ID"
        ) from error
    return unique_id


def _create_ep_nccl_comm(mapping: Mapping) -> _EpCommState:
    """Check and retain the real communicator using its advertised capabilities."""
    import nccl.core as nccl_core
    from nccl.bindings.nccl import NCCLError
    from nccl.core.typing import NcclGinType, NcclInvalid

    from tensorrt_llm._utils import mpi_disabled

    operational_errors = (NCCLError, NcclInvalid, RuntimeError, OSError)
    if not mpi_disabled():
        from mpi4py.MPI import Exception as MpiException

        operational_errors += (MpiException,)
    ep_mpi_comm = comm = None
    try:
        ep_mpi_comm = _create_ep_mpi_comm(mapping)
        unique_id = _broadcast_ep_unique_id(mapping, ep_mpi_comm)
        comm = nccl_core.Communicator.init(
            nranks=mapping.moe_ep_size, rank=mapping.moe_ep_rank, unique_id=unique_id
        )
        # Rely on uniform NCCL configuration and platform capabilities across EP ranks;
        # under that contract, capability selection needs no additional collective.
        reason = None
        try:
            if not comm.device_api_support:
                reason = "EP communicator reports NCCL Device API unavailable"
            elif comm.n_lsa_teams > 1 and comm.gin_type == NcclGinType.NONE:
                reason = "low-latency NCCL EP requires GIN between LSA teams"
        except ValueError:
            # nccl4py may decode all properties on the first read. Unknown GIN enum
            # values indicate a nonzero transport, even when another property is read.
            pass
        if reason is not None:
            logger.info(f"NCCL EP disabled: {reason}")
            _release_ep_nccl_comm(comm, ep_mpi_comm)
            return _EpCommState(reason=reason)
        return _EpCommState(comm, ep_mpi_comm)
    except Exception as exc:
        # Every failure needs rollback, but programming errors retain their original type.
        _abort_ep_nccl_comm(comm, ep_mpi_comm)
        if not isinstance(exc, operational_errors):
            raise
        raise RuntimeInitError(
            f"NCCL EP communicator initialization/capability query failed: {exc!r}"
        ) from exc


def is_nccl_ep_installed(mapping: Mapping | None = None) -> bool:
    """Check the runtime; with EP membership, cache capabilities and the real communicator.

    A supported communicator is retained for NcclEpContext. Calls without a mapping
    only check the installed API and do not initialize CUDA or a communicator.
    A pending communicator remains allocated until context creation or strategy
    teardown, including on pipeline stages whose MoE layers are later skipped.

    Args:
        mapping: EP membership, or None for the module-only check. With a mapping,
            all EP ranks must participate with their intended CUDA device current.

    Returns:
        Whether the installed runtime and, when checked, communicator support EP.

    Raises:
        RuntimeInitError: An operational communicator bootstrap or capability-query error.
    """
    global _nccl_ep_installed
    if _nccl_ep_installed is None:
        try:
            from nccl import ep as nccl_ep

            nccl_ep.get_lib_version()
            _nccl_ep_installed = True
        except _NCCL_AVAILABILITY_ERRORS + (AttributeError,) as e:
            logger.info(f"NCCL EP disabled: nccl.ep is not usable ({e!r})")
            _nccl_ep_installed = False
    if not _nccl_ep_installed or mapping is None:
        return bool(_nccl_ep_installed)
    key = _ep_comm_key(mapping)
    if key not in _ep_comm_cache:
        _ep_comm_cache[key] = _create_ep_nccl_comm(mapping)
    return _ep_comm_cache[key].reason is None


def get_nccl_ep_unavailable_reason(mapping: Mapping) -> str:
    """Return the cached rejection reason without initializing a communicator."""
    state = _ep_comm_cache.get(_ep_comm_key(mapping))
    return state.reason if state is not None and state.reason else "nccl.ep is unavailable"


def _take_ep_nccl_comm(mapping: Mapping) -> tuple["Communicator", "MpiComm | None"]:
    """Transfer a retained communicator, creating one only for another distinct context."""
    key = _ep_comm_key(mapping)
    if not is_nccl_ep_installed(mapping):
        raise RuntimeError(f"NCCL EP unavailable: {get_nccl_ep_unavailable_reason(mapping)}")
    state = _ep_comm_cache[key]
    if state.comm is None:
        state = _create_ep_nccl_comm(mapping)
        if state.reason is not None:
            raise RuntimeError(f"NCCL EP unavailable: {state.reason}")
    assert state.comm is not None
    _ep_comm_cache[key] = _EpCommState()
    return state.comm, state.mpi


def release_pending_nccl_ep_comm(key: _EpCommKey) -> None:
    """Release the shared pending communicator during coordinated EP-rank teardown.

    Args:
        key: EP membership and CUDA device shared by participating strategies.
    """
    state = _ep_comm_cache.get(key)
    if state is not None and state.comm is not None:
        _release_ep_nccl_comm(state.comm, state.mpi)
        _ep_comm_cache[key] = _EpCommState()


def get_nccl_ep_version() -> Optional[Version]:
    """Return the loaded embedded ``libnccl_ep.so`` version, if available."""
    try:
        from nccl import ep as nccl_ep

        return Version(str(nccl_ep.get_lib_version()))
    except (ImportError, AttributeError, InvalidVersion, RuntimeError, OSError) as e:
        logger.info(f"NCCL EP version unavailable: could not determine it ({e!r})")
        return None


def nccl_ep_supports_version(minimum_version: str) -> bool:
    """Return whether the loaded NCCL-EP version meets ``minimum_version``."""
    nccl_ep_version = get_nccl_ep_version()
    if nccl_ep_version is None:
        logger.info(f"NCCL EP feature disabled: version is unavailable (< {minimum_version})")
        return False
    if nccl_ep_version < Version(minimum_version):
        logger.info(
            f"NCCL EP feature disabled: libnccl_ep {nccl_ep_version} < required {minimum_version}"
        )
        return False
    return True


def _nccl_ep_supports_int32_topk_idx() -> bool:
    """Return True when the loaded libnccl_ep supports int32 input topk_idx."""
    return nccl_ep_supports_version(_MIN_NCCL_EP_INT32_TOPK_VERSION)


def nccl_ep_supports_group_timeout() -> bool:
    """Return True when ``nccl.ep.Group`` can change its wait-loop timeout after creation."""
    try:
        from nccl.ep import Group
    except _NCCL_AVAILABILITY_ERRORS:
        return False
    return hasattr(Group, "set_timeout_ns")


class _NcclEpGroupTimeoutProxy:
    """Applies MoE communication timeouts to one NCCL EP group."""

    name = "NcclEP"

    def __init__(self, group: "Group") -> None:
        self._group = group

    def set_timeout_seconds(self, seconds: int | None) -> None:
        # The group restores the timeout it resolved at creation for 0.
        self._group.set_timeout_ns(0 if seconds is None else seconds * 1_000_000_000)


# Share contexts only for matching EP membership, CUDA device, and buffer configuration.
_ep_group_cache: dict = {}
_ep_group_refcounts: dict = {}


class NcclEpContext:
    """Long-lived NCCL EP group + receive buffers, shared across NcclEP instances.

    Owns the :class:`nccl.ep.Group`, the source :class:`nccl.core.Communicator`,
    and the rank-major LL persistent receive buffers (tokens, top-k idx / weights,
    per-source-rank counter, optional FP8 scales) wrapped as
    :class:`nccl.ep.Tensor` descriptors.

    Per-step routing handles (``Handle``) are created in ``NcclEP``, not here.
    """

    def __init__(
        self,
        mapping: Mapping,
        num_experts: int,
        max_tokens_per_rank: int,
        hidden_size: int,
        max_top_k: int,
        use_internal_fp8_dispatch: bool = False,
        layout: Optional[int] = None,
        external_fp8: bool = False,
        external_nvfp4: bool = False,
    ) -> None:
        from nccl.ep import GroupConfig, Layout

        self.mapping = mapping
        self.ep_size = mapping.moe_ep_size
        self.ep_rank = mapping.moe_ep_rank
        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.ep_size
        self.max_tokens_per_rank = max_tokens_per_rank
        self.max_top_k = max_top_k
        self.hidden_size = hidden_size
        self.uses_internal_fp8_dispatch = use_internal_fp8_dispatch
        self.external_fp8 = external_fp8
        self.external_nvfp4 = external_nvfp4
        self.layout = Layout.RANK_MAJOR if layout is None else Layout(layout)
        self.max_recv_tokens = self.ep_size * max_tokens_per_rank

        # topk_idx dtype passed to the EP runtime. NCCL-EP < 0.2 asserts
        # int64 in ncclEpUpdateHandle; 0.2+ supports TRT-LLM's native int32
        # routing ids and avoids the per-iter widening conversion.
        self.topk_idx_dtype = torch.int32 if _nccl_ep_supports_int32_topk_idx() else torch.int64

        # Auto-detect whether the linked libnccl_ep.so supports a
        # configurable recv_topk_idx kind on LayoutInfo. When the field
        # is present we set it to GLOBAL and skip the post-dispatch
        # local->global rewrite; otherwise the kernel writes LOCAL ids
        # unconditionally (older nccl-ep builds) and the dispatch
        # wrapper applies torch.where to restore the global contract
        # NVLinkOneSided also advertises.
        try:
            from nccl.ep import ExpertIdKind as _ExpertIdKind
            from nccl.ep import LayoutInfo as _LayoutInfo

            self.kernel_writes_global_ids = hasattr(_LayoutInfo(), "recv_topk_idx_kind")
            self._expert_id_kind_global = (
                _ExpertIdKind.GLOBAL if self.kernel_writes_global_ids else None
            )
        except (ImportError, AttributeError):
            self.kernel_writes_global_ids = False
            self._expert_id_kind_global = None

        # NCCL-EP 0.2 resets inactive LL rank-major recv_topk_idx rows in
        # its dispatch kernel. Retain the v0.1 pre-dispatch fill fallback for
        # a downgraded library, but do not probe a non-public config field.
        self.kernel_resets_recv_topk_idx = nccl_ep_supports_version("0.2")

        # Capability probe for the opportunistic zero-copy dispatch path.
        # When the Pythonic GroupConfig facade exposes `zero_copy` (i.e.,
        # the wheel was built against a libnccl_ep.so that has the field
        # in ncclEpGroupConfig_t), we allocate a VMM-backed,
        # window-registered dispatch output buffer; the LL dispatch
        # opportunistically picks zero-copy when recv_x->win_hdl is set
        # (nvlink-only + rank-major + !fp8). The config flag itself stays
        # AUTO/OFF -- strict zero_copy=ON requires combine inputs to be
        # windowed too, which would force a caller-side interface change
        # (the MLP output is caller-owned). The C-side strict-ON check
        # remains in the library for future use.
        self.zerocopy_enabled = not (
            use_internal_fp8_dispatch or external_fp8 or external_nvfp4
        ) and "zero_copy" in getattr(GroupConfig, "__dataclass_fields__", {})

        self.ep_group = self._timeout_proxy = None
        self._clear_buffers()
        self.comm, self._ep_mpi_comm = _take_ep_nccl_comm(mapping)
        try:
            self._initialize_buffers()
        except Exception:
            self._abort_initialization()
            raise

    def _initialize_buffers(self) -> None:
        """Create the group and buffers after taking ownership of the communicator."""
        from nccl.ep import (
            Algorithm,
            DispatchConfig,
            DispatchOutputs,
            Group,
            GroupConfig,
            LayoutInfo,
            Tensor,
        )

        num_experts, hidden_size = self.num_experts, self.hidden_size
        max_tokens_per_rank, max_top_k = self.max_tokens_per_rank, self.max_top_k
        use_internal_fp8_dispatch = self.uses_internal_fp8_dispatch
        external_fp8, external_nvfp4 = self.external_fp8, self.external_nvfp4

        dispatch_token_bytes = (
            hidden_size * 2
            if use_internal_fp8_dispatch
            else hidden_size
            if external_fp8
            else hidden_size // 2 + hidden_size // 16
            if external_nvfp4
            else hidden_size * 2
        )
        # LowLatencyLayout uses this per-token budget for both dispatch and
        # combine. A non-low-precision combine always transports a BF16 row,
        # even when dispatch used a narrower quantized representation.
        max_token_bytes = max(dispatch_token_bytes, hidden_size * 2)

        cfg = GroupConfig(
            algorithm=Algorithm.LOW_LATENCY,
            num_experts=num_experts,
            max_dispatch_tokens_per_rank=max_tokens_per_rank,
            max_recv_tokens_per_rank=self.max_recv_tokens,
            max_token_bytes=max_token_bytes,
        )
        self.ep_group = Group.create(self.comm, cfg)
        # Held here because the timeout guard holds its proxies weakly; ``destroy`` unregisters
        # the proxy before the group goes away.
        self._timeout_proxy = _NcclEpGroupTimeoutProxy(self.ep_group)
        register_moe_comm_timeout_proxy(self._timeout_proxy)

        logger.info(
            f"NCCL EP group created: ep_size={self.ep_size}, "
            f"num_experts={num_experts}, max_tokens_per_rank={max_tokens_per_rank}, "
            f"hidden_size={hidden_size}, max_top_k={max_top_k}, "
            f"layout={self.layout.name}"
        )

        device_id = torch.cuda.current_device()
        device = torch.device("cuda", device_id)

        # Dispatch output tokens: 3D [ep_size, max_tokens_per_rank, hidden]
        # for LL rank-major. When zerocopy is enabled the buffer must be
        # VMM-backed (cuMemMap) so ncclCommWindowRegister's internal
        # cuMemGetAddressRange call succeeds -- torch's caching
        # allocator returns plain cudaMalloc memory which fails that
        # check with CUDA_ERROR_INVALID_VALUE. Allocate via
        # nccl.core.mem_alloc (VMM-backed) then build a zero-copy torch
        # view over the raw pointer via the TRT-LLM CAI wrapper.
        token_dtype = torch.float8_e4m3fn if use_internal_fp8_dispatch else torch.bfloat16
        token_width = (
            hidden_size // 2
            if external_fp8
            else hidden_size // 4
            if external_nvfp4
            else hidden_size
        )
        token_shape = (self.ep_size, max_tokens_per_rank, token_width)
        # The operation-scoped zero-copy path acquires a registered window
        # from TRT-LLM's NCCL pool in NcclEP.dispatch.  Keep this ordinary
        # tensor only as the non-window fallback/template.
        self.output_tokens_buf = torch.empty(
            *token_shape,
            dtype=token_dtype,
            device=device,
        )
        # Received topk indices: int32 [ep_size, max_tokens_per_rank, max_top_k]
        # for the LL rank-major dispatch contract. -1 marks invalid rows.
        # Downstream consumers want 2D [max_recv, max_top_k]; flatten via view.
        self.recv_topk_idx_buf = torch.empty(
            self.ep_size,
            max_tokens_per_rank,
            max_top_k,
            dtype=torch.int32,
            device=device,
        )
        # Received topk weights: float32 [ep_size, max_tokens_per_rank, max_top_k]
        self.recv_topk_weights_buf = torch.empty(
            self.ep_size,
            max_tokens_per_rank,
            max_top_k,
            dtype=torch.float32,
            device=device,
        )
        # Per-source-rank received-token counter (passed via
        # LayoutInfo.src_rank_counters at dispatch time).
        self.recv_rank_counter_buf = torch.empty(
            self.ep_size,
            dtype=torch.int32,
            device=device,
        )
        # DeepSeek FP8 dispatch produces one FP32 scale per 128 logical
        # elements. LL rank-major outputs mirror the token leading dimensions.
        self.scales_buf: Optional[torch.Tensor] = None
        if use_internal_fp8_dispatch:
            if hidden_size % 512 != 0:
                raise ValueError(f"FP8 dispatch requires hidden % 512 == 0, got {hidden_size}")
            self.scales_buf = torch.empty(
                self.ep_size,
                max_tokens_per_rank,
                hidden_size // 128,
                dtype=torch.float32,
                device=device,
            )
        elif external_nvfp4:
            self.scales_buf = torch.empty(
                self.ep_size,
                max_tokens_per_rank,
                hidden_size // 16,
                dtype=torch.uint8,
                device=device,
            )

        # Wrap each persistent buffer as a Tensor descriptor. Torch owns the
        # storage; the descriptor only carries shape + a pointer (+ window
        # handle on dispatch output when zerocopy is on, so libnccl_ep's
        # opportunistic LL zero-copy path can fire).
        self.output_tokens_nd = Tensor(self.output_tokens_buf)
        self.recv_topk_idx_nd = Tensor(self.recv_topk_idx_buf)
        self.recv_topk_weights_nd = Tensor(self.recv_topk_weights_buf)
        self.recv_rank_counter_nd = Tensor(self.recv_rank_counter_buf)
        self.scales_nd: Optional[Tensor] = (
            Tensor(self.scales_buf) if self.scales_buf is not None else None
        )

        # These describe context-owned, fixed-address receive buffers and
        # immutable dispatch policy. Constructing them once keeps the eager
        # dispatch hot path to dynamic input descriptors plus handle update/
        # dispatch. The compatibility fallback remains the only path that
        # launches a pre-dispatch torch fill kernel.
        from nccl.ep import DispatchQuantizationRecipe

        self.dispatch_config = DispatchConfig(
            round_scales=0,
            quantization_recipe=(
                DispatchQuantizationRecipe.DS_FP8E3M4
                if use_internal_fp8_dispatch
                else DispatchQuantizationRecipe.FWD
                if external_nvfp4
                else DispatchQuantizationRecipe.NONE
            ),
        )
        self.dispatch_outputs = DispatchOutputs(
            tokens=self.output_tokens_nd,
            topk_weights=self.recv_topk_weights_nd,
            topk_idx=self.recv_topk_idx_nd,
            scales=self.scales_nd,
        )
        self.dispatch_layout_info = LayoutInfo(src_rank_counters=self.recv_rank_counter_nd)
        if self._expert_id_kind_global is not None:
            self.dispatch_layout_info._lowpp.recv_topk_idx_kind = self._expert_id_kind_global

    def get_stream(self) -> int:
        """Current CUDA stream as a raw int handle (accepted by ``nccl.ep`` APIs)."""
        return torch.cuda.current_stream().cuda_stream

    def _clear_buffers(self) -> None:
        """Drop descriptors and storage, including partially initialized buffers."""
        self.output_tokens_nd = self.output_tokens_buf = None
        self.recv_topk_idx_nd = self.recv_topk_idx_buf = None
        self.recv_topk_weights_nd = self.recv_topk_weights_buf = None
        self.recv_rank_counter_nd = self.recv_rank_counter_buf = None
        self.scales_nd = self.scales_buf = None
        self.dispatch_outputs = self.dispatch_layout_info = None

    def _abort_initialization(self) -> None:
        """Unwind a rank-local failure without waiting for peers in group destruction."""
        if self._timeout_proxy is not None:
            try:
                unregister_moe_comm_timeout_proxy(self._timeout_proxy)
            except Exception as exc:
                logger.warning(f"NCCL EP timeout proxy unregister failed: {exc!r}")
        self._timeout_proxy = None
        _abort_ep_nccl_comm(self.comm, self._ep_mpi_comm)
        if self.ep_group is not None:
            # Group.destroy() performs a barrier and cannot follow a rank-local failure.
            logger.warning(
                "Abandoning the partially initialized native NCCL EP group until worker exit."
            )
        self.ep_group = self.comm = self._ep_mpi_comm = None
        self._clear_buffers()

    def destroy(self) -> None:
        """Release EP group, NCCL comm, and MPI sub-comm collectively on all EP ranks.

        Avoids relying on Python GC ordering between the group, the comm it
        was built from, and the MPI sub-comm seeding it: the group must go
        first (uses the comm), then ``finalize`` + ``destroy`` on the comm
        (the recommended nccl4py pattern), then ``Free`` on the MPI comm.
        """
        if self.ep_group is not None:
            if self._timeout_proxy is not None:
                unregister_moe_comm_timeout_proxy(self._timeout_proxy)
            try:
                self.ep_group.destroy()
            except Exception as e:
                # Native cleanup failures must not prevent communicator release.
                logger.warning(f"NCCL EP group destroy error: {e}")
            self.ep_group = self._timeout_proxy = None

        self._clear_buffers()

        _release_ep_nccl_comm(self.comm, self._ep_mpi_comm)
        self.comm = self._ep_mpi_comm = None


def get_nccl_ep_context(
    mapping: Mapping,
    num_experts: int,
    max_tokens_per_rank: int,
    hidden_size: int,
    max_top_k: int,
    use_internal_fp8_dispatch: bool = False,
    layout: Optional[int] = None,
    external_fp8: bool = False,
    external_nvfp4: bool = False,
) -> NcclEpContext:
    """Get or create a singleton :class:`NcclEpContext` for the given configuration."""
    from nccl.ep import Layout

    if layout is None:
        layout = Layout.RANK_MAJOR
    key = (
        _ep_comm_key(mapping),
        mapping.moe_ep_size,
        mapping.moe_ep_rank,
        max_tokens_per_rank,
        num_experts,
        hidden_size,
        max_top_k,
        use_internal_fp8_dispatch,
        external_fp8,
        external_nvfp4,
        int(layout),
    )
    if key not in _ep_group_cache:
        _ep_group_cache[key] = NcclEpContext(
            mapping,
            num_experts,
            max_tokens_per_rank,
            hidden_size,
            max_top_k,
            use_internal_fp8_dispatch,
            layout,
            external_fp8,
            external_nvfp4,
        )
    _ep_group_refcounts[key] = _ep_group_refcounts.get(key, 0) + 1
    return _ep_group_cache[key]


def release_nccl_ep_context(ctx: Optional[NcclEpContext]) -> None:
    """Release one reference to a cached :class:`NcclEpContext`."""
    if ctx is None:
        return

    key = next((key for key, cached_ctx in _ep_group_cache.items() if cached_ctx is ctx), None)
    if key is None:
        return

    refcount = _ep_group_refcounts.get(key, 0) - 1
    if refcount > 0:
        _ep_group_refcounts[key] = refcount
        return

    _ep_group_refcounts.pop(key, None)
    cached_ctx = _ep_group_cache.pop(key)
    try:
        cached_ctx.destroy()
    except _NCCL_RUNTIME_ERRORS as e:
        logger.warning(f"Error destroying NCCL EP context: {e}")


def destroy_all_nccl_ep_contexts() -> None:
    """Destroy all cached NCCL EP contexts (call at process teardown)."""
    for ctx in list(_ep_group_cache.values()):
        try:
            ctx.destroy()
        except _NCCL_RUNTIME_ERRORS as e:
            logger.warning(f"Error destroying NCCL EP context: {e}")
    _ep_group_cache.clear()
    _ep_group_refcounts.clear()
    for state in _ep_comm_cache.values():
        _release_ep_nccl_comm(state.comm, state.mpi)
    _ep_comm_cache.clear()
    _ep_nvlink_p2p_cache.clear()
