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
"""EP=2 / TP=2 zero-copy fused Engram lookup + NVLink-5 P2P exchange.

Provides SM103 256-bit NVLink-5 P2P primitives with decoupled producer/consumer
epochs and 2-slot consumer-release back-pressure:

1. ``ep2_engram_direct_lookup_launch`` / ``ep2_engram_direct_wait`` /
   ``ep2_engram_direct_release``: fuses Grace C2C UVA Engram lookup with direct
   NVLink-5 peer writes, eliminating intermediate ``alltoallv_tokens`` NCCL hops.
2. ``ep2_allgather_dim0_p2p``: lock-free 256-bit ILP-4 EP=2 AllGather / 1-way
   SendRecv replacement for Engram hash gathering.

Default-ON on SM103 clusters with verified NVLink P2P capability. Set
``TRTLLM_ENGRAM_EP2_P2P=0`` on every rank to fall back to standard NCCL.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.engram.lookup import packed_row_bytes
from tensorrt_llm._torch.modules.engram import functional as _engram_functional
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from .peer_buffers import PeerBuffers

_EP2_P2P_ENV = "TRTLLM_ENGRAM_EP2_P2P"
_DEFAULT_DIRECT_MIN_TOKENS = 2048
_DEFAULT_DIRECT_MAX_TOKENS = 32768
_DEFAULT_DIRECT_CTAS = 48
_DEFAULT_PUSH_CTAS = 128
_DEFAULT_SPIN_NS = 16

_CHAN_CACHE: dict[tuple, Optional["Ep2CtxP2pChannel"]] = {}
_LOCAL_HW_CACHE: dict[tuple, bool] = {}
_QUARANTINED_CHANNELS: list["Ep2CtxP2pChannel"] = []
_TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_ENV_VALUES = frozenset({"0", "false", "no", "off"})


def is_ep2_p2p_enabled() -> bool:
    """Whether EP=2 NVLink-5 P2P communication is enabled (default True)."""
    raw = os.environ.get(_EP2_P2P_ENV)
    if raw is None:
        return True
    normalized = raw.strip().lower()
    if normalized in _TRUE_ENV_VALUES:
        return True
    if normalized in _FALSE_ENV_VALUES:
        return False
    raise ValueError(
        f"Invalid {_EP2_P2P_ENV}={raw!r}; expected one of 1/true/yes/on or 0/false/no/off."
    )


def _tp_group(mapping: Mapping) -> list[int]:
    return list(getattr(mapping, "tp_group"))


def _local_nvlink_p2p_capable(mapping: Mapping) -> bool:
    """Probe local GPU-to-peer NVLink / P2P (or MNNVL) capability for a TP=2 group."""
    if mapping.tp_size != 2:
        return False
    if mapping.is_multi_node():
        try:
            return PeerBuffers._group_transport(mapping) is not None
        except RuntimeError as exc:
            logger.warning(
                f"EP=2 multi-node peer transport probe failed on rank {mapping.rank}: {exc}"
            )
            return False

    from tensorrt_llm._ipc_utils import can_access_peer, cudart

    try:
        if not can_access_peer(mapping):
            return False
    except RuntimeError as exc:
        logger.warning(f"EP=2 peer access probe failed on device {mapping.local_rank}: {exc}")
        return False

    src_dev = mapping.local_rank
    peer_global_rank = _tp_group(mapping)[1 - mapping.tp_rank]
    dst_dev = mapping.get_local_rank(peer_global_rank)
    if src_dev == dst_dev:
        return False
    try:
        err_access, access_ok = cudart.cudaDeviceGetP2PAttribute(
            cudart.cudaDeviceP2PAttr.cudaDevP2PAttrAccessSupported, src_dev, dst_dev
        )
        err_atomic, atomic_ok = cudart.cudaDeviceGetP2PAttribute(
            cudart.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, src_dev, dst_dev
        )
    except Exception as exc:
        logger.warning(f"EP=2 NVLink P2P attribute probe failed on device {src_dev}: {exc}")
        return False
    if (
        err_access != cudart.cudaError_t.cudaSuccess
        or err_atomic != cudart.cudaError_t.cudaSuccess
        or not access_ok
        or not atomic_ok
    ):
        logger.info(
            f"EP=2 NVLink P2P unavailable between devices {src_dev} and {dst_dev} "
            f"(access={access_ok}, native_atomic={atomic_ok}); falling back to NCCL"
        )
        return False
    return True


def probe_ep2_p2p_capability(mapping: Optional[Mapping]) -> bool:
    """Collectively probe EP=2 NVLink-5 P2P capability and assert cross-rank config consistency.

    Must be called collectively by both ranks of ``mapping``'s TP=2 group. Always executes the
    cross-rank ``tp_allgather`` so a reloaded engine on reused MPI workers never misses a config
    change on a peer rank. Raises ``ValueError`` if any rank sets an invalid ``TRTLLM_ENGRAM_EP2_P2P``
    value, or ``RuntimeError`` if ranks disagree on ``TRTLLM_ENGRAM_EP2_P2P``. Falls back identically
    to NCCL on all ranks when SM103 kernels or NVLink P2P are unavailable.
    """
    if mapping is None or int(mapping.tp_size) != 2:
        return False
    config_err: Optional[str] = None
    enabled = False
    try:
        enabled = is_ep2_p2p_enabled()
    except ValueError as exc:
        config_err = str(exc)

    tp_group = _tp_group(mapping)
    tp_group_key = tuple(tp_group)
    sm103_ok = (
        _engram_functional.engram_sm103_supported() if (config_err is None and enabled) else False
    )
    if config_err is None and enabled and sm103_ok:
        src_dev = mapping.local_rank
        peer_global_rank = tp_group[1 - mapping.tp_rank]
        dst_dev = mapping.get_local_rank(peer_global_rank)
        hw_key = (src_dev, dst_dev, bool(mapping.is_multi_node()))
        hw_ok = _LOCAL_HW_CACHE.get(hw_key)
        if hw_ok is None:
            hw_ok = _local_nvlink_p2p_capable(mapping)
            _LOCAL_HW_CACHE[hw_key] = hw_ok
    else:
        hw_ok = False

    from .communicator import Distributed

    dist = Distributed.get(mapping)
    rank_states = dist.tp_allgather((enabled, sm103_ok, hw_ok, config_err))

    bad_configs = [state[3] for state in rank_states if state[3] is not None]
    if bad_configs:
        raise ValueError(bad_configs[0])

    enabled_flags = {state[0] for state in rank_states}
    if len(enabled_flags) != 1:
        raise RuntimeError(
            f"Inconsistent {_EP2_P2P_ENV} configuration across EP=2 ranks "
            f"(tp_group={tp_group}, enabled_per_rank={[s[0] for s in rank_states]}). "
            f"All ranks must agree on {_EP2_P2P_ENV} to avoid P2P/NCCL deadlock."
        )

    if not enabled:
        logger.info_once(
            f"EP=2 Engram NVLink-5 P2P disabled via {_EP2_P2P_ENV}=0; using standard NCCL.",
            key=("ep2_p2p_disabled", tp_group_key),
        )
        return False

    all_sm103 = all(state[1] for state in rank_states)
    all_hw = all(state[2] for state in rank_states)
    capable = all_sm103 and all_hw
    if not capable:
        logger.warning_once(
            f"EP=2 Engram NVLink-5 P2P unavailable across TP=2 group {tp_group} "
            f"(sm103={[s[1] for s in rank_states]}, nvlink_p2p={[s[2] for s in rank_states]}); "
            "falling back cleanly to standard NCCL.",
            key=("ep2_p2p_fallback", tp_group_key),
        )
    else:
        logger.info_once(
            f"EP=2 Engram NVLink-5 P2P verified and enabled for TP=2 group {tp_group}.",
            key=("ep2_p2p_enabled", tp_group_key),
        )
    return capable


def _cuda_view(
    ptr: int, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    class _CudaArrayWrapper:
        def __init__(self, data_ptr: int, arr_shape: tuple[int, ...], typestr: str):
            self.__cuda_array_interface__ = {
                "data": (data_ptr, False),
                "shape": arr_shape,
                "typestr": typestr,
                "version": 3,
            }

    typestr_map = {
        torch.uint8: "|u1",
        torch.int8: "|i1",
        torch.int32: "<i4",
        torch.int64: "<i8",
        torch.float32: "<f4",
    }
    return torch.as_tensor(_CudaArrayWrapper(ptr, shape, typestr_map[dtype]), device=device)


class Ep2CtxP2pChannel:
    """Persistent 2-slot symmetric NVLink-5 P2P channel for EP=2 / TP=2."""

    def __init__(self, buffers: PeerBuffers, rank: int, slot_bytes: int, name: str) -> None:
        self.buffers = buffers
        self.rank = int(rank)
        self.peer = 1 - self.rank
        self.slot_bytes = int(slot_bytes)
        self.local_ptr = int(buffers.local_ptr)
        self.peer_ptr = int(buffers.peer_ptrs[self.peer])
        self.name = name
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.state = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.host_epoch = 0
        self.wait_host_epoch = 0
        self.rel_host_epoch = 0
        self.poisoned = False
        self.push_ctas = _DEFAULT_PUSH_CTAS
        self.spin_ns = _DEFAULT_SPIN_NS
        self.use_pdl = get_env_enable_pdl()
        self._slot_views: tuple[torch.Tensor, torch.Tensor] = (
            _cuda_view(self.local_ptr, (self.slot_bytes,), torch.uint8, self.device),
            _cuda_view(
                self.local_ptr + self.slot_bytes, (self.slot_bytes,), torch.uint8, self.device
            ),
        )


@dataclass(frozen=True, slots=True)
class Ep2EngramDirectHandle:
    """Immutable handle for a staged EP=2 direct-P2P Engram lookup.

    Derives the 2-slot ring index from ``epoch & 1`` so staging, wait, release,
    and abort retirement share a single valid-handle representation.
    """

    channel: Ep2CtxP2pChannel
    my_tokens: int
    row_bytes: int
    epoch: int

    @property
    def slot(self) -> int:
        return self.epoch & 1


def get_ep2_ctx_channel(
    mapping: Optional[Mapping],
    name: str,
    slot_bytes: int,
    *,
    channel_store: Optional[dict[tuple, Optional[Ep2CtxP2pChannel]]] = None,
    capability_verified: Optional[bool] = None,
) -> Optional[Ep2CtxP2pChannel]:
    """Return or lazily create a symmetric 2-slot NVLink-5 P2P channel for ``mapping``."""
    if mapping is None or int(mapping.tp_size) != 2:
        return None
    slot_aligned = ((int(slot_bytes) + 255) // 256) * 256
    key = (name, tuple(_tp_group(mapping)), int(mapping.tp_rank), slot_aligned)
    store = _CHAN_CACHE if channel_store is None else channel_store
    if key in store:
        return store[key]
    if capability_verified is False:
        return None
    if capability_verified is None and not probe_ep2_p2p_capability(mapping):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    total_bytes = 2 * slot_aligned + 256
    buffers = PeerBuffers.create(mapping, total_bytes)
    if buffers is None:
        store[key] = None
        return None
    channel: Optional[Ep2CtxP2pChannel] = None
    local_ok = False
    try:
        channel = Ep2CtxP2pChannel(buffers, int(mapping.tp_rank), slot_aligned, name)
        local_ok = True
    except Exception as exc:
        logger.warning(
            f"EP=2 P2P channel '{name}' local initialization failed on rank {mapping.tp_rank}: "
            f"{exc}; falling back to NCCL across both ranks."
        )
    from .communicator import Distributed

    dist = Distributed.get(mapping)
    rank_ok = dist.tp_allgather(local_ok)
    if not all(rank_ok) or channel is None:
        # Both ranks agree to abort channel publication and fall back to NCCL cleanly.
        channel = None
        buffers = None
        store[key] = None
        return None
    store[key] = channel
    logger.info_once(
        f"Created EP=2 NVLink-5 channel '{name}' (rank={channel.rank}, "
        f"2x{slot_aligned / 1048576:.1f} MiB, transport={buffers.transport.value})",
        key=("ep2_p2p_chan", name, channel.rank),
    )
    return channel


def prepare_ep2_engram_direct_channel(
    table: object,
    group_num_tokens: tuple[int, ...],
    mapping: Optional[Mapping],
    *,
    min_tokens: int = _DEFAULT_DIRECT_MIN_TOKENS,
    max_tokens: int = _DEFAULT_DIRECT_MAX_TOKENS,
    channel_store: Optional[dict[tuple, Optional[Ep2CtxP2pChannel]]] = None,
    capability_verified: Optional[bool] = None,
) -> Optional[Ep2CtxP2pChannel]:
    """Validate eligibility and return/lazily allocate the direct-lookup channel on the caller stream.

    Must be invoked on the main caller stream before switching to the Engram side stream so that
    lazy ``PeerBuffers.create`` (``cudaMalloc`` + ``cudaMemset`` + MPI ``tp_allgather``) never runs
    inside a side-stream context.
    """
    if (
        mapping is None
        or int(mapping.tp_size) != 2
        or len(group_num_tokens) != 2
        or int(getattr(table, "embedding_dim", 0)) != 256
        or int(getattr(table, "block_size", 0)) != 32
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    r0, r1 = int(group_num_tokens[0]), int(group_num_tokens[1])
    total_tokens = r0 + r1
    max_rank_tokens = max(r0, r1)
    if total_tokens <= 0 or max_rank_tokens <= min_tokens or max_rank_tokens > max_tokens:
        return None
    local_heads = int(getattr(table, "num_local_heads"))
    row_bytes = packed_row_bytes(
        local_heads, int(getattr(table, "embedding_dim")), int(getattr(table, "block_size"))
    )
    slot_bytes = 2 * max_tokens * row_bytes
    return get_ep2_ctx_channel(
        mapping,
        "engram_direct_packed",
        slot_bytes,
        channel_store=channel_store,
        capability_verified=capability_verified,
    )


def ep2_engram_direct_lookup_launch(
    table: object,
    hash_indices: torch.Tensor,
    group_num_tokens: tuple[int, ...],
    mapping: Optional[Mapping],
    max_ctas: Optional[int],
    *,
    min_tokens: int = _DEFAULT_DIRECT_MIN_TOKENS,
    max_tokens: int = _DEFAULT_DIRECT_MAX_TOKENS,
    channel: Optional[Ep2CtxP2pChannel] = None,
    channel_store: Optional[dict[tuple, Optional[Ep2CtxP2pChannel]]] = None,
    capability_verified: Optional[bool] = None,
) -> Optional[Ep2EngramDirectHandle]:
    """Launch fused Engram packed lookup + direct EP=2 NVLink-5 peer write on the current stream.

    Returns an immutable :class:`Ep2EngramDirectHandle` on success, or ``None`` to
    fall back cleanly to the standard packed lookup + NCCL ``alltoallv_tokens`` path.
    """
    if channel is None:
        channel = prepare_ep2_engram_direct_channel(
            table,
            group_num_tokens,
            mapping,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            channel_store=channel_store,
            capability_verified=capability_verified,
        )
    if channel is None or mapping is None:
        return None
    if channel.poisoned:
        raise RuntimeError(
            f"EP=2 direct P2P channel '{channel.name}' (rank={channel.rank}) is unusable after a "
            "prior indeterminate CUDA wait/release failure."
        )
    r0, r1 = int(group_num_tokens[0]), int(group_num_tokens[1])
    total_tokens = r0 + r1
    local_heads = int(table.num_local_heads)
    row_bytes = packed_row_bytes(local_heads, int(table.embedding_dim), int(table.block_size))

    weight, scale = table.storage()
    rank = int(mapping.tp_rank)
    my_tokens = r0 if rank == 0 else r1
    ctas = _DEFAULT_DIRECT_CTAS if max_ctas is None else min(_DEFAULT_DIRECT_CTAS, int(max_ctas))

    next_epoch = (channel.host_epoch + 1) & 0xFFFFFFFF
    torch.ops.trtllm.ep2_engram_lookup_direct_p2p(
        weight.view(torch.uint8),
        scale.view(torch.uint8),
        hash_indices,
        table.offsets,
        channel.local_ptr,
        channel.peer_ptr,
        channel.slot_bytes,
        channel.state,
        total_tokens,
        r0,
        rank,
        int(hash_indices.shape[1]),
        int(table.head_start),
        local_heads,
        row_bytes,
        ctas,
        channel.spin_ns,
        bool(getattr(table, "mxfp4", False)),
    )
    channel.host_epoch = next_epoch
    return Ep2EngramDirectHandle(
        channel=channel,
        my_tokens=my_tokens,
        row_bytes=row_bytes,
        epoch=next_epoch,
    )


def ep2_engram_direct_wait(
    info: Ep2EngramDirectHandle,
    device: torch.device,
    *,
    auto_ack: bool = False,
) -> torch.Tensor:
    """Wait on the current stream for peer's direct lookup completion and return ``[2, my_T, row_bytes]``.

    Raises ``RuntimeError`` (and traps in device code as defense in depth) if the launch epoch
    does not match the next expected consumer wait epoch (e.g., an earlier staged lookup was
    dropped before consumption), preventing stale-slot reads.
    """
    channel = info.channel
    slot = info.slot
    my_tokens = info.my_tokens
    row_bytes = info.row_bytes
    expected_epoch = info.epoch
    if channel.poisoned:
        raise RuntimeError(
            f"EP=2 direct P2P channel '{channel.name}' (rank={channel.rank}) is unusable after a "
            "prior indeterminate CUDA wait/release failure."
        )
    next_wait_epoch = (channel.wait_host_epoch + 1) & 0xFFFFFFFF
    if expected_epoch != next_wait_epoch:
        raise RuntimeError(
            f"EP=2 direct P2P epoch mismatch on channel '{channel.name}' (rank={channel.rank}): "
            f"expected wait epoch {next_wait_epoch}, got staged launch epoch {expected_epoch}. "
            "An earlier staged lookup was dropped before consumption; aborting to avoid reading stale rows."
        )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        torch.ops.trtllm.ep2_p2p_wait(
            channel.local_ptr,
            channel.peer_ptr,
            channel.slot_bytes,
            channel.spin_ns,
            auto_ack,
            dev_idx,
            expected_epoch,
        )
    except Exception:
        channel.poisoned = True
        raise
    channel.wait_host_epoch = next_wait_epoch
    if auto_ack:
        channel.rel_host_epoch = next_wait_epoch
    if my_tokens == 0:
        return torch.empty((2, 0, row_bytes), dtype=torch.uint8, device=device)
    return channel._slot_views[slot][: 2 * my_tokens * row_bytes].view(2, my_tokens, row_bytes)


def ep2_engram_direct_release(
    info: Ep2EngramDirectHandle,
    device: torch.device,
) -> None:
    """Release a consumed direct-P2P slot on the current stream after ``kv_proj`` reads it."""
    channel = info.channel
    expected_epoch = info.epoch
    if channel.poisoned:
        raise RuntimeError(
            f"EP=2 direct P2P channel '{channel.name}' (rank={channel.rank}) is unusable after a "
            "prior indeterminate CUDA wait/release failure."
        )
    next_rel_epoch = (channel.rel_host_epoch + 1) & 0xFFFFFFFF
    if expected_epoch != next_rel_epoch:
        raise RuntimeError(
            f"EP=2 direct P2P release epoch mismatch on channel '{channel.name}' (rank={channel.rank}): "
            f"expected release epoch {next_rel_epoch}, got {expected_epoch}."
        )
    # Commit rel_host_epoch before submitting the native release so an ambiguous post-launch
    # CUDA error cannot cause an exception handler to enqueue a duplicate release.
    channel.rel_host_epoch = next_rel_epoch
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        torch.ops.trtllm.ep2_p2p_release(
            channel.local_ptr,
            channel.peer_ptr,
            channel.slot_bytes,
            dev_idx,
            expected_epoch,
        )
    except Exception:
        channel.poisoned = True
        raise


def ep2_engram_direct_retire(
    info: Ep2EngramDirectHandle,
    device: torch.device,
) -> None:
    """Retire an unconsumed or partially consumed direct-P2P handle on an aborted forward so host
    and device epoch/credit counters remain synchronized for subsequent forwards."""
    channel = info.channel
    expected_epoch = info.epoch
    if channel.poisoned:
        return
    if expected_epoch == ((channel.wait_host_epoch + 1) & 0xFFFFFFFF):
        ep2_engram_direct_wait(info, device, auto_ack=True)
    elif expected_epoch == ((channel.rel_host_epoch + 1) & 0xFFFFFFFF):
        ep2_engram_direct_release(info, device)


def ep2_allgather_dim0_p2p(
    tensor: torch.Tensor,
    mapping: Optional[Mapping],
    sizes: list[int],
    name: str,
    max_slot_bytes: int,
    min_total_bytes: int = 0,
    *,
    channel_store: Optional[dict[tuple, Optional[Ep2CtxP2pChannel]]] = None,
    capability_verified: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """100% bitwise-exact EP=2 NVLink-5 P2P replacement for dim=0 AllGather."""
    if (
        mapping is None
        or int(mapping.tp_size) != 2
        or len(sizes) != 2
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    r0, r1 = int(sizes[0]), int(sizes[1])
    total_rows = r0 + r1
    if total_rows == 0:
        return None
    tail_shape = tuple(int(s) for s in tensor.shape[1:])
    row_bytes = int(math.prod(tail_shape)) * tensor.element_size()
    if row_bytes <= 0:
        return None
    rank = int(mapping.tp_rank)
    peer = 1 - rank
    my_rows, peer_rows = int(sizes[rank]), int(sizes[peer])
    my_bytes = my_rows * row_bytes
    peer_bytes = peer_rows * row_bytes
    if (my_bytes + peer_bytes) <= min_total_bytes:
        return None
    if my_bytes > max_slot_bytes or peer_bytes > max_slot_bytes:
        return None
    channel = get_ep2_ctx_channel(
        mapping,
        name,
        max_slot_bytes,
        channel_store=channel_store,
        capability_verified=capability_verified,
    )
    if channel is None:
        return None
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()

    next_epoch = (channel.host_epoch + 1) & 0xFFFFFFFF

    # 1-way fast paths: sender avoids local copy; receiver unpacks into an owned tensor
    # so the symmetric P2P slot is released strictly after the unpack finishes.
    if peer_bytes == 0:
        torch.ops.trtllm.ep2_p2p_exchange_v256(
            int(tensor.data_ptr()),
            my_bytes,
            0,
            0,
            0,
            0,
            0,
            channel.local_ptr,
            channel.peer_ptr,
            channel.slot_bytes,
            channel.state,
            channel.push_ctas,
            channel.spin_ns,
            channel.use_pdl,
        )
        channel.host_epoch = next_epoch
        return tensor

    out = torch.empty((total_rows,) + tail_shape, dtype=tensor.dtype, device=tensor.device)
    if my_bytes == 0:
        torch.ops.trtllm.ep2_p2p_exchange_v256(
            0,
            0,
            0,
            0,
            0,
            int(out.data_ptr()),
            peer_bytes,
            channel.local_ptr,
            channel.peer_ptr,
            channel.slot_bytes,
            channel.state,
            channel.push_ctas,
            channel.spin_ns,
            channel.use_pdl,
        )
        channel.host_epoch = next_epoch
        return out

    my_off = 0 if rank == 0 else r0 * row_bytes
    peer_off = r0 * row_bytes if rank == 0 else 0
    torch.ops.trtllm.ep2_p2p_exchange_v256(
        int(tensor.data_ptr()),
        my_bytes,
        int(tensor.data_ptr()),
        int(out.data_ptr()) + my_off,
        my_bytes,
        int(out.data_ptr()) + peer_off,
        peer_bytes,
        channel.local_ptr,
        channel.peer_ptr,
        channel.slot_bytes,
        channel.state,
        channel.push_ctas,
        channel.spin_ns,
        channel.use_pdl,
    )
    channel.host_epoch = next_epoch
    return out


def release_ep2_p2p_channels(channel_store: dict[tuple, Optional[Ep2CtxP2pChannel]]) -> None:
    """Release an engine's owned EP=2 P2P channels, quarantining any poisoned channels."""
    if not channel_store:
        return
    devices_to_sync: set[torch.device] = set()
    for ch in channel_store.values():
        if ch is None:
            continue
        if ch.poisoned:
            _QUARANTINED_CHANNELS.append(ch)
        else:
            devices_to_sync.add(ch.device)
    if torch.cuda.is_available():
        for dev in devices_to_sync:
            with torch.cuda.device(dev):
                torch.cuda.synchronize()
    channel_store.clear()


def reset_ep2_p2p_state() -> None:
    """Drain device work and clear cached EP=2 P2P channels and local hardware probe results."""
    release_ep2_p2p_channels(_CHAN_CACHE)
    _LOCAL_HW_CACHE.clear()


__all__ = [
    "Ep2CtxP2pChannel",
    "Ep2EngramDirectHandle",
    "ep2_allgather_dim0_p2p",
    "ep2_engram_direct_lookup_launch",
    "ep2_engram_direct_release",
    "ep2_engram_direct_retire",
    "ep2_engram_direct_wait",
    "get_ep2_ctx_channel",
    "is_ep2_p2p_enabled",
    "prepare_ep2_engram_direct_channel",
    "probe_ep2_p2p_capability",
    "release_ep2_p2p_channels",
    "reset_ep2_p2p_state",
]
