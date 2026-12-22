# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time storage and launchers for ordered TP8 and TP16 residual joins."""

from collections.abc import Callable
from collections.abc import Mapping as ReadOnlyMapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from tensorrt_llm._torch.distributed.ops import (
    _get_mnnvl_workspace_comm,
    _make_mnnvl_mcast_buffer,
    _mnnvl_workspace_all_succeeded,
    use_mnnvl_fabric_handle,
)
from tensorrt_llm.mapping import Mapping

from .collective_residual import (
    CTAS,
    HIDDEN,
    KIND_ATTN,
    KIND_MOE,
    STATE_STRIDE,
    THREADS,
    ErgoCollectiveResidualKernel,
)
from .routed_experts import SUPPORTED_N_TILES, max_tiles_for

MAX_JOIN_TOKENS = 36
_FOLD_LIMIT = 27
_ONE_SHOT_MESSAGE_ROWS = 9
_VB = THREADS * 16


@dataclass(frozen=True)
class _Arena:
    kind: int
    two_shot: bool
    tokens: int
    scatter: int
    region: int
    offset: int
    control_offset: int

    @property
    def bytes(self) -> int:
        return 3 * self.region

    @property
    def control_bytes(self) -> int:
        return self.tokens * CTAS * STATE_STRIDE


def _arenas(ranks: int) -> tuple[_Arena, ...]:
    result = []
    data = control = 0
    for kind, segments in ((KIND_ATTN, 1), (KIND_MOE, 2)):
        # TP16 partitions a CTA between two owners even on single-token steps.
        for two in (True,) if ranks == 16 else (False, True):
            tokens = MAX_JOIN_TOKENS if two else _ONE_SHOT_MESSAGE_ROWS // segments
            scatter = tokens * ranks * segments * _VB if two else 0
            region = scatter + tokens * CTAS * (1 if two else ranks) * segments * _VB
            region = ((region + 4095) // 4096) * 4096
            arena = _Arena(kind, two, tokens, scatter, region, data, control)
            result.append(arena)
            data += arena.bytes
            control += arena.control_bytes
    return tuple(result)


@dataclass(frozen=True)
class _Addresses:
    own: int
    multicast: int
    control: int
    peer_table: torch.Tensor
    max_tokens: int


@dataclass(frozen=True)
class CollectiveResidualPlan:
    """One rank's model-owned multicast arena. Its callers must order all uses on the GPU."""

    max_tokens: ClassVar[int] = MAX_JOIN_TOKENS
    fold_limit: ClassVar[int] = _FOLD_LIMIT
    rank: int
    ranks: int
    eps: float
    local_offset: int
    local_experts: int
    data_bytes: int
    control_bytes: int
    # Owning references keep mappings and device pointer tables alive as long as captured graphs use them.
    storage: tuple
    debug: torch.Tensor
    routed_counters: torch.Tensor | None
    addresses: ReadOnlyMapping[tuple[int, bool], _Addresses]
    launchers: ReadOnlyMapping[tuple[int, bool, bool, bool, bool], Callable]

    @classmethod
    def build(
        cls,
        mapping: Mapping,
        eps: float,
        offset: int,
        local_experts: int,
        *,
        check_sums: bool = False,
        enable_pdl: bool = False,
        comm=None,
    ) -> "CollectiveResidualPlan":
        if comm is None:
            comm = _get_mnnvl_workspace_comm(mapping)
        rank = mapping.tp_rank
        ranks = mapping.tp_size
        local_count = 256 // ranks
        owner = _mnnvl_workspace_all_succeeded(
            comm, local_experts == local_count and offset == rank * local_count
        )
        replicas = _mnnvl_workspace_all_succeeded(
            comm, local_experts == 2 * local_count and offset == 0
        )
        valid = (
            ranks == mapping.world_size == mapping.moe_ep_size
            and ranks in (8, 16)
            and mapping.gpus_per_node == 4
            and not torch.cuda.is_current_stream_capturing()
            and torch.cuda.get_device_capability() == (10, 3)
            and eps > 0.0
        )
        if not _mnnvl_workspace_all_succeeded(comm, valid) or not (owner or replicas):
            raise ValueError(
                "collective joins require SM103 TEP8 or TEP16 and uniform owner or replica windows"
            )
        arenas = _arenas(ranks)
        data = sum(a.bytes for a in arenas)
        control = sum(a.control_bytes for a in arenas)
        dev = torch.device("cuda", torch.cuda.current_device())
        failure = None
        try:
            handle = _make_mnnvl_mcast_buffer(comm, data, mapping, use_mnnvl_fabric_handle(mapping))
            local = handle.get_uc_buffer(rank, (data // 4,), torch.float32, 0)
            multicast = handle.get_mc_buffer((data // 4,), torch.float32, 0)
            peers = tuple(handle.get_uc_buffer(i, (1,), torch.float32, 0) for i in range(ranks))
            with torch.inference_mode():
                local.fill_(-0.0)
                ctl = torch.zeros(control // 4, device=dev, dtype=torch.int32)
                debug = torch.zeros(8, device=dev, dtype=torch.int32)
                routed_counters = None
                if replicas and ranks == 16:
                    # The smallest tile bounds the scratch for every ordered use of this plan.
                    tiles = max_tiles_for(MAX_JOIN_TOKENS, local_experts, min(SUPPORTED_N_TILES))
                    routed_counters = torch.zeros((2, tiles), device=dev, dtype=torch.int32)
                addresses = {
                    (a.kind, a.two_shot): _Addresses(
                        local.data_ptr() + a.offset,
                        multicast.data_ptr() + a.offset,
                        ctl.data_ptr() + a.control_offset,
                        torch.tensor(
                            [p.data_ptr() + a.offset for p in peers], dtype=torch.int64, device=dev
                        ),
                        a.tokens,
                    )
                    for a in arenas
                }
            torch.cuda.synchronize(dev)
            launchers = {}
            stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
            signature = [Int64(1 << 20)] * 23 + [
                Int32(rank),
                Int32(1),
                Int32(HIDDEN),
                Int32(CTAS),
                stream,
            ]
            for a in arenas:
                if a.kind == KIND_ATTN:
                    modes = ((False, False), (False, True))
                else:
                    modes = ((True, False), (False, False)) if a.two_shot else ((True, False),)
                for fold, quant in modes:
                    for sums in (False, True) if check_sums else (False,):
                        kernel = ErgoCollectiveResidualKernel(
                            a.kind,
                            a.two_shot,
                            fold,
                            quant,
                            float(eps),
                            a.region,
                            a.scatter,
                            offset,
                            local_experts,
                            ranks,
                            sum_out=sums,
                            enable_pdl=enable_pdl,
                        )
                        launchers[a.kind, a.two_shot, fold, quant, sums] = cute.compile(
                            kernel, *signature
                        )
        except (
            Exception
        ) as exc:  # All ranks must make the same decision before entering the first exchange.
            failure = exc
        if not _mnnvl_workspace_all_succeeded(comm, failure is None):
            raise RuntimeError(
                "collective residual preparation failed on at least one rank"
            ) from failure
        return cls(
            rank,
            ranks,
            float(eps),
            offset,
            local_experts,
            data,
            control,
            (handle, local, multicast, peers, ctl),
            debug,
            routed_counters,
            MappingProxyType(addresses),
            MappingProxyType(launchers),
        )

    def _route(self, kind: int, tokens: int) -> bool:
        if not 0 < tokens <= MAX_JOIN_TOKENS:
            raise ValueError("collective residual workspace covers 1 through 36 tokens")
        return self.ranks == 16 or tokens * (1 if kind == KIND_ATTN else 2) > _ONE_SHOT_MESSAGE_ROWS

    def attn(
        self,
        partial,
        residual,
        norm,
        branch,
        residual_coeff,
        next_weight,
        *,
        quant=False,
        sum_out=None,
    ):
        return self._launch(
            KIND_ATTN,
            partial,
            None,
            residual,
            norm,
            branch,
            residual_coeff,
            next_weight,
            None,
            None,
            quant,
            sum_out,
        )

    def moe(
        self,
        routed,
        shared,
        shared_norm,
        residual,
        norm,
        branch,
        residual_coeff,
        next_weight,
        *,
        fold=None,
        sum_out=None,
    ):
        if (fold is None) != (routed is not None) or (fold is not None) != (
            0 < residual.shape[0] <= _FOLD_LIMIT
        ):
            raise ValueError(
                "MoE join needs expert rows up to 27 tokens and a routed partial above that"
            )
        return self._launch(
            KIND_MOE,
            routed,
            shared,
            residual,
            norm,
            branch,
            residual_coeff,
            next_weight,
            shared_norm,
            fold,
            False,
            sum_out,
        )

    def _launch(
        self,
        kind,
        x,
        shared,
        res,
        norm,
        branch,
        residual_coeff,
        next_weight,
        shared_norm,
        fold,
        quant,
        sums,
    ):
        tokens = res.shape[0]
        two = self._route(kind, tokens)
        arena = self.addresses[kind, two]
        if tokens > arena.max_tokens:
            raise ValueError("join exceeds its selected multicast arena")
        fn = self.launchers[kind, two, fold is not None, quant, sums is not None]
        out = torch.empty_like(res)
        nxt = torch.empty((tokens, HIDDEN), device=res.device, dtype=torch.bfloat16)
        data = torch.empty_like(nxt, dtype=torch.float8_e4m3fn) if quant else None
        scales = (
            torch.empty(tokens * HIDDEN // 32, device=res.device, dtype=torch.uint8)
            if quant
            else None
        )
        rows, indices, ids, weights, expert_norm = fold if fold is not None else (None,) * 5
        dummy = self.debug.data_ptr()
        args = tuple(
            Int64(t.data_ptr() if t is not None else dummy)
            for t in (
                x,
                shared,
                res,
                norm,
                branch,
                residual_coeff,
                next_weight,
                shared_norm,
                out,
                nxt,
                data,
                scales,
                rows,
                indices,
                ids,
                weights,
                expert_norm,
            )
        )
        fn(
            *args,
            Int64(arena.own),
            Int64(arena.multicast),
            Int64(arena.control),
            Int64(arena.peer_table.data_ptr()),
            Int64(dummy),
            Int64(sums.data_ptr() if sums is not None else dummy),
            Int32(self.rank),
            Int32(0 if rows is None else rows.shape[0]),
            Int32(HIDDEN if rows is None else rows.stride(0)),
            Int32(tokens * CTAS),
            cuda.CUstream(torch.cuda.current_stream(res.device).cuda_stream),
        )
        return (out, nxt, data, scales) if quant else (out, nxt)
