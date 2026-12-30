# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time storage and launchers for ordered TP8 and TP16 residual joins."""

from collections.abc import Callable, Iterable
from collections.abc import Mapping as ReadOnlyMapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.base_dsl.common import DSLBaseError

from tensorrt_llm._torch.distributed.ops import (
    _get_mnnvl_workspace_comm,
    _make_mnnvl_mcast_buffer,
    _mnnvl_workspace_all_succeeded,
    _mnnvl_workspace_size,
    use_mnnvl_fabric_handle,
)
from tensorrt_llm._torch.kernels.blackwell.utils import set_smem_carveout
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..comm_timeout import CommTimeout
from .collective_residual import (
    CTAS,
    HIDDEN,
    KIND_ATTN,
    KIND_MOE,
    ROW_GRID,
    STATE_STRIDE,
    THREADS,
    ErgoCollectiveResidualKernel,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.ops import McastGPUBuffer

MAX_JOIN_TOKENS = 36
_MAX_ROWS = 90
# Byte ranges a whole-row join can hint into L2 for the grids after it.
_PREFETCH_RANGES = 3
_FOLD_LIMIT = 27
_ONE_SHOT_MESSAGE_ROWS = 9
# Every short join: the last ranks finish apart, so one hop after the last push beats two.
_ONE_SHOT_ROUTED_ROWS = MAX_JOIN_TOKENS
_VB = THREADS * 16
_TIMEOUT = CommTimeout("ErgoCollectiveResidual", 30)
_Fold = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class _Arena:
    kind: int
    two_shot: bool
    tokens: int
    scatter: int
    region: int
    offset: int
    control_offset: int
    # Byte offset of the one-shot routed slots in each region (0: none).
    oneshot: int = 0

    @property
    def bytes(self) -> int:
        return 3 * self.region

    @property
    def control_bytes(self) -> int:
        return self.tokens * CTAS * STATE_STRIDE


def _arenas(ranks: int, oneshot_routed: bool) -> tuple[_Arena, ...]:
    result = []
    data = control = 0
    for kind, segments in ((KIND_ATTN, 1), (KIND_MOE, 2)):
        # TP16 partitions a CTA between two owners even on single-token steps.
        for two in (True,) if ranks == 16 else (False, True):
            tokens = MAX_JOIN_TOKENS if two else _ONE_SHOT_MESSAGE_ROWS // segments
            scatter = tokens * ranks * segments * _VB if two else 0
            region = scatter + tokens * CTAS * (1 if two else ranks) * segments * _VB
            oneshot = 0
            if oneshot_routed and kind == KIND_MOE and two and ranks == CTAS:
                # Every rank's routed slice of each (token, column part), multicast by its rank.
                oneshot = region
                region += _ONE_SHOT_ROUTED_ROWS * CTAS * ranks * _VB
            region = ((region + 4095) // 4096) * 4096
            arena = _Arena(kind, two, tokens, scatter, region, data, control, oneshot)
            result.append(arena)
            data += arena.bytes
            control += arena.control_bytes
    return tuple(result)


def _row_region(tokens: int) -> tuple[int, int]:
    """Scatter and region bytes of a whole-row arena: two messages per token, and every rank
    has a slot in its owner's scatter region."""
    scatter = ((tokens + 7) // 8) * 8 * 2 * HIDDEN * 2
    return scatter, scatter + tokens * 2 * HIDDEN * 2


def _storage_range(t: torch.Tensor) -> tuple[int, int]:
    """Address and byte size of a dense 2D tensor in either storage order."""
    nbytes = t.numel() * t.element_size()
    dense = t.dim() == 2 and (t.is_contiguous() or t.t().is_contiguous())
    if not dense or t.data_ptr() % 16 or nbytes % 16:
        raise ValueError("L2 hints cover dense, 16-byte aligned 2D tensors")
    return t.data_ptr(), nbytes


def _row_ctas(kind: int, tokens: int) -> int:
    """CTAs of a whole-row join with reducing CTAs: one per token and one per message row of
    the rank's own tokens."""
    return tokens + (1 if kind == KIND_ATTN else 2) * ((tokens + CTAS - 1) // CTAS)


@dataclass(frozen=True)
class _Addresses:
    own: int
    multicast: int
    control: int
    peer_table: torch.Tensor
    max_tokens: int


class _WholeRows(torch.nn.Module):
    """The wide and short joins share a mapping but use disjoint data and control words."""

    def __init__(
        self,
        handle: "McastGPUBuffer",
        group_comm: Any,
        local: torch.Tensor,
        control: torch.Tensor,
        arena: _Addresses,
        launchers: tuple[Callable, ...],
        owner_launchers: ReadOnlyMapping[int, Callable],
    ) -> None:
        super().__init__()
        self.handle = handle
        self._group_comm = group_comm
        self.local = local
        self.control = control
        self.arena = arena
        self.launchers = launchers
        # By kind: joins whose tokens leave too few CTAs for reducing CTAs.
        self.owner_launchers = owner_launchers

    @property
    def comm(self) -> "_WholeRows":
        """Expose this model-owned resource to the checkpoint coordinator."""
        return self

    def checkpoint_resource_key(self) -> int:
        return id(self.handle)

    def checkpoint_prepare(self) -> None:
        self.handle.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # The handle retains each virtual address. Reset both protocols before allowing pushes.
        if mpi_disabled():
            from tensorrt_llm._utils import torch_pybind11_abi

            pending = self.handle.checkpoint_restore(
                process_group=self._group_comm, pybind11_abi=torch_pybind11_abi()
            )
        else:
            pending = self.handle.checkpoint_restore(self._group_comm.py2f())
        if not pending:
            return
        ready = False
        try:
            with torch.inference_mode():
                self.local.fill_(-0.0)
                self.control.zero_()
            torch.cuda.current_stream(self.local.device).synchronize()
            ready = True
        finally:
            self.handle.checkpoint_restore_complete(ready)


@dataclass(frozen=True)
class CollectiveResidualPlan:
    """One rank's model-owned multicast arena. Its callers must order all uses on the GPU."""

    rank: int
    ranks: int
    eps: float
    local_offset: int
    local_experts: int
    data_bytes: int
    control_bytes: int
    # Owning references keep mappings and device pointer tables alive as long as captured graphs use them.
    storage: tuple
    device: torch.device
    addresses: ReadOnlyMapping[tuple[int, bool], _Addresses]
    # Keyed by kind, two-shot, fold, quantized output, early shared read and one-shot routed
    # partial.
    launchers: ReadOnlyMapping[tuple[int, bool, bool, bool, bool, bool], Callable]
    whole_rows: _WholeRows | None = None
    max_tokens: int = MAX_JOIN_TOKENS
    # MoE joins up to this many tokens normalize and sum the expert routes themselves.
    fold_limit: int = _FOLD_LIMIT
    # MoE joins of these token counts read the shared rows before the PDL wait.
    early_rows: frozenset[int] = frozenset()
    # Early MoE joins up to this many tokens multicast their routed partial to every rank.
    oneshot_rows: int = 0

    @classmethod
    def build(
        cls,
        mapping: Mapping,
        eps: float,
        offset: int,
        local_experts: int,
        *,
        enable_pdl: bool = False,
        whole_rows: bool = False,
        # With enable_pdl, short joins launch with PDL too; whole rows and TEP16 two-shot always do.
        short_pdl: bool = False,
        # Fold the expert route reduction into joins of up to MAX_JOIN_TOKENS, not _FOLD_LIMIT.
        fold_all: bool = False,
        early_shared: bool = False,
        fold_preload: bool = False,
        oneshot_routed: bool = False,
        # Shared-memory carveout percent of the short joins (0 keeps the driver's choice).
        short_carveout: int = 0,
        row_tokens: int = _MAX_ROWS,
        # Whole-row joins hint the byte ranges that their callers name into L2.
        row_prefetch: bool = False,
        comm: object | None = None,
    ) -> "CollectiveResidualPlan":
        """`early_shared` (with `oneshot_routed`, its one-shot routed variant) and `fold_preload` compile MoE
        join paths; `with_early_rows` picks the early counts. Whole rows do both, up to `row_tokens`."""
        if not _MAX_ROWS <= row_tokens <= ROW_GRID:
            raise ValueError(f"A whole-row arena holds {_MAX_ROWS} to {ROW_GRID} tokens")
        if comm is None:
            comm = _get_mnnvl_workspace_comm(mapping)
        rank = mapping.tp_rank
        ranks = mapping.tp_size
        local_count = 256 // ranks
        owner = _mnnvl_workspace_all_succeeded(
            comm, local_experts == local_count and offset == rank * local_count
        )
        replicas = _mnnvl_workspace_all_succeeded(
            comm, local_count < local_experts <= 2 * local_count and offset == 0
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
        # The persistent grid needs one resident CTA per SM and the complete TP group.
        wide = _mnnvl_workspace_all_succeeded(
            comm,
            whole_rows
            and enable_pdl
            and ranks == 8
            and _mnnvl_workspace_size(comm) == ranks
            and (comm.rank() if mpi_disabled() else comm.Get_rank()) == rank
            and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            == ROW_GRID,
        )
        arenas = _arenas(ranks, oneshot_routed and early_shared)
        data = sum(a.bytes for a in arenas)
        control = sum(a.control_bytes for a in arenas)
        row_scatter, row_region = _row_region(row_tokens)
        if wide:
            data += 2 * row_region
            control += ROW_GRID * STATE_STRIDE
        dev = torch.device("cuda", torch.cuda.current_device())

        def attempt() -> tuple["CollectiveResidualPlan | None", Exception | None, bool, bool]:
            row_arena = None
            row_plan = None
            result = None
            failure = None
            try:
                handle = _make_mnnvl_mcast_buffer(
                    comm, data, mapping, use_mnnvl_fabric_handle(mapping)
                )
                local = handle.get_uc_buffer(rank, (data // 4,), torch.float32, 0)
                multicast = handle.get_mc_buffer((data // 4,), torch.float32, 0)
                peers = tuple(handle.get_uc_buffer(i, (1,), torch.float32, 0) for i in range(ranks))
                with torch.inference_mode():
                    local.fill_(-0.0)
                    ctl = torch.zeros(control // 4, device=dev, dtype=torch.int32)
                    addresses = {
                        (a.kind, a.two_shot): _Addresses(
                            local.data_ptr() + a.offset,
                            multicast.data_ptr() + a.offset,
                            ctl.data_ptr() + a.control_offset,
                            torch.tensor(
                                [p.data_ptr() + a.offset for p in peers],
                                dtype=torch.int64,
                                device=dev,
                            ),
                            a.tokens,
                        )
                        for a in arenas
                    }
                    if wide:
                        start = data - 2 * row_region
                        row_arena = _Addresses(
                            local.data_ptr() + start,
                            multicast.data_ptr() + start,
                            ctl.data_ptr() + control - ROW_GRID * STATE_STRIDE,
                            torch.tensor(
                                [p.data_ptr() + start for p in peers], dtype=torch.int64, device=dev
                            ),
                            row_tokens,
                        )
                torch.cuda.synchronize(dev)
                _TIMEOUT.register()
                launchers = {}
                stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
                signature = [Int64(1 << 20)] * (21 + 2 * _PREFETCH_RANGES) + [
                    Int64(_TIMEOUT.timeout_ns),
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
                    # (early shared read, one-shot routed partial); only TP8 two-shot MoE joins can
                    # send the shared partial first. With one-shot slots, every early join uses them.
                    variants = ((False, False),)
                    if early_shared and a.kind == KIND_MOE and a.two_shot and ranks == CTAS:
                        variants += ((True, True),) if a.oneshot else ((True, False),)
                    for fold, quant in modes:
                        for first, send in variants:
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
                                enable_pdl=enable_pdl,
                                short_pdl=short_pdl,
                                early_shared=first,
                                preload=fold_preload,
                                oneshot_offset=a.oneshot if send else 0,
                            )
                            launcher = cute.compile(kernel, *signature)
                            if short_carveout:
                                set_smem_carveout(launcher, short_carveout)
                            launchers[a.kind, a.two_shot, fold, quant, first, send] = launcher
                if row_arena is not None:

                    def row_launcher(kind: int, owner_reduce: bool) -> Callable:
                        # The attention join, or the MoE join that normalizes and sums the routes.
                        return cute.compile(
                            ErgoCollectiveResidualKernel(
                                kind,
                                True,
                                kind == KIND_MOE,
                                kind == KIND_ATTN,
                                float(eps),
                                row_region,
                                row_scatter,
                                offset,
                                local_experts,
                                ranks,
                                enable_pdl=True,
                                whole_rows=True,
                                owner_reduce=owner_reduce,
                                prefetch=row_prefetch,
                            ),
                            *signature,
                        )

                    kinds = (KIND_ATTN, KIND_MOE)
                    row_plan = _WholeRows(
                        handle,
                        comm,
                        local,
                        ctl,
                        row_arena,
                        tuple(row_launcher(kind, False) for kind in kinds),
                        MappingProxyType(
                            {
                                kind: row_launcher(kind, True)
                                for kind in kinds
                                if _row_ctas(kind, row_tokens) > ROW_GRID
                            }
                        ),
                    )
                result = cls(
                    rank,
                    ranks,
                    float(eps),
                    offset,
                    local_experts,
                    data,
                    control,
                    (handle, local, multicast, peers, ctl),
                    dev,
                    MappingProxyType(addresses),
                    MappingProxyType(launchers),
                    row_plan,
                    fold_limit=MAX_JOIN_TOKENS if fold_all else _FOLD_LIMIT,
                    oneshot_rows=_ONE_SHOT_ROUTED_ROWS if any(a.oneshot for a in arenas) else 0,
                )
            except (
                DSLBaseError,
                ImportError,
                MemoryError,
                OSError,
                RuntimeError,
                ValueError,
            ) as exc:
                failure = exc
            finally:
                # An unexpected error must stop all peers instead of triggering a partial retry.
                recoverable = _mnnvl_workspace_all_succeeded(
                    comm, result is not None or failure is not None
                )
            if not recoverable:
                return None, failure, False, False
            if not _mnnvl_workspace_all_succeeded(comm, result is not None):
                return None, failure, True, False
            return result, None, True, True

        result, failure, recoverable, succeeded = attempt()
        if not recoverable:
            raise RuntimeError("A peer failed during collective residual setup")
        if not succeeded:
            if wide:
                logger.warning(
                    f"Using short joins after TP8 whole-row setup failed on a rank ({failure or 'peer failure'})"
                )
                return cls.build(
                    mapping,
                    eps,
                    offset,
                    local_experts,
                    enable_pdl=enable_pdl,
                    short_pdl=short_pdl,
                    fold_all=fold_all,
                    early_shared=early_shared,
                    fold_preload=fold_preload,
                    oneshot_routed=oneshot_routed,
                    short_carveout=short_carveout,
                    comm=comm,
                )
            raise RuntimeError(
                "collective residual preparation failed on at least one rank"
            ) from failure
        assert result is not None
        return result

    @staticmethod
    def spare_row_ctas(moe: bool, tokens: int) -> int:
        """SMs a whole-row join of `tokens` tokens leaves free from its start: CTAs with neither a
        token nor a message row to reduce."""
        busy = _row_ctas(KIND_MOE if moe else KIND_ATTN, tokens)
        return max(0, ROW_GRID - (tokens if busy > ROW_GRID else busy))

    def for_balanced_slots(self) -> "CollectiveResidualPlan":
        """The whole-row form of a plan over this rank's window and replica slots. Its MoE
        joins normalize and sum the expert routes themselves."""
        if self.whole_rows is None:
            raise ValueError("Balanced verification requires a TP8 whole-row workspace")
        if self.local_offset or self.local_experts <= 256 // self.ranks:
            raise ValueError("Balanced verification routes to local replica slots")
        tokens = self.whole_rows.arena.max_tokens
        return replace(self, max_tokens=tokens, fold_limit=tokens)

    def with_early_rows(self, rows: Iterable[int]) -> "CollectiveResidualPlan":
        """This plan with the MoE joins of `rows` tokens reading the shared rows before the wait."""
        rows = frozenset(rows)
        if rows and not any(key[4] for key in self.launchers):
            raise ValueError("The plan has no MoE joins that send the shared partial first")
        return replace(self, early_rows=rows)

    def _route(self, kind: int, tokens: int) -> bool:
        if not 0 < tokens <= MAX_JOIN_TOKENS:
            raise ValueError("collective residual workspace covers 1 through 36 tokens")
        return self.ranks == 16 or tokens * (1 if kind == KIND_ATTN else 2) > _ONE_SHOT_MESSAGE_ROWS

    def attn(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        quant: bool = False,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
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
            l2_prefetch,
        )

    def moe(
        self,
        routed: torch.Tensor | None,
        shared: torch.Tensor,
        shared_norm: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        fold: _Fold | None = None,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        if (fold is None) != (routed is not None) or (fold is not None) != (
            0 < residual.shape[0] <= self.fold_limit
        ):
            raise ValueError(
                "MoE join needs expert rows up to its fold limit and a routed partial above that"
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
            l2_prefetch,
        )

    def _launch(
        self,
        kind: int,
        x: torch.Tensor | None,
        shared: torch.Tensor | None,
        res: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        shared_norm: torch.Tensor | None,
        fold: _Fold | None,
        quant: bool,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        tokens = res.shape[0]
        wide = tokens > MAX_JOIN_TOKENS
        if wide:
            plan = self.whole_rows
            if (
                plan is None
                or tokens > self.max_tokens
                or (fold is not None) != (kind == KIND_MOE)
                or quant != (kind == KIND_ATTN)
            ):
                raise ValueError(
                    "Whole-row joins require a complete BF16 projection or the expert rows"
                )
            if not plan.handle.is_mapped():
                raise RuntimeError("Collective residual workspace is detached")
            arena = plan.arena
            if _row_ctas(kind, tokens) > ROW_GRID:
                # Each token's owner CTA reduces the token's rows.
                fn = plan.owner_launchers[kind]
            else:
                fn = plan.launchers[kind]
        else:
            two = self._route(kind, tokens)
            arena = self.addresses[kind, two]
            early = two and kind == KIND_MOE and tokens in self.early_rows
            send = early and tokens <= self.oneshot_rows
            fn = self.launchers[kind, two, fold is not None, quant, early, send]
        if tokens > arena.max_tokens:
            raise ValueError("join exceeds its selected multicast arena")
        out = torch.empty_like(res)
        nxt = torch.empty((tokens, HIDDEN), device=res.device, dtype=torch.bfloat16)
        data = torch.empty_like(nxt, dtype=torch.float8_e4m3fn) if quant else None
        scales = (
            torch.empty(tokens * HIDDEN // 32, device=res.device, dtype=torch.uint8)
            if quant
            else None
        )
        rows, indices, ids, weights, expert_norm = fold if fold is not None else (None,) * 5
        args = tuple(
            Int64(t.data_ptr() if t is not None else 0)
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
        # Whole-row joins built with `row_prefetch` hint these storage ranges into L2; others ignore them.
        if len(l2_prefetch) > _PREFETCH_RANGES:
            raise ValueError(f"A join hints at most {_PREFETCH_RANGES} tensors into L2")
        hints = [(0, 0)] * _PREFETCH_RANGES
        if wide:
            hints[: len(l2_prefetch)] = [_storage_range(t) for t in l2_prefetch]
        fn(
            *args,
            Int64(arena.own),
            Int64(arena.multicast),
            Int64(arena.control),
            Int64(arena.peer_table.data_ptr()),
            *(Int64(v) for hint in hints for v in hint),
            Int64(_TIMEOUT.timeout_ns),
            Int32(self.rank),
            Int32(tokens if wide else (0 if rows is None else rows.shape[0])),
            Int32(HIDDEN if rows is None else rows.stride(0)),
            # Whole-row joins take the expert row count where the cluster grid size goes.
            Int32(rows.shape[0] if wide and rows is not None else tokens * CTAS),
            cuda.CUstream(torch.cuda.current_stream(res.device).cuda_stream),
        )
        if data is not None and scales is not None:
            return out, nxt, data, scales
        return out, nxt
