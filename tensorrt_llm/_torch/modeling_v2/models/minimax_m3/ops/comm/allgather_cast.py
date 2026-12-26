# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vocab-dim all-gather of bf16 logit shards into fp32 full-vocabulary rows, in one launch.

``out = torch.cat(all_gather(shard), -1).float()``: a column-parallel LM head's verify logits as the sampler takes
them, without the NCCL all-gather, the concat copy and the cast. Every rank pushes its shard through a multicast
NVLink workspace and raises per-CTA ready flags (the epoch of the call), so no bit pattern is reserved as a
sentinel and the result is the stock path's bit for bit, -0.0 and NaN payloads included.

``allgather_f32`` (MC-ALLGATHER): the same gather for fp32 shards, copied as is, ``out = torch.cat(all_gather(shard),
-1)``: the drafter's sharded draft logits as the rejection sampler takes them (fp32 [B, K, S] -> [B, K, world * S]),
without the NCCL all-gather and the concat copy. It shares the workspace (a slot holds MAX_ROWS / 2 fp32 rows).

Compiled on the first call per shape, which must run outside CUDA-graph capture (``precompile``). The workspace is
collective on its first use: every rank of the TP group calls ``workspace_args`` at the same point.
"""

from __future__ import annotations

import importlib
import os
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import cute_aot

# This module's torch namespace (namespace_of): its Python custom ops register there.
_NS = namespace_of(__name__)

MAX_ROWS = 64  # capacity: fixed: the workspace's rows per call (K3 verify rows at batch 16)
MAX_GRID = 152  # capacity: fixed: the workspace's flag columns per rank
# capacity: fixed: fp32 rows per call (an fp32 row is twice a bf16 row's bytes)
MAX_ROWS_FP32 = MAX_ROWS // 2
# Launched without programmatic dependent launch: a plain launch waits for all prior stream work, so the previous
# call has completed whatever kernels run between two calls (the kernel's ordering condition holds by construction).
# It still releases its own dependents early. ``pdl=1`` on a call launches it with PDL (measurement only).
LAUNCH_PDL = False

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}
_workspaces: Dict[object, dict] = {}
_modules: Dict[str, object] = {}


def _kernel_module():
    """The CuTe DSL kernel beside this file, imported on first use (it pulls in cutlass)."""
    mod = _modules.get("kernel")
    if mod is None:
        mod = _modules["kernel"] = importlib.import_module(".allgather_cast_kernel", __package__)
    return mod


# CTAs by world size and rows on SM103 (96, 128 or 152 CTAs; every grid is bitwise at every row count): the grid
# chosen for each K3 verify row count, TP8 over two trays and TP4 on one tray. Row counts in between take the next
# listed one's grid, rows past the table MAX_GRID; other world sizes take the TP8 table. A function of the world size,
# the rows and the device only, so every rank picks the same grid.
GRID_BY_ROWS = ((4, 96), (8, 128), (12, 152), (16, 128), (32, 152))
GRID_BY_WORLD_ROWS = {4: ((4, 96), (8, 128), (32, 152)), 8: GRID_BY_ROWS}
# SM107 (compute capability 10.7) overrides by world size (96, 128 or 152 CTAs, every grid bitwise at every row
# count), TP8 over two trays and TP4 on one tray, rows 4..64. World sizes without an SM107 row keep the tables above.
GRID_BY_WORLD_ROWS_SM107 = {4: ((8, 128), (64, 152)), 8: ((16, 128), (64, 152))}


def configure_capacity(rows: int) -> None:
    """Set the workspace's rows per call for this process (``MAX_ROWS``; ``MAX_ROWS_FP32`` follows at half): a
    target whose verify steps exceed 64 rows (the TP2 agg steps) raises it before its first ``workspace_args``.
    Every rank of the TP group must call it with the same value; once a workspace exists the capacity is fixed (its
    slot layout and the compiled shapes depend on it), and a different value raises."""
    global MAX_ROWS, MAX_ROWS_FP32
    rows = int(rows)
    if rows <= 0 or rows % 2:
        raise ValueError(f"allgather_cast: capacity must be a positive even row count, got {rows}")
    if rows == MAX_ROWS:
        return
    if _workspaces:
        raise RuntimeError(
            f"allgather_cast: capacity {MAX_ROWS} is fixed once a workspace exists (asked {rows})"
        )
    MAX_ROWS, MAX_ROWS_FP32 = rows, rows // 2


def pick_grid(rows: int, device=None, world: int = 8) -> int:
    """CTAs for a call of ``rows`` rows over ``world`` ranks (capped by the SM count and MAX_GRID)."""
    dev = device if device is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    table = GRID_BY_WORLD_ROWS.get(world, GRID_BY_ROWS)
    if tuple(torch.cuda.get_device_capability(dev)) == (10, 7):
        table = GRID_BY_WORLD_ROWS_SM107.get(world, table)
    grid = next((g for bound, g in table if rows <= bound), MAX_GRID)
    return min(MAX_GRID, sms, grid)


def same_on_every_rank(agree: Callable[[bool], bool], value: int, bits: int) -> bool:
    """Whether ``value`` is the same on every rank. ``agree(flag)`` tells whether ``flag`` holds on every rank.

    The value is equal on every rank when each of its ``bits`` low bits is set on every rank or clear on every rank.
    A value outside ``[0, 2**bits)`` on any rank gives False. Collective: every rank makes the same ``2 * bits + 1``
    calls to ``agree`` and gets the same answer.
    """
    in_range = agree(0 <= value < (1 << bits))
    same = in_range
    for bit in range(bits):
        is_set = in_range and bool((value >> bit) & 1)
        all_set = agree(is_set)
        all_clear = agree(not is_set)
        same = same and (all_set or all_clear)
    return same


def sm_count_agreed(mapping, sms: int, max_grid: int = MAX_GRID) -> bool:
    """Whether every rank of ``mapping``'s TP group has the same SM count, capped at ``max_grid``.

    ``pick_grid`` uses two device properties: this capped count and the architecture. One target runs on one
    architecture, so ranks that agree on the count pick the same grid for every call. Collective over the TP group,
    outside CUDA-graph capture. It gets the TP communicator once for all its ``agree`` calls.
    """
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _mnnvl_workspace_all_succeeded,
    )

    comm = _get_mnnvl_workspace_comm(mapping)
    return same_on_every_rank(
        lambda ok: _mnnvl_workspace_all_succeeded(comm, ok),
        min(int(sms), max_grid),
        max_grid.bit_length(),
    )


def workspace_args(mapping, shard_cols: int, group=None) -> dict:
    """This TP group's workspace as the call's ``ws_*``, ``rank`` and ``world`` arguments.

    Three rotating buffers of [world][MAX_ROWS, shard_cols] bf16 and the [world][MAX_GRID] ready flags behind one
    multicast mapping, plus the rank-local epoch words; built once per (mapping, shard_cols, group) and reused.
    Collective on first use, outside CUDA-graph capture: every rank of the TP group calls it at the same point.
    ``group`` overrides the communicator (a torch.distributed group when MPI is disabled).
    """
    key = (mapping, shard_cols, id(group) if group is not None else None)
    ws = _workspaces.get(key)
    if ws is not None:
        return ws["args"]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "allgather_cast: the workspace must be allocated outside CUDA-graph capture"
        )
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )

    kern = _kernel_module()
    world = mapping.tp_size
    comm = group if group is not None else _get_mnnvl_workspace_comm(mapping)
    use_fabric_handle = (
        os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1" or mapping.is_multi_node()
    )
    error: Optional[Exception] = None
    try:
        words = kern.workspace_words(MAX_ROWS, shard_cols, world, MAX_GRID)
        handle = _make_mnnvl_mcast_buffer(comm, words * 4, mapping, use_fabric_handle)
        uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        with torch.inference_mode():
            uc.zero_()
            flags = torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device=uc.device)
        torch.cuda.synchronize()
        args = dict(ws_uc=uc, ws_mc=mc, ws_flags=flags, rank=mapping.tp_rank, world=world)
        ws = dict(handle=handle, comm=comm, args=args)
    except Exception as exc:  # noqa: BLE001 -- reported to every rank below, then re-raised
        error = exc
    # Also the barrier that keeps any rank from raising a peer's flag before the peer has zeroed it.
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError("allgather_cast workspace failed on at least one rank") from error
    _workspaces[key] = ws
    return ws["args"]


def _arg(t: torch.Tensor, align: int = 16):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=0)


def supports(shard: torch.Tensor, world: int) -> bool:
    """Whether the kernel takes this shard: bf16 [rows <= MAX_ROWS, S] contiguous, S a multiple of 8, on CUDA."""
    return (
        shard.is_cuda
        and shard.dim() == 2
        and shard.dtype == torch.bfloat16
        and shard.is_contiguous()
        and 0 < shard.shape[0] <= MAX_ROWS
        and shard.shape[1] % 8 == 0
        and shard.data_ptr() % 16 == 0
        and 1 < world <= 8
    )


def supports_f32(shard: torch.Tensor, world: int) -> bool:
    """Whether ``allgather_f32`` takes this shard: fp32 [rows <= MAX_ROWS_FP32, S] contiguous, S a multiple of 4."""
    return (
        shard.is_cuda
        and shard.dim() == 2
        and shard.dtype == torch.float32
        and shard.is_contiguous()
        and 0 < shard.shape[0] <= MAX_ROWS_FP32
        and shard.shape[1] % 4 == 0
        and shard.data_ptr() % 16 == 0
        and 1 < world <= 8
    )


def _consts(rows: int, cols: int, world: int, grid: int, fp32: bool = False) -> tuple:
    kern = _kernel_module()
    return (
        grid,
        rows,
        cols,
        world,
        kern.slot_words(MAX_ROWS, cols),
        kern.flag_base(MAX_ROWS, cols, world),
        MAX_GRID,
        bool(fp32),
    )


def _default_grid(rows: int, device, world: int, fp32: bool) -> int:
    """An fp32 row moves a bf16 row's bytes twice: it takes the grid of twice the rows."""
    return pick_grid(2 * rows if fp32 else rows, device, world)


def _kernel_for(
    shard,
    out,
    ws_uc,
    ws_mc,
    ws_flags,
    rank: int,
    world: int,
    grid: int,
    pdl: int,
    fp32: bool = False,
    peer_ilp: bool = False,
):
    """The compiled launcher of this call's shape (compiled here on first use, outside capture), its tensor
    arguments and the stream. `peer_ilp`: the kernel's peer_ilp form (see allgather_cast_kernel; same bits)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    kern = _kernel_module()
    if not (supports_f32(shard, world) if fp32 else supports(shard, world)):
        raise ValueError(f"allgather_cast: unsupported shard {tuple(shard.shape)} {shard.dtype}")
    rows, cols = shard.shape
    if grid <= 0:
        grid = _default_grid(rows, shard.device, world, fp32)
    if not 0 < grid <= MAX_GRID or ws_uc.numel() < kern.workspace_words(
        MAX_ROWS, cols, world, MAX_GRID
    ):
        raise ValueError("allgather_cast: the call does not fit the workspace")
    args = (
        _arg(shard.view(-1).view(torch.int32)),
        _arg(out.view(-1).view(torch.int32)),
        _arg(ws_uc.view(-1)),
        _arg(ws_mc.view(-1)),
        _arg(ws_flags.view(-1), align=4),
    )
    use_pdl = LAUNCH_PDL if pdl < 0 else bool(pdl)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(shard.device).cuda_stream)
    consts = _consts(rows, cols, world, grid, fp32)
    key = consts + (use_pdl,) + ((True,) if peer_ilp else ())
    fn = _compiled.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{_NS}::allgather_cast must run once per shape outside CUDA-graph capture first"
            )
        with _lock:
            fn = _compiled.get(key)
            if fn is None:
                fn = _compiled[key] = cute_aot.compile_or_load(
                    f"allgather_cast {key}",
                    lambda: cute.compile(
                        kern.allgather_cast, *args, int(rank), *consts, use_pdl, stream, peer_ilp
                    ),
                    sources=cute_aot.py_files(str(Path(__file__).resolve().parent)),
                )
    return fn, args, stream


@torch.library.custom_op(f"{_NS}::allgather_cast", mutates_args=())
def _allgather_cast(
    shard: torch.Tensor,
    ws_uc: torch.Tensor,
    ws_mc: torch.Tensor,
    ws_flags: torch.Tensor,
    rank: int,
    world: int,
    grid: int,
    pdl: int,
    peer_ilp: bool = False,
) -> torch.Tensor:
    out = torch.empty(
        shard.shape[0], world * shard.shape[1], dtype=torch.float32, device=shard.device
    )
    fn, args, stream = _kernel_for(
        shard, out, ws_uc, ws_mc, ws_flags, rank, world, grid, pdl, peer_ilp=peer_ilp
    )
    fn(*args, int(rank), stream)
    return out


@_allgather_cast.register_fake
def _(shard, ws_uc, ws_mc, ws_flags, rank, world, grid, pdl, peer_ilp=False):
    return shard.new_empty((shard.shape[0], world * shard.shape[1]), dtype=torch.float32)


@torch.library.custom_op(f"{_NS}::allgather_f32", mutates_args=())
def _allgather_f32(
    shard: torch.Tensor,
    ws_uc: torch.Tensor,
    ws_mc: torch.Tensor,
    ws_flags: torch.Tensor,
    rank: int,
    world: int,
    grid: int,
    pdl: int,
) -> torch.Tensor:
    out = torch.empty(
        shard.shape[0], world * shard.shape[1], dtype=torch.float32, device=shard.device
    )
    fn, args, stream = _kernel_for(
        shard, out, ws_uc, ws_mc, ws_flags, rank, world, grid, pdl, fp32=True
    )
    fn(*args, int(rank), stream)
    return out


@_allgather_f32.register_fake
def _(shard, ws_uc, ws_mc, ws_flags, rank, world, grid, pdl):
    return shard.new_empty((shard.shape[0], world * shard.shape[1]), dtype=torch.float32)


def gather_last_dim_f32(logits: torch.Tensor, ws_uc, ws_mc, ws_flags, rank, world, grid=0, pdl=-1):
    """``torch.cat(all_gather(logits), -1)`` for an fp32 [..., S] shard (the leading dims flattened into rows), or
    None when ``allgather_f32`` does not take it (the caller then runs the stock all-gather; shapes decide, so every
    rank declines alike)."""
    lead = tuple(logits.shape[:-1])
    flat = logits.reshape(-1, logits.shape[-1])
    if not supports_f32(flat, world):
        return None
    out = _allgather_f32(flat, ws_uc, ws_mc, ws_flags, int(rank), int(world), int(grid), int(pdl))
    return out.view(*lead, world * logits.shape[-1])


def is_compiled(
    rows: int,
    cols: int,
    world: int,
    grid: int = 0,
    device=None,
    fp32: bool = False,
    peer_ilp: bool = False,
) -> bool:
    """Whether the (rows, cols, world, grid) shape is compiled (for the caller's capture-time decision), in the
    `peer_ilp` form or not."""
    grid = grid if grid > 0 else _default_grid(rows, device, world, fp32)
    key = _consts(rows, cols, world, grid, fp32) + (LAUNCH_PDL,) + ((True,) if peer_ilp else ())
    return key in _compiled


def _all_ranks_ok(mapping, cols: int, group, ok: bool) -> bool:
    """Every rank's verdict over the communicator of the (mapping, cols, group) workspace (collective)."""
    from tensorrt_llm._torch.distributed.ops import _mnnvl_workspace_all_succeeded

    ws = _workspaces[(mapping, cols, id(group) if group is not None else None)]
    return _mnnvl_workspace_all_succeeded(ws["comm"], ok)


def precompile(
    mapping,
    cols: int,
    rows: Tuple[int, ...],
    device,
    group=None,
    agree: Optional[Callable[[bool], bool]] = None,
    peer_ilp: bool = False,
) -> bool:
    """Compile every row count in ``rows`` outside capture, then run each shape once (collective: every rank).

    The compiles launch nothing. ``agree`` (every rank's verdict, e.g. a TP all-reduce of success) is consulted
    between the compiles and the first launch, so a compile that fails on one rank turns the item off on every rank
    instead of leaving its peers polling for flags it never raises; without ``agree`` the workspace's communicator
    gives that verdict. `peer_ilp`: compile the kernel's peer_ilp form (the calls must pass it too). Returns
    whether the shapes are ready."""
    ws = workspace_args(mapping, cols, group)
    ok = True
    try:
        for r in rows:
            shard = torch.zeros(r, cols, dtype=torch.bfloat16, device=device)
            out = torch.empty(r, ws["world"] * cols, dtype=torch.float32, device=device)
            _kernel_for(
                shard, out, ws["ws_uc"], ws["ws_mc"], ws["ws_flags"], ws["rank"], ws["world"], 0, -1,
                peer_ilp=peer_ilp,
            )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 -- reported to every rank through ``agree``
        from tensorrt_llm.logger import logger

        logger.warning(f"allgather_cast: compile failed on rank {ws['rank']}: {exc}")
        ok = False
    ok = agree(ok) if agree is not None else _all_ranks_ok(mapping, cols, group, ok)
    if not ok:
        return False
    for r in rows:
        allgather_cast(
            torch.zeros(r, cols, dtype=torch.bfloat16, device=device), **ws, peer_ilp=peer_ilp
        )
    torch.cuda.synchronize()
    return True


def precompile_f32(
    mapping,
    cols: int,
    rows: Tuple[int, ...],
    device,
    group=None,
    agree: Optional[Callable[[bool], bool]] = None,
) -> bool:
    """``precompile`` for ``allgather_f32`` (fp32 shards of ``cols`` columns, each row count in ``rows``)."""
    ws = workspace_args(mapping, cols, group)
    ok = True
    try:
        for r in rows:
            shard = torch.zeros(r, cols, dtype=torch.float32, device=device)
            out = torch.empty(r, ws["world"] * cols, dtype=torch.float32, device=device)
            _kernel_for(
                shard, out, ws["ws_uc"], ws["ws_mc"], ws["ws_flags"], ws["rank"], ws["world"], 0, -1,
                fp32=True,
            )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 -- reported to every rank through ``agree``
        from tensorrt_llm.logger import logger

        logger.warning(f"allgather_f32: compile failed on rank {ws['rank']}: {exc}")
        ok = False
    ok = agree(ok) if agree is not None else _all_ranks_ok(mapping, cols, group, ok)
    if not ok:
        return False
    for r in rows:
        allgather_f32(torch.zeros(r, cols, dtype=torch.float32, device=device), **ws)
    torch.cuda.synchronize()
    return True


class AllgatherCast(OpWrapper):
    """fp32 [rows, world * S]: every rank's bf16 [rows, S] shard, in rank order along the last dim, widened to fp32.

    ``shard`` bf16 [rows, S] contiguous (rows <= MAX_ROWS, S a multiple of 8): this rank's vocabulary columns.
    ``ws_*``, ``rank``, ``world``: ``workspace_args``'s. ``grid``: CTAs (0 picks).
    ``pdl``: -1 launches as LAUNCH_PDL (off); 0 / 1 force it (measurement only).
    `peer_ilp`: the kernel's peer_ilp form (see allgather_cast_kernel), the same bits; every rank passes the same.

    Every rank returns the same tensor. The call is a collective: every rank of the group calls it with the same
    rows, S and grid, in the same order.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # MiniMax-M3.1's target LM head at TP8 over two trays: vocabulary 200064 (shard 25008), K3 verify rows
    # B * (K + 1): K3 at batches 1..16, K7 at batches 1..8.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M3.1 TP8, K3 verify at batch 1: 4 rows of the 25008-column shard",
            spec=dict(world=8, rows=4, cols=25008),
        ),
        Cell(
            why="M3.1 TP8, K7 verify at batch 1: 8 rows",
            spec=dict(world=8, rows=8, cols=25008),
        ),
        Cell(
            why="M3.1 TP8, K7 verify at batch 2: 16 rows",
            spec=dict(world=8, rows=16, cols=25008),
        ),
        Cell(
            why="M3.1 TP8, K3 verify at batch 8: 32 rows",
            spec=dict(world=8, rows=32, cols=25008),
        ),
        Cell(
            why="M3.1 TP8, K3 verify at batch 16: 64 rows, the workspace's capacity",
            spec=dict(world=8, rows=64, cols=25008),
        ),
        Cell(
            why="a row count between the K3 batch sizes (odd vectors per CTA)",
            spec=dict(world=8, rows=7, cols=25008),
        ),
        Cell(
            why="one tray (TP4): the 50016-column shard",
            spec=dict(world=4, rows=4, cols=50016),
        ),
        Cell(
            why="one tray (TP4), K3 verify at batch 12: 48 rows",
            spec=dict(world=4, rows=48, cols=50016),
        ),
    )

    note = """
    Rows past MAX_ROWS (64) and shards that are not whole 16-byte vectors are declined (``supports``); the caller
    takes the stock all-gather. Every rank must make the same decision, and does: it depends only on shapes.
    """

    def __call__(
        self,
        shard: torch.Tensor,
        ws_uc: torch.Tensor,
        ws_mc: torch.Tensor,
        ws_flags: torch.Tensor,
        rank: int,
        world: int,
        grid: int = 0,
        pdl: int = -1,
        peer_ilp: bool = False,
    ) -> torch.Tensor:
        return _allgather_cast(
            shard,
            ws_uc,
            ws_mc,
            ws_flags,
            int(rank),
            int(world),
            int(grid),
            int(pdl),
            bool(peer_ilp),
        )

    def reference(self, shards_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """The stock path: the column-parallel head's all-gather, the vocab-dim concat and ``.float()``.

        The documented collective exception to mirroring ``__call__``: it takes every rank's shard in rank order.
        """
        return torch.cat(list(shards_in_rank_order), dim=-1).float()

    def is_valid(
        self,
        shard: torch.Tensor,
        ws_uc: torch.Tensor,
        ws_mc: torch.Tensor,
        ws_flags: torch.Tensor,
        rank: int,
        world: int,
        grid: int = 0,
        pdl: int = -1,
        peer_ilp: bool = False,
    ) -> None:
        assert supports(shard, world), (tuple(shard.shape), shard.dtype, shard.is_contiguous())
        assert 0 <= rank < world, (rank, world)


allgather_cast = AllgatherCast()


class AllgatherF32(OpWrapper):
    """fp32 [rows, world * S]: every rank's fp32 [rows, S] shard, in rank order along the last dim, copied as is.

    ``shard`` fp32 [rows, S] contiguous (rows <= MAX_ROWS_FP32, S a multiple of 4): this rank's vocabulary columns.
    ``ws_*``, ``rank``, ``world``: ``workspace_args``'s (the allgather_cast workspace of the same S). ``grid``: CTAs
    (0 picks). ``pdl``: as ``allgather_cast``'s. A collective, as ``allgather_cast``.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # MiniMax-M3.1's DSpark drafter at TP8 over two trays: the rejection sampler's draft logits, B * K rows of
    # the 25008-column vocabulary shard.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M3.1 TP8, K7 draft logits at batch 1: 7 rows",
            spec=dict(world=8, rows=7, cols=25008),
        ),
        Cell(
            why="M3.1 TP8, K7 draft logits at batch 2: 14 rows",
            spec=dict(world=8, rows=14, cols=25008),
        ),
        Cell(
            why="M3.1 TP8, K3 draft logits at batch 8: 24 rows",
            spec=dict(world=8, rows=24, cols=25008),
        ),
        Cell(
            why="the fp32 capacity: 32 rows",
            spec=dict(world=8, rows=32, cols=25008),
        ),
        Cell(
            why="one tray (TP4): the 50016-column shard, K7 at batch 1",
            spec=dict(world=4, rows=7, cols=50016),
        ),
    )

    note = """
    Rows past MAX_ROWS_FP32 (32) and shards that are not whole 16-byte vectors are declined (``supports_f32``); the
    caller takes the stock all-gather. Every rank declines alike: it depends only on shapes.
    """

    def __call__(
        self,
        shard: torch.Tensor,
        ws_uc: torch.Tensor,
        ws_mc: torch.Tensor,
        ws_flags: torch.Tensor,
        rank: int,
        world: int,
        grid: int = 0,
        pdl: int = -1,
    ) -> torch.Tensor:
        return _allgather_f32(
            shard, ws_uc, ws_mc, ws_flags, int(rank), int(world), int(grid), int(pdl)
        )

    def reference(self, shards_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """The stock path: all_gather + the vocab-dim concat (the documented collective exception)."""
        return torch.cat(list(shards_in_rank_order), dim=-1)

    def is_valid(
        self,
        shard: torch.Tensor,
        ws_uc: torch.Tensor,
        ws_mc: torch.Tensor,
        ws_flags: torch.Tensor,
        rank: int,
        world: int,
        grid: int = 0,
        pdl: int = -1,
    ) -> None:
        assert supports_f32(shard, world), (tuple(shard.shape), shard.dtype, shard.is_contiguous())
        assert 0 <= rank < world, (rank, world)


allgather_f32 = AllgatherF32()
