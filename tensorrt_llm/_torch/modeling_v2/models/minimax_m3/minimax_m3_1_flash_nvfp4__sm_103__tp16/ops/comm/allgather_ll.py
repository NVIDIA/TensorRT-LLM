# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Last-dim all-gather of small bf16 shards into bf16 rows in one launch, one NVLink trip (tagged words).

``out = torch.cat(all_gather(shard), -1)`` in bf16, every bit pattern kept: for a column-parallel projection whose
shard is small (a few KB per rank), where ``allgather_cast``'s data / release-flag / acquire-poll round trips and its
fp32 output (then a cast back) dominate. Each element travels in a 32-bit word with the call's tag
(``allgather_ll_kernel``), so a reader polls the data itself.

The workspace is this module's own (never shared with ``allgather_cast``), sized for ``cap_rows`` rows of
``shard_cols`` columns; collective on its first use: every rank of the TP group calls ``workspace_args`` at the same
point, outside CUDA-graph capture. Compiled per shape outside capture (``precompile``).
"""

from __future__ import annotations

import importlib
import os
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import cute_aot

LAUNCH_PDL = False  # set by a target before capture (with its other multicast gathers' launch mode)

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}
_workspaces: Dict[object, dict] = {}
_modules: Dict[str, object] = {}


def _kernel_module():
    mod = _modules.get("kernel")
    if mod is None:
        mod = _modules["kernel"] = importlib.import_module(".allgather_ll_kernel", __package__)
    return mod


def pick_grid(rows: int, cols: int, world: int, device=None) -> int:
    """CTAs: one 16-byte tagged vector per thread over the peers' rows, at most 48 CTAs and the SM count. A function
    of the shape and the device only, so every rank picks the same grid."""
    dev = device if device is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    vecs = rows * cols * (world - 1) // 4
    threads = _kernel_module().THREADS
    return max(1, min(48, sms, (vecs + threads - 1) // threads))


def supports(shard: torch.Tensor, world: int, cap_rows: int) -> bool:
    """bf16 [rows <= cap_rows, S] contiguous, S a multiple of 8, 16-byte aligned, 1 < world <= 8."""
    return (
        shard.is_cuda
        and shard.dim() == 2
        and shard.dtype == torch.bfloat16
        and shard.is_contiguous()
        and 0 < shard.shape[0] <= cap_rows
        and shard.shape[1] % 8 == 0
        and shard.data_ptr() % 16 == 0
        and 1 < world <= 8
    )


def workspace_args(mapping, shard_cols: int, cap_rows: int) -> dict:
    """This TP group's tagged-word workspace (3 rotating buffers of [world][cap_rows, shard_cols] words behind one
    multicast mapping) and rank-local epoch words, as the call's ``ws_*``, ``rank``, ``world``, ``cap_rows``.
    Collective on first use, outside CUDA-graph capture."""
    key = (mapping, shard_cols, cap_rows)
    ws = _workspaces.get(key)
    if ws is not None:
        return ws["args"]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "allgather_ll: the workspace must be allocated outside CUDA-graph capture"
        )
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )

    kern = _kernel_module()
    world = mapping.tp_size
    comm = _get_mnnvl_workspace_comm(mapping)
    use_fabric_handle = (
        os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1" or mapping.is_multi_node()
    )
    error: Optional[Exception] = None
    try:
        words = kern.workspace_words(cap_rows, shard_cols, world)
        handle = _make_mnnvl_mcast_buffer(comm, words * 4, mapping, use_fabric_handle)
        uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        with torch.inference_mode():
            uc.zero_()
            flags = torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device=uc.device)
        torch.cuda.synchronize()
        args = dict(
            ws_uc=uc, ws_mc=mc, ws_flags=flags, rank=mapping.tp_rank, world=world, cap_rows=cap_rows
        )
        ws = dict(handle=handle, comm=comm, args=args)
    except Exception as exc:  # noqa: BLE001 -- reported to every rank below, then re-raised
        error = exc
    # Also the barrier that keeps any rank from pushing into a peer's buffer before the peer has zeroed it.
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError("allgather_ll workspace failed on at least one rank") from error
    _workspaces[key] = ws
    return ws["args"]


def _arg(t: torch.Tensor, align: int = 16):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=0)


def _kernel_for(shard, out, ws_uc, ws_mc, ws_flags, rank: int, world: int, cap_rows: int):
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    kern = _kernel_module()
    if not supports(shard, world, cap_rows):
        raise ValueError(f"allgather_ll: unsupported shard {tuple(shard.shape)} {shard.dtype}")
    rows, cols = shard.shape
    if ws_uc.numel() < kern.workspace_words(cap_rows, cols, world):
        raise ValueError("allgather_ll: the call does not fit the workspace")
    grid = pick_grid(rows, cols, world, shard.device)
    args = (
        _arg(shard.view(-1).view(torch.int32)),
        _arg(out.view(-1).view(torch.int32)),
        _arg(ws_uc.view(-1)),
        _arg(ws_mc.view(-1)),
        _arg(ws_flags.view(-1), align=4),
    )
    stream = cuda_driver.CUstream(torch.cuda.current_stream(shard.device).cuda_stream)
    consts = (grid, rows, cap_rows, cols, world)
    key = consts + (bool(LAUNCH_PDL),)
    fn = _compiled.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "trtllm::allgather_ll_bf16 must run once per shape outside CUDA-graph capture first"
            )
        with _lock:
            fn = _compiled.get(key)
            if fn is None:
                fn = _compiled[key] = cute_aot.compile_or_load(
                    f"allgather_ll {key}",
                    lambda: cute.compile(
                        kern.allgather_ll, *args, int(rank), *consts, bool(LAUNCH_PDL), stream
                    ),
                    sources=cute_aot.py_files(str(Path(__file__).resolve().parent)),
                )
    return fn, args, stream


@torch.library.custom_op("trtllm::allgather_ll_bf16", mutates_args=())
def _allgather_ll_bf16(
    shard: torch.Tensor,
    ws_uc: torch.Tensor,
    ws_mc: torch.Tensor,
    ws_flags: torch.Tensor,
    rank: int,
    world: int,
    cap_rows: int,
) -> torch.Tensor:
    out = torch.empty(
        shard.shape[0], world * shard.shape[1], dtype=torch.bfloat16, device=shard.device
    )
    fn, args, stream = _kernel_for(shard, out, ws_uc, ws_mc, ws_flags, rank, world, cap_rows)
    fn(*args, int(rank), stream)
    return out


@_allgather_ll_bf16.register_fake
def _(shard, ws_uc, ws_mc, ws_flags, rank, world, cap_rows):
    return shard.new_empty((shard.shape[0], world * shard.shape[1]))


def allgather_ll(
    shard: torch.Tensor, ws_uc, ws_mc, ws_flags, rank, world, cap_rows
) -> torch.Tensor:
    """bf16 [rows, world * S]: every rank's bf16 [rows, S] shard in rank order along the last dim. A collective: every
    rank of the group calls it with the same rows and S, in the same order."""
    return torch.ops.trtllm.allgather_ll_bf16(
        shard, ws_uc, ws_mc, ws_flags, int(rank), int(world), int(cap_rows)
    )


def precompile(
    mapping,
    cols: int,
    cap_rows: int,
    rows: Tuple[int, ...],
    device,
    agree: Optional[Callable[[bool], bool]] = None,
) -> bool:
    """Compile every row count in ``rows`` outside capture, agree across ranks (``agree``), then run each shape once
    (collective: every rank, same order). Returns whether the shapes are ready."""
    ws = workspace_args(mapping, cols, cap_rows)
    ok = True
    try:
        for r in rows:
            shard = torch.zeros(r, cols, dtype=torch.bfloat16, device=device)
            out = torch.empty(r, ws["world"] * cols, dtype=torch.bfloat16, device=device)
            _kernel_for(
                shard,
                out,
                ws["ws_uc"],
                ws["ws_mc"],
                ws["ws_flags"],
                ws["rank"],
                ws["world"],
                cap_rows,
            )
    except Exception as exc:  # noqa: BLE001 -- reported to every rank through ``agree``
        from tensorrt_llm.logger import logger

        logger.warning(f"allgather_ll: compile failed on rank {ws['rank']}: {exc}")
        ok = False
    if agree is not None:
        ok = agree(ok)
    if not ok:
        return False
    for r in rows:
        allgather_ll(torch.zeros(r, cols, dtype=torch.bfloat16, device=device), **ws)
    torch.cuda.synchronize()
    return True
