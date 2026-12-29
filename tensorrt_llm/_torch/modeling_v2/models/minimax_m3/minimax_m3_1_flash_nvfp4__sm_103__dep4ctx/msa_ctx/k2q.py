# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): compiles a copy of the packaged k2q CSR builder that also admits sm_103 and adds the
# persistent entry from k2q_persist.py; the packaged extension cannot be edited.
"""k2q CSR worklist of the NVFP4 sparse prefill: work items of at most `TARGET_Q` queries, issued heaviest first.

`build` tries, in order:

* the fused build and LPT order, which declines past 16384 schedule rows or outside its tiling;
* the persistent build (one cooperative launch), which declines outside its shapes;
* the plain build, then an LPT reorder when a sort can take the schedule, else the emission order.

Every path gives each (query, block) partial the same slot, so the output does not depend on the path.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
from pathlib import Path
from typing import Tuple

import torch

from tensorrt_llm.logger import logger

from . import k2q_persist
from .private_files import private_directory, write_private_file

__all__ = ["TARGET_Q", "build", "extension", "target_q_per_cta", "workspace"]

# Queries per work item. Capping items keeps a few hot KV blocks from setting the forward's tail.
TARGET_Q = 512

# The packaged builder's compile flags.
_CFLAGS = ["-O3"]
_CUDA_CFLAGS = [
    "-O3",
    "--use_fast_math",
    "-lineinfo",
    "-arch=sm_100",
    "--ptxas-options=-v",
    "--expt-relaxed-constexpr",
    "-I/usr/local/cuda/include/cccl",
]
_FUSED_GATE = "sm_by_dev[dev & 63] = (cc_major == 10 && cc_minor == 7) ? 1 : 2;"
_FUSED_GATE_SM103 = (
    "sm_by_dev[dev & 63] = (cc_major == 10 && (cc_minor == 7 || cc_minor == 3)) ? 1 : 2;"
)
# Max schedule rows of the one-program Triton LPT sort; bits of the packed LPT key.
_LPT_MAX_ROWS = 16384
_LPT_KEY_BITS = 61


def _package_source() -> str:
    """Read the packaged build_k2q_csr.cu without importing its module, which would build it."""
    spec = importlib.util.find_spec("fmha_sm100")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "MiniMax-M3.1 sparse prefill: the packaged fmha_sm100 (msa) module is not installed"
        )
    root = Path(next(iter(spec.submodule_search_locations)))
    return (root / "cute" / "src" / "sm100" / "build_k2q_csr" / "build_k2q_csr.cu").read_text()


def extension_source(src: str) -> str:
    """Patch `src` to admit sm_103 in the fused entry and append the persistent entry."""
    if src.count(_FUSED_GATE) != 1:
        raise RuntimeError(
            "the fused k2q build's device check is not where expected in the packaged build_k2q_csr.cu"
        )
    return k2q_persist.apply(src.replace(_FUSED_GATE, _FUSED_GATE_SM103))


@functools.lru_cache(maxsize=1)
def extension():
    """Return the k2q CSR builder extension, compiling it on first use."""
    from torch.utils.cpp_extension import load

    src = extension_source(_package_source())
    name = f"msa_ctx_k2q_csr_{hashlib.sha256(src.encode()).hexdigest()[:16]}"
    root = private_directory("msa_ctx_k2q", name)
    path = root / "build_k2q_csr.cu"
    write_private_file(path, src)
    ext = load(
        name=name,
        sources=[str(path)],
        extra_cflags=_CFLAGS,
        extra_cuda_cflags=_CUDA_CFLAGS,
        build_directory=str(root),
        verbose=False,
    )
    logger.info(f"MiniMax-M3.1 sparse prefill: k2q CSR builder extension {name} loaded")
    return ext


@functools.lru_cache(maxsize=1)
def _schedule_parts():
    """Return the packaged (schedule model, schedule type)."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_prefill import _msa_sparse_api

    _msa_sparse_api()
    from fmha_sm100.cute.src.sm100.prepare_scheduler import (
        SPARSE_SCHEDULE_MODEL,
        SparseAttentionSchedule,
    )

    return SPARSE_SCHEDULE_MODEL, SparseAttentionSchedule


@functools.lru_cache(maxsize=1)
def _triton_lpt_sort():
    """Return the packaged Triton LPT sort kernel."""
    from fmha_sm100.cute.src.sm100 import prepare_k2q_csr

    return prepare_k2q_csr._lpt_sort_rows_kernel


def target_q_per_cta(default_target: int, qhead_per_kv: int) -> int:
    """Return TARGET_Q rounded up to the kernel's query-group granularity (128 // qhead_per_kv)."""
    group = max(1, 128 // max(1, int(qhead_per_kv)))
    target = min(int(default_target), TARGET_Q)
    return max(group, -(-target // group) * group)


def _lpt_key(
    n_rows: int, q_cap: int, q_bound: int, total_rows: int, head_kv: int
) -> Tuple[bool, int, tuple]:
    """Return (fits, block, key fields) of the packed LPT key for `n_rows` schedule rows.

    The key orders q_count descending, then head, row and q_begin ascending.
    """
    bq = max(int(q_bound), 1).bit_length()
    br = max(int(total_rows), 1).bit_length()
    bh = max(int(head_kv), 1).bit_length()
    bc = max(int(q_cap), 1).bit_length() + 1
    block = 1 << max(int(n_rows) - 1, 1).bit_length()
    bi = block.bit_length()
    s_q = bi
    s_r = s_q + bq
    s_h = s_r + br
    s_c = s_h + bh
    return bc + bh + br + bq + bi <= _LPT_KEY_BITS, block, ((1 << bc) - 1, s_c, s_h, s_r, s_q)


def workspace(
    metadata,
    *,
    device: torch.device,
    head_kv: int,
    total_q: int,
    topk: int,
    total_rows: int,
    qhead_per_kv: int,
    page_size: int,
) -> tuple:
    """Return (row_ptr, q_indices, schedule) cached on the step metadata and reused for the same geometry."""
    key = (device, head_kv, total_q, topk, total_rows, qhead_per_kv)
    cached = metadata._msa_csr_workspace
    if cached is None or cached[0] != key:
        model, schedule_type = _schedule_parts()
        target = target_q_per_cta(
            model.balanced_target_q_per_cta(
                total_q=total_q,
                topk=topk,
                blk_kv=page_size,
                head_kv=head_kv,
                qhead_per_kv=qhead_per_kv,
                device=device,
            ),
            qhead_per_kv,
        )
        capacity = model.flat_schedule_capacity(
            total_rows=total_rows,
            total_q=total_q,
            topk=topk,
            head_kv=head_kv,
            target_q_per_cta=target,
        )
        q_indices = torch.empty((head_kv, total_q * topk), dtype=torch.int32, device=device)
        schedule = schedule_type(
            enabled=True,
            scheduler_metadata=torch.empty((capacity, 6), dtype=torch.int32, device=device),
            work_count=torch.empty((1,), dtype=torch.int32, device=device),
            qsplit_indices=torch.empty_like(q_indices),
            split_counts=torch.empty((total_q, head_kv), dtype=torch.int32, device=device),
            target_q_per_cta=target,
        )
        row_ptr = torch.empty((head_kv, total_rows + 1), dtype=torch.int32, device=device)
        cached = (key, row_ptr, q_indices, schedule)
        metadata._msa_csr_workspace = cached
    return cached[1:]


def _lpt_reorder(ext, schedule, fits: bool, block: int, key: tuple) -> None:
    """Reorder a built schedule into LPT order with the C++ sort, else the Triton sort, else leave it."""
    md = schedule.scheduler_metadata
    if not fits:
        return
    if ext.run_lpt_reorder(md, schedule.work_count, *key):
        return
    if block > _LPT_MAX_ROWS:
        return
    out = torch.empty_like(md)
    _triton_lpt_sort()[(1,)](
        md,
        out,
        schedule.work_count,
        int(md.shape[0]),
        *key,
        BLOCK=block,
        num_warps=16 if block >= 8192 else 8,
    )
    md.copy_(out)


def build(
    q2k: torch.Tensor,
    cu_q: torch.Tensor,
    cu_kv: torch.Tensor,
    *,
    page_size: int,
    max_seqlen_k: int,
    max_seqlen_q: int,
    total_rows: int,
    qhead_per_kv: int,
    metadata,
) -> tuple:
    """Build the LPT-ordered k2q CSR worklist of `q2k` ([KV heads, queries, top-k] int32)."""
    head_kv, total_q, topk = (int(x) for x in q2k.shape)
    row_ptr, q_indices, schedule = workspace(
        metadata,
        device=q2k.device,
        head_kv=head_kv,
        total_q=total_q,
        topk=topk,
        total_rows=total_rows,
        qhead_per_kv=qhead_per_kv,
        page_size=page_size,
    )
    args = (
        q2k,
        cu_q,
        cu_kv,
        row_ptr,
        q_indices,
        schedule.scheduler_metadata,
        schedule.work_count,
        schedule.qsplit_indices,
        schedule.split_counts,
        topk,
        page_size,
        total_rows,
        (max(int(max_seqlen_k), page_size) + page_size - 1) // page_size,
        schedule.target_q_per_cta,
        schedule.work_capacity,
        int(max_seqlen_q),
    )
    fits, block, key = _lpt_key(
        int(schedule.scheduler_metadata.shape[0]),
        int(schedule.target_q_per_cta),
        total_q * topk,
        total_rows,
        head_kv,
    )
    ext = extension()
    if fits and ext.run_build_k2q_csr_lpt_fused(*args, *key):
        return row_ptr, q_indices, schedule
    if ext.run_build_k2q_csr_lpt_persist(*args):
        return row_ptr, q_indices, schedule
    ext.run_build_k2q_csr_with_schedule(*args)
    _lpt_reorder(ext, schedule, fits, block, key)
    return row_ptr, q_indices, schedule
