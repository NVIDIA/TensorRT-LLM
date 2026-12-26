# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV-length add after a one-row-a-request MTP draft step and the QSA row mapping over the
new lengths, in one launch.

The draft loop otherwise runs `kv_lens_cuda[:n] += 1` and then `on_update_kv_lens()`'s
`triton_qsa_decode_token_mapping`. After the last draft step no draft step reads the mapping, so
the launch writes only the lengths. `DraftStepAdvance` is the `QsaRuntimePolicy.draft_step_advance`
hook that calls it.

The mapping arithmetic is that of the shared `_qsa_decode_token_mapping_kernel`
(`attention/backends/sparse/qsa/kernels.py`). This kernel also writes the lengths and waits on its
PDL predecessor, and it skips the mapping on the last draft step.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

#: Requests a program covers; one specialization serves every decode graph batch size.
BLOCK = 256
#: Launched as a PDL dependent of the draft sampler (every served arch is sm_90 or later).
_PDL = bool(get_env_enable_pdl())


@triton.jit(do_not_specialize=["num_rows"])
def _draft_step_advance_kernel(
    kv_lens,
    seq_lens,
    request_indices,
    logical_positions,
    sequence_lengths,
    visible_blocks,
    num_rows,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WRITE_MAP: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < num_rows
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    kv_len = tl.load(kv_lens + offsets, mask=valid, other=0) + 1
    tl.store(kv_lens + offsets, kv_len, mask=valid)
    if WRITE_MAP:
        cached_lens = kv_len - tl.load(seq_lens + offsets, mask=valid, other=0)
        tl.store(request_indices + offsets, offsets, mask=valid)
        tl.store(logical_positions + offsets, cached_lens.to(tl.int64), mask=valid)
        tl.store(sequence_lengths + offsets, kv_len, mask=valid)
        tl.store(
            visible_blocks + offsets,
            ((cached_lens + 1) // COMPRESS_RATIO).to(tl.int32),
            mask=valid,
        )


def _spec(n: int, refresh: bool) -> dict:
    return dict(n=n, refresh=refresh)


class QsaDraftStepAdvance(OpWrapper):
    """`qsa_draft_step_advance(kv_lens, seq_lens, mapping, compress_ratio, refresh_mapping)`, in
    place, for one row a request (`N = kv_lens.numel()` requests):

    - `kv_lens` `[N]` int32: `kv_lens += 1`;
    - with `refresh_mapping`, `mapping = (request_indices, logical_positions, sequence_lengths,
      visible_blocks)` (int32, int64, int32, int32, at least `N` long): row `i`'s request `i`,
      logical position `kv_lens[i] - seq_lens[i]`, KV length `kv_lens[i]` and visible-block count
      `(logical + 1) // compress_ratio`, over the new lengths. Without it, `mapping` is not read
      or written.

    Bitwise `kv_lens += 1` followed by `triton_qsa_decode_token_mapping`. Inputs are non-negative
    KV lengths of at least `seq_lens`, so the floor division matches the shared kernel's."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP3 draft step 1 of 3 at c1: one request, the mapping rebuilt", spec=_spec(1, True)),
        Cell(why="the last draft step: lengths only, the mapping left as it is", spec=_spec(4, False)),
        Cell(why="two programs: 300 requests, the mapping rebuilt", spec=_spec(300, True)),
    )  # fmt: skip

    note = """
    Source: one Triton kernel (`_draft_step_advance_kernel`), grid `ceil(N / 256)`; the request
    count is a runtime argument, `refresh_mapping` a constexpr (two compiles); integer arithmetic.
    With PDL (`TRTLLM_ENABLE_PDL`, on by default) the kernel waits on its predecessor before any load.
    """

    def __call__(self, kv_lens, seq_lens, mapping, compress_ratio: int, refresh_mapping: bool):
        rows = kv_lens.numel()
        if rows == 0:
            return
        _draft_step_advance_kernel[(triton.cdiv(rows, BLOCK),)](
            kv_lens,
            seq_lens,
            *mapping,
            rows,
            COMPRESS_RATIO=compress_ratio,
            BLOCK_SIZE=BLOCK,
            WRITE_MAP=bool(refresh_mapping),
            USE_PDL=_PDL,
            num_warps=4,
            launch_pdl=_PDL,
        )

    def reference(self, kv_lens, seq_lens, mapping, compress_ratio: int, refresh_mapping: bool):
        kv_lens += 1
        if not refresh_mapping:
            return
        rows = kv_lens.numel()
        request_indices, logical_positions, sequence_lengths, visible_blocks = mapping
        cached = kv_lens.to(torch.int64) - seq_lens[:rows].to(torch.int64)
        request_indices[:rows] = torch.arange(
            rows, dtype=request_indices.dtype, device=kv_lens.device
        )
        logical_positions[:rows] = cached
        sequence_lengths[:rows] = kv_lens
        visible_blocks[:rows] = torch.div(cached + 1, compress_ratio, rounding_mode="floor").to(
            visible_blocks.dtype
        )

    def is_valid(self, kv_lens, seq_lens, mapping, compress_ratio: int, refresh_mapping: bool):
        rows = kv_lens.numel()
        assert kv_lens.dim() == 1 and kv_lens.is_contiguous() and kv_lens.dtype == torch.int32
        assert compress_ratio > 0
        if not refresh_mapping:
            return
        assert seq_lens.dtype == torch.int32 and seq_lens.numel() >= rows
        dtypes = (torch.int32, torch.int64, torch.int32, torch.int32)
        assert len(mapping) == 4
        for t, dt in zip(mapping, dtypes):
            assert t.dtype == dt and t.is_contiguous() and t.numel() >= rows, (t.dtype, t.numel())


qsa_draft_step_advance = QsaDraftStepAdvance()


class DraftStepAdvance:
    """The engine's `QsaRuntimePolicy.draft_step_advance` hook: on a generation-only draft step
    with one row a request, runs `qsa_draft_step_advance` over the metadata's buffers and returns
    True; anything else returns False and keeps the engine's statements."""

    def __call__(self, metadata, batch_size: int, *, refresh_mapping: bool) -> bool:
        md = metadata
        if not (0 < batch_size == md.num_seqs == md.num_tokens) or md.num_contexts != 0:
            return False
        kv_lens = md.kv_lens_cuda[:batch_size]
        if kv_lens.dtype != torch.int32 or not kv_lens.is_contiguous():
            return False
        mapping = (
            md.qsa_req_idx_per_token,
            md.qsa_logical_positions,
            md.qsa_sequence_lengths,
            md.qsa_visible_blocks,
        )
        seq_lens = md.seq_lens_cuda[:batch_size]
        if refresh_mapping:
            # the native mapping reads the runtime view: it must be these lengths
            runtime = getattr(md, "kv_lens_cuda_runtime", None)
            if runtime is None or runtime.data_ptr() != kv_lens.data_ptr():
                return False
            if seq_lens.dtype != torch.int32 or tuple(t.dtype for t in mapping) != (
                torch.int32,
                torch.int64,
                torch.int32,
                torch.int32,
            ):
                return False
        qsa_draft_step_advance(
            kv_lens, seq_lens, mapping, md.sparse_metadata_params.compress_ratio, refresh_mapping
        )
        return True
