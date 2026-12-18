# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode chain's MLA attention: split-KV kernel and LSE reduction (``kernels/mla/mla_decode_fgs``)."""

import math
from typing import Dict, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from tensorrt_llm._torch.attention.kernels.blackwell.mla.mla_helpers import MAX_SPLITS
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...fgs import SPIN_LIMIT
from ...kernels.mla.mla_decode_fgs import LATENT_DIM, LSE_TMA_SPLITS, ROPE_DIM, KimiK3MlaDecodeFgs

# The runner's default tactic: mma_qk / mma_pv tilers, non-persistent grid.
_MMA_QK_TILER = (128, 128)
_MMA_PV_TILER = (128, 256)
_CHAIN_ROWS = (1, 2, 4, 8, 16, 32, 64)


def reduction_rows(batch: int) -> int:
    """Head rows per CTA of the reduction: 1 below 8 decode rows, 2 below 16, else 4 (bit-identical output)."""
    return 1 if batch < 8 else 2 if batch < 16 else 4


def pool_views(kv_pool: torch.Tensor):
    """``([page_size, 512, pages], [page_size, 64, pages])`` views of a dense ``[pages, 1, page_size, 1, >= 576]``
    latent pool: the decode kernel's latent and rope operands."""
    pages = kv_pool[:, 0, :, 0, : LATENT_DIM + ROPE_DIM]
    return pages[..., :LATENT_DIM].permute(1, 2, 0), pages[..., LATENT_DIM:].permute(1, 2, 0)


def _dynamic(t: torch.Tensor, leading: int, align: int = 16):
    return from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=leading)


# (page_size, heads, workspace, planned splits, reduction rows, device) -> compiled split-KV + reduction.
_COMPILED: Dict[tuple, object] = {}


def _compile(key: tuple, q_latent, q_rope, c_latent, c_rope, page_table, o, lse, split_ws, split_kv, kv_lens, plan,
             scale, stream):  # fmt: skip
    page_size, heads, _, var_split, red_rows, _ = key
    clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
    mla = KimiK3MlaDecodeFgs(
        cutlass.Float32, cutlass.Float32, _MMA_QK_TILER, _MMA_PV_TILER, clusters, page_size, 0.0, False, True,
        var_split, num_heads=heads, seq_len_q=1, reducer_max_splits=MAX_SPLITS if var_split else LSE_TMA_SPLITS,
        fgs_consumer=True, fgs_producer=True, fgs_reduction=True, fgs_red_rows=red_rows, fgs_rows_check="tma",
        fgs_lse_check="tma" if var_split else "sw", fgs_q_pace="try", fgs_store="tma",
        spin_limit=SPIN_LIMIT,
    )  # fmt: skip
    o_ct = (
        from_dlpack(o, assumed_align=16)
        .mark_layout_dynamic(leading_dim=1)
        .mark_compact_shape_dynamic(mode=1, stride_order=(3, 2, 0, 1), divisibility=8)
    )
    return cute.compile(
        mla.run_fgs,
        _dynamic(q_latent, 1), _dynamic(q_rope, 1), _dynamic(c_latent, 1), _dynamic(c_rope, 1),
        _dynamic(page_table, 0), o_ct, _dynamic(lse, 0),
        None if split_ws is None else from_dlpack(split_ws, assumed_align=32).mark_layout_dynamic(),
        split_kv, from_dlpack(kv_lens, assumed_align=16).mark_layout_dynamic(), None, None,
        None if plan is None else from_dlpack(plan, assumed_align=4).mark_layout_dynamic(),
        cutlass.Float32(scale), cutlass.Float32(1.0), None, stream,
        options="--opt-level 2",
    )  # fmt: skip


class MlaDecodeFgs(OpWrapper):
    """Write ``out[b, h * 512:(h + 1) * 512] = softmax(q . K^T * softmax_scale) V`` for request ``b`` and head
    ``h``, over the first ``kv_lens[b]`` latent rows of its pages: ``q = fused_q[b, h]`` (576 wide), ``K`` the whole
    cache row ``[latent 512 | rope 64]``, ``V`` its latent part; returns ``out``.

    ``fused_q`` [B, H, 576] and ``out`` [B, H * 512] are FGS slots; ``kv_pool`` is the layer's dense pool
    ``[pages, 1, page_size, 1, >= 576]``, ``page_table`` ``[max_blocks, B]`` int32 (any column stride), ``kv_lens``
    int32 [B]. ``split_workspace`` (uint8) and ``lse`` (fp32 ``[H, 1, B]`` view of the workspace's LSE region) hold
    the split partials; ``plan`` is this step's per-request split counts (``mla_split_kv_plan``); ``split_kv`` the
    tactic's split slots. ``split_workspace`` None runs one split per request.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"decode chain, B={b}, 8K KV, 96 heads, planned splits, reduction rows {reduction_rows(b)}",
                spec=dict(kv_lens=(8193,) * b, page_size=64),
            )
            for b in _CHAIN_ROWS
        ),
        Cell(
            why="ragged KV lengths: requests with one split store their output directly",
            spec=dict(kv_lens=tuple(1 + (977 * i) % 8193 for i in range(16)), page_size=64),
        ),
        Cell(
            why="one long and short requests at 2 decode rows",
            spec=dict(kv_lens=(65537, 130), page_size=64),
        ),
        *(
            Cell(
                why=f"{p}-token pages, B=4",
                spec=dict(kv_lens=(8193, 4097, 129, 64), page_size=p),
            )
            for p in (32, 128)
        ),
    )
    note = """
    The runner's default tactic (``CuteDSLNVMlaDecodeBlackwellRunner.default_tactic``: QK tile 128 x 128, PV tile
    128 x 256, non-persistent) built with the decode chain's FGS roles. Launched with PDL and no
    ``griddepcontrol.wait``: Q is TMA-loaded with report_valid and re-issued by an idle warp while it holds the bf16
    -0.0 sentinel; the current cache row of each request is TMA-checked before its KV tile loads; the split kernel
    publishes the partial LSE last (release), the reduction TMA-loads the LSE entries with report_valid (fp32 -0.0)
    and stores its output by TMA with -0.0 as +0.0. The caller arms the current cache rows (``mla_fill_rows_sentinel``)
    and the partial LSE entries (``mla_fill_lse_sentinel``) before the step. The reduction sums every element over the
    splits in order, so its head-rows-per-CTA choice (by batch) does not change the output. Fixed one query token.
    """

    def __call__(
        self,
        fused_q: torch.Tensor,
        out: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        split_workspace: Optional[torch.Tensor],
        lse: torch.Tensor,
        split_kv: int,
        plan: Optional[torch.Tensor],
        softmax_scale: float,
    ) -> torch.Tensor:
        if plan is not None and split_kv > LSE_TMA_SPLITS:
            # The reduction's TMA LSE check loads one box of LSE_TMA_SPLITS entries per head.
            raise ValueError(f"planned decode serves split_kv <= {LSE_TMA_SPLITS}, got {split_kv}")
        batch, heads = fused_q.shape[0], fused_q.shape[1]
        q4 = fused_q.view(batch, 1, heads, -1)
        q_latent = q4[..., :LATENT_DIM].permute(2, 3, 1, 0)
        q_rope = q4[..., LATENT_DIM:].permute(2, 3, 1, 0)
        o = out.view(batch, 1, heads, LATENT_DIM).permute(2, 3, 1, 0)
        c_latent, c_rope = pool_views(kv_pool)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        red_rows = reduction_rows(batch) if plan is not None else 1
        key = (
            kv_pool.shape[2],
            heads,
            split_workspace is not None,
            plan is not None,
            red_rows,
            fused_q.device,
        )
        fn = _COMPILED.get(key)
        if fn is None:
            fn = _COMPILED[key] = _compile(
                key, q_latent, q_rope, c_latent, c_rope, page_table, o, lse, split_workspace, split_kv,
                kv_lens, plan, softmax_scale, stream,
            )  # fmt: skip
        if page_table.shape[0] == 1 and page_table.shape[1] == 1:
            # A (1, 1) table has no extent > 1 to deduce the leading dimension from at call time.
            page_table = _dynamic(page_table, 0)
        fn(q_latent, q_rope, c_latent, c_rope, page_table, o, lse, split_workspace, split_kv,
           kv_lens, None, None, plan, softmax_scale, 1.0, None, stream)  # fmt: skip
        return out

    def reference(
        self,
        fused_q: torch.Tensor,
        out: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        split_workspace: Optional[torch.Tensor],
        lse: torch.Tensor,
        split_kv: int,
        plan: Optional[torch.Tensor],
        softmax_scale: float,
    ) -> torch.Tensor:
        """fp32 latent MQA over the pages ``page_table`` names, rounded once to bf16 (``out``, the workspace,
        ``lse``, ``split_kv`` and ``plan`` are not read)."""
        batch, heads, width = fused_q.shape
        page_size = kv_pool.shape[2]
        result = torch.empty(batch, heads, LATENT_DIM, dtype=torch.float32, device=fused_q.device)
        with true_fp32_matmul():
            for b, n in enumerate(kv_lens.tolist()):
                pages = page_table[: math.ceil(n / page_size), b].long()
                rows = kv_pool[pages, 0, :, 0, :width].reshape(-1, width)[:n].float()
                scores = (fused_q[b].float() @ rows.t()) * softmax_scale
                result[b] = scores.softmax(-1) @ rows[:, :LATENT_DIM]
        return result.view(batch, heads * LATENT_DIM).to(fused_q.dtype)

    def is_valid(
        self,
        fused_q: torch.Tensor,
        out: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        split_workspace: Optional[torch.Tensor],
        lse: torch.Tensor,
        split_kv: int,
        plan: Optional[torch.Tensor],
        softmax_scale: float,
    ) -> None:
        assert fused_q.is_contiguous() and fused_q.shape[-1] == LATENT_DIM + ROPE_DIM, (
            "fused_q is a dense [B, H, 576] slot"
        )
        assert kv_lens.data_ptr() % 16 == 0 and page_table.data_ptr() % 16 == 0, (
            "kv_lens and the page table must keep the 16-byte alignment the kernel compiles with"
        )
        assert kv_pool.dtype == torch.bfloat16 and kv_pool.stride(0) == kv_pool[0].numel(), (
            "a dense bf16 per-layer pool"
        )
        assert bool((kv_lens >= 1).all()), "every request attends at least this step's row"
        assert (split_workspace is None) == (plan is None), (
            "the planned split counts select the reduction that reads the workspace"
        )


mla_decode_fgs = MlaDecodeFgs()
