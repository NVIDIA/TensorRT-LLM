# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M BF16 projections on FlashInfer's SM10x low-M CuTe DSL GEMMs, by a measured table per GPU."""

from __future__ import annotations

import functools
import os
from typing import Dict, Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._utils import get_sm_version

#: (N, K) -> ((largest M, kernel, tactic), ...) in ascending M; the first row whose M bound covers the call
#: wins, and a shape or M past the last bound takes cuBLAS. Kernels and their tactics:
#:
#: * ``"direct"`` -- ``dense_bf16_gemm_direct`` (SIMT, register-prefetched weight): ``(block_size,
#:   outputs_per_block, rows_per_block)``, or ``(block_size, outputs_per_block)`` for a row tile of the
#:   whole M. Compiled per row tile.
#: * ``"splitk"`` -- ``dense_bf16_gemm_sm100_splitk`` (tcgen05, K split over a cluster, reduced through
#:   distributed shared memory): ``(mma_m, mma_n, split_k, ab_stages)``; M <= 32.
#: * ``"wsplitk"`` -- ``dense_bf16_gemm_warp_splitk`` (warp MMAs, K split over the four compute warps of a
#:   CTA): ``(output_tile, token_tile, k_tile, stages, b_loader_warps)``; M <= 32.
#: * ``"splitkc"`` -- ``kernels/gemm/splitk_chunked``: the cluster split-K kernel on front-heavy K chunks,
#:   with token tiles up to 128 rows over any M: ``(mma_m, mma_n, split_k, ab_stages)``.
#: * ``"tgv"`` -- ``kernels/gemm/tgv_gemm``: FlashInfer's TGV GEMM, the whole K per (2-)CTA tile over any M:
#:   ``(cta_m, cta_n, ab_stages, use_2cta)``.
#: * ``"cublas"`` -- ``torch.nn.functional.linear``, for a range between kernel rows.
#:
#: Every kernel accumulates in FP32 and rounds once to BF16.
Choices = Dict[Tuple[int, int], Tuple[Tuple[int, str, tuple], ...]]

#: B200 (sm_100), measured per M against cuBLAS (cold L2, graph replay): every row beat cuBLAS by 0.7 to
#: 3.0 us.
_CHOICES_SM100: Choices = {
    # KDA [f_a | g_a | b] (128 + 128 + 16 local heads), the gate path of every KDA layer.
    (272, 4096): (
        (1, "direct", (256, 2, 1)),
        (2, "direct", (256, 2, 2)),
        (4, "direct", (256, 1, 4)),
        (8, "direct", (64, 1, 8)),
        (12, "direct", (128, 2, 4)),
        (32, "splitk", (64, 8, 4, 11)),
    ),
    # KDA o_proj, row-parallel: 16 local heads x 128 -> hidden.
    (4096, 2048): (
        (2, "direct", (64, 2, 2)),
        (4, "splitk", (128, 8, 2, 6)),
        (8, "splitk", (64, 8, 1, 10)),
        (16, "splitk", (64, 16, 1, 9)),
        (32, "splitk", (64, 32, 1, 9)),
    ),
    # Indexer [k | compress gate | head weights] (128 + 128 + 32), replicated.
    (288, 4096): (
        (1, "direct", (256, 2, 1)),
        (2, "direct", (256, 2, 2)),
        (4, "direct", (128, 1, 4)),
        (8, "direct", (64, 1, 8)),
        (12, "direct", (128, 2, 4)),
        (32, "splitk", (64, 8, 4, 11)),
    ),
    # MLA [q_a | kv_a] (1536 + 512), replicated, on its dequantized BF16 copy.
    (2048, 4096): (
        (1, "direct", (256, 2, 1)),
        (2, "direct", (128, 2, 2)),
        (8, "splitk", (128, 8, 4, 6)),
        (16, "splitk", (64, 16, 2, 10)),
        (32, "splitk", (64, 32, 2, 9)),
    ),
    # MLA o_proj, row-parallel: 16 local heads x 256 -> hidden, dequantized BF16 copy.
    (4096, 4096): (
        (1, "direct", (256, 2, 1)),
        (8, "splitk", (64, 8, 2, 11)),
        (16, "splitk", (64, 16, 2, 11)),
        (32, "splitk", (64, 32, 2, 9)),
    ),
    # LM head, vocabulary-parallel: 154880 / 4 rows. The MTP draft heads run 1 row, verify 4 per request.
    (38720, 4096): (
        (1, "direct", (128, 1, 1)),
        (2, "direct", (128, 2, 2)),
        (8, "splitk", (128, 8, 2, 6)),
        (16, "splitk", (64, 16, 1, 11)),
    ),
    # Indexer wq_b (32 heads x 128) and MLA q_b (16 local heads x 256): both q_lora -> 4096.
    (4096, 1536): (
        (8, "splitk", (64, 8, 1, 12)),
        (16, "splitk", (64, 16, 1, 11)),
        (32, "splitk", (64, 32, 1, 9)),
    ),
}

#: GB300 (sm_103), measured per M (cold weights, CUDA-graph replay, PDL; back to back and behind a producer
#: kernel). A row replaced the C10 choice or cuBLAS where it was faster in both.
_CHOICES_SM103: Choices = {
    # KDA [q | k | v | f_a | g_a | b] (layers/kda.py's fused input projection of generation rows).
    (6416, 4096): (
        (8, "wsplitk", (16, 8, 256, 6, 2)),
        (16, "wsplitk", (16, 16, 128, 8, 2)),
        (32, "tgv", (64, 32, 11, True)),
        (48, "tgv", (64, 48, 10, True)),
        (64, "tgv", (64, 64, 9, True)),
    ),
    # KDA [q | k | v] (3 x 16 local heads x 128) alone.
    (6144, 4096): (
        (8, "wsplitk", (32, 8, 128, 10, 2)),
        (16, "wsplitk", (32, 16, 128, 8, 2)),
        (32, "splitk", (64, 32, 1, 9)),
        (48, "tgv", (64, 48, 10, True)),
    ),
    # KDA [f_a | g_a | b] (128 + 128 + 16 local heads).
    (272, 4096): (
        (4, "direct", (256, 1)),
        (32, "wsplitk", (16, 8, 256, 16, 2)),
        (48, "splitkc", (64, 24, 3, 9)),
        (64, "splitkc", (64, 16, 4, 10)),
        (96, "splitkc", (64, 24, 3, 9)),
        (128, "splitkc", (64, 32, 3, 8)),
    ),
    # KDA o_proj and the MTP eh_proj (row-parallel 4096 x 2048).
    (4096, 2048): (
        (8, "wsplitk", (32, 8, 128, 15, 2)),
        (16, "wsplitk", (32, 16, 256, 7, 2)),
        (32, "splitk", (64, 32, 1, 9)),
    ),
    # Indexer [k | compress gate | head weights] (128 + 128 + 32), replicated.
    (288, 4096): (
        (6, "direct", (256, 1)),
        (32, "wsplitk", (16, 8, 256, 16, 2)),
        (48, "splitkc", (64, 24, 3, 9)),
        (64, "splitkc", (64, 16, 4, 10)),
        (96, "splitkc", (64, 24, 3, 9)),
        (128, "splitkc", (64, 32, 3, 8)),
    ),
    # MLA [q_a | kv_a | indexer k | gate | weights] (1536 + 512 + 288) on the BF16 copies: layers/mla.py's
    # fused input projection of generation rows.
    (2336, 4096): (
        (1, "wsplitk", (16, 8, 256, 16, 1)),
        (8, "splitkc", (64, 8, 3, 12)),
        (16, "splitkc", (64, 16, 3, 10)),
        (24, "splitkc", (64, 24, 3, 9)),
        (32, "splitkc", (64, 32, 3, 8)),
        (40, "splitkc", (64, 40, 3, 7)),
        (48, "splitkc", (64, 48, 3, 7)),
        (56, "splitkc", (64, 56, 2, 7)),
        (64, "tgv", (64, 32, 11, True)),
        (96, "tgv", (64, 48, 10, True)),
        (128, "tgv", (64, 64, 9, True)),
    ),
    # MLA [q_a | kv_a] (1536 + 512), replicated, on its dequantized BF16 copy.
    (2048, 4096): (
        (8, "wsplitk", (16, 8, 256, 15, 2)),
        (16, "wsplitk", (32, 8, 256, 11, 2)),
        (32, "wsplitk", (32, 16, 256, 9, 2)),
        (48, "splitkc", (64, 48, 3, 7)),
        (64, "splitkc", (64, 32, 2, 9)),
        (80, "splitkc", (64, 40, 2, 8)),
        (96, "splitkc", (64, 48, 2, 7)),
        (112, "splitkc", (64, 56, 2, 7)),
    ),
    # MLA o_proj, row-parallel: 16 local heads x 256 -> hidden, dequantized BF16 copy.
    (4096, 4096): (
        (8, "wsplitk", (32, 8, 256, 11, 2)),
        (16, "wsplitk", (32, 16, 256, 9, 2)),
        (24, "splitkc", (64, 24, 2, 10)),
        (32, "splitk", (64, 32, 2, 9)),
        (40, "splitkc", (64, 40, 2, 8)),
        (48, "splitkc", (64, 48, 2, 7)),
    ),
    # Indexer wq_b (32 heads x 128) and MLA q_b (16 local heads x 256): both q_lora -> 4096.
    (4096, 1536): (
        (8, "wsplitk", (32, 8, 256, 6, 2)),
        (16, "wsplitk", (32, 16, 256, 6, 2)),
        (32, "splitk", (64, 32, 1, 9)),
    ),
    # LM head, vocabulary-parallel: 154880 / 4 rows. The target head of a verify runs 4 rows per
    # request; 1 and 2 rows (a BF16 draft head) keep the sm_100 rows.
    (38720, 4096): (
        (1, "direct", (128, 1, 1)),
        (2, "direct", (128, 2, 2)),
        (8, "wsplitk", (16, 8, 256, 2, 2)),
        (16, "wsplitk", (32, 16, 256, 2, 2)),
        (32, "splitk", (128, 32, 1, 5)),
    ),
}

_CHOICES_BY_SM: Dict[int, Choices] = {100: _CHOICES_SM100, 103: _CHOICES_SM103}

#: ``TRTLLM_GLM53_GB300_GEMMS=0`` keeps a GB300 on the B200 table and the target's other decode GEMM
#: choices of B200 (``gb300_gemms``).
GB300_GEMMS_ENV = "TRTLLM_GLM53_GB300_GEMMS"


@functools.cache
def gb300_gemms() -> bool:
    """Whether the decode GEMMs take their GB300 forms: an sm_103 device, ``TRTLLM_GLM53_GB300_GEMMS``
    unset or 1. The layers read it for their fused projections, the router for its split-K kernel."""
    return get_sm_version() == 103 and os.environ.get(GB300_GEMMS_ENV, "1") == "1"


def _device_table() -> Choices:
    sm = get_sm_version()
    if sm == 103 and not gb300_gemms():
        sm = 100
    return _CHOICES_BY_SM.get(sm, {})


#: The kernels read their operands with 32-byte vector loads; other starts take cuBLAS.
_ALIGN = 32


def low_m_choice(m: int, n: int, k: int, sm: Optional[int] = None) -> Optional[Tuple[str, tuple]]:
    """``(kernel, tactic)`` for an ``[m, k] x [n, k]^T`` product with the table of ``sm`` (by default
    the device's, see ``gb300_gemms``), or None for cuBLAS.

    A direct tactic with a row tile ``(block_size, outputs_per_block, rows_per_block)`` serves only an M
    that its row tile divides; otherwise the next row of the table is tried.
    """
    table = _device_table() if sm is None else _CHOICES_BY_SM.get(sm, {})
    for bound, kernel, tactic in table.get((n, k), ()):
        if m > bound:
            continue
        if kernel == "direct":
            if len(tactic) == 2:
                tactic = (*tactic, m)
            if tactic[2] > m or m % tactic[2] or n % tactic[1]:
                continue
        if kernel == "cublas":
            return None
        return kernel, tactic
    return None


def _launch(kernel: str, tactic: tuple, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Run ``(kernel, tactic)`` into a new ``[M, N]`` BF16 tensor."""
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    pdl = get_env_enable_pdl()
    w_t = weight.t()
    if kernel == "direct":
        from flashinfer.gemm.kernels.dense_bf16_gemm_direct import DirectTactic, run_direct_dense

        return run_direct_dense(x, w_t, out, pdl, DirectTactic(*tactic))
    if kernel == "splitk":
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            run_splitk_dense,
        )

        return run_splitk_dense(x, w_t, None, out, pdl, SplitKTactic(*tactic))
    if kernel == "wsplitk":
        from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            run_warp_splitk_dense,
        )

        return run_warp_splitk_dense(x, w_t, out, pdl, WarpSplitKTactic(*tactic))
    if kernel == "splitkc":
        from ...kernels.gemm.splitk_chunked import run_chunked_splitk

        return run_chunked_splitk(x, w_t, out, pdl, tactic)
    if kernel == "tgv":
        from ...kernels.gemm.tgv_gemm import run_tgv

        return run_tgv(x, w_t, out, pdl, tactic)
    raise ValueError(f"unknown low-M kernel {kernel!r}")


class LowMBf16Gemm(OpWrapper):
    """``x @ weight.T`` for BF16 ``x [M, K]`` and ``weight [N, K]``, FP32 accumulation rounded once.

    Takes the low-M kernel at the tactic ``low_m_choice`` names for the device, and
    ``torch.nn.functional.linear`` (cuBLAS) for any shape or M the table does not cover, or
    operands that are not contiguous and 32-byte aligned, so it is safe on every call.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="KDA fused input projection, verify of one request", spec=dict(m=4, n=6416, k=4096)
        ),
        Cell(why="KDA fused input projection, six requests", spec=dict(m=24, n=6416, k=4096)),
        Cell(why="KDA [f_a | g_a | b], verify of 24 requests", spec=dict(m=96, n=272, k=4096)),
        Cell(why="KDA [f_a | g_a | b], MTP-3 verify of one request", spec=dict(m=4, n=272, k=4096)),
        Cell(why="KDA [f_a | g_a | b], verify of eight requests", spec=dict(m=32, n=272, k=4096)),
        Cell(why="KDA [q | k | v], verify of one request", spec=dict(m=4, n=6144, k=4096)),
        Cell(why="KDA [q | k | v], twelve requests", spec=dict(m=48, n=6144, k=4096)),
        Cell(why="KDA o_proj, one request", spec=dict(m=4, n=4096, k=2048)),
        Cell(why="KDA o_proj, eight requests", spec=dict(m=32, n=4096, k=2048)),
        Cell(why="indexer [k | gate | weights], MTP draft row", spec=dict(m=1, n=288, k=4096)),
        Cell(why="indexer [k | gate | weights], one request", spec=dict(m=4, n=288, k=4096)),
        Cell(why="indexer [k | gate | weights], 16 requests", spec=dict(m=64, n=288, k=4096)),
        Cell(why="indexer wq_b, one request", spec=dict(m=4, n=4096, k=1536)),
        Cell(why="indexer wq_b, eight requests", spec=dict(m=32, n=4096, k=1536)),
        Cell(why="MLA fused input projection, MTP draft row", spec=dict(m=1, n=2336, k=4096)),
        Cell(why="MLA fused input projection, one request", spec=dict(m=4, n=2336, k=4096)),
        Cell(why="MLA fused input projection, 24 requests", spec=dict(m=96, n=2336, k=4096)),
        Cell(why="MLA [q_a | kv_a], one request", spec=dict(m=4, n=2048, k=4096)),
        Cell(why="MLA [q_a | kv_a], 24 requests", spec=dict(m=96, n=2048, k=4096)),
        Cell(why="MLA o_proj, one request", spec=dict(m=4, n=4096, k=4096)),
        Cell(why="MLA o_proj, MTP draft row", spec=dict(m=1, n=4096, k=4096)),
        Cell(why="MLA o_proj, ten requests", spec=dict(m=40, n=4096, k=4096)),
        Cell(why="LM head shard, MTP draft row", spec=dict(m=1, n=38720, k=4096)),
        Cell(why="LM head shard, verify of one request", spec=dict(m=4, n=38720, k=4096)),
        Cell(why="LM head shard, verify of six requests", spec=dict(m=24, n=38720, k=4096)),
        Cell(
            why="LM head shard beyond the table (64 rows): cuBLAS", spec=dict(m=64, n=38720, k=4096)
        ),
        Cell(why="a shape outside the table: cuBLAS", spec=dict(m=4, n=5120, k=4096)),
    )

    note = """
    The first call of a (kernel, tactic) compiles the CuTe DSL kernel (the direct kernel per
    row tile as well), which takes up to seconds; ``precompile`` makes those calls for the
    model's weights at load, so no context chunk or draft pass compiles one while serving. The
    output is allocated per call, which inside a capture is the graph pool's stable address.
    PDL follows ``TRTLLM_ENABLE_PDL``. The table is the device's: sm_100 and sm_103 have their
    own (``TRTLLM_GLM53_GB300_GEMMS=0`` gives sm_103 the sm_100 one); other devices take cuBLAS.
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # The kernels take DLPack views, which refuse tensors that require grad (parameters).
        weight = weight.detach()
        m, k = x.shape
        n = weight.shape[0]
        choice = (
            low_m_choice(m, n, k)
            if x.is_contiguous()
            and weight.is_contiguous()
            and x.data_ptr() % _ALIGN == 0
            and weight.data_ptr() % _ALIGN == 0
            else None
        )
        if choice is None:
            return torch.nn.functional.linear(x, weight)
        return _launch(*choice, x, weight)

    def precompile(self, weights: Iterable[torch.Tensor]) -> int:
        """Compile every kernel this op launches for the shapes of ``weights``: one call on zeros per
        row count up to the last M of each shape's table row, since the direct kernel compiles per
        row tile and the others per tactic. Returns the number of shapes; run it outside CUDA-graph
        capture."""
        table = _device_table()
        done = set()
        for weight in weights:
            n, k = weight.shape
            rows = max((bound for bound, _, _ in table.get((n, k), ())), default=0)
            if rows == 0 or (n, k, weight.device) in done:
                continue
            done.add((n, k, weight.device))
            x = torch.zeros((rows, k), dtype=weight.dtype, device=weight.device)
            for m in range(1, rows + 1):
                self(x[:m], weight)
        if done:
            torch.cuda.synchronize()
        return len(done)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        # Non-contiguous operands fall back to cuBLAS rather than reach the kernels, which
        # assume row-major x and the stored [N, K] weight.
        assert x.dim() == 2 and weight.dim() == 2 and x.shape[1] == weight.shape[1]
        assert x.dtype == weight.dtype == torch.bfloat16


low_m_bf16_gemm = LowMBf16Gemm()
