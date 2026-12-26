# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-shaped bf16 projection: one kernel per call, its source picked per (M, N, K).

At decode M a dense bf16 projection streams its weight once, and cuBLAS
reaches only 0.55-0.65 of HBM bandwidth on 0.25-63 MB weights (and ~4.5 us
flat on the small ones). FlashInfer's Blackwell low-M CuTe-DSL kernels -- the
register-prefetch "direct" kernel and the tcgen05 split-K kernel, the two
`flashinfer.mm_bf16(backend="cute-dsl")` dispatches to and
`tensorrt_llm/_torch/modules/low_m_gemm.py` races -- are faster at M <= 32 on
most such shapes. Which one, with which tactic, is a per-(N, K) table measured
per M bucket on GB300 (cold L2, CUDA-graph replay); every shape the table does
not list, and every M above it, stays on the trtllm cuBLASLt op. The rows
are qwen3.8-flash-next-nvfp4's decode projections (hidden 2560) at tp1 and at a
tp4/tep4 rank.

FlashInfer API: ``flashinfer.gemm.kernels.dense_bf16_gemm_direct.run_direct_dense`` and
``flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk.run_splitk_dense``.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from flashinfer.gemm.kernels import dense_bf16_gemm_direct as _fi_direct
from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as _fi_splitk

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS


class _Plan(NamedTuple):
    """`kind` is "direct", "splitk" or "cublas"; `tactic` is the kernel's own tactic tuple."""

    kind: str
    tactic: tuple = ()


def _d(block_size: int, outputs_per_block: int) -> tuple:
    """A direct-kernel choice; rows_per_block is the kernel's default for the runtime M."""
    return ("direct", block_size, outputs_per_block)


def _s(mma_m: int, mma_n: int, split_k: int, ab_stages: int) -> tuple:
    return ("splitk", mma_m, mma_n, split_k, ab_stages)


#: (N, K) -> ((M upper bound, choice), ...) in ascending M. An M above the last
#: bound, and any (N, K) not listed, runs on cuBLAS. Every row below is a
#: qwen3.8-flash-next-nvfp4 decode projection at tp1 or at a tp4/tep4 rank; other
#: shapes are added after measuring them. Each choice beat cublas_mm by >= 5% at the
#: bound's M in a sweep of these shapes (GB300, cold L2, graph replay, pdl off).
#: M=3 uses the M=4 choice, and so on.
_TABLE: dict[tuple[int, int], tuple[tuple[int, tuple], ...]] = {
    # GDN in_qkv: 16 q + 16 k heads x 128, 48 v heads x 128
    (10240, 2560): ((1, _d(64, 1)), (2, _d(64, 2)), (8, _s(128, 8, 1, 6))),
    # GDN in_proj at a tp4/tep4 rank: q|k (4 heads x 128 each), v (12 x 128), z (12 x 128),
    # a, b (12 each) concatenated: 4120 columns.
    (4120, 2560): ((1, _d(64, 1)), (2, _d(64, 2)), (8, _s(64, 8, 2, 10))),
    # Attention input projection at a tp4/tep4 rank: q|gate (6 heads x 256 each), k, v (one
    # KV head x 256 each), the replicated index q|k (5 x 128) and one pad head of 128: 4352.
    (4352, 2560): ((2, _d(64, 2)), (8, _s(64, 8, 2, 10))),
    # Attention o and GDN out at a tp4/tep4 rank (6 q heads x 256 = 12 v heads x 128 = 1536
    # in); M <= 4 go to `bf16_gemv_pdl`, these rows are what this entry runs at the same shape.
    (2560, 1536): ((4, _d(64, 2)), (8, _s(64, 8, 3, 10))),
    # GDN in_z
    (6144, 2560): ((1, _d(64, 1)), (2, _d(64, 2))),
    # GDN in_a / in_b (48 v heads)
    (48, 2560): ((32, _d(64, 1)),),
    # GDN out and attention o: [6144 -> 2560]
    (2560, 6144): (
        (2, _d(256, 2)),
        (8, _s(64, 8, 3, 10)),
        (16, _s(64, 16, 3, 8)),
        (32, _s(64, 32, 3, 8)),
    ),
    # attention q (q and its output gate interleaved per head)
    (12288, 2560): ((2, _d(64, 2)), (4, _s(128, 8, 1, 6)), (8, _s(128, 16, 1, 6))),
    # attention k / v (2 kv heads x 256) and the MoE router (512 experts)
    (512, 2560): ((2, _d(64, 2)), (8, _d(64, 1)), (16, _d(32, 1)), (32, _s(64, 8, 4, 10))),
    # QSA index projection: 4 index heads x 128 + 1 key x 128
    (640, 2560): ((4, _d(64, 1)), (8, _d(32, 1)), (16, _s(64, 8, 4, 10)), (32, _s(64, 16, 4, 8))),
    # shared expert gate_up, and the same with its gate row appended (padded to 1296)
    (1280, 2560): ((2, _d(64, 1)), (4, _d(64, 2)), (8, _s(64, 8, 4, 10))),
    (1296, 2560): ((2, _d(64, 1)), (4, _d(64, 2)), (8, _s(64, 8, 4, 10))),
    # shared expert gate [2560 -> 1]
    (1, 2560): ((32, _d(64, 1)),),
    # the four GDN input projections concatenated (10240 + 6144 + 48 + 48)
    (16480, 2560): ((1, _d(64, 2)),),
    # the attention input projections concatenated: q|gate (12288), k, v (512 each),
    # index (640), zero-padded to 55 heads of 256 (14080)
    (14080, 2560): ((2, _d(64, 2)), (8, _s(128, 8, 1, 6))),
    # PLE value projection (decoder layer 1 only) and MTP fc_h [2560 -> 2560]
    (2560, 2560): ((1, _d(64, 1)), (2, _d(64, 2)), (4, _d(32, 2)), (8, _s(128, 8, 4, 6))),
}
# Measured and left on cuBLAS: (2560, 640) shared-expert down (the direct kernel
# cannot tile K=640; split-K and TGV were within 4% of cuBLAS), the GDN concat
# (16480, 2560) at M >= 2 (direct 3.6-5.3% ahead at M=2 across two sweeps, behind
# from M=4), the attention concat (14080, 2560) at M >= 16, and M >= 64
# everywhere (outside both kernels' M <= 32 policy). Not servable at all: the
# hyper-connection mixer's first projection (fp32 output; both kernels write
# bf16 only) and its up projection [10240, 320] (K=320 tiles neither kernel).


#: Rows a caller may move off cuBLAS on request (`wide`), past `_TABLE`'s bounds: a tep4/tep8 rank's
#: decode projections at 9-32 rows (3-8 requests of four verify rows), on FlashInfer split-K with
#: PDL. Same precision as every branch (another summation order).
WIDE_MAX_ROWS = 32
_WIDE: dict[tuple[int, int], tuple[tuple[int, tuple], ...]] = {
    (4120, 2560): (
        (16, _s(64, 16, 2, 9)),
        (32, _s(64, 32, 2, 8)),
    ),  # GDN in_proj at a tp4/tep4 rank
    (4352, 2560): (
        (16, _s(64, 16, 2, 9)),
        (32, _s(64, 32, 2, 8)),
    ),  # attention input at a tp4/tep4 rank
    (2560, 1536): (
        (16, _s(64, 16, 2, 8)),
        (32, _s(64, 32, 2, 8)),
    ),  # attention o / GDN out at a tp4/tep4 rank
    (2064, 2560): (
        (16, _s(64, 16, 4, 9)),
        (32, _s(64, 32, 2, 8)),
    ),  # GDN in_proj at a tp8/tep8 rank (padded to 16B)
    (2816, 2560): (
        (16, _s(64, 16, 4, 9)),
        (32, _s(64, 32, 2, 8)),
    ),  # attention input at a tp8/tep8 rank
    (2560, 768): (
        (16, _s(64, 16, 2, 8)),
        (32, _s(64, 32, 2, 8)),
    ),  # attention o / GDN out at a tp8/tep8 rank
}


#: Shapes `wide` 2 runs on split-K's own default tactic at every row up to `WIDE_MAX_ROWS`, ahead
#: of `_TABLE`'s rows: the shared expert's gate|up (with or without its gate row), the shape a
#: tep4 rank's measured shared expert ran that way at 4..16 rows (GB300 tep4, against cuBLAS:
#: -0.037 / -0.073 / -0.013 / -0.047 ms a step at 1-4 requests). The table's own rows for it
#: (direct at <= 4 rows, split-K (64, 8, 4, 10) at <= 8) were not measured in a step.
_WIDE_DEFAULT_FIRST = frozenset({(1280, 2560), (1296, 2560)})
_WIDE32_MIN_ROWS = 16


#: Rows `wide` 3 / 4 (= 1 / 2 plus this table) override `_WIDE` with past 16 rows: a tep4 rank's
#: core decode projections at 17..32 rows (five to eight requests of four verify rows), on split-K
#: at one 32-row token tile, no split, nine stages. Shapes not listed here fall through to `wide`
#: 1 / 2 (which serve up to `WIDE_MAX_ROWS` = 32 on split-K's default tactic for `wide` 2).
WIDE32_MAX_ROWS = 32
_WIDE32: dict[tuple[int, int], tuple[tuple[int, tuple], ...]] = {
    (4120, 2560): ((32, _s(64, 32, 1, 9)),),  # GDN in_proj at a tp4/tep4 rank
    (4352, 2560): ((32, _s(64, 32, 1, 9)),),  # attention input at a tp4/tep4 rank
    (2560, 1536): ((32, _s(64, 32, 1, 9)),),  # attention o / GDN out at a tp4/tep4 rank
    (2560, 2560): ((32, _s(64, 32, 2, 8)),),  # MTP fc_h / PLE value (4.01 us vs cuBLAS 5.19 us)
}


#: Opt-in (`tep8_low_m=True`, gated in `modeling.py` by `TRTLLM_QWEN4_EXP_TEP8_GEMV_K768`) M <= 8
#: table entries tuned on GB300 (cold L2 per-layer ring, CUDA-graph ABBA, PDL on):
#: - (2064, 2560) GDN in_proj (36L): split-K (64, 8, 2, 10) at M<=8 (2.78/2.82 us vs 3.16/3.15 us
#:   for split_k=4 -> avoids 4-CTA cluster sync overhead, saving -12..-13.5 us/step).
#: - (2816, 2560) attention in_proj (12+1L): split-K (128, 8, 4, 6) at M<=8 (3.05/3.07 us vs
#:   3.42/3.45 us for (64, 8, 2, 10) and 5.30 us for stock _WIDE).
#: - (2560, 768) attention o / GDN out (48L): direct (32, 2) at M<=4 (modeling.py routes M<=4 to
#:   `bf16_gemv_pdl`), split-K (64, 8, 2, 6) at M<=8 (2.02 us vs 2.18 us for split_k=3).
#: - (2560, 2560) MTP fc_h (3x draft/step) & PLE value: split-K (128, 8, 4, 6) at M=3..8
#:   (2.96 us at M=4 vs 4.39 us direct / 6.99 us cuBLAS; 2.98 us at M=8 vs 3.30 us).
_TEP8_TABLE: dict[tuple[int, int], tuple[tuple[int, tuple], ...]] = {
    (2064, 2560): ((1, _d(64, 1)), (2, _d(64, 2)), (8, _s(64, 8, 2, 10))),
    (2816, 2560): ((1, _d(64, 1)), (2, _d(64, 2)), (8, _s(128, 8, 4, 6))),
    (2560, 768): ((4, _d(32, 2)), (8, _s(64, 8, 2, 6))),
    (2560, 2560): ((1, _d(64, 1)), (2, _d(64, 2)), (8, _s(128, 8, 4, 6))),
}

#: Opt-in (`tep8_low_m=True` with `wide >= 1`) M = 9..32 overrides ahead of `_WIDE` on GB300:
#: - (2816, 2560): split-K (64, 16, 2, 10) at M=9..16 (3.63..3.76 us vs 3.92 us for 9 stages and
#:   5.31..5.40 us in `_WIDE`).
#: - (2560, 768): split-K (64, 16, 1, 8) (no split-K cluster overhead on short K=768: 2.18/2.21 us
#:   vs 2.44/2.45 us for split_k=3 which caused +10 us regression at M=12, and 2.26/2.27 us in `_WIDE`).
#: - (2560, 2560): split-K (64, 16, 2, 10) at M=9..16 (3.46/3.48 us vs cuBLAS 4.91..5.05 us) and
#:   (64, 32, 2, 8) at M=17..32 (3.98..4.01 us vs cuBLAS 5.19 us).
#: (2064, 2560) at M=9..16 keeps stock `_WIDE`'s (64, 16, 4, 9) (3.32 us, consistent across nodes).
_TEP8_WIDE: dict[tuple[int, int], tuple[tuple[int, tuple], ...]] = {
    (2816, 2560): ((16, _s(64, 16, 2, 10)),),
    (2560, 768): ((16, _s(64, 16, 1, 8)),),
    (2560, 2560): ((16, _s(64, 16, 2, 10)), (32, _s(64, 32, 2, 8))),
}


@functools.lru_cache(maxsize=None)
def plan(m: int, n: int, k: int, wide: int = 0, tep8_low_m: bool = False) -> _Plan:
    """The kernel and tactic `LowMBf16Mm` launches for an [M, K] x [K, N] product. `wide` 1 adds
    `_WIDE`'s rows past the table; 2 also runs any other shape of up to `WIDE_MAX_ROWS` rows on
    split-K's own default tactic where that tactic takes it (the shared expert, the PLE
    projections), cuBLAS where it does not, and `_WIDE_DEFAULT_FIRST`'s shapes on that tactic
    ahead of the table. `wide` 3 / 4 override `_WIDE` at 17..`WIDE32_MAX_ROWS` with `_WIDE32`.
    `tep8_low_m=True` enables `_TEP8_TABLE` (M <= 8) and `_TEP8_WIDE` (M = 9..32 under `wide`)."""
    if wide >= 3:
        if _WIDE32_MIN_ROWS < m <= WIDE32_MAX_ROWS:
            for bound, choice in _WIDE32.get((n, k), ()):
                if m <= bound:
                    try:
                        _fi_splitk.validate_tactic(_fi_splitk.SplitKTactic(*choice[1:]), m, n, k)
                        return _Plan("splitk", tuple(choice[1:]))
                    except Exception:  # noqa: BLE001 — fall through to `_WIDE` / default / cuBLAS
                        break
        wide -= 2
    if wide == 2 and (n, k) in _WIDE_DEFAULT_FIRST and m <= WIDE_MAX_ROWS:
        try:
            t = _fi_splitk.default_tactic(m, n, k)
            _fi_splitk.validate_tactic(t, m, n, k)
            return _Plan("splitk", t)
        except Exception:  # noqa: BLE001 — a refused shape takes the table's rows below
            pass
    if tep8_low_m:
        for bound, choice in _TEP8_TABLE.get((n, k), ()):
            if m <= bound:
                try:
                    if choice[0] == "direct":
                        t = _fi_direct.DirectTactic(
                            choice[1], choice[2], _fi_direct.default_tactic(m, n, k).rows_per_block
                        )
                        _fi_direct.validate_tactic(t, m, n, k)
                        return _Plan("direct", tuple(choice[1:]) + (t.rows_per_block,))
                    _fi_splitk.validate_tactic(_fi_splitk.SplitKTactic(*choice[1:]), m, n, k)
                    return _Plan("splitk", tuple(choice[1:]))
                except Exception:  # noqa: BLE001 — fall through to `_TABLE`
                    break
    for bound, choice in _TABLE.get((n, k), ()):
        if m <= bound:
            if choice[0] == "direct":
                t = _fi_direct.DirectTactic(
                    choice[1], choice[2], _fi_direct.default_tactic(m, n, k).rows_per_block
                )
                _fi_direct.validate_tactic(t, m, n, k)
                return _Plan("direct", tuple(choice[1:]) + (t.rows_per_block,))
            _fi_splitk.validate_tactic(_fi_splitk.SplitKTactic(*choice[1:]), m, n, k)
            return _Plan("splitk", tuple(choice[1:]))
    if wide and m <= WIDE_MAX_ROWS:
        if tep8_low_m:
            for bound, choice in _TEP8_WIDE.get((n, k), ()):
                if m <= bound:
                    try:
                        _fi_splitk.validate_tactic(_fi_splitk.SplitKTactic(*choice[1:]), m, n, k)
                        return _Plan("splitk", tuple(choice[1:]))
                    except Exception:  # noqa: BLE001 — fall through to `_WIDE` / default / cuBLAS
                        break
        for bound, choice in _WIDE.get((n, k), ()):
            if m <= bound:
                try:
                    _fi_splitk.validate_tactic(_fi_splitk.SplitKTactic(*choice[1:]), m, n, k)
                    return _Plan("splitk", tuple(choice[1:]))
                except Exception:  # noqa: BLE001 — fallback to split-K default or cuBLAS
                    try:
                        t = _fi_splitk.default_tactic(m, n, k)
                        _fi_splitk.validate_tactic(t, m, n, k)
                        return _Plan("splitk", t)
                    except Exception:
                        return _Plan("cublas")
        if wide == 2 and (n, k) not in _WIDE:
            try:
                t = _fi_splitk.default_tactic(m, n, k)
                _fi_splitk.validate_tactic(t, m, n, k)
            except Exception:  # noqa: BLE001 — any refusal of the shape keeps it on cuBLAS
                return _Plan("cublas")
            return _Plan("splitk", t)
    return _Plan("cublas")


def _cell(why: str, m: int, n: int, k: int, kind: str, pdl: bool = False, wide: int = 0) -> Cell:
    """`kind` is the branch `plan` must pick for this shape; the test holds it to that."""
    return Cell(why=why, spec=dict(m=m, n=n, k=k, kind=kind, pdl=pdl, wide=wide))


class LowMBf16Mm(OpWrapper):
    """`mat_a @ mat_b` in bf16 with fp32 accumulation: one kernel launch per call.

    A drop-in for `catalog/gemm/cublas_mm` without bias or `out_dtype`: `mat_a`
    is dense row-major `[M, K]`, `mat_b` dense column-major `[K, N]` (a stored
    `[N, K]` weight's `.t()`), the result a fresh row-major `[M, N]` bf16 tensor.
    `plan(M, N, K)` picks the kernel on the host from three sources:

    - `flashinfer.gemm.kernels.dense_bf16_gemm_direct.run_direct_dense` -- SIMT,
      the weight row's whole K prefetched into registers; wins at M <= 2 and on
      narrow N;
    - `flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk.run_splitk_dense` --
      tcgen05, swap-AB, split-K reduced across a cluster in shared memory (no
      extra launch); wins at M 4-32 on the wide shapes;
    - `torch.ops.trtllm.cublas_mm` -- everything else, including every M > 32.

    `pdl` launches the FlashInfer kernels with programmatic dependent launch:
    they wait on the previous grid (`griddepcontrol.wait`) before reading
    `mat_a`, so it is safe after any kernel; it changes nothing on the cuBLAS
    branch.
    """

    ARCHS = SERVED_ARCHS

    # Every cell is a qwen3.8-flash-next-nvfp4 decode projection, at tp1 (from M=2; one row
    # takes `bf16_gemv_pdl` there) or at a tp4/tep4 rank; `kind` pins the branch `plan`
    # takes for it. The test's host-only plan pins hold the table's other shapes.
    CELLS: tuple[Cell, ...] = (
        _cell(
            "qwen3.8 decode M=2 GDN in_z: direct, 2-row tile, pdl on",
            2,
            6144,
            2560,
            "direct",
            pdl=True,
        ),
        _cell(
            "qwen3.8 decode M=32 o_proj: split-K, mma_n 32, pdl on (M boundary)",
            32,
            2560,
            6144,
            "splitk",
            pdl=True,
        ),
        _cell("qwen3.8 decode M=128: cuBLAS branch above M=32", 128, 10240, 2560, "cublas"),
        _cell(
            "tp4 GDN in_proj M=4 (MTP3 verify, 1 request): split-K, pdl on",
            4,
            4120,
            2560,
            "splitk",
            True,
        ),
        _cell("tp4 GDN in_proj M=1: direct", 1, 4120, 2560, "direct", pdl=True),
        _cell("tp4 attention in M=1: direct, 2-output tile, pdl on", 1, 4352, 2560, "direct", True),
        _cell(
            "tp4 o / GDN out M=8 (2 requests): split-K 3-way, pdl on", 8, 2560, 1536, "splitk", True
        ),
        _cell("router M=1: one decode token, direct 2-row tile", 1, 512, 2560, "direct", True),
        _cell(
            "tep4 attention in M=16 (4 requests), wide 1: split-K, mma_n 16, pdl on",
            16,
            4352,
            2560,
            "splitk",
            True,
            wide=1,
        ),
        _cell(
            "tep4 o / GDN out M=12 (3 requests), wide 1: split-K, mma_n 16, pdl on",
            12,
            2560,
            1536,
            "splitk",
            True,
            wide=1,
        ),
        _cell(
            "tep4 shared expert gate|up M=4, wide 2: split-K default tactic ahead of the table",
            4,
            1296,
            2560,
            "splitk",
            True,
            wide=2,
        ),
        _cell(
            "tep4 shared expert down M=16, wide 2: split-K default tactic, pdl on",
            16,
            2560,
            640,
            "splitk",
            True,
            wide=2,
        ),
        _cell("router M=64: cuBLAS branch above M=32", 64, 512, 2560, "cublas", True),
    )

    note = """
    Metadata consumed: none. Preconditions: bf16 operands, `mat_a` dense
    row-major, `mat_b` dense column-major, both 32-byte aligned (a freshly
    allocated activation and a `.t()` weight view are); the FlashInfer kernels
    raise ValueError on a layout or alignment they cannot read, the cuBLAS
    branch does not (see `is_valid`).

    Compilation: the FlashInfer kernels are CuTe-DSL, JIT-compiled in-process
    on the first call per (direct: M, N, K, tactic, pdl; split-K: tactic, pdl)
    and cached for the process. That first call must happen before CUDA-graph
    capture -- the engine's warmup forward at each captured batch size does it.

    Host cost: the FlashInfer branches spend tens of microseconds of Python per
    call (argument validation, DLPack conversion), which a CUDA graph removes
    and an eager step does not. Route only graph-captured decode calls here.

    Numerics: every branch accumulates in fp32 and rounds once; the branches
    differ from each other only in summation order.

    Hard limits
      M    FlashInfer branches only at M <= 32 (both kernels' policy)  boundary 32  driven at 32
           (cells) and 128 (cuBLAS cell)
      N*K  largest FlashInfer-branch weight 16480*2560 = 4.2e7 elements  boundary 2^31  not probed (48x below it)
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        pdl: bool = False,
        wide: int = 0,
        tep8_low_m: bool = False,
    ) -> torch.Tensor:
        m, k = mat_a.shape
        n = mat_b.shape[1]
        p = plan(m, n, k, wide, tep8_low_m)
        # `TRTLLM_ENABLE_PDL=0` turns programmatic dependent launch off, as for every PDL op.
        pdl = bool(pdl and get_env_enable_pdl())
        if p.kind == "direct":
            out = torch.empty((m, n), dtype=mat_a.dtype, device=mat_a.device)
            return _fi_direct.run_direct_dense(
                mat_a, mat_b, out, pdl, _fi_direct.DirectTactic(*p.tactic)
            )
        if p.kind == "splitk":
            out = torch.empty((m, n), dtype=mat_a.dtype, device=mat_a.device)
            tactic = p.tactic
            if not isinstance(tactic, _fi_splitk.SplitKTactic):
                tactic = _fi_splitk.SplitKTactic(*tactic)
            return _fi_splitk.run_splitk_dense(mat_a, mat_b, None, out, pdl, tactic)
        return torch.ops.trtllm.cublas_mm(mat_a, mat_b, None, None, 0, None)

    def reference(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        pdl: bool = False,
        wide: int = 0,
        tep8_low_m: bool = False,
    ) -> torch.Tensor:
        """fp32-accumulated, TF32 off; `pdl` is a launch attribute and `wide`/`tep8_low_m` are
        branch choices, all ignored."""
        with true_fp32_matmul():
            return (mat_a.float() @ mat_b.float()).to(mat_a.dtype)

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        pdl: bool = False,
        wide: int = 0,
        tep8_low_m: bool = False,
    ) -> None:
        # The cuBLAS branch ignores both leading dimensions: a row-padded
        # mat_a or a column-padded mat_b (a slice of a wider tensor) is read as
        # if dense -- silently a different product. The FlashInfer branches
        # raise on those. A dense row-major mat_b is outside the contract too
        # (cuBLAS and the direct kernel raise on it; split-K computes it).
        assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16, "bf16 operands only"
        assert mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert mat_b.stride(0) == 1 and mat_b.stride(1) == mat_b.shape[0], (
            "mat_b must be dense column-major [K, N] (e.g. weight.t())"
        )


low_m_bf16_mm = LowMBf16Mm()
