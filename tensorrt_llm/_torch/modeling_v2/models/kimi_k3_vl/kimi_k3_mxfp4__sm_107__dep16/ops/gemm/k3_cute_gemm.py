# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL BF16 GEMM / BMM dispatch for the Kimi K3 attention-core projections on SM107.

Each projection shape (N, K) maps to a list of (max_m, backend, tactic) entries measured at the Kimi K3 workload
points; the first entry whose max_m covers the runtime M is used. Backends:

- ``rubin``: the in-tree SM107 persistent GEMM (``CuteDSLBf16RubinGemmRunner``), or the batched runner when an operand
  is a strided view (the GEMM runner would copy it).
- ``fi_direct`` / ``fi_splitk``: FlashInfer's low-M CuTe DSL GEMMs (M <= 32 per launch; split-K runs M <= 64 as two
  launches). The in-tree split-K reduces bf16 partials in the output and loses precision, so no table entry uses it.
- ``vsplitk``: the FlashInfer split-K kernel copied in ``kernels/gemm/splitk_gemm_fgs``, requesting only its tactic's
  shared memory so two CTAs share an SM (bit-exact with ``fi_splitk`` at the same tile and split). Entries carry
  ``(copied-kernel tactic, fi_splitk tactic)``; a strided operand runs the second.

An operand that is a view of a live FGS edge slot (``fgs.lease_containing``) selects the FGS build of the table
entry's kernel at its tactic: an input slot the report_valid consumer (no ``griddepcontrol.wait``; the slot is
consumed), an output slot the producer roles (.pzo, trigger at entry, tile stored by TMA). ``rubin`` runs
``kernels/gemm/dense_gemm_fgs``, split-K entries ``kernels/gemm/splitk_gemm_fgs``, ``fi_direct`` rows
``kernels/gemm/direct_gemm_fgs`` at the table tactic (dense, 32 B aligned operands, N % 8 == 0 for an output slot),
else FlashInfer's default split-K tactic; a strided input at split-K rows runs the ``rubin`` build at
``_FGS_SMALL_TACTIC``. The direct consumer checks element 0 of each 16 B chunk in software (the TMA report_valid
rule, sound because every producer of a direct GEMM's input slot stores whole chunks); a direct producer stores whole
16 B chunks (``_DIRECT_AUTO_STORE``).
The ``rubin`` producer build of the KDA qkvg projection computes the q / k / v tiles of heads 0 .. h1 - 1 first
(``dense_gemm_fgs`` ``n_order``; same tiles, bit-exact): h1 = 70 at 9..16 rows (the rows the KDA core's late-gate,
head-major producer order runs at).

A shape without an entry runs the ``rubin`` backend under the TRT-LLM autotuner. Non-BF16 operands keep the
cuBLAS matmul; empty problems launch nothing.
"""

import functools
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
from flashinfer.gemm.kernels.dense_bf16_gemm_direct import DirectTactic as FiDirectTactic
from flashinfer.gemm.kernels.dense_bf16_gemm_direct import run_direct_dense
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic as FiSplitKTactic
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import run_splitk_dense

from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
    CuteDSLBf16RubinBmmRunner,
    CuteDSLBf16RubinGemmRunner,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ... import fgs
from ...kernels.gemm import dense_gemm_fgs, direct_gemm_fgs, splitk_gemm_fgs
from ...kernels.gemm.dense_gemm_fgs import run_gemm_fgs
from ...kernels.gemm.direct_gemm_fgs import DirectTactic, run_direct_dense_fgs
from ...kernels.gemm.splitk_gemm_fgs import SplitKTactic, default_tactic, run_splitk_dense_fgs

# The SM107 Kimi K3 targets launch with PDL; routing declines a deployment that turns it off.
_PDL = True
_FI_MAX_M = 32

# Measured on VR200 (212 SMs): decode M <= 64 as CUDA-graph replays with PDL, prefill M = 8192 as idle-gapped single
# launches (back-to-back multi-ms GEMMs throttle the clock and mislead the autotuner). (N, K) -> [(max_m, backend,
# tactic)], ascending max_m.
GEMM_TABLE: Dict[Tuple[int, int], List[Tuple[int, str, Optional[tuple]]]] = {
    (224, 7168): [
        (1, "fi_direct", (128, 1, 1)),
        (2, "fi_direct", (128, 1, 2)),
        (4, "fi_direct", (128, 1, 4)),
        (8, "fi_splitk", (64, 8, 4, 12)),
        (16, "fi_splitk", (64, 8, 4, 11)),
        (32, "fi_splitk", (64, 8, 4, 11)),
        (64, "fi_splitk", (64, 8, 4, 11)),
        (1 << 30, "rubin", ("base", True, (256, 128), (2, 2), 0, 1)),
    ],
    (2112, 7168): [
        (1, "fi_splitk", (64, 8, 4, 11)),
        (2, "fi_splitk", (64, 8, 4, 12)),
        (4, "fi_splitk", (64, 8, 4, 11)),
        (8, "fi_splitk", (64, 8, 4, 10)),
        (16, "fi_splitk", (64, 16, 4, 10)),
        (32, "fi_splitk", (64, 32, 4, 8)),
        (64, "rubin", ("base", False, (64, 32), (1, 1), 0, 1)),
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 1), 0, 1)),
    ],
    (7168, 12288): [
        (1, "fi_direct", (256, 2, 1)),
        (2, "vsplitk", ((128, 8, 3, 5), (128, 8, 3, 6))),
        (4, "vsplitk", ((128, 8, 3, 5), (128, 8, 3, 6))),
        (8, "vsplitk", ((128, 8, 3, 5), (128, 8, 3, 6))),
        (16, "vsplitk", ((64, 16, 3, 5), (64, 16, 3, 10))),
        (32, "rubin", ("base", False, (64, 64), (1, 2), 0, 1)),
        (64, "rubin", ("base", False, (64, 64), (1, 2), 0, 1)),
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 1), 0, 1)),
    ],
    (8192, 7168): [
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 4), 0, 1)),
    ],
    (12288, 128): [
        (1, "fi_splitk", (128, 8, 1, 5)),
        (2, "fi_splitk", (128, 8, 1, 4)),
        (4, "fi_splitk", (128, 8, 1, 6)),
        (8, "fi_splitk", (128, 8, 1, 6)),
        (16, "fi_splitk", (128, 16, 1, 3)),
        (32, "fi_splitk", (128, 16, 1, 1)),
        (64, "rubin", ("base", False, (64, 64), (1, 1), 0, 1)),
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 1), 0, 1)),
    ],
    (12288, 512): [
        (1 << 30, "rubin", ("base", True, (256, 256), (4, 1), 0, 1)),
    ],
    (12288, 7168): [
        (1, "fi_direct", (128, 2, 1)),
        (2, "fi_splitk", (128, 8, 2, 6)),
        (4, "fi_splitk", (128, 8, 2, 6)),
        (8, "fi_splitk", (64, 8, 1, 11)),
        (16, "fi_splitk", (64, 16, 1, 9)),
        (32, "fi_splitk", (64, 32, 1, 9)),
        (64, "rubin", ("base", False, (64, 64), (1, 1), 0, 1)),
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 1), 0, 1)),
    ],
    (18432, 1536): [
        (1, "fi_splitk", (128, 8, 1, 6)),
        (2, "fi_splitk", (128, 8, 1, 6)),
        (4, "fi_splitk", (128, 8, 1, 6)),
        (8, "fi_splitk", (128, 8, 1, 6)),
        (16, "fi_splitk", (128, 16, 1, 6)),
        (32, "fi_splitk", (128, 32, 1, 5)),
        (64, "rubin", ("base", False, (64, 128), (1, 1), 0, 1)),
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 1), 0, 1)),
    ],
    (49152, 7168): [
        (1, "fi_direct", (128, 1, 1)),
        (2, "fi_direct", (64, 4, 2)),
        (4, "fi_splitk", (128, 16, 1, 6)),
        (8, "fi_splitk", (128, 16, 1, 6)),
        (16, "rubin", ("base", False, (128, 128), (1, 1), 0, 1)),
        (32, "rubin", ("base", False, (128, 128), (1, 1), 0, 1)),
        (64, "rubin", ("base", False, (128, 128), (1, 1), 0, 1)),
        (1 << 30, "rubin", ("base", True, (256, 256), (2, 1), 0, 1)),
    ],
}
# (B, N, K) -> [(max_m, backend, tactic)].
BMM_TABLE: Dict[Tuple[int, int, int], List[Tuple[int, str, Optional[tuple]]]] = {
    (96, 128, 512): [
        (1, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (2, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (4, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (8, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (16, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (32, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (64, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (1 << 30, "rubin", ("base", True, (256, 128), (2, 1), 0)),
    ],
    (96, 512, 128): [
        (1, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (2, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (4, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (8, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (16, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (32, "rubin", ("base", False, (64, 128), (1, 1), 0)),
        (64, "rubin", ("base", False, (64, 128), (1, 1), 0)),
    ],
}
# (B, N, K) -> persistent-grid cap (CTAs) of the FGS BMM. The MLA decode W_UK / W_UV launches make the decode step
# faster at 132 CTAs than at one per SM; each output tile is still computed by one CTA (bit-exact).
FGS_BMM_MAX_CTAS: Dict[Tuple[int, int, int], int] = {
    (96, 128, 512): 132,
    (96, 512, 128): 132,
}

# Chunk-safe store of the direct producer by output width N (ready input): cluster gather on the single-wave bfa grid,
# group8 on the multi-wave ones.
_DIRECT_AUTO_STORE = {224: "cluster"}


class _Roles(NamedTuple):
    """Sync roles of one launch: the consumer check (TMA report_valid + retry warp, or the direct GEMM's software
    check), the grid wait before the activation loads, the producer build (.pzo, whole-chunk stores) and the
    trigger at kernel entry."""

    check: bool
    wait: bool
    arm: bool
    early: bool


def _roles(consume: bool, produce: bool) -> _Roles:
    return _Roles(check=consume, wait=not consume, arm=produce, early=produce)


def _spin_limit(roles: _Roles) -> int:
    return fgs.SPIN_LIMIT if roles.check else 0


def reserve_scratch(device: torch.device) -> None:
    """Allocate the FGS GEMMs' retry counters on ``device``. Call it before CUDA graph capture."""
    dense_gemm_fgs._scratch(device, "retry", dense_gemm_fgs.RETRY_COUNTER_SLOTS)
    direct_gemm_fgs._scratch_retry_counter(device)
    splitk_gemm_fgs._scratch_retry_counter(device)


# KDA qkvg projection (N, K) and its heads (q | k | v | gate sections of one-tile heads).
_QKVG = (49152, 7168)
_QKVG_HEADS = 96


# Head-ordered qkvg tiles: (min rows, max rows, h1).
QKVG_ORDER = (9, 16, 70)


def _qkvg_order(m: int) -> int:
    low, high, h1 = QKVG_ORDER
    return h1 if low <= m <= high else 0


# Preferred smem carveout (percent) of the copied split-K launches.
VSPLITK_CARVEOUT = 100
# Report_valid consumer tactic per launch rows (<= 8, <= 16, <= 32) and whether it requests only its footprint.
FGS_TACTICS = (
    (8, (128, 8, 3, 5), True),
    (16, (64, 16, 3, 5), True),
    (32, (64, 32, 3, 8), False),
)
# FGS ``rubin`` builds where the table has no ``rubin`` tactic: decode rows (also strided inputs at split-K rows, which
# the stock path autotunes) and prefill rows.
_FGS_SMALL_TACTIC = ("base", False, (64, 128), (1, 1), 0, 1)
_FGS_LARGE_TACTIC = ("base", True, (256, 256), (2, 1), 0, 1)
# (N, K) -> [(max_m, split-K tactic)], ascending max_m: the FGS build's tactic in place of the table's ``fi_splitk``
# tactic (MLA decode g_proj). Applied only over a split-K 1 table tactic: a different split changes the reduction
# order.
FGS_SPLITK_TACTICS: Dict[Tuple[int, int], List[Tuple[int, tuple]]] = {
    (12288, 7168): [(16, (128, 16, 1, 4)), (32, (128, 32, 1, 4))],
}

# Names the model blocks used before the public ones; same objects.
_GEMM_TABLE = GEMM_TABLE
_BMM_TABLE = BMM_TABLE
_FGS_BMM_MAX_CTAS = FGS_BMM_MAX_CTAS
_QKVG_ORDER = QKVG_ORDER
_VSPLITK_CARVEOUT = VSPLITK_CARVEOUT
_FGS_TACTICS = FGS_TACTICS
_FGS_SPLITK_TACTICS = FGS_SPLITK_TACTICS


@functools.lru_cache(maxsize=None)
def _gemm_runner(out_dtype: torch.dtype) -> CuteDSLBf16RubinGemmRunner:
    return CuteDSLBf16RubinGemmRunner(output_dtype=out_dtype)


@functools.lru_cache(maxsize=None)
def _bmm_runner() -> CuteDSLBf16RubinBmmRunner:
    return CuteDSLBf16RubinBmmRunner()


def _usable(backend: str, tactic: Optional[tuple], m: int) -> bool:
    if backend == "fi_direct":
        return m <= _FI_MAX_M and m % tactic[2] == 0
    if backend in ("fi_splitk", "vsplitk"):
        return m <= 2 * _FI_MAX_M
    return True


def select(entries, m: int) -> Tuple[str, Optional[tuple]]:
    """``(backend, tactic)`` of the first table entry that covers ``m`` rows, else the autotuned ``rubin`` GEMM."""
    for max_m, backend, tactic in entries or ():
        if m <= max_m and _usable(backend, tactic, m):
            return backend, tactic
    return "rubin", None


_select = select


def _row_major(t: torch.Tensor) -> bool:
    return t.stride(-1) == 1 and t.stride(0) == t.shape[-1]


def _fgs_consume(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, roles: _Roles) -> None:
    """o_proj on a live edge slot: report_valid loads, retry warp, no griddepcontrol.wait."""
    for r in range(0, x.shape[0], _FI_MAX_M):
        rows = min(_FI_MAX_M, x.shape[0] - r)
        _, tactic, exact = next(t for t in FGS_TACTICS if rows <= t[0])
        run_splitk_dense_fgs(
            x[r : r + rows],
            weight.t(),
            None,
            out[r : r + rows],
            _PDL,
            SplitKTactic(*tactic),
            report_valid=roles.check,
            retry_warp=roles.check,
            pdl_wait_activation=roles.wait,
            exact_smem=exact,
            smem_carveout=VSPLITK_CARVEOUT if exact else None,
            retry_limit=_spin_limit(roles),
        )


def _fgs_leases(*tensors):
    """The live edge lease each tensor is a view of (None each when no edge is live)."""
    return tuple(fgs.lease_containing(t) for t in tensors)


def _fgs_rubin(
    x3,
    w3,
    out3,
    tactic,
    roles: _Roles,
    max_ctas: Optional[int] = None,
    n_order: Optional[Tuple[int, int]] = None,
) -> None:
    if tactic is None:
        # The 2-CTA tactic needs more than one 128-row CTA tile in M for its (2, 1) cluster.
        tactic = _FGS_SMALL_TACTIC if x3.shape[1] <= 128 else _FGS_LARGE_TACTIC
    run_gemm_fgs(
        x3,
        w3,
        out3,
        tactic,
        report_valid=roles.check,
        retry_warp=roles.check,
        wait_input=roles.wait,
        spin_limit=_spin_limit(roles),
        pzo=roles.arm,
        early_trigger=roles.early,
        use_pdl=_PDL,
        max_ctas=max_ctas,
        n_order=n_order,
    )


def _fgs_direct(x, weight, out, tactic, roles: _Roles, produce: str) -> None:
    """``produce``: "" (no output slot), "group8" or "cluster"."""
    run_direct_dense_fgs(
        x,
        weight.t(),
        out,
        _PDL,
        DirectTactic(*tactic),
        check_valid=roles.check,
        pdl_wait_activation=roles.wait,
        spin_limit=_spin_limit(roles),
        pzo=bool(produce),
        early_trigger=roles.early,
        group8=produce == "group8",
        gather=produce == "cluster",
    )


def _fgs_linear(x, weight, out, consume: bool, produce: bool) -> None:
    """``linear`` on edge-slot operands: the FGS build of the table entry's kernel."""
    m, k = x.shape
    n = weight.shape[0]
    dense = _row_major(x) and _row_major(out)
    roles = _roles(consume, produce)
    backend, tactic = select(GEMM_TABLE.get((n, k)), m)
    if backend == "fi_splitk" and tactic[2] == 1:
        fgs_tactic = next(
            (t for max_m, t in FGS_SPLITK_TACTICS.get((n, k), ()) if m <= max_m), None
        )
        if fgs_tactic is not None:
            tactic = fgs_tactic
    direct_store = _DIRECT_AUTO_STORE.get(n, "group8") if roles.arm else ""
    if (
        backend == "fi_direct"
        and dense
        and x.data_ptr() % 32 == 0
        and out.data_ptr() % 32 == 0
        and (not roles.arm or n % 8 == 0)
    ):
        _fgs_direct(x, weight, out, tactic, roles, direct_store)
        return
    # The decode o_proj consumer at the table's split-K / direct rows; its rubin rows (17 and up) take the table's
    # GEMM below, since a split-K build would change their reduction order.
    if consume and not produce and dense and n == 7168 and k == 12288 and backend != "rubin":
        _fgs_consume(x, weight, out, roles)
        return
    if backend == "rubin" or not dense:
        if backend != "rubin":
            tactic = _FGS_SMALL_TACTIC
        n_order = None
        if roles.arm and backend == "rubin" and (n, k) == _QKVG:
            h1 = _qkvg_order(m)
            if h1 > 0:
                n_order = (_QKVG_HEADS, h1)
        _fgs_rubin(
            x.unsqueeze(0),
            weight.unsqueeze(0),
            out.unsqueeze(0),
            tactic,
            roles,
            n_order=n_order,
        )
        return
    exact = backend == "vsplitk"
    for r in range(0, m, _FI_MAX_M):
        rows = min(_FI_MAX_M, m - r)
        if backend == "fi_direct":
            launch_tactic = default_tactic(rows, n, k)
        else:
            launch_tactic = SplitKTactic(*(tactic[0] if exact else tactic))
        run_splitk_dense_fgs(
            x[r : r + rows],
            weight.t(),
            None,
            out[r : r + rows],
            _PDL,
            launch_tactic,
            report_valid=roles.check,
            retry_warp=roles.check,
            pdl_wait_activation=roles.wait,
            exact_smem=exact,
            smem_carveout=VSPLITK_CARVEOUT if exact else None,
            pzo=roles.arm,
            early_trigger=roles.early,
            tma_store=roles.arm,
            retry_limit=_spin_limit(roles),
        )


def _run_bmm(x, weight, out, tactic):
    if tactic is None:
        torch.ops.trtllm.cute_dsl_bf16_bmm_rubin(x, weight, out)
    else:
        _bmm_runner()([x, weight, out], tactic=tactic)


# Rows of the plain cells: every table boundary up to the prefill tactic.
_LINEAR_ROWS = (1, 2, 4, 8, 16, 32, 64, 128)


# (N, K) -> (FGS roles, row window) of the decode chain edges that run each projection on slots.
_FGS_CELLS: Dict[Tuple[int, int], Tuple[Tuple[str, Tuple[int, int], Optional[int]], ...]] = {
    # KDA chain: x_norm slot -> qkvg / [f_a | b] slots; [f_a | b][:, :128] -> g slot; core slot -> o_proj.
    (49152, 7168): (("both", (8, 64), None),),
    (224, 7168): (("both", (8, 64), None),),
    (12288, 128): (("both", (8, 64), 224),),
    (7168, 12288): (("consume", (1, 64), None), ("both", (1, 16), None)),
    # MLA chain: x_norm slot -> fused q_a | kv_a and g_proj slots; q_a norm slot -> q_b slot.
    (2112, 7168): (("both", (1, 64), None),),
    (12288, 7168): (("both", (1, 64), None),),
    (18432, 1536): (("both", (1, 64), None),),
}
_FGS_ROWS = (1, 2, 4, 8, 9, 16, 17, 24, 32, 33, 48, 64)


class K3Linear(OpWrapper):
    """Return ``out[M, N] = x[M, K] @ weight[N, K]^T`` in BF16 (a new tensor when ``out`` is None).

    ``x`` and ``out`` may be row-strided views (K / N innermost); ``weight`` must be K-major. The kernel is picked by
    (N, K) and M from ``GEMM_TABLE``. A live FGS slot as ``x`` selects the consumer build and releases one reader of
    the slot; a live slot as ``out`` selects the producer build.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"(N, K) = {nk}, M={m}: K3 attention-core projection, table entry at decode and prefill rows",
                spec=dict(n=nk[0], k=nk[1], m=m, fgs="plain", x_row=None),
            )
            for nk in GEMM_TABLE
            for m in _LINEAR_ROWS
        ),
        *(
            Cell(
                why=f"KDA f_b on the [:, :128] column slice of the [M, 224] [f_a | b] output, M={m}",
                spec=dict(n=12288, k=128, m=m, fgs="plain", x_row=224),
            )
            for m in _LINEAR_ROWS
        ),
        *(
            Cell(
                why=f"(N, K) = {nk}, M={m}, FGS {roles}: decode chain edge in its row window",
                spec=dict(n=nk[0], k=nk[1], m=m, fgs=roles, x_row=x_row),
            )
            for nk, uses in _FGS_CELLS.items()
            for roles, (low, high), x_row in uses
            for m in _FGS_ROWS
            if low <= m <= high
        ),
    )
    note = """
    BF16 in, BF16 out, fp32 accumulation. Split-K kernels sum K in another
    order than cuBLAS; the copied split-K launch is bit-exact with FlashInfer's
    at the same tile and split. FGS builds are bit-exact with the plain build of
    the same table entry; a producer build stores -0.0 as +0.0. A consumer
    build on a slot whose producer never writes a 16 B chunk hangs. Tactics are
    fixed per (N, K, M); a shape without an entry goes through the TRT-LLM
    autotuner. Compile every build outside CUDA-graph capture (one eager
    forward per row count).
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Every exit releases this read of an input slot: the early returns and a launch that raises too.
        in_lease = fgs.lease_containing(x)
        try:
            return self._call(x, weight, out, in_lease is not None)
        finally:
            if in_lease is not None:
                fgs.consumed(in_lease)

    def _call(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor], consume: bool
    ) -> torch.Tensor:
        m, k = x.shape
        n = weight.shape[0]
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return torch.matmul(x, weight.t(), out=out)
        # DLPack export rejects tensors that require grad (nn.Linear parameters); detach() is a view.
        x, weight = x.detach(), weight.detach()
        if out is None:
            out = x.new_empty(m, n)
        if m == 0 or n == 0:
            return out
        dense = _row_major(x) and _row_major(out)
        produce = fgs.lease_containing(out) is not None
        if consume or produce:
            _fgs_linear(x, weight, out, consume, produce)
            return out
        backend, tactic = select(GEMM_TABLE.get((n, k)), m)
        if backend == "fi_direct" and dense:
            return run_direct_dense(x, weight.t(), out, _PDL, FiDirectTactic(*tactic))
        if backend == "vsplitk" and dense:
            for r in range(0, m, _FI_MAX_M):
                run_splitk_dense_fgs(
                    x[r : r + _FI_MAX_M],
                    weight.t(),
                    None,
                    out[r : r + _FI_MAX_M],
                    _PDL,
                    SplitKTactic(*tactic[0]),
                    report_valid=False,
                    retry_warp=False,
                    pdl_wait_activation=True,
                    exact_smem=True,
                    smem_carveout=VSPLITK_CARVEOUT,
                )
            return out
        if backend == "vsplitk":
            backend, tactic = "fi_splitk", tactic[1]
        if backend == "fi_splitk" and dense:
            # Rows beyond the kernel's M limit run as a second launch on the next row block.
            for r in range(0, m, _FI_MAX_M):
                run_splitk_dense(
                    x[r : r + _FI_MAX_M],
                    weight.t(),
                    None,
                    out[r : r + _FI_MAX_M],
                    _PDL,
                    FiSplitKTactic(*tactic),
                )
            return out
        if not dense:
            # The batched runner takes strided A / C views directly but has no split-K; its tactics are the 5-field
            # base form.
            bmm_tactic = None
            if backend == "rubin" and tactic is not None and tactic[0] == "base" and tactic[5] == 1:
                bmm_tactic = tactic[:5]
            _run_bmm(x.unsqueeze(0), weight.unsqueeze(0), out.unsqueeze(0), bmm_tactic)
            return out
        if tactic is None:
            torch.ops.trtllm.cute_dsl_bf16_gemm_rubin(x, weight, out)
        else:
            _gemm_runner(out.dtype)([x, weight, out], tactic=tactic)
        return out

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """fp32 product rounded once to ``x.dtype``, written into ``out`` when given."""
        with true_fp32_matmul():
            y = (x.float() @ weight.float().t()).to(x.dtype)
        if out is None:
            return y
        out.copy_(y)
        return out

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> None:
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return
        assert weight.is_contiguous(), "weight must be a dense K-major [N, K] tensor"
        assert x.stride(-1) == 1 and x.stride(0) % 8 == 0, (
            "x needs K innermost and 16 B aligned rows"
        )
        if out is not None:
            assert out.dtype == torch.bfloat16, "out must be bf16"
            assert tuple(out.shape) == (x.shape[0], weight.shape[0]), "out must be [M, N]"
            assert out.stride(-1) == 1 and out.stride(0) % 8 == 0, (
                "out needs N innermost and 16 B aligned rows"
            )
        # On a live slot, every dense table backend except rubin runs the direct or split-K FGS build (32 B operands).
        operands = (x,) if out is None else (x, out)
        if any(lease is not None for lease in _fgs_leases(*operands)):
            backend, _ = select(GEMM_TABLE.get((weight.shape[0], x.shape[1])), x.shape[0])
            if backend != "rubin" and all(_row_major(t) for t in operands):
                assert all(t.data_ptr() % 32 == 0 for t in operands), (
                    "x and out on an FGS slot need 32 B aligned starts"
                )


class K3Bmm(OpWrapper):
    """Return ``out[B, M, N] = x[B, M, K] @ weight[B, N, K]^T`` in BF16 (a new tensor when ``out`` is None).

    Any operand may be a strided view with K / N innermost. A batch-broadcast ``x`` (stride 0) into a [M, B, N]
    output above 64 rows runs as one GEMM on the stacked weights. Live FGS slots select the FGS BMM build as in
    ``K3Linear``.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"MLA decode absorbed {name}, (B, N, K) = {bnk}, M={m}",
                spec=dict(b=bnk[0], n=bnk[1], k=bnk[2], m=m, fgs="plain", broadcast_row=None),
            )
            for name, bnk in (("W_UK", (96, 512, 128)), ("W_UV", (96, 128, 512)))
            for m in (1, 2, 4, 8, 16, 32, 64)
        ),
        Cell(
            why="W_UV at M=128: the 2-CTA table tactic",
            spec=dict(b=96, n=128, k=512, m=128, fgs="plain", broadcast_row=None),
        ),
        *(
            Cell(
                why=f"MLA decode {name} on chain slots, M={m}: report_valid consumer and producer",
                spec=dict(b=bnk[0], n=bnk[1], k=bnk[2], m=m, fgs="both", broadcast_row=None),
            )
            for name, bnk in (("W_UK", (96, 512, 128)), ("W_UV", (96, 128, 512)))
            for m in (1, 8, 16, 64)
        ),
        *(
            Cell(
                why=f"MLA prefill kv_b: latent broadcast over 96 heads into a head-strided [t, 96, {row}] view, t={t}",
                spec=dict(b=96, n=128, k=512, m=t, fgs="plain", broadcast_row=row),
            )
            for row in (192, 256, 128)
            for t in (65, 2048)
        ),
    )
    note = """
    BF16 in, BF16 out, fp32 accumulation, one CTA per output tile. The FGS
    build caps the persistent grid at FGS_BMM_MAX_CTAS (bit-exact). A shape
    without an entry goes through the TRT-LLM autotuner.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Every exit releases this read of an input slot: the early returns and a launch that raises too.
        in_lease = fgs.lease_containing(x)
        try:
            return self._call(x, weight, out, in_lease is not None)
        finally:
            if in_lease is not None:
                fgs.consumed(in_lease)

    def _call(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor], consume: bool
    ) -> torch.Tensor:
        b, m, k = x.shape
        n = weight.shape[1]
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return torch.bmm(x, weight.transpose(1, 2), out=out)
        x, weight = x.detach(), weight.detach()
        if out is None:
            out = x.new_empty(b, m, n)
        if b == 0 or m == 0 or n == 0:
            return out
        if (
            not consume
            and m > 64
            and x.stride(0) == 0
            and weight.is_contiguous()
            and out.transpose(0, 1).is_contiguous()
        ):
            # A broadcast over the batch into a [M, B, N] output (MLA prefill kv_b): one GEMM on the stacked weights
            # beats the batched kernel.
            linear(x[0], weight.view(b * n, k), out.transpose(0, 1).view(m, b * n))
            return out
        _, tactic = select(BMM_TABLE.get((b, n, k)), m)
        produce = fgs.lease_containing(out) is not None
        if consume or produce:
            roles = _roles(consume, produce)
            _fgs_rubin(x, weight, out, tactic, roles, FGS_BMM_MAX_CTAS.get((b, n, k)))
            return out
        _run_bmm(x, weight, out, tactic)
        return out

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """fp32 batched product rounded once to ``x.dtype``, written into ``out`` when given."""
        with true_fp32_matmul():
            y = torch.bmm(x.float(), weight.float().transpose(1, 2)).to(x.dtype)
        if out is None:
            return y
        out.copy_(y)
        return out

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> None:
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return
        for name, t in (("x", x), ("weight", weight), ("out", out)):
            if t is not None:
                assert t.stride(-1) == 1 and t.stride(1) % 8 == 0, (
                    f"{name} needs its last dim innermost and 16 B aligned rows"
                )


linear = K3Linear()
bmm = K3Bmm()
