# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the Kimi K3 CuTe DSL GEMM / BMM dispatch: every cell of ``linear`` and ``bmm`` against the op's fp32
reference.

The band: the op may not be farther (relative L2) from the fp32 reference than 1.05x cuBLAS on the same bf16
operands, plus 1e-5. Split-K kernels sum K in another order than cuBLAS, so a fixed ulp band would measure the
order, not a defect. FGS cells run with the operands on live edge slots: the producer output holds no -0.0 and every
slot is armed again when the scope closes.
"""

import threading
import types

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16 import (  # noqa: E402
    fgs,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.gemm.k3_cute_gemm import (  # noqa: E501, E402
    GEMM_TABLE,
    bmm,
    linear,
    select,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

IN_EDGE, OUT_EDGE = "test.in", "test.out"


def _driven_here() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in linear.ARCHS}


pytestmark = pytest.mark.skipif(not _driven_here(), reason="k3_cute_gemm.ARCHS")


@pytest.fixture(autouse=True)
def _no_tf32():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = prev


@pytest.fixture
def edges(monkeypatch):
    """FGS on with fresh edge state; ``test.*`` edges are not gated by the table's windows."""
    for name in ("_edge_windows", "_owned", "MIN_ROWS", "MAX_ROWS", "MLA_MIN_ROWS", "MLA_MAX_ROWS"):
        monkeypatch.setattr(fgs, name, getattr(fgs, name))
    monkeypatch.setattr(fgs, "_declared", {})
    monkeypatch.setattr(fgs, "_rows", {})
    monkeypatch.setattr(fgs, "_declared_windows", {})
    monkeypatch.setattr(fgs, "_local", threading.local())
    monkeypatch.setattr(fgs, "_device_workspaces", {})
    fgs.install(True)
    yield fgs


def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.float() - ref.float()).norm() / ref.float().norm()).item()


def _assert_no_worse_than_cublas(out, cublas, ref) -> None:
    """ref is the unrounded fp32 product: both errors then include their own bf16 rounding."""
    assert bool(torch.isfinite(out).all()) and out.abs().max().item() > 0
    err, err_cublas = _rel(out, ref), _rel(cublas, ref)
    assert err <= 1.05 * err_cublas + 1e-5, f"rel-L2 CuTe {err:.3e} cuBLAS {err_cublas:.3e}"


def _operands(m: int, n: int, k: int, x_row, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, x_row or k, device="cuda", dtype=torch.bfloat16, generator=g)
    # -0.0 is the slot sentinel; producers never store it.
    x.masked_fill_(x == 0, 0.5)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    return x, w


def _assert_armed(name: str) -> None:
    torch.cuda.synchronize()
    for slot in fgs._state()[0][name].slots:
        assert bool((slot.view(torch.int16) == -0x8000).all()), f"{name} slot not re-armed"


@pytest.mark.parametrize("cell", linear.CELLS, ids=[c.why for c in linear.CELLS])
@torch.no_grad()
def test_linear_cells(cell, edges) -> None:
    spec = cell.spec
    m, n, k, x_row, roles = spec["m"], spec["n"], spec["k"], spec["x_row"], spec["fgs"]
    x_full, w = _operands(m, n, k, x_row, cell.seed_base() % 2**31)
    x = x_full[:, :k]
    ref = x.float() @ w.float().t()
    cublas = F.linear(x, w)
    if roles == "plain":
        with validating(linear):
            out = linear(x, w)
        _assert_no_worse_than_cublas(out, cublas, ref)
        return
    consume, produce = roles in ("consume", "both"), roles in ("produce", "both")
    window = (1, 1 << 30)
    if consume:
        edges.declare(IN_EDGE, x_full.shape[1], 0, max_rows=128, min_rows=1)
    if produce:
        edges.declare(OUT_EDGE, n, 0, max_rows=128, min_rows=1)
    with edges.model_scope():
        in_lease = edges.acquire(IN_EDGE, m, window=window) if consume else None
        out_lease = edges.acquire(OUT_EDGE, m, window=window) if produce else None
        assert (in_lease is not None) == consume and (out_lease is not None) == produce
        src = x if in_lease is None else in_lease.tensor.copy_(x_full)[:, :k]
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        dst = out if out_lease is None else out_lease.tensor
        with validating(linear):
            linear(src, w, dst)
        if out_lease is not None:
            out.copy_(dst)
            edges.release(out_lease)
        assert not edges._local.live, "the consumer did not release its input slot"
    torch.cuda.synchronize()
    _assert_no_worse_than_cublas(out, cublas, ref)
    if produce:
        assert not bool((out.view(torch.int16) == -0x8000).any()), "the producer stored -0.0"
        _assert_armed(OUT_EDGE)
    if consume:
        _assert_armed(IN_EDGE)


@pytest.mark.parametrize("cell", bmm.CELLS, ids=[c.why for c in bmm.CELLS])
@torch.no_grad()
def test_bmm_cells(cell, edges) -> None:
    spec = cell.spec
    b, m, n, k, row = spec["b"], spec["m"], spec["n"], spec["k"], spec["broadcast_row"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base() % 2**31)
    w = torch.randn(b, n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    if row is not None:
        # MLA prefill kv_b: the latent broadcast over the heads into one head-strided view of a [t, B, row] buffer.
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g).expand(b, m, k)
        buf = torch.full((m, b, row), 7.0, device="cuda", dtype=torch.bfloat16)
        out = buf[:, :, :n].transpose(0, 1)
        ref, cublas = (
            torch.bmm(x.float(), w.float().transpose(1, 2)),
            torch.bmm(x, w.transpose(1, 2)),
        )
        with validating(bmm):
            bmm(x, w, out)
        _assert_no_worse_than_cublas(out, cublas, ref)
        assert bool((buf[:, :, n:] == 7.0).all()), "the BMM wrote past column N"
        return
    x = torch.randn(b, m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    x.masked_fill_(x == 0, 0.5)
    ref, cublas = torch.bmm(x.float(), w.float().transpose(1, 2)), torch.bmm(x, w.transpose(1, 2))
    if spec["fgs"] == "plain":
        with validating(bmm):
            out = bmm(x, w)
        _assert_no_worse_than_cublas(out, cublas, ref)
        return
    # Head-major slots as the MLA chain leases them: [rows, B * K] in, [rows, B * N] out, viewed [B, rows, K / N].
    edges.declare(IN_EDGE, b * k, 0, max_rows=128, min_rows=1)
    edges.declare(OUT_EDGE, b * n, 0, max_rows=128, min_rows=1)
    out = torch.empty(b, m, n, device="cuda", dtype=torch.bfloat16)
    with edges.model_scope():
        in_lease = edges.acquire(IN_EDGE, m, window=(1, 1 << 30))
        out_lease = edges.acquire(OUT_EDGE, m, window=(1, 1 << 30))
        src = in_lease.tensor.view(m, b, k)
        src.copy_(x.transpose(0, 1))
        dst = out_lease.tensor.view(m, b, n)
        with validating(bmm):
            bmm(src.transpose(0, 1), w, dst.transpose(0, 1))
        out.copy_(dst.transpose(0, 1))
        edges.release(out_lease)
        assert not edges._local.live
    torch.cuda.synchronize()
    _assert_no_worse_than_cublas(out, cublas, ref)
    assert not bool((out.view(torch.int16) == -0x8000).any()), "the producer stored -0.0"
    _assert_armed(IN_EDGE)
    _assert_armed(OUT_EDGE)


@pytest.mark.parametrize("m", [2, 7, 16])
@torch.no_grad()
def test_linear_vsplitk_matches_flashinfer_launch(m: int) -> None:
    """o_proj M <= 16: the copied kernel's tactic-sized launch and FlashInfer's own share the tile and split."""
    from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic, run_splitk_dense

    torch.manual_seed(m)
    x = torch.randn(m, 12288, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(7168, 12288, device="cuda", dtype=torch.bfloat16) * 0.05
    backend, tactic = select(GEMM_TABLE[(7168, 12288)], m)
    assert backend == "vsplitk"
    ref = torch.empty(m, 7168, device="cuda", dtype=torch.bfloat16)
    run_splitk_dense(x, w.t(), None, ref, True, SplitKTactic(*tactic[1]))
    assert torch.equal(linear(x, w), ref)


@torch.no_grad()
def test_empty_and_non_bf16() -> None:
    w = torch.randn(224, 7168, device="cuda", dtype=torch.bfloat16)
    empty = linear(torch.empty(0, 7168, device="cuda", dtype=torch.bfloat16), w)
    assert empty.shape == (0, 224)
    x32, w32 = torch.randn(4, 64, device="cuda"), torch.randn(32, 64, device="cuda")
    torch.testing.assert_close(linear(x32, w32), x32 @ w32.t())


def test_fgs_slot_needs_32_byte_alignment(monkeypatch) -> None:
    m, n, k = 1, 224, 7168
    assert select(GEMM_TABLE[(n, k)], m)[0] == "fi_direct"
    slot = torch.empty(m * k + 16, dtype=torch.bfloat16)
    assert slot.data_ptr() % 32 == 0
    local = threading.local()
    local.live = {slot.data_ptr(): types.SimpleNamespace(tensor=slot)}
    monkeypatch.setattr(fgs, "_local", local)
    w = torch.empty(n, k, dtype=torch.bfloat16)
    linear.is_valid(slot[16 : 16 + m * k].view(m, k), w)
    with pytest.raises(AssertionError, match="32 B"):
        linear.is_valid(slot[8 : 8 + m * k].view(m, k), w)
