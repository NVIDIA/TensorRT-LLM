# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, sentinel-collision analysis, and multi-GPU IPC tests for DEP Lamport ops."""

from __future__ import annotations

import inspect
import math
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels import rubin_tcgen05
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.comm import (
    dep_lamport as k_lam,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.comm import (
    rubin_dep_lamport as k_rubin,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.comm import (
    dep_lamport_allgather,
    dep_lamport_allgather_nvfp4,
    dep_lamport_allgather_ragged,
    dep_lamport_allgather_ragged_nvfp4,
    dep_lamport_reducescatter,
    dep_lamport_reducescatter_ragged,
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
    dep_lamport_reducescatter_rmsnorm,
    dep_lamport_reducescatter_rmsnorm_fp8,
    dep_lamport_reducescatter_rmsnorm_nvfp4,
    dep_lmhead_allgather_fp8,
    dep_lmhead_alltoall_transpose,
    dep_lmhead_argmax_exchange,
)

_E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]

_ALL_WRAPPERS = (
    dep_lamport_allgather,
    dep_lamport_allgather_nvfp4,
    dep_lamport_reducescatter,
    dep_lamport_reducescatter_rmsnorm,
    dep_lamport_reducescatter_rmsnorm_fp8,
    dep_lamport_reducescatter_rmsnorm_nvfp4,
    dep_lamport_allgather_ragged,
    dep_lamport_allgather_ragged_nvfp4,
    dep_lamport_reducescatter_ragged,
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
    dep_lmhead_allgather_fp8,
    dep_lmhead_alltoall_transpose,
    dep_lmhead_argmax_exchange,
)

_RAGGED_RMSNORM_WRAPPERS = (
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
)


def _decode_e2m1x8(word: int) -> list[float]:
    return [_E2M1_LUT[(word >> (4 * i)) & 0xF] for i in range(8)]


def _dequant_nvfp4_unswizzled(
    q_u8: torch.Tensor, sf_u8_flat: torch.Tensor, inv_scale: float
) -> torch.Tensor:
    """Dequantize packed E2M1 bytes and unswizzled E4M3 block scales on CPU."""
    rows, half_l = q_u8.shape
    lat = half_l * 2
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32)
    q_cpu = q_u8.cpu().to(torch.int32)
    lo = lut[q_cpu & 0xF]
    hi = lut[(q_cpu >> 4) & 0xF]
    vals = torch.stack((lo, hi), dim=-1).reshape(rows, lat // 16, 16)
    sf = sf_u8_flat.cpu().view(torch.float8_e4m3fn).float().reshape(rows, lat // 16, 1)
    return (vals * (sf / inv_scale)).reshape(rows, lat)


def _assert_fp8_equal(got: torch.Tensor, ref: torch.Tensor) -> None:
    """Assert FP8 tensor parity while treating NaN positions as equal."""
    got_f = got.cpu().float()
    ref_f = ref.cpu().float()
    torch.testing.assert_close(got_f, ref_f, atol=0.0, rtol=0.0, equal_nan=True)


def _assert_nvfp4_unswizzled_close(
    got_q: torch.Tensor,
    got_sf: torch.Tensor,
    ref_q: torch.Tensor,
    ref_sf: torch.Tensor,
    inv_scale: float,
) -> None:
    """Verify unswizzled NVFP4 outputs against reference, allowing equivalent zero scales."""
    assert got_q.shape == ref_q.shape and got_sf.shape == ref_sf.shape
    if got_q.numel() == 0:
        return
    got_sf_f = got_sf.cpu().view(torch.float8_e4m3fn).float()
    ref_sf_f = ref_sf.cpu().view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(got_sf_f, ref_sf_f, atol=0.0, rtol=0.0)
    got_dq = _dequant_nvfp4_unswizzled(got_q, got_sf, inv_scale)
    ref_dq = _dequant_nvfp4_unswizzled(ref_q, ref_sf, inv_scale)
    torch.testing.assert_close(got_dq, ref_dq, atol=0.5, rtol=1e-2)


def _assert_nvfp4_swizzled_close(
    got_q: torch.Tensor,
    got_sf: torch.Tensor,
    ref_q: torch.Tensor,
    ref_sf: torch.Tensor,
) -> None:
    """Verify swizzled NVFP4 scales and packed bytes against reference."""
    assert got_q.shape == ref_q.shape and got_sf.shape == ref_sf.shape
    if got_sf.numel() == 0:
        return
    got_sf_f = got_sf.cpu().view(torch.float8_e4m3fn).float()
    ref_sf_f = ref_sf.cpu().view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(got_sf_f, ref_sf_f, atol=0.0, rtol=0.0)
    if got_q.numel() > 0:
        lut = torch.tensor(_E2M1_LUT, dtype=torch.float32)
        g = got_q.cpu().to(torch.int32)
        r = ref_q.cpu().to(torch.int32)
        g_vals = torch.stack((lut[g & 0xF], lut[(g >> 4) & 0xF]), dim=-1)
        r_vals = torch.stack((lut[r & 0xF], lut[(r >> 4) & 0xF]), dim=-1)
        torch.testing.assert_close(g_vals, r_vals, atol=1.0, rtol=0.25)


@pytest.mark.cpu_only
def test_uniform_rubin_ring_requires_all_peers(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    monkeypatch.setattr(rubin_tcgen05, "is_sm107", lambda _: True)
    for votes in ([False, False], [False, True], [True, True]):
        for rank, enabled in enumerate(votes):
            mapping = SimpleNamespace(tp_rank=rank, tp_size=2)
            vote = Mock(return_value=votes)
            build = Mock()
            monkeypatch.setattr(k_rubin, "USE_RUBIN_DEP_SC_RS", enabled)
            monkeypatch.setattr(k_rubin, "_build_sc_ring", build)
            monkeypatch.setattr(
                k_rubin.Distributed, "get", lambda _: SimpleNamespace(tp_allgather=vote)
            )
            rings = k_rubin.build_rubin_dep_sc_rings(mapping, 128, 6, 4, device)
            vote.assert_called_once_with(enabled)
            if all(votes):
                assert rings is not None and rings.rs is build.return_value
            else:
                build.assert_not_called()
                assert rings is None


@pytest.mark.cpu_only
def test_sentinel_collision_accuracy_bounds() -> None:
    """Verify production sentinel/fallback constants and lossless NVFP4/FP8 escaping."""
    sentinel = int(k_lam._SENTINEL_C.value)
    fallback_f32 = int(k_lam._FALLBACK_C.value)
    fallback_fp4 = int(k_lam._FALLBACK_FP4_C.value)
    fallback_fp8 = int(k_lam._FALLBACK_FP8_C.value)
    argmax_sentinel = int(k_lam._ARGMAX_SENTINEL_I32_C.value) & 0xFFFFFFFF

    assert k_lam.SENTINEL == 0xFFC08000
    assert sentinel == k_lam.SENTINEL_I32 == -4161536
    assert (sentinel & 0xFFFFFFFF) == k_lam.SENTINEL
    assert fallback_f32 == 0x7FC08000
    assert (fallback_fp4 & 0xFFFFFFFF) == 0xFFC00000
    assert fallback_fp8 == 0x7FC08000
    assert k_lam._ARGMAX_SENTINEL == 0xFFFFFFFE
    assert argmax_sentinel == k_lam._ARGMAX_SENTINEL

    # 1. FP32, BF16x2, and FP16x2: NaN lane sign flips while finite low half (-0.0) is bit-exact.
    f32 = torch.tensor([sentinel], dtype=torch.int32).view(torch.float32)
    f32_esc = torch.tensor([fallback_f32], dtype=torch.int32).view(torch.float32)
    bf16 = torch.tensor([sentinel], dtype=torch.int32).view(torch.bfloat16)
    bf16_esc = torch.tensor([fallback_f32], dtype=torch.int32).view(torch.bfloat16)
    fp16 = torch.tensor([sentinel], dtype=torch.int32).view(torch.float16)
    fp16_esc = torch.tensor([fallback_f32], dtype=torch.int32).view(torch.float16)
    assert torch.isnan(f32).all() and torch.isnan(f32_esc).all()
    assert torch.isnan(bf16[1]) and torch.isnan(bf16_esc[1])
    assert int(bf16.view(torch.uint16)[0].item()) == int(bf16_esc.view(torch.uint16)[0].item())
    assert torch.isnan(fp16[1]) and torch.isnan(fp16_esc[1])
    assert int(fp16.view(torch.uint16)[0].item()) == int(fp16_esc.view(torch.uint16)[0].item())

    # 2. FP8 E4M3x4: escape flips only byte 3's NaN sign, preserving all 3 finite bytes bit-exact.
    fp8_orig = torch.tensor([sentinel], dtype=torch.int32).view(torch.float8_e4m3fn)
    fp8_esc = torch.tensor([fallback_fp8], dtype=torch.int32).view(torch.float8_e4m3fn)
    assert torch.isnan(fp8_orig.float())[3] and torch.isnan(fp8_esc.float())[3]
    assert torch.equal(fp8_orig.view(torch.uint8)[:3], fp8_esc.view(torch.uint8)[:3])

    # 3. NVFP4 E2M1x8: escape flips only nibble 3 (-0.0 -> +0.0) with zero decoded numerical error.
    orig = _decode_e2m1x8(sentinel & 0xFFFFFFFF)
    sanitized = _decode_e2m1x8(fallback_fp4 & 0xFFFFFFFF)
    assert orig == [0.0, 0.0, 0.0, -0.0, 0.0, -2.0, -6.0, -6.0]
    assert sanitized == [0.0, 0.0, 0.0, 0.0, 0.0, -2.0, -6.0, -6.0]
    assert math.copysign(1.0, orig[3]) == -1.0
    assert math.copysign(1.0, sanitized[3]) == 1.0
    assert all(a == b for a, b in zip(orig, sanitized))


@pytest.mark.cpu_only
def test_opwrapper_metadata_and_references() -> None:
    """Every DEP Lamport OpWrapper defines CELLS/ARCHS, opt-in BF16 wire, and CPU references."""
    for op in _ALL_WRAPPERS:
        assert op.CELLS, f"{op.__class__.__name__} must declare CELLS"
        assert op.ARCHS, f"{op.__class__.__name__} must declare ARCHS"

    for op in _RAGGED_RMSNORM_WRAPPERS:
        assert inspect.signature(op.__call__).parameters["wire_bf16"].default is False
        assert inspect.signature(op.reference).parameters["wire_bf16"].default is False

    for op in (
        dep_lamport_reducescatter_ragged_rmsnorm_fp8,
        dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
    ):
        assert any(0 in cell.spec["sizes"] for cell in op.CELLS)

    torch.manual_seed(0)
    w, rows, lat, topk = 2, 3, 64, 4
    lats = [torch.randn((rows, lat), dtype=torch.bfloat16) for _ in range(w)]
    ids = [torch.randint(0, 16, (rows, topk), dtype=torch.int32) for _ in range(w)]
    wts = [torch.rand((rows, topk), dtype=torch.float32) for _ in range(w)]
    out_lat, out_ids, out_w = dep_lamport_allgather.reference(lats, ids, wts)
    assert out_lat.shape == (w * rows, lat)
    assert out_ids.shape == (w * rows, topk)
    assert out_w.shape == (w * rows, topk)

    # Verify odd-storage-offset and odd-outer-stride 2D slice alignment stays safe and exact.
    base = torch.arange(130, dtype=torch.bfloat16)
    aligned = base[:128].view(1, 128)
    unaligned = base[1:129].view(1, 128)
    assert k_lam._as_i32_view(aligned).data_ptr() == aligned.data_ptr()
    unaligned_i32 = k_lam._as_i32_view(unaligned)
    assert unaligned_i32.shape == (1, 64)
    assert torch.equal(unaligned_i32.view(torch.bfloat16), unaligned)
    odd_outer = torch.arange(2 * 129, dtype=torch.bfloat16).view(2, 129)[:1, :128]
    assert odd_outer.is_contiguous() and odd_outer.stride(0) == 129
    odd_outer_i32 = k_lam._as_i32_view(odd_outer)
    assert odd_outer_i32.shape == (1, 64)
    assert odd_outer_i32.data_ptr() == odd_outer.data_ptr()
    assert torch.equal(odd_outer_i32.view(torch.bfloat16), odd_outer)

    partials = [torch.randn((w * rows, lat), dtype=torch.float32) for _ in range(w)]
    nw = torch.randn((lat,), dtype=torch.bfloat16)
    s = torch.tensor([1.0], dtype=torch.float32)
    s_3d = torch.tensor([[[7.0]]], dtype=torch.float32)
    rs = dep_lamport_reducescatter.reference(partials, rank=1)
    assert torch.allclose(rs, partials[0][rows:] + partials[1][rows:])
    rn = dep_lamport_reducescatter_rmsnorm.reference(partials, nw, 1e-6, rank=0)
    assert rn.shape == (rows, lat) and rn.dtype == torch.bfloat16
    rn_b, rn_fp8 = dep_lamport_reducescatter_rmsnorm_fp8.reference(partials, nw, 1e-6, s, rank=0)
    assert rn_b.shape == (rows, lat) and rn_fp8.dtype == torch.float8_e4m3fn
    # Verify 3D single-element scales stay 2D and match x * (1.0 / scale) for non-power-of-2 scales.
    rn_b_3d, rn_fp8_3d = dep_lamport_reducescatter_rmsnorm_fp8.reference(
        partials, nw, 1e-6, s_3d, rank=0
    )
    assert rn_fp8_3d.shape == (rows, lat)
    expected_fp8_7 = (
        (rn_b_3d.float() * (1.0 / s_3d.float().reshape(())))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    _assert_fp8_equal(rn_fp8_3d, expected_fp8_7)
    rag_b_3d, rag_fp8_3d = dep_lamport_reducescatter_ragged_rmsnorm_fp8.reference(
        partials, [rows, rows], nw, 1e-6, s_3d, rank=0
    )
    assert rag_b_3d.shape == (rows, lat) and rag_fp8_3d.shape == (rows, lat)
    lm_fp8_3d = dep_lmhead_allgather_fp8.reference(lats, s_3d)
    assert lm_fp8_3d.shape == (w * rows, lat)

    # Verify NaN preservation in FP8 RMSNorm and LM-head FP8 AG references.
    nan_partials = [p.clone() for p in partials]
    nan_partials[0][0, 0] = float("nan")
    _, nan_fp8 = dep_lamport_reducescatter_rmsnorm_fp8.reference(nan_partials, nw, 1e-6, s, rank=0)
    assert torch.isnan(nan_fp8[0].float()).all()
    nan_hx = [torch.ones((2, lat), dtype=torch.bfloat16) for _ in range(w)]
    nan_hx[0][0, 1] = float("nan")
    lm_fp8 = dep_lmhead_allgather_fp8.reference(nan_hx, s)
    assert torch.isnan(lm_fp8[0, 1].float())

    # Verify ragged RS+RMSNorm reference distinguishes wire_bf16=False (FP32) from wire_bf16=True.
    sizes = [3, 0]
    rag_partials = [torch.randn((sum(sizes), lat), dtype=torch.float32) for _ in range(w)]
    empty_rn = dep_lamport_reducescatter_ragged_rmsnorm.reference(
        rag_partials, sizes, nw, 1e-6, rank=1
    )
    assert empty_rn.shape == (0, lat) and empty_rn.dtype == torch.bfloat16
    empty_b8, empty_q8 = dep_lamport_reducescatter_ragged_rmsnorm_fp8.reference(
        rag_partials, sizes, nw, 1e-6, s, rank=1
    )
    assert empty_b8.shape == (0, lat) and empty_q8.shape == (0, lat)

    p0 = torch.full((2, lat), 1.001953125, dtype=torch.float32)
    p1 = torch.full((2, lat), -1.0, dtype=torch.float32)
    ones_w = torch.ones((lat,), dtype=torch.bfloat16)
    ref_fp32 = dep_lamport_reducescatter_ragged_rmsnorm.reference(
        [p0, p1], [1, 1], ones_w, 1e-6, rank=1, wire_bf16=False
    )
    ref_bf16 = dep_lamport_reducescatter_ragged_rmsnorm.reference(
        [p0, p1], [1, 1], ones_w, 1e-6, rank=1, wire_bf16=True
    )
    assert float(ref_fp32[0, 0].float()) > 0.5
    assert float(ref_bf16[0, 0].float()) == 0.0

    # Verify LM-head A2A & argmax references (including -0.0/+0.0 tie-break).
    shards = [torch.full((w * rows, 32), -1.0, dtype=torch.float32) for _ in range(w)]
    shards[0][0, 7] = -0.0
    shards[1][0, 1] = +0.0
    a2a = dep_lmhead_alltoall_transpose.reference(shards, rank=0)
    assert a2a.shape == (rows, 64)
    arg = dep_lmhead_argmax_exchange.reference(shards, rank=0)
    assert torch.equal(arg, a2a.argmax(dim=-1).to(torch.int32))
    assert int(arg[0].item()) == 7


@pytest.mark.cpu_only
def test_capacity_helpers() -> None:
    """Reject invalid slot lengths before IPC setup and bound each collective separately."""
    for words in (0, 1 << 31):
        assert k_lam._build_ring(Mock(), words, torch.device("cpu")) is None

    ring = Mock(spec=k_lam._Ring)
    uniform = k_lam.DepLamport(rank=0, world=2, max_rows=8, latent=64, topk=4, ag=ring, rs=ring)
    assert uniform.fits_rows(1) and uniform.fits_rows(8)
    assert not uniform.fits_rows(0) and not uniform.fits_rows(9)
    ragged = k_lam.DepLamportRagged(
        rank=0,
        world=2,
        max_rank_rows=8,
        max_total_rows=12,
        latent=64,
        topk=4,
        ag=ring,
        rs=ring,
        max_rs_rank_rows=4,
    )
    assert ragged.fits_sizes([8, 0]) and ragged.fits_sizes([6, 6])
    for sizes in ([1], [-1, 2], [0, 0], [9, 1], [7, 6]):
        assert not ragged.fits_sizes(sizes)
        assert not ragged.fits_rs_sizes(sizes)
    assert ragged.fits_rs_sizes([4, 4])
    assert ragged.fits_sizes([5, 1]) and not ragged.fits_rs_sizes([5, 1])

    head = k_lam.DepLmHeadLamport(
        rank=0,
        world=2,
        max_rows=16,
        hidden=128,
        vocab_shard=64,
        elem_bytes=2,
        ag=ring,
        a2a=ring,
        arg=ring,
    )
    assert head.fits_rows(16, 2)
    assert not head.fits_rows(16, 4) and not head.fits_rows(0, 2)
    assert k_lam._lmhead_argmax_warm_rows(2, 768) == [1, 9, 17, 33]
    assert k_lam._lmhead_argmax_warm_rows(4, 768) == [1, 5, 9, 17]
    # Two words per candidate. The peak can belong to an earlier split regime.
    assert k_lam._lmhead_argmax_max_words(2, 3) == 2 * 3 * 8 * 2
    assert k_lam._lmhead_argmax_max_words(4, 5) == 256
    assert k_lam._lmhead_argmax_max_words(2, 65) == 260
    assert k_lam._select_ragged_warm_sizes(2, 1, 1) == [1, 0]
    assert k_lam._select_ragged_warm_sizes(2, 1, 2) == [1, 1]
    assert k_lam._select_ragged_warm_sizes(2, 2, 3) == [2, 1]
    assert k_lam._select_ragged_warm_sizes(4, 2, 5) == [2, 1, 1, 1]
    assert k_lam._select_ragged_warm_sizes(4, 1, 5) == [1, 1, 1, 1]
    assert k_lam._select_ragged_warm_sizes(4, 2, 3) == [1, 1, 1, 0]
    buf = torch.empty(8, dtype=torch.int32)
    assert k_lam._tensors_overlap(buf[:4], buf[3:])
    assert not k_lam._tensors_overlap(buf[:4], buf[4:])
    assert not k_lam._tensors_overlap(buf, buf[:0])
    ptxas_err = getattr(
        getattr(getattr(k_lam.triton, "runtime", None), "errors", None), "PTXASError", None
    )
    if ptxas_err is not None:
        assert ptxas_err in k_lam._WARMUP_PREP_ERRORS


_STRIP_MPI_PREFIXES = ("SLURM_", "PMIX_", "OMPI_", "PMI_")


def _check_rubin_ragged(comm: Any, mapping: Any, device: torch.device) -> None:
    """Check both gather topologies and the four-rank wide V2 reduction."""
    ag = dep_lamport_allgather_ragged_nvfp4
    world = mapping.tp_size
    (spec,) = (
        cell.spec
        for cell in ag.CELLS
        if len(cell.spec["sizes"]) == world and cell.spec["latent"] % 256 == 0
    )
    rank, width, topk = mapping.tp_rank, spec["latent"], spec["topk"]
    ag_sizes = spec["sizes"]
    lam = k_lam.build_dep_lamport_ragged(mapping, width, topk, max(ag_sizes), sum(ag_sizes), device)
    ring = lam.rubin_rs_bf16 if lam is not None else None
    ready = comm.allgather(
        (
            world != 4 or getattr(ring, "_use_v2", False),
            lam is not None and lam.rubin_ag is not None,
        )
    )
    if not all(rs_ok and ag_ok for rs_ok, ag_ok in ready):
        # Match close()'s barriers even on a rank that did not get a handle.
        if lam is not None:
            lam.close(mapping)
        else:
            k_lam._close_rings((), mapping=mapping)
        pytest.fail(f"Rubin (V2 ReduceScatter, NVFP4 AllGather) readiness: {ready}")

    # A launch failure must reach MPI.Abort, not wait for peers in collective teardown.
    if world == 4:
        sizes = [2, 1, 1, 1]
        gen = torch.Generator().manual_seed(24567)
        partials = torch.randn((world, sum(sizes), width), generator=gen)
        # Rank order gives 1 in this column. A pairwise sum gives 0.
        partials[:, :, 0] = torch.tensor([2**25, 1, -(2**25), 1])[:, None]
        weight = torch.linspace(1, 0.5, width, dtype=torch.bfloat16)
        scale = torch.tensor([0.25], device=device)
        actual, codes = dep_lamport_reducescatter_ragged_rmsnorm_fp8(
            partials[rank].to(device), sizes, weight.to(device), 1e-6, scale, lam, wire_bf16=True
        )
    # Use exact E2M1 values and a different scale per row. Avoid midpoint rounding.
    rows = sum(ag_sizes)
    pattern = torch.tensor([6, -4, 3, -2, 1, -1, 2, -3], dtype=torch.bfloat16)
    x = torch.stack([pattern.roll(i).repeat(width // 8) * (i + 1) for i in range(rows)])
    ids = torch.arange(rows * topk, dtype=torch.int32).reshape(rows, topk)
    weights = ids.float() / 32
    inv = torch.tensor([2.0])
    inputs = [t.split(ag_sizes) for t in (x, ids, weights)]
    local_x, local_ids, local_weights = (parts[rank].to(device) for parts in inputs)
    with patch.object(
        k_lam, "rubin_dep_allgather_ragged_nvfp4", wraps=k_lam.rubin_dep_allgather_ragged_nvfp4
    ) as specialized:
        gathered = ag(local_x, inv.to(device), local_ids, local_weights, ag_sizes, lam)
    lam.close(mapping)
    specialized.assert_called_once()
    reference = ag.reference(inputs[0], inv, inputs[1], inputs[2])
    for got, want in zip(gathered, reference, strict=True):
        assert torch.equal(got.cpu(), want)
    if world == 4:
        expected = dep_lamport_reducescatter_ragged_rmsnorm.reference(
            partials.unbind(), sizes, weight, 1e-6, rank, wire_bf16=True
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=2e-2)
        encoded = (actual.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        assert torch.equal(codes.view(torch.uint8), encoded.view(torch.uint8))


def _run_mpi_worker() -> None:
    from mpi4py import MPI

    from tensorrt_llm._ipc_utils import cuda, cudart
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world = comm.Get_size()
    assert world in (2, 4), f"expected 2 or 4 MPI ranks, got {world}"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    mapping = Mapping(world_size=world, rank=rank, tp_size=world, gpus_per_node=world)
    if "--rubin-ragged" in sys.argv:
        _check_rubin_ragged(comm, mapping, device)
        return
    lat, topk, max_rows = 128, 6, 8

    lam = k_lam.build_dep_lamport(mapping, lat, topk, max_rows, device)
    lam_ready = comm.allgather(lam is not None)
    assert all(lam_ready), f"build_dep_lamport returned None on an eligible host: {lam_ready}"
    assert lam is not None

    # 1. Uniform AG (exact SENTINEL BF16x2 injection, odd-offset BF16 view, and reference parity).
    torch.manual_seed(100 + rank)
    x = torch.randn((4, lat), dtype=torch.bfloat16, device=device)
    x.view(torch.int32)[0, 0] = k_lam.SENTINEL_I32
    ids = torch.randint(0, 16, (4, topk), dtype=torch.int32, device=device) + rank * 16
    wts = torch.rand((4, topk), dtype=torch.float32, device=device) + float(rank)
    dep_lamport_allgather.is_valid(x, ids, wts, lam)
    ag_lat, ag_ids, ag_w = dep_lamport_allgather(x, ids, wts, lam)

    odd_base = torch.randn((4 * lat + 2,), dtype=torch.bfloat16, device=device)
    x_odd = odd_base[1 : 1 + 4 * lat].view(4, lat)
    ag_odd_lat, ag_odd_ids, ag_odd_w = dep_lamport_allgather(x_odd, ids, wts, lam)

    all_x = comm.allgather(x.cpu())
    all_x_odd = comm.allgather(x_odd.cpu())
    all_ids = comm.allgather(ids.cpu())
    all_wts = comm.allgather(wts.cpu())
    gathered_ag = comm.allgather(ag_lat.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    for r in range(world):
        assert int(ag_lat.cpu().view(torch.int32)[r * 4, 0].item()) == 0x7FC08000
    for r in range(1, world):
        assert torch.equal(gathered_ag[0].view(torch.int16), gathered_ag[r].view(torch.int16))
    ref_lat, ref_ids, ref_w = dep_lamport_allgather.reference(all_x, all_ids, all_wts)
    ref_lat_i32 = ref_lat.contiguous().view(torch.int32)
    ref_lat_san = torch.where(ref_lat_i32 == k_lam.SENTINEL_I32, 0x7FC08000, ref_lat_i32).view(
        torch.bfloat16
    )
    assert torch.equal(ag_lat.cpu().view(torch.int16), ref_lat_san.view(torch.int16))
    assert torch.equal(ag_ids.cpu(), ref_ids)
    torch.testing.assert_close(ag_w.cpu(), ref_w, atol=0.0, rtol=0.0)
    ref_odd_lat, ref_odd_ids, ref_odd_w = dep_lamport_allgather.reference(
        all_x_odd, all_ids, all_wts
    )
    assert torch.equal(ag_odd_lat.cpu().view(torch.int16), ref_odd_lat.view(torch.int16))
    assert torch.equal(ag_odd_ids.cpu(), ref_odd_ids)
    torch.testing.assert_close(ag_odd_w.cpu(), ref_odd_w, atol=0.0, rtol=0.0)

    # 2. Uniform NVFP4 AG: lossless sentinel escape + native fp4_quantize subnormal boundary parity.
    inv_s = torch.tensor([1.0], dtype=torch.float32, device=device)
    x_coll = torch.randn((4, lat), dtype=torch.bfloat16, device=device)
    # Encodes to exact SENTINEL 0xFFC08000 -> escaped losslessly to 0xFFC00000 (-0.0 -> +0.0).
    x_coll[0, :16] = torch.tensor(
        [0.0, 0.0, 0.0, -0.0, 0.0, -2.0, -6.0, -6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.bfloat16,
        device=device,
    )
    # Subnormal E4M3 block scale (16 * 0.001 with scale=1.0 -> sf rounds to 0, must match native 0x77).
    x_coll[1, :16].fill_(0.001)
    dep_lamport_allgather_nvfp4.is_valid(x_coll, inv_s, ids, wts, lam)
    fp4_q, fp4_sf, fp4_ids, fp4_w = dep_lamport_allgather_nvfp4(x_coll, inv_s, ids, wts, lam)
    # Extreme subnormal boundary (scale=2^127, amax=2^-121) matching native CUDA fp4_quantize.
    ext_scale = torch.tensor([float(2.0**127)], dtype=torch.float32, device=device)
    x_ext = torch.zeros((1, lat), dtype=torch.bfloat16, device=device)
    x_ext[0, :16].fill_(float(2.0**-121))
    ext_q, ext_sf, _, _ = dep_lamport_allgather_nvfp4(x_ext, ext_scale, ids[:1], wts[:1], lam)
    all_x_coll = comm.allgather(x_coll.cpu())
    all_x_ext = comm.allgather(x_ext.cpu())
    gathered_q = comm.allgather(fp4_q.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    for r in range(1, world):
        assert torch.equal(gathered_q[0], gathered_q[r])
    assert (int(fp4_q.cpu().view(torch.int32)[0, 0].item()) & 0xFFFFFFFF) == 0xFFC00000
    native_sub_q, native_sub_sf = torch.ops.trtllm.fp4_quantize(
        x_coll[1:2].contiguous(), inv_s, 16, False, False
    )
    assert torch.equal(fp4_q[rank * 4 + 1, :8].cpu(), native_sub_q[0, :8].cpu())
    assert int(fp4_sf.view(world * 4, lat // 16)[rank * 4 + 1, 0].item()) == int(
        native_sub_sf.view(1, lat // 16)[0, 0].item()
    )
    native_ext_q, native_ext_sf = torch.ops.trtllm.fp4_quantize(
        torch.cat([t.to(device) for t in all_x_ext], 0).contiguous(), ext_scale, 16, False, False
    )
    assert torch.equal(ext_q.cpu(), native_ext_q.cpu())
    assert torch.equal(ext_sf.cpu(), native_ext_sf.view(-1).cpu())
    ref_q, ref_sf, ref_fp4_ids, ref_fp4_w = dep_lamport_allgather_nvfp4.reference(
        [t.to(device) for t in all_x_coll],
        inv_s,
        [t.to(device) for t in all_ids],
        [t.to(device) for t in all_wts],
    )
    # Check finite rows (skip row 1 subnormal block where pure-PyTorch reference differs from CUDA).
    for r in range(world):
        row0 = r * 4
        _assert_nvfp4_unswizzled_close(
            fp4_q[row0 : row0 + 1],
            fp4_sf.view(world * 4, lat // 16)[row0 : row0 + 1].reshape(-1),
            ref_q[row0 : row0 + 1],
            ref_sf.view(world * 4, lat // 16)[row0 : row0 + 1].reshape(-1),
            float(inv_s.item()),
        )
        _assert_nvfp4_unswizzled_close(
            fp4_q[row0 + 2 : row0 + 4],
            fp4_sf.view(world * 4, lat // 16)[row0 + 2 : row0 + 4].reshape(-1),
            ref_q[row0 + 2 : row0 + 4],
            ref_sf.view(world * 4, lat // 16)[row0 + 2 : row0 + 4].reshape(-1),
            float(inv_s.item()),
        )
    assert torch.equal(fp4_ids.cpu(), ref_fp4_ids.cpu())
    torch.testing.assert_close(fp4_w.cpu(), ref_fp4_w.cpu(), atol=0.0, rtol=0.0)

    # 3. Uniform RS + RS_RMSNorm (BF16 / FP8 / NVFP4), rank-order cancellation, all -0.0, FP8 NaN.
    torch.manual_seed(200 + rank)
    mixed = torch.randn((world * 4, lat), dtype=torch.float32, device=device)
    nw = torch.randn((lat,), dtype=torch.bfloat16, device=device)
    fp8_s = torch.tensor([0.25], dtype=torch.float32, device=device)
    rs_out = dep_lamport_reducescatter(mixed, lam)
    rn_out = dep_lamport_reducescatter_rmsnorm(mixed, nw, 1e-6, lam)
    rn_b8, rn_q8 = dep_lamport_reducescatter_rmsnorm_fp8(mixed, nw, 1e-6, fp8_s, lam)
    rn_b4, rn_q4, rn_sf4 = dep_lamport_reducescatter_rmsnorm_nvfp4(mixed, nw, 1e-6, inv_s, lam)

    # Rank-order cancellation & all -0.0 test for uniform plain RS.
    cancel_vals = [16777216.0, -16777216.0, 1.0, 0.0] if world == 4 else [16777216.0, 1.0]
    cancel_mix = torch.full((world * 2, lat), cancel_vals[rank], dtype=torch.float32, device=device)
    for r in range(world):
        cancel_mix[r * 2 + 1].fill_(-0.0)
    rs_cancel = dep_lamport_reducescatter(cancel_mix, lam)

    # FP8 NaN preservation test for uniform RS_RMSNorm_FP8.
    nan_mix = mixed.clone()
    if rank == 0:
        for r in range(world):
            nan_mix[r * 4, 0] = float("nan")
    _, rn_nan_q8 = dep_lamport_reducescatter_rmsnorm_fp8(nan_mix, nw, 1e-6, fp8_s, lam)

    all_mixed = comm.allgather(mixed.cpu())
    all_cancel = comm.allgather(cancel_mix.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    ref_rs = dep_lamport_reducescatter.reference(all_mixed, rank)
    torch.testing.assert_close(rs_out.cpu(), ref_rs, atol=1e-4, rtol=1e-4)
    ref_cancel = dep_lamport_reducescatter.reference(all_cancel, rank)
    assert torch.equal(rs_cancel.cpu().view(torch.int32), ref_cancel.view(torch.int32))
    assert (rs_cancel.cpu()[1].view(torch.int32) == 0).all()
    if world == 4:
        assert (rs_cancel.cpu()[0] == 1.0).all()

    ref_rn = dep_lamport_reducescatter_rmsnorm.reference(all_mixed, nw.cpu(), 1e-6, rank)
    torch.testing.assert_close(rn_out.cpu().float(), ref_rn.float(), atol=2e-2, rtol=2e-2)
    ref_b8, ref_q8 = dep_lamport_reducescatter_rmsnorm_fp8.reference(
        all_mixed, nw.cpu(), 1e-6, fp8_s.cpu(), rank
    )
    torch.testing.assert_close(rn_b8.cpu().float(), ref_b8.float(), atol=2e-2, rtol=2e-2)
    # Compare FP8 quantization against the kernel's own BF16 RMSNorm output for exact quant check.
    inv_fp8_s = 1.0 / fp8_s.float().reshape(())
    expected_q8 = (
        torch.where(
            (rn_b8.float() * inv_fp8_s) == (rn_b8.float() * inv_fp8_s),
            (rn_b8.float() * inv_fp8_s).clamp(-448.0, 448.0),
            rn_b8.float() * inv_fp8_s,
        )
        .to(torch.float8_e4m3fn)
        .cpu()
    )
    _assert_fp8_equal(rn_q8, expected_q8)
    assert torch.isnan(rn_nan_q8.cpu()[0].float()).all()
    torch.testing.assert_close(rn_b4.cpu().float(), ref_rn.float(), atol=2e-2, rtol=2e-2)
    ref_b4, ref_q4_e2e, ref_sf4_e2e = dep_lamport_reducescatter_rmsnorm_nvfp4.reference(
        [t.to(device) for t in all_mixed], nw, 1e-6, inv_s, rank
    )
    assert ref_q4_e2e.shape == rn_q4.shape and ref_sf4_e2e.shape == rn_sf4.shape
    torch.testing.assert_close(rn_b4.cpu().float(), ref_b4.cpu().float(), atol=2e-2, rtol=2e-2)
    ref_q4_from_b4, ref_sf4_from_b4 = fp4_quantize.reference(
        rn_b4.contiguous(), inv_s, 16, False, True
    )
    _assert_nvfp4_swizzled_close(rn_q4, rn_sf4, ref_q4_from_b4, ref_sf4_from_b4.view(-1))
    # Deterministic block away from E2M1 rounding midpoints must match packed bytes bit-for-bit.
    det_mix = torch.full((world * 2, lat), 1.0 / float(world), dtype=torch.float32, device=device)
    det_nw = torch.tensor(
        [2.0 if (c % 2 == 0) else -4.0 for c in range(lat)], dtype=torch.bfloat16, device=device
    )
    det_b4, det_q4, det_sf4 = dep_lamport_reducescatter_rmsnorm_nvfp4(
        det_mix, det_nw, 1e-6, inv_s, lam
    )
    torch.cuda.synchronize()
    comm.Barrier()
    det_ref_q, det_ref_sf = fp4_quantize.reference(det_b4.contiguous(), inv_s, 16, False, True)
    assert torch.equal(det_q4.cpu(), det_ref_q.cpu())
    assert torch.equal(det_sf4.cpu(), det_ref_sf.view(-1).cpu())

    # 4. Ragged AG/NVFP4 AG + ragged RS/RS_RMSNorm (BF16, FP8, NVFP4) with full value parity.
    rlam = k_lam.build_dep_lamport_ragged(mapping, lat, topk, 8, 16, device)
    assert all(comm.allgather(rlam is not None))
    assert rlam is not None
    step_sizes = (
        [3] + [1] * (world - 1),
        [4] + [0] * (world - 1),
        [1, 5] + [1] * (world - 2),
        [2] * world,
    )
    for step, sizes in enumerate(step_sizes):
        own = sizes[rank]
        torch.manual_seed(300 + step * 10 + rank)
        rx = torch.randn((own, lat), dtype=torch.bfloat16, device=device)
        rids = torch.randint(0, 16, (own, topk), dtype=torch.int32, device=device) + rank * 16
        rw = torch.rand((own, topk), dtype=torch.float32, device=device) + float(rank)
        if step == 0 and own > 0:
            odd_buf = torch.randn((own * lat + 2,), dtype=torch.bfloat16, device=device)
            rx = odd_buf[1 : 1 + own * lat].view(own, lat)
        all_rx = comm.allgather(rx.cpu())
        all_rids = comm.allgather(rids.cpu())
        all_rw = comm.allgather(rw.cpu())
        if step % 2 == 0:
            ol, oi, ow = dep_lamport_allgather_ragged(rx, rids, rw, sizes, rlam)
            torch.cuda.synchronize()
            comm.Barrier()
            rl, ri, rwt = dep_lamport_allgather_ragged.reference(all_rx, all_rids, all_rw)
            assert torch.equal(ol.cpu().view(torch.int16), rl.view(torch.int16))
            assert torch.equal(oi.cpu(), ri)
            torch.testing.assert_close(ow.cpu(), rwt, atol=0.0, rtol=0.0)
        else:
            oq, osf, oi, ow = dep_lamport_allgather_ragged_nvfp4(rx, inv_s, rids, rw, sizes, rlam)
            torch.cuda.synchronize()
            comm.Barrier()
            rq, rsf, ri, rwt = dep_lamport_allgather_ragged_nvfp4.reference(
                [t.to(device) for t in all_rx],
                inv_s,
                [t.to(device) for t in all_rids],
                [t.to(device) for t in all_rw],
            )
            _assert_nvfp4_unswizzled_close(oq, osf, rq, rsf, float(inv_s.item()))
            assert torch.equal(oi.cpu(), ri.cpu())
            torch.testing.assert_close(ow.cpu(), rwt.cpu(), atol=0.0, rtol=0.0)

        rmix = torch.randn((sum(sizes), lat), dtype=torch.float32, device=device)
        all_rmix = comm.allgather(rmix.cpu())
        rrs = dep_lamport_reducescatter_ragged(rmix, sizes, rlam)
        torch.cuda.synchronize()
        comm.Barrier()
        ref_rrs = dep_lamport_reducescatter_ragged.reference(all_rmix, sizes, rank)
        torch.testing.assert_close(rrs.cpu(), ref_rrs, atol=1e-4, rtol=1e-4)

        for wb in (False, True):
            rrn = dep_lamport_reducescatter_ragged_rmsnorm(
                rmix, sizes, nw, 1e-6, rlam, wire_bf16=wb
            )
            rrn_b8, rrn_q8 = dep_lamport_reducescatter_ragged_rmsnorm_fp8(
                rmix, sizes, nw, 1e-6, fp8_s, rlam, wire_bf16=wb
            )
            rrn_b4, rrn_q4, rrn_sf4 = dep_lamport_reducescatter_ragged_rmsnorm_nvfp4(
                rmix, sizes, nw, 1e-6, inv_s, rlam, wire_bf16=wb
            )
            torch.cuda.synchronize()
            comm.Barrier()
            ref_rrn = dep_lamport_reducescatter_ragged_rmsnorm.reference(
                all_rmix, sizes, nw.cpu(), 1e-6, rank, wire_bf16=wb
            )
            assert rrn.shape == (own, lat)
            if own > 0:
                torch.testing.assert_close(rrn.cpu().float(), ref_rrn.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(
                    rrn_b8.cpu().float(), ref_rrn.float(), atol=2e-2, rtol=2e-2
                )
                expected_rq8 = (
                    torch.where(
                        (rrn_b8.float() * inv_fp8_s) == (rrn_b8.float() * inv_fp8_s),
                        (rrn_b8.float() * inv_fp8_s).clamp(-448.0, 448.0),
                        rrn_b8.float() * inv_fp8_s,
                    )
                    .to(torch.float8_e4m3fn)
                    .cpu()
                )
                _assert_fp8_equal(rrn_q8, expected_rq8)
                torch.testing.assert_close(
                    rrn_b4.cpu().float(), ref_rrn.float(), atol=2e-2, rtol=2e-2
                )
            else:
                assert rrn_b8.shape == (0, lat) and rrn_q8.shape == (0, lat)
                assert rrn_b4.shape == (0, lat) and rrn_q4.shape == (0, lat // 2)
                assert rrn_sf4.shape == (0,)
            ref_rb4, ref_rq4, ref_rsf4 = dep_lamport_reducescatter_ragged_rmsnorm_nvfp4.reference(
                [t.to(device) for t in all_rmix], sizes, nw, 1e-6, inv_s, rank, wire_bf16=wb
            )
            assert ref_rb4.shape == rrn_b4.shape
            assert ref_rq4.shape == rrn_q4.shape and ref_rsf4.shape == rrn_sf4.shape
            if own > 0:
                ref_rq4_b4, ref_rsf4_b4 = fp4_quantize.reference(
                    rrn_b4.contiguous(), inv_s, 16, False, True
                )
                _assert_nvfp4_swizzled_close(rrn_q4, rrn_sf4, ref_rq4_b4, ref_rsf4_b4.view(-1))

    # Ragged RS rank-order cancellation + all -0.0 + default FP32 wire precision check.
    cancel_sizes = [2] * world
    rag_cancel_mix = torch.full(
        (sum(cancel_sizes), lat), cancel_vals[rank], dtype=torch.float32, device=device
    )
    for r in range(world):
        rag_cancel_mix[r * 2 + 1].fill_(-0.0)
    rag_rs_cancel = dep_lamport_reducescatter_ragged(rag_cancel_mix, cancel_sizes, rlam)
    all_rag_cancel = comm.allgather(rag_cancel_mix.cpu())

    # Default wire_bf16=False preserves FP32 cancellation; explicit wire_bf16=True rounds remote.
    wire_sizes = [1] * world
    if rank == 0:
        wire_mix = torch.full((world, lat), 1.001953125, dtype=torch.float32, device=device)
    elif rank == 1:
        wire_mix = torch.full((world, lat), -1.0, dtype=torch.float32, device=device)
    else:
        wire_mix = torch.zeros((world, lat), dtype=torch.float32, device=device)
    ones_nw = torch.ones((lat,), dtype=torch.bfloat16, device=device)
    wire_default = dep_lamport_reducescatter_ragged_rmsnorm(
        wire_mix, wire_sizes, ones_nw, 1e-6, rlam
    )
    wire_optin = dep_lamport_reducescatter_ragged_rmsnorm(
        wire_mix, wire_sizes, ones_nw, 1e-6, rlam, wire_bf16=True
    )
    torch.cuda.synchronize()
    comm.Barrier()
    ref_rag_cancel = dep_lamport_reducescatter_ragged.reference(all_rag_cancel, cancel_sizes, rank)
    assert torch.equal(rag_rs_cancel.cpu().view(torch.int32), ref_rag_cancel.view(torch.int32))
    assert (rag_rs_cancel.cpu()[1].view(torch.int32) == 0).all()
    if world == 4:
        assert (rag_rs_cancel.cpu()[0] == 1.0).all()
    if rank == 1:
        assert float(wire_default.cpu()[0, 0].float()) > 0.5
        assert float(wire_optin.cpu()[0, 0].float()) == 0.0

    # 5. Deterministic 4-call slot-wrap check with empty-rank directions (AG, NVFP4 AG, and RS).
    # Use an MPI readiness handshake so fast ranks deterministically enqueue before the delayed rank.
    wrap_sizes = [0, 1] + [0] * (world - 2)
    wrap_own = wrap_sizes[rank]
    ag_wrap_outs = []
    if rank == 0:
        comm.recv(source=1, tag=101)
    for step in range(4):
        wx = torch.full((wrap_own, lat), float(step + 1), dtype=torch.bfloat16, device=device)
        wids = torch.full((wrap_own, topk), step + 10, dtype=torch.int32, device=device)
        ww = torch.full(
            (wrap_own, topk), float(step + 1) * 0.25, dtype=torch.float32, device=device
        )
        ol, oi, ow = dep_lamport_allgather_ragged(wx, wids, ww, wrap_sizes, rlam)
        ag_wrap_outs.append((ol, oi, ow))
        if rank == 1 and step == 0:
            comm.send(True, dest=0, tag=101)
    torch.cuda.synchronize()
    comm.Barrier()
    for step, (ol, oi, ow) in enumerate(ag_wrap_outs):
        assert float(ol.cpu()[0, 0].float()) == float(step + 1)
        assert int(oi.cpu()[0, 0].item()) == step + 10
        assert float(ow.cpu()[0, 0].item()) == float(step + 1) * 0.25

    ag4_wrap_outs = []
    if rank == 0:
        comm.recv(source=1, tag=102)
    for step in range(4):
        step_val = float(step + 1) * 1.5
        wx = torch.full((wrap_own, lat), step_val, dtype=torch.bfloat16, device=device)
        wids = torch.full((wrap_own, topk), step + 20, dtype=torch.int32, device=device)
        ww = torch.full((wrap_own, topk), float(step + 1) * 0.5, dtype=torch.float32, device=device)
        oq, osf, oi, ow = dep_lamport_allgather_ragged_nvfp4(wx, inv_s, wids, ww, wrap_sizes, rlam)
        ag4_wrap_outs.append((step_val, oq, osf, oi, ow))
        if rank == 1 and step == 0:
            comm.send(True, dest=0, tag=102)
    torch.cuda.synchronize()
    comm.Barrier()
    for step, (step_val, oq, osf, oi, ow) in enumerate(ag4_wrap_outs):
        assert int(oi.cpu()[0, 0].item()) == step + 20
        assert float(ow.cpu()[0, 0].item()) == float(step + 1) * 0.5
        dq = _dequant_nvfp4_unswizzled(oq, osf, float(inv_s.item()))
        torch.testing.assert_close(dq, torch.full_like(dq, step_val), atol=0.5, rtol=5e-2)

    rs_wrap_outs = []
    if rank == 1:
        comm.recv(source=0, tag=103)
    for step in range(4):
        wmix = torch.full(
            (sum(wrap_sizes), lat),
            float(step + 1) if rank == 0 else 0.0,
            dtype=torch.float32,
            device=device,
        )
        rrs = dep_lamport_reducescatter_ragged(wmix, wrap_sizes, rlam)
        rs_wrap_outs.append(rrs)
        if rank == 0 and step == 0:
            comm.send(True, dest=1, tag=103)
    torch.cuda.synchronize()
    comm.Barrier()
    if rank == 1:
        for step, rrs in enumerate(rs_wrap_outs):
            assert float(rrs.cpu()[0, 0].item()) == float(step + 1)

    # 6. CUDA Graph replay across the 3-slot ring (4 replays) with full multi-rank & sign checks.
    g_sizes = [1, 0] + [1] * (world - 2)
    g_own = g_sizes[rank]
    g_x = torch.zeros((g_own, lat), dtype=torch.bfloat16, device=device)
    g_ids = torch.zeros((g_own, topk), dtype=torch.int32, device=device)
    g_w = torch.zeros((g_own, topk), dtype=torch.float32, device=device)
    g_mix = torch.zeros((sum(g_sizes), lat), dtype=torch.float32, device=device)
    # Prime graph path once eagerly before capture.
    _ = dep_lamport_allgather_ragged(g_x, g_ids, g_w, g_sizes, rlam)
    _ = dep_lamport_reducescatter_ragged_rmsnorm(g_mix, g_sizes, ones_nw, 1e-6, rlam)
    torch.cuda.synchronize()
    comm.Barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_ol, g_oi, g_ow = dep_lamport_allgather_ragged(g_x, g_ids, g_w, g_sizes, rlam)
        g_rrn = dep_lamport_reducescatter_ragged_rmsnorm(g_mix, g_sizes, ones_nw, 1e-6, rlam)
    for step in range(4):
        sign = 1.0 if step % 2 == 0 else -1.0
        g_x.fill_(sign * float(step + 1 + rank))
        g_ids.fill_(step + 30 + rank)
        g_w.fill_(float(step + 1) + 0.1 * rank)
        g_mix.fill_(sign * float(step + 1 + rank))
        all_gx = comm.allgather(g_x.cpu())
        all_gids = comm.allgather(g_ids.cpu())
        all_gw = comm.allgather(g_w.cpu())
        all_gmix = comm.allgather(g_mix.cpu())
        graph.replay()
        torch.cuda.synchronize()
        comm.Barrier()
        ref_gol, ref_goi, ref_gow = dep_lamport_allgather_ragged.reference(all_gx, all_gids, all_gw)
        assert torch.equal(g_ol.cpu().view(torch.int16), ref_gol.view(torch.int16))
        assert torch.equal(g_oi.cpu(), ref_goi)
        torch.testing.assert_close(g_ow.cpu(), ref_gow, atol=0.0, rtol=0.0)
        ref_grrn = dep_lamport_reducescatter_ragged_rmsnorm.reference(
            all_gmix, g_sizes, ones_nw.cpu(), 1e-6, rank
        )
        if g_own > 0:
            torch.testing.assert_close(g_rrn.cpu().float(), ref_grrn.float(), atol=2e-2, rtol=2e-2)
    del graph

    # 7. Wide-row ragged NVFP4 AG (ROW_TILE >= 512), small-capacity warmup, and RS cap check.
    wide_lat = 2048
    wide_rlam = k_lam.build_dep_lamport_ragged(mapping, wide_lat, topk, 2, 2 * world, device)
    assert all(comm.allgather(wide_rlam is not None))
    assert wide_rlam is not None
    w_sizes = [2] + [1] * (world - 1)
    w_own = w_sizes[rank]
    wx_wide = torch.randn((w_own, wide_lat), dtype=torch.bfloat16, device=device)
    wids_wide = torch.randint(0, 16, (w_own, topk), dtype=torch.int32, device=device)
    ww_wide = torch.rand((w_own, topk), dtype=torch.float32, device=device)
    wq_wide, wsf_wide, wi_wide, wwt_wide = dep_lamport_allgather_ragged_nvfp4(
        wx_wide, inv_s, wids_wide, ww_wide, w_sizes, wide_rlam
    )
    all_wx_wide = comm.allgather(wx_wide.cpu())
    all_wi_wide = comm.allgather(wids_wide.cpu())
    all_ww_wide = comm.allgather(ww_wide.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    rwq, rwsf, rwi, rww = dep_lamport_allgather_ragged_nvfp4.reference(
        [t.to(device) for t in all_wx_wide],
        inv_s,
        [t.to(device) for t in all_wi_wide],
        [t.to(device) for t in all_ww_wide],
    )
    _assert_nvfp4_unswizzled_close(wq_wide, wsf_wide, rwq, rwsf, float(inv_s.item()))
    assert torch.equal(wi_wide.cpu(), rwi.cpu())
    torch.testing.assert_close(wwt_wide.cpu(), rww.cpu(), atol=0.0, rtol=0.0)
    wide_rlam.close(mapping)
    small_rlam = k_lam.build_dep_lamport_ragged(mapping, lat, topk, 1, world, device)
    assert all(comm.allgather(small_rlam is not None))
    assert small_rlam is not None
    sx = torch.ones((1, lat), dtype=torch.bfloat16, device=device)
    sids = torch.zeros((1, topk), dtype=torch.int32, device=device)
    sw = torch.ones((1, topk), dtype=torch.float32, device=device)
    sol, _, _ = dep_lamport_allgather_ragged(sx, sids, sw, [1] * world, small_rlam)
    torch.cuda.synchronize()
    comm.Barrier()
    assert sol.shape == (world, lat)

    capped_rlam = k_lam.build_dep_lamport_ragged(mapping, lat, topk, 512, 8, device)
    assert all(comm.allgather(capped_rlam is not None))
    assert capped_rlam is not None and capped_rlam.rs is not None
    assert capped_rlam.max_rs_rank_rows == 8
    assert capped_rlam.rs.max_words == world * 8 * lat + world
    cap_sizes = [8] + [0] * (world - 1)
    cap_mix = torch.ones((8, lat), dtype=torch.float32, device=device)
    cap_rs = dep_lamport_reducescatter_ragged(cap_mix, cap_sizes, capped_rlam)
    torch.cuda.synchronize()
    comm.Barrier()
    if rank == 0:
        assert (cap_rs.cpu() == float(world)).all()

    # 8. LMHead FP8 AG (incl. NaN) + A2A transpose (world-1 slots, odd offset) + argmax (incl. alias).
    lm = k_lam.build_dep_lmhead_lamport(mapping, 128, 64, 4, 8, device)
    assert all(comm.allgather(lm is not None))
    assert lm is not None and lm.a2a is not None
    assert lm.a2a.max_words == (world - 1) * 8 * 64
    assert lm.arg.max_words == 256  # Both worlds need up to 128 (score, index) pairs.
    hx = torch.randn((2, 128), dtype=torch.bfloat16, device=device)
    hx[1, 3] = float("nan")
    hq = dep_lmhead_allgather_fp8(hx, fp8_s, lm)
    all_hx = comm.allgather(hx.cpu())

    # Non-power-of-two scale (12.6875 / 7.0) locks GPU reciprocal-multiply rounding against reference.
    hx_mid = hx.clone()
    hx_mid[0, 0] = 12.6875
    scale_7 = torch.tensor([7.0], dtype=torch.float32, device=device)
    hq_mid = dep_lmhead_allgather_fp8(hx_mid, scale_7, lm)
    all_hx_mid = comm.allgather(hx_mid.cpu())

    # Odd-storage-offset BF16 A2A transpose check.
    bf16_base = torch.randn((world * 2 * 64 + 2,), dtype=torch.bfloat16, device=device)
    bf16_odd = bf16_base[1 : 1 + world * 2 * 64].view(world * 2, 64)
    full_bf16_odd = dep_lmhead_alltoall_transpose(bf16_odd, lm)
    all_bf16_odd = comm.allgather(bf16_odd.cpu())

    # Argmax with 4 rows per rank: finite values, per-owner NaNs, -0.0/+0.0 tie, and negative
    # subnormals whose encoded key matches the general SENTINEL (0xFFC08000).
    m_arg = 4
    logits = torch.randn((world * m_arg, 64), dtype=torch.float32, device=device)
    sub_neg_1 = torch.tensor([-0x7FC17FC2], dtype=torch.int32).view(torch.float32).item()
    sub_neg_2 = torch.tensor([-0x7FC17FC1], dtype=torch.int32).view(torch.float32).item()
    for owner in range(world):
        base_r = owner * m_arg
        # Row 1: NaN on owner's own shard (wins with smallest global index).
        if rank == owner:
            logits[base_r + 1, 3] = float("nan")
        # Row 2: cross-rank signed-zero tie (-0.0 on rank 0 col 7 vs +0.0 on rank 1 col 1 -> 7).
        logits[base_r + 2].fill_(-1.0)
        if rank == 0:
            logits[base_r + 2, 7] = -0.0
        elif rank == 1:
            logits[base_r + 2, 1] = +0.0
        # Row 3: adjacent negative subnormals (sub_neg_1 > sub_neg_2 -> rank 1 col 0 wins).
        logits[base_r + 3].fill_(-10.0)
        if rank == 0:
            logits[base_r + 3, 0] = sub_neg_2
        elif rank == 1:
            logits[base_r + 3, 0] = sub_neg_1
    full = dep_lmhead_alltoall_transpose(logits, lm)
    toks = dep_lmhead_argmax_exchange(logits, lm)
    # Aliased out overlapping shard_out must stay safe via temporary staging.
    alias_logits = logits.clone()
    alias_out = alias_logits[0, :m_arg].view(torch.int32)
    alias_ret = dep_lmhead_argmax_exchange(alias_logits, lm, out=alias_out)
    all_logits = comm.allgather(logits.cpu())
    torch.cuda.synchronize()
    comm.Barrier()

    # Both LM-head validators must reject integer logits.
    int_logits = torch.zeros((world * 2, 64), dtype=torch.int32, device=device)
    for bad_op in (dep_lmhead_alltoall_transpose, dep_lmhead_argmax_exchange):
        rejected = False
        try:
            bad_op.is_valid(int_logits, lm)
        except AssertionError:
            rejected = True
        assert rejected, f"{bad_op.__class__.__name__}.is_valid must reject int32 logits"

    ref_hq = dep_lmhead_allgather_fp8.reference(all_hx, fp8_s.cpu())
    _assert_fp8_equal(hq, ref_hq)
    assert torch.isnan(hq.cpu()[rank * 2 + 1, 3].float())
    _assert_fp8_equal(hq_mid, dep_lmhead_allgather_fp8.reference(all_hx_mid, scale_7.cpu()))
    ref_bf16_odd = dep_lmhead_alltoall_transpose.reference(all_bf16_odd, rank)
    assert torch.equal(full_bf16_odd.cpu().view(torch.int16), ref_bf16_odd.view(torch.int16))
    ref_full = dep_lmhead_alltoall_transpose.reference(all_logits, rank)
    torch.testing.assert_close(full.cpu(), ref_full, equal_nan=True)
    # NaN wins over finite values; ties (including -0.0 vs +0.0) select the smallest global index.
    ref_toks = dep_lmhead_argmax_exchange.reference(all_logits, rank)
    assert torch.equal(toks.cpu(), ref_toks)
    assert alias_ret.data_ptr() == alias_out.data_ptr()
    assert torch.equal(alias_out.cpu(), ref_toks)
    assert int(toks.cpu()[2].item()) == 7
    assert int(toks.cpu()[3].item()) == 64

    # Greedy-only LM-head handle (include_transpose=False) skips a2a allocation & warms SPLITS=1.
    # Exercise m=64 per rank (128 total rows at DEP2, 256 at DEP4) across publish+consume argmax.
    lm_greedy = k_lam.build_dep_lmhead_lamport(
        mapping, 128, 64, 4, 64, device, include_transpose=False
    )
    assert all(comm.allgather(lm_greedy is not None))
    assert lm_greedy is not None and lm_greedy.a2a is None
    with pytest.raises(AssertionError):
        dep_lmhead_alltoall_transpose.is_valid(logits, lm_greedy)
    g64_logits = torch.randn((world * 64, 64), dtype=torch.float32, device=device)
    g64_toks = dep_lmhead_argmax_exchange(g64_logits, lm_greedy)
    all_g64 = comm.allgather(g64_logits.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    assert torch.equal(g64_toks.cpu(), dep_lmhead_argmax_exchange.reference(all_g64, rank))
    lm_greedy.close(mapping)

    # FP32 LM-head ring with odd vocab_shard=3 skips BF16 transpose warmup and runs FP32 ops.
    lm_odd = k_lam.build_dep_lmhead_lamport(mapping, 128, 3, 4, 4, device)
    assert all(comm.allgather(lm_odd is not None))
    assert lm_odd is not None
    odd_logits = torch.randn((world * 2, 3), dtype=torch.float32, device=device)
    odd_full = dep_lmhead_alltoall_transpose(odd_logits, lm_odd)
    odd_toks = dep_lmhead_argmax_exchange(odd_logits, lm_odd)
    all_odd_logits = comm.allgather(odd_logits.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    ref_odd_full = dep_lmhead_alltoall_transpose.reference(all_odd_logits, rank)
    torch.testing.assert_close(odd_full.cpu(), ref_odd_full, atol=0.0, rtol=0.0)
    assert torch.equal(odd_toks.cpu(), dep_lmhead_argmax_exchange.reference(all_odd_logits, rank))
    lm_odd.close(mapping)

    # Odd BF16 vocab_shard=3 is rejected when include_transpose=True, but succeeds greedy-only.
    lm_odd_bf16_tr = k_lam.build_dep_lmhead_lamport(
        mapping, 128, 3, 2, 4, device, include_transpose=True
    )
    assert all(comm.allgather(lm_odd_bf16_tr is None))
    lm_odd_bf16 = k_lam.build_dep_lmhead_lamport(
        mapping, 128, 3, 2, 4, device, include_transpose=False
    )
    assert all(comm.allgather(lm_odd_bf16 is not None))
    assert lm_odd_bf16 is not None and lm_odd_bf16.a2a is None
    odd_bf16_hx = torch.randn((2, 128), dtype=torch.bfloat16, device=device)
    odd_bf16_hq = dep_lmhead_allgather_fp8(odd_bf16_hx, fp8_s, lm_odd_bf16)
    all_odd_bf16_hx = comm.allgather(odd_bf16_hx.cpu())
    odd_bf16_logits = torch.randn((world * 2, 3), dtype=torch.bfloat16, device=device)
    odd_bf16_toks = dep_lmhead_argmax_exchange(odd_bf16_logits, lm_odd_bf16)
    all_odd_bf16_logits = comm.allgather(odd_bf16_logits.cpu())
    torch.cuda.synchronize()
    comm.Barrier()
    _assert_fp8_equal(odd_bf16_hq, dep_lmhead_allgather_fp8.reference(all_odd_bf16_hx, fp8_s.cpu()))
    assert torch.equal(
        odd_bf16_toks.cpu(), dep_lmhead_argmax_exchange.reference(all_odd_bf16_logits, rank)
    )
    lm_odd_bf16.close(mapping)

    # 9. Cross-rank geometry mismatch, non-default current device, and fault-injection consensus.
    bad_rows = 4 if rank == 0 else 8
    mismatch_lam = k_lam.build_dep_lamport(mapping, lat, topk, bad_rows, device)
    assert all(comm.allgather(mismatch_lam is None))
    mismatch_lm = k_lam.build_dep_lmhead_lamport(mapping, 128, 64, 4, bad_rows, device)
    assert all(comm.allgather(mismatch_lm is None))

    # Different rank preferences must leave the ordinary rings available to all peers.
    if rank == 1:
        torch.cuda.set_device(0)
    try:
        with patch.object(k_rubin, "USE_RUBIN_DEP_SC_RS", rank != 0):
            devctx_lam = k_lam.build_dep_lamport(mapping, lat, topk, 4, device)
    finally:
        torch.cuda.set_device(rank)
    assert all(comm.allgather(devctx_lam is not None))
    assert devctx_lam is not None
    assert all(comm.allgather(devctx_lam.rubin_sc is None))
    orig_close_dev = cudart.cudaIpcCloseMemHandle
    orig_free_dev = cudart.cudaFree
    close_devices: list[int] = []
    if rank == 1:

        def _check_close_dev(ptr: int) -> Any:
            close_devices.append(int(torch.cuda.current_device()))
            return orig_close_dev(ptr)

        def _check_free_dev(ptr: int) -> Any:
            close_devices.append(int(torch.cuda.current_device()))
            return orig_free_dev(ptr)

        cudart.cudaIpcCloseMemHandle = _check_close_dev
        cudart.cudaFree = _check_free_dev
        torch.cuda.set_device(0)
    try:
        devctx_lam.close(mapping)
    finally:
        cudart.cudaIpcCloseMemHandle = orig_close_dev
        cudart.cudaFree = orig_free_dev
        torch.cuda.set_device(rank)
    if rank == 1:
        assert len(close_devices) >= 1 and all(d == rank for d in close_devices), (
            f"close() must run on ring device {rank}, saw {close_devices}"
        )

    orig_open = cudart.cudaIpcOpenMemHandle
    orig_close = cudart.cudaIpcCloseMemHandle
    open_calls = 0
    closed_ptrs: list[int] = []
    if rank == 1:

        def _fail_open(*args: Any, **kwargs: Any) -> Any:
            nonlocal open_calls
            open_calls += 1
            if world > 2 and open_calls == 1:
                return orig_open(*args, **kwargs)
            return (cudart.cudaError_t.cudaErrorInvalidValue, 0)

        def _track_close(ptr: int) -> Any:
            closed_ptrs.append(int(ptr))
            return orig_close(ptr)

        cudart.cudaIpcOpenMemHandle = _fail_open
        cudart.cudaIpcCloseMemHandle = _track_close
    try:
        failed_open = k_lam.build_dep_lamport(mapping, lat, topk, max_rows, device)
    finally:
        cudart.cudaIpcOpenMemHandle = orig_open
        cudart.cudaIpcCloseMemHandle = orig_close
    assert all(comm.allgather(failed_open is None))
    if rank == 1 and world > 2:
        assert len(closed_ptrs) >= 1, "rollback must close previously opened peer IPC handles"

    orig_malloc = cudart.cudaMalloc
    if rank == 1:

        def _fail_malloc(*_args: Any, **_kwargs: Any) -> tuple[Any, int]:
            return (cudart.cudaError_t.cudaErrorMemoryAllocation, 0)

        cudart.cudaMalloc = _fail_malloc
    try:
        failed_malloc = k_lam.build_dep_lamport(mapping, lat, topk, max_rows, device)
    finally:
        cudart.cudaMalloc = orig_malloc
    assert all(comm.allgather(failed_malloc is None))

    orig_memset = cuda.cuMemsetD32
    memset_calls = 0
    if rank == 1:

        def _fail_rs_memset(*args: Any, **kwargs: Any) -> Any:
            nonlocal memset_calls
            memset_calls += 1
            if memset_calls == 2:
                return (cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY,)
            return orig_memset(*args, **kwargs)

        cuda.cuMemsetD32 = _fail_rs_memset
    try:
        ag_only = k_lam.build_dep_lamport_ragged(mapping, lat, topk, 4, 8, device)
    finally:
        cuda.cuMemsetD32 = orig_memset
    ag_only_ok = ag_only is not None and ag_only.rs is None and ag_only.max_rs_rank_rows == 0
    assert all(comm.allgather(ag_only_ok))
    if ag_only is not None:
        ag_only.close(mapping)

    orig_launch_ag = k_lam._launch_allgather
    if rank == 1:

        def _fail_warmup_prep(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("warmup_specs") is not None:
                raise RuntimeError("injected warmup prep failure")
            return orig_launch_ag(*args, **kwargs)

        k_lam._launch_allgather = _fail_warmup_prep
    try:
        failed_warm = k_lam.build_dep_lamport(mapping, lat, topk, max_rows, device)
    finally:
        k_lam._launch_allgather = orig_launch_ag
    assert all(comm.allgather(failed_warm is None))

    # Verify deferred CUDA module load errors (including PTXASError) trigger consensus fallback.
    ptxas_cls = getattr(
        getattr(getattr(k_lam.triton, "runtime", None), "errors", None), "PTXASError", None
    )
    load_exc: BaseException = (
        ptxas_cls("injected PTXAS module load failure")
        if ptxas_cls is not None
        else RuntimeError("injected module load failure")
    )
    orig_ag_warmup = k_lam._dep_lamport_allgather_kernel.warmup
    if rank == 1:

        class _FailingCompiled:
            @property
            def run(self) -> Any:
                raise load_exc

        def _fail_module_load(*_args: Any, **_kwargs: Any) -> Any:
            return _FailingCompiled()

        k_lam._dep_lamport_allgather_kernel.warmup = _fail_module_load
    try:
        failed_load = k_lam.build_dep_lamport(mapping, lat, topk, max_rows, device)
    finally:
        k_lam._dep_lamport_allgather_kernel.warmup = orig_ag_warmup
    assert all(comm.allgather(failed_load is None))

    lam.close(mapping)
    rlam.close(mapping)
    small_rlam.close(mapping)
    capped_rlam.close(mapping)
    lm.close(mapping)
    torch.cuda.synchronize()
    comm.Barrier()


def _visible_gpu_ids(world: int) -> str:
    visible = [
        d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()
    ]
    if not visible:
        visible = [str(i) for i in range(torch.cuda.device_count())]
    return ",".join(visible[:world])


def _require_multi_gpu_ipc_capability(world: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"Requires >= {world} CUDA GPUs")
    if shutil.which("mpirun") is None:
        pytest.skip("Requires mpirun")
    from tensorrt_llm.bindings import BuildInfo

    if not BuildInfo.ENABLE_MULTI_DEVICE:
        pytest.skip("Requires ENABLE_MULTI_DEVICE build")
    for dev in range(world):
        cc = torch.cuda.get_device_capability(dev)
        if cc not in ((10, 0), (10, 3), (10, 7)):
            pytest.skip(
                f"Requires SM100/SM103/SM107 GPUs for NVFP4 DEP Lamport tests, got SM{cc[0]}{cc[1]}"
            )
    for i in range(world):
        for j in range(i + 1, world):
            if not (
                torch.cuda.can_device_access_peer(i, j) and torch.cuda.can_device_access_peer(j, i)
            ):
                pytest.skip(f"Requires bidirectional CUDA P2P access between GPUs {i} and {j}")


def _run_multi_gpu_ipc_test(world: int, *, rubin_ragged: bool = False) -> None:
    _require_multi_gpu_ipc_capability(world)
    cmd = [
        "mpirun",
        "--allow-run-as-root",
        "--oversubscribe",
        "-n",
        str(world),
        sys.executable,
        str(Path(__file__).resolve()),
        "--mpi-worker",
    ]
    if rubin_ragged:
        if any(torch.cuda.get_device_capability(i) != (10, 7) for i in range(world)):
            pytest.skip(f"Requires {world} Rubin SM107 GPUs")
        cmd.append("--rubin-ragged")
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "TLLM_DISABLE_MPI" and not k.startswith(_STRIP_MPI_PREFIXES)
    }
    env["CUDA_VISIBLE_DEVICES"] = _visible_gpu_ids(world)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    def _kill_and_drain() -> tuple[str, str]:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            return proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.wait()
            return "", "<timed out draining worker output after SIGKILL>"

    try:
        stdout, stderr = proc.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        stdout, stderr = _kill_and_drain()
        raise AssertionError(
            f"{world}-rank DEP Lamport MPI test timed out after 180s\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        ) from None
    except BaseException:
        if proc.poll() is None:
            _kill_and_drain()
        raise
    assert proc.returncode == 0, (
        f"{world}-rank mpirun exited {proc.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )


@pytest.mark.gpu2
def test_dep_lamport_multi_gpu_ipc_world2() -> None:
    """Exercise all DEP2 Lamport collectives, edge cases, and fault-injection consensus."""
    _run_multi_gpu_ipc_test(2)


@pytest.mark.gpu4
def test_dep_lamport_multi_gpu_ipc_world4() -> None:
    """Exercise all DEP4 Lamport collectives, edge cases, and fault-injection consensus."""
    _run_multi_gpu_ipc_test(4)


@pytest.mark.gpu4
def test_rubin_dep4_wide_fp8() -> None:
    # MV2-EXCEPTION(unit-test): the wide FP8 path failed at the publisher FFI in #24567.
    _run_multi_gpu_ipc_test(4, rubin_ragged=True)


@pytest.mark.gpu2
def test_rubin_dep2_empty_rank_nvfp4() -> None:
    _run_multi_gpu_ipc_test(2, rubin_ragged=True)


if __name__ == "__main__":
    if "--mpi-worker" in sys.argv:
        try:
            _run_mpi_worker()
        except BaseException:
            import traceback

            from mpi4py import MPI

            traceback.print_exc()
            sys.stderr.flush()
            MPI.COMM_WORLD.Abort(1)
