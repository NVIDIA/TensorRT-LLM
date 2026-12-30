# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract and CUDA parity tests for Nemotron Shortcut GDP prefill and replay ops."""

from __future__ import annotations

import importlib
import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp_replay import (
    _warmup_row_counts,
    gdp_replay_decode,
    prepare_replay_weights,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.ssm import (
    gdp_chunked as gdp_chunked_kernels,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.ssm.gdp_conv_prefill import (
    tensors_overlap,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunked import (
    gather_state_to_fp32,
    gdp_chunked_prefill,
    gdp_state_gather_fp32,
    gdp_state_scatter,
    scatter_fp32_to_state,
    supports_chunked_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_conv_prefill import (
    fast_causal_conv1d_fwd,
    gdp_conv_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_norm import (
    gdp_gated_rmsnorm,
    gdp_gated_rmsnorm_fast,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_recurrent import (
    gdp_ordered_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_replay_decode import (
    gdp_replay_decode_op,
)
from tensorrt_llm._torch.modules.nemotron_shortcut import gdp_replay_kernels, gdp_replay_state
from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_region import GdpReplayRegion
from tensorrt_llm._torch.pyexecutor import device_copy

_ALL_SSM_OPS = (
    gdp_conv_prefill,
    gdp_state_gather_fp32,
    gdp_state_scatter,
    gdp_chunked_prefill,
    gdp_gated_rmsnorm,
    gdp_ordered_prefill,
    gdp_replay_decode_op,
)

# sm_100 / sm_103 / sm_107 run the CuTe replay kernels and sm_90 the Triton package _gdp_replay_sm90,
# which folds an FP32 checkpoint only (no stochastic rounding) and has no fused conv + GDP kernel.
_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
_REPLAY_GPU = torch.cuda.is_available() and (
    _SM90 or torch.cuda.get_device_capability() in ((10, 0), (10, 3), (10, 7))
)


@pytest.mark.cpu_only
def test_gdp_ops_cells_and_cpu_contracts():
    """Verify every SSM OpWrapper declares CELLS/ARCHS and executes pure PyTorch references."""
    for op in _ALL_SSM_OPS:
        assert op.CELLS, f"{op.__class__.__name__} must declare CELLS"
        assert op.ARCHS, f"{op.__class__.__name__} must declare ARCHS"

    # Bounded warmup buckets avoid O(capacity) compilation on large max_batch_size.
    buckets = _warmup_row_counts(2048, batch_sizes=[1, 4, 16, 48])
    assert len(buckets) <= 12 and 48 in buckets and 2048 in buckets

    # prepare_replay_weights packs (a_log, dt_bias) into contiguous FP32 [2, H] in exact row order.
    layer = {
        "gdp_a_log": torch.tensor([-1.0, 0.0, 0.5], dtype=torch.bfloat16),
        "gdp_dt_bias": torch.tensor([0.1, -0.2, 0.3], dtype=torch.bfloat16),
    }
    prepare_replay_weights(layer)
    assert layer["gdp_gate_params"].shape == (2, 3)
    assert layer["gdp_gate_params"].dtype == torch.float32
    assert layer["gdp_gate_params"].is_contiguous()
    assert torch.equal(layer["gdp_gate_params"][0], layer["gdp_a_log"].float())
    assert torch.equal(layer["gdp_gate_params"][1], layer["gdp_dt_bias"].float())

    # Byte-range overlap helper catches shifted views while allowing disjoint slices.
    buf = torch.zeros((6, 64), dtype=torch.bfloat16)
    assert tensors_overlap(buf[:-1], buf[1:]) is True
    assert tensors_overlap(buf[1:], buf[:-1]) is True
    assert tensors_overlap(buf[:3], buf[3:]) is False

    # CPU rejection + aliasing / bad conv_ring shape rejection.
    raw = torch.zeros((4, 64), dtype=torch.bfloat16)
    w = torch.zeros((64, 4), dtype=torch.bfloat16)
    st = torch.zeros((2, 64, 3), dtype=torch.bfloat16)
    off = torch.tensor([0, 4], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)
    resumed = torch.tensor([False], dtype=torch.bool)
    out = torch.empty_like(raw)
    assert fast_causal_conv1d_fwd(raw, w, st, off, slots, resumed, out, 4) is False

    # Pure PyTorch reference checks on CPU (slot == -1 inactive safety and sentinel preservation).
    src = torch.randn((3, 4, 16, 32), dtype=torch.float16)
    dst_fp32 = torch.full((3, 4, 16, 32), 7.0, dtype=torch.float32)
    s_slots = torch.tensor([2, -1, 0], dtype=torch.int32)
    s_res = torch.tensor([True, True, False], dtype=torch.bool)
    gdp_state_gather_fp32.reference(src, dst_fp32, s_slots, s_res, True)
    torch.testing.assert_close(dst_fp32[0], src[2].float())
    assert dst_fp32[1].abs().sum() == 0 and dst_fp32[2].abs().sum() == 0

    dst_pool = torch.full_like(src, 3.25)
    dst_fp32[1].fill_(5.5)
    dst_fp32[2].fill_(1.5)
    gdp_state_scatter.reference(dst_fp32, dst_pool, s_slots)
    torch.testing.assert_close(dst_pool[2], src[2])
    torch.testing.assert_close(dst_pool[0], torch.full_like(dst_pool[0], 1.5))
    torch.testing.assert_close(dst_pool[1], torch.full_like(dst_pool[1], 3.25))

    # Non-power-of-two 4x48 heads must normalize per 48-wide head (not regroup into 3x64),
    # preserve supplied out buffers, and detect partially overlapping destinations.
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_norm import (
        _out_is_independent_or_in_place_x,
    )

    x48 = torch.cat(
        [torch.full((2, 1, 48), float(i + 1), dtype=torch.bfloat16) for i in range(4)], dim=1
    )
    z48 = torch.ones((2, 192), dtype=torch.bfloat16)
    w48 = torch.ones((192,), dtype=torch.bfloat16)
    out48 = torch.empty((2, 192), dtype=torch.bfloat16)
    got48 = gdp_gated_rmsnorm(x48, z48, w48, 1e-6, out=out48)
    assert got48.data_ptr() == out48.data_ptr()
    ref48 = gdp_gated_rmsnorm.reference(x48, z48, w48, 1e-6)
    torch.testing.assert_close(got48, ref48, atol=1e-2, rtol=1e-2)
    regrouped64 = gdp_gated_rmsnorm.reference(x48.reshape(2, 3, 64), z48, w48, 1e-6)
    assert not torch.allclose(got48, regrouped64, atol=1e-2, rtol=1e-2)

    alias_buf = torch.zeros((4, 64), dtype=torch.bfloat16)
    assert _out_is_independent_or_in_place_x(alias_buf[:3], alias_buf[:3], z48[:, :64], w48[:64])
    assert not _out_is_independent_or_in_place_x(
        alias_buf[1:], alias_buf[:-1], z48[:, :64], w48[:64]
    )
    assert not _out_is_independent_or_in_place_x(
        alias_buf[:2], z48[:, :64], alias_buf[:2], w48[:64]
    )


@pytest.mark.cpu_only
def test_gdp_replay_provider_vendor_lock_and_copy_sites(monkeypatch):
    """Verify public provider preference, vendor lock metadata, copy sites, and error checks."""
    from tensorrt_llm._torch.modules.nemotron_shortcut import _gdp_conv_replay

    # Vendor lock pins the immutable upstream revision and records local modifications.
    assert _gdp_conv_replay.UPSTREAM_REPO == "https://github.com/flashinfer-ai/flashinfer"
    assert _gdp_conv_replay.UPSTREAM_PR == 10771
    assert _gdp_conv_replay.UPSTREAM_COMMIT == "d7077c9ef"
    assert len(_gdp_conv_replay.LOCAL_CHANGES) >= 1

    # Replay copy sites use _torch/pyexecutor/device_copy.py CopySiteEnum.
    assert issubclass(gdp_replay_state.GdpReplayCopySite, device_copy.CopySiteEnum)
    assert gdp_replay_state.GdpReplayCopySite.REPLAY_INDICES.name == "REPLAY_INDICES"
    assert gdp_replay_state.GdpReplayCopySite.HAND_OFF_SLOTS.name == "HAND_OFF_SLOTS"
    assert "DeviceCopyBuffer" in inspect.getsource(GdpReplayRegion.bind)
    assert "GdpReplayCopySite.REPLAY_INDICES" in inspect.getsource(GdpReplayRegion.bind)

    # All six vendored CuTe kernel classes register class-name profiler prefixes.
    from pathlib import Path

    vendor_dir = Path(_gdp_conv_replay.__file__).resolve().parent / "gdp_conv_replay_kernels"
    expected_prefixes = (
        ("conv.py", "RingConvKernel"),
        ("fused.py", "FusedConvGdpKernel"),
        ("gated_norm.py", "GatedNormKernel"),
        ("gated_norm.py", "GatedRmsNormKernel"),
        ("gdp.py", "GdpReplayKernel"),
        ("materialize.py", "MaterializeKernel"),
    )
    for rel_file, cls_name in expected_prefixes:
        source = (vendor_dir / rel_file).read_text(encoding="utf-8")
        assert f"{cls_name}.kernel.set_name_prefix(" in source
        assert f"{cls_name}.__name__" in source
        assert "remove_cutlass_symbol=True" in source
        assert "keep_mangled_name=False" in source

    # Error discrimination separates absent optional CUTLASS/cuDNN backends from broken installs.
    assert gdp_replay_state.is_missing_replay_backend(
        ModuleNotFoundError("no cutlass", name="cutlass")
    )
    assert gdp_replay_state.is_missing_replay_backend(
        ModuleNotFoundError("no cutlass.cute", name="cutlass.cute")
    )
    assert not gdp_replay_state.is_missing_replay_backend(
        ModuleNotFoundError("broken flashinfer", name="flashinfer._missing")
    )
    assert not gdp_replay_state.is_missing_replay_backend(
        ModuleNotFoundError("missing dep", name="some_other_pkg")
    )

    # Broken cuDNN install must propagate instead of silently disabling chunked prefill.
    def _broken_import(name):
        if name == "cudnn.linear_attention.ops.gdp":
            raise ModuleNotFoundError("missing dependency", name="broken_dep")
        return importlib.import_module(name)

    monkeypatch.setattr(gdp_chunked_kernels.importlib, "import_module", _broken_import)
    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        gdp_chunked_kernels._resolve_cudnn_gdp_fwd()

    # Bundled replay kernels take precedence over installed FlashInfer until upstream includes
    # local softplus, launcher seed-lifetime, silu_gate, row-inverse, and SM107 fixes.
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm import (
        gdp_norm as gdp_norm_op,
    )
    from tensorrt_llm._torch.modules.nemotron_shortcut._gdp_conv_replay import (
        gdp_conv_replay_kernels as bundled_mod,
    )
    from tensorrt_llm._torch.modules.nemotron_shortcut._gdp_conv_replay.gdp_conv_replay_kernels import (
        host as bundled_host,
    )

    def _reject_sm107(*_a, **_kw):
        raise ValueError("SM107 unsupported by external flashinfer")

    fake_flashinfer = SimpleNamespace(
        gdp_conv_replay=object(),
        gdp_gated_rmsnorm=_reject_sm107,
        hist_slots=lambda t: 8 + t,
        conv_state_rows=lambda t: 8,
        ring_start_modulus=lambda r, c: c,
        workspace_bytes=lambda t, b, h: 1024,
    )
    gdp_replay_state.get_gdp_replay_kernels.cache_clear()
    try:
        monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
        monkeypatch.setitem(sys.modules, "flashinfer.gdp_conv_replay_kernels", fake_flashinfer)
        op_mod, geom = gdp_replay_state.get_gdp_replay_kernels()
        assert op_mod is bundled_mod
        assert geom == gdp_replay_state.GDP_REPLAY_GEOMETRY
        resolved_norm = gdp_norm_op._resolve_fast_gated_rmsnorm()
        assert resolved_norm is bundled_mod.gdp_gated_rmsnorm
        assert gdp_norm_op._FAST_GATED_RMSNORM is bundled_mod.gdp_gated_rmsnorm
        assert bundled_host.compile_arch((10, 7)) == "sm_107a"
    finally:
        gdp_replay_state.get_gdp_replay_kernels.cache_clear()

    # Strict replay option types reject bool flush_min and non-bool launch_dependents.
    dummy = torch.zeros(1)
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_replay_decode._GDP_OP",
        SimpleNamespace(gdp_conv_replay=lambda *a, **kw: None),
    )
    with pytest.raises(TypeError, match="flush_min"):
        gdp_replay_decode_op(
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            None,
            0.1,
            True,
            dummy,
            dummy,
            dummy,
            1e-6,
            None,
            dummy,
        )
    with pytest.raises(TypeError, match="launch_dependents"):
        gdp_replay_decode_op(
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            None,
            0.1,
            9,
            dummy,
            dummy,
            dummy,
            1e-6,
            None,
            dummy,
            launch_dependents=1,  # type: ignore[arg-type]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_conv_prefill.CELLS, ids=lambda c: c.why)
def test_gdp_conv_prefill_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    lengths = cell.spec["lengths"]
    channels = cell.spec["channels"]
    t_tot = sum(lengths)
    bounds = [0]
    for ln in lengths:
        bounds.append(bounds[-1] + ln)
    offsets = torch.tensor(bounds, dtype=torch.int32, device=dev)
    slots = torch.tensor(
        [i if i < len(lengths) - 1 else -1 for i in range(len(lengths))],
        dtype=torch.int32,
        device=dev,
    )
    resumed = torch.tensor([i % 2 == 0 for i in range(len(lengths))], dtype=torch.bool, device=dev)
    raw = torch.randn((t_tot, channels), dtype=torch.bfloat16, device=dev)
    weight = torch.randn((channels, 4), dtype=torch.bfloat16, device=dev) * 0.5
    st_ref = torch.randn((4, channels, 3), dtype=torch.bfloat16, device=dev) * 0.5
    st_got = st_ref.clone()
    ring_ref = torch.zeros((4, 4, channels), dtype=torch.bfloat16, device=dev)
    ring_got = ring_ref.clone()
    out_ref = torch.empty_like(raw)
    out_got = torch.empty_like(raw)

    gdp_conv_prefill.is_valid(
        raw, weight, st_got, offsets, slots, resumed, out_got, max(lengths), conv_ring=ring_got
    )
    assert gdp_conv_prefill(
        raw, weight, st_got, offsets, slots, resumed, out_got, max(lengths), conv_ring=ring_got
    )
    gdp_conv_prefill.reference(
        raw, weight, st_ref, offsets, slots, resumed, out_ref, max(lengths), conv_ring=ring_ref
    )
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(st_got, st_ref)
    assert torch.equal(ring_got, ring_ref)

    # Aliasing (exact and shifted overlapping views), bad metadata strides, bad longest, and bad
    # conv_ring shape must return False rather than silently corrupting.
    assert (
        fast_causal_conv1d_fwd(raw, weight, st_got, offsets, slots, resumed, raw, max(lengths))
        is False
    )
    shifted_buf = torch.randn((t_tot + 1, channels), dtype=torch.bfloat16, device=dev)
    shifted_raw = shifted_buf[:-1]
    shifted_out = shifted_buf[1:]
    assert (
        fast_causal_conv1d_fwd(
            shifted_raw, weight, st_got, offsets, slots, resumed, shifted_out, max(lengths)
        )
        is False
    )
    with pytest.raises(AssertionError):
        gdp_conv_prefill.is_valid(
            shifted_raw, weight, st_got, offsets, slots, resumed, shifted_out, max(lengths)
        )
    strided_slots = torch.stack((slots, slots), dim=1)[:, 0]
    assert (
        fast_causal_conv1d_fwd(
            raw, weight, st_got, offsets, strided_slots, resumed, out_got, max(lengths)
        )
        is False
    )
    assert fast_causal_conv1d_fwd(raw, weight, st_got, offsets, slots, resumed, out_got, 0) is False
    assert (
        fast_causal_conv1d_fwd(
            raw,
            weight,
            st_got,
            offsets,
            slots,
            resumed,
            out_got,
            max(lengths),
            offsets_cpu=[0, 5, 2],
        )
        is False
    )
    bad_ring = torch.zeros((4, 2, channels), dtype=torch.bfloat16, device=dev)
    assert (
        fast_causal_conv1d_fwd(
            raw, weight, st_got, offsets, slots, resumed, out_got, max(lengths), conv_ring=bad_ring
        )
        is False
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_state_gather_fp32.CELLS, ids=lambda c: c.why)
def test_gdp_state_gather_scatter_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(1)
    h, dv, dk = cell.spec["heads"], cell.spec["dv"], cell.spec["dk"]
    src = torch.randn((4, h, dv, dk), dtype=torch.float16, device=dev)
    slots = torch.tensor([2, -1, 0], dtype=torch.int32, device=dev)
    resumed = torch.tensor([True, True, False], dtype=torch.bool, device=dev)
    buf = torch.full((3, h, dv, dk), 9.0, dtype=torch.float32, device=dev)
    ref_buf = buf.clone()

    gdp_state_gather_fp32.is_valid(src, buf, slots, resumed, True)
    gdp_state_gather_fp32(src, buf, slots, resumed, True)
    gdp_state_gather_fp32.reference(src, ref_buf, slots, resumed, True)
    torch.testing.assert_close(buf, ref_buf)

    # any_resumed=False branch zeros every row.
    buf2 = torch.ones_like(buf)
    gather_state_to_fp32(src, buf2, slots, resumed, False)
    assert buf2.abs().sum() == 0

    # Scatter uses nonzero sentinel to verify slot=-1 is skipped and unreferenced slots stay intact.
    buf_scatter = buf.clone()
    buf_scatter[1].fill_(5.5)
    buf_scatter[2].fill_(1.5)
    ref_buf_scatter = buf_scatter.clone()
    dst = torch.full_like(src, 3.25)
    ref_dst = dst.clone()
    gdp_state_scatter.is_valid(buf_scatter, dst, slots)
    gdp_state_scatter(buf_scatter, dst, slots)
    gdp_state_scatter.reference(ref_buf_scatter, ref_dst, slots)
    torch.testing.assert_close(dst, ref_dst)
    torch.testing.assert_close(dst[1], torch.full_like(dst[1], 3.25))
    torch.testing.assert_close(dst[3], torch.full_like(dst[3], 3.25))

    # Strided 1-D slots and resumed views are honored by both gather and scatter kernels.
    strided_slots = torch.tensor([2, 99, -1, 99, 0, 99], dtype=torch.int32, device=dev)[::2]
    strided_res = torch.tensor(
        [True, False, True, False, False, True], dtype=torch.bool, device=dev
    )[::2]
    buf_strided = torch.full_like(buf, 9.0)
    gather_state_to_fp32(src, buf_strided, strided_slots, strided_res, True)
    torch.testing.assert_close(buf_strided, ref_buf)
    dst_strided = torch.full_like(src, 3.25)
    scatter_fp32_to_state(buf_scatter, dst_strided, strided_slots)
    torch.testing.assert_close(dst_strided, ref_dst)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_gated_rmsnorm.CELLS, ids=lambda c: c.why)
def test_gdp_gated_rmsnorm_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(2)
    rows, heads, dv = cell.spec["rows"], cell.spec["heads"], cell.spec["dv"]
    x = torch.randn((rows, heads, dv), dtype=torch.bfloat16, device=dev)
    if "strided" in cell.why:
        in_proj = torch.randn((rows, heads * dv + 64), dtype=torch.bfloat16, device=dev)
        z = in_proj[:, : heads * dv]
        assert z.stride(0) > heads * dv
    else:
        z = torch.randn((rows, heads * dv), dtype=torch.bfloat16, device=dev)
    w = torch.randn((heads * dv,), dtype=torch.bfloat16, device=dev)
    if dv == 48:
        # Four distinct 48-wide heads have width 192 = 3*64; verify per-48-head normalization.
        x = torch.cat(
            [
                torch.full((rows, 1, dv), float(i + 1), dtype=torch.bfloat16, device=dev)
                for i in range(heads)
            ],
            dim=1,
        )
        z = torch.ones((rows, heads * dv), dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty((rows, heads * dv), dtype=torch.bfloat16, device=dev)
    gdp_gated_rmsnorm.is_valid(x, z, w, 1e-6, out=out_buf)
    got = gdp_gated_rmsnorm(x, z, w, 1e-6, out=out_buf)
    assert got.data_ptr() == out_buf.data_ptr()
    ref = gdp_gated_rmsnorm.reference(x, z, w, 1e-6)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
    if dv == 48:
        regrouped = gdp_gated_rmsnorm.reference(x.reshape(rows, 3, 64), z, w, 1e-6)
        assert not torch.allclose(got, regrouped, atol=2e-2, rtol=2e-2)
    if dv == 64:
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm import (
            gdp_norm as gdp_norm_op,
        )

        fast = gdp_gated_rmsnorm_fast(x, z, w, 1e-6)
        torch.testing.assert_close(fast, ref, atol=2e-2, rtol=2e-2)
        # Scaled silu_gate avoids FTZ underflow at x=2^120, z=-88 (result is -1, not 0).
        x_ext = torch.full((1, 1, 64), float(2**120), dtype=torch.bfloat16, device=dev)
        z_ext = torch.full((1, 64), -88.0, dtype=torch.bfloat16, device=dev)
        w_ext = torch.ones((64,), dtype=torch.bfloat16, device=dev)
        expected_ext = torch.full((1, 64), -1.0, dtype=torch.bfloat16, device=dev)
        if torch.cuda.get_device_capability(dev) in ((10, 0), (10, 3), (10, 7)):
            assert gdp_norm_op._supports_cute_gated_rmsnorm(x_ext, z_ext, w_ext, 1e-6)
        torch.testing.assert_close(
            gdp_gated_rmsnorm(x_ext, z_ext, w_ext, 1e-6).view(1, 64),
            expected_ext,
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(
            gdp_gated_rmsnorm_fast(x_ext, z_ext, w_ext, 1e-6).view(1, 64),
            expected_ext,
            atol=2e-2,
            rtol=2e-2,
        )
        # Partially overlapping out buffer must not corrupt reads and must preserve destination.
        shared = torch.randn((rows + 1, heads * dv), dtype=torch.bfloat16, device=dev)
        x_ovl = shared[:-1].view(rows, heads, dv)
        z_ovl = torch.randn((rows, heads * dv), dtype=torch.bfloat16, device=dev)
        ref_ovl = gdp_gated_rmsnorm.reference(x_ovl.clone(), z_ovl, w, 1e-6)
        out_ovl = shared[1:]
        got_ovl = gdp_gated_rmsnorm(x_ovl, z_ovl, w, 1e-6, out=out_ovl)
        assert got_ovl.data_ptr() == out_ovl.data_ptr()
        torch.testing.assert_close(got_ovl, ref_ovl, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_ordered_prefill.CELLS, ids=lambda c: c.why)
def test_gdp_ordered_prefill_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(3)
    lengths = cell.spec["lengths"]
    h, m, dk, dv = cell.spec["heads"], cell.spec["m"], 128, 64
    t_tot = sum(lengths)
    bounds = [0]
    for ln in lengths:
        bounds.append(bounds[-1] + ln)
    cu = torch.tensor(bounds, dtype=torch.int32, device=dev)
    slots = torch.tensor(cell.spec["slots"], dtype=torch.int32, device=dev)
    resumed = torch.tensor(cell.spec["resumed"], dtype=torch.bool, device=dev)
    q = torch.randn((t_tot, h, dk), dtype=torch.bfloat16, device=dev)
    k = torch.randn((t_tot, m, h, dk), dtype=torch.bfloat16, device=dev)
    v = torch.randn((t_tot, m, h, dv), dtype=torch.bfloat16, device=dev) * 6.0
    g = -torch.rand((t_tot, h), dtype=torch.float32, device=dev)
    beta = torch.rand((t_tot, m, h), dtype=torch.bfloat16, device=dev) * 0.5 + 0.2
    pool_got = torch.randn((3, h, dv, dk), dtype=torch.float32, device=dev) * 4.5
    pool_ref = pool_got.clone()

    gdp_ordered_prefill.is_valid(q, k, v, g, beta, pool_got, slots, resumed, cu)
    out_got = gdp_ordered_prefill(q, k, v, g, beta, pool_got, slots, resumed, cu)
    out_ref = gdp_ordered_prefill.reference(q, k, v, g, beta, pool_ref, slots, resumed, cu)
    assert out_ref.abs().max().item() > 0.5
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool_got, pool_ref, atol=2e-3, rtol=2e-3)

    # Prepared FP32 scratch updates in place without an extra gather/scatter pass.
    prep_got = torch.randn((len(lengths), h, dv, dk), dtype=torch.float32, device=dev) * 2.0
    prep_ref = prep_got.clone()
    seq_slots = torch.arange(len(lengths), dtype=torch.int32, device=dev)
    gdp_ordered_prefill.is_valid(
        q, k, v, g, beta, prep_got, seq_slots, resumed, cu, prepared_state=True
    )
    out_prep = gdp_ordered_prefill(
        q, k, v, g, beta, prep_got, seq_slots, resumed, cu, prepared_state=True
    )
    out_prep_ref = gdp_ordered_prefill.reference(
        q, k, v, g, beta, prep_ref, seq_slots, resumed, cu, prepared_state=True
    )
    torch.testing.assert_close(out_prep, out_prep_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(prep_got, prep_ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="Requires sm_100 or sm_103 GPU",
)
@pytest.mark.parametrize("cell", gdp_chunked_prefill.CELLS, ids=lambda c: c.why)
def test_gdp_chunked_prefill_cells(cell):
    if gdp_chunked_kernels._CUDNN_GDP_FWD is None:
        pytest.skip("cuDNN GDP op unavailable in this environment")
    dev = torch.device("cuda")
    torch.manual_seed(4)
    lengths = cell.spec["lengths"]
    h, m, dk, dv = cell.spec["heads"], cell.spec["m"], 128, 64
    t_tot = sum(lengths)
    bounds = [0]
    for ln in lengths:
        bounds.append(bounds[-1] + ln)
    cu = torch.tensor(bounds, dtype=torch.int32, device=dev)
    slots = torch.arange(len(lengths), dtype=torch.int32, device=dev)
    resumed = torch.tensor([True, False][: len(lengths)], dtype=torch.bool, device=dev)
    q = torch.randn((t_tot, h, dk), dtype=torch.bfloat16, device=dev)
    k = torch.randn((t_tot, m, h, dk), dtype=torch.bfloat16, device=dev)
    v = torch.randn((t_tot, m, h, dv), dtype=torch.bfloat16, device=dev) * 6.0
    g = -torch.rand((t_tot, h), dtype=torch.float32, device=dev)
    beta = torch.rand((t_tot, m, h), dtype=torch.bfloat16, device=dev) * 0.5 + 0.2
    pool_got = torch.randn((len(lengths) + 1, h, dv, dk), dtype=torch.float32, device=dev) * 4.5
    pool_ref = pool_got.clone()

    gdp_chunked_prefill.is_valid(q, k, v, g, beta, pool_got, slots, resumed, cu)
    assert supports_chunked_prefill(q, k, v, g, beta, pool_got, max(lengths) + 2048, slots=slots)
    out_got = gdp_chunked_prefill(q, k, v, g, beta, pool_got, slots, resumed, cu, True)
    out_ref = gdp_chunked_prefill.reference(q, k, v, g, beta, pool_ref, slots, resumed, cu, True)
    assert out_ref.abs().max().item() > 0.5
    assert pool_ref.abs().max().item() > 0.5
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool_got, pool_ref, atol=2e-2, rtol=2e-2)

    # Padding slot (-1) is excluded from cuDNN indices and leaves unreferenced pool slots intact.
    pad_slots = torch.tensor([0] + [-1] * (len(lengths) - 1), dtype=torch.int32, device=dev)
    pad_pool_got = torch.full((2, h, dv, dk), 1.25, dtype=torch.float32, device=dev)
    pad_pool_ref = pad_pool_got.clone()
    pad_out_got = gdp_chunked_prefill(
        q,
        k,
        v,
        g,
        beta,
        pad_pool_got,
        pad_slots,
        resumed,
        cu,
        True,
        cu_seqlens_cpu=torch.tensor(bounds, dtype=torch.int32),
        slots_cpu=pad_slots.tolist(),
    )
    pad_out_ref = gdp_chunked_prefill.reference(
        q, k, v, g, beta, pad_pool_ref, pad_slots, resumed, cu, True
    )
    torch.testing.assert_close(
        pad_out_got[: lengths[0]], pad_out_ref[: lengths[0]], atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(pad_pool_got[0], pad_pool_ref[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pad_pool_got[1], torch.full_like(pad_pool_got[1], 1.25))

    # Non-prefix padding ([-1, 0]) without slots_cpu exercises device detection and index_select/copy.
    if len(lengths) >= 2:
        non_prefix_slots = torch.tensor(
            [-1, 0] + [-1] * (len(lengths) - 2), dtype=torch.int32, device=dev
        )
        np_pool_got = torch.full((2, h, dv, dk), 1.25, dtype=torch.float32, device=dev)
        np_pool_ref = np_pool_got.clone()
        np_out_got = gdp_chunked_prefill(
            q,
            k,
            v,
            g,
            beta,
            np_pool_got,
            non_prefix_slots,
            resumed,
            cu,
            True,
            cu_seqlens_cpu=torch.tensor(bounds, dtype=torch.int32),
        )
        np_out_ref = gdp_chunked_prefill.reference(
            q, k, v, g, beta, np_pool_ref, non_prefix_slots, resumed, cu, True
        )
        start, end = lengths[0], lengths[0] + lengths[1]
        torch.testing.assert_close(
            np_out_got[start:end], np_out_ref[start:end], atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(np_pool_got[0], np_pool_ref[0], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(np_pool_got[1], torch.full_like(np_pool_got[1], 1.25))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdp_replay_region_bind_and_prepare():
    """Exercise GdpReplayRegion.bind and prepare uploads, -1 padding, and unchanged-vector reuse."""
    dev = torch.device("cuda")
    spec = gdp_replay_state.GdpReplaySpec(
        tokens=3,
        heads=4,
        value_dim=64,
        key_dim=128,
        householder=3,
        conv_channels=4 * gdp_replay_state.GDP_REPLAY_GEOMETRY.C_HEAD,
        ring_slots=12,
        conv_rows=12,
        base_modulus=4,
        own_slots=True,
    )
    region = GdpReplayRegion(spec, local_layers=[0], max_living_caches=4, max_util_for_resume=0.5)
    region.bind(group_ids=[7], batch_capacity=4, device=dev)
    assert region.cuda_indices.tolist() == [-1, -1, -1, -1]

    def _req(rid: int):
        return SimpleNamespace(py_request_id=rid)

    def _cache(slot: int):
        return SimpleNamespace(get_ssm_block_base_index=lambda gid: slot if gid == 7 else -1)

    reqs1 = [_req(10), _req(11)]
    caches1 = {10: _cache(2), 11: _cache(0)}
    region.prepare(reqs1, caches1)
    assert region.cuda_indices.tolist() == [2, 0, -1, -1]
    assert region.slots([10, 11]) == [2, 0]

    # Unchanged slot vector reuse keeps device indices and mappings intact.
    region.prepare(reqs1, caches1)
    assert region.cuda_indices.tolist() == [2, 0, -1, -1]
    assert region.slots([10, 11]) == [2, 0]

    # Shrinking to a single request updates slot 0 and restores -1 padding on slot 1.
    region.prepare([_req(12)], {12: _cache(1)})
    assert region.cuda_indices.tolist() == [1, -1, -1, -1]
    assert region.slots([12]) == [1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdp_replay_reset_slots_device_kernel():
    """Verify Triton reset_slots zeroes valid slots without host sync across dtypes and strides."""
    dev = torch.device("cuda")
    trackers = torch.arange(20, dtype=torch.int32, device=dev).view(5, 4) + 1
    state = SimpleNamespace(trackers=trackers)

    # int32 slots with negative padding and strided layout.
    slots_i32 = torch.tensor([0, 99, -1, 99, 3, 99], dtype=torch.int32, device=dev)[::2]
    gdp_replay_kernels.reset_slots(state, slots_i32)
    assert (trackers[0] == 0).all()
    assert (trackers[3] == 0).all()
    assert (trackers[1] > 0).all() and (trackers[2] > 0).all() and (trackers[4] > 0).all()

    # int64 slots and empty slots.
    gdp_replay_kernels.reset_slots(state, torch.tensor([2, -1], dtype=torch.int64, device=dev))
    assert (trackers[2] == 0).all()
    assert (trackers[1] > 0).all() and (trackers[4] > 0).all()
    gdp_replay_kernels.reset_slots(state, torch.empty((0,), dtype=torch.int32, device=dev))
    assert (trackers[1] > 0).all() and (trackers[4] > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdp_replay_bookkeeping_kernels():
    """Verify Triton hand_off, stage, and advance on active, padded, and flush-boundary rows."""
    dev = torch.device("cuda")
    torch.manual_seed(17)
    spec = gdp_replay_state.GdpReplaySpec(
        tokens=3,
        heads=2,
        value_dim=8,
        key_dim=8,
        householder=2,
        conv_channels=16,
        ring_slots=12,
        conv_rows=16,
        base_modulus=24,
        own_slots=True,
        checkpoint_dtype=torch.float16,
        flush_min=4,
    )
    n_slots, n_layers, taps, capacity = 5, 2, 3, 6
    windows, rings, ssms, ckpts, table_rows = [], [], [], [], []
    for _ in range(n_layers):
        win = torch.randn((n_slots, spec.conv_channels, taps), dtype=torch.bfloat16, device=dev)
        ring = torch.full(
            (n_slots, spec.conv_rows, spec.conv_channels), -7.0, dtype=torch.bfloat16, device=dev
        )
        ssm = torch.randn((n_slots, spec.heads, spec.value_dim, spec.key_dim), device=dev)
        ckpt = torch.full(
            (n_slots, spec.heads, spec.value_dim, spec.key_dim),
            -3.0,
            dtype=torch.float16,
            device=dev,
        )
        windows.append(win)
        rings.append(ring)
        ssms.append(ssm)
        ckpts.append(ckpt)
        table_rows.append(
            [
                win.data_ptr(),
                ring.data_ptr(),
                win.stride(0),
                ring.stride(0),
                ssm.data_ptr(),
                ckpt.data_ptr(),
                ssm.stride(0),
                ckpt.stride(0),
            ]
        )

    trackers = torch.full((n_slots, 4), 9, dtype=torch.int32, device=dev)
    state = SimpleNamespace(
        spec=spec,
        layers=[None] * n_layers,
        conv_taps=taps,
        checkpoint_elements=spec.heads * spec.value_dim * spec.key_dim,
        state_dtype=torch.float32,
        conv_table=torch.tensor(table_rows, dtype=torch.int64, device=dev),
        trackers=trackers,
        slots=torch.full((capacity,), -9, dtype=torch.int32, device=dev),
        base=torch.full((capacity,), -9, dtype=torch.int32, device=dev),
        hist_len=torch.full((capacity,), -9, dtype=torch.int32, device=dev),
        ring_bank=torch.full((capacity,), -9, dtype=torch.int32, device=dev),
        valid_len=torch.full((capacity,), -9, dtype=torch.int32, device=dev),
    )

    # hand_off copies conv windows (transposed [C, TAPS] -> [TAPS, C]), checkpoints, and zeroes targets.
    sources = torch.tensor([1, -1, 0, 2], dtype=torch.int32, device=dev)
    targets = torch.tensor([2, 1, 0, -1], dtype=torch.int32, device=dev)
    gdp_replay_kernels.hand_off(state, sources, targets)
    for win, ring, ssm, ckpt in zip(windows, rings, ssms, ckpts):
        assert torch.equal(ring[2, :taps], win[1].transpose(0, 1))
        assert torch.equal(ring[0, :taps], win[0].transpose(0, 1))
        assert torch.equal(ckpt[2], ssm[1].to(torch.float16))
        assert torch.equal(ckpt[0], ssm[0].to(torch.float16))
        assert (ring[1] == -7.0).all()
        assert (ckpt[1] == -3.0).all()
    assert trackers[0].tolist() == [0, 0, 0, 0]
    assert trackers[2].tolist() == [0, 0, 0, 0]
    assert trackers[1].tolist() == [9, 9, 9, 9]

    # stage populates committed, prefill-phase, out-of-range, dummy, and tail-padding rows.
    trackers[2] = torch.tensor([5, 3, 1, 1], dtype=torch.int32, device=dev)
    trackers[3] = torch.tensor([22, 4, 1, 1], dtype=torch.int32, device=dev)
    trackers[4] = torch.tensor([99, 1, 0, 1], dtype=torch.int32, device=dev)
    batch_slots = torch.tensor([4, 0, 2, 3, 4, 1], dtype=torch.int32, device=dev)
    dummy = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.uint8, device=dev)
    gdp_replay_kernels.stage(state, batch_slots, dummy, first=1, live_rows=5)
    assert state.slots.tolist() == [0, 2, 3, 4, -1, -1]
    assert state.base.tolist() == [0, 5, 22, 0, 0, 0]
    assert state.hist_len.tolist() == [0, 3, 4, 0, 0, 0]
    assert state.ring_bank.tolist() == [0, 1, 1, 0, 0, 0]
    assert state.valid_len.tolist() == [3, 3, 3, 3, 0, 0]

    # advance commits clamped accepted counts, rotates base/bank on flush, and skips slot=-1.
    accepted = torch.tensor([2, 99, 2, 0, 3], dtype=torch.int32, device=dev)
    gdp_replay_kernels.advance(state, count=5, accepted=accepted)
    assert trackers[0].tolist() == [0, 2, 0, 1]
    assert trackers[2].tolist() == [5, 6, 1, 1]
    assert trackers[3].tolist() == [2, 2, 0, 1]
    assert trackers[4].tolist() == [0, 1, 0, 1]
    assert trackers[1].tolist() == [9, 9, 9, 9]

    # count=0 is a no-op.
    snap = trackers.clone()
    gdp_replay_kernels.advance(state, count=0, accepted=accepted)
    assert torch.equal(trackers, snap)


@pytest.mark.skipif(not _REPLAY_GPU, reason="Requires sm_90, sm_100, sm_103, or sm_107 GPU")
@pytest.mark.parametrize("cell", gdp_replay_decode_op.CELLS, ids=lambda c: c.why)
def test_gdp_replay_decode_zeroes_inactive_nan_padding(cell):
    """Verify gdp_conv_replay zeroes slot=-1 padding rows on FP16 checkpoints (FP32 on sm_90)."""
    from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_state import (
        get_gdp_replay_kernels,
    )

    dev = torch.device("cuda")
    torch.manual_seed(5)
    gdp_op, conv_math = get_gdp_replay_kernels()
    batch, tokens, heads = cell.spec["batch"], cell.spec["tokens"], cell.spec["heads"]
    dv, dk, m = conv_math.DV, conv_math.DK, conv_math.NU
    conv_ch = conv_math.C_HEAD * heads
    ring_s = gdp_op.hist_slots(tokens)
    conv_rows = gdp_op.conv_state_rows(tokens)

    in_proj = (
        torch.randn((batch * tokens, conv_ch + (m + 1) * heads), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    conv_in = in_proj[:, :conv_ch]
    ab = in_proj[:, conv_ch:]
    conv_w = torch.randn((conv_ch, 4), dtype=torch.bfloat16, device=dev) * 0.2
    conv_ring = torch.randn((2, conv_rows, conv_ch), dtype=torch.bfloat16, device=dev) * 0.2
    gate_params = torch.zeros((2, heads), dtype=torch.float32, device=dev)
    ckpt_dtype = torch.float32 if _SM90 else torch.float16
    checkpoint = torch.randn((2, heads, dv, dk), dtype=ckpt_dtype, device=dev) * 0.1
    k_ring = torch.zeros((2, heads, 2, ring_s, m, dk), dtype=torch.float16, device=dev)
    u_ring = torch.zeros((2, heads, 2, ring_s, m, dv), dtype=torch.float16, device=dev)
    g_ring = torch.zeros((2, heads, 2, ring_s), dtype=torch.float32, device=dev)
    # Row 0 active (slot=0), Row 1 CUDA-graph padding (slot=-1).
    slots = torch.tensor([0, -1], dtype=torch.int32, device=dev)
    base = torch.zeros((batch,), dtype=torch.int32, device=dev)
    hist_len = torch.zeros((batch,), dtype=torch.int32, device=dev)
    ring_bank = torch.zeros((batch,), dtype=torch.int32, device=dev)
    valid_len = torch.tensor([tokens, 0], dtype=torch.int32, device=dev)
    rand_seed = torch.tensor([12345], dtype=torch.int64, device=dev)
    ws = torch.empty(gdp_op.workspace_bytes(tokens, batch, heads), dtype=torch.uint8, device=dev)
    z = torch.randn((batch * tokens, heads * dv), dtype=torch.bfloat16, device=dev) * 0.2
    nw = torch.ones((heads * dv,), dtype=torch.bfloat16, device=dev)
    # Pre-fill output buffer with NaNs to confirm zero_inactive_out=True zeroes padding rows.
    out_got = torch.full((batch, tokens, heads, dv), float("nan"), dtype=torch.bfloat16, device=dev)
    out_ref = out_got.clone()

    gdp_replay_decode_op.is_valid(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        ws,
        z,
        nw,
        1e-6,
        -5.0,
        out_got,
    )
    gdp_replay_decode_op(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        ws,
        z,
        nw,
        1e-6,
        -5.0,
        out_got,
    )
    gdp_replay_decode_op.reference(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        ws,
        z,
        nw,
        1e-6,
        -5.0,
        out_ref,
    )
    # Padding row 1 must be exact zeros (zero NaN/Inf contamination).
    assert not torch.isnan(out_got).any()
    assert (out_got[1] == 0).all()
    torch.testing.assert_close(out_got[0], out_ref[0], atol=5e-2, rtol=5e-2)

    # Confirm workspace=None passes validation and runs cleanly without a cache-manager workspace.
    out_none_ws = torch.full(
        (batch, tokens, heads, dv), float("nan"), dtype=torch.bfloat16, device=dev
    )
    gdp_replay_decode_op.is_valid(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        None,
        z,
        nw,
        1e-6,
        -5.0,
        out_none_ws,
    )
    gdp_replay_decode_op(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        None,
        z,
        nw,
        1e-6,
        -5.0,
        out_none_ws,
    )
    assert not torch.isnan(out_none_ws).any()
    assert (out_none_ws[1] == 0).all()
    torch.testing.assert_close(out_none_ws[0], out_ref[0], atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _REPLAY_GPU, reason="Requires sm_90, sm_100, sm_103, or sm_107 GPU")
def test_gdp_replay_decode_partial_accept_and_flush():
    """Verify multi-step partial acceptance and flush against an independent PyTorch reference."""
    dev = torch.device("cuda")
    torch.manual_seed(6)
    gdp_op, geom = gdp_replay_state.get_gdp_replay_kernels()
    batch, tokens, heads = 1, 3, 4
    dv, dk, m = geom.DV, geom.DK, geom.NU
    conv_ch = geom.C_HEAD * heads
    ring_s = gdp_op.hist_slots(tokens)
    conv_rows = gdp_op.conv_state_rows(tokens)
    flush_min = 3
    eps = 1e-6
    scale = dk**-0.5
    lower_bound = -5.0

    conv_w = torch.randn((conv_ch, 4), dtype=torch.bfloat16, device=dev) * 0.25
    conv_ring = torch.zeros((1, conv_rows, conv_ch), dtype=torch.bfloat16, device=dev)
    init_hist = torch.randn((3, conv_ch), dtype=torch.bfloat16, device=dev) * 0.25
    conv_ring[0, :3].copy_(init_hist)
    gate_params = torch.randn((2, heads), dtype=torch.float32, device=dev) * 0.2
    checkpoint = torch.randn((1, heads, dv, dk), dtype=torch.float32, device=dev) * 0.2
    k_ring = torch.zeros((1, heads, 2, ring_s, m, dk), dtype=torch.float16, device=dev)
    u_ring = torch.zeros((1, heads, 2, ring_s, m, dv), dtype=torch.float16, device=dev)
    g_ring = torch.zeros((1, heads, 2, ring_s), dtype=torch.float32, device=dev)
    nw = torch.ones((heads * dv,), dtype=torch.bfloat16, device=dev)
    ws = torch.empty(gdp_op.workspace_bytes(tokens, batch, heads), dtype=torch.uint8, device=dev)

    ref_state = checkpoint[0].float().clone()
    ref_hist = init_hist.float().clone()
    a_log, dt_bias = gate_params[0].float(), gate_params[1].float()
    v_width = m * heads * dv
    k_width = m * heads * dk

    def _ref_step(conv_in_step, ab_step, z_step, accept_count):
        nonlocal ref_state, ref_hist
        inp = torch.cat((ref_hist.T, conv_in_step.float().T), dim=1)
        conv_y = sum(
            conv_w[:, tap : tap + 1].float() * inp[:, tap : tap + tokens] for tap in range(4)
        )
        conv_y = F.silu(conv_y).T
        step_state = ref_state.clone()
        step_out = torch.empty((tokens, heads, dv), dtype=torch.bfloat16, device=dev)
        accepted_state = None
        for t in range(tokens):
            row_y = conv_y[t]
            v_t = row_y[:v_width].view(m, heads, dv)
            k_t = row_y[v_width : v_width + k_width].view(m, heads, dk)
            q_t = row_y[v_width + k_width :].view(heads, dk)
            ab_t = ab_step[t].float()
            beta_t = torch.sigmoid(ab_t[: m * heads]).view(m, heads)
            a_t = ab_t[m * heads :]
            log_alpha = torch.clamp(-torch.exp(a_log) * F.softplus(a_t + dt_bias), min=lower_bound)
            step_state = step_state * torch.exp(log_alpha)[:, None, None]
            for sub in range(m):
                key = k_t[sub] * torch.rsqrt(k_t[sub].square().sum(-1, keepdim=True) + 1e-6)
                upd = (v_t[sub] - (step_state * key[:, None]).sum(-1)) * beta_t[sub][:, None]
                step_state = step_state + upd[:, :, None] * key[:, None]
            if t == accept_count - 1:
                accepted_state = step_state.clone()
            query = q_t * torch.rsqrt(q_t.square().sum(-1, keepdim=True) + 1e-6) * scale
            raw_o = (step_state * query[:, None]).sum(-1)
            gated = raw_o * F.silu(z_step[t].view(heads, dv).float())
            inv = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + eps)
            step_out[t] = (gated * inv * nw.view(heads, dv).float()).to(torch.bfloat16)
        assert accepted_state is not None
        ref_state = accepted_state
        ref_hist = torch.cat((ref_hist, conv_in_step[:accept_count].float()), dim=0)[-3:]
        return step_out

    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    valid_len = torch.tensor([tokens], dtype=torch.int32, device=dev)
    base_val, hist_val, bank_val = 0, 0, 0
    flushed_once = False
    # Step 1 (hist=0 -> +2), Step 2 (hist=2 -> +2), Step 3 (hist=4 >= 3 -> flush + bank flip),
    # Step 4 (post-flush bank=1, base=4, hist=1).
    for accept_count in (2, 2, 1, 2):
        in_proj = (
            torch.randn((tokens, conv_ch + (m + 1) * heads), dtype=torch.bfloat16, device=dev) * 0.3
        )
        conv_in = in_proj[:, :conv_ch]
        ab = in_proj[:, conv_ch:]
        z = torch.randn((tokens, heads * dv), dtype=torch.bfloat16, device=dev) * 0.3
        out_got = torch.empty((batch, tokens, heads, dv), dtype=torch.bfloat16, device=dev)
        pre_flush_ref_state = ref_state.clone()
        flushing = hist_val >= flush_min
        gdp_replay_decode_op(
            conv_in,
            ab,
            conv_w,
            conv_ring,
            gate_params,
            checkpoint,
            k_ring,
            u_ring,
            g_ring,
            slots,
            torch.tensor([base_val], dtype=torch.int32, device=dev),
            torch.tensor([hist_val], dtype=torch.int32, device=dev),
            torch.tensor([bank_val], dtype=torch.int32, device=dev),
            valid_len,
            None,
            scale,
            flush_min,
            ws,
            z,
            nw,
            eps,
            lower_bound,
            out_got,
        )
        ref_out = _ref_step(conv_in, ab, z, accept_count)
        torch.testing.assert_close(out_got[0], ref_out, atol=5e-2, rtol=5e-2)
        if flushing:
            flushed_once = True
            torch.testing.assert_close(checkpoint[0], pre_flush_ref_state, atol=5e-2, rtol=5e-2)
            base_val = (base_val + hist_val) % conv_rows
            hist_val = accept_count
            bank_val = 1 - bank_val
        else:
            hist_val += accept_count
    assert flushed_once and bank_val == 1


@pytest.mark.skipif(not _REPLAY_GPU, reason="Requires sm_90, sm_100, sm_103, or sm_107 GPU")
def test_gdp_replay_variable_width_t3_to_t1_and_cuda_graph():
    """Verify T=3 <-> T=1 switching, flush boundaries, T=1 warmup, and CUDA Graph capture."""
    dev = torch.device("cuda")
    torch.manual_seed(11)
    gdp_op, geom = gdp_replay_state.get_gdp_replay_kernels()
    decodes, max_tokens, heads = 2, 3, 4
    dv, dk, m = geom.DV, geom.DK, geom.NU
    conv_ch = geom.C_HEAD * heads
    ring_s = gdp_op.hist_slots(max_tokens)
    conv_rows = gdp_op.conv_state_rows(max_tokens)
    flush_min = 3
    eps = 1e-6
    scale = dk**-0.5
    lower_bound = -5.0

    spec = gdp_replay_state.GdpReplaySpec(
        tokens=max_tokens,
        heads=heads,
        value_dim=dv,
        key_dim=dk,
        householder=m,
        conv_channels=conv_ch,
        ring_slots=ring_s,
        conv_rows=conv_rows,
        base_modulus=gdp_op.ring_start_modulus(ring_s, conv_rows),
        own_slots=False,
        checkpoint_dtype=torch.float32,
        flush_min=flush_min,
        warm_single_token=True,
    )
    pool = 2
    ssm_state = torch.randn((pool, heads, dv, dk), dtype=torch.float32, device=dev) * 0.2
    conv_state = torch.randn((pool, conv_ch, 3), dtype=torch.bfloat16, device=dev) * 0.25
    conv_ring = torch.zeros((pool, conv_rows, conv_ch), dtype=torch.bfloat16, device=dev)
    init_hist = conv_state[0].transpose(0, 1).contiguous()
    conv_ring[0, :3].copy_(init_hist)
    planes = {
        gdp_replay_state.CONV_RING_ROLE: conv_ring,
        gdp_replay_state.K_RING_ROLE: torch.zeros(
            (pool, heads, 2, ring_s, m, dk), dtype=torch.float16, device=dev
        ),
        gdp_replay_state.U_RING_ROLE: torch.zeros(
            (pool, heads, 2, ring_s, m, dv), dtype=torch.float16, device=dev
        ),
        gdp_replay_state.G_RING_ROLE: torch.zeros(
            (pool, heads, 2, ring_s), dtype=torch.float32, device=dev
        ),
    }
    trackers = torch.zeros((pool, 4), dtype=torch.int32, device=dev)
    state = gdp_replay_state.GdpReplayState(spec, compile_rows=True)
    state.bind_planes([planes], trackers)
    state.bind(SimpleNamespace(state_index_capacity=decodes), [ssm_state], [conv_state])
    assert not hasattr(state, "workspace")
    cache = state.make_layer_cache(0, conv_state, ssm_state)

    conv_w = torch.randn((conv_ch, 4), dtype=torch.bfloat16, device=dev) * 0.25
    gate_params = torch.randn((2, heads), dtype=torch.float32, device=dev) * 0.2
    nw = torch.ones((heads * dv,), dtype=torch.bfloat16, device=dev)
    core = SimpleNamespace(
        gdp_heads=heads,
        gdp_dv=dv,
        gdp_dk=dk,
        gdp_conv=conv_ch,
        m=m,
        gdp_eps=eps,
        gdp_g_clamp_value=abs(lower_bound),
    )
    layer = {"gdp_conv": conv_w, "gdp_gate_params": gate_params, "gdp_norm": nw}

    ref_state = ssm_state[0].float().clone()
    ref_hist = init_hist.float().clone()
    a_log, dt_bias = gate_params[0].float(), gate_params[1].float()
    v_width = m * heads * dv
    k_width = m * heads * dk
    value = heads * dv
    conv_end = value + conv_ch
    proj_cols = conv_end + (m + 1) * heads

    def _ref_step(proj_row0, step_tokens, accept_count):
        nonlocal ref_state, ref_hist
        z_step = proj_row0[:, :value]
        conv_in_step = proj_row0[:, value:conv_end]
        ab_step = proj_row0[:, conv_end:proj_cols]
        inp = torch.cat((ref_hist.T, conv_in_step.float().T), dim=1)
        conv_y = sum(
            conv_w[:, tap : tap + 1].float() * inp[:, tap : tap + step_tokens] for tap in range(4)
        )
        conv_y = F.silu(conv_y).T
        step_state = ref_state.clone()
        step_out = torch.empty((step_tokens, value), dtype=torch.bfloat16, device=dev)
        accepted_state = None
        for t in range(step_tokens):
            row_y = conv_y[t]
            v_t = row_y[:v_width].view(m, heads, dv)
            k_t = row_y[v_width : v_width + k_width].view(m, heads, dk)
            q_t = row_y[v_width + k_width :].view(heads, dk)
            ab_t = ab_step[t].float()
            beta_t = torch.sigmoid(ab_t[: m * heads]).view(m, heads)
            a_t = ab_t[m * heads :]
            log_alpha = torch.clamp(-torch.exp(a_log) * F.softplus(a_t + dt_bias), min=lower_bound)
            step_state = step_state * torch.exp(log_alpha)[:, None, None]
            for sub in range(m):
                key = k_t[sub] * torch.rsqrt(k_t[sub].square().sum(-1, keepdim=True) + 1e-6)
                upd = (v_t[sub] - (step_state * key[:, None]).sum(-1)) * beta_t[sub][:, None]
                step_state = step_state + upd[:, :, None] * key[:, None]
            if t == accept_count - 1:
                accepted_state = step_state.clone()
            query = q_t * torch.rsqrt(q_t.square().sum(-1, keepdim=True) + 1e-6) * scale
            raw_o = (step_state * query[:, None]).sum(-1)
            gated = raw_o * F.silu(z_step[t].view(heads, dv).float())
            inv = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + eps)
            step_out[t] = (gated * inv * nw.view(heads, dv).float()).to(torch.bfloat16).reshape(-1)
        assert accepted_state is not None
        ref_state = accepted_state
        ref_hist = torch.cat((ref_hist, conv_in_step[:accept_count].float()), dim=0)[-3:]
        return step_out

    batch_slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    dummy = torch.tensor([0, 1], dtype=torch.uint8, device=dev)
    flushes = 0
    # Exercise T=3 -> T=1 -> flush on T=1 -> post-flush T=1 -> T=3 -> second flush on T=1.
    for step_idx, (step_tokens, accept_count) in enumerate(
        ((3, 2), (1, 1), (1, 1), (1, 1), (3, 2), (1, 1))
    ):
        state.stage(batch_slots, dummy, first=0, live_rows=decodes)
        assert state.slots.tolist() == [0, -1]
        assert state.valid_len.tolist() == [max_tokens, 0]
        assert state.idle_words.tolist() == [1, 1]
        flushing = int(state.hist_len[0].item()) >= flush_min
        pre_flush_ref = ref_state.clone()
        proj = (
            torch.randn((decodes * step_tokens, proj_cols), dtype=torch.bfloat16, device=dev) * 0.3
        )
        out_buf = torch.full(
            (decodes * step_tokens, value), float("nan"), dtype=torch.bfloat16, device=dev
        )
        out_got = gdp_replay_decode(core, layer, proj, cache, decodes, out_buf=out_buf)
        if step_idx == 0:
            # warm_single_token=True pre-compiles all allowed widths (1, max_tokens) on first step.
            assert spec.allowed_tokens == (1, max_tokens)
            assert state.compiled_rows is True
        assert not hasattr(core, "_gdp_replay_workspace")
        ref_out = _ref_step(proj[:step_tokens], step_tokens, accept_count)
        torch.testing.assert_close(out_got[:step_tokens], ref_out, atol=5e-2, rtol=5e-2)
        assert (out_got[step_tokens:] == 0).all()
        if flushing:
            flushes += 1
            torch.testing.assert_close(ssm_state[0], pre_flush_ref, atol=5e-2, rtol=5e-2)
        accepted = torch.tensor([accept_count, 1], dtype=torch.int32, device=dev)
        gdp_replay_kernels.advance(state, count=decodes, accepted=accepted)
        assert trackers[1].tolist() == [0, 0, 0, 0]
    assert flushes == 2
    assert trackers[0, 2].item() == 0

    # Verify T=1 captures cleanly into a CUDA graph and reads updated inputs on replay.
    state.stage(batch_slots, dummy, first=0, live_rows=decodes)
    capture_proj = torch.randn((decodes, proj_cols), dtype=torch.bfloat16, device=dev) * 0.3
    static_proj = capture_proj.clone()
    capture_eager = gdp_replay_decode(core, layer, capture_proj, cache, decodes)
    static_out = torch.full((decodes, value), float("nan"), dtype=torch.bfloat16, device=dev)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdp_replay_decode(core, layer, static_proj, cache, decodes, out_buf=static_out)
    updated_proj = -capture_proj + 0.25
    updated_eager = gdp_replay_decode(core, layer, updated_proj, cache, decodes)
    static_proj.copy_(updated_proj)
    static_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out[0], updated_eager[0], atol=1e-3, rtol=1e-3)
    assert not torch.allclose(static_out[0], capture_eager[0], atol=1e-2, rtol=1e-2)
    assert (static_out[1] == 0).all()
    assert not hasattr(core, "_gdp_replay_workspace")

    # Reject non-admitted widths (intermediate and out-of-range) and non-divisible decode rows.
    for bad_tokens in (2, max_tokens + 1):
        with pytest.raises(RuntimeError, match=r"\(1, 3\) tokens"):
            gdp_replay_decode(
                core,
                layer,
                torch.zeros((decodes * bad_tokens, proj_cols), dtype=torch.bfloat16, device=dev),
                cache,
                decodes,
            )
    with pytest.raises(RuntimeError, match="not divisible"):
        gdp_replay_decode(
            core,
            layer,
            torch.zeros((3, proj_cols), dtype=torch.bfloat16, device=dev),
            cache,
            decodes,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (_SM90 or torch.cuda.get_device_capability() in ((10, 0), (10, 3))),
    reason="Requires sm_90, sm_100 or sm_103 GPU",
)
@pytest.mark.parametrize("mode", ["fused", "separate_vec", "separate_scalar"])
def test_gdp_replay_extreme_negative_softplus_and_fp16_t1_padding(mode: str):
    """Verify B-07 stable softplus on all bundled replay gate paths and P-09 T=1 [0, -1] padding."""
    import math

    if _SM90 and mode == "fused":
        pytest.skip("sm_90 has no fused conv + GDP kernel")
    dev = torch.device("cuda")
    if _SM90:
        from tensorrt_llm._torch.modules.nemotron_shortcut import (
            _gdp_replay_sm90 as expected_gdp_op,
        )

        gdp_op, geom = gdp_replay_state.get_gdp_replay_kernels((9, 0))
    else:
        from tensorrt_llm._torch.modules.nemotron_shortcut._gdp_conv_replay import (
            gdp_conv_replay_kernels as expected_gdp_op,
        )

        gdp_op, geom = gdp_replay_state.get_gdp_replay_kernels()
    assert gdp_op is expected_gdp_op
    heads, dv, dk, m = 4, geom.DV, geom.DK, geom.NU
    conv_ch = geom.C_HEAD * heads
    tokens = 1
    ring_s = gdp_op.hist_slots(3)
    conv_rows = gdp_op.conv_state_rows(3)
    pool = 2

    # 1. B-07: a_raw=-20, dt_bias=0, A_log=20, g_clamp=5 with zero K/V update decays prior state
    #    by analytic exp(-exp(20) * log1p(exp(-20))) ~= 0.367879 across fused/vec/scalar gates.
    checkpoint = torch.zeros(
        (pool, heads, dv, dk), dtype=torch.float32 if _SM90 else torch.float16, device=dev
    )
    checkpoint[0, :, :, 0] = 1.0
    checkpoint[1] = 3.5
    ckpt_slot1_orig = checkpoint[1].clone()
    conv_ring = torch.zeros((pool, conv_rows, conv_ch), dtype=torch.bfloat16, device=dev)
    conv_w = torch.zeros((conv_ch, 4), dtype=torch.bfloat16, device=dev)
    # Set q_0 = 1.0 via conv tap 3 on the Q channels while leaving K and V zero (zero update).
    q_start = m * heads * (dv + dk)
    conv_w[q_start::dk, 3] = 1.0
    in_proj = torch.zeros((2, conv_ch + (m + 1) * heads), dtype=torch.bfloat16, device=dev)
    conv_in = in_proj[:, :conv_ch]
    ab = in_proj[:, conv_ch:]
    conv_in[0, q_start::dk] = 1.0
    ab[:, m * heads :] = -20.0
    # 4-byte misaligned slice forces scalar gate_prep (log_alpha_of) vs 8-byte aligned (bf16_half).
    if mode == "separate_scalar":
        raw_gp = torch.zeros((2 * heads + 1,), dtype=torch.float32, device=dev)
        gate_params = raw_gp[1:].view(2, heads)
        assert gate_params.data_ptr() % 8 == 4
    else:
        gate_params = torch.zeros((2, heads), dtype=torch.float32, device=dev)
    gate_params[0].fill_(20.0)
    gate_params[1].fill_(0.0)

    k_ring = torch.zeros((pool, heads, 2, ring_s, m, dk), dtype=torch.float16, device=dev)
    u_ring = torch.zeros((pool, heads, 2, ring_s, m, dv), dtype=torch.float16, device=dev)
    g_ring = torch.zeros((pool, heads, 2, ring_s), dtype=torch.float32, device=dev)
    ws = torch.empty(gdp_op.workspace_bytes(tokens, 2, heads), dtype=torch.uint8, device=dev)
    slots = torch.tensor([0, -1], dtype=torch.int32, device=dev)
    zeros = torch.zeros((2,), dtype=torch.int32, device=dev)
    ones = torch.ones((2,), dtype=torch.int32, device=dev)
    out = torch.full((2, tokens, heads, dv), float("nan"), dtype=torch.bfloat16, device=dev)
    gdp_op.gdp_conv_replay(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        slots,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        zeros,
        zeros,
        ones,
        None,
        scale=1.0,
        flush_min=3,
        out=out,
        workspace=ws,
        hist_layout="banked",
        hist_bank=zeros,
        lower_bound=-5.0,
        zero_inactive_out=True,
        fused=(mode == "fused"),
    )
    analytic_decay = math.exp(-math.exp(20.0) * math.log1p(math.exp(-20.0)))
    # query is L2-normalized with only lane 0 nonzero, so out[0, 0] equals analytic_decay (~0.367879).
    q0 = float(F.silu(torch.tensor(1.0)).item())
    expected_val = analytic_decay * (q0 / math.sqrt(q0 * q0 + 1e-6))
    torch.testing.assert_close(
        out[0, 0].float(),
        torch.full((heads, dv), expected_val, device=dev),
        atol=1e-2,
        rtol=1e-2,
    )
    # P-09: padding row slot=-1 with valid_len=1 outputs exact zero and leaves slot 1 untouched.
    assert (out[1] == 0).all()
    assert torch.equal(checkpoint[1], ckpt_slot1_orig)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Requires sm_100 or sm_103 GPU",
)
def test_gdp_replay_launcher_releases_caller_seed_storage():
    """Verify cached stochastic replay launchers do not pin caller-owned seed storage."""
    import gc
    import importlib
    import weakref

    from tensorrt_llm._torch.modules.nemotron_shortcut._gdp_conv_replay import (
        gdp_conv_replay_kernels as bundled_gdp_op,
    )

    dev = torch.device("cuda")
    gdp_op, geom = gdp_replay_state.get_gdp_replay_kernels()
    assert gdp_op is bundled_gdp_op
    op_mod = importlib.import_module(f"{gdp_op.__name__}.op")
    heads, dv, dk, m = 4, geom.DV, geom.DK, geom.NU
    conv_ch = geom.C_HEAD * heads
    tokens = 3
    batch = 1
    ring_s = gdp_op.hist_slots(tokens)
    conv_rows = gdp_op.conv_state_rows(tokens)
    pool = 2

    ab_cols = (m + 1) * heads
    proj_stride = conv_ch + ab_cols
    gen = torch.Generator(device=dev).manual_seed(7)
    proj = (
        torch.randn((batch * tokens, proj_stride), generator=gen, dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    conv_in = proj[:, :conv_ch]
    ab = proj[:, conv_ch : conv_ch + ab_cols]
    conv_w = torch.randn((conv_ch, 4), generator=gen, dtype=torch.bfloat16, device=dev) * 0.25
    gate_params = torch.zeros((2, heads), dtype=torch.float32, device=dev)
    gate_params[0].fill_(-1.0)
    gate_params[1].fill_(0.0)
    conv_ring = torch.zeros((pool, conv_rows, conv_ch), dtype=torch.bfloat16, device=dev)
    k_ring_base = (
        torch.randn((pool, heads, 2, ring_s, m, dk), generator=gen, dtype=torch.float16, device=dev)
        * 0.1
    )
    u_ring_base = (
        torch.randn((pool, heads, 2, ring_s, m, dv), generator=gen, dtype=torch.float16, device=dev)
        * 0.1
    )
    g_ring_base = torch.full((pool, heads, 2, ring_s), -0.3, dtype=torch.float32, device=dev)
    k_ring = k_ring_base.clone()
    u_ring = u_ring_base.clone()
    g_ring = g_ring_base.clone()
    slots = torch.zeros((batch,), dtype=torch.int32, device=dev)
    zeros = torch.zeros((batch,), dtype=torch.int32, device=dev)
    hist_len = torch.ones((batch,), dtype=torch.int32, device=dev)
    valid = torch.full((batch,), tokens, dtype=torch.int32, device=dev)
    out = torch.empty((batch, tokens, heads, dv), dtype=torch.bfloat16, device=dev)

    # Clear cached launchers to force a cold compile/cache entry for this stochastic route.
    op_mod._clear_launchers()
    torch.cuda.synchronize()
    base_ckpt = (
        torch.randn((pool, heads, dv, dk), generator=gen, dtype=torch.float16, device=dev) * 0.1
    )
    ckpt = base_ckpt.clone()

    # Simulate a 22-layer sizing cache manager's 512-byte seeds tensor and its layer-0 view.
    alloc_before_seed = torch.cuda.memory_allocated(dev)
    seeds_a = torch.full((22, 2), 11, dtype=torch.int64, device=dev)
    seed_bytes = torch.cuda.memory_allocated(dev) - alloc_before_seed
    assert seed_bytes == 512
    seeds_a_ref = weakref.ref(seeds_a)
    seed_view_a = seeds_a[0, :1]

    gdp_op.gdp_conv_replay(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        slots,
        gate_params,
        ckpt,
        k_ring,
        u_ring,
        g_ring,
        slots,
        zeros,
        hist_len,
        valid,
        seed_view_a,
        scale=dk**-0.5,
        flush_min=1,
        stochastic_rounding=None,
        out=out,
        workspace=None,
        hist_layout="banked",
        hist_bank=zeros,
        zero_inactive_out=True,
    )
    torch.cuda.synchronize()
    assert len(op_mod._LAUNCHERS) == 1
    route, cached_launcher = next(iter(op_mod._LAUNCHERS.items()))
    assert cached_launcher.seed is None

    # Drop the sizing manager's seeds view and backing tensor; CUDA storage must be freed while
    # the launcher remains cached.
    alloc_with_seed = torch.cuda.memory_allocated(dev)
    del seed_view_a, seeds_a
    gc.collect()
    assert seeds_a_ref() is None
    assert alloc_with_seed - torch.cuda.memory_allocated(dev) == seed_bytes
    assert op_mod._LAUNCHERS.get(route) is cached_launcher

    # A new manager's seed reuses the cached launcher and drives stochastic rounding on flush.
    def _run_with_seed(seed_val: int) -> torch.Tensor:
        conv_ring.zero_()
        k_ring.copy_(k_ring_base)
        u_ring.copy_(u_ring_base)
        g_ring.copy_(g_ring_base)
        state_copy = base_ckpt.clone()
        new_seeds = torch.tensor([[seed_val, seed_val ^ 0x5A5A5A5A]], dtype=torch.int64, device=dev)
        gdp_op.gdp_conv_replay(
            conv_in,
            ab,
            conv_w,
            conv_ring,
            slots,
            gate_params,
            state_copy,
            k_ring,
            u_ring,
            g_ring,
            slots,
            zeros,
            hist_len,
            valid,
            new_seeds[0, :1],
            scale=dk**-0.5,
            flush_min=1,
            stochastic_rounding=None,
            out=out,
            workspace=None,
            hist_layout="banked",
            hist_bank=zeros,
            zero_inactive_out=True,
        )
        torch.cuda.synchronize()
        return state_copy[0].clone()

    state_b1 = _run_with_seed(0x00000000)
    assert op_mod._LAUNCHERS.get(route) is cached_launcher
    assert cached_launcher.seed is None
    state_b2 = _run_with_seed(0x00000000)
    state_c = _run_with_seed(0xFFFFFFFF)
    assert torch.isfinite(state_b1).all()
    assert torch.equal(state_b1, state_b2)
    assert not torch.equal(state_b1, state_c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm107_chunked_prefill_declines_stream_capture_without_pool_mutation(monkeypatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.ssm import (
        gdp_chunked as gc,
    )

    dev = torch.device("cuda")
    q = torch.zeros((4, 4, 128), dtype=torch.bfloat16, device=dev)
    k = torch.zeros((4, 2, 4, 128), dtype=torch.bfloat16, device=dev)
    v = torch.zeros((4, 2, 4, 64), dtype=torch.bfloat16, device=dev)
    ld = -torch.ones((4, 4), dtype=torch.float32, device=dev)
    beta = torch.full((4, 2, 4), 0.5, dtype=torch.bfloat16, device=dev)
    pool = torch.ones((2, 4, 64, 128), dtype=torch.float32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    resumed = torch.tensor([False], dtype=torch.bool, device=dev)
    cu = torch.tensor([0, 4], dtype=torch.int32, device=dev)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (10, 7))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not gc.supports_chunked_prefill(q, k, v, ld, beta, pool, 4)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        gc.chunked_prefill(q, k, v, ld, beta, pool, slots, resumed, cu)
    assert float(pool.min().item()) == 1.0
