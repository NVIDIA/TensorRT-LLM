# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute the packed producer and compare its E4M3 operands and native attention."""

import json
import os
import signal
import subprocess  # nosec B404 - fixed interpreter and inline worker
import sys
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import pytest
import torch

from ._utils import _selected_module_params

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 PrimTS requires SM100, SM103 or SM107",
)

_Kind = Literal["swa", "swa_fp8", "main", "main_fp8"]
# A compiled probe takes (pool, indices, output); TVM-FFI supplies the current stream.
_Probe = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]
_POOL_LAYOUTS = [
    pytest.param("swa", 528, id="swa-compact"),
    pytest.param("swa", 609, id="swa-odd-stride"),
    pytest.param("swa_fp8", 512, id="swa-fp8-compact"),
    pytest.param("swa_fp8", 544, id="swa-fp8-padded-stride"),
    pytest.param("swa_fp8", 513, id="swa-fp8-odd-stride"),
    pytest.param("main", 288, id="main-compact"),
    pytest.param("main", 320, id="main-padded-stride"),
    pytest.param("main", 321, id="main-odd-stride"),
    pytest.param("main_fp8", 512, id="main-fp8-compact"),
    pytest.param("main_fp8", 544, id="main-fp8-padded-stride"),
    pytest.param("main_fp8", 513, id="main-fp8-odd-stride"),
]


@pytest.fixture(scope="module")
def _producer_probes() -> dict[_Kind, _Probe]:
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_producer import (
        _PackedSmemKvResource,
    )

    class _DecodeProbe:
        def __init__(self, kind: _Kind) -> None:
            self.is_main = kind in ("main", "main_fp8")
            self.swa_cache_format = "swa_fp8" if kind == "swa_fp8" else "swa"
            self.main_cache_format = "main_fp8" if kind == "main_fp8" else "main"

        @cute.kernel
        def kernel(
            self,
            pool: cute.Tensor,
            indices: cute.Tensor,
            output: cute.Tensor,
        ) -> None:
            lane = cute.arch.thread_idx()[0]
            selected = cute.arch.block_idx()[0]
            row = cutlass.Int32(indices[selected])
            dimension = cutlass.Int32(lane * 16)
            # Only the chosen source is accessed; no task graph or SMEM is needed
            # to invoke the same decoder that fills the native operand ring.
            resource = _PackedSmemKvResource(
                swa=pool,
                main=pool,
                swa_cache_format=self.swa_cache_format,
                main_cache_format=self.main_cache_format,
            )
            values = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for word in cutlass.range_constexpr(4):
                values[word] = cutlass.Int32(0)
            if cutlass.const_expr(self.is_main):
                resource._decode_main_chunk(row, dimension, values)
            else:
                resource._decode_swa_chunk(row, dimension, values)
            for word in cutlass.range_constexpr(4):
                output[selected, lane * 4 + word] = values[word]

        @cute.jit
        def __call__(
            self,
            pool: cute.Tensor,
            indices: cute.Tensor,
            output: cute.Tensor,
            stream: object,
        ) -> None:
            self.kernel(pool, indices, output).launch(
                grid=(indices.shape[0], 1, 1), block=(32, 1, 1), stream=stream
            )

    selected_rows = cute.sym_int()
    indices = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (selected_rows,), stride_order=(0,), assumed_align=4
    )
    output = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (selected_rows, 128), stride_order=(1, 0), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = {}
    for kind, width in (("swa", 528), ("swa_fp8", 512), ("main", 288), ("main_fp8", 512)):
        pool = cute.runtime.make_fake_tensor(
            cutlass.Uint8,
            (cute.sym_int(), width),
            stride=(cute.sym_int64(divisibility=1), 1),
            assumed_align=16,
        )
        compiled[kind] = cute.compile[cute.FrontendNext](
            _DecodeProbe(kind),
            pool,
            indices,
            output,
            stream,
            options="--enable-tvm-ffi --opt-level 2",
        )
    return compiled


def _pool(kind: _Kind, stride: int, rows: int = 5) -> torch.Tensor:
    layouts = {
        "swa": (528, 512, 16),
        "swa_fp8": (512, 512, 0),
        "main": (288, 256, 32),
        "main_fp8": (512, 512, 0),
    }
    width, payload_bytes, groups = layouts[kind]
    poison = 255 if kind in ("swa_fp8", "main_fp8") else 0xA5
    owner = torch.full((rows, stride), poison, device="cuda", dtype=torch.uint8)
    pool = owner[:, :width]
    row = torch.arange(rows, device=pool.device, dtype=torch.int32)[:, None]
    column = torch.arange(payload_bytes, device=pool.device, dtype=torch.int32)[None, :]
    payload = (column * 29 + row * 17) % 256
    if kind in ("swa", "swa_fp8", "main_fp8"):
        # All finite E4M3 encodings, including signed zeros and subnormals.
        payload = torch.where((payload & 127) == 127, payload - 1, payload)
        scales = [0, 1, 120, 124, 126, 127, 128, 130]
    else:
        # Nibbles cover every E2M1 encoding in both low/high positions.
        scales = [0, 128, 1, 129, 16, 144, 51, 179, 56, 184, 95, 223, 126, 254]
    pool[:, :payload_bytes] = payload.to(torch.uint8)
    if groups:
        scale_codes = torch.tensor(scales, device=pool.device, dtype=torch.uint8)
        group = torch.arange(groups, device=pool.device)[None, :]
        pool[:, payload_bytes:] = scale_codes[(group + row * 5) % len(scales)]
    return pool


def _decode_e4m3(encoded: torch.Tensor) -> torch.Tensor:
    """Decode the format arithmetically, without production conversion helpers."""
    bits = encoded.to(torch.int32)
    magnitude = bits & 127
    exponent, fraction = magnitude >> 3, magnitude & 7
    normal = (1.0 + fraction.float() / 8.0) * torch.exp2(exponent.float() - 7.0)
    value = torch.where(exponent == 0, fraction.float() * 2.0**-9, normal)
    value = torch.where(magnitude == 127, float("nan"), value)
    return torch.where((bits & 128) != 0, -value, value)


def _expected_bytes(pool: torch.Tensor, kind: _Kind) -> torch.Tensor:
    """Independently decode at unit tensor scale in FP32, then round/saturate to E4M3."""
    rows = pool.shape[0]
    if kind in ("swa_fp8", "main_fp8"):
        payload = _decode_e4m3(pool[:, :512]).reshape(rows, 16, 32)
        scales = torch.ones((rows, 16), device=pool.device)
    elif kind == "swa":
        payload = _decode_e4m3(pool[:, :512]).reshape(rows, 16, 32)
        scale_codes = pool[:, 512:].to(torch.int32)
        scales = torch.ldexp(torch.ones_like(scale_codes, dtype=torch.float32), scale_codes - 127)
        scales = torch.where(scale_codes == 255, float("nan"), scales)
    else:
        packed = pool[:, :256].to(torch.int32)
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=pool.device)
        payload = levels[codes & 7]
        payload = torch.where((codes & 8) != 0, -payload, payload).reshape(rows, 32, 16)
        scales = _decode_e4m3(pool[:, 256:])
    decoded = (payload * scales[..., None]).reshape(rows, 512)
    return decoded.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def _probe_output(indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    owner = torch.full(
        (indices.numel() + 2, 128), 0x25252525, device=indices.device, dtype=torch.int32
    )
    return owner, owner[1:-1]


def _assert_probe(
    output: torch.Tensor,
    owner: torch.Tensor,
    pool: torch.Tensor,
    kind: _Kind,
    indices: torch.Tensor,
) -> None:
    expected = torch.zeros((indices.numel(), 512), device=pool.device, dtype=torch.uint8)
    valid = (indices >= 0) & (indices < pool.shape[0])
    if pool.shape[0]:
        expected[valid] = _expected_bytes(pool, kind)[indices[valid].long()]
    torch.testing.assert_close(output.view(torch.uint8), expected, atol=0, rtol=0)
    for guard in (owner[0], owner[-1]):
        torch.testing.assert_close(guard, torch.full_like(guard, 0x25252525), atol=0, rtol=0)


@pytest.mark.parametrize(("kind", "stride"), _POOL_LAYOUTS)
@torch.inference_mode()
def test_prims_ts_fp8_producer_bytes(
    _producer_probes: dict[_Kind, _Probe], kind: _Kind, stride: int
) -> None:
    pool = _pool(kind, stride)
    indices = torch.tensor(
        [0, 1, 4, 0, 2, -1, -2147483648, 5, 6, 2147483647], device=pool.device, dtype=torch.int32
    )
    owner, output = _probe_output(indices)
    _producer_probes[kind](pool, indices, output)
    _assert_probe(output, owner, pool, kind, indices)
    assert pool.stride(0) == stride
    assert torch.count_nonzero(output[0]) > 0
    torch.testing.assert_close(output[0], output[3], atol=0, rtol=0)


@pytest.mark.parametrize("scale_byte", [0, 1, 254])
@torch.inference_mode()
def test_prims_ts_fp8_producer_ue8m0_extremes(
    _producer_probes: dict[_Kind, _Probe], scale_byte: int
) -> None:
    pool = _pool("swa", 609)
    pool[:, 512:].fill_(scale_byte)
    indices = torch.tensor([0, 1, 4], device=pool.device, dtype=torch.int32)
    owner, output = _probe_output(indices)
    _producer_probes["swa"](pool, indices, output)
    _assert_probe(output, owner, pool, "swa", indices)
    # At unit tensor scale, byte zero (2**-127) and one flush every payload to
    # zero, and byte 254's FP32 product overflows but saturates to +-448.
    decoded = output.view(torch.uint8).view(torch.float8_e4m3fn).float()
    assert torch.isfinite(decoded).all()
    if scale_byte == 254:
        assert decoded.abs().max() == 448
    else:
        assert torch.count_nonzero(decoded) == 0


@torch.inference_mode()
def test_prims_ts_fp8_producer_empty_main(_producer_probes: dict[_Kind, _Probe]) -> None:
    pool = _pool("main", 321, rows=1)[:0]
    indices = torch.tensor(
        [0, -1, 1, 2147483647, -2147483648], device=pool.device, dtype=torch.int32
    )
    owner, output = _probe_output(indices)
    _producer_probes["main"](pool, indices, output)
    _assert_probe(output, owner, pool, "main", indices)


@pytest.mark.parametrize("stride", [512, 513])
@torch.inference_mode()
def test_prims_ts_fp8_producer_empty_ordinary_swa(
    _producer_probes: dict[_Kind, _Probe], stride: int
) -> None:
    pool = _pool("swa_fp8", stride, rows=1)[:0]
    indices = torch.tensor(
        [0, -1, 1, 2147483647, -2147483648], device=pool.device, dtype=torch.int32
    )
    owner, output = _probe_output(indices)
    _producer_probes["swa_fp8"](pool, indices, output)
    _assert_probe(output, owner, pool, "swa_fp8", indices)


@pytest.mark.parametrize("kind", ["swa", "main"])
@torch.inference_mode()
def test_prims_ts_fp8_producer_nan_scale(
    _producer_probes: dict[_Kind, _Probe], kind: _Kind
) -> None:
    pool = _pool(kind, 609 if kind == "swa" else 321)
    pool[:, 512 if kind == "swa" else 256 :].fill_(255 if kind == "swa" else 127)
    indices = torch.tensor([0, -1, pool.shape[0]], device=pool.device, dtype=torch.int32)
    owner, output = _probe_output(indices)
    _producer_probes[kind](pool, indices, output)
    # E4M3 has two NaN encodings; the NaN sign is not part of this contract.
    assert ((output[0].view(torch.uint8) & 127) == 127).all()
    assert torch.count_nonzero(output[1:]) == 0
    for guard in (owner[0], owner[-1]):
        torch.testing.assert_close(guard, torch.full_like(guard, 0x25252525), atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["swa", "swa_fp8", "main", "main_fp8"])
@torch.inference_mode()
def test_prims_ts_fp8_producer_graph_live_rows(
    _producer_probes: dict[_Kind, _Probe], kind: _Kind
) -> None:
    stride = {"swa": 609, "swa_fp8": 513, "main": 321, "main_fp8": 513}[kind]
    pool = _pool(kind, stride)
    indices = torch.tensor([0, 1, 4, -1], device=pool.device, dtype=torch.int32)
    owner, output = _probe_output(indices)
    probe = _producer_probes[kind]
    probe(pool, indices, output)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        probe(pool, indices, output)
    before = output.clone()
    # The same executable must reread live indices and pool bytes on replay.
    addresses = tuple(tensor.data_ptr() for tensor in (pool, indices, output))
    indices[1] = 0
    # Flip payload signs only; flipped scale bytes could encode NaN groups.
    pool[:, : 256 if kind == "main" else 512].bitwise_xor_(128)
    if kind in ("swa_fp8", "main_fp8"):
        indices[2] = pool.shape[0]
    graph.replay()
    _assert_probe(output, owner, pool, kind, indices)
    assert not torch.equal(output, before)
    assert tuple(tensor.data_ptr() for tensor in (pool, indices, output)) == addresses


@pytest.mark.parametrize(
    ("query_band", "heads", "swa_stride", "main_stride", "swa_cache_format"),
    [
        pytest.param("split", 64, 609, 321, "swa", id="split-64-609-321"),
        pytest.param("split", 65, 513, 321, "swa_fp8", id="split-65-513-321-swa-fp8"),
        pytest.param("unsplit", 3, 528, 320, "swa", id="unsplit-3-528-320"),
        pytest.param("vsplit2", 64, 512, 288, "swa_fp8", id="vsplit2-64-512-288-swa-fp8"),
    ],
)
@torch.inference_mode()
def test_prims_ts_fp8_attention_matches_native(
    query_band: Literal["split", "unsplit", "vsplit2"],
    heads: int,
    swa_stride: int,
    main_stride: int,
    swa_cache_format: Literal["swa", "swa_fp8"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode as native
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        sparse_plan as native_sparse_plan,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_packed import (
        PackedSparseMLA,
        _resolve_launch,
    )

    torch.manual_seed(9341)
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    # A few rows split V four ways, sm_count // 8 rows two ways and a full wave not at all.
    rows = {"split": 4, "vsplit2": sm_count // 8, "unsplit": sm_count + 1}[query_band]
    swa_width, main_width = 137, 149
    launch = _resolve_launch(device, rows, heads, swa_width, main_width, swa_cache_format)
    workspace = torch.empty(launch.workspace_bytes, device=device, dtype=torch.uint8)
    packed = PackedSparseMLA(workspace)
    packed.plan(
        device,
        rows,
        heads,
        max_topk=swa_width,
        max_extra_topk=main_width,
        has_sinks=True,
        swa_cache_format=swa_cache_format,
    )
    state = packed._state
    assert state is not None
    assert state.buffers["q8"].dtype == torch.float8_e4m3fn
    assert (
        state.buffers["q8"].untyped_storage().data_ptr() == workspace.untyped_storage().data_ptr()
    )
    assert (state.split_kv > 1) == (query_band != "unsplit")
    assert launch.profile.head_dim_ctas == {"split": 4, "vsplit2": 2, "unsplit": 1}[query_band]
    assert state.spec.kernel.make_config().sparse_reuse_kv

    # The native wrapper's heuristic otherwise chooses a different schedule.
    # Use exactly the packed profile, including split count and native KV8/Q2
    # defaults (no explicit reuse_kv_stages override), without changing native code.
    monkeypatch.setattr(native_sparse_plan, "select_sparse_mla_profile", lambda **_: launch.profile)
    baseline = native.BatchSparseMLADecodePagedTSWrapper()
    baseline.plan(
        device,
        rows,
        heads,
        max_topk=swa_width,
        max_extra_topk=main_width,
        q_dtype=torch.float8_e4m3fn,
        use_attention_sinks=True,
        return_lse=True,
    )
    assert baseline.state["requested_splits"] == state.split_kv

    q = (torch.randn((rows, 1, heads, 512), device=device) * 0.125).bfloat16()
    swa, main = _pool(swa_cache_format, swa_stride, 13), _pool("main", main_stride, 11)
    if swa_cache_format == "swa":
        swa[:, 512:] = (120 + torch.arange(16, device=device) % 5).to(torch.uint8)
    main_scales = torch.tensor(
        [16, 160, 48, 184, 64, 200, 80, 208], device=device, dtype=torch.uint8
    )
    main[:, 256:] = main_scales[torch.arange(32, device=device) % main_scales.numel()]
    query_row = torch.arange(rows, device=device, dtype=torch.int32)[:, None]
    si = (torch.arange(swa_width, device=device, dtype=torch.int32)[None, :] + query_row * 3) % 13
    mi = (torch.arange(main_width, device=device, dtype=torch.int32)[None, :] + query_row * 5) % 11
    si[:, 0], si[:, 1], si[:, 2], si[:, 3], si[:, 4] = 0, -1, 0, 13, 2147483647
    mi[:, 0], mi[:, 1], mi[:, 2], mi[:, 3] = 0, 0, -1, 11
    sl = torch.full((rows,), swa_width, device=device, dtype=torch.int32)
    ml = torch.full((rows,), main_width, device=device, dtype=torch.int32)
    sl[1::4], sl[2::4], sl[3::4] = 17, 0, 0
    ml[1::4], ml[2::4], ml[3::4] = 0, main_width - 11, 0
    softmax_scale, output_scale = 512**-0.5, 0.75
    sinks = torch.linspace(-1, 1, heads, device=device)
    output_owner = torch.full((rows + 2, 1, heads, 512), 7.5, device=device, dtype=torch.bfloat16)
    output = output_owner[1:-1]
    output.fill_(torch.nan)
    expected = torch.empty_like(q)
    expected_lse = torch.empty((rows, 1, heads), device=device)

    def run_packed() -> None:
        packed.run(
            q,
            swa,
            si,
            sl,
            extra_kv_cache=main,
            extra_sparse_indices=mi,
            extra_sparse_lens=ml,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            sinks=sinks,
            out=output,
        )

    def assert_native() -> None:
        # Q8 is Q rounded RN/satfinite at unit scale.
        expected_q8 = q.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        torch.testing.assert_close(
            state.buffers["q8"].view(torch.uint8), expected_q8, atol=0, rtol=0
        )
        # Dense E4M3 pools are an independent test oracle, never a production
        # staging path. Native gather has no physical-pool bound, so use -1 for
        # the same entries masked by the actual packed producer's bounds check.
        native_swa = (
            _expected_bytes(swa, swa_cache_format).view(torch.float8_e4m3fn).view(-1, 1, 512)
        )
        native_main = _expected_bytes(main, "main").view(torch.float8_e4m3fn).view(-1, 1, 512)
        native_si = torch.where((si >= 0) & (si < swa.shape[0]), si, -1)
        native_mi = torch.where((mi >= 0) & (mi < main.shape[0]), mi, -1)
        baseline.run(
            state.buffers["q8"],
            native_swa,
            native_si,
            sl,
            extra_kv_cache=native_main,
            extra_indices=native_mi,
            extra_lengths=ml,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            attention_sinks=sinks,
            out=expected,
            lse=expected_lse,
            validate=False,
        )
        # Both paths use identical FP8 Q/K/V, schedules and reduction splits;
        # only the packed producer differs. The external interface stays BF16.
        assert q.dtype == output.dtype == expected.dtype == torch.bfloat16
        torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(state.buffers["lse"], expected_lse, atol=0.002, rtol=0.002)
        assert torch.count_nonzero(output[3::4]) == 0
        for guard in (output_owner[0], output_owner[-1]):
            torch.testing.assert_close(guard, torch.full_like(guard, 7.5), atol=0, rtol=0)

    run_packed()
    assert_native()
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        run_packed()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_packed()
    # Replay rereads Q, both pools, both index lists and the sinks; the host
    # scales stay as captured. The largest MAIN and UE8M0 SWA scales saturate
    # products beyond 448 in both the producer and the oracle.
    if swa_cache_format == "swa_fp8":
        swa.bitwise_xor_(128)
        main[:, 256:].fill_(126)
    else:
        swa[:, 512:].fill_(129)
    q.mul_(0.5)
    si[:, 0] = 1
    mi[:, 0] = 2
    sinks.add_(0.25)
    graph.replay()
    assert_native()


def _main_bank_case(
    page_dtype: torch.dtype, stride: int
) -> tuple[torch.Tensor, object, torch.Tensor]:
    """A MAIN pool, a three-request bank plan over it and each bank row's physical row."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2PrimsTSMainBank

    pool = _pool("main", stride, rows=37)
    page_size, base, counts = 8, 6, [29, 0, 26]
    # Request 0 ends on an unbacked page and crosses the pool end on page 4;
    # request 1 owns no rows; request 2 maps a page beyond the pool.
    page_rows = [[3, 0, 4, -1], [0, 0, 0, 0], [1, 9, -1, 2]]
    pages = torch.tensor(page_rows, device=pool.device, dtype=page_dtype)
    starts = [base, base + 29, base + 29, base + 55]
    plan = CSA2PrimsTSMainBank(
        offsets=torch.tensor(starts, device=pool.device, dtype=torch.int64),
        base=base,
        rows=sum(counts),
        pages=pages,
        page_size=page_size,
        num_requests=len(counts),
    )
    physical = []
    for request, count in enumerate(counts):
        for logical in range(count):
            page = page_rows[request][logical // page_size]
            row = page * page_size + logical % page_size
            physical.append(row if page >= 0 and row < pool.shape[0] else -1)
    return pool, plan, torch.tensor(physical, device=pool.device, dtype=torch.int32)


@pytest.mark.parametrize("stride", [288, 320, 321])
@pytest.mark.parametrize("page_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_prims_ts_main_bank_matches_producer(
    _producer_probes: dict[_Kind, _Probe], stride: int, page_dtype: torch.dtype
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import decode_main_bank

    pool, plan, physical = _main_bank_case(page_dtype, stride)
    owner = torch.full((plan.rows + 2, 512), 0x5A, device=pool.device, dtype=torch.uint8)
    bank = owner[1:-1]
    decode_main_bank(pool, plan, bank)
    # The producer's own MAIN decode of each bank row's physical record; unbacked
    # pages and rows beyond the pool decode to zero rows.
    probe_owner, probe = _probe_output(physical)
    _producer_probes["main"](pool, physical, probe)
    _assert_probe(probe, probe_owner, pool, "main", physical)
    torch.testing.assert_close(bank, probe.view(torch.uint8), atol=0, rtol=0)
    assert torch.count_nonzero(bank[physical >= 0]) > 0
    assert torch.count_nonzero(bank[physical < 0]) == 0
    for guard in (owner[0], owner[-1]):
        torch.testing.assert_close(guard, torch.full_like(guard, 0x5A), atol=0, rtol=0)


@pytest.mark.parametrize("page_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_prims_ts_main_bank_decodes_marked_rows(page_dtype: torch.dtype) -> None:
    """With marks, exactly the marked rows decode as a full decode would, and their marks clear."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_bank,
        main_bank_marks,
    )

    pool, plan, physical = _main_bank_case(page_dtype, 321)
    full = torch.empty((plan.rows, 512), device=pool.device, dtype=torch.uint8)
    decode_main_bank(pool, plan, full)
    arenas = {}
    marks = main_bank_marks(arenas, pool.device, plan.rows)
    assert marks.shape == (plan.rows,) and torch.count_nonzero(marks) == 0
    # Both requests that own rows, request 0's unbacked last row and the bank's
    # last row; any nonzero byte marks a row.
    chosen = [0, 3, 28, 29, 40, plan.rows - 1]
    assert physical[28] < 0
    marks[chosen] = torch.tensor([1, 7, 1, 1, 255, 1], device=pool.device, dtype=torch.uint8)
    selected = torch.zeros(plan.rows, device=pool.device, dtype=torch.bool)
    selected[chosen] = True
    bank = torch.full_like(full, 0x5A)
    decode_main_bank(pool, plan, bank, marks)
    torch.testing.assert_close(bank[selected], full[selected], atol=0, rtol=0)
    assert bool((bank[~selected] == 0x5A).all())
    assert torch.count_nonzero(marks) == 0
    # Cleared marks decode nothing more.
    bank.fill_(0x5A)
    decode_main_bank(pool, plan, bank, marks)
    assert bool((bank == 0x5A).all())
    # Retained marks grow zero-filled, and must cover exactly the bank's rows.
    grown = main_bank_marks(arenas, pool.device, 300)
    assert grown.shape == (300,) and torch.count_nonzero(grown) == 0
    with pytest.raises(ValueError, match="marks"):
        decode_main_bank(pool, plan, bank, marks[:-1])


@torch.inference_mode()
def test_prims_ts_main_bank_nan_scale() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import decode_main_bank

    pool, plan, physical = _main_bank_case(torch.int32, 321)
    pool[:, 256:].fill_(127)
    bank = torch.empty((plan.rows, 512), device=pool.device, dtype=torch.uint8)
    decode_main_bank(pool, plan, bank)
    # E4M3 has two NaN encodings; the NaN sign is not part of this contract.
    assert ((bank[physical >= 0] & 127) == 127).all()
    assert torch.count_nonzero(bank[physical < 0]) == 0


def _native_staged_rows(swa: torch.Tensor, main: torch.Tensor | None, multiplier: float):
    """Native E4M3 staging of one query that selects every SWA row, or, with ``main``, no SWA
    row and every MAIN row: the staged bytes in selection order."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs

    rows = (swa if main is None else main).shape[0]
    assert rows <= 128
    dtype = torch.int32 if main is None else torch.int64
    selected = torch.arange(rows, device="cuda", dtype=dtype)[None]
    unselected = torch.full((1, 128), -1, device="cuda", dtype=dtype)
    q = torch.zeros(1, 1, 512, dtype=torch.bfloat16, device="cuda")
    metadata = CSA2TrtllmMetadata.for_query_tile(
        q, 0 if main is None else rows, staging_dtype=torch.float8_e4m3fn
    )
    metadata.stage_selected(
        CSA2BackendForwardArgs(
            swa_pool=swa,
            swa_indices=selected if main is None else unselected,
            main_pool=main,
            topk_indices=None if main is None else selected,
            swa_cache_format="swa",
        ),
        kv_scale_orig_quant=torch.tensor([multiplier], device="cuda"),
        kv_scale_quant_orig=torch.tensor([1.0 / multiplier], device="cuda"),
        q_scale_quant_orig=torch.ones(1, device="cuda"),
    )
    # Valid selections are staged in order from the primary pool's first row.
    assert metadata.prepared_lens[0].item() == rows
    torch.testing.assert_close(
        metadata.prepared_indices[0, :rows].long(), selected[0].long(), atol=0, rtol=0
    )
    return metadata.swa_pool.view(torch.uint8)[0, :rows]


@pytest.mark.parametrize("exponent", [0, -3, 2])
@torch.inference_mode()
def test_native_staging_matches_prims_ts_main_bytes(
    _producer_probes: dict[_Kind, _Probe], exponent: int
) -> None:
    """Native E4M3 staging and PrimTS's selection bank turn each NVFP4 MAIN record into the same
    E4M3(x / 2**e) bytes, so a change to either conversion fails here."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_records,
        main_records_storage,
    )

    main = _pool("main", 320, rows=96)
    swa = _pool("swa", 528, rows=1)
    native = _native_staged_rows(swa, main, 2.0**-exponent)
    arenas = {}
    bank = main_records_storage(arenas, main.device, main.shape[0])[: main.shape[0]]
    records = torch.arange(main.shape[0], device=main.device, dtype=torch.int32)[None]
    decode_main_records(main, records, bank, arenas, scale_exponent=exponent)
    torch.testing.assert_close(native, bank, atol=0, rtol=0)
    if exponent == 0:
        owner, probe = _probe_output(records[0])
        _producer_probes["main"](main, records[0], probe)
        torch.testing.assert_close(native, probe.view(torch.uint8), atol=0, rtol=0)
    assert torch.count_nonzero(native) > 0


@torch.inference_mode()
def test_native_staging_matches_prims_ts_swa_bytes(_producer_probes: dict[_Kind, _Probe]) -> None:
    """Native unit-scale E4M3 staging and the PrimTS producer decode 528-byte scaled SWA records to
    the same bytes for every finite UE8M0 group scale (0 to 254)."""
    # Native staging reads 16-byte aligned rows.
    swa = _pool("swa", 528, rows=16)
    groups = torch.arange(16 * 16, device=swa.device).reshape(16, 16)
    swa[:, 512:] = (groups % 255).to(torch.uint8)
    native = _native_staged_rows(swa, None, 1.0)
    indices = torch.arange(swa.shape[0], device=swa.device, dtype=torch.int32)
    owner, probe = _probe_output(indices)
    _producer_probes["swa"](swa, indices, probe)
    torch.testing.assert_close(native, probe.view(torch.uint8), atol=0, rtol=0)


def test_precompile_workers_compile_csa2_kernels(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Workers of the shared PrimTS precompile pool compile the CSA2 kernels plans lack into the
    persistent cache, where this process then finds them: the NVFP4 MAIN and TMA gather kernels
    of valid-prefix plans and a packed producer kernel, in one pool."""
    from flashinfer.jit import env as jit_env

    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_precompile
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed

    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    relative = jit_env.FLASHINFER_JIT_DIR.relative_to(jit_env.FLASHINFER_CACHE_DIR)
    monkeypatch.setattr(
        jit_env, "FLASHINFER_JIT_DIR", tmp_path / ".cache" / "flashinfer" / relative
    )
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "3")
    monkeypatch.setenv("TLLM_PRIMTS_WARM_STRICT", "1")
    device = torch.device("cuda", torch.cuda.current_device())
    common = dict(max_topk=128, max_extra_topk=512, swa_cache_format="swa_fp8")
    variants = [
        dict(common, main_cache_format="main", valid_prefix=True),
        dict(common, main_cache_format="main_fp8", valid_prefix=True),
        dict(common, main_cache_format="main", valid_prefix=False),
    ]
    first = []
    for options in variants:
        missing = _prims_ts_packed.packed_sparse_mla_missing_rows(device, 16, 64, **options)
        assert missing
        first.append((missing[0], options))
    prims_ts_precompile.precompile_payloads(
        [
            prims_ts_precompile.encode_payload(device.index, rows, 64, options, kind="csa2_packed")
            for rows, options in first
        ]
    )
    for rows, options in first:
        assert rows not in _prims_ts_packed.packed_sparse_mla_missing_rows(
            device, 16, 64, **options
        )
    # This process loads them without compiling.
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    _prims_ts_packed._compile_packed.cache_clear()
    mla_decode.get_compiled_mla_decode.cache_clear()
    for rows, options in first:
        assert _prims_ts_packed.compile_packed_sparse_mla_rows(device, rows, 64, **options)


@pytest.mark.parametrize("query_band", ["split", "unsplit"])
@torch.inference_mode()
def test_prims_ts_main_bank_attention_matches_packed(
    query_band: Literal["split", "unsplit"],
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import decode_main_bank
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_packed import (
        PackedSparseMLA,
        _resolve_launch,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2PrimsTSMainBank

    torch.manual_seed(9343)
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    rows = {"split": 4, "unsplit": sm_count + 1}[query_band]
    heads, swa_width, main_width = 64, 128, 149
    plans = {}
    for main_format in ("main", "main_fp8"):
        launch = _resolve_launch(
            device, rows, heads, swa_width, main_width, "swa_fp8", main_cache_format=main_format
        )
        packed = PackedSparseMLA(
            torch.empty(launch.workspace_bytes, device=device, dtype=torch.uint8)
        )
        packed.plan(
            device,
            rows,
            heads,
            max_topk=swa_width,
            max_extra_topk=main_width,
            has_sinks=True,
            swa_cache_format="swa_fp8",
            main_cache_format=main_format,
        )
        plans[main_format] = packed
    assert (plans["main"]._state.split_kv > 1) == (query_band == "split")
    q = (torch.randn((rows, 1, heads, 512), device=device) * 0.125).bfloat16()
    swa, main = _pool("swa_fp8", 512, 13), _pool("main", 288, 11)
    main_scales = torch.tensor(
        [16, 160, 48, 184, 64, 200, 80, 208], device=device, dtype=torch.uint8
    )
    main[:, 256:] = main_scales[torch.arange(32, device=device) % main_scales.numel()]
    # One request whose pages map every pool row to the same bank row.
    bank_plan = CSA2PrimsTSMainBank(
        offsets=torch.tensor([0, main.shape[0]], device=device, dtype=torch.int64),
        base=0,
        rows=main.shape[0],
        pages=torch.arange(main.shape[0], device=device, dtype=torch.int32)[None, :],
        page_size=1,
        num_requests=1,
    )
    bank = torch.empty((bank_plan.rows, 512), device=device, dtype=torch.uint8)
    decode_main_bank(main, bank_plan, bank)
    query_row = torch.arange(rows, device=device, dtype=torch.int32)[:, None]
    si = (torch.arange(swa_width, device=device, dtype=torch.int32)[None, :] + query_row * 3) % 13
    mi = (torch.arange(main_width, device=device, dtype=torch.int32)[None, :] + query_row * 5) % 11
    si[:, 0], si[:, 1], si[:, 2], si[:, 3], si[:, 4] = 0, -1, 0, 13, 2147483647
    mi[:, 0], mi[:, 1], mi[:, 2], mi[:, 3] = 0, 0, -1, 11
    sl = torch.full((rows,), swa_width, device=device, dtype=torch.int32)
    ml = torch.full((rows,), main_width, device=device, dtype=torch.int32)
    sl[1::4], sl[2::4], sl[3::4] = 17, 0, 0
    ml[1::4], ml[2::4], ml[3::4] = 0, main_width - 11, 0
    sinks = torch.linspace(-1, 1, heads, device=device)
    outputs, lses = {}, {}
    for main_format, source in (("main", main), ("main_fp8", bank)):
        outputs[main_format] = torch.full_like(q, torch.nan)
        plans[main_format].run(
            q,
            swa,
            si,
            sl,
            extra_kv_cache=source,
            extra_sparse_indices=mi,
            extra_sparse_lens=ml,
            softmax_scale=512**-0.5,
            output_scale=0.75,
            sinks=sinks,
            out=outputs[main_format],
        )
        lses[main_format] = plans[main_format]._state.buffers["lse"].clone()
    # Identical operands, schedule and reduction: the bank changes only how they arrive.
    assert torch.isfinite(outputs["main"]).all()
    torch.testing.assert_close(outputs["main_fp8"], outputs["main"], atol=0, rtol=0)
    torch.testing.assert_close(lses["main_fp8"], lses["main"], atol=0, rtol=0)
    # Q already rounded RN/satfinite to unit-scale E4M3 is read as is.
    q8 = q.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    prequantized = torch.full_like(q, torch.nan)
    plans["main_fp8"].run(
        q8,
        swa,
        si,
        sl,
        extra_kv_cache=bank,
        extra_sparse_indices=mi,
        extra_sparse_lens=ml,
        softmax_scale=512**-0.5,
        output_scale=0.75,
        sinks=sinks,
        out=prequantized,
    )
    torch.testing.assert_close(prequantized, outputs["main"], atol=0, rtol=0)


@pytest.mark.parametrize("band", ["vsplit", "split", "one_wave", "persistent", "waves"])
@torch.inference_mode()
def test_prims_ts_packed_schedule_matches_plain_keep_ab(
    band: Literal["vsplit", "split", "one_wave", "persistent", "waves"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The selected schedule computes exactly what plain nonpersistent Keep-AB does.

    Beyond one resident wave the static persistent scheduler runs single-split tiles;
    every grid also caches sparse coordinates once and pairs correction rows.
    """
    import dataclasses

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    heads, swa_width, main_width = 64, 128, 149
    capacity = 128 + (main_width + 127) // 128 * 128
    # One CTA per SM: grids beyond one wave persist, with one split and one V owner.
    for rows, scheduler in ((sm_count, "nonpersistent"), (sm_count + 1, "static")):
        profile = packed._select_packed_profile(rows, heads, capacity, sm_count)
        assert profile.scheduler == scheduler, rows
        assert profile.uniform_offset_cache and profile.paired_correction
    # Half a wave still splits KV but leaves no room to also split V.
    rows = {
        "vsplit": 4,
        "split": sm_count // 2,
        "one_wave": sm_count,
        "persistent": sm_count + 1,
        "waves": 2 * sm_count + 3,
    }[band]
    selected = packed._select_packed_profile(rows, heads, capacity, sm_count)
    assert (selected.split_kv > 1) == (band in ("vsplit", "split"))
    assert (selected.head_dim_ctas > 1) == (band == "vsplit")
    assert (selected.scheduler == "static") == (band in ("persistent", "waves"))
    torch.manual_seed(9347)
    q = (torch.randn((rows, 1, heads, 512), device=device) * 0.125).bfloat16()
    swa, main = _pool("swa_fp8", 512, 13), _pool("main", 288, 11)
    query_row = torch.arange(rows, device=device, dtype=torch.int32)[:, None]
    si = (torch.arange(swa_width, device=device, dtype=torch.int32)[None, :] + query_row * 3) % 13
    mi = (torch.arange(main_width, device=device, dtype=torch.int32)[None, :] + query_row * 5) % 11
    si[:, 1], mi[:, 2], mi[:, 3] = -1, -1, 11
    sl = torch.full((rows,), swa_width, device=device, dtype=torch.int32)
    ml = torch.full((rows,), main_width, device=device, dtype=torch.int32)
    sl[1::4], ml[2::4], sl[3::4], ml[3::4] = 17, main_width - 11, 0, 0
    sinks = torch.linspace(-1, 1, heads, device=device)
    plain = dataclasses.replace(
        selected, scheduler="nonpersistent", uniform_offset_cache=False, paired_correction=False
    )
    choose = packed._select_packed_profile
    outputs, lses = {}, {}
    for name, profile in (("selected", selected), ("plain", plain)):
        monkeypatch.setattr(packed, "_select_packed_profile", lambda *_, _p=profile: _p)
        launch = packed._resolve_launch(device, rows, heads, swa_width, main_width, "swa_fp8")
        assert launch.profile == profile
        wrapper = packed.PackedSparseMLA(
            torch.empty(launch.workspace_bytes, device=device, dtype=torch.uint8)
        )
        wrapper.plan(
            device,
            rows,
            heads,
            max_topk=swa_width,
            max_extra_topk=main_width,
            swa_cache_format="swa_fp8",
        )
        outputs[name] = torch.full_like(q, torch.nan)
        wrapper.run(
            q,
            swa,
            si,
            sl,
            extra_kv_cache=main,
            extra_sparse_indices=mi,
            extra_sparse_lens=ml,
            softmax_scale=512**-0.5,
            sinks=sinks,
            out=outputs[name],
        )
        lses[name] = wrapper._state.buffers["lse"].clone()
    monkeypatch.setattr(packed, "_select_packed_profile", choose)
    assert torch.isfinite(outputs["selected"]).all()
    torch.testing.assert_close(outputs["selected"], outputs["plain"], atol=0, rtol=0)
    torch.testing.assert_close(lses["selected"], lses["plain"], atol=0, rtol=0)


def _valid_prefix_lists(
    lengths: torch.Tensor, capacity: int, pool_rows: int, step: int
) -> torch.Tensor:
    """Compact lists: in-pool rows, duplicates included, before each live length; -1 after."""
    query_row = torch.arange(lengths.shape[0], device=lengths.device, dtype=torch.int32)[:, None]
    column = torch.arange(capacity, device=lengths.device, dtype=torch.int32)[None, :]
    indices = (column * 7 + query_row * step) % pool_rows
    return torch.where(column < lengths[:, None], indices, -1).contiguous()


def _gather_case(rows: int, heads: int, has_main: bool, has_sinks: bool, swa, main) -> dict:
    device = swa.device
    swa_width, main_width = 128, 149
    sl = torch.full((rows,), swa_width, device=device, dtype=torch.int32)
    sl[1::4] = 17
    ml = torch.full((rows,), main_width, device=device, dtype=torch.int32)
    ml[2::4] = main_width - 11
    if has_sinks:
        # Rows that attend only to the sinks.
        sl[3::4] = 0
        ml[3::4] = 0
    torch.manual_seed(5521)
    case = dict(
        q=(torch.randn((rows, 1, heads, 512), device=device) * 0.125).bfloat16(),
        swa_cache=swa,
        swa_indices=_valid_prefix_lists(sl, swa_width, swa.shape[0], 3),
        swa_lengths=sl,
        sinks=torch.linspace(-1, 1, heads, device=device) if has_sinks else None,
    )
    if has_main:
        case.update(
            extra_kv_cache=main,
            extra_sparse_indices=_valid_prefix_lists(ml, main_width, main.shape[0], 5),
            extra_sparse_lens=ml,
        )
    return case


def _run_gather_case(packed, case: dict, *, valid_prefix: bool) -> tuple:
    rows, _, heads, _ = case["q"].shape
    has_main = "extra_kv_cache" in case
    max_extra_topk = case["extra_sparse_indices"].shape[1] if has_main else 0
    device = case["q"].device
    size = packed.get_packed_sparse_mla_workspace_size(
        device, rows, heads, max_topk=128, max_extra_topk=max_extra_topk
    )
    wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
    wrapper.plan(
        device,
        rows,
        heads,
        max_topk=128,
        max_extra_topk=max_extra_topk,
        has_sinks=case["sinks"] is not None,
        swa_cache_format="swa_fp8",
        main_cache_format="main_fp8" if has_main else "main",
        valid_prefix=valid_prefix,
    )
    out = torch.full_like(case["q"], torch.nan)
    inputs = {key: value for key, value in case.items() if key != "q"}
    wrapper.run(case["q"], **inputs, softmax_scale=512**-0.5, out=out, validate=True)
    return wrapper, out, wrapper._state.buffers["lse"].clone()


@torch.inference_mode()
def test_prims_ts_large_plan_rounds_bf16_query_outside_the_arena(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan of more rows than the arena's E4M3 Q holds rounds a BF16 Q into a buffer of the
    run's own, exactly as the arena copy would, and its arena keeps no Q rows."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    rows = torch.cuda.get_device_properties(0).multi_processor_count + 1
    case = _gather_case(
        rows, 64, True, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    arena, expected, expected_lse = _run_gather_case(packed, case, valid_prefix=True)
    assert arena._state.query is not None and arena._state.buffers["q8"].shape[0] == rows
    full = packed.get_packed_sparse_mla_workspace_size(
        "cuda", rows, 64, max_topk=128, max_extra_topk=149
    )
    monkeypatch.setattr(packed, "_Q8_ARENA_ROWS", rows - 1)
    own, out, lse = _run_gather_case(packed, case, valid_prefix=True)
    assert own._state.query is None and own._state.buffers["q8"].shape[0] == 0
    # The plan's own E4M3 Q is workspace the plan holds, listed once beside its arena views.
    assert own._q8 is not None and own._q8.numel() == rows * 64 * 512
    assert sum(tensor is own._q8 for tensor in own.workspace_tensors) == 1
    assert arena._q8 is None
    assert (
        full
        - packed.get_packed_sparse_mla_workspace_size(
            "cuda", rows, 64, max_topk=128, max_extra_topk=149
        )
        >= rows * 64 * 512
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(lse, expected_lse, atol=0, rtol=0)


@torch.inference_mode()
def test_prims_ts_large_plan_sets_up_query_rounding_only_eagerly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A large plan whose first BF16 Q rounding setup failed after its Q buffer was allocated
    rejects a CUDA Graph capture before setting the rounding up there; a later eager run sets
    it up and matches the plan's arena copy."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    rows = torch.cuda.get_device_properties(0).multi_processor_count + 1
    case = _gather_case(
        rows, 64, True, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    _, expected, _ = _run_gather_case(packed, case, valid_prefix=True)
    monkeypatch.setattr(packed, "_Q8_ARENA_ROWS", rows - 1)
    setups = []

    def failing_setup(*args, **kwargs):
        setups.append(torch.cuda.is_current_stream_capturing())
        raise RuntimeError("Q rounding setup failed")

    wrapper = packed.PackedSparseMLA(
        torch.empty(
            packed.get_packed_sparse_mla_workspace_size(
                "cuda", rows, 64, max_topk=128, max_extra_topk=149
            ),
            device="cuda",
            dtype=torch.uint8,
        )
    )
    wrapper.plan(
        torch.device("cuda", torch.cuda.current_device()),
        rows,
        64,
        max_topk=128,
        max_extra_topk=149,
        has_sinks=True,
        swa_cache_format="swa_fp8",
        main_cache_format="main_fp8",
        valid_prefix=True,
    )
    out = torch.full_like(case["q"], torch.nan)
    inputs = {key: value for key, value in case.items() if key != "q"}

    def run() -> None:
        wrapper.run(case["q"], **inputs, softmax_scale=512**-0.5, out=out, validate=False)

    with monkeypatch.context() as failing:
        failing.setattr(packed.UnitScaleQuery, "plan", failing_setup)
        with pytest.raises(RuntimeError, match="Q rounding setup failed"):
            run()
        assert wrapper._q8 is not None and wrapper._query is None
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="before CUDA Graph capture"):
            with torch.cuda.graph(graph):
                run()
    assert setups == [False]
    run()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _force_gather(packed, monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    """Run the gather kernel on the producer's own schedule, with overrides, for every grid."""
    monkeypatch.setattr(
        packed,
        "_select_gather_profile",
        lambda rows, heads, capacity, sm: replace(
            packed._select_packed_profile(rows, heads, capacity, sm), **overrides
        ),
    )


_WS_GATHER = dict(
    ws_mma=True,
    ws_store_cols=64,
    ws_tma_store=True,
    page_pipeline_stages=2,
    ws_tail_staged_stripes=5,
)
# Plans with MAIN rows (capacity above the 256-row minimum) also stage Q in the
# K/V ring and retain ten D128 K/V stages.
_WS_MULTI_TILE = dict(ws_q_in_kv=True, reuse_kv_stages=10)


@pytest.mark.parametrize(
    ("band", "has_main", "has_sinks"),
    [
        ("vsplit", True, True),
        ("split", True, True),
        ("split", False, True),
        ("one_wave", True, True),
        ("persistent", True, True),
        ("persistent", False, True),
        ("persistent", False, False),
        ("vsplit", True, False),
    ],
)
@torch.inference_mode()
def test_prims_ts_gather_matches_packed_producer(
    band: Literal["vsplit", "split", "one_wave", "persistent"],
    has_main: bool,
    has_sinks: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TMA gather4 over plain E4M3 rows computes exactly what the packed producer does."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rows = {"vsplit": 4, "split": 32, "one_wave": sm_count, "persistent": sm_count + 1}[band]
    _force_gather(packed, monkeypatch)
    # Dense rows of every finite E4M3 encoding, signed zeros and subnormals included.
    case = _gather_case(
        rows, 64, has_main, has_sinks, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    gathered, out, lse = _run_gather_case(packed, case, valid_prefix=True)
    produced, expected, expected_lse = _run_gather_case(packed, case, valid_prefix=False)
    assert gathered._state.gather is not None and produced._state.gather is None
    # The gather kernel served every run: no producer variant was compiled for it.
    assert not gathered._packed
    assert (gathered._state.gather.split_kv > 1) == (band in ("vsplit", "split"))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(lse, expected_lse, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("band", "has_main", "has_sinks"),
    [
        ("one_wave", True, True),
        ("persistent", True, True),
        ("multi_tile", True, True),
        ("persistent", False, True),
        ("one_wave", False, False),
    ],
)
@torch.inference_mode()
def test_prims_ts_gather_ws_matches_packed_producer(
    band: Literal["one_wave", "persistent", "multi_tile"],
    has_main: bool,
    has_sinks: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 64-head WS gather schedule (TMEM Q, TMA output) computes exactly what the producer does."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rows = {"one_wave": sm_count, "persistent": sm_count + 1, "multi_tile": 4 * sm_count + 3}[band]
    _force_gather(packed, monkeypatch, **_WS_GATHER, **(_WS_MULTI_TILE if has_main else {}))
    case = _gather_case(
        rows, 64, has_main, has_sinks, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    gathered, out, lse = _run_gather_case(packed, case, valid_prefix=True)
    produced, expected, expected_lse = _run_gather_case(packed, case, valid_prefix=False)
    assert gathered._state.gather is not None and produced._state.gather is None
    # The gather kernel served every run: no producer variant was compiled for it.
    assert not gathered._packed
    assert gathered._state.gather.split_kv == 1
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(lse, expected_lse, atol=0, rtol=0)


@torch.inference_mode()
def test_prims_ts_arena_plans_keep_each_others_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plans of several row counts over one workspace keep the constants each one reads.

    An SWA-only plan without sinks binds the shared empty extra lists and -inf sinks. A larger
    plan over the same workspace lays its per-run scratch after the constants, so replaying
    the smaller plan after the larger one has run gives the same bits.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    small, large = sm_count + 1, 4 * sm_count + 3
    _force_gather(packed, monkeypatch)
    device = torch.device("cuda", torch.cuda.current_device())
    swa, main = _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    cases = {rows: _gather_case(rows, 64, False, False, swa, main) for rows in (small, large)}
    workspace = torch.empty(
        max(
            packed.get_packed_sparse_mla_workspace_size(
                device, rows, 64, swa_cache_format="swa_fp8", constant_rows=large
            )
            for rows in (small, large)
        ),
        device=device,
        dtype=torch.uint8,
    )

    def plan(rows: int) -> object:
        wrapper = packed.PackedSparseMLA(workspace)
        wrapper.plan(
            device,
            rows,
            64,
            has_sinks=False,
            swa_cache_format="swa_fp8",
            valid_prefix=True,
            constant_rows=large,
        )
        return wrapper

    def run(wrapper, rows: int) -> torch.Tensor:
        case = cases[rows]
        out = torch.full_like(case["q"], torch.nan)
        inputs = {key: value for key, value in case.items() if key != "q"}
        wrapper.run(case["q"], **inputs, softmax_scale=512**-0.5, out=out, validate=True)
        return out

    first = plan(small)
    expected = run(first, small)
    second = plan(large)
    run(second, large)
    for name in ("dummy_extra", "no_sinks", "raw_lengths"):
        assert first._state.buffers[name].data_ptr() == second._state.buffers[name].data_ptr()
    assert first._state.gather is not None and not first._packed
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(run(first, small), expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="must cover the plan's rows"):
        packed.PackedSparseMLA(workspace).plan(
            device, large, 64, swa_cache_format="swa_fp8", constant_rows=small
        )


@pytest.mark.parametrize(("swa_stride", "main_stride"), [(1024, 512), (512, 513)])
@torch.inference_mode()
def test_prims_ts_gather_plan_reads_padded_pools_with_producer(
    swa_stride: int, main_stride: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that are not dense 512-byte records take the producer kernel they need."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    _force_gather(packed, monkeypatch)
    case = _gather_case(
        4, 64, True, True, _pool("swa_fp8", swa_stride, 300), _pool("main_fp8", main_stride, 200)
    )
    gathered, out, _ = _run_gather_case(packed, case, valid_prefix=True)
    _, expected, _ = _run_gather_case(packed, case, valid_prefix=False)
    aligned = swa_stride % 16 == 0 and main_stride % 16 == 0
    assert gathered._state.compiled is None and set(gathered._packed) == {aligned}
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_prims_ts_gather_plan_validates_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    _force_gather(packed, monkeypatch)
    case = _gather_case(4, 64, True, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200))
    for key in ("swa_indices", "extra_sparse_indices"):
        holed = dict(case)
        holed[key] = case[key].clone()
        holed[key][0, 1] = -1
        with pytest.raises(ValueError, match="valid_prefix"):
            _run_gather_case(packed, holed, valid_prefix=True)
        # Without the promise, the producer masks the hole.
        _run_gather_case(packed, holed, valid_prefix=False)


def test_prims_ts_gather_profile_selection() -> None:
    """Plain E4M3 rows are gathered by TMA: 64-head single-split, single-V plans on every
    grid, other plans on persistent grids of over four KV tiles per CTA."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    assert packed.gathers_plain_rows("swa_fp8", "main_fp8", 512)
    assert packed.gathers_plain_rows("swa_fp8", "main", 0)
    assert not packed.gathers_plain_rows("swa_fp8", "main", 512)
    assert not packed.gathers_plain_rows("swa", "main_fp8", 512)
    for sm_count in (148, 152):
        for capacity in (640, 256):
            # Sixty-four heads: grids too small for one split and one V owner per tile
            # keep the producer; every larger one takes the WS gather schedule.
            for rows, gathered in (
                (4, False),
                (sm_count // 2, False),
                (sm_count // 2 + 1, True),
                (140, True),
                (sm_count + 1, True),
                (8064, True),
            ):
                profile = packed._select_gather_profile(rows, 64, capacity, sm_count)
                producer = packed._select_packed_profile(rows, 64, capacity, sm_count)
                assert packed._quantizes_output(producer) == gathered, (rows, capacity, sm_count)
                multi_tile = _WS_MULTI_TILE if capacity > 256 else {}
                expected = replace(producer, **_WS_GATHER, **multi_tile) if gathered else None
                assert profile == expected, (rows, capacity, sm_count)
        narrow_bands = {
            # Five KV tiles: every persistent grid gathers.
            640: ((140, False), (sm_count, False), (sm_count + 1, True)),
            # Two KV tiles: persistent grids gather from over four tiles per CTA.
            256: ((sm_count + 1, False), (2 * sm_count, False), (2 * sm_count + 1, True)),
        }
        # Sixteen heads keep the producer's plain schedule.
        for capacity, cases in narrow_bands.items():
            for rows, gathered in cases:
                profile = packed._select_gather_profile(rows, 16, capacity, sm_count)
                narrow = packed._select_packed_profile(rows, 16, capacity, sm_count)
                assert profile == (narrow if gathered else None), (rows, capacity, sm_count)
            assert packed._select_packed_profile(8064, 16, capacity, sm_count).scheduler == "static"


def _rope_table(device: torch.device, positions: int) -> torch.Tensor:
    """FP32 [P, 64] GPT-J table: 32 cosines, then 32 sines, of independent angles."""
    angles = torch.rand((positions, 32), device=device, dtype=torch.float32) * 6.2832
    return torch.cat((angles.cos(), angles.sin()), dim=1).contiguous()


def _run_mxfp8_case(
    packed, case: dict, groups: int, *, valid_prefix: bool
) -> tuple[torch.Tensor, ...]:
    """The plan's BF16 output, and its MXFP8 output written into poisoned buffers."""
    _, bf16, _ = _run_gather_case(packed, case, valid_prefix=valid_prefix)
    rows, _, heads, _ = case["q"].shape
    has_main = "extra_kv_cache" in case
    max_extra_topk = case["extra_sparse_indices"].shape[1] if has_main else 0
    device = case["q"].device
    size = packed.get_packed_sparse_mla_workspace_size(
        device, rows, heads, max_topk=128, max_extra_topk=max_extra_topk
    )
    wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
    wrapper.plan(
        device,
        rows,
        heads,
        max_topk=128,
        max_extra_topk=max_extra_topk,
        has_sinks=case["sinks"] is not None,
        swa_cache_format="swa_fp8",
        main_cache_format="main_fp8" if has_main else "main",
        valid_prefix=valid_prefix,
        output_groups=groups,
    )
    depth = heads * 512 // groups
    data = torch.full((groups, rows, depth), 0x7F, device=device, dtype=torch.uint8)
    scale_rows = (rows + 127) // 128 * 128
    scales = torch.full(
        (groups * scale_rows * depth // 32,), 0xAB, device=device, dtype=torch.uint8
    )
    positions = torch.randint(0, 1000, (rows,), device=device, dtype=torch.int32)
    cos_sin = _rope_table(device, 1000)
    inputs = {key: value for key, value in case.items() if key != "q"}
    returned = wrapper.run(
        case["q"],
        **inputs,
        softmax_scale=512**-0.5,
        out=None,
        validate=True,
        output_quant=(data.view(torch.float8_e4m3fn), scales, positions, cos_sin),
    )
    assert returned.data_ptr() == data.data_ptr()
    return wrapper, bf16, data, scales, positions, cos_sin


@pytest.mark.parametrize(
    ("engine", "band", "heads", "groups"),
    [
        ("ws_gather", "one_wave", 64, 8),
        ("ws_gather", "persistent", 64, 8),
        ("ws_gather", "aligned", 64, 8),
        ("gather", "persistent", 64, 8),
        ("producer", "persistent", 64, 8),
        ("gather", "persistent", 16, 2),
        ("producer", "one_wave", 16, 2),
        ("producer", "aligned", 16, 2),
    ],
)
@torch.inference_mode()
def test_prims_ts_mxfp8_output_matches_inverse_rope_mxfp8(
    engine: Literal["gather", "producer", "ws_gather"],
    band: Literal["one_wave", "persistent", "aligned"],
    heads: int,
    groups: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused MXFP8 output equals inverse_rope_mxfp8 of the BF16 output, byte for byte.

    ``ws_gather`` stages the quantized output of the 64-head WS schedule for TMA stores;
    the other engines quantize per lane and store directly.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    # One resident wave, a persistent grid with padded scale rows, and a 128-row multiple.
    rows = {"one_wave": 140, "persistent": 2 * sm_count + 37, "aligned": 384}[band]
    _force_gather(
        packed,
        monkeypatch,
        **({**_WS_GATHER, **_WS_MULTI_TILE} if engine == "ws_gather" else {}),
    )
    case = _gather_case(
        rows, heads, True, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    wrapper, bf16, data, scales, positions, cos_sin = _run_mxfp8_case(
        packed, case, groups, valid_prefix=engine != "producer"
    )
    assert (wrapper._state.gather is not None) == (engine != "producer")
    assert torch.isfinite(bf16).all()
    expected, expected_scales = inverse_rope_mxfp8(
        bf16.view(rows, heads * 512), positions, cos_sin, groups
    )
    assert torch.equal(data, expected.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


def _run_nvfp4_case(packed, case: dict, *, valid_prefix: bool, groups: int | None = None) -> tuple:
    """Plan ``swa_fp8`` SWA with NVFP4 MAIN records and run the case once.

    Returns the plan, its BF16 output (or, with ``groups``, its MXFP8 data and scales and
    the RoPE inputs) and its LSE.
    """
    rows, _, heads, _ = case["q"].shape
    device = case["q"].device
    max_extra_topk = case["extra_sparse_indices"].shape[1]
    size = packed.get_packed_sparse_mla_workspace_size(
        device, rows, heads, max_topk=128, max_extra_topk=max_extra_topk
    )
    wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
    wrapper.plan(
        device,
        rows,
        heads,
        max_topk=128,
        max_extra_topk=max_extra_topk,
        has_sinks=case["sinks"] is not None,
        swa_cache_format="swa_fp8",
        main_cache_format="main",
        valid_prefix=valid_prefix,
        output_groups=groups,
    )
    inputs = {key: value for key, value in case.items() if key != "q"}
    if groups is None:
        out = torch.full_like(case["q"], torch.nan)
        wrapper.run(case["q"], **inputs, softmax_scale=512**-0.5, out=out, validate=True)
        return wrapper, out, wrapper._state.buffers["lse"].clone()
    depth = heads * 512 // groups
    data = torch.full((groups, rows, depth), 0x7F, device=device, dtype=torch.uint8)
    scales = torch.full(
        ((groups * ((rows + 127) // 128 * 128) * depth) // 32,),
        0xAB,
        device=device,
        dtype=torch.uint8,
    )
    positions = torch.randint(0, 1000, (rows,), device=device, dtype=torch.int32)
    cos_sin = _rope_table(device, 1000)
    wrapper.run(
        case["q"],
        **inputs,
        softmax_scale=512**-0.5,
        out=None,
        validate=True,
        output_quant=(data.view(torch.float8_e4m3fn), scales, positions, cos_sin),
    )
    return wrapper, (data, scales, positions, cos_sin), wrapper._state.buffers["lse"].clone()


@pytest.mark.parametrize(
    ("band", "has_sinks"),
    [
        ("small", True),
        ("one_wave", True),
        ("persistent", True),
        ("multi_tile", True),
        ("persistent", False),
    ],
)
@torch.inference_mode()
def test_prims_ts_nvfp4_main_matches_packed_producer(band: str, has_sinks: bool) -> None:
    """The native NVFP4 MAIN kernel decodes each selected MAIN record exactly as the producer.

    It serves valid-prefix 64-head plans over E4M3 SWA rows and NVFP4 MAIN records, below
    half a wave of rows on the half-wave schedule of one CTA per row. The producer divides
    such grids across KV splits, so those rows are checked against the leading rows of a
    one-wave producer plan, whose rows each take one CTA.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    one_wave = 140
    rows = {
        "small": 8,
        "one_wave": one_wave,
        "persistent": sm_count + 1,
        "multi_tile": 4 * sm_count + 3,
    }[band]
    # Every E2M1 payload nibble and E4M3 group scale, saturating products included.
    main = _pool("main", 288, 200)
    case = _gather_case(max(rows, one_wave), 64, True, has_sinks, _pool("swa_fp8", 512, 300), main)
    produced, expected, expected_lse = _run_nvfp4_case(packed, case, valid_prefix=False)
    if rows < one_wave:
        per_row = ("q", "swa_indices", "swa_lengths", "extra_sparse_indices", "extra_sparse_lens")
        case = {key: value[:rows] if key in per_row else value for key, value in case.items()}
        expected, expected_lse = expected[:rows], expected_lse[:rows]
    fused, out, lse = _run_nvfp4_case(packed, case, valid_prefix=True)
    assert fused._state.nvfp4 is not None and produced._state.nvfp4 is None
    assert produced._state.split_kv == 1
    assert fused._state.compiled is None
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(lse, expected_lse, atol=0, rtol=0)
    assert fused._state.nvfp4.split_kv == 1


@pytest.mark.parametrize("band", ["one_wave", "persistent"])
@torch.inference_mode()
def test_prims_ts_nvfp4_main_mxfp8_output_matches_inverse_rope_mxfp8(band: str) -> None:
    """The NVFP4 MAIN kernel's fused MXFP8 output equals inverse_rope_mxfp8 of its BF16 output."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rows = {"one_wave": 140, "persistent": 2 * sm_count + 37}[band]
    case = _gather_case(rows, 64, True, True, _pool("swa_fp8", 512, 300), _pool("main", 288, 200))
    _, bf16, _ = _run_nvfp4_case(packed, case, valid_prefix=True)
    wrapper, (data, scales, positions, cos_sin), _ = _run_nvfp4_case(
        packed, case, valid_prefix=True, groups=8
    )
    assert wrapper._state.nvfp4 is not None
    assert torch.isfinite(bf16).all()
    expected, expected_scales = inverse_rope_mxfp8(bf16.view(rows, 64 * 512), positions, cos_sin, 8)
    assert torch.equal(data, expected.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


@pytest.mark.parametrize(("swa_stride", "main_stride"), [(1024, 288), (512, 304)])
@torch.inference_mode()
def test_prims_ts_nvfp4_main_plan_reads_padded_pools_with_producer(
    swa_stride: int, main_stride: int
) -> None:
    """Pools that are not dense records of their format take the producer kernel."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    case = _gather_case(
        140, 64, True, True, _pool("swa_fp8", swa_stride, 300), _pool("main", main_stride, 200)
    )
    fused, out, _ = _run_nvfp4_case(packed, case, valid_prefix=True)
    _, expected, _ = _run_nvfp4_case(packed, case, valid_prefix=False)
    assert fused._state.nvfp4 is not None and set(fused._packed) == {True}
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_prims_ts_nvfp4_main_admission() -> None:
    """64-head plans with MAIN rows decode MAIN records in the kernel on the native one-CTA
    Keep-AB schedule of a single split and V owner, which also fuses the MXFP8 output;
    grids below half a wave take the half-wave schedule instead of a divided one, and
    persistent grids the static scheduler."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    device = torch.device("cuda", 0)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    capability = packed._compute_capability(device)
    for rows in (1, 8, 32, sm_count // 2 - 1, sm_count // 2 + 1, 140, sm_count + 1, 1252, 8064):
        assert packed.decodes_nvfp4_main(device, rows, 64, 128, 512), rows
        assert packed.decodes_nvfp4_main(device, rows, 64, 128, 512, quantized_output=True), rows
        profile = packed._select_nvfp4_profile(rows, 64, 640, sm_count, capability)
        assert (profile.family, profile.split_kv, profile.head_dim_ctas) == ("keep", 1, 1), rows
        assert profile.scheduler in ("static", "nonpersistent"), rows
    assert not packed.decodes_nvfp4_main(device, 1252, 16, 128, 512)
    assert not packed.decodes_nvfp4_main(device, 1252, 64, 128, 0)


@pytest.mark.parametrize("exponent", [-2, 2])
def test_prims_ts_nvfp4_main_needs_unit_swa_storage_scale(
    exponent: int, swa_fp8_storage_exponent: Callable[[int], None]
) -> None:
    """The NVFP4 MAIN kernel decodes MAIN at unit scale and the other kernels in the SWA rows'
    domain, so at a non-unit swa_fp8 storage scale no plan binds it or precompiles it, and
    every tile decodes MAIN in the SWA rows' domain whatever its row count."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    device = torch.device("cuda", 0)
    rows = torch.cuda.get_device_properties(device).multi_processor_count + 1
    options = dict(
        max_topk=128,
        max_extra_topk=512,
        has_sinks=True,
        swa_cache_format="swa_fp8",
        main_cache_format="main",
        valid_prefix=True,
        output_groups=None,
        raw_selections=False,
    )
    assert not packed.gathers_plain_rows("swa_fp8", "main", 512)

    def nvfp4_launch() -> object:
        return packed._resolve_launch(
            device, rows, 64, 128, 512, "swa_fp8", valid_prefix=True
        ).nvfp4

    swa_fp8_storage_exponent(0)
    assert packed.decodes_nvfp4_main(device, rows, 64, 128, 512)
    assert nvfp4_launch() is not None
    assert packed._precompile_specs(device, rows, 64, **options)[1]
    swa_fp8_storage_exponent(exponent)
    assert not packed.decodes_nvfp4_main(device, rows, 64, 128, 512)
    assert not packed.decodes_nvfp4_main(device, rows, 64, 128, 512, quantized_output=True)
    assert nvfp4_launch() is None
    assert not packed._precompile_specs(device, rows, 64, **options)[1]


@pytest.mark.parametrize("route", ["nvfp4", "gather", "packed"])
@torch.inference_mode()
def test_prims_ts_dependent_launch_reads_after_preceding_writer(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A programmatic dependent attention launch reads its selections only after the kernel
    before it.

    A PDL attention grid may start while that kernel still runs; the persistent WS gather grid
    runs its prologue then and waits after it, while the NVFP4 MAIN and packed-producer grids
    wait at entry. In a CUDA graph, the kernel directly before the attention releases its dependents
    at entry and writes the MAIN selections only about a millisecond later; the attention takes
    E4M3 Q, so that no Q rounding runs between the two, and matches the same attention launched
    without PDL bit for bit. A dependent of the same writer that never waits reads the stale
    selections, so an attention that read them before its wait would differ.
    """
    from _torch.helpers import copy_without_wait, late_copy

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    device = torch.device("cuda", torch.cuda.current_device())
    rows = torch.cuda.get_device_properties(device).multi_processor_count + 1
    swa_format = "swa" if route == "packed" else "swa_fp8"
    main_format = "main_fp8" if route == "gather" else "main"
    swa = _pool(swa_format, 528 if swa_format == "swa" else 512, 300)
    main = _pool(main_format, 512 if main_format == "main_fp8" else 288, 200)
    case = _gather_case(rows, 64, True, True, swa, main)
    q8 = case["q"].to(torch.float8_e4m3fn)
    stale = case["extra_sparse_indices"]
    width = stale.shape[1]
    fresh = torch.where(stale >= 0, (stale + 7) % main.shape[0], stale)
    assert not torch.equal(fresh, stale)

    def plan(enabled: bool):
        monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1" if enabled else "0")
        launch = packed._resolve_launch(
            device,
            rows,
            64,
            128,
            width,
            swa_format,
            main_cache_format=main_format,
            valid_prefix=route != "packed",
        )
        if route == "packed":
            kernel = launch.kernel
            assert kernel.enable_pdl == enabled and not kernel.pdl_wait_after_prologue
        else:
            kernel = (launch.nvfp4 if route == "nvfp4" else launch.gather).spec.kernel
            assert kernel.enable_pdl == enabled and kernel.pdl_wait_after_prologue == enabled
        size = packed.get_packed_sparse_mla_workspace_size(
            device, rows, 64, max_topk=128, max_extra_topk=width, swa_cache_format=swa_format
        )
        wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
        wrapper.plan(
            device,
            rows,
            64,
            max_topk=128,
            max_extra_topk=width,
            has_sinks=True,
            swa_cache_format=swa_format,
            main_cache_format=main_format,
            valid_prefix=route != "packed",
        )
        if route == "packed":
            assert wrapper._state.gather is None and wrapper._state.nvfp4 is None
        else:
            assert getattr(wrapper._state, route) is not None
        return wrapper

    def run(wrapper, indices, out):
        inputs = {key: value for key, value in case.items() if key != "q"}
        inputs["extra_sparse_indices"] = indices
        wrapper.run(q8, **inputs, softmax_scale=512**-0.5, out=out, validate=False)

    reference = plan(False)
    expected = torch.full_like(case["q"], torch.nan)
    run(reference, fresh, expected)
    expected_lse = reference._state.buffers["lse"].clone()

    dependent = plan(True)
    delay_ns = 1_000_000
    indices = torch.empty_like(fresh)
    seen = torch.empty_like(fresh)
    out = torch.full_like(case["q"], torch.nan)
    # A process's first launch of a kernel loads it and does not overlap its predecessor.
    late_copy(fresh, indices, 0)
    copy_without_wait(indices, seen)
    late_copy(fresh, indices, 0)
    run(dependent, indices, out)
    torch.cuda.synchronize()
    control = torch.cuda.CUDAGraph()
    with torch.cuda.graph(control):
        late_copy(fresh, indices, delay_ns)
        copy_without_wait(indices, seen)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        late_copy(fresh, indices, delay_ns)
        run(dependent, indices, out)
    for _ in range(3):
        indices.copy_(stale)
        control.replay()
        torch.cuda.synchronize()
        assert torch.equal(indices, fresh)
        assert not torch.equal(seen, fresh), "the writer finished before its dependent started"
        indices.copy_(stale)
        out.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(dependent._state.buffers["lse"], expected_lse, atol=0, rtol=0)


@torch.inference_mode()
def test_prims_ts_mxfp8_output_plan_contract() -> None:
    """Only single-split, single-V-CTA plans store MXFP8, and their run takes no BF16 output.

    CSA2 offers the MXFP8 output only to plans of the 64-head WS gather schedule.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    device = torch.device("cuda", 0)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    assert not packed.fuses_mxfp8_output(device, 4, 64, 128, 149)
    assert packed.fuses_mxfp8_output(device, 140, 64, 128, 149)
    assert packed.fuses_mxfp8_output(device, 2 * sm_count + 37, 64, 128, 512)
    assert not packed.fuses_mxfp8_output(device, 8 * sm_count + 37, 16, 128, 512)
    size = packed.get_packed_sparse_mla_workspace_size(device, 4, 64, max_extra_topk=149)
    wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
    with pytest.raises(ValueError, match="single-split"):
        wrapper.plan(device, 4, 64, max_extra_topk=149, output_groups=8)
    case = _gather_case(4, 64, True, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200))
    planned, out, _ = _run_gather_case(packed, case, valid_prefix=False)
    inputs = {key: value for key, value in case.items() if key != "q"}
    data = torch.empty((8, 4, 4096), device=device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(8 * 128 * 128, device=device, dtype=torch.uint8)
    quant = (data, scales, torch.zeros(4, device=device, dtype=torch.int32), _rope_table(device, 4))
    with pytest.raises(ValueError, match="output_quant"):
        planned.run(case["q"], **inputs, softmax_scale=512**-0.5, out=out, output_quant=quant)
    # An MXFP8 output plan rejects output buffers of another device before it zeroes their
    # padded scale rows.
    rows = 140
    case = _gather_case(
        rows, 64, True, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    size = packed.get_packed_sparse_mla_workspace_size(device, rows, 64, max_extra_topk=149)
    mxfp8 = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
    mxfp8.plan(
        device,
        rows,
        64,
        max_extra_topk=149,
        has_sinks=True,
        swa_cache_format="swa_fp8",
        main_cache_format="main_fp8",
        valid_prefix=True,
        output_groups=8,
    )
    elsewhere = torch.device("cpu")
    scales = torch.full((8 * 256 * 128,), 0xFF, device=elsewhere, dtype=torch.uint8)
    quant = (
        torch.empty((8, rows, 4096), device=elsewhere, dtype=torch.float8_e4m3fn),
        scales,
        torch.zeros(rows, device=elsewhere, dtype=torch.int32),
        _rope_table(elsewhere, rows),
    )
    inputs = {key: value for key, value in case.items() if key != "q"}
    with pytest.raises(ValueError, match="plan's device"):
        mxfp8.run(case["q"], **inputs, softmax_scale=512**-0.5, out=None, output_quant=quant)
    assert bool((scales == 0xFF).all())


@pytest.mark.parametrize("stride", [288, 321])
@torch.inference_mode()
def test_prims_ts_main_records_match_main_bank(stride: int) -> None:
    """A selection bank row decodes its record exactly as the request bank decodes that row."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_bank,
        decode_main_records,
        main_records_storage,
    )

    pool, plan, physical = _main_bank_case(torch.int32, stride)
    full = torch.empty((plan.rows, 512), device=pool.device, dtype=torch.uint8)
    decode_main_bank(pool, plan, full)
    # Bank rows of records past the pool or negative keep their bytes: nothing reads them.
    extra = torch.tensor([pool.shape[0], -5], device=pool.device, dtype=torch.int32)
    records = torch.cat([physical, extra]).view(-1, 1).contiguous()
    arenas = {}
    bank = main_records_storage(arenas, pool.device, records.numel())
    bank.fill_(0x5A)
    decode_main_records(pool, records, bank, arenas)
    valid = records.view(-1) >= 0
    valid[-2:] = False
    torch.testing.assert_close(
        bank[: plan.rows][valid[: plan.rows]], full[valid[: plan.rows]], atol=0, rtol=0
    )
    assert bool((bank[~valid] == 0x5A).all())
    # The storage is allocated once at its reserved capacity and never moves.
    assert main_records_storage(arenas, pool.device, 7).data_ptr() == bank.data_ptr()
    with pytest.raises(ValueError, match="selection bank"):
        decode_main_records(pool, records, bank[:-1], arenas)


def _dedup_reference(records: torch.Tensor, pool_rows: int) -> torch.Tensor:
    """Each selection's owner: the smallest flat index selecting its pool row, else itself."""
    flat = records.view(-1).tolist()
    first, owners = {}, []
    for index, record in enumerate(flat):
        if 0 <= record < pool_rows:
            owners.append(first.setdefault(record, index))
        else:
            owners.append(index)
    return torch.tensor(owners, dtype=torch.int32).view(records.shape)


@pytest.mark.parametrize("start_epoch", [0, 2**31 - 2], ids=["fresh", "sign-boundary"])
@torch.inference_mode()
def test_prims_ts_main_records_dedup(start_epoch: int) -> None:
    """Deduplicated selection banks decode each selected row once, at its first selection.

    Every selection reads its owner's bank row, which holds exactly what the plain selection
    bank decodes for it. Owner slots carry an epoch, so later calls, eager or replayed from a
    CUDA Graph, with other records never see an earlier call's owners. The epoch is never
    reset, so the calls also run from just below 2^31, where a 32-bit selection field would
    move the epoch into the sign bit of the slots' signed maximum.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_records,
        dedup_main_records,
        main_record_owners,
        main_records_storage,
    )

    torch.manual_seed(4111)
    device = torch.device("cuda", torch.cuda.current_device())
    main = _pool("main", 288, 2000)
    rows, width = 24, 512
    arenas, plain_arenas = {}, {}
    bank = main_records_storage(arenas, device, rows * width)
    plain = main_records_storage(plain_arenas, device, rows * width)
    bank_rows = torch.empty((rows, width), device=device, dtype=torch.int32)
    main_record_owners(arenas, device, main.shape[0])[1].fill_(start_epoch)

    def check(records: torch.Tensor) -> None:
        decode_main_records(main, records, plain, plain_arenas)
        owners = _dedup_reference(records.cpu(), main.shape[0]).to(device)
        torch.testing.assert_close(bank_rows, owners, atol=0, rtol=0)
        valid = ((records >= 0) & (records < main.shape[0])).view(-1)
        read = bank[bank_rows.view(-1).long()]
        torch.testing.assert_close(read[valid], plain[valid], atol=0, rtol=0)

    def case(seed: int) -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(seed)
        # Four query rows per request draw from one shared set, as draft tokens do.
        shared = torch.randint(
            0, main.shape[0], (rows // 4, 700), device=device, generator=generator
        )
        pick = torch.randint(0, 700, (rows, width), device=device, generator=generator)
        records = shared[torch.arange(rows, device=device)[:, None] // 4, pick].to(torch.int32)
        records[:, -7:] = -1
        records[3, :5] = main.shape[0] + 9
        return records.contiguous()

    for seed in (1, 2):
        records = case(seed)
        dedup_main_records(main, records, bank_rows, bank, arenas)
        check(records)
    # A captured call claims with the device epoch each replay advances.
    records = case(3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dedup_main_records(main, records, bank_rows, bank, arenas)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dedup_main_records(main, records, bank_rows, bank, arenas)
    for seed in (4, 5):
        records.copy_(case(seed))
        graph.replay()
        torch.cuda.synchronize()
        check(records)
    with pytest.raises(ValueError, match="like records"):
        dedup_main_records(main, records, bank_rows[:-1], bank, arenas)


@torch.inference_mode()
def test_prims_ts_main_record_owners_outlive_growth_for_captured_graphs() -> None:
    """A CUDA Graph captured over a small MAIN pool keeps deduplicating exactly after an eager
    call over a larger pool grows the owner slots: the slots it captured stay allocated."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_bank as prims_bank

    torch.manual_seed(4113)
    device = torch.device("cuda", torch.cuda.current_device())
    small, large = _pool("main", 288, 300), _pool("main", 288, 3000)
    rows, width = 8, 512
    arenas, plain_arenas = {}, {}
    bank = prims_bank.main_records_storage(arenas, device, rows * width)
    plain = prims_bank.main_records_storage(plain_arenas, device, rows * width)
    bank_rows = torch.empty((rows, width), device=device, dtype=torch.int32)

    def case(pool: torch.Tensor, seed: int) -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(seed)
        records = torch.randint(
            0, pool.shape[0], (rows, width), device=device, generator=generator
        ).to(torch.int32)
        records[:, -5:] = -1
        return records.contiguous()

    records = case(small, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prims_bank.dedup_main_records(small, records, bank_rows, bank, arenas)
    torch.cuda.current_stream().wait_stream(stream)
    captured = prims_bank.main_record_owners(arenas, device, small.shape[0])[0]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prims_bank.dedup_main_records(small, records, bank_rows, bank, arenas)

    prims_bank.dedup_main_records(large, case(large, 2), bank_rows, bank, arenas)
    assert prims_bank.main_record_owners(arenas, device, large.shape[0])[0].shape[0] >= 3000
    retired = arenas[(prims_bank._RETIRED_OWNERS_CACHE_KEY, device)]
    assert any(slots is captured for slots in retired)
    del captured, retired
    # Storage the captured slots released would be reused here; its slots win every claim.
    spoiler = torch.full(
        (small.shape[0],), torch.iinfo(torch.int64).max, device=device, dtype=torch.int64
    )
    for seed in (3, 4):
        records.copy_(case(small, seed))
        graph.replay()
        torch.cuda.synchronize()
        prims_bank.decode_main_records(small, records, plain, plain_arenas)
        owners = _dedup_reference(records.cpu(), small.shape[0]).to(device)
        torch.testing.assert_close(bank_rows, owners, atol=0, rtol=0)
        valid = (records >= 0).view(-1)
        read = bank[bank_rows.view(-1).long()]
        torch.testing.assert_close(read[valid], plain[valid], atol=0, rtol=0)
    del spoiler
    graph.reset()
    prims_bank.clear_retired_main_arenas(arenas)
    assert (prims_bank._RETIRED_OWNERS_CACHE_KEY, device) not in arenas
    # Subsequent eager-only owner growth must not re-populate retired owners.
    prims_bank.main_record_owners(arenas, device, 6000)
    assert (prims_bank._RETIRED_OWNERS_CACHE_KEY, device) not in arenas


@pytest.mark.parametrize("mapped", [False, True], ids=["physical", "paged"])
@torch.inference_mode()
def test_prims_ts_compaction_claims_dedup_owners(
    mapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compaction claims the owner slots the deduplicated selection bank decodes from.

    Claiming each kept MAIN row while compacting leaves the decode exactly the owners its
    own claim would: every selection reads its first selection's bank row, in eager calls,
    in CUDA Graph replays with other selections, and with the compaction on another stream.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_bank
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_records,
        dedup_main_records,
        main_record_owners,
        main_records_storage,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_metadata import (
        prepare_prims_ts_metadata,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import _PrimsTSMetadata

    def no_claim_kernel():
        raise AssertionError("the compaction claims the owner slots")

    monkeypatch.setattr(_prims_ts_bank, "_claim_kernel", no_claim_kernel)
    torch.manual_seed(4127)
    device = torch.device("cuda", torch.cuda.current_device())
    main = _pool("main", 288, 2000)
    rows, width, page = 24, 512, 64
    selection = torch.empty((rows, width), device=device, dtype=torch.int32)
    compact = _PrimsTSMetadata(
        torch.empty((rows, 128), device=device, dtype=torch.int32),
        torch.empty((rows,), device=device, dtype=torch.int32),
        torch.empty((rows, width), device=device, dtype=torch.int32),
        torch.empty((rows,), device=device, dtype=torch.int32),
    )
    pages = (main.shape[0] + page - 1) // page
    inputs = CSA2BackendForwardArgs(
        swa_pool=_pool("swa_fp8", 512, 300),
        swa_indices=torch.arange(128, device=device, dtype=torch.int32).repeat(rows, 1),
        main_pool=main,
        topk_indices=selection,
        # Every request's page table maps logical MAIN row i to pool row i.
        main_mapping=(
            torch.arange(pages, device=device, dtype=torch.int32).repeat(rows // 4, 1),
            page,
            main.shape[0],
            torch.arange(rows, device=device, dtype=torch.int32) // 4,
            torch.full((rows,), main.shape[0], device=device, dtype=torch.int32),
        )
        if mapped
        else None,
    )
    arenas, plain_arenas = {}, {}
    bank = main_records_storage(arenas, device, rows * width)
    plain = main_records_storage(plain_arenas, device, rows * width)
    bank_rows = torch.empty((rows, width), device=device, dtype=torch.int32)
    claims = main_record_owners(arenas, device, main.shape[0])

    def case(seed: int) -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(seed)
        # Four query rows per request draw from one shared set, as draft tokens do.
        shared = torch.randint(
            0, main.shape[0], (rows // 4, 700), device=device, generator=generator
        )
        pick = torch.randint(0, 700, (rows, width), device=device, generator=generator)
        records = shared[torch.arange(rows, device=device)[:, None] // 4, pick].to(torch.int32)
        # Invalid selections between valid ones, which the compaction drops.
        records[:, 5::31] = -1
        records[3, 7::13] = main.shape[0] + 9
        return records

    def check(source: torch.Tensor) -> None:
        kept = [[v for v in row if 0 <= v < main.shape[0]] for row in source.tolist()]
        expected = torch.tensor([row + [-1] * (width - len(row)) for row in kept], device=device)
        torch.testing.assert_close(compact.extra_indices, expected.int(), atol=0, rtol=0)
        assert compact.extra_lengths.tolist() == [len(row) for row in kept]
        records = compact.extra_indices
        decode_main_records(main, records, plain, plain_arenas)
        owners = _dedup_reference(records.cpu(), main.shape[0]).to(device)
        torch.testing.assert_close(bank_rows, owners, atol=0, rtol=0)
        valid = (records >= 0).view(-1)
        read = bank[bank_rows.view(-1).long()]
        torch.testing.assert_close(read[valid], plain[valid], atol=0, rtol=0)

    def forward() -> None:
        prepare_prims_ts_metadata(inputs, compact, claims=claims)
        dedup_main_records(main, compact.extra_indices, bank_rows, bank, arenas, claimed=True)

    for seed in (1, 2):
        selection.copy_(case(seed))
        forward()
        check(selection)
    # Compaction on a side stream that waits only for the selections.
    selection.copy_(case(3))
    ready, done = torch.cuda.Event(), torch.cuda.Event()
    ready.record()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        side.wait_event(ready)
        prepare_prims_ts_metadata(inputs, compact, claims=claims)
        done.record()
    done.wait()
    dedup_main_records(main, compact.extra_indices, bank_rows, bank, arenas, claimed=True)
    check(selection)
    # A captured call claims with the device epoch each replay advances.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for seed in (4, 5):
        selection.copy_(case(seed))
        graph.replay()
        torch.cuda.synchronize()
        check(selection)
    padded = _PrimsTSMetadata(
        compact.indices,
        compact.lengths,
        torch.empty((rows, width + 8), device=device, dtype=torch.int32)[:, :width],
        compact.extra_lengths,
    )
    with pytest.raises(ValueError, match="MAIN claims"):
        prepare_prims_ts_metadata(inputs, padded, claims=claims)


@torch.inference_mode()
def test_prims_ts_selection_bank_storage_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selection bank is sized once for its largest planned tile and never moves under it.

    An eager-only replacement drops the old storage instead of pinning it. A storage
    referenced during CUDA Graph capture is retired on growth and freed by
    ``clear_retired_main_arenas`` once graphs are cleared.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        _RETIRED_RECORDS_CACHE_KEY,
        clear_retired_main_arenas,
        main_bank_reserved_rows,
        main_record_owners_reserved_rows,
        main_records_rows_limit,
        main_records_storage,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import (
        workspace_reservation_bytes,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    arenas = {}
    small = main_records_storage(arenas, device, 7)
    assert small.shape == (7, 512)
    # Never smaller than the reserved context bank rows, whatever the requested capacity.
    retained = main_records_storage(arenas, device, 1).untyped_storage()
    assert retained.nbytes() == main_bank_reserved_rows() * 512
    # Use compact capacities just above the 64 MiB reserved floor (128k rows) for
    # the growth/retirement lifecycle check so peak test memory stays modest.
    reserved = main_bank_reserved_rows()
    # Eager-only growth drops the uncaptured old allocation rather than retiring it.
    large = main_records_storage(arenas, device, reserved + 1, capacity=reserved + 64)
    assert large.shape == (reserved + 1, 512) and large.data_ptr() != small.data_ptr()
    assert large.untyped_storage().nbytes() == (reserved + 64) * 512
    assert (_RETIRED_RECORDS_CACHE_KEY, device) not in arenas
    # Simulate CUDA Graph capture touching `large`, then grow past it: `large` must be retired.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert main_records_storage(arenas, device, 16).data_ptr() == large.data_ptr()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    larger = main_records_storage(arenas, device, reserved + 65, capacity=reserved + 128)
    assert larger.data_ptr() != large.data_ptr()
    retired = arenas.get((_RETIRED_RECORDS_CACHE_KEY, device), [])
    assert any(old.data_ptr() == large.data_ptr() for old in retired)
    clear_retired_main_arenas(arenas)
    assert (_RETIRED_RECORDS_CACHE_KEY, device) not in arenas
    # Smaller tiles then reuse the largest storage in place.
    assert main_records_storage(arenas, device, 16).data_ptr() == larger.data_ptr()
    del small, retained, large, larger, retired
    arenas.clear()
    with pytest.raises(ValueError, match="selection bank"):
        main_records_storage(arenas, device, main_records_rows_limit() + 1)
    base = workspace_reservation_bytes(device, 64, 640, 768)
    # The selection bank and its two INT32 index sets, plus its epoch and an INT64 owner
    # slot per MAIN pool row.
    selection_bank = 768 * 512 * 512 + 2 * 4 * 768 * 512
    assert workspace_reservation_bytes(device, 64, 640, 768, generation_queries=768) == (
        base + selection_bank + 8
    )
    assert workspace_reservation_bytes(
        device, 64, 640, 768, generation_queries=768, main_pool_rows=1000
    ) == (base + selection_bank + 8 * 1001)
    # A larger pool's owner slots beyond the reserved rows grow past the reservation.
    assert workspace_reservation_bytes(
        device, 64, 640, 768, generation_queries=768, main_pool_rows=1 << 40
    ) == (base + selection_bank + 8 * (main_record_owners_reserved_rows() + 1))
    assert workspace_reservation_bytes(device, 64, 128, 768, generation_queries=768) == (
        workspace_reservation_bytes(device, 64, 128, 768)
    )


@torch.inference_mode()
def test_prims_ts_main_bank_storage_grows_past_reservation() -> None:
    """A context bank of more rows than the reservation covers grows on demand, up to its limit."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        main_bank_marks,
        main_bank_reserved_rows,
        main_bank_rows_limit,
        main_bank_storage,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    reserved = main_bank_reserved_rows()
    assert reserved < main_bank_rows_limit()
    arenas = {}
    bank = main_bank_storage(arenas, device, reserved + 1)
    assert bank.shape == (reserved + 1, 512)
    # The next power of two of the rows.
    assert bank.untyped_storage().nbytes() == 2 * reserved * 512
    marks = main_bank_marks(arenas, device, reserved + 1)
    assert marks.shape == (reserved + 1,) and torch.count_nonzero(marks) == 0
    for retained in (main_bank_storage, main_bank_marks):
        with pytest.raises(ValueError, match="MAIN bank rows"):
            retained(arenas, device, main_bank_rows_limit() + 1)


@pytest.mark.parametrize("rows", [4, 192, 768])
@torch.inference_mode()
def test_prims_ts_selection_bank_attention_matches_packed(rows: int) -> None:
    """Gathering one decoded bank row per compacted selection reads what in-kernel decoding reads.

    With valid-prefix selections every row within a query's MAIN length is a pool record, so
    the bank row at ``r * width + c`` holds the operand the packed producer decodes for it.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_records,
        dedup_main_records,
        main_records_storage,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_packed import (
        PackedSparseMLA,
        _resolve_launch,
    )

    torch.manual_seed(5527)
    device = torch.device("cuda", torch.cuda.current_device())
    heads, swa_width, main_width = 64, 128, 149
    plans = {}
    for main_format in ("main", "main_fp8"):
        launch = _resolve_launch(
            device, rows, heads, swa_width, main_width, "swa_fp8", main_cache_format=main_format
        )
        packed = PackedSparseMLA(
            torch.empty(launch.workspace_bytes, device=device, dtype=torch.uint8)
        )
        packed.plan(
            device,
            rows,
            heads,
            max_topk=swa_width,
            max_extra_topk=main_width,
            has_sinks=True,
            swa_cache_format="swa_fp8",
            main_cache_format=main_format,
            # Valid-prefix NVFP4 plans of 64 heads take the native NVFP4 kernel
            # (test_prims_ts_nvfp4_main_matches_packed_producer); without the promise
            # the producer decodes the MAIN records.
            valid_prefix=main_format == "main_fp8",
        )
        plans[main_format] = packed
    q = (torch.randn((rows, 1, heads, 512), device=device) * 0.125).bfloat16()
    swa, main = _pool("swa_fp8", 512, 300), _pool("main", 288, 4096)
    main_scales = torch.tensor(
        [16, 160, 48, 184, 64, 200, 80, 208], device=device, dtype=torch.uint8
    )
    main[:, 256:] = main_scales[torch.arange(32, device=device) % main_scales.numel()]
    query_row = torch.arange(rows, device=device, dtype=torch.int32)[:, None]
    si = (torch.arange(swa_width, device=device, dtype=torch.int32)[None, :] + query_row * 3) % 300
    sl = torch.full((rows,), swa_width, device=device, dtype=torch.int32)
    sl[1::4] = 17
    # Rows of a request draw from a shared set of 260 records, as its draft tokens do.
    group = torch.arange(rows, device=device)[:, None] // 6
    shared = torch.randint(0, main.shape[0], ((rows + 5) // 6, 260), device=device)
    pick = torch.randint(0, 260, (rows, main_width), device=device)
    mi = shared[group, pick].to(torch.int32)
    ml = torch.full((rows,), main_width, device=device, dtype=torch.int32)
    ml[1::3], ml[2::7] = 77, 0
    # Selections past a query's length are not read; poison them in the record table.
    mi[torch.arange(main_width, device=device)[None, :] >= ml[:, None]] = -1
    arenas, dedup_arenas = {}, {}
    bank = main_records_storage(arenas, device, rows * main_width)
    decode_main_records(main, mi, bank, arenas)
    flat = torch.arange(rows * main_width, device=device, dtype=torch.int32).view(rows, main_width)
    # The deduplicated bank decodes each selected row once; selections read their owner's row.
    dedup_bank = main_records_storage(dedup_arenas, device, rows * main_width)
    owners = torch.empty_like(mi)
    dedup_main_records(main, mi, owners, dedup_bank, dedup_arenas)
    sinks = torch.linspace(-1, 1, heads, device=device)
    outputs, lses = {}, {}
    for name, main_format, source, indices in (
        ("main", "main", main, mi),
        ("main_fp8", "main_fp8", bank, flat),
        ("dedup", "main_fp8", dedup_bank, owners),
    ):
        outputs[name] = torch.full_like(q, torch.nan)
        plans[main_format].run(
            q,
            swa,
            si,
            sl,
            extra_kv_cache=source,
            extra_sparse_indices=indices,
            extra_sparse_lens=ml,
            softmax_scale=512**-0.5,
            output_scale=0.75,
            sinks=sinks,
            out=outputs[name],
        )
        lses[name] = plans[main_format]._state.buffers["lse"].clone()
    assert torch.isfinite(outputs["main"]).all()
    for name in ("main_fp8", "dedup"):
        torch.testing.assert_close(outputs[name], outputs["main"], atol=0, rtol=0)
        torch.testing.assert_close(lses[name], lses["main"], atol=0, rtol=0)


@pytest.mark.parametrize("exponent", [0, -3, 2])
@torch.inference_mode()
def test_prims_ts_main_records_decode_into_swa_fp8_domain(exponent: int) -> None:
    """Selection-bank rows decode MAIN records to E4M3(x / 2**e), the domain of swa_fp8 rows
    stored at that scale, rounding exactly as the reference conversion does."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        decode_main_records,
        main_records_storage,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    main = _pool("main", 288, 300)
    generator = torch.Generator(device=device).manual_seed(1909)
    records = torch.randint(0, 300, (8, 64), device=device, generator=generator, dtype=torch.int32)
    records[:, -5:] = -1
    arenas = {}
    bank = main_records_storage(arenas, device, records.numel())
    decode_main_records(main, records, bank, arenas, scale_exponent=exponent)
    valid = (records >= 0).view(-1)
    values = unpack_rows(main[records.view(-1)[valid].long()], 512, "main", torch.float32)
    expected = pack_rows(values, "swa_fp8", scale_exponent=exponent)
    torch.testing.assert_close(bank[valid], expected, rtol=0, atol=0)


@pytest.mark.parametrize("path", ["gather", "producer"])
@pytest.mark.parametrize("has_main", [True, False])
@torch.inference_mode()
def test_prims_ts_swa_fp8_storage_scale_folds_into_the_scales(
    path: Literal["gather", "producer"],
    has_main: bool,
    swa_fp8_storage_exponent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """swa_fp8 rows stored at 2**e attend as unit-scale rows of the same bytes with Q.K and
    the output scaled by 2**e, bit for bit: the gather and producer kernels fold the storage
    scale into both, and MAIN bank rows are decoded into the same domain."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    if path == "gather":
        _force_gather(packed, monkeypatch)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rows = 32 if has_main else sm_count + 1
    case = _gather_case(
        rows, 64, has_main, True, _pool("swa_fp8", 512, 300), _pool("main_fp8", 512, 200)
    )
    rows, _, heads, _ = case["q"].shape
    device = case["q"].device
    max_extra_topk = case["extra_sparse_indices"].shape[1] if has_main else 0
    inputs = {key: value for key, value in case.items() if key != "q"}

    def run(exponent: int, softmax_scale: float, output_scale: float) -> tuple:
        swa_fp8_storage_exponent(exponent)
        size = packed.get_packed_sparse_mla_workspace_size(
            device, rows, heads, max_topk=128, max_extra_topk=max_extra_topk
        )
        wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
        wrapper.plan(
            device,
            rows,
            heads,
            max_topk=128,
            max_extra_topk=max_extra_topk,
            has_sinks=True,
            swa_cache_format="swa_fp8",
            main_cache_format="main_fp8" if has_main else "main",
            valid_prefix=path == "gather",
        )
        state = wrapper._state
        assert state is not None
        assert (state.gather is not None) == (path == "gather")
        split_kv = state.gather.split_kv if state.gather is not None else state.split_kv
        assert (split_kv > 1) == has_main
        assert state.swa_scale == 2.0**exponent
        out = torch.full_like(case["q"], torch.nan)
        wrapper.run(
            case["q"],
            **inputs,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            out=out,
            validate=True,
        )
        if path == "gather":
            assert not wrapper._packed
        return out, wrapper._state.buffers["lse"].clone()

    base = 512**-0.5
    scaled, scaled_lse = run(2, base, 1.0)
    unit, unit_lse = run(0, 4 * base, 4.0)
    assert torch.isfinite(scaled).all()
    torch.testing.assert_close(scaled, unit, atol=0, rtol=0)
    torch.testing.assert_close(scaled_lse, unit_lse, atol=0, rtol=0)


@pytest.mark.parametrize("path", ["gather", "producer", "nvfp4"])
@torch.inference_mode()
def test_prims_ts_q_scale_folds_into_the_softmax_scale(
    path: Literal["gather", "producer", "nvfp4"],
    q_fp8_exponent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E4M3 Q at a Q scale of 2**e attends as unit-scale Q of the same bytes with Q.K scaled
    by 2**e, bit for bit, on every PrimTS kernel: the plan folds the Q scale into Q.K."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    if path == "gather":
        _force_gather(packed, monkeypatch)
    nvfp4 = path == "nvfp4"
    rows = 140 if nvfp4 else 32
    main = _pool("main", 288, 200) if nvfp4 else _pool("main_fp8", 512, 200)
    case = _gather_case(rows, 64, True, True, _pool("swa_fp8", 512, 300), main)
    _, _, heads, _ = case["q"].shape
    device = case["q"].device
    q8 = case["q"].float().clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
    inputs = {key: value for key, value in case.items() if key != "q"}
    max_extra_topk = case["extra_sparse_indices"].shape[1]

    def run(exponent: int, softmax_scale: float) -> tuple:
        q_fp8_exponent(exponent)
        size = packed.get_packed_sparse_mla_workspace_size(
            device, rows, heads, max_topk=128, max_extra_topk=max_extra_topk
        )
        wrapper = packed.PackedSparseMLA(torch.empty(size, device=device, dtype=torch.uint8))
        wrapper.plan(
            device,
            rows,
            heads,
            max_topk=128,
            max_extra_topk=max_extra_topk,
            has_sinks=True,
            swa_cache_format="swa_fp8",
            main_cache_format="main" if nvfp4 else "main_fp8",
            valid_prefix=path != "producer",
        )
        assert (wrapper._state.gather is not None) == (path == "gather")
        assert (wrapper._state.nvfp4 is not None) == nvfp4
        assert wrapper._state.q_scale == 2.0**exponent
        out = torch.full_like(case["q"], torch.nan)
        wrapper.run(q8, **inputs, softmax_scale=softmax_scale, out=out, validate=True)
        return out, wrapper._state.buffers["lse"].clone()

    base = 512**-0.5
    scaled, scaled_lse = run(2, base)
    unit, unit_lse = run(0, 4 * base)
    assert torch.isfinite(scaled).all()
    torch.testing.assert_close(scaled, unit, atol=0, rtol=0)
    torch.testing.assert_close(scaled_lse, unit_lse, atol=0, rtol=0)


_PRECOMPILE_POOL_SCRIPT = """
import importlib.util
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace


def _init_pool_worker(worker_path: str, search_path: list[str]) -> None:
    spec = importlib.util.spec_from_file_location("_prims_ts_worker_init", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._init_worker(search_path)


def _compile_task(task: dict) -> None:
    import torch

    device = torch.device("cuda", task["device_index"])
    torch.cuda.set_device(device)
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    kind = task["kind"]
    prev_pdl = os.environ.get("TRTLLM_ENABLE_PDL")
    orig_packed = packed._select_packed_profile
    orig_gather = packed._select_gather_profile
    try:
        if task.get("pdl") is not None:
            os.environ["TRTLLM_ENABLE_PDL"] = task["pdl"]
        if task.get("plain"):
            packed._select_packed_profile = lambda r, h, c, sm, _orig=orig_packed: replace(
                _orig(r, h, c, sm),
                scheduler="nonpersistent",
                uniform_offset_cache=False,
                paired_correction=False,
            )
        elif task.get("gather_overrides") is not None:
            overrides = task["gather_overrides"]
            packed._select_gather_profile = (
                lambda r, h, c, sm, _ov=overrides, _orig=orig_packed: replace(
                    _orig(r, h, c, sm), **_ov
                )
            )

        launch = packed._resolve_launch(
            device,
            task["rows"],
            task["heads"],
            task["max_topk"],
            task["max_extra_topk"],
            swa_cache_format=task["swa_cache_format"],
            aligned_strides=task.get("aligned_strides", True),
            main_cache_format=task["main_cache_format"],
            valid_prefix=task.get("valid_prefix", False),
            output_groups=task.get("output_groups"),
        )
        if kind == "packed":
            spec = packed._compile_spec(
                launch,
                task["heads"],
                task["max_topk"],
                task["max_extra_topk"],
                task["has_sinks"],
                task["swa_cache_format"],
                task["main_cache_format"],
            )
            if not packed._kernel_cached(spec):
                packed._compile_packed(spec)
        elif kind == "gather":
            if launch.gather is not None and not packed._kernel_cached(launch.gather.spec):
                packed._get_compiled_mla_decode(launch.gather.spec)
        elif kind == "nvfp4":
            if launch.nvfp4 is not None and not packed._kernel_cached(launch.nvfp4.spec):
                packed._get_compiled_mla_decode(launch.nvfp4.spec)
        elif kind == "native_mla":
            from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode as native
            from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
                sparse_plan as native_sparse_plan,
            )

            orig_select = native_sparse_plan.select_sparse_mla_profile
            try:
                native_sparse_plan.select_sparse_mla_profile = lambda **_: launch.profile
                baseline = native.BatchSparseMLADecodePagedTSWrapper()
                baseline.plan(
                    device,
                    task["rows"],
                    task["heads"],
                    max_topk=task["max_topk"],
                    max_extra_topk=task["max_extra_topk"],
                    q_dtype=torch.float8_e4m3fn,
                    use_attention_sinks=True,
                    return_lse=True,
                )
            finally:
                native_sparse_plan.select_sparse_mla_profile = orig_select
    finally:
        packed._select_packed_profile = orig_packed
        packed._select_gather_profile = orig_gather
        if prev_pdl is None:
            os.environ.pop("TRTLLM_ENABLE_PDL", None)
        else:
            os.environ["TRTLLM_ENABLE_PDL"] = prev_pdl


def _watch_parent(parent_pid: int) -> None:
    while os.getppid() == parent_pid:
        time.sleep(1)
    os.killpg(os.getpid(), signal.SIGKILL)


if __name__ == "__main__":
    request = json.load(sys.stdin)
    threading.Thread(target=_watch_parent, args=(request["parent_pid"],), daemon=True).start()
    with ProcessPoolExecutor(
        max_workers=int(sys.argv[1]),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_pool_worker,
        initargs=(request["worker_path"], request["sys_path"]),
    ) as pool:
        list(pool.map(_compile_task, request["tasks"]))
"""


def _collect_uncached_precompile_tasks(
    device: torch.device, sm_count: int, selected: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode as native
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        sparse_plan as native_sparse_plan,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed as packed

    candidates: list[dict[str, Any]] = []

    def add(
        kind: str,
        rows: int,
        heads: int = 64,
        *,
        max_topk: int = 128,
        max_extra_topk: int = 149,
        has_sinks: bool = True,
        swa_cache_format: str = "swa_fp8",
        main_cache_format: str = "main",
        valid_prefix: bool = False,
        aligned_strides: bool = True,
        output_groups: int | None = None,
        gather_overrides: dict[str, Any] | None = None,
        plain: bool = False,
        pdl: str | None = None,
    ) -> None:
        candidates.append(
            dict(
                kind=kind,
                device_index=device.index,
                rows=rows,
                heads=heads,
                max_topk=max_topk,
                max_extra_topk=max_extra_topk,
                has_sinks=has_sinks,
                swa_cache_format=swa_cache_format,
                main_cache_format=main_cache_format,
                valid_prefix=valid_prefix,
                aligned_strides=aligned_strides,
                output_groups=output_groups,
                gather_overrides=gather_overrides,
                plain=plain,
                pdl=pdl,
            )
        )

    attn_band_rows = {"split": 4, "vsplit2": sm_count // 8, "unsplit": sm_count + 1}
    for params in selected.get("test_prims_ts_fp8_attention_matches_native", ()):
        rows = attn_band_rows[params["query_band"]]
        heads = int(params["heads"])
        aligned = int(params["swa_stride"]) % 16 == 0 and int(params["main_stride"]) % 16 == 0
        swa_fmt = str(params["swa_cache_format"])
        add(
            "packed",
            rows,
            heads,
            max_topk=137,
            swa_cache_format=swa_fmt,
            aligned_strides=True,
        )
        if not aligned:
            add(
                "packed",
                rows,
                heads,
                max_topk=137,
                swa_cache_format=swa_fmt,
                aligned_strides=False,
            )
        add("native_mla", rows, heads, max_topk=137, swa_cache_format=swa_fmt)

    main_bank_rows = {"split": 4, "unsplit": sm_count + 1}
    for params in selected.get("test_prims_ts_main_bank_attention_matches_packed", ()):
        rows = main_bank_rows[params["query_band"]]
        for main_fmt in ("main", "main_fp8"):
            add("packed", rows, main_cache_format=main_fmt)

    schedule_rows = {
        "vsplit": 4,
        "split": sm_count // 2,
        "one_wave": sm_count,
        "persistent": sm_count + 1,
        "waves": 2 * sm_count + 3,
    }
    for params in selected.get("test_prims_ts_packed_schedule_matches_plain_keep_ab", ()):
        rows = schedule_rows[params["band"]]
        add("packed", rows)
        add("packed", rows, plain=True)

    gather_rows = {"vsplit": 4, "split": 32, "one_wave": sm_count, "persistent": sm_count + 1}
    for params in selected.get("test_prims_ts_gather_matches_packed_producer", ()):
        rows = gather_rows[params["band"]]
        has_main = bool(params["has_main"])
        has_sinks = bool(params["has_sinks"])
        extra = 149 if has_main else 0
        main_fmt = "main_fp8" if has_main else "main"
        add(
            "gather",
            rows,
            max_extra_topk=extra,
            has_sinks=has_sinks,
            main_cache_format=main_fmt,
            valid_prefix=True,
            gather_overrides={},
        )
        add(
            "packed",
            rows,
            max_extra_topk=extra,
            has_sinks=has_sinks,
            main_cache_format=main_fmt,
        )

    ws_gather_rows = {
        "one_wave": sm_count,
        "persistent": sm_count + 1,
        "multi_tile": 4 * sm_count + 3,
    }
    for params in selected.get("test_prims_ts_gather_ws_matches_packed_producer", ()):
        rows = ws_gather_rows[params["band"]]
        has_main = bool(params["has_main"])
        has_sinks = bool(params["has_sinks"])
        extra = 149 if has_main else 0
        main_fmt = "main_fp8" if has_main else "main"
        overrides = {**_WS_GATHER, **(_WS_MULTI_TILE if has_main else {})}
        add(
            "gather",
            rows,
            max_extra_topk=extra,
            has_sinks=has_sinks,
            main_cache_format=main_fmt,
            valid_prefix=True,
            gather_overrides=overrides,
        )
        add(
            "packed",
            rows,
            max_extra_topk=extra,
            has_sinks=has_sinks,
            main_cache_format=main_fmt,
        )

    for params in selected.get("test_prims_ts_gather_plan_reads_padded_pools_with_producer", ()):
        aligned = int(params["swa_stride"]) % 16 == 0 and int(params["main_stride"]) % 16 == 0
        add("packed", 4, main_cache_format="main_fp8", aligned_strides=aligned)

    mxfp8_rows = {"one_wave": 140, "persistent": 2 * sm_count + 37, "aligned": 384}
    for params in selected.get("test_prims_ts_mxfp8_output_matches_inverse_rope_mxfp8", ()):
        engine = str(params["engine"])
        rows = mxfp8_rows[params["band"]]
        heads = int(params["heads"])
        groups = int(params["groups"])
        overrides = (
            {**_WS_GATHER, **_WS_MULTI_TILE}
            if engine == "ws_gather"
            else ({} if engine == "gather" else None)
        )
        kind = "packed" if engine == "producer" else "gather"
        for out_groups in (None, groups):
            add(
                kind,
                rows,
                heads,
                main_cache_format="main_fp8",
                valid_prefix=engine != "producer",
                output_groups=out_groups,
                gather_overrides=overrides,
            )

    nvfp4_rows = {
        "small": 8,
        "one_wave": 140,
        "persistent": sm_count + 1,
        "multi_tile": 4 * sm_count + 3,
    }
    for params in selected.get("test_prims_ts_nvfp4_main_matches_packed_producer", ()):
        rows = nvfp4_rows[params["band"]]
        has_sinks = bool(params["has_sinks"])
        add("packed", max(rows, 140), has_sinks=has_sinks)
        add("nvfp4", rows, has_sinks=has_sinks, valid_prefix=True)

    nvfp4_mxfp8_rows = {"one_wave": 140, "persistent": 2 * sm_count + 37}
    for params in selected.get(
        "test_prims_ts_nvfp4_main_mxfp8_output_matches_inverse_rope_mxfp8", ()
    ):
        rows = nvfp4_mxfp8_rows[params["band"]]
        add("nvfp4", rows, valid_prefix=True)
        add("nvfp4", rows, valid_prefix=True, output_groups=8)

    for params in selected.get("test_prims_ts_dependent_launch_reads_after_preceding_writer", ()):
        route = str(params["route"])
        rows = sm_count + 1
        for pdl in ("0", "1"):
            if route == "nvfp4":
                add("nvfp4", rows, valid_prefix=True, pdl=pdl)
            elif route == "gather":
                add("gather", rows, main_cache_format="main_fp8", valid_prefix=True, pdl=pdl)
            elif route == "packed":
                add("packed", rows, swa_cache_format="swa", pdl=pdl)

    for params in selected.get("test_prims_ts_swa_fp8_storage_scale_folds_into_the_scales", ()):
        path = str(params["path"])
        has_main = bool(params["has_main"])
        rows = 32 if has_main else sm_count + 1
        extra = 149 if has_main else 0
        main_fmt = "main_fp8" if has_main else "main"
        if path == "gather":
            add(
                "gather",
                rows,
                max_extra_topk=extra,
                main_cache_format=main_fmt,
                valid_prefix=True,
                gather_overrides={},
            )
        else:
            add("packed", rows, max_extra_topk=extra, main_cache_format=main_fmt)

    for params in selected.get("test_prims_ts_q_scale_folds_into_the_softmax_scale", ()):
        path = str(params["path"])
        if path == "gather":
            add("gather", 32, main_cache_format="main_fp8", valid_prefix=True, gather_overrides={})
        elif path == "producer":
            add("packed", 32, main_cache_format="main_fp8")
        elif path == "nvfp4":
            add("nvfp4", 140, valid_prefix=True)

    tasks: list[dict[str, Any]] = []
    seen_specs: set[Any] = set()
    orig_packed = packed._select_packed_profile
    orig_gather = packed._select_gather_profile
    orig_native = native_sparse_plan.select_sparse_mla_profile
    prev_pdl = os.environ.get("TRTLLM_ENABLE_PDL")
    try:
        for task in candidates:
            if task["pdl"] is not None:
                os.environ["TRTLLM_ENABLE_PDL"] = task["pdl"]
            elif prev_pdl is None:
                os.environ.pop("TRTLLM_ENABLE_PDL", None)
            else:
                os.environ["TRTLLM_ENABLE_PDL"] = prev_pdl

            packed._select_packed_profile = orig_packed
            packed._select_gather_profile = orig_gather
            if task["plain"]:
                packed._select_packed_profile = lambda r, h, c, sm, _orig=orig_packed: replace(
                    _orig(r, h, c, sm),
                    scheduler="nonpersistent",
                    uniform_offset_cache=False,
                    paired_correction=False,
                )
            elif task["gather_overrides"] is not None:
                overrides = task["gather_overrides"]
                packed._select_gather_profile = (
                    lambda r, h, c, sm, _ov=overrides, _orig=orig_packed: replace(
                        _orig(r, h, c, sm), **_ov
                    )
                )

            launch = packed._resolve_launch(
                device,
                task["rows"],
                task["heads"],
                task["max_topk"],
                task["max_extra_topk"],
                swa_cache_format=task["swa_cache_format"],
                aligned_strides=task["aligned_strides"],
                main_cache_format=task["main_cache_format"],
                valid_prefix=task["valid_prefix"],
                output_groups=task["output_groups"],
            )
            kind = task["kind"]
            if kind == "packed":
                spec = packed._compile_spec(
                    launch,
                    task["heads"],
                    task["max_topk"],
                    task["max_extra_topk"],
                    task["has_sinks"],
                    task["swa_cache_format"],
                    task["main_cache_format"],
                )
                if spec not in seen_specs and not packed._kernel_cached(spec):
                    seen_specs.add(spec)
                    tasks.append(task)
            elif kind == "gather":
                if (
                    launch.gather is not None
                    and launch.gather.spec not in seen_specs
                    and not packed._kernel_cached(launch.gather.spec)
                ):
                    seen_specs.add(launch.gather.spec)
                    tasks.append(task)
            elif kind == "nvfp4":
                if (
                    launch.nvfp4 is not None
                    and launch.nvfp4.spec not in seen_specs
                    and not packed._kernel_cached(launch.nvfp4.spec)
                ):
                    seen_specs.add(launch.nvfp4.spec)
                    tasks.append(task)
            elif kind == "native_mla":
                native_sparse_plan.select_sparse_mla_profile = lambda **_: launch.profile
                baseline = native.BatchSparseMLADecodePagedTSWrapper()
                baseline.plan(
                    device,
                    task["rows"],
                    task["heads"],
                    max_topk=task["max_topk"],
                    max_extra_topk=task["max_extra_topk"],
                    q_dtype=torch.float8_e4m3fn,
                    use_attention_sinks=True,
                    return_lse=True,
                    compile=False,
                )
                spec = baseline.state["compile_spec"]
                if spec not in seen_specs and not baseline.is_kernel_cached():
                    seen_specs.add(spec)
                    tasks.append(task)
    finally:
        packed._select_packed_profile = orig_packed
        packed._select_gather_profile = orig_gather
        native_sparse_plan.select_sparse_mla_profile = orig_native
        if prev_pdl is None:
            os.environ.pop("TRTLLM_ENABLE_PDL", None)
        else:
            os.environ["TRTLLM_ENABLE_PDL"] = prev_pdl
    return tasks


@pytest.fixture(scope="module", autouse=True)
def _precompile_prims_ts_kernels(request: pytest.FixtureRequest) -> None:
    """Precompile uncached PrimTS kernels for the selected tests in parallel subprocesses."""
    if (
        os.environ.get("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "0") == "1"
        or os.environ.get("FLASHINFER_DISABLE_JIT")
        or os.environ.get("PYTEST_XDIST_WORKER")
    ):
        return
    selected = _selected_module_params(request)
    if not selected:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    tasks = _collect_uncached_precompile_tasks(device, sm_count, selected)
    if len(tasks) < 2:
        return

    avail = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    raw = os.environ.get("TLLM_PRIMTS_WARM_WORKERS")
    if raw is not None:
        try:
            workers = int(raw)
        except ValueError:
            workers = max(1, min(12, avail // 2))
    else:
        workers = max(1, min(12, avail // 2))
    workers = min(workers, len(tasks))
    if workers < 2:
        return

    from tensorrt_llm._torch.attention.backends.fmha import _prims_ts_worker, prims_ts_precompile
    from tensorrt_llm.executor.mpi_session import split_mpi_env
    from tensorrt_llm.llmapi._llmapi_process_guard import _cleanup_group

    env, _ = split_mpi_env()
    with (
        tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".py") as script,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as req,
        tempfile.TemporaryFile() as log,
    ):
        script.write(_PRECOMPILE_POOL_SCRIPT)
        script.flush()
        json.dump(
            {
                "parent_pid": os.getpid(),
                "worker_path": _prims_ts_worker.__file__,
                "sys_path": sys.path,
                "tasks": tasks,
            },
            req,
        )
        req.seek(0)
        with subprocess.Popen(  # nosec B603 - fixed interpreter and generated worker script
            [sys.executable, script.name, str(workers)],
            env=env,
            stdin=req,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc:
            try:
                rc = prims_ts_precompile._wait_for_pool(proc, 900.0)
                if rc:
                    tail = prims_ts_precompile._output_tail(log).decode(errors="replace")
                    raise RuntimeError(f"PrimTS test precompile pool exited with {rc}:\n{tail}")
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                _cleanup_group(proc.pid, grace=1, signum=signal.SIGTERM)
                warnings.warn(
                    f"PrimTS test precompile pool failed; falling back to local compilation: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except BaseException:
                _cleanup_group(proc.pid, grace=1, signum=signal.SIGTERM)
                raise
