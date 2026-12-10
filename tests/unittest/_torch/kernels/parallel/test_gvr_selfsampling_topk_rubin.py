# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin GVR dispatch, allocation ownership and graph-replay regression tests."""

from __future__ import annotations

import runpy
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from math import gcd, lcm
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

try:
    from cuda.bindings import driver as cuda
except ImportError:
    cuda = None

from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling_host as gvr
from tensorrt_llm._torch.kernels.rubin.top_k import gvr_topk_locality_policy as policy
from tensorrt_llm._torch.kernels.rubin.top_k import gvr_topk_rubin_dispatch as dispatch

if cuda is not None:
    from tensorrt_llm._torch.kernels.rubin.top_k import gvr_topk_locality as locality
else:
    locality = None

_rubin_gpu = pytest.mark.usefixtures("rubin_gpu")

_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.fixture
def rubin_gpu() -> None:
    pytest.importorskip("cuda.bindings.driver")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Rubin kernel tests require an SM107 GPU")
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("cutlass.utils.rubin_helpers")


@pytest.fixture
def locality_api():
    """Only locality tests require CUDA Python; pure routing tests stay available."""
    pytest.importorskip("cuda.bindings.driver")
    return locality


def _checked(result: tuple) -> object:
    assert result[0] == cuda.CUresult.CUDA_SUCCESS, result[0]
    return result[1] if len(result) == 2 else result[1:]


def _cleanup_mappings(device: int, mapped: list[tuple[int, int]], base: int, size: int) -> None:
    error = None
    try:
        torch.cuda.synchronize(device)
    except RuntimeError as exc:
        error = exc
    for pointer, span in mapped:
        try:
            _checked(cuda.cuMemUnmap(pointer, span))
        except AssertionError as exc:
            error = error or exc
    try:
        _checked(cuda.cuMemAddressFree(base, size))
    except AssertionError as exc:
        error = error or exc
    if error is not None:
        raise error


@pytest.fixture
def domain_executor(locality_api) -> Iterator[locality.LocalityDomainExecutor]:
    attribute = getattr(cuda.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT", None)
    location = getattr(cuda.CUmemLocationType, "CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN", None)
    if attribute is None or location is None or not hasattr(cuda, "cuDevSmResourceSplit"):
        pytest.skip("CUDA bindings do not provide locality-domain APIs")
    result = cuda.cuDeviceGetAttribute(attribute, torch.cuda.current_device())
    if result[0] == cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED:
        pytest.skip("Locality domains are not supported by the driver")
    if int(_checked(result)) < 2:
        pytest.skip("Cross-domain row ownership requires at least two domains")
    with locality.LocalityDomainExecutor(torch.cuda.current_device(), backfill=False) as executor:
        yield executor


class _ByteView:
    def __init__(self, pointer: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (pointer, False),
            "version": 3,
        }


@contextmanager
def _localized_rows(
    rows: int, n: int, dtype: torch.dtype, executor: locality.LocalityDomainExecutor
) -> Iterator[tuple[torch.Tensor, tuple[int, ...] | None]]:
    """Map contiguous row extents to queried domains without copying their allocation."""
    device = executor.device
    weights = [d.sm_count for d in executor.domains]
    total = sum(weights)
    counts = [rows * w // total for w in weights]
    order = sorted(range(len(weights)), key=lambda i: (rows * weights[i] % total, -i), reverse=True)
    for i in order[: rows - sum(counts)]:
        counts[i] += 1
    properties = []
    alignment = 1
    allocation_alignment = 1
    for domain, count in enumerate(counts):
        prop = cuda.CUmemAllocationProp()
        prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        prop.location.localized.deviceId = device
        prop.location.localized.localityDomainId = domain
        properties.append(prop)
        unit = int(
            _checked(
                cuda.cuMemGetAllocationGranularity(
                    prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
                )
            )
        )
        allocation_alignment = lcm(allocation_alignment, unit)
        if count:
            alignment = lcm(alignment, unit // gcd(unit, count))
    element_size = torch.empty((), dtype=dtype).element_size()
    stride_bytes = (n * element_size + alignment - 1) // alignment * alignment
    size = rows * stride_bytes
    base = int(_checked(cuda.cuMemAddressReserve(size, allocation_alignment, 0, 0)))
    mapped = []
    try:
        offset = 0
        for count, prop in zip(counts, properties):
            if not count:
                continue
            span = count * stride_bytes
            handle = _checked(cuda.cuMemCreate(span, prop, 0))
            try:
                _checked(cuda.cuMemMap(base + offset, span, 0, handle, 0))
                mapped.append((base + offset, span))
            finally:
                _checked(cuda.cuMemRelease(handle))
            access = cuda.CUmemAccessDesc()
            access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            access.location.id = device
            access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _checked(cuda.cuMemSetAccess(base + offset, span, [access], 1))
            offset += span
        owner = _ByteView(base, size)
        storage = torch.as_tensor(owner, device=f"cuda:{device}")
        assert storage.data_ptr() == base
        x = storage.view(dtype).reshape(rows, stride_bytes // element_size)
        try:
            result = cuda.cuPointerGetAttribute(
                cuda.CUpointer_attribute.CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, base
            )
        except (TypeError, RuntimeError):
            expected = None
        else:
            assert int(_checked(result)) == next(i for i, count in enumerate(counts) if count)
            expected = tuple(counts)
        assert locality._allocation_rows(x, device) == expected
        yield x, expected
    finally:
        error = sys.exc_info()[1]
        try:
            _cleanup_mappings(device, mapped, base, size)
        except (RuntimeError, AssertionError) as cleanup_error:
            if error is not None:
                raise error from cleanup_error
            raise


def _fill(x: torch.Tensor, n: int) -> None:
    generator = torch.Generator(device=x.device).manual_seed(n + x.shape[0])
    x.uniform_(-30, 30, generator=generator)
    x[:, n:] = float("inf")


def _check_exact(x: torch.Tensor, out: torch.Tensor, lengths: list[int]) -> None:
    k = out.shape[1]
    for row, n in enumerate(lengths):
        idx = out[row].long()
        if n <= k:
            assert torch.equal(idx[:n], torch.arange(n, device=x.device))
            assert bool((idx[n:] == -1).all())
        else:
            assert bool(((idx >= 0) & (idx < n)).all())
            ordered = idx.sort().values
            assert not bool((ordered[1:] == ordered[:-1]).any())
            got = x[row].gather(0, idx).sort().values
            want = torch.topk(x[row, :n], k).values.sort().values
            assert torch.equal(got, want), f"row {row}: incorrect top-k value multiset"


def _check_replay(
    call: Callable[[], None],
    x: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
    n: int,
    cr: int = 1,
    *,
    replay_lengths: list[int] | None = None,
    next_n: int = 1,
) -> None:
    def row_lengths(request_lengths):
        return [
            max(0, (length - next_n + token + 1) // cr)
            for length in request_lengths
            for token in range(next_n)
        ]

    original = x.clone()
    call()
    torch.cuda.synchronize()
    _check_exact(x, out, row_lengths([n * cr] * len(lengths)))
    assert torch.equal(x, original)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            call()
        # Replay once with the prepared envelope, then with changed scores and lengths.
        for step in range(2):
            request_lengths = [n] * len(lengths)
            if step == 1:
                request_lengths = (
                    replay_lengths
                    if replay_lengths is not None
                    else [
                        (0, out.shape[1] - 3, out.shape[1] + 3, n - 11)[r % 4]
                        for r in range(len(lengths))
                    ]
                )
            totals = [v * cr for v in request_lengths]
            lengths.copy_(torch.tensor(totals, dtype=torch.int32, device=x.device))
            valid = row_lengths(totals)
            x.copy_(original if step == 0 else -original)
            for row, count in enumerate(valid):
                x[row, count:] = float("inf")
            before = x.clone()
            out.fill_(-777)
            graph.replay()
            torch.cuda.synchronize()
            _check_exact(x, out, valid)
            assert torch.equal(x, before)
    finally:
        graph.reset()


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("k,rows,n", [(512, 4, 262127), (1024, 16, 65539), (2048, 1, 131075)])
@_rubin_gpu
def test_rubin_gvr_graph_exactness(dtype: torch.dtype, k: int, rows: int, n: int) -> None:
    """Native dtype dispatch must cover odd tails and changing device KV lengths."""
    cr = 1 if k == 2048 else 4
    x = torch.empty((rows, (n + 7) // 8 * 8), dtype=dtype, device="cuda")
    if dtype == torch.float32 and k == 512:
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        plan = gvr._route_fp32_varlen(rows, n, x.shape[1], k, sms, 107)
        assert plan["kernel"] == "main" and plan["rt"]["R"] > 1
        assert plan["_rubin_runtime"] == {"amin_num": 4}
    _fill(x, n)
    lengths = torch.full((rows,), n * cr, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    _check_replay(
        lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n * cr, compress_ratio=cr),
        x,
        lengths,
        out,
        n,
        cr,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("aliased_input", ["kv_lens", "logits"])
@_rubin_gpu
def test_rubin_gvr_prepared_rejects_output_storage_alias(dtype, aliased_input):
    x = torch.empty((1, 1024), dtype=dtype, device="cuda")
    out = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    lengths = torch.full((1,), 1024, dtype=torch.int32, device="cuda")
    if aliased_input == "kv_lens":
        lengths = out.view(-1)[:1].fill_(1024)
    else:
        out = x.view(torch.int32)[:, -512:]
    with pytest.raises(ValueError, match="share storage|overlap"):
        locality.PreparedRowTopK(x, lengths, out, max_seq_len=1024)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("entry", ["decode", "prefill", "prepared"])
@_rubin_gpu
def test_rubin_gvr_imported_output_overlaps_lengths(dtype: torch.dtype, entry: str) -> None:
    """DLPack offsets must not hide overlap with request metadata."""
    x = torch.empty((1, 1024), dtype=dtype, device="cuda")
    owner = torch.full((520,), 1024, dtype=torch.int32, device="cuda")
    out = torch.from_dlpack(owner[4:516]).view(1, 512)
    lengths = owner[8:9]
    assert out.data_ptr() == owner[4:].data_ptr() and out.storage_offset() == 0
    with pytest.raises((ValueError, RuntimeError), match="share storage|overlap"):
        if entry == "decode":
            gvr.run_varlen(x, lengths, out, max_seq_len=1024)
        elif entry == "prefill":
            gvr.run_prefill(x, torch.zeros_like(lengths), lengths, out, max_row_len=1024)
        else:
            locality.PreparedRowTopK(x, lengths, out, max_seq_len=1024)
    assert bool((owner == 1024).all())


@pytest.mark.parametrize("entry", ["decode", "prefill", "prepared"])
@_rubin_gpu
def test_rubin_disjoint_arena_slices(entry):
    width, k = 1024, 512
    arena = torch.empty(width + k + 2, dtype=torch.int32, device="cuda")
    x = arena[:width].view(torch.float32).view(1, width)
    _fill(x, width)
    out = arena[width : width + k].view(1, k)
    start = arena[-2:-1].zero_()
    end = arena[-1:].fill_(width)
    if entry == "decode":
        gvr.run_varlen(x, end, out, max_seq_len=width)
    elif entry == "prefill":
        gvr.run_prefill(x, start, end, out, max_row_len=width)
    else:
        prepared = locality.PreparedRowTopK(x, end, out, max_seq_len=width)
        try:
            prepared()
        finally:
            prepared.close()
    _check_exact(x, out, [width])


@_rubin_gpu
def test_rubin_packed_values_and_workspace_share_unused_tail():
    rows, width, k = 2, 1024, 512
    scratch_words = gvr.workspace_bytes() // 4
    arena = torch.zeros(scratch_words + 2 * rows * k + 8, dtype=torch.int32, device="cuda")
    out = arena[scratch_words : scratch_words + rows * k].view(rows, k)
    values = arena[scratch_words + rows * k :].view(torch.float32).view(rows, k + 4)
    lengths = arena[-rows:].fill_(width)
    x = torch.rand(rows, width, device="cuda")
    gvr.run_varlen(x, lengths, out, values=values, workspace=arena, max_seq_len=width)
    _check_exact(x, out, [width] * rows)
    assert torch.equal(values.flatten()[: out.numel()].view_as(out), x.gather(1, out.long()))
    assert bool((lengths == width).all())


@pytest.mark.cpu_only
@pytest.mark.parametrize("outer_stride", [0, 4, 2048])
def test_rubin_single_row_degenerate_pitch(outer_stride):
    x = torch.empty(1024).as_strided((1, 1024), (outer_stride, 1))
    pitch = gvr._decode_pitch(x)
    assert pitch == 1024
    view = gvr._decode_view(x, pitch)
    assert view.stride() == (1024, 1) and view.data_ptr() == x.data_ptr()


@_rubin_gpu
@pytest.mark.parametrize("dtype", _DTYPES)
def test_rubin_degenerate_pitch_engine_envelope(dtype):
    width, k = 1024, 512
    storage = torch.rand(width, device="cuda", dtype=dtype)
    x = storage.as_strided((1, width), (2 * width, 1))
    lengths = torch.full((1,), width, device=x.device, dtype=torch.int32)
    out = torch.empty((1, k), device=x.device, dtype=torch.int32)
    gvr.run_varlen(x, lengths, out, max_seq_len=2 * width)
    assert gvr.varlen_ready(x, out, max_seq_len=2 * width)
    _check_exact(x, out, [width])

    padded = torch.empty((1, 2 * width), device=x.device, dtype=dtype)[:, :width]
    with pytest.raises(ValueError, match="logical scores width"):
        gvr.run_varlen(padded, lengths, out, max_seq_len=2 * width)
    assert not gvr.varlen_ready(padded, out, max_seq_len=2 * width)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("ratio,envelope", [(1, 520), (4, 513 * 4 + 1), (1, 0)])
@_rubin_gpu
def test_rubin_gvr_prepared_rejects_invalid_logical_envelope(dtype, ratio, envelope):
    x = torch.empty((2, 520), dtype=dtype, device="cuda")[:, :513]
    lengths = torch.full((2,), envelope, dtype=torch.int32, device="cuda")
    out = torch.full((2, 512), -777, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="logical scores width"):
        locality.PreparedRowTopK(x, lengths, out, max_seq_len=envelope, compress_ratio=ratio)
    assert bool((out == -777).all())


@pytest.mark.parametrize("dtype", _DTYPES)
@_rubin_gpu
@pytest.mark.parametrize("entry", ["decode", "prepared"])
def test_rubin_gvr_prepared_padded_single_row(dtype: torch.dtype, entry: str) -> None:
    width, stride = 8195, 8200
    storage = torch.empty((1, stride), dtype=dtype, device="cuda")
    _fill(storage, width)
    x = storage[:, :width]
    lengths = torch.full((1,), width, dtype=torch.int32, device="cuda")
    out = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    if entry == "decode":

        def run():
            gvr.run_varlen(x, lengths, out, max_seq_len=width)
            assert gvr.varlen_ready(x, out, max_seq_len=width)

        _check_replay(run, x, lengths, out, width)
        assert bool(torch.isposinf(storage[:, width:]).all())
        return
    prepared = locality.PreparedRowTopK(x, lengths, out, max_seq_len=width)
    try:
        _check_replay(prepared, x, lengths, out, width)
        assert bool(torch.isposinf(storage[:, width:]).all())
    finally:
        prepared.close()


@_rubin_gpu
def test_rubin_warmup_launches_fp32_complement_before_capture(monkeypatch):
    rows = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    k, width, pitch = 512, 514, 520
    x = torch.rand(rows, pitch, device="cuda")[:, :width]
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    launched = set()
    run = gvr.run_varlen

    def record(logits, kv_lens, indices, **kwargs):
        run(logits, kv_lens, indices, **kwargs)
        profile = gvr._device_profile_key(logits.get_device())
        key = (len(logits), pitch, k, width, 1, 1, logits.get_device(), profile)
        launched.add(gvr._VARLEN_CACHE[key][0])

    monkeypatch.setattr(gvr, "_VARLEN_WARMUP_DONE", {})
    monkeypatch.setattr(gvr, "run_varlen", record)
    gvr.warmup_varlen(k, width, row_stride=pitch, num_rows_list=(rows - 1, rows))
    resolve = Mock(wraps=gvr._varlen_launcher)
    monkeypatch.setattr(gvr, "_varlen_launcher", resolve)
    gvr.warmup_varlen(k, width, row_stride=pitch, num_rows_list=(1, rows - 1, rows))
    assert all(c.kwargs.get("populate_cache", True) for c in resolve.call_args_list)
    assert "complement" in launched
    assert gvr.varlen_ready(x, out, max_seq_len=width)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(x, lengths, out, max_seq_len=width)
    graph.replay()
    torch.cuda.synchronize()
    _check_exact(x, out, [width] * rows)


@pytest.mark.parametrize("dtype", _DTYPES)
@_rubin_gpu
def test_rubin_gvr_varlen_wide_values_are_packed(dtype: torch.dtype) -> None:
    x = torch.empty((2, 1024), dtype=dtype, device="cuda")
    _fill(x, 1024)
    lengths = torch.tensor([1024, 510], dtype=torch.int32, device="cuda")
    out = torch.empty((2, 512), dtype=torch.int32, device="cuda")
    values = torch.full((2, 520), 42.0, device="cuda")
    gvr.run_varlen(x, lengths, out, values=values, max_seq_len=1024)
    _check_exact(x, out, [1024, 510])
    expected = x.float().gather(1, out.long().clamp_min(0))
    expected.masked_fill_(out < 0, torch.finfo(torch.float32).min)
    assert torch.equal(values.view(-1)[: out.numel()], expected.flatten())
    assert bool((values.view(-1)[out.numel() :] == 42).all())


@pytest.mark.parametrize("dtype", _DTYPES)
@_rubin_gpu
def test_rubin_gvr_varlen_rejects_strided_workspace(dtype: torch.dtype) -> None:
    x = torch.empty((1, 1024), dtype=dtype, device="cuda")
    lengths = torch.full((1,), 1024, dtype=torch.int32, device="cuda")
    out = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    workspace = torch.empty(2 * gvr.workspace_bytes(), dtype=torch.uint8, device="cuda")[::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        gvr.run_varlen(x, lengths, out, max_seq_len=1024, workspace=workspace)


@pytest.mark.parametrize("next_n", [1, 3, 5])
@_rubin_gpu
def test_rubin_gvr_prepared_next_n_graph(next_n: int) -> None:
    # Keep the logits shape fixed while changing how rows are grouped into requests.
    rows, n, k = 15, 2048, 512
    x = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows // next_n,), n, dtype=torch.int32, device=x.device)
    out = torch.empty((rows, k), dtype=torch.int32, device=x.device)
    prepared = locality.PreparedRowTopK(x, lengths, out, next_n=next_n, max_seq_len=n)
    try:
        _check_replay(prepared, x, lengths, out, n, next_n=next_n)
    finally:
        prepared.close()


@pytest.mark.parametrize("dtype,next_n,cr", [(torch.float16, 2, 1), (torch.bfloat16, 5, 4)])
@_rubin_gpu
def test_rubin_gvr_prepared_mtp_graph(dtype, next_n, cr):
    batch, n, k = 4, 8192, 512
    x = torch.empty((batch * next_n, n), dtype=dtype, device="cuda")
    _fill(x, n)
    lengths = torch.full((batch,), n * cr, dtype=torch.int32, device=x.device)
    out = torch.empty((len(x), k), dtype=torch.int32, device=x.device)
    prepared = locality.PreparedRowTopK(
        x, lengths, out, next_n=next_n, max_seq_len=n * cr, compress_ratio=cr
    )
    try:
        _check_replay(prepared, x, lengths, out, n, cr, next_n=next_n)
    finally:
        prepared.close()


@pytest.mark.parametrize("k,rows,n", [(512, 1, 8195), (2048, 16, 8207)])
@_rubin_gpu
def test_rubin_gvr_bf16_pcw_graph(
    k: int, rows: int, n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PCW must handle 16-byte row alignment with both histogram bin counts."""
    cr = 1 if k == 2048 else 4
    x = torch.empty((rows, (n + 7) // 8 * 8), dtype=torch.bfloat16, device="cuda")
    assert x.shape[1] % 8 == 0 and x.shape[1] % 64 != 0
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    tuning = dispatch.select_lowp_tuning(rows, n, x.shape[1], k, sms, 107)
    assert tuning is not None and tuning.pcw_aligned
    device = gvr._device()
    compile_spy = Mock(wraps=device.get_compiled__reg)
    jit = Mock(wraps=device.cute.compile)
    monkeypatch.setattr(device.cute, "compile", jit)
    monkeypatch.setattr(device, "_COMPILE_CACHE__reg", {})
    monkeypatch.setattr(device, "get_compiled__reg", compile_spy)
    monkeypatch.setattr(gvr, "_VARLEN_CACHE_BF16", {})
    _fill(x, n)
    lengths = torch.full((rows,), n * cr, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    _check_replay(
        lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n * cr, compress_ratio=cr),
        x,
        lengths,
        out,
        n,
        cr,
    )
    assert compile_spy.call_count == 1
    options = compile_spy.call_args.kwargs
    assert options["pcw"] and options["dtype"] == "bf16"
    assert options["pcw_bins"] == (512 if k == 2048 else 1024)
    pcw_type = device._bf16.GvrPackedClampWindowKernel
    (kernel,) = [c.args[0] for c in jit.call_args_list if isinstance(c.args[0], pcw_type)]
    assert kernel.packed_sample_bf16 is True


@_rubin_gpu
def test_rubin_gvr_pcw_minimum_row_alignment() -> None:
    """The direct PCW kernel accepts 8B rows; the public GVR API requires 16B."""
    rows, n, npad, k = 2, 8195, 8204, 512
    assert npad % gvr.PCW_VECTOR_ELEMENTS == 0 and npad % gvr.PCW_API_ROW_ELEMENTS != 0
    x = torch.empty((rows, npad), dtype=torch.bfloat16, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    kernel = gvr._device().get_compiled__reg(
        (512, 4, 1, 1, True, False, False, 1024),
        dtype="bf16",
        pcw=True,
        pcw_bins=1024,
        varlen=True,
        static_k=k,
        static_npad=npad,
    )
    _check_replay(
        lambda: kernel(x, out, lengths, out, n, 0, 0, 0),
        x,
        lengths,
        out,
        n,
        replay_lengths=[k - 3, n - 11],
    )


@_rubin_gpu
def test_rubin_gvr_handbuilt_reg_graph() -> None:
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows, n, k = max(1, 150 * sms // 208), 6000, 1024
    tuning = dispatch.select_tuning(rows, n, k, sms, 107)
    assert tuning is not None and tuning.family == "reg"
    plan = gvr._route_fp32_varlen(rows, n, n, k, sms, 107)
    assert plan["tpl"] == (512, 3, 2, 2, True, False, False, 1024)
    assert plan["smem"] == 24576 and plan["_rubin_options"] == {"static_npad": n}
    x = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    _check_replay(lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n), x, lengths, out, n)


@pytest.mark.parametrize("dtype", _DTYPES)
@_rubin_gpu
def test_prepared_unsplit_main_replays_without_scratch(dtype) -> None:
    rows = torch.cuda.get_device_properties(0).multi_processor_count
    n, k = 131075, 1024
    x = torch.empty((rows, (n + 7) // 8 * 8), dtype=dtype, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    output = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    prepared = locality.PreparedRowTopK(x, lengths, output, max_seq_len=n)
    try:
        bound = prepared.parts[0][1]
        assert bound.launcher[0] == "main" and not bound.launcher.needs_workspace
        assert bound.workspace is None and bound.ws.data_ptr() == output.data_ptr()
        _check_replay(prepared, x, lengths, output, n)
    finally:
        prepared.close()


@_rubin_gpu
def test_rubin_gvr_output_alignment_graph() -> None:
    rows, n, k = 209, 5120, 512
    x = torch.empty((rows, n), dtype=torch.float16, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    storage = torch.empty(rows * k + 1, dtype=torch.int32, device="cuda")
    shifted = storage[1:].view(rows, k)
    assert shifted.is_contiguous() and shifted.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="Output base"):
        locality.PreparedRowTopK(x, lengths, shifted, max_seq_len=n, co_local=False)
    out = storage[:-1].view(rows, k)
    prepared = locality.PreparedRowTopK(x, lengths, out, max_seq_len=n, co_local=False)
    try:
        _check_replay(prepared, x, lengths, out, n)
    finally:
        prepared.close()


@pytest.mark.parametrize(
    "dtype,k,next_n",
    [(dtype, k, 1) for dtype in _DTYPES for k in (512, 1024, 2048)] + [(torch.float32, 1024, 3)],
)
@_rubin_gpu
def test_rubin_gvr_locality_graph(
    dtype: torch.dtype, k: int, next_n: int, domain_executor: locality.LocalityDomainExecutor
) -> None:
    """Full-batch planning and per-domain workspaces survive graph replay."""
    rows, n = max(512, (512 * domain_executor.physical_sm_count + 207) // 208), 131075
    if next_n > 1:
        weights = [domain.sm_count for domain in domain_executor.domains]
        multiple = next_n * sum(weights) // gcd(*weights)
        rows = (rows + multiple - 1) // multiple * multiple
    cr = 1 if k == 2048 else 4
    with _localized_rows(rows, n, dtype, domain_executor) as (x, counts):
        _fill(x, n)
        lengths = torch.full((rows // next_n,), n * cr, dtype=torch.int32, device="cuda")
        out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
        prepared = locality.PreparedRowTopK(
            x,
            lengths,
            out,
            max_seq_len=n * cr,
            next_n=next_n,
            compress_ratio=cr,
            co_local=True,
            row_counts=counts,
            executor=domain_executor,
        )
        try:
            if counts is None:
                assert prepared.mode == "tuned" and prepared.executor is None
                _check_replay(prepared, x, lengths, out, n, cr, next_n=next_n)
                return
            assert prepared.locality_allocation and prepared.mode == "local_preserve"
            assert len(prepared.parts) == sum(c > 0 for c in counts)
            props = torch.cuda.get_device_properties(x.device)
            assigned_sms = sum(d.sm_count for d in domain_executor.domains)
            for domain, bound, _ in prepared.parts:
                local_rows = bound.logits.shape[0]
                cache_bytes = props.L2_cache_size * domain.sm_count // assigned_sms
                row_bytes = n * x.element_size()
                waves = 1 if dtype == torch.float32 else -(-k // gvr.TALL_WS_CONSUMER_THREADS)
                required = waves * domain.sm_count + (cache_bytes + row_bytes - 1) // row_bytes
                allow = local_rows >= required
                args = (rows, x.shape[1], k, n, next_n, cr, domain_executor.physical_sm_count, 107)
                plan = gvr._varlen_launcher(
                    *args, dtype=dtype, device_index=x.get_device(), domain_persistent_rows=allow
                )
                if not allow and plan.cluster_size > domain_executor.coscheduled_sm_count:
                    plan = gvr._varlen_launcher(*args, dtype=dtype, device_index=x.get_device())
                assert bound.launcher is plan
                if plan[0] == "tallws":
                    grid = gvr._tallws().grid_of(local_rows, domain.sm_count)
                    assert bound.tallws_args[:3] == (grid, x.shape[1], local_rows)
            _check_replay(prepared, x, lengths, out, n, cr, next_n=next_n)
        finally:
            prepared.close()
        assert not domain_executor.closed  # Caller-owned resources outlive a prepared call.
        prepared.close()
        with pytest.raises(RuntimeError, match="closed"):
            prepared()


@_rubin_gpu
def test_rubin_gvr_localized_short_rows_use_global(domain_executor) -> None:
    """Small localized inputs retain global execution without an ownership scan."""
    rows, n, k = 128, 32771, 1024
    with _localized_rows(rows, n, torch.float32, domain_executor) as (x, counts):
        _fill(x, n)
        lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
        out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
        prepared = locality.PreparedRowTopK(
            x, lengths, out, max_seq_len=n, co_local=True, executor=domain_executor
        )
        try:
            assert not prepared.locality_allocation
            assert prepared.mode == "tuned" and prepared.executor is None
            _check_replay(prepared, x, lengths, out, n)
        finally:
            prepared.close()
        assert not domain_executor.closed


@_rubin_gpu
def test_rubin_gvr_ordinary_allocation_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """An eligible shape alone must neither localize memory nor create green contexts."""
    rows, n, k = 512, 131075, 512
    x = torch.empty((rows, (n + 7) // 8 * 8), device="cuda")
    _fill(x, n)
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")

    def forbidden(*args, **kwargs) -> None:
        pytest.fail("ordinary allocation must not create locality resources")

    monkeypatch.setattr(locality, "LocalityDomainExecutor", forbidden)
    prepared = locality.PreparedRowTopK(x, lengths, out, max_seq_len=n, co_local=True)
    try:
        assert not prepared.locality_allocation and prepared.mode == "tuned"
        assert prepared.executor is None
        _check_replay(prepared, x, lengths, out, n)
    finally:
        prepared.close()
    monkeypatch.setattr(locality, "_allocation_rows", forbidden)
    # Explicit opt-out and the ordinary public entry must not query allocation ownership.
    prepared = locality.PreparedRowTopK(x, lengths, out, max_seq_len=n, co_local=False)
    try:
        prepared()
        gvr.run_varlen(x, lengths, out, max_seq_len=n)
        torch.cuda.synchronize()
    finally:
        prepared.close()


@pytest.mark.parametrize("dtype", _DTYPES)
@_rubin_gpu
def test_rubin_gvr_automatic_backfill(
    domain_executor: locality.LocalityDomainExecutor, dtype: torch.dtype
) -> None:
    rows = (512 * domain_executor.physical_sm_count + 207) // 208
    n, k = 131075, 512
    with _localized_rows(rows, n, dtype, domain_executor) as (x, counts):
        _fill(x, n)
        lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
        out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
        prepared = locality.PreparedRowTopK(x, lengths, out, max_seq_len=n, co_local=True)
        owned = prepared.executor
        try:
            if counts is None:
                assert prepared.mode == "tuned" and owned is None
                _check_replay(prepared, x, lengths, out, n)
                return
            assert prepared.mode == "local_preserve" and prepared.owns_executor
            assert owned is not None
            assert owned.backfill_requested
            assert sum(d.sm_count for d in owned.domains) <= owned.physical_sm_count
            if owned.backfill_applied:
                assert sum(d.sm_count for d in owned.domains) > sum(
                    d.sm_count for d in domain_executor.domains
                )
            _check_replay(prepared, x, lengths, out, n)
        finally:
            prepared.close()
        assert owned.closed


@_rubin_gpu
def test_rubin_gvr_complete_row_ownership(domain_executor: locality.LocalityDomainExecutor) -> None:
    weights = [d.sm_count for d in domain_executor.domains]
    rows, n = sum(weights) // gcd(*weights), 4099
    with _localized_rows(rows, n, torch.float32, domain_executor) as (x, counts):
        assert locality._allocation_rows(x.reshape(1, -1), x.get_device()) is None
        bad_counts = (rows,) + (0,) * (len(weights) - 1)
        out = torch.empty((rows, 512), dtype=torch.int32, device="cuda")
        lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
        prepared = locality.PreparedRowTopK(
            x, lengths, out, max_seq_len=n, co_local=True, row_counts=bad_counts
        )
        try:
            assert not prepared.locality_allocation and prepared.executor is None
        finally:
            prepared.close()


@pytest.mark.parametrize("sms,sm", [(132, 90), (148, 100), (148, 103), (208, 120)])
@pytest.mark.cpu_only
def test_rubin_gvr_preserves_other_architectures(sms: int, sm: int) -> None:
    for rows, n, k in ((4, 262127, 512), (512, 32768, 1024), (16, 131075, 2048)):
        npad = (n + 7) // 8 * 8
        assert dispatch.select_tuning(rows, n, k, sms, sm) is None
        assert dispatch.select_lowp_tuning(rows, n, npad, k, sms, sm) is None
        assert gvr._route_fp32_varlen(rows, n, npad, k, sms, sm) == gvr.route(
            rows, n, npad, k, sms, sm
        )


@pytest.mark.cpu_only
def test_rubin_gvr_explicit_routing_constraints() -> None:
    assert dispatch.select_tuning(4, 262127, 512, 208, 107) is not None
    assert dispatch.select_lowp_tuning(4, 262127, 262128, 512, 208, 107) is not None
    for kwargs in ({"det": True}, {"r_cap": 1}, {"r_cap": 2}):
        args = (4, 262127, 262128, 512, 208, 107)
        assert gvr._route_fp32_varlen(*args, **kwargs) == gvr.route(*args, **kwargs)


@pytest.mark.parametrize(
    "counts,alignment,remainder",
    [
        ((92, 92), (4, 4), 24),
        ((48, 24, 24), (8, 4, 8), 32),
        ((24, 16, 8), (4, 4, 4), 7),
    ],
)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_backfill_resource_invariants(
    counts: tuple[int, ...], alignment: tuple[int, ...], remainder: int
) -> None:
    actual = locality._backfill_counts(counts, alignment, remainder)
    assert len(actual) == len(counts)
    assert sum(counts) <= sum(actual) <= sum(counts) + remainder
    assert all(a >= c and a % align == 0 for a, c, align in zip(actual, counts, alignment))
    assert all(a * counts[0] == actual[0] * c for a, c in zip(actual, counts))
    if remainder < sum(alignment):
        assert actual == counts
    else:
        assert sum(actual) > sum(counts)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("sms", [64, 176, 208, 384])
@pytest.mark.cpu_only
def test_rubin_gvr_policy_uses_device_resources(dtype, sms):
    n, k = 32769, 1024
    working_set = sms * n * dtype.itemsize

    def select(rows=sms, l2=working_set - 1, arch=107):
        return policy.choose_locality(dtype, k, n, rows, sms, arch, l2_bytes=l2)

    assert select()
    assert not select(rows=sms - 1)
    assert not select(l2=working_set)
    assert not select(l2=0)
    assert not select(arch=100)
    assert not select(arch=108)
    assert not select(rows=0)


@_rubin_gpu
def test_rubin_gvr_pcw_cache_separates_histogram_and_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each histogram width and sample implementation needs its own compiled callable."""
    device = gvr._device()
    compiled = []

    def record_compile(*args, **kwargs) -> object:
        result = object()
        compiled.append(result)
        return result

    monkeypatch.setattr(device, "_COMPILE_CACHE__reg", {})
    monkeypatch.setattr(device.cute, "compile", record_compile)
    tpl = (256, 4, 2, 1, True, False, False, 1024)
    options = dict(dtype="bf16", pcw=True, varlen=True, static_k=2048, static_npad=8200)
    first = device.get_compiled__reg(tpl, pcw_bins=512, **options)
    second = device.get_compiled__reg(tpl, pcw_bins=1024, **options)
    assert first is not second
    assert device.get_compiled__reg(tpl, pcw_bins=512, **options) is first
    packed = device.get_compiled__reg(tpl, pcw_bins=512, pack_sample_pairs=True, **options)
    assert packed is not first and packed is not second
    assert len(compiled) == 3


@pytest.fixture
def recorded_launcher(monkeypatch: pytest.MonkeyPatch) -> Callable:
    """Exercise the real host router while recording, rather than compiling, device code."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        gvr, "_get_device_properties", lambda _: SimpleNamespace(L2_cache_size=120 << 20)
    )
    device_sms = 208
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, cluster: device_sms // cluster)
    compile_spy = Mock(return_value=object())
    device = SimpleNamespace(
        STATIC_BYTES=0,
        **{
            name: compile_spy
            for name in (
                "get_compiled",
                "get_compiled__reg",
                "get_compiled__regclus",
                "get_compiled__clus",
                "get_compiled_complement",
            )
        },
    )
    monkeypatch.setattr(gvr, "_dev_mod", device)
    # The persistent device module imports CuTe. Route-only tests need its host
    # interface, with the compiler mocked just like the other device families.
    tall = SimpleNamespace(
        get_compiled__tallws=compile_spy,
        grid_of=lambda rows, sms: -(-rows // -(-rows // sms)),
        WS_LADDER={512: (1024, 32, 0), 1024: (2048, 64, 0), 2048: (4096, 64, 1)},
    )
    monkeypatch.setattr(gvr, "_tallws", lambda: tall)
    for name in ("_VARLEN_CACHE", "_VARLEN_CACHE_BF16", "_VARLEN_CACHE_FP16"):
        monkeypatch.setattr(gvr, name, {})

    def launch(
        dtype,
        k,
        rows,
        n,
        *,
        tuned=True,
        domain_persistent_rows=None,
        npad=None,
        sms=208,
        sm=107,
        device_index=0,
        wide=False,
        det=False,
        r_cap=0,
    ):
        nonlocal device_sms
        device_sms = sms
        compile_spy.reset_mock()
        result = gvr._varlen_launcher(
            rows,
            npad or (n + 7) // 8 * 8,
            k,
            n,
            1,
            1,
            sms,
            sm,
            dtype=dtype,
            device_index=device_index,
            use_rubin_tuning=tuned,
            domain_persistent_rows=domain_persistent_rows,
            wide_cta_rows=wide,
            det=det,
            r_cap=r_cap,
        )
        assert compile_spy.call_count == 1
        return result, compile_spy.call_args

    return launch


@pytest.mark.parametrize(
    "dtype,k,rows,n,family,tpl,cluster,options",
    [
        (torch.float16, 512, 4, 262127, "reg", (1024, 4, 1), 16, {"code_radix": True, "clus": 16}),
        (torch.float16, 1024, 16, 65539, "reg", (512, 8, 1), 4, {"code_radix": True, "clus": 4}),
        (torch.float16, 2048, 1, 131075, "reg", (512, 8, 1), 8, {"code_radix": True, "clus": 8}),
        (torch.float16, 512, 209, 5120, "reg", (256, 8, 4), 1, {"cr2": True, "warp_rank": True}),
        (torch.float16, 2048, 16, 8207, "reg", (512, 4, 1), 1, {"cr2": False, "warp_rank": True}),
        (torch.bfloat16, 512, 4, 262127, "reg_clus", (1024, 2, 16), 16, {"nbh": 512}),
        (torch.bfloat16, 1024, 16, 65539, "reg", (512, 4, 1), 8, {"code_radix": True, "clus": 8}),
        (torch.bfloat16, 2048, 1, 131075, "reg", (512, 4, 1), 16, {"code_radix": True, "clus": 16}),
        (torch.bfloat16, 512, 1, 8195, "reg", (512, 4, 1), 8, {"pcw": True, "pcw_bins": 1024}),
        (torch.bfloat16, 2048, 16, 8207, "reg", (512, 4, 1), 1, {"pcw": True, "pcw_bins": 512}),
    ],
)
@pytest.mark.cpu_only
def test_rubin_gvr_lowp_routing_options(
    recorded_launcher: Callable, dtype, k, rows, n, family, tpl, cluster, options
) -> None:
    launcher, call = recorded_launcher(dtype, k, rows, n)
    assert launcher[0] == family and launcher.cluster_size == cluster
    assert call.args[0][:3] == tpl
    assert {key: call.kwargs[key] for key in options} == options
    key = next(iter(gvr._varlen_cache_for(dtype)))
    assert key[7] == gvr._pack_device_profile(208, 107)


@pytest.mark.parametrize("tuned", [False, True])
@pytest.mark.parametrize("rows", [1, 8, 9, 16, 64])
@pytest.mark.cpu_only
def test_rubin_gvr_pcw_cluster_metadata(
    recorded_launcher: Callable, tuned: bool, rows: int
) -> None:
    launcher, call = recorded_launcher(torch.bfloat16, 512, rows, 8195, tuned=tuned, npad=8256)
    assert call.kwargs["pcw"]
    parts = call.kwargs["parts"]
    expected_cluster = parts > 1 and (parts < 8 or parts * rows <= 64)
    assert call.kwargs["pcw_cluster"] == expected_cluster
    assert launcher.cluster_size == (parts if expected_cluster else 1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "dtype,k,tuned,det,r_cap",
    [
        (torch.float32, 256, True, False, 0),
        (torch.float32, 512, True, True, 0),
        (torch.float32, 512, True, False, 2),
        (torch.float32, 512, False, False, 0),
        (torch.float16, 256, True, False, 0),
        (torch.bfloat16, 512, False, False, 0),
    ],
)
def test_rubin_cluster_capacity_without_tuning(
    recorded_launcher, monkeypatch, dtype, k, tuned, det, r_cap
):
    # The shape router would choose multiple ranks for one row on a 208-SM device.
    probe = Mock(return_value=0)
    monkeypatch.setattr(gvr, "cluster_capacity", probe)
    launcher, compiled = recorded_launcher(
        dtype, k, 1, 32768, tuned=tuned, det=det, r_cap=r_cap, device_index=3
    )
    assert probe.call_count and all(call.args[0] == 3 for call in probe.call_args_list)
    assert launcher[0] == "main" and launcher.cluster_size == 1
    if r_cap:
        assert compiled.args[0][-1] == r_cap
    if det:
        assert compiled.kwargs["det"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rubin_untuned_register_route_tries_narrower_cluster(recorded_launcher, monkeypatch, dtype):
    def capacity(device, ranks):
        assert device == 3
        return 16 if ranks == 2 else 0

    monkeypatch.setattr(gvr, "cluster_capacity", capacity)
    launcher, _ = recorded_launcher(dtype, 512, 16, 32768, tuned=False, device_index=3)
    assert launcher.cluster_size == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("k,n,npad,pcw", [(256, 1025, 1032, False), (512, 8195, 8256, True)])
def test_rubin_bf16_untuned_partition_capacity(recorded_launcher, monkeypatch, k, n, npad, pcw):
    monkeypatch.setattr(gvr, "cluster_capacity", lambda dev, ranks: int(ranks == 2))
    launcher, compiled = recorded_launcher(torch.bfloat16, k, 1, n, npad=npad, tuned=False)
    assert launcher[0] == "reg"
    if pcw:
        assert compiled.kwargs["parts"] > 2 and not compiled.kwargs["pcw_cluster"]
        assert launcher.cluster_size == 1
    else:
        assert compiled.kwargs["parts"] == launcher.cluster_size == 2


@_rubin_gpu
@pytest.mark.parametrize(
    "dtype,k,det,cap",
    [
        (torch.float32, 512, True, 2),
        (torch.float16, 256, False, 0),
        (torch.bfloat16, 256, False, 0),
    ],
)
def test_rubin_cluster_fallback_replay(monkeypatch, dtype, k, det, cap):
    n = 32768
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: 0)
    cache = {
        torch.float32: "_VARLEN_CACHE",
        torch.float16: "_VARLEN_CACHE_FP16",
        torch.bfloat16: "_VARLEN_CACHE_BF16",
    }[dtype]
    monkeypatch.setattr(gvr, cache, {})
    x = torch.rand((1, n), device="cuda", dtype=dtype)
    lengths = torch.full((1,), n, device="cuda", dtype=torch.int32)
    out = torch.empty((1, k), device="cuda", dtype=torch.int32)

    def run():
        gvr.run_varlen(x, lengths, out, max_seq_len=n, deterministic=det, r_cap=cap)

    _check_replay(run, x, lengths, out, n)
    (launcher,) = getattr(gvr, cache).values()
    assert launcher[0] == "main" and launcher.cluster_size == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("sms", [64, 104, 128, 208, 256, 312])
def test_rubin_split_and_cluster_budgets(monkeypatch, sms):
    # Simulate unsupported 8/16-rank clusters and a floorswept two-rank wave.
    capacities = {2: sms // 2 - 1, 3: sms // 3 - 1, 4: sms // 4 - 2}
    monkeypatch.setattr(gvr, "cluster_capacity", lambda dev, ranks: capacities.get(ranks, 0))
    assert gvr.wave_sms(sms, 107) == sms
    assert gvr.wave_sms(sms, 103) == 148
    for ranks in (2, 3, 4, 8, 16):
        limit = capacities.get(ranks, 0)
        assert not gvr.cluster_fits(ranks, limit + 1, sms, 107, device_index=0)
        if limit:
            assert gvr.cluster_fits(ranks, limit, sms, 107, device_index=0)
    rows = max(1, (4 * sms) // 208)
    plan = gvr._route_fp32_varlen(rows, 262127, 262128, 1024, sms, 107, device_index=0)
    assert plan["kernel"] == "main"
    assert plan["rt"]["R"] == min((52 * sms + 207) // 208, sms // rows, 64)
    for k, n, rows in [
        (512, 131072, sms // 2),
        (1024, 32771, sms // 2),
        (512, 65536, max(1, sms // 32)),
    ]:
        plan = gvr._route_fp32_varlen(rows, n, (n + 7) // 8 * 8, k, sms, 107, device_index=0)
        assert plan["cluster"] == 1 or rows <= capacities[plan["cluster"]]


@pytest.mark.cpu_only
@pytest.mark.parametrize("sms", [97, 181, 205, 233, 317])
def test_rubin_fp32_shared_routes_use_physical_wave(sms):
    # The shared register route can use four ranks until the next row needs a second wave.
    n = 24576
    for rows, ranks in ((sms // 4, 4), (sms // 4 + 1, 2)):
        plan = gvr._route_fp32_varlen(rows, n, n, 512, sms, 107)
        assert plan["_rubin_blackwell_options"]
        assert (plan["kernel"], plan["cluster"]) == ("reg_clus", ranks)

    # Rebuilding a streaming plan must use the same wave for its sampling parameters.
    n = 131072
    for rows in (sms, sms + 1):
        plan = gvr._route_fp32_varlen(rows, n, n, 1024, sms, 107)
        assert plan["kernel"] == "main"
        expected, _ = gvr.route_dynamic(plan, n, sms)
        assert all(plan["rt"][key] == value for key, value in expected.items())


@pytest.mark.cpu_only
@pytest.mark.parametrize("sms", [104, 204, 208, 216, 256])
def test_fp16_wide_cluster_uses_physical_half_wave(monkeypatch, sms):
    rows = sms // 16
    capacities = {8: rows, 4: sms // 4}
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: capacities.get(ranks, 0))

    def ranks(batch):
        plan = gvr._code_radix_cluster_plan_fp16(1024, 131075, batch, sms, 107, device_index=0)
        return plan[2]

    assert ranks(rows) == 8
    assert ranks(rows + 1) == 4
    capacities[8] -= 1
    assert ranks(rows) == 4


@pytest.mark.cpu_only
def test_hopper_resources_with_equal_sm_counts(monkeypatch):
    # Both virtual GPUs have the same number of SMs but different GPC packing and DRAM clocks.
    sms = 120
    driver = pytest.importorskip("cuda.bindings.driver")
    attrs = driver.CUdevice_attribute
    status = driver.CUresult.CUDA_SUCCESS
    probe = Mock(
        side_effect=lambda attr, device: (
            status,
            {
                attrs.CU_DEVICE_ATTRIBUTE_CLOCK_RATE: 1000,
                attrs.CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: (1000, 4000)[device],
                attrs.CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: 4096,
            }[attr],
        )
    )
    monkeypatch.setattr(driver, "cuDeviceGetAttribute", probe)
    monkeypatch.setattr(gvr, "_DRAM_BYTES_PER_GPU_CLOCK", {})
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: (12, 16)[device])
    for device, fits, streams in [(0, False, False), (1, True, True)]:
        assert gvr.cluster_fits(4, 14, sms, 90, device_index=device) is fits
        assert gvr._high_bandwidth_hopper(sms, 90, device) is streams
        assert gvr._high_bandwidth_hopper(sms, 90, device) is streams
    assert probe.call_count == 6
    assert gvr.cluster_fits(4, 14, sms, 90)
    assert not gvr.cluster_fits(16, 1, sms, 90)
    assert not gvr._high_bandwidth_hopper(sms, 107, 1)


@pytest.mark.cpu_only
def test_hopper_bandwidth_retries_and_uses_peak_clocks(monkeypatch):
    driver = pytest.importorskip("cuda.bindings.driver")
    ok = driver.CUresult.CUDA_SUCCESS
    probe = Mock(
        side_effect=[
            (driver.CUresult.CUDA_ERROR_NOT_INITIALIZED, 0),
            (ok, 0),
            (ok, 1_980_000),
            (ok, 2_625_000),
            (ok, 6144),
        ]
    )
    monkeypatch.setattr(driver, "cuDeviceGetAttribute", probe)
    monkeypatch.setattr(gvr, "_DRAM_BYTES_PER_GPU_CLOCK", {})
    # A 4.03 TB/s bus at a 1.98 GHz SM clock gives 26.1 bytes/SM/cycle over 78 SMs.
    assert [gvr._high_bandwidth_hopper(78, 90, 0) for _ in range(4)] == [False, False, True, True]
    assert probe.call_count == 5


@pytest.mark.cpu_only
def test_streaming_keeps_main_split_when_cluster_does_not_fit(monkeypatch):
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: 0)
    for arch in (90, 107):
        args = (16, 131072, 131072, 512, 132, arch)
        for plan in (
            gvr.route(*args, device_index=0),
            gvr._route_table_16bit(*args, device_index=0),
            gvr.route_streaming(*args[:4], False, *args[4:], device_index=0),
        ):
            assert plan["kernel"] == "main"
            assert plan["rt"]["R"] == 8
            assert plan["grid"] == (8, 16)
    assert gvr.route(*args[:4], 132, 90)["kernel"] == "clus"


@pytest.mark.cpu_only
@pytest.mark.parametrize("sms", [66, 114, 132, 144])
def test_hopper_tallws_scales_grid_coverage(sms):
    threshold = (128 * sms + 131) // 132
    for grid in (threshold - 1, threshold):
        assert gvr._tallws_gate(grid, 65536, 2048, sms, 90, torch.float16, False) is (
            grid == threshold
        )


@pytest.mark.cpu_only
def test_glm_decode_grid_uses_target_device_budget(monkeypatch):
    # Load the host policy without initializing the model's optional native operators.
    model = Path(gvr.__file__).resolve().parents[3] / "modeling_v2/models/glm_moe_dsa"
    policy = runpy.run_path(
        str(model / "glm_5_2_nvfp4__sm_107__high_throughput/kernels/attention/gvr_topk.py")
    )
    devices = [(10, 7, sms) for sms in (53, 54, 159, 160, 191, 192, 208, 212, 216)]
    devices.append((10, 3, 216))

    def properties(device):
        major, minor, sms = devices[device]
        return SimpleNamespace(major=major, minor=minor, multi_processor_count=sms)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    grid = policy["_grid_ctas"]
    for device, (_, minor, sms) in enumerate(devices):
        budget = sms if minor == 7 else 0
        assert grid(device, 54, 6) == (budget if budget >= 54 else 0)
        assert grid(device, 40, 8) == (160 if budget >= 160 else 0)
        assert grid(device, 48, 6) == (192 if budget >= 192 else 0)
        assert grid(device, 47, 8) == 0


@pytest.mark.cpu_only
def test_fp16_cluster_capacity_fallback(recorded_launcher, monkeypatch):
    rows = 8
    capacities = {10: rows, 6: rows, 5: rows}
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: capacities.get(ranks, 0))
    for expected in (10, 6, 5):
        launcher, compiled = recorded_launcher(torch.float16, 2048, rows, 163775)
        assert launcher.cluster_size == compiled.kwargs["clus"] == expected
        capacities[expected] -= 1
        gvr._VARLEN_CACHE_FP16.clear()
    # Inject Hopper occupancy independently of the test GPU.
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: {10: 7, 5: 22}.get(ranks, 0))
    assert gvr._code_radix_cluster_plan_fp16(2048, 163775, rows, 132, 90, device_index=0)[2] == 5
    assert gvr._code_radix_cluster_plan_fp16(2048, 163775, rows, 148, 100)[2] == 10


@_rubin_gpu
def test_rubin_fp16_six_rank_fallback_replay(monkeypatch):
    k, n = 2048, 163775
    device = torch.cuda.current_device()
    capacity = gvr.cluster_capacity
    if capacity(device, 6) < 1:
        pytest.skip("This device cannot launch a six-rank cluster")
    monkeypatch.setattr(gvr, "cluster_capacity", lambda dev, r: 0 if r == 10 else capacity(dev, r))
    monkeypatch.setattr(gvr, "_VARLEN_CACHE_FP16", {})
    x = torch.empty((1, (n + 7) // 8 * 8), device="cuda", dtype=torch.float16)
    _fill(x, n)
    lengths = torch.full((1,), n, device=x.device, dtype=torch.int32)
    out = torch.empty((1, k), device=x.device, dtype=torch.int32)
    _check_replay(lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n), x, lengths, out, n)
    (launcher,) = gvr._VARLEN_CACHE_FP16.values()
    assert launcher.cluster_size == 6


@pytest.mark.cpu_only
def test_rubin_cluster_capacity_retries_failed_probe(monkeypatch):
    probe = Mock(side_effect=[RuntimeError("context unavailable"), 0, 9])
    hardware = pytest.importorskip("cutlass.utils.hardware_info")
    monkeypatch.setattr(
        hardware, "HardwareInfo", lambda device: SimpleNamespace(get_max_active_clusters=probe)
    )
    monkeypatch.setattr(gvr, "_CLUSTER_CAPACITIES", {})
    context = Mock(side_effect=lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", context)
    assert [dispatch.cluster_capacity(7, 8) for _ in range(4)] == [0, 0, 9, 9]
    assert context.call_args_list == [call(7)] * 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("cache_mib,second_pass", [(8, False), (64, True)])
def test_rubin_fp16_second_pass_uses_device_l2(
    recorded_launcher, monkeypatch, cache_mib, second_pass
):
    monkeypatch.setattr(
        gvr, "_get_device_properties", lambda device: SimpleNamespace(L2_cache_size=cache_mib << 20)
    )
    _, compiled = recorded_launcher(torch.float16, 2048, 159, 59457)
    assert compiled.kwargs["p2"] == second_pass


@pytest.mark.cpu_only
def test_rubin_gvr_tuning_cache_and_wave(recorded_launcher: Callable) -> None:
    tuned, tuned_call = recorded_launcher(torch.bfloat16, 512, 1, 8195, npad=8256)
    original, original_call = recorded_launcher(
        torch.bfloat16, 512, 1, 8195, tuned=False, npad=8256
    )
    assert tuned is not original
    assert tuned_call.kwargs["warp_rank"] and not original_call.kwargs["warp_rank"]
    keys = list(gvr._VARLEN_CACHE_BF16)
    assert len(keys) == 2 and keys[1] == keys[0] + ("original_route",)
    assert keys[0][7] == gvr._pack_device_profile(208, 107)
    _, inside = recorded_launcher(torch.float16, 2048, 208, 8195)
    _, outside = recorded_launcher(torch.float16, 2048, 209, 8195)
    assert inside.kwargs["binproof"] and not outside.kwargs.get("binproof", False)


@pytest.mark.parametrize("dtype,n", [(torch.float16, 131075), (torch.bfloat16, 65539)])
@pytest.mark.cpu_only
def test_rubin_gvr_lowp_decode_wave(recorded_launcher, monkeypatch, dtype, n):
    route = Mock(wraps=gvr._route_16bit)
    stream = Mock(wraps=gvr._route_streaming_16bit)
    monkeypatch.setattr(gvr, "_route_16bit", route)
    monkeypatch.setattr(gvr, "_route_streaming_16bit", stream)
    tall, compile_call = recorded_launcher(dtype, 1024, 448, n, sms=212)
    assert route.call_args.args[-2:] == (212, 107)
    assert stream.call_args.args[-2:] == (212, 107)
    assert tall[0] == "main" and compile_call.args[0][0] == 256 and tall[3][0] == 4096
    short, compile_call = recorded_launcher(dtype, 1024, 64, n, sms=212)
    assert short[0] == "clus" and compile_call.kwargs["wave_sms"] == gvr.wave_sms(212, 107) == 212


@pytest.mark.parametrize("sms", [208, 212, 216])
@pytest.mark.cpu_only
def test_rubin_persistent_row_dispatch(sms):
    for dtype in (torch.float16, torch.bfloat16, torch.float32):

        def gate(rows, n, k):
            return gvr._tallws_gate(rows, n, k, sms, 107, dtype, False)

        assert gate(5 * sms, 131072, 1024)
        assert not gate(sms // 2, 131072, 1024)
        assert not gate(5 * sms, 8192, 1024)
        assert not gate(5 * sms, 131072, 1021)
        assert not gvr._tallws_gate(5 * sms, 131072, 1024, sms, 107, dtype, True)
        assert gate(5 * sms, 65551, 2048) == (dtype is not torch.bfloat16)

    # ceil(rows / rows_per_cta) first reaches 4/5 SMs at these row counts.
    first_grid = (4 * sms + 4) // 5
    for rows_per_cta in (1, 2):
        first_rows = (first_grid - 1) * rows_per_cta + 1
        assert not dispatch.use_persistent_rows(first_rows - 1, 65536, 2048, sms, "f32")
        assert dispatch.use_persistent_rows(first_rows, 65536, 2048, sms, "f32")
    # The smallest three-row grid already exceeds 3/5 SMs but is still below 4/5.
    assert dispatch.use_persistent_rows(2 * sms + 1, 65536, 2048, sms, "f32")


@pytest.mark.cpu_only
@pytest.mark.parametrize("needs_workspace", [False, True])
@pytest.mark.usefixtures("locality_api")
def test_prepared_allocates_scratch_only_for_split_launchers(monkeypatch, needs_workspace):
    kernel = Mock()
    launcher = gvr._VarlenLauncher(("main", kernel, (), ()), 1, needs_workspace)
    monkeypatch.setattr(gvr, "_varlen_launcher", lambda *a, **kw: launcher)
    monkeypatch.setattr(gvr, "workspace_bytes", lambda: 16)
    monkeypatch.setattr(gvr, "kernel_view", lambda x: x)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    zeros = Mock(side_effect=torch.zeros)
    monkeypatch.setattr(torch, "zeros", zeros)
    scores = torch.empty((2, 32), dtype=torch.float32)
    output = torch.empty((2, 512), dtype=torch.int32)
    bound = locality._Bound(scores, object(), output, 32, 1, 2, 208, 107, 1)
    assert zeros.call_count == int(needs_workspace)
    if needs_workspace:
        assert bound.workspace.numel() == 16 and bound.ws is bound.workspace
    else:
        assert bound.workspace is None and bound.ws.data_ptr() == output.data_ptr()
    bound()
    assert kernel.call_args.args[3] is bound.ws


@pytest.mark.parametrize("sms", [13, 31, 77])
@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_domain_streaming_uses_cache_and_selection_work(sms, k, dtype):
    n, rows = 8193, 7 * sms + 1
    waves = 1 if dtype == torch.float32 else k // gvr.TALL_WS_CONSUMER_THREADS
    limit = (rows - waves * sms) * n * dtype.itemsize
    for l2_bytes in (limit - 1, limit, limit + 1):
        assert locality._allow_domain_persistent_rows(dtype, k, n, rows, sms, l2_bytes) == (
            l2_bytes <= limit
        )


@pytest.mark.parametrize("regular_cluster,expected_calls", [(1, 1), (2, 1), (4, 2)])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_domain_keeps_supported_launcher_when_cache_preference_exceeds_cluster_limit(
    monkeypatch, regular_cluster, expected_calls
):
    regular = gvr._VarlenLauncher(("reg", Mock(), ()), regular_cluster)
    fallback = gvr._VarlenLauncher(("main", Mock(), (), ()), 1)
    route = Mock(side_effect=[regular, fallback])
    monkeypatch.setattr(gvr, "_varlen_launcher", route)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    scores = torch.empty(1, dtype=torch.float16).expand(16, 1024)
    out = torch.empty(1, dtype=torch.int32).expand(16, 512)
    bound = locality._Bound(
        scores,
        object(),
        out,
        1024,
        1,
        32,
        16,
        107,
        1,
        domain_sms=8,
        domain_cluster_limit=2,
        allow_persistent_rows=False,
    )
    assert bound.launcher is (regular if expected_calls == 1 else fallback)
    assert route.call_count == expected_calls
    assert route.call_args_list[0].kwargs["domain_persistent_rows"] is False
    if expected_calls == 2:
        assert route.call_args_list[1].kwargs.get("domain_persistent_rows") is None


@pytest.mark.parametrize(
    "rows,domain_sms,expected_grid",
    [
        (512, 92, 86),
        (511, 64, 64),
        (17, 48, 17),
        (1024, None, 205),
    ],
)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_persistent_launch_uses_assigned_resources(monkeypatch, rows, domain_sms, expected_grid):
    pytest.importorskip("cutlass.cute")
    kernel = Mock()
    monkeypatch.setattr(gvr._tallws(), "get_compiled__tallws", lambda *a, **kw: kernel)
    launcher = gvr._VarlenLauncher(
        gvr._tallws_launcher(1024, 131072, 1024, 1, 0, 208, torch.float16), 1
    )
    monkeypatch.setattr(gvr, "_varlen_launcher", lambda *a, **kw: launcher)
    monkeypatch.setattr(gvr, "workspace_bytes", lambda: 16)
    monkeypatch.setattr(gvr, "kernel_view", lambda x: x)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    scores = torch.empty(1, dtype=torch.float16).expand(rows, 131072)
    out, lengths = torch.empty(1).expand(rows, 1024), object()
    bound = locality._Bound(
        scores, lengths, out, 131072, 1, 1024, 208, 107, 1, domain_sms=domain_sms
    )
    bound()
    assert kernel.call_args.args[:6] == (scores, out, lengths, expected_grid, 131072, rows)


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_long_row_streaming_options(recorded_launcher, sms):
    for rows, block in ((sms, 1024), (sms + 1, 512), (2 * sms, 512)):
        launcher, compiled = recorded_launcher(torch.float32, 1024, rows, 131075, sms=sms)
        assert launcher[0] == "main" and compiled.args[0][0] == block
        assert launcher[3][0] == 2048 and compiled.kwargs["l2ef"]
        assert compiled.kwargs["envf"] and launcher[2][6] > 0

    for k in (512, 1024):
        launcher, compiled = recorded_launcher(torch.float32, k, sms // 2, 262127, sms=sms)
        assert launcher[0] == "clus" and compiled.args[0][4] == 2
        assert compiled.kwargs["envf"] and launcher[2][5] > 0


@pytest.mark.parametrize(
    "dtype,k,rows,n",
    [
        (torch.float32, 512, 48, 131075),
        (torch.float32, 1024, 96, 131075),
        (torch.float16, 512, 63, 131075),
        (torch.float16, 1024, 63, 262127),
        (torch.bfloat16, 512, 39, 65538),
        (torch.bfloat16, 1024, 39, 65539),
        (torch.bfloat16, 2048, 48, 65551),
        (torch.bfloat16, 512, 9, 131075),
        (torch.bfloat16, 1024, 6, 262127),
        (torch.bfloat16, 2048, 6, 163775),
        (torch.float16, 512, 255, 262127),
        (torch.float16, 512, 318, 145612),
        (torch.float16, 512, 15, 262127),
        (torch.float16, 1024, 15, 262127),
        (torch.float16, 2048, 33, 163775),
        (torch.float16, 2048, 126, 131087),
        (torch.float32, 2048, 6, 131087),
        (torch.float32, 1024, 6, 262127),
        (torch.float32, 1024, 12, 262127),
        (torch.float32, 1024, 132, 65539),
        (torch.float32, 512, 384, 98304),
        (torch.float32, 1024, 96, 24576),
        (torch.float16, 512, 513, 32771),
        (torch.float16, 1024, 513, 32771),
        (torch.float16, 2048, 513, 32783),
        (torch.bfloat16, 512, 63, 16387),
        (torch.bfloat16, 1024, 63, 32771),
        (torch.bfloat16, 2048, 63, 49664),
        (torch.float32, 1024, 1023, 8195),
        (torch.float32, 1024, 639, 12291),
    ],
)
@_rubin_gpu
def test_rubin_sampling_envelope_graph(dtype, k, rows, n):
    cr, next_n = 4, 3
    x = torch.empty((rows, (n + 7) // 8 * 8), dtype=dtype, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows // next_n,), n * cr, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")

    def run():
        gvr.run_varlen(x, lengths, out, next_n=next_n, compress_ratio=cr, max_seq_len=n * cr)

    valid = [(0, k - 1, n // 2 + 3, n)[i % 4] for i in range(len(lengths))]
    _check_replay(run, x, lengths, out, n, cr, next_n=next_n, replay_lengths=valid)


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.parametrize("k,rows,n", [(512, 16, 262127), (1024, 16, 262127), (2048, 32, 163775)])
@pytest.mark.cpu_only
def test_rubin_fp16_split_sampling_envelope(recorded_launcher, sms, k, rows, n):
    launcher, compiled = recorded_launcher(torch.float16, k, rows, n, sms=sms)
    pre, sampling = launcher[2:]
    parts, samples, target, slab_vectors, stride, kth_rank = pre[5:]
    assert launcher[0] == "main" and compiled.kwargs["envf"]
    assert parts == sms // rows and compiled.args[0][-1] == parts
    assert slab_vectors == ((n >> 3) + parts - 1) // parts
    assert 0 < kth_rank <= target <= samples * 8
    assert samples * stride <= n // 8 < (samples + 1) * stride
    assert sampling[0] >= k


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_fp16_sampling_wave_boundary(recorded_launcher, sms):
    n = 131075
    for rows in (sms, 2 * sms, 2 * sms + 1):
        launcher, compiled = recorded_launcher(torch.float16, 1024, rows, n, sms=sms)
        assert launcher[0] == "main"
        assert compiled.kwargs["envf"] and launcher[2][6] > 0
        assert compiled.kwargs["p2"] == (rows > 2 * sms)
        if rows > 2 * sms:
            assert compiled.kwargs["env_first"] is False


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_bf16_successor_prefetch(recorded_launcher, sms):
    for rows, expected in ((512, 0), (1024, 4 * sms)):
        launcher, compiled = recorded_launcher(torch.bfloat16, 2048, rows, 4111, sms=sms)
        assert launcher[0] == "reg" and compiled.kwargs["code_radix"]
        assert compiled.kwargs.get("succ_la", 0) == expected


@pytest.mark.parametrize("sms,capacity", [(208, 67), (216, 68), (216, 0)])
@pytest.mark.cpu_only
def test_rubin_fp16_three_rank_wave(recorded_launcher, monkeypatch, sms, capacity):
    query = Mock(return_value=capacity)
    monkeypatch.setattr(gvr, "cluster_capacity", query)
    for k, n in ((512, 32771), (1024, 49152), (2048, 65551)):
        for rows in {sms // 4, sms // 4 + 1, max(1, capacity), max(1, capacity + 1), sms // 3 + 1}:
            _, compiled = recorded_launcher(torch.float16, k, rows, n, sms=sms)
            three_ranks = compiled.kwargs.get("clus") == 3
            assert three_ranks == (sms < 4 * rows and rows <= capacity)
            if three_ranks:
                block, vectors = compiled.args[0][:2]
                assert block == 1024 and gvr._row_window_16bit(block, vectors, 3) >= n
    query.assert_any_call(0, 3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.cpu_only
def test_rubin_lowp_streaming_survivors(recorded_launcher, dtype):
    launcher, compiled = recorded_launcher(dtype, 1024, 256, 131075)
    assert launcher[0] == "main"
    assert compiled.kwargs["warp_rank"] and compiled.kwargs["l2ef"]
    assert compiled.kwargs["staged_k"] == 1024
    if dtype == torch.float16:
        assert not compiled.kwargs["p2"]


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_bf16_long_streaming_cache_policy(recorded_launcher, sms):
    for rows, n, expected in (
        (4 * sms, 65551, False),
        (4 * sms + 1, 65551, True),
        (5 * sms, 32783, False),
    ):
        launcher, compiled = recorded_launcher(torch.bfloat16, 2048, rows, n, sms=sms)
        assert launcher[0] == "main"
        assert compiled.kwargs.get("l2ef", False) is expected


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("k,q,next_n,cr", [(512, 1, 1, 4), (1024, 3, 3, 1), (2048, 2, 5, 4)])
@_rubin_gpu
def test_rubin_complement_graph(k, q, next_n, cr, dtype):
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    requests = (sms + next_n - 1) // next_n
    n = k + q
    x = torch.empty((requests * next_n, (n + 7) // 8 * 8), device="cuda", dtype=dtype)
    _fill(x, n)
    lengths = torch.full((requests,), n * cr, dtype=torch.int32, device="cuda")
    out = torch.empty((len(x), k), dtype=torch.int32, device="cuda")
    _check_replay(
        lambda: gvr.run_varlen(
            x, lengths, out, next_n=next_n, max_seq_len=n * cr, compress_ratio=cr
        ),
        x,
        lengths,
        out,
        n,
        cr,
        next_n=next_n,
        replay_lengths=[(0, k - 1, k, n)[i % 4] for i in range(requests)],
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@_rubin_gpu
def test_rubin_complement_ties_and_nans(dtype):
    rows = torch.cuda.get_device_properties(0).multi_processor_count
    k, n = 512, 515
    x = torch.zeros((rows, 520), device="cuda", dtype=dtype)
    x[:, :2] = -torch.inf
    x[:, 2:4] = torch.nan
    x[:, k : k + 2] = torch.inf
    x[:, k + 2] = -torch.abs(x[:, 2])
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    gvr.run_varlen(x, lengths, out, max_seq_len=n)
    ordered = out.sort(dim=1).values
    assert ((ordered[:, 0] >= 0) & (ordered[:, -1] < n)).all()
    assert (ordered[:, 1:] > ordered[:, :-1]).all()
    got = x.gather(1, out.long()).sort(dim=1).values
    want = x[:, :n].topk(k).values.sort(dim=1).values
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("k,n", [(512, 4099), (1024, 32771)])
@pytest.mark.cpu_only
def test_rubin_bounded_register_prefetch(recorded_launcher, k, n):
    for tuned in (True, False):
        _, compiled = recorded_launcher(torch.float32, k, 4, n, tuned=tuned)
        assert compiled.kwargs.get("early_pf", False) == tuned


@pytest.mark.parametrize(
    "k,n,rows,cluster",
    [
        (512, 16387, 16, 8),
        (1024, 32771, 32, 4),
        (2048, 32783, 8, 8),
        (512, 65538, 16, 8),
        (1024, 131075, 16, 8),
        (2048, 131087, 4, 16),
        (512, 65538, 32, 4),
        (1024, 65539, 32, 4),
        (1024, 262127, 4, 16),
        (2048, 163775, 8, 16),
        (512, 32771, 64, 3),
        (1024, 32771, 64, 3),
        (2048, 49664, 64, 3),
    ],
)
@pytest.mark.cpu_only
def test_rubin_bf16_radix_cluster(recorded_launcher, k, n, rows, cluster):
    launcher, compiled = recorded_launcher(torch.bfloat16, k, rows, n)
    assert launcher[0] == "reg" and launcher.cluster_size == cluster
    assert compiled.kwargs["dtype"] == "bf16" and compiled.kwargs["code_radix"]
    block, vpt = compiled.args[0][:2]
    assert 4 * cluster * block * vpt + block >= n


@pytest.mark.parametrize("sms,four,three", [(208, 50, 65), (216, 52, 68)])
@pytest.mark.cpu_only
def test_rubin_bf16_three_rank_capacity(monkeypatch, sms, four, three):
    monkeypatch.setattr(
        gvr, "cluster_capacity", lambda device, ranks: {3: three, 4: four}.get(ranks, 0)
    )
    for n in (16383, 16384, 32771, 49664, 49665):
        for rows in (four, four + 1, three, three + 1):
            plan = dispatch.bf16_radix_cluster(rows, n, 1024, sms, 0)
            assert bool(plan and plan[2] == 3) == (four < rows <= three and 16384 <= n <= 49664)


@pytest.mark.parametrize("k,n", [(512, 16387), (1024, 16387), (2048, 16399)])
@pytest.mark.cpu_only
def test_rubin_bf16_single_cta_window_keeps_partitioned_output(recorded_launcher, k, n):
    _, compiled = recorded_launcher(torch.bfloat16, k, 64, n, sms=216)
    assert compiled.kwargs["pcw"] and compiled.kwargs["parts"] == 2


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_fp32_resident_register_rows(recorded_launcher, sms):
    for n in (8192, 8195, 11023, 12291):
        stride = (n + 63) // 64 * 64 + 64
        plan, call = recorded_launcher(torch.float32, 1024, 4 * sms, n, sms=sms, npad=stride)
        block, _, min_blocks = call.args[0][:3]
        assert plan[0] == "reg" and (block, min_blocks) == (512, 2)
        assert call.kwargs["warp_rank"] and call.kwargs["static_npad"] == stride
    assert dispatch.select_tuning(4 * sms, 12292, 1024, sms, 107) is None


@pytest.mark.parametrize("k,n,cluster,capacity", [(512, 65538, 4, 49), (1024, 262127, 16, 8)])
@pytest.mark.cpu_only
def test_rubin_bf16_extended_register_capacity(
    recorded_launcher, monkeypatch, k, n, cluster, capacity
):
    query = Mock(return_value=capacity)
    monkeypatch.setattr(gvr, "cluster_capacity", query)
    for rows in (capacity, capacity + 1):
        _, compiled = recorded_launcher(torch.bfloat16, k, rows, n)
        selected = (
            compiled.kwargs.get("code_radix", False) and compiled.kwargs.get("clus") == cluster
        )
        assert selected == (rows <= capacity)
    query.assert_any_call(0, cluster)


@pytest.mark.cpu_only
def test_rubin_gvr_fp32_launch_staging(recorded_launcher):
    for tuned, size in [(False, 28672), (True, 32768)]:
        launcher, compiled = recorded_launcher(torch.float32, 1024, 64, 16384, tuned=tuned)
        assert launcher[0] == "reg" and bool(compiled.kwargs.get("stage_output")) == tuned
        assert launcher[2][-1] == size


@pytest.mark.parametrize(
    "k,n,rows,region,family,block",
    [
        (2048, 131087, 256, "main", "main", 512),
        (2048, 163775, 256, "main", "main", 512),
        (2048, 16399, 4, "reg", "reg", 1024),
        (2048, 24575, 8, "reg", "reg", 1024),
        (2048, 24576, 8, None, "reg_clus", 1024),
        (1024, 32771, 74, "main", "reg_clus", 1024),
        (1024, 32771, 75, "main", "reg_clus", 1024),
        (1024, 32771, 106, "main", "reg_clus", 1024),
        (1024, 32771, 107, "main", "main", 1024),
        (1024, 32771, 130, "main", "main", 1024),
        (1024, 32771, 131, "main", "main", 1024),
    ],
)
@pytest.mark.cpu_only
def test_rubin_gvr_fp32_region_on_212_sms(recorded_launcher, k, n, rows, region, family, block):
    tuning = dispatch.select_tuning(rows, n, k, 212, 107)
    assert (tuning.family if tuning else None) == region
    launcher, compiled = recorded_launcher(torch.float32, k, rows, n, sms=212)
    assert launcher[0] == family
    assert compiled.args[0][0] == block
    if family == "reg":
        assert compiled.args[0][7] == (2048 if k == 1024 else 1024)


@pytest.mark.parametrize(
    "rows,n,k,block",
    [(192, 196608, 512, 1024), (384, 98304, 512, 512), (768, 196608, 1024, 1024)],
)
@pytest.mark.cpu_only
def test_rubin_fp32_streaming_partial_wave(recorded_launcher, rows, n, k, block):
    launcher, compiled = recorded_launcher(torch.float32, k, rows, n)
    assert launcher[0] == "main" and compiled.args[0][0] == block
    assert launcher[3][0] >= 2 * k


@pytest.mark.cpu_only
@pytest.mark.parametrize("width,expected_block", [(16384, 256), (32768, 1024)])
def test_rubin_wide_cta_guard_with_blackwell_options(
    recorded_launcher, monkeypatch, width, expected_block
):
    def route(rows, n, npad, k, sms, sm, **kwargs):
        plan = gvr.route_streaming(rows, n, npad, k, True, sms, sm)
        plan["tpl"] = (256, 4, 4, 256, 2, False, False)
        plan["rt"]["R"] = 1
        plan.update(_rubin_tuning=True, _rubin_blackwell_options=True)
        return plan

    monkeypatch.setattr(gvr, "_route_fp32_varlen", route)
    launcher, compiled = recorded_launcher(torch.float32, 512, 216, width, wide=True)
    assert launcher[0] == "main"
    assert compiled.args[0][0] == expected_block


@pytest.mark.parametrize("cache_mib,evict", [(0, False), (60, False), (120, True), (240, True)])
@pytest.mark.cpu_only
def test_rubin_fp32_streaming_cache_capacity(recorded_launcher, monkeypatch, cache_mib, evict):
    def properties(device):
        assert device == 3
        return SimpleNamespace(L2_cache_size=cache_mib << 20)

    monkeypatch.setattr(gvr, "_get_device_properties", properties)
    _, compiled = recorded_launcher(torch.float32, 512, 256, 131075, device_index=3)
    assert bool(compiled.kwargs.get("l2ef")) == evict


@pytest.mark.parametrize("sms", [208, 212, 216])
@pytest.mark.cpu_only
def test_rubin_fp32_register_cluster_wave(recorded_launcher, sms):
    cluster, compiled = recorded_launcher(torch.float32, 1024, sms // 2, 32771, sms=sms)
    assert cluster[0] == "reg_clus" and compiled.kwargs["fused_scan_fp32"]
    streaming, _ = recorded_launcher(torch.float32, 1024, sms // 2 + 1, 32771, sms=sms)
    assert streaming[0] == "main"


@pytest.mark.parametrize("sms", [208, 212, 216])
@pytest.mark.cpu_only
def test_rubin_fp32_long_row_wave_boundaries(recorded_launcher, sms):
    for rows in (sms, 2 * sms):
        launcher, compiled = recorded_launcher(torch.float32, 2048, rows, 131087, sms=sms)
        assert launcher[0] == "tallws" and compiled.args == ("f32", 2048)
        assert compiled.kwargs["rubin_reservations"] is True
        assert launcher[2][0] == sms
    launcher, compiled = recorded_launcher(torch.float32, 2048, sms + 1, 131087, sms=sms)
    assert launcher[0] == "main" and compiled.args[0][0] == 512
    assert launcher[3][0] == 3072 and compiled.kwargs["l2ef"]
    short, _ = recorded_launcher(torch.float32, 2048, sms + 1, 131071, sms=sms)
    assert short[3][0] == 4096
    tuning = dispatch.select_tuning(2 * sms + 1, 131087, 2048, sms, 107)
    assert tuning is not None and tuning.family == "blackwell_options"


@pytest.mark.parametrize("dtype,tag", [(torch.float16, "f16"), (torch.bfloat16, "bf16")])
@pytest.mark.cpu_only
def test_rubin_lowp_tallws_reservations(recorded_launcher, dtype, tag):
    launcher, compiled = recorded_launcher(dtype, 512, 3 * 208, 131072)
    assert launcher[0] == "tallws" and compiled.args == (tag, 512)
    assert compiled.kwargs["rubin_reservations"] is True


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("domain_first", [True, False])
@pytest.mark.cpu_only
def test_domain_and_full_device_can_cache_different_launchers(
    recorded_launcher, dtype, domain_first
):
    for in_domain in (domain_first, not domain_first):
        mode = False if in_domain else None
        launcher, compiled = recorded_launcher(
            dtype, 512, 3 * 208, 131072, domain_persistent_rows=mode
        )
        if in_domain:
            assert launcher[0] == "main" and compiled.kwargs["lane_reservations"]
        else:
            assert launcher[0] == "tallws"


@pytest.mark.parametrize("domain_first", [True, False])
@pytest.mark.cpu_only
def test_domain_main_reservations_do_not_change_full_device_main(recorded_launcher, domain_first):
    for in_domain in (domain_first, not domain_first):
        mode = True if in_domain else None
        launcher, compiled = recorded_launcher(
            torch.float16, 512, 512, 65538, domain_persistent_rows=mode
        )
        assert launcher[0] == "main"
        assert compiled.kwargs.get("lane_reservations", False) == in_domain


@pytest.mark.cpu_only
def test_regular_compile_cache_separates_domain_reservations(monkeypatch):
    pytest.importorskip("cutlass.cute")
    dev = gvr._device()
    compiler = Mock(side_effect=lambda *args, **kwargs: object())
    monkeypatch.setattr(dev.cute, "compile", compiler)
    monkeypatch.setattr(dev, "_COMPILE_CACHE", {})
    tpl = (256, 8, 4, 256, 2, False, False, 1, 0, 1)
    common = dict(dtype="f16", hint_free=True)
    full = dev.get_compiled(tpl, **common)
    domain = dev.get_compiled(tpl, lane_reservations=True, **common)
    assert domain is not full
    assert dev.get_compiled(tpl, lane_reservations=True, **common) is domain
    assert dev.get_compiled(tpl, **common) is full
    assert [c.args[0].lane_reservations for c in compiler.call_args_list] == [False, True]


@pytest.mark.cpu_only
def test_tallws_cache_separates_reservation_policy(monkeypatch):
    pytest.importorskip("cutlass.cute")
    tall = gvr._tallws()
    compiler = Mock(side_effect=lambda *args, **kw: object())
    monkeypatch.setattr(tall.cute, "compile", compiler)
    monkeypatch.setattr(tall, "_TALLWS_CACHE", {})
    default = tall.get_compiled__tallws("f32", 512)
    rubin = tall.get_compiled__tallws("f32", 512, rubin_reservations=True)
    assert rubin is not default
    assert tall.get_compiled__tallws("f32", 512, rubin_reservations=False) is default
    assert tall.get_compiled__tallws("f32", 512, rubin_reservations=True) is rubin
    assert [c.args[0].rubin_reservations for c in compiler.call_args_list] == [False, True]


@_rubin_gpu
def test_rubin_tallws_dense_retry_and_sparse_rows():
    tall = gvr._tallws()
    k, n = 512, 32768
    x = torch.zeros((3, n), device="cuda", dtype=torch.float32)
    x[0].fill_(1)  # All n scores survive, exceeding the shared staging capacity.
    # The ladder samples eight scores every 256 elements. Only 128 scores pass
    # its high threshold, forcing a retry from global memory to fill K slots.
    x[1, ::256] = 4
    x[2] = torch.arange(n, device=x.device)
    lengths = torch.full((len(x),), n, dtype=torch.int32, device=x.device)
    out = torch.full((len(x), k), -1, dtype=torch.int32, device=x.device)
    kernel = tall.get_compiled__tallws("f32", k, rubin_reservations=True)
    kernel(x, out, lengths, 1, n, len(x), *tall.WS_LADDER[k])
    _check_exact(x, out, [n] * len(x))


@pytest.mark.cpu_only
def test_rubin_gvr_pcw_alignment_policy() -> None:
    assert gvr.PCW_VECTOR_ELEMENTS == 4 and gvr.PCW_API_ROW_ELEMENTS == 8
    for n in (2048, 2049):
        for npad in (2052, 2056, 2112):
            tuning = dispatch.select_lowp_tuning(1, n, npad, 512, 208, 107)
            assert tuning.pcw_aligned == (npad == 2112 or (n > 2048 and npad == 2056))


@pytest.mark.cpu_only
def test_rubin_gvr_main_runtime_override(recorded_launcher: Callable) -> None:
    launcher, _ = recorded_launcher(torch.float32, 512, 4, 262127)
    assert launcher[0] == "main"
    assert launcher[2][5] == 16  # Runtime R.
    assert launcher[3][2] == 1024  # amin_num * K / 2, not just the intermediate override.


def _test_executor() -> locality.LocalityDomainExecutor:
    executor = locality.LocalityDomainExecutor.__new__(locality.LocalityDomainExecutor)
    executor.device = 0
    executor.closed = False
    executor.physical_sm_count = 208
    executor.coscheduled_sm_count = 4
    executor.backfill_applied = False
    executor.domains = [
        locality._Domain(i, 4, f"context{i}", f"stream{i}", Mock()) for i in range(2)
    ]
    return executor


@pytest.mark.parametrize("failure", ["synchronize", "stream", "context"])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_executor_cleanup_retry(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    executor = _test_executor()
    success = (cuda.CUresult.CUDA_SUCCESS,)
    failure_status = (cuda.CUresult.CUDA_ERROR_UNKNOWN,)
    sync = Mock(
        side_effect=[failure_status, success] if failure == "synchronize" else None,
        return_value=success,
    )
    stream = Mock(
        side_effect=[failure_status, success] if failure == "stream" else None, return_value=success
    )
    context = Mock(
        side_effect=[failure_status, success] if failure == "context" else None,
        return_value=success,
    )
    monkeypatch.setattr(cuda, "cuStreamSynchronize", sync)
    monkeypatch.setattr(cuda, "cuStreamDestroy", stream)
    monkeypatch.setattr(cuda, "cuGreenCtxDestroy", context)
    with pytest.raises(locality._CudaError):
        executor.close()
    assert executor.closed
    assert sync.call_count == stream.call_count == 2
    assert context.call_count == (1 if failure == "stream" else 2)
    if failure == "context":
        assert len(executor.domains) == 1
        assert executor.domains[0].driver_stream is None
    for operation in (sync, stream, context):
        operation.side_effect = None
    executor.close()
    assert not executor.domains
    assert stream.call_count == (3 if failure == "stream" else 2)
    assert sync.call_count == (3 if failure == "stream" else 2)
    assert context.call_count == (3 if failure == "context" else 2)
    calls = (sync.call_count, stream.call_count, context.call_count)
    executor.close()
    assert calls == (sync.call_count, stream.call_count, context.call_count)


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_prepared_cleanup_after_sync_error(
    monkeypatch: pytest.MonkeyPatch, owned: bool
) -> None:
    executor = _test_executor()
    close = Mock(side_effect=executor.domains.clear)
    monkeypatch.setattr(executor, "close", close)
    prepared = locality.PreparedRowTopK.__new__(locality.PreparedRowTopK)
    prepared.device, prepared.executor, prepared.owns_executor = 0, executor, owned
    prepared.closed, prepared.parts = False, [object()]
    error = RuntimeError("synchronization failed")
    sync = Mock(side_effect=[error, None])
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    with pytest.raises(RuntimeError) as raised:
        prepared.close()
    assert raised.value is error
    assert close.call_count == int(owned)
    assert prepared.closed and len(prepared.parts) == 1
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    with pytest.raises(RuntimeError, match="closed"):
        prepared()
    prepared.close()
    assert not prepared.parts and sync.call_count == 2
    assert close.call_count == int(owned)


@pytest.mark.parametrize(
    "status_name",
    [
        "CUDA_SUCCESS",
        "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION",
        "CUDA_ERROR_INVALID_VALUE",
        "CUDA_ERROR_NOT_SUPPORTED",
        "CUDA_ERROR_UNKNOWN",
    ],
)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_backfill_split(
    monkeypatch: pytest.MonkeyPatch, status_name, mock_domain_api
) -> None:
    status = getattr(cuda.CUresult, status_name)
    executor = _test_executor()

    def resource(count):
        return SimpleNamespace(sm=SimpleNamespace(smCount=count, smCoscheduledAlignment=4))

    plain, filled = [resource(92), resource(92)], [resource(104), resource(104)]
    remainder, rest = resource(24), resource(0)
    params = [SimpleNamespace(smCount=0, flags=2) for _ in plain]
    monkeypatch.setattr(
        cuda,
        "cuDeviceGetDevResource",
        Mock(return_value=(cuda.CUresult.CUDA_SUCCESS, resource(208))),
    )
    split = Mock(
        return_value=(status, filled, rest) if status == cuda.CUresult.CUDA_SUCCESS else (status,)
    )
    monkeypatch.setattr(cuda, "cuDevSmResourceSplit", split)
    if status == cuda.CUresult.CUDA_ERROR_UNKNOWN:
        with pytest.raises(locality._CudaError):
            executor._try_backfill(plain, remainder, params)
    else:
        actual, remaining = executor._try_backfill(plain, remainder, params)
        applied = status == cuda.CUresult.CUDA_SUCCESS
        assert actual is (filled if applied else plain)
        assert remaining is (rest if applied else remainder)
        assert executor.backfill_applied == applied
    assert [p.smCount for p in params] == [104, 104]
    assert all(
        p.flags & int(cuda.CUdevSmResourceGroup_flags.CU_DEV_SM_RESOURCE_GROUP_BACKFILL)
        for p in params
    )
    assert split.call_count == 1


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_locality_backfill_conserves_queried_root(monkeypatch, mock_domain_api):
    executor = _test_executor()
    assert executor.physical_sm_count == 208

    def resource(count):
        return SimpleNamespace(sm=SimpleNamespace(smCount=count, smCoscheduledAlignment=4))

    plain, filled = [resource(80), resource(80)], [resource(96), resource(96)]
    remainder, rest = resource(32), resource(0)
    params = [SimpleNamespace(smCount=0, flags=2) for _ in plain]
    success = cuda.CUresult.CUDA_SUCCESS
    monkeypatch.setattr(cuda, "cuDeviceGetDevResource", lambda *_: (success, resource(192)))
    monkeypatch.setattr(cuda, "cuDevSmResourceSplit", lambda *_: (success, filled, rest))
    actual, remaining = executor._try_backfill(plain, remainder, params)
    assert actual is filled and remaining is rest and executor.backfill_applied


class _HostTensor(torch.Tensor):
    """CPU storage for prepared-API validation tests; all CUDA operations are mocked."""

    @property
    def is_cuda(self) -> bool:
        return True

    def get_device(self) -> int:
        return 0


@pytest.fixture
def host_preparation(monkeypatch: pytest.MonkeyPatch, locality_api):
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(
            major=10, minor=7, multi_processor_count=208, L2_cache_size=120 << 20
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: Mock())
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(locality, "_allocation_rows", lambda *_: (4, 4))
    monkeypatch.setattr(locality, "choose_locality", lambda *args, **kwargs: True)
    bound = Mock(
        side_effect=lambda *args, **kwargs: SimpleNamespace(cluster_size=1, launcher=("reg",))
    )
    monkeypatch.setattr(locality, "_Bound", bound)
    x = torch.empty((8, 32), dtype=torch.float16).as_subclass(_HostTensor)
    lengths = torch.full((8,), 32, dtype=torch.int32).as_subclass(_HostTensor)
    output = torch.empty((8, 512), dtype=torch.int32).as_subclass(_HostTensor)
    return x, lengths, output, bound


@pytest.mark.parametrize(
    "status_name,operation",
    [
        ("CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION", "split SM resources"),
        ("CUDA_ERROR_UNKNOWN", "split SM resources"),
        ("CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION", "green context"),
    ],
)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_implicit_split_fallback(
    host_preparation, monkeypatch, status_name, operation
) -> None:
    status = getattr(cuda.CUresult, status_name)
    x, lengths, output, bound = host_preparation
    error = locality._CudaError(status, operation)
    monkeypatch.setattr(locality, "LocalityDomainExecutor", Mock(side_effect=error))
    if (
        operation == "split SM resources"
        and status == cuda.CUresult.CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION
    ):
        prepared = locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, co_local=True)
        assert prepared.mode == "tuned" and prepared.executor is None
        assert not prepared.owns_executor and bound.call_count == 1
        prepared.close()
    else:
        with pytest.raises(locality._CudaError) as raised:
            locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, co_local=True)
        assert raised.value is error and bound.call_count == 0


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_bound_compile_failure_closes_owned_executor(host_preparation, monkeypatch):
    DSLRuntimeError = pytest.importorskip("cutlass.base_dsl.common").DSLRuntimeError

    x, lengths, output, bound = host_preparation
    executor = _test_executor()
    success = (cuda.CUresult.CUDA_SUCCESS,)
    monkeypatch.setattr(cuda, "cuStreamSynchronize", Mock(return_value=success))
    destroy_stream = Mock(return_value=success)
    destroy_context = Mock(side_effect=[(cuda.CUresult.CUDA_ERROR_UNKNOWN,), success, success])
    monkeypatch.setattr(cuda, "cuStreamDestroy", destroy_stream)
    monkeypatch.setattr(cuda, "cuGreenCtxDestroy", destroy_context)
    monkeypatch.setattr(locality, "LocalityDomainExecutor", Mock(return_value=executor))
    failure = DSLRuntimeError("bound compilation failed")
    bound.side_effect = failure
    with pytest.raises(DSLRuntimeError) as caught:
        locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, co_local=True)
    assert caught.value is failure
    retry = caught.value.__cause__
    assert isinstance(retry, locality.LocalityCleanupError) and retry.executor is executor
    assert [d.ordinal for d in executor.domains] == [1]
    retry.executor.close()
    assert not executor.domains and destroy_stream.call_count == 2
    assert destroy_context.call_args_list == [call("context1"), call("context0"), call("context1")]


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_preparation_alignment(host_preparation) -> None:
    x, lengths, output, bound = host_preparation
    shifted = (
        torch.empty(output.numel() + 1, dtype=torch.int32)[1:]
        .view_as(output)
        .as_subclass(_HostTensor)
    )
    assert shifted.is_contiguous() and shifted.data_ptr() % 16
    with pytest.raises(ValueError, match="Output base"):
        locality.PreparedRowTopK(x, lengths, shifted, max_seq_len=32, co_local=False)
    assert bound.call_count == 0
    prepared = locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, co_local=False)
    assert prepared.mode == "tuned"
    prepared.close()


@pytest.mark.parametrize(
    "options", [{}, {"co_local": None}, {"co_local": False}, {"co_local": True}]
)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_probe_semantics(host_preparation, monkeypatch, options) -> None:
    x, lengths, output, _ = host_preparation
    probe = Mock(return_value=None)
    create = Mock(side_effect=AssertionError("must not create resources"))
    monkeypatch.setattr(locality, "_allocation_rows", probe)
    monkeypatch.setattr(locality, "LocalityDomainExecutor", create)
    prepared = locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, **options)
    assert prepared.mode == "tuned" and not prepared.locality_allocation
    assert probe.call_count == int(options.get("co_local") is True)
    create.assert_not_called()
    prepared.close()


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_prepared_rejects_unsupported_architecture_before_binding(host_preparation, monkeypatch):
    x, lengths, output, bound = host_preparation
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(
            major=10, minor=8, multi_processor_count=208, L2_cache_size=120 << 20
        ),
    )
    probe, initialize = Mock(), Mock()
    monkeypatch.setattr(locality, "_allocation_rows", probe)
    monkeypatch.setattr(torch.cuda, "init", initialize)
    with pytest.raises(ValueError, match="supported GPU architecture"):
        locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, co_local=True)
    with pytest.raises(ValueError, match="SM107"):
        locality.LocalityDomainExecutor()
    bound.assert_not_called()
    probe.assert_not_called()
    initialize.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_prepared_single_row_retains_padded_pitch(host_preparation):
    _, lengths, _, bound = host_preparation
    x = torch.empty((1, 32), dtype=torch.float16)[:, :17].as_subclass(_HostTensor)
    output = torch.empty((1, 512), dtype=torch.int32).as_subclass(_HostTensor)
    prepared = locality.PreparedRowTopK(x, lengths[:1], output, max_seq_len=17)
    physical = bound.call_args.args[0]
    assert physical.shape == (1, 32) and physical.data_ptr() == x.data_ptr()
    assert bound.call_args.args[3] == 17
    prepared.close()


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_prepared_rejects_output_in_physical_row_padding(host_preparation):
    _, lengths, _, bound = host_preparation
    arena = torch.empty(8192, dtype=torch.uint8)
    x = arena[:4096].view(torch.float16).view(1, 2048)[:, :17].as_subclass(_HostTensor)
    output = arena[1024:3072].view(torch.int32).view(1, 512).as_subclass(_HostTensor)
    with pytest.raises(ValueError, match="overlap"):
        locality.PreparedRowTopK(x, lengths[:1], output, max_seq_len=17)
    bound.assert_not_called()


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.cpu_only
def test_prepared_truncated_padding_raises_value_error(host_preparation, dtype):
    _, lengths, output, bound = host_preparation
    # Logical rows fit, but the final padded row extends beyond its storage.
    x = torch.empty(72, dtype=dtype).as_strided((2, 32), (40, 1)).as_subclass(_HostTensor)
    with pytest.raises(ValueError, match="storage too small"):
        locality.PreparedRowTopK(x, lengths[:2], output[:2], max_seq_len=32)
    bound.assert_not_called()


@pytest.mark.cpu_only
def test_prepared_preserves_runtime_failure(host_preparation, monkeypatch):
    x, lengths, output, bound = host_preparation

    def fail(*args, **kwargs):
        assert kwargs["error_type"] is ValueError
        raise RuntimeError("runtime failure")

    monkeypatch.setattr(gvr, "_decode_view", fail)
    with pytest.raises(RuntimeError, match="runtime failure"):
        locality.PreparedRowTopK(x, lengths, output, max_seq_len=32)
    bound.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_prepared_policy_precheck_avoids_driver_scan(host_preparation, monkeypatch):
    x, lengths, output, bound = host_preparation
    probe = Mock(side_effect=AssertionError("ineligible workloads must not query ownership"))
    monkeypatch.setattr(locality, "_allocation_rows", probe)
    monkeypatch.setattr(locality, "choose_locality", lambda *args, **kwargs: None)
    prepared = locality.PreparedRowTopK(x, lengths, output, max_seq_len=32, co_local=True)
    assert prepared.mode == "tuned" and not prepared.locality_allocation
    assert bound.call_count == 1
    probe.assert_not_called()
    prepared.close()


@pytest.mark.parametrize(
    "query", ["first", "row_start", "last_byte", "interior", "domain_count", "granularity"]
)
@pytest.mark.parametrize("exception", [TypeError, RuntimeError])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_optional_driver_query(monkeypatch, query, exception):
    x = torch.empty((2, 32), dtype=torch.float32)
    start = x.data_ptr()
    stride = x.stride(0) * x.element_size()
    success = cuda.CUresult.CUDA_SUCCESS
    calls = 0

    def ordinal(attr, ptr):
        nonlocal calls
        calls += 1
        if (
            (query == "first" and calls == 1)
            or (query == "row_start" and ptr == start + stride)
            or (query == "last_byte" and ptr == start + stride - 1)
            or (query == "interior" and ptr == start + 16)
        ):
            raise exception("unsupported pointer query")
        return success, int(ptr >= start + stride)

    def attribute(kind, value):
        if kind == query:
            raise exception("unsupported device query")
        return success, value

    driver = SimpleNamespace(
        CUresult=cuda.CUresult,
        CUpointer_attribute=SimpleNamespace(CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL=1),
        CUdevice_attribute=SimpleNamespace(CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT=2),
        CUmemLocationType=SimpleNamespace(CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN=3),
        CUmemAllocationType=cuda.CUmemAllocationType,
        CUmemAllocationGranularity_flags=cuda.CUmemAllocationGranularity_flags,
        CUmemAllocationProp=lambda: SimpleNamespace(
            location=SimpleNamespace(localized=SimpleNamespace())
        ),
        cuPointerGetAttribute=ordinal,
        cuDeviceGetAttribute=lambda *_: attribute("domain_count", 2),
        cuMemGetAllocationGranularity=lambda *_: attribute("granularity", 16),
    )
    monkeypatch.setattr(locality, "cuda", driver)
    assert locality._allocation_rows(x, 0) is None


@pytest.mark.parametrize("invalid", ["closed", "device", "count"])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_borrowed_executor_validation(host_preparation, invalid: str) -> None:
    x, lengths, output, _ = host_preparation
    executor = _test_executor()
    if invalid == "closed":
        executor.closed = True
    elif invalid == "device":
        executor.device = 1
    else:
        executor.domains.pop()
    executor.close = Mock()
    with pytest.raises(ValueError):
        locality.PreparedRowTopK(
            x, lengths, output, max_seq_len=32, executor=executor, co_local=True
        )
    executor.close.assert_not_called()


@pytest.mark.parametrize("budgets,counts", [((3, 1), (6, 2)), ((2, 1, 1), (4, 2, 2))])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_preserves_full_batch_plan(
    host_preparation, monkeypatch, budgets, counts
) -> None:
    x, lengths, output, bound = host_preparation
    executor = _test_executor()
    executor.domains = [
        locality._Domain(i, count, Mock(), Mock(), Mock()) for i, count in enumerate(budgets)
    ]
    monkeypatch.setattr(locality, "_allocation_rows", lambda *_: counts)
    lengths = lengths[:4]
    prepared = locality.PreparedRowTopK(
        x, lengths, output, next_n=2, max_seq_len=32, executor=executor, co_local=True
    )
    assert prepared.mode == "local_preserve"
    assert [call.args[0].shape[0] for call in bound.call_args_list] == list(counts)
    assert all(call.args[5:] == (8, 208, 107, 2) for call in bound.call_args_list)
    assert [call.kwargs["domain_sms"] for call in bound.call_args_list] == list(budgets)
    offset = 0
    for binding, count in zip(bound.call_args_list, counts):
        assert binding.args[1].data_ptr() == lengths[offset // 2 :].data_ptr()
        assert len(binding.args[1]) == count // 2
        offset += count
    prepared.close()
    assert not executor.closed


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_prepared_uses_bound_fp32_dispatch_metadata(host_preparation, monkeypatch):
    x, lengths, output, bound = host_preparation
    x = x.to(torch.float32)
    route = Mock(side_effect=AssertionError("must not independently repeat FP32 dispatch"))
    monkeypatch.setattr(gvr, "_route_fp32_varlen", route)
    prepared = locality.PreparedRowTopK(
        x, lengths, output, max_seq_len=32, executor=_test_executor(), co_local=True
    )
    assert prepared.mode == "local_preserve" and bound.call_count == 2
    assert [plan["cluster"] for plan in prepared.plans] == [1, 1]
    route.assert_not_called()
    prepared.close()


@pytest.mark.parametrize(
    "domain_sms,grouping,kernel_cluster,expected",
    [(4, 2, 2, "local_preserve"), (4, 2, 4, "tuned"), (8, 2, 2, "tuned")],
)
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_locality_uses_executor_capacity(
    host_preparation, domain_sms, grouping, kernel_cluster, expected
):
    x, lengths, output, bound = host_preparation
    executor = _test_executor()
    executor.coscheduled_sm_count = grouping
    for domain in executor.domains:
        domain.sm_count = domain_sms
    bound.side_effect = lambda *args, **kwargs: SimpleNamespace(
        cluster_size=kernel_cluster, launcher=("reg",)
    )
    prepared = locality.PreparedRowTopK(
        x, lengths, output, max_seq_len=32, executor=executor, co_local=True
    )
    assert prepared.mode == expected
    prepared.close()
    assert not executor.closed


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "next_n,counts,expected", [(4, (4, 4), "local_preserve"), (2, (6, 2), "tuned")]
)
@pytest.mark.usefixtures("locality_api")
def test_locality_balance_rounds_whole_mtp_requests(
    host_preparation, monkeypatch, next_n, counts, expected
):
    x, lengths, output, bound = host_preparation
    executor = _test_executor()
    executor.domains[0].sm_count, executor.domains[1].sm_count = 1, 3
    monkeypatch.setattr(locality, "_allocation_rows", lambda *_: counts)
    prepared = locality.PreparedRowTopK(
        x,
        lengths[: 8 // next_n],
        output,
        next_n=next_n,
        max_seq_len=32,
        executor=executor,
        co_local=True,
    )
    assert prepared.mode == expected
    assert bound.call_count == (2 if expected == "local_preserve" else 1)
    prepared.close()
    assert not executor.closed


@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_mtp_split_request(host_preparation, monkeypatch):
    x, lengths, output, bound = host_preparation
    monkeypatch.setattr(locality, "_allocation_rows", lambda *_: (3, 5))
    make_executor = Mock()
    monkeypatch.setattr(locality, "LocalityDomainExecutor", make_executor)
    lengths = lengths[:4]
    prepared = locality.PreparedRowTopK(x, lengths, output, next_n=2, max_seq_len=32, co_local=True)
    assert prepared.locality_allocation and prepared.mode == "tuned"
    make_executor.assert_not_called()
    assert bound.call_count == 1 and bound.call_args.args[1] is lengths
    assert bound.call_args.args[-1] == 2
    prepared.close()


@pytest.mark.parametrize("next_n,length_count", [(0, 8), (3, 2), (2, 8)])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_invalid_request_shape(host_preparation, next_n, length_count):
    x, lengths, output, bound = host_preparation
    with pytest.raises(ValueError, match="next_n|one length per request"):
        locality.PreparedRowTopK(x, lengths[:length_count], output, next_n=next_n, max_seq_len=32)
    bound.assert_not_called()


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("event_failure", [False, True])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_failed_submission_join(
    monkeypatch, capturing: bool, event_failure: bool
) -> None:
    parent, first_stream, second_stream = Mock(), Mock(), Mock()
    first_done, second_done = Mock(), Mock()
    if event_failure:
        first_done.record.side_effect = RuntimeError("event failed")
    order = Mock()
    order.attach_mock(second_done.record, "record")
    order.attach_mock(parent.wait_event, "wait")
    failure = KeyboardInterrupt("submission interrupted")
    prepared = locality.PreparedRowTopK.__new__(locality.PreparedRowTopK)
    prepared.device, prepared.executor, prepared.closed, prepared.mode = (
        0,
        None,
        False,
        "local_preserve",
    )
    prepared.start = Mock()
    prepared.parts = [
        (SimpleNamespace(stream=first_stream), Mock(), first_done),
        (SimpleNamespace(stream=second_stream), Mock(side_effect=failure), second_done),
    ]
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    with pytest.raises(
        RuntimeError if event_failure else KeyboardInterrupt,
        match="event failed" if event_failure else "submission interrupted",
    ):
        prepared()
    assert prepared.closed
    if capturing:
        parent.wait_event.assert_not_called()
        first_stream.synchronize.assert_not_called()
        second_stream.synchronize.assert_not_called()
    elif event_failure:
        first_stream.synchronize.assert_called_once()
    else:
        assert order.mock_calls == [
            call.wait(first_done),
            call.record(second_stream),
            call.wait(second_done),
        ]
        first_stream.synchronize.assert_not_called()
        second_stream.synchronize.assert_not_called()
    with pytest.raises(RuntimeError, match="closed"):
        prepared()


@pytest.mark.parametrize("sync_failure", [False, True])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_vmm_cleanup_all_mappings(monkeypatch, sync_failure: bool) -> None:
    sync_error = RuntimeError("synchronize failed")
    monkeypatch.setattr(
        torch.cuda, "synchronize", Mock(side_effect=sync_error if sync_failure else None)
    )
    unmap = Mock(side_effect=[(cuda.CUresult.CUDA_ERROR_UNKNOWN,), (cuda.CUresult.CUDA_SUCCESS,)])
    free = Mock(return_value=(cuda.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cuda, "cuMemUnmap", unmap)
    monkeypatch.setattr(cuda, "cuMemAddressFree", free)
    with pytest.raises(RuntimeError if sync_failure else AssertionError) as raised:
        _cleanup_mappings(0, [(1024, 128), (1152, 128)], 1024, 256)
    if sync_failure:
        assert raised.value is sync_error
    assert unmap.call_count == 2
    free.assert_called_once_with(1024, 256)


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_initialization_preserves_error(monkeypatch, owned: bool) -> None:
    failure = ValueError("preparation failed")
    cleanup = RuntimeError("cleanup failed")
    executor = SimpleNamespace(domains=[object()], close=Mock(side_effect=[cleanup, None]))

    def initialize(prepared, *args, **kwargs):
        prepared.owns_executor, prepared.executor = owned, executor
        raise failure

    monkeypatch.setattr(locality.PreparedRowTopK, "_initialize", initialize)
    with pytest.raises(ValueError) as raised:
        locality.PreparedRowTopK(None, None, None, max_seq_len=32)
    assert raised.value is failure
    assert executor.close.call_count == int(owned)
    if owned:
        retry = raised.value.__cause__
        assert isinstance(retry, locality.LocalityCleanupError) and retry.__cause__ is cleanup
        retry.executor.close()
        assert executor.close.call_count == 2
    else:
        assert raised.value.__cause__ is None


@pytest.fixture
def mock_domain_api(monkeypatch, locality_api):
    monkeypatch.setattr(
        cuda, "CUdevice_attribute", SimpleNamespace(CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT=1)
    )
    monkeypatch.setattr(cuda, "CU_DEV_SM_RESOURCE_GROUP_PARAMS", SimpleNamespace, raising=False)
    monkeypatch.setattr(
        cuda,
        "CUdevSmResourceGroup_flags",
        SimpleNamespace(
            CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID=2, CU_DEV_SM_RESOURCE_GROUP_BACKFILL=4
        ),
        raising=False,
    )
    monkeypatch.setattr(cuda, "cuDevSmResourceSplit", Mock(), raising=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("counts,admitted", [((1, 1), False), ((4, 4), True)])
@pytest.mark.usefixtures("locality_api")
def test_locality_admission_precedes_context_creation(
    monkeypatch, mock_domain_api, counts, admitted
):
    success = cuda.CUresult.CUDA_SUCCESS

    def resource(count):
        return SimpleNamespace(sm=SimpleNamespace(smCount=count, smCoscheduledAlignment=4))

    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "init", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(major=10, minor=7, multi_processor_count=208),
    )
    monkeypatch.setattr(cuda, "cuDeviceGetAttribute", lambda *_: (success, 2))
    monkeypatch.setattr(cuda, "cuDeviceGetDevResource", lambda *_: (success, resource(8)))
    monkeypatch.setattr(
        cuda, "cuDevSmResourceSplit", lambda *_: (success, [resource(4), resource(4)], resource(0))
    )
    add = Mock()
    monkeypatch.setattr(locality.LocalityDomainExecutor, "_add_domain", add)
    executor = locality.LocalityDomainExecutor(row_counts=counts)
    assert add.call_count == (2 if admitted else 0)
    assert executor.physical_sm_count == 208  # Admission uses the partial root's 8 SMs.
    if not admitted:
        assert executor.domains == [] and not executor.closed
        executor.close()
        assert executor.closed


@pytest.mark.parametrize("destroy_failure", [False, True])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_executor_partial_creation_cleanup(
    monkeypatch, mock_domain_api, destroy_failure
) -> None:
    success = cuda.CUresult.CUDA_SUCCESS
    resource = SimpleNamespace(sm=SimpleNamespace(smCount=104, smCoscheduledAlignment=8))
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "init", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(
            major=10, minor=7, multi_processor_count=208, L2_cache_size=120 << 20
        ),
    )
    monkeypatch.setattr(cuda, "cuDeviceGetAttribute", lambda *_: (success, 2))
    monkeypatch.setattr(cuda, "cuDeviceGetDevResource", lambda *_: (success, resource))

    def split(groups, parent, flags, params):
        assert [p.coscheduledSmCount for p in params] == [
            resource.sm.smCoscheduledAlignment
        ] * groups
        return success, [resource, resource], SimpleNamespace(sm=SimpleNamespace(smCount=0))

    monkeypatch.setattr(cuda, "cuDevSmResourceSplit", split)
    monkeypatch.setattr(cuda, "cuDevResourceGenerateDesc", lambda *_: (success, 1))
    monkeypatch.setattr(cuda, "cuGreenCtxCreate", Mock(side_effect=[(success, 10), (success, 11)]))
    monkeypatch.setattr(
        cuda,
        "cuGreenCtxStreamCreate",
        Mock(side_effect=[(success, 20), (cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY,)]),
    )
    monkeypatch.setattr(torch.cuda, "ExternalStream", Mock())
    monkeypatch.setattr(
        cuda,
        "cuStreamGetDevResource",
        lambda *_: (success, SimpleNamespace(sm=SimpleNamespace(smCount=104, localityDomainId=0))),
    )
    monkeypatch.setattr(cuda, "cuStreamSynchronize", lambda *_: (cuda.CUresult.CUDA_ERROR_UNKNOWN,))
    stream_destroy = Mock(
        side_effect=[(cuda.CUresult.CUDA_ERROR_UNKNOWN,), (success,)] if destroy_failure else None,
        return_value=(success,),
    )
    context_destroy = Mock(return_value=(success,))
    monkeypatch.setattr(cuda, "cuStreamDestroy", stream_destroy)
    monkeypatch.setattr(cuda, "cuGreenCtxDestroy", context_destroy)
    with pytest.raises(locality._CudaError) as raised:
        locality.LocalityDomainExecutor()
    assert raised.value.status == cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY
    cause = raised.value.__cause__
    stream_destroy.assert_called_once_with(20)
    if destroy_failure:
        assert isinstance(cause, locality.LocalityCleanupError)
        assert [c.args[0] for c in context_destroy.call_args_list] == [11]
        monkeypatch.setattr(cuda, "cuStreamSynchronize", lambda *_: (success,))
        cause.executor.close()
        assert not cause.executor.domains and stream_destroy.call_count == 2
        cause = cause.__cause__
    assert cause.status == cuda.CUresult.CUDA_ERROR_UNKNOWN
    assert [call.args[0] for call in context_destroy.call_args_list] == [11, 10]


@pytest.mark.parametrize("invalid", ["counts", "alignment", "total"])
@pytest.mark.cpu_only
@pytest.mark.usefixtures("locality_api")
def test_rubin_gvr_rejects_incompatible_backfill(
    monkeypatch, invalid: str, mock_domain_api
) -> None:
    executor = _test_executor()

    def resource(count, alignment=4):
        return SimpleNamespace(sm=SimpleNamespace(smCount=count, smCoscheduledAlignment=alignment))

    plain, remainder = [resource(92), resource(92)], resource(24)
    filled = [
        resource(100 if invalid == "counts" else 104, 2 if invalid == "alignment" else 4),
        resource(104),
    ]
    rest = resource(4 if invalid == "total" else 0)
    monkeypatch.setattr(
        cuda, "cuDeviceGetDevResource", lambda *_: (cuda.CUresult.CUDA_SUCCESS, resource(208))
    )
    monkeypatch.setattr(
        cuda, "cuDevSmResourceSplit", lambda *_: (cuda.CUresult.CUDA_SUCCESS, filled, rest)
    )
    actual, remaining = executor._try_backfill(
        plain, remainder, [SimpleNamespace(smCount=0, flags=2) for _ in plain]
    )
    assert actual is plain and remaining is remainder and not executor.backfill_applied


@pytest.mark.parametrize(
    "k,n,rows", [(512, 262127, 256), (512, 145612, 320), (512, 243844, 160), (1024, 131075, 256)]
)
@pytest.mark.cpu_only
def test_rubin_fp16_centered_sample(recorded_launcher, monkeypatch, k, n, rows):
    original = gvr._main_env_samples
    sample = Mock(wraps=original)
    monkeypatch.setattr(gvr, "_main_env_samples", sample)
    launcher, call = recorded_launcher(torch.float16, k, rows, n)
    assert launcher[0] == "main" and launcher[2][5] == 1
    count, original_rank, stride, kth_rank = original(*sample.call_args.args)
    expected_rank = min(original_rank, max(2 * kth_rank + 2, (5 * original_rank + 4) // 8))
    assert launcher[2][7] == expected_rank
    active = bool(call.kwargs.get("sample_center"))
    assert active == (expected_rank < original_rank)
    last_vector = (count - 1) * stride + (stride // 2 if active else 0)
    assert 8 * (last_vector + 1) <= n


@pytest.mark.parametrize("k,n", [(1024, 262127), (2048, 65551), (2048, 163775)])
@pytest.mark.cpu_only
def test_rubin_fp32_resident_cluster(recorded_launcher, monkeypatch, k, n):
    query = Mock(return_value=8)
    monkeypatch.setattr(gvr, "cluster_capacity", query)
    for rows in (8, 9):
        _, call = recorded_launcher(torch.float32, k, rows, n)
        wide = len(call.args[0]) == 4 and call.args[0][2] == 16
        assert wide == (rows == 8)
        if wide:
            assert call.kwargs["fused_scan_fp32"] and not call.kwargs.get("early_pf")
    query.assert_any_call(0, 16)


@pytest.mark.parametrize("k,minimum", [(1024, 32768), (2048, 16384)])
@pytest.mark.cpu_only
def test_rubin_fp32_register_vector_bounds(monkeypatch, k, minimum):
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, cluster: 8)
    for n, wide in (
        (4 * minimum + 3, False),
        (4 * minimum + 4, True),
        (262147, True),
        (262148, False),
    ):
        tune = dispatch.select_tuning(4, n, k, 208, 107, device_index=0)
        assert bool(tune and tune.family == "reg_clus" and tune.cluster == 16) == wide


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.cpu_only
def test_rubin_bf16_cluster_fits_the_batch(monkeypatch, k):
    capacities = {4: 49, 8: 23, 16: 8}
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: capacities[ranks])
    for rows, ranks in (
        (8, 16),
        (9, None if k == 2048 else 8),
        (13, None if k == 2048 else 8),
        (14, 8),
        (23, 8),
        (24, None),
    ):
        plan = dispatch.bf16_radix_cluster(rows, 131075, k, 208, 0)
        assert (plan[2] if plan else None) == ranks
    for rows, ranks in ((49, 4), (50, None)):
        plan = dispatch.bf16_radix_cluster(rows, 65551, k, 208, 0, "main")
        assert (plan[2] if plan else None) == ranks


@pytest.mark.cpu_only
def test_rubin_bf16_register_fallback(monkeypatch):
    monkeypatch.setattr(gvr, "cluster_capacity", lambda device, ranks: 49)
    assert dispatch.bf16_radix_cluster(32, 65551, 2048, 208, 0, "reg_clus") is None
    assert dispatch.bf16_radix_cluster(32, 65551, 2048, 208, 0, "main")[:3] == (512, 8, 4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_lowp_streaming_wave_and_sample(recorded_launcher, sms, dtype):
    for rows, block, aim in ((sms, 1024, 1024), (2 * sms - 1, 512, 768)):
        plan, call = recorded_launcher(dtype, 512, rows, 64941, sms=sms)
        assert plan[0] == "main"
        assert call.args[0][0] == block and plan[3][0] == aim


@pytest.mark.cpu_only
def test_rubin_fp16_sparse_streaming_refines_small_buckets_by_warp(recorded_launcher):
    for k in (512, 1024):
        plan, call = recorded_launcher(torch.float16, k, 159, 59457, sms=208)
        assert plan[0] == "main" and not call.kwargs["dense"]
        assert call.kwargs["warp_rank"]


@pytest.mark.cpu_only
def test_rubin_bf16_dense_sample_gate(recorded_launcher):
    for k, enable in ((512, False), (1024, True), (2048, True)):
        plan, _ = recorded_launcher(torch.bfloat16, k, 159, 59457, sms=208)
        assert plan[0] == "main" and bool(plan[3][3]) == enable


@pytest.mark.parametrize(
    "k,n,rows,expected", [(512, 2051, 2, True), (1024, 2051, 2, False), (512, 8195, 512, False)]
)
@pytest.mark.cpu_only
def test_rubin_fp16_counter_vector_output(recorded_launcher, k, n, rows, expected):
    for tuned in (True, False):
        _, call = recorded_launcher(torch.float16, k, rows, n, tuned=tuned)
        assert bool(call.kwargs.get("vector_output")) == (tuned and expected)
        if tuned and expected:
            assert call.kwargs["stage_output"] and call.kwargs["fp16_radix_impl"] == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm,tuned", [(107, True), (107, False), (100, True)])
def test_lowp_arch_compile_options(recorded_launcher, sm, tuned):
    _, counter = recorded_launcher(torch.float16, 512, 2, 2051, sm=sm, tuned=tuned)
    assert counter.kwargs["fp16_radix_impl"] == 2
    _, pcw = recorded_launcher(torch.bfloat16, 512, 1, 8195, npad=8256, sm=sm, tuned=tuned)
    assert pcw.kwargs["pcw"]
    if sm == 107 and tuned:
        assert counter.kwargs["static_n"] == 2051
        assert pcw.kwargs["pack_sample_pairs"] is True
    else:
        assert "static_n" not in counter.kwargs
        assert "pack_sample_pairs" not in pcw.kwargs


@pytest.mark.parametrize("dtype,expected", [(torch.bfloat16, True), (torch.float16, False)])
@pytest.mark.cpu_only
def test_rubin_dense_boundary_refinement(recorded_launcher, dtype, expected):
    for tuned in (True, False):
        plan, call = recorded_launcher(dtype, 1024, 256, 65539, tuned=tuned)
        assert plan[0] == "main"
        assert bool(call.kwargs.get("dense_bounds")) == (tuned and expected)


@pytest.mark.parametrize("n", [131075, 197977, 201037, 219195, 260963, 262127])
@pytest.mark.cpu_only
def test_rubin_bf16_staged_sample_rank(recorded_launcher, monkeypatch, n):
    original_schedule = gvr._main_env_samples
    sample = Mock(wraps=original_schedule)
    monkeypatch.setattr(gvr, "_main_env_samples", sample)
    plan, call = recorded_launcher(torch.bfloat16, 512, 256, n)
    assert plan[0] == "main" and call.kwargs.get("staged_k") == 512
    count, original, stride, second = original_schedule(*sample.call_args.args)
    selected = min(original, max(3 * second + 4, (3 * original + 2) // 4))
    pre = plan[2]
    assert (pre[6], pre[7], pre[9], pre[10]) == (count, selected, stride, second)
    if n == 262127:
        assert selected < original
    if n == 201037:
        assert selected == original


@pytest.mark.parametrize(
    "dtype,k,rows,n,l2_mib,enabled",
    [
        (torch.float16, 2048, 256, 131087, 120, True),
        (torch.float16, 2048, 256, 131087, 60, False),
        (torch.float16, 2048, 256, 131087, 240, False),
        (torch.float16, 2048, 128, 131087, 120, False),
        (torch.float16, 2048, 256, 65551, 120, False),
        (torch.float16, 2048, 256, 163775, 120, False),
        (torch.bfloat16, 2048, 256, 131087, 120, False),
        (torch.float16, 1024, 256, 131075, 120, False),
    ],
)
@pytest.mark.cpu_only
def test_rubin_sampled_l2_for_two_pass_rows(
    recorded_launcher, monkeypatch, dtype, k, rows, n, l2_mib, enabled
):
    monkeypatch.setattr(
        gvr, "_get_device_properties", lambda _: SimpleNamespace(L2_cache_size=l2_mib << 20)
    )
    for tuned in (True, False):
        _, call = recorded_launcher(dtype, k, rows, n, tuned=tuned)
        assert bool(call.kwargs.get("sampled_l2")) == (tuned and enabled)


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.parametrize("rows,n", [(64, 163775), (128, 131087), (512, 32783), (1024, 32783)])
@pytest.mark.cpu_only
def test_rubin_dense_fp16_stream_stages_selected_indices(recorded_launcher, rows, n, sms):
    plan, call = recorded_launcher(torch.float16, 2048, rows, n, sms=sms)
    assert plan[0] == "main" and call.kwargs["dense"] and call.kwargs["p2"]
    assert call.kwargs["staged_k"] == 2048 and call.kwargs["warp_rank"]


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.cpu_only
def test_rubin_dense_fp16_single_wave_uses_wide_ctas(recorded_launcher, sms):
    plan, call = recorded_launcher(torch.float16, 2048, 159, 59457, sms=sms)
    assert plan[0] == "main" and call.kwargs["p2"] and call.kwargs["dense"]
    assert call.args[0][0] == 1024
    assert call.kwargs["staged_k"] == 2048


@pytest.mark.parametrize("sms", [208, 216])
@pytest.mark.parametrize("k", [512, 1024])
@pytest.mark.parametrize("after_wave", [False, True])
@pytest.mark.cpu_only
def test_rubin_sparse_fp16_streaming_envelope(recorded_launcher, k, sms, after_wave):
    rows = 4 * sms + int(after_wave)
    plan, call = recorded_launcher(torch.float16, k, rows, 32771, sms=sms)
    assert plan[0] == "main" and not call.kwargs["dense"] and call.kwargs["p2"]
    assert bool(call.kwargs.get("envf")) == (not after_wave)
    assert (plan[2][6] > 0) == (not after_wave)


@_rubin_gpu
def test_rubin_vector_output_gpu(monkeypatch):
    """Execute the FP16 counter's vector store, including a short-row graph replay."""
    n, k = 2051, 512
    x = torch.empty((2, 2056), dtype=torch.float16, device="cuda")
    _fill(x, n)
    lengths = torch.full((2,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((2, k), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(gvr, "_VARLEN_CACHE_FP16", {})
    compiler = Mock(wraps=gvr._device().get_compiled__reg)
    monkeypatch.setattr(gvr._device(), "get_compiled__reg", compiler)
    _check_replay(lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n), x, lengths, out, n)
    assert compiler.call_count == 1
    assert compiler.call_args.kwargs["fp16_radix_impl"] == 2
    assert compiler.call_args.kwargs["stage_output"] and compiler.call_args.kwargs["vector_output"]


def _main_boundary_call(x, lengths, out, *, template=(512, 4, 2, 256, 8, False, False), **options):
    """Compile a real unsplit main specialization independent of routing heuristics."""
    device = gvr._device()
    dtype = "bf16" if x.dtype is torch.bfloat16 else "f16"
    import cutlass

    config = device.GvrMainKernel(
        *template,
        varlen=True,
        hint_free=True,
        dtype=cutlass.BFloat16 if dtype == "bf16" else cutlass.Float16,
        dense=True,
        vector_elems=8,
        **options,
    )
    kernel = device.get_compiled(
        (*template, 1, 0, 1),
        hint_free=True,
        dtype=dtype,
        dense=True,
        vector_elems=8,
        **options,
    )
    workspace = torch.zeros(gvr.workspace_bytes(), dtype=torch.uint8, device=x.device)
    work = gvr.kernel_view(workspace)
    pre = (0, x.shape[1], out.shape[1], config.scpb, config.cmpb, 1, 0, 0, 0, 0, 0)
    return lambda: kernel(x, out, out, work, *pre, lengths, 1024, 32, 1024, 0, 0), config


@pytest.mark.parametrize("end_bin", [0, 255])
@_rubin_gpu
def test_rubin_dense_bounds_end_bin_gpu(end_bin):
    n, k = 769, 512
    threshold = torch.tensor(gvr._device().SENT_LO, device="cuda")
    lower = threshold.to(torch.bfloat16)
    if bool(lower.float() < threshold):
        lower = torch.nextafter(lower, torch.full_like(lower, torch.inf))
    x = torch.ones((1, 776), dtype=torch.bfloat16, device="cuda")
    if end_bin == 0:
        x.fill_(lower.item())
    else:
        x[:, 1:n:2] = 2
    base = int(lower.view(torch.int16).item()) & 0xFFFF
    base = (~base if base & 0x8000 else base ^ 0x8000) & 0xFFFF
    raw = x[:, :n].view(torch.int16).int()
    keys = torch.where(raw < 0, ~raw, raw ^ 0x8000) & 0xFFFF
    assert bool(((keys - base).clamp(0, 255) == end_bin).all())
    x[:, n:] = torch.inf
    lengths = torch.full((1,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    run, config = _main_boundary_call(x, lengths, out, dense_bounds=True)
    assert config.dense_bounds and config.ck_key_shift == 16
    # No sampling: the hint-free threshold is SENT_LO. All n survivors occupy
    # the asserted end bin, so need=k<n=mc<=CMPB and P6 takes mc>96 refinement.
    assert n <= config.sample_scpb and 96 < k < n <= config.cmpb
    _check_replay(run, x, lengths, out, n)


@pytest.mark.parametrize("n,can_borrow", [(1025, True), (2048, True), (2049, False)])
@_rubin_gpu
def test_rubin_bf16_crossing_buffer_borrows_unused_survivor_slots(n, can_borrow):
    k = 512
    pad = (n + 7) // 8 * 8
    x = torch.empty((1, pad), dtype=torch.bfloat16, device="cuda")
    # With no sampling, every positive score lands in the upper end bin.
    x[0] = 1 + torch.arange(pad, device="cuda") % 7
    lengths = torch.full((1,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    run, config = _main_boundary_call(
        x, lengths, out, template=(256, 4, 2, 256, 4, False, False), dense_bounds=True
    )
    assert not config.vstg and k < config.cmpb < n <= config.scpb
    extra = (n - config.cmpb + 1) // 2 * 2
    assert (2 * extra <= config.scpb - n) == can_borrow
    _check_replay(run, x, lengths, out, n)


@pytest.mark.parametrize("evict_first", [False, True])
@_rubin_gpu
def test_rubin_sampled_l2_policy_branches_gpu(evict_first):
    n, k = 32768, 512
    x = torch.zeros((1, n), dtype=torch.float16, device="cuda")
    lengths = torch.full((1,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    run, config = _main_boundary_call(x, lengths, out, sampled_l2=True)
    smp, target, stride, _ = gvr._main_env_samples(n, k, 1024, 32, 1024, 0, config.sample_scpb, 1)
    assert (smp, target, stride) == (128, 32, 32) and config.sampled_l2
    vectors = torch.arange(smp, device="cuda")
    sample_ids = vectors[:, None] * (stride * 8) + torch.arange(8, device="cuda")[None, :]
    sampled = torch.zeros(n, dtype=torch.bool, device="cuda")
    sampled[sample_ids.flatten()] = True
    x[0, (~sampled).nonzero().flatten()[:k]] = 1
    high_vectors = vectors < 32 if evict_first else vectors % 32 == 0
    x[0, sample_ids[high_vectors].flatten()] = 1
    sample = x[0, sample_ids]
    assert bool((sample.flatten().topk(target).values > 0).all())
    # Binary sampled values give T=255/256. Reconstruct the exact per-warp
    # sample maxima consumed by the policy vote before any candidate retry.
    maxima = sample.amax(1).reshape(-1, 32).amax(1)
    covered = int((maxima >= 255 / 256).sum().item())
    assert (covered * 8 <= len(maxima) * 7) == evict_first
    _check_replay(run, x, lengths, out, n)


def _boundary_patterns(run, x, lengths, out, n, *, check_nan_order=False):
    """Check finite exactness and optionally the aligned complement's NaN ordering."""
    k = out.shape[1]
    x[:, :n].copy_(torch.linspace(-1, 1, n, device=x.device).to(x.dtype))
    run()
    torch.cuda.synchronize()
    _check_exact(x, out, [n] * len(out))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run()
        for pattern in ("ties", "zeros", "infinities", "short", "short2", "nan"):
            valid = k + 1 if pattern == "short" else k + 2 if pattern == "short2" else n
            x.fill_(torch.nan)
            x[:, :valid].copy_(torch.linspace(-1, 1, valid, device=x.device).to(x.dtype))
            if pattern == "ties":
                x[:, :valid] = 1
            elif pattern == "zeros":
                x[:, :valid] = 0
                x[:, : k // 2] = 1
                x[:, k // 2 : valid : 2] = -0.0
            elif pattern == "infinities":
                x[:, 0], x[:, 1] = -torch.inf, torch.inf
            elif pattern == "nan":
                if check_nan_order:
                    x[:, :valid] = torch.inf
                x[:, valid - 1] = torch.nan
            lengths.fill_(valid)
            before = x.clone()
            out.fill_(-777)
            graph.replay()
            torch.cuda.synchronize()
            ordered = out.sort(1).values
            assert bool(((ordered >= 0) & (ordered < valid)).all())
            assert bool((ordered[:, 1:] > ordered[:, :-1]).all())
            assert torch.allclose(x, before, rtol=0, atol=0, equal_nan=True)
            if pattern != "nan":
                _check_exact(x, out, [valid] * len(out))
            elif check_nan_order:
                assert bool((out == valid - 1).any(dim=1).all())
                got = x.gather(1, out.long()).sort(dim=1).values
                expected = x[:, :valid].topk(k).values.sort(dim=1).values
                torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
    finally:
        graph.reset()


@pytest.mark.parametrize(
    "dtype,tag", [(torch.float32, "f32"), (torch.float16, "f16"), (torch.bfloat16, "bf16")]
)
@_rubin_gpu
def test_rubin_aligned_complement_shorter_envelope_gpu(dtype, tag):
    k = 512
    x = torch.empty((1, k), dtype=dtype, device="cuda")
    lengths = torch.full((1,), k, dtype=torch.int32, device="cuda")
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    kernel = gvr._device().get_compiled_complement(
        k, k + 3, 1, 0, dtype=tag, block_threads=128, aligned_head=True
    )
    kernel(x, out, lengths, out, k)
    torch.testing.assert_close(out[0], torch.arange(k, dtype=torch.int32, device="cuda"))


@pytest.mark.parametrize(
    "dtype,small_batch", [(dt, False) for dt in _DTYPES] + [(torch.float32, True)]
)
@pytest.mark.parametrize("k", [512, 1024, 2048])
@_rubin_gpu
def test_rubin_aligned_complement_boundaries_gpu(monkeypatch, dtype, small_batch, k):
    n = k + 3
    rows = 2 if small_batch else torch.cuda.get_device_properties(0).multi_processor_count
    x = torch.empty((rows, (n + 7) // 8 * 8), dtype=dtype, device="cuda")
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(
        gvr,
        {
            torch.float32: "_VARLEN_CACHE",
            torch.float16: "_VARLEN_CACHE_FP16",
            torch.bfloat16: "_VARLEN_CACHE_BF16",
        }[dtype],
        {},
    )
    compiler = Mock(wraps=gvr._device().get_compiled_complement)
    monkeypatch.setattr(gvr._device(), "get_compiled_complement", compiler)
    _boundary_patterns(
        lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n),
        x,
        lengths,
        out,
        n,
        check_nan_order=True,
    )
    assert compiler.call_count == 1
    if dtype is torch.float32:
        assert compiler.call_args.kwargs["block_threads"] == (
            min(k // 4, 256) if small_batch else 128
        )
    else:
        assert compiler.call_args.kwargs["aligned_head"]


@pytest.mark.parametrize("k,n", [(1024, 131087), (2048, 65551)])
@_rubin_gpu
def test_rubin_fp32_sixteen_rank_boundaries_gpu(monkeypatch, k, n):
    if dispatch.cluster_capacity(torch.cuda.current_device(), 16) < 1:
        pytest.skip("This Rubin cannot launch a 16-rank cluster")
    device = gvr._device()
    x = torch.empty((1, (n + 7) // 8 * 8), device="cuda")
    lengths = torch.full((1,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(gvr, "_VARLEN_CACHE", {})
    compiler = Mock(wraps=device.get_compiled__regclus)
    monkeypatch.setattr(device, "get_compiled__regclus", compiler)
    _boundary_patterns(lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n), x, lengths, out, n)
    assert compiler.call_count == 1 and compiler.call_args.args[0][2] == 16
    config = device.GvrRegClusKernel(
        compiler.call_args.args[0], varlen=True, hint_free=True, fused_scan_fp32=True
    )
    assert compiler.call_args.kwargs["fused_scan_fp32"] and config.push_merge_fp32


@pytest.mark.parametrize("k", [512, 1024, 2048])
@_rubin_gpu
def test_rubin_bf16_crc_dynamic_boundaries_gpu(monkeypatch, k):
    device = gvr._device()
    x = torch.empty((1, 32808), dtype=torch.bfloat16, device="cuda")
    lengths = torch.full((1,), 32771, dtype=torch.int32, device="cuda")
    out = torch.empty((1, k), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(gvr, "_VARLEN_CACHE_BF16", {})
    compiled = []
    native = device.get_compiled__reg

    def record(*args, **kwargs):
        result = native(*args, **kwargs)
        compiled.append((args, kwargs, result))
        return result

    monkeypatch.setattr(device, "get_compiled__reg", record)
    for n in (32771, 32803):
        lengths.fill_(n)
        _boundary_patterns(
            lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n), x, lengths, out, n
        )
    assert len(compiled) == 2 and compiled[0][2] is compiled[1][2]
    import cutlass

    for args, options, _ in compiled:
        assert options["code_radix"] and options["clus"] > 1 and options["static_k"] == k
        config = device.GvrTopkRegKernel(
            *args[0],
            dtype=cutlass.BFloat16,
            varlen=True,
            hint_free=True,
            code_radix=True,
            clus=options["clus"],
            static_n=options.get("static_n"),
        )
        assert config.static_n is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@_rubin_gpu
def test_rubin_streaming_cluster_envelope_mixed_gpu(monkeypatch, dtype):
    device = torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    capacity = dispatch.cluster_capacity(device, 2)
    rows = min(sms // 2, capacity) if dtype is torch.float32 else sms // 3
    if rows < 1 or rows > capacity or (dtype is torch.float32 and 3 * rows <= sms):
        pytest.skip("This SKU has no matching single-wave two-rank streaming region")
    n, k = (262127 if dtype is torch.float32 else 131075), 1024
    x = torch.empty((rows, (n + 7) // 8 * 8), dtype=dtype, device="cuda")
    _fill(x, n)
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(
        gvr, "_VARLEN_CACHE" if dtype is torch.float32 else "_VARLEN_CACHE_FP16", {}
    )
    compiler = Mock(wraps=gvr._device().get_compiled__clus)
    monkeypatch.setattr(gvr._device(), "get_compiled__clus", compiler)
    valid = [n if row % 2 == 0 else n // 2 + 1 for row in range(rows)]
    _check_replay(
        lambda: gvr.run_varlen(x, lengths, out, max_seq_len=n),
        x,
        lengths,
        out,
        n,
        replay_lengths=valid,
    )
    assert compiler.call_count == 1 and compiler.call_args.kwargs["envf"]
