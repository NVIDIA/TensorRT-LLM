# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract/layout tests and SM103 GPU parity & CUDA-graph tests for TP wo AR-push & coop V-Up:

1. ``wo`` AR-push scalar 2B ``y.store`` elision + CTA-level SMEM ``s_ar_slot`` hoist in
   ``_ml4_mx_gemv_dsl.py`` paired with ``elide_self_rank=False`` on all Lamport ``skip_publish``
   collectives (``ar_push == 0`` remains 100% bit-identical; TP8 stays excluded).
2. ``_dsmla_coop_direct_vup_kernel`` SMEM layout non-overlap + ``<= 228 KiB`` static audit for
   all ``(H, ns)`` geometries and verification that ``(H=4, ns=16)`` stays safely gated off.
3. Regression guard confirming the SM103 TP low-M caps stay at ``M <= 8``
   (``BF16_FUSED_MAX_TOKENS == 8``, ``Q_ABSORB_MAX_TOKENS == 8``,
   ``ml4_ix_q_fused.MAX_TOKENS == 8``).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _ds_mla_sparse_decode_kernel as dsmla_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    _coop_direct_vup_key,
    _coop_direct_vup_modes,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_bf16_fused_gemv import (  # noqa: E501
    BF16_FUSED_MAX_TOKENS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_ix_q_fused import (  # noqa: E501
    DEFAULT_MAX_TOKENS as IX_Q_FUSED_DEFAULT_MAX_TOKENS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_ix_q_fused import (  # noqa: E501
    MAX_TOKENS as IX_Q_FUSED_MAX_TOKENS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_ix_q_fused import (  # noqa: E501
    serves as ix_q_fused_serves,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    Q_ABSORB_MAX_TOKENS,
    ml4_mx_gemv,
    prepare_r128c4_weight_scale,
    serves_q_absorb,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    precompile as precompile_ml4_gemv,
)
from tensorrt_llm._utils import get_sm_version

_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="requires GB300/SM103",
)


@pytest.mark.cpu_only
def test_base_m8_caps_preserved_for_bf16_q_absorb_and_ix_q_fused() -> None:
    """Confirm all ``M in (8, 16]`` widenings stay reverted to base ``M <= 8`` caps."""
    assert BF16_FUSED_MAX_TOKENS == 8
    assert M._ML4_BF16_FUSED_MAX_TOKENS == 8
    assert Q_ABSORB_MAX_TOKENS == 8
    assert M._ML4_Q_ABSORB_GEMV_MAX_TOKENS == 8
    assert IX_Q_FUSED_MAX_TOKENS == 8
    assert IX_Q_FUSED_DEFAULT_MAX_TOKENS == 8
    assert M._ML4_IXQ_DEFAULT_MAX_TOKENS == 8

    for n, k in ((512, 6144), (1024, 6144), (2048, 6144)):
        assert serves_q_absorb(n, k, 1)
        assert serves_q_absorb(n, k, 8)
        assert not serves_q_absorb(n, k, 9)
        assert not serves_q_absorb(n, k, 16)

    assert ix_q_fused_serves(1)
    assert ix_q_fused_serves(8)
    assert not ix_q_fused_serves(9)
    assert not ix_q_fused_serves(16)


@pytest.mark.cpu_only
def test_wo_ar_push_gate_and_lamport_skip_publish_elide_self_rank_contract(monkeypatch) -> None:
    """Verify ``_wo_ar_push_for_core`` gates TP4/TP16 (keeping TP8 OFF per 2N silicon stop-gate)
    and ``_lamport.build_workspace`` compiles every ``skip_publish`` collective with
    ``elide_self_rank=False`` so ``y.store`` elision in ``_ml4_mx_gemv_dsl.py`` is 100% sound."""
    fake_lamport = SimpleNamespace(
        state=torch.zeros(6, dtype=torch.int32),
        multicast_base=0x40000,
        rank=0,
        world=4,
        max_rows=32768,
        fused_skip_publish=object(),
        fused_quant_skip_publish=object(),
    )
    assert M._wo_ar_push_for_core(SimpleNamespace(tp_size=4, _lamport=fake_lamport)) is not None
    assert M._wo_ar_push_for_core(SimpleNamespace(tp_size=8, _lamport=fake_lamport)) is None
    fake_tp16 = SimpleNamespace(**{**vars(fake_lamport), "world": 16})
    tup16 = M._wo_ar_push_for_core(SimpleNamespace(tp_size=16, _lamport=fake_tp16))
    assert tup16 is not None and tup16[-2] == 2 and tup16[-1] == 1
    assert M._wo_ar_for_rows(tup16, 16, 2) is None
    assert M._wo_ar_for_rows(tup16, 16, 4) == tup16
    assert M._wo_ar_for_rows(tup16, 16, 8) == tup16
    assert M._wo_ar_for_rows(tup16, 16, 16) == tup16
    assert M._wo_ar_for_rows(tup16, 16, 17) is None

    # Confirm build_workspace compiles every skip_publish variant with elide_self_rank=False across
    # world in {4, 8, 16} on SM103.
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    recorded: dict[str, dict] = {}
    monkeypatch.setattr(_lamport, "ensure_process_group", lambda r, w: None)
    monkeypatch.setattr(_lamport, "check_lamport_topology", lambda flags, world: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 3))
    monkeypatch.setattr(
        symm_mem,
        "empty",
        lambda shape, *, dtype, device: torch.empty(shape, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        symm_mem,
        "rendezvous",
        lambda buf, group: SimpleNamespace(
            multicast_ptr=0x50000,
            get_buffer=lambda peer, shape, dtype: buf,
        ),
    )
    monkeypatch.setattr(dist, "all_reduce", lambda t, op, group: None)
    monkeypatch.setattr(torch, "tensor", lambda v, dtype, device: torch.as_tensor(v, dtype=dtype))
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        torch, "zeros", lambda n, dtype, device: orig_zeros(n, dtype=dtype, device="cpu")
    )

    def _rec(tag: str):
        def _fn(*a, **kw):
            key = tag
            if kw.get("skip_publish"):
                key = f"{tag}_skip_{'mid' if kw.get('ctas_per_row') == 4 else 'low'}"
            recorded[key] = dict(kw)
            return key

        return _fn

    monkeypatch.setattr(_lamport._ar, "compile_pure_for_rank", _rec("pure"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_for_rank", _rec("fused"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_out_quant_for_rank", _rec("quant"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_twoshot_for_rank", _rec("twoshot"))

    for world in (4, 8, 16):
        recorded.clear()
        ws = _lamport.build_workspace(
            hidden=6144, eps=1e-5, max_rows=64, rank=0, world=world, skip_publish=True
        )
        assert ws.fused_skip_publish is not None
        assert ws.fused_quant_skip_publish is not None
        for k, kw in recorded.items():
            if "_skip_" in k:
                assert kw["elide_self_rank"] is False, (world, k, kw)


@pytest.mark.cpu_only
def test_coop_direct_vup_smem_layout_non_overlap_and_h4_ns16_gate() -> None:
    """Verify exact aligned SMEM byte layout for all ``(H, ns)`` geometries in
    ``_dsmla_coop_direct_vup_kernel``: strictly non-overlapping, ``<= 228 KiB``, exact aliasing
    status reported, and ``(H=4, ns=16)`` stays safely gated off in production dispatch."""
    for h in (4, 8, 16):
        for ns in (32, 16, 8):
            layout = dsmla_kernel.coop_direct_vup_smem_layout(h, ns)
            assert layout["total_bytes"] <= dsmla_kernel.COOP_SMEM_LIMIT_BYTES
            regions = layout["regions"]
            ordered = sorted(regions.items(), key=lambda kv: kv[1][0])
            for (_, (_, end_a)), (_, (start_b, _)) in zip(ordered, ordered[1:]):
                assert end_a <= start_b
            for name in ("sKV", "sRaw", "sVb", "sQ", "sP"):
                assert regions[name][0] % 1024 == 0, (h, ns, name, regions[name])
            if ns == 32:
                assert layout["has_ded_vb"] is True
                assert layout["svb_aliases_skv0"] is False
            else:
                assert layout["has_ded_vb"] is False
                assert layout["svb_aliases_skv0"] is True
                assert layout["v_bytes"] <= layout["skv_buf0_bytes"]

    # Production gate keeps ns=32 only (H=4 ns=16 disabled).
    assert _coop_direct_vup_modes(4) == ((32, False),)
    assert _coop_direct_vup_key(4, 4, 32) == (32, False)
    assert _coop_direct_vup_key(4, 8, 16) is None


# =============================================================================
# SM103 GPU numerical parity and CUDA-graph tests for wo ar_push=2
# =============================================================================


def _make_fp8_gemv_inputs(
    m: int, n: int, k: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, k), generator=g, device="cuda") * 0.25).to(torch.bfloat16).contiguous()
    w_bf16 = (torch.randn((n, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16).contiguous()
    w_q, ws_dg = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w_bf16, False)
    ws_r128c4 = prepare_r128c4_weight_scale(ws_dg, k)
    return x, w_q, ws_r128c4, ws_dg


def _try_alloc_single_gpu_multicast(num_bytes: int):
    """Allocate a 1-GPU NVLS multicast-mapped buffer via CUDA Driver API if supported.

    Returns ``(tensor_view, mc_ptr, cleanup_fn)`` or ``None`` if single-GPU multicast creation
    is unavailable on this driver/host.
    """
    import math

    try:
        import cuda.bindings.driver as cuda_driver
    except Exception:
        return None

    def _cu_ok(result, op: str):
        if isinstance(result, tuple):
            err, *vals = result
        else:
            err, vals = result, []
        if err != cuda_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{op} failed with {err}")
        if not vals:
            return None
        return vals[0] if len(vals) == 1 else tuple(vals)

    dev_idx = torch.cuda.current_device()
    try:
        dev = _cu_ok(cuda_driver.cuDeviceGet(dev_idx), "cuDeviceGet")
    except Exception:
        return None

    handle_candidates = (0,)
    fabric_type = getattr(cuda_driver.CUmemAllocationHandleType, "CU_MEM_HANDLE_TYPE_FABRIC", None)
    if fabric_type is not None:
        handle_candidates = (0, int(fabric_type))

    last_err: Exception | None = None
    for handle_type in handle_candidates:
        mc_handle = None
        mem_handle = None
        uc_ptr = None
        mc_ptr = None
        bound = False
        uc_mapped = False
        mc_mapped = False
        aligned_size = 0
        try:
            prop = cuda_driver.CUmulticastObjectProp()
            prop.numDevices = 1
            prop.size = int(num_bytes)
            prop.handleTypes = handle_type
            prop.flags = 0
            mc_gran = int(
                _cu_ok(
                    cuda_driver.cuMulticastGetGranularity(
                        prop,
                        cuda_driver.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM,
                    ),
                    "cuMulticastGetGranularity",
                )
            )
            alloc_prop = cuda_driver.CUmemAllocationProp()
            alloc_prop.type = cuda_driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            alloc_prop.location.type = cuda_driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            alloc_prop.location.id = dev_idx
            alloc_prop.requestedHandleTypes = handle_type
            alloc_gran = int(
                _cu_ok(
                    cuda_driver.cuMemGetAllocationGranularity(
                        alloc_prop,
                        cuda_driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOCATION_GRANULARITY_MINIMUM,
                    ),
                    "cuMemGetAllocationGranularity",
                )
            )
            gran = math.lcm(mc_gran, alloc_gran)
            if gran <= 0:
                raise RuntimeError(f"invalid multicast/allocation granularity {gran}")
            aligned_size = ((int(num_bytes) + gran - 1) // gran) * gran
            prop.size = aligned_size

            mc_handle = _cu_ok(cuda_driver.cuMulticastCreate(prop), "cuMulticastCreate")
            mem_handle = _cu_ok(cuda_driver.cuMemCreate(aligned_size, alloc_prop, 0), "cuMemCreate")
            _cu_ok(cuda_driver.cuMulticastAddDevice(mc_handle, dev), "cuMulticastAddDevice")
            if hasattr(cuda_driver, "cuMulticastBindMem_v2"):
                _cu_ok(
                    cuda_driver.cuMulticastBindMem_v2(
                        mc_handle, dev, 0, mem_handle, 0, aligned_size, 0
                    ),
                    "cuMulticastBindMem_v2",
                )
            else:
                _cu_ok(
                    cuda_driver.cuMulticastBindMem(mc_handle, 0, mem_handle, 0, aligned_size, 0),
                    "cuMulticastBindMem",
                )
            bound = True

            uc_ptr = _cu_ok(
                cuda_driver.cuMemAddressReserve(aligned_size, gran, 0, 0),
                "cuMemAddressReserve(uc)",
            )
            mc_ptr = _cu_ok(
                cuda_driver.cuMemAddressReserve(aligned_size, gran, 0, 0),
                "cuMemAddressReserve(mc)",
            )
            _cu_ok(cuda_driver.cuMemMap(uc_ptr, aligned_size, 0, mem_handle, 0), "cuMemMap(uc)")
            uc_mapped = True
            _cu_ok(cuda_driver.cuMemMap(mc_ptr, aligned_size, 0, mc_handle, 0), "cuMemMap(mc)")
            mc_mapped = True

            access = cuda_driver.CUmemAccessDesc()
            access.location.type = cuda_driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            access.location.id = dev_idx
            access.flags = cuda_driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _cu_ok(
                cuda_driver.cuMemSetAccess(uc_ptr, aligned_size, [access], 1),
                "cuMemSetAccess(uc)",
            )
            _cu_ok(
                cuda_driver.cuMemSetAccess(mc_ptr, aligned_size, [access], 1),
                "cuMemSetAccess(mc)",
            )

            class _CudaArrayView:
                def __init__(self, ptr: int, nbytes: int):
                    self.__cuda_array_interface__ = {
                        "shape": (nbytes // 2,),
                        "typestr": "<i2",
                        "data": (ptr, False),
                        "version": 3,
                    }

            uc_i16 = torch.as_tensor(_CudaArrayView(int(uc_ptr), aligned_size), device="cuda")

            def _cleanup() -> None:
                torch.cuda.synchronize()
                cuda_driver.cuMemUnmap(mc_ptr, aligned_size)
                cuda_driver.cuMemUnmap(uc_ptr, aligned_size)
                cuda_driver.cuMemAddressFree(mc_ptr, aligned_size)
                cuda_driver.cuMemAddressFree(uc_ptr, aligned_size)
                cuda_driver.cuMulticastUnbind(mc_handle, dev, 0, aligned_size)
                cuda_driver.cuMemRelease(mem_handle)
                cuda_driver.cuMemRelease(mc_handle)

            return uc_i16, int(mc_ptr), _cleanup
        except Exception as exc:
            last_err = exc
            if mc_mapped and mc_ptr is not None:
                cuda_driver.cuMemUnmap(mc_ptr, aligned_size)
            if uc_mapped and uc_ptr is not None:
                cuda_driver.cuMemUnmap(uc_ptr, aligned_size)
            if mc_ptr is not None:
                cuda_driver.cuMemAddressFree(mc_ptr, aligned_size)
            if uc_ptr is not None:
                cuda_driver.cuMemAddressFree(uc_ptr, aligned_size)
            if bound and mc_handle is not None:
                cuda_driver.cuMulticastUnbind(mc_handle, dev, 0, aligned_size)
            if mem_handle is not None:
                cuda_driver.cuMemRelease(mem_handle)
            if mc_handle is not None:
                cuda_driver.cuMemRelease(mc_handle)

    if last_err is not None:
        warnings.warn(f"1-GPU NVLS multicast unavailable: {last_err}", UserWarning)
    return None


@_SM103
@pytest.mark.parametrize(
    "shape,world,m",
    [
        ((6144, 512), 16, 4),
        ((6144, 512), 16, 8),
        ((6144, 2048), 4, 4),
        ((6144, 2048), 4, 8),
    ],
)
def test_sm103_wo_ar_push_y_store_elision_and_mode1_slot_parity(
    shape: tuple[int, int], world: int, m: int
) -> None:
    """Verify ``ml4_mx_gemv`` with ``ar_push=2, ar_mode=1`` keeps ``ar_push == 0`` bit-exact,
    elides the dead scalar ``y.store`` (leaving ``y`` untouched when executed on a real 1-GPU
    multicast mapping), and writes exact sanitized bf16 bits into all 3 Lamport ring slots."""
    n, k = shape
    x, w_q, ws_r128c4, ws_dg = _make_fp8_gemv_inputs(m, n, k, seed=9700 + k + m)
    ref_y = ml4_mx_gemv(x, w_q, ws_r128c4, weight_scale_dg=ws_dg)
    expected = ml4_mx_gemv.reference(x, w_q, ws_r128c4)
    torch.testing.assert_close(ref_y.float(), expected.float(), atol=5e-2, rtol=5e-2)

    max_rows = 32
    rank = 0
    mc_alloc = _try_alloc_single_gpu_multicast(3 * world * max_rows * n * 2)
    state = torch.zeros(6, dtype=torch.int32, device="cuda")
    if mc_alloc is None:
        dummy_ar = (0x100000, int(state.data_ptr()), rank, world, max_rows, 2, 1)
        assert precompile_ml4_gemv(w_q, ws_r128c4, m, ar=dummy_ar)
        return

    uc_i16, mc_ptr, cleanup = mc_alloc
    try:
        lamport_view = uc_i16[: 3 * world * max_rows * n].view(3, world, max_rows, n)
        ar_tuple = (mc_ptr, int(state.data_ptr()), rank, world, max_rows, 2, 1)
        assert precompile_ml4_gemv(w_q, ws_r128c4, m, ar=ar_tuple)

        # Sanitized expected bf16 bits: -0.0 (0x8000 / -32768) -> +0.0 (0x0000).
        ref_bits = ref_y.view(torch.int16)
        sanitized_ref = torch.where(ref_bits == -32768, torch.zeros_like(ref_bits), ref_bits)

        for sig in (0, 1, 2, 5):
            slot = sig % 3
            lamport_view.fill_(-32768)  # Lamport -0.0 sentinel
            state[1] = sig
            y_out = ml4_mx_gemv(x, w_q, ws_r128c4, weight_scale_dg=ws_dg, ar=ar_tuple)
            torch.cuda.synchronize()
            got_slot = lamport_view[slot, rank, :m, :]
            assert torch.equal(got_slot, sanitized_ref), (shape, world, m, sig)
            # Untouched slots remain -0.0 sentinel.
            other_slot = (slot + 1) % 3
            assert bool((lamport_view[other_slot, rank, :m, :] == -32768).all())
            assert y_out.shape == (m, n)

        # Explicitly verify y.store elision: pass a pre-poisoned sentinel buffer via _run's
        # compiled kernel invocation path (monkeypatching torch.empty -> pre-filled sentinel)
        # and confirm the ar_push=2 kernel leaves every byte of y completely untouched.
        sentinel_y = torch.full((m, n), 0x1234, dtype=torch.int16, device="cuda").view(
            torch.bfloat16
        )
        orig_empty = torch.empty

        def _poisoned_empty(sz, *a, **kw):
            if tuple(sz) == (m, n) and kw.get("dtype") == torch.bfloat16:
                return sentinel_y
            return orig_empty(sz, *a, **kw)

        lamport_view.fill_(-32768)
        state[1] = 1
        torch.empty = _poisoned_empty
        try:
            got_poison_y = ml4_mx_gemv(x, w_q, ws_r128c4, weight_scale_dg=ws_dg, ar=ar_tuple)
        finally:
            torch.empty = orig_empty
        torch.cuda.synchronize()
        assert got_poison_y.data_ptr() == sentinel_y.data_ptr()
        assert bool((sentinel_y.view(torch.int16) == 0x1234).all()), (
            "expected y.store to be elided when ar_push > 0"
        )
        assert torch.equal(lamport_view[1, rank, :m, :], sanitized_ref)

        # CUDA-graph capture + replay rotating across all 3 Lamport slots without re-capture.
        lamport_view.fill_(-32768)
        state[1] = 0
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ml4_mx_gemv(x, w_q, ws_r128c4, weight_scale_dg=ws_dg, ar=ar_tuple)
        for sig in (0, 1, 2):
            lamport_view.fill_(-32768)
            state[1] = sig
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(lamport_view[sig % 3, rank, :m, :], sanitized_ref)
    finally:
        cleanup()
