# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU control-flow tests and SM103 GPU equivalence/capture/microbenchmark tests for
``DecodeTarget`` zero-quant fused prologue/epilogue."""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm._moe_workspace import (  # noqa: E501
    MoeCommHandle,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm.moe_combine import (  # noqa: E501
    moe_combine_epilogue,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_bf16_fp8_quantize,
    fused_add_rmsnorm_fp8_fp4_quantize,
    fused_add_rmsnorm_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)
from tensorrt_llm._utils import get_sm_version

_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="requires GB300/SM103",
)
_DECODE_ROWS = (4, 8, 16, 48, 64, 96, 128)
_HIDDEN = 6144
_EPS = 1e-5


class _FakeCudaTensor(torch.Tensor):
    """Host tensor claiming ``is_cuda=True`` for CPU-only ``DecodeTarget`` wiring tests."""

    @property
    def is_cuda(self) -> bool:
        return True


def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _gpu_inputs(rows: int, hidden: int, seed: int, gscale_val: float = 120.5):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, hidden, device="cuda", generator=gen) * 1.25).to(torch.bfloat16)
    res = (torch.randn(rows, hidden, device="cuda", generator=gen) * 2.5).to(torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(hidden, device="cuda", generator=gen)).to(torch.bfloat16)
    gs = torch.tensor([gscale_val], dtype=torch.float32, device="cuda")
    return x, res, w, gs


def _assert_fp8_fp4_bit_exact(
    o_bf16: torch.Tensor,
    fp8_c: torch.Tensor,
    fp8_s: torch.Tensor,
    fp4_c: torch.Tensor | None,
    fp4_s: torch.Tensor | None,
    gscale: torch.Tensor | None,
    where: str,
) -> None:
    ref_fp8_c, ref_fp8_s = fp8_quantize_1x128_packed_ue8m0(o_bf16)
    assert torch.equal(fp8_c.view(torch.uint8), ref_fp8_c.view(torch.uint8)), (
        f"{where}: FP8 codes differ from fp8_quantize_1x128_packed_ue8m0"
    )
    assert fp8_s.stride() == ref_fp8_s.stride(), (where, fp8_s.stride(), ref_fp8_s.stride())
    assert torch.equal(fp8_s, ref_fp8_s), f"{where}: FP8 scales differ"
    if fp4_c is not None:
        assert fp4_s is not None and gscale is not None
        ref_fp4_c, ref_fp4_s = fp4_quantize(o_bf16, gscale, 16, False, False)
        assert torch.equal(fp4_c, ref_fp4_c), f"{where}: FP4 codes differ from fp4_quantize"
        assert torch.equal(fp4_s, ref_fp4_s), f"{where}: FP4 scales differ from fp4_quantize"


@pytest.mark.cpu_only
def test_decode_target_fused_quant_guard_and_fallback_conditions() -> None:
    """Verify load-time static weight/gscale guards and runtime M-threshold/aliasing guards."""
    assert M._DECODE_FUSED_QUANT_MIN_ROWS == 65
    w = _fake_cuda(torch.ones(256, dtype=torch.bfloat16))
    gs = _fake_cuda(torch.tensor([10.0], dtype=torch.float32))

    # Load-time static weight & gscale validation.
    assert M._check_fused_quant_weight(w, 256)
    assert M._check_fused_fp4_gscale(gs)
    # Non-CUDA weight must fall back.
    assert not M._check_fused_quant_weight(torch.ones(256, dtype=torch.bfloat16), 256)
    # Hidden dim not divisible by 128 must fall back.
    assert not M._check_fused_quant_weight(_fake_cuda(torch.ones(192, dtype=torch.bfloat16)), 192)
    # Non-bf16 weight must fall back.
    assert not M._check_fused_quant_weight(_fake_cuda(torch.ones(256, dtype=torch.float16)), 256)
    # Invalid gscale must fall back on MoE FP4 path.
    assert not M._check_fused_fp4_gscale(_fake_cuda(torch.ones(2, dtype=torch.float32)))
    assert not M._check_fused_fp4_gscale(_fake_cuda(torch.ones(1, dtype=torch.bfloat16)))

    # Runtime M-threshold crossover: M <= 64 falls back; M >= 65 enables fused quant.
    for low_rows in (1, 4, 16, 32, 64):
        lo_x = _fake_cuda(torch.randn(low_rows, 256, dtype=torch.bfloat16))
        lo_res = _fake_cuda(torch.randn(low_rows, 256, dtype=torch.bfloat16))
        assert not M.DecodeTarget._can_use_fused_quant_runtime(lo_x, lo_res), f"M={low_rows}"
    for high_rows in (65, 72, 96, 128):
        hi_x = _fake_cuda(torch.randn(high_rows, 256, dtype=torch.bfloat16))
        hi_res = _fake_cuda(torch.randn(high_rows, 256, dtype=torch.bfloat16))
        assert M.DecodeTarget._can_use_fused_quant_runtime(hi_x, hi_res), f"M={high_rows}"

    x = _fake_cuda(torch.randn(72, 256, dtype=torch.bfloat16))
    res = _fake_cuda(torch.randn(72, 256, dtype=torch.bfloat16))
    assert M.DecodeTarget._can_use_fused_quant_runtime(x, res)
    # Aliasing x and residual must fall back so in-place residual update cannot corrupt x.
    assert not M.DecodeTarget._can_use_fused_quant_runtime(x, x)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("capturing", [False, True])
def test_decode_target_moe_prequant_and_zero_codes_ready_stall(
    monkeypatch, world_size: int, capturing: bool
) -> None:
    """Captured pre-quantized ``DecodeTarget._moe`` runs ``_dense_prequant`` on side while main
    immediately runs routing -> dispatch -> experts with zero ``_codes_ready`` wait, and threads
    ``emit_fp8`` cleanly on both DEP4 and DEP8 for ``M >= _DECODE_FUSED_QUANT_MIN_ROWS``."""
    events: list[str] = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other) -> None:
            events.append(f"{self.name}.wait_stream({other.name})")

    class _ForbiddenEvent:
        def record(self, *args, **kwargs) -> None:
            raise AssertionError("_codes_ready.record must not be called on pre-quantized path")

        def wait(self, *args, **kwargs) -> None:
            raise AssertionError("_codes_ready.wait must not be called on pre-quantized path")

    main_s = _FakeStream("main")
    side_s = _FakeStream("side")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())

    lamport_ws = object()
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target._codes_ready = _ForbiddenEvent()
    target.core = SimpleNamespace(
        eps=_EPS,
        topk=4,
        local_experts=128 // world_size,
        expert_call_tokens=65536,
        _side_stream=side_s,
        moe_comm=MoeCommHandle(
            lamport=lamport_ws,
            a2a=None,
            dp_group=list(range(world_size)),
            dp_pg=None,
            hidden=128,
            one_shot_max_rows=1024,
            tiled_lamport=True,
        ),
    )

    rows = 72
    o = _fake_cuda(torch.ones((rows, 128), dtype=torch.bfloat16))
    o_fp8 = _fake_cuda(torch.ones((rows, 128), dtype=torch.uint8))
    o_fp8_s = _fake_cuda(torch.ones((rows, 1), dtype=torch.int32))
    fp4_c = _fake_cuda(torch.ones((rows, 64), dtype=torch.uint8))
    fp4_s = _fake_cuda(torch.ones((rows * 8,), dtype=torch.uint8))
    residual = _fake_cuda(torch.full((rows, 128), 2.0, dtype=torch.bfloat16))
    shared_out = _fake_cuda(torch.full((rows, 128), 3.0, dtype=torch.bfloat16))

    def fake_dense_prequant(c, s, L, out=None):
        events.append("dense_prequant")
        assert c is o_fp8 and s is o_fp8_s and out is None
        return shared_out

    def fake_routing(core, m, inp):
        events.append("routing")
        assert inp is o
        return ("ids", "weights")

    def fake_dispatch(c, s, ids, wts, counts, comm):
        events.append("dispatch")
        assert c is fp4_c and s is fp4_s and ids == "ids" and wts == "weights"
        return ("g_c", "g_s", "g_i", "g_w")

    def fake_permuted(core, m, gathered):
        events.append("permuted")
        assert gathered == ("g_c", "g_s", "g_i", "g_w")
        return ("perm", "idx", "gw")

    def fake_sparse_combine(
        perm, idx, gw, ids_own, sh, res, nn, eps, counts, le, ws, *, emit_fp8=False
    ):
        events.append(f"sparse_combine(le={le},emit_fp8={emit_fp8})")
        assert sh is shared_out and res is residual and ws is lamport_ws
        assert le == 128 // world_size
        val = sh + res
        return (val, "next_c", "next_s") if emit_fp8 else val

    target._dense_prequant = fake_dense_prequant
    monkeypatch.setattr(
        M, "_own_codes", lambda *a: (_ for _ in ()).throw(AssertionError("_own_codes called"))
    )
    monkeypatch.setattr(M, "_own_routing", fake_routing)
    monkeypatch.setattr(M, "moe_dispatch", fake_dispatch)
    monkeypatch.setattr(M, "_routed_experts_permuted", fake_permuted)
    monkeypatch.setattr(M, "lamport_moe_combine_sparse", fake_sparse_combine)

    L_moe = SimpleNamespace(moe=object(), next_norm=object())
    counts = (rows,) * world_size

    # Intermediate layer (emit_fp8=True).
    pack_mid = [o, o_fp8, o_fp8_s, fp4_c, fp4_s]
    x_mid, x_fp8_mid, res_mid = target._moe(pack_mid, L_moe, residual, counts, emit_fp8=True)
    assert pack_mid == []
    assert x_fp8_mid == ("next_c", "next_s") and res_mid is residual
    assert torch.equal(x_mid, shared_out + residual)
    if capturing:
        assert events == [
            "side.wait_stream(main)",
            "dense_prequant",
            "routing",
            "dispatch",
            "permuted",
            "main.wait_stream(side)",
            f"sparse_combine(le={128 // world_size},emit_fp8=True)",
        ]
    else:
        assert events == [
            "routing",
            "dense_prequant",
            "dispatch",
            "permuted",
            f"sparse_combine(le={128 // world_size},emit_fp8=True)",
        ]

    # Last layer (emit_fp8=False).
    events.clear()
    pack_last = [o, o_fp8, o_fp8_s, fp4_c, fp4_s]
    x_last, x_fp8_last, res_last = target._moe(pack_last, L_moe, residual, counts, emit_fp8=False)
    assert pack_last == []
    assert x_fp8_last is None and res_last is residual
    assert events[-1] == f"sparse_combine(le={128 // world_size},emit_fp8=False)"


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [1, 4, 16, 32, 64, 65, 72, 96, 128])
def test_decode_target_moe_emit_fp8_row_threshold(monkeypatch, rows: int) -> None:
    """``DecodeTarget._moe`` must force ``emit_fp8=False`` for ``M <= 64`` and allow
    ``emit_fp8=True`` for ``M >= 65`` on the sparse Lamport combine path."""
    seen_emit: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target.core = SimpleNamespace(
        eps=_EPS,
        topk=4,
        local_experts=32,
        expert_call_tokens=65536,
        _side_stream=None,
        moe_comm=MoeCommHandle(
            lamport=object(),
            a2a=None,
            dp_group=[0, 1, 2, 3],
            dp_pg=None,
            hidden=128,
            one_shot_max_rows=1024,
            tiled_lamport=True,
        ),
    )

    o = _fake_cuda(torch.ones((rows, 128), dtype=torch.bfloat16))
    residual = _fake_cuda(torch.full((rows, 128), 2.0, dtype=torch.bfloat16))
    shared_out = _fake_cuda(torch.full((rows, 128), 3.0, dtype=torch.bfloat16))

    target._dense = lambda inp, L: shared_out
    monkeypatch.setattr(M, "_own_routing", lambda core, m, inp: ("ids", "wts"))
    monkeypatch.setattr(M, "_own_codes", lambda m, inp: ("c", "s"))
    monkeypatch.setattr(M, "moe_dispatch", lambda *a: ("gc", "gs", "gi", "gw"))
    monkeypatch.setattr(M, "_routed_experts_permuted", lambda *a: ("perm", "idx", "gw"))
    monkeypatch.setattr(
        M,
        "lamport_moe_combine_sparse",
        lambda perm, idx, gw, ids_own, sh, res, nn, eps, counts, le, ws, *, emit_fp8=False: (
            seen_emit.append(emit_fp8),
            (sh + res, "next_c", "next_s") if emit_fp8 else (sh + res),
        )[1],
    )

    L_moe = SimpleNamespace(moe=object(), next_norm=object())
    out = target._moe(o, L_moe, residual, (rows,) * 4, emit_fp8=True)
    expected_emit = rows >= 65
    assert seen_emit == [expected_emit]
    if expected_emit:
        assert len(out) == 3 and out[1] == ("next_c", "next_s") and out[2] is residual
    else:
        assert len(out) == 2 and out[1] is residual


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_a2a", [False, True])
def test_decode_target_moe_non_sparse_combine_paths_thread_emit_fp8(
    monkeypatch, use_a2a: bool
) -> None:
    """Non-Lamport / A2A / NCCL fallback paths in ``DecodeTarget._moe`` cleanly thread
    ``emit_fp8`` (gated on ``M >= _DECODE_FUSED_QUANT_MIN_ROWS``) and pre-quantized operands."""
    calls: list[str] = []
    a2a_sentinel = object() if use_a2a else None
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target.core = SimpleNamespace(
        eps=_EPS,
        topk=4,
        local_experts=16,
        expert_call_tokens=16,
        _use_pdl=True,
        moe_comm=MoeCommHandle(
            lamport=object(),
            a2a=a2a_sentinel,
            dp_group=list(range(8)),
            dp_pg=None,
            hidden=128,
            one_shot_max_rows=1 if use_a2a else 1024,
            tiled_lamport=not use_a2a,
        ),
    )

    rows = 72
    o = _fake_cuda(torch.ones((rows, 128), dtype=torch.bfloat16))
    o_fp8 = _fake_cuda(torch.ones((rows, 128), dtype=torch.uint8))
    o_fp8_s = _fake_cuda(torch.ones((rows, 1), dtype=torch.int32))
    fp4_c = _fake_cuda(torch.ones((rows, 64), dtype=torch.uint8))
    fp4_s = _fake_cuda(torch.ones((rows * 8,), dtype=torch.uint8))
    residual = _fake_cuda(torch.full((rows, 128), 2.0, dtype=torch.bfloat16))
    shared_out = _fake_cuda(torch.full((rows, 128), 3.0, dtype=torch.bfloat16))
    routed_out = _fake_cuda(torch.full((rows, 128), 5.0, dtype=torch.bfloat16))

    target._dense_prequant = lambda c, s, L, out=None: (calls.append("dense_prequant"), shared_out)[
        1
    ]
    target._routed_experts_fn = lambda *a, **kw: routed_out
    monkeypatch.setattr(M, "_own_routing", lambda core, m, inp: ("ids", "wts"))
    monkeypatch.setattr(M, "moe_dispatch", lambda *a: ("gc", "gs", "gi", "gw"))
    monkeypatch.setattr(M, "moe_combine_payload", lambda *a: None)
    monkeypatch.setattr(
        M, "a2a_moe_combine", lambda r, ws: (calls.append("a2a_combine"), routed_out)[1]
    )
    monkeypatch.setattr(
        M,
        "moe_combine_epilogue",
        lambda r, s, res, nn, eps, *, emit_fp8=False, use_pdl=True: (
            calls.append(f"epilogue(emit_fp8={emit_fp8})"),
            (r + s + res, "ec", "es") if emit_fp8 else (r + s + res),
        )[1],
    )
    monkeypatch.setattr(
        M,
        "moe_combine",
        lambda r, s, res, nn, eps, counts, comm, *, emit_fp8=False, use_pdl=True: (
            calls.append(f"moe_combine(emit_fp8={emit_fp8})"),
            (r + s + res, "mc", "ms") if emit_fp8 else (r + s + res),
        )[1],
    )

    L_moe = SimpleNamespace(moe=object(), next_norm=object())
    counts = (rows,) * 8

    for emit_flag in (True, False):
        calls.clear()
        pack = [o, o_fp8, o_fp8_s, fp4_c, fp4_s]
        x, x_fp8, res_out = target._moe(pack, L_moe, residual, counts, emit_fp8=emit_flag)
        assert pack == []
        assert res_out is residual
        if use_a2a:
            assert calls == ["a2a_combine", "dense_prequant", f"epilogue(emit_fp8={emit_flag})"]
            assert x_fp8 == (("ec", "es") if emit_flag else None)
        else:
            assert calls == ["dense_prequant", f"moe_combine(emit_fp8={emit_flag})"]
            assert x_fp8 == (("mc", "ms") if emit_flag else None)
        assert torch.equal(x, routed_out + shared_out + residual)

    # Below threshold (M=64), emit_fp8=True must be gated down to False on non-sparse paths too.
    lo_rows = 64
    lo_o = _fake_cuda(torch.ones((lo_rows, 128), dtype=torch.bfloat16))
    lo_o_fp8 = _fake_cuda(torch.ones((lo_rows, 128), dtype=torch.uint8))
    lo_o_fp8_s = _fake_cuda(torch.ones((lo_rows, 1), dtype=torch.int32))
    lo_fp4_c = _fake_cuda(torch.ones((lo_rows, 64), dtype=torch.uint8))
    lo_fp4_s = _fake_cuda(torch.ones((lo_rows * 8,), dtype=torch.uint8))
    lo_res = _fake_cuda(torch.full((lo_rows, 128), 2.0, dtype=torch.bfloat16))
    lo_sh = _fake_cuda(torch.full((lo_rows, 128), 3.0, dtype=torch.bfloat16))
    lo_rt = _fake_cuda(torch.full((lo_rows, 128), 5.0, dtype=torch.bfloat16))
    target._dense_prequant = lambda c, s, L, out=None: (calls.append("dense_prequant"), lo_sh)[1]
    target._routed_experts_fn = lambda *a, **kw: lo_rt
    monkeypatch.setattr(M, "a2a_moe_combine", lambda r, ws: (calls.append("a2a_combine"), lo_rt)[1])
    calls.clear()
    lo_pack = [lo_o, lo_o_fp8, lo_o_fp8_s, lo_fp4_c, lo_fp4_s]
    lo_x, lo_x_fp8, lo_res_out = target._moe(lo_pack, L_moe, lo_res, (lo_rows,) * 8, emit_fp8=True)
    assert lo_pack == [] and lo_x_fp8 is None and lo_res_out is lo_res
    if use_a2a:
        assert calls == ["a2a_combine", "dense_prequant", "epilogue(emit_fp8=False)"]
    else:
        assert calls == ["dense_prequant", "moe_combine(emit_fp8=False)"]
    assert torch.equal(lo_x, lo_rt + lo_sh + lo_res)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [16, 64, 72])
@pytest.mark.parametrize("sparse_offload", [False, True])
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_decode_target_forward_and_attention_fp8_threading(
    monkeypatch, rows: int, sparse_offload: bool, capturing: bool, use_pdl: bool
) -> None:
    """End-to-end host trace of ``DecodeTarget.forward`` + ``_attention`` across dense layer 0,
    intermediate MoE layer 1, and last MoE layer 2 verifying unfused fallback for ``M <= 64``,
    fused prologue/epilogue + ``emit_fp8`` threading for ``M >= 65``, and ``use_pdl`` propagation."""
    hidden = 128
    expect_fused = rows >= M._DECODE_FUSED_QUANT_MIN_ROWS
    events: list[str] = []
    seen_pdl: list[tuple[str, bool | None]] = []

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(M, "get_mla_metadata", lambda: ("sched", None))
    monkeypatch.setattr(
        M,
        "flashinfer_rmsnorm",
        lambda h, w, eps, *, use_pdl=None: (
            events.append("norm0"),
            seen_pdl.append(("norm0", use_pdl)),
            h.clone(),
        )[2],
    )
    monkeypatch.setattr(
        M,
        "flashinfer_fused_add_rmsnorm",
        lambda x_in, res, w, eps, *, use_pdl=None: (
            events.append("unfused_add_rmsnorm"),
            seen_pdl.append(("unfused_add_rmsnorm", use_pdl)),
            (x_in, res),
        )[2],
    )
    monkeypatch.setattr(
        M,
        "fused_add_rmsnorm_fp8_quantize",
        lambda wo, res, w, eps, *, use_pdl=True: (
            events.append("fused_dense0_prologue"),
            seen_pdl.append(("fused_dense0_prologue", use_pdl)),
            ("d0_fp8_c", "d0_fp8_s", res),
        )[2],
    )
    monkeypatch.setattr(
        M,
        "fused_add_rmsnorm_bf16_fp8_quantize",
        lambda dense_out, res, w, eps, *, use_pdl=True: (
            events.append("fused_dense0_epilogue"),
            seen_pdl.append(("fused_dense0_epilogue", use_pdl)),
            (dense_out, "l1_fp8_c", "l1_fp8_s", res),
        )[2],
    )
    monkeypatch.setattr(
        M,
        "fused_add_rmsnorm_fp8_fp4_quantize",
        lambda wo, res, w, gs, eps, *, use_pdl=True: (
            events.append("fused_moe_prologue"),
            seen_pdl.append(("fused_moe_prologue", use_pdl)),
            (wo, "m_fp8_c", "m_fp8_s", "m_fp4_c", "m_fp4_s", res),
        )[2],
    )

    seen_prequant_q: list[tuple[int, bool]] = []
    seen_sparse_layers: list[int] = []

    class _FakeSparseStep:
        def __init__(self, cache, state, pos, kv_lens, topk_buf) -> None:
            self._prefetch = None
            self.positions = pos
            self.write_slots = None
            self.cache = SimpleNamespace(arena="arena", offsets={0: 0, 1: 0, 2: 0})
            self.sched = "sparse_sched"

        def prepare(self, layer_idx: int, *, async_on_fetch: bool = False) -> None:
            seen_sparse_layers.append(layer_idx)

        def select(self, layer_idx: int):
            return "sparse_slots"

        def wait_for_write(self, layer_idx: int) -> None:
            pass

        def wait_for_fetch(self, layer_idx: int) -> None:
            pass

    monkeypatch.setattr(M, "SparseDecodeStep", _FakeSparseStep)
    monkeypatch.setattr(
        M,
        "_run_parallel_in_capture",
        lambda fn0, fn1, fork_ev, join_ev, side: (fn0(), fn1()),
    )
    monkeypatch.setattr(
        M,
        "fp8_prequantized_swap_ab_gemm",
        lambda c, s, w, ws, dt, dis, out=None: (
            events.append(f"prequant_wq({c})"),
            torch.zeros((rows, 2 * 4), dtype=torch.bfloat16),
        )[1],
    )
    monkeypatch.setattr(M, "ssmax_q_absorb_rope", lambda *a, **kw: None)
    monkeypatch.setattr(M, "convert_req_index_to_global", lambda *a, **kw: "dense_slots")
    monkeypatch.setattr(M, "flash_mla_sparse_decode", lambda *a, **kw: "lat")
    monkeypatch.setattr(
        M,
        "mla_v_up_fp8_block_scale_linear",
        lambda *a, **kw: _fake_cuda(torch.ones((rows, hidden), dtype=torch.bfloat16)),
    )

    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target._contract_pending = False
    target._norm0 = _fake_cuda(torch.ones(hidden, dtype=torch.bfloat16))
    target._latent_stream = None
    target._latent_fork = None
    target._latent_join = None
    target._keys_fork = None
    target._keys_ready = None
    target._latent_ready = None
    target._codes_ready = None

    def _make_layer(idx: int, is_moe: bool):
        return SimpleNamespace(
            index=idx,
            rope=True,
            nope=2,
            owner=False,
            kv_source=idx,
            wq=f"wq_{idx}",
            wq_s=f"wqs_{idx}",
            k_b=None,
            ssmax_s=None,
            ssmax_b=None,
            v_b_t=None,
            wo=None,
            wo_s=None,
            ffn_norm=_fake_cuda(torch.ones(hidden, dtype=torch.bfloat16)),
            next_norm=_fake_cuda(torch.ones(hidden, dtype=torch.bfloat16)),
            indexer=None,
            moe=(
                SimpleNamespace(gscale=_fake_cuda(torch.tensor([10.0], dtype=torch.float32)))
                if is_moe
                else None
            ),
            can_fused_ffn_quant=True,
            can_fused_next_quant=True,
            can_fused_ffn_fp4_quant=is_moe,
        )

    target._layers = [_make_layer(0, False), _make_layer(1, True), _make_layer(2, True)]
    target.core = SimpleNamespace(
        eps=_EPS,
        _use_pdl=use_pdl,
        heads=2,
        qk_dim=4,
        kv_lora=2,
        lat_dim=4,
        idx_topk=8,
        softmax_scale=0.5,
        dp_group=[0, 1, 2, 3],
        dp_rank=0,
        _stride_factor=32,
        _pool_row=[-1, -1, -1] if sparse_offload else [0, 1, 2],
        _sparse_decode=object() if sparse_offload else None,
        _rope=SimpleNamespace(indexer=None),
    )
    target.step_args = lambda md: dict(
        num_tokens=rows,
        num_seqs=4,
        all_rank_num_tokens=[rows] * 4,
        skip_gen=True,
        req_idx_per_token=torch.zeros(rows, dtype=torch.int32),
        topk_indices_buffer=torch.zeros((rows, 8), dtype=torch.int32),
        kv_lens_cuda=torch.full((4,), 16, dtype=torch.int32),
        block_table=None,
        tokens_per_block=32,
        latent_kv="dense_kv",
        offload_state="state",
    )

    orig_linear_fp8 = M.DecodeTarget._linear_fp8

    def fake_linear_fp8(self_t, x, w, ws):
        events.append(f"linear_fp8({w})")
        return torch.zeros((rows, 2 * 4), dtype=torch.bfloat16)

    del orig_linear_fp8
    target._linear_fp8 = lambda x, w, ws: fake_linear_fp8(target, x, w, ws)
    target._dense = lambda o, L: (
        events.append(f"dense_unfused(L{L.index})"),
        _fake_cuda(torch.ones((rows, hidden), dtype=torch.bfloat16)),
    )[1]
    target._dense_prequant = lambda c, s, L, out=None: (
        events.append(f"dense_prequant({c})"),
        _fake_cuda(torch.ones((rows, hidden), dtype=torch.bfloat16)),
    )[1]

    def fake_moe(o_or_pack, L, res, counts, *, emit_fp8=False):
        eff_emit = bool(emit_fp8) and res.shape[0] >= M._DECODE_FUSED_QUANT_MIN_ROWS
        if expect_fused:
            assert isinstance(o_or_pack, list) and len(o_or_pack) == 5
            o_or_pack.clear()
        else:
            assert not isinstance(o_or_pack, list)
        events.append(f"moe(L{L.index},prequant={expect_fused},emit_fp8={eff_emit})")
        nxt = _fake_cuda(torch.ones((rows, hidden), dtype=torch.bfloat16))
        if eff_emit:
            return nxt, (f"l{L.index + 1}_fp8_c", f"l{L.index + 1}_fp8_s"), res
        return (nxt, None, res) if expect_fused else (nxt, res)

    target._moe = fake_moe

    orig_attn = M.DecodeTarget._attention

    def spy_attn(*args, **kwargs):
        L = args[1]
        x_fp8_ref = kwargs.get("x_fp8_ref")
        seen_prequant_q.append((L.index, bool(x_fp8_ref)))
        return orig_attn(target, *args, **kwargs)

    target._attention = spy_attn

    monkeypatch.setattr(
        M.AutoTuner, "get", classmethod(lambda cls: SimpleNamespace(is_tuning_mode=False))
    )
    inputs_embeds = _fake_cuda(torch.ones((rows, hidden), dtype=torch.bfloat16))
    pos = torch.arange(rows, dtype=torch.int32)
    out = target.forward(None, position_ids=pos, inputs_embeds=inputs_embeds)
    assert out.shape == (rows, hidden)
    if sparse_offload:
        assert seen_sparse_layers == [0, 1, 2]
    else:
        assert seen_sparse_layers == []
    if expect_fused:
        assert seen_prequant_q == [(0, False), (1, True), (2, True)]
        assert events == [
            "norm0",
            "linear_fp8(wq_0)",
            "fused_dense0_prologue",
            "dense_prequant(d0_fp8_c)",
            "fused_dense0_epilogue",
            "prequant_wq(l1_fp8_c)",
            "fused_moe_prologue",
            "moe(L1,prequant=True,emit_fp8=True)",
            "prequant_wq(l2_fp8_c)",
            "fused_moe_prologue",
            "moe(L2,prequant=True,emit_fp8=False)",
        ]
    else:
        assert seen_prequant_q == [(0, False), (1, False), (2, False)]
        assert events == [
            "norm0",
            "linear_fp8(wq_0)",
            "unfused_add_rmsnorm",
            "dense_unfused(L0)",
            "unfused_add_rmsnorm",
            "linear_fp8(wq_1)",
            "unfused_add_rmsnorm",
            "moe(L1,prequant=False,emit_fp8=False)",
            "linear_fp8(wq_2)",
            "unfused_add_rmsnorm",
            "moe(L2,prequant=False,emit_fp8=False)",
        ]
    assert seen_pdl and all(flag is use_pdl for _, flag in seen_pdl), seen_pdl


@pytest.mark.cpu_only
def test_flashinfer_norm_wrappers_propagate_use_pdl_and_preserve_default_callers(
    monkeypatch,
) -> None:
    """``flashinfer_fused_add_rmsnorm`` and ``flashinfer_rmsnorm`` honor explicit ``use_pdl``
    without re-reading ``TRTLLM_ENABLE_PDL``, while preserving default custom-op callers."""
    from tensorrt_llm._torch.modeling_v2.catalog.norm import flashinfer_fused_add_rmsnorm as add_mod
    from tensorrt_llm._torch.modeling_v2.catalog.norm import flashinfer_rmsnorm as rms_mod

    custom_calls: list[str] = []
    direct_add_pdl: list[bool] = []
    direct_rms_calls: list[tuple[bool, bool]] = []
    env_reads: list[int] = []

    def _fake_custom_add(x, res, w, eps):
        custom_calls.append("add")

    def _fake_custom_rms(x, w, eps):
        custom_calls.append("rms")
        return x

    def _fake_direct_add(x, res, w, eps, *, enable_pdl):
        direct_add_pdl.append(enable_pdl)

    def _fake_direct_rms(x, w, eps, *, out=None, enable_pdl):
        direct_rms_calls.append((out is not None, enable_pdl))
        return x if out is None else out

    def _spy_env_pdl() -> bool:
        env_reads.append(1)
        return False

    monkeypatch.setattr(
        torch.ops.trtllm, "flashinfer_fused_add_rmsnorm", _fake_custom_add, raising=False
    )
    monkeypatch.setattr(torch.ops.trtllm, "flashinfer_rmsnorm", _fake_custom_rms, raising=False)
    monkeypatch.setattr(add_mod, "_fused_add_rmsnorm_direct", _fake_direct_add)
    monkeypatch.setattr(rms_mod, "_rmsnorm_into", _fake_direct_rms)
    monkeypatch.setattr(rms_mod, "get_env_enable_pdl", _spy_env_pdl)

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    res = torch.randn(4, 16, dtype=torch.bfloat16)
    w = torch.ones(16, dtype=torch.bfloat16)
    out_buf = torch.empty_like(x)

    # Default callers (use_pdl omitted) keep existing custom-op / env paths.
    add_mod.flashinfer_fused_add_rmsnorm(x, res, w, _EPS)
    rms_mod.flashinfer_rmsnorm(x, w, _EPS)
    rms_mod.flashinfer_rmsnorm(x, w, _EPS, out=out_buf)
    assert custom_calls == ["add", "rms"]
    assert direct_add_pdl == []
    assert direct_rms_calls == [(True, False)]
    assert len(env_reads) == 1

    # Explicit use_pdl=False and use_pdl=True bypass env lookup completely.
    custom_calls.clear()
    direct_add_pdl.clear()
    direct_rms_calls.clear()
    env_reads.clear()
    for flag in (False, True):
        add_mod.flashinfer_fused_add_rmsnorm.is_valid(x, res, w, _EPS, use_pdl=flag)
        add_mod.flashinfer_fused_add_rmsnorm(x, res, w, _EPS, use_pdl=flag)
        rms_mod.flashinfer_rmsnorm.is_valid(x, w, _EPS, use_pdl=flag)
        rms_mod.flashinfer_rmsnorm(x, w, _EPS, use_pdl=flag)
        rms_mod.flashinfer_rmsnorm.is_valid(x, w, _EPS, out=out_buf, use_pdl=flag)
        rms_mod.flashinfer_rmsnorm(x, w, _EPS, out=out_buf, use_pdl=flag)
    assert custom_calls == []
    assert env_reads == []
    assert direct_add_pdl == [False, True]
    assert direct_rms_calls == [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.cpu_only
@pytest.mark.parametrize("env_val,expected_pdl", [("0", False), ("1", True)])
def test_dep_eager_small_row_fallback_and_moe_comm_propagate_load_time_pdl(
    monkeypatch, env_val: str, expected_pdl: bool
) -> None:
    """Load-time ``TRTLLM_ENABLE_PDL`` propagates through DEP eager fused RMSNorm fallback,
    ``moe_combine_epilogue``, and ``build_moe_comm_handle`` -> ``moe_dispatch`` without
    re-reading the environment on eager calls."""
    from tensorrt_llm._torch.modeling_v2.catalog.norm import flashinfer_fused_add_rmsnorm as add_mod
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
        _moe_workspace as ws_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
        moe_dispatch as disp_mod,
    )

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", env_val)
    load_pdl = M.get_env_enable_pdl()
    assert load_pdl is expected_pdl

    # Flip the environment after load; eager calls must still honor ``load_pdl``.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0" if expected_pdl else "1")
    monkeypatch.setattr(
        add_mod,
        "_fused_add_rmsnorm_direct",
        lambda x, res, w, eps, *, enable_pdl: seen_direct.append(enable_pdl),
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "flashinfer_fused_add_rmsnorm",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not hit env custom op")),
        raising=False,
    )

    seen_direct: list[bool] = []
    routed = torch.randn(4, 16, dtype=torch.bfloat16)
    shared = torch.randn(4, 16, dtype=torch.bfloat16)
    residual = torch.randn(4, 16, dtype=torch.bfloat16)
    weight = torch.ones(16, dtype=torch.bfloat16)
    moe_combine_epilogue(routed, shared, residual, weight, _EPS, use_pdl=load_pdl)
    assert seen_direct == [expected_pdl]

    # build_moe_comm_handle stores load-time use_pdl and moe_dispatch forwards it.
    fake_ws = SimpleNamespace(buffer=torch.empty(1))
    monkeypatch.setattr(ws_mod, "build_moe_comm_workspace", lambda *a, **kw: fake_ws)
    mapping = SimpleNamespace(tp_group=[0, 1, 2, 3], tp_rank=0)
    comm = ws_mod.build_moe_comm_handle(
        mapping,
        hidden=6144,
        num_experts=128,
        top_k=4,
        max_num_tokens=1024,
        one_shot_max_rows=1024,
        a2a_world=(4,),
        dp_pg=None,
        use_pdl=load_pdl,
    )
    assert comm.use_pdl is expected_pdl

    seen_dispatch_pdl: list[bool] = []
    monkeypatch.setattr(
        disp_mod,
        "lamport_moe_dispatch",
        lambda *a, **kw: (seen_dispatch_pdl.append(kw["use_pdl"]), (a[0], a[1], a[2], a[3]))[1],
    )
    codes = torch.zeros((4, 3072), dtype=torch.uint8)
    scales = torch.zeros((4 * 384,), dtype=torch.uint8)
    ids = torch.zeros((4, 4), dtype=torch.int32)
    weights = torch.zeros((4, 4), dtype=torch.bfloat16)
    disp_mod.moe_dispatch(codes, scales, ids, weights, [4, 4, 4, 4], comm)
    assert seen_dispatch_pdl == [expected_pdl]


@pytest.mark.cpu_only
@pytest.mark.parametrize("env_val,expected_pdl", [("0", False), ("1", True)])
def test_sparse_mla_builder_and_tp_tep_propagate_load_time_pdl(
    monkeypatch, env_val: str, expected_pdl: bool
) -> None:
    """``cute_dsl_ds_mla_sparse_decode.build`` honors ``TRTLLM_ENABLE_PDL`` when ``use_pdl`` is
    omitted as well as explicit ``use_pdl``, and SM103 TP/TEP forward ``self._use_pdl``."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
        modeling as tep_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp import (  # noqa: E501
        modeling as tp_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
        cute_dsl_ds_mla_sparse_decode as mla_mod,
    )

    recorded: list[tuple[str, bool]] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(mla_mod, "_WorkspacePool", lambda *a, **kw: object())

    def _rec(name: str):
        def _fn(*_a, **kw):
            recorded.append((name, kw["use_pdl"]))
            return (lambda *_x: None, lambda *_x: None) if name == "global_direct" else object()

        return _fn

    for attr, label in (
        ("compile_variant", "cluster"),
        ("compile_direct_variant", "direct"),
        ("_compile_global_variant", "global"),
        ("compile_global_direct_variant", "global_direct"),
        ("compile_coop_direct_vup_variant", "coop_direct_vup"),
        ("compile_combine_vup_variant", "combine_vup"),
    ):
        monkeypatch.setattr(mla_mod._kernel, attr, _rec(label))

    # 1. Omitted use_pdl (existing TP/TEP/default callers) follows TRTLLM_ENABLE_PDL.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", env_val)
    recorded.clear()
    mla_mod.build(0, num_heads=16)
    assert recorded and {flag for _, flag in recorded} == {expected_pdl}
    assert {name for name, _ in recorded} == {
        "cluster",
        "direct",
        "global",
        "global_direct",
        "coop_direct_vup",
        "combine_vup",
    }

    # 2. Explicit use_pdl overrides flipped environment.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0" if expected_pdl else "1")
    recorded.clear()
    mla_mod.build(0, num_heads=16, use_pdl=expected_pdl)
    assert recorded and {flag for _, flag in recorded} == {expected_pdl}

    # 3. SM103 TP and TEP build_kernels propagate self._use_pdl to both builders.
    for mod, cls in (
        (tp_mod, tp_mod.MistralLarge4TpModelingV2),
        (tep_mod, tep_mod.MistralLarge4TepModelingV2),
    ):
        seen_builders: list[tuple[str, bool]] = []
        monkeypatch.setattr(mod, "_rope_tables", lambda *a, **kw: object())
        monkeypatch.setattr(
            mod,
            "build_ds_mla_decode",
            lambda dev, *, num_heads, use_pdl=None: seen_builders.append(("mla", use_pdl)),
        )
        monkeypatch.setattr(
            mod,
            "build_ix_k_cache",
            lambda dev, *, is_neox, cache_contiguous, use_pdl=None: seen_builders.append(
                ("ix_k", use_pdl)
            ),
        )
        core = cls.__new__(cls)
        core.model_config = SimpleNamespace(pretrained_config=object())
        core.w = {
            "lerope_alpha": torch.ones(1),
            "final_norm": torch.ones(1, dtype=torch.bfloat16),
        }
        core.rope_rows = 32
        core.heads = 16
        core._use_pdl = expected_pdl
        core.build_kernels(0)
        assert seen_builders == [
            ("mla", expected_pdl),
            ("ix_k", expected_pdl),
            ("ix_k", expected_pdl),
        ]


@_SM103
@pytest.mark.parametrize("rows", _DECODE_ROWS)
def test_sm103_decode_fused_prologue_and_epilogue_equivalence(rows: int) -> None:
    """Bit-exact / <=1-ULP equivalence of fused vs unfused post-attention norm+FP8+NVFP4
    and post-MoE / post-dense ``emit_fp8`` across decode shapes ``rows in {4..128}``."""
    wo, res, w, gs = _gpu_inputs(rows, _HIDDEN, seed=1000 + rows)
    shared = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)

    # 1. Dense layer-0 post-attention: fused_add_rmsnorm_fp8_quantize vs unfused.
    ref_o, ref_res = flashinfer_fused_add_rmsnorm(wo.clone(), res.clone(), w, _EPS)
    d_fp8_c, d_fp8_s, d_res = fused_add_rmsnorm_fp8_quantize(wo, res.clone(), w, _EPS)
    assert torch.equal(d_res.view(torch.int16), ref_res.view(torch.int16))

    # 2. MoE layer 1..71 post-attention: fused_add_rmsnorm_fp8_fp4_quantize vs unfused.
    o, fp8_c, fp8_s, fp4_c, fp4_s, m_res = fused_add_rmsnorm_fp8_fp4_quantize(
        wo, res.clone(), w, gs, _EPS
    )
    assert torch.equal(m_res.view(torch.int16), ref_res.view(torch.int16))
    ulp = (o.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1, f"rows={rows}: max bf16 ULP diff {int(ulp.max())}"
    assert torch.equal(d_fp8_c.view(torch.uint8), fp8_c.view(torch.uint8))
    assert torch.equal(d_fp8_s, fp8_s)
    _assert_fp8_fp4_bit_exact(o, fp8_c, fp8_s, fp4_c, fp4_s, gs, f"moe_prologue rows={rows}")

    # 3. Dense layer-0 post-MLP emit_fp8: fused_add_rmsnorm_bf16_fp8_quantize vs unfused.
    b_o, b_fp8_c, b_fp8_s, b_res = fused_add_rmsnorm_bf16_fp8_quantize(wo, res.clone(), w, _EPS)
    assert torch.equal(b_res.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(b_o.view(torch.int16), o.view(torch.int16))
    _assert_fp8_fp4_bit_exact(
        b_o, b_fp8_c, b_fp8_s, None, None, None, f"dense0_epilogue rows={rows}"
    )

    # 4. Post-MoE combine epilogue emit_fp8=True vs emit_fp8=False + fp8_quantize.
    ep_res_f = res.clone()
    ep_o, ep_fp8_c, ep_fp8_s = moe_combine_epilogue(wo, shared, ep_res_f, w, _EPS, emit_fp8=True)
    ep_res_u = res.clone()
    ep_ref_o = moe_combine_epilogue(wo, shared, ep_res_u, w, _EPS, emit_fp8=False)
    assert torch.equal(ep_res_f.view(torch.int16), ep_res_u.view(torch.int16))
    assert torch.equal(ep_o.view(torch.int16), ep_ref_o.view(torch.int16))
    _assert_fp8_fp4_bit_exact(
        ep_o, ep_fp8_c, ep_fp8_s, None, None, None, f"moe_epilogue rows={rows}"
    )

    # 5. Pre-quantized wq / mlp_gu GEMM parity against unfused _linear_fp8.
    wq_bf16 = (torch.randn(8192, _HIDDEN, device="cuda") * 0.05).to(torch.bfloat16)
    wq_c, wq_s = fp8_quantize_1x128_packed_ue8m0(wq_bf16)
    ref_c, ref_s = fp8_quantize_1x128_packed_ue8m0(ep_o)
    q_ref = fp8_prequantized_swap_ab_gemm(ref_c, ref_s, wq_c, wq_s, torch.bfloat16, True)
    q_fused = fp8_prequantized_swap_ab_gemm(ep_fp8_c, ep_fp8_s, wq_c, wq_s, torch.bfloat16, True)
    assert torch.equal(q_fused.view(torch.int16), q_ref.view(torch.int16)), (
        f"rows={rows}: prequantized wq GEMM differs from unfused _linear_fp8"
    )


@_SM103
@pytest.mark.parametrize("rows", (4, 16, 64, 128))
def test_sm103_decode_fused_quant_cuda_graph_capture_replay(rows: int) -> None:
    """Verify CUDA-graph capture + multi-replay safety and zero buffer aliasing across
    ``fused_add_rmsnorm_fp8_quantize``, ``fused_add_rmsnorm_bf16_fp8_quantize``,
    ``fused_add_rmsnorm_fp8_fp4_quantize``, and ``moe_combine_epilogue(..., emit_fp8=True)``."""
    wo, res, w, gs = _gpu_inputs(rows, _HIDDEN, seed=2000 + rows)
    shared = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    routed = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    w_next = (1.0 + 0.05 * torch.randn(_HIDDEN, device="cuda")).to(torch.bfloat16)

    # Warm up Triton kernels outside capture.
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        fused_add_rmsnorm_fp8_quantize(wo, res.clone(), w, _EPS)
        fused_add_rmsnorm_bf16_fp8_quantize(wo, res.clone(), w_next, _EPS)
        fused_add_rmsnorm_fp8_fp4_quantize(wo, res.clone(), w, gs, _EPS)
        moe_combine_epilogue(routed, shared, res.clone(), w_next, _EPS, emit_fp8=True)
    torch.cuda.current_stream().wait_stream(warmup_stream)

    # Capture a two-stage decode layer sequence into a single CUDA graph.
    g_wo = wo.clone()
    g_res0 = res.clone()
    g_routed = routed.clone()
    g_shared = shared.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Mirror DecodeTarget.forward: never alias g_res0 with the in-place residual buffer.
        g_res = g_res0.clone()
        g_o, g_fp8_c, g_fp8_s, g_fp4_c, g_fp4_s, g_res = fused_add_rmsnorm_fp8_fp4_quantize(
            g_wo, g_res, w, gs, _EPS
        )
        g_next_x, g_next_c, g_next_s = moe_combine_epilogue(
            g_routed, g_shared, g_res, w_next, _EPS, emit_fp8=True
        )
        # Ensure outputs do not alias static input buffers.
        assert g_o.data_ptr() != g_wo.data_ptr()
        assert g_res.data_ptr() != g_res0.data_ptr()
        assert g_next_x.data_ptr() != g_routed.data_ptr()

    for step in range(4):
        n_wo, n_res0, _, _ = _gpu_inputs(rows, _HIDDEN, seed=3000 + rows * 10 + step)
        n_routed = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
        n_shared = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
        g_wo.copy_(n_wo)
        g_res0.copy_(n_res0)
        g_routed.copy_(n_routed)
        g_shared.copy_(n_shared)
        graph.replay()

        e_res = n_res0.clone()
        e_o, e_fp8_c, e_fp8_s, e_fp4_c, e_fp4_s, e_res = fused_add_rmsnorm_fp8_fp4_quantize(
            n_wo, e_res, w, gs, _EPS
        )
        e_next_x, e_next_c, e_next_s = moe_combine_epilogue(
            n_routed, n_shared, e_res, w_next, _EPS, emit_fp8=True
        )
        assert torch.equal(g_o.view(torch.int16), e_o.view(torch.int16))
        assert torch.equal(g_fp8_c.view(torch.uint8), e_fp8_c.view(torch.uint8))
        assert torch.equal(g_fp8_s, e_fp8_s)
        assert torch.equal(g_fp4_c, e_fp4_c)
        assert torch.equal(g_fp4_s, e_fp4_s)
        assert torch.equal(g_next_x.view(torch.int16), e_next_x.view(torch.int16))
        assert torch.equal(g_next_c.view(torch.uint8), e_next_c.view(torch.uint8))
        assert torch.equal(g_next_s, e_next_s)


@_SM103
@pytest.mark.post_merge
def test_sm103_decode_fused_quant_latency_microbenchmark(record_property) -> None:
    """Measure CUDA-graph replay latency (us/call) for fused vs unfused MoE prologue
    (add+RMSNorm+FP8+NVFP4) and post-MoE epilogue (add2+RMSNorm+FP8) at
    ``M in {4, 8, 16, 48, 64, 96, 128}`` to validate ``_DECODE_FUSED_QUANT_MIN_ROWS``."""
    warmup_iters = 20
    bench_iters = 200
    summary_lines = [
        "[SM103 Decode Fused Quant Microbenchmark (us/layer)]",
        (
            f"{'M':>4} | {'pro_unfused':>11} {'pro_fused':>10} {'pro_delta':>10} {'pro_spd':>8} | "
            f"{'epi_unfused':>11} {'epi_fused':>10} {'epi_delta':>10} {'epi_spd':>8} | "
            f"{'net_71L_ms':>10}"
        ),
    ]
    print(f"\n{summary_lines[0]}")
    print(summary_lines[1])

    def _time_graph(fn) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for _ in range(warmup_iters):
            g.replay()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(bench_iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0 / bench_iters

    for rows in _DECODE_ROWS:
        wo, res, w, gs = _gpu_inputs(rows, _HIDDEN, seed=4000 + rows)
        shared = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
        routed = (torch.randn(rows, _HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
        res_u = res.clone()
        res_f = res.clone()
        res_eu = res.clone()
        res_ef = res.clone()

        def _prologue_unfused():
            o, _ = flashinfer_fused_add_rmsnorm(wo.clone(), res_u, w, _EPS)
            fp4_quantize(o, gs, 16, False, False)
            fp8_quantize_1x128_packed_ue8m0(o)

        def _prologue_fused():
            fused_add_rmsnorm_fp8_fp4_quantize(wo, res_f, w, gs, _EPS)

        def _epilogue_unfused():
            out = moe_combine_epilogue(routed, shared, res_eu, w, _EPS, emit_fp8=False)
            fp8_quantize_1x128_packed_ue8m0(out)

        def _epilogue_fused():
            moe_combine_epilogue(routed, shared, res_ef, w, _EPS, emit_fp8=True)

        pro_u = _time_graph(_prologue_unfused)
        pro_f = _time_graph(_prologue_fused)
        epi_u = _time_graph(_epilogue_unfused)
        epi_f = _time_graph(_epilogue_fused)
        pro_spd = pro_u / max(pro_f, 1e-3)
        epi_spd = epi_u / max(epi_f, 1e-3)
        net_ms = ((pro_u - pro_f) + (epi_u - epi_f)) * 71.0 / 1000.0
        row_line = (
            f"{rows:>4} | {pro_u:>9.2f}us {pro_f:>8.2f}us {pro_f - pro_u:>+8.2f}us {pro_spd:>7.2f}x | "
            f"{epi_u:>9.2f}us {epi_f:>8.2f}us {epi_f - epi_u:>+8.2f}us {epi_spd:>7.2f}x | "
            f"{net_ms:>+8.3f}ms"
        )
        print(row_line)
        summary_lines.append(row_line)
        assert pro_f > 0.0 and epi_f > 0.0

    summary_str = "\n".join(summary_lines)
    record_property("decode_fused_quant_microbench", summary_str)
    warnings.warn(summary_str, UserWarning)
