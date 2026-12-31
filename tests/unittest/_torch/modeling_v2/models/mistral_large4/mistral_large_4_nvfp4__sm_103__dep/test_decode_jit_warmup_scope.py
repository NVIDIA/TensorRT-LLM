# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU control-flow tests and SM103 GPU tests for decode-bounded DeepGEMM JIT warmup scope."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm import (
    fp8_prequantized_swap_ab_gemm as gemm_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    decode_jit_warmup_scope,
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


class _FakeCudaTensor(torch.Tensor):
    """Host tensor reporting ``is_cuda=True`` for CPU-only scope/warmup unit tests."""

    @property
    def is_cuda(self) -> bool:
        return True


def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _make_fake_cuda_inputs(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    cols = -(-(k // 128) // 4)
    m_aligned = (m + 3) // 4 * 4
    act = _fake_cuda(torch.zeros((m, k), dtype=torch.float8_e4m3fn))
    scale_backing = torch.full((m_aligned * cols,), 0x7F7F7F7F, dtype=torch.int32)
    act_scale = _fake_cuda(scale_backing.as_strided((m, cols), (1, m_aligned)))
    weight = _fake_cuda(torch.zeros((n, k), dtype=torch.float8_e4m3fn))
    weight_scale = _fake_cuda(
        torch.full((n * cols,), 0x7F7F7F7F, dtype=torch.int32).as_strided((n, cols), (1, n))
    )
    return act, act_scale, weight, weight_scale


def _patch_fake_cuda_empty(monkeypatch) -> None:
    real_empty = torch.empty
    real_empty_strided = torch.empty_strided

    def _empty(*args, **kwargs):
        kwargs.pop("device", None)
        return _fake_cuda(real_empty(*args, **kwargs))

    def _empty_strided(*args, **kwargs):
        kwargs.pop("device", None)
        return _fake_cuda(real_empty_strided(*args, **kwargs))

    monkeypatch.setattr(torch, "empty", _empty)
    monkeypatch.setattr(torch, "empty_strided", _empty_strided)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (0, ()),
        (1, (1,)),
        (4, (1, 4)),
        (8, (8,)),
        (12, (8, 12)),
        (128, tuple(range(8, 129, 8))),
        (192, tuple(range(8, 193, 8))),
        (256, tuple(range(8, 257, 8))),
    ],
)
def test_decode_jit_warmup_buckets_shape_grid(limit: int, expected: tuple[int, ...]) -> None:
    """Verify exact 8-row decode bucket grid covering every 16-row DeepGEMM layout window."""
    assert gemm_mod._decode_jit_warmup_buckets(limit) == expected
    if expected:
        assert max(expected) == limit


@pytest.mark.cpu_only
@pytest.mark.parametrize("max_m", (128, 256))
def test_decode_jit_warmup_scope_bounds_buckets_and_sets_skip_flag(monkeypatch, max_m: int) -> None:
    """Inside ``decode_jit_warmup_scope(max_m)`` under ``is_tuning_mode=True``:

    1. Every bucket ``(8, 16, ..., max_m)`` is sequentially warmed once per unique
       ``(N, K)`` shape with MN-major ``(1, pad_up(m, 4))`` activation scale strides
       and zero ``M > max_m`` calls;
    2. ``AutoTuner.skip_dynamic_tuning_buckets`` is ``True`` during
       ``torch.ops.trtllm.fp8_prequantized_swap_ab_gemm`` and restored to ``False``
       afterwards (even if the custom op raises);
    3. Subsequent layers sharing the same ``(N, K)`` do not repeat bucket warmup;
    4. Outside the scope (``PrefillTarget``), ``skip_dynamic_tuning_buckets`` stays ``False``.
    """
    monkeypatch.setattr(gemm_mod, "_WARMED_DECODE_SHAPES", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _patch_fake_cuda_empty(monkeypatch)

    tuner = SimpleNamespace(is_tuning_mode=True, skip_dynamic_tuning_buckets=False)
    monkeypatch.setattr(gemm_mod.AutoTuner, "get", classmethod(lambda cls: tuner))

    dg_calls: list[tuple[int, int, int, tuple[int, int], tuple[int, int], bool]] = []
    op_calls: list[tuple[int, int, bool]] = []

    def fake_dg(a_pair, w_pair, out, *, disable_ue8m0_cast=False):
        a, a_s = a_pair
        w, _w_s = w_pair
        dg_calls.append(
            (
                a.size(0),
                w.size(0),
                a.size(1),
                tuple(a_s.stride()),
                tuple(out.shape),
                disable_ue8m0_cast,
            )
        )

    def fake_custom_op(a, a_s, w, w_s, output_dtype=torch.bfloat16, disable_ue8m0_cast=False):
        op_calls.append((a.size(0), w.size(0), tuner.skip_dynamic_tuning_buckets))
        return _fake_cuda(torch.zeros((a.size(0), w.size(0)), dtype=output_dtype))

    monkeypatch.setattr(gemm_mod, "_deep_gemm_fp8_gemm_nt", fake_dg)
    monkeypatch.setattr(torch.ops.trtllm, "fp8_prequantized_swap_ab_gemm", fake_custom_op)

    act, act_s, w1, w1_s = _make_fake_cuda_inputs(max_m, 49152, 6144)
    _, _, w2, w2_s = _make_fake_cuda_inputs(max_m, 8192, 6144)

    with fp8_prequantized_swap_ab_gemm.decode_jit_warmup_scope(max_m):
        # First call for (49152, 6144) warms all buckets up to max_m.
        out1 = fp8_prequantized_swap_ab_gemm(act, act_s, w1, w1_s, torch.bfloat16, True)
        assert out1.shape == (max_m, 49152)
        assert tuner.skip_dynamic_tuning_buckets is False

        # Second call with same (N, K) reuses warmed set (zero extra DeepGEMM warmup calls).
        out1_again = fp8_prequantized_swap_ab_gemm(act, act_s, w1, w1_s, torch.bfloat16, True)
        assert out1_again.shape == (max_m, 49152)
        assert tuner.skip_dynamic_tuning_buckets is False

        # Different (N, K) warms its own bucket grid once.
        out2 = fp8_prequantized_swap_ab_gemm(act, act_s, w2, w2_s, torch.bfloat16, True)
        assert out2.shape == (max_m, 8192)
        assert tuner.skip_dynamic_tuning_buckets is False

    expected_buckets = tuple(range(8, max_m + 1, 8))
    dg_n1 = [c for c in dg_calls if c[1] == 49152]
    dg_n2 = [c for c in dg_calls if c[1] == 8192]
    assert tuple(c[0] for c in dg_n1) == expected_buckets
    assert tuple(c[0] for c in dg_n2) == expected_buckets
    assert all(c[0] <= max_m for c in dg_calls), "must never warm M > max_m inside decode scope"
    for m, n, _k, s_stride, out_shape, dis in dg_calls:
        assert s_stride == (1, (m + 3) // 4 * 4)
        assert out_shape == (m, n)
        assert dis is True
    assert op_calls == [(max_m, 49152, True), (max_m, 49152, True), (max_m, 8192, True)]

    # Outside the decode scope (PrefillTarget): skip_dynamic_tuning_buckets stays False and no
    # decode warmup runs.
    dg_calls.clear()
    op_calls.clear()
    fp8_prequantized_swap_ab_gemm(act, act_s, w1, w1_s, torch.bfloat16, True)
    assert dg_calls == []
    assert op_calls == [(max_m, 49152, False)]
    assert tuner.skip_dynamic_tuning_buckets is False

    # Exception safety: skip_dynamic_tuning_buckets and active scope restore on error.
    def _boom(*_args, **_kwargs):
        assert tuner.skip_dynamic_tuning_buckets is True
        raise RuntimeError("boom")

    monkeypatch.setattr(torch.ops.trtllm, "fp8_prequantized_swap_ab_gemm", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        with decode_jit_warmup_scope(max_m):
            fp8_prequantized_swap_ab_gemm(act, act_s, w1, w1_s, torch.bfloat16, True)
    assert tuner.skip_dynamic_tuning_buckets is False
    assert gemm_mod._active_decode_jit_max_m() == 0


@pytest.mark.cpu_only
def test_decode_jit_warmup_scope_handles_smaller_activation_than_scope_limit(monkeypatch) -> None:
    """When ``scope_max_m > activation.size(0)``, warmup allocates padded scratch up to
    ``scope_max_m`` and warms every bucket up to ``scope_max_m`` cleanly."""
    monkeypatch.setattr(gemm_mod, "_WARMED_DECODE_SHAPES", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _patch_fake_cuda_empty(monkeypatch)

    tuner = SimpleNamespace(is_tuning_mode=True, skip_dynamic_tuning_buckets=False)
    monkeypatch.setattr(gemm_mod.AutoTuner, "get", classmethod(lambda cls: tuner))

    seen_ms: list[int] = []
    seen_strides: list[tuple[int, int]] = []

    def fake_dg(a_pair, w_pair, out, *, disable_ue8m0_cast=False):
        a, a_s = a_pair
        seen_ms.append(a.size(0))
        seen_strides.append(tuple(a_s.stride()))
        assert out.shape == (a.size(0), w_pair[0].size(0))
        assert disable_ue8m0_cast is True

    monkeypatch.setattr(gemm_mod, "_deep_gemm_fp8_gemm_nt", fake_dg)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "fp8_prequantized_swap_ab_gemm",
        lambda a, a_s, w, w_s, output_dtype=torch.bfloat16, disable_ue8m0_cast=False: _fake_cuda(
            torch.zeros((a.size(0), w.size(0)), dtype=output_dtype)
        ),
    )

    act, act_s, w, w_s = _make_fake_cuda_inputs(4, 2048, 512)
    with decode_jit_warmup_scope(32):
        res = fp8_prequantized_swap_ab_gemm(act, act_s, w, w_s, torch.bfloat16, True)
    assert res.shape == (4, 2048)
    assert seen_ms == [8, 16, 24, 32]
    assert seen_strides == [(1, 8), (1, 16), (1, 24), (1, 32)]


@pytest.mark.cpu_only
def test_non_tuning_mode_has_zero_decode_warmup_overhead(monkeypatch) -> None:
    """When ``is_tuning_mode=False``, even inside ``decode_jit_warmup_scope``, neither
    ``_warmup_decode_buckets`` nor ``skip_dynamic_tuning_buckets`` mutation occurs; both
    allocating and ``out=`` fast paths run untouched."""
    monkeypatch.setattr(gemm_mod, "_WARMED_DECODE_SHAPES", set())
    tuner = SimpleNamespace(is_tuning_mode=False, skip_dynamic_tuning_buckets=False)
    monkeypatch.setattr(gemm_mod.AutoTuner, "get", classmethod(lambda cls: tuner))

    def _forbidden_warmup(*_args, **_kwargs):
        raise AssertionError("_warmup_decode_buckets must not run when is_tuning_mode=False")

    monkeypatch.setattr(gemm_mod, "_warmup_decode_buckets", _forbidden_warmup)

    events: list[str] = []

    def fake_dg(a_pair, w_pair, out, *, disable_ue8m0_cast=False):
        events.append(f"dg({a_pair[0].size(0)},{out.size(1)})")

    def fake_custom_op(a, a_s, w, w_s, output_dtype=torch.bfloat16, disable_ue8m0_cast=False):
        assert tuner.skip_dynamic_tuning_buckets is False
        events.append(f"op({a.size(0)},{w.size(0)})")
        return _fake_cuda(torch.zeros((a.size(0), w.size(0)), dtype=output_dtype))

    monkeypatch.setattr(gemm_mod, "_deep_gemm_fp8_gemm_nt", fake_dg)
    monkeypatch.setattr(torch.ops.trtllm, "fp8_prequantized_swap_ab_gemm", fake_custom_op)

    act, act_s, w, w_s = _make_fake_cuda_inputs(16, 1024, 512)
    out_buf = _fake_cuda(torch.empty((16, 1024), dtype=torch.bfloat16))
    with decode_jit_warmup_scope(128):
        r1 = fp8_prequantized_swap_ab_gemm(act, act_s, w, w_s, torch.bfloat16, True)
        r2 = fp8_prequantized_swap_ab_gemm(act, act_s, w, w_s, torch.bfloat16, True, out=out_buf)
    assert r1.shape == (16, 1024)
    assert r2 is out_buf
    assert events == ["op(16,1024)", "dg(16,1024)"]
    assert tuner.skip_dynamic_tuning_buckets is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("tuning_mode", (False, True))
def test_decode_target_forward_enters_decode_jit_warmup_scope_only_when_tuning(
    monkeypatch, tuning_mode: bool
) -> None:
    """Verify ``DecodeTarget.forward()`` enters ``decode_jit_warmup_scope(rows)`` iff
    ``AutoTuner.get().is_tuning_mode`` is ``True``, and exits cleanly after the layer loop."""
    rows, hidden = 128, 128
    tuner = SimpleNamespace(is_tuning_mode=tuning_mode, skip_dynamic_tuning_buckets=False)
    monkeypatch.setattr(M.AutoTuner, "get", classmethod(lambda cls: tuner))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(M, "get_mla_metadata", lambda: ("sched", None))
    monkeypatch.setattr(M, "flashinfer_rmsnorm", lambda h, w, eps, *, use_pdl=None: h.clone())
    monkeypatch.setattr(
        M, "flashinfer_fused_add_rmsnorm", lambda x, res, w, eps, *, use_pdl=None: (x, res)
    )

    seen_scope_max_m: list[int] = []
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target._contract_pending = False
    target._norm0 = torch.ones(hidden, dtype=torch.bfloat16)
    target._layers = [
        SimpleNamespace(
            index=0,
            moe=None,
            ffn_norm=torch.ones(hidden, dtype=torch.bfloat16),
            next_norm=torch.ones(hidden, dtype=torch.bfloat16),
            can_fused_ffn_quant=False,
            can_fused_next_quant=False,
        )
    ]
    target.core = SimpleNamespace(
        eps=1e-5,
        lat_dim=512,
        idx_topk=8,
        dp_group=[0, 1, 2, 3],
        dp_rank=0,
        _sparse_decode=None,
        _use_pdl=False,
    )
    target.step_args = lambda md: dict(
        num_tokens=rows,
        num_seqs=32,
        all_rank_num_tokens=[rows] * 4,
        skip_gen=True,
        req_idx_per_token=torch.zeros(rows, dtype=torch.int32),
        topk_indices_buffer=torch.zeros((rows, 8), dtype=torch.int32),
        kv_lens_cuda=torch.full((32,), 16, dtype=torch.int32),
    )

    def spy_attention(*_args, **_kwargs):
        seen_scope_max_m.append(gemm_mod._active_decode_jit_max_m())
        return torch.ones((rows, hidden), dtype=torch.bfloat16)

    def spy_dense(_o, _L):
        seen_scope_max_m.append(gemm_mod._active_decode_jit_max_m())
        return torch.ones((rows, hidden), dtype=torch.bfloat16)

    target._attention = spy_attention
    target._dense = spy_dense

    inputs_embeds = torch.ones((rows, hidden), dtype=torch.bfloat16)
    pos = torch.arange(rows, dtype=torch.int32)
    out = target.forward(None, position_ids=pos, inputs_embeds=inputs_embeds)
    assert out.shape == (rows, hidden)
    assert seen_scope_max_m == ([rows, rows] if tuning_mode else [0, 0])
    assert gemm_mod._active_decode_jit_max_m() == 0


@_SM103
def test_sm103_decode_scoped_jit_warmup_matches_reference_without_oom(monkeypatch) -> None:
    """On SM103 GPU, decode-scoped Autotuner warmup at ``M=128`` warms only ``<= 128`` rows
    (never pulling up to ``M=4096``), succeeds without OOM, and produces bitwise-exact outputs
    across ``M in (4, 8, 16, 48, 64, 96, 128)`` matching the FP32 reference."""
    monkeypatch.setattr(gemm_mod, "_WARMED_DECODE_SHAPES", set())
    gen = torch.Generator(device="cuda").manual_seed(2026)
    n, k = 8192, 6144
    w_bf16 = (torch.randn(n, k, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    w_c, w_s = fp8_quantize_1x128_packed_ue8m0(w_bf16)

    x_128 = (torch.randn(128, k, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    a128_c, a128_s = fp8_quantize_1x128_packed_ue8m0(x_128)

    with autotune(), decode_jit_warmup_scope(128):
        tuned_128 = fp8_prequantized_swap_ab_gemm(a128_c, a128_s, w_c, w_s, torch.bfloat16, True)
    assert AutoTuner.get().skip_dynamic_tuning_buckets is False
    assert gemm_mod._active_decode_jit_max_m() == 0

    ref_128 = fp8_prequantized_swap_ab_gemm.reference(
        a128_c, a128_s, w_c, w_s, torch.bfloat16, True
    )
    row_scale = ref_128.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    max_rel = ((tuned_128.float() - ref_128.float()).abs() / row_scale).max().item()
    assert max_rel <= 4.0 * (2.0**-7), f"M=128 tuned output exceeds 4 bf16 ULP: {max_rel}"

    for m in _DECODE_ROWS:
        xm = x_128[:m]
        ac, as_ = fp8_quantize_1x128_packed_ue8m0(xm)
        got = fp8_prequantized_swap_ab_gemm(ac, as_, w_c, w_s, torch.bfloat16, True)
        buf = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        got_out = fp8_prequantized_swap_ab_gemm(ac, as_, w_c, w_s, torch.bfloat16, True, out=buf)
        assert got_out.data_ptr() == buf.data_ptr()
        assert torch.equal(got.view(torch.int16), tuned_128[:m].view(torch.int16)), (
            f"m={m}: decode output differs from leading rows of M=128 tuned output"
        )
        assert torch.equal(got_out.view(torch.int16), got.view(torch.int16)), (
            f"m={m}: out= path differs from allocating path"
        )
