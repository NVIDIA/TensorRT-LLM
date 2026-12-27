# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _torch.modeling_v2._validating import validating

from tensorrt_llm._torch import cute_dsl_utils
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
    flash_attention_4 as fa4_catalog_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3AttentionRuntime,
    H3CuteFMHAAttention,
    H3SkipSoftmax,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    cute_fmha as cute_adapter_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    dit_attn_cute as kernel_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.dit_attn_cute import (
    MIN_DISPATCH_SEQ_LEN,
    H3DitAttnCuteCache,
    h3_dit_attn_cute,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import QuantAttentionConfig

_BF16_U = 2.0**-8


def _float64_reference_and_elem_scale(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return float64 exact attention output and ``sum_j p_ij |v_je|`` in BSHD layout."""
    qh = q.transpose(1, 2).double()
    kh = k.transpose(1, 2).double()
    vh = v.transpose(1, 2).double()
    probs = ((qh @ kh.transpose(-1, -2)) * kernel_mod.SCALE).softmax(-1)
    ref = (probs @ vh).transpose(1, 2)
    elem_scale = (probs @ vh.abs()).transpose(1, 2)
    return ref, elem_scale


def _assert_bf16_rounding_bounds(
    out: torch.Tensor, ref: torch.Tensor, elem_scale: torch.Tensor
) -> None:
    """Assert lossless BF16 accuracy against float64 reference using ``u = 2^-8`` bounds."""
    assert torch.isfinite(out).all()
    diff = (out.double() - ref).abs()
    elem_limit = 3.0 * _BF16_U * elem_scale + 1e-6
    assert (diff <= elem_limit).all(), (
        f"Max element error ratio to u: {(diff / (elem_scale + 1e-12)).max().item() / _BF16_U:.3f}u"
    )
    row_err = diff.norm(dim=-1)
    row_ref = ref.norm(dim=-1).clamp_min(1e-6)
    rel_row = row_err / row_ref
    assert (rel_row <= 4.0 * _BF16_U).all(), (
        f"Max row rel L2 error: {rel_row.max().item() / _BF16_U:.3f}u"
    )
    assert rel_row.median().item() <= _BF16_U, (
        f"Median row rel L2 error: {rel_row.median().item() / _BF16_U:.3f}u"
    )


def _expected_certified(q: torch.Tensor, k: torch.Tensor, kv_len: int) -> torch.Tensor:
    """Compute exact per-head norm certification flags matching ``h3_dit_attn_certify_heads_cute``."""
    weight_shift = kernel_mod._compute_weight_shift(kv_len)
    limit_sq = kernel_mod._compute_norm_limit_sq(weight_shift)
    q_max = q.float().square().sum(dim=-1).amax(dim=(0, 1))
    k_max = k.float().square().sum(dim=-1).amax(dim=(0, 1))
    return (((q_max + 1.0) * (k_max + 1.0)) <= limit_sq).to(torch.int32)


def _expected_retry_flags(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Compute exact per-CTA Pass-1 retry flags from float64 scores."""
    q_len, kv_len, heads = q.shape[1], k.shape[1], q.shape[2]
    weight_shift = kernel_mod._compute_weight_shift(kv_len)
    group_tiles = (q_len + kernel_mod.CLUSTER_M - 1) // kernel_mod.CLUSTER_M
    qh = q.transpose(1, 2).double()
    kh = k.transpose(1, 2).double()
    scores = (qh @ kh.transpose(-1, -2)) * kernel_mod.SCALE_LOG2 - weight_shift
    row_max = scores.amax(dim=-1)
    log2_total = row_max + torch.log2(torch.exp2(scores - row_max.unsqueeze(-1)).sum(dim=-1))
    bad_row = (
        (log2_total < math.log2(1e-20))
        | (log2_total > math.log2(1e20))
        | ~torch.isfinite(log2_total)
    )[0]
    flags = torch.zeros(heads * group_tiles * 2, dtype=torch.int32, device=q.device)
    for h in range(heads):
        for pair_idx in range(group_tiles):
            base = pair_idx * kernel_mod.CLUSTER_M
            for peer in (0, 1):
                r0 = base + peer * kernel_mod.M
                r1 = base + kernel_mod.PAIR_M + peer * kernel_mod.M
                hit = (
                    r0 < q_len and bool(bad_row[h, r0 : min(r0 + kernel_mod.M, q_len)].any())
                ) or (r1 < q_len and bool(bad_row[h, r1 : min(r1 + kernel_mod.M, q_len)].any()))
                flags[(h * group_tiles + pair_idx) * 2 + peer] = int(hit)
    return flags


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "supported"),
    [
        ((10, 0), True),
        ((10, 3), True),
        ((10, 7), False),
        ((12, 0), False),
        ((9, 0), False),
    ],
)
def test_dit_attn_cute_admits_blackwell_sm100_and_sm103_only(monkeypatch, capability, supported):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert kernel_mod._is_supported_device(torch.device("cuda", 0)) is supported


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("target", "available_devices"),
    [
        ("sm_100a", {100}),
        ("sm_100f", {100}),
        ("sm_103a", {103}),
        ("sm_107a", set()),
        ("sm_120a", set()),
        ("sm_90a", set()),
    ],
)
def test_dit_attn_cute_requires_matching_process_target(monkeypatch, target, available_devices):
    capabilities = {
        torch.device("cuda", 0): (10, 0),
        torch.device("cuda", 1): (10, 3),
        torch.device("cuda", 2): (10, 7),
        torch.device("cuda", 3): (12, 0),
    }
    monkeypatch.setattr(kernel_mod, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "_cute_dsl_process_target", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    monkeypatch.setattr(
        cute_dsl_utils,
        "BaseDSL",
        SimpleNamespace(
            _get_dsl=lambda: SimpleNamespace(get_arch_enum=lambda: SimpleNamespace(name=target))
        ),
        raising=False,
    )
    for device, (major, minor) in capabilities.items():
        assert kernel_mod.dit_attn_cute_available(device) is (
            major * 10 + minor in available_devices
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_sms", "expected_clusters"),
    [(148, 74), (152, 76), (160, 80), (1, 1)],
)
def test_device_pass2_clusters_reads_sm_count_dynamically(monkeypatch, num_sms, expected_clusters):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(multi_processor_count=num_sms),
    )
    assert kernel_mod._device_pass2_clusters(torch.device("cuda", 0)) == expected_clusters


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_sms", "seq_len", "heads", "expected_main"),
    [
        # 148-SM B200: 74 clusters x 512 rows = 37,888 boundary.
        (148, 37912, 7, 37888),
        (148, 37912, 14, 37888),
        (148, 37912, 28, 37888),
        # U=1 (56 heads): 2 * 56 > 74 clusters, so one call avoids an 896-block split-key tail.
        (148, 37912, 56, 0),
        # Exact boundary or below boundary needs no tail split.
        (148, 37888, 7, 0),
        (148, 37872, 7, 0),
        # 152-SM GB200: 76 clusters x 512 rows = 38,912 boundary.
        (152, 37912, 7, 0),
        (152, 37912, 28, 0),
        (152, 38920, 7, 38912),
        (152, 38920, 56, 0),
    ],
)
def test_tail_split_rows_derives_boundaries_from_sm_count(
    monkeypatch, num_sms, seq_len, heads, expected_main
):
    class _StubCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)

        def __init__(self, shape):
            self.shape = shape

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(multi_processor_count=num_sms),
    )
    t = _StubCudaTensor((1, seq_len, heads, kernel_mod.D))
    assert h3_dit_attn_cute.tail_split_rows(t, t, t) == expected_main


@pytest.mark.cpu_only
def test_norm_limit_sq_bounds_certified_exponents():
    assert kernel_mod._CERT_EXP_BOUND <= 125
    for kv_len in (128, 2048, 32769, 37912, 65536):
        shift = kernel_mod._compute_weight_shift(kv_len)
        limit_sq = kernel_mod._compute_norm_limit_sq(shift)
        max_score_log2 = math.sqrt(limit_sq) * kernel_mod.SCALE_LOG2
        assert max_score_log2 + shift <= kernel_mod._CERT_EXP_BOUND
        assert -max_score_log2 - shift >= -kernel_mod._CERT_EXP_BOUND
    assert kernel_mod._compute_norm_limit_sq(kernel_mod._CERT_EXP_BOUND) == 0.0
    assert kernel_mod._compute_norm_limit_sq(kernel_mod._CERT_EXP_BOUND + 5) == 0.0


@pytest.mark.cpu_only
def test_use_polynomial_enabled_on_sm100_only():
    assert kernel_mod._use_polynomial_for_capability((10, 0)) is True
    assert kernel_mod._use_polynomial_for_capability((10, 3)) is False


@pytest.mark.cpu_only
def test_cache_reuses_high_water_mark_workspace_and_releases_on_cleanup(monkeypatch):
    def _fail_cuda():
        raise AssertionError("CPU workspace lookup must not query torch.cuda.current_device()")

    monkeypatch.setattr(torch.cuda, "current_device", _fail_cuda)
    runtime = H3AttentionRuntime()
    cache = runtime.get_resource(H3DitAttnCuteCache)
    cpu = torch.device("cpu")

    f1, p1, c1 = cache.get_workspace(cpu, total_clusters=10, heads=7, norm_tiles=8)
    assert f1.shape == (22,) and p1.shape == (7, 2, 8) and c1.shape == (7,)
    assert cache.last_flags is f1 and cache.last_certified is c1
    assert (cpu, 7) in cache.workspaces
    ptr_f1, ptr_p1 = f1.data_ptr(), p1.data_ptr()

    # Smaller request reuses the exact same backing buffers without growing dict entries.
    f2, p2, c2 = cache.get_workspace(cpu, total_clusters=4, heads=7, norm_tiles=3)
    assert len(cache.workspaces) == 1
    assert f2.shape == (10,) and p2.shape == (7, 2, 3) and c2 is c1
    assert f2.data_ptr() == ptr_f1 and p2.data_ptr() == ptr_p1

    # Larger request grows the backing buffer in place under the same (device, heads) key.
    f3, p3, c3 = cache.get_workspace(cpu, total_clusters=20, heads=7, norm_tiles=16)
    assert len(cache.workspaces) == 1
    assert f3.shape == (42,) and p3.shape == (7, 2, 16) and c3 is c1
    assert cache.last_flags is f3

    t1 = cache.get_tail_lengths(cpu, 128)
    t2 = cache.get_tail_lengths(cpu, 128)
    assert t1 is t2 and t1.device == cpu and t1.tolist() == [128]
    assert (cpu, 128) in cache.tail_lengths

    runtime.cleanup()
    assert not cache.workspaces
    assert not cache.tail_lengths
    assert cache.last_flags is None
    assert cache.last_certified is None


@pytest.mark.cpu_only
def test_op_wrapper_signature_parity_for_is_valid_and_reference(monkeypatch):
    q = torch.randn((1, 8, 2, kernel_mod.D), dtype=torch.bfloat16)
    k = torch.randn((1, 8, 2, kernel_mod.D), dtype=torch.bfloat16)
    v = torch.randn((1, 8, 2, kernel_mod.D), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cache = H3DitAttnCuteCache()

    ref = h3_dit_attn_cute.reference(
        q, k, v, out=out, workspace_cache=cache, return_flags=True, use_polynomial=False
    )
    assert ref.shape == q.shape and ref.dtype == q.dtype

    # Exercise OpWrapper validating() forwarding with all keyword-only __call__ arguments.
    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    q_c, k_c, v_c, out_c = (t.as_subclass(_FakeCuda) for t in (q, k, v, out))
    with pytest.raises(AssertionError, match="must not overlap q"):
        h3_dit_attn_cute.is_valid(q_c, k_c, v_c, out=q_c)
    # Disjoint head slices from one allocation are valid; partially overlapping slices are rejected.
    shared_buf = torch.randn((1, 8, 4, kernel_mod.D), dtype=torch.bfloat16)
    q_slice = shared_buf[:, :, :2, :].as_subclass(_FakeCuda)
    out_disjoint = shared_buf[:, :, 2:, :].as_subclass(_FakeCuda)
    out_partial = shared_buf[:, :, 1:3, :].as_subclass(_FakeCuda)
    h3_dit_attn_cute.is_valid(q_slice, k_c, v_c, out=out_disjoint)
    with pytest.raises(AssertionError, match="must not overlap q"):
        h3_dit_attn_cute.is_valid(q_slice, k_c, v_c, out=out_partial)

    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.dit_attn_cute.run_dit_attn_cute",
        lambda q_, k_, v_, o_, **_kw: (
            o_.copy_(h3_dit_attn_cute.reference(q_, k_, v_)),
            torch.zeros(4, dtype=torch.int32),
        )[1],
    )
    with validating(h3_dit_attn_cute):
        res = h3_dit_attn_cute(
            q_c,
            k_c,
            v_c,
            out=out_c,
            workspace_cache=cache,
            return_flags=False,
            use_polynomial=False,
        )
    assert torch.equal(res, ref)


@pytest.mark.cpu_only
def test_compile_failure_propagates_without_latching(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(kernel_mod, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(kernel_mod, "cute_dsl_target_matches", lambda _: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _d: _NullContext())
    monkeypatch.setattr(kernel_mod, "_compiled", {})
    monkeypatch.setattr(kernel_mod, "allocate_workspace", lambda *a: (None, None, None))
    monkeypatch.setattr(kernel_mod, "BFloat16", object(), raising=False)
    monkeypatch.setattr(kernel_mod, "Int32", lambda v=0: ("i32", v), raising=False)
    monkeypatch.setattr(kernel_mod, "Float32", lambda v=0.0: ("f32", v), raising=False)
    monkeypatch.setattr(kernel_mod, "_launch_dit_attn", object(), raising=False)
    monkeypatch.setattr(
        kernel_mod, "make_fake_tensor", lambda *a, **kw: ("fake", a, kw), raising=False
    )
    monkeypatch.setattr(
        kernel_mod,
        "make_fake_compact_tensor",
        lambda *a, **kw: ("fake_compact", a, kw),
        raising=False,
    )
    monkeypatch.setattr(kernel_mod, "make_fake_stream", lambda **kw: ("stream", kw), raising=False)

    compile_attempts = 0
    calls: list[tuple[int, ...]] = []

    def _fake_compile(*_args, **_kwargs):
        nonlocal compile_attempts
        compile_attempts += 1
        if compile_attempts == 1:
            raise RuntimeError("transient compile error")
        return lambda q_v, k_v, v_v, o_v, *_ws: (
            o_v.fill_(1.5),
            calls.append(tuple(q_v.shape)),
        )

    monkeypatch.setattr(
        kernel_mod,
        "cute",
        SimpleNamespace(sym_int=lambda **_kw: ("sym", _kw), compile=_fake_compile),
    )

    class _FakeCuda(torch.Tensor):
        @property
        def device(self):
            return device

    q = torch.zeros((1, 16, 2, kernel_mod.D), dtype=torch.bfloat16).as_subclass(_FakeCuda)
    backing = torch.full((1, 16, 4, kernel_mod.D), -7.0, dtype=torch.bfloat16)
    out = backing[:, :, ::2, :].as_subclass(_FakeCuda)

    with pytest.raises(RuntimeError, match="transient compile error"):
        kernel_mod.run(q, q, q, out)
    assert len(kernel_mod._compiled) == 0
    assert kernel_mod.dit_attn_cute_available(device) is True

    kernel_mod.run(q, q, q, out)
    assert compile_attempts == 2
    assert len(kernel_mod._compiled) == 1
    assert calls == [(16, 2, kernel_mod.D)]
    assert torch.equal(out, torch.full_like(out, 1.5))
    assert torch.equal(backing[:, :, 1::2, :], torch.full_like(backing[:, :, 1::2, :], -7.0))

    # Different weight_shift bucket, head count, and strided view reuse the same compiled binary.
    q2 = torch.zeros((1, 40, 5, kernel_mod.D), dtype=torch.bfloat16).as_subclass(_FakeCuda)
    k2 = torch.zeros((1, 33000, 5, kernel_mod.D), dtype=torch.bfloat16).as_subclass(_FakeCuda)
    o2 = torch.zeros_like(q2).as_subclass(_FakeCuda)
    kernel_mod.run(q2[:, :, :3], k2[:, :, :3], k2[:, :, :3], o2[:, :, :3])
    assert compile_attempts == 2
    assert len(kernel_mod._compiled) == 1


@pytest.mark.cpu_only
def test_h3_cute_adapter_dispatch_and_fallback_gates(monkeypatch):
    """Verify H3CuteFMHAAttention rejects ineligible shapes/dtypes/recipes without host sync."""
    runtime = H3AttentionRuntime()
    dense = H3CuteFMHAAttention(None, num_heads=7, head_dim=kernel_mod.D, runtime=runtime)
    quant = H3CuteFMHAAttention(
        QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
        num_heads=7,
        head_dim=kernel_mod.D,
        runtime=runtime,
    )
    sparse = H3CuteFMHAAttention(
        None,
        num_heads=7,
        head_dim=kernel_mod.D,
        sparse_params=H3SkipSoftmax(threshold=8.0, disabled_until_timestep=None),
        runtime=runtime,
    )
    assert dense.is_dense and dense.accepted_inputs == frozenset({"valid_seq_len"})
    assert not quant.is_dense and quant.accepted_inputs == frozenset()
    assert not sparse.is_dense and sparse.accepted_inputs == frozenset({"timestep"})

    q_short = torch.randn((1, 16, 7, kernel_mod.D), dtype=torch.bfloat16)
    mask = torch.ones((1, 16), dtype=torch.bool)
    with pytest.raises(NotImplementedError, match="valid_seq_len"):
        dense.forward(q_short, q_short, q_short, key_padding_mask=mask)
    with pytest.raises(NotImplementedError, match="unpadded"):
        quant.forward(q_short, q_short, q_short, valid_seq_len=10)
    with pytest.raises(ValueError, match="host integer"):
        dense.forward(q_short, q_short, q_short, valid_seq_len=torch.tensor(10))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="host integer"):
        dense.forward(q_short, q_short, q_short, valid_seq_len=-1)
    assert torch.equal(
        dense.forward(q_short, q_short, q_short, valid_seq_len=0), torch.zeros_like(q_short)
    )

    # Short padded dense call routes to SDPA prefix fallback with zero CuTe-DSL calls.
    dit_calls: list[tuple[int, int]] = []
    cute_calls: list[tuple[int, int]] = []
    sdpa_calls: list[tuple[int, int]] = []

    monkeypatch.setattr(
        cute_adapter_mod,
        "run_cute_fmha",
        lambda q_, k_, v_, *_a, **_kw: (cute_calls.append((q_.shape[1], k_.shape[1])), q_)[1],
    )
    monkeypatch.setattr(
        cute_adapter_mod,
        "_sdpa_prefix_output",
        lambda q_, k_, v_, *_a, **_kw: (sdpa_calls.append((q_.shape[1], k_.shape[1])), q_)[1],
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.dit_attn_cute.run_dit_attn_cute",
        lambda q_, k_, v_, o_, **_kw: (dit_calls.append((q_.shape[1], k_.shape[1])), None)[1],
    )
    monkeypatch.setattr(dense, "_dit_attn_available", lambda _dev: True)
    monkeypatch.setattr(fa4_catalog_mod.flash_attention_4, "split_key_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=148),
    )

    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _cuda_like(seq: int, heads: int = 7, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.empty((1, seq, heads, kernel_mod.D), dtype=dtype).as_subclass(_FakeCuda)

    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        # Short BF16 unpadded -> falls back to cute_fmha, never calls h3_dit_attn_cute.
        dense.forward(_cuda_like(64), _cuda_like(64), _cuda_like(64))
        assert not dit_calls and cute_calls == [(64, 64)]

        # Short BF16 with host valid_seq_len -> falls back to SDPA prefix, never calls h3_dit_attn_cute.
        dense.forward(_cuda_like(64), _cuda_like(64), _cuda_like(64), valid_seq_len=50)
        assert not dit_calls and sdpa_calls == [(64, 50)]

        # FP16 long -> falls back to cute_fmha, never calls h3_dit_attn_cute.
        q_fp16 = _cuda_like(MIN_DISPATCH_SEQ_LEN * 2, dtype=torch.float16)
        dense.forward(q_fp16, q_fp16, q_fp16)
        assert not dit_calls and cute_calls[-1] == (
            MIN_DISPATCH_SEQ_LEN * 2,
            MIN_DISPATCH_SEQ_LEN * 2,
        )

        # Eligible long BF16 with host valid_seq_len -> dispatches to h3_dit_attn_cute.
        q_long = _cuda_like(4096)
        dense.forward(q_long, q_long, q_long, valid_seq_len=4090)
        assert dit_calls == [(4096, 4090)]

        # Quantized and skip-softmax modes route through cute_fmha and never dispatch to dit_attn.
        quant.forward(q_long, q_long, q_long)
        sparse.forward(q_long, q_long, q_long, timestep=torch.tensor([0.5]))
        assert dit_calls == [(4096, 4090)]
        assert cute_calls[-2:] == [(4096, 4096), (4096, 4096)]

        # Short-wave sequence declines CE (splitting adds a 2-CTA wave); wave-aligned accepts.
        assert dense.last_head_apart_decline(q_long, q_long[:, :4090]) is not None
        q_wave = _cuda_like(37888)
        assert dense.last_head_apart_decline(q_wave, q_wave[:, :1024]) is not None
        assert dense.last_head_apart_decline(q_wave, q_wave[:, :37880]) is None
        assert quant.last_head_apart_decline(q_long, q_long) is not None

        # Active log fires once; repeated calls do not spam logs.
        dense.forward(q_long, q_long, q_long, valid_seq_len=4090)
    active_logs = [c for c in emitted.call_args_list if "dispatches eligible dense BF16" in str(c)]
    fallback_logs = [
        c for c in emitted.call_args_list if "falls back from h3_dit_attn_cute" in str(c)
    ]
    assert len(active_logs) == 1
    assert len(fallback_logs) >= 2


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
@pytest.mark.parametrize("cell", h3_dit_attn_cute.CELLS, ids=lambda cell: cell.why)
def test_h3_dit_attn_cute_matches_reference(cell):
    q_len = cell.spec["q_len"]
    kv_len = cell.spec["kv_len"]
    heads = cell.spec["heads"]
    stride_heads = cell.spec["head_stride_heads"]
    extreme = cell.spec["extreme"]

    gen = torch.Generator(device="cuda").manual_seed(17)
    q_buf = torch.randn(
        (1, q_len, stride_heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    k_buf = torch.randn(
        (1, kv_len, stride_heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    v_buf = torch.randn(
        (1, kv_len, stride_heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    if extreme:
        # Scale 2 of every 3 heads so persistent Pass-2 CTA pairs both run and skip interleaved items.
        head_scales = torch.tensor(
            [40.0 if (h % 3 != 0) else 0.5 for h in range(stride_heads)],
            dtype=torch.bfloat16,
            device="cuda",
        ).view(1, 1, stride_heads, 1)
        q_buf = q_buf * head_scales
        k_buf = k_buf * head_scales
    q = q_buf[:, :, :heads]
    k = k_buf[:, :, :heads]
    v = v_buf[:, :, :heads]

    assert h3_dit_attn_cute.available(q.device)
    h3_dit_attn_cute.is_valid(q, k, v)
    cache = H3DitAttnCuteCache()
    out, flags = h3_dit_attn_cute(q, k, v, workspace_cache=cache, return_flags=True)
    ref, elem_scale = _float64_reference_and_elem_scale(q, k, v)
    expected_flags = _expected_retry_flags(q, k)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert cache.last_certified is not None
    cap = torch.cuda.get_device_capability(q.device)
    if kernel_mod._use_polynomial_for_capability(cap):
        expected_cert = _expected_certified(q, k, kv_len)
        assert torch.equal(cache.last_certified, expected_cert)
    else:
        assert torch.equal(cache.last_certified, torch.zeros_like(cache.last_certified))
    assert torch.equal(flags[:-2], expected_flags)
    if extreme:
        assert int(flags[-1].item()) == 1
        assert 0 < int(flags[:-2].sum().item()) < flags[:-2].numel()
        # Reusing the same cache on a normal call resets flags[-1] cleanly to 0.
        q_norm = q / 40.0
        k_norm = k / 40.0
        _, flags2 = h3_dit_attn_cute(q_norm, k_norm, v, workspace_cache=cache, return_flags=True)
        assert int(flags2[-1].item()) == 0
        assert int(flags2[:-2].sum().item()) == 0
    else:
        assert int(flags[-1].item()) == 0
        assert int(flags[:-2].sum().item()) == 0
    _assert_bf16_rounding_bounds(out, ref, elem_scale)
    cache.cleanup()


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
def test_h3_dit_attn_cute_certification_threshold_and_retry_boundary():
    """Verify norm certification, skipped-norm reset, and both [1e-20, 1e20] retry window edges."""
    q_len, kv_len, heads = 512, 256, 4
    weight_shift = kernel_mod._compute_weight_shift(kv_len)
    limit_sq = kernel_mod._compute_norm_limit_sq(weight_shift)
    # Target (norm_sq + 1)^2 == factor * limit_sq -> norm_sq = sqrt(factor * limit_sq) - 1.
    gen = torch.Generator(device="cuda").manual_seed(31)
    q = torch.randn(
        (1, q_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    k = torch.randn(
        (1, kv_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    v = torch.randn(
        (1, kv_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )

    q_unit = (q.float() / q.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(torch.bfloat16)
    k_unit = (k.float() / k.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(torch.bfloat16)
    target_09 = math.sqrt(math.sqrt(0.9 * limit_sq) - 1.0)
    target_11 = math.sqrt(math.sqrt(1.1 * limit_sq) - 1.0)
    q = q_unit * 0.5
    k = k_unit * 0.5
    # Head 0: certified (0.9x limit), moderate scores -> Pass-1 polynomial, no retry.
    q[:, :, 0] = (q_unit[:, :, 0].float() * (target_09 * 0.2)).to(torch.bfloat16)
    k[:, :, 0] = (k_unit[:, :, 0].float() * (target_09 * 0.2)).to(torch.bfloat16)
    q[:, 0, 0] = (q_unit[:, 0, 0].float() * target_09).to(torch.bfloat16)
    k[:, 0, 0] = (k_unit[:, 0, 0].float() * target_09).to(torch.bfloat16)
    # Head 1: uncertified (1.1x limit), moderate dot products -> Pass-1 native exp2, no retry.
    q[:, 0, 1] = (q_unit[:, 0, 1].float() * target_11).to(torch.bfloat16)
    k[:, 0, 1] = -q[:, 0, 1]
    # Head 2: uncertified, overflows >1e20 on peer=1 only (row 128) -> sparse Pass-2 retry [0, 1].
    q[:, :, 2] = 0.0
    q[:, 128, 2] = (q_unit[:, 0, 2].float() * 200.0).to(torch.bfloat16)
    k[:, :, 2] = (q_unit[:, 0:1, 2].float() * 200.0).to(torch.bfloat16)
    # Head 3: certified (~0.65x limit), underflows <1e-20 on peer=0 only (row 0) -> [1, 0].
    underflow_scale = 25.0
    q[:, 0, 3] = (q_unit[:, 0, 3].float() * underflow_scale).to(torch.bfloat16)
    k[:, :, 3] = (-q_unit[:, 0:1, 3].float() * underflow_scale).to(torch.bfloat16)
    q[:, 1:, 3] = 0.0

    expected_flags = _expected_retry_flags(q, k)
    assert expected_flags.tolist() == [0, 0, 0, 0, 0, 1, 1, 0]

    cache = H3DitAttnCuteCache()
    out, flags = h3_dit_attn_cute(
        q, k, v, workspace_cache=cache, return_flags=True, use_polynomial=True
    )
    ref, elem_scale = _float64_reference_and_elem_scale(q, k, v)
    assert cache.last_certified is not None
    assert cache.last_certified.tolist() == [1, 0, 0, 1]
    assert int(flags[-1].item()) == 1
    assert torch.equal(flags[:-2], expected_flags)
    _assert_bf16_rounding_bounds(out, ref, elem_scale)

    # Reusing the same dirty cache with use_polynomial=False skips norm scans, clears stale
    # certified bits to [0, 0, 0, 0], and triggers exact same sparse Pass-2 retries.
    out_nat, flags_nat = h3_dit_attn_cute(
        q, k, v, workspace_cache=cache, return_flags=True, use_polynomial=False
    )
    assert cache.last_certified.tolist() == [0, 0, 0, 0]
    assert int(flags_nat[-1].item()) == 1
    assert torch.equal(flags_nat[:-2], expected_flags)
    _assert_bf16_rounding_bounds(out_nat, ref, elem_scale)

    # Subsequent normal call on the same cache cleanly resets flags[-1] to 0.
    q_clean = q_unit * 0.5
    k_clean = k_unit * 0.5
    _, flags_clean = h3_dit_attn_cute(
        q_clean, k_clean, v, workspace_cache=cache, return_flags=True, use_polynomial=False
    )
    assert cache.last_certified.tolist() == [0, 0, 0, 0]
    assert int(flags_clean[-1].item()) == 0
    assert int(flags_clean[:-2].sum().item()) == 0
    cache.cleanup()


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
def test_h3_dit_attn_cute_dynamic_shapes_compile_once(monkeypatch):
    """Varying lengths across weight_shift buckets, head counts, and strides compile one binary."""
    monkeypatch.setattr(kernel_mod, "_compiled", {})
    cache = H3DitAttnCuteCache()
    gen = torch.Generator(device="cuda").manual_seed(41)
    # Crosses weight_shift buckets (kv=512, 2049, 4097, 32769), head counts, and strided views.
    cases = [
        (512, 512, 7, 7),
        (2049, 2049, 7, 7),
        (2304, 2100, 3, 7),
        (2560, 4097, 13, 14),
        (2560, 4097, 1, 14),
        (256, 32769, 1, 1),
    ]
    for q_len, kv_len, heads, alloc_heads in cases:
        q_buf = torch.randn(
            (1, q_len, alloc_heads, kernel_mod.D),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        k_buf = torch.randn(
            (1, kv_len, alloc_heads, kernel_mod.D),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        v_buf = torch.randn(
            (1, kv_len, alloc_heads, kernel_mod.D),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        q = q_buf[:, :, :heads]
        k = k_buf[:, :, :heads]
        v = v_buf[:, :, :heads]
        out = h3_dit_attn_cute(q, k, v, workspace_cache=cache)
        ref, elem_scale = _float64_reference_and_elem_scale(q, k, v)
        _assert_bf16_rounding_bounds(out, ref, elem_scale)
    # Distinct Q/K/V/O row strides also reuse the single compiled binary.
    q_ind = torch.randn(
        (1, 512, 14, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )[:, :, :7]
    k_ind = torch.randn(
        (1, 512, 16, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )[:, :, :7]
    v_ind = torch.randn(
        (1, 512, 10, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )[:, :, :7]
    o_buf = torch.empty((1, 512, 12, kernel_mod.D), dtype=torch.bfloat16, device="cuda")
    o_ind = o_buf[:, :, :7]
    h3_dit_attn_cute(q_ind, k_ind, v_ind, out=o_ind, workspace_cache=cache)
    ref_ind, elem_ind = _float64_reference_and_elem_scale(q_ind, k_ind, v_ind)
    _assert_bf16_rounding_bounds(o_ind, ref_ind, elem_ind)
    assert len(kernel_mod._compiled) == 1
    cache.cleanup()


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
@pytest.mark.parametrize("use_polynomial", [True, False])
def test_h3_dit_attn_cute_cuda_graph_capture_and_replay(use_polynomial: bool):
    """Verify CUDA Graph capture/replay matches eager bit-for-bit for Pass-1 and Pass-2 inputs."""
    gen = torch.Generator(device="cuda").manual_seed(77)
    q_norm = (
        torch.randn((1, 512, 3, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.5
    )
    k_norm = (
        torch.randn((1, 512, 3, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.5
    )
    v = torch.randn((1, 512, 3, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen)
    q_ext = q_norm * 100.0
    k_ext = q_ext.clone()

    cache = H3DitAttnCuteCache()
    q_in = q_norm.clone()
    k_in = k_norm.clone()
    out_g = torch.empty_like(q_in)

    # Warm up compilation and workspace allocation before graph capture.
    eager_norm = h3_dit_attn_cute(
        q_norm, k_norm, v, workspace_cache=cache, use_polynomial=use_polynomial
    )
    eager_ext = h3_dit_attn_cute(
        q_ext, k_ext, v, workspace_cache=cache, use_polynomial=use_polynomial
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        h3_dit_attn_cute(
            q_in, k_in, v, out=out_g, workspace_cache=cache, use_polynomial=use_polynomial
        )

    q_in.copy_(q_norm)
    k_in.copy_(k_norm)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g.view(torch.int16), eager_norm.view(torch.int16))

    q_in.copy_(q_ext)
    k_in.copy_(k_ext)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g.view(torch.int16), eager_ext.view(torch.int16))
    cache.cleanup()


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
def test_h3_cute_adapter_forward_and_last_head_apart_match_bit_for_bit():
    """Dense H3CuteFMHAAttention forward and last_head_apart match bit for bit and match reference."""
    runtime = H3AttentionRuntime()
    heads = 7
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    seq_len = (sms // 2) * kernel_mod.CLUSTER_M + 8
    valid_seq_len = seq_len - 3
    gen = torch.Generator(device="cuda").manual_seed(23)
    q = torch.randn(
        (1, seq_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    k = torch.randn(
        (1, seq_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    v = torch.randn(
        (1, seq_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    # Poison padded keys to prove the host valid_seq_len prefix excludes them completely.
    v[:, valid_seq_len:] = 100.0

    adapter = H3CuteFMHAAttention(None, num_heads=heads, head_dim=kernel_mod.D, runtime=runtime)
    split_key = fa4_catalog_mod.flash_attention_4.split_key_available()
    decline = adapter.last_head_apart_decline(q, k[:, :valid_seq_len])
    assert (decline is None) == split_key
    assert adapter.last_head_apart_decline(q, k[:, :1024]) is not None

    seen_first: list[torch.Tensor] = []
    with torch.inference_mode():
        full = adapter.forward(q, k, v, valid_seq_len=valid_seq_len)
        last, tail = adapter.forward_last_head_apart(
            q, k, v, between=seen_first.append, valid_seq_len=valid_seq_len
        )

    assert len(seen_first) == 1
    if split_key:
        assert tail is not None
        main_rows = seen_first[0].shape[1]
        assert main_rows == (sms // 2) * kernel_mod.CLUSTER_M
        assert torch.equal(
            seen_first[0].view(torch.int16),
            full[:, :main_rows, :-1].contiguous().view(torch.int16),
        )
        assert torch.equal(
            last[:, :main_rows].view(torch.int16),
            full[:, :main_rows, -1:].contiguous().view(torch.int16),
        )
        assert torch.equal(
            tail.view(torch.int16), full[:, main_rows:].contiguous().view(torch.int16)
        )
    else:
        assert tail is None
        assert torch.equal(
            seen_first[0].view(torch.int16), full[:, :, :-1].contiguous().view(torch.int16)
        )
        assert torch.equal(last.view(torch.int16), full[:, :, -1:].contiguous().view(torch.int16))

    # Validate masked output accuracy against float64 reference on sampled main and all tail rows.
    check_rows = list(range(0, 16)) + list(range(seq_len - 16, seq_len))
    ref, elem_scale = _float64_reference_and_elem_scale(
        q[:, check_rows], k[:, :valid_seq_len], v[:, :valid_seq_len]
    )
    _assert_bf16_rounding_bounds(full[:, check_rows], ref, elem_scale)

    # Verify torch.compile cleanly breaks at @torch.compiler.disable without tracing CuTe-DSL
    # and still emits the active dispatch log.
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_fwd = torch.compile(adapter.forward, fullgraph=False)
    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
        torch.inference_mode(),
    ):
        compiled_out = compiled_fwd(q, k, v, valid_seq_len=valid_seq_len)
    assert torch.equal(compiled_out.view(torch.int16), full.view(torch.int16))
    assert torch._dynamo.utils.counters["frames"].get("total", 0) <= 10
    assert any("dispatches eligible dense BF16" in str(c) for c in emitted.call_args_list)

    cache = runtime.find_resource(H3DitAttnCuteCache)
    assert cache is not None and len(cache.workspaces) == 3
    runtime.cleanup()
    assert not cache.workspaces
