# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 MXFP8 query projection with GPT-J RoPE and unit-scale E4M3 output."""

import pytest
import torch

skip_pre_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="The CuTe DSL query projection requires SM100/SM103/SM107",
)


def _problem(
    m, heads, k=256, *, seed=0, nan_padding=False
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import rms_norm_mxfp8

    gen = torch.Generator(device="cuda").manual_seed(seed)
    latent = (torch.randn(m, k, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    gamma = (torch.rand(k, device="cuda", generator=gen) + 0.5).to(torch.bfloat16)
    _, activation, activation_scale = rms_norm_mxfp8(latent, gamma, 1e-6)
    if nan_padding:
        # NaN UE8M0 scales on the padded rows turn those GEMM rows into NaN.
        rows = (m + 127) // 128 * 128
        linear = torch.full((rows, k // 32), 255, device="cuda", dtype=torch.uint8)
        linear[:m] = torch.ops.trtllm.block_scale_interleave_reverse(
            activation_scale.view(rows, k // 32)
        )[:m]
        activation_scale = torch.ops.trtllm.block_scale_interleave(linear).reshape(-1)
    n = heads * 512
    weight = (torch.randn(n, k, device="cuda", generator=gen) * 0.6).to(torch.float8_e4m3fn)
    weight_scale = torch.ops.trtllm.block_scale_interleave(
        torch.randint(118, 124, (n, k // 32), device="cuda", dtype=torch.uint8, generator=gen)
    ).reshape(-1)
    positions = torch.randint(0, 64, (m,), device="cuda", generator=gen).int()
    angle = torch.rand(64, 32, device="cuda", generator=gen) * 6.3
    cos_sin = torch.stack((angle.cos(), angle.sin()), dim=1).contiguous()
    alpha = torch.ones(1, device="cuda")
    return activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin


def _dequantized_gemm(activation, activation_scale, weight, weight_scale):
    m, k = activation.shape
    n = weight.shape[0]
    rows = (m + 127) // 128 * 128

    def dequant(values, scale, count, padded):
        linear = torch.ops.trtllm.block_scale_interleave_reverse(scale.view(padded, k // 32))
        factor = torch.exp2(linear[:count].float() - 127).repeat_interleave(32, dim=1)
        return values.float() * factor

    return dequant(activation, activation_scale, m, rows) @ dequant(weight, weight_scale, n, n).T


@skip_pre_blackwell
@pytest.mark.parametrize("m,heads", [(7, 8), (129, 16), (300, 8)])
@torch.inference_mode()
def test_query_gemm_rope_matches_cuda_rope(m, heads):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.query_projection import query_gemm_rope

    inputs = _problem(m, heads, seed=m)
    q, quant_q = query_gemm_rope(*inputs, quantize=True)
    activation, activation_scale, weight, weight_scale, _, positions, cos_sin = inputs
    reference = (
        _dequantized_gemm(activation, activation_scale, weight, weight_scale)
        .to(torch.bfloat16)
        .view(m, heads, 512)
    )
    torch.ops.trtllm.mla_rope_inplace(
        reference, positions.int(), cos_sin, heads, 448, 64, False, False
    )
    torch.testing.assert_close(q.view(m, heads, 512), reference, atol=0.02, rtol=0.02)
    unit, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
        q, torch.ones(1, device="cuda")
    )
    assert torch.equal(quant_q.view(torch.uint8), unit.view(torch.uint8))
    # The epilogue rotates its BF16 values exactly as the CUDA RoPE kernel would.
    identity = torch.zeros_like(cos_sin)
    identity[:, 0] = 1.0
    unrotated, _ = query_gemm_rope(*inputs[:6], identity, quantize=False)
    expected = unrotated.view(m, heads, 512).clone()
    torch.ops.trtllm.mla_rope_inplace(
        expected, positions.int(), cos_sin, heads, 448, 64, False, False
    )
    assert torch.equal(expected.view(torch.int16), q.view(m, heads, 512).view(torch.int16))


@skip_pre_blackwell
@pytest.mark.parametrize("m,heads", [(7, 8), (129, 16), (300, 8), (4100, 8)])
@pytest.mark.parametrize("nan_padding", [True])
@torch.inference_mode()
def test_fp8_query_gemm_matches_query_gemm_rope(m, heads, nan_padding):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.query_projection import (
        fp8_query_gemm,
        query_gemm_rope,
    )

    inputs = _problem(m, heads, seed=m + 1, nan_padding=nan_padding)
    q, expected = query_gemm_rope(*inputs, quantize=True)
    quant_q = torch.full_like(expected, float("nan"))
    word = torch.zeros(1, dtype=torch.int32, device="cuda")
    assert fp8_query_gemm(*inputs, quant_q, word)
    assert torch.equal(quant_q.view(torch.uint8), expected.view(torch.uint8))
    largest = q.float().abs().max()
    assert torch.isfinite(largest)
    assert word.item() == largest.view(torch.int32).item()
    # The word only ever rises: a larger earlier value survives.
    word.fill_((largest * 2).view(torch.int32).item())
    assert fp8_query_gemm(*inputs, quant_q, word)
    assert word.item() == (largest * 2).view(torch.int32).item()


@skip_pre_blackwell
@torch.inference_mode()
def test_fp8_query_gemm_graph_replay():
    from tensorrt_llm._torch.attention.backends.sparse.csa2.query_projection import (
        fp8_query_gemm,
        query_gemm_rope,
    )

    activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin = _problem(
        200, 8, seed=3
    )
    quant_q = torch.empty(200, 8 * 512, device="cuda", dtype=torch.float8_e4m3fn)
    word = torch.zeros(1, dtype=torch.int32, device="cuda")
    arguments = (activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin)
    assert fp8_query_gemm(*arguments, quant_q, word)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert fp8_query_gemm(*arguments, quant_q, word)
    for step in range(2):
        word.zero_()
        positions.copy_(torch.randperm(64, device="cuda")[:1].expand(200) + step)
        weight.copy_(torch.flip(weight.view(torch.uint8), (1,)).view(torch.float8_e4m3fn))
        graph.replay()
        q, expected = query_gemm_rope(*arguments, quantize=True)
        assert torch.equal(quant_q.view(torch.uint8), expected.view(torch.uint8))
        assert word.item() == q.float().abs().max().view(torch.int32).item()


@skip_pre_blackwell
@pytest.mark.parametrize("m", [96, 192])
@torch.inference_mode()
def test_fp8_query_gemm_runs_one_tile_row_on_the_fewest_clusters(m):
    """Steps within one row of tiles take as many rounds on the fewest clusters as on all."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, seed=m + 7)
    _, expected = query_projection.query_gemm_rope(*inputs, quantize=True)
    quant_q = torch.empty_like(expected)
    word = torch.zeros(1, dtype=torch.int32, device="cuda")
    saved = dict(query_projection._COMPILED)
    query_projection._COMPILED.clear()
    try:
        assert query_projection.fp8_query_gemm(*inputs, quant_q, word)
        (key,) = query_projection._COMPILED
    finally:
        query_projection._COMPILED.clear()
        query_projection._COMPILED.update(saved)
    assert torch.equal(quant_q.view(torch.uint8), expected.view(torch.uint8))
    rows, columns = (128, 128) if m <= 128 else (256, 192)
    available = query_projection._max_active_clusters(rows // 128)
    tiles = -(-m // rows) * -(-heads * 512 // columns)
    rounds = -(-tiles // available)
    active = key[-1]
    assert query_projection.fp8_query_single_tile_row(m)
    assert -(-tiles // active) == rounds
    assert -(-tiles // (active - 1)) > rounds
    assert active < available


@skip_pre_blackwell
@pytest.mark.parametrize("exponent", [0, 6])
@torch.inference_mode()
def test_rescale_fp8_query_matches_direct_quantization(exponent):
    """Normal unit-scale codes rescale exactly; only unit-scale subnormals keep their grid."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.query_projection import (
        rescale_fp8_query,
    )

    gen = torch.Generator(device="cuda").manual_seed(exponent)
    q = torch.randn(37, 4096, device="cuda", generator=gen)
    q = (q * torch.exp2(torch.randint(-9, 3, q.shape, device="cuda", generator=gen))).to(
        torch.bfloat16
    )
    q[0, :8] = torch.tensor(
        [0.0, -0.0, 448.0 / 2**exponent, -1.0, 2.0**-6, 2.0**-7, 2.0**-10, 1e-30]
    )
    scale = torch.full((1,), 2.0**-exponent, device="cuda")
    expected, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(q, scale)
    unit, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
        q, torch.ones(1, device="cuda")
    )
    original = unit.clone()
    rescale_fp8_query(unit, scale)
    if exponent == 0:
        assert torch.equal(unit.view(torch.uint8), original.view(torch.uint8))
    normal = q.float().abs() >= 2.0**-6
    assert torch.equal(unit.view(torch.uint8)[normal], expected.view(torch.uint8)[normal])
    # A unit-scale subnormal is off by at most half its own 2**-9 step, scaled.
    error = (unit.float() - q.float() * 2.0**exponent).abs()
    assert bool((error[~normal] <= 2.0 ** (exponent - 10)).all())


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 native CSA2 query projection",
)
@pytest.mark.parametrize("m", [1024, 1985, 2048])
@pytest.mark.parametrize("with_amax", [False, True])
@torch.inference_mode()
def test_sm107_fp8_query_changed_input_graph_fp32_reference(m, with_amax):
    """SM107's native Q-B, eager and replayed on changed inputs, against an FP32 reference."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, 1280, seed=m, nan_padding=True)
    activation, activation_scale, weight, weight_scale, alpha, positions, rope = inputs
    output = torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    word = torch.zeros(1, device="cuda", dtype=torch.int32) if with_amax else None
    assert query_projection.fp8_query_gemm(*inputs, output, word)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if word is not None:
            word.zero_()
        assert query_projection.fp8_query_gemm(*inputs, output, word)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for phase in range(3):
            updated = _problem(m, heads, 1280, seed=m + phase + 100, nan_padding=True)
            for destination, source in zip(inputs, updated):
                destination.copy_(source)
            alpha.fill_((0.25, 1.0, 4.0)[phase])
            graph.replay()
            torch.cuda.synchronize()
            captured = output.clone()
            captured_word = word.clone() if word is not None else None
            if word is not None:
                word.zero_()
            assert query_projection.fp8_query_gemm(*inputs, output, word)
            assert torch.equal(captured.view(torch.uint8), output.view(torch.uint8))
            if word is not None:
                assert torch.equal(word, captured_word)
            reference = (
                (_dequantized_gemm(activation, activation_scale, weight, weight_scale) * alpha)
                .to(torch.bfloat16)
                .view(m, heads, 512)
            )
            torch.ops.trtllm.mla_rope_inplace(
                reference, positions.int(), rope, heads, 448, 64, False, False
            )
            expected, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                reference.flatten(1), torch.ones(1, device="cuda")
            )
            assert torch.isfinite(captured.float()).all()
            relative_l2 = (captured.float() - expected.float()).norm() / expected.float().norm()
            assert relative_l2 < 0.005
            if word is not None:
                torch.testing.assert_close(
                    word.view(torch.float32)[0],
                    reference.float().abs().max(),
                    atol=0.01,
                    rtol=0.01,
                )
                high = (reference.float().abs().max() * 2).view(torch.int32)
                word.copy_(high.reshape(1))
                assert query_projection.fp8_query_gemm(*inputs, output, word)
                assert torch.equal(word, high.reshape(1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


@skip_pre_blackwell
@pytest.mark.parametrize("with_amax", [False, True])
@torch.inference_mode()
def test_fp8_query_gemm_tma_pad_and_autotuner_bitwise(monkeypatch, with_amax):
    """SM103 TMA row padding (M=48->64) and AutoTuner tactics match query_gemm_rope bit for bit,
    including amax exclusion of NaN padding rows and safe unpadded-buffer guard."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.query_projection import (
        FP8QueryGemmRunner,
        fp8_query_gemm,
        query_gemm_rope,
    )
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modules.mxfp8_swapab import alloc_tma_padded

    m, heads, k = 48, 8, 256
    inputs = _problem(m, heads, k=k, seed=48 + int(with_amax), nan_padding=True)
    activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin = inputs
    q_ref, expected = query_gemm_rope(*inputs, quantize=True)
    assert expected is not None
    expected_amax = q_ref.float().abs().max().view(torch.int32).item()

    # Over-allocate backing storage for activation and quant_q with NaN padding rows.
    act_padded, act_backed = alloc_tma_padded(
        m, k, dtype=torch.float8_e4m3fn, device=activation.device
    )
    act_padded.copy_(activation)
    quant_q, q_backed = alloc_tma_padded(
        m, heads * 512, dtype=torch.float8_e4m3fn, device=activation.device
    )
    if torch.cuda.get_device_capability() == (10, 3):
        assert act_backed == 64 and q_backed == 64
    else:
        assert act_backed == m and q_backed == m
    if act_backed > m:
        torch.empty((0,), dtype=torch.uint8, device=activation.device).set_(
            act_padded.untyped_storage(), 0, (act_backed, k)
        )[m:].fill_(0x7F)
    padded_inputs = (act_padded, activation_scale, weight, weight_scale, alpha, positions, cos_sin)

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    word = torch.zeros(1, dtype=torch.int32, device="cuda") if with_amax else None
    assert fp8_query_gemm(*padded_inputs, quant_q, word, output_padded_rows=q_backed, tune=True)
    assert torch.equal(quant_q.view(torch.uint8), expected.view(torch.uint8))
    if word is not None:
        assert word.item() == expected_amax

    # Every valid runner tactic is bitwise exact.
    runner = FP8QueryGemmRunner(with_amax, positions.dtype)
    for tactic in runner.get_valid_tactics(list(padded_inputs), None):
        quant_q.fill_(float("nan"))
        if word is not None:
            word.zero_()
        assert runner(
            list(padded_inputs),
            tactic=tactic,
            quant_q=quant_q,
            amax=word,
            output_padded_rows=q_backed,
        )
        assert torch.equal(quant_q.view(torch.uint8), expected.view(torch.uint8)), tactic
        if word is not None:
            assert word.item() == expected_amax, tactic

    # Calling without output_padded_rows must never touch trailing storage past row m.
    sentinel_buf = torch.full((64, heads * 512), 0x5A, dtype=torch.uint8, device="cuda")
    sliced_out = sentinel_buf[:m].view(torch.float8_e4m3fn)
    if word is not None:
        word.zero_()
    assert fp8_query_gemm(*padded_inputs, sliced_out, word, output_padded_rows=0, tune=False)
    assert torch.equal(sliced_out.view(torch.uint8), expected.view(torch.uint8))
    assert bool((sentinel_buf[m:] == 0x5A).all())

    # Sweep rows > 128 (m=300) so all Mid-M / 2-CTA tactics are also verified bitwise.
    if not with_amax:
        high_m = 300
        hi_inputs = _problem(high_m, heads, k=k, seed=509)
        _, hi_expected = query_gemm_rope(*hi_inputs, quantize=True)
        assert hi_expected is not None
        hi_quant_q = torch.empty((high_m, heads * 512), dtype=torch.float8_e4m3fn, device="cuda")
        hi_tactics = runner.get_valid_tactics(list(hi_inputs), None)
        assert len(hi_tactics) >= 4
        for tactic in hi_tactics:
            hi_quant_q.fill_(float("nan"))
            assert runner(list(hi_inputs), tactic=tactic, quant_q=hi_quant_q)
            assert torch.equal(hi_quant_q.view(torch.uint8), hi_expected.view(torch.uint8)), tactic


@skip_pre_blackwell
@torch.inference_mode()
def test_rank_divergent_tuning_uses_no_group_collectives(monkeypatch):
    """Under a multi-rank TP/CP tuning group (attention DP), rank-local FP8 query and grouped O-A
    tuning must issue zero group collectives inside choose_one() so divergent peers never stall,
    while agree_mxfp8_tactics() still merges both ops across ranks after warmup."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        CSA2_GROUPED_OUTPUT_AUTOTUNED_OP,
        grouped_output_mxfp8,
        mxfp8_weight_scale,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.query_projection import (
        CSA2_FP8_QUERY_AUTOTUNED_OP,
        fp8_query_gemm,
    )
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.custom_ops.mxfp8_gemm import agree_mxfp8_tactics
    from tensorrt_llm.mapping import Mapping

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MXFP8 CuTe DSL GEMMs require SM100/SM103")

    class _FailOnCollectiveDist:
        def tp_cp_allgather(self, obj):
            raise AssertionError("Rank-divergent choose_one() must not call tp_cp_allgather")

        def tp_cp_broadcast(self, obj, root=0):
            raise AssertionError("Rank-divergent choose_one() must not call tp_cp_broadcast")

    tuner = AutoTuner()
    tuner.mapping = Mapping(world_size=2, rank=0, tp_size=2)
    tuner._dist = _FailOnCollectiveDist()  # type: ignore[assignment]
    assert tuner._is_distributed()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)

    # Rank 0 tunes FP8 Q-B alone (peer rank 1 took BF16 Q-B and never enters choose_one).
    q_inputs = _problem(48, 8, k=256, seed=101, nan_padding=True)
    quant_q = torch.empty((48, 8 * 512), dtype=torch.float8_e4m3fn, device="cuda")
    assert fp8_query_gemm(*q_inputs, quant_q, None, tune=True)

    # Rank 0 tunes grouped O-A alone (peer rank 1 took a different output path).
    groups, rank, depth, rows = 2, 256, 2048, 24
    gen = torch.Generator(device="cuda").manual_seed(102)
    w = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    s = torch.exp2(
        torch.randint(
            -9, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen
        ).float()
    )
    ws = mxfp8_weight_scale(s)
    assert ws is not None
    out = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    pos = torch.randint(0, 64, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    cos_sin = (torch.rand(64, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    alpha = torch.ones(1, device="cuda")
    res = grouped_output_mxfp8(out, pos, cos_sin, w, ws, alpha, quantize_output=True, tune=True)
    assert res is not None

    ops_tuned = {k[0] for k in tuner.profiling_cache.cache}
    assert CSA2_FP8_QUERY_AUTOTUNED_OP in ops_tuned
    assert CSA2_GROUPED_OUTPUT_AUTOTUNED_OP in ops_tuned

    # Post-warmup collective merge cleanly agrees on both ops when peer rank 1 has an empty entry.
    merged_scopes = []

    class _MergeDist:
        def tp_cp_allgather(self, obj):
            merged_scopes.append({k[0] for k in obj})
            return [obj, {}]

    tuner._dist = _MergeDist()  # type: ignore[assignment]
    agree_mxfp8_tactics("test::mxfp8_rank_divergent")
    assert merged_scopes == [{CSA2_FP8_QUERY_AUTOTUNED_OP, CSA2_GROUPED_OUTPUT_AUTOTUNED_OP}]


@skip_pre_blackwell
@torch.inference_mode()
def test_fp8_query_gemm_sm107_and_tactic_row_bounds(monkeypatch):
    """Verify the use_sm107_mma path disables reclaim_sc, wide_fp8_epi, and SM103 TMA row
    padding, that SM107 excludes (128, 256) tiles, and that FP8QueryGemmRunner row-range
    filtering uses explicit tactic bounds."""
    import cutlass.cute as cute

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection
    from tensorrt_llm._torch.modules.mxfp8_swapab import alloc_tma_padded

    # Verify explicit min_rows / max_rows filtering across Low-M, Mid-M, and High-M boundaries.
    runner = query_projection.FP8QueryGemmRunner(False, torch.int32)
    dummy_w = torch.empty((4096, 256), dtype=torch.float8_e4m3fn, device="cuda")
    dummy_ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    dummy_alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    dummy_cs = torch.empty(1, dtype=torch.float32, device="cuda")
    for m, expect_idx4 in (
        (24, False),
        (128, False),
        (256, False),
        (320, True),
        (384, True),
        (512, False),
    ):
        inp = [
            torch.empty((m, 256), dtype=torch.float8_e4m3fn, device="cuda"),
            dummy_ws,
            dummy_w,
            dummy_ws,
            dummy_alpha,
            torch.empty((m,), dtype=torch.int32, device="cuda"),
            dummy_cs,
        ]
        valid = runner.get_valid_tactics(inp, None)
        assert (4 in valid) == expect_idx4, (m, valid)

    # Non-datacenter Blackwell (SM107) must exclude the (128, 256) tiles (indices 0 and 1).
    inp24 = [
        torch.empty((24, 256), dtype=torch.float8_e4m3fn, device="cuda"),
        dummy_ws,
        dummy_w,
        dummy_ws,
        dummy_alpha,
        torch.empty((24,), dtype=torch.int32, device="cuda"),
        dummy_cs,
    ]
    with monkeypatch.context() as mp:
        mp.setattr(query_projection, "is_blackwell_datacenter", lambda: False)
        sm107_valid = runner.get_valid_tactics(inp24, None)
        assert 0 not in sm107_valid and 1 not in sm107_valid
        assert sm107_valid

    # Exercise _run_fp8_query_gemm(..., use_sm107_mma=True) and confirm kernel kwargs & m_exec.
    m, heads, k = 24, 8, 256
    act, act_s, w, w_s, alpha, pos, cos_sin = _problem(m, heads, k=k, seed=77)
    padded_act, _ = alloc_tma_padded(m, k, dtype=torch.float8_e4m3fn, device="cuda")
    padded_act.copy_(act)
    quant_q, q_backed = alloc_tma_padded(m, heads * 512, dtype=torch.float8_e4m3fn, device="cuda")

    captured_kwargs: list[dict] = []
    launched_shapes: list[tuple] = []

    class _FakeKernel:
        def __init__(self, *args, **kwargs):
            captured_kwargs.append(kwargs)

        def wrapper_query_fp8(self, *args, **kwargs):
            return None

    def _fake_compile(_fn, *args, **kwargs):
        def _compiled(*call_args):
            launched_shapes.append(call_args[:3])

        return _compiled

    monkeypatch.setattr(
        query_projection, "_max_active_clusters", lambda cluster_size, device_index=None: 148
    )
    monkeypatch.setattr(query_projection, "_kernel_type", lambda: _FakeKernel)
    monkeypatch.setattr(cute, "compile", _fake_compile)
    monkeypatch.setattr(query_projection, "_COMPILED", {})

    assert query_projection._run_fp8_query_gemm(
        padded_act,
        act_s,
        w,
        w_s,
        alpha,
        pos,
        cos_sin,
        quant_q,
        None,
        tile=(128, 256),
        cluster=(1, 1),
        use_sm107_mma=True,
        output_padded_rows=q_backed,
    )
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["use_sm107_mma"] is True
    assert captured_kwargs[0]["reclaim_sc"] is False
    assert captured_kwargs[0]["wide_fp8_epi"] is False
    # SM107 must keep m_exec == m (no SM103 TMA row padding to 32): shape_args[:3] == (m, m, 1).
    assert launched_shapes == [(m, m, 1)]


_SM107_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 TMEM-A Q-B",
)


def _k64_query(inputs, m, heads):
    """The SM107 K64 256x256 Q-B tile's E4M3 query (the TMEM-A kernel's reference bytes)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    out = torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    assert query_projection._run_fp8_query_gemm(
        *inputs, out, None, tile=(256, 256), cluster=(2, 1), use_sm107_mma=True
    )
    return out


def _count_tmem_a_launches(monkeypatch) -> list:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import qb_tmem_a_sm107

    launches = []
    run = qb_tmem_a_sm107.run_qb_tmem_a_sm107

    def counted(*args, **kwargs):
        launches.append(args[0].shape[0])
        return run(*args, **kwargs)

    monkeypatch.setattr(qb_tmem_a_sm107, "run_qb_tmem_a_sm107", counted)
    return launches


@_SM107_ONLY
@pytest.mark.parametrize("m", [1024, 1536, 2048, 2880, 4095, 4224, 16000])
@torch.inference_mode()
def test_sm107_tmem_a_query_matches_the_k64_tile(m, monkeypatch):
    """From 1024 rows the unit-alpha ``fp8_query_gemm`` runs the SM107 TMEM-A kernel: the K64 tile's E4M3 query bit for
    bit, rows past M untouched, shared ``qb_rope_rows`` included."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, 1280, seed=m + 3)
    positions, rope = inputs[5], inputs[6]
    assert query_projection.qb_rope_rows_used(m, heads * 512, 1280)
    launches = _count_tmem_a_launches(monkeypatch)
    padded = torch.empty(m + 128, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    padded[m:].fill_(7)
    assert query_projection.fp8_query_gemm(*inputs, padded[:m], unit_alpha=True)
    shared = torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    rows = query_projection.qb_rope_rows(positions, rope)
    assert query_projection.fp8_query_gemm(*inputs, shared, rope_rows=rows, unit_alpha=True)
    assert launches == [m, m]
    reference = _k64_query(inputs, m, heads)
    torch.cuda.synchronize()
    got = padded[:m].view(torch.uint8)
    assert torch.equal(got, reference.view(torch.uint8))
    assert torch.equal(got, shared.view(torch.uint8))
    seven = torch.tensor(7.0).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    assert bool((padded[m:].view(torch.uint8) == seven).all())


@_SM107_ONLY
@pytest.mark.parametrize("m", [2048, 4224])
@torch.inference_mode()
def test_sm107_tmem_a_query_graph_replay_on_changed_inputs(m):
    """The TMEM-A Q-B captured in a CUDA graph with the step's shared RoPE rows, replayed on changed activations,
    positions and rows, writes what an eager call writes."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, 1280, seed=m + 5)
    positions, rope = inputs[5], inputs[6]
    rows = query_projection.qb_rope_rows(positions, rope)
    out = torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    assert query_projection.fp8_query_gemm(*inputs, out, rope_rows=rows, unit_alpha=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert query_projection.fp8_query_gemm(*inputs, out, rope_rows=rows, unit_alpha=True)
    eager = torch.empty_like(out)
    for phase in range(2):
        for destination, source in zip(inputs, _problem(m, heads, 1280, seed=m + 50 + phase)):
            destination.copy_(source)
        rows.copy_(query_projection.qb_rope_rows(positions, rope))
        graph.replay()
        assert query_projection.fp8_query_gemm(*inputs, eager, rope_rows=rows, unit_alpha=True)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), eager.view(torch.uint8))


@_SM107_ONLY
@pytest.mark.parametrize(
    "m,tile,k64",
    [(m, (128, 256), True) for m in (17, 48, 64, 257, 300, 384)]
    + [(m, (256, 192), False) for m in (200, 255)],
)
@torch.inference_mode()
def test_sm107_decode_query_rows_match_their_tile(m, tile, k64):
    """SM107 decode rows write their tile's E4M3 query bit for bit, eager and replayed on changed inputs: the K64
    bands, the K32 tile and early release vs the plain launch."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, 1280, seed=m + 21)
    out = torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    assert query_projection.fp8_query_gemm(*inputs, out, early_release=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert query_projection.fp8_query_gemm(*inputs, out, early_release=True)
    reference = torch.empty_like(out)
    for phase in range(2):
        for destination, source in zip(inputs, _problem(m, heads, 1280, seed=m + 70 + phase)):
            destination.copy_(source)
        graph.replay()
        assert query_projection._run_fp8_query_gemm(
            *inputs, reference, None, tile=tile, cluster=(tile[0] // 128, 1), use_sm107_mma=k64
        )
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), reference.view(torch.uint8))


@_SM107_ONLY
@pytest.mark.parametrize("m", [768, 1020])
@torch.inference_mode()
def test_sm107_decode_step_shares_its_rope_rows_across_query_streams(m, monkeypatch):
    """Shared RoPE rows read by a side-stream and a main-stream Q-B give the K64 tile's bytes in graph replays."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, 1280, seed=m + 41)
    positions, rope = inputs[5], inputs[6]
    side = torch.cuda.Stream()
    fork, done = torch.cuda.Event(), torch.cuda.Event()
    outs = [torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn) for _ in range(2)]

    def step():
        rows = query_projection.qb_rope_rows(positions, rope)
        fork.record()
        with torch.cuda.stream(side):
            fork.wait()
            assert query_projection.fp8_query_gemm(
                *inputs, outs[0], rope_rows=rows, unit_alpha=True, early_release=True
            )
            done.record()
        assert query_projection.fp8_query_gemm(*inputs, outs[1], rope_rows=rows, unit_alpha=True)
        torch.cuda.current_stream().wait_event(done)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for destination, source in zip(inputs, _problem(m, heads, 1280, seed=m + 95)):
        destination.copy_(source)
    graph.replay()
    reference = _k64_query(inputs, m, heads)
    torch.cuda.synchronize()
    for out in outs:
        assert torch.equal(out.view(torch.uint8), reference.view(torch.uint8))


@_SM107_ONLY
@pytest.mark.parametrize("m", [4096, 4224, 16000, 49152])
@torch.inference_mode()
def test_sm107_qb_2cta_matches_the_1cta_kernel(m, monkeypatch):
    """The 2-CTA 256x128x64 TMEM-A kernel (the route from 4096 rows) gives the 1-CTA kernel's E4M3 query bit for bit:
    the same per-element K order (k tiles 0..9 x K blocks 0..1 into one fp32 accumulator) and epilogue."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import qb_tmem_a_sm107 as tmem_a
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    heads = 64
    inputs = _problem(m, heads, 1280, seed=m + 11)
    *_, positions, rope = inputs
    rows = query_projection.qb_rope_rows(positions, rope)
    assert tmem_a.qb_2cta_applies(m)
    routed = torch.empty(m + 256, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    routed[m:].fill_(7)
    assert query_projection.fp8_query_gemm(*inputs, routed[:m], rope_rows=rows, unit_alpha=True)
    single = torch.empty(m, heads * 512, device="cuda", dtype=torch.float8_e4m3fn)
    with monkeypatch.context() as patch:
        patch.setattr(tmem_a, "QB_2CTA_MIN_ROWS", 1 << 30)
        assert query_projection.fp8_query_gemm(*inputs, single, rope_rows=rows, unit_alpha=True)
    torch.cuda.synchronize()
    got = routed[:m].view(torch.uint8)
    assert torch.equal(got, single.view(torch.uint8))
    seven = torch.tensor(7.0).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    assert bool((routed[m:].view(torch.uint8) == seven).all())
    if m != 4096:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert query_projection.fp8_query_gemm(*inputs, routed[:m], rope_rows=rows, unit_alpha=True)
    for phase in range(2):
        for destination, source in zip(inputs, _problem(m, heads, 1280, seed=m + 50 + phase)):
            destination.copy_(source)
        rows.copy_(query_projection.qb_rope_rows(positions, rope))
        graph.replay()
        with monkeypatch.context() as patch:
            patch.setattr(tmem_a, "QB_2CTA_MIN_ROWS", 1 << 30)
            assert query_projection.fp8_query_gemm(*inputs, single, rope_rows=rows, unit_alpha=True)
        torch.cuda.synchronize()
        assert torch.equal(routed[:m].view(torch.uint8), single.view(torch.uint8))
