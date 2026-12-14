# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from .test_query_projection import _problem

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CSA2 SM103 Q-B tactics require GB300 or B300",
)


@pytest.mark.parametrize("m", [1536, 16512, 16639], ids=["high", "odd-tile-fallback", "even-tile"])
@torch.inference_mode()
def test_sm103_qb_bitwise_and_graph(monkeypatch: pytest.MonkeyPatch, m: int) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import qb_tmem_a_sm103
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection as q
    from tensorrt_llm._torch.autotuner import AutoTuner

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    args = _problem(m, 64, 1280, seed=m, nan_padding=True)
    out = torch.empty((m, 32768), device="cuda", dtype=torch.float8_e4m3fn)
    expected = torch.empty_like(out)
    monkeypatch.setattr(qb_tmem_a_sm103, "_COMPILED", {})

    def reference() -> None:
        assert q._run_fp8_query_gemm(
            *args, expected, None, tile=q._fp8_query_tile(m, 32768), cluster=(2, 1)
        )

    reference()
    op, cache = q.CSA2_FP8_QUERY_AUTOTUNED_OP, tuner.profiling_cache
    shapes = tuple(t.shape for t in args)

    def key(runner: q.FP8QueryGemmRunner) -> tuple:
        return cache.get_cache_key(op, runner, shapes, runner.tuning_config)

    legacy_runner = q.FP8QueryGemmRunner(False, args[5].dtype)
    compiled = None
    compiled_key = (args[0].get_device(), args[5].dtype)
    if m != 1536:
        tmem_runner = q._TmemAQueryGemmRunner(False, args[5].dtype)
        cache[key(tmem_runner)] = (1, q._TMEM_A_TACTIC_INDEX, 0.1)
    if m == 16639:
        cold_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold_graph):
            assert q.fp8_query_gemm(*args, out, tune=False)
        cold_graph.replay()
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        cache[key(legacy_runner)] = (0, 6, 0.2)
        assert q.fp8_query_gemm(*args, out, tune=False)
        assert not qb_tmem_a_sm103._COMPILED
        cache.drop_entry(key(legacy_runner))
        warm_args = _problem(16384, 64, 1280, seed=16384)
        assert qb_tmem_a_sm103.run_qb_tmem_a_sm103(warm_args, out[:16384])
        compiled = qb_tmem_a_sm103._COMPILED[compiled_key]
    elif m == 16512:
        monkeypatch.setattr(
            qb_tmem_a_sm103, "run_qb_tmem_a_sm103", Mock(side_effect=AssertionError("odd M tiles"))
        )
    else:
        runner = q.FP8QueryGemmRunner(False, args[5].dtype, high_tactic=True)
        tactic = q._HIGH_QUERY_TACTIC_INDEX
        assert tactic in runner.get_valid_tactics(list(args), None)
        assert key(runner)[:-1] == key(legacy_runner)
        cache[key(runner)] = (0, tactic, 0.1)
        amax_runner = q.FP8QueryGemmRunner(True, args[5].dtype, high_tactic=True)
        assert tactic not in amax_runner.get_valid_tactics(list(args), None)
        amax = torch.zeros(1, device=out.device, dtype=torch.int32)
        with patch.object(q, "_run_fp8_query_gemm", return_value=True) as launch:
            assert amax_runner(list(args), tactic=tactic, quant_q=out, amax=amax)
        assert launch.call_args.kwargs["cluster"] == (2, 1)

    graph = torch.cuda.CUDAGraph()
    torch.bitwise_not(expected.view(torch.uint8), out=out.view(torch.uint8))
    for context in (nullcontext(), torch.cuda.graph(graph)):
        with patch.object(q, "_run_fp8_query_gemm", wraps=q._run_fp8_query_gemm) as legacy:
            with context:
                assert q.fp8_query_gemm(*args, out, tune=False)
            if m == 16639:
                assert qb_tmem_a_sm103._COMPILED[compiled_key] is compiled
                legacy.assert_not_called()
            else:
                legacy.assert_called_once()
                cluster = (2, 2) if m == 1536 else (2, 1)
                assert legacy.call_args.kwargs["cluster"] == cluster
                assert legacy.call_args.kwargs["b_evict_first"] == (m == 1536)
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    alpha, positions = args[4:6]
    alpha.fill_(0.75)
    positions.copy_((positions + 1) % 64)
    graph.replay()
    reference()
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@torch.inference_mode()
def test_sm103_cublaslt_qb_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.custom_ops.mxfp8_gemm import (
        CSA2_QB_MXFP8_AUTOTUNED_OP,
        MXFP8_DEFAULT_BACKENDS,
        CSA2QbMXFP8GemmRunner,
    )
    from tensorrt_llm._torch.modules.mxfp8_cublaslt import CuBLASLtMXFP8GemmRunner

    inputs = list(_problem(4096, 64, 1280, seed=63)[:4])
    native = ("trtllm_cutlass",)
    tuning_backends = (*native, "cublaslt")
    small_inputs = [inputs[0][:-128], inputs[1][: 3968 * (1280 // 32)], *inputs[2:]]
    backends = (*projection.projection_backends(4096, MXFP8_DEFAULT_BACKENDS), "cublaslt")
    runner = CSA2QbMXFP8GemmRunner(torch.bfloat16, backends)
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    op, cache = CSA2_QB_MXFP8_AUTOTUNED_OP, tuner.profiling_cache
    key = cache.get_cache_key(op, runner, tuple(x.shape for x in inputs), runner.tuning_config)
    tactic = ("cublaslt", 0)
    assert tactic in runner.get_valid_tactics(inputs, None)
    for i in (1, 3):
        bad = inputs.copy()
        bad[i] = bad[i].new_empty((bad[i].numel() + 1,))[1:].view_as(bad[i])
        assert tactic not in runner.get_valid_tactics(bad, None)
    cache.add_independent_op(op, strategy=runner.tuning_config.distributed_tuning_strategy)
    cache[key] = (0, tactic, 0.1)
    path = tmp_path / "qb-tactics.json"
    cache.save_cache(path, rank=0)

    rank_1_cache = AutoTuner().profiling_cache
    rank_1_cache.load_cache(path, rank=1)
    assert key not in rank_1_cache.get_specific_custom_op(op)
    cache.load_cache(path, rank=0)

    attention = Mock(_fuse_q_norm_quant=True, _lowm_projects=Mock(return_value=False))
    attention._small_m.return_value = False
    attention.wq_b.weight, attention.wq_b.weight_scale = inputs[2:]
    latent = torch.empty_like(inputs[0], dtype=torch.bfloat16)
    monkeypatch.setattr(projection, "rms_norm_mxfp8", Mock(return_value=(latent, *inputs[:2])))

    def project(allowed: tuple[str, ...] = MXFP8_DEFAULT_BACKENDS) -> torch.Tensor:
        attention.wq_b.mxfp8_allowed_backends = allowed
        _, output = DeepseekV41Attention._project_query_latent(attention, latent, tune=False)
        assert output is not None
        return output

    original = CuBLASLtMXFP8GemmRunner.forward
    graph = torch.cuda.CUDAGraph()
    with patch.object(
        CuBLASLtMXFP8GemmRunner, "forward", autospec=True, side_effect=original
    ) as run:
        actual = project()
        assert run.call_args.kwargs["tactic"] == 0
        run.reset_mock()
        with torch.cuda.graph(graph):
            captured = project()
        assert run.call_args.kwargs["tactic"] == 0
        expected = project(native)
        fallback = CSA2QbMXFP8GemmRunner(torch.bfloat16, tuning_backends)
        assert torch.equal(fallback(small_inputs, tactic=tactic), fallback(small_inputs, tactic=-1))
        run.assert_called_once()
        with pytest.raises(ValueError, match="Invalid MXFP8 allowed backends"):
            project(())
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    inputs[0].view(torch.uint8).bitwise_xor_(0x80)
    graph.replay()
    expected = project(native)
    assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))

    profile_kernel = tuner._profile_single_kernel
    with (
        patch.object(tuner, "_is_distributed", return_value=True),
        patch.object(tuner, "_hit_on_all_ranks", side_effect=AssertionError("Q-B collective")),
        patch.object(tuner, "_profile_single_kernel", wraps=profile_kernel) as profile,
        autotune(),
    ):
        for tensors in (small_inputs, inputs):
            projection.mxfp8_query_gemm(*tensors, allowed_backends=tuning_backends, query_b=True)
    assert any(call.kwargs["tactic"] == tactic for call in profile.call_args_list)
    assert len(cache.get_specific_custom_op(op)) == 3
