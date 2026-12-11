# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from .test_query_projection import _problem

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CSA2 SM103 Q-B tactics require GB300 or B300",
)


@pytest.mark.parametrize("m", [1536, 16512, 16639], ids=["high", "odd-tile-fallback", "even-tile"])
@torch.inference_mode()
def test_sm103_qb_bitwise_and_graph(monkeypatch, m):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import qb_tmem_a_sm103
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection as q
    from tensorrt_llm._torch.autotuner import AutoTuner

    args = _problem(m, 64, 1280, seed=m, nan_padding=True)
    out = torch.empty((m, 32768), device="cuda", dtype=torch.float8_e4m3fn)
    expected = torch.empty_like(out)
    monkeypatch.setattr(qb_tmem_a_sm103, "_COMPILED", {})
    tile = q._fp8_query_tile(m, 32768)
    assert q._run_fp8_query_gemm(
        *args, expected, None, tile=tile, cluster=(2, 1), b_evict_first=m <= 1408
    )
    compiled_key = (args[0].get_device(), args[5].dtype)
    compiled = None
    if m == 16639:
        cold_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold_graph):
            assert q.fp8_query_gemm(*args, out, tune=False)
        cold_graph.replay()
        assert not qb_tmem_a_sm103._COMPILED
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        warm_args = _problem(16384, 64, 1280, seed=16384)
        assert q.fp8_query_gemm(*warm_args, out[:16384], tune=False)
        compiled = qb_tmem_a_sm103._COMPILED[compiled_key]
    if m == 1536:
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        runner = q.FP8QueryGemmRunner(False, args[5].dtype, high_tactic=True)
        old_runner = q.FP8QueryGemmRunner(False, args[5].dtype)
        tactic = q._HIGH_QUERY_TACTIC_INDEX
        assert tactic in runner.get_valid_tactics(list(args), None)
        shapes = tuple(t.shape for t in args)
        op = q.CSA2_FP8_QUERY_AUTOTUNED_OP
        key = tuner.profiling_cache.get_cache_key(op, runner, shapes, runner.tuning_config)
        assert key[:-1] == tuner.profiling_cache.get_cache_key(
            op, old_runner, shapes, old_runner.tuning_config
        )
        tuner.profiling_cache[key] = (0, tactic, 0.1)
        amax_runner = q.FP8QueryGemmRunner(True, args[5].dtype, high_tactic=True)
        assert tactic not in amax_runner.get_valid_tactics(list(args), None)
        amax = torch.zeros(1, device=out.device, dtype=torch.int32)
        with patch.object(q, "_run_fp8_query_gemm", return_value=True) as launch:
            assert amax_runner(list(args), tactic=tactic, quant_q=out, amax=amax)
        assert launch.call_args.kwargs["cluster"] == (2, 1)
        assert launch.call_args.args[8] is amax
    with patch.object(q, "_run_fp8_query_gemm", wraps=q._run_fp8_query_gemm) as legacy:
        assert q.fp8_query_gemm(*args, out, tune=False)
        if m == 16639:
            assert qb_tmem_a_sm103._COMPILED[compiled_key] is compiled
            legacy.assert_not_called()
        else:
            assert not qb_tmem_a_sm103._COMPILED
            assert legacy.call_args.kwargs["cluster"] == ((2, 2) if m == 1536 else (2, 1))
            assert legacy.call_args.kwargs["b_evict_first"] == (m == 1536)
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert q.fp8_query_gemm(*args, out, tune=False)
    alpha, positions = args[4:6]
    alpha.fill_(0.75)
    positions.copy_((positions + 1) % 64)
    graph.replay()
    assert q._run_fp8_query_gemm(
        *args, expected, None, tile=tile, cluster=(2, 1), b_evict_first=m <= 1408
    )
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@torch.inference_mode()
def test_sm103_cublaslt_qb_cache(monkeypatch, tmp_path):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import mxfp8_query_gemm
    from tensorrt_llm._torch.autotuner import AutoTuner, DistributedTuningStrategy, autotune
    from tensorrt_llm._torch.custom_ops.mxfp8_gemm import (
        CSA2_QB_MXFP8_AUTOTUNED_OP,
        CSA2QbMXFP8GemmRunner,
    )
    from tensorrt_llm._torch.modules.mxfp8_cublaslt import CuBLASLtMXFP8GemmRunner

    inputs = list(_problem(4096, 64, 1280, seed=63)[:4])
    backends = ("trtllm_cutlass",)
    runner = CSA2QbMXFP8GemmRunner(torch.bfloat16, (*backends, "cublaslt"))
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    key = tuner.profiling_cache.get_cache_key(
        CSA2_QB_MXFP8_AUTOTUNED_OP, runner, tuple(x.shape for x in inputs), runner.tuning_config
    )
    tactic = ("cublaslt", 0)
    assert tactic in runner.get_valid_tactics(inputs, None)
    tuner.profiling_cache.add_independent_op(
        CSA2_QB_MXFP8_AUTOTUNED_OP, strategy=runner.tuning_config.distributed_tuning_strategy
    )
    tuner.profiling_cache[key] = (0, tactic, 0.1)
    path = tmp_path / "qb-tactics.json"
    tuner.profiling_cache.save_cache(path, rank=0)

    reloaded = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", reloaded)
    reloaded.profiling_cache.load_cache(path, rank=0)

    def project():
        return mxfp8_query_gemm(*inputs, allowed_backends=backends, query_b=True)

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
        run.assert_called_once()
        assert run.call_args.kwargs["tactic"] == 0
    expected = runner(inputs, tactic=-1)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    inputs[0].view(torch.uint8).bitwise_xor_(0x80)
    graph.replay()
    expected = runner(inputs, tactic=-1)
    assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))

    # A rank below the cuBLASLt threshold still tunes independently.
    small_inputs = [inputs[0][:-128], inputs[1][: 3968 * (1280 // 32)], *inputs[2:]]
    with (
        patch.object(reloaded, "_is_distributed", return_value=True),
        patch.object(reloaded, "_hit_on_all_ranks", side_effect=AssertionError("Q-B collective")),
        patch.object(reloaded, "choose_one", wraps=reloaded.choose_one) as choose,
        autotune(),
    ):
        mxfp8_query_gemm(*small_inputs, allowed_backends=backends, query_b=True)
    op, (small_runner,), config, _ = choose.call_args.args
    assert op == CSA2_QB_MXFP8_AUTOTUNED_OP
    assert small_runner.allowed_backends == backends
    assert config.distributed_tuning_strategy is DistributedTuningStrategy.INDEPENDENT
