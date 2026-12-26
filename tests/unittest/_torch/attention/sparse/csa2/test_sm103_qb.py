# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Any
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
    from tensorrt_llm._torch.autotuner import AutoTuner, _majority_entries

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    args = _problem(m, 64, 1280, seed=m, nan_padding=True)
    out = torch.empty((m, 32768), device="cuda", dtype=torch.float8_e4m3fn)
    expected = torch.empty_like(out)
    monkeypatch.setattr(qb_tmem_a_sm103, "_COMPILED", {})

    tile = q._fp8_query_tile(m, 32768)
    reference = partial(q._run_fp8_query_gemm, *args, expected, None, tile=tile, cluster=(2, 1))
    assert reference()
    op, cache = q.CSA2_FP8_QUERY_AUTOTUNED_OP, tuner.profiling_cache

    def key(runner: q.FP8QueryGemmRunner) -> tuple:
        return cache.get_cache_key(op, runner, tuple(t.shape for t in args), runner.tuning_config)

    legacy_runner = q.FP8QueryGemmRunner(False, args[5].dtype)
    if m == 16639:
        cache[key(legacy_runner)] = (0, 6, 0.2)
        with patch.object(q, "_run_fp8_query_gemm", return_value=True) as launch:
            assert q.fp8_query_gemm(*args, out, tune=False)
        assert launch.call_args.kwargs["pdl_prefetch_b"] == 4
        runner = q.FP8QueryGemmRunner(False, args[5].dtype, tmem_a=True)
        winner = (0, q._TMEM_A_TACTIC_INDEX, 0.1)
        assert {6, winner[1]} <= set(runner.get_valid_tactics(list(args), None))
        ranks = [{key(runner): (0, 6, 0.2)}, {key(runner): winner}, {key(runner): winner}]
        cache[key(runner)] = _majority_entries(ranks)[key(runner)]
        cold_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold_graph):
            assert q.fp8_query_gemm(*args, out, tune=False)
        cold_graph.replay()
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        assert not qb_tmem_a_sm103._COMPILED
        warm_args = _problem(16384, 64, 1280, seed=16384)
        assert qb_tmem_a_sm103.run_qb_tmem_a_sm103(warm_args, out[:16384])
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

    compiled = next(iter(qb_tmem_a_sm103._COMPILED.values()), None)
    graph = torch.cuda.CUDAGraph()
    torch.bitwise_not(expected.view(torch.uint8), out=out.view(torch.uint8))
    for context in (nullcontext(), torch.cuda.graph(graph)):
        with patch.object(q, "_run_fp8_query_gemm", wraps=q._run_fp8_query_gemm) as legacy, context:
            assert q.fp8_query_gemm(*args, out, tune=False)
        if m == 16639:
            assert next(iter(qb_tmem_a_sm103._COMPILED.values())) is compiled
            legacy.assert_not_called()
        else:
            legacy.assert_called_once()
            assert legacy.call_args.kwargs["cluster"] == ((2, 2) if m == 1536 else (2, 1))
            assert legacy.call_args.kwargs["b_evict_first"] == (m == 1536)
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    alpha, positions = args[4:6]
    alpha.fill_(0.75)
    positions.copy_((positions + 1) % 64)
    graph.replay()
    assert reference()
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
    cache.add_independent_op(op, strategy=runner.tuning_config.distributed_tuning_strategy)
    cache[key] = (0, tactic, 0.1)
    path = tmp_path / "qb-tactics.json"
    cache.save_cache(path, rank=0)
    cache.clear()
    cache.load_cache(path, rank=1)
    assert key not in cache.get_specific_custom_op(op)
    cache.load_cache(path, rank=0)

    attention = Mock(_fuse_q_norm_quant=True, _lowm_projects=Mock(return_value=False))
    attention._qb_default_backends = MXFP8_DEFAULT_BACKENDS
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
        with autotune(), patch.object(tuner, "_profile_single_kernel") as profile_attempt:
            expected = project(native)
        profile_attempt.assert_not_called()
        with patch.object(projection, "mxfp8_query_gemm", return_value=expected) as gemm:
            assert project(tuple(list(MXFP8_DEFAULT_BACKENDS))) is expected
        assert "cublaslt" not in gemm.call_args.kwargs["allowed_backends"]
        fallback = CSA2QbMXFP8GemmRunner(torch.bfloat16, tuning_backends)
        run.side_effect = AssertionError("cuBLASLt ran with ineligible inputs")
        assert torch.equal(fallback(small_inputs, tactic=tactic), fallback(small_inputs, tactic=-1))
        with patch.object(fallback.runners[native[0]], "forward", return_value=expected):
            for i in (1, 3):
                bad = inputs.copy()
                bad[i] = bad[i].new_empty((bad[i].numel() + 1,))[1:].view_as(bad[i])
                assert fallback(bad, tactic=tactic) is expected
        run.assert_called_once()
        with pytest.raises(ValueError, match="Invalid MXFP8 allowed backends"):
            project(())
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    inputs[0].view(torch.uint8).bitwise_xor_(0x80)
    graph.replay()
    expected = project(native)
    assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))

    timings: dict[tuple, float] = {}

    def profile(**kwargs: Any) -> float:
        elapsed = timings[kwargs["tactic"]] = AutoTuner._profile_single_kernel(tuner, **kwargs)
        return elapsed

    with (
        patch.object(tuner, "_is_distributed", return_value=True),
        patch.object(tuner, "_hit_on_all_ranks", side_effect=AssertionError("Q-B collective")),
        patch.object(tuner, "_profile_single_kernel", side_effect=profile),
        autotune(),
    ):
        for tensors in (small_inputs, inputs):
            projection.mxfp8_query_gemm(*tensors, allowed_backends=tuning_backends, query_b=True)
    assert tactic in timings and isfinite(timings[tactic])
    assert len(cache.get_specific_custom_op(op)) == 3
