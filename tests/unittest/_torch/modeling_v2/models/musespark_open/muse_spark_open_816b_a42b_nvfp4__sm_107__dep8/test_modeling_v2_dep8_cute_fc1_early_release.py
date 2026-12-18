# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gen lever ``cute_fc1_early_release``: the CuTe FC1 kernel frees its overlapping accumulator right after loading
the subtile that holds the overlapped columns (``BlockScaledContiguousGatherGroupedGemmKernel.early_acc_release``).

Only when the accumulator is released moves, so the FC1 output codes and block scales must be bitwise the default
kernel's: on the DEP16 verify round of one rank (``test_modeling_v2_dep8_cute_fc1``'s setup) for cold, average, hot
and the real hottest-rank routings at three local-expert windows, eagerly and under CUDA-graph replay with the
routing changed between replays.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)

on_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the CuTe FC1 is served (and measured) on sm103 only",
)


def _kernel_and_runner():
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (  # noqa: E501
        BlockScaledContiguousGatherGroupedGemmKernel,
    )

    return (
        BlockScaledContiguousGatherGroupedGemmKernel,
        ops.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
    )


def test_the_lever_follows_cute_fc1_and_needs_it():
    assert (
        gen_levers.LEVERS.index("cute_fc1_early_release") == gen_levers.LEVERS.index("cute_fc1") + 1
    )
    with pytest.raises(ValueError, match="needs cute_fc1"):
        gen_levers.construct_gen_levers(
            object(), object(), None, {gen_levers.ENV: "cute_fc1_early_release"}
        )


def test_the_default_kernel_keeps_the_served_release():
    kernel, _runner = _kernel_and_runner()
    assert kernel.early_acc_release is False


def test_install_sets_the_class_flag_once_and_drops_compiled_kernels(monkeypatch):
    kernel, runner = _kernel_and_runner()
    monkeypatch.setattr(kernel, "early_acc_release", False)
    monkeypatch.setattr(runner, "kernel_cache", {"stale": object()})
    assert gen_levers.install_cute_fc1_early_release() is True
    assert kernel.early_acc_release is True and runner.kernel_cache == {}
    assert gen_levers.install_cute_fc1_early_release() is False


def _fc1_bytes(t, data, sf, arguments, alpha, profiles, loc_off, sizes):
    """FC1 output codes and block scales of every routed row, per profile (current kernel flag)."""
    out = {}
    sf_operand = torch.ones(1, dtype=torch.float32, device="cuda")
    for profile in profiles:
        meta = t._buffers(sizes)
        ids, _scales = t._routing(t._loads(profile), loc_off, t.ROWS, seed=sum(map(ord, profile)))
        t._write_meta(meta, ids, loc_off)
        t.op.fc1(
            data,
            sf,
            t._metadata(meta),
            arguments["gemm1_weights"],
            arguments["gemm1_weights_scale"],
            alpha,
            sf_operand,
            meta["gemm1_output"],
            meta["gemm1_output_scale"],
            sizes[0],
        )
        torch.cuda.synchronize()
        out[profile] = (
            meta["gemm1_output"][: sizes[5]].clone(),
            meta["gemm1_output_scale"][: sizes[6]].clone(),
            t._routed(meta),
        )
    return out


@on_sm103
@pytest.mark.parametrize("loc_off", [0, 112, 240])
def test_early_release_is_bitwise_the_default_kernel(monkeypatch, loc_off):
    import test_modeling_v2_dep8_cute_fc1 as t

    kernel, runner = _kernel_and_runner()
    profiles = ["single", "cold12", "uniform", "c8f26", "c8f31", "hot41", "hot_real"]
    data, sf, arguments, alpha = t._setup(loc_off)
    _lib, _config, sizes = t._lib_sizes(loc_off)
    monkeypatch.setattr(runner, "kernel_cache", {})
    monkeypatch.setattr(kernel, "early_acc_release", False)
    ref = _fc1_bytes(t, data, sf, arguments, alpha, profiles, loc_off, sizes)
    runner.kernel_cache.clear()
    monkeypatch.setattr(kernel, "early_acc_release", True)
    got = _fc1_bytes(t, data, sf, arguments, alpha, profiles, loc_off, sizes)
    w = t.INTER // 2
    for profile in profiles:
        (a, a_sf, idx), (b, b_sf, _) = ref[profile], got[profile]
        assert idx.numel() == sum(t._loads(profile))
        assert torch.equal(a.view(-1, w)[idx], b.view(-1, w)[idx]), f"{profile}: FC1 codes differ"
        assert torch.equal(a_sf, b_sf), f"{profile}: FC1 block scales differ"


@on_sm103
def test_early_release_under_graph_replay(monkeypatch):
    import test_modeling_v2_dep8_cute_fc1 as t

    kernel, runner = _kernel_and_runner()
    loc_off = 48
    data, sf, arguments, alpha = t._setup(loc_off, seed=5)
    _lib, _config, sizes = t._lib_sizes(loc_off)
    sf_operand = torch.ones(1, dtype=torch.float32, device="cuda")

    def run_graph(flag):
        runner.kernel_cache.clear()
        monkeypatch.setattr(kernel, "early_acc_release", flag)
        meta = t._buffers(sizes)
        t._write_meta(meta, t._routing(t._loads("uniform"), loc_off, t.ROWS, seed=1)[0], loc_off)

        def call():
            return t.op.fc1(
                data,
                sf,
                t._metadata(meta),
                arguments["gemm1_weights"],
                arguments["gemm1_weights_scale"],
                alpha,
                sf_operand,
                meta["gemm1_output"],
                meta["gemm1_output_scale"],
                sizes[0],
            )

        call()  # compile
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        outs = []
        for k, profile in enumerate(["hot41", "cold12", "hot_real", "c8f31"]):
            ids, _sc = t._routing(t._loads(profile), loc_off, t.ROWS, seed=100 + k)
            t._write_meta(meta, ids, loc_off)
            graph.replay()
            torch.cuda.synchronize()
            outs.append(
                (
                    meta["gemm1_output"][: sizes[5]].clone(),
                    meta["gemm1_output_scale"][: sizes[6]].clone(),
                    t._routed(meta),
                )
            )
        return outs

    monkeypatch.setattr(runner, "kernel_cache", {})
    ref = run_graph(False)
    got = run_graph(True)
    w = t.INTER // 2
    for k, ((a, a_sf, idx), (b, b_sf, _)) in enumerate(zip(ref, got)):
        assert torch.equal(a.view(-1, w)[idx], b.view(-1, w)[idx]), f"replay {k}: FC1 codes differ"
        assert torch.equal(a_sf, b_sf), f"replay {k}: FC1 block scales differ"
