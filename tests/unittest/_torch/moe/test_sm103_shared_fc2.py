# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 shared expert against the stock BF16 × E4M3 down projection."""

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, DistributedTuningStrategy, autotune
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv4 import (
    DeepseekV4MoE,
    full_tp_shared_expert_forward,
)
from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe
from tensorrt_llm._torch.moe.kernels.blackwell.sm103_shared_expert import SharedFc2FastCtasRunner
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Requires SM103",
)


def _weight(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(115, 128, (n, k // 32), dtype=torch.uint8, device="cuda")
    return w, s


@pytest.mark.cpu_only
def test_sm103_shared_fc2_dspark_scope() -> None:
    """Keep the original projection only for the affected routed expert and decode layout."""
    keep_stock = DeepseekV4MoE._keep_stock_shared_fc2
    mapping = Mapping(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)
    assert not keep_stock(ModelConfig(mapping=mapping), QuantAlgo.NVFP4)
    four = ModelConfig(mapping=mapping, spec_config=DSparkDecodingConfig(max_draft_len=4))
    assert not keep_stock(four, QuantAlgo.NVFP4)
    config = ModelConfig(mapping=mapping, spec_config=DSparkDecodingConfig(max_draft_len=5))
    assert keep_stock(config, QuantAlgo.NVFP4)
    assert not keep_stock(config, QuantAlgo.W4A8_MXFP4_MXFP8)
    assert not keep_stock(ModelConfig(spec_config=config.spec_config), QuantAlgo.NVFP4)


@pytest.mark.parametrize("m,k,pdl", [(1, 320, False), (9, 576, True), (48, 640, True)])
@requires_sm103
@torch.inference_mode()
def test_sm103_shared_fc2_ab_bitwise(m: int, k: int, pdl: bool) -> None:
    """Cover a partial tile, the ninth K chunk and the two-part K reduction."""
    assert decode_moe.sm103_lowm_moe_supported()
    hidden = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    w, s = _weight(5120, k)
    op = torch.ops.trtllm.sm103_fast_shared_fc2_ab
    expected = mxfp8_lowm_linear(hidden, w, s)
    assert isinstance(expected, torch.Tensor)
    for ctas in (20, 32, 40, 80, 160):
        out = op(hidden, w, s, ctas, pdl)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (m, k, ctas)


@requires_sm103
@torch.inference_mode()
def test_sm103_shared_fc2_rejects_invalid_inputs() -> None:
    w, s = _weight(5120, 320)
    h = torch.empty(49, 320, dtype=torch.bfloat16, device="cuda")
    op = torch.ops.trtllm.sm103_fast_shared_fc2_ab
    with pytest.raises(RuntimeError, match="M <= 48"):
        op(h, w, s, 40)
    with pytest.raises(RuntimeError, match="CTA count"):
        op(h[:1], w, s, 41)
    with pytest.raises(RuntimeError, match="CTA count"):
        op(h[:1], w, s, 2**32 + 80)
    with pytest.raises(RuntimeError, match="invalid K"):
        op(h[:1, :256], w[:, :256].contiguous(), s[:, :8].contiguous(), 80)
    with pytest.raises(RuntimeError, match="s2"):
        op(h[:1], w, s[:-1], 40)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        op(h.flatten()[1:321].view(1, 320), w, s, 40)


@requires_sm103
@torch.inference_mode()
def test_sm103_shared_fc2_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve FC1-only binaries and skip tuning on unsupported devices."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    tuner = AutoTuner(warmup=1, repeat=3)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    x = torch.randn(8, 5120, device="cuda", dtype=torch.bfloat16)
    weights = (*_weight(640, 5120), *_weight(5120, 320))

    def run() -> torch.Tensor:
        return full_tp_shared_expert_forward(
            x, weights, 10.0, use_sm103_fast_fc1=True, use_sm103_fast_fc2=True
        )

    def stock() -> torch.Tensor:
        return full_tp_shared_expert_forward(x, weights, 10.0, use_sm103_fast_fc1=True)

    expected = stock()
    # An FC1-only binary must keep working with its original operator schema.
    fc1 = torch.ops.trtllm.sm103_fast_shared_fc1_swiglu
    legacy = Mock(wraps=torch.ops.trtllm)
    del legacy.sm103_fast_shared_fc2_ab
    legacy.sm103_fast_shared_fc1_swiglu.side_effect = lambda x, w, s, limit, out, enable_pdl: fc1(
        x, w, s, limit, out, enable_pdl
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch.ops, "trtllm", legacy)
        assert torch.equal(run(), expected)
        legacy.sm103_fast_shared_fc1_swiglu.assert_called_once()

    runner = SharedFc2FastCtasRunner(10.0, native_fc1=True, pdl=True)
    inputs = [x, *weights]
    with monkeypatch.context() as patch:
        patch.setattr(decode_moe, "sm103_lowm_moe_supported", lambda device: False)
        assert not runner.get_valid_tactics(inputs, None)
        patch.setattr(tuner, "choose_one", lambda *args: pytest.fail("unexpected SM103 tuning"))
        assert torch.equal(run(), full_tp_shared_expert_forward(x, weights, 10.0))

    with monkeypatch.context() as patch:
        patch.setattr(
            "tensorrt_llm._torch.moe.kernels.blackwell.sm103_shared_expert.run_sm103_shared_expert",
            lambda *args, **kwargs: pytest.fail("unexpected pair dispatch above eight rows"),
        )
        x = x.new_empty((9, 5120)).normal_()
        assert torch.equal(run(), full_tp_shared_expert_forward(x, weights, 10.0))


@requires_sm103
@torch.inference_mode()
def test_sm103_shared_fc2_tuning_and_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profile the pair, then replay with changed inputs and the selected dependency order."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    tuner = AutoTuner(warmup=1, repeat=3)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    x = torch.randn(8, 5120, device="cuda", dtype=torch.bfloat16)
    weights = (*_weight(640, 5120), *_weight(5120, 320))

    def run() -> torch.Tensor:
        return full_tp_shared_expert_forward(
            x, weights, 10.0, use_sm103_fast_fc1=True, use_sm103_fast_fc2=True
        )

    def stock() -> torch.Tensor:
        return full_tp_shared_expert_forward(x, weights, 10.0, use_sm103_fast_fc1=True)

    expected = stock()
    # An empty cache must exercise the native pair, even with autotuning disabled.
    native = torch.ops.trtllm.sm103_fast_shared_fc2_ab
    grids: list[int] = []

    def record_grid(
        hidden: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, ctas: int, pdl: bool
    ) -> torch.Tensor:
        grids.append(ctas)
        return native(hidden, w2, s2, ctas, pdl)

    with monkeypatch.context() as patch:
        patch.setattr(torch.ops.trtllm, "sm103_fast_shared_fc2_ab", record_grid)
        assert torch.equal(run(), expected)
    assert grids == [80]
    runner = SharedFc2FastCtasRunner(10.0, native_fc1=True, pdl=True)
    config = runner.tuning_config
    assert config.distributed_tuning_strategy is DistributedTuningStrategy.INDEPENDENT
    bucket = config.dynamic_tensor_specs[0].map_to_tuning_buckets
    assert [bucket(m) for m in range(1, 9)] == [1, 2, 4, 4, 6, 6, 8, 8]
    inputs = [x, *weights]
    tactics = runner.get_valid_tactics(inputs, None)
    assert set(tactics) == {(c, e) for c in (0, 20, 32, 40, 80, 160) for e in (False, True)}
    assert not runner.get_valid_tactics([x, *weights[:-1], weights[-1][:-1]], None)
    assert not runner.get_valid_tactics([x.new_empty((9, 5120)), *weights], None)
    for tactic in tactics:
        assert torch.equal(runner.forward(inputs, tactic=tactic), expected), tactic
    with autotune(True, skip_dynamic_tuning_buckets=True, quiet=True):
        assert torch.equal(run(), expected)
    _, selected = tuner.choose_one(runner.op_name, [runner], runner.tuning_config, inputs)
    assert selected in tactics
    assert not tuner.stats.failed_profiling_count[runner.op_name]

    graph = torch.cuda.CUDAGraph()
    grids.clear()
    with monkeypatch.context() as patch:
        patch.setattr(torch.ops.trtllm, "sm103_fast_shared_fc2_ab", record_grid)
        with torch.cuda.graph(graph):
            captured = run()
    assert grids == ([selected[0]] if selected[0] else [])
    for _ in range(2):
        x.normal_()
        graph.replay()
        assert torch.equal(captured, stock())


@pytest.mark.parametrize("m,native_fc1", [(8, True), (8, False), (9, True)])
@requires_sm103
@torch.inference_mode()
def test_sm103_shared_fc2_producer_graph(
    monkeypatch: pytest.MonkeyPatch, m: int, native_fc1: bool
) -> None:
    """Replay both producers and PDL orders with one and two output tiles per warp."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    weights = (*_weight(1152, 5120), *_weight(5120, 576))
    runner = SharedFc2FastCtasRunner(10.0, native_fc1=native_fc1, pdl=True)
    tactics = [(grid, before) for grid in (32, 80) for before in (False, True)]

    def run_pair() -> list[torch.Tensor]:
        return [runner.forward([x, *weights], tactic=tactic) for tactic in tactics]

    run_pair()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run_pair()
    x.normal_()
    graph.replay()
    expected = full_tp_shared_expert_forward(x, weights, 10.0, use_sm103_fast_fc1=native_fc1)
    for tactic, output in zip(tactics, outputs, strict=True):
        assert torch.equal(output.view(torch.int16), expected.view(torch.int16)), tactic
