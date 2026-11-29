# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise runtime BF16 linear dispatch across token counts and layouts."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3NextConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3Linear
from tensorrt_llm._torch.models.modeling_gpt_oss import MIN_LATENCY_TINYGEMM_NUM_TOKENS, MLPBlock
from tensorrt_llm._torch.modules import context_logits as context_logits_module
from tensorrt_llm._torch.modules import deterministic_linear as deterministic_linear_module
from tensorrt_llm._torch.modules import linear as linear_module
from tensorrt_llm._torch.modules.context_logits import ContextLogitsWorkspace
from tensorrt_llm._torch.modules.deterministic_linear import (
    deterministic_linear,
    deterministic_linear_enabled,
    row_counts_per_tile,
    use_deterministic_linear,
    warn_if_deterministic_linear_switch_changed,
)
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod, copy_weight
from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 100, reason="Deterministic BF16 GEMM is SM100 only"
)


@pytest.mark.parametrize("layout", ["contiguous", "row_stride", "column_stride"])
@pytest.mark.parametrize("bias_enabled", [False, True])
def test_linear_token_count_invariance(monkeypatch, layout, bias_enabled):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(1942)
    n, k = 513, 1031
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if bias_enabled else None
    layer = SimpleNamespace(
        weight=weight,
        tp_size=1,
        use_custom_cublas_mm=False,
        use_cute_dsl_bf16_gemm=False,
        mapping=None,
    )
    method = UnquantizedLinearMethod()
    target = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([method.apply(layer, row[None], bias) for row in target])
    reference = target.double() @ weight.double().T
    if bias is not None:
        reference += bias.double()
    torch.testing.assert_close(
        expected.float(), reference.bfloat16().float(), rtol=0.008, atol=0.001
    )
    for m in (8, 31, 32, 63, 64, 127, 128, 129, 255, 256, 513):
        width = k if layout == "contiguous" else 2 * k
        storage = torch.randn(m, width, device="cuda", dtype=torch.bfloat16)
        inputs = (
            storage
            if layout == "contiguous"
            else (storage[:, :k] if layout == "row_stride" else storage[:, ::2])
        )
        indices = torch.linspace(0, m - 1, 8, device="cuda").long()
        inputs[indices] = target
        actual = method.apply(layer, inputs, bias)
        torch.testing.assert_close(actual[indices], expected, rtol=0, atol=0)


def test_linear_cuda_graph_reads_updated_input(monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(17)
    layer = SimpleNamespace(
        weight=torch.randn(97, 257, device="cuda", dtype=torch.bfloat16),
        tp_size=1,
        use_custom_cublas_mm=False,
        use_cute_dsl_bf16_gemm=False,
        mapping=None,
    )
    x = torch.randn(2, 4, 257, device="cuda", dtype=torch.bfloat16)
    method = UnquantizedLinearMethod()
    expected = method.apply(layer, x, None)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = method.apply(layer, x, None)
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    x.mul_(0.5)
    expected = method.apply(layer, x, None)
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("output_dtype", [None, torch.float32], ids=["bf16", "fp32"])
@torch.inference_mode()
def test_lm_head_token_count_invariance(monkeypatch, output_dtype):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(11)
    hidden_size, vocab_size = 4096, 131072
    head = LMHead(vocab_size, hidden_size, dtype=torch.bfloat16, output_dtype=output_dtype).cuda()
    head.weight.copy_(
        torch.randn(vocab_size, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.02
    )
    target = torch.randn(8, hidden_size, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([head(row[None]) for row in target])
    assert expected.dtype == (output_dtype or torch.bfloat16)
    reference = target.double() @ head.weight[:4096].double().T
    if output_dtype is None:
        torch.testing.assert_close(
            expected[:, :4096].float(), reference.bfloat16().float(), rtol=0.008, atol=0.001
        )
    else:
        torch.testing.assert_close(expected[:, :4096].double(), reference, rtol=1e-4, atol=1e-4)
    for m in (8, 31, 64, 257, 513):
        inputs = torch.randn(m, hidden_size, device="cuda", dtype=torch.bfloat16)
        indices = torch.linspace(0, m - 1, 8, device="cuda").long()
        inputs[indices] = target
        torch.testing.assert_close(head(inputs)[indices], expected, rtol=0, atol=0)


@pytest.mark.parametrize("output_dtype", [None, torch.float32], ids=["bf16", "fp32"])
@torch.inference_mode()
def test_context_logits_projection_token_count_invariance(monkeypatch, output_dtype):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(11)
    hidden_size, vocab_size = 4096, 131072
    head = LMHead(vocab_size, hidden_size, dtype=torch.bfloat16, output_dtype=output_dtype).cuda()
    head.weight.copy_(
        torch.randn(vocab_size, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.02
    )
    workspace = ContextLogitsWorkspace(head)

    def project(hidden):
        buffers = workspace.acquire(hidden.shape[0], host_storage=False)
        return workspace.project(head, hidden, buffers).clone()

    target = torch.randn(8, hidden_size, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([project(row[None]) for row in target])
    assert expected.dtype == torch.float32
    # The chunked context projection and the LM head's own forward agree.
    torch.testing.assert_close(expected, head(target).float(), rtol=0, atol=0)
    for m in (8, 33, 257, 513):
        inputs = torch.randn(m, hidden_size, device="cuda", dtype=torch.bfloat16)
        indices = torch.linspace(0, m - 1, 8, device="cuda").long()
        inputs[indices] = target
        torch.testing.assert_close(project(inputs)[indices], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "umbrella, component, enabled",
    [(None, None, False), ("1", None, True), (None, "1", True), ("0", "0", False)],
)
def test_either_switch_selects_the_fixed_reduction(monkeypatch, umbrella, component, enabled):
    for name, value in (
        ("FORCE_DETERMINISTIC", umbrella),
        ("FORCE_LINEAR_KERNEL_DETERMINISTIC", component),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    deterministic_linear_enabled.cache_clear()
    assert deterministic_linear_enabled() is enabled
    x = torch.randn(3, 257, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(97, 257, device="cuda", dtype=torch.bfloat16)
    assert use_deterministic_linear(x, weight) is enabled
    # Only BF16 tensors on CUDA take the kernel.
    assert not use_deterministic_linear(x.float(), weight)
    assert not use_deterministic_linear(x, weight.float())
    assert not use_deterministic_linear(x.cpu(), weight.cpu())
    layer = SimpleNamespace(
        weight=weight,
        tp_size=1,
        use_custom_cublas_mm=False,
        use_cute_dsl_bf16_gemm=False,
        mapping=None,
    )
    calls = []

    def recording(*args, **kwargs):
        calls.append(args)
        return deterministic_linear(*args, **kwargs)

    monkeypatch.setattr(linear_module, "deterministic_linear", recording)
    actual = UnquantizedLinearMethod().apply(layer, x, None)
    assert len(calls) == int(enabled)
    if enabled:
        assert torch.equal(
            actual.view(torch.int16), deterministic_linear(x, weight).view(torch.int16)
        )


def test_switches_are_read_once_per_process(monkeypatch):
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.delenv("FORCE_LINEAR_KERNEL_DETERMINISTIC", raising=False)
    deterministic_linear_enabled.cache_clear()
    assert not deterministic_linear_enabled()
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert not deterministic_linear_enabled()
    deterministic_linear_enabled.cache_clear()
    assert deterministic_linear_enabled()


@pytest.mark.parametrize("sm_version", [90, 103, 107, 120])
def test_switches_have_no_effect_off_sm100(monkeypatch, sm_version):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("FORCE_LINEAR_KERNEL_DETERMINISTIC", "1")
    monkeypatch.setattr(deterministic_linear_module, "get_sm_version", lambda: sm_version)
    deterministic_linear_enabled.cache_clear()
    assert not deterministic_linear_enabled()


def test_linear_kernel_checks_its_arguments():
    x = torch.zeros(3, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(2, 128, device="cuda", dtype=torch.bfloat16)
    # A bias view with a stride is read element by element, not as raw storage.
    bias = torch.arange(4, device="cuda", dtype=torch.bfloat16)[::2]
    assert deterministic_linear(x, weight, bias).float().tolist() == [[0.0, 2.0]] * 3
    for bad_weight in (weight.new_zeros(2, 129), weight.new_zeros(2, 127), weight.new_zeros(128)):
        with pytest.raises(ValueError, match="input features"):
            deterministic_linear(x, bad_weight)
    with pytest.raises(ValueError, match="output features"):
        deterministic_linear(x, weight, weight.new_zeros(3))


def test_a_switch_change_after_the_first_read_is_reported(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr(deterministic_linear_module.logger, "warning", warnings.append)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.delenv("FORCE_LINEAR_KERNEL_DETERMINISTIC", raising=False)
    deterministic_linear_enabled.cache_clear()
    # Nothing has read the switches yet, so there is no earlier value to keep.
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    warn_if_deterministic_linear_switch_changed()
    assert not warnings
    assert deterministic_linear_enabled()
    warn_if_deterministic_linear_switch_changed()
    assert not warnings
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    warn_if_deterministic_linear_switch_changed()
    assert len(warnings) == 1 and "keep the earlier setting (True)" in warnings[0]
    assert deterministic_linear_enabled()


@pytest.mark.parametrize("output_dtype", [None, torch.float32], ids=["bf16", "fp32"])
@torch.inference_mode()
def test_context_logits_warmup_loads_every_triton_row_tile(monkeypatch, output_dtype) -> None:
    """The warmup launches each row tile of the Triton kernel into the workspace
    dtype, so a GEMM that DeepGEMM does not take loads no kernel variant while
    ``project`` serves."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    launches = []
    launch_triton = deterministic_linear_module._launch_triton

    def recording(x, weight, bias, output):
        launches.append((x.shape[0], output.dtype))
        launch_triton(x, weight, bias, output)

    monkeypatch.setattr(deterministic_linear_module, "_launch_triton", recording)
    head = LMHead(512, 256, dtype=torch.bfloat16, output_dtype=output_dtype).cuda()
    head.weight.zero_()
    workspace = ContextLogitsWorkspace(head)
    warmed = {deterministic_linear_module._row_tile(rows) for rows, _ in launches}
    assert {dtype for _, dtype in launches} == {workspace.dtype}
    served = (1, 15, 16, 31, 32, 33, 255, 256, 257, 1024)
    assert {deterministic_linear_module._row_tile(rows) for rows in served} == warmed
    assert len(row_counts_per_tile()) == len(warmed) == 3


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("bias_enabled", [False, True])
@pytest.mark.parametrize("k, n", [(4096, 4096), (2048, 128), (4096, 1024), (1024, 4096)])
@torch.inference_mode()
def test_deep_gemm_and_triton_kernels_agree(
    k: int, n: int, bias_enabled: bool, output_dtype
) -> None:
    """DeepGEMM takes these GEMMs and gives the bits of the Triton kernel, so a
    GEMM may run either kernel at any token count."""
    if deterministic_linear_module._deep_gemm() is None:
        pytest.skip("this build has no DeepGEMM BF16 GEMM")
    torch.manual_seed(n + k)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if bias_enabled else None
    x = torch.randn(1100, k, device="cuda", dtype=torch.bfloat16)
    for m in (1, 15, 16, 17, 64, 65, 129, 256, 257, 513, 1100):
        triton_output = torch.empty(m, n, device="cuda", dtype=output_dtype)
        deterministic_linear_module._launch_triton(x[:m], weight, bias, triton_output)
        deep_gemm_output = torch.empty(m, n, device="cuda", dtype=output_dtype)
        assert deterministic_linear_module._launch_deep_gemm(x[:m], weight, bias, deep_gemm_output)
        torch.testing.assert_close(deep_gemm_output, triton_output, rtol=0, atol=0)


@torch.inference_mode()
def test_a_gemm_deep_gemm_refuses_stays_on_the_triton_kernel(monkeypatch) -> None:
    """A refusal is remembered for the weight shape and output dtype, and the
    Triton kernel computes that GEMM from then on."""
    calls = []

    def refusing(a, b, d, **kwargs):
        calls.append(a.shape[0])
        raise RuntimeError("Assertion error (gemm.hpp): unsupported shape")

    monkeypatch.setattr(
        deterministic_linear_module,
        "_deep_gemm",
        lambda: SimpleNamespace(
            use_deterministic_algorithms=lambda enabled: None, bf16_gemm_nt=refusing
        ),
    )
    monkeypatch.setattr(deterministic_linear_module, "_DEEP_GEMM_REFUSED", set())
    torch.manual_seed(3)
    weight = torch.randn(96, 512, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(40, 512, device="cuda", dtype=torch.bfloat16)
    expected = torch.empty(40, 96, device="cuda", dtype=torch.bfloat16)
    deterministic_linear_module._launch_triton(x, weight, None, expected)
    torch.testing.assert_close(deterministic_linear(x, weight), expected, rtol=0, atol=0)
    torch.testing.assert_close(deterministic_linear(x[:7], weight), expected[:7], rtol=0, atol=0)
    assert calls == [40]
    assert deterministic_linear_module._DEEP_GEMM_REFUSED == {(512, 96, torch.bfloat16)}


@torch.inference_mode()
def test_context_logits_kernel_failure_is_voted_before_it_is_raised(monkeypatch) -> None:
    """A launch failure that is not an OOM still reaches the vote, so the other
    TP ranks do not wait for this one in the next gather."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    head = LMHead(512, 256, dtype=torch.bfloat16).cuda()
    head.weight.zero_()
    workspace = ContextLogitsWorkspace(head)
    votes = []
    min_capacity = workspace._min_capacity
    monkeypatch.setattr(
        workspace,
        "_min_capacity",
        lambda capacity: votes.append(capacity) or min_capacity(capacity),
    )

    def failing(*args, **kwargs):
        raise RuntimeError("Triton Error [CUDA]: out of memory")

    monkeypatch.setattr(context_logits_module, "deterministic_linear", failing)
    hidden = torch.zeros(8, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Triton Error"):
        workspace.project(head, hidden, workspace.resident)
    assert votes == [0]


def test_context_logits_warmup_kernel_load_failure_is_voted_before_it_is_raised(
    monkeypatch,
) -> None:
    """A kernel load that fails while the workspace is built reaches the warmup
    vote before the constructor raises it."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    head = LMHead(512, 256, dtype=torch.bfloat16).cuda()
    votes = []
    min_capacity = ContextLogitsWorkspace._min_capacity

    def recording(self, capacity):
        votes.append(capacity)
        return min_capacity(self, capacity)

    def failing(*args, **kwargs):
        raise RuntimeError("Triton Error [CUDA]: out of memory")

    monkeypatch.setattr(ContextLogitsWorkspace, "_min_capacity", recording)
    monkeypatch.setattr(context_logits_module, "load_triton_kernels", failing)
    with pytest.raises(RuntimeError, match="Triton Error"):
        ContextLogitsWorkspace(head)
    assert votes == [0]


@torch.inference_mode()
def test_compiled_linear_is_one_opaque_op(monkeypatch) -> None:
    """Under torch.compile the launch is a single op, so the graph neither
    copies the output nor specializes on the row-tile thresholds."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(5)
    weight = torch.randn(96, 384, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(96, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(300, 384, device="cuda", dtype=torch.bfloat16)
    graphs = []

    def backend(graph_module, example_inputs):
        graphs.append([str(node.target) for node in graph_module.graph.nodes])
        return graph_module.forward

    def project(rows):
        return deterministic_linear(rows, weight, bias, output_dtype=torch.float32)

    compiled = torch.compile(project, backend=backend, dynamic=True)
    for rows in (8, 40, 300):
        torch.testing.assert_close(compiled(x[:rows]), project(x[:rows]), rtol=0, atol=0)
    assert len(graphs) == 1, graphs
    assert any("deterministic_linear" in target for target in graphs[0]), graphs[0]


@torch.inference_mode()
def test_gdn_fused_input_projection_token_count_invariance(monkeypatch) -> None:
    """The GDN mixer projects through one fused weight instead of its two
    Linears, and that GEMM takes the fixed-K kernel as well."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    config = Qwen3NextConfig(
        hidden_size=4096,
        intermediate_size=8192,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vocab_size=1024,
        torch_dtype=torch.bfloat16,
    )
    mixer = Qwen3NextGatedDeltaNet(
        ModelConfig(pretrained_config=config), aux_stream=torch.cuda.Stream(), layer_idx=0
    ).cuda()
    torch.manual_seed(3)
    for projection in (mixer.in_proj_qkvz, mixer.in_proj_ba):
        copy_weight(
            projection.weight, torch.randn_like(projection.weight, dtype=torch.float32) * 0.02
        )
    mixer.post_load_weights()
    assert mixer._in_proj_fused_weight is not None
    # With cuBLAS this 4096-wide projection changes rows for up to 16 tokens.
    x = torch.randn(640, 4096, device="cuda", dtype=torch.bfloat16)
    full = mixer._compute_tokenwise_inputs(x)[:4]
    single = [mixer._compute_tokenwise_inputs(x[row : row + 1])[:4] for row in range(64)]
    for index, expected in enumerate(full):
        actual = torch.cat([outputs[index] for outputs in single])
        torch.testing.assert_close(actual, expected[:64], rtol=0, atol=0)
    for rows in (2, 8, 16, 17, 100):
        for actual, expected in zip(mixer._compute_tokenwise_inputs(x[:rows])[:4], full):
            torch.testing.assert_close(actual, expected[:rows], rtol=0, atol=0)


@torch.inference_mode()
def test_gpt_oss_router_token_count_invariance(monkeypatch) -> None:
    """The small-batch router kernel yields to the gate's fixed-K kernel, so a
    row is the same on both sides of its token limit."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(7)
    gate = Linear(2880, 128, bias=True, dtype=torch.bfloat16).cuda()
    gate.weight.copy_(torch.randn_like(gate.weight) * 0.02)
    gate.bias.copy_(torch.randn_like(gate.bias) * 0.02)
    block = SimpleNamespace(gate=gate, layer_idx=0)
    limit = MIN_LATENCY_TINYGEMM_NUM_TOKENS
    x = torch.randn(limit + 1, 2880, device="cuda", dtype=torch.bfloat16)
    above = MLPBlock.compute_gate_output(block, x)
    below = MLPBlock.compute_gate_output(block, x[:limit])
    torch.testing.assert_close(below, above[:limit], rtol=0, atol=0)
    single = torch.cat([MLPBlock.compute_gate_output(block, x[row : row + 1]) for row in range(8)])
    torch.testing.assert_close(single, above[:8], rtol=0, atol=0)


@torch.inference_mode()
def test_deepseek_v3_fused_projection_token_count_invariance(monkeypatch) -> None:
    """The 1-16 token fused projection yields to Linear's fixed-K kernel."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(9)
    projection = DeepseekV3Linear(7168, 2112, bias=False, dtype=torch.bfloat16).cuda()
    projection.weight.copy_(torch.randn_like(projection.weight) * 0.02)
    x = torch.randn(17, 7168, device="cuda", dtype=torch.bfloat16)
    above = projection(x)
    torch.testing.assert_close(projection(x[:16]), above[:16], rtol=0, atol=0)
    single = torch.cat([projection(x[row : row + 1]) for row in range(17)])
    torch.testing.assert_close(single, above, rtol=0, atol=0)
