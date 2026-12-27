# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Registration contract of fast_custom_op and of the trtllm ops registered through it."""

import itertools
import operator
import os
import subprocess
import sys
from collections.abc import Callable

import pytest
import torch
import torch.fx
from torch._dynamo.backends.common import aot_autograd
from torch._higher_order_ops.auto_functionalize import auto_functionalized, auto_functionalized_v2
from torch._library.simple_registry import singleton as simple_registry
from torch._subclasses.fake_tensor import FakeTensorMode

import tensorrt_llm  # noqa: F401

# Ops registered outside the custom_ops package, which does not import these modules.
import tensorrt_llm._torch.attention.backends.sparse.dsa.custom_ops  # noqa: F401
import tensorrt_llm._torch.attention.mla  # noqa: F401
import tensorrt_llm._torch.modules.mamba.layernorm_gated  # noqa: F401
import tensorrt_llm._torch.modules.qwen4_exp.hyper_connection_kernels  # noqa: F401
import tensorrt_llm._torch.modules.situ  # noqa: F401
from tensorrt_llm._torch.compilation.recover_pass import recover_pass
from tensorrt_llm._torch.compilation.remove_copy_pass import remove_copy_for_mutates_args
from tensorrt_llm._torch.compilation.utils import inplace_info
from tensorrt_llm._torch.custom_ops import fast_custom_op as fast_custom_op_module
from tensorrt_llm._torch.custom_ops.fast_custom_op import FastCustomOp, fast_custom_op

pytestmark = pytest.mark.cpu_only

_NAMESPACE = "trtllm_fast_custom_op_test"
_op_ids = itertools.count()


def _qualname(stem: str) -> str:
    # Ops cannot be redefined, so every registration in this file gets a fresh name.
    return f"{_NAMESPACE}::{stem}_{next(_op_ids)}"


def _register_add_one(**kwargs: object) -> FastCustomOp:
    @fast_custom_op(_qualname("add_one"), **kwargs)
    def add_one(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    @add_one.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    return add_one


def test_device_agnostic_registration_runs_on_cpu() -> None:
    op = _register_add_one(device_types=None)
    torch.testing.assert_close(op(torch.zeros(3)), torch.ones(3))


@pytest.mark.parametrize("device_types", ["cuda", "CUDA", ("cuda", "cpu")])
def test_accepts_device_types_and_dispatch_keys(device_types: str | tuple[str, ...]) -> None:
    op = _register_add_one(device_types=device_types)
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op.qualname, "CUDA")
    if "cpu" in device_types:
        torch.testing.assert_close(op(torch.zeros(3)), torch.ones(3))


def test_default_registers_cuda_only() -> None:
    op = _register_add_one()
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op.qualname, "CUDA")
    assert not torch._C._dispatch_has_kernel_for_dispatch_key(op.qualname, "CPU")
    with pytest.raises(NotImplementedError):
        op(torch.zeros(3))


def test_schema_has_pt2_compliant_tag_and_the_given_tags() -> None:
    op = _register_add_one(device_types=None, tags=(torch.Tag.needs_fixed_stride_order,))
    tags = op._op.tags
    assert torch.Tag.pt2_compliant_tag in tags
    assert torch.Tag.needs_fixed_stride_order in tags


def test_call_traces_to_the_default_overload() -> None:
    op = _register_add_one(device_types=None)
    targets = []

    def capture(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable:
        targets.extend(n.target for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(lambda x: op(x) * 2, backend=capture, fullgraph=True)
    torch.testing.assert_close(compiled(torch.zeros(3)), torch.full((3,), 2.0))
    assert op._op in targets
    assert isinstance(op._op, torch._ops.OpOverload)


def _register_mm_out(**kwargs: object) -> FastCustomOp:
    @fast_custom_op(_qualname("mm_out"), mutates_args=("out",), device_types=None, **kwargs)
    def mm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        torch.mm(a, b, out=out)

    @mm_out.register_fake
    def _(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        return None

    return mm_out


def test_body_runs_with_the_callers_grad_mode_by_default() -> None:
    op = _register_mm_out()
    a = torch.randn(2, 3, requires_grad=True)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="out="):
        op(a, torch.randn(3, 4), torch.empty(2, 4))


def test_disable_grad_runs_the_body_without_grad() -> None:
    op = _register_mm_out(disable_grad=True)
    a = torch.randn(2, 3, requires_grad=True)
    b = torch.randn(3, 4)
    out = torch.empty(2, 4)
    with torch.enable_grad():
        op(a, b, out)
    torch.testing.assert_close(out, (a @ b).detach())
    assert not out.requires_grad


def test_direct_eager_bypasses_dispatcher_in_eager_and_keeps_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode

    op = _register_add_one(device_types=None, direct_eager=True)

    # Plain eager runs the Python body without entering the C++ op handle.
    def fail_op(*args, **kwargs):
        raise AssertionError("plain eager call should bypass self._op")

    monkeypatch.setattr(op, "_op", fail_op)
    torch.testing.assert_close(op(torch.zeros(3)), torch.ones(3))
    monkeypatch.undo()

    # torch.compile still traces to the registered OpOverload.
    targets = []

    def capture(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable:
        targets.extend(n.target for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(lambda x: op(x) * 2, backend=capture, fullgraph=True)
    torch.testing.assert_close(compiled(torch.zeros(3)), torch.full((3,), 2.0))
    assert op._op in targets

    # torch.fx.symbolic_trace passes Proxy objects and must record the registered op.
    class SymbolicTraceMod(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return op(x) * 2

    traced = torch.fx.symbolic_trace(SymbolicTraceMod())
    traced_targets = [n.target for n in traced.graph.nodes if n.op == "call_function"]
    assert op._op in traced_targets

    # FakeTensorMode and standalone FakeTensors route through the dispatcher.
    with FakeTensorMode():
        fake_in = torch.empty(3)
        fake_out = op(fake_in)
        assert fake_out.shape == (3,)
    # Outside FakeTensorMode, passing a FakeTensor still goes through the dispatcher (and fails
    # via dispatcher/fake mismatch rather than executing the real body on a FakeTensor).
    dispatched: list[str] = []
    real_op = op._op
    monkeypatch.setattr(op, "_op", lambda *a, **kw: dispatched.append("fake") or fake_out)
    assert op(fake_in) is fake_out
    assert dispatched == ["fake"]
    monkeypatch.setattr(op, "_op", real_op)

    # Meta tensors route through the dispatcher (invoking the registered fake).
    meta_out = op(torch.empty(3, device="meta"))
    assert meta_out.device.type == "meta" and meta_out.shape == (3,)

    # TorchDispatchMode sees the op through the dispatcher.
    seen_dispatch = []

    class RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen_dispatch.append(func)
            return func(*args, **(kwargs or {}))

    with RecordDispatch():
        torch.testing.assert_close(op(torch.zeros(3)), torch.ones(3))
    assert op._op in seen_dispatch

    # TorchFunctionMode sees the op through the dispatcher.
    seen_fn = []

    class RecordFn(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            seen_fn.append(func)
            return func(*args, **(kwargs or {}))

    with RecordFn():
        torch.testing.assert_close(op(torch.zeros(3)), torch.ones(3))
    assert op._op in seen_fn

    # Device mismatch on a CUDA-only direct_eager op falls back to dispatcher NotImplementedError.
    cuda_op = _register_add_one(direct_eager=True)
    with pytest.raises(NotImplementedError):
        cuda_op(torch.zeros(3))


def test_direct_eager_honors_disable_grad_and_validate_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = _register_mm_out(disable_grad=True, direct_eager=True)
    a = torch.randn(2, 3, requires_grad=True)
    b = torch.randn(3, 4)
    out = torch.empty(2, 4)
    with torch.enable_grad():
        op(a, b, out)
    torch.testing.assert_close(out, (a @ b).detach())
    assert not out.requires_grad

    monkeypatch.setenv("TLLM_VALIDATE_CUSTOM_OPS", "1")
    qualname = _qualname("direct_eager_validate")

    @fast_custom_op(qualname, device_types=None, direct_eager=True)
    def returns_input(x: torch.Tensor) -> torch.Tensor:
        return x

    assert isinstance(returns_input, torch.library.CustomOpDef)
    with pytest.raises(RuntimeError, match="alias"):
        returns_input(torch.zeros(3))

    fp4_op = fast_custom_op_module._FAST_OPS.get("trtllm::cute_dsl_fp4_paged_mqa_logits")
    if fp4_op is not None:
        with FakeTensorMode(), pytest.raises(RuntimeError, match="emission buffers"):
            fp4_op(
                torch.empty((1, 1, 32, 64), dtype=torch.uint8),
                torch.empty((1, 1, 32), dtype=torch.int32),
                torch.empty((4, 64, 1, 68), dtype=torch.uint8),
                torch.empty((1, 32), dtype=torch.float32),
                torch.empty((1,), dtype=torch.int32),
                torch.empty((1, 4), dtype=torch.int32),
                torch.empty((5, 2), dtype=torch.int32),
                256,
                block_max32_out=torch.empty((1, 8), dtype=torch.float32),
            )

        from types import SimpleNamespace

        from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
        from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
            _omit_fp4_emission_buffers,
        )
        from tensorrt_llm._torch.utils import torch_compiling

        plain = torch.empty((1, 4), dtype=torch.uint8)
        assert not _omit_fp4_emission_buffers(plain)
        assert _omit_fp4_emission_buffers(torch.empty((1, 4), device="meta"))
        with FakeTensorMode():
            assert _omit_fp4_emission_buffers(torch.empty((1, 4), dtype=torch.uint8))
        with torch_compiling(True):
            assert _omit_fp4_emission_buffers(plain)
            dummy_csa2 = SimpleNamespace(n_heads=32)
            dummy_meta = SimpleNamespace(csa2_indexer_split_heads=32)
            assert not CSA2Indexer._block_select_applies(
                dummy_csa2, dummy_meta, 64, None, None, None, plain.device
            )


def test_validate_mode_restores_the_alias_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_VALIDATE_CUSTOM_OPS", "1")

    qualname = _qualname("returns_input")

    @fast_custom_op(qualname, device_types=None)
    def returns_input(x: torch.Tensor) -> torch.Tensor:
        return x

    assert isinstance(returns_input, torch.library.CustomOpDef)
    assert qualname not in fast_custom_op_module._FAST_OPS
    with pytest.raises(RuntimeError, match="alias"):
        returns_input(torch.zeros(3))


@pytest.mark.parametrize("device_types", [None, "CUDA", "cuda", ("CUDA", "CPU")])
def test_validate_mode_device_types_and_tags(
    monkeypatch: pytest.MonkeyPatch, device_types: str | tuple[str, ...] | None
) -> None:
    monkeypatch.setenv("TLLM_VALIDATE_CUSTOM_OPS", "1")
    op = _register_add_one(device_types=device_types, tags=(torch.Tag.needs_fixed_stride_order,))
    assert isinstance(op, torch.library.CustomOpDef)
    overload = op._opoverload
    assert torch.Tag.pt2_compliant_tag in overload.tags
    assert torch.Tag.needs_fixed_stride_order in overload.tags
    if device_types is None or "CPU" in device_types:
        torch.testing.assert_close(op(torch.zeros(3)), torch.ones(3))


def test_validate_mode_imports_the_custom_ops() -> None:
    env = dict(os.environ, TLLM_VALIDATE_CUSTOM_OPS="1")
    subprocess.run(
        [sys.executable, "-c", "import tensorrt_llm._torch.custom_ops"],
        env=env,
        check=True,
        timeout=600,
    )


# Fast ops whose modules import on any machine. Listed so that an import guard turning off
# cannot empty the registry without this file noticing.
_EXPECTED_FAST_OPS = {
    "trtllm::bmm_out",
    "trtllm::fused_moe",
    "trtllm::fp8_rowwise_gemm",
    "trtllm::fp8_swap_ab_gemm",
    "trtllm::finegrained_mixed_dtype_gemm",
    "trtllm::weight_only_quant_gemm",
    "trtllm::w4a8_mxfp4_fp8_gemm",
    "trtllm::silu_and_mul",
    "trtllm::nvfp4_gemm",
    "trtllm::nvfp4_sfc_finalize",
    "trtllm::fp4_block_scale_moe_runner",
    "trtllm::fp8_block_scale_moe_runner",
    "trtllm::mxe4m3_mxe2m1_block_scale_moe_runner",
    "trtllm::create_mla_outputs",
    "trtllm::mla_custom_op_inplace",
    "trtllm::mla_dsa_proj",
    "trtllm::mla_dsa_attn_inplace",
    "trtllm::rms_norm_gated_token_major",
    "trtllm::situ_and_mul",
    "trtllm::qwen4_exp_hc_silu",
    "trtllm::qwen4_exp_hc_gate_mix",
    "trtllm::qwen4_exp_hc_combine_norm",
}


def test_expected_trtllm_fast_ops_are_registered() -> None:
    missing = _EXPECTED_FAST_OPS - fast_custom_op_module._FAST_OPS.keys()
    assert not missing, f"Not registered through fast_custom_op: {sorted(missing)}"


_TRTLLM_FAST_OPS = sorted(
    name for name in fast_custom_op_module._FAST_OPS if name.startswith("trtllm::")
)


@pytest.mark.parametrize("qualname", _TRTLLM_FAST_OPS)
def test_trtllm_fast_op_registration(qualname: str) -> None:
    op = fast_custom_op_module._FAST_OPS[qualname]
    # An op without a fake that is registered for every device would run its real body on
    # fake tensors during tracing instead of failing.
    assert simple_registry.find(qualname).fake_impl.kernel is not None, f"{qualname} has no fake"
    assert torch.Tag.pt2_compliant_tag in op._op.tags
    assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Autograd")


@pytest.mark.skipif(
    not hasattr(torch.ops.trtllm, "flashinfer_fused_add_rmsnorm"), reason="needs flashinfer"
)
@pytest.mark.parametrize("overload", [False, True], ids=["packet", "default"])
def test_recover_pass_splits_fused_add_rmsnorm(overload: bool) -> None:
    fused = torch.ops.trtllm.flashinfer_fused_add_rmsnorm
    graph = torch.fx.Graph()
    x, residual, weight = (graph.placeholder(name) for name in ("x", "residual", "weight"))
    graph.call_function(fused.default if overload else fused, (x, residual, weight, 1e-6))
    graph.output((x, residual))
    gm = recover_pass(torch.fx.GraphModule(torch.nn.Module(), graph))
    calls = [n for n in gm.graph.nodes if n.op == "call_function"]
    assert [n.target for n in calls] == [operator.add, torch.ops.trtllm.flashinfer_rmsnorm.default]
    add_node, norm_node = calls
    assert add_node.args == (x, residual)
    assert norm_node.args == (add_node, weight, 1e-6)
    (output,) = (n for n in gm.graph.nodes if n.op == "output")
    assert output.args == ((norm_node, add_node),)


# Ops that write a caller-supplied output buffer and return a placeholder instead of it.
_OUTPUT_BUFFER_OPS = {
    "fused_moe": "out_tensor",
    "fp4_block_scale_moe_runner": "output",
    "fp8_block_scale_moe_runner": "output",
    "mxe4m3_mxe2m1_block_scale_moe_runner": "output",
}
# The ones whose schema declares the write. torch.compile cannot functionalize a
# mutating op that returns a tensor list, which rules out the other two.
_DECLARED_OUTPUT_BUFFER_OPS = ("fp8_block_scale_moe_runner", "mxe4m3_mxe2m1_block_scale_moe_runner")


def _output_buffer_op(name: str) -> torch._ops.OpOverload:
    if not hasattr(torch.ops.trtllm, name):
        pytest.skip(f"trtllm::{name} is not built")
    return getattr(torch.ops.trtllm, name).default


def _schema_args(op: torch._ops.OpOverload, **overrides: object) -> dict[str, object]:
    """Placeholder values for an op's arguments that have no default."""
    args = dict(overrides)
    for arg in op._schema.arguments:
        if arg.name in args or arg.has_default_value():
            continue
        kind = str(arg.type)
        if kind.startswith("Optional[") or kind.endswith("?"):
            args[arg.name] = None
        elif kind == "Tensor":
            args[arg.name] = torch.empty(1)
        elif kind.startswith("List[") or kind.endswith("[]"):
            args[arg.name] = []
        elif kind == "ScalarType":
            args[arg.name] = torch.bfloat16
        else:
            args[arg.name] = {"int": 1, "SymInt": 1, "float": 1.0, "bool": False, "str": "0"}[kind]
    return args


@pytest.mark.parametrize("name", sorted(_OUTPUT_BUFFER_OPS))
def test_fake_returns_a_placeholder_when_given_the_output_buffer(name: str) -> None:
    op = _output_buffer_op(name)
    hidden_arg = "input" if name == "fused_moe" else "hidden_states"
    extra = {"do_finalize": True} if name == "fp4_block_scale_moe_runner" else {}
    with FakeTensorMode():
        buffer = torch.empty(4, 8, dtype=torch.bfloat16)
        hidden_states = torch.empty(4, 8, dtype=torch.bfloat16)
        args = _schema_args(
            op, **{_OUTPUT_BUFFER_OPS[name]: buffer, hidden_arg: hidden_states}, **extra
        )
        result = op(**args)
    for tensor in result if isinstance(result, list) else [result]:
        assert tensor.numel() == 0


@pytest.mark.parametrize("name", _DECLARED_OUTPUT_BUFFER_OPS)
def test_output_buffer_is_declared_mutated(name: str) -> None:
    op = _output_buffer_op(name)
    buffer_arg = _OUTPUT_BUFFER_OPS[name]
    (schema_arg,) = (arg for arg in op._schema.arguments if arg.name == buffer_arg)
    assert schema_arg.alias_info is not None and schema_arg.alias_info.is_write
    assert inplace_info()[op] == {1: buffer_arg}


def test_fp8_block_scale_moe_runner_fake_has_the_hidden_size() -> None:
    op = _output_buffer_op("fp8_block_scale_moe_runner")
    with FakeTensorMode():
        hidden_states = torch.empty(4, 256, dtype=torch.float8_e4m3fn)
        out = op(**_schema_args(op, hidden_states=hidden_states))
    assert out.shape == (4, 256)


@pytest.mark.parametrize("name", _DECLARED_OUTPUT_BUFFER_OPS)
def test_compiled_call_keeps_the_write_to_the_output_buffer(name: str) -> None:
    op = _output_buffer_op(name)
    graphs = []

    def capture(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable:
        graphs.append(gm)
        raise RuntimeError("graph captured")

    args = _schema_args(op, output=None)

    def run(hidden_states: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        op(**{**args, "hidden_states": hidden_states, "output": output})
        return output

    torch._dynamo.reset()
    compiled = torch.compile(run, backend=aot_autograd(fw_compiler=capture), fullgraph=True)
    with torch.no_grad(), pytest.raises(Exception, match="graph captured"):
        compiled(torch.zeros(4, 8, dtype=torch.bfloat16), torch.empty(4, 8, dtype=torch.bfloat16))
    (gm,) = graphs
    functionalized = [
        n
        for n in gm.graph.nodes
        if n.target in (auto_functionalized, auto_functionalized_v2) and n.args[0] is op
    ]
    assert len(functionalized) == 1

    remove_copy_for_mutates_args(gm.graph)
    (call,) = (n for n in gm.graph.nodes if n.target is op)
    assert call.kwargs["output"].op == "placeholder"
    assert not any(
        n.target in (auto_functionalized, auto_functionalized_v2) for n in gm.graph.nodes
    )


@pytest.mark.skipif(
    not hasattr(torch.ops.trtllm, "flashinfer_apply_rope_with_cos_sin_cache_inplace"),
    reason="needs flashinfer",
)
def test_flashinfer_rope_fast_custom_op() -> None:
    qualname = "trtllm::flashinfer_apply_rope_with_cos_sin_cache_inplace"
    assert qualname in fast_custom_op_module._FAST_OPS
    assert simple_registry.find(qualname).fake_impl.kernel is not None
    assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Autograd")
    op = torch.ops.trtllm.flashinfer_apply_rope_with_cos_sin_cache_inplace.default
    assert inplace_info()[op] == {1: "query", 2: "key"}
    with FakeTensorMode():
        positions = torch.zeros(4, dtype=torch.int32)
        query = torch.empty(4, 128, dtype=torch.bfloat16)
        key = torch.empty(4, 64, dtype=torch.bfloat16)
        cos_sin = torch.empty(16, 64, dtype=torch.float32)
        assert op(positions, query, key, 64, cos_sin, True) is None


_CUTE_DSL_HOT_FAST_OPS = (
    "trtllm::cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell",
    "trtllm::cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell",
    "trtllm::cute_dsl_bf16_bmm_fp8out_blackwell",
)


def test_cute_dsl_nvfp4_and_bmm_fast_custom_ops() -> None:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("needs nvidia-cutlass-dsl")
    import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops  # noqa: F401

    for qualname in _CUTE_DSL_HOT_FAST_OPS:
        assert qualname in fast_custom_op_module._FAST_OPS, f"{qualname} not in _FAST_OPS"
        assert simple_registry.find(qualname).fake_impl.kernel is not None
        assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Autograd")

    inplace_map = inplace_info()
    bmm_op = torch.ops.trtllm.cute_dsl_bf16_bmm_fp8out_blackwell.default
    fc2_inplace_op = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell.default
    assert fc2_inplace_op in inplace_map
    assert bmm_op not in inplace_map

    # MLA absorption passes a transposed column slice as `output`; keeping bmm_op out of
    # inplace_info() ensures remove_copy_for_mutates_args preserves the view under v2.
    graphs = []

    def capture(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable:
        graphs.append(gm)
        raise RuntimeError("graph captured")

    def run_bmm_view(a: torch.Tensor, b: torch.Tensor, full: torch.Tensor) -> torch.Tensor:
        view = full[:, :, :4].transpose(0, 1)
        bmm_op(a, b, view)
        return full

    torch._dynamo.reset()
    with torch._inductor.config.patch({"enable_auto_functionalized_v2": True}):
        compiled = torch.compile(
            run_bmm_view, backend=aot_autograd(fw_compiler=capture), fullgraph=True
        )
        with torch.no_grad(), pytest.raises(Exception, match="graph captured"):
            compiled(
                torch.zeros(2, 3, 8, dtype=torch.bfloat16),
                torch.zeros(2, 4, 8, dtype=torch.bfloat16),
                torch.empty(3, 2, 6, dtype=torch.float8_e4m3fn),
            )
    (gm,) = graphs
    remove_copy_for_mutates_args(gm.graph)
    (func_call,) = (
        n for n in gm.graph.nodes if n.target is auto_functionalized_v2 and n.args[0] is bmm_op
    )
    assert tuple(func_call.kwargs["_output_size"]) == (2, 3, 4)
    assert tuple(func_call.kwargs["_output_stride"]) == (6, 12, 1)
