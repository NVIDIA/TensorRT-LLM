# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and repository-contract tests for the 7-stage CBTS Native implementation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.coverage.collection.compiled_ops import (
    ANY_BACKEND,
    COMPILED_OPS_CASE_SUFFIX,
    UNREADABLE_GRAPH,
    check_compile_contract,
    compiled_ops_case,
    compiled_ops_test,
    fix_compile_contract,
    graph_ops,
)
from cbts.coverage.selection.native_boxes import (
    BindingModule,
    BoundClass,
    CMakeDirectory,
    Fallbacks,
    Generated,
    Macro,
    TemplateSite,
    ToolFile,
)
from cbts.coverage.selection.native_modeling_v2 import (
    Mv2Owner,
    identifier,
    loader_namespace,
    native_owner,
)
from cbts.coverage.selection.python_change_analysis import (
    deferred_lines,
    import_time_qualnames,
    local_call_graph,
    qualname_source,
)
from cbts.coverage.selection.python_receivers import Module

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_pre1_boxes_and_modeling_v2_owners() -> None:
    fb = Fallbacks()
    fb.add(Macro("ENABLE_BF16"), "expanded in kernel")
    fb.add(Macro("ENABLE_BF16"), "expanded in kernel")
    fb.add(ToolFile("tests/unittest/helper.py"), "imported by test")
    assert fb.lines() == [
        "macro:ENABLE_BF16: expanded in kernel",
        "tool_code:tests/unittest/helper.py: imported by test",
    ]
    assert BoundClass("KVCacheManager").key() == "bound_class:KVCacheManager"
    assert BindingModule("cpp/b.cpp").key() == "binding_module:cpp/b.cpp"
    assert CMakeDirectory("cpp/kernels").key() == "cmake_directory:cpp/kernels"
    assert (
        TemplateSite("cutlass::Gemm", "cpp/a.cu", 10).key()
        == "template_site:cutlass::Gemm@cpp/a.cu:10"
    )
    assert Generated("gen.py").key() == "generated:gen.py"

    owner = native_owner("tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/target_a/csrc/op.cu")
    assert owner == Mv2Owner("deepseek_v3", "target_a")
    assert owner.torch_namespace == "mv2_deepseek_v3_target_a"
    assert identifier("a__b-c") == "a_b_c"
    assert (
        loader_namespace(
            "load_target_ops",
            "tensorrt_llm._torch.modeling_v2.models.deepseek_v3.target_a.ops",
        )
        == "mv2_deepseek_v3_target_a"
    )

    case = compiled_ops_case("A10-PyTorch/test_x.py::test_a")
    assert case.endswith(COMPILED_OPS_CASE_SUFFIX)
    assert compiled_ops_test(case) == "A10-PyTorch/test_x.py::test_a"


def test_pre1_compile_backend_contract_guard_and_graph_ops(tmp_path: Path) -> None:
    contract_err = check_compile_contract(_REPO_ROOT)
    assert contract_err is None, contract_err

    # Closed-loop guard test: simulate a PyTorch Dynamo handoff change, verify alert, then auto-fix.
    class _FakeOutputGraph:
        def call_user_compiler_v2(self, ctx: object, gm: object) -> object:
            return gm

    fake_mod = SimpleNamespace(OutputGraph=_FakeOutputGraph)
    drift_err = check_compile_contract(_REPO_ROOT, handoff_module=fake_mod)
    assert drift_err is not None
    assert "python3 -m cbts.coverage.collection.compiled_ops --fix" in drift_err

    src_file = (
        _REPO_ROOT / "jenkins/scripts/cbts/cbts/coverage/collection/compiled_ops.py"
    ).read_text(encoding="utf-8")
    target = tmp_path / "compiled_ops.py"
    target.write_text(src_file, encoding="utf-8")
    # Disagreement between Backend.__call__ (idx 1 in _REPO_ROOT) and handoff (idx 2) is rejected by --fix
    with pytest.raises(ValueError):
        fix_compile_contract(_REPO_ROOT, target_file=target, handoff_module=fake_mod)
    # When Backend.__call__ agrees (or is absent), --fix updates GRAPH_ARGUMENT = 2
    assert fix_compile_contract(tmp_path, target_file=target, handoff_module=fake_mod)
    fixed_text = target.read_text(encoding="utf-8")
    assert '"OutputGraph.call_user_compiler_v2"' in fixed_text
    assert "GRAPH_ARGUMENT = 2" in fixed_text
    assert (
        check_compile_contract(
            tmp_path,
            handoff_module=fake_mod,
            current_handoff=("torch._dynamo.output_graph", "OutputGraph.call_user_compiler_v2"),
            current_arg=2,
        )
        is None
    )

    node = SimpleNamespace(
        op="call_function",
        target=SimpleNamespace(
            __name__="attn_res_fwd",
            _schema=SimpleNamespace(name="trtllm::attn_res_fwd"),
        ),
        args=(),
        kwargs={},
    )
    gm = SimpleNamespace(graph=SimpleNamespace(nodes=[node]))
    ops = graph_ops(gm)
    assert ops == {"trtllm::attn_res_fwd"}
    assert ANY_BACKEND == "<any backend>"
    assert UNREADABLE_GRAPH == "<unreadable graph>"
    with pytest.raises(TypeError):
        graph_ops(object())


def test_pre1_module_bindings_and_python_analysis_helpers() -> None:
    src = (
        "def helper():\n"
        "    return 1\n"
        "X = helper()\n"
        "def outer():\n"
        "    ns = 'trtllm'\n"
        "    def inner(x=ns):\n"
        "        ns = 'shadowed'\n"
        "        cb = lambda y: y + 1\n"
        "        return x, cb\n"
        "    return helper()\n"
    )
    mod = Module.parse("pkg/mod.py", src)
    assert mod is not None
    inner_fn = mod.tree.body[2].body[1]
    default_node = inner_fn.args.defaults[0]
    assert mod.expression_text(default_node) == "trtllm"

    imp_quals = import_time_qualnames(src)
    assert "<module>" in imp_quals and "helper" in imp_quals and "outer" not in imp_quals

    deferred = deferred_lines(src)
    assert 8 in deferred and deferred[8][0] == "lambda"

    lcg = local_call_graph(src)
    assert lcg is not None
    callers, _ = lcg
    assert "outer" in callers.get("helper", set())
    assert qualname_source(src, "helper") == "def helper():\n    return 1"
