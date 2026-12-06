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

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command import dryrun
from cbts.command.coverage.selection import artifact
from cbts.command.native_common import native_impact_lines, native_inputs
from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database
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
from cbts.coverage.selection.native_bridge import PythonBridge, _hole_matches
from cbts.coverage.selection.native_build import BuildRecords, record_name
from cbts.coverage.selection.native_build_writer import BuildTreeError, build_record
from cbts.coverage.selection.native_change_analysis import (
    NANOBIND,
    NANOBIND_SUBMODULE_DIRS,
    SEED_FUNCTION,
    SEED_MACRO,
    SEED_MEMBER,
    TORCH_CLASS,
    TORCH_OP,
    BindingEntry,
    NativeChangeFacts,
    Seed,
    check_nanobind_submodules,
    classify_native_path,
    decompose_native_diff,
    fix_nanobind_submodules,
    is_native_path,
    parse_cpp,
    parse_expansion,
)
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_cmake import CMakeBuild
from cbts.coverage.selection.native_cmake_change import cmake_box, cmake_change
from cbts.coverage.selection.native_dead_code import exported_patterns
from cbts.coverage.selection.native_generators import written_includes
from cbts.coverage.selection.native_jit import check_jit_contract, fix_jit_contract
from cbts.coverage.selection.native_macros import expand, parse_macros
from cbts.coverage.selection.native_modeling_v2 import (
    Mv2Owner,
    identifier,
    loader_namespace,
    native_owner,
)
from cbts.coverage.selection.native_paste import paste_macros
from cbts.coverage.selection.native_prebuilt import load as load_prebuilt
from cbts.coverage.selection.native_prebuilt_writer import add_third_party, build_manifest
from cbts.coverage.selection.native_reference_index import NativeReferenceIndex
from cbts.coverage.selection.native_scopes import EXTERNAL_NAMESPACES
from cbts.coverage.selection.native_selection import UNCHANGED_SINCE_DB
from cbts.coverage.selection.python_change_analysis import (
    deferred_lines,
    import_time_qualnames,
    local_call_graph,
    qualname_source,
)
from cbts.coverage.selection.python_receivers import HOLE, Module, ReceiverIndex
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB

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


def test_step1_parse_cpp_and_decompose_diff(tmp_path: Path) -> None:
    assert is_native_path("cpp/tensorrt_llm/kernels/foo.cu")
    assert classify_native_path("cpp/tests/unit_tests/fooTest.cpp").kind == "test_only"
    assert classify_native_path("cpp/kernels/fmha_v2/setup.py").kind == "jit_source"
    assert "torch_ext" not in EXTERNAL_NAMESPACES

    # Guard: modeling_v2.cmake identifier normalization matches native_modeling_v2.identifier
    mv2_cmake = (_REPO_ROOT / "cpp/cmake/modules/modeling_v2.cmake").read_text(encoding="utf-8")
    assert "_modeling_v2_ident" in mv2_cmake

    pre = (
        "TRTLLM_NAMESPACE_BEGIN\n"
        "namespace kernels {\n"
        "static_assert(\n"
        "    1 == 1,\n"
        '    "old message");\n'
        "template <int N>\n"
        "__global__ __launch_bounds__(256, 2) void myKernel(float* x) {\n"
        "    x[0] = 1.0f;\n"
        "}\n"
        "}\n"
        "TRTLLM_NAMESPACE_END\n"
    )
    post = pre.replace('"old message"', '"new message"').replace(
        "x[0] = 1.0f;", "__syncwarp();\n    x[0] = 1.0f;"
    )
    diff = (
        "@@ -3,7 +3,8 @@\n"
        " static_assert(\n"
        "     1 == 1,\n"
        '-    "old message");\n'
        '+    "new message");\n'
        " template <int N>\n"
        " __global__ __launch_bounds__(256, 2) void myKernel(float* x) {\n"
        "+    __syncwarp();\n"
        "     x[0] = 1.0f;\n"
        " }\n"
    )
    facts = decompose_native_diff("cpp/tensorrt_llm/kernels/foo.cu", post, diff)
    assert not facts.limitation
    assert [s.name for s in facts.seeds] == ["myKernel"]
    assert facts.seeds[0].namespace == "tensorrt_llm::kernels"

    thop_nb = parse_cpp(
        'void initBindings(nb::module_& m) { m.def("helper_op", &helperOp); }\n',
        path="cpp/tensorrt_llm/nanobind/thop/bindings.cpp",
    )
    assert [e.key() for stmt in thop_nb.statements for e in stmt.entries()] == [
        "nanobind:thop.helper_op"
    ]

    # Guard & closed-loop auto-fix test for nanobind submodule directories
    nb_err = check_nanobind_submodules(_REPO_ROOT)
    assert nb_err is None, nb_err
    stale_map = {k: v for k, v in NANOBIND_SUBMODULE_DIRS.items() if k != "thop"}
    nb_drift = check_nanobind_submodules(_REPO_ROOT, current_map=stale_map)
    assert nb_drift is not None
    assert "python3 -m cbts.coverage.selection.native_change_analysis --fix" in nb_drift
    nca_src = (
        _REPO_ROOT / "jenkins/scripts/cbts/cbts/coverage/selection/native_change_analysis.py"
    ).read_text(encoding="utf-8")
    nca_tmp = tmp_path / "native_change_analysis.py"
    nca_tmp.write_text(nca_src.replace('    "thop": "thop",\n', ""), encoding="utf-8")
    assert fix_nanobind_submodules(_REPO_ROOT, target_file=nca_tmp)
    assert '    "thop": "thop",\n' in nca_tmp.read_text(encoding="utf-8")


def test_step2_cmake_change_and_build_records(tmp_path: Path) -> None:
    assert record_name("x86_64") == "native_build_record_x86_64.json"
    rec_file = tmp_path / record_name("x86_64")
    rec_file.write_text(
        json.dumps(
            {
                "format": 2,
                "arch": "x86_64",
                "generated_files": {"cpp/gen.h": "int genFunc();\n"},
                "outside_names": ["cutlass"],
            }
        ),
        encoding="utf-8",
    )
    records = BuildRecords.load([rec_file])
    assert records.loaded
    assert records.generated_files["cpp/gen.h"] == "int genFunc();\n"
    assert records.spelled_outside("cutlass") is True
    assert records.spelled_outside("MyInternalClass") is False

    cmake_post = "# comment\nadd_library(my_target STATIC a.cpp b.cu)\n"
    noop_diff = "@@ -1,1 +1,2 @@\n+# comment\n add_library(my_target STATIC a.cpp b.cu)\n"
    assert cmake_change("cpp/sub/CMakeLists.txt", cmake_post, noop_diff).no_op

    cmake_post2 = "add_library(my_target STATIC a.cpp b.cu)\n"
    box_diff = "@@ -1,1 +1,1 @@\n-add_library(my_target STATIC a.cpp)\n+add_library(my_target STATIC a.cpp b.cu)\n"
    files = {
        "cpp/sub/CMakeLists.txt": cmake_post2,
        "cpp/sub/a.cpp": "void funcA() {}\n",
        "cpp/sub/b.cu": "void funcB() {}\n",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    co = NativeCheckout(tmp_path, read_source=files.get)
    box_res = cmake_box("cpp/sub/CMakeLists.txt", cmake_post2, box_diff, co.cmake_build)
    assert not box_res.declined
    assert box_res.box == CMakeDirectory("cpp/sub")
    assert box_res.sources == {"cpp/sub/a.cpp", "cpp/sub/b.cu"}
    fmha2_sys = next(s for s in co.jit_systems if s.name == "fmha_v2")
    assert [seed.name for seed in fmha2_sys.entry_seeds] == ["FusedMHARunnerV2"]

    # Guard: real checkout CMake build has zero unresolved linker version scripts
    real_co = NativeCheckout(_REPO_ROOT)
    assert real_co.cmake_build.unresolved_linker_scripts == set()
    assert (
        "cpp/tensorrt_llm/modeling_v2/common/familyLibrary.version"
        in real_co.cmake_build.linker_scripts
    )
    assert any(
        p.startswith("cpp/kernels/fmha_v2/") for p in set().union(*real_co._word_index.values())
    )
    ct_cf = real_co.parsed("cpp/tensorrt_llm/nanobind/batch_manager/cacheTransceiver.cpp")
    assert ct_cf is not None and "allgather" in ct_cf.class_members.get(
        ("nanobind", "bindings", "CacheTransceiverComm"), set()
    )

    # Guard & closed-loop auto-fix test for C++ runtime JIT compiler callers
    jit_err = check_jit_contract(_REPO_ROOT)
    assert jit_err is None, jit_err
    fake_files = {
        **files,
        "cpp/tensorrt_llm/kernels/new_jit/compiler.cpp": (
            "void compileNew() { nvrtcCreateProgram(nullptr, nullptr, nullptr, 0, nullptr, nullptr); }\n"
        ),
    }
    jit_drift = check_jit_contract(
        tmp_path,
        read_source=fake_files.get,
        tracked_files=fake_files.keys(),
    )
    assert jit_drift is not None
    assert "python3 -m cbts.coverage.selection.native_jit --fix" in jit_drift
    jit_src = (_REPO_ROOT / "jenkins/scripts/cbts/cbts/coverage/selection/native_jit.py").read_text(
        encoding="utf-8"
    )
    jit_tmp = tmp_path / "native_jit.py"
    jit_tmp.write_text(jit_src, encoding="utf-8")
    assert fix_jit_contract(
        tmp_path,
        target_file=jit_tmp,
        read_source=fake_files.get,
        tracked_files=fake_files.keys(),
    )
    assert '"cpp/tensorrt_llm/kernels/new_jit/compiler.cpp": "nvrtcCreateProgram"' in (
        jit_tmp.read_text(encoding="utf-8")
    )
    assert (
        check_jit_contract(
            tmp_path,
            read_source=fake_files.get,
            tracked_files=fake_files.keys(),
            pending_callers={"cpp/tensorrt_llm/kernels/new_jit/compiler.cpp": "nvrtcCreateProgram"},
        )
        is None
    )


def test_step2_and_step3_generator_visibility_and_third_party_namespace_member(
    tmp_path: Path,
) -> None:
    files = {
        "cpp/tensorrt_llm/kernels/CMakeLists.txt": (
            "execute_process(COMMAND python3 gen.py)\nadd_library(k STATIC local.cu tile.cpp)\n"
        ),
        "cpp/tensorrt_llm/kernels/gen.py": (
            'print("#include \\"tensorrt_llm/kernels/other.h\\"\\nint x = ENABLE_BF16;\\n")\n'
        ),
        "cpp/tensorrt_llm/kernels/other.h": "#pragma once\nint otherRun();\n",
        "cpp/tensorrt_llm/kernels/local.cu": (
            "#define ENABLE_BF16 1\nint runLocal() { return ENABLE_BF16; }\n"
        ),
        "cpp/tensorrt_llm/kernels/tile.h": (
            "#pragma once\nnamespace cutlass {\nstruct TileShape {\n    int step();\n};\n}\n"
        ),
        "cpp/tensorrt_llm/kernels/tile.cpp": (
            '#include "tensorrt_llm/kernels/tile.h"\n'
            "namespace cutlass {\nint TileShape::step() { return 1; }\n}\n"
        ),
        "cpp/tensorrt_llm/thop/demoOp.cpp": (
            '#include "tensorrt_llm/kernels/local.cu"\n'
            '#include "tensorrt_llm/kernels/tile.h"\n'
            "void demoOp() { cutlass::TileShape t; int v = runLocal() + t.step(); }\n"
            'TORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("demo", &demoOp); }\n'
        ),
        "cpp/tensorrt_llm/thop/otherOp.cpp": (
            '#include "tensorrt_llm/kernels/other.h"\n'
            "void otherOp() { otherRun(); }\n"
            'TORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("other", &otherOp); }\n'
        ),
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    co = NativeCheckout(tmp_path, read_source=files.get)
    idx = NativeReferenceIndex(co)

    macro_facts = NativeChangeFacts(
        path="cpp/tensorrt_llm/kernels/local.cu",
        seeds=[Seed("ENABLE_BF16", SEED_MACRO, "cpp/tensorrt_llm/kernels/local.cu")],
    )
    reach1 = idx.reach(macro_facts)
    assert not reach1.limitation
    assert [e.key() for e in reach1.entries] == ["torch_op:trtllm::demo"]
    assert [b.key() for b in reach1.fallbacks.ordered()] == ["macro:ENABLE_BF16"]

    member_facts = NativeChangeFacts(
        path="cpp/tensorrt_llm/kernels/tile.cpp",
        seeds=[
            Seed(
                "step",
                SEED_MEMBER,
                "cpp/tensorrt_llm/kernels/tile.cpp",
                class_name="TileShape",
                namespace="cutlass",
            )
        ],
    )
    reach2 = idx.reach(member_facts)
    assert not reach2.limitation
    assert [e.key() for e in reach2.entries] == ["torch_op:trtllm::demo"]


def test_step3_private_translation_unit_unknown_macro_boxes_instead_of_declining(
    tmp_path: Path,
) -> None:
    files = {
        "cpp/tensorrt_llm/nanobind/bindings.cpp": (
            "NB_MAKE_OPAQUE(MyVec);\n"
            "int useVec() { return 1; }\n"
            'NB_MODULE(bindings, m) { m.def("use_vec", &useVec); }\n'
        ),
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    co = NativeCheckout(tmp_path, read_source=files.get)
    idx = NativeReferenceIndex(co)
    diff = (
        "@@ -1,2 +1,2 @@\n"
        "-NB_MAKE_OPAQUE(OldVec);\n"
        "+NB_MAKE_OPAQUE(MyVec);\n"
        " int useVec() { return 1; }\n"
    )
    fc = idx.file_change_facts("cpp/tensorrt_llm/nanobind/bindings.cpp", diff)
    reach = idx.reach(fc.facts)
    assert not reach.limitation
    assert [e.key() for e in reach.entries] == ["nanobind:bindings.use_vec"]
    assert [b.key() for b in reach.fallbacks.ordered()] == ["macro:NB_MAKE_OPAQUE"]


def test_step3_linker_script_exported_patterns() -> None:
    script = "{ global:trtllm_*; local:*; };"
    assert exported_patterns(script) == ["trtllm_*"]


def test_step4_hole_pattern_matching_and_python_bridge(tmp_path: Path) -> None:
    assert _hole_matches(f"moe_{HOLE}_op", "moe_custom_op")
    assert not _hole_matches(f"moe_{HOLE}_op", "kda_decode")

    py_files = {
        "tensorrt_llm/_torch/modules/kda.py": (
            "import torch\ndef run_kda(x):\n    return torch.ops.trtllm.kda_decode(x)\n"
        ),
        "tensorrt_llm/_torch/compilation/utils.py": (
            "import torch\n"
            "def get_opt(name):\n"
            "    return getattr(torch.ops.trtllm, name)\n"
            "def build_table():\n"
            "    opts = {'other_op': 1}\n"
            "    for k, v in opts.items():\n"
            "        get_opt(k)\n"
            "    return {torch.ops.trtllm.kda_decode.default: 'meta'}\n"
        ),
        "tensorrt_llm/_torch/modules/runner.py": (
            "import torch\n"
            "class Other:\n"
            "    def run_moe(self):\n"
            "        return 0\n"
            "def call_other():\n"
            "    o = Other()\n"
            "    return o.run_moe()\n"
            "def call_target():\n"
            "    r = torch.classes.trtllm.MoERunner()\n"
            "    return r.run_moe()\n"
        ),
        "tests/unittest/_torch/test_kda.py": (
            "import torch\ndef test_kda():\n    torch.ops.trtllm.kda_decode(1)\n"
        ),
    }
    for rel, content in py_files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    r_idx = ReceiverIndex(py_files.get)
    mod = r_idx.module("tensorrt_llm/_torch/modules/runner.py")
    assert mod is not None

    bridge = PythonBridge(tmp_path, read_source=py_files.get)
    entry = BindingEntry(TORCH_OP, "trtllm", "", "kda_decode")
    res = bridge.resolve({entry})
    assert not res.limitation
    assert [(r.path, r.kind) for r in res.consumers] == [
        ("tensorrt_llm/_torch/compilation/utils.py", "registration"),
        ("tensorrt_llm/_torch/modules/kda.py", "call"),
    ]
    assert res.test_paths == {"tests/unittest/_torch/test_kda.py"}

    cls_entry = BindingEntry(TORCH_CLASS, "trtllm", "MoERunner", "run_moe")
    res_cls = bridge.resolve({cls_entry})
    assert not res_cls.limitation
    assert [(r.path, r.line) for r in res_cls.consumers] == [
        ("tensorrt_llm/_torch/modules/runner.py", 10)
    ]
    assert len(res_cls.excluded) == 1

    nb_cls = BindingEntry(NANOBIND, "bindings", "BasePeftCacheManager", "")
    nb_en = BindingEntry(NANOBIND, "bindings", "BasePeftCacheManager", "enabled")
    res_nb = bridge.resolve({nb_cls, nb_en})
    assert not res_nb.limitation
    assert [b.key() for b in res_nb.fallbacks.ordered()] == [
        "bound_class:bindings.BasePeftCacheManager"
    ]


def test_step5_selector_modes_borrowing_and_unchanged_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaf1 = tmp_path / "leaf1.sqlite"
    leaf2 = tmp_path / "leaf2.sqlite"
    db_path = tmp_path / "cbts_touchmap.sqlite"
    pad_touches = {("tensorrt_llm/pad.py", f"f{i}") for i in range(30)}
    write_leaf_database(
        leaf1,
        stage="A10-PyTorch-1",
        process_uid="p1",
        touches={
            "test_a.py::test_ok": {
                ("tensorrt_llm/mod.py", "used_fn"),
                ("tensorrt_llm/_torch/pyexecutor/py_executor.py", "PyExecutor.run"),
            }
            | pad_touches,
            "test_b.py::test_safe": {("tensorrt_llm/other.py", "other_fn")} | pad_touches,
        },
        outcomes={
            "test_a.py::test_ok": "passed",
            "test_b.py::test_safe": "passed",
        },
    )
    write_leaf_database(
        leaf2,
        stage="H100_PCIe-PyTorch-Ray-1",
        process_uid="p2",
        touches={
            "test_b.py::test_safe": {("tensorrt_llm/other.py", "other_fn")},
        },
        outcomes={
            "test_b.py::test_safe": "passed",
        },
    )
    merge_databases([leaf1, leaf2], db_path)
    (tmp_path / "tensorrt_llm").mkdir(parents=True, exist_ok=True)
    mod_src = "def used_fn():\n    return 1\ndef unused_zero_row():\n    return 2\n"
    (tmp_path / "tensorrt_llm/mod.py").write_text(mod_src, encoding="utf-8")

    db = TouchDB.open(str(db_path))
    sel_en = CoverageSelector(db, tmp_path, native_mode="enabled")
    sel_enh = CoverageSelector(db, tmp_path, native_mode="enhanced")
    monkeypatch.setattr(sel_enh, "_collection_source", lambda _p: mod_src)

    diff = "@@ -3,2 +3,2 @@\n def unused_zero_row():\n-    return 1\n+    return 2\n"
    cov_en = sel_en.decide(["tensorrt_llm/mod.py"], {"tensorrt_llm/mod.py": diff})
    assert cov_en.ok
    assert "A10-PyTorch" in cov_en.skippable
    assert "test_b.py::test_safe" in cov_en.skippable["A10-PyTorch"]
    assert "H100_PCIe-PyTorch-Ray" not in cov_en.skippable or (
        "test_b.py::test_safe" not in cov_en.skippable["H100_PCIe-PyTorch-Ray"]
    )

    cov_enh = sel_enh.decide(["tensorrt_llm/mod.py"], {"tensorrt_llm/mod.py": diff})
    assert cov_enh.ok
    assert cov_enh.no_data_funcs == [f"tensorrt_llm/mod.py::unused_zero_row{UNCHANGED_SINCE_DB}"]
    assert "test_b.py::test_safe" in cov_enh.skippable["H100_PCIe-PyTorch-Ray"]

    lines = native_impact_lines(
        {
            "path": "cpp/a.cu",
            "status": "mapped",
            "case_count": 2,
            "entries": ["torch_op:trtllm::x"],
        }
    )
    assert lines[0] == "cpp/a.cu: mapped, 2 case(s)"
    assert dryrun._fmt_native_impact([{"path": "cpp/a.cu", "status": "no_op"}])[0].startswith(
        "native_impact"
    )

    (tmp_path / "native_prebuilt_imports.json").write_text('{"format": 3}\n', encoding="utf-8")
    (tmp_path / "native_build_record_x86_64.json").write_text(
        '{"format": 2, "arch": "x86_64"}\n', encoding="utf-8"
    )
    recs, man = native_inputs(coverage_db=db_path)
    assert man == tmp_path / "native_prebuilt_imports.json"
    assert recs == [tmp_path / "native_build_record_x86_64.json"]


def test_post5_artifact_native_inputs_and_groovy_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    groovy_text = (_REPO_ROOT / "jenkins/L0_MergeRequest.groovy").read_text(encoding="utf-8")
    assert re.search(r'def\s+CBTS_NATIVE_MODE\s*=\s*"off"', groovy_text)

    monkeypatch.setattr(
        artifact,
        "_fetch_build_artifact",
        lambda rel: (
            b'{"format": 3}'
            if rel.endswith("native_prebuilt_imports.json")
            else b'{"format": 2, "arch": "x86_64"}'
        ),
    )
    out_dir = tmp_path / "saved_inputs"
    saved = artifact.save_native_inputs(str(out_dir), 3063)
    assert saved == {
        "native_prebuilt_imports.json": 3063,
        "native_build_record_x86_64.json": 3063,
        "native_build_record_SBSA.json": 3063,
    }
    assert (out_dir / "native_prebuilt_imports.json").is_file()
    assert (out_dir / "native_build_record_x86_64.json").is_file()
    assert (out_dir / "native_build_record_SBSA.json").is_file()
    assert (
        json.loads((out_dir / "native_build_record_x86_64.json").read_text(encoding="utf-8"))[
            "build"
        ]
        == 3063
    )


def test_post5_build_writer_and_prebuilt_manifest_writers(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    build = repo / "cpp/build"
    (repo / "cpp/src").mkdir(parents=True)
    (repo / "3rdparty").mkdir(parents=True)
    build.mkdir(parents=True)

    # Missing build.ninja must raise BuildTreeError rather than returning an empty inventory
    with pytest.raises(BuildTreeError):
        build_record(repo, build, "x86_64")

    (repo / "cpp/src/tracked.cpp").write_text("int trackedFn() { return 0; }\n", encoding="utf-8")
    (build / "gen_kernel.cu").write_text("void generatedKernel() {}\n", encoding="utf-8")
    ext_hdr = tmp_path / "ext_inc/cuda_ext.h"
    ext_hdr.parent.mkdir(parents=True)
    ext_hdr.write_text("struct ExternalCudaStruct {};\n", encoding="utf-8")
    deps_hdr = build / "_deps/cutlass-src/include/cutlass.h"
    deps_hdr.parent.mkdir(parents=True)
    deps_hdr.write_text(
        "namespace cutlass {\nstruct Gemm {};\n}\n",
        encoding="utf-8",
    )
    (build / "build.ninja").write_text(
        "build gen_kernel.cu: CUSTOM_COMMAND\n"
        "build obj/tracked.o: CXX_COMPILER__trtllm ../src/tracked.cpp gen_kernel.cu\n",
        encoding="utf-8",
    )
    deps_lines = [
        "obj/tracked.o: #deps 3, deps mtime 123 (VALID)",
        "    ../src/tracked.cpp",
        "    gen_kernel.cu",
        f"    {ext_hdr}",
        "",
    ]
    rec = build_record(repo, Path("cpp/build"), "x86_64", run=lambda _args: deps_lines)
    assert rec["format"] == 2
    assert rec["arch"] == "x86_64"
    assert "cpp/build/gen_kernel.cu" in rec["generated_files"]
    # Direct 3-arg call (without custom `run`) also works when ninja is absent
    rec_direct = build_record(repo, Path("cpp/build"), "x86_64")
    assert "cpp/build/gen_kernel.cu" in rec_direct["generated_files"]
    assert "Gemm" in rec_direct["outside_names"]

    # Malformed build record must be rejected without losing valid sibling records
    bad_rec = tmp_path / "bad_record.json"
    good_rec = tmp_path / "good_record.json"
    bad_rec.write_text(
        json.dumps({"format": 2, "arch": "x86_64", "generated_files": ["bad"]}),
        encoding="utf-8",
    )
    good_rec.write_text(json.dumps(rec), encoding="utf-8")
    loaded_recs = BuildRecords.load([bad_rec, good_rec])
    assert loaded_recs.loaded
    assert "cpp/build/gen_kernel.cu" in loaded_recs.generated_files

    # Incomplete or mismatched-build records beside cbts_coverage_db.json treat spelled_outside as unknown (None)
    db_dir = tmp_path / "db_sidecar_check"
    db_dir.mkdir(parents=True)
    (db_dir / "cbts_coverage_db.json").write_text(json.dumps({"build": 3063}), encoding="utf-8")
    stale_rec = db_dir / "native_build_record_x86_64.json"
    stale_rec.write_text(
        json.dumps({"format": 2, "arch": "x86_64", "build": 3060, "outside_names": ["cutlass"]}),
        encoding="utf-8",
    )
    assert BuildRecords.load([stale_rec]).spelled_outside("MyInternalClass") is None
    unstamped_rec = db_dir / "native_build_record_SBSA.json"
    unstamped_rec.write_text(
        json.dumps({"format": 2, "arch": "SBSA", "outside_names": ["cutlass"]}),
        encoding="utf-8",
    )
    assert BuildRecords.load([unstamped_rec]).spelled_outside("MyInternalClass") is None

    # Cold prebuilt manifest build inspects materialized archives and LFS-tracked sources
    (repo / ".gitattributes").write_text("cpp/src/lfs_meta.h filter=lfs\n", encoding="utf-8")
    (repo / "cpp/src/lfs_meta.h").write_text("struct LfsMetaHeader {};\n", encoding="utf-8")
    lib_file = repo / "cpp/lib/libdemo.a"
    lib_file.parent.mkdir(parents=True)
    lib_file.write_bytes(b"!<arch>\n" + b"0" * 64)

    def fake_nm(*args: str) -> str:
        if "-u" in args:
            return "                 U void tensorrt_llm::kernels::neededHelper<float, 128>[abi:cxx11](int)\n"
        return "0000000000000000 T tensorrt_llm::kernels::exportedApi<int>(float)\n"

    manifest = build_manifest(repo, nm_runner=fake_nm)
    assert manifest["format"] == 3
    assert "cpp/lib/libdemo.a" in manifest["paths"]
    lib_oid = manifest["paths"]["cpp/lib/libdemo.a"][0]
    lib_entry = manifest["objects"][lib_oid]["library"]
    assert "void tensorrt_llm::kernels::neededHelper(int)" in lib_entry["undefined"]
    assert "tensorrt_llm::kernels::exportedApi(float)" in lib_entry["interface"]
    src_oid = manifest["paths"]["cpp/src/lfs_meta.h"][0]
    assert "LfsMetaHeader" in manifest["objects"][src_oid]["source"]["names"]
    assert "cpp/src/tracked.cpp" not in manifest["paths"]

    # Third-party namespace scan and `--fetch` resolution
    (repo / "3rdparty/fetch_content.json").write_text(
        json.dumps(
            {
                "dependencies": [
                    {
                        "name": "fmt",
                        "git_repository": "https://github.com/fmtlib/fmt",
                        "git_tag": "10.2.1",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    man_path = tmp_path / "native_prebuilt_imports.json"
    man_path.write_text(json.dumps(manifest), encoding="utf-8")

    def fake_fetcher(name: str, _dep: dict[str, object], target: Path) -> Path | None:
        assert name == "fmt"
        target.mkdir(parents=True, exist_ok=True)
        (target / "format.h").write_text(
            "#define FMT_BEGIN_NAMESPACE namespace fmt {\nFMT_BEGIN_NAMESPACE\nvoid vformat();\n}\n",
            encoding="utf-8",
        )
        return target

    prev_man = tmp_path / "prev_manifest.json"
    prev_man.write_text(
        json.dumps(
            {
                "format": 3,
                "third_party": {"nvtx": {"namespaces": ["nvtx3"], "version": "v3.1.0-c-cpp"}},
            }
        ),
        encoding="utf-8",
    )
    add_third_party(
        man_path,
        build / "_deps",
        repo_root=repo,
        fetch=("fmt", "nvtx"),
        previous_path=prev_man,
        fetcher=fake_fetcher,
    )
    updated_man = json.loads(man_path.read_text(encoding="utf-8"))
    assert "cutlass" in updated_man["third_party"]["cutlass"]["namespaces"]
    assert updated_man["third_party"]["fmt"] == {"namespaces": ["fmt"], "version": "10.2.1"}
    assert updated_man["third_party"]["nvtx"] == {
        "namespaces": ["nvtx3"],
        "version": "v3.1.0-c-cpp",
    }

    # Malformed prebuilt manifest must not set loaded=True
    bad_man = tmp_path / "bad_manifest.json"
    bad_man.write_text(json.dumps({"format": 3, "third_party": ["cutlass"]}), encoding="utf-8")
    assert not load_prebuilt(repo, lambda _: None, manifest_path=bad_man).loaded


def test_post5_cpp_regression_guards(tmp_path: Path) -> None:
    # Regression guards: namespace alias (`tk::`), multiline `#define`, `#pragma`, `extern "C"`, and literal space
    alias_files = {
        "cpp/tensorrt_llm/kernels/k.h": "namespace tensorrt_llm::kernels { void runK(); }\n",
        "cpp/tensorrt_llm/kernels/k.cu": (
            '#include "tensorrt_llm/kernels/k.h"\n'
            "namespace tensorrt_llm::kernels { void runK() { int x = 1; } }\n"
        ),
        "cpp/tensorrt_llm/thop/op.cpp": (
            '#include "tensorrt_llm/kernels/k.h"\n'
            "namespace tk = tensorrt_llm::kernels;\n"
            "void wrapOp() { tk::runK(); }\n"
            'TORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("k_op", &wrapOp); }\n'
        ),
    }
    for rel, content in alias_files.items():
        ap = tmp_path / rel
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(content, encoding="utf-8")
    co_alias = NativeCheckout(tmp_path, read_source=alias_files.get)
    idx_alias = NativeReferenceIndex(co_alias)
    fc_alias = idx_alias.file_change_facts(
        "cpp/tensorrt_llm/kernels/k.cu",
        "@@ -2,1 +2,1 @@\n"
        "-namespace tensorrt_llm::kernels { void runK() {} }\n"
        "+namespace tensorrt_llm::kernels { void runK() { int x = 1; } }\n",
    )
    assert [e.key() for e in idx_alias.reach(fc_alias.facts).entries] == ["torch_op:trtllm::k_op"]
    assert decompose_native_diff(
        "cpp/a.cpp",
        'const char* f() { return "a  b"; }\n',
        '@@ -1,1 +1,1 @@\n-const char* f() { return "a b"; }\n+const char* f() { return "a  b"; }\n',
    ).seeds
    assert decompose_native_diff(
        "cpp/a.h",
        "#define M(x) \\\n    ((x) + 2)\n",
        "@@ -1,2 +1,2 @@\n #define M(x) \\\n-    ((x) + 1)\n+    ((x) + 2)\n",
    ).seeds
    assert decompose_native_diff(
        "cpp/a.cu",
        "void kern() {\n#pragma unroll 4\n    for (int i = 0; i < 4; ++i) {}\n}\n",
        "@@ -2,1 +2,1 @@\n-#pragma unroll 2\n+#pragma unroll 4\n",
    ).seeds
    ext_c = parse_cpp('extern "C" {\nvoid c_api_fn() {}\n}\n', path="cpp/a.cpp")
    assert any(r.name == "c_api_fn" and r.extern_c for r in ext_c.regions)

    # P1 regression guards: MV2 target JIT compiler owner, parse_expansion limitation,
    # macro paste without secondary substitution, numeric paste, and Wrapper<Policy> receiver
    mv2_jit_files = {
        "tensorrt_llm/_torch/modeling_v2/models/fam/gpu/compile.py": (
            "from torch.utils.cpp_extension import load as build_ext\n"
            "build_ext('ext', ['tensorrt_llm/_torch/modeling_v2/models/fam/gpu/csrc/kernel.cu'])\n"
        ),
        "tensorrt_llm/_torch/modeling_v2/models/fam/gpu/csrc/kernel.cu": (
            "__global__ void targetKern() {}\n"
        ),
    }
    co_mv2 = NativeCheckout(tmp_path, read_source=mv2_jit_files.get)
    co_mv2.__dict__["tracked_files"] = frozenset(mv2_jit_files)
    comp_sites = co_mv2.python_compilers_of(
        "tensorrt_llm/_torch/modeling_v2/models/fam/gpu/csrc/kernel.cu"
    )
    assert len(comp_sites) == 1
    assert comp_sites[0].entry().namespace == (
        "tensorrt_llm/_torch/modeling_v2/models/fam/gpu/compile.py"
    )

    assert parse_expansion("void broken( {", path="cpp/a.cpp").limitation
    defs = parse_macros("cpp/a.h", "#define DECL(x, prefix) int x##fix;\n")
    exp_text, _ = expand("DECL", ("pre", "other"), defs)
    assert exp_text == "int prefix;"
    pm = paste_macros("cpp/a.h", "#define KERN(n) void kernel_##n();\n")[0]
    assert pm.built(["32"]) == ({"kernel_32"}, True)

    cf_wrap = parse_cpp(
        "void f() {\n"
        "    Wrapper<Policy> receiver;\n"
        "    std::shared_ptr<kernels::CutlassMoeFCRunnerInterface> mKernelRunner;\n"
        "}\n",
        path="cpp/a.cpp",
    )
    assert cf_wrap.scope_index.local_type_at(2, "receiver") == "Wrapper"
    assert cf_wrap.scope_index.local_type_at(3, "mKernelRunner") == "CutlassMoeFCRunnerInterface"
    cf_pool = parse_cpp(
        "template<typename TAllocator>\n"
        "class MemoryPool : public BaseAllocator<MemoryPool<TAllocator>, TAllocator::kMemoryType, false> {};\n",
        path="cpp/a.h",
    )
    assert [r.bases for r in cf_pool.regions if r.name == "MemoryPool"] == [("BaseAllocator",)]

    alias_py = {
        "tensorrt_llm/ops/target.py": "def helper():\n    return 1\n",
        "tensorrt_llm/ops/caller.py": (
            "from tensorrt_llm.ops import target as tgt\ndef run():\n    return tgt.helper()\n"
        ),
    }
    br_alias = PythonBridge(tmp_path, read_source=alias_py.get)
    br_alias.__dict__["tracked_python_files"] = frozenset(alias_py)
    assert br_alias.cross_file_callers_of("tensorrt_llm/ops/target.py", {"helper"}) == [
        ("tensorrt_llm/ops/caller.py", {3}, {"run"})
    ]
    assert written_includes("a = '#include \"fixed.h\"\\n'\nb = f'#include \"{hdr}\"\\n'\n") is None
    assert written_includes(
        'inl = "foo/bar.inl"\ncode = f\'#include "{inl}"\\n#include "common/config.h"\\n\'\n'
    ) == [('"', "foo/bar.inl"), ('"', "common/config.h")]

    cmake_files = {"cpp/sub/CMakeLists.txt": "set(SRCS a.cpp;b.cpp)\nadd_library(t ${SRCS})\n"}
    cm_build = CMakeBuild.from_checkout(
        cmake_files, cmake_files.get, {"cpp/sub/a.cpp", "cpp/sub/b.cpp"}
    )
    assert cm_build.targets["t"].sources == {"cpp/sub/a.cpp", "cpp/sub/b.cpp"}

    # Shared helper reached via CUDA first then host route must not be classified as kernel_only
    route_files = {
        "cpp/tensorrt_llm/kernels/shared.h": "void sharedHelper();\n",
        "cpp/tensorrt_llm/kernels/k.cu": (
            '#include "tensorrt_llm/kernels/shared.h"\nvoid kRun() { sharedHelper(); }\n'
        ),
        "cpp/tensorrt_llm/thop/op.cpp": (
            '#include "tensorrt_llm/kernels/shared.h"\n'
            "void kRun();\n"
            "void hostOp() { kRun(); sharedHelper(); }\n"
            'TORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("h_op", &hostOp); }\n'
        ),
    }
    co_route = NativeCheckout(tmp_path, read_source=route_files.get)
    co_route.__dict__["tracked_files"] = frozenset(route_files)
    idx_route = NativeReferenceIndex(co_route)
    reach_route = idx_route.reach(
        NativeChangeFacts(
            path="cpp/tensorrt_llm/kernels/shared.h",
            seeds=[
                Seed("kRun", SEED_FUNCTION, "cpp/tensorrt_llm/kernels/k.cu"),
                Seed("sharedHelper", SEED_FUNCTION, "cpp/tensorrt_llm/kernels/shared.h"),
            ],
        )
    )
    assert not reach_route.kernel_only()


def test_post5_coderabbit_and_reviewer_tighten_regressions(tmp_path: Path) -> None:
    import difflib

    from cbts.coverage.selection.native_python_jit import find_python_compile_sites
    from cbts.coverage.selection.native_scopes import split_items

    # 1. CMake bracket argument with `#define`, quoted `;`, reorder safety, and per-var removal
    br_post = "file(WRITE out.h [[\n#define FEATURE 2\n]])\n"
    br_diff = (
        "@@ -1,3 +1,3 @@\n file(WRITE out.h [[\n-#define FEATURE 1\n+#define FEATURE 2\n ]])\n"
    )
    assert not cmake_change("cpp/sub/CMakeLists.txt", br_post, br_diff).no_op
    inc_post = "set(SRCS b.cpp a.cpp)\ninclude(pick_first.cmake)\nadd_library(t ${FIRST})\n"
    inc_diff = (
        "@@ -1,3 +1,3 @@\n"
        "-set(SRCS a.cpp b.cpp)\n"
        "+set(SRCS b.cpp a.cpp)\n"
        " include(pick_first.cmake)\n"
        " add_library(t ${FIRST})\n"
    )
    assert not cmake_change("cpp/sub/CMakeLists.txt", inc_post, inc_diff).no_op
    safe_post = "set(SRCS b.cpp a.cpp)\nadd_library(t ${SRCS})\n"
    safe_diff = (
        "@@ -1,2 +1,2 @@\n-set(SRCS a.cpp b.cpp)\n+set(SRCS b.cpp a.cpp)\n add_library(t ${SRCS})\n"
    )
    assert cmake_change("cpp/sub/CMakeLists.txt", safe_post, safe_diff).no_op

    q_cm = 'add_library(t "semi;name.cpp")\n'
    q_build = CMakeBuild.from_checkout(
        ["cpp/sub/CMakeLists.txt"],
        {"cpp/sub/CMakeLists.txt": q_cm}.get,
        {"cpp/sub/semi;name.cpp", "cpp/sub/name.cpp"},
    )
    assert q_build.targets["t"].sources == {"cpp/sub/semi;name.cpp"}

    box_post = (
        "set(LIB1 a.cpp c.cpp)\nset(LIB2 b.cpp)\nadd_library(l1 ${LIB1})\nadd_library(l2 ${LIB2})\n"
    )
    box_diff = (
        "@@ -1,4 +1,4 @@\n"
        "-set(LIB1 a.cpp b.cpp)\n"
        "+set(LIB1 a.cpp c.cpp)\n"
        " set(LIB2 b.cpp)\n"
        " add_library(l1 ${LIB1})\n"
        " add_library(l2 ${LIB2})\n"
    )
    cm_b = CMakeBuild.from_checkout(
        ["cpp/sub/CMakeLists.txt"],
        {"cpp/sub/CMakeLists.txt": box_post}.get,
        {"cpp/sub/a.cpp", "cpp/sub/b.cpp", "cpp/sub/c.cpp"},
    )
    assert cmake_box("cpp/sub/CMakeLists.txt", box_post, box_diff, cm_b).declined

    # 2. Discarded `#else` branch edit combined with outer edit + `__LINE__` shift attribution
    pp_pre = (
        "#if COND\nint fn(int a) {\n    int y = 1;\n#else\n"
        "int fn(int a, int b) {\n    int z = 1;\n#endif\n    return a;\n}\n"
    )
    pp_post = (
        "#if COND\nint fn(int a) {\n    int y = 2;\n#else\nint hiddenApi() { return 2; }\n"
        "int fn(int a, int b) {\n    int z = 2;\n#endif\n    return a;\n}\n"
    )
    pp_diff = "".join(
        difflib.unified_diff(
            pp_pre.splitlines(True), pp_post.splitlines(True), "a/cpp/a.cpp", "b/cpp/a.cpp"
        )
    )
    assert decompose_native_diff("cpp/a.cpp", pp_post, pp_diff).limitation

    ln_post = "void helper() {}\n\nint getLine() { return __LINE__; }\n"
    ln_diff = "@@ -1,2 +1,3 @@\n void helper() {}\n+\n int getLine() { return __LINE__; }\n"
    assert [s.name for s in decompose_native_diff("cpp/a.cpp", ln_post, ln_diff).seeds] == [
        "getLine"
    ]

    # 3. Single-pass macro `#param` stringification, `split_items`, and `ScopeIndex` receiver types
    from cbts.coverage.selection.native_change_analysis import line_change

    defs1 = parse_macros("cpp/a.h", "#define LOG_DECL(msg, x) const char* s = #msg; int x;\n")
    assert expand("LOG_DECL", ("x", "other"), defs1)[0] == 'const char* s = "x"; int other;'
    defs2 = parse_macros("cpp/a.h", "#define TWO_STR(a, b) f(#a, #b)\n")
    assert expand("TWO_STR", ("#b", "hi"), defs2)[0] == 'f("#b", "hi")'
    assert split_items("x < y, z > w") == ["x < y", "z > w"]
    assert split_items("1'024, L'a', u8'b'") == ["1'024", "L'a'", "u8'b'"]
    cf_mc = parse_cpp("CHECK(a<b, c>d);\n", path="cpp/a.cpp")
    assert line_change(cf_mc, 1).macro_calls[0].args == ("a<b", "c>d")
    post_below = "int get_line() {\n    return __LINE__;\n}\n\n"
    diff_below = "@@ -1,3 +1,4 @@\n int get_line() {\n     return __LINE__;\n }\n+\n"
    assert not decompose_native_diff("cpp/a.cpp", post_below, diff_below).seeds
    post_macro_ln = "\n#define LOG_AT() log(__LINE__)\n"
    diff_macro_ln = "@@ -1 +1,2 @@\n+\n #define LOG_AT() log(__LINE__)\n"
    assert not decompose_native_diff("cpp/a.h", post_macro_ln, diff_macro_ln).seeds

    cf_sc = parse_cpp(
        "void f() {\n"
        "    UpperNs::my_wrapper<Policy> receiver;\n"
        "    std::unique_ptr<ActualTarget, CustomDeleter> ptr;\n"
        "}\n",
        path="cpp/a.cpp",
    )
    assert cf_sc.scope_index.local_type_at(2, "receiver") is None
    assert cf_sc.scope_index.local_type_at(3, "ptr") == "ActualTarget"

    # 4. Generator static vs dynamic f-string includes + dynamic Torch op lookup + `IfExp`
    assert written_includes('DEFAULT_OUT = "out.h"\ncode = f\'#include "{dyn()}"\\n\'\n') is None
    assert (
        written_includes(
            'hdrs = ["fixed.h"]\nhdrs.append(dyn())\nfor h in hdrs:\n    s = f\'#include "{h}"\\n\'\n'
        )
        is None
    )
    assert (
        written_includes(
            'for h in ["fixed.h"]:\n    pass\nfor h in dyn():\n    s = f\'#include "{h}"\\n\'\n'
        )
        is None
    )
    assert written_includes('s = "foobar.h"\ncode = f\'#include "{s[:3]}"\\n\'\n') is None
    gen_k_src = (
        _REPO_ROOT / "cpp/tensorrt_llm/kernels/cutlass_kernels/python/generate_kernels.py"
    ).read_text(encoding="utf-8")
    gen_k_incs = written_includes(gen_k_src)
    assert gen_k_incs is not None and len(gen_k_incs) == 6
    dyn_py = {
        "tensorrt_llm/ops/dyn.py": (
            "from torch import ops\n"
            "from builtins import getattr as get_op\n"
            "def call_dyn(x):\n"
            "    return get_op(ops.trtllm, 'fused_' + 'scale')(x)\n"
        ),
        "tensorrt_llm/ops/ifexp.py": (
            "import torch\n"
            "def call_ifexp(cond):\n"
            "    name = 'op_a' if cond else 'op_b'\n"
            "    return getattr(torch.ops.trtllm, name)\n"
        ),
        "tests/unittest/test_param_op.py": (
            "import pytest, torch\n"
            "@pytest.mark.parametrize('op_name,flag', [pytest.param('op_c', True)])\n"
            "def test_p(op_name, flag):\n"
            "    return getattr(torch.ops.trtllm, op_name)\n"
            "@pytest.mark.parametrize('single_op', [pytest.param('op_d', id='d')])\n"
            "def test_p1(single_op):\n"
            "    return getattr(torch.ops.trtllm, single_op)\n"
        ),
        "tensorrt_llm/ops/from_ops.py": (
            "from torch.ops import trtllm\n"
            "def call_from_ops(x):\n"
            "    return getattr(trtllm, 'other_' + 'op')(x)\n"
        ),
    }
    br_dyn = PythonBridge(tmp_path, read_source=dyn_py.get)
    br_dyn.__dict__["tracked_python_files"] = frozenset(dyn_py)
    res_dyn = br_dyn.resolve([BindingEntry(TORCH_OP, "trtllm", "", "fused_scale")])
    assert not res_dyn.limitation
    assert [c.path for c in res_dyn.consumers] == ["tensorrt_llm/ops/dyn.py"]
    assert not res_dyn.test_paths
    res_from = br_dyn.resolve([BindingEntry(TORCH_OP, "trtllm", "", "other_op")])
    assert [c.path for c in res_from.consumers] == ["tensorrt_llm/ops/from_ops.py"]
    sites = find_python_compile_sites(
        ["tensorrt_llm/jit_mod.py"],
        {
            "tensorrt_llm/jit_mod.py": "from torch.utils.cpp_extension import load\nload('ext', ['unmapped/kern.cu'])\n"
        }.get,
    )
    assert len(sites) == 1 and not sites[0].bounded

    # 5. Linker `#` comments + quoted C++ demangled signatures; MV2 queued escape; header `using`; `RegisterOperators`
    ld_src = (
        '{\n  global:\n    # local: none\n    "foo\\\\";\n'
        '    # trailing comment\n    extern "C++" { "ns::hook(int, float)"; };\n  local: *;\n};\n'
    )
    assert exported_patterns(ld_src) == ["foo\\\\", "ns::hook(int, float)"]

    bf1_files = {
        "cpp/include/alias.h": "using ScalarT = float;\n",
        "cpp/tensorrt_llm/thop/useAlias.cpp": (
            '#include "alias.h"\n'
            "void opFn() { ScalarT x = 0; (void)x; }\n"
            'TORCH_LIBRARY_FRAGMENT(trtllm, m) { m.def("alias_op", &opFn); }\n'
        ),
    }
    co_bf1 = NativeCheckout(tmp_path, read_source=bf1_files.get)
    co_bf1.__dict__["tracked_files"] = frozenset(bf1_files)
    idx_bf1 = NativeReferenceIndex(co_bf1)
    fc_bf1 = idx_bf1.file_change_facts(
        "cpp/include/alias.h",
        "@@ -1,1 +1,1 @@\n-using ScalarT = half;\n+using ScalarT = float;\n",
    )
    assert [e.key() for e in idx_bf1.reach(fc_bf1.facts).entries] == ["torch_op:trtllm::alias_op"]

    fp4_rel = "cpp/tensorrt_llm/thop/fp4Op.cpp"
    fp4_map = {fp4_rel: (_REPO_ROOT / fp4_rel).read_text(encoding="utf-8")}
    co_fp4 = NativeCheckout(tmp_path, read_source=fp4_map.get)
    co_fp4.__dict__["tracked_files"] = frozenset(fp4_map)
    reach_fp4 = NativeReferenceIndex(co_fp4).reach(
        NativeChangeFacts(
            path=fp4_rel,
            seeds=[
                Seed(
                    "FloatToE2M1AndUFP8SFScale",
                    SEED_FUNCTION,
                    fp4_rel,
                    namespace="tensorrt_llm::torch_ext",
                )
            ],
        )
    )
    assert [e.key() for e in reach_fp4.entries] == [
        "torch_op:tensorrt_llm::float_to_e2m1_and_ufp8sf_scale"
    ]


def test_post5_deep_soundness_and_simplification_regressions(tmp_path: Path) -> None:
    from cbts.coverage.selection.native_modeling_v2 import Mv2Owner
    from cbts.coverage.selection.native_prebuilt_writer import _clean_symbol
    from cbts.coverage.selection.native_scopes import ScopeIndex, split_items

    # 1. `_word_index` retains untracked generated files even when `words_of` was cached earlier
    co_gen = NativeCheckout(tmp_path, read_source=lambda p: "int x;" if p == "cpp/a.cpp" else None)
    co_gen.__dict__["tracked_files"] = frozenset({"cpp/a.cpp"})
    co_gen._explicit_records = BuildRecords(
        loaded=True, generated_files={"cpp/gen/untracked.cu": "void uniqueGenSym() {}"}
    )
    assert co_gen.git_grep(["uniqueGenSym"], paths=["cpp/gen/untracked.cu"]) == {
        "uniqueGenSym": {"cpp/gen/untracked.cu"}
    }
    assert "cpp/gen/untracked.cu" in co_gen._word_index.get("uniqueGenSym", set())

    # 2. CMake nested `if((A AND B) OR C)`, quoted `;` list in `set()`, and bracket literal `${VAR}`
    cm_post = "if(A AND (B OR C))\nendif()\n"
    cm_diff = "@@ -1,2 +1,2 @@\n-if((A AND B) OR C)\n+if(A AND (B OR C))\n endif()\n"
    assert not cmake_change("cpp/CMakeLists.txt", cm_post, cm_diff).no_op
    qlist_post = 'set(SRCS "a.cpp;b.cpp")\nadd_library(my_t OBJECT ${SRCS})\n'
    qlist_diff = (
        '@@ -1,2 +1,2 @@\n-set(SRCS "a.cpp")\n+set(SRCS "a.cpp;b.cpp")\n'
        " add_library(my_t OBJECT ${SRCS})\n"
    )
    qlist_build = CMakeBuild.from_checkout(
        ["cpp/sub/CMakeLists.txt"],
        {"cpp/sub/CMakeLists.txt": qlist_post}.get,
        {"cpp/sub/a.cpp", "cpp/sub/b.cpp"},
    )
    qlist_box = cmake_box("cpp/sub/CMakeLists.txt", qlist_post, qlist_diff, qlist_build)
    assert not qlist_box.declined and qlist_box.sources == {"cpp/sub/b.cpp"}

    # 3. C++ parser: param `const`, semicolon-less/mixed-case macros, single `extern "C"`, `inline namespace`,
    #    namespace lambda, hidden `friend`, `(M > 1)` SFINAE, `L'a'`, `RunnerV2<A, B>`, multi-line template site
    cf_cpp = parse_cpp(
        "namespace a { inline namespace v1 {\n"
        "template void launch<int>(const Params& p);\n"
        "NB_MAKE_OPAQUE(tensorrt_llm::ReqIdsSet)\n"
        "INSTANTIATE_invokeConversion(tensorrt_llm::Half, float);\n"
        'extern "C" void* my_alloc(size_t n) { return nullptr; }\n'
        'extern "C++" { void cpp_fn() {} }\n'
        "static auto kLam = [](int x) { return x + 1; };\n"
        "struct Key { friend int hashKey(Key const&) { return 1; } };\n"
        "template <int M, int N> std::enable_if_t<(M > 1) && (N > 1), void> sfinaeFn() {}\n"
        "wchar_t wc = L'a';\n"
        "void afterWchar() {}\n"
        "} }\n",
        path="cpp/tensorrt_llm/kernels/inst.cu",
    )
    assert not cf_cpp.limitation
    by_name = {r.name: r for r in cf_cpp.regions}
    assert not by_name["launch"].internal and by_name["launch"].namespace == "a"
    assert by_name["NB_MAKE_OPAQUE"].kind == "macro_call"
    assert by_name["INSTANTIATE_invokeConversion"].kind == "macro_call"
    assert by_name["my_alloc"].extern_c and not by_name["cpp_fn"].extern_c
    assert "kLam" in by_name and by_name["hashKey"].kind == "function"
    assert "sfinaeFn" in by_name and "afterWchar" in by_name
    assert split_items("RunnerV2<ConfA, ConfB>, Other") == ["RunnerV2<ConfA, ConfB>", "Other"]
    assert ScopeIndex(
        "void f() {\n  ext::Kernel<\n    MyCustomParams\n  >();\n}\n"
    ).template_sites_for_word("MyCustomParams") == [("ext::Kernel", 2)]

    # 4. Macro trailing comments, GNU named variadics, implicit-global ld scripts, and `_clean_symbol`
    mdefs = parse_macros(
        "a.h",
        '#define OP_NAME "gemm" // trailing\n#define LOG(fmt, args...) call(fmt, args)\n',
    )
    assert expand("OP_NAME", (), [mdefs[0]])[0] == '"gemm"'
    assert expand("LOG", ('"%d"', "x", "y"), [mdefs[1]])[0] == 'call("%d", x, y)'
    assert exported_patterns("VERS_1.0 {\n  my_exported_*;\nlocal:\n  *;\n};\n") == [
        "my_exported_*"
    ]
    assert (
        _clean_symbol("void tensorrt_llm::kernels::launch<sizeof(int)>(float)")
        == "void tensorrt_llm::kernels::launch(float)"
    )
    assert Mv2Owner("minimax_m3").test_scopes == (
        "tests/unittest/_torch/modeling_v2/models/minimax_m3/",
        "tests/integration/defs/accuracy/modeling_v2/minimax_m3/",
    )

    # 5. Python AST & Bridge: nested 3-arg `getattr`, `For`+`AugAssign`, lexical scope, `LlmRequest` & `KvCacheConfig`
    m_aug = Module.parse("a.py", 'for h in ["fixed.h"]:\n    h += dyn()\nx = h\n')
    assert m_aug is not None and m_aug.possible_strings(m_aug.tree.body[-1].value) is None  # type: ignore[attr-defined]
    m_nest = Module.parse(
        "b.py",
        'def outer(h):\n    def inner():\n        for h in ["wrong"]:\n            pass\n    return h\n',
    )
    assert (
        m_nest is not None and m_nest.possible_strings(m_nest.tree.body[0].body[-1].value) is None  # type: ignore[attr-defined]
    )
    bridge_files = {
        "tensorrt_llm/_torch/pyexecutor/llm_request.py": (
            "import tensorrt_llm.bindings.internal.batch_manager\n"
            "class LlmRequest(tensorrt_llm.bindings.internal.batch_manager.LlmRequest):\n"
            "    pass\n"
        ),
        "tensorrt_llm/llmapi/llm_args.py": (
            "from tensorrt_llm.bindings.executor import KvCacheConfig as _KvCacheConfig\n"
            "def make_cfg():\n"
            "    return _KvCacheConfig()\n"
        ),
        "tensorrt_llm/_torch/compilation/utils.py": (
            "import torch\n"
            "def get_optional_trtllm_op(op_name):\n"
            "    return getattr(torch.ops.trtllm, op_name).default\n"
            "def init_local():\n"
            "    return get_optional_trtllm_op('local_only_op')\n"
        ),
        "tensorrt_llm/_torch/compilation/pw.py": (
            "from tensorrt_llm._torch.compilation.utils import get_optional_trtllm_op\n"
            "def pw_ops():\n"
            "    names = ['pw_op']\n"
            "    return [x for x in (get_optional_trtllm_op(n) for n in names)]\n"
        ),
        "tensorrt_llm/_torch/memory/native.py": (
            "from tensorrt_llm._torch.compilation.utils import get_optional_trtllm_op\n"
            "def optional_trtllm_op(name):\n"
            "    return get_optional_trtllm_op(name)\n"
            "def get_mem():\n"
            "    return optional_trtllm_op('get_native_memory_usage')\n"
        ),
        "tensorrt_llm/_torch/memory/comm.py": (
            "from tensorrt_llm._torch.memory.native import optional_trtllm_op\n"
            "def get_comm():\n"
            "    return optional_trtllm_op('get_nccl_window_usage')\n"
        ),
    }
    syn_br = PythonBridge(tmp_path, read_source=bridge_files.get)
    syn_br.__dict__["tracked_python_files"] = tuple(sorted(bridge_files))
    assert [
        c.path
        for c in syn_br.resolve([BindingEntry(NANOBIND, "bindings", "LlmRequest", "")]).consumers
    ] == ["tensorrt_llm/_torch/pyexecutor/llm_request.py"]
    assert [
        c.path
        for c in syn_br.resolve([BindingEntry(NANOBIND, "bindings", "KvCacheConfig", "")]).consumers
    ] == ["tensorrt_llm/llmapi/llm_args.py"]
    assert [
        c.path
        for c in syn_br.resolve(
            [BindingEntry(TORCH_OP, "trtllm", "", "get_native_memory_usage")]
        ).consumers
    ] == ["tensorrt_llm/_torch/memory/native.py"]
    assert [
        c.path
        for c in syn_br.resolve(
            [BindingEntry(TORCH_OP, "trtllm", "", "get_nccl_window_usage")]
        ).consumers
    ] == ["tensorrt_llm/_torch/memory/comm.py"]
    assert [
        c.path for c in syn_br.resolve([BindingEntry(TORCH_OP, "trtllm", "", "pw_op")]).consumers
    ] == ["tensorrt_llm/_torch/compilation/pw.py"]

    # 6. Round-2 regressions: `mask_cpp` quoted `#include` directives, default template `= true` before fn,
    #    `// ... \` spliced comment, `MY_API(int)\nfoo`, `exported_patterns("C")`, `\\${VAR}` CMake, and shadowed import
    from cbts.coverage.selection.native_change_analysis import mask_cpp
    from cbts.coverage.selection.native_cmake import _expand_arg

    ms_inc = mask_cpp('#include "my_dir/hdr.h"\n// comment \\\n#define GHOST 1\n')
    assert ms_inc.directives == [(1, 1, '#include "my_dir/hdr.h"')]
    assert not parse_macros("a.h", "// comment \\\n#define GHOST 1\n")
    cf_def_t = parse_cpp(
        "template <typename T, bool Flag = true>\nvoid k1() { int x = 1; }\nvoid k2() { k1<int>(); }\n"
        "MY_API(int)\nretMacroFn(int x) { return x; }\n",
        path="cpp/k.cu",
    )
    assert {r.name for r in cf_def_t.regions} >= {"k1", "k2", "retMacroFn"}
    assert exported_patterns("VERS_1 { global: C; local: *; };") == ["C"]
    assert _expand_arg(r"a\\${DIR}/b.cpp", {"DIR": ["sub"]}, "cpp", kind="q") == [
        r"cpp/a\sub/b.cpp"
    ]
    assert _expand_arg(r"\${DIR}/${DIR}", {"DIR": ["sub"]}, "cpp", kind="q") == ["cpp/${DIR}/sub"]
    assert _expand_arg(r"\${CMAKE_CURRENT_SOURCE_DIR}/ok.cpp", {}, "cpp/sub", kind="q") == [
        "cpp/sub/${CMAKE_CURRENT_SOURCE_DIR}/ok.cpp"
    ]
    esc_cm = CMakeBuild.from_checkout(
        ["cpp/CMakeLists.txt"],
        lambda _: 'set(X "a\\\\b")\nadd_library(foo "${X}/c.cpp")\n',
    )
    assert esc_cm.targets["foo"].sources == {r"cpp/a\b/c.cpp"}
    imp_files = {
        "tensorrt_llm/pkg/target_mod.py": "def helper_fn():\n    return 1\n",
        "tensorrt_llm/pkg/prod1.py": (
            "from tensorrt_llm.pkg.target_mod import helper_fn\ndef p1():\n    return helper_fn()\n"
        ),
        "tensorrt_llm/pkg/prod2.py": (
            "import tensorrt_llm.pkg.target_mod\ndef p2():\n    return tensorrt_llm.pkg.target_mod.helper_fn()\n"
        ),
        "tests/unittest/test_star.py": (
            "from tensorrt_llm.pkg.target_mod import *\ndef test_s():\n    assert helper_fn() == 1\n"
        ),
        "tests/unittest/test_dot.py": (
            "import tensorrt_llm.pkg.target_mod\n"
            "def test_d():\n    assert tensorrt_llm.pkg.target_mod.helper_fn() == 1\n"
        ),
        "tests/unittest/test_mod_alias.py": (
            "from tensorrt_llm.pkg import target_mod as tm\n"
            "def test_ma():\n    return getattr(tm, 'helper_' + 'fn')()\n"
        ),
    }
    imp_br = PythonBridge(tmp_path, read_source=imp_files.get)
    imp_br.__dict__["tracked_python_files"] = tuple(sorted(imp_files))
    assert imp_br.test_importers_of("tensorrt_llm/pkg/target_mod.py", {"helper_fn"}) == {
        "tests/unittest/test_dot.py",
        "tests/unittest/test_mod_alias.py",
        "tests/unittest/test_star.py",
    }
    assert imp_br.cross_file_callers_of("tensorrt_llm/pkg/target_mod.py", {"helper_fn"}) == []

    # Round-5 regressions: local dynamic variable & module-alias escape fail closed (`native_dynamic_lookup`)
    local_dyn_files = {
        "tensorrt_llm/pkg/m.py": (
            "import torch\ndef run(x):\n    op = x.name()\n    return getattr(torch.ops.trtllm, op)()\n"
        )
    }
    ld_br = PythonBridge(tmp_path, read_source=local_dyn_files.get)
    ld_br.__dict__["tracked_python_files"] = ("tensorrt_llm/pkg/m.py",)
    assert (
        ld_br.resolve([BindingEntry(TORCH_OP, "trtllm", "", "any_op")]).category
        == "native_dynamic_lookup"
    )
    esc_files = {
        "tensorrt_llm/pkg/hm.py": (
            "import torch\ndef dispatch(op_name):\n    return getattr(torch.ops.trtllm, op_name)()\n"
        ),
        "tensorrt_llm/pkg/caller.py": (
            "from tensorrt_llm.pkg import hm\n"
            "def f(d):\n    hm.dispatch('safe_op')\n    return getattr(hm, 'disp' + 'atch')(d)\n"
        ),
    }
    esc_br = PythonBridge(tmp_path, read_source=esc_files.get)
    esc_br.__dict__["tracked_python_files"] = tuple(sorted(esc_files))
    assert (
        esc_br.resolve([BindingEntry(TORCH_OP, "trtllm", "", "secret_op")]).category
        == "native_dynamic_lookup"
    )
    reexp_files = {
        "tensorrt_llm/pkg/hm.py": (
            "import torch\ndef dispatch(op_name):\n    return getattr(torch.ops.trtllm, op_name)()\n"
        ),
        "tensorrt_llm/pkg/reexp.py": (
            "from tensorrt_llm.pkg.hm import dispatch\ndef r():\n    return dispatch('safe_op')\n"
        ),
        "tensorrt_llm/pkg/hidden.py": (
            "from tensorrt_llm.pkg.reexp import dispatch\ndef h(d):\n    return dispatch(d)\n"
        ),
    }
    reexp_br = PythonBridge(tmp_path, read_source=reexp_files.get)
    reexp_br.__dict__["tracked_python_files"] = tuple(sorted(reexp_files))
    assert (
        reexp_br.resolve([BindingEntry(TORCH_OP, "trtllm", "", "secret_op")]).category
        == "native_dynamic_lookup"
    )
    # Round-6 regressions: class staticmethod attribute in `cross_file_callers_of`, 2nd-hop local bad call, star barrel
    cls_call_files = {
        "tensorrt_llm/pkg/target.py": (
            "class Cls:\n    @staticmethod\n    def sm():\n        return 1\n    def run(self):\n        return 2\n"
        ),
        "tensorrt_llm/pkg/caller.py": (
            "from tensorrt_llm.pkg.target import Cls\ndef use_cls():\n    _ = Cls.sm()\n    return Cls().run()\n"
        ),
    }
    cc_br = PythonBridge(tmp_path, read_source=cls_call_files.get)
    cc_br.__dict__["tracked_python_files"] = tuple(sorted(cls_call_files))
    assert cc_br.cross_file_callers_of("tensorrt_llm/pkg/target.py", {"Cls.run"}) == [
        ("tensorrt_llm/pkg/caller.py", {3, 4}, {"use_cls"})
    ]
    hop2_bad = {
        "tensorrt_llm/pkg/hm.py": (
            "import torch\ndef g0(op):\n    return getattr(torch.ops.trtllm, op)()\n"
        ),
        "tensorrt_llm/pkg/mid.py": (
            "from tensorrt_llm.pkg.hm import g0\n"
            "def g1(name):\n    return g0(name)\n"
            "def local_bad(dyn):\n    return g1(dyn)\n"
        ),
    }
    h2_br = PythonBridge(tmp_path, read_source=hop2_bad.get)
    h2_br.__dict__["tracked_python_files"] = tuple(sorted(hop2_bad))
    assert (
        h2_br.resolve([BindingEntry(TORCH_OP, "trtllm", "", "secret_op")]).category
        == "native_dynamic_lookup"
    )
    star_barrel = {
        "tensorrt_llm/pkg/target.py": (
            "import torch\ndef func(op_name):\n    return getattr(torch.ops.trtllm, op_name)()\n"
        ),
        "tensorrt_llm/pkg/reexp.py": "from tensorrt_llm.pkg.target import *\n",
        "tensorrt_llm/pkg/caller.py": (
            "from tensorrt_llm.pkg.reexp import func\ndef c(d):\n    return func(d)\n"
        ),
    }
    sb_br = PythonBridge(tmp_path, read_source=star_barrel.get)
    sb_br.__dict__["tracked_python_files"] = tuple(sorted(star_barrel))
    assert (
        sb_br.resolve([BindingEntry(TORCH_OP, "trtllm", "", "secret_op")]).category
        == "native_dynamic_lookup"
    )
    inline_imp_files = {
        "tensorrt_llm/pkg/target_mod.py": "def helper_fn():\n    return 1\n",
        "tests/unittest/test_inline.py": (
            "def test_i():\n"
            "    if True: from tensorrt_llm.pkg import (\n"
            "        other,  # helper (legacy)\n"
            "        target_mod,\n"
            "    )\n"
            "    assert target_mod.helper_fn() == 1\n"
        ),
        "tests/unittest/test_hash_str.py": (
            'tag = "v1#rc"; import tensorrt_llm.pkg.target_mod\n'
            "def test_h():\n    assert tensorrt_llm.pkg.target_mod.helper_fn() == 1\n"
        ),
        "tests/unittest/test_dunder_imp.py": (
            "def test_du():\n    __import__('tensorrt_llm.pkg.target_mod')\n"
        ),
        "tests/unittest/test_crlf.py": ("from tensorrt_llm.pkg \\\r\n    import target_mod\r\n"),
    }
    in_br = PythonBridge(tmp_path, read_source=inline_imp_files.get)
    in_br.__dict__["tracked_python_files"] = tuple(sorted(inline_imp_files))
    assert in_br.test_importers_of("tensorrt_llm/pkg/target_mod.py", {"helper_fn"}) == {
        "tests/unittest/test_crlf.py",
        "tests/unittest/test_dunder_imp.py",
        "tests/unittest/test_hash_str.py",
        "tests/unittest/test_inline.py",
    }
    barrel_shadow = {
        "tensorrt_llm/pkg/target_mod.py": "def f():\n    return 1\n",
        "tensorrt_llm/pkg/barrel.py": "from tensorrt_llm.pkg.target_mod import f\nf = f\n",
        "tests/unittest/test_via_barrel.py": (
            "from tensorrt_llm.pkg.barrel import f\ndef test_b():\n    assert f() == 1\n"
        ),
    }
    bs_br = PythonBridge(tmp_path, read_source=barrel_shadow.get)
    bs_br.__dict__["tracked_python_files"] = tuple(sorted(barrel_shadow))
    assert bs_br.test_importers_of("tensorrt_llm/pkg/target_mod.py", {"f"}) is None
    rel_imp_mod = {
        "tensorrt_llm/pkg/__init__.py": "X = 1\n",
        "tensorrt_llm/pkg/target_mod.py": "def f():\n    return 1\n",
        "tensorrt_llm/loader.py": (
            "import importlib\n"
            'importlib.import_module("...pkg.target_mod", "tensorrt_llm.sub.leaf")\n'
            'importlib.import_module("....too_deep", "tensorrt_llm")\n'
            'importlib.import_module(".", "tensorrt_llm.pkg")\n'
        ),
    }
    rim_br = PythonBridge(tmp_path, read_source=rel_imp_mod.get)
    assert rim_br._imports_module("tensorrt_llm/loader.py", "tensorrt_llm/pkg/target_mod.py")
    assert rim_br._imports_module("tensorrt_llm/loader.py", "tensorrt_llm/pkg/__init__.py")
    assert not rim_br._imports_module("tensorrt_llm/loader.py", "tensorrt_llm/other/target_mod.py")
    dyn_pkg_imp = {
        "tensorrt_llm/pkg/target_mod.py": "def f():\n    return 1\n",
        "tensorrt_llm/pkg/c1.py": (
            "import importlib\ndef dc(m):\n    return importlib.import_module(m, 'tensorrt_llm.pkg')\n"
        ),
        "tensorrt_llm/pkg/c2.py": "import importlib\ndef ds(a):\n    return importlib.import_module(*a)\n",
    }
    dpi_br = PythonBridge(tmp_path, read_source=dyn_pkg_imp.get)
    assert dpi_br._imports_module("tensorrt_llm/pkg/c1.py", "tensorrt_llm/pkg/target_mod.py")
    assert not dpi_br._imports_module("tensorrt_llm/pkg/c1.py", "tensorrt_llm/other/target_mod.py")
    assert dpi_br._imports_module("tensorrt_llm/pkg/c2.py", "tensorrt_llm/pkg/target_mod.py")
    sh_mod = Module.parse(
        "tensorrt_llm/u.py",
        "from tensorrt_llm.p import Helper\nif True:\n    def Helper():\n        pass\n",
    )
    assert sh_mod is not None and "Helper" not in sh_mod.import_bindings
