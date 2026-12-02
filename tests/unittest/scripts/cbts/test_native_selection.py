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
from cbts.coverage.selection.native_change_analysis import (
    NANOBIND,
    NANOBIND_SUBMODULE_DIRS,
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
)
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_cmake_change import cmake_box, cmake_change
from cbts.coverage.selection.native_dead_code import exported_patterns
from cbts.coverage.selection.native_jit import check_jit_contract, fix_jit_contract
from cbts.coverage.selection.native_modeling_v2 import (
    Mv2Owner,
    identifier,
    loader_namespace,
    native_owner,
)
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
    assert fix_compile_contract(_REPO_ROOT, target_file=target, handoff_module=fake_mod)
    fixed_text = target.read_text(encoding="utf-8")
    assert '"OutputGraph.call_user_compiler_v2"' in fixed_text
    assert "GRAPH_ARGUMENT = 2" in fixed_text
    assert (
        check_compile_contract(
            _REPO_ROOT,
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
    assert saved["native_prebuilt_imports.json"] == 3063
    assert (out_dir / "native_prebuilt_imports.json").is_file()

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
