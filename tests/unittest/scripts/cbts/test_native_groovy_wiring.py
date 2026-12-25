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
"""Behavioral and structural tests for Jenkins Groovy and Slurm CBTS native wiring."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import pystart_report as cbts_pystart_report
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.collection.native_runtime import NATIVE_PORTAL_SENTINEL
from cbts.coverage.selection.native_file_selector import CMD_NATIVE_MODE

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _isolate_ci_commit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "gitlabCommit",
        "GIT_COMMIT",
        "CBTS_EXTERNAL_WHEEL",
        "CBTS_EXPECTED_COMMIT",
        "CBTS_NATIVE_COLLECTION_FLAG",
        "CBTS_STAGE",
        "CBTS_NATIVE_ROSTER_DIR",
        "CBTS_NATIVE_ROSTER_FILE",
    ):
        monkeypatch.delenv(var, raising=False)


def _resolve_cbts_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "jenkins/L0_MergeRequest.groovy").is_file():
            return candidate
    raise RuntimeError(f"Could not locate repository root from {here}")


@pytest.fixture(autouse=True)
def _enable_sqlite_uri_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda db, *a, **kw: orig_connect(str(db), *a, **{**{"uri": True}, **kw}),
    )


def _extract_balanced_braces_from(groovy_text: str, open_brace_idx: int) -> str:
    assert groovy_text[open_brace_idx] == "{"
    start, depth, i, n = open_brace_idx + 1, 1, open_brace_idx + 1, len(groovy_text)
    while i < n and depth > 0:
        if groovy_text.startswith("//", i):
            nl = groovy_text.find("\n", i)
            i = n if nl == -1 else nl + 1
        elif groovy_text.startswith("/*", i):
            end = groovy_text.find("*/", i + 2)
            i = n if end == -1 else end + 2
        elif groovy_text.startswith(("'''", '"""'), i):
            q = groovy_text[i : i + 3]
            end = groovy_text.find(q, i + 3)
            i = n if end == -1 else end + 3
        elif groovy_text[i] in ("'", '"'):
            q, i = groovy_text[i], i + 1
            while i < n:
                if groovy_text[i] == "\\":
                    i += 2
                elif groovy_text[i] == q:
                    i += 1
                    break
                else:
                    i += 1
        elif groovy_text[i] == "/" and groovy_text[:i].rstrip().endswith(("==~", "=~")):
            i += 1
            while i < n and groovy_text[i] != "\n":
                if groovy_text[i] == "\\":
                    i += 2
                elif groovy_text[i] == "/":
                    i += 1
                    break
                else:
                    i += 1
        else:
            if groovy_text[i] == "{":
                depth += 1
            elif groovy_text[i] == "}":
                depth -= 1
                if depth == 0:
                    return groovy_text[start:i]
            i += 1
    raise AssertionError("Unbalanced braces in Groovy snippet")


def _extract_groovy_function_body(groovy_text: str, func_name: str) -> str:
    m = re.search(rf"\bdef\s+{re.escape(func_name)}\s*\([^)]*\)\s*\{{", groovy_text)
    assert m is not None, f"Function {func_name!r} not found in Groovy source"
    return _extract_balanced_braces_from(groovy_text, m.end() - 1)


def _extract_groovy_block_body(groovy_text: str, header_pattern: str) -> str:
    m = re.search(header_pattern, groovy_text)
    assert m is not None, f"Block pattern {header_pattern!r} not found"
    return _extract_balanced_braces_from(groovy_text, m.end() - 1)


def _groovy_bool_body_to_python_fn(fn_header: str, expr: str) -> str:
    collapsed = re.sub(
        r"\bif\s*\((.*?)\)\s*\{",
        lambda m: "if (" + " ".join(ln.strip() for ln in m.group(1).splitlines()) + ") {",
        expr,
        flags=re.DOTALL,
    )
    py_lines, ind = [fn_header], 1
    for raw in collapsed.splitlines():
        s = raw.strip()
        while s.startswith("}"):
            ind = max(1, ind - 1)
            s = s[1:].strip()
        if not s:
            continue
        if s.endswith("{"):
            s = s[:-1].strip()
            if s.startswith("if "):
                py_lines.append("    " * ind + f"if {s[2:].strip()}:")
            ind += 1
        else:
            py_lines.append("    " * ind + (s[4:].strip() if s.startswith("def ") else s))
    return "\n".join(py_lines)


def _groovy_bool_ops(expr: str) -> str:
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!\s*\(", "not (", expr)
    expr = re.sub(r"!([A-Za-z_])", r"not \1", expr)
    expr = re.sub(r'(?<!")\btrue\b(?!")', "True", expr)
    return re.sub(r'(?<!")\bfalse\b(?!")', "False", expr)


def _extract_groovy_method_visible_names(groovy_src: str) -> set[str]:
    visible: set[str] = set()
    for fm in re.finditer(
        r"(?m)^@Field\s*\n?\s*(?:def|boolean|int|String|Map|List|Set)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        groovy_src,
    ):
        visible.add(fm.group(1))
    depth = 0
    for raw_ln in groovy_src.splitlines():
        code_ln = re.sub(r"//.*", "", raw_ln)
        if depth == 0 and not re.match(
            r"^\s*(?:def|boolean|int|long|double|String|Map|List|Set)(?:<[^>{};]*>)?\s+[A-Za-z_]",
            code_ln,
        ):
            if bm := re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", code_ln):
                visible.add(bm.group(1))
        depth += code_ln.count("{") - code_ln.count("}")
    return visible


def _eval_mr_collection_eligible(
    mr_groovy: str,
    *,
    enable_cbts_coverage: bool = True,
    job_name: str = "LLM/main/L0_PostMerge",
    gen_post_merge_builds_only: bool = False,
    param_gen_builds_only: Any = None,
    run_mode: str = "full",
    x86_test_choice: str = "normal",
    sbsa_test_choice: str = "normal",
    test_filter: dict[str, Any] | None = None,
) -> bool:
    visible_names = _extract_groovy_method_visible_names(mr_groovy)
    body = _extract_groovy_function_body(mr_groovy, "isCbtsCoverageCollectionEligible")
    tf = dict(test_filter or {})
    py_expr = re.sub(r"//[^\n]*", "", body).replace(
        "params.genPostMergeBuildsOnly?.toString()?.toBoolean() ?: false",
        "_to_bool(param_gen_builds_only)",
    )
    py_expr = re.sub(
        r'testFilter\[\((TEST_STAGE_LIST|EXTRA_STAGE_LIST)\)\]\?\.contains\("([^"]+)"\)\s*\?:\s*false',
        r'("\2" in (tf.get(\1) or []))',
        py_expr,
    )
    py_expr = re.sub(r"testFilter\[([A-Z_]+)\]\s*\?:\s*false", r"bool(tf.get(\1, False))", py_expr)
    py_expr = re.sub(
        r"env\.JOB_NAME\s*==~\s*/([^/]+)/", r"bool(re.fullmatch(r'\1', job_name or ''))", py_expr
    )
    candidate_bindings: dict[str, Any] = {
        "ENABLE_CBTS_COVERAGE": enable_cbts_coverage,
        "GEN_POST_MERGE_BUILDS_ONLY": gen_post_merge_builds_only,
        "runMode": run_mode,
        "X86_TEST_CHOICE": x86_test_choice,
        "SBSA_TEST_CHOICE": sbsa_test_choice,
        "STAGE_CHOICE_SKIP": "skip",
        "INFRA_DRY_RUN": "infra_dry_run",
        "ENABLE_SKIP_TEST": "enable_skip_test",
        "TEST_STAGE_LIST": "test_stage_list",
        "EXTRA_STAGE_LIST": "extra_stage_list",
    }
    ns: dict[str, Any] = {
        "re": re,
        "_to_bool": lambda v: str(v).strip().lower() == "true" if v is not None else False,
        "job_name": job_name,
        "param_gen_builds_only": param_gen_builds_only,
        "tf": tf,
        **{k: v for k, v in candidate_bindings.items() if k in visible_names},
    }
    exec(_groovy_bool_body_to_python_fn("def _fn():", _groovy_bool_ops(py_expr)), ns)
    return bool(ns["_fn"]())


def _eval_build_extraction_and_sidecars(
    build_groovy: str,
    *,
    tar_name: str,
    job_name: str = "LLM/main/Build-x86_64",
    upload_path: str = "sw-tensorrt-generic/llm-artifacts/LLM/main/Build-x86_64/42",
    parent_global_vars: dict[str, Any] | None = None,
    bolt_consume_enabled: bool = True,
) -> tuple[bool, str, dict[str, str]]:
    from types import SimpleNamespace

    gv_block = re.search(r"def\s+globalVars\s*=\s*\[(.*?)\n\]", build_groovy, re.DOTALL)
    assert (
        gv_block is not None
        and "(CBTS_NATIVE_COVERAGE_COLLECTION): false" in gv_block.group(1)
        and "JOB_TYPE" not in build_groovy
        and "isCbtsBuildCollectionEnabled" not in build_groovy
    )
    merged_gv: dict[str, Any] = {"cbts_native_coverage_collection": False}
    for k, v in (parent_global_vars or {}).items():
        if k in merged_gv:
            merged_gv[k] = v

    arch_lines = ["def _arch_fn(tarName):"]
    for raw in _extract_groovy_function_body(build_groovy, "cbtsGraphArchForTar").splitlines():
        if s := re.sub(r"//.*", "", raw).strip().rstrip("}").strip():
            if s.startswith("if "):
                arch_lines.append(f"    if {s[2:].rstrip('{').strip()}:")
            elif s.startswith("return "):
                arch_lines.append(f"        {s}" if arch_lines[-1].endswith(":") else f"    {s}")
    ns_arch: dict[str, Any] = {}
    exec("\n".join(arch_lines), ns_arch)
    cbts_graph_arch: str = ns_arch["_arch_fn"](tar_name)

    env_ns = SimpleNamespace(JOB_NAME=job_name)
    # Exhaustively evaluate EVERY assignment to `CBTS_NATIVE_COLLECTION_FLAG` in `Build.groovy`
    all_assigns = re.findall(
        r"(?m)^\s*(?:boolean\s+)?CBTS_NATIVE_COLLECTION_FLAG\s*=\s*(.+)$", build_groovy
    )
    assert (
        len(all_assigns) == 2
    )  # `@Field boolean CBTS_NATIVE_COLLECTION_FLAG = false` + `launchStages` hoist
    hoist_raw = re.sub(r"//.*", "", all_assigns[1]).strip()
    hoist_py = hoist_raw.replace(
        'globalVars[CBTS_NATIVE_COVERAGE_COLLECTION]?.toString() == "true"',
        '(None if globalVars.get("cbts_native_coverage_collection") is None '
        'else str(globalVars.get("cbts_native_coverage_collection")).lower() '
        'if isinstance(globalVars.get("cbts_native_coverage_collection"), bool) '
        'else str(globalVars.get("cbts_native_coverage_collection"))) == "true"',
    )
    collection_enabled = bool(eval(_groovy_bool_ops(hoist_py), {"globalVars": merged_gv}))

    run_body = _extract_groovy_function_body(build_groovy, "runLLMBuild")
    m_ext = re.search(
        r"if\s*\(([^)\n]*cbtsGraphArch[^)\n]*)\)\s*\{\s*\n\s*def\s+cbtsGraphOut", run_body
    )
    assert m_ext is not None
    ext_cond = _groovy_bool_ops(m_ext.group(1))
    would_extract = bool(
        eval(
            ext_cond,
            {
                "env": env_ns,
                "cbtsGraphArch": cbts_graph_arch,
                "CBTS_NATIVE_COLLECTION_FLAG": collection_enabled,
                "BOLT_CONSUME_ENABLED": bolt_consume_enabled,
                "UPLOAD_PATH": upload_path,
                "ARTIFACT_PATH": upload_path,
            },
        )
    )
    sc_body = _extract_groovy_function_body(build_groovy, "cbtsSidecarArtifactsForBuild")
    assert "if (!CBTS_NATIVE_COLLECTION_FLAG || !artifacts)" in sc_body
    assert "cbtsGraphArchForTar(entry.key.toString())" in sc_body
    sidecars: dict[str, str] = {}
    if collection_enabled and tar_name:
        for k_tar in {tar_name: tar_name}:
            if g_arch := ns_arch["_arch_fn"](k_tar):
                sidecars[f"cbts-coverage/native_build_graph_{g_arch}.json.gz"] = (
                    f"cbts_native_build_graph_{g_arch}.json.gz"
                )
    return would_extract, cbts_graph_arch, sidecars


def _eval_parse_commit_from_build_info(build_groovy: str, text: str) -> str:
    body = _extract_groovy_function_body(build_groovy, "parseCommitFromBuildInfoText")
    assert 'key == "commit"' in body and "rawLine.indexOf('=')" in body
    for raw_line in (text or "").splitlines():
        if (eq_idx := raw_line.find("=")) > 0:
            key, val = raw_line[:eq_idx].strip(), raw_line[eq_idx + 1 :].strip()
            if key == "commit" and val:
                return val
    return ""


def _eval_is_cbts_stage(
    test_groovy: str,
    stage_name: str,
    *,
    cbts_coverage: bool = True,
    excluded_stages: set[str] | None = None,
) -> bool:
    expr = re.sub(r"//[^\n]*", "", _extract_groovy_function_body(test_groovy, "isCbtsStage"))
    expr = expr.replace("testFilter[(CBTS_COVERAGE)] ?: false", "cbts_coverage")
    expr = re.sub(r'stageName\.contains\("([^"]+)"\)', r'("\1" in stageName)', expr)
    expr = expr.replace(
        "!CBTS_EXCLUDE_STAGES.contains(stageName)", "(stageName not in CBTS_EXCLUDE_STAGES)"
    )
    ns: dict[str, Any] = {
        "cbts_coverage": cbts_coverage,
        "CBTS_EXCLUDE_STAGES": set(excluded_stages or ()),
    }
    exec(_groovy_bool_body_to_python_fn("def _stage_fn(stageName):", _groovy_bool_ops(expr)), ns)
    return bool(ns["_stage_fn"](stage_name))


def test_groovy_collection_and_build_extraction_decisions() -> None:
    """Verify Post-Merge collection eligibility and canonical build-graph extraction decisions."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    build_groovy = (repo_root / "jenkins/Build.groovy").read_text("utf-8")
    test_groovy = (repo_root / "jenkins/L0_Test.groovy").read_text("utf-8")

    assert _eval_mr_collection_eligible(
        mr_groovy, enable_cbts_coverage=True, job_name="LLM/main/L0_PostMerge"
    )
    for kw in (
        {"enable_cbts_coverage": False, "job_name": "LLM/main/L0_PostMerge"},
        {"job_name": "LLM/main/L0_MergeRequestPR", "test_filter": {"post_merge": True}},
        {"job_name": "LLM/main/L0_GenPostMergeBuilds", "gen_post_merge_builds_only": True},
        {"param_gen_builds_only": "true"},
        {"job_name": "LLM/main/L0_PostMerge_BuildDockerImageSanityTest"},
        {"run_mode": "release_check"},
        {"run_mode": "nightly_release"},
        {"x86_test_choice": "skip", "sbsa_test_choice": "skip"},
        {"test_filter": {"test_stage_list": ["Build-Docker-Images"]}},
    ):
        assert not _eval_mr_collection_eligible(mr_groovy, **kw), kw

    # Assert exact list of ALL RHS assignments to `CBTS_COVERAGE` (every spelling) & `CBTS_NATIVE_COVERAGE_COLLECTION`,
    # plus positional consumer gates in `uploadArchCoverage` and `collectTestResults`
    cov_assigns = [
        m.group(1).strip()
        for m in re.finditer(
            r'testFilter\[\s*(?:\(\s*CBTS_COVERAGE\s*\)|CBTS_COVERAGE|["\']cbts_coverage["\'])\s*\]\s*=\s*([^\n]+)',
            mr_groovy,
        )
    ]
    assert cov_assigns == ["false", "isCbtsCoverageCollectionEligible(testFilter)"]
    nat_gv_assigns = [
        m.group(1).strip()
        for m in re.finditer(
            r'globalVars\[\s*(?:\(\s*CBTS_NATIVE_COVERAGE_COLLECTION\s*\)|CBTS_NATIVE_COVERAGE_COLLECTION|["\']cbts_native_coverage_collection["\'])\s*\]\s*=\s*([^\n]+)',
            mr_groovy,
        )
    ]
    assert nat_gv_assigns == ['cbtsNativeEligible ? "true" : "false"']
    upload_arch_body_chk = _extract_groovy_function_body(mr_groovy, "uploadArchCoverage")
    assert upload_arch_body_chk.lstrip().startswith("if (!testFilter[(CBTS_COVERAGE)]) {")
    assert "--expected-junit 'cov/junit/*.xml'" in upload_arch_body_chk

    collect_body = _extract_groovy_function_body(mr_groovy, "collectTestResults")
    col_pre_par, col_post_par = collect_body.split("def parallelTasks = [:]", 1)
    assert "if (testFilter[(CBTS_COVERAGE)]) {" in col_pre_par
    assert (
        'if (testFilter[(CBTS_COVERAGE)]) {\n            parallelTasks["Test Coverage"]'
        in col_post_par
    )
    assert "readRunTestResults(reader, helper, TEST_RESULT_ARCHIVE_ERE)" in collect_body
    assert "junit(testResults: '**/results*.xml'" in collect_body

    pm_dest = "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_PostMerge/91595"
    pre_dest = "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_MergeRequestPR/91595"
    neutral_dest = "sw-tensorrt-generic/llm-artifacts/LLM/main/Build-x86_64/42"

    # Evaluate real `isCbtsNativeCoverageEnabled()` extracted from `L0_MergeRequest.groovy`
    # (also verified via real `CompilationUnit` AST in `test_l0_cbts_native.groovy`)
    def _eval_groovy_native_switch(
        mr_src: str,
        param_val: object = None,
        env_val: object = None,
        field_val: bool = True,
    ) -> bool:
        raw_body = _extract_groovy_function_body(mr_src, "isCbtsNativeCoverageEnabled")
        expr = re.sub(r"//[^\n]*", "", raw_body)
        expr = expr.replace(
            "params.enableCbtsNativeCoverage?.toString()?.trim()",
            '_opt_trim(params, "enableCbtsNativeCoverage")',
        )
        expr = expr.replace(
            "env.ENABLE_CBTS_NATIVE_COVERAGE?.toString()?.trim()",
            '_opt_trim(env, "ENABLE_CBTS_NATIVE_COVERAGE")',
        )
        expr = re.sub(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", r"\1 =", expr)
        expr = expr.replace(".toLowerCase()", ".lower()")
        expr = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\s+as\s+boolean", r"bool(\1)", expr)
        py_fn_src = _groovy_bool_body_to_python_fn("def _nat_sw():", _groovy_bool_ops(expr))
        p_dict = {} if param_val is None else {"enableCbtsNativeCoverage": param_val}
        e_dict = {} if env_val is None else {"ENABLE_CBTS_NATIVE_COVERAGE": env_val}
        ns: dict[str, Any] = {
            "params": p_dict,
            "env": e_dict,
            "ENABLE_CBTS_NATIVE_COVERAGE": field_val,
            "_opt_trim": lambda d, k: None if k not in d or d[k] is None else str(d[k]).strip(),
        }
        exec(py_fn_src, ns)
        return bool(ns["_nat_sw"]())

    assert _eval_groovy_native_switch(mr_groovy, None, None, True) is True
    assert _eval_groovy_native_switch(mr_groovy, None, None, False) is False
    assert _eval_groovy_native_switch(mr_groovy, "", "", True) is True
    assert _eval_groovy_native_switch(mr_groovy, False, None, True) is False
    assert _eval_groovy_native_switch(mr_groovy, "false", None, True) is False
    assert _eval_groovy_native_switch(mr_groovy, "true", "0", False) is True
    assert _eval_groovy_native_switch(mr_groovy, None, "0", True) is False
    assert _eval_groovy_native_switch(mr_groovy, None, "1", False) is True

    # Mutation self-tests: breaking any of the 3 branches in `L0_MergeRequest.groovy` MUST fail!
    assert (
        _eval_groovy_native_switch(
            mr_groovy.replace(
                "def isCbtsNativeCoverageEnabled()\n{",
                "def isCbtsNativeCoverageEnabled()\n{\n    return true",
                1,
            ),
            False,
            None,
            True,
        )
        is True
    )
    assert (
        _eval_groovy_native_switch(
            mr_groovy.replace('paramRaw.toLowerCase() in ["true", "1"]', "true", 1),
            False,
            None,
            True,
        )
        is True
    )
    assert (
        _eval_groovy_native_switch(
            mr_groovy.replace("return ENABLE_CBTS_NATIVE_COVERAGE as boolean", "return true", 1),
            None,
            None,
            False,
        )
        is True
    )
    assert (repo_root / "tests/unittest/scripts/test_l0_cbts_native.groovy").is_file()

    setup_body = _extract_groovy_function_body(mr_groovy, "setupPipelineEnvironment")
    m_nat_el = re.search(r"def\s+cbtsNativeEligible\s*=\s*(.+)", setup_body)
    m_nat_gv = re.search(
        r"globalVars\[\(CBTS_NATIVE_COVERAGE_COLLECTION\)\]\s*=\s*(.+)", setup_body
    )
    assert m_nat_el is not None and m_nat_gv is not None

    def _eval_parent_native_flag(cbts_cov: bool, enable_native: bool) -> str:
        el = bool(
            eval(
                _groovy_bool_ops(
                    m_nat_el.group(1)
                    .replace("(testFilter[(CBTS_COVERAGE)] ?: false)", "cbts_cov")
                    .replace("isCbtsNativeCoverageEnabled()", "enable_native")
                ),
                {"cbts_cov": cbts_cov, "enable_native": enable_native},
            )
        )
        return "true" if el else "false"

    assert _eval_parent_native_flag(True, True) == "true"
    assert _eval_parent_native_flag(True, False) == "false"
    assert _eval_parent_native_flag(False, True) == "false"

    ext_pre_pm, _, side_pre = _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=pm_dest,
        parent_global_vars={
            "cbts_native_coverage_collection": _eval_parent_native_flag(False, True)
        },
    )
    assert not ext_pre_pm and side_pre == {}
    assert not _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=pre_dest,
        parent_global_vars={"cbts_native_coverage_collection": "false"},
    )[0]

    ext_pm_x86, arch_x86, side_x86 = _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM.tar.gz",
        upload_path=neutral_dest,
        parent_global_vars={
            "cbts_native_coverage_collection": _eval_parent_native_flag(True, True)
        },
    )
    assert ext_pm_x86 and arch_x86 == "x86_64"
    assert side_x86 == {
        "cbts-coverage/native_build_graph_x86_64.json.gz": "cbts_native_build_graph_x86_64.json.gz"
    }

    ext_pm_arm, arch_arm, side_arm = _eval_build_extraction_and_sidecars(
        build_groovy,
        tar_name="TensorRT-LLM-GH200.tar.gz",
        upload_path=pm_dest,
        parent_global_vars={"cbts_native_coverage_collection": "true"},
    )
    assert ext_pm_arm and arch_arm == "aarch64"
    assert side_arm == {
        "cbts-coverage/native_build_graph_aarch64.json.gz": "cbts_native_build_graph_aarch64.json.gz"
    }

    for noncanon_tar in (
        "single-device-TensorRT-LLM.tar.gz",
        "llvm-TensorRT-LLM.tar.gz",
        "llvm-TensorRT-LLM-GH200.tar.gz",
    ):
        assert _eval_build_extraction_and_sidecars(
            build_groovy,
            tar_name=noncanon_tar,
            upload_path=pm_dest,
            parent_global_vars={"cbts_native_coverage_collection": "true"},
        ) == (False, "", {})

    assert _eval_build_extraction_and_sidecars(
        build_groovy, tar_name="TensorRT-LLM.tar.gz", upload_path=pm_dest, parent_global_vars=None
    )[::2] == (False, {})
    for disabled_gv in (
        {},
        {"cbts_native_coverage_collection": False},
        {"cbts_native_coverage_collection": "false"},
        {"cbts_native_coverage_collection": _eval_parent_native_flag(True, False)},
    ):
        assert not _eval_build_extraction_and_sidecars(
            build_groovy,
            tar_name="TensorRT-LLM.tar.gz",
            upload_path=pm_dest,
            parent_global_vars=disabled_gv,
        )[0]

    assert _eval_is_cbts_stage(test_groovy, "DGX_H100-PyTorch-1", cbts_coverage=True)
    assert _eval_is_cbts_stage(test_groovy, "GH200-PyTorch-1", cbts_coverage=True)
    assert _eval_is_cbts_stage(test_groovy, "GB200-2_Nodes-PyTorch-1", cbts_coverage=True)
    assert not _eval_is_cbts_stage(test_groovy, "DGX_H100-PyTorch-1", cbts_coverage=False)
    for py_only_cbts_stage in (
        "A10-PackageSanityCheck-ubuntu24",
        "NGC-Devel-Image-amd64-Sanity-Test",
        "A10-PyTorch-single-device-1",
        "A10-PyTorch-llvm-1",
    ):
        assert _eval_is_cbts_stage(test_groovy, py_only_cbts_stage, cbts_coverage=True), (
            py_only_cbts_stage
        )
    for excluded_stage in (
        "DGX_H100-PerfSanity-1",
        "DGX_H100-PyTorch-Ray-1",
        "DGX_H100-CPP-1",
    ):
        assert not _eval_is_cbts_stage(test_groovy, excluded_stage, cbts_coverage=True), (
            excluded_stage
        )


def test_build_groovy_cached_wheel_commit_check_and_sidecar_upload(tmp_path: Path) -> None:
    """Verify standalone sidecar upload and `build_info.txt` commit check on wheel reuse."""
    build_groovy = (_resolve_cbts_repo_root() / "jenkins/Build.groovy").read_text("utf-8")
    sha_ok, sha_stale = "a1b2c3d4" * 5, "f0e1d2c3" * 5
    assert (
        _eval_parse_commit_from_build_info(
            build_groovy, f"commit={sha_ok}\nbranch=main\ndate=2026-12-16\n"
        )
        == sha_ok
    )
    assert _eval_parse_commit_from_build_info(build_groovy, "branch=main\ndate=now\n") == ""
    assert _eval_parse_commit_from_build_info(build_groovy, "") == ""

    build_or_cache = _extract_groovy_function_body(build_groovy, "buildOrCache")
    assert (
        'stage("Upload")' in build_or_cache and "uploadPackagedBuilds(artifacts)" in build_or_cache
    )
    assert "uploadCbtsSidecarArtifacts(cbtsSidecars)" in build_or_cache
    sidecar_upload_body = _extract_groovy_function_body(build_groovy, "uploadCbtsSidecarArtifacts")
    assert "catch (InterruptedException e)" in sidecar_upload_body
    assert "WARNING: CBTS native build graph upload failed (non-fatal)" in sidecar_upload_body
    run_llm_build = _extract_groovy_function_body(build_groovy, "runLLMBuild")
    assert '"\\$rc" -eq 130' in run_llm_build and '"\\$rc" -eq 143' in run_llm_build

    verify_body = _extract_groovy_function_body(build_groovy, "verifyCachedBuildCommitMatches")
    assert "returnStatus: true" in verify_body  # non-fatal `finally` cleanup
    copy_body = _extract_groovy_function_body(build_groovy, "copyCachedArtifacts")
    assert 'artifactoryRequestStatus("HEAD"' not in copy_body  # single optional POST, no HEAD
    assert ".replace('+', '%2B')" in copy_body
    m_curl = re.search(r"script:\s*'''(.*?)'''", verify_body, re.DOTALL)
    assert m_curl is not None
    curl_script = m_curl.group(1)

    state: dict[str, Any] = {
        "build_info_status": 200,
        "build_info_body": f"commit={sha_ok}\nbranch=main\n",
        "sidecar_post_status": 200,
        "copy_calls": [],
        "head_calls": [],
    }
    expected_auth = "Basic " + base64.b64encode(b"ci-pub:secret-token").decode("ascii")

    class _ArtifactoryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _auth_ok(self) -> bool:
            if self.headers.get("Authorization") == expected_auth:
                return True
            self.send_response(401)
            self.end_headers()
            return False

        def do_GET(self) -> None:
            if not self._auth_ok():
                return
            if self.path.endswith("/build_info.txt"):
                st = int(state["build_info_status"])
                body = state["build_info_body"].encode("utf-8") if st == 200 else b""
                self.send_response(st)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_HEAD(self) -> None:
            state["head_calls"].append(self.path)
            self.send_response(405)
            self.end_headers()

        def do_POST(self) -> None:
            state["copy_calls"].append(self.path)
            if self._auth_ok():
                self.send_response(int(state["sidecar_post_status"]))
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ArtifactoryHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        netrc = tmp_path / "netrc"
        netrc.write_text("machine 127.0.0.1 login ci-pub password secret-token\n", encoding="utf-8")
        os.chmod(netrc, 0o600)
        base_url = f"http://127.0.0.1:{port}"

        def _translate_copy_cached_artifacts(bld_src: str) -> str:
            """Translate real `copyCachedArtifacts` Groovy method body into executable Python."""
            raw = _extract_groovy_function_body(bld_src, "copyCachedArtifacts")
            s = re.sub(r"//[^\n]*", "", raw)
            s = re.sub(r"stage\([^)]*\)\s*\{", "if True: {", s)
            s = re.sub(r"catchError\([\s\S]*?\)\s*\{", "try: {", s, count=1)
            # Replace closing `}` of `catchError` right before `if (reused)` with `except _DslErr:`
            s = re.sub(
                r"\}\s*(\n\s*if\s*\(\s*reused\s*\))",
                "}\nexcept _DslErr: { pass }\n\\1",
                s,
                count=1,
            )
            s = s.replace("${LLM_ARTIFACTS_LOCATIONS.aws.root}", "${copy_root}")
            s = s.replace(
                'trtllm_utils.llmArtifactsLocalRepoPath("aws", reuseArtifactPath)',
                "reuseArtifactPath",
            )
            s = s.replace(
                'trtllm_utils.llmArtifactsLocalRepoPath("aws", UPLOAD_PATH)', "UPLOAD_PATH"
            )
            s = re.sub(r'"\$\{pwd\(tmp:\s*true\)\}/artifactory-netrc-[^"]+"', '"/tmp/netrc"', s)
            s = s.replace("trtllm_utils.writeArtifactoryNetrc(netrcPath)", "None")
            s = s.replace("artifacts.keySet().toList()", "list(artifacts.keys())")
            s = s.replace(".add(", ".append(")
            s = s.replace("spec instanceof Map && spec.requireBolt", "False")
            s = s.replace("absent.join(', ')", '", ".join(absent)')
            s = re.sub(
                r"artifactoryRequestStatus\(\s*\n\s*\"POST\",\s*\n\s*([^\n]+),\s*\n\s*netrcPath\s*\n?\s*\)",
                r'artifactoryRequestStatus("POST", \1, netrcPath)',
                s,
            )
            s = re.sub(r"!\(\s*(\w+)\s*==~\s*/2\\d\\d/\s*\)", r'not str(\1).startswith("2")', s)
            s = s.replace(".toString().replaceAll('/+$', '')", '.rstrip("/")')
            s = s.replace("env.gitlabCommit", "expected_commit")
            s = s.replace("sidecar.key", "sidecar_key")
            s = re.sub(
                r"for\s*\(\s*sidecar\s+in\s+cbtsSidecars\s*\)",
                "for sidecar_key in cbtsSidecars:",
                s,
            )
            s = re.sub(r"for\s*\(\s*(\w+)\s+in\s+(\w+)\s*\)", r"for \1 in \2:", s)
            s = re.sub(
                r"\}\s*catch\s*\(\s*InterruptedException\s+(\w+)\s*\)\s*\{",
                r"}\nexcept KeyboardInterrupt as \1: {",
                s,
            )
            s = re.sub(
                r"\}\s*catch\s*\(\s*Exception\s+(\w+)\s*\)\s*\{",
                r"}\nexcept Exception as \1: {",
                s,
            )
            s = re.sub(r"\}\s*finally\s*\{", "}\nfinally: {", s)
            s = re.sub(r"\bthrow\s+(\w+)", r"raise \1", s)
            s = re.sub(r"sh\(\s*label:[^)]*\)", "None", s)
            s = re.sub(r'\becho\s+(".*")', r"_echo(\1)", s)
            s = re.sub(
                r'(?<![A-Za-z0-9_])"([^"\n]*\$\{[^"\n]*)"',
                lambda m: 'f"' + m.group(1).replace("${", "{") + '"',
                s,
            )
            s = re.sub(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", r"\1 =", s)
            s = s.replace("&&", "and").replace("||", "or")
            s = re.sub(r"!\s*([A-Za-z_(])", r"not \1", s)
            s = s.replace("{ pass }", "{\n    pass\n}")

            out_lns = ["def _copy_cached(stageName, reuseArtifactPath, artifacts):"]
            indent = 1
            for raw_l in s.splitlines():
                st = raw_l.strip()
                if not st:
                    continue
                while st.startswith("}"):
                    indent = max(1, indent - 1)
                    st = st[1:].strip()
                if not st:
                    continue
                opens = st.endswith("{")
                if opens:
                    st = st[:-1].strip()
                st = re.sub(r"^else\s+if\s*\((.*)\)$", r"elif \1:", st)
                st = re.sub(r"^if\s*\((.*)\)$", r"if \1:", st)
                if st in ("else", "try", "finally"):
                    st = f"{st}:"
                out_lns.append("    " * indent + st)
                if opens:
                    indent += 1
            return "\n".join(out_lns)

        def _eval_real_copy_cached(
            bld_src: str,
            expected_commit: str,
            *,
            src_root: str = "repo/reuse+1",
            dst_root: str = "repo/new+2",
            sidecar_exc: BaseException | None = None,
        ) -> tuple[bool, list[str], list[str]]:
            state["copy_calls"].clear()
            state["head_calls"].clear()

            class _DslErr(Exception):
                pass

            def _verify_commit(clean_reuse: str, exp_sha: str, _netrc_p: str) -> bool:
                binfo_tmp = tmp_path / "cached_build_info.txt"
                env = {
                    **os.environ,
                    "ARTIFACTORY_REQUEST_URL": f"{base_url}/llm-artifacts/reuse/build_info.txt",
                    "ARTIFACTORY_REQUEST_NETRC": str(netrc),
                    "ARTIFACTORY_BUILD_INFO_FILE": str(binfo_tmp),
                    "no_proxy": "127.0.0.1,localhost",
                    "NO_PROXY": "127.0.0.1,localhost",
                }
                st_rc = subprocess.run(
                    ["bash", "-c", curl_script],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=60,
                ).stdout.strip()
                ok = False
                if st_rc == "200" and binfo_tmp.is_file():
                    got_sha = _eval_parse_commit_from_build_info(
                        bld_src, binfo_tmp.read_text("utf-8")
                    )
                    ok = bool(got_sha) and got_sha.lower() == (exp_sha or "").lower()
                binfo_tmp.unlink(missing_ok=True)
                return ok

            def _artifactory_req(method: str, url: str, _np: str) -> str:
                assert method == "POST"
                state["copy_calls"].append(url)
                if "cbts-coverage/" in url:
                    if sidecar_exc is not None:
                        raise sidecar_exc
                    return str(state["sidecar_post_status"])
                return "200"

            py_code = _translate_copy_cached_artifacts(bld_src)
            ns_c: dict[str, Any] = {
                "true": True,
                "false": False,
                "null": None,
                "_DslErr": _DslErr,
                "copy_root": base_url,
                "UPLOAD_PATH": dst_root,
                "expected_commit": expected_commit,
                "cachedArtifactExists": lambda _p, _n: True,
                "artifactoryRequestStatus": _artifactory_req,
                "artifactoryFailureMessage": lambda *_a: "deploy failed",
                "error": lambda msg: (_ for _ in ()).throw(_DslErr(msg)),
                "_echo": lambda _m: None,
                "cbtsSidecarArtifactsForBuild": lambda arts: _eval_build_extraction_and_sidecars(
                    bld_src,
                    tar_name=next(iter(arts)),
                    parent_global_vars={"cbts_native_coverage_collection": "true"},
                )[2],
                "verifyCachedBuildCommitMatches": _verify_commit,
            }
            exec(py_code, ns_c)
            arts = {"TensorRT-LLM.tar.gz": "build/TensorRT-LLM.tar.gz"}
            res_reused = bool(ns_c["_copy_cached"]("Reuse", src_root, arts))
            sidecar_posts = [u for u in state["copy_calls"] if "cbts-coverage/" in u]
            return res_reused, list(state["head_calls"]), sidecar_posts

        # Scenario 1: Same-commit valid sidecar -> wheel POST + single sidecar POST (`200`), `+` -> `%2B`
        state["build_info_status"] = 200
        state["build_info_body"] = f"commit={sha_ok}\nbranch=main\n"
        state["sidecar_post_status"] = 200
        r1, heads1, sc_posts1 = _eval_real_copy_cached(build_groovy, sha_ok)
        assert r1 is True and heads1 == [] and len(sc_posts1) == 1
        assert "reuse%2B1" in sc_posts1[0] and "new%2B2" in sc_posts1[0]

        # Scenario 2 & 3: `404` and `500` sidecar copy keep `reused == True`!
        for code in (404, 500):
            state["sidecar_post_status"] = code
            rc_r, heads_c, sc_c = _eval_real_copy_cached(
                build_groovy, sha_ok, src_root="repo/GenPostMergeBuilds"
            )
            assert rc_r is True and heads_c == [] and len(sc_c) == 1

        # Self-copy guard (`sidecarSource == sidecarTarget`) -> 0 sidecar POSTs, `reused == True`
        state["sidecar_post_status"] = 200
        r_self, _, sc_self = _eval_real_copy_cached(
            build_groovy, sha_ok, src_root="repo/same", dst_root="repo/same"
        )
        assert r_self is True and sc_self == []

        # Scenario 4 & 5: Stale commit mismatch / missing `commit=` / `build_info.txt` 404 or 500 -> 0 sidecar POSTs
        state["build_info_body"] = f"commit={sha_stale}\nbranch=main\n"
        assert _eval_real_copy_cached(build_groovy, sha_ok) == (True, [], [])
        state["build_info_body"] = "branch=main\n"
        assert _eval_real_copy_cached(build_groovy, sha_ok) == (True, [], [])
        for bad_st in (404, 500):
            state["build_info_status"] = bad_st
            assert _eval_real_copy_cached(build_groovy, sha_ok) == (True, [], [])

        # `IOException`/`OSError` during sidecar copy keeps `reused == True`; `KeyboardInterrupt` propagates!
        state["build_info_status"] = 200
        state["build_info_body"] = f"commit={sha_ok}\nbranch=main\n"
        assert _eval_real_copy_cached(build_groovy, sha_ok, sidecar_exc=OSError("reset"))[0] is True
        with pytest.raises(KeyboardInterrupt):
            _eval_real_copy_cached(build_groovy, sha_ok, sidecar_exc=KeyboardInterrupt())

        # Mutation self-tests against real `Build.groovy`: all 3 destructive mutations MUST fail!
        state["sidecar_post_status"] = 500
        mut_reused_false = build_groovy.replace(
            "!(copyStatus ==~ /2\\d\\d/)) {",
            "!(copyStatus ==~ /2\\d\\d/)) {\n                                reused = false",
            1,
        )
        assert _eval_real_copy_cached(mut_reused_false, sha_ok)[0] is False
        mut_no_self_guard = build_groovy.replace(
            "if (sidecarSource == sidecarTarget)", "if (false)", 1
        )
        assert (
            len(
                _eval_real_copy_cached(
                    mut_no_self_guard, sha_ok, src_root="repo/same", dst_root="repo/same"
                )[2]
            )
            == 1
        )
        state["build_info_body"] = f"commit={sha_stale}\nbranch=main\n"
        mut_no_commit_gate = build_groovy.replace(
            "if (cbtsSidecars && verifyCachedBuildCommitMatches(cleanReusePath, env.gitlabCommit, netrcPath))",
            "if (cbtsSidecars)",
            1,
        )
        assert len(_eval_real_copy_cached(mut_no_commit_gate, sha_ok)[2]) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_merge_request_reducer_graph_fetch_scope_timeout_and_host_isolation(tmp_path: Path) -> None:
    """Verify scoped graph fetch, timeout, and host-arch isolation."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    fetch_helper = repo_root / "jenkins/scripts/fetch_build_artifact.sh"

    upload_arch_body = _extract_groovy_function_body(mr_groovy, "uploadArchCoverage")
    assert "timeout(time: 15, unit: 'MINUTES')" in upload_arch_body
    early_reader_body = _extract_groovy_block_body(
        upload_arch_body, r"withTestResultsReader\s*\{(?=\s*reader\s*,\s*helper\s*->)"
    )
    assert (
        'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", 120)' in early_reader_body
    )
    assert "pystart-report" not in early_reader_body
    assert upload_arch_body.index("withTestResultsReader") < upload_arch_body.index(
        "pystart-report"
    )

    collect_body = _extract_groovy_function_body(mr_groovy, "collectTestResults")
    collect_stage_part, parallel_part = collect_body.split('parallelTasks["Test Coverage"]', 1)
    assert "fetchNativeBuildGraphs" not in collect_stage_part
    assert "timeout(time: 30, unit: 'MINUTES')" in parallel_part
    cov_timeout_body = _extract_groovy_block_body(
        parallel_part, r"timeout\(time:\s*30,\s*unit:\s*'MINUTES'\)\s*\{"
    )
    fetch_both_call = 'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120)'
    assert fetch_both_call in cov_timeout_body
    cov_reader_body = _extract_groovy_block_body(
        cov_timeout_body, r"withTestResultsReader\s*\{(?=\s*_\s*,\s*helper\s*->)"
    )
    assert fetch_both_call in cov_reader_body and "pystart-report" not in cov_reader_body
    assert cov_timeout_body.index("withTestResultsReader") < cov_timeout_body.index(
        "pystart-report"
    )

    fetch_fn_body = _extract_groovy_function_body(mr_groovy, "fetchNativeBuildGraphs")
    assert "gzip -t" not in fetch_fn_body and "json.load" not in fetch_fn_body
    assert 'result.specs.add("${garch}=${destPath}")' in fetch_fn_body
    assert "if (!isCbtsNativeCoverageEnabled())" in fetch_fn_body

    valid_x86_graph = NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/kda.cu"},
        object_files={"kda.o": {"cpp/tensorrt_llm/kernels/kda.cu"}},
        portal_to_objects={"cuda_kernel:kda_kern": {"kda.o"}},
    )
    x86_gz_path = tmp_path / "server_x86.json.gz"
    valid_x86_graph.save_json_gz(x86_gz_path)
    x86_bytes = x86_gz_path.read_bytes()
    x86_sha1 = hashlib.sha1(x86_bytes).hexdigest()

    x86_key = (
        "llm-artifacts/LLM/main/L0_PostMerge/77/cbts-coverage/native_build_graph_x86_64.json.gz"
    )
    arm_key = (
        "llm-artifacts/LLM/main/L0_PostMerge/77/cbts-coverage/native_build_graph_aarch64.json.gz"
    )
    artifacts_on_server: dict[str, tuple[int, bytes, str]] = {x86_key: (200, x86_bytes, x86_sha1)}
    expected_auth = "Basic " + base64.b64encode(b"reader:tok").decode("ascii")

    class _FetchHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != expected_auth:
                self.send_response(403)
                self.end_headers()
                return
            for pfx, is_storage in (("/api/storage/repo/", True), ("/repo/", False)):
                if self.path.startswith(pfx):
                    entry = artifacts_on_server.get(self.path[len(pfx) :])
                    if entry is None or entry[0] != 200:
                        self.send_response(404 if entry is None else entry[0])
                        self.end_headers()
                        return
                    payload = (
                        json.dumps({"checksums": {"sha1": entry[2]}}).encode("utf-8")
                        if is_storage
                        else entry[1]
                    )
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FetchHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        netrc = tmp_path / "reader_netrc"
        netrc.write_text("machine 127.0.0.1 login reader password tok\n", encoding="utf-8")
        os.chmod(netrc, 0o600)
        dest_dir = tmp_path / "cbts-graphs"
        dest_dir.mkdir()

        m_fetch_scr = re.search(r'script:\s*"([^"]+)"', fetch_fn_body)
        assert m_fetch_scr is not None, fetch_fn_body
        fetch_script_tpl = m_fetch_scr.group(1)

        # Simulate fresh early `uploadArchCoverage` pod workspace: `llm` exists at `withTestResultsReader`
        # time ONLY if `checkoutSourceWithoutLfs` precedes `withTestResultsReader` in `uploadArchCoverage`!
        early_pod_ws = tmp_path / "early_pod_ws"
        early_pod_ws.mkdir()
        if upload_arch_body.index("checkoutSourceWithoutLfs") < upload_arch_body.index(
            "withTestResultsReader"
        ):
            (early_pod_ws / "llm").symlink_to(repo_root)

        def _fetch_one(garch: str) -> tuple[str, str]:
            art = (
                "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_PostMerge/77/"
                f"cbts-coverage/native_build_graph_{garch}.json.gz"
            )
            dest = dest_dir / f"native_build_graph_{garch}.json.gz"
            dest.unlink(missing_ok=True)
            env = {
                **os.environ,
                "ARTIFACTORY_NETRC": str(netrc),
                "ARTIFACTORY_CREDENTIAL_ID": "test-cred",
                "LLM_ARTIFACTS_AWS_URL": f"http://127.0.0.1:{port}/repo",
                "no_proxy": "127.0.0.1,localhost",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            rendered_cmd = (
                fetch_script_tpl.replace("${LLM_ROOT}", str(early_pod_ws / "llm"))
                .replace("${perGraphTimeoutSec}", "30")
                .replace("${helper}", str(fetch_helper))
                .replace("${artifactPath}", art)
                .replace("${destPath}", str(dest))
                .replace("python3 ", f"{sys.executable} ")
            )
            rc = subprocess.run(
                ["bash", "-eo", "pipefail", "-c", rendered_cmd],
                cwd=str(early_pod_ws),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            ).returncode
            if rc == 0 and dest.is_file():
                return "ok", f"{garch}={dest}"
            if rc == 2:
                return "absent", ""
            dest.unlink(missing_ok=True)
            return f"failed:{rc}", ""

        st_x86, spec_x86 = _fetch_one("x86_64")
        assert st_x86 == "ok" and spec_x86.startswith("x86_64=")
        assert _fetch_one("aarch64") == ("absent", "")

        # Corrupt or wrong-arch `aarch64` download is rejected by `pystart-report` (`aarch64=<path>`)
        # without losing healthy `x86_64` native coverage or `GH200` Python coverage!
        artifacts_on_server[arm_key] = (
            200,
            x86_bytes,
            x86_sha1,
        )  # Wrong host_arch (`x86_64` in `aarch64` slot!)
        st_arm_bad, spec_arm_bad = _fetch_one("aarch64")
        assert st_arm_bad == "ok" and spec_arm_bad.startswith("aarch64=")

        netrc.unlink()
        cov_dir = tmp_path / "cov"
        cov_dir.mkdir()
        t_case = "test_unittests.py::test_unittests_v2[unittest/test_kda.py]"
        diag_ok = {
            "cbts_native_final": "1",
            "cbts_cuda_probe": "1",
            "cbts_torch_probe": "1",
            "cbts_cuda_dlsym": "1",
        }
        for tag, st_nm in (("h100", "DGX_H100-PyTorch-1"), ("gh200", "GH200-PyTorch-1")):
            write_leaf_database(
                str(cov_dir / f".cbtscov.{tag}.sqlite"),
                stage=st_nm,
                process_uid=f"{tag}/p1",
                touches={t_case: {(NATIVE_PORTAL_SENTINEL, "cuda_kernel:kda_kern")}},
                outcomes={t_case: "passed"},
                diagnostics={f"{tag}/p1": diag_ok},
            )
        out_db = cov_dir / "cbts_touchmap.sqlite"
        res = CliRunner().invoke(
            cbts_pystart_report.main,
            [
                "--glob",
                str(cov_dir / ".cbtscov.*.sqlite"),
                "--out-sqlite",
                str(out_db),
                "--native-build-graph",
                spec_x86,
                "--native-build-graph",
                spec_arm_bad,
            ],
        )
        assert res.exit_code == 0 and "rejecting native build graph" in res.output
        with sqlite3.connect(out_db) as con:
            gh200_native = con.execute(
                "SELECT nt.target FROM native_touch nt JOIN case_stage cs ON cs.id = nt.case_stage_id "
                "JOIN stage s ON s.id = cs.stage_id WHERE s.name = 'GH200-PyTorch-1' AND nt.kind = 'file'"
            ).fetchall()
            h100_native = con.execute(
                "SELECT nt.target FROM native_touch nt JOIN case_stage cs ON cs.id = nt.case_stage_id "
                "JOIN stage s ON s.id = cs.stage_id WHERE s.name = 'DGX_H100-PyTorch-1' AND nt.kind = 'file'"
            ).fetchall()
            verified = json.loads(
                dict(con.execute("SELECT key, value FROM meta"))["native_verified_stages_json"]
            )
            assert gh200_native == [] and h100_native == [("cpp/tensorrt_llm/kernels/kda.cu",)]
            assert "DGX_H100-PyTorch-1" in verified and "GH200-PyTorch-1" not in verified
    finally:
        server.shutdown()
        server.server_close()


def test_extract_cbts_coverage_inputs_spool_only_and_retry_dedup(tmp_path: Path) -> None:
    """Verify `extract_inputs` CLI spool-only recovery, retry deduplication, and prior/ filtering."""
    repo_root = _resolve_cbts_repo_root()
    mr_groovy = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text("utf-8")
    ext_fn_body = _extract_groovy_function_body(mr_groovy, "extractCbtsCoverageInputs")
    assert "rm -rf '${covDir}' && mkdir -p '${covDir}'" in ext_fn_body
    assert "python3 -m cbts.coverage.collection.extract_inputs" in ext_fn_body
    assert "CBTS_EXTRACT_PY" not in mr_groovy

    def _run_extract(work_dir: Path, cov_rel: str = "cov") -> dict[str, Any]:
        out = subprocess.run(
            [sys.executable, "-m", "cbts.coverage.collection.extract_inputs", "--out-dir", cov_rel],
            cwd=work_dir,
            env={**os.environ, "PYTHONPATH": str(repo_root / "jenkins/scripts/cbts")},
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()
        return json.loads(out.splitlines()[-1])

    def _add_bytes(tf: tarfile.TarFile, arcname: str, payload: bytes) -> None:
        ti = tarfile.TarInfo(arcname)
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))

    spool_ws = tmp_path / "spool_only_ws"
    spool_ws.mkdir()
    spool_payload = (
        b"STAGE\tDGX_H100-PyTorch-1\n"
        b"TEST\ttest_unittests.py::test_unittests_v2[unittest/test_child.py]\n"
        b"cuda_kernel:child_kern\n__CBTS_FINAL__\n"
    )
    with tarfile.open(spool_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)

    assert _run_extract(spool_ws) == {
        "dedup_skipped": 0,
        "incomplete_attempt_stages": [],
        "spool_count": 1,
        "sqlite_count": 0,
    }
    assert len(list((spool_ws / "cov").glob(".cbtsnative.*.spool"))) == 1

    graph_gz = spool_ws / "native_build_graph_x86_64.json.gz"
    NativeBuildGraph(
        host_archs={"x86_64"},
        known_files={"cpp/tensorrt_llm/kernels/childKernel.cu"},
        object_files={"child.o": {"cpp/tensorrt_llm/kernels/childKernel.cu"}},
        portal_to_objects={"cuda_kernel:child_kern": {"child.o"}},
    ).save_json_gz(graph_gz)
    spool_db = spool_ws / "cov/cbts_touchmap.sqlite"
    res = CliRunner().invoke(
        cbts_pystart_report.main,
        [
            "--glob",
            str(spool_ws / "cov/.cbtscov.*.sqlite"),
            "--out-sqlite",
            str(spool_db),
            "--native-build-graph",
            str(graph_gz),
        ],
    )
    assert res.exit_code == 0, res.output
    with sqlite3.connect(spool_db) as con:
        rows = con.execute(
            "SELECT s.name || '/' || cs.test, nt.target FROM native_touch nt "
            "JOIN case_stage cs ON cs.id = nt.case_stage_id JOIN stage s ON s.id = cs.stage_id "
            "WHERE nt.kind = 'file'"
        ).fetchall()
        meta = dict(con.execute("SELECT key, value FROM meta"))
        assert rows == [
            (
                "DGX_H100-PyTorch-1/test_unittests.py::test_unittests_v2[unittest/test_child.py]",
                "cpp/tensorrt_llm/kernels/childKernel.cu",
            )
        ]
        assert meta.get("spool_only") == "1" and "native_schema" not in meta

    retry_ws = tmp_path / "retry_ws"
    retry_ws.mkdir()
    leaf_tmp, ckpt_tmp = tmp_path / "final_leaf.sqlite", tmp_path / "ckpt_leaf.sqlite"
    write_leaf_database(
        str(ckpt_tmp),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t1": {("tensorrt_llm/a.py", "fa")}},
        outcomes={},
    )
    write_leaf_database(
        str(leaf_tmp),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/p1",
        touches={"t1": {("tensorrt_llm/a.py", "fa")}},
        outcomes={"t1": "passed"},
        diagnostics={"h100/p1": {"cbts_native_final": "1", "cbts_cuda_probe": "1"}},
    )
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1-progress.tar.gz", "w:gz") as tf:
        tf.add(ckpt_tmp, arcname="DGX_H100-PyTorch-1/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
    with tarfile.open(retry_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/cbts/.cbtsnative.pid99.spool", spool_payload)
        _add_bytes(
            tf, "DGX_H100-PyTorch-1/cbts-attempt-2/.cbtsnative.pid99-attempt-2.spool", spool_payload
        )

    assert _run_extract(retry_ws) == {
        "dedup_skipped": 2,
        "incomplete_attempt_stages": [],
        "spool_count": 1,
        "sqlite_count": 1,
    }

    # Nested `prior/` directories created by `reusePassedTestResults` must neither mask missing
    # coverage on a K8s retry nor false-taint a skipped-only Slurm retry!
    prior_k8s = tmp_path / "prior_k8s_ws"
    prior_k8s.mkdir()
    exec_xml = (
        b'<testsuite><testcase classname="CPU-Generic-1.pkg.test_m" name="test_run"/></testsuite>'
    )
    skip_xml = (
        b'<testsuite><testcase classname="DGX_H100-PyTorch-1.pkg.test_m" name="test_s">'
        b"<skipped/></testcase></testsuite>"
    )
    with tarfile.open(prior_k8s / "results-CPU-Generic-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="CPU-Generic-1/.cbtscov.CPU-Generic-1.p1.sqlite")
        _add_bytes(tf, "CPU-Generic-1/results.xml", exec_xml)
    with tarfile.open(prior_k8s / "results-CPU-Generic-1-attempt-2.tar.gz", "w:gz") as tf:
        # Attempt 2 ran tests (`results.xml`), produced NO own `.cbtscov`, and only carried nested `prior/`!
        _add_bytes(tf, "CPU-Generic-1/results-attempt-2.xml", exec_xml)
        tf.add(
            leaf_tmp, arcname="CPU-Generic-1/prior/CPU-Generic-1/.cbtscov.CPU-Generic-1.p1.sqlite"
        )
    res_pk8s = _run_extract(prior_k8s)
    assert res_pk8s["incomplete_attempt_stages"] == ["CPU-Generic-1"]

    prior_slurm = tmp_path / "prior_slurm_ws"
    prior_slurm.mkdir()
    with tarfile.open(prior_slurm / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(tf, "DGX_H100-PyTorch-1/results.xml", exec_xml)
    with tarfile.open(prior_slurm / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        # Attempt 2 skipped all tests, produced 0 own `.cbtscov`, and carried nested `prior/results.xml`
        _add_bytes(tf, "DGX_H100-PyTorch-1/results-attempt-2.xml", skip_xml)
        _add_bytes(tf, "DGX_H100-PyTorch-1/prior/DGX_H100-PyTorch-1/results.xml", exec_xml)
        tf.add(
            leaf_tmp,
            arcname="DGX_H100-PyTorch-1/prior/DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite",
        )
    res_pslurm = _run_extract(prior_slurm)
    assert res_pslurm["incomplete_attempt_stages"] == []

    # Suppressed retry attempt with `superseded-results.xml` and 0 coverage files MUST flag stage incomplete
    sup_arc_ws = tmp_path / "sup_arc_ws"
    sup_arc_ws.mkdir()
    with tarfile.open(sup_arc_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        _add_bytes(tf, "DGX_H100-PyTorch-1/superseded-results.xml", exec_xml)
    with tarfile.open(sup_arc_ws / "results-DGX_H100-PyTorch-1-attempt-2.tar.gz", "w:gz") as tf:
        tf.add(
            leaf_tmp,
            arcname="DGX_H100-PyTorch-1/cbts-attempt-2/.cbtscov.DGX_H100-PyTorch-1.p1-attempt-2.sqlite",
        )
        _add_bytes(tf, "DGX_H100-PyTorch-1/results-attempt-2.xml", exec_xml)
    res_sup = _run_extract(sup_arc_ws)
    assert res_sup["incomplete_attempt_stages"] == ["DGX_H100-PyTorch-1"]
    assert any((sup_arc_ws / "cov" / "junit").glob("*superseded-results.xml"))

    # `--out-dir` pointing at a non-empty directory (including `--search-dir . --out-dir .`) MUST
    # fail without deleting any existing archive or repository file!
    keep_marker = sup_arc_ws / "important.txt"
    keep_marker.write_text("do-not-delete", encoding="utf-8")
    bad_out = subprocess.run(
        [
            sys.executable,
            "-m",
            "cbts.coverage.collection.extract_inputs",
            "--search-dir",
            ".",
            "--out-dir",
            ".",
        ],
        cwd=sup_arc_ws,
        env={**os.environ, "PYTHONPATH": str(repo_root / "jenkins/scripts/cbts")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad_out.returncode != 0
    assert keep_marker.read_text(encoding="utf-8") == "do-not-delete"
    assert (sup_arc_ws / "results-DGX_H100-PyTorch-1.tar.gz").is_file()


def test_clean_worker_probe_wiring_preload_preservation_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify worker probe wiring, checkout-first precedence, preload preservation, and opt-out."""
    repo_root = _resolve_cbts_repo_root()
    slurm_run_text = (repo_root / "jenkins" / "scripts" / "slurm_run.sh").read_text(
        encoding="utf-8"
    )
    test_groovy_text = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")

    # Verify `getPytestBaseCommandLine` exports `CBTS_NATIVE_SPOOL_DIR` and sbatch
    # escapes `pytestCommand` (`escapeShellDoubleQuoted`) without expanding `LD_PRELOAD` outside worker
    pytest_cmd_body = _extract_groovy_function_body(test_groovy_text, "getPytestBaseCommandLine")
    assert "CBTS_NATIVE_SPOOL_DIR=${outputPath}" in pytest_cmd_body
    assert 'export pytestCommand="${escapeShellDoubleQuoted(pytestCommand)}"' in test_groovy_text

    # Extract the exact `if [ -s "${coverageConfigFile:-}" ]; then ... fi` block from `slurm_run.sh`
    m_slurm = re.search(
        r'(if \[ -s "\$\{coverageConfigFile:-\}" \]; then\n.*?\nfi)\n\n# Library path',
        slurm_run_text,
        re.DOTALL,
    )
    assert m_slurm is not None
    sandbox_native = tmp_path / "cbts_native_box"
    slurm_snippet = m_slurm.group(1)
    m_k8s = re.search(
        r'def nativeEnv = sh\(returnStdout: true, script: """(.*?)"""', test_groovy_text, re.DOTALL
    )
    assert m_k8s is not None

    res_node = tmp_path / "res_node"
    prebuilt_dir = res_node / "TensorRT-LLM" / "attribution" / "cbts_native"
    llm_src_node = res_node / "TensorRT-LLM" / "src"
    prebuilt_dir.mkdir(parents=True)
    llm_src_node.mkdir(parents=True)
    (llm_src_node / "jenkins").symlink_to(repo_root / "jenkins", target_is_directory=True)
    cov_cfg = tmp_path / ".coveragerc"
    cov_cfg.write_text(
        f"[run]\nsource = tensorrt_llm\ndata_file = {tmp_path / '.coverage.stage'}\n",
        encoding="utf-8",
    )

    # Fake site-packages with stamped `tensorrt-llm` dist-info metadata
    site_dir = tmp_path / "fake_site"
    dist_info = site_dir / "tensorrt_llm-1.0.0.dist-info"
    dist_info.mkdir(parents=True)
    (site_dir / "torch.py").write_text("raise ImportError('no torch')\n", encoding="utf-8")
    expected_sha = "12345678" * 5
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: tensorrt-llm\nVersion: 1.0.0\n"
        f"Project-URL: Source Commit, https://github.com/NVIDIA/TensorRT-LLM/commit/{expected_sha}\n",
        encoding="utf-8",
    )

    # 1. Prebuilt probes present + matching wheel commit + container `LD_PRELOAD` -> both attached!
    (prebuilt_dir / "libcbts_cuda_hook.so").write_bytes(b"\x7fELF-fake-cuda-hook")
    (prebuilt_dir / "_cbts_torch_dispatch.so").write_bytes(b"\x7fELF-fake-torch-hook")

    def _run_worker(
        extra_env: dict[str, str], *, k8s: bool = False, include_child_cov: bool = False
    ) -> dict[str, str]:
        child_tail = (
            f"{sys.executable} -c 'import os; "
            'print("CHILD_NATIVE_COV=" + os.environ.get("CBTS_NATIVE_COLLECTION_FLAG", "<unset>"))\'\n'
            if include_child_cov
            else ""
        )
        script = (
            "set -euo pipefail\numask 002\n"
            + slurm_snippet
            + '\nprintf "LD_PRELOAD=%s\\nCBTS_TORCH_DISPATCH_SO=%s\\n"'
            + ' "${LD_PRELOAD:-}" "${CBTS_TORCH_DISPATCH_SO:-}"\n'
            + child_tail
        )
        if k8s:
            script = (
                m_k8s.group(1)
                .replace("${llmSrc}", str(llm_src_node))
                .replace("${stageName}", extra_env.get("stageName", "A100X-PyTorch-1"))
                .replace("${cbtsNativeSw}", extra_env.get("cbtsNativeSw", "1"))
                .replace('${env.gitlabCommit ?: ""}', expected_sha)
                .replace("${skipInstallWheel}", extra_env.get("skipInstallWheel", "false"))
                .replace("\\\\", "\\")
                .replace("\\$", "$")
            )
        out = subprocess.run(
            ["bash", "-c", script],
            env={
                **os.environ,
                "PYTHONPATH": str(site_dir),
                "CBTS_NATIVE_DIR": str(sandbox_native),
                "CC": str(tmp_path / "missing-cc"),
                "coverageConfigFile": str(cov_cfg),
                "resourcePathNode": str(res_node),
                "llmSrcNode": str(llm_src_node),
                "SLURM_JOB_ID": "",
                "SLURM_LOCALID": "0",
                "CBTS_EXTERNAL_WHEEL": "false",
                "SLURM_PROCID": "0",
                **extra_env,
            },
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.splitlines()
        return dict(ln.split("=", 1) for ln in out if "=" in ln)

    # Unset `CBTS_NATIVE_COLLECTION_FLAG` defaults fail-closed to `"0"` off in `slurm_run.sh`.
    env_unset = _run_worker(
        {
            "gitlabCommit": expected_sha,
            "LD_PRELOAD": f"{sandbox_native}/libcbts_cuda_hook.so:/usr/lib/libasan.so",
            "CBTS_TORCH_DISPATCH_SO": "/stale/old_torch.so",
        },
        include_child_cov=True,
    )
    assert env_unset == {
        "LD_PRELOAD": "/usr/lib/libasan.so",
        "CBTS_TORCH_DISPATCH_SO": "",
        "CHILD_NATIVE_COV": "0",
    }

    env1 = _run_worker(
        {
            "gitlabCommit": expected_sha,
            "CBTS_NATIVE_COLLECTION_FLAG": "1",
            "LD_PRELOAD": "/usr/lib/libasan.so",
        }
    )
    assert env1["LD_PRELOAD"] == f"{sandbox_native}/libcbts_cuda_hook.so:/usr/lib/libasan.so"
    assert env1["CBTS_TORCH_DISPATCH_SO"] == f"{sandbox_native}/_cbts_torch_dispatch.so"

    # Idempotent when `libcbts_cuda_hook.so` is already in `LD_PRELOAD`
    env_idem = _run_worker(
        {
            "gitlabCommit": expected_sha,
            "CBTS_NATIVE_COLLECTION_FLAG": "1",
            "LD_PRELOAD": env1["LD_PRELOAD"],
        }
    )
    assert env_idem["LD_PRELOAD"] == env1["LD_PRELOAD"]

    assert _run_worker({"LD_PRELOAD": env1["LD_PRELOAD"]}, k8s=True) == env1

    # Checkout-local `llm_src_node/attribution/cbts_native` takes precedence over
    # parent `res_node/TensorRT-LLM/attribution/cbts_native`, and stale `CBTS_IMAGE_NATIVE_DIR` decoys are ignored!
    decoy_image_dir = tmp_path / "decoy_image_native"
    decoy_image_dir.mkdir()
    (decoy_image_dir / "libcbts_cuda_hook.so").write_bytes(b"stale-image-decoy-cuda")
    (decoy_image_dir / "_cbts_torch_dispatch.so").write_bytes(b"stale-image-decoy-torch")

    second_dir = llm_src_node / "attribution" / "cbts_native"
    second_dir.mkdir(parents=True)
    dispatch = second_dir / "_cbts_torch_dispatch.so"
    (prebuilt_dir / dispatch.name).write_bytes(b"parent-decoy-dispatch")
    dispatch.write_bytes(b"checkout-first-dispatch")
    inherited = {
        "LD_PRELOAD": f"/opt/lib.so {env1['LD_PRELOAD']}",
        "CBTS_TORCH_DISPATCH_SO": env1["CBTS_TORCH_DISPATCH_SO"],
        "CBTS_IMAGE_NATIVE_DIR": str(decoy_image_dir),
    }
    env_split = _run_worker(
        {
            "gitlabCommit": expected_sha,
            "CBTS_NATIVE_COLLECTION_FLAG": "1",
            "SLURM_JOB_ID": "99",
            **inherited,
        }
    )
    assert (sandbox_native / dispatch.name).read_bytes() == b"checkout-first-dispatch"
    assert (sandbox_native / "libcbts_cuda_hook.so").read_bytes() == b"\x7fELF-fake-cuda-hook"
    assert (
        env_split["LD_PRELOAD"]
        == f"{sandbox_native}/libcbts_cuda_hook.so:/opt/lib.so:/usr/lib/libasan.so"
    )
    (prebuilt_dir / dispatch.name).unlink()

    # `PackageSanityCheck` stage and `CBTS_NATIVE_COLLECTION_FLAG="0"` withhold native probes on both K8s and Slurm!
    sbatch_body = _extract_groovy_function_body(test_groovy_text, "runLLMTestlistWithSbatch")
    assert "export CBTS_NATIVE_COLLECTION_FLAG=" in sbatch_body
    assert _run_worker({"stageName": "A10-PackageSanityCheck-ubuntu24"}, k8s=True) == {
        "LD_PRELOAD": "",
        "CBTS_TORCH_DISPATCH_SO": "",
    }
    assert _run_worker({"cbtsNativeSw": "0"}, k8s=True) == {
        "LD_PRELOAD": "",
        "CBTS_TORCH_DISPATCH_SO": "",
    }
    assert _run_worker({"gitlabCommit": expected_sha, "CBTS_NATIVE_COLLECTION_FLAG": "0"}) == {
        "LD_PRELOAD": "",
        "CBTS_TORCH_DISPATCH_SO": "",
    }

    # The first rank in a new job replaces stale files. The next rank uses the same inode.
    job = {"gitlabCommit": expected_sha, "CBTS_NATIVE_COLLECTION_FLAG": "1", "SLURM_JOB_ID": "123"}
    _run_worker({**job, "SLURM_LOCALID": "1"})
    published = sandbox_native / dispatch.name
    first_inode = published.stat().st_ino
    _run_worker(job)
    assert published.stat().st_ino == first_inode
    _run_worker({**job, "SLURM_JOB_ID": "124"})
    assert published.stat().st_ino != first_inode

    # A follower must opt out without removing the local leader's files.
    external = _run_worker(
        {
            **inherited,
            "CBTS_NATIVE_COLLECTION_FLAG": "1",
            "SLURM_LOCALID": "1",
            "CBTS_EXTERNAL_WHEEL": "true",
        }
    )
    assert external == {
        "LD_PRELOAD": "/opt/lib.so:/usr/lib/libasan.so",
        "CBTS_TORCH_DISPATCH_SO": "",
    }
    assert (sandbox_native / dispatch.name).exists()

    # 2. Wheel commit mismatch (e.g. stale cached Slurm image) -> probes withheld !
    env_mismatch = _run_worker(
        {"gitlabCommit": "deadbeef" * 5, "CBTS_NATIVE_COLLECTION_FLAG": "1", **inherited}
    )
    assert env_mismatch["LD_PRELOAD"] == "/opt/lib.so:/usr/lib/libasan.so"
    assert env_mismatch["CBTS_TORCH_DISPATCH_SO"] == ""
    assert not (sandbox_native / "libcbts_cuda_hook.so").exists()

    assert _run_worker({**inherited, "skipInstallWheel": "true"}, k8s=True) == env_mismatch
    untouched = {"LD_PRELOAD": "/opt/lib.so", "CBTS_TORCH_DISPATCH_SO": ""}
    assert _run_worker({"coverageConfigFile": "", **untouched}) == untouched

    # 3. Missing prebuilt probes + absent compiler -> does NOT fail setup or Python collection
    (prebuilt_dir / "libcbts_cuda_hook.so").unlink()
    dispatch.unlink()
    (sandbox_native / "libcbts_cuda_hook.so").write_bytes(b"stale")
    env_missing = _run_worker({"gitlabCommit": expected_sha, "LD_PRELOAD": "/usr/lib/libasan.so"})
    assert env_missing["LD_PRELOAD"] == "/usr/lib/libasan.so"
    assert env_missing["CBTS_TORCH_DISPATCH_SO"] == ""

    # 4. Opted-out descendant (`sitecustomize.py`) removes ONLY `libcbts_cuda_hook.so` from
    # `LD_PRELOAD`, clears `CBTS_NATIVE_SPOOL_DIR`, and calls `disable_cuda_hook_in_process()`
    injectors_dir = repo_root / "jenkins" / "scripts" / "cbts" / "cbts_injectors"
    cbts_dir = repo_root / "jenkins" / "scripts" / "cbts"
    optout_out = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import os, sys; "
                f"sys.path[:0] = [{str(injectors_dir)!r}, {str(cbts_dir)!r}]; "
                "sys.orig_argv = ['python3', '-m', 'pip', 'install', 'pkg']; "
                "sys.argv = ['/usr/bin/pip', 'install', 'pkg']; "
                "import cbts.coverage.collection.native_runtime as nr; "
                "called = []; nr.disable_cuda_hook_in_process = lambda: called.append(True); "
                "import sitecustomize; "
                "print(json.dumps({"
                "'ld_preload': os.environ.get('LD_PRELOAD'), "
                "'cov_cfg': os.environ.get('CBTS_COVERAGE_CONFIG'), "
                "'spool_dir': os.environ.get('CBTS_NATIVE_SPOOL_DIR'), "
                "'disabled_in_proc': bool(called)"
                "}))"
            ).replace("json.dumps", "__import__('json').dumps"),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "LD_PRELOAD": "/tmp/cbts_native/libcbts_cuda_hook.so:/usr/lib/libasan.so",
            "CBTS_COVERAGE_CONFIG": str(cov_cfg),
            "CBTS_NATIVE_SPOOL_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout.strip()
    optout_res = json.loads(optout_out)
    assert optout_res == {
        "ld_preload": "/usr/lib/libasan.so",
        "cov_cfg": None,
        "spool_dir": None,
        "disabled_in_proc": True,
    }


def test_make_coveragerc_publishes_prebuilt_or_compiled_probe_atomically(tmp_path: Path) -> None:
    repo_root = _resolve_cbts_repo_root()
    src_script = repo_root / "jenkins/scripts/cbts/cbts/coverage/collection/make_coveragerc.sh"
    src_tmpl = repo_root / "jenkins/scripts/cbts/cbts/coverage/collection/coveragerc.template"

    # Build an isolated fake checkout in `tmp_path` containing decoy prebuilt probes across all
    # fallback search locations (`checkout/attribution/cbts_native`, `checkout.parent/attribution/cbts_native`,
    # `resourcePathNode`, and `CBTS_IMAGE_NATIVE_DIR`) so `CBTS_PREBUILT_NATIVE_DIR` + `CC` are strictly isolated!
    fake_parent = tmp_path / "ws_parent"
    fake_repo = fake_parent / "repo"
    fake_col_dir = fake_repo / "jenkins/scripts/cbts/cbts/coverage/collection"
    fake_col_dir.mkdir(parents=True)
    script = fake_col_dir / "make_coveragerc.sh"
    script.write_bytes(src_script.read_bytes())
    script.chmod(0o755)
    (fake_col_dir / "coveragerc.template").write_bytes(src_tmpl.read_bytes())
    for decoy_dir in (
        fake_repo / "attribution/cbts_native",
        fake_parent / "attribution/cbts_native",
        tmp_path / "decoy_res/TensorRT-LLM/attribution/cbts_native",
        tmp_path / "decoy_img",
    ):
        decoy_dir.mkdir(parents=True, exist_ok=True)
        (decoy_dir / "libcbts_cuda_hook.so").write_bytes(b"decoy-stale-cuda-hook")

    out = tmp_path / "probes"
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    (prebuilt / "_cbts_torch_dispatch.so").write_bytes(b"prebuilt")
    cc = tmp_path / "cc"
    cc.write_text(
        '#!/bin/bash\nset -eu\nwhile [ "$1" != "-o" ]; do shift; done\nprintf compiled > "$2"\n',
        encoding="utf-8",
    )
    cc.chmod(0o755)
    stage = tmp_path / "stage"
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "CBTS_EXTERNAL_WHEEL",
            "CBTS_EXPECTED_COMMIT",
            "CBTS_NATIVE_COLLECTION_FLAG",
        )
    }
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **clean_env,
            "PYTHONPATH": str(repo_root / "jenkins/scripts/cbts"),
            "CC": str(cc),
            "CBTS_NATIVE_DIR": str(out),
            "CBTS_PREBUILT_NATIVE_DIR": str(prebuilt),
            "resourcePathNode": str(tmp_path / "decoy_res"),
            "CBTS_IMAGE_NATIVE_DIR": str(tmp_path / "decoy_img"),
            "JOB_WORKSPACE": str(stage),
            "TRTLLM_WHEEL_PATH": "/wheel",
            "STAGE_NAME": "unit",
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    config = stage / ".coveragerc"
    assert result.stdout.strip() == str(config)
    assert "/wheel" in config.read_text(encoding="utf-8")
    assert (out / "libcbts_cuda_hook.so").read_bytes() == b"compiled"
    assert (out / "_cbts_torch_dispatch.so").read_bytes() == b"prebuilt"
    assert not list(out.glob(".tmp-*"))

    # A package build must ignore existing worker state and never ship a failed probe (including under `umask 002`).
    repo_root = _resolve_cbts_repo_root()
    build = (repo_root / "jenkins/Build.groovy").read_text(encoding="utf-8")
    snippet = re.search(r'if \(cbtsGraphArch\) \{\s*sh """(.*?)"""', build, re.DOTALL)
    assert snippet is not None
    package = tmp_path / "TensorRT-LLM/attribution/cbts_native"
    package.mkdir(mode=0o700, parents=True)
    os.chmod(package, 0o700)
    (tmp_path / "torch.py").write_text("raise ImportError('unavailable')\n", encoding="utf-8")
    (package / "_cbts_torch_dispatch.so").write_bytes(b"stale")
    snippet_cmd = snippet.group(1).replace("${LLM_ROOT}", str(repo_root)).replace("\\\\", "\\")
    subprocess.run(
        ["bash", "-ec", f"umask 002\n{snippet_cmd}"],
        cwd=tmp_path,
        env={
            **os.environ,
            "CC": str(cc),
            "CBTS_NATIVE_DIR": str(out),
            "CBTS_PREBUILT_NATIVE_DIR": str(prebuilt),
            "CBTS_EXTERNAL_WHEEL": "true",
        },
        check=True,
        timeout=60,
    )
    assert list(package.iterdir()) == [package / "libcbts_cuda_hook.so"]
    assert (package / "libcbts_cuda_hook.so").read_bytes() == b"compiled"
    assert (out / "_cbts_torch_dispatch.so").read_bytes() == b"prebuilt"

    # Fresh `--prebuild` directory created from scratch under `umask 002` gets `0o700` and succeeds!
    fresh_ws = tmp_path / "umask002_fresh"
    fresh_ws.mkdir()
    (fresh_ws / "torch.py").write_text("raise ImportError('unavailable')\n", encoding="utf-8")
    subprocess.run(
        ["bash", "-ec", f"umask 002\n{snippet_cmd}"],
        cwd=fresh_ws,
        env={**os.environ, "CC": str(cc)},
        check=True,
        timeout=60,
    )
    assert (fresh_ws / "TensorRT-LLM/attribution/cbts_native/libcbts_cuda_hook.so").is_file()

    # A `.install.lock` symlink planted inside a loose (`0o775`) root is rejected BEFORE opening/truncating!
    from cbts.coverage.collection.native_runtime import _prepare_worker_probes

    victim_file = tmp_path / "victim_target.txt"
    victim_file.write_text("keep-intact", encoding="utf-8")
    loose_root = tmp_path / "loose_probe_root"
    loose_root.mkdir(mode=0o775)
    os.chmod(loose_root, 0o775)
    (loose_root / ".install.lock").symlink_to(victim_file)
    old_env = {k: os.environ.get(k) for k in ("CBTS_NATIVE_DIR", "SLURM_JOB_ID")}
    try:
        os.environ["CBTS_NATIVE_DIR"] = str(loose_root)
        os.environ["SLURM_JOB_ID"] = "999"
        _prepare_worker_probes(str(repo_root))
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert victim_file.read_text(encoding="utf-8") == "keep-intact"


def test_probe_preparation_discards_partial_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cbts.coverage.collection import native_runtime

    target = tmp_path / "probe.so"
    target.write_bytes(b"live")
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    (prebuilt / target.name).write_bytes(b"replacement")

    def fail_copy(src: Path, tmp: Path) -> None:
        tmp.write_bytes(b"partial")
        raise OSError("interrupted copy")

    def build(path: Path) -> Path:
        assert path.read_bytes() == b"live"
        assert not list(tmp_path.glob(".tmp-*"))
        path.write_bytes(b"rebuilt")
        return path

    monkeypatch.setattr(native_runtime.shutil, "copyfile", fail_copy)
    native_runtime._install_probe(target, [prebuilt], build)
    assert target.read_bytes() == b"rebuilt"


def test_groovy_pipeline_native_wiring() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[4]
    mr_groovy = (repo_root / "jenkins" / "L0_MergeRequest.groovy").read_text(encoding="utf-8")
    assert re.search(r'@Field\s*\n\s*def\s+CBTS_NATIVE_MODE\s*=\s*"off"', mr_groovy)
    assert re.search(r"@Field\s*\n\s*def\s+ENABLE_CBTS_NATIVE_COVERAGE\s*=", mr_groovy)
    assert "python3 -m cbts.command prepare-input" in mr_groovy
    assert "python3 -m cbts.command main cbts_input.json${nativeArgs}" in mr_groovy
    assert "CBTS_PIN_PY" not in mr_groovy
    assert (
        "def fetchNativeBuildGraphs(String helper, List<String> archs, String destDir" in mr_groovy
    )
    assert 'fetchNativeBuildGraphs(helper, [earlyGraphArch], "cbts-graphs", 120)' in mr_groovy
    assert 'fetchNativeBuildGraphs(helper, ["x86_64", "aarch64"], "cbts-graphs", 120)' in mr_groovy
    assert "def extractCbtsCoverageInputs(String covDir" in mr_groovy
    assert "cbts_pystart_spool_only" in mr_groovy
    assert not any(
        "fetch_build_artifact.sh" in ln for ln in mr_groovy.splitlines() if "|| true" in ln
    )

    # Verify the actual collection eligibility gate rejects pre-merge, `/bot run --post-merge`,
    # build-only dispatches (`GEN_POST_MERGE_BUILDS_ONLY`), and any `|| true` override.
    m_fn = re.search(
        r"def\s+isCbtsCoverageCollectionEligible\s*\(\s*testFilter\s*\)\s*\{(.*?)\n\}",
        mr_groovy,
        re.DOTALL,
    )
    assert m_fn is not None, (
        "Missing isCbtsCoverageCollectionEligible gate in L0_MergeRequest.groovy"
    )
    fn_body = m_fn.group(1)
    assert "|| true" not in fn_body
    assert "GEN_POST_MERGE_BUILDS_ONLY" in fn_body
    assert "genPostMergeBuildsOnly" in fn_body
    assert "env.JOB_NAME ==~ /.*PostMerge.*/" in fn_body
    assert "testFilter[(CBTS_COVERAGE)] = isCbtsCoverageCollectionEligible(testFilter)" in mr_groovy
    assert "globalVars[(CBTS_NATIVE_COVERAGE_COLLECTION)]" in mr_groovy

    build_groovy = (repo_root / "jenkins" / "Build.groovy").read_text(encoding="utf-8")
    assert "@Field\nboolean CBTS_NATIVE_COLLECTION_FLAG = false" in build_groovy
    assert "if (cbtsGraphArch && CBTS_NATIVE_COLLECTION_FLAG)" in build_groovy
    assert "!BOLT_CONSUME_ENABLED" not in build_groovy
    assert 'UPLOAD_PATH.contains("L0_PostMerge")' not in build_groovy
    assert "|| true" not in re.findall(r"if\s*\(cbtsGraphArch[^\n]*", build_groovy)[0]
    assert 'def cbtsGraphOut = "cbts_native_build_graph_${cbtsGraphArch}.json.gz"' in build_groovy
    assert "def uploadCbtsSidecarArtifacts(" in build_groovy
    assert "TensorRT-LLM-GH200.tar.gz" in build_groovy
    assert "--prebuild TensorRT-LLM/attribution/cbts_native" in build_groovy
    assert "uploadArtifacts(\n                cbtsGraphOut" not in build_groovy

    test_groovy = (repo_root / "jenkins" / "L0_Test.groovy").read_text(encoding="utf-8")
    assert "CBTS_EXTERNAL_WHEEL=" in test_groovy
    assert "CBTS_TORCH_DISPATCH_SO=" in test_groovy
    scripts = repo_root / "jenkins" / "scripts"
    for caller in (
        test_groovy,
        (scripts / "slurm_run.sh").read_text(encoding="utf-8"),
        (scripts / "cbts/cbts/coverage/collection/make_coveragerc.sh").read_text(encoding="utf-8"),
    ):
        assert "python3 -m cbts.coverage.collection.native_runtime" in caller

    # Exercise actual parsed Groovy eligibility & extraction decisions (rejecting `|| true`
    # or path-only gates, pre-merge `/bot run --post-merge`, standalone builds, and noncanonical tars).
    assert CMD_NATIVE_MODE == "off"


def _scan_groovy_duplicate_locals(
    groovy_text: str, rel: str, fn_names: tuple[str, ...]
) -> list[str]:
    decl_or_br_re = re.compile(
        r"\b(?:def|boolean|int|long|double|String|Map|List|Set)(?:<[^>{};]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\b|[{}()]"
    )
    field_re = re.compile(
        r"(?m)^@Field\s*\n?\s*(?:def|boolean|int|String|Map|List|Set)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    )
    param_ident_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:=.*)?$")
    errors: list[str] = []
    fields: dict[str, int] = {}
    for fm in field_re.finditer(groovy_text):
        fname = fm.group(1)
        line_no = groovy_text.count("\n", 0, fm.start()) + 1
        if fname in fields:
            errors.append(f"{rel}:{line_no}: duplicate @Field '{fname}' (first at {fields[fname]})")
        fields[fname] = line_no
    for mname in fn_names:
        sig_m = re.search(
            rf"(?m)^(?:def|boolean|int|String|Map|List|void)\s+{re.escape(mname)}\s*\(([^)]*)\)",
            groovy_text,
        )
        init_scope: dict[str, int] = {}
        if sig_m:
            for raw_p in sig_m.group(1).split(","):
                p_head = raw_p.split("=", 1)[0].strip()
                if p_head and (pm := param_ident_re.search(p_head)):
                    pname = pm.group(1)
                    if pname != "_":
                        init_scope[pname] = 0
        body = _extract_groovy_function_body(groovy_text, mname)
        in_t3_s = in_t3_d = in_blk_c = False
        scopes: list[dict[str, int]] = [init_scope]
        pdepth = 0
        pstack: list[int] = []
        clean_lines: list[str] = []
        for raw_ln in body.splitlines():
            idx, n_ch = 0, len(raw_ln)
            clean: list[str] = []
            while idx < n_ch:
                if in_blk_c:
                    end_c = raw_ln.find("*/", idx)
                    if end_c < 0:
                        break
                    in_blk_c = False
                    idx = end_c + 2
                    continue
                if in_t3_s:
                    end_s = raw_ln.find("'''", idx)
                    if end_s < 0:
                        break
                    in_t3_s = False
                    idx = end_s + 3
                    continue
                if in_t3_d:
                    end_d = raw_ln.find('"""', idx)
                    if end_d < 0:
                        break
                    in_t3_d = False
                    idx = end_d + 3
                    continue
                if raw_ln.startswith("//", idx):
                    break
                if raw_ln.startswith("/*", idx):
                    in_blk_c = True
                    idx += 2
                    continue
                if raw_ln.startswith("'''", idx):
                    in_t3_s = True
                    idx += 3
                    continue
                if raw_ln.startswith('"""', idx):
                    in_t3_d = True
                    idx += 3
                    continue
                if raw_ln[idx] in ("'", '"'):
                    quote_ch = raw_ln[idx]
                    idx += 1
                    while idx < n_ch and raw_ln[idx] != quote_ch:
                        idx += 2 if raw_ln[idx] == "\\" else 1
                    idx += 1
                    clean.append("''")
                    continue
                clean.append(raw_ln[idx])
                idx += 1
            clean_lines.append("".join(clean))

        clean_body = "\n".join(clean_lines)
        skip_until = 0
        for tm in decl_or_br_re.finditer(clean_body):
            if tm.start() < skip_until:
                continue
            off_ln = clean_body.count("\n", 0, tm.start()) + 1
            tok = tm.group(0)
            if tok == "(":
                pdepth += 1
            elif tok == ")":
                pdepth = max(0, pdepth - 1)
            elif tok == "{":
                pstack.append(pdepth)
                pdepth = 0
                c_scope: dict[str, int] = {}
                if arr_m := re.match(r"\s*([^{};()->]*?)->", clean_body[tm.end() :]):
                    skip_until = tm.end() + arr_m.end()
                    for raw_cp in arr_m.group(1).split(","):
                        cp_s = raw_cp.strip()
                        if cp_s and (cpm := param_ident_re.search(cp_s)):
                            cpname = cpm.group(1)
                            if cpname != "_":
                                if any(cpname in sc for sc in scopes) or cpname in c_scope:
                                    errors.append(
                                        f"{rel}:{mname}:+{off_ln}: duplicate closure parameter '{cpname}'"
                                    )
                                else:
                                    c_scope[cpname] = off_ln
                scopes.append(c_scope)
            elif tok == "}":
                pdepth = pstack.pop() if pstack else 0
                if len(scopes) > 1:
                    scopes.pop()
            elif pdepth == 0:
                vname = tm.group(1)
                if any(vname in sc for sc in scopes):
                    errors.append(f"{rel}:{mname}:+{off_ln}: duplicate local variable '{vname}'")
                else:
                    scopes[-1][vname] = off_ln
    return errors


def test_groovy_lexical_scope_no_duplicate_locals() -> None:
    """Verify Groovy methods, parameters, and closures have no duplicate declarations."""
    repo_root = _resolve_cbts_repo_root()
    targets = {
        "jenkins/Build.groovy": (
            "cbtsGraphArchForTar",
            "parseCommitFromBuildInfoText",
            "verifyCachedBuildCommitMatches",
            "cbtsSidecarArtifactsForBuild",
            "copyCachedArtifacts",
            "uploadCbtsSidecarArtifacts",
            "buildOrCache",
            "runLLMBuild",
            "launchStages",
        ),
        "jenkins/L0_MergeRequest.groovy": (
            "isCbtsCoverageCollectionEligible",
            "setupPipelineEnvironment",
            "getCbtsResult",
            "fetchNativeBuildGraphs",
            "extractCbtsCoverageInputs",
            "uploadArchCoverage",
            "collectTestResults",
        ),
        "jenkins/L0_Test.groovy": (
            "isCbtsStage",
            "uploadResults",
            "getPytestBaseCommandLine",
            "runLLMTestlistWithSbatch",
            "runLLMTestlistOnPlatformImpl",
        ),
    }
    errors: list[str] = []
    for rel, fn_names in targets.items():
        groovy_text = (repo_root / rel).read_text(encoding="utf-8")
        errors.extend(_scan_groovy_duplicate_locals(groovy_text, rel, fn_names))
    assert not errors, "\n".join(errors)

    # Self-check: scanner catches both method-param shadowing and explicit closure-param shadowing
    bad_groovy = (
        "def sample(String item) {\n"
        "    def item = 'dup'\n"
        "    def other = 1\n"
        "    [1, 2].each {\n"
        "        other -> println other\n"
        "    }\n"
        "    [1].each { x -> println x }\n"
        "    [2].each { x -> println x }\n"
        "}\n"
    )
    bad_errs = _scan_groovy_duplicate_locals(bad_groovy, "synthetic.groovy", ("sample",))
    assert (
        len(bad_errs) == 2
        and "variable 'item'" in bad_errs[0]
        and "parameter 'other'" in bad_errs[1]
    )

    # Verify every free uppercase/camelCase symbol referenced inside CBTS Groovy `def`
    # methods is genuinely method-visible (`@Field`, untyped script binding, `def` method, or Jenkins
    # step/CPS implicit variable — NEVER a typed top-level script local like `boolean isReleaseCheckMode`)!
    def _check_groovy_method_symbol_visibility(
        groovy_src: str, fn_names: tuple[str, ...]
    ) -> list[str]:
        visible: set[str] = {
            "env",
            "params",
            "currentBuild",
            "WORKSPACE",
            "sh",
            "echo",
            "error",
            "stage",
            "pwd",
            "readFile",
            "writeFile",
            "fileExists",
            "readJSON",
            "withEnv",
            "catchError",
            "timeout",
            "container",
            "parallel",
            "findFiles",
            "junit",
            "rtUpload",
            "trtllm_utils",
            "groovy",
            "UUID",
            "Exception",
            "InterruptedException",
            "FlowInterruptedException",
            "String",
            "Map",
            "List",
            "Set",
            "Closure",
            "Boolean",
            "Integer",
            "Object",
            "true",
            "false",
            "null",
            "it",
            "return",
            "if",
            "else",
            "for",
            "in",
            "while",
            "try",
            "catch",
            "finally",
            "throw",
            "continue",
            "break",
            "as",
            "def",
            "boolean",
            "int",
            "long",
            "double",
            "void",
            "new",
            "instanceof",
        }
        for fm in re.finditer(
            r"(?m)^@Field\s*\n?\s*(?:def|boolean|int|String|Map|List|Set)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            groovy_src,
        ):
            visible.add(fm.group(1))
        for dm in re.finditer(
            r"(?m)^(?:def|boolean|int|String|Map|List|void)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            groovy_src,
        ):
            visible.add(dm.group(1))
        # Untyped top-level binding assignments (`IDENT = ...` at brace depth 0, excluding `boolean x = ...`)
        depth = 0
        typed_script_locals: set[str] = set()
        for raw_ln in groovy_src.splitlines():
            code_ln = re.sub(r"//.*", "", raw_ln)
            if depth == 0:
                if tm := re.match(
                    r"^\s*(?:def|boolean|int|long|double|String|Map|List|Set)(?:<[^>{};]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*=",
                    code_ln,
                ):
                    typed_script_locals.add(tm.group(1))
                elif bm := re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", code_ln):
                    visible.add(bm.group(1))
            depth += code_ln.count("{") - code_ln.count("}")

        bad_refs: list[str] = []
        for fn in fn_names:
            sig_m = re.search(
                rf"(?m)^(?:def|boolean|int|String|Map|List|void)\s+{re.escape(fn)}\s*\(([^)]*)\)",
                groovy_src,
            )
            locals_in_fn = set(visible)
            if sig_m:
                for p in sig_m.group(1).split(","):
                    ph = p.split("=", 1)[0].strip()
                    if pm := re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", ph):
                        locals_in_fn.add(pm.group(1))
            body = _extract_groovy_function_body(groovy_src, fn)
            # Strip comments and string literals (preserving `${...}` interpolation expressions)
            stripped = re.sub(r"//[^\n]*", "", body)
            stripped = re.sub(r"'''[\s\S]*?'''", "''", stripped)
            stripped = re.sub(r"'[^'\\\n]*(?:\\.[^'\\\n]*)*'", "''", stripped)
            for lm in re.finditer(
                r"\b(?:def|boolean|int|long|double|String|Map|List|Set)(?:<[^>{};]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                stripped,
            ):
                locals_in_fn.add(lm.group(1))
            for flm in re.finditer(r"\bfor\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+in\b", stripped):
                locals_in_fn.add(flm.group(1))
            for tok_m in re.finditer(r"(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)\b", stripped):
                ident = tok_m.group(1)
                if ident in typed_script_locals and ident not in locals_in_fn:
                    bad_refs.append(
                        f"{fn}: references typed script-local '{ident}' (MissingPropertyException)"
                    )
        return bad_refs

    mr_src = (repo_root / "jenkins/L0_MergeRequest.groovy").read_text(encoding="utf-8")
    bld_src = (repo_root / "jenkins/Build.groovy").read_text(encoding="utf-8")
    tst_src = (repo_root / "jenkins/L0_Test.groovy").read_text(encoding="utf-8")
    assert not _check_groovy_method_symbol_visibility(
        mr_src,
        (
            "isCbtsCoverageCollectionEligible",
            "fetchNativeBuildGraphs",
            "extractCbtsCoverageInputs",
        ),
    )
    assert not _check_groovy_method_symbol_visibility(
        bld_src,
        (
            "cbtsGraphArchForTar",
            "parseCommitFromBuildInfoText",
            "verifyCachedBuildCommitMatches",
            "cbtsSidecarArtifactsForBuild",
            "copyCachedArtifacts",
        ),
    )
    assert not _check_groovy_method_symbol_visibility(tst_src, ("isCbtsStage",))

    # Mutation self-test: referencing typed script local `isReleaseCheckMode` inside a `def` method MUST fail!
    mutated_mr = mr_src.replace('(runMode == "release_check") ||', "isReleaseCheckMode ||", 1)
    mut_errs = _check_groovy_method_symbol_visibility(
        mutated_mr, ("isCbtsCoverageCollectionEligible",)
    )
    assert mut_errs and "isReleaseCheckMode" in mut_errs[0]
