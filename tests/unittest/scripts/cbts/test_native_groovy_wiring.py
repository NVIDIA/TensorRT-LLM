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

import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection import pystart_report as cbts_pystart_report
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_build_graph import NativeBuildGraph
from cbts.coverage.selection.native_file_selector import CMD_NATIVE_MODE

from scripts.cbts._native_helpers import _sanitized_child_env, isolate_cbts_ci_env

pytestmark = pytest.mark.cpu_only
cbts_ci_env_fixture = pytest.fixture(autouse=True)(isolate_cbts_ci_env)


def _resolve_cbts_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "jenkins/L0_MergeRequest.groovy").is_file():
            return candidate
    raise RuntimeError(f"Could not locate repository root from {here}")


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
            env=_sanitized_child_env(),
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
    trunc_prog_ws = tmp_path / "trunc_prog_ws"
    trunc_prog_ws.mkdir()
    prog_p = trunc_prog_ws / "results-DGX_H100-PyTorch-2-attempt-1-progress.tar.gz"
    with tarfile.open(prog_p, "w:gz") as tf:
        tf.add(ckpt_tmp, arcname="DGX_H100-PyTorch-2/cbts/.cbtscov.DGX_H100-PyTorch-2.p1.sqlite")
    raw_prog = prog_p.read_bytes()
    prog_p.write_bytes(raw_prog[: max(16, len(raw_prog) // 2)])
    assert _run_extract(trunc_prog_ws)["incomplete_attempt_stages"] == ["DGX_H100-PyTorch-2"]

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
        env=_sanitized_child_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad_out.returncode != 0
    assert keep_marker.read_text(encoding="utf-8") == "do-not-delete"
    assert (sup_arc_ws / "results-DGX_H100-PyTorch-1.tar.gz").is_file()

    # 1) Root-level `.cbtscov.*.sqlite`, `./.cbtsnative.*.spool`, and `.cbtsroster.*.pending` keep leading dots!
    root_dot_ws = tmp_path / "root_dot_ws"
    root_dot_ws.mkdir()
    with tarfile.open(root_dot_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname=".cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
        _add_bytes(tf, "./.cbtsnative.pid99.spool", spool_payload)
        _add_bytes(
            tf,
            ".cbtsroster.DGX_H100-PyTorch-1.99.pending",
            b"STAGE\tDGX_H100-PyTorch-1\nPID\t99\nPROCESS_UID\th100/p1\nINIT_TEST\t\n",
        )
        _add_bytes(tf, "results.xml", exec_xml)
    res_dot = _run_extract(root_dot_ws)
    assert res_dot["incomplete_attempt_stages"] == []
    assert res_dot["sqlite_count"] == 1 and res_dot["spool_count"] == 1
    assert len(list((root_dot_ws / "cov").glob(".cbtsroster.*.pending"))) == 1

    # 2) Truncated gzip (cut mid-SQLite) and valid-gzip short-tar (missing two 512-byte zero blocks)
    #    MUST stage outside reducer globs so 0 corrupt SQLite files leak and healthy H100 survives!
    import gzip as _gz_mod
    import io as _io_mod

    cut_ws = tmp_path / "cut_ws"
    cut_ws.mkdir()
    with tarfile.open(cut_ws / "results-DGX_H100-PyTorch-1.tar.gz", "w:gz") as tf:
        tf.add(leaf_tmp, arcname="DGX_H100-PyTorch-1/cbts/.cbtscov.DGX_H100-PyTorch-1.p1.sqlite")
    intact_cpu = tmp_path / "intact_cpu.tar.gz"
    with tarfile.open(intact_cpu, "w:gz") as tf:
        tf.add(leaf_tmp, arcname="CPU-Generic-x86-1/cbts/.cbtscov.CPU-Generic-x86-1.p1.sqlite")
    raw_gz = intact_cpu.read_bytes()
    (cut_ws / "results-CPU-Generic-x86-1.tar.gz").write_bytes(raw_gz[: len(raw_gz) // 2])

    tar_buf = _io_mod.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf_raw:
        tf_raw.add(leaf_tmp, arcname="CPU-Generic-arm-3/cbts/.cbtscov.CPU-Generic-arm-3.p1.sqlite")
    raw_tar_bytes = tar_buf.getvalue().rstrip(b"\x00")
    pad_len = (-len(raw_tar_bytes)) % 512
    short_tar = raw_tar_bytes + (b"\x00" * pad_len)  # 0 trailing 512-byte zero EOF blocks!
    with _gz_mod.open(cut_ws / "results-CPU-Generic-arm-3.tar.gz", "wb") as gzf:
        gzf.write(short_tar)

    res_cut = _run_extract(cut_ws)
    assert res_cut["sqlite_count"] == 1
    assert res_cut["incomplete_attempt_stages"] == ["CPU-Generic-arm-3", "CPU-Generic-x86-1"]
    assert len(list((cut_ws / "cov").glob(".cbtscov.*.sqlite"))) == 1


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
    assert "CBTS_NATIVE_COLLECTION_FLAG=${cbtsNativeSw}" in pytest_cmd_body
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
            env=_sanitized_child_env(
                extra_env={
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
                }
            ),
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

    # 3. Missing prebuilt probes + absent compiler (with `CBTS_NATIVE_COLLECTION_FLAG=1`) ->
    #    does NOT fail setup or Python collection on either Slurm or Kubernetes!
    (prebuilt_dir / "libcbts_cuda_hook.so").unlink()
    dispatch.unlink()
    (sandbox_native / "libcbts_cuda_hook.so").write_bytes(b"stale")
    miss_in = {
        "gitlabCommit": expected_sha,
        "CBTS_NATIVE_COLLECTION_FLAG": "1",
        "LD_PRELOAD": "/usr/lib/libasan.so",
    }
    for k8s_mode in (False, True):
        env_missing = _run_worker(miss_in, k8s=k8s_mode)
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
        env=_sanitized_child_env(
            extra_env={
                "LD_PRELOAD": f"{tmp_path / 'cbts_native' / 'libcbts_cuda_hook.so'}:/usr/lib/libasan.so",
                "CBTS_COVERAGE_CONFIG": str(cov_cfg),
                "CBTS_NATIVE_SPOOL_DIR": str(tmp_path),
            }
        ),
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


def test_make_coveragerc_publishes_prebuilt_or_compiled_probe_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        env=_sanitized_child_env(
            extra_env={
                "CC": str(cc),
                "CBTS_NATIVE_DIR": str(out),
                "CBTS_PREBUILT_NATIVE_DIR": str(prebuilt),
                "CBTS_EXTERNAL_WHEEL": "true",
            }
        ),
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
        env=_sanitized_child_env(extra_env={"CC": str(cc)}),
        check=True,
        timeout=60,
    )
    assert (fresh_ws / "TensorRT-LLM/attribution/cbts_native/libcbts_cuda_hook.so").is_file()

    # Verify BOTH `0o775` untrusted directory rejection AND `0o700` `.install.lock` `O_NOFOLLOW` protection,
    # plus `enabled=False` never unlinking live probes in a shared directory!
    from cbts.coverage.collection.native_runtime import _prepare_worker_probes

    victim_file = tmp_path / "victim_target.txt"
    victim_file.write_text("keep-intact", encoding="utf-8")
    loose_root = tmp_path / "loose_probe_root"
    loose_root.mkdir(mode=0o775)
    os.chmod(loose_root, 0o775)
    (loose_root / ".install.lock").symlink_to(victim_file)
    with monkeypatch.context() as mp_loose:
        mp_loose.setenv("CBTS_NATIVE_DIR", str(loose_root))
        mp_loose.setenv("CBTS_STAGE", "A100X-PyTorch-1")
        mp_loose.setenv("SLURM_JOB_ID", "999")
        _prepare_worker_probes(str(repo_root))
    assert victim_file.read_text(encoding="utf-8") == "keep-intact"

    strict_root = tmp_path / "strict_probe_root"
    strict_root.mkdir(mode=0o700)
    os.chmod(strict_root, 0o700)
    (strict_root / ".install.lock").symlink_to(victim_file)
    err_buf = io.StringIO()
    orig_se = sys.stderr
    try:
        sys.stderr = err_buf
        with monkeypatch.context() as mp_strict:
            mp_strict.setenv("CBTS_NATIVE_DIR", str(strict_root))
            mp_strict.setenv("CBTS_STAGE", "A100X-PyTorch-1")
            mp_strict.setenv("SLURM_JOB_ID", "999")
            _prepare_worker_probes(str(repo_root))
    finally:
        sys.stderr = orig_se
    assert "cannot prepare" in err_buf.getvalue()
    assert victim_file.read_text(encoding="utf-8") == "keep-intact"

    shared_tmp = tmp_path / "shared_uid_default"
    shared_tmp.mkdir(mode=0o700)
    os.chmod(shared_tmp, 0o700)
    live_probe = shared_tmp / "libcbts_cuda_hook.so"
    live_probe.write_bytes(b"live-probe")
    os.chmod(live_probe, 0o700)
    with monkeypatch.context() as mp_dis:
        mp_dis.delenv("CBTS_NATIVE_DIR", raising=False)
        mp_dis.setattr("cbts.coverage.collection.native_runtime.os.getuid", lambda: 999999)
        orig_path_cls = Path
        mp_dis.setattr(
            "cbts.coverage.collection.native_runtime.Path",
            lambda p, *_a: (
                orig_path_cls(shared_tmp)
                if str(p) == "/tmp/cbts_native_999999"
                else orig_path_cls(p, *_a)
            ),
        )
        mp_dis.setenv("CBTS_NATIVE_COLLECTION_FLAG", "0")
        mp_dis.setenv("SLURM_LOCALID", "0")
        _prepare_worker_probes(str(repo_root))
    assert live_probe.read_bytes() == b"live-probe"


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
    assert "rawHead ==~ /[0-9a-fA-F]{40}/" in mr_groovy
    assert "rawBase ==~ /[0-9a-fA-F]{40}/" in mr_groovy
    assert "withEnv(prepEnv)" in mr_groovy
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

    # Verify collection eligibility gate source guards in `jenkins/L0_MergeRequest.groovy`.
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

    assert CMD_NATIVE_MODE == "off"


def test_python310_compatibility_and_subprocess_timeouts() -> None:
    """Enforce Python 3.10 AST/regex compatibility and bounded `timeout=` on test subprocess calls."""
    import ast as _ast_mod
    import re as _re_gate
    import shutil as _sh_re

    repo_root = _resolve_cbts_repo_root()
    cbts_pkg_root = repo_root / "jenkins" / "scripts" / "cbts"
    cbts_tst_root = Path(__file__).resolve().parent
    violations: list[str] = []
    for py_f in sorted([*cbts_pkg_root.rglob("*.py"), *cbts_tst_root.rglob("*.py")]):
        raw_txt = py_f.read_text(encoding="utf-8")
        try:
            tr_310 = _ast_mod.parse(raw_txt, filename=str(py_f), feature_version=(3, 10))
        except SyntaxError as exc:
            violations.append(f"{py_f.name}:{exc.lineno}: {exc.msg}")
            continue
        for nd in _ast_mod.walk(tr_310):
            if isinstance(nd, _ast_mod.JoinedStr):
                for fv in nd.values:
                    if isinstance(fv, _ast_mod.FormattedValue):
                        fv_seg = _ast_mod.get_source_segment(raw_txt, fv.value) or ""
                        if "\\" in fv_seg:
                            violations.append(f"{py_f.name}:{nd.lineno}: backslash in f-string")
            if (
                isinstance(nd, _ast_mod.Call)
                and isinstance(nd.func, _ast_mod.Attribute)
                and nd.func.attr
                in (
                    "compile",
                    "search",
                    "match",
                    "fullmatch",
                    "sub",
                    "findall",
                    "finditer",
                    "split",
                )
                and isinstance(nd.func.value, _ast_mod.Name)
                and nd.func.value.id == "re"
                and nd.args
                and isinstance(nd.args[0], _ast_mod.Constant)
                and isinstance(nd.args[0].value, str)
                and _re_gate.search(r"(?<!\\)(?:\+\+|\*\+|\?\+|\}\+|\(\?>)", nd.args[0].value)
            ):
                violations.append(f"{py_f.name}:{nd.lineno}: py311 regex {nd.args[0].value!r}")
    assert not violations, violations

    if py310 := _sh_re.which("python3.10"):
        subprocess.run(
            [
                py310,
                "-B",
                "-c",
                "import pathlib, sys\n"
                f"pkg = pathlib.Path({str(cbts_pkg_root)!r})\n"
                f"tst = pathlib.Path({str(cbts_tst_root)!r})\n"
                "for p in [*pkg.rglob('*.py'), *tst.rglob('*.py')]:\n"
                "    compile(p.read_bytes(), str(p), 'exec')\n"
                "sys.path.insert(0, str(pkg))\n"
                "import cbts.coverage.collection.toolchain_probe\n"
                "import cbts.coverage.collection.native_build_graph\n"
                "import cbts.coverage.collection.native_runtime\n"
                "import cbts.coverage.selection.native_file_selector\n",
            ],
            env=_sanitized_child_env(),
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )

    missing_to: list[str] = []
    for tf_py in sorted(cbts_tst_root.glob("*.py")):
        tree = _ast_mod.parse(tf_py.read_text(encoding="utf-8"), filename=str(tf_py))
        sp_aliases: set[str] = set()
        fn_aliases: set[str] = set()
        for n in _ast_mod.walk(tree):
            if isinstance(n, _ast_mod.Import):
                for a in n.names:
                    if a.name == "subprocess":
                        sp_aliases.add(a.asname or a.name)
            elif isinstance(n, _ast_mod.ImportFrom) and n.module == "subprocess":
                for a in n.names:
                    if a.name in ("run", "check_output", "check_call", "call"):
                        fn_aliases.add(a.asname or a.name)
        for n in _ast_mod.walk(tree):
            if not isinstance(n, _ast_mod.Call):
                continue
            f = n.func
            is_sp = (
                isinstance(f, _ast_mod.Attribute)
                and f.attr in ("run", "check_output", "check_call", "call")
                and isinstance(f.value, _ast_mod.Name)
                and f.value.id in sp_aliases
            ) or (isinstance(f, _ast_mod.Name) and f.id in fn_aliases)
            if is_sp and not any(
                kw.arg == "timeout"
                and not (isinstance(kw.value, _ast_mod.Constant) and kw.value.value is None)
                for kw in n.keywords
            ):
                missing_to.append(f"{tf_py.name}:{n.lineno}")
    assert not missing_to, f"CBTS test subprocess calls missing timeout: {missing_to}"
