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
"""Exercise the real wheel packager with a minimal, CPU-only staging tree."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENGINE_V1_PROTO_NAMES: tuple[str, ...] = (
    "capabilities",
    "common",
    "control",
    "disagg",
    "output",
    "request",
    "session",
    "stats",
)
_STUB_CONTRACT_GENERATOR = """\
import argparse
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "_real_generate_contract_protos", {real_generator!r}
)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

parser = argparse.ArgumentParser()
parser.add_argument("--proto-root", type=Path, required=True)
parser.add_argument("--out-dir", type=Path, required=True)
args = parser.parse_args()

with open({invocations_log!r}, "a", encoding="utf-8") as log_fh:
    log_fh.write("invoked\\n")

_, tree_digest = mod._sha256_tree(args.proto_root)
artifacts = {{
    "__init__.py": b"# regenerated\\n",
    mod._MARKER_NAME: mod._marker_content(tree_digest),
}}
for name in mod._PROTO_NAMES:
    artifacts[f"{{name}}_pb2.py"] = b"# regenerated\\n"
    artifacts[f"{{name}}_pb2.pyi"] = b"# regenerated\\n"
mod.write_artifacts(args.out_dir, artifacts)
"""


def _stage_minimal_package(staging: Path, *, include_engine_v1_generated: bool = True) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    files = [
        "setup.py",
        "README.md",
        "LICENSE",
        "tensorrt_llm/version.py",
        "tensorrt_llm/llmapi/trtllm-llmapi-launch",
        "tensorrt_llm/llmapi/_llmapi_process_guard.py",
        "tensorrt_llm/llmapi/_llmapi_mpi_stop.py",
        "tensorrt_llm/serve/render/trtllm-render",
    ]
    files += [path.name for path in _REPO_ROOT.glob("requirements*.txt")]
    for name in files:
        destination = staging / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_REPO_ROOT / name, destination)
    # Packaging checks only need these paths; no native modules are imported or built.
    placeholder_files = [
        "tensorrt_llm/__init__.py",
        "tensorrt_llm/bindings/__init__.py",
        "tensorrt_llm/grpc/openengine/_generated/openengine_pb2.py",
        "3rdparty/fmha_sm100/__init__.py",
        "ATTRIBUTIONS.md",
    ]
    if include_engine_v1_generated:
        placeholder_files.append("tensorrt_llm/contracts/engine/v1/_generated/__init__.py")
        placeholder_files.extend(
            f"tensorrt_llm/contracts/engine/v1/_generated/{proto}_pb2.py"
            for proto in _ENGINE_V1_PROTO_NAMES
        )
    for name in placeholder_files:
        path = staging / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    shutil.copytree(_REPO_ROOT / "tensorrt_llm/schemas", staging / "tensorrt_llm/schemas")


def _clean_packaging_env() -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "TRTLLM_USE_PRECOMPILED",
        "TRTLLM_PRECOMPILED_LOCATION",
        "TRTLLM_PRECOMPILED_LINK",
        "TRTLLM_WHEEL_STAGING_DIR",
    ):
        env.pop(name, None)
    return env


@pytest.mark.parametrize("missing_schema", [False, True])
def test_wheel_contains_serving_schemas(tmp_path: Path, missing_schema: bool) -> None:
    staging = tmp_path / "package"
    _stage_minimal_package(staging)
    schemas = _REPO_ROOT / "tensorrt_llm/schemas"
    if missing_schema:
        (staging / "tensorrt_llm/schemas/trtllm-serve-config.schema.json").unlink()

    result = subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel"],
        cwd=staging,
        env=_clean_packaging_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if missing_schema:
        assert result.returncode != 0
        assert "Missing configuration schema" in result.stderr
        return
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((staging / "dist").glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        scripts = {Path(name).name for name in wheel.namelist() if ".data/scripts/" in name}
        assert {
            "trtllm-llmapi-launch",
            "_llmapi_process_guard.py",
            "_llmapi_mpi_stop.py",
        } <= scripts
        names = {
            name
            for name in wheel.namelist()
            if name.startswith("tensorrt_llm/schemas/") and name.endswith(".json")
        }
        expected = {f"tensorrt_llm/schemas/{path.name}" for path in schemas.glob("*.json")}
        assert len(expected) == 3
        assert names == expected
        for name in names:
            assert wheel.read(name) == (_REPO_ROOT / name).read_bytes()


def test_wheel_refreshes_staged_fmha_artifacts(tmp_path: Path) -> None:
    staging = tmp_path / "package"
    _stage_minimal_package(staging)
    fmha = staging / "3rdparty/fmha_sm100"
    for relative in (
        "csrc/renamed.h",
        "csrc/kept.h",
        "cutlass/include/cutlass/deleted.h",
        "cutlass/include/cutlass/kept.h",
        "_aot/old/manifest.json",
        "_aot/old/kernel.so",
    ):
        path = fmha / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    build = tmp_path / "build-state"
    build.mkdir()
    (staging / "build").symlink_to(build, target_is_directory=True)

    env = _clean_packaging_env()
    command = [sys.executable, "setup.py", "bdist_wheel"]
    result = subprocess.run(
        command, cwd=staging, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((staging / "dist").glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        assert "fmha_sm100/_aot/old/kernel.so" in wheel.namelist()
        assert "fmha_sm100/csrc/renamed.h" in wheel.namelist()

    (fmha / "csrc/renamed.h").rename(fmha / "csrc/new.h")
    (fmha / "cutlass/include/cutlass/deleted.h").unlink()
    shutil.rmtree(fmha / "_aot")
    new = fmha / "_aot/new/kernel.so"
    new.parent.mkdir(parents=True)
    new.write_bytes(b"new")
    result = subprocess.run(
        command,
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with zipfile.ZipFile(wheels[0]) as wheel:
        entries = set(wheel.namelist())
        assert {
            "fmha_sm100/csrc/kept.h",
            "fmha_sm100/csrc/new.h",
            "fmha_sm100/cutlass/include/cutlass/kept.h",
            "fmha_sm100/_aot/new/kernel.so",
        } <= entries
        assert (
            not {
                "fmha_sm100/csrc/renamed.h",
                "fmha_sm100/cutlass/include/cutlass/deleted.h",
                "fmha_sm100/_aot/old/kernel.so",
                "fmha_sm100/_aot/old/manifest.json",
            }
            & entries
        )


@pytest.mark.parametrize(
    "case",
    [
        "stale_precompiled_regular_files",
        "stale_symlinks_without_owned_marker",
        "unowned_unknown_file_preserved",
    ],
)
def test_engine_v1_contract_bindings_regeneration(tmp_path: Path, case: str) -> None:
    """Verify setup.py clears stale precompiled bindings while preserving unowned user files."""
    staging = tmp_path / "package"
    _stage_minimal_package(staging, include_engine_v1_generated=False)

    proto_dir = staging / "contracts" / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    for proto in _ENGINE_V1_PROTO_NAMES:
        (proto_dir / f"{proto}.proto").write_text(
            f'syntax = "proto3"; package trtllm.engine.v1; // {proto}\n',
            encoding="utf-8",
        )

    invocations_log = tmp_path / "generator_invocations.log"
    stub_generator = staging / "scripts" / "generate_contract_protos.py"
    stub_generator.parent.mkdir(parents=True)
    stub_generator.write_text(
        _STUB_CONTRACT_GENERATOR.format(
            real_generator=str(_REPO_ROOT / "scripts" / "generate_contract_protos.py"),
            invocations_log=str(invocations_log),
        ),
        encoding="utf-8",
    )

    gen_dir = staging / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    gen_dir.mkdir(parents=True)
    external_dir = tmp_path / "external_build"

    if case == "stale_precompiled_regular_files":
        (gen_dir / "__init__.py").write_text("# stale precompiled\n", encoding="utf-8")
        for proto in _ENGINE_V1_PROTO_NAMES:
            (gen_dir / f"{proto}_pb2.py").write_text("# stale precompiled\n", encoding="utf-8")
        pycache = gen_dir / "__pycache__"
        pycache.mkdir()
        (pycache / "common_pb2.cpython-311.pyc").write_bytes(b"stale")
    elif case == "stale_symlinks_without_owned_marker":
        external_dir.mkdir()
        external_files = [
            "__init__.py",
            ".contracts-generated",
            *(f"{proto}_pb2.py" for proto in _ENGINE_V1_PROTO_NAMES),
            *(f"{proto}_pb2.pyi" for proto in _ENGINE_V1_PROTO_NAMES),
        ]
        for filename in external_files:
            target = external_dir / filename
            content = (
                "tree_digest=sha256-tree-v1:stale\n"
                if filename == ".contracts-generated"
                else "# external target\n"
            )
            target.write_text(content, encoding="utf-8")
            (gen_dir / filename).symlink_to(target)
    elif case == "unowned_unknown_file_preserved":
        (gen_dir / "common_pb2.py").write_text("# stale\n", encoding="utf-8")
        (gen_dir / "hand_authored.py").write_text("# keep me\n", encoding="utf-8")

    env = _clean_packaging_env()
    result = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    if case == "unowned_unknown_file_preserved":
        assert result.returncode != 0
        assert "missing .contracts-generated ownership marker" in result.stderr
        assert (gen_dir / "hand_authored.py").read_text(encoding="utf-8") == "# keep me\n"
        assert (gen_dir / "common_pb2.py").read_text(encoding="utf-8") == "# stale\n"
        return

    assert result.returncode == 0, result.stdout + result.stderr
    marker = gen_dir / ".contracts-generated"
    assert marker.is_file() and not marker.is_symlink()
    assert (gen_dir / "common_pb2.py").read_text(encoding="utf-8") == "# regenerated\n"
    assert len(invocations_log.read_text(encoding="utf-8").splitlines()) == 1

    if case == "stale_symlinks_without_owned_marker":
        assert (external_dir / "common_pb2.py").read_text(encoding="utf-8") == "# external target\n"
        assert (external_dir / ".contracts-generated").read_text(
            encoding="utf-8"
        ) == "tree_digest=sha256-tree-v1:stale\n"

    # A second run with matching live tree_digest must reuse _generated without regenerating.
    second = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert second.returncode == 0, second.stdout + second.stderr
    assert len(invocations_log.read_text(encoding="utf-8").splitlines()) == 1


def test_resolve_protoc_cmd_returns_resolved_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative --protoc paths resolve to absolute paths so subprocess skips PATH lookup."""
    import importlib.util

    generator_path = _REPO_ROOT / "scripts" / "generate_contract_protos.py"
    spec = importlib.util.spec_from_file_location("_generate_contract_protos_mod", generator_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    local_protoc = tmp_path / "protoc"
    local_protoc.write_text("#!/bin/sh\necho 'libprotoc 30.0'\n", encoding="utf-8")
    local_protoc.chmod(0o755)
    monkeypatch.chdir(tmp_path)

    cmd = mod._resolve_protoc_cmd("./protoc", False)
    assert cmd == [str(local_protoc.resolve())]
    assert Path(cmd[0]).is_absolute()


@pytest.mark.parametrize("source_kind", ["directory", "wheel"])
@pytest.mark.parametrize("existing_kind", ["symlink_dir", "hardlinked_files"])
def test_precompiled_extraction_detaches_linked_engine_v1_generated_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
    existing_kind: str,
) -> None:
    """Extracting precompiled bindings must not write through symlinked or hard-linked `_generated`."""
    import ast
    import re

    setup_py = _REPO_ROOT / "setup.py"
    wanted_names = (
        "is_visual_gen_native_artifact",
        "stage_visual_gen_native_libs",
        "should_skip_precompiled_package_data",
        "warn_on_build_skew",
        "extract_from_precompiled",
    )
    tree = ast.parse(setup_py.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted_names
    ]
    assert {node.name for node in nodes} == set(wanted_names)
    namespace: dict[str, object] = {"os": os, "re": re, "Path": Path}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(setup_py), "exec"), namespace)
    extract_fn = namespace["extract_from_precompiled"]
    assert callable(extract_fn)

    # Original build tree whose generated bindings must stay untouched.
    orig_build = tmp_path / "orig_cmake_build" / "_generated"
    orig_build.mkdir(parents=True)
    orig_files: dict[str, str] = {
        "__init__.py": "# original build init\n",
        ".contracts-generated": "tree_digest=sha256-tree-v1:orig\n",
    }
    for proto in _ENGINE_V1_PROTO_NAMES:
        orig_files[f"{proto}_pb2.py"] = f"# original build {proto}\n"
        orig_files[f"{proto}_pb2.pyi"] = f"# original build {proto} stub\n"
    for fname, content in orig_files.items():
        (orig_build / fname).write_text(content, encoding="utf-8")

    # Destination checkout pre-populated with either a symlinked _generated dir or hard-linked files.
    checkout = tmp_path / "checkout"
    dst_parent = checkout / "tensorrt_llm" / "contracts" / "engine" / "v1"
    dst_parent.mkdir(parents=True)
    dst_gen = dst_parent / "_generated"
    if existing_kind == "symlink_dir":
        dst_gen.symlink_to(orig_build)
    else:
        dst_gen.mkdir()
        for fname in orig_files:
            os.link(orig_build / fname, dst_gen / fname)

    # New precompiled source with a complete set of distinct generated bindings.
    new_files: dict[str, str] = {
        "__init__.py": "# new precompiled init\n",
        ".contracts-generated": "tree_digest=sha256-tree-v1:new\n",
    }
    for proto in _ENGINE_V1_PROTO_NAMES:
        new_files[f"{proto}_pb2.py"] = f"# new precompiled {proto}\n"
        new_files[f"{proto}_pb2.pyi"] = f"# new precompiled {proto} stub\n"
    if source_kind == "directory":
        precompiled_src = tmp_path / "precompiled_dir"
        src_gen = precompiled_src / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
        src_gen.mkdir(parents=True)
        for fname, content in new_files.items():
            (src_gen / fname).write_text(content, encoding="utf-8")
        (precompiled_src / "3rdparty" / "fmha_sm100").mkdir(parents=True)
        (precompiled_src / "3rdparty" / "fmha_sm100" / "__init__.py").write_text(
            "", encoding="utf-8"
        )
        location = str(precompiled_src)
    else:
        wheel_path = tmp_path / "tensorrt_llm-0.0.0-cp311-cp311-linux_x86_64.whl"
        with zipfile.ZipFile(wheel_path, "w") as whl:
            whl.writestr("fmha_sm100/__init__.py", "")
            for fname, content in new_files.items():
                whl.writestr(f"tensorrt_llm/contracts/engine/v1/_generated/{fname}", content)
        location = str(wheel_path)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package_data = [
        "contracts/engine/v1/_generated/*.py",
        "contracts/engine/v1/_generated/*.pyi",
        "contracts/engine/v1/_generated/.contracts-generated",
    ]
    monkeypatch.delenv("TRTLLM_PRECOMPILED_LINK", raising=False)
    monkeypatch.chdir(checkout)
    extract_fn(location, package_data, str(workspace))

    assert dst_gen.is_dir() and not dst_gen.is_symlink()
    for fname, expected_new in new_files.items():
        dst_path = dst_gen / fname
        orig_path = orig_build / fname
        assert dst_path.is_file() and not dst_path.is_symlink()
        assert dst_path.read_text(encoding="utf-8") == expected_new
        assert orig_path.read_text(encoding="utf-8") == orig_files[fname]
        assert dst_path.stat().st_ino != orig_path.stat().st_ino


@pytest.mark.parametrize("symlink_kind", ["symlink_dir", "symlink_file"])
def test_engine_v1_contract_bindings_early_returns_on_matching_digest_symlinks(
    tmp_path: Path, symlink_kind: str
) -> None:
    """Matching tree_digest inside a symlinked _generated dir or file hits cache and stays in place."""
    import hashlib

    staging = tmp_path / "package"
    _stage_minimal_package(staging, include_engine_v1_generated=False)

    proto_dir = staging / "contracts" / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    h = hashlib.sha256()
    for proto in sorted(_ENGINE_V1_PROTO_NAMES):
        proto_path = proto_dir / f"{proto}.proto"
        content = f'syntax = "proto3"; package trtllm.engine.v1; // {proto}\n'
        proto_path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(proto_path.read_bytes()).hexdigest()
        h.update(f"engine/v1/{proto}.proto\0{digest}\n".encode("utf-8"))
    live_digest = f"sha256-tree-v1:{h.hexdigest()}"

    invocations_log = tmp_path / "generator_invocations.log"
    stub_generator = staging / "scripts" / "generate_contract_protos.py"
    stub_generator.parent.mkdir(parents=True)
    stub_generator.write_text(
        _STUB_CONTRACT_GENERATOR.format(
            real_generator=str(_REPO_ROOT / "scripts" / "generate_contract_protos.py"),
            invocations_log=str(invocations_log),
        ),
        encoding="utf-8",
    )

    external_dir = tmp_path / "external_build"
    external_dir.mkdir()
    expected_files = [
        "__init__.py",
        ".contracts-generated",
        *(f"{proto}_pb2.py" for proto in _ENGINE_V1_PROTO_NAMES),
        *(f"{proto}_pb2.pyi" for proto in _ENGINE_V1_PROTO_NAMES),
    ]
    for filename in expected_files:
        content = (
            f"tree_digest={live_digest}\n"
            if filename == ".contracts-generated"
            else "# external matching-digest target\n"
        )
        (external_dir / filename).write_text(content, encoding="utf-8")

    gen_dir = staging / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    gen_dir.parent.mkdir(parents=True, exist_ok=True)
    if symlink_kind == "symlink_dir":
        gen_dir.symlink_to(external_dir)
    else:
        gen_dir.mkdir()
        for filename in expected_files:
            if filename == "common_pb2.py":
                (gen_dir / filename).symlink_to(external_dir / filename)
            else:
                shutil.copyfile(external_dir / filename, gen_dir / filename)

    env = _clean_packaging_env()
    result = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not invocations_log.exists()
    if symlink_kind == "symlink_dir":
        assert gen_dir.is_symlink()
        assert Path(os.readlink(gen_dir)) == external_dir
    else:
        assert gen_dir.is_dir() and not gen_dir.is_symlink()
        assert (gen_dir / "common_pb2.py").is_symlink()
        assert Path(os.readlink(gen_dir / "common_pb2.py")) == external_dir / "common_pb2.py"
    assert (gen_dir / "common_pb2.py").read_text(
        encoding="utf-8"
    ) == "# external matching-digest target\n"
    assert (external_dir / "common_pb2.py").read_text(
        encoding="utf-8"
    ) == "# external matching-digest target\n"
    assert list(gen_dir.parent.glob("._generated_old_*")) == []


def test_engine_v1_contract_bindings_regenerates_stale_symlink_dir(tmp_path: Path) -> None:
    """A stale symlinked _generated dir is replaced cleanly while keeping external target untouched."""
    staging = tmp_path / "package"
    _stage_minimal_package(staging, include_engine_v1_generated=False)

    proto_dir = staging / "contracts" / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    for proto in _ENGINE_V1_PROTO_NAMES:
        (proto_dir / f"{proto}.proto").write_text(
            f'syntax = "proto3"; package trtllm.engine.v1; // {proto}\n',
            encoding="utf-8",
        )

    invocations_log = tmp_path / "generator_invocations.log"
    stub_generator = staging / "scripts" / "generate_contract_protos.py"
    stub_generator.parent.mkdir(parents=True)
    stub_generator.write_text(
        _STUB_CONTRACT_GENERATOR.format(
            real_generator=str(_REPO_ROOT / "scripts" / "generate_contract_protos.py"),
            invocations_log=str(invocations_log),
        ),
        encoding="utf-8",
    )

    external_dir = tmp_path / "external_build"
    external_dir.mkdir()
    expected_files = [
        "__init__.py",
        ".contracts-generated",
        *(f"{proto}_pb2.py" for proto in _ENGINE_V1_PROTO_NAMES),
        *(f"{proto}_pb2.pyi" for proto in _ENGINE_V1_PROTO_NAMES),
    ]
    for filename in expected_files:
        content = (
            "tree_digest=sha256-tree-v1:stale\n"
            if filename == ".contracts-generated"
            else "# external stale target\n"
        )
        (external_dir / filename).write_text(content, encoding="utf-8")

    gen_dir = staging / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    gen_dir.parent.mkdir(parents=True, exist_ok=True)
    gen_dir.symlink_to(external_dir)

    env = _clean_packaging_env()
    result = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(invocations_log.read_text(encoding="utf-8").splitlines()) == 1
    assert gen_dir.is_dir() and not gen_dir.is_symlink()
    for filename in expected_files:
        path = gen_dir / filename
        assert path.is_file() and not path.is_symlink()
    assert (gen_dir / "common_pb2.py").read_text(encoding="utf-8") == "# regenerated\n"
    assert (external_dir / "common_pb2.py").read_text(
        encoding="utf-8"
    ) == "# external stale target\n"
    assert (external_dir / ".contracts-generated").read_text(
        encoding="utf-8"
    ) == "tree_digest=sha256-tree-v1:stale\n"
    assert list(gen_dir.parent.glob("._generated_old_*")) == []


@pytest.mark.parametrize("prior_kind", ["regular_dir", "symlink_dir"])
def test_engine_v1_contract_bindings_restores_prior_on_generator_failure(
    tmp_path: Path, prior_kind: str
) -> None:
    """When regeneration fails, the prior _generated dir or symlink is restored with no leftover backup."""
    staging = tmp_path / "package"
    _stage_minimal_package(staging, include_engine_v1_generated=False)

    proto_dir = staging / "contracts" / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    for proto in _ENGINE_V1_PROTO_NAMES:
        (proto_dir / f"{proto}.proto").write_text(
            f'syntax = "proto3"; package trtllm.engine.v1; // {proto}\n',
            encoding="utf-8",
        )

    invocations_log = tmp_path / "failing_generator_invocations.log"
    stub_generator = staging / "scripts" / "generate_contract_protos.py"
    stub_generator.parent.mkdir(parents=True)
    stub_generator.write_text(
        "import argparse\n"
        "import sys\n"
        "from pathlib import Path\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--proto-root', type=Path, required=True)\n"
        "parser.add_argument('--out-dir', type=Path, required=True)\n"
        "args = parser.parse_args()\n"
        f"with open({str(invocations_log)!r}, 'a', encoding='utf-8') as log_fh:\n"
        "    log_fh.write('invoked\\n')\n"
        "args.out_dir.mkdir(parents=True, exist_ok=True)\n"
        "(args.out_dir / 'partial_pb2.py').write_text('# partial\\n', encoding='utf-8')\n"
        "sys.exit('simulated protoc failure')\n",
        encoding="utf-8",
    )

    expected_files = [
        "__init__.py",
        ".contracts-generated",
        *(f"{proto}_pb2.py" for proto in _ENGINE_V1_PROTO_NAMES),
        *(f"{proto}_pb2.pyi" for proto in _ENGINE_V1_PROTO_NAMES),
    ]
    gen_dir = staging / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    gen_dir.parent.mkdir(parents=True, exist_ok=True)
    external_dir = tmp_path / "external_build"

    if prior_kind == "symlink_dir":
        external_dir.mkdir()
        for filename in expected_files:
            content = (
                "tree_digest=sha256-tree-v1:stale\n"
                if filename == ".contracts-generated"
                else "# prior external binding\n"
            )
            (external_dir / filename).write_text(content, encoding="utf-8")
        gen_dir.symlink_to(external_dir)
    else:
        gen_dir.mkdir()
        for filename in expected_files:
            content = (
                "tree_digest=sha256-tree-v1:stale\n"
                if filename == ".contracts-generated"
                else "# prior regular binding\n"
            )
            (gen_dir / filename).write_text(content, encoding="utf-8")

    env = _clean_packaging_env()
    result = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "simulated protoc failure" in result.stderr
    assert len(invocations_log.read_text(encoding="utf-8").splitlines()) == 1
    assert list(gen_dir.parent.glob("._generated_old_*")) == []
    assert not (gen_dir / "partial_pb2.py").exists()

    if prior_kind == "symlink_dir":
        assert gen_dir.is_symlink()
        assert Path(os.readlink(gen_dir)) == external_dir
        assert (gen_dir / "common_pb2.py").read_text(
            encoding="utf-8"
        ) == "# prior external binding\n"
        assert (external_dir / "common_pb2.py").read_text(
            encoding="utf-8"
        ) == "# prior external binding\n"
    else:
        assert gen_dir.is_dir() and not gen_dir.is_symlink()
        assert (gen_dir / "common_pb2.py").read_text(
            encoding="utf-8"
        ) == "# prior regular binding\n"
        assert (gen_dir / ".contracts-generated").read_text(
            encoding="utf-8"
        ) == "tree_digest=sha256-tree-v1:stale\n"


def test_precompiled_link_mode_copies_engine_v1_generated_and_skips_protoc(
    tmp_path: Path,
) -> None:
    """Link-mode precompiled extraction copies engine/v1/_generated as regular files so setup.py skips protoc."""
    import hashlib

    staging = tmp_path / "checkout"
    _stage_minimal_package(staging, include_engine_v1_generated=False)
    # Remove the placeholder fmha_sm100 so link-mode symlinks it from precompiled_dir.
    shutil.rmtree(staging / "3rdparty" / "fmha_sm100")

    proto_dir = staging / "contracts" / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    h = hashlib.sha256()
    for proto in sorted(_ENGINE_V1_PROTO_NAMES):
        proto_path = proto_dir / f"{proto}.proto"
        content = f'syntax = "proto3"; package trtllm.engine.v1; // {proto}\n'
        proto_path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(proto_path.read_bytes()).hexdigest()
        h.update(f"engine/v1/{proto}.proto\0{digest}\n".encode("utf-8"))
    live_digest = f"sha256-tree-v1:{h.hexdigest()}"

    # Install a generator stub that fails unconditionally if invoked (simulating missing protoc).
    invocations_log = tmp_path / "failing_generator_invocations.log"
    stub_generator = staging / "scripts" / "generate_contract_protos.py"
    stub_generator.parent.mkdir(parents=True)
    stub_generator.write_text(
        "import sys\n"
        f"with open({str(invocations_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write('invoked\\n')\n"
        "sys.exit('protoc should not be invoked when precompiled bindings match')\n",
        encoding="utf-8",
    )

    # Precompiled local checkout with matching generated bindings, a native .so, and fmha_sm100.
    precompiled_src = tmp_path / "precompiled_dir"
    src_gen = precompiled_src / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    src_gen.mkdir(parents=True)
    expected_gen_files = [
        "__init__.py",
        ".contracts-generated",
        *(f"{proto}_pb2.py" for proto in _ENGINE_V1_PROTO_NAMES),
        *(f"{proto}_pb2.pyi" for proto in _ENGINE_V1_PROTO_NAMES),
    ]
    for filename in expected_gen_files:
        content = (
            f"tree_digest={live_digest}\n"
            if filename == ".contracts-generated"
            else "# precompiled engine v1 binding\n"
        )
        (src_gen / filename).write_text(content, encoding="utf-8")

    src_lib = precompiled_src / "tensorrt_llm" / "libs" / "libtensorrt_llm.so"
    src_lib.parent.mkdir(parents=True)
    src_lib.write_bytes(b"fake-so")
    src_fmha = precompiled_src / "3rdparty" / "fmha_sm100"
    src_fmha.mkdir(parents=True)
    (src_fmha / "__init__.py").write_text("", encoding="utf-8")

    # Pre-seed a stale symlinked _generated dir to verify link-mode detaches it cleanly.
    stale_target = tmp_path / "stale_generated"
    stale_target.mkdir()
    (stale_target / "common_pb2.py").write_text("# stale target\n", encoding="utf-8")
    dst_gen = staging / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    dst_gen.parent.mkdir(parents=True, exist_ok=True)
    dst_gen.symlink_to(stale_target)

    env = _clean_packaging_env()
    env["TRTLLM_PRECOMPILED_LOCATION"] = str(precompiled_src)
    env["TRTLLM_PRECOMPILED_LINK"] = "1"
    result = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not invocations_log.exists()

    # Generated bindings are copied as regular local files with fresh inodes; stale target untouched.
    assert dst_gen.is_dir() and not dst_gen.is_symlink()
    for filename in expected_gen_files:
        dst_path = dst_gen / filename
        src_path = src_gen / filename
        assert dst_path.is_file() and not dst_path.is_symlink()
        assert dst_path.stat().st_ino != src_path.stat().st_ino
        assert dst_path.read_text(encoding="utf-8") == src_path.read_text(encoding="utf-8")
    assert (stale_target / "common_pb2.py").read_text(encoding="utf-8") == "# stale target\n"

    # Other precompiled artifacts remain symlinked under TRTLLM_PRECOMPILED_LINK=1.
    dst_lib = staging / "tensorrt_llm" / "libs" / "libtensorrt_llm.so"
    assert dst_lib.is_symlink()
    assert Path(os.readlink(dst_lib)) == src_lib.resolve()
    dst_fmha = staging / "3rdparty" / "fmha_sm100"
    assert dst_fmha.is_symlink()
    assert Path(os.readlink(dst_fmha)) == src_fmha.resolve()

    # A subsequent standalone setup.py --version without precompiled env also hits early-return.
    second = subprocess.run(
        [sys.executable, "setup.py", "--version"],
        cwd=staging,
        env=_clean_packaging_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert second.returncode == 0, second.stdout + second.stderr
    assert not invocations_log.exists()
