# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

import json
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]


def _requirement(name: str, manifest: str = "requirements.txt") -> Requirement:
    for line in (REPO_ROOT / manifest).read_text().splitlines():
        # Trailing comments are common in these manifests and are not part of
        # the PEP 508 grammar, so Requirement() would reject the whole line.
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(f"{name}"):
            requirement = Requirement(line)
            if requirement.name == name:
                return requirement
    raise AssertionError(f"Missing requirement for {name} in {manifest}")


def _minimum_version(requirement: Requirement) -> Version:
    lower_bounds = [
        Version(specifier.version)
        for specifier in requirement.specifier
        if specifier.operator in {">", ">="}
    ]
    assert lower_bounds, f"Missing minimum version for {requirement.name}"
    return max(lower_bounds)


def test_web_framework_security_floors() -> None:
    fastapi = _requirement("fastapi")
    instrumentator = _requirement("prometheus_fastapi_instrumentator")
    starlette = _requirement("starlette")

    assert _minimum_version(fastapi) >= Version("0.136.3")
    assert Version("0.121.3") not in fastapi.specifier
    # Deliberately no upper bound on fastapi. The cap this PR removes is what
    # pinned Starlette below 1.x in the first place, and fastapi has carried no
    # starlette ceiling since 0.133.0 (0.134.0-0.141.1 all declare
    # starlette>=0.46.0 unbounded), so re-capping would recreate the same
    # deadlock a release later.
    assert _minimum_version(instrumentator) >= Version("8.1.0")
    assert _minimum_version(starlette) >= Version("1.3.1")
    assert Version("0.50.0") not in starlette.specifier


def test_openai_floor_is_at_least_1_108_1() -> None:
    # Checks the requirement floor only. tensorrt_llm/serve imports Responses API types from
    # openai at module load. The newest, PartReasoningText (response_content_part_added_event /
    # response_content_part_done_event), is in 1.108.1 and later; with 1.108.0 importing
    # tensorrt_llm.serve.responses_utils fails.
    openai = _requirement("openai")

    assert _minimum_version(openai) >= Version("1.108.1")
    assert Version("1.108.0") not in openai.specifier


def test_gitpython_constraint_floor() -> None:
    gitpython = _requirement("gitpython", "constraints.txt")

    assert gitpython.marker is None
    assert _minimum_version(gitpython) >= Version("3.2.1")
    assert Version("3.1.55") not in gitpython.specifier
    assert Version("3.2.0") not in gitpython.specifier


def test_uvicorn_security_floor() -> None:
    uvicorn = _requirement("uvicorn")

    assert uvicorn.marker is None
    assert _minimum_version(uvicorn) >= Version("0.41.0")
    assert Version("0.3.2") not in uvicorn.specifier
    assert Version("0.40.0") not in uvicorn.specifier


def test_mcp_server_web_security_floors() -> None:
    mcp_manifests = sorted(
        (REPO_ROOT / "examples" / "scaffolding" / "mcp").glob("*/pyproject.toml")
    )
    assert mcp_manifests, "Expected standalone MCP server manifests"

    for manifest in mcp_manifests:
        project = tomllib.loads(manifest.read_text())["project"]
        requires_python = SpecifierSet(project.get("requires-python", ""))
        requirements = [Requirement(dep) for dep in project.get("dependencies", [])]

        uvicorn_reqs = [req for req in requirements if canonicalize_name(req.name) == "uvicorn"]
        assert uvicorn_reqs, f"Missing uvicorn requirement in {manifest}"
        for py_ver in ("3.10", "3.11", "3.12", "3.14"):
            if Version(py_ver) not in requires_python:
                continue
            matched_uvicorn = [
                req
                for req in uvicorn_reqs
                if req.marker is None or req.marker.evaluate({"python_version": py_ver})
            ]
            assert matched_uvicorn, f"Missing uvicorn floor for Python {py_ver} in {manifest}"
            assert all(
                _minimum_version(req) >= Version("0.41.0")
                and Version("0.3.2") not in req.specifier
                and Version("0.40.0") not in req.specifier
                for req in matched_uvicorn
            ), f"Uvicorn floor too low for Python {py_ver} in {manifest}"

            starlette_reqs = [
                req for req in requirements if canonicalize_name(req.name) == "starlette"
            ]
            matched_starlette = [
                req
                for req in starlette_reqs
                if req.marker is None or req.marker.evaluate({"python_version": py_ver})
            ]
            assert matched_starlette, f"Missing starlette floor for Python {py_ver} in {manifest}"
            expected_starlette = (
                Version("1.3.1") if Version(py_ver) < Version("3.11") else Version("1.10.0")
            )
            assert all(
                _minimum_version(req) >= expected_starlette
                and Version("0.50.0") not in req.specifier
                for req in matched_starlette
            ), f"Starlette floor too low for Python {py_ver} in {manifest}"


def _minimum_or_pinned_version(requirement: Requirement) -> Version:
    bounds = [
        Version(specifier.version)
        for specifier in requirement.specifier
        if specifier.operator in {"==", ">=", ">"}
    ]
    assert bounds, f"Missing minimum or pinned version for {requirement.name}"
    return max(bounds)


def test_transformers_version_floor() -> None:
    minimum = Version("5.25.0")
    for manifest in ("requirements.txt", "triton_backend/requirements.txt"):
        transformers_req = _requirement("transformers", manifest)
        assert transformers_req.marker is None
        assert _minimum_or_pinned_version(transformers_req) >= minimum

        lockfile = REPO_ROOT / "security_scanning" / Path(manifest).parent / "poetry.lock"
        packages = tomllib.loads(lockfile.read_text())["package"]
        versions = [Version(pkg["version"]) for pkg in packages if pkg["name"] == "transformers"]
        assert versions and min(versions) >= minimum, f"Check the Transformers pin in {lockfile}"


def test_abseil_cpp_fetch_content_floor() -> None:
    manifest = json.loads((REPO_ROOT / "3rdparty/fetch_content.json").read_text())
    abseil = next(dep for dep in manifest["dependencies"] if dep.get("name") == "abseil-cpp")
    assert Version(abseil["git_tag"]) >= Version("20260526.0")


@pytest.mark.parametrize("is_ngc_release", ["0", "1"])
def test_rockylinux_git_lfs_gated_on_is_ngc_release(tmp_path, is_ngc_release: str) -> None:
    script = REPO_ROOT / "docker/common/install_base.sh"
    lines = script.read_text().splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("install_gcctoolset_rockylinux()")
    )
    end = next((i for i in range(start + 1, len(lines)) if lines[i] == "}"), None)
    assert end is not None, "Missing closing brace for install_gcctoolset_rockylinux()"
    fn_body = "\n".join(lines[start : end + 1])
    assert "cleanup" not in fn_body
    assert "init_ubuntu" not in fn_body
    env_file = tmp_path / "env"
    log_file = tmp_path / "dnf.log"
    driver = (
        f"{fn_body}\n"
        f'ENV="{env_file}"; '
        f'dnf() {{ printf "%s\n" "$*" >> "{log_file}"; }}; '
        f"IS_NGC_RELEASE={is_ngc_release} install_gcctoolset_rockylinux"
    )
    subprocess.run(["bash", "-c", driver], check=True, timeout=60)
    dnf_calls = log_file.read_text()
    if is_ngc_release == "1":
        assert "git-lfs" not in dnf_calls
    else:
        assert "git-lfs" in dnf_calls
