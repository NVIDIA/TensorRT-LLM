# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Exercise the CUTLASS generator's CMake launch without a CUDA toolchain."""

import json
import os
import re
import shutil
import subprocess
import venv
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_CMAKE_FILE = (
    Path(__file__).resolve().parents[3]
    / "cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_kernel_generation.cmake"
)

# The product build requires this version (cpp/CMakeLists.txt), and the launch uses
# `cmake -E env --modify`, which needs CMake 3.25 or newer.
_MIN_CMAKE_VERSION = (3, 27)

_GENERATOR = """
import argparse
import json
import os
from pathlib import Path

import cutlass_library

parser = argparse.ArgumentParser()
parser.add_argument('-a')
parser.add_argument('-o')
args = parser.parse_args()
if os.environ.get('CUTLASS_TEST_FAIL_GENERATOR') == '1':
    raise SystemExit(17)
observed = {'source': cutlass_library.SOURCE, 'architectures': args.a}
if os.environ.get('CUTLASS_TEST_EXPECT_CALLER_MODULE') == '1':
    import caller_module
    observed['caller_module'] = caller_module.VALUE
output = Path(args.o)
output.mkdir(parents=True, exist_ok=True)
(output / 'observed.json').write_text(json.dumps(observed))
"""


def _cmake_version(cmake: str) -> tuple[int, ...]:
    output = subprocess.check_output([cmake, "--version"], text=True, timeout=30)
    match = re.search(r"cmake version (\d+)\.(\d+)", output)
    assert match, f"Cannot parse the CMake version from: {output!r}"
    return tuple(int(part) for part in match.groups())


def _require_cmake() -> str:
    """Return a usable CMake, or skip the test locally and fail it in CI."""
    cmake = shutil.which("cmake")
    problem = None
    if cmake is None:
        problem = "CMake was not found on PATH"
    elif _cmake_version(cmake) < _MIN_CMAKE_VERSION:
        problem = f"{cmake} is older than {'.'.join(map(str, _MIN_CMAKE_VERSION))}"
    if problem is None:
        return cmake
    # The CI pytest command line sets stageName; the CI images install a new enough CMake,
    # so a missing CMake there is an image problem and must not turn into a silent skip.
    if os.environ.get("stageName"):
        pytest.fail(f"{problem}; the CI image must provide it to run this test")
    pytest.skip(f"{problem}; it is required to exercise the generator launch")


def _configure(
    directory: Path,
    *,
    caller_pythonpath: bool = False,
    fail_generator: bool = False,
    pinned_package: bool = True,
    fetched_source: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    cmake = _require_cmake()

    source = directory / "source with spaces"
    build = directory / "build with spaces"
    python_env = directory / "python with spaces"
    source.mkdir()
    (source / "python").mkdir()
    venv.EnvBuilder(with_pip=False).create(python_env)
    python = python_env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    environment.pop("PYTHONPATH", None)
    environment.pop("CUTLASS_TEST_EXPECT_CALLER_MODULE", None)
    environment.pop("CUTLASS_TEST_FAIL_GENERATOR", None)
    site_packages = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            env=environment,
            text=True,
            timeout=30,
        ).strip()
    )
    (site_packages / "cutlass_library.py").write_text("SOURCE = 'installed shadow'\n")
    pinned_python = build / "_deps/cutlass-src/python"
    pinned_python.mkdir(parents=True)
    if pinned_package:
        (pinned_python / "cutlass_library").mkdir()
        (pinned_python / "cutlass_library/__init__.py").write_text("SOURCE = 'pinned checkout'\n")
    (pinned_python / "setup_library.py").write_text(
        "from pathlib import Path\n"
        "Path(__file__).with_name('setup-was-run').touch()\n"
        "raise RuntimeError('Configure must not install Python packages')\n"
    )
    (source / "python/generate_kernels.py").write_text(_GENERATOR)
    if caller_pythonpath:
        caller = directory / "caller modules"
        caller.mkdir()
        (caller / "caller_module.py").write_text("VALUE = 'caller dependency'\n")
        (caller / "cutlass_library.py").write_text("SOURCE = 'caller shadow'\n")
        environment["PYTHONPATH"] = str(caller)
        environment["CUTLASS_TEST_EXPECT_CALLER_MODULE"] = "1"
    if fail_generator:
        environment["CUTLASS_TEST_FAIL_GENERATOR"] = "1"

    # Include only the product's generator file; it needs no CUDA compiler. Like the
    # product CMakeLists.txt, this project looks up the generator under its own python/.
    (source / "CMakeLists.txt").write_text(
        f"cmake_minimum_required(VERSION {'.'.join(map(str, _MIN_CMAKE_VERSION))})\n"
        "project(CutlassGeneratorLaunch LANGUAGES NONE)\n"
        f'include("{_CMAKE_FILE.as_posix()}")\n'
    )
    arguments = [
        cmake,
        "-S",
        str(source),
        "-B",
        str(build),
        f"-DPython3_EXECUTABLE={python}",
        "-DCMAKE_CUDA_ARCHITECTURES_ORIG=90;100",
    ]
    if fetched_source is not None:
        # FetchContent sets cutlass_SOURCE_DIR in the product build.
        arguments.append(f"-Dcutlass_SOURCE_DIR={fetched_source}")
    return subprocess.run(
        arguments,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("caller_pythonpath", [False, True])
def test_generator_imports_pinned_source_without_installing(
    tmp_path: Path, caller_pythonpath: bool
) -> None:
    result = _configure(tmp_path, caller_pythonpath=caller_pythonpath)
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "build with spaces/cutlass_instantiations/observed.json"
    observed = json.loads(output.read_text())
    assert observed["source"] == "pinned checkout"
    assert observed["architectures"] == "90;100"
    if caller_pythonpath:
        assert observed["caller_module"] == "caller dependency"
    assert not (tmp_path / "build with spaces/_deps/cutlass-src/python/setup-was-run").exists()


def test_generator_failure_stops_configuration(tmp_path: Path) -> None:
    result = _configure(tmp_path, fail_generator=True)
    assert result.returncode != 0
    assert "Failed to generate internal CUTLASS kernel instantiations due to 17" in result.stderr
    assert not (tmp_path / "build with spaces/_deps/cutlass-src/python/setup-was-run").exists()


def test_missing_pinned_package_stops_configuration(tmp_path: Path) -> None:
    # Another cutlass_library is importable from site-packages and the caller's PYTHONPATH,
    # so only the configure-time check keeps the generator from silently using it.
    result = _configure(tmp_path, caller_pythonpath=True, pinned_package=False)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "The pinned CUTLASS Python package was not found" in result.stderr
    assert not (tmp_path / "build with spaces/cutlass_instantiations/observed.json").exists()


def test_overridden_cutlass_location_stops_configuration(tmp_path: Path) -> None:
    # The pinned package is present at the fixed location, so only the location check can
    # report that CUTLASS was fetched somewhere else.
    result = _configure(tmp_path, fetched_source=tmp_path / "overridden cutlass")
    assert result.returncode != 0, result.stdout + result.stderr
    # CMake wraps long messages, so compare with whitespace collapsed.
    message = " ".join(result.stderr.split())
    assert "FetchContent overrides of the CUTLASS location are not supported" in message
    assert not (tmp_path / "build with spaces/cutlass_instantiations/observed.json").exists()


def test_matching_cutlass_location_is_accepted(tmp_path: Path) -> None:
    result = _configure(tmp_path, fetched_source=tmp_path / "build with spaces/_deps/cutlass-src")
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "build with spaces/cutlass_instantiations/observed.json"
    assert json.loads(output.read_text())["source"] == "pinned checkout"


def test_symlinked_cutlass_location_is_accepted(tmp_path: Path) -> None:
    # A re-configure through another spelling of the build path, such as a symlink, reports
    # the same fetched directory under a different string.
    alias = tmp_path / "alias of build"
    try:
        alias.symlink_to(tmp_path / "build with spaces", target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Cannot create a directory symlink: {error}")
    result = _configure(tmp_path, fetched_source=alias / "_deps/cutlass-src")
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "build with spaces/cutlass_instantiations/observed.json"
    assert json.loads(output.read_text())["source"] == "pinned checkout"
