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
"""Tests for jenkins/scripts/check_cpp_test_bundle.py.

The script reads the symbols of the packaged C++ test programs with nm and fails when embedded
kernels are held by more than one file. The tests feed it symbol listings written here, so they
need neither a compiler nor nm.

Output is read with capfd, not capsys: tests/unittest/conftest.py has an autouse fixture that takes
capfd, and pytest refuses a test that holds both.
"""

import importlib.util
import subprocess
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPT_PATH = REPO_ROOT / "jenkins" / "scripts" / "check_cpp_test_bundle.py"
NAMESPACE = "tensorrt_llm::_v1::kernels::"
MB = 1_000_000
PROGRAM = "tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest"
LIBRARY = "tests/unit_tests/kernels/libtllm_test_fmha.so"

# What nm prints for a file with two embedded kernels of 0x400 and 0x100 bytes. Each kernel has a
# start, an end and a length symbol. The last three lines are not kernels: a function whose
# signature mentions a kernel, a static initializer, and a start symbol without its end.
NM_LISTING = """\
0000000000001000 R tensorrt_llm::_v1::kernels::FmhaSm107aKernel_QkvE4m3Causal_cubin
0000000000001400 R tensorrt_llm::_v1::kernels::FmhaSm107aKernel_QkvE4m3Causal_cubin_end
0000000000001400 R tensorrt_llm::_v1::kernels::FmhaSm107aKernel_QkvE4m3Causal_cubin_len
0000000000002000 R tensorrt_llm::_v1::kernels::cubin_fmha_v2_flash_attention_fp16_sm90_cu_cubin
0000000000002100 R tensorrt_llm::_v1::kernels::cubin_fmha_v2_flash_attention_fp16_sm90_cu_cubin_end
0000000000002100 R tensorrt_llm::_v1::kernels::cubin_fmha_v2_flash_attention_fp16_sm90_cu_cubin_len
0000000000000800 T tensorrt_llm::_v1::kernels::load(unsigned char const*, Fmha_cubin_end)
0000000000000900 t _GLOBAL__sub_I_fmha_cubin.cpp
0000000000003000 R tensorrt_llm::_v1::kernels::FmhaSm107aKernel_NoEnd_cubin
"""


@pytest.fixture(scope="module")
def script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("check_cpp_test_bundle", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _listing(sizes: dict[str, int]) -> str:
    """Returns the symbol lines nm prints for embedded kernels of the given sizes in bytes."""
    lines = []
    address = 0x1000
    for name, size in sizes.items():
        lines.append(f"{address:016x} R {NAMESPACE}{name}_cubin")
        lines.append(f"{address + size:016x} R {NAMESPACE}{name}_cubin_end")
        lines.append(f"{address + size:016x} R {NAMESPACE}{name}_cubin_len")
        address += size + 64
    return "\n".join(lines) + "\n"


def _two_kernels(megabytes_each: int) -> str:
    return _listing(
        {"FmhaSm107aKernel_A": megabytes_each * MB, "FmhaSm100aKernel_B": megabytes_each * MB}
    )


def test_kernel_size_is_the_distance_between_start_and_end_symbols(script):
    assert script.parse_kernels(NM_LISTING) == {
        f"{NAMESPACE}FmhaSm107aKernel_QkvE4m3Causal_cubin": 0x400,
        f"{NAMESPACE}cubin_fmha_v2_flash_attention_fp16_sm90_cu_cubin": 0x100,
    }


def test_one_holder_passes(script, capfd):
    kernels_by_file = {LIBRARY: script.parse_kernels(_two_kernels(600)), PROGRAM: {}}

    assert script.check(kernels_by_file, files_scanned=2, max_duplicate_mb=50) == 0

    out = capfd.readouterr().out
    assert "Scanned 2 ELF files: 2 embedded kernels." in out
    assert f"{LIBRARY}: 2 kernels, 1200.0 MB" in out
    assert "more than once" not in out


def test_second_copy_above_the_limit_fails_and_names_the_files(script, capfd):
    kernels = script.parse_kernels(_two_kernels(30))

    status = script.check({LIBRARY: kernels, PROGRAM: dict(kernels)}, 2, max_duplicate_mb=50)

    assert status == 1
    out = capfd.readouterr().out
    assert "ERROR: 2 embedded kernels (60.0 MB) are packaged more than once" in out
    assert f"2 kernels, 60.0 MB: {PROGRAM}, {LIBRARY}" in out
    assert "cpp/tests/AGENTS.md" in out


def test_second_copy_below_the_limit_passes_and_is_reported(script, capfd):
    kernels = script.parse_kernels(_two_kernels(10))

    status = script.check({LIBRARY: kernels, PROGRAM: dict(kernels)}, 2, max_duplicate_mb=50)

    assert status == 0
    out = capfd.readouterr().out
    assert "NOTE: 2 embedded kernels (20.0 MB) are packaged more than once" in out
    assert f"2 kernels, 20.0 MB: {PROGRAM}, {LIBRARY}" in out
    assert "ERROR" not in out


def test_bundle_without_embedded_kernels_fails(script, capfd):
    assert script.check({PROGRAM: {}}, files_scanned=1, max_duplicate_mb=50) == 1

    assert "ERROR: no embedded kernel was found" in capfd.readouterr().out


def test_shared_kernels_are_grouped_by_the_files_that_hold_them(script):
    kernels_by_file = {
        "lib.so": {"a": 40 * MB, "b": 30 * MB, "c": 5 * MB, "d": 1 * MB},
        "first": {"a": 40 * MB, "b": 30 * MB, "c": 5 * MB},
        "second": {"c": 5 * MB},
    }

    assert script.find_shared_kernels(kernels_by_file) == [
        script.SharedKernels(files=("first", "lib.so"), count=2, extra_bytes=70 * MB),
        # Three files hold it, so two of the copies are extra.
        script.SharedKernels(files=("first", "lib.so", "second"), count=1, extra_bytes=10 * MB),
    ]


class Bundle:
    """A bundle folder whose files' symbols come from listings set by the test."""

    def __init__(self, script: types.ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = root
        self.listed: list[str] = []
        self._script = script
        self._listings: dict[str, str] = {}
        monkeypatch.setattr(script, "_list_symbols", self._list_symbols)

    def add_elf(self, relative_path: str, listing: str) -> None:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x7fELF\x02\x01\x01" + bytes(57))
        self._listings[relative_path] = listing

    def add_text(self, relative_path: str) -> None:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("add_test(fmhaDsv4EpilogueFusionTest)\n", encoding="utf-8")

    def check(self, *options: str) -> int:
        return self._script.main([str(self.root), *options])

    def _list_symbols(self, path: Path) -> str:
        relative_path = path.relative_to(self.root).as_posix()
        self.listed.append(relative_path)
        return self._listings[relative_path]


@pytest.fixture
def bundle(script, tmp_path, monkeypatch) -> Bundle:
    return Bundle(script, tmp_path / "cpp-test-bundle" / "cpp" / "build", monkeypatch)


def test_only_elf_files_are_scanned(bundle, capfd):
    bundle.add_elf(LIBRARY, _two_kernels(600))
    bundle.add_elf("tests/unit_tests/common/stringUtilsTest", "0000000000001000 T main\n")
    bundle.add_text("tests/unit_tests/kernels/CTestTestfile.cmake")
    bundle.add_text("CTestTestfile.cmake.in")

    assert bundle.check() == 0

    assert sorted(bundle.listed) == ["tests/unit_tests/common/stringUtilsTest", LIBRARY]
    assert "Scanned 2 ELF files: 2 embedded kernels." in capfd.readouterr().out


def test_second_copy_fails_the_command(bundle, capfd):
    bundle.add_elf(LIBRARY, _two_kernels(600))
    bundle.add_elf(PROGRAM, _two_kernels(600))

    assert bundle.check() == 1

    out = capfd.readouterr().out
    assert f"2 kernels, 1200.0 MB: {PROGRAM}, {LIBRARY}" in out


def test_limit_option_changes_the_limit(bundle):
    bundle.add_elf(LIBRARY, _two_kernels(30))
    bundle.add_elf(PROGRAM, _two_kernels(30))

    assert bundle.check() == 1
    assert bundle.check("--max-duplicate-mb", "100") == 0
    assert bundle.check("--max-duplicate-mb", "59.9") == 1
    assert bundle.check("--max-duplicate-mb", "60") == 0


def test_missing_folder_is_reported_as_unable_to_run(script, tmp_path, capfd):
    assert script.main([str(tmp_path / "absent")]) == 2

    assert "is not a folder" in capfd.readouterr().err


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError(2, "No such file or directory", "nm"),
        subprocess.CalledProcessError(1, ["nm"], stderr="nm: file format not recognized"),
    ],
    ids=["nm_missing", "nm_fails"],
)
def test_unusable_nm_is_reported_as_unable_to_run(script, tmp_path, monkeypatch, capfd, failure):
    (tmp_path / "program").write_bytes(b"\x7fELF" + bytes(60))

    def run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(script.subprocess, "run", run)

    assert script.main([str(tmp_path)]) == 2

    captured = capfd.readouterr()
    assert "ERROR" in captured.err
    assert "Scanned" not in captured.out
