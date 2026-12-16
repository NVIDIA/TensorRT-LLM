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


"""CPU/linker regression coverage for CUDA payload placement in final ELFs."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(sys.platform != "linux", reason="ELF tests require Linux"),
]
REPO_ROOT = Path(__file__).resolve().parents[3]


def _project(tmp_path: Path, body: str, cuda: bool = False) -> Path:
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++")):
        pytest.skip("CMake, Ninja and a C++ compiler are required")
    modules = tmp_path / "cmake/modules"
    templates = tmp_path / "cmake/templates"
    modules.mkdir(parents=True)
    templates.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "cpp/cmake/modules/tllm_cuda_elf.cmake", modules)
    shutil.copy(REPO_ROOT / "cpp/cmake/templates/cuda_fatbin.ld", templates)
    (tmp_path / "probe.cpp").write_text("""
extern "C" {
__attribute__((used, section(".nv_fatbin"))) const char payload[16] = {1};
__attribute__((used, section("__nv_relfatbin"))) const char relocated[16] = {2};
__attribute__((used, section(".nvFatBinSegment"))) int registration = 3;
int host_bss[16];
}
int main() { return payload[0] + relocated[0] + registration == 6 ? 0 : 1; }
""")
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.27)\n"
        f"project(elf_layout LANGUAGES CXX {'CUDA' if cuda else ''})\n"
        "include(cmake/modules/tllm_cuda_elf.cmake)\n" + body
    )
    return tmp_path / "build"


def _configure(tmp_path: Path, build: Path, cuda: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            "-G",
            "Ninja",
            *(["-DCMAKE_CUDA_ARCHITECTURES=80"] if cuda else []),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_cuda_layout_final_kinds_and_relink(tmp_path: Path) -> None:
    if not shutil.which("readelf"):
        pytest.skip("readelf is required")
    build = _project(
        tmp_path,
        """
add_library(shared SHARED probe.cpp)
add_library(module MODULE probe.cpp)
add_executable(program probe.cpp)
foreach(target shared module program)
  tllm_configure_cuda_elf(${target})
  tllm_configure_cuda_elf(${target})
  get_target_property(options ${target} LINK_OPTIONS)
  get_target_property(dependencies ${target} LINK_DEPENDS)
  list(LENGTH options option_count)
  list(LENGTH dependencies dependency_count)
  if(NOT option_count EQUAL 1 OR NOT dependency_count EQUAL 1)
    message(FATAL_ERROR "Layout policy must be idempotent")
  endif()
endforeach()
""",
    )
    configured = _configure(tmp_path, build)
    assert configured.returncode == 0, configured.stdout + configured.stderr
    subprocess.run(
        ["cmake", "--build", str(build)], capture_output=True, text=True, check=True, timeout=60
    )
    for name in ("libshared.so", "libmodule.so", "program"):
        result = subprocess.run(
            ["readelf", "-SW", str(build / name)], capture_output=True, text=True, check=True
        )
        sections = {
            match[1]: (int(match[2], 16), int(match[3], 16))
            for line in result.stdout.splitlines()
            if (
                match := re.search(
                    r"\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)",
                    line,
                )
            )
        }
        end_bss = sum(sections[".bss"])
        assert sections[".nv_fatbin"][0] >= end_bss
        assert sections["__nv_relfatbin"][0] >= end_bss
        assert sections[".nvFatBinSegment"][0] < end_bss
    subprocess.run([str(build / "program")], check=True, timeout=30)
    previous = (build / "program").stat().st_mtime_ns
    script = tmp_path / "cmake/templates/cuda_fatbin.ld"
    script.write_text(script.read_text() + "\n")
    relink = subprocess.run(
        ["cmake", "--build", str(build), "--verbose"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert (build / "program").stat().st_mtime_ns != previous
    assert " -c " not in relink.stdout


@pytest.mark.parametrize("platform", ["set(WIN32 TRUE)", "set(CMAKE_SYSTEM_NAME Darwin)"])
def test_cuda_layout_excludes_non_elf_platforms(tmp_path: Path, platform: str) -> None:
    build = _project(
        tmp_path,
        platform
        + """
add_library(probe SHARED probe.cpp)
tllm_configure_cuda_elf(probe)
get_target_property(layout probe TLLM_CUDA_ELF_LAYOUT)
get_target_property(options probe LINK_OPTIONS)
if(layout OR options)
  message(FATAL_ERROR "Non-ELF target received an ELF layout")
endif()
""",
    )
    result = _configure(tmp_path, build)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "setting",
    [
        "set(CMAKE_LINKER_TYPE LLD)",
        "set_property(TARGET probe PROPERTY LINKER_TYPE GOLD)",
        'set(CMAKE_LINKER "${CMAKE_COMMAND}")',
    ],
)
def test_cuda_layout_rejects_unsupported_linkers(tmp_path: Path, setting: str) -> None:
    build = _project(
        tmp_path,
        "add_library(probe SHARED probe.cpp)\n" + setting + "\ntllm_configure_cuda_elf(probe)\n",
    )
    result = _configure(tmp_path, build)
    assert result.returncode
    assert "CUDA ELF layout requires GNU ld (BFD)" in " ".join(result.stderr.split())


def test_cuda_layout_rejects_archive_policy_application(tmp_path: Path) -> None:
    build = _project(
        tmp_path, "add_library(probe STATIC probe.cpp)\ntllm_configure_cuda_elf(probe)\n"
    )
    result = _configure(tmp_path, build)
    assert result.returncode
    assert "CUDA ELF layout requires a final binary" in result.stderr


def test_cuda_layout_is_excluded_from_device_link(tmp_path: Path) -> None:
    if not shutil.which("nvcc"):
        pytest.skip("NVCC is required for host/device link separation")
    build = _project(
        tmp_path,
        """
add_library(probe SHARED probe.cu)
set_target_properties(probe PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
tllm_configure_cuda_elf(probe)
""",
        cuda=True,
    )
    (tmp_path / "probe.cu").write_text("__global__ void kernel() {}\n")
    result = _configure(tmp_path, build, cuda=True)
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run(
        ["cmake", "--build", str(build), "--verbose"],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    commands = result.stdout.splitlines()
    device_links = [line for line in commands if " -dlink " in line]
    assert device_links, result.stdout
    assert all("cuda_fatbin.ld" not in line for line in device_links)
    assert any("cuda_fatbin.ld" in line for line in commands)
