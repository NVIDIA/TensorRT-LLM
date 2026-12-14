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
"""Builds of a toy project that embeds cubin archives through cpp/cmake/modules/tllm_cubin_archive.cmake.

Each target's archives are extracted by one command; these tests check, under the
Ninja and Makefile generators, that the command runs once per change, keeps paths
with `@` and non-ASCII characters intact, finishes the work of a build that was
killed part-way through, and refuses an archive that no longer holds its cubin.
"""

from __future__ import annotations

import locale
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(
        shutil.which("cmake") is None
        or not any(shutil.which(cxx) for cxx in ("c++", "g++", "clang++")),
        reason="needs cmake and a C++ compiler",
    ),
]

MODULES = Path(__file__).resolve().parents[3] / "cpp" / "cmake" / "modules"
REPO_ROOT = Path(__file__).resolve().parents[3]
STEMS = ("KernelA", "KernelB", "KernelC")
EXTRACTING = "Extracting 3 cubins for cubins"
# CMake opens an archive whose path is not ASCII only under a UTF-8 locale; under the
# C locale it reads standard input instead and extracts nothing.
BUILD_ENV = {**os.environ, "LC_ALL": "C.UTF-8"}
GENERATORS = [
    pytest.param(
        "Ninja",
        marks=pytest.mark.skipif(shutil.which("ninja") is None, reason="needs ninja"),
    ),
    pytest.param(
        "Unix Makefiles",
        marks=pytest.mark.skipif(shutil.which("make") is None, reason="needs make"),
    ),
]


def _has_c_utf8_locale() -> bool:
    current = locale.setlocale(locale.LC_CTYPE)
    try:
        locale.setlocale(locale.LC_CTYPE, "C.UTF-8")
    except locale.Error:
        return False
    finally:
        locale.setlocale(locale.LC_CTYPE, current)
    return True


def _write_archive(archives: Path, stem: str, payload: bytes, member: str | None = None) -> None:
    """Write `<stem>.cubin.tar.zst` holding one file, `<stem>.cubin` unless `member` is given."""
    staging = archives.parent / "staging"
    staging.mkdir(exist_ok=True)
    name = member or f"{stem}.cubin"
    (staging / name).write_bytes(payload)
    subprocess.run(
        ["cmake", "-E", "tar", "cf", str(archives / f"{stem}.cubin.tar.zst"), "--zstd", name],
        cwd=staging,
        env=BUILD_ENV,
        check=True,
        timeout=60,
    )
    (staging / name).unlink()


def _configure(
    root: Path,
    archives: Path,
    generator: str | None = None,
    *,
    target_type: str = "STATIC",
    source_text: str | None = None,
    extra_cmake: str = "",
    cmake_args: tuple[str, ...] = (),
    nested_object_producer: bool = False,
) -> Path:
    project = root / "project"
    project.mkdir()
    if source_text is not None:
        (project / "consumer.cpp").write_text(source_text, encoding="utf-8")
        target_src = '"${CMAKE_CURRENT_SOURCE_DIR}/consumer.cpp"'
    else:
        target_src = '"${CMAKE_BINARY_DIR}/dummy.cpp"'
        extra_cmake = (
            'file(WRITE "${CMAKE_BINARY_DIR}/dummy.cpp" "int cubin_archive_test_dummy() { return 0; }\\n")\n'
            + extra_cmake
        )
    if nested_object_producer:
        kernels_dir = project / "kernels"
        kernels_dir.mkdir()
        (kernels_dir / "CMakeLists.txt").write_text(
            "add_library(cubins_obj OBJECT)\n"
            "set_property(TARGET cubins_obj PROPERTY POSITION_INDEPENDENT_CODE ON)\n"
            "include(tllm_cubin_archive)\n"
            f'tllm_add_cubin_archive_sources(cubins_obj "{archives.as_posix()}")\n',
            encoding="utf-8",
        )
        cubin_setup = (
            "add_subdirectory(kernels)\n"
            f"add_library(cubins {target_type} {target_src})\n"
            "target_link_libraries(cubins PRIVATE cubins_obj)\n"
            "include(tllm_cubin_archive)\n"
            "tllm_configure_cubin_lrodata_layout(cubins)\n"
        )
    else:
        cubin_setup = (
            f"add_library(cubins {target_type} {target_src})\n"
            "include(tllm_cubin_archive)\n"
            f'tllm_add_cubin_archive_sources(cubins "{archives.as_posix()}")\n'
        )
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(cubin_archive_test LANGUAGES CXX)\n"
        f'list(APPEND CMAKE_MODULE_PATH "{MODULES.as_posix()}")\n'
        "set(TRTLLM_ABI_NAMESPACE _v1)\n" + cubin_setup + extra_cmake,
        encoding="utf-8",
    )
    build = root / "build"
    cmd = ["cmake", "-S", str(project), "-B", str(build), *cmake_args]
    if generator is not None:
        cmd.extend(["-G", generator])
    subprocess.run(
        cmd,
        env=BUILD_ENV,
        check=True,
        capture_output=True,
        timeout=300,
    )
    return build


def _build(build: Path, *, verbose: bool = False) -> subprocess.CompletedProcess:
    cmd = ["cmake", "--build", str(build)]
    if verbose:
        cmd.append("--verbose")
    return subprocess.run(cmd, env=BUILD_ENV, capture_output=True, text=True, timeout=300)


def _project_with_archives(root: Path, generator: str) -> tuple[Path, Path, dict[str, bytes]]:
    archives = root / "archives"
    archives.mkdir(parents=True)
    payloads = {stem: f"{stem} payload".encode() for stem in STEMS}
    for stem, payload in payloads.items():
        _write_archive(archives, stem, payload)
    return archives, _configure(root, archives, generator), payloads


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize(
    "checkout",
    [
        "user@corp.com/trtllm@wip",
        pytest.param(
            "user@corp.com/trtllm@wip-é",
            marks=pytest.mark.skipif(not _has_c_utf8_locale(), reason="needs the C.UTF-8 locale"),
        ),
    ],
    ids=["at-signs", "at-signs-and-non-ascii"],
)
def test_one_extraction_per_change(tmp_path: Path, checkout: str, generator: str) -> None:
    archives, build, payloads = _project_with_archives(tmp_path / checkout, generator)

    first = _build(build)
    assert first.returncode == 0, first.stdout + first.stderr
    assert first.stdout.count(EXTRACTING) == 1
    for stem, payload in payloads.items():
        assert (build / "cubins" / f"{stem}.cubin").read_bytes() == payload

    unchanged = _build(build)
    assert unchanged.returncode == 0 and "Extracting" not in unchanged.stdout

    # A newer archive re-extracts its target once, and the next build has nothing to do.
    time.sleep(1.1)
    os.utime(archives / "KernelB.cubin.tar.zst")
    touched = _build(build)
    assert touched.returncode == 0 and touched.stdout.count(EXTRACTING) == 1
    after = _build(build)
    assert after.returncode == 0 and "Extracting" not in after.stdout


@pytest.mark.parametrize("generator", GENERATORS)
def test_build_killed_during_extraction_extracts_again(tmp_path: Path, generator: str) -> None:
    archives, build, _payloads = _project_with_archives(tmp_path, generator)
    assert _build(build).returncode == 0

    # KernelC's archive changes, and a build is killed after it has extracted KernelA and
    # KernelB again but before it reaches KernelC: those two cubins are newer than every
    # archive, while KernelC still has the old bytes.
    time.sleep(1.1)
    _write_archive(archives, "KernelC", b"KernelC payload v2")
    time.sleep(1.1)
    for stem in ("KernelA", "KernelB"):
        os.utime(build / "cubins" / f"{stem}.cubin")

    result = _build(build)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(EXTRACTING) == 1
    assert (build / "cubins" / "KernelC.cubin").read_bytes() == b"KernelC payload v2"
    assert b"KernelC payload v2" in (build / "libcubins.a").read_bytes()


@pytest.mark.parametrize("generator", GENERATORS)
def test_deleted_cubin_is_extracted_again(tmp_path: Path, generator: str) -> None:
    _archives, build, payloads = _project_with_archives(tmp_path, generator)
    assert _build(build).returncode == 0

    (build / "cubins" / "KernelB.cubin").unlink()
    result = _build(build)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (build / "cubins" / "KernelB.cubin").read_bytes() == payloads["KernelB"]


@pytest.mark.parametrize("generator", GENERATORS)
def test_archive_without_its_cubin_fails_instead_of_linking_a_stale_copy(
    tmp_path: Path, generator: str
) -> None:
    archives, build, _payloads = _project_with_archives(tmp_path, generator)
    assert _build(build).returncode == 0
    assert (build / "cubins" / "KernelB.cubin").exists()

    time.sleep(1.1)
    _write_archive(archives, "KernelB", b"renamed", member="Renamed.cubin")
    result = _build(build)
    assert result.returncode != 0
    assert "did not contain KernelB.cubin" in result.stdout + result.stderr
    assert not (build / "cubins" / "KernelB.cubin").exists()


_READELF_SECTION_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(?P<name>\S+)\s+\S+\s+"
    r"(?P<addr>[0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+(?P<size>[0-9a-fA-F]+)\s+"
    r"[0-9a-fA-F]+\s+(?P<flags>\S*)"
)


_READELF_LOAD_RE = re.compile(
    r"^\s*LOAD\s+0x[0-9a-fA-F]+\s+0x(?P<vaddr>[0-9a-fA-F]+)\s+0x[0-9a-fA-F]+\s+"
    r"0x[0-9a-fA-F]+\s+0x(?P<memsz>[0-9a-fA-F]+)\s+(?P<flags>[RWE ]+?)\s+0x[0-9a-fA-F]+\s*$"
)


def _read_elf_sections(binary_path: Path) -> list[tuple[str, int, int, str]]:
    out = subprocess.run(
        ["readelf", "-SW", str(binary_path)], check=True, capture_output=True, text=True, timeout=60
    ).stdout
    sections: list[tuple[str, int, int, str]] = []
    for line in out.splitlines():
        match = _READELF_SECTION_RE.match(line)
        if not match:
            continue
        flags = match.group("flags")
        sections.append(
            (
                match.group("name"),
                int(match.group("addr"), 16),
                int(match.group("size"), 16),
                "" if flags.isdigit() else flags,
            )
        )
    return sections


def _read_elf_load_segments(binary_path: Path) -> list[tuple[int, int, str]]:
    out = subprocess.run(
        ["readelf", "-lW", str(binary_path)], check=True, capture_output=True, text=True, timeout=60
    ).stdout
    segments: list[tuple[int, int, str]] = []
    for line in out.splitlines():
        match = _READELF_LOAD_RE.match(line)
        if not match:
            continue
        segments.append(
            (
                int(match.group("vaddr"), 16),
                int(match.group("memsz"), 16),
                match.group("flags").replace(" ", ""),
            )
        )
    return segments


@pytest.mark.skipif(
    platform.machine() == "x86_64" and shutil.which("readelf") is None,
    reason="needs readelf to verify x86_64 section layout",
)
@pytest.mark.parametrize(
    "linker_flag",
    [
        pytest.param(
            "-fuse-ld=bfd",
            marks=pytest.mark.skipif(shutil.which("ld.bfd") is None, reason="needs ld.bfd"),
            id="bfd",
        ),
        pytest.param(
            "-fuse-ld=lld",
            marks=pytest.mark.skipif(shutil.which("ld.lld") is None, reason="needs ld.lld"),
            id="lld",
        ),
        pytest.param(
            "-fuse-ld=gold",
            marks=pytest.mark.skipif(shutil.which("ld.gold") is None, reason="needs ld.gold"),
            id="gold",
        ),
    ],
)
def test_incbin_section_layout_and_runtime_read(tmp_path: Path, linker_flag: str) -> None:
    """Verify cubin payload lands in SHF_X86_64_LARGE .lrodata while _len stays in .rodata on x86_64."""
    archives = tmp_path / "archives"
    archives.mkdir()
    payloads = {
        "KernelA": bytes(range(256)) * 16,
        "KernelB": b"cubin-payload-B-" + bytes(range(64)),
    }
    for stem, payload in payloads.items():
        _write_archive(archives, stem, payload)

    consumer_src = (
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "namespace tensorrt_llm { inline namespace _v1 { namespace kernels {\n"
        "extern unsigned char const KernelA_cubin[];\n"
        "extern unsigned char const KernelA_cubin_end[];\n"
        "extern unsigned int const KernelA_cubin_len;\n"
        "extern unsigned char const KernelB_cubin[];\n"
        "extern unsigned char const KernelB_cubin_end[];\n"
        "extern unsigned int const KernelB_cubin_len;\n"
        "} } }\n"
        "struct Entry { unsigned char const* data; unsigned char const* end; unsigned int len; };\n"
        "static Entry const g_entries[] = {\n"
        "    {tensorrt_llm::_v1::kernels::KernelA_cubin, tensorrt_llm::_v1::kernels::KernelA_cubin_end,\n"
        "     tensorrt_llm::_v1::kernels::KernelA_cubin_len},\n"
        "    {tensorrt_llm::_v1::kernels::KernelB_cubin, tensorrt_llm::_v1::kernels::KernelB_cubin_end,\n"
        "     tensorrt_llm::_v1::kernels::KernelB_cubin_len},\n"
        "};\n"
        "static char g_bss_probe[65536];\n"
        'extern "C" int verify_cubins() {\n'
        "    auto const len0 = static_cast<std::size_t>(g_entries[0].end - g_entries[0].data);\n"
        "    if (g_entries[0].len != 4096U || len0 != 4096U)\n"
        "        return 1;\n"
        "    for (unsigned int i = 0; i < g_entries[0].len; ++i) {\n"
        "        if (g_entries[0].data[i] != static_cast<unsigned char>(i & 0xFFU)) return 2;\n"
        "    }\n"
        "    if (g_entries[1].len != 80U || static_cast<std::size_t>(g_entries[1].end - g_entries[1].data) != 80U)\n"
        "        return 3;\n"
        "    if (g_entries[1].data[0] != 'c' || g_entries[1].data[15] != '-' || g_entries[1].data[79] != 63)\n"
        "        return 4;\n"
        "    g_bss_probe[0] = static_cast<char>(g_entries[0].data[1]);\n"
        "    return g_bss_probe[0] == 1 ? 0 : 5;\n"
        "}\n"
    )
    sibling_gold_cmake = ""
    if linker_flag == "-fuse-ld=lld" and shutil.which("ld.gold") is not None:
        sibling_gold_cmake = (
            'file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gold_sibling_src")\n'
            'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gold_sibling_src/CMakeLists.txt"\n'
            '  "set(CMAKE_SHARED_LINKER_FLAGS \\"-fuse-ld=gold\\")\\n"\n'
            '  "add_library(cubins_gold SHARED \\"${CMAKE_CURRENT_SOURCE_DIR}/consumer.cpp\\")\\n"\n'
            '  "target_link_libraries(cubins_gold PRIVATE cubins_obj)\\n"\n'
            '  "if(CMAKE_SYSTEM_PROCESSOR STREQUAL x86_64)\\n"\n'
            '  "  target_compile_options(cubins_gold PRIVATE -mcmodel=medium)\\n"\n'
            '  "  target_link_options(cubins_gold PRIVATE -Wl,--no-relax)\\n"\n'
            '  "endif()\\n"\n'
            '  "set_target_properties(cubins_gold PROPERTIES LINKER_TYPE GOLD)\\n"\n'
            '  "target_link_options(cubins_gold PRIVATE -Wl,-v)\\n"\n'
            '  "tllm_configure_cubin_lrodata_layout(cubins_gold)\\n")\n'
            'add_subdirectory("${CMAKE_CURRENT_BINARY_DIR}/gold_sibling_src" gold_sibling)\n'
        )
    extra_cmake = (
        "if(CMAKE_SYSTEM_PROCESSOR STREQUAL x86_64)\n"
        "  target_compile_options(cubins PRIVATE -mcmodel=medium)\n"
        "  target_link_options(cubins PRIVATE -Wl,--no-relax)\n"
        "endif()\n"
        "target_link_options(cubins PRIVATE -Wl,-v)\n"
        + sibling_gold_cmake
        + 'file(WRITE "${CMAKE_BINARY_DIR}/main.cpp"'
        ' "extern \\"C\\" int verify_cubins(); int main() { return verify_cubins(); }\\n")\n'
        'add_executable(runner "${CMAKE_BINARY_DIR}/main.cpp")\n'
        "target_link_libraries(runner PRIVATE cubins)\n"
    )
    build = _configure(
        tmp_path,
        archives,
        target_type="SHARED",
        source_text=consumer_src,
        extra_cmake=extra_cmake,
        cmake_args=(
            f"-DCMAKE_SHARED_LINKER_FLAGS={linker_flag}",
            "-DCMAKE_LINK_DEPENDS_USE_LINKER=FALSE",
        ),
        nested_object_producer=True,
    )
    res = _build(build, verbose=True)
    assert res.returncode == 0, res.stdout + res.stderr

    run = subprocess.run([str(build / "runner")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, f"runner failed with {run.returncode}: {run.stdout}{run.stderr}"

    if platform.machine() == "x86_64":
        obj_sections = [
            section for obj_path in build.rglob("*.o") for section in _read_elf_sections(obj_path)
        ]
        lrodata_secs = [
            section for section in obj_sections if section[0].startswith(".lrodata.tllm_incbin.")
        ]
        rodata_len_secs = [
            section for section in obj_sections if section[0].startswith(".rodata.tllm_incbin.")
        ]
        assert len(lrodata_secs) == len(payloads)
        assert all("A" in section[3] and "l" in section[3] for section in lrodata_secs)
        assert sorted(section[2] for section in lrodata_secs) == sorted(
            len(payload) for payload in payloads.values()
        )
        assert len(rodata_len_secs) == len(payloads)
        assert all(
            "A" in section[3] and "l" not in section[3] and section[2] == 4
            for section in rodata_len_secs
        )

        so_path = build / "libcubins.so"
        so_sections = {
            name: (addr, size, flags)
            for name, addr, size, flags in _read_elf_sections(so_path)
            if "A" in flags
        }
        assert {".lrodata", ".rodata", ".text", ".bss"} <= so_sections.keys()
        lrodata_addr, lrodata_size, lrodata_flags = so_sections[".lrodata"]
        rodata_addr, _, _ = so_sections[".rodata"]
        text_addr, _, _ = so_sections[".text"]
        bss_addr, bss_size, _ = so_sections[".bss"]
        bss_end = bss_addr + bss_size
        small_start = min(rodata_addr, text_addr)
        assert "l" in lrodata_flags
        assert "W" not in lrodata_flags and "X" not in lrodata_flags
        assert lrodata_size >= sum(len(payload) for payload in payloads.values())
        assert lrodata_addr + lrodata_size <= small_start or lrodata_addr >= bss_end

        covering_loads = [
            seg_flags
            for seg_vaddr, seg_memsz, seg_flags in _read_elf_load_segments(so_path)
            if seg_vaddr <= lrodata_addr and lrodata_addr + lrodata_size <= seg_vaddr + seg_memsz
        ]
        assert covering_loads, "expected a PT_LOAD segment covering .lrodata"
        assert all(seg_flags == "R" for seg_flags in covering_loads), covering_loads

        # Downstream binaries that only link libcubins.so must not inherit the link launcher or script,
        # and each target must actually link with its intended linker.
        combined_build = res.stdout + "\n" + res.stderr
        expected_linker_banner = {
            "-fuse-ld=bfd": "GNU ld",
            "-fuse-ld=lld": "LLD ",
            "-fuse-ld=gold": "GNU gold",
        }[linker_flag]
        assert expected_linker_banner in combined_build, combined_build

        build_lines = res.stdout.splitlines()
        runner_link_lines = [
            line for line in build_lines if "main.cpp.o" in line and "-o runner" in line
        ]
        assert runner_link_lines, f"expected verbose build output for runner link:\n{res.stdout}"
        assert all(
            "tllm_incbin_lrodata.lds" not in line and "tllm_link_cubin_lrodata.py" not in line
            for line in runner_link_lines
        ), runner_link_lines
        if sibling_gold_cmake:
            gold_so = build / "gold_sibling" / "libcubins_gold.so"
            assert "GNU gold" in combined_build, combined_build
            gold_comment = subprocess.run(
                ["readelf", "-p", ".comment", str(gold_so)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout
            assert "Linker: LLD" not in gold_comment, gold_comment
            gold_secs = {
                name: (addr, size, flags)
                for name, addr, size, flags in _read_elf_sections(gold_so)
                if "A" in flags
            }
            g_la, g_ls, g_lf = gold_secs[".lrodata"]
            g_ba, g_bs, _ = gold_secs[".bss"]
            assert "l" in g_lf and g_la >= g_ba + g_bs, gold_secs

        pc32_window = 2 * 1024 * 1024 * 1024
        text_to_bss_pct = 100.0 * (bss_end - text_addr) / pc32_window
        wider_start = min(
            addr
            for name, (addr, size, flags) in so_sections.items()
            if name in {".text", ".rodata", ".nv_fatbin"} and "l" not in flags and size > 0
        )
        wider_pct = 100.0 * (bss_end - wider_start) / pc32_window
        if linker_flag == "-fuse-ld=lld":
            assert wider_pct > text_to_bss_pct

        checker_script = REPO_ROOT / "scripts" / "check_elf_section_layout.py"
        if wider_pct > text_to_bss_pct:
            between_pct = (text_to_bss_pct + wider_pct) / 2.0
            between_run = subprocess.run(
                [
                    sys.executable,
                    str(checker_script),
                    str(so_path),
                    "--max-window-pct",
                    f"{between_pct:.12f}",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert between_run.returncode == 0, between_run.stdout + between_run.stderr

        pass_run = subprocess.run(
            [sys.executable, str(checker_script), str(so_path), "--max-window-pct", "85"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert pass_run.returncode == 0, pass_run.stdout + pass_run.stderr
        below_text_pct = text_to_bss_pct / 2.0
        fail_run = subprocess.run(
            [
                sys.executable,
                str(checker_script),
                str(so_path),
                "--max-window-pct",
                f"{below_text_pct:.12f}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert fail_run.returncode == 1, fail_run.stdout + fail_run.stderr
        disabled_run = subprocess.run(
            [sys.executable, str(checker_script), str(so_path), "--max-window-pct", "0"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert disabled_run.returncode == 0, disabled_run.stdout + disabled_run.stderr
