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
"""Exercise the decoder CMake owner using small host stand-ins for CUDA TUs."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.cpu_only
REPO_ROOT = Path(__file__).resolve().parents[3]


def _wheel_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_wheel", REPO_ROOT / "scripts/build_wheel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("windows", "fast"), [(False, True), (False, False), (True, False)])
def test_logical_decoder_owns_backends_and_wheel_artifacts(
    tmp_path: Path, windows: bool, fast: bool
) -> None:
    if sys.platform != "linux" or not all(shutil.which(tool) for tool in ("cmake", "ninja", "nm")):
        pytest.skip("Linux and native CMake build tools are required")
    decoder = tmp_path / "decoderMaskedMultiheadAttention"
    decoder.mkdir()
    cmake = REPO_ROOT / "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/CMakeLists.txt"
    (decoder / "CMakeLists.txt").write_text(
        'file(GLOB_RECURSE host_sources "*.cu")\n'
        "set_source_files_properties(${host_sources} PROPERTIES LANGUAGE CXX)\n" + cmake.read_text()
    )
    wrapper = decoder / "decoderXQAImplJIT/nvrtcWrapper"
    wrapper.mkdir(parents=True)
    (wrapper / "CMakeLists.txt").write_text("add_library(nvrtc_wrapper_src INTERFACE)\n")
    private = "#ifndef MMHA_PRIVATE\n#error Missing implementation usage\n#endif\n"
    public = "#ifdef MMHA_PRIVATE\n#error Implementation usage leaked\n#endif\n"
    (tmp_path / "environment.cpp").write_text('extern "C" int environment() { return 0; }\n')
    (decoder / "decoderXQARunner.cpp").write_text(private + "int xqa() { return 0; }\n")
    (decoder / "cascadeAttentionKernel.cu").write_text(
        private + 'extern "C" int environment();\n'
        'extern "C" int cascade_workspace() { return 5 + environment(); }\n'
    )
    heads = (32, 64, 128, 48, 80, 96, 104, 112, 144, 160, 192, 224, 256)
    (decoder / "instantiation").mkdir()
    for head in heads:
        (decoder / f"instantiation/decoderMaskedMultiheadAttention{head}_half.cu").write_text(
            private + 'extern "C" int environment();\n'
            f'extern "C" int head_{head}() {{ return {head} + environment(); }}\n'
        )
    (tmp_path / "decoderMaskedMultiheadAttention.cu").write_text(
        public + 'extern "C" int head_32(); extern "C" int head_256();\n'
        'extern "C" int cascade_workspace();\n'
        'extern "C" int decode() { return head_32() + head_256() + cascade_workspace(); }\n'
    )
    (tmp_path / "main.cpp").write_text(
        public + 'extern "C" int decode(); int main() { return decode() == 293 ? 0 : 1; }\n'
    )
    modules = (REPO_ROOT / "cpp/cmake/modules").as_posix()
    ownership = (REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelSourceOwnership.cmake").as_posix()
    linking = (REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelLinking.cmake").as_posix()
    disabled = ";".join(
        f"decoderMaskedMultiheadAttention/instantiation/decoderMaskedMultiheadAttention{head}_half.cu"
        for head in heads
        if fast and head not in (32, 64, 128, 256)
    )
    ownership_options = f"DISABLED_SOURCES {disabled}" if disabled else ""
    (tmp_path / "CMakeLists.txt").write_text(f'''cmake_minimum_required(VERSION 3.27)
project(decoder_component LANGUAGES CXX)
list(APPEND CMAKE_MODULE_PATH "{modules}")
include(cuda_configuration)
include("{linking}")
include("{ownership}")
set(WIN32 {"TRUE" if windows else "FALSE"})
set(FAST_BUILD {"ON" if fast else "OFF"})
set(CMAKE_CUDA_ARCHITECTURES 86-real)
set(CMAKE_CUDA_ARCHITECTURES_ORIG 89)
set(CMAKE_CUDA_MIN_ARCHITECTURE_HAS_ACCEL 90)
set(CMAKE_CUDA_MIN_ARCHITECTURE_HAS_FAMILY 100)
add_library(common_cuda INTERFACE)
add_library(tllm::common_cuda ALIAS common_cuda)
add_library(trtllm_gen_fmha_interface INTERFACE)
add_library(common_environment STATIC environment.cpp)
set_target_properties(common_environment PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(common_environment INTERFACE MMHA_PRIVATE)
add_library(tllm::common_environment ALIAS common_environment)
set_source_files_properties(decoderMaskedMultiheadAttention.cu
  decoderMaskedMultiheadAttention/cascadeAttentionKernel.cu PROPERTIES LANGUAGE CXX)
add_subdirectory(decoderMaskedMultiheadAttention)
tllm_add_attention_decode_component()
get_target_property(logical tllm::kernel_attention_decode ALIASED_TARGET)
get_target_property(legacy tllm::kernel_mmha ALIASED_TARGET)
if(NOT logical STREQUAL legacy)
  message(FATAL_ERROR "Compatibility alias does not identify the logical component")
endif()
get_target_property(cascade_archs tllm_kernel_cascade_attention CUDA_ARCHITECTURES)
if(NOT cascade_archs STREQUAL "86-real")
  message(FATAL_ERROR "Cascade architecture coverage changed")
endif()
if(WIN32)
  if(NOT TLLM_KERNEL_COMPONENT_TARGETS STREQUAL
      "tllm_kernel_cascade_attention;tllm_kernel_mmha_instantiations;tllm_kernel_mmha")
    message(FATAL_ERROR "Windows static retention changed")
  endif()
else()
  if(NOT TLLM_KERNEL_COMPONENT_TARGETS STREQUAL "tllm_kernel_mmha")
    message(FATAL_ERROR "Linux facade must not whole-archive shard implementations")
  endif()
  foreach(shard decoder_attention_0 decoder_attention_1)
    set_target_properties(${{shard}} PROPERTIES OUTPUT_NAME "test_${{shard}}")
    get_target_property(layout ${{shard}} TLLM_CUDA_ELF_LAYOUT)
    if(NOT layout)
      message(FATAL_ERROR "Decoder shard lacks the CUDA ELF layout policy")
    endif()
  endforeach()
endif()
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE tllm::kernel_attention_decode)
tllm_check_kernel_source_ownership(TARGETS tllm_kernel_mmha {ownership_options})
''')
    build = tmp_path / "build"
    multi_config = not windows and not fast
    generator = "Ninja Multi-Config" if multi_config else "Ninja"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            "-G",
            generator,
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build),
            "--config",
            "Release",
            "--target",
            "consumer",
            "decoder_attention_src",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    executable = build / "Release/consumer" if multi_config else build / "consumer"
    subprocess.run([str(executable)], check=True, timeout=30)
    manifest = build / "tllm_decoder_libraries-Release.txt"
    if windows:
        assert not manifest.exists()
        return
    libraries = [Path(line) for line in manifest.read_text().splitlines()]
    assert [path.name for path in libraries] == [
        "libtest_decoder_attention_0.so",
        "libtest_decoder_attention_1.so",
    ]
    symbols = []
    for path in libraries:
        result = subprocess.run(
            ["nm", "-D", "--defined-only", str(path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        symbols.append({line.split()[-1] for line in result.stdout.splitlines()})
    assert "cascade_workspace" in symbols[0]
    assert "cascade_workspace" not in symbols[1]
    assert {f"head_{head}" for head in heads if head in (32, 64, 128)} <= symbols[0]
    expected_extra = (
        {"head_256"} if fast else {f"head_{head}" for head in heads if head not in (32, 64, 128)}
    )
    assert {symbol for symbol in symbols[1] if symbol.startswith("head_")} == expected_extra
    package = tmp_path / "package/libs"
    package.mkdir(parents=True)
    _wheel_builder().install_decoder_libs(build, package, "Release", shutil.copy)
    for path in libraries:
        assert (package / path.name).read_bytes() == path.read_bytes()
    for order in (libraries, list(reversed(libraries))):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ctypes, os, sys; "
                "handles = [ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_GLOBAL) "
                "for p in sys.argv[1:]]; "
                'print("decode-ready", flush=True)',
                *map(str, order),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "decode-ready" in result.stdout


@pytest.mark.parametrize("case", ["missing", "empty", "duplicate", "missing_artifact"])
def test_decoder_staging_rejects_incomplete_artifacts(tmp_path: Path, case: str) -> None:
    build, package = tmp_path / "build", tmp_path / "package"
    build.mkdir()
    package.mkdir()
    manifest = build / "tllm_decoder_libraries-Release.txt"
    artifact = build / "libdecoder_attention_0.so"
    artifact.write_bytes(b"ELF")
    if case != "missing":
        text = {
            "empty": "",
            "duplicate": f"{artifact}\n{artifact}\n",
            "missing_artifact": f"{artifact}\n{build / 'libdecoder_attention_1.so'}\n",
        }[case]
        manifest.write_text(text)
    with pytest.raises((FileNotFoundError, ValueError)):
        _wheel_builder().install_decoder_libs(build, package, "Release", shutil.copy)
    assert not list(package.iterdir())
