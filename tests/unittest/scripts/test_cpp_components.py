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

"""CPU-only regression coverage for CMake components and test helpers."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
REPO_ROOT = Path(__file__).resolve().parents[3]


def configure_kernel_ownership_fixture(tmp_path: Path, extra: str = "") -> Path:
    if not shutil.which("cmake") or not shutil.which("ninja"):
        pytest.skip("CMake and Ninja are required for ownership integration coverage")
    module = REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelSourceOwnership.cmake"
    (tmp_path / "owned.cpp").write_text("int owned() { return 1; }\n")
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(kernel_ownership LANGUAGES CXX)
include("{module.as_posix()}")
add_library(owner STATIC owned.cpp)
{extra}
tllm_check_kernel_source_ownership(TARGETS owner ${{other_targets}}
  ${{delegation}} ${{ownership_options}})
'''
    )
    return tmp_path / "build"


def test_new_kernel_file_fails_reconfiguration_before_compilation(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(tmp_path)
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    (tmp_path / "unowned.cpp").write_text("#error This file must not be compiled\n")
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "owner"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has no explicit owner: unowned.cpp" in result.stdout + result.stderr
    assert not list(build_dir.rglob("*.o"))


@pytest.mark.parametrize("case", ["disabled", "unowned", "missing", "compiled"])
def test_disabled_kernel_sources_are_explicit_and_uncompiled(tmp_path: Path, case: str) -> None:
    (tmp_path / "optional.cpp").write_text("#error Disabled kernel must not be compiled\n")
    source = "missing.cpp" if case == "missing" else "optional.cpp"
    extra = f"set(ownership_options DISABLED_SOURCES {source})"
    if case == "unowned":
        (tmp_path / "unowned.cpp").write_text("#error Undeclared kernel must not be compiled\n")
    elif case == "compiled":
        extra += "\nadd_library(other STATIC optional.cpp)\nset(other_targets other)"
    build_dir = configure_kernel_ownership_fixture(tmp_path, extra)
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    errors = {
        "unowned": "Kernel source has no explicit owner: unowned.cpp",
        "missing": "Disabled kernel source is not in the inventory: missing.cpp",
        "compiled": "Disabled kernel source has an owner: optional.cpp: other",
    }
    if case in errors:
        assert result.returncode
        assert errors[case] in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "owner"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )


def test_duplicate_kernel_owners_fail_configuration(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "add_library(other STATIC owned.cpp)\nset(other_targets other)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has multiple owners: owned.cpp: owner, other" in result.stderr


@pytest.mark.parametrize("source", ["backend/optional.cpp", "backend_extra/unowned.cpp"])
def test_backend_delegation_has_directory_boundaries(tmp_path: Path, source: str) -> None:
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend/CMakeLists.txt").write_text("# Optional backend owns its selection.\n")
    path = tmp_path / source
    path.parent.mkdir(exist_ok=True)
    path.write_text("int optional() { return 0; }\n")
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "set(delegation DELEGATED_DIRECTORIES backend)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if source.startswith("backend/"):
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode
        assert f"Kernel source has no explicit owner: {source}" in result.stderr


def test_missing_backend_definition_is_rejected(tmp_path: Path) -> None:
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "set(delegation DELEGATED_DIRECTORIES missing_backend)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Missing delegated kernel build: missing_backend" in result.stderr


def test_kernel_helper_keeps_implementation_usage_private(tmp_path: Path) -> None:
    if not shutil.which("cmake") or not shutil.which("ninja"):
        pytest.skip("CMake and Ninja are required for kernel helper integration coverage")
    module = (REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelComponents.cmake").read_text()
    start = module.index("function(add_tllm_kernel_library target)")
    end = module.index("endfunction()", start) + len("endfunction()")
    (tmp_path / "helper.cmake").write_text(module[start:end] + "\n")
    (tmp_path / "public.h").write_text("int component();\n")
    (tmp_path / "private.h").write_text("int implementation();\n")
    (tmp_path / "implementation.cpp").write_text("int implementation() { return 7; }\n")
    (tmp_path / "component.cpp").write_text(
        '#include "private.h"\n#ifndef PRIVATE_USAGE\n#error Missing private usage\n#endif\n'
        "int component() { return implementation(); }\n"
    )
    (tmp_path / "consumer.cpp").write_text(
        '#include "public.h"\n#ifdef PRIVATE_USAGE\n#error Private usage leaked\n#endif\n'
        "#ifndef PUBLIC_USAGE\n#error Missing public usage\n#endif\n"
        "int main() { return component() == 7 ? 0 : 1; }\n"
    )
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.27)
project(kernel_helper LANGUAGES CXX)
function(add_cuda_architectures)
endfunction()
add_library(common INTERFACE)
add_library(tllm::common_cuda ALIAS common)
add_library(public_headers INTERFACE)
target_compile_definitions(public_headers INTERFACE PUBLIC_USAGE)
add_library(implementation STATIC implementation.cpp)
target_compile_definitions(implementation INTERFACE PRIVATE_USAGE)
include(helper.cmake)
add_tllm_kernel_library(tllm_kernel_example SOURCES component.cpp
  LINK_LIBRARIES implementation PUBLIC_LINK_LIBRARIES public_headers)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE tllm::kernel_example)
"""
    )
    build_dir = tmp_path / "build"
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "consumer"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    executable = "consumer.exe" if sys.platform == "win32" else "consumer"
    subprocess.run([str(build_dir / executable)], check=True, timeout=30)


def test_delegation_names_build_definition_outside_source_directory(tmp_path: Path) -> None:
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend/optional.cpp").write_text("int optional() { return 0; }\n")
    (tmp_path / "backend_build").mkdir()
    (tmp_path / "backend_build/CMakeLists.txt").write_text("# Backend source selection.\n")
    build_dir = configure_kernel_ownership_fixture(
        tmp_path, "set(delegation DELEGATED_DIRECTORIES backend=backend_build)"
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("shared_facade", [False, True])
def test_generated_fmha_objects_survive_private_object_consumer(
    tmp_path: Path, shared_facade: bool
) -> None:
    if not all(shutil.which(tool) for tool in ("cmake", "c++", "nm")):
        pytest.skip("CMake, a C++ compiler, and nm are required")
    backend = REPO_ROOT / "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/CMakeLists.txt"
    arch_loop = backend.read_text().split("foreach(arch IN ITEMS", 1)[1]
    generated = tmp_path / "generated/fmha_v2_cu"
    generated.mkdir(parents=True)
    (generated / "stub_sm80.cu").write_text("int generatedValue() { return 17; }\n")
    (generated / "unused_sm80.cu").write_text("int unusedGeneratedValue() { return 23; }\n")
    (generated / "unused_sm90.cu").write_text("int unusedArchitectureValue() { return 29; }\n")
    (tmp_path / "context.cpp").write_text(
        "int generatedValue(); int contextValue() { return generatedValue(); }\n"
    )
    (tmp_path / "packed_mask.cpp").write_text("int packedMask() { return 7; }\n")
    (tmp_path / "orchestrator.cpp").write_text(
        "int contextValue(); int orchestrate() { return contextValue(); }\n"
    )
    (tmp_path / "facade.cpp").write_text(
        "int orchestrate(); int facade() { return orchestrate(); }\n"
    )
    entry = "facade" if shared_facade else "orchestrate"
    (tmp_path / "family.cpp").write_text(
        f"int {entry}(); int packedMask(); int family() {{ return {entry}() + packedMask(); }}\n"
    )
    (tmp_path / "main.cpp").write_text(
        "int family(); int main() { return family() == 24 ? 0 : 1; }\n"
    )
    cmake = r"""
cmake_minimum_required(VERSION 3.20)
project(forwarded_fmha LANGUAGES CXX)
set(CMAKE_CUDA_ARCHITECTURES_ORIG 80 90)
set(CMAKE_CUDA_MIN_ARCHITECTURE_HAS_FAMILY 100)
set(TRTLLM_FMHA_GEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/generated")
set_source_files_properties("${TRTLLM_FMHA_GEN_DIR}/fmha_v2_cu/stub_sm80.cu"
                           "${TRTLLM_FMHA_GEN_DIR}/fmha_v2_cu/unused_sm80.cu"
                           "${TRTLLM_FMHA_GEN_DIR}/fmha_v2_cu/unused_sm90.cu"
                           PROPERTIES LANGUAGE CXX)
function(set_cuda_architectures)
endfunction()
add_library(context_attention_src STATIC context.cpp packed_mask.cpp)
set_target_properties(context_attention_src PROPERTIES POSITION_INDEPENDENT_CODE ON)
@ARCH_LOOP@
add_library(orchestrator STATIC orchestrator.cpp)
set_target_properties(orchestrator PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(orchestrator PRIVATE context_attention_src)
add_library(family OBJECT family.cpp)
if(@SHARED_FACADE@)
  add_library(facade SHARED facade.cpp)
  target_link_libraries(facade PRIVATE orchestrator)
  target_link_libraries(family PRIVATE facade context_attention_src)
else()
  target_link_libraries(family PRIVATE orchestrator context_attention_src)
endif()
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE family)
""".replace("@ARCH_LOOP@", "foreach(arch IN ITEMS" + arch_loop).replace(
        "@SHARED_FACADE@", "TRUE" if shared_facade else "FALSE"
    )
    (tmp_path / "CMakeLists.txt").write_text(cmake)
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir)],
        ["cmake", "--build", str(build_dir), "--target", "consumer"],
        [str(build_dir / "consumer")],
    ):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
    consumer_symbols = subprocess.run(
        ["nm", "-C", str(build_dir / "consumer")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "packedMask()" in consumer_symbols
    assert "unusedGeneratedValue()" not in consumer_symbols
    assert "unusedArchitectureValue()" not in consumer_symbols
    if shared_facade:
        facade = next(build_dir.glob("*facade.*"))
        facade_symbols = subprocess.run(
            ["nm", "-C", str(facade)], capture_output=True, text=True, check=True
        ).stdout
        assert "generatedValue()" in facade_symbols
        assert "packedMask()" not in facade_symbols
        assert "unusedGeneratedValue()" not in facade_symbols
        assert "unusedArchitectureValue()" not in facade_symbols


def test_extracted_kernel_families_preserve_product_archive_selection(tmp_path: Path) -> None:
    if sys.platform == "linux" and not shutil.which("readelf"):
        pytest.skip("readelf is required to inspect shared-library dependencies")
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++", "nm")):
        pytest.skip("CMake, Ninja, a C++ compiler, and nm are required")
    kernels = (REPO_ROOT / "cpp/tensorrt_llm/kernels/CMakeLists.txt").read_text()
    selection = kernels.split("include(kernelComponents.cmake)", 1)[1].split("# Marlin", 1)[0]
    facade = (REPO_ROOT / "cpp/tensorrt_llm/CMakeLists.txt").read_text()
    retention = "foreach(component IN LISTS TLLM_KERNEL_COMPONENT_TARGETS)"
    retention += facade.split(retention, 1)[1].split("endforeach()", 1)[0] + "endforeach()"
    libraries = (
        "set(TRTLLM_LINK_LIBS" + facade.split("set(TRTLLM_LINK_LIBS", 1)[1].split(")", 1)[0] + ")"
    )
    compatibility_link = "target_link_libraries("
    compatibility_link += (
        facade.split("# Link kernel_src", 1)[1].split(compatibility_link, 1)[1].split(")", 1)[0]
        + ")"
    )
    for name, source in {
        "forced_backend": "int forcedBackend() { return 19; }",
        "facade_consumer": "int product(); int main() { return product() == 7 ? 0 : 1; }",
        "explicit": "int explicitlyRetained() { return 1; }",
        "needed": "int neededKernel() { return 7; }",
        "unused": "int unusedKernel() { return 3; }",
        "product": "int neededKernel(); int product() { return neededKernel(); }",
        "consumer": "int neededKernel(); int main() { return neededKernel() == 7 ? 0 : 1; }",
    }.items():
        (tmp_path / f"{name}.cpp").write_text(source + "\n")
    (tmp_path / "kernelComponents.cmake").write_text(
        """add_library(explicit_component STATIC explicit.cpp)
set(TLLM_KERNEL_COMPONENT_TARGETS explicit_component)
"""
    )
    (tmp_path / "residualKernelComponents.cmake").write_text(
        "add_library(residual_component STATIC needed.cpp unused.cpp)\n"
        "list(APPEND TLLM_KERNEL_COMPONENT_TARGETS residual_component)\n"
        'if(CMAKE_SYSTEM_NAME STREQUAL "Linux")\n'
        "  target_link_libraries(residual_component INTERFACE\n"
        "    -Wl,--no-as-needed forced_backend -Wl,--as-needed)\n"
        "endif()\n"
    )
    (tmp_path / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.27)
project(kernel_retention LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_library(forced_backend SHARED forced_backend.cpp)
function(configure_components)
include(kernelComponents.cmake)
{selection}
add_library(kernels_src INTERFACE)
target_link_libraries(kernels_src INTERFACE ${{residual_kernel_components}})
endfunction()
configure_components()
set(SHARED_TARGET product)
add_library(product SHARED product.cpp)
{retention}
{libraries}
foreach(library IN LISTS TRTLLM_LINK_LIBS)
  if(NOT TARGET ${{library}})
    add_library(${{library}} INTERFACE)
  endif()
endforeach()
target_link_libraries(${{SHARED_TARGET}} PUBLIC ${{TRTLLM_LINK_LIBS}})
{compatibility_link}
add_executable(facade_consumer facade_consumer.cpp)
target_link_libraries(facade_consumer PRIVATE product)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE residual_component)
"""
    )
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        ["cmake", "--build", str(build_dir)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    product = next(build_dir.glob("*product.*"))
    symbols = subprocess.run(
        ["nm", "-C", "--defined-only", str(product)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    assert "explicitlyRetained()" in symbols
    assert "neededKernel()" in symbols
    assert "unusedKernel()" not in symbols
    executable = "consumer.exe" if sys.platform == "win32" else "consumer"
    subprocess.run([str(build_dir / executable)], check=True, timeout=30)
    facade_executable = "facade_consumer.exe" if sys.platform == "win32" else "facade_consumer"
    subprocess.run([str(build_dir / facade_executable)], check=True, timeout=30)
    if sys.platform == "linux":

        def needed(path: Path) -> str:
            return subprocess.check_output(["readelf", "-d", str(path)], text=True, timeout=30)

        assert "libforced_backend.so" in needed(product)
        assert "libforced_backend.so" not in needed(build_dir / facade_executable)
