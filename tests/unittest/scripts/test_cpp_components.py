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
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_ownership_project(tmp_path: Path, extra: str = "") -> Path:
    if not shutil.which("cmake") or not shutil.which("ninja"):
        pytest.skip("CMake and Ninja are required for ownership integration coverage")
    module = _REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelSourceOwnership.cmake"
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
    build_dir = _write_ownership_project(tmp_path)
    subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    (tmp_path / "unowned.cu").write_text("#error This file must not be compiled\n")
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "owner"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode
    assert "Kernel source has no explicit owner: unowned.cu" in result.stdout + result.stderr
    assert not list(build_dir.rglob("*.o"))


@pytest.mark.parametrize("case", ["disabled", "missing", "compiled"])
def test_disabled_kernel_sources_are_explicit_and_uncompiled(tmp_path: Path, case: str) -> None:
    (tmp_path / "optional.cpp").write_text("#error Disabled kernel must not be compiled\n")
    source = "missing.cpp" if case == "missing" else "optional.cpp"
    extra = f"set(ownership_options DISABLED_SOURCES {source})"
    if case == "compiled":
        extra += "\nadd_library(other STATIC optional.cpp)\nset(other_targets other)"
    build_dir = _write_ownership_project(tmp_path, extra)
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    errors = {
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
    build_dir = _write_ownership_project(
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
    build_dir = _write_ownership_project(
        tmp_path, "add_subdirectory(backend)\nset(delegation DELEGATED_DIRECTORIES backend)"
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
    build_dir = _write_ownership_project(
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
    module = _REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelLinking.cmake"
    (tmp_path / "helper.cmake").write_text(f'include("{module.as_posix()}")\n')
    provider = tmp_path / "provider"
    provider.mkdir()
    (provider / "CMakeLists.txt").write_text(
        "tllm_add_kernel_provider(tllm::kernel_scoped backend)\n"
    )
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
        "#ifndef SCOPED_USAGE\n#error Missing imported provider usage\n#endif\n"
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
add_library(backend INTERFACE IMPORTED)
target_compile_definitions(backend INTERFACE SCOPED_USAGE)
include(helper.cmake)
add_subdirectory(provider)
add_tllm_kernel_library(tllm_kernel_example SOURCES @COMPONENT@
  LINK_LIBRARIES implementation PUBLIC_LINK_LIBRARIES public_headers)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE tllm::kernel_example tllm::kernel_scoped)
""".replace("@COMPONENT@", f'"{(tmp_path / "component.cpp").as_posix()}"')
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
    build_dir = _write_ownership_project(
        tmp_path,
        "add_subdirectory(backend_build)\nset(delegation DELEGATED_DIRECTORIES backend=backend_build)",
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
    backend = _REPO_ROOT / "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/CMakeLists.txt"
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
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    consumer_symbols = subprocess.run(
        ["nm", "-C", str(build_dir / "consumer")],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    assert "packedMask()" in consumer_symbols
    assert "unusedGeneratedValue()" not in consumer_symbols
    assert "unusedArchitectureValue()" not in consumer_symbols
    if shared_facade:
        facade = next(
            path for path in build_dir.glob("*facade.*") if path.suffix in (".so", ".dylib", ".dll")
        )
        facade_symbols = subprocess.run(
            ["nm", "-C", str(facade)], capture_output=True, text=True, check=True, timeout=30
        ).stdout
        assert "generatedValue()" in facade_symbols
        assert "packedMask()" not in facade_symbols
        assert "unusedGeneratedValue()" not in facade_symbols
        assert "unusedArchitectureValue()" not in facade_symbols


@pytest.mark.parametrize("low_latency_oss,fp4_oss", [(True, True), (False, True), (True, False)])
def test_extracted_kernel_families_preserve_product_archive_selection(
    tmp_path: Path, low_latency_oss: bool, fp4_oss: bool
) -> None:
    if sys.platform == "linux" and not shutil.which("readelf"):
        pytest.skip("readelf is required to inspect shared-library dependencies")
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++", "nm")):
        pytest.skip("CMake, Ninja, a C++ compiler, and nm are required")
    module = _REPO_ROOT / "cpp/tensorrt_llm/kernels/kernelLinking.cmake"
    low_latency = "ossLowLatency" if low_latency_oss else "internalLowLatency"
    fp4 = "ossFp4" if fp4_oss else "internalFp4"
    for name, source in {
        "forced_backend": "int forcedBackend() { return 19; }",
        "internal_backend": "int internalLowLatency() { return 11; } int internalFp4() { return 13; }",
        "low_latency": "int ossLowLatency() { return 11; }",
        "fp4": "int ossFp4() { return 13; }",
        "facade_consumer": (
            "#ifdef INTERNAL_USAGE\n#error Internal archive usage leaked\n#endif\n"
            "int product(); int main() { return product() == 31 ? 0 : 1; }"
        ),
        "explicit": "int explicitlyRetained() { return 1; }",
        "needed": "int neededKernel() { return 7; }",
        "unused": "int unusedKernel() { return 3; }",
        "product": (
            f"int neededKernel(); int {low_latency}(); int {fp4}(); "
            f"int product() {{ return neededKernel() + {low_latency}() + {fp4}(); }}"
        ),
        "consumer": "int neededKernel(); int main() { return neededKernel() == 7 ? 0 : 1; }",
    }.items():
        (tmp_path / f"{name}.cpp").write_text(source + "\n")
    (tmp_path / "aggregate.cpp").write_text("int compatibility() { return 0; }\n")
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(kernel_retention LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_library(common INTERFACE)
add_library(tllm::common_cuda ALIAS common)
add_library(trtllm_gen_fmha_interface INTERFACE)
add_library(cutlass_src INTERFACE)
function(add_cuda_architectures)
endfunction()
include("{module.as_posix()}")
add_library(forced_backend SHARED forced_backend.cpp)
add_library(internal_backend STATIC internal_backend.cpp)
target_compile_definitions(internal_backend INTERFACE INTERNAL_USAGE)
set(INTERNAL_CUTLASS_KERNELS_TARGET internal_backend)
set(USING_OSS_CUTLASS_LOW_LATENCY_GEMM {"ON" if low_latency_oss else "OFF"})
set(USING_OSS_CUTLASS_FP4_GEMM {"ON" if fp4_oss else "OFF"})
add_library(low_latency_gemm_src STATIC low_latency.cpp)
add_library(fp4_gemm_src STATIC fp4.cpp)
tllm_add_kernel_provider(tllm::kernel_low_latency_gemm
  {"low_latency_gemm_src" if low_latency_oss else "internal_backend"})
tllm_add_kernel_provider(tllm::kernel_fp4_gemm {"fp4_gemm_src" if fp4_oss else "internal_backend"})
add_tllm_kernel_library(tllm_kernel_explicit SOURCES "{(tmp_path / "explicit.cpp").as_posix()}")
add_tllm_kernel_library(tllm_kernel_residual ON_DEMAND SOURCES
  "{(tmp_path / "needed.cpp").as_posix()}" "{(tmp_path / "unused.cpp").as_posix()}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(tllm_kernel_residual INTERFACE
    -Wl,--no-as-needed forced_backend -Wl,--as-needed)
endif()
add_library(kernels_src STATIC aggregate.cpp)
tllm_link_kernel_aggregate(kernels_src)
add_library(product SHARED product.cpp)
target_link_libraries(product PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,internal_backend>)
tllm_link_kernel_facade(product)
add_executable(facade_consumer facade_consumer.cpp)
target_link_libraries(facade_consumer PRIVATE product)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE tllm::kernel_residual)
'''
    )
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        ["cmake", "--build", str(build_dir)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    product = next(
        path for path in build_dir.glob("*product.*") if path.suffix in (".so", ".dylib", ".dll")
    )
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


@pytest.mark.parametrize("case", ["owned", "duplicate", "not_added"])
def test_subdirectory_ownership_and_delegation(tmp_path: Path, case: str) -> None:
    child = tmp_path / "child"
    child.mkdir()
    (child / "kernel.cu").write_text("int kernel() { return 0; }\n")
    (child / "CMakeLists.txt").write_text(
        "set_source_files_properties(kernel.cu PROPERTIES LANGUAGE CXX)\n"
        "add_library(child_owner OBJECT kernel.cu)\n"
    )
    extra = "add_subdirectory(child)"
    if case == "duplicate":
        extra += (
            "\nadd_library(other STATIC child/kernel.cu)\n"
            "set_source_files_properties(child/kernel.cu PROPERTIES LANGUAGE CXX)\n"
            "set(other_targets other)\nset(delegation DELEGATED_DIRECTORIES child)"
        )
    elif case == "not_added":
        extra = "set(delegation DELEGATED_DIRECTORIES child)"
    build_dir = _write_ownership_project(tmp_path, extra)
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if case == "owned":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode
        message = (
            "Kernel source has multiple owners: child/kernel.cu"
            if case == "duplicate"
            else "Delegated kernel build was not added: child"
        )
        assert message in result.stderr


@pytest.mark.parametrize("missing", [False, True])
def test_native_component_dependencies(tmp_path: Path, missing: bool) -> None:
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++")):
        pytest.skip("CMake, Ninja, and a C++ compiler are required")
    module = _REPO_ROOT / "cpp/cmake/modules/modeling_v2.cmake"
    (tmp_path / "component.cpp").write_text("int component() { return 7; }\n")
    (tmp_path / "consumer.cpp").write_text(
        "#ifndef COMPONENT_USAGE\n#error Missing component usage requirements\n#endif\n"
        "int component(); int main() { return component() == 7 ? 0 : 1; }\n"
    )
    declaration = "" if missing else "add_library(tllm::kernel_example ALIAS component)"
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(native_component LANGUAGES CXX)
include("{module.as_posix()}")
add_library(component STATIC component.cpp)
target_compile_definitions(component INTERFACE COMPONENT_USAGE)
{declaration}
_modeling_v2_check_deps(tllm::kernel_example)
add_library(unit OBJECT consumer.cpp)
_modeling_v2_apply_compile_deps(unit tllm::kernel_example)
_modeling_v2_link_libraries(libraries tllm::kernel_example)
add_executable(consumer $<TARGET_OBJECTS:unit>)
target_link_libraries(consumer PRIVATE ${{libraries}})
'''
    )
    build_dir = tmp_path / "build"
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if missing:
        assert result.returncode
        assert "unknown kernel component 'tllm::kernel_example'" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        subprocess.run(["cmake", "--build", str(build_dir)], check=True, timeout=30)
        executable = "consumer.exe" if sys.platform == "win32" else "consumer"
        subprocess.run([str(build_dir / executable)], check=True, timeout=30)


def test_torch_family_product_reuses_dependency_graph(tmp_path: Path) -> None:
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++", "nm")):
        pytest.skip("CMake, Ninja, a C++ compiler, and nm are required")
    module = _REPO_ROOT / "cpp/tensorrt_llm/thop/thopComponents.cmake"
    for name, source in {
        "dependency": "int dependency() { return 7; }",
        "backend": "int backend() { return 5; }",
        "facade": "int facade() { return 0; }",
        "family": "int dependency(); int backend(); int family() { return dependency() + backend(); }",
        "product": "int family(); int product() { return family(); }",
        "main": "int product(); int main() { return product() == 12 ? 0 : 1; }",
    }.items():
        (tmp_path / f"{name}.cpp").write_text(source + "\n")
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(torch_family LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_library(utils INTERFACE)
add_library(tllm::torch_utils ALIAS utils)
include("{module.as_posix()}")
add_library(dependency STATIC dependency.cpp)
add_library(backend OBJECT backend.cpp)
add_library(facade SHARED facade.cpp $<TARGET_OBJECTS:backend>)
add_th_common_family(family SOURCES family.cpp)
tllm_extend_th_common_family(family LINK_LIBRARIES dependency OBJECT_LIBRARIES backend)
add_library(product SHARED product.cpp $<TARGET_OBJECTS:family>)
target_link_libraries(product PRIVATE facade)
tllm_link_th_common_families(product)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE product)
'''
    )
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        ["cmake", "--build", str(build_dir)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    executable = "consumer.exe" if sys.platform == "win32" else "consumer"
    subprocess.run([str(build_dir / executable)], check=True, timeout=30)
    product = next(
        path for path in build_dir.glob("*product.*") if path.suffix in (".so", ".dylib", ".dll")
    )
    symbols = subprocess.check_output(["nm", "-C", str(product)], text=True, timeout=30)
    assert " T dependency()" in symbols
    assert " T backend()" not in symbols


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_modeling_v2_skipped_component_dependencies(
    tmp_path: Path, shared: bool, enabled: bool
) -> None:
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++")):
        pytest.skip("CMake, Ninja, and a C++ compiler are required")
    family = tmp_path / "models/example/csrc"
    target = tmp_path / "models/example/unit/csrc"
    family.mkdir(parents=True)
    target.mkdir(parents=True)
    (family / "shared.cpp").write_text("int shared_value() { return 0; }\n")
    (target / "unit.cpp").write_text("int unit_value() { return 0; }\n")
    dependency = "DEPS tllm::kernel_custom_all_reduce REQUIRES MULTI_DEVICE"
    declarations = "add_modeling_v2_family(example)\n"
    if shared:
        declarations += (
            f"add_modeling_v2_shared(example ARCHS 80 SOURCES shared.cpp {dependency})\n"
            "add_modeling_v2_target(example unit ARCHS 80 SOURCES unit.cpp)\n"
        )
    else:
        declarations += (
            f"add_modeling_v2_target(example unit ARCHS 80 SOURCES unit.cpp {dependency})\n"
        )
    (family / "CMakeLists.txt").write_text(declarations)
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(skipped_native_component LANGUAGES CXX)
list(APPEND CMAKE_MODULE_PATH "{(_REPO_ROOT / "cpp/cmake/modules").as_posix()}")
include(modeling_v2)
set(CMAKE_CUDA_ARCHITECTURES_ORIG 80)
set(ENABLE_MULTI_DEVICE {"ON" if enabled else "OFF"})
set(PROJECT_SOURCE_DIR "{(_REPO_ROOT / "cpp").as_posix()}")
set(SHARED_TARGET facade)
add_library(facade INTERFACE)
add_library(th_utils INTERFACE)
add_custom_target(modeling_v2_libs)
add_subdirectory(models/example/csrc)
add_modeling_v2_family_libraries()
'''
    )
    result = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build"), "-G", "Ninja"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if enabled:
        assert result.returncode
        assert "unknown kernel component 'tllm::kernel_custom_all_reduce'" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "built with ENABLE_MULTI_DEVICE=OFF" in result.stdout


@pytest.mark.parametrize("modeling_first", [True, False])
def test_visual_gen_component_dependencies(tmp_path: Path, modeling_first: bool) -> None:
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++", "g++")):
        pytest.skip("CMake, Ninja, a C++ compiler, and g++ are required")
    scope = tmp_path / "vg/catalog/example/csrc"
    scope.mkdir(parents=True)
    (scope / "binding.cpp").write_text(
        "#ifndef COMPONENT_USAGE\n#error Missing component compile requirements\n#endif\n"
        "int component(); int value = component();\n"
    )
    (scope / "CMakeLists.txt").write_text(
        """set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_CXX_COMPILER_ID Clang)
set(CMAKE_CUDA_HOST_COMPILER /original/clang++)
set(CMAKE_CUDA_FLAGS "-lineinfo -Xcompiler=-fclang-abi-compat=17 --use_fast_math")
find_program(expected_host NAMES g++ REQUIRED)
function(add_library)
  if(ARGV0 STREQUAL "visual_gen.catalog.example.bindings")
    if(NOT CMAKE_CUDA_HOST_COMPILER STREQUAL expected_host
       OR NOT CMAKE_CUDA_FLAGS STREQUAL "-lineinfo  --use_fast_math")
      message(FATAL_ERROR "CUDA compiler overrides must apply when objects are created")
    endif()
  endif()
  _add_library(${ARGV})
endfunction()
add_visual_gen_native(ARCHS 80 SOURCES binding.cpp
  DEPS tllm::kernel_example cublas flashmla)
if(NOT CMAKE_CUDA_HOST_COMPILER STREQUAL expected_host)
  message(FATAL_ERROR "CUDA host compiler override did not reach the caller")
endif()
if(NOT CMAKE_CUDA_FLAGS STREQUAL "-lineinfo  --use_fast_math")
  message(FATAL_ERROR "CUDA flags override did not reach the caller")
endif()
_modeling_v2_host_compiler(next_host next_flags cublas)
if(next_host OR NOT next_flags STREQUAL CMAKE_CUDA_FLAGS)
  message(FATAL_ERROR "Later calls must inherit the directory's CUDA flags")
endif()
"""
    )
    modeling = tmp_path / "modeling"
    modeling.mkdir()
    (modeling / "CMakeLists.txt").write_text("include(modeling_v2)\n")
    (tmp_path / "vg/CMakeLists.txt").write_text(
        "include(visual_gen)\nadd_subdirectory(catalog/example/csrc)\n"
    )
    directories = ("modeling", "vg") if modeling_first else ("vg", "modeling")
    (tmp_path / "component.cpp").write_text("int component() { return 7; }\n")
    (tmp_path / "CMakeLists.txt").write_text(
        f'''cmake_minimum_required(VERSION 3.27)
project(visual_gen_component LANGUAGES CXX)
list(APPEND CMAKE_MODULE_PATH "{(_REPO_ROOT / "cpp/cmake/modules").as_posix()}")
set(CMAKE_CUDA_ARCHITECTURES_ORIG 80)
set(visual_gen_source_dir "${{CMAKE_CURRENT_SOURCE_DIR}}/vg")
set(visual_gen_binary_dir "${{CMAKE_CURRENT_BINARY_DIR}}/lib")
set(PROJECT_SOURCE_DIR "{(_REPO_ROOT / "cpp").as_posix()}")
set(SHARED_TARGET facade)
add_library(facade INTERFACE)
add_library(component STATIC component.cpp)
set_property(TARGET component PROPERTY POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(component INTERFACE COMPONENT_USAGE)
add_library(tllm::kernel_example ALIAS component)
add_library(cublas_stub INTERFACE)
set(CUBLAS_LIB cublas_stub)
add_custom_target(visual_gen_libs)
add_subdirectory({directories[0]})
add_subdirectory({directories[1]})
'''
    )
    build_dir = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build_dir), "-G", "Ninja"],
        ["cmake", "--build", str(build_dir)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    assert list((build_dir / "lib").glob("libth_visual_gen_catalog.*"))
