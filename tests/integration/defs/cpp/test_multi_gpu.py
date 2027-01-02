# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os as _os
import pathlib as _pl
import platform
from enum import Enum, auto
from typing import Optional

import defs.cpp.cpp_common as _cpp
import pytest
from defs.conftest import skip_no_nvls


class KVCacheType(Enum):
    NONE = auto()
    MPI = auto()
    UCX = auto()
    NIXL = auto()
    MOONCAKE = auto()


def get_multi_gpu_env(kv_cache_type=KVCacheType.NONE):
    env = {**_os.environ}

    match kv_cache_type:
        case KVCacheType.MPI:
            env["TRTLLM_USE_MPI_KVCACHE"] = "1"
        case KVCacheType.UCX:
            env["TRTLLM_USE_UCX_KVCACHE"] = "1"
        case KVCacheType.NIXL:
            env["TRTLLM_USE_NIXL_KVCACHE"] = "1"
        case KVCacheType.MOONCAKE:
            env["TRTLLM_USE_MOONCAKE_KVCACHE"] = "1"
            env["MC_FORCE_TCP"] = "1"
        case KVCacheType.NONE:
            pass
        case _:
            raise ValueError(f"Unsupported KVCacheType: {kv_cache_type}")

    return env


def run_mpi_utils_tests(build_dir, timeout=300):

    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    mgpu_env = get_multi_gpu_env()

    mpi_utils_test = [
        "mpirun",
        "-n",
        "4",
        "--allow-run-as-root",
        "mpiUtilsTest",
    ]
    _cpp.run_command(mpi_utils_test,
                     cwd=tests_dir,
                     env=mgpu_env,
                     timeout=timeout)


def run_gemm_allreduce_tests(build_dir, nprocs, timeout=300):

    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    mgpu_env = get_multi_gpu_env()

    gemm_allreduce_test = [
        "mpirun",
        "-n",
        f"{nprocs}",
        "--allow-run-as-root",
        "kernels/gemmAllReduceTest",
        "--m=2032",
        "--n=8200",
        "--k=1024",
        "--iterations=1",
    ]
    _cpp.run_command(gemm_allreduce_test,
                     cwd=tests_dir,
                     env=mgpu_env,
                     timeout=timeout)


def run_cache_transceiver_tests(build_dir: _pl.Path,
                                nprocs,
                                kv_cache_type,
                                timeout=600):

    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    mgpu_env = get_multi_gpu_env(kv_cache_type=kv_cache_type)

    cache_trans_test = [
        "mpirun",
        "-n",
        f"{nprocs}",
        "--allow-run-as-root",
        "cacheTransceiverTest",
    ]
    _cpp.run_command(cache_trans_test,
                     cwd=tests_dir,
                     env=mgpu_env,
                     timeout=timeout)


def run_user_buffer_tests(build_dir: _pl.Path, nprocs=2, timeout=300):
    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    mgpu_env = get_multi_gpu_env()

    user_buffer_test = [
        "mpirun",
        "-n",
        f"{nprocs}",
        "--allow-run-as-root",
        "userBufferTest",
    ]

    _cpp.run_command(user_buffer_test,
                     cwd=tests_dir,
                     env=mgpu_env,
                     timeout=timeout)


def run_kv_cache_manager_v2_numa_tests(build_dir, timeout=600):

    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    mgpu_env = get_multi_gpu_env()

    # A single process that opens several GPUs: the case needs two devices on
    # different NUMA nodes, not several ranks.
    numa_test = ["./kvCacheManagerV2HostMemNumaTest"]
    _cpp.run_command(numa_test, cwd=tests_dir, env=mgpu_env, timeout=timeout)


def run_nccl_utils_tests(build_dir: _pl.Path,
                         nprocs: int = 2,
                         timeout: int = 300,
                         gtest_filter: Optional[str] = None) -> None:
    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    mgpu_env = get_multi_gpu_env()

    nccl_utils_test = [
        "mpirun",
        "-n",
        f"{nprocs}",
        "--allow-run-as-root",
        "ncclUtilsTest",
    ]
    if gtest_filter:
        nccl_utils_test.append(f"--gtest_filter={gtest_filter}")

    _cpp.run_command(nccl_utils_test,
                     cwd=tests_dir,
                     env=mgpu_env,
                     timeout=timeout)


@pytest.mark.parametrize("build_google_tests", ["103"], indirect=True)
@pytest.mark.parametrize("case_name", [
    "DisabledByDefault", "DisabledBelowLowerBound",
    "DisabledWithoutLaunchOrdering", "EnabledBelowUpperBound",
    "DisabledAtUpperBound"
])
def test_prefill_reducescatter(build_google_tests: None, build_dir: _pl.Path,
                               case_name: str) -> None:
    """Exercise each cached operator guard in a fresh eight-rank MPI launch."""
    tests_dir = build_dir / "tests" / "unit_tests" / "multi_gpu"
    env = get_multi_gpu_env()
    env.pop("TLLM_DISABLE_MPI", None)
    if case_name == "DisabledByDefault":
        env.pop("TRTLLM_ENABLE_PREFILL_REDUCESCATTER", None)
    else:
        env["TRTLLM_ENABLE_PREFILL_REDUCESCATTER"] = "1"
    env["NCCL_LAUNCH_ORDER_IMPLICIT"] = (
        "0" if case_name == "DisabledWithoutLaunchOrdering" else "1")
    env["NCCL_NVLS_ENABLE"] = "0"
    command = [
        "mpirun", "--allow-run-as-root", "--bind-to", "none", "--timeout", "90",
        "-n", "8",
        str(tests_dir / "reduceScatterPrefillTest"),
        f"--gtest_filter=ReduceScatterPrefillTest.{case_name}"
    ]
    _cpp.run_command(command, cwd=tests_dir, env=env, timeout=120)


@pytest.mark.parametrize("build_google_tests", ["80", "86", "89", "90"],
                         indirect=True)
def test_mpi_utils(build_google_tests, build_dir):

    if platform.system() != "Windows":
        run_mpi_utils_tests(build_dir, timeout=300)


@pytest.mark.parametrize("build_google_tests", ["80", "86", "89", "90"],
                         indirect=True)
def test_kv_cache_manager_v2_numa(build_google_tests, build_dir):

    if platform.system() != "Windows":
        run_kv_cache_manager_v2_numa_tests(build_dir, timeout=600)


@skip_no_nvls
@pytest.mark.parametrize("build_google_tests", ["90", "100"], indirect=True)
@pytest.mark.parametrize("nprocs", [2, 4], ids=["2proc", "4proc"])
def test_fused_gemm_allreduce(build_google_tests, nprocs, build_dir):

    if platform.system() != "Windows":
        run_gemm_allreduce_tests(build_dir, nprocs, timeout=300)


@pytest.mark.parametrize("build_google_tests", ["80", "86", "89", "90", "103"],
                         indirect=True)
@pytest.mark.parametrize(
    "kvcache_type", [KVCacheType.NIXL, KVCacheType.UCX, KVCacheType.MOONCAKE],
    ids=["nixl_kvcache", "ucx_kvcache", "mooncake_kvcache"])
@pytest.mark.parametrize("nprocs", [
    pytest.param(2, id="2proc", marks=pytest.mark.skip_less_mpi_world_size(2)),
    pytest.param(8, id="8proc", marks=pytest.mark.skip_less_mpi_world_size(8)),
])
def test_cache_transceiver(build_google_tests: None, nprocs: int,
                           kvcache_type: KVCacheType,
                           build_dir: _pl.Path) -> None:

    if platform.system() != "Windows":
        run_cache_transceiver_tests(build_dir=build_dir,
                                    nprocs=nprocs,
                                    kv_cache_type=kvcache_type,
                                    timeout=600)


@pytest.mark.parametrize("build_google_tests", ["80", "86", "89", "90"],
                         indirect=True)
@pytest.mark.parametrize("nprocs", [2, 8], ids=["2proc", "8proc"])
def test_user_buffer(build_google_tests, nprocs, build_dir):

    if platform.system() != "Windows":
        run_user_buffer_tests(build_dir=build_dir, nprocs=nprocs, timeout=300)


@pytest.mark.parametrize("build_google_tests", ["80", "86", "89", "90"],
                         indirect=True)
@pytest.mark.parametrize("nprocs", [2, 8], ids=["2proc", "8proc"])
def test_nccl_utils(build_google_tests, nprocs, build_dir):

    if platform.system() != "Windows":
        run_nccl_utils_tests(build_dir=build_dir, nprocs=nprocs, timeout=300)


@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize("build_google_tests", ["80", "86", "89", "90"],
                         indirect=True)
@pytest.mark.parametrize("nprocs", [4], ids=["4proc"])
def test_nccl_utils_subgroup(build_google_tests, nprocs: int,
                             build_dir: _pl.Path) -> None:

    if platform.system() != "Windows":
        run_nccl_utils_tests(
            build_dir=build_dir,
            nprocs=nprocs,
            timeout=300,
            gtest_filter=
            "*SubgroupWindowCapabilityUsesCommunicatorMembersOnly*:*RegistrationCapabilityProbesDoNotBlockOnAllocatorMutex*",
        )
