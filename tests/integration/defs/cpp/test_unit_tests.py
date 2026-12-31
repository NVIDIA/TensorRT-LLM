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

import os as _os
import pathlib as _pl

import defs.cpp.cpp_common as _cpp
import pytest

_TEST_GROUP_DIRS = {
    "executor_bounce": "executor/bounce",
}


# The test-list validator reads literal pairs to check pytest IDs.
@pytest.mark.parametrize(
    "test_group,build_google_tests",
    [
        ("batch_manager", "80"),
        ("batch_manager", "86"),
        ("batch_manager", "89"),
        ("batch_manager", "90"),
        ("common", "80"),
        ("common", "86"),
        ("common", "89"),
        ("common", "90"),
        ("executor", "80"),
        ("executor", "86"),
        ("executor", "89"),
        ("executor", "90"),
        ("executor_bounce", "80"),
        ("executor_bounce", "86"),
        ("executor_bounce", "89"),
        ("executor_bounce", "90"),
        ("kernels", "80"),
        ("kernels", "86"),
        ("kernels", "89"),
        ("kernels", "90"),
        ("runtime", "80"),
        ("runtime", "86"),
        ("runtime", "89"),
        ("runtime", "90"),
        ("thop", "80"),
        ("thop", "86"),
        ("thop", "89"),
        ("thop", "90"),
        ("kvcm_v1", "80"),
        ("kvcm_v1_fabric", "103"),
    ],
    indirect=["build_google_tests"],
)
def test_unit_tests(build_google_tests, test_group, build_dir, request):

    if test_group in ("batch_manager", "runtime"):
        request.getfixturevalue("lora_setup")

    xml_name = f"results-unit-tests-{test_group}.xml"
    test_group_dir = _TEST_GROUP_DIRS.get(test_group, test_group)

    if test_group == "executor_bounce":
        # Real-NIXL bounce tests are conditionally built when NIXL and ZMQ are
        # available. Require one here so pre-merge cannot pass with only the
        # dependency-free subset after silently losing its E2E coverage.
        required_test = (build_dir / "tests/unit_tests/executor/bounce" /
                         "bounceAgentE2ETest")
        if not required_test.is_file():
            pytest.fail(
                f"Required NIXL bounce E2E test was not built: {required_test}")

    # Discover and run the actual gtests
    ctest_command = [
        "ctest",
        "--output-on-failure",
        "--no-tests=error",
        "--test-dir",
        f"{build_dir}/tests/unit_tests/{test_group_dir}",
        "--output-junit",
        f"{build_dir}/{xml_name}",
    ]

    parallel = _cpp.default_test_parallel
    if parallel_override := _os.environ.get("LLM_TEST_PARALLEL_OVERRIDE", None):
        parallel = int(parallel_override)

    cpp_env = {**_os.environ}
    if test_group == "executor":
        # Match test_multi_gpu.py: force TCP on loopback for Mooncake local unit tests so
        # RDMA HCAs without GPUDirect peermem do not fail CUDA memory registration.
        cpp_env.setdefault("MC_FORCE_TCP", "1")
        cpp_env.setdefault("TLLM_MOONCAKE_IP_ADDR", "127.0.0.1")

    _cpp.parallel_run_ctest(ctest_command,
                            cwd=build_dir,
                            env=cpp_env,
                            timeout=2700,
                            parallel=parallel)


@pytest.mark.parametrize("build_kv_cache_compression_tests", ["80", "100"],
                         indirect=True)
def test_kv_cache_compression_unit_tests(build_kv_cache_compression_tests,
                                         build_dir):

    xml_name = "results-unit-tests-kv_cache_compression.xml"

    # Run the binary directly: the lightweight fixture builds only this gtest,
    # so a ctest directory scan would trip over unbuilt neighbors.
    _cpp.run_command(
        [
            f"{build_dir}/tests/unit_tests/kernels/nvfp4ColdPageKernelsTest",
            f"--gtest_output=xml:{build_dir}/{xml_name}",
        ],
        cwd=build_dir,
        env={**_os.environ},
        timeout=2700,
    )


@pytest.mark.parametrize("build_fmha_head104_tests", ["100", "120"],
                         indirect=True)
def test_fmha_head104_unit_tests(build_fmha_head104_tests: None,
                                 build_dir: _pl.Path) -> None:
    """Run the dedicated FMHA target on architectures without the full gtest suite."""
    _cpp.run_command(
        [
            f"{build_dir}/tests/unit_tests/kernels/fmhaHead104Test",
            f"--gtest_output=xml:{build_dir}/results-unit-tests-fmha-head104.xml",
        ],
        cwd=build_dir,
        env={**_os.environ},
        timeout=2700,
    )


# HALO-Q runs on Blackwell and Rubin only; the gtest skips other GPUs.
@pytest.mark.parametrize("build_haloq_planner_tests", ["100"], indirect=True)
def test_haloq_planner_unit_tests(build_haloq_planner_tests: None,
                                  build_dir: _pl.Path) -> None:

    xml_name = "results-unit-tests-haloq_planner.xml"

    _cpp.run_command(
        [
            f"{build_dir}/tests/unit_tests/kernels/moe/moeRebalanceHaloQTest",
            f"--gtest_output=xml:{build_dir}/{xml_name}",
        ],
        cwd=build_dir,
        env={**_os.environ},
        timeout=600,
    )


def test_modeling_v2_moe_routing_padding_unit_tests(
        build_modeling_v2_moe_routing_padding_tests: None,
        build_dir: _pl.Path) -> None:

    xml_name = "results-unit-tests-modeling_v2_moe_routing_padding.xml"

    _cpp.run_command(
        [
            f"{build_dir}/tests/unit_tests/kernels/moe/modelingV2MoeRoutingPaddingTest",
            f"--gtest_output=xml:{build_dir}/{xml_name}",
        ],
        cwd=build_dir,
        env={**_os.environ},
        timeout=600,
    )
