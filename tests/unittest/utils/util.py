# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import faulthandler
import math
import os
import shutil
import unittest
from contextlib import contextmanager, nullcontext
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, ContextManager, Generator, Protocol

import psutil
import pynvml
import pytest
import torch

try:
    from cuda.bindings import driver as cuda
    from cuda.bindings import nvrtc
except ImportError:
    from cuda import cuda, nvrtc

from parameterized import parameterized

from tensorrt_llm._torch.hostfunc import DeviceSleepCtl, launch_sleep_hostfunc
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.llmapi.utils import get_total_gpu_memory


def ASSERT_DRV(err):
    if isinstance(err, cuda.CUresult):
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError('Cuda Error: {}'.format(err))
    elif isinstance(err, nvrtc.nvrtcResult):
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError('Nvrtc Error: {}'.format(err))
    else:
        raise RuntimeError('Unknown error type: {}'.format(err))


# ref: https://github.com/NVIDIA/cuda-python/blob/main/examples/extra/jit_program_test.py
def getSMVersion():
    # Init
    try:
        err, = cuda.cuInit(0)
    except RuntimeError as exc:
        # Missing/broken driver (e.g. CPU-only collection hosts). Returning inf
        # keeps every SM-gated parametrization, so collection sees the superset
        # of test IDs; no GPU test can run on such a host anyway.
        print(f"WARNING: CUDA driver init failed in getSMVersion(): {exc}")
        return math.inf
    if err == cuda.CUresult.CUDA_ERROR_NO_DEVICE:
        print("WARNING: CUDA reports no device in getSMVersion(). "
              "Tests that require a GPU will be skipped.")
        return -1
    ASSERT_DRV(err)

    # Device
    err, cuDevice = cuda.cuDeviceGet(0)
    ASSERT_DRV(err)

    # Get target architecture
    err, sm_major = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        cuDevice)
    ASSERT_DRV(err)
    err, sm_minor = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        cuDevice)
    ASSERT_DRV(err)

    return sm_major * 10 + sm_minor


def getCUDAVersion():
    import subprocess

    try:
        cuda_version = subprocess.run(['nvcc', '--version'],
                                      stdout=subprocess.PIPE,
                                      universal_newlines=True,
                                      timeout=60)
        output = cuda_version.stdout.split()
        release_version = output[-4].replace(',', '.').split('.')
        return int(release_version[0]) * 100 + int(release_version[1])
    except Exception as e:
        print(f"Error getting CUDA version: {e}")


def isSM100Family():
    sm = getSMVersion()
    return sm >= 100 and sm < 110


def isSM120Family():
    sm = getSMVersion()
    return sm >= 120 and sm < 130


skip_pre_ada = pytest.mark.skipif(
    getSMVersion() < 89,
    reason="This test is not supported in pre-Ada architecture")
skip_pre_hopper = pytest.mark.skipif(
    getSMVersion() < 90,
    reason="This test is not supported in pre-Hopper architecture")
skip_no_hopper = pytest.mark.skipif(
    getSMVersion() != 90,
    reason="This test is only supported in Hopper architecture")
skip_pre_blackwell = pytest.mark.skipif(
    getSMVersion() < 100,
    reason="This test is not supported in pre-Blackwell architecture")
skip_blackwell = pytest.mark.skipif(
    isSM100Family(),
    reason="This test is not supported in Blackwell architecture")
skip_blackwell_geforce = pytest.mark.skipif(
    isSM120Family(), reason="This test is not supported on SM 120 family")
skip_pre_rubin = pytest.mark.skipif(
    getSMVersion() < 107,
    reason="This test is not supported in pre-Rubin architecture")
skip_rubin = pytest.mark.skipif(
    100 <= getSMVersion() < 110 and getSMVersion() not in (100, 103),
    reason="This test is not supported on non-Blackwell 100f architectures")

# If used together with @parameterized, we have to use unittest.skipIf instead of pytest.mark.skipif
skip_pre_ada_unittest = unittest.skipIf(
    getSMVersion() < 89 or (getSMVersion() == 89 and getCUDAVersion() < 1204),
    reason=
    "This test is not supported in pre-Ada architecture, and for Ada we require cuda version >= 12.4"
)
skip_pre_hopper_unittest = unittest.skipIf(
    getSMVersion() < 90,
    reason="This test is not supported in pre-Hopper architecture")
skip_pre_blackwell_unittest = unittest.skipIf(
    getSMVersion() < 100,
    reason="This test is not supported in pre-Blackwell architecture")
skip_non_ada_unittest = unittest.skipIf(
    getSMVersion() != 89,
    reason="This test is only supported in Ada architecture")
skip_non_hopper_unittest = unittest.skipIf(
    getSMVersion() != 90,
    reason="This test is only supported in Hopper architecture")
skip_neither_ada_nor_hopper_unittest = unittest.skipIf(
    getSMVersion() != 90 and getSMVersion() != 89,
    reason="This test is only supported in Ada or Hopper architecture")

IGNORE_ARCH = os.environ.get('TLLM_TEST_IGNORE_ARCH', False)
force_ampere = pytest.mark.skipif(
    (not IGNORE_ARCH) and (getSMVersion() < 80 or getSMVersion() > 89),
    reason="This test is only enabled in Ampere architecture")


def is_bf16(dtype):
    return dtype == 'bfloat16' or dtype == 'bf16' or dtype == torch.bfloat16


def skip_fp8_pre_ada(use_fp8):
    if use_fp8 and getSMVersion() < 89:
        pytest.skip("FP8 is not supported on pre-Ada architectures")


def skip_fp4_pre_blackwell(use_fp4):
    if use_fp4 and getSMVersion() < 100:
        pytest.skip("FP4 is not supported on pre-Blackwell architectures")


def skip_num_gpus_less_than(num_gpus: int):
    return pytest.mark.skipif(
        torch.cuda.device_count() < num_gpus,
        reason=f"The test needs at least {num_gpus} GPUs, skipping")


skip_single_gpu = skip_num_gpus_less_than(2)


def compose_decorator(*decorators):

    def composed_decorator(f):
        for dec in reversed(decorators):
            f = dec(f)
        return f

    return composed_decorator


pytest.mark.gpu2 = compose_decorator(skip_single_gpu, pytest.mark.gpu2)
pytest.mark.gpu4 = compose_decorator(skip_num_gpus_less_than(4),
                                     pytest.mark.gpu4)


def skip_gpu_memory_less_than(required_memory: int):
    memory = get_total_gpu_memory(0)
    return pytest.mark.skipif(
        required_memory > memory,
        reason=
        f'Not enough GPU memory for this test (wanted {required_memory}, have {memory})'
    )


skip_gpu_memory_less_than_40gb = skip_gpu_memory_less_than(40 * 1000 * 1000 *
                                                           1000)

skip_gpu_memory_less_than_80gb = skip_gpu_memory_less_than(80 * 1000 * 1000 *
                                                           1000)

skip_gpu_memory_less_than_138gb = skip_gpu_memory_less_than(138 * 1000 * 1000 *
                                                            1000)


def check_nvlink():
    "check nvlink is active"
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count > 0:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            try:
                link_state = pynvml.nvmlDeviceGetNvLinkState(handle, 0)
                print(f"Link state is {link_state}")

            except pynvml.NVMLError as error:
                print(
                    f"Device does not seem to support NVLink or there's an issue: {error}"
                )
        pynvml.nvmlShutdown()
        return True

    except pynvml.NVMLError as error:
        print(f"Error initializing NVML or other NVML error: {error}")
        return False


skip_nvlink_inactive = unittest.skipIf(not check_nvlink(),
                                       reason="nvlink is inactive.")


# This function names will make all unit tests names to show the values of all parameters in @parameterized.expand
def unittest_name_func(testcase_func, param_num, param):
    expand_params = lambda params: '_'.join([
        expand_params(x) if isinstance(x, (list, tuple)) else str(x)
        for x in params
    ])
    name = expand_params(param.args)
    return "%s_%s" % (
        testcase_func.__name__,
        parameterized.to_safe_name(name),
    )


@contextlib.contextmanager
def altered_env(**kwargs):
    old = {}
    for k, v in kwargs.items():
        if k in os.environ:
            old[k] = os.environ[k]
        os.environ[k] = v
    try:
        yield
    finally:
        for k in kwargs:
            if k not in old:
                os.environ.pop(k)
            else:
                os.environ[k] = old[k]


def similarity_score(a, b):
    "similar compare a and b "
    return SequenceMatcher(None, a, b).ratio()


def similar(a, b, threshold=0.8):
    "similar compare a and b "
    return similarity_score(a, b) >= threshold


def get_project_root(test_file: str) -> Path:
    return next(p for p in Path(test_file).resolve().parents
                if (p / 'tests').is_dir() and (p / "tensorrt_llm").is_dir())


@contextmanager
def default_dtype(dtype: torch.dtype):
    cur_default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    yield
    torch.set_default_dtype(cur_default)


def woq_assert_near_eq(ref, act, wTypeId):
    # match the scale in cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_preprocessors.cpp
    if wTypeId == 1:
        bits_in_type = 8
    else:
        bits_in_type = 4
    quant_range_scale = 1.0 / float(1 << (bits_in_type - 1))

    max_val = torch.max(abs(ref)).item()
    atol = (max_val * quant_range_scale) * 1.5  # allow for rounding
    torch.testing.assert_close(ref, act, atol=atol, rtol=1e-7)


def woq_groupwise_gt_matmul(mat1, ref_torch_weights, bias=None):
    ref = torch.matmul(mat1, ref_torch_weights)
    if bias is not None:
        ref += bias
    return ref


def flatten_list_generator(
        nested_list: list[Any]) -> Generator[Any, None, None]:
    if not isinstance(nested_list, list):
        yield nested_list
    else:
        for item in nested_list:
            yield from flatten_list_generator(item)


def flatten_list(nested_list: list[Any]) -> list[Any]:
    return list(flatten_list_generator(nested_list))


def duplicate_list_to_length(list: list[Any], target_length: int) -> list[Any]:
    if target_length < len(list):
        return list[:target_length]
    duplicated_list = list * (target_length // len(list))
    remain = target_length % len(list)
    if remain != 0:
        duplicated_list += list[:remain]
    return duplicated_list


# Check a certain percentage of elements in two tensors are within a tolerance
def check_accuracy(a, b, atol, rtol, percent):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    left = torch.abs(a - b)
    right = atol + rtol * torch.abs(b)
    count = torch.sum(left > right)
    mismatch_percent = count / a.numel()
    if not (mismatch_percent < 1 - percent):
        raise Exception("Mismatch percentage is %f for rtol %f" %
                        (mismatch_percent, rtol))


skip_ray = pytest.mark.skipif(
    mpi_disabled(), reason="This test is skipped for Ray orchestrator.")


def device_sleep(
    duration_s: float,
    *,
    ctl: DeviceSleepCtl,
    spin_s: float = 0.1,
) -> None:
    launch_sleep_hostfunc(ctl, duration_s, spin_s=spin_s)


class UutProvider(Protocol):

    def __call__(self, is_warmup: bool) -> ContextManager[Callable[[], None]]:
        ...


@contextmanager
def assert_no_cuda_sync(
    sync_timeout_s: float = 5, ) -> Generator[None, None, None]:
    """Check that the function does not stream synchronize."""
    if int(os.environ.get("CUDA_LAUNCH_BLOCKING", 0)):
        print("CUDA_LAUNCH_BLOCKING set, skipping 'assert_no_cuda_sync'")
        yield None
        return

    # NB: This implementation only assumes that the CUDA operations performed
    #     in the guarded scope use the currently selected CUDA stream. This
    #     should also cover custom Torch ops as well as non-Torch kernels.
    #
    #     Python's faulthandler is used to provide tracebacks which can help
    #     pin-pointing synchronizing code. This is combined with PyTorch's
    #     less general (instrumentation based) tooling, which is expected
    #     to provide improved error reporting for those issues which it can
    #     detect.

    sleep_finished_event = torch.cuda.Event()
    scope_finished_event = torch.cuda.Event()

    torch.cuda.synchronize()
    sleep_ctl = DeviceSleepCtl()
    faulthandler.dump_traceback_later(sync_timeout_s)
    device_sleep(2 * sync_timeout_s, ctl=sleep_ctl)  # cancelled below
    sleep_finished_event.record()
    torch_debug_mode_orig = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        try:
            yield None
        finally:
            torch.cuda.set_sync_debug_mode(torch_debug_mode_orig)
        assert not sleep_finished_event.query(
        ), """sync code should return quickly"""
    finally:
        faulthandler.cancel_dump_traceback_later()
        sleep_ctl.cancel()
        scope_finished_event.record()
        scope_finished_event.synchronize()


def run_test_with_warmup(
    uut_provider: UutProvider,
    warmup_sizes_bytes: tuple[int] = (4 * 2**30, ),
    *,
    max_sync_s: float | None,
):
    """Run UUT including setup and warmup.

    This is mainly used to check that the UUT does not CUDA device sync. Thus,
    given that PyTorch's caching memory allocator can device sync when it runs
    out of cached GPU memory segments, the warmup allocates some GPU memory.

    The warmup also runs the test once. This avoids issues with things like lazy loading
    of device code. The UUT provider can use the 'is_warmup' argument to adapt its
    behavior to the warmup and final test runs.

    If max_sync_s is provided, this helper checks that the UUT does not device sync,
    assuming that the sync (CPU) part of the code takes no longer than max_sync_s
    seconds to complete.

    It is the user's responsibility to ensure that the amount of submitted work
    does not exceed the CUDA driver/device queue capacity, which would make
    the execution appear synchronous.
    """
    with torch.cuda.Stream():
        with uut_provider(is_warmup=True) as uut:
            bufs = []
            for warmup_size in warmup_sizes_bytes:
                bufs.append(
                    torch.ones(warmup_size,
                               device=torch.cuda.current_device(),
                               dtype=torch.int8))
            del bufs
            uut()

        with uut_provider(is_warmup=False) as uut:
            with (assert_no_cuda_sync(sync_timeout_s=max_sync_s)
                  if max_sync_s is not None else nullcontext()):
                uut()


_pynvmlInited = False


def get_current_process_gpu_memory(include_subprocess: bool = False) -> int:
    """
    Returns GPU memory usage for current process in bytes.
    """
    global _pynvmlInited
    if not _pynvmlInited:
        pynvml.nvmlInit()
        _pynvmlInited = True

    # Get current process ID
    targets = [os.getpid()]
    if include_subprocess:
        targets.extend(
            p.pid for p in psutil.Process(targets[0]).children(recursive=True))
    targets = frozenset(targets)

    # Get device handle for GPU 0
    device_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    # Get running processes
    processes = pynvml.nvmlDeviceGetComputeRunningProcesses(device_handle)

    # Find current process
    return sum(process.usedGpuMemory for process in processes
               if process.pid in targets)


def stage_headerless_trtllm_package(
    tmp_path: Path, ) -> tuple[Path, Path, dict[str, str]]:
    """Create a shadow tensorrt_llm package without include/ and child env.

    Stages a shadow package tree, a failing pip stub, and a child environment
    whose LD_LIBRARY_PATH, PATH, and PYTHONPATH prefer the shadow package over
    the installed wheel. Returns (shadow_site, shadow_pkg, child_env).
    """
    import tensorrt_llm

    real_pkg = Path(tensorrt_llm.__file__).resolve().parent
    real_libs = (real_pkg / "libs").resolve()
    shadow_site = tmp_path / "shadow_site"
    shadow_pkg = shadow_site / "tensorrt_llm"
    shadow_pkg.mkdir(parents=True)
    for sibling in (
            "triton_kernels",
            "fmha_sm100",
            "fmha_sm100_prefill_bf16x",
            "fmha_sm100_q8kv8",
            "nccl",
    ):
        sibling_src = real_pkg.parent / sibling
        if sibling_src.exists():
            (shadow_site / sibling).symlink_to(sibling_src)
    for entry in real_pkg.iterdir():
        if entry.name == "include":
            continue
        if entry.name == "libs" and entry.is_dir():
            shadow_libs = shadow_pkg / "libs"
            shadow_libs.mkdir()
            for lib_entry in entry.iterdir():
                (shadow_libs / lib_entry.name).symlink_to(lib_entry)
        elif entry.name.startswith("bindings") and entry.suffix == ".so":
            shutil.copy2(entry, shadow_pkg / entry.name)
        else:
            (shadow_pkg / entry.name).symlink_to(entry)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_pip = fake_bin / "pip"
    fake_pip.write_text("#!/bin/sh\nexit 1\n")
    fake_pip.chmod(0o755)

    child_env = os.environ.copy()
    kept_ld_paths = [
        entry
        for entry in child_env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if entry and Path(entry).resolve() != real_libs
    ]
    child_env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(shadow_pkg / "libs"), *kept_ld_paths])
    child_env["PATH"] = f"{fake_bin}{os.pathsep}{child_env.get('PATH', '')}"
    child_env["PYTHONPATH"] = os.pathsep.join(
        entry for entry in (str(shadow_site), child_env.get("PYTHONPATH"))
        if entry)
    return shadow_site, shadow_pkg, child_env
