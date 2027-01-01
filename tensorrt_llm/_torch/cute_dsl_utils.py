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

import contextlib
import functools
import math
import os
import platform
import sys
import types
from collections.abc import Iterator
from typing import TYPE_CHECKING, Optional, Union

from ..logger import logger
from .cute_dsl_file_cache import install_cute_dsl_file_cache

if TYPE_CHECKING:
    import torch


def _skip_legacy_cutlass_mlir_helpers() -> None:
    """Keep Cutlass version discovery from importing its legacy helper tree."""
    legacy_name = "cutlass.base_dsl._mlir_helpers"
    if legacy_name in sys.modules:
        return

    # Cutlass uses pkgutil.walk_packages to hash its sources. The internal
    # package also ships this unused legacy helper tree alongside the canonical
    # cutlass._mlir_helpers package. Prevent pkgutil from descending into the
    # legacy tree, which would register the same MLIR value casters twice.
    legacy_module = types.ModuleType(legacy_name)
    legacy_module.__path__ = []
    sys.modules[legacy_name] = legacy_module


IS_CUTLASS_DSL_AVAILABLE = False

# Whether the installed CuTe DSL provides ``cutlass.utils.rubin_helpers``; set
# by the import probe below. Rubin kernels stay disabled when it is absent.
IS_CUTLASS_DSL_RUBIN_AVAILABLE = False
# The Rubin MXFP8 fused FC1+FC2 MoE kernel (moe/kernels/rubin/
# rubin_contiguous_grouped_blockscaled_gemm_fused_fc12_mxfp8.py) needs a newer
# CuTe DSL build than the bare rubin_helpers probe guarantees: it reaches
# ``cutlass.memory`` / ``cutlass.tensor_utils`` as real submodules, and older
# builds (e.g. 0.3.0+20260518) that lack them also miscompile its MXFP8
# block-scaled path even when the attribute access is shimmed. Treat the
# presence of both submodules as the capability marker for that kernel.
IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE = False
# The SM100/SM103 (data-center Blackwell) port of the MXFP8 fused FC1+FC2 MoE
# kernel (moe/kernels/blackwell/
# blackwell_contiguous_grouped_blockscaled_gemm_fused_fc12_mxfp8.py) only needs
# the public Blackwell helpers plus the same ``cutlass.memory`` /
# ``cutlass.tensor_utils`` submodules; it does not need ``rubin_helpers``.
IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE = False
# Why the flag above is False (the failed import), for the MoE dependency
# probe; empty while the flag is True or when CuTe DSL itself is absent.
MXFP8_FUSED_FC12_BLACKWELL_UNAVAILABLE_REASON = ""

# SM versions each MXFP8 fused FC12 op runs on. The op runners check them, and
# the MoE leaf builds its SM table (TrtllmCutedslFusedFc12Mxfp8Impl.sm_specs)
# from them.
MXFP8_FUSED_FC12_RUBIN_SM_VERSIONS = (107, )
MXFP8_FUSED_FC12_BLACKWELL_SM_VERSIONS = (100, 103)

# The MXFP8 fused FC12 workspace reset indexes the output it zeroes and the raw
# input it quantizes with Int32, so each holds at most this many elements.
MXFP8_FUSED_FC12_RESET_MAX_ELEMENTS = 2**31 - 1

if platform.system() != "Windows":
    try:
        from cutlass import cute  # noqa
        from cutlass.cutlass_dsl import BaseDSL
        _skip_legacy_cutlass_mlir_helpers()
        logger.info("cutlass dsl is available")
        IS_CUTLASS_DSL_AVAILABLE = True

        try:
            import cutlass.utils.rubin_helpers  # noqa
        except ImportError:
            pass
        else:
            logger.info("cutlass dsl Rubin helpers are available")
            IS_CUTLASS_DSL_RUBIN_AVAILABLE = True

        if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            try:
                import cutlass.memory  # noqa
                import cutlass.tensor_utils  # noqa
                logger.info(
                    "cutlass dsl supports the Rubin MXFP8 fused FC12 MoE kernel"
                )
                IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE = True
            except ImportError:
                logger.info(
                    "cutlass dsl build is too old for the Rubin MXFP8 fused "
                    "FC12 MoE kernel (no cutlass.memory / cutlass.tensor_utils); "
                    "MXFP8 CuTe DSL MoE is disabled")
        try:
            import cutlass.memory  # noqa
            import cutlass.tensor_utils  # noqa
            import cutlass.utils.blackwell_helpers  # noqa
            import cutlass.utils.blockscaled_layout  # noqa
            logger.info("cutlass dsl supports the Blackwell (SM100/SM103) "
                        "MXFP8 fused FC12 MoE kernel")
            IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE = True
        except ImportError as e:
            MXFP8_FUSED_FC12_BLACKWELL_UNAVAILABLE_REASON = (
                "installed CuTe DSL lacks a module the Blackwell MXFP8 fused "
                "FC12 kernel needs (cutlass.memory / cutlass.tensor_utils / "
                "cutlass.utils.blackwell_helpers / "
                f"cutlass.utils.blockscaled_layout): {e!r}")
            logger.info(
                f"{MXFP8_FUSED_FC12_BLACKWELL_UNAVAILABLE_REASON}; MXFP8 CuTe "
                "DSL MoE on SM100/SM103 is disabled")
    except ImportError:
        pass

if IS_CUTLASS_DSL_AVAILABLE:
    install_cute_dsl_file_cache()

_cute_dsl_process_target: str | None = None


def cute_dsl_target_matches(capability: tuple[int, int]) -> bool:
    """Whether the process target can run the H3 kernel on this device."""
    global _cute_dsl_process_target
    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    # The eager kernel-selection checks initialize the target. Compiled blocks
    # then compare a string without tracing into the CuTe DSL singleton.
    if _cute_dsl_process_target is None:
        _cute_dsl_process_target = BaseDSL._get_dsl().get_arch_enum().name
    major, minor = capability
    return _cute_dsl_process_target == f"sm_{major}{minor}a" or (
        capability == (10, 0) and _cute_dsl_process_target == "sm_100f")


class _GraphSafeDlpack:
    """DLPack export without a stream synchronization (safe under CUDA-graph capture)."""

    def __init__(self, tensor):
        self._tensor = tensor.detach()

    def __dlpack__(self, stream=None):
        return self._tensor.__dlpack__(stream=-1)

    def __dlpack_device__(self):
        return self._tensor.__dlpack_device__()


def graph_safe_cute_tensor(tensor,
                           assumed_align: int = 16,
                           dynamic_leading_dim: Optional[int] = None):
    """CuTe DSL view of a torch tensor whose export does not synchronize streams.

    ``dynamic_leading_dim``: the shape and the strides other than that (unit-stride) dimension's are runtime
    values, so one compiled kernel serves every size.
    """
    from cutlass.cute.runtime import from_dlpack

    view = from_dlpack(_GraphSafeDlpack(tensor), assumed_align=assumed_align)
    if dynamic_leading_dim is not None:
        view = view.mark_layout_dynamic(leading_dim=dynamic_leading_dim)
    return view


def gmem_ptr(tensor, dtype, assumed_align: int):
    """CuTe global-memory pointer of ``dtype`` to ``tensor``'s data (keeps no reference to the tensor)."""
    import cutlass.cute as cute

    return cute.runtime.make_ptr(dtype,
                                 tensor.data_ptr(),
                                 cute.AddressSpace.gmem,
                                 assumed_align=assumed_align)


@functools.lru_cache(maxsize=None)
def _smem_optin_bytes(device_index: int) -> int:
    import torch

    return torch.cuda.get_device_properties(
        device_index).shared_memory_per_block_optin


def smem_optin_bytes(
        device: Optional[Union[int, "torch.device"]] = None) -> int:
    """A CTA's opt-in shared memory limit on ``device`` (default: the current CUDA device)."""
    import torch

    if isinstance(device, torch.device):
        device = device.index
    if device is None:
        device = torch.cuda.current_device()
    return _smem_optin_bytes(device)


def install_cutlass_dsl_compatibility() -> None:
    """Restore CuTe aliases required by pinned third-party FA4 and QuACK."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        return

    import cutlass.cute as cute

    for name in ("ThrCopy", "ThrMma"):
        if not hasattr(cute.core, name) and hasattr(cute, name):
            setattr(cute.core, name, getattr(cute, name))
    if not hasattr(cute, "make_fragment") and hasattr(cute, "make_rmem_tensor"):
        cute.make_fragment = cute.make_rmem_tensor


def load_flash_attn_cute_forward():
    """FlashAttention-4's forward (``flash_attn.cute``) with the CuTe aliases it needs.

    Raises ``ImportError``, ``OSError`` or ``AttributeError`` when the CuTe DSL interface
    cannot be imported; callers decide whether that is fatal.
    """
    install_cutlass_dsl_compatibility()
    from flash_attn.cute.interface import _flash_attn_fwd

    return _flash_attn_fwd


# The variable FA4 reads once, at its first import, to turn its 2-CTA kernels off ("1").
FA_DISABLE_2CTA_ENV = "FA_DISABLE_2CTA"


@contextlib.contextmanager
def fa4_import_with_2cta_off() -> Iterator[None]:
    """Import ``flash_attn.cute`` inside this block to default FA4's 2-CTA kernels to off.

    FA4 reads ``FA_DISABLE_2CTA`` once, when it is first imported. When the operator has not set it,
    it is "1" for the block only, so the environment that worker processes inherit stays the
    operator's and each worker applies the same default when it imports FA4.
    """
    if FA_DISABLE_2CTA_ENV in os.environ:
        yield
        return
    os.environ[FA_DISABLE_2CTA_ENV] = "1"
    try:
        yield
    finally:
        os.environ.pop(FA_DISABLE_2CTA_ENV, None)


# SMs that a kernel resident for the whole step holds (the DWDP fabric gather;
# ``DwdpManager`` sets it once, before the model is built). Persistent grids
# leave them out, so CTAs that would land on those SMs do not run their static
# tile share as a second wave. The hook below wraps
# ``HardwareInfo.get_max_active_clusters`` on the class (installed when this
# module is imported, before any kernel queries occupancy) so every CuTeDSL
# persistent grid honors the reserve. Kernels that size their own persistent
# grids take the reserve as an argument from their module, which reads
# ``sm_reserve()`` (the KDA mixer reads it at construction). Callers that
# memoize the occupancy key it on ``sm_reserve()`` (the dense GEMM custom op
# does).
_sm_reserve = 0


def set_sm_reserve(reserve: int) -> None:
    """Keep ``reserve`` SMs out of persistent grids from now on (0 = none).

    A nonzero ``reserve`` must leave at least one SM of the current device.
    """
    global _sm_reserve
    if reserve < 0:
        raise ValueError(f"SM reserve must be non-negative, got {reserve}")
    if reserve:
        import torch

        if torch.cuda.is_available():
            sm_count = torch.cuda.get_device_properties(
                torch.cuda.current_device()).multi_processor_count
            if reserve >= sm_count:
                raise ValueError(
                    f"SM reserve {reserve} must leave at least one of "
                    f"{sm_count} SMs")
    if reserve and reserve != _sm_reserve:
        logger.info(
            f"[cute_dsl_utils] persistent grids launch with {reserve} SMs reserved"
        )
    _sm_reserve = reserve


def sm_reserve() -> int:
    """SMs kept out of persistent grids (see :func:`set_sm_reserve`)."""
    return _sm_reserve


def reserved_max_active_clusters(full: int, cluster_size: int,
                                 reserve: int) -> int:
    """``full`` clusters less enough to free ``reserve`` SMs, never below one.

    A non-positive ``full`` means the device cannot host the cluster shape and
    is returned unchanged, so callers' "unsupported" checks still fire.
    """
    if reserve <= 0 or full <= 0:
        return full
    # One cluster occupies cluster_size SMs.
    return max(1, full - math.ceil(reserve / max(1, cluster_size)))


def _cuda_driver_check(result, operation: str):
    from cuda.bindings import driver

    err = result[0]
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{operation} failed with CUDA error {err}")
    if len(result) == 1:
        return None
    if len(result) == 2:
        return result[1]
    return result[1:]


def _has_current_cuda_context() -> bool:
    import torch

    if not torch.cuda.is_available():
        return True
    try:
        from cuda.bindings import driver
    except ImportError:
        return True
    err, current_ctx = driver.cuCtxGetCurrent()
    return (err == driver.CUresult.CUDA_SUCCESS and current_ctx is not None
            and int(current_ctx) != 0)


def _forget_functions_of_released_context(device_id: int) -> None:
    # HardwareInfo caches its dummy-kernel CUfunction per device and reuses it
    # while the current CUcontext handle matches. Releasing the last reference
    # destroys the primary context, and the next primary context can get the
    # same handle, so the cached CUfunction would pass that check while invalid.
    # Another thread can retain the context again right after the release, so
    # the entry is dropped on every release, not only when the context is gone.
    hardware_info = getattr(sys.modules.get("cutlass.utils"), "HardwareInfo",
                            None)
    cache = getattr(hardware_info, "_device_function_cache", None)
    if cache is not None:
        cache.pop(device_id, None)


@contextlib.contextmanager
def ensure_cuda_context(device_id: int = 0):
    """Ensure a CUDA context for ``device_id`` is current on this thread.

    CuTe DSL's ``HardwareInfo`` calls CUDA driver APIs such as
    ``cuKernelGetFunction`` that require an active context on the calling
    thread. No-op when CUDA is unavailable, when ``device_id`` is not a valid
    device ordinal, or when the calling thread already has an active context on
    ``device_id`` (preserving green contexts and CUDA graph capture). Otherwise
    retains and pushes ``device_id``'s primary context for the scope and
    restores the caller's prior context on exit.
    """
    import torch

    if not torch.cuda.is_available():
        yield
        return
    if (not isinstance(device_id, int) or isinstance(device_id, bool)
            or not (0 <= device_id < torch.cuda.device_count())):
        yield
        return
    try:
        from cuda.bindings import driver
    except ImportError:
        yield
        return

    err, current_ctx = driver.cuCtxGetCurrent()
    if (err == driver.CUresult.CUDA_SUCCESS and current_ctx is not None
            and int(current_ctx) != 0):
        dev_err, current_dev = driver.cuCtxGetDevice()
        if (dev_err == driver.CUresult.CUDA_SUCCESS
                and int(current_dev) == device_id):
            yield
            return

    _cuda_driver_check(driver.cuInit(0), "cuInit")
    cu_device = _cuda_driver_check(driver.cuDeviceGet(device_id), "cuDeviceGet")
    primary_ctx = _cuda_driver_check(driver.cuDevicePrimaryCtxRetain(cu_device),
                                     "cuDevicePrimaryCtxRetain")
    pushed = False
    body_exc = None
    try:
        _cuda_driver_check(driver.cuCtxPushCurrent(primary_ctx),
                           "cuCtxPushCurrent")
        pushed = True
        yield
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        cleanup_errors = []
        if pushed:
            try:
                _cuda_driver_check(driver.cuCtxPopCurrent(), "cuCtxPopCurrent")
            except RuntimeError as exc:
                cleanup_errors.append(exc)
        try:
            _cuda_driver_check(driver.cuDevicePrimaryCtxRelease(cu_device),
                               "cuDevicePrimaryCtxRelease")
        except RuntimeError as exc:
            cleanup_errors.append(exc)
        else:
            _forget_functions_of_released_context(device_id)
        if cleanup_errors:
            cleanup_exc = (cleanup_errors[0] if len(cleanup_errors) == 1 else
                           RuntimeError("; ".join(
                               str(item) for item in cleanup_errors)))
            if body_exc is not None:
                raise cleanup_exc from body_exc
            raise cleanup_exc


def _install_sm_reserve() -> None:
    if not IS_CUTLASS_DSL_AVAILABLE:
        return
    try:
        from cutlass.utils import HardwareInfo
    except ImportError:
        return
    if getattr(HardwareInfo.get_max_active_clusters, "_trtllm_sm_reserve_hook",
               False):
        return
    original = HardwareInfo.get_max_active_clusters

    def get_max_active_clusters(self, cluster_size: int, *args,
                                **kwargs) -> int:
        if _has_current_cuda_context():
            full = original(self, cluster_size, *args, **kwargs)
        else:
            with ensure_cuda_context(getattr(self, "device_id", 0)):
                full = original(self, cluster_size, *args, **kwargs)
        return reserved_max_active_clusters(full, cluster_size, sm_reserve())

    get_max_active_clusters._trtllm_sm_reserve_hook = True
    HardwareInfo.get_max_active_clusters = get_max_active_clusters


_install_sm_reserve()

# The ``CUkernel`` of the empty kernel of the occupancy queries of ``HardwareInfo``
# for each device ordinal (see ``_install_occupancy_kernel_cache``).
_occupancy_kernels: dict[int, object] = {}


def _load_occupancy_kernel(hardware_info) -> object:
    """Compile and load the empty kernel of ``hardware_info`` as ``HardwareInfo`` does.

    Returns the ``CUkernel`` of the loaded library. A library loads into every
    context of the process, so one kernel serves each context of the device.
    """
    import tempfile

    import cutlass.cute as cute
    from cuda.bindings import driver

    with tempfile.TemporaryDirectory() as dump_dir:
        compiled = cute.compile(hardware_info._host_function,
                                options=f"--dump-dir={dump_dir} --keep-cubin")
        library = _cuda_driver_check(
            driver.cuLibraryLoadData(compiled.artifacts.CUBIN, None, None, 0,
                                     None, None, 0), "cuLibraryLoadData")
    kernels = _cuda_driver_check(driver.cuLibraryEnumerateKernels(1, library),
                                 "cuLibraryEnumerateKernels")
    return kernels[0]


def _install_occupancy_kernel_cache() -> None:
    """Compile the empty kernel of ``HardwareInfo`` occupancy queries once for each device.

    ``HardwareInfo.get_max_active_clusters`` compiles an empty kernel on each
    call. The compile writes to a temporary directory, so the CuTe DSL file
    cache does not keep it. With this hook, a process compiles the kernel once
    for each device. Each call still gets the function of the current context
    and queries the occupancy, so a green context keeps its SM count. No lock
    is held during the compile: two threads can each compile the kernel once.
    """
    if not IS_CUTLASS_DSL_AVAILABLE:
        return
    try:
        from cuda.bindings import driver
        from cutlass.utils import HardwareInfo
    except ImportError:
        return
    original = getattr(HardwareInfo, "_get_device_function", None)
    if original is None or getattr(original, "_trtllm_occupancy_kernel_cache",
                                   False):
        return

    def _get_device_function(self):
        try:
            device = int(
                _cuda_driver_check(driver.cuCtxGetDevice(), "cuCtxGetDevice"))
            kernel = _occupancy_kernels.get(device)
            if kernel is None:
                kernel = _occupancy_kernels.setdefault(
                    device, _load_occupancy_kernel(self))
            return _cuda_driver_check(driver.cuKernelGetFunction(kernel),
                                      "cuKernelGetFunction")
        except (AttributeError, RuntimeError) as e:
            logger.warning_once(
                "[cute_dsl_utils] HardwareInfo compiles its occupancy kernel "
                f"on each query: {type(e).__name__}: {e}",
                key="cute_dsl_utils.occupancy_kernel_cache")
            return original(self)

    _get_device_function._trtllm_occupancy_kernel_cache = True
    HardwareInfo._get_device_function = _get_device_function


_install_occupancy_kernel_cache()


def graph_safe_from_dlpack(tensor, assumed_align: int = 16):
    """``cutlass.cute.runtime.from_dlpack`` of ``tensor`` without the DLPack export's stream
    synchronization, so it can run during CUDA-graph capture."""
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(_GraphSafeDlpack(tensor), assumed_align=assumed_align)
