# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Modified by TensorRT-LLM (see 3rdparty/vendor_patches/flashinfer-prims-ts.patch).
# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Device-local occupancy probes shared by PrimTS attention planners."""

import functools
from typing import Any


def resolve_enable_pdl(enable_pdl: bool | None, device: Any) -> bool:
    """Resolve ``enable_pdl`` with FlashInfer's helper, or a local fallback when it has none."""
    import flashinfer.utils as flashinfer_utils

    upstream = getattr(flashinfer_utils, "resolve_enable_pdl", None)
    if upstream is not None:
        return upstream(enable_pdl, device)
    if enable_pdl is None:
        return flashinfer_utils.device_support_pdl(device)
    if not isinstance(enable_pdl, bool):
        raise TypeError("enable_pdl must be a bool or None")
    return enable_pdl


@functools.cache
def cluster_limits(device_index: int) -> tuple[int, int]:
    """Return single-CTA occupancy and the largest launchable CTA cluster."""
    import cutlass.utils as utils
    import torch
    from cuda.bindings import driver as cuda_drv

    from tensorrt_llm._torch.cute_dsl_utils import ensure_cuda_context

    with ensure_cuda_context(device_index), torch.cuda.device(device_index):
        stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
        info = utils.HardwareInfo(device_index)
        single_cta = info.get_max_active_clusters(1, stream)
        config = cuda_drv.CUlaunchConfig()
        config.blockDimX, config.blockDimY, config.blockDimZ = 128, 1, 1
        config.gridDimX, config.gridDimY, config.gridDimZ = 1, 1, 1
        config.hStream = stream
        status, limit = cuda_drv.cuOccupancyMaxPotentialClusterSize(info.kernel, config)
        if status != cuda_drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Cannot query maximum CUDA cluster size: {status}")
        return int(single_cta), int(limit)


def get_max_active_clusters(cluster_size: int) -> int:
    import torch

    return query_max_active_clusters(torch.cuda.current_device(), cluster_size)


def is_sm107_compile_target() -> bool:
    """Whether generated code may use resources exclusive to native SM107."""
    from cutlass.base_dsl.arch import Arch
    from cutlass.cutlass_dsl import BaseDSL

    # Read the import-time probe: this check is also evaluated while tracing
    # task bodies, where CuTe DSL 4.9 rejects calls to memoized functions.
    from ..device.packing import RUBIN_CUTE_DSL_AVAILABLE

    arch = BaseDSL._get_dsl().get_arch_enum()
    return RUBIN_CUTE_DSL_AVAILABLE and Arch.sm_107 <= arch <= Arch.sm_107f


@functools.cache
def query_max_active_clusters(device_index: int, cluster_size: int) -> int:
    import cutlass.utils as utils
    import torch
    from cuda.bindings import driver as cuda_drv

    from tensorrt_llm._torch.cute_dsl_utils import ensure_cuda_context

    single_cta, max_cluster_size = cluster_limits(device_index)
    if cluster_size == 1:
        return single_cta
    if cluster_size > max_cluster_size:
        return 0
    with ensure_cuda_context(device_index), torch.cuda.device(device_index):
        stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
        return int(
            utils.HardwareInfo(device_index).get_max_active_clusters(
                cluster_size, stream
            )
        )
