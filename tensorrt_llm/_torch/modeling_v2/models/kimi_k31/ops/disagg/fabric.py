# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The physical NVLink domain of a GB300 device, as reported by NVML."""

from ctypes import byref

import torch


def local_fabric() -> tuple[bytes, int] | None:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        try:
            uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
            if not uuid.startswith("GPU-"):
                uuid = "GPU-" + uuid
            device = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            try:
                info = pynvml.c_nvmlGpuFabricInfo_v2_t()
                info.version = pynvml.nvmlGpuFabricInfo_v2
                pynvml.nvmlDeviceGetGpuFabricInfoV(device, byref(info))
            except (
                AttributeError,
                pynvml.NVMLError_FunctionNotFound,
                pynvml.NVMLError_ArgumentVersionMismatch,
            ):
                info = pynvml.c_nvmlGpuFabricInfo_t()
                pynvml.nvmlDeviceGetGpuFabricInfo(device, byref(info))
            group = bytes(info.clusterUuid)
            if (
                info.status != pynvml.NVML_SUCCESS
                or info.state != pynvml.NVML_GPU_FABRIC_STATE_COMPLETED
                or len(group) != 16
                or not any(group)
            ):
                return None
            return group, int(info.cliqueId)
        finally:
            pynvml.nvmlShutdown()
    except (pynvml.NVMLError, AttributeError, ValueError, OSError):
        return None


def valid_domain(value) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], bytes)
        and len(value[0]) == 16
        and any(value[0])
        and type(value[1]) is int
        and value[1] >= 0
    )


def different_domains(local, remote) -> bool:
    """Both endpoints must prove a completed domain before the inter-domain optimization is available."""
    return valid_domain(local) and valid_domain(remote) and tuple(local) != tuple(remote)
