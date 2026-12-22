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
"""UCX device selection for NIXL agents used by KV transfers and remote cache."""

import re

from tensorrt_llm.llmapi.llm_args import UCX_DEVICES_PATTERN, UcxDevices


def _nvml_gpu_index(cuda_ordinal: int) -> int:
    """Match a CUDA ordinal to its nvidia-smi index even when CUDA enumerates GPUs differently."""
    import pynvml
    from cuda.core import Device

    bus_id = Device(cuda_ordinal).pci_bus_id
    pynvml.nvmlInit()
    try:
        return pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByPciBusId(bus_id))
    finally:
        pynvml.nvmlShutdown()


def resolve_nixl_ucx_device_list(
    ucx_devices: UcxDevices, *, cuda_ordinal: int | None = None
) -> str:
    """Return NIXL's device_list for the given CUDA ordinal or the current device."""
    if isinstance(ucx_devices, dict):
        if cuda_ordinal is None:
            import torch

            cuda_ordinal = torch.cuda.current_device()
        gpu = _nvml_gpu_index(cuda_ordinal)
        if gpu not in ucx_devices:
            raise ValueError(f"ucx_devices has no entry for physical GPU {gpu}")
        devices = ucx_devices[gpu]
    else:
        devices = ucx_devices

    # Standalone donors can supply a device string without going through the LLM config.
    if not re.fullmatch(UCX_DEVICES_PATTERN, devices):
        raise ValueError(
            f"Invalid ucx_devices {devices!r}. Use literal device names with optional port :1."
        )
    # NIXL splits on comma-space and appends port 1 to each device name.
    return ", ".join(entry.partition(":")[0].strip() for entry in devices.split(","))
