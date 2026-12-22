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


def _nvidia_smi_index(cuda_ordinal: int) -> int:
    """Find the nvidia-smi index of a CUDA device through its PCI bus ID."""
    import pynvml
    import torch

    properties = torch.cuda.get_device_properties(cuda_ordinal)
    pci_bus_id = (
        f"{properties.pci_domain_id:x}:{properties.pci_bus_id:x}:{properties.pci_device_id:x}"
    )
    pynvml.nvmlInit()
    try:
        return pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByPciBusId(pci_bus_id))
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
        gpu_index = _nvidia_smi_index(cuda_ordinal)
        if gpu_index not in ucx_devices:
            raise ValueError(
                f"ucx_devices has no entry for nvidia-smi index {gpu_index} "
                f"(CUDA device {cuda_ordinal})"
            )
        net_devices = ucx_devices[gpu_index]
    else:
        net_devices = ucx_devices

    # Standalone donors can supply a device string without going through the LLM config.
    if not re.fullmatch(UCX_DEVICES_PATTERN, net_devices):
        raise ValueError(
            f"Invalid ucx_devices {net_devices!r}. Use literal device names with optional port :1."
        )
    # NIXL splits on comma-space and appends port 1 to each device name.
    return ", ".join(entry.partition(":")[0].strip() for entry in net_devices.split(","))
