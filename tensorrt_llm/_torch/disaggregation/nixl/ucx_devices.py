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

import os

from tensorrt_llm.llmapi.llm_args import UcxDevices


def _nvml_gpu_index(device: int) -> int:
    """Match a CUDA ordinal to its nvidia-smi index even when CUDA enumerates GPUs differently."""
    import pynvml
    from cuda.core import Device

    bus_id = Device(device).pci_bus_id
    pynvml.nvmlInit()
    try:
        return pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByPciBusId(bus_id))
    finally:
        pynvml.nvmlShutdown()


def _template_gpu_index(device: int) -> int:
    """Preserve the original remote cache token numbering for string configurations."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return device
    entries = [v.strip() for v in visible.split(",") if v.strip()]
    if device >= len(entries):
        raise ValueError(f"cannot map CUDA device {device} through CUDA_VISIBLE_DEVICES={visible}")
    entry = entries[device]
    return int(entry) if entry.isdigit() else _nvml_gpu_index(device)


def resolve_ucx_devices(devices: UcxDevices | None, device: int | None = None) -> str | None:
    """Select the agent's device list and expand any GPU tokens."""
    if devices is None:
        return None
    if isinstance(devices, dict) or "{GPU}" in devices or "{SIBLING_GPU}" in devices:
        if device is None:
            import torch

            device = torch.cuda.current_device()
        if isinstance(devices, dict):
            gpu = _nvml_gpu_index(device)
            if gpu not in devices:
                raise ValueError(f"ucx_devices has no entry for physical GPU {gpu}")
            devices = devices[gpu]
        else:
            gpu = _template_gpu_index(device)
        devices = devices.replace("{GPU}", str(gpu)).replace("{SIBLING_GPU}", str(gpu ^ 1))
    if "{" in devices or "}" in devices:
        raise ValueError(
            f"UCX devices {devices!r}: unknown token (known: {{GPU}}, {{SIBLING_GPU}})"
        )
    return devices


def nixl_ucx_backend_params(
    devices: UcxDevices | None, device: int | None = None
) -> dict[str, str]:
    """NIXL splits device_list on comma-space and appends port 1 to each name."""
    devices = resolve_ucx_devices(devices, device)
    if not devices:
        return {}
    names = []
    for entry in devices.split(","):
        name, _, port = entry.strip().partition(":")
        if not name or port not in ("", "1"):
            raise ValueError(
                f"UCX devices {devices!r}: {entry.strip()!r} is not '<device>' or '<device>:1' (NIXL's UCX "
                "backend uses port 1 of each device)"
            )
        names.append(name)
    return {"device_list": ", ".join(names)}
