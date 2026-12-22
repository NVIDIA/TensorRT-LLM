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
from pathlib import Path

from tensorrt_llm.llmapi.llm_args import UCX_DEVICES_PATTERN, UcxDevices
from tensorrt_llm.logger import logger

_NVIDIA_DRIVER = Path("/sys/bus/pci/drivers/nvidia")


def _pci_address_order(address: str) -> tuple[int, int, int, int]:
    """Return (domain, bus, device, function) of a PCI address such as 0000:ba:00.0."""
    domain, bus, device_and_function = address.split(":")
    device, function = device_and_function.split(".")
    return int(domain, 16), int(bus, 16), int(device, 16), int(function, 16)


def _host_gpu_addresses() -> list[str]:
    """List the PCI addresses of the host's GPUs in the order that nvidia-smi numbers them.

    sysfs lists every GPU of the host, also in a container or job step that can use only some of them.
    """
    return sorted((entry.name for entry in _NVIDIA_DRIVER.glob("*:*:*.*")), key=_pci_address_order)


def _locate_host_gpu(cuda_ordinal: int) -> tuple[int, str]:
    """Return the host GPU index and the PCI address of a CUDA device."""
    import torch

    properties = torch.cuda.get_device_properties(cuda_ordinal)
    address = (
        f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:"
        f"{properties.pci_device_id:02x}.0"
    )
    addresses = _host_gpu_addresses()
    if address not in addresses:
        raise ValueError(
            f"CUDA device {cuda_ordinal} at PCI {address} is not among the GPUs "
            f"in {_NVIDIA_DRIVER}: {addresses}"
        )
    return addresses.index(address), address


def resolve_nixl_ucx_device_list(
    ucx_devices: UcxDevices, *, cuda_ordinal: int | None = None
) -> str:
    """Return NIXL's device_list for the given CUDA ordinal or the current device."""
    if isinstance(ucx_devices, dict):
        if cuda_ordinal is None:
            import torch

            cuda_ordinal = torch.cuda.current_device()
        gpu_index, pci_address = _locate_host_gpu(cuda_ordinal)
        if gpu_index not in ucx_devices:
            raise ValueError(
                f"ucx_devices has no entry for host GPU index {gpu_index} "
                f"(CUDA device {cuda_ordinal}, PCI {pci_address}). Add an entry for this index."
            )
        net_devices = ucx_devices[gpu_index]
        logger.info(
            f"CUDA device {cuda_ordinal} is host GPU {gpu_index} ({pci_address}); "
            f"ucx_devices selects {net_devices!r}"
        )
    else:
        net_devices = ucx_devices

    # Callers of make_donor can pass a string that pydantic did not check.
    if not re.fullmatch(UCX_DEVICES_PATTERN, net_devices):
        raise ValueError(
            f"Invalid ucx_devices {net_devices!r}. Use RDMA device names with optional port :1."
        )
    # NIXL splits on comma-space and appends port 1 to each device name.
    return ", ".join(entry.partition(":")[0].strip() for entry in net_devices.split(","))
