# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die-local kernel's L2 prefetch, chosen per GPU from its board part number.

The producer warp of ``k2::k_attnK`` can issue ``prefetch.global.L2`` for the K and V granules two
blocks ahead of the stage it issues (``prefetch`` 2) or not (0). The two kernels compute the same bits
(the prefetch changes when bytes reach L2, never which bytes are read or how they are summed); only
their speed differs, and it differs by HBM class, which is a property of the board SKU (the third field
of the GPU board part number ``699-2G558-<SKU>-<revision>``):

==========  =====  ===================================================================================
SKU         class  16-layer graph vs the two-kernel form, us/layer (ABBA rounds)
==========  =====  ===================================================================================
0200        A      prefetch 2: -19.4 .. -20.5; prefetch 0: not measured on this SKU
1202, 2202  A      prefetch 2: -17.9 .. -22.6; prefetch 0: -9.2 .. -12.0
0202        A      not measured; class A by part number
0201        B      prefetch 0: -10.4 .. -11.3; prefetch 2: +0.9 .. +12.0 (slower than the two-kernel form on
                   all 4 tables; under the power cap the prefetch's extra L2 traffic costs clock)
==========  =====  ===================================================================================

So class A (0200, 0202, 1202, 2202) gets prefetch 2 and class B (0201) prefetch 0. Any other SKU, a
part number that is not ``699-2G558-...``, or one that cannot be read gets prefetch 0: the variant
measured faster than the two-kernel form on both classes. The choice is local to the GPU (attention is rank-local and
the bits do not depend on it), made once per device at install time, logged in the install line, and
never read from the environment.
"""

from __future__ import annotations

import dataclasses
import re
import threading
from typing import Any, Dict, Optional, Tuple

import torch

#: Board SKU -> (HBM class, prefetch distance in blocks).
BY_SKU: Dict[str, Tuple[str, int]] = {
    "0200": ("A", 2),
    "0202": ("A", 2),
    "1202": ("A", 2),
    "2202": ("A", 2),
    "0201": ("B", 0),
}
#: The prefetch of an unknown or unreadable board: the variant faster than the two-kernel form on both classes.
DEFAULT_PREFETCH = 0
#: VR board part numbers: 699-2G558-<SKU>-<revision>.
PART_NUMBER = re.compile(r"^699-2G558-(\d{4})-\S+$")


@dataclasses.dataclass(frozen=True)
class BoardChoice:
    """The board read on one GPU and the prefetch chosen for it."""

    part_number: Optional[str]
    sku: Optional[str]
    hbm_class: str  # "A", "B" or "unknown"
    prefetch: int
    source: str  # "nvml", or why the part number is unknown

    def describe(self) -> str:
        """The install line's words for this GPU's choice."""
        state = f"{self.prefetch} blocks ahead" if self.prefetch else "off"
        if self.sku is not None and self.hbm_class != "unknown":
            board = f"board {self.part_number} (SKU {self.sku}, class {self.hbm_class})"
        elif self.part_number is not None:
            board = f"board {self.part_number} (not a known VR SKU: the default)"
        else:
            board = f"board part number unknown ({self.source}: the default)"
        return f"L2 prefetch {state} [prefetch={self.prefetch}]: {board}"


def choose(part_number: Optional[str], source: str = "nvml") -> BoardChoice:
    """The prefetch of a board part number (``None``: unknown)."""
    text = part_number.strip() if isinstance(part_number, str) else None
    match = PART_NUMBER.match(text) if text else None
    if match is None:
        return BoardChoice(text or None, None, "unknown", DEFAULT_PREFETCH, source)
    sku = match.group(1)
    hbm_class, prefetch = BY_SKU.get(sku, ("unknown", DEFAULT_PREFETCH))
    return BoardChoice(text, sku, hbm_class, prefetch, source)


def _nvml_handle(nvml: Any, device: torch.device) -> Any:
    """This torch device's NVML handle: by UUID (independent of ``CUDA_VISIBLE_DEVICES``), else by PCI bus id."""
    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", "") or "")
    if uuid:
        name = uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"
        try:
            return nvml.nvmlDeviceGetHandleByUUID(name)
        except (TypeError, nvml.NVMLError):
            try:
                return nvml.nvmlDeviceGetHandleByUUID(name.encode())
            except (TypeError, nvml.NVMLError):
                pass
    bus = getattr(props, "pci_bus_id", None)
    dev = getattr(props, "pci_device_id", None)
    dom = getattr(props, "pci_domain_id", None)
    if bus is None or dev is None or dom is None:
        raise LookupError("no UUID match and no PCI location in the device properties")
    return nvml.nvmlDeviceGetHandleByPciBusId(f"{int(dom):08X}:{int(bus):02X}:{int(dev):02X}.0")


def read_part_number(device: torch.device) -> Tuple[Optional[str], str]:
    """``(board part number, "nvml")``, or ``(None, why not)``."""
    try:
        import pynvml as nvml
    except Exception as error:  # noqa: BLE001 - any import failure means "unknown"
        return None, f"pynvml not importable: {type(error).__name__}"
    try:
        try:
            nvml.nvmlDeviceGetCount()
        except nvml.NVMLError_Uninitialized:
            nvml.nvmlInit()
        value = nvml.nvmlDeviceGetBoardPartNumber(_nvml_handle(nvml, device))
    except Exception as error:  # noqa: BLE001 - NVML errors, lookup failures: "unknown"
        return None, f"NVML: {type(error).__name__}: {error}"
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return (str(value).strip() or None), "nvml"


_LOCK = threading.Lock()
_CHOICES: Dict[int, BoardChoice] = {}


def board_choice(device: Optional[torch.device] = None) -> BoardChoice:
    """This GPU's choice, read once per device index."""
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _LOCK:
        found = _CHOICES.get(index)
    if found is not None:
        return found
    part_number, source = read_part_number(torch.device("cuda", index))
    found = choose(part_number, source)
    with _LOCK:
        _CHOICES.setdefault(index, found)
        return _CHOICES[index]
