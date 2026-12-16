# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPUs the Nemotron Shortcut targets serve."""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch

SM_100 = (10, 0)
SM_103 = (10, 3)
SM_107 = (10, 7)

#: Compute capabilities routing and the targets admit.
SERVED = frozenset({SM_100, SM_103, SM_107})
#: `ARCHS` of the family's op entries.
SERVED_ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
#: Integer SM versions (`major * 10 + minor`) served by the family.
SERVED_SMS = tuple(major * 10 + minor for major, minor in sorted(SERVED))
#: Integer SM versions that can serve the BF16 checkpoint on four GPUs (with >= 256 GiB each).
BF16_FOUR_RANK_SMS = (103, 107)
#: Minimum per-GPU memory (GiB) for full SM103 layouts (BF16 on 4 GPUs, MXFP8 on 2+, NVFP4 on 1+).
#: B200/GB200 and 165 GiB VR200 samples sit below; GB300 and 288 GB VR200 sit above.
MIN_FULL_LAYOUT_GIB = 256


def served(capability: tuple[int, int]) -> bool:
    """Whether `capability` (a `torch.cuda.get_device_capability` pair) is a GPU the family
    serves."""
    return tuple(capability) in SERVED


def served_names() -> str:
    """The served GPUs formatted for error and skip messages."""
    names = [f"SM{major * 10 + minor}" for major, minor in sorted(SERVED)]
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} or {names[-1]}"
