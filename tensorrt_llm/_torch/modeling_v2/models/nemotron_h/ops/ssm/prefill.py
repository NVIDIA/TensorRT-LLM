# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select between the two certified FP32-state prefill scans."""

import torch

from tensorrt_llm.logger import logger

from ._cake_ssd_fp32_adapter import CHUNK_SIZE, MAX_TOKENS
from .cake_ssd_fp32 import CakeSsdRunners, cake_ssd_fp32
from .mamba_chunk_scan_combined import mamba_chunk_scan_combined


def prefill_scan(
    x,
    dt,
    a,
    b,
    c,
    d,
    dt_bias,
    initial,
    offsets,
    out,
    metadata,
    *,
    cake_d: torch.Tensor | None,
    runners: CakeSsdRunners,
) -> torch.Tensor:
    # A BF16 D vector is supplied only for an enabled and exactly representable
    # layer. The Triton path always uses the checkpoint's original FP32 vector.
    if cake_d is not None and 0 < x.shape[1] <= MAX_TOKENS and metadata.chunk_size == CHUNK_SIZE:
        _, final = cake_ssd_fp32(
            x, dt, a, b, c, cake_d, dt_bias, initial, offsets, out, runners=runners
        )
        logger.info_once("Ultra ADP4 Cake SSD prefill", key="ultra_cake_ssd_prefill_executed")
        return final
    return mamba_chunk_scan_combined(
        x,
        dt,
        a,
        b,
        c,
        metadata.chunk_size,
        d,
        None,
        dt_bias,
        initial,
        metadata.seq_idx,
        metadata.chunk_indices,
        metadata.chunk_offsets,
        offsets,
        True,
        (0.0, float("inf")),
        out,
        False,
        True,
        torch.float32,
    )
