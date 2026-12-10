# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Architecture and kernel requirements for the BF16 Ultra DEP32 ModelCore."""

import os

from ...._router_index import NoTarget

LOWM_MAX_ROWS_ENV = "TRTLLM_NEMOTRON_ULTRA_DEP32_LOWM_MAX_ROWS"
SPLITK_MAX_ROWS_ENV = "TRTLLM_NEMOTRON_ULTRA_DEP32_SPLITK_MAX_ROWS"
FI_SSU_MIN_ROWS_ENV = "TRTLLM_NEMOTRON_ULTRA_DEP32_FI_SSU_MIN_ROWS"


def check_deployment(
    capability: tuple[int, int], moe_backend: str, tokens_per_block: int, *, paged_context: bool
) -> None:
    if capability not in ((10, 0), (10, 3), (10, 7)):
        raise NoTarget(
            f"compute capability {capability}; BF16 DEP32 supports SM100, SM103 and SM107"
        )
    # Native KV-cache V2 index conversion uses shifts and masks for page addressing.
    if tokens_per_block <= 0 or tokens_per_block & (tokens_per_block - 1):
        raise NoTarget(f"tokens_per_block={tokens_per_block} must be a positive power of two")
    # The dense BF16 head-dim-128 context cubins for SM103/SM107 use P32.
    # TRTLLM-Gen shouldUseNvrtc also generates P128 contexts on SM107. Without
    # chunked prefill or prefix reuse the context phase reads packed QKV instead.
    if paged_context and capability != (10, 0):
        page_sizes = (32, 128) if capability == (10, 7) else (32,)
        if tokens_per_block not in page_sizes:
            raise NoTarget(
                f"tokens_per_block={tokens_per_block} has no native BF16 DEP32 paged-context "
                f"attention kernel on SM{capability[0]}{capability[1]}; supported page sizes: "
                + ", ".join(str(size) for size in page_sizes)
            )
    if capability == (10, 7) and moe_backend == "MEGAMOE_CUTEDSL":
        raise NoTarget(
            "BF16 MEGAMOE_CUTEDSL supports SM100 and SM103; the Rubin MegaMoE kernel "
            "requires block-scaled weights. Use CUTLASS or TRTLLM for BF16 DEP32 on SM107."
        )
    if capability != (10, 0):
        # These are optional GB200 decode kernels. cuBLAS and the Triton selective state
        # update cover the same projections and recurrent state on the other architectures.
        for name in (LOWM_MAX_ROWS_ENV, SPLITK_MAX_ROWS_ENV, FI_SSU_MIN_ROWS_ENV):
            if os.environ.get(name, "").strip() not in ("", "0"):
                raise NoTarget(
                    f"{name} selects a decode kernel enabled only on SM100; unset {name} "
                    f"for BF16 DEP32 on SM{capability[0]}{capability[1]}"
                )
