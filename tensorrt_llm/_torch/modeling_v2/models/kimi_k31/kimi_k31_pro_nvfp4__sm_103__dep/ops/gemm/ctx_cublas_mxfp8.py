# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuBLASLt block-scaled MXFP8 GEMMs for large-M rows of the Kimi K3.1 SM103 DEP NVFP4 target.

Runs the target's large-M MXFP8 GEMMs (KDA ``[q | k | v | g]``, ``o_proj``, and ``[f_a | b]``
fallback; MXFP8 shared experts' ``gate_up`` and ``down``) on ``torch._scaled_mm`` over the same
E4M3 operands and flat UE8M0 R128c4 scales consumed by the CUTLASS and FlashInfer MXFP8 backends.
Both accumulate in FP32 and round once to BF16 using the family's activation quantizers
(``mxfp8_quantize_activation`` and ``situ_and_mul_mxfp8``).

Controlled by:
* ``TRTLLM_K31_NV_CTX_CUBLAS_MXFP8`` (default enabled ``1`` on SM103; set ``0`` to opt out to the
  family path).
* ``TRTLLM_K31_NV_CTX_CUBLAS_MXFP8_MIN_ROWS`` (default 2048, must exceed ``MXFP8_LOWM_MAX_M``):
  first row count routed to cuBLASLt; fewer rows and non-SM103 GPUs keep the family path.
"""

from __future__ import annotations

import functools
import os

import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.situ_and_mul_mxfp8 import (
    prepare_bf16_situ_table,
    situ_and_mul_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_prefill_share import (
    disagg_role,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
    MXFP8_LOWM_MAX_M,
    K31Mxfp8SituMLP,
    mxfp8_lowm_enabled,
    mxfp8_project,
    mxfp8_quantize_activation,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

#: Opt-out switch (default on) and row-threshold override (default 2048) for cuBLASLt block-scaled
#: MXFP8 GEMMs on large-M prefill rows. Read once per process; set to 0 to fall back to the
#: default MXFP8 GEMM path for bisection.
ENV_NV_CTX_CUBLAS_MXFP8 = "TRTLLM_K31_NV_CTX_CUBLAS_MXFP8"
ENV_NV_CTX_CUBLAS_MXFP8_MIN_ROWS = "TRTLLM_K31_NV_CTX_CUBLAS_MXFP8_MIN_ROWS"
DEFAULT_MIN_ROWS = 2048
_used = False


@functools.cache
def ctx_cublas_min_rows() -> int:
    """Row threshold from which cuBLASLt MXFP8 GEMMs run; 0 when disabled. Read once per process."""
    raw_flag = os.environ.get(ENV_NV_CTX_CUBLAS_MXFP8)
    flag = "1" if raw_flag is None else raw_flag.strip().lower()
    if flag in ("0", "false", "no", "off"):
        return 0
    if flag not in ("", "1", "true", "yes", "on"):
        return 0
    raw = os.environ.get(ENV_NV_CTX_CUBLAS_MXFP8_MIN_ROWS, "").strip()
    rows = int(raw) if raw else DEFAULT_MIN_ROWS
    if rows <= MXFP8_LOWM_MAX_M:
        raise ValueError(
            f"{ENV_NV_CTX_CUBLAS_MXFP8_MIN_ROWS}={rows}: must exceed the native low/mid-M range "
            f"({MXFP8_LOWM_MAX_M} rows)"
        )
    if get_sm_version() != 103 or not hasattr(torch, "float8_e8m0fnu"):
        if raw_flag is not None and flag in ("1", "true", "yes", "on"):
            logger.warning(
                f"{ENV_NV_CTX_CUBLAS_MXFP8}=1 ignored: needs SM103 and torch.float8_e8m0fnu"
            )
        return 0
    logger.info(
        f"Kimi K3.1 NVFP4 DEP: MXFP8 GEMMs from {rows} rows run cuBLASLt block-scaled MXFP8 "
        f"({ENV_NV_CTX_CUBLAS_MXFP8}={'1' if raw_flag is None else raw_flag.strip()})"
    )
    return rows


def ctx_cublas_rows(num_rows: int) -> bool:
    """Return True when ``num_rows`` rows use the cuBLASLt block-scaled MXFP8 GEMM."""
    min_rows = ctx_cublas_min_rows()
    return 0 < min_rows <= num_rows and not torch.compiler.is_compiling()


def cublas_mxfp8_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``act @ weight.T`` on cuBLASLt block-scaled MXFP8: E4M3 ``[M, K]`` x E4M3 ``[N, K]`` with
    flat UE8M0 R128c4 scales, FP32 accumulation, and BF16 ``[M, N]`` output."""
    global _used
    if not _used:
        _used = True
        logger.info(
            f"Kimi K3.1 NVFP4 DEP: first cuBLAS MXFP8 GEMM M={act.shape[0]} N={weight.shape[0]} "
            f"K={act.shape[1]}"
        )
    from ....kernels.gemm.mxfp8_lowm_gemm import unpack_mxfp8_weight_panels

    w_row = unpack_mxfp8_weight_panels(weight)
    return torch._scaled_mm(
        act,
        w_row.t(),
        act_scale.view(torch.float8_e8m0fnu),
        weight_scale.view(torch.float8_e8m0fnu),
        out_dtype=torch.bfloat16,
        out=out,
    )


def nv_mxfp8_project(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``mxfp8_project`` with large-M rows routed to cuBLASLt block-scaled MXFP8."""
    rows = x.reshape(-1, x.shape[-1])
    if not ctx_cublas_rows(rows.shape[0]):
        return mxfp8_project(x, weight, scale)
    act, act_scale = mxfp8_quantize_activation(rows.contiguous())
    return cublas_mxfp8_gemm(act, act_scale, weight, scale).reshape(*x.shape[:-1], weight.shape[0])


def prewarm_qkvg_row_families(
    weight: torch.Tensor, weight_scale: torch.Tensor, max_rows: int
) -> None:
    """Load the activation quantizer and cuBLASLt QKVG kernels selected by PP4 context widths."""
    if ctx_cublas_min_rows() != 2048 or max_rows < 2048:
        return
    rows = tuple(m for m in (2048, 2049, 2561) if m <= max_rows)
    hidden = torch.zeros((rows[-1], weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
    for m in rows:
        nv_mxfp8_project(hidden[:m], weight, weight_scale)


class K31Nvfp4Mxfp8SituMLP(K31Mxfp8SituMLP):
    """MXFP8 shared experts that route large-M ``gate_up`` and fused prequantized ``down`` to
    cuBLASLt block-scaled MXFP8 while delegating all other paths to :class:`K31Mxfp8SituMLP`."""

    _mxfp8_lowm: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_MXFP8_LOWM=0 to disable.
        self._mxfp8_lowm = mxfp8_lowm_enabled()
        self._situ_table: torch.Tensor | None = None

    def finalize_weights(self) -> None:
        super().finalize_weights()
        device = self.down_proj.weight.device
        self._situ_table = None
        if (
            device.type == "cuda"
            and self.down_proj.in_features == 6144
            and (self.beta, self.linear_beta) == (4.0, 25.0)
            and disagg_role() == "context"
            and self._mxfp8_lowm
            and ctx_cublas_min_rows()
        ):
            self._situ_table = prepare_bf16_situ_table(device, self.beta, self.linear_beta)

    def accepts_context_mx(self, rows: torch.Tensor) -> bool:
        return (
            ctx_cublas_rows(rows.shape[0])
            and rows.is_cuda
            and self._mxfp8_lowm
            and self.down_proj.all_reduce is None
            and self._down_weight_padded is None
            and self.down_proj.in_features % 128 == 0
        )

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        if not self.accepts_context_mx(rows):
            return super().forward(x, reduce=reduce)
        assert (
            self.gate_up_proj.swizzled_scale is not None
            and self.down_proj.swizzled_scale is not None
        ), "MXFP8 shared MLP used before finalize_weights"
        gate_up = nv_mxfp8_project(rows, self.gate_up_proj.weight, self.gate_up_proj.swizzled_scale)
        return self._project_down(gate_up).reshape(*x.shape[:-1], self.down_proj.out_features)

    def forward_prequantized(
        self, codes: torch.Tensor, scales: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Consume the post-attention mix's E4M3 rows and R128c4 scales on the shared stream."""
        gate_up = cublas_mxfp8_gemm(
            codes, scales, self.gate_up_proj.weight, self.gate_up_proj.swizzled_scale
        )
        return self._project_down(gate_up, out=out)

    def _project_down(
        self, gate_up: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        table = self._situ_table
        if gate_up.shape[0] < 4096 or (table is not None and table.device != gate_up.device):
            table = None
        xq, xs = situ_and_mul_mxfp8(gate_up, self.beta, self.linear_beta, table=table)
        return cublas_mxfp8_gemm(
            xq, xs, self.down_proj.weight, self.down_proj.swizzled_scale, out=out
        )


__all__ = [
    "DEFAULT_MIN_ROWS",
    "ENV_NV_CTX_CUBLAS_MXFP8",
    "ENV_NV_CTX_CUBLAS_MXFP8_MIN_ROWS",
    "K31Nvfp4Mxfp8SituMLP",
    "ctx_cublas_min_rows",
    "ctx_cublas_rows",
    "cublas_mxfp8_gemm",
    "nv_mxfp8_project",
]
