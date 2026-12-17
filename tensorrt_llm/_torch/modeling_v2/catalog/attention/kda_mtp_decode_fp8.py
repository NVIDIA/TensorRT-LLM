# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL KDA multi-token speculative verify with fused MXFP8 output (`trtllm::kda_mtp_decode_fp8`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_ops  # noqa: F401 — registers trtllm::kda_mtp_decode_fp8

from .._op import Arch, Cell, OpWrapper
from ..quantization.mxfp8_quantize import mxfp8_quantize
from .kda_mtp_decode import kda_mtp_decode


class KdaMtpDecodeFp8(OpWrapper):
    """Fused KDA speculative verify emitting MXFP8 ``(e4m3 [T, H*128], R128c4 ue8m0 scales)``.

    Identical recurrence, state commit, and gated RMSNorm epilogue to :data:`kda_mtp_decode`,
    plus in-kernel 1x32 MXFP8 quantization into R128c4 swizzled scales.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="B=1 num_spec=3 bf16 pool, 16 heads",
            spec=dict(batch=1, heads=16, num_spec=3, pending=(2,), state_dtype=torch.bfloat16),
        ),
        Cell(
            why="B=8 num_spec=3 fp32 pool, 16 heads",
            spec=dict(
                batch=8,
                heads=16,
                num_spec=3,
                pending=(0, 1, 2, 3, 3, 2, 1, 0),
                state_dtype=torch.float32,
            ),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.kda_mtp_decode_fp8`` with ``packed_token_layout=True``.
    Returns ``(e4m3_out, sf_r128c4)`` ready for ``mxfp8_mxfp8_gemm_autotuned`` or
    ``mxfp8_swapab_gemm`` without an intermediate BF16 store or quantization launch.
    """

    def __call__(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.kda_mtp_decode_fp8(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            k_cache=k_cache,
            g_cache=g_cache,
            v_cache=v_cache,
            beta_cache=beta_cache,
            ssm_state_indices=ssm_state_indices,
            cu_seqlens=None,
            num_spec=num_spec,
            num_accepted_tokens=num_accepted_tokens,
            lower_bound=lower_bound,
            scale=scale,
            zero_accepted_hint=False,
            regular_metadata_hint=False,
            packed_token_layout=True,
            onorm_g=onorm_g,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
            replay_state_indices=replay_state_indices,
        )

    def reference(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, ...]:
        bf16_out, *states = kda_mtp_decode.reference(
            x_q,
            x_k,
            x_v,
            w_q,
            w_k,
            w_v,
            cs_q,
            cs_k,
            cs_v,
            g,
            beta,
            A_log,
            dt_bias,
            recurrent_state,
            k_cache,
            g_cache,
            v_cache,
            beta_cache,
            ssm_state_indices,
            num_accepted_tokens,
            num_spec,
            lower_bound,
            scale,
            onorm_g,
            onorm_weight,
            onorm_eps,
            replay_state_indices,
        )
        t = bf16_out.shape[1]
        q_out, sf_out = mxfp8_quantize.reference(bf16_out.reshape(t, -1), True)
        return (q_out, sf_out, *states)

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: Optional[torch.Tensor] = None,
    ) -> None:
        kda_mtp_decode.is_valid(
            x_q,
            x_k,
            x_v,
            w_q,
            w_k,
            w_v,
            cs_q,
            cs_k,
            cs_v,
            g,
            beta,
            A_log,
            dt_bias,
            recurrent_state,
            k_cache,
            g_cache,
            v_cache,
            beta_cache,
            ssm_state_indices,
            num_accepted_tokens,
            num_spec,
            lower_bound,
            scale,
            onorm_g,
            onorm_weight,
            onorm_eps,
            replay_state_indices,
        )


kda_mtp_decode_fp8 = KdaMtpDecodeFp8()
