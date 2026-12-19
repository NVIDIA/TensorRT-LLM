# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL SOL sparse attention adapter backed by ``catalog/attention/sol_attention.py``."""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import AttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime
from .skip_softmax_threshold import normalize_sol_params


@torch.compiler.disable
def _run_sol(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float,
    thresh_type: str,
    dense_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    from .....catalog.attention.sol_attention import sol_attention, sol_attention_ineligible_reason

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    reason = sol_attention_ineligible_reason(q, k, v)
    if reason is not None:
        if os.environ.get("TRTLLM_SOL_ATTN_STRICT") == "1":
            raise RuntimeError(f"[sol-attn] cannot run the CuTe kernel: {reason}")
        logger.warning_once(
            f"[sol-attn] falling back to dense attention: {reason}. Set "
            "TRTLLM_SOL_ATTN_STRICT=1 to raise instead.",
            key=("sol_attn_ineligible", reason),
        )
        return dense_fn(q, k, v)

    return sol_attention(
        q, k, v, tau=tau, thresh_type=thresh_type, sm_scale=1.0 / math.sqrt(q.shape[-1])
    )


def _sdpa_bshd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


class H3SolSdpaDenseAttention(H3AdapterBase):
    """SOL's scheduled dense steps where the dense CuTe FMHA kernel cannot run (SM120).

    Torch SDPA in ``H3SolAttention``'s ``[B, S, H, D]`` layout, so both children of
    the schedule agree on layout. It claims no config: ``create_h3_attention``
    builds it only as the dense child of a CUTEDSL SOL schedule.
    """

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        return _sdpa_bshd(q, k, v)


class H3SolAttention(H3AdapterBase):
    """CuTe DSL SOL sparse attention leaf adapter backed by ``sol_attention``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "CUTEDSL"
            and isinstance(
                getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
            )
            and getattr(attention_config, "quant_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.sol_attention import sol_attention

        return sol_attention.key_padding()

    @staticmethod
    def cute_dense_supported() -> bool:
        """Whether the dense CuTe FMHA kernel can run SOL's scheduled dense steps here.

        True on SM100/SM103. False elsewhere, SM120 included, where the CUTEDSL
        dense adapter would reject the device; ``create_h3_attention`` then uses
        ``H3SolSdpaDenseAttention`` for those steps.
        """
        from .....catalog.attention.cute_fmha import is_cute_fmha_supported

        return is_cute_fmha_supported()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
        runtime: H3AttentionRuntime | None = None,
    ) -> H3SolAttention:
        """Construct ``H3SolAttention`` from a model config."""
        del layer_idx, module_name, runtime
        sparse = config.attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        return cls(
            normalize_sol_params(sparse),
            num_heads=num_heads,
            head_dim=head_dim,
        )

    def __init__(
        self,
        sparse_params: SolAttentionConfig,
        *,
        num_heads: int,
        head_dim: int,
    ) -> None:
        """Initialize CuTe DSL SOL sparse attention with runtime ineligibility fallback."""
        from .....catalog.attention.cute_fmha import is_cute_fmha_supported

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.sol = _run_sol
        self.sol_params = sparse_params
        self.cute_dense_available = is_cute_fmha_supported()

    def _ineligible_dense_fallback(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        if self.cute_dense_available and q.is_cuda:
            from .....catalog.attention.cute_fmha import cute_fmha

            dtype = q.dtype
            if dtype not in (torch.float16, torch.bfloat16):
                q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
            out, _ = cute_fmha(q, k, v, sm_scale=self.scale)
            return out.to(dtype)
        return _sdpa_bshd(q, k, v)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        return self.sol(
            q,
            k,
            v,
            tau=self.sol_params.tau,
            thresh_type=self.sol_params.thresh_type,
            dense_fn=self._ineligible_dense_fallback,
        )
