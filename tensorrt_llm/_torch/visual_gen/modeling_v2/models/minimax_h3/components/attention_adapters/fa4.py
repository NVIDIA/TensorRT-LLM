# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlashAttention 4 adapter for MiniMax-H3 backed by ``catalog/attention/flash_attention_4.py``."""

from __future__ import annotations

from collections.abc import Callable

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime


class H3FA4Attention(H3AdapterBase):
    """FlashAttention 4 adapter backed by ``flash_attention_4``."""

    accepted_inputs = frozenset({"key_padding_mask"})
    padded_config_description = "FA4"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "FA4"
            and getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.key_padding()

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
    ) -> H3FA4Attention:
        """Construct ``H3FA4Attention`` from a model config; resolves the 2-CTA request for its ``device``."""
        del layer_idx, module_name, runtime
        adapter = cls(num_heads=num_heads, head_dim=head_dim)
        device = torch.device(getattr(config, "device", None) or "cuda")
        if device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        adapter._two_cta_by_device[device] = cls._two_cta_on(device)
        return adapter

    def __init__(self, *, num_heads: int, head_dim: int) -> None:
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        # The 2-CTA request per input device, passed to every FA4 call of this layer. build() fills
        # in the configured GPU; an input on any other device resolves its own on first use.
        self._two_cta_by_device: dict[torch.device, bool] = {}

    def _two_cta(self, q: torch.Tensor) -> bool:
        two_cta = self._two_cta_by_device.get(q.device)
        if two_cta is None:
            two_cta = self._two_cta_by_device[q.device] = self._two_cta_on(q.device)
        return two_cta

    @staticmethod
    def _two_cta_on(device: torch.device | str) -> bool:
        """Whether H3 asks for FA4's 2-CTA forward on ``device``: an SM 107 GPU, where its shapes run faster.

        Says once whether FA4 can lift its 2-CTA default for these calls; FA4's CUDA 12 veto and
        shape rules still decide per call whether a kernel uses it.
        """
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return False
        if torch.cuda.get_device_capability(device) != (10, 7):
            return False
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        if flash_attention_4.two_cta_forward_available():
            logger.info_once(
                "MiniMax-H3 FA4 on SM 107 asks for the 2-CTA forward; FA4's CUDA 12 veto and "
                "shape rules still apply per call.",
                key="h3_fa4_2cta",
            )
        else:
            logger.warning_once(
                "MiniMax-H3 FA4 on SM 107 asks for the 2-CTA forward, but the installed FA4 "
                "or FA_DISABLE_2CTA=1 keeps it off.",
                key="h3_fa4_2cta",
            )
        return True

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        lengths = (
            key_padding_mask.sum(dim=1).to(torch.int32) if key_padding_mask is not None else None
        )
        dtype = q.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        output, _ = flash_attention_4(
            q, k, v, softmax_scale=self.scale, seqused_k=lengths, two_cta=self._two_cta(q)
        )
        return output.to(dtype)

    def forward_last_head_apart(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        between: Callable[[torch.Tensor], None],
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``forward`` with the last head attended apart, for a caller with work in between.

        The Ulysses peer-write wrapper returns the output of the first heads to the row owners
        while the last head attends. Takes BF16 or FP16 ``[1, S, heads, D]`` Q/K/V, which may
        be views of a receive buffer: they are read through head slices, never copied.

        Args:
            q: Queries ``[1, S, heads, D]`` with at least two heads.
            k: Keys, same shape.
            v: Values, same shape.
            between: Called once with the output of all heads but the last, right after that
                attention was queued.
            batch_size: Unused.
            seq_len: Unused.
            seq_len_kv: Unused.
            key_padding_mask: Bool ``[1, S]``, true for a key that holds a token.

        Returns:
            ``(last, tail)`` of ``flash_attention_4.last_head_apart``: the last head's output
            ``[1, S, 1, D]`` and, when FA4 computes the last query rows of all heads in a call
            of their own, those rows ``[1, T, heads, D]`` (``between`` and ``last`` then cover
            the first ``S - T`` rows).
        """
        del batch_size, seq_len, seq_len_kv
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        lengths = (
            key_padding_mask.sum(dim=1).to(torch.int32) if key_padding_mask is not None else None
        )
        return flash_attention_4.last_head_apart(
            q,
            k,
            v,
            softmax_scale=self.scale,
            between=between,
            seqused_k=lengths,
            two_cta=self._two_cta(q),
        )

    def last_head_apart_decline(self, q: torch.Tensor, k: torch.Tensor) -> str | None:
        """Why a call should keep ``forward`` over ``forward_last_head_apart``, or None.

        FA4 splits the keys of a short call over all heads, which the two head groups never
        do (other bits), and at most lengths the two head groups take one more FA4 round
        than the single call (the same bits, later); such a call keeps ``forward``. The
        rounds are those of FA4's one-CTA forward: with the 2-CTA forward enabled every call
        keeps ``forward``. From the shapes, the GPU model and that setting only, so ranks
        that share them answer alike.

        Args:
            q: Queries ``[1, S, heads, D]``.
            k: Keys, same shape.

        Returns:
            None when the last head can be attended apart, else the reason as a sentence part.
        """
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.last_head_apart_decline(q, k, two_cta=self._two_cta(q))
