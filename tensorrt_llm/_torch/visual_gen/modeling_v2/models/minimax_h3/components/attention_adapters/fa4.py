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
from ...ops.dit_attn_cute import MIN_DISPATCH_SEQ_LEN, H3DitAttnCuteCache, h3_dit_attn_cute
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime


class H3FA4Attention(H3AdapterBase):
    """FlashAttention 4 adapter backed by ``flash_attention_4`` and ``h3_dit_attn_cute``."""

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
        del layer_idx, module_name
        adapter = cls(num_heads=num_heads, head_dim=head_dim, runtime=runtime)
        device = torch.device(getattr(config, "device", None) or "cuda")
        if device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        adapter._resolve_device(device)
        return adapter

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        # Per-device kernel eligibility resolved at build() and cached on first use for other devices.
        self._two_cta_by_device: dict[torch.device, bool] = {}
        self._cute_available_by_device: dict[torch.device, bool] = {}
        self.runtime = runtime

    def _resolve_device(self, device: torch.device) -> None:
        if device.type != "cuda" or not torch.cuda.is_available():
            self._two_cta_by_device[device] = False
            self._cute_available_by_device[device] = False
            return
        capability = torch.cuda.get_device_capability(device)
        self._two_cta_by_device[device] = self._two_cta_for_capability(capability)
        self._cute_available_by_device[device] = h3_dit_attn_cute.available(
            device, capability=capability
        )

    def _cute_available(self, device: torch.device) -> bool:
        available = self._cute_available_by_device.get(device)
        if available is None:
            self._resolve_device(device)
            available = self._cute_available_by_device[device]
        return available

    def _get_cute_cache(self) -> H3DitAttnCuteCache | None:
        if self.runtime is None:
            return None
        return self.runtime.get_resource(H3DitAttnCuteCache)

    def _resolve_cute_keys(
        self,
        k: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        cache: H3DitAttnCuteCache | None,
    ) -> int | None:
        if key_padding_mask is None:
            return k.shape[1]
        if key_padding_mask.device != k.device:
            return None
        if cache is not None:
            keys = cache.resolve_prefix_keys(key_padding_mask, k.shape[1])
        else:
            if (
                key_padding_mask.ndim != 2
                or key_padding_mask.shape != (1, k.shape[1])
                or key_padding_mask.dtype != torch.bool
            ):
                return None
            count = int(key_padding_mask.sum().item())
            keys = (
                count if (count >= 1 and bool(key_padding_mask[0, :count].all().item())) else None
            )
        if keys is None or keys < MIN_DISPATCH_SEQ_LEN:
            return None
        return keys

    @torch.compiler.disable
    def _run_cute_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not h3_dit_attn_cute.can_use(q, k, v, softmax_scale=self.scale, check_available=False):
            return None
        cache = self._get_cute_cache()
        keys = self._resolve_cute_keys(k, key_padding_mask, cache)
        if keys is None:
            return None
        k_real = k[:, :keys] if keys < k.shape[1] else k
        v_real = v[:, :keys] if keys < v.shape[1] else v
        main_rows = h3_dit_attn_cute.tail_split_rows(q, k_real, v_real)
        out = q.new_empty(q.shape)
        if main_rows:
            from .....catalog.attention.flash_attention_4 import flash_attention_4

            h3_dit_attn_cute(
                q[:, :main_rows],
                k_real,
                v_real,
                out=out[:, :main_rows],
                workspace_cache=cache,
            )
            tail_lengths = (
                cache.get_tail_lengths(q.device, keys)
                if cache is not None
                else torch.tensor([keys], dtype=torch.int32, device=q.device)
            )
            flash_attention_4.split_key_forward(
                q[:, main_rows:],
                k,
                v,
                softmax_scale=self.scale,
                seqused_k=tail_lengths,
                out=out[:, main_rows:],
                two_cta=self._two_cta(q),
            )
            return out
        return h3_dit_attn_cute(q, k_real, v_real, out=out, workspace_cache=cache)

    @torch.compiler.disable
    def _run_cute_last_head_apart(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        between: Callable[[torch.Tensor], None],
        key_padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if (
            q.ndim != 4
            or q.shape[2] < 2
            or not h3_dit_attn_cute.can_use(
                q, k, v, softmax_scale=self.scale, check_available=False
            )
        ):
            return None
        cache = self._get_cute_cache()
        keys = self._resolve_cute_keys(k, key_padding_mask, cache)
        if keys is None:
            return None
        rows = q.shape[1]
        heads = q.shape[2]
        first = heads - 1
        k_real = k[:, :keys] if keys < k.shape[1] else k
        v_real = v[:, :keys] if keys < v.shape[1] else v
        main_rows = h3_dit_attn_cute.tail_split_rows(q, k_real, v_real)
        q_rows = main_rows or rows
        first_out = q.new_empty(1, q_rows, first, q.shape[3])
        h3_dit_attn_cute(
            q[:, :q_rows, :first],
            k_real[:, :, :first],
            v_real[:, :, :first],
            out=first_out,
            workspace_cache=cache,
        )
        between(first_out)
        last = q.new_empty(1, rows, 1, q.shape[3])
        h3_dit_attn_cute(
            q[:, :q_rows, first:],
            k_real[:, :, first:],
            v_real[:, :, first:],
            out=last[:, :q_rows],
            workspace_cache=cache,
        )
        if main_rows == 0:
            return last, None
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        tail_lengths = (
            cache.get_tail_lengths(q.device, keys)
            if cache is not None
            else torch.tensor([keys], dtype=torch.int32, device=q.device)
        )
        tail = flash_attention_4.split_key_forward(
            q[:, main_rows:],
            k,
            v,
            softmax_scale=self.scale,
            seqused_k=tail_lengths,
            two_cta=self._two_cta(q),
        )
        return last, tail

    def _two_cta(self, q: torch.Tensor) -> bool:
        two_cta = self._two_cta_by_device.get(q.device)
        if two_cta is None:
            self._resolve_device(q.device)
            two_cta = self._two_cta_by_device[q.device]
        return two_cta

    @staticmethod
    def _two_cta_for_capability(capability: tuple[int, int]) -> bool:
        if capability != (10, 7):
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

    @classmethod
    def _two_cta_on(cls, device: torch.device | str) -> bool:
        """Whether H3 asks for FA4's 2-CTA forward on ``device``: an SM 107 GPU, where its shapes run faster.

        Says once whether FA4 can lift its 2-CTA default for these calls; FA4's CUDA 12 veto and
        shape rules still decide per call whether a kernel uses it.
        """
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return False
        return cls._two_cta_for_capability(torch.cuda.get_device_capability(device))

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
        dtype = q.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        if isinstance(q, torch.Tensor) and q.is_cuda and q.dtype == torch.bfloat16:
            if self._cute_available(q.device):
                cute_out = self._run_cute_forward(q, k, v, key_padding_mask)
                if cute_out is not None:
                    return cute_out.to(dtype)
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        lengths = (
            key_padding_mask.sum(dim=1).to(torch.int32) if key_padding_mask is not None else None
        )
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
            ``(last, tail)``: the last head's output ``[1, S, 1, D]`` and, when the trailing
            query rows of all heads run in a split-key tail call, those rows ``[1, T, heads, D]``
            (``between`` and ``last`` then cover the first ``S - T`` rows).
        """
        del batch_size, seq_len, seq_len_kv
        if isinstance(q, torch.Tensor) and q.is_cuda and q.dtype == torch.bfloat16:
            if self._cute_available(q.device):
                cute_result = self._run_cute_last_head_apart(
                    q, k, v, between=between, key_padding_mask=key_padding_mask
                )
                if cute_result is not None:
                    return cute_result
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

        On SM100/SM103 calls handled by ``h3_dit_attn_cute``, checks whether splitting the last
        head adds a 2-CTA scheduling round. For all other calls, delegates to FA4's one-CTA
        decline check. From the shapes, the GPU model and the 2-CTA setting only, so ranks that
        share them answer alike.

        Args:
            q: Queries ``[1, S, heads, D]``.
            k: Keys, same shape.

        Returns:
            None when the last head can be attended apart, else the reason as a sentence part.
        """
        if (
            isinstance(q, torch.Tensor)
            and q.is_cuda
            and self._cute_available(q.device)
            and h3_dit_attn_cute.can_use(q, k, k, softmax_scale=self.scale, check_available=False)
        ):
            if q.shape[2] < 2:
                return "a call with fewer than two heads has no last head to attend apart"
            rows = h3_dit_attn_cute.tail_split_rows(q, k, k) or q.shape[1]
            num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            if h3_dit_attn_cute.apart_adds_a_round(q.shape[2], rows, num_sms):
                return (
                    "at this length the last head attended apart would take one more 2-CTA round "
                    "than the call over all heads"
                )
            return None
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.last_head_apart_decline(q, k, two_cta=self._two_cta(q))
