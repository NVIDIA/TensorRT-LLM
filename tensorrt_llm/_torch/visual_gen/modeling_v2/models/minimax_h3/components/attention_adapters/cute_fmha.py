# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL FMHA adapter for MiniMax-H3 backed by ``cute_fmha`` and ``h3_dit_attn_cute``."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig

from .....catalog.attention import KeyPadding
from .....catalog.attention.flash_attention_4 import flash_attention_4
from ...ops.dit_attn_cute import H3DitAttnCuteCache, h3_dit_attn_cute
from .base import H3AdapterBase, H3PaddingDelivery
from .runtime import H3AttentionRuntime
from .skip_softmax_threshold import (
    H3SkipSoftmax,
    resolve_skip_softmax_params,
    resolve_skip_softmax_threshold_scale_factor,
)


def run_cute_fmha(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    recipe: QuantAttentionConfig | None = None,
    threshold: float | None = None,
) -> torch.Tensor:
    """Run ``cute_fmha`` on ``[B, S, H, D]`` tensors and restore the input dtype.

    Args:
        q, k, v: Query, key, and value tensors of shape ``[B, S, H, D]``; inputs outside
            ``float16``/``bfloat16`` are cast to ``bfloat16`` for the kernel call.
        scale: Softmax scale factor passed as ``sm_scale``.
        recipe: Optional quantization configuration supplying ``qk_dtype`` and
            ``v_scale_granularity``.
        threshold: Optional skip-softmax threshold scale factor.

    Returns:
        Attention output tensor with the same shape and dtype as ``q``.
    """
    from .....catalog.attention.cute_fmha import cute_fmha

    dtype = q.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    out, _ = cute_fmha(
        q,
        k,
        v,
        sm_scale=scale,
        qk_dtype=recipe.qk_dtype if recipe else None,
        v_scale_granularity=recipe.v_scale_granularity if recipe else None,
        skip_softmax_threshold_scale_factor=threshold,
    )
    return out.to(dtype)


def _sdpa_prefix_output(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        scale=scale,
    ).transpose(1, 2)


def _validate_valid_seq_len(valid_seq_len: object, max_keys: int) -> int:
    if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= max_keys:
        raise ValueError(
            "CUTEDSL valid_seq_len must be a host integer between 0 and the key sequence length."
        )
    return valid_seq_len


def _log_dit_attn_active() -> None:
    logger.info_once(
        "MiniMax-H3 CUTEDSL attention dispatches eligible dense BF16 calls to h3_dit_attn_cute.",
        key=("h3_cute_dit_attn", "active"),
    )


@torch.compiler.disable
def _log_dit_attn_fallback(reason: str) -> None:
    logger.info_once(
        f"MiniMax-H3 CUTEDSL attention falls back from h3_dit_attn_cute: {reason}.",
        key=("h3_cute_dit_attn", "fallback", reason),
    )


class H3CuteFMHAAttention(H3AdapterBase):
    """CuTe DSL dense, quantized, and skip-softmax FMHA adapter for MiniMax-H3.

    Unquantized dense calls use ``h3_dit_attn_cute`` for eligible SM100/SM103 BF16 sequences
    and support trailing key padding via host ``valid_seq_len`` prefixes. Quantized and
    skip-softmax calls use catalog ``cute_fmha`` on unpadded sequences.
    """

    accepted_inputs = frozenset({"timestep", "valid_seq_len"})
    padded_config_description = "unquantized dense CUTEDSL"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "CUTEDSL":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        if sparse is not None and not isinstance(sparse, SkipSoftmaxAttentionConfig):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return recipe is None or isinstance(recipe, QuantAttentionConfig)

    @staticmethod
    def _is_dense_config(attention_config: AttentionConfig) -> bool:
        return (
            getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @classmethod
    def key_padding(cls, attention_config: AttentionConfig) -> KeyPadding:
        if cls._is_dense_config(attention_config):
            return KeyPadding.PREFIX
        from .....catalog.attention.cute_fmha import cute_fmha

        return cute_fmha.key_padding()

    @classmethod
    def padding_delivery(cls, attention_config: AttentionConfig) -> H3PaddingDelivery:
        if cls.key_padding(attention_config) is KeyPadding.NONE:
            return H3PaddingDelivery.NONE
        return H3PaddingDelivery.HOST_PREFIX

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
    ) -> H3CuteFMHAAttention:
        """Construct ``H3CuteFMHAAttention`` from a model config."""
        del layer_idx
        recipe = config.attention.quant_attention_config
        assert recipe is None or isinstance(recipe, QuantAttentionConfig)
        adapter = cls(
            recipe,
            num_heads=num_heads,
            head_dim=head_dim,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
            runtime=runtime,
        )
        if adapter.is_dense and torch.cuda.is_available():
            if not adapter._dit_attn_available(torch.device("cuda", torch.cuda.current_device())):
                _log_dit_attn_fallback("h3_dit_attn_cute is unavailable on this device")
        return adapter

    def __init__(
        self,
        recipe: QuantAttentionConfig | None,
        *,
        num_heads: int,
        head_dim: int,
        sparse_params: H3SkipSoftmax | None = None,
        runtime: H3AttentionRuntime | None = None,
    ) -> None:
        """Initialize CuTe DSL FMHA with optional quantization, skip-softmax, and runtime cache."""
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = recipe
        self.sparse_params = sparse_params
        self.runtime = runtime
        self._local_dit_cache: H3DitAttnCuteCache | None = None
        self._dit_attn_available_by_device: dict[torch.device, bool] = {}
        inputs: set[str] = set()
        if self.is_dense:
            inputs.add("valid_seq_len")
        if sparse_params is not None:
            inputs.add("timestep")
        self.accepted_inputs = frozenset(inputs)

    @property
    def is_dense(self) -> bool:
        """Whether this adapter runs unquantized dense attention without skip-softmax."""
        return self.recipe is None and self.sparse_params is None

    def _dit_attn_available(self, device: torch.device) -> bool:
        if not self.is_dense or device.type != "cuda":
            return False
        available = self._dit_attn_available_by_device.get(device)
        if available is None:
            available = h3_dit_attn_cute.available(device)
            self._dit_attn_available_by_device[device] = available
        return available

    def _dit_cache(self) -> H3DitAttnCuteCache:
        if self.runtime is not None:
            return self.runtime.get_resource(H3DitAttnCuteCache)
        if self._local_dit_cache is None:
            self._local_dit_cache = H3DitAttnCuteCache()
        return self._local_dit_cache

    @staticmethod
    def _tail_split_rows(q: torch.Tensor, k_real: torch.Tensor, v_real: torch.Tensor) -> int:
        if not flash_attention_4.split_key_available():
            return 0
        return h3_dit_attn_cute.tail_split_rows(q, k_real, v_real)

    @torch.compiler.disable
    def _run_dit_attn_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_real: torch.Tensor,
        v_real: torch.Tensor,
        keys: int,
    ) -> torch.Tensor:
        _log_dit_attn_active()
        cache = self._dit_cache()
        main_rows = self._tail_split_rows(q, k_real, v_real)
        if main_rows == 0:
            return h3_dit_attn_cute(q, k_real, v_real, workspace_cache=cache)
        out = q.new_empty(q.shape)
        h3_dit_attn_cute(
            q[:, :main_rows],
            k_real,
            v_real,
            out=out[:, :main_rows],
            workspace_cache=cache,
        )
        tail_lengths = cache.get_tail_lengths(q.device, keys)
        flash_attention_4.split_key_forward(
            q[:, main_rows:],
            k,
            v,
            softmax_scale=self.scale,
            seqused_k=tail_lengths,
            out=out[:, main_rows:],
            two_cta=False,
        )
        return out

    def last_head_apart_decline(self, q: torch.Tensor, k: torch.Tensor) -> str | None:
        """Why attending the last local head apart cannot run on ``h3_dit_attn_cute``, or None."""
        if not self.is_dense:
            return "quantized or sparse CUTEDSL attention cannot attend the last head apart"
        if not (isinstance(q, torch.Tensor) and q.is_cuda and self._dit_attn_available(q.device)):
            return "h3_dit_attn_cute is unavailable on this device"
        if q.ndim != 4 or q.shape[2] < 2:
            return "a call with fewer than two heads has no last head to attend apart"
        reason = h3_dit_attn_cute.decline_reason(
            q, k, k, softmax_scale=self.scale, check_available=False
        )
        if reason is not None:
            return reason
        rows = self._tail_split_rows(q, k, k) or q.shape[1]
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        if h3_dit_attn_cute.apart_adds_a_round(q.shape[2], rows, num_sms):
            return (
                "at this length the last head attended apart would take one more 2-CTA round "
                "than the call over all heads"
            )
        return None

    @torch.compiler.disable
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
        valid_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Attend heads ``0 .. H - 2``, run ``between``, then attend head ``H - 1`` bit-identically."""
        del batch_size, seq_len, seq_len_kv
        if not self.is_dense:
            raise NotImplementedError(
                "forward_last_head_apart requires unquantized dense CUTEDSL attention"
            )
        keys = (
            k.shape[1]
            if valid_seq_len is None
            else _validate_valid_seq_len(valid_seq_len, k.shape[1])
        )
        if keys == 0:
            first = q.shape[2] - 1
            between(q.new_zeros((q.shape[0], q.shape[1], first, q.shape[3])))
            return q.new_zeros((q.shape[0], q.shape[1], 1, q.shape[3])), None
        k_real = k[:, :keys] if keys < k.shape[1] else k
        v_real = v[:, :keys] if keys < v.shape[1] else v
        _log_dit_attn_active()
        cache = self._dit_cache()
        main_rows = self._tail_split_rows(q, k_real, v_real)
        rows = main_rows if main_rows > 0 else q.shape[1]
        first = q.shape[2] - 1
        first_out = h3_dit_attn_cute(
            q[:, :rows, :first],
            k_real[:, :, :first],
            v_real[:, :, :first],
            workspace_cache=cache,
        )
        between(first_out)
        last = q.new_empty((q.shape[0], q.shape[1], 1, q.shape[3]))
        h3_dit_attn_cute(
            q[:, :rows, first:],
            k_real[:, :, first:],
            v_real[:, :, first:],
            out=last[:, :rows],
            workspace_cache=cache,
        )
        if main_rows == 0:
            return last, None
        tail_lengths = cache.get_tail_lengths(q.device, keys)
        tail = flash_attention_4.split_key_forward(
            q[:, main_rows:],
            k,
            v,
            softmax_scale=self.scale,
            seqused_k=tail_lengths,
            two_cta=False,
        )
        return last, tail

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
        valid_seq_len: int | None = None,
        timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        if key_padding_mask is not None:
            if self.is_dense:
                raise NotImplementedError(
                    "Dense CUTEDSL requires host valid_seq_len instead of key_padding_mask"
                )
            raise NotImplementedError(
                "Quantized or sparse CUTEDSL requires an unpadded H3 sequence"
            )
        if valid_seq_len is not None:
            if not self.is_dense:
                raise NotImplementedError(
                    "Quantized or sparse CUTEDSL requires an unpadded H3 sequence"
                )
            keys = _validate_valid_seq_len(valid_seq_len, k.shape[1])
            if keys == 0:
                return q.new_zeros(q.shape)
        else:
            keys = k.shape[1]
        k_real = k[:, :keys] if keys < k.shape[1] else k
        v_real = v[:, :keys] if keys < v.shape[1] else v
        if self.is_dense and q.is_cuda:
            if self._dit_attn_available(q.device):
                reason = h3_dit_attn_cute.decline_reason(
                    q, k_real, v_real, softmax_scale=self.scale, check_available=False
                )
                if reason is None:
                    return self._run_dit_attn_forward(q, k, v, k_real, v_real, keys)
                _log_dit_attn_fallback(reason)
            else:
                _log_dit_attn_fallback("h3_dit_attn_cute is unavailable on this device")
        if keys < k.shape[1] or q.shape[1] != keys:
            return _sdpa_prefix_output(q, k_real, v_real, self.scale)
        threshold = (
            resolve_skip_softmax_threshold_scale_factor(None, self.sparse_params, timestep)
            if self.sparse_params is not None
            else None
        )
        return run_cute_fmha(q, k, v, self.scale, recipe=self.recipe, threshold=threshold)
