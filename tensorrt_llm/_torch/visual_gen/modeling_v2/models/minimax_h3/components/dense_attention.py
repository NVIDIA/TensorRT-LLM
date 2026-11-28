# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import struct

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_key
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import QuantAttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

from .skip_softmax_threshold import (
    H3SkipSoftmax,
    dense_prefix,
    resolve_skip_softmax_threshold_scale_factor,
)


def uses_deco_attention(attention) -> bool:
    recipe = attention.quant_attention_config
    return attention.backend == "CUTEDSL" and recipe is not None and recipe.deco_attention


def _deco_unquantized(q, k, v, key_padding_mask, scale):
    """SDPA with DeCo-Attention's padding semantics: each sample attends its count of leading
    tokens, and padded rows return zero."""
    padded = None
    if key_padding_mask is not None:
        counts = key_padding_mask.sum(dim=1, dtype=torch.int32)
        positions = torch.arange(q.shape[1], dtype=torch.int32, device=q.device)
        key_padding_mask = positions[None] < counts[:, None]
        padded = ~key_padding_mask[:, :, None, None]
        # SDPA spreads a NaN in a zero-weight V row over the valid rows.
        k = k.masked_fill(padded, 0)
        v = v.masked_fill(padded, 0)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None if key_padding_mask is None else key_padding_mask[:, None, None, :],
        scale=scale,
    ).transpose(1, 2)
    return out if padded is None else out.masked_fill(padded, 0)


def _cute_output(q, k, v, scale, *, recipe=None, threshold=None):
    from ....catalog.attention.cute_fmha import cute_fmha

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


@torch.compiler.disable
def _run_sol(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float,
    thresh_type: str,
    dense_fn,
) -> torch.Tensor:
    from ....catalog.attention.sol_attention import sol_attention, sol_attention_ineligible_reason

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


class H3DenseAttention:
    def __init__(self, config, backend, num_heads, head_dim, layer_idx, sparse_params):
        self.backend = backend
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.recipe = config.attention.quant_attention_config
        if (
            backend == "CUTEDSL"
            and self.recipe is not None
            and not isinstance(self.recipe, QuantAttentionConfig)
        ):
            raise NotImplementedError(
                f"MiniMax-H3 Modeling V2 does not implement algorithm={self.recipe.algorithm!r} "
                "on CUTEDSL; unset TLLM_VISUALGEN_MODELING2_H3 to run it on the V1 pipeline."
            )
        self.heads_first = backend == "VANILLA"
        self.runner = None
        self.sparse_params = sparse_params
        self.sol = None
        self.deco = uses_deco_attention(config.attention)
        if self.deco:
            from ....catalog.attention.deco_attention import deco_unavailable_reason

            reason = deco_unavailable_reason(self.recipe.qk_dtype, self.recipe.v_dtype)
            if reason is not None:
                raise ValueError(reason)
        if backend == "CUDNN":
            from ....catalog.attention.cudnn_sdpa import CudnnSdpaRunner

            if config.attention_metadata_state is None:
                config.attention_metadata_state = {}
            self.runner = CudnnSdpaRunner(
                num_heads=num_heads,
                head_dim=head_dim,
                dtype=(
                    config.torch_dtype
                    if config.torch_dtype in (torch.float16, torch.bfloat16)
                    else torch.bfloat16
                ),
                sm_scale=self.scale,
                qk_dtype=self.recipe.qk_dtype if self.recipe else None,
                v_dtype=self.recipe.v_dtype if self.recipe else None,
                graphs=config.attention_metadata_state.setdefault("h3_cudnn_graphs", {}),
                scales=config.attention_metadata_state.setdefault("h3_cudnn_softmax_scales", {}),
            )
        elif backend == "FLASHINFER":
            from ....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

            if config.attention_metadata_state is None:
                raise ValueError("FLASHINFER requires shared attention metadata state.")
            self.runner = FlashInferPrefillRunner(
                num_heads=num_heads,
                head_dim=head_dim,
                plan_cache=config.attention_metadata_state,
            )
        elif backend == "CUTEDSL" and getattr(sparse_params, "algorithm", None) == "sol_attn":
            from ....catalog.attention.cute_fmha import is_cute_fmha_supported

            self.sol = _run_sol
            self.sol_params = sparse_params
            self.sparse_params = None
            self.sol_dense_layer = layer_idx in (sparse_params.dense_layers or ())
            self.cute_dense_available = is_cute_fmha_supported()

    @staticmethod
    def support_fused_qkv():
        return False

    @torch.compiler.disable
    def _sol_dense_by_step(self, timestep):
        phase = resolved_extra_key("sparse_attn_phase")
        if phase is not None:
            return phase == 0
        return dense_prefix(timestep, self.sol_params.disabled_until_timestep)

    def _deco_forward(self, q, k, v, key_padding_mask, token_tags):
        from ....catalog.attention.deco_attention import (
            deco_attention,
            deco_attention_ineligible_reason,
        )

        reason = deco_attention_ineligible_reason(q, k, v)
        if reason is None:
            return deco_attention(
                q,
                k,
                v,
                v_dtype=self.recipe.v_dtype,
                key_padding_mask=key_padding_mask,
                token_tags=token_tags,
            )
        logger.warning_once(
            f"DeCo-Attention runs H3 attention unquantized because of {reason}.",
            key=("h3_deco_unquantized", reason),
        )
        return _deco_unquantized(q, k, v, key_padding_mask, self.scale)

    def forward(self, q, k, v, *, key_padding_mask=None, timestep=None, **kwargs):
        if self.deco:
            return self._deco_forward(q, k, v, key_padding_mask, kwargs.get("token_tags"))
        if self.sol is not None:

            def dense(a, b, c):
                if key_padding_mask is None and self.cute_dense_available and a.is_cuda:
                    return _cute_output(a, b, c, self.scale)
                mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :]
                return F.scaled_dot_product_attention(
                    a.transpose(1, 2), b.transpose(1, 2), c.transpose(1, 2), attn_mask=mask
                ).transpose(1, 2)

            if (
                key_padding_mask is not None
                or self.sol_dense_layer
                or (
                    self.sol_params.disabled_until_timestep is not None
                    and self._sol_dense_by_step(timestep)
                )
            ):
                return dense(q, k, v)
            return self.sol(
                q,
                k,
                v,
                tau=self.sol_params.tau,
                thresh_type=self.sol_params.thresh_type,
                dense_fn=dense,
            )
        if self.backend == "VANILLA":
            mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        if self.backend == "FA4":
            from ....catalog.attention.flash_attention_4 import flash_attention_4

            lengths = (
                key_padding_mask.sum(dim=1).to(torch.int32)
                if key_padding_mask is not None
                else None
            )
            dtype = q.dtype
            if dtype not in (torch.float16, torch.bfloat16):
                q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
            output, _ = flash_attention_4(q, k, v, softmax_scale=self.scale, seqused_k=lengths)
            return output.to(dtype)
        if self.backend == "FLASHINFER":
            from ....catalog.attention.flashinfer_prefill import flashinfer_prefill

            output, _ = flashinfer_prefill(
                q,
                k,
                v,
                runner=self.runner,
                qk_dtype=self.recipe.qk_dtype if self.recipe is not None else None,
                v_dtype=self.recipe.v_dtype if self.recipe is not None else None,
                key_padding_mask=key_padding_mask,
            )
            return output
        if key_padding_mask is not None:
            raise NotImplementedError(f"{self.backend} requires an unpadded H3 sequence")
        if self.backend == "CUTEDSL":
            threshold = resolve_skip_softmax_threshold_scale_factor(
                None, self.sparse_params, timestep
            )
            return _cute_output(q, k, v, self.scale, recipe=self.recipe, threshold=threshold)
        if self.backend == "CUDNN":
            from ....catalog.attention.cudnn_sdpa import cudnn_sdpa

            return cudnn_sdpa(q, k, v, runner=self.runner)
        raise ValueError(f"Unsupported H3 attention backend {self.backend}")


def create_h3_attention(config, *, num_heads, head_dim, layer_idx, module_name):
    backend = config.attention.backend
    sparse = config.attention.sparse_attention_config
    params = None
    if backend in ("TRTLLM", "CUTEDSL"):
        if isinstance(sparse, SkipSoftmaxAttentionConfig):
            prefix = config.component_name
            qualified = (
                f"{prefix}.{module_name}"
                if prefix and not module_name.startswith(prefix + ".")
                else module_name
            )
            params = H3SkipSoftmax.from_config(sparse, qualified, config.pretrained_config)
        elif isinstance(sparse, SolAttentionConfig):
            try:
                tau = struct.unpack("=f", struct.pack("=f", sparse.tau))[0]
            except (OverflowError, ValueError, struct.error) as error:
                raise ValueError("SOL tau must be representable as float32") from error
            if not math.isfinite(tau):
                raise ValueError("SOL tau must be finite")
            params = sparse.model_copy(
                update={"tau": tau, "dense_layers": list(sparse.dense_layers or ())}
            )
    if backend == "TRTLLM":
        from .trtllm_attention import H3TrtllmAttention

        return H3TrtllmAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            quant_config=config.quant_config,
            dtype=config.torch_dtype,
            attention_config=config.attention,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=params,
        )
    return H3DenseAttention(config, backend, num_heads, head_dim, layer_idx, params)
