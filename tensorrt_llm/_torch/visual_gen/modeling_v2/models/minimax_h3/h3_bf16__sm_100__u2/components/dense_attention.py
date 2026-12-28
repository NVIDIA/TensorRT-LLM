# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import struct

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_key
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    DeCoQuantAttentionConfig,
    QuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

from .....catalog.attention import KeyPadding
from ...components.attention_adapters.skip_softmax_threshold import (
    H3SkipSoftmax,
    dense_prefix,
    resolve_skip_softmax_threshold_scale_factor,
)
from ..ops.dit_attn import h3_dit_attn_cute
from ..ops.dit_attn_online_sfu import h3_dit_attn_hybrid_poly_sfu, h3_dit_attn_online_sfu


def uses_deco_attention(attention_config: AttentionConfig) -> bool:
    recipe = attention_config.quant_attention_config
    return attention_config.backend == "CUTEDSL" and isinstance(recipe, DeCoQuantAttentionConfig)


PADDED_ATTENTION = (
    "VANILLA, FA4, unquantized FLASHINFER, TRTLLM without a quantized recipe or skip-softmax, "
    "or CUTEDSL with deco_attention"
)


def key_padding(attention_config: AttentionConfig) -> KeyPadding:
    """Return padded keys excluded by H3 attention under ``attention_config``.

    Reflects what the backend catalog op declares for the recipe, what H3's TRTLLM attention
    trims, or for VANILLA what H3's own SDPA call takes.
    """
    backend = attention_config.backend
    recipe = getattr(attention_config, "quant_attention_config", None)
    sparse = getattr(attention_config, "sparse_attention_config", None)
    if backend == "VANILLA":
        return KeyPadding.MASK
    if backend == "TRTLLM":
        from ...components.attention_adapters.trtllm_context import (
            H3TrtllmContextAttention as H3TrtllmAttention,
        )

        return H3TrtllmAttention.key_padding(recipe, sparse)
    if uses_deco_attention(attention_config):
        from .....catalog.attention.deco_attention import deco_attention

        return deco_attention.key_padding()
    if backend == "CUTEDSL" and isinstance(sparse, SolAttentionConfig):
        from .....catalog.attention.sol_attention import sol_attention

        return sol_attention.key_padding()
    if backend == "CUTEDSL":
        from .....catalog.attention.cute_fmha import cute_fmha

        return cute_fmha.key_padding()
    if backend == "FA4":
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.key_padding()
    if backend == "FLASHINFER":
        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

        return flashinfer_prefill.key_padding(
            qk_dtype=recipe.qk_dtype if recipe is not None else None,
            v_dtype=recipe.v_dtype if recipe is not None else None,
        )
    if backend == "CUDNN":
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa.key_padding()
    return KeyPadding.NONE


def _cute_output(q, k, v, scale, *, recipe=None, threshold=None):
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


class H3DenseAttention:
    def __init__(
        self,
        config,
        backend,
        num_heads,
        head_dim,
        layer_idx,
        sparse_params,
        *,
        use_sm100_dit_attn: bool = False,
    ):
        self.backend = backend
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.recipe = config.attention.quant_attention_config
        self.deco = uses_deco_attention(config.attention)
        if (
            backend == "CUTEDSL"
            and self.recipe is not None
            and not self.deco
            and not isinstance(self.recipe, QuantAttentionConfig)
        ):
            raise NotImplementedError(
                f"MiniMax-H3 Modeling V2 does not implement algorithm={self.recipe.algorithm!r} "
                "on CUTEDSL."
            )
        self.heads_first = backend == "VANILLA"
        self.runner = None
        self.sparse_params = sparse_params
        self.sol = None
        extra_attrs = getattr(config, "extra_attrs", None) or {}
        opt_in = bool(use_sm100_dit_attn or extra_attrs.get("use_sm100_dit_attn", False))
        self.set_use_sm100_dit_attn(opt_in)
        if self.deco:
            assert isinstance(self.recipe, DeCoQuantAttentionConfig)
            from .....catalog.attention.deco_attention import deco_unavailable_reason

            reason = deco_unavailable_reason(self.recipe.qk_dtype, self.recipe.v_dtype)
            if reason is not None:
                raise ValueError(reason)
        if backend == "CUDNN":
            from .....catalog.attention.cudnn_sdpa import CudnnSdpaRunner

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
            from .....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

            if config.attention_metadata_state is None:
                raise ValueError("FLASHINFER requires shared attention metadata state.")
            self.runner = FlashInferPrefillRunner(
                num_heads=num_heads,
                head_dim=head_dim,
                plan_cache=config.attention_metadata_state,
            )
        elif backend == "CUTEDSL" and getattr(sparse_params, "algorithm", None) == "sol_attn":
            from .....catalog.attention.cute_fmha import is_cute_fmha_supported

            self.sol = _run_sol
            self.sol_params = sparse_params
            self.sparse_params = None
            self.sol_dense_layer = layer_idx in (sparse_params.dense_layers or ())
            self.cute_dense_available = is_cute_fmha_supported()

    def set_use_sm100_dit_attn(self, enabled: bool) -> None:
        """Enable or disable opt-in SM100 CuTe-DSL DiT attention kernels (FA4 backend only)."""
        self.use_sm100_dit_attn = bool(enabled)
        eligible = (
            self.use_sm100_dit_attn
            and self.backend == "FA4"
            and self.recipe is None
            and self.sparse_params is None
            and not self.deco
        )
        self._use_dit_attn_cute = eligible and h3_dit_attn_cute.available()
        self._use_dit_attn_online_sfu = eligible and h3_dit_attn_online_sfu.available()

    @staticmethod
    def support_fused_qkv():
        return False

    @torch.compiler.disable
    def _sol_dense_by_step(self, timestep):
        phase = resolved_extra_key("sparse_attn_phase")
        if phase is not None:
            return phase == 0
        return dense_prefix(timestep, self.sol_params.disabled_until_timestep)

    def _deco_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        token_tags: torch.Tensor | None,
    ) -> torch.Tensor:
        assert isinstance(self.recipe, DeCoQuantAttentionConfig)
        from .....catalog.attention.deco_attention import deco_attention

        return deco_attention(
            q,
            k,
            v,
            v_dtype=self.recipe.v_dtype,
            key_padding_mask=key_padding_mask,
            token_tags=token_tags,
        )

    def forward(self, q, k, v, *, key_padding_mask=None, timestep=None, **kwargs):
        if self.deco:
            return self._deco_forward(q, k, v, key_padding_mask, kwargs.get("token_tags"))
        if self.sol is not None:
            if key_padding_mask is not None:
                raise NotImplementedError(f"{self.backend} requires an unpadded H3 sequence")

            def dense(a, b, c):
                if self.cute_dense_available and a.is_cuda:
                    return _cute_output(a, b, c, self.scale)
                return F.scaled_dot_product_attention(
                    a.transpose(1, 2), b.transpose(1, 2), c.transpose(1, 2)
                ).transpose(1, 2)

            if self.sol_dense_layer or (
                self.sol_params.disabled_until_timestep is not None
                and self._sol_dense_by_step(timestep)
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
            valid_seq_len = kwargs.get("valid_seq_len")
            if self._use_dit_attn_cute or self._use_dit_attn_online_sfu:
                discard_padded = bool(kwargs.get("discard_padded_queries", False))
                skip_fixed_anchor = bool(kwargs.get("skip_fixed_anchor", False))
                tail_attn_mode = kwargs.get("tail_attn_mode")
                if tail_attn_mode is None:
                    tail_attn_mode = "online_sfu" if skip_fixed_anchor else "incumbent"
                precomputed_qk_max = kwargs.get("precomputed_qk_max")
                if (
                    tail_attn_mode == "incumbent"
                    and self._use_dit_attn_cute
                    and h3_dit_attn_cute.can_use(
                        q,
                        k,
                        v,
                        enabled=not skip_fixed_anchor,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        discard_padded_queries=discard_padded,
                    )
                ):
                    return h3_dit_attn_cute(
                        q,
                        k,
                        v,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        precomputed_qk_max=precomputed_qk_max,
                    )
                if (
                    tail_attn_mode == "hybrid"
                    and self._use_dit_attn_online_sfu
                    and h3_dit_attn_hybrid_poly_sfu.can_use(
                        q,
                        k,
                        v,
                        enabled=True,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        discard_padded_queries=discard_padded,
                    )
                ):
                    return h3_dit_attn_hybrid_poly_sfu(
                        q,
                        k,
                        v,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        precomputed_qk_max=precomputed_qk_max,
                        fma_chunks=kwargs.get("tail_attn_fma_chunks"),
                    )
                if (
                    tail_attn_mode == "online_sfu"
                    and self._use_dit_attn_online_sfu
                    and h3_dit_attn_online_sfu.can_use(
                        q,
                        k,
                        v,
                        enabled=True,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        discard_padded_queries=discard_padded,
                    )
                ):
                    return h3_dit_attn_online_sfu(
                        q,
                        k,
                        v,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                    )
            from .....catalog.attention.flash_attention_4 import flash_attention_4

            if key_padding_mask is not None:
                lengths = key_padding_mask.sum(dim=1).to(torch.int32)
            elif valid_seq_len is not None:
                lengths = torch.full(
                    (q.shape[0],), valid_seq_len, dtype=torch.int32, device=q.device
                )
            else:
                lengths = None
            dtype = q.dtype
            if dtype not in (torch.float16, torch.bfloat16):
                q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
            output, _ = flash_attention_4(q, k, v, softmax_scale=self.scale, seqused_k=lengths)
            return output.to(dtype)
        if self.backend == "FLASHINFER":
            from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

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
            from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

            return cudnn_sdpa(q, k, v, runner=self.runner)
        raise ValueError(f"Unsupported H3 attention backend {self.backend}")


def create_h3_attention(
    config,
    *,
    num_heads,
    head_dim,
    layer_idx,
    module_name,
    use_sm100_dit_attn: bool = False,
):
    recipe = config.attention.quant_attention_config
    if recipe is not None and (
        getattr(recipe, "ignore", None) or getattr(recipe, "ignore_steps", None)
    ):
        raise NotImplementedError(
            "MiniMax-H3 does not yet support quant_attention_config.ignore or "
            "quant_attention_config.ignore_steps."
        )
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
        from ...components.attention_adapters.trtllm_context import (
            H3TrtllmContextAttention as H3TrtllmAttention,
        )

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
    return H3DenseAttention(
        config,
        backend,
        num_heads,
        head_dim,
        layer_idx,
        params,
        use_sm100_dit_attn=use_sm100_dit_attn,
    )
