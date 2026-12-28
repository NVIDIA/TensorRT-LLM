# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import struct
from contextlib import nullcontext

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover - PyTorch < 2.3 fallback
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]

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
from ..kernels.r5_bookend_ops import r5_pre_refiner_fast_sdpa_enabled, r5_pre_refiner_sdpa_max_seq
from ..ops.dit_attn_cute import can_dispatch as can_dispatch_dit_attn_cute
from ..ops.dit_attn_cute import minimax_h3_v2_dit_attn_cute, pr24441_2cta_attn_enabled
from ..ops.sdpa import h3_flashinfer_cute_dsl_sdpa

_DEFAULT_NO_CUDNN_SDPA_MAX_SEQ = 1024
_FLASH_ATTN_FUNC = None
_FLASH_ATTN_CHECKED = False
_FLASH_ATTN_FAILED = False


def _env_disabled(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def pre_refiner_opt_enabled() -> bool:
    """Return True unless the master kill-switch ``H3_DISABLE_PRE_REFINER_OPT=1`` is set."""
    return not _env_disabled("H3_DISABLE_PRE_REFINER_OPT")


def no_cudnn_sdpa_enabled() -> bool:
    """Return True when short/masked SDPA calls should avoid SM100 cuDNN JIT."""
    return pre_refiner_opt_enabled() and not _env_disabled("H3_DISABLE_REFINER_NO_CUDNN_SDPA")


def _no_cudnn_sdpa_max_seq() -> int:
    raw = os.environ.get("H3_NO_CUDNN_SDPA_MAX_SEQ")
    if raw is None or not raw.strip():
        return _DEFAULT_NO_CUDNN_SDPA_MAX_SEQ
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_NO_CUDNN_SDPA_MAX_SEQ


def _should_use_r5_short_sdpa(seq_len: int, use_no_cudnn: bool) -> bool:
    """Return True when H3_R5_PRE_OPT should bypass FlashInfer ragged plan() on short sequences.

    Strictly gated to ``H3_R5_PRE_OPT=1`` (default OFF) and ``seq_len <= 512`` so ONLY
    TokenRefiner sequences bypass per-exact-seq-len ``BatchPrefillWithRaggedKVCacheWrapper.plan()``
    (never DiT trunk sequences with ``S ~ 37,900``).
    """
    return (
        use_no_cudnn
        and r5_pre_refiner_fast_sdpa_enabled()
        and seq_len <= r5_pre_refiner_sdpa_max_seq()
    )


def _get_flash_attn_func():
    global _FLASH_ATTN_FUNC, _FLASH_ATTN_CHECKED
    if not _FLASH_ATTN_CHECKED:
        _FLASH_ATTN_CHECKED = True
        try:
            from flash_attn.flash_attn_interface import flash_attn_func

            _FLASH_ATTN_FUNC = flash_attn_func
        except Exception:  # noqa: BLE001
            _FLASH_ATTN_FUNC = None
    return None if _FLASH_ATTN_FAILED else _FLASH_ATTN_FUNC


def _sdpa_without_cudnn(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    scale: float,
    allow_flash: bool = True,
) -> torch.Tensor:
    """Run PyTorch SDPA with ``SDPBackend.CUDNN_ATTENTION`` explicitly excluded."""
    if sdpa_kernel is not None and SDPBackend is not None:
        backends = []
        if allow_flash and attn_mask is None:
            backends.append(SDPBackend.FLASH_ATTENTION)
        backends.append(SDPBackend.EFFICIENT_ATTENTION)
        backends.append(SDPBackend.MATH)
        ctx = sdpa_kernel(backends)
    else:
        ctx = nullcontext()
    with ctx:
        return F.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )


def no_jit_dense_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-JIT, non-cuDNN dense bidirectional SDPA on NHD ``[B, S, H, D]`` tensors.

    Eliminates SM100 cuDNN SDPA dynamic-shape graph compilation / ``cuLibraryLoadData``
    stalls (41-285 ms on unseen prompt lengths) while preserving exact BF16/FP16/FP32
    attention semantics, including NaN-free all-masked row handling.
    """
    global _FLASH_ATTN_FAILED
    if q.shape[0] == 0 or q.shape[1] == 0:
        return q.new_empty(q.shape)

    if key_padding_mask is None:
        if (
            q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.shape[-1] <= 256
            and not torch.compiler.is_compiling()
        ):
            fa_func = _get_flash_attn_func()
            if fa_func is not None:
                try:
                    return fa_func(
                        q.contiguous(),
                        k.contiguous(),
                        v.contiguous(),
                        dropout_p=0.0,
                        softmax_scale=scale,
                        causal=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    _FLASH_ATTN_FAILED = True
                    logger.warning(
                        "MiniMax-H3 flash_attn_func fallback triggered (%s: %s); "
                        "using non-cuDNN PyTorch SDPA.",
                        type(exc).__name__,
                        exc,
                    )
        return _sdpa_without_cudnn(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None,
            scale=scale,
            allow_flash=True,
        ).transpose(1, 2)

    # Masked fallback: strictly exclude CUDNN_ATTENTION (zero JIT on unseen lengths)
    # while preserving both additive float masks ([0.0, -inf]) and boolean/int keep masks.
    if key_padding_mask.is_floating_point():
        orig_dtype = q.dtype
        work_dtype = torch.promote_types(orig_dtype, key_padding_mask.dtype)
        has_valid = torch.isfinite(key_padding_mask).any(dim=-1, keepdim=True)  # [B, 1]
        mask_f = key_padding_mask.to(dtype=work_dtype)[:, None, None, :]  # [B, 1, 1, S_kv]
        mask_safe = torch.where(has_valid[:, None, None, :], mask_f, mask_f.new_zeros(()))
        q_w = q if orig_dtype == work_dtype else q.to(dtype=work_dtype)
        k_w = k if k.dtype == work_dtype else k.to(dtype=work_dtype)
        v_w = v if v.dtype == work_dtype else v.to(dtype=work_dtype)
        out = _sdpa_without_cudnn(
            q_w.transpose(1, 2),
            k_w.transpose(1, 2),
            v_w.transpose(1, 2),
            attn_mask=mask_safe,
            scale=scale,
            allow_flash=False,
        ).transpose(1, 2)
        out = torch.where(has_valid[:, :, None, None], out, out.new_zeros(()))
        return out if out.dtype == orig_dtype else out.to(dtype=orig_dtype)
    mask_bool = key_padding_mask.to(dtype=torch.bool)
    has_valid = mask_bool.any(dim=-1, keepdim=True)  # [B, 1]
    mask = mask_bool[:, None, None, :]  # [B, 1, 1, S_kv]
    mask_safe = mask | (~has_valid[:, None, None, :])
    out = _sdpa_without_cudnn(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask_safe,
        scale=scale,
        allow_flash=False,
    ).transpose(1, 2)
    return torch.where(has_valid[:, :, None, None], out, out.new_zeros(()))


def uses_deco_attention(attention_config: AttentionConfig) -> bool:
    recipe = attention_config.quant_attention_config
    return attention_config.backend == "CUTEDSL" and isinstance(recipe, DeCoQuantAttentionConfig)


PADDED_ATTENTION = (
    "VANILLA, FA4, unquantized FLASHINFER, TRTLLM without a quantized recipe or skip-softmax, "
    "or CUTEDSL with deco_attention"
)


def key_padding(attention_config: AttentionConfig) -> KeyPadding:
    """Return the padded keys excluded by H3 attention under ``attention_config``.

    Reflects what the catalog op of its backend declares for the recipe, what
    H3's TRTLLM attention trims, or for VANILLA what H3's own SDPA call takes.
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
        if recipe is None:
            return KeyPadding.MASK
        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

        return flashinfer_prefill.key_padding(
            qk_dtype=recipe.qk_dtype,
            v_dtype=recipe.v_dtype,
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
    def __init__(self, config, backend, num_heads, head_dim, layer_idx, sparse_params):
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
        self.supports_return_unpadded = backend == "VANILLA" or (
            backend == "FLASHINFER" and self.recipe is None
        )
        self._pr24441_2cta_enabled = (
            pr24441_2cta_attn_enabled()
            and backend in ("FLASHINFER", "CUTEDSL")
            and self.recipe is None
            and not self.deco
        )
        self.runner = None
        self.sparse_params = sparse_params
        self.sol = None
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
        elif backend == "FLASHINFER" and self.recipe is not None:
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

    def _maybe_pr24441_dense(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor | None:
        if self._pr24441_2cta_enabled and can_dispatch_dit_attn_cute(q, k, v, scale=self.scale):
            return minimax_h3_v2_dit_attn_cute(q, k, v)
        return None

    def forward(
        self,
        q,
        k,
        v,
        *,
        key_padding_mask=None,
        valid_seq_len=None,
        discard_padded_queries=False,
        return_unpadded=False,
        timestep=None,
        **kwargs,
    ):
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
            use_no_cudnn = no_cudnn_sdpa_enabled() and not torch.compiler.is_compiling()
            max_no_cudnn_seq = _no_cudnn_sdpa_max_seq() if use_no_cudnn else 0
            if key_padding_mask is None and valid_seq_len is not None and discard_padded_queries:
                seq_len = q.shape[2]
                if k.shape[2] != seq_len or v.shape[2] != seq_len:
                    raise ValueError(
                        "H3 VANILLA valid_seq_len trimming requires full self-attention."
                    )
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                if return_unpadded:
                    if valid_seq_len == 0:
                        return q.new_empty((q.shape[0], q.shape[1], 0, q.shape[3]))
                    if use_no_cudnn and valid_seq_len <= max_no_cudnn_seq:
                        return no_jit_dense_sdpa(
                            q[:, :, :valid_seq_len, :].transpose(1, 2),
                            k[:, :, :valid_seq_len, :].transpose(1, 2),
                            v[:, :, :valid_seq_len, :].transpose(1, 2),
                            self.scale,
                        ).transpose(1, 2)
                    return F.scaled_dot_product_attention(
                        q[:, :, :valid_seq_len, :],
                        k[:, :, :valid_seq_len, :],
                        v[:, :, :valid_seq_len, :],
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.scale,
                    )
                if valid_seq_len < seq_len:
                    if valid_seq_len == 0:
                        return q.new_zeros(q.shape)
                    if use_no_cudnn and valid_seq_len <= max_no_cudnn_seq:
                        out = no_jit_dense_sdpa(
                            q[:, :, :valid_seq_len, :].transpose(1, 2),
                            k[:, :, :valid_seq_len, :].transpose(1, 2),
                            v[:, :, :valid_seq_len, :].transpose(1, 2),
                            self.scale,
                        ).transpose(1, 2)
                    else:
                        out = F.scaled_dot_product_attention(
                            q[:, :, :valid_seq_len, :],
                            k[:, :, :valid_seq_len, :],
                            v[:, :, :valid_seq_len, :],
                            attn_mask=None,
                            dropout_p=0.0,
                            is_causal=False,
                            scale=self.scale,
                        )
                    return F.pad(out, (0, 0, 0, seq_len - valid_seq_len))
            if use_no_cudnn and q.shape[2] <= max_no_cudnn_seq:
                return no_jit_dense_sdpa(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    self.scale,
                    key_padding_mask=key_padding_mask,
                ).transpose(1, 2)
            mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        if self.backend == "FA4":
            from .....catalog.attention.flash_attention_4 import flash_attention_4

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
            if self.recipe is not None:
                from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

                output, _ = flashinfer_prefill(
                    q,
                    k,
                    v,
                    runner=self.runner,
                    qk_dtype=self.recipe.qk_dtype,
                    v_dtype=self.recipe.v_dtype,
                    key_padding_mask=key_padding_mask,
                )
                return output
            use_no_cudnn = no_cudnn_sdpa_enabled() and not torch.compiler.is_compiling()
            # Unquantized dense attention in zero-copy NHD layout [B, S, H, D].
            if key_padding_mask is not None:
                if use_no_cudnn and q.shape[1] <= _no_cudnn_sdpa_max_seq():
                    return no_jit_dense_sdpa(
                        q,
                        k,
                        v,
                        self.scale,
                        key_padding_mask=key_padding_mask,
                    )
                mask = key_padding_mask[:, None, None, :]
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=mask,
                    scale=self.scale,
                ).transpose(1, 2)
            if valid_seq_len is not None and discard_padded_queries:
                seq_len = q.shape[1]
                if k.shape[1] != seq_len or v.shape[1] != seq_len:
                    raise ValueError(
                        "H3 FLASHINFER valid_seq_len trimming requires full self-attention."
                    )
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                if return_unpadded:
                    if valid_seq_len == 0:
                        return q.new_empty((q.shape[0], 0, q.shape[2], q.shape[3]))
                    qt = q[:, :valid_seq_len, :, :]
                    kt = k[:, :valid_seq_len, :, :]
                    vt = v[:, :valid_seq_len, :, :]
                    if _should_use_r5_short_sdpa(valid_seq_len, use_no_cudnn):
                        return no_jit_dense_sdpa(qt, kt, vt, self.scale)
                    pr_out = self._maybe_pr24441_dense(qt, kt, vt)
                    if pr_out is not None:
                        return pr_out
                    if h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
                        return h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, self.scale)
                    if use_no_cudnn:
                        return no_jit_dense_sdpa(qt, kt, vt, self.scale)
                    return F.scaled_dot_product_attention(
                        qt.transpose(1, 2),
                        kt.transpose(1, 2),
                        vt.transpose(1, 2),
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.scale,
                    ).transpose(1, 2)
                if valid_seq_len < seq_len:
                    if valid_seq_len == 0:
                        return q.new_zeros(q.shape)
                    qt = q[:, :valid_seq_len, :, :]
                    kt = k[:, :valid_seq_len, :, :]
                    vt = v[:, :valid_seq_len, :, :]
                    if _should_use_r5_short_sdpa(valid_seq_len, use_no_cudnn):
                        out = no_jit_dense_sdpa(qt, kt, vt, self.scale)
                    else:
                        pr_out = self._maybe_pr24441_dense(qt, kt, vt)
                        if pr_out is not None:
                            out = pr_out
                        elif h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
                            out = h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, self.scale)
                        elif use_no_cudnn:
                            out = no_jit_dense_sdpa(qt, kt, vt, self.scale)
                        else:
                            out = F.scaled_dot_product_attention(
                                qt.transpose(1, 2),
                                kt.transpose(1, 2),
                                vt.transpose(1, 2),
                                attn_mask=None,
                                dropout_p=0.0,
                                is_causal=False,
                                scale=self.scale,
                            ).transpose(1, 2)
                    return F.pad(out, (0, 0, 0, 0, 0, seq_len - valid_seq_len))
            if _should_use_r5_short_sdpa(int(q.shape[1]), use_no_cudnn):
                return no_jit_dense_sdpa(q, k, v, self.scale)
            pr_out = self._maybe_pr24441_dense(q, k, v)
            if pr_out is not None:
                return pr_out
            if h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v):
                return h3_flashinfer_cute_dsl_sdpa(q, k, v, self.scale)
            if use_no_cudnn:
                return no_jit_dense_sdpa(q, k, v, self.scale)
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
            ).transpose(1, 2)
        if key_padding_mask is not None:
            raise NotImplementedError(f"{self.backend} requires an unpadded H3 sequence")
        if self.backend == "CUTEDSL":
            threshold = resolve_skip_softmax_threshold_scale_factor(
                None, self.sparse_params, timestep
            )
            if threshold is None and self.recipe is None:
                pr_out = self._maybe_pr24441_dense(q, k, v)
                if pr_out is not None:
                    return pr_out
            return _cute_output(q, k, v, self.scale, recipe=self.recipe, threshold=threshold)
        if self.backend == "CUDNN":
            from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

            return cudnn_sdpa(q, k, v, runner=self.runner)
        raise ValueError(f"Unsupported H3 attention backend {self.backend}")


def create_h3_attention(config, *, num_heads, head_dim, layer_idx, module_name):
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
    return H3DenseAttention(config, backend, num_heads, head_dim, layer_idx, params)
