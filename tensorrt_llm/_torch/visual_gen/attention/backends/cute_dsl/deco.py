# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeCo-Attention for VisualGen diffusion attention.

The CuTe DSL kernels take BF16 Q in [B, SQ, H, 128] layout and K/V in [B, SK, Hkv, 128]
layout. Each call must pass ``token_tags``. Cross-attention must also pass ``kv_token_tags``.
Explicit cross-attention layers send key padding masks to VANILLA to preserve holes.
Other calls read the mask as one valid prefix per sample. A layer with
grouped K/V heads passes its K/V heads as they are: the kernels read the K/V head of each
Q head in place.

forward_with_lse also returns the FP32 log-sum-exp [B, H, SQ] in natural log for Ring and
Attention2D merges. The kernels write log2 units in [B, SQ, H] order. With Q/K smoothing,
that LSE reflects centered K, so the backend adds q k_mean^T / sqrt(D). A delegated call
computes LSE from FP32 scores. Ring rejects key_padding_mask on sharded self-attention and
Attention2D rejects key_padding_mask on all calls, so remote K/V blocks never receive a
rank-local padding mask.

Tagged Q/K Grams weight the mean outer products of sampled visual rows by 0.7
and those of all other valid rows pooled together by the remaining weight. A single valid
group gets full weight. Scalar ``Modality`` tags represent one modality and sample uniformly.
Warm up each kernel configuration before CUDA graph capture.
"""

import math
from typing import Any

import torch

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import _deco_eligibility
from tensorrt_llm._torch.visual_gen.utils import Modality, kernel_tags, validate_kernel_tags
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

from .....attention.backends.interface import PredefinedAttentionMask
from ..interface import AttentionBackend, AttentionTensorLayout
from ..vanilla import VanillaAttention

_deco_import_error: BaseException | None = None
try:
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention
except (ImportError, OSError) as e:
    deco_attention = None
    _deco_import_error = e

# Performance thresholds, including preparation. Short text refiners stay on VANILLA.
MIN_SEQ_LEN = _deco_eligibility.SELF_ATTENTION_MIN_SEQ_LEN
MIN_CROSS_SEQ_LEN = _deco_eligibility.CROSS_ATTENTION_MIN_SEQ_LEN
# Query rows and FP32 score budget (256 MiB) per chunk of a delegated LSE.
LSE_CHUNK_ROWS = 1024
LSE_CHUNK_SCORES = 1 << 26


def supported_v_dtypes() -> tuple[str, ...]:
    """Return the PV formats available on the current GPU."""
    if deco_attention is None:
        return ()
    try:
        return deco_attention.pv_formats()
    except NotImplementedError:
        return ()


def supported_qk_dtypes() -> tuple[str, ...]:
    """Return the QK formats available on the current GPU."""
    if deco_attention is None:
        return ()
    try:
        return deco_attention.qk_formats()
    except NotImplementedError:
        return ()


class DeCoAttention(AttentionBackend):
    """Run supported attention calls on DeCo and delegate other calls to VANILLA."""

    def __init__(
        self,
        layer_idx: int = 0,
        num_heads: int = 8,
        head_dim: int = 128,
        num_kv_heads: int | None = None,
        dtype: torch.dtype | None = None,
        quant_attention_config: DeCoQuantAttentionConfig | None = None,
        is_cross_attention: bool = False,
        **kwargs,
    ):
        if deco_attention is None:
            raise ImportError(
                f"DeCo-Attention kernels are not available. Import error: {_deco_import_error}"
            ) from _deco_import_error
        if not isinstance(quant_attention_config, DeCoQuantAttentionConfig):
            raise ValueError(
                "DeCoAttention needs a DeCoQuantAttentionConfig (algorithm='deco_attention') as "
                "quant_attention_config."
            )
        num_kv_heads = num_kv_heads or num_heads
        v_dtypes = supported_v_dtypes()
        if not v_dtypes:
            raise ValueError(
                "DeCo-Attention has kernels for SM100, SM103, SM107 and SM120 GPUs only."
            )
        v_dtype = quant_attention_config.v_dtype
        if v_dtype not in v_dtypes:
            raise ValueError(
                f"DeCo-Attention has no kernel for v_dtype={v_dtype!r} on this GPU, whose "
                f"kernels take v_dtype in {v_dtypes}."
            )
        qk_dtypes = supported_qk_dtypes()
        qk_dtype = quant_attention_config.qk_dtype
        if qk_dtype not in qk_dtypes:
            raise ValueError(
                f"DeCo-Attention has no kernel for qk_dtype={qk_dtype!r} on this GPU, whose "
                f"kernels take qk_dtype in {qk_dtypes}."
            )
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.dtype = dtype
        self.quant_attention_config = quant_attention_config
        self.is_cross_attention = is_cross_attention
        self._rank = deco_attention.rank_pair(
            (quant_attention_config.q_channels, quant_attention_config.k_channels),
            qk=qk_dtype,
        )

        kernel_head_dim = deco_attention.constants.HEAD_DIM
        self._has_kernel_geometry = head_dim == kernel_head_dim and num_heads % num_kv_heads == 0
        if not self._has_kernel_geometry:
            logger.warning_once(
                f"DeCo-Attention runs the attention layers with head_dim {head_dim}, {num_heads} "
                f"Q heads and {num_kv_heads} K/V heads unquantized on VANILLA (first seen in "
                f"layer {layer_idx}); its kernels take head_dim {kernel_head_dim} and a Q head "
                "count that is a multiple of the K/V head count.",
                key=f"deco_attention_geometry_{head_dim}_{num_heads}_{num_kv_heads}",
            )
        self._noted_unquantized = False
        self._vanilla = VanillaAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            dtype=dtype,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Return attention over Q [B, SQ, H, D] and K/V [B, SK, Hkv, D] in [B, SQ, H, D] layout."""
        return self._forward(q, k, v, **kwargs)[0]

    def forward_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the output of forward and the FP32 log-sum-exp [B, H, SQ] of its rows in natural log.

        A query row past the valid query length, or a row without a valid key, gets -inf; its output is zero.
        """
        return self._forward(q, k, v, with_lse=True, **kwargs)

    def _forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        with_lse: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the output and, with with_lse, the LSE of forward_with_lse."""
        raw_token_tags = kwargs.get("token_tags")
        raw_kv_token_tags = kwargs.get("kv_token_tags")
        # Validate tags eagerly (even when delegating), and defer scalar-to-tensor tag resolution
        # to _launch (outside torch.compile) so modality_tags hits its cache.
        validate_kernel_tags(
            raw_token_tags,
            raw_kv_token_tags,
            q.shape[1],
            k.shape[1],
            cross_attention=self.is_cross_attention,
        )
        key_padding_mask = kwargs.get("key_padding_mask")
        if key_padding_mask is not None and key_padding_mask.shape != k.shape[:2]:
            raise ValueError(
                f"key_padding_mask must have shape {tuple(k.shape[:2])}, got "
                f"{tuple(key_padding_mask.shape)}."
            )

        if self._has_kernel_geometry:
            attention_mask = kwargs.get("attention_mask", PredefinedAttentionMask.FULL)
            reason = self._fallback_reason(q, k, v, attention_mask, key_padding_mask)
            if reason is None:
                return self._launch(
                    q, k, v, key_padding_mask, raw_token_tags, raw_kv_token_tags, with_lse
                )
            if not self._noted_unquantized:
                self._note_unquantized(reason)
        if q.is_cuda and not torch.compiler.is_compiling():
            assert deco_attention is not None
            deco_attention.capture_graph(q.device)
        return self._delegate(q, k, v, with_lse, **kwargs)

    def _shares_qk_sequence(self, q: torch.Tensor, k: torch.Tensor, kv_token_tags: object) -> bool:
        """Only rows of the same sequence share modality tags and padding."""
        return not self.is_cross_attention and q.shape[1] == k.shape[1] and kv_token_tags is None

    def _fallback_reason(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: Any,
        key_padding_mask: torch.Tensor | None,
    ) -> str | None:
        reason = _deco_eligibility.ineligible_reason(
            q,
            k,
            v,
            quantize_min_seq_len=MIN_SEQ_LEN,
            cross_min_seq_len=MIN_CROSS_SEQ_LEN,
            allow_cross_and_gqa=True,
            is_cross_attention=self.is_cross_attention,
            key_padding_mask=key_padding_mask,
        )
        if reason is not None:
            return reason
        if attention_mask != PredefinedAttentionMask.FULL:
            return "an attention mask"
        return None

    def _delegate(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, with_lse: bool, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run VANILLA in HND layout; with with_lse, also return the LSE of its rows (_scores_lse). Only packed
        self-attention masks query rows."""
        mask = kwargs.get("key_padding_mask")
        padded = None
        if mask is not None and k.shape[1] == v.shape[1]:
            valid = mask.to(device=q.device, dtype=torch.bool)
            lengths = valid.sum(dim=1, dtype=torch.int32)
            if not self.is_cross_attention:
                positions = torch.arange(k.shape[1], dtype=torch.int32, device=q.device)
                valid = positions < lengths[:, None]
            kwargs["key_padding_mask"] = valid
            dropped = ~valid[:, :, None, None]
            # A NaN in a padded key or value can propagate through SDPA even at zero weight.
            k = k.masked_fill(dropped, 0)
            v = v.masked_fill(dropped, 0)
            if self._shares_qk_sequence(q, k, kwargs.get("kv_token_tags")):
                padded = dropped
            else:
                padded = (lengths == 0)[:, None, None, None]
        out = self._vanilla.forward(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), **kwargs
        ).transpose(1, 2)
        lse = None
        if with_lse:
            lse = self._scores_lse(
                q, k, kwargs.get("key_padding_mask"), kwargs.get("attention_mask")
            )
            if padded is not None:
                lse = lse.masked_fill(padded[:, :, :, 0].transpose(1, 2), -math.inf)
        return (out if padded is None else out.masked_fill(padded, 0)), lse

    def _scores_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        valid: torch.Tensor | None,
        attention_mask: PredefinedAttentionMask | None,
    ) -> torch.Tensor:
        """Return the FP32 LSE [B, H, SQ] of q k^T / sqrt(D) over valid keys (valid [B, SK]).

        Applies causal masking under CAUSAL, computing FP32 scores in row chunks bounded by
        LSE_CHUNK_ROWS and LSE_CHUNK_SCORES.
        """
        groups = q.shape[2] // k.shape[2]
        kf = k.transpose(1, 2).float().repeat_interleave(groups, dim=1)
        scale = 1.0 / math.sqrt(q.shape[3])
        lse = torch.empty(q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32, device=q.device)
        keys = torch.arange(k.shape[1], device=q.device)
        scores_per_row = q.shape[0] * q.shape[2] * k.shape[1]
        chunk_rows = max(1, min(LSE_CHUNK_ROWS, LSE_CHUNK_SCORES // max(1, scores_per_row)))
        for r0 in range(0, q.shape[1], chunk_rows):
            r1 = min(r0 + chunk_rows, q.shape[1])
            scores = q[:, r0:r1].transpose(1, 2).float() @ kf.transpose(2, 3) * scale
            if valid is not None:
                scores.masked_fill_(~valid[:, None, None, :], -math.inf)
            if attention_mask == PredefinedAttentionMask.CAUSAL:
                rows = torch.arange(r0, r1, device=q.device)
                scores.masked_fill_(keys[None, :] > rows[:, None], -math.inf)
            lse[:, :, r0:r1] = scores.logsumexp(dim=-1)
        return lse

    @torch.compiler.disable
    def _launch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        token_tags: Modality | torch.Tensor | None,
        kv_token_tags: Modality | torch.Tensor | None,
        with_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepare operands and launch attention outside the compiled caller; with with_lse, also return the LSE of
        forward_with_lse."""
        kernels = deco_attention
        assert kernels is not None
        config = self.quant_attention_config
        q_tags, k_tags = kernel_tags(
            token_tags,
            kv_token_tags,
            q.shape[1],
            k.shape[1],
            q.device,
            cross_attention=self.is_cross_attention,
        )
        res = kernels.run_attention(
            q,
            k,
            v,
            pv=config.v_dtype,
            qk=config.qk_dtype,
            rank=self._rank,
            bases=config.basis,
            q_sample_rate=config.q_sample_rate,
            k_sample_rate=config.k_sample_rate,
            key_padding_mask=key_padding_mask,
            token_tags=q_tags,
            kv_token_tags=k_tags,
            shared_sequence=self._shares_qk_sequence(q, k, k_tags),
            with_lse=with_lse,
        )
        return res if with_lse else (res, None)

    @torch.compiler.disable
    def _note_unquantized(self, reason: str) -> None:
        self._noted_unquantized = True
        logger.warning_once(
            f"DeCo-Attention runs attention unquantized on VANILLA because of {reason} (first "
            f"seen in layer {self.layer_idx}).",
            key=f"deco_attention_unquantized_{reason}",
        )

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        return AttentionTensorLayout.NHD

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return False

    @classmethod
    def support_lse(cls) -> bool:
        return True

    @classmethod
    def support_key_padding_mask(cls) -> bool:
        return True

    @classmethod
    def requires_trailing_padding(cls) -> bool:
        return True
