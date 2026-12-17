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
layout. Cross-attention can take token_tags [SQ] for Q and kv_token_tags [SK] for K.
Explicit cross-attention layers send key padding masks to VANILLA to preserve holes.
Other calls read the mask as one valid prefix per sample. A layer with
grouped K/V heads passes its K/V heads as they are: the kernels read the K/V head of each
Q head in place.

Block-causal rollouts use full attention over each block's visible pages. The cache
keeps BF16 K/V and DeCo prepares the operands for each block from its own page list.

Tagged Q/K Grams weight the mean outer products of sampled visual rows by 0.7
and those of all valid text/audio rows by the remaining weight. A single valid group gets
full weight. Untagged inputs use uniform sampling. Warm up each kernel configuration before
CUDA graph capture.
"""

from typing import Any

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

from .....attention.backends.interface import PredefinedAttentionMask
from ....cache import ForwardPlan, PagedKVTables
from ..interface import AttentionBackend, AttentionTensorLayout
from ..paged_rollout import forward_over_paged_rollout, validate_paged_query
from ..vanilla import VanillaAttention

_deco_import_error: BaseException | None = None
try:
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention
except (ImportError, OSError) as e:
    deco_attention = None
    _deco_import_error = e

# Performance thresholds, including preparation. Short text refiners stay on VANILLA.
MIN_SEQ_LEN = 8192
MIN_CROSS_SEQ_LEN = 2048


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


def _as_kernel_input(x: torch.Tensor) -> torch.Tensor:
    """Keep aligned contiguous tensors and strided views into fused QKV projections."""
    assert deco_attention is not None
    aligned = x.data_ptr() % deco_attention.TENSOR_ALIGNMENT == 0
    if aligned and (x.is_contiguous() or deco_attention.token_rows(x)):
        return x
    # contiguous() would keep an already-contiguous view with a misaligned address.
    return x.clone(memory_format=torch.contiguous_format)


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
        *,
        kv: ForwardPlan | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Return attention over Q [B, SQ, H, D] and K/V [B, SK, Hkv, D] in [B, SQ, H, D] layout."""
        key_padding_mask = kwargs.get("key_padding_mask")
        attention_mask = kwargs.get("attention_mask", PredefinedAttentionMask.FULL)
        if kv is not None:
            # The short-query fallback only sees the staged rows and would drop the history.
            if key_padding_mask is not None:
                raise NotImplementedError("Paged DeCo does not support key_padding_mask.")
            if kwargs.get("token_tags") is not None or kwargs.get("kv_token_tags") is not None:
                raise NotImplementedError(
                    "Paged DeCo does not support token_tags or kv_token_tags."
                )
            return forward_over_paged_rollout(self, self.layer_idx, q, k, v, kv, attention_mask)
        if key_padding_mask is not None and key_padding_mask.shape != k.shape[:2]:
            raise ValueError(
                f"key_padding_mask must have shape {tuple(k.shape[:2])}, got "
                f"{tuple(key_padding_mask.shape)}."
            )

        if self._has_kernel_geometry:
            reason = self._fallback_reason(q, k, v, attention_mask, key_padding_mask)
            if reason is None:
                token_tags, kv_token_tags = kwargs.get("token_tags"), kwargs.get("kv_token_tags")
                return self._launch(q, k, v, key_padding_mask, token_tags, kv_token_tags)
            if not self._noted_unquantized:
                self._note_unquantized(reason)
        if q.is_cuda and not torch.compiler.is_compiling():
            assert deco_attention is not None
            deco_attention.capture_graph(q.device)
        return self._delegate(q, k, v, **kwargs)

    def support_kv_cache(self) -> bool:
        return self._has_kernel_geometry and self.dtype in (None, torch.bfloat16)

    def support_kv_cache_page_size(
        self, tokens_per_page: int, dtype: torch.dtype | None = None
    ) -> bool:
        return (
            self.support_kv_cache()
            and deco_attention is not None
            and tokens_per_page in deco_attention.PAGE_SIZES
            and dtype in (None, torch.bfloat16)
        )

    @torch.compiler.disable
    def forward_paged_kv(
        self, q: torch.Tensor, kv_pool: torch.Tensor, tables: PagedKVTables
    ) -> torch.Tensor:
        """Size the workspace from page capacity so lengths may change on graph replay."""
        validate_paged_query(self, q, kv_pool)
        if kv_pool.ndim != 5 or kv_pool.shape[2] != self.num_kv_heads:
            raise ValueError(f"kv_pool must have shape [pages, 2, {self.num_kv_heads}, P, 128].")
        if not self.support_kv_cache_page_size(kv_pool.shape[3], q.dtype):
            raise NotImplementedError("Paged DeCo needs BF16 inputs and a supported page size.")
        if tables.page_table.ndim != 2 or tables.page_table.shape[0] != q.shape[0]:
            raise ValueError("page_table must have shape [batch, max_pages].")
        kernels = deco_attention
        assert kernels is not None
        kernels.capture_graph(q.device)
        q = _as_kernel_input(q)
        batch_size, seq_len, num_heads, _ = q.shape
        config = self.quant_attention_config
        with torch.cuda.device(q.device):
            num_bytes = kernels.paged_workspace_size(
                batch_size,
                seq_len,
                num_heads,
                kv_pool.shape[2],
                tables.page_table.shape[1],
                kv_pool.shape[3],
                q.device,
                config.v_dtype,
                self._rank,
                bases=config.basis,
                qk=config.qk_dtype,
                qk_smoothing=config.qk_smoothing,
            )
            workspace = torch.empty(num_bytes, dtype=torch.uint8, device=q.device)
            operands = kernels.prepare_paged(
                q,
                kv_pool,
                tables.page_table,
                tables.seq_lens_kv,
                workspace,
                config.v_dtype,
                self._rank,
                bases=config.basis,
                qk=config.qk_dtype,
                qk_smoothing=config.qk_smoothing,
                q_rate=config.q_sample_rate,
                k_rate=config.k_sample_rate,
                min_rows=config.min_sample_rows,
            )
            return kernels.attention(operands, torch.empty_like(q))

    def _shares_qk_sequence(
        self, q: torch.Tensor, k: torch.Tensor, kv_token_tags: torch.Tensor | None
    ) -> bool:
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
        if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2] % k.shape[2]:
            return "q, k and v of mismatched shapes"
        if self.is_cross_attention and key_padding_mask is not None:
            return "a cross-attention key mask without a guaranteed valid prefix"
        if not q.is_cuda:
            return "inputs that are not on a CUDA device"
        if q.numel() == 0 or k.numel() == 0:
            return "empty inputs"
        sq, sk = q.shape[1], k.shape[1]
        min_length = MIN_CROSS_SEQ_LEN if self.is_cross_attention or sq != sk else MIN_SEQ_LEN
        if min(sq, sk) < min_length:
            return f"a sequence shorter than the {min_length}-row dispatch threshold"
        if not q.dtype == k.dtype == v.dtype == torch.bfloat16:
            dtypes = sorted({str(x.dtype) for x in (q, k, v)} - {"torch.bfloat16"})
            return f"{' and '.join(dtypes)} inputs"
        if attention_mask != PredefinedAttentionMask.FULL:
            return "an attention mask"
        return None

    def _delegate(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Run VANILLA in HND layout. Only packed self-attention masks query rows."""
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
        return out if padded is None else out.masked_fill(padded, 0)

    @torch.compiler.disable
    def _launch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        token_tags: torch.Tensor | None,
        kv_token_tags: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prepare operands and launch attention outside the compiled caller."""
        kernels = deco_attention
        assert kernels is not None
        kernels.capture_graph(q.device)
        batch_size, seq_len, num_heads, _ = q.shape
        if token_tags is not None and token_tags.numel() != seq_len:
            raise ValueError(
                f"DeCo-Attention got {token_tags.numel()} query token tags for {seq_len} queries."
            )
        if kv_token_tags is not None and kv_token_tags.numel() != k.shape[1]:
            raise ValueError(
                f"DeCo-Attention got {kv_token_tags.numel()} key token tags for {k.shape[1]} keys."
            )
        shared_sequence = self._shares_qk_sequence(q, k, kv_token_tags)
        if not shared_sequence and token_tags is not None and kv_token_tags is None:
            # The Gram helper shares tags by default. Zero tags sample K uniformly.
            kv_token_tags = torch.zeros(k.shape[1], dtype=torch.int32, device=q.device)
        valid_lengths = None
        if key_padding_mask is not None:
            valid_lengths = key_padding_mask.to(device=q.device, dtype=torch.bool).sum(
                dim=1, dtype=torch.int32
            )

        # The kernels take grouped K/V heads as they are: Q head i attends K/V head
        # i // (num_heads // num_kv_heads).
        q, k, v = map(_as_kernel_input, (q, k, v))
        config = self.quant_attention_config
        rows, grams, k_mean = kernels.smoothing_basis_inputs(
            q,
            k,
            self._rank,
            key_padding_mask,
            valid_lengths,
            token_tags,
            q_rate=config.q_sample_rate,
            k_rate=config.k_sample_rate,
            min_rows=config.min_sample_rows,
            qk=config.qk_dtype,
            qk_smoothing=config.qk_smoothing,
            kv_token_tags=kv_token_tags,
        )
        with torch.cuda.device(q.device):
            num_bytes = kernels.workspace_size(
                batch_size,
                seq_len,
                num_heads,
                q.device,
                config.v_dtype,
                self._rank,
                bases=config.basis,
                qk=config.qk_dtype,
                qk_smoothing=config.qk_smoothing,
                seq_len_kv=k.shape[1],
            )
            workspace = torch.empty(num_bytes, dtype=torch.uint8, device=q.device)
            operands = kernels.prepare(
                q,
                k,
                v,
                workspace,
                config.v_dtype,
                self._rank,
                rows=rows,
                grams=grams,
                valid_seq_lens=valid_lengths if shared_sequence else None,
                bases=config.basis,
                qk=config.qk_dtype,
                qk_smoothing=config.qk_smoothing,
                k_mean=k_mean,
                valid_kv_lens=None if shared_sequence else valid_lengths,
            )
            return kernels.attention(operands, torch.empty_like(q))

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
    def support_key_padding_mask(cls) -> bool:
        return True

    @classmethod
    def requires_trailing_padding(cls) -> bool:
        return True
