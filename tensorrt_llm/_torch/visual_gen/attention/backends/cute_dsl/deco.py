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
"""DeCo-Attention for VisualGen diffusion self-attention.

The CuTe DSL kernels take BF16 Q/K/V in [B, S, H, 128] layout. VisualGen routes
cross-attention layers to VANILLA. Self-attention interprets a key padding mask as
one valid prefix per sample, including GQA layers that delegate to VANILLA.

Tagged Q/K Grams weight the mean outer products of sampled visual rows by visual_weight
and those of all valid text/audio rows by the remaining weight. A single valid group gets
full weight. Untagged inputs use uniform sampling. Warm up each kernel configuration before
CUDA graph capture.
"""

from typing import Any

import torch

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

# Self-attention over fewer rows runs on VANILLA, such as the text of a token refiner.
MIN_SEQ_LEN = 8192


def supported_v_dtypes() -> tuple[str, ...]:
    """Return the PV formats available on the current GPU."""
    if deco_attention is None:
        return ()
    try:
        return deco_attention.pv_formats()
    except NotImplementedError:
        return ()


def _compensation_rank(config: DeCoQuantAttentionConfig) -> tuple[int, int]:
    assert deco_attention is not None
    default_rank = deco_attention.default_rank()
    max_channels = deco_attention.max_comp_channels()
    q_channels = default_rank if config.q_channels is None else config.q_channels
    k_channels = default_rank if config.k_channels is None else config.k_channels
    if q_channels + k_channels > max_channels:
        raise ValueError(
            f"DeCo-Attention has {max_channels} compensation channels on this GPU; an unset "
            f"term takes {default_rank}. Got q_channels={config.q_channels} and "
            f"k_channels={config.k_channels}."
        )
    return q_channels, k_channels


def _valid_prefix(lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    positions = torch.arange(seq_len, dtype=torch.int32, device=lengths.device)
    return positions < lengths[:, None]


def _as_kernel_input(x: torch.Tensor) -> torch.Tensor:
    """Keep aligned contiguous tensors and strided views into fused QKV projections."""
    assert deco_attention is not None
    aligned = x.data_ptr() % deco_attention.TENSOR_ALIGNMENT == 0
    if aligned and (x.is_contiguous() or deco_attention.token_rows(x)):
        return x
    # contiguous() would keep an already-contiguous view with a misaligned address.
    return x.clone(memory_format=torch.contiguous_format)


class DeCoAttention(AttentionBackend):
    """Run supported self-attention calls on DeCo and delegate other calls to VANILLA."""

    def __init__(
        self,
        layer_idx: int = 0,
        num_heads: int = 8,
        head_dim: int = 128,
        num_kv_heads: int | None = None,
        dtype: torch.dtype | None = None,
        quant_attention_config: DeCoQuantAttentionConfig | None = None,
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
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.dtype = dtype
        self.quant_attention_config = quant_attention_config
        self._rank = _compensation_rank(quant_attention_config)

        kernel_head_dim = deco_attention.constants.HEAD_DIM
        self._has_kernel_geometry = head_dim == kernel_head_dim and num_kv_heads == num_heads
        if not self._has_kernel_geometry:
            logger.warning_once(
                f"DeCo-Attention runs the attention layers with head_dim {head_dim}, {num_heads} "
                f"Q heads and {num_kv_heads} K/V heads unquantized on VANILLA (first seen in "
                f"layer {layer_idx}); its kernels take head_dim {kernel_head_dim} and as many "
                "K/V heads as Q heads.",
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
        """Return attention over Q/K/V in [B, S, H, D] layout."""
        key_padding_mask = kwargs.get("key_padding_mask")
        if key_padding_mask is not None and key_padding_mask.shape != k.shape[:2]:
            raise ValueError(
                f"key_padding_mask must have shape {tuple(k.shape[:2])}, got "
                f"{tuple(key_padding_mask.shape)}."
            )

        if self._has_kernel_geometry:
            attention_mask = kwargs.get("attention_mask", PredefinedAttentionMask.FULL)
            reason = self._fallback_reason(q, k, v, attention_mask)
            if reason is None:
                return self._launch(q, k, v, key_padding_mask, kwargs.get("token_tags"))
            if not self._noted_unquantized:
                self._note_unquantized(reason)
        if q.is_cuda and not torch.compiler.is_compiling():
            assert deco_attention is not None
            deco_attention.inputs._capture_graph(q.device)
        if key_padding_mask is not None:
            kwargs["key_padding_mask"] = key_padding_mask.to(device=q.device, dtype=torch.bool)
        return self._delegate(q, k, v, **kwargs)

    @staticmethod
    def _fallback_reason(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: Any
    ) -> str | None:
        if not (q.shape == k.shape == v.shape):
            return "cross-attention (q and k of different shapes)"
        if not q.is_cuda:
            return "inputs that are not on a CUDA device"
        if q.numel() == 0:
            return "empty inputs"
        if q.shape[1] < MIN_SEQ_LEN:
            return f"a sequence of {q.shape[1]} rows, under the {MIN_SEQ_LEN} the kernels take"
        if not q.dtype == k.dtype == v.dtype == torch.bfloat16:
            dtypes = sorted({str(x.dtype) for x in (q, k, v)} - {"torch.bfloat16"})
            return f"{' and '.join(dtypes)} inputs"
        if attention_mask != PredefinedAttentionMask.FULL:
            return "an attention mask"
        return None

    def _delegate(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Run VANILLA in its native HND layout and zero padded self-attention outputs."""
        mask = kwargs.get("key_padding_mask")
        padded = None
        if mask is not None and q.shape[1] == k.shape[1] == v.shape[1]:
            lengths = mask.sum(dim=1, dtype=torch.int32)
            valid = _valid_prefix(lengths, q.shape[1])
            kwargs["key_padding_mask"] = valid
            padded = ~valid[:, :, None, None]
            # A NaN in a padded key or value can propagate through SDPA even at zero weight.
            k = k.masked_fill(padded, 0)
            v = v.masked_fill(padded, 0)
        out = self._vanilla.forward(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), **kwargs
        ).transpose(1, 2)
        return out if padded is None else out.masked_fill(padded, 0)

    def _sample_budgets(self, seq_len: int) -> tuple[int, int, int | None]:
        """Return the Q and K sample budgets and the minimum of sampled rows of a sequence."""
        kernels = deco_attention
        assert kernels is not None
        config = self.quant_attention_config
        min_rows = config.min_sample_rows
        if min_rows is not None:
            min_rows = min(min_rows, seq_len)
        q_budget, k_budget = (
            min(seq_len, kernels.sample_count(seq_len, self._rank, rate, min_rows))
            for rate in (config.q_sample_rate, config.k_sample_rate)
        )
        return q_budget, k_budget, min_rows

    def _tagged_grams(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        token_tags: torch.Tensor,
        valid_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return the modality-weighted Q/K Grams of a tagged sequence."""
        kernels = deco_attention
        assert kernels is not None
        seq_len = q.shape[1]
        q_budget, k_budget, _ = self._sample_budgets(seq_len)
        valid = _valid_prefix(valid_lengths, seq_len) if valid_lengths is not None else None
        return kernels.modality_grams(
            q,
            k,
            token_tags,
            valid,
            q_rows=q_budget,
            k_rows=k_budget,
            visual_weight=self.quant_attention_config.visual_weight,
        )

    def _untagged_rows(
        self, seq_len: int, device: torch.device, mask: torch.Tensor | None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """Return the sampled rows of an untagged sequence, one draw or one per operand. None
        with native sampling: prepare draws its own rows and maps them into each valid prefix.
        """
        kernels = deco_attention
        assert kernels is not None
        config = self.quant_attention_config
        q_rate, k_rate = config.q_sample_rate, config.k_sample_rate
        if config.min_sample_rows is None and q_rate == k_rate == 1 / kernels.constants.SAMPLE_FRAC:
            return None
        q_budget, k_budget, min_rows = self._sample_budgets(seq_len)

        def draw(rate: float) -> torch.Tensor:
            # The sampler caches draws by the original mask's identity and version.
            return kernels.sample_rows(
                seq_len,
                device,
                rank=self._rank,
                tokens=mask,
                rate=rate,
                min_rows=min_rows,
                prefix=mask is not None,
            )

        rows = draw(q_rate)
        return rows if q_budget == k_budget else (rows, draw(k_rate))

    @torch.compiler.disable
    def _launch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        token_tags: torch.Tensor | None,
    ) -> torch.Tensor:
        """Prepare operands and launch attention outside the compiled caller."""
        kernels = deco_attention
        assert kernels is not None
        kernels.inputs._capture_graph(q.device)
        batch_size, seq_len, num_heads, _ = q.shape
        if token_tags is not None and token_tags.numel() != seq_len:
            raise ValueError(
                f"DeCo-Attention got {token_tags.numel()} token tags for a sequence of "
                f"{seq_len} tokens."
            )
        valid_lengths = None
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(device=q.device, dtype=torch.bool)
            valid_lengths = key_padding_mask.sum(dim=1, dtype=torch.int32)

        q, k, v = map(_as_kernel_input, (q, k, v))
        rows = grams = None
        if self._rank != (0, 0):
            if token_tags is not None:
                grams = self._tagged_grams(q, k, token_tags, valid_lengths)
            else:
                rows = self._untagged_rows(seq_len, q.device, key_padding_mask)
        config = self.quant_attention_config
        with torch.cuda.device(q.device):
            num_bytes = kernels.workspace_size(
                batch_size,
                seq_len,
                num_heads,
                q.device,
                config.v_dtype,
                self._rank,
                bases=config.basis,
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
                valid_seq_lens=valid_lengths,
                bases=config.basis,
            )
            return kernels.attention(operands, torch.empty_like(q))

    @torch.compiler.disable
    def _note_unquantized(self, reason: str) -> None:
        self._noted_unquantized = True
        logger.warning_once(
            f"DeCo-Attention runs attention unquantized on VANILLA because of {reason} (first "
            f"seen in layer {self.layer_idx}); its kernels take bfloat16 CUDA inputs of at least "
            f"{MIN_SEQ_LEN} rows of self-attention and padding, no other mask.",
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
