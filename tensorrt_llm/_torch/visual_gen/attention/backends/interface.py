# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Visual Generation Attention Backend Interface

Defines shared types, enums, and the abstract base class for attention backends.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

import torch

if TYPE_CHECKING:
    from ...cache import PagedKVTables


@torch.compiler.disable
def is_fused_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether Q, K, and V are gap-free slices from one fused-QKV buffer.

    At TRTLLM/VisualGen, Attention.get_qkv() at QKVMode.FUSE_QKV produces this type of buffer,
    where one qkv_proj output is split along the last dim.
    """
    if q.dim() != 4 or k.shape != v.shape or q.shape[3] != k.shape[3]:
        return False
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    storage_ptr = q.untyped_storage().data_ptr()
    if any(x.untyped_storage().data_ptr() != storage_ptr for x in (k, v)):
        return False

    b, s, h_q, d = q.shape
    h_kv = k.shape[2]
    q_dim, kv_dim = h_q * d, h_kv * d
    total = q_dim + 2 * kv_dim

    # Heads packed within each slice, and one shared row pitch across all three.
    for x, h in ((q, h_q), (k, h_kv), (v, h_kv)):
        if x.shape[:3] != (b, s, h):
            return False
        if x.stride() != (s * total, total, d, 1):
            return False

    base = q.storage_offset()
    return k.storage_offset() == base + q_dim and v.storage_offset() == base + q_dim + kv_dim


@torch.compiler.disable
def as_fused_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Zero-copy [B, S, q_dim + 2 * kv_dim] view of the parent QKV buffer."""
    b, s, h_q, d = q.shape
    total = (h_q + 2 * k.shape[2]) * d
    return torch.as_strided(q, (b, s, total), (s * total, total, 1), q.storage_offset())


class AttentionTensorLayout(str, Enum):
    """
    Tensor layout for attention backend input/output.

    Backends declare their preferred layout so the attention module
    can reshape tensors optimally before calling the backend.
    """

    NHD = "NHD"  # [B, S, H, D] - batch, seq, heads, dim
    HND = "HND"  # [B, H, S, D] - batch, heads, seq, dim


class AttentionBackend(ABC):
    """Contract for all visual-gen attention backends.

    Every backend must implement ``forward`` and declare a ``preferred_layout``.
    Backends pick the kwargs they need from the caller and ignore the rest
    via ``**kwargs``.
    """

    num_heads: int
    head_dim: int

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return self.forward(*args, **kwargs)

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Attention over ``q``, ``k``, ``v`` in the backend's ``preferred_layout``.

        Keyword contract shared by every backend (unknown keywords are ignored):

        * ``batch_size``, ``seq_len``, ``seq_len_kv``: the batch and the query and
          key row counts, padding included, as the Attention module derives them from
          the tensor shapes.
        * ``attention_mask``: the mask type, if the backend takes one.
        * ``key_padding_mask``: a bool tensor ``[B, S_kv]``, True where a key row holds a
          token; the other keys get no attention weight. Honoured by backends whose
          ``support_key_padding_mask()`` is true; one whose ``requires_trailing_padding()``
          is true reads it as one valid prefix per sample. Explicit DeCo cross-attention
          layers preserve arbitrary key masks on VANILLA. They keep all queries valid.
        * ``valid_seq_len``: a host integer, the number of leading rows that hold tokens.
          Backends whose ``support_valid_seq_len()`` is true attend the keys of that prefix
          only and return zeros in the rows after it; TRTLLM does so on calls that also
          pass ``discard_padded_queries=True``.
        * ``token_tags``: an integer tensor ``[S]``, one layout for the batch, with the
          modality of every row of a packed multimodal sequence: 0 video or image,
          positive text or audio, negative a row that holds a token in no sample. A row
          that ``key_padding_mask`` or ``valid_seq_len`` excludes is padding whatever its
          tag. Advisory: a backend that samples tokens by modality reads it.
        * ``kv_token_tags``: an integer tensor ``[S_kv]`` for keys in the same format.
          Packed self-attention shares ``token_tags`` and padding across Q and K.
          In cross-attention or with ``kv_token_tags``, ``token_tags`` labels only Q
          and ``key_padding_mask`` marks only keys. DeCo samples each untagged side uniformly.
        * ``kv``: a ``ForwardPlan`` from a ``RolloutKVCacheInterface``; only backends
          whose ``support_kv_cache()`` is true accept it. ``k``/``v`` are then this
          call's new tokens, staged into the cache and attended together with what the
          cache holds before them, full within a causal block and causal across causal
          blocks. ``kv.num_tokens`` counts the real tokens of all ranks; rows past it
          are padding added so the sequence splits evenly across ranks, neither
          written to the cache nor attended, and they come back zero.

        Under CUDA graphs a captured forward over a cache depends on ``kv.graph_key``
        besides the tensor shapes: it holds the host values baked into the capture, so
        a graph runner must key on it. The cache's own state (table, lengths, slot ids)
        lives in device tensors rewritten in place by ``commit``, so commits need no
        recapture and are not part of the key.
        """

    @property
    @abstractmethod
    def preferred_layout(self) -> AttentionTensorLayout: ...

    def forward_head_group(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Run dense attention on a subset of local heads in this backend's preferred layout."""
        return self.forward(q=q, k=k, v=v, **kwargs)

    def forward_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attention output and its softmax log-sum-exp.

        The LSE is float32 [B, H, S] in natural log, S being the query length; Attention2D and
        Ring merge partial outputs with it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support LSE output. "
            "Override forward_with_lse() or check support_lse() before calling."
        )

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return False

    def accepts_static_fp8_io(self) -> bool:
        """Whether ``forward`` takes an e4m3 ``q`` with a static ``q_descale`` and writes e4m3
        output with ``out_inv_scale`` (the inverse dequant scale of the consumer's input)."""
        return False

    def accepts_fp8_qkv(self, fp8_output: bool = False, return_lse: bool = False) -> bool:
        """Whether ``forward_fp8`` serves per-tensor e4m3 Q/K/V with the softmax scale in Q/K.

        With ``fp8_output``, whether it also returns an e4m3 output when given ``out_scale``;
        with ``return_lse``, whether it also returns the LSE when asked for it.
        """
        return False

    def fp8_v_amax(self, qkv: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor | None:
        """|V| maximum that sets the V quantization scale of packed QKV [T, 3*H*D].

        ``None`` lets the quantizer use the local maximum; sequence-parallel backends return the
        maximum over the group so every rank quantizes V with one scale.
        """
        return None

    def defer_fp8_rescale(self, enabled: bool) -> bool:
        """Let ``forward_fp8`` calls with ``defer_rescale`` defer the output rescale (lossy; a
        caller opts in); returns whether it is deferred. Wrappers forward this to their inner
        backend."""
        return False

    def reduce_fp8_amax(self, amax: torch.Tensor) -> torch.Tensor:
        """Maximum of a per-rank |V| maximum over the ranks whose V this backend combines.

        Wrappers that gather V across ranks of their own (Attention2D) reduce over them; an outer
        wrapper (Ulysses) calls this on its inner backend after its own reduction.
        """
        return amax

    def forward_fp8(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_descale: torch.Tensor,
        batch_size: int,
        seq_len: int,
        out_scale: torch.Tensor | None = None,
        defer_rescale: bool = False,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attention on e4m3 Q/K/V [B, S, H, D] quantized with the softmax scale folded into Q/K.

        Q and K carry ``x * sqrt(softmax_scale * log2(e))`` and V carries ``x / v_descale``.
        Returns [B, S, H, D] in BF16, or e4m3 quantized with ``out_scale`` (the dequant scale of
        the consumer's input) when given. With ``defer_rescale``, the output rescale is deferred
        if ``defer_fp8_rescale(True)`` enabled it. Only called when ``accepts_fp8_qkv()`` is True.

        With ``return_lse`` (only when ``accepts_fp8_qkv(return_lse=True)``), K/V may have a
        length S_kv of their own, the output is BF16, and the float32 LSE [B, H, S] in natural
        log (as ``forward_with_lse``) is returned with it.
        """
        raise NotImplementedError(f"{type(self).__name__} does not accept FP8 Q/K/V.")

    @classmethod
    def support_key_padding_mask(cls) -> bool:
        """Whether ``forward`` honours ``key_padding_mask`` on dense attention. A backend
        that does not drops the keyword through ``**kwargs`` and attends the padding.

        A model asks this and the two capabilities below of the backend class of its config
        before it builds its layers (``get_padding_support``)."""
        return False

    @classmethod
    def requires_trailing_padding(cls) -> bool:
        """Whether ``forward`` reads a ``key_padding_mask`` as one valid prefix per sample,
        so that the padding of every sample must follow its tokens."""
        return False

    @classmethod
    def support_valid_seq_len(cls) -> bool:
        """Whether ``forward`` honours ``valid_seq_len`` on dense self-attention."""
        return False

    @classmethod
    def support_lse(cls) -> bool:
        """Whether the backend supports returning the softmax log-sum-exp (LSE) of the attention weights."""
        return False

    def support_kv_cache(self) -> bool:
        """Whether ``forward`` accepts a ``ForwardPlan`` over a ``RolloutKVCacheInterface``
        as ``kv``. A backend without support would silently drop the keyword through
        ``**kwargs``, so callers must check before passing one."""
        return False

    def support_kv_cache_page_size(
        self, tokens_per_page: int, dtype: Optional[torch.dtype] = None
    ) -> bool:
        """Whether ``forward`` can attend over a ``PagedRolloutKVCache`` with
        ``tokens_per_page``-token pages holding ``dtype`` K/V (default: the backend's
        dtype) on the current GPU. A caller sizing a cache asks this before building it;
        ``forward`` refuses an unsupported cache either way."""
        return self.support_kv_cache()

    def forward_paged_kv(
        self, q: torch.Tensor, kv_pool: torch.Tensor, tables: "PagedKVTables"
    ) -> torch.Tensor:
        """Full attention of fixed-length query sequences over paged K/V, for backends whose
        ``support_kv_cache()`` is true.

        Args:
            q: ``[B, S, H, D]``, sequence ``b`` of ``S`` queries.
            kv_pool: one layer's pool ``[num_pages, 2, H_kv, page_size, D]``; plane 0 is K,
                plane 1 is V.
            tables: sequence ``b`` attends to the first ``tables.seq_lens_kv[b]`` tokens of
                the pages ``tables.page_table[b]`` lists, in order.

        Returns:
            ``[B, S, H, D]``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not attend to paged K/V.")
