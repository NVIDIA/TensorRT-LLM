# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

try:
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter
except ImportError:
    AttentionMaskConverter = None

from .interface import (AttentionBackend, AttentionForwardArgs,
                        AttentionInputType, AttentionMask, AttentionMetadata,
                        PredefinedAttentionMask, merge_attention_forward_args)
from .sparse.params import SparseParams


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :,
                                  None, :, :].expand(batch, num_key_value_heads,
                                                     n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen,
                                 head_dim)


def generate_causal_mask(batch_size: int, target_length: int,
                         cache_position: torch.Tensor, device: torch.device):
    causal_mask = torch.arange(
        target_length,
        device=device).unsqueeze(0) <= cache_position.unsqueeze(-1)
    causal_mask = causal_mask.expand(batch_size, 1, -1, -1)

    return causal_mask


def generate_sliding_window_mask(batch_size: int, target_length: int,
                                 cache_position: torch.Tensor,
                                 device: torch.device,
                                 attention_window_size: int):
    attention_mask_1 = torch.arange(
        target_length,
        device=device).unsqueeze(0) <= cache_position.unsqueeze(-1)
    attention_mask_2 = torch.arange(target_length, device=device).unsqueeze(
        0) > cache_position.unsqueeze(-1) - attention_window_size
    attention_mask = attention_mask_1 & attention_mask_2
    attention_mask = attention_mask[None,
                                    None, :, :].expand(batch_size, 1, -1, -1)
    return attention_mask


class VanillaAttentionMetadata(AttentionMetadata):
    max_seq_len: int | None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.kv_layout = "NHD"
        self._layer_specific_cache_indices_manager: Optional[object] = None
        self._uses_layer_specific_cache_indices_cache: Optional[bool] = None

    def _uses_layer_specific_cache_indices(self, manager: object) -> bool:
        if (self._layer_specific_cache_indices_manager is manager
                and self._uses_layer_specific_cache_indices_cache is not None):
            return self._uses_layer_specific_cache_indices_cache
        if (getattr(manager, "is_vswa", False)
                or getattr(manager, "is_linear_attention", False)
                or getattr(manager, "num_pools", 1) > 1):
            result = True
        else:
            get_scale = getattr(manager, "get_layer_page_index_scale", None)
            attention_layer_ids = (
                layer_idx
                for layer_idx, layer_offset in manager.layer_offsets.items()
                if manager.num_kv_heads_per_layer[layer_offset] > 0)
            result = (callable(get_scale) and len(
                {get_scale(layer_idx)
                 for layer_idx in attention_layer_ids}) > 1)
        self._layer_specific_cache_indices_manager = manager
        self._uses_layer_specific_cache_indices_cache = result
        return self._uses_layer_specific_cache_indices_cache

    def prepare(self) -> None:
        super().prepare()
        manager = self.kv_cache_manager
        if manager is None:
            self.block_ids_per_seq = None
            return
        assert self.request_ids is not None
        # Metadata is shared across layers, so a layer-specific lookup must
        # happen when the attention layer executes.
        self.block_ids_per_seq = (
            None if self._uses_layer_specific_cache_indices(manager) else
            manager.get_batch_cache_indices(self.request_ids))


class VanillaAttention(AttentionBackend[VanillaAttentionMetadata]):

    Metadata = VanillaAttentionMetadata

    _access_type = {
        1: torch.int8,
        2: torch.int16,
        4: torch.int32,
        8: torch.int64
    }

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        quant_config: Optional[QuantConfig] = None,
        q_scaling: Optional[float] = None,
        sparse_params: Optional[SparseParams] = None,
        **kwargs,
    ):
        super().__init__(layer_idx,
                         num_heads,
                         head_dim,
                         num_kv_heads=num_kv_heads,
                         quant_config=quant_config,
                         **kwargs)
        self.sparse_params = sparse_params
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.q_scaling = q_scaling
        mla_params = kwargs.get("mla_params", None)
        self.is_mla_enable = mla_params is not None
        if self.is_mla_enable:
            self.kv_lora_rank = mla_params.kv_lora_rank
            self.qk_rope_head_dim = mla_params.qk_rope_head_dim
            self.qk_nope_head_dim = mla_params.qk_nope_head_dim
            self.v_head_dim = mla_params.v_head_dim

    @classmethod
    def support_mla(cls) -> bool:
        return True

    def _get_block_ids_per_seq(
            self, metadata: VanillaAttentionMetadata) -> list[list[int]]:
        if metadata.block_ids_per_seq is not None:
            return metadata.block_ids_per_seq
        assert metadata.kv_cache_manager is not None
        assert metadata.request_ids is not None
        return metadata.kv_cache_manager.get_batch_cache_indices(
            metadata.request_ids, layer_idx=self.layer_idx)

    def _single_request_sparse_attn_predict(
            self, q: torch.Tensor, k: Optional[torch.Tensor],
            v: Optional[torch.Tensor], kv_cache_tensor: torch.Tensor,
            metadata: AttentionMetadata, past_seen_token: int, sample_idx: int,
            **kwargs) -> tuple[Optional[torch.Tensor], int]:
        raise NotImplementedError

    def _single_request_sparse_kv_predict(
            self, q: Optional[torch.Tensor], k: Optional[torch.Tensor],
            v: Optional[torch.Tensor], metadata: AttentionMetadata,
            past_seen_token: int, sample_idx: int,
            **kwargs) -> tuple[Optional[torch.Tensor], int]:
        raise NotImplementedError

    @staticmethod
    def _gather_paged_kv(kv_cache_tensor, block_ids, kv_idx, num_tokens,
                         tokens_per_block):
        """Materialize the first ``num_tokens`` logical K (``kv_idx=0``) or V
        (``kv_idx=1``) tokens from the paged pool as a contiguous
        ``[num_tokens, num_kv_heads, head_dim]`` tensor (NHD view).

        A single block returns the contiguous view directly (no copy), which
        keeps a within-one-page request allocation-free.

        Invalid block IDs produce zeros without changing logical positions.
        """
        if num_tokens <= 0:
            # Empty slice: content is irrelevant, but block_ids[0] may be
            # BAD_PAGE_INDEX, so index the always-valid block 0.
            return kv_cache_tensor[0, kv_idx, :0]
        chunks = []
        read = 0
        while read < num_tokens:
            blk = block_ids[read // tokens_per_block]
            off = read % tokens_per_block
            n = min(tokens_per_block - off, num_tokens - read)
            if blk == BAD_PAGE_INDEX:
                chunks.append(
                    kv_cache_tensor.new_zeros((n, *kv_cache_tensor.shape[3:])))
            else:
                chunks.append(kv_cache_tensor[blk, kv_idx, off:off + n])
            read += n
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    @staticmethod
    def _gather_paged_mla_latent(kv_cache, block_ids, kv_len):
        """Materialize a request's MLA latent cache as a contiguous
        ``[kv_len, kv_lora_rank + qk_rope_head_dim]`` tensor from the paged pool
        (NHD ``[num_pages, 1, tokens_per_block, 1, d_latent]``). A single block
        returns the view directly (no copy). Invalid block IDs produce zeros
        without changing logical positions."""
        tokens_per_block = kv_cache.shape[2]
        chunks = []
        read = 0
        while read < kv_len:
            blk = block_ids[read // tokens_per_block]
            off = read % tokens_per_block
            n = min(tokens_per_block - off, kv_len - read)
            if blk == BAD_PAGE_INDEX:
                chunks.append(kv_cache.new_zeros((n, kv_cache.shape[-1])))
            else:
                chunks.append(kv_cache[blk, 0, off:off + n, 0, :])
            read += n
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _single_request_update_kv_cache(self,
                                        k,
                                        v,
                                        kv_cache_tensor,
                                        past_seen_token,
                                        kv_len,
                                        block_ids,
                                        sparse_kv_indices=None):
        """Append new K/V tokens and gather the logical paged-cache sequence."""
        # select tokens using the sparse kv indices
        if sparse_kv_indices is not None:
            from .sparse.rocket.kernels import triton_index_gather

            k_selected = triton_index_gather(k, sparse_kv_indices)
            v_selected = triton_index_gather(v, sparse_kv_indices)
        else:
            k_selected, v_selected = k, v

        seq_len = past_seen_token + kv_len
        tokens_per_block = kv_cache_tensor.shape[2]

        if k is not None and v is not None:
            access_type = self._access_type[k_selected.dtype.itemsize]
            written = 0
            while written < kv_len:
                pos = past_seen_token + written
                blk = block_ids[pos // tokens_per_block]
                off = pos % tokens_per_block
                n = min(tokens_per_block - off, kv_len - written)
                # New tokens must land in a live page; fail loudly rather than
                # writing into the last page via negative indexing.
                assert blk != BAD_PAGE_INDEX, (
                    f"Writing new KV into an evicted/invalid page (pos {pos}); "
                    "block_ids/metadata are inconsistent.")
                dst = torch.arange(off, off + n, device=kv_cache_tensor.device)
                kv_cache_tensor[blk, 0].view(dtype=access_type).index_copy_(
                    0, dst,
                    k_selected[0, written:written + n].view(dtype=access_type))
                kv_cache_tensor[blk, 1].view(dtype=access_type).index_copy_(
                    0, dst,
                    v_selected[0, written:written + n].view(dtype=access_type))
                written += n

        if sparse_kv_indices is not None:
            k_states = torch.cat([
                self._gather_paged_kv(kv_cache_tensor, block_ids, 0,
                                      past_seen_token, tokens_per_block)[None],
                k
            ],
                                 dim=1)
            v_states = torch.cat([
                self._gather_paged_kv(kv_cache_tensor, block_ids, 1,
                                      past_seen_token, tokens_per_block)[None],
                v
            ],
                                 dim=1)
        else:
            k_states = self._gather_paged_kv(kv_cache_tensor, block_ids, 0,
                                             seq_len, tokens_per_block)[None]
            v_states = self._gather_paged_kv(kv_cache_tensor, block_ids, 1,
                                             seq_len, tokens_per_block)[None]
        return k_states, v_states

    def _single_request_preprocess_inputs(self, q, k, v, kv_dtype):
        bsz = 1
        q_len = q.size(0)

        q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        kv_len = 0
        if k is not None and v is not None:
            kv_len = k.size(0)
            k = k.view(bsz, kv_len, self.num_kv_heads, self.head_dim)
            v = v.view(bsz, kv_len, self.num_kv_heads, self.head_dim)

            if self.quant_config and self.quant_config.layer_quant_mode.has_any_quant(
            ):
                qc = self.quant_config
                if qc.layer_quant_mode.has_fp8_kv_cache():
                    assert kv_dtype == torch.float8_e4m3fn, \
                        f"KV cache should have fp8 dtype, but get {kv_dtype}"
                    k = k.to(torch.float8_e4m3fn)
                    v = v.to(torch.float8_e4m3fn)
            assert k.dtype == v.dtype == kv_dtype, \
                f"KV cache dtype {kv_dtype} does not match k/v dtype {k.dtype}/{v.dtype}"

        return q, k, v, kv_len

    def _single_request_create_attention_mask(self,
                                              attention_mask,
                                              past_seen_token,
                                              kv_len,
                                              q_device,
                                              q_len,
                                              attention_window_size=None):
        """
        Create appropriate attention mask based on the attention type.

        Returns:
            Tuple of (is_causal, attn_mask)
        """
        bsz = 1
        is_causal = False
        attn_mask = None

        # get cache position
        seq_len = past_seen_token + kv_len
        cache_position = torch.arange(past_seen_token, seq_len, device=q_device)

        # create attention mask
        if attention_mask == PredefinedAttentionMask.CAUSAL:
            # Create custom sliding window mask as sdpa doesn't natively support it.
            if attention_window_size is not None:
                attn_mask = generate_sliding_window_mask(
                    bsz, seq_len, cache_position, q_device,
                    attention_window_size)
            elif past_seen_token == 0:
                is_causal = True
            elif q_len != 1:
                # attn_mask: 4-D tensor (batch_size, 1, query_seq_len, seq_len)
                attn_mask = generate_causal_mask(bsz, seq_len, cache_position,
                                                 q_device)
        elif attention_mask == PredefinedAttentionMask.FULL:
            pass
        else:
            raise ValueError("Unexpected attention mask type")

        return attn_mask, is_causal

    def _single_request_attn_forward(self,
                                     q,
                                     key_states,
                                     value_states,
                                     is_causal,
                                     attn_mask,
                                     sparse_indices=None):
        """
        Common attention computation using scaled dot-product attention.
        """
        # select the key and value states using the sparse indices
        if sparse_indices is not None:
            from .sparse.rocket.kernels import triton_index_gather

            key_states = triton_index_gather(key_states, sparse_indices)
            value_states = triton_index_gather(value_states, sparse_indices)

        # transpose kv
        key_states = key_states.transpose(1, 2).to(q.dtype)
        value_states = value_states.transpose(1, 2).to(q.dtype)

        # get qk scale
        qk_scale = None
        if self.q_scaling is not None:
            qk_scale = 1 / (math.sqrt(self.head_dim) * self.q_scaling)

        return torch.nn.functional.scaled_dot_product_attention(
            q,
            key_states,
            value_states,
            is_causal=is_causal,
            attn_mask=attn_mask,
            scale=qk_scale,
            enable_gqa=True,
        )

    @staticmethod
    def _single_token_sparse_attn_forward(q: torch.Tensor,
                                          key_states: torch.Tensor,
                                          value_states: torch.Tensor,
                                          sparse_indices: torch.Tensor,
                                          indices_block_size: int,
                                          qk_scale: float) -> torch.Tensor:
        """Run one-token GQA over selected sparse units."""
        if indices_block_size <= 0:
            raise ValueError("indices_block_size must be positive")
        if sparse_indices.ndim != 2:
            raise ValueError(
                "sparse_indices must have shape [num_kv_heads, topk]")
        num_kv_heads = key_states.shape[1]
        if sparse_indices.shape[0] != num_kv_heads:
            raise ValueError(
                "sparse_indices and key_states must have matching KV heads")
        if q.shape[0] % num_kv_heads != 0:
            raise ValueError("Query heads must be divisible by KV heads")
        if torch.any(sparse_indices < -1):
            raise ValueError("Sparse indices may only use -1 as padding")

        heads_per_kv = q.shape[0] // num_kv_heads
        unit_offsets = torch.arange(indices_block_size,
                                    device=sparse_indices.device)
        output = torch.empty_like(q, dtype=torch.float32)
        for kv_head in range(num_kv_heads):
            token_indices = (
                sparse_indices[kv_head, :, None] * indices_block_size +
                unit_offsets).flatten()
            token_indices = token_indices[(token_indices >= 0)
                                          &
                                          (token_indices < key_states.shape[0])]
            if token_indices.numel() == 0:
                raise ValueError("Every KV head must select at least one token")
            token_indices = torch.unique(token_indices).to(torch.long)
            selected_keys = key_states.index_select(
                0, token_indices)[:, kv_head].to(torch.float32)
            selected_values = value_states.index_select(
                0, token_indices)[:, kv_head].to(torch.float32)
            head_start = kv_head * heads_per_kv
            head_end = head_start + heads_per_kv
            output[head_start:head_end] = F.scaled_dot_product_attention(
                q[None, head_start:head_end, None].to(torch.float32),
                selected_keys[None, None],
                selected_values[None, None],
                scale=qk_scale,
                enable_gqa=True,
            ).view(heads_per_kv, -1)
        return output

    def _single_request_forward(self,
                                q,
                                k,
                                v,
                                attention_mask: AttentionMask,
                                kv_cache_tensor,
                                past_seen_token,
                                block_ids,
                                sample_idx,
                                metadata: AttentionMetadata,
                                attention_window_size: Optional[int] = None):
        # preprocess inputs
        q, k, v, kv_len = self._single_request_preprocess_inputs(
            q, k, v, kv_cache_tensor.dtype)

        # predict sparse kv indices
        sparse_kv_indices = None
        if self.sparse_params is not None:
            sparse_kv_indices, kv_len = self._single_request_sparse_kv_predict(
                q, k, v, metadata, past_seen_token, sample_idx)

        # update kv cache
        key_states, value_states = self._single_request_update_kv_cache(
            k, v, kv_cache_tensor, past_seen_token, kv_len, block_ids,
            sparse_kv_indices)

        # predict sparse attn indices
        sparse_indices = None
        if self.sparse_params is not None:
            sparse_indices, kv_len = self._single_request_sparse_attn_predict(
                q, k, v, kv_cache_tensor, metadata, past_seen_token, sample_idx)

        # Create attention mask.
        attn_mask, is_causal = self._single_request_create_attention_mask(
            attention_mask, past_seen_token, kv_len, q.device, q.size(2),
            attention_window_size)

        # Run attention.
        attn_output = self._single_request_attn_forward(q, key_states,
                                                        value_states, is_causal,
                                                        attn_mask,
                                                        sparse_indices)

        return attn_output.squeeze(0)

    def no_kv_cache_forward(
            self,
            q: torch.Tensor,
            k: Optional[torch.Tensor],
            v: Optional[torch.Tensor],
            num_heads: int,
            num_kv_heads: int,
            metadata: AttentionMetadata,
            *,
            attention_mask: AttentionMask = PredefinedAttentionMask.CAUSAL,
            position_ids: Optional[torch.Tensor] = None,
            **kwargs) -> torch.Tensor:
        """Perform attention without kv cache.

        Supports both self-attention (Q and K/V have matching per-request
        lengths) and cross-attention (Q-side lengths from
        ``metadata.seq_lens``, K/V-side lengths from ``metadata.seq_lens_kv``,
        i.e. ``metadata.is_cross is True``).

        Args:
            q: Query tensor, shape ``(seq_len_q, num_heads * head_dim)``
                or ``(seq_len_q, (num_heads + 2*num_kv_heads) * head_dim)``.
            k: Key tensor, shape ``(seq_len_kv, num_kv_heads * head_dim)`` or
                None (fused QKV input).
            v: Value tensor, shape ``(seq_len_kv, num_kv_heads * head_dim)``
                or None (fused QKV input).
        """
        head_dim = q.shape[-1]
        is_fused_qkv = False
        if (k is None) or (v is None):
            assert (k is None) or (
                v is None), "Both k and v has to be None if any of them is None"
            is_fused_qkv = True

        if is_fused_qkv:
            q_size = int(head_dim * num_heads / (num_heads + 2 * num_kv_heads))
            kv_size = int(head_dim * num_kv_heads /
                          (num_heads + 2 * num_kv_heads))
            q, k, v = q.split([q_size, kv_size, kv_size], dim=-1)
        else:
            q_size = head_dim
        head_dim = int(q_size / num_heads)
        q = q.reshape(-1, num_heads, head_dim).contiguous()
        k = k.reshape(-1, num_kv_heads, head_dim).contiguous()
        v = v.reshape(-1, num_kv_heads, head_dim).contiguous()
        assert q.dim() == 3
        assert k.dim() == 3
        assert v.dim() == 3
        seqlens_q = metadata.seq_lens
        assert seqlens_q is not None, "seq_len can not be None for remove padding inputs attention!"
        seqlens_kv = metadata.seq_lens_kv
        # In cross-attention the K/V-side lengths differ from the Q-side
        # lengths and must be tracked separately for cu_seqlens.
        is_cross = metadata.is_cross
        if is_fused_qkv and is_cross:
            raise ValueError(
                "Cross-attention with fused QKV input is not supported: pass "
                "Q, K, V as separate tensors when metadata.is_cross is True.")
        max_seqlen_q = int(seqlens_q.max().item())
        cu_seqlens_q = F.pad(torch.cumsum(seqlens_q, dim=0, dtype=torch.int32),
                             (1, 0)).to(q.device)
        if is_cross:
            assert seqlens_kv is not None, (
                "metadata.seq_lens_kv must be set for cross-attention "
                "(no_kv_cache_forward). Got None.")
            assert seqlens_kv.sum().item() == k.size(0), (
                "K tensor token count does not match metadata.seq_lens_kv: "
                f"k.shape[0]={k.size(0)} vs sum(seq_lens_kv)="
                f"{seqlens_kv.sum().item()}.")
            max_seqlen_k = int(seqlens_kv.max().item())
            cu_seqlens_k = F.pad(
                torch.cumsum(seqlens_kv, dim=0, dtype=torch.int32),
                (1, 0)).to(q.device)
        else:
            max_seqlen_k = max_seqlen_q
            cu_seqlens_k = cu_seqlens_q

        # flash-attn only supports fp16/bf16; fall back to PyTorch SDPA for
        # other dtypes (e.g. float32), mirroring the TRT backend's behaviour
        # of disabling context_fmha for float32.
        if q.dtype not in (torch.float16, torch.bfloat16):
            return self._no_kv_cache_sdpa_fallback(q, k, v, num_heads,
                                                   num_kv_heads, head_dim,
                                                   seqlens_q, cu_seqlens_q,
                                                   max_seqlen_q, attention_mask,
                                                   seqlens_kv, cu_seqlens_k,
                                                   max_seqlen_k, is_cross)

        from flash_attn.flash_attn_interface import flash_attn_varlen_func

        softmax_scale = None
        if self.q_scaling is not None:
            softmax_scale = 1 / (math.sqrt(head_dim) * self.q_scaling)

        attn_output_unpad = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=0.0,
            softmax_scale=softmax_scale,
            causal=attention_mask == PredefinedAttentionMask.CAUSAL
            and not is_cross,
            alibi_slopes=None,
            deterministic=False,
            return_attn_probs=False,
        )

        return attn_output_unpad.reshape(attn_output_unpad.size(0), -1)

    def _no_kv_cache_sdpa_fallback(self,
                                   q: torch.Tensor,
                                   k: torch.Tensor,
                                   v: torch.Tensor,
                                   num_heads: int,
                                   num_kv_heads: int,
                                   head_dim: int,
                                   seqlens_q: torch.Tensor,
                                   cu_seqlens_q: torch.Tensor,
                                   max_seqlen_q: int,
                                   attention_mask: AttentionMask,
                                   seqlens_kv: Optional[torch.Tensor] = None,
                                   cu_seqlens_k: Optional[torch.Tensor] = None,
                                   max_seqlen_k: Optional[int] = None,
                                   is_cross: bool = False) -> torch.Tensor:
        """PyTorch SDPA fallback for dtypes not supported by flash-attn.

        When ``seqlens_kv`` / ``cu_seqlens_k`` are provided, K/V are sliced
        independently of Q (cross-attention path).
        """
        del max_seqlen_q, max_seqlen_k  # only seqlens / cu_seqlens are used
        is_causal = (attention_mask == PredefinedAttentionMask.CAUSAL)
        num_requests = seqlens_q.numel()

        if seqlens_kv is None or cu_seqlens_k is None:
            seqlens_kv = seqlens_q
            cu_seqlens_k = cu_seqlens_q

        outputs = []
        for i in range(num_requests):
            start_q = cu_seqlens_q[i].item()
            end_q = cu_seqlens_q[i + 1].item()
            start_k = cu_seqlens_k[i].item()
            end_k = cu_seqlens_k[i + 1].item()
            q_s = q[start_q:end_q].transpose(0, 1).unsqueeze(0)
            k_s = k[start_k:end_k].transpose(0, 1).unsqueeze(0)
            v_s = v[start_k:end_k].transpose(0, 1).unsqueeze(0)

            qk_scale = None
            if self.q_scaling is not None:
                qk_scale = 1 / (math.sqrt(head_dim) * self.q_scaling)

            # SDPA's is_causal flag implies square attention. Cross-attention
            # is never causal: the decoder Q attends to all encoder K/V tokens.
            sdpa_is_causal = (is_causal and not is_cross
                              and (end_q - start_q) == (end_k - start_k))
            out = F.scaled_dot_product_attention(q_s,
                                                 k_s,
                                                 v_s,
                                                 is_causal=sdpa_is_causal,
                                                 scale=qk_scale,
                                                 enable_gqa=True)
            outputs.append(out.squeeze(0).transpose(0, 1))

        result = torch.cat(outputs, dim=0)
        return result.reshape(result.size(0), -1)

    def _mla_forward_generation(self, fused_q: torch.Tensor,
                                metadata: VanillaAttentionMetadata,
                                latent_cache: torch.Tensor) -> torch.Tensor:
        """Absorbed MLA generation: MQA of ``fused_q`` over the latent cache.

        The latent cache stores ``[compressed_kv | k_pe]`` with a single KV head
        (head_dim ``kv_lora_rank + qk_rope_head_dim``). Each query head attends to
        it (MQA); the value is the ``kv_lora_rank`` slice of the same entries, so
        the output head_dim is ``kv_lora_rank``. RoPE is already applied to the
        rope portions of ``fused_q`` / ``latent_cache`` by the MLA module
        (``forward_absorption_generation``) before ``forward`` is called.

        Mirrors :meth:`FlashInferAttention._mla_forward_generation`: the new
        ``latent_cache`` tokens are appended to the paged cache, then attention
        runs over the cached prefix plus the new tokens.
        """
        num_tokens = fused_q.shape[0]
        d_latent = self.kv_lora_rank + self.qk_rope_head_dim
        q = fused_q.view(num_tokens, self.num_heads, d_latent)

        # MLA KV cache: NHD [num_pages, kv_factor=1, page_size, num_kv_heads=1,
        # kv_lora_rank + qk_rope_head_dim]. Vanilla is single-block per sequence.
        from .utils import append_mla_latent_cache
        kv_cache = append_mla_latent_cache(
            metadata.kv_cache_manager,
            self.layer_idx,
            metadata.request_ids,
            metadata.seq_lens.tolist(),
            metadata.kv_cache_params.num_cached_tokens_per_seq,
            latent_cache,
            kv_layout=metadata.kv_layout,
        )
        past = metadata.kv_cache_params.num_cached_tokens_per_seq
        block_ids_per_seq = self._get_block_ids_per_seq(metadata)
        cache_indices = [list(block_ids) for block_ids in block_ids_per_seq]

        # MLA scales by the q/k head_dim (qk_nope + qk_rope), not the latent dim.
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        scale = 1.0 / (math.sqrt(qk_head_dim) * (self.q_scaling or 1.0))

        outputs = []
        offset = 0
        for i, q_len in enumerate(metadata.seq_lens.tolist()):
            past_i = int(past[i])
            blocks_i = cache_indices[i]
            kv_len = past_i + q_len

            # K is the full latent ([compressed_kv | k_pe]); V is the kv_lora
            # slice. One latent head broadcast (MQA) to all query heads.
            latent = self._gather_paged_mla_latent(kv_cache, blocks_i,
                                                   kv_len).to(q.dtype)
            k = latent[None, None]  # [1, 1, kv_len, d_latent]
            v = latent[None,
                       None, :, :self.kv_lora_rank]  # [1, 1, kv_len, kv_lora]
            qi = q[offset:offset + q_len].transpose(0,
                                                    1)[None]  # [1, H, q_len, d]

            attn_mask = None
            if q_len > 1:
                # MTP/causal: query j (cached position kv_len - q_len + j) may
                # attend up to and including its own position. SDPA bool mask:
                # True == participate.
                rows = kv_len - q_len + torch.arange(q_len, device=q.device)
                keep = (torch.arange(kv_len, device=q.device)[None, :]
                        <= rows[:, None])
                attn_mask = keep.view(1, 1, q_len, kv_len)

            # enable_gqa broadcasts the single latent head to all query heads.
            out = torch.nn.functional.scaled_dot_product_attention(
                qi,
                k,
                v,
                is_causal=False,
                attn_mask=attn_mask,
                scale=scale,
                enable_gqa=True)  # [1, H, q_len, kv_lora]
            outputs.append(out[0].transpose(0, 1).reshape(
                q_len, self.num_heads * self.kv_lora_rank))
            offset += q_len

        return torch.cat(outputs, dim=0)

    @staticmethod
    def _selected_mla_attention(
        query: torch.Tensor,
        selected_latent: torch.Tensor,
        *,
        value_dim: int,
        scale: float,
        attention_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute absorbed MLA over selected latent rows."""
        if query.ndim != 2 or selected_latent.ndim != 2:
            raise ValueError("Selected MLA query and latent rows must be 2D")
        if selected_latent.shape[0] == 0:
            raise ValueError("Selected MLA requires at least one latent row")
        if query.shape[1] != selected_latent.shape[1]:
            raise ValueError(
                "Selected MLA query and latent dimensions must match, got "
                f"{query.shape[1]} and {selected_latent.shape[1]}")
        if value_dim <= 0 or value_dim > selected_latent.shape[1]:
            raise ValueError(
                f"Selected MLA value_dim must be in [1, {selected_latent.shape[1]}], "
                f"got {value_dim}")

        scores = torch.matmul(query.float(), selected_latent.float().T) * scale
        scores = scores.float()
        if attention_sink is None:
            probabilities = F.softmax(scores, dim=-1).to(query.dtype)
        else:
            if attention_sink.shape != (query.shape[0], ):
                raise ValueError(
                    "Selected MLA attention sink must have shape "
                    f"[{query.shape[0]}], got {tuple(attention_sink.shape)}")
            sink = attention_sink.to(device=query.device,
                                     dtype=torch.float32).unsqueeze(1)
            max_score = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
            score_exp = torch.exp(scores - max_score)
            denominator = score_exp.sum(dim=-1, keepdim=True)
            denominator += torch.exp(sink - max_score)
            probabilities = (score_exp / denominator).to(query.dtype)

        return torch.matmul(probabilities,
                            selected_latent[:, :value_dim].to(query.dtype))

    def _mla_forward_context(self, q: torch.Tensor, k: torch.Tensor,
                             v: torch.Tensor,
                             metadata: VanillaAttentionMetadata,
                             latent_cache: torch.Tensor) -> torch.Tensor:
        """Up-projected MLA context: causal MHA with asymmetric K/V.

        The module up-projects compressed_kv to full per-head K/V, so this is
        ordinary causal self-attention except the K head_dim (qk_nope + qk_rope)
        differs from the V head_dim (v_head_dim). The latent cache append does
        not affect this prefill output, but later generation reads it from the
        same cache manager, so Vanilla mirrors the production backends and
        appends it here.
        """
        from .utils import append_mla_latent_cache
        append_mla_latent_cache(
            metadata.kv_cache_manager,
            self.layer_idx,
            metadata.request_ids,
            metadata.seq_lens.tolist(),
            metadata.kv_cache_params.num_cached_tokens_per_seq,
            latent_cache,
            kv_layout=metadata.kv_layout,
        )

        qk_head = self.qk_nope_head_dim + self.qk_rope_head_dim
        H = self.num_heads
        q = q.view(-1, H, qk_head)
        k = k.view(-1, self.num_kv_heads, qk_head)
        v = v.view(-1, self.num_kv_heads, self.v_head_dim)
        scale = 1.0 / (math.sqrt(qk_head) * (self.q_scaling or 1.0))

        outputs = []
        offset = 0
        for s in metadata.seq_lens.tolist():
            qi = q[offset:offset + s].transpose(0,
                                                1)[None]  # [1, H, s, qk_head]
            ki = k[offset:offset + s].transpose(0, 1)[None]
            vi = v[offset:offset + s].transpose(0, 1)[None]
            out = torch.nn.functional.scaled_dot_product_attention(
                qi, ki, vi, is_causal=True, scale=scale,
                enable_gqa=True)  # [1, H, s, v_head]
            outputs.append(out[0].transpose(0,
                                            1).reshape(s, H * self.v_head_dim))
            offset += s
        return torch.cat(outputs, dim=0)

    def forward(self,
                q: torch.Tensor,
                k: Optional[torch.Tensor],
                v: Optional[torch.Tensor],
                metadata: VanillaAttentionMetadata,
                forward_args: Optional[AttentionForwardArgs] = None,
                **kwargs) -> torch.Tensor:
        forward_args = merge_attention_forward_args(forward_args, kwargs)

        if metadata.multi_item_part_lens is not None:
            raise ValueError(
                "Vanilla Attention does not support multi-item scoring")

        if self.is_mla_enable:
            if metadata.kv_cache_manager is None:
                raise ValueError("Vanilla MLA requires a KV cache manager.")
            if forward_args.latent_cache is None:
                raise ValueError("Vanilla MLA requires latent_cache.")
            if self.sparse_params is not None:
                raise NotImplementedError(
                    f"{self.sparse_params.algorithm} requires its specialized "
                    "Vanilla attention backend")
            if forward_args.attention_input_type == AttentionInputType.context_only:
                assert k is not None and v is not None
                return self._mla_forward_context(q, k, v, metadata,
                                                 forward_args.latent_cache)
            elif forward_args.attention_input_type == AttentionInputType.generation_only:
                assert k is None and v is None
                return self._mla_forward_generation(q, metadata,
                                                    forward_args.latent_cache)
            else:
                raise ValueError(
                    f"Unsupported attention input type: {forward_args.attention_input_type}"
                )

        if metadata.kv_cache_manager is None:
            # NOTE: WAR for no kv cache attn e.g. BERT,
            # try to separate the kv cache estimation path from no kv cache attn.
            num_heads = self.num_heads
            num_kv_heads = self.num_kv_heads
            return self.no_kv_cache_forward(
                q=q,
                k=k,
                v=v,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                metadata=metadata,
                attention_mask=forward_args.attention_mask)

        past_seen_tokens = metadata.kv_cache_params.num_cached_tokens_per_seq
        block_ids_per_seq = self._get_block_ids_per_seq(metadata)
        cache_indices = [list(block_ids) for block_ids in block_ids_per_seq]
        kv_cache_tensor = metadata.kv_cache_manager.get_buffers(
            self.layer_idx, kv_layout=metadata.kv_layout)

        q_len = q.size(0)

        assert len(cache_indices) == len(past_seen_tokens)
        assert len(cache_indices) == metadata.seq_lens.nelement()

        offset = 0
        offset_kv = 0
        attn_outputs = []
        for sample_idx, (seq_len, seq_len_kv) in enumerate(
                zip(metadata.seq_lens, metadata.seq_lens_kv)):
            single_q = q[offset:offset + seq_len]
            single_k = k[
                offset_kv:offset_kv +
                seq_len_kv] if k is not None and seq_len_kv != 0 else None
            single_v = v[
                offset_kv:offset_kv +
                seq_len_kv] if v is not None and seq_len_kv != 0 else None

            past_seen_token = past_seen_tokens[sample_idx]
            block_ids = cache_indices[sample_idx]

            attn_output = self._single_request_forward(
                single_q, single_k, single_v, forward_args.attention_mask,
                kv_cache_tensor, past_seen_token, block_ids, sample_idx,
                metadata, forward_args.attention_window_size)

            attn_outputs.append(attn_output)

            offset += seq_len
            offset_kv += seq_len_kv

        attn_output = torch.cat(attn_outputs, dim=1)
        attn_output = attn_output.transpose(0, 1).contiguous()
        attn_output = attn_output.view(q_len, -1)

        return attn_output
