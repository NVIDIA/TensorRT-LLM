# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TRTLLM context attention adapter backed by ``catalog/attention/trtllm_context_attention.py``."""

from __future__ import annotations

import os
from collections import OrderedDict

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, SageQuantAttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig

from .....catalog.attention import KeyPadding
from .....catalog.attention.trtllm_context_attention import (
    TrtllmContextWorkspace,
    trtllm_context_attention,
)
from .fmha_registry import H3FmhaRegistry
from .runtime import H3AttentionRuntime
from .skip_softmax_threshold import (
    H3SkipSoftmax,
    resolve_skip_softmax_params,
    resolve_skip_softmax_threshold_scale_factor,
)
from .trtllm_common import (
    H3TrtllmAttentionBase,
    pack_qkv,
    require_separate_qkv,
    trim_host_prefix,
    validate_trtllm_self_attention,
)

MAX_THOP_WORKSPACES = 4


class H3TrtllmWorkspaceCache:
    """Bounded LRU cache of ``TrtllmContextWorkspace`` instances shared across H3 layers."""

    def __init__(self, *, max_workspaces: int = MAX_THOP_WORKSPACES) -> None:
        """Initialize bounded TRTLLM context workspace cache.

        Args:
            max_workspaces: Maximum number of cached ``TrtllmContextWorkspace`` entries
                retained before evicting the least recently used entry. Must be >= 1.
        """
        if max_workspaces < 1:
            raise ValueError(f"max_workspaces must be >= 1, got {max_workspaces}.")
        self.max_workspaces = max_workspaces
        self.workspaces: OrderedDict[tuple[torch.device, int, int], TrtllmContextWorkspace] = (
            OrderedDict()
        )

    def get(self, device: torch.device, batch: int, length: int) -> TrtllmContextWorkspace:
        """Return a cached TRTLLM context workspace with bounded LRU eviction.

        Args:
            device: Device on which workspace buffers are allocated.
            batch: Batch size of the packed sequence.
            length: Sequence length of the packed sequence.
        """
        key = (device, batch, length)
        workspace = self.workspaces.get(key)
        if workspace is not None:
            self.workspaces.move_to_end(key)
            return workspace
        workspace = TrtllmContextWorkspace(batch, length, device)
        self.workspaces[key] = workspace
        while len(self.workspaces) > self.max_workspaces:
            _, evicted = self.workspaces.popitem(last=False)
            evicted.scratch = None
        return workspace

    def cleanup(self) -> None:
        """Release all retained GPU scratch buffers and clear cached workspace entries."""
        for workspace in self.workspaces.values():
            workspace.scratch = None
        self.workspaces.clear()


class H3TrtllmContextAttention(H3TrtllmAttentionBase):
    """Full self-attention on NHD activations via ``trtllm_context_attention``."""

    accepted_inputs = frozenset({"valid_seq_len", "discard_padded_queries", "timestep"})
    padded_config_description = "TRTLLM without a quantized recipe or skip-softmax"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        if sparse is not None and not isinstance(sparse, SkipSoftmaxAttentionConfig):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return recipe is None or (
            isinstance(recipe, SageQuantAttentionConfig) and not recipe.smooth_v
        )

    @staticmethod
    def check_device_support(device: torch.device | str) -> None:
        """The context kernels also cover SM90."""
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return
        if torch.cuda.get_device_capability(device) not in ((9, 0), (10, 0), (10, 3)):
            raise NotImplementedError(
                "MiniMax-H3 currently restricts TRTLLM attention to SM90, SM100 or SM103. "
                "Other architectures need model-specific numerical validation; use VANILLA."
            )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        """Unquantized dense TRTLLM trims to one host prefix per batch while the catalog op
        declares ``KeyPadding.NONE``."""
        if getattr(attention_config, "quant_attention_config", None) is not None or isinstance(
            getattr(attention_config, "sparse_attention_config", None), SkipSoftmaxAttentionConfig
        ):
            return KeyPadding.NONE
        return KeyPadding.PREFIX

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
    ) -> H3TrtllmContextAttention:
        """Construct ``H3TrtllmContextAttention`` from a model config."""
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            quant_config=config.quant_config,
            attention_config=config.attention,
            runtime=runtime,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        runtime: H3AttentionRuntime | None = None,
        attention_metadata_state: dict | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        quant_config: QuantConfig | None = None,
        attention_config: AttentionConfig | None = None,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        """Initialize uncached TRTLLM context attention.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            runtime: Shared ``H3AttentionRuntime`` holding bounded native workspaces.
            attention_metadata_state: Optional compatibility metadata dict (unused).
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
            quant_config: Optional model quantization config supplying ``layer_quant_mode``.
            attention_config: Optional attention config providing a key-smoothed Sage recipe.
            sparse_params: Optional resolved per-layer skip-softmax schedule.
        """
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            runtime=runtime,
            attention_metadata_state=attention_metadata_state,
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
        )
        self.fmha = H3FmhaRegistry()
        self.workspace_cache = self.runtime.get_resource(H3TrtllmWorkspaceCache)
        self.quant_mode = int(quant_config.layer_quant_mode) if quant_config is not None else 0
        self.recipe = attention_config.quant_attention_config if attention_config else None
        self.sparse = sparse_params
        self.skip_softmax = isinstance(sparse_params, H3SkipSoftmax)
        self.skip_stats: torch.Tensor | None = None
        self.print_stats = os.getenv("TRTLLM_PRINT_SKIP_SOFTMAX_STAT") == "1"
        inputs: set[str] = set()
        if self.recipe is None and self.sparse is None:
            inputs.update(("valid_seq_len", "discard_padded_queries"))
        if self.skip_softmax:
            inputs.add("timestep")
        self.accepted_inputs = frozenset(inputs)

    def support_fused_qkv(self) -> bool:
        return self.recipe is None

    @torch.compiler.disable
    def _thop(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        batch: int,
        length: int,
        threshold: float | None,
    ) -> torch.Tensor:
        if not self.fmha.fallback_enabled:
            raise RuntimeError("Uncached H3 context attention requires the fallback FMHA library.")
        workspace = self.workspace_cache.get(q.device, batch, length)
        if self.skip_stats is None or self.skip_stats.device != q.device:
            self.skip_stats = q.new_zeros((2,), dtype=torch.uint32)
        if self.print_stats:
            self.skip_stats.zero_()
        recipe = self.recipe
        packed_heads = self.num_heads + (2 * self.num_kv_heads if k is None else 0)
        out = trtllm_context_attention(
            q.view(batch, length, packed_heads, self.head_dim),
            k.view(batch, length, self.num_kv_heads, self.head_dim) if k is not None else None,
            v.view(batch, length, self.num_kv_heads, self.head_dim) if v is not None else None,
            workspace,
            self.skip_stats,
            num_heads=self.num_heads,
            layer_idx=self.layer_idx,
            quant_mode=self.quant_mode,
            skip_threshold=threshold,
            sage_block_sizes=(recipe.q_block_size, recipe.k_block_size, 1)
            if isinstance(recipe, SageQuantAttentionConfig)
            else (0, 0, 0),
            sage_qk_int8=isinstance(recipe, SageQuantAttentionConfig) and recipe.qk_dtype == "int8",
            sage_smooth_k=isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_k,
        )
        if self.print_stats:
            total, skipped = self.skip_stats.tolist()
            if total:
                print(
                    f"SKIP_SOFTMAX_STAT: layer{self.layer_idx}: {skipped}/{total} = {skipped / total:.2%}"
                )
        return out.flatten(2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int,
        seq_len: int,
        seq_len_kv: int | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        timestep: torch.Tensor | None = None,
        attention_mask: str = "full",
    ) -> torch.Tensor:
        allow_padding = self.recipe is None and self.sparse is None
        validate_trtllm_self_attention(
            seq_len=seq_len,
            seq_len_kv=seq_len_kv,
            attention_mask=attention_mask,
            discard_padded_queries=discard_padded_queries,
            valid_seq_len=valid_seq_len,
            allow_padding=allow_padding,
        )
        if allow_padding and discard_padded_queries and valid_seq_len is not None:
            trimmed = trim_host_prefix(
                q,
                k,
                v,
                batch_size=batch_size,
                seq_len=seq_len,
                valid_seq_len=valid_seq_len,
                out_dim=self.num_heads * self.head_dim,
                run_trimmed=lambda qt, kt, vt, length: self.forward(
                    qt, kt, vt, batch_size=batch_size, seq_len=length, timestep=timestep
                ),
            )
            if trimmed is not None:
                return trimmed
        threshold = (
            resolve_skip_softmax_threshold_scale_factor(None, self.sparse, timestep)
            if self.skip_softmax
            else None
        )
        if self.recipe is not None:
            q, k, v = require_separate_qkv(q, k, v)
            return self._thop(
                q.flatten(0, 1).flatten(1),
                k.flatten(0, 1).flatten(1),
                v.flatten(0, 1).flatten(1),
                batch_size,
                seq_len,
                threshold,
            )
        qkv = q.reshape(batch_size * seq_len, -1) if k is None else pack_qkv(q, k, v)
        return self._thop(qkv, None, None, batch_size, seq_len, threshold)
