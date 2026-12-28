# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuDNN SDPA adapter for MiniMax-H3 backed by ``catalog/attention/cudnn_sdpa.py``."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .prims_dense import _BoundedPlanDict
from .runtime import H3AttentionRuntime

MAX_CUDNN_GRAPHS = 16


class H3CudnnCache:
    """Shared bounded-LRU cuDNN SDPA graph and softmax-scale cache on ``H3AttentionRuntime``."""

    def __init__(self, *, max_graphs: int = MAX_CUDNN_GRAPHS) -> None:
        if max_graphs < 1:
            raise ValueError(f"max_graphs must be >= 1, got {max_graphs}.")
        self.max_graphs = max_graphs
        self.graphs: dict[tuple[object, ...], object] = _BoundedPlanDict(max_graphs)
        self.softmax_scales: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def cleanup(self) -> None:
        """Clear cached cuDNN graphs and per-device softmax scale tensors."""
        self.graphs.clear()
        self.softmax_scales.clear()


class H3CudnnAttention(H3AdapterBase):
    """cuDNN dense SDPA adapter backed by ``cudnn_sdpa``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        recipe = getattr(attention_config, "quant_attention_config", None)
        return (
            attention_config.backend == "CUDNN"
            and getattr(attention_config, "sparse_attention_config", None) is None
            and (recipe is None or isinstance(recipe, QuantAttentionConfig))
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa.key_padding()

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
    ) -> H3CudnnAttention:
        """Construct ``H3CudnnAttention`` from a model config."""
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim, runtime=runtime)

    def __init__(
        self,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        runtime: H3AttentionRuntime | None = None,
    ) -> None:
        """Initialize cuDNN dense SDPA attention and its shared graph cache."""
        from .....catalog.attention.cudnn_sdpa import CudnnSdpaRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = config.attention.quant_attention_config
        self.runtime = runtime if runtime is not None else H3AttentionRuntime()
        self.cache = self.runtime.get_resource(H3CudnnCache)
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
            graphs=self.cache.graphs,
            scales=self.cache.softmax_scales,
        )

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
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        if key_padding_mask is not None:
            raise NotImplementedError("CUDNN requires an unpadded H3 sequence")
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa(q, k, v, runner=self.runner)
