# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-owned runtime resource container for MiniMax-H3 attention adapters and Ulysses streams."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch

from .....catalog.attention.trtllm_context_attention import TrtllmContextWorkspace

MAX_THOP_WORKSPACES = 4


class H3AttentionRuntime:
    """Typed runtime caches and streams owned by ``MiniMaxH3Transformer3DModel``.

    Replaces untyped keys previously stored on ``DiffusionModelConfig.attention_metadata_state``
    and releases all retained GPU scratch buffers, plan caches, cuDNN graphs, and CUDA streams in
    ``cleanup()``.
    """

    def __init__(self, *, max_thop_workspaces: int = MAX_THOP_WORKSPACES) -> None:
        if max_thop_workspaces < 1:
            raise ValueError(f"max_thop_workspaces must be >= 1, got {max_thop_workspaces}.")
        self.max_thop_workspaces = max_thop_workspaces
        self.thop_workspaces: OrderedDict[tuple[torch.device, int, int], TrtllmContextWorkspace] = (
            OrderedDict()
        )
        self.block_sparse_plans: dict[Any, Any] = {}
        self.prims_dense_plans: dict[Any, Any] = {}
        self.cudnn_graphs: dict[Any, Any] = {}
        self.cudnn_softmax_scales: dict[Any, Any] = {}
        self.flashinfer_plans: dict[Any, Any] = {}
        self.ulysses_streams: dict[int, torch.cuda.Stream] = {}
        self.denoise_step: tuple[int, int] | None = None

    def get_thop_workspace(
        self, device: torch.device, batch: int, length: int
    ) -> TrtllmContextWorkspace:
        """Return a cached TRTLLM context workspace with bounded LRU eviction."""
        key = (device, batch, length)
        workspace = self.thop_workspaces.get(key)
        if workspace is not None:
            self.thop_workspaces.move_to_end(key)
            return workspace
        workspace = TrtllmContextWorkspace(batch, length, device)
        self.thop_workspaces[key] = workspace
        while len(self.thop_workspaces) > self.max_thop_workspaces:
            _, evicted = self.thop_workspaces.popitem(last=False)
            evicted.scratch = None
        return workspace

    def get_ulysses_stream(self, device: int | None = None) -> torch.cuda.Stream:
        """Return the model-owned async-Ulysses CUDA stream for ``device``."""
        dev_idx = torch.cuda.current_device() if device is None else device
        stream = self.ulysses_streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=dev_idx)
            self.ulysses_streams[dev_idx] = stream
        return stream

    def cleanup(self) -> None:
        """Release all GPU workspaces, plan caches, cuDNN graphs, and CUDA streams."""
        for workspace in self.thop_workspaces.values():
            workspace.scratch = None
        self.thop_workspaces.clear()
        self.block_sparse_plans.clear()
        self.prims_dense_plans.clear()
        self.cudnn_graphs.clear()
        self.cudnn_softmax_scales.clear()
        self.flashinfer_plans.clear()
        self.ulysses_streams.clear()
        self.denoise_step = None
