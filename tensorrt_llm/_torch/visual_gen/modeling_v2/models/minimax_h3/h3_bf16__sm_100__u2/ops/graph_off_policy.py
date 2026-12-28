# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 graph-off compilation policy driven purely by DiffusionPipelineConfig."""

from __future__ import annotations

import torch

COMPILER_OPTIONS = {
    "triton.cudagraphs": False,
    "triton.cudagraph_trees": False,
    "autotune_cudagraph_benchmarking": False,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
}


def is_graph_off_config(config) -> bool:
    """Return True when deployment config selects torch.compile without CUDA Graphs."""
    return bool(
        config is not None
        and not getattr(getattr(config, "cuda_graph", None), "enable", False)
        and getattr(getattr(config, "torch_compile", None), "enable", False)
    )


def graph_off_enabled(config=None) -> bool:
    """Config-driven graph-off predicate (defaults to True when called without config)."""
    if config is None:
        return True
    return is_graph_off_config(config)


def configure_compiler_graph_off() -> dict[str, bool]:
    """Return isolated per-call Inductor options disabling CUDA Graphs and autotune graphs."""
    return dict(COMPILER_OPTIONS)


def require_graph_off_config(config) -> None:
    """Validate DiffusionPipelineConfig invariants for the graph-off target."""
    if config is None:
        raise RuntimeError("graph-off target requires a DiffusionPipelineConfig")
    if config.cuda_graph.enable:
        raise RuntimeError("CUDA Graph runners are forbidden in this target")
    if config.torch_compile.enable_autotune:
        raise RuntimeError("runtime autotuning is forbidden: its profiler can capture CUDA Graphs")
    if not config.torch_compile.enable:
        raise RuntimeError("graph-off target retains torch.compile")
    if config.torch_compile.enable_fullgraph:
        raise RuntimeError("native eager FA4 boundary requires enable_fullgraph=False")


def compile_graph_off(function, *, dynamic=None, fullgraph=False):
    """Compile ``function`` with isolated per-call graph-off Inductor options."""
    return torch.compile(
        function,
        dynamic=dynamic,
        fullgraph=fullgraph,
        options=dict(COMPILER_OPTIONS),
    )


def compile_transformers_graph_off(pipeline):
    """Same BasePipeline block traversal/hooks, with explicit symbolic input policy."""
    if not is_graph_off_config(pipeline.pipeline_config):
        from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline

        return BasePipeline.torch_compile(pipeline)
    require_graph_off_config(pipeline.pipeline_config)
    pipeline._remove_nccl_window_tensor_scope_hooks()
    config = pipeline.pipeline_config.torch_compile
    for name, model in pipeline.transformer_quant_models():
        if model is None:
            continue
        blocks_attrs = pipeline._find_transformer_blocks(model)
        if blocks_attrs:
            for attr in blocks_attrs:
                blocks = getattr(model, attr)
                setattr(
                    model,
                    attr,
                    torch.nn.ModuleList(
                        compile_graph_off(block, dynamic=True, fullgraph=config.enable_fullgraph)
                        for block in blocks
                    ),
                )
        else:
            pipeline.set_submodule(
                name,
                compile_graph_off(model, dynamic=True, fullgraph=config.enable_fullgraph),
            )
    pipeline._publish_denoise_step(None)
    pipeline._install_nccl_window_tensor_scope_hooks()
