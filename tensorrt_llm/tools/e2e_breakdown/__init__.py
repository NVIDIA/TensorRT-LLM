# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""E2E breakdown: where the GPU time of a modeling_v2 target's whole-model forward goes.

The engine is the one a serving configuration builds, on every rank it serves on, with dummy
weights and no KV cache estimation; each case is one forward of a fixed batch over synthesized
caches, timed by the probes the target places in its forward
(``tensorrt_llm/_torch/modeling_v2/breakdown.py``)::

    python -m tensorrt_llm.tools.e2e_breakdown --model <checkpoint dir> \
        --config <trtllm-serve --config YAML> --cases <cases YAML> [--output <JSON>]

A case is ``{name, batch_size, input_len, kv_len, iterations}`` (see :class:`BreakdownCase`):
``input_len: 1`` times a decode step's CUDA graph, a longer ``input_len`` an eager prefill chunk.
For each case the tool prints the unprobed forward time (``forward``), the probed one, the time of
each model segment, of the decoder layers and of each module over them, and per layer kind its mean
layer, its slowest layer and its modules' means; ``--output`` adds every layer. Every layer is
timed; the modules of ``--module-layers-per-kind`` evenly spaced layers of each kind are probed.
"""

from .cases import BreakdownCase, engine_llm_args, load_cases, parse_cases

__all__ = ["BreakdownCase", "engine_llm_args", "load_cases", "parse_cases"]
