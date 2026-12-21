# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""E2E breakdown: where the GPU time of the whole-model forward of a modeling_v2 target goes.

The tool builds the engine of a serving configuration on each rank that the configuration serves
on. The engine has no KV cache estimation. It has dummy weights, unless the configuration or
``--load-format`` sets ``load_format: auto``. Each case is one forward of a fixed
batch over synthesized caches. Environment variables can point the tool at a checkpoint, input
files and KV cache files in place of these weights, batches and caches (:mod:`.data_files`).
The tool times the forward at the calls that the breakdown module
of the target names (:mod:`.spec`). The breakdown modules are files in ``--breakdown-dir``. The
tool wraps these calls during the recording (:mod:`.instrument`)::

    python -m tensorrt_llm.tools.e2e_breakdown --model <checkpoint dir> \
        --config <trtllm-serve --config YAML> --cases <cases YAML> \
        --breakdown-dir <directory of breakdown modules> [--output <JSON>]

A case is ``{name, batch_size, input_len, kv_len, iterations}`` (see :class:`BreakdownCase`).
``input_len: 1`` times the CUDA graph of a decode step. A longer ``input_len`` times an eager
prefill chunk. For each case, the tool prints these times:

* the forward without probes (``forward``) and the probed forward;
* each model segment, the decoder layers, and each module over the decoder layers;
* for each layer kind: its mean layer, its slowest layer and the means of its modules.

``--output`` adds each layer. The tool times each layer. It probes the modules of
``--module-layers-per-kind`` evenly spaced layers of each kind.
"""

from .cases import BreakdownCase, engine_llm_args, load_cases, parse_cases

__all__ = ["BreakdownCase", "engine_llm_args", "load_cases", "parse_cases"]
