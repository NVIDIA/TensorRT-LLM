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
"""Step-start aux-stream launch of the once-per-step MLA decode plans.

Three small kernels run once per decode step on the critical path of the first layer that
needs them: the FP4 MLA packed split plan (fused with the generation lengths) and the device
page-table materialize (first FP4 MLA layer), and the CuTe DSL split-KV plan (first FP8 MLA
layer). All three read only the step's KV lengths, so with ``TRTLLM_K3_MLA_PLAN_AUX=1`` they
are issued at the start of the model forward on an aux stream, overlapped with the layers
before the first MLA layer, and the first consumer waits on one event. The plan tables are
the ones the consumer would have written (same functions, same inputs); only the stream
differs. Every buffer they write is sized on the main stream before the fork (a step whose
FP8 split plan would need a new buffer keeps the consumer-side launch), so nothing the main
stream reads is allocated on the aux stream. The launch forks from the current stream and
the first consumer (or ``join_step_mla_plans`` at the end of the forward) joins back, so it
is CUDA-graph capture safe. The flag is read once at import; off, nothing here runs. The
first launch in a process is logged once (INFO, with the plans it issued).
"""

import os
from typing import Any, Optional

import torch

from tensorrt_llm.logger import logger

MLA_PLAN_AUX_ENV = "TRTLLM_K3_MLA_PLAN_AUX"
_ENABLED = os.environ.get(MLA_PLAN_AUX_ENV, "0") == "1"
_EVENT_ATTR = "_mla_plan_aux_event"
_aux_streams: dict[int, torch.cuda.Stream] = {}
_LAUNCH_LOGGED = False


def mla_plan_aux_enabled() -> bool:
    return _ENABLED


def _log_first_launch(fp4: bool, fp8: bool) -> None:
    """Log once per process that a step-start launch ran, with the plans it issued."""
    global _LAUNCH_LOGGED
    _LAUNCH_LOGGED = True
    logger.info(
        f"K3 MLA plan aux: first step-start plan launch in this process ({MLA_PLAN_AUX_ENV}=1; "
        f"plans: fp4_packed={int(fp4)} fp8_split_kv={int(fp8)}; "
        f"graph_capture={int(torch.cuda.is_current_stream_capturing())})"
    )


def _aux_stream(device: torch.device) -> torch.cuda.Stream:
    index = torch.cuda.current_device() if device.index is None else device.index
    stream = _aux_streams.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=index)
        _aux_streams[index] = stream
    return stream


def wait_step_mla_plans(metadata: Any) -> None:
    """Order the current stream after the step-start plan launch (a no-op without one).

    Only the first consumer waits; every MLA layer runs on the main stream, so that orders them all."""
    event = getattr(metadata, _EVENT_ATTR, None)
    if event is None:
        return
    setattr(metadata, _EVENT_ATTR, None)
    torch.cuda.current_stream().wait_event(event)


def join_step_mla_plans(metadata: Any) -> None:
    """Join the aux stream when no layer consumed the plans (keeps a graph capture closed)."""
    wait_step_mla_plans(metadata)


def launch_step_mla_plans(
    metadata: Any,
    fp4_attn: Optional[Any] = None,
    fp8_attn: Optional[Any] = None,
) -> bool:
    """Launch this step's plans on the aux stream. Returns whether anything was launched.

    ``fp4_attn`` / ``fp8_attn``: the first FP4-cache and the first FP8-cache MLA attention
    module of the model (None skips that plan). Only pure decode batches are handled; any
    other batch keeps the consumer-side launch. The plan buffers are sized on the current
    (main) stream before the fork; nothing is allocated on the aux stream.
    """
    if not _ENABLED or getattr(metadata, _EVENT_ATTR, None) is not None:
        return False
    num_contexts = int(getattr(metadata, "num_contexts", 0))
    num_gen = int(getattr(metadata, "num_generations", 0))
    if num_contexts != 0 or num_gen <= 0 or int(getattr(metadata, "beam_width", 1)) != 1:
        return False
    num_gen_tokens = int(metadata.num_tokens) - int(getattr(metadata, "num_ctx_tokens", 0))
    if num_gen_tokens < num_gen or num_gen_tokens % num_gen != 0:
        return False
    kv_lens = metadata.kv_lens_cuda_runtime
    device = kv_lens.device

    do_fp4 = (
        fp4_attn is not None
        and bool(getattr(metadata, "_fp4_mla_device_page_table", False))
        and getattr(metadata, "kv_cache_manager", None) is not None
        # The first decode step keeps the consumer-side launch, which first allocates the plan.
        and getattr(metadata, "_fp4_mla_packed_plan", None) is not None
    )
    fp4_geometry = None
    if do_fp4:
        from .fp4_mla import _fp4_mla_step_plan_geometry

        # On the main stream, before the fork: a step larger than any earlier one grows the plan
        # buffer here, never on the aux stream (the decode on the main stream reads it).
        fp4_geometry = _fp4_mla_step_plan_geometry(
            metadata,
            num_gen_tokens,
            num_gen,
            num_heads=int(fp4_attn.num_heads),
            device=device,
            use_helix=(
                getattr(metadata, "helix_position_offsets", None) is not None
                or getattr(metadata, "helix_is_inactive_rank", None) is not None
            ),
        )
    cache_seqs = None
    if fp8_attn is not None and kv_lens.dtype == torch.int32:
        from .fmha.cute_dsl_mla import _SPLIT_PLAN_MAX_REQUESTS

        split_plan = getattr(metadata, "_cute_dsl_mla_split_plan", None)
        # Only a step that the split-plan buffer of an earlier (stock) step can hold, so
        # ``_split_kv_plan`` allocates nothing on the aux stream, and that it plans at all.
        if (
            split_plan is not None
            and split_plan.numel() >= num_gen
            and split_plan.device == device
            and num_gen <= _SPLIT_PLAN_MAX_REQUESTS
        ):
            cache_seqs = kv_lens[num_contexts:]
            if cache_seqs.data_ptr() % 16 != 0:
                cache_seqs = None  # the consumer clones it per layer: nothing stable to plan on
    if not do_fp4 and cache_seqs is None:
        return False

    main = torch.cuda.current_stream(device)
    aux = _aux_stream(device)
    start = torch.cuda.Event()
    done = torch.cuda.Event()
    start.record(main)
    with torch.cuda.stream(aux):
        aux.wait_event(start)
        if do_fp4:
            from .fp4_mla import _fp4_mla_generation_step_metadata

            _fp4_mla_generation_step_metadata(metadata, num_gen_tokens, num_gen, fp4_geometry)
        if cache_seqs is not None:
            from .fmha.cute_dsl_mla import CuteDslMlaFmha

            # Not through ``_split_kv_plan``'s own wait: the event is still pending here.
            CuteDslMlaFmha._split_kv_plan(
                metadata, cache_seqs, num_gen, num_gen_tokens // num_gen, int(fp8_attn.num_heads)
            )
        done.record(aux)
    setattr(metadata, _EVENT_ATTR, done)
    if not _LAUNCH_LOGGED:
        _log_first_launch(do_fp4, cache_seqs is not None)
    return True
