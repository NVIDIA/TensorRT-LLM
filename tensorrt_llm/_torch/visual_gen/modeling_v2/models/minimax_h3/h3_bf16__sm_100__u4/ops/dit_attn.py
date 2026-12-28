# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Op-layer facade for MiniMax-H3 DiT attention, hetero-FMHA, and Ulysses P2P overlap kernels."""

from ...kernels.qkv_qk_rope_cute import HEAD_DIM, NUM_HEADS
from ...kernels.sdpa_flashinfer_cute import (
    flashinfer_cute_dsl_sdpa_available,
    run_flashinfer_cute_dsl_sdpa_qkv,
)
from ..kernels.dit_attn_cute import (
    can_use_dit_attn_cute,
    dump_runtime_retry_counters,
    finalize_dit_attn_warmup_routing,
    prewarm_dit_attn_cute,
    register_dit_attn_layer_norm_bounds,
    run_dit_attn_cute,
)
from ..kernels.qkv_qk_rope_p2p_cute import prewarm_qkv_qk_rope_p2p_cute, reset_qkv_p2p_compile_state
from ..kernels.ulysses_p2p_out_overlap import (
    OVERLAP_MIN_LOCAL_ROWS,
    prewarm_p2p_output_overlap_kernels,
    resolve_out_overlap_tail_config,
)
from ..kernels.ulysses_p2p_scatter import (
    H3RuntimeLayerFmhaPlan,
    end_closed_loop_window_step,
    flush_closed_loop_window_timing,
    frac_qkv_slot_layout,
    set_runtime_fmha_plans,
    start_closed_loop_step_timing,
    start_closed_loop_window_step,
    stop_closed_loop_step_timing,
)
from ..kernels.ulysses_p2p_scatter import _get_workspace as get_ulysses_p2p_workspace

__all__ = [
    "HEAD_DIM",
    "H3RuntimeLayerFmhaPlan",
    "NUM_HEADS",
    "OVERLAP_MIN_LOCAL_ROWS",
    "can_use_dit_attn_cute",
    "dump_runtime_retry_counters",
    "end_closed_loop_window_step",
    "finalize_dit_attn_warmup_routing",
    "flashinfer_cute_dsl_sdpa_available",
    "flush_closed_loop_window_timing",
    "frac_qkv_slot_layout",
    "get_ulysses_p2p_workspace",
    "prewarm_dit_attn_cute",
    "prewarm_p2p_output_overlap_kernels",
    "prewarm_qkv_qk_rope_p2p_cute",
    "register_dit_attn_layer_norm_bounds",
    "reset_qkv_p2p_compile_state",
    "resolve_out_overlap_tail_config",
    "run_dit_attn_cute",
    "run_flashinfer_cute_dsl_sdpa_qkv",
    "set_runtime_fmha_plans",
    "start_closed_loop_step_timing",
    "start_closed_loop_window_step",
    "stop_closed_loop_step_timing",
]
