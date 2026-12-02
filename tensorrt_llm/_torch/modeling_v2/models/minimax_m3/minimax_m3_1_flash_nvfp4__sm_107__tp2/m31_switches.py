# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kill switches of this MiniMax-M3.1 target's default-on items (each target keeps its own copy: targets share
only the catalog).

Every item is on by default; ``TRTLLM_M31_DISABLE_<ID>=1`` turns item ``<ID>`` off and restores the path it replaced.
The environment is read once, at import, so every rank and every step of a process sees the same setting (a step must
not change its graph mid-run). ``ITEMS`` registers every id this target reads, with what its switch restores;
``m31_disabled`` raises on an id that is not registered.

Values (case-insensitive, surrounding blanks ignored): ``1`` / ``true`` / ``on`` / ``yes`` set a switch; empty / ``0`` /
``false`` / ``off`` / ``no`` leave it unset; anything else raises at import, naming the variable, so a typo fails loudly
instead of silently turning an item on or off. A ``TRTLLM_M31_DISABLE_*`` variable naming an id this target does not
register (another target's switch in a shared environment, or a renamed id) is logged once and otherwise ignored.
"""

import os
from typing import Dict, FrozenSet

from tensorrt_llm.logger import logger

_PREFIX = "TRTLLM_M31_DISABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))

# Item id -> what TRTLLM_M31_DISABLE_<id>=1 restores.
ITEMS: Dict[str, str] = {
    "AGG_PROXY_Q128": "the planner's tile for the prefill indexer proxy (instead of tile 128)",
    "AGG_PROXY_SPLITCAP5": "a split cap of 16 for the 16K-row prefill indexer proxy",
    "AGG_PROXY_SPLITS": "the prefill indexer proxy without its row / KV-size split ladder",
    "DRAFTER_BLOCK_TABLE_REFRESH_FUSED": "the drafter's unfused block-table refresh",
    "DRAFTER_BLOCK_TABLE_REFRESH_GRID": (
        "the serial block-table refresh kernel (instead of the row x column-chunk grid)"
    ),
    "DRAFTER_CTX_ADVANCE_FUSED": "the drafter's unfused context advance",
    "DRAFTER_CTX_KV_STORE_FUSED": "the drafter's unfused context KV store",
    "DRAFTER_FORWARD_INDICES_FUSED": "the drafter's unfused forward indices",
    "DRAFTER_FUSED_GLUE": "every fused drafter glue launch (DRAFTER_CTX_KV_STORE_FUSED..E)",
    "DRAFTER_INPUTS_FUSED": "the drafter's unfused input preparation",
    "DRAFTER_LEAN_GLUE": "the drafter glue without the strided views",
    "DRAFT_AG_BF16": "the stock BF16 draft head and Markov consumer for the gathered draft rows",
    "DRAFT_APPEND_FUSE": (
        "the drafter's per-layer paged K / V append (instead of writing it in the q / k norm + RoPE launch)"
    ),
    "DRAFT_AR_NORM_CLUSTER_WIDE": "the 8-row bound of the drafter's multicast all-reduce + norm",
    "DRAFT_HEAD_NO_SLICE": "the contiguous slice copy of a draft head copy's logits",
    "DRAFT_KV_REWIND_FUSED": "the in-tree draft-forward KV rewind bookkeeping",
    "DRAFT_LOWM_GEMM_HANDOFF": (
        "DRAFT_LOWM_GEMM leaving every projection the MXFP8 GEMV routed alone (with DRAFT_LOWM_GEMM on)"
    ),
    "DRAFT_PROB1": "the stock per-position ancestral draft loop",
    "EX11": "flashinfer's three launches for the drafter q / k RMSNorm + partial RoPE",
    "GEN_GLUE_NATIVE": "the drafter's stock SwiGLU and SiLU and the Triton step-input scatter",
    "GEN_NATIVE_GLUE": "every native glue part: TP2_FSEL, GEN_GLUE_NATIVE and SHARED_SWIGLU_MXFP8_NATIVE together",
    "GQAMIX": "the in-tree block-sparse decode for the generation rows of mixed steps",
    "MSA_PROXY_PREBUILD": "compiling each MSA proxy fmha_sm100 variant on its first call (instead of before warmup)",
    "NATIVE_SWIGLU": "the Triton SwiGLU-OAI activation",
    "NVFP4_STEP_CACHE": "the NVFP4 decode reader's history scheduler built per sparse layer",
    "PREFILL_OUT_CLONE": "the prefill hidden state returned without its copy on the current stream",
    "REJ_SLOTS_WIDE": "the draft-probability gather before the rejection at the wide row counts",
    "ROUTER_TF32_48_ROWS": "the fp32 router for the 9..48-row steps",
    "SOFTMAX_MC_WIDE": "the multi-CTA softmax's narrow row bound",
    "STRICT_ACCEPT_FUSED": "the in-tree strict acceptance and next-step input tokens",
    "TAIL_ZERO_PAD_ROWS": "the stock handling of the CUDA-graph padding rows",
    "TP2_FSEL": "the DSL long-row select (instead of the FSEL top-16 select)",
    "VERIFY_LOGITS_ALLGATHER_MC_448": "the 256-row verify-logits workspace",
}


def _is_set(name: str, value: str) -> bool:
    """Whether the switch variable ``name`` is set to ``value``; raises on a value of neither kind."""
    word = value.strip().lower()
    if word in _SET:
        return True
    if word in _UNSET:
        return False
    raise ValueError(
        f"{name}={value!r}: expected 1 / true / on / yes (set) or 0 / false / off / no / empty (unset)"
    )


def _read_disabled() -> FrozenSet[str]:
    """The registered ids switched off in this process; logs each unregistered switch variable once."""
    out = set()
    for name, value in os.environ.items():
        if not name.startswith(_PREFIX):
            continue
        item_id = name[len(_PREFIX) :]
        if item_id not in ITEMS:
            logger.warning(f"{name} is not a switch of this MiniMax-M3.1 target; ignored")
            continue
        if _is_set(name, value):
            out.add(item_id)
    return frozenset(out)


# The item ids switched off in this process, read once at import.
_DISABLED: FrozenSet[str] = _read_disabled()


def m31_disabled(item_id: str) -> bool:
    """Whether ``TRTLLM_M31_DISABLE_<item_id>`` turned the item off for this process."""
    if item_id not in ITEMS:
        raise KeyError(
            f"{item_id!r} is not a registered switch of this target (m31_switches.ITEMS)"
        )
    return item_id in _DISABLED


# Default-off items (opt-ins): ``TRTLLM_M31_ENABLE_<ID>=1`` turns item ``<ID>`` on. Each changes the target's numerics
# against the default path (not bitwise) or is not faster on every shape, so it stays off unless asked for. Same strict
# values as the kill switches, read once at import; an opt-in variable naming an id this target does not register is
# logged once and otherwise ignored.
_ENABLE_PREFIX = "TRTLLM_M31_ENABLE_"

# Opt-in id -> what TRTLLM_M31_ENABLE_<id>=1 turns on.
OPT_INS: Dict[str, str] = {
    "DRAFT_FC_TP_SPLIT": "the drafter's replicated fc split row-parallel with one fp32 all-reduce (not bitwise)",
    "DRAFT_FMHA_BATCH2_SPLIT": (
        "the drafter's batch-2 window decode as two per-request window-capped calls (not bitwise)"
    ),
    "DRAFT_HEAD_MXFP8": "the drafter head's shard GEMM on an MXFP8 copy of the shard (not bitwise)",
    "DRAFT_HEAD_NVFP4": (
        "the drafter head's shard GEMM on an NVFP4 copy of the shard (not bitwise; wins over DRAFT_HEAD_MXFP8)"
    ),
    "DRAFT_LOWM_GEMM": (
        "the drafter's o_proj / down GEMMs the MXFP8 GEMV does not run on FlashInfer's low-M BF16 kernels (not bitwise)"
    ),
    "DRAFT_MLP_MXFP8_14_ROWS": "the drafter MLP's gate_up + SwiGLU at 14 rows as MXFP8 quantize + GEMV (not bitwise)",
    "DRAFT_WINDOW_CAPPED_DECODE": "the window-capped max_seq_len for the drafter's sliding-window decode (not bitwise)",
    "EMBED16_LAYER0_DECODE": (
        "the 9..16-row step's layer 0 on the decode layer (FlashInfer RMSNorm of the gathered rows)"
    ),
    "LC_TP2": "no Triton-route engagement line for the long-context rows the long-context decode leaves (log only)",
    "TP2_PREFILL_QKV_FUSED": (
        "the large prefill steps' sparse-layer QKV + index MXFP8 GEMM with the producer in its epilogue (not bitwise)"
    ),
}


def _read_enabled() -> FrozenSet[str]:
    """The registered opt-in ids switched on in this process; logs each unregistered opt-in variable once."""
    out = set()
    for name, value in os.environ.items():
        if not name.startswith(_ENABLE_PREFIX):
            continue
        item_id = name[len(_ENABLE_PREFIX) :]
        if item_id not in OPT_INS:
            logger.warning(f"{name} is not an opt-in of this MiniMax-M3.1 target; ignored")
            continue
        if _is_set(name, value):
            out.add(item_id)
    return frozenset(out)


# The opt-in ids switched on in this process, read once at import.
_ENABLED: FrozenSet[str] = _read_enabled()


def m31_enabled(item_id: str) -> bool:
    """Whether ``TRTLLM_M31_ENABLE_<item_id>`` turned the default-off item on for this process."""
    if item_id not in OPT_INS:
        raise KeyError(
            f"{item_id!r} is not a registered opt-in of this target (m31_switches.OPT_INS)"
        )
    return item_id in _ENABLED
