# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the qwen3_5_27b_fp8__sm_120__tp4 target claims: the one deployment it is written for.

Raises `NoTarget` (from `_router_index`) naming the first fact that rules it out, so `auto`
falls back to the built-in implementation. Light imports only: no modeling code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tensorrt_llm.quantization.mode import QuantAlgo

from ...._router_index import NoTarget, engine_kv_cache_quant_algo
from .drafter.config import DEFAULT_BLOCK_SIZE
from .head.reduced_draft_head import load_draft_vocab
from .options import Sm120Tp4Options

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

TP_SIZE = 4
MAX_DRAFT_LEN = 7
# The cache manager (no fused verify) switches a verify step to the partitioned replay at 16 generation
# requests (`CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE`), which the target does not implement.
MAX_SPECULATIVE_BATCH = 15


def fp8_block_scales_recipe(model_config: ModelConfig) -> bool:
    """The FP8 export with 128x128 block scales (`weight_block_size` = [128, 128])."""
    quant = model_config.quant_config
    return (
        quant is not None
        and quant.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
        and quant.group_size == 128
    )


def check_topology(model_config: ModelConfig) -> None:
    mapping = model_config.mapping
    if mapping.enable_attention_dp:
        raise NoTarget("enable_attention_dp; the target is one tensor-parallel group")
    if (
        mapping.world_size != TP_SIZE
        or mapping.tp_size != TP_SIZE
        or mapping.pp_size != 1
        or mapping.cp_size != 1
    ):
        raise NoTarget(
            f"world_size={mapping.world_size}, tp={mapping.tp_size}, pp={mapping.pp_size}, "
            f"cp={mapping.cp_size}; the target is tp{TP_SIZE} with pp=cp=1"
        )
    if mapping.is_multi_node():
        raise NoTarget("a multi-node mapping; the target's all-reduce path is single node")


def _drafter_block_size(spec_config) -> int | None:
    """The block size the DFlash drafter was trained with, from the `config.json` of a local `speculative_model`
    (`DEFAULT_BLOCK_SIZE` when the key is absent, as `DrafterDims.from_config` does); None when it cannot be read
    here (a hub id): the worker's own check then stays the backstop."""
    path = getattr(spec_config, "speculative_model", None)
    if path is None:
        return None
    config = Path(path) / "config.json"
    if not config.is_file():
        return None
    try:
        with open(config) as f:
            return int(json.load(f).get("block_size", DEFAULT_BLOCK_SIZE))
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def check_speculative(
    spec_config, max_batch_size: int | None = None, mtp_layers: int | None = None
) -> None:
    """No speculation, or one-model MTP or DFlash with up to `MAX_DRAFT_LEN` draft tokens, linear draft
    chains, and an engine that cannot reach `MAX_SPECULATIVE_BATCH` + 1 generation requests. MTP needs the
    checkpoint's MTP layer (`mtp_layers`, its `mtp_num_hidden_layers`; None skips the check); DFlash needs a
    drafter trained with a block of at least `max_draft_len + 1`."""
    if spec_config is None:
        return
    mode = spec_config.spec_dec_mode
    if not (mode.is_mtp_eagle_one_model() or mode.is_dflash()):
        raise NoTarget(
            f"speculative decoding {mode.name}; the target runs MTP and DFlash one-model"
        )
    if getattr(spec_config, "use_dynamic_tree", False):
        raise NoTarget("a dynamic draft tree; the target verifies linear draft chains only")
    if max_batch_size is not None and max_batch_size > MAX_SPECULATIVE_BATCH:
        raise NoTarget(
            f"max_batch_size={max_batch_size} with speculative decoding; a verify step of "
            f"{MAX_SPECULATIVE_BATCH + 1} or more generation requests takes the partitioned cached "
            f"replay the target does not implement, so it serves at most {MAX_SPECULATIVE_BATCH} requests"
        )
    draft_len = getattr(spec_config, "max_draft_len", None)
    if not draft_len or not 1 <= draft_len <= MAX_DRAFT_LEN:
        raise NoTarget(
            f"max_draft_len={draft_len}; the target runs 1..{MAX_DRAFT_LEN} draft tokens"
        )
    if mode.is_mtp_eagle_one_model() and mtp_layers is not None and mtp_layers < 1:
        raise NoTarget(
            f"mtp_num_hidden_layers={mtp_layers}; the checkpoint has no MTP layer for one-model MTP"
        )
    if mode.is_dflash():
        block = _drafter_block_size(spec_config)
        if block is not None and draft_len + 1 > block:
            raise NoTarget(
                f"max_draft_len={draft_len} with a drafter trained for blocks of {block}; "
                f"the target runs at most {block - 1} draft tokens with it"
            )
        backend = getattr(spec_config, "attention_backend", "VANILLA")
        if backend != "VANILLA":
            raise NoTarget(
                f"DFlash attention_backend={backend!r}; the drafter runs the contiguous-cache "
                "attention (VANILLA), which keeps its context outside the KV cache manager"
            )


def check_engine(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """Decline engine choices the target's constructor would refuse (bf16 KV, fp32 state)."""
    kv = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv is not None:
        raise NoTarget(f"a {kv} KV cache; the target's attention reads a bf16 KV pool")
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget(
            f"the engine runs the model in {model_config.torch_dtype}; the target is bf16"
        )
    from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype

    state = effective_mamba_ssm_cache_dtype(
        model_config, llm_args.kv_cache_config.mamba_ssm_cache_dtype
    )
    if state != torch.float32:
        raise NoTarget(
            f"a {state} recurrent-state cache; the target keeps fp32 state "
            "(kv_cache_config.mamba_ssm_cache_dtype='float32')"
        )
    backend = str(llm_args.prefill_cuda_graph_backend.value)
    if backend != "disabled":
        raise NoTarget(f"prefill_cuda_graph_backend={backend!r}; the target runs prefill eagerly")


def check_options(options: Sm120Tp4Options | None, spec_config, vocab_size: int) -> None:
    """Refuse an option the user set that the deployment cannot honor. Raises `ValueError` (never `NoTarget`):
    an option the user asked for is not dropped by falling back.

    An option left at its default is never checked here: a default must not make the target decline a
    deployment it claimed before. The loader turns a default that cannot run off (see `resolve_options`).
    """
    if options is None:
        return
    if spec_config is None:
        for name in (
            "replay_value_tile",
            "reduced_draft_head",
            "draft_vocab_size",
            "draft_vocab_file",
        ):
            if options.explicit_on(name):
                raise ValueError(
                    f"{name} needs speculative decoding (MTP or DFlash): it applies to the "
                    "speculative-decoding step, and none runs"
                )
    if options.draft_vocab_file is not None:
        ids = load_draft_vocab(options.draft_vocab_file, vocab_size)
        if len(ids) < TP_SIZE:
            # Rank r serves ids[k] for k % tp == r: fewer ids than ranks leaves a rank with none, and the
            # first greedy draft step fails there while the other ranks wait in the all-gather.
            raise ValueError(
                f"draft_vocab_file holds {len(ids)} ids; it needs at least {TP_SIZE} (one per "
                "tensor-parallel rank)"
            )
    if options.draft_vocab_size < TP_SIZE and options.explicit_on("draft_vocab_size"):
        raise ValueError(
            f"draft_vocab_size={options.draft_vocab_size}; it needs at least {TP_SIZE} (one per "
            "tensor-parallel rank)"
        )
    if options.host_allreduce and (
        options.is_explicit("host_allreduce") or options.is_explicit("host_allreduce_num_blocks")
    ):
        sm_count = _sm_count()
        if options.host_allreduce_num_blocks > sm_count:
            raise ValueError(
                f"host_allreduce_num_blocks={options.host_allreduce_num_blocks} exceeds the "
                f"{sm_count} SMs of this GPU; the spinning kernel can stall when its blocks are "
                "not all resident"
            )


def _sm_count() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
