# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pieces of the deepseek_v41 targets' shells that do not depend on the parallel layout: the text model of a
vision-bearing config, the KV pools of the engine's CSA2CacheManager, a row view of raw FP8 checkpoint bytes, the
FP8 small-M opt-in of the engine-built DSpark draft model and the family ops a target hands that draft after load."""

import copy

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
from tensorrt_llm._torch.model_config import ModelConfig


def text_model_config(model_config: ModelConfig) -> ModelConfig:
    """The checkpoint carries a vision tower, so the engine hands this target the composite
    config; the text model is nested under `.text_config`. Everything below reads that one."""
    cfg = model_config.pretrained_config
    text = getattr(cfg, "text_config", None)
    # A checkpoint with a vision tower (as the loader reads it: a vision config with layers) has image tokens in its
    # prompts; the Engram hash reads the image token from the text config (see `EngramHash`).
    vision = getattr(cfg, "vision_config", None)
    image = (
        getattr(cfg, "image_token_id", None)
        if getattr(vision, "num_hidden_layers", 0) > 0
        else None
    )
    (cfg if text is None else text)._v41_image_token_id = image
    if text is None:
        return model_config
    # ModelConfig is frozen except for `pretrained_config`; the path rides on the (mutable) text config.
    text._v41_checkpoint_dir = getattr(cfg, "_name_or_path", None)
    text._v41_quantization_config = getattr(
        cfg, "quantization_config", None
    )  # top-level in the checkpoint
    out = copy.copy(model_config)
    out.pretrained_config = text
    return out


class KvPools:
    """The engine's CSA2CacheManager as an allocator: page pools per (layer, role) and the manager's
    device page tables of the step (rewritten by the engine before every step and graph replay)."""

    def __init__(self, kvm, swa_tables):
        self.kvm = kvm
        self.swa_tables = swa_tables
        self._pools = {}

    def pool(self, layer: int, role: str) -> torch.Tensor:
        key = (layer, role)
        if key not in self._pools:
            self._pools[key] = self.kvm.get_buffers(layer, CSA2CacheRole[role])
        return self._pools[key]

    def step_table(self, layer: int, role: str, nreq: int) -> torch.Tensor:
        kvm = self.kvm
        if (
            role == "SWA"
        ):  # the engine converts these into the metadata's buffer (`swa_tables.engine_swa_tables`)
            return self.swa_tables[layer, :nreq]
        return kvm._device_batch_page_tables[
            kvm._batch_page_index[(layer, CSA2CacheRole[role])], :nreq
        ]


class Fp8Rows:
    """Row-sliceable view of a checkpoint tensor stored as raw bytes, reinterpreted as `dtype` (not converted)."""

    def __init__(self, rows, dtype):
        self.rows, self.dtype = rows, dtype

    def __getitem__(self, index):
        return self.rows[index].view(self.dtype)


def opt_into_small_m_gemm(model: nn.Module) -> None:
    """Stock's `DeepseekV4ForCausalLM.__init__`, after the shell is built: every `Linear` (here the engine-built DSpark
    draft model's; this target's own projections are entries) opts into the FP8 small-M kernel race
    (`use_fp8_small_m_gemm`), so its FP8 block-scale weights keep the FP32 128x128 scales (`weight_scale_block128`) the
    draft's shared expert needs for stock's full-TP piece path (`full_tp_shared_expert_forward`)."""
    from tensorrt_llm._torch.modules.linear import Linear

    for module in model.modules():
        if isinstance(module, Linear):
            module.use_fp8_small_m_gemm = True


def dspark_w2_argmax_op():
    """The draft's one-launch Markov position (`ops/spec/dspark_w2_argmax`) where the device's compute capability is
    10.7 and the build carries the kernel (`available()`), else None. Load time."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return None
    from .ops.spec.dspark_w2_argmax import v41_dspark_w2_argmax

    return v41_dspark_w2_argmax if v41_dspark_w2_argmax.available() else None


def dspark_smallm_gemm_op():
    """The draft's small-M BF16 projection op (`ops/spec/dspark_smallm_gemm`: wq_b and the grouped wo_a at the
    attention-DP decode rows, the stock bits) where the SM107 build carries it, else None."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return None
    from .ops.spec.dspark_smallm_gemm import v41_dspark_smallm_gemm

    return v41_dspark_smallm_gemm if v41_dspark_smallm_gemm.available() else None


def dspark_markov_chain_op():
    """The draft's persistent Markov block (`ops/spec/dspark_markov_chain`, every block position in one launch) where
    the SM107 build carries it, else None; its CTAs spin on each other, so its one-per-SM grid must be co-resident."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return None
    from .ops.spec.dspark_markov_chain import v41_dspark_markov_chain

    return v41_dspark_markov_chain if v41_dspark_markov_chain.available() else None


# Draft rows per rank whose MoE pair the dep target adds inside the post update.
_DRAFT_PAIR_POST_MAX_ROWS = 1024


def arm_dspark_draft(shell: nn.Module) -> None:
    """After load: hand the engine-built DSpark draft the family's ops (Markov position and block, small-M projection)
    and row bounds (the MoE pair in the post update); no draft: nothing to arm."""
    from tensorrt_llm._torch.models.modeling_dspark import DSv4DSparkForCausalLM

    # (the one-engine shell declares draft_model: None, or the draft the engine built)
    draft = shell.draft_model
    if not isinstance(draft, DSv4DSparkForCausalLM):
        return
    from tensorrt_llm.logger import logger

    op = dspark_w2_argmax_op()
    draft.set_markov_position_op(op)
    if op is not None:
        from .ops.spec.dspark_w2_argmax import MIN_ROWS

        logger.info(
            "modeling_v2 deepseek_v41: DSpark draft Markov W2 GEMM + candidates in one launch "
            f"(SM107, unsharded head, >= {MIN_ROWS} rows)"
        )
    # the DSpark draft that takes a Markov position op takes a Markov block and a projection op too
    chain = dspark_markov_chain_op()
    draft.set_markov_chain_op(chain)
    if chain is not None:
        from .ops.spec.dspark_markov_chain import MIN_ROWS

        logger.info(
            "modeling_v2 deepseek_v41: DSpark draft Markov block in one persistent launch "
            f"(SM107, unsharded head, >= {MIN_ROWS} requests, block 4 / 5)"
        )
    gemm = dspark_smallm_gemm_op()
    draft.set_projection_gemm_op(gemm)
    if gemm is not None:
        from .ops.spec.dspark_smallm_gemm import MAX_ROWS, MIN_ROWS

        logger.info(
            "modeling_v2 deepseek_v41: DSpark draft wq_b / grouped wo_a on the SM107 small-M BF16 GEMM "
            f"({MIN_ROWS}..{MAX_ROWS} rows)"
        )
    draft.set_pair_post_max_rows(_DRAFT_PAIR_POST_MAX_ROWS)
