# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one deployment the Kimi K3 Helix16 generation target serves.

The target's decode chain, kernels and caches are built for a single shape of deployment. When the
engine selects the target (``TRTLLM_K3_ULL_GEN=1``), its outer model checks the model config here
when it is built, before any weight is loaded, and refuses anything else instead of serving it
wrong or failing on the first request:

* an SM107 (Rubin) GPU with a Rubin-capable CuTe DSL: the chain's kernels and the target's SM107
  GEMM paths are built for it;
* Helix context parallelism over the chain's 16 ranks, no tensor, pipeline or attention data
  parallelism, routed experts tensor parallel over the 16 ranks (no expert parallelism);
* NVFP4 MLA KV cache with the data-free global scales (``TRTLLM_FP4_MLA_DATA_FREE_SCALES=1``);
* a standalone DSpark drafter of the chain's draft length, whose context pages the target keeps
  in its own KV cache manager (the unified MLA draft cache opt-in);
* a generation server (a disaggregated context server runs this tree's own model).

The KV cache manager checks the rest when it is built (``K3UllCacheManager``: batch size, block
reuse, FP4 MLA V layout, drafter layers, a BF16 or FP32 KDA state), the speculative metadata
refuses logits post-processors and the DSpark worker refuses guided decoding.

Not checked here: that the KDA state dtype (``kv_cache_config.mamba_ssm_cache_dtype``) equals the
context server's. The generation server does not see the context server's configuration when its
model is built. The cache transceiver checks it when the two servers pair: the peer check
(``MambaPolicy.validate_peer_compatible``) compares the per-head and the TP-aggregated SSM and conv
slot sizes of both cache managers and raises, naming ``mamba_ssm_cache_dtype``, when they differ.
"""

import os

from tensorrt_llm._torch.attention_backend.fp4_mla import (
    FP4_MLA_DATA_FREE_SCALES,
    FP4_MLA_DATA_FREE_SCALES_ENV,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm._utils import get_sm_version

from ..ops.chain.k3_ull_chain import ROWS, TP, Q

#: Helix context-parallel ranks of the generation server: the decode chain's group.
CP_SIZE = TP
#: Routed-expert tensor and expert parallelism.
MOE_TP_SIZE = TP
MOE_EP_SIZE = 1
#: DSpark draft length: each request verifies the chain's ``Q`` tokens per step.
DRAFT_LEN = Q - 1
#: Requests per step: the chain serves ``ROWS`` token rows of ``Q`` tokens per request.
MAX_BATCH_SIZE = max(ROWS) // Q
#: The GPU architecture of the chain's kernels (Rubin).
SM_VERSION = 107


def _device_sm_version() -> int:
    return get_sm_version()


def deployment_errors(model_config) -> list[str]:
    """What in ``model_config`` (and the server's environment) the target does not serve."""
    # The executor's helpers (loaded by then); imported here so the cache manager can take the
    # constants above without them.
    from tensorrt_llm._torch.pyexecutor._util import UNIFIED_MLA_DRAFT_CACHE_ENV, KvCacheCreator

    errors = []
    sm_version = _device_sm_version()
    if sm_version != SM_VERSION or not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        errors.append(
            f"an SM{SM_VERSION} GPU with a Rubin-capable CuTe DSL (got SM{sm_version}, Rubin CuTe "
            f"DSL {'available' if IS_CUTLASS_DSL_RUBIN_AVAILABLE else 'unavailable'})"
        )
    mapping = model_config.mapping
    if not mapping.has_cp_helix() or mapping.cp_size != CP_SIZE:
        errors.append(
            f"Helix context parallelism over {CP_SIZE} ranks (got cp_size {mapping.cp_size}, "
            f"Helix {mapping.has_cp_helix()})"
        )
    if mapping.tp_size != 1 or mapping.pp_size != 1:
        errors.append(
            f"tensor and pipeline parallel size 1 (got tp {mapping.tp_size}, pp {mapping.pp_size})"
        )
    if mapping.enable_attention_dp:
        errors.append("no attention data parallelism")
    if mapping.moe_tp_size != MOE_TP_SIZE or mapping.moe_ep_size != MOE_EP_SIZE:
        errors.append(
            f"routed experts MoE TP{MOE_TP_SIZE} EP{MOE_EP_SIZE} (got TP{mapping.moe_tp_size} "
            f"EP{mapping.moe_ep_size})"
        )
    quant_config = model_config.quant_config
    if quant_config is None or not quant_config.quant_mode.has_fp4_kv_cache():
        errors.append("the NVFP4 KV cache (kv_cache_config.dtype nvfp4)")
    if not FP4_MLA_DATA_FREE_SCALES:
        errors.append(f"the data-free FP4 MLA global scales ({FP4_MLA_DATA_FREE_SCALES_ENV}=1)")
    spec_config = model_config.spec_config
    if (
        spec_config is None
        or not spec_config.spec_dec_mode.is_dspark()
        or spec_config.draft_is_embedded_in_target
    ):
        errors.append("a standalone DSpark drafter (speculative_config.decoding_type DSpark)")
    elif spec_config.max_draft_len != DRAFT_LEN:
        errors.append(
            f"DSpark draft length {DRAFT_LEN} (got max_draft_len {spec_config.max_draft_len})"
        )
    if (
        not KvCacheCreator._unified_mla_draft_cache_requested()
        or KvCacheCreator._unified_draft_cache_disabled_by_env()
    ):
        errors.append(
            f"the drafter's context pages in the target's KV cache manager "
            f"({UNIFIED_MLA_DRAFT_CACHE_ENV}=1, TLLM_DSPARK_DISABLE_UNIFIED_DRAFT_CACHE unset)"
        )
    if os.environ.get("TRTLLM_DISAGG_ROLE", "") == "context":
        errors.append("a generation server (TRTLLM_DISAGG_ROLE is 'context')")
    return errors


def validate_generation_deployment(model_config) -> None:
    """Raise ``ValueError`` listing every requirement ``model_config`` misses."""
    errors = deployment_errors(model_config)
    if errors:
        raise ValueError(
            "The Kimi K3 Helix16 generation target (TRTLLM_K3_ULL_GEN=1) needs:\n- "
            + "\n- ".join(errors)
        )


__all__ = [
    "CP_SIZE",
    "DRAFT_LEN",
    "MAX_BATCH_SIZE",
    "MOE_EP_SIZE",
    "MOE_TP_SIZE",
    "SM_VERSION",
    "deployment_errors",
    "validate_generation_deployment",
]
