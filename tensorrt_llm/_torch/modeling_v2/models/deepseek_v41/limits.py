# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What each deepseek_v41 target does not implement: one function per target that returns the reasons a deployment is
refused, empty when the target runs it as the built-in model would.

``route`` selects on these (``NoTarget`` names every reason, so ``auto`` falls back to the built-in model and
``require`` reports them), and each target's constructor raises ``NoTarget`` on the same reasons for what it can see
without the LLM arguments (a direct construction, or a runtime that routing did not see). The targets are on by
default, so every engine setting a target would otherwise ignore is listed here: a setting the built-in model honors
and a target does not implement must send the deployment to the built-in model, never be dropped silently.

The checkpoint, GPU and parallel-layout criteria that pick a target are in ``routing.py``; these are the settings of a
deployment that already has its target's layout.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

# Every family op addresses a CSA2 page as 128 rows (SWA, GLOBAL, INDEX and the compressor state).
TOKENS_PER_BLOCK = 128
# Positions of Engram look-back history per request (the targets' ring, `engram_hash` re-exports it; kept here so
# routing imports no modeling code).
ENGRAM_RING = 16
# Capacity of cep2's Engram request-slot map (`req_slot` in `flash_nvfp4__sm_103__cep2/modeling.py`).
_CEP2_MAX_REQS = 4096
# Environment switches the built-in model honors and the targets do not implement.
_DETERMINISM_ENV = ("FORCE_DETERMINISTIC", "FORCE_MHC_KERNEL_DETERMINISTIC")
_ONE_SIDED_A2A_ENV = (
    "TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL",
    "TRTLLM_NVLINK_ONE_SIDED_A2A_SENTINEL_MAX_TOKENS",
    "TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB",
)
_MEGAMOE_BACKEND = "MEGAMOE_CUTEDSL"
_INDEXER_MAX_CHUNK_SIZE = (
    32768  # the engine's default (CSA2SparseAttentionConfig.indexer_max_chunk_size None)
)
_Q_SPLIT_THRESHOLD = 8192  # CSA2SparseAttentionConfig.q_split_threshold's default


def _sparse_config(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]):
    return getattr(model_config, "sparse_attention_config", None) or getattr(
        llm_args, "sparse_attention_config", None
    )


def _text_config(model_config: ModelConfig):
    cfg = model_config.pretrained_config
    return getattr(cfg, "text_config", None) or cfg


def serves_images(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None) -> bool:
    """Whether this deployment takes image input: a checkpoint with a vision tower, served with the image encoder."""
    vision = getattr(model_config.pretrained_config, "vision_config", None)
    if vision is None or getattr(vision, "num_hidden_layers", 0) <= 0:
        return False
    return not (
        getattr(model_config, "disable_mm_encoder", False)
        or (llm_args is not None and getattr(llm_args, "disable_mm_encoder", False))
    )


def bounded_replay_on_generation(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None
) -> bool:
    """Whether disaggregated remote-tail replay (`bounded_replay_on_generation`) is enabled."""
    return bool(
        (llm_args is not None and getattr(llm_args, "bounded_replay_on_generation", False))
        or (getattr(model_config, "extra_attrs", None) or {}).get(
            "bounded_replay_on_generation", False
        )
    )


def checkpoint_dir(model_config: ModelConfig) -> Optional[str]:
    """The checkpoint directory the config was loaded from, as stock reads it."""
    cfg = model_config.pretrained_config
    return getattr(cfg, "_v41_checkpoint_dir", None) or getattr(cfg, "_name_or_path", None)


def _no_mnnvl() -> bool:
    """True on a platform without MNNVL. Only a process with a GPU can tell: routing in one without (a CPU-only
    check) leaves it to the target's constructor, which runs the same checks on its rank."""
    import torch

    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    return not MnnvlMemory.supports_mnnvl()


def _moe_config(llm_args: Optional[TorchLlmArgs]):
    return getattr(llm_args, "moe_config", None)


def _backend(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) -> Optional[str]:
    """The MoE backend the deployment asks for (``AUTO`` when unset), or None when only the resolved one is known."""
    moe_config = _moe_config(llm_args)
    if moe_config is not None:
        return str(getattr(moe_config, "backend", "AUTO") or "AUTO")
    return None


def _balancer(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]):
    moe_config = _moe_config(llm_args)
    lb = getattr(moe_config, "load_balancer", None) if moe_config is not None else None
    return lb if lb is not None else getattr(model_config, "moe_load_balancer", None)


def _mm_encoder_only(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) -> bool:
    return bool(
        getattr(model_config, "mm_encoder_only", False)
        or (llm_args is not None and getattr(llm_args, "mm_encoder_only", False))
    )


def _encoder_dp_size(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]):
    for cfg in (llm_args, model_config):
        mm = getattr(cfg, "multimodal_config", None) if cfg is not None else None
        dp = getattr(mm, "encoder_data_parallel_size", None)
        if dp is not None:
            return dp
    return None


def _low_precision_moe_combine(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) -> bool:
    moe_config = _moe_config(llm_args)
    return bool(
        getattr(moe_config, "use_low_precision_moe_combine", False)
        or getattr(model_config, "use_low_precision_moe_combine", False)
    )


# `use_low_precision_moe_combine` on SM107 MegaMoE: the NVFP4 combine wire, for DeepSeek-V4.1-Flash's dep decode at
# EP16 and at the 1024-row bucket only; every other bucket and the draft keep the BF16 combine.
MEGAMOE_NVFP4_WIRE_BUCKET = 1024
_NVFP4_WIRE_EP = 16
_NVFP4_WIRE_SHAPE = (5120, 2304, 6, 384)  # hidden, intermediate per expert, top-k, routed experts
_NVFP4_WIRE_SLOTS = (384, 400)


def megamoe_nvfp4_wire_unmet(
    *, ep: int, hidden: int, inter: int, top_k: int, experts: int, num_slots: int, max_tokens: int
) -> List[str]:
    """Why the NVFP4 combine wire does not apply to this MegaMoE deployment (empty: it applies at the 1024 bucket)."""
    unmet = []
    if ep != _NVFP4_WIRE_EP:
        unmet.append(f"EP {_NVFP4_WIRE_EP} (got {ep})")
    if (hidden, inter, top_k, experts) != _NVFP4_WIRE_SHAPE:
        unmet.append(
            "DeepSeek-V4.1-Flash's experts (hidden 5120, intermediate 2304, top-6, 384 experts; got "
            f"{hidden}, {inter}, top-{top_k}, {experts})"
        )
    if num_slots not in _NVFP4_WIRE_SLOTS:
        unmet.append(f"384 or 400 expert slots (got {num_slots})")
    if max_tokens and max_tokens < MEGAMOE_NVFP4_WIRE_BUCKET:
        unmet.append(
            f"a ladder with the {MEGAMOE_NVFP4_WIRE_BUCKET}-row bucket (max_num_tokens {max_tokens})"
        )
    return unmet


def _is_megamoe(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) -> bool:
    backend = _backend(model_config, llm_args)
    resolved = (
        backend if backend not in (None, "AUTO") else getattr(model_config, "moe_backend", None)
    )
    return str(resolved or "").upper() == _MEGAMOE_BACKEND


def replica_deterministic_select(mapping) -> bool:
    """Whether `mapping` is one of several identical attention replicas (`Mapping.split_tp_replicas`: PP counts
    replicas), whose top-k selections then take tied keys lowest column first so every replica gets the same bits."""
    return mapping.pp_size > 1 and not mapping.has_pp()


def require_peer_memory(model_config: ModelConfig) -> None:
    """Check the actual TP placement collectively at construction, before creating workspaces."""
    import torch
    from cuda.bindings import driver as cuda

    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.distributed.peer_buffers import (
        device_supports_fabric,
        peer_host_ids,
        peer_host_info,
    )
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    mapping = model_config.mapping
    # Routing agrees on *_refused across all ranks. Direct construction has no such
    # agreement, so its rank-local MNNVL check belongs in this exchange.
    multi_node = mapping.is_multi_node()
    no_mnnvl = False
    reason = ipc_error = error = None
    if not multi_node:
        # A host can expose eight GPUs but run only four of the eight ranks.
        mismatch = (
            f"ranks span hosts but gpus_per_node={mapping.gpus_per_node} describes a single host. "
            "Set gpus_per_node to the number of ranks per host. CUDA IPC is host-local"
        )
        # The built-in attention-TP path would open the same invalid IPC handles under auto.
        if mapping.enable_attention_dp:
            reason = mismatch
        else:
            ipc_error = mismatch
    try:
        if mapping.enable_attention_dp or multi_node:
            no_mnnvl = _no_mnnvl()
        if multi_node and not no_mnnvl:
            device = torch.cuda.current_device()
            if not device_supports_fabric(device):
                reason = "the GPU does not support CUDA fabric handles"
            elif not _is_megamoe(model_config, None):
                handles = MnnvlMemory.get_allocation_prop(device).requestedHandleTypes
                if (
                    handles
                    == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
                ):
                    reason = "MNNVL uses host-local POSIX file descriptors"
    except Exception as exc:  # noqa: BLE001 -- report after every peer has joined
        error = f"{type(exc).__name__}: {exc}"

    peers = Distributed.get(mapping).tp_allgather(
        (peer_host_info(), no_mnnvl, reason, ipc_error, error), small_payload=True
    )
    hosts = peer_host_ids([host for host, *_ in peers])
    cross_host = len(set(hosts)) > 1
    for rank, (_, _, _, ipc_error, error) in enumerate(peers):
        if cross_host and ipc_error:
            error = ipc_error
        if error is not None:
            raise RuntimeError(f"Peer memory check failed on rank {rank}: {error}")
    for rank, (_, no_mnnvl, reason, _, _) in enumerate(peers):
        if no_mnnvl:
            raise NoTarget(f"Rank {rank}: the selected DeepSeek-V4.1 layout requires MNNVL")
        if cross_host and reason:
            raise NoTarget(
                f"DeepSeek-V4.1 requires all ranks on one host or in one NVLink domain with CUDA "
                f"fabric handles. Rank {rank}: {reason}"
            )


def _split_desc(model_config: ModelConfig) -> str:
    m = getattr(model_config, "mapping", None)
    if m is None:
        return ""
    return (
        f"world_size={m.world_size} tp={m.tp_size} pp={m.pp_size} cp={m.cp_size} "
        f"attention_dp={m.enable_attention_dp} moe_tp={m.moe_tp_size} moe_ep={m.moe_ep_size}"
    )


def _common_refused(
    model_config: ModelConfig,
    llm_args: Optional[TorchLlmArgs],
    *,
    fp8_staging: bool = True,
    cute_dsl_topk: bool = True,
) -> List[str]:
    """The settings no deepseek_v41 target implements.

    ``fp8_staging``: the target stages the CSA2 cache in E4M3 (False: in bf16, as the sm120 target's FA2 attention).
    ``cute_dsl_topk``: the target selects with the CuTe DSL radix top-k (False: with its own top-k kernel).
    """
    refused = []
    if llm_args is not None:
        tokens_per_block = llm_args.kv_cache_config.tokens_per_block
        if tokens_per_block != TOKENS_PER_BLOCK:
            refused.append(
                f"kv_cache_config.tokens_per_block {tokens_per_block} (the targets address "
                f"{TOKENS_PER_BLOCK}-row CSA2 pages)"
            )
        if getattr(llm_args, "torch_compile_config", None) is not None:
            refused.append("torch_compile_config (the targets run no torch.compile pass)")
        prefill_backend = str(getattr(llm_args, "prefill_cuda_graph_backend", "disabled"))
        if prefill_backend.lower().endswith("piecewise"):
            refused.append(
                "prefill_cuda_graph_backend piecewise (the targets capture no piecewise prefill graphs)"
            )
        load_format = getattr(llm_args, "load_format", None)
        if str(getattr(load_format, "name", load_format)).upper() == "DUMMY":
            refused.append(
                "load_format dummy (the targets load the checkpoint's tables and NVFP4 experts)"
            )
        if getattr(llm_args, "orchestrator_type", None) == "ray":
            refused.append(
                "orchestrator_type ray (the targets' collectives and Engram exchange run on the MPI session)"
            )
    if _mm_encoder_only(model_config, llm_args):
        refused.append(
            "mm_encoder_only (the deepseek_v41 targets serve full LLM or image+text deployments)"
        )
    if serves_images(model_config, llm_args):
        dp_size = _encoder_dp_size(model_config, llm_args)
        if dp_size is not None:
            refused.append(
                f"multimodal_config.encoder_data_parallel_size={dp_size} (the deepseek_v41 image "
                "targets run the vision encoder locally per rank)"
            )
    if getattr(model_config, "lora_config", None) is not None or (
        llm_args is not None and getattr(llm_args, "lora_config", None) is not None
    ):
        refused.append("LoRA (lora_config; the built-in model refuses it too)")
    from tensorrt_llm._utils import mpi_disabled

    if mpi_disabled():
        refused.append(
            "TLLM_DISABLE_MPI=1 (the targets' collectives and Engram exchange run on the MPI session)"
        )
    for name in _DETERMINISM_ENV:
        if os.environ.get(name, "0") == "1":
            refused.append(
                f"{name}=1 (the targets' Hyper-Connection and MoE kernels pin no deterministic tactics)"
            )
    # Engram's tokenizer and the node-shared table key come from the checkpoint directory the config was loaded from
    # (`ModelConfig.from_pretrained` fills `_name_or_path`; the composite's travels on the text config).
    if not os.path.isdir(checkpoint_dir(model_config) or ""):
        refused.append(
            "a config without its checkpoint directory (`_name_or_path`; load it with ModelConfig.from_pretrained)"
        )
    # The targets' indexer is built for the released checkpoints' candidate-consumer layers (index-source layers after
    # `candidate_source_layer_id` score the source's candidates); a checkpoint without one is the built-in model's.
    if getattr(_text_config(model_config), "candidate_source_layer_id", None) is None:
        refused.append(
            "a checkpoint without candidate_source_layer_id (the targets' indexer reads candidates)"
        )
    sparse = _sparse_config(model_config, llm_args)
    if sparse is not None and getattr(sparse, "algorithm", None) == "csa2":
        # The sm103 targets select with the engine's exact top-k (radix, or the hint-free self-sampling GVR engine
        # under `enable_heuristic_topk`), score decode rows with DeepGEMM and stage the cache in E4M3; the sm120 target
        # stages in bf16 and selects with its own CUDA radix top-k (`fp8_staging` / `cute_dsl_topk` False).
        if getattr(sparse, "enable_heuristic_topk", False) and not getattr(
            sparse, "use_self_sampling_topk", True
        ):
            refused.append(
                "sparse_attention_config.use_self_sampling_topk false (the targets run the hint-free "
                "self-sampling GVR engine, not the temporal-hint one)"
            )
        if getattr(sparse, "use_gvr_emission", False):
            refused.append("sparse_attention_config.use_gvr_emission")
        if getattr(sparse, "use_cute_dsl_paged_mqa_logits", False):
            refused.append(
                "sparse_attention_config.use_cute_dsl_paged_mqa_logits (the targets score decode rows with "
                "DeepGEMM's paged MQA logits)"
            )
        staging = getattr(sparse, "use_fp8_staging", None)
        if staging is not None and bool(staging) != fp8_staging:
            refused.append(
                f"sparse_attention_config.use_fp8_staging {str(bool(staging)).lower()} (the target stages the cache "
                f"in {'E4M3' if fp8_staging else 'bf16'})"
            )
        chunk = getattr(sparse, "indexer_max_chunk_size", None)
        if chunk is not None and chunk != _INDEXER_MAX_CHUNK_SIZE:
            refused.append(
                f"sparse_attention_config.indexer_max_chunk_size {chunk} (the targets' prefill indexer merges "
                f"requests up to {_INDEXER_MAX_CHUNK_SIZE} rows)"
            )
        if not getattr(sparse, "skip_indexer_for_short_seqs", True):
            refused.append("sparse_attention_config.skip_indexer_for_short_seqs false")
        if cute_dsl_topk and not getattr(sparse, "use_cute_dsl_topk", True):
            refused.append(
                "sparse_attention_config.use_cute_dsl_topk false (the targets select with the CuTe DSL radix Top-K)"
            )
    spec_config = getattr(model_config, "spec_config", None)
    if spec_config is not None:
        drafts = max(
            int(getattr(spec_config, "max_draft_len", 0) or 0),
            int(getattr(spec_config, "max_total_draft_tokens", 0) or 0),
        )
        look_back = int(getattr(_text_config(model_config), "engram_max_ngram_size", 4)) - 1
        # A step writes its `1 + drafts` positions at `pos % ENGRAM_RING`; after a step that rejects every draft the
        # next one reads the `look_back` positions before its first, which the last drafts must not have overwritten.
        if drafts + look_back > ENGRAM_RING:
            refused.append(
                f"{drafts} draft tokens per step (the Engram look-back ring holds {ENGRAM_RING} positions and the "
                f"look-back reads {look_back} of them: at most {ENGRAM_RING - look_back} drafts)"
            )
    return refused


def _balancer_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs], what: str
) -> List[str]:
    """An expert load balancer on a path that places every expert once, contiguously: the engine would build its
    balancer (and the warmup placement) around layers that never register with it."""
    if _balancer(model_config, llm_args) is None:
        return []
    return [f"moe_config.load_balancer ({what} places every expert once, contiguously: no EPLB)"]


def _backend_refused(model_config, llm_args, implemented, what: str) -> List[str]:
    backend = _backend(model_config, llm_args)
    if backend is None or backend == "AUTO" or backend in implemented:
        return []
    return [f"moe_config.backend {backend} ({what} runs {' or '.join(implemented)})"]


def _env_refused(names, what: str) -> List[str]:
    return [f"{name} (not read by {what})" for name in names if os.environ.get(name) is not None]


def _spec_refused(model_config: ModelConfig, what: str) -> List[str]:
    spec_config = getattr(model_config, "spec_config", None)
    if spec_config is None:
        return []
    if not spec_config.spec_dec_mode.is_dspark():
        return [
            f"speculative decoding {spec_config.spec_dec_mode.name} ({what} implements DSpark or none)"
        ]
    if getattr(spec_config, "enable_confidence_scheduling", False):
        return [
            f"speculative_config.enable_confidence_scheduling ({what} verifies the same number of draft tokens "
            "for every request of a step)"
        ]
    return []


def _dep2_balancer_refused(model_config, llm_args, sm_version: int) -> List[str]:
    """DEP2 learns one slot per expert from context tokens on SM107."""
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    if sm_version != 107:
        return _balancer_refused(model_config, llm_args, "dep2's MoE")
    for lb in (model_config.moe_load_balancer, _balancer(model_config, llm_args)):
        if lb is None:
            continue
        if not isinstance(lb, MoeLoadBalancerConfig) or lb.layer_updates_per_iter:
            return ["DEP2 requires standard warmup placement with layer_updates_per_iter=0"]
        if lb.initial_global_assignments is not None:
            return ["DEP2 learns from traffic and cannot take initial_global_assignments"]
        if lb.num_slots != _text_config(model_config).n_routed_experts:
            return ["DEP2 requires one slot per expert"]
        if lb.warmup_placement is None or lb.warmup_placement.min_pos != 0:
            return ["DEP2 requires warmup_placement with min_pos=0 to count context rows"]
    return []


def dep2_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None, *, sm_version: int = 103
) -> List[str]:
    """What the dep2 target (context role: 2 ranks, attention DP, CuTe-DSL grouped-GEMM experts over its own NVLink
    one-sided all-to-all) does not run."""
    refused = _common_refused(model_config, llm_args)
    rt = remote_tail_refusal(
        bounded_replay_on_generation(model_config, llm_args), True, _split_desc(model_config)
    )
    if rt is not None:
        refused.append(rt)
    spec_config = getattr(model_config, "spec_config", None)
    if spec_config is not None and sm_version == 107:
        refused += _spec_refused(model_config, "dep2")
        if spec_config.spec_dec_mode.is_dspark() and not spec_config.draft_is_embedded_in_target:
            refused.append("SM107 dep2 requires an embedded DSpark draft")
    elif spec_config is not None:
        refused.append(
            f"speculative decoding {spec_config.spec_dec_mode.name} (dep2 is the context role and has no "
            "speculative path)"
        )
    if getattr(getattr(model_config, "mapping", None), "enable_lm_head_tp_in_adp", False):
        refused.append("enable_lm_head_tp_in_adp (dep2 keeps the lm_head whole under attention DP)")
    if sm_version == 107 and bounded_replay_on_generation(model_config, llm_args):
        refused.append("SM107 dep2 has no remote-tail replay (`bounded_replay_on_generation`)")
    if sm_version == 107:
        requested = _backend(model_config, llm_args)
        resolved = model_config.moe_backend
        if resolved not in ("CUTEDSL", "CUTEDSL_FC12") or requested not in (None, "AUTO", resolved):
            refused.append(
                f"SM107 dep2 needs CUTEDSL or CUTEDSL_FC12, requested {requested}, resolved {resolved}"
            )
        moe = _moe_config(llm_args)
        if model_config.moe_disable_finalize_fusion or (
            moe is not None and moe.disable_finalize_fusion
        ):
            refused.append("SM107 dep2 requires fused finalization")
        text = _text_config(model_config)
        ngram = getattr(text, "engram_max_ngram_size", 1)
        tables = getattr(text, "engram_n_heads", 0) * (ngram - 1)
        if tables % 2:
            refused.append(f"{tables} Engram table heads (SM107 dep2 splits them over two ranks)")
        groups = getattr(text, "o_groups", None)
        if groups is not None and groups != 8:
            refused.append(f"o_groups {groups} (SM107 dep2's fused attention writes 8 groups)")
    else:
        refused += _backend_refused(model_config, llm_args, ("CUTEDSL",), "dep2's MoE")
    refused += _dep2_balancer_refused(model_config, llm_args, sm_version)
    if _low_precision_moe_combine(model_config, llm_args):
        refused.append(
            "moe_config.use_low_precision_moe_combine (dep2's all-to-all combines in bf16)"
        )
    refused += _env_refused(_ONE_SIDED_A2A_ENV, "dep2's all-to-all")
    # The experts exchange their rows only over the NVLink one-sided all-to-all, which needs MNNVL (the engine's
    # strategy selection, `NVLinkOneSided.is_platform_supported`, asks the same; GB300 NVL72 always has it).
    if llm_args is not None and _no_mnnvl():
        refused.append(
            "a platform without MNNVL (dep2's experts run over the NVLink one-sided all-to-all)"
        )
    # The attention block is replicated (attention DP), so every rank runs all the query heads: the sparse decode and
    # shared-bank context kernels serve 64.
    heads = getattr(_text_config(model_config), "num_attention_heads", None)
    if heads is not None and heads != 64:
        refused.append(f"num_attention_heads {heads} (dep2's attention kernels run 64 query heads)")
    return refused


def cep2_refused(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None) -> List[str]:
    """What the cep2 target (context role: 2 ranks scheduled as tensor parallelism, attention context
    parallelism, CuTe-DSL grouped-GEMM experts over its own NVLink one-sided all-to-all) does not run."""
    refused = _common_refused(model_config, llm_args)
    if bounded_replay_on_generation(model_config, llm_args):
        refused.append("bounded_replay_on_generation (cep2 has no remote-tail replay)")
    if serves_images(model_config, llm_args):
        refused.append(
            "a checkpoint with a vision tower served with its image encoder (cep2 has no image "
            "class; set disable_mm_encoder=True to run it on text requests)"
        )
    if getattr(llm_args, "enable_return_routed_experts", False) or getattr(
        model_config, "enable_return_routed_experts", False
    ):
        refused.append(
            "enable_return_routed_experts (cep2's MoE path does not populate RouteCapture)"
        )
    beam_width = getattr(llm_args, "max_beam_width", None)
    if beam_width is None:
        beam_width = getattr(model_config, "max_beam_width", 1)
    if beam_width is not None and int(beam_width) > 1:
        refused.append(f"max_beam_width {beam_width} (CSA2 and cep2 support beam width 1 only)")
    max_batch_size = getattr(llm_args, "max_batch_size", None)
    if max_batch_size is None:
        max_batch_size = getattr(model_config, "max_batch_size", None)
    if max_batch_size is not None and int(max_batch_size) > _CEP2_MAX_REQS:
        refused.append(
            f"max_batch_size {max_batch_size} (cep2's Engram request-slot map holds at most "
            f"{_CEP2_MAX_REQS} requests)"
        )
    text = _text_config(model_config)
    kv_cfg = getattr(llm_args, "kv_cache_config", None)
    if kv_cfg is not None and bool(getattr(kv_cfg, "enable_block_reuse", True)):
        from tensorrt_llm._torch.configs.deepseek_v41 import (
            bounded_replay_tokens,
            decoder_bounded_replay_enabled,
            encoder_replay_enabled,
        )

        # With block reuse on and Encoder replay off, an odd partial-prefix hit (e.g. 255 -> 253)
        # reads raw ratio-2 compressor state at an interior even position that only the writer rank
        # computed (`_cp_state` publishes chunk endpoints only). Encoder replay adjusts odd hits to
        # replay that partner row instead.
        max_num_tokens = getattr(llm_args, "max_num_tokens", None)
        window_size = int(getattr(text, "sliding_window", None) or TOKENS_PER_BLOCK)
        if not decoder_bounded_replay_enabled():
            encoder_on = False
        else:
            try:
                replay_window = max(window_size, bounded_replay_tokens(window_size))
                encoder_on = encoder_replay_enabled(
                    max_num_tokens=max_num_tokens, replay_window=replay_window
                )
            except ValueError as exc:
                refused.append(str(exc))
                encoder_on = True
        if not encoder_on:
            refused.append(
                "kv_cache_config.enable_block_reuse without Encoder replay "
                "(TRTLLM_V41_ENCODER_REPLAY=0, TRTLLM_V41_DECODER_BOUNDED_REPLAY=0, or "
                "max_num_tokens <= bounded replay window; odd partial-prefix hits would read "
                "unpublished ratio-2 compressor state on the peer)"
            )
    spec_config = getattr(model_config, "spec_config", None)
    if spec_config is not None:
        refused.append(
            f"speculative decoding {spec_config.spec_dec_mode.name} (cep2 is the context role and has no "
            "speculative path)"
        )
    if model_config.extra_attrs.get("breakable_prefill_cuda_graph", False):
        refused.append("breakable_prefill_cuda_graph (cep2 runs context steps eagerly)")
    refused += _backend_refused(model_config, llm_args, ("CUTEDSL",), "cep2's MoE")
    refused += _balancer_refused(model_config, llm_args, "cep2's MoE")
    if _low_precision_moe_combine(model_config, llm_args):
        refused.append(
            "moe_config.use_low_precision_moe_combine (cep2's all-to-all combines in bf16)"
        )
    refused += _env_refused(_ONE_SIDED_A2A_ENV, "cep2's all-to-all")
    # The experts exchange their rows only over the NVLink one-sided all-to-all, which needs MNNVL (the engine's
    # strategy selection, `NVLinkOneSided.is_platform_supported`, asks the same; GB300 NVL72 always has it).
    if _no_mnnvl():
        refused.append(
            "a platform without MNNVL (cep2's experts run over the NVLink one-sided all-to-all)"
        )
    # The attention block is replicated on both ranks (attention context parallelism), so every rank runs all the
    # query heads: the sparse decode and shared-bank context kernels serve 64.
    heads = getattr(text, "num_attention_heads", None)
    if heads is not None and heads != 64:
        refused.append(f"num_attention_heads {heads} (cep2's attention kernels run 64 query heads)")
    window = getattr(text, "sliding_window", None)
    if window is not None and int(window) != TOKENS_PER_BLOCK:
        refused.append(
            f"sliding_window {window} (cep2's SWA kernels and paged window plan run a "
            f"{TOKENS_PER_BLOCK}-token window)"
        )
    return refused


def dep_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None, *, sm_version: int = 103
) -> List[str]:
    """What the dep target (generation role: 8 or 32 ranks on SM103, 16 on SM107, attention DP; the TRTLLM fp4 runner
    over the NVLink one-sided all-to-all, or the fused MegaMoE kernel) does not run."""
    refused = _common_refused(model_config, llm_args) + _spec_refused(model_config, "dep")
    rt = remote_tail_refusal(
        bounded_replay_on_generation(model_config, llm_args), False, _split_desc(model_config)
    )
    if rt is not None:
        refused.append(rt)
    refused += _backend_refused(model_config, llm_args, ("TRTLLM", _MEGAMOE_BACKEND), "dep's MoE")
    if _is_megamoe(model_config, llm_args):
        refused += _megamoe_refused(model_config, llm_args, sm_version=sm_version)
    else:
        refused += _balancer_refused(model_config, llm_args, "dep's TRTLLM-runner MoE")
        if _low_precision_moe_combine(model_config, llm_args):
            refused.append(
                "moe_config.use_low_precision_moe_combine (dep's TRTLLM-runner MoE combines in bf16)"
            )
        refused += _env_refused(_ONE_SIDED_A2A_ENV, "dep's all-to-all")
    # Every dep world spans GB300 nodes: the TRTLLM-runner experts exchange their rows only over the NVLink one-sided
    # all-to-all and the Engram exchange maps its peer buffers over MNNVL (the engine's strategy selection,
    # `NVLinkOneSided.is_platform_supported`, asks the same; GB300 NVL72 always has it).
    if llm_args is not None and _no_mnnvl():
        refused.append(
            "a platform without MNNVL (dep's experts and Engram exchange run over NVLink peer memory)"
        )
    # The attention block is replicated (attention DP), so every rank runs all the query heads: the sparse decode and
    # shared-bank context kernels serve 64.
    heads = getattr(_text_config(model_config), "num_attention_heads", None)
    if heads is not None and heads != 64:
        refused.append(f"num_attention_heads {heads} (dep's attention kernels run 64 query heads)")
    return refused


def megamoe_combine_format(
    model_config: ModelConfig,
    cfg,
    llm_args: Optional[TorchLlmArgs] = None,
    *,
    sm_version: int = 103,
) -> str:
    from tensorrt_llm._torch.model_config import resolve_megamoe_combine_format
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
    from tensorrt_llm._torch.moe.core.mega_moe.workspace import SUPPORTED_COMBINE_FORMATS

    low_precision = _low_precision_moe_combine(model_config, llm_args)
    combine = resolve_megamoe_combine_format(
        model_config, low_precision=low_precision and sm_version != 107
    )
    if sm_version == 107 and combine != "bf16":
        raise NoTarget("SM107 MegaMoE requires BF16 combine")
    if combine not in SUPPORTED_COMBINE_FORMATS:
        raise NoTarget(f"unsupported MEGAMOE_COMBINE_FORMAT={combine!r}")
    if combine != "bf16":
        # SharedExpertFp8 allocates one expert and one scale per full 128 x 128 tile.
        shared = getattr(cfg, "n_shared_experts", 1)
        if shared != 1:
            raise NoTarget(f"n_shared_experts {shared} (MegaMoE needs one shared expert)")
        for name in ("hidden_size", "moe_intermediate_size"):
            width = getattr(cfg, name, 0) or 0
            if width <= 0 or width % 128:
                raise NoTarget(f"{name} {width} (expected a positive multiple of 128)")
    return combine


def _megamoe_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs], *, sm_version: int = 103
) -> List[str]:
    """The MegaMoE settings the dep target does not run: the online and dynamic balancers, a slot count the kernel
    cannot place, a MoE token cap below the engine's (stock runs such a step as several lockstep launches; the target
    launches each step whole), an unknown combine format, and localized (uGPU) expert weights."""
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    refused = []
    balancer = _balancer(model_config, llm_args)
    if sm_version == 107:
        if _low_precision_moe_combine(model_config, llm_args):
            text = _text_config(model_config)
            experts = int(getattr(text, "n_routed_experts", 0) or 0)
            slots = getattr(balancer, "num_slots", None) if balancer is not None else None
            cap = getattr(llm_args, "max_num_tokens", None) or getattr(
                model_config, "max_num_tokens", 0
            )
            unmet = megamoe_nvfp4_wire_unmet(
                ep=model_config.mapping.moe_ep_size,
                hidden=int(getattr(text, "hidden_size", 0) or 0),
                inter=int(getattr(text, "moe_intermediate_size", 0) or 0),
                top_k=int(getattr(text, "num_experts_per_tok", 0) or 0),
                experts=experts,
                num_slots=int(slots or experts),
                max_tokens=int(cap or 0),
            )
            if unmet:
                refused.append(
                    "moe_config.use_low_precision_moe_combine on SM107 MegaMoE (the NVFP4 combine wire of the "
                    f"{MEGAMOE_NVFP4_WIRE_BUCKET}-row bucket) needs " + "; ".join(unmet)
                )
        for lb in (model_config.moe_load_balancer, balancer):
            if (
                lb is not None
                and lb.mode == "standard"
                and lb.initial_global_assignments is not None
            ):
                refused.append("SM107 MegaMoE cannot take initial_global_assignments")
                break
    if balancer is not None:
        mode = getattr(balancer, "mode", "standard")
        if mode != "standard":
            refused.append(
                f"moe_config.load_balancer.mode {mode!r} with {_MEGAMOE_BACKEND} (dep implements the static and "
                "the warmup placement)"
            )
        updates = int(getattr(balancer, "layer_updates_per_iter", 0) or 0)
        if updates > 0:
            refused.append(
                f"moe_config.load_balancer.layer_updates_per_iter {updates} (dep implements the static and the "
                "warmup placement, not the online balancer)"
            )
        num_slots = getattr(balancer, "num_slots", None)
        experts = int(getattr(_text_config(model_config), "n_routed_experts", 0) or 0)
        ep = model_config.mapping.moe_ep_size
        if num_slots is not None and (num_slots % ep or num_slots < experts):
            refused.append(
                f"moe_config.load_balancer.num_slots {num_slots} (must be a multiple of EP {ep} and at least "
                f"{experts})"
            )
    moe_config = _moe_config(llm_args)
    cap = getattr(moe_config, "max_num_tokens", None)
    engine_cap = getattr(llm_args, "max_num_tokens", None)
    if cap is not None and engine_cap is not None and int(cap) < int(engine_cap):
        refused.append(
            f"moe_config.max_num_tokens {cap} below max_num_tokens {engine_cap} (dep's MegaMoE launches each step "
            "whole, without MoE chunking)"
        )
    try:
        combine = megamoe_combine_format(
            model_config, _text_config(model_config), llm_args, sm_version=sm_version
        )
    except NoTarget as error:
        refused.append(str(error))
        combine = None
    layout = os.environ.get("MEGAMOE_UGPU_LAYOUT", "none")
    if layout != "none":
        refused.append(
            f"MEGAMOE_UGPU_LAYOUT={layout} (dep's MegaMoE keeps every expert's weights in the standard layout)"
        )
    # Quantized combine runs the shared expert separately, without fused weight packing.
    fuse = getattr(moe_config, "megamoe_fuse_shared_expert", None)
    if fuse is None:
        fuse = getattr(model_config, "megamoe_fuse_shared_expert", False)
    if fuse and combine == "bf16":
        if sm_version == 107:
            refused.append("SM107 requires a separate shared expert")
        text = _text_config(model_config)
        hidden = int(getattr(text, "hidden_size", 0) or 0)
        inter = int(getattr(text, "moe_intermediate_size", 0) or 0)
        shared = getattr(text, "n_shared_experts", 0)
        if shared != 1 or hidden % 512 or (2 * inter) % 512:
            refused.append(
                f"moe_config.megamoe_fuse_shared_expert with n_shared_experts {shared}, hidden_size {hidden}, "
                f"moe_intermediate_size {inter} (dep fuses exactly one shared expert whose H and 2*I are multiples "
                "of 512)"
            )
    return refused


def _tep8_allreduce_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]
) -> List[str]:
    """An all-reduce strategy or platform under which tep8's split boundaries get no one-shot Lamport workspace (the
    engine's `mhc_lamport_allreduce`: AUTO or MNNVL over MNNVL for a group spanning trays, AUTO or ONESHOT inside one
    node)."""
    strategy = getattr(model_config, "allreduce_strategy", None)
    if strategy is None:
        strategy = getattr(llm_args, "allreduce_strategy", None)
    name = str(getattr(strategy, "name", strategy or "AUTO")).upper()
    mapping = model_config.mapping
    multi_node = mapping.world_size > mapping.gpus_per_node  # `Mapping.is_multi_node`
    allowed = ("AUTO", "MNNVL") if multi_node else ("AUTO", "ONESHOT")
    refused = []
    if name not in allowed:
        refused.append(
            f"allreduce_strategy {name} (tep8's split boundaries all-reduce with the one-shot Lamport kernel: "
            f"{' or '.join(allowed)} {'across trays' if multi_node else 'inside a node'})"
        )
    if multi_node:
        # Across trays the Lamport workspace and the Engram all-gather map their peer buffers over MNNVL (GB300 NVL72
        # always has it; the dep targets ask the same).
        if llm_args is not None and _no_mnnvl():
            refused.append(
                "a platform without MNNVL (tep8's split boundaries and Engram gathers span trays over NVLink peer "
                "memory)"
            )
    return refused


def _tp16_replicas_refused(model_config: ModelConfig) -> List[str]:
    """The TP16 layout's attention-replica mapping (`Mapping.split_tp_replicas`, as its ModelCores build it), which
    some MPI topologies cannot give."""
    from tensorrt_llm._utils import mpi_disabled

    mapping = model_config.mapping
    # Without MPI `_common_refused` names the refusal; the replica split itself needs MPI.
    if mapping.world_size != 16 or mpi_disabled():
        return []
    try:
        mapping.split_tp_replicas(2, moe_tp_size=4, moe_ep_size=2)
    except ValueError as exc:
        return [f"TP16 attention replicas: {exc}"]
    return []


def tep8_refused(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None) -> List[str]:
    """What the tep8 target (generation role: 8 ranks of tensor-parallel attention, the TRTLLM fp4 runner over moe
    tp4 x ep2) does not run."""
    refused = _common_refused(model_config, llm_args) + _spec_refused(model_config, "tep8")
    rt = remote_tail_refusal(
        bounded_replay_on_generation(model_config, llm_args), False, _split_desc(model_config)
    )
    if rt is not None:
        refused.append(rt)
    refused += _backend_refused(model_config, llm_args, ("TRTLLM",), "tep8's MoE")
    sparse = _sparse_config(model_config, llm_args)
    q_split = getattr(sparse, "q_split_threshold", _Q_SPLIT_THRESHOLD)
    if getattr(sparse, "algorithm", None) == "csa2" and q_split != _Q_SPLIT_THRESHOLD:
        refused.append(
            f"sparse_attention_config.q_split_threshold {q_split} (tep8's prefill indexer does not split its "
            "queries across ranks)"
        )
    refused += _balancer_refused(model_config, llm_args, "tep8's MoE")
    inter = int(getattr(_text_config(model_config), "moe_intermediate_size", 0) or 0)
    # the shared expert's split; the routed experts' moe tp divides it
    tp = model_config.mapping.tp_size
    if inter % tp:
        refused.append(
            f"moe_intermediate_size {inter} (tep8 splits the experts' intermediate dimension over tp {tp})"
        )
    refused += _tep8_allreduce_refused(model_config, llm_args)
    refused += _tp16_replicas_refused(model_config)
    return refused


def ll_tep16_unmet(model_config: ModelConfig, *, sm_version: int) -> List[str]:
    """The facts of the GB300 low-latency generation server, the tep8 target's one SM103 TP16 deployment, that this
    deployment does not meet; [] on other GPUs and layouts."""
    from tensorrt_llm._utils import normalize_disagg_role

    mapping = model_config.mapping
    if sm_version != 103 or not (
        mapping.tp_size == 16 and mapping.moe_tp_size == mapping.moe_ep_size == 4
    ):
        return []
    unmet = []
    role = os.environ.get("TRTLLM_DISAGG_ROLE")
    if normalize_disagg_role(role) != "generation":
        unmet.append(
            f"TRTLLM_DISAGG_ROLE={role!r} (SM103 TP16 serves only a disaggregated generation server)"
        )
    if model_config.max_batch_size != 1:
        unmet.append(
            f"max_batch_size {model_config.max_batch_size} (SM103 TP16 serves one request at a time)"
        )
    graphs = tuple(model_config.cuda_graph_batch_sizes)
    if graphs != (1,):
        unmet.append(
            f"CUDA graph batch sizes {graphs} (SM103 TP16 captures only the decode graph of batch 1)"
        )
    spec = model_config.spec_config
    if not (
        spec is not None
        and spec.spec_dec_mode.is_dspark()
        and spec.draft_is_embedded_in_target
        and spec.max_draft_len == spec.block_size == 5
        and spec.use_rejection_sampling
    ):
        unmet.append(
            "speculative decoding other than an embedded DSpark draft with max_draft_len 5 and "
            "use_rejection_sampling (SM103 TP16 verifies six rows a step)"
        )
    return unmet


def sm120_tp4_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None
) -> List[str]:
    """What the sm120 target (RTX PRO 6000: four ranks of one node, tensor-parallel attention, the MXFP4 experts
    as W4A8 on CUTLASS over moe tp2 x ep2) does not run."""
    refused = _common_refused(model_config, llm_args, fp8_staging=False, cute_dsl_topk=False)
    spec_config = getattr(model_config, "spec_config", None)
    if spec_config is not None:
        refused.append(
            f"speculative decoding {spec_config.spec_dec_mode.name} (the sm120 target runs without "
            "speculative decoding)"
        )
    if bounded_replay_on_generation(model_config, llm_args):
        refused.append("bounded_replay_on_generation (the sm120 target has no remote-tail replay)")
    if serves_images(model_config, llm_args):
        refused.append(
            "a checkpoint with a vision tower served with its image encoder (the sm120 target has no image class; "
            "set disable_mm_encoder=True to run it on text requests)"
        )
    refused += _backend_refused(model_config, llm_args, ("CUTLASS",), "the sm120 target's MoE")
    refused += _balancer_refused(model_config, llm_args, "the sm120 target's MoE")
    mapping = model_config.mapping
    if mapping.world_size > mapping.gpus_per_node:
        refused.append(
            f"{mapping.world_size} ranks over nodes of {mapping.gpus_per_node} GPUs (the sm120 target runs its "
            "four ranks on one node)"
        )
    sparse = _sparse_config(model_config, llm_args)
    q_split = getattr(sparse, "q_split_threshold", _Q_SPLIT_THRESHOLD)
    if getattr(sparse, "algorithm", None) == "csa2" and q_split != _Q_SPLIT_THRESHOLD:
        refused.append(
            f"sparse_attention_config.q_split_threshold {q_split} (the sm120 target's prefill indexer does "
            "not split its queries across ranks)"
        )
    text = _text_config(model_config)
    inter = int(getattr(text, "moe_intermediate_size", 0) or 0)
    # the shared expert's split over the attention TP group, and each routed expert's over moe tp: the CUTLASS W4A8 MoE
    # reads its MXFP4 slices in 128-column blocks
    if inter % mapping.tp_size or (inter // max(mapping.moe_tp_size, 1)) % 128:
        refused.append(
            f"moe_intermediate_size {inter} (the sm120 target splits the shared expert's intermediate dimension over "
            f"tp {mapping.tp_size} and each routed expert's over moe tp {mapping.moe_tp_size} into 128-column blocks)"
        )
    # the decode kernels' per-rank widths: the routed experts' fc2 waits on at most 32 fc1 column tiles of 128
    # (`routed_decode.KCOLS_MAX`), and the shared expert's split gate | up launch counts at most 128 tiles of 32 rows
    # of its 128-padded piece (`shared_decode.COUNTER_WORDS`)
    routed_cols = inter // max(mapping.moe_tp_size, 1)
    shared_piece = -(-(inter // mapping.tp_size) // 128) * 128
    if routed_cols > 32 * 128 or 2 * shared_piece // 32 > 128:
        refused.append(
            f"moe_intermediate_size {inter} (the sm120 decode kernels take at most {32 * 128} routed columns per "
            f"moe tp rank and a {128 * 32 // 2}-wide shared expert piece)"
        )
    # the shared expert is built `moe_intermediate_size` wide and loaded as that slice of the checkpoint's matrices
    shared = getattr(text, "n_shared_experts", None)
    if shared != 1:
        refused.append(
            f"n_shared_experts {shared} (the sm120 target runs one shared expert of moe_intermediate_size)"
        )
    # the engine's `gate_forward` routing kernel (sqrtsoftplus, bias picks, one group) at the released configuration
    top_k = getattr(text, "num_experts_per_tok", None)
    if top_k != 6:
        refused.append(
            f"num_experts_per_tok {top_k} (the sm120 target's routing kernel picks 6 experts)"
        )
    if int(getattr(text, "n_hash_layers", 0) or 0):
        refused.append(
            f"n_hash_layers {text.n_hash_layers} (the sm120 target routes every layer by score)"
        )
    limit = getattr(text, "swiglu_limit", None)
    if limit is None:
        refused.append(
            "a config without swiglu_limit (the sm120 target's experts clamp their SwiGLU)"
        )
    elif not (math.isfinite(float(limit)) and float(limit) > 0):
        refused.append(
            f"swiglu_limit {limit} (the sm120 decode experts take a finite positive SwiGLU clamp)"
        )
    # The W4A8 MXFP4 x MXFP8 grouped GEMMs exist only in the open-source CUTLASS MoE build (the engine's own gate,
    # `cutlass.eligibility.check_oss_cutlass_build`, reads the same query).
    from tensorrt_llm._torch.moe.fused_moe.impl_environment import _is_oss_cutlass_moe

    if not _is_oss_cutlass_moe():
        refused.append(
            "a TensorRT-LLM build without the open-source CUTLASS MoE kernels (the sm120 target's experts run the "
            "W4A8 MXFP4 x MXFP8 grouped GEMMs)"
        )
    return refused


# Measured layouts of the default fallback target: (world_size, attention_dp, moe_tp, moe_ep).
DEFAULT_LAYOUTS = frozenset(
    {
        (4, True, 1, 4),  # dep4
        (6, True, 1, 6),  # dep6
        (16, True, 1, 16),  # dep16
        (4, False, 1, 4),  # tp4 + ep4
        (4, False, 4, 1),  # tp4, experts split by intermediate
        (4, False, 2, 2),  # tp4, experts tp2 x ep2
        (8, False, 1, 8),  # tp8 + ep8
        (8, False, 8, 1),  # tp8, experts split by intermediate
        (8, False, 2, 4),  # tp8, experts tp2 x ep4
    }
)
_ATTENTION_TP = (4, 8)


def remote_tail_refusal(bounded_replay: bool, dep2: bool, split: str) -> Optional[str]:
    """Why no target runs this side of `bounded_replay_on_generation`, or None.
    `dep2` is the context-only worker (context role: decoder weights omitted); `dep`/`tep8` are the generation side."""
    if not bounded_replay:
        return None
    from tensorrt_llm._torch.configs.deepseek_v41 import decoder_bounded_replay_enabled

    from .ops.attention.csa2_remote_tail import csa2_context_decoder_skipping, csa2_disagg_role

    if not decoder_bounded_replay_enabled():
        return (
            "bounded_replay_on_generation requires decoder bounded replay to be enabled "
            "(TRTLLM_V41_DECODER_BOUNDED_REPLAY)"
        )
    context_only = csa2_context_decoder_skipping(True)
    if dep2 and not context_only:
        return (
            f"bounded_replay_on_generation at parallel layout {split} with TRTLLM_DISAGG_ROLE="
            f"{csa2_disagg_role()!r}; the dep2 target runs it as the context-only worker (the context role, "
            "trtllm-serve --server_role CONTEXT), the generation-side tail replay is the dep / tep8 targets'"
        )
    if not dep2 and context_only:
        return (
            f"bounded_replay_on_generation on the context role at parallel layout {split}; the context-only worker "
            "(decoder weights omitted) is the dep2 target's"
        )
    return None


def default_refused(
    model_config: ModelConfig, llm_args: Optional[TorchLlmArgs] = None
) -> List[str]:
    """What the default fallback target (`flash_nvfp4__sm_103__default`) does not run."""
    refused = _common_refused(model_config, llm_args) + _spec_refused(model_config, "default")
    mapping = model_config.mapping
    layout = (
        mapping.world_size,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    if getattr(mapping, "enable_lm_head_tp_in_adp", False) and not mapping.enable_attention_dp:
        refused.append("enable_lm_head_tp_in_adp without attention DP")
    if mapping.tp_size != mapping.world_size:
        refused.append(f"tp_size {mapping.tp_size} != world_size {mapping.world_size}")
    if not mapping.enable_attention_dp and mapping.tp_size not in _ATTENTION_TP:
        refused.append(
            f"attention TP over {mapping.tp_size} ranks (the default target splits the 64 heads and 8 output "
            f"groups over {', '.join(map(str, _ATTENTION_TP))} ranks, or runs attention DP)"
        )
    if layout not in DEFAULT_LAYOUTS:
        refused.append(
            "a layout the default target has not been measured at (it is gated on dep4, dep6, dep16, tp4 with "
            "moe ep4, tp4 or tp2 x ep2, and tp8 with moe ep8, tp8 or tp2 x ep4)"
        )
    if bounded_replay_on_generation(model_config, llm_args):
        refused.append(
            "bounded_replay_on_generation (the default target has no remote-tail replay)"
        )
    if serves_images(model_config, llm_args):
        refused.append(
            "a checkpoint with a vision tower served with its image encoder (the default target has no image "
            "class; set disable_mm_encoder=True to run it on text requests)"
        )
    megamoe = _is_megamoe(model_config, llm_args)
    if mapping.enable_attention_dp:
        pure_ep = mapping.moe_tp_size == 1 and mapping.moe_ep_size == mapping.world_size
        if megamoe and not pure_ep:
            refused.append(f"moe_config.backend {_MEGAMOE_BACKEND} outside pure expert parallelism")
        else:
            refused += _backend_refused(
                model_config, llm_args, ("TRTLLM", _MEGAMOE_BACKEND), "default's attention-DP MoE"
            )
        if megamoe:
            refused += _megamoe_refused(model_config, llm_args)
        else:
            refused += _balancer_refused(model_config, llm_args, "default's TRTLLM-runner MoE")
            if _low_precision_moe_combine(model_config, llm_args):
                refused.append(
                    "moe_config.use_low_precision_moe_combine (default's TRTLLM-runner MoE combines in bf16)"
                )
            refused += _env_refused(_ONE_SIDED_A2A_ENV, "default's all-to-all")
        if llm_args is not None and _no_mnnvl():
            refused.append(
                "a platform without MNNVL (default's attention-DP experts and Engram exchange run over NVLink peer "
                "memory)"
            )
        heads = getattr(_text_config(model_config), "num_attention_heads", None)
        if heads is not None and heads != 64:
            refused.append(
                f"num_attention_heads {heads} (default's attention-DP kernels run 64 query heads)"
            )
    else:
        refused += _backend_refused(
            model_config, llm_args, ("TRTLLM",), "default's attention-TP MoE"
        )
        sparse = _sparse_config(model_config, llm_args)
        q_split = getattr(sparse, "q_split_threshold", _Q_SPLIT_THRESHOLD)
        if getattr(sparse, "algorithm", None) == "csa2" and q_split != _Q_SPLIT_THRESHOLD:
            refused.append(
                f"sparse_attention_config.q_split_threshold {q_split} (default's prefill indexer does not split its "
                "queries across ranks)"
            )
        refused += _balancer_refused(model_config, llm_args, "default's attention-TP MoE")
        inter = int(getattr(_text_config(model_config), "moe_intermediate_size", 0) or 0)
        tp = mapping.tp_size
        if tp and inter % tp:
            refused.append(
                f"moe_intermediate_size {inter} (default splits the experts' intermediate dimension over tp {tp})"
            )
        refused += _tep8_allreduce_refused(model_config, llm_args)
    return refused
