# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select an Ergo ModelCore by deployment layout and cache policy.

The loader validates a deployment before importing its implementation.
Ergo has no built-in fallback. A refusal states which requirements the deployment misses.
"""

from __future__ import annotations

import json
import os
import platform
from typing import TYPE_CHECKING, Tuple

import torch

from tensorrt_llm._utils import get_hf_rope_theta, mpi_disabled, normalize_disagg_role
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes, tp_reaches_across_nodes
from .placement import placement_refusal

# GB300 and B300.
_SMS = frozenset({(10, 3)})

# (world_size, nodes, attention_dp, moe_tp, moe_ep). Each rank normalizes
# complete expert outputs before the route sum, so MoE TP must be one.
_Layout = tuple[int, int, bool, int, int]
_TEP4 = (4, 1, False, 1, 4)
_TEP8 = (8, 2, False, 1, 8)
_TEP16 = (16, 4, False, 1, 16)
_DEP8 = (8, 2, True, 1, 8)
_DEP16 = (16, 4, True, 1, 16)
# Only as a paged generation worker.
_DEP32 = (32, 8, True, 1, 32)
_LAYOUTS = frozenset(
    {
        _TEP4,
        _TEP8,
        _DEP8,
        _DEP16,
        (4, 1, True, 1, 4),
        (8, 1, False, 1, 8),  # One B300 node uses the default ModelCore.
        (8, 1, True, 1, 8),
    }
)

# The largest multi-node NVLink workspace: the protocol states its size in a uint32, and the
# workspace is sized in steps of 8 MiB.
_MNNVL_WORKSPACE_LIMIT = (2**32 - 1) // (8 << 20) * (8 << 20)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig, TorchLlmArgs
    from tensorrt_llm.mapping import Mapping


def _rope_is_unscaled(rope: object, theta: float) -> bool:
    """Whether a `rope_scaling` or `rope_parameters` value rotates as `theta` alone does.

    It does with the default type, a factor of 1 and no other base. The settings it holds for
    a layer type are checked the same way: the ModelCore rotates every layer by one base.
    """
    if not isinstance(rope, dict):
        return False
    kind = rope.get("rope_type", rope.get("type", "default"))
    factor = rope.get("factor")
    if kind not in (None, "default") or not (factor is None or factor == 1):
        return False
    if rope.get("rope_theta", theta) != theta:
        return False
    return all(
        _rope_is_unscaled(value, theta) for value in rope.values() if isinstance(value, dict)
    )


def _expert_quant_method(pretrained_config: PretrainedConfig) -> str | None:
    """The checkpoint's routed-expert format: ``quantization_config.quant_method`` in config.json."""
    quant = getattr(pretrained_config, "quantization_config", None)
    if quant is None:
        return None
    if isinstance(quant, dict):
        return quant.get("quant_method")
    return getattr(quant, "quant_method", None)


def _worker_env(args: TorchLlmArgs, name: str) -> str | None:
    """Read worker overrides before the launcher's environment."""
    value = (args.env_overrides or {}).get(name)
    return os.environ.get(name) if value is None else str(value)


def _global_kv_dtype(args: TorchLlmArgs) -> str:
    # Default to the engine KV format. Select fp8 only for workers that store global KV in E4M3.
    # Retire this switch when the loader can select storage per attention layer.
    dtype = (_worker_env(args, "TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE") or "").strip().lower()
    if dtype not in ("", "auto", "fp8"):
        raise NoTarget("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE must be unset, auto or fp8")
    return dtype


def _shards_temperature_only_steps(args: TorchLlmArgs) -> bool:
    """Whether temperature-only decode steps may run on vocabulary shards: they replay CUDA graphs
    of their own, and no guided decoder or watermark reads the full-vocabulary logits."""
    from tensorrt_llm.llmapi.llm_args import DecodeCudaGraphConfig

    graphs = args.cuda_graph_config
    return (
        isinstance(graphs, DecodeCudaGraphConfig)
        and (graphs.sampling_variants is None or "temperature_only" in graphs.sampling_variants)
        and args.guided_decoding_backend is None
        and args.watermark_config is None
    )


def _ergo_drafter_refusal(spec: DecodingBaseConfig) -> str | None:
    """How the drafter checkpoint differs from the Ergo DSpark drafter, or None; also None while
    its config.json is not local yet."""
    from tensorrt_llm.llmapi.llm_args import (
        is_dflash2_checkpoint,
        translate_speculators_dspark_config,
    )

    path = os.path.join(str(spec.speculative_model), "config.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        draft = translate_speculators_dspark_config(json.load(f))
    found = (draft.get("model_type"), draft.get("hidden_size"), draft.get("num_hidden_layers"))
    dtype = draft.get("dtype", draft.get("torch_dtype"))
    dflash2 = is_dflash2_checkpoint(draft.get("architectures"), draft.get("dflash_config") or {})
    if found == ("qwen3", 8192, 5) and dtype in (None, "bfloat16") and not dflash2:
        return None
    return (
        f"five BF16 Qwen3 layers of width 8192 without DFlash 2 features, got model_type "
        f"{found[0]!r}, hidden_size {found[1]}, {found[2]} layers, dtype {dtype!r}, "
        f"DFlash 2 {dflash2}"
    )


def _device_sms() -> int:
    """SMs of the device this deployment will run on."""
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _dep32_unmet(config: ModelConfig, args: TorchLlmArgs) -> list[str]:
    """What the DEP32 generation worker's paired expert launch with replica slots needs and this
    deployment lacks: each would leave it on the standard expert exchange or the plain launch."""
    from .ops.moe.context_experts import DecodeExperts

    cfg, moe = config.pretrained_config, args.moe_config
    protocol = _worker_env(args, "TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL")
    # PyTorch reads PYTORCH_ALLOC_CONF only while PYTORCH_CUDA_ALLOC_CONF is unset.
    alloc_conf = _worker_env(args, "PYTORCH_CUDA_ALLOC_CONF")
    if alloc_conf is None:
        alloc_conf = _worker_env(args, "PYTORCH_ALLOC_CONF") or ""
    alloc_conf = alloc_conf.replace(" ", "").lower()
    widths = (cfg.shared_intermediate_size, cfg.moe_intermediate_size)
    requirements = [
        (
            "programmatic dependent launch (TRTLLM_ENABLE_PDL unset or 1)",
            _worker_env(args, "TRTLLM_ENABLE_PDL") in (None, "1"),
        ),
        ("MPI", not mpi_disabled()),
        (
            "the overlap scheduler, whose loop moves hot experts into the replica slots",
            not args.disable_overlap_scheduler,
        ),
        ("decode CUDA graphs", args.cuda_graph_config is not None),
        (
            "no deterministic mode",
            _worker_env(args, "FORCE_DETERMINISTIC") != "1"
            and not torch.are_deterministic_algorithms_enabled(),
        ),
        # Unset only: the paired shared expert declines any value and the exchange an empty one.
        ("TRTLLM_FORCE_COMM_METHOD unset", _worker_env(args, "TRTLLM_FORCE_COMM_METHOD") is None),
        ("no fault-tolerance mode", _worker_env(args, "TLLM_FAULT_TOLERANCE_MODE") != "1"),
        (
            "the sentinel protocol of the NVLink one-sided exchange "
            "(TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL unset, auto or sentinel)",
            protocol is None or protocol.lower() in ("auto", "sentinel"),
        ),
        (
            "TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB unset",
            not _worker_env(args, "TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB"),
        ),
        (
            "moe_config.tactic unset and use_low_precision_moe_combine off",
            moe.tactic is None and not moe.use_low_precision_moe_combine,
        ),
        ("shared_intermediate_size 8192 and moe_intermediate_size 4096", widths == (8192, 4096)),
        ("aarch64 hosts", platform.machine().lower() == "aarch64"),
        (
            "the native CUDA allocator (no backend:cudaMallocAsync in PYTORCH_CUDA_ALLOC_CONF, "
            "or in PYTORCH_ALLOC_CONF when the former is unset)",
            "backend:cudamallocasync" not in alloc_conf,
        ),
        (f"GPUs with {DecodeExperts.num_sms} SMs (GB300)", _device_sms() == DecodeExperts.num_sms),
    ]
    # The loader sets the captured batch sizes with the serving limits.
    if config.max_batch_size is not None:
        from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import (
            SENTINEL_MAX_TOKENS_ENV,
        )

        from .dp_generation import GenerationDecodeTarget
        from .kernels.paged_verify_launch import QUERY_ROWS
        from .ops.moe.ergo_mxfp4_experts import DEP16_MAX_VERIFY_BATCH

        rows = DecodeExperts.verify_rows
        # The exchange carries the largest verification step: paired ranks size it to the batch.
        step = QUERY_ROWS * min(
            max(GenerationDecodeTarget._verify_batch_limit, config.max_batch_size),
            DEP16_MAX_VERIFY_BATCH,
        )
        limit = (_worker_env(args, SENTINEL_MAX_TOKENS_ENV) or "").strip()
        requirements.append(
            (
                f"{SENTINEL_MAX_TOKENS_ENV} unset or at least {step}",
                not limit or (limit.isdigit() and int(limit) >= step),
            )
        )
        requirements.append(
            (
                f"a decode CUDA graph of {rows[0] // QUERY_ROWS} to {rows[-1] // QUERY_ROWS} "
                "requests per rank",
                any(batch * QUERY_ROWS in rows for batch in config.cuda_graph_batch_sizes),
            )
        )
    return [what for what, met in requirements if not met]


def _validate_paged_worker(
    config: ModelConfig, args: TorchLlmArgs, layout: _Layout, raw_role: str | None
) -> None:
    from .kernels.paged_verify_launch import HEAD_DIM, HEADS, MAX_UNITS, PAGE, QUERY_ROWS

    mapping, spec, cache = config.mapping, config.spec_config, args.kv_cache_config
    transport = args.cache_transceiver_config
    if transport is None:
        raise NoTarget("Paged Ergo requires disaggregated Python NIXL in cache_transceiver_config")
    # The first routing pass precedes model defaults. A finite timeout and
    # NIXL let the loader resolve the automatic runtime to Python.
    backend, _ = transport._resolve_default_backend()
    if (
        backend != "NIXL"
        or transport.transceiver_runtime not in ("PYTHON", "auto")
        or transport.kv_transfer_timeout_ms is None
    ):
        raise NoTarget(
            "Paged Ergo requires disaggregated Python NIXL with a finite KV timeout, "
            f"got backend={backend!r}, transceiver_runtime={transport.transceiver_runtime!r}, "
            f"kv_transfer_timeout_ms={transport.kv_transfer_timeout_ms}"
        )
    if (
        args.attn_backend != "TRTLLM"
        or args.kv_cache_compression_config is not None
        or cache.use_kv_cache_manager_v2 is False
        or cache.tokens_per_block != PAGE
        or config.sparse_attention_config is not None
    ):
        raise NoTarget(
            "Paged Ergo requires TRTLLM attention and "
            "native 32-token V2 pages without compression or sparse attention"
        )
    if (
        spec is None
        or spec.max_draft_len != QUERY_ROWS - 1
        or spec.block_size != QUERY_ROWS - 1
        or spec.attention_backend not in ("AUTO", "TRTLLM")
        or not spec.use_rejection_sampling
        or spec.rejection_sample_method != "block"
        or not spec.use_ancestral_draft_sampling
    ):
        raise NoTarget(
            "Paged Ergo requires standalone linear DSpark with eight draft tokens, "
            "block verification and ancestral sampling"
        )

    # Shared draft KV requires a fixed draft length even when a schedule only toggles speculation.
    if spec.draft_len_schedule is not None:
        raise NoTarget("Paged Ergo requires a fixed draft length without draft_len_schedule")
    if args.max_beam_width != 1:
        raise NoTarget("Paged Ergo requires a single beam")
    cfg = config.pretrained_config
    if (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) != (8 * HEADS, 8, HEAD_DIM):
        raise NoTarget("Paged Ergo requires 64 query heads, 8 KV heads and head dimension 128")

    # The launcher supplies the worker role. TP width alone also describes aggregated deployments.
    role = normalize_disagg_role(raw_role)
    if role is None:
        raise NoTarget(
            f"Paged Ergo requires TRTLLM_DISAGG_ROLE=context or generation, got {raw_role!r}"
        )
    graph = args.prefill_cuda_graph_backend.value
    prefill = role == "context" and layout == _TEP4 and graph == "breakable"
    decode = role == "generation" and layout in (_TEP8, _TEP16) and graph == "disabled"
    if mapping.enable_attention_dp:
        # Each DP rank holds all heads. Only the prefill worker may admit mixed
        # context requests. Neither worker captures a breakable prefill graph.
        context_dp = role == "context" and layout == _DEP8
        generation_dp = role == "generation" and layout in (_DEP16, _DEP32)
        if (
            graph != "disabled"
            or not (context_dp or generation_dp)
            or mapping.gpus_per_node != 4
            or mapping.tp_size != mapping.world_size
        ):
            raise NoTarget(
                "Paged attention DP requires a DEP8 context or DEP16 or DEP32 generation worker "
                "with prefill graphs disabled"
            )
    elif (
        mapping.tp_size != mapping.world_size
        or mapping.gpus_per_node != 4
        or not (prefill or decode)
    ):
        raise NoTarget(
            "Paged Ergo requires a TP4 breakable context worker or a two-tray TP8 or "
            "four-tray TP16 generation worker"
        )
    # The TP16 generation worker has no drafter path but the Ergo drafter's own operations.
    if role == "generation" and layout == _TEP16:
        drafter = _ergo_drafter_refusal(spec)
        if drafter is not None:
            raise NoTarget(f"Paged TP16 generation requires the Ergo DSpark drafter: {drafter}")

    # The loader resolves the model once for defaults before it sets the serving limits.
    if config.max_batch_size is not None:
        tp = 1 if mapping.enable_attention_dp else mapping.attn_tp_size
        # A TP16 rank holds one KV head, replicated on its neighbor.
        kv_heads = max(1, cfg.num_key_value_heads // tp)
        if layout == _TEP16 and config.max_batch_size != 1:
            raise NoTarget("Paged TP16 generation requires max_batch_size 1")
        if mapping.enable_attention_dp:
            # The context rank can stage 32 histories and partitions generation into
            # independent request groups. Decode uses up to 128 request/head pairs.
            limit = 32 if role == "context" else MAX_UNITS // kv_heads
            if not 0 < config.max_batch_size <= limit:
                raise NoTarget(f"Paged attention DP requires max_batch_size in [1, {limit}]")
        elif not 0 < config.max_batch_size * kv_heads <= MAX_UNITS:
            raise NoTarget(f"Paged Ergo requires max_batch_size in [1, {MAX_UNITS // kv_heads}]")
    if config.max_seq_len is not None and not 0 < config.max_seq_len <= cfg.max_position_embeddings:
        raise NoTarget("Paged Ergo requires max_seq_len within the checkpoint position limit")

    # The native V2 manager needs the target and standalone drafter in the same cache.
    shared = "TRTLLM_DISAGG_SHARED_DRAFT_KV"
    if _worker_env(args, shared) not in ("1", "auto"):
        raise NoTarget(f"Paged Ergo requires {shared}=1 or auto")

    # DEP32 has no slower expert path to fall back on.
    if layout == _DEP32:
        missed = _dep32_unmet(config, args)
        if missed:
            raise NoTarget(
                "Paged DEP32 generation runs only its paired expert launch with replica slots, "
                "which requires " + "; ".join(missed)
            )


def _speculation(spec_config: DecodingBaseConfig | None) -> Tuple[str, bool]:
    """Speculative decoding as this deployment has it, and whether the ModelCore serves it.

    It serves none, or the engine's standalone DSpark: a drafter checkpoint of its own,
    verified in this engine, every request with the same draft length.
    """
    if spec_config is None:
        return "speculative decoding off", True
    found = f"speculative decoding {type(spec_config).__name__}"
    mode = spec_config.spec_dec_mode
    if not mode.is_dspark():
        return found, False
    missed = [
        what
        for what, met in (
            ("a drafter verified outside this engine", mode.use_one_engine()),
            (
                "a drafter embedded in the target checkpoint",
                not spec_config.draft_is_embedded_in_target,
            ),
            ("confidence scheduling", not spec_config.enable_confidence_scheduling),
        )
        if not met
    ]
    return (f"{found} with {', '.join(missed)}" if missed else found), not missed


def _config_attention_windows(
    pretrained_config: PretrainedConfig, full: object, layers: object, every: object, local: object
) -> Tuple[str, bool]:
    """The windows the KV cache derives without a list, and whether they keep what is attended over.

    The manager reads each layer's window from the config's `layer_types` and `sliding_window`
    (`get_layer_attention_window`), and keeps every key where the config has no `layer_types`
    or a window cannot be read. `ErgoConfig` derives the two fields from
    `global_attention_every_n_layers` and `local_attention_window`, which the ModelCore reads.
    A config.json with its own `layer_types`, or a field changed after loading, can leave the
    two apart.
    """
    found = "kv_cache_config.max_attention_window unset"
    if not getattr(pretrained_config, "layer_types", None) or not isinstance(layers, int):
        return found, True
    # Imported here: only a config with `layer_types` has windows to read.
    from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window

    try:
        derived = [get_layer_attention_window(pretrained_config, layer) for layer in range(layers)]
    except (NotImplementedError, ValueError):
        return found, True
    if all(window is None for window in derived):
        return found, True
    found = (
        f"{found}, the config's layer_types with sliding_window "
        f"{getattr(pretrained_config, 'sliding_window', None)} against "
        f"global_attention_every_n_layers {every} and local_attention_window {local}, "
        f"max_seq_len {full}"
    )
    if not all(isinstance(size, int) and size > 0 for size in (every, local)):
        # Without the checkpoint's attention pattern nothing can be compared.
        return found, False
    # Without a full length a window is short of every key.
    whole = full if isinstance(full, int) and full > 0 else float("inf")
    for layer, window in enumerate(derived):
        kept = whole if window is None else min(window, whole)
        attended = whole if (layer + 1) % every == 0 else min(local, whole)
        if kept < attended:
            return f"{found}: layer {layer} keeps {kept} keys", False
    return found, True


def _kept_attention_windows(
    pretrained_config: PretrainedConfig, model_config: ModelConfig, llm_args: TorchLlmArgs
) -> Tuple[str, bool]:
    """`kv_cache_config.max_attention_window` as set, and whether it keeps what is attended over.

    Unset, the KV cache keeps every key or the window of each layer's `layer_types` entry. A
    list replaces that: the manager repeats it over the layers, clamps it to `max_seq_len` and
    keeps exactly those keys. The ModelCore attends over `local_attention_window` keys on a
    local layer and over every key on a global one, whatever the list or `layer_types` says,
    so a layer that keeps fewer has it read released pages.
    """
    windows = llm_args.kv_cache_config.max_attention_window
    full = (
        llm_args.max_seq_len
        or model_config.max_seq_len
        or getattr(pretrained_config, "max_position_embeddings", None)
    )
    layers = getattr(pretrained_config, "num_hidden_layers", None)
    every = getattr(pretrained_config, "global_attention_every_n_layers", None)
    local = getattr(pretrained_config, "local_attention_window", None)
    if windows is None:
        return _config_attention_windows(pretrained_config, full, layers, every, local)
    found = f"kv_cache_config.max_attention_window={list(windows)} with max_seq_len {full}"
    if not all(isinstance(size, int) and size > 0 for size in (full, layers, every, local)):
        # Without a full length, or the checkpoint's attention pattern, nothing can be compared.
        return found, False
    for layer in range(layers):
        kept = min(windows[layer % len(windows)], full)
        attended = full if (layer + 1) % every == 0 else min(local, full)
        if kept < attended:
            return found, False
    return found, True


def _tp_sum_across_nodes(
    pretrained_config: PretrainedConfig, mapping: Mapping, max_num_tokens: int
) -> Tuple[str, str, bool]:
    """`max_num_tokens` against the multi-node NVLink workspace: found, needed, met.

    Under attention TP across nodes the ModelCore sums over a multi-node NVLink workspace. Its
    largest message is a MoE layer's: the routed and the shared partial results of a step,
    `2 * max_num_tokens` rows. Under attention DP and inside one node there is no such sum.
    """
    hidden = getattr(pretrained_config, "hidden_size", None)
    found = f"max_num_tokens {max_num_tokens} under attention TP {mapping.tp_size} across nodes"
    across_nodes = (
        not mapping.enable_attention_dp and mapping.tp_size > 1 and mapping.is_multi_node()
    )
    if not across_nodes or not (isinstance(hidden, int) and hidden > 0):
        return found, "", True
    # Imported here: only this layout sizes the workspace.
    from ...catalog.comm.mnnvl_allreduce import workspace_bytes_up_to

    def fits(tokens: int) -> bool:
        needed = workspace_bytes_up_to(2 * tokens, hidden, mapping.tp_size, torch.bfloat16)
        return needed <= _MNNVL_WORKSPACE_LIMIT

    if fits(max_num_tokens):
        return found, "", True
    # The largest value that fits: the workspace size does not shrink as the rows grow.
    limit, above = 0, max_num_tokens
    while above - limit > 1:
        middle = (limit + above) // 2
        limit, above = (middle, above) if fits(middle) else (limit, middle)
    needed = (
        f"at most {limit}: a MoE layer sums 2 x max_num_tokens rows over a multi-node NVLink "
        "workspace whose size is a uint32; a longer prompt needs enable_chunked_prefill"
    )
    return found, needed, False


@routes("ErgoForCausalLM", has_builtin=False)
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the ModelCore class for this deployment, or raise ``NoTarget`` saying why none fits.

    Each ModelCore is imported where it is returned, so declining costs no import
    of modeling code.
    """
    pretrained_config = model_config.pretrained_config
    checkpoint = pretrained_config.to_dict()
    mapping = model_config.mapping
    spec_config = model_config.spec_config
    worker_storage = _global_kv_dtype(llm_args)
    # A worker must validate both its role and its transport even if one is missing.
    raw_role = _worker_env(llm_args, "TRTLLM_DISAGG_ROLE")
    worker = bool(raw_role) or llm_args.cache_transceiver_config is not None
    paged = worker_storage == "fp8" and worker
    mixed_global = worker_storage == "fp8" and not worker
    if "global_kv_cache_dtype" in (llm_args.model_kwargs or {}):
        raise NoTarget(
            "model_kwargs.global_kv_cache_dtype cannot be combined with Ergo cache policy; "
            "use TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE"
        )
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    # The checkpoint is recognized by its config shape and its expert format. A
    # fine-tune with the same shape routes here too; the accuracy gate is what
    # pins the identity.
    shape = (
        pretrained_config.num_hidden_layers,
        pretrained_config.hidden_size,
        getattr(pretrained_config, "num_experts", None),
    )
    # The experts a token is routed to. `ergo_router` and the expert ops are certified at 8.
    experts_per_token = getattr(pretrained_config, "num_experts_per_tok", None)
    # The head widths `fused_qk_norm_rope` runs, on the local layers. Each is a power of two,
    # which the q/k norm kernel needs to load one head without a mask.
    head_dim = getattr(pretrained_config, "head_dim", None)
    # A float of the same value passes a comparison and then fails where a tensor is sized.
    head_dim_served = isinstance(head_dim, int) and head_dim in (64, 128, 256)
    shape_served = all(isinstance(size, int) for size in shape) and shape == (64, 8192, 256)
    experts_per_token_served = isinstance(experts_per_token, int) and experts_per_token == 8
    # The base the ModelCore rotates the positions by, read as it reads it: Transformers 5
    # keeps it in `rope_parameters` once the config holds a rope dict. 0 stands for unset.
    rope_theta = get_hf_rope_theta(pretrained_config, default=0.0)
    # It rotates by that base alone, so a scaling in either field would run unscaled.
    ropes = {
        name: rope
        for name in ("rope_scaling", "rope_parameters")
        if (rope := getattr(pretrained_config, name, None)) is not None
    }
    rope_unscaled = all(_rope_is_unscaled(rope, rope_theta) for rope in ropes.values())
    expert_quant = _expert_quant_method(pretrained_config)
    # The architecture options the ModelCore implements, at the values the checkpoint leaves
    # unset: no scale on the global-attention layers, experts routed the DeepSeek way, each
    # expert's output normalized on its own.
    options = dict(
        global_attention_scale=getattr(pretrained_config, "global_attention_scale", None),
        moe_load_balance_strategy=getattr(
            pretrained_config, "moe_load_balance_strategy", "deepseek"
        ),
        moe_expert_output_rms_norm=bool(
            getattr(pretrained_config, "moe_expert_output_rms_norm", True)
        ),
    )
    implemented_options = options == dict(
        global_attention_scale=None,
        moe_load_balance_strategy="deepseek",
        moe_expert_output_rms_norm=True,
    )

    speculation, speculation_served = _speculation(spec_config)
    # What the ModelCore splits over the attention TP group: the heads and the units of the
    # shared expert and of the leading dense block. Under attention DP a rank holds them whole.
    attn_tp = 1 if mapping.enable_attention_dp else mapping.tp_size
    split = tuple(
        getattr(pretrained_config, name, None)
        for name in (
            "num_attention_heads",
            "num_key_value_heads",
            "shared_intermediate_size",
            "first_dense_intermediate_size",
        )
    )
    # Four-tray mixed KV serves one complete KV head per pair of ranks.
    replicate_kv = (mixed_global or paged) and attn_tp == 16 and split[0] == 64 and split[1] == 8
    splits_evenly = all(
        isinstance(size, int) and (size % attn_tp == 0 or (index == 1 and replicate_kv))
        for index, size in enumerate(split)
    )
    # Grouped-query attention: each KV head serves a whole number of query heads, on a rank's
    # share as in the checkpoint. 24 query and 16 KV heads split over TP 4, but leave a rank
    # 6 query heads on 4 KV heads.
    heads_q, heads_kv = split[0], split[1]
    heads_grouped = (
        isinstance(heads_q, int)
        and isinstance(heads_kv, int)
        and heads_q > 0
        and heads_kv > 0
        and heads_q % heads_kv == 0
    )
    nodes = -(-mapping.world_size // mapping.gpus_per_node)
    layout = (
        mapping.world_size,
        nodes,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )
    # Attention TP covers every rank, or attention DP replaces it; the LM head is whole
    # under attention DP.
    attn_tp_whole = (
        not mapping.enable_lm_head_tp_in_adp
        if mapping.enable_attention_dp
        else mapping.attn_tp_size == mapping.tp_size
    )
    no_pp_cp = mapping.pp_size == 1 and mapping.cp_size == 1 and mapping.moe_cluster_size == 1
    # Attention TP across nodes reduces only over multi-node NVLink.
    tp_reach = tp_reaches_across_nodes(mapping)
    # The ModelCore attends over a bf16 or an fp8-e4m3 KV pool; it asserts so at construction.
    kv_pool = kv_cache_quant_algo in (None, QuantAlgo.FP8)
    window_description, windows_kept = _kept_attention_windows(
        pretrained_config, model_config, llm_args
    )
    tokens, tokens_needed, tokens_fit = _tp_sum_across_nodes(
        pretrained_config, mapping, model_config.max_num_tokens
    )
    # Engine settings the ModelCore does not read: it runs its own attention, routed experts
    # and sums, and has no LoRA, routed-expert capture or per-layer KV connector hooks.
    moe = llm_args.moe_config
    load_format = str(getattr(llm_args.load_format, "name", llm_args.load_format)).upper()

    cold_window = getattr(llm_args.kv_cache_compression_config, "mixed_precision_high_window", None)
    sparse = model_config.sparse_attention_config or llm_args.sparse_attention_config
    dspark = spec_config is not None and speculation_served
    bf16_kv = kv_cache_quant_algo is None and model_config.torch_dtype == torch.bfloat16
    prefill_graph = llm_args.prefill_cuda_graph_backend.value

    # Mixed KV views bind a fixed page extent for each layer. Pool growth would invalidate it.
    if (mixed_global or paged) and llm_args.kv_cache_config.enable_kv_pool_rebalance:
        raise NoTarget("Ergo global FP8 KV requires fixed pool sizes")
    tep16 = replicate_kv and layout == _TEP16
    dep32 = paged and layout == _DEP32
    breakable = (
        prefill_graph == "breakable"
        and dspark
        and (layout == _TEP8 or (mixed_global and (layout == _TEP4 or tep16)))
    )
    every = checkpoint.get("global_attention_every_n_layers")
    window = checkpoint.get("local_attention_window")
    if mixed_global or paged:
        # The initial defaults pass supplies neither serving limit.
        if model_config.max_batch_size is not None and model_config.max_seq_len is None:
            raise NoTarget("Ergo global FP8 KV requires a resolved max_seq_len")
        layers = pretrained_config.num_hidden_layers
        if not (
            isinstance(every, int)
            and isinstance(layers, int)
            and 1 <= every <= layers
            and isinstance(window, int)
            and window > 0
        ):
            raise NoTarget(
                "Ergo global FP8 KV requires global_attention_every_n_layers between 1 and "
                "num_hidden_layers and a positive local_attention_window"
            )
    if mixed_global:
        cache = llm_args.kv_cache_config
        schedule = checkpoint.get("layer_types")
        if every == 1:
            raise NoTarget("global FP8 KV needs a sliding/global attention schedule")
        full = [(i + 1) % every == 0 for i in range(pretrained_config.num_hidden_layers)]
        if schedule != ["full_attention" if f else "sliding_attention" for f in full]:
            raise NoTarget("global FP8 KV needs a checkpoint schedule matching its global layers")
        windows = cache.max_attention_window
        if windows is not None and not (
            len(windows) in (every, len(full))
            and llm_args.max_seq_len is not None
            and all(
                windows[i % len(windows)] >= llm_args.max_seq_len
                if f
                else windows[i % len(windows)] == window
                for i, f in enumerate(full)
            )
        ):
            raise NoTarget(
                "global FP8 KV needs full global histories and the checkpoint sliding window"
            )
        if cache.pool_ratio is not None and (windows is None or len(cache.pool_ratio) != 3):
            raise NoTarget(
                "a unified global FP8 KV pool ratio needs explicit target windows and three lifecycle shares"
            )
        if not dspark or spec_config is None:
            raise NoTarget(f"Ergo global FP8 KV requires standalone DSpark, got {speculation}")
        if not breakable:
            raise NoTarget(
                "Ergo global FP8 KV requires breakable prefill at TP4, two-tray TP8 or four-tray TP16, "
                f"got prefill_cuda_graph_backend={prefill_graph}, layout={layout}"
            )
        if not bf16_kv:
            raise NoTarget(
                "Ergo global FP8 KV requires BF16 target and draft defaults, "
                f"got torch_dtype={model_config.torch_dtype}, kv_cache_quant_algo={kv_cache_quant_algo}"
            )
        requirements = (
            ("speculative_config.max_draft_len", spec_config.max_draft_len, 8),
            ("speculative_config.attention_backend", spec_config.attention_backend, "TRTLLM"),
            ("speculative_config.draft_len_schedule", spec_config.draft_len_schedule, None),
            ("attn_backend", llm_args.attn_backend, "TRTLLM"),
            ("max_beam_width", llm_args.max_beam_width, 1),
            ("kv_cache_compression_config", llm_args.kv_cache_compression_config, None),
            ("kv_cache_config.use_kv_cache_manager_v2", cache.use_kv_cache_manager_v2, True),
            ("kv_cache_config.tokens_per_block", cache.tokens_per_block, 32),
            ("kv_cache_config.enable_swa_scratch_reuse", cache.enable_swa_scratch_reuse, False),
            ("kv_cache_config.dtype", cache.dtype, "auto"),
            ("head_dim", head_dim, 128),
            ("num_attention_heads", heads_q, 64),
            ("num_key_value_heads", heads_kv, 8),
        )
        for field, actual, required in requirements:
            if actual != required:
                raise NoTarget(f"Ergo global FP8 KV requires {field}={required!r}, got {actual!r}")

    # Each requirement of the ModelCore, as what this deployment has and what it would need.
    unmet = [
        f"{found} ({needed})"
        for found, needed, met in (
            (
                f"compute capability {compute_capability}",
                "sm_103 only",
                compute_capability in _SMS,
            ),
            (
                f"config shape {shape}",
                "64 layers, hidden 8192, 256 experts",
                shape_served,
            ),
            (f"num_experts_per_tok {experts_per_token}", "8 only", experts_per_token_served),
            (f"head_dim {head_dim}", "64, 128 or 256", head_dim_served),
            (
                f"rope_theta {rope_theta or None}",
                "a positive rope_theta, in the config or in rope_parameters",
                rope_theta > 0,
            ),
            (
                f"rope {ropes}",
                "no scaling: the default rope type, a factor of 1 and the base of rope_theta, "
                "for every layer type",
                rope_unscaled,
            ),
            (
                f"routed experts {expert_quant or 'unquantized'}",
                "mxfp4 only",
                expert_quant == "mxfp4",
            ),
            (
                f"options {options}",
                "no global_attention_scale, moe_load_balance_strategy 'deepseek' and "
                "moe_expert_output_rms_norm true, the values of a config that sets none",
                implemented_options,
            ),
            (
                f"activation dtype {model_config.torch_dtype}",
                "bfloat16 only",
                model_config.torch_dtype == torch.bfloat16,
            ),
            (
                f"heads {split[0]}/{split[1]}, shared {split[2]}, first dense {split[3]} "
                f"over attention TP {attn_tp}",
                "each a multiple of the attention TP size",
                splits_evenly,
            ),
            (
                f"query heads {heads_q} on KV heads {heads_kv}",
                "positive counts, the query heads a multiple of the KV heads",
                heads_grouped,
            ),
            (
                speculation,
                "off, or DSpark with a drafter checkpoint of its own, verified in this "
                "engine at one draft length",
                speculation_served,
            ),
            (
                f"pp={mapping.pp_size} cp={mapping.cp_size} moe_cluster={mapping.moe_cluster_size}",
                "no pipeline, context or cluster parallelism",
                no_pp_cp,
            ),
            (
                f"attention_dp={bool(mapping.enable_attention_dp)} attn_tp={mapping.attn_tp_size} "
                f"tp={mapping.tp_size} "
                f"lm_head_tp_in_adp={bool(mapping.enable_lm_head_tp_in_adp)}",
                "attention TP over every rank, or attention DP with a whole LM head",
                attn_tp_whole,
            ),
            (
                f"tp_reaches_across_nodes={tp_reach}",
                "attention TP across nodes needs one NVLink domain over them",
                tp_reach,
            ),
            (f"KV cache {kv_cache_quant_algo or 'bf16'}", "bf16 or fp8", kv_pool),
            (
                window_description,
                "every layer keeping the keys the ModelCore attends over: "
                "local_attention_window on a local layer, max_seq_len on a global one",
                windows_kept,
            ),
            (tokens, tokens_needed, tokens_fit),
            (
                f"attn_backend {llm_args.attn_backend}",
                "TRTLLM only",
                str(llm_args.attn_backend).upper() == "TRTLLM",
            ),
            (
                f"moe_config.backend {moe.backend}",
                "AUTO only: the ModelCore runs its own routed experts",
                str(moe.backend).upper() == "AUTO",
            ),
            (
                f"moe_config.max_num_tokens {moe.max_num_tokens}",
                "unset: the ModelCore chunks the routed rows itself",
                moe.max_num_tokens is None,
            ),
            (
                f"allreduce_strategy {llm_args.allreduce_strategy}",
                "AUTO only",
                llm_args.allreduce_strategy in (None, "AUTO"),
            ),
            ("lora_config", "LoRA is not implemented", llm_args.lora_config is None),
            (
                "enable_return_routed_experts",
                "returning the routed experts is not implemented",
                not llm_args.enable_return_routed_experts,
            ),
            (
                "kv_connector_config",
                "the per-layer hooks of a KV cache connector are not implemented",
                llm_args.kv_connector_config is None,
            ),
            (
                f"kv_cache_compression_config.mixed_precision_first_n/last_n={cold_window}",
                "unset: the attention does not copy each step's K/V into the history pages "
                "(mixed_precision_kv_staging)",
                cold_window is None,
            ),
            (
                f"sparse_attention_config {getattr(sparse, 'algorithm', None)}",
                "unset: the attention kernels run dense attention only",
                sparse is None,
            ),
            (
                f"load_format {load_format}",
                "not DUMMY: the dummy initializer has no values for the uint8 MXFP4 experts",
                load_format != "DUMMY",
            ),
            (
                f"KV cache {kv_cache_quant_algo or model_config.torch_dtype}",
                "BF16 queries and KV only for mixed storage and breakable prefill",
                not (paged or breakable) or bf16_kv,
            ),
            (
                f"{mapping.world_size} ranks on {nodes} node(s) with "
                f"attention_dp={bool(mapping.enable_attention_dp)} "
                f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size}",
                "attention TP or DP at 4 ranks in one node, at 8 ranks in one eight-GPU node "
                "or over two four-GPU nodes, or attention DP or mixed KV TP at 16 ranks over four four-GPU "
                "nodes, or a paged attention-DP generation worker at 32 ranks over eight four-GPU nodes, "
                "the experts over an EP group of every rank",
                layout in _LAYOUTS or tep16 or dep32,
            ),
        )
        if not met
    ]
    # TP16 balances online replicas in every short decode step, paged TP8 in captured PDL steps.
    online_layout = tep16 or (
        paged
        and layout == _TEP8
        and normalize_disagg_role(raw_role) == "generation"
        and llm_args.cuda_graph_config is not None
        and _worker_env(llm_args, "TRTLLM_ENABLE_PDL") in (None, "1")
    )
    # Moves run in the overlap loop over MPI and can change the rounding of a repeated batch.
    online_worker = (
        online_layout
        and not llm_args.disable_overlap_scheduler
        and not mpi_disabled()
        and _worker_env(llm_args, "FORCE_DETERMINISTIC") != "1"
        and not torch.are_deterministic_algorithms_enabled()
    )
    refusal = placement_refusal(model_config, llm_args, layout, online_worker)
    if refusal is not None:
        unmet.append(refusal)
    if unmet:
        raise NoTarget(
            "Ergo with MXFP4 routed experts on sm_103 does not serve this deployment: "
            + "; ".join(unmet)
        )
    if paged:
        _validate_paged_worker(model_config, llm_args, layout, raw_role)

    if tep16:
        if paged:
            from .ergo_mxfp4__sm_103__tep16.modeling import (
                ModelingV2ErgoMxfp4Sm103Paged as Tep16Generation,
            )

            model_config.extra_attrs["ergo_chunked_prefill"] = llm_args.enable_chunked_prefill
            return Tep16Generation
        from .ergo_mxfp4__sm_103__tep16.modeling import ModelingV2ErgoMixedGlobalKV as Tep16GlobalKV

        return Tep16GlobalKV

    if layout == _TEP8:
        if paged:
            from .ergo_mxfp4__sm_103__tep8.modeling import (
                ModelingV2ErgoMxfp4Sm103Paged as Tep8Generation,
            )

            model_config.extra_attrs["ergo_sharded_sampling"] = _shards_temperature_only_steps(
                llm_args
            )
            return Tep8Generation
        if mixed_global:
            from .ergo_mxfp4__sm_103__tep8.modeling import (
                ModelingV2ErgoMixedGlobalKV as Tep8GlobalKV,
            )

            return Tep8GlobalKV
        if breakable:
            from .ergo_mxfp4__sm_103__tep8.modeling import ModelingV2ErgoBreakablePrefill

            return ModelingV2ErgoBreakablePrefill
        from .ergo_mxfp4__sm_103__tep8.modeling import ModelingV2ErgoTep8

        return ModelingV2ErgoTep8

    if layout == _DEP8:
        if paged:
            from .ergo_mxfp4__sm_103__dep8.modeling import (
                ModelingV2ErgoPagedAttentionDP as Dep8Context,
            )

            return Dep8Context
        from .ergo_mxfp4__sm_103__dep8.modeling import ModelingV2ErgoDep8

        return ModelingV2ErgoDep8

    if dep32:
        from .ergo_mxfp4__sm_103__dep32.modeling import (
            ModelingV2ErgoPagedAttentionDP as Dep32Generation,
        )

        model_config.extra_attrs["ergo_chunked_prefill"] = llm_args.enable_chunked_prefill
        # Only the overlap loop calls the executor events that move experts between steps.
        model_config.extra_attrs["ergo_overlap_scheduler"] = not llm_args.disable_overlap_scheduler
        model_config.extra_attrs["ergo_sharded_sampling"] = _shards_temperature_only_steps(llm_args)
        return Dep32Generation

    if layout == _DEP16:
        if paged:
            from .ergo_mxfp4__sm_103__dep16.modeling import (
                ModelingV2ErgoPagedAttentionDP as Dep16Generation,
            )

            model_config.extra_attrs["ergo_chunked_prefill"] = llm_args.enable_chunked_prefill
            # Only the overlap loop calls the executor events that move experts between steps.
            overlap = not llm_args.disable_overlap_scheduler
            model_config.extra_attrs["ergo_overlap_scheduler"] = overlap
            model_config.extra_attrs["ergo_sharded_sampling"] = _shards_temperature_only_steps(
                llm_args
            )
            return Dep16Generation
        from .ergo_mxfp4__sm_103__dep16.modeling import ModelingV2ErgoDep16

        return ModelingV2ErgoDep16

    if paged:
        from .ergo_mxfp4__sm_103__default.modeling import ModelingV2ErgoMxfp4Sm103Paged

        return ModelingV2ErgoMxfp4Sm103Paged
    if mixed_global:
        from .ergo_mxfp4__sm_103__default.modeling import ModelingV2ErgoMixedGlobalKV

        return ModelingV2ErgoMixedGlobalKV
    from .ergo_mxfp4__sm_103__default.modeling import ModelingV2ErgoMxfp4Sm103Default

    return ModelingV2ErgoMxfp4Sm103Default
