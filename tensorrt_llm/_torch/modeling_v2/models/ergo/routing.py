# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where an ErgoForCausalLM config lands. Read this file and you know.

``route`` is one forward-reading decision: the facts that fix which code runs,
compared against the deployments the ModelCores below were written for. When none
fits it raises ``NoTarget`` stating the requirements the deployment does not meet. Ergo
has no built-in model, so a deployment no ModelCore takes does not load.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from tensorrt_llm._torch.configs.ergo import get_ergo_rope_theta
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes, tp_reaches_across_nodes

# The GPUs the default ModelCore serves: sm_103 (GB300 and B300).
_SMS = frozenset({(10, 3)})

# The layouts the default ModelCore admits, under attention TP and under attention DP, as
# (world_size, nodes, attention_dp, moe_tp, moe_ep). An expert's output is normalized on its
# own before the routes are summed, so an expert cannot be split over an MoE TP group: only
# moe_tp == 1 is implemented.
_LAYOUTS = frozenset(
    {
        # Four ranks of one node, a GB300 tray or four GPUs of a B300 node: attention TP 4,
        # the experts split over EP 4.
        (4, 1, False, 1, 4),
        (8, 2, False, 1, 8),  # two trays of one NVLink domain: attention TP 8, EP 8
        (4, 1, True, 1, 4),  # four ranks of one node, attention DP: a rank its own requests, EP 4
        (8, 2, True, 1, 8),  # two trays, attention DP, EP 8
        (16, 4, True, 1, 16),  # four trays, attention DP, EP 16
        (8, 1, False, 1, 8),  # one eight-GPU B300 node: attention TP 8, EP 8
        (8, 1, True, 1, 8),  # one B300 node, attention DP, EP 8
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


def _rope_is_unscaled(rope, theta: float) -> bool:
    """Whether a `rope_scaling` or `rope_parameters` value rotates as `theta` alone does.

    The ModelCore rotates the full head on sliding layers and skips rotation on full layers.
    """
    if not isinstance(rope, dict):
        return False
    kind = rope.get("rope_type", rope.get("type", "default"))
    factor = rope.get("factor")
    if kind not in (None, "default") or not (factor is None or factor == 1):
        return False
    if rope.get("rope_theta", theta) != theta or rope.get("partial_rotary_factor", 1) != 1:
        return False
    if rope.get("full_attention") is not None:
        return False
    if "sliding_attention" in rope and not isinstance(rope["sliding_attention"], dict):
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
    mapping = model_config.mapping
    spec_config = model_config.spec_config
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
    every = getattr(pretrained_config, "global_attention_every_n_layers", None)
    window = getattr(pretrained_config, "local_attention_window", None)
    layer_types = getattr(pretrained_config, "layer_types", None)
    dense = getattr(pretrained_config, "num_dense_blocks", None)
    mlp_types = getattr(pretrained_config, "mlp_layer_types", None)
    rope_theta = get_ergo_rope_theta(pretrained_config)
    # It rotates by that base alone, so a scaling in either field would run unscaled.
    ropes = {
        name: rope
        for name in ("rope_scaling", "rope_parameters")
        if (rope := getattr(pretrained_config, name, None)) is not None
    }
    rope_unscaled = all(_rope_is_unscaled(rope, rope_theta) for rope in ropes.values())
    partial = getattr(pretrained_config, "partial_rotary_factor", None)
    if partial is not None and partial != 1:
        ropes["partial_rotary_factor"] = partial
        rope_unscaled = False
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
    splits_evenly = all(isinstance(size, int) and size % attn_tp == 0 for size in split)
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
        not getattr(mapping, "enable_lm_head_tp_in_adp", False)
        if mapping.enable_attention_dp
        else mapping.attn_tp_size == mapping.tp_size
    )
    no_pp_cp = mapping.pp_size == 1 and mapping.cp_size == 1 and mapping.moe_cluster_size == 1
    # Attention TP across nodes reduces only over multi-node NVLink.
    tp_reach = tp_reaches_across_nodes(mapping)
    # The ModelCore attends over a bf16 or an fp8-e4m3 KV pool; it asserts so at construction.
    kv_pool = kv_cache_quant_algo in (None, QuantAlgo.FP8)
    # A prefill CUDA graph is not checked here: the ModelCore does not declare the feature,
    # so `modeling_v2_resolve` declines it once this returns.
    windows, windows_kept = _kept_attention_windows(pretrained_config, model_config, llm_args)
    tokens, tokens_needed, tokens_fit = _tp_sum_across_nodes(
        pretrained_config, mapping, model_config.max_num_tokens
    )
    # Engine settings the ModelCore does not read: it runs its own attention, routed experts
    # and sums, and has no LoRA, routed-expert capture or per-layer KV connector hooks.
    moe = llm_args.moe_config
    load_format = str(getattr(llm_args.load_format, "name", llm_args.load_format)).upper()

    cold_window = getattr(llm_args.kv_cache_compression_config, "mixed_precision_high_window", None)
    sparse = model_config.sparse_attention_config or llm_args.sparse_attention_config
    load_balancer = moe.load_balancer or model_config.moe_load_balancer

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
                f"local_attention_window {window}",
                "a positive integer",
                isinstance(window, int) and not isinstance(window, bool) and window > 0,
            ),
            (
                f"global_attention_every_n_layers {every} and layer_types",
                "three sliding layers followed by one full layer in each group of four",
                isinstance(every, int)
                and every == 4
                and layer_types == (["sliding_attention"] * 3 + ["full_attention"]) * 16,
            ),
            (
                f"num_dense_blocks {dense} and mlp_layer_types",
                "a dense prefix of 0 to 64 layers followed by sparse layers",
                isinstance(dense, int)
                and not isinstance(dense, bool)
                and 0 <= dense <= 64
                and (
                    mlp_types is None or mlp_types == ["dense"] * dense + ["sparse"] * (64 - dense)
                ),
            ),
            (
                f"rope_theta {rope_theta or None}",
                "a positive rope_theta, in the config or in rope_parameters",
                rope_theta > 0,
            ),
            (
                f"rope {ropes}",
                "no scaling on sliding layers and no RoPE on full layers",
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
                f"lm_head_tp_in_adp={bool(getattr(mapping, 'enable_lm_head_tp_in_adp', False))}",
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
                windows,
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
                "moe_config.load_balancer",
                "unset: expert load balancing (EPLB) is not implemented",
                load_balancer is None,
            ),
            (
                f"load_format {load_format}",
                "not DUMMY: the dummy initializer has no values for the uint8 MXFP4 experts",
                load_format != "DUMMY",
            ),
            (
                f"{mapping.world_size} ranks on {nodes} node(s) with "
                f"attention_dp={bool(mapping.enable_attention_dp)} "
                f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size}",
                "attention TP or DP at 4 ranks in one node, at 8 ranks in one eight-GPU node "
                "or over two four-GPU nodes, or attention DP at 16 ranks over four four-GPU "
                "nodes, the experts over an EP group of every rank",
                layout in _LAYOUTS,
            ),
        )
        if not met
    ]
    if not unmet:
        from .ergo_mxfp4__sm_103__default.modeling import ModelingV2ErgoMxfp4Sm103Default

        return ModelingV2ErgoMxfp4Sm103Default

    raise NoTarget(
        "the ergo ModelCore (Ergo with MXFP4 routed experts on sm_103) does not serve this "
        "deployment: " + "; ".join(unmet)
    )
