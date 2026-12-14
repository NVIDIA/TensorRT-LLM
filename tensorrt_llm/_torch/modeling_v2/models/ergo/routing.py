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

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes, tp_reaches_across_nodes

# The GPUs the default ModelCore has run on: sm_103 (GB300 and B300).
_SMS = frozenset({(10, 3)})

# The layouts the default ModelCore has run, as (world_size, nodes, attention_dp, moe_tp, moe_ep).
# An expert's output is normalized on its own before the routes are summed, so an expert
# cannot be split over an MoE TP group: only moe_tp == 1 is implemented.
_TEP_LAYOUTS = frozenset(
    {
        (4, 1, False, 1, 4),  # one GB300 tray: attention TP 4, experts split over EP 4
        (8, 2, False, 1, 8),  # two trays of one NVLink domain: attention TP 8, EP 8
        (4, 1, True, 1, 4),  # one tray, attention DP: every rank its own requests, EP 4
        (8, 2, True, 1, 8),  # two trays, attention DP, EP 8
        (16, 4, True, 1, 16),  # four trays, attention DP, EP 16
        (8, 1, False, 1, 8),  # one eight-GPU B300 node: attention TP 8, EP 8
        (8, 1, True, 1, 8),  # one B300 node, attention DP, EP 8
    }
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs


def _expert_quant_method(pretrained_config) -> str | None:
    """The checkpoint's routed-expert format: ``quantization_config.quant_method`` in config.json."""
    quant = getattr(pretrained_config, "quantization_config", None)
    if quant is None:
        return None
    if isinstance(quant, dict):
        return quant.get("quant_method")
    return getattr(quant, "quant_method", None)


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

    # Speculative decoding is off, or the engine's standalone DSpark: a drafter checkpoint of
    # its own, verified in this engine, every request with the same draft length.
    dspark = (
        spec_config is not None
        and spec_config.spec_dec_mode.is_dspark()
        and spec_config.spec_dec_mode.use_one_engine()
        and not spec_config.draft_is_embedded_in_target
        and not spec_config.enable_confidence_scheduling
    )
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
    # A prefill CUDA graph replays the ModelCore's forward without running it, and the forward
    # reads the step's host state (the attention call's batch arguments): replayed, it would
    # attend with the capture's.
    prefill_graph = str(llm_args.prefill_cuda_graph_backend.value)
    no_prefill_graph = prefill_graph == "disabled"

    # Each requirement of the ModelCore, as what this deployment has and what it would need.
    spec_name = type(spec_config).__name__ if spec_config is not None else "off"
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
                shape == (64, 8192, 256),
            ),
            (
                f"routed experts {expert_quant or 'unquantized'}",
                "mxfp4 only",
                expert_quant == "mxfp4",
            ),
            (f"options {options}", "the defaults only", implemented_options),
            (
                f"heads {split[0]}/{split[1]}, shared {split[2]}, first dense {split[3]} "
                f"over attention TP {attn_tp}",
                "each a multiple of the attention TP size",
                splits_evenly,
            ),
            (
                f"speculative decoding {spec_name}",
                "off, or standalone DSpark at one draft length",
                spec_config is None or dspark,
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
            (f"prefill CUDA graph {prefill_graph}", "disabled only", no_prefill_graph),
            (
                f"{mapping.world_size} ranks on {nodes} node(s) with "
                f"attention_dp={bool(mapping.enable_attention_dp)} "
                f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size}",
                "attention TP or DP at 4 ranks in one node, at 8 ranks in one eight-GPU node "
                "or over two four-GPU nodes, or attention DP at 16 ranks over four four-GPU "
                "nodes, the experts over an EP group of every rank",
                layout in _TEP_LAYOUTS,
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
