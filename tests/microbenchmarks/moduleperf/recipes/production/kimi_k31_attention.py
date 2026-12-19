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

"""Kimi K3.1 Pro DSA sparse MLA decode through the production attention module.

``chain()`` calls ``K31MLARuntime.forward`` of
``tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py``
(the decoder layer's ``self_attn``) on one TP1 rank: the fused q_a/kv_a projection, the q_a/kv_a
RMSNorms, q_b, the DSA indexer projections and FP8 quantization, the indexer K-cache write, the
Top-K, the absorbed sparse MLA over the FP8 latent cache (latent append included), the V
absorption, the sigmoid output gate and ``o_proj``.  TP1 has no output all-reduce
(``K31MLARuntime._o_allreduce`` is None at tp_size 1), so no communication is shimmed.

The module is built from a one-layer K3.1 text config (the checkpoint geometry of
``tests/unittest/_torch/modeling_v2/models/kimi_k31/_k31_builders.py``; there is no K3.1 checkpoint
config on the clusters) and filled with synthetic BF16 checkpoint tensors through the target's
production loader ``weights.load_text_model`` (Q-A/KV-A fusion, KV-B split into the runtime
``[all K | all V]`` layout plus ``k_b_proj_trans`` / ``v_b_proj``), then ``post_load_weights``
(the indexer's fused wk/weights_proj weight).  The KV cache is the target's own
``runtime_hooks.kv_cache_manager_cls`` (``KimiK3DSAHybridCacheManager``, FP8 latent pool plus
the DSA indexer K-cache) with ``add_dummy_requests`` decode requests, and the metadata is the
target's ``runtime_hooks.attention_backend_cls.Metadata`` (``K31DSAtrtllmAttentionMetadata``)
after ``prepare()``, as ``tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_mla_steps.py``
and ``.../kimi_k31/ops/attention/test_modeling_v2_dsa_indexer.py`` build them.  The cached history
is synthetic (random FP8 latent rows and index keys).

Stages split the production forward at its registered custom ops
(``dsa_graph_ops.forward_sparse_attn_custom_op`` and ``K31MLA.forward``): ``projection`` is
``trtllm::k31_mla_dsa_proj``, ``attention`` is ``trtllm::k31_mla_dsa_attn_inplace`` (indexer
K-cache update, Top-K and sparse attention) and ``output`` is the output gate plus ``o_proj``.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Mapping

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "kimi_k31_pro_mxfp4__sm_10x__default"
_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
_TARGET = f"{_PACKAGE}.{MODEL}"
LAYER_IDX = 0
#: Attention heads of the checkpoint; the absorbed MQA backend pads them to ``GEOMETRY["num_heads"]``.
MODEL_HEADS = 96

RECIPE = register(
    SubgraphRecipe(
        name="kimi_k31_attention_module",
        module="attention",
        model_core="kimi_k31",
        import_path="moduleperf.recipes.production.kimi_k31_attention",
        stages=("projection", "attention", "output"),
        weight_layout_source=(
            "synthetic K3.1 checkpoint tensors through "
            "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/"
            "weights.py:load_text_model; config geometry from "
            "tests/unittest/_torch/modeling_v2/models/kimi_k31/_k31_builders.py:checkpoint_dir"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: One TP1 rank of the production model (routing.py _SHAPE, config.py DSA_INDEXER, dsa_attention.py).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 128,  # padded_attention_heads(96) at TP1
    "num_kv_heads": 1,
    "head_dim": 576,  # kv_lora_rank + qk_rope_head_dim
    "v_head_dim": 512,  # kv_lora_rank
    "hidden_size": 7168,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "tokens_per_block": 64,
    "indices_block_size": 1,
    "q_scaling": 1.0,
}

#: ``GEOMETRY`` keys a row must state exactly.
_EXACT = (
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "v_head_dim",
    "hidden_size",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "tokens_per_block",
)

#: The one-layer K3.1 text config (layer 1, 1-indexed, is the DSA MLA layer).
TEXT_CONFIG: Mapping[str, Any] = {
    "vocab_size": 128,
    "hidden_size": GEOMETRY["hidden_size"],
    "intermediate_size": 256,
    "num_hidden_layers": 1,
    "attn_res_block_size": 1,
    "num_attention_heads": MODEL_HEADS,
    "num_key_value_heads": MODEL_HEADS,
    "q_lora_rank": GEOMETRY["q_lora_rank"],
    "kv_lora_rank": GEOMETRY["kv_lora_rank"],
    "qk_nope_head_dim": GEOMETRY["qk_nope_head_dim"],
    "qk_rope_head_dim": GEOMETRY["qk_rope_head_dim"],
    "v_head_dim": 128,
    "rms_norm_eps": 1e-5,
    "mla_use_nope": True,
    "mla_use_output_gate": True,
    "linear_attn_config": {
        "kda_layers": [],
        "full_attn_layers": [1],
        "head_dim": 128,
        "num_heads": MODEL_HEADS,
    },
    "dsa_config": {
        "dsa_layers": [1],
        "index_topk": GEOMETRY["index_topk"],
        "index_head_dim": GEOMETRY["index_head_dim"],
        "index_num_heads": GEOMETRY["index_n_heads"],
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "indexer_use_fp8": False,
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    },
}

#: Production calls the stages decompose; build() fails loudly when one is renamed or dropped.
_COMPOSITION = (
    ("K31MLARuntime.forward", "self.mixer("),
    ("K31MLA.forward", "create_mla_outputs("),
    ("K31MLA.forward", "self._forward_custom_op("),
    ("K31MLA.forward", "self._apply_output_gate("),
    ("K31MLA.forward", "self._project_output("),
)
_CUSTOM_OP_CALLS = ("k31_mla_dsa_proj(", "mla_dsa_attn_inplace(")


def validate(case: Any) -> None:
    """Accept generation rows that state the production TP1-rank geometry of the general target."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the decode path; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one rank's heads with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(
                f"{RECIPE.name} requires {key}={GEOMETRY[key]} (TP1 rank), got {got!r}"
            )
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(case_value(case, "num_cached_tokens") or 0) < GEOMETRY["index_topk"]:
        raise ValueError(
            f"{RECIPE.name} needs num_cached_tokens >= {GEOMETRY['index_topk']} so the indexer "
            "selects the top-k (shorter rows take the identity table and skip the indexer)"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 latent KV cache")
    if case_value(case, "dtype") not in (None, "bfloat16"):
        raise ValueError(f"{RECIPE.name} runs the BF16 attention projections; dtype=bfloat16")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of the decode step and its KV cache (CPU-only)."""
    g = GEOMETRY
    batch = int(case_value(case, "batch_size"))
    kv_len = int(case_value(case, "num_cached_tokens")) + 1
    tpb = g["tokens_per_block"]
    pages_per_request = -(-kv_len // tpb)
    max_context_len = -(-kv_len // 256) * 256  # logits row stride (whole 256-key splits)
    plan = {
        "batch": batch,
        "rows": batch,
        "kv_len": kv_len,
        "pages_per_request": pages_per_request,
        "num_pages": batch * pages_per_request,
        "max_context_len": max_context_len,
        "max_seq_len": kv_len,
        "stride_factor": tpb,  # page_index_scale 1 * tokens_per_block
        "layer_id": 0,
        "bmm1": g["qk_nope_head_dim"] + g["qk_rope_head_dim"],
    }
    plan["cached_tokens"] = plan["kv_len"] - 1
    # Room for the step's pages on top of the requests' history (the hybrid pool places well
    # under max_tokens, see test_modeling_v2_dsa_indexer.create_dsa_cache_manager).
    plan["max_tokens"] = plan["batch"] * plan["pages_per_request"] * tpb * 4
    plan["max_position_embeddings"] = plan["pages_per_request"] * tpb
    return plan


class CompositionMismatch(RuntimeError):
    """The measured wheel no longer has the recipe's expected production call chain."""


def composition_source(fn: Any, name: str) -> str:
    """Read the actual wheel source for an untimed recipe compatibility check."""
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: cannot inspect production {name}") from exc


def check_calls(fn: Any, name: str, calls: tuple[str, ...]) -> None:
    """Check the actual wheel source before timing a caller that depends on this boundary."""
    source = composition_source(fn, name)
    for call in calls:
        if call not in source:
            raise CompositionMismatch(f"{RECIPE.name}: production {name} no longer calls {call}")


def check_composition(target: Any, graph_ops: Any) -> None:
    """Raise when the production forward no longer runs the calls ``stages()`` decomposes it into."""
    for qualname, call in _COMPOSITION:
        cls_name, method = qualname.split(".")
        check_calls(getattr(getattr(target, cls_name), method), qualname, (call,))
    check_calls(
        graph_ops.forward_sparse_attn_custom_op,
        "forward_sparse_attn_custom_op",
        _CUSTOM_OP_CALLS,
    )


def synthetic_checkpoint(
    torch: Any, mixer: Any, params: Mapping[str, Any], name_map: Mapping[str, str], keys, gen: Any
) -> dict[str, Any]:
    """BF16 checkpoint tensors for ``keys`` in the checkpoint's (unfused, unsplit) shapes."""
    shapes = {name_map[name]: tuple(param.shape) for name, param in params.items()}
    dtypes = {name_map[name]: param.dtype for name, param in params.items()}
    for key in keys:
        if key.endswith(".kv_a_proj_with_mqa.weight"):
            shapes[key] = (mixer.kv_lora_rank + mixer.qk_rope_head_dim, mixer.hidden_size)
        elif key.endswith(".q_a_proj.weight"):
            shapes[key] = (mixer.q_lora_rank, mixer.hidden_size)
            dtypes[key] = torch.bfloat16
    weights = {}
    device = gen.device
    for key in sorted(keys):
        shape = shapes[key]
        values = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        if len(shape) == 1:
            values = values * 0.1 + (0.0 if key.endswith(".bias") else 1.0)
        else:
            values = values / shape[-1] ** 0.5
        weights[key] = values.to(dtypes[key])
    return weights


def _fill_cache(torch: Any, manager: Any, gen: Any) -> None:
    """Random FP8 latent rows and FP8 index keys (unit scales) for the requests' history."""
    fp8 = torch.float8_e4m3fn
    tpb, ihd = GEOMETRY["tokens_per_block"], GEOMETRY["index_head_dim"]
    pool = manager.get_buffers(LAYER_IDX)
    for chunk in pool.view(pool.shape[0], -1).split(256):
        noise = torch.randn(chunk.shape, generator=gen, device=chunk.device)
        chunk.copy_(noise.to(fp8).view(chunk.dtype))
    index = manager.get_indexer_k_cache_buffers(LAYER_IDX)
    flat = index.reshape(index.shape[0], -1)
    keys = flat[:, : tpb * ihd]
    noise = torch.randn(keys.shape, generator=gen, device=keys.device)
    keys.copy_(noise.to(fp8).view(torch.uint8))
    scales = torch.ones(flat.shape[0], tpb, dtype=torch.float32, device=flat.device)
    flat[:, tpb * ihd :].copy_(scales.view(torch.uint8))


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
    from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm._torch.utils import AuxStreamType
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping as TpMapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    from ...adapters.attention_module import torch_device, weight_seed
    from ...adapters.base import ModuleHandle

    target = importlib.import_module(f"{_TARGET}.modeling")
    loader = importlib.import_module(f"{_TARGET}.weights")
    config_module = importlib.import_module(f"{_PACKAGE}.config")
    graph_ops = importlib.import_module(f"{_PACKAGE}.ops.attention.dsa_graph_ops")
    check_composition(target, graph_ops)
    hooks = target.KimiK31ForConditionalGeneration.runtime_hooks

    device = torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    plan = step_plan(run.case)
    batch, kv_len = plan["batch"], plan["kv_len"]
    cfg = KimiLinearConfig(
        **TEXT_CONFIG,
        max_position_embeddings=plan["max_position_embeddings"],
        torch_dtype=torch.bfloat16,
    )
    mapping = TpMapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    sparse = DeepSeekSparseAttentionConfig(
        **config_module.dsa_model_defaults()["sparse_attention_config"]
    )
    model_config = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        attn_backend="TRTLLM",
        sparse_attention_config=sparse,
    )

    # The decoder layer's attention (K31DecoderLayer.self_attn) under the trunk names the loader maps.
    aux = {AuxStreamType.Attention: torch.cuda.Stream(device)}
    with torch.device(device):
        runtime = target.K31MLARuntime(cfg, LAYER_IDX, model_config, aux)
    layer = torch.nn.Module()
    layer.self_attn = runtime
    layer.is_kda = False
    holder = torch.nn.Module()
    holder.model = torch.nn.Module()
    holder.model.layers = torch.nn.ModuleList([layer])
    holder.model_config = model_config

    gen = torch.Generator(device=device).manual_seed(weight_seed(run, ctx, RECIPE))
    params = loader.trunk_parameters(holder)
    name_map, expected_keys, expert_jobs = loader.checkpoint_name_plan(holder, "")
    if expert_jobs:
        raise RuntimeError(f"{RECIPE.name}: the attention holder must hold no routed experts")
    checkpoint = synthetic_checkpoint(torch, runtime.mixer, params, name_map, expected_keys, gen)
    loader.load_text_model(holder, checkpoint)
    del checkpoint
    for module in runtime.modules():
        if callable(getattr(module, "post_load_weights", None)):
            module.post_load_weights()

    manager = hooks.kv_cache_manager_cls(
        mamba_params=MambaKVCacheParams(
            state_size=8,
            conv_kernel=4,
            num_heads=4,
            n_groups=4,
            head_dim=8,
            mamba_layer_mask=[False, True],
            target_full_attention_layer_mask=[True, False],
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=KvCacheConfig(
            max_tokens=plan["max_tokens"], enable_block_reuse=False, host_cache_size=0
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_kv_heads=GEOMETRY["num_kv_heads"],
        head_dim=GEOMETRY["head_dim"],
        tokens_per_block=GEOMETRY["tokens_per_block"],
        max_seq_len=plan["max_position_embeddings"],
        max_batch_size=batch,
        mapping=mapping,
        dtype=DataType.FP8,
        layer_mask=[True, False],
        sparse_attention_config=sparse,
        pretrained_config=cfg,
    )
    request_ids = list(range(batch))
    requests = manager.add_dummy_requests(request_ids, [kv_len] * batch, is_gen=True)
    if requests is None:
        manager.shutdown()
        raise RuntimeError(f"{RECIPE.name}: the KV cache could not place {batch} requests")
    _fill_cache(torch, manager, gen)

    metadata = hooks.attention_backend_cls.Metadata(
        seq_lens=torch.ones(batch, dtype=torch.int),
        request_ids=request_ids,
        max_num_requests=batch,
        num_contexts=0,
        prompt_lens=[plan["cached_tokens"]] * batch,
        max_num_tokens=batch,
        kv_cache_manager=manager,
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[plan["cached_tokens"]] * batch
        ),
        mapping=mapping,
        sparse_attention_config=sparse,
    )
    metadata.prepare()
    torch.cuda.synchronize(device)

    mixer = runtime.mixer
    return ModuleHandle(
        module=runtime,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "device": device,
            "runtime": runtime,
            "mixer": mixer,
            "model_config": model_config,
            "graph_ops": graph_ops,
            "manager": manager,
            "requests": requests,
            "metadata": metadata,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k != "kv_len"},
            "weight_semantics": RECIPE.weight_semantics,
            "production_module": f"{_TARGET}.modeling.K31MLARuntime",
            "kv_cache_manager": type(manager).__name__,
            "attention_metadata": type(metadata).__name__,
            "num_heads_attn": int(mixer.num_heads_attn),
            "output_allreduce": runtime._o_allreduce is not None,
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from ...adapters.attention_module import inputs_seed
    from ...adapters.base import InputPack

    s = handle.state
    device, plan = s["device"], s["plan"]
    seed = inputs_seed(run, ctx)
    gen = torch.Generator(device=device).manual_seed(seed)
    hidden = torch.randn(plan["batch"], GEOMETRY["hidden_size"], generator=gen, device=device).to(
        torch.bfloat16
    )
    s["extra_attrs"] = _extra_attrs(s)
    torch.cuda.synchronize(device)
    return InputPack(
        tensors={"hidden_states": hidden},
        metadata={"rows": plan["batch"], "input_seed": seed},
        seed=seed,
    )


def _extra_attrs(state: Mapping[str, Any]) -> dict[str, Any]:
    import weakref

    attrs = dict(state["model_config"].extra_attrs)
    attrs["attention_metadata"] = weakref.ref(state["metadata"])
    return attrs


def _with_attrs(state: Mapping[str, Any], fn: Any) -> Any:
    from tensorrt_llm._torch.utils import model_extra_attrs

    attrs = state["extra_attrs"]

    def call() -> Any:
        with model_extra_attrs(attrs):
            return fn()

    return call


def chain(handle: Any, inputs: Any) -> Any:
    """The production attention forward (``K31MLARuntime.forward``) on one decode step."""
    s, hidden = handle.state, inputs.tensors["hidden_states"]
    runtime, metadata = s["runtime"], s["metadata"]
    return _with_attrs(s, lambda: runtime(hidden, metadata))


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """The production forward's custom ops on intermediates staged once here."""
    import torch

    s, hidden = handle.state, inputs.tensors["hidden_states"]
    mixer, metadata = s["mixer"], s["metadata"]
    layer = mixer.layer_idx_str
    ops = torch.ops.trtllm

    def projection() -> Any:
        return ops.k31_mla_dsa_proj(hidden, None, layer)

    with torch.inference_mode():
        proj = _with_attrs(s, projection)()
        core = _with_attrs(s, lambda: ops.k31_create_mla_outputs(hidden, layer))()

    def attention() -> Any:
        ops.k31_mla_dsa_attn_inplace(
            proj[0], proj[1], proj[2], proj[3], list(proj[4:]), None, layer, core
        )
        return core

    with torch.inference_mode():
        _with_attrs(s, attention)()
    torch.cuda.synchronize(s["device"])

    def output() -> Any:
        gated = mixer._apply_output_gate(hidden, core)
        return mixer._project_output([gated], None, metadata)

    return (
        ChainStage("projection", _with_attrs(s, projection)),
        ChainStage("attention", _with_attrs(s, attention)),
        ChainStage("output", _with_attrs(s, output)),
    )
