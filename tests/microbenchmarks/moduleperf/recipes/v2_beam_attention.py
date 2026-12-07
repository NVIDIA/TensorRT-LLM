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

"""Beam (Reflection) attention sublayer: ``q/k norm + rope -> thop_attention -> output gate``.

Mirrors ``attention`` of
``tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py`` (the one function the
production ``BeamCheckpointLayoutBf16Sm103Tp4.attention`` calls at
``_tp4/component_bf16.py``), minus the q/k/v/gate/o projections and the one
post-attention all-reduce.

Measured boundary, one fresh-context step of one request per call:

* ``prologue``: per-head q/k RMS norm (``flashinfer_rmsnorm`` on the projected
  ``[T, heads*d]`` / ``[T, kv_heads*d]`` rows), then -- on a sliding layer --
  ``beam_neox_rope`` fp32 NeoX rotation, or -- on a full-attention layer -- the
  per-token NoPE query scale (``beam_nope_query_scale`` on q only, k unchanged);
* ``attention``: ``thop_attention`` (causal, scale ``1/sqrt(128)``, 6 q heads per
  kv head, window 512 on a sliding layer / the whole context on a full one) over
  the packed ``qa|ka|v`` rows, then ``beam_output_gate`` (``a * sigmoid(g +
  gate_bias)`` per head).

Outside the chain: the q/k/v/gate projections and the o_proj GEMM (``cublas_mm``),
and the post-attention TP all-reduce of the o_proj partial.  The q/k/v/gate inputs
are the projection outputs, staged in ``make_inputs`` exactly as the projections
leave them (bf16, ``[T, width]``), so the recipe times only the attention-specific
operators the production path runs.

Geometry is one TP4 rank of ``full_model_nvfp4__sm_103__tp4``: 12 query and 2 KV
heads (48 / 8 over TP4, ``_tp4/component_bf16.py`` ``local_heads`` /
``local_kv_heads``), head_dim 128, hidden 5120, sliding window 512, RoPE theta
10000.0, per-head RMS norm eps 1e-6.  The KV pool is the production BF16 HND layout
``[blocks, 2, kv_heads, 32, 128]`` with 32-token pages
(``tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/
test_dense_block.py`` ``fresh_context`` / ``KV_CACHE``); the pool is sized for the
layer's retention window (512 on a sliding layer), not the context length.  The
explicit ``thop_attention`` batch state follows ``_attention.step_args`` and
``_attention.CALL_CONSTANTS`` for the standard BF16 context path (``quant_mode=0``,
``position_embedding_type=0`` -- RoPE is applied outside the op).

Weights are ``synthetic_random``: ``q_norm``/``k_norm`` are per-head ``[head_dim]``
bf16 RMS-norm weights, ``gate_bias`` is ``[heads]`` bf16, and the KV pool starts
empty (a fresh context appends this step's K/V).  Every tensor is staged in
``make_inputs``, so ``chain()`` only launches kernels and captures under CUDA graphs.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "full_model_nvfp4__sm_103__tp4"
_OPS = "tensorrt_llm._torch.modeling_v2.models.beam.ops.attention"

RECIPE = register(
    SubgraphRecipe(
        name="beam_thop_attention",
        module="attention",
        model_core="beam",
        import_path="moduleperf.recipes.v2_beam_attention",
        stages=("prologue", "attention"),
        weight_layout_source=(
            "q_norm/k_norm [head_dim] bf16 and gate_bias [heads] bf16: "
            "tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py; KV pool "
            "[blocks, 2, kv_heads, 32, 128] bf16 HND with 32-token pages: "
            "tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/"
            "test_dense_block.py:KV_CACHE/fresh_context"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One TP4 rank of the production model (48 q / 8 kv heads over TP4).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 12,
    "num_kv_heads": 2,
    "head_dim": 128,
    "hidden_size": 5120,
    "sliding_window": 512,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "tokens_per_block": 32,
}

_EXACT = ("num_heads", "num_kv_heads", "head_dim", "tokens_per_block")

#: thop_attention arguments that do not change with the step on these blocks,
#: mirrored from ``_attention.CALL_CONSTANTS`` for the standard BF16 context path.
CALL_CONSTANTS: Mapping[str, Any] = dict(
    k=None,
    v=None,
    output_sf=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    predicted_tokens_per_seq=1,
    attention_input_type=0,  # STANDARD
    is_mla_enable=False,
    mask_type=1,  # causal
    q_scaling=1.0,
    quant_mode=0,  # bf16
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    attention_sinks=None,
    position_embedding_type=0,  # none: RoPE/NoPE applied outside the op
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
)


def validate(case: Any) -> None:
    """Accept fresh-context rows that state the production per-rank geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "context":
        raise ValueError(f"{RECIPE.name} times a fresh-context step; phase must be context")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one TP4 rank's heads with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(f"{RECIPE.name} requires {key}={GEOMETRY[key]}, got {got!r}")
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} takes one token per generation request")
    if int(case_value(case, "num_cached_tokens") or 0) != 0:
        raise ValueError(f"{RECIPE.name} times a fresh context; num_cached_tokens must be 0")
    if case_value(case, "kv_cache_dtype") not in (None, "bf16"):
        raise ValueError(f"{RECIPE.name} uses the target's BF16 KV cache")
    window = case_value(case, "attention_window_size")
    if window not in (None, GEOMETRY["sliding_window"]):
        raise ValueError(
            f"{RECIPE.name} attention_window_size must be blank (full) or "
            f"{GEOMETRY['sliding_window']} (sliding), got {window!r}"
        )


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one fresh-context step (CPU-only, used by build and tests)."""
    g = GEOMETRY
    batch = int(case_value(case, "batch_size"))
    seq_len = int(case_value(case, "seq_len"))
    tpb = g["tokens_per_block"]
    window = case_value(case, "attention_window_size")
    sliding = window is not None
    # The cache retention covers the sliding window (512) on every layer; a sliding
    # layer attends its window, a full layer the whole cache (max_seq_len).
    capacity = max(seq_len, g["sliding_window"])
    max_seq_len = -(-capacity // tpb) * tpb
    num_blocks = max_seq_len // tpb
    return {
        "batch": batch,
        "seq_len": seq_len,
        "kv_len": seq_len,
        "total_q_rows": batch * seq_len,
        "num_blocks": num_blocks,
        "max_seq_len": max_seq_len,
        "sliding": sliding,
        "window": int(window) if sliding else max_seq_len,
        "qkv_width": (g["num_heads"] + 2 * g["num_kv_heads"]) * g["head_dim"],
    }


def build(run: Any, ctx: Any) -> Any:
    import torch

    from ..adapters.attention_subgraph import weight_seed
    from ..adapters.base import ModuleHandle
    from .v2_thop_attention import _torch_device

    norm_mod = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm"
    )
    rope_mod = importlib.import_module(f"{_OPS}.beam_neox_rope")
    nope_mod = importlib.import_module(f"{_OPS}.beam_nope_query_scale")
    thop_mod = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention"
    )
    gate_mod = importlib.import_module(f"{_OPS}.beam_output_gate")

    plan = step_plan(run.case)
    device = _torch_device(torch, ctx.device)
    seed = weight_seed(run, ctx, RECIPE)
    g = torch.Generator(device=device).manual_seed(seed)
    h, kvh, d = GEOMETRY["num_heads"], GEOMETRY["num_kv_heads"], GEOMETRY["head_dim"]
    weights = {
        "q_norm": torch.randn(d, generator=g, device=device).to(torch.bfloat16),
        "k_norm": torch.randn(d, generator=g, device=device).to(torch.bfloat16),
        "gate_bias": torch.randn(h, generator=g, device=device).to(torch.bfloat16),
    }
    # Empty BF16 HND pool: a fresh context appends this step's K/V into its own pages.
    kv_pool = torch.zeros(
        plan["num_blocks"],
        2,
        kvh,
        GEOMETRY["tokens_per_block"],
        d,
        dtype=torch.bfloat16,
        device=device,
    )
    pool_pointers = torch.zeros(1, 2, dtype=torch.int64)
    pool_pointers[0, 0] = kv_pool.data_ptr()
    pool_mapping = torch.zeros(1, 2, dtype=torch.int32)
    block_offsets = torch.zeros(
        1, plan["batch"], 2, plan["num_blocks"], dtype=torch.int32, device=device
    )
    for request in range(plan["batch"]):
        for block in range(plan["num_blocks"]):
            page = request * plan["num_blocks"] + block
            block_offsets[0, request, 0, block] = 2 * page
            block_offsets[0, request, 1, block] = 2 * page + 1
    workspace = torch.empty(0, dtype=torch.int8, device=device)

    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "weights": weights,
            "kv_pool": kv_pool,
            "pool_pointers": pool_pointers,
            "pool_mapping": pool_mapping,
            "block_offsets": block_offsets,
            "workspace": workspace,
            "flashinfer_rmsnorm": norm_mod.flashinfer_rmsnorm,
            "beam_neox_rope": rope_mod.beam_neox_rope,
            "beam_nope_query_scale": nope_mod.beam_nope_query_scale,
            "thop_attention": thop_mod.thop_attention,
            "beam_output_gate": gate_mod.beam_output_gate,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k != "batch"},
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": seed,
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from ..adapters.attention_subgraph import inputs_seed
    from ..adapters.base import InputPack
    from .v2_thop_attention import _torch_device

    plan, geo = handle.state["plan"], GEOMETRY
    device = _torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    g = torch.Generator(device=device).manual_seed(seed)
    h, kvh, d = geo["num_heads"], geo["num_kv_heads"], geo["head_dim"]
    rows = plan["total_q_rows"]
    batch, seq_len = plan["batch"], plan["seq_len"]
    # The projection outputs the prologue reads, in the production [T, width] layout.
    q = (torch.randn(rows, h * d, generator=g, device=device) * 0.7).to(torch.bfloat16)
    k = (torch.randn(rows, kvh * d, generator=g, device=device) * 0.7).to(torch.bfloat16)
    v = (torch.randn(rows, kvh * d, generator=g, device=device) * 0.7).to(torch.bfloat16)
    gate = (torch.randn(rows, h * d, generator=g, device=device) * 0.7).to(torch.bfloat16)
    # Fresh context: each request's new tokens sit at positions 0..seq_len-1.
    positions = torch.arange(seq_len, dtype=torch.int32, device=device).repeat(batch)
    core = torch.empty(rows, h * d, dtype=torch.bfloat16, device=device)
    tensors = {
        "q": q,
        "k": k,
        "v": v,
        "gate": gate,
        "positions": positions,
        "output": core,
    }
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "rows": rows,
        "batch": batch,
        "seq_len": seq_len,
        "sliding": plan["sliding"],
        "window": plan["window"],
        "max_seq_len": plan["max_seq_len"],
        "num_blocks": plan["num_blocks"],
        "qkv_width": plan["qkv_width"],
        "activation_layout": {
            "q": "bf16_rows",
            "reference": "tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py",
        },
    }
    torch.cuda.synchronize(device)
    return InputPack(tensors=tensors, metadata=metadata, seed=seed)


def _prologue(handle: Any, inputs: Any) -> Any:
    s, x, geo = handle.state, inputs.tensors, GEOMETRY
    h, kvh, d = geo["num_heads"], geo["num_kv_heads"], geo["head_dim"]
    eps = geo["rms_norm_eps"]
    sliding = inputs.metadata["sliding"]

    def call() -> Any:
        qn = s["flashinfer_rmsnorm"](x["q"].view(-1, d), s["weights"]["q_norm"], eps)
        kn = s["flashinfer_rmsnorm"](x["k"].view(-1, d), s["weights"]["k_norm"], eps)
        qn, kn = qn.view(-1, h, d), kn.view(-1, kvh, d)
        if sliding:
            qa, ka = s["beam_neox_rope"](qn, kn, x["positions"], geo["rope_theta"], 1.0)
        else:
            qa, ka = s["beam_nope_query_scale"](qn, x["positions"]), kn
        return qa, ka

    return call


def _thop_static(handle: Any, inputs: Any) -> Mapping[str, Any]:
    """The explicit ``thop_attention`` batch state, assembled once.

    Mirrors ``_attention.step_args`` + ``CALL_CONSTANTS`` for the standard BF16 context path.
    """
    import torch

    s, plan, geo = handle.state, handle.state["plan"], GEOMETRY
    device = inputs.tensors["q"].device
    batch, seq_len = plan["batch"], plan["seq_len"]
    kv_len = plan["kv_len"]
    return {
        **CALL_CONSTANTS,
        "workspace": s["workspace"],
        "sequence_length": torch.full((batch,), kv_len, dtype=torch.int32, device=device),
        "host_past_key_value_lengths": torch.full((batch,), kv_len, dtype=torch.int32),
        "host_total_kv_lens": torch.tensor([batch * kv_len, 0], dtype=torch.int32),
        "context_lengths": torch.full((batch,), seq_len, dtype=torch.int32, device=device),
        "host_context_lengths": torch.full((batch,), seq_len, dtype=torch.int32),
        "host_request_types": torch.zeros(batch, dtype=torch.int32),
        "max_context_q_len_override": None,
        "kv_cache_block_offsets": s["block_offsets"],
        "host_kv_cache_pool_pointers": s["pool_pointers"],
        "host_kv_cache_pool_mapping": s["pool_mapping"],
        "cache_indirection": None,
        "block_ids_per_seq": None,
        "local_layer_idx": 0,
        "num_heads": geo["num_heads"],
        "num_kv_heads": geo["num_kv_heads"],
        "head_size": geo["head_dim"],
        "tokens_per_block": geo["tokens_per_block"],
        "max_num_requests": batch,
        "max_context_length": plan["max_seq_len"],
        "max_seq_len": plan["max_seq_len"],
        "attention_window_size": plan["window"],
        "beam_width": 1,
        "use_paged_context_fmha": False,
        "is_cross": False,
        "is_spec_decoding_enabled": False,
        "use_spec_decoding": False,
        "is_spec_dec_tree": False,
        "spec_decoding_generation_lengths": None,
        "spec_decoding_position_offsets": None,
        "spec_decoding_packed_mask": None,
        "spec_decoding_bl_tree_mask_offset": None,
        "spec_decoding_bl_tree_mask": None,
        "spec_bl_tree_first_sparse_mask_offset_kv": None,
        "spec_decoding_target_max_draft_tokens": None,
        "num_sparse_topk": None,
        "flash_mla_tile_scheduler_metadata": None,
        "flash_mla_num_splits": None,
        "max_num_sequences": None,
        "force_prepare_spec_dec_tree_mask": False,
        "num_contexts": batch,
        "num_ctx_tokens": batch * seq_len,
        "trtllm_gen_jit_warmup": False,
    }


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    import torch

    s, x, geo = handle.state, inputs.tensors, GEOMETRY
    h, kvh, d = geo["num_heads"], geo["num_kv_heads"], geo["head_dim"]
    static = _thop_static(handle, inputs)

    def call() -> Any:
        qa, ka = staged()
        qkv = torch.cat((qa.reshape(-1, h * d), ka.reshape(-1, kvh * d), x["v"]), dim=-1)
        core = s["thop_attention"](q=qkv, output=x["output"], **static)
        return s["beam_output_gate"](
            core.view(-1, h, d), x["gate"].view(-1, h, d), s["weights"]["gate_bias"]
        )

    return call


def chain(handle: Any, inputs: Any) -> Any:
    return _attention(handle, inputs, _prologue(handle, inputs))


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """Prologue alone, then the attention on prologue outputs computed once here."""
    prologue = _prologue(handle, inputs)
    produced = prologue()
    return (
        ChainStage("prologue", prologue),
        ChainStage("attention", _attention(handle, inputs, lambda: produced)),
    )


__all__ = [
    "CALL_CONSTANTS",
    "GEOMETRY",
    "MODEL",
    "RECIPE",
    "build",
    "chain",
    "make_inputs",
    "stages",
    "step_plan",
    "validate",
]
