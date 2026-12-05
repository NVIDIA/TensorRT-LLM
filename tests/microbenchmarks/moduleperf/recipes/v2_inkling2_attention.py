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

"""Inkling2 decode attention: ``inkling2_attention_prologue -> inkling2_paged_attention``.

Mirrors ``AttentionLayer`` of
``tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py``
lines 283-322: the prologue (q/k L2 clip, RMS norm, global-layer log scaling), the
true-fp32 ``r @ rel_proj`` relative bias, then the paged sink/gate attention, which
appends this step's K/V to the BF16 HND pool and attends the cached prefix.

Geometry is one TP4 rank of ``inkling_2_small_nvfp4__sm_103__tep4``: 12 query and
2 KV heads (48 / 8 over TP4, ``inkling2/README.md`` "attention TP4 (12 query and
2 KV heads per rank)", ``weights.py`` ``Shares``), head_dim 128, d_rel 16,
32-token pages.  A global layer (``attention_window_size`` blank) uses
``rel_extent`` 1024 and log scaling; a sliding layer (``attention_window_size``
1024) has no tau and its relative extent is the window (``config.py``
``rel_extent_of``).

The KV pool, page table, tile plan, sink and gate follow ``_build`` of
``tests/unittest/_torch/modeling_v2/models/inkling2/ops/attention/
test_modeling_v2_inkling2_paged_attention.py`` lines 31-92; the prologue's
inputs and clip constants follow ``test_modeling_v2_inkling2_attention_prologue.py``.
Every tensor, including tau, the tile plan and the step metadata, is staged in
``make_inputs``, so ``chain()`` only launches kernels and captures under CUDA graphs.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, register

MODEL = "inkling_2_small_nvfp4__sm_103__tep4"
_OPS = "tensorrt_llm._torch.modeling_v2.models.inkling2"

RECIPE = register(
    SubgraphRecipe(
        name="inkling2_prologue_paged_attention",
        module="attention",
        model_core="inkling2",
        import_path="moduleperf.recipes.v2_inkling2_attention",
        stages=("prologue", "attention"),
        weight_layout_source=(
            "q_scale [heads, head_dim] / r_scale [heads, d_rel] / rel_proj [d_rel, rel_extent] "
            "bf16: tensorrt_llm/_torch/modeling_v2/models/inkling2/"
            "inkling_2_small_nvfp4__sm_103__tep4/weights.py:218-226; KV pool "
            "[pages, 2, kv_heads, 32, 128] bf16 HND with shuffled page table: "
            "tests/unittest/_torch/modeling_v2/models/inkling2/ops/attention/"
            "test_modeling_v2_inkling2_paged_attention.py:31-92"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One TP4 rank of the production model (README / config.py / weights.py).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 12,
    "num_kv_heads": 2,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "sliding_window": 1024,
    "tokens_per_block": 32,
    "qk_clip_threshold": 22.627416997969522,
    "rel_clip_threshold": 8.0,
    "rms_norm_eps": 1e-6,
    "log_scaling_alpha": 0.1,
    "log_scaling_n_floor": 8192.0,
}

_EXACT = {
    "num_heads": GEOMETRY["num_heads"],
    "num_kv_heads": GEOMETRY["num_kv_heads"],
    "head_dim": GEOMETRY["head_dim"],
    "tokens_per_block": GEOMETRY["tokens_per_block"],
}


def _value(case: Any, key: str) -> Any:
    for section in (case.workload, case.config, case.timing):
        if key in section:
            return section[key]
    return None


def validate(case: Any) -> None:
    """Accept generation rows that state the production per-rank geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the decode path; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one TP4 rank's heads with world_size=1")
    for key, want in _EXACT.items():
        got = _value(case, key)
        if got != want:
            raise ValueError(f"{RECIPE.name} requires {key}={want} (TP4 rank), got {got!r}")
    if _value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(_value(case, "num_cached_tokens") or 0) < 1:
        raise ValueError(f"{RECIPE.name} needs num_cached_tokens >= 1")
    if _value(case, "kv_cache_dtype") not in (None, "bf16"):
        raise ValueError(f"{RECIPE.name} uses the target's BF16 KV cache")
    window = _value(case, "attention_window_size")
    if window not in (None, GEOMETRY["sliding_window"]):
        raise ValueError(
            f"{RECIPE.name} attention_window_size must be blank (global) or "
            f"{GEOMETRY['sliding_window']} (sliding), got {window!r}"
        )


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(_value(case, "batch_size"))
    cached = int(_value(case, "num_cached_tokens"))
    tpb = GEOMETRY["tokens_per_block"]
    sliding = _value(case, "attention_window_size") is not None
    kv_len = cached + 1
    width = -(-kv_len // tpb)
    return {
        "batch": batch,
        "cached": cached,
        "kv_len": kv_len,
        "pages_per_request": width,
        "num_pages": batch * width + 3,
        "global_layer": not sliding,
        "window": GEOMETRY["sliding_window"] if sliding else 0,
        "rel_extent": GEOMETRY["sliding_window"] if sliding else GEOMETRY["rel_extent"],
    }


def build(run: Any, ctx: Any) -> Any:
    import torch

    from ..adapters.attention_subgraph import weight_seed
    from ..adapters.base import ModuleHandle
    from .v2_thop_attention import _torch_device

    prologue_mod = importlib.import_module(f"{_OPS}.ops.attention.inkling2_attention_prologue")
    paged_mod = importlib.import_module(f"{_OPS}.ops.attention.inkling2_paged_attention")
    kernels = importlib.import_module(f"{_OPS}.kernels.paged_attention")
    catalog = importlib.import_module("tensorrt_llm._torch.modeling_v2.catalog._op")
    plan = step_plan(run.case)
    device = _torch_device(torch, ctx.device)
    seed = weight_seed(run, ctx, RECIPE)
    g = torch.Generator(device=device).manual_seed(seed)
    h, d, d_rel = GEOMETRY["num_heads"], GEOMETRY["head_dim"], GEOMETRY["d_rel"]
    weights = {
        # Clip scales near one, as the prologue unit test draws them.
        "q_scale": (1.0 + 0.1 * torch.randn(h, d, generator=g, device=device)).to(torch.bfloat16),
        "r_scale": (1.0 + 0.1 * torch.randn(h, d_rel, generator=g, device=device)).to(
            torch.bfloat16
        ),
        "rel_proj": torch.randn(d_rel, plan["rel_extent"], generator=g, device=device).to(
            torch.bfloat16
        ),
    }
    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "weights": weights,
            "prologue": prologue_mod.inkling2_attention_prologue,
            "log_scaling": prologue_mod.log_scaling,
            "paged_attention": paged_mod.inkling2_paged_attention,
            "sm_scale": paged_mod.SM_SCALE,
            "tile_plan": kernels.tile_plan,
            "block_tokens": kernels.block_tokens,
            "true_fp32_matmul": catalog.true_fp32_matmul,
            "matmul": torch.matmul,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": dict(plan),
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": seed,
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from ..adapters.attention_subgraph import inputs_seed
    from ..adapters.base import InputPack
    from .v2_thop_attention import _torch_device

    s, plan = handle.state, handle.state["plan"]
    device = _torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    g = torch.Generator(device=device).manual_seed(seed)
    cpu = torch.Generator().manual_seed(seed)
    h, kvh, d = GEOMETRY["num_heads"], GEOMETRY["num_kv_heads"], GEOMETRY["head_dim"]
    tpb, batch = GEOMETRY["tokens_per_block"], plan["batch"]
    # _build: shuffled pages whose cached positions already hold keys and values.
    pool = torch.randn(plan["num_pages"], 2, kvh, tpb, d, generator=g, device=device)
    pool[:, 0] *= 1.5
    pool = pool.to(torch.bfloat16)
    order = torch.randperm(plan["num_pages"], generator=cpu)
    width = plan["pages_per_request"]
    page_table = torch.full((batch, width), -1, dtype=torch.int32)
    for r in range(batch):
        page_table[r] = order[r * width : (r + 1) * width].to(torch.int32)
    lengths = [1] * batch
    block_t = s["block_tokens"](max(lengths))
    tile_request, tile_start = s["tile_plan"](lengths, block_t, device)
    t = batch
    tensors = {
        "q": (1.5 * torch.randn(t, h, d, generator=g, device=device)).to(torch.bfloat16),
        "k": (1.5 * torch.randn(t, kvh, d, generator=g, device=device)).to(torch.bfloat16),
        "v": torch.randn(t, kvh, d, generator=g, device=device).to(torch.bfloat16),
        "r": torch.randn(t, h, GEOMETRY["d_rel"], generator=g, device=device).to(torch.bfloat16),
        "sink": (2.0 * torch.randn(t, h, generator=g, device=device)).to(torch.bfloat16),
        "gate": (2.0 * torch.randn(t, h, d, generator=g, device=device)).to(torch.bfloat16),
        "kv_pool": pool,
        "page_table": page_table.to(device),
        "query_start": torch.arange(batch + 1, dtype=torch.int32, device=device),
        "kv_len": torch.full((batch,), plan["kv_len"], dtype=torch.int32, device=device),
        "token_request": torch.arange(batch, dtype=torch.int32, device=device),
        "tile_request": tile_request,
        "tile_start": tile_start,
        # The new token sits at position ``cached`` of every request.
        "tau": (
            s["log_scaling"](
                torch.full((t,), plan["cached"], dtype=torch.int64, device=device),
                GEOMETRY["log_scaling_alpha"],
                GEOMETRY["log_scaling_n_floor"],
            )
            if plan["global_layer"]
            else None
        ),
    }
    torch.cuda.synchronize(device)
    return InputPack(
        tensors=tensors,
        metadata={
            "block_t": block_t,
            "window": plan["window"],
            "tokens": t,
            "input_seed": seed,
        },
        seed=seed,
    )


def _prologue(handle: Any, inputs: Any) -> Any:
    s, w, x = handle.state, handle.state["weights"], inputs.tensors

    def call() -> Any:
        q, k, v, r = s["prologue"](
            x["q"],
            x["k"],
            x["v"],
            x["r"],
            w["q_scale"],
            w["r_scale"],
            x["tau"],
            GEOMETRY["qk_clip_threshold"],
            GEOMETRY["rel_clip_threshold"],
            GEOMETRY["rms_norm_eps"],
        )
        with s["true_fp32_matmul"]():
            rel_logits = s["matmul"](r.float(), w["rel_proj"].float())
        return q, k, v, rel_logits

    return call


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    s, x, meta = handle.state, inputs.tensors, inputs.metadata

    def call() -> Any:
        q, k, v, rel_logits = staged()
        return s["paged_attention"](
            q,
            k,
            v,
            x["kv_pool"],
            x["page_table"],
            x["query_start"],
            x["kv_len"],
            x["token_request"],
            x["tile_request"],
            x["tile_start"],
            meta["block_t"],
            rel_logits,
            x["sink"],
            x["gate"],
            meta["window"],
            s["sm_scale"],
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
