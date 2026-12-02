# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA graph test of a minimax_m3 ModelCore: a decode step replayed from a CUDA graph equals the eager step.

Rule 6 asks for one CUDA graph test per ModelCore: capture one step's forward as a CUDA graph, replay it on new
inputs, and get the same result as the same step without the graph. The minimax_m3 ModelCores build only at the
checkpoint's real shapes (routing pins the 60-layer shape and the decode kernels are built for it, see
``models/minimax_m3/routing.py``), so the test runs the smallest real configuration: the real checkpoint, loaded
through the LLM API with ``modeling_v2="require"`` on the deployment the ModelCore serves, without speculation.

It loads the ModelCore three times:

- eager, twice (once where ``reload_eager`` is off): ``cuda_graph_config=None``; every step runs the Targets'
  ``forward`` in Python. The second eager load measures what changes between two loads of the same deployment
  without any graph (the autotuner's tactic choices, where the KV cache pages land);
- graph: decode CUDA graphs for exactly ``batch`` requests per rank and no padding
  (``CudaGraphConfig(batch_sizes=[batch], enable_padding=False)``). The engine captures the decode step once at
  warmup, on its dummy requests, and every decode step of the generation below replays that capture on the step's
  new inputs (the token sampled the step before, the KV lengths one longer) at the batch the eager run has, so the
  same Target runs the same kernels on the same inputs with and without the graph.

Each load generates greedily ``steps`` tokens for the same prompts twice (one prefill step, then ``steps - 1`` decode
steps) and returns each step's logits. Step ``k``'s logits are compared only while the two runs fed the same tokens
into it: up to and including the first step at which their tokens differ.

- Logits: on those steps the graph run's logits lie within ``tol`` of the eager run's.
- Tokens: the graph run picks the eager run's token at every compared step, unless the eager run's top two logits at
  that step are within ``2 * tol`` (a near-tie that a difference within ``tol`` may decide either way).

Tolerance: ``tol = max(2 * spread, 2 * load_spread, 2 * graph_load_spread, one bf16 ulp at the largest logit)``.
``spread`` is the largest logit difference between the two generations of one load (eager or graph), on the steps they
fed the same tokens: the run-to-run difference of the step's kernels (for example atomics in a reduction).
``load_spread`` is the largest logit difference between the two eager loads, on the same-input steps: the load-to-load
difference of the deployment without any graph, which the graph load carries too. ``graph_load_spread`` is the largest
difference between the eager load and the graph load on single-request generations, which no graph replays (only the
multi-request batch is captured): what the graph load changes besides the replay (a smaller KV pool, its warmup). All
three are measured in the test; two times each, because each side of the comparison carries it once. The floor of one
bf16 ulp at the largest logit: the LM head rounds the logits to bf16, so a smaller difference is a different rounding
of one value. A replay that read a stale input (a captured address the step did not refresh, a host value frozen at
capture) changes logits by more than two loads differ: it runs the step on another input. Each request's per-step
differences and eager top-two margins are printed (``M3TOL``).
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

#: Prompts for the requests; a test takes as many as it has requests.
PROMPTS = (
    "The capital of France is",
    "Write one sentence about the ocean:",
    "List three prime numbers:",
    "Translate 'good morning' into German:",
    "The square root of 144 is",
    "Name a famous painter:",
    "The opposite of hot is",
    "One plus one equals",
)


@dataclass(frozen=True)
class GraphStepCase:
    """A ModelCore's deployment for the graph test.

    ``checkpoint`` is the directory under ``LLM_MODELS_ROOT``; ``deployment`` the LLM arguments of the parallel
    layout the ModelCore routes on (the ones of its accuracy test); ``world`` the ranks it needs; ``requests`` the
    number of prompts (``batch`` per rank: with attention DP the engine places one request per rank).
    """

    model_core: str
    checkpoint: str
    deployment: dict[str, Any]
    world: int
    requests: int
    batch: int
    steps: int = 8
    llm_args: dict[str, Any] = field(default_factory=dict)
    #: Load the eager deployment a second time to measure the load-to-load spread. Off where three loads of the
    #: checkpoint in one process do not fit (the M3.1-Flash ModelCores ran out of memory at the third load on
    #: VR200); the tolerance then has no load-to-load term.
    reload_eager: bool = True


def available_ranks() -> int:
    """The ranks a test can use: the MPI world under a multi-node launch, else the GPUs of this node."""
    from tensorrt_llm.llmapi.mpi_session import get_mpi_world_size

    world = get_mpi_world_size()
    return world if world > 1 else torch.cuda.device_count()


def _llm_kwargs(case: GraphStepCase, graph: bool) -> dict[str, Any]:
    from tensorrt_llm.llmapi import (
        CudaGraphConfig,
        KvCacheConfig,
        MiniMaxM3SparseAttentionConfig,
        MoeConfig,
    )

    m31 = case.checkpoint.startswith("MiniMax-M3.1")
    kwargs: dict[str, Any] = dict(
        kv_cache_config=KvCacheConfig(
            free_gpu_memory_fraction=0.5, enable_block_reuse=False, dtype="nvfp4"
        ),
        sparse_attention_config=MiniMaxM3SparseAttentionConfig(
            implementation="msa",
            indexer_kv_dtype="fp8",
            fuse_qkv_index_projection=True,
            **(dict(sparse_disable_index_value=True) if m31 else {}),
        ),
        max_seq_len=16384 if m31 else 4096,
        max_batch_size=max(case.batch, 1),
        cuda_graph_config=(
            CudaGraphConfig(batch_sizes=[case.batch], enable_padding=False) if graph else None
        ),
        trust_remote_code=True,
        modeling_v2="require",
    )
    if not m31:
        kwargs["moe_config"] = MoeConfig(backend="TRTLLM")
    kwargs.update(case.deployment)
    kwargs.update(case.llm_args)
    return kwargs


def _generate(llm, prompts, steps: int) -> list[tuple[list[int], torch.Tensor]]:
    from tensorrt_llm.llmapi import SamplingParams

    # No temperature, top_k or top_p: greedy sampling.
    params = SamplingParams(max_tokens=steps, return_generation_logits=True)
    outs = llm.generate(list(prompts), params)
    result = []
    for out in outs:
        completion = out.outputs[0]
        logits = completion.generation_logits
        assert logits is not None, "the engine returned no generation logits"
        result.append((list(completion.token_ids), logits.float().cpu()))
    return result


def _same_input_steps(a: list[int], b: list[int]) -> int:
    """How many leading steps two generations ran on the same input tokens: through their first differing token."""
    n = 0
    for x, y in zip(a, b):
        n += 1
        if x != y:
            break
    return n


def _spread(a: tuple[list[int], torch.Tensor], b: tuple[list[int], torch.Tensor]) -> float:
    """The largest logit difference between two generations of one load, on the steps with the same inputs."""
    n = _same_input_steps(a[0], b[0])
    return float((a[1][:n] - b[1][:n]).abs().max()) if n else 0.0


def run_graph_step_test(case: GraphStepCase) -> None:
    """Load ``case``'s ModelCore eager and with decode CUDA graphs; the graph run must reproduce the eager run."""
    from utils.llm_data import llm_models_root

    from tensorrt_llm import LLM

    if available_ranks() < case.world:
        pytest.skip(f"{case.model_core} needs {case.world} ranks, {available_ranks()} available")
    model_dir = f"{llm_models_root()}/{case.checkpoint}"
    prompts = PROMPTS[: case.requests]
    # The model loads need the GPUs' memory: in a session that ran op tests first, this process's caching allocator
    # may still hold much of it (one VR200 run: 145 GiB of a 278 GiB GPU, and the M3.1 tp2 load ran out).
    gc.collect()
    torch.cuda.empty_cache()
    # One request at a time is a batch the graph load did not capture (it captures ``batch`` > 1 only), so it runs
    # eagerly in both loads: their difference is what the graph load changes without replaying a graph (its smaller
    # KV pool, its warmup), measured at one request.
    probe = case.batch > 1
    with LLM(model_dir, **_llm_kwargs(case, graph=False)) as llm:
        eager = _generate(llm, prompts, case.steps)
        eager_again = _generate(llm, prompts, case.steps)
        eager_single = [_generate(llm, [p], case.steps)[0] for p in prompts] if probe else []
    eager_reloaded = None
    if case.reload_eager:
        gc.collect()
        torch.cuda.empty_cache()
        with LLM(model_dir, **_llm_kwargs(case, graph=False)) as llm:
            eager_reloaded = _generate(llm, prompts, case.steps)
    gc.collect()
    torch.cuda.empty_cache()
    with LLM(model_dir, **_llm_kwargs(case, graph=True)) as llm:
        replayed = _generate(llm, prompts, case.steps)
        replayed_again = _generate(llm, prompts, case.steps)
        graph_load_single = [_generate(llm, [p], case.steps)[0] for p in prompts] if probe else []

    failures = []
    for i, prompt in enumerate(prompts):
        e_tokens, e_logits = eager[i]
        g_tokens, g_logits = replayed[i]
        spread = max(_spread(eager[i], eager_again[i]), _spread(replayed[i], replayed_again[i]))
        load_spread = _spread(eager[i], eager_reloaded[i]) if eager_reloaded else 0.0
        graph_load_spread = _spread(eager_single[i], graph_load_single[i]) if probe else 0.0
        n = _same_input_steps(e_tokens, g_tokens)
        ulp = (
            2.0**-8
            * 2.0 ** torch.floor(torch.log2(e_logits[:n].abs().max().clamp_min(1e-30))).item()
        )
        tol = max(2.0 * spread, 2.0 * load_spread, 2.0 * graph_load_spread, ulp)
        diffs = (g_logits[:n] - e_logits[:n]).abs().amax(dim=-1).tolist()
        top2 = e_logits[:n].topk(2, dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).tolist()
        worst = max(diffs) / tol if diffs else 0.0
        load_diffs = []
        if eager_reloaded:
            n_load = _same_input_steps(e_tokens, eager_reloaded[i][0])
            load_diffs = (
                (eager_reloaded[i][1][:n_load] - e_logits[:n_load]).abs().amax(dim=-1).tolist()
            )
        print(
            f"M3TOL {case.model_core} request {i}: same-input steps {n}/{case.steps} run_to_run_spread={spread:.3e} "
            f"eager_load_to_load_spread={load_spread:.3e} graph_load_eager_single_spread={graph_load_spread:.3e} "
            f"tol={tol:.3e} worst={worst:.3f} graph_vs_eager_per_step="
            + ",".join(f"{d:.2e}" for d in diffs)
            + " eager_load_to_load_per_step="
            + ",".join(f"{d:.2e}" for d in load_diffs)
            + " eager_top2_margin_per_step="
            + ",".join(f"{m:.2e}" for m in margins)
            + f" eager_tokens={e_tokens} graph_tokens={g_tokens}"
        )
        for k in range(n):
            if diffs[k] > tol:
                failures.append(
                    f"request {i} ({prompt!r}) step {k}: graph logits differ from eager by {diffs[k]:.3e} > "
                    f"{tol:.3e} (run-to-run {spread:.3e}, eager load-to-load {load_spread:.3e}, graph load without "
                    f"replay {graph_load_spread:.3e})"
                )
                break
            if g_tokens[k] != e_tokens[k] and margins[k] > 2.0 * tol:
                failures.append(
                    f"request {i} ({prompt!r}) step {k}: graph token {g_tokens[k]} != eager token {e_tokens[k]} "
                    f"with an eager top-two margin {margins[k]:.3e} > 2 * tol"
                )
                break
    assert not failures, "\n".join(failures)
