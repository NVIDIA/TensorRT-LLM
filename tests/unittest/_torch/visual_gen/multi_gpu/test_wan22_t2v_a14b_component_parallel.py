# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wan 2.2 A14B component tests on two GPUs.

Compare parallel execution with the single-GPU component on the same inputs.
Quantized variants use the single-GPU BF16 reference; CFG uses separately
computed branch outputs combined with the pipeline's guidance formula.
"""

import os
from types import SimpleNamespace

os.environ["TLLM_DISABLE_MPI"] = "1"

import pytest
import torch

# Reuse the single-GPU component helpers; spawned ranks inherit this import path.
__extra_import_path__ = [".."]

from test_wan22_t2v_a14b_component import (
    CHECKPOINT,
    DEVICE,
    EXPERT,
    LOSSLESS_REL_L2,
    QUANT_LOSS_BUDGET,
    SAGE_LOSS_BUDGET,
    SAGE_RECIPE,
    WAN22_DEFAULTS,
    WAN_TIMESTEP_SCALE,
    _assert_attention_backend,
    _assert_quantization_active,
    _assert_within,
    _block_weights,
    _capability,
    _dit_inputs,
    _quant_supported,
    _rel_l2,
    _run_trtllm,
    _trtllm_block,
)
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.visual_gen.args import AttentionConfig, ParallelConfig

from ._worker_pool import run_distributed

WORLD_SIZE = 2
GUIDANCE_SCALE = WAN22_DEFAULTS["guidance_scale"]
# Every topology splits the token sequence or the 40 heads in two. Ring and
# Attention2D merge partial attention with its log-sum-exp, which only FA4 returns.
TOPOLOGIES = {
    "ulysses": (ParallelConfig(ulysses_size=WORLD_SIZE), None),
    "async_ulysses": (ParallelConfig(ulysses_size=WORLD_SIZE, async_ulysses=True), None),
    "ring": (ParallelConfig(ring_size=WORLD_SIZE), "FA4"),
    "attn2d": (ParallelConfig(attn2d_size=(1, WORLD_SIZE)), "FA4"),
    "tp": (ParallelConfig(tp_size=WORLD_SIZE), None),
}
QUANT_TOPOLOGIES = ("ulysses", "tp")


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


@pytest.fixture(autouse=True)
def _require_gpus():
    if torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip(f"Needs {WORLD_SIZE} GPUs")


_SINGLE_GPU_CACHE: dict[tuple[str, str | None], dict[str, torch.Tensor]] = {}


def _spawn(worker, tmp_path, *args) -> dict:
    """Run worker(rank, world_size, result_path, *args) on WORLD_SIZE ranks; return rank 0's result."""
    result_path = str(tmp_path / "rank0_result.pt")
    run_distributed(
        WORLD_SIZE,
        worker,
        result_path,
        *args,
        dist_backend="nccl",
        preload=("tensorrt_llm",),
    )
    return torch.load(result_path, map_location="cpu", weights_only=True)


def _run_cases(model, cases) -> dict[str, torch.Tensor]:
    return {case["name"]: _run_trtllm(model, case).float().cpu() for case in cases}


def _parallel_worker(
    rank: int,
    world_size: int,
    result_path: str,
    cases: tuple[dict, ...],
    parallel: ParallelConfig,
    block_kwargs: dict,
) -> None:
    checkpoint = get_checkpoint(CHECKPOINT)
    model = _trtllm_block(
        checkpoint, EXPERT, _block_weights(checkpoint, EXPERT), parallel, **block_kwargs
    )
    if "quant_config" in block_kwargs:
        _assert_quantization_active(model, block_kwargs["quant_config"]["quant_algo"])
    attention = block_kwargs.get("attention_config")
    if attention is not None:
        _assert_attention_backend(model, attention.backend, attention.quant_attention_config)
    mapping = model.model_config.visual_gen_mapping
    outputs = _run_cases(model, cases)
    if rank == 0:
        torch.save(
            {
                "active": {
                    "seq": mapping.seq_size,
                    "tp": mapping.tp_size,
                    "async_ulysses": getattr(model.blocks[0].attn1.attn, "_async_side_stream", None)
                    is not None,
                },
                "outputs": outputs,
            },
            result_path,
        )


def _single_gpu(
    checkpoint: str, *, attention_config: AttentionConfig | None = None
) -> dict[str, torch.Tensor]:
    attn = attention_config
    cache_key = (checkpoint, attn.model_dump_json() if attn is not None else None)
    if cache_key in _SINGLE_GPU_CACHE:
        return _SINGLE_GPU_CACHE[cache_key]
    block_kwargs = {"attention_config": attn} if attn is not None else {}
    model = _trtllm_block(checkpoint, EXPERT, _block_weights(checkpoint, EXPERT), **block_kwargs)
    outputs = _run_cases(model, _dit_inputs())
    del model
    torch.cuda.empty_cache()
    _SINGLE_GPU_CACHE[cache_key] = outputs
    return outputs


def _run_parallel(tmp_path, parallel: ParallelConfig, **block_kwargs) -> dict:
    result = _spawn(_parallel_worker, tmp_path, _dit_inputs(), parallel, block_kwargs)
    assert result["active"] == {
        "seq": parallel.seq_parallel_size,
        "tp": parallel.tp_size,
        "async_ulysses": parallel.async_ulysses,
    }, f"{parallel} is not active: {result['active']}"
    return result["outputs"]


@pytest.mark.parametrize("topology", sorted(TOPOLOGIES))
def test_parallel_lossless(topology, tmp_path):
    """A parallel topology on two GPUs against the same block on one GPU."""
    parallel, backend = TOPOLOGIES[topology]
    if backend == "FA4" and _capability() < (10, 0):
        pytest.skip("FA4 attention needs SM100 or newer")
    kwargs = {"attention_config": AttentionConfig(backend=backend)} if backend else {}
    reference = _single_gpu(get_checkpoint(CHECKPOINT), **kwargs)
    outputs = _run_parallel(tmp_path, parallel, **kwargs)
    scores = {name: _rel_l2(out, reference[name]) for name, out in outputs.items()}
    _assert_within(scores, LOSSLESS_REL_L2, f"{EXPERT} {topology} x{WORLD_SIZE} vs 1 GPU")


QUANT_CASES = [
    (topology, quant) for topology in QUANT_TOPOLOGIES for quant in sorted(QUANT_LOSS_BUDGET)
] + [(topology, "SAGE") for topology in QUANT_TOPOLOGIES]


@pytest.mark.parametrize("topology,quant", QUANT_CASES)
def test_parallel_quantization_loss_budget(topology, quant, tmp_path):
    """Parallel x dynamic quantization / SageAttention against single-GPU BF16."""
    if quant == "SAGE":
        if _capability() != (10, 0):
            pytest.skip("The int8/FP8 1/16/1 SageAttention recipe is registered for SM100 only")
        reference = _single_gpu(
            get_checkpoint(CHECKPOINT),
            attention_config=AttentionConfig(backend="TRTLLM"),
        )
        kwargs = {
            "attention_config": AttentionConfig(
                backend="TRTLLM", quant_attention_config=SAGE_RECIPE
            )
        }
        budget = SAGE_LOSS_BUDGET
    else:
        if not _quant_supported(quant):
            pytest.skip(f"{quant} needs a newer GPU architecture")
        reference = _single_gpu(get_checkpoint(CHECKPOINT))
        kwargs = {"quant_config": {"quant_algo": quant}}
        budget = QUANT_LOSS_BUDGET[quant]
    outputs = _run_parallel(tmp_path, TOPOLOGIES[topology][0], **kwargs)
    scores = {name: _rel_l2(out, reference[name]) for name, out in outputs.items()}
    _assert_within(scores, budget, f"{EXPERT} {topology} x{WORLD_SIZE} {quant} vs 1 GPU BF16")


def _cfg_pairs(cases) -> dict[str, dict[str, dict]]:
    pairs = {}
    for case in cases:
        slot, branch = case["name"].rsplit("-", 1)
        pairs.setdefault(slot, {})[branch] = case
    return pairs


def _cfg_worker(rank: int, world_size: int, result_path: str, cases: tuple[dict, ...]) -> None:
    """Each rank runs one CFG branch through the pipeline's CFG-parallel step."""
    checkpoint = get_checkpoint(CHECKPOINT)
    model = _trtllm_block(
        checkpoint,
        EXPERT,
        _block_weights(checkpoint, EXPERT),
        ParallelConfig(cfg_size=WORLD_SIZE),
    )
    mapping = model.model_config.visual_gen_mapping
    pipeline = SimpleNamespace(
        pipeline_config=SimpleNamespace(visual_gen_mapping=mapping),
        rank=rank,
    )

    def forward_fn(latents, extra_latents, step_index, timestep, embeds, extra_tensors):
        with torch.inference_mode():
            return model(
                hidden_states=latents,
                timestep=timestep / WAN_TIMESTEP_SCALE,
                encoder_hidden_states=embeds,
            )

    outputs = {}
    for slot, pair in _cfg_pairs(cases).items():
        cfg = BasePipeline._setup_cfg_config(
            pipeline,
            GUIDANCE_SCALE,
            pair["cond"]["encoder_hidden_states"].to(DEVICE),
            pair["uncond"]["encoder_hidden_states"].to(DEVICE),
        )
        assert cfg["enabled"], "CFG parallel is not active"
        guided = BasePipeline._denoise_step_cfg_parallel(
            pipeline,
            pair["cond"]["hidden_states"].to(DEVICE),
            {},
            0,
            pair["cond"]["timestep"].to(DEVICE),
            cfg["local_embeds"],
            forward_fn,
            GUIDANCE_SCALE,
            0.0,
            cfg["seq_parallel_size"],
            cfg["local_extras"],
        )[0]
        outputs[slot] = guided.float().cpu()
    if rank == 0:
        torch.save({"cfg_size": mapping.cfg_size, "outputs": outputs}, result_path)


def test_cfg_parallel_lossless(tmp_path):
    """CFG parallel: one branch per GPU, gathered and guided.

    The reference applies uncond + scale * (cond - uncond) to the single-GPU
    outputs of the two branches. The pipeline's non-parallel CFG step batches
    both branches into one forward instead; that changes GEMM shapes, and
    guidance amplifies the resulting BF16 rounding difference.
    """
    single = _single_gpu(get_checkpoint(CHECKPOINT))
    reference = {}
    for slot in _cfg_pairs(_dit_inputs()):
        cond, uncond = single[f"{slot}-cond"], single[f"{slot}-uncond"]
        reference[slot] = uncond + GUIDANCE_SCALE * (cond - uncond)
    result = _spawn(_cfg_worker, tmp_path, _dit_inputs())
    assert result["cfg_size"] == WORLD_SIZE
    scores = {slot: _rel_l2(out, reference[slot]) for slot, out in result["outputs"].items()}
    _assert_within(scores, LOSSLESS_REL_L2, f"{EXPERT} CFG parallel vs 1 GPU")
