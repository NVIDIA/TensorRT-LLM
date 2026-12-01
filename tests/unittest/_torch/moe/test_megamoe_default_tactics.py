# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash MegaMoE on four GPUs: under a quantized combine the per-tile publish and bulk FC2 store
defaults match the previous default; under the BF16 combine every combine-dedup token-back mode matches the plain
combine up to the summation order."""

import os
import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import (
    RenormalizeMoeRoutingMethod,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


# (live tokens on rank 0, expected rung) of the quantized-combine check: the per-tile publish tactic
# and the bulk FC2 store from 2048 tokens per rank.
_COMBINE_RUNG_TOKENS = ((1000, 1024), (1664, 2048))


def _run_quantized_combine() -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    os.environ["MEGAMOE_COMBINE_FORMAT"] = "16e2m1xbf16"
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    max_rung = max(rung for _, rung in _COMBINE_RUNG_TOKENS)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=_NUM_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=max_rung,
        moe_max_num_tokens=max_rung,
    )
    with torch.device(f"cuda:{rank}"), torch.inference_mode():
        torch.manual_seed(1701)
        quantizer = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        )
        weights = quantizer.create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        with create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
            model_config=model_config,
            reduce_results=False,
            activation=SwigluActivation(clamp=10.0),
        ) as moe:
            assert moe.backend.combine_format == "16e2m1xbf16"
            moe.load_weights([weights])
            moe.post_load_weights()
            del weights
            for tokens, rung in _COMBINE_RUNG_TOKENS:
                assert rung in moe.backend._maxt_buckets, moe.backend._maxt_buckets
                torch.manual_seed(1702 + rank)
                x = torch.randn((tokens, _HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
                logits = torch.randn((tokens, _NUM_EXPERTS), dtype=torch.bfloat16)
                counts = [tokens] * world_size

                def run(tactic):
                    with pytest.MonkeyPatch.context() as patch:
                        patch.setattr(
                            op,
                            "_default_megamoe_tactic_for_key",
                            lambda key, *, num_tokens: tactic,
                        )
                        patch.setattr(op, "_megamoe_default_tactic_candidates", lambda t: (t,))
                        return moe(x, logits, all_rank_num_tokens=counts).clone()

                # The previous default publishes FC2 completions in batches of 4 tiles.
                reference = run(op._MEGAMOE_NONBULK_STANDALONE_TACTIC)
                assert torch.isfinite(reference).all()
                for tactic in (
                    op._MEGAMOE_QUANTIZED_COMBINE_TACTIC,
                    op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC,
                ):
                    torch.testing.assert_close(run(tactic), reference, rtol=0, atol=0)
                default = moe(x, logits, all_rank_num_tokens=counts).clone()
                torch.testing.assert_close(default, reference, rtol=0, atol=0)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="MegaMoE CuteDSL on SM100/SM103")
def test_megamoe_quantized_combine_tactics_bitwise() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_quantized_combine()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_quantized_combine) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


# Phase-interleaved cluster-4 tactics: the plain combine, then combine dedup on each combine-warp token-back mode.
_DEDUP_PLAIN_TACTIC = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", 3),
    "atomic_counter",
    "epi_warps",
    True,
    1,
    1,
    (1, 4),
    "expert",
    False,
    1,
)
_DEDUP_TACTICS = {
    name: (*_DEDUP_PLAIN_TACTIC[:5], mode, True, 1, flag_batch, epi, "expert", True, 1)
    for name, mode, flag_batch, epi in (
        ("reuse", "reuse_dispatch_warps", 1, (1, 4)),
        ("standalone", "standalone_warps", 4, (1, 2)),
        ("hybrid", "hybrid_warps", 2, (1, 1)),
    )
}
# Per-rank rows: the full 2048 rung, then a short, an idle and an almost idle rank.
_DEDUP_COUNTS = ([1664] * 4, [2048, 700, 0, 33])
_DEDUP_REPLAYS = 3


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    """Fail on every rank together, so no rank is left waiting in the next layer's collectives."""
    problems = mpi_allgather(problem)
    assert not any(problems), problems


def _dedup_mismatch(name: str, counts: list, out: torch.Tensor, ref: torch.Tensor) -> Optional[str]:
    """Dedup sums each destination rank's top-k rows before the combine: the same terms in another
    order, so bf16 rounding differences only. An idle rank's outputs are empty."""
    if out.shape != ref.shape:
        return f"{name} {counts}: shape {tuple(out.shape)} vs {tuple(ref.shape)}"
    if out.numel() == 0:
        return None
    ref, out = ref.float(), out.float()
    rel_rms = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    atol = float(ref.abs().max().clamp(min=1e-6)) * 2e-2
    if rel_rms >= 1e-2 or not torch.allclose(out, ref, rtol=2e-2, atol=atol):
        return f"{name} {counts}: rel-RMS {rel_rms}, max |diff| {(out - ref).abs().max().item()}"
    return None


def _run_combine_dedup() -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    # The BF16 combine (an MPI-launched run shares its process with the quantized-combine check).
    os.environ.pop("MEGAMOE_COMBINE_FORMAT", None)
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    max_rows = max(max(counts) for counts in _DEDUP_COUNTS)
    # DeepSeek-V4.1 applies the top-k weights at FC1, which combine dedup requires.
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=_INTERMEDIATE_SIZE,
            num_experts=_NUM_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=quant_config,
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=max_rows,
        moe_max_num_tokens=max_rows,
    )
    with torch.device(f"cuda:{rank}"), torch.inference_mode():
        torch.manual_seed(1701)
        weights = NVFP4QuantizeUtil(
            num_experts=_NUM_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTERMEDIATE_SIZE,
            hidden_size=_HIDDEN_SIZE,
            quant_config=quant_config,
        ).create_weights(x_sf_global=torch.tensor(448.0 * 6.0))
        torch.manual_seed(1702 + rank)
        calls = []
        for counts in _DEDUP_COUNTS:
            x = torch.randn((counts[rank], _HIDDEN_SIZE), dtype=torch.bfloat16) * 0.2
            logits = torch.randn((counts[rank], _NUM_EXPERTS), dtype=torch.bfloat16)
            calls.append((x, logits, counts))

        def run_all(tactic, graph_replays=False):
            """Every call on a layer that only ever runs ``tactic``, sized for it too.

            The layers share the symmetric workspace, which no eager call may touch after a graph
            capture, so only the last layer replays its calls in a CUDA graph.
            """
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    op, "_default_megamoe_tactic_for_key", lambda key, *, num_tokens: tactic
                )
                # A rejected tactic must fail here, not fall back to another one.
                patch.setattr(op, "_megamoe_default_tactic_candidates", lambda t: (t,))
                # The workspace query keeps each key's offered list: size this layer for ``tactic``.
                op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
                with create_moe(
                    routing_method=RenormalizeMoeRoutingMethod(top_k=_TOP_K),
                    model_config=model_config,
                    reduce_results=False,
                    activation=SwigluActivation(clamp=10.0),
                ) as moe:
                    assert moe.backend.combine_format == "bf16"
                    assert moe.backend.apply_topk_in_fc1
                    moe.load_weights([weights])
                    moe.post_load_weights()
                    outputs = []
                    for x, logits, counts in calls:
                        out = moe(x, logits, all_rank_num_tokens=counts).clone()
                        again = moe(x, logits, all_rank_num_tokens=counts).clone()
                        same = torch.equal(again, out)
                        _assert_on_all_ranks(None if same else f"{counts}: no bitwise repeat")
                        outputs.append(out)
                    if not graph_replays:
                        op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
                        return outputs
                    # Replays of a graph that alternates the shapes, as consecutive layers do.
                    graph = torch.cuda.CUDAGraph()
                    slots = [torch.empty_like(out) for out in outputs]
                    with torch.cuda.graph(graph):
                        for slot, (x, logits, counts) in zip(slots, calls):
                            slot.copy_(moe(x, logits, all_rank_num_tokens=counts))
                    for _ in range(_DEDUP_REPLAYS):
                        for slot in slots:
                            slot.fill_(float("nan"))
                        graph.replay()
                        torch.cuda.synchronize()
                        same = all(torch.equal(slot, out) for slot, out in zip(slots, outputs))
                        _assert_on_all_ranks(None if same else "graph replay differs")
                    del graph
                op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
            return outputs

        plain = run_all(_DEDUP_PLAIN_TACTIC)
        finite = all(torch.isfinite(out).all() for out in plain)
        _assert_on_all_ranks(None if finite else "plain: non-finite output")
        last = list(_DEDUP_TACTICS)[-1]
        for name, tactic in _DEDUP_TACTICS.items():
            outputs = run_all(tactic, name == last)
            problems = [
                _dedup_mismatch(name, counts, out, ref)
                for (_, _, counts), out, ref in zip(calls, outputs, plain)
            ]
            _assert_on_all_ranks("; ".join(p for p in problems if p) or None)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="MegaMoE CuteDSL on SM100/SM103")
def test_megamoe_blackwell_combine_dedup_matches_plain() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_combine_dedup()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with MPIPoolExecutor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_combine_dedup) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)
