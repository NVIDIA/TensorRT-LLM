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

"""Four-rank MegaMoE CuTe DSL quantized combine and padding tests."""

from __future__ import annotations

import pickle
import sys
import traceback
from unittest.mock import patch

import cloudpickle
import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_mega_moe.test_megamoe_live_rows_helpers import (
    _DSV4_SHAPE,
    _FUSED_SHARED,
    _REAL_REQUESTS,
    _ROWS_PER_RANK,
    _ROWS_PER_REQUEST,
    _SHAPE,
    _WORLD,
    _forward_kernels,
    _live_row_word_and_count,
    _megamoe_layer,
    _published_counts,
    requires_blackwell,
)
from _torch.moe.quantize_utils import NVFP4QuantizeUtil
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.fused_moe import (
    RenormalizeMoeRoutingMethod,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._utils import mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_WORLD_SIZE = 4
_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304

if torch.cuda.device_count() >= _WORLD:
    from _torch.moe.test_moe_module import moe_multi_gpu_executor  # noqa: F401

if torch.cuda.device_count() >= _WORLD_SIZE:
    from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor

if torch.cuda.device_count() >= min(_WORLD_SIZE, _WORLD):
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


# (live tokens on rank 0, expected rung) of the quantized-combine check: the per-tile publish tactic
# and the bulk FC2 store from 2048 tokens per rank.
_COMBINE_RUNG_TOKENS = ((1000, 1024), (1664, 2048))


def _run_quantized_combine() -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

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
        use_low_precision_moe_combine=True,
        max_num_tokens=max_rung,
        moe_max_num_tokens=max_rung,
    )
    with (
        torch.device(f"cuda:{rank}"),
        torch.inference_mode(),
        pytest.MonkeyPatch.context() as env,
    ):
        env.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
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
@requires_blackwell
def test_megamoe_quantized_combine_tactics_bitwise() -> None:
    if mpi_world_size() == _WORLD_SIZE:
        _run_quantized_combine()
        return
    if mpi_world_size() > 1:
        pytest.skip(f"Requires MPI world size {_WORLD_SIZE} or a single process")
    with create_mpi_pool_executor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        results = [executor.submit(_run_quantized_combine) for _ in range(_WORLD_SIZE)]
        assert all(result.result() is None for result in results)


# Padding rows and published expert counts


# The top-k reduce has one store path per combine wire format; each must zero the dropped rows.
_COMBINE_FORMATS = ("bf16", "32e4m3xe8m0", "16e2m1xbf16")
_ROUTINGS = ("renormalize", "dsv4")
_CASES = [(f, r) for f in _COMBINE_FORMATS for r in _ROUTINGS] + [
    ("bf16", _FUSED_SHARED),
    ("16e2m1xbf16", _FUSED_SHARED),
]


def _drop_worker(real_requests_by_rank: tuple, combine_format: str, routing: str) -> None:
    try:
        _drop_worker_impl(real_requests_by_rank, combine_format, routing)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        patch.stopall()  # the pool's workers serve the module's other cases


def _shared_expert_reference(x: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Evaluate the unclamped shared SwiGLU from the original FP8 blocks before MegaMoE packing."""

    def dequantize(projection: str) -> torch.Tensor:
        weight = weights[f"0.{projection}.weight"]
        scale = weights[f"0.{projection}.weight_scale"]
        return weight.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)

    gate = x.float() @ dequantize("w1").t()
    up = x.float() @ dequantize("w3").t()
    return (torch.nn.functional.silu(gate) * up) @ dequantize("w2").t()


def _drop_worker_impl(real_requests_by_rank: tuple, combine_format: str, routing: str) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl
    from tensorrt_llm._torch.utils import model_extra_attrs

    rows = _ROWS_PER_RANK
    shared = routing == _FUSED_SHARED
    dsv4 = routing == "dsv4" or shared
    num_experts = (_DSV4_SHAPE if dsv4 else _SHAPE)[0]
    check_fp4_shared = shared and combine_format == "16e2m1xbf16"
    shared_weights: dict[str, torch.Tensor] = {}
    with _megamoe_layer(
        combine_format, routing, shared_weights=shared_weights if check_fp4_shared else None
    ) as (
        fused_moe,
        x,
        router_logits,
        routing_method,
        rank,
    ):
        word = live_rows.LiveRowWord()
        attrs = {live_rows.LIVE_ROW_WORD_ATTR: word}
        # The DeepSeek-V4 case must take the fused route+quant path, under the word.
        fused_words = []
        fused = mega_moe_cute_dsl.dsv4_route_nvfp4_quant

        def spy(*args, **kwargs):
            fused_words.append(kwargs.get("live_row_word"))
            return fused(*args, **kwargs)

        patcher = patch.object(mega_moe_cute_dsl, "dsv4_route_nvfp4_quant", spy)
        patcher.start()

        shared_stores = []

        def forward(value: int, *, bulk: bool = False) -> tuple:
            word.write(value)
            with (
                torch.inference_mode(),
                model_extra_attrs(attrs),
                _forward_kernels(op.Sm100MegaMoENvfp4Runner) as kernels,
                pytest.MonkeyPatch.context() as env,
            ):
                if bulk:
                    env.setattr(
                        op,
                        "_default_megamoe_tactic_for_key",
                        lambda key, *, num_tokens: op._MEGAMOE_NVFP4_COMBINE_BULK_TACTIC,
                    )
                    env.setattr(op, "_megamoe_default_tactic_candidates", lambda t: (t,))
                output = fused_moe.forward(
                    x, router_logits, all_rank_num_tokens=[rows] * _WORLD
                ).clone()
            torch.cuda.synchronize()
            if check_fp4_shared:
                shared_stores.append((kernels[0].fuse_shared, kernels[0].epilogue.fc2_use_tma))
            return output, _published_counts(fused_moe, rank, rows, kernels)

        real = real_requests_by_rank[rank]
        value, live = _live_row_word_and_count(real)
        assert live == real * _ROWS_PER_REQUEST

        out_all, counts_all = forward(live_rows.ALL_ROWS)
        out_again, _ = forward(live_rows.ALL_ROWS)
        out_drop, counts_drop = forward(value)

        if check_fp4_shared:
            # Switching the routed FC2 store must preserve the local shared term.
            out_bulk, _ = forward(live_rows.ALL_ROWS, bulk=True)
            with torch.inference_mode():
                fused_moe.backend.shared_fc2_weight.zero_()
            routed_only, _ = forward(live_rows.ALL_ROWS)
            # All ranks must finish the collective forwards before any output assertion.
            assert shared_stores[0] == (True, False) and shared_stores[-2] == (True, True)
            assert torch.equal(out_bulk, out_all)
            assert torch.isfinite(routed_only).all() and not torch.equal(routed_only, out_all)
            ref = _shared_expert_reference(x, shared_weights)
            expected = routed_only.float() + ref
            # Isolate the shared term. Its two MXFP8 activation quantizations introduce rounding.
            assert ref.norm() > 0
            rel_rms = (out_all.float() - expected).norm() / ref.norm()
            assert rel_rms < 0.1, f"shared expert relative RMS error: {rel_rms}"

        assert torch.equal(out_all, out_again), "two all-rows forwards differ"
        with torch.inference_mode():
            routes, _ = routing_method.apply(router_logits)
        routes = routes.long().cpu()
        histogram_all = torch.bincount(routes.flatten(), minlength=num_experts).to(torch.int32)
        histogram_live = torch.bincount(routes[:live].flatten(), minlength=num_experts).to(
            torch.int32
        )
        assert torch.equal(counts_all, histogram_all)
        assert torch.equal(counts_drop, histogram_live)
        assert torch.equal(out_drop[:live], out_all[:live])
        # The fused shared expert reads the same word: the dropped rows get no output of any expert.
        assert not out_drop[live:].any()
        if dsv4:
            assert fused_words and all(w is not None for w in fused_words), fused_words
        else:
            assert not fused_words


@requires_blackwell
@pytest.mark.skipif(torch.cuda.device_count() < _WORLD, reason=f"needs {_WORLD} GPUs")
@pytest.mark.threadleak(enabled=False)  # the pool's manager thread persists by design
@pytest.mark.parametrize("combine_format,routing", _CASES)
def test_megamoe_cutedsl_drops_padding_rows(
    moe_multi_gpu_executor, combine_format: str, routing: str
) -> None:
    results = list(
        moe_multi_gpu_executor.map(
            _drop_worker,
            [_REAL_REQUESTS] * _WORLD,
            [combine_format] * _WORLD,
            [routing] * _WORLD,
        )
    )
    assert results == [None] * _WORLD
