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
"""CPU contracts for the MegaMoE ladder prime's fused route+quant warm-up.

The kernel compiles per variant, and which variant a launch takes depends on its bucket, its token
count and its router. The prime must compile every variant a serving launch can take. Compiles are
recorded instead of run, so the launches below execute only the host side of the route+quant entry.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.moe.moe_test_utils import MoeBackendType

from tensorrt_llm._torch.custom_ops import router_logit_partials as router_partials
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
from tensorrt_llm.mapping import Mapping

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires the CuTe DSL"),
]

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as backend_module
    from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import RouteCounters
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_quant

# DeepSeek-V4.1-Flash routing: 384 experts, top-6, hidden 5120.
NUM_EXPERTS, TOP_K, HIDDEN, SCALING = 384, 6, 5120, 1.5


@pytest.fixture
def compiles(monkeypatch: pytest.MonkeyPatch) -> list:
    """The arguments of every route+quant compile; the compiled kernel does nothing."""
    calls = []

    def _compile(*args, **kwargs):
        calls.append((args, tuple(sorted(kwargs.items()))))
        return lambda *launch_args: None

    monkeypatch.setattr(dsv4_route_quant, "_compile", _compile)
    return calls


def _token_counts(max_tokens: int) -> list:
    """Token counts at and around every edge where the compiled variant can change."""
    edges = {
        1,
        router_partials.SMALL_M_MIN_ROWS,
        router_partials.MIN_ROWS,
        256,
        768,
        router_partials.MAX_ROWS,
        dsv4_route_quant.CTA_SCORING_MAX_TOKENS,
        max_tokens,
    }
    return sorted({n + d for n in edges for d in (-1, 0, 1) if 1 <= n + d <= max_tokens})


def _logits(num_tokens: int, router_rows: int = 0):
    """FP32 logits, or a ``router_rows``-row router's partials sliced to ``num_tokens`` rows."""
    splits = max(
        router_partials.row_splits(router_rows, NUM_EXPERTS, HIDDEN, small_m)
        for small_m in (False, True)
    )
    if not splits:
        return torch.zeros(num_tokens, NUM_EXPERTS)
    parts = torch.zeros(splits, router_rows, NUM_EXPERTS)
    return router_partials.RouterLogitPartials(parts)[:num_tokens]


def _router_inputs(max_tokens: int):
    """(tokens, logits) for FP32 logits at every edge count, and for partials of every router size
    that hands them over, whole and sliced to fewer rows: a forward's chunks slice one router, which
    can have more rows than a launch has tokens."""
    counts = _token_counts(max_tokens)
    for num_tokens in counts:
        yield num_tokens, _logits(num_tokens)
    for router_rows in _token_counts(router_partials.MAX_ROWS):
        for num_tokens in counts:
            if num_tokens <= router_rows:
                yield num_tokens, _logits(num_tokens, router_rows)


def _counters(counted):
    """Warmup-placement counters as every launch of a counted layer passes them (None: the placement
    does not count the layer; "masked": with ``min_pos``'s row mask)."""
    if counted is None:
        return None
    return RouteCounters(
        torch.zeros(NUM_EXPERTS, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        torch.full((1,), -1, dtype=torch.int32),
        torch.ones(64, dtype=torch.int8) if counted == "masked" else None,
        0,
    )


@pytest.mark.parametrize("counted", [None, "unmasked", "masked"])
@pytest.mark.parametrize("staged", [False, True, "drop_rows"])
@pytest.mark.parametrize("max_tokens", [1024, 4096])
def test_warm_compiles_exactly_the_variants_launches_take(
    compiles, staged, max_tokens, counted
) -> None:
    dsv4_route_quant.warm_dsv4_route_nvfp4_quant(
        NUM_EXPERTS,
        TOP_K,
        SCALING,
        HIDDEN,
        torch.float32,
        max_tokens,
        staged_index_dtype=torch.int32 if staged else None,
        logit_partials=True,
        count=counted is not None,
        count_mask=counted == "masked",
        drop_rows=staged == "drop_rows",
    )
    warmed = set(compiles)
    compiles.clear()
    bias = torch.zeros(NUM_EXPERTS)
    for num_tokens, logits in _router_inputs(max_tokens):
        bucket = None
        if staged:
            bucket = (
                torch.zeros(max_tokens, TOP_K, dtype=torch.int32),
                torch.zeros(max_tokens, TOP_K),
                torch.zeros(max_tokens, HIDDEN // 2, dtype=torch.uint8),
                torch.zeros(max_tokens, HIDDEN // 16, dtype=torch.uint8),
            )
        dsv4_route_quant.dsv4_route_nvfp4_quant(
            logits,
            bias,
            torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16),
            torch.ones(1),
            TOP_K,
            SCALING,
            torch.float32,
            staged=bucket,
            counters=_counters(counted),
            live_row_word=(
                torch.full((1,), num_tokens, dtype=torch.int32) if staged == "drop_rows" else None
            ),
        )
    assert set(compiles) == warmed


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> "MegaMoECuteDsl":
    """A Rubin EP4 backend with DeepSeek-V4 routing, which fuses route+quant; no weights."""
    monkeypatch.delenv("MEGAMOE_UGPU_LAYOUT", raising=False)
    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
    monkeypatch.delenv("MEGAMOE_TACTIC_AUTOTUNE", raising=False)
    monkeypatch.setattr(backend_module, "get_sm_version", lambda: 107)
    # Launches outside tuning; the CPU stage has no device to build the real tuner's cache on.
    monkeypatch.setattr(
        backend_module,
        "AutoTuner",
        SimpleNamespace(get=lambda: SimpleNamespace(is_tuning_mode=False)),
    )
    model_config = ModelConfig(
        mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
        moe_backend=MoeBackendType.MEGAMOE_CUTEDSL.value,
        skip_create_weights_in_init=True,
    )
    bias = torch.zeros(NUM_EXPERTS)
    moe = MegaMoECuteDsl(
        routing_method=DeepSeekV4MoeRoutingMethod(
            top_k=TOP_K,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=SCALING,
            callable_e_score_correction_bias=lambda: bias,
            callable_tid2eid=lambda: None,
            is_hashed=False,
        ),
        num_experts=NUM_EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size=2304,
        dtype=torch.bfloat16,
        model_config=model_config,
        init_load_balancer=False,
    )
    assert moe._route_quant_fuses()
    moe.ep_size = 4
    # Under attention DP a launch knows the cross-rank bucket and can stage into it.
    moe.use_dp = True
    moe.fc31_input_scale = torch.ones(1)
    # Generation-phase buckets take direct inputs and route unstaged; the prefill bucket stages.
    moe._maxt_buckets = [32, 64, 1024, 4096]
    moe._genphase_direct_input_buckets = {32, 64, 1024}
    moe._bucket_properties_resolved = True
    monkeypatch.setattr(
        moe,
        "_acquire_buffers",
        lambda **kw: SimpleNamespace(
            topk_idx_local=torch.zeros(kw["launch_max_T"], TOP_K, dtype=torch.int32),
            topk_weights=torch.zeros(kw["launch_max_T"], TOP_K),
            activation=torch.zeros(kw["launch_max_T"], HIDDEN // 2, dtype=torch.uint8),
            activation_sf=torch.zeros(kw["launch_max_T"], HIDDEN // 16, dtype=torch.uint8),
        ),
    )
    return moe


def _launch_every_bucket(backend, route_counters=None) -> None:
    """Every launch the scheduler can hand this layer: every bucket, token count and router. The
    scheduler names each launch's output dtype and, under attention DP at EP > 1, its bucket;
    without a bucket (a single rank drops the token counts; attention TP) a launch stages into the
    full bucket. The opt-in's tuning launches route unstaged."""
    hints = list(backend._maxt_buckets) if backend.use_dp and backend.ep_size > 1 else [None]
    for tuning in [False, True] if backend.tactic_autotune else [False]:
        backend._autotune_profiling = lambda tuning=tuning: tuning
        try:
            for hint in hints:
                for num_tokens, logits in _router_inputs(hint or max(backend._maxt_buckets)):
                    backend.set_adaptive_launch_tokens(hint, output_dtype=torch.bfloat16)
                    fused = backend.try_fused_route_quant(
                        torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16),
                        logits,
                        route_counters=route_counters,
                    )
                    assert fused is not None
        finally:
            del backend._autotune_profiling


@pytest.mark.parametrize("counted", [None, "unmasked", "masked"])
@pytest.mark.parametrize(
    "layout", ["dep", "dep_remapped", "dep_padding_drop", "tep", "ep1", "dep_autotune"]
)
def test_prime_compiles_exactly_the_kernels_every_launch_takes(
    backend, compiles, monkeypatch, counted, layout
) -> None:
    """A rank's launch takes the variant of its bucket kind, token count and router, and a layer the
    warmup placement counts passes its counters to every launch; without attention DP at EP > 1 no
    launch knows the cross-rank bucket, so every launch stages into the full bucket, and the
    opt-in's tuning launches route unstaged at any bucket. A bucket whose kernel drops masked
    routes also passes the live-row word. The prime compiles exactly what the launches take."""
    counters = _counters(counted)
    if layout == "dep_remapped":
        backend._slot_of_expert = torch.arange(NUM_EXPERTS, dtype=torch.int32)
    if layout == "dep_padding_drop":
        backend._padding_drop_buckets = {4096}
        # The engine's word lives on the device; the CPU stage has none.
        word = torch.full((1,), 2**31 - 1, dtype=torch.int32)
        monkeypatch.setattr(backend_module.live_rows, "current_word", lambda device: word)
    backend.use_dp = layout != "tep"
    backend.ep_size = 1 if layout == "ep1" else 4
    backend.tactic_autotune = layout == "dep_autotune"
    backend._warmup_placement = SimpleNamespace(route_counters=lambda index, row_offset: counters)
    backend._warmup_placement_index = None if counted is None else 3
    assert backend._prime_route_quant() > 0
    warmed = set(compiles)
    compiles.clear()
    _launch_every_bucket(backend, counters)
    assert set(compiles) == warmed


@pytest.mark.parametrize("masks", [False, True])
def test_a_single_rank_asks_its_kernels_before_the_prime(backend, compiles, monkeypatch, masks):
    """A single rank stages every launch into its full bucket. Whether that bucket reads direct
    inputs or drops padding rows comes from its kernels, which a single rank otherwise learns only
    at its first staging, after the warm-up: the prime asks them first, once."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op_module

    backend.ep_size = 1
    backend._genphase_direct_input_buckets = set()
    backend._padding_drop_buckets = set()
    backend._bucket_properties_resolved = False
    queried = []

    def query(**kwargs):
        queried.append(kwargs["max_tokens_per_rank"])
        return op_module.MegaMoeKernelProperties(0, kwargs["max_tokens_per_rank"] <= 1024, masks)

    monkeypatch.setattr(op_module, "query_megamoe_kernel_properties", query, raising=False)
    # The engine's word lives on the device; the CPU stage has none.
    word = torch.full((1,), 2**31 - 1, dtype=torch.int32)
    monkeypatch.setattr(backend_module.live_rows, "current_word", lambda device: word)
    assert backend._prime_route_quant() > 0
    assert queried == backend._maxt_buckets
    assert backend._genphase_direct_input_buckets == {32, 64, 1024}
    assert backend._padding_drop_buckets == (set(backend._maxt_buckets) if masks else set())
    warmed = set(compiles)
    backend._prime_route_quant()
    assert queried == backend._maxt_buckets
    compiles.clear()
    _launch_every_bucket(backend)
    assert set(compiles) == warmed
    assert any(dict(kwargs).get("drop_rows") for _, kwargs in warmed) == masks


@pytest.mark.parametrize(
    "routes_separately", ["dynamic_balancer", "replica_plan", "disabled", "router_weight_on_input"]
)
def test_prime_compiles_nothing_the_scheduler_does_not_fuse(
    backend, compiles, routes_separately
) -> None:
    """The prime asks the scheduler's question (``fused_route_quant_admits``, no replica plan)."""
    if routes_separately == "dynamic_balancer":
        backend.layer_load_balancer = SimpleNamespace(
            is_dynamic_routing=lambda: True, produces_replica_plan=False
        )
    elif routes_separately == "replica_plan":
        backend.layer_load_balancer = SimpleNamespace(
            is_dynamic_routing=lambda: False, produces_replica_plan=True
        )
    elif routes_separately == "disabled":
        backend.fused_route_quant_enabled = False
    else:
        backend.apply_router_weight_on_input = True
    assert backend._prime_route_quant() == 0
    assert not compiles


def test_the_decoder_prewarm_hook_primes_the_route_quant_kernels(backend, compiles) -> None:
    """The decoder warmup calls the hook whether or not the autotuner warmup primes the ladder."""
    assert backend.prewarm_decode_kernels(8192, verify_batches=False) > 0
    warmed = set(compiles)
    compiles.clear()
    _launch_every_bucket(backend)
    assert set(compiles) == warmed


@pytest.mark.parametrize("max_router_rows", [32, 640])
def test_warm_compiles_only_the_routers_an_engine_can_hold(compiles, max_router_rows) -> None:
    """A forward's router has at most the engine's max_num_tokens rows: no larger router's logit
    partials are compiled for."""
    dsv4_route_quant.warm_dsv4_route_nvfp4_quant(
        NUM_EXPERTS,
        TOP_K,
        SCALING,
        HIDDEN,
        torch.float32,
        4096,
        logit_partials=True,
        max_router_rows=max_router_rows,
    )
    warmed = set(compiles)
    compiles.clear()
    bias = torch.zeros(NUM_EXPERTS)
    counts = _token_counts(4096)
    launches = [(num_tokens, _logits(num_tokens)) for num_tokens in counts]
    for router_rows in _token_counts(min(max_router_rows, router_partials.MAX_ROWS)):
        launches += [(n, _logits(n, router_rows)) for n in counts if n <= router_rows]
    for num_tokens, logits in launches:
        dsv4_route_quant.dsv4_route_nvfp4_quant(
            logits,
            bias,
            torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16),
            torch.ones(1),
            TOP_K,
            SCALING,
            torch.float32,
        )
    assert set(compiles) == warmed


@pytest.mark.parametrize("hooked", [False, True])
def test_the_ladder_prime_warms_route_quant_only_without_the_hook(
    backend, monkeypatch, hooked
) -> None:
    """A harness that launches the layer directly never calls the decoder's prewarm hook, so the
    ladder prime warms the route+quant kernels unless the hook already did."""
    prime = Mock(return_value=0)
    monkeypatch.setattr(backend, "_prime_route_quant", prime)
    monkeypatch.setattr(backend, "_prime_ladder_buckets", Mock())
    primed_ladders = set()
    backend._route_quant_primed = hooked
    backend._prime_ladder(
        live_T=64,
        primed_ladders=primed_ladders,
        weight_view=None,
        top_k=TOP_K,
        hidden=HIDDEN,
        device=torch.device("cpu"),
        output_dtype=torch.bfloat16,
    )
    assert len(primed_ladders) == 1
    assert prime.call_count == (0 if hooked else 1)
