# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM 5.2 SM107 direct launches and generation bucket staging."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from _torch.moe.megamoe_staging_test_utils import preparation_backend
from _torch.moe.megamoe_ugpu_test_utils import _backend, env

__all__ = ["env", "preparation_backend"]

pytestmark = pytest.mark.cpu_only

_GLM_SM107 = (
    "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput"
)


def _glm_sm107_moe(*names):
    """The GLM-5.2 SM107 MoE modules, or a skip where the op or the target is absent."""
    from tensorrt_llm._torch.modeling_v2._native import NoTarget
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as shared

    if not shared.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip("the MegaMoE CuteDSL op is not available")
    try:
        return [importlib.import_module(f"{_GLM_SM107}.ops.moe.{name}") for name in names]
    except NoTarget as error:
        pytest.skip(f"this installation does not carry the GLM-5.2 SM107 target: {error}")


@pytest.fixture(autouse=True)
def disable_rubin_priming(monkeypatch):
    (moe,) = _glm_sm107_moe("megamoe")
    monkeypatch.setattr(moe, "_MEGAMOE_PRIME_LADDER", False)


def test_rubin_keeps_bf16_combine(env, monkeypatch):
    (moe,) = _glm_sm107_moe("megamoe")
    for fmt in (None, "16e2m1xbf16", "32e4m3xe8m0"):
        if fmt:
            monkeypatch.setenv("MEGAMOE_COMBINE_FORMAT", fmt)
        target = _backend(moe.RubinMegaMoE, use_low_precision_moe_combine=True)
        assert target.combine_format == "bf16"


def test_rubin_direct_launch_spends_the_quantize_input_preparation(preparation_backend):
    """Regression: a GLM-5.2 SM107 direct launch kept the output dtype and the staged-rows record
    of quantize_input, so a later launch into a bucket without a staging raised at its check."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    (megamoe,) = _glm_sm107_moe("megamoe")
    backend = preparation_backend
    backend.__class__ = megamoe.RubinMegaMoE
    backend._pending_direct_stage = backend._deferred_topk_tokens = None
    backend._launch_defer, backend._maxt_buckets = False, (4, 8, 16)
    backend.set_adaptive_launch_tokens(None)  # a forward that set neither the hint nor a dtype
    cpu = torch.device("cpu")
    backend._acquire_buffers(
        top_k=2, hidden=64, device=cpu, output_dtype=torch.bfloat16, launch_max_T=16
    )
    x, ids, weights = torch.zeros(3, 64).bfloat16(), torch.zeros(3, 2).int(), torch.ones(3, 2)

    def launch(quantized, sf):
        context = MoERunContext(ids, weights, quantized, sf, output_dtype=torch.bfloat16)
        backend.run_moe(context)

    for _ in range(2):  # direct decodes, in RubinFusedCommScheduler's order
        rows = torch.zeros(8, 32, dtype=torch.uint8), torch.zeros(8, 4, dtype=torch.uint8)
        stage = megamoe.DirectStage(8, 3, ids, weights, *rows)
        quantized = backend.quantize_input_into(x, stage)
        backend.set_adaptive_launch_tokens(8)
        launch(*quantized)
    backend.set_adaptive_launch_tokens(4, output_dtype=torch.bfloat16)  # a bucket never launched
    launch(*backend.quantize_input(x))


def test_rubin_glm_buckets_read_the_kernel_properties_by_name(monkeypatch):
    """Regression: GLM-5.2 SM107 multi-rank init failed unpacking the kernel-properties record."""
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as shared
    from tensorrt_llm._torch.utils import ActivationType

    runner, megamoe = _glm_sm107_moe("megamoe_runner", "megamoe")

    class GenerationPhaseRunner:
        def __init__(self, local_rank, output_dtype, **kwargs):
            self.max_tokens_per_rank = kwargs["max_tokens_per_rank"]

        def unique_id(self):
            return "generation-phase"

        def _default_tactic(self, num_tokens):
            return None

        def _resolve_kernel_descriptor(self, tactic, allow_fallback):
            return SimpleNamespace(get_workspace_sizes=lambda: (0, 2048)), None

    generic = shared.MegaMoeKernelProperties(4096, False, True)
    monkeypatch.setattr(
        shared, "query_megamoe_kernel_properties", lambda **kw: generic, raising=False
    )
    monkeypatch.setattr(runner, "RubinMegaMoERunner", GenerationPhaseRunner)
    providers = []
    monkeypatch.setattr(
        shared,
        "get_megamoe_symm_provider",
        lambda **kw: providers.append(kw["shared_workspace_bytes"]) or object(),
        raising=False,
    )
    ladder = (32, 64, 128, 192, 256, 1024, 4096)
    backend = SimpleNamespace(
        _ep_pg=object(),
        routing_method=SimpleNamespace(experts_per_token=8),
        _maxt_buckets=ladder,
        _profiling_scratch_provider_ref=None,
        _launch_buffers={},
        ep_size=16,
        ep_rank=0,
        compute_slot_count=16,
        hidden_size=6144,
        intermediate_size_per_partition=2048,
        expand_intermediate_size_per_partition=4096,
        apply_topk_in_fc1=True,
        act_clamp=None,
        activation_type=ActivationType.Swiglu,
        act_alpha=None,
        act_beta=None,
        _use_in_kernel_fc2_reduce=lambda max_T: False,
        combine_format="bf16",
        _genphase_direct_input_buckets=set(),
        _padding_drop_buckets=set(),
        dtype=torch.bfloat16,
        _symm_providers={},
        tactic_autotune=False,
    )
    megamoe.RubinMegaMoE._alloc_symm_provider(backend)
    generation_phase = set(runner.GEN_TOKEN_BUCKETS) & set(ladder)
    assert backend._genphase_direct_input_buckets == generation_phase
    assert backend._padding_drop_buckets == set(ladder) - generation_phase
    assert providers == [2048 if bucket in generation_phase else 4096 for bucket in ladder]
    for bucket in (64, 256):
        properties = runner.query_rubin_kernel_properties(max_tokens_per_rank=bucket)
        assert isinstance(properties, shared.MegaMoeKernelProperties)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("bucket", [32, 64, 128, 192])
def test_rubin_generation_buckets_issue_before_launch_before_the_kernel(
    preparation_backend, monkeypatch, bucket, direct
):
    """Regression: GLM-5.2 SM107's generation-bucket launches dropped MoERunContext.before_launch,
    so under online EPLB the kernel could run alongside the statistic allreduce and hang."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext

    runner, megamoe = _glm_sm107_moe("megamoe_runner", "megamoe")
    assert bucket in runner.GEN_TOKEN_BUCKETS
    backend = preparation_backend
    backend.__class__ = megamoe.RubinMegaMoE
    del backend._launch_megamoe_kernel  # the generation-bucket launch, down to the runner
    backend._pending_direct_stage = backend._deferred_topk_tokens = None
    backend._launch_defer = False
    backend._maxt_buckets, backend.max_num_tokens = (32, 64, 128, 192), 192
    backend._symm_providers = {b: SimpleNamespace(cute_views=None) for b in backend._maxt_buckets}
    backend._use_in_kernel_fc2_reduce = lambda max_T: False
    backend._cute_weight_cache = None
    # compute_slot_count and expand_intermediate_size_per_partition derive from these.
    for name, value in dict(
        expert_size_per_partition=4,
        intermediate_size_per_partition=32,
        intermediate_size_expand_ratio=2,
        apply_topk_in_fc1=True,
        act_clamp=None,
        combine_format="bf16",
    ).items():
        setattr(backend, name, value)
    weights = SimpleNamespace(
        **{name: torch.zeros(1, dtype=torch.uint8) for name in ("fc1_weight", "fc2_weight")},
        **{name: torch.zeros(1, dtype=torch.uint8) for name in ("fc1_weight_sf", "fc2_weight_sf")},
        fc31_alpha=None,
        fc2_alpha=None,
        fc1_norm_const=None,
    )
    backend._build_weight_view = lambda: weights
    trace = []
    monkeypatch.setattr(megamoe, "get_rubin_runner", lambda **kw: object())
    monkeypatch.setattr(megamoe, "run_rubin_megamoe", lambda *a, **kw: trace.append("launch"))
    rows = 3
    x = torch.zeros(rows, 64).bfloat16()
    ids, weights_in = torch.zeros(rows, 2).int(), torch.ones(rows, 2)
    if direct:  # RubinFusedCommScheduler's order: quantize into the stage, then the bucket hint
        backend.set_adaptive_launch_tokens(None)
        activation = torch.zeros(bucket, 32, dtype=torch.uint8)
        stage = megamoe.DirectStage(
            bucket, rows, ids, weights_in, activation, torch.zeros(bucket, 4, dtype=torch.uint8)
        )
        quantized, sf = backend.quantize_input_into(x, stage)
        backend.set_adaptive_launch_tokens(bucket)
    else:
        backend.set_adaptive_launch_tokens(bucket, output_dtype=torch.bfloat16)
        quantized, sf = backend.quantize_input(x)
    context = MoERunContext(
        ids,
        weights_in,
        quantized,
        sf,
        output_dtype=torch.bfloat16,
        before_launch=lambda: trace.append("wait"),
    )
    backend.run_moe(context)
    assert trace == ["wait", "launch"]
