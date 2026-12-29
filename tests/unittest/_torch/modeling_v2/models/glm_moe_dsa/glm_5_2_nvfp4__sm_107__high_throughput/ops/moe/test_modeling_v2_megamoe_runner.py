# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM's SM107 MegaMoE kernel binding, checkpoint operands and four-rank MoE execution."""

import os
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import tensorrt_llm  # noqa: F401
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import MegaMoeProblem

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
MV2_TESTS = str(Path(__file__).resolve().parents[5])
TARGET = "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The high-throughput GLM target requires SM107",
)


@pytest.mark.parametrize("bucket", [32, 64, 128, 192])
def test_runner_builds_its_phase_interleave_genphase_kernel(bucket: int) -> None:
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe_op

    if not megamoe_op.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip(str(megamoe_op.MEGAMOE_OP_UNAVAILABLE_REASON))
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.ops.moe import (  # noqa: E501
        megamoe_runner as glm_runner,
    )

    problem = MegaMoeProblem(
        local_rank=0,
        world_size=4,
        top_k=8,
        local_experts=64,
        hidden=6144,
        intermediate=2048,
        apply_topk_in_fc1=True,
    )
    # CuTe queries driver occupancy before this standalone binding sees any CUDA operands.
    torch.empty(1, device="cuda")
    reduce = megamoe_op._sm107_use_in_kernel_fc2_reduce(bucket, True)
    bound = glm_runner.bind_glm_kernel(problem, bucket, reduce)
    runner = glm_runner.get_rubin_runner(
        **glm_runner._runner_args(problem, bucket, reduce), defer_topk_reduce=False
    )
    tactic = runner._default_tactic(bucket)
    assert tactic == megamoe_op._unpack_tactic(glm_runner._GLM_GENPHASE_TACTICS[bucket])
    kernel = runner._build_kernel_once(tactic)
    assert kernel.schedule_mode == "phase_interleave"
    assert bound.properties.shared_workspace_bytes == kernel.get_workspace_sizes()[1]
    assert bound.properties.supports_direct_inputs
    assert bound.in_kernel_fc2_reduce == (bucket == 32)
    if bucket == 32:
        assert bound.deferred_offset is None
    else:
        assert bound.deferred_offset == kernel.pre_reduced_activation_plane()[0]
    # The shared gen-phase table runs the decode scheduler, which GLM's kernel lacks.
    shared_tactic = megamoe_op._unpack_tactic(megamoe_op._SM107_GENPHASE_TACTICS[bucket])
    with pytest.raises(ValueError, match="no decode scheduler"):
        runner._build_kernel_once(shared_tactic)
    with pytest.raises(ValueError, match="does not support combine_dedup"):
        runner._build_kernel_once(megamoe_op._with_combine_dedup(tactic))


def _checkpoint(hidden: int, intermediate: int, experts: int):
    """All output rows use only column zero. Distinguish gate from up, and ranks from each other."""
    data = {}
    for proj, rows, width, scale in (
        ("gate_proj", intermediate, hidden, 2.25),
        ("up_proj", intermediate, hidden, 1.0),
        ("down_proj", hidden, intermediate, 1.0),
    ):
        weight = torch.zeros(rows, width // 2, dtype=torch.uint8)
        weight[:, 0] = 0x02  # e2m1: low nibble 1.0, high nibble 0.0
        sf = torch.full((rows, width // 16), scale).to(torch.float8_e4m3fn)
        for index in range(experts):
            prefix = f"mlp.experts.{index}.{proj}"
            down = proj == "down_proj"
            data[f"{prefix}.weight"] = weight
            data[f"{prefix}.weight_scale"] = sf
            data[f"{prefix}.weight_scale_2"] = torch.tensor(
                2.0 ** (index // (experts // 4)) if down else 1.0
            )
            data[f"{prefix}.input_scale"] = torch.tensor(0.5 if down and index % 2 else 1.0)
    loader = import_module(f"{TARGET}._weight_loader")
    return loader._expert_weights("mlp.experts", data)


def test_glm_experts_bind_local_scales_and_read_only_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch import mmap_utils
    from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
        build_megamoe_cutedsl_nvfp4_launch_layout,
    )
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    routed = import_module(f"{TARGET}._experts")
    config = _config(2, 4)
    config.skip_create_weights_in_init = True
    routing = routed.Glm52Routing(
        layer_idx=3, num_experts=8, top_k=2, n_group=1, topk_group=1, routed_scaling_factor=2.5
    )
    with MetaInitMode():
        experts = routed.Glm52MegaMoENvfp4Experts(
            config, routing, hidden_size=128, intermediate_size=64
        )
    assert experts.mega_fc1_weight.is_meta
    experts.to_empty(device="cuda")
    data = _checkpoint(128, 64, 8)
    # Give each local projection distinct bytes and storage. Remote projections stay shared.
    local = (4, 5)
    rng = torch.Generator().manual_seed(17)
    projections = set()
    for expert in local:
        for proj in ("w1", "w3", "w2"):
            key = f"{expert}.{proj}.weight"
            data[key] = torch.randint(256, data[key].shape, generator=rng, dtype=torch.uint8)
            projections.add(data[key].data_ptr())

    # The global activation multiplier also depends on experts owned by other ranks.
    data["0.w1.input_scale"] = data["0.w3.input_scale"] = torch.tensor(4.0)
    for expert in range(8):
        data[f"{expert}.w1.pre_quant_scale"] = torch.tensor([1.0, 3.0]).repeat(64)
        data[f"{expert}.w3.pre_quant_scale"] = torch.tensor([2.0, 1.0]).repeat(64)
    with pytest.raises(ValueError, match=r"0\.w1\.pre_quant_scale must have shape"):
        experts.load_weights([{k: v for k, v in data.items() if k != "0.w1.pre_quant_scale"}])
    with pytest.raises(ValueError, match=r"1\.w3\.pre_quant_scale must match 0\.w3"):
        experts.load_weights([{**data, "1.w3.pre_quant_scale": torch.ones(128)}])

    advised = set()

    def record_pageout(tensor: torch.Tensor, mode: str) -> None:
        assert mode == "pageout"
        advised.add(tensor.data_ptr())

    monkeypatch.setenv("TLLM_PAGEOUT_HOST_WEIGHTS", "1")
    monkeypatch.setattr("tensorrt_llm._utils.is_device_integrated", lambda: False)
    monkeypatch.setattr(mmap_utils, "advise_tensor_pageout", record_pageout)
    with (
        patch.object(experts, "_problem", replace(experts._problem, local_experts=1)),
        pytest.raises(ValueError, match="layout fingerprint mismatch"),
    ):
        experts.load_weights([data])
    assert not advised
    experts.load_weights([data])
    assert advised == projections
    packed = experts.weight_view
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(128, 64, len(local))
    assert packed.layout is not None and packed.layout.fingerprint() == layout.fingerprint()
    torch.testing.assert_close(experts.fc31_input_scale.cpu(), torch.tensor(0.25))
    expected = torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16).repeat(1, 64)
    assert experts.fc31_act_scale is not None
    torch.testing.assert_close(experts.fc31_act_scale.cpu(), expected)

    def stack(suffix: str) -> torch.Tensor:
        return torch.stack([data[f"{e}.{suffix}"].view(torch.uint8) for e in local])

    fc1, sf1, _ = layout.apply_fc1(
        torch.cat((stack("w3.weight"), stack("w1.weight")), dim=1),
        torch.cat((stack("w3.weight_scale"), stack("w1.weight_scale")), dim=1).view(
            torch.float8_e4m3fn
        ),
    )
    fc2, sf2, _ = layout.apply_fc2(
        stack("w2.weight"), stack("w2.weight_scale").view(torch.float8_e4m3fn)
    )
    assert torch.equal(packed.fc1_weight.cpu(), fc1)
    assert torch.equal(packed.fc2_weight.cpu(), fc2)
    assert sf1 is not None and torch.equal(packed.fc1_weight_sf.cpu(), sf1)
    assert sf2 is not None and torch.equal(packed.fc2_weight_sf.cpu(), sf2)

    # Bind real parameters without starting an EP rendezvous in this single-rank test.
    with patch.object(routed, "SymmWorkspace") as workspace:
        experts.post_load_weights()
        view = experts.weight_view
        resident = torch.nn.Parameter(torch.zeros_like(view.fc2_weight), requires_grad=False)
        experts.mega_fc2_weight = resident
        experts.cache_derived_state()
        workspace.assert_called_once()
    assert view.fc1_weight is experts.mega_fc1_weight
    torch.testing.assert_close(view.fc31_alpha.cpu(), torch.tensor([4.0, 4.0]))
    torch.testing.assert_close(view.fc2_alpha.cpu(), torch.tensor([4.0, 2.0]))
    torch.testing.assert_close(view.fc1_norm_const.cpu(), torch.tensor([1.0, 2.0]))
    assert experts.weight_view.fc2_weight is resident
    assert experts.weight_view.layout is not None
    assert experts.weight_view.layout.fingerprint() == layout.fingerprint()
    assert not torch.count_nonzero(resident)
    with pytest.raises(NotImplementedError, match="full initial weight loading"):
        experts.pre_reload_weights()
    with pytest.raises(TypeError, match="4.w1.weight"):
        experts.load_weights([{**data, "4.w1.weight": data["4.w1.weight"].float()}])
    with pytest.raises(ValueError, match="4.w2.input_scale"):
        experts.load_weights([{k: v for k, v in data.items() if k != "4.w2.input_scale"}])
    experts.mega_fc2_weight = torch.nn.Parameter(resident[:1], requires_grad=False)
    with pytest.raises(ValueError, match="fc2_weight shape"):
        experts.cache_derived_state()


def _config(rank: int, world: int):
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    return ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["GlmMoeDsaForCausalLM"],
            n_group=1,
            topk_group=1,
            routed_scaling_factor=2.5,
            num_hidden_layers=78,
            hidden_size=6144,
            moe_intermediate_size=2048,
            torch_dtype=torch.bfloat16,
        ),
        mapping=Mapping(
            world_size=world,
            rank=rank,
            tp_size=world,
            moe_ep_size=world,
            moe_tp_size=1,
            enable_attention_dp=True,
        ),
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        moe_backend="MEGAMOE_CUTEDSL",
        max_num_tokens=512,
        moe_max_num_tokens=256,
    )


def _layer(config, layer_idx):
    from tensorrt_llm._torch.utils import AuxStreamType

    model = import_module(f"{TARGET}._model")
    return model.Glm52MoE(
        num_experts=256,
        top_k=8,
        hidden_size=6144,
        intermediate_size=config.pretrained_config.moe_intermediate_size,
        shared_expert_intermediate_size=2048,
        layer_idx=layer_idx,
        dtype=torch.bfloat16,
        model_config=config,
        aux_stream_dict={AuxStreamType.MoeShared: torch.cuda.Stream()},
    )


def test_draft_uses_its_own_expert_format_and_backend():
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    config = _config(0, 4)
    config.skip_create_weights_in_init = True
    config.spec_config = MTPDecodingConfig(max_draft_len=5)
    config.quant_config = QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION)
    nvfp4 = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    routed = import_module(f"{TARGET}._experts")
    # A single GPU can exercise layer construction without starting a four-rank rendezvous.
    with MetaInitMode():
        for prefix in ("model.layers.78", "mtp.layers.0"):
            config.quant_config_dict = {f"{prefix}.mlp.experts": nvfp4}
            assert isinstance(_layer(config, 78).experts, routed.Glm52MegaMoENvfp4Experts)

        projection = "mtp.layers.0.mlp.experts.0.gate_proj"
        for algo in (QuantAlgo.NVFP4_AWQ, QuantAlgo.NVFP4_ARC):
            config.quant_config_dict = {projection: QuantConfig(quant_algo=algo, group_size=16)}
            assert isinstance(_layer(config, 78).experts, routed.Glm52MegaMoENvfp4Experts)

        config.quant_config_dict = {"model.layers.3.mlp.experts": nvfp4}
        trunk = _layer(config, 3)
        assert isinstance(trunk.experts, routed.Glm52MegaMoENvfp4Experts)
        assert trunk.experts.workspace is None
        params = dict(trunk.named_parameters(prefix="mlp"))
        assert params["mlp.experts.mega_fc1_weight"] is trunk.experts.mega_fc1_weight
        assert isinstance(_layer(config, 78).experts, routed.Glm52CutlassBf16Experts)
        config.quant_config_dict["model.layers.78.mlp.experts"] = QuantConfig(
            quant_algo=QuantAlgo.NO_QUANT
        )
        assert isinstance(_layer(config, 78).experts, routed.Glm52CutlassBf16Experts)
        config.quant_config = QuantConfig(
            quant_algo=QuantAlgo.NVFP4, exclude_modules=["model.layers.78.mlp.experts"]
        )
        config.quant_config_dict = {"mtp.layers.0.mlp.experts": nvfp4}
        draft = _layer(config, 78)
        assert isinstance(draft.experts, routed.Glm52CutlassBf16Experts)
        assert draft.experts.comm is None
        params = dict(draft.named_parameters(prefix="mlp"))
        assert params["mlp.experts.w3_w1_weight"] is draft.experts.w3_w1_weight
        assert draft.experts.w3_w1_weight.is_meta
        assert draft.experts.w3_w1_weight.shape == (64, 4096, 6144)
        assert draft.experts.w2_weight.shape == (64, 6144, 2048)
        assert config.moe_backend == "MEGAMOE_CUTEDSL"
        assert config.quant_config.quant_algo == QuantAlgo.NVFP4
        assert isinstance(_layer(config, 3).experts, routed.Glm52MegaMoENvfp4Experts)


def _run_glm_rank(world: int):
    from tensorrt_llm._utils import mpi_rank

    # MPI workers do not inherit pytest's extra import paths.
    with patch.object(sys, "path", [MV2_TESTS, *sys.path]):
        from _validating import validating

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    routed = import_module(f"{TARGET}._experts")
    op = routed.megamoe_cutedsl_nvfp4
    config = _config(rank, world)
    with torch.device(f"cuda:{rank}"):
        layer = _layer(config, 3)
    layer.experts.load_weights([_checkpoint(6144, 2048, 256)])
    layer.experts.post_load_weights()
    # Positive inputs make this a known shared contribution on the normal overlap stream.
    layer.shared_experts = torch.nn.ReLU()
    picks = [0, 64, 128, 192, 1, 65, 129, 193]
    with torch.no_grad():
        layer.gate.weight.zero_()
        bias = layer.gate.e_score_correction_bias
        bias.zero_()
        bias[picks] = torch.arange(8, 0, -1, device="cuda", dtype=bias.dtype)

    def expert(slot):
        # The nonzero subproblem is one input column, a repeated 16-element
        # quantization block, and a single output repeated across hidden.
        up = torch.ones(16, 1, device="cuda")
        down = torch.zeros(1, 16, device="cuda")
        down[0, 0] = 2.0 ** (slot // 64)
        # The chosen FC1 results give exact BF16 partial sums even when the
        # 32-row kernel reduces in arbitrary order.
        return up * 2.25, up, down, 2.0 if slot % 2 else 1.0

    trace = []

    def observe(**kwargs):
        trace.append((kwargs["bucket"].kernel.capacity, kwargs.get("fused_stage") is not None))
        return op(**kwargs)

    # Compare after all collective launches so a mismatch cannot strand a peer.
    results = []

    class FenceRecorder(torch.nn.Module):
        def forward(self, tensor: torch.Tensor) -> None:
            trace.append("fence")

    layer.experts.dummy_all_reduce = FenceRecorder()
    cases = [(tuple(c.spec["counts"]), True) for c in op.CELLS]
    cases.extend(
        [
            ((32, 0, 7, 31), True),
            ((64, 0, 32, 32), True),
            ((128, 0, 65, 19), True),
            # MTP needs a reduced tensor even for the same deferred-capable bucket.
            ((128, 0, 65, 19), False),
            ((263, 0, 1, 7), True),
        ]
    )
    with (
        torch.inference_mode(),
        validating(op, routed.glm_route_quant_nvfp4, routed.noaux_tc_op),
        patch.object(routed, "megamoe_cutedsl_nvfp4", observe),
    ):
        for sizes, allow_deferred in cases:
            n = sizes[rank]
            # Exercise a partial-rank padded launch using the same 64-row bucket
            # as the first direct launch, but with pre-scaled, separately routed rows.
            padded = max(sizes) == 64
            if padded:
                layer.experts.fc31_act_scale = torch.nn.Parameter(
                    torch.full((1, 6144), 2.0, device="cuda", dtype=torch.bfloat16),
                    requires_grad=False,
                )
            # Long and short chunks share the same output buffer. Give them distinct values.
            x = torch.full(
                (max(sizes) if padded else n, 6144), 6.0, device="cuda", dtype=torch.bfloat16
            )
            x[::5].fill_(3.0)
            # At 3 and 6 the gate/up swap disappears in FC2 quantization.
            # At 1.5 it changes the quantized activation from 1.5 to 1.3125.
            x[1::5].fill_(1.5)
            if padded:
                x.mul_(0.5)
            trace.clear()
            out = layer(x, all_rank_num_tokens=list(sizes), defer_topk_reduce=allow_deferred)
            deferred = isinstance(out, tuple)
            actual = out[0].clone() if deferred else out.clone()
            results.append((sizes, x, actual, allow_deferred, deferred, list(trace), padded))
            if padded:
                layer.experts.fc31_act_scale = None
    torch.cuda.synchronize()
    for sizes, x, actual, allow_deferred, deferred, events, padded in results:
        n = sizes[rank]
        largest = max(sizes)
        assert deferred == (allow_deferred and 0 < n == len(x) and 32 < largest <= 192)
        if largest > 256:
            chunks = [(192, (n + 1) // 2), (192, n // 2)]
        else:
            chunks = [(next(b for b in (32, 64, 128, 192, 256) if b >= largest), n)]
        expected = []
        for cap, local in chunks:
            expected.extend(["fence", (cap, local > 0 and cap <= 192 and not padded), "fence"])
        assert events == expected, (sizes, rank, events)
        ref = op.reference(
            x[:n, :1] * (2 if padded else 1),
            torch.tensor(picks, device="cuda").expand(n, -1),
            torch.full((n, 8), 2.5 / 8, device="cuda"),
            expert,
            apply_topk_in_fc1=True,
            deferred=deferred,
        ).bfloat16()
        if not deferred:
            shared = x[:, :1].clone()
            shared[:n].add_(ref)
            ref = shared
        torch.testing.assert_close(actual, ref.expand(*ref.shape[:-1], 6144), rtol=0, atol=0)
    return rank


def _can_export_mnnvl_handle() -> bool:
    """NVLink peer access alone does not guarantee a usable fabric handle."""
    import torch
    from cuda.bindings import driver as cuda

    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    if not MnnvlMemory.supports_mnnvl():
        return False
    device = torch.cuda.current_device()
    prop = MnnvlMemory.get_allocation_prop(device)
    kind = prop.requestedHandleTypes
    if kind != cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC:
        return True
    # Test a single allocation with the same properties as the transport.
    # A GPU may advertise fabric support even when IMEX is unavailable.
    size = MnnvlMemory.get_allocation_granularity(device)
    result, handle = cuda.cuMemCreate(size, prop, 0)
    if result == cuda.CUresult.CUDA_SUCCESS:
        try:
            result, _ = cuda.cuMemExportToShareableHandle(handle, kind, 0)
        finally:
            released = cuda.cuMemRelease(handle)[0]
            if released != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemRelease failed with {released!r}")
    if result in (
        cuda.CUresult.CUDA_ERROR_INVALID_VALUE,
        cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED,
        cuda.CUresult.CUDA_ERROR_NOT_PERMITTED,
    ):
        return False
    if result != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"FABRIC allocation or export failed with {result!r}")
    return True


def _all_ranks_have_mnnvl() -> bool:
    import torch

    from tensorrt_llm._utils import mpi_allgather

    # Report any local probe exception to every peer before any worker leaves the collective.
    try:
        local = torch.ops.trtllm.is_oss_cutlass_moe() and _can_export_mnnvl_handle()
    except Exception as exc:
        status = (False, repr(exc))
    else:
        status = (local, None)
    results = mpi_allgather(status)
    for rank, (_, error) in enumerate(results):
        if error is not None:
            raise RuntimeError(f"MNNVL probe failed on rank {rank}: {error}")
    return all(available for available, _ in results)


def _check_mnnvl_probe_failure(rank: int) -> None:
    """A failed allocation on one rank must override another rank's fallback."""
    from types import SimpleNamespace

    import torch
    from cuda.bindings import driver as cuda

    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    prop = SimpleNamespace(
        requestedHandleTypes=cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    )
    with (
        patch.object(torch.ops.trtllm, "is_oss_cutlass_moe", return_value=True),
        patch.object(MnnvlMemory, "supports_mnnvl", return_value=rank == 1),
        patch.object(MnnvlMemory, "get_allocation_prop", return_value=prop),
        patch.object(MnnvlMemory, "get_allocation_granularity", return_value=1),
        patch.object(
            cuda, "cuMemCreate", return_value=(cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY, None)
        ),
        pytest.raises(RuntimeError, match="rank 1.*FABRIC allocation"),
    ):
        _all_ranks_have_mnnvl()


def _run_glm_mtp_rank(world: int):
    """Give every source two picks per peer, even when a peer sends no real rows."""
    # Import in the worker so cloudpickle does not serialize torch.ops.
    import torch

    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    with patch.object(sys, "path", [MV2_TESTS, *sys.path]):
        from _validating import validating

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    routed = import_module(f"{TARGET}._experts")
    config = _config(rank, world)
    config.spec_config = MTPDecodingConfig(max_draft_len=5)
    config.quant_config.exclude_modules = ["model.layers.78*"]
    config.use_low_precision_moe_combine = True
    config.skip_create_weights_in_init = True
    config.moe_max_num_tokens = 258
    # Keep the production gate and communication widths. Only one intermediate column is live.
    config.pretrained_config.moe_intermediate_size = 128
    _check_mnnvl_probe_failure(rank)
    alltoall = _all_ranks_have_mnnvl()
    method = "NVLINK_ONE_SIDED" if alltoall else "ALLGATHER"
    with torch.device(f"cuda:{rank}"), patch.dict(os.environ, TRTLLM_FORCE_COMM_METHOD=method):
        layer = _layer(config, 78)
        layer.experts.create_weights()
        comm = layer.experts.comm
        layer.experts.cache_derived_state()
    op = routed.cutlass_bf16_moe
    launches = []

    def observe(x, *args, **kwargs):
        launches.append((len(x), kwargs["tuner_num_tokens"], kwargs["out"] is not None))
        return op(x, *args, **kwargs)

    results = []
    try:
        layer.shared_experts = torch.nn.ReLU()
        with (
            torch.inference_mode(),
            validating(op, routed.noaux_tc_op),
            patch.object(routed, "cutlass_bf16_moe", observe),
        ):
            layer.gate.weight.zero_()
            bias = layer.gate.e_score_correction_bias.zero_()
            bias[[0, 64, 128, 192, 1, 65, 129, 193]] = 1
            up, gate = layer.experts.w3_w1_weight.zero_().chunk(2, dim=1)
            up[:, 0, 0] = 1
            gate[:, 0, 0] = 32
            layer.experts.w2_weight.zero_()[:, :, 0] = 2.0 ** (rank - 8)
            for counts, allow_deferred in (([3, 2, 4, 1], True), ([129, 0, 1, 7], False)):
                # Only 64 rows per rank fit: two chunks would need 4 * 65 = 260 rows.
                n = counts[rank]
                rows = n + 1 if rank == 3 else n
                x = torch.full((rows, 6144), 2.0**rank, device="cuda", dtype=torch.bfloat16)
                x[::2].mul_(2)
                out = layer(x, all_rank_num_tokens=counts, defer_topk_reduce=allow_deferred)
                results.append((x, n, out.clone()))
        torch.cuda.synchronize()
        assert layer.experts.comm is comm
    finally:
        layer.experts.destroy()
    # The largest rank sends 43 rows in each of three chunks. Empty peers send one dummy.
    sizes = [(4, 10), (43, 48), (43, 47), (43, 47)]
    assert launches == [
        (largest * world, total, True) if alltoall else (total, None, False)
        for largest, total in sizes
    ]
    for x, n, actual in results:
        # SiLU(32*x) rounds to 32*x. Each of the eight picks has score 2.5/8.
        expected = x[:, :1].clone()
        scale = 32 * (2.5 / 8) * 2 * sum(2.0 ** (peer - 8) for peer in range(world))
        expected[:n].add_(x[:n, :1].square() * scale)
        torch.testing.assert_close(actual, expected.expand_as(x), rtol=0, atol=0)
    return rank


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs with SM107 peer access")
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
@pytest.mark.parametrize("run_rank", [_run_glm_rank, _run_glm_mtp_rank], ids=["nvfp4", "bf16-mtp"])
def test_glm_moe_across_ranks(mpi_pool_executor, run_rank):
    import pickle

    import cloudpickle
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
    assert sorted(mpi_pool_executor.map(run_rank, [4] * 4)) == list(range(4))
