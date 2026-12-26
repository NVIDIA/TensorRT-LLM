# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts at the boundary between a target's loader and the CuTe DSL MegaMoE collective."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.megamoe_cutedsl_nvfp4 import megamoe_cutedsl_nvfp4
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    build_megamoe_cutedsl_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeKernel,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
    MegaMoEUgpuWeightLayout,
    megamoe_nvfp4_storage_entries,
    pack_megamoe_nvfp4_weights,
    run_cutedsl_megamoe_nvfp4,
    validate_megamoe_nvfp4_packed_layout,
)
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.cpu_only
HIDDEN, INTERMEDIATE, EXPERTS = 256, 128, 2
_PACKED_PLANES = ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf")
_SCALARS = ("fc31_alpha", "fc2_alpha", "fc1_norm_const")


def _raw_planes(
    hidden: int, intermediate: int, experts: int = EXPERTS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(0)

    def plane(*shape: int) -> torch.Tensor:
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)

    return (
        plane(experts, 2 * intermediate, hidden // 2),
        plane(experts, 2 * intermediate, hidden // 16),
        plane(experts, hidden, intermediate // 2),
        plane(experts, hidden, intermediate // 16),
    )


@pytest.fixture(scope="module")
def packed() -> dict[str, torch.Tensor]:
    fc1, fc1_sf, fc2, fc2_sf = pack_megamoe_nvfp4_weights(
        *_raw_planes(HIDDEN, INTERMEDIATE),
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        expand_intermediate=2 * INTERMEDIATE,
        num_slots=EXPERTS,
    )
    return dict(
        mega_fc1_weight=fc1,
        mega_fc1_weight_sf=fc1_sf,
        mega_fc2_weight=fc2,
        mega_fc2_weight_sf=fc2_sf,
        fc31_alpha=torch.ones(EXPERTS, dtype=torch.float32),
        fc2_alpha=torch.ones(EXPERTS, dtype=torch.float32),
        fc1_norm_const=torch.ones(EXPERTS, dtype=torch.float32),
    )


@pytest.mark.parametrize("experts", [0, EXPERTS])
def test_packed_meta_matches_packer_with_padded_scales(experts: int) -> None:
    # FC1 and FC2 have different row counts and both scale grids need 128x4 padding.
    hidden, intermediate = 80, 48
    entries = megamoe_nvfp4_storage_entries(hidden, intermediate, experts)
    storage = {name: (shape, dtype) for name, shape, dtype in entries}
    for name in _SCALARS:
        assert storage[name] == ((experts,), torch.float32)
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(hidden, intermediate, experts)
    planes = pack_megamoe_nvfp4_weights(
        *_raw_planes(hidden, intermediate, experts),
        hidden=hidden,
        intermediate=intermediate,
        expand_intermediate=2 * intermediate,
        num_slots=experts,
    )
    for name, meta, actual in zip(_PACKED_PLANES, layout.packed_meta(), planes, strict=True):
        assert storage[name] == (actual.shape, actual.dtype)
        assert meta.is_meta
        assert meta.shape == actual.shape and meta.dtype == actual.dtype
        assert meta.stride() == actual.stride()


def test_storage_rejects_negative_expert_count() -> None:
    with pytest.raises(ValueError, match="nonnegative local expert count"):
        tuple(megamoe_nvfp4_storage_entries(HIDDEN, INTERMEDIATE, -1))


def test_packed_layout_rejects_invalid_storage_with_correct_shape(
    packed: dict[str, torch.Tensor],
) -> None:
    meta = build_megamoe_cutedsl_nvfp4_launch_layout(HIDDEN, INTERMEDIATE, EXPERTS).packed_meta()
    fc2 = packed["mega_fc2_weight"]
    offset = torch.empty(fc2.numel() + 1, dtype=fc2.dtype)[1:]
    for invalid, reason in (
        (offset.view_as(fc2), "alignment"),
        (fc2.view(torch.int8), "dtype"),
        (fc2[..., :1].expand_as(fc2), "strides"),
        (fc2.to("meta"), "device"),
    ):
        view = MegaMoECuteDslWeightView.from_planes({**packed, "mega_fc2_weight": invalid})
        with pytest.raises(ValueError, match=f"fc2_weight .*{reason}"):
            validate_megamoe_nvfp4_packed_layout(view, packed_meta=meta, local_experts=EXPERTS)
    view = MegaMoECuteDslWeightView.from_planes(packed)
    with pytest.raises(ValueError, match="fc1_norm_const must be FP32 per slot"):
        validate_megamoe_nvfp4_packed_layout(
            replace(view, fc1_norm_const=view.fc1_norm_const.repeat(2)),
            packed_meta=meta,
            local_experts=EXPERTS,
        )


def test_v2_rejects_n_split() -> None:
    with pytest.raises(ValueError, match="n_split"):
        build_megamoe_cutedsl_nvfp4_launch_layout(
            HIDDEN, INTERMEDIATE, EXPERTS, ugpu_weight_layout="n_split"
        )


@pytest.fixture
def launched_inputs() -> list[MegaMoeBuffers]:
    return []


@pytest.fixture
def bucket(
    monkeypatch: pytest.MonkeyPatch, launched_inputs: list[MegaMoeBuffers]
) -> MegaMoeLaunchBucket:
    """Real CPU staging and result views; only the device entry point is a stand-in."""
    monkeypatch.setattr(op, "set_active_megamoe_cute_weight_cache", Mock(), raising=False)
    set_cache = Mock()
    monkeypatch.setattr(op, "set_active_megamoe_cute_buffer_cache", set_cache, raising=False)
    buffer_cache: dict = {}
    cap, top_k = 8, 2
    problem = MegaMoeProblem(
        world_size=2,
        local_rank=0,
        top_k=top_k,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        local_experts=EXPERTS,
        apply_topk_in_fc1=True,
    )
    plane_offset = 16
    size = plane_offset + cap * top_k * HIDDEN * torch.bfloat16.itemsize
    buffers = MegaMoeBuffers(
        torch.zeros(cap, HIDDEN // 2, dtype=torch.uint8),
        torch.zeros(cap, HIDDEN // 16, dtype=torch.uint8),
        torch.ones(cap, top_k, dtype=torch.float32),
        torch.empty(cap, 1, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(size, dtype=torch.uint8),
        (0, 4096),
        torch.zeros(cap, top_k, dtype=torch.int64),
    )

    def write_output(
        kernel: MegaMoeKernel,
        inputs: MegaMoeBuffers,
        weights: MegaMoECuteDslWeightView,
        rows: int,
        deferred: bool,
    ) -> None:
        cache = set_cache.call_args.args[0]
        if (
            inputs.activation is buffers.activation
            and inputs.activation_sf is buffers.activation_sf
        ):
            assert cache is buffer_cache
            external = (
                inputs.topk_idx_local is not buffers.topk_idx_local
                or inputs.topk_weights is not buffers.topk_weights
            )
            assert set_cache.call_args.kwargs.get("external_routes", False) is external
        else:
            assert cache is None
        # The next call can overwrite these planes, even when it uses different routes.
        launched_inputs.append(
            replace(
                inputs,
                activation=inputs.activation.clone(),
                activation_sf=inputs.activation_sf.clone(),
                topk_idx_local=inputs.topk_idx_local.clone(),
                topk_weights=inputs.topk_weights.clone(),
            )
        )
        if deferred:
            inputs.shared_workspace[plane_offset:].view(torch.bfloat16).fill_(5)
        else:
            inputs.combine_output[:rows].fill_(7)

    kernel = MegaMoeKernel(
        problem,
        cap,
        False,
        op.MegaMoeKernelProperties(size, True, False),
        Mock(side_effect=write_output),
        deferred_offset=plane_offset,
    )
    return MegaMoeLaunchBucket(kernel, buffers, {}, buffer_cache)


@pytest.mark.parametrize("placement,rows", [("expert_half", 0), ("none", 2)])
def test_collective_stages_local_rows_and_clears_the_tail_even_on_an_empty_rank(
    packed: dict[str, torch.Tensor],
    bucket: MegaMoeLaunchBucket,
    launched_inputs: list[MegaMoeBuffers],
    placement: MegaMoEUgpuWeightLayout,
    rows: int,
) -> None:
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(
        HIDDEN, INTERMEDIATE, EXPERTS, ugpu_weight_layout=placement
    )
    weights = MegaMoECuteDslWeightView.from_planes(packed, layout=layout)
    for name in (*_PACKED_PLANES, *_SCALARS):
        assert getattr(weights, name.removeprefix("mega_")) is packed[name]
    max_t, top_k = bucket.kernel.capacity, bucket.kernel.problem.top_k
    x = torch.arange(rows * HIDDEN // 2, dtype=torch.uint8).reshape(rows, HIDDEN // 2)
    x_sf = torch.arange(rows * HIDDEN // 16, dtype=torch.uint8).reshape(rows, HIDDEN // 16)
    ids = torch.tensor([[3, 0], [1, 2]], dtype=torch.int32)[:rows]
    scores = torch.tensor([[0.75, 0.25], [0.125, 0.875]], dtype=torch.float32)[:rows]
    expected_ids = torch.full((max_t, top_k), -1, dtype=torch.int64)
    expected_scores = torch.zeros(max_t, top_k, dtype=torch.float32)
    expected_ids[:rows] = ids
    expected_scores[:rows] = scores
    launch = bucket.kernel.run
    assert isinstance(launch, Mock)
    problem = replace(bucket.kernel.problem, ugpu_weight_layout=placement)
    with validating(megamoe_cutedsl_nvfp4):
        result = megamoe_cutedsl_nvfp4(
            bucket=replace(bucket, kernel=replace(bucket.kernel, problem=problem)),
            x=x,
            x_sf=x_sf,
            topk_idx=ids,
            topk_weights=scores,
            weight_view=weights,
            num_tokens=rows,
            apply_topk_in_fc1=True,
        )

    launch.assert_called_once()
    _, _, operands, n, deferred = launch.call_args.args
    assert operands is weights and n == rows and not deferred
    assert result.shape == (rows, HIDDEN) and (result == 7).all()
    (staged,) = launched_inputs
    assert torch.equal(staged.activation[:rows], x)
    assert torch.equal(staged.activation_sf[:rows], x_sf)
    torch.testing.assert_close(staged.topk_idx_local, expected_ids)
    torch.testing.assert_close(staged.topk_weights, expected_scores, rtol=0, atol=0)


@pytest.mark.parametrize("x_offset,sf_offset", [(16, 16), (1, 0), (0, 1)])
def test_full_bucket_only_reads_aligned_packed_views_directly(
    bucket: MegaMoeLaunchBucket,
    packed: dict[str, torch.Tensor],
    launched_inputs: list[MegaMoeBuffers],
    x_offset: int,
    sf_offset: int,
) -> None:
    bufs = bucket.bufs
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(HIDDEN, INTERMEDIATE, EXPERTS)

    def offset_view(plane: torch.Tensor, offset: int) -> torch.Tensor:
        return torch.arange(plane.numel() + offset, dtype=torch.uint8)[offset:].view_as(plane)

    x = offset_view(bufs.activation, x_offset)
    sf = offset_view(bufs.activation_sf, sf_offset)
    ids, scores = torch.ones_like(bufs.topk_idx_local), torch.full_like(bufs.topk_weights, 0.5)
    megamoe_cutedsl_nvfp4(
        bucket=bucket,
        x=x,
        x_sf=sf,
        topk_idx=ids,
        topk_weights=scores,
        weight_view=MegaMoECuteDslWeightView.from_planes(packed, layout=layout),
        num_tokens=bucket.kernel.capacity,
        apply_topk_in_fc1=True,
    )
    launch = bucket.kernel.run
    assert isinstance(launch, Mock)
    inputs = launch.call_args.args[1]
    direct = x_offset == sf_offset == 16
    assert inputs.activation is (x if direct else bufs.activation)
    assert inputs.activation_sf is (sf if direct else bufs.activation_sf)
    (staged,) = launched_inputs
    torch.testing.assert_close(staged.activation, x)
    torch.testing.assert_close(staged.activation_sf, sf)
    torch.testing.assert_close(staged.topk_idx_local, ids)
    torch.testing.assert_close(staged.topk_weights, scores)


def test_v1_can_submit_a_complete_bucket(
    bucket: MegaMoeLaunchBucket, packed: dict[str, torch.Tensor]
) -> None:
    bufs = bucket.bufs
    args = dict(
        bucket=bucket,
        x_sf=bufs.activation_sf,
        topk_idx=bufs.topk_idx_local,
        topk_weights=bufs.topk_weights,
        weight_view=MegaMoECuteDslWeightView.from_planes(packed),
        num_tokens=bucket.kernel.capacity,
        apply_topk_in_fc1=True,
        staged=True,
    )
    with pytest.raises(ValueError, match="selected bucket"):
        run_cutedsl_megamoe_nvfp4(x=bufs.activation.clone(), **args)
    with pytest.raises(ValueError, match="Fused MegaMoE staging"):
        run_cutedsl_megamoe_nvfp4(x=bufs.activation, fused_stage=Mock(), **args)
    output = run_cutedsl_megamoe_nvfp4(x=bufs.activation, **args)
    assert output.data_ptr() == bufs.combine_output.data_ptr()
    assert isinstance(bucket.kernel.run, Mock)
    bucket.kernel.run.assert_called_once()
    assert bucket.kernel.run.call_args.args[1] is bufs


def test_fused_stage_and_deferred_output_are_per_launch(
    bucket: MegaMoeLaunchBucket,
    packed: dict[str, torch.Tensor],
    launched_inputs: list[MegaMoeBuffers],
) -> None:
    bufs = bucket.bufs
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(HIDDEN, INTERMEDIATE, EXPERTS)
    ids = torch.full_like(bufs.topk_idx_local, -1)
    scores = torch.zeros_like(bufs.topk_weights)
    x = torch.ones(2, HIDDEN, dtype=torch.bfloat16)
    input_scale = torch.tensor(2.0)

    def produce(rows: torch.Tensor, scale: torch.Tensor, inputs: MegaMoeBuffers) -> None:
        assert rows is x and scale is input_scale
        assert inputs.activation is bufs.activation and inputs.activation_sf is bufs.activation_sf
        inputs.activation[:2].fill_(17)
        inputs.activation_sf[:2].fill_(29)
        inputs.topk_idx_local[:2].fill_(1)
        inputs.topk_weights[:2].fill_(0.5)

    producer = Mock(side_effect=produce)
    args = dict(
        x=x,
        x_sf=None,
        input_scale=input_scale,
        topk_idx=ids,
        topk_weights=scores,
        weight_view=MegaMoECuteDslWeightView.from_planes(packed, layout=layout),
        num_tokens=2,
        apply_topk_in_fc1=True,
        fused_stage=producer,
    )
    launch = bucket.kernel.run
    assert isinstance(launch, Mock)
    for override, reason in (
        (dict(x=x[:1]), "live BF16 rows"),
        (dict(input_scale=None), "input scale"),
        (dict(x_sf=bufs.activation_sf), "owns quantization"),
        (dict(live_row_word=torch.tensor(1)), "route masking"),
        (dict(topk_idx=ids[:2]), "entire launch bucket"),
        (dict(apply_topk_in_fc1=False), "weight placement"),
        (dict(num_tokens=9), "cannot fit"),
        (dict(num_tokens=0, defer_topk_reduce=True), "weighted top-k"),
    ):
        with pytest.raises(ValueError, match=reason):
            megamoe_cutedsl_nvfp4(bucket=bucket, **{**args, **override})
    short = replace(bucket, kernel=replace(bucket.kernel, deferred_offset=32))
    with pytest.raises(ValueError, match="exceeds"):
        megamoe_cutedsl_nvfp4(bucket=short, defer_topk_reduce=True, **args)
    props = replace(bucket.kernel.properties, supports_direct_inputs=False)
    indirect = replace(bucket, kernel=replace(bucket.kernel, properties=props))
    with pytest.raises(ValueError, match="own staged routes"):
        megamoe_cutedsl_nvfp4(bucket=indirect, **args)
    strided_sf = bufs.activation_sf[:, :1].expand_as(bufs.activation_sf)
    with validating(megamoe_cutedsl_nvfp4), pytest.raises(AssertionError, match="contiguous"):
        megamoe_cutedsl_nvfp4(
            bucket=replace(bucket, bufs=replace(bufs, activation_sf=strided_sf)), **args
        )
    producer.assert_not_called()
    launch.assert_not_called()
    with validating(megamoe_cutedsl_nvfp4):
        plane = megamoe_cutedsl_nvfp4(bucket=bucket, defer_topk_reduce=True, **args)
        assert plane.shape == (2, 2, HIDDEN) and (plane == 5).all()
        assert plane.data_ptr() == bufs.shared_workspace.data_ptr() + 16
        assert launch.call_args.args[1].topk_idx_local is ids
        reduced = megamoe_cutedsl_nvfp4(
            bucket=bucket,
            x=torch.full_like(bufs.activation[:1], 3),
            x_sf=torch.full_like(bufs.activation_sf[:1], 7),
            topk_idx=ids[:1],
            topk_weights=scores[:1],
            weight_view=args["weight_view"],
            num_tokens=1,
            apply_topk_in_fc1=True,
        )
    assert reduced.shape == (1, HIDDEN) and (reduced == 7).all()
    assert launch.call_args.args[1] is bufs
    direct, staged = launched_inputs
    assert (direct.activation[:2] == 17).all() and (direct.activation_sf[:2] == 29).all()
    assert (direct.topk_idx_local[:2] == 1).all() and (direct.topk_weights[:2] == 0.5).all()
    assert (direct.topk_idx_local[2:] == -1).all() and (direct.topk_weights[2:] == 0).all()
    assert (staged.activation[:1] == 3).all() and (staged.activation_sf[:1] == 7).all()
    torch.testing.assert_close(staged.topk_idx_local[:1], ids[:1])
    torch.testing.assert_close(staged.topk_weights[:1], scores[:1])
    assert (staged.topk_idx_local[1:] == -1).all() and (staged.topk_weights[1:] == 0).all()


def test_collective_rejects_incompatible_launch_layout(
    bucket: MegaMoeLaunchBucket, packed: dict[str, torch.Tensor]
) -> None:
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(HIDDEN, INTERMEDIATE, EXPERTS)
    swapped = build_megamoe_cutedsl_nvfp4_launch_layout(INTERMEDIATE, HIDDEN, EXPERTS)
    assert [plane.numel() for plane in layout.packed_meta()] == [
        plane.numel() for plane in swapped.packed_meta()
    ]
    bufs = bucket.bufs
    with validating(megamoe_cutedsl_nvfp4):
        for wrong, reason in (
            (None, "must carry their launch layout"),
            (replace(layout, fc1_half_order="gate_up"), "fingerprint"),
            (swapped, "fingerprint"),
        ):
            with pytest.raises(ValueError, match=reason):
                megamoe_cutedsl_nvfp4(
                    bucket=bucket,
                    x=bufs.activation[:2],
                    x_sf=bufs.activation_sf[:2],
                    topk_idx=bufs.topk_idx_local[:2],
                    topk_weights=bufs.topk_weights[:2],
                    weight_view=MegaMoECuteDslWeightView.from_planes(packed, layout=wrong),
                    num_tokens=2,
                    apply_topk_in_fc1=True,
                )
    assert isinstance(bucket.kernel.run, Mock)
    bucket.kernel.run.assert_not_called()
