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

"""MegaMoE CuTe DSL single-GPU weight loading and BF16 input staging tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_mega_moe._weight_loading import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_EXPERTS,
    _StreamingMoEModule,
)
from _torch.moe.megamoe_staging_test_utils import _garbage
from _torch.moe.situ_test_utils import _bitwise_equal, nvfp4_moe_supported

from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="needs 1 CUDA GPU (initial-load sources are rematerialized on cuda)",
)

_STREAMED_PARAMS = ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale")


class _SentinelAlphaMoEModule(_StreamingMoEModule):
    def __init__(self, weight_loading_mode: MoEWeightLoadingMode, helper_slots: int) -> None:
        super().__init__(weight_loading_mode, helper_slots)
        self.alpha_sentinels: dict[str, torch.Tensor] = {}

    def register_parameter(self, name, parameter):
        if (
            name in ("fc31_alpha", "fc2_alpha")
            and parameter is not None
            and tuple(parameter.shape) == (NUM_EXPERTS,)
            and name not in self.alpha_sentinels
        ):
            base = 11 if name == "fc31_alpha" else 21
            sentinel = torch.arange(
                NUM_EXPERTS,
                device=parameter.device,
                dtype=parameter.dtype,
            ).add_(base)
            parameter.data.copy_(sentinel)
            self.alpha_sentinels[name] = sentinel.clone()
        super().register_parameter(name, parameter)


def _w13_input_scale(expert_id: int) -> float:
    return 0.5 + 0.125 * expert_id


def _w2_input_scale(expert_id: int) -> float:
    return 0.25 + 0.0625 * expert_id


def _make_vanilla_weights(seed: int = 20260708) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand_u8(*shape: int) -> torch.Tensor:
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)

    def rand_fp8(*shape: int) -> torch.Tensor:
        # Any byte payload works (pure moves/reinterprets); stay clear of the
        # 0x7f/0xff NaN encodings for hygiene.
        raw = torch.randint(1, 120, shape, dtype=torch.uint8, device="cuda", generator=gen)
        return raw.view(torch.float8_e4m3fn)

    weights = {}
    for e in range(NUM_EXPERTS):
        weights[f"{e}.w1.weight"] = rand_u8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        weights[f"{e}.w3.weight"] = rand_u8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        weights[f"{e}.w2.weight"] = rand_u8(HIDDEN_SIZE, INTERMEDIATE_SIZE // 2)
        weights[f"{e}.w1.weight_scale"] = rand_fp8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 16)
        weights[f"{e}.w3.weight_scale"] = rand_fp8(INTERMEDIATE_SIZE, HIDDEN_SIZE // 16)
        weights[f"{e}.w2.weight_scale"] = rand_fp8(HIDDEN_SIZE, INTERMEDIATE_SIZE // 16)
        # w1/w3 input scales must match per expert (parent PWAL asserts).
        weights[f"{e}.w1.input_scale"] = torch.tensor(_w13_input_scale(e), dtype=torch.float32)
        weights[f"{e}.w3.input_scale"] = torch.tensor(_w13_input_scale(e), dtype=torch.float32)
        weights[f"{e}.w2.input_scale"] = torch.tensor(_w2_input_scale(e), dtype=torch.float32)
        # w1/w3 weight_scale_2 must match per expert (reconcile warns/maxes).
        ws13 = torch.tensor(0.01 * (e + 1), dtype=torch.float32)
        weights[f"{e}.w1.weight_scale_2"] = ws13
        weights[f"{e}.w3.weight_scale_2"] = ws13.clone()
        weights[f"{e}.w2.weight_scale_2"] = torch.tensor(0.02 * (e + 1), dtype=torch.float32)
    return weights


def _fresh(
    seed: int = 20260708,
) -> tuple[
    NVFP4MegaMoECuteDslMethod,
    _StreamingMoEModule,
    dict[str, torch.Tensor],
]:
    module = _StreamingMoEModule(MoEWeightLoadingMode.VANILLA)
    method = NVFP4MegaMoECuteDslMethod()
    with torch.device("cuda"):
        method.create_weights(module)
    return method, module, _make_vanilla_weights(seed)


def _load(
    method: NVFP4MegaMoECuteDslMethod,
    module: _StreamingMoEModule,
    bucket: dict[str, torch.Tensor],
    allow_partial_loading: bool,
) -> None:
    method.load_weights(
        module, bucket, MoEWeightLoadingMode.VANILLA, allow_partial_loading=allow_partial_loading
    )


def _streamed_numels(module: _StreamingMoEModule) -> dict[str, int]:
    return {name: getattr(module, name).data.numel() for name in _STREAMED_PARAMS}


def _assert_sources_freed(module: _StreamingMoEModule, context: str = "") -> None:
    numels = _streamed_numels(module)
    assert all(n == 0 for n in numels.values()), (
        f"streamed source params should be 0-element placeholders {context}: {numels}"
    )


def _expected_mega_fc2(weights: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([weights[f"{e}.w2.weight"] for e in range(NUM_EXPERTS)])


def _expected_mega_fc1(weights: dict[str, torch.Tensor]) -> torch.Tensor:
    per_slot = []
    for e in range(NUM_EXPERTS):
        gate = weights[f"{e}.w1.weight"].view(INTERMEDIATE_SIZE // 16, 16, HIDDEN_SIZE // 2)
        up = weights[f"{e}.w3.weight"].view(INTERMEDIATE_SIZE // 16, 16, HIDDEN_SIZE // 2)
        per_slot.append(
            torch.stack([gate, up], dim=1).reshape(2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2)
        )
    return torch.stack(per_slot)


def _expected_fc1_norm_const() -> torch.Tensor:
    return torch.tensor(
        [1.0 / _w2_input_scale(e) for e in range(NUM_EXPERTS)],
        dtype=torch.float32,
        device="cuda",
    )


@needs_cuda
def test_helper_slots_widen_only_seven_kernel_planes() -> None:
    helper_slots = 2
    module = _SentinelAlphaMoEModule(MoEWeightLoadingMode.VANILLA, helper_slots=helper_slots)
    method = NVFP4MegaMoECuteDslMethod()
    with torch.device("cuda"):
        method.create_weights(module)

    assert module.expert_size_per_partition == NUM_EXPERTS
    for name in _STREAMED_PARAMS:
        assert module.rebuild_tensor_metadata[name]["meta"].shape[0] == NUM_EXPERTS

    compute_slots = NUM_EXPERTS + helper_slots
    kernel_planes = (
        "mega_fc1_weight",
        "mega_fc1_weight_sf",
        "mega_fc2_weight",
        "mega_fc2_weight_sf",
        "fc31_alpha",
        "fc2_alpha",
        "fc1_norm_const",
    )
    assert all(getattr(module, name).shape[0] == compute_slots for name in kernel_planes)

    bundle = method.live_weight_plane_spec(module)
    for plane in bundle.planes:
        parameter = getattr(module, plane.name)
        shape, stride, dtype_name, element_size, pointer_alignment = plane.storage_metadata(
            compute_slots
        )
        assert tuple(parameter.shape) == shape
        assert tuple(parameter.stride()) == stride
        assert parameter.dtype == getattr(torch, dtype_name)
        assert parameter.element_size() == element_size
        assert parameter.data_ptr() % pointer_alignment == 0

        kernel_shape, kernel_stride, kernel_dtype, kernel_element_size, _ = plane.kernel_metadata(
            compute_slots
        )
        kernel_view = parameter.view(getattr(torch, kernel_dtype))
        if plane.name in ("mega_fc1_weight", "mega_fc2_weight"):
            kernel_view = kernel_view.transpose(1, 2)
        assert tuple(kernel_view.shape) == kernel_shape
        assert tuple(kernel_view.stride()) == kernel_stride
        assert kernel_view.dtype == getattr(torch, kernel_dtype)
        assert kernel_view.element_size() == kernel_element_size

    for name, sentinel in module.alpha_sentinels.items():
        actual = getattr(module, name)
        assert torch.equal(actual[:NUM_EXPERTS], sentinel)
        assert torch.equal(
            actual[NUM_EXPERTS:],
            torch.ones(helper_slots, dtype=actual.dtype, device=actual.device),
        )
    assert set(module.alpha_sentinels) == {"fc31_alpha", "fc2_alpha"}
    assert module.quant_scales.fc1_global is module.fc31_alpha
    assert module.quant_scales.fc2_global is module.fc2_alpha


@needs_cuda
def test_initial_streaming_load_layer_atomic() -> None:
    method, module, weights = _fresh()

    # create_weights replaces streamed sources with empty placeholders.
    _assert_sources_freed(module, "right after create_weights")

    _load(method, module, weights, allow_partial_loading=False)
    _assert_sources_freed(module, "after the initial eager load")

    assert torch.equal(module.mega_fc2_weight.data, _expected_mega_fc2(weights))
    assert torch.equal(module.mega_fc1_weight.data, _expected_mega_fc1(weights))
    assert torch.allclose(module.fc1_norm_const.data, _expected_fc1_norm_const())


@needs_cuda
def test_partial_load_rejected_before_source_materialization() -> None:
    method, module, weights = _fresh()
    _assert_sources_freed(module, "before partial load")

    with pytest.raises(NotImplementedError, match="only supports full initial weight loading"):
        _load(method, module, weights, allow_partial_loading=True)

    _assert_sources_freed(module, "after rejected partial load")


# Fused BF16 preparation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("rows,bucket", [(0, 16), (5, 16), (16, 16), (37, 64)])
def test_bf16_inputs_stage_in_one_launch_as_in_two(rows, bucket, monkeypatch):
    """The fused prepare (``_stage_bf16_inputs``), replayed from a CUDA graph over new inputs, stages
    the bucket byte for byte as ``fp4_quantize.into`` + ``megamoe_stage_routes``."""
    top_k = 6
    gen = torch.Generator().manual_seed(rows)
    shapes = dict(activation=(3584, torch.uint8), activation_sf=(448, torch.uint8))
    shapes.update(topk_idx_local=(top_k, torch.int64), topk_weights=(top_k, torch.float32))
    fused = SimpleNamespace(
        **{k: _garbage((bucket, n), t, gen, "cuda") for k, (n, t) in shapes.items()}
    )
    separate = SimpleNamespace(**{k: v.clone() for k, v in vars(fused).items()})
    scale = torch.tensor([448 * 6 / 7.5], device="cuda")
    moe = SimpleNamespace(
        fc31_input_scale=scale,
        _staging_of_next_run=lambda n, device: fused,
        _padding_drop_buckets={bucket},
        _shared_expert=None,
        _slot_of_expert=None,
        _prestaged=None,
    )
    moe._activation_to_quantize = MegaMoECuteDsl._activation_to_quantize.__get__(moe)
    moe._shared_activation_target = MegaMoECuteDsl._shared_activation_target.__get__(moe)
    x = torch.zeros(rows, 7168, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(rows, top_k, dtype=torch.int32, device="cuda")
    weights = torch.zeros(rows, top_k, device="cuda")
    word = torch.tensor([live_rows.encode(0, 1)], dtype=torch.int32, device="cuda")
    monkeypatch.setattr(live_rows, "current_word", lambda device: word)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        MegaMoECuteDsl._stage_bf16_inputs(moe, x, ids, weights, None)
    for value in (live_rows.NO_ROWS, live_rows.ALL_ROWS):
        word.fill_(value)
        x.copy_(torch.randn(rows, 7168, generator=gen) * 3)
        ids.copy_(torch.randint(-1, 384, (rows, top_k), generator=gen))
        weights.copy_(torch.rand(rows, top_k, generator=gen))
        graph.replay()
        if rows:
            torch.ops.trtllm.fp4_quantize.into(
                x, scale, separate.activation[:rows], separate.activation_sf[:rows], False
            )
        torch.ops.trtllm.megamoe_stage_routes(
            ids, weights, separate.topk_idx_local, separate.topk_weights[:, :top_k], word
        )
        for name, want in vars(separate).items():
            assert torch.equal(getattr(fused, name).view(torch.uint8), want.view(torch.uint8)), name


@nvfp4_moe_supported
def test_mega_format_transform_is_slot_blockwise() -> None:
    """Chunking the MegaMoE-format transform must be exactly equivalent.

    ``_build_mega_format_weights`` runs the transform in slot chunks so its
    transient stays bounded: the transform materializes several contiguous
    copies of whatever it is handed, and at EP8 a whole layer's routed weights
    made that peak overflow the card (job 489557 asked for 1.15 GiB with ~50
    MiB free). Chunking only helps if slot i's output depends on slot i's input
    and nothing else.

    That property is asserted here BITWISE rather than argued from the code,
    because the transform's 16-atom gate/up interleave is exactly the kind of
    layout operation whose errors are silent -- shapes stay right, values go
    wrong, and only an accuracy run notices.

    Includes an uneven final chunk (a prime slot count against the chunk size),
    which is the case a divisible-only test would miss.
    """
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod as MegaMoE

    method = MegaMoE.__new__(MegaMoE)

    hidden, intermediate = 256, 64
    expand_intermediate = 2 * intermediate
    num_slots = 7  # deliberately not a multiple of the chunk size below
    h_bytes = hidden // 2

    torch.manual_seed(31)
    raw_w3_w1 = torch.randint(
        0, 255, (num_slots, expand_intermediate, h_bytes), dtype=torch.uint8, device="cuda"
    )
    raw_w2 = torch.randint(
        0, 255, (num_slots, hidden, intermediate // 2), dtype=torch.uint8, device="cuda"
    )
    raw_w3_w1_sf = torch.randint(
        0, 255, (num_slots, expand_intermediate, hidden // 16), dtype=torch.uint8, device="cuda"
    )
    raw_w2_sf = torch.randint(
        0, 255, (num_slots, hidden, intermediate // 16), dtype=torch.uint8, device="cuda"
    )

    def _run(lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return method._build_mega_format_buffers(
            raw_w3_w1=raw_w3_w1[lo:hi],
            raw_w3_w1_sf=raw_w3_w1_sf[lo:hi],
            raw_w2=raw_w2[lo:hi],
            raw_w2_sf=raw_w2_sf[lo:hi],
            num_slots=hi - lo,
            intermediate=intermediate,
            hidden=hidden,
            expand_intermediate=expand_intermediate,
        )

    whole = _run(0, num_slots)
    bundle = method._live_weight_bundle_layout(hidden, intermediate, expand_intermediate)
    planes = {plane.name: plane for plane in bundle.planes}
    for tensor, name in zip(
        whole,
        (
            "mega_fc1_weight",
            "mega_fc1_weight_sf",
            "mega_fc2_weight",
            "mega_fc2_weight_sf",
        ),
    ):
        shape, stride, dtype_name, element_size, pointer_alignment = planes[name].storage_metadata(
            num_slots
        )
        assert tuple(tensor.shape) == shape
        assert tuple(tensor.stride()) == stride
        assert tensor.dtype == getattr(torch, dtype_name)
        assert tensor.element_size() == element_size
        assert tensor.data_ptr() % pointer_alignment == 0

    for chunk in (1, 3, 16):  # 16 > num_slots: the single-call degenerate case
        pieces = [_run(lo, min(lo + chunk, num_slots)) for lo in range(0, num_slots, chunk)]
        for i, name in enumerate(("mega_fc1", "mega_fc1_sf", "mega_fc2", "mega_fc2_sf")):
            stitched = torch.cat([p[i] for p in pieces], dim=0)
            assert stitched.shape == whole[i].shape, (
                f"chunk={chunk} {name}: {stitched.shape} vs {whole[i].shape}"
            )
            assert _bitwise_equal(stitched, whole[i]), (
                f"chunk={chunk} {name} differs from the whole-layer transform"
            )
