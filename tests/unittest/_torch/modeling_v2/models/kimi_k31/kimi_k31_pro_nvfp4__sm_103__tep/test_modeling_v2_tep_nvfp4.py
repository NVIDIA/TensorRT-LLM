# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and SM103 GPU unit tests for the Kimi K3.1 Pro NVFP4 SM103 TEP target."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep import (
    modeling as tep_nvfp4_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep import (
    weights as tep_nvfp4_weights,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.moe import (
    tep_expert_route_tables as _tep_route_tables_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.moe import (
    tep_nvfp4_routed_experts as _tep_routed_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.moe import (
    tep_nvfp4_routed_experts as tep_nvfp4_experts_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.moe.nvfp4_moe_gemm import (
    ENV_NVFP4_FC1_SPLITK,
    ENV_NVFP4_FUSED_FINALIZE,
    ENV_NVFP4_LOWM_CUTE,
    fc1_split_k_for,
    get_fc1_splitk_workspace,
    get_finalize_workspace,
    k31_nvfp4_moe_cute,
    run_nvfp4_cute_moe,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe import (
    routed_experts as routed_experts_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.mxfp4_expert_pack import (
    k31_block_scale_interleave,
)
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import (
    prerouted_table_sizes,
    prerouted_table_views,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.utils.fp4_utils import (
    NVFP4_SF_VEC_SIZE,
    float4_sf_dtype,
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
    get_shuffle_matrix_sf_a_row_indices,
)

ROUTE_TILES = _tep_route_tables_mod.ROUTE_TILES
supports_route_tables = _tep_route_tables_mod.supports_route_tables
tep_expert_route_tables = _tep_route_tables_mod.tep_expert_route_tables
K31TepNvfp4RoutedExperts = _tep_routed_mod.K31TepNvfp4RoutedExperts
load_tep_nvfp4_expert = _tep_routed_mod.load_tep_nvfp4_expert

_TEP_NVFP4_OPS_MOE = (
    "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.moe"
)
nvfp4_cute_mod = import_module(f"{_TEP_NVFP4_OPS_MOE}.nvfp4_moe_gemm")
route_tables_mod = import_module(f"{_TEP_NVFP4_OPS_MOE}.tep_expert_route_tables")

_HIDDEN = 3584
_INTERMEDIATE = 3072
_NUM_EXPERTS = 896
MAX_ROUTE_TABLE_ROWS = route_tables_mod.MAX_ROUTE_TABLE_ROWS
SUPPORTED_LOCAL_EXPERTS = route_tables_mod.SUPPORTED_LOCAL_EXPERTS
TOP_K = route_tables_mod.TOP_K


def _is_sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def _dummy_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        max_num_tokens=2048,
        moe_max_num_tokens=2048,
        allreduce_strategy=None,
        torch_dtype=torch.bfloat16,
        use_low_precision_moe_combine=False,
        extra_attrs={},
    )


def _make_routed_experts(
    monkeypatch,
    *,
    tp_size: int,
    moe_tp: int,
    moe_ep: int,
    rank: int = 0,
    num_experts: int = _NUM_EXPERTS,
    hidden_size: int = _HIDDEN,
    intermediate_size: int = _INTERMEDIATE,
) -> K31TepNvfp4RoutedExperts:
    monkeypatch.setattr(routed_experts_mod, "tp_allreduce", lambda *args, **kwargs: "dummy_ar")
    mapping = Mapping(
        world_size=tp_size,
        rank=rank,
        tp_size=tp_size,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
    )
    bias = torch.zeros(num_experts, dtype=torch.float32)
    return K31TepNvfp4RoutedExperts(
        _dummy_model_config(),
        mapping,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_cap=5.0,
        linear_cap=10.0,
        layer_idx=1,
        e_score_correction_bias=lambda: bias,
        routed_scaling_factor=2.5,
        aux_stream_dict=None,
    )


def _expected_fc1_weight(w1: torch.Tensor, w3: torch.Tensor, pad_rows: int) -> torch.Tensor:
    if w1.shape[0] < pad_rows:
        pad = pad_rows - w1.shape[0]
        w1 = torch.nn.functional.pad(w1, (0, 0, 0, pad))
        w3 = torch.nn.functional.pad(w3, (0, 0, 0, pad))
    stacked = torch.cat([w3, w1], dim=0)
    p0 = get_reorder_rows_for_gated_act_gemm_row_indices(stacked)
    p1 = get_shuffle_matrix_a_row_indices(stacked, epilogue_tile_m=128)
    return stacked[p0[p1]]


def _expected_fc2_weight(w2: torch.Tensor, pad_cols: int) -> torch.Tensor:
    if w2.shape[1] < pad_cols:
        w2 = torch.nn.functional.pad(w2, (0, pad_cols - w2.shape[1]))
    perm = get_shuffle_matrix_a_row_indices(w2, epilogue_tile_m=128)
    return w2[perm]


def _expected_fc1_scale(w1_sf: torch.Tensor, w3_sf: torch.Tensor, pad_rows: int) -> torch.Tensor:
    w1_sf = w1_sf.view(torch.uint8)
    w3_sf = w3_sf.view(torch.uint8)
    if w1_sf.shape[0] < pad_rows:
        pad = pad_rows - w1_sf.shape[0]
        w1_sf = torch.nn.functional.pad(w1_sf, (0, 0, 0, pad))
        w3_sf = torch.nn.functional.pad(w3_sf, (0, 0, 0, pad))
    stacked = torch.cat([w3_sf, w1_sf], dim=0)
    p0 = get_reorder_rows_for_gated_act_gemm_row_indices(stacked)
    p1 = get_shuffle_matrix_sf_a_row_indices(
        stacked.view(float4_sf_dtype), epilogue_tile_m=128, num_elts_per_sf=NVFP4_SF_VEC_SIZE
    )
    shuffled = stacked[p0[p1]]
    return k31_block_scale_interleave.reference(shuffled).view(torch.uint8).reshape(stacked.shape)


def _expected_fc2_scale(w2_sf: torch.Tensor, pad_cols: int) -> torch.Tensor:
    w2_sf = w2_sf.view(torch.uint8)
    if w2_sf.shape[1] < pad_cols:
        w2_sf = torch.nn.functional.pad(w2_sf, (0, pad_cols - w2_sf.shape[1]))
    perm = get_shuffle_matrix_sf_a_row_indices(
        w2_sf.view(float4_sf_dtype), epilogue_tile_m=128, num_elts_per_sf=NVFP4_SF_VEC_SIZE
    )
    shuffled = w2_sf[perm]
    return k31_block_scale_interleave.reference(shuffled).view(torch.uint8).reshape(w2_sf.shape)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("tp_size", "moe_tp", "moe_ep", "rank", "expected_local", "expected_lean", "expected_padded"),
    [
        (8, 4, 2, 5, 448, 768, 768),  # TP4xEP2
        (8, 8, 1, 7, 896, 384, 384),  # TP8xEP1 (zero-skew)
        (16, 16, 1, 13, 896, 192, 256),  # TP16xEP1 (zero-skew, padded 192 -> 256)
        (32, 4, 8, 29, 112, 768, 768),  # TP4xEP8
        (16, 8, 2, 11, 448, 384, 384),  # TP8xEP2
        (32, 8, 4, 21, 224, 384, 384),  # TP8xEP4
        (8, 2, 4, 3, 224, 1536, 1536),  # TP2xEP4
        (8, 1, 8, 6, 112, 3072, 3072),  # TP1xEP8
    ],
)
def test_routed_experts_parameter_shapes_across_tep_layouts(
    monkeypatch,
    tp_size,
    moe_tp,
    moe_ep,
    rank,
    expected_local,
    expected_lean,
    expected_padded,
):
    experts = _make_routed_experts(
        monkeypatch, tp_size=tp_size, moe_tp=moe_tp, moe_ep=moe_ep, rank=rank
    )
    assert experts._chunk_stream is None
    assert experts.tp_size == moe_tp
    assert experts.ep_size == moe_ep
    assert experts.expert_size_per_partition == expected_local
    assert experts.intermediate_size_lean == expected_lean
    assert experts.intermediate_size_padded == expected_padded
    assert experts.slot_start == experts.ep_rank * expected_local
    assert experts.initial_local_expert_ids == list(
        range(experts.slot_start, experts.slot_start + expected_local)
    )

    assert experts.fc1_weight.shape == (expected_local, 2 * expected_padded, _HIDDEN // 2)
    assert experts.fc1_weight.dtype == torch.uint8
    assert experts.fc1_weight_scale.shape == (
        expected_local,
        2 * expected_padded,
        _HIDDEN // NVFP4_SF_VEC_SIZE,
    )
    assert experts.fc1_weight_scale.dtype == torch.uint8
    assert experts.fc2_weight.shape == (expected_local, _HIDDEN, expected_padded // 2)
    assert experts.fc2_weight.dtype == torch.uint8
    assert experts.fc2_weight_scale.shape == (
        expected_local,
        _HIDDEN,
        expected_padded // NVFP4_SF_VEC_SIZE,
    )
    assert experts.fc2_weight_scale.dtype == torch.uint8
    assert experts.fc1_alpha.shape == (expected_local,)
    assert experts.fc1_alpha.dtype == torch.float32
    assert experts.fc2_alpha.shape == (expected_local,)
    assert experts.fc2_alpha.dtype == torch.float32

    experts.cache_derived_state()
    assert torch.equal(experts.fc1_input_scale, torch.ones(1, dtype=torch.float32))
    assert torch.equal(experts.fc2_input_scale, torch.ones(1, dtype=torch.float32))
    assert torch.equal(experts.fc1_output_scale, torch.ones(expected_local, dtype=torch.float32))
    assert torch.equal(experts.act_alpha, torch.full((expected_local,), 5.0, dtype=torch.float32))
    assert torch.equal(experts.act_beta, torch.full((expected_local,), 10.0, dtype=torch.float32))


@pytest.mark.cpu_only
def test_routed_experts_rejects_unsupported_tp_size(monkeypatch):
    with pytest.raises(ValueError, match="moe_tp_size"):
        _make_routed_experts(monkeypatch, tp_size=32, moe_tp=32, moe_ep=1, rank=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("tp_size", "moe_tp", "moe_ep", "rank", "scale_dtype"),
    [
        (8, 1, 8, 2, torch.float8_e4m3fn),
        (8, 2, 4, 5, torch.uint8),
        (8, 4, 2, 6, torch.float8_e4m3fn),
        (8, 8, 1, 5, torch.float8_e4m3fn),
        (16, 16, 1, 11, torch.float8_e4m3fn),
    ],
)
def test_load_tep_nvfp4_expert_sharding_and_packing(
    monkeypatch, tp_size, moe_tp, moe_ep, rank, scale_dtype
):
    hidden = 256
    inter = 3072
    num_experts = 16
    experts = _make_routed_experts(
        monkeypatch,
        tp_size=tp_size,
        moe_tp=moe_tp,
        moe_ep=moe_ep,
        rank=rank,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
    )

    gen = torch.Generator().manual_seed(100 + moe_tp * 17 + rank)
    w1_w = torch.randint(0, 256, (inter, hidden // 2), dtype=torch.uint8, generator=gen)
    w3_w = torch.randint(0, 256, (inter, hidden // 2), dtype=torch.uint8, generator=gen)
    w2_w = torch.randint(0, 256, (hidden, inter // 2), dtype=torch.uint8, generator=gen)
    w1_sf_u8 = torch.randint(
        0, 256, (inter, hidden // NVFP4_SF_VEC_SIZE), dtype=torch.uint8, generator=gen
    )
    w3_sf_u8 = torch.randint(
        0, 256, (inter, hidden // NVFP4_SF_VEC_SIZE), dtype=torch.uint8, generator=gen
    )
    w2_sf_u8 = torch.randint(
        0, 256, (hidden, inter // NVFP4_SF_VEC_SIZE), dtype=torch.uint8, generator=gen
    )

    local_slot = 1
    global_expert = experts.initial_local_expert_ids[local_slot]
    base = "model.layers.1.block_sparse_moe.experts"
    prefix = f"{base}.{global_expert}"
    tensors = {
        f"{prefix}.w1.weight": w1_w,
        f"{prefix}.w3.weight": w3_w,
        f"{prefix}.w2.weight": w2_w,
        f"{prefix}.w1.weight_scale": w1_sf_u8.view(scale_dtype),
        f"{prefix}.w3.weight_scale": w3_sf_u8.view(scale_dtype),
        f"{prefix}.w2.weight_scale": w2_sf_u8.view(scale_dtype),
        f"{prefix}.w1.weight_scale_2": torch.tensor(0.25, dtype=torch.float32),
        f"{prefix}.w3.weight_scale_2": torch.tensor(0.25, dtype=torch.float32),
        f"{prefix}.w2.weight_scale_2": torch.tensor(0.5, dtype=torch.float32),
        f"{prefix}.w1.input_scale": torch.tensor(1.0, dtype=torch.float32),
        f"{prefix}.w2.input_scale": torch.tensor(1.0, dtype=torch.float32),
        f"{prefix}.w3.input_scale": torch.tensor(1.0, dtype=torch.float32),
    }

    load_tep_nvfp4_expert(
        experts, base, global_expert, global_expert, local_slot, tensors.__getitem__
    )

    tp_rank = experts.tp_rank
    inter_lean = experts.intermediate_size_lean
    inter_pad = experts.intermediate_size_padded
    row_slice = slice(tp_rank * inter_lean, (tp_rank + 1) * inter_lean)
    col_w2 = slice(tp_rank * (inter_lean // 2), (tp_rank + 1) * (inter_lean // 2))
    col_sf2 = slice(
        tp_rank * (inter_lean // NVFP4_SF_VEC_SIZE),
        (tp_rank + 1) * (inter_lean // NVFP4_SF_VEC_SIZE),
    )

    assert torch.equal(
        experts.fc1_weight[local_slot],
        _expected_fc1_weight(w1_w[row_slice], w3_w[row_slice], inter_pad),
    )
    assert torch.equal(
        experts.fc2_weight[local_slot],
        _expected_fc2_weight(w2_w[:, col_w2], inter_pad // 2),
    )
    assert torch.equal(
        experts.fc1_weight_scale[local_slot],
        _expected_fc1_scale(w1_sf_u8[row_slice], w3_sf_u8[row_slice], inter_pad),
    )
    assert torch.equal(
        experts.fc2_weight_scale[local_slot],
        _expected_fc2_scale(w2_sf_u8[:, col_sf2], inter_pad // NVFP4_SF_VEC_SIZE),
    )
    assert experts.fc1_alpha[local_slot].item() == pytest.approx(0.25)
    assert experts.fc2_alpha[local_slot].item() == pytest.approx(0.5)
    assert local_slot in experts._nvfp4_loaded_slots

    # Loading the same slot a second time must fail loudly.
    with pytest.raises(ValueError, match="already loaded"):
        load_tep_nvfp4_expert(
            experts, base, global_expert, global_expert, local_slot, tensors.__getitem__
        )


@pytest.mark.cpu_only
def test_load_tep_nvfp4_expert_scale_and_slot_validation(monkeypatch):
    hidden = 256
    inter = 3072
    experts = _make_routed_experts(
        monkeypatch,
        tp_size=8,
        moe_tp=8,
        moe_ep=1,
        rank=0,
        num_experts=8,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    base = "model.layers.1.block_sparse_moe.experts"
    prefix = f"{base}.0"

    def make_tensors(**overrides):
        t = {
            f"{prefix}.w1.weight": torch.zeros((inter, hidden // 2), dtype=torch.uint8),
            f"{prefix}.w3.weight": torch.zeros((inter, hidden // 2), dtype=torch.uint8),
            f"{prefix}.w2.weight": torch.zeros((hidden, inter // 2), dtype=torch.uint8),
            f"{prefix}.w1.weight_scale": torch.zeros(
                (inter, hidden // NVFP4_SF_VEC_SIZE), dtype=torch.uint8
            ),
            f"{prefix}.w3.weight_scale": torch.zeros(
                (inter, hidden // NVFP4_SF_VEC_SIZE), dtype=torch.uint8
            ),
            f"{prefix}.w2.weight_scale": torch.zeros(
                (hidden, inter // NVFP4_SF_VEC_SIZE), dtype=torch.uint8
            ),
            f"{prefix}.w1.weight_scale_2": torch.tensor(0.5, dtype=torch.float32),
            f"{prefix}.w3.weight_scale_2": torch.tensor(0.5, dtype=torch.float32),
            f"{prefix}.w2.weight_scale_2": torch.tensor(0.25, dtype=torch.float32),
            f"{prefix}.w1.input_scale": torch.tensor(1.0, dtype=torch.float32),
            f"{prefix}.w2.input_scale": torch.tensor(1.0, dtype=torch.float32),
            f"{prefix}.w3.input_scale": torch.tensor(1.0, dtype=torch.float32),
        }
        t.update(overrides)
        return t

    # Non-unit input_scale must raise ValueError.
    bad_input = make_tensors(**{f"{prefix}.w2.input_scale": torch.tensor(2.0)})
    with pytest.raises(ValueError, match="unit input_scale"):
        load_tep_nvfp4_expert(experts, base, 0, 0, 0, bad_input.__getitem__)
    assert 0 not in experts._nvfp4_loaded_slots

    # Mismatched w1 / w3 weight_scale_2 must raise ValueError.
    bad_ws2 = make_tensors(**{f"{prefix}.w3.weight_scale_2": torch.tensor(0.75)})
    with pytest.raises(ValueError, match="weight_scale_2 differ"):
        load_tep_nvfp4_expert(experts, base, 0, 0, 0, bad_ws2.__getitem__)
    assert 0 not in experts._nvfp4_loaded_slots

    # Wrong global expert id for slot must raise ValueError.
    good = make_tensors()
    with pytest.raises(ValueError, match="expects global expert"):
        load_tep_nvfp4_expert(experts, base, 0, 1, 0, good.__getitem__)
    assert 0 not in experts._nvfp4_loaded_slots

    # Out-of-range slot id must raise IndexError.
    with pytest.raises(IndexError, match="outside"):
        load_tep_nvfp4_expert(experts, base, 0, 0, 8, good.__getitem__)


@pytest.mark.cpu_only
def test_tep_expert_route_tables_coverage_and_reference():
    covered_local = {local for _, local in ROUTE_TILES}
    assert covered_local == set(SUPPORTED_LOCAL_EXPERTS) == {112, 224, 448, 896}
    assert tep_expert_route_tables.CELLS
    assert k31_nvfp4_moe_cute.CELLS

    assert supports_route_tables(1, 896, 8)
    assert supports_route_tables(MAX_ROUTE_TABLE_ROWS, 112, 256)
    assert not supports_route_tables(0, 896, 8)
    assert not supports_route_tables(MAX_ROUTE_TABLE_ROWS + 1, 896, 8)
    assert not supports_route_tables(8, 56, 8)
    assert not supports_route_tables(8, 896, 4)

    for rows, local_experts, offset, tile in (
        (8, 896, 0, 8),
        (12, 448, 448, 8),
        (16, 224, 224, 16),
        (8, 112, 784, 8),
    ):
        gen = torch.Generator().manual_seed(rows * 13 + local_experts)
        ids = torch.rand(rows, _NUM_EXPERTS, generator=gen).topk(TOP_K).indices.to(torch.int32)
        ids[0] = torch.arange(offset, offset + TOP_K, dtype=torch.int32)
        tep_expert_route_tables.is_valid(ids, offset, local_experts, tile)

        flat = tep_expert_route_tables.reference(ids, offset, local_experts, tile)
        sizes = prerouted_table_sizes(rows, TOP_K, local_experts, tile)
        assert flat.dtype == torch.int32
        assert flat.shape == (sum(sizes),)
        positions, tokens, experts, limits, count, padded = prerouted_table_views(
            flat, rows, TOP_K, local_experts, tile
        )
        assert padded.item() == count.item() * tile
        assert positions.shape == (rows * TOP_K,)
        for row_idx in range(rows):
            for k in range(TOP_K):
                expert_id = int(ids[row_idx, k])
                perm = int(positions[row_idx * TOP_K + k])
                if offset <= expert_id < offset + local_experts:
                    assert 0 <= perm < padded.item()
                    assert int(tokens[perm]) == row_idx
                    tile_idx = perm // tile
                    assert int(experts[tile_idx]) == expert_id - offset
                    assert perm < int(limits[tile_idx])
                else:
                    assert perm == -1

        dup_ids = ids.clone()
        dup_ids[0, 1] = dup_ids[0, 0]
        with pytest.raises(AssertionError):
            tep_expert_route_tables.is_valid(dup_ids, offset, local_experts, tile)


@pytest.mark.cpu_only
def test_tep16e2_wide_lamport_launch(monkeypatch) -> None:
    from inspect import signature
    from unittest.mock import Mock

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res

    params = signature(attn_res._compiled)
    compile_mix = Mock()
    monkeypatch.setattr(attn_res, "_compiled", compile_mix)
    monkeypatch.setattr(attn_res, "_is_sm103", lambda device: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=0))
    monkeypatch.setenv("TRTLLM_K31_ATTN_RES_PRE_POLL_TRIGGER", "1")
    monkeypatch.setenv("TRTLLM_K31_ATTN_RES_LAMPORT_MULTIGROUP", "1")

    def schedule(rows, *, tep16e2=True, pdl=True):
        # Only the launch arguments are inspected. All tensor addresses are placeholders.
        x = torch.empty(1).expand(rows, 7168)
        attn_res.run_attn_res(
            x,
            (),
            x.unsqueeze(0),
            x,
            x,
            x,
            1e-6,
            1e-6,
            x,
            x,
            use_pdl=pdl,
            lamport_addend=(0, 0),
            lamport_finish=(16, 16, True, 0, 0),
            tep16e2=tep16e2,
        )
        launch = params.bind(*compile_mix.call_args.args).arguments
        return launch["pre_poll_trigger"], launch["helper_clear"]

    assert schedule(30) == (True, True)
    assert schedule(36) == (True, True)
    assert schedule(42) == schedule(48) == (True, False)
    assert schedule(42, tep16e2=False) == schedule(54) == (False, True)
    assert schedule(42, pdl=False) == (False, False)
    monkeypatch.setenv("TRTLLM_K31_ATTN_RES_PRE_POLL_TRIGGER", "0")
    assert schedule(42) == (False, False)


@pytest.mark.cpu_only
def test_tep16e2_verify_schedule(monkeypatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_tail_latent as tail

    model = tep_nvfp4_modeling
    monkeypatch.delenv(tail.ENV_TEP16_TAIL_ONESHOT_MAX_ROWS, raising=False)
    monkeypatch.delenv(model.ENV_TEP16_FAB_NO_PDL_ROWS, raising=False)
    mapping = Mapping(world_size=16, rank=0, tp_size=16, moe_tp_size=8, moe_ep_size=2)
    assert model._is_tep16e2(mapping)
    assert not model._is_tep16e2(Mapping(world_size=16, rank=0, tp_size=16))
    assert tail.fused_tail_rows(16, 48).oneshot_max == 16
    assert tail.fused_tail_rows(16, 48, tep16e2=True).oneshot_max == 48
    assert tail.fused_tail_rows(16, 36, tep16e2=True).oneshot_max == 36
    assert model._k31_tep16_fab_no_pdl_rows(tep16e2=True) == (18, 24, 30)
    assert 36 in model._k31_tep16_fab_no_pdl_rows()
    monkeypatch.setenv(tail.ENV_TEP16_TAIL_ONESHOT_MAX_ROWS, "16")
    monkeypatch.setenv(model.ENV_TEP16_FAB_NO_PDL_ROWS, "24,36")
    assert tail.fused_tail_rows(16, 48, tep16e2=True).oneshot_max == 16
    assert model._k31_tep16_fab_no_pdl_rows(tep16e2=True) == (24, 36)


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
@pytest.mark.parametrize(("rows", "columns"), [(36, 3072), (42, 3040)])
def test_tep16e2_verify_projection_preserves_whole_k(rows: int, columns: int) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
        K31_LOW_M_PLAN_TEP16,
    )

    mapping = Mapping(world_size=16, rank=0, tp_size=16, moe_tp_size=8, moe_ep_size=2)
    plan = tep_nvfp4_modeling._k31_decode_plan(mapping)
    generator = torch.Generator(device="cuda").manual_seed(41)
    x = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(columns, 7168, device="cuda", dtype=torch.bfloat16, generator=generator)
    linear = tep_nvfp4_modeling.k31_low_m_linear
    expected = linear(x, weight, K31_LOW_M_PLAN_TEP16, True)
    actual = linear(x, weight, plan, True)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_nvfp4_prologue_small_grid_capture(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.kernels.moe import (
        nvfp4_prologue as kernel,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.moe.nvfp4_prologue import (
        K31Nvfp4MoePrologue,
        is_nvfp4_prologue_compiled,
        nvfp4_route_quant,
    )

    assert K31Nvfp4MoePrologue.CELLS

    monkeypatch.setattr(kernel, "_compiled_cache", {})
    rng = torch.Generator(device="cuda").manual_seed(2026)
    logits = torch.randn(37, _NUM_EXPERTS, generator=rng, device="cuda")
    logits[0].zero_()
    x = torch.randn(37, _HIDDEN, dtype=torch.bfloat16, generator=rng, device="cuda")
    bias = torch.zeros(_NUM_EXPERTS, device="cuda")
    scale = torch.ones(1, device="cuda")

    def route(rows):
        result = nvfp4_route_quant(logits[:rows], bias, 1.0, x[:rows], scale, runner_weights=True)
        assert result is not None
        return result

    route(37)
    assert not is_nvfp4_prologue_compiled(33, _HIDDEN, runner_weights=True)
    route(36)
    assert is_nvfp4_prologue_compiled(33, _HIDDEN, runner_weights=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = route(33)
    for _ in range(2):
        reference = route(37)
        graph.replay()
        for actual, expected in zip(captured, reference, strict=True):
            assert torch.equal(actual.view(torch.uint8), expected[:33].view(torch.uint8))
        logits.neg_()
        x.neg_()


@pytest.mark.cpu_only
def test_tep8_verify_output_projection(monkeypatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import (
        bf16_ar_push_gemm as push,
    )

    monkeypatch.delenv(push._SPLITK_ENV, raising=False)
    for rows, tile in ((24, 24), (30, 32)):
        assert push.tactic_for(
            rows, 7168, 1536, fused_attn_res=True, is_kda=True
        ) == push.SplitKTactic(128, tile, 2, 5, prefetch_last=True)
        mla = push.tactic_for(rows, 7168, 1536, fused_attn_res=True)
        assert mla == (
            push.SplitKTactic(64, 24, 2, 3) if rows == 24 else push.SplitKTactic(128, 32, 2, 5)
        )
        assert push.tactic_for(rows, 7168, 1536) == push.SplitKTactic(128, 32, 2, 3)
    assert push.tactic_for(18, 7168, 1536, fused_attn_res=True) == push.SplitKTactic(64, 24, 2, 3)
    assert push.tactic_for(25, 7168, 1536, fused_attn_res=True) == push.SplitKTactic(128, 32, 2, 3)


@pytest.mark.cpu_only
def test_tp8_packed_and_shared_projection_tiles() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import plan_choice
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
        K31_LOW_M_PLAN_TEP8,
    )

    mapping = Mapping(world_size=8, rank=0, tp_size=8)
    packed = tep_nvfp4_modeling._k31_decode_plan(mapping)
    shared = tep_nvfp4_modeling._k31_shared_expert_plan(mapping)
    for plan, n, k, splits, stages in (
        (packed, 3808, 7168, 2, 9),
        (shared, 1536, 7168, 3, 3),
        (shared, 7168, 768, 1, 4),
    ):
        for m in range(1, 65):
            choice = plan_choice(plan, m, n, k)
            if m in (24, 30):
                assert choice == ("splitkc", 64, 24 if m == 24 else 32, splits, stages)
            else:
                assert choice == plan_choice(K31_LOW_M_PLAN_TEP8, m, n, k)


@pytest.mark.cpu_only
def test_tep8_dspark_projection_tiles() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.spec import (
        dspark_worker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import plan_choice
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
        K31_LOW_M_DRAFT_PLAN_TEP8,
    )

    plan = dspark_worker._k31_draft_plan(Mapping(world_size=8, rank=0, tp_size=8))
    for rows in range(1, 33):
        selected = plan_choice(plan, rows, 1024, 7168)
        if rows in (20, 25):
            assert selected == ("splitkc", 64, 24 if rows == 20 else 32, 4, 8)
        else:
            assert selected == plan_choice(K31_LOW_M_DRAFT_PLAN_TEP8, rows, 1024, 7168)


@pytest.mark.cpu_only
def test_tep8_target_logprob_dependencies(monkeypatch) -> None:
    """Check the rows after the target, score after acceptance and join after scoring. Order failures after the
    complete step."""
    from contextlib import nullcontext

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.spec import (
        dspark_worker as dspark,
    )

    events = []
    caller = object()
    scorer = SimpleNamespace(wait_stream=lambda stream: events.append(("wait_stream", stream)))

    def event():
        return SimpleNamespace(
            record=lambda stream: events.append(("record", stream)),
            wait=lambda stream: events.append(("wait", stream)),
        )

    worker = dspark.K31DSparkWorker.__new__(dspark.K31DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker.mapping = SimpleNamespace(tp_size=8)
    worker._score_side = SimpleNamespace(stream=scorer, fork=event(), join=event())
    worker._k31_pending_finish = None
    attn = SimpleNamespace(num_seqs=4, has_spec_dec_saved_state=False, num_contexts=0)
    spec = SimpleNamespace(
        runtime_draft_len=5,
        is_cuda_graph=True,
        can_hold_logprob_request=True,
        request_logprob_divisors=torch.ones(4),
        sharded_target_logits=True,
    )
    step = dict(attn_metadata=attn, spec_metadata=spec, logits=None)
    monkeypatch.setattr(
        dspark._spec_interface, "_nonfinite_row_flags", lambda *args: events.append("check")
    )
    monkeypatch.setattr(dspark, "do_multi_stream", lambda: True)
    monkeypatch.setattr(dspark, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(worker, "_can_use_tp_dspark_block_verify", lambda *args: True)
    monkeypatch.setattr(
        dspark._spec_interface, "publish_target_logprobs", lambda *args: events.append("score")
    )

    def verify(**kwargs):
        worker._record_verified_tokens()
        events.append("draft")
        return {}

    monkeypatch.setattr(worker, "_verify_and_draft", verify)
    worker.run_with_logprobs(**step)
    fork = [("wait_stream", caller), "check"]
    join = [("wait", scorer), "score", ("record", scorer), ("wait", caller)]
    assert events == [*fork, ("record", caller), "draft", *join]

    events.clear()
    worker._k31_pending_finish = object()
    worker.run_with_logprobs(**step)
    assert events == [*fork, "draft", ("record", caller), *join]

    events.clear()
    spec.can_hold_logprob_request = False
    worker.run_with_logprobs(**step)
    assert events == ["check", "draft", "score"]

    def fail(**kwargs):
        verify(**kwargs)
        raise RuntimeError("draft failure")

    events.clear()
    spec.can_hold_logprob_request = True
    worker._k31_pending_finish = None
    monkeypatch.setattr(worker, "_verify_and_draft", fail)
    with pytest.raises(RuntimeError, match="draft failure"):
        worker.run_with_logprobs(**step)
    assert events == [
        *fork,
        ("record", caller),
        "draft",
        ("record", caller),
        ("wait", scorer),
        ("record", scorer),
        ("wait", caller),
    ]
    assert worker._step_stream is None


@pytest.mark.cpu_only
def test_tp8_kda_verify_projection_tiles() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import plan_choice

    plan = tep_nvfp4_modeling._k31_kda_low_m_plan(Mapping(world_size=8, rank=0, tp_size=8))
    assert plan_choice(plan, 24, 6144, 7168) == ("splitkc", 64, 24, 1, 9)
    assert plan_choice(plan, 30, 6144, 7168) == ("splitkc", 64, 32, 1, 8)
    for rows in (23, 25, 29, 31, 32):
        assert plan_choice(plan, rows, 6144, 7168) == ("splitkc", 64, 32, 1, 7)


@pytest.mark.cpu_only
def test_tep8_verify_plans_cover_prewarm() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.kernels.moe import (
        nvfp4_moe_gemm as kern,
    )

    shape = (152, 3584, 384, 384, 16)
    default = kern.VerifyPlan(152, 152)
    verify = kern.verify_plan(*shape, 24, 896)
    assert verify.whole_k_stages == 8
    assert verify.frontload_fc2 and not default.frontload_fc2
    assert kern.verify_plans(*shape, None, None, False) == {default, verify}
    for rows in (24, 30):
        assert kern.verify_plans(*shape, rows, 896, False) == {verify}
        assert kern.verify_plans(*shape, rows, None, False) == {default, verify}
        assert kern.verify_plans(*shape, rows, 896, True) == {default}
        assert kern.verify_plan(*shape, rows, 448) == default
    for rows in (18, 29, 31):
        assert kern.verify_plan(*shape, rows, 896) == default
    assert kern.verify_plan(148, *shape[1:], 24, 896) == kern.VerifyPlan(148, 148)


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_tp8_paged_topk_pdl_order() -> None:
    """Keep the local winner order for short rows, ties and long rows across capture."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        gvr_topk_decode_host as topk,
    )

    rows, width = 24, 131328
    generator = torch.Generator(device="cuda").manual_seed(367)
    logits = torch.randn(rows, width, generator=generator, device="cuda")
    logits[3].zero_()
    lengths = torch.tensor([1, 512, 513, 4096, 62500, width] * 4, device="cuda", dtype=torch.int32)
    expected = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
    actual = torch.empty_like(expected)
    topk.run_varlen(logits, lengths, expected, width)
    topk.run_varlen(logits, lengths, actual, width, score_pdl=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        topk.run_varlen(logits, lengths, actual, width, score_pdl=True)
    actual.fill_(-2)
    graph.replay()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_tep8_dspark_projection_bits() -> None:
    """Compare one output tile of each draft projection at both token widths."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import splitk_chunked as sc
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.spec import (
        dspark_worker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import plan_choice

    plan = dspark_worker._k31_draft_plan(Mapping(world_size=8, rank=0, tp_size=8))
    gen = torch.Generator(device="cuda").manual_seed(207)
    args = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    weight = torch.randn(64, 7168, **args).t()
    for rows in (20, 25):
        inputs = torch.randn(rows, 7168, **args)
        qkv = plan_choice(plan, rows, 1024, 7168)
        for project, columns, original, selected in (
            (sc.run_chunked_splitk, 64, (64, 32, 4, 7), qkv[1:]),
            (sc.run_chunked_splitk_swiglu, 32, (64, 32, 2, 8), (64, qkv[2], 2, 9)),
        ):
            expected = inputs.new_empty((rows, columns))
            actual = torch.empty_like(expected)
            project(inputs, weight, expected, True, original)
            project(inputs, weight, actual, True, selected)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
@pytest.mark.parametrize("tile", [8, 16])
def test_tp8_verify_streamk_tiles(monkeypatch, tile):
    """Check split and whole-K FC1 against the two-CTA reference across graph replay sizes."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.kernels.moe import (
        nvfp4_moe_gemm as kern,
    )

    # Reuse two expert weights for all work units in the logical grid.
    lean, tiles = 384, 128 if tile == 8 else 192
    rows, experts = (8, 448) if tile == 8 else (24, 896)
    plan = kern.verify_plan(152, _HIDDEN, lean, lean, tile, rows, experts)
    monkeypatch.setattr(kern, "num_sms", lambda: plan.fc1_sms)
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1841)
    idx = torch.arange(tiles, device=dev, dtype=torch.int32)
    expert = idx % 2
    limit = idx * tile + 1 + idx % tile
    p2t = torch.arange(tiles * tile, device=dev, dtype=torch.int32) % tile
    count = torch.zeros(1, device=dev, dtype=torch.int32)
    x = torch.zeros((tile, _HIDDEN // 2), dtype=torch.uint8, device=dev)
    w = torch.zeros((2, 2 * lean, _HIDDEN // 2), dtype=torch.uint8, device=dev)
    xs = torch.full((tile, _HIDDEN // 16), 0x7E, dtype=torch.uint8, device=dev)
    ws = torch.full((2, 2 * lean, _HIDDEN // 16), 0x7E, dtype=torch.uint8, device=dev)
    # The last small product is lost when added to the negative suffix
    # before cancellation, so an unintended unsplit tile is visible after packing.
    x[:, :8] = w[:, :, :8] = 0x77
    x[:, -64:-56] = 0x77
    w[:, :, -64:-56] = 0xFF
    x[:, -32] = w[:, :, -32] = 0x02
    xs[:, -4] = 1
    h = torch.zeros((tiles * tile, lean // 2), device=dev, dtype=torch.uint8)
    hs = torch.zeros((tiles * tile, lean // 16), device=dev, dtype=torch.uint8)
    y = torch.empty((80, _HIDDEN), device=dev, dtype=torch.bfloat16)
    alpha = torch.ones(2, device=dev)

    def run(stages: int):
        whole_k_stages = plan.whole_k_stages if stages == 16 else 0
        kern.run_nvfp4_moe(
            w,
            ws,
            None,
            None,
            alpha,
            alpha,
            x,
            xs,
            h,
            hs,
            None,
            expert,
            limit,
            p2t,
            count,
            tile,
            inter_lean=lean,
            early_release=True,
            streamk_fc1=not whole_k_stages,
            max_stages=whole_k_stages or stages,
            zero_out=y,
        )

    run(6)
    run(16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(16)
    for randomize in (False, True):
        if randomize:
            w.random_(256, generator=gen)
            x.random_(256, generator=gen)
            xs.random_(3, 7, generator=gen).mul_(8)
            ws.random_(3, 7, generator=gen).mul_(8)
        # Cover every change in CTA count, logical cut, and release phase.
        # Shrink the live range again to check stores after a full graph replay.
        counts = (
            (*range(tiles + 1), 23, 0) if tile == 8 else (0, 1, 25, 26, 50, 51, 179, 192, 18, 0)
        )
        for n in counts:
            count.fill_(n)
            h.fill_(67)
            hs.fill_(79)
            run(6)
            expected = h.clone(), hs.clone()
            h.fill_(67)
            hs.fill_(79)
            y.fill_(3)
            graph.replay()
            assert torch.equal(h, expected[0])
            assert torch.equal(hs, expected[1])
            assert torch.count_nonzero(y) == 0


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_tp8_fc2_grid_boundaries(monkeypatch) -> None:
    """Compare FC2 partitions before and after each CTA can take one more output tile."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.kernels.moe import (
        nvfp4_moe_gemm as kern,
    )

    dev = torch.device("cuda")
    lean, tile, tiles = 384, 16, 50
    generator = torch.Generator(device=dev).manual_seed(718)
    plan = kern.verify_plan(152, _HIDDEN, lean, lean, tile, 24, 896)
    # Two distinct weights suffice to distinguish adjacent expert tiles.
    monkeypatch.setattr(kern, "verify_plan", lambda *_: plan)
    w = torch.randint(
        256, (2, _HIDDEN, lean // 2), device=dev, dtype=torch.uint8, generator=generator
    )
    ws = torch.full((2, _HIDDEN, lean // 16), 0x38, device=dev, dtype=torch.uint8)
    h = torch.randint(
        256, (tiles * tile, lean // 2), device=dev, dtype=torch.uint8, generator=generator
    )
    hs = torch.full((tiles * tile, lean // 16), 0x38, device=dev, dtype=torch.uint8)
    alpha = torch.ones(2, device=dev)
    ids = torch.arange(tiles, device=dev, dtype=torch.int32)
    expert = ids % 2
    p2t = torch.arange(tiles * tile, device=dev, dtype=torch.int32) % tile
    limit = ids * tile + 1 + ids % tile
    count = torch.zeros(1, device=dev, dtype=torch.int32)
    y = torch.empty((tiles * tile, _HIDDEN), dtype=torch.bfloat16, device=dev)

    def run():
        kern.run_nvfp4_moe(
            None,
            None,
            w,
            ws,
            alpha,
            None,
            None,
            None,
            h,
            hs,
            y,
            expert,
            limit,
            p2t,
            count,
            tile,
            inter_lean=lean,
            early_weights=True,
            verify_rows=24,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    plan = kern.VerifyPlan(152, 152)
    for n in (0, 1, 16, 17, 32, 33, 48, 49, 50, 15, 0):
        count.fill_(n)
        y.fill_(13)
        run()
        expected = y.clone()
        y.fill_(13)
        graph.replay()
        assert torch.equal(y.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
@pytest.mark.parametrize(
    ("inter_lean", "inter_padded", "moe_tp", "moe_ep"),
    [
        (192, 256, 16, 1),
        (384, 384, 8, 1),
        (768, 768, 4, 2),
    ],
)
@pytest.mark.parametrize("rows", [6, 8, 16, 24, 32, 48, 72, 96, 128])
def test_nvfp4_cute_moe_gpu_parity_vs_trtllm_gen(
    monkeypatch, inter_lean, inter_padded, moe_tp, moe_ep, rows
):
    """Verify SM103 CuTe DSL NVFP4 MoE (fused and unfused finalize, adaptive KBLK, n_tile=8/16)
    matches TRTLLM-Gen fp4_block_scale_moe_runner."""
    from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        fp4_block_scale_moe_runner,
    )
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.w4a8_moe_runner import (
        ACT_SITU,
        ROUTING_DEEPSEEK_V3,
    )

    dev = torch.device("cuda")
    local_experts = 64
    num_experts = local_experts * moe_ep
    rank = moe_ep - 1
    experts = _make_routed_experts(
        monkeypatch,
        tp_size=moe_tp * moe_ep,
        moe_tp=moe_tp,
        moe_ep=moe_ep,
        rank=rank,
        num_experts=num_experts,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
    ).to(dev)
    experts.cache_derived_state()
    experts.caps = (4.0, 25.0)
    experts.act_alpha.fill_(4.0)
    experts.act_beta.fill_(25.0)
    assert experts.intermediate_size_lean == inter_lean
    assert experts.intermediate_size_padded == inter_padded

    gen = torch.Generator(device=dev).manual_seed(1000 + inter_lean * 7 + rows)
    unit_scale = torch.ones(1, dtype=torch.float32, device=dev)
    base = "model.layers.1.block_sparse_moe.experts"
    for slot_id, global_e in enumerate(experts.initial_local_expert_ids):
        w1_bf16 = (
            torch.randn((_INTERMEDIATE, _HIDDEN), dtype=torch.bfloat16, device=dev, generator=gen)
            * 0.25
        )
        w3_bf16 = (
            torch.randn((_INTERMEDIATE, _HIDDEN), dtype=torch.bfloat16, device=dev, generator=gen)
            * 0.25
        )
        w2_bf16 = (
            torch.randn((_HIDDEN, _INTERMEDIATE), dtype=torch.bfloat16, device=dev, generator=gen)
            * 0.25
        )
        w1_q, w1_sf = fp4_quantize(w1_bf16, unit_scale, NVFP4_SF_VEC_SIZE, False, False)
        w3_q, w3_sf = fp4_quantize(w3_bf16, unit_scale, NVFP4_SF_VEC_SIZE, False, False)
        w2_q, w2_sf = fp4_quantize(w2_bf16, unit_scale, NVFP4_SF_VEC_SIZE, False, False)
        a1 = float(0.75 + 0.01 * (slot_id % 17))
        a2 = float(0.60 + 0.01 * (slot_id % 13))
        prefix = f"{base}.{global_e}"
        tensors = {
            f"{prefix}.w1.weight": w1_q,
            f"{prefix}.w3.weight": w3_q,
            f"{prefix}.w2.weight": w2_q,
            f"{prefix}.w1.weight_scale": w1_sf.view(_INTERMEDIATE, _HIDDEN // NVFP4_SF_VEC_SIZE),
            f"{prefix}.w3.weight_scale": w3_sf.view(_INTERMEDIATE, _HIDDEN // NVFP4_SF_VEC_SIZE),
            f"{prefix}.w2.weight_scale": w2_sf.view(_HIDDEN, _INTERMEDIATE // NVFP4_SF_VEC_SIZE),
            f"{prefix}.w1.weight_scale_2": torch.tensor(a1, dtype=torch.float32, device=dev),
            f"{prefix}.w3.weight_scale_2": torch.tensor(a1, dtype=torch.float32, device=dev),
            f"{prefix}.w2.weight_scale_2": torch.tensor(a2, dtype=torch.float32, device=dev),
            f"{prefix}.w1.input_scale": unit_scale,
            f"{prefix}.w2.input_scale": unit_scale,
            f"{prefix}.w3.input_scale": unit_scale,
        }
        load_tep_nvfp4_expert(experts, base, global_e, global_e, slot_id, tensors.__getitem__)

    x_bf16 = torch.randn((rows, _HIDDEN), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5
    x_fp4, x_sf = fp4_quantize(x_bf16, unit_scale, NVFP4_SF_VEC_SIZE, False, False)
    x_sf_2d = x_sf.view(torch.uint8).reshape(rows, _HIDDEN // NVFP4_SF_VEC_SIZE)
    scores = torch.randn((rows, num_experts), dtype=torch.float32, device=dev, generator=gen)
    topk_ids = scores.topk(TOP_K, dim=-1).indices.to(torch.int32).contiguous()
    if moe_ep > 1 and rows >= 6:
        # Exercise local_count == 0 (row 0) and local_count == 1 (row 1) alongside multi-expert rows.
        assert experts.slot_start >= TOP_K
        non_local = torch.arange(0, TOP_K, dtype=torch.int32, device=dev)
        topk_ids[0] = non_local
        topk_ids[1] = non_local
        topk_ids[1, 3] = experts.slot_start
    topk_weights = torch.softmax(
        torch.randn((rows, TOP_K), dtype=torch.float32, device=dev, generator=gen), dim=-1
    ).to(torch.bfloat16)

    ref_out = torch.empty((rows, _HIDDEN), dtype=torch.bfloat16, device=dev)
    fp4_block_scale_moe_runner(
        routing_logits=None,
        routing_bias=None,
        hidden_states=x_fp4,
        hidden_states_scale=x_sf_2d.view(torch.float8_e4m3fn).flatten(),
        gemm1_weights=experts.fc1_weight,
        gemm1_weights_scale=experts.fc1_weight_scale.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=experts.act_alpha,
        gemm1_beta=experts.act_beta,
        gemm1_clamp_limit=None,
        gemm2_weights=experts.fc2_weight,
        gemm2_weights_scale=experts.fc2_weight_scale.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=experts.fc1_output_scale,
        output1_scale_gate_scalar=experts.fc1_alpha,
        output2_scale_scalar=experts.fc2_alpha,
        num_experts=num_experts,
        top_k=TOP_K,
        n_group=1,
        topk_group=1,
        intermediate_size=inter_padded,
        local_expert_offset=experts.slot_start,
        local_num_experts=local_experts,
        routed_scaling_factor=1.0,
        routing_method_type=ROUTING_DEEPSEEK_V3,
        do_finalize=True,
        act_type=ACT_SITU,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=ref_out,
        tune_max_num_tokens=experts.tune_max_num_tokens,
        use_dp=False,
    )

    # 1. Fused FP32 last-arriver finalize inside FC2 epilogue with default FC1 split-K enabled.
    monkeypatch.setenv(ENV_NVFP4_FC1_SPLITK, "1")
    monkeypatch.setenv(ENV_NVFP4_FUSED_FINALIZE, "1")
    cute_fused = run_nvfp4_cute_moe(
        x_fp4,
        x_sf_2d,
        topk_ids,
        topk_weights,
        experts.fc1_weight,
        experts.fc1_weight_scale,
        experts.fc2_weight,
        experts.fc2_weight_scale,
        experts.fc1_alpha,
        experts.fc1_output_scale,
        experts.fc2_alpha,
        experts.slot_start,
        local_experts,
        inter_lean=inter_lean,
        n_tile=None,
        finalize=True,
        gate_cap=4.0,
        linear_cap=25.0,
    )
    torch.cuda.synchronize()
    if rows <= nvfp4_cute_mod.FINALIZE_WS_MAX_ROWS:
        acc_ws, cnt_ws = get_finalize_workspace(dev, _HIDDEN, rows)
        assert torch.count_nonzero(acc_ws) == 0, "fused finalize acc_f32 workspace not self-rearmed"
        assert torch.count_nonzero(cnt_ws) == 0, "fused finalize cnt workspace not self-rearmed"
    tile_used = nvfp4_cute_mod.pick_n_tile(rows)
    if fc1_split_k_for(inter_lean, _HIDDEN, tile_used) > 1:
        _part_ws, splitk_cnt_ws = get_fc1_splitk_workspace(dev, (2 * inter_lean) // 128, tile_used)
        assert torch.count_nonzero(splitk_cnt_ws) == 0, "FC1 split-K cnt workspace not self-rearmed"
    if moe_ep > 1 and rows >= 6:
        assert torch.count_nonzero(cute_fused[0]) == 0

    cos = torch.nn.functional.cosine_similarity(
        cute_fused.float().flatten(), ref_out.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, (
        f"fused cosine similarity {cos:.6f} too low for inter={inter_lean}, M={rows}"
    )
    torch.testing.assert_close(cute_fused.float(), ref_out.float(), atol=5e-2, rtol=5e-2)

    # 2. Separate finalize path (ENV_NVFP4_FUSED_FINALIZE=0) must match fused finalize closely
    #    and self-rearm the FC1 split-K workspace across repeated invocations.
    monkeypatch.setenv(ENV_NVFP4_FUSED_FINALIZE, "0")
    cute_sep = run_nvfp4_cute_moe(
        x_fp4,
        x_sf_2d,
        topk_ids,
        topk_weights,
        experts.fc1_weight,
        experts.fc1_weight_scale,
        experts.fc2_weight,
        experts.fc2_weight_scale,
        experts.fc1_alpha,
        experts.fc1_output_scale,
        experts.fc2_alpha,
        experts.slot_start,
        local_experts,
        inter_lean=inter_lean,
        n_tile=None,
        finalize=True,
        gate_cap=4.0,
        linear_cap=25.0,
    )
    torch.cuda.synchronize()
    if fc1_split_k_for(inter_lean, _HIDDEN, tile_used) > 1:
        _part_ws, splitk_cnt_ws = get_fc1_splitk_workspace(dev, (2 * inter_lean) // 128, tile_used)
        assert torch.count_nonzero(splitk_cnt_ws) == 0, (
            "FC1 split-K cnt workspace not self-rearmed on repeated call"
        )
    cos_pair = torch.nn.functional.cosine_similarity(
        cute_fused.float().flatten(), cute_sep.float().flatten(), dim=0
    ).item()
    assert cos_pair > 0.99999, f"fused vs separate finalize cosine {cos_pair:.7f}"
    torch.testing.assert_close(cute_fused.float(), cute_sep.float(), atol=2e-2, rtol=2e-2)

    # 3. Opt-out FC1 split-K (ENV_NVFP4_FC1_SPLITK=0) must match split-K=2 closely.
    if fc1_split_k_for(inter_lean, _HIDDEN, tile_used) > 1:
        monkeypatch.setenv(ENV_NVFP4_FC1_SPLITK, "0")
        cute_nosk = run_nvfp4_cute_moe(
            x_fp4,
            x_sf_2d,
            topk_ids,
            topk_weights,
            experts.fc1_weight,
            experts.fc1_weight_scale,
            experts.fc2_weight,
            experts.fc2_weight_scale,
            experts.fc1_alpha,
            experts.fc1_output_scale,
            experts.fc2_alpha,
            experts.slot_start,
            local_experts,
            inter_lean=inter_lean,
            n_tile=None,
            finalize=True,
            gate_cap=4.0,
            linear_cap=25.0,
        )
        torch.cuda.synchronize()
        cos_sk = torch.nn.functional.cosine_similarity(
            cute_sep.float().flatten(), cute_nosk.float().flatten(), dim=0
        ).item()
        assert cos_sk > 0.99999, f"split-K=2 vs split-K=1 cosine {cos_sk:.7f}"
        torch.testing.assert_close(cute_sep.float(), cute_nosk.float(), atol=2e-2, rtol=2e-2)
        monkeypatch.setenv(ENV_NVFP4_FC1_SPLITK, "1")
    monkeypatch.setenv(ENV_NVFP4_FUSED_FINALIZE, "1")

    # For unpadded inter_lean=192 inside inter_padded=256, verify padded weight & scale tails
    # (including E4M3FN NaN=0x7F scales) never enter the accumulator.
    if inter_lean < inter_padded:
        fc1_poison = experts.fc1_weight.clone()
        fc2_poison = experts.fc2_weight.clone()
        fc2_sf_poison = experts.fc2_weight_scale.clone()
        fc1_poison[:, 2 * inter_lean :, :] = 0x77
        fc2_poison[:, :, inter_lean // 2 :] = 0x77
        fc2_sf_poison.view(local_experts, _HIDDEN // 128, inter_padded // 64, 512)[
            :, :, inter_lean // 64 :, :
        ] = 0x7F
        cute_poison = run_nvfp4_cute_moe(
            x_fp4,
            x_sf_2d,
            topk_ids,
            topk_weights,
            fc1_poison,
            experts.fc1_weight_scale,
            fc2_poison,
            fc2_sf_poison,
            experts.fc1_alpha,
            experts.fc1_output_scale,
            experts.fc2_alpha,
            experts.slot_start,
            local_experts,
            inter_lean=inter_lean,
            n_tile=None,
            finalize=True,
            gate_cap=4.0,
            linear_cap=25.0,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(cute_poison.float(), cute_fused.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size,tp_rank", [(8, 3), (16, 11), (32, 27)])
def test_mxfp8_kda_and_shared_experts_weight_sharding_cpu(monkeypatch, tp_size, tp_rank):
    """MXFP8 KDA (q,k,v,g,b,f_a,o) and MXFP8 shared experts (gate,up,down) load and shard
    exact weight + weight_scale slices across TP8, TP16, and TP32."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import (
        mxfp8_linear as mxfp8_linear_mod,
    )

    monkeypatch.setattr(mxfp8_linear_mod, "tp_allreduce", lambda *_a, **_kw: "dummy_ar")
    monkeypatch.setattr(tep_nvfp4_modeling, "tp_allreduce", lambda *_a, **_kw: "dummy_ar")

    hidden = 7168
    shared_inter = 6144
    cfg = SimpleNamespace(
        hidden_size=hidden,
        rms_norm_eps=1e-6,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    mapping = Mapping(world_size=tp_size, rank=tp_rank, tp_size=tp_size)

    kda = tep_nvfp4_modeling.K31Nvfp4KDALinearAttention(cfg, layer_idx=1, mapping=mapping)
    assert kda._qkvg_bf16_max_rows == 256
    assert kda._k31_low_m_plan is not None
    shared = mxfp8_linear_mod.K31Mxfp8SituMLP(
        hidden,
        shared_inter,
        mapping=mapping,
        beta=4.0,
        linear_beta=25.0,
        reduce_output=True,
    )

    local_heads = 96 // tp_size
    local_d = local_heads * 128
    local_shared = shared_inter // tp_size
    assert kda.q_proj.weight.shape == (local_d, hidden)
    assert kda.q_proj.weight_scale.shape == (local_d, hidden // 32)
    assert kda.b_proj.weight.shape == (local_heads, hidden)
    assert kda.b_proj.weight_scale.shape == (local_heads, hidden // 32)
    assert kda.f_a_proj.weight.shape == (128, hidden)
    assert kda.f_a_proj.weight_scale.shape == (128, hidden // 32)
    assert kda.f_b_proj.weight.shape == (local_d, 128)
    assert kda.f_b_proj.weight.dtype == torch.bfloat16
    assert kda.o_proj.weight.shape == (hidden, local_d)
    assert kda.o_proj.weight_scale.shape == (hidden, local_d // 32)
    assert shared.gate_up_proj.weight.shape == (2 * local_shared, hidden)
    assert shared.gate_up_proj.weight_scale.shape == (2 * local_shared, hidden // 32)
    assert shared.down_proj.weight.shape == (hidden, local_shared)
    assert shared.down_proj.weight_scale.shape == (hidden, local_shared // 32)

    # Verify _shard_head_major_param shards both .weight and .weight_scale identically.
    full_o_sf = (
        torch.arange(hidden * (12288 // 32), dtype=torch.int64).remainder(256).to(torch.uint8)
    )
    full_o_sf = full_o_sf.view(hidden, 12288 // 32)
    o_sf_shard = tep_nvfp4_weights._shard_head_major_param(
        "model.layers.1.linear_attn.o_proj.weight_scale",
        full_o_sf,
        kda.o_proj.weight_scale,
        kda_tp_size=tp_size,
        kda_tp_rank=tp_rank,
        model_tp_rank=tp_rank,
    )
    lo_o = tp_rank * (local_d // 32)
    assert torch.equal(o_sf_shard, full_o_sf[:, lo_o : lo_o + local_d // 32])

    full_b_sf = torch.arange(96 * (hidden // 32), dtype=torch.int64).remainder(256).to(torch.uint8)
    full_b_sf = full_b_sf.view(96, hidden // 32)
    b_sf_shard = tep_nvfp4_weights._shard_head_major_param(
        "model.layers.1.linear_attn.b_proj.weight_scale",
        full_b_sf,
        kda.b_proj.weight_scale,
        kda_tp_size=tp_size,
        kda_tp_rank=tp_rank,
        model_tp_rank=tp_rank,
    )
    lo_b = tp_rank * local_heads
    assert torch.equal(b_sf_shard, full_b_sf[lo_b : lo_b + local_heads])

    full_dn_sf = (
        torch.arange(hidden * (shared_inter // 32), dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
    )
    full_dn_sf = full_dn_sf.view(hidden, shared_inter // 32)
    dn_sf_shard = tep_nvfp4_weights._shard_head_major_param(
        "model.layers.1.block_sparse_moe.shared_experts.down_proj.weight_scale",
        full_dn_sf,
        shared.down_proj.weight_scale,
        kda_tp_size=tp_size,
        kda_tp_rank=tp_rank,
        model_tp_rank=tp_rank,
    )
    lo_dn = tp_rank * (local_shared // 32)
    assert torch.equal(dn_sf_shard, full_dn_sf[:, lo_dn : lo_dn + local_shared // 32])

    # Verify opt-out TRTLLM_K31_NV_TEP_KDA_QKVG_BF16_MAX_ROWS=0 disables BF16 qkvg at load time.
    monkeypatch.setenv("TRTLLM_K31_NV_TEP_KDA_QKVG_BF16_MAX_ROWS", " 0 ")
    kda_optout = tep_nvfp4_modeling.K31Nvfp4KDALinearAttention(cfg, layer_idx=1, mapping=mapping)
    assert kda_optout._qkvg_bf16_max_rows == 0
    monkeypatch.delenv("TRTLLM_K31_NV_TEP_KDA_QKVG_BF16_MAX_ROWS", raising=False)

    # Verify _next_layer_attention_weight prefers _qkvg_bf16_weight when materialized.
    bf16_w = torch.zeros((4 * local_d, hidden), dtype=torch.bfloat16)
    fp8_w = torch.zeros((4 * local_d, hidden), dtype=torch.float8_e4m3fn)
    kda_layer_bf16 = SimpleNamespace(
        is_kda=True,
        linear_attn=SimpleNamespace(_qkvg_bf16_weight=bf16_w, _qkvg_proj_weight=fp8_w),
    )
    kda_layer_fp8 = SimpleNamespace(
        is_kda=True,
        linear_attn=SimpleNamespace(_qkvg_bf16_weight=None, _qkvg_proj_weight=fp8_w),
    )
    assert (
        tep_nvfp4_modeling.K31Nvfp4TextModel._next_layer_attention_weight(kda_layer_bf16) is bf16_w
    )
    assert tep_nvfp4_modeling.K31Nvfp4TextModel._next_layer_attention_weight(kda_layer_fp8) is fp8_w

    # Verify strict dtype guard refuses BF16 into E4M3 and FP8 into BF16.
    with pytest.raises(ValueError, match="MXFP8 projections"):
        tep_nvfp4_weights._read_trunk(
            {"k": torch.zeros((4, 32), dtype=torch.bfloat16)}, "k", torch.float8_e4m3fn
        )
    with pytest.raises(ValueError, match="MXFP8 projections"):
        tep_nvfp4_weights._read_trunk(
            {"k": torch.zeros((4, 32), dtype=torch.float8_e4m3fn)}, "k", torch.bfloat16
        )


@pytest.mark.parametrize("tp_size", [8, 16, 32])
def test_mxfp8_kda_and_shared_experts_gpu_parity_and_cudagraph(monkeypatch, tp_size):
    """SM103 GPU parity + CUDA graph capture for MXFP8 KDA projections & MXFP8 shared experts
    across TP8, TP16, and TP32 (including TP32 down_proj K=192 and b_proj H=3 padded to 32)."""
    if not _is_sm103():
        pytest.skip("requires SM103 GPU")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import (
        mxfp8_linear as mxfp8_linear_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    monkeypatch.setattr(mxfp8_linear_mod, "tp_allreduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(tep_nvfp4_modeling, "tp_allreduce", lambda *_a, **_kw: None)

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2026 + tp_size)
    hidden, shared_inter = 7168, 6144
    local_heads = 96 // tp_size
    local_d = local_heads * 128
    local_shared = shared_inter // tp_size

    mapping = Mapping(world_size=tp_size, rank=0, tp_size=tp_size)
    shared_cls = (
        tep_nvfp4_modeling._K31Tep8FusedSituMLP
        if tp_size == 8
        else mxfp8_linear_mod.K31Mxfp8SituMLP
    )
    shared = shared_cls(
        hidden,
        shared_inter,
        mapping=mapping,
        beta=4.0,
        linear_beta=25.0,
        reduce_output=False,
    ).to(dev)
    gu_fp = (
        torch.randn((2 * local_shared, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
        * 0.05
    )
    dn_fp = (
        torch.randn((hidden, local_shared), device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
    )
    gu_q, gu_sf = quantize_mxfp8_reference(gu_fp)
    dn_q, dn_sf = quantize_mxfp8_reference(dn_fp)
    shared.gate_up_proj.weight.data.copy_(gu_q)
    shared.gate_up_proj.weight_scale.data.copy_(gu_sf)
    shared.down_proj.weight.data.copy_(dn_q)
    shared.down_proj.weight_scale.data.copy_(dn_sf)
    shared.finalize_weights()

    gu_dq = dequantize_mxfp8(gu_q, mxfp8_scales_to_r128c4(gu_sf))
    dn_dq = dequantize_mxfp8(dn_q, mxfp8_scales_to_r128c4(dn_sf))

    for m in (1, 8, 17, 49, 64) if tp_size == 8 else (1, 8, 64):
        x = torch.randn((m, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        out = shared.low_m_forward(x, reduce=False)
        if tp_size == 8:
            baseline = mxfp8_linear_mod.K31Mxfp8SituMLP.forward(shared, x, reduce=False)
            assert torch.equal(out, baseline)
        # Default TEP decode/verify (M <= 256) uses lossless BF16 shared weights; verify exact FP32 parity.
        gu_bf16_ref = (x.float() @ gu_dq.t()).to(torch.bfloat16)
        act_bf16_ref = shared.activation(gu_bf16_ref)
        ref_bf16 = (act_bf16_ref.float() @ dn_dq.t()).to(torch.bfloat16)
        rel_err_bf16 = (out.float() - ref_bf16.float()).norm() / (ref_bf16.float().norm() + 1e-6)
        assert rel_err_bf16.item() < 0.01, (
            f"TP{tp_size} M={m} shared BF16 rel_err={rel_err_bf16.item()}"
        )

    # Also verify opt-out TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS=0 exercises the MXFP8 low-M path.
    monkeypatch.setenv("TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS", "0")
    shared_mx = mxfp8_linear_mod.K31Mxfp8SituMLP(
        hidden,
        shared_inter,
        mapping=mapping,
        beta=4.0,
        linear_beta=25.0,
        reduce_output=False,
    ).to(dev)
    shared_mx.gate_up_proj.weight.data.copy_(gu_q)
    shared_mx.gate_up_proj.weight_scale.data.copy_(gu_sf)
    shared_mx.down_proj.weight.data.copy_(dn_q)
    shared_mx.down_proj.weight_scale.data.copy_(dn_sf)
    shared_mx.finalize_weights()
    monkeypatch.delenv("TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS", raising=False)
    for m in (1, 8, 64):
        x = torch.randn((m, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        out = shared_mx.low_m_forward(x, reduce=False)
        xq, xsf = quantize_mxfp8_reference(x)
        xd = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xsf))
        gu_ref = (xd @ gu_dq.t()).to(torch.bfloat16)
        act_ref = shared_mx.activation(gu_ref)
        aq, asf = quantize_mxfp8_reference(act_ref)
        ad = dequantize_mxfp8(aq, mxfp8_scales_to_r128c4(asf))
        ref = (ad @ dn_dq.t()).to(torch.bfloat16)
        rel_err = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
        assert rel_err.item() < 0.02, f"TP{tp_size} M={m} shared MXFP8 rel_err={rel_err.item()}"

    # KDA projections + CUDA graph replay parity
    cfg = SimpleNamespace(
        hidden_size=hidden,
        rms_norm_eps=1e-6,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    kda = tep_nvfp4_modeling.K31Nvfp4KDALinearAttention(
        cfg, layer_idx=1, mapping=mapping, aux_stream=torch.cuda.Stream()
    ).to(dev)
    for mod in (
        kda.q_proj,
        kda.k_proj,
        kda.v_proj,
        kda.g_proj,
        kda.f_a_proj,
        kda.b_proj,
        kda.o_proj,
    ):
        w_fp = torch.randn(mod.weight.shape, device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
        wq, wsf = quantize_mxfp8_reference(w_fp)
        mod.weight.data.copy_(wq)
        mod.weight_scale.data.copy_(wsf)
    kda.f_b_proj.weight.data.copy_(
        torch.randn((local_d, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
    )
    kda.finalize_decode_weights()
    assert kda._bfa_proj_weight.shape[0] % 32 == 0
    assert kda._qkvg_bf16_weight is not None
    assert kda._qkvg_bf16_weight.dtype == torch.bfloat16

    qkvg_dq = dequantize_mxfp8(kda._qkvg_proj_weight, kda._qkvg_proj_scale)
    x_ver = torch.randn((2, 4, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    q, k, v, fg, beta, og = kda._project_verify_inputs(x_ver, 8)
    assert (
        q.shape == (2, 4, local_d)
        and beta.shape == (2, 4, local_heads)
        and fg.shape == (2, 4, local_d)
    )
    qkvg_bf16_ref = (x_ver.reshape(8, hidden).float() @ qkvg_dq.t()).to(torch.bfloat16)
    qkvg_ver = torch.cat([q, k, v, og], dim=-1).reshape(8, 4 * local_d)
    rel_err_qkvg = (qkvg_ver.float() - qkvg_bf16_ref.float()).norm() / (
        qkvg_bf16_ref.float().norm() + 1e-6
    )
    assert rel_err_qkvg.item() < 0.01, f"TP{tp_size} KDA qkvg BF16 rel_err={rel_err_qkvg.item()}"

    # Verify _decode_qkvg, _prefill_qkvg (M <= 256), and M > 64 verify branch all use BF16 qkvg.
    qkvg_dec = kda._decode_qkvg(x_ver.reshape(8, hidden))
    assert torch.equal(qkvg_dec, qkvg_ver)
    qkvg_pre, _ = kda._prefill_qkvg(x_ver.reshape(1, 8, hidden), x_ver.reshape(8, hidden))
    assert torch.equal(qkvg_pre, qkvg_ver)
    x_mid = torch.randn((12, 8, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    if tp_size == 8:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import kda_fab
        from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

        # Compare the 24-row tile with the full-K 32-row tile and one row tile per gate warp.
        sample = x_mid[:3].view(4, 6, hidden)
        with with_multi_stream(True):
            projected = kda._project_verify_inputs(sample, 24)
            with monkeypatch.context() as baseline:
                plan = dict(kda._k31_low_m_plan)
                shape = (4 * local_d, hidden)
                plan[shape] = tuple(item for item in plan[shape] if item[0] not in (23, 24))
                config = kda_fab.default_config(3, local_d, full_tiles=False)
                assert config.mt == 1 and kda_fab.default_config(3, local_d).mt == 3
                choice = tep_nvfp4_modeling.low_m_choice
                partial = sample.view(24, hidden)[:18]
                weight = kda._qkvg_bf16_weight
                assert choice(kda._k31_low_m_plan, partial, weight) == choice(plan, partial, weight)
                baseline.setattr(kda_fab, "default_config", lambda *args, **kwargs: config)
                baseline.setattr(kda, "_k31_low_m_plan", plan)
                expected = kda._project_verify_inputs(sample, 24)
        for actual, reference in zip(projected, expected, strict=True):
            assert torch.equal(actual, reference)

    qm, km, vm, _, _, ogm = kda._project_verify_inputs(x_mid, 96)
    qkvg_mid = torch.cat([qm, km, vm, ogm], dim=-1).reshape(96, 4 * local_d)
    qkvg_mid_ref = (x_mid.reshape(96, hidden).float() @ qkvg_dq.t()).to(torch.bfloat16)
    rel_err_mid = (qkvg_mid.float() - qkvg_mid_ref.float()).norm() / (
        qkvg_mid_ref.float().norm() + 1e-6
    )
    assert rel_err_mid.item() < 0.01, f"TP{tp_size} M=96 KDA qkvg BF16 rel_err={rel_err_mid.item()}"

    # Opt-out TRTLLM_K31_NV_TEP_KDA_QKVG_BF16_MAX_ROWS=0 keeps qkvg on MXFP8.
    monkeypatch.setenv("TRTLLM_K31_NV_TEP_KDA_QKVG_BF16_MAX_ROWS", "0")
    kda_mx = tep_nvfp4_modeling.K31Nvfp4KDALinearAttention(
        cfg, layer_idx=1, mapping=mapping, aux_stream=torch.cuda.Stream()
    ).to(dev)
    for mod_src, mod_dst in zip(
        (kda.q_proj, kda.k_proj, kda.v_proj, kda.g_proj, kda.f_a_proj, kda.b_proj, kda.o_proj),
        (
            kda_mx.q_proj,
            kda_mx.k_proj,
            kda_mx.v_proj,
            kda_mx.g_proj,
            kda_mx.f_a_proj,
            kda_mx.b_proj,
            kda_mx.o_proj,
        ),
        strict=True,
    ):
        mod_dst.weight.data.copy_(mod_src.weight.data)
        mod_dst.weight_scale.data.copy_(mod_src.weight_scale.data)
    kda_mx.f_b_proj.weight.data.copy_(kda.f_b_proj.weight.data)
    kda_mx.finalize_decode_weights()
    monkeypatch.delenv("TRTLLM_K31_NV_TEP_KDA_QKVG_BF16_MAX_ROWS", raising=False)
    assert kda_mx._qkvg_bf16_weight is None
    qkvg_mx = kda_mx._decode_qkvg(x_ver.reshape(8, hidden))
    xq, xsf = quantize_mxfp8_reference(x_ver.reshape(8, hidden))
    xd = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xsf))
    qkvg_mx_ref = (xd @ qkvg_dq.t()).to(torch.bfloat16)
    rel_err_qkvg_mx = (qkvg_mx.float() - qkvg_mx_ref.float()).norm() / (
        qkvg_mx_ref.float().norm() + 1e-6
    )
    assert rel_err_qkvg_mx.item() < 0.02, (
        f"TP{tp_size} KDA qkvg MXFP8 opt-out rel_err={rel_err_qkvg_mx.item()}"
    )

    o_out = kda._project_output(q.view(8, local_heads, 128))
    assert o_out.shape == (8, hidden)

    # CUDA graph capture + replay must match eager bit-for-bit.
    g_in = x_ver.clone()
    g_s = shared.low_m_forward(g_in.view(8, hidden), reduce=False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gq, gk, gv, gfg, gbeta, gog = kda._project_verify_inputs(g_in, 8)
        go = kda._project_output(gq.view(8, local_heads, 128))
        gsh = shared.low_m_forward(g_in.view(8, hidden), reduce=False)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(gq, q)
    assert torch.equal(gbeta, beta)
    assert torch.equal(gfg, fg)
    assert torch.equal(go, o_out)
    assert torch.equal(gsh, g_s)


def test_mxfp8_lowm_quant_situ_and_preq_parity_gpu(monkeypatch):
    """SM103 GPU parity: bitwise mxfp8_quantize_r128c4, bitwise situ_and_mul_mxfp8 (+ d_pad=256),
    native low-M/mid-M/preq GEMMs vs FP64 and CUTLASS toggle, and TP8/16/32 SituMLP CUDA graph."""
    if not _is_sm103():
        pytest.skip("requires SM103 GPU")
    import torch.nn.functional as F

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.situ_and_mul_mxfp8 import (
        situ_and_mul_mxfp8,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mxl
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_quantize_r128c4 import (
        mxfp8_quantize_r128c4,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.situ_and_mul import (
        situ_and_mul,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import (
        mxfp8_linear as mxfp8_linear_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(202604)

    # 1. mxfp8_quantize_r128c4 bitwise identity vs trtllm::mxfp8_quantize on all finite inputs & zeros,
    #    plus NaN/Inf on generic mxfp8_quantize shapes (M >= 128 on SM103 dispatches to V256, which
    #    encodes inf * 2^-127 as NaN (127) instead of saturating to 448 (126)).
    for m, k in ((1, 384), (8, 768), (37, 1536), (256, 7168), (512, 7168)):
        x = (torch.randn((m, k), device=dev, generator=gen) * 3.0).to(torch.bfloat16)
        x[0, :64] = 0
        if 8 <= m < 128:
            x[1, 0] = float("inf")
            x[1, 32] = float("nan")
        q_c, s_c = torch.ops.trtllm.mxfp8_quantize(x, True, 32)
        q_k, s_k = mxfp8_quantize_r128c4(x)
        assert torch.equal(q_k.view(torch.uint8), q_c.view(torch.uint8)), (m, k)
        assert torch.equal(s_k, s_c), (m, k)

    # 2. situ_and_mul_mxfp8 bitwise identity vs mxfp8_quantize(situ_and_mul) + d_pad=256 zero-fill.
    for m, d in ((8, 384), (37, 768), (64, 6144)):
        gu = (torch.randn((m, 2 * d), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
        q_ref, s_ref = torch.ops.trtllm.mxfp8_quantize(situ_and_mul(gu, 4.0, 25.0), True, 32)
        q_f, s_f = situ_and_mul_mxfp8(gu, 4.0, 25.0, zero_padding=True)
        assert torch.equal(q_f.view(torch.uint8), q_ref.view(torch.uint8)), (m, d)
        assert torch.equal(s_f, s_ref), (m, d)

    gu32 = (torch.randn((8, 384), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    q32, s32 = situ_and_mul_mxfp8(gu32, 4.0, 25.0, zero_padding=False, d_pad=256)
    assert q32.shape == (8, 256)
    assert (q32[:, 192:].view(torch.uint8) == 0).all()

    # 3. Native low-M, mid-M, m_tiles=2, and preq GEMM parity vs FP64 and CUTLASS fallback.
    for m, n, k in (
        (8, 3072, 7168),
        (48, 6144, 7168),
        (16, 1536, 7168),
        (8, 384, 7168),
        (64, 7168, 768),
        (8, 7168, 384),
        (8, 7168, 256),
        (16, 7168, 6144),
        (128, 7168, 6144),
        (256, 7168, 6144),
        (256, 224, 7168),
        (12, 512, 1024),
    ):
        w_fp = (torch.randn((n, k), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        wq, wsf_2d = quantize_mxfp8_reference(w_fp)
        wsf = mxfp8_scales_to_r128c4(wsf_2d)
        w_dq = dequantize_mxfp8(wq, wsf)
        x = (torch.randn((m, k), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        ref = (x.double() @ w_dq.double().t()).to(torch.bfloat16)

        y_lowm = mxl.run_mxfp8_lowm_gemm(x, wq, wsf)
        cos_lowm = F.cosine_similarity(
            y_lowm.float().reshape(1, -1), ref.float().reshape(1, -1)
        ).item()
        assert cos_lowm > 0.998, f"lowm ({m},{n},{k}) cos={cos_lowm}"

        xq, xs = mxfp8_quantize_r128c4(x)
        y_preq = mxl.run_mxfp8_lowm_prequantized(xq, xs, wq, wsf)
        cos_preq = F.cosine_similarity(
            y_preq.float().reshape(1, -1), ref.float().reshape(1, -1)
        ).item()
        assert cos_preq > 0.998, f"preq ({m},{n},{k}) cos={cos_preq}"

    # 4. Toggle parity: TRTLLM_K31_MXFP8_LOWM=1 vs 0 across TP32 K=192->256 & TP16/TP8 SituMLP.
    monkeypatch.setattr(mxfp8_linear_mod, "tp_allreduce", lambda *_a, **_kw: None)
    monkeypatch.setenv("TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS", "0")
    for tp, ms in ((32, (8, 16)), (16, (8, 16)), (8, (6, 48, 64))):
        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
        mlp = mxfp8_linear_mod.K31Mxfp8SituMLP(
            7168,
            6144,
            mapping=Mapping(world_size=tp, rank=0, tp_size=tp),
            beta=4.0,
            linear_beta=25.0,
            reduce_output=False,
        ).to(dev)
        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "0")
        mlp_cut = mxfp8_linear_mod.K31Mxfp8SituMLP(
            7168,
            6144,
            mapping=Mapping(world_size=tp, rank=0, tp_size=tp),
            beta=4.0,
            linear_beta=25.0,
            reduce_output=False,
        ).to(dev)
        for proj_a, proj_b in (
            (mlp.gate_up_proj, mlp_cut.gate_up_proj),
            (mlp.down_proj, mlp_cut.down_proj),
        ):
            w_fp = (torch.randn(proj_a.weight.shape, device=dev, generator=gen) * 0.05).to(
                torch.bfloat16
            )
            wq, wsf_2d = quantize_mxfp8_reference(w_fp)
            for proj in (proj_a, proj_b):
                proj.weight.data.copy_(wq)
                proj.weight_scale.data.copy_(wsf_2d)
        mlp.finalize_weights()
        mlp_cut.finalize_weights()
        if tp == 32:
            assert mlp._down_weight_padded is not None and mlp._down_weight_padded.shape == (
                7168,
                256,
            )
        for m in ms:
            x = (torch.randn((m, 7168), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
            monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
            y_fast = mlp.low_m_forward(x, reduce=False)
            monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "0")
            y_cut = mlp_cut.low_m_forward(x, reduce=False)
            cos = F.cosine_similarity(
                y_fast.float().reshape(1, -1), y_cut.float().reshape(1, -1)
            ).item()
            assert cos > 0.998, f"TP{tp} M={m} fast vs cutlass cos={cos}"

            # CUDA graph capture + bit-exact replay with native MXFP8 enabled.
            monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
            g_in = x.clone()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = mlp.low_m_forward(g_in, reduce=False)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(g_out, y_fast), f"TP{tp} M={m} CUDA graph mismatch"
    monkeypatch.delenv("TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS", raising=False)


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_nvfp4_fc2_l2_prefetch_verify_projection_window(monkeypatch) -> None:
    mib = 1024 * 1024
    monkeypatch.delenv(nvfp4_cute_mod.ENV_NVFP4_L2_PREFETCH_MB, raising=False)
    experts = SimpleNamespace(intermediate_size_lean=384, ep_size=2)
    moe = SimpleNamespace(routed_experts=experts, _front_tp=16, _single_request_history=True)
    weight = torch.empty((3072, 7168), device="cuda", dtype=torch.bfloat16)
    base = weight.data_ptr()

    def window(rows=8):
        return tep_nvfp4_modeling.K31Nvfp4MoE._resolve_fc2_l2_prefetch(moe, rows)

    tep_nvfp4_modeling.K31Nvfp4MoE.set_next_attention_weight(moe, weight)
    assert window() == (base + 34 * mib, 8 * mib)
    assert window(7) == window(16) == (base, 8 * mib)
    assert window(17) == (0, 0)
    experts.ep_size = 1
    assert window() == (base, 8 * mib)
    experts.ep_size = 2
    moe._front_tp = 8
    assert window() == (base, 4 * mib)
    moe._front_tp = 16
    moe._single_request_history = False
    assert window() == (base, 8 * mib)
    moe._single_request_history = True
    tep_nvfp4_modeling.K31Nvfp4MoE.set_next_attention_weight(moe, weight[:3040])
    assert window() == (base, 8 * mib)
    tep_nvfp4_modeling.K31Nvfp4MoE.set_next_attention_weight(moe, weight.view(torch.uint8))
    assert window() == (base, 4 * mib)
    tep_nvfp4_modeling.K31Nvfp4MoE.set_next_attention_weight(moe, weight.T)
    assert window() == (0, 0)
    tep_nvfp4_modeling.K31Nvfp4MoE.set_next_attention_weight(moe, weight)
    monkeypatch.setenv(nvfp4_cute_mod.ENV_NVFP4_L2_PREFETCH_MB, "4")
    assert window() == (base + 38 * mib, 4 * mib)
    monkeypatch.setenv(nvfp4_cute_mod.ENV_NVFP4_L2_PREFETCH_MB, "512")
    assert window() == (base, 42 * mib)
    monkeypatch.setenv(nvfp4_cute_mod.ENV_NVFP4_L2_PREFETCH_MB, "0")
    assert window() == (0, 0)


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_nvfp4_cute_moe_cg_prefill_parity_and_cg(monkeypatch):
    """Verify TP16 CG-only Nvfp4MoeKernel at M=256/512/1024 (nt=16/32): parity vs TRTLLM-Gen,
    breakable-CG warmup->capture, and standalone prewarm."""
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.w4a8_moe_runner import (
        ACT_SITU,
        ROUTING_DEEPSEEK_V3,
    )
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    dev = torch.device("cuda")

    # End-to-end TP16 parity + breakable-CG warmup->capture + standalone prewarm->capture.
    local, inter_lean, inter_padded = _NUM_EXPERTS, 192, 256
    experts = _make_routed_experts(
        monkeypatch,
        tp_size=16,
        moe_tp=16,
        moe_ep=1,
        rank=0,
        num_experts=_NUM_EXPERTS,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
    ).to(dev)
    experts.cache_derived_state()
    experts.caps = (4.0, 25.0)
    experts.act_alpha.fill_(4.0)
    experts.act_beta.fill_(25.0)

    gen = torch.Generator(device=dev).manual_seed(4040)
    fc1_w = torch.zeros((local, 2 * inter_padded, _HIDDEN // 2), dtype=torch.uint8, device=dev)
    fc1_sf = torch.zeros(
        (local, 2 * inter_padded, _HIDDEN // NVFP4_SF_VEC_SIZE), dtype=torch.uint8, device=dev
    )
    fc2_w = torch.zeros((local, _HIDDEN, inter_padded // 2), dtype=torch.uint8, device=dev)
    fc2_sf = torch.zeros(
        (local, _HIDDEN, inter_padded // NVFP4_SF_VEC_SIZE), dtype=torch.uint8, device=dev
    )
    fc1_w[:, :inter_lean, :] = torch.randint(
        0, 256, (local, inter_lean, _HIDDEN // 2), generator=gen, dtype=torch.uint8, device=dev
    )
    fc1_w[:, inter_padded : inter_padded + inter_lean, :] = torch.randint(
        0, 256, (local, inter_lean, _HIDDEN // 2), generator=gen, dtype=torch.uint8, device=dev
    )
    fc1_sf[:, :inter_lean, :] = torch.randint(
        0x30,
        0x3C,
        (local, inter_lean, _HIDDEN // NVFP4_SF_VEC_SIZE),
        generator=gen,
        dtype=torch.uint8,
        device=dev,
    )
    fc1_sf[:, inter_padded : inter_padded + inter_lean, :] = torch.randint(
        0x30,
        0x3C,
        (local, inter_lean, _HIDDEN // NVFP4_SF_VEC_SIZE),
        generator=gen,
        dtype=torch.uint8,
        device=dev,
    )
    fc2_w[:, :, : inter_lean // 2] = torch.randint(
        0, 256, (local, _HIDDEN, inter_lean // 2), generator=gen, dtype=torch.uint8, device=dev
    )
    fc2_sf[:, :, : inter_lean // NVFP4_SF_VEC_SIZE] = torch.randint(
        0x30,
        0x3C,
        (local, _HIDDEN, inter_lean // NVFP4_SF_VEC_SIZE),
        generator=gen,
        dtype=torch.uint8,
        device=dev,
    )
    p1_w = tep_nvfp4_experts_mod._w3_w1_permute_indices(fc1_w[0])
    p2_w = tep_nvfp4_experts_mod._w2_permute_indices(fc2_w[0])
    p1_sf = tep_nvfp4_experts_mod._w3_w1_permute_indices(
        fc1_sf[0].view(float4_sf_dtype), num_elts_per_sf=NVFP4_SF_VEC_SIZE
    )
    p2_sf = tep_nvfp4_experts_mod._w2_permute_indices(
        fc2_sf[0].view(float4_sf_dtype), num_elts_per_sf=NVFP4_SF_VEC_SIZE
    )
    experts.fc1_weight.data.copy_(fc1_w.index_select(1, p1_w))
    experts.fc2_weight.data.copy_(fc2_w.index_select(1, p2_w))
    fc1_sf_shuf = fc1_sf.index_select(1, p1_sf)
    fc2_sf_shuf = fc2_sf.index_select(1, p2_sf)
    for e in range(local):
        experts.fc1_weight_scale.data[e].copy_(
            tep_nvfp4_experts_mod._interleave_scales(fc1_sf_shuf[e])
            .view(torch.uint8)
            .reshape(experts.fc1_weight_scale.shape[1:])
        )
        experts.fc2_weight_scale.data[e].copy_(
            tep_nvfp4_experts_mod._interleave_scales(fc2_sf_shuf[e])
            .view(torch.uint8)
            .reshape(experts.fc2_weight_scale.shape[1:])
        )
    experts.fc1_alpha.data.fill_(0.05)
    experts.fc2_alpha.data.fill_(0.05)
    dense_w2 = experts.fc2_weight[:, :, : nvfp4_cute_mod.DENSE_W2_ROW_BYTES].contiguous()
    nvfp4_cute_mod.register_dense_fc2_weight(experts.fc2_weight, dense_w2)
    del fc1_w, fc1_sf, fc2_w, fc2_sf, fc1_sf_shuf, fc2_sf_shuf
    torch.cuda.synchronize(dev)

    cpp_runner = torch.classes.trtllm.FP4BlockScaleMoERunner(ACT_SITU)
    ones = torch.ones(1, dtype=torch.float32, device=dev)
    monkeypatch.delenv(ENV_NVFP4_LOWM_CUTE, raising=False)
    monkeypatch.delenv(ENV_NVFP4_FUSED_FINALIZE, raising=False)

    try:
        for rows, expected_tile in ((256, 16), (512, 32), (1024, 32)):
            x_bf16 = (torch.randn((rows, _HIDDEN), generator=gen, device=dev) * 0.5).to(
                torch.bfloat16
            )
            x_fp4, x_sf = fp4_quantize(x_bf16, ones, NVFP4_SF_VEC_SIZE, False, False)
            x_fp4 = x_fp4.contiguous()
            x_sf_2d = x_sf.view(rows, -1).contiguous()
            x_sf_flat = x_sf_2d.view(torch.float8_e4m3fn).flatten()
            ids = (
                torch.argsort(torch.rand((rows, _NUM_EXPERTS), generator=gen, device=dev), dim=1)[
                    :, :TOP_K
                ]
                .to(torch.int32)
                .contiguous()
            )
            tw = torch.rand((rows, TOP_K), generator=gen, device=dev) + 0.5
            tw = (tw / tw.sum(1, keepdim=True)).to(torch.bfloat16).contiguous()

            ref = cpp_runner.run_moe(
                None,
                None,
                x_fp4,
                x_sf_flat,
                experts.fc1_weight,
                experts.fc1_weight_scale.view(torch.float8_e4m3fn),
                None,
                experts.act_alpha,
                experts.act_beta,
                None,
                experts.fc2_weight,
                experts.fc2_weight_scale.view(torch.float8_e4m3fn),
                None,
                experts.fc1_output_scale,
                experts.fc1_alpha,
                experts.fc2_alpha,
                _NUM_EXPERTS,
                TOP_K,
                1,
                1,
                inter_padded,
                0,
                local,
                1.0,
                ROUTING_DEEPSEEK_V3,
                True,
                [-1, -1],
                tw,
                ids,
                None,
            )[0].clone()

            # Breakable-CG warmup compiles CuTe ahead of capture; capture & replay bit-exact.
            out_warm = torch.empty_like(ref)
            out_cg = torch.empty_like(ref)
            with enable_breakable_cuda_graph():
                experts._experts(x_fp4, x_sf_2d, ids, tw, output=out_warm)
            torch.cuda.synchronize(dev)
            assert nvfp4_cute_mod.is_nvfp4_cute_moe_compiled(
                inter_lean,
                inter_padded,
                _HIDDEN,
                expected_tile,
                gate_cap=4.0,
                linear_cap=25.0,
                early_release=False,
                rows=rows,
                local_num_experts=local,
                finalize=True,
                fuse_finalize=False,
                device=dev,
                finalize_rows=rows,
            )

            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                with enable_breakable_cuda_graph(), torch.cuda.graph(g, stream=s):
                    experts._experts(x_fp4, x_sf_2d, ids, tw, output=out_cg)
            torch.cuda.current_stream(dev).wait_stream(s)
            out_cg.zero_()
            g.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(out_cg, out_warm), f"TP16 M={rows} CuTe CG replay mismatch"
            cos = torch.nn.functional.cosine_similarity(
                out_cg.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"TP16 M={rows} CuTe nt={expected_tile} vs TRTLLM-Gen cos={cos}"
            del g

        # Standalone prewarm_nvfp4_cute_moe compiles self-sort + FC1/FC2 + finalize for capture.
        assert nvfp4_cute_mod.prewarm_nvfp4_cute_moe(
            inter_lean,
            inter_padded,
            _HIDDEN,
            32,
            gate_cap=4.0,
            linear_cap=25.0,
            early_release=False,
            rows=384,
            local_num_experts=local,
            finalize=True,
            fuse_finalize=False,
            device=dev,
        )
        assert nvfp4_cute_mod.is_nvfp4_cute_moe_compiled(
            inter_lean,
            inter_padded,
            _HIDDEN,
            32,
            gate_cap=4.0,
            linear_cap=25.0,
            early_release=False,
            rows=384,
            local_num_experts=local,
            finalize=True,
            fuse_finalize=False,
            device=dev,
            finalize_rows=384,
        )
    finally:
        nvfp4_cute_mod.register_dense_fc2_weight(experts.fc2_weight, None)


@pytest.mark.skipif(not _is_sm103(), reason="requires SM103 GPU")
def test_mxfp8_prefill_flashinfer_and_kda_bf16_gpu_parity_and_cg(monkeypatch):
    """Verify TP16 & TP8 MXFP8 prefill FlashInfer cute-dsl linears (M=300..8192, including CG
    capture/replay) and KDA prefill lossless BF16 _bfa_fab_bf16_weight + shared-quant fallback."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mxl
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import (
        mxfp8_linear as mxfp8_linear_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
    )

    monkeypatch.setattr(mxfp8_linear_mod, "tp_allreduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(tep_nvfp4_modeling, "tp_allreduce", lambda *_a, **_kw: None)
    monkeypatch.delenv(mxl.ENV_MXFP8_LOWM, raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(5050)

    def _init_mxfp8_linear(n: int, k: int) -> mxfp8_linear_mod.K31Mxfp8Linear:
        lin = mxfp8_linear_mod.K31Mxfp8Linear(k, n).to(dev)
        w_bf16 = (torch.randn((n, k), generator=gen, device=dev) * 0.05).to(torch.bfloat16)
        wq_u8, ws_u8 = torch.ops.trtllm.mxfp8_quantize(w_bf16.contiguous(), False, 32)
        lin.weight.data.copy_(wq_u8.view(torch.float8_e4m3fn).reshape(n, k))
        lin.weight_scale.data.copy_(ws_u8.view(torch.uint8).reshape(n, k // 32))
        lin.finalize_weights()
        return lin

    # 1. All TP16 & TP8 MXFP8 linear shapes: parity (cos > 0.999) + CG capture & bit-exact replay.
    shapes = (
        (3072, 7168),
        (7168, 768),
        (768, 7168),
        (7168, 384),
        (160, 7168),
        (6144, 7168),
        (7168, 1536),
        (1536, 7168),
    )
    for n, k in shapes:
        lin = _init_mxfp8_linear(n, k)
        w_fp32 = dequantize_mxfp8(lin.weight.data, lin.swizzled_scale)
        for m in (300, 512, 2048, 4096):
            x = (torch.randn((m, k), generator=gen, device=dev) * 0.4).to(torch.bfloat16)
            y_ref = x.float() @ w_fp32.t()
            y_eager = lin(x, reduce=False)
            torch.cuda.synchronize(dev)
            cos = F.cosine_similarity(y_eager.float().reshape(1, -1), y_ref.reshape(1, -1)).item()
            assert cos > 0.999, f"MXFP8 ({n},{k}) M={m} vs FP32 cos={cos}"

            if m in (512, 4096):
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    _ = lin(x, reduce=False)
                    with torch.cuda.graph(g, stream=s):
                        y_cg = lin(x, reduce=False)
                torch.cuda.current_stream(dev).wait_stream(s)
                y_cg.zero_()
                g.replay()
                torch.cuda.synchronize(dev)
                assert torch.equal(y_cg, y_eager), f"MXFP8 ({n},{k}) M={m} CG replay mismatch"
                del y_cg
                del g

        # Eager M=8192 parity on representative TP16/TP8 shapes.
        if (n, k) in ((3072, 7168), (6144, 7168), (768, 7168), (7168, 384)):
            x8k = (torch.randn((8192, k), generator=gen, device=dev) * 0.4).to(torch.bfloat16)
            y8k = lin(x8k, reduce=False)
            torch.cuda.synchronize(dev)
            cos8k = F.cosine_similarity(
                y8k.float().reshape(1, -1), (x8k.float() @ w_fp32.t()).reshape(1, -1)
            ).item()
            assert cos8k > 0.999, f"MXFP8 ({n},{k}) M=8192 cos={cos8k}"

    # Shared experts use the fused SiTU activation quantizer on both GEMM backends.
    for tp_size in (16, 8):
        mapping = Mapping(world_size=tp_size, rank=0, tp_size=tp_size)
        mlp = tep_nvfp4_modeling._K31TepMxfp8SituMLP(
            7168, 6144, mapping=mapping, beta=4.0, linear_beta=25.0, reduce_output=False
        ).to(dev)
        for proj in (mlp.gate_up_proj, mlp.down_proj):
            w_bf16 = (torch.randn(proj.weight.shape, generator=gen, device=dev) * 0.05).to(
                torch.bfloat16
            )
            wq_u8, ws_u8 = torch.ops.trtllm.mxfp8_quantize(w_bf16.contiguous(), False, 32)
            proj.weight.data.copy_(wq_u8.view(torch.float8_e4m3fn).reshape(proj.weight.shape))
            proj.weight_scale.data.copy_(ws_u8.view(torch.uint8).reshape(proj.weight_scale.shape))
        mlp.finalize_weights()
        for m in (512, 2048, 3073):
            x = (torch.randn((m, 7168), generator=gen, device=dev) * 0.4).to(torch.bfloat16)
            monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "0")
            y_base = mlp(x, reduce=False)
            monkeypatch.delenv(mxl.ENV_MXFP8_LOWM, raising=False)
            y_fast = mlp(x, reduce=False)
            if m == 3073:
                y_ref = mxfp8_linear_mod.K31Mxfp8SituMLP.forward(mlp, x, reduce=False)
                torch.testing.assert_close(y_fast.float(), y_ref.float(), atol=5e-2, rtol=2e-2)
            torch.cuda.synchronize(dev)
            cos = F.cosine_similarity(
                y_fast.float().reshape(1, -1), y_base.float().reshape(1, -1)
            ).item()
            assert cos > 0.999, f"K31Mxfp8SituMLP TP{tp_size} M={m} cos={cos}"
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                _ = mlp(x, reduce=False)
                with torch.cuda.graph(g, stream=s):
                    y_cg = mlp(x, reduce=False)
            torch.cuda.current_stream(dev).wait_stream(s)
            y_cg.zero_()
            g.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(y_cg, y_fast), f"K31Mxfp8SituMLP TP{tp_size} M={m} CG mismatch"
            del y_cg
            del g

    # 3. KDA prefill lossless BF16 _bfa_fab_bf16_weight (TP16/TP8) & shared-quant fallback (TP4).
    cfg = SimpleNamespace(
        hidden_size=7168,
        rms_norm_eps=1e-6,
        linear_attn_config={
            "head_dim": 128,
            "num_heads": 96,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    for tp_size, expect_bf16 in ((16, True), (8, True), (4, False)):
        mapping = Mapping(world_size=tp_size, rank=0, tp_size=tp_size)
        kda = tep_nvfp4_modeling.K31Nvfp4KDALinearAttention(
            cfg, layer_idx=1, mapping=mapping, aux_stream=torch.cuda.Stream()
        ).to(dev)
        for p in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj", "o_proj"):
            mod = getattr(kda, p)
            w_bf16 = (torch.randn(mod.weight.shape, generator=gen, device=dev) * 0.05).to(
                torch.bfloat16
            )
            wq_u8, ws_u8 = torch.ops.trtllm.mxfp8_quantize(w_bf16.contiguous(), False, 32)
            mod.weight.data.copy_(wq_u8.view(torch.float8_e4m3fn).reshape(mod.weight.shape))
            mod.weight_scale.data.copy_(ws_u8.view(torch.uint8).reshape(mod.weight_scale.shape))
        kda.f_b_proj.weight.data.copy_(
            (torch.randn(kda.f_b_proj.weight.shape, generator=gen, device=dev) * 0.05).to(
                torch.bfloat16
            )
        )
        kda.finalize_decode_weights()
        assert (kda._bfa_fab_bf16_weight is not None) is expect_bf16

        bfa_exact = dequantize_mxfp8(kda._bfa_proj_weight, kda._bfa_proj_scale)
        fb_exact = kda.f_b_proj.weight.float()
        for m in (128, 512, 2049) if tp_size == 8 else (128, 512, 2048):
            x2d = (torch.randn((m, 7168), generator=gen, device=dev) * 0.4).to(torch.bfloat16)
            x3d = x2d.unsqueeze(0)
            qkvg, _ = kda._prefill_qkvg(x3d, x2d)
            beta, fg = kda._project_gate_inputs(x3d)
            if tp_size in (8, 16) and m >= 2048:
                ref = mxfp8_linear_mod.mxfp8_project(
                    x2d, kda._qkvg_proj_weight, kda._qkvg_proj_scale
                )
                torch.testing.assert_close(qkvg.float(), ref.float(), atol=5e-2, rtol=2e-2)
                core = qkvg[:, : kda.proj_size].contiguous()
                proj = kda._local_output_projection(core)
                ref = mxfp8_linear_mod.mxfp8_project(
                    core, kda.o_proj.weight, kda.o_proj.swizzled_scale
                )
                torch.testing.assert_close(proj.float(), ref.float(), atol=5e-2, rtol=2e-2)
            torch.cuda.synchronize(dev)

            bfa_ref = x2d.float() @ bfa_exact.t()
            beta_ref = bfa_ref[:, 128 : 128 + kda.num_heads]
            fg_ref = bfa_ref[:, :128] @ fb_exact.t()
            cos_b = F.cosine_similarity(beta.float().reshape(1, -1), beta_ref.reshape(1, -1)).item()
            cos_fg = F.cosine_similarity(fg.float().reshape(1, -1), fg_ref.reshape(1, -1)).item()
            assert cos_b > 0.999 and cos_fg > 0.999, (
                f"KDA prefill TP{tp_size} M={m} cos_beta={cos_b}, cos_fg={cos_fg}"
            )
            assert qkvg.shape == (m, 4 * kda.proj_size)

            # CUDA graph capture + bit-exact replay of KDA prefill projections.
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                _ = kda._prefill_qkvg(x3d, x2d)
                _ = kda._project_gate_inputs(x3d)
                with torch.cuda.graph(g, stream=s):
                    qkvg_cg, onorm_g_cg = kda._prefill_qkvg(x3d, x2d)
                    beta_cg, fg_cg = kda._project_gate_inputs(x3d)
            torch.cuda.current_stream(dev).wait_stream(s)
            qkvg_cg.zero_()
            beta_cg.zero_()
            fg_cg.zero_()
            g.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(qkvg_cg, qkvg)
            assert torch.equal(beta_cg, beta)
            assert torch.equal(fg_cg, fg)
            del qkvg_cg, onorm_g_cg, beta_cg, fg_cg
            del g


@pytest.mark.cpu_only
def test_tep_sp_moe_collective_order(monkeypatch):
    """Shared collectives must finish before the routed reduction reuses their workspace."""
    events = []

    def parallel(fn0, fn1, *args, **kwargs):
        assert kwargs["allow_eager"]
        events.append("fork")
        result = fn0(), fn1()
        events.append("join")
        return result

    def gather(parts):
        events.append(("gather", len(parts)))
        return [torch.cat((x, x + 1)) for x in parts]

    def reduce_scatter(parts):
        events.append(("reduce", len(parts)))
        return [sum(x.chunk(2)) for x in parts]

    monkeypatch.setattr(tep_nvfp4_modeling, "maybe_execute_in_parallel", parallel)
    monkeypatch.setattr(tep_nvfp4_modeling, "flashinfer_rmsnorm", lambda x, *args: x)
    sp = SimpleNamespace(gather=gather, reduce_scatter=reduce_scatter)
    layer = SimpleNamespace(
        _overlap_sp_shared=False,
        _router_logits=lambda x: x + 4,
        _routed_projection=lambda x, weight: x * weight,
        routed_expert_down_proj=2,
        routed_expert_up_proj=3,
        routed_expert_norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
        routed_experts=lambda x, logits: x * logits,
        shared_experts=lambda x, reduce: x.square(),
        moe_main_event=None,
        moe_shared_event=None,
        shared_expert_stream=None,
    )
    forward = tep_nvfp4_modeling.K31Nvfp4MoE.forward_seq_parallel
    hidden = torch.arange(6).reshape(3, 2)
    expected = forward(layer, hidden, sp)
    events.clear()
    layer._overlap_sp_shared = True
    actual = forward(layer, hidden, sp)
    assert events == [("gather", 2), "fork", ("gather", 1), ("reduce", 1), "join", ("reduce", 1)]
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


@pytest.mark.cpu_only
@pytest.mark.parametrize("interval", [0, 16384])
def test_tep_periodic_kda_snapshots(monkeypatch, interval):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_metadata import (
        KdaMidchunkMetadata,
    )

    target = tep_nvfp4_modeling.ModelingV2KimiK31ProNvfp4Sm103Tep
    assert target.supports_periodic_conversation_snapshots
    assert target.mamba_metadata_cls is KdaMidchunkMetadata

    options = {}

    def record_options(self, **kwargs):
        options.update(kwargs)

    monkeypatch.setattr(tep_nvfp4_modeling.KimiK3DSAHybridCacheManager, "__init__", record_options)
    tep_nvfp4_modeling.K31TepHybridCacheManager(
        kv_cache_config=SimpleNamespace(
            mamba_state_config=SimpleNamespace(periodic_snapshot_interval=interval)
        ),
        mapping=Mapping(),
        cold_page_codec_provider=object(),
    )
    assert options["kda_midchunk_snapshots"] is bool(interval)


@pytest.mark.cpu_only
def test_tep_hybrid_cache_manager_extra_buffers_coalescing_group():
    """Verify K31TepHybridCacheManager._extra_buffers_per_layer assigns per-layer coalescing
    groups strictly for single-request aggregated SM103 TP16 FP8 (tokens_per_block=64)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.modeling import (
        K31TepHybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

    def _make_mgr(
        *,
        max_batch_size: int = 1,
        tp_size: int = 16,
        enable_attention_dp: bool = False,
        cp_size: int = 1,
        is_disagg: bool = False,
        use_fp4: bool = False,
    ) -> K31TepHybridCacheManager:
        mgr = object.__new__(K31TepHybridCacheManager)
        mgr.max_batch_size = max_batch_size
        mgr.mapping = SimpleNamespace(
            tp_size=tp_size,
            enable_attention_dp=enable_attention_dp,
            cp_size=cp_size,
        )
        mgr.is_disagg = is_disagg
        mgr.use_fp4 = use_fp4
        mgr._indexer_layer_ids = {2, 7}
        mgr.layer_offsets = {2: 1, 7: 4}
        mgr.index_head_dim = 128
        mgr.quant_block_size = 128
        mgr.indexer_k_dtype = "fp4" if use_fp4 else "fp8"
        return mgr

    enabled = _make_mgr()
    first = enabled._extra_buffers_per_layer(tokens_per_block=64)
    assert set(first.keys()) == {1, 4}
    assert first[1][0].role == Role.INDEX_KEY and first[1][0].coalescing_group == 2
    assert first[4][0].role == Role.INDEX_KEY and first[4][0].coalescing_group == 5

    # Every guard flipped independently falls back to coalescing_group == 0.
    disabled_cases = [
        dict(max_batch_size=2),
        dict(tp_size=8),
        dict(enable_attention_dp=True),
        dict(cp_size=2),
        dict(is_disagg=True),
        dict(use_fp4=True),
    ]
    for kwargs in disabled_cases:
        res = _make_mgr(**kwargs)._extra_buffers_per_layer(tokens_per_block=64)
        for layer, entries in res.items():
            assert len(entries) == 1 and entries[0].coalescing_group == 0, (kwargs, layer)

    res_128 = enabled._extra_buffers_per_layer(tokens_per_block=128)
    for entries in res_128.values():
        assert len(entries) == 1 and entries[0].coalescing_group == 0

    # Prior call's BufferConfig instances remain untouched.
    assert first[1][0].coalescing_group == 2
    assert first[4][0].coalescing_group == 5


@pytest.mark.cpu_only
def test_tep_hybrid_cache_manager_layer_latents_config_pointers_and_lifecycle(monkeypatch):
    """Verify K31TepHybridCacheManager layer-contiguous FP8 MLA layout:
    - assigns coalescing_group = layer_id + 1 on MLA Role.KEY only (skips KDA & standalone draft),
    - returns offset 0 on MLA layers and delegates non-MLA layers,
    - produces distinct CPU int64 per-layer pointer tables,
    - rejects unequal MLA/INDEX_KEY V2 lifecycles or non-unit converters.
    """
    from dataclasses import dataclass

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.modeling import (
        K31TepHybridCacheManager,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
        KimiK3DSAHybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
    from tensorrt_llm.bindings import DataType

    monkeypatch.setattr(
        KimiK3DSAHybridCacheManager, "_build_cache_config", lambda self, config: config
    )

    @dataclass
    class _FakeCfg:
        layers: list

    def _make_mgr():
        mgr = object.__new__(K31TepHybridCacheManager)
        mgr._k31_native_tables = {}
        mgr._k31_latent_views = {}
        mgr.max_batch_size = 1
        mgr.dtype = DataType.FP8
        mgr.mapping = SimpleNamespace(tp_size=16, cp_size=1, enable_attention_dp=False)
        mgr.tokens_per_block = 64
        mgr.is_disagg = False
        mgr.use_fp4 = False
        mgr.kv_factor = 1
        mgr.pp_layers = [0, 1, 3, 5]
        mgr._attention_local_layers = [1, 3]
        mgr._indexer_layer_ids = frozenset({1, 5})
        mgr._mamba_layer_mask = [True, False, False, False, False, False]
        mgr._unified_draft_layer_specs = {2: None}
        return mgr

    mgr = _make_mgr()
    b0 = SimpleNamespace(role=Role.KEY, coalescing_group=0)
    b1k = SimpleNamespace(role=Role.KEY, coalescing_group=0)
    b1i = SimpleNamespace(role=Role.INDEX_KEY, coalescing_group=2)
    b2 = SimpleNamespace(role=Role.KEY, coalescing_group=0)
    b3k = SimpleNamespace(role=Role.KEY, coalescing_group=0)
    cfg = _FakeCfg(
        layers=[
            SimpleNamespace(layer_id=0, buffers=[b0]),
            SimpleNamespace(layer_id=1, buffers=[b1k, b1i]),
            SimpleNamespace(layer_id=2, buffers=[b2]),
            SimpleNamespace(layer_id=3, buffers=[b3k]),
        ]
    )
    # KVCacheManagerV2._build_cache_config returns config unchanged in base class.
    res = mgr._build_cache_config(cfg)
    assert mgr._k31_layer_latents is True
    assert b0.coalescing_group == 0  # KDA untouched
    assert b2.coalescing_group == 0  # standalone draft untouched
    assert b1k.coalescing_group == 2  # local layer 1 -> 1 + 1
    assert b3k.coalescing_group == 4  # local layer 3 -> 3 + 1
    assert len(res.layers) == 4

    # Offset 0 for MLA layers; distinct CPU int64 pointer tables per layer.
    assert mgr._kv_pool_mapping_offset(1, 0, 100) == 0
    assert mgr._kv_pool_mapping_offset(3, 0, 100) == 0
    t1 = torch.empty((4, 1, 64), dtype=torch.uint8)
    t3 = torch.empty((4, 1, 64), dtype=torch.uint8)
    mgr.get_buffers = lambda global_layer, kv_layout="HND": t1 if global_layer == 1 else t3
    mgr.kv_cache_pool_pointers = torch.zeros((2, 2), dtype=torch.int64)
    mgr.kv_cache_pool_mapping = torch.tensor([[0, 0], [0, 0], [1, 0], [0, 0]], dtype=torch.int32)
    p1 = mgr.k31_latent_pointer_table(1)
    p3 = mgr.k31_latent_pointer_table(3)
    assert p1.device.type == "cpu" and p1.dtype == torch.int64 and p1.shape == (2, 2)
    assert int(p1[0, 0]) == t1.data_ptr() and int(p3[0, 0]) == t3.data_ptr()
    assert int(p1[0, 0]) != int(p3[0, 0])

    # Shared lifecycle & unit converter validation passes when uniform, rejects mismatches.
    unit_conv = SimpleNamespace(scale=1, layer_offset=0, expansion=1)
    mgr.impl = SimpleNamespace(
        get_buffer_group_id=lambda lid, role: 7,
        get_page_index_converter=lambda lid, role: unit_conv,
    )
    mgr._validate_k31_layer_latents_layout()

    # Unequal MLA layer lifecycle (e.g. per-layer max_attention_window) must raise!
    mgr.impl = SimpleNamespace(
        get_buffer_group_id=lambda lid, role: 7 if lid == 1 else 9,
        get_page_index_converter=lambda lid, role: unit_conv,
    )
    with pytest.raises(ValueError, match="share one KV lifecycle"):
        mgr._validate_k31_layer_latents_layout()

    # Non-unit converter scale must raise!
    mgr.impl = SimpleNamespace(
        get_buffer_group_id=lambda lid, role: 7,
        get_page_index_converter=lambda lid, role: SimpleNamespace(
            scale=2, layer_offset=0, expansion=1
        ),
    )
    with pytest.raises(ValueError, match="unit scale"):
        mgr._validate_k31_layer_latents_layout()
