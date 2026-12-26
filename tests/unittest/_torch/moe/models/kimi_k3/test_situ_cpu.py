# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Kimi K3 SiTU activation IDs, tensor parallel padding and streamed expert loading on the CPU."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.utils import ActType_TrtllmGen

_TP_HIDDEN = 3584
_TP_INTERMEDIATE = 3072


@pytest.mark.cpu_only
def test_act_type_enum_values_stable() -> None:
    assert int(ActType_TrtllmGen.SwiGlu) == 0
    assert int(ActType_TrtllmGen.Relu2) == 1
    assert int(ActType_TrtllmGen.Silu) == 2
    assert int(ActType_TrtllmGen.SiTu) == 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("group_size", [32, 16], ids=["mxfp4", "nvfp4"])
def test_tp16_logical_shard_is_padded_locally(group_size: int) -> None:
    """TP16 owns 192 logical values but stores a 256-wide kernel tile."""
    from tensorrt_llm._torch.moe.fused_moe.quantization import (
        NVFP4TRTLLMGenFusedMoEMethod,
        W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod,
    )

    module = SimpleNamespace(
        intermediate_size=_TP_INTERMEDIATE,
        intermediate_size_per_partition=_TP_INTERMEDIATE // 16,
        tp_size=16,
        tp_rank=15,
    )
    if group_size == 16:
        method = NVFP4TRTLLMGenFusedMoEMethod()
        method.weight_alignment, method.input_hidden_alignment = method.resolve_alignments(
            _TP_HIDDEN, module.intermediate_size_per_partition
        )
        assert method.weight_alignment == 128
    else:
        method = W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod()
    assert method._uses_logical_tp_sharding(module)

    # FC1 stores rows. FC2 packs two weights per byte and one scale per group.
    for dim, packing in ((0, 1), (1, 2), (1, group_size)):
        width = _TP_INTERMEDIATE // packing
        shape = (width, 2) if dim == 0 else (2, width)
        # A period of 256 can give different ranks identical input bytes.
        source = torch.arange(2 * width).remainder(251).to(torch.uint8).reshape(shape)
        dst_shape = torch.Size((256, 2) if dim == 0 else (2, 256 // packing))
        shard = method._load_logical_tp_shard(
            module, source, dst_shape, dim, packing, torch.device("cpu")
        )
        expected = torch.zeros(dst_shape, dtype=source.dtype)
        expected.narrow(dim, 0, 192 // packing).copy_(source.chunk(16, dim=dim)[15])
        torch.testing.assert_close(shard, expected, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_megamoe_streamed_coverage_survives_per_expert_drain() -> None:
    """MegaMoE's coverage check must not be defeated by draining the stashes.

    ``finalize_streamed_expert`` drains each slot's staged w3_w1 halves as soon
    as it lands, so the second copy of the routed-expert weights stays bounded
    by the experts in flight. That is what makes EP8 fit: at EP16 the unbounded
    staging survived on 56 rank-local experts, at EP8 it is 112 and the DEP8
    disagg gen worker OOM'd inside setup_engine with the whole card free
    beforehand.

    The drain was previously blocked because ``_streamed_coverage`` decided
    which slots a load had populated by COUNTING staged dict entries -- so
    draining would report 0/N and turn a complete load into a spurious
    "partially covered" error. This asserts the two are now disentangled:
    coverage comes from ``_streamed_expert_slots`` for a streamed load, which
    records the same fact and survives draining.

    Pure bookkeeping, so it needs no GPU and no EP rendezvous.
    """
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod

    n_slots = 4
    method = NVFP4MegaMoECuteDslMethod.__new__(NVFP4MegaMoECuteDslMethod)

    def _fake_module() -> SimpleNamespace:
        m = SimpleNamespace()
        m.w3_w1_weight = SimpleNamespace(data=torch.zeros(n_slots, 8, 4, dtype=torch.uint8))
        m.w3_w1_weight_scale = SimpleNamespace(data=torch.zeros(n_slots, 8, 4, dtype=torch.uint8))
        m.w2_weight = SimpleNamespace(data=torch.zeros(n_slots, 4, 4, dtype=torch.uint8))
        m.w2_weight_scale = SimpleNamespace(data=torch.zeros(n_slots, 4, 4, dtype=torch.uint8))
        # w2 is written through directly; its coverage is row-pointer based and
        # is unaffected by this change. Mark every row covered.
        m._streamed_w2_covered = {m.w2_weight.data[i].data_ptr() for i in range(n_slots)}
        m._streamed_w2_scale_covered = {
            m.w2_weight_scale.data[i].data_ptr() for i in range(n_slots)
        }
        return m

    # ---- streamed load, stashes fully drained: must report FULL coverage.
    drained = _fake_module()
    drained.tmp_cutlass_w3_w1_weights = {}
    drained.tmp_cutlass_w3_w1_weight_scales = {}
    drained._streamed_expert_slots = set(range(n_slots))
    cov = method._streamed_coverage(drained)
    assert cov == {
        "w3_w1_weight": n_slots,
        "w3_w1_weight_scale": n_slots,
        "w2_weight": n_slots,
        "w2_weight_scale": n_slots,
    }, f"drained streamed load must read as fully covered, got {cov}"

    # ---- a genuinely partial streamed load must still read as partial, so the
    # drain does not turn the check into a rubber stamp.
    partial = _fake_module()
    partial.tmp_cutlass_w3_w1_weights = {}
    partial.tmp_cutlass_w3_w1_weight_scales = {}
    partial._streamed_expert_slots = {0, 1}
    cov = method._streamed_coverage(partial)
    assert cov["w3_w1_weight"] == 2 and cov["w3_w1_weight_scale"] == 2, cov

    # ---- whole-checkpoint load (never streams, never drains): the stash count
    # is still the source of truth, and a half-staged entry still does not count.
    whole = _fake_module()
    whole._streamed_expert_slots = set()
    wbase = whole.w3_w1_weight.data.storage().data_ptr()
    sbase = whole.w3_w1_weight_scale.data.storage().data_ptr()
    whole.tmp_cutlass_w3_w1_weights = {
        (wbase, i): {"w1": 1, "w3": 1, "dst": None} for i in range(n_slots)
    }
    whole.tmp_cutlass_w3_w1_weight_scales = {
        (sbase, i): {"w1": 1, "w3": 1, "dst": None} for i in range(n_slots - 1)
    }
    whole.tmp_cutlass_w3_w1_weight_scales[(sbase, n_slots - 1)] = {"w1": 1, "dst": None}
    cov = method._streamed_coverage(whole)
    assert cov["w3_w1_weight"] == n_slots, cov
    assert cov["w3_w1_weight_scale"] == n_slots - 1, (
        "a stash entry missing its w3 half must not count as covered",
        cov,
    )


@pytest.mark.cpu_only
def test_megamoe_overrides_finalize_streamed_expert() -> None:
    """MegaMoE must actually drain, and must not interleave when it does.

    Two things a reader could get wrong by copying the Cutlass sibling: it is a
    SIBLING, not a parent, so nothing is inherited; and its scale resolver must
    NOT call block_scale_interleave -- MegaMoE's kernel does its own 16-atom
    gate/up interleave and to_blocked swizzle in _build_mega_format_weights, so
    interleaving here would apply it twice.
    """
    import inspect

    from tensorrt_llm._torch.moe.fused_moe.quantization import (
        NVFP4CutlassFusedMoEMethod,
        NVFP4FusedMoEMethod,
    )
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4MegaMoECuteDslMethod as MegaMoE

    assert not issubclass(MegaMoE, NVFP4CutlassFusedMoEMethod), (
        "MegaMoE is a sibling of the Cutlass method, not a child; if this ever "
        "changes, re-check which staging behaviour it inherits"
    )
    assert issubclass(MegaMoE, NVFP4FusedMoEMethod)
    assert "_finalize_staged_w3_w1_expert" in NVFP4FusedMoEMethod.__dict__

    for name in (
        "finalize_streamed_expert",
        "_resolve_staged_w3_w1_weight",
        "_resolve_staged_w3_w1_weight_scale",
    ):
        assert name in MegaMoE.__dict__, f"MegaMoE must define its own {name}"

    for method in (NVFP4CutlassFusedMoEMethod, MegaMoE):
        finalize_src = inspect.getsource(method.finalize_streamed_expert)
        assert "self._finalize_staged_w3_w1_expert" in finalize_src, (
            f"{method.__name__} must delegate staged draining to the shared helper"
        )

    scale_src = inspect.getsource(MegaMoE._resolve_staged_w3_w1_weight_scale)
    assert "_interleave_w3_w1_weight_scale" not in scale_src, (
        "MegaMoE's scale resolver must not interleave; the kernel does that itself"
    )
    # The Cutlass sibling's does, which is what makes the distinction load-bearing.
    assert "_interleave_w3_w1_weight_scale" in inspect.getsource(
        NVFP4CutlassFusedMoEMethod._resolve_staged_w3_w1_weight_scale
    )
