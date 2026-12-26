# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's trunk weight reader (``_read_unquantized``) and its MLA input-projection packing
(``_pack_mla_hidden_projection``), on synthetic checkpoint tensors and stand-in layers.

The target loads BF16 / FP32 attention, MLP, LM head and router weights. A trunk tensor of any other dtype carries a
quantization scale (or is not a weight the target knows how to cast) that the copy into the model would drop, so
the load rejects it by name instead of casting it.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

pytestmark = pytest.mark.cpu_only

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    weights,
)

_KEY = "language_model.model.layers.3.self_attn.o_proj.weight"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_read_unquantized_accepts_bf16_and_fp32(dtype: torch.dtype) -> None:
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(dtype)
    got = weights._read_unquantized({_KEY: tensor}, _KEY)
    assert got.dtype == dtype
    assert torch.equal(got, tensor)


@pytest.mark.parametrize(
    "dtype",
    [torch.float8_e4m3fn, torch.float8_e5m2, torch.float16, torch.int8],
    ids=["fp8-e4m3", "fp8-e5m2", "fp16", "int8"],
)
def test_read_unquantized_rejects_other_dtypes_with_the_key_named(dtype: torch.dtype) -> None:
    tensor = torch.zeros(3, 4, dtype=torch.float32).to(dtype)
    with pytest.raises(ValueError, match=_KEY.replace(".", r"\.")):
        weights._read_unquantized({_KEY: tensor}, _KEY)


def test_read_unquantized_materializes_a_lazy_slice() -> None:
    class _Lazy:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        def __getitem__(self, index):
            return self.tensor[index]

    tensor = torch.ones(2, 2, dtype=torch.bfloat16)
    assert torch.equal(weights._read_unquantized({_KEY: _Lazy(tensor)}, _KEY), tensor)
    quantized = torch.zeros(2, 2, dtype=torch.float32).to(torch.float8_e5m2)
    with pytest.raises(ValueError, match="float8_e5m2"):
        weights._read_unquantized({_KEY: _Lazy(quantized)}, _KEY)


class _Weight:
    """A parameter stand-in: ``data`` is replaceable and ``dtype`` follows it, as on ``torch.nn.Parameter``."""

    def __init__(self, data: torch.Tensor) -> None:
        self.data = data

    @property
    def dtype(self) -> torch.dtype:
        return self.data.dtype


class _Calls:
    """Records the order of the calls the packing step makes on the stand-in indexer and on the packer."""

    def __init__(self) -> None:
        self.order: list[str] = []


def _attention(calls: _Calls, dtype: torch.dtype):
    """A stand-in MLA layer whose engine indexer holds ``wk`` and ``weights_proj`` in ``dtype``."""

    def linear(rows: int):
        values = (torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4) / 8).to(
            torch.bfloat16
        )
        return types.SimpleNamespace(weight=_Weight(values.to(dtype)))

    indexer = types.SimpleNamespace(
        wk=linear(2),
        weights_proj=linear(3),
        cache_derived_state=lambda: calls.order.append("cache_derived_state"),
    )
    return types.SimpleNamespace(mqa=types.SimpleNamespace(indexer=indexer))


@pytest.fixture
def packer(monkeypatch):
    calls = _Calls()

    def fake_pack(attn) -> bool:
        calls.order.append("pack")
        return True

    monkeypatch.setattr(weights, "pack_dsa_hidden_projection", fake_pack)
    return calls


def test_pack_casts_the_engine_indexer_to_bf16_before_packing(packer) -> None:
    attn = _attention(packer, torch.float32)
    before = {n: getattr(attn.mqa.indexer, n).weight.data.clone() for n in ("wk", "weights_proj")}
    assert weights._pack_mla_hidden_projection(attn) is True
    indexer = attn.mqa.indexer
    for name, fp32 in before.items():
        got = getattr(indexer, name).weight.data
        assert got.dtype == torch.bfloat16
        # The fp32 values are BF16 values, so the cast loses nothing.
        assert torch.equal(got.float(), fp32)
    assert indexer._indexer_bf16 is True
    # The indexer rebuilds its derived state from the BF16 weights before the packed GEMM takes views of them.
    assert packer.order == ["cache_derived_state", "pack"]


def test_pack_keeps_a_bf16_indexer_weight_in_place(packer) -> None:
    attn = _attention(packer, torch.bfloat16)
    wk = attn.mqa.indexer.wk.weight.data
    assert weights._pack_mla_hidden_projection(attn) is True
    assert attn.mqa.indexer.wk.weight.data is wk
    assert attn.mqa.indexer._indexer_bf16 is True


@pytest.mark.parametrize("missing", ["mqa", "indexer", "wk"])
def test_pack_skips_a_layer_without_an_engine_indexer(packer, missing: str) -> None:
    attn = _attention(packer, torch.float32)
    if missing == "mqa":
        attn = types.SimpleNamespace()
    elif missing == "indexer":
        attn.mqa.indexer = None
    else:
        attn.mqa.indexer.wk = None
    assert weights._pack_mla_hidden_projection(attn) is False
    assert packer.order == []


_DOWN = "language_model.model.layers.3.mlp.shared_experts.down_proj.weight"


def _shard_down(src: torch.Tensor, param: torch.Tensor, rank: int) -> torch.Tensor:
    return weights._shard_head_major_param(
        _DOWN,
        src,
        torch.nn.Parameter(param, requires_grad=False),
        kda_tp_size=1,
        kda_tp_rank=0,
        model_tp_rank=rank,
    )


@pytest.mark.parametrize("rank", [1, 5])
def test_down_proj_takes_the_ranks_column_slice_of_a_divisible_split(rank: int) -> None:
    """A checkpoint input dim of 8 columns on a parameter of 2 columns is a 4-way split: rank 5 repeats rank 1's
    slice, because a subgroup smaller than the model's TP size repeats the shard index."""
    src = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)
    got = _shard_down(src, torch.empty(3, 2), rank)
    first = (rank % 4) * 2
    assert torch.equal(got, src[:, first : first + 2])


def test_down_proj_rejects_an_input_dim_the_parameter_does_not_divide() -> None:
    """A checkpoint input dim that the parameter's does not divide has no whole-column split: the load names the
    tensor and both dims instead of slicing a wrong width."""
    with pytest.raises(ValueError, match=r"shared_experts\.down_proj.*8.*not divisible by.*3"):
        _shard_down(torch.zeros(4, 8), torch.empty(4, 3), 0)
