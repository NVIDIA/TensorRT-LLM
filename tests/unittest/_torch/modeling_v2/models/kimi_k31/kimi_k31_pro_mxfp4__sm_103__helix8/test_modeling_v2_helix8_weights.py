# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's trunk weight reader (``_read_unquantized``), on synthetic checkpoint tensors.

The target loads BF16 / FP32 attention, MLP, LM head and router weights. A trunk tensor of any other dtype carries a
quantization scale (or is not a weight the target knows how to cast) that the copy into the model would drop, so
the load rejects it by name instead of casting it.
"""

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
