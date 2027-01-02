# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A weight update must keep the storage of the FP8 scales, because captured CUDA graphs hold its address."""

import pytest
import torch

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The loaders copy shards to the GPU")
@pytest.mark.parametrize(
    "algo, scale_shape",
    [
        (QuantAlgo.FP8, ()),
        (QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN, (128,)),
        (QuantAlgo.FP8_BLOCK_SCALES, (1, 1)),
    ],
)
def test_refit_updates_inv_input_scale_in_place(algo, scale_shape):
    linear = Linear(128, 128, bias=False, quant_config=QuantConfig(quant_algo=algo)).cuda()
    pointers = set()
    for input_scale in (0.5, 0.25):
        linear.load_weights(
            [
                {
                    "weight": torch.zeros(128, 128, dtype=torch.float8_e4m3fn),
                    "weight_scale": torch.ones(scale_shape),
                    "input_scale": torch.tensor(input_scale),
                }
            ]
        )
        assert linear.inv_input_scale.item() == 1 / input_scale
        pointers.add(linear.inv_input_scale.data_ptr())
    assert len(pointers) == 1
