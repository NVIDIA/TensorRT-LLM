# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
from triton_kernels.tensor_details.layout_details import hopper_value
from triton_kernels.tensor_details.layout_details.strided import StridedLayout

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("mx_axis", [-1, -2])
@pytest.mark.parametrize("mma_version", [2, 3])
@pytest.mark.parametrize("provide_out", [False, True])
def test_hopper_fp4_fake_tensor_conversion(
    monkeypatch: pytest.MonkeyPatch, mx_axis: int, mma_version: int, provide_out: bool
) -> None:
    def reject_launch(*args, **kwargs) -> None:
        pytest.fail("Ordinary FakeTensor conversion must not launch Triton kernels")

    for kernel in (
        hopper_value._swizzle_from_strided_kernel,
        hopper_value._unswizzle_to_strided_kernel,
        hopper_value._convert_bits_kernel,
    ):
        monkeypatch.setattr(kernel, "run", reject_launch)

    shape = [64, 128]
    source = StridedLayout().make_transformation(shape, is_fp4=True)
    destination = hopper_value.HopperMXValueLayout(mx_axis, mma_version).make_transformation(
        shape, is_fp4=True
    )
    with FakeTensorMode():
        data = torch.empty(source.storage_shape, dtype=torch.uint8, device="cuda")
        encoded_out = (
            torch.empty(destination.storage_shape, dtype=data.dtype, device=data.device)
            if provide_out
            else None
        )
        encoded = source.convert_data(data, destination, out=encoded_out)
        direct = destination.swizzle_data(data)
        assert is_fake(encoded) and is_fake(direct)
        assert list(encoded.shape) == list(direct.shape) == destination.storage_shape
        assert encoded.dtype == direct.dtype == data.dtype
        assert encoded.device == direct.device == data.device
        if provide_out:
            assert encoded is encoded_out

        decoded_out = torch.empty_like(data) if provide_out else None
        decoded = destination.convert_data(encoded, source, out=decoded_out)
        assert is_fake(decoded)
        assert decoded.shape == data.shape
        assert decoded.dtype == data.dtype
        assert decoded.device == data.device
        if provide_out:
            assert decoded is decoded_out
