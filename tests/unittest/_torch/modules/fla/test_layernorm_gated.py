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

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modules.fla.layernorm_gated import (
    _layer_norm_fwd,
    layernorm_fn,
)


def _norm_gated_ref(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, is_rms_norm=False):
    dtype = x.dtype
    m, n = x.shape
    gs = n if group_size is None else group_size
    ngroups = n // gs
    xf = x.float()
    zf = z.float() if z is not None else None
    if zf is not None and not norm_before_gate:
        xf = xf * F.silu(zf)
    xg = xf.view(m, ngroups, gs)
    if is_rms_norm:
        rstd = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_hat = (xg * rstd).view(m, n)
    else:
        mean = xg.mean(dim=-1, keepdim=True)
        var = (xg - mean).pow(2).mean(dim=-1, keepdim=True)
        x_hat = ((xg - mean) * torch.rsqrt(var + eps)).view(m, n)
    out = x_hat * weight.float()
    if bias is not None:
        out = out + bias.float()
    if zf is not None and norm_before_gate:
        out = out * F.silu(zf)
    return out.to(dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "m,n,group_size",
    [
        (0, 256, 128),
        (1, 128, 128),
        (15, 256, 128),
        (17, 2048, 128),
        (257, 1536, 96),
        (512, 4096, 128),
        (513, 4096, 256),
        (128, 1024, 512),
    ],
)
@pytest.mark.parametrize("is_rms_norm", [True, False])
@pytest.mark.parametrize("has_z,norm_before_gate", [(False, True), (True, True), (True, False)])
def test_fla_layernorm_gated_packed_and_fallback(
    dtype, m, n, group_size, is_rms_norm, has_z, norm_before_gate
):
    torch.manual_seed(0)
    x = torch.randn((m, n), device="cuda", dtype=dtype)
    w = torch.randn((n,), device="cuda", dtype=dtype)
    b = None if is_rms_norm else torch.randn((n,), device="cuda", dtype=dtype)
    z = torch.randn((m, n), device="cuda", dtype=dtype) if has_z else None
    eps = 1e-6

    out = layernorm_fn(
        x,
        w,
        b,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )
    if m == 0:
        assert out.shape == (0, n)
        assert out.dtype == dtype
        return

    ref = _norm_gated_ref(
        x,
        w,
        b,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )
    atol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m,n,group_size", [(1, 128, 128), (513, 2048, 128), (128, 1024, 512)])
@pytest.mark.parametrize("is_rms_norm", [True, False])
def test_fla_layernorm_gated_store_stats_contract(m, n, group_size, is_rms_norm):
    torch.manual_seed(1)
    x = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n,), device="cuda", dtype=torch.bfloat16)
    b = None if is_rms_norm else torch.randn((n,), device="cuda", dtype=torch.bfloat16)
    eps = 1e-6

    out_no_stats, mean_none, rstd_none = _layer_norm_fwd(
        x, w, b, eps, group_size=group_size, is_rms_norm=is_rms_norm, store_stats=False
    )
    assert mean_none is None
    assert rstd_none is None

    out_stats, mean, rstd = _layer_norm_fwd(
        x, w, b, eps, group_size=group_size, is_rms_norm=is_rms_norm, store_stats=True
    )
    torch.testing.assert_close(out_no_stats, out_stats, atol=0, rtol=0)
    ngroups = n // group_size
    assert rstd is not None and rstd.shape == (ngroups * m,)

    xg = x.float().view(m, ngroups, group_size)
    if is_rms_norm:
        assert mean is None
        expected_rstd = torch.rsqrt(xg.pow(2).mean(dim=-1) + eps).transpose(0, 1).reshape(-1)
    else:
        assert mean is not None and mean.shape == (ngroups * m,)
        expected_mean = xg.mean(dim=-1)
        expected_rstd = torch.rsqrt(
            (xg - expected_mean.unsqueeze(-1)).pow(2).mean(dim=-1) + eps
        ).transpose(0, 1).reshape(-1)
        torch.testing.assert_close(mean, expected_mean.transpose(0, 1).reshape(-1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rstd, expected_rstd, atol=1e-4, rtol=1e-4)
