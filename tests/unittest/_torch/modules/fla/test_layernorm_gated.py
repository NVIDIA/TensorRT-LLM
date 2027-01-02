# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from tensorrt_llm._torch.modules.fla import layernorm_gated as lg


@pytest.mark.parametrize("width,group_size,rms", [(1152, 1152, False), (254, 127, True)])
def test_inference_skips_stats(monkeypatch, width, group_size, rms):
    rows = 3
    x = torch.randn((rows, width * 2), device="cuda", dtype=torch.bfloat16)[:, :width]
    w = torch.randn_like(x[0])
    b = None if rms else torch.randn_like(w)
    eps = 1e-6
    kwargs = dict(group_size=group_size, is_rms_norm=rms)
    expected, mean, rstd = lg._layer_norm_fwd(x, w, b, eps, **kwargs)

    groups = x.float().reshape(rows, -1, group_size)
    if rms:
        assert mean is None
    else:
        ref_mean = groups.mean(dim=-1)
        torch.testing.assert_close(mean, ref_mean.T.flatten())
        groups = groups - ref_mean.unsqueeze(-1)
    ref_rstd = torch.rsqrt(groups.square().mean(dim=-1) + eps)
    torch.testing.assert_close(rstd, ref_rstd.T.flatten())

    forward = lg._layer_norm_fwd
    calls = []

    def record_stats(*args, **kwargs):
        result = forward(*args, **kwargs)
        calls.append(result[1:])
        return result

    monkeypatch.setattr(lg, "_layer_norm_fwd", record_stats)
    actual = lg.layernorm_fn(x, w, b, eps=eps, **kwargs)
    assert calls == [(None, None)]
    ref = (groups * ref_rstd.unsqueeze(-1)).reshape_as(x) * w.float()
    if b is not None:
        ref = ref + b.float()
    torch.testing.assert_close(actual, ref.to(x.dtype))
    torch.testing.assert_close(expected, ref.to(x.dtype))


def test_empty_layer_norm():
    x = torch.empty((0, 128), device="cuda")
    w = torch.ones(128, device="cuda")
    y, mean, rstd = lg._layer_norm_fwd(x, w, None, 1e-6)
    assert y.shape == x.shape
    assert mean.shape == rstd.shape == (0,)
    assert lg.layernorm_fn(x, w, None).shape == x.shape
    with pytest.raises(RuntimeError, match="feature dim"):
        lg._layer_norm_fwd(x.new_empty((0, 32768)), w.new_empty(32768), None, 1e-6)
