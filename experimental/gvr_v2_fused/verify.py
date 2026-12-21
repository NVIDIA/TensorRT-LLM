# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check GVR_V2_Fused dispatch and recovery with exactly representable scores."""

import torch
from tllm_gvr_v2_fused import prefill_topk


def check(rows: int, keys: int) -> None:
    """Use two equal E2M1 nibbles per byte and unit UE8M0 scale factors."""
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(73)
    q = torch.full((rows, 32, 64), 0x22, device=device, dtype=torch.int8)
    query_scales = torch.full((rows, 32), 0x7F7F7F7F, device=device, dtype=torch.int32)
    weights = torch.full((rows, 32), 1 / 4096, device=device, dtype=torch.float32)
    key_scales = torch.full((keys,), 0x7F7F7F7F, device=device, dtype=torch.int32)
    key = torch.randint(0, 2, (keys, 64), device=device, dtype=torch.int8, generator=rng) * 0x22
    ends = keys - (rows - torch.arange(rows, device=device, dtype=torch.int32)) // 2
    ends[:3] = torch.tensor([0, 1, 511], device=device, dtype=torch.int32)
    ids = prefill_topk(q, query_scales, weights, key, key_scales, ends)
    assert ids.shape == (rows, 512) and ids.dtype == torch.int32
    # Every query component is one. Each nonzero byte contributes two per head.
    scores = (key != 0).sum(dim=1).float() / 64
    masked = scores.expand(rows, keys).masked_fill(
        torch.arange(keys, device=device)[None, :] >= ends[:, None], -torch.inf
    )
    selected = scores[ids.long().clamp_min(0)].masked_fill(ids < 0, -torch.inf)
    ordered = ids.sort(dim=1).values
    assert ((ids >= -1) & (ids < ends[:, None])).all()
    assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
    torch.testing.assert_close((ids >= 0).sum(1).int(), ends.clamp_max(512))
    torch.testing.assert_close(
        selected.sort(descending=True).values, masked.topk(512).values, atol=0, rtol=0
    )
    print(f"Passed M={rows}, N={keys}")


if __name__ == "__main__":
    check(49, 16639)
    check(2048, 16384)
    check(52, 8192)
    check(8192, 16384)
    check(97, 98304)
    check(61, 393217)
