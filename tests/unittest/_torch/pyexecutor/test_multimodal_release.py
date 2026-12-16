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

"""Stream lifetime when retired multimodal tensors are destroyed off-thread."""

import weakref

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.multimodal_release import MultimodalDataReleaser


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream lifetime test")
def test_background_release_preserves_pending_h2d_and_recorded_device_reads() -> None:
    host = torch.full((1024,), 17, dtype=torch.float32, pin_memory=True)
    device = torch.full((1024,), 23, dtype=torch.float32, device="cuda")
    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(consumer):
        torch.cuda._sleep(2_000_000_000)
        device_result = device.clone()
        host_result = host.to("cuda", non_blocking=True)
    device.record_stream(consumer)
    refs = [weakref.ref(host), weakref.ref(device)]
    retired = [host, device]
    del host, device

    releaser = MultimodalDataReleaser()
    try:
        releaser.release(retired)
    finally:
        releaser.close()
    assert not retired and all(ref() is None for ref in refs)
    if consumer.query():
        pytest.skip("consumer finished before allocator reuse could be exercised")
    # Try to recycle both allocations while the consumer is still pending.
    host_churn = [torch.full((1024,), 9.0, pin_memory=True) for _ in range(8)]
    device_churn = [torch.full((1024,), 9.0, device="cuda") for _ in range(8)]
    consumer.synchronize()
    torch.testing.assert_close(device_result, torch.full_like(device_result, 23), atol=0, rtol=0)
    torch.testing.assert_close(host_result, torch.full_like(host_result, 17), atol=0, rtol=0)
    assert len(host_churn) == len(device_churn) == 8
