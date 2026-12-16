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
from threading import Timer

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.multimodal_release import MultimodalDataReleaser


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream lifetime test")
def test_background_release_preserves_pending_h2d_and_recorded_device_reads() -> None:
    from cuda.bindings import driver

    host = torch.full((1024,), 17, dtype=torch.float32, pin_memory=True)
    device = torch.full((1024,), 23, dtype=torch.float32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    device_result = torch.empty_like(device)
    host_result = torch.empty_like(device)
    # Warm the allocators before blocking the stream. A fresh cudaMalloc or
    # cudaHostAlloc during churn could itself wait for the pending copies.
    host_churn = [torch.empty_like(host, pin_memory=True) for _ in range(8)]
    device_churn = [torch.empty_like(device) for _ in range(8)]
    del host_churn, device_churn
    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    (error,) = driver.cuStreamWaitValue32(
        driver.CUstream(consumer.cuda_stream),
        driver.CUdeviceptr(flag.data_ptr()),
        1,
        driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
    )
    if error == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
        pytest.skip("device does not support stream waits on a host flag")
    assert error == driver.CUresult.CUDA_SUCCESS

    # A synchronous release must fail the test, without hanging the GPU.
    watchdog = Timer(15, flag.numpy().fill, args=(1,))
    watchdog.start()
    try:
        with torch.cuda.stream(consumer):
            device_result.copy_(device)
            host_result.copy_(host, non_blocking=True)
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
        assert not consumer.query(), "release waited for the consumer stream"
        host_churn = [torch.full((1024,), 9.0, pin_memory=True) for _ in range(8)]
        device_churn = [torch.full((1024,), 9.0, device="cuda") for _ in range(8)]
    finally:
        watchdog.cancel()
        watchdog.join()
        timed_out = flag.item() != 0
        flag.fill_(1)
        consumer.synchronize()
    assert not timed_out, "the consumer stream watchdog expired"
    torch.testing.assert_close(device_result, torch.full_like(device_result, 23), atol=0, rtol=0)
    torch.testing.assert_close(host_result, torch.full_like(host_result, 17), atol=0, rtol=0)
    assert len(host_churn) == len(device_churn) == 8
