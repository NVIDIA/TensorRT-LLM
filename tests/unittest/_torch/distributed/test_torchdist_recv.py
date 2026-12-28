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
import datetime

import numpy as np
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.distributed.communicator import TorchDist

pytestmark = pytest.mark.cpu_only


def _exchange(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        comm = TorchDist.__new__(TorchDist)
        values = np.arange(4, dtype=np.int64)
        backing = np.full(8, -1, dtype=values.dtype)
        for tag, view in enumerate((backing[:4], backing[::-2], backing[3:2:-1]), start=1):
            payload = values[: view.size]
            if rank == 0:
                comm.isend(payload, dest=1, tag=tag).wait()
            else:
                backing.fill(-1)
                result = comm.recv(view, src=0, tag=tag)
                np.testing.assert_array_equal(view, payload)
                assert result is view
                assert np.count_nonzero(backing == -1) == backing.size - view.size
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_recv_updates_caller_buffer(tmp_path):
    mp.spawn(_exchange, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def test_recv_rejects_read_only_buffer():
    buf = np.zeros(4, dtype=np.int64)
    buf.flags.writeable = False
    comm = TorchDist.__new__(TorchDist)
    with pytest.raises(ValueError, match="writable"):
        comm.recv(buf, src=0)
