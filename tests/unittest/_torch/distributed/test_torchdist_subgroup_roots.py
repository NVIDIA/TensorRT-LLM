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
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.distributed.communicator import TorchDist

pytestmark = pytest.mark.cpu_only
_TIMEOUT = datetime.timedelta(seconds=30)


def _subgroup_for_rank(rank, memberships):
    groups = [(dist.new_group(members, timeout=_TIMEOUT), members) for members in memberships]
    return next((group, members) for group, members in groups if rank in members)


def _check_cuda_object_roots(comm, group, global_root):
    class NoModelGroups:
        def __getattr__(self, name):
            raise AssertionError(f"CUDA object collective accessed mapping.{name}")

    def capture_root(obj, pg, root):
        assert pg is group
        return root

    comm.mapping = NoModelGroups()
    comm._cuda_obj_pgs = dict.fromkeys(("tp", "pp", "cp"), group)
    with (
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.multiple(comm, _cuda_broadcast_object=capture_root, _cuda_gather_object=capture_root),
    ):
        assert comm.tp_broadcast("payload", root=1) == global_root
        assert comm.pp_broadcast("payload", root=1) == global_root
        assert comm.cp_broadcast("payload", root=1) == global_root
        assert comm.tp_gather("payload", dst=1) == global_root
        assert comm.pp_gather("payload", dst=1) == global_root


def _plain(value):
    # Keep the kind and dtype, so a tensor that comes back as a list fails.
    if isinstance(value, torch.Tensor):
        return ("tensor", str(value.dtype), value.tolist())
    return value


def _check_allgather(comm, rank):
    """allgather enters one collective on every rank, so ranks may pass
    payloads that differ in kind or shape, as with MPIDist.allgather."""
    comm._cuda_obj_pgs = {}
    comm.mapping = SimpleNamespace(world_size=4)
    mixed = [torch.tensor([1, 2]), None, {"rank": 2}, torch.arange(5)]
    assert [_plain(v) for v in comm.allgather(mixed[rank])] == [_plain(v) for v in mixed]
    same = [torch.arange(3) + 10 * r for r in range(4)]
    assert [_plain(v) for v in comm.allgather(same[rank])] == [_plain(v) for v in same]

    # With a CUDA object group, tensors go through the object path too.
    def capture(obj, pg):
        return [("cuda", obj, pg)]

    group = object()
    comm._cuda_obj_pgs = {"world": group}
    payload = torch.arange(3)
    with (
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(comm, "_cuda_allgather_object", capture),
        patch.object(dist, "all_gather_object", side_effect=AssertionError("CPU path used")),
    ):
        assert comm.allgather(payload) == [("cuda", payload, group)]


def _check_subgroups(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=_TIMEOUT,
    )
    try:
        rows, row_ranks = _subgroup_for_rank(rank, ([0, 1], [2, 3]))
        cols, col_ranks = _subgroup_for_rank(rank, ([0, 2], [1, 3]))
        comm = TorchDist.__new__(TorchDist)
        _check_cuda_object_roots(comm, cols, col_ranks[1])
        comm._cuda_obj_pgs = {}
        comm.mapping = SimpleNamespace(tp_group_pg=rows, pp_group_pg=cols)

        for root in (0, 1):
            for group, members in (("tp", row_ranks), ("pp", col_ranks)):
                broadcast = getattr(comm, f"{group}_broadcast")
                gather = getattr(comm, f"{group}_gather")
                assert broadcast(torch.tensor(rank), root=root).item() == members[root]
                assert broadcast({"rank": rank}, root=root) == {"rank": members[root]}
                tensors = gather(torch.tensor(rank), dst=root)
                objects = gather({"rank": rank}, dst=root)
                if rank == members[root]:
                    assert [tensor.item() for tensor in tensors] == members
                    assert objects == [{"rank": r} for r in members]
                else:
                    assert tensors is None
                    assert objects is None

        # A 2x2 TP/CP mesh first broadcasts down the columns, then along the rows.
        comm.mapping = SimpleNamespace(tp_size=2, cp_size=2, tp_group_pg=cols, cp_group_pg=rows)
        for root, source_rank in ((0, 0), (1, 3)):
            assert comm.cp_broadcast(torch.tensor(rank), root=root).item() == row_ranks[root]
            assert comm.cp_broadcast({"rank": rank}, root=root) == {"rank": row_ranks[root]}
            assert comm.tp_cp_broadcast_int64([rank], root=root).tolist() == [source_rank]

        _check_allgather(comm, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_subgroup_broadcast_and_gather_use_local_roots(tmp_path):
    mp.spawn(_check_subgroups, args=((tmp_path / "gloo").as_uri(),), nprocs=4)
