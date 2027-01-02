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

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.distributed.initialization import init_torch_distributed
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.ulysses_ce_exchange import (
    ulysses_ce_exchange,
)
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    # Every output row depends on both ranks' V rows, and weights expose row permutations.
    seq_dim = 1 if q.shape[1] == kwargs["seq_len"] else 2
    weights = torch.arange(1, kwargs["seq_len"] + 1, device=v.device, dtype=torch.float32)
    shape = [1] * v.ndim
    shape[seq_dim] = kwargs["seq_len"]
    context = (v.float() * weights.view(shape)).mean(dim=seq_dim, keepdim=True).to(v.dtype)
    return q + k + context


def _run_cell(rank: int, world_size: int, rendezvous: str, spec: dict[str, Any]) -> None:
    torch.cuda.set_device(rank)
    init_torch_distributed(
        backend="nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    exchange = HeadChunkedUlysses(dist.group.WORLD, torch.device("cuda", rank))
    try:
        exchange.prepare()
        assert exchange.transport is not None
        shape = (1, spec["rows"], world_size * spec["local_heads"], spec["dim"])
        groups = spec["groups"]
        outputs = []
        for heads_first in (False, True):
            generator = torch.Generator(device="cuda").manual_seed(71 + rank + heads_first)
            q, k, v = [
                torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                for _ in range(3)
            ]
            v.add_(8 * rank)
            per_rank = []
            for tensor in (q, k, v):
                gathered = [torch.empty_like(tensor) for _ in range(world_size)]
                dist.all_gather(gathered, tensor)
                per_rank.append(gathered)
            with torch.inference_mode():
                transport = exchange.acquire(q, groups, capturing=False)
                assert transport is not None
                try:
                    ulysses_ce_exchange.is_valid(
                        transport, q, k, v, groups, _attention, heads_first=heads_first
                    )
                    actual = ulysses_ce_exchange(
                        transport, q, k, v, groups, _attention, heads_first=heads_first
                    )
                finally:
                    exchange.finish(capturing=False)
            expected = ulysses_ce_exchange.reference(
                list(zip(*per_rank)), rank, groups, _attention, heads_first=heads_first
            )
            outputs.append((actual, expected))
        # The second invocation reuses the transport; the first result must remain owned.
        for actual, expected in outputs:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        exchange.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("cell", ulysses_ce_exchange.CELLS, ids=lambda cell: cell.why)
def test_ulysses_ce_exchange(cell: Cell, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA GPUs")
    devices = [torch.cuda.get_device_properties(rank) for rank in range(2)]
    gpu_specs = {(device.major, device.minor, device.multi_processor_count) for device in devices}
    if len(gpu_specs) != 1 or (devices[0].major, devices[0].minor) not in ((10, 0), (10, 3)):
        pytest.skip("requires two matching SM100 or SM103 GPUs")
    member_ids = [str(device.uuid) for device in devices]
    for rank in range(2):
        with torch.cuda.device(rank):
            reason = _peer_atomics_error(member_ids)
        if reason.startswith("native peer atomics unavailable"):
            pytest.skip(reason)
        assert not reason, reason
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_run_cell, args=(2, rendezvous, dict(cell.spec)), nprocs=2)
