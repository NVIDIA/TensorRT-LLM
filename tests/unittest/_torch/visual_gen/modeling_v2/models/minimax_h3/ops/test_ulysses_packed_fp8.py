# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ulysses_packed_fp8 import (
    ulysses_packed_fp8_all_to_all,
)


def _check_exchange(rank: int, init_method: str, cell_index: int) -> None:
    torch.cuda.set_device(rank)
    spec = ulysses_packed_fp8_all_to_all.CELLS[cell_index].spec
    size, rows, heads, dim = (spec[key] for key in ("size", "rows", "heads", "dim"))
    dist.init_process_group(
        "nccl", rank=rank, world_size=size, init_method=init_method, timeout=timedelta(seconds=90)
    )
    try:
        shape = (size, rows, 3, heads, dim)
        # Exercise every byte code, including signed zeros and NaNs, without quantizing.
        values = torch.arange(size * rows * 3 * heads * dim, device=rank).reshape(shape)
        per_rank = [
            (values + 53 * source).to(torch.uint8).view(torch.float8_e4m3fn)
            for source in range(size)
        ]
        send = per_rank[rank]
        before = send.view(torch.uint8).clone()
        with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as collective:
            actual = ulysses_packed_fp8_all_to_all(send, dist.group.WORLD)
        collective.assert_called_once()
        recv_bytes, send_bytes = collective.call_args.args
        assert recv_bytes.dtype == send_bytes.dtype == torch.uint8
        assert recv_bytes.numel() == send_bytes.numel() == send.numel()
        expected = ulysses_packed_fp8_all_to_all.reference(per_rank, rank)
        for index, (out, ref) in enumerate(zip(actual, expected)):
            assert out.shape == (1, size * rows, heads, dim)
            assert out.dtype == torch.float8_e4m3fn
            assert out.stride()[1:] == (3 * heads * dim, dim, 1)
            assert out.data_ptr() == recv_bytes.data_ptr() + index * heads * dim
            torch.testing.assert_close(out.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(send.view(torch.uint8), before, rtol=0, atol=0)

        # A later exchange must not overwrite views still used by attention.
        saved = tuple(out.view(torch.uint8).clone() for out in actual)
        send.view(torch.uint8).zero_()
        ulysses_packed_fp8_all_to_all(send, dist.group.WORLD)
        for out, snapshot in zip(actual, saved):
            torch.testing.assert_close(out.view(torch.uint8), snapshot, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.no_xdist
@pytest.mark.parametrize("cell_index", range(len(ulysses_packed_fp8_all_to_all.CELLS)))
def test_ulysses_packed_fp8_exchange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell_index: int
) -> None:
    size = ulysses_packed_fp8_all_to_all.CELLS[cell_index].spec["size"]
    if torch.cuda.device_count() < size:
        pytest.skip(f"Packed Ulysses exchange needs {size} GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(
        _check_exchange,
        args=((tmp_path / "rendezvous").as_uri(), cell_index),
        nprocs=size,
    )


@pytest.mark.cpu_only
def test_ulysses_packed_fp8_rejects_invalid_send(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    valid = torch.empty(2, 3, 3, 2, 8, dtype=torch.float8_e4m3fn)
    invalid = (
        (valid[0], "shape"),
        (valid[:1], "shape"),
        (valid[:, :, :2], "shape"),
        (valid.view(torch.uint8), "float8_e4m3fn"),
        (valid[..., ::2], "contiguous"),
    )
    with (
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist, "all_to_all_single") as collective,
    ):
        for send, message in invalid:
            with pytest.raises(ValueError, match=message):
                ulysses_packed_fp8_all_to_all(send, dist.group.WORLD)
        collective.assert_not_called()
