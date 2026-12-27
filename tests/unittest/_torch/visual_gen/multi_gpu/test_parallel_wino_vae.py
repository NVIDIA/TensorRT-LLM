# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU tests for the spatially sharded WinoVae (``ParallelWinoVae``).

The sharded model must reproduce the single-GPU WinoVae: the fused norm / frame-buffer /
Winograd paths exchange halo lines instead of recomputing the borders.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_parallel_wino_vae.py -v
"""

import os

os.environ["TLLM_DISABLE_MPI"] = "1"

from contextlib import contextmanager
from typing import Callable, Iterator

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.models.wan.parallel_wino_vae import shard_extents
from tensorrt_llm._torch.visual_gen.models.wan.wan_vae import WanVAE
from tensorrt_llm._torch.visual_gen.models.wan.wino_vae import (
    WinoVae,
    WinoVaeCausalConv3d,
    WinoVaeOptions,
)
from tensorrt_llm._torch.visual_gen.models.wan.wino_vae_shard import Shard
from tensorrt_llm._torch.visual_gen.modules.vae.parallel_vae_interface import ParallelVAEFactory

from ._worker_pool import run_distributed

# wino_vae_test_utils is in tests/unittest/_torch/visual_gen (spawned workers inherit pytest's
# sys.path entry for it).
__extra_import_path__ = [".."]

from wino_vae_test_utils import small_config  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


SMALL_CONFIG = small_config()

# "direct" halo exchange is demanded, not left to "auto": a rendezvous failure must fail the
# test rather than silently run the NCCL path. ``spatial``: spatial Winograd forced onto every
# eligible residual-block conv (the tiny config's layers are below the production selection
# thresholds), else the production selection (none at this size: conv2d per input).
OPTION_SETS = {
    "direct": ({"halo_exchange": "direct"}, True),
    "nccl": ({"halo_exchange": "nccl"}, True),
    "direct_no_spatial": ({"halo_exchange": "direct"}, False),
}


def _run(world_size: int, test_fn: Callable, *args):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Need {world_size} GPUs, have {torch.cuda.device_count()}")
    direct = any(
        isinstance(a, str) and a in OPTION_SETS and OPTION_SETS[a][0]["halo_exchange"] == "direct"
        for a in args
    )
    if direct and not all(
        torch.cuda.can_device_access_peer(i, j)
        for i in range(world_size)
        for j in range(world_size)
        if i != j
    ):
        pytest.skip("direct halo exchange needs peer access between all the GPUs")
    run_distributed(
        world_size, test_fn, *args, dist_backend="nccl", reuse=True, preload=("tensorrt_llm",)
    )


def _fence() -> None:
    # Symmetric memory is unmapped on release, not stream-ordered. Fence all
    # ranks before dropping buffers and again before reusing the workers.
    torch.cuda.synchronize()
    dist.barrier()


@contextmanager
def _isolated_worker_state(cache_root: str, rank: int, spatial: bool) -> Iterator[None]:
    """Isolate per-rank cuDNN plan cache and restore patched conv selection for pool reuse."""
    prev_xdg = os.environ.get("XDG_CACHE_HOME")
    orig_spatial = WinoVaeCausalConv3d._spatial_selected
    rank_cache = os.path.join(cache_root, f"rank-{rank}")
    os.makedirs(rank_cache, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = rank_cache
    if spatial:
        WinoVaeCausalConv3d._spatial_selected = lambda *args: True
    try:
        yield
    finally:
        WinoVaeCausalConv3d._spatial_selected = orig_spatial
        if prev_xdg is None:
            os.environ.pop("XDG_CACHE_HOME", None)
        else:
            os.environ["XDG_CACHE_HOME"] = prev_xdg


def _model(device: str, option_set: str) -> tuple[WinoVae, WanVAE]:
    """The bf16 WinoVae under test and the native model in fp32 on the same weights (the
    reference both the sharded and the single-GPU run are judged against)."""
    options, _ = OPTION_SETS[option_set]
    torch.manual_seed(0)
    model = WinoVae(SMALL_CONFIG, WinoVaeOptions.from_dict(options)).to(device=device)
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    native = WanVAE(SMALL_CONFIG).to(device=device)
    native.load_state_dict(model.state_dict(), strict=True)
    model = model.to(dtype=torch.bfloat16).eval()
    return model, native.to(dtype=torch.float32).eval()


def _parallel(model: WinoVae, world_size: int, split_dim: str):
    ranks = list(range(world_size))
    pg = dist.new_group(ranks, use_local_synchronization=False)
    adj = [
        dist.new_group([ranks[i], ranks[i + 1]], use_local_synchronization=False)
        for i in range(world_size - 1)
    ]
    return ParallelVAEFactory.from_vae(model, split_dim, pg, adj).eval()


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()


def _check(
    got: torch.Tensor,
    single: torch.Tensor,
    ref32: torch.Tensor,
    split_dim: str,
    what: str,
    in_size: int,
    align: int = 1,
) -> None:
    """The sharded result must sit as close to the fp32 reference as the single-GPU one
    (different conv algorithms and Winograd tile phases change the bf16 rounding, so the two
    bf16 runs are not bitwise equal) and show no error spike at the rank boundary."""
    assert got.shape == single.shape, (got.shape, single.shape)
    rel_single = _rel_l2(single, ref32)
    rel_shard = _rel_l2(got, ref32)
    assert rel_shard <= 1.25 * rel_single + 1e-3, (
        f"{what}: sharded rel_l2={rel_shard:.3e} vs single {rel_single:.3e}"
    )
    axis = 3 if split_dim == "height" else 4
    dims = tuple(d for d in range(got.dim()) if d != axis)
    # Judge each rank-boundary line against the single-GPU error vs fp32 on that same line:
    # independent per-shard cuDNN plan choices can shift a shard's bf16 rounding offset
    # relative to ``single`` while matching ``ref32`` equally well.
    line = (got.float() - ref32.float()).abs().mean(dim=dims)
    line_single = (single.float() - ref32.float()).abs().mean(dim=dims)
    n = line.shape[0]
    world = dist.get_world_size()
    # Rank boundaries in output lines: the input-side shard extents (``in_size`` along the
    # split axis, in units of ``align``) scaled to the output resolution.
    units = shard_extents(in_size, world, align)
    bounds = [sum(units[:r]) * n // in_size for r in range(1, world)]
    for boundary in bounds:
        for line_idx in (boundary - 1, boundary):
            seam_shard = line[line_idx].item()
            seam_single = line_single[line_idx].item()
            assert seam_shard <= 1.25 * seam_single + 1e-4, (
                f"{what}: error vs fp32 at rank boundary line {line_idx} is {seam_shard:.3e} "
                f"vs single {seam_single:.3e}"
            )


def _logic_decode(
    rank: int,
    world_size: int,
    split_dim: str,
    option_set: str,
    frames: int,
    cache_root: str,
    latent_hw: tuple[int, int] = (8, 12),
):
    device = f"cuda:{rank}"
    _, spatial = OPTION_SETS[option_set]
    with _isolated_worker_state(cache_root, rank, spatial):
        model, native = _model(device, option_set)
        gen = torch.Generator().manual_seed(1)
        # Latent 8 x 12 (pixels 128 x 192) divides by two and four along either axis; 9 x 13
        # divides along neither, exercising unequal shards.
        latent = torch.randn(1, SMALL_CONFIG["z_dim"], frames, *latent_hw, generator=gen).to(
            device, torch.bfloat16
        )
        with torch.inference_mode():
            ref32 = native.decode(latent.float(), return_dict=False)[0]
            single = model.decode(latent, return_dict=False)[0].clone()
            parallel = _parallel(model, world_size, split_dim)
            got = parallel.decode(latent, return_dict=False)[0]
        _check(
            got,
            single,
            ref32,
            split_dim,
            f"rank {rank}: decode {split_dim} {option_set}",
            latent_hw[0 if split_dim == "height" else 1],
        )
        _fence()
        del parallel, model, native, got, single, ref32, latent
        _fence()


def _logic_encode(
    rank: int,
    world_size: int,
    split_dim: str,
    option_set: str,
    frames: int,
    cache_root: str,
    pixel_hw: tuple[int, int] = (128, 192),
):
    device = f"cuda:{rank}"
    _, spatial = OPTION_SETS[option_set]
    with _isolated_worker_state(cache_root, rank, spatial):
        model, native = _model(device, option_set)
        gen = torch.Generator().manual_seed(2)
        pixels = (torch.rand(1, 3, frames, *pixel_hw, generator=gen) * 2 - 1).to(
            device, torch.bfloat16
        )
        with torch.inference_mode():
            ref32 = native.encode(pixels.float(), return_dict=False)[0].mode()
            single = model.encode(pixels, return_dict=False)[0].mode().clone()
            parallel = _parallel(model, world_size, split_dim)
            got = parallel.encode(pixels, return_dict=False)[0].mode()
        _check(
            got,
            single,
            ref32,
            split_dim,
            f"rank {rank}: encode {split_dim} {option_set}",
            pixel_hw[0 if split_dim == "height" else 1],
            SMALL_CONFIG["scale_factor_spatial"],
        )
        _fence()
        del parallel, model, native, got, single, ref32, pixels
        _fence()


class TestParallelWinoVaeDecode:
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize("option_set", list(OPTION_SETS))
    @pytest.mark.parametrize("frames", [1, 5])
    def test_decode_2gpu(self, split_dim: str, option_set: str, frames: int, tmp_path) -> None:
        _run(2, _logic_decode, split_dim, option_set, frames, str(tmp_path))

    # Four ranks: every rank but the edges has two neighbours, so both halo lines travel in
    # one exchange (the 8 x 12 latent divides by four along either axis).
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize("option_set", ["direct", "direct_no_spatial"])
    def test_decode_4gpu(self, split_dim: str, option_set: str, tmp_path) -> None:
        _run(4, _logic_decode, split_dim, option_set, 5, str(tmp_path))

    # Unequal shards: a 9 x 13 latent over four ranks is 3/2/2/2 rows or 4/3/3/3 columns.
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize("option_set", ["direct", "nccl", "direct_no_spatial"])
    def test_decode_4gpu_uneven(self, split_dim: str, option_set: str, tmp_path) -> None:
        _run(4, _logic_decode, split_dim, option_set, 5, str(tmp_path), (9, 13))


class TestParallelWinoVaeEncode:
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize("option_set", ["direct", "direct_no_spatial"])
    def test_encode_2gpu(self, split_dim: str, option_set: str, tmp_path) -> None:
        _run(2, _logic_encode, split_dim, option_set, 9, str(tmp_path))

    def test_encode_4gpu(self, tmp_path) -> None:
        _run(4, _logic_encode, "width", "direct", 9, str(tmp_path))

    # Unequal shards in 16-pixel units: 144 x 208 pixels is 9 x 13 units over four ranks.
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    def test_encode_4gpu_uneven(self, split_dim: str, tmp_path) -> None:
        _run(4, _logic_encode, split_dim, "direct", 9, str(tmp_path), (144, 208))


def _logic_gather_rows(rank: int, world_size: int, extents: list[int]):
    """Equal and unequal row gathers, repeated: every rank's rows in rank order, and the
    communication buffers are allocated once and reused."""
    torch.cuda.set_device(rank)
    group = dist.group.WORLD
    adj = [dist.new_group([i, i + 1]) for i in range(world_size - 1)]
    shard = Shard(rank, world_size, "h", group, adj, halo="nccl")
    shard.set_extents(extents)
    channels, scale = 16, 3
    counts = [e * scale for e in extents]
    buffers = {}
    for step in range(3):
        parts = [
            torch.full((n, channels), 100 * step + r, dtype=torch.bfloat16, device="cuda")
            for r, n in enumerate(counts)
        ]
        got = shard.gather_rows(parts[rank])
        assert torch.equal(got, torch.cat(parts)), f"rank {rank} step {step}"
        if step == 0:
            buffers = {k: b.data_ptr() for k, b in shard._buffers.items()}
        else:
            assert {k: b.data_ptr() for k, b in shard._buffers.items()} == buffers


@pytest.mark.parametrize("extents", [[2, 2, 2, 2], [3, 2, 2, 2]])
def test_gather_rows_4gpu(extents: list[int]) -> None:
    _run(4, _logic_gather_rows, extents)


def test_shard_extents() -> None:
    assert shard_extents(80, 8) == [10] * 8
    assert shard_extents(52, 8) == [7, 7, 7, 7, 6, 6, 6, 6]
    assert shard_extents(13, 4) == [4, 3, 3, 3]
    assert shard_extents(208, 4, align=16) == [64, 48, 48, 48]
    with pytest.raises(ValueError):
        shard_extents(200, 4, align=16)  # not a multiple of the unit
    with pytest.raises(ValueError):
        shard_extents(48, 4, align=16)  # fewer units than ranks


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
