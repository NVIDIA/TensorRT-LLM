# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the fused FC1 + FC2 launch of the publishing routed experts (``k31_w4a8_moe_fc12``).

``run_w4a8_moe_fc12`` claims the K order and the arithmetic of the two-launch kernels
(``k31_w4a8_moe_gemm.run_w4a8_moe``, FC1 then FC2): ``h``, ``h_sf`` and ``y`` are bitwise equal on the
same routing. The tests compare them bitwise on the rows the tiles hold, with enough tiles that the
last FC1 round is partial and FC1 has two full rounds or more (the FC2 head start of the CTAs with one
FC1 unit less). Three launches on one workspace with a new routing each check that a launch leaves its
round counters at zero.

The ``publish`` path stores the weighted top-16 sum with ``multimem.st`` to the tail's multicast
address, so it needs a multicast object. The publish test makes one of a single device (skipped where
the device has no multicast support) and checks the published fragment against the weighted sum of the
non-publishing launch's ``y``: the routing weights and ``y`` are BF16, so each product is exact in FP32,
and the kernel's FP32 FMAs in slot order equal FP32 adds in slot order, so the fragment is bitwise equal.
"""

import functools

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the W4A8 MoE GEMMs are CuTe DSL kernels", allow_module_level=True)
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip(
        "the fused W4A8 MoE GEMM serves the SM103 helix8 target's routed experts",
        allow_module_level=True,
    )

from cuda.bindings import driver as cu  # noqa: E402

from tensorrt_llm._dlpack_utils import pack_strided_memory  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (  # noqa: E402
    k31_w4a8_moe_fc12 as fc12,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (  # noqa: E402
    k31_w4a8_moe_gemm as gemm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (  # noqa: E402
    k31_w4a8_route as route,
)

NUM_EXPERTS, TOP_K, HIDDEN = 896, route.TOP_K, gemm.HIDDEN
ROWS = 8
#: ``published_routed_experts.K31PublishedRoutedExperts``' tile and stages.
N_TILE, MAX_STAGES = 8, 16
#: The empty marker of the output and mailbox words (``k31_w4a8_moe_gemm._PUB_EMPTY``).
MARKER = -0x80000000
#: Helix8 routed-expert layouts ``(local experts, slot start, inter, local picks per row)``: MoE EP8 (rank 3
#: of 8, the full 3072-wide experts) and MoE TP8 (every expert on every rank, 384 wide).
LAYOUTS = {
    "ep8": (NUM_EXPERTS // 8, 3 * NUM_EXPERTS // 8, 3072, 12),
    "tp8": (NUM_EXPERTS, 0, 384, 16),
}


@functools.cache
def _weights(local: int, inter: int):
    """Random MXFP4 expert weights of one rank: any byte is a valid E2M1 pair and the UE8M0 scales stay in
    2^-9 .. 2^-4, so every output is finite (the ``_w4a8_moe_inputs`` construction)."""
    g = torch.Generator(device="cuda").manual_seed(31)

    def u8(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=g, device="cuda", dtype=torch.uint8)

    return (
        u8(0, 256, local, 2 * inter, HIDDEN // 2),
        u8(118, 124, local, 2 * inter, HIDDEN // 32),
        u8(0, 256, local, HIDDEN, inter // 2),
        u8(118, 124, local, HIDDEN, inter // 32),
    )


def _tiles_for(inter: int, grid: int, step: int, least: int) -> int:
    """A tile count of ``least`` or more whose FC1 units (``tiles * 2 inter / 128``) fill two grid rounds
    or more and end in a partial round; ``step`` picks a different one per launch."""
    mt1 = 2 * inter // gemm.MMA_M
    found = []
    tiles = max(least, -(-(2 * grid + 1) // mt1))
    while len(found) <= step:
        if (tiles * mt1) % grid:
            found.append(tiles)
        tiles += 1
    return found[step]


def _step(local: int, offset: int, per_row: int, tiles: int, seed: int):
    """One decode step of ``ROWS`` rows whose local picks touch exactly ``tiles`` local experts: row ``r``
    picks local experts ``(r * per_row + k) % tiles`` (distinct, every expert covered, at most 8 rows
    each, so one tile per expert) and ``16 - per_row`` other ranks' experts, in shuffled slots. Returns
    ``ids`` int32, the routing weights BF16 and the MXFP8 rows ``x`` / ``x_sf`` (linear scales)."""
    assert per_row <= tiles <= ROWS * per_row
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(local, generator=g)[:tiles]  # which local experts, in which order
    mine = [[offset + int(order[(r * per_row + k) % tiles]) for k in range(per_row)]
            for r in range(ROWS)]  # fmt: skip
    remote = [[(offset + local + r * (TOP_K - per_row) + k) % NUM_EXPERTS
               for k in range(TOP_K - per_row)] for r in range(ROWS)]  # fmt: skip
    ids = torch.tensor([m + o for m, o in zip(mine, remote)], dtype=torch.int32)
    ids = ids.gather(1, torch.rand(ROWS, TOP_K, generator=g).argsort(dim=1))
    w = torch.rand(ROWS, TOP_K, generator=g) + 0.5
    w = (w / w.sum(1, keepdim=True)).to(torch.bfloat16)
    x = (torch.randn(ROWS, HIDDEN, generator=g) * 2).to(torch.float8_e4m3fn)
    x_sf = torch.randint(124, 130, (ROWS, HIDDEN // 32), generator=g, dtype=torch.uint8)
    return ids.cuda().contiguous(), w.cuda().contiguous(), x.cuda(), x_sf.cuda()


def _buffers(tiles: int, inter: int, y_fill: int = 0) -> dict:
    rows = tiles * N_TILE
    y = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    y.view(torch.int32).fill_(y_fill)
    return dict(
        h=torch.zeros(rows, inter, dtype=torch.float8_e4m3fn, device="cuda"),
        h_sf=torch.zeros(rows, inter // 32, dtype=torch.uint8, device="cuda"),
        y=y,
    )


def _covered_rows(t2l: torch.Tensor, nt: int) -> torch.Tensor:
    """The permuted rows the tiles hold (rows past a tile's limit are never stored)."""
    return torch.cat([torch.arange(t * N_TILE, int(t2l[t])) for t in range(nt)]).cuda()


def _fc12(w, x, x_sf, out, tables, workspace, max_tiles, publish=None) -> None:
    _e2p, p2t, t2e, t2l, num_tiles = tables
    fc12.run_w4a8_moe_fc12(*w, x, x_sf, out["h"], out["h_sf"], out["y"], t2e, t2l, p2t, num_tiles,
                           workspace, n_tile=N_TILE, max_tiles=max_tiles, max_stages=MAX_STAGES,
                           publish=publish)  # fmt: skip


def _check_partial_round(inter: int, nt: int, grid: int) -> None:
    units1 = nt * 2 * inter // gemm.MMA_M
    assert units1 // grid >= 2 and units1 % grid, (nt, units1, grid)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_fc12_matches_two_launch(layout) -> None:
    """Fused FC1 + FC2 against FC1 then FC2 of ``k31_w4a8_moe_gemm``: ``h``, ``h_sf`` and ``y`` bitwise on
    the tiles' rows (the claim of the fused kernel), three launches on one workspace."""
    local, offset, inter, per_row = LAYOUTS[layout]
    w = _weights(local, inter)
    grid = gemm.num_sms()
    max_tiles = route.max_tiles(ROWS, local)
    workspace = torch.zeros(
        gemm.workspace_bytes(max_tiles, inter, HIDDEN, N_TILE), dtype=torch.uint8, device="cuda"
    )
    pair_ws = torch.zeros_like(workspace)
    for launch in range(3):
        nt = _tiles_for(inter, grid, launch, per_row)
        _check_partial_round(inter, nt, grid)
        ids, _weights_bf16, x, x_sf = _step(local, offset, per_row, nt, seed=100 * launch + inter)
        tables = route.route_tables(ids, offset, local)
        assert int(tables[4][0]) == nt and tables[2].numel() == max_tiles
        _e2p, p2t, t2e, t2l, num_tiles = tables

        ref = _buffers(max_tiles, inter)
        gemm.run_w4a8_moe(w[0], w[1], None, None, x, x_sf, ref["h"], ref["h_sf"], None, t2e, t2l, p2t,
                          num_tiles, pair_ws, n_tile=N_TILE, max_tiles=max_tiles, max_stages=MAX_STAGES)  # fmt: skip
        gemm.run_w4a8_moe(None, None, w[2], w[3], None, None, ref["h"], ref["h_sf"], ref["y"], t2e, t2l,
                          p2t, num_tiles, pair_ws, n_tile=N_TILE, max_tiles=max_tiles,
                          max_stages=MAX_STAGES)  # fmt: skip
        out = _buffers(max_tiles, inter, y_fill=-1)
        _fc12(w, x, x_sf, out, tables, workspace, max_tiles)
        torch.cuda.synchronize()

        rows = _covered_rows(t2l.cpu(), nt)
        for name in ("h", "h_sf", "y"):
            got = out[name][rows].view(torch.uint8)
            want = ref[name][rows].view(torch.uint8)
            assert torch.equal(got, want), f"launch {launch}: {name} differs"
        assert torch.isfinite(out["y"][rows].float()).all()
        assert not torch.any(workspace), f"launch {launch} left its round counters set"


class _MulticastUnsupported(Exception):
    """The device or driver does not support a multicast object for this test."""


class _MulticastRefused(Exception):
    """The driver refused a multicast object of one device; a two-device object may work."""


class _SingleDeviceMulticast:
    """A multicast object bound to ``nbytes`` of this device's memory: ``mc`` (the multicast address the
    kernel stores to with ``multimem.st``) and ``uc`` (a tensor view of the same memory).

    Only this device maps the object. Drivers that refuse a multicast object of one device
    (``CUDA_ERROR_INVALID_VALUE``) get one of two devices: the next device joins and binds its own memory
    and maps nothing, so a store lands in both memories and the test reads this device's."""

    def __init__(self, nbytes: int):
        self._undo = []
        dev_id = torch.cuda.current_device()
        dev = self._ok(cu.cuDeviceGet(dev_id))
        supported = self._ok(
            cu.cuDeviceGetAttribute(
                cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev
            )
        )
        if not supported:
            raise _MulticastUnsupported("the device has no multicast support")
        count = torch.cuda.device_count()
        for ids in ([dev_id], [dev_id, (dev_id + 1) % count] if count > 1 else None):
            if ids is None:
                raise _MulticastUnsupported(
                    "the driver needs a second device for a multicast object"
                )
            try:
                self._create(nbytes, ids)
            except _MulticastRefused:
                continue
            return
        raise AssertionError("unreachable")

    def _create(self, nbytes: int, ids: list) -> None:
        dev_id = ids[0]
        devs = [self._ok(cu.cuDeviceGet(i)) for i in ids]
        mc_prop = cu.CUmulticastObjectProp()
        mc_prop.numDevices = len(ids)
        mc_prop.size = nbytes
        mc_prop.handleTypes = 0
        mc_prop.flags = 0
        gran = int(
            self._ok(
                cu.cuMulticastGetGranularity(
                    mc_prop, cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM
                )
            )
        )
        alloc_props = []
        for i in ids:
            alloc_prop = cu.CUmemAllocationProp()
            alloc_prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            alloc_prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            alloc_prop.location.id = i
            alloc_prop.requestedHandleTypes = 0
            alloc_props.append(alloc_prop)
        gran = max(
            gran,
            int(
                self._ok(
                    cu.cuMemGetAllocationGranularity(
                        alloc_props[0],
                        cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    )
                )
            ),
        )
        size = -(-nbytes // gran) * gran
        mc_prop.size = size
        self.size = size
        try:
            err, mc = cu.cuMulticastCreate(mc_prop)
            if err == cu.CUresult.CUDA_ERROR_NOT_SUPPORTED:
                raise _MulticastUnsupported(f"cuMulticastCreate: {err}")
            if err == cu.CUresult.CUDA_ERROR_INVALID_VALUE and len(ids) == 1:
                raise _MulticastRefused(f"cuMulticastCreate for one device: {err}")
            self._ok((err, mc))
            self._undo.append(lambda: cu.cuMemRelease(mc))
            for d in devs:
                self._ok(cu.cuMulticastAddDevice(mc, d))
            mems = []
            for d, alloc_prop in zip(devs, alloc_props):
                mem = self._ok(cu.cuMemCreate(size, alloc_prop, 0))
                self._undo.append(lambda m=mem: cu.cuMemRelease(m))
                self._ok(cu.cuMulticastBindMem(mc, 0, mem, 0, size, 0))
                self._undo.append(lambda d=d: cu.cuMulticastUnbind(mc, d, 0, size))
                mems.append(mem)
            access = cu.CUmemAccessDesc()
            access.location = alloc_props[0].location
            access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            ptrs = []
            for handle in (mems[0], mc):
                ptr = self._ok(cu.cuMemAddressReserve(size, gran, 0, 0))
                self._undo.append(lambda p=ptr: cu.cuMemAddressFree(p, size))
                self._ok(cu.cuMemMap(ptr, size, 0, handle, 0))
                self._undo.append(lambda p=ptr: cu.cuMemUnmap(p, size))
                self._ok(cu.cuMemSetAccess(ptr, size, [access], 1))
                ptrs.append(int(ptr))
        except (RuntimeError, _MulticastUnsupported, _MulticastRefused):
            self.close()
            raise
        self.mc = ptrs[1]
        self.uc = pack_strided_memory(ptrs[0], size, size, 1, torch.uint8, dev_id).view(-1)

    @staticmethod
    def _ok(result):
        err, *rest = result
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver call failed: {err}")
        return rest[0] if len(rest) == 1 else rest

    def close(self) -> None:
        torch.cuda.synchronize()
        self.uc = None
        while self._undo:
            self._undo.pop()()


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_fc12_publish_on_one_device(layout) -> None:
    """The publishing launch's latent fragment (``published_routed_experts.K31PublishedRoutedExperts``' call) equals
    the weighted top-16 sum of the non-publishing launch's ``y``, lands only in this rank's row block of
    the rotation slot, and the launch leaves ``y`` holding the marker and the workspace zero; three
    launches, each in the next slot."""
    local, offset, inter, per_row = LAYOUTS[layout]
    rank, ranks, capacity, buffers = 3, 8, ROWS, 3
    mailbox_words = buffers * ranks * capacity * HIDDEN // 2
    try:
        mcast = _SingleDeviceMulticast(4 * mailbox_words)
    except _MulticastUnsupported as err:
        pytest.skip(f"no single-device multicast object: {err}")
    try:
        mailbox = mcast.uc[: 4 * mailbox_words].view(torch.int32)
        mailbox.fill_(MARKER)
        expected = mailbox.clone().view(buffers, ranks, capacity, HIDDEN // 2)
        w = _weights(local, inter)
        grid = gemm.num_sms()
        max_tiles = route.max_tiles(ROWS, local)
        workspace = torch.zeros(
            gemm.workspace_bytes(max_tiles, inter, HIDDEN, N_TILE), dtype=torch.uint8, device="cuda"
        )
        pub_out = _buffers(max_tiles, inter, y_fill=MARKER)
        state = torch.zeros(1, dtype=torch.int32, device="cuda")
        for launch in range(3):
            nt = _tiles_for(inter, grid, launch, per_row)
            _check_partial_round(inter, nt, grid)
            ids, topk_w, x, x_sf = _step(local, offset, per_row, nt, seed=7 + 100 * launch + inter)
            tables = route.route_tables(ids, offset, local)
            e2p = tables[0]
            # The non-publishing launch's y (bitwise the two-launch y, see test_fc12_matches_two_launch).
            ref = _buffers(max_tiles, inter)
            _fc12(w, x, x_sf, ref, tables, workspace, max_tiles)
            state.fill_(
                launch
            )  # the tail's rotation: this step publishes into slot (state + 1) % 3
            publish = dict(rank=rank, ranks=ranks, capacity=capacity, buffers=buffers,
                           latent_mc=mcast.mc, state=state, e2p=e2p, weights=topk_w, rows=ROWS)  # fmt: skip
            _fc12(w, x, x_sf, pub_out, tables, workspace, max_tiles, publish=publish)
            torch.cuda.synchronize()

            # The weighted top-16 sum in slot order, in FP32 (exact products), rounded to BF16 once.
            idx = e2p.view(ROWS, TOP_K).long()
            acc = torch.zeros(ROWS, HIDDEN, dtype=torch.float32, device="cuda")
            for k in range(TOP_K):
                hit = idx[:, k] >= 0
                acc[hit] += ref["y"][idx[hit, k]].float() * topk_w[hit, k].float()[:, None]
            slot = (launch + 1) % buffers
            expected[slot, rank] = acc.to(torch.bfloat16).view(torch.int32)
            got = mailbox.view(buffers, ranks, capacity, HIDDEN // 2)
            # Float compare (the kernel publishes +0 for -0); every other word keeps its value.
            torch.testing.assert_close(
                got[slot, rank].view(torch.bfloat16).float(),
                expected[slot, rank].view(torch.bfloat16).float(),
                atol=0,
                rtol=0,
            )
            others = torch.ones(buffers, ranks, dtype=torch.bool, device="cuda")
            others[slot, rank] = False
            assert torch.equal(got[others], expected[others]), f"launch {launch}: stray stores"
            assert torch.all(pub_out["y"].view(torch.int32) == MARKER), (
                f"launch {launch}: y does not hold the marker again"
            )
            assert not torch.any(workspace), f"launch {launch} left its round counters set"
    finally:
        mcast.close()
