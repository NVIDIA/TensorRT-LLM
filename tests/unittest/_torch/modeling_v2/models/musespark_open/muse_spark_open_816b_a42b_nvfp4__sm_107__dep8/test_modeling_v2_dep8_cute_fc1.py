# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``cute_fc1``: CuTe DSL FC1 + TRTLLM-Gen FC2 on the a2a_stack's routing metadata (one sm103 GPU).

The DEP16 verify round of one rank: 16 local experts of 256 (window at ``loc_off``), ``rows`` dispatched rows
(source-major, unfilled rows all -1), top 8, NVFP4 hidden / intermediate 4,096, weights in the served TRTLLM-Gen
layouts (``_build``: shuffled gated FC1, 128x4-swizzled block scales). The metadata is the dispatch's
(``a2a_stack_dispatch.routing_metadata``: the expanded order the dispatch kernel writes) in buffers sized like the
stack's (stale values past the written part). Reference: the served ``prerouted_experts`` at [128, 5]; the lever's
path: ``cute_fc1_prerouted.fc1`` into the stack's FC1 buffers + ``prerouted_gemm2``. Every routed (row, slot)'s FC2
row must be bitwise equal (same metadata, so the same permuted position), eagerly and under CUDA-graph replay with
the routing changed between replays.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_stack_dispatch import (  # noqa: E501
    routing_metadata,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    cute_fc1_prerouted as op,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.prerouted_experts import (  # noqa: E501
    prerouted_experts,
    prerouted_gemm2,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the CuTe FC1 is served (and measured) on sm103 only",
)

EP, NLOC, EXPERTS, TOPK, HID, INTER = 16, 16, 256, 8, 4096, 4096
TILE, CONFIG = 128, 5
#: 26 requests x 8 tokens per rank x 16 ranks (the measured DEP16 verify step)
ROWS = 26 * 8 * EP


def _helpers():
    import importlib
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    for rel in ("../../..", "../../../moe"):  # modeling_v2 (``_validating``) and its moe tests
        d = os.path.normpath(os.path.join(here, rel))
        if d not in sys.path:
            sys.path.insert(0, d)
    return importlib.import_module("test_modeling_v2_fp4_block_scale_moe_runner")


def _loads(profile: str):
    return {
        "empty": [0] * 16,
        "single": [1000] + [0] * 15,
        "cold12": [100] * 12 + [0] * 4,
        "uniform": [108] * 16,
        "c8f26": [180] * 10 + [90] * 6,
        "c8f31": [180] * 15 + [90],
        "hot41": [300] * 9 + [180] * 7,
        "hot_real": [1760, 420, 250, 200, 180, 130, 129, 128, 127, 90, 60, 33, 17, 8, 1, 0],
    }[profile]


def _routing(loads, loc_off, rows, seed, filled=0.95):
    """ids [rows, 8]: expert ``loc_off + e`` gets ``loads[e]`` (row, slot)s among the filled rows, the other slots
    non-local distinct ids; the last ``1 - filled`` of each source's rows unfilled (-1, as the dispatch leaves them)."""
    g = torch.Generator().manual_seed(seed)
    per_src = rows // EP
    live = torch.tensor([s * per_src + i for s in range(EP) for i in range(int(per_src * filled))])
    ids = torch.full((rows, TOPK), -1, dtype=torch.int64)
    used = torch.zeros(rows, dtype=torch.int64)
    for e, c in enumerate(loads):
        free = live[used[live] < TOPK]
        pick = free[torch.randperm(free.numel(), generator=g)[:c]]
        ids[pick, used[pick]] = loc_off + e
        used[pick] += 1
    other = torch.tensor([x for x in range(EXPERTS) if not loc_off <= x < loc_off + NLOC])
    for r in live.tolist():
        k = int(used[r])
        if k < TOPK:
            ids[r, k:] = other[torch.randperm(other.numel(), generator=g)[: TOPK - k]]
    w = torch.rand((rows, TOPK), generator=g)
    return ids.to(torch.int32).cuda(), (w / w.sum(-1, keepdim=True)).to(torch.bfloat16).cuda()


def _lib_sizes(loc_off, rows=ROWS):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe._prerouted import (  # noqa: E501
        library,
    )

    lib = library.library()
    ok, default = lib.valid(TILE, 0, rows, TOPK, HID, INTER, NLOC, CONFIG)
    config = CONFIG if ok else default
    return lib, config, lib.sizes(TILE, 0, rows, TOPK, HID, INTER, EXPERTS, loc_off, NLOC, config)


def _buffers(sizes):
    pad = sizes[0]
    need = op.needs(pad)
    i32 = lambda n: torch.full((max(int(n), 1),), -7, dtype=torch.int32, device="cuda")  # noqa: E731 (stale)
    u8 = lambda n: torch.zeros(max(int(n), 16), dtype=torch.uint8, device="cuda")  # noqa: E731
    return dict(
        e2p=i32(ROWS * TOPK),
        p2t=i32(max(sizes[3], need["p2t"])),
        cta_batch=i32(max(sizes[4], need["cta_batch"])),
        cta_mnlim=i32(max(sizes[4], need["cta_mnlim"])),
        num_nonexit=i32(1),
        perm_size=i32(1),
        gemm1_output=u8(max(sizes[5], need["gemm1_output"])),
        gemm1_output_scale=u8(max(sizes[6], need["gemm1_output_scale"])),
        gemm2_output=u8(sizes[7]),
        bmm1_workspace=u8(sizes[8]),
        bmm2_workspace=u8(sizes[9]),
    )


def _write_meta(meta, ids, loc_off):
    m = routing_metadata(ids, loc_off, NLOC, TILE)
    meta["e2p"][: ROWS * TOPK].copy_(m["e2p"].reshape(-1))
    meta["p2t"].fill_(-7)
    if m["p2t"]:
        ps = torch.tensor(list(m["p2t"].keys()), dtype=torch.int64)
        rs = torch.tensor(list(m["p2t"].values()), dtype=torch.int32)
        meta["p2t"][ps.cuda()] = rs.cuda()
    n = m["cta_batch"].numel()
    meta["cta_batch"][:n].copy_(m["cta_batch"])
    meta["cta_mnlim"][:n].copy_(m["cta_mnlim"])
    meta["num_nonexit"].fill_(m["num_nonexit"])
    meta["perm_size"].fill_(m["perm_size"])
    return m


def _setup(loc_off, seed=11):
    t = _helpers()
    args, _ = t._build(NLOC, HID, INTER, seed=seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    s_o1 = (
        torch.rand(NLOC, generator=g, device="cuda") * 0.5 + 0.75
    ).float()  # output1 scale (fc31_scale_c)
    s_o1g = (
        torch.rand(NLOC, generator=g, device="cuda") * 0.5 + 0.75
    ).float()  # gate scalar (fc31_alpha)
    s_o2 = (torch.rand(NLOC, generator=g, device="cuda") * 0.5 + 0.75).float()
    data, sf, _ = t._rand_activation(ROWS, HID, 1.0, g)
    arguments = dict(
        gemm1_weights=args["gemm1_weights"],
        gemm1_weights_scale=args["gemm1_weights_scale"],
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=args["gemm2_weights"],
        gemm2_weights_scale=args["gemm2_weights_scale"],
        gemm2_bias=None,
        output1_scale_scalar=s_o1,
        output1_scale_gate_scalar=s_o1g,
        output2_scale_scalar=s_o2,
        num_experts=EXPERTS,
        intermediate_size=INTER,
        local_expert_offset=loc_off,
        local_num_experts=NLOC,
        act_type=0,
    )
    alpha = torch.cat((s_o1g, s_o1)).contiguous()
    return data, sf, arguments, alpha


def _metadata(meta):
    return (
        meta["e2p"],
        meta["p2t"],
        meta["cta_batch"],
        meta["cta_mnlim"],
        meta["num_nonexit"],
        meta["perm_size"],
    )


def _cute(data, sf, ids, scales, meta, arguments, alpha, config, sizes, sf_operand):
    op.fc1(
        data,
        sf,
        _metadata(meta),
        arguments["gemm1_weights"],
        arguments["gemm1_weights_scale"],
        alpha,
        sf_operand,
        meta["gemm1_output"],
        meta["gemm1_output_scale"],
        sizes[0],
    )
    return prerouted_gemm2(
        data,
        sf,
        ids,
        scales,
        _metadata(meta),
        arguments,
        TILE,
        config,
        meta,
        max(sizes[1], sizes[2]),
        sizes[2],
    )


def _ref(data, sf, ids, scales, meta, arguments, config, sizes, ref_buf):
    return prerouted_experts(
        data,
        sf,
        ids,
        scales,
        _metadata(meta),
        arguments,
        TILE,
        config,
        ref_buf,
        max(sizes[1], sizes[2]),
        sizes[2],
    )


def _routed(meta):
    idx = meta["e2p"][: ROWS * TOPK].long()
    return idx[idx >= 0]


@pytest.mark.parametrize("loc_off", [0, 112, 240])
@pytest.mark.parametrize(
    "profile", ["empty", "single", "cold12", "uniform", "c8f26", "c8f31", "hot41", "hot_real"]
)
def test_cute_fc1_is_bitwise_the_served_experts(profile, loc_off):
    data, sf, arguments, alpha = _setup(loc_off)
    lib, config, sizes = _lib_sizes(loc_off)
    meta, ref_buf = _buffers(sizes), _buffers(sizes)
    ids, scales = _routing(_loads(profile), loc_off, ROWS, seed=sum(map(ord, profile)))
    m = _write_meta(meta, ids, loc_off)
    assert m["num_nonexit"] * TILE <= op.permuted_rows(sizes[0])
    sf_operand = torch.ones(1, dtype=torch.float32, device="cuda")
    out = _cute(data, sf, ids, scales, meta, arguments, alpha, config, sizes, sf_operand)
    g1_cute = meta["gemm1_output"].clone()
    ref = _ref(data, sf, ids, scales, meta, arguments, config, sizes, ref_buf)
    torch.cuda.synchronize()
    idx = _routed(meta)
    assert idx.numel() == sum(_loads(profile))
    assert torch.equal(out[idx], ref[idx]), (
        f"{int((out[idx] != ref[idx]).any(1).sum())} FC2 rows differ"
    )
    # The FC1 bytes TRTLLM-Gen's FC2 reads equal TRTLLM-Gen's FC1 bytes except inside 16-element blocks whose e4m3
    # scale is 0 (both write the same scale; CuTe quantizes x / 0 to +-6, TRTLLM-Gen to 0: every product is 0).
    w = INTER // 2
    a = g1_cute[: sizes[5]].view(-1, w)[idx]
    b = ref_buf["gemm1_output"][: sizes[5]].view(-1, w)[idx]
    assert torch.equal(
        meta["gemm1_output_scale"][: sizes[6]], ref_buf["gemm1_output_scale"][: sizes[6]]
    )
    rows, cols = (a != b).nonzero(as_tuple=True)
    scale = ref_buf["gemm1_output_scale"][_sf_index(idx[rows], cols // 8)]
    assert bool((scale == 0).all()), (
        f"{int((scale != 0).sum())} FC1 bytes differ in blocks with a non-zero scale"
    )


def _sf_index(r: torch.Tensor, k: torch.Tensor, nk: int = INTER // 16) -> torch.Tensor:
    """Byte of block ``k`` of row ``r`` in the 128x4-swizzled scale layout (TRTLLM-Gen's FC1 output scales)."""
    return ((r // 128) * (nk // 4) + k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4


def test_cute_fc1_graph_replay_follows_the_metadata():
    loc_off = 48
    data, sf, arguments, alpha = _setup(loc_off, seed=5)
    lib, config, sizes = _lib_sizes(loc_off)
    meta, ref_buf = _buffers(sizes), _buffers(sizes)
    sf_operand = torch.ones(1, dtype=torch.float32, device="cuda")
    ids0, sc0 = _routing(_loads("uniform"), loc_off, ROWS, seed=1)
    ids_buf, sc_buf = ids0.clone(), sc0.clone()
    _write_meta(meta, ids0, loc_off)
    _cute(
        data, sf, ids_buf, sc_buf, meta, arguments, alpha, config, sizes, sf_operand
    )  # warm (compiled)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _cute(data, sf, ids_buf, sc_buf, meta, arguments, alpha, config, sizes, sf_operand)
    for k, profile in enumerate(["hot41", "cold12", "hot_real", "empty", "c8f31"]):
        ids, sc = _routing(_loads(profile), loc_off, ROWS, seed=100 + k)
        ids_buf.copy_(ids)
        sc_buf.copy_(sc)
        _write_meta(meta, ids, loc_off)
        data.copy_(torch.randint_like(data, 0, 256))
        graph.replay()
        got = out.clone()
        ref = _ref(data, sf, ids_buf, sc_buf, meta, arguments, config, sizes, ref_buf)
        torch.cuda.synchronize()
        idx = _routed(meta)
        assert torch.equal(got[idx], ref[idx]), f"replay {k} ({profile}) differs"


def test_buffer_needs_cover_the_runner_sizes():
    for loc_off in (0, 240):
        _lib, _config, sizes = _lib_sizes(loc_off)
        need = op.needs(sizes[0])
        assert need["p2t"] % TILE == 0 and need["p2t"] >= sizes[0]
        assert need["gemm1_output"] >= sizes[0] * INTER // 2
        assert need["gemm1_output_scale"] >= sizes[0] * INTER // 16
