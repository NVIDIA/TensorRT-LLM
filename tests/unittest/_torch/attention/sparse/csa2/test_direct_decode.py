# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct sparse decode attention (``csa2/direct_decode.py``) against an FP32 reference, and the
backend's choice between it and the staged FP8 path."""

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.sparse.csa2 import direct_decode
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import pack_rows, unpack_rows

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="SM100/SM103/SM107 required",
)

SCALE = 512**-0.5


def reference_sparse_decode(
    q, swa_pool, swa_indices, main_pool, main_indices, sink, scale, *, main_mapping=None
) -> torch.Tensor:
    """FP32 dense reference of ``direct_sparse_decode`` (exactly decoded rows, FP32 softmax)."""
    rows = q.shape[0]
    parts, masks = [], []
    sources = [(swa_pool, swa_indices, "swa_fp8" if swa_pool.shape[1] == 512 else "swa")]
    if main_indices is not None and main_indices.shape[1] > 0:
        slots = main_indices.long()
        if main_mapping is not None:
            table, page_size, max_positions, requests, visible = main_mapping
            requests = requests.reshape(-1).long()
            visible = visible.reshape(-1).long()
            logical = slots
            page = logical.clamp(0, max_positions) // page_size
            request = requests[:, None].expand_as(logical)
            valid = (
                (logical >= 0)
                & (logical < max_positions)
                & (page < table.shape[1])
                & (request >= 0)
                & (request < table.shape[0])
                & (logical < visible[:, None])
            )
            physical = table.long()[
                request.clamp(0, table.shape[0] - 1), page.clamp(0, table.shape[1] - 1)
            ]
            valid &= physical >= 0
            slots = torch.where(valid, physical * page_size + logical.clamp(min=0) % page_size, -1)
        sources.append((main_pool, slots, "main"))
    for pool, indices, fmt in sources:
        indices = indices.long()
        valid = (indices >= 0) & (indices < pool.shape[0])
        values = unpack_rows(pool[indices.clamp(0, pool.shape[0] - 1)], 512, fmt)
        parts.append(torch.where(valid[..., None], values, 0))
        masks.append(valid)
    kv = torch.cat(parts, 1).float()
    logits = torch.einsum("qhd,qkd->qhk", q.float(), kv) * scale
    logits.masked_fill_(~torch.cat(masks, 1)[:, None, :], float("-inf"))
    probabilities = torch.softmax(
        torch.cat((logits, sink.float()[None, :, None].expand(rows, -1, -1)), -1), -1
    )[..., :-1]
    return torch.einsum("qhk,qkd->qhd", probabilities, kv).bfloat16()


def _pools(swa_slots=300, main_slots=2048, seed=0, main_stride=356, swa_format="swa"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    swa = pack_rows(torch.randn(swa_slots, 512, device="cuda", generator=g) * 2, swa_format)
    # The main cache is a strided view of its page group (main and index records interleaved).
    owner = torch.empty(main_slots, main_stride, device="cuda", dtype=torch.uint8)
    main = owner[:, :288]
    main.copy_(pack_rows(torch.randn(main_slots, 512, device="cuda", generator=g) * 2, "main"))
    return swa, main


def _case(rows, heads, swa_width, main_width, *, mapped, dtype=torch.int64, seed=0, **pools):
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    swa, main = _pools(seed=seed, **pools)
    q = (torch.randn(rows, heads, 512, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    sink = torch.randn(heads, device="cuda", generator=g)
    si = torch.randint(0, swa.shape[0], (rows, swa_width), device="cuda", generator=g).to(dtype)
    if swa_width:
        si[0, ::7] = -1
        si[-1, -1] = swa.shape[0]
    mi, mapping = None, None
    if main_width:
        if mapped:
            page = 64
            pages = main.shape[0] // page
            table = torch.full((3, pages + 2), -1, device="cuda", dtype=torch.int32)
            table[1, :pages] = torch.randperm(pages, device="cuda", generator=g)
            table[1, 3] = -1
            positions = pages * page
            requests = torch.ones(rows, device="cuda", dtype=torch.int64)
            visible = torch.full((rows,), positions - 100, device="cuda", dtype=torch.int64)
            mi = torch.randint(0, positions, (rows, main_width), device="cuda", generator=g)
            mi = mi.to(dtype)
            mi[:, 0] = 3 * page + 5  # unbacked page
            mi[:, 1] = positions - 50  # beyond the visible length
            mi[:, 2] = -1
            mi[0, 3] = positions + 7  # beyond max_positions
            mapping = (table, page, positions, requests, visible)
        else:
            mi = torch.randint(0, main.shape[0], (rows, main_width), device="cuda", generator=g)
            mi = mi.to(dtype)
            mi[:, ::11] = -1
            mi[-1, 1] = main.shape[0]
    return q, swa, si, main, mi, sink, mapping


def _run(case, **kwargs):
    q, swa, si, main, mi, sink, mapping = case
    return direct_decode.direct_sparse_decode(
        q, swa, si, main, mi, sink, SCALE, main_mapping=mapping, **kwargs
    )


def _reference(case):
    q, swa, si, main, mi, sink, mapping = case
    return reference_sparse_decode(q, swa, si, main, mi, sink, SCALE, main_mapping=mapping)


def _assert_close_to_fp32(actual, expected):
    """BF16 probabilities in the second product: ~2^-9 relative per term."""
    torch.testing.assert_close(
        actual.float(), expected.float(), atol=4e-3 * expected.float().abs().max().item(), rtol=2e-2
    )


@pytest.mark.parametrize(
    "main_width,heads,rows", [(512, 8, 16), (0, 8, 2), (512, 16, 6), (512, 64, 6), (0, 64, 2)]
)
# Scaled 528-byte SWA records and unit-scale 512-byte E4M3 records (``kv_cache_config.dtype="fp8"``).
@pytest.mark.parametrize("swa_format", ["swa", "swa_fp8"])
@torch.inference_mode()
def test_matches_fp32_reference(
    rows: int, heads: int, main_width: int, swa_format: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cutlass.cute as cute

    case = _case(rows, heads, 128, main_width, mapped=main_width > 0, swa_format=swa_format)
    si, mi = case[2], case[4]
    # A row without valid keys attends only the sink: zeros.
    si[-1] = -1
    if mi is not None:
        mi[-1] = -1
    compiled_variants = []
    compile_kernel = cute.compile

    def record_compile(kernel, *args):
        compiled_variants.append(kernel.keys_as_m)
        return compile_kernel(kernel, *args)

    monkeypatch.setattr(direct_decode, "_COMPILED", {})
    with monkeypatch.context() as patch:
        patch.setattr(cute, "compile", record_compile)
        out = _run(case)
    # SM103 8-head scaled-SWA BF16 > (12 full / 16 SWA) uses precompiled CUDA; others keep CuTe DSL.
    h8_cu = swa_format == "swa" and heads == 8 and rows > (12 if main_width else 16)
    if h8_cu and direct_decode.h8_sm103_enabled(case[0].get_device()):
        assert compiled_variants == []
    else:
        assert compiled_variants == [heads == 8]
    _assert_close_to_fp32(out, _reference(case))
    assert torch.count_nonzero(out[-1]) == 0
    # Work moved before the dependent wait reads the same inputs, also for a Reuse layer's launch
    # (main rows promised before its wait, the query not).
    ready = _run(case, inputs_ready=True, main_ready=main_width > 0)
    assert torch.equal(_bits(ready), _bits(out))
    assert torch.equal(_bits(_run(case, main_ready=main_width > 0)), _bits(out))
    # The query RoPE on load equals mla_rope_inplace before the launch, bit for bit.
    g = torch.Generator(device="cuda").manual_seed(7)
    positions = torch.randint(0, 4096, (rows,), device="cuda", generator=g, dtype=torch.int32)
    angle = torch.rand(4096, 32, device="cuda", generator=g) * 6.2831853
    cos_sin = torch.cat((angle.cos(), angle.sin()), 1).view(4096, 2, 32)
    roped = case[0].clone()
    torch.ops.trtllm.mla_rope_inplace(roped, positions, cos_sin, heads, 448, 64, False, False)
    expected = _run((roped, *case[1:]))
    assert torch.equal(_bits(_run(case, query_rope=(positions, cos_sin))), _bits(expected))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="SM100/SM103 small-M O-A",
)
# 8 heads: keys-as-M; 16: the head-as-M launch, whose output merge rotates back.
@pytest.mark.parametrize("rows,heads", [(6, 8), (6, 16)])
@torch.inference_mode()
def test_output_rotated_back_gives_the_o_a_latent_bitwise(rows, heads):
    """The output rotated back in the launch gives the small-M O-A without inverse RoPE the latent
    of the O-A that rotates on load, bit for bit, eagerly and in graph replays."""
    from tensorrt_llm._torch.modules.low_m_gemm import fp8_grouped_lowm, lowm_tiles

    case = _case(rows, heads, 128, 512, mapped=True, seed=rows + heads)
    q = case[0]
    g = torch.Generator(device="cuda").manual_seed(rows * heads)
    positions = torch.randint(0, 4096, (rows,), device="cuda", generator=g, dtype=torch.int32)
    angle = torch.rand(4096, 32, device="cuda", generator=g) * 6.2831853
    cos_sin = torch.cat((angle.cos(), angle.sin()), 1).view(4096, 2, 32)
    groups, rank, depth = heads // 8, 1024, 8 * 512
    # Latent row r of a group passes one channel of head (r % 512) // 64: RoPE ones below 512.
    r = torch.arange(rank, device="cuda")
    head = (r % 512) // 64
    column = torch.where(r < 512, head * 512 + 448 + r % 64, head * 512 + (r % 64) * 7)
    weight = torch.zeros(groups * rank, depth, device="cuda")
    weight[torch.arange(groups * rank, device="cuda"), column.repeat(groups)] = 1.0
    weight = weight.to(torch.float8_e4m3fn)
    scale = torch.ones(groups * rank // 128, depth // 128, device="cuda")
    tiles = lowm_tiles(groups * rank, rows, rank)

    def project(rotated_back):
        out = _run(case, query_rope=(positions, cos_sin), output_rope=rotated_back)
        latent = fp8_grouped_lowm(
            out.view(rows, -1),
            weight,
            scale,
            rank,
            inverse_rope=None if rotated_back else (positions, cos_sin, 512),
            n_tiles=tiles,
        )
        return out, latent

    def check(rotated, plain):
        assert torch.equal(_bits(rotated[0][..., :448]), _bits(plain[0][..., :448]))
        assert torch.equal(_bits(rotated[1]), _bits(plain[1]))

    check(project(True), project(False))
    graphs, captured = [], []
    for rotated_back in (True, False):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured.append(project(rotated_back))
        graphs.append(graph)
    for trial in range(2):
        q.copy_((torch.randn_like(q, dtype=torch.float32) * (trial + 1)).to(torch.bfloat16))
        positions.random_(0, 4096, generator=g)
        for graph in graphs:
            graph.replay()
        check(*captured)


@pytest.mark.parametrize("rows", [12])
@pytest.mark.parametrize("heads", [8])
@torch.inference_mode()
def test_graph_replay_follows_new_inputs(rows: int, heads: int) -> None:
    case = _case(rows, heads, 128, 512, mapped=True)
    q, swa, si, main, mi, sink, mapping = case
    output = torch.empty_like(q)
    _run(case, output=output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(case, output=output)
    q.copy_(torch.randn_like(q))
    si[2, :40] = -1
    mi[3] = mi[3].flip(0)
    mapping[4][0] = 600
    graph.replay()
    torch.cuda.synchronize()
    _assert_close_to_fp32(output, _reference(case))


@triton.jit
def _publish_swa_indices(
    source, indices, arrivals, overlap, CTAS: tl.constexpr, WIDTH: tl.constexpr
):
    tl.extra.cuda.gdc_launch_dependents()
    start = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )
    now = start
    slots = arrivals + tl.arange(0, CTAS)
    arrived = tl.sum(tl.atomic_add(slots, 0, sem="acquire", scope="gpu"), axis=0)
    while (arrived < CTAS) & (now - start < 5_000_000):
        arrived = tl.sum(tl.atomic_add(slots, 0, sem="acquire", scope="gpu"), axis=0)
        now = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
        )
    offsets = tl.arange(0, WIDTH)
    tl.store(indices + offsets, tl.load(source + offsets))
    tl.store(overlap, arrived == CTAS)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="requires the eight-head keys-as-M kernel (SM100/SM103/SM107)",
)
@torch.inference_mode()
def test_waits_for_swa_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from tensorrt_llm._torch.kernels.blackwell import utils
    from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import _red_release_add

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    case = _case(1, 8, 128, 512, mapped=True)
    swa_indices = case[2]
    published = swa_indices.clone()
    ctas = direct_decode.plan_split(swa_indices.shape[1], case[4].shape[1])
    arrivals = torch.zeros(ctas, device="cuda", dtype=torch.int32)
    overlap = torch.empty((), device="cuda", dtype=torch.int32)
    checkpoint_address = arrivals.data_ptr()
    wait = utils.griddepcontrol_wait

    @cute.jit
    def checkpoint_then_wait():
        # Publish the checkpoint only after every thread in this CTA reaches the wait.
        cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == 0:
            cta = cute.arch.block_idx()[0]
            _red_release_add(Int64(checkpoint_address) + Int64(cta) * 4, Int32(1))
        wait()

    def publish() -> None:
        _publish_swa_indices[(1,)](
            published, swa_indices, arrivals, overlap, ctas, swa_indices.shape[1], num_warps=1
        )

    monkeypatch.setattr(utils, "griddepcontrol_wait", checkpoint_then_wait)
    monkeypatch.setattr(direct_decode, "_kernel_type", direct_decode._kernel_type.__wrapped__)
    monkeypatch.setattr(direct_decode, "_COMPILED", {})

    swa_indices.fill_(-1)
    stale = _run(case)
    publish()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publish()
        output = _run(case)

    for _ in range(3):
        arrivals.zero_()
        swa_indices.fill_(-1)
        graph.replay()
        if overlap.item():
            assert not torch.equal(output, stale)
            _assert_close_to_fp32(output, _reference(case))
            return
    pytest.skip("CUDA did not schedule all decode CTAs before SWA publication")


# ---------------------------------------------------------------------------- backend


def _backend(heads, layout=None, layer_idx=20):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params
    from tensorrt_llm._torch.attention.backends.utils import create_attention

    return create_attention(
        "TRTLLM",
        layer_idx,
        heads,
        512,
        num_kv_heads=1,
        is_mla_enable=True,
        q_lora_rank=1280,
        kv_lora_rank=448,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        v_head_dim=512,
        rope_append=False,
        sparse_params=CSA2Params(layout=layout, compute_backend="trtllm"),
        kv_cache_dtype="fp8_ds_mla",
    )


def _generation_args(case, stage_group=None):
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs

    q, swa, si, main, mi, sink, mapping = case
    return AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        attention_sinks=sink,
        output=torch.empty(q.shape[0], q.shape[1] * 512, device="cuda", dtype=torch.bfloat16),
        sparse_backend_args=CSA2BackendForwardArgs(
            swa_pool=swa,
            swa_indices=si,
            main_pool=main,
            topk_indices=mi,
            main_mapping=mapping,
            stage_group=stage_group,
        ),
    )


class _Forwards:
    """Two layers of one staging group over persistent query tiles, one forward at a time."""

    def __init__(self):
        self.layers = [_backend(16, layer_idx=21), _backend(16, layer_idx=22)]
        self.tiles = {}

    def run(self, case, group):
        from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

        q = case[0]
        tile = self.tiles.get(q.shape[0])
        if tile is None:
            tile = self.tiles[q.shape[0]] = CSA2TrtllmMetadata.for_query_tile(
                q, case[4].shape[1], staging_dtype=torch.float8_e4m3fn
            )
        tile._csa2_stage_epoch = getattr(tile, "_csa2_stage_epoch", 0) + 1
        outputs = []
        for attn in self.layers:
            args = _generation_args(case, group)
            attn.forward(q.flatten(1), None, None, tile, forward_args=args)
            outputs.append(args.output.view_as(q).clone())
        return outputs


@torch.inference_mode()
def test_alternating_direct_and_staged_forwards_on_one_group():
    """Bypassed (<= 16 rows) forwards between staged (> 16 rows) ones on the same layers and
    staging group: the staged forwards equal a staging that keeps nothing, while the caches
    change from forward to forward."""
    if not _backend(16).native_fp8:
        pytest.skip("native FP8 staging unavailable")
    group = ("kv", "index", 0)
    small = _case(6, 16, 128, 512, mapped=True, seed=3, main_stride=288)
    large = _case(24, 16, 128, 512, mapped=True, seed=4, main_stride=288)
    forwards = _Forwards()
    for step in range(3):
        staged = forwards.run(large, group)
        fresh = _Forwards().run(large, None)
        for out, expected in zip(staged, fresh):
            assert torch.equal(out, expected), f"step {step}"
        for out in forwards.run(small, group):
            _assert_close_to_fp32(out, _reference(small))
        # The next forward sees other main rows and another SWA row exponent.
        for case in (small, large):
            main = case[3]
            main[:64].copy_(pack_rows(torch.randn(64, 512, device="cuda") * (step + 2), "main"))
            case[1][:, 512:] += 1


def _bits(t):
    return t.view(torch.int16)


def _reference_slots(main_indices, mapping):
    """The slots CSA2's owner page-table rules map logical main selections to (-1 if invalid)."""
    table, page_size, max_positions, requests, visible = mapping
    logical = main_indices.long()
    page = logical.clamp(0, max_positions) // page_size
    request = requests.reshape(-1).long()[:, None].expand_as(logical)
    valid = (
        (logical >= 0)
        & (logical < max_positions)
        & (page < table.shape[1])
        & (request >= 0)
        & (request < table.shape[0])
        & (logical < visible.reshape(-1).long()[:, None])
    )
    physical = table.long()[request.clamp(0, table.shape[0] - 1), page.clamp(0, table.shape[1] - 1)]
    valid &= physical >= 0
    return torch.where(valid, physical * page_size + logical.clamp(min=0) % page_size, -1)


@pytest.mark.parametrize("heads,rows", [(8, 16), (64, 6)])
@torch.inference_mode()
def test_exported_slots_replace_the_mapping_bitwise(rows, heads):
    """A launch exporting its mapped main slots is unchanged, the slots follow the owner's
    page-table rules, and a launch over them equals the mapped launch."""
    case = _case(rows, heads, 128, 512, mapped=True, seed=rows + 30)
    q, swa, si, main, mi, sink, mapping = case
    slots = torch.full((rows, 512), -7, dtype=torch.int64, device="cuda")
    out = _bits(_run(case)).clone()
    assert torch.equal(_bits(_run(case, slots_out=slots)), out)
    assert torch.equal(slots, _reference_slots(mi, mapping))
    assert torch.equal(_bits(_run((q, swa, si, main, slots, sink, None))), out)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="SM100/SM103/SM107 keys-as-M attention",
)
@torch.inference_mode()
def test_exported_main_rows_replace_the_decode_bitwise():
    """An index source storing its decoded main rows is unchanged, and a Reuse launch loading them
    (the pool overwritten meanwhile) equals the one decoding them from the exported slots, eagerly
    and in graph replays (on SM107 the Reuse launches load their main rows before the wait)."""
    rows = 6
    case = _case(rows, 8, 128, 512, mapped=True, seed=46)
    q, swa, si, main, mi, sink, mapping = case
    image = direct_decode.main_rows_bytes(8, 128, 512, q.device)
    slots = torch.empty(rows, 512, dtype=torch.int64, device="cuda")
    main_rows = torch.full((rows, image), 0xFF, dtype=torch.uint8, device="cuda")
    outputs = [torch.empty_like(q) for _ in range(4)]
    reuse = (q, swa, si, main, slots, sink, None)

    def forward():
        _run(case, output=outputs[0])
        _run(case, output=outputs[1], slots_out=slots, rows_out=main_rows)
        # main_ready: the launch before a Reuse decode starts only once the source completed.
        slots.add_(0)
        _run(reuse, output=outputs[2], main_ready=True)
        # A launch that decoded the pool instead of loading the rows would now differ.
        main.bitwise_not_()
        _run(reuse, output=outputs[3], main_ready=True, rows_in=main_rows)
        main.bitwise_not_()

    def check():
        torch.cuda.synchronize()
        assert torch.equal(_bits(outputs[1]), _bits(outputs[0]))
        assert torch.equal(_bits(outputs[3]), _bits(outputs[2]))
        _assert_close_to_fp32(outputs[3], _reference(case))

    forward()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for trial in range(2):
        q.copy_((torch.randn_like(q, dtype=torch.float32) * (trial + 1) * 0.5).to(torch.bfloat16))
        mi.copy_(mi.flip(1))
        graph.replay()
        check()


SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 keys-as-M attention",
)


@SM107
@pytest.mark.parametrize("rows,main_width", [(6, 512), (6, 0), (1, 512), (16, 512)])
@torch.inference_mode()
def test_sm107_bf16x2_row_decode_is_bitwise(monkeypatch, rows, main_width):
    """SM107 keys-as-M launches decode their key rows with BF16x2 products (exact, as the FP32 products before their
    BF16 rounding): the same bits as the FP32-product decode, mapped and over exported slots."""
    case = _case(rows, 8, 128, main_width, mapped=True, seed=70 + rows)
    if main_width:
        slots = torch.empty(rows, main_width, dtype=torch.int64, device="cuda")
        got = _bits(_run(case, slots_out=slots)).clone()
    else:
        got = _bits(_run(case)).clone()
    kernel_type = direct_decode._kernel_type()

    def fp32_rows(*config):
        return kernel_type(*config[:-1], False)

    monkeypatch.setattr(direct_decode, "_kernel_type", lambda: fp32_rows)
    monkeypatch.setattr(direct_decode, "_COMPILED", {})
    assert torch.equal(_bits(_run(case)), got)
    _assert_close_to_fp32(_run(case), _reference(case))


@SM107
@pytest.mark.parametrize("main_width", [512, 0])
@torch.inference_mode()
def test_sm107_ready_window_rows_are_bitwise(main_width):
    """``swa_ready`` (the query, the window slots and the window rows final before the preceding launch): the window
    rows decode before the dependency wait, the same bits as the plain launch, eagerly and in graph replays."""
    rows = 6
    case = _case(rows, 8, 128, main_width, mapped=True, seed=80 + main_width)
    q, swa, si, main, mi, sink, mapping = case
    outputs = [torch.empty_like(q) for _ in range(3)]

    def forward():
        _run(case, output=outputs[0])
        _run(case, output=outputs[1], inputs_ready=True)
        _run(case, output=outputs[2], inputs_ready=True, swa_ready=True)

    def check():
        torch.cuda.synchronize()
        assert torch.equal(_bits(outputs[1]), _bits(outputs[0]))
        assert torch.equal(_bits(outputs[2]), _bits(outputs[0]))
        _assert_close_to_fp32(outputs[2], _reference(case))

    forward()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for trial in range(2):
        q.copy_((torch.randn_like(q, dtype=torch.float32) * (trial + 1) * 0.5).to(torch.bfloat16))
        swa.copy_(swa.roll(1, 0))
        graph.replay()
        check()


@SM107
@pytest.mark.parametrize("rows", [6, 8])
@torch.inference_mode()
def test_sm107_cluster16_matches_the_8_cta_launch(rows):
    """``cluster16`` matches the 8-CTA launch up to its rounding, deterministically; its exported, image-fed,
    ready-row and rotated-back forms keep their bits, eagerly and in graph replays."""
    if not direct_decode.cluster16_fits(torch.cuda.current_device()):
        pytest.skip("this device cannot place a 16-CTA cluster")
    case = _case(rows, 8, 128, 512, mapped=True, seed=120 + rows)
    q, swa, si, main, mi, sink, mapping = case
    ll = dict(cluster16=True, smem_carveout=0)
    image = direct_decode.main_rows_bytes(8, 128, 512, q.device)
    slots = torch.empty(rows, 512, dtype=torch.int64, device="cuda")
    main_rows = torch.full((rows, image), 0xFF, dtype=torch.uint8, device="cuda")
    reuse = (q, swa, si, main, slots, sink, None)
    # Quarter-turn RoPE: the rotated-back output is the plain one with RoPE pairs swapped and negated.
    pair = torch.arange(32, device="cuda")
    turns = (torch.arange(rows, device="cuda")[:, None] + pair + pair // 4 + pair // 16) % 4
    cos = torch.tensor([1.0, 0.0, -1.0, 0.0], device="cuda")[turns]
    sin = torch.tensor([0.0, 1.0, 0.0, -1.0], device="cuda")[turns]
    rope = (torch.arange(rows, device="cuda", dtype=torch.int32), torch.cat((cos, sin), 1))
    outputs = [torch.empty_like(q) for _ in range(7)]

    def forward():
        _run(case, output=outputs[0], **ll)
        _run(case, output=outputs[1], slots_out=slots, rows_out=main_rows, **ll)
        slots.add_(0)
        _run(reuse, output=outputs[2], main_ready=True, **ll)
        # A launch that decoded the pool instead of loading the rows would now differ.
        main.bitwise_not_()
        _run(reuse, output=outputs[3], main_ready=True, rows_in=main_rows, **ll)
        main.bitwise_not_()
        _run(case, output=outputs[4], inputs_ready=True, swa_ready=True, query_rope=rope, **ll)
        _run(case, output=outputs[5], query_rope=rope, output_rope=True, **ll)
        _run(case, output=outputs[6])

    def check():
        torch.cuda.synchronize()
        plain, eight = outputs[0], outputs[6]
        for out in outputs[1:4]:
            assert torch.equal(_bits(out), _bits(plain))
        x, y = outputs[4][..., 448::2].float(), outputs[4][..., 449::2].float()
        rotated = outputs[4].clone()
        rotated[..., 448::2] = (x * cos[:, None] + y * sin[:, None]).bfloat16()
        rotated[..., 449::2] = (y * cos[:, None] - x * sin[:, None]).bfloat16()
        assert torch.equal(_bits(outputs[5]), _bits(rotated))
        _assert_close_to_fp32(plain, _reference(case))
        torch.testing.assert_close(
            plain.float(), eight.float(), rtol=2**-7, atol=2**-7 * eight.float().abs().max().item()
        )
        # The 16-CTA launch ran: its softmax and merge round differently.
        assert not torch.equal(_bits(plain), _bits(eight))

    forward()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for trial in range(2):
        q.copy_((torch.randn_like(q, dtype=torch.float32) * (trial + 1) * 0.5).to(torch.bfloat16))
        mi.copy_(mi.flip(1))
        graph.replay()
        check()
        first = _bits(outputs[0]).clone()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(outputs[0]), first)


@pytest.mark.parametrize("swa_width,main_width", [(16, 16), (128, 128)])
@torch.inference_mode()
def test_fp8_pre_main_non_32_aligned_main_keys_initializes_tail(swa_width, main_width):
    """Early MAIN PV on head-as-M FP8 with main_keys % 32 != 0 initializes the full 32-row tile
    before PV runs (even when those tail rows overlap SWA storage prior to SWA decode)."""
    case = _case(
        4, 16, swa_width, main_width, mapped=False, swa_format="swa_fp8", seed=61 + swa_width
    )
    out = _run(case, inputs_ready=True, main_ready=True, saturate=True)
    ref = _reference(case)
    assert torch.isfinite(out).all()
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel.item() < 0.08


def _require_sm103() -> None:
    if not torch.cuda.is_available() or not direct_decode.h8_sm103_enabled(
        torch.cuda.current_device()
    ):
        pytest.skip("SM103 H8 sparse decode kernel required")


@pytest.mark.parametrize(
    "rows,main_width",
    [(1, 512), (24, 512), (48, 512), (64, 512), (24, 0), (48, 0)],
    ids=["r1-full", "r24-full", "r48-full", "r64-full", "r24-swa", "r48-swa"],
)
@torch.inference_mode()
def test_sm103_h8_mxfp8_and_large_rows_cuda_graph(
    rows: int, main_width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM103 H8-MLA covers 1..64 rows (BF16, invRoPE+MXFP8, 1/2-pass TMA, PDL, CUDA Graph)."""
    _require_sm103()
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    case = _case(rows, 8, 128, main_width, mapped=main_width > 0, seed=rows + main_width)
    q, swa, si, main, mi, sink, mapping = case
    if rows in (24, 48) and main_width:
        # Exercise production contiguous 288-byte main pool (8B vector loads) and int32 selections.
        main = main.contiguous()
        mi = mi.to(torch.int32)
        case = (q, swa, si, main, mi, sink, mapping)
    if rows > 1:
        si[-1] = -1
        if mi is not None:
            mi[-1] = -1
    pos = torch.arange(rows, device="cuda", dtype=torch.int32)
    ang = pos.float()[:, None] / (10000.0 ** (torch.arange(0, 64, 2, device="cuda").float() / 64.0))
    cs = torch.cat((ang.cos(), ang.sin()), dim=1).contiguous()
    qr = (pos, cs)
    bf16, roped = _run(case, query_rope=qr), q.clone()
    torch.ops.trtllm.mla_rope_inplace(roped, pos, cs.view(rows, 2, 32), 8, 448, 64, False, False)
    _assert_close_to_fp32(bf16, _reference((roped, swa, si, main, mi, sink, mapping)))
    assert rows == 1 or torch.count_nonzero(bf16[-1]) == 0
    fp8 = torch.empty((1, rows, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    sf = torch.full((((rows + 127) // 128) * 128 * 128,), 0xFF, device="cuda", dtype=torch.uint8)
    _run(case, query_rope=qr, out_mxfp8=(fp8, sf))
    h8_b = bf16
    if rows <= 12 and main_width:
        h8_b, op = torch.empty_like(q), torch.ops.trtllm.csa2_h8_sparse_decode
        z = (pos, cs, False, None, None, None, False, False, False, False)
        op(q, swa, si, main, mi, sink, SCALE, h8_b, None, None, *mapping, *z)
    ef, es = inverse_rope_mxfp8(h8_b.flatten(1), pos, cs, 1)
    assert torch.equal(fp8.view(torch.uint8), ef.view(torch.uint8)) and torch.equal(sf, es)
    if rows == 24 and main_width:
        rot, ref = _run(case, query_rope=qr, output_rope=True), bf16.clone()
        cs_i = torch.cat((ang.cos(), -ang.sin()), dim=1).view(rows, 2, 32).contiguous()
        torch.ops.trtllm.mla_rope_inplace(ref, pos, cs_i, 8, 448, 64, False, False)
        assert torch.equal(_bits(rot), _bits(ref))
    if rows in (24, 48) and main_width:
        slots = torch.empty((rows, main_width), device="cuda", dtype=torch.int64)
        rb = direct_decode.main_rows_bytes(8, 128, main_width, q.device)
        imgs = torch.empty((rows, rb), device="cuda", dtype=torch.uint8)
        exp = _run(case, query_rope=qr, slots_out=slots, rows_out=imgs)
        bad_main = main.clone().zero_()
        c2 = (q, swa, si, bad_main, slots, sink, None)
        assert not torch.equal(_bits(_run(c2, query_rope=qr)), _bits(bf16))
        imp = _run(c2, query_rope=qr, main_ready=True, rows_in=imgs)
        assert torch.equal(_bits(exp), _bits(bf16)) and torch.equal(_bits(imp), _bits(bf16))
        # Verify fused out_mxfp8 with slots_out/rows_out (Full) and rows_in/main_ready (Reuse).
        ef_o, es_o = torch.empty_like(fp8), torch.full_like(sf, 0xFF)
        if_o, is_o = torch.empty_like(fp8), torch.full_like(sf, 0xFF)
        _run(case, query_rope=qr, slots_out=slots, rows_out=imgs, out_mxfp8=(ef_o, es_o))
        _run(c2, query_rope=qr, main_ready=True, rows_in=imgs, out_mxfp8=(if_o, is_o))
        assert torch.equal(ef_o.view(torch.uint8), fp8.view(torch.uint8)) and torch.equal(es_o, sf)
        assert torch.equal(if_o.view(torch.uint8), fp8.view(torch.uint8)) and torch.equal(is_o, sf)
        monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
        assert torch.equal(_bits(_run(case, query_rope=qr, plain_edge=True)), _bits(bf16))
        assert torch.equal(_bits(_run(case, query_rope=qr, plain_edge=False)), _bits(bf16))
    cg_b, cg_f, cg_s = torch.empty_like(bf16), torch.empty_like(fp8), torch.full_like(sf, 0xFF)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(case, output=cg_b, query_rope=qr)
        _run(case, query_rope=qr, out_mxfp8=(cg_f, cg_s))
    q.mul_(0.75)
    si.copy_(si.flip(1))
    if mi is not None:
        mi.copy_(mi.flip(1))
    graph.replay()
    _run(case, query_rope=qr, out_mxfp8=(fp8, sf.fill_(0xFF)))
    assert torch.equal(_bits(cg_b), _bits(_run(case, query_rope=qr)))
    assert torch.equal(cg_f.view(torch.uint8), fp8.view(torch.uint8)) and torch.equal(cg_s, sf)


@torch.inference_mode()
def test_sm103_h8_fail_closed_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-SM103/CPU devices, env disable, and H!=8 fall back to MAX_ROWS fail-closed."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
        DISABLE_SM103_INDEXER_ENV,
    )

    dev, mxr = torch.device("cuda", torch.cuda.current_device()), direct_decode.MAX_ROWS
    fn = direct_decode.direct_decode_max_rows
    assert fn(8, 128, 512, torch.device("cpu")) == mxr and fn(16, 128, 512, dev) == mxr
    assert fn(8, 128, 512, dev, swa_scaled=False) == mxr
    assert fn(8, 128, 512, dev, saturate=True) == mxr
    case2 = _case(2, 8, 128, 512, mapped=False, seed=91)
    q, swa, si, main, mi, sink, mapping = case2
    with pytest.raises(ValueError, match="integer selections"):
        _run((q, swa, si, main, mi.unsqueeze(-1), sink, mapping))
    qr = (torch.arange(2, device="cuda", dtype=torch.int32), torch.zeros((4, 64), device="cuda"))
    f8 = torch.empty((1, 2, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    sf = torch.empty(16384, device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="either output or out_mxfp8"):
        _run(case2, output=torch.empty_like(q), query_rope=qr, out_mxfp8=(f8, sf))
    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    if direct_decode.h8_sm103_supported(dev.index):
        assert fn(8, 128, 512, dev) == direct_decode.H8_MAX_ROWS
        with pytest.raises(ValueError, match="out_mxfp8 requires SM103 8-head geometry"):
            _run(case2, query_rope=qr, saturate=True, out_mxfp8=(f8, sf))
        with pytest.raises(ValueError, match="shape \\(1, 2, 4096\\)"):
            _run(case2, query_rope=qr, out_mxfp8=(f8.view(-1), sf))
        be_ok = _backend(8, CSA2Layout((1,), (0,), (0,), index_topk=512, window_size=128), 0)
        be_bad = _backend(8, CSA2Layout((1,), (0,), (0,), index_topk=400, window_size=128), 0)
        assert be_ok.direct_decode_serves(64, 0, 512, dev)
        assert not be_bad.direct_decode_serves(64, 0, 512, dev)
        assert be_bad.direct_decode_serves(16, 0, 512, dev)
        with monkeypatch.context() as patch:
            patch.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            assert fn(8, 128, 512, dev) == mxr
            assert not be_ok.direct_decode_serves(24, 0, 512, dev)
            with pytest.raises(ValueError, match="out_mxfp8 requires SM103 8-head geometry"):
                _run(case2, query_rope=qr, out_mxfp8=(f8, sf))
            called = [0]
            orig_n = torch.ops.trtllm.csa2_rms_norm_mxfp8_1280

            def rec_disabled(*args: object) -> object:
                called[0] += 1
                return orig_n(*args)

            patch.setattr(torch.ops.trtllm, "csa2_rms_norm_mxfp8_1280", rec_disabled)
            x12 = torch.randn(4, 1280, device="cuda", dtype=torch.bfloat16)
            w12 = torch.ones(1280, device="cuda", dtype=torch.bfloat16)
            projection.rms_norm_mxfp8(x12, w12, 1e-6)
            assert called[0] == 0
    else:
        assert fn(8, 128, 512, dev) == mxr
        with pytest.raises(ValueError, match="out_mxfp8 requires SM103 8-head geometry"):
            _run(case2, query_rope=qr, out_mxfp8=(f8, sf))
    monkeypatch.setattr(direct_decode, "h8_sm103_supported", lambda _idx: False)
    assert fn(8, 128, 512, dev) == mxr
    with pytest.raises(ValueError, match="out_mxfp8 requires SM103 8-head geometry"):
        _run(case2, query_rope=qr, out_mxfp8=(f8, sf))


@torch.inference_mode()
def test_sm103_h8_backend_explicit_widths_and_reuse_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layout-free backend checks actual explicit widths (>16 rows) and Full->Reuse hands off rows."""
    _require_sm103()
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        CSA2ForwardState,
        CSA2Layout,
    )

    attn = _backend(8)
    narrow = _case(24, 8, 64, 512, mapped=True, seed=131, main_stride=288)
    tile_n = CSA2TrtllmMetadata.for_query_tile(narrow[0], 512, staging_dtype=torch.float8_e4m3fn)
    args_n = _generation_args(narrow)
    assert not attn.direct_decode_applies(narrow[0].flatten(1), tile_n, args_n)
    attn.forward(narrow[0].flatten(1), None, None, tile_n, forward_args=args_n)
    assert torch.isfinite(args_n.output).all()

    wide = _case(24, 8, 128, 512, mapped=True, seed=132, main_stride=288)
    tile_w = CSA2TrtllmMetadata.for_query_tile(wide[0], 512, staging_dtype=torch.float8_e4m3fn)
    args_w = _generation_args(wide)
    assert attn.direct_decode_applies(wide[0].flatten(1), tile_w, args_w)
    attn.forward(wide[0].flatten(1), None, None, tile_w, forward_args=args_w)
    _assert_close_to_fp32(args_w.output.view_as(wide[0]), _reference(wide))

    # Full -> Reuse handoff above 16 rows publishes direct_rows so Reuse ignores mutated main_pool.
    layout = CSA2Layout((1, 1), (0,), (0,), index_topk=512, window_size=128)
    full_attn = _backend(8, layout=layout, layer_idx=0)
    reuse_attn = _backend(8, layout=layout, layer_idx=1)
    source = CSA2TrtllmMetadata(max_num_requests=24, max_num_tokens=24)
    source.num_contexts = 0
    source.reset_routing()
    state = CSA2ForwardState(metadata=source, swa_kv=wide[0].new_empty((24, 512)))
    tile_f = CSA2TrtllmMetadata.for_query_tile(wide[0], 512, staging_dtype=torch.float8_e4m3fn)
    args_f = _generation_args(wide)
    args_f.sparse_backend_args.state = state
    full_attn.prepare_sparse_inputs = lambda _q, _m, fa: fa.sparse_backend_args
    reuse_attn.prepare_sparse_inputs = lambda _q, _m, fa: fa.sparse_backend_args
    full_attn.forward(wide[0].flatten(1), None, None, tile_f, forward_args=args_f)
    full_out = args_f.output.view_as(wide[0]).clone()
    assert source.csa2_direct_rows is not None and source.csa2_direct_rows[0] == 0

    wide[3].zero_()
    tile_r = CSA2TrtllmMetadata.for_query_tile(wide[0], 512, staging_dtype=torch.float8_e4m3fn)
    args_r = _generation_args(wide)
    args_r.sparse_backend_args.state = state
    reuse_attn.forward(wide[0].flatten(1), None, None, tile_r, forward_args=args_r)
    assert torch.equal(_bits(args_r.output.view_as(wide[0])), _bits(full_out))

    # runtime_workspace_fixed_bytes matches _exported_slots' graph direct_rows capacity
    # even when query_capacity < H8_MAX_ROWS <= max_num_tokens.
    dev = wide[0].device
    row_bytes = direct_decode.main_rows_bytes(8, 128, 512, dev)
    small = _case(16, 8, 128, 512, mapped=True, seed=133, main_stride=288)
    source_g = CSA2TrtllmMetadata(max_num_requests=16, max_num_tokens=128)
    source_g.is_cuda_graph = True
    source_g.num_contexts = 0
    source_g.reset_routing()
    state_g = CSA2ForwardState(metadata=source_g, swa_kv=small[0].new_empty((16, 512)))
    tile_g = CSA2TrtllmMetadata.for_query_tile(small[0], 512, staging_dtype=torch.float8_e4m3fn)
    args_g = _generation_args(small)
    args_g.sparse_backend_args.state = state_g
    full_attn.forward(small[0].flatten(1), None, None, tile_g, forward_args=args_g)
    graph_buf = source_g._csa2_buffers[
        ("direct_rows", (direct_decode.H8_MAX_ROWS, row_bytes), torch.uint8, True)
    ]
    assert graph_buf.nbytes == direct_decode.H8_MAX_ROWS * row_bytes

    cfg = SimpleNamespace(
        num_attention_heads=64,
        compress_ratios=(1, 1),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        candidate_source_layer_id=None,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        index_topk=512,
        sliding_window=128,
    )
    mc = SimpleNamespace(pretrained_config=cfg, spec_config=None, sparse_attention_config=None)
    mp = SimpleNamespace(tp_size=8, enable_attention_dp=False)
    for enable_graph, mult in ((False, 1), (True, 2)):
        with_h8 = CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
            mc,
            mp,
            max_batch_size=16,
            max_num_tokens=128,
            max_seq_len=1024,
            enable_cuda_graph=enable_graph,
        )
        with monkeypatch.context() as patch:
            patch.setattr(direct_decode, "h8_sm103_enabled", lambda _idx: False)
            without_h8 = CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
                mc,
                mp,
                max_batch_size=16,
                max_num_tokens=128,
                max_seq_len=1024,
                enable_cuda_graph=enable_graph,
            )
        assert with_h8 - without_h8 == mult * direct_decode.H8_MAX_ROWS * row_bytes
    mc_fp8 = SimpleNamespace(
        pretrained_config=cfg,
        spec_config=None,
        sparse_attention_config=None,
        extra_attrs={"kv_cache_dtype": "fp8"},
    )
    with_prims_h8 = CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
        mc_fp8, mp, max_batch_size=16, max_num_tokens=128, max_seq_len=1024, enable_cuda_graph=True
    )
    with monkeypatch.context() as patch:
        patch.setattr(direct_decode, "h8_sm103_enabled", lambda _idx: False)
        without_prims_h8 = CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
            mc_fp8,
            mp,
            max_batch_size=16,
            max_num_tokens=128,
            max_seq_len=1024,
            enable_cuda_graph=True,
        )
    assert with_prims_h8 == without_prims_h8


@pytest.mark.parametrize("rows", [1, 24, 48, 64])
@torch.inference_mode()
def test_sm103_lowm_rmsnorm_and_invrope_mxfp8_parity(
    rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM103 PDL RMSNorm-MXFP8 (N=1280) and InvRoPE-MXFP8 (N=4096) match Triton fallback."""
    _require_sm103()
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    n_op = torch.ops.trtllm.csa2_rms_norm_mxfp8_1280
    r_op = torch.ops.trtllm.csa2_invrope_mxfp8_4096
    counts = [0, 0]

    def rec_n(*args: object) -> object:
        counts[0] += 1
        return n_op(*args)

    def rec_r(*args: object) -> object:
        counts[1] += 1
        return r_op(*args)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_rms_norm_mxfp8_1280", rec_n)
    monkeypatch.setattr(torch.ops.trtllm, "csa2_invrope_mxfp8_4096", rec_r)
    g = torch.Generator(device="cuda").manual_seed(rows * 17)
    x12 = (torch.randn(rows, 1792, device="cuda", generator=g) * 2).to(torch.bfloat16)[:, :1280]
    x12[0, :32] = 0.0
    w = (torch.rand(1281, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
    yc, qc, sc = projection.rms_norm_mxfp8(x12, w[:1280], 1e-6)
    assert yc is not None and qc is not None and sc is not None
    rq, rs = torch.ops.trtllm.mxfp8_quantize(yc, True)
    eq = lambda a, b: torch.equal(a.view(torch.uint8), b.view(torch.uint8))  # noqa: E731
    assert eq(qc, rq) and torch.equal(sc, rs.view(torch.uint8).reshape(-1))
    _, qn, sn = projection.rms_norm_mxfp8(x12, w[:1280], 1e-6, normalized=False)
    assert eq(qn, qc) and torch.equal(sn, sc)
    x40 = (torch.randn(rows, 4096, device="cuda", generator=g) * 2).to(torch.bfloat16)
    pos = torch.randint(0, 256, (rows,), device="cuda", generator=g, dtype=torch.int32)
    cs = (torch.rand(256, 64, device="cuda", generator=g) * 2 - 1).contiguous()
    qi, si = projection.inverse_rope_mxfp8(x40, pos, cs, 1)
    assert counts == [2, 1]
    assert projection.rms_norm_mxfp8(x12, w[1:], 1e-6)[1] is not None
    assert projection.inverse_rope_mxfp8(x40, pos.repeat(2), cs, 1)[0].shape == qi.shape
    assert counts == [2, 1]
    monkeypatch.setattr(direct_decode, "h8_sm103_supported", lambda _idx: False)
    yt, _, _ = projection.rms_norm_mxfp8(x12, w[:1280], 1e-6)
    qt, st = projection.inverse_rope_mxfp8(x40, pos, cs, 1)
    assert counts == [2, 1]
    torch.testing.assert_close(yc, yt, atol=0, rtol=1 / 128)
    assert eq(qi, qt) and torch.equal(si, st)


@triton.jit
def _publish_positions_and_x(
    src_p, dst_p, src_x, dst_x, delay_ns, N: tl.constexpr, NX: tl.constexpr
):
    tl.extra.cuda.gdc_launch_dependents()
    start = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )
    now = start
    while now - start < delay_ns:
        now = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
        )
    offs = tl.arange(0, N)
    tl.store(dst_p + offs, tl.load(src_p + offs))
    if NX > 0:
        xoffs = tl.arange(0, NX)
        tl.store(dst_x + xoffs, tl.load(src_x + xoffs))


@torch.inference_mode()
def test_sm103_pdl_waits_for_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM103 H8 and low-M kernels read producer-written x and positions strictly after PDL wait."""
    _require_sm103()
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    rows = 16
    case = _case(rows, 8, 128, 512, mapped=True, seed=707)
    g = torch.Generator(device="cuda").manual_seed(708)
    src_x40 = (torch.randn(rows, 4096, device="cuda", generator=g) * 2).to(torch.bfloat16)
    dst_x40 = torch.zeros_like(src_x40)
    src_x12 = (torch.randn(rows, 1280, device="cuda", generator=g) * 2).to(torch.bfloat16)
    dst_x12 = torch.zeros_like(src_x12)
    w12 = (torch.rand(1280, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
    ang = torch.arange(256, device="cuda").float()[:, None] / (
        10000.0 ** (torch.arange(0, 64, 2, device="cuda").float() / 64.0)
    )
    cs = torch.cat((ang.cos(), ang.sin()), dim=1).contiguous()
    stale = torch.zeros(rows, device="cuda", dtype=torch.int32)
    src = torch.arange(10, 10 + rows, device="cuda", dtype=torch.int32)
    p_b, p_m, p_l = stale.clone(), stale.clone(), stale.clone()
    _publish_positions_and_x[(1,)](src, p_b, src_x40, dst_x40, 0, rows, 0, num_warps=1)
    _publish_positions_and_x[(1,)](
        src, p_l, src_x40.view(-1), dst_x40.view(-1), 0, rows, 4096, num_warps=4
    )
    _publish_positions_and_x[(1,)](
        src, p_l, src_x12.view(-1), dst_x12.view(-1), 0, rows, 1024, num_warps=4
    )
    torch.cuda.synchronize()
    # Prepublished-position control under PDL matches serialized output.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    ctrl_b = _run(case, query_rope=(src, cs))
    ctrl_q, ctrl_s = projection.inverse_rope_mxfp8(src_x40, src, cs, 1)
    cg_b = torch.empty_like(case[0])
    cg_f = torch.empty((1, rows, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    cg_s = torch.full((128 * 128,), 0xFF, device="cuda", dtype=torch.uint8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _publish_positions_and_x[(1,)](src, p_b, src_x40, dst_x40, 300_000, rows, 0, num_warps=1)
        _run(case, output=cg_b, query_rope=(p_b, cs))
        _publish_positions_and_x[(1,)](src, p_m, src_x40, dst_x40, 300_000, rows, 0, num_warps=1)
        _run(case, query_rope=(p_m, cs), out_mxfp8=(cg_f, cg_s))
        _publish_positions_and_x[(1,)](
            src, p_l, src_x40.view(-1), dst_x40.view(-1), 300_000, rows, 4096, num_warps=4
        )
        cg_lq, cg_ls = projection.inverse_rope_mxfp8(dst_x40, p_l, cs, 1)
        _publish_positions_and_x[(1,)](
            src, p_l, src_x12.view(-1), dst_x12.view(-1), 300_000, rows, 1024, num_warps=4
        )
        cg_ny, cg_nq, cg_ns = projection.rms_norm_mxfp8(dst_x12, w12, 1e-6)
    for base in (10, 97):
        src.copy_(torch.arange(base, base + rows, device="cuda", dtype=torch.int32))
        p_b.copy_(stale)
        p_m.copy_(stale)
        p_l.copy_(stale)
        dst_x40.copy_(src_x40)
        dst_x40[0].zero_()
        dst_x12.copy_(src_x12)
        dst_x12[0, :1024].zero_()
        graph.replay()
        torch.cuda.synchronize()
        monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
        ref_b = _run(case, query_rope=(src, cs))
        stale_b = _run(case, query_rope=(stale, cs))
        ref_f = torch.empty_like(cg_f)
        ref_s = torch.full_like(cg_s, 0xFF)
        _run(case, query_rope=(src, cs), out_mxfp8=(ref_f, ref_s))
        ref_lq, ref_ls = projection.inverse_rope_mxfp8(src_x40, src, cs, 1)
        stale_lq, _ = projection.inverse_rope_mxfp8(src_x40, stale, cs, 1)
        ref_ny, ref_nq, ref_ns = projection.rms_norm_mxfp8(src_x12, w12, 1e-6)
        monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
        assert not torch.equal(_bits(ref_b), _bits(stale_b))
        assert not torch.equal(ref_lq.view(torch.uint8), stale_lq.view(torch.uint8))
        assert torch.equal(_bits(cg_b), _bits(ref_b))
        assert torch.equal(cg_f.view(torch.uint8), ref_f.view(torch.uint8))
        assert torch.equal(cg_s, ref_s)
        assert torch.equal(cg_lq.view(torch.uint8), ref_lq.view(torch.uint8))
        assert torch.equal(cg_ls, ref_ls)
        assert cg_ny is not None and ref_ny is not None and cg_nq is not None and ref_nq is not None
        assert torch.equal(_bits(cg_ny), _bits(ref_ny))
        assert torch.equal(cg_nq.view(torch.uint8), ref_nq.view(torch.uint8))
        assert torch.equal(cg_ns, ref_ns)
        if base == 10:
            assert torch.equal(_bits(ctrl_b), _bits(ref_b))
            assert torch.equal(ctrl_q.view(torch.uint8), ref_lq.view(torch.uint8))
            assert torch.equal(ctrl_s, ref_ls)


@torch.inference_mode()
def test_sm103_paired_cache_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The paired decode reuses the same row images as the default one, eagerly and under graph replay."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 paired cache rows required")
    rows = 6
    case = _case(rows, 8, 128, 512, mapped=True, seed=219)
    q, swa, si, main, _, sink, _ = case
    image_bytes = direct_decode.main_rows_bytes(8, 128, 512, q.device)
    positions = torch.arange(rows, dtype=torch.int32, device=q.device)
    angles = torch.arange(rows * 32, device=q.device, dtype=torch.float32).reshape(rows, 32)
    rope = (positions, torch.stack((angles.cos(), angles.sin()), dim=1))
    slots = torch.empty((rows, 512), dtype=torch.int64, device=q.device)
    image = torch.empty((rows, image_bytes), dtype=torch.uint8, device=q.device)
    reuse = (q, swa, si, main, slots, sink, None)
    monkeypatch.setattr(direct_decode, "_COMPILED", {})
    monkeypatch.setattr(direct_decode, "get_env_enable_pdl", lambda: True)

    def run(paired):
        first = _run(case, query_rope=rope, slots_out=slots, rows_out=image, paired_rows=paired)
        slots.add_(0)
        last = _run(
            reuse,
            query_rope=rope,
            main_ready=True,
            rows_in=image,
            output_rope=True,
            paired_rows=paired,
        )
        return first, last

    first, last = run(False)
    expected = (first, last, slots.clone(), image.clone())
    assert len(direct_decode._COMPILED) == 2
    run(True)
    assert len(direct_decode._COMPILED) == 4
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first, last = run(True)
    image.fill_(255)
    slots.fill_(-1)
    graph.replay()
    for actual, reference in zip((first, last, slots, image), expected, strict=True):
        assert torch.equal(_bits(actual), _bits(reference))
