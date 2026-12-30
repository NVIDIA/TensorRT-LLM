# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU correctness tests for the DSpark CuteDSL attention op."""

from collections.abc import Callable
from functools import lru_cache
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from _torch.helpers import triton_num_compiled

from tensorrt_llm._torch.custom_ops import dspark_attention_custom_op as attention_op
from tensorrt_llm._torch.custom_ops import dspark_rmsnorm_rope_custom_op as preparation_op
from tensorrt_llm._torch.cute_dsl_utils import (
    IS_CUTLASS_DSL_AVAILABLE,
    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
)
from tensorrt_llm._torch.models import modeling_dspark as dspark
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings.BuildInfo import is_cuda_architecture_built

_ROPE_DIM = 64
_IS_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_H8_SWITCH = "TRTLLM_ENABLE_DSPARK_SM103_H8"
_H8_OP = "try_dspark_attention_h8_sm103"
_compile_h8_fallback = lru_cache(maxsize=1)(attention_op._compile_dspark_attention)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or get_sm_version() not in (100, 103, 107),
    reason="DSpark CuteDSL attention requires an SM100, SM103 or SM107 CUDA GPU",
)


def _make_inputs(
    seed=0,
    batch=2,
    block=6,
    heads=128,
    page_size=32,
    positions=None,
    valid_lengths=None,
    capacities=None,
    extra_pages=0,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    if positions is None:
        positions = [1 + (37 * i) % 386 for i in range(batch)]
    batch = len(positions)
    positions = torch.tensor(positions, device=device, dtype=torch.int64)
    lengths = (
        positions.clamp(max=128)
        if valid_lengths is None
        else torch.tensor(valid_lengths, device=device, dtype=torch.int64)
    )
    capacities = torch.tensor(
        [512] * batch if capacities is None else capacities, device=device, dtype=torch.int64
    )
    pages_per_request = 512 // page_size
    num_pages = batch * pages_per_request + extra_pages
    # Both the pool and table rows have padding, as in managed cache views.
    storage = torch.randn(num_pages, 3, page_size, 512, device=device, dtype=torch.bfloat16)
    table_storage = torch.full((batch, pages_per_request + 1), -1, device=device, dtype=torch.int32)
    tables = table_storage[:, :pages_per_request]
    tables.copy_(
        torch.randperm(num_pages, device=device, dtype=torch.int32)[
            : batch * pages_per_request
        ].reshape(batch, pages_per_request)
    )
    tables[capacities == 0] = -1
    freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 1024, device=device)
    block_freqs = freqs[positions[:, None] + 1 + torch.arange(block, device=device)]
    return dict(
        q=torch.randn(batch, block, heads, 512, device=device, dtype=torch.bfloat16),
        draft_block=torch.randn(batch, 8, 512, device=device, dtype=torch.bfloat16),
        kv_pages=storage[:, 1],
        block_tables=tables,
        positions=positions,
        valid_lengths=lengths,
        capacities=capacities,
        attn_sink=torch.randn(heads, device=device),
        inverse_rope_freqs=torch.view_as_real(block_freqs).contiguous(),
        softmax_scale=512**-0.5,
    )


def _legacy_valid_len(start_pos):
    return (start_pos.long() + 1).clamp(max=128)


def _prepare_attention_inputs(main_kv, block_kv, kv_cache, slots, start_pos):
    kv_cache[slots.long(), (start_pos % kv_cache.shape[1]).long()] = main_kv
    draft_block = block_kv.new_zeros((block_kv.shape[0], 8, block_kv.shape[2]))
    draft_block[:, : block_kv.shape[1]].copy_(block_kv)
    return draft_block, slots.to(torch.int32), start_pos.to(torch.int32)


def _with_row_padding(x: torch.Tensor, padding: int = 128) -> torch.Tensor:
    storage = torch.empty((*x.shape[:-1], x.shape[-1] + padding), device=x.device, dtype=x.dtype)
    padded = storage[..., : x.shape[-1]]
    padded.copy_(x)
    return padded


def _reference(
    q: torch.Tensor,
    draft_block: torch.Tensor,
    kv_pages: torch.Tensor,
    block_tables: torch.Tensor,
    positions: torch.Tensor,
    valid_lengths: torch.Tensor,
    capacities: torch.Tensor,
    attn_sink: torch.Tensor,
    inverse_rope_freqs: torch.Tensor,
    softmax_scale: float,
    *,
    accum_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Gather absolute context positions and compute sink attention independently."""
    tables = block_tables.cpu()
    outputs = []
    for row, (end, length, capacity) in enumerate(
        zip(positions.tolist(), valid_lengths.tolist(), capacities.tolist())
    ):
        tokens = list(range(max(0, end - min(128, length)), min(end, capacity)))
        if tokens:
            pages = [int(tables[row, token // kv_pages.shape[1]]) for token in tokens]
            offsets = [token % kv_pages.shape[1] for token in tokens]
            context = kv_pages[pages, offsets]
            kv = torch.cat((context, draft_block[row, : q.shape[1]]))
        else:
            kv = draft_block[row, : q.shape[1]]
        kv = kv.to(accum_dtype)
        scores = torch.einsum("shd,td->sht", q[row].to(accum_dtype), kv) * softmax_scale
        sink = attn_sink.to(accum_dtype)[None, :, None].expand(q.shape[1], -1, 1)
        probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        outputs.append(torch.einsum("sht,td->shd", probs, kv).to(q.dtype))
    return dspark._rope_last_dims_batched(
        torch.stack(outputs),
        _ROPE_DIM,
        torch.view_as_complex(inverse_rope_freqs),
        inverse=True,
    )


@pytest.mark.parametrize(
    ("invalid_case", "reason"),
    [
        ("q_dtype", "q dtype must be BF16"),
        ("head_count", "q must have (8, 16, 32, 64, 128) heads"),
        ("block_size", "draft block size must be 1 to 8"),
        ("valid_len_dtype", "valid_len must use INT64"),
        ("freqs_shape", "inverse_rope_freqs shape must be"),
        ("q_alignment", "q and kv_cache must be 16-byte aligned"),
    ],
)
def test_fused_dsv4_dspark_attention_support_gate_logs_rejection(monkeypatch, invalid_case, reason):
    import tensorrt_llm._torch.custom_ops.dspark_attention_custom_op as dspark_attention_op

    paged_inputs = _make_inputs()
    q = paged_inputs["q"]
    kv_cache = torch.empty(q.shape[0], 128, 512, dtype=q.dtype, device=q.device)
    start_pos = paged_inputs["positions"]
    sink = paged_inputs["attn_sink"]
    freqs = paged_inputs["inverse_rope_freqs"]
    inputs = [q, kv_cache, _legacy_valid_len(start_pos), sink, freqs]
    if invalid_case == "q_dtype":
        inputs[0] = q.float()
    elif invalid_case == "head_count":
        inputs[0] = q[:, :, :96].contiguous()
        inputs[3] = sink[:96].contiguous()
    elif invalid_case == "block_size":
        inputs[0] = q.repeat(1, 2, 1, 1)[:, :9].contiguous()
    elif invalid_case == "valid_len_dtype":
        inputs[2] = inputs[2].to(torch.int32)
    elif invalid_case == "q_alignment":
        inputs[0] = q.new_empty(q.numel() + 1)[1:].view_as(q)
    else:
        inputs[4] = freqs[:, :, :-1].contiguous()

    messages = []
    monkeypatch.setattr(
        dspark_attention_op.logger,
        "debug_once",
        lambda *message, key: messages.append((" ".join(map(str, message)), key)),
    )

    assert not dspark_attention_op.is_fused_dsv4_dspark_attention_supported(*inputs)
    assert len(messages) == 1
    assert reason in messages[0][0]
    assert messages[0][1][0] == "fused_dsv4_dspark_attention_unsupported"


@pytest.mark.parametrize(
    "invalid_case,reason",
    [
        ("q_dtype", "must use BF16"),
        ("block_size", "block size must be one of"),
        ("heads", r"num_heads must be one of \(8, 16, 32, 64, 128\), got 24"),
        ("page_size", "page size must be one of"),
        ("page_stride", "positive 16-byte-aligned page stride"),
        ("draft_shape", "draft KV must have shape"),
        ("draft_layout", "must be contiguous"),
        ("draft_alignment", "must have 16-byte-aligned base addresses"),
        ("table_dtype", "contiguous INT32 rows"),
        ("table_layout", "contiguous INT32 rows"),
        ("positions", "positions must be a contiguous INT64"),
        ("valid_lengths", "valid lengths must be a contiguous INT64"),
        ("capacities", "capacities must be a contiguous INT64"),
        ("sink_dtype", "sink must be FP32"),
        ("freqs_shape", "inverse RoPE frequencies must be FP32"),
    ],
)
def test_fused_dsv4_dspark_attention_rejects_invalid_inputs_before_launch(
    monkeypatch, invalid_case, reason
):
    inputs = _make_inputs()
    if invalid_case == "q_dtype":
        inputs["q"] = inputs["q"].float()
    elif invalid_case == "block_size":
        inputs["q"] = inputs["q"].repeat(1, 2, 1, 1)[:, :9].contiguous()
    elif invalid_case == "heads":
        inputs["q"] = inputs["q"][:, :, :24].contiguous()
    elif invalid_case == "page_size":
        inputs["kv_pages"] = inputs["kv_pages"][:, :24]
    elif invalid_case == "page_stride":
        inputs["kv_pages"] = inputs["kv_pages"][:1].expand_as(inputs["kv_pages"])
    elif invalid_case == "draft_shape":
        inputs["draft_block"] = inputs["draft_block"][:, :7].contiguous()
    elif invalid_case == "draft_layout":
        inputs["draft_block"] = F.pad(inputs["draft_block"], (0, 128))[..., :512]
    elif invalid_case == "draft_alignment":
        draft = inputs["draft_block"]
        inputs["draft_block"] = draft.new_empty(draft.numel() + 1)[1:].view_as(draft)
    elif invalid_case == "table_dtype":
        inputs["block_tables"] = inputs["block_tables"].long()
    elif invalid_case == "table_layout":
        inputs["block_tables"] = inputs["block_tables"][:, ::2]
    elif invalid_case in ("positions", "valid_lengths", "capacities"):
        inputs[invalid_case] = inputs[invalid_case].int()
    elif invalid_case == "sink_dtype":
        inputs["attn_sink"] = inputs["attn_sink"].bfloat16()
    else:
        inputs["inverse_rope_freqs"] = inputs["inverse_rope_freqs"][:, :, :-1].contiguous()

    def unexpected_launch(*args):
        pytest.fail("invalid inputs reached compilation or a kernel launch")

    monkeypatch.setattr(attention_op, "_get_dspark_arch_str", lambda: "sm_100")
    arch = attention_op._get_dspark_arch_str()
    key = (6, 128, 32, arch, False, attention_op._fold_draft_for_arch(arch))
    monkeypatch.setattr(attention_op, "_dspark_attention_kernel_cache", {key: unexpected_launch})
    monkeypatch.setattr(attention_op, "_compile_dspark_attention", unexpected_launch)
    with pytest.raises(ValueError, match=reason):
        attention_op.fused_dsv4_dspark_attention(**inputs)


def _write_reference(cache, main_kv, inputs):
    cache = cache.clone()
    for row, (end, capacity) in enumerate(
        zip(inputs["positions"].tolist(), inputs["capacities"].tolist())
    ):
        token = end - 1
        if 0 <= token < capacity:
            page = int(inputs["block_tables"][row, token // cache.shape[1]])
            cache[page, token % cache.shape[1]] = main_kv[row, 0]
    return cache


@triton.jit
def _copy_queries_with_early_pdl(
    src: tl.tensor, dst: tl.tensor, delay_ns: tl.constexpr, BLOCK: tl.constexpr
) -> None:
    tl.extra.cuda.gdc_launch_dependents()
    start = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )
    now = start
    while now - start < delay_ns:
        now = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
        )
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offsets, tl.load(src + offsets))


def _require_h8_native() -> Callable[..., torch.Tensor | None]:
    if not is_cuda_architecture_built(103):
        pytest.skip("TensorRT-LLM was built without SM103")
    return torch.ops.trtllm.try_dspark_attention_h8_sm103


@pytest.mark.skipif(not _IS_SM103, reason="Native DSpark H8 requires SM103")
@pytest.mark.parametrize(
    ("batch", "block", "page_size", "pdl"), [(4, 5, 32, False), (8, 8, 128, True)]
)
def test_dspark_h8_rule2_cuda_graph(
    batch: int, block: int, page_size: int, pdl: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.kernels.blackwell import utils as blackwell_utils

    native = _require_h8_native()
    monkeypatch.delenv(_H8_SWITCH, raising=False)
    # the import-time PDL switch the launch reads
    monkeypatch.setattr(blackwell_utils, "TRTLLM_ENABLE_PDL", pdl)
    inputs = _make_inputs(
        heads=8,
        block=block,
        page_size=page_size,
        positions=[390, 257, 0, 130] * (batch // 4),
        valid_lengths=[128, 128, 0, 3] * (batch // 4),
        capacities=[512, 240, 0, 512] * (batch // 4),
    )
    # The column containing position 256 is inside the window but beyond capacity.
    inputs["block_tables"][1, 256 // page_size] = -1
    # Zero logits and no history give each draft row weight 1/(block + 1).
    # These BF16 products round to equal magnitudes before the rotary subtraction.
    pair = (1.5078125, -1.515625) if block == 5 else (1.15625, -1.1640625)
    inputs["attn_sink"][0] = 0
    inputs["draft_block"][2].zero_()
    inputs["draft_block"][2, 0, 448:450] = torch.tensor(pair, device="cuda", dtype=torch.bfloat16)
    inputs["inverse_rope_freqs"][2, :, 0].fill_(2**-0.5)
    checked = Mock(wraps=native)

    def forward(q: torch.Tensor) -> torch.Tensor:
        return attention_op.fused_dsv4_dspark_attention(**(inputs | {"q": q}), pdl=True)

    def checked_native(*args: torch.Tensor | float | bool) -> torch.Tensor:
        assert args[-1] is pdl
        out = checked(*args)
        assert out is not None
        return out

    monkeypatch.setattr(torch.ops.trtllm, _H8_OP, checked_native)
    assert native(*((inputs | {"q": inputs["q"].half()}).values()), pdl) is None
    queries = inputs["q"]
    assert forward(queries).dtype == torch.bfloat16
    assert checked.call_count == 1
    new_queries = torch.randn_like(queries)

    def update_queries() -> None:
        if pdl:
            _copy_queries_with_early_pdl[(queries.numel() // 4096,)](
                new_queries,
                queries,
                200_000,
                BLOCK=4096,
                # pyrefly: ignore [unexpected-keyword]
                launch_pdl=True,
            )
        else:
            queries.copy_(new_queries)

    update_queries()
    graph = torch.cuda.CUDAGraph(keep_graph=pdl)
    with torch.cuda.graph(graph):
        update_queries()
        captured = forward(queries)
        chained = forward(captured)
    assert checked.call_count == 3
    if pdl:
        from cuda.bindings import driver as cu

        if hasattr(cu, "CUgraphEdgeData"):
            handle = cu.CUgraph(init_value=graph.raw_cuda_graph())
            err, _, _, _, count = cu.cuGraphGetEdges(handle, 0)
            assert err == cu.CUresult.CUDA_SUCCESS
            err, _, _, edges, _ = cu.cuGraphGetEdges(handle, count)
            assert err == cu.CUresult.CUDA_SUCCESS
            # CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
            assert sum(edge.type == 1 for edge in edges) == 2

    for start in (127, 257):
        inputs["positions"][0] = start
        inputs["valid_lengths"][0] = min(start, 128)
        new_queries.normal_()
        new_queries[2].zero_()
        queries.zero_()
        graph.replay()
        assert checked.call_count == 3
        assert captured[2, :, 0, 448].abs().amax().item() < 5e-8
        for out, q in ((captured, new_queries), (chained, captured)):
            expected = _reference(**(inputs | {"q": q}), accum_dtype=torch.float64)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out, expected, rtol=5e-2, atol=3e-2)
            cosine = F.cosine_similarity(out.double(), expected.double(), dim=-1).amin().item()
            assert cosine >= 0.999998, f"Minimum Rule-2 cosine was {cosine:.9f}"


@pytest.mark.skipif(not _IS_SM103, reason="Tests the SM103 H8 dispatch and fallback")
@pytest.mark.parametrize("mode", ["enabled", "disabled", "missing", "declined", "fault"])
def test_dspark_h8_warmup_preserves_graph_fallback(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = None if mode == "missing" else Mock(return_value=None)
    if mode == "enabled":
        native = Mock(wraps=_require_h8_native())
    monkeypatch.setenv(_H8_SWITCH, "0" if mode == "disabled" else str(True))
    monkeypatch.setattr(torch.ops.trtllm, _H8_OP, native, raising=False)
    monkeypatch.setattr(attention_op, "_dspark_attention_kernel_cache", {})
    monkeypatch.setattr(attention_op, "_compile_dspark_attention", _compile_h8_fallback)
    if mode == "fault":
        monkeypatch.setattr(
            torch.cuda, "synchronize", Mock(side_effect=RuntimeError("native CUDA fault"))
        )
        with pytest.raises(RuntimeError, match="native CUDA fault"):
            attention_op.warmup_fused_dsv4_dspark_attention(5, 1e-6, 8)
        return
    attention_op.warmup_fused_dsv4_dspark_attention(5, 1e-6, 8)
    if native is not None:
        assert native.call_count == int(mode in ("enabled", "declined"))

    for batch in (5, 7) if mode == "enabled" else (4, 5):
        inputs = _make_inputs(heads=8, batch=batch, block=5, page_size=128)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = attention_op.fused_dsv4_dspark_attention(**inputs)
        graph.replay()
        torch.testing.assert_close(captured, _reference(**inputs), rtol=5e-2, atol=3e-2)
    if native is not None:
        assert native.call_count == {"enabled": 1, "disabled": 0, "declined": 2}[mode]


@pytest.mark.parametrize("sms", [(100, 103), (103, 100)])
def test_dspark_h8_checks_query_device_and_switch(
    sms: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    native = Mock()
    monkeypatch.setattr(torch.ops.trtllm, _H8_OP, native, raising=False)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device: divmod(sms[device.index], 10)
    )
    sm103 = torch.device("cuda", sms.index(103))
    sm100 = torch.device("cuda", sms.index(100))
    monkeypatch.setenv(_H8_SWITCH, str(True))
    assert attention_op._get_dspark_h8_op(sm103, 8, 4) is native
    assert attention_op._get_dspark_h8_op(sm100, 8, 4) is None
    monkeypatch.setenv(_H8_SWITCH, "typo")
    with pytest.raises(ValueError, match=_H8_SWITCH):
        attention_op._get_dspark_h8_op(sm103, 8, 8)
    assert attention_op._get_dspark_h8_op(sm103, 8, 5) is None
    monkeypatch.setattr(torch.ops.trtllm, _H8_OP, None)
    assert attention_op._get_dspark_h8_op(sm103, 8, 8) is None


@pytest.mark.parametrize(
    "heads,block,page_size",
    [(h, b, p) for h in (64, 128) for b in (5, 6) for p in (16, 32, 64, 128, 256)]
    + [(h, b, 128) for h in (64, 128) for b in (1, 3, 8)],
)
def test_fused_dsv4_dspark_attention_matches_reference(heads, block, page_size):
    inputs = _make_inputs(
        29,
        heads=heads,
        block=block,
        page_size=page_size,
        positions=[0, 1, 17, 32, 33, 63, 64, 65, 127, 128, 129, 193, 257, 390, 99]
        + [149, 191, 213, 300],
        valid_lengths=[0, 1, 1, 3, 32, 1, 1, 127, 1, 0, 2, 127, 32, 3, 128] + [128] * 4,
        capacities=[512] * 10 + [128] + [512] * 3 + [0] + [512] * 4,
    )
    original_cache = inputs["kv_pages"].clone()
    expected = _reference(**inputs)
    actual = attention_op.fused_dsv4_dspark_attention(**inputs)
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=3e-2)
    torch.testing.assert_close(inputs["kv_pages"], original_cache, rtol=0, atol=0)


@pytest.mark.parametrize("heads,block,page_size", [(64, 5, 64), (128, 6, 128), (64, 8, 256)])
def test_fused_dsv4_dspark_attention_pdl_is_bitwise(heads, block, page_size, monkeypatch):
    """The programmatic-dependent launch (every arch the kernel compiles for, SM107 included) gives the bits of the
    plain launch, eagerly and on a CUDA-graph replay: only its setup runs before the dependency wait."""
    inputs = _make_inputs(
        11,
        heads=heads,
        block=block,
        page_size=page_size,
        positions=[0, 17, 63, 64, 129, 257, 390, 99, 149, 213, 300],
        valid_lengths=[0, 3, 1, 32, 2, 127, 3, 3, 1, 64, 128],
        capacities=[512] * 11,
    )
    from tensorrt_llm._torch.kernels.blackwell import utils as blackwell_utils

    # the import-time PDL switch the launch reads (on by default)
    monkeypatch.setattr(blackwell_utils, "TRTLLM_ENABLE_PDL", True)
    assert attention_op._attention_pdl(True, attention_op._get_dspark_arch_str())
    plain = attention_op.fused_dsv4_dspark_attention(**inputs, pdl=False)
    pdl = attention_op.fused_dsv4_dspark_attention(**inputs, pdl=True)
    assert torch.equal(plain.view(torch.int16), pdl.view(torch.int16))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attention_op.fused_dsv4_dspark_attention(**inputs, pdl=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph, keep = torch.cuda.CUDAGraph(), {}
    with torch.cuda.graph(graph, stream=stream):
        keep["out"] = attention_op.fused_dsv4_dspark_attention(**inputs, pdl=True)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(plain.view(torch.int16), keep["out"].view(torch.int16))


@pytest.mark.parametrize(
    "heads,page_size,batch_repeats,page_write",
    [
        pytest.param(64, 32, 1, False, id="64-32-1"),
        pytest.param(128, 64, 1, False, id="128-64-1"),
        pytest.param(128, 256, 1, False, id="128-256-1"),
        pytest.param(128, 64, 64, False, id="128-64-64"),
        pytest.param(128, 256, 1, True, id="managed_page_write_256"),
    ],
)
def test_fused_dsv4_dspark_attention_cuda_graph_replay(
    heads, page_size, batch_repeats, page_write, monkeypatch
):
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    cache = {}
    monkeypatch.setattr(attention_op, "_dspark_attention_kernel_cache", cache)
    inputs = _make_inputs(
        3,
        heads=heads,
        page_size=page_size,
        positions=[257, 5, 390] * batch_repeats,
        capacities=[512, 512, 0] * batch_repeats,
    )
    batch = 3 * batch_repeats
    block_x = torch.randn(batch, 6, 512, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 1024, device="cuda")
    block_freqs = inputs["inverse_rope_freqs"].view(-1, 32, 2)
    main_x = torch.randn(batch, 1, 512, device="cuda", dtype=torch.bfloat16) if page_write else None
    main_freqs = torch.view_as_real(freqs[inputs["positions"]]).contiguous() if page_write else None

    def forward():
        if main_x is not None and main_freqs is not None:
            preparation_op.cute_dsl_dspark_rmsnorm_rope_page_write(
                main_x,
                weight,
                main_freqs,
                inputs["kv_pages"],
                inputs["block_tables"],
                inputs["positions"],
                inputs["capacities"],
                1e-6,
            )
        draft = preparation_op.cute_dsl_dspark_rmsnorm_rope_draft_block(
            block_x, weight, block_freqs, 1e-6
        )
        output = attention_op.fused_dsv4_dspark_attention(
            **(inputs | {"draft_block": draft}), pdl=page_write
        )
        return output, draft

    forward()
    arch = attention_op._get_dspark_arch_str()
    # the launch is a programmatic dependent wherever the op says so (SM107 too, TRTLLM_ENABLE_PDL read at import)
    assert set(cache) == {
        (
            6,
            heads,
            page_size,
            arch,
            attention_op._attention_pdl(page_write, arch),
            attention_op._fold_draft_for_arch(arch),
        )
    }
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, draft = forward()
    ends = (17, 65, 127, 128, 129, 193, 255)
    if page_write:
        ends += (256, 257, 383)
    full_tables = inputs["block_tables"][:2].clone()
    for end in ends:
        inputs["positions"][:2].copy_(torch.tensor([end, end + 1], device="cuda"))
        lengths = [128 if end >= 256 else 127, 1, 128]
        inputs["valid_lengths"].copy_(torch.tensor(lengths * batch_repeats, device="cuda"))
        inputs["block_tables"][:2].copy_(full_tables.roll(end, dims=1))
        if page_write:
            # Native PRIVATE tables retain only the live window; capacity is
            # the addressable table extent, including unmapped columns.
            for row, position in enumerate((end, end + 1)):
                first = max(0, position - min(128, lengths[row])) // page_size
                last = (position + page_size - 1) // page_size
                inputs["block_tables"][row, :first] = -1
                inputs["block_tables"][row, last:] = -1
        inputs["kv_pages"].normal_()
        block_x.normal_()
        block_phases = freqs[inputs["positions"][:, None] + 1 + torch.arange(6, device="cuda")]
        inputs["inverse_rope_freqs"].copy_(torch.view_as_real(block_phases))
        expected_block = _norm_rope(block_x, weight, block_phases)
        expected_draft = F.pad(expected_block, (0, 0, 0, 2))
        expected_cache = inputs["kv_pages"].clone()
        if main_x is not None and main_freqs is not None:
            main_x.normal_()
            main_freqs.copy_(torch.view_as_real(freqs[inputs["positions"]]))
            expected_main = _norm_rope(main_x, weight, freqs[inputs["positions"]][:, None])
            expected_cache = _write_reference(expected_cache, expected_main, inputs)
        # The independent Torch oracle reads the current page table and page data.
        expected = _reference(
            **(inputs | {"kv_pages": expected_cache, "draft_block": expected_draft})
        )
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=5e-2, atol=3e-2)
        if page_write:
            torch.testing.assert_close(inputs["kv_pages"], expected_cache, rtol=2e-2, atol=2e-2)
        else:
            torch.testing.assert_close(inputs["kv_pages"], expected_cache, rtol=0, atol=0)
        torch.testing.assert_close(draft, expected_draft, rtol=2e-2, atol=2e-2)
        assert torch.count_nonzero(draft[:, 6:]) == 0


def _ring_inputs(seed, heads, block, starts, valid_lengths):
    """The production window layout: one 128-row ring page per request, both table columns
    aliasing it, ``end`` shifted by the window (``_dspark_ring_attention_metadata``)."""
    inputs = _make_inputs(seed, heads=heads, block=block, page_size=128, positions=starts)
    batch = len(starts)
    starts = torch.tensor(starts, device="cuda", dtype=torch.int64)
    inputs["kv_pages"] = torch.randn(batch, 128, 512, device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(batch, device="cuda", dtype=torch.int32)
    inputs["block_tables"] = torch.stack((rows, rows), dim=1)
    inputs["positions"] = starts % 128 + 129
    inputs["valid_lengths"] = torch.tensor(valid_lengths, device="cuda", dtype=torch.int64)
    inputs["capacities"] = torch.full_like(starts, 256)
    return inputs


@pytest.mark.skipif(get_sm_version() != 107, reason="The split-KV kernel serves SM107")
@pytest.mark.parametrize("batch,block", [(1, 5), (3, 5), (4, 6)])
def test_split_kv_attention_matches_unsplit_kernel(monkeypatch, batch, block):
    """The split-KV kernel (8 heads, a small batch) on the production ring layout against the unsplit kernel and the
    FP32 oracle, eagerly and in replayed graphs whose every input changes, with PDL."""
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark import split_kv_attention

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    heads = 8
    starts, lengths = [300, 1, 70, 129][:batch], [128, 1, 64, 127][:batch]
    inputs = _ring_inputs(5, heads, block, starts, lengths)
    assert split_kv_attention.dspark_split_kv_applies(batch, block, heads, inputs["q"].device)
    split_applies = attention_op.dspark_split_kv_applies

    def every():
        split = attention_op.fused_dsv4_dspark_attention(**inputs, pdl=True)
        monkeypatch.setattr(attention_op, "dspark_split_kv_applies", lambda *args: False)
        plain = attention_op.fused_dsv4_dspark_attention(**inputs, pdl=True)
        monkeypatch.setattr(attention_op, "dspark_split_kv_applies", split_applies)
        return split, plain

    def check(split, plain):
        expected = _reference(**inputs)
        torch.testing.assert_close(split, expected, rtol=5e-2, atol=3e-2)
        torch.testing.assert_close(plain, expected, rtol=5e-2, atol=3e-2)
        torch.testing.assert_close(split, plain, rtol=5e-2, atol=3e-2)

    check(*every())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = every()
    freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 1024, device="cuda")
    for step in range(4):
        inputs["positions"].copy_((inputs["positions"] + 37 * (step + 1)) % 128 + 129)
        inputs["valid_lengths"].copy_(inputs["valid_lengths"].flip(0))
        for name in ("q", "draft_block", "kv_pages", "attn_sink"):
            inputs[name].normal_()
        phases = freqs[inputs["positions"][:, None] % 900 + torch.arange(block, device="cuda")]
        inputs["inverse_rope_freqs"].copy_(torch.view_as_real(phases))
        graph.replay()
        check(*captured)


@pytest.mark.parametrize("num_heads", [64, 128])
def test_warmup_is_best_effort(monkeypatch, num_heads):
    import tensorrt_llm._torch.custom_ops.dspark_attention_custom_op as dspark_attention_op

    warnings = []
    monkeypatch.setattr(dspark_attention_op, "_get_dspark_arch_str", lambda: "sm_100")
    monkeypatch.setattr(
        dspark_attention_op,
        "cute_dsl_dspark_rmsnorm_rope_cache_write",
        lambda *args: (_ for _ in ()).throw(RuntimeError("synthetic compile failure")),
    )
    monkeypatch.setattr(dspark_attention_op.logger, "warning", warnings.append)

    dspark_attention_op.warmup_fused_dsv4_dspark_attention(5, 1e-6, num_heads)

    assert len(warnings) == 1
    assert "self-JIT on first use" in warnings[0]
    assert "synthetic compile failure" in warnings[0]


def test_self_jit_reuses_one_kernel_across_runtime_shapes_and_scales(monkeypatch):
    assert [attention_op._get_dspark_arch_str(sm) for sm in (100, 103, 107)] == [
        "sm_100",
        "sm_103",
        "sm_107",
    ]
    assert all(attention_op._get_dspark_arch_str(sm) is None for sm in (90, 101, 109))
    cache = {}
    monkeypatch.setattr(attention_op, "_dspark_attention_kernel_cache", cache)
    for batch in (1, 3, 32):
        inputs = _make_inputs(17 + batch, batch=batch, extra_pages=batch + 41)
        if batch == 3:
            inputs["kv_pages"] = inputs["kv_pages"].clone()
            inputs["block_tables"] = inputs["block_tables"].clone()
        inputs["softmax_scale"] *= 0.5 if batch % 2 == 0 else 1
        expected = _reference(**inputs)
        actual = attention_op.fused_dsv4_dspark_attention(**inputs)
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=3e-2)
        assert len(cache) == 1
        if batch == 1:

            def unexpected_compile(*args):
                pytest.fail("runtime shape or scale change caused recompilation")

            monkeypatch.setattr(attention_op, "_compile_dspark_attention", unexpected_compile)


def test_compile_without_real_specimens_and_cached_wrapper_avoids_views(monkeypatch):
    arch_str = attention_op._get_dspark_arch_str()

    def unexpected_compile_op(*args, **kwargs):
        pytest.fail("DSpark compilation used a real tensor specimen")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", unexpected_compile_op)
        patch.setattr(torch, "empty_like", unexpected_compile_op)
        patch.setattr(attention_op.cute.runtime, "from_dlpack", unexpected_compile_op)
        fold = attention_op._fold_draft_for_arch(arch_str)
        compiled = attention_op._compile_dspark_attention(5, arch_str, 32, 128, False, fold)
    monkeypatch.setattr(
        attention_op,
        "_dspark_attention_kernel_cache",
        {(5, 128, 32, arch_str, False, fold): compiled},
    )
    inputs = _make_inputs(41, block=5, positions=[257, 9])

    def unexpected_host_op(*args, **kwargs):
        pytest.fail("cached DSpark host wrapper used a Python tensor conversion or view")

    monkeypatch.setattr(attention_op.cute.runtime, "from_dlpack", unexpected_host_op)
    monkeypatch.setattr(torch.cuda, "current_stream", unexpected_host_op)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", unexpected_host_op)
    for method in ("permute", "unsqueeze", "reshape"):
        monkeypatch.setattr(torch.Tensor, method, unexpected_host_op)
    output = attention_op.fused_dsv4_dspark_attention(**inputs)
    assert output.shape == inputs["q"].shape


def test_attention_cache_miss_rejects_cuda_graph_capture(monkeypatch):
    inputs = _make_inputs(43, block=5)
    monkeypatch.setattr(attention_op, "_dspark_attention_kernel_cache", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("compiler or allocation was called before the capture guard")

    monkeypatch.setattr(attention_op, "_compile_dspark_attention", unexpected_compile)
    monkeypatch.setattr(torch, "empty_like", unexpected_compile)
    with pytest.raises(RuntimeError, match="must run eagerly before graph capture"):
        attention_op.fused_dsv4_dspark_attention(**inputs)


def test_preparation_cache_misses_reject_cuda_graph_capture(monkeypatch):
    preparation_op._compile_dspark_rmsnorm_rope_cache_write.cache_clear()
    preparation_op._compile_dspark_rmsnorm_rope_draft_block.cache_clear()
    preparation_op._compile_dspark_paged_backfill.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("preparation compiler was called during CUDA graph capture")

    monkeypatch.setattr(preparation_op.cute, "compile", unexpected_compile)
    with pytest.raises(RuntimeError, match="cache-write must be warmed up"):
        preparation_op._compile_dspark_rmsnorm_rope_cache_write(1e-6)
    with pytest.raises(RuntimeError, match="draft-block must be warmed up"):
        preparation_op._compile_dspark_rmsnorm_rope_draft_block(5, 1e-6)
    with pytest.raises(RuntimeError, match="paged backfill must be warmed up"):
        preparation_op._compile_dspark_paged_backfill(3, 128, 1e-6, torch.cuda.current_device())


def test_context_page_writer_supports_more_than_65535_tokens():
    from tensorrt_llm._torch.attention.kernels.dspark import (
        _write_context_kernel,
        write_dspark_context,
    )

    batch, tokens, dim, page_size = 2, 65536, 4, 128
    values = torch.randn(batch, tokens, dim, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(1, tokens + 1, device="cuda").expand(batch, -1).clone()
    positions[:, 0] = 0
    positions[0, -1] = tokens + 1
    mask = torch.ones_like(positions, dtype=torch.bool)
    mask[:, 1::17] = False
    tables = torch.arange(batch * tokens // page_size, device="cuda", dtype=torch.int32).view(
        batch, -1
    )
    tables = F.pad(tables, (0, 1), value=-1)[:, :-1]
    tables[0, 5] = -1
    capacities = torch.tensor([tokens + 1, tokens - 5], device="cuda")
    pool = torch.full((tables.numel(), page_size, dim), -1.0, device="cuda", dtype=values.dtype)
    tables[0, 6] = pool.shape[0]
    expected = pool.clone()
    logical = (positions - 1).clamp(min=0)
    columns = logical // page_size
    pages = tables.gather(1, columns.clamp_max(tables.shape[1] - 1)).long()
    valid = (
        mask
        & (positions > 0)
        & (logical < capacities[:, None])
        & (columns < tables.shape[1])
        & (pages >= 0)
        & (pages < pool.shape[0])
    )
    expected[pages[valid], (logical % page_size)[valid]] = values[valid]
    write_dspark_context(values, positions, mask, pool, tables, capacities)
    torch.testing.assert_close(pool, expected, rtol=0, atol=0)

    compiled = triton_num_compiled(_write_context_kernel)
    for width in (1, 3, 16, 128):
        updated = -values[1:, :width]
        write_dspark_context(
            updated,
            positions[1:, :width],
            mask[1:, :width],
            pool,
            tables[1:],
            capacities[1:],
        )
        assert triton_num_compiled(_write_context_kernel) == compiled
        write_mask = valid[1:, :width]
        expected[pages[1:, :width][write_mask], (logical[1:, :width] % page_size)[write_mask]] = (
            updated[write_mask]
        )
        torch.testing.assert_close(pool, expected, rtol=0, atol=0)


def test_preparation_self_jit_covers_dynamic_batches(monkeypatch):
    preparation_op._compile_dspark_rmsnorm_rope_cache_write.cache_clear()
    preparation_op._compile_dspark_rmsnorm_rope_draft_block.cache_clear()
    weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    for batch in (1, 3, 32):
        inputs = _make_inputs(31 + batch, batch=batch)
        main = torch.randn(batch, 1, 512, device="cuda", dtype=torch.bfloat16)
        block = inputs["draft_block"][:, :6].contiguous()
        freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 1024, device="cuda")
        start = inputs["positions"]
        main_freqs = freqs[start][:, None]
        block_freqs = torch.view_as_complex(inputs["inverse_rope_freqs"])
        slots = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int64)
        cache = torch.randn(batch + 1, 128, 512, device="cuda", dtype=torch.bfloat16)
        expected_cache = cache.clone()
        expected_main = _norm_rope(main, weight, main_freqs)
        expected_cache[slots, start % 128] = expected_main[:, 0]
        expected_block = _norm_rope(block, weight, block_freqs)
        main_rope = torch.view_as_real(main_freqs).view(batch, 32, 2)
        block_rope = inputs["inverse_rope_freqs"].view(-1, 32, 2)
        if batch == 1:
            supports = preparation_op.is_fused_dspark_attention_preparation_supported
            tail = (block_rope, inputs["kv_pages"], slots, start)
            assert supports(
                main,
                block,
                weight,
                main_rope,
                *tail,
                block_tables=inputs["block_tables"],
                capacities=inputs["capacities"],
            )
            assert not supports(
                main, block, weight, main_rope, *tail, block_tables=inputs["block_tables"]
            )
            assert not supports(
                main,
                block,
                weight,
                F.pad(main_rope, (0, 0, 0, 1)),
                *tail,
                block_tables=inputs["block_tables"],
                capacities=inputs["capacities"],
            )
        actual_slots, cache_seqs = preparation_op.cute_dsl_dspark_rmsnorm_rope_cache_write(
            main,
            weight,
            main_rope,
            cache,
            slots,
            start,
            1e-6,
        )
        draft = preparation_op.cute_dsl_dspark_rmsnorm_rope_draft_block(
            block, weight, block_rope, 1e-6
        )
        torch.testing.assert_close(cache, expected_cache, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual_slots, slots.to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(cache_seqs, start.to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(draft[:, :6], expected_block, rtol=2e-2, atol=2e-2)
        assert torch.count_nonzero(draft[:, 6:]) == 0
    assert preparation_op._compile_dspark_rmsnorm_rope_cache_write.cache_info().misses == 1
    assert preparation_op._compile_dspark_rmsnorm_rope_draft_block.cache_info().misses == 1
    preparation_op._compile_dspark_paged_backfill.cache_clear()
    compile_kernel = preparation_op.cute.compile
    compile_devices = []

    def compile_on_device(*args, **kwargs):
        compile_devices.append(torch.cuda.current_device())
        return compile_kernel(*args, **kwargs)

    monkeypatch.setattr(preparation_op.cute, "compile", compile_on_device)
    caller = torch.cuda.current_device()
    cases = [(caller, 1), (caller, 3)]
    if torch.cuda.device_count() > 1:
        cases.append(((caller + 1) % torch.cuda.device_count(), 3))
    for device, batch in cases:
        with torch.cuda.device(device):
            inputs = _make_inputs(
                batch=batch,
                page_size=128,
                capacities=[512] * (batch - 1) + [0] if batch > 1 else [512],
            )
            width = min(batch, 2)
            positions = inputs["positions"][:, None] + torch.arange(width, device="cuda")
            mask = (inputs["capacities"] > 0)[:, None].expand_as(positions).clone()
            if width == 2:
                mask[0, 1] = False
            kv = torch.randn(batch, width, 3, 512, device="cuda", dtype=torch.bfloat16)
            norms = torch.randn(3, 512, device="cuda", dtype=kv.dtype)
            freqs_table = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 1024, device="cuda")
            freqs = freqs_table[positions]
            normalized = _norm_rope(kv, norms, freqs)
            pools = [inputs["kv_pages"].clone() for _ in range(3)]
            expected = list(pools)
            for frame in range(width):
                frame_inputs = inputs | {
                    "positions": positions[:, frame],
                    "capacities": inputs["capacities"].masked_fill(~mask[:, frame], 0),
                }
                expected = [
                    _write_reference(pool, normalized[:, frame : frame + 1, stage], frame_inputs)
                    for stage, pool in enumerate(expected)
                ]
        preparation_op.cute_dsl_dspark_paged_backfill(
            kv.flatten(2),
            norms,
            torch.view_as_real(freqs_table),
            mask,
            positions,
            inputs["block_tables"].contiguous(),
            inputs["capacities"],
            pools,
            1e-6,
        )
        assert torch.cuda.current_device() == caller
        for actual, reference in zip(pools, expected):
            torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-2)
    assert sorted(compile_devices) == sorted({device for device, _ in cases})


def _norm_rope(x, weight, freqs):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    normalized = (normalized * weight.float()).to(x.dtype)
    return dspark._rope_last_dims_batched(normalized, _ROPE_DIM, freqs)


def test_warmup_propagates_compile_failure(monkeypatch):
    inputs = _make_inputs(page_size=256)
    monkeypatch.setattr(attention_op, "_dspark_attention_kernel_cache", {})

    def fail_compile(*args):
        raise RuntimeError("synthetic compile failure")

    monkeypatch.setattr(attention_op, "_compile_dspark_attention", fail_compile)
    with pytest.raises(RuntimeError, match="synthetic compile failure"):
        attention_op.fused_dsv4_dspark_attention(**inputs)


def _attention_case(seed=0, start_positions=(40, 40), lengths=None, sink=None):
    inputs = _make_inputs(
        seed, block=5, page_size=256, positions=start_positions, valid_lengths=lengths
    )
    if sink is not None:
        inputs["attn_sink"].fill_(sink)
    inputs["inverse_rope_freqs"].zero_()
    inputs["inverse_rope_freqs"][..., 0] = 1
    output = attention_op.fused_dsv4_dspark_attention(**inputs)
    histories = []
    pages, tables = inputs["kv_pages"], inputs["block_tables"]
    for row, (end, length) in enumerate(zip(start_positions, inputs["valid_lengths"].tolist())):
        logical = torch.arange(end - length, end, device="cuda")
        history = pages[tables[row, logical // pages.shape[1]].long(), logical % pages.shape[1]]
        histories.append(torch.cat((history, inputs["draft_block"][row, :5])))
    return output, inputs["q"], histories, inputs["attn_sink"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sparse_attn_matches_loop_reference(seed):
    output, q, histories, sink = _attention_case(seed)
    expected = torch.empty_like(output)
    for row, kv in enumerate(histories):
        for token in range(q.shape[1]):
            scores = q[row, token].float() @ kv.float().T * 512**-0.5
            weights = torch.softmax(torch.cat((scores, sink[:, None]), dim=-1), dim=-1)
            expected[row, token] = (weights[:, :-1] @ kv.float()).to(output.dtype)
    torch.testing.assert_close(output, expected, rtol=5e-2, atol=3e-2)


def test_sparse_attn_no_sink_matches_sdpa():
    output, q, histories, _ = _attention_case(sink=float("-inf"))
    kv = torch.stack(histories).unsqueeze(1).expand(-1, 128, -1, -1)
    expected = F.scaled_dot_product_attention(q.transpose(1, 2), kv, kv).transpose(1, 2)
    torch.testing.assert_close(output, expected, rtol=5e-2, atol=3e-2)


def test_sparse_attn_sink_reduces_mass():
    no_sink, *_ = _attention_case(start_positions=(4,), sink=float("-inf"))
    with_sink, *_ = _attention_case(start_positions=(4,), sink=0.0)
    assert with_sink.abs().sum() < no_sink.abs().sum()


def test_sparse_attn_masked_indices_excluded():
    masked, q, histories, _ = _attention_case(start_positions=(5,), lengths=[3], sink=float("-inf"))
    kv = histories[0][None, None].expand(1, 128, -1, -1)
    expected = F.scaled_dot_product_attention(q.transpose(1, 2), kv, kv).transpose(1, 2)
    torch.testing.assert_close(masked, expected, rtol=5e-2, atol=3e-2)
    full, *_ = _attention_case(start_positions=(5,), lengths=[4], sink=float("-inf"))
    assert not torch.allclose(full, masked, rtol=1e-3, atol=1e-3)


def test_batched_attention_respects_partial_window_valid_len():
    actual, q, histories, sink = _attention_case(
        start_positions=(3, 10, 200), lengths=[0, 3, 128], sink=0.0
    )
    for row, kv in enumerate(histories):
        scores = torch.einsum("mhd,nd->mhn", q[row].float(), kv.float()) * 512**-0.5
        scores = torch.cat((scores, sink[None, :, None].expand(q.shape[1], -1, 1)), dim=-1)
        probs = torch.softmax(scores, dim=-1)[..., :-1]
        expected = torch.einsum("mhn,nd->mhd", probs, kv.float()).to(q.dtype)
        torch.testing.assert_close(actual[row], expected, rtol=5e-2, atol=3e-2)


@pytest.mark.skipif(
    get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The fused DSpark FP8 input producers require SM107 Rubin CuTe DSL",
)
def test_dspark_fp8_input_producers_match_reference_and_reuse_dynamic_m_compile():
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        _compile_dspark_concat_fp8_quant,
        _compile_dspark_rmsnorm_fp8_quant,
        cute_dsl_dspark_concat_fp8_quant,
        cute_dsl_dspark_rmsnorm_fp8_quant,
        precompile_dspark_fp8_input_fusions,
    )
    from tensorrt_llm._torch.models.modeling_dspark import _rmsnorm

    torch.manual_seed(53)
    hidden_dim = 1536
    eps = 1e-6
    weight = torch.randn(hidden_dim, device="cuda", dtype=torch.bfloat16)
    _compile_dspark_concat_fp8_quant.cache_clear()
    _compile_dspark_rmsnorm_fp8_quant.cache_clear()

    def active_scales(scale: torch.Tensor, rows: int) -> torch.Tensor:
        offsets = []
        quant_blocks = hidden_dim // 128
        for row in range(rows):
            for quant_block in range(quant_blocks):
                base = (
                    (row // 128) * quant_blocks * 512
                    + quant_block * 512
                    + (row % 32) * 16
                    + ((row % 128) // 32) * 4
                )
                offsets.extend(range(base, base + 4))
        return scale[torch.tensor(offsets, device=scale.device, dtype=torch.long)]

    missing = torch.randn(2, hidden_dim, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="not precompiled"):
        cute_dsl_dspark_concat_fp8_quant(missing[:1], missing[1:])
    with pytest.raises(RuntimeError, match="not precompiled"):
        cute_dsl_dspark_rmsnorm_fp8_quant(missing, weight, eps)

    _compile_dspark_concat_fp8_quant.cache_clear()
    _compile_dspark_rmsnorm_fp8_quant.cache_clear()
    precompile_dspark_fp8_input_fusions(hidden_dim, hidden_dim, eps)
    assert _compile_dspark_concat_fp8_quant.cache_info().misses == 1
    assert _compile_dspark_rmsnorm_fp8_quant.cache_info().misses == 1

    for first_rows, second_rows in ((1, 1), (3, 10), (64, 65)):
        first_storage = torch.randn(
            first_rows, hidden_dim + 128, device="cuda", dtype=torch.bfloat16
        )
        second_storage = torch.randn(
            second_rows, hidden_dim + 256, device="cuda", dtype=torch.bfloat16
        )
        first = first_storage[:, :hidden_dim]
        second = second_storage[:, :hidden_dim]
        if first_rows > 1:
            assert not first.is_contiguous()
        if second_rows > 1:
            assert not second.is_contiguous()

        expected_input = torch.cat((first, second), dim=0)
        expected_fp8, expected_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
            expected_input
        )
        actual_fp8, actual_scale = cute_dsl_dspark_concat_fp8_quant(first, second)
        torch.testing.assert_close(actual_fp8.float(), expected_fp8.float(), rtol=0, atol=0)
        torch.testing.assert_close(
            active_scales(actual_scale, first_rows + second_rows),
            active_scales(expected_scale, first_rows + second_rows),
            rtol=0,
            atol=0,
        )

        norm_storage = torch.randn(
            first_rows + second_rows,
            hidden_dim + 128,
            device="cuda",
            dtype=torch.bfloat16,
        )
        norm_input = norm_storage[:, :hidden_dim]
        expected_norm = _rmsnorm(norm_input, weight, eps)
        expected_fp8, expected_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
            expected_norm
        )
        actual_fp8, actual_scale = cute_dsl_dspark_rmsnorm_fp8_quant(norm_input, weight, eps)
        torch.testing.assert_close(actual_fp8.float(), expected_fp8.float(), rtol=0, atol=0)
        torch.testing.assert_close(
            active_scales(actual_scale, first_rows + second_rows),
            active_scales(expected_scale, first_rows + second_rows),
            rtol=0,
            atol=0,
        )

    # A block amax of exactly 448 * 2**k keeps the scale 2**k (byte 127 + k); 1e3 rounds up to
    # 4 (byte 129). One block per amax, the rest of each block at most half of it.
    boundary_amax = (448.0 * 2.0, 448.0 * 2.0**8, 448.0 * 2.0**40, 1.0e3)
    boundary_bytes = torch.tensor([128, 135, 167, 129], dtype=torch.uint8)
    boundary_blocks = torch.empty(len(boundary_amax), 128)
    for index, amax in enumerate(boundary_amax):
        boundary_blocks[index] = (torch.rand(128) - 0.5) * amax
        boundary_blocks[index, 7 * index + 3] = amax if index % 2 else -amax
    boundary_blocks = boundary_blocks.to(device="cuda", dtype=torch.bfloat16)
    assert torch.equal(
        boundary_blocks.float().abs().amax(dim=1),
        torch.tensor(boundary_amax, device="cuda").to(torch.bfloat16).float(),
    )
    rows = len(boundary_amax)

    # Concat producer: row r carries the boundary block in its quant block r.
    boundary_input = torch.randn(rows, hidden_dim, device="cuda", dtype=torch.bfloat16)
    for index in range(rows):
        boundary_input[index, index * 128 : (index + 1) * 128] = boundary_blocks[index]
    expected_fp8, expected_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(boundary_input)
    actual_fp8, actual_scale = cute_dsl_dspark_concat_fp8_quant(
        boundary_input[:1], boundary_input[1:]
    )
    torch.testing.assert_close(actual_fp8.float(), expected_fp8.float(), rtol=0, atol=0)
    actual_active = active_scales(actual_scale, rows)
    torch.testing.assert_close(actual_active, active_scales(expected_scale, rows), rtol=0, atol=0)
    quant_blocks = hidden_dim // 128
    for index in range(rows):
        offset = (index * quant_blocks + index) * 4
        assert torch.all(actual_active[offset : offset + 4].cpu() == boundary_bytes[index])

    # RMSNorm producer: +-1 inputs have an RMS of 1, so the weight sets each block amax.
    signs = torch.randint(0, 2, (rows, hidden_dim), device="cuda", dtype=torch.int32)
    norm_input = (signs * 2 - 1).to(torch.bfloat16)
    boundary_weight = torch.randn(hidden_dim, device="cuda", dtype=torch.bfloat16)
    boundary_weight[: rows * 128] = boundary_blocks.abs().flatten()
    expected_norm = _rmsnorm(norm_input, boundary_weight, eps)
    expected_fp8, expected_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(expected_norm)
    actual_fp8, actual_scale = cute_dsl_dspark_rmsnorm_fp8_quant(norm_input, boundary_weight, eps)
    torch.testing.assert_close(actual_fp8.float(), expected_fp8.float(), rtol=0, atol=0)
    actual_active = active_scales(actual_scale, rows)
    torch.testing.assert_close(actual_active, active_scales(expected_scale, rows), rtol=0, atol=0)
    for row in range(rows):
        for index in range(rows):
            offset = (row * quant_blocks + index) * 4
            assert torch.all(actual_active[offset : offset + 4].cpu() == boundary_bytes[index])

    # Runtime row counts and row strides reuse the two initialization artifacts.
    assert _compile_dspark_concat_fp8_quant.cache_info().misses == 1
    assert _compile_dspark_rmsnorm_fp8_quant.cache_info().misses == 1


@pytest.mark.skipif(
    get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The fused DSpark output projection requires SM107 Rubin CuTe DSL",
)
def test_dspark_fused_fp8_output_projection_matches_separate_and_replays_graph():
    from _torch.helpers import per_block_cast_to_fp8, per_block_cast_to_fp8_e8m0

    from tensorrt_llm._torch.autotuner import autotune
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLFp8RubinBmmQuantRunner,
        CuteDSLMXFP8RubinLinear,
    )
    from tensorrt_llm._torch.models.modeling_dspark import _output_projection
    from tensorrt_llm._torch.modules.linear import FP8BlockScalesLinearMethod
    from tensorrt_llm.quantization.utils import fp8_utils

    torch.manual_seed(41)
    batch, block, groups = 2, 6, 8
    rank, group_dim, hidden = 128, 512, 128
    rows, flat_n = batch * block, groups * rank
    o = (
        torch.randn(
            batch,
            block,
            groups,
            group_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        / group_dim
    )
    o_a = torch.randn(groups, rank, group_dim, device="cuda", dtype=torch.bfloat16) / group_dim
    o_a_fp8 = torch.empty_like(o_a, dtype=torch.float8_e4m3fn)
    o_a_scale = torch.empty(
        groups, rank // 128, group_dim // 128, device="cuda", dtype=torch.float32
    )
    for group in range(groups):
        o_a_fp8[group], o_a_scale[group] = per_block_cast_to_fp8(o_a[group])

    wo_b = torch.randn(hidden, flat_n, device="cuda", dtype=torch.bfloat16) / flat_n
    wo_b_fp8, wo_b_scale = per_block_cast_to_fp8_e8m0(wo_b)
    wo_b_scale = fp8_utils.transform_k128_scales_to_cutedsl_mxfp8_layout(
        wo_b_scale, mn=hidden, k=flat_n
    )

    class OutputLinear:
        has_fp8_block_scales = True
        use_cute_dsl_blockscaling_mm = True
        disable_deep_gemm = False
        in_features = flat_n
        weight = wo_b_fp8
        weight_scale = wo_b_scale

        def __call__(self, input):
            if isinstance(input, tuple):
                activation, scale = input
            else:
                activation, scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(input)
            return FP8BlockScalesLinearMethod().apply(self, (activation, scale), None)

    output_linear = OutputLinear()
    args = dict(
        wo_a=None,
        wo_b=output_linear,
        n_groups=groups,
        o_lora_rank=rank,
        o_a_proj=o_a_fp8,
        o_a_scale=o_a_scale,
        o_a_dequant=None,
        use_fused_output_projection=True,
    )
    with autotune(skip_dynamic_tuning_buckets=True):
        actual = _output_projection(o, **args)
    cache_sizes = (
        len(CuteDSLFp8RubinBmmQuantRunner.kernel_cache),
        len(CuteDSLMXFP8RubinLinear.kernel_cache),
    )
    replay = _output_projection(o, **args)
    assert cache_sizes[0] > 0 and cache_sizes[1] > 0
    assert cache_sizes == (
        len(CuteDSLFp8RubinBmmQuantRunner.kernel_cache),
        len(CuteDSLMXFP8RubinLinear.kernel_cache),
    )
    torch.testing.assert_close(replay, actual, rtol=0, atol=0)

    grouped_o = o.reshape(rows, groups, group_dim)
    grouped_o_fp8, grouped_o_scale = torch.ops.trtllm.fp8_batched_quantize_1x128_permute102(
        grouped_o
    )
    assert grouped_o_fp8.shape == (groups, rows, group_dim)
    o_lora = torch.empty(groups, rows, rank, device="cuda", dtype=torch.bfloat16)
    torch.ops.trtllm.cute_dsl_fp8_bmm_rubin(
        grouped_o_fp8, o_a_fp8, grouped_o_scale, o_a_scale, o_lora
    )
    expected = output_linear(o_lora.transpose(0, 1).reshape(rows, flat_n))
    expected = expected.view(batch, block, hidden)
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=3e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _output_projection(o, **args)
    o.mul_(1.125)
    graph.replay()
    expected = _output_projection(o, **args)
    torch.testing.assert_close(captured, expected, rtol=5e-2, atol=3e-2)


@pytest.mark.parametrize("num_heads", [64, 128])
def test_warmup_uses_configured_head_count(monkeypatch, num_heads):
    monkeypatch.setattr(
        attention_op,
        "cute_dsl_dspark_rmsnorm_rope_cache_write",
        lambda main, weight, freqs, cache, slots, pos, eps: (slots.int(), pos.int()),
    )
    monkeypatch.setattr(
        attention_op,
        "cute_dsl_dspark_rmsnorm_rope_draft_block",
        lambda block, *args: block.new_empty((1, 8, 512)),
    )
    calls = []

    def attention(
        q, draft, cache, tables, positions, lengths, capacities, sink, freqs, scale, *, pdl=False
    ):
        assert q.shape == (1, 5, num_heads, 512)
        assert not pdl
        assert sink.shape == (num_heads,)
        calls.append(num_heads)

    monkeypatch.setattr(attention_op, "fused_dsv4_dspark_attention", attention)
    attention_op.warmup_fused_dsv4_dspark_attention(5, 1e-6, num_heads)
    assert calls == [num_heads]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("block", [5, 6])
def test_production_ring_fused_qkv_layout_numbers_and_graph(monkeypatch, batch, block):
    torch.manual_seed(220 + batch * 10 + block)
    heads, dim, hidden, rank, groups, o_rank, window = 64, 512, 128, 64, 8, 32, 128

    def weight(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

    x, main = weight(batch, block, hidden), weight(batch, 1, hidden)
    qkv_weight = weight(rank + dim, hidden)

    def projection(inp):
        return F.linear(inp, qkv_weight)

    kwargs = dict(
        wq_a=None,
        wkv=None,
        q_norm_w=torch.ones(rank, device="cuda", dtype=x.dtype),
        wq_b=weight(heads * dim, rank),
        kv_norm_w=torch.ones(dim, device="cuda", dtype=x.dtype),
        wo_a=weight(groups * o_rank, heads * dim // groups),
        wo_b=weight(hidden, groups * o_rank),
        attn_sink=torch.randn(heads, device="cuda"),
        n_heads=heads,
        head_dim=dim,
        rope_head_dim=64,
        n_groups=groups,
        o_lora_rank=o_rank,
        window_size=window,
        eps=1e-6,
        softmax_scale=dim**-0.5,
        freqs_cis=dspark.precompute_dspark_freqs_cis(64, 1024, device="cuda"),
        persist=True,
        qkv_proj=projection,
    )
    slots = torch.tensor([2, 0][:batch], device="cuda", dtype=torch.long)
    start = torch.tensor([64, 192][:batch], device="cuda", dtype=torch.long)
    lengths = torch.tensor([1, 127][:batch], device="cuda", dtype=torch.long)
    initial = weight(3, window, dim)
    cache = initial.clone()
    _, block_view, main_view = dspark._qkv_projections(
        x, main, wq_a=None, wkv=None, q_norm_w=kwargs["q_norm_w"], qkv_proj=projection
    )
    assert block_view.stride(-2) == rank + dim and not block_view.is_contiguous()
    assert main_view.stride(-2) == rank + dim
    if batch > 1:
        assert not main_view.is_contiguous()

    def run(target):
        metadata = dspark._dspark_ring_attention_metadata(slots, start, lengths, window)
        return dspark.dspark_attention_forward_batched(
            x, main, start, target, slots, lengths, ring_attention_metadata=metadata, **kwargs
        )

    # The actual source fallback computes the oracle; only path selection changes.
    expected_cache = initial.clone()
    with monkeypatch.context() as patch:
        patch.setattr(dspark, "IS_CUTLASS_DSL_AVAILABLE", False)
        expected = run(expected_cache)
    real_cache_write = dspark.cute_dsl_dspark_rmsnorm_rope_cache_write
    real_draft = dspark.cute_dsl_dspark_rmsnorm_rope_draft_block
    observed = []

    def cache_write(inp, *rest):
        assert inp.is_contiguous()
        observed.append(("main", inp.stride()))
        return real_cache_write(inp, *rest)

    def draft(inp, *rest):
        assert inp.is_contiguous()
        observed.append(("block", inp.stride()))
        return real_draft(inp, *rest)

    cache_spy, draft_spy = Mock(wraps=cache_write), Mock(wraps=draft)
    with monkeypatch.context() as patch:
        patch.setattr(dspark, "cute_dsl_dspark_rmsnorm_rope_cache_write", cache_spy)
        patch.setattr(dspark, "cute_dsl_dspark_rmsnorm_rope_draft_block", draft_spy)
        actual = run(cache)
    cache_spy.assert_called_once()
    draft_spy.assert_called_once()
    assert [x[0] for x in observed] == ["main", "block"]
    torch.testing.assert_close(actual, expected, rtol=8e-2, atol=1e-2)
    torch.testing.assert_close(cache, expected_cache, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cache[1], initial[1], rtol=0, atol=0)

    # Capture the unchanged production path after all specializations are warm.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(cache)
    for position, valid in ((16, 1), (64, 127), (192, 127)):
        start.copy_(torch.tensor([position, position + 1][:batch], device="cuda"))
        lengths.fill_(valid)
        x.normal_(0, 0.02)
        main.normal_(0, 0.02)
        cache.copy_(initial)
        expected_cache = initial.clone()
        with monkeypatch.context() as patch:
            patch.setattr(dspark, "IS_CUTLASS_DSL_AVAILABLE", False)
            expected = run(expected_cache)
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=8e-2, atol=1e-2)
        torch.testing.assert_close(cache, expected_cache, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(cache[1], initial[1], rtol=0, atol=0)


# The PyTorch reference serves GPUs and shapes the fused kernel does not cover.
@pytest.mark.parametrize("fused", (True, False), ids=("cute_dsl", "reference"))
@pytest.mark.parametrize("persist", (False, True))
@pytest.mark.parametrize("heads,block,q_b_norm_enabled", ((128, 6, True), (64, 5, False)))
def test_dspark_attention_forward_batched_matches_scalar_reference(
    monkeypatch, fused, persist, heads, block, q_b_norm_enabled
):
    import tensorrt_llm._torch.models.modeling_dspark as dspark_attention

    torch.manual_seed(17)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, hidden = 2, 64
    head_dim, rope_dim = 512, 64
    q_rank, groups, o_rank, window = 1024, 8, 32, 128

    def scaled_randn(*shape):
        return torch.randn(*shape, device=device, dtype=dtype) * 0.02

    x = torch.randn(batch, block, hidden, device=device, dtype=dtype) * 0.1
    main_x = torch.randn(batch, 1, hidden, device=device, dtype=dtype) * 0.1
    start_pos = torch.tensor([5, 390], device=device, dtype=torch.long)
    slots = torch.tensor([1, 0], device=device, dtype=torch.long)
    # The scalar reference attends every written window row.
    valid_len = torch.tensor([6, 128], device=device, dtype=torch.long)
    kwargs = {
        "wq_a": scaled_randn(q_rank, hidden),
        "q_norm_w": torch.ones(q_rank, device=device, dtype=dtype),
        "wq_b": scaled_randn(heads * head_dim, q_rank),
        "wkv": scaled_randn(head_dim, hidden),
        "kv_norm_w": torch.ones(head_dim, device=device, dtype=dtype),
        "wo_a": scaled_randn(groups * o_rank, heads * head_dim // groups),
        "wo_b": scaled_randn(hidden, groups * o_rank),
        "attn_sink": torch.randn(heads, device=device, dtype=torch.float32) * 0.1,
        "n_heads": heads,
        "head_dim": head_dim,
        "rope_head_dim": rope_dim,
        "n_groups": groups,
        "o_lora_rank": o_rank,
        "window_size": window,
        "eps": 1e-6,
        "softmax_scale": head_dim**-0.5,
        "freqs_cis": dspark_attention.precompute_dspark_freqs_cis(rope_dim, 512, device=device),
        "persist": persist,
        "q_b_norm_enabled": q_b_norm_enabled,
    }
    cache_storage = torch.randn(3, 3, window, head_dim, device=device, dtype=dtype) * 0.1
    op_cache = cache_storage[:, 1]
    reference_cache = op_cache.clone()
    calls = {
        "fused_attention": 0,
        "cache_write": 0,
        "draft_block": 0,
        "rmsnorm_rope": 0,
    }
    op_attention = dspark_attention.fused_dsv4_dspark_attention
    op_cache_write = dspark_attention.cute_dsl_dspark_rmsnorm_rope_cache_write
    op_draft_block = dspark_attention.cute_dsl_dspark_rmsnorm_rope_draft_block
    op_rmsnorm_rope = dspark_attention.cute_dsl_dspark_rmsnorm_rope

    def counted_attention(*args):
        calls["fused_attention"] += 1
        return op_attention(*args)

    def counted_cache_write(*args):
        calls["cache_write"] += 1
        return op_cache_write(*args)

    def counted_draft_block(*args):
        calls["draft_block"] += 1
        return op_draft_block(*args)

    def counted_rmsnorm_rope(*args):
        calls["rmsnorm_rope"] += 1
        return op_rmsnorm_rope(*args)

    with monkeypatch.context() as patch:
        patch.setattr(dspark_attention, "fused_dsv4_dspark_attention", counted_attention)
        patch.setattr(
            dspark_attention,
            "cute_dsl_dspark_rmsnorm_rope_cache_write",
            counted_cache_write,
        )
        patch.setattr(
            dspark_attention,
            "cute_dsl_dspark_rmsnorm_rope_draft_block",
            counted_draft_block,
        )
        patch.setattr(dspark_attention, "cute_dsl_dspark_rmsnorm_rope", counted_rmsnorm_rope)
        if not fused:
            patch.setattr(
                dspark_attention, "is_fused_dsv4_dspark_attention_supported", lambda *args: False
            )
        actual = dspark_attention.dspark_attention_forward_batched(
            x, main_x, start_pos, op_cache, slots, valid_len, **kwargs
        )

    # Main K/V and block K/V reuse their existing RMSNorm/RoPE launches for
    # physical preparation; q_a takes the row RMSNorm kernel and only the
    # per-head q with its norm uses the generic op (without it the RoPE tails
    # rotate in place).
    if fused:
        assert calls == {
            "fused_attention": 1,
            "cache_write": 1,
            "draft_block": 1,
            "rmsnorm_rope": int(q_b_norm_enabled),
        }
    else:
        assert calls["fused_attention"] == 0

    expected = torch.cat(
        [
            dspark_attention.dspark_attention_forward(
                x[i : i + 1],
                main_x[i : i + 1],
                int(start_pos[i]),
                reference_cache[int(slots[i]) : int(slots[i]) + 1],
                **kwargs,
            )
            for i in range(batch)
        ]
    )

    torch.testing.assert_close(actual, expected, rtol=8e-2, atol=1e-2)
    torch.testing.assert_close(op_cache, reference_cache, rtol=2e-2, atol=2e-2)


_TP_HIDDEN, _TP_Q_RANK, _TP_HEADS, _TP_HEAD_DIM = 5120, 1280, 64, 512
_TP_GROUPS, _TP_O_RANK, _TP_WINDOW, _TP_EPS = 8, 1024, 128, 1e-20


def _fp8_rows(n, k, std, gen):
    """E4M3 weight with UE8M0 32x32 block scales: (e4m3, linear [n, k/32] UE8M0, exact BF16)."""
    w = torch.randn(n, k, generator=gen, device="cuda") * std
    blocks = w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3))
    exp = torch.ceil(torch.log2(blocks / 448.0)).clamp(-127, 127)
    scale = torch.exp2(exp).repeat_interleave(32, 0).repeat_interleave(32, 1)
    q = (w / scale).to(torch.float8_e4m3fn)
    rows = (exp + 127).to(torch.uint8).repeat_interleave(32, 0).contiguous()
    return q, rows, (q.float() * scale).to(torch.bfloat16)


def _tp_weights(tp):
    import types

    gen = torch.Generator(device="cuda").manual_seed(0)
    wq_a = _fp8_rows(_TP_Q_RANK, _TP_HIDDEN, 0.02, gen)
    wkv = _fp8_rows(_TP_HEAD_DIM, _TP_HIDDEN, 0.02, gen)
    wq_b = _fp8_rows(_TP_HEADS * _TP_HEAD_DIM, _TP_Q_RANK, 0.03, gen)
    wo_a = _fp8_rows(_TP_GROUPS * _TP_O_RANK, _TP_HEADS * _TP_HEAD_DIM // _TP_GROUPS, 0.02, gen)
    wo_b = _fp8_rows(_TP_HIDDEN, _TP_GROUPS * _TP_O_RANK, 0.02, gen)
    full = dict(
        wq_a=wq_a[2],
        wq_b=wq_b[2],
        wkv=wkv[2],
        wo_a=wo_a[2],
        wo_b=wo_b[2],
        q_norm_w=(1 + 0.1 * torch.randn(_TP_Q_RANK, generator=gen, device="cuda")).bfloat16(),
        kv_norm_w=(1 + 0.1 * torch.randn(_TP_HEAD_DIM, generator=gen, device="cuda")).bfloat16(),
        attn_sink=torch.randn(_TP_HEADS, generator=gen, device="cuda"),
    )
    qkv = (
        torch.cat([wq_a[0], wkv[0]]).contiguous(),
        torch.cat([wq_a[1], wkv[1]]).contiguous(),
        _TP_Q_RANK,
    )
    heads, groups = _TP_HEADS // tp, _TP_GROUPS // tp
    shards = []
    for r in range(tp):
        q_rows = slice(r * heads * _TP_HEAD_DIM, (r + 1) * heads * _TP_HEAD_DIM)
        g_rows = slice(r * groups * _TP_O_RANK, (r + 1) * groups * _TP_O_RANK)
        attn = types.SimpleNamespace(
            qk_head_dim=_TP_HEAD_DIM,
            num_heads_tp=heads,
            wq_b=types.SimpleNamespace(
                weight=wq_b[0][q_rows].contiguous(), _lowm_scale_lin=wq_b[1][q_rows].contiguous()
            ),
            o_a_proj=wo_a[0][g_rows].contiguous().view(groups, _TP_O_RANK, -1),
            o_b_proj=types.SimpleNamespace(
                weight=wo_b[0][:, g_rows].contiguous(),
                _lowm_scale_lin=wo_b[1][:, g_rows.start // 32 : g_rows.stop // 32].contiguous(),
            ),
            attn_sink=full["attn_sink"][r * heads : (r + 1) * heads].contiguous(),
        )
        shards.append((attn, wo_a[1][g_rows].contiguous()))
    return full, qkv, shards


@pytest.mark.parametrize("batch", [3, 1], ids=["batch3", "batch1"])
@pytest.mark.parametrize("paged", [False, True], ids=["ring", "paged"])
def test_tp_attention_shards_sum_to_replicated(paged, batch):
    """The TP head shards of ``dspark_attention_forward_tp`` sum to the replicated BF16 path on
    the exact dequantization of the same FP8 weights, up to BF16 rounding, and every shard
    writes the replicated path's main-KV frame (one request: a five-row draft block, whose O-A
    takes the SM107 low-M kernel)."""
    from tensorrt_llm._torch.models.modeling_dspark import (
        DSparkTPAttentionStep,
        _prepare_dspark_attention_rope,
        dspark_attention_forward_batched,
        dspark_attention_forward_tp,
    )

    block = 5
    full, qkv, shards = _tp_weights(8)
    gen = torch.Generator(device="cuda").manual_seed(batch)
    x = torch.randn(batch, block, _TP_HIDDEN, generator=gen, device="cuda").bfloat16()
    main_x = torch.randn(batch, 1, _TP_HIDDEN, generator=gen, device="cuda").bfloat16()
    window = (
        torch.randn(batch + 1, _TP_WINDOW, _TP_HEAD_DIM, generator=gen, device="cuda") / 2
    ).bfloat16()
    slots = torch.arange(batch, device="cuda")
    start_pos = 3000 + 7 * torch.arange(batch, device="cuda")
    valid_len = torch.tensor([100, 128, 3][:batch], device="cuda")
    page_args = {}
    if paged:
        pages_per_request = 2
        tables = (
            torch.arange(batch, device="cuda")[:, None] * pages_per_request
            + torch.arange(32, device="cuda")[None, :] % pages_per_request
        ).int()
        window = (
            torch.randn(
                batch * pages_per_request, _TP_WINDOW, _TP_HEAD_DIM, generator=gen, device="cuda"
            )
            / 2
        ).bfloat16()
        page_args = dict(block_tables=tables, capacities=torch.full_like(start_pos, 4096))
    freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 4000, device="cuda")
    rope = _prepare_dspark_attention_rope(start_pos, block, freqs)
    softmax_scale = _TP_HEAD_DIM**-0.5

    reference_window = window.clone()
    expected = dspark_attention_forward_batched(
        x,
        main_x,
        start_pos,
        reference_window,
        slots,
        valid_len,
        persist=True,
        rope_metadata=rope,
        freqs_cis=freqs,
        q_b_norm_enabled=False,
        n_heads=_TP_HEADS,
        head_dim=_TP_HEAD_DIM,
        rope_head_dim=_ROPE_DIM,
        n_groups=_TP_GROUPS,
        o_lora_rank=_TP_O_RANK,
        window_size=_TP_WINDOW,
        eps=_TP_EPS,
        softmax_scale=softmax_scale,
        **full,
        **page_args,
    )

    rows = batch * block
    inverse = torch.view_as_real(rope[1])
    step = DSparkTPAttentionStep(
        main_rope_freqs=torch.view_as_real(rope[0]).reshape(-1, _ROPE_DIM // 2, 2),
        block_freqs=rope[1],
        positions=torch.arange(rows, device="cuda", dtype=torch.int32),
        rope_table=inverse.view(rows, _ROPE_DIM // 2, 2).transpose(1, 2).contiguous(),
        inverse_rope_freqs=inverse,
        block_rope_freqs=inverse.view(rows, _ROPE_DIM // 2, 2),
    )
    tp_window = window.clone()
    partials = [
        dspark_attention_forward_tp(
            x,
            main_x,
            start_pos,
            tp_window,
            slots,
            valid_len,
            step,
            attn=attn,
            qkv=qkv,
            wo_a_scale=wo_a_scale,
            wkv=full["wkv"],
            q_norm_w=full["q_norm_w"],
            kv_norm_w=full["kv_norm_w"],
            eps=_TP_EPS,
            softmax_scale=softmax_scale,
            **page_args,
        )
        for attn, wo_a_scale in shards
    ]
    torch.testing.assert_close(tp_window, reference_window, rtol=0, atol=0)
    # The all-reduce: FP32 sum in rank order, one BF16 rounding.
    actual = torch.stack([p.float() for p in partials]).sum(0).bfloat16()
    diff = actual.float() - expected.float()
    assert diff.norm() / expected.float().norm() < 1e-2


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the fused O-B boundary launch: SM100 family",
)
def test_tp_attention_defers_wo_b_to_the_boundary():
    """With the split boundary's workspace (``ob_allreduce``), a TP shard of at most 16 rows hands its ``wo_b`` to that
    boundary (an ``ObUnprojected``), and the low-M GEMM of the deferred latent is the shard's partial bit for bit."""
    import types

    from tensorrt_llm._torch.models.modeling_dspark import (
        DSparkTPAttentionStep,
        _prepare_dspark_attention_rope,
        dspark_attention_forward_tp,
    )
    from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import ObUnprojected

    block, batch = 5, 3
    full, qkv, shards = _tp_weights(8)
    gen = torch.Generator(device="cuda").manual_seed(batch + 11)
    x = torch.randn(batch, block, _TP_HIDDEN, generator=gen, device="cuda").bfloat16()
    main_x = torch.randn(batch, 1, _TP_HIDDEN, generator=gen, device="cuda").bfloat16()
    window = (
        torch.randn(batch + 1, _TP_WINDOW, _TP_HEAD_DIM, generator=gen, device="cuda") / 2
    ).bfloat16()
    slots = torch.arange(batch, device="cuda")
    start_pos = 3000 + 7 * torch.arange(batch, device="cuda")
    valid_len = torch.tensor([100, 128, 3][:batch], device="cuda")
    freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 4000, device="cuda")
    rope = _prepare_dspark_attention_rope(start_pos, block, freqs)
    rows = batch * block
    inverse = torch.view_as_real(rope[1])
    step = DSparkTPAttentionStep(
        main_rope_freqs=torch.view_as_real(rope[0]).reshape(-1, _ROPE_DIM // 2, 2),
        block_freqs=rope[1],
        positions=torch.arange(rows, device="cuda", dtype=torch.int32),
        rope_table=inverse.view(rows, _ROPE_DIM // 2, 2).transpose(1, 2).contiguous(),
        inverse_rope_freqs=inverse,
        block_rope_freqs=inverse.view(rows, _ROPE_DIM // 2, 2),
    )

    def run(attn, wo_a_scale, **kw):
        return dspark_attention_forward_tp(
            x,
            main_x,
            start_pos,
            window.clone(),
            slots,
            valid_len,
            step,
            attn=attn,
            qkv=qkv,
            wo_a_scale=wo_a_scale,
            wkv=full["wkv"],
            q_norm_w=full["q_norm_w"],
            kv_norm_w=full["kv_norm_w"],
            eps=_TP_EPS,
            softmax_scale=_TP_HEAD_DIM**-0.5,
            **kw,
        )

    for attn, wo_a_scale in shards[:2]:
        plain = run(attn, wo_a_scale)
        deferred = run(attn, wo_a_scale, ob_allreduce=types.SimpleNamespace(nranks=8))
        assert isinstance(deferred, ObUnprojected) and deferred.o_lat.shape[0] == rows
        projected = mxfp8_lowm_linear(deferred.o_lat, deferred.weight, deferred.scale_lin)
        assert torch.equal(projected.view(torch.int16), plain.reshape(rows, -1).view(torch.int16))


@pytest.mark.parametrize(
    "heads,page_size,fused",
    [(64, 128, True), (128, 256, False)],
    ids=["cute_dsl_128", "reference_256"],
)
def test_managed_dspark_attention_matches_reference(heads, page_size, fused, monkeypatch):
    block = 5
    if not fused:
        monkeypatch.setattr(dspark, "IS_CUTLASS_DSL_AVAILABLE", False)
    inputs = _make_inputs(
        17,
        block=block,
        heads=heads,
        page_size=page_size,
        positions=[1, 33, 129, 390, 0],
        valid_lengths=[1, 3, 128, 3, 0],
        capacities=[512, 512, 512, 512, 0],
    )
    batch, hidden, rank, groups, o_rank = 5, 64, 64, 8, 32

    def weight(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

    x, main_x = weight(batch, block, hidden), weight(batch, 1, hidden)
    kwargs = dict(
        wq_a=weight(rank, hidden),
        q_norm_w=torch.ones(rank, device="cuda", dtype=x.dtype),
        wq_b=weight(heads * 512, rank),
        wkv=weight(512, hidden),
        kv_norm_w=torch.ones(512, device="cuda", dtype=x.dtype),
        wo_a=weight(groups * o_rank, heads * 512 // groups),
        wo_b=weight(hidden, groups * o_rank),
        attn_sink=inputs["attn_sink"],
        n_heads=heads,
        head_dim=512,
        rope_head_dim=_ROPE_DIM,
        n_groups=groups,
        o_lora_rank=o_rank,
        window_size=128,
        eps=1e-6,
        softmax_scale=inputs["softmax_scale"],
        freqs_cis=dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 1024, device="cuda"),
    )
    positions = inputs["positions"]
    block_freqs = torch.view_as_complex(inputs["inverse_rope_freqs"])
    q = F.linear(
        dspark._rmsnorm(F.linear(x, kwargs["wq_a"]), kwargs["q_norm_w"], 1e-6), kwargs["wq_b"]
    ).unflatten(-1, (heads, 512))
    q = _norm_rope(q, torch.ones(512, device="cuda", dtype=x.dtype), block_freqs)
    main = _norm_rope(
        F.linear(main_x, kwargs["wkv"]),
        kwargs["kv_norm_w"],
        kwargs["freqs_cis"][positions][:, None],
    )
    draft = _norm_rope(F.linear(x, kwargs["wkv"]), kwargs["kv_norm_w"], block_freqs)
    expected_cache = _write_reference(inputs["kv_pages"], main, inputs)
    output = _reference(**(inputs | {"q": q, "draft_block": draft, "kv_pages": expected_cache}))
    output = torch.einsum(
        "bsgd,grd->bsgr",
        output.reshape(batch, block, groups, -1),
        kwargs["wo_a"].view(groups, o_rank, -1),
    )
    expected = F.linear(output.flatten(2), kwargs["wo_b"])
    fused_attention = Mock(wraps=torch.ops.trtllm.fused_dsv4_dspark_attention)
    monkeypatch.setattr(torch.ops.trtllm, "fused_dsv4_dspark_attention", fused_attention)
    actual = dspark.dspark_attention_forward_batched(
        x,
        main_x,
        positions,
        inputs["kv_pages"],
        None,
        valid_len=inputs["valid_lengths"],
        block_tables=inputs["block_tables"],
        capacities=inputs["capacities"],
        persist=True,
        **kwargs,
    )
    assert fused_attention.called == fused
    torch.testing.assert_close(actual, expected, rtol=8e-2, atol=1e-2)
    torch.testing.assert_close(inputs["kv_pages"], expected_cache, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="MXFP8 projections on SM100/103")
@pytest.mark.parametrize("requests,block", ((25, 5), (320, 3)))
def test_mxfp8_projections_match_bf16(monkeypatch, requests, block):
    """The MXFP8 draft attention stays within MXFP8 activation rounding of the BF16 path on the
    exact dequantization of the same FP8 weights, and its CUDA graph replays the eager bits."""
    import types

    import tensorrt_llm._torch.attention.backends.sparse.csa2.projection as projection
    from tensorrt_llm._torch.models.modeling_dspark import (
        _prepare_dspark_attention_rope,
        dspark_attention_forward_batched,
        dspark_mxfp8_projections,
    )

    gen = torch.Generator(device="cuda").manual_seed(requests)
    shapes = {
        "wq_a": (_TP_Q_RANK, _TP_HIDDEN, 0.02),
        "wkv": (_TP_HEAD_DIM, _TP_HIDDEN, 0.02),
        "wq_b": (_TP_HEADS * _TP_HEAD_DIM, _TP_Q_RANK, 0.03),
        "wo_a": (_TP_GROUPS * _TP_O_RANK, _TP_HEADS * _TP_HEAD_DIM // _TP_GROUPS, 0.02),
        "wo_b": (_TP_HIDDEN, _TP_GROUPS * _TP_O_RANK, 0.02),
    }
    # The stage's CSA2 module holds MXFP8 Linears; wo_a comes as the checkpoint's 32x32 pair.
    attn = types.SimpleNamespace(_fp8_alpha=torch.ones(1, device="cuda", dtype=torch.float32))
    weights = {}
    wo_a = None
    for name, (n, k, std) in shapes.items():
        q, scales, weights[name] = _fp8_rows(n, k, std, gen)
        if name == "wo_a":
            wo_a = (q, scales[::32].contiguous().view(torch.float8_e8m0fnu))
        else:
            linear = types.SimpleNamespace(
                weight=q, weight_scale=torch.ops.trtllm.block_scale_interleave(scales)
            )
            setattr(attn, "o_b_proj" if name == "wo_b" else name, linear)
    assert wo_a is not None
    rows = requests * block
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        mxfp8 = dspark_mxfp8_projections(attn, wo_a, 32, _TP_GROUPS, _TP_O_RANK, _ROPE_DIM, rows)
    finally:
        torch.set_default_dtype(old_dtype)
    assert mxfp8 is not None and mxfp8.unit_rotation.dtype == torch.float32
    weights.update(
        q_norm_w=(1 + 0.1 * torch.randn(_TP_Q_RANK, generator=gen, device="cuda")).bfloat16(),
        kv_norm_w=(1 + 0.1 * torch.randn(_TP_HEAD_DIM, generator=gen, device="cuda")).bfloat16(),
        attn_sink=torch.randn(_TP_HEADS, generator=gen, device="cuda"),
    )
    x = torch.randn(requests, block, _TP_HIDDEN, generator=gen, device="cuda").bfloat16()
    main_x = torch.randn(requests, 1, _TP_HIDDEN, generator=gen, device="cuda").bfloat16()
    window = (
        torch.randn(requests + 1, _TP_WINDOW, _TP_HEAD_DIM, generator=gen, device="cuda") / 2
    ).bfloat16()
    slots = torch.randperm(requests, generator=gen, device="cuda")
    start_pos = 3000 + torch.randint(0, 900, (requests,), generator=gen, device="cuda")
    valid_len = torch.randint(1, _TP_WINDOW + 1, (requests,), generator=gen, device="cuda")
    freqs = dspark.precompute_dspark_freqs_cis(_ROPE_DIM, 4000, device="cuda")
    rope = _prepare_dspark_attention_rope(start_pos, block, freqs)
    kwargs = dict(
        persist=True,
        rope_metadata=rope,
        freqs_cis=freqs,
        q_b_norm_enabled=False,
        n_heads=_TP_HEADS,
        head_dim=_TP_HEAD_DIM,
        rope_head_dim=_ROPE_DIM,
        n_groups=_TP_GROUPS,
        o_lora_rank=_TP_O_RANK,
        window_size=_TP_WINDOW,
        eps=_TP_EPS,
        softmax_scale=_TP_HEAD_DIM**-0.5,
        **weights,
    )

    grouped = []
    grouped_output = projection.grouped_output_mxfp8

    def counted(*args, **kw):
        grouped.append(grouped_output(*args, **kw))
        return grouped[-1]

    monkeypatch.setattr(projection, "grouped_output_mxfp8", counted)

    def run(window_in, mxfp8_in):
        return dspark_attention_forward_batched(
            x, main_x, start_pos, window_in, slots, valid_len, mxfp8=mxfp8_in, **kwargs
        )

    bf16_window, mxfp8_window = window.clone(), window.clone()
    expected = run(bf16_window, None)
    actual = run(mxfp8_window, mxfp8)
    assert len(grouped) == 1 and grouped[0] is not None

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    out_err = rel(actual, expected)
    frames = (slots.long(), (start_pos % _TP_WINDOW).long())
    window_err = rel(mxfp8_window[frames], bf16_window[frames])
    # One MXFP8 rounding of an activation costs about 2-3 % rel L2; the output takes four.
    assert out_err < 8e-2 and window_err < 5e-2
    # A dropped token can hide in the aggregate across hundreds of requests.
    row_err = (actual.float() - expected.float()).norm(dim=-1) / expected.float().norm(dim=-1)
    assert row_err.max().item() < 0.2

    graph_window = window.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = run(graph_window, mxfp8)
    for _ in range(2):
        x.normal_(generator=gen)
        main_x.normal_(generator=gen)
        graph_window.copy_(window)
        graph.replay()
        eager_window = window.clone()
        eager = run(eager_window, mxfp8)
        torch.cuda.synchronize()
        assert torch.equal(replayed, eager) and torch.equal(graph_window, eager_window)
