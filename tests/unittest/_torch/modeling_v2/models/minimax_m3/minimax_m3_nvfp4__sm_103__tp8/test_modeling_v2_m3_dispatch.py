# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp8 decode target's dispatch table (``modeling.py``, imported here as ``dispatch``): its row ranges against the
catalog cells that certify them and the kernels' own limits, and the selections where another choice would compute a
wrong result or fault (a kernel past its rows, heads or draft length, an activation or a drafter head it misreads, a
context step on the decode target). Selections that only change the speed are not tested.

CPU only: nothing here launches a kernel.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops import (
    m3_attn_lc8,
    m3_draft_step,
    triton_sparse_decode,
)  # noqa: E501
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention import (  # noqa: E501
    m3_fused_score_select as fused_score_select_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.attention import (  # noqa: E501
    m3_sparse_decode_lc8 as lc8_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.gemm import (  # noqa: E501
    m3_draft_linear as draft_linear_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.mx_gemv import (  # noqa: E501
    op as mx_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.spec import (  # noqa: E501
    m3_draft_step as draft_step_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_mc_allreduce, m3_shard_accept
from tensorrt_llm._torch.modules.linear import TensorParallelMode

ROWS = range(1, dispatch.DECODE_MAX_TOKENS + 2)  # every decode row count and the first one past it


@pytest.fixture(autouse=True)
def _policy():
    """Every test starts outside require mode with nothing logged, and leaves it so."""
    dispatch.set_require(False)
    dispatch.reset_logged()
    yield
    dispatch.set_require(False)
    dispatch.reset_logged()


# ------------------------------------------------------------------ the ranges against their certificates


@pytest.mark.parametrize("fast_path", dispatch.FAST_PATHS, ids=lambda r: r.path)
def test_every_covered_shape_is_a_certified_cell(fast_path) -> None:
    uncertified = fast_path.keys - fast_path.certified()
    assert not uncertified, (
        f"{fast_path.path} covers {sorted(uncertified, key=str)} but "
        f"{type(fast_path.entry).__name__}.CELLS certifies none of them: add a cell or narrow the range"
    )


# ------------------------------------------------------------------ the ranges against the kernels' own limits


def test_the_thresholds_are_the_kernels() -> None:
    """The dispatch's row limits against the limits the kernels and their workspaces are sized for."""
    assert m3_mc_allreduce.BUCKETS[0] == dispatch.MC_AR_MAX_TOKENS == dispatch.MOE_ENGINE_MAX_TOKENS
    assert dispatch.DECODE_MAX_TOKENS == m3_mc_allreduce.MAX_TOKENS == mx_gemv.MAX_TOKENS
    assert dispatch.SPARSE_DECODE_MQ_MIN_TOKENS == triton_sparse_decode.MQ_MIN_TOKENS
    assert (
        dispatch.MOE_ENGINE_MAX_TOKENS < dispatch.ATTN_PUSH_MAX_TOKENS <= dispatch.DECODE_MAX_TOKENS
    )
    assert dispatch.MC_FINALIZE_MIN_TOKENS == dispatch.MOE_ENGINE_MAX_TOKENS + 1
    verify_rows = dispatch.SHARD_ACCEPT_MAX_REQUESTS * (dispatch.SHARD_ACCEPT_DRAFT_LEN + 1)
    assert verify_rows == dispatch.DECODE_MAX_TOKENS == m3_shard_accept.SHARD_ROWS
    assert dispatch.FUSED_SCORE_SELECT_MAX_REQUESTS == fused_score_select_entry.MAX_REQUESTS == 2
    assert dispatch.INDEX_SCORE_EARLY_MAX_REQUESTS == 0
    assert dispatch.LC8_PREWAIT_MAX_ROWS == 8


# ------------------------------------------------------------------ selection, every decode row count


@pytest.mark.parametrize("rows", ROWS)
def test_selection(rows) -> None:
    """The rows each fast path covers: the MoE engine up to 8 rows, the unfinalized MoE with the finalize in the
    boundary all-reduce above, the fused router's GEMV at one row and its tensor-core router to 48."""
    assert dispatch.MOE_ENGINE.covers(rows) == (rows <= 8)
    assert dispatch.MC_FINALIZE.covers(rows) == (9 <= rows <= 48)
    assert dispatch.ROUTER_GEMV_FP4.covers(rows) == (rows == 1)
    assert dispatch.ROUTER_TC.covers(rows) == (2 <= rows <= 48)
    assert dispatch.EMBED_FIRSTNORM.covers(rows) == (rows <= 8)
    assert dispatch.ATTN_PUSH.covers(rows) == (rows <= 16)
    assert dispatch.MOE_PUSH.covers(rows) == (rows <= 8)
    assert dispatch.MC_ALLREDUCE.covers(rows) == (rows <= 48)
    assert dispatch.FUSED_SCORE_SELECT.covers(rows) == (rows <= 2)


def test_draft_step_selection() -> None:
    """The fused draft loop takes the configured draft length at 1..8 requests (one head row per request, the
    kernel's limit); its draft input every pass's rows: the first pass's 4 per request, then one per request. The
    fused verify takes the configured draft length up to the 48 rows its kernel holds."""
    assert dispatch.DRAFT_STEP_MAX_REQUESTS == draft_step_entry.MAX_TOKENS == 8
    assert dispatch.DRAFT_STEP_DRAFT_LEN == dispatch.SHARD_ACCEPT_DRAFT_LEN
    assert draft_step_entry.WORLD == 8 and draft_step_entry.DRAFT_SHARD * 8 == 200064
    for draft_len in range(1, 6):
        for nreq in range(1, 14):
            covered = draft_len == 3 and nreq <= 8
            assert dispatch.DRAFT_STEP.covers((draft_len, nreq)) == covered
    assert dispatch.DRAFT_INPUT.keys == frozenset(range(1, 9)) | {12, 16, 20, 24, 28, 32}
    for draft_len in range(1, 6):
        for nreq in range(1, 14):
            covered = draft_len == 3 and nreq * (draft_len + 1) <= 48
            assert dispatch.SHARD_ACCEPT.covers((draft_len, nreq)) == covered


# ------------------------------------------------------------------ the long-context sparse decode (lc8)


def _lc8_operands(total_q: int):
    q = torch.zeros(total_q, lc8_entry.NUM_HEADS, lc8_entry.HEAD_DIM, dtype=torch.float8_e4m3fn)
    pages = torch.zeros(1, 1, lc8_entry.PAGE, lc8_entry.HEAD_DIM // 2, dtype=torch.uint8)
    scales = torch.zeros(1, 1, lc8_entry.PAGE, lc8_entry.HEAD_DIM // 16, dtype=torch.uint8)
    topk = torch.full((1, total_q, 16), -1, dtype=torch.int32)
    out = torch.zeros(total_q, lc8_entry.NUM_HEADS, lc8_entry.HEAD_DIM, dtype=torch.bfloat16)
    return q, pages, scales, topk, out


@pytest.mark.parametrize("total_q", [1, 4, 7, 8, 9, 16, 32, 48])
def test_lc8_prewait_follows_the_row_threshold(monkeypatch, total_q) -> None:
    """The call site stages before the grid wait exactly up to ``LC8_PREWAIT_MAX_ROWS`` query rows."""
    calls = []
    monkeypatch.setattr(m3_attn_lc8, "m3_sparse_decode_lc8", lambda *args: calls.append(args))
    q, pages, scales, topk, out = _lc8_operands(total_q)
    assert m3_attn_lc8.lc8_applies(q, pages, pages, topk, scales, scales, out)
    m3_attn_lc8.m3_lc8_attn(
        q,
        pages,
        pages,
        topk,
        torch.zeros(1, 1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        sm_scale=0.1,
        output=out,
        decode_query_len=1,
        k_block_scale=scales,
        v_block_scale=scales,
        k_global_scale=torch.ones(1),
        v_global_scale=torch.ones(1),
    )
    (args,) = calls
    assert args[-1] == (total_q <= dispatch.LC8_PREWAIT_MAX_ROWS)
    assert args[13] == lc8_entry.WIDTH // 128 == 8


def test_lc8_takes_the_tp8_geometry_only() -> None:
    q, pages, scales, topk, out = _lc8_operands(4)
    assert m3_attn_lc8.lc8_applies(q, pages, pages, topk, scales, scales, out)
    q16 = torch.zeros(4, 16, 128, dtype=torch.float8_e4m3fn)
    out16 = torch.zeros(4, 16, 128, dtype=torch.bfloat16)
    assert not m3_attn_lc8.lc8_applies(q16, pages, pages, topk, scales, scales, out16)


# ------------------------------------------------------------------ the phase split


def test_the_core_selects_the_target_on_the_context_count_alone() -> None:
    """Every pure generation step is decode's, whatever its width; a step with context rows (a mixed one too) is
    prefill's. Nothing but ``num_contexts`` is read: the metadata stand-in carries no other field."""
    core = SimpleNamespace(_prefill="prefill", _decode="decode")
    select = dispatch.MiniMaxM3Tp8ModelingV2._select_target
    assert select(core, SimpleNamespace(num_contexts=0)) == "decode"
    assert select(core, SimpleNamespace(num_contexts=1)) == "prefill"
    assert select(core, SimpleNamespace(num_contexts=7)) == "prefill"


_DECODE_FIELDS = (
    "num_tokens",
    "num_seqs",
    "kv_cache_manager",
    "msa_idx_k_cache",
    "msa_out_cache_loc",
    "msa_decode_span",
    "msa_block_table",
    "msa_seq_lens_cuda",
    "_msa_short_ok",
    "msa_short_table",
    "msa_proxy_max_score_view",
    "msa_worst_case_max_k_tiles",
    "msa_n_valid_blocks",
)


def _decode_metadata(num_tokens: int) -> SimpleNamespace:
    """The decode projection's fields and nothing else (no ``num_contexts`` / ``num_ctx_tokens``)."""
    md = SimpleNamespace(**{name: object() for name in _DECODE_FIELDS})
    md.num_tokens = num_tokens
    return md


def _decode_core(layers: int) -> SimpleNamespace:
    """What ``DecodeTarget`` reads off the core at construction and in its forward, for stand-in layers."""
    return SimpleNamespace(
        num_layers=layers,
        w={"embed": None, "l0_in_norm": None},
        rms_eps=1e-6,
        handles=None,
        main_kv_is_fp8=False,
        main_kv_is_nvfp4=True,
        heads=8,
        kv_heads=1,
        index_heads=1,
        fused_projection=True,
        sparse_layers=frozenset(),
        moe_layers=frozenset(range(1, layers)),
    )


@pytest.fixture
def stand_ins(monkeypatch):
    """The decode forward's kernels outside the layers replaced by tags (CPU only)."""
    monkeypatch.setattr(dispatch, "m3_embedding", lambda ids, table: ("embedded", int(ids.numel())))
    monkeypatch.setattr(dispatch, "flashinfer_rmsnorm", lambda x, w, eps: ("normed", x))
    monkeypatch.setattr(dispatch, "flashinfer_mxfp8_decode_graph_capture_active", lambda: True)
    monkeypatch.setattr(
        dispatch,
        "m3_embedding_firstnorm",
        lambda ids, *a: (("fused", int(ids.numel())), "residual"),
    )


@pytest.mark.parametrize(
    "rows,embeds", [(49, False), (64, False), (4, True)], ids=["49_rows", "64_rows", "embeds"]
)
def test_a_wide_generation_step_runs_every_layer_generically_in_decode(
    monkeypatch, stand_ins, rows, embeds
) -> None:
    """Past the decode kernels' rows (or with embeddings) the decode target runs its own generic layer for every
    layer, with its own projection, and never the decode-kernel layer."""
    layers, seen = 3, []
    core = _decode_core(layers)

    def generic(self, i, position_ids, hidden, residual, step):
        seen.append((i, step["num_contexts"], step["metadata"]))
        return ("hidden", i), ("residual", i)

    def kernels(self, *args):
        raise AssertionError("the decode-kernel layer ran on a wide step")

    monkeypatch.setattr(dispatch.DecodeTarget, "_generic_layer", generic)
    monkeypatch.setattr(dispatch.DecodeTarget, "_layer", kernels)
    md = _decode_metadata(rows)
    ids = torch.arange(rows, dtype=torch.int32)
    out = dispatch.DecodeTarget(core).forward(
        md, None if embeds else ids, None, ("embeds",) if embeds else None, None, None
    )
    assert out == ("hidden", layers - 1)
    assert seen == [(i, 0, md) for i in range(layers)]


@pytest.mark.parametrize("rows", [1, 8, 9, 48])
def test_the_fused_embedding_takes_its_rows_and_the_first_layer_is_generic_past_them(
    monkeypatch, stand_ins, rows
) -> None:
    """Up to 8 rows the fused embedding + first norm feeds the decode-kernel layer from layer 0; past them (up to the
    decode kernels' 48) the step embeds, the first layer runs generically and the rest on the decode kernels."""
    layers, seen = 4, []
    monkeypatch.setattr(
        dispatch.DecodeTarget,
        "_generic_layer",
        lambda self, i, *a: seen.append(("generic", i)) or (i, i),
    )
    monkeypatch.setattr(
        dispatch.DecodeTarget,
        "_layer",
        lambda self, i, graph, *a: seen.append(("layer", i)) or (i, i),
    )
    core = _decode_core(layers)
    core.handles = SimpleNamespace(
        embed={
            (rows, torch.int32): SimpleNamespace(
                table=None, weight=None, eps=0, raw=None, output=None, use_pdl=True
            )
        }
    )
    dispatch.DecodeTarget(core).forward(
        _decode_metadata(rows), torch.arange(rows, dtype=torch.int32), None, None, None, None
    )
    first = "layer" if rows <= dispatch.EMBED_FIRSTNORM_MAX_TOKENS else "generic"
    assert seen == [(first, 0), ("layer", 1), ("layer", 2), ("layer", 3)]


# ------------------------------------------------------------------ the fused index score + top-16 select


class _FssConfig:
    num_index_heads = 1
    sparse_index_dim = 128
    num_kv_heads = 1
    init_blocks = 0
    local_blocks = 1


def _span_target(monkeypatch, max_requests: int):
    """A decode target whose sparse decode reads stand-in metadata and records which selection ran (CPU only)."""
    backend = SimpleNamespace(
        m3_config=_FssConfig(), indexer=SimpleNamespace(config=SimpleNamespace(num_kv_heads=1))
    )
    core = _decode_core(1)
    core.attn = {5: backend}
    core.main_kv_is_nvfp4 = False
    core.head_dim = 128
    core.sm_scale = lambda i: 1.0
    core.handles = SimpleNamespace(fused_select_max_requests=max_requests)
    ran = []
    monkeypatch.setattr(dispatch, "msa_paged_kv", lambda manager, i: (None, None))
    monkeypatch.setattr(dispatch, "m3_sparse_decode", lambda *a, **k: None)
    monkeypatch.setattr(
        dispatch.DecodeTarget,
        "_fused_score_select",
        lambda self, *a: ran.append("fused") or torch.zeros(1, 1, 16, dtype=torch.int32),
    )
    monkeypatch.setattr(
        dispatch.DecodeTarget,
        "_select_blocks",
        lambda self, *a: ran.append("scorer+selector") or torch.zeros(1, 1, 16, dtype=torch.int32),
    )
    return dispatch.DecodeTarget(core), ran


def _span_step(rows: int, qlen: int = 4) -> dict:
    return dict(
        num_tokens=rows * qlen,
        num_seqs=rows,
        msa_decode_span=SimpleNamespace(query_len=qlen, row_first=0),
        msa_block_table=torch.zeros(rows, 4, dtype=torch.int32),
        msa_seq_lens_cuda=torch.full((rows,), 3000, dtype=torch.int32),
        msa_short_ok=False,
        msa_short_table=None,
        kv_cache_manager=None,
    )


@pytest.mark.parametrize("rows", [1, 2, 3, 8])
def test_a_span_past_two_requests_never_takes_the_fused_score_select(monkeypatch, rows) -> None:
    """The fused kernel's arrival counters and scratch cover two requests: a wider span scores and selects in two
    kernels. The load-time limit is the kernel's (or 0 when its geometry does not fit the decode query lengths)."""
    assert dispatch.FUSED_SCORE_SELECT_MAX_REQUESTS == fused_score_select_entry.MAX_REQUESTS == 2
    for max_requests in (dispatch.FUSED_SCORE_SELECT_MAX_REQUESTS, 0):
        target, ran = _span_target(monkeypatch, max_requests)
        q = torch.zeros(rows * 4, 8 * 128, dtype=torch.bfloat16)
        target._sparse_decode(5, q, torch.zeros(rows * 4, 128), _span_step(rows))
        assert ran == ["fused" if rows <= max_requests else "scorer+selector"]


# ------------------------------------------------------------------ the drafter's low-M linears


def _lowm_operands(nk, m: int):
    """An [N, K] BF16 weight (a broadcast view: the op reads its shape only here) and an [m, K] input."""
    n, k = nk
    weight = torch.zeros(1, 1, dtype=torch.bfloat16).expand(n, k)
    return weight, torch.zeros(m, k, dtype=torch.bfloat16)


_IN_TREE = "the BF16 GEMM"
_KERNEL = "the low-M kernel"


@pytest.fixture(autouse=True)
def _in_tree_gemm(monkeypatch):
    """The BF16 GEMM the target's generic paths call, stubbed (nothing here launches a kernel)."""
    monkeypatch.setattr(dispatch, "m3_bf16_linear", lambda x, weight: _IN_TREE)


@pytest.mark.parametrize("case", ["contiguous", "past_the_table", "strided", "batched"])
def test_draft_linear_runs_the_kernel_only_on_an_activation_it_reads(monkeypatch, case) -> None:
    """The low-M kernel reads a dense 2-D activation as packed: ``m3_draft_linear`` gives it the rows its table serves
    of a dense one; more rows, a strided view (read as packed it would compute wrong silently) or a batched one take
    the BF16 GEMM. The kernels are stubbed: nothing here launches one."""
    monkeypatch.setattr(draft_linear_entry, "m3_draft_lowm", lambda *args: _KERNEL)
    monkeypatch.setattr(draft_linear_entry, "m3_bf16_linear", lambda x, weight: _IN_TREE)
    n, k = 6144, 1024
    m = 3 if case == "past_the_table" else 2
    weight, x = _lowm_operands((n, k), m)
    if case == "strided":
        x = x.new_zeros(m, 2 * k)[:, :k]
    elif case == "batched":
        x = x[None]
    assert draft_linear_entry.m3_draft_linear(x, weight, True) is (
        _KERNEL if case == "contiguous" else _IN_TREE
    )


def test_the_drafter_linears_take_the_low_m_kernel_on_the_rows_the_load_compiles() -> None:
    """The rows ``m3_draft_linear`` serves with the low-M kernel are ``DRAFT_LOWM``'s, the calls the load compiles
    (``_prebuild_draft_lowm``)."""
    for (n, k), rows in dispatch.DRAFT_LOWM_ROWS.items():
        for m in range(1, max(rows) + 2):
            assert (
                draft_linear_entry.tactic_for(n, k, m) is not None
            ) == dispatch.DRAFT_LOWM.covers(((n, k), m))


# ------------------------------------------------------------------ the speculative step plan (load-time handles)


def _handles(**overrides) -> "dispatch.SpecHandles":
    """The load-time handles of a deployment every fused path serves (stand-ins: the plan reads the flags only)."""
    fields = dict(
        lm_head=None,
        draft=SimpleNamespace(rms_eps=1e-6),
        fused=True,
        verify=True,
        sampled=False,
        loop=True,
        fc_norm_w=torch.zeros(3, 8),
        aux=None,
        accept_ws=None,
        sampled_ws=None,
        draft_head=None,
        draft_ws=None,
        num_sms=148,
    )
    fields.update(overrides)
    return dispatch.SpecHandles(**fields)


def _plan_worker(**overrides):
    worker = dispatch.M3Eagle3Worker.__new__(dispatch.M3Eagle3Worker)
    worker._m3 = _handles(**overrides)
    return worker


def _attn(nreq: int, contexts: int = 0):
    return SimpleNamespace(num_seqs=nreq, num_contexts=contexts)


def _spec(draft_len: int = 3, greedy: bool = True, advanced: bool = False):
    return SimpleNamespace(
        runtime_draft_len=draft_len,
        is_all_greedy_sample=greedy,
        wants_advanced_draft_sampling=advanced,
    )


def _off(step) -> bool:
    return not (step.verify or step.first or step.loop) and step.capture_norm is None


@pytest.mark.parametrize("nreq", range(1, 13))
def test_a_greedy_decode_step_takes_the_fused_paths_its_kernels_cover(nreq) -> None:
    """Greedy decode at the built draft length 3: the fused verify up to 12 requests (48 verify rows), the fused
    draft loop up to 8 requests (the draft-step kernel's rows), the captures normed on every fused-verify step."""
    step = _plan_worker().begin_step(_attn(nreq), _spec())
    assert step.verify and step.first and step.greedy
    assert step.loop == (nreq <= 8)
    assert step.capture_norm is not None


@pytest.mark.parametrize(
    "case",
    ["context_rows", "past_the_decode_rows", "no_draft", "rejection_sampling", "guided_or_sa"],
)
def test_steps_off_the_fused_paths_run_in_tree(case) -> None:
    """A step with context rows, wider than the decode kernels (13 requests x 4 rows), with no draft, whose drafts
    are rejection-sampled, or under guided decoding / a suffix-automaton enhancer (``fused`` fixed at setup) takes
    every in-tree path."""
    worker, attn, spec = _plan_worker(), _attn(2), _spec()
    if case == "context_rows":
        attn = _attn(2, contexts=1)
    elif case == "past_the_decode_rows":
        attn = _attn(13)
    elif case == "no_draft":
        spec = _spec(draft_len=0)
    elif case == "rejection_sampling":
        spec = _spec(greedy=False, advanced=True)
    else:
        worker = _plan_worker(fused=False)
    assert _off(worker.begin_step(attn, spec))


def test_another_draft_length_keeps_only_the_fused_first_inputs() -> None:
    """A runtime draft length the kernels are not built for (2): the step verifies and drafts in-tree from the fused
    first inputs (the in-tree acceptance seeds their gather rows)."""
    step = _plan_worker().begin_step(_attn(2), _spec(draft_len=2))
    assert step.first and not step.verify and not step.loop and step.capture_norm is None


@pytest.mark.parametrize("contract", [False, True], ids=["full_sampling", "no_topk"])
def test_a_sampled_step_verifies_fused_only_under_the_sampled_contract(contract) -> None:
    """Sampled rows verify with the fused sampled kernel only where the deploy-time mode guarantees its contract
    (no top-k, top-p kept); otherwise the step verifies in-tree and still drafts with the fused loop."""
    step = _plan_worker(sampled=contract).begin_step(_attn(2), _spec(greedy=False))
    assert step.first and step.loop and not step.greedy
    assert step.verify == contract and (step.capture_norm is not None) == contract


# ------------------------------------------------------------------ the fc fork (never early at tp8)


class _CaptureMetadata:
    def __init__(self, nreq: int):
        self.layers_to_capture = (1, 29, 56)
        self.num_capture_tokens = nreq * 4
        self.runtime_draft_len = 3
        self.captured = []

    def maybe_capture_hidden_states(self, layer_id, hidden_states, residual) -> None:
        self.captured.append(layer_id)


@pytest.mark.parametrize("final_state", [False, True], ids=["decoder_layers", "with_final_state"])
@pytest.mark.parametrize("nreq", [1, 2, 3, 8])
def test_no_early_fork_at_tp8(monkeypatch, nreq, final_state) -> None:
    """No verify (not even one request's 4 rows) forks the drafter's fc at the last captured layer, also when the
    captures include the final-state column; every captured layer still captures (the fc forks beside the verify
    head instead)."""
    worker = _plan_worker()
    forks = []
    monkeypatch.setattr(worker, "_m3_fc_fork", lambda *args, **kwargs: forks.append(args))
    md = _CaptureMetadata(nreq)
    if final_state:
        md.layers_to_capture = (dispatch.FINAL_HIDDEN_LAYER_ID, 29, 56)
        order = (29, 56, dispatch.FINAL_HIDDEN_LAYER_ID)
    else:
        order = (1, 29, 56, dispatch.FINAL_HIDDEN_LAYER_ID)
    step = worker.begin_step(_attn(nreq), _spec())
    assert step.verify
    step.capture_norm = None  # the capture's own kernel is not what this test drives
    for layer_id in order:
        worker.capture_hidden_states(step, md, layer_id, None)
    assert md.captured == list(order)
    assert not forks and step.fork is None


# ------------------------------------------------------------------ the drafter head built at load

_HEAD_ROWS = 64
_HIDDEN = 32


def _drafter_head(padding_size: int = 0):
    return SimpleNamespace(
        weight=torch.zeros((_HEAD_ROWS, _HIDDEN), dtype=torch.bfloat16),
        bias=None,
        tp_mode=TensorParallelMode.COLUMN,
        padding_size=padding_size,
        tp_size=8,
    )


@pytest.fixture
def no_gpu_draft_head(monkeypatch):
    """The fused head's CUDA-only lookup replaced: a 148-SM device."""
    monkeypatch.setattr(m3_draft_step, "_num_sms", lambda: 148)


def test_only_an_unpadded_sharded_drafter_head_takes_the_fused_loop(no_gpu_draft_head) -> None:
    """The fused loop's load-time condition: a vocab-sharded BF16 head without padding that the kernel can own; its
    streamed copy is the BF16 fragments of this rank's shard, at this rank's first global id."""
    for lm_head, served in ((_drafter_head(), True), (_drafter_head(padding_size=16), False)):
        assert (dispatch._sharded_head(lm_head) and m3_draft_step.head_supported(lm_head)) == served
    head = m3_draft_step.prepare_head(_drafter_head(), 3)
    assert head.vocab_offset == 3 * _HEAD_ROWS and head.wf.shape == (
        _HEAD_ROWS // 16,
        _HIDDEN // 16,
        256,
    )


def test_installing_a_guided_decoder_turns_the_fused_paths_off() -> None:
    """The guided decoder is installed at setup, after the load built the handles: from then on every step is
    in-tree (the guided decoder masks the full logits)."""
    worker = _plan_worker()
    worker.sa_enhancer = None
    worker.guided_decoder = None
    assert worker.begin_step(_attn(1), _spec()).verify
    assert worker.set_guided_decoder(object())
    assert not worker._m3.fused and _off(worker.begin_step(_attn(1), _spec()))


# ------------------------------------------------------------------ the NVFP4 producer's coverage


def _producer_core(nvfp4: bool = True, heads: int = 8):
    """What the producer dispatch reads off the core before its first precondition."""
    return SimpleNamespace(main_kv_is_nvfp4=nvfp4, heads=heads, kv_heads=1, index_heads=1)


def test_the_producer_covers_the_tp8_nvfp4_layers_only() -> None:
    """``PRODUCER`` covers a sparse layer on an NVFP4 cache at the TP8 heads (8 query, one KV and one index head)."""
    covered = dispatch._producer_covered
    assert covered(_producer_core())
    assert not covered(_producer_core(nvfp4=False))
    assert not covered(_producer_core(heads=16))
    assert not covered(SimpleNamespace(main_kv_is_nvfp4=True, heads=8, kv_heads=2, index_heads=2))
    assert dispatch.PRODUCER.keys == frozenset({"nvfp4_tp8"})
    assert dispatch.PRODUCER.covers("nvfp4_tp8")
    assert not dispatch.PRODUCER.covers("nvfp4_tp4")


# ------------------------------------------------------------------ the shell's speculative plumbing


def test_the_shell_installs_guided_decoding_on_the_worker() -> None:
    """With speculation the guided decoder goes to the worker (the in-tree one-engine shell's delegation); without a
    worker the shell reports it cannot take one."""
    shell_cls = dispatch.ModelingV2MiniMaxM3Nvfp4Sm103Tp8
    shell = shell_cls.__new__(shell_cls)
    torch.nn.Module.__init__(shell)
    installed = []
    shell.spec_worker = SimpleNamespace(set_guided_decoder=lambda g: installed.append(g) or True)
    decoder = object()
    assert shell.set_guided_decoder(decoder) and installed == [decoder]
    shell.spec_worker = None
    assert shell.set_guided_decoder(decoder) is False
