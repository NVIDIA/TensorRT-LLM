# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode target's dispatch table (``modeling.py``, imported here as ``dispatch``): every row range against the
catalog cells that certify it, and the step shapes and preconditions under which a fast path must not run because it
would compute a wrong result there (the target then runs the generic path).

CPU only: nothing here launches a kernel.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import m3_target_head
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops import (
    m3_draft_step,
    triton_sparse_decode,
)  # noqa: E501
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops import (  # noqa: E501
    mxfp8_low_m_gemm as low_m,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.gemm import (  # noqa: E501
    mxfp8_low_m_gemm as low_m_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.spec import (  # noqa: E501
    m3_draft_step as draft_step_entry,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    m3_target_head as target_head_entry,  # noqa: E501
)
from tensorrt_llm._torch.modules.linear import TensorParallelMode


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


def test_the_thresholds_are_the_kernels() -> None:
    """The row count at which the cells' certificates switch from the per-row to the multi-query sparse-decode
    producer is the kernel's own switch, so each producer is certified on the rows it runs."""
    assert dispatch.SPARSE_DECODE_MQ_MIN_TOKENS == triton_sparse_decode.MQ_MIN_TOKENS


def test_low_m_gemm_cells_follow_its_configurations() -> None:
    """The low-M GEMM runs, on every projection the target gives it, the configuration its cells certify (the entry's
    ``CONFIGS``), up to that configuration's row limit."""
    for (n, k), (warps, cluster_k, row_tiles, max_m) in low_m_entry.CONFIGS.items():
        assert low_m.get_config(n, k) == (warps, cluster_k, max_m, row_tiles)
        assert dispatch.LOW_M_GEMM_MAX_TOKENS[(n, k)] == max_m


# ------------------------------------------------------------------ the phase split


def test_the_core_selects_the_target_on_the_context_count_alone() -> None:
    """Every pure generation step is decode's, whatever its width; a step with context rows (a mixed one too) is
    prefill's. Nothing but ``num_contexts`` is read: the metadata stand-in carries no other field."""
    core = SimpleNamespace(_prefill="prefill", _decode="decode")
    select = dispatch.MiniMaxM3Tp4ModelingV2._select_target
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
        heads=16,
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

    def generic(self, i, graph, prequant, position_ids, hidden, residual, step):
        seen.append((i, prequant, step["num_contexts"], step["metadata"]))
        return ("hidden", i), ("residual", i)

    def kernels(self, *args):
        raise AssertionError("the decode-kernel layer ran on a wide step")

    monkeypatch.setattr(dispatch.DecodeTarget, "_generic_layer", generic)
    monkeypatch.setattr(dispatch.DecodeTarget, "_layer", kernels)
    md = _decode_metadata(rows)
    ids = torch.arange(rows, dtype=torch.int32)
    out = dispatch.DecodeTarget(_decode_core(layers)).forward(
        md, None if embeds else ids, None, ("embeds",) if embeds else None, None, None
    )
    assert out == ("hidden", layers - 1)
    assert seen == [(i, False, 0, md) for i in range(layers)]


@pytest.mark.parametrize("rows", [1, 8, 9, 48])
def test_the_fused_embedding_takes_its_rows_and_the_first_layer_is_generic_past_them(
    monkeypatch, stand_ins, rows
) -> None:
    """Up to 8 rows the fused embedding + first norm feeds the decode-kernel layer from layer 0; past them (up to the
    decode kernels' 48) the step embeds, the first layer runs generically and the rest on the decode kernels. A
    layer after a decode MoE layer takes its input handed over in MXFP8."""
    layers, seen = 4, []
    monkeypatch.setattr(
        dispatch.DecodeTarget,
        "_generic_layer",
        lambda self, i, graph, prequant, *a: seen.append(("generic", i, prequant)) or (i, i),
    )
    monkeypatch.setattr(
        dispatch.DecodeTarget,
        "_layer",
        lambda self, i, graph, prequant, *a: seen.append(("layer", i, prequant)) or (i, i),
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
    # Layer 0 is dense, layers 1.. are MoE layers in this stand-in.
    if rows <= dispatch.EMBED_FIRSTNORM_MAX_TOKENS:
        want = [("layer", 0, False), ("layer", 1, False), ("layer", 2, True), ("layer", 3, True)]
    else:
        want = [("generic", 0, False), ("layer", 1, False), ("layer", 2, True), ("layer", 3, True)]
    assert seen == want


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
        fc_early=True,
        fc_norm_w=torch.zeros(3, 8),
        aux=None,
        coded_head=object(),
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
    return not (step.verify or step.first or step.loop or step.fc_early or step.fc_after_head) and (
        step.capture_norm is None
    )


@pytest.mark.parametrize("nreq", range(1, 13))
def test_a_greedy_decode_step_takes_the_fused_paths_its_kernels_cover(nreq) -> None:
    """Greedy decode at the built draft length 3: the fused verify up to 12 requests (48 verify rows), the fused
    draft loop up to 8 requests (the draft-step kernel's rows), the fc forked at the last captured layer up to 2
    requests (8 verify rows), the captures normed on every fused-verify step."""
    step = _plan_worker().begin_step(_attn(nreq), _spec())
    assert step.verify and step.first and step.greedy
    assert step.loop == (nreq <= 8)
    assert step.fc_early == (nreq <= 2)
    assert step.capture_norm is not None and not step.fc_after_head


@pytest.mark.parametrize(
    "case",
    ["context_rows", "past_the_decode_rows", "no_draft", "rejection_sampling", "guided_or_sa"],
)
def test_steps_off_the_fused_paths_run_in_tree(case) -> None:
    """A step with context rows, wider than the decode kernels (13 requests x 4 rows), with no draft, whose drafts
    are rejection-sampled, or under guided decoding / a suffix-automaton enhancer (``fused`` fixed at setup) takes
    every in-tree path: plain captures, no fork."""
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
    """A runtime draft length the kernels are not built for (2): neither the verify nor the draft-step kernel
    covers it; the step verifies and drafts in-tree from the fused first inputs (the in-tree acceptance seeds their
    gather rows)."""
    step = _plan_worker().begin_step(_attn(2), _spec(draft_len=2))
    assert step.first and not step.verify and not step.loop and step.capture_norm is None


@pytest.mark.parametrize("contract", [False, True], ids=["full_sampling", "no_topk"])
def test_a_sampled_step_verifies_fused_only_under_the_sampled_contract(contract) -> None:
    """Sampled rows verify with the fused sampled kernel only where the deploy-time mode guarantees its contract
    (no top-k, top-p kept); otherwise the step verifies in-tree and still drafts with the fused loop."""
    step = _plan_worker(sampled=contract).begin_step(_attn(2), _spec(greedy=False))
    assert step.first and step.loop and not step.greedy
    assert step.verify == contract and (step.capture_norm is not None) == contract


@pytest.mark.parametrize("coded", [True, False])
@pytest.mark.parametrize("nreq", [1, 2, 3])
def test_a_sampled_verify_without_the_early_fork_forks_after_the_coded_head(coded, nreq) -> None:
    """With a final-state capture (no early fork), a sampled verify whose head is the coded copy (up to 8 rows) forks
    the fc after the head, which holds every SM while it streams; otherwise the fc forks beside the head."""
    worker = _plan_worker(sampled=True, fc_early=False, coded_head=object() if coded else None)
    step = worker.begin_step(_attn(nreq), _spec(greedy=False))
    assert step.verify and not step.fc_early
    assert step.fc_after_head == (coded and nreq <= 2)


# ------------------------------------------------------------------ the early fc fork


class _CaptureMetadata:
    def __init__(self, nreq: int):
        self.layers_to_capture = (1, 29, 56)
        self.num_capture_tokens = nreq * 4
        self.runtime_draft_len = 3
        self.captured = []

    def maybe_capture_hidden_states(self, layer_id, hidden_states, residual) -> None:
        self.captured.append(layer_id)


def _fork_worker(monkeypatch, **overrides):
    worker = _plan_worker(**overrides)
    forks = []

    def fork(step, md, num_tokens, draft_model, after=None):
        forks.append((num_tokens, draft_model, after))
        return f"stream-{len(forks)}"

    monkeypatch.setattr(worker, "_m3_fc_fork", fork)
    return worker, forks


@pytest.mark.parametrize("nreq", [1, 2])
def test_the_fc_is_forked_at_the_last_captured_layer(monkeypatch, nreq) -> None:
    """A step planned for the early fork forks the drafter's fc once, right after the last captured layer (every
    captured layer still captures), and leaves the fork on the step for the verify to join."""
    worker, forks = _fork_worker(monkeypatch)
    md = _CaptureMetadata(nreq)
    step = dispatch.M3SpecStep(verify=True, first=True, fc_early=True)
    for layer_id in md.layers_to_capture[:-1]:
        worker.capture_hidden_states(step, md, layer_id, None)
        assert not forks
    worker.capture_hidden_states(step, md, md.layers_to_capture[-1], None)
    worker.capture_hidden_states(step, md, dispatch.FINAL_HIDDEN_LAYER_ID, None)
    assert md.captured == [1, 29, 56, dispatch.FINAL_HIDDEN_LAYER_ID]
    assert forks == [(4 * nreq, worker._m3.draft, None)]
    assert step.fork == "stream-1"


@pytest.mark.parametrize(
    "final_state", [False, True], ids=["off_the_early_fork", "final_state_capture"]
)
def test_no_early_fork_with_a_final_state_capture_or_off_the_fused_verify(
    monkeypatch, final_state
) -> None:
    """No early fc fork where the fc would read state not yet written for it: a capture that includes the final
    state (written after the model returns; ``fc_early`` off at load) keeps the fc at its stock place, and so does a
    step the plan does not arm (off the fused verify)."""
    worker, forks = _fork_worker(monkeypatch, fc_early=not final_state)
    md = _CaptureMetadata(1)
    if final_state:
        md.layers_to_capture = (dispatch.FINAL_HIDDEN_LAYER_ID, 29, 56)
        step = worker.begin_step(_attn(1), _spec())
        assert step.verify and not step.fc_early
        step.capture_norm = None  # the capture's own kernel is not what this test drives
    else:
        step = worker.begin_step(_attn(1, contexts=1), _spec())
    for layer_id in md.layers_to_capture:
        worker.capture_hidden_states(step, md, layer_id, None)
    assert not forks and step.fork is None


# ------------------------------------------------------------------ the heads built at load

_HEAD_ROWS = 64
_HIDDEN = 32


def _drafter_head(head_weight=None, padding_size: int = 0):
    weight = (
        head_weight
        if head_weight is not None
        else torch.zeros((_HEAD_ROWS, _HIDDEN), dtype=torch.bfloat16)
    )
    return SimpleNamespace(
        weight=weight,
        bias=None,
        tp_mode=TensorParallelMode.COLUMN,
        padding_size=padding_size,
        tp_size=4,
    )


@pytest.fixture
def no_gpu_draft_head(monkeypatch):
    """The fused head's CUDA-only lookup replaced: a 148-SM device."""
    monkeypatch.setattr(m3_draft_step, "_num_sms", lambda: 148)


def test_draft_head_that_fails_its_round_trip_keeps_the_bf16_fragments(
    no_gpu_draft_head, monkeypatch
) -> None:
    """Fail closed at load: a coding of the drafter head that does not decode to the weight bit for bit is dropped
    and the fused loop streams the BF16 fragments (the same values)."""
    real = target_head_entry.encode_chunked

    def corrupt(weight, *args, **kwargs):
        packed, base, exc_off, exc_pos, exc_w = real(weight)
        packed = packed.clone()
        packed[5] ^= 2
        return packed, base, exc_off, exc_pos, exc_w

    monkeypatch.setattr(m3_draft_step, "encode_chunked", corrupt)
    weight = torch.ones((_HEAD_ROWS, 128), dtype=torch.bfloat16)
    head = m3_draft_step.prepare_head(_drafter_head(weight), 1, dispatch.DRAFT_HEAD_CODED)
    assert not head.coded and head.exc_off is None
    # Tolerance: exact; the fragments only reorder the head's BF16 values (no floating point arithmetic).
    assert torch.equal(draft_step_entry.from_fragments(head.wf), weight)


def test_only_an_unpadded_sharded_drafter_head_takes_the_fused_loop(no_gpu_draft_head) -> None:
    """The fused loop's load-time condition: a vocab-sharded BF16 head without padding that the kernel can own."""
    for lm_head, served in ((_drafter_head(), True), (_drafter_head(padding_size=16), False)):
        assert (dispatch._sharded_head(lm_head) and m3_draft_step.head_supported(lm_head)) == served


_TARGET_ROWS = 64
_TARGET_K = 128


def _target_lm_head(weight=None):
    if weight is None:
        g = torch.Generator().manual_seed(7)
        weight = (torch.randn(_TARGET_ROWS, _TARGET_K, generator=g) * 0.02).to(torch.bfloat16)
    return SimpleNamespace(
        weight=weight, bias=None, tp_mode=TensorParallelMode.COLUMN, padding_size=0, tp_size=4
    )


@pytest.fixture
def no_gpu_target_head(monkeypatch):
    monkeypatch.setattr(m3_target_head, "_num_sms", lambda: 148)


def test_the_coded_target_head_is_built_for_its_head(no_gpu_target_head) -> None:
    lm_head = _target_lm_head()
    head = dispatch.M3Eagle3Worker._m3_coded_head(lm_head)
    assert head is not None and head.coded and head.weight is lm_head.weight


def test_target_head_that_fails_its_round_trip_keeps_the_bf16_gemm(
    no_gpu_target_head, monkeypatch
) -> None:
    """Fail closed at load: a coding that does not decode to the weight bit for bit is dropped, and the verify runs
    the head's GEMM at every row count (``m3_target_logits`` without a coded copy)."""
    real = target_head_entry.encode_chunked

    def corrupt(weight, *args, **kwargs):
        packed, base, exc_off, exc_pos, exc_w = real(weight)
        packed = packed.clone()
        packed[3] ^= 1
        return packed, base, exc_off, exc_pos, exc_w

    monkeypatch.setattr(m3_target_head, "encode_chunked", corrupt)
    assert dispatch.M3Eagle3Worker._m3_coded_head(_target_lm_head()) is None


def test_an_unsupported_target_head_is_not_coded(no_gpu_target_head) -> None:
    narrow = _target_lm_head(torch.zeros((_TARGET_ROWS, 96), dtype=torch.bfloat16))
    assert dispatch.M3Eagle3Worker._m3_coded_head(narrow) is None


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


def _producer_core(nvfp4: bool = True, heads: int = 16, kv_heads: int = 1):
    """What the producer dispatch reads off the core before its first precondition."""
    return SimpleNamespace(
        main_kv_is_nvfp4=nvfp4, heads=heads, kv_heads=kv_heads, index_heads=kv_heads
    )


@pytest.mark.parametrize(
    "nvfp4,heads,kv_heads,covered",
    [(True, 16, 1, True), (False, 16, 1, False), (True, 8, 1, False), (True, 16, 2, False)],
    ids=["tp4_nvfp4", "fp8_cache", "tp8_heads", "two_kv_heads"],
)
def test_only_the_tp4_nvfp4_layers_take_the_producer(nvfp4, heads, kv_heads, covered) -> None:
    """``PRODUCER`` covers a sparse layer on an NVFP4 cache at the TP4 heads only."""
    assert dispatch._producer_covered(_producer_core(nvfp4, heads, kv_heads)) == covered


# ------------------------------------------------------------------ the shell's speculative plumbing


def test_the_shell_installs_guided_decoding_on_the_worker() -> None:
    """With speculation the guided decoder goes to the worker (the in-tree one-engine shell's delegation); without a
    worker the shell reports it cannot take one."""
    shell_cls = dispatch.ModelingV2MiniMaxM3Nvfp4Sm103Tp4
    shell = shell_cls.__new__(shell_cls)
    torch.nn.Module.__init__(shell)
    installed = []
    shell.spec_worker = SimpleNamespace(set_guided_decoder=lambda g: installed.append(g) or True)
    decoder = object()
    assert shell.set_guided_decoder(decoder) and installed == [decoder]
    shell.spec_worker = None
    assert shell.set_guided_decoder(decoder) is False
