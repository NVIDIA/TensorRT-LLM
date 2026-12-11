# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP target's decode attention levers (``attention.py``): the full-attention decode FMHA
and the one-launch pre-attention prep (``dep_preattn_prep``).

Host part (no device, no built package): ``attention.py`` is loaded from its file with its TEP
modules replaced by stand-ins. Pinned:

* the head-group remap: the pool view (page ``t``'s head group ``g`` is page ``4t + g``), the
  pseudo-requests' block table (``4t + g`` at pseudo-request ``g * n + r``) and lengths, the
  query permutation and its inverse on the output;
* the remapped call computes the 16-head attention: an fp32 reference of the 4-KV-head
  pseudo-requests, run on the remapped inputs and written back, equals the fp32 reference of
  the 16-head call;
* the call checks (more than 32 sequences, another cache view, a non-contiguous query or
  output, another table) and the TEP checks run on the remapped call (4 KV heads, 4n
  sequences);
* the per-forward table / length cache (one remap per forward, cleared by the first layer);
* the mixin: steps the TEP filter refuses are the class behind it; other steps run inside the
  intercept and are counted in the census;
* the installers: the decode FMHA selection is handed the full-attention layers only; the
  grouped path checks every full-attention layer before it compiles or re-classes any, and
  compiles per PDL setting; ``modeling._install_attention`` installs the selection first,
  the grouped path only when planned, and agrees a compile or device error of the grouped
  path's installer (``RuntimeError``) over the ranks as it does a check's ``ValueError``.

``dep_preattn_prep``'s installer (host): it refuses where the built-in prep runs other kernels,
checks every layer before it re-classes any, and returns a ``DecodePrep`` over the TEP op module;
``DecodePrep`` refuses a call outside the op's preconditions before any launch.

Device part (sm107 with the built package; skipped elsewhere): ``DecodePrep`` and the TEP
``preattn_prep`` op at a DEP rank's heads (128 query, 16 KV) are bitwise the built-in attention's
``preprocess_qkv`` + ``convert_qkv`` at decode row counts 8..256, on RoPE and NoPE layers, eager
and under CUDA-graph replay, and the re-classed attention's ``preprocess_qkv`` hands those bits
on. The grouped launch is bitwise
the TEP kernel on explicitly built pseudo-request inputs, within the kernel's band of the fp32
16-head reference, the same under CUDA-graph capture and replay, at 2..32 sequences; 33
sequences decline.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_DEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_TEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_ALIAS = "_musespark_open_dep_attention_under_test"
_REAL = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep.attention"
)


def _load():
    package = types.ModuleType(_ALIAS)
    package.__path__ = [str(_DEP_DIR)]
    tep = types.ModuleType(f"{_ALIAS}._tep")
    tep.TEP_PACKAGE = "_tep_package_not_imported"
    sys.modules[_ALIAS] = package
    sys.modules[f"{_ALIAS}._tep"] = tep
    spec = importlib.util.spec_from_file_location(f"{_ALIAS}.attention", _DEP_DIR / "attention.py")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = _ALIAS
    # Registered under its alias for the module's dataclasses; the alias names nothing else.
    sys.modules[f"{_ALIAS}.attention"] = module
    spec.loader.exec_module(module)
    return module


ATT = _load()


def _decode_kwargs_of_tep() -> frozenset:
    """The TEP call's ``DECODE_KWARGS``, read from its file."""
    path = _TEP_DIR / "kernels/multi_request_split_kv/attention.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets] == ["DECODE_KWARGS"]:
            return frozenset(ast.literal_eval(node.value.args[0]))
    raise AssertionError("DECODE_KWARGS not found")


DECODE_KWARGS = _decode_kwargs_of_tep()
N, ROWS, G, H, D, PAGE = 5, 8, 16, 128, 64, 32


# ---- an fp32 reference of the decode call ---------------------------------------------------


def reference(query, pool, tables, seq_lens, rows, scale=0.125):
    """fp32 causal decode attention: row ``t`` of request ``b`` attends keys ``j <= L_b - rows +
    t`` through ``tables[b, 0]`` (K) / ``tables[b, 1]`` (V) into ``pool [pages, G, 32, 64]``."""
    kv_heads = pool.shape[1]
    pool = pool.float()
    q = query.float().view(-1, kv_heads * 8, D)
    out = torch.zeros_like(q)
    for b in range(seq_lens.numel()):
        length = int(seq_lens[b])
        keys = torch.arange(length)
        k = pool[tables[b, 0, keys // PAGE].long(), :, keys % PAGE].float()
        v = pool[tables[b, 1, keys // PAGE].long(), :, keys % PAGE].float()
        for t in range(rows):
            pos = length - rows + t
            for h in range(kv_heads):
                qs = q[b * rows + t, 8 * h : 8 * (h + 1)]
                s = qs @ k[: pos + 1, h].T * scale
                out[b * rows + t, 8 * h : 8 * (h + 1)] = torch.softmax(s, -1) @ v[: pos + 1, h]
    return out


def _case(n=N, lengths=None, seed=0):
    gen = torch.Generator().manual_seed(seed)
    lengths = lengths or [40 + 37 * i for i in range(n)]
    pages_of = [-(-length // PAGE) for length in lengths]
    width = max(pages_of) + 1
    total = sum(pages_of) * 2 + 3
    pool = torch.randn(total, G, PAGE, D, generator=gen)
    perm = torch.randperm(total, generator=gen).to(torch.int32)
    tables = torch.full((n + 2, 2, width), -7, dtype=torch.int32)
    used = 0
    for b, count in enumerate(pages_of):
        for kv in range(2):
            tables[b, kv, :count] = perm[used : used + count]
            used += count
    query = torch.randn(n * ROWS, H, D, generator=gen)
    return query, pool, tables, torch.tensor(lengths, dtype=torch.int32)


# ---- the head-group remap ---------------------------------------------------------------------


def test_the_pool_view_holds_page_t_head_group_g_at_page_4t_plus_g():
    pool = torch.arange(3 * G * PAGE * D, dtype=torch.float32).view(3, G, PAGE, D)
    view = ATT.group_pool(pool)
    assert view.shape == (12, 4, PAGE, D) and view.data_ptr() == pool.data_ptr()
    for t in range(3):
        for g in range(4):
            assert torch.equal(view[4 * t + g], pool[t, 4 * g : 4 * g + 4])


def test_the_pseudo_tables_and_lengths_are_group_major():
    _, _, tables, seq_lens = _case()
    grouped = ATT.group_block_tables(tables, N)
    lengths = ATT.group_seq_lens(seq_lens)
    assert grouped.shape == (4 * N, 2, tables.shape[2]) and grouped.is_contiguous()
    assert grouped.dtype == torch.int32 and lengths.dtype == torch.int32
    for g in range(4):
        for r in range(N):
            assert torch.equal(grouped[g * N + r], tables[r] * 4 + g)
            assert int(lengths[g * N + r]) == int(seq_lens[r])


def test_the_query_permutation_and_its_inverse():
    query = torch.randn(N * ROWS, H, D)
    grouped = ATT.group_query(query, N, ROWS)
    assert grouped.shape == (4 * N * ROWS, 32, D) and grouped.is_contiguous()
    for g in range(4):
        for r in range(N):
            for t in range(ROWS):
                row = (g * N + r) * ROWS + t
                assert torch.equal(grouped[row], query[r * ROWS + t, 32 * g : 32 * (g + 1)])
    out = torch.empty(N * ROWS, H * D)
    ATT.ungroup_output(grouped.view(4 * N * ROWS, -1), out, N, ROWS)
    assert torch.equal(out, query.view(N * ROWS, -1))


@pytest.mark.parametrize("n", [2, 5])
def test_the_remapped_call_computes_the_16_head_attention(n):
    query, pool, tables, seq_lens = _case(n, seed=n)
    want = reference(query, pool, tables, seq_lens, ROWS)
    pseudo = reference(
        ATT.group_query(query, n, ROWS),
        ATT.group_pool(pool),
        ATT.group_block_tables(tables, n),
        ATT.group_seq_lens(seq_lens),
        ROWS,
    )
    got = torch.empty(n * ROWS, H * D)
    ATT.ungroup_output(pseudo.reshape(4 * n * ROWS, -1), got, n, ROWS)
    torch.testing.assert_close(got.view(n * ROWS, H, D), want, rtol=1e-5, atol=1e-5)


def test_the_step_cache_remaps_once_per_forward():
    _, _, tables, seq_lens = _case()
    step = ATT.GroupedStep()
    first = step.grouped(tables, seq_lens, N)
    again = step.grouped(tables, seq_lens, N)
    assert first[0] is again[0] and first[1] is again[1]
    assert step.grouped(tables, seq_lens, N - 1)[0] is not first[0]
    step.begin()
    assert step.grouped(tables, seq_lens, N)[0] is not first[0]


# ---- the call, on stand-ins for the TEP modules ----------------------------------------------


class _TepCall:
    """The TEP ``MultiRequestCall``: records what it was asked to check."""

    seen: list = []
    answer = None

    def __init__(self, kv_heads, window):
        self.kv_heads, self.window = kv_heads, window

    def decline(self, kwargs):
        _TepCall.seen.append((self.kv_heads, self.window, kwargs))
        return _TepCall.answer


def _kernel(q2, pool, tables, seq_lens, bmm1, bmm2, out, window=0, enable_pdl=False):
    rows = q2.shape[0] // seq_lens.numel()
    result = reference(q2.view(q2.shape[0], -1, D), pool, tables, seq_lens, rows)
    out.copy_(result.reshape(out.shape).to(out.dtype))
    return out


class _Census:
    def __init__(self, layers):
        self.layers = layers
        self.records = []
        self.begins = self.ends = 0

    def begin(self):
        self.begins += 1

    def record(self, layer_idx, kind, detail=""):
        self.records.append((layer_idx, kind, detail))

    def end(self):
        self.ends += 1


@pytest.fixture
def stubs(monkeypatch):
    intercepted = []

    @contextlib.contextmanager
    def intercepting(call):
        intercepted.append(call)
        yield

    modules = {
        "kernels.multi_request_split_kv.attention": types.SimpleNamespace(
            DECODE_KWARGS=DECODE_KWARGS,
            MultiRequestCall=_TepCall,
            MultiRequestCensus=_Census,
            takes_step=lambda md, minimum=2: md.num_contexts == 0 and md.num_seqs >= minimum,
        ),
        "ops.attention.multi_request_split_kv": types.SimpleNamespace(
            multi_request_split_kv=_kernel, MAX_REQUESTS=128, REQUEST_BUILDS=(64, 128)
        ),
        "attention_forward": types.SimpleNamespace(
            intercepting=intercepting, decode_reachable=lambda: None
        ),
    }
    monkeypatch.setattr(ATT, "tep", lambda name: modules[name])
    _TepCall.seen, _TepCall.answer = [], None
    return types.SimpleNamespace(intercepted=intercepted, modules=modules)


def _kwargs(query, pool, tables, seq_lens, **over):
    kwargs = {name: None for name in DECODE_KWARGS}
    kwargs.update(
        query=query,
        kv_cache=(pool, pool),
        block_tables=tables,
        seq_lens=seq_lens,
        q_len_per_req=ROWS,
        out=torch.empty(query.shape[0], H * D, dtype=torch.bfloat16),
        bmm1_scale=0.125,
        bmm2_scale=1.0,
        window_left=-1,
        kv_layout="HND",
        backend="trtllm-gen",
        enable_pdl=False,
        uses_shared_paged_kv_idx=False,
    )
    kwargs.update(over)
    return kwargs


def _fp8(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn)


def test_the_call_runs_the_tep_checks_on_the_remapped_call_and_writes_out(stubs):
    query, pool, tables, seq_lens = _case()
    kwargs = _kwargs(_fp8(query), _fp8(pool), tables, seq_lens)
    call = ATT.GroupedMultiRequestCall(step=ATT.GroupedStep())
    assert call.decline(kwargs) is None
    ((kv_heads, window, checked),) = _TepCall.seen
    assert (kv_heads, window) == (4, 0)
    assert checked["kv_cache"][0].shape == (4 * pool.shape[0], 4, PAGE, D)
    assert checked["seq_lens"].numel() == 4 * N and checked["block_tables"].shape[0] == 4 * N
    assert checked["query"].shape == (4 * N * ROWS, 32, D)
    assert checked["out"].numel() == checked["query"].numel()
    call.launch(kwargs)
    assert call.launched
    want = reference(_fp8(query).float(), _fp8(pool).float(), tables, seq_lens, ROWS)
    got = kwargs["out"].float().view(N * ROWS, H, D)
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)


def test_a_tep_refusal_names_the_head_groups(stubs):
    query, pool, tables, seq_lens = _case()
    _TepCall.answer = "multi_request_split_kv was not compiled before this capture"
    call = ATT.GroupedMultiRequestCall(step=ATT.GroupedStep())
    reason = call.decline(_kwargs(_fp8(query), _fp8(pool), tables, seq_lens))
    assert reason == "head groups: multi_request_split_kv was not compiled before this capture"


def _bad_cases():
    query, pool, tables, seq_lens = _case()
    q8, p8 = _fp8(query), _fp8(pool)
    long_lengths = torch.full((33,), 64, dtype=torch.int32)
    long_query = _fp8(torch.randn(33 * ROWS, H, D))
    wide_tables = torch.zeros(33, 2, 4, dtype=torch.int32)
    return {
        "33 sequences": _kwargs(long_query, p8, wide_tables, long_lengths),
        "another cache view": _kwargs(q8, _fp8(torch.randn(4, 8, PAGE, D)), tables, seq_lens),
        "another query": _kwargs(
            q8.transpose(0, 1).contiguous().transpose(0, 1), p8, tables, seq_lens
        ),
        "another output": _kwargs(
            q8, p8, tables, seq_lens, out=torch.empty(N * ROWS, H * D, dtype=torch.float16)
        ),
        "another block table": _kwargs(q8, p8, tables[:, :, :1].expand(-1, -1, 3), seq_lens),
        "not one K/V pool": _kwargs(q8, p8, tables, seq_lens, kv_cache=(p8, p8.clone())),
        "q_len None": _kwargs(q8, p8, tables, seq_lens, q_len_per_req=None),
        "the FMHA was called with": dict(_kwargs(q8, p8, tables, seq_lens), extra=1),
    }


@pytest.mark.parametrize("expected", sorted(_bad_cases()))
def test_the_call_checks(stubs, expected):
    reason = ATT.GroupedMultiRequestCall(step=ATT.GroupedStep()).decline(_bad_cases()[expected])
    assert reason is not None and reason.startswith(expected), reason
    assert not _TepCall.seen


def test_the_grouped_path_takes_up_to_32_sequences():
    assert ATT.MAX_GROUPED_REQUESTS == 32 and ATT.GROUPS == 4
    assert ATT.KERNEL_MAX_REQUESTS == ATT.KERNEL_REQUEST_BUILDS[-1]
    tep_op = (_TEP_DIR / "ops/attention/multi_request_split_kv.py").read_text()
    assert "REQUEST_BUILDS = (64, 128)" in tep_op and "RANK_KV_HEADS = {8: 2, 4: 4}" in tep_op


# ---- the mixin and the installer's checks ----------------------------------------------------


class _Base:
    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        self.calls = []

    def forward(self, position_ids, hidden_states, attn_metadata, *args, **kwargs):
        return self._attn_impl(None, None, None, attn_metadata)

    def _attn_impl(self, q, k, v, attn_metadata, *args, **kwargs):
        self.calls.append(attn_metadata)
        return "out"


def test_the_mixin_intercepts_decode_steps_of_two_or_more_sequences_only(stubs):
    layers = [_Base(3), _Base(7)]
    step, census = ATT.adopt_full_attention_mr(layers)
    assert all(type(layer).__name__ == "_BaseDepMR" for layer in layers)
    assert layers[0]._dep_mr_first and layers[1]._dep_mr_last
    decode = types.SimpleNamespace(num_contexts=0, num_seqs=4)
    for layer in layers:
        assert layer.forward(None, None, decode) == "out"
    assert len(stubs.intercepted) == 2 and census.begins == 1 and census.ends == 1
    assert [kind for _, kind, _ in census.records] == [ATT.BUILTIN, ATT.BUILTIN]
    for metadata in (
        types.SimpleNamespace(num_contexts=1, num_seqs=4),
        types.SimpleNamespace(num_contexts=0, num_seqs=1),
        types.SimpleNamespace(num_contexts=0, num_seqs=33),
    ):
        layers[0].forward(None, None, metadata)
    assert len(stubs.intercepted) == 2


def test_the_installer_checks_every_full_attention_layer():
    def attention(heads=128, kv=16, dim=64, scale=0.125, lib=True):
        return types.SimpleNamespace(
            num_heads=heads, num_key_value_heads=kv, head_dim=dim, attn=(scale, lib)
        )

    def check(module):
        return ATT.check_full_attention_mr(
            module, lambda a: object() if a[1] else None, lambda a: a[0]
        )

    assert check(attention()) == []
    assert check(attention(heads=32, kv=4)) == ["32 query / 4 KV heads"]
    assert check(attention(dim=128)) == ["head_dim is not 64"]
    assert check(attention(scale=1.0)) == ["its softmax scale is not 1 / sqrt(64)"]
    assert "dep_decode_fmha" in check(attention(lib=False))[0]


def test_the_target_reads_the_tep_modules_it_declares_only():
    # attention.py and prep_fold.py (dep_prep_append) read the TEP modules through ``tep``.
    text = (_DEP_DIR / "attention.py").read_text() + (_DEP_DIR / "prep_fold.py").read_text()
    for name in ATT.TEP_MODULES:
        assert f'tep("{name}")' in text, name
    with pytest.raises(KeyError):
        ATT.tep("layers")
    for path in ATT.TEP_MODULES:
        assert (_TEP_DIR / (path.replace(".", "/") + ".py")).exists(), path


def _layer(layer_idx, sliding):
    return types.SimpleNamespace(
        self_attn=types.SimpleNamespace(layer_idx=layer_idx, is_sliding=sliding)
    )


def test_the_decode_fmha_selection_takes_the_full_attention_layers_only(monkeypatch):
    seen = []

    def select_decode_fmha(layers, compute_capability):
        seen.append(([layer.self_attn.layer_idx for layer in layers], compute_capability))
        return len(layers)

    attention = types.SimpleNamespace(select_decode_fmha=select_decode_fmha)
    monkeypatch.setattr(ATT, "tep", lambda name: {"attention": attention}[name])
    model = types.SimpleNamespace(layers=[_layer(i, i % 4 != 3) for i in range(8)])
    assert ATT.install_decode_fmha(model, (10, 7)) == 2
    assert seen == [([3, 7], (10, 7))]


class _FullAttention:
    """A full-attention layer's attention module, as far as the grouped installer reads it."""

    def __init__(self, layer_idx, kv_heads=16, pdl=True):
        self.layer_idx = layer_idx
        self.is_sliding = False
        self.num_heads = 8 * kv_heads
        self.num_key_value_heads = kv_heads
        self.head_dim = D
        self.attn = types.SimpleNamespace(scale=0.125, lib=types.SimpleNamespace(_enable_pdl=pdl))


@pytest.fixture
def installer(monkeypatch):
    utils = types.ModuleType("fmha_utils_stand_in")
    utils.get_bmm1_scale = lambda attn: attn.scale
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.attention.backends.fmha.utils", utils)
    modules = {
        "attention_forward": types.SimpleNamespace(decode_reachable=lambda: None),
        "attention": types.SimpleNamespace(trtllm_gen_fmha=lambda attn: attn.lib),
        "kernels.multi_request_split_kv.attention": types.SimpleNamespace(
            MultiRequestCensus=_Census
        ),
    }
    monkeypatch.setattr(ATT, "tep", lambda name: modules[name])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 7))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    compiled = []
    monkeypatch.setattr(
        ATT, "precompile_full_attention_mr", lambda device, pdl: compiled.append((device, pdl))
    )
    return compiled


def _model(*attentions):
    """A model of ``attentions`` with a sliding-window layer after the first; and that layer."""
    sliding = _FullAttention(1)
    sliding.is_sliding = True
    chosen = [attentions[0], sliding, *attentions[1:]]
    layers = [types.SimpleNamespace(self_attn=attention) for attention in chosen]
    return types.SimpleNamespace(layers=layers), sliding


def test_the_grouped_installer_compiles_then_reclasses_the_full_attention_layers(installer):
    first, last = _FullAttention(3), _FullAttention(7, pdl=False)
    model, sliding = _model(first, last)
    assert ATT.install_full_attention_mr(model) == 2
    assert installer == [(0, (True, False))]
    assert type(first).__name__ == type(last).__name__ == "_FullAttentionDepMR"
    assert type(sliding) is _FullAttention
    assert first._dep_mr_first and not first._dep_mr_last
    assert last._dep_mr_last and not last._dep_mr_first
    assert first._dep_mr_step is last._dep_mr_step
    assert first._dep_mr_census is last._dep_mr_census
    assert first._dep_mr_census.layers == (3, 7)


def test_a_grouped_installer_refusal_compiles_and_changes_nothing(installer):
    good, bad = _FullAttention(3), _FullAttention(7, kv_heads=4)
    model, _ = _model(good, bad)
    with pytest.raises(ValueError, match="layer 7: 32 query / 4 KV heads"):
        ATT.install_full_attention_mr(model)
    assert installer == []
    assert type(good) is _FullAttention and type(bad) is _FullAttention


def test_the_grouped_installer_needs_sm107(installer, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 3))
    model, _ = _model(_FullAttention(3))
    with pytest.raises(ValueError, match="sm_107 only"):
        ATT.install_full_attention_mr(model)
    assert installer == []


def _install_attention(dispatch):
    """``modeling._install_attention`` (and the module statements it reads), executed from
    its file with ``dispatch`` as ``_dispatch``; ``from . import attention`` is this test's
    ``ATT``."""
    path = _DEP_DIR / "modeling.py"
    wanted = {"_install_attention", "_MR_INSTALL_REFUSALS"}
    body = [
        node
        for node in ast.parse(path.read_text()).body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(target, "id", None) in wanted for target in node.targets)
        )
    ]
    scope = {
        "__name__": f"{_ALIAS}.modeling",
        "__package__": _ALIAS,
        "_dispatch": dispatch,
        "logger": types.SimpleNamespace(info=lambda message: None),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope["_install_attention"]


class _Plan:
    rank0 = True

    def __init__(self, *paths):
        self.paths = set(paths)
        self.reports = {}

    def enabled(self, name):
        return name in self.paths

    def installed(self, name, ok, why=""):
        self.reports[name] = ok


@pytest.fixture
def agreed():
    """A one-rank ``agreed_install``: a refusal of ``refusals`` comes back as the agreed
    ``ValueError``; anything else propagates (unagreed, as on a real group)."""
    refusals_seen = []

    def agreed_install(mapping, install, refusals=(ValueError,)):
        refusals_seen.append(tuple(refusals))
        try:
            return install()
        except refusals as error:
            raise ValueError(f"agreed: {error}") from error

    dispatch = types.SimpleNamespace(agreed_install=agreed_install, TAG="[dep]")
    return dispatch, refusals_seen


def test_install_attention_selects_first_and_groups_only_when_planned(agreed, monkeypatch):
    dispatch, refusals_seen = agreed
    order = []
    monkeypatch.setattr(ATT, "install_decode_fmha", lambda model, cc: order.append("fmha") or 16)
    monkeypatch.setattr(ATT, "install_full_attention_mr", lambda model: order.append("mr") or 16)
    install = _install_attention(dispatch)
    model = types.SimpleNamespace(layers=[None] * 62)
    plan = _Plan("dep_decode_fmha")
    install(model, None, plan, (10, 7))
    assert order == ["fmha"] and plan.reports == {"dep_decode_fmha": True}
    order.clear()
    plan = _Plan("dep_decode_fmha", "dep_full_attention_mr")
    install(model, None, plan, (10, 7))
    assert order == ["fmha", "mr"]
    assert plan.reports == {"dep_decode_fmha": True, "dep_full_attention_mr": True}
    assert RuntimeError in refusals_seen[-1] and ValueError in refusals_seen[-1]


def test_install_attention_agrees_a_grouped_build_error(agreed, monkeypatch):
    dispatch, _ = agreed

    def build_error(model):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(ATT, "install_decode_fmha", lambda model, cc: 16)
    monkeypatch.setattr(ATT, "install_full_attention_mr", build_error)
    plan = _Plan("dep_decode_fmha", "dep_full_attention_mr")
    with pytest.raises(ValueError, match="agreed: compile failed"):
        _install_attention(dispatch)(types.SimpleNamespace(layers=[]), None, plan, (10, 7))
    assert plan.reports == {"dep_decode_fmha": True}


# ---- dep_preattn_prep: the installer ---------------------------------------------------------


def _preattn_stubs(monkeypatch, mismatch=None, refuse_layer=None):
    """Stand-ins for the TEP attention module and op module; returns what they record."""
    seen = {"checked": [], "adopted": []}

    class TepAttention:
        @classmethod
        def check(cls, attention):
            seen["checked"].append(attention.layer_idx)
            if attention.layer_idx == refuse_layer:
                raise ValueError(f"layer {attention.layer_idx}: preattn_prep cannot replace")

        @classmethod
        def adopt(cls, attention):
            seen["adopted"].append(attention.layer_idx)
            return attention

    op = types.SimpleNamespace(is_rope_table=lambda table: table.dtype == torch.float32)
    modules = {
        "attention": types.SimpleNamespace(
            _builtin_prep_kernel_mismatch=lambda: mismatch, MuseSparkOpenTepAttention=TepAttention
        ),
        "ops.attention.preattn_prep": op,
    }
    monkeypatch.setattr(ATT, "tep", lambda name: modules[name])
    model = types.SimpleNamespace(
        layers=[_layer(index, sliding=index % 4 != 3) for index in range(8)]
    )
    return seen, op, model


def test_the_prep_installer_checks_every_layer_then_reclasses_and_returns_the_op(monkeypatch):
    seen, module, model = _preattn_stubs(monkeypatch)
    prep = ATT.install_preattn_prep(model)
    assert isinstance(prep, ATT.DecodePrep) and prep.module is module
    assert seen["checked"] == list(range(8)) and seen["adopted"] == list(range(8))


def test_the_decode_prep_refuses_a_call_outside_the_op_preconditions_before_launching():
    prep = ATT.DecodePrep(types.SimpleNamespace(is_rope_table=lambda t: t.dtype == torch.float32))
    width = 2 * (H + G) * D
    table = torch.zeros(64, 2, 32)
    positions = torch.zeros(3, dtype=torch.int32)
    args = (H, G, 1e-5, 5.0, False)
    with pytest.raises(ValueError, match="BF16"):
        prep(torch.zeros(3, width), table, positions, *args)
    with pytest.raises(ValueError, match="BF16"):
        prep(torch.zeros(3, width - 64, dtype=torch.bfloat16), table, positions, *args)
    with pytest.raises(ValueError, match="one position per row"):
        prep(torch.zeros(3, width, dtype=torch.bfloat16), table, positions[:2], *args)
    with pytest.raises(ValueError, match="one position per row"):
        prep(torch.zeros(3, width, dtype=torch.bfloat16), table.half(), positions, *args)
    with pytest.raises(ValueError, match="without a cos/sin table"):
        prep(torch.zeros(3, width, dtype=torch.bfloat16), None, positions, *args)
    qkv_out, gate_out = prep(torch.zeros(0, width, dtype=torch.bfloat16), None, None, *args)
    assert tuple(qkv_out.shape) == (0, (H + 2 * G) * D) and tuple(gate_out.shape) == (0, H * D)


def test_a_prep_installer_refusal_changes_nothing(monkeypatch):
    seen, _, model = _preattn_stubs(monkeypatch, refuse_layer=5)
    with pytest.raises(ValueError, match="layer 5"):
        ATT.install_preattn_prep(model)
    assert seen["adopted"] == []


def test_the_prep_installer_refuses_another_builtin_norm_kernel(monkeypatch):
    seen, _, model = _preattn_stubs(monkeypatch, mismatch="the CUDA-JIT RMSNorm")
    with pytest.raises(ValueError, match="dep_preattn_prep .* CUDA-JIT RMSNorm"):
        ATT.install_preattn_prep(model)
    assert seen == {"checked": [], "adopted": []}


# ---- device: the grouped launch on sm107 -----------------------------------------------------


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


needs_sm107 = pytest.mark.skipif(not _sm107(), reason="needs an sm_107 device")


def _device_case(n, max_len=6000, seed=0, q_scale=4.0):
    """A served-like decode call on the device: lognormal lengths, FP8 pool and E4M3 query,
    fp32 device scales."""
    gen = torch.Generator().manual_seed(seed)
    lengths = [
        max(ROWS + 1, min(max_len, int(1500 * math.exp(0.65 * float(z)))))
        for z in torch.randn(n, generator=gen)
    ]
    query, pool, tables, seq_lens = _case(n, lengths, seed)
    dev = torch.device("cuda")
    q8 = _fp8(query * q_scale).to(dev)
    p8 = _fp8(pool).to(dev)
    scales = (torch.tensor([0.125], device=dev), torch.tensor([1.0], device=dev))
    return q8, p8, tables.to(dev), seq_lens.to(dev), scales


def _device_kwargs(q8, p8, tables, seq_lens, scales):
    return _kwargs(
        q8,
        p8,
        tables,
        seq_lens,
        out=torch.empty(q8.shape[0], H * D, dtype=torch.bfloat16, device=q8.device),
        bmm1_scale=scales[0],
        bmm2_scale=scales[1],
        bmm1_scale_log2=None,
    )


@needs_sm107
@pytest.mark.parametrize("n", [2, 7, 16, 17, 27, 32])
def test_device_grouped_launch_is_the_kernel_on_pseudo_requests(n):
    import importlib

    real = importlib.import_module(_REAL)
    mr = real.tep("ops.attention.multi_request_split_kv")
    real.precompile_full_attention_mr(torch.cuda.current_device(), (False,))
    q8, p8, tables, seq_lens, scales = _device_case(n, seed=n)
    kwargs = _device_kwargs(q8, p8, tables, seq_lens, scales)
    call = real.GroupedMultiRequestCall(step=real.GroupedStep())
    assert call.decline(kwargs) is None
    call.launch(kwargs)
    # The kernel on pseudo-request inputs built by host loops.
    host_tables = torch.empty(4 * n, 2, tables.shape[2], dtype=torch.int32)
    host_query = torch.empty(4 * n * ROWS, 32, D, dtype=torch.float8_e4m3fn)
    q_host, t_host = q8.cpu(), tables.cpu()
    for g in range(4):
        for r in range(n):
            host_tables[g * n + r] = t_host[r] * 4 + g
            for t in range(ROWS):
                host_query[(g * n + r) * ROWS + t] = q_host[r * ROWS + t, 32 * g : 32 * g + 32]
    pseudo_out = torch.empty(4 * n * ROWS, 32 * D, dtype=torch.bfloat16, device="cuda")
    mr.multi_request_split_kv(
        host_query.cuda().view(4 * n * ROWS, -1),
        p8.view(p8.shape[0] * 4, 4, PAGE, D),
        host_tables.cuda(),
        seq_lens.repeat(4),
        scales[0],
        scales[1],
        pseudo_out,
    )
    want = torch.empty_like(kwargs["out"])
    for g in range(4):
        for r in range(n):
            rows = slice(r * ROWS, (r + 1) * ROWS)
            src = pseudo_out[(g * n + r) * ROWS : (g * n + r + 1) * ROWS]
            want[rows, 32 * g * D : 32 * (g + 1) * D] = src
    assert torch.equal(kwargs["out"], want)
    # The kernel's band against fp32 with unrounded P: P is rounded to E4M3 (3 mantissa bits),
    # so on this peaked softmax (scores ~4 sigma) one output differs by up to ~2^-4 of |V|
    # (|V| <= 4 here); a wrong head or page mapping would leave cosine far below 0.9999.
    ref = reference(q8.float().cpu(), p8.float().cpu(), t_host, seq_lens.cpu(), ROWS)
    got = kwargs["out"].float().cpu().view_as(ref)
    err = (got - ref).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert err <= 0.25 and cos >= 0.9999, (err, cos)


@needs_sm107
@pytest.mark.parametrize("n", [2, 16, 17, 32])
def test_device_grouped_launch_under_cuda_graph_capture(n):
    import importlib

    real = importlib.import_module(_REAL)
    real.precompile_full_attention_mr(torch.cuda.current_device(), (False,))
    q8, p8, tables, seq_lens, scales = _device_case(n, seed=100 + n)
    kwargs = _device_kwargs(q8, p8, tables, seq_lens, scales)
    eager = real.GroupedMultiRequestCall(step=real.GroupedStep())
    assert eager.decline(kwargs) is None
    eager.launch(kwargs)
    want = kwargs["out"].clone()
    kwargs["out"].zero_()
    step = real.GroupedStep()
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph):
            step.begin()
            captured = real.GroupedMultiRequestCall(step=step)
            assert captured.decline(kwargs) is None
            captured.launch(kwargs)
    torch.cuda.current_stream().wait_stream(side)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(kwargs["out"], want)
    # Replayed at other lengths of the same pages: the kernel reads the lengths on the device.
    seq_lens.copy_(torch.clamp(seq_lens - 3, min=ROWS + 1))
    graph.replay()
    eager2 = real.GroupedMultiRequestCall(step=real.GroupedStep())
    kwargs2 = dict(kwargs, out=torch.empty_like(kwargs["out"]))
    assert eager2.decline(kwargs2) is None
    eager2.launch(kwargs2)
    torch.cuda.synchronize()
    assert torch.equal(kwargs["out"], kwargs2["out"])


@needs_sm107
def test_device_33_sequences_decline():
    import importlib

    real = importlib.import_module(_REAL)
    q8, p8, tables, seq_lens, scales = _device_case(33, seed=33)
    reason = real.GroupedMultiRequestCall(step=real.GroupedStep()).decline(
        _device_kwargs(q8, p8, tables, seq_lens, scales)
    )
    assert reason == "33 sequences"


# ---- device: dep_preattn_prep at a DEP rank's heads ------------------------------------------

#: The checkpoint's per-head constants (``ops/attention/preattn_prep.py``'s ``CKPT_*``).
PREP_EPS = 1e-5
PREP_Q_SCALE = 43.7840518911 / 8.0
PREP_THETA = 500000.0
PREP_MAX_POSITIONS = 1 << 20


def _builtin_attention(rope: bool):
    """A built-in ``MuseSparkOpenAttention`` holding only what its decode prep reads, at a DEP
    rank's heads: 128 query and 16 KV heads of 64, the gate interleaved per query head, the
    weightless Q/K RMSNorms, the GPT-J RoPE table (RoPE layers)."""
    from tensorrt_llm._torch.attention.backends.interface import RopeParams
    from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm
    from tensorrt_llm.functional import RotaryScalingType

    attention = MuseSparkOpenAttention.__new__(MuseSparkOpenAttention)
    torch.nn.Module.__init__(attention)
    attention.layer_idx = 0 if rope else 3
    attention.num_heads, attention.num_key_value_heads, attention.head_dim = H, G, D
    attention.q_size, attention.kv_size = H * D, G * D
    attention.attn_output_gate = True
    attention.fuse_qk_norm_rope = False
    attention.is_qk_norm = False
    attention.rope_fusion = False
    attention.support_fused_qkv = True
    attention.skip_rope = not rope
    attention.scale_query_by = PREP_Q_SCALE
    attention._fuse_qk_norm_rope_gate = False
    attention._qkv_layout_inverse = None
    attention.q_norm = RMSNorm(hidden_size=D, eps=PREP_EPS, dtype=torch.bfloat16, has_weights=False)
    attention.k_norm = RMSNorm(hidden_size=D, eps=PREP_EPS, dtype=torch.bfloat16, has_weights=False)
    attention.aux_stream = torch.cuda.Stream()
    attention.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
    attention.rotary_emb = None
    if rope:
        params = RopeParams(
            dim=D,
            theta=PREP_THETA,
            scale_type=RotaryScalingType.none,
            scale=1.0,
            max_positions=PREP_MAX_POSITIONS,
        )
        attention.rotary_emb = RotaryEmbedding(params, head_dim=D, is_neox=False).cuda()
        attention.rotary_emb.rotary_cos_sin = attention.rotary_emb.rotary_cos_sin.cuda()
    return attention.cuda()


def _projection(rows: int, seed: int):
    """A BF16 decode projection ``[rows, 2 * (H + G) * 64]``: heads over six decades, a few
    special heads (zeros, tiny, near the BF16 maximum), and K=7 verify blocks of positions."""
    gen = torch.Generator().manual_seed(seed)
    width = 2 * (H + G) * D
    heads = torch.randn(rows, width // D, D, generator=gen)
    decades = 10.0 ** torch.randint(-3, 3, (rows, width // D, 1), generator=gen).float()
    heads = heads * decades
    heads[0, 0] = 0.0
    heads[min(1, rows - 1), 1] = 1e-38
    heads[min(2, rows - 1), 2] = 3.0e38 / 64
    qkv = heads.reshape(rows, width).to(torch.bfloat16).cuda()
    starts = torch.randint(0, PREP_MAX_POSITIONS - 16, (-(-rows // 8),), generator=gen)
    positions = (starts[:, None] + torch.arange(8)).reshape(-1)[:rows].to(torch.int32).cuda()
    return qkv, positions


def _builtin_prep(attention, qkv, positions):
    q, k, v, gate = attention.preprocess_qkv(qkv, positions if not attention.skip_rope else None)
    fused, _, _ = attention.convert_qkv(q, k, v)
    return fused, gate.reshape(qkv.shape[0], -1)


@needs_sm107
@pytest.mark.parametrize("rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("rows", [8, 64, 128, 192, 216, 256])
def test_device_preattn_prep_is_the_builtin_prep_at_dep_heads(rope, rows):
    import importlib

    real = importlib.import_module(_REAL)
    attention = _builtin_attention(rope)
    qkv, positions = _projection(rows, seed=rows + rope)
    want_qkv, want_gate = _builtin_prep(attention, qkv, positions)
    tep_attention = real.tep("attention")
    assert tep_attention._builtin_prep_kernel_mismatch() is None
    module = real.tep("ops.attention.preattn_prep")
    pdl = real._tep.tep_dispatch.LAUNCH_PDL
    args = (
        qkv,
        attention.rotary_emb.rotary_cos_sin if rope else None,
        positions if rope else None,
        H,
        G,
        PREP_EPS,
        PREP_Q_SCALE,
        False,
        pdl,
    )
    for prep in (module.preattn_prep, real.DecodePrep(module)):
        got_qkv, got_gate = prep(*args)
        torch.cuda.synchronize()
        assert torch.equal(got_qkv.view(torch.int16), want_qkv.contiguous().view(torch.int16))
        assert torch.equal(got_gate.view(torch.int16), want_gate.contiguous().view(torch.int16))


@needs_sm107
@pytest.mark.parametrize("rope", [True, False], ids=["rope", "nope"])
def test_device_the_adopted_attention_hands_on_the_op_bits_under_graph_replay(rope):
    import importlib

    real = importlib.import_module(_REAL)
    attention = _builtin_attention(rope)
    rows = 192
    qkv, positions = _projection(rows, seed=7 + rope)
    want_qkv, want_gate = _builtin_prep(attention, qkv, positions)
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=attention)])
    op = real.install_preattn_prep(model)
    assert isinstance(op, real.DecodePrep)
    assert type(attention) is real.tep("attention").MuseSparkOpenTepAttention
    attention._preattn_prep = op
    pos = positions if rope else None
    eager_qkv, _, _, eager_gate = attention.preprocess_qkv(qkv, pos)
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph):
            captured_qkv, _, _, captured_gate = attention.preprocess_qkv(qkv, pos)
    torch.cuda.current_stream().wait_stream(side)
    graph.replay()
    torch.cuda.synchronize()
    for got in (eager_qkv, captured_qkv):
        assert torch.equal(got.view(torch.int16), want_qkv.contiguous().view(torch.int16))
    for got in (eager_gate, captured_gate):
        assert torch.equal(got.view(torch.int16), want_gate.contiguous().view(torch.int16))
    # Without the op (a step with context rows) the re-classed attention is the built-in prep.
    attention._preattn_prep = None
    q, k, v, gate = attention.preprocess_qkv(qkv, pos)
    fused, _, _ = attention.convert_qkv(q, k, v)
    assert torch.equal(fused.view(torch.int16), want_qkv.contiguous().view(torch.int16))
    assert torch.equal(gate.reshape(rows, -1).view(torch.int16), want_gate.view(torch.int16))
