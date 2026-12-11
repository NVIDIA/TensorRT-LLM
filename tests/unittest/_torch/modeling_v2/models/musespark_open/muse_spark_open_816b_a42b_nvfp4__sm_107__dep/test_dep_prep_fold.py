# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_prep_append`` (``prep_fold.py``): the full-attention layers' decode preprocess folded
into the decode prep, with the TEP target's ``multi_request_prep_append`` mixin and op.

Host part (no device, no built package): ``attention.py`` and ``prep_fold.py`` are loaded from
their files with the TEP modules replaced by stand-ins. Pinned:

* the installer re-classes the full-attention layers only (every layer with
  ``dep_prep_append_swa``), in front of the class each carries (the grouped MR mixin
  included), sharing one census over those layers, with the fold's minimum sequence count and
  packed-kernel row count; ``select_sliding_fmha`` hands the TEP selection the sliding-window
  layers only;
* it checks every full-attention layer before it re-classes any (not the ``preattn_prep``
  class, another backend, split Q/K/V, another head width, no trtllm-gen library), and refuses
  when the stand-in would not reach the built-in preprocess; a refusal changes nothing;
* ``modeling._install_prep_append`` installs it agreed over the ranks and reports it; with
  ``dep_prep_append_swa`` it selects the sliding-window layers' library first, then folds
  every layer;
* the lever table: ``dep_prep_append`` builds on ``dep_preattn_prep`` and ``dep_decode_fmha``,
  ``dep_prep_append_swa`` on ``dep_prep_append``; all knob-only and bitwise, off unless their lever
  knob is set (``MUSESPARK_OPEN_DEP_FAST_PATHS`` sets it); a lever knob takes ``on`` / ``off`` /
  ``auto`` and declares no parameter.

Device part (sm107 with the built package; skipped elsewhere): at a DEP rank's heads (128
query, 16 KV) and decode steps of 2..32 sequences of 8 rows, ``multi_request_prep_append`` (its
grid and its packed kernel) writes, from the raw projection, the bits the DEP decode prep
(``attention.DecodePrep``) and then ``thop.trtllm_gen_generation_preprocess`` write: the fused
QKV and gate, every byte of the FP8 pool (written and untouched pages), the E4M3 query, the
two scale words and the cumulative query lengths; the same from a captured CUDA graph; and
the TEP ``MultiRequestFoldedPreprocess`` takes that real preprocess call (no mismatch) and
returns views of the same buffers the real call returns. The same with RoPE (the sliding-window
layers' prep) and with the sliding window of 2048 on the call, rows past the window included.
A sliding-window layer's decode attention (TRTLLM backend, real KV cache manager, FP8 KV,
window 2048, 1..32 sequences of 8 rows, every sequence past the window, with or without one
sequence at a long ``max_seq_len`` that sets the host-side maximum a captured graph holds)
gives the same bits with the TEP ``DecodeTrtllmGenFmha`` in front of its libraries as on the
built-in selection. And the composed path: a sliding-window and a full-attention layer built
as ``MuseSparkOpenAttention`` and installed as a DEP16 GEN rank installs them give the same
output bits and cache bytes with ``dep_prep_append`` + ``dep_prep_append_swa`` on as off, at
2 / 17 / 26 sequences, eagerly and under CUDA-graph replay, with both layers folded and the
full layer on ``multi_request_split_kv``.
"""

from __future__ import annotations

import ast
import importlib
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
_ALIAS = "_musespark_open_dep_prep_fold_under_test"
_DEP_PKG = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)
_TEP_PKG = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)


def _load():
    package = types.ModuleType(_ALIAS)
    package.__path__ = [str(_DEP_DIR)]
    tep = types.ModuleType(f"{_ALIAS}._tep")
    tep.TEP_PACKAGE = "_tep_package_not_imported"
    sys.modules[_ALIAS] = package
    sys.modules[f"{_ALIAS}._tep"] = tep
    loaded = {}
    for name in ("attention", "prep_fold"):
        spec = importlib.util.spec_from_file_location(f"{_ALIAS}.{name}", _DEP_DIR / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = _ALIAS
        sys.modules[f"{_ALIAS}.{name}"] = module
        spec.loader.exec_module(module)
        setattr(package, name, module)
        loaded[name] = module
    return loaded["attention"], loaded["prep_fold"]


ATT, FOLD = _load()


# ---- host: the installer ------------------------------------------------------------------------


class _Census:
    def __init__(self, layers):
        self.layers = layers


class _Mixin:
    """The TEP ``MultiRequestPrepAppendAttention`` as far as the installer reads it."""


def _folded_class(base):
    return type(f"{base.__name__}MultiRequestAppend", (_Mixin, base), {})


class _Attention:
    """A layer's adopted attention (``MuseSparkOpenTepAttention``), as far as the fold reads it."""

    def __init__(self, layer_idx, sliding, lib=True):
        self.layer_idx = layer_idx
        self.is_sliding = sliding
        self._preattn_prep = None
        self.attn_backend = "TRTLLM"
        self.support_fused_qkv = True
        self.head_dim = 64
        self.attn = types.SimpleNamespace(lib=object() if lib else None)


class _GroupedAttention(ATT.GroupedMultiRequestAttention, _Attention):
    """A full-attention layer after ``dep_full_attention_mr``."""


def _model(count=8, over=None):
    layers = []
    for index in range(count):
        sliding = index % 4 != 3
        cls = _Attention if sliding else _GroupedAttention
        attention = cls(index, sliding)
        for name, value in (over or {}).get(index, {}).items():
            setattr(attention, name, value)
        layers.append(types.SimpleNamespace(self_attn=attention))
    return types.SimpleNamespace(layers=layers)


@pytest.fixture
def stubs(monkeypatch):
    seen = {"reachable": None}
    modules = {
        "attention_forward": types.SimpleNamespace(preprocess_reachable=lambda: seen["reachable"]),
        "attention": types.SimpleNamespace(trtllm_gen_fmha=lambda attn: attn.lib),
        "kernels.multi_request_prep_append.attention": types.SimpleNamespace(
            MultiRequestCensus=_Census, _folded_class=_folded_class
        ),
    }
    monkeypatch.setattr(ATT, "tep", lambda name: modules[name])
    return seen


def test_the_fold_reclasses_the_full_attention_layers_in_front_of_their_class(stubs):
    model = _model()
    assert FOLD.install(model) == 2
    full = [layer.self_attn for layer in model.layers if not layer.self_attn.is_sliding]
    sliding = [layer.self_attn for layer in model.layers if layer.self_attn.is_sliding]
    assert [attention.layer_idx for attention in full] == [3, 7]
    for attention in full:
        mro = type(attention).__mro__
        assert mro[1] is _Mixin and mro[2] is _GroupedAttention
        assert attention._mr_append_census is full[0]._mr_append_census
        assert attention._mr_append_min_seqs == FOLD.MIN_SEQS == 2
        assert attention._mr_append_packed_min_rows == FOLD.PACKED_MIN_ROWS
        assert attention._mr_append_metadata is None and attention._mr_append_folded is None
    assert full[0]._mr_append_census.layers == (3, 7)
    for attention in sliding:
        assert type(attention) is _Attention
        assert not hasattr(attention, "_mr_append_census")


def test_the_sliding_fold_reclasses_every_layer(stubs):
    model = _model()
    assert FOLD.install(model, sliding=True) == 8
    census = model.layers[0].self_attn._mr_append_census
    assert census.layers == tuple(range(8))
    for layer in model.layers:
        assert type(layer.self_attn).__mro__[1] is _Mixin
        assert layer.self_attn._mr_append_census is census


def test_the_sliding_library_step_hands_the_sliding_layers_only(monkeypatch):
    seen = []
    tep_attention = types.SimpleNamespace(
        select_decode_fmha=lambda layers, cc: seen.append(
            ([layer.self_attn.layer_idx for layer in layers], cc)
        )
        or len(layers)
    )
    monkeypatch.setattr(ATT, "tep", lambda name: {"attention": tep_attention}[name])
    model = _model()
    assert FOLD.select_sliding_fmha(model, (10, 7)) == 6
    assert seen == [([0, 1, 2, 4, 5, 6], (10, 7))]


def test_a_sliding_fold_refusal_names_the_sliding_layer(stubs):
    model = _model(over={1: {"attn": types.SimpleNamespace(lib=None)}})
    assert FOLD.install(model) == 2
    model = _model(over={1: {"attn": types.SimpleNamespace(lib=None)}})
    with pytest.raises(ValueError, match="layer 1: no trtllm-gen FMHA library"):
        FOLD.install(model, sliding=True)
    assert all(type(layer.self_attn) in (_Attention, _GroupedAttention) for layer in model.layers)


def test_the_fold_takes_the_packed_row_count_it_is_handed(stubs):
    model = _model()
    FOLD.install(model, packed_min_rows=None)
    assert model.layers[3].self_attn._mr_append_packed_min_rows is None


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"attn": types.SimpleNamespace(lib=None)}, "no trtllm-gen FMHA library"),
        ({"attn_backend": "FLASHINFER"}, "the backend is not TRTLLM"),
        ({"support_fused_qkv": False}, "split Q/K/V"),
        ({"head_dim": 128}, "head_dim is not 64"),
    ],
)
def test_a_fold_refusal_checks_every_layer_and_changes_nothing(stubs, override, reason):
    model = _model(over={7: override})
    with pytest.raises(ValueError, match=f"layer 7: .*{reason}"):
        FOLD.install(model)
    for layer in model.layers:
        assert type(layer.self_attn) in (_Attention, _GroupedAttention)


def test_the_fold_refuses_an_attention_without_the_prep_class(stubs):
    model = _model()
    del model.layers[3].self_attn._preattn_prep
    with pytest.raises(ValueError, match="layer 3: its attention is not the preattn_prep class"):
        FOLD.install(model)
    assert type(model.layers[7].self_attn) is _GroupedAttention


def test_the_fold_refuses_when_the_preprocess_is_unreachable(stubs):
    stubs["reachable"] = "run_generation is not a function of flashinfer_trtllm_gen"
    model = _model()
    with pytest.raises(ValueError, match="cannot skip the built-in preprocess"):
        FOLD.install(model)
    assert type(model.layers[3].self_attn) is _GroupedAttention


def test_the_fold_reads_the_tep_modules_through_the_attention_seam():
    text = (_DEP_DIR / "prep_fold.py").read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.level:
            assert node.level == 1 and node.module is None, node.module
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [getattr(node, "module", None) or ""] + [a.name for a in node.names]
            assert not any("musespark_open" in name or "__tep" in name for name in names)
    for name in ("attention_forward", "attention", "kernels.multi_request_prep_append.attention"):
        assert f'tep("{name}")' in text and name in ATT.TEP_MODULES


def _install_prep_append(dispatch):
    """``modeling._install_prep_append``, executed from its file with ``dispatch`` as
    ``_dispatch``; ``from . import prep_fold`` is this test's ``FOLD``."""
    path = _DEP_DIR / "modeling.py"
    body = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_install_prep_append"
    ]
    scope = {
        "__name__": f"{_ALIAS}.modeling",
        "__package__": _ALIAS,
        "_dispatch": dispatch,
        "logger": types.SimpleNamespace(info=lambda message: None),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope["_install_prep_append"]


def _plan(*paths):
    plan = types.SimpleNamespace(rank0=True, reports={})
    plan.installed = lambda name, ok, why="": plan.reports.__setitem__(name, ok)
    plan.enabled = lambda name: name in paths
    return plan


def _agreed():
    agreed = []

    def agreed_install(mapping, install, refusals=(ValueError,)):
        agreed.append(refusals)
        return install()

    return types.SimpleNamespace(agreed_install=agreed_install, TAG="[dep]"), agreed


def test_the_modeling_install_agrees_the_fold_and_reports_it(stubs):
    dispatch, agreed = _agreed()
    plan = _plan("dep_prep_append")
    model = _model()
    _install_prep_append(dispatch)(model, None, plan, (10, 7))
    assert plan.reports == {"dep_prep_append": True} and agreed == [(ValueError,)]
    assert type(model.layers[3].self_attn).__mro__[1] is _Mixin
    assert type(model.layers[0].self_attn) is _Attention


def test_the_modeling_install_selects_the_sliding_library_then_folds_every_layer(
    stubs, monkeypatch
):
    order = []
    monkeypatch.setattr(
        FOLD, "select_sliding_fmha", lambda model, cc: order.append(("select", cc)) or 6
    )
    real_install = FOLD.install
    monkeypatch.setattr(
        FOLD,
        "install",
        lambda model, sliding=False: order.append(("fold", sliding))
        or real_install(model, sliding=sliding),
    )
    dispatch, agreed = _agreed()
    plan = _plan("dep_prep_append", "dep_prep_append_swa")
    model = _model()
    _install_prep_append(dispatch)(model, None, plan, (10, 7))
    assert order == [("select", (10, 7)), ("fold", True)] and len(agreed) == 2
    assert plan.reports == {"dep_prep_append": True, "dep_prep_append_swa": True}
    assert all(type(layer.self_attn).__mro__[1] is _Mixin for layer in model.layers)


def test_the_modeling_install_order_puts_the_fold_after_the_attention_levers():
    source = (_DEP_DIR / "modeling.py").read_text()
    adopt = source[source.index("def adopt(") : source.index("def _select_target")]
    assert adopt.index('plan.enabled("dep_decode_fmha")') < adopt.index(
        'plan.enabled("dep_prep_append")'
    )


# ---- host: the lever table ----------------------------------------------------------------------


def _dep_test_module():
    """``test_modeling_v2_dep.py``'s loaded target (its ``DISPATCH``, ``table`` and ``knobs``)."""
    name = "_musespark_open_dep_levers_for_prep_fold"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).parent / "test_modeling_v2_dep.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_the_prep_levers_build_on_their_paths_and_are_knob_only_bitwise():
    dep = _dep_test_module()
    dispatch = dep.DISPATCH
    assert dispatch.DEPENDS_ON["dep_prep_append"] == ("dep_preattn_prep", "dep_decode_fmha")
    for name in ("dep_prep_append", "dep_prep_append_swa"):
        assert name in dispatch.BITWISE_PATHS and name not in dispatch.ATTENTION_PATHS
        assert dispatch.KNOB_ONLY[name].startswith("bit-identical")
        assert name not in dep.table().paths()
    assert dep.TEP_LEVERS.knob_name("dep_prep_append") == "MUSESPARK_OPEN_LEVER_DEP_PREP_APPEND"
    fold = dict(dep_preattn_prep="on", dep_decode_fmha="on", dep_prep_append="on")
    assert set(dep.table(**fold).paths()) == set(fold)
    with pytest.raises(ValueError, match="builds on dep_decode_fmha"):
        dep.table(dep_preattn_prep="on", dep_prep_append="on")
    with pytest.raises(ValueError, match="builds on dep_preattn_prep"):
        dep.table(dep_decode_fmha="on", dep_prep_append="on")
    assert dispatch.DEPENDS_ON["dep_prep_append_swa"] == ("dep_prep_append",)
    assert "dep_prep_append_swa" in dispatch.BITWISE_PATHS
    assert dep.TEP_LEVERS.knob_name("dep_prep_append_swa") == (
        "MUSESPARK_OPEN_LEVER_DEP_PREP_APPEND_SWA"
    )
    assert set(dep.table(dep_prep_append_swa="on", **fold).paths()) == set(fold) | {
        "dep_prep_append_swa"
    }
    assert set(dep.table(dep_prep_append_swa="auto", **fold).paths()) == set(fold)
    with pytest.raises(ValueError, match="builds on dep_prep_append"):
        dep.table(dep_preattn_prep="on", dep_decode_fmha="on", dep_prep_append_swa="on")


def test_the_fold_knob_declares_no_parameter():
    dep = _dep_test_module()
    with pytest.raises(ValueError, match="declares no parameter"):
        dep.table(dep_preattn_prep="on", dep_decode_fmha="on", dep_prep_append__SWA="1")
    with pytest.raises(ValueError, match="expected one of"):
        dep.table(dep_preattn_prep="on", dep_decode_fmha="on", dep_prep_append="1")


# ---- device: the op at a DEP rank's heads against the real preprocess ---------------------------

H, G, D, PAGE, ROWS = 128, 16, 64, 32, 8
PREP_EPS = 1e-5
PREP_Q_SCALE = 43.7840518911 / 8.0
#: The FP8 cache's quant / dequant scales (``kv_scale_orig_quant``, ``kv_scale_quant_orig``).
SCALE_ORIG_QUANT, SCALE_QUANT_ORIG = 1.0 / 0.75, 0.75


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


needs_sm107 = pytest.mark.skipif(not _sm107(), reason="needs an sm_107 device")


def _projection(rows: int, seed: int) -> torch.Tensor:
    """A BF16 decode projection ``[rows, 2 (H + G) 64]`` with heads over six decades."""
    gen = torch.Generator().manual_seed(seed)
    width = 2 * (H + G) * D
    heads = torch.randn(rows, width // D, D, generator=gen)
    heads = heads * 10.0 ** torch.randint(-3, 3, (rows, width // D, 1), generator=gen).float()
    heads[0, 0] = 0.0
    heads[1, H + 1] = 3.0e38 / 64
    return heads.reshape(rows, width).to(torch.bfloat16).cuda()


def _paged_case(seqs: int, seed: int, min_len: int = ROWS + 1):
    """Lengths (the step's 8 rows included, at least ``min_len``), a pool of random bytes, and a
    page table with distinct K and V pages per sequence, as ``[1, seqs, 2, pages]`` block
    offsets."""
    gen = torch.Generator().manual_seed(seed)
    lengths = [
        max(min_len, min(20000, int(1500 * math.exp(0.8 * float(z)))))
        for z in torch.randn(seqs, generator=gen)
    ]
    pages_of = [-(-length // PAGE) for length in lengths]
    width = max(pages_of)
    total = 2 * sum(pages_of) + 5
    perm = torch.randperm(total, generator=gen).to(torch.int32)
    offsets = torch.zeros(1, seqs, 2, width, dtype=torch.int32)
    used = 0
    for b, count in enumerate(pages_of):
        for kv in range(2):
            offsets[0, b, kv, :count] = perm[used : used + count]
            used += count
    pool = torch.randint(0, 256, (total, G, PAGE, D), dtype=torch.uint8, generator=gen)
    return (
        torch.tensor(lengths, dtype=torch.int32).cuda(),
        pool.cuda().view(torch.float8_e4m3fn),
        offsets.cuda(),
    )


def _preprocess_args(fused, workspace, seq_lens, offsets, pool, scales, sms, window=None):
    """``thop.trtllm_gen_generation_preprocess``'s arguments in ``PREPROCESS_ARGS`` order, as
    ``run_generation`` passes them for a decode step with an FP8 cache whose RoPE ran in the
    prep: the full-attention layers' (``window`` None: the block table's width) or the
    sliding-window layers' (``window`` 2048)."""
    from tensorrt_llm.quantization.mode import QuantMode

    seqs = seq_lens.numel()
    window = offsets.shape[-1] * PAGE if window is None else window
    values = dict(
        qkv_input=fused,
        workspace=workspace,
        sequence_lengths=seq_lens,
        spec_decoding_generation_lengths=None,
        spec_decoding_position_offsets=None,
        kv_cache_block_offsets=offsets,
        host_kv_cache_pool_pointers=torch.tensor([[pool.data_ptr(), 0]], dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        kv_scale_orig_quant=scales[0],
        kv_scale_quant_orig=scales[1],
        attention_output_orig_quant=None,
        rotary_inv_freq=None,
        rotary_cos_sin=None,
        mrope_position_deltas=None,
        layer_idx=0,
        seq_offset=0,
        num_heads=H,
        num_kv_heads=G,
        head_size=D,
        tokens_per_block=PAGE,
        kv_cache_quant_mode=int(QuantMode(0).set_fp8_kv_cache()),
        max_attention_window_size=window,
        cyclic_attention_window_size=window,
        num_tokens=fused.shape[0],
        batch_beam=seqs,
        input_seq_length=ROWS,
        max_past_kv_length=int(seq_lens.max()),
        rotary_embedding_dim=0,
        rotary_embedding_base=10000.0,
        rotary_embedding_scale_type=0,
        rotary_embedding_scale=1.0,
        rotary_embedding_max_positions=0,
        position_embedding_type=0,
        bmm1_scale=0.125,
        bmm2_scale=1.0,
        fp8_context_fmha=True,
        predicted_tokens_per_seq=1,
        attention_chunk_size=0,
        multi_processor_count=sms,
        total_num_blocks=pool.shape[0],
        kv_factor=2,
        need_build_kv_cache_metadata=True,
        cross_attention=False,
    )
    preprocess_args = importlib.import_module(f"{_TEP_PKG}.attention_forward").PREPROCESS_ARGS
    assert set(values) == set(preprocess_args)
    return tuple(values[name] for name in preprocess_args)


def _view(workspace, layout, key, dtype, count):
    raw = workspace.view(torch.uint8).reshape(-1)
    offset = layout[f"{key}_offset"]
    return raw[offset : offset + count * torch.empty(0, dtype=dtype).element_size()].view(dtype)


def _rope_table(seed: int):
    """A contiguous fp32 ``[positions, 2, 32]`` cos/sin table and one position per row source
    (the prep kernels read any table; both arms read the same one)."""
    gen = torch.Generator().manual_seed(seed)
    table = torch.rand(4096, 2, D // 2, generator=gen) * 2 - 1
    return table.cuda().contiguous()


#: (packed rows, window, RoPE): the full-attention layers' calls on both kernels, and the
#: sliding-window layers' (RoPE in the prep, the 2048 window on the preprocess call).
_FOLD_CASES = [(None, None, False), (33, None, False), (33, 2048, True), (None, 2048, True)]


@needs_sm107
@pytest.mark.parametrize(
    "packed_min_rows, window, rope",
    _FOLD_CASES,
    ids=["grid", "packed", "packed-swa", "grid-swa"],
)
@pytest.mark.parametrize("seqs", [2, 17, 24, 26, 32])
def test_device_the_fold_is_the_dep_prep_then_the_builtin_preprocess(
    seqs, packed_min_rows, window, rope
):
    from tensorrt_llm.bindings.internal import thop

    dep_attention = importlib.import_module(f"{_DEP_PKG}.attention")
    mr_append = importlib.import_module(f"{_TEP_PKG}.kernels.multi_request_prep_append.attention")
    op = importlib.import_module(f"{_TEP_PKG}.ops.attention.multi_request_prep_append")
    prep_module = dep_attention.tep("ops.attention.preattn_prep")
    rows = seqs * ROWS
    qkv = _projection(rows, seed=seqs)
    seq_lens, pool, offsets = _paged_case(
        seqs, seed=10 + seqs, min_len=ROWS + 1 if window is None else window + 2 * ROWS
    )
    scales = (
        torch.tensor([SCALE_ORIG_QUANT], dtype=torch.float32, device="cuda"),
        torch.tensor([SCALE_QUANT_ORIG], dtype=torch.float32, device="cuda"),
    )
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    layout = mr_append.generation_layout(torch.bfloat16, seqs, rows, H, G, 0)
    cos_sin = _rope_table(seqs) if rope else None
    positions = (
        torch.randint(0, 4096, (rows,), generator=torch.Generator().manual_seed(seqs))
        .to(torch.int32)
        .cuda()
        if rope
        else None
    )
    if window is not None:
        # Every sequence's rows sit past the window.
        assert int(seq_lens.min()) >= window + 2 * ROWS

    # Built-in: the DEP decode prep, then the real generation preprocess.
    fused, gate = dep_attention.DecodePrep(prep_module)(
        qkv, cos_sin, positions, H, G, PREP_EPS, PREP_Q_SCALE, False
    )
    pool_builtin = pool.clone()
    ws_builtin = torch.zeros(layout["total_size"], dtype=torch.uint8, device="cuda")
    args = _preprocess_args(fused, ws_builtin, seq_lens, offsets, pool_builtin, scales, sms, window)
    real = thop.trtllm_gen_generation_preprocess(*args)
    torch.cuda.synchronize()

    # Folded: the op on the raw projection, into the same views of another workspace.
    pool_folded = pool.clone()
    ws_folded = torch.zeros_like(ws_builtin)
    kv_pool, block_tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
        torch.tensor([[pool_folded.data_ptr(), 0]], dtype=torch.int64),
        torch.tensor([[0, 0]], dtype=torch.int32),
        offsets, 0, G, PAGE, D, 2, pool.shape[0], args[20], 0, seqs, torch.bfloat16,
    )  # fmt: skip
    assert kv_pool.data_ptr() == pool_folded.data_ptr()

    def fold():
        return op.multi_request_prep_append(
            qkv, cos_sin, positions, H, G, PREP_EPS, PREP_Q_SCALE, False, seqs, kv_pool,
            block_tables,
            seq_lens, scales[0], scales[1],
            _view(ws_folded, layout, "q_buf", torch.bfloat16, layout["q_buf_size"] // 2),
            _view(ws_folded, layout, "bmm1_scale", torch.float32, 2),
            _view(ws_folded, layout, "bmm2_scale", torch.float32, 1),
            _view(ws_folded, layout, "cu_seqlens", torch.int32, seqs + 1),
            0.125, 1.0, False, packed_min_rows=packed_min_rows,
        )  # fmt: skip

    got_fused, got_gate = fold()
    torch.cuda.synchronize()
    assert torch.equal(got_fused.view(torch.int16), fused.view(torch.int16))
    assert torch.equal(got_gate.view(torch.int16), gate.view(torch.int16))
    assert torch.equal(pool_folded.view(torch.uint8), pool_builtin.view(torch.uint8))
    assert not torch.equal(pool_folded.view(torch.uint8), pool.view(torch.uint8))
    for key, dtype, count in (
        ("q_buf", torch.uint8, rows * H * D),
        ("bmm1_scale", torch.float32, 2),
        ("bmm2_scale", torch.float32, 1),
        ("cu_seqlens", torch.int32, seqs + 1),
    ):
        folded = _view(ws_folded, layout, key, dtype, count)
        builtin = _view(ws_builtin, layout, key, dtype, count)
        assert torch.equal(folded.view(torch.uint8), builtin.view(torch.uint8)), key

    # The same bytes from a captured graph's replay, into reset buffers.
    pool_folded.copy_(pool)
    ws_folded.zero_()
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph):
            fold()
    torch.cuda.current_stream().wait_stream(side)
    pool_folded.copy_(pool)
    ws_folded.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(pool_folded.view(torch.uint8), pool_builtin.view(torch.uint8))
    q_bytes = rows * H * D
    assert torch.equal(
        _view(ws_folded, layout, "q_buf", torch.uint8, q_bytes),
        _view(ws_builtin, layout, "q_buf", torch.uint8, q_bytes),
    )

    # The TEP stand-in takes this very preprocess call and returns views of the same buffers.
    folded_pre = mr_append.MultiRequestFoldedPreprocess(
        qkv_out=fused,
        rows=rows,
        num_seqs=seqs,
        rows_per_seq=ROWS,
        num_heads=H,
        num_kv_heads=G,
        workspace_ptr=ws_builtin.data_ptr(),
        layout=layout,
        seq_lens_ptr=seq_lens.data_ptr(),
        block_offsets_ptr=offsets.data_ptr(),
        pool_pointers=args[6],
        pool_mapping=args[7],
        orig_quant_ptr=scales[0].data_ptr(),
        quant_orig_ptr=scales[1].data_ptr(),
        layer_idx=0,
        tokens_per_block=PAGE,
        total_num_blocks=pool.shape[0],
        quant_mode=args[20],
        bmm1_host=0.125,
    )
    assert folded_pre.mismatch(args, {}) is None
    views = folded_pre.outputs(args)
    for index in (0, 1, 4, 5, 7):
        assert views[index].data_ptr() == real[index].data_ptr(), index
    assert torch.equal(views[2], real[2])
    assert views[8:] == tuple(real[8:])


# ---- device: the sliding-window layers' FMHA library (dep_prep_append_swa) ----------------------


#: A long generation-server ``max_seq_len``: a captured decode graph holds a dummy request this
#: long (the runner's longest dummy request), so the host-side maximum KV length the decode FMHA
#: picks its KV split from is this, whatever the replayed sequences' lengths.
LONG_MAX_SEQ_LEN = 997_696

#: The sliding window of the sliding-window layers.
WINDOW = 2048


def _sliding_lengths(seqs: int, regime: str):
    """Cached tokens per sequence: every sequence past the window (``window``), or the same with
    the last sequence at ``LONG_MAX_SEQ_LEN`` (``long``)."""
    gen = torch.Generator().manual_seed(seqs)
    cached = [int(x) for x in torch.randint(WINDOW + 52, 9000, (seqs,), generator=gen)]
    if regime == "long":
        cached[-1] = LONG_MAX_SEQ_LEN - ROWS
    return cached


def _kv_cache_manager(seqs: int, totals, num_layers: int = 1):
    """A real FP8 KV cache manager over ``seqs`` dummy generation requests of ``totals`` tokens."""
    import tensorrt_llm
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    pages = sum(-(-total // PAGE) for total in totals)
    mgr = KVCacheManager(
        KvCacheConfig(max_tokens=(pages + seqs) * PAGE),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=num_layers,
        num_kv_heads=G,
        head_dim=D,
        tokens_per_block=PAGE,
        max_seq_len=-(-max(totals) // PAGE) * PAGE,
        max_batch_size=seqs,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.float8_e4m3fn),
    )
    mgr.add_dummy_requests(list(range(seqs)), totals)
    return mgr


def _fill_cache(mgr, layers, seed: int) -> None:
    """Random FP8 K/V in every page of ``layers``."""
    dgen = torch.Generator(device="cuda").manual_seed(seed)
    for layer in layers:
        buf = mgr.get_buffers(layer, kv_layout="HND")
        for start in range(0, buf.shape[0], 4096):
            part = buf[start : start + 4096]
            part.copy_((torch.randn(part.shape, generator=dgen, device="cuda") * 2).to(buf.dtype))


def _decode_metadata(mgr, cached, totals, **over):
    """TRTLLM-backend metadata of one decode step: every sequence ``ROWS`` query rows."""
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.metadata import KVCacheParams

    seqs = len(cached)
    md = get_attention_backend("TRTLLM").Metadata(
        num_contexts=0,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached),
        seq_lens=torch.tensor([ROWS] * seqs, dtype=torch.int),
        max_num_requests=seqs,
        max_num_tokens=max(8192, seqs * ROWS),
        kv_cache_manager=mgr,
        request_ids=list(range(seqs)),
        prompt_lens=totals,
        kv_layout="HND",
        **over,
    )
    md.prepare()
    return md


def _sliding_attention_output(seqs: int, trtllm_gen: bool, regime: str = "window"):
    """One sliding-window layer's decode attention on the TRTLLM backend (real KV cache
    manager, FP8 KV, 128 / 16 heads, window 2048, ``seqs`` sequences of 8 rows past the
    window; ``_sliding_lengths`` for ``regime``), on the built-in library selection or with the
    TEP ``DecodeTrtllmGenFmha`` in front; returns the output and the cache."""
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        PredefinedAttentionMask,
    )
    from tensorrt_llm._torch.attention.backends.utils import create_attention
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    tep_attention = importlib.import_module(f"{_TEP_PKG}.attention")
    cached = _sliding_lengths(seqs, regime)
    totals = [c + ROWS for c in cached]
    mgr = _kv_cache_manager(seqs, totals)
    try:
        _fill_cache(mgr, [0], seed=5 + seqs)
        buf = mgr.get_buffers(0, kv_layout="HND")
        dgen = torch.Generator(device="cuda").manual_seed(7 + seqs)
        qkv = torch.randn(seqs * ROWS, (H + 2 * G) * D, generator=dgen, device="cuda")
        attn = create_attention(
            "TRTLLM",
            layer_idx=0,
            num_heads=H,
            head_dim=D,
            num_kv_heads=G,
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        )
        if trtllm_gen:
            attn._fmha_manager.fmha_libs.insert(0, tep_attention.DecodeTrtllmGenFmha(attn))
        md = _decode_metadata(mgr, cached, totals)
        fwd = AttentionForwardArgs(
            attention_mask=PredefinedAttentionMask.CAUSAL, attention_window_size=WINDOW
        )
        out = attn.forward(qkv.to(torch.bfloat16), None, None, md, forward_args=fwd)
        out = out[0] if isinstance(out, tuple) else out
        torch.cuda.synchronize()
        return out.clone(), buf.clone()
    finally:
        mgr.shutdown()


@needs_sm107
@pytest.mark.parametrize("regime", ["window", "long"])
@pytest.mark.parametrize("seqs", [1, 2, 4, 8, 16, 24, 26, 32])
def test_device_the_sliding_window_fmha_is_the_same_bits_under_trtllm_gen(seqs, regime):
    builtin, cache_builtin = _sliding_attention_output(seqs, trtllm_gen=False, regime=regime)
    swapped, cache_swapped = _sliding_attention_output(seqs, trtllm_gen=True, regime=regime)
    assert torch.equal(builtin.view(torch.int16), swapped.view(torch.int16))
    assert torch.equal(cache_builtin.view(torch.uint8), cache_swapped.view(torch.uint8))


# ---- device: the composed path, knob off against knob on -----------------------------------------

#: A truncated checkpoint layout (4 layers: 0-2 sliding-window with RoPE, 3 full attention
#: without), of which one layer of each kind is built: layer 2 (sliding) and layer 3 (full).
COMPOSED_LAYERS = (2, 3)
#: The hidden width of the composed layers' projections (any width: the fold starts at the
#: projection's output).
COMPOSED_HIDDEN = 1024


def _dep_attention_model(fold):
    """Built-in ``MuseSparkOpenAttention`` layers 2 (sliding) and 3 (full) at a DEP rank's heads
    on the TRTLLM backend with an FP8 KV cache, installed as a DEP16 GEN rank installs them
    (``modeling.MuseSparkOpenDepModelingV2.adopt``): ``dep_preattn_prep``, ``dep_decode_fmha``,
    ``dep_full_attention_mr``; with ``fold`` also ``dep_prep_append_swa``'s library step and
    ``dep_prep_append`` over both layers; with ``fold == "front_prep"`` also ``dep_mk_front_prep``
    (``mk/front/prep_fuse.py``: the projection and the folded prep as one kernel). The weights are
    the same for every ``fold``.

    Returns the model (``layers[i].self_attn``) and the ``DecodePrep`` a decode step hands on.
    """
    from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    att = importlib.import_module(f"{_DEP_PKG}.attention")
    prep_fold = importlib.import_module(f"{_DEP_PKG}.prep_fold")
    config = MuseSparkOpenConfig(
        num_hidden_layers=4,
        hidden_size=COMPOSED_HIDDEN,
        moe={
            "topk": 8,
            "num_experts": 256,
            "override_routed_hidden_dim": 4096,
            "compression_factor": 2,
            "router_score_division_eps": 1e-15,
        },
        metap={"base_width": 256.0, "m_emb": 1.0},
    )
    config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        attn_backend="TRTLLM",
    )
    layers = []
    for layer_idx in COMPOSED_LAYERS:
        attention = MuseSparkOpenAttention(model_config, layer_idx).cuda()
        if getattr(attention, "rotary_emb", None) is not None:
            # A plain attribute, not a buffer: ``cuda()`` does not move it.
            attention.rotary_emb.rotary_cos_sin = attention.rotary_emb.rotary_cos_sin.cuda()
        gen = torch.Generator(device="cuda").manual_seed(100 + layer_idx)
        with torch.no_grad():
            for param in attention.parameters():
                if param.is_floating_point():
                    scale = param.shape[-1] ** -0.5 if param.dim() > 1 else 1.0
                    param.copy_(torch.randn(param.shape, generator=gen, device="cuda") * scale)
        layers.append(types.SimpleNamespace(self_attn=attention))
    model = types.SimpleNamespace(layers=layers)
    op = att.install_preattn_prep(model)
    assert att.install_decode_fmha(model, (10, 7)) == 1
    assert att.install_full_attention_mr(model) == 1
    if fold:
        assert prep_fold.select_sliding_fmha(model, (10, 7)) == 1
        assert prep_fold.install(model, sliding=True) == len(COMPOSED_LAYERS)
    if fold == "front_prep":
        prep_fuse = importlib.import_module(f"{_DEP_PKG}.mk.front.prep_fuse")
        assert prep_fuse.install(model) == {"layers": len(COMPOSED_LAYERS)}
    return model, op


def _composed_step(model, op, md, hidden, positions):
    """One decode step through both layers (the layer calls a DEP ``DecodeTarget`` makes)."""
    return [
        layer.self_attn.forward(positions, hidden, md, preattn_prep=op) for layer in model.layers
    ]


def _census_outcomes(model) -> dict:
    """What the full layer's MR census and (knob on) the fold census recorded in the last forward."""
    full = model.layers[1].self_attn
    fold = getattr(full, "_mr_append_census", None)
    return {
        "mr": dict(full._dep_mr_census.outcomes),
        "fold": None if fold is None else dict(fold.outcomes),
    }


def _composed_runs(model, op, mgr, cached, totals, pristine, hidden, positions):
    """The step eagerly (after one eager step that sizes the attention workspace) and from a
    replayed CUDA graph (cuda-graph metadata, warmed up outside the capture), each from the
    ``pristine`` cache; returns the outputs, caches and census outcomes of each."""
    runs = {}

    def caches():
        return [mgr.get_buffers(i, kv_layout="HND").clone() for i in COMPOSED_LAYERS]

    def restore():
        for i, saved in zip(COMPOSED_LAYERS, pristine):
            mgr.get_buffers(i, kv_layout="HND").copy_(saved)

    md = _decode_metadata(mgr, cached, totals)
    restore()
    _composed_step(model, op, md, hidden, positions)
    restore()
    outs = [out.clone() for out in _composed_step(model, op, md, hidden, positions)]
    torch.cuda.synchronize()
    runs["eager"] = (outs, caches(), _census_outcomes(model))

    restore()
    graph_md = _decode_metadata(mgr, cached, totals).create_cuda_graph_metadata(len(cached))
    graph_md.seq_lens = torch.tensor([ROWS] * len(cached), dtype=torch.int)
    graph_md.num_contexts = 0
    graph_md.prepare()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            _composed_step(model, op, graph_md, hidden, positions)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _composed_step(model, op, graph_md, hidden, positions)
    outcomes = _census_outcomes(model)
    restore()
    graph.replay()
    torch.cuda.synchronize()
    runs["graph"] = ([out.clone() for out in captured], caches(), outcomes)
    return runs


@needs_sm107
@pytest.mark.parametrize("seqs", [2, 17, 26])
def test_device_the_composed_fold_is_bitwise_the_knob_off_step(seqs):
    """Knob off (``dep_preattn_prep`` + ``dep_decode_fmha`` + ``dep_full_attention_mr``) against
    knob on (+ ``dep_prep_append_swa`` + ``dep_prep_append``): one sliding-window and one
    full-attention layer's ``forward`` (projection, the re-classed prep, ``eliding``, the grouped
    intercept on the full layer, the output norm and gate, the output projection) gives the
    same output bits and the same cache bytes, eagerly and under CUDA-graph replay, and the
    knob-on step folds both layers while the full layer stays on ``multi_request_split_kv``. The
    same with ``dep_mk_front_prep`` on top, which fuses both layers' projection and prep at the
    rows it takes (136 and 208 here; 16 rows run the unfused projection)."""
    att = importlib.import_module(f"{_DEP_PKG}.attention")
    mr_append = importlib.import_module(f"{_TEP_PKG}.kernels.multi_request_prep_append.attention")
    cached = _sliding_lengths(seqs, "window")
    totals = [c + ROWS for c in cached]
    mgr = _kv_cache_manager(seqs, totals, num_layers=4)
    try:
        _fill_cache(mgr, COMPOSED_LAYERS, seed=31 + seqs)
        pristine = [mgr.get_buffers(i, kv_layout="HND").clone() for i in COMPOSED_LAYERS]
        gen = torch.Generator(device="cuda").manual_seed(41 + seqs)
        hidden = torch.randn(seqs * ROWS, COMPOSED_HIDDEN, generator=gen, device="cuda").to(
            torch.bfloat16
        )
        positions = (
            (
                torch.tensor(cached, dtype=torch.int32)[:, None]
                + torch.arange(ROWS, dtype=torch.int32)
            )
            .reshape(1, -1)
            .cuda()
        )
        results, reports = {}, {}
        for fold in (False, True, "front_prep"):
            model, op = _dep_attention_model(fold)
            results[fold] = _composed_runs(
                model, op, mgr, cached, totals, pristine, hidden, positions
            )
            full = model.layers[1].self_attn
            if fold == "front_prep":
                # Ten layer calls: the eager step that sizes the attention workspace (the fold
                # declines it, so the projection is materialized), the eager step, two warm-ups and
                # the capture; each over both layers.
                stats = dict(model._dep_front_prep_stats)
                taken = (
                    seqs * ROWS >= importlib.import_module(f"{_DEP_PKG}.mk.front.prep_fuse").ROWS[0]
                )
                n = len(COMPOSED_LAYERS)
                assert stats.get("fused", 0) == (4 * n if taken else 0), stats
                assert stats.get("materialized", 0) == (n if taken else 0), stats
                reasons = {k for k in stats if k.startswith("materialized: ")}
                assert reasons == (
                    {"materialized: a workspace the attention grows first"} if taken else set()
                ), stats
            reports[fold] = (
                full._dep_mr_census.reports[-1][1:4],
                full._mr_append_census.reports[-1][1:5] if fold else None,
            )
        base = results[False]["eager"]
        assert not torch.equal(base[1][0].view(torch.uint8), pristine[0].view(torch.uint8))
        for fold in (False, True, "front_prep"):
            for mode in ("eager", "graph"):
                outs, caches, _ = results[fold][mode]
                for got, want in zip(outs, base[0]):
                    assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (fold, mode)
                for got, want in zip(caches, base[1]):
                    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), (fold, mode)
        folded = {i: (mr_append.FOLDED, "") for i in COMPOSED_LAYERS}
        for fold in (False, True, "front_prep"):
            for mode in ("eager", "graph"):
                outcomes = results[fold][mode][2]
                assert outcomes["mr"] == {COMPOSED_LAYERS[1]: (att.SERVED, "")}, (fold, mode)
                assert outcomes["fold"] == (folded if fold else None), (fold, mode)
        assert reports[False] == ((1, 1, "info"), None)
        assert reports[True] == ((1, 1, "info"), (seqs, 2, 2, "info"))
        assert reports["front_prep"] == reports[True]
    finally:
        mgr.shutdown()


@needs_sm107
@pytest.mark.parametrize(
    "form", [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)], ids=lambda f: f"x2f{f[0]}-stg{f[1]}"
)
@pytest.mark.parametrize("permuted", [False, True])
def test_device_the_fused_prep_is_the_projection_then_the_op_at_the_model_shape(permuted, form):
    """``dep_mk_front_prep``'s kernel at the model's projection ``[18432 <- 8192]``: at every row count
    it takes, RoPE on and off, a normal and a heavy-tailed input, its bytes are ``F.linear`` -> the TEP
    ``multi_request_prep_append`` (packed, as installed): fused operand, gate, E4M3 query, the whole pool,
    the scale words and the cumulative query lengths. ``form``: the epilogue's (instruction, store) forms
    (``GemmCore`` ``x2`` / ``stg``; ``dep_mk_front_prep_x2`` installs one of them)."""
    prep_fuse = importlib.import_module(f"{_DEP_PKG}.mk.front.prep_fuse")
    fused = prep_fuse.FusedPrep(permuted, *form)
    gen = torch.Generator(device="cuda").manual_seed(7)
    w = (torch.randn(prep_fuse.N, 8192, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    assert prep_fuse.prove(fused, w, lambda x: torch.nn.functional.linear(x, w)) == []
