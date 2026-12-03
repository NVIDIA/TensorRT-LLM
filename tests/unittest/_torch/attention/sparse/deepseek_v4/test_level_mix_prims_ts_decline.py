# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: what PrimTS does with a generation step of a compressing layer it cannot serve.

PrimTS declines a step for ordinary reasons (a custom mask, beam search, Helix, an unfused quantized output, a
query that is not fused, ...). On main the FMHA manager then asks the next library (TRTLLM-Gen). With a low GPU
level the same must happen whenever the compressed rows of both levels were gathered into the level-mix scratch
(``Dsv4LevelMixBatch.gather_rows``), which any library reads through the indices and the base pointer it is
given: that is the default connection (convert), and the direct read whose rows went through the scratch (the
reader was attached with ``TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS=0``, or the two pools share no row lattice). Only
when the rows were left to the PrimTS kernel (the direct read with both pools on one row lattice:
``two_level_sources`` is not None) no other library could read them, and the decline is an error.

What the library asks, and NEVER the process: the metadata's own read state (``level_mix.mode``: the reader's
decision when it was attached); for a metadata WITHOUT such a state (a manager with one GPU level) what the
executor of the layer's model announced on the layer (``level_mix_read.announce_level_mix_read``). A layer whose
executor configured nothing carries no announcement and gets main's answer, whatever another executor of the
same process exported into the process-wide variables.

No GPU is used: the request is one PrimTS never serves (``k`` is given: "MLA generation takes a fused query
only"), and the layer's two-level sources are the real method (a metadata without a low GPU level, the convert
read, the direct read through the scratch) or a stand-in (the in-place read, which needs the real pools).
"""

import os
import sys
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla as library
from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs, AttentionInputType
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read

SWITCH = "TRTLLM_KV_LEVEL_MIX"
READ = "TRTLLM_KV_LEVEL_MIX_READ"
RECORDS = "TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS"
ORDINARY = "MLA generation takes a fused query only."

GENERATION = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
CONTEXT = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)


class _Log:
    """Stands in for the module's logger: keeps what ``info_once`` logged, once per key."""

    def __init__(self):
        self.lines = {}

    def info_once(self, message, key):
        self.lines.setdefault(key, message)

    def debug(self, *message):
        pass


@pytest.fixture
def log(monkeypatch):
    for name in (SWITCH, READ, RECORDS):
        monkeypatch.delenv(name, raising=False)
    recorder = _Log()
    monkeypatch.setattr(library, "logger", recorder)
    return recorder


@pytest.fixture
def asked(monkeypatch):
    """Every read of a ``TRTLLM_KV_LEVEL_MIX*`` variable (``os.environ[...]``, ``.get``, ``in``, ``os.getenv``)
    that code of the PACKAGE makes from here on, with the function that asked: nothing of PrimTS's decision may
    ask the process. (What the test itself reads, and ``monkeypatch`` when it sets a variable, is not counted.)"""
    reads = []
    original = os._Environ.__getitem__

    def getitem(environ, key):
        if isinstance(key, str) and key.startswith("TRTLLM_KV_LEVEL_MIX"):
            frame = sys._getframe(1)
            # os and _collections_abc are frozen modules in Python 3.12 ("<frozen os>").
            while frame is not None and (
                frame.f_code.co_filename.endswith(("os.py", "_collections_abc.py"))
                or frame.f_code.co_filename.startswith("<frozen")
            ):
                frame = frame.f_back
            if frame is not None and f"{os.sep}tensorrt_llm{os.sep}" in frame.f_code.co_filename:
                reads.append((key, f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_code.co_name}"))
        return original(environ, key)

    monkeypatch.setattr(os._Environ, "__getitem__", getitem)
    return reads


def test_the_recorder_sees_what_the_package_asks(asked, monkeypatch):
    """The instrument itself: a read by the package is recorded with the function that asked; the test's own
    reads and ``monkeypatch`` are not."""
    monkeypatch.setenv(READ, "direct")
    assert os.environ.get(READ) == "direct" and READ in os.environ and asked == []
    assert level_mix_read.level_mix_read_mode() == "direct"
    assert asked == [(READ, "level_mix_read.py:level_mix_read_mode")]


def _layer(ratio, announced=None):
    """The attention backend of one layer; ``announced``: what the executor of its model left on it."""
    attn = SimpleNamespace(compress_ratio=ratio)
    if announced is not None:
        setattr(attn, level_mix_read.ANNOUNCED_ATTRIBUTE, announced)
    return attn


def _supported(ratio, metadata, forward_args=GENERATION, sources="real", announced=None):
    """``PrimsTSSparseMlaFmha._is_supported`` for a request PrimTS declines for an ordinary reason."""
    fmha = SimpleNamespace(attn=_layer(ratio, announced))
    fmha._unsupported_reason = lambda *args: library.PrimsTSSparseMlaFmha._unsupported_reason(fmha, *args)
    if sources == "real":
        fmha.two_level_sources = lambda metadata: library.PrimsTSSparseMlaFmha.two_level_sources(fmha, metadata)
    else:
        fmha.two_level_sources = lambda metadata: sources
    reason = fmha._unsupported_reason(None, object(), None, metadata, forward_args)
    assert reason is not None
    return library.PrimsTSSparseMlaFmha._is_supported(fmha, None, object(), None, metadata, forward_args), reason


def _two_levels(mode):
    """A metadata whose manager has a low GPU level, read the given way."""
    return SimpleNamespace(level_mix=SimpleNamespace(mode=mode))


ONE_LEVEL = SimpleNamespace(level_mix=None)  # the KV estimation build, a draft manager, a switch-off run


@pytest.mark.parametrize("setting", [None, "0", "off", "cold_page_host", "first_last_n:256:256"])
@pytest.mark.parametrize("read", [None, "convert", "direct", "ask-the-layer"])
def test_a_layer_without_an_announcement_declines_as_on_main(log, asked, monkeypatch, setting, read):
    """A layer whose executor configured nothing: main's decline, whatever the process-wide variables say (a
    configured executor of the same process may have exported a low GPU level and any connection; the read
    variable may even hold a value that raises when it is asked)."""
    if setting is not None:
        monkeypatch.setenv(SWITCH, setting)
    if read is not None:
        monkeypatch.setenv(READ, read)
    for ratio in (1, 4, 128):
        assert _supported(ratio, ONE_LEVEL) == (False, ORDINARY)
        assert library._level_mix_read_mode(ONE_LEVEL, _layer(ratio)) is None
    assert library._level_mix_read_mode(ONE_LEVEL) is None
    assert log.lines == {}  # nothing about level-mix is logged
    assert asked == []  # and nothing asked the process


def test_convert_read_declines_and_says_so_once_per_ratio(log, asked, monkeypatch):
    """The default connection: of a metadata that reads two GPU levels (its reader's decision), and of a
    one-level metadata on a layer whose executor announced it (the KV estimation build of that executor)."""
    monkeypatch.setenv(READ, "direct")  # the process says something else: nobody asks it
    for metadata, announced in ((ONE_LEVEL, "convert"), (_two_levels("convert"), None)):
        for ratio in (4, 128):
            supported, reason = _supported(ratio, metadata, announced=announced)
            assert supported is False and "level-mix (convert)" in reason
        # A layer without compression has no rows in two levels: PrimTS's own answer.
        assert _supported(1, metadata, announced=announced) == (False, ORDINARY)
        # Prefill is never PrimTS's.
        assert _supported(4, metadata, CONTEXT, announced=announced)[0] is False
    assert sorted(log.lines) == [
        "prims_ts_sparse_mla_level_mix_convert:128",
        "prims_ts_sparse_mla_level_mix_convert:4",
    ]
    assert all("the convert read" in line and "level-mix scratch" in line for line in log.lines.values())
    assert asked == []


def test_direct_read_through_the_scratch_declines_because_the_rows_are_in_the_scratch(log, asked, monkeypatch):
    """The direct read whose rows went through the scratch (no two-level sources: the stand-in state has no
    reader that asked for the records): an ordinary decline is main's decline (before, it was a RuntimeError:
    verify-direct-read.md problem 3)."""
    monkeypatch.setenv(SWITCH, "off")  # the process says something else: nobody asks it
    for metadata, announced in ((ONE_LEVEL, "direct"), (_two_levels("direct"), None)):
        for ratio in (4, 128):
            assert _supported(ratio, metadata, announced=announced) == (False, ORDINARY)
        assert _supported(1, metadata, announced=announced) == (False, ORDINARY)
        assert _supported(4, metadata, CONTEXT, announced=announced)[0] is False
    # Which read generation of each ratio took is in the log, once per ratio.
    assert sorted(log.lines) == [
        "prims_ts_sparse_mla_level_mix_decline:128",
        "prims_ts_sparse_mla_level_mix_decline:4",
    ]
    for ratio in (4, 128):
        line = log.lines[f"prims_ts_sparse_mla_level_mix_decline:{ratio}"]
        assert f"ratio {ratio}" in line and ORDINARY in line and "level-mix scratch" in line
    assert asked == []


def test_records_read_without_a_common_lattice_declines(log, asked):
    """The direct read with the records, but the layer has no two-level sources (the sliding-window pool and
    the compressed pool do not share a row lattice): the rows went through the scratch, so decline."""
    assert _supported(4, _two_levels("direct"), sources=None) == (False, ORDINARY)
    # The real method: no two-level state, no sources; the executor announced the direct read on the layer.
    assert _supported(128, ONE_LEVEL, announced="direct") == (False, ORDINARY)
    assert asked == []


def test_rows_left_to_the_kernel_make_a_decline_an_error(log, asked, monkeypatch):
    """The in-place read (two-level sources exist): ``sparse_attn_predict`` gathered nothing for this layer, so
    no other library can read the step."""
    sources = object()  # what two_level_sources returns when PrimTS reads both levels where they lie
    for ratio in (4, 128):
        with pytest.raises(RuntimeError, match="left the compressed rows of both GPU cache levels to its kernel"):
            _supported(ratio, _two_levels("direct"), sources=sources)
    # Not for a layer without compression, not for prefill, and not for a metadata without a two-level state
    # (the real method: it has no sources).
    assert _supported(1, _two_levels("direct"), sources=sources) == (False, ORDINARY)
    assert _supported(4, _two_levels("direct"), CONTEXT, sources=sources)[0] is False
    assert _supported(4, ONE_LEVEL) == (False, ORDINARY)
    assert log.lines == {}
    # The error asks the metadata, not the process: whatever the switch says (a second executor of the process
    # removed it, or exported its own), rows left to the kernel make a decline an error
    # (verify-fix-read-path.md problem 2).
    for switch in (None, "0", "first_last_n:256:256"):
        if switch is None:
            monkeypatch.delenv(SWITCH, raising=False)
        else:
            monkeypatch.setenv(SWITCH, switch)
        with pytest.raises(RuntimeError, match="left the compressed rows of both GPU cache levels to its kernel"):
            _supported(4, _two_levels("direct"), sources=sources)
    assert asked == []


def test_a_two_level_metadata_is_answered_by_its_own_state_not_by_the_process(log, asked, monkeypatch):
    """The connection of a metadata that reads two GPU levels is its reader's (``level_mix.mode``), whatever
    the process-wide variables say and whatever was announced on the layer: convert declines, direct does not."""
    for switch in (None, "0", "first_last_n:256:256"):
        for read in (None, "convert", "direct", "ask-the-reader"):
            for name, value in ((SWITCH, switch), (READ, read)):
                if value is None:
                    monkeypatch.delenv(name, raising=False)
                else:
                    monkeypatch.setenv(name, value)
            for announced in (None, "convert", "direct"):
                supported, reason = _supported(4, _two_levels("convert"), announced=announced)
                assert supported is False and "level-mix (convert)" in reason, (switch, read, announced)
                assert _supported(4, _two_levels("direct"), announced=announced) == (False, ORDINARY)
                layer = _layer(4, announced)
                assert library._level_mix_read_mode(_two_levels("convert"), layer) == "convert"
                assert library._level_mix_read_mode(_two_levels("direct"), layer) == "direct"
    assert asked == []


def test_a_one_level_metadata_is_answered_by_the_layer_not_by_the_process(log, asked, monkeypatch):
    """The scenario of verify-one-reader.md problem 2 (its ``test_p1``): the process says "a low GPU level,
    read ``direct``" (then a read variable that raises when asked), and a metadata of a manager with one GPU
    level is answered by its LAYER alone: what the executor of the layer's model announced there, None when
    it announced nothing. Before, the answer came from the two process variables."""
    monkeypatch.setenv(SWITCH, "first_last_n:64:64")
    for read in ("direct", "convert", "garbage"):
        monkeypatch.setenv(READ, read)
        assert library._level_mix_read_mode(ONE_LEVEL, _layer(4)) is None
        assert library._level_mix_read_mode(ONE_LEVEL, _layer(4, "convert")) == "convert"
        assert library._level_mix_read_mode(ONE_LEVEL, _layer(4, "direct")) == "direct"
        # An attribute that is not a connection (a mock's) is not an announcement.
        assert library._level_mix_read_mode(ONE_LEVEL, _layer(4, object())) is None
    monkeypatch.delenv(SWITCH)
    assert library._level_mix_read_mode(ONE_LEVEL, _layer(4, "convert")) == "convert"
    assert asked == []


def test_the_decision_is_the_one_sparse_attn_predict_takes(monkeypatch):
    """``prims_ts_reads_level_mix_in_place`` (rows are deferred to the kernel) and the error above ask the same
    question of the layer's library: its two-level sources."""
    answers = {}
    monkeypatch.setattr(
        library.PrimsTSSparseMlaFmha, "two_level_sources", lambda self, metadata: answers["sources"]
    )
    fmha = object.__new__(library.PrimsTSSparseMlaFmha)
    attn = SimpleNamespace(compress_ratio=4, _fmha_manager=SimpleNamespace(fmha_libs=[fmha]))
    metadata = _two_levels("direct")
    answers["sources"] = None
    assert library.prims_ts_reads_level_mix_in_place(attn, metadata) is False
    answers["sources"] = object()
    assert library.prims_ts_reads_level_mix_in_place(attn, metadata) is True
    assert library.prims_ts_reads_level_mix_in_place(attn, ONE_LEVEL) is False
