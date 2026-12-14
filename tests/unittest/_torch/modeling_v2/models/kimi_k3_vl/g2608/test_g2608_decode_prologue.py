# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the model engine's call into the Kimi K3 Helix16 generation target's decode prologue.

``PyTorchModelEngine.__init__`` reads the target's prologue once, and only with
``TRTLLM_K3_ULL_GEN=1``; ``PyTorchModelEngine._preprocess_inputs`` then runs it first. When it
writes the step's head it returns True and the engine skips its own statements; when it returns
False the engine runs them. With the switch off the engine touches no hook object and runs its own
statements only.

The CPU checks run ``_preprocess_inputs`` on an engine built without its constructor, as this
tree's other engine tests do. On a GPU, the prologue and the engine's own statements write the
same buffers bit for bit.
"""

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.attention_backend.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608 import hooks
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608.runtime import DecoderInputPreparer
from tensorrt_llm._torch.pyexecutor import model_engine as model_engine_module
from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine

SWITCH = hooks.ULL_GEN_ENV
DRAFT_LEN = 7
TOKENS_PER_SEQ = DRAFT_LEN + 1
# The previous step's offsets the overlap scheduler leaves for the step (CPU checks).
_POS_OFFSETS = -(torch.arange(64, dtype=torch.int32) % 5)
_KV_OFFSETS = -(torch.arange(16, dtype=torch.int32) + 1)


# ---------------------------------------------------------------------------- the step


class _Metadata:
    """The members of the attention metadata the engine's statements use, recording its calls."""

    def __init__(self, record, num_seqs):
        n = num_seqs * TOKENS_PER_SEQ
        self.record = record
        self.kv_cache_manager = object()
        self.num_seqs = num_seqs
        self.num_contexts = 0
        self.num_generations = num_seqs
        self.num_ctx_tokens = 0
        self.num_chunked_ctx_requests = 0
        self.kv_lens_cuda = torch.tensor(
            [1000 + 37 * i for i in range(num_seqs + 2)], dtype=torch.int32
        )
        self.helix_position_offsets = torch.arange(n + 4, dtype=torch.int32) + 500
        self._helix_spec_tokens_valid = True

    def on_update_kv_lens(self):
        self.record.append("on_update_kv_lens")

    def recompute_helix_spec_buffers(self, num_ctx_tokens, num_gen_tokens, tokens_per_gen_seq):
        self.record.append(
            ("recompute_helix_spec_buffers", num_ctx_tokens, num_gen_tokens, tokens_per_gen_seq)
        )


def _engine(record, prologue=None, guided=False):
    engine = object.__new__(PyTorchModelEngine)
    engine.enable_spec_decode = True
    engine._disable_overlap_scheduler = False
    engine.mapping = SimpleNamespace(has_cp_helix=lambda: True)
    engine.runtime_draft_len = DRAFT_LEN
    engine.get_runtime_tokens_per_gen_step = lambda runtime_draft_len: runtime_draft_len + 1
    engine.previous_pos_id_offsets_cuda = _POS_OFFSETS.clone()
    engine.previous_kv_lens_offsets_cuda = _KV_OFFSETS.clone()
    engine.guided_decoder = None
    if guided:
        engine.guided_decoder = SimpleNamespace(
            token_event=SimpleNamespace(record=lambda: record.append("token_event"))
        )
    if prologue is not None:
        engine._k3_ull_decode_prologue = prologue
    return engine


def _inputs(record, num_seqs=2):
    n = num_seqs * TOKENS_PER_SEQ
    return {
        "attn_metadata": _Metadata(record, num_seqs),
        "input_ids": torch.zeros(n, dtype=torch.int32),
        "position_ids": torch.arange(n, dtype=torch.int32).unsqueeze(0) + 900,
    }


def _state(inputs):
    md = inputs["attn_metadata"]
    return [
        inputs["position_ids"].clone(),
        md.kv_lens_cuda.clone(),
        md.helix_position_offsets.clone(),
    ]


def _reference(guided):
    """The engine's own statements: their calls and the buffers they leave."""
    record = []
    inputs = _inputs(record)
    assert _engine(record, guided=guided)._preprocess_inputs(inputs) is inputs
    return record, _state(inputs)


@pytest.mark.parametrize("guided", [False, True], ids=["plain", "guided"])
def test_engine_statements_with_switch_off(guided):
    record, (positions, kv_lens, helix_positions) = _reference(guided)
    n = 2 * TOKENS_PER_SEQ
    offsets = _POS_OFFSETS
    assert PyTorchModelEngine._k3_ull_decode_prologue is None
    assert record == [
        "on_update_kv_lens",
        "on_update_kv_lens",
        ("recompute_helix_spec_buffers", 0, n, TOKENS_PER_SEQ),
        "on_update_kv_lens",
    ] + (["token_event"] if guided else [])
    assert torch.equal(positions[0], torch.arange(n, dtype=torch.int32) + 900 + offsets[:n])
    assert torch.equal(helix_positions[:n], torch.arange(n, dtype=torch.int32) + 500 + offsets[:n])
    assert torch.equal(kv_lens, torch.tensor([999, 1035, 1074, 1111], dtype=torch.int32))


@pytest.mark.parametrize("guided", [False, True], ids=["plain", "guided"])
def test_prologue_that_writes_the_head_replaces_the_engine_statements(guided):
    record = []
    inputs = _inputs(record)
    before = _state(inputs)
    prologue = mock.Mock(side_effect=lambda inputs: record.append("prologue") or True)

    assert _engine(record, prologue, guided)._preprocess_inputs(inputs) is inputs

    prologue.assert_called_once_with(inputs)
    assert record == ["prologue"] + (["token_event"] if guided else [])
    assert all(torch.equal(a, b) for a, b in zip(_state(inputs), before))


@pytest.mark.parametrize("guided", [False, True], ids=["plain", "guided"])
def test_prologue_that_declines_keeps_the_engine_statements(guided):
    reference_record, reference_state = _reference(guided)
    record = []
    inputs = _inputs(record)
    prologue = mock.Mock(side_effect=lambda inputs: record.append("prologue") or False)

    assert _engine(record, prologue, guided)._preprocess_inputs(inputs) is inputs

    prologue.assert_called_once_with(inputs)
    assert record == ["prologue"] + reference_record
    assert all(torch.equal(a, b) for a, b in zip(_state(inputs), reference_state))


# ---------------------------------------------------------------------------- the constructor


def _is_switch(test) -> bool:
    return (
        isinstance(test, ast.Call)
        and getattr(test.func, "id", None) == "get_env_flag"
        and isinstance(test.args[0], ast.Constant)
        and test.args[0].value == SWITCH
    )


def _init_switch_block():
    """The switch block of ``PyTorchModelEngine.__init__`` as ``block(self)``."""
    source = textwrap.dedent(inspect.getsource(PyTorchModelEngine.__init__))
    blocks = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and _is_switch(node.test)
    ]
    assert len(blocks) == 1, "the constructor reads the switch in exactly one place"
    function = ast.parse("def block(self):\n    pass\n")
    function.body[0].body = blocks
    ast.fix_missing_locations(function)
    namespace = dict(vars(model_engine_module))
    exec(compile(function, model_engine_module.__file__, "exec"), namespace)
    return namespace["block"]


class _RecordingModel:
    """A model whose hooks record every read."""

    def __init__(self, prologue):
        self.reads = 0
        self._prologue = prologue

    @property
    def runtime_hooks(self):
        self.reads += 1
        return mock.Mock(decode_prologue=self._prologue)


class _Engine:
    """A model engine that records every member it reads or sets."""

    def __init__(self, **members):
        object.__setattr__(self, "_members", members)
        object.__setattr__(self, "reads", [])
        object.__setattr__(self, "writes", [])

    def __getattr__(self, name):
        object.__getattribute__(self, "reads").append(name)
        try:
            return object.__getattribute__(self, "_members")[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self.writes.append(name)
        self._members[name] = value


@pytest.mark.parametrize("value", [None, "0"], ids=["unset", "off"])
def test_constructor_with_switch_off_touches_no_hook_object(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    model = _RecordingModel(prologue=mock.Mock())
    engine = _Engine(model=model)

    _init_switch_block()(engine)

    assert engine.reads == [] and engine.writes == [] and model.reads == 0


def test_constructor_with_switch_on_binds_the_prologue_to_the_engine(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    prologue = mock.Mock(return_value=True)
    model = _RecordingModel(prologue)
    engine = _Engine(model=model, enable_spec_decode=True, runtime_draft_len=DRAFT_LEN)

    _init_switch_block()(engine)

    # The constructor reads the hooks of the model it serves, one field per hook it takes.
    assert set(engine.reads) == {"model"} and model.reads == len(engine.reads)
    assert engine.writes.count("_k3_ull_decode_prologue") == 1
    run = engine._members["_k3_ull_decode_prologue"]
    inputs = {}
    assert run(inputs) is True
    (preparer, passed), kwargs = prologue.call_args
    assert isinstance(preparer, DecoderInputPreparer) and preparer._engine is engine
    assert passed is inputs
    assert kwargs == {"enable_spec_decode": True, "runtime_draft_len": DRAFT_LEN}


def test_constructor_switch_value_is_strict(monkeypatch):
    monkeypatch.setenv(SWITCH, "maybe")
    with pytest.raises(ValueError, match=SWITCH):
        _init_switch_block()(_Engine(model=_RecordingModel(mock.Mock())))


def test_prologue_of_a_model_without_one_raises():
    with pytest.raises(ValueError, match="declares none"):
        hooks.decode_prologue(object(), object())
    with pytest.raises(ValueError, match="declares none"):
        hooks.decode_prologue(_RecordingModel(prologue=None), object())


def test_preparer_reads_the_engine_members_when_the_prologue_runs():
    engine = SimpleNamespace(
        _disable_overlap_scheduler=False,
        mapping=object(),
        get_runtime_tokens_per_gen_step=lambda runtime_draft_len: runtime_draft_len + 1,
        previous_pos_id_offsets_cuda=torch.zeros(4),
        previous_kv_lens_offsets_cuda=torch.zeros(2),
    )
    preparer = DecoderInputPreparer(engine)

    assert preparer.mapping is engine.mapping
    assert preparer.get_runtime_tokens_per_gen_step(DRAFT_LEN) == TOKENS_PER_SEQ
    assert preparer._buffers.previous_pos_id_offsets_cuda is engine.previous_pos_id_offsets_cuda
    assert preparer._buffers.previous_kv_lens_offsets_cuda is engine.previous_kv_lens_offsets_cuda
    assert preparer._config.disable_overlap_scheduler is False
    engine._disable_overlap_scheduler = True
    engine.previous_pos_id_offsets_cuda = torch.ones(4)
    assert preparer._config.disable_overlap_scheduler is True
    assert preparer._buffers.previous_pos_id_offsets_cuda is engine.previous_pos_id_offsets_cuda


def _target_models():
    """The target's text and outer models without their constructors (hooks only)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling,
    )

    text = object.__new__(modeling.KimiK3Helix16UllForCausalLM)
    torch.nn.Module.__init__(text)
    outer = object.__new__(modeling.ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1)
    torch.nn.Module.__init__(outer)
    outer.llm = text
    return text, outer


def test_target_declares_the_one_kernel_spec_decode_head():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_spec import spec_decode_head

    _, outer = _target_models()
    assert outer.runtime_hooks.decode_prologue is spec_decode_head.spec_decode_head
    assert isinstance(spec_decode_head.spec_decode_head, spec_decode_head.SpecDecodeHead)
    assert callable(hooks.decode_prologue(outer, object()))


# ---------------------------------------------------------------------------- on a GPU


class _Declaring:
    """A model that declares a decode prologue."""

    def __init__(self, prologue):
        self._hooks = SimpleNamespace(decode_prologue=prologue)

    @property
    def runtime_hooks(self):
        return self._hooks


class _HelixMetadata(TrtllmAttentionMetadata):
    """This tree's attention metadata class with only the members a Helix decode step's head
    reads; ``recompute_helix_spec_buffers`` is this tree's."""

    def __init__(self, num_seqs, tokens_per_block, cp_rank, seed):
        g = torch.Generator().manual_seed(seed)
        n = num_seqs * TOKENS_PER_SEQ
        # Global positions of each verify group, some straddling a page or a ledger boundary.
        starts = torch.randint(0, 40 * tokens_per_block * 16, (num_seqs,), generator=g)
        starts[0] = tokens_per_block * 16 - 3
        positions = (starts[:, None] + torch.arange(TOKENS_PER_SEQ)).reshape(-1)
        d = self.__dict__
        d["_n"] = num_seqs
        d["kv_cache_manager"] = SimpleNamespace(tokens_per_block=tokens_per_block)
        d["mapping"] = SimpleNamespace(cp_size=16, cp_rank=cp_rank, has_cp_helix=lambda: True)
        d["num_chunked_ctx_requests"] = 0
        d["kv_lens_cuda"] = torch.randint(
            1, 1 << 20, (num_seqs + 3,), generator=g, dtype=torch.int32
        ).cuda()
        d["helix_position_offsets"] = (
            torch.cat([positions, torch.full((5,), 7)]).to(torch.int32).cuda()
        )
        d["helix_local_slots"] = torch.full((n + 5,), 123, dtype=torch.int32).cuda()
        d["helix_kv_bounds"] = torch.full((n + 5,), 456, dtype=torch.int32).cuda()
        d["_helix_spec_tokens_valid"] = True
        d["updates"] = 0

    num_contexts = property(lambda self: 0)
    num_generations = property(lambda self: self.__dict__["_n"])
    num_seqs = property(lambda self: self.__dict__["_n"])
    num_ctx_tokens = property(lambda self: 0)

    def on_update_kv_lens(self):
        self.__dict__["updates"] += 1


def _gpu_step(num_seqs, tokens_per_block, cp_rank, overlap, with_prologue):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_spec.spec_decode_head import (  # noqa: E501
        SpecDecodeHead,
    )

    seed = 1000 * num_seqs + cp_rank
    g = torch.Generator().manual_seed(seed + 1)
    n = num_seqs * TOKENS_PER_SEQ
    md = _HelixMetadata(num_seqs, tokens_per_block, cp_rank, seed)
    engine = object.__new__(PyTorchModelEngine)
    engine.enable_spec_decode = True
    engine._disable_overlap_scheduler = not overlap
    engine.mapping = md.mapping
    engine.runtime_draft_len = DRAFT_LEN
    engine.get_runtime_tokens_per_gen_step = lambda runtime_draft_len: runtime_draft_len + 1
    engine.previous_pos_id_offsets_cuda = torch.randint(
        -DRAFT_LEN, 1, (n + 9,), generator=g, dtype=torch.int32
    ).cuda()
    engine.previous_kv_lens_offsets_cuda = torch.randint(
        -DRAFT_LEN, 1, (num_seqs + 3,), generator=g, dtype=torch.int32
    ).cuda()
    engine.guided_decoder = None
    if with_prologue:
        engine._k3_ull_decode_prologue = hooks.decode_prologue(_Declaring(SpecDecodeHead()), engine)
    inputs = {
        "attn_metadata": md,
        "input_ids": torch.zeros(n, dtype=torch.int32, device="cuda"),
        "position_ids": (torch.randint(0, 1 << 20, (1, n), generator=g, dtype=torch.int32)).cuda(),
    }
    assert engine._preprocess_inputs(inputs) is inputs
    torch.cuda.synchronize()
    return [
        inputs["position_ids"],
        md.kv_lens_cuda,
        md.helix_position_offsets,
        md.helix_local_slots,
        md.helix_kv_bounds,
    ], md.updates


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "no_overlap"])
@pytest.mark.parametrize("cp_rank", [0, 9, 15])
@pytest.mark.parametrize("num_seqs", [1, 2, 4])
@pytest.mark.parametrize("tokens_per_block", [64, 128])
def test_prologue_writes_what_the_engine_statements_write(
    tokens_per_block, num_seqs, cp_rank, overlap
):
    native, native_updates = _gpu_step(num_seqs, tokens_per_block, cp_rank, overlap, False)
    fused, fused_updates = _gpu_step(num_seqs, tokens_per_block, cp_rank, overlap, True)

    for name, a, b in zip(
        ("positions", "kv_lens", "helix_positions", "slots", "bounds"), native, fused
    ):
        assert torch.equal(a, b), name
    assert native_updates == (3 if overlap else 2) and fused_updates == 1
