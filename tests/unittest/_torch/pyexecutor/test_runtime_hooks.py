# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the engine reads the step-loop hooks a model declares (``runtime_hooks_of``).

The engine's call sites run their original statements when a hook is off: every
object that holds a hook declares it off at class level, every call a call site
makes on a hook is a method of the hook's protocol, every read of a hook in the
engine files is decided by its all-off value toward the original statements
(checked on the source), and call sites of each hook run on stand-ins with the
hook off and on.
"""

import ast
import contextlib
import dataclasses
import inspect
import types
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import torch
from test_common.interface_checks import mock_target

import tensorrt_llm
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    DEFAULT_RUNTIME_HOOKS,
    ExecutorEvents,
    MsaRuntimePolicy,
    QsaRuntimePolicy,
    RuntimeHooks,
    runtime_hooks_of,
)

pytestmark = pytest.mark.cpu_only


class _PlainModel(torch.nn.Module):
    """A model that declares no hooks, like every model outside the opt-in."""


class _ClassHooksModel(torch.nn.Module):
    runtime_hooks = RuntimeHooks(loop_on_execution_stream=True)


class _Events:
    def after_warmup(self) -> None:
        pass

    def before_overlap_loop(self) -> None:
        pass

    def at_shutdown(self) -> None:
        pass


@pytest.mark.parametrize("model", [_PlainModel(), object()], ids=["module", "object"])
def test_a_model_without_hooks_gets_the_all_off_default(model):
    hooks = runtime_hooks_of(model)

    assert hooks is DEFAULT_RUNTIME_HOOKS
    assert hooks == RuntimeHooks()
    assert not hooks.loop_on_execution_stream
    assert hooks.decode_prologue is None
    assert hooks.executor_events is None


def test_every_field_defaults_to_off():
    for field in dataclasses.fields(RuntimeHooks):
        value = getattr(DEFAULT_RUNTIME_HOOKS, field.name)
        if field.name == "first_content_emit_iters":
            assert value == 1
        elif dataclasses.is_dataclass(value):
            assert all(
                getattr(value, item.name) in (False, None) for item in dataclasses.fields(value)
            )
        elif field.name == "prefill_capture_extra_num_tokens":
            assert value == ()
        else:
            assert value in (False, None), field.name


@pytest.mark.parametrize(
    "hooks, skips",
    [
        (RuntimeHooks(), False),
        (RuntimeHooks(skip_unchanged_draft_block_offsets=True), True),
    ],
    ids=["default", "draft_block_offset_skip"],
)
def test_the_draft_block_offset_skip_asks_for_private_metadata_buffers(hooks, skips):
    assert hooks.skips_unchanged_metadata_uploads is skips


def test_pack_factory_preserves_the_positional_decode_prologue():
    decode_prologue = Mock()
    pack_factory = Mock()
    hooks = RuntimeHooks(
        False,
        False,
        False,
        False,
        False,
        None,
        decode_prologue,
        step_input_pack_factory=pack_factory,
    )

    assert hooks.decode_prologue is decode_prologue
    assert hooks.step_input_pack_factory is pack_factory


def test_hooks_declared_as_none_mean_the_default():
    model = _PlainModel()
    model.runtime_hooks = None

    assert runtime_hooks_of(model) is DEFAULT_RUNTIME_HOOKS


def test_class_attribute_hooks_are_returned_as_declared():
    assert runtime_hooks_of(_ClassHooksModel()) is _ClassHooksModel.runtime_hooks


def test_instance_attribute_hooks_are_returned_as_declared():
    hooks = RuntimeHooks(executor_events=_Events())
    model = _PlainModel()
    model.runtime_hooks = hooks

    assert runtime_hooks_of(model) is hooks


def test_instance_attribute_overrides_class_attribute():
    hooks = RuntimeHooks()
    model = _ClassHooksModel()
    model.runtime_hooks = hooks

    assert runtime_hooks_of(model) is hooks


@pytest.mark.parametrize(
    "declared",
    [True, {"loop_on_execution_stream": True}, "RuntimeHooks()"],
    ids=["bool", "dict", "str"],
)
def test_hooks_of_the_wrong_type_raise(declared):
    model = _PlainModel()
    model.runtime_hooks = declared

    with pytest.raises(TypeError, match=r"_PlainModel\.runtime_hooks must be a RuntimeHooks"):
        runtime_hooks_of(model)


def test_hooks_are_immutable_once_declared():
    hooks = RuntimeHooks()

    with pytest.raises(dataclasses.FrozenInstanceError):
        hooks.loop_on_execution_stream = True


def test_engine_classes_declare_the_hooks_off():
    """Every object that holds a hook declares it off at class level."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import DecoderInputPreparer
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner

    assert DecoderInputPreparer.decode_prologue is None
    assert DecoderRunner.runtime_hooks is DEFAULT_RUNTIME_HOOKS
    assert PyExecutor._execution_stream_loop_armed is False
    assert PyExecutor._loop_on_execution_stream is False
    assert PyExecutor._executor_events is None


# Per hook protocol: the local names and attribute names a call site holds the hook in, and
# the engine files with call sites.
_HOOK_CONSUMERS = {
    ExecutorEvents: ((), ("_executor_events",), ("pyexecutor/py_executor.py",)),
}


def _protocol_methods(protocol) -> set:
    return {
        name
        for name, value in vars(protocol).items()
        if inspect.isfunction(value) and not name.startswith("_")
    }


def _hook_calls(tree: ast.AST, local_names, attr_names):
    """``(method, line)`` of every call on a hook held in one of the locals or attributes."""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        receiver = node.func.value
        if (isinstance(receiver, ast.Name) and receiver.id in local_names) or (
            isinstance(receiver, ast.Attribute) and receiver.attr in attr_names
        ):
            yield node.func.attr, node.lineno


@pytest.mark.parametrize("protocol", list(_HOOK_CONSUMERS), ids=lambda p: p.__name__)
def test_every_hook_call_site_uses_its_protocol(protocol):
    """A call site calls only its hook's protocol methods, and the protocol has no unused method."""
    local_names, attr_names, consumers = _HOOK_CONSUMERS[protocol]
    root = Path(tensorrt_llm.__file__).resolve().parent / "_torch"
    methods = _protocol_methods(protocol)
    used, unknown = set(), []
    for rel in consumers:
        tree = ast.parse((root / rel).read_text())
        calls = list(_hook_calls(tree, local_names, attr_names))
        assert calls, f"{rel} has no {protocol.__name__} call site"
        for method, line in calls:
            used.add(method)
            if method not in methods:
                unknown.append(f"{rel}:{line}: {method}")
    assert not unknown, f"calls outside the {protocol.__name__} protocol:\n" + "\n".join(unknown)
    assert used == methods


def test_executor_events_protocol():
    assert _protocol_methods(ExecutorEvents) == {
        "after_warmup",
        "before_overlap_loop",
        "at_shutdown",
    }
    events = _Events()
    assert RuntimeHooks(executor_events=events).executor_events is events


class _StreamRecorder:
    """Stands in for ``torch.cuda.stream``: records the streams it is entered with."""

    def __init__(self) -> None:
        self.entered = []

    @contextlib.contextmanager
    def __call__(self, stream):
        self.entered.append(stream)
        yield


def _scope_executor(
    armed: bool,
    *,
    drafter=None,
    draft_model_engine=None,
    guided_decoder=None,
    kv_connector_manager=None,
    is_encoder_decoder=False,
    _mm_encoder_item_scheduling_enabled=False,
):
    """A ``PyExecutor`` with only the attributes ``_overlap_loop_stream_scope`` reads."""
    executor = PyExecutor.__new__(PyExecutor)
    executor._execution_stream_loop_armed = armed
    executor.execution_stream = object()
    executor.drafter = drafter
    executor.draft_model_engine = draft_model_engine
    executor.guided_decoder = guided_decoder
    executor.kv_connector_manager = kv_connector_manager
    executor.is_encoder_decoder = is_encoder_decoder
    executor._mm_encoder_item_scheduling_enabled = _mm_encoder_item_scheduling_enabled
    return executor


def test_overlap_loop_scope_is_a_no_op_when_not_armed(monkeypatch):
    executor = _scope_executor(armed=False)
    recorder = _StreamRecorder()
    monkeypatch.setattr(torch.cuda, "stream", recorder)

    with executor._overlap_loop_stream_scope():
        assert executor._loop_on_execution_stream is False
    assert recorder.entered == []
    assert "_loop_on_execution_stream" not in vars(executor)


def test_overlap_loop_scope_engages_when_armed(monkeypatch):
    executor = _scope_executor(armed=True)
    recorder = _StreamRecorder()
    monkeypatch.setattr(torch.cuda, "stream", recorder)

    with executor._overlap_loop_stream_scope():
        assert executor._loop_on_execution_stream is True
    assert recorder.entered == [executor.execution_stream]
    assert executor._loop_on_execution_stream is False


def test_overlap_loop_scope_resets_the_flag_when_the_loop_raises(monkeypatch):
    executor = _scope_executor(armed=True)
    monkeypatch.setattr(torch.cuda, "stream", _StreamRecorder())

    with pytest.raises(RuntimeError, match="loop failed"):
        with executor._overlap_loop_stream_scope():
            raise RuntimeError("loop failed")
    assert executor._loop_on_execution_stream is False


@pytest.mark.parametrize(
    "name, value",
    [
        ("drafter", object()),
        ("draft_model_engine", object()),
        ("guided_decoder", object()),
        ("kv_connector_manager", object()),
        ("is_encoder_decoder", True),
        ("_mm_encoder_item_scheduling_enabled", True),
    ],
)
def test_overlap_loop_scope_stays_off_with_side_streams(monkeypatch, name, value):
    executor = _scope_executor(armed=True, **{name: value})
    recorder = _StreamRecorder()
    monkeypatch.setattr(torch.cuda, "stream", recorder)

    with executor._overlap_loop_stream_scope():
        assert executor._loop_on_execution_stream is False
    assert recorder.entered == []


# ---------------------------------------------------------------------------------------------
# With every hook off, every call site runs its original statements.
#
# The check below reads the engine files that consume a hook and evaluates each read of a hook
# at its all-off value. An ``if`` that reads a hook must be decided by that value; the branch it
# takes is checked like any other code and the other branch is not run, so it may use the hook
# freely. Outside such tests, live code may only bind a hook value to a local (or to an
# attribute that declares the hook) at its all-off value. Any other read is reported with its
# file and line.
# ---------------------------------------------------------------------------------------------

_SEAM_CONSUMERS = (
    "pyexecutor/engine/runners/decoder/graphs.py",
    "pyexecutor/engine/runners/decoder/inputs.py",
    "pyexecutor/engine/runners/decoder/warmup.py",
    "pyexecutor/py_executor.py",
)

# Attributes that hold a hook, and their value when every hook is off.
_SEAM_ATTRS = {
    "_executor_events": None,
    "_loop_on_execution_stream": False,
    "_execution_stream_loop_armed": False,
    "runtime_hooks": DEFAULT_RUNTIME_HOOKS,
    "decode_prologue": None,
    "first_content_emit_iters": 1,
    "_late_compile_detect": False,
}
# Locals the call sites hold a hook (or a decision on one) in.
_SEAM_LOCALS = ("prologue",)
_HOOK_FIELDS = {field.name for field in dataclasses.fields(RuntimeHooks)}


class _Unknown:
    """A value the all-off evaluation cannot decide."""


_UNKNOWN = _Unknown()


class _AllOffWalk:
    """Walks one engine file with every hook at its all-off value."""

    def __init__(self, rel: str) -> None:
        self.rel = rel
        self.problems = []
        self.decided = 0

    def report(self, node: ast.stmt, what: str) -> None:
        self.problems.append(f"{self.rel}:{node.lineno}: {what}")

    # -- reads of a hook ------------------------------------------------------------------
    @staticmethod
    def _is_seam_call(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "runtime_hooks_of"
        )

    def reads_seam(self, node: ast.AST, env: dict) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and sub.attr in _SEAM_ATTRS:
                return True
            if isinstance(sub, ast.Name) and sub.id in env:
                return True
            if self._is_seam_call(sub):
                return True
        return False

    def value(self, node: ast.AST, env: dict):
        """The all-off value of ``node``, or ``_UNKNOWN``."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Attribute):
            receiver = self.value(node.value, env)
            if receiver is DEFAULT_RUNTIME_HOOKS and node.attr in _HOOK_FIELDS:
                return getattr(DEFAULT_RUNTIME_HOOKS, node.attr)
            if node.attr in _SEAM_ATTRS:
                return _SEAM_ATTRS[node.attr]
            return _UNKNOWN
        if isinstance(node, ast.IfExp):
            condition = self.value(node.test, env)
            if condition is not _UNKNOWN:
                return self.value(node.body if condition else node.orelse, env)
            body, other = self.value(node.body, env), self.value(node.orelse, env)
            return body if body is not _UNKNOWN and body is other else _UNKNOWN
        if self._is_seam_call(node):
            return DEFAULT_RUNTIME_HOOKS
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "max"
            and not node.keywords
            and len(node.args) >= 2
        ):
            values = [self.value(arg, env) for arg in node.args]
            if all(type(value) is int for value in values):
                return max(values)
            return _UNKNOWN
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = self.value(node.operand, env)
            return _UNKNOWN if operand is _UNKNOWN else not operand
        if isinstance(node, ast.BoolOp):
            values = [self.value(v, env) for v in node.values]
            known = [v for v in values if v is not _UNKNOWN]
            if isinstance(node.op, ast.And):
                if any(not v for v in known):
                    return False
                return True if len(known) == len(values) else _UNKNOWN
            if any(known):
                return True
            return False if len(known) == len(values) else _UNKNOWN
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = self.value(node.left, env), self.value(node.comparators[0], env)
            op = node.ops[0]
            if type(left) is int and type(right) is int:
                if isinstance(op, ast.Gt):
                    return left > right
                if isinstance(op, ast.GtE):
                    return left >= right
                if isinstance(op, ast.Lt):
                    return left < right
                if isinstance(op, ast.LtE):
                    return left <= right
            if isinstance(op, (ast.Is, ast.IsNot)) and left is not _UNKNOWN:
                if isinstance(node.comparators[0], ast.Constant) and right is None:
                    return (left is None) == isinstance(op, ast.Is)
        return _UNKNOWN

    # -- statements -------------------------------------------------------------------------
    def block(self, body, env: dict) -> bool:
        """Walk live statements; True when the block always ends in return or raise."""
        for stmt in body:
            if self.stmt(stmt, env):
                return True
        return False

    def bind(self, stmt, targets, value, env: dict) -> None:
        reads = self.reads_seam(value, env)
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        attrs = [t for t in targets if isinstance(t, ast.Attribute) and t.attr in _SEAM_ATTRS]
        if not (reads or attrs or any(name in env or name in _SEAM_LOCALS for name in names)):
            return
        if len(names) + len(attrs) != len(targets):
            self.report(stmt, "a hook value is bound to something other than a local")
            return
        off = self.value(value, env)
        if off is _UNKNOWN:
            if reads or attrs:
                self.report(stmt, "a hook value with every hook off is not decided")
            for name in names:
                env.pop(name, None)
            return
        for name in names:
            env[name] = off
        for attr in attrs:
            if off != _SEAM_ATTRS[attr.attr]:
                self.report(stmt, f"{attr.attr} is set to a value other than its all-off value")

    def stmt(self, stmt: ast.stmt, env: dict) -> bool:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.block(stmt.body, dict(env))
            return False
        if isinstance(stmt, ast.ClassDef):
            self.block(stmt.body, {})
            return False
        if isinstance(stmt, (ast.If, ast.While)):
            if not self.reads_seam(stmt.test, env):
                body_ends = self.block(stmt.body, env)
                else_ends = self.block(stmt.orelse, env)
                return isinstance(stmt, ast.If) and body_ends and else_ends
            taken = self.value(stmt.test, env)
            if taken is _UNKNOWN:
                self.report(stmt, "a test of a hook is not decided with every hook off")
                return False
            self.decided += 1
            if isinstance(stmt, ast.While) and taken:
                self.report(stmt, "a loop on a hook runs with every hook off")
                return False
            return self.block(stmt.body if taken else stmt.orelse, env)
        if isinstance(stmt, ast.Assign):
            self.bind(stmt, stmt.targets, stmt.value, env)
            return False
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self.bind(stmt, [stmt.target], stmt.value, env)
            return False
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if self.reads_seam(item.context_expr, env):
                    self.report(stmt, "a hook is entered as a context")
            return self.block(stmt.body, env)
        if isinstance(stmt, ast.Try):
            ends = self.block(stmt.body, env)
            for handler in stmt.handlers:
                self.block(handler.body, env)
            self.block(stmt.orelse, env)
            return self.block(stmt.finalbody, env) or (ends and not stmt.handlers)
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            if self.reads_seam(stmt.iter, env):
                self.report(stmt, "a loop iterates over a hook")
            self.block(stmt.body, env)
            self.block(stmt.orelse, env)
            return False
        if self.reads_seam(stmt, env):
            self.report(stmt, "a hook is used outside a test decided with every hook off")
        return isinstance(stmt, (ast.Return, ast.Raise))


@pytest.mark.parametrize("rel", _SEAM_CONSUMERS)
def test_every_seam_read_has_a_native_branch(rel):
    """With every hook off, each call site takes the branch with its original statements."""
    root = Path(tensorrt_llm.__file__).resolve().parent / "_torch"
    walk = _AllOffWalk(rel)
    walk.block(ast.parse((root / rel).read_text()).body, {})
    assert not walk.problems, "\n".join(walk.problems)
    assert walk.decided, f"{rel} has no call site of a hook"


def test_the_seam_check_reports_undecided_reads():
    source = """
def step(self, x):
    events = self._executor_events
    if events is not None:
        events.after_warmup()
    else:
        x.copy_()
    events.at_shutdown()
    if x or events:
        pass
    self._executor_events = x
"""
    walk = _AllOffWalk("sample.py")
    walk.block(ast.parse(source).body, {})
    assert walk.decided == 1
    assert walk.problems == [
        "sample.py:8: a hook is used outside a test decided with every hook off",
        "sample.py:9: a test of a hook is not decided with every hook off",
        "sample.py:11: a hook value with every hook off is not decided",
    ]


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("self.runtime_hooks.spec_step_fold if enabled else None", None),
        ("self.runtime_hooks.spec_step_fold if enabled else object()", _UNKNOWN),
    ],
)
def test_conditional_hook_binding_requires_both_branches_to_agree(expression, expected):
    walk = _AllOffWalk("sample.py")
    assert walk.value(ast.parse(expression, mode="eval").body, {}) is expected


def test_the_decode_prologue_call_site_uses_its_protocol():
    """The input preparer calls the prologue with the protocol's positional and keyword parameters."""
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import DecodePrologue

    signature = inspect.signature(DecodePrologue.__call__)
    positional = [
        p.name
        for p in signature.parameters.values()
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and p.name != "self"
    ]
    keywords = {
        p.name for p in signature.parameters.values() if p.kind is inspect.Parameter.KEYWORD_ONLY
    }
    root = Path(tensorrt_llm.__file__).resolve().parent / "_torch"
    tree = ast.parse((root / "pyexecutor/engine/runners/decoder/inputs.py").read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "prologue"
    ]
    assert len(calls) == 1
    assert len(calls[0].args) == len(positional)
    assert {keyword.arg for keyword in calls[0].keywords} == keywords


# -- the decode prologue ------------------------------------------------------------------------


class _AttnMetadata:
    def __init__(self) -> None:
        self.kv_lens_updates = 0

    def on_update_kv_lens(self) -> None:
        self.kv_lens_updates += 1


def _prologue_preparer(prologue):
    """A ``DecoderInputPreparer`` with only what ``preprocess_inputs`` reads without spec decoding."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import DecoderInputPreparer

    preparer = DecoderInputPreparer.__new__(DecoderInputPreparer)
    if prologue is not None:
        preparer.decode_prologue = prologue
    preparer.guided_decoder = None
    preparer._config = types.SimpleNamespace(disable_overlap_scheduler=True)
    preparer.mapping = types.SimpleNamespace(has_cp_helix=lambda: False)
    return preparer


def test_preprocess_inputs_runs_the_native_prologue_without_a_hook():
    preparer = _prologue_preparer(None)
    inputs = {"attn_metadata": _AttnMetadata()}

    assert preparer.decode_prologue is None
    assert preparer.preprocess_inputs(inputs, enable_spec_decode=False, runtime_draft_len=0) is (
        inputs
    )
    assert inputs["attn_metadata"].kv_lens_updates == 1


@pytest.mark.parametrize("engaged", [False, True], ids=["declined", "engaged"])
def test_preprocess_inputs_keeps_the_native_prologue_when_the_hook_declines(engaged):
    calls = []

    def prologue(preparer, inputs, *, enable_spec_decode, runtime_draft_len):
        calls.append((preparer, inputs, enable_spec_decode, runtime_draft_len))
        return engaged

    preparer = _prologue_preparer(prologue)
    inputs = {"attn_metadata": _AttnMetadata()}

    assert preparer.preprocess_inputs(inputs, enable_spec_decode=False, runtime_draft_len=3) is (
        inputs
    )
    assert calls == [(preparer, inputs, False, 3)]
    assert inputs["attn_metadata"].kv_lens_updates == (0 if engaged else 1)


# -- the execution-stream loop --------------------------------------------------------------------


class _Stream:
    def __init__(self, name: str, log: list) -> None:
        self.name, self.log = name, log

    def wait_stream(self, other: "_Stream") -> None:
        self.log.append(f"{self.name} waits for {other.name}")

    def wait_event(self, event: "_Event") -> None:
        self.log.append(f"{self.name} waits for {event.stream.name}")


class _Event:
    """A reused ordering event: a wait sees the stream of its latest record."""

    stream: _Stream | None = None

    def record(self, stream: _Stream) -> None:
        self.stream = stream


def _forward_step_executor(monkeypatch, log: list):
    """A ``PyExecutor`` with only what ``_forward_step`` reads, logging its stream work."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    current = _Stream("current", log)

    @contextlib.contextmanager
    def stream(s):
        log.append(f"enter {s.name}")
        yield
        log.append(f"leave {s.name}")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(py_executor, "current_cuda_stream", lambda: current)
    monkeypatch.setattr(py_executor, "CudaStreamScope", stream)
    monkeypatch.setattr(py_executor, "nvtx_range", lambda message: (lambda fn: fn))

    executor = PyExecutor.__new__(PyExecutor)
    executor.iter_counter = 0
    executor.enable_spec_decode = False
    executor.runtime_draft_len = 0
    executor.execution_stream = _Stream("execution", log)
    executor.resource_manager = object()
    executor.sampler = types.SimpleNamespace(get_cache_indirection=lambda: None)
    executor.model_engine = types.SimpleNamespace(
        forward=mock_target(
            "tensorrt_llm._torch.pyexecutor.model_engine:ModelEngine.forward",
            bound=True,
        )(
            lambda batch,
            resource_manager=None,
            new_tensors_device=None,
            cache_indirection_buffer=None,
            *,
            enable_spec_decode=False,
            runtime_draft_len=0: log.append("forward") or "outputs"
        ),
        route_capture=None,
    )
    executor._iter_adp_dummy_ctx_tokens = 0
    executor._iter_adp_dummy_gen_tokens = 0
    executor._compute_adp_dummy_tokens = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._compute_adp_dummy_tokens"
    )(staticmethod(lambda scheduled_requests: (0, 0)))
    executor._maybe_record_hang_diagnostic_phase = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._maybe_record_hang_diagnostic_phase",
        bound=True,
    )(lambda phase, scheduled_requests=None, forward_completion="keep": None)
    executor._attach_encoder_output_to_execution_stream = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:"
        "PyExecutor._attach_encoder_output_to_execution_stream",
        bound=True,
    )(lambda scheduled_requests: None)
    executor._mark_cross_kv_projection_consumed = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._mark_cross_kv_projection_consumed",
        bound=True,
    )(lambda scheduled_requests: None)
    executor._kv_connector_wait_for_save = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._kv_connector_wait_for_save",
        bound=True,
    )(lambda: None)
    executor._stream_ordering_events = (_Event(), _Event())
    executor._finish_inforward_snapshots = False
    executor.enable_attention_dp = False
    executor.kv_connector_manager = None
    executor.kv_cache_manager = None
    executor._kv_cache_capacity = {}
    executor._route_cache_capacity = None
    executor.enable_kv_cache_reuse = False

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._handle_errors",
        bound=True,
    )
    def handle_errors(
        error_msg: str | None = None,
        *,
        requests: list[LlmRequest] | None = None,
        charge_budget: bool = True,
        fatal_is_collective_aligned: bool = False,
    ) -> None:
        log.append(f"forward error: {error_msg}")

    executor._handle_errors = handle_errors
    return executor


_NO_REQUESTS = types.SimpleNamespace(
    context_requests=[], num_context_requests=0, num_generation_requests=0
)


def test_forward_step_orders_the_streams_off_the_execution_stream_loop(monkeypatch):
    log = []
    executor = _forward_step_executor(monkeypatch, log)

    assert executor._forward_step(_NO_REQUESTS) == "outputs"
    assert log == [
        "execution waits for current",
        "enter execution",
        "forward",
        "leave execution",
        "current waits for execution",
    ]


def test_forward_step_skips_the_waits_on_the_execution_stream_loop(monkeypatch):
    log = []
    executor = _forward_step_executor(monkeypatch, log)
    executor._loop_on_execution_stream = True

    assert executor._forward_step(_NO_REQUESTS) == "outputs"
    assert log == ["enter execution", "forward", "leave execution"]


# -- executor events --------------------------------------------------------------------------


def _cleanup_executor(events, completed: bool):
    """A ``PyExecutor`` with only what ``_executor_loop_cleanup`` reads, without pipeline stages."""
    import threading

    executor = PyExecutor.__new__(PyExecutor)
    executor._response_channel = ResponseChannel()
    executor.shutdown_event = threading.Event()
    executor._intake_window = threading.Event()
    executor.num_micro_batches = 0
    executor.send_handles = []
    executor.send_schedule_handles = []
    executor.send_expected_batch_num_handles = []
    executor._event_loop_completed = completed
    if events is not None:
        executor._executor_events = events
    return executor


class _RecordingEvents(_Events):
    def __init__(self) -> None:
        self.calls = []

    def at_shutdown(self) -> None:
        self.calls.append("at_shutdown")


@pytest.mark.parametrize("completed", [False, True])
def test_executor_loop_cleanup_without_events(completed):
    executor = _cleanup_executor(None, completed)

    executor._executor_loop_cleanup()
    assert executor.is_shutdown and executor.shutdown_event.is_set()


@pytest.mark.parametrize("completed", [False, True])
def test_executor_loop_cleanup_calls_at_shutdown_after_a_completed_loop(completed):
    events = _RecordingEvents()
    executor = _cleanup_executor(events, completed)

    executor._executor_loop_cleanup()
    assert executor.is_shutdown
    assert events.calls == (["at_shutdown"] if completed else [])


def _overlap_executor(monkeypatch, log, declared, policy):
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(py_executor, "CUASSERT", Mock())
    monkeypatch.setattr(py_executor.cudart, "cudaSetDevice", Mock())
    executor = Mock(
        spec=PyExecutor,
        _multistep=policy,
        dist=Mock(),
        device_id=0,
        iter_counter=7,
        is_benchmark_disagg=False,
        previous_batch=None,
        kv_connector_manager=None,
        _executor_events=declared,
        _defer_generation_only_release=False,
        enable_iter_perf_stats=False,
        _resource_governor_enabled=False,
        _is_kv_manager_v2=False,
        _packed_sync_enabled=False,
        _mm_encoder_item_scheduling_enabled=False,
        _kv_connector_moves_kv=False,
        enable_early_first_token_response=False,
        enable_kv_cache_events=False,
        enable_attention_dp=False,
    )
    executor._overlap_loop_stream_scope.return_value = contextlib.nullcontext()
    executor._postlaunch_admission_scope.return_value = contextlib.nullcontext()
    executor._profiler.return_value = contextlib.nullcontext(lambda: log.append("profile step"))
    executor.hang_detector = MagicMock()
    executor.hang_detector.checkpoint.side_effect = [None, None, StopIteration]
    executor.disagg.handle_errors_synced.return_value = False
    executor._check_benchmark_disagg_gate.return_value = (True, False)
    executor._can_queue.return_value = (False, False)
    batch = types.SimpleNamespace(paused_requests=[], encoder_requests=[], context_requests=[])
    if policy is not None:
        executor.dist.tp_allgather_int64.side_effect = lambda row, **_: torch.tensor([row])

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._prepare_and_schedule_batch",
        bound=True,
    )
    def schedule(defer_gen_receives=False) -> tuple[types.SimpleNamespace, None]:
        log.append(f"schedule {executor.iter_counter}")
        return batch, None

    executor._prepare_and_schedule_batch.side_effect = schedule
    return executor


def test_overlap_commits_each_group_sample_and_forwards_the_last_device_state(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.multistep_decode import MultistepDecode
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    request = Mock(py_batch_idx=0)
    samples = [
        Mock(
            requests=[request],
            runtime_draft_len=5,
            nonfinite_requests=[],
            host=Mock(new_tokens_lens=[1]),
            device=object(),
        )
        for _ in range(8)
    ]
    policy = Mock(spec=MultistepDecode)
    policy.admit.side_effect = [(True, 42), (True, 0)]
    launch = Mock(return_value=samples[1:])
    monkeypatch.setattr(MultistepDecode, "launch", launch)
    executor = _overlap_executor(monkeypatch, [], None, policy)
    batch = Mock(
        paused_requests=[], encoder_requests=[], context_requests=[], generation_requests=[request]
    )
    executor._prepare_and_schedule_batch.side_effect = None
    executor._prepare_and_schedule_batch.return_value = (batch, None)
    executor._can_queue.return_value = (True, True)
    executor._kv_connector_start_batch.return_value = (True, True)
    executor._step_scope.return_value = contextlib.nullcontext()
    executor._sample_async.side_effect = [samples[0], Mock()]
    executor._commit_overlap_samples = types.MethodType(
        PyExecutor._commit_overlap_samples, executor
    )
    executor.perf_manager = Mock(enabled=False)
    executor.perf_manager.create_timing_events.return_value = (None, None, None)
    executor.perf_manager.record_perf_events.side_effect = lambda *_: contextlib.nullcontext()
    executor._intake_window = Mock()
    executor.kv_cache_transceiver = executor.guided_decoder = executor.speculation_gate = None
    executor.sampler = Mock()
    executor.kv_cache_manager = Mock()
    executor.resource_manager = Mock()
    executor.is_shutdown = False

    with pytest.raises(StopIteration):
        PyExecutor._executor_loop_overlap(executor)

    launch.assert_called_once()
    assert executor._forward_step.call_args.args[1] is samples[-1].device
    assert [call.args[0] for call in executor._update_requests.call_args_list] == samples


@pytest.mark.parametrize("events", ["none", "without", "with", "multistep"])
def test_the_overlap_loop_calls_the_events_optional_per_iteration_call(
    monkeypatch: pytest.MonkeyPatch, events: str
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    log = []
    callbacks = types.SimpleNamespace(
        before_overlap_loop=lambda: log.append("before_overlap_loop"),
        on_iteration=lambda iteration: log.append(f"on_iteration {iteration}"),
    )
    declared = {"none": None, "without": _Events(), "with": callbacks, "multistep": None}[events]
    policy = None
    if events == "multistep":
        from tensorrt_llm._torch.pyexecutor.multistep_decode import MultistepDecode

        policy = MultistepDecode()
        policy.retry_pending = True

    executor = _overlap_executor(monkeypatch, log, declared, policy)
    with pytest.raises(StopIteration):
        PyExecutor._executor_loop_overlap(executor)

    expected = ["before_overlap_loop"] if events == "with" else []
    for iteration in (7, 8):
        expected.append("profile step")
        if events == "with":
            expected.append(f"on_iteration {iteration}")
        expected.append(f"schedule {iteration}")
    assert log == expected
    assert executor.iter_counter == 9
    if policy is not None:
        assert executor.dist.tp_allgather_int64.call_count == 2
        assert policy.retry_pending


# -- a model's own step-input pack --------------------------------------------------------------


class _RecordingPack:
    """An open step-input pack without device buffers that records what it is asked to stage."""

    def __init__(self, issue_after_prepare: bool) -> None:
        self.open = True
        self.issue_after_prepare = issue_after_prepare
        self.staged_copies = []

    def stage(self, dst: torch.Tensor, src: torch.Tensor) -> bool:
        self.staged_copies.append((dst, src))
        return True


@pytest.fixture
def not_capturing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.mark.parametrize(
    ("issue_after_prepare", "allow_pack"),
    [(None, True), (False, True), (True, True), (True, False)],
    ids=["no_pack", "replay_pack", "early_pack", "packing_disabled_for_copy"],
)
def test_pool_shared_copy_without_skip_cache(
    issue_after_prepare: bool | None, allow_pack: bool, not_capturing: None
) -> None:
    from tensorrt_llm._torch.pyexecutor import h2d_cache, step_inputs

    dst, src = torch.zeros(3, dtype=torch.int32), torch.arange(1, 4, dtype=torch.int32)
    pack = None if issue_after_prepare is None else _RecordingPack(issue_after_prepare)
    with h2d_cache.active(None), step_inputs.active(pack):
        assert h2d_cache.copy_h2d_pool_shared(dst, src, pack=allow_pack)
    should_stage = bool(issue_after_prepare and allow_pack)
    if pack is not None:
        assert len(pack.staged_copies) == int(should_stage)
        if should_stage:
            assert pack.staged_copies[0][0] is dst
    assert torch.equal(dst, torch.zeros_like(src) if should_stage else src)


class _M3PlainModel(torch.nn.Module):
    """A model that declares no hooks, like every model outside the opt-in."""


class _M3ClassHooksModel(torch.nn.Module):
    runtime_hooks = RuntimeHooks(pack_step_inputs=True, skip_unchanged_h2d=True)


def test_m3_model_without_hooks_gets_the_all_off_default():
    hooks = runtime_hooks_of(_M3PlainModel())

    assert hooks is DEFAULT_RUNTIME_HOOKS
    assert hooks == RuntimeHooks()
    assert not hooks.pack_step_inputs
    assert not hooks.skip_unchanged_h2d
    assert not hooks.loop_on_execution_stream
    assert not hooks.merge_tuned_tactics_across_ranks
    assert not hooks.skip_greedy_rng_upload
    assert hooks.spec_step_fold is None
    assert hooks.msa == MsaRuntimePolicy()
    assert not hooks.msa.short_sequence_identity
    assert hooks.msa.kv_update is None
    assert not hooks.msa.skip_unchanged_block_offsets
    assert not hooks.msa.reuse_pool_views


def test_m3_hooks_declared_as_none_mean_the_default():
    model = _M3PlainModel()
    model.runtime_hooks = None

    assert runtime_hooks_of(model) is DEFAULT_RUNTIME_HOOKS


def test_m3_class_attribute_hooks_are_returned_as_declared():
    model = _M3ClassHooksModel()

    assert runtime_hooks_of(model) is _M3ClassHooksModel.runtime_hooks


def test_m3_instance_attribute_hooks_are_returned_as_declared():
    hooks = RuntimeHooks(
        loop_on_execution_stream=True,
        msa=MsaRuntimePolicy(short_sequence_identity=True, reuse_pool_views=True),
    )
    model = _M3PlainModel()
    model.runtime_hooks = hooks

    assert runtime_hooks_of(model) is hooks


def test_m3_instance_attribute_overrides_class_attribute():
    hooks = RuntimeHooks(skip_greedy_rng_upload=True)
    model = _M3ClassHooksModel()
    model.runtime_hooks = hooks

    assert runtime_hooks_of(model) is hooks


@pytest.mark.parametrize(
    "declared",
    [True, {"pack_step_inputs": True}, MsaRuntimePolicy(), "RuntimeHooks()"],
    ids=["bool", "dict", "msa_policy", "str"],
)
def test_m3_hooks_of_the_wrong_type_raise(declared):
    model = _M3PlainModel()
    model.runtime_hooks = declared

    with pytest.raises(TypeError, match=r"_M3PlainModel\.runtime_hooks must be a RuntimeHooks"):
        runtime_hooks_of(model)


def test_m3_hooks_are_immutable_once_declared():
    hooks = RuntimeHooks()

    with pytest.raises(dataclasses.FrozenInstanceError):
        hooks.pack_step_inputs = True
    with pytest.raises(dataclasses.FrozenInstanceError):
        hooks.msa.reuse_pool_views = True


@pytest.mark.parametrize(
    "hooks, skips",
    [
        (RuntimeHooks(), False),
        (RuntimeHooks(pack_step_inputs=True, skip_greedy_rng_upload=True), False),
        (RuntimeHooks(skip_unchanged_h2d=True), True),
        (RuntimeHooks(msa=MsaRuntimePolicy(skip_unchanged_block_offsets=True)), True),
        (RuntimeHooks(qsa=QsaRuntimePolicy(steady_decode=True)), True),
    ],
    ids=[
        "default",
        "no_skip_of_metadata",
        "h2d_skip",
        "msa_block_offset_skip",
        "qsa_steady_decode_skip",
    ],
)
def test_m3_every_metadata_upload_skip_asks_for_private_metadata_buffers(hooks, skips):
    assert hooks.skips_unchanged_metadata_uploads is skips


def test_cold_page_codec_reused_and_respects_config_precedence(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import _util

    codec_calls = []
    sentinel_model_codec = object()
    sentinel_cfg_codec = object()

    def make_model_codec(kv_cfg):
        codec_calls.append(kv_cfg)
        return sentinel_model_codec

    model = types.SimpleNamespace(runtime_hooks=RuntimeHooks(cold_page_codec=make_model_codec))
    creator = object.__new__(_util.KvCacheCreator)
    creator._model_engine = types.SimpleNamespace(model=model)
    creator._llm_args = types.SimpleNamespace(kv_cache_compression_config=None)
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False

    est_cfg, real_cfg = object(), object()
    first = creator._create_kv_cache_compression_manager(est_cfg)
    second = creator._create_kv_cache_compression_manager(real_cfg)
    assert first is sentinel_model_codec
    assert second is sentinel_model_codec
    assert codec_calls == [est_cfg]

    model.runtime_hooks = object()
    with pytest.raises(TypeError, match="runtime_hooks must be a RuntimeHooks"):
        creator._create_kv_cache_compression_manager(real_cfg)

    # Explicit configuration bypasses even an invalid model declaration.
    cfg_calls = []
    monkeypatch.setattr(
        _util,
        "create_kv_cache_compression_manager",
        lambda cfg, **kw: cfg_calls.append((cfg, kw)) or sentinel_cfg_codec,
    )
    explicit_cfg = types.SimpleNamespace(algorithm="quantization_for_cold_page")
    creator._llm_args = types.SimpleNamespace(kv_cache_compression_config=explicit_cfg)
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    got = creator._create_kv_cache_compression_manager(real_cfg)
    assert got is sentinel_cfg_codec
    assert len(cfg_calls) == 1 and cfg_calls[0][0] is explicit_cfg
    assert codec_calls == [est_cfg]


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("max(1, self.runtime_hooks.first_content_emit_iters)", 1),
        ("max(1, unknown)", _UNKNOWN),
        ("self.first_content_emit_iters > 1", False),
        ("self.first_content_emit_iters >= 1", True),
        ("unknown > self.first_content_emit_iters", _UNKNOWN),
    ],
)
def test_integer_hook_policy_is_decided_only_from_known_values(expression, expected):
    walk = _AllOffWalk("sample.py")
    assert walk.value(ast.parse(expression, mode="eval").body, {}) is expected


@pytest.mark.cpu_only
def test_cold_page_codec_receives_unstripped_kv_cache_config(monkeypatch):
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    seen_cfgs = []
    sentinel_provider = object()

    def _codec(cfg):
        seen_cfgs.append(cfg)
        return sentinel_provider

    creator = object.__new__(KvCacheCreator)
    unstripped = SimpleNamespace(host_cache_size=1 << 20)
    stripped = SimpleNamespace(host_cache_size=None)
    creator._kv_cache_config = unstripped
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=None)
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(runtime_hooks=RuntimeHooks(cold_page_codec=_codec))
    )
    p1 = creator._create_kv_cache_compression_manager(stripped)
    p2 = creator._create_kv_cache_compression_manager(unstripped)
    assert p1 is sentinel_provider and p2 is sentinel_provider
    assert seen_cfgs == [unstripped]


# ---------------------------------------------------------------------------------------------
# Opt-ins the engine reads from RuntimeHooks
# ---------------------------------------------------------------------------------------------


def test_extra_prefill_capture_buckets_extend_a_breakable_list():
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import apply_prefill_capture_hooks

    today = list(range(256, 4097, 256))
    grid = (5120, 6144, 8192, 12287, 12288, 16384)
    hooks = RuntimeHooks(prefill_capture_extra_num_tokens=grid)
    final, added, dropped = apply_prefill_capture_hooks(
        today, hooks, max_num_tokens=16384, breakable=True
    )
    assert final == today + list(grid) and added == list(grid) and dropped == []
    # Above the capturable ceiling they are left out; a configured bucket is not re-added.
    final, added, _ = apply_prefill_capture_hooks(
        today + [8192], hooks, max_num_tokens=12288, breakable=True
    )
    assert final == sorted(set(today) | {b for b in grid if b <= 12288})
    assert 8192 not in added and max(added) == 12288


def test_extra_prefill_capture_buckets_need_the_min_top_and_obey_the_cap():
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import apply_prefill_capture_hooks

    short = [256, 512, 1024]
    hooks = RuntimeHooks(
        prefill_capture_extra_num_tokens=(4096, 8192), prefill_capture_extra_min_top=2048
    )
    # A list that tops out below the minimum top gets no extra bucket.
    final, added, dropped = apply_prefill_capture_hooks(
        short, hooks, max_num_tokens=16384, breakable=True
    )
    assert (final, added, dropped) == (short, [], [])
    # The cap removes configured and added buckets alike.
    capped = RuntimeHooks(
        prefill_capture_extra_num_tokens=(4096, 8192), prefill_capture_max_num_tokens=4096
    )
    final, added, dropped = apply_prefill_capture_hooks(
        [1024, 2048, 6144], capped, max_num_tokens=16384, breakable=True
    )
    assert final == [1024, 2048, 4096]
    assert added == [4096]
    assert dropped == [6144, 8192]


def test_releasing_the_graphs_calls_the_release_hook_after_clearing_them():
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs

    events = []
    model = types.SimpleNamespace(
        runtime_hooks=RuntimeHooks(prefill_graphs_released=lambda m: events.append(("hook", m)))
    )
    graphs = types.SimpleNamespace(
        model=model,
        cuda_graph_runner=types.SimpleNamespace(clear=lambda **kwargs: events.append("decode")),
        breakable_cuda_graph_runner=types.SimpleNamespace(
            clear=lambda **kwargs: events.append("prefill")
        ),
        _release_metadata_graph_arenas=lambda: events.append("arenas"),
    )
    DecoderCudaGraphs.release(graphs)
    assert events == ["decode", "prefill", ("hook", model), "arenas"]


@pytest.mark.parametrize(
    "waiting, states, held",
    [(["gen", "gen"], [False], False), (["gen", "ctx"], [], True), (["gen"], [True], True)],
)
def test_ctx_batch_wait_skip_holds_waiting_or_active_context_work(
    monkeypatch, waiting, states, held
):
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(
        py_executor, "RequestType", types.SimpleNamespace(REQUEST_TYPE_GENERATION_ONLY="gen")
    )
    executor = object.__new__(py_executor.PyExecutor)
    executor.waiting_queue = [
        types.SimpleNamespace(request=types.SimpleNamespace(request_type=t)) for t in waiting
    ]
    executor.active_requests = [types.SimpleNamespace(is_context_init_state=s) for s in states]
    assert executor._holds_context_work() is held
