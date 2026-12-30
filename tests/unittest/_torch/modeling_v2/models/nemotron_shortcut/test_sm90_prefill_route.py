# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The recurrence a GDP prefill step runs on SM90 and SM100, and the mixer hook of each GDP step.

`gdp._recurrent_rows` first tries the cuDNN chunked kernel, which runs on SM100 and SM103. If the
kernel does not run, it runs the recurrence that the decoder binds (`gdp_prefill_recurrence`).
With no binding, it runs the ordered kernel if it can, else `_prefill` with `gdp_recurrent`. The
tests give the two support checks the answers of an SM90 or SM100 GPU, so they run on the CPU.
"""

from __future__ import annotations

import ast
import inspect
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest
import torch

#: The SM90 targets of this tree that bind `gdp_chunk_prefill` as their prefill recurrence. A
#: target that binds it adds its precision here, so that the test fails if the binding is lost.
#: A target outside the table also keeps the family prefill layout, `pack_substeps`.
_CHUNK_SM90_TARGETS: frozenset[str] = frozenset({"mxfp8"})

_PRECISIONS = ("bf16", "mxfp8", "nvfp4")
_HEADS, _M, _DK, _DV = 2, 3, 16, 8
_CONV = _HEADS * (_M * (_DV + _DK) + _DK)
_WIDTH = _HEADS * _DV + _CONV + (_M + 1) * _HEADS
# The answers of (supports_chunked_prefill, supports_ordered_prefill) for BF16 inputs and an FP32
# state pool: the cuDNN kernel runs on SM100 and SM103, the ordered kernel on every CUDA GPU.
_SM90 = (False, True)
_SM100 = (True, True)


def _sm90_targets() -> dict[str, type]:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        ShortcutMxfp8Sm90Tp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90ForCausalLM,
    )

    # The MXFP8 entry is the class with the chunked prefill. The family MXFP8 class binds the
    # family recurrence.
    return {
        "bf16": ShortcutBf16Sm90ForCausalLM.decoder_cls,
        "mxfp8": ShortcutMxfp8Sm90Tp4ForCausalLM.decoder_cls,
        "nvfp4": ShortcutNvfp4Sm90ForCausalLM.decoder_cls,
    }


def _sm10x_targets() -> dict[str, type]:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.modeling import (
        ShortcutBf16ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
        ShortcutMxfp8ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        ShortcutNvfp4ForCausalLM,
    )

    return {
        "bf16": ShortcutBf16ForCausalLM.decoder_cls,
        "mxfp8": ShortcutMxfp8ForCausalLM.decoder_cls,
        "nvfp4": ShortcutNvfp4ForCausalLM.decoder_cls,
    }


def _bind_chunk(cls: type) -> type:
    """`cls` with the prefill recurrence that an SM90 target binds to opt in."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
        gdp_chunk_prefill,
    )

    return type(f"{cls.__name__}Chunked", (cls,), {"gdp_prefill_recurrence": gdp_chunk_prefill})


def _unbound(cls: type) -> bool:
    """Whether a decoder of `cls` keeps the family prefill layout and recurrence."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import pack_substeps
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent

    core = object.__new__(cls)
    return core.gdp_prefill_pack is pack_substeps and core.gdp_prefill_recurrence is gdp_recurrent


def _core(cls: type) -> Any:
    """A decoder of `cls` with only the GDP geometry that `gdp.gdp_mixer` reads."""
    core = object.__new__(cls)
    geometry = dict(
        gdp_heads=_HEADS, m=_M, gdp_dk=_DK, gdp_dv=_DV, gdp_v=_HEADS * _DV, gdp_conv=_CONV
    )
    for name, value in geometry.items():
        setattr(core, name, value)
    core.gdp_eps, core.gdp_g_clamp_value, core.batch_invariant = 1e-5, 20.0, False
    return core


def _layer() -> dict[str, torch.Tensor]:
    return dict(
        gdp_conv=torch.zeros(_CONV, 4),
        gdp_a_log=torch.zeros(_HEADS),
        gdp_dt_bias=torch.zeros(_HEADS),
        gdp_norm=torch.ones(_HEADS * _DV),
    )


def _step(decodes: int) -> tuple[SimpleNamespace, torch.Tensor]:
    """Two context requests of 2 and 3 tokens, then `decodes` requests of one decode token."""
    lens = [2, 3] + [1] * decodes
    starts = torch.tensor([0, 2, 5])
    md = SimpleNamespace(
        num_contexts=2,
        num_ctx_tokens=5,
        seq_lens=torch.tensor(lens),
        mamba_metadata=SimpleNamespace(
            state_indices=torch.arange(len(lens), dtype=torch.int32).flip(0),
            query_start_loc=starts.int(),
            query_start_loc_long=starts,
            has_initial_states=torch.tensor([False, True]),
            use_initial_states=True,
        ),
        kv_cache_manager=SimpleNamespace(
            mamba_layer_cache=lambda _: SimpleNamespace(
                conv=torch.zeros(len(lens), _CONV, 3),
                temporal=torch.zeros(len(lens), _HEADS, _DV, _DK),
            )
        ),
    )
    return md, torch.randn(sum(lens), _WIDTH).bfloat16()


class _Paths:
    """Replaces the GPU kernels of `gdp._recurrent_rows` and records the prefill path it takes.

    A prefill path outside `allowed` raises. A recorded `_prefill` keeps its keyword arguments,
    which name the bound layout and recurrence. With `real_prefill`, `_prefill` runs as is.
    """

    _PREFILL_PATHS = ("gdp_chunked_prefill", "gdp_ordered_prefill", "_prefill")

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        gpu: tuple[bool, bool],
        allowed: set[str],
        *,
        real_prefill: bool = False,
    ) -> None:
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp

        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.decoded: list[int] = []
        chunked, ordered = gpu
        monkeypatch.setattr(gdp, "supports_chunked_prefill", lambda *args, **kwargs: chunked)
        monkeypatch.setattr(gdp, "supports_ordered_prefill", lambda *args: ordered)
        for name in self._PREFILL_PATHS:
            if name in allowed:
                monkeypatch.setattr(gdp, name, self._record(name))
            elif not (real_prefill and name == "_prefill"):
                monkeypatch.setattr(gdp, name, self._refuse(name))
        monkeypatch.setattr(gdp, "fast_causal_conv1d_fwd", lambda *args, **kwargs: False)
        monkeypatch.setattr(gdp, "causal_conv_prefill", lambda x, *args: args[-1].copy_(x))
        monkeypatch.setattr(gdp, "causal_conv_update", lambda *args: None)
        monkeypatch.setattr(gdp, "gdp_decode", self._decode)
        monkeypatch.setattr(
            gdp, "gdp_gated_rmsnorm", lambda x, z, weight, eps, out=None: z.new_zeros(z.shape)
        )
        self.mixer = gdp.gdp_mixer

    def _record(self, name: str) -> Any:
        def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args: Any, **kwargs: Any):
            self.calls.append((name, kwargs))
            return v.new_zeros(v.shape[0], v.shape[2], v.shape[3])

        return run

    @staticmethod
    def _refuse(name: str) -> Any:
        def run(*args: Any, **kwargs: Any) -> None:
            raise AssertionError(f"the prefill step ran {name}")

        return run

    def _decode(self, *args: Any) -> None:
        # gdp_decode writes the decode rows' output in place, its eighth argument.
        self.decoded.append(args[7].shape[0])
        args[7].zero_()

    def run(self, cls: type, decodes: int) -> torch.Tensor:
        md, projection = _step(decodes)
        out = self.mixer(_core(cls), _layer(), projection, md, 0, projection=projection)
        assert out.shape == (projection.shape[0], _HEADS * _DV)
        assert self.decoded == [decodes] * bool(decodes)
        return out


@pytest.mark.cpu_only
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_sm90_target_declares_its_prefill_recurrence(precision: str) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import pack_substeps
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
        gdp_chunk_prefill,
    )

    bound = object.__new__(_sm90_targets()[precision]).gdp_prefill_recurrence
    expected = gdp_chunk_prefill if precision in _CHUNK_SM90_TARGETS else gdp_recurrent
    assert bound is expected, (precision, bound)
    if precision not in _CHUNK_SM90_TARGETS:
        # A layout bound without the chunk recurrence runs `_prefill` instead of the ordered kernel.
        layout = object.__new__(_sm90_targets()[precision]).gdp_prefill_pack
        assert layout is pack_substeps, (precision, layout)


@pytest.mark.cpu_only
@pytest.mark.parametrize("decodes", (0, 1), ids=("prefill", "mixed"))
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_sm90_step_runs_the_bound_chunk_recurrence(
    monkeypatch: pytest.MonkeyPatch, precision: str, decodes: int
) -> None:
    """Neither the cuDNN kernel, the ordered kernel nor `gdp_recurrent` runs the prefill rows."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
        gdp_chunk_prefill,
    )

    cls = _bind_chunk(_sm90_targets()[precision])
    paths = _Paths(monkeypatch, _SM90, allowed={"_prefill"})
    paths.run(cls, decodes)
    [(name, kwargs)] = paths.calls
    assert name == "_prefill" and kwargs["recurrence"] is gdp_chunk_prefill
    assert kwargs["pack"] is object.__new__(cls).gdp_prefill_pack


@pytest.mark.cpu_only
@pytest.mark.parametrize("decodes", (0, 1), ids=("prefill", "mixed"))
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_sm90_step_feeds_the_bound_recurrence(
    monkeypatch: pytest.MonkeyPatch, precision: str, decodes: int
) -> None:
    """The real `_prefill` calls the bound recurrence once, on the packed context rows."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import pack_substeps

    read: list[dict[str, torch.Tensor]] = []

    def recurrence(**kwargs: torch.Tensor) -> torch.Tensor:
        read.append(kwargs)
        return torch.zeros_like(kwargs["v"])

    # The PyTorch layout, because a bound SM90 layout kernel does not run on the CPU.
    bindings = dict(
        gdp_prefill_pack=staticmethod(pack_substeps),
        gdp_prefill_recurrence=staticmethod(recurrence),
    )
    cls = type("Bound", (_sm90_targets()[precision],), bindings)
    _Paths(monkeypatch, _SM90, allowed=set(), real_prefill=True).run(cls, decodes)
    [kwargs] = read
    assert kwargs["v"].shape == (1, 5 * _M, _HEADS, _DV)
    assert kwargs["cu_seqlens"].tolist() == [0, 2 * _M, 5 * _M]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "gpu, path",
    (
        ((True, True), "gdp_chunked_prefill"),
        ((False, True), "gdp_ordered_prefill"),
        ((False, False), "_prefill"),
    ),
    ids=("cudnn_chunked", "ordered", "recurrent"),
)
@pytest.mark.parametrize("decodes", (0, 1), ids=("prefill", "mixed"))
def test_unbound_decoders_keep_the_family_prefill_order(
    monkeypatch: pytest.MonkeyPatch, gpu: tuple[bool, bool], path: str, decodes: int
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
        ShortcutDecoder,
        Sm90ShortcutDecoder,
    )

    unbound = [cls for cls in _sm90_targets().values() if _unbound(cls)]
    for cls in (ShortcutDecoder, Sm90ShortcutDecoder, *unbound, *_sm10x_targets().values()):
        paths = _Paths(monkeypatch, gpu, allowed={path})
        paths.run(cls, decodes)
        [(name, kwargs)] = paths.calls
        assert name == path, cls.__name__
        if path == "_prefill":
            # The family `_prefill` with its own layout and `gdp_recurrent`.
            assert kwargs == {"prepared_state": False}, cls.__name__


@pytest.mark.cpu_only
@pytest.mark.parametrize("decodes", (0, 1), ids=("prefill", "mixed"))
def test_sm100_step_keeps_the_cudnn_chunked_kernel(
    monkeypatch: pytest.MonkeyPatch, decodes: int
) -> None:
    """A prefill recurrence binding has no effect where the cuDNN chunked kernel runs."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder

    blackwell = tuple(_sm10x_targets().values())
    for cls in blackwell:
        assert _unbound(cls), cls.__name__
    for cls in (*blackwell, _bind_chunk(Sm90ShortcutDecoder)):
        paths = _Paths(monkeypatch, _SM100, allowed={"gdp_chunked_prefill"})
        paths.run(cls, decodes)
        assert [name for name, _ in paths.calls] == ["gdp_chunked_prefill"], cls.__name__


@pytest.mark.cpu_only
def test_family_gdp_mixer_hook_forwards_to_gdp_mixer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The family `_gdp_mixer` calls `gdp_mixer` with the same arguments and returns its output."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder

    out = torch.zeros(2, 4)
    seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        decoder, "gdp_mixer", lambda *args, **kwargs: seen.append((args, kwargs)) or out
    )
    layer, x, md, step = {"gdp_in": None}, torch.ones(2, 3), object(), object()
    given = dict(projection=torch.ones(2, 5), out_buf=torch.empty(2, 4), x_q=object())
    for cls in (decoder.ShortcutDecoder, decoder.Sm90ShortcutDecoder, *_sm10x_targets().values()):
        core = object.__new__(cls)
        assert core._gdp_mixer(layer, x, md, 7, step, **given) is out, cls.__name__
        [(args, kwargs)] = seen
        assert len(args) == 5 and all(a is b for a, b in zip(args, (core, layer, x, md, 7)))
        assert kwargs.keys() == {"step", *given} and kwargs["step"] is step
        assert all(kwargs[name] is value for name, value in given.items())
        seen.clear()


@pytest.mark.cpu_only
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_breakable_graph_gdp_break_calls_the_target_mixer(precision: str) -> None:
    seen: list[tuple[Any, ...]] = []

    class Override(_sm90_targets()[precision]):
        def _gdp_mixer(self, p, x, md, layer_idx, step, *, projection=None, out_buf=None, x_q=None):
            seen.append((p, x, md, layer_idx, step, projection, out_buf, x_q))
            return out_buf.fill_(1.0)

    core = object.__new__(Override)
    core._init_bcg_state()
    layer, md, step = {"gdp_in": None}, object(), object()
    core._bcg_state = SimpleNamespace(live=3, md=md, gdp_step=step)
    core._layer_by_id = {5: layer}
    proj, out_buf = torch.randn(8, _WIDTH), torch.full((8, _HEADS * _DV), 9.0)
    core._bcg_gdp_break(5, proj, out_buf)
    [(p, x, got_md, layer_idx, got_step, projection, got_out, x_q)] = seen
    assert p is layer and got_md is md and got_step is step and layer_idx == 5 and x_q is None
    for view in (x, projection):
        assert view.data_ptr() == proj.data_ptr() and view.shape[0] == 3
    assert got_out.data_ptr() == out_buf.data_ptr() and got_out.shape[0] == 3
    assert torch.equal(out_buf[:3], torch.ones(3, _HEADS * _DV))
    assert torch.equal(out_buf[3:], torch.zeros(5, _HEADS * _DV))


def _references(source: str, name: str) -> list[str]:
    """The qualified names of the functions whose code reads `name` or an attribute `name`."""
    found: list[str] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        if (isinstance(node, ast.Name) and node.id == name) or (
            isinstance(node, ast.Attribute) and node.attr == name
        ):
            found.append(".".join(scope))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), ())
    return found


@pytest.mark.cpu_only
def test_family_steps_reach_gdp_mixer_only_through_the_hook() -> None:
    """Forward and the breakable-graph GDP break call `_gdp_mixer`, which a target can override."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import (
        decoder,
        gdp,
        gdp_replay,
        mtp,
    )

    direct = [
        (module.__name__.rsplit(".", 1)[-1], where)
        for module in (decoder, gdp, gdp_replay, mtp)
        for where in _references(inspect.getsource(module), "gdp_mixer")
    ]
    assert direct == [("decoder", "ShortcutDecoder._gdp_mixer")]
    hooked = Counter(_references(inspect.getsource(decoder), "_gdp_mixer"))
    assert hooked["_DecoderTarget.forward"] >= 1
    assert hooked["ShortcutDecoder._init_bcg_state._bcg_gdp_break"] == 1
