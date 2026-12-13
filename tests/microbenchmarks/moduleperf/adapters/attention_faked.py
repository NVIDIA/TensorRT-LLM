# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dispatch synthetic index plans through the V2 production attention machinery."""

from dataclasses import replace
from functools import partial
from typing import Any, Callable, ParamSpec, Sequence, TypeVar

from ..recipes.production.kimi_k31_attention import CompositionMismatch
from ..recipes.subgraph import ChainStage
from ..specs import RunContext, RunSpec
from .attention_module import AttentionModuleAdapter
from .base import InputPack, ModuleAdapterSkip, ModuleHandle

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _compatibility_call(fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    try:
        return fn(*args, **kwargs)
    except CompositionMismatch as exc:
        raise ModuleAdapterSkip(f"version_incompatible:CompositionMismatch: {exc}") from exc


class AttentionFakedAdapter(AttentionModuleAdapter):
    """Dispatch ``impl=v2_faked`` rows to the family's controlled-index recipe."""

    name = "attention_faked"
    impl = "v2_faked"

    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        return _compatibility_call(super().build, run, ctx)

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        return _compatibility_call(super().make_inputs, run, handle, ctx)

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        return partial(_compatibility_call, _compatibility_call(super().run, handle, inputs))

    def stage_callables(self, handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
        return tuple(
            replace(stage, call=partial(_compatibility_call, stage.call))
            for stage in _compatibility_call(super().stage_callables, handle, inputs)
        )
