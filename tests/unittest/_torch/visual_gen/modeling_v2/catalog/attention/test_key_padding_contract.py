# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import inspect
import pkgutil
from pathlib import Path

import pytest

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog import attention as catalog_attention
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
    AttentionOpWrapper,
    KeyPadding,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.trtllm_attention import (
    H3TrtllmAttention,
)
from tensorrt_llm.visual_gen.args import QuantAttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

pytestmark = pytest.mark.cpu_only

# Non-attention helpers co-located under catalog/attention/.
_NON_ATTENTION_OPS = frozenset({"SolPredictor", "VcTokenPermutation"})


def _discover_catalog_attention_ops() -> list[type[OpWrapper]]:
    pkg_dir = Path(catalog_attention.__file__).parent
    ops: list[type[OpWrapper]] = []
    seen: set[type[OpWrapper]] = set()
    for module_info in sorted(pkgutil.iter_modules([str(pkg_dir)]), key=lambda item: item.name):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{catalog_attention.__name__}.{module_info.name}")
        for obj in vars(module).values():
            if (
                isinstance(obj, type)
                and issubclass(obj, OpWrapper)
                and obj not in (OpWrapper, AttentionOpWrapper)
                and obj.__module__ == module.__name__
                and obj not in seen
            ):
                seen.add(obj)
                ops.append(obj)
    return ops


def test_every_catalog_attention_op_declares_keyword_only_key_padding() -> None:
    ops = _discover_catalog_attention_ops()
    attention_ops = [op for op in ops if op.__name__ not in _NON_ATTENTION_OPS]
    assert attention_ops, "Expected at least one catalog attention op"

    for op_cls in attention_ops:
        assert issubclass(op_cls, AttentionOpWrapper), (
            f"{op_cls.__module__}.{op_cls.__name__} must inherit AttentionOpWrapper"
        )
        sig = inspect.signature(op_cls.key_padding)
        params = [p for name, p in sig.parameters.items() if name != "self"]
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params), (
            f"{op_cls.__name__}.key_padding must use keyword-only parameters, got {sig}"
        )
        assert all(p.default is not inspect.Parameter.empty for p in params), (
            f"{op_cls.__name__}.key_padding parameters must all be optional, got {sig}"
        )
        instance = op_cls()
        assert isinstance(instance.key_padding(), KeyPadding)
        assert isinstance(
            instance.key_padding(qk_dtype=None, v_dtype=None, is_causal=False),
            KeyPadding,
        )


def test_h3_trtllm_attention_key_padding_contract() -> None:
    sig = inspect.signature(H3TrtllmAttention.key_padding)
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in sig.parameters.values())
    assert H3TrtllmAttention.key_padding() is KeyPadding.HOST_PREFIX
    assert (
        H3TrtllmAttention.key_padding(sparse_config=SolAttentionConfig(tau=0.5))
        is KeyPadding.HOST_PREFIX
    )
    assert (
        H3TrtllmAttention.key_padding(recipe=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"))
        is KeyPadding.NONE
    )
    assert (
        H3TrtllmAttention.key_padding(
            sparse_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0)
        )
        is KeyPadding.NONE
    )
