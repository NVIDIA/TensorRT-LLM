# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the FP8 KV bundle of Hopper: only a target that declares FP8 pages binds it,
and every bundle entry takes the calls the indexer makes with the plain ops' signatures."""

from __future__ import annotations

import dataclasses
import inspect
from functools import partial

import pytest

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import fp8_kv_variants_sm90 as v
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import Fp8KvOps
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_key_store_fp8 import (
    index_key_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_fp8 import (
    index_scores_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_fp8 import (
    qsa_paged_kv_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_fp8 import (
    qsa_paged_sparse_gqa_fp8,
)

pytestmark = pytest.mark.cpu_only

_DEFAULT = Fp8KvOps(
    kv_store=qsa_paged_kv_store_fp8,
    index_store=index_key_store_fp8,
    index_scores=index_scores_fp8,
    sparse_gqa=qsa_paged_sparse_gqa_fp8,
)
_BUNDLES = {"fast": v.SM90_FP8_KV_OPS_FAST}
#: The calls the indexer makes, by entry: positional arity and keywords (indexer.py).
_CALLS = {
    "kv_store": (9, ()),
    "index_store": (6, ()),
    "index_scores": (11, ()),
    "sparse_gqa": (9, ("batch_invariant",)),
}


def test_only_the_declaring_target_binds_fp8_ops() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        ShortcutMxfp8Sm90ForCausalLM,
        ShortcutMxfp8Sm90Tp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90ForCausalLM,
    )
    from tensorrt_llm.quantization.mode import QuantAlgo

    assert decoder.ShortcutDecoder.fp8_kv_ops is None
    assert decoder.Sm90ShortcutDecoder.fp8_kv_ops is None
    for target in (ShortcutBf16Sm90ForCausalLM, ShortcutNvfp4Sm90ForCausalLM):
        assert target.decoder_cls.fp8_kv_ops is None, target.__name__
        assert QuantAlgo.FP8 not in target.kv_cache_quant_algos, target.__name__
    # The SM90 MXFP8 decoders bind the FP8 kernels; only the TP4 class declares FP8 pages.
    for target in (ShortcutMxfp8Sm90ForCausalLM, ShortcutMxfp8Sm90Tp4ForCausalLM):
        assert target.decoder_cls.fp8_kv_ops is v.SM90_FP8_KV_OPS_FAST, target.__name__
    assert QuantAlgo.FP8 not in ShortcutMxfp8Sm90ForCausalLM.kv_cache_quant_algos
    assert ShortcutMxfp8Sm90Tp4ForCausalLM.kv_cache_quant_algos == frozenset({QuantAlgo.FP8})


@pytest.mark.parametrize("name", sorted(_BUNDLES))
def test_bundle_entries_take_the_indexer_calls(name: str) -> None:
    bundle = _BUNDLES[name]
    for field in dataclasses.fields(Fp8KvOps):
        entry, default = getattr(bundle, field.name), getattr(_DEFAULT, field.name)
        op = entry.func if isinstance(entry, partial) else entry
        assert op is default, f"{name}.{field.name} wraps another op"
        # A bundle only fixes keyword-only constants, so the indexer's call binds unchanged.
        fixed = entry.keywords if isinstance(entry, partial) else {}
        assert not getattr(entry, "args", ())
        params = inspect.signature(default).parameters
        assert all(params[k].kind is inspect.Parameter.KEYWORD_ONLY for k in fixed)
        arity, keywords = _CALLS[field.name]
        inspect.signature(entry).bind(*range(arity), **dict.fromkeys(keywords, False))


def test_the_fast_bundle_fixes_no_lossy_constant() -> None:
    for field in dataclasses.fields(Fp8KvOps):
        entry = getattr(v.SM90_FP8_KV_OPS_FAST, field.name)
        assert not getattr(entry, "keywords", {}).get("q_fp8", False), field.name
