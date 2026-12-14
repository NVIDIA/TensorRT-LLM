# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die_logits decode graph variant on the dep16 / tep8 DSA backend and metadata (CPU).

``RubinDSABackend`` appends the variant to the engine's with two locality domains; the metadata
of a graph holds its value and leaves every other variant to the engine's metadata; a graph of
value 1 refreshes its homes in ``prepare``.
"""

import importlib
import importlib.util
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["."]
from _rubin_dsa_metadata_util import bare  # noqa: E402

# The family's DSA modules import its kernels, which need the CuTe DSL.
pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("cutlass") is None, reason="this environment lacks cutlass"
    ),
    pytest.mark.cpu_only,
]

_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention"


def _module(name: str):
    return importlib.import_module(f"{_PKG}.{name}")


@pytest.mark.parametrize("num_domains", [1, 2])
def test_backend_appends_the_variant_with_two_locality_domains(monkeypatch, num_domains):
    backend = _module("rubin_dsa_backend")
    engine = SimpleNamespace(name="engine")
    monkeypatch.setattr(
        backend.DSATrtllmAttention,
        "decode_graph_variants",
        classmethod(lambda cls, **kwargs: [engine]),
    )
    manager = SimpleNamespace(num_locality_domains=num_domains, max_seq_len=1 << 18)
    variants = backend.RubinDSABackend.decode_graph_variants(
        kv_cache_manager=manager, model=None, mapping=None, sm_count_fn=lambda: 0
    )
    assert [v.name for v in variants] == ["engine", "die_logits"][:num_domains]


class _Stop(Exception):
    """Ends ``prepare`` past the part under test."""


def _stop(*args):
    raise _Stop


def _metadata(die_logits_graph=None, **attrs):
    metadata = _module("rubin_dsa_metadata")
    return bare(
        metadata.RubinDSAMetadata,
        fp4_mla_state=None,
        die_logits_graph=die_logits_graph,
        die_home=None,
        **attrs,
    )


def test_metadata_serves_the_die_logits_variant():
    md = _metadata()
    assert md.decode_graph_variant("die_logits") is None
    md.set_decode_graph_variant("die_logits", 1)
    assert md.decode_graph_variant("die_logits") == 1
    assert md.decode_graph_variant("kv_regime") is None
    with pytest.raises(ValueError):
        md.set_decode_graph_variant("kv_regime", 1)


@pytest.mark.parametrize("value, refreshed", [(None, False), (0, False), (1, True)])
def test_prepare_refreshes_the_homes_of_a_die_aware_graph(monkeypatch, value, refreshed):
    """Only the metadata of a value-1 graph writes its homes in ``prepare``, which runs before
    every replay; the test stops ``prepare`` at the KV lengths, past that point."""
    metadata = _module("rubin_dsa_metadata")
    md = _metadata(
        value,
        enable_helix=True,
        kv_cache_params=SimpleNamespace(use_cache=True, num_cached_tokens_per_seq=[1]),
        _validate_ragged_verification=lambda: None,
        _invalidate_pool_view_cache=lambda: None,
        _helix_local_kv_lens=_stop,
    )
    calls = []
    monkeypatch.setattr(metadata.TrtllmAttentionMetadata, "prepare", lambda self: None)
    monkeypatch.setattr(metadata, "prepare_generation_placeholder_rows", lambda md: None)
    monkeypatch.setattr(metadata, "prepare_die_home", calls.append)
    with pytest.raises(_Stop):
        md.prepare()
    assert calls == ([md] if refreshed else [])
