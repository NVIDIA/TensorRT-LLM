# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_IDXQ_FOLD and DEP_OWNT_UJOIN wiring on the MiniMax-M3.1 DEP target, CPU only (streams and kernels mocked).

- The install needs the producer's direct NVFP4 index-K pages and arms the reader's request split with the fold.
- The attention core runs main's path without an armed fold; with one it arms the fold around the indexer, launches the
  producer after the forked read, attends with the producer's q and joins the side stream before the call (or hands
  it to the call through the join hook, which must take it); an untaken fold raises.
- The decode call's deferred join: one pending join at a time, taken once; off without the OWN-T join argument.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        idxk_nvfp4,
        idxq_fold,
        lc2_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _restore():
    yield
    idxk_nvfp4.set_idxq_fold(False)
    idxk_nvfp4.set_idxq_fold_join(None)
    idxk_nvfp4.set_idxq_fold_stream_hook(None)
    nvfp4_index_k.set_request_split(False)
    nvfp4_index_k.disarm_decode_fold()
    lc2_decode.take_join()


def test_install_needs_the_direct_producer():
    assert idxq_fold.install(False) is False
    assert not idxk_nvfp4.idxq_fold() and not nvfp4_index_k.request_split_armed()
    assert idxq_fold.status(False).startswith("not installed")
    assert idxq_fold.install(True) is True
    assert idxk_nvfp4.idxq_fold() and nvfp4_index_k.request_split_armed()
    assert idxq_fold.status(True).startswith("on (producer on a side stream")


class _Stream:
    def __init__(self):
        self.waited = []

    def wait_stream(self, other):
        self.waited.append(other)


class _Q:
    """A producer q: flatten / slicing / record_stream are all the attention core does with it."""

    def __init__(self):
        self.recorded = []

    def record_stream(self, stream):
        self.recorded.append(stream)

    def flatten(self, dim):
        return self

    def __getitem__(self, key):
        return ("producer q", key)


class _Fold:
    def __init__(self):
        self.side = _Stream()
        self.forked = False
        self.q = _Q()

    def launch_producer(self):
        return self.q, None


class _Attn:
    def __init__(self, take=True):
        self.take = take
        self.calls = []

    def run_indexer(self, idx_q, idx_k, attn_metadata, idx_k_prewritten):
        fold = nvfp4_index_k._DECODE_FOLD
        if self.take and fold is not None:
            fold.forked = True
            nvfp4_index_k._DECODE_FOLD = None
        return "topk"

    def forward(self, q, k, v, attn_metadata, forward_args):
        self.calls.append((q, forward_args.sparse_backend_args.topk_indices))


def _layer(attn, fold=None):
    layer = types.SimpleNamespace(
        attn=attn,
        is_sparse_attention_layer=True,
        main_kv_is_nvfp4=True,
        layer_idx=3,
        qkv_proj=types.SimpleNamespace(inv_kv_scales=1.0, kv_scales=1.0),
        main_calls=[],
    )
    layer._dep_main_msa_attention_core = lambda *args: layer.main_calls.append(args) or "main"
    if fold is not None:
        layer._idxq_fold_pending = fold
    return layer


@pytest.fixture
def main_stream(monkeypatch):
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    return stream


def _core(layer, q):
    return idxk_nvfp4._msa_attention_core(layer, q, None, None, "idx_q", None, None, "out")


def test_attention_core_without_a_fold_runs_main():
    layer = _layer(_Attn())
    assert _core(layer, torch.zeros(2, 4)) == "main" and len(layer.main_calls) == 1


def test_attention_core_with_a_fold_joins_before_the_call(main_stream):
    fold, attn = _Fold(), _Attn()
    layer = _layer(attn, fold)
    q = torch.zeros(16, 4)
    assert _core(layer, q) == "out"
    assert "_idxq_fold_pending" not in layer.__dict__ and not layer.main_calls
    assert main_stream.waited == [fold.side] and fold.q.recorded == [main_stream]
    assert attn.calls == [(("producer q", slice(None, 16)), "topk")]
    assert nvfp4_index_k._DECODE_FOLD is None


def test_attention_core_hands_the_join_to_the_call(main_stream):
    deferred = []
    idxk_nvfp4.set_idxq_fold_join((lambda side: deferred.append(side) or True, lambda: None))
    fold = _Fold()
    _core(_layer(_Attn(), fold), torch.zeros(8, 4))
    assert deferred == [fold.side] and main_stream.waited == []
    # A join the call left untaken raises.
    idxk_nvfp4.set_idxq_fold_join((lambda side: True, lambda: object()))
    with pytest.raises(RuntimeError, match="did not take the deferred producer join"):
        _core(_layer(_Attn(), _Fold()), torch.zeros(8, 4))


def test_an_untaken_fold_raises(main_stream):
    with pytest.raises(RuntimeError, match="did not take the armed fold"):
        _core(_layer(_Attn(take=False), _Fold()), torch.zeros(8, 4))
    assert nvfp4_index_k._DECODE_FOLD is None


def test_deferred_join_once(monkeypatch):
    monkeypatch.setattr(lc2_decode, "_own_t_takes_join", lambda: True)
    side = object()
    assert lc2_decode.defer_join(side) is True
    with pytest.raises(RuntimeError, match="still pending"):
        lc2_decode.defer_join(object())
    assert lc2_decode.take_join() is side and lc2_decode.take_join() is None
    monkeypatch.setattr(lc2_decode, "_own_t_takes_join", lambda: False)
    assert lc2_decode.defer_join(side) is False and lc2_decode.take_join() is None
    assert lc2_decode.ujoin_status() == "off (the OWN-T op takes no join stream)"
    monkeypatch.setattr(lc2_decode, "_own_t_takes_join", lambda: True)
    assert lc2_decode.ujoin_status().startswith("on outside 32..48 rows")
