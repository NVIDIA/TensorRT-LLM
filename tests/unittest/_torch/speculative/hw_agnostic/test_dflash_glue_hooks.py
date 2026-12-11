# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The speculative workers' model-installed hooks: off by default, taken when
installed, and the stock lines whenever an installed hook declines."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_dflash
from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.cpu_only

_WORKER_HOOKS = (
    "enable_attention_pdl",
    "enable_block_attention",
    "enable_draft_logits_gather_op",
    "enable_fused_ar_norm",
    "enable_fused_ar_norm_op",
    "enable_fused_block_refresh",
    "enable_fused_ctx_advance",
    "enable_fused_ctx_store",
    "enable_fused_drafter_inputs",
    "enable_fused_forward_indices",
    "enable_fused_kv_rewind",
    "enable_fused_prep_fold",
    "enable_fused_qk_norm_rope",
    "enable_fused_qk_norm_rope_append",
    "enable_fused_qkv_norm_rope_append",
    "enable_lean_glue",
    "enable_full_slot_arena",
)

_DRAFT_HOOKS = (
    ("enable_fused_forward_indices", "_dflash_fused_indices"),
    ("enable_fused_qk_norm_rope", "_dflash_fused_qk_norm_rope"),
    ("enable_fused_qk_norm_rope_append", "_dflash_fused_qk_norm_rope_append"),
    ("enable_fused_qkv_norm_rope_append", "_dflash_fused_qkv_norm_rope_append"),
    ("enable_block_attention", "_dflash_block_attention"),
)


def _worker(cls=DFlashWorker):
    worker = object.__new__(cls)
    # The hook state __init__ sets, without the rest of the worker.
    worker._lean_glue = False
    worker._lean_aranges = {}
    worker._fused_ctx_store = None
    worker._fused_block_refresh = None
    worker._fused_drafter_inputs = None
    worker._fused_ctx_advance = None
    worker._fused_prep_fold = None
    worker._fused_kv_rewind = None
    return worker


def _draft_model():
    return SimpleNamespace(
        _dflash_lean_glue=False,
        _dflash_fused_indices=None,
        _dflash_fused_qk_norm_rope=None,
        _dflash_fused_qk_norm_rope_append=None,
        _dflash_fused_qkv_norm_rope_append=None,
        _dflash_attn_pdl=False,
        _dflash_block_attention=None,
        _dflash_fused_ar_norm=False,
        _dflash_fused_ar_norm_op=None,
    )


@pytest.mark.parametrize("cls", [DFlashWorker, DSparkWorker])
def test_worker_carries_every_hook(cls):
    missing = [name for name in _WORKER_HOOKS if not hasattr(cls, name)]
    assert not missing


@pytest.mark.parametrize(("hook", "attr"), _DRAFT_HOOKS)
def test_draft_model_hooks_install_and_remove(hook, attr):
    draft = _draft_model()
    fn = object()
    assert getattr(_worker(), hook)(draft, fn) is True
    assert getattr(draft, attr) is fn
    assert getattr(_worker(), hook)(draft, None) is False
    assert getattr(draft, attr) is None


@pytest.mark.parametrize(("hook", "_attr"), _DRAFT_HOOKS)
def test_draft_model_hooks_refuse_a_drafter_without_them(hook, _attr):
    assert getattr(_worker(), hook)(SimpleNamespace(), object()) is False


def test_attention_pdl_and_lean_glue_reach_the_draft_model():
    worker, draft = _worker(), _draft_model()
    assert worker.enable_attention_pdl(draft, True) is True
    assert draft._dflash_attn_pdl is True
    worker.enable_lean_glue(draft, True)
    assert worker._lean_glue and draft._dflash_lean_glue


def test_fused_ar_norm_op_needs_the_fused_ar_norm():
    draft = _draft_model()
    assert _worker().enable_fused_ar_norm_op(draft, object()) is False
    assert draft._dflash_fused_ar_norm_op is None
    draft._dflash_fused_ar_norm = True
    op = object()
    assert _worker().enable_fused_ar_norm_op(draft, op) is True
    assert draft._dflash_fused_ar_norm_op is op


def test_fused_ar_norm_stays_off_without_a_tp_group():
    worker, draft = _worker(), _draft_model()
    worker.mapping = SimpleNamespace(tp_size=1)
    draft.model = SimpleNamespace(layers=[object()])
    assert worker.enable_fused_ar_norm(draft, True) is False
    assert draft._dflash_fused_ar_norm is False


@pytest.mark.parametrize(
    "hook",
    [
        "enable_fused_ctx_store",
        "enable_fused_ctx_advance",
        "enable_fused_prep_fold",
        "enable_fused_drafter_inputs",
        "enable_fused_kv_rewind",
        "enable_fused_block_refresh",
    ],
)
def test_worker_hooks_report_whether_installed(hook):
    worker = _worker()
    assert getattr(worker, hook)(lambda *a, **k: None) is True
    assert getattr(worker, hook)(None) is False


def _metadata(kv_lens):
    return SimpleNamespace(kv_lens_cuda=kv_lens, update_for_spec_dec=lambda: None)


def test_kv_rewind_takes_the_fused_bookkeeping():
    worker = _worker()
    kv_lens = torch.tensor([5, 7, 9])
    amount = torch.tensor([0, -2])
    seen = {}

    def rewind(num_accepted, lens, nc, bs):
        seen["args"] = (nc, bs)
        lens[nc:bs] += 1
        return amount

    worker.enable_fused_kv_rewind(rewind)
    worker._prepare_kv_for_draft_forward(_metadata(kv_lens), torch.tensor([1, 1, 3]), 1, 3)
    assert seen["args"] == (1, 3)
    assert worker._kv_rewind_amount is amount
    assert kv_lens.tolist() == [5, 8, 10]


def test_kv_rewind_keeps_the_stock_lines_when_declined():
    worker = _worker()
    kv_lens = torch.tensor([5, 7, 9])
    worker.enable_fused_kv_rewind(lambda *args: None)
    worker._prepare_kv_for_draft_forward(_metadata(kv_lens), torch.tensor([1, 1, 3]), 1, 3)
    assert worker._kv_rewind_amount.tolist() == [0, -2]
    assert kv_lens.tolist() == [5, 8, 10]


def test_block_refresh_takes_the_fused_refresh():
    worker = _worker()
    worker._ctx_block_tables = torch.zeros(2, 4, dtype=torch.int32)
    worker._ctx_block_counts = torch.zeros(2, dtype=torch.int64)
    worker._ctx_unified_cache = False
    worker._ctx_block_offset = 0
    worker._ctx_pool_idx = 0
    worker._ctx_block_divisor = 2
    src = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    seen = {}

    def refresh(offsets, pool_idx, num_seqs, divisor, tables, counts):
        seen["args"] = (offsets, pool_idx, num_seqs, divisor)
        return True

    worker.enable_fused_block_refresh(refresh)
    attn_metadata = SimpleNamespace(draft_kv_cache_block_offsets=src)
    assert worker._refresh_ctx_block_tables(attn_metadata, 2) is True
    assert seen["args"] == (src, 0, 2, 2)


def test_static_arange_is_cached_only_with_the_lean_glue(monkeypatch):
    calls = []
    real_arange = torch.arange

    def arange(*args, **kwargs):
        calls.append(args)
        kwargs["device"] = "cpu"
        return real_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", arange)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    worker = _worker()
    worker._static_arange(0, 3)
    worker._static_arange(0, 3)
    assert len(calls) == 2
    worker.enable_lean_glue(SimpleNamespace(), True)
    first = worker._static_arange(1, 4)
    assert worker._static_arange(1, 4) is first
    assert first.tolist() == [1, 2, 3]


def test_dspark_ancestral_predicate():
    worker = object.__new__(DSparkWorker)
    worker.spec_config = SimpleNamespace(use_ancestral_draft_sampling=False)
    draft = SimpleNamespace(has_markov_head=True)
    sampled = SimpleNamespace(
        wants_advanced_draft_sampling=True,
        advanced_sampling_mode=AdvancedSamplingMode.NO_TOPK_NO_TOPP,
    )
    assert worker._samples_block_ancestrally(draft, sampled) is True
    filtered = SimpleNamespace(
        wants_advanced_draft_sampling=True,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
    )
    assert worker._samples_block_ancestrally(draft, filtered) is False
    worker.spec_config = SimpleNamespace(use_ancestral_draft_sampling=True)
    assert worker._samples_block_ancestrally(draft, filtered) is True
    assert worker._samples_block_ancestrally(SimpleNamespace(), filtered) is False
    scorer = SimpleNamespace(has_markov_head=True, lilicorr=object())
    assert worker._samples_block_ancestrally(scorer, filtered) is False


@pytest.fixture
def restore_overrides():
    yield
    interface.set_chain_speculative_sampling_override(None)
    interface.set_chain_speculative_sampling_slot_override(None)
    interface.set_padding_rows_fill_override(None)
    modeling_dflash.set_dflash_merge_future_override(None)
    modeling_dflash.arm_residual_clone(None)
    from tensorrt_llm._torch.speculative import dflash_later_key_merge

    dflash_later_key_merge._ARMED = False


def test_chain_speculative_sampling_override_is_taken(restore_overrides):
    result = (torch.zeros(1, 2, dtype=torch.int32), torch.ones(1, dtype=torch.int32))
    seen = []

    def override(*args):
        seen.append(len(args))
        return result

    interface.set_chain_speculative_sampling_override(override)
    probs = torch.zeros(1, 1, 4)
    out = interface.rejection_sampling_one_model(
        probs, torch.zeros(1, 1, dtype=torch.int32), probs, torch.zeros(1), torch.zeros(1)
    )
    assert out is result and seen == [5]


def _padding_metadata():
    return SimpleNamespace(
        batch_slot_ids=torch.tensor([0, 3, 9]), dummy_slot_row=9, is_ragged_verify=False
    )


def test_padding_rows_stock_fill_without_an_override():
    logits = torch.ones(4, 3)
    out = DFlashWorker._zero_padding_rows(logits, _padding_metadata(), 1, 3, 2)
    assert out is not logits
    assert out[:2].eq(1).all() and out[2:].eq(0).all()
    assert logits.eq(1).all()


def test_padding_rows_fill_override_is_taken(restore_overrides):
    seen = {}

    def fill(rows, is_padding, value, col0):
        seen["mask"] = is_padding.tolist()
        seen["value"] = (value, col0)
        rows[is_padding] = value
        return rows

    interface.set_padding_rows_fill_override(fill)
    logits = torch.ones(4, 3)
    out = DFlashWorker._zero_padding_rows(logits, _padding_metadata(), 1, 3, 2)
    assert out is logits
    assert seen["mask"] == [False, False, True, True]
    assert seen["value"] == (0.0, None)
    assert out[2:].eq(0).all() and out[:2].eq(1).all()


def test_padding_rows_fill_override_may_decline(restore_overrides):
    interface.set_padding_rows_fill_override(lambda *args: None)
    logits = torch.ones(4, 3)
    out = DFlashWorker._zero_padding_rows(logits, _padding_metadata(), 1, 3, 2)
    assert out is not logits
    assert out[2:].eq(0).all() and out[:2].eq(1).all()


def test_draft_logits_gather_op_is_taken():
    worker = _worker()
    worker.mapping = SimpleNamespace(tp_size=2, enable_attention_dp=False)
    gathered = torch.zeros(2, 8)
    assert worker.enable_draft_logits_gather_op(lambda logits: gathered) is True
    spec_metadata = SimpleNamespace(is_all_greedy_sample=False, draft_vocab_size=8)
    assert worker.maybe_gather_sharded_draft_logits(torch.zeros(2, 4), spec_metadata) is gathered


def test_residual_clone_outside_capture_is_the_stock_clone(restore_overrides):
    modeling_dflash.arm_residual_clone(lambda t: pytest.fail("called outside capture"))
    x = torch.randn(2, 3)
    y = modeling_dflash._clone_residual(x)
    assert y is not x and torch.equal(x, y)


def test_ar_residual_norm_takes_the_op():
    expected = (torch.zeros(1), torch.ones(1))
    norm = SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6)
    out = modeling_dflash._dflash_ar_residual_norm(
        None, torch.zeros(1), torch.zeros(1), norm, lambda *args: expected
    )
    assert out is expected


def test_merge_future_override_is_installed(restore_overrides):
    def merge(*args):
        return True

    modeling_dflash.set_dflash_merge_future_override(merge)
    assert modeling_dflash._DFLASH_MERGE_FUTURE_OVERRIDE[0] is merge


def test_arm_fused_merge_installs_the_merge(restore_overrides):
    from tensorrt_llm._torch.speculative import dflash_later_key_merge

    assert dflash_later_key_merge.arm_fused_merge(group_multiple=16, pdl=False) is True
    assert modeling_dflash._DFLASH_MERGE_FUTURE_OVERRIDE[0] is dflash_later_key_merge.merge_
    assert dflash_later_key_merge.armed()
