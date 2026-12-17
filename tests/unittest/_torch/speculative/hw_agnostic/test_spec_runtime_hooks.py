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
"""Speculative-decoding hooks a target installs at load time, on the host.

The head override and the logits keep of the logits processor, the in-place padding-row fill and
its per-forward mask memo, the deferred spec host prepare, the fused verify override, the DSpark
draft head override, the DFlash merge hand-off, the context K/V GEMM hook, the pre-draft hooks and
the block attention. Each hook is off (None) by default; a declined call runs the stock path. The
hooks live on the model's own worker or drafter, so a model loaded later keeps the stock path.
"""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.models import modeling_dflash
from tensorrt_llm._torch.modules import logits_processor
from tensorrt_llm._torch.pyexecutor import model_engine as model_engine_mod
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as flashinfer_ops
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative import dflash, dspark, interface
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.cpu_only

DUMMY_ROW = 9


# ---- logits processor ----


@pytest.fixture
def plain_widen(monkeypatch):
    monkeypatch.setattr(logits_processor, "_LOGITS_WIDEN_OVERRIDE", lambda x: x.float())


def test_lm_head_override_replaces_the_head_and_a_declined_call_keeps_it(plain_widen):
    hidden = torch.randn(3, 4, dtype=torch.bfloat16)
    lm_head = Mock(side_effect=lambda h: h * 2)
    processor = logits_processor.LogitsProcessor()
    logits_processor.install_lm_head_override(processor, lambda proc, h, head, md: h * 3)
    out = processor(hidden, lm_head, None, return_context_logits=True)
    assert torch.equal(out, (hidden * 3).float())
    lm_head.assert_not_called()
    logits_processor.install_lm_head_override(processor, lambda proc, h, head, md: None)
    out = processor(hidden, lm_head, None, return_context_logits=True)
    assert torch.equal(out, (hidden * 2).float())


def test_lm_head_override_stays_with_its_model(plain_widen):
    """A later model's processor runs its own head, not the override of a model built before it."""
    hidden = torch.randn(3, 4, dtype=torch.bfloat16)
    earlier = logits_processor.LogitsProcessor()
    earlier_override = Mock(return_value=hidden * 3)
    logits_processor.install_lm_head_override(earlier, earlier_override)
    later = logits_processor.LogitsProcessor()
    lm_head = Mock(side_effect=lambda h: h * 2)
    out = later(hidden, lm_head, None, return_context_logits=True)
    assert torch.equal(out, (hidden * 2).float())
    earlier_override.assert_not_called()
    lm_head.assert_called_once()


def test_logits_keep_returns_the_head_dtype_only_for_its_processor(plain_widen):
    hidden = torch.randn(3, 4, dtype=torch.bfloat16)
    keeping, other = logits_processor.LogitsProcessor(), logits_processor.LogitsProcessor()
    logits_processor.install_logits_keep(keeping, lambda logits: True)

    def head(h):
        return h

    assert keeping(hidden, head, None, return_context_logits=True).dtype == torch.bfloat16
    assert other(hidden, head, None, return_context_logits=True).dtype == torch.float32


def _engine_with_sampling_settings(*, top_p_det: bool, keep: bool) -> ModelEngine:
    """A ModelEngine that holds only the sampling settings it took from its model."""
    engine = ModelEngine.__new__(ModelEngine)
    engine._top_p_renorm_deterministic = top_p_det
    engine._logits_keep_installed = keep
    engine._warmup_depth = 0
    return engine


def test_sampling_settings_follow_the_engine_that_runs(monkeypatch):
    """Two live engines in one process: each forward step and each sampling call of the executor
    uses the settings of its own engine, also when the other engine ran in between."""
    monkeypatch.setattr(logits_processor, "LOGITS_KEEP_INSTALLED", False)
    monkeypatch.setattr(flashinfer_ops, "TOP_P_RENORM_DETERMINISTIC", False)
    monkeypatch.setattr(
        model_engine_mod, "make_scheduled_inputs", Mock(spec_set=[], return_value=object())
    )
    seen = []

    def current_settings():
        return (flashinfer_ops.TOP_P_RENORM_DETERMINISTIC, logits_processor.LOGITS_KEEP_INSTALLED)

    def probs_dtype():
        logits = torch.randn(2, 5, dtype=torch.bfloat16)
        compute = Mock(spec_set=[], side_effect=lambda logits, *args: logits)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(interface.flashinfer_sampling, "compute_probs_from_logits", compute)
            SpecWorkerBase._compute_probs_from_logits(
                AdvancedSamplingMode.NO_TOPK_NO_TOPP, logits, torch.ones(2), None, None, None
            )
        return compute.call_args.args[0].dtype

    def run_forward(engine, name):
        engine._forward_scheduled = Mock(
            spec_set=[], side_effect=lambda *args, **kwargs: seen.append((name, current_settings()))
        )
        engine.forward(ScheduledRequests(), resource_manager=Mock(spec_set=[]))
        return probs_dtype()

    def run_sample(engine, name):
        executor = PyExecutor.__new__(PyExecutor)
        executor._hang_diagnostics = None
        executor._handle_errors = Mock(spec_set=[])
        executor.model_engine = engine
        executor.sampler = Mock(spec_set=["beam_width", "sample_async"])
        executor.sampler.beam_width.return_value = 1
        executor.sampler.sample_async.side_effect = lambda *args: seen.append(
            (name, current_settings())
        )
        executor._sample_async(ScheduledRequests(), {"logits": torch.zeros(0, 4)})
        executor._handle_errors.assert_not_called()

    keeping = _engine_with_sampling_settings(top_p_det=True, keep=True)
    plain = _engine_with_sampling_settings(top_p_det=False, keep=False)

    assert run_forward(keeping, "keeping") == torch.bfloat16
    assert run_forward(plain, "plain") == torch.float32
    run_sample(keeping, "keeping")
    assert run_forward(keeping, "keeping") == torch.bfloat16
    run_sample(plain, "plain")
    assert seen == [
        ("keeping", (True, True)),
        ("plain", (False, False)),
        ("keeping", (True, True)),
        ("keeping", (True, True)),
        ("plain", (False, False)),
    ]


# ---- padding rows ----


def _meta(slot_ids):
    return SimpleNamespace(
        batch_slot_ids=torch.tensor(slot_ids, dtype=torch.long),
        dummy_slot_row=DUMMY_ROW,
        is_ragged_verify=False,
        verify_lens=None,
        total_verify_tokens=None,
    )


class _Fill:
    """An in-place padding-row fill written with index ops."""

    def __init__(self, **attrs):
        self.calls = 0
        self.__dict__.update(attrs)

    def __call__(self, rows, is_padding, value, col0_value):
        self.calls += 1
        idx = is_padding.nonzero().flatten()
        rows.index_fill_(0, idx, value)
        if col0_value is not None:
            rows[idx, 0] = col0_value
        return rows


def test_in_place_fill_writes_only_the_padding_rows_of_the_callers_logits(monkeypatch):
    torch.manual_seed(0)
    logits = torch.randn(6, 11)
    original = logits.clone()
    meta = _meta([0, 1, DUMMY_ROW])
    monkeypatch.setattr(interface, "_PADDING_FILL_OVERRIDE", None)
    stock = SpecWorkerBase._zero_padding_rows(original.clone(), meta, 0, 3, 2)
    monkeypatch.setattr(interface, "_PADDING_FILL_OVERRIDE", _Fill(logits_in_place=True))
    out = SpecWorkerBase._zero_padding_rows(logits, meta, 0, 3, 2)
    assert out is logits
    assert torch.equal(out, stock)
    assert torch.equal(logits[:4], original[:4])
    # Without the attribute the fill runs on a copy.
    monkeypatch.setattr(interface, "_PADDING_FILL_OVERRIDE", _Fill())
    x = original.clone()
    assert SpecWorkerBase._zero_padding_rows(x, meta, 0, 3, 2) is not x
    assert torch.equal(x, original)


def test_padding_mask_memo_builds_each_layout_once_within_one_forward(monkeypatch):
    fill = _Fill(padding_mask_memo=True)
    monkeypatch.setattr(interface, "_PADDING_FILL_OVERRIDE", fill)
    # Cheap padding rows (as the M3.1 DEP target serves): both the logits and the probs pass fill the padding rows.
    monkeypatch.setattr(interface, "_CHEAP_PADDING_ROWS", True)
    built = []
    real = SpecWorkerBase._build_padding_row_mask

    def counting(*args):
        built.append(args[3:])
        return real(*args)

    monkeypatch.setattr(SpecWorkerBase, "_build_padding_row_mask", staticmethod(counting))
    meta = _meta([0, 1, DUMMY_ROW])
    seen = []

    class _Worker:
        forward = SpecWorkerBase.forward

        def _forward_impl(self, *args, **kwargs):
            seen.append(dict(meta._padding_mask_memo))
            SpecWorkerBase._zero_padding_rows(torch.randn(6, 11), meta, 0, 3, 2)
            SpecWorkerBase._uniform_padding_probs(torch.rand(6, 11), meta, 0, 3, 2)
            return "out"

        def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
            pass

    meta.run_deferred_host_prepare = lambda: False
    meta.sharded_target_logits = False
    assert _Worker().forward(attn_metadata=object(), spec_metadata=meta) == "out"
    assert seen == [{}]
    assert len(built) == 1 and fill.calls == 2
    assert meta._padding_mask_memo is None


# ---- deferred spec host prepare ----


def test_deferred_host_prepare_runs_once_at_the_start_of_the_forward():
    meta = object.__new__(SpecMetadata)
    log = []
    assert not meta.has_deferred_host_prepare
    meta.defer_host_prepare(lambda: log.append("prepare"))
    assert meta.has_deferred_host_prepare

    class _Worker:
        forward = SpecWorkerBase.forward

        def _forward_impl(self, *args, **kwargs):
            log.append("forward")
            return "out"

        def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
            pass

    assert _Worker().forward(attn_metadata=object(), spec_metadata=meta) == "out"
    assert log == ["prepare", "forward"]
    assert not meta.run_deferred_host_prepare()
    meta.defer_host_prepare(lambda: log.append("dropped"))
    meta.discard_deferred_host_prepare()
    assert not meta.run_deferred_host_prepare() and log == ["prepare", "forward"]


# ---- fused verify ----


def _verify_case(batch_size=2, draft_len=3, vocab=11):
    num_rows = batch_size * (draft_len + 1)
    worker = SimpleNamespace(
        fused_verify_override=None,
        _d2t=None,
        force_num_accepted_tokens=0.0,
        _rng_state_per_request=lambda md, start, end, slot: ("seed", "offset"),
        _apply_force_accepted_tokens=lambda n, nc, dl, spec_metadata=None: n,
    )
    meta = SimpleNamespace(
        is_ragged_verify=False,
        rejection_sample_method="token",
        advanced_sampling_mode=SimpleNamespace(is_fused=False, skips_top_k=True, skips_top_p=False),
        top_ks=torch.full((num_rows,), 5),
        top_ps=torch.full((num_rows,), 0.9),
        temperatures=torch.ones(num_rows),
        dummy_slot_row=0,
        rng_accept_slot=0,
    )
    slot_rows = (torch.zeros(4, draft_len, vocab), torch.arange(batch_size), draft_len, vocab)
    args = (
        torch.randn(num_rows, vocab),
        torch.zeros(batch_size, draft_len, dtype=torch.long),
        None,
        0,
        batch_size,
        meta,
        slot_rows,
    )
    return worker, meta, args


def test_fused_verify_override_replaces_a_decode_only_accept(monkeypatch):
    worker, meta, args = _verify_case()
    # The fused verify stands in for the deterministic top-p renorm, which a model requests.
    monkeypatch.setattr(interface.flashinfer_sampling, "TOP_P_RENORM_DETERMINISTIC", True)
    assert SpecWorkerBase._fused_verify(worker, *args) is None
    result = (torch.zeros(2, 4, dtype=torch.int32), torch.ones(2, dtype=torch.int32))
    override = Mock(return_value=result)
    interface.install_fused_verify_override(worker, override)
    assert SpecWorkerBase._fused_verify(worker, *args) == result
    call = override.call_args.args
    assert call[0] is args[0] and call[6] == -1 and call[7:] == ("seed", "offset")
    assert call[3].dtype == torch.int32
    # The worker of another model keeps the stock steps.
    other, _, other_args = _verify_case()
    assert SpecWorkerBase._fused_verify(other, *other_args) is None
    # A step it does not cover keeps the stock steps.
    meta.is_ragged_verify = True
    assert SpecWorkerBase._fused_verify(worker, *args) is None
    meta.is_ragged_verify = False
    override.return_value = None
    assert SpecWorkerBase._fused_verify(worker, *args) is None


# ---- DSpark draft head ----


def test_draft_head_override_gives_the_block_logits_on_an_ancestral_step(monkeypatch):
    monkeypatch.setattr(dspark.DSparkWorker, "_ancestral_override_enabled", True)
    monkeypatch.setattr(dspark.DSparkWorker, "_draws_block_ancestrally", lambda *args: True)
    stock = Mock(return_value="stock")
    monkeypatch.setattr(dflash.DFlashWorker, "_try_fused_draft_head_and_refine", stock)
    worker = object.__new__(dspark.DSparkWorker)
    draft_model = SimpleNamespace(logit_multiplier=1.0, logit_softcap=None)
    hidden = torch.randn(6, 4)
    args = (draft_model, hidden, None, None, SimpleNamespace(), 2, 3)

    head = Mock(return_value=torch.randn(6, 11, dtype=torch.bfloat16))
    dspark.install_draft_head_override(worker, head)
    out = dspark.DSparkWorker._try_fused_draft_head_and_refine(worker, *args)
    assert out.shape == (2, 3, 11)
    assert worker._draft_head_low_precision
    stock.assert_not_called()
    # The worker of another model keeps the drafter's own head.
    other = object.__new__(dspark.DSparkWorker)
    assert dspark.DSparkWorker._try_fused_draft_head_and_refine(other, *args) == "stock"
    head.return_value = None  # declined: the drafter's own head runs
    assert dspark.DSparkWorker._try_fused_draft_head_and_refine(worker, *args) == "stock"
    dspark.install_draft_head_override(worker, None)
    assert dspark.DSparkWorker._try_fused_draft_head_and_refine(worker, *args) == "stock"


# ---- DFlash drafter hooks ----


class _DecodeOps:
    def __init__(self):
        self.return_lse = None

    def batch_decode_with_kv_cache(self, **kwargs):
        self.return_lse = kwargs["return_lse"]
        out = kwargs["out"]
        return out, torch.zeros(out.shape[0], out.shape[1])


def test_context_kv_gemm_takes_the_drafters_hook_when_it_answers():
    x, w, b = torch.randn(3, 4), torch.randn(6, 4), torch.randn(6)
    plain = SimpleNamespace(_context_kv_gemm=None)
    assert torch.equal(modeling_dflash.context_kv_gemm(plain, x, w, b), F.linear(x, w, b))
    replaced = torch.ones(3, 6)
    hooked = SimpleNamespace(_context_kv_gemm=lambda rows: replaced)
    assert modeling_dflash.context_kv_gemm(hooked, x, w, b) is replaced
    declined = SimpleNamespace(_context_kv_gemm=lambda rows: None)
    assert torch.equal(modeling_dflash.context_kv_gemm(declined, x, w, b), F.linear(x, w, b))


class _ModelHook:
    """A hook that holds its model, as a target's bound hooks do."""

    def __init__(self, model):
        self.model = model

    def __call__(self, *args):
        return None


@pytest.mark.parametrize(
    "owner_cls,install,read",
    [
        (
            dflash.DFlashWorker,
            lambda owner, hook: dflash.install_predraft_hook(owner, (hook, hook)),
            lambda owner: owner.predraft_hook,
        ),
        (
            dspark.DSparkWorker,
            dspark.install_draft_head_override,
            lambda owner: owner.draft_head_override,
        ),
        (
            dflash.DFlashWorker,
            interface.install_fused_verify_override,
            lambda owner: owner.fused_verify_override,
        ),
        (
            modeling_dflash.DFlashForCausalLM,
            modeling_dflash.install_block_attention,
            lambda owner: owner._dflash_block_attention,
        ),
    ],
    ids=["predraft_hook", "draft_head", "fused_verify", "block_attention"],
)
def test_installed_hooks_stay_with_their_model(owner_cls, install, read):
    """A hook installed on one model's worker or drafter is not seen by a model loaded later, and does not keep the
    earlier model alive once the process drops it."""
    earlier = object.__new__(owner_cls)
    install(earlier, _ModelHook(earlier))
    assert read(earlier) is not None
    later = object.__new__(owner_cls)
    assert read(later) is None
    gone = weakref.ref(earlier)
    del earlier
    gc.collect()
    assert gone() is None
