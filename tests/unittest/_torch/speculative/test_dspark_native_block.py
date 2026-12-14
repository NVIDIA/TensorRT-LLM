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
"""TLLM_DSPARK_NATIVE_BLOCK=1: the standalone DSpark drafter runs its native 7-slot block while
only the first K = max_draft_len drafts are proposed and verified.

* config validation (gate off: the equality stays; gate on: block_size >= K accepted);
* the worker's block-width resolution (gate off bit-for-bit the old rule);
* slot selection (K of the block's slots, never another request's row);
* pathwise identity: with the block fixed at 7, K = 3 produces exactly the first 3 draft
  tokens AND stored proposal probabilities of K = 7 (the Markov chain only looks back), on the
  chain, the fused chain, the sampled-feedback RS drafter, and (SM10x) the whole worker +
  MLA drafter pipeline.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

NATIVE_ENV = "TLLM_DSPARK_NATIVE_BLOCK"
BLOCK = 7


def _cuda() -> bool:
    return torch.cuda.is_available()


def _sm10x() -> bool:
    return _cuda() and torch.cuda.get_device_capability()[0] == 10


# --------------------------------------------------------------------------------------------
# Config validation
# --------------------------------------------------------------------------------------------


def _args(tmp_path, k, block):
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, TorchLlmArgs

    (tmp_path / "config.json").write_text("{}")
    spec_cfg = DSparkDecodingConfig(
        max_draft_len=k, block_size=block, speculative_model=str(tmp_path)
    )
    # Sizes that satisfy the rows guard (8 x 8), so these tests exercise what they name.
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=spec_cfg,
        max_batch_size=8,
        max_num_tokens=64,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_config_gate_off_keeps_equality(tmp_path, monkeypatch, k):
    monkeypatch.delenv(NATIVE_ENV, raising=False)
    with pytest.raises(ValueError, match="block_size must equal max_draft_len"):
        _args(tmp_path, k, BLOCK)
    assert _args(tmp_path, k, k).speculative_config.block_size == k


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6, 7])
def test_config_gate_on_accepts_native_block(tmp_path, monkeypatch, k):
    monkeypatch.setenv(NATIVE_ENV, "1")
    cfg = _args(tmp_path, k, BLOCK).speculative_config
    assert (cfg.max_draft_len, cfg.block_size) == (k, BLOCK)


@pytest.mark.cpu_only
def test_config_gate_on_rejects_block_below_k(tmp_path, monkeypatch):
    monkeypatch.setenv(NATIVE_ENV, "1")
    with pytest.raises(ValueError, match="block_size >= max_draft_len"):
        _args(tmp_path, 6, 5)


@pytest.mark.cpu_only
def test_config_gate_value_other_than_1_is_off(tmp_path, monkeypatch):
    monkeypatch.setenv(NATIVE_ENV, "0")
    with pytest.raises(ValueError, match="block_size must equal max_draft_len"):
        _args(tmp_path, 3, BLOCK)


# --------------------------------------------------------------------------------------------
# Worker block-width resolution
# --------------------------------------------------------------------------------------------


def _resolve(k, spec_block, ckpt_block=None, kv_factor=1, shift_label=True, infos=None):
    """The real ``DSparkWorker._resolve_block_size`` on a real (uninitialised) worker, so the
    gate-off ``super()`` call into DFlashWorker is exercised."""
    from tensorrt_llm._torch.speculative import dspark
    from tensorrt_llm._torch.speculative.dspark import DSparkWorker

    worker = object.__new__(DSparkWorker)
    worker.spec_config = SimpleNamespace(block_size=spec_block, max_draft_len=k)
    model = SimpleNamespace(_kv_factor=kv_factor, _dspark_shift_label=shift_label)
    if ckpt_block is not None:
        model.block_size = ckpt_block
    if infos is not None:
        dspark.logger.info = lambda msg, *a, **kw: infos.append(str(msg))
    block = worker._resolve_block_size(model)
    return (block, worker) if infos is not None else block


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6, 7])
def test_resolve_gate_off_is_the_old_rule(monkeypatch, k):
    monkeypatch.delenv(NATIVE_ENV, raising=False)
    # No checkpoint block_size (Inferact): anchor + K mask slots. spec block_size is ignored.
    assert _resolve(k, spec_block=k) == k + 1
    assert _resolve(k, spec_block=None) == k + 1
    # Checkpoint block_size (RadixArk-style) wins.
    assert _resolve(k, spec_block=k, ckpt_block=BLOCK) == BLOCK


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6, 7])
def test_resolve_gate_on_is_the_spec_block(monkeypatch, k):
    monkeypatch.setenv(NATIVE_ENV, "1")
    assert _resolve(k, spec_block=BLOCK) == BLOCK
    assert _resolve(k, spec_block=BLOCK, ckpt_block=BLOCK) == BLOCK


@pytest.mark.cpu_only
def test_resolve_gate_on_rejections(monkeypatch):
    monkeypatch.setenv(NATIVE_ENV, "1")
    with pytest.raises(ValueError, match="differs from the drafter checkpoint"):
        _resolve(3, spec_block=BLOCK, ckpt_block=5)
    with pytest.raises(NotImplementedError, match="MLA DSpark drafter only"):
        _resolve(3, spec_block=BLOCK, kv_factor=2)
    with pytest.raises(ValueError, match="cannot hold"):
        _resolve(6, spec_block=5)
    # The legacy (non shift_label) slot layout needs K + 1 slots.
    with pytest.raises(ValueError, match="cannot hold"):
        _resolve(6, spec_block=6, shift_label=False)


@pytest.mark.cpu_only
def test_resolve_logs_width_in_both_modes(monkeypatch):
    from tensorrt_llm._torch.speculative import dspark

    saved = dspark.logger.info
    try:
        monkeypatch.delenv(NATIVE_ENV, raising=False)
        infos = []
        _resolve(3, spec_block=3, infos=infos)
        assert infos == ["DSpark drafter block width 4 (max_draft_len+1; TLLM_DSPARK_NATIVE_BLOCK off)"]
        monkeypatch.setenv(NATIVE_ENV, "1")
        infos = []
        _resolve(3, spec_block=BLOCK, infos=infos)
        assert len(infos) == 1 and "NATIVE_BLOCK=1" in infos[0]
        assert "block width 7" in infos[0] and "K=3 (slots 0..2)" in infos[0]
    finally:
        dspark.logger.info = saved


@pytest.mark.cpu_only
@pytest.mark.parametrize("unified,attr", [(True, "_standalone_draft_reserve"),
                                          (False, "_generation_kv_capacity_headroom")])
def test_headroom_check(unified, attr):
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = SimpleNamespace(_resolved_block_size=BLOCK)
    check = lambda mgr: DFlashWorker._check_native_block_headroom(worker, mgr, unified)
    check(SimpleNamespace(**{attr: BLOCK}))
    check(SimpleNamespace(**{attr: 12}))
    check(SimpleNamespace())  # a manager without the attribute is not judged
    with pytest.raises(ValueError, match="TLLM_DSPARK_NATIVE_BLOCK=1"):
        check(SimpleNamespace(**{attr: BLOCK - 1}))


@pytest.mark.cpu_only
@pytest.mark.parametrize("gate,k,expect", [(False, 3, 4), (True, 3, 7), (True, 6, 7), (True, 7, 8)])
def test_draft_scratch_tokens_cover_the_block(monkeypatch, gate, k, expect):
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    if gate:
        monkeypatch.setenv(NATIVE_ENV, "1")
    else:
        monkeypatch.delenv(NATIVE_ENV, raising=False)
    creator = SimpleNamespace(
        _is_embedded_dspark=lambda: False,
        _speculative_config=SimpleNamespace(max_draft_len=k, block_size=BLOCK),
    )
    assert KvCacheCreator._get_draft_scratch_tokens(creator) == expect
    creator._is_embedded_dspark = lambda: True
    assert KvCacheCreator._get_draft_scratch_tokens(creator) == 0


@pytest.mark.cpu_only
def test_config_gate_on_requires_explicit_block_size_and_bound(tmp_path, monkeypatch):
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, TorchLlmArgs

    monkeypatch.setenv(NATIVE_ENV, "1")
    (tmp_path / "config.json").write_text("{}")
    cfg = DSparkDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
    with pytest.raises(ValueError, match="explicit speculative_config.block_size"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=cfg,
            max_batch_size=8,
            max_num_tokens=64,
        )
    # A block_size from the checkpoint counts as explicit.
    (tmp_path / "config.json").write_text('{"dspark_block_size": 7}')
    cfg = DSparkDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
    args = TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=cfg,
            max_batch_size=8,
            max_num_tokens=64,
        )
    assert args.speculative_config.block_size == 7
    with pytest.raises(ValueError, match="block_size <= 8"):
        _args(tmp_path, 3, 9)
    assert _args(tmp_path, 3, 8).speculative_config.block_size == 8


# --------------------------------------------------------------------------------------------
# Slot selection
# --------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6, 7])
def test_slot_ids_pick_k_slots_of_the_native_block(k):
    from tensorrt_llm._torch.speculative.dflash import dflash_draft_slot_ids

    num_gens = 4
    ids = dflash_draft_slot_ids(num_gens, BLOCK, k, True, device="cpu").view(num_gens, k)
    expected = torch.arange(num_gens).view(-1, 1) * BLOCK + torch.arange(k).view(1, -1)
    assert torch.equal(ids, expected)
    # Never another request's anchor row, so the "clamp the last request" shield in
    # _block_gather_ids stays a no-op.
    assert int(ids.max()) < num_gens * BLOCK
    assert (ids % BLOCK < k).all()
    # K slots are a prefix of the K = 7 slots.
    full = dflash_draft_slot_ids(num_gens, BLOCK, 7, True, device="cpu").view(num_gens, 7)
    assert torch.equal(ids, full[:, :k])


# --------------------------------------------------------------------------------------------
# Pathwise identity of the Markov chain (K-prefix of a 7-slot block)
# --------------------------------------------------------------------------------------------

V, RANK, G = 512, 32, 3


def _block_inputs(device, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    base = torch.randn(G, BLOCK, V, generator=gen, device=device) * 3
    w1 = (torch.randn(V, RANK, generator=gen, device=device) * 0.2).to(torch.bfloat16)
    w2 = (torch.randn(V, RANK, generator=gen, device=device) * 0.2).to(torch.bfloat16)
    anchor = torch.randint(0, V, (G,), generator=gen, device=device)
    return base.contiguous(), w1, w2, anchor


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_greedy_markov_chain_prefix_identity_cpu(k):
    from tensorrt_llm._torch.models.modeling_speculative import dspark_markov_chain_logits

    base, w1, w2, anchor = _block_inputs("cpu")
    full = dspark_markov_chain_logits(base, anchor, w1, w2)
    short = dspark_markov_chain_logits(base[:, :k].contiguous(), anchor, w1, w2)
    assert torch.equal(full[:, :k], short)
    assert torch.equal(full[:, :k].argmax(-1), short.argmax(-1))


@pytest.mark.skipif(not _cuda(), reason="needs a CUDA GPU (Triton)")
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_fused_markov_chain_prefix_identity(k):
    from tensorrt_llm._torch.speculative.dspark_markov_fused import fused_markov_chain_logits

    base, w1, w2, anchor = _block_inputs("cuda")
    full = fused_markov_chain_logits(base, anchor, w1, w2)
    short = fused_markov_chain_logits(base[:, :k].contiguous(), anchor, w1, w2)
    assert torch.equal(full[:, :k], short)


@pytest.mark.skipif(not _cuda(), reason="needs a CUDA GPU (Triton)")
@pytest.mark.parametrize("k", [3, 4, 5, 6])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_sampled_feedback_drafter_prefix_identity(k, temperature):
    """Same seed/offset: the first K sampled tokens and the stored proposal rows (the
    distributions the verifier is handed) are exactly those of the K = 7 chain.

    One request: the drafter's Philox subsequence is ``request * K + position``, so the
    streams of requests > 0 depend on K by design (still independent draws, so still exact,
    but not pathwise comparable across K)."""
    from tensorrt_llm._torch.speculative import fast_rejection_sampling as frs

    base, w1, w2, anchor = _block_inputs("cuda", seed=3)
    base, anchor = base[:1].contiguous(), anchor[:1]

    def run(kk):
        probs = torch.zeros((4, kk, V), dtype=torch.float32, device="cuda")
        tok = frs.fast_rs_draft_markov_feedback(
            base[:, :kk].contiguous(),
            anchor,
            w1,
            w2,
            torch.full((1,), temperature, device="cuda"),
            torch.zeros(1, dtype=torch.int64, device="cuda"),
            -1,
            probs,
            torch.full((1,), 1234, dtype=torch.int64, device="cuda"),
            torch.full((1,), 8, dtype=torch.int64, device="cuda"),
            1,
        )
        return tok, probs[0]

    tok_full, probs_full = run(7)
    tok_k, probs_k = run(k)
    assert torch.equal(tok_k, tok_full[:, :k])
    assert torch.equal(probs_k, probs_full[:k])
    # The stored row is a distribution (what rejection sampling needs).
    assert torch.allclose(probs_k.sum(-1), torch.ones(k, device="cuda"), atol=1e-4)


# --------------------------------------------------------------------------------------------
# Real DSparkWorker + MLA drafter: first-K drafts of the native block == the K=6 (width 7) drafts
# --------------------------------------------------------------------------------------------


def _harness():
    path = Path(__file__).with_name("test_dspark_post_chain_bitwise.py")
    spec = importlib.util.spec_from_file_location("_dspark_post_chain_harness", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sampling_metadata(k, vocab, seed=1234, offset=8):
    from tensorrt_llm._torch.speculative import interface as itf
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

    mbs = 4
    md = itf.SpecMetadata(max_num_requests=mbs, max_draft_len=k, max_total_draft_tokens=k)
    md.runtime_draft_len = k
    md.vocab_size = vocab
    md.is_all_greedy_sample = False
    md.advanced_sampling_mode = AdvancedSamplingMode.NO_TOPK_NO_TOPP
    md.use_rejection_sampling = True
    md.prepare_rejection_sampling_buffers()
    rows = mbs * (k + 1)
    dev = "cuda"
    md.temperatures = torch.ones(rows, device=dev)
    md.top_ks = torch.full((rows,), 2**31 - 1, dtype=torch.int32, device=dev)
    md.top_ps = torch.ones(rows, device=dev)
    md.request_temperatures = torch.ones(mbs, device=dev)
    md.request_top_ks = torch.full((mbs,), 2**31 - 1, dtype=torch.int32, device=dev)
    md.request_top_ps = torch.ones(mbs, device=dev)
    md.request_seeds = torch.full((mbs,), seed, dtype=torch.int64, device=dev)
    md.request_offsets = torch.full((mbs,), offset, dtype=torch.int64, device=dev)
    md.seeds = torch.full((rows,), seed, dtype=torch.int64, device=dev)
    md.offsets = torch.full((rows,), offset, dtype=torch.int64, device=dev)
    md.batch_slot_ids[:1] = torch.tensor([2], device=dev)
    md.draft_probs_last_dim = vocab
    md.draft_probs.zero_()
    md.draft_probs[:, :, 0] = 1.0
    return md


def _run_worker_chain(h, drafter, k, gate, batch, mode, tail, prologue, monkeypatch, steps=4):
    """A real DSparkWorker (K drafts, block resolved by its own _resolve_block_size) over the
    PostChain state: per step the drafter block pass, then the worker's own gather of the K draft
    rows, Markov chain and sampling. Step inputs are the K=6 stream truncated to this K's width
    with at most 4 accepted tokens, so every K stores the same context latents.
    Returns per-step (draft tokens [G, K], stored proposal rows [K, V] or None)."""
    from tensorrt_llm._torch.speculative import dflash
    from tensorrt_llm._torch.speculative.dspark import DSparkWorker
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
    from tensorrt_llm.mapping import Mapping

    cfg = DSparkDecodingConfig(
        max_draft_len=k,
        block_size=BLOCK if gate else k,
        speculative_model="unused",
        attention_backend="CUTEDSL",
    )
    monkeypatch.setattr(dflash, "DFlashWorker", lambda *_a, **_k: DSparkWorker(cfg, Mapping()))
    for key, val in (
        (NATIVE_ENV, "1" if gate else "0"),
        (h.TAIL_ENV, tail),
        (h.PROLOGUE_ENV, prologue),
        ("TLLM_SPEC_FAST_RS", "1" if mode == "sampled" else "0"),
        ("TLLM_DSPARK_MARKOV_SAMPLED_FEEDBACK", "1" if mode == "sampled" else "0"),
    ):
        monkeypatch.setenv(key, val)
    base = h.step_inputs(6, batch, steps, seed=77)
    width = k + 1
    chain = h.PostChain(drafter, k, batch, 3000, steps + 2, seed=11)
    worker = chain.worker
    worker._resolved_block_size = worker._resolve_block_size(drafter)
    assert worker._resolved_block_size == (BLOCK if gate else k + 1)
    out = []
    for accepted, num_accepted, captured in base:
        captured = captured.view(batch, 7, -1)[:, :width].reshape(batch * width, -1)
        chain.load_inputs(
            (accepted[:, :width], num_accepted.clamp(max=4).clamp(max=width), captured)
        )
        inputs, hidden_out, logits = chain.step()
        vocab = logits.shape[-1]
        ids = worker._block_gather_ids(drafter, batch, worker._resolved_block_size, k, logits.shape[0])
        gl = logits[ids].float().reshape(batch, k, vocab).contiguous()
        md = SimpleNamespace(wants_advanced_draft_sampling=False)
        if mode == "sampled":
            md = _sampling_metadata(k, vocab)
        toks = worker._draft_tokens_from_block_logits(drafter, gl, inputs, md, batch, 0)
        probs = None
        if mode == "sampled":
            probs = md.draft_probs[int(md.batch_slot_ids[0]), :k, :vocab].clone()
        out.append((toks.clone(), probs))
    torch.cuda.synchronize()
    return out


@pytest.mark.skipif(not _sm10x(), reason="needs an SM10x GPU (CuTe DSL MLA decode)")
@pytest.mark.parametrize("prologue", ["1", "0"], ids=["fused_prologue", "plain_prologue"])
@pytest.mark.parametrize("tail", ["1", "0"], ids=["tail_fusion", "eager_prepare"])
@pytest.mark.parametrize("mode,batch", [("greedy", 1), ("greedy", 3), ("sampled", 1)])
@pytest.mark.parametrize("k", [3, 4, 5])
@torch.inference_mode()
def test_real_worker_native_block_first_k_drafts_match_k6(
    k, mode, batch, tail, prologue, monkeypatch
):
    """Main's exactness condition: drafting the native 7-block and keeping the first K gives
    bitwise the first K tokens and stored proposal rows of the published K=6 head (width 7,
    gate off). Real DSparkWorker, MLADSparkForCausalLM with random weights, Markov head rank
    > 0, shift_label on. Sampled feedback is batch 1 only: its Philox stream is request * K +
    position, so only request 0 is pathwise comparable across K."""
    h = _harness()
    drafter = h.build_drafter(BLOCK, max_positions=1 << 16, fused_a=False)
    assert drafter.has_markov_head and drafter._dspark_shift_label
    kw = dict(h=h, drafter=drafter, batch=batch, mode=mode, tail=tail, prologue=prologue,
              monkeypatch=monkeypatch)
    ref = _run_worker_chain(k=6, gate=False, **kw)
    got = _run_worker_chain(k=k, gate=True, **kw)
    for step, ((rt, rp), (gt, gp)) in enumerate(zip(ref, got)):
        assert torch.equal(gt, rt[:, :k]), f"step {step}: first {k} draft tokens differ"
        if mode == "sampled":
            assert torch.equal(gp, rp[:k]), f"step {step}: stored proposal rows differ"


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6])
@pytest.mark.parametrize("tpb", [32, 64])
def test_decode_only_slack_covers_the_native_block(k, tpb):
    """TLLM_DSPARK_DECODE_ONLY_DRAFT_KV slack follows spec_config.block_size, so it covers the
    7-slot block (the worker needs slack >= block + 1) at every K."""
    from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import compute_decode_only_draft_kv_slack

    spec = SimpleNamespace(max_total_draft_tokens=k, block_size=BLOCK)
    slack = compute_decode_only_draft_kv_slack(spec, tpb)
    assert slack == 2 * tpb + BLOCK + 2 * (k + 1)
    assert slack >= BLOCK + 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_resolve_gate_off_rejects_a_rank_without_the_env(monkeypatch, k):
    """The API process validated block_size=7 with the env; a rank without it must not silently
    draft at K+1."""
    monkeypatch.delenv(NATIVE_ENV, raising=False)
    with pytest.raises(ValueError, match="TLLM_DSPARK_NATIVE_BLOCK.*every GEN rank"):
        _resolve(k, spec_block=BLOCK)
    # Published gate-off configs: block_size == max_draft_len, or defaulted (None).
    assert _resolve(k, spec_block=k) == k + 1
    assert _resolve(k, spec_block=None) == k + 1


@pytest.mark.cpu_only
def test_headroom_check_logs_checked_and_skipped_bounds():
    from tensorrt_llm._torch.speculative import dflash
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    infos = []
    saved = dflash.logger.info
    dflash.logger.info = lambda msg, *a, **kw: infos.append(str(msg))
    try:
        w = SimpleNamespace(_resolved_block_size=BLOCK)
        DFlashWorker._check_native_block_headroom(w, SimpleNamespace(_standalone_draft_reserve=9), True)
        assert len(infos) == 1 and "9 tokens/request vs block width 7" in infos[0]
        w = SimpleNamespace(_resolved_block_size=BLOCK)
        DFlashWorker._check_native_block_headroom(w, SimpleNamespace(), False)
        assert len(infos) == 2 and "SKIPPED" in infos[1]
        DFlashWorker._check_native_block_headroom(w, SimpleNamespace(), False)  # once per worker
        assert len(infos) == 2
    finally:
        dflash.logger.info = saved


@pytest.mark.cpu_only
def test_shift_label_defaults_true_when_the_checkpoint_declares_nothing():
    """The Inferact K3 config.json has no shift_label key: resolve_dspark_head_config -> None
    -> the drafter defaults to the shift_label slot layout (slots 0..K-1)."""
    from tensorrt_llm._torch.models.modeling_dflash import resolve_dspark_head_config
    from tensorrt_llm._torch.models.modeling_dspark import _DSparkHeadMixin

    cfg = SimpleNamespace(dflash_config={"mask_token_id": 1}, block_size=None)
    assert resolve_dspark_head_config(cfg, "shift_label") is None
    model = SimpleNamespace()
    _DSparkHeadMixin._init_dspark_heads(model, cfg)
    assert model._dspark_shift_label is True
    cfg.shift_label = False
    _DSparkHeadMixin._init_dspark_heads(model, cfg)
    assert model._dspark_shift_label is False


def _args_rows(tmp_path, k, mbs, mnt):
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, TorchLlmArgs

    (tmp_path / "config.json").write_text("{}")
    spec_cfg = DSparkDecodingConfig(
        max_draft_len=k, block_size=BLOCK, speculative_model=str(tmp_path)
    )
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=spec_cfg,
        max_batch_size=mbs,
        max_num_tokens=mnt,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("k,mbs", [(3, 32), (3, 64), (6, 16)])
def test_rows_guard_at_config_validation(tmp_path, monkeypatch, k, mbs):
    monkeypatch.setenv(NATIVE_ENV, "1")
    _args_rows(tmp_path, k, mbs, mbs * BLOCK)  # exactly fits
    _args_rows(tmp_path, k, mbs, mbs * BLOCK + 100)
    with pytest.raises(ValueError, match=rf"= {mbs * BLOCK} rows per step.*max_num_tokens >= {mbs * BLOCK}"):
        _args_rows(tmp_path, k, mbs, mbs * BLOCK - 1)
    # The published sizing (mbs x (K+1)) no longer fits a 7-slot block when K < 6.
    if k < 6:
        with pytest.raises(ValueError, match="max_num_tokens"):
            _args_rows(tmp_path, k, mbs, mbs * (k + 1))


@pytest.mark.cpu_only
def test_rows_guard_is_inert_with_the_gate_off(tmp_path, monkeypatch):
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, TorchLlmArgs

    monkeypatch.delenv(NATIVE_ENV, raising=False)
    (tmp_path / "config.json").write_text("{}")
    for mnt in (1, 32 * 4, 32 * 4 - 1, 10**6):
        cfg = DSparkDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=cfg,
            max_batch_size=32,
            max_num_tokens=mnt,
        )


@pytest.mark.cpu_only
def test_rows_guard_none_handling():
    from tensorrt_llm.llmapi.llm_args import check_dspark_native_block_rows as check

    check(BLOCK, None, 10)  # unresolved values are not judged (the engine re-checks)
    check(BLOCK, 10, None)
    check(None, 10, 1)
    check(BLOCK, 4, 28)
    with pytest.raises(ValueError, match="28 rows|= 35 rows"):
        check(BLOCK, 5, 28)


@pytest.mark.cpu_only
@pytest.mark.parametrize("gate", [False, True])
def test_engine_rows_guard(monkeypatch, gate):
    """The engine re-checks the RESOLVED values (max_num_tokens None -> max_seq_len * batch)."""
    from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    if gate:
        monkeypatch.setenv(NATIVE_ENV, "1")
    else:
        monkeypatch.delenv(NATIVE_ENV, raising=False)
    spec = DSparkDecodingConfig.model_construct(max_draft_len=3, block_size=BLOCK)
    spec.__dict__["draft_is_embedded_in_target"] = False  # cached_property slot
    engine = SimpleNamespace(spec_config=spec, batch_size=32, max_num_tokens=32 * 4)
    run = lambda: PyTorchModelEngine._check_dspark_native_block_rows(engine)
    if gate:
        with pytest.raises(ValueError, match="max_num_tokens >= 224"):
            run()
        engine.max_num_tokens = 32 * BLOCK
        run()
    else:
        run()  # gate off: no check, whatever the sizes
