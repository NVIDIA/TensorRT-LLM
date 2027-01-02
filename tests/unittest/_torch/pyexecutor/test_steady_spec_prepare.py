# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check MTP staging against full input preparation for stable and changing batches.

The tests cover graph padding, admissions, sampler waits and record invalidation.
"""

import types
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner
from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, input_preparer
from _torch.pyexecutor.engine_test_utils import DummyModel

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.kernels.spec_step_copies.op import slot_scatter_supported
from tensorrt_llm._torch.pyexecutor import steady_spec_prepare
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    DecoderInputBuffers,
    DecoderInputPreparer,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import DecoderMetadata
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.steady_spec_prepare import (
    DECODE_HEADER_INT32,
    DecodeStageHeader,
    SteadyMtpPrepare,
    stage_steady_inputs,
)
from tensorrt_llm._torch.speculative.interface import (
    FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR,
    SpecMetadata,
)
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateTensorsSpec,
    SpecSampler,
    StepOutputRows,
)
from tensorrt_llm.llmapi import MTPDecodingConfig
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

SLOTS, MAX_TOKENS, MAX_DRAFT, BATCH = 8, 64, 8, 4


def _buffers(batch: int = BATCH) -> dict:
    """The staging kernel's destination buffers, the per-request ones sized for ``batch`` requests."""
    i32 = dict(dtype=torch.int32, device="cuda")
    return dict(
        input_ids=torch.full((MAX_TOKENS,), -1, **i32),
        draft_tokens=torch.full((MAX_TOKENS,), -1, **i32),
        prev_batch_idx=torch.full((MAX_TOKENS,), -1, **i32),
        prev_pos_idx=torch.full((MAX_TOKENS,), -1, **i32),
        prev_pos_offsets=torch.zeros((MAX_TOKENS,), **i32),
        prev_kv_offsets=torch.zeros((batch,), **i32),
        positions=torch.full((MAX_TOKENS,), -1, **i32),
        mrope_positions=torch.full((3, 1, MAX_TOKENS), -1, **i32),
        gather_ids=torch.full((MAX_TOKENS,), -1, **i32),
        kv_lens_cuda=torch.full((batch,), -1, **i32),
    )


def _reference(buf, b, t, slots, positions, dev, kv_lens):
    """The full pass: DecoderInputPreparer's token / position / gather-id copies and kv_lens_cuda."""
    n = b * t
    pin = lambda x: torch.tensor(x, dtype=torch.int32).pin_memory()  # noqa: E731
    previous_slots = buf["prev_batch_idx"][:b]
    previous_slots.copy_(pin(slots))
    buf["input_ids"][:n].copy_(dev.new_tokens.transpose(0, 1)[previous_slots, :t].flatten())
    buf["draft_tokens"][: b * (t - 1)].copy_(
        dev.next_draft_tokens[previous_slots, : t - 1].flatten()
    )
    buf["prev_pos_idx"][:n].copy_(pin([s for s in slots for _ in range(t)]))
    buf["prev_pos_offsets"][:n].copy_(dev.new_tokens_lens[buf["prev_pos_idx"][:n]])
    buf["prev_kv_offsets"][:b].copy_((dev.new_tokens_lens - t)[previous_slots])
    buf["positions"][:n].copy_(pin(positions))
    buf["mrope_positions"][:, :, :n].copy_(buf["positions"][:n].view(1, 1, -1).expand(3, 1, -1))
    buf["gather_ids"][:n].copy_(pin(list(range(n))))
    if kv_lens is not None:
        buf["kv_lens_cuda"][:b].copy_(pin(kv_lens))


def _slab(values, host: bool, packed: bool, dtype=torch.int32):
    """The slab the launch takes and its ``packed`` argument: with ``packed`` a pinned tensor of the header
    words, then ``values`` (the slab is the view after the header)."""
    if not packed:
        slab = torch.tensor(values, dtype=dtype).pin_memory()
        return (slab if host else slab.cuda()), None
    headed = torch.zeros(DECODE_HEADER_INT32 + len(values), dtype=dtype).pin_memory()
    headed[DECODE_HEADER_INT32:] = torch.tensor(values, dtype=dtype)
    words = headed[:DECODE_HEADER_INT32].view(torch.int64).numpy()
    return headed[DECODE_HEADER_INT32:], (DecodeStageHeader(), words, headed)


def _device_tensors(gen):
    rnd = lambda *shape: torch.randint(0, 1 << 20, shape, generator=gen, dtype=torch.int32)  # noqa: E731
    flat = rnd(SLOTS + SLOTS * MAX_DRAFT).cuda()
    return types.SimpleNamespace(
        new_tokens=rnd(MAX_DRAFT + 1, SLOTS, 1).cuda(),
        new_tokens_lens=torch.randint(
            1, MAX_DRAFT + 2, (SLOTS,), generator=gen, dtype=torch.int32
        ).cuda(),
        # a view into a larger buffer, like the fused sampler store
        next_draft_tokens=flat[SLOTS:].view(SLOTS, MAX_DRAFT),
    )


@pytest.mark.parametrize("host_slab", [False, True])
@pytest.mark.parametrize("block", [None, 64])
@pytest.mark.parametrize("b,t", [(1, 7), (3, 8), (4, 9)])
@pytest.mark.parametrize("mrope", [True, False])
@pytest.mark.parametrize("launch", ["legacy", "loads_first", "packed"])
def test_staging_kernel_matches_full_pass(mrope, b, t, block, host_slab, launch):
    if launch == "packed" and not host_slab:
        pytest.skip("the packed launch reads a pinned slab")
    loads_first = launch != "legacy"
    gen = torch.Generator().manual_seed(100 * b + t)
    n = b * t
    for _ in range(3):
        dev = _device_tensors(gen)
        slots = torch.randperm(SLOTS, generator=gen)[:b].tolist()
        bases = torch.randint(1000, 200000, (b,), generator=gen).tolist()
        positions = [p for base in bases for p in range(base, base + t)]
        kv_lens = [p + t for p in positions[::t]] if mrope else None
        expected, actual = _buffers(), _buffers()
        _reference(expected, b, t, slots, positions, dev, kv_lens)
        slab, packed = _slab(slots + positions + (kv_lens or []), host_slab, launch == "packed")
        static_ids = torch.full((MAX_TOKENS,), -1, dtype=torch.int32, device="cuda")
        static_pos = torch.full(
            (3, 1, MAX_TOKENS) if mrope else (1, MAX_TOKENS), -1, dtype=torch.int32, device="cuda"
        )
        stage_steady_inputs(
            slab,
            b,
            t,
            dev,
            static_input_ids=static_ids,
            static_position_ids=static_pos,
            block=block,
            loads_first=loads_first,
            packed=packed,
            **{k: v for k, v in actual.items() if k not in ("mrope_positions", "kv_lens_cuda")},
            mrope_positions=actual["mrope_positions"] if mrope else None,
            kv_lens_cuda=actual["kv_lens_cuda"] if kv_lens else None,
        )
        torch.cuda.synchronize()
        assert packed is None or packed[0].ok
        for name in expected:
            if name != "mrope_positions" or mrope:
                assert torch.equal(actual[name], expected[name]), (b, t, name)
        assert torch.equal(static_ids[:n], expected["input_ids"][:n]) and int(static_ids[n]) == -1
        pos_ref = (
            expected["mrope_positions"][:, :, :n]
            if mrope
            else expected["positions"][:n].view(1, -1)
        )
        assert torch.equal(static_pos[..., :n], pos_ref)


def test_packed_launch_falls_back_on_a_mistyped_pointer():
    """A pointer argument of another element type than its header word is never packed: the launch takes the
    argument kernel, which reads it at its own type (and the writer keeps doing so)."""
    gen = torch.Generator().manual_seed(3)
    dev = _device_tensors(gen)
    b, t = 2, 3
    slots = [1, 4]
    positions = [10, 11, 12, 20, 21, 22]
    slab, packed = _slab(slots + positions, True, True)
    expected, actual = _buffers(), _buffers()
    _reference(expected, b, t, slots, positions, dev, None)
    dev.new_tokens_lens = dev.new_tokens_lens.long()
    expected_offsets = dev.new_tokens_lens[[1, 1, 1, 4, 4, 4]].int()
    stage_steady_inputs(
        slab,
        b,
        t,
        dev,
        loads_first=True,
        packed=packed,
        **{k: v for k, v in actual.items() if k not in ("mrope_positions", "kv_lens_cuda")},
        mrope_positions=None,
    )
    torch.cuda.synchronize()
    assert not packed[0].ok
    assert torch.equal(actual["input_ids"][: b * t], expected["input_ids"][: b * t])
    assert torch.equal(actual["prev_pos_offsets"][: b * t], expected_offsets)


@pytest.mark.parametrize("packed", [False, True], ids=["args", "packed"])
@pytest.mark.parametrize(
    "mode,b,t,host_slab",
    [
        (mode, b, t, host_slab)
        for mode in ("legacy", "loads_first", "padded", "output_rows", "admit")
        for b, t in ((1, 2), (5, 7))
        for host_slab in (False, True)
    ]
    + [("mixed", 2, 4, True)],
)
def test_staged_rng_matches_uploaded_rng(b, t, host_slab, mode, packed):
    """With an RNG slab the kernel writes SpecMetadata's Philox buffers exactly as
    _populate_request_rng_state uploads them: request_* per request, and row j of request r as
    (seed_r, offset_r + j * _RNG_SLOT_SPAN)."""
    from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN

    if packed and (mode == "legacy" or not host_slab):
        pytest.skip("the packed launch is the loads-first kernel's, from a pinned slab")
    gen = torch.Generator().manual_seed(7 * b + t)
    dev = _device_tensors(gen)
    slots = torch.randperm(SLOTS, generator=gen)[:b].tolist()
    num_rows = b + 2 if mode == "padded" else b
    positions = [100 * row + column for row in range(num_rows) for column in range(t)]
    seeds = torch.randint(0, 1 << 62, (num_rows,), generator=gen, dtype=torch.int64).tolist()
    offsets = torch.randint(0, 1 << 40, (num_rows,), generator=gen, dtype=torch.int64).tolist()
    expected_seeds = torch.tensor([s for s in seeds for _ in range(t)], dtype=torch.int64)
    expected_offsets = torch.tensor(
        [o + j * _RNG_SLOT_SPAN for o in offsets for j in range(t)], dtype=torch.int64
    )

    rng_buffers = tuple(
        torch.full((MAX_TOKENS,), -1, dtype=torch.int64, device="cuda") for _ in range(4)
    )
    rng_slab = torch.tensor(seeds + offsets, dtype=torch.int64).pin_memory()
    from_host = mode == "admit"
    num_new = 1 if mode == "mixed" else None
    host_tokens = list(range((b if from_host else num_new or 0) * t))
    slab, packed_arg = _slab(slots + positions + host_tokens, host_slab, packed)
    rows = _with_output_rows(dev, slots).rows if mode == "output_rows" else None
    stage_steady_inputs(
        slab,
        b,
        t,
        dev,
        **{
            k: v
            for k, v in _buffers(batch=num_rows).items()
            if k not in ("mrope_positions", "kv_lens_cuda")
        },
        mrope_positions=None,
        loads_first=mode != "legacy",
        num_rows=num_rows,
        from_host=from_host,
        num_new=num_new,
        rows=rows,
        rng_slab=rng_slab if host_slab else rng_slab.cuda(),
        rng_buffers=rng_buffers,
        rng_span=_RNG_SLOT_SPAN,
        packed=packed_arg,
    )
    torch.cuda.synchronize()
    if packed_arg is not None:
        assert packed_arg[0].ok
    request_seeds, request_offsets, row_seeds, row_offsets = (x.cpu() for x in rng_buffers)
    n = num_rows * t
    assert request_seeds[:num_rows].tolist() == seeds
    assert request_offsets[:num_rows].tolist() == offsets
    assert torch.equal(row_seeds[:n], expected_seeds)
    assert torch.equal(row_offsets[:n], expected_offsets)
    assert request_seeds[num_rows] == request_offsets[num_rows] == -1
    assert row_seeds[n] == row_offsets[n] == -1


def _rng_meta():
    """Just enough of SpecMetadata to run _populate_request_rng_state."""
    from tensorrt_llm._torch.pyexecutor.sampler.seed_manager import (
        DEFAULT_SAMPLING_SEED,
        _SeedManager,
    )

    return types.SimpleNamespace(
        is_all_greedy_sample=False,
        max_num_requests=BATCH,
        request_seeds=None,
        request_offsets=None,
        seeds=None,
        offsets=None,
        temperatures=None,
        pack_rng_uploads=False,
        _rng_state=_SeedManager(global_seed=DEFAULT_SAMPLING_SEED),
        rng_accept_slot=3,
    )


@pytest.mark.parametrize("uniform", [True, False], ids=["deferred", "uploaded"])
def test_populate_before_stage_matches_the_upload(uniform):
    """The steady MTP step populates the sampling parameters before staging (defer_rows = its rows per request) and
    the staging kernel writes the Philox buffers from the deferred values: over consecutive steps of seeded and
    unseeded requests, the same buffers and window counters as the uploads of the full pass. A batch whose requests'
    rows differ is uploaded."""
    from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import request_random_seed
    from tensorrt_llm._torch.speculative.interface import (
        _RNG_SLOT_SPAN,
        OneModelSamplingParams,
        SpecMetadata,
    )

    t = 4
    seeds = [None, 123, None, (1 << 63) + 5]
    requests = [
        types.SimpleNamespace(
            sampling_config=types.SimpleNamespace(seed=seed),
            py_seq_slot=slot,
            py_request_id=100 + slot,
        )
        for slot, seed in zip((5, 2, 7, 0), seeds)
    ]
    for request in requests:
        # The sampling parameters LlmRequest caches; only the seed is read here.
        request.py_spec_sampling_params = OneModelSamplingParams(
            temperature=1.0,
            top_k=torch.iinfo(torch.int32).max,
            top_p=1.0,
            min_p=0.0,
            is_greedy=False,
            is_temperature_only=True,
            seed=request_random_seed(request),
        )
    b = len(requests)
    rows = [t] * b if uniform else [t, 1, t, t]
    normalized = [(1.0, 0, 1.0, 0.0, n) for n in rows]
    staged, uploaded = _rng_meta(), _rng_meta()
    dev = _device_tensors(torch.Generator().manual_seed(3))
    slab = torch.tensor([0, 1, 2, 3] + list(range(b * t)), dtype=torch.int32, device="cuda")
    for step in range(3):
        deferred = SpecMetadata._populate_request_rng_state(
            staged, requests, normalized, defer_rows=t
        )
        assert SpecMetadata._populate_request_rng_state(uploaded, requests, normalized) is None
        if uniform:
            request_seeds, request_offsets = deferred
            stage_steady_inputs(
                slab,
                b,
                t,
                dev,
                **{
                    k: v
                    for k, v in _buffers().items()
                    if k not in ("mrope_positions", "kv_lens_cuda")
                },
                mrope_positions=None,
                rng_slab=torch.tensor(
                    request_seeds + request_offsets, dtype=torch.int64, device="cuda"
                ),
                rng_buffers=(
                    staged.request_seeds,
                    staged.request_offsets,
                    staged.seeds,
                    staged.offsets,
                ),
                rng_span=_RNG_SLOT_SPAN,
            )
        else:
            assert deferred is None
        torch.cuda.synchronize()
        for name, n in (
            ("request_seeds", b),
            ("request_offsets", b),
            ("seeds", sum(rows)),
            ("offsets", sum(rows)),
        ):
            assert torch.equal(getattr(staged, name)[:n], getattr(uploaded, name)[:n]), (step, name)
        assert staged._rng_state.snapshot_state() == uploaded._rng_state.snapshot_state()


def _manager(pools=2, rows=4, max_blocks=16):
    m = object.__new__(KVCacheManagerV2)
    m.host_kv_cache_block_offsets = torch.zeros(pools, rows, 2, max_blocks, dtype=torch.int32)
    m.kv_cache_map = {}
    rows_of = {}
    m.index_mapper = types.SimpleNamespace(rows=rows_of, get_index=rows_of.__getitem__)
    m.max_beam_width = 1
    m.max_seq_len = 4096
    m.max_attention_window_vec = [None]
    m.enable_swa_scratch_reuse = False
    m.enable_block_reuse = False
    m._use_per_layer_page_tables = False
    return m


def _add(m, rid, row, pages):
    m.index_mapper.rows[rid] = row
    m.kv_cache_map[rid] = types.SimpleNamespace(num_blocks=len(pages))
    for pool in range(m.host_kv_cache_block_offsets.shape[0]):
        m.host_kv_cache_block_offsets[pool, row, 0, : len(pages)] = (
            torch.tensor(pages) + 1000 * pool
        )


def test_block_key_sees_a_reallocated_last_block():
    m = _manager()
    _add(m, 5, 2, [7, 8, 9])
    _add(m, 6, 0, [3, 4])
    key = m.batch_block_table_key([5, 6])
    assert m.batch_block_table_key([5, 6]) == key
    # The rewind frees the last block and the next step re-allocates it on another page.
    _add(m, 6, 0, [3, 11])
    assert m.batch_block_table_key([5, 6]) != key
    assert m.batch_block_table_key([5, 7]) is None  # unknown request
    m.enable_block_reuse = True
    assert m.batch_block_table_key([5, 6]) is None


@pytest.mark.parametrize("change", ["window", "beams"])
def test_block_key_unavailable_where_earlier_blocks_or_other_beams_change(change):
    m = _manager()
    _add(m, 5, 0, [7, 8, 9])
    assert m.batch_block_table_key([5]) is not None
    if change == "window":
        m.max_attention_window_vec = [None, 1024]
    else:
        m.max_beam_width = 2
    assert m.batch_block_table_key([5]) is None


def _request(rid, slot, **overrides):
    fields = dict(
        py_request_id=rid,
        py_seq_slot=slot,
        py_batch_idx=slot,
        is_dummy=False,
        py_multimodal_data=None,
        py_needs_onehot_draft_probs=False,
    )
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


@pytest.fixture
def recorded_batch() -> tuple[SteadyMtpPrepare, list, types.SimpleNamespace, object, int]:
    t = 4
    state = SteadyMtpPrepare(
        max_batch_size=BATCH,
        max_num_tokens=MAX_TOKENS,
        max_tokens_per_step=t,
        use_mrope=False,
        has_static_inputs=False,
    )
    attn = types.SimpleNamespace(
        is_cuda_graph=True,
        padded_num_tokens=None,
        seq_lens_kv=torch.full((BATCH,), t, dtype=torch.int32),
    )
    spec = object()
    requests = [_request(5, 2), _request(6, 0)]
    state.record_batch(
        requests=requests,
        prompt_lengths=[100, 200],
        sequence_lengths=[t, t],
        tokens_per_step=t,
        runtime_draft_len=t - 1,
        num_extra_kv_tokens=t - 2,
        use_full_generation_page_table=False,
        attn_metadata=attn,
        spec_metadata=spec,
        static_tensors=None,
    )
    return state, requests, attn, spec, t


def test_recorded_batch_matches_only_itself(recorded_batch: tuple) -> None:
    state, requests, attn, spec, t = recorded_batch
    dev = _previous_step_tensors(torch.Generator(device="cuda"), t)

    def matches(reqs=requests, attn_metadata=attn, draft=t - 1):
        return state.matches(reqs, attn_metadata, spec, dev, draft)

    assert matches()
    assert not matches(reqs=requests[::-1])
    assert not matches(reqs=[requests[0], _request(6, 1)])
    assert not matches(reqs=[requests[0], _request(6, 0, is_dummy=True)])
    assert not matches(attn_metadata=types.SimpleNamespace(**vars(attn)))
    assert not matches(draft=t - 2)
    state.invalidate()
    assert not matches()


def test_dynamic_batch_eligibility(recorded_batch: tuple) -> None:
    state, requests, attn, spec, t = recorded_batch
    for request in requests:
        request.is_cuda_graph_dummy = False
    stored = _previous_step_tensors(torch.Generator(device="cuda"), t)
    state.zero_copy = True
    assert state.matches_dynamic(requests[::-1], attn, spec, stored, t - 1) is None
    state.steady_decode_prepare = True
    for obj, attr, value in (
        (state, "zero_copy", False),
        (state, "use_mrope", True),
        (attn, "padded_num_tokens", 8),
    ):
        with patch.object(obj, attr, value):
            assert state.matches_dynamic(requests[::-1], attn, spec, stored, t - 1) is None
    # This test only checks eligibility and never launches the staging kernel.
    assert state.matches_dynamic(requests[::-1], attn, spec, stored, t - 1) == (2, 0)
    assert state.matches_dynamic(requests, attn, object(), stored, t - 1) is None
    assert state.matches_dynamic(requests, attn, spec, stored, t - 2) is None
    requests[0].py_batch_idx = None
    requests[0].py_draft_tokens = [17] * (t - 1)
    assert state.matches_dynamic(requests[::-1], attn, spec, stored, t - 1) is None
    assert state.matches_dynamic(requests, attn, spec, stored, t - 1) == (2, 1)
    for slot in (-1, SLOTS):
        with patch.object(requests[0], "py_seq_slot", slot):
            assert state.matches_dynamic(requests, attn, spec, stored, t - 1) is None
    requests[0].py_draft_tokens.pop()
    assert state.matches_dynamic(requests, attn, spec, stored, t - 1) is None


def test_dynamic_padding_eligibility(recorded_batch: tuple) -> None:
    state, requests, attn, spec, t = recorded_batch
    state.steady_decode_prepare = state.zero_copy = True
    stored = _previous_step_tensors(torch.Generator(device="cuda"), t)
    pad = _request(
        7,
        1,
        is_dummy=True,
        is_cuda_graph_dummy=True,
        is_attention_dp_dummy=False,
        py_draft_tokens=[0] * (t - 1),
        max_beam_num_tokens=9,
        py_num_compressed_tokens=0,
    )
    batch = [requests[0], pad]
    assert state.matches_dynamic(batch, attn, spec, stored, t - 1) == (1, 0)
    for flag in ("is_attention_dp_dummy", "py_needs_onehot_draft_probs"):
        with patch.object(pad, flag, True):
            assert state.matches_dynamic(batch, attn, spec, stored, t - 1) is None
    for request in batch:
        request.py_prompt_len = 1
    state.update_dynamic(batch, steady_spec_prepare.DynamicBatch(1, 0))
    assert state._padding_matches(batch)
    pad.py_num_compressed_tokens += 1
    assert not state._padding_matches(batch)
    # The same padding object now has one fewer cached token, with no change in row count.
    change = state.matches_dynamic(batch, attn, spec, stored, t - 1)
    assert change is not None
    state.update_dynamic(batch, change)
    assert state.record.padding_num_cached == [7]
    assert state.record.padding_kv_lens.tolist() == [7 + t]


@pytest.mark.parametrize("use_mrope", [False, True])
def test_replay_skips_only_staged_static_copies(use_mrope):
    batch_size = 4
    runner = create_mock_cuda_graph_runner(batch_size, use_mrope=use_mrope, max_num_tokens=128)
    key = KeyType(batch_size=batch_size, draft_len=0)
    num_tokens = runner._get_num_tokens_for_key(key)
    attn_metadata = object()

    def make_inputs(value):
        shape = (3, 1, num_tokens) if use_mrope else (1, num_tokens)
        return {
            "attn_metadata": attn_metadata,
            "input_ids": torch.full((num_tokens,), value, device="cuda", dtype=torch.int32),
            "position_ids": torch.full(shape, value, device="cuda", dtype=torch.int32),
        }

    runner.capture(key, lambda inputs: inputs["input_ids"].clone(), make_inputs(1))
    static_ids = runner.shared_static_tensors["input_ids"][:num_tokens]
    static_pos = runner.shared_static_tensors["position_ids"][..., :num_tokens]

    def replay(value, staged):
        static_ids.fill_(-7)
        static_pos.fill_(-7)
        runner.replay(key, make_inputs(value), static_inputs_staged=staged)
        torch.cuda.synchronize()
        return int(static_ids[0]), int(static_pos.flatten()[0])

    assert replay(2, num_tokens) == (-7, -7)  # staged: the kernel's values stay
    assert replay(3, 0) == (3, 3)
    assert replay(4, num_tokens + 1) == (4, 4)  # staged for another token count


# Plain values and tensors of a metadata object (other objects are shared or derived).
_PLAIN = (int, float, bool, str, bytes, list, tuple, type(None), torch.Tensor)


def _snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(v) for v in value)
    return value


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and (a.shape, a.dtype) == (b.shape, b.dtype)
            and torch.equal(a, b)
        )
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _step_state(preparer, inputs, attn_metadata, spec_metadata, b, t):
    """What a step hands the model: its inputs, the step buffers, every tensor and plain field of the
    attention metadata and its KV-cache params, and the speculative metadata fields both passes set,
    the stored draft proposals included (host_position_ids is read by DFlash only, which has no steady
    prepare)."""
    n = b * t
    buffers = preparer._buffers
    state = {
        "input_ids": inputs["input_ids"],
        "position_ids": inputs["position_ids"],
        "draft_tokens": buffers.draft_tokens_cuda[: n - b],
        "previous_batch_indices": buffers.previous_batch_indices_cuda[:b],
        "previous_pos_indices": buffers.previous_pos_indices_cuda[:n],
        "previous_pos_id_offsets": buffers.previous_pos_id_offsets_cuda[:n],
        "previous_kv_lens_offsets": buffers.previous_kv_lens_offsets_cuda[:b],
        "gather_ids": buffers.gather_ids_cuda[:n],
    }
    for prefix, obj in (
        ("attn", attn_metadata),
        ("kv_cache_params", attn_metadata.kv_cache_params),
    ):
        for name, value in vars(obj).items():
            if isinstance(value, _PLAIN):
                state[f"{prefix}.{name}"] = value
    for name in (
        "num_tokens",
        "num_generations",
        "seq_lens",
        "request_ids",
        "draft_tokens",
        "real_draft_rows",
        "draft_prob_lens",
        "draft_probs",
        "gather_ids",
    ):
        state[f"spec.{name}"] = getattr(spec_metadata, name)
    return {name: _snapshot(value) for name, value in state.items()}


def _repage_last_block(manager, request, other):
    """Bring the last block of ``request`` back on another page at its block count: free it, let
    ``other`` take a page, re-grow."""
    rid = request.py_request_id
    cache = manager.kv_cache_map[rid]
    other_cache = manager.kv_cache_map[other.py_request_id]
    capacity, before = cache.capacity, manager.batch_block_table_key([rid])
    for _ in range(4):
        assert cache.resize((cache.num_blocks - 1) * manager.tokens_per_block)
        assert other_cache.resize(other_cache.capacity + manager.tokens_per_block)
        assert cache.resize(capacity)
        after = manager.batch_block_table_key([rid])
        if after != before:
            break
    assert after[0][0] == before[0][0] and after != before


def _previous_step_tensors(gen, t, num_slots=8):
    """The previous step's device sampler outputs, per sequence slot."""

    def rand(low, high, shape):
        return torch.randint(low, high, shape, generator=gen, dtype=torch.int32, device="cuda")

    return SampleStateTensorsSpec(
        new_tokens=rand(0, 1000, (t, num_slots, 1)),
        new_tokens_lens=rand(1, t + 1, (num_slots,)),
        next_draft_tokens=rand(0, 1000, (num_slots, t - 1)),
    )


def _with_output_rows(stored, slots):
    """``stored`` plus the previous step's output rows of the requests on ``slots``, in order."""
    index = torch.tensor(slots, device="cuda")
    rows = StepOutputRows(
        next_new_tokens=stored.new_tokens[:, index, 0].t().contiguous(),
        new_tokens_lens=stored.new_tokens_lens[index],
        next_draft_tokens=stored.next_draft_tokens[index],
        slots=tuple(slots),
    )
    return SampleStateTensorsSpec(
        new_tokens=stored.new_tokens,
        new_tokens_lens=stored.new_tokens_lens,
        next_draft_tokens=stored.next_draft_tokens,
        rows=rows,
    )


def _sample_stores(sampler, stored, requests):
    """Scatter real sampler outputs in a different order from the next batch."""
    batch = ScheduledRequests()
    batch.generation_requests = list(reversed(requests))
    rows = _with_output_rows(stored, [r.py_seq_slot for r in batch.generation_requests]).rows
    outputs = dict(
        new_tokens=rows.next_new_tokens,
        new_tokens_lens=rows.new_tokens_lens,
        next_new_tokens=rows.next_new_tokens,
        next_draft_tokens=rows.next_draft_tokens,
        native_uniform_verify=True,
    )
    sampler.store.next_new_tokens.fill_(-1)
    sampler.store.next_draft_tokens.fill_(-1)
    sampler.store.new_tokens_lens.zero_()
    state = sampler.sample_async(batch, outputs, [])
    assert state.device.stores_ready is not None
    return state.device


@pytest.mark.parametrize(
    "mode,draft_len",
    [
        ("plain", 3),
        ("tp", 3),
        ("attention_dp_padded", 3),
        ("dynamic", 1),
        ("dynamic", 8),
        ("pageable", 3),
        ("received", 3),
    ],
)
def test_prepare_inputs_steady_steps_match_forced_full_passes(
    mode: str, draft_len: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steady decode steps of DecoderInputPreparer on real TrtllmAttentionMetadata hand the model
    what forced full passes hand it; with steady_decode_prepare also with attention DP padding and
    at new requests' first steps, also where their received drafts need one-hot draft-probability
    rows (``received``, with the model's ``steady_onehot_admission``)."""
    tokens_per_block = 16
    t = draft_len + 1
    pinned = mode != "pageable" and steady_spec_prepare.prefer_pinned()
    if mode == "dynamic" and not pinned:
        pytest.skip("Mixed staging requires pinned slabs")
    attention_dp = mode == "attention_dp_padded"
    opted_in = mode != "plain"
    received = mode == "received"
    rejection = mode == "tp" or attention_dp or mode == "dynamic" or received
    # Exercise both one-hot writes and forced acceptance on mixed batches. Received drafts verify
    # against the one-hot rows that the join writes, which forced acceptance skips.
    force_accept = opted_in and draft_len > 1 and not received
    first_mask = [False, True, False] if force_accept else None
    monkeypatch.setenv(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, "2" if first_mask else "0")

    class SteadyMetadata(SpecMetadata):
        supports_steady_prepare = not attention_dp

    config = decoder_config(
        spec_config=MTPDecodingConfig(max_draft_len=draft_len, use_rejection_sampling=rejection),
        spec_decode_fast_paths=not attention_dp,
        enable_attention_dp=attention_dp,
        steady_decode_prepare=opted_in,
    )
    exchanges = []

    def allgather(values):
        exchanges.append(list(values))
        return np.asarray([values], dtype=np.int64)

    model = DummyModel(config.dtype)
    # Some opted-in modes also launch with the arguments in the slab (steady_stage_slab_args).
    slab_args = (mode, draft_len) in (("tp", 3), ("dynamic", 8))
    if slab_args:
        model.runtime_hooks = RuntimeHooks(steady_stage_slab_args=True)
    if received:
        model.runtime_hooks = RuntimeHooks(steady_onehot_admission=True)
    manager = KVCacheManagerV2(
        KvCacheConfig(max_tokens=2048, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=512,
        max_batch_size=config.max_batch_size,
        mapping=Mapping(),
        dtype=tensorrt_llm.bindings.DataType.HALF,
    )
    try:
        sampler = None
        if mode == "tp" and slot_scatter_supported():
            sampler = SpecSampler(
                TorchSampler.Args(
                    max_seq_len=512,
                    max_draft_len=draft_len,
                    max_num_sequences=SLOTS,
                    max_beam_width=1,
                    max_total_draft_tokens=draft_len,
                )
            )
            sampler.stores_on_side_stream = True
        requests = manager.add_dummy_requests(
            [1, 2, 3], token_nums=[10, 17, 33], is_gen=True, max_num_draft_tokens=draft_len
        )
        (other,) = manager.add_dummy_requests([4], token_nums=[3], is_gen=True)
        for request, slot in zip(requests, [5, 2, 7]):
            request.is_dummy_request = False
            request.py_seq_slot = request.py_batch_idx = slot
            assert manager.kv_cache_map[request.py_request_id].resize(
                request.max_beam_num_tokens + draft_len
            )
        request_ids = [request.py_request_id for request in requests]
        rows = list(requests)
        if attention_dp:
            (padding,) = manager.add_dummy_requests(
                [9], token_nums=[1], is_gen=True, max_num_draft_tokens=draft_len
            )
            padding.is_cuda_graph_dummy = True
            rows += [padding, padding]
        batch = ScheduledRequests()
        batch.generation_requests = rows
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})

        arms = {}
        for arm in ("steady", "full"):
            buffers = DecoderInputBuffers.for_config(config, False)
            for buffer in vars(buffers).values():
                if isinstance(buffer, torch.Tensor):
                    buffer.zero_()
            preparer = input_preparer(config, model=model, buffers=buffers)
            preparer.dist = types.SimpleNamespace(tp_cp_allgather_int64=allgather)
            disabled_graph_runner = types.SimpleNamespace(enabled=False)
            with patch.object(SteadyMtpPrepare, "_warm_stage_kernel") as warm_stage_kernel:
                preparer.attach_cuda_graph_runners(disabled_graph_runner, None)
                warm_stage_kernel.assert_not_called()
            assert preparer._steady_mtp is None
            enabled_graph_runner = types.SimpleNamespace(
                enabled=True,
                shared_static_tensors={},
                fusible_engram_hook=None,
                take_agreed_replay_key=lambda _: None,
            )
            with patch.object(steady_spec_prepare, "prefer_pinned", return_value=pinned):
                preparer.attach_cuda_graph_runners(enabled_graph_runner, None)
            assert preparer._steady_mtp is not None
            assert preparer._steady_mtp.packed_args is (slab_args and pinned)
            metadata = DecoderMetadata(
                config=config,
                mapping=Mapping(),
                model=model,
                buffers=preparer._buffers,
                attention_runtime_features=AttentionRuntimeFeatures(
                    has_speculative_draft_tokens=True
                ),
            )
            metadata.keep_steady_growth_blocks = preparer.steady_decode_prepare_enabled
            attn_metadata = metadata.setup_attention(manager).create_cuda_graph_metadata(
                len(rows), False, draft_len
            )
            assert type(attn_metadata) is TrtllmAttentionMetadata
            spec_metadata = SteadyMetadata(
                max_num_requests=len(rows),
                num_seq_slots=SLOTS,
                max_draft_len=draft_len,
                max_total_draft_tokens=draft_len,
                runtime_draft_len=draft_len,
                use_rejection_sampling=rejection,
                vocab_size=16 if mode == "dynamic" or received else 0,
            )
            if spec_metadata.vocab_size:
                spec_metadata.prepare_rejection_sampling_buffers()
                # Both arms start from the same proposals; the joins' one-hot rows replace them.
                spec_metadata.draft_probs.fill_(0.5)
            arms[arm] = (preparer, attn_metadata, spec_metadata)
        # Both arms start from the same metadata buffer contents.
        steady_fields, full_fields = (vars(arms[arm][1]) for arm in ("steady", "full"))
        for name, value in steady_fields.items():
            twin = full_fields.get(name)
            if isinstance(value, torch.Tensor) and isinstance(twin, torch.Tensor):
                if value.data_ptr() != twin.data_ptr():
                    value.zero_()
                    twin.zero_()

        if mode in ("dynamic", "pageable") or attention_dp:
            _compare_dynamic_steps(
                arms,
                rows,
                manager,
                resource_manager,
                t,
                exchanges if attention_dp else None,
                pinned=pinned,
            )
            # The packed launch never fell back to the argument launch.
            assert arms["steady"][0]._steady_mtp.stage_header.ok
            if mode == "dynamic":
                return
            exchanges.clear()
            for preparer, _, _ in arms.values():
                preparer._steady_mtp.invalidate()

        # Accepted tokens per request and step. None: request 1 re-pages its last block (which holds
        # draft slots only) and no request advances, so that is the batch's only block-table change.
        # A tuple: new requests (ids, tokens, slots) replace the batch and take their first step.
        schedule = [[1, 1, 1], [4, 4, 4], None, [2, 3, 1], [4, 4, 4], [3, 1, 2], [1, 2, 4]]
        schedule[4:4] = [([11, 12, 13], [20, 9, 41], [1, 6, 3]), [3, 2, 4]]
        # The second batch takes the first batch's slots, which the steady arm last uploaded.
        schedule += [([21, 22, 23], [5, 30, 12], [5, 2, 7]), [2, 4, 1]]
        forced = {len(schedule)}
        schedule.append([3, 1, 2])
        joins = {step for step, accepted in enumerate(schedule, 1) if isinstance(accepted, tuple)}
        # Without steady_decode_prepare a first step and the step after it take full passes.
        steady_steps = [
            step
            for step in range(1, len(schedule) + 1)
            if step not in forced and (opted_in or not joins & {step, step - 1})
        ]
        gen = torch.Generator(device="cuda").manual_seed(0)
        drafts = np.random.default_rng(0)
        keys = [manager.batch_block_table_key(request_ids)]
        copied, admitted, by_row = [], [], []
        for step, accepted in enumerate([[0, 0, 0]] + schedule):
            joining = isinstance(accepted, tuple)
            use_stores = sampler is not None and step == 2
            previous_slots = [request.py_seq_slot for request in requests]
            if accepted is None:
                _repage_last_block(manager, requests[0], other)
            elif joining:
                for request in requests:
                    manager.free_resources(request)
                ids, token_nums, slots = accepted
                requests = manager.add_dummy_requests(
                    ids, token_nums=token_nums, is_gen=True, max_num_draft_tokens=draft_len
                )
                for request, slot in zip(requests, slots):
                    request.is_dummy_request = False
                    request.py_seq_slot = slot
                    request.py_draft_tokens = drafts.integers(0, 1000, draft_len).tolist()
                    assert manager.kv_cache_map[request.py_request_id].resize(
                        request.max_beam_num_tokens + draft_len
                    )
                request_ids = [request.py_request_id for request in requests]
                batch.generation_requests = requests + rows[len(requests) :]
            else:
                for request, count in zip(requests, accepted):
                    for _ in range(count):
                        request.add_new_token(1, 0)
                    assert manager.kv_cache_map[request.py_request_id].resize(
                        request.max_beam_num_tokens + draft_len
                    )
            if step > 0:
                keys.append(manager.batch_block_table_key(request_ids))
            stored = _previous_step_tensors(gen, t)
            idle = joining and accepted[0][0] == 11  # the device was idle
            states = {}
            for arm, (preparer, attn_metadata, spec_metadata) in arms.items():
                previous = None if idle else _with_output_rows(stored, previous_slots)
                if arm == "full" or step in forced:
                    preparer._steady_mtp.invalidate()
                if joining:
                    for request in requests:
                        request.py_batch_idx = None
                        # A generation server receives the drafts without their distribution.
                        request.py_needs_onehot_draft_probs = received
                if first_mask and (step == 0 or joining):
                    # Both arms share requests. Restore the first step's mask for each arm.
                    for request, real in zip(requests, first_mask, strict=True):
                        request.py_real_draft_len = draft_len if real else 0
                if use_stores:
                    previous = _sample_stores(sampler, stored, requests)
                wait_patch = (
                    patch.object(
                        torch.cuda.Stream,
                        "wait_event",
                        autospec=True,
                        side_effect=torch.cuda.Stream.wait_event,
                    )
                    if use_stores
                    else nullcontext()
                )
                with (
                    patch.object(
                        manager, "copy_batch_block_offsets", wraps=manager.copy_batch_block_offsets
                    ) as copy,
                    patch.object(
                        preparer,
                        "_apply_steady_mtp_fast_prepare",
                        wraps=preparer._apply_steady_mtp_fast_prepare,
                    ) as steady,
                    patch.object(
                        steady_spec_prepare,
                        "stage_steady_inputs",
                        wraps=steady_spec_prepare.stage_steady_inputs,
                    ) as stage,
                    wait_patch as wait_event,
                ):
                    prepared = preparer.prepare_inputs(
                        scheduled_requests=batch,
                        kv_cache_manager=manager,
                        attn_metadata=attn_metadata,
                        spec_metadata=spec_metadata,
                        new_tensors_device=previous,
                        resource_manager=resource_manager,
                        enable_spec_decode=True,
                        runtime_draft_len=draft_len,
                        is_dummy=False,
                    )
                    inputs = preparer.preprocess_inputs(
                        prepared.kwargs, enable_spec_decode=True, runtime_draft_len=draft_len
                    )
                torch.cuda.synchronize()
                if first_mask:
                    expected = first_mask if step == 0 or joining else [True] * len(requests)
                    if rejection:
                        # The first steady step verifies local proposals for every admitted row.
                        assert spec_metadata.draft_prob_lens is not None
                        assert spec_metadata.draft_prob_lens.tolist() == [
                            draft_len if real else 0 for real in expected
                        ] + [0] * (len(rows) - len(requests)), (arm, step)
                    assert spec_metadata.real_draft_rows is not None
                    # Every alias of the graph padding request must use the same count.
                    expected = expected + [True] * (len(rows) - len(requests))
                    assert spec_metadata.real_draft_rows[: len(rows)].tolist() == expected, (
                        arm,
                        step,
                    )
                assert steady.called == (arm == "steady" and step in steady_steps), (arm, step)
                if steady.called:
                    copied.append(copy.called)
                    admitted.append(steady.call_args.kwargs["admit"])
                    by_row.append(stage.call_args.kwargs["rows"] is not None)
                assert not any(request.py_needs_onehot_draft_probs for request in requests)
                states[arm] = _step_state(
                    preparer, inputs, attn_metadata, spec_metadata, len(rows), t
                )
                if opted_in:
                    assert preparer.has_previous_device_draft == (not idle)
                if use_stores:
                    wait_event.assert_any_call(torch.cuda.current_stream(), previous.stores_ready)
                    expected_ids = stored.new_tokens[:t, previous_slots, 0].T.reshape(-1)
                    expected_drafts = stored.next_draft_tokens[previous_slots, :draft_len].flatten()
                    expected_offsets = stored.new_tokens_lens[previous_slots]
                    assert torch.equal(states[arm]["input_ids"], expected_ids), arm
                    assert torch.equal(states[arm]["draft_tokens"], expected_drafts), arm
                    assert torch.equal(
                        states[arm]["previous_pos_id_offsets"],
                        expected_offsets.repeat_interleave(t),
                    ), arm
                    assert torch.equal(
                        states[arm]["previous_kv_lens_offsets"], expected_offsets - t
                    ), arm
            mismatches = sorted(
                name
                for name in states["steady"].keys() | states["full"].keys()
                if not _same(states["steady"].get(name), states["full"].get(name))
            )
            assert not mismatches, (step, mismatches)
        assert arms["steady"][0]._steady_mtp.record.attn_steady
        assert arms["steady"][0]._steady_mtp.stage_header.ok
        if attention_dp:
            # Each step of each arm exchanged its counts once, steady or not.
            assert len(exchanges) == 2 * (len(schedule) + 1), exchanges
        # A steady step copies the block table exactly when it changed.
        changed = [keys[step] != keys[step - 1] for step in steady_steps]
        assert copied == changed and any(changed) and not all(changed), (copied, changed)
        assert admitted == [step in joins for step in steady_steps], admitted
        # A step that verifies its previous drafts reads them from the previous step's output rows.
        assert by_row == [
            opted_in and step not in joins and not (sampler is not None and step == 2)
            for step in steady_steps
        ], by_row
        if mode == "tp":
            _check_record_lifecycle(
                arms["steady"],
                batch,
                manager,
                resource_manager,
                _previous_step_tensors(gen, t),
                draft_len,
            )
    finally:
        manager.shutdown()


def _check_record_lifecycle(
    arm: tuple[DecoderInputPreparer, TrtllmAttentionMetadata, SpecMetadata],
    batch: ScheduledRequests,
    manager: KVCacheManagerV2,
    resources: ResourceManager,
    stored: SampleStateTensorsSpec,
    draft_len: int,
) -> None:
    """A non-speculative pass can overwrite the shared buffers of a recorded batch."""
    preparer, attn, spec = arm
    state = preparer._steady_mtp
    assert state is not None and state.record is not None
    requests = batch.generation_requests
    drafts = [request.py_draft_tokens for request in requests]
    for request in requests:
        request.py_draft_tokens = []
    preparer.prepare_inputs(
        batch,
        manager,
        attn,
        resource_manager=resources,
        enable_spec_decode=False,
        runtime_draft_len=0,
        is_dummy=False,
    )
    assert state.record is None

    for request, tokens in zip(requests, drafts):
        request.py_draft_tokens = tokens
        request.py_batch_idx = request.py_seq_slot
    with (
        patch.object(preparer, "_apply_steady_mtp_fast_prepare") as fast,
        patch.object(preparer, "_record_steady_mtp", wraps=preparer._record_steady_mtp) as record,
    ):
        preparer.prepare_inputs(
            batch,
            manager,
            attn,
            spec,
            stored,
            resource_manager=resources,
            enable_spec_decode=True,
            runtime_draft_len=draft_len,
            is_dummy=False,
        )
    fast.assert_not_called()
    assert state.record is not None

    # Recheck the same eligible pass with each incompatible layout in isolation.
    args = record.call_args.args
    host = args[1]
    assert not host.locality_domain_reorder and attn.num_contexts == batch.num_context_requests == 0
    state.invalidate()
    host.locality_domain_reorder = True
    preparer._record_steady_mtp(*args)
    assert state.record is None
    host.locality_domain_reorder = False
    # Some backends count extend requests as chunked context rows.
    attn.num_contexts = len(requests)
    preparer._record_steady_mtp(*args)
    assert state.record is None


def _compare_dynamic_steps(
    arms: dict,
    rows: list,
    manager: KVCacheManagerV2,
    resources: ResourceManager,
    t: int,
    exchanges: list | None,
    *,
    pinned: bool,
) -> None:
    """Compare every step with a full prepare, including the first steady step after a join."""
    a, b, c = rows[:3]
    if len(rows) > 3:
        pad = rows[-1]
    else:
        (pad,) = manager.add_dummy_requests(
            [9], token_nums=[1], is_gen=True, max_num_draft_tokens=t - 1
        )
        pad.is_cuda_graph_dummy = True
    batch = ScheduledRequests()
    gen = torch.Generator(device="cuda").manual_seed(7)
    producer = torch.cuda.Stream()
    previous_slots = [5, 2, 7]
    a.py_draft_tokens = list(range(41, 41 + t - 1))
    c.py_draft_tokens = list(range(81, 81 + t - 1))
    # Shrink, admit one request, verify, then admit two requests in front of a survivor.
    schedule = [
        ([a, b, c], 0),
        ([c, b], 0),
        ([a, c, b], 1),
        ([a, c, b], 0),
        ([b], 0),
        ([c, a, b], 2),
        ([a, b, c], 0),
    ]
    # A record, a shrink and one mixed arrival exercise dispatch with pageable slabs.
    if not pinned:
        schedule = schedule[:3]
    history = {name: {r.py_seq_slot: t - 1 for r in (a, b, c)} for name in arms}
    for step, (live, num_new) in enumerate(schedule):
        batch.generation_requests = live + [pad] * (len(rows) - len(live))
        stored = _previous_step_tensors(gen, t)
        previous = _with_output_rows(stored, previous_slots)
        previous.stores_ready = torch.cuda.Event()
        # Publish slot stores on a separate stream. The output rows remain on the main stream.
        producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(producer):
            previous.new_tokens = stored.new_tokens.clone()
            previous.next_draft_tokens = stored.next_draft_tokens.clone()
            previous.new_tokens_lens = stored.new_tokens_lens.clone()
            previous.stores_ready.record()
        states = {}
        for name, (preparer, attn, spec) in arms.items():
            if name == "full":
                preparer._steady_mtp.invalidate()
            # The two arms share request objects, but must carry their own history across reorders.
            for index, request in enumerate(live):
                request.py_real_draft_len = (
                    0 if index < num_new else history[name][request.py_seq_slot]
                )
            expected_probs = None
            if not preparer._mark_real_drafts or spec.draft_probs is not None:
                # Distinct proposals expose a stale joining slot or a clobbered verifier.
                probs = spec.draft_probs
                proposals = torch.eye(spec.vocab_size, device=probs.device)
                probs.copy_(proposals[1 : len(probs) + 1, None, :])
                expected_probs = probs.clone()
                if not preparer._mark_real_drafts:
                    for request in live[:num_new]:
                        expected_probs[request.py_seq_slot] = proposals[0]
            for request in live[:num_new]:
                request.py_batch_idx = None
                request.py_needs_onehot_draft_probs = True
            with (
                patch.object(
                    preparer,
                    "_apply_steady_mtp_fast_prepare",
                    wraps=preparer._apply_steady_mtp_fast_prepare,
                ) as fast,
                patch.object(
                    torch.cuda.Stream,
                    "wait_event",
                    autospec=True,
                    side_effect=torch.cuda.Stream.wait_event,
                ) as wait,
                patch.object(
                    steady_spec_prepare, "stage_steady_inputs", wraps=stage_steady_inputs
                ) as stage,
            ):
                order = Mock()
                order.attach_mock(wait, "wait")
                order.attach_mock(stage, "stage")
                prepared = preparer.prepare_inputs(
                    batch,
                    manager,
                    attn,
                    spec,
                    previous,
                    resource_manager=resources,
                    enable_spec_decode=True,
                    runtime_draft_len=t - 1,
                    is_dummy=False,
                )
            # Without pinned memory every changed batch falls back. A full mixed step
            # cannot seed the next steady step, either.
            assert fast.called == (name == "steady" and step > 0 and pinned)
            wait.assert_any_call(torch.cuda.current_stream(), previous.stores_ready)
            if fast.called:
                events = [
                    method
                    for method, args, _ in order.mock_calls
                    if method == "stage" or (method == "wait" and args[1] is previous.stores_ready)
                ]
                # A row reader can stage before the producer finishes. A store reader cannot.
                assert events == (["stage", "wait"] if step == 3 else ["wait", "stage"])
                dynamic = fast.call_args.kwargs["dynamic"]
                if step == 3:
                    assert dynamic is None
                else:
                    assert dynamic == (len(live), num_new)
            for request in live:
                assert request.py_batch_idx == request.py_seq_slot
                assert not request.py_needs_onehot_draft_probs
            if expected_probs is not None:
                assert torch.equal(spec.draft_probs, expected_probs), (name, step)
            if preparer._mark_real_drafts:
                history[name] = {r.py_seq_slot: r.py_real_draft_len for r in live}
                assert spec.real_draft_rows.tolist() == [False] * num_new + [True] * (
                    len(rows) - num_new
                )
                if spec.use_rejection_sampling:
                    assert spec.draft_prob_lens.tolist() == (
                        [0] * num_new
                        + [t - 1] * (len(live) - num_new)
                        + [0] * (len(rows) - len(live))
                    )
                if fast.called:
                    assert preparer._steady_mtp.record.has_placeholder_drafts == bool(num_new)
            inputs = preparer.preprocess_inputs(
                prepared.kwargs, enable_spec_decode=True, runtime_draft_len=t - 1
            )
            states[name] = _step_state(preparer, inputs, attn, spec, len(rows), t)
            # Full mixed passes clear the skip key. A steady pass must key the actual page table.
            keys = states[name].pop("attn._steady_block_table_keys")
            if not fast.called and num_new:
                assert keys == (None, None)
            else:
                assert keys == (manager.batch_block_table_key(attn.request_ids), None)
            states[name]["previous_ids"] = preparer.previous_request_ids
        if exchanges is not None:
            assert len(exchanges) == 2 * (step + 1), (step, exchanges)
        mismatches = [
            key for key in states["full"] if not _same(states["full"][key], states["steady"][key])
        ]
        assert not mismatches, (step, mismatches)
        previous_slots = [request.py_seq_slot for request in live]
    if len(rows) == 3:
        manager.free_resources(pad)
