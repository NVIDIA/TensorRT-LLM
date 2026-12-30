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
"""The one-launch store scatter and the side-stream snapshot hold what four ``index_copy_`` write."""

import os
import subprocess
import sys
import types
from contextlib import ExitStack

import pytest
import torch
from cuda.bindings import runtime as cudart

from tensorrt_llm._torch.kernels.spec_step_copies.op import slot_scatter_supported
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
from tensorrt_llm._torch.speculative.interface import NONFINITE_REQUEST_FLAGS_KEY
from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler
from tensorrt_llm._torch.speculative.spec_store_scatter import spec_store_scatter
from tensorrt_llm._torch.utils import make_weak_ref
from tensorrt_llm._utils import CUASSERT, TensorWrapper, convert_to_torch_tensor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
requires_slot_scatter = pytest.mark.skipif(
    not slot_scatter_supported(), reason="SlotScatter must be available on the current device"
)

WIDTH, SLOTS, DRAFT = 6, 8, 5


def _index_copy_store():
    def full(*shape):
        return torch.full(shape, -1, dtype=torch.int32, device="cuda")

    return types.SimpleNamespace(
        new_tokens=full(WIDTH, SLOTS, 1),
        next_new_tokens=full(WIDTH, SLOTS, 1),
        next_draft_tokens=full(SLOTS, DRAFT),
        new_tokens_lens=full(SLOTS),
    )


def test_scatter_matches_index_copy_with_strided_sources():
    gen = torch.Generator(device="cuda").manual_seed(0)

    def ints(*shape):
        return torch.randint(0, 1 << 20, shape, generator=gen, device="cuda", dtype=torch.int32)

    slots = torch.tensor([5, 0, 3], dtype=torch.long, device="cuda")
    new_tokens = ints(4, 2 * WIDTH)[1:, ::2]  # strided rows and columns
    next_new = ints(3, WIDTH)
    lens = ints(6)[::2]
    drafts = ints(3, DRAFT)
    expected = _index_copy_store()
    expected.new_tokens.squeeze(-1).T.index_copy_(0, slots, new_tokens)
    expected.next_new_tokens.squeeze(-1).T.index_copy_(0, slots, next_new)
    expected.new_tokens_lens.index_copy_(0, slots, lens)
    expected.next_draft_tokens.index_copy_(0, slots, drafts)
    store = SpecSampler.Store.allocate(
        num_slots=SLOTS, accepted_len=WIDTH, draft_len=DRAFT, beam_width=1
    )
    store.host_read.fill_(-1)
    store.next_new_tokens.fill_(-1)
    spec_store_scatter(
        slots,
        new_tokens,
        next_new,
        lens,
        drafts,
        store.new_tokens.squeeze(-1),
        store.next_new_tokens.squeeze(-1),
        store.new_tokens_lens,
        store.next_draft_tokens,
    )
    for name in ("new_tokens", "next_new_tokens", "new_tokens_lens", "next_draft_tokens"):
        assert torch.equal(getattr(store, name), getattr(expected, name)), name


def _step(seed, slots=(6, 2)):
    requests = [
        types.SimpleNamespace(
            py_seq_slot=slot,
            py_draft_tokens=[0] * 3,
            py_draft_tokens_effective_len=None,
            py_verify_len=None,
        )
        for slot in slots
    ]
    scheduled = types.SimpleNamespace(
        context_requests_chunking=[], context_requests_last_chunk=[], generation_requests=requests
    )
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def ints(*shape):
        return torch.randint(0, 1000, shape, generator=gen, device="cuda", dtype=torch.int32)

    outputs = {
        "new_tokens": ints(len(slots), 4),
        "new_tokens_lens": ints(len(slots)) % 4 + 1,
        "next_draft_tokens": ints(len(slots), 3),
        "next_new_tokens": ints(len(slots), 4),
        "native_uniform_verify": True,
    }
    return scheduled, outputs


def _expected_host(scheduled, outputs):
    """What the store holds after the step, by four index_copy_ on the old layout."""
    store = _index_copy_store()
    slots = torch.tensor(
        [r.py_seq_slot for r in scheduled.generation_requests], dtype=torch.long, device="cuda"
    )
    pad = torch.nn.functional.pad
    store.new_tokens.squeeze(-1).T.index_copy_(0, slots, pad(outputs["new_tokens"], (0, WIDTH - 4)))
    store.new_tokens_lens.index_copy_(0, slots, outputs["new_tokens_lens"])
    store.next_draft_tokens.index_copy_(0, slots, pad(outputs["next_draft_tokens"], (0, DRAFT - 3)))
    return {name: getattr(store, name).cpu() for name in ("new_tokens", "new_tokens_lens")}, store


def _sampler():
    args = TorchSampler.Args(
        max_seq_len=128,
        max_draft_len=WIDTH - 1,
        max_num_sequences=SLOTS,
        max_beam_width=1,
        max_total_draft_tokens=DRAFT,
    )
    sampler = SpecSampler(args)
    sampler.store.host_read.fill_(-1)
    return sampler


def _assert_step(state, scheduled, outputs):
    want, store = _expected_host(scheduled, outputs)
    slots = [r.py_seq_slot for r in scheduled.generation_requests]
    for slot in slots:
        # Only the accepted tokens are part of the store; the slot-scatter kernel zeroes the rest.
        accepted = int(want["new_tokens_lens"][slot])
        assert torch.equal(
            state.host.new_tokens[:accepted, slot], want["new_tokens"][:accepted, slot]
        )
    assert torch.equal(state.host.new_tokens_lens[slots], want["new_tokens_lens"][slots])
    assert torch.equal(state.host.next_draft_tokens[slots], store.next_draft_tokens.cpu()[slots])


def test_sample_async_snapshots_the_store_on_the_side_stream():
    sampler = _sampler()
    for seed, slots in enumerate(((6, 2), (6, 2), (6,), (6, 7), (7, 6))):
        scheduled, outputs = _step(seed, slots)
        state = sampler.sample_async(scheduled, outputs, [])
        assert state.sampler_event.side_stream_event is not None
        state.sampler_event.synchronize()
        _assert_step(state, scheduled, outputs)


@requires_slot_scatter
def test_side_stream_scatter_from_graph_output_views():
    sampler = _sampler()
    sampler.stores_on_side_stream = True
    scheduled, eager = _step(5)
    with ExitStack() as allocations:
        captured = dict(eager)
        tensors = {name: value for name, value in eager.items() if isinstance(value, torch.Tensor)}
        # Use graph output buffers outside the PyTorch allocator's ownership.
        for name, value in tensors.items():
            (ptr,) = CUASSERT(cudart.cudaMalloc(value.numel() * value.element_size()))
            allocations.callback(cudart.cudaFree, ptr)
            captured[name] = convert_to_torch_tensor(TensorWrapper(ptr, value.dtype, value.shape))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for name, value in tensors.items():
                captured[name].copy_(value)
        outputs = make_weak_ref(captured)
        graph.replay()
        state = sampler.sample_async(scheduled, outputs, [])
        assert state.device.stores_ready is not None
        state.sampler_event.synchronize()
        _assert_step(state, scheduled, eager)


@requires_slot_scatter
def test_side_stream_scatter_copies_each_replays_nonfinite_flags():
    """Replays that each wait on the previous step's stores_ready, as the next step's staging does, report their own
    non-finite flags (a graph output the next replay rewrites)."""
    sampler = _sampler()
    sampler.stores_on_side_stream = True
    scheduled, eager = _step(5)
    flags = torch.zeros(len(scheduled.generation_requests), dtype=torch.bool, device="cuda")
    eager[NONFINITE_REQUEST_FLAGS_KEY] = flags
    with ExitStack() as allocations:
        captured = dict(eager)
        tensors = {name: value for name, value in eager.items() if isinstance(value, torch.Tensor)}
        for name, value in tensors.items():
            (ptr,) = CUASSERT(cudart.cudaMalloc(value.numel() * value.element_size()))
            allocations.callback(cudart.cudaFree, ptr)
            captured[name] = convert_to_torch_tensor(TensorWrapper(ptr, value.dtype, value.shape))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for name, value in tensors.items():
                captured[name].copy_(value)
        outputs = make_weak_ref(captured)
        states = []
        for bad in (0, 1):
            flags.zero_()
            flags[bad] = True
            if states:
                torch.cuda.current_stream().wait_event(states[-1].device.stores_ready)
            graph.replay()
            states.append(sampler.sample_async(scheduled, outputs, []))
        for state in states:
            state.sampler_event.synchronize()
            _assert_step(state, scheduled, eager)
    assert [state.host.nonfinite_request_flags.tolist() for state in states] == [
        [True, False],
        [False, True],
    ]


@requires_slot_scatter
def test_graph_output_scatter_under_cuda_malloc_async():
    if torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
        pytest.skip("already running under cudaMallocAsync")
    config = "backend:cudaMallocAsync"
    env = dict(os.environ, PYTORCH_ALLOC_CONF=config, PYTORCH_CUDA_ALLOC_CONF=config)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{__file__}::test_side_stream_scatter_from_graph_output_views",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-3000:]
