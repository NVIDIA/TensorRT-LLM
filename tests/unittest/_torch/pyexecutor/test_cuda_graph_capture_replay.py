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
"""Tests for CUDAGraphRunner.capture()/replay(), the shared_static_tensors they
share, the opt-in strict buffer-stability check, and the capture-allowed gate.

TestCaptureReplayStaticTensors guards against a missing copy_ in replay()
leaving shared_static_tensors stale or poisoned at the fixed addresses the
captured graph reads from.

TestStrictBufferCheck guards a different staleness class: attn_metadata/
spec_metadata tensor attributes aren't copied into by replay() at all, so
TLLM_CUDA_GRAPH_STRICT_BUFFERS checks their data_ptr() stays stable across
replay() calls, catching a rebind (vs. an in-place update) to stale memory.

TestCaptureAllowedGate guards allow_capture(): live capture must stay
confined to warmup, since capturing outside it could resize shared buffers
and invalidate addresses already baked into other graphs.
"""

from types import SimpleNamespace

import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner
from _torch.pyexecutor.engine_test_utils import DummyModel
from profiler_test_utils import select_regions

from tensorrt_llm import _profiler as profiler
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.models.modeling_qwen2vl import _prepare_qwen_vl_mrope_config
from tensorrt_llm._torch.pyexecutor import cuda_graph_runner as cuda_graph_runner_module
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    EncoderCUDAGraphRunner,
    EncoderCUDAGraphRunnerConfig,
    KeyType,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import (
    prepare_attn_metadata_for_draft_replay,
    restore_attn_metadata_after_draft_replay,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

SENTINEL = -12345


class TestCaptureReplayStaticTensors:
    """Invariants CUDAGraphRunner.capture()/replay() must uphold for
    shared_static_tensors: every key present at capture time is fully
    overwritten on every replay() call, so a captured graph never reads
    stale or poisoned data.
    """

    def _make_inputs(self, attn_metadata, num_tokens, batch_size, value, use_mrope=False):
        input_ids = torch.full((num_tokens,), value, device="cuda", dtype=torch.int32)
        if use_mrope:
            position_ids = torch.full((3, 1, num_tokens), value, device="cuda", dtype=torch.int32)
        else:
            position_ids = torch.full((1, num_tokens), value, device="cuda", dtype=torch.int32)
        inputs = {
            "attn_metadata": attn_metadata,
            "input_ids": input_ids,
            "position_ids": position_ids,
        }
        if use_mrope:
            inputs["mrope_delta_read_seq_slots"] = torch.full(
                (batch_size,), value, device="cuda", dtype=torch.long
            )
        return inputs

    def _captured_region(self, runner, tensor_key, buffer, num_tokens, batch_size):
        # Mirrors the slicing CUDAGraphRunner.capture() applies to each
        # shared static tensor when it builds the graph's fixed-address
        # inputs i.e. the exact region the captured graph reads.
        if tensor_key == "input_ids":
            return buffer[:num_tokens]
        if tensor_key == "position_ids":
            return buffer[..., :num_tokens]
        if tensor_key == "mrope_delta_read_seq_slots":
            return buffer[: batch_size * runner.max_beam_width]
        raise AssertionError(f"Unhandled shared static tensor key: {tensor_key!r}")

    @pytest.mark.parametrize("use_mrope", [False, True])
    def test_replay_overwrites_poisoned_static_tensors(self, use_mrope):
        """replay() must overwrite every shared static tensor's captured
        region; none may be left holding the sentinel poison value.
        """
        batch_size = 1
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=use_mrope)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)

        # Identity, not equality, is what replay() checks against the
        # metadata captured for this key.
        attn_metadata = object()

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=use_mrope),
        )

        for buffer in runner.shared_static_tensors.values():
            buffer.fill_(SENTINEL)
        for tensor_key, buffer in runner.shared_static_tensors.items():
            assert torch.all(buffer == SENTINEL), (
                f"shared_static_tensors[{tensor_key!r}] did not take the "
                "sentinel fill; the poison-fill step is broken, so "
                "this test cannot detect a missing copy_ in replay()."
            )

        runner.replay(
            key,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=2, use_mrope=use_mrope),
        )

        for tensor_key, buffer in runner.shared_static_tensors.items():
            region = self._captured_region(runner, tensor_key, buffer, num_tokens, batch_size)
            assert not torch.any(region == SENTINEL), (
                f"replay() left sentinel values in "
                f"shared_static_tensors[{tensor_key!r}]; a static input may "
                "be missing its copy_ in replay()."
            )

    @pytest.mark.parametrize("use_mrope", [False, True])
    def test_replay_rejects_input_ids_length_mismatch(self, use_mrope):
        """A shorter input_ids must raise, not silently leave a stale tail
        in the static input buffer."""
        batch_size = 4
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=use_mrope, max_num_tokens=128)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=use_mrope),
        )

        with pytest.raises(ValueError, match="tokens"):
            runner.replay(
                key,
                self._make_inputs(
                    attn_metadata, num_tokens - 1, batch_size, value=2, use_mrope=use_mrope
                ),
            )

    @pytest.mark.parametrize("use_mrope", [False, True])
    def test_replay_rejects_position_ids_shape_mismatch(self, use_mrope):
        """A position_ids whose shape doesn't match input_ids' seqlen must
        raise, rather than letting torch.Tensor.copy_() silently broadcast a
        singleton axis across the static buffer.
        """
        batch_size = 4
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=use_mrope, max_num_tokens=128)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=use_mrope),
        )

        replay_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=2, use_mrope=use_mrope
        )
        # Collapse the token axis to a broadcastable singleton, mirroring the
        # shape bug copy_() would otherwise silently paper over.
        if use_mrope:
            replay_inputs["position_ids"] = torch.full(
                (3, 1, 1), 2, device="cuda", dtype=torch.int32
            )
        else:
            replay_inputs["position_ids"] = torch.full((1, 1), 2, device="cuda", dtype=torch.int32)

        with pytest.raises(ValueError, match="position_ids"):
            runner.replay(key, replay_inputs)

    def test_replay_rejects_mrope_delta_read_seq_slots_length_mismatch(self):
        """A short mrope_delta_read_seq_slots must raise, not silently leave
        a stale tail in the static buffer.

        Unlike position_ids, its copy extent comes from the caller-supplied
        tensor's own shape rather than from input_ids' seqlen, so it needs
        its own check.
        """
        batch_size = 4
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=True, max_num_tokens=128)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=True),
        )

        with pytest.raises(ValueError, match="mrope_delta_read_seq_slots"):
            runner.replay(
                key,
                self._make_inputs(
                    attn_metadata, num_tokens, batch_size - 2, value=2, use_mrope=True
                ),
            )

    def test_replay_mrope_delta_read_seq_slots_omission_after_capture(self):
        """A replay that omits mrope_delta_read_seq_slots must fill the
        static buffer with the reserved dummy seq slot (a permanently-zero
        delta, per model_engine.py's mrope_dummy_seq_slot fast path) rather
        than leaving it at whatever (here: uninitialized) value it held.
        """
        batch_size = 1
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=True, max_num_tokens=8)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()
        dummy_seq_slot = runner.config.num_seq_slots

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=True),
        )

        # use_mrope=True keeps position_ids 3D, matching what a real caller
        # always sends for an MRoPE-capable model; only
        # mrope_delta_read_seq_slots is conditionally omitted, so we delete
        # just that key rather than passing use_mrope=False.
        replay_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=2, use_mrope=True
        )
        del replay_inputs["mrope_delta_read_seq_slots"]

        runner.replay(key, replay_inputs)

        static_buf = runner.shared_static_tensors["mrope_delta_read_seq_slots"]
        assert static_buf[:batch_size].tolist() == [dummy_seq_slot] * batch_size

    def test_replay_mrope_delta_read_seq_slots_omission_after_prior_replay(self):
        """A replay that omits mrope_delta_read_seq_slots after a prior
        replay carried real slot values must overwrite the static buffer
        with the dummy seq slot, not leave the previous request's stale
        values in place.
        """
        batch_size = 1
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=True)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()
        dummy_seq_slot = runner.config.num_seq_slots

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=True),
        )

        runner.replay(
            key,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=2, use_mrope=True),
        )
        static_buf = runner.shared_static_tensors["mrope_delta_read_seq_slots"]
        assert static_buf[:batch_size].tolist() == [2] * batch_size

        # See the omission-after-capture test above for why use_mrope=True is
        # kept here (3D position_ids) while only the delta-slots key is
        # deleted.
        replay_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=3, use_mrope=True
        )
        del replay_inputs["mrope_delta_read_seq_slots"]

        runner.replay(key, replay_inputs)

        assert static_buf[:batch_size].tolist() == [dummy_seq_slot] * batch_size

    def test_replay_reads_mrope_deltas_above_token_budget(self):
        """Overlap headroom seats more requests than max_num_tokens. A graph
        replay must read the engine's delta for a seat above that budget, and
        the zero padding entry after the last seat, as eager execution does.
        """

        class Model(MultimodalModelMixin, DummyModel):
            pass

        batch_size = 1
        max_num_tokens = 8
        engine = SimpleNamespace(
            model=Model(torch.float16, rope_scaling={"type": "mrope"}),
            mapping=Mapping(),
            batch_size=max_num_tokens,
            max_num_tokens=max_num_tokens,
            max_beam_width=1,
            llm_args=SimpleNamespace(
                disable_overlap_scheduler=False,
                kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
            ),
        )
        ModelEngine._init_seq_slots(engine)
        num_seq_slots = engine.max_num_seq_slots
        seat = num_seq_slots - 1
        assert seat > max_num_tokens
        deltas = engine.model._mrope_deltas
        # A distinct delta per seat, so a wrong index cannot match.
        deltas[:num_seq_slots] = -torch.arange(
            1, num_seq_slots + 1, dtype=torch.int32, device="cuda"
        )

        runner = create_mock_cuda_graph_runner(
            batch_size, use_mrope=True, max_num_tokens=max_num_tokens, num_seq_slots=num_seq_slots
        )
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()

        def forward_fn(inputs):
            mrope_config = _prepare_qwen_vl_mrope_config(
                multimodal_params=[],
                num_generation_requests=batch_size,
                position_ids=inputs["position_ids"],
                rotary_emb=None,
                mrope_position_deltas_cache=deltas,
                mrope_rotary_cos_sin_workspace=None,
                mrope_delta_read_seq_slots=inputs["mrope_delta_read_seq_slots"],
            )
            return mrope_config["mrope_position_deltas"]

        runner.capture(
            key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=0, use_mrope=True),
        )

        replay_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=seat, use_mrope=True
        )
        replayed = runner.replay(key, replay_inputs).clone()
        torch.testing.assert_close(replayed, forward_fn(replay_inputs))
        assert replayed.flatten().tolist() == [-num_seq_slots]

        # Without slots, replay reads the padding entry at index num_seq_slots.
        padding_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=0, use_mrope=True
        )
        del padding_inputs["mrope_delta_read_seq_slots"]
        padded = runner.replay(key, padding_inputs).clone()
        padding_inputs["mrope_delta_read_seq_slots"] = torch.full(
            (batch_size,), num_seq_slots, device="cuda", dtype=torch.long
        )
        torch.testing.assert_close(padded, forward_fn(padding_inputs))
        assert padded.flatten().tolist() == [0]

    @pytest.mark.skipif(
        not profiler.custom_region_enabled("workflow"),
        reason="workflow decorators must be selected before importing their owners",
    )
    @pytest.mark.parametrize("kind", ["decoder", "encoder"])
    def test_replay_output_reflects_latest_inputs(
        self, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        """Workflow scopes must preserve real capture and changed-input replay."""
        select_regions(monkeypatch, "workflow")
        if kind == "decoder":
            runner = create_mock_cuda_graph_runner(batch_size=1, use_mrope=False)
            key = KeyType(batch_size=1, draft_len=0)
            attn_metadata = object()
        else:
            runner = EncoderCUDAGraphRunner(
                EncoderCUDAGraphRunnerConfig(
                    use_cuda_graph=True,
                    cuda_graph_padding_enabled=False,
                    cuda_graph_batch_sizes=[1],
                    cuda_graph_num_tokens=[1],
                    cuda_graph_seq_lens=[1],
                    max_cuda_graph_batch_size=1,
                    max_cuda_graph_num_tokens=1,
                    max_num_tokens=1,
                    max_seq_len=1,
                    feature_shape=(1,),
                    feature_dtype=torch.float32,
                    fixed_seq_len=1,
                )
            )
            key = (1, 1, 1)
            attn_metadata = SimpleNamespace(
                _seq_lens=torch.ones(1, dtype=torch.int32),
                _seq_lens_cuda=torch.ones(1, device="cuda", dtype=torch.int32),
            )

        def make_inputs(value: int) -> dict:
            if kind == "decoder":
                return self._make_inputs(attn_metadata, 1, 1, value=value)
            return {
                "attn_metadata": attn_metadata,
                "input_features": [torch.full((1, 1), value, dtype=torch.float32)],
            }

        def model_call(
            *,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor,
            attn_metadata: object,
            moe_graph_padding: torch.Tensor | None,
        ) -> torch.Tensor:
            assert moe_graph_padding is None
            return input_ids.clone() + position_ids.clone()

        decoder = DecoderRunner.__new__(DecoderRunner)
        decoder._model_caller = model_call
        decoder._eager_workspace_reclaimer = None
        decoder._moe_workspace_reclaimer = None
        decoder._inputs = SimpleNamespace(moe_graph_padding=None)

        def forward_fn(inputs: dict) -> torch.Tensor:
            if kind == "decoder":
                return DecoderRunner._model_forward(decoder, is_dummy=True, **inputs)
            return inputs["input_features"] * 2

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as trace:
            runner.capture(key, forward_fn, make_inputs(5))
            for value, expected in ((1, 2), (2, 4)):
                output = runner.replay(key, make_inputs(value))
                torch.testing.assert_close(
                    output, torch.full((1, 1), expected, device="cuda", dtype=output.dtype)
                )
        names = [
            event.name
            for event in trace.events()
            if event.device_type == torch.autograd.DeviceType.CPU
        ]
        assert names.count("trtllm::cuda_graph_capture") == 1
        assert names.count("trtllm::cuda_graph_replay") == 2
        if kind == "decoder":
            assert names.count("trtllm::model_forward") == runner.WARMUP_STEPS + 1

    def test_capture_after_the_warmup_only_pass_skips_its_warmup_forwards(self) -> None:
        """With skip_capture_warmup, a capture after the warmup-only pass ran its shape runs no
        eager forward before the stream capture, and the graph replays like the eager forward."""
        batch_size = 1
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=False)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = _MetadataStub(1)
        capturing: list[bool] = []

        def forward_fn(inputs: dict) -> torch.Tensor:
            capturing.append(torch.cuda.is_current_stream_capturing())
            return inputs["input_ids"].clone() + inputs["position_ids"][...,].clone()

        # The warmup-only pass runs its forwards whatever the flag says.
        runner.skip_capture_warmup = True
        runner.is_warmup_only = True
        runner.capture(
            key, forward_fn, self._make_inputs(attn_metadata, num_tokens, batch_size, value=5)
        )
        runner.is_warmup_only = False
        assert capturing == [False] * runner.WARMUP_STEPS
        capturing.clear()

        runner.capture(
            key, forward_fn, self._make_inputs(attn_metadata, num_tokens, batch_size, value=5)
        )
        assert capturing == [True]

        logits_cuda_graph = runner.replay(
            key, self._make_inputs(attn_metadata, num_tokens, batch_size, value=2)
        )
        logits_eager = forward_fn(self._make_inputs(attn_metadata, num_tokens, batch_size, value=2))
        torch.testing.assert_close(logits_cuda_graph, logits_eager)

    @pytest.mark.parametrize("use_mrope", [False, True])
    def test_capture_overwrites_stale_static_tensors_from_prior_replay(self, use_mrope):
        """capture() must populate static token inputs before warmup so a second
        graph does not read stale values left by an earlier replay()."""
        batch_size = 4
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=use_mrope, max_num_tokens=16)
        long_key = KeyType(batch_size=batch_size, draft_len=0, short_seq_len_mode=False)
        short_key = KeyType(batch_size=batch_size, draft_len=0, short_seq_len_mode=True)
        num_tokens = runner._get_num_tokens_for_key(long_key)
        attn_metadata = object()

        seen_during_warmup = []

        def forward_fn(inputs):
            if not torch.cuda.is_current_stream_capturing():
                snapshot = {
                    "input_ids": inputs["input_ids"].clone(),
                    "position_ids": inputs["position_ids"].clone(),
                }
                if use_mrope:
                    snapshot["mrope_delta_read_seq_slots"] = inputs[
                        "mrope_delta_read_seq_slots"
                    ].clone()
                seen_during_warmup.append(snapshot)
            return inputs["input_ids"].clone() + inputs["position_ids"].reshape(-1)[:num_tokens]

        runner.capture(
            long_key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=use_mrope),
        )
        runner.replay(
            long_key,
            self._make_inputs(
                attn_metadata, num_tokens, batch_size, value=500, use_mrope=use_mrope
            ),
        )

        seen_during_warmup.clear()
        short_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=7, use_mrope=use_mrope
        )
        runner.capture(short_key, forward_fn, short_inputs)

        assert len(seen_during_warmup) == runner.WARMUP_STEPS
        for snapshot in seen_during_warmup:
            assert torch.equal(snapshot["input_ids"], short_inputs["input_ids"])
            assert torch.equal(snapshot["position_ids"], short_inputs["position_ids"])
            if use_mrope:
                assert torch.equal(
                    snapshot["mrope_delta_read_seq_slots"],
                    short_inputs["mrope_delta_read_seq_slots"],
                )

        replayed = runner.replay(
            short_key,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=9, use_mrope=use_mrope),
        )
        torch.testing.assert_close(
            replayed, torch.full((num_tokens,), 18, device="cuda", dtype=torch.int32)
        )

    @pytest.mark.parametrize("use_mrope", [False, True])
    def test_capture_short_inputs_pad_stale_tail(self, use_mrope):
        """capture() with fewer tokens or MRoPE slots than the bucket must clear
        the stale tail left by a prior replay()."""
        batch_size = 4
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=use_mrope, max_num_tokens=16)
        first_key = KeyType(batch_size=batch_size, draft_len=0, short_seq_len_mode=False)
        second_key = KeyType(batch_size=batch_size, draft_len=0, short_seq_len_mode=True)
        num_tokens = runner._get_num_tokens_for_key(first_key)
        attn_metadata = object()
        dummy_seq_slot = runner.config.num_seq_slots

        seen = []

        def forward_fn(inputs):
            if not torch.cuda.is_current_stream_capturing():
                snapshot = {
                    "input_ids": inputs["input_ids"].clone(),
                    "position_ids": inputs["position_ids"].clone(),
                }
                if use_mrope:
                    snapshot["mrope_delta_read_seq_slots"] = inputs[
                        "mrope_delta_read_seq_slots"
                    ].clone()
                seen.append(snapshot)
            return inputs["input_ids"].clone()

        runner.capture(
            first_key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=use_mrope),
        )
        runner.replay(
            first_key,
            self._make_inputs(
                attn_metadata, num_tokens, batch_size, value=500, use_mrope=use_mrope
            ),
        )

        seen.clear()
        short_inputs = self._make_inputs(
            attn_metadata, num_tokens - 2, batch_size - 2, value=7, use_mrope=use_mrope
        )
        runner.capture(second_key, forward_fn, short_inputs)

        assert len(seen) == runner.WARMUP_STEPS
        last = seen[-1]
        assert last["input_ids"].tolist() == [7, 7, 1, 1]
        if use_mrope:
            assert last["position_ids"].tolist() == [[[7, 7, 0, 0]]] * 3
            assert last["mrope_delta_read_seq_slots"].tolist() == [
                7,
                7,
                dummy_seq_slot,
                dummy_seq_slot,
            ]
        else:
            assert last["position_ids"].tolist() == [[7, 7, 0, 0]]

    def test_capture_mrope_delta_read_seq_slots_none_resets_stale_slots(self):
        """capture() with mrope_delta_read_seq_slots=None must fill the static
        buffer with the dummy seq slot instead of keeping a prior replay's slots."""
        batch_size = 2
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=True, max_num_tokens=16)
        first_key = KeyType(batch_size=batch_size, draft_len=0, short_seq_len_mode=False)
        second_key = KeyType(batch_size=batch_size, draft_len=0, short_seq_len_mode=True)
        num_tokens = runner._get_num_tokens_for_key(first_key)
        attn_metadata = object()
        dummy_seq_slot = runner.config.num_seq_slots

        seen_slots = []

        def forward_fn(inputs):
            if not torch.cuda.is_current_stream_capturing():
                seen_slots.append(inputs["mrope_delta_read_seq_slots"].clone())
            return inputs["input_ids"].clone()

        runner.capture(
            first_key,
            forward_fn,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=True),
        )
        runner.replay(
            first_key,
            self._make_inputs(attn_metadata, num_tokens, batch_size, value=3, use_mrope=True),
        )

        seen_slots.clear()
        capture_inputs = self._make_inputs(
            attn_metadata, num_tokens, batch_size, value=4, use_mrope=True
        )
        capture_inputs["mrope_delta_read_seq_slots"] = None
        runner.capture(second_key, forward_fn, capture_inputs)

        assert len(seen_slots) == runner.WARMUP_STEPS
        assert seen_slots[-1].tolist() == [dummy_seq_slot] * batch_size

    def test_capture_without_token_inputs_succeeds(self):
        """Control: capture() still succeeds when initial_inputs omits token tensors."""
        batch_size = 1
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=False)
        key = KeyType(batch_size=batch_size, draft_len=0)
        attn_metadata = object()

        runner.capture(
            key,
            lambda inputs: inputs["input_ids"].clone() + inputs["position_ids"].reshape(-1),
            {"attn_metadata": attn_metadata},
        )
        assert key in runner.graphs

    def test_capture_rejects_invalid_static_input_shapes(self):
        """capture() must reject oversized input_ids, mismatched position_ids,
        and oversized mrope_delta_read_seq_slots."""
        batch_size = 2
        runner = create_mock_cuda_graph_runner(batch_size, use_mrope=True, max_num_tokens=16)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()

        def forward_fn(inputs):
            return inputs["input_ids"].clone()

        with pytest.raises(ValueError, match="input_ids"):
            runner.capture(
                key,
                forward_fn,
                self._make_inputs(
                    attn_metadata, num_tokens + 1, batch_size, value=1, use_mrope=True
                ),
            )

        bad_pos = self._make_inputs(attn_metadata, num_tokens, batch_size, value=1, use_mrope=True)
        bad_pos["position_ids"] = torch.ones((1, num_tokens), device="cuda", dtype=torch.int32)
        with pytest.raises(ValueError, match="position_ids"):
            runner.capture(key, forward_fn, bad_pos)

        with pytest.raises(ValueError, match="mrope_delta_read_seq_slots"):
            runner.capture(
                key,
                forward_fn,
                self._make_inputs(
                    attn_metadata, num_tokens, batch_size + 1, value=1, use_mrope=True
                ),
            )


class TestEngineBuffersAsStaticInputs:
    """With static_input_ids / static_position_ids, the graphs' static inputs are views of the engine's own buffers:
    the engine's writes are the graphs' inputs, and replay copies an input only when it is another tensor."""

    def test_graph_reads_the_engine_buffers(self):
        batch_size = 1
        engine_input_ids = torch.zeros((8,), device="cuda", dtype=torch.int32)
        engine_position_ids = torch.zeros((8,), device="cuda", dtype=torch.int32)
        runner = create_mock_cuda_graph_runner(
            batch_size,
            max_num_tokens=8,
            static_input_ids=engine_input_ids,
            static_position_ids=engine_position_ids,
        )
        assert runner.shared_static_tensors["input_ids"].data_ptr() == engine_input_ids.data_ptr()
        assert (
            runner.shared_static_tensors["position_ids"].data_ptr()
            == engine_position_ids.data_ptr()
        )
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = object()

        def forward_fn(inputs):
            return inputs["input_ids"] * 1000 + inputs["position_ids"][0]

        def engine_inputs():
            return {
                "attn_metadata": attn_metadata,
                "input_ids": engine_input_ids[:num_tokens],
                "position_ids": engine_position_ids[:num_tokens].unsqueeze(0),
            }

        engine_input_ids.fill_(3)
        engine_position_ids.fill_(4)
        runner.capture(key, forward_fn, engine_inputs())
        # The captured forward did not run, so the engine's buffers are as they were.
        assert engine_input_ids.tolist() == [3] * 8
        assert engine_position_ids.tolist() == [4] * 8

        engine_input_ids[:num_tokens] = 7
        engine_position_ids[:num_tokens] = 9
        output = runner.replay(key, engine_inputs())
        assert output.tolist() == [7009] * num_tokens

        # Another tensor as the input is copied into the engine's buffers, which the graph reads.
        other = {
            "attn_metadata": attn_metadata,
            "input_ids": torch.full((num_tokens,), 5, device="cuda", dtype=torch.int32),
            "position_ids": torch.full((1, num_tokens), 6, device="cuda", dtype=torch.int32),
        }
        output = runner.replay(key, other)
        assert output.tolist() == [5006] * num_tokens
        assert engine_input_ids[:num_tokens].tolist() == [5] * num_tokens

    @pytest.mark.parametrize(
        "input_ids, position_ids, use_mrope",
        [
            pytest.param(torch.int64, torch.int32, False, id="int64-input-ids"),
            pytest.param(torch.int32, None, False, id="no-position-ids"),
            pytest.param(torch.int32, torch.int32, True, id="mrope"),
            pytest.param("short", torch.int32, False, id="short"),
        ],
    )
    def test_unusable_engine_buffers_are_rejected(self, input_ids, position_ids, use_mrope):
        size = 0 if input_ids == "short" else 8  # the graphs need one token here
        dtype = torch.int32 if input_ids == "short" else input_ids
        with pytest.raises(ValueError):
            create_mock_cuda_graph_runner(
                1,
                use_mrope=use_mrope,
                max_num_tokens=8,
                static_input_ids=torch.zeros((size,), device="cuda", dtype=dtype),
                static_position_ids=None
                if position_ids is None
                else torch.zeros((8,), device="cuda", dtype=position_ids),
            )


class _MetadataStub:
    """Metadata stand-in with one graph-visible CUDA tensor; the strict check walks vars()."""

    def __init__(self, value: int):
        self.some_buf = torch.full((1,), value, device="cuda", dtype=torch.int32)


class _DraftReplayMetadataStub(TrtllmAttentionMetadata):
    """attn_metadata with only the fields the draft-replay helpers swap; skips __init__."""

    def __init__(self, value: int):
        self.draft_replay_swapped_attrs = {}
        self.kv_cache_manager = object()
        self.kv_cache_block_offsets = torch.full((1,), value, device="cuda", dtype=torch.int32)
        self.host_kv_cache_block_offsets = torch.zeros(1, dtype=torch.int32)
        self.draft_kv_cache_block_offsets = torch.full(
            (1,), value + 1000, device="cuda", dtype=torch.int32
        )
        self.some_alias = self.kv_cache_block_offsets
        self.enable_flash_mla = False

    def prepare_for_draft_forward(self):
        # Mirrors DSA's _fullkv aliases, rebound as a side effect of the swap.
        self.record_draft_swap("some_alias")
        self.some_alias = self.kv_cache_block_offsets
        return None


class TestStrictBufferCheck:
    """Graph-visible metadata tensors must keep their data_ptr() from capture to replay."""

    def _make_runner_and_inputs(self, monkeypatch, value):
        monkeypatch.setattr(cuda_graph_runner_module, "_STRICT_BUFFER_CHECK", True)
        batch_size = 1
        runner = create_mock_cuda_graph_runner(batch_size)
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = _MetadataStub(value)
        input_ids = torch.zeros((num_tokens,), device="cuda", dtype=torch.int32)
        position_ids = torch.zeros((1, num_tokens), device="cuda", dtype=torch.int32)
        inputs = {
            "attn_metadata": attn_metadata,
            "input_ids": input_ids,
            "position_ids": position_ids,
        }
        return runner, key, attn_metadata, inputs

    @staticmethod
    def _forward_reading_some_buf(fn_inputs):
        return fn_inputs["input_ids"].clone() + fn_inputs["attn_metadata"].some_buf

    def test_replay_accepts_in_place_update_to_graph_tensor(self, monkeypatch):
        """An in-place copy_() is accepted and the replay reads the new contents."""
        runner, key, attn_metadata, inputs = self._make_runner_and_inputs(monkeypatch, value=10)
        runner.capture(key, self._forward_reading_some_buf, inputs)

        attn_metadata.some_buf.copy_(torch.full_like(attn_metadata.some_buf, 99))

        output = runner.replay(key, inputs)

        assert output.item() == 99

    @pytest.mark.parametrize(
        "owner, to_none",
        [
            ("attn_metadata", False),
            ("attn_metadata", True),
            ("spec_metadata", False),
        ],
        ids=["rebound_tensor", "non_tensor", "spec_metadata"],
    )
    def test_replay_rejects_rebound_graph_attr(self, monkeypatch, owner, to_none):
        """Rebinding a graph-visible tensor attribute raises, naming the attribute."""
        runner, key, _, inputs = self._make_runner_and_inputs(monkeypatch, value=10)
        if owner == "spec_metadata":
            inputs["spec_metadata"] = _MetadataStub(value=20)

        runner.capture(key, self._forward_reading_some_buf, inputs)
        inputs[owner].some_buf = (
            None if to_none else torch.full((1,), 99, device="cuda", dtype=torch.int32)
        )

        with pytest.raises(RuntimeError, match="some_buf"):
            runner.replay(key, inputs)

    def test_postprocess_fn_follows_only_the_warmup_forwards(self, monkeypatch):
        """capture() calls postprocess_fn after each warmup forward, not after the captured one, so a rebind in it is
        what the graph bakes in and the strict check accepts it."""
        runner, key, _, inputs = self._make_runner_and_inputs(monkeypatch, value=10)
        calls = []

        def rebind(fn_inputs):
            calls.append(1)
            fn_inputs["attn_metadata"].some_buf = torch.full(
                (1,), 99, device="cuda", dtype=torch.int32
            )

        runner.capture(key, self._forward_reading_some_buf, inputs, postprocess_fn=rebind)

        assert len(calls) == runner.WARMUP_STEPS
        assert runner.replay(key, inputs).item() == 99

    def test_replay_accepts_swapped_attr_with_unchanged_saved_target(self, monkeypatch):
        """A swapped attr is validated via its saved target; clearing the swap flags it."""
        runner, key, attn_metadata, inputs = self._make_runner_and_inputs(monkeypatch, value=10)
        runner.capture(key, self._forward_reading_some_buf, inputs)

        # Keep the captured tensor alive so the graph doesn't read freed memory.
        captured_buf = attn_metadata.some_buf
        attn_metadata.some_buf = torch.full((1,), 99, device="cuda", dtype=torch.int32)

        attn_metadata.draft_replay_swapped_attrs = {"some_buf": captured_buf}
        # The graph still reads the captured buffer (10), not the rebound one (99).
        assert runner.replay(key, inputs).item() == 10

        attn_metadata.draft_replay_swapped_attrs = {}
        with pytest.raises(RuntimeError, match="some_buf"):
            runner.replay(key, inputs)
        del captured_buf

    def test_draft_replay_swapped_attrs_does_not_mask_other_rebinds(self, monkeypatch):
        """Exempting one swapped attr still flags a rebind of another attr."""
        runner, key, attn_metadata, inputs = self._make_runner_and_inputs(monkeypatch, value=10)
        attn_metadata.other_buf = torch.full((1,), 1, device="cuda", dtype=torch.int32)
        runner.capture(key, self._forward_reading_some_buf, inputs)

        captured_buf = attn_metadata.some_buf
        attn_metadata.some_buf = torch.full((1,), 99, device="cuda", dtype=torch.int32)
        attn_metadata.other_buf = torch.full((1,), 2, device="cuda", dtype=torch.int32)

        attn_metadata.draft_replay_swapped_attrs = {"some_buf": captured_buf}
        with pytest.raises(RuntimeError, match="other_buf"):
            runner.replay(key, inputs)

    def test_replay_skips_graph_temporary(self, monkeypatch):
        """A rebound graph temporary is ignored; other rebinds are still flagged."""
        runner, key, attn_metadata, inputs = self._make_runner_and_inputs(monkeypatch, value=10)
        attn_metadata.graph_temporary_attrs = frozenset({"tmp_buf"})
        attn_metadata.tmp_buf = torch.full((1,), 10, device="cuda", dtype=torch.int32)

        def forward_fn(fn_inputs):
            return fn_inputs["input_ids"].clone() + fn_inputs["attn_metadata"].tmp_buf

        runner.capture(key, forward_fn, inputs)

        # Keep the captured tensor alive so the graph doesn't read freed memory.
        captured_tmp_buf = attn_metadata.tmp_buf
        attn_metadata.tmp_buf = torch.full((1,), 99, device="cuda", dtype=torch.int32)
        assert runner.replay(key, inputs).item() == 10

        attn_metadata.some_buf = torch.full((1,), 99, device="cuda", dtype=torch.int32)
        with pytest.raises(RuntimeError, match="some_buf"):
            runner.replay(key, inputs)
        del captured_tmp_buf

    def _make_draft_replay_runner_and_inputs(self, monkeypatch, value):
        runner, key, _, inputs = self._make_runner_and_inputs(monkeypatch, value)
        attn_metadata = _DraftReplayMetadataStub(value)
        inputs["attn_metadata"] = attn_metadata
        draft_kv_cache_manager = SimpleNamespace(
            host_kv_cache_block_offsets=torch.zeros(1, dtype=torch.int32)
        )
        return runner, key, attn_metadata, inputs, draft_kv_cache_manager

    @staticmethod
    def _forward_reading_block_offsets(fn_inputs):
        return fn_inputs["input_ids"].clone() + fn_inputs["attn_metadata"].kv_cache_block_offsets

    @pytest.mark.parametrize("attr", ["kv_cache_block_offsets", "some_alias"])
    @pytest.mark.parametrize("replace_target", [False, True])
    def test_draft_swap_lifecycle(self, monkeypatch, attr, replace_target):
        """A valid draft swap replays; a target replaced after capture is flagged."""
        runner, key, attn_metadata, inputs, draft_mgr = self._make_draft_replay_runner_and_inputs(
            monkeypatch, value=10
        )
        runner.capture(key, self._forward_reading_block_offsets, inputs)

        # Keep the captured tensor alive so the graph doesn't read freed memory.
        captured_buf = attn_metadata.kv_cache_block_offsets
        if replace_target:
            setattr(attn_metadata, attr, torch.full((1,), 99, device="cuda", dtype=torch.int32))

        saved = prepare_attn_metadata_for_draft_replay(attn_metadata, draft_mgr)
        try:
            if replace_target:
                with pytest.raises(RuntimeError, match=attr):
                    runner.replay(key, inputs)
            else:
                assert runner.replay(key, inputs).item() == 10
        finally:
            restore_attn_metadata_after_draft_replay(attn_metadata, saved)
        del captured_buf

    def test_restore_clears_swapped_attrs_and_target_buffer(self, monkeypatch):
        """Restore leaves no swapped attrs behind and rebinds the target buffer."""
        _, _, attn_metadata, _, draft_mgr = self._make_draft_replay_runner_and_inputs(
            monkeypatch, value=10
        )
        target_buf = attn_metadata.kv_cache_block_offsets

        saved = prepare_attn_metadata_for_draft_replay(attn_metadata, draft_mgr)
        assert attn_metadata.draft_replay_swapped_attrs["kv_cache_block_offsets"] is target_buf
        assert attn_metadata.draft_replay_swapped_attrs["some_alias"] is target_buf
        assert attn_metadata.kv_cache_block_offsets is attn_metadata.draft_kv_cache_block_offsets

        # A repeated swap keeps the first recorded original.
        attn_metadata.swap_for_draft("kv_cache_block_offsets", torch.zeros(1, device="cuda"))
        assert attn_metadata.draft_replay_swapped_attrs["kv_cache_block_offsets"] is target_buf

        restore_attn_metadata_after_draft_replay(attn_metadata, saved)

        assert attn_metadata.draft_replay_swapped_attrs == {}
        assert attn_metadata.kv_cache_block_offsets is target_buf
        assert attn_metadata.some_alias is target_buf

    def test_cuda_graph_metadata_copy_has_own_swap_record(self):
        """A swap restored on a graph copy does not leak into the eager metadata's restore."""
        eager = TrtllmAttentionMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=None)
        graph = eager.create_cuda_graph_metadata(1)
        assert graph.draft_replay_swapped_attrs is not eager.draft_replay_swapped_attrs

        eager_buf = eager.kv_lens_cuda
        graph.swap_for_draft("kv_lens_cuda", torch.zeros_like(graph.kv_lens_cuda))
        graph.restore_draft_swaps()
        eager.swap_for_draft("kv_lens_cuda", torch.zeros_like(eager_buf))
        eager.restore_draft_swaps()

        assert eager.kv_lens_cuda is eager_buf


class TestStrictBufferCheckEnvVar:
    """TLLM_CUDA_GRAPH_STRICT_BUFFERS parsing; the tests above patch the flag directly."""

    @pytest.mark.parametrize("value, expected", [(None, False), ("1", True), ("true", False)])
    def test_env_var_controls_check(self, monkeypatch, value, expected):
        if value is None:
            monkeypatch.delenv("TLLM_CUDA_GRAPH_STRICT_BUFFERS", raising=False)
        else:
            monkeypatch.setenv("TLLM_CUDA_GRAPH_STRICT_BUFFERS", value)
        assert cuda_graph_runner_module._strict_buffer_check_enabled() is expected


class _AttnMetadataStub:
    """Stand-in for create_cuda_graph_metadata(); returns a copy with is_cuda_graph=True."""

    def __init__(self, is_cuda_graph: bool = False) -> None:
        self.is_cuda_graph = is_cuda_graph
        self.forward_scratch_buffers: Buffers | None = None

    def create_cuda_graph_metadata(
        self,
        max_batch_size: int,
        sub_cross_metadata: bool = False,
        max_draft_tokens: int = 0,
        buffers: Buffers | None = None,
        encode_only: bool = False,
        *,
        forward_scratch_buffers: Buffers | None = None,
    ) -> "_AttnMetadataStub":
        del max_batch_size, sub_cross_metadata, max_draft_tokens, buffers, encode_only
        metadata = _AttnMetadataStub(is_cuda_graph=True)
        metadata.forward_scratch_buffers = forward_scratch_buffers
        return metadata


def _make_generation_only_batch(req_id: int = 1) -> ScheduledRequests:
    """A generation-only batch, so maybe_get_cuda_graph consults the capture gate."""
    request = SimpleNamespace(
        py_request_id=req_id,
        py_draft_tokens=[],
        py_batch_idx=None,
    )
    batch = ScheduledRequests()
    batch.generation_requests = [request]
    return batch


class TestCaptureAllowedGate:
    """Capture is only possible inside allow_capture(), and the flag always resets."""

    def test_maybe_get_cuda_graph_falls_back_to_eager_outside_allow_capture(self):
        """An uncaptured key outside allow_capture() falls back to eager."""
        runner = create_mock_cuda_graph_runner(batch_size=1)
        batch = _make_generation_only_batch()
        assert runner._capture_allowed is False

        result = runner.maybe_get_cuda_graph(
            batch, enable_spec_decode=False, attn_metadata=object()
        )

        assert result == (None, None, None)

    def test_maybe_get_cuda_graph_prepares_capture_inside_allow_capture(self) -> None:
        """The same key inside allow_capture() returns graph metadata and a key."""
        runner = create_mock_cuda_graph_runner(batch_size=1)
        batch = _make_generation_only_batch()

        with runner.allow_capture():
            attn_metadata, spec_metadata, key = runner.maybe_get_cuda_graph(
                batch, enable_spec_decode=False, attn_metadata=_AttnMetadataStub()
            )

        assert key is not None
        assert attn_metadata is not None and attn_metadata.is_cuda_graph
        assert attn_metadata.forward_scratch_buffers is runner.forward_scratch_buffers
        assert spec_metadata is None

    def test_allow_capture_resets_flag_on_exception(self):
        """_capture_allowed resets even when the body inside allow_capture() raises."""
        runner = create_mock_cuda_graph_runner(batch_size=1)

        class _Boom(Exception):
            pass

        with pytest.raises(_Boom):
            with runner.allow_capture():
                assert runner._capture_allowed is True
                raise _Boom()

        assert runner._capture_allowed is False


class TestStagedReplayInputs:
    """The one-launch staging writes what the copy path writes."""

    @pytest.mark.parametrize("with_offsets", [False, True], ids=["plain", "offsets"])
    def test_replay_inputs_match_the_copy_path(self, monkeypatch, with_offsets):
        launches = []
        stage = cuda_graph_runner_module.stage_replay_inputs
        monkeypatch.setattr(
            cuda_graph_runner_module,
            "stage_replay_inputs",
            lambda *args: launches.append(stage(*args)) or launches[-1],
        )
        batch_size = 4
        runner = create_mock_cuda_graph_runner(batch_size, max_num_tokens=batch_size)
        runner.config.stage_decode_inputs = True
        key = KeyType(batch_size=batch_size, draft_len=0)
        num_tokens = runner._get_num_tokens_for_key(key)
        attn_metadata = SimpleNamespace(num_ctx_tokens=0)
        seen = []
        runner.register_pre_replay_hook(
            lambda key, count, tensors, inputs: seen.append(tensors["position_ids"].clone())
        )

        def inputs(value):
            tokens = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
            return {
                "attn_metadata": attn_metadata,
                "input_ids": tokens + value,
                "position_ids": (tokens * 3 + value).view(1, num_tokens),
            }

        runner.capture(key, lambda current: current["input_ids"].clone(), inputs(1))
        for buffer in runner.shared_static_tensors.values():
            buffer.fill_(SENTINEL)
        offsets = torch.arange(num_tokens, device="cuda", dtype=torch.int32) - 2
        current = inputs(7)
        runner.replay(key, current, position_id_offsets=offsets if with_offsets else None)
        static = runner.shared_static_tensors
        assert torch.equal(static["input_ids"][:num_tokens], current["input_ids"])
        assert torch.equal(static["position_ids"][..., :num_tokens], current["position_ids"])
        expected = current["position_ids"] + offsets if with_offsets else current["position_ids"]
        assert torch.equal(seen[-1], expected)
        assert launches == [True]
