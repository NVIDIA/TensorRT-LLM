# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for text watermarking: PRF, keyed sampling, detection and sampler state."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.sampler import watermark as watermark_module
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
from tensorrt_llm._torch.pyexecutor.sampler.watermark import (
    WatermarkHandler,
    WatermarkSpecState,
    request_wants_watermark,
)
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.watermark import GumbelWatermarkDetector, WatermarkConfig
from tensorrt_llm.watermark.detector import _dual_key_p_value, _gamma_upper_tail
from tensorrt_llm.watermark.prf import (
    PAD_TOKEN,
    context_seed,
    context_seeds,
    context_seeds_torch,
    philox_uniform,
    philox_uniform_torch,
    route_seed,
    secondary_key,
)
from tensorrt_llm.watermark.sampling import (
    gumbel_sample_from_probs,
    gumbel_sample_reference,
    keyed_recovery,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _uniform_from_word(word: int) -> float:
    return ((word >> 9) * 2 + 1) / float(1 << 24)


@pytest.mark.cpu_only
class TestPrf:
    def test_philox_known_answer(self):
        # Random123 known-answer test: Philox4x32-10 with counter 0 and key 0 outputs
        # 6627e8d5 e169c58d bc57ac4c 9b00dbd8; the PRF uses the first word.
        assert philox_uniform(0, np.array([0]))[0] == np.float32(_uniform_from_word(0x6627E8D5))

    def test_numpy_matches_torch(self):
        seeds = np.array([0, 1, 2**63 + 5, 2**64 - 1], dtype=np.uint64)
        tokens = np.array([0, 1, 7, 151_935, 2**31 - 1])
        expected = np.stack([philox_uniform(int(seed), tokens) for seed in seeds])
        signed = torch.tensor(seeds.astype(np.int64))
        actual = philox_uniform_torch(signed, torch.tensor(tokens)).numpy()
        np.testing.assert_array_equal(actual, expected)

    def test_context_seed_depends_on_key_and_every_token(self):
        base = context_seed(7, [1, 2, 3, 4])
        assert base == context_seed(7, [1, 2, 3, 4])
        assert base != context_seed(8, [1, 2, 3, 4])
        for position in range(4):
            changed = [1, 2, 3, 4]
            changed[position] += 1
            assert base != context_seed(7, changed)
        assert context_seed(7, [PAD_TOKEN, 1, 2, 3]) != context_seed(7, [0, 1, 2, 3])


@pytest.mark.cpu_only
class TestGammaTail:
    def test_large_shape_normal_limit(self):
        n = 400.0
        assert _gamma_upper_tail(n, n) == pytest.approx(0.5, abs=0.02)
        assert _gamma_upper_tail(n, n + 3 * math.sqrt(n)) < 0.01
        assert _gamma_upper_tail(n, 0.0) == 1.0


def _generate(config, probs, *, num_tokens, prompt, watermark=True, seed=0, alpha=0.0):
    """Toy autoregressive loop with a fixed next-token distribution.

    With ``alpha > 0`` and a dual-key config, each token is drawn under the second key with
    probability ``alpha``, chosen like the sampler's routing stream (seed 5, by output index).
    """
    rng = np.random.default_rng(seed)
    width = config.context_width
    tokens = list(prompt)
    seen = set()
    out = []
    probs_row = torch.tensor(probs, dtype=torch.float32).unsqueeze(0)
    for _ in range(num_tokens):
        context = tokens[-width:]
        context = [PAD_TOKEN] * (width - len(context)) + context
        key = tuple(context)
        repeated = config.deduplicate_contexts == "single_turn" and key in seen
        seen.add(key)
        if watermark and not repeated:
            second = (
                alpha > 0
                and philox_uniform(route_seed(5, 0) & (2**64 - 1), np.array([len(out)]))[0] < alpha
            )
            seed_t = context_seeds_torch(
                secondary_key(config.key) if second else config.key, torch.tensor([context])
            )
            token = int(gumbel_sample_reference(probs_row, seed_t)[0])
        else:
            token = int(rng.choice(len(probs), p=probs))
        tokens.append(token)
        out.append(token)
    return out


@pytest.mark.cpu_only
class TestDualKeyPValue:
    def test_is_valid_under_the_null_and_keeps_the_power_of_one_key(self):
        rng = np.random.default_rng(0)
        n, trials = 60, 20_000
        scores = rng.exponential(size=(2, trials, n)).sum(-1)
        p = np.array([_dual_key_p_value(a, b, n)[0] for a, b in zip(*scores)])
        assert (p <= 0.05).mean() <= 0.05 and (p <= 0.01).mean() <= 0.01
        # Text that carries only the first key (a mean score of 1.5 per position) stays detectable.
        assert _dual_key_p_value(1.5 * n, n, n)[0] < 1e-3


@pytest.mark.cpu_only
class TestDetector:
    @staticmethod
    def _zipf(vocab=2000):
        weights = 1.0 / np.arange(1, vocab + 1) ** 0.8
        return weights / weights.sum()

    def test_detects_watermarked_text(self):
        config = WatermarkConfig(key=42)
        probs = self._zipf()
        prompt = [5, 6, 7, 8, 9]
        text = _generate(config, probs, num_tokens=300, prompt=prompt)
        result = GumbelWatermarkDetector(config).detect(text, prompt_token_ids=prompt)
        assert result.is_watermarked
        assert result.p_value < 1e-6

    def test_does_not_flag_plain_text_or_wrong_key(self):
        config = WatermarkConfig(key=42)
        probs = self._zipf()
        prompt = [5, 6, 7, 8, 9]
        plain = _generate(config, probs, num_tokens=300, prompt=prompt, watermark=False)
        assert (
            not GumbelWatermarkDetector(config)
            .detect(plain, prompt_token_ids=prompt)
            .is_watermarked
        )
        marked = _generate(config, probs, num_tokens=300, prompt=prompt)
        other = WatermarkConfig(key=43)
        assert (
            not GumbelWatermarkDetector(other)
            .detect(marked, prompt_token_ids=prompt)
            .is_watermarked
        )

    def test_all_scope_scores_what_the_sampler_watermarked(self):
        prompt, output = [1, 2, 3, 9, 1, 2, 3, 4], [1, 2, 3, 7, 5]  # as in the handler test
        scored = {
            scope: GumbelWatermarkDetector(
                WatermarkConfig(key=7, context_width=3, deduplicate_contexts=scope)
            )
            .detect(output, prompt_token_ids=prompt)
            .num_scored
            for scope in ("single_turn", "all")
        }
        assert scored == {"single_turn": 5, "all": 1}

    def test_dual_key_detector_finds_either_key(self):
        config = WatermarkConfig(key=11, algorithm="gumbel_dual_key", deduplicate_contexts="none")
        probs = self._zipf()
        prompt = [5, 6, 7, 8, 9]
        # Tokens drawn with the primary key, then with the secondary key.
        primary = _generate(config, probs, num_tokens=150, prompt=prompt)
        secondary_config = WatermarkConfig(key=secondary_key(11), deduplicate_contexts="none")
        secondary = _generate(secondary_config, probs, num_tokens=150, prompt=prompt)
        detector = GumbelWatermarkDetector(config)
        assert detector.detect(primary, prompt_token_ids=prompt).is_watermarked
        assert detector.detect(secondary, prompt_token_ids=prompt).is_watermarked
        # A single-key detector does not know the secondary key.
        single = GumbelWatermarkDetector(WatermarkConfig(key=11, deduplicate_contexts="none"))
        assert not single.detect(secondary, prompt_token_ids=prompt).is_watermarked
        # Text whose tokens are routed between the keys is detected too.
        routed = _generate(config, probs, num_tokens=200, prompt=prompt, alpha=0.3)
        assert detector.detect(routed, prompt_token_ids=prompt).is_watermarked


@pytest.mark.cpu_only
class TestConfig:
    def test_key_is_not_in_repr(self):
        assert "12345" not in repr(WatermarkConfig(key=12345))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"key": -1},
            {"key": 2**64},
            {"key": 1, "context_width": 0},
            {"key": 1, "algorithm": "gumbel_dual_key", "alpha": -0.1},
            {"key": 1, "algorithm": "gumbel_dual_key", "alpha": 1.5},
        ],
    )
    def test_rejects_invalid(self, kwargs):
        with pytest.raises(ValueError):
            WatermarkConfig(**kwargs)

    @pytest.mark.parametrize("algorithm", ["gumbel", "gumbel_dual_key"])
    def test_survives_a_dump_round_trip(self, algorithm):
        # Model defaults are applied by re-validating a full model_dump().
        config = WatermarkConfig(key=1, algorithm=algorithm)
        assert WatermarkConfig(**config.model_dump()) == config

    def test_rejects_unknown_field(self):
        with pytest.raises(ValueError):
            WatermarkConfig(key=1, algorithm="synthid")


@requires_cuda
class TestKernel:
    def test_matches_reference(self):
        torch.manual_seed(0)
        probs = torch.softmax(torch.randn(48, 5000, device="cuda") * 3, dim=-1)
        probs[3, 100:] = 0  # exercise zero-probability tokens
        probs[3] /= probs[3].sum()
        seeds = torch.randint(-(2**62), 2**62, (48,), device="cuda", dtype=torch.int64)
        actual = gumbel_sample_from_probs(probs, seeds)
        expected = gumbel_sample_reference(probs, seeds)
        # float32 log may differ from float64 in the last place, which can flip a near tie.
        assert (actual == expected).float().mean() >= 0.97
        assert (probs.gather(1, actual.long().unsqueeze(1)) > 0).all()

    @pytest.mark.parametrize("num_rows", [3, 40])
    def test_large_vocabulary_is_split_across_programs(self, num_rows):
        torch.manual_seed(1)
        vocab = 151936
        probs = torch.softmax(torch.randn(num_rows, vocab, device="cuda") * 4, dim=-1)
        seeds = torch.randint(-(2**62), 2**62, (num_rows,), device="cuda", dtype=torch.int64)
        active = torch.arange(num_rows, device="cuda") % 3 != 1
        # A map that shifts every column, as a draft-to-target vocabulary map does.
        id_map = torch.arange(vocab, device="cuda") + 7
        actual = gumbel_sample_from_probs(probs, seeds, active, id_map)
        expected = gumbel_sample_reference(probs, seeds, id_map)
        assert (actual[active] == expected[active]).float().mean() >= 0.97
        assert (actual[~active] == -1).all()
        assert torch.equal(
            gumbel_sample_from_probs(probs, seeds, id_map=id_map)[active], actual[active]
        )

    def test_does_not_distort_the_distribution(self):
        # Averaged over random seeds the keyed draw must be an exact sample from p.
        torch.manual_seed(0)
        probs = torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.0625, 0.0, 0.0, 0.0], device="cuda")
        rows = 400_000
        seeds = torch.randint(-(2**62), 2**62, (rows,), device="cuda", dtype=torch.int64)
        tokens = gumbel_sample_from_probs(probs.unsqueeze(0).expand(rows, -1).contiguous(), seeds)
        counts = torch.bincount(tokens.long(), minlength=8).double().cpu()
        expected = probs.double().cpu() * rows
        mask = expected > 0
        chi2 = (((counts - expected) ** 2)[mask] / expected[mask]).sum().item()
        assert counts[~mask].sum() == 0
        # 4 degrees of freedom; 18.5 is the 0.001 critical value.
        assert chi2 < 18.5


def _chi_square(tokens, probs, rows):
    counts = torch.bincount(tokens.long(), minlength=probs.numel()).double().cpu()
    expected = probs.double().cpu() * rows
    mask = expected > 0
    assert counts[~mask].sum() == 0
    return (((counts - expected) ** 2)[mask] / expected[mask]).sum().item()


@requires_cuda
class TestKeyedRecovery:
    """Rejection sampling with keyed draws must keep the target distribution exact.

    The drafts are drawn under one key, the token after the accepted prefix under a second,
    independent key, and the kernel's accept coins come from a third independent stream.
    """

    P = [0.30, 0.25, 0.20, 0.10, 0.10, 0.05]
    Q = [0.45, 0.05, 0.10, 0.20, 0.05, 0.15]
    ROWS = 600_000

    def _run(self, num_draft, *, draft_keyed=True, recovery_key="secondary"):
        torch.manual_seed(0)
        p = torch.tensor(self.P, device="cuda")
        q = torch.tensor(self.Q, device="cuda")
        rows, vocab = self.ROWS, p.numel()
        random_seeds = lambda *shape: torch.randint(  # noqa: E731
            -(2**62), 2**62, shape, device="cuda", dtype=torch.int64
        )
        seeds_draft = random_seeds(rows, num_draft)
        if draft_keyed:
            drafts = torch.stack(
                [
                    gumbel_sample_from_probs(q.expand(rows, -1).contiguous(), seeds_draft[:, i])
                    for i in range(num_draft)
                ],
                dim=1,
            )
        else:
            drafts = torch.multinomial(q.expand(rows * num_draft, -1), 1).view(rows, num_draft)
        drafts = drafts.to(torch.int32).contiguous()
        draft_probs = q.expand(rows, num_draft, vocab).contiguous()
        target_probs = p.expand(rows, num_draft + 1, vocab).contiguous()
        accepted, num_accepted = torch.ops.trtllm.chain_speculative_sampling(
            draft_probs,
            drafts,
            target_probs,
            random_seeds(rows),
            torch.zeros(rows, dtype=torch.int64, device="cuda"),
        )
        if recovery_key == "secondary":
            seeds = random_seeds(rows, num_draft + 1)
        else:  # the same stream that keyed the drafts (wrong on purpose)
            seeds = torch.cat([seeds_draft, seeds_draft[:, -1:]], dim=1)
        active = torch.ones(rows, num_draft + 1, dtype=torch.bool, device="cuda")
        out = keyed_recovery(accepted, num_accepted, target_probs, draft_probs, seeds, active)
        return out, num_accepted, p

    @pytest.mark.parametrize("num_draft", [1, 3])
    def test_dual_key_is_exact(self, num_draft):
        out, _, p = self._run(num_draft)
        # 5 degrees of freedom; 20.5 is the 0.001 critical value.
        assert _chi_square(out[:, 0], p, self.ROWS) < 20.5

    @pytest.mark.parametrize("num_draft", [1, 3])
    def test_target_only_is_exact(self, num_draft):
        out, _, p = self._run(num_draft, draft_keyed=False)
        assert _chi_square(out[:, 0], p, self.ROWS) < 20.5

    def test_reusing_the_draft_key_distorts(self):
        out, _, p = self._run(1, recovery_key="primary")
        assert _chi_square(out[:, 0], p, self.ROWS) > 1000

    def test_last_committed_token_is_the_only_one_redrawn(self):
        out, num_accepted, _ = self._run(3)
        accepted, n = torch.ops.trtllm.chain_speculative_sampling(
            torch.full((4, 3, 6), 1 / 6, device="cuda"),
            torch.zeros(4, 3, dtype=torch.int32, device="cuda"),
            torch.full((4, 4, 6), 1 / 6, device="cuda"),
            torch.arange(4, device="cuda", dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64, device="cuda"),
        )
        seeds = torch.arange(16, device="cuda", dtype=torch.int64).view(4, 4)
        active = torch.ones(4, 4, dtype=torch.bool, device="cuda")
        redrawn = keyed_recovery(
            accepted,
            n,
            torch.full((4, 4, 6), 1 / 6, device="cuda"),
            torch.full((4, 3, 6), 1 / 6, device="cuda"),
            seeds,
            active,
        )
        for row in range(4):
            last = int(n[row]) - 1
            assert torch.equal(redrawn[row, :last], accepted[row, :last])
            assert torch.equal(redrawn[row, last + 1 :], accepted[row, last + 1 :])


def _request(request_id, slot, tokens, watermarking=None, greedy=False, seed=None, parent=None):
    return SimpleNamespace(
        is_child=parent is not None,
        parent_request_id=parent,
        py_request_id=request_id,
        py_seq_slot=slot,
        py_watermarking=watermarking,
        greedy=greedy,
        sampling_config=SimpleNamespace(seed=seed),
        get_tokens=lambda beam: list(tokens),
    )


_DUAL = dict(algorithm="gumbel_dual_key", alpha=0.5)  # a high alpha makes both keys show up


def _can_sample(request):
    return not request.greedy


def _device(values, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype, device="cuda")


def _seed_of(config, context):
    return int(context_seeds(config.key, np.array([context]))[0])


def _as_uint(tensor):
    return tensor.cpu().numpy().astype(np.uint64)


@requires_cuda
class TestHandler:
    def _handler(self, **kwargs):
        config = WatermarkConfig(key=99, context_width=3, **kwargs)
        return config, WatermarkHandler(config, max_num_sequences=4, max_seq_len=64)

    @pytest.mark.parametrize(
        "scope,width,history,position",
        [
            ("none", 1, 1, 4),
            ("single_turn", 4, 1, 0),
            ("single_turn", 4, 3, 4),
            ("single_turn", 4, 1031, 2),
            ("all", 6, 7, 3),
        ],
    )
    def test_draft_plan_matches_reference(
        self, scope: str, width: int, history: int, position: int
    ) -> None:
        cfg = WatermarkConfig(
            key=7,
            algorithm="gumbel_dual_key",
            context_width=width,
            deduplicate_contexts=scope,
            deduplicate_contexts_max_history=history,
        )
        handler = WatermarkHandler(cfg, max_num_sequences=5, max_seq_len=2048, route_alpha=0.0)
        # Include two disabled padding requests sharing the scratch slot.
        slots = _device([3, 0, 2, 1, 4, 5, 5]).repeat_interleave(2)[::2]
        enabled = (slots != 5).repeat_interleave(2)[::2]
        handler._tail.fill_(PAD_TOKEN)
        drafts = torch.arange(35, device="cuda", dtype=torch.int32).view(7, 5)[:, :position]
        prior = torch.zeros((7, 10), device="cuda", dtype=torch.int64)[:, : position * 2 : 2]
        seeds, _ = handler.plan_draft_step_reference(slots, enabled, drafts, prior)
        if position:
            prior[0, 0] = seeds[0]  # Expires when the prefix exceeds the repeat window.
            prior[1, -1] = seeds[1]
        if scope != "none":
            count = (1 << 33) + 5
            handler._count[2] = count
            handler._count[1] = count
            handler._ring[2, (count - 1) % history] = seeds[2]
            handler._ring[1, count % history] = seeds[3]  # The oldest entry.
            handler._ring[4, 0] = seeds[4]  # The empty slot cannot see stale history.
        if scope == "all":
            handler._skip[4] = position + 1
        expected = handler.plan_draft_step_reference(slots, enabled, drafts, prior)
        actual = handler.plan_draft_step(slots, enabled, drafts, prior)
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, atol=0, rtol=0)

    def test_draft_plan_unsupported_layouts(self, monkeypatch) -> None:
        _, handler = self._handler(**_DUAL)
        slots = _device([0, 1])
        enabled = _device([True, False], torch.bool)
        drafts = torch.arange(36, device="cuda").view(2, 18)

        def unexpected_kernel(*args):
            pytest.fail("The draft kernel does not support this layout")

        monkeypatch.setattr(watermark_module, "plan_draft", unexpected_kernel)
        for prefix in (drafts[:, :8:2], drafts):
            prior = torch.zeros_like(prefix)
            seeds, active = handler.plan_draft_step(slots, enabled, prefix, prior)
            expected = handler.plan_draft_step_reference(slots, enabled, prefix, prior)
            assert torch.equal(seeds, expected[0]) and torch.equal(active, expected[1])

    def test_draft_plan_replays_live_state(self) -> None:
        _, handler = self._handler(**_DUAL)
        slots = _device([3, 1])
        enabled = _device([True, False], torch.bool)
        drafts = _device([[1, 2, 3, 4, 5], [9, 8, 7, 6, 5]])
        prior = torch.zeros_like(drafts)

        def plan():
            return [
                handler.plan_draft_step(slots, enabled, drafts[:, :i], prior[:, :i])
                for i in range(5)
            ]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plan()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = plan()
        for _ in range(2):
            graph.replay()
            for i, (seeds, active) in enumerate(outputs):
                expected = handler.plan_draft_step_reference(
                    slots, enabled, drafts[:, :i], prior[:, :i]
                )
                assert torch.equal(seeds, expected[0]) and torch.equal(active, expected[1])
            enabled.logical_not_()
            handler._tail.add_(1)
            drafts.add_(1)
            prior[1, 0] = handler.plan_draft_step_reference(
                slots, enabled, drafts[:, :1], prior[:, :1]
            )[0][1]

    def test_repeat_history_is_capped_by_memory(self, monkeypatch):
        monkeypatch.setattr(watermark_module, "MAX_RING_BYTES", 8 * 3000 * 5)
        config = WatermarkConfig(key=99, context_width=3, deduplicate_contexts_max_history=None)
        handler = WatermarkHandler(config, max_num_sequences=4, max_seq_len=1 << 20)
        assert handler._ring.numel() * 8 <= watermark_module.MAX_RING_BYTES
        assert handler._ring_size == 3000 - 1

    def test_seeds_follow_the_token_stream(self):
        config, handler = self._handler()
        handler.observe([_request(1, 2, [10, 11, 12, 13])], _can_sample)
        history = [11, 12, 13]
        for token in (7, 8, 9):
            rows = handler.begin([2])
            assert _as_uint(rows.seeds)[0, 0] == _seed_of(config, history[-3:])
            handler.commit(rows, _device([token], torch.int32))
            history.append(token)

    @pytest.mark.parametrize(
        "dedupe, from_probs, routing",
        [(d, p, False) for d in ("none", "single_turn", "all") for p in (False, True)]
        + [("none", False, True), ("single_turn", True, True)],
    )
    def test_step_matches_plan_draw_commit(self, dedupe, from_probs, routing):
        config = WatermarkConfig(
            key=99, context_width=3, deduplicate_contexts=dedupe, **(_DUAL if routing else {})
        )
        handlers = [WatermarkHandler(config, max_num_sequences=4, max_seq_len=64) for _ in range(2)]
        requests = [
            _request(i, slot, [5, 6, 7, i], seed=17 if i == 1 else None)
            for i, slot in enumerate([3, 0, 2, 1])
        ]
        requests[2].py_watermarking = False  # one row carries no watermark
        for handler in handlers:
            handler.observe(requests, _can_sample)
        reference, fused = handlers
        slots = _device([3, 0, 2, 1])
        enabled = _device([True, True, False, True], torch.bool)
        generator = torch.Generator(device="cuda").manual_seed(0)
        routed = 0
        for _ in range(4):
            logits = torch.randn(4, 3001, device="cuda", generator=generator) * 3
            temperature = _device([0.7, 1.0, 1.3, 0.9], torch.float32)
            probs = torch.softmax(logits / temperature[:, None], dim=-1)
            # A tiny vocabulary of recurring contexts makes the repeat ring fire.
            fallback = torch.randint(0, 3, (4,), device="cuda", dtype=torch.int32)
            rows = reference.plan_reference(slots, enabled)
            draw = rows.seeds if rows.draw_seeds is None else rows.draw_seeds
            if routing:
                assert rows.draw_seeds is not None
                routed += int((rows.draw_seeds != rows.seeds).sum())
            keyed = gumbel_sample_reference(probs, draw[:, 0])
            expected = torch.where(rows.active[:, 0], keyed.to(torch.int32), fallback)
            reference.commit_reference(rows, expected)
            actual = fused.sample_step(
                probs if from_probs else logits,
                None if from_probs else temperature,
                slots,
                enabled,
                fallback,
                from_probs=from_probs,
            )
            assert torch.equal(actual, expected)
        assert routed > 0 or not routing  # the second key was drawn at least once
        assert torch.equal(fused._tail, reference._tail)
        assert torch.equal(fused._count, reference._count)
        if dedupe != "none":
            size = fused._ring_size  # the last column is a trash column
            assert torch.equal(fused._ring[:, :size], reference._ring[:, :size])
        if dedupe == "all":
            assert torch.equal(fused._skip, reference._skip)

    @pytest.mark.parametrize("dedupe, history", [("none", None), ("single_turn", 8), ("all", None)])
    def test_routing_follows_the_output_position(self, dedupe, history):
        # Output position j is drawn under the second key exactly where the request's routing
        # stream says so, also for a request that arrives with tokens generated elsewhere.
        config = WatermarkConfig(
            key=99,
            context_width=3,
            deduplicate_contexts=dedupe,
            deduplicate_contexts_max_history=history,
            **_DUAL,
        )
        stream = philox_uniform(route_seed(7, 0) & (2**64 - 1), np.arange(60))
        routed = stream < _DUAL["alpha"]
        assert routed.any() and not routed.all()
        prompt = [3, 1, 4, 1, 5]
        output = [2, 6, 5, 3, 5, 8, 9, 7, 4, 6, 1, 2]  # longer than the bounded repeat history
        for generated in (0, len(output)):
            handler = WatermarkHandler(config, max_num_sequences=4, max_seq_len=64)
            request = _request(1, 0, prompt + output[:generated], seed=7)
            request.orig_prompt_len = len(prompt)
            handler.observe([request], _can_sample)
            slots, enabled = _device([0]), _device([True], torch.bool)
            drafts = torch.zeros(1, 39, dtype=torch.int64, device="cuda")
            rows = handler.plan(slots, enabled, drafts)
            assert rows.draw_seeds is not None and rows.seeds_secondary is not None
            picked = (rows.draw_seeds == rows.seeds_secondary).cpu().numpy()[0]
            assert (picked == routed[generated : generated + 40]).all()
            reference = handler.plan_reference(slots, enabled, drafts)
            assert torch.equal(rows.draw_seeds, reference.draw_seeds)

    @pytest.mark.parametrize(
        "algorithm, rejection, routes",
        [
            ("gumbel_dual_key", False, True),
            ("gumbel_dual_key", True, False),
            ("gumbel", False, False),
        ],
    )
    def test_routing_modes(self, algorithm, rejection, routes):
        # Routing needs the dual-key algorithm, and rejection sampling picks the keys itself.
        config = WatermarkConfig(key=99, context_width=3, algorithm=algorithm, alpha=0.5)
        state = WatermarkSpecState(config, max_seq_len=64)
        state.prepare(
            num_slots=4, max_num_requests=4, max_draft_len=3, use_rejection_sampling=rejection
        )
        requests = [
            _request(1, 0, [1, 2, 3], seed=7),
            _request(2, 1, [1, 2, 3]),
            _request(3, 2, [1, 2, 3]),
        ]
        state.handler.observe(requests, _can_sample)
        rows = state.handler.plan(_device([0]), _device([True], torch.bool))
        assert (rows.draw_seeds is not None) == routes
        if routes:
            route = state.handler._route_state[:, 0].tolist()
            assert route[0] == route_seed(7, 0)  # a seed reproduces its stream
            assert route[1] != route[2]  # each request without a seed has its own

    def test_routing_streams_follow_the_request(self):
        config = WatermarkConfig(key=99, context_width=3, **_DUAL)
        state = WatermarkSpecState(config, max_seq_len=64)
        state.prepare(
            num_slots=4, max_num_requests=4, max_draft_len=3, use_rejection_sampling=False
        )
        handler = state.handler
        unseeded = _request(1, 0, [1, 2, 3])
        parent = _request(10, 1, [1, 2, 3], seed=7)
        siblings = [_request(11, 2, [1, 2, 3], seed=7, parent=10)]
        handler.observe([unseeded, parent, *siblings], _can_sample)
        before = handler._route_state[:, 0].tolist()
        assert before[1] == route_seed(7, 0)  # a seed reproduces its stream
        assert before[2] not in (before[1], before[0])  # candidates of one seed route differently
        # A request resumed in another slot keeps its stream.
        unseeded.py_seq_slot = 3
        handler.observe([unseeded], _can_sample)
        assert handler._route_state[3, 0].item() == before[0]

    def test_new_occupant_resets_the_slot(self):
        _, handler = self._handler()
        first = _request(1, 1, [1, 2, 3])
        handler.observe([first], _can_sample)
        rows = handler.begin([1])
        handler.commit(rows, _device([4], torch.int32))
        # The same occupant keeps the history it committed.
        handler.observe([first], _can_sample)
        kept = handler.begin([1])
        assert not torch.equal(kept.seeds, rows.seeds)
        handler.commit(kept, _device([5], torch.int32))
        handler.observe([_request(2, 1, [1, 2, 3])], _can_sample)
        again = handler.begin([1])
        assert torch.equal(again.seeds, rows.seeds)
        assert again.active.all()  # the repeat history was cleared with the slot

    @pytest.mark.parametrize("scope", ["none", "single_turn", "all"])
    def test_observe_reads_only_retained_contexts(self, scope):
        config, handler = self._handler(
            deduplicate_contexts=scope, deduplicate_contexts_max_history=5, **_DUAL
        )
        width = config.context_width
        # Reuse one slot for long resumed sequences, a remote first token, a
        # prompt-only request, short inputs, an empty request and a fresh prompt.
        for request_id, (size, prompt) in enumerate(
            [(128, 16), (80, 79), (37, None), (2, 1), (0, 0), (23, 23), (8, 0)]
        ):
            tokens = list(range(size))
            request = _request(request_id, 0, tokens)
            if prompt is not None:
                request.orig_prompt_len = prompt
            prompt_len = size if prompt is None else prompt
            start = 0 if scope == "all" else max(prompt_len - width, 0)
            recent = tokens[start:][-(handler._ring_size + width) :]
            expected = 0 if scope == "none" else max(len(recent) - width, 0)
            reads = []

            def read(beam, begin, end, reads=reads, tokens=tokens):
                reads.append((beam, begin, end))
                return tokens[begin:end]

            request.get_num_tokens = lambda beam, size=size: size
            request.get_tokens_range = read
            request.get_tokens = lambda beam: pytest.fail("copied the entire request")
            handler.observe([request], _can_sample)
            handler.observe([request], _can_sample)
            assert reads == [(0, max(size - width - expected, 0), size)]
            assert handler._tail[0].tolist() == ([PAD_TOKEN] * width + tokens)[-width:]
            assert handler._count[0].item() == expected
            assert handler._route_state[0, 1].item() == size - prompt_len - expected
            if expected:
                windows = _device(recent).unfold(0, width, 1)[:expected]
                assert torch.equal(
                    handler._ring[0, :expected], context_seeds_torch(config.key, windows)
                )
            if scope == "all":
                assert handler._skip[0].item() == max(width - (size - prompt_len), 0)

    def test_repeated_context_falls_back(self):
        _, handler = self._handler()
        handler.observe([_request(1, 0, [1, 2, 3])], _can_sample)
        first = handler.begin([0])
        assert first.active.all()
        # Return to the same context: feed the tokens that rebuild [1, 2, 3].
        for token in (1, 2, 3):
            rows = first if token == 1 else handler.begin([0])
            handler.commit(rows, _device([token], torch.int32))
        repeated = handler.begin([0])
        assert torch.equal(repeated.seeds, first.seeds)
        assert not repeated.active.any()

    def test_opt_out_and_greedy_rows_are_inactive(self):
        _, handler = self._handler()
        handler.observe(
            [
                _request(1, 0, [1, 2, 3]),
                _request(2, 1, [1, 2, 3], watermarking=False),
                _request(3, 2, [1, 2, 3], greedy=True),
            ],
            _can_sample,
        )
        rows = handler.begin([0, 1, 2])
        assert rows.active[:, 0].tolist() == [True, False, False]
        assert handler.begin([1, 2]) is None

    def test_all_scope_skips_first_tokens_and_searches_the_prompt(self):
        prompt = [1, 2, 3, 9, 1, 2, 3, 4]  # holds the contexts [1, 2, 3] and [2, 3, 9]
        output = [1, 2, 3, 7, 5]  # position 3 has the context [1, 2, 3] of the prompt
        flags = {}
        for scope in ("single_turn", "all"):
            _, handler = self._handler(deduplicate_contexts=scope)
            handler.observe([_request(1, 0, prompt)], _can_sample)
            flags[scope] = []
            for token in output:
                rows = handler.begin([0])
                flags[scope].append(bool(rows.active[0, 0]))
                handler.commit(rows, _device([token], torch.int32))
        assert flags["single_turn"] == [True] * 5
        # The first `context_width` tokens are unwatermarked, and so is the prompt repeat.
        assert flags["all"] == [False, False, False, False, True]

    def test_request_arriving_with_generated_tokens_remembers_their_contexts(self):
        _, handler = self._handler()
        tokens = [1, 2, 3, 4, 5, 6, 1]  # prompt [1, 2, 3], four tokens generated elsewhere
        request = _request(1, 0, tokens)
        request.orig_prompt_len = 3
        handler.observe([request], _can_sample)
        flags = []
        for token in (2, 3, 9):
            rows = handler.begin([0])
            flags.append(bool(rows.active[0, 0]))
            handler.commit(rows, _device([token], torch.int32))
        # The third position repeats the context [1, 2, 3] of the first generated position.
        assert flags == [True, True, False]

    @pytest.mark.parametrize(
        "dedupe, history, routing",
        [(d, h, False) for d in ("none", "single_turn", "all") for h in (None, 8)]
        + [("none", None, True)],
    )
    def test_speculative_windows_match_plain_decoding(self, dedupe, history, routing):
        # Whatever the draft quality, the seeds of the committed positions and the final state
        # must equal those of one-token-at-a-time decoding of the same output, also when the
        # repeat history is bounded and entries expire within a window.
        rng = np.random.default_rng(1)
        prompt = [3, 1, 4]
        output = [int(t) for t in rng.integers(0, 6, size=40)]  # small vocab forces repeats
        extra = _DUAL if routing else {}
        config, plain = self._handler(
            deduplicate_contexts=dedupe, deduplicate_contexts_max_history=history, **extra
        )
        _, spec = self._handler(
            deduplicate_contexts=dedupe, deduplicate_contexts_max_history=history, **extra
        )
        plain.observe([_request(1, 0, prompt)], _can_sample)
        spec.observe([_request(1, 0, prompt)], _can_sample)
        plain_seeds, plain_active = [], []
        for token in output:
            rows = plain.begin([0])
            drawn = rows.seeds if rows.draw_seeds is None else rows.draw_seeds
            plain_seeds.append(int(_as_uint(drawn)[0, 0]))
            plain_active.append(bool(rows.active[0, 0]))
            plain.commit(rows, _device([token], torch.int32))

        spec_seeds, spec_active = [], []
        position = 0
        while position < len(output):
            k = 3
            target = (output + [0] * k)[position : position + k + 1]
            drafts = list(target[:k])
            mismatch = int(rng.integers(0, k + 2))  # k + 1 means every draft matches
            if mismatch <= k - 1:
                drafts[mismatch] = (drafts[mismatch] + 1) % 6
            matched = min(mismatch, k)
            accepted = matched + 1
            rows = spec.plan(_device([0]), _device([True], torch.bool), _device([drafts]))
            take = min(accepted, len(output) - position)
            drawn = rows.seeds if rows.draw_seeds is None else rows.draw_seeds
            spec_seeds += [int(v) for v in _as_uint(drawn)[0, :take]]
            spec_active += [bool(v) for v in rows.active[0, :take]]
            window_tokens = _device([target], torch.int32)
            spec.commit(rows, window_tokens, _device([take]))
            position += take
        assert spec_seeds == plain_seeds
        assert spec_active == plain_active
        assert torch.equal(spec._tail, plain._tail)
        assert torch.equal(spec._count, plain._count)


@pytest.mark.cpu_only
class TestRequestWantsWatermark:
    def test_semantics(self):
        on = WatermarkConfig(key=1)
        forced = WatermarkConfig(key=1, allow_request_opt_out=False)
        assert not request_wants_watermark(None, _request(1, 0, []))
        assert request_wants_watermark(on, _request(1, 0, []))
        assert request_wants_watermark(on, _request(1, 0, [], watermarking=True))
        assert not request_wants_watermark(on, _request(1, 0, [], watermarking=False))
        assert request_wants_watermark(forced, _request(1, 0, [], watermarking=False))


@requires_cuda
def test_seeded_opt_out_matches_stock_sampling_in_a_mixed_batch():
    """An opted-out row keeps the tokens a sampler without a watermark draws for its seed,
    also when watermarked rows share a batch that uses top-k, top-p and min-p."""
    num_rows, flags = 4, (True, False, True, False)

    def make_sampler(config, row_flags):
        sampler = TorchSampler(
            TorchSampler.Args(
                max_seq_len=128,
                max_draft_len=0,
                max_num_sequences=num_rows,
                max_beam_width=1,
                max_total_draft_tokens=0,
                watermark_config=config,
            )
        )
        requests = []
        for slot, flag in enumerate(row_flags):
            params = SamplingParams(
                seed=431 + slot, temperature=0.9, top_k=100, top_p=0.98, min_p=0.01
            )
            requests.append(
                LlmRequest(
                    request_id=slot,
                    max_new_tokens=64,
                    input_tokens=[10, 10, 10, 10],
                    sampling_config=SamplingConfig(params._get_sampling_config()),
                    seq_slot=slot,
                    is_streaming=False,
                    watermarking=flag,
                )
            )
        sampler._slot_params.admit(requests, torch.arange(num_rows, device="cuda"))
        sampler._seed_manager.observe(requests)
        if sampler._watermark is not None:
            sampler._watermark.observe(requests, is_neutral=sampler._watermark_row_is_neutral)
        return sampler, requests  # the handlers hold the requests weakly

    stock, _stock_requests = make_sampler(None, (False,) * num_rows)
    marked, _marked_requests = make_sampler(WatermarkConfig(key=99), flags)
    logits = torch.randn(num_rows, 151936, device="cuda") * 0.2
    for _ in range(16):
        expected, _, _ = stock._sample_fused(logits, list(range(num_rows)), return_probs=False)
        actual, _, _ = marked._sample_fused(logits, list(range(num_rows)), return_probs=False)
        assert torch.equal(actual[[1, 3]], expected[[1, 3]])
