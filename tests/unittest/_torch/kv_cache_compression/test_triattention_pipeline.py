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

"""Unit tests for the TriAttention compression-manager pipeline.

Config, construction, eviction lifecycle, and admission-sized
score state; the manager publishes evicted counts via
``LlmRequest.py_num_compressed_tokens``. Draft contracts live in
``test_triattention_draft_cocompaction.py``.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

# TriAttention lives in the kv_cache_compression package. It exposes only the
# compression manager -- no attention classes or KV-cache-manager subclass.
from tensorrt_llm._torch.kv_cache_compression.triattention.triattention import (
    TriAttentionCompressionManager,
)

# Framework base class lives in pyexecutor.resource_manager; the factory lives
# in pyexecutor._util (next to _create_kv_cache_manager), matching #15106.
from tensorrt_llm._torch.pyexecutor._util import (
    create_kv_cache_compression_manager,
    validate_kv_cache_compression_compatibility,
)
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2 as _make_fake_v2
from .conftest import make_request as _make_request
from .conftest import make_test_pretrained_config as _make_test_pretrained_config
from .conftest import make_tri_config as _make_tri_config
from .conftest import make_triattention as _make_triattention
from .conftest import mocked_eviction_gpu as _mocked_eviction_gpu


@pytest.fixture
def flat_calibration_pt(tmp_path):
    """Build a minimal valid calibration ``.pt`` in our flat runtime schema."""
    path = tmp_path / "tri_calib.pt"
    calibration = {
        "E_q": torch.zeros(2, 2, 4, dtype=torch.complex64),
        "E_q_norm": torch.ones(2, 2, 4, dtype=torch.float32),
        "omega": torch.arange(4, dtype=torch.float32),
        "freq_scale_sq": torch.ones(4, dtype=torch.float32),
    }
    torch.save(calibration, path)
    return str(path)


def _make_hf_config(**values):
    """Expose the normalized Hugging Face text-config contract."""
    text_config = SimpleNamespace(**values, to_dict=lambda: dict(values))
    return SimpleNamespace(get_text_config=lambda: text_config)


def _factory_model_engine(pretrained_config: object) -> SimpleNamespace:
    return SimpleNamespace(
        mapping=Mapping(),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=pretrained_config,
                quant_config=None,
            )
        ),
    )


class TestConfigAndFactory:
    @pytest.mark.cpu_only
    def test_factory_rejects_cp_before_creating_triattention(self):
        engine = _factory_model_engine(pretrained_config=None)
        engine.mapping = Mapping(world_size=2, rank=0, cp_size=2)
        with (
            mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True),
            mock.patch.object(TriAttentionCompressionManager, "__init__") as init,
            pytest.raises(ValueError, match="does not support cp"),
        ):
            create_kv_cache_compression_manager(
                _make_tri_config(),
                model_engine=engine,
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )
        init.assert_not_called()

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "mode, pp, tp, attention_dp, error",
        [
            ("union", 2, 1, False, "pipeline parallelism"),
            ("per_head", 2, 1, False, "pipeline parallelism"),
            ("per_layer_perhead", 2, 1, False, None),
            ("per_head", 1, 16, False, "replicated KV heads"),
            ("per_layer_perhead", 1, 16, False, "replicated KV heads"),
            ("union", 1, 16, False, None),
            ("per_head", 1, 8, False, None),
            ("per_head", 1, 16, True, None),
        ],
    )
    def test_parallelism_before_calibration_and_at_bind(self, mode, pp, tp, attention_dp, error):
        pretrained = _make_hf_config(
            num_hidden_layers=2, num_attention_heads=64, num_key_value_heads=8
        )
        engine = _factory_model_engine(pretrained)
        cache = _make_fake_v2()
        cache.mapping = engine.mapping = Mapping(
            world_size=pp * tp, pp_size=pp, tp_size=tp, enable_attention_dp=attention_dp
        )
        config = _make_tri_config(eviction_mode=mode)
        kv = SimpleNamespace(enable_block_reuse=False)
        with (
            mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True),
            mock.patch.object(TriAttentionCompressionManager, "_load_calibration") as load,
            mock.patch.object(TriAttentionCompressionManager, "_initialize_dense_kv") as initialize,
        ):
            if error:
                with pytest.raises(ValueError, match=error):
                    create_kv_cache_compression_manager(
                        config, model_engine=engine, kv_cache_config=kv
                    )
                load.assert_not_called()
                method = TriAttentionCompressionManager(config, pretrained_config=pretrained)
                with pytest.raises(ValueError, match=error):
                    method.bind_kv_cache_managers(cache)
                initialize.assert_not_called()
                assert not cache.kv_compression_manages_history
                return
            method = create_kv_cache_compression_manager(
                config, model_engine=engine, kv_cache_config=kv
            )
            assert isinstance(method, TriAttentionCompressionManager)
            method.bind_kv_cache_managers(cache)
            initialize.assert_called_once()
            assert cache.kv_compression_manages_history

    @pytest.mark.cpu_only
    def test_replication_uses_global_heads_of_each_scored_layer(self):
        from tensorrt_llm._torch.model_config import KVCacheLayerSpec

        pretrained = _make_hf_config(
            num_hidden_layers=2, num_attention_heads=64, num_key_value_heads=16
        )
        engine = _factory_model_engine(pretrained)
        engine.mapping = Mapping(world_size=16, tp_size=16)
        specs = [KVCacheLayerSpec(64, 16, 64), KVCacheLayerSpec(64, 8, 64)]
        engine.model.model_config.kv_cache_layer_specs = specs
        config = _make_tri_config(eviction_mode="per_layer_perhead")
        kv = SimpleNamespace(enable_block_reuse=False)
        with (
            mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True),
            mock.patch.object(TriAttentionCompressionManager, "_load_calibration") as load,
        ):
            with pytest.raises(ValueError, match="replicated KV heads"):
                create_kv_cache_compression_manager(config, model_engine=engine, kv_cache_config=kv)
            load.assert_not_called()
            # A sliding layer keeps the same trailing window on each replica.
            specs[1] = KVCacheLayerSpec(64, 8, 64, attention_window=4)
            create_kv_cache_compression_manager(config, model_engine=engine, kv_cache_config=kv)
            load.assert_called_once_with()

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("rank,window,valid", [(0, 4, True), (2, None, True), (0, None, False)])
    def test_pp_checks_replicated_heads_only_on_local_scored_layers(self, rank, window, valid):
        config = _make_hf_config(num_hidden_layers=4, num_key_value_heads=[1, 2, 2, 2])
        engine = _factory_model_engine(config)
        cache = _make_fake_v2()
        cache.mapping = Mapping(world_size=4, rank=rank, pp_size=2, tp_size=2)
        cache.pp_layers = [rank, rank + 1]
        cache.layer_offsets = {rank: 0, rank + 1: 1}
        cache.layer_to_pool_mapping_dict = {0: 0, 1: 0}
        if window:
            engine.model.model_config.extra_attrs = {
                "attn_layers": {"0": lambda: SimpleNamespace(layer_idx=0, sliding_window=window)}
            }
        with mock.patch.object(TriAttentionCompressionManager, "_initialize_dense_kv"):
            manager = TriAttentionCompressionManager(
                _make_tri_config(eviction_mode="per_layer_perhead"),
                model=engine.model,
                mapping=cache.mapping,
                pretrained_config=config,
            )
            if valid:
                manager.bind_kv_cache_managers(cache)
            else:
                with pytest.raises(ValueError, match="replicated KV heads"):
                    manager.bind_kv_cache_managers(cache)
            assert cache.kv_compression_manages_history is valid

    def test_factory_allows_block_reuse_and_propagates_config_fields(self) -> None:
        # The factory contract is independent of GPU-owned persistent buffers.
        fake_v2 = _make_fake_v2(enable_block_reuse=True)
        cfg = _make_tri_config(budget=32, beta=16, eviction_mode="per_head")
        pretrained_config = _make_test_pretrained_config()
        with (
            mock.patch(
                "tensorrt_llm._torch.pyexecutor._util.is_sm_100f",
                return_value=True,
            ),
            mock.patch.object(TriAttentionCompressionManager, "_initialize_dense_kv") as initialize,
        ):
            mgr = create_kv_cache_compression_manager(
                cfg,
                model_engine=_factory_model_engine(pretrained_config),
                kv_cache_config=SimpleNamespace(enable_block_reuse=True),
            )
            mgr.bind_kv_cache_managers(fake_v2)
        assert isinstance(mgr, TriAttentionCompressionManager)
        assert mgr.budget == 32
        assert mgr.beta == 16
        assert mgr.eviction_mode == "per_head"
        assert mgr.pretrained_config is pretrained_config
        assert mgr.kv_cache_manager is fake_v2
        assert fake_v2.kv_compression_manages_history
        assert cfg.changes_physical_kv_length
        assert cfg.supports_block_reuse()
        assert not cfg.supports_speculative_decoding()
        initialize.assert_called_once()

        # The selector limit applies to both single-request and batch execution.
        # Reject unsupported budgets before calibration I/O, while accepting the boundary.
        with mock.patch.object(TriAttentionCompressionManager, "_load_calibration") as load:
            with pytest.raises(ValueError, match="budget must be at most 16384"):
                TriAttentionCompressionManager(
                    _make_tri_config(budget=16385), pretrained_config=pretrained_config
                )
            load.assert_not_called()
            supported = TriAttentionCompressionManager(
                _make_tri_config(budget=16384), pretrained_config=pretrained_config
            )
            assert supported.budget == 16384
            load.assert_called_once_with()


class TestTriAttentionCompressionManager:
    def test_loads_flat_pt(self, flat_calibration_pt):
        mgr = _make_triattention()
        mgr.calibration_path = flat_calibration_pt
        mgr.pretrained_config = None
        mgr._load_calibration()

        assert torch.equal(mgr._omega, torch.arange(4, dtype=torch.float32))
        assert torch.equal(mgr._freq_scale_sq, torch.ones(4))
        assert torch.equal(mgr._calibration_q_real, torch.zeros(2, 2, 4))
        assert torch.equal(mgr._calibration_q_imag, torch.zeros(2, 2, 4))
        assert torch.equal(mgr._calibration_mlr_coef, torch.ones(2, 2, 4))

    def test_loads_official_layout(self, tmp_path):
        # PRODUCT CONTRACT: the official R-KV {metadata, stats} layout is
        # converted to the flat runtime schema at load; rope tables derive
        # from the model config.
        pytest.importorskip("transformers")
        num_layers, num_heads, freq_count = 2, 2, 4
        stats, sampled = {}, []
        for layer in range(num_layers):
            for head in range(num_heads):
                stats[f"layer{layer:02d}_head{head:02d}"] = {
                    "q_mean_real": torch.full((freq_count,), float(10 * layer + head)),
                    "q_mean_imag": torch.full((freq_count,), float(layer - head)),
                    "q_abs_mean": torch.full((freq_count,), float(1 + layer + head)),
                }
                sampled.append((layer, head))
        path = tmp_path / "official.pt"
        torch.save({"metadata": {"sampled_heads": sampled}, "stats": stats}, path)
        mgr = _make_triattention()
        mgr.calibration_path = str(path)
        config = _make_hf_config(rope_parameters={"rope_type": "default", "rope_theta": 10000.0})

        with mock.patch("transformers.AutoConfig.from_pretrained", return_value=config):
            mgr._load_calibration()

        assert mgr._calibration_q_real.shape == (num_layers, num_heads, freq_count)
        torch.testing.assert_close(
            mgr._calibration_q_real[1, 0].cpu(), torch.full((freq_count,), 10.0)
        )
        torch.testing.assert_close(
            mgr._calibration_q_imag[1, 0].cpu(), torch.full((freq_count,), 1.0)
        )
        torch.testing.assert_close(
            mgr._calibration_mlr_coef[1, 1].cpu(), torch.full((freq_count,), -8.0)
        )
        assert mgr._omega.numel() == freq_count
        idx = torch.arange(0, 2 * freq_count, 2, dtype=torch.float32)
        torch.testing.assert_close(mgr._omega.cpu(), 1.0 / (10000.0 ** (idx / (2 * freq_count))))
        assert torch.equal(mgr._freq_scale_sq.cpu(), torch.ones(freq_count))

    def test_rope_tables_resolve_theta_and_attention_factor(self, tmp_path):
        # transformers>=5.5 folds rope_theta into ``rope_parameters`` and drops
        # "default" from ROPE_INIT_FUNCTIONS; resolution must find the true
        # theta and scaled-rope attention factor on both config generations
        # (the silent base-10000 analytic fallback was the B1 bug).
        pytest.importorskip("transformers")
        import json

        def config_dir(name, body):
            d = tmp_path / name
            d.mkdir()
            (d / "config.json").write_text(json.dumps(body))
            return str(d)

        common = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "num_hidden_layers": 2,
            "head_dim": 64,
            "max_position_embeddings": 8192,
        }
        plain = config_dir("plain", {**common, "rope_theta": 1000000.0})
        yarn = config_dir(
            "yarn",
            {
                **common,
                "rope_theta": 150000.0,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 2048,
                    "attention_factor": 1.25,
                },
            },
        )
        mgr = _make_triattention()
        freq_count = 32
        calibration_path = tmp_path / "official.pt"
        torch.save(
            {
                "metadata": {"sampled_heads": [(0, 0)]},
                "stats": {
                    "layer00_head00": {
                        "q_mean_real": torch.zeros(freq_count),
                        "q_mean_imag": torch.zeros(freq_count),
                        "q_abs_mean": torch.ones(freq_count),
                    }
                },
            },
            calibration_path,
        )
        mgr.calibration_path = str(calibration_path)

        from transformers import AutoConfig

        mgr.pretrained_config = AutoConfig.from_pretrained(plain)
        mgr._load_calibration()
        omega = mgr._omega
        freq_scale_sq = mgr._freq_scale_sq
        idx = torch.arange(0, 64, 2, dtype=torch.float32)
        torch.testing.assert_close(omega, (1.0 / (1000000.0 ** (idx / 64)))[:freq_count])
        assert torch.equal(freq_scale_sq, torch.ones(freq_count))

        # The executor's config loader clears rope_parameters for default
        # (unscaled) RoPE and keeps the canonical value on config.rope_theta.
        engine_cfg = AutoConfig.from_pretrained(plain)
        engine_cfg.rope_parameters = None
        engine_cfg.rope_theta = 1000000.0
        mgr.pretrained_config = engine_cfg
        mgr._load_calibration()
        torch.testing.assert_close(mgr._omega, omega)
        assert torch.equal(mgr._freq_scale_sq, torch.ones(freq_count))

        mgr.pretrained_config = AutoConfig.from_pretrained(yarn)
        mgr._load_calibration()
        omega_yarn = mgr._omega
        freq_scale_sq_yarn = mgr._freq_scale_sq
        # Routed through transformers' yarn init: the explicit attention
        # factor lands squared, and the ladder leaves the plain-theta curve.
        torch.testing.assert_close(freq_scale_sq_yarn, torch.full((freq_count,), 1.25**2))
        assert not torch.allclose(omega_yarn, omega)


class TestCompressedTokenPublication:
    # The monotone publication contract is covered end to end in
    # test_triattention_draft_cocompaction.py.

    def test_identity_selection_is_filtered_before_launch(self):
        # Identity requests (seq_len == prompt + budget) are the pre-launch
        # owner no-op: nothing launches and nothing is published.
        manager = _make_triattention(budget=4, beta=4)
        manager.kv_cache_manager._stream = mock.Mock()
        request = _make_request(7, py_prompt_len=2)
        # seq_len == prompt + budget: the due filter must drop the request.
        cache = SimpleNamespace(
            capacity=6, history_length=0, is_active=True, resize=mock.Mock(return_value=True)
        )
        manager.kv_cache_manager.kv_cache_map = {7: cache}

        with _mocked_eviction_gpu(manager) as stage:
            manager.on_generation_step_end(SimpleNamespace(generation_requests=[request]))

        stage.assert_not_called()
        assert request.py_num_compressed_tokens == 0
        cache.resize.assert_not_called()


class TestEvictionLifecycle:
    def test_prepare_does_not_evict_and_update_runs_final_hook_once(self):
        manager = _make_triattention()
        batch = SimpleNamespace(
            context_requests=[],
            context_requests_last_chunk=[],
            generation_requests=[_make_request(7)],
        )
        with mock.patch.object(manager, "on_generation_step_end") as evict_due:
            manager.prepare_resources(batch)
            evict_due.assert_not_called()

            manager.update_resources(batch)

        evict_due.assert_called_once_with(batch)

    @staticmethod
    def _make_due_decode_request(seq_len, *, num_extra_kv_tokens=0, kv_reserve_draft_tokens=0):
        request = _make_request(
            7,
            py_prompt_len=1024,
            max_beam_num_tokens=seq_len + 1,
        )
        batch = SimpleNamespace(generation_requests=[request])
        fake_v2 = _make_fake_v2()
        fake_v2.num_extra_kv_tokens = num_extra_kv_tokens
        fake_v2._generation_kv_capacity_headroom = num_extra_kv_tokens + 1 + kv_reserve_draft_tokens
        with mock.patch.object(TriAttentionCompressionManager, "_initialize_dense_kv"):
            mgr = TriAttentionCompressionManager(
                _make_tri_config(budget=8),
                pretrained_config=_make_test_pretrained_config(),
            )
            mgr.bind_kv_cache_managers(fake_v2)
        cache = SimpleNamespace(
            capacity=seq_len,
            history_length=1024,
            is_active=True,
            resize=mock.Mock(return_value=True),
        )
        fake_v2.kv_cache_map = {7: cache}
        fake_v2._stream = mock.Mock()
        mgr.beta = 128
        mgr.budget = 4096
        mgr._selection_width_capacity = mgr.budget + mgr.beta + 1
        return mgr, request, batch

    def test_suspended_cache_defers_that_request_pre_launch(self):
        # A suspended cache is a legal overlap-scheduler transient: that
        # request defers while the rest of the request group proceeds, then
        # catches up to the missed cadence boundary when it resumes.
        manager, first_request, _ = self._make_due_decode_request(seq_len=1024 + 4096 + 128)
        second_request = _make_request(8, py_prompt_len=1024)
        second_cache = SimpleNamespace(
            capacity=1024 + 4096 + 128,
            history_length=1024,
            is_active=False,
            resize=mock.Mock(return_value=True),
        )
        manager.kv_cache_manager.kv_cache_map[8] = second_cache
        batch = SimpleNamespace(generation_requests=[first_request, second_request])

        with _mocked_eviction_gpu(manager) as stage:
            manager.on_generation_step_end(batch)
            # Only the active request launched in the first round.
            eviction_requests = stage.call_args.args[0]
            assert [item.request.py_request_id for item in eviction_requests] == [7]
            assert second_request.py_num_compressed_tokens == 0

            second_cache.is_active = True
            # Resumption executes one more token before the next final update.
            second_cache.capacity += 1
            manager.on_generation_step_end(SimpleNamespace(generation_requests=[second_request]))

        resumed = stage.call_args.args[0]
        assert [item.request.py_request_id for item in resumed] == [8]
        assert second_request.py_num_compressed_tokens == 129
        second_cache.resize.assert_called_once_with(1024 + 4096, None)

    def test_deferred_eviction_checks_the_compiled_selection_width(self):
        manager, request, batch = self._make_due_decode_request(seq_len=1024 + 4096 + 128 + 2)

        with _mocked_eviction_gpu(manager) as stage:
            with pytest.raises(RuntimeError, match="selection width"):
                manager.on_generation_step_end(batch)

        stage.assert_not_called()

    # Accepted draft tokens may cross the same cadence boundary; they do not
    # change the fixed overlap reservation.
    @pytest.mark.parametrize("accepted", [0, 3])
    def test_overlap_tail_is_excluded_from_selection_and_compacted(self, accepted):
        confirmed = 1024 + 4096 + 128
        reserve = 2
        current_growth = 4
        tail = reserve + current_growth
        retained = 1024 + 4096
        # Growth constant = 1 + _kv_reserve_draft_tokens for batch members.
        mgr, request, batch = self._make_due_decode_request(
            seq_len=confirmed,
            num_extra_kv_tokens=reserve,
            kv_reserve_draft_tokens=current_growth - 1,
        )
        request.py_num_accepted_draft_tokens = accepted
        cache = mgr.kv_cache_manager.kv_cache_map[7]
        cache.capacity = confirmed + tail
        mgr.on_generation_step_begin(SimpleNamespace(generation_requests=[request]))
        draft_manager = _make_fake_v2(is_draft=True)
        draft_cache = SimpleNamespace(
            is_active=True, capacity=confirmed + 1, resize=mock.Mock(return_value=True)
        )
        draft_manager.kv_cache_map = {7: draft_cache}
        draft_manager._stream = mock.Mock()
        mgr.draft_kv_cache_manager = draft_manager

        with _mocked_eviction_gpu(mgr) as stage:
            mgr.on_generation_step_end(batch)

        # Tail excluded from the source length; keep target = prompt + budget.
        stage.assert_called_once()
        (launched,) = stage.call_args.args[0]
        assert launched.request is request
        assert launched.target_cache is cache
        assert launched.draft_cache is draft_cache
        assert launched.source_length == confirmed
        assert launched.target_tail_length == tail
        assert request.py_num_compressed_tokens == confirmed - retained
        cache.resize.assert_called_once_with(retained + tail, None)
        draft_cache.resize.assert_called_once_with(retained + 1, None)

    def test_confirmed_length_comes_from_capacity_ledger_not_logical_length(self):
        # The due-branch source length must come from the physical capacity
        # ledger (capacity minus the protected tail), never the logical length.
        manager = _make_triattention(beta=128)
        compressed_tokens = manager.beta - manager.budget
        # Reachable second cadence boundary, within the compiled selection span.
        physical_confirmed = 1024 + manager.budget + manager.beta
        cache = SimpleNamespace(
            capacity=physical_confirmed,
            history_length=1024,
            is_active=True,
            resize=mock.Mock(return_value=True),
        )
        manager.kv_cache_manager.kv_cache_map = {7: cache}
        manager.kv_cache_manager.pp_layers = [0, 1]
        request = _make_request(
            7,
            py_prompt_len=1024,
            py_num_compressed_tokens=compressed_tokens,
            max_beam_num_tokens=physical_confirmed + compressed_tokens + 1,
            py_draft_tokens=[1, 2, 3, 4],
        )

        with _mocked_eviction_gpu(manager) as stage:
            manager.on_generation_step_end(SimpleNamespace(generation_requests=[request]))

        eviction_requests = stage.call_args.args[0]
        assert eviction_requests[0].source_length == physical_confirmed
        assert request.py_num_compressed_tokens == (
            compressed_tokens + physical_confirmed - 1024 - manager.budget
        )
        cache.resize.assert_called_once_with(1024 + manager.budget, None)

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "mode, reuse_target, appended",
        [("EAGLE3_ONE_MODEL", False, 1), ("MTP", False, 2), ("EAGLE3_ONE_MODEL", True, 0)],
    )
    def test_shared_manager_scores_target_and_moves_appended_kv(self, mode, reuse_target, appended):
        from tensorrt_llm._torch.kv_cache_compression.triattention import triattention
        from tensorrt_llm._torch.pyexecutor.resource_manager import get_pp_layers
        from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

        # The appended layer must not inherit the decoder's first sliding window.
        engine = _factory_model_engine(
            _make_hf_config(
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                layer_types=["sliding_attention", "full_attention"],
                sliding_window=4,
            )
        )
        engine.mapping = Mapping(world_size=2, tp_size=2, enable_attention_dp=True)
        engine.spec_config = SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode[mode],
            _use_shared_kv_cache=reuse_target,
            _num_draft_hidden_layers=1,
            num_nextn_predict_layers=2,
        )
        target = _make_fake_v2()
        target.mapping = engine.mapping
        target.pp_layers, _ = get_pp_layers(2, engine.mapping, engine.spec_config)
        target._legacy_draft_layer_ids = set(target.pp_layers[2:])
        target.layer_offsets = target.layer_to_pool_mapping_dict = {i: i for i in target.pp_layers}
        pools = [torch.empty(1, 2, 1, 32, 64) for _ in target.pp_layers]
        target.get_buffers = lambda layer, kv_layout: pools[layer]
        with (
            mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True),
            mock.patch.object(triattention, "DenseKVCompaction") as copy,
            mock.patch.object(
                triattention, "build_score_pipeline", return_value=(None, None)
            ) as score,
            mock.patch.object(TriAttentionCompressionManager, "_warmup_eviction"),
        ):
            method = create_kv_cache_compression_manager(
                _make_tri_config(),
                model_engine=engine,
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
                has_independent_draft_kv_cache=False,
            )
            assert isinstance(method, TriAttentionCompressionManager)
            method._calibration_q_real[1].fill_(1.0)
            method.bind_kv_cache_managers(target)

        moved = copy.call_args.args[2]
        assert moved.global_layer_ids == tuple(range(2 + appended))
        assert moved.dense_layers == tuple(range(1, 2 + appended))
        assert moved.sliding_layers == {4: (0,)}
        scored = score.call_args.args[0]
        assert scored.global_layer_ids == (1,)
        assert scored.dense_layers == (0,)
        assert scored.layer_pools[scored.dense_layers[0]] is pools[1]
        assert scored.layer_pool_ids[scored.dense_layers[0]] == 1
        assert score.call_args.kwargs["q_real"][scored.dense_layers[0]].eq(1.0).all()

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("independent", [False, True])
    @pytest.mark.parametrize("mode", ["per_head", "per_layer_perhead"])
    def test_direct_bind_requires_union_for_draft_kv(self, mode, independent):
        target = _make_fake_v2()
        draft = _make_fake_v2(is_draft=True) if independent else None
        if draft is None:
            target.pp_layers = [0, 1, 2]
            target.layer_offsets = {i: i for i in target.pp_layers}
            target._legacy_draft_layer_ids = {2}
        method = TriAttentionCompressionManager(
            _make_tri_config(eviction_mode=mode), pretrained_config=_make_test_pretrained_config()
        )
        with pytest.raises(ValueError, match="eviction_mode='union'"):
            method.bind_kv_cache_managers(target, draft)
        assert method.kv_cache_manager is None
        assert not target.kv_compression_manages_history
        assert draft is None or not draft.kv_compression_manages_history

    @pytest.mark.parametrize("spec_mode", ["mtp", "eagle3"])
    def test_one_model_draft_co_compression_is_accepted(self, spec_mode):
        draft_manager = _make_fake_v2(is_draft=True)
        with mock.patch.object(TriAttentionCompressionManager, "_initialize_dense_kv"):
            manager = TriAttentionCompressionManager(
                _make_tri_config(budget=8),
                pretrained_config=_make_test_pretrained_config(),
            )
            manager.bind_kv_cache_managers(_make_fake_v2(), draft_manager)

        from tensorrt_llm.llmapi.llm_args import Eagle3DecodingConfig, MTPDecodingConfig

        spec_config = (
            MTPDecodingConfig(max_draft_len=1)
            if spec_mode == "mtp"
            else Eagle3DecodingConfig(
                max_draft_len=1,
                speculative_model="draft",
            )
        )

        with mock.patch(
            "tensorrt_llm._torch.pyexecutor._util.is_sm_100f",
            return_value=True,
        ):
            validate_kv_cache_compression_compatibility(
                _make_tri_config(budget=8),
                SimpleNamespace(enable_block_reuse=False),
                spec_config,
            )


class TestFixedScoreMetadata:
    def test_union_forces_normalized_scores(self):
        # Union eviction always z-normalizes: False is coerced to True at construction.
        triattention = _make_triattention(budget=4, eviction_mode="union", normalize_scores=False)
        assert triattention.normalize_scores is True


class TestKernelMaskedSwa:
    def test_attention_layers_use_local_config_and_validate_window(self):
        from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
            build_dense_kv_layout,
        )

        cache = _make_fake_v2()
        cache.pp_layers = [0, 1, 2, 3]
        cache.layer_offsets = cache.layer_to_pool_mapping_dict = {i: i for i in cache.pp_layers}
        cache.get_buffers = mock.Mock(return_value=torch.empty(1, 2, 1, 32, 64))
        config = _make_hf_config(
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            sliding_window=128,
        )

        layout = build_dense_kv_layout(cache, model_config=config.get_text_config())
        assert layout.dense_layers == (1, 3)
        assert layout.sliding_layers == {128: (0, 2)}
        cache.max_attention_window_vec = [130, None, 130, None]
        assert build_dense_kv_layout(
            cache, model_config=config.get_text_config()
        ).sliding_layers == {128: (0, 2)}
        cache._use_per_layer_page_tables = True
        cache._index_scale_ints = [2] * 4
        cache.get_layer_page_index_scale = lambda layer: 4 if layer == 1 else 2
        with pytest.raises(ValueError, match="per-layer page table for layer 1"):
            build_dense_kv_layout(cache, model_config=config.get_text_config())
        cache.get_layer_page_index_scale = lambda layer: 2
        cache.max_attention_window_vec[0] = 64
        with pytest.raises(ValueError, match="retention"):
            build_dense_kv_layout(cache, model_config=config.get_text_config())
        cache.max_attention_window_vec[0] = 130
        method = _make_triattention(budget=127)
        method.pretrained_config = config
        with pytest.raises(ValueError, match="budget=127"):
            method.bind_kv_cache_managers(cache)

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("v2", [False, True])
    def test_decoder_windows_override_config_and_skip_independent_state(self, v2):
        from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
            build_dense_kv_layout,
        )

        config = _make_hf_config(use_sliding_window=False, sliding_window=4)
        engine = _factory_model_engine(config)
        if v2:
            engine.model.model = SimpleNamespace(sliding=[True, False, False, True], window=4)
        else:
            engine.model.model_config.extra_attrs = {
                "attn_layers": {
                    "0": lambda: SimpleNamespace(layer_idx=0, sliding_window=4),
                    "2": lambda: SimpleNamespace(layer_idx=2, attention_window_size=None),
                    "3": lambda: SimpleNamespace(layer_idx=3, attention_window_size=8),
                }
            }
        with mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True):
            method = create_kv_cache_compression_manager(
                _make_tri_config(),
                model_engine=engine,
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )
        assert isinstance(method, TriAttentionCompressionManager)
        cache = _make_fake_v2()
        cache.pp_layers = [0, 1, 2, 3]
        cache.layer_offsets = cache.layer_to_pool_mapping_dict = {i: i for i in cache.pp_layers}
        cache.is_local_recurrent_layer = lambda local: local == 1
        cache.get_buffers = mock.Mock(return_value=torch.empty(1, 2, 1, 32, 64))
        layout = build_dense_kv_layout(
            cache,
            model_config=config.get_text_config(),
            attention_windows=method._attention_windows,
        )
        assert layout.global_layer_ids == (0, 2, 3)
        assert layout.layer_pool_ids == (0, 2, 3)
        assert layout.dense_layers == (1,)
        assert layout.sliding_layers == ({4: (0, 2)} if v2 else {4: (0,), 8: (2,)})
        assert [call.args[0] for call in cache.get_buffers.call_args_list] == [0, 2, 3]

    @pytest.mark.cpu_only
    def test_exaone_decoder_and_draft_windows(self):
        config = _make_hf_config(
            model_type="exaone_moe",
            num_hidden_layers=4,
            sliding_window=4,
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
            sliding_windows=[4096, 8192, 4, 0],
            mtp_layer_types=["sliding_attention"],
            mtp_sliding_windows=[4],
        )
        from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

        engine = _factory_model_engine(config)
        engine.spec_config = SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.MTP, num_nextn_predict_layers=1
        )
        with (
            mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True),
            mock.patch.object(TriAttentionCompressionManager, "_load_calibration") as load,
            pytest.raises(ValueError, match="non-rotary EXAONE"),
        ):
            create_kv_cache_compression_manager(
                _make_tri_config(),
                model_engine=engine,
                kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            )
        load.assert_not_called()
        method = TriAttentionCompressionManager(
            _make_tri_config(budget=4096), pretrained_config=config
        )
        assert method._attention_windows == {0: 4096, 1: 8192, 2: 4, 3: None, 4: 4}
        target, draft = _make_fake_v2(), _make_fake_v2(is_draft=True)
        target.pp_layers = [0, 1, 2, 3]
        target.layer_offsets = target.layer_to_pool_mapping_dict = {i: i for i in target.pp_layers}
        target.get_buffers = mock.Mock(return_value=torch.empty(1, 2, 1, 32, 64))
        draft.pp_layers = [4]
        with pytest.raises(ValueError, match="draft compaction"):
            method.bind_kv_cache_managers(target, draft)
        assert not target.kv_compression_manages_history
        assert not draft.kv_compression_manages_history
        with pytest.raises(ValueError, match="budget=4096.*8192"):
            method.bind_kv_cache_managers(target)
