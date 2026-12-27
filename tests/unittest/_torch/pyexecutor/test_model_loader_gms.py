# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for disk and GMS loading, driven through ``ModelLoader.load``."""

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._torch import memory as memory_mod
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
from tensorrt_llm._torch.models.checkpoints import memory_init, model_hooks
from tensorrt_llm._torch.models.checkpoints.gms import model_loading as gms_loading
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader
from tensorrt_llm._torch.models.checkpoints.mx import model_loading as mx_loading
from tensorrt_llm._torch.models.checkpoints.mx.checkpoint_loader import MXCheckpointLoader
from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE
from tensorrt_llm._torch.moe.fused_moe.cutlass import TrtllmCutlassUnquantizedImpl
from tensorrt_llm._torch.moe.fused_moe.nccl_ep_utils import _broadcast_ep_unique_id
from tensorrt_llm._torch.pyexecutor import model_loader as model_loader_mod
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm._torch.weight_sharing import (
    ARTIFACT_IDENTITY_FORMAT_VERSION,
    LLAMA_POST_TRANSFORM_LAYOUT_ABI_V1,
    SOURCE_IDENTITY_FORMAT_VERSION,
    ArtifactIdentity,
    PostTransformProfile,
    PostTransformProfileRegistry,
    PostTransformRuntimeConstraints,
    PostTransformTransferScope,
)
from tensorrt_llm.llmapi.llm_args import CheckpointIOPolicy, ExecutorMemoryType, LoadFormat
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


_SOURCE_IDENTITY = model_loader_mod.SourceIdentity(
    format_version=SOURCE_IDENTITY_FORMAT_VERSION,
    artifact_identity=ArtifactIdentity(
        format_version=ARTIFACT_IDENTITY_FORMAT_VERSION,
        scheme="checkpoint_manifest_sha256",
        digest="0" * 64,
    ),
    model_fingerprint="model",
    quant_fingerprint="quant",
    backend_fingerprint="backend",
    parallel_fingerprint="parallel",
    rank=0,
    shard_fingerprint="shard",
)


class _TinyModel(nn.Module):
    def __init__(self, events, *, include_draft=False):
        super().__init__()
        self.model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(architectures=["TinyForCausalLM"], model_type="tiny"),
            mapping=Mapping(),
        )
        self._weights_transformed = False
        self._events = events
        if include_draft:
            self.draft_model = nn.Module()

    def _apply(self, fn):
        self._events.append("_apply")
        return self

    def to(self, *args, **kwargs):
        self._events.append("to")
        return self

    def load_weights(self, weights, mapper):
        self._events.append("load_weights")

    def load_draft_weights(self, weights, mapper):
        self._events.append("load_draft_weights")

    def setup_aliases(self) -> None:
        self._events.append("setup_aliases")

    def cache_derived_state(self) -> None:
        self._events.append("cache_derived_state")

    def post_load_weights(self) -> None:
        self._events.append("post_load_weights")


@contextmanager
def _moe_context(config, mapping):
    yield None


@contextmanager
def _pool_scope(events):
    events.append("pool_enter")
    yield
    events.append("pool_exit")


def _make_loader(
    monkeypatch, *, events, spec_config=None, load_format: LoadFormat = LoadFormat.GMS
):
    llm_args = SimpleNamespace(
        load_format=load_format,
        lm_head_output_dtype="auto",
        checkpoint_io_policy=CheckpointIOPolicy.NATIVE,
        gms_config=SimpleNamespace(socket_path="/tmp/gms.sock", mode="auto", tag="weights"),
    )
    loader = ModelLoader(
        llm_args=llm_args,
        mapping=MagicMock(name="mapping"),
        spec_config=spec_config,
        sparse_attention_config=None,
        max_num_tokens=128,
        max_seq_len=128,
    )
    # Record each weight copy; tests read the calls from `model_hooks.call_load_weights`.
    monkeypatch.setattr(
        model_hooks,
        "call_load_weights",
        MagicMock(side_effect=lambda fn, weights, mapper, **kwargs: fn(weights, mapper)),
    )
    # Spy on the GMS load so tests can read the source identity that
    # `ModelLoader` built and passed in (see `_gms_load_source_identity`).
    monkeypatch.setattr(
        gms_loading,
        "load_gms_weights",
        MagicMock(wraps=gms_loading.load_gms_weights),
    )
    loader._load_and_validate_config = MagicMock(
        return_value=SimpleNamespace(
            name="config",
            mapping=SimpleNamespace(),
            pretrained_config=SimpleNamespace(
                architectures=["TinyForCausalLM"],
                model_type="tiny",
            ),
        )
    )

    monkeypatch.setattr(model_loader_mod, "timing_metric", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(model_loader_mod, "maybe_create_moe_load_balancer", _moe_context)
    monkeypatch.setattr(memory_init, "MetaInitMode", lambda: nullcontext())
    # These tests stub ModelConfig, while SourceIdentity has dedicated
    # coverage. Keep this file focused on ModelLoader GMS branch behavior.

    def _build_artifact_identity(_cls, checkpoint_dir):
        assert checkpoint_dir == "/ckpt"
        return _SOURCE_IDENTITY.artifact_identity

    monkeypatch.setattr(
        model_loader_mod.ArtifactIdentity,
        "from_checkpoint",
        classmethod(_build_artifact_identity),
    )

    def _build_source_identity(_cls, *_args, **kwargs):
        assert kwargs["artifact_identity"] is _SOURCE_IDENTITY.artifact_identity
        return replace(
            _SOURCE_IDENTITY,
            transform_abi_id=kwargs["transform_abi_id"],
        )

    monkeypatch.setattr(
        model_loader_mod.SourceIdentity,
        "from_model_config",
        classmethod(_build_source_identity),
    )
    monkeypatch.setattr(
        memory_init.AutoModelForCausalLM,
        "from_config",
        MagicMock(return_value=_TinyModel(events, include_draft=spec_config is not None)),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return loader


def _gms_load_source_identity() -> model_loader_mod.SourceIdentity:
    """Return the source identity `ModelLoader` passed to the GMS load."""
    return gms_loading.load_gms_weights.call_args.kwargs["source_identity"]


def _build_gms_backend(*, is_rw, events):
    backend = MagicMock()
    backend.connect.return_value = True
    backend.is_rw = is_rw
    if is_rw:
        backend.mem_pool_scope.side_effect = lambda _device: _pool_scope(events)
    else:
        backend.get_source_identity.return_value = _SOURCE_IDENTITY

        def _materialize(_model):
            events.append("materialize")

        backend.materialize_module.side_effect = _materialize
    return backend


def _install_gms_backend(monkeypatch, backend):
    monkeypatch.setattr(memory_mod, "GMSBackend", MagicMock(return_value=backend))


class _PostTransformMxLoader(MXCheckpointLoader):
    """MX loader whose P2P read delivers post-transform weights."""

    def __init__(self) -> None:
        super().__init__()
        self.load_weights = MagicMock(side_effect=self._load_weights)
        self.is_weights_preloaded = MagicMock(return_value=True)
        self.publish_as_source = MagicMock()

    @staticmethod
    def _load_weights(
        *_args: object,
        prepare_post_transform_receiver: Callable[[nn.Module], None],
        model: nn.Module,
        **_kwargs: object,
    ) -> dict[str, torch.Tensor]:
        prepare_post_transform_receiver(model)
        return {}

    def is_post_transform_weights_preloaded(self) -> bool:
        return True


def _spec_config_needing_draft_weights():
    return SimpleNamespace(
        needs_separate_draft_weights=True,
        speculative_model="/draft",
    )


def _tiny_profile_registry() -> PostTransformProfileRegistry:
    return PostTransformProfileRegistry(
        profiles=(
            PostTransformProfile(
                profile_id="tiny-for-causal-lm-target-v1",
                root_model_class=_TinyModel,
                architecture="TinyForCausalLM",
                model_type="tiny",
                speculative_mode=None,
                protocol_version=mx_loading.MX_STAGED_RECEIVER_TRANSFORM_PROTOCOL_VERSION,
                transform_abi_id=LLAMA_POST_TRANSFORM_LAYOUT_ABI_V1,
                transfer_scope=PostTransformTransferScope.TARGET_MODEL,
                runtime_constraints=PostTransformRuntimeConstraints(),
            ),
        )
    )


@pytest.mark.parametrize(
    "collective,failure",
    [
        (False, None),
        (True, None),
        (True, "peer-construction"),
        (True, "peer-identity"),
        (True, "local-identity"),
    ],
    ids=["ordinary", "collective", "peer-construction", "peer-identity", "local-identity"],
)
def test_gms_load_agreement(
    monkeypatch: pytest.MonkeyPatch, collective: bool, failure: str | None
) -> None:
    events = []
    loader = _make_loader(monkeypatch, events=events)
    config = loader._load_and_validate_config.return_value
    reports = []

    def resolve_target(*_args: object) -> SimpleNamespace:
        loader._needs_load_agreement = collective
        return config

    def gather(report: str | None) -> list[str | None]:
        events.append("agree")
        reports.append(report)
        if failure == "peer-construction" and len(reports) == 1:
            return [report, "RuntimeError: construction failed"]
        if failure == "peer-identity" and len(reports) == 2:
            return [report, "ValueError: identity mismatch"]
        return [report, None]

    loader._load_and_validate_config.side_effect = resolve_target
    monkeypatch.setattr(Distributed, "get", lambda _: SimpleNamespace(allgather=gather))
    if collective:
        model = memory_init.AutoModelForCausalLM.from_config.return_value
        model.finalize_collective_load = lambda: events.append("finalize")
    _install_gms_backend(monkeypatch, _build_gms_backend(is_rw=False, events=events))
    checkpoint = MagicMock(checkpoint_format="HF")
    read = ["setup_aliases", "materialize", "cache_derived_state"]

    if failure == "peer-construction":
        with pytest.raises(
            RuntimeError, match="Rank 1 failed to load the model: RuntimeError: construction failed"
        ):
            loader.load("/ckpt", checkpoint)
        gms_loading.load_gms_weights.assert_not_called()
        assert events == ["agree"]
    elif failure == "peer-identity":
        with pytest.raises(
            RuntimeError, match="Rank 1 failed to load the model: ValueError: identity mismatch"
        ):
            loader.load("/ckpt", checkpoint)
        assert events == ["agree", *read, "agree"]
        assert reports == [None, None]
    elif failure == "local-identity":
        monkeypatch.setattr(
            gms_loading,
            "check_gms_source_identity",
            MagicMock(side_effect=ValueError("identity mismatch")),
        )
        with pytest.raises(ValueError, match="identity mismatch"):
            loader.load("/ckpt", checkpoint)
        assert events == ["agree", "setup_aliases", "agree"]
        assert reports == [None, "ValueError: identity mismatch"]
    else:
        loader.load("/ckpt", checkpoint)
        assert events == (["agree", *read, "agree", "finalize"] if collective else read)


@pytest.mark.parametrize(
    "load_format, is_rw, expected_releases",
    [
        pytest.param(LoadFormat.AUTO, None, 2, id="auto"),
        pytest.param(LoadFormat.GMS, True, 2, id="gms-rw"),
        pytest.param(LoadFormat.GMS, False, 1, id="gms-ro"),
    ],
)
def test_load_releases_checkpoint_cache_without_changing_gms(
    monkeypatch: pytest.MonkeyPatch,
    load_format: LoadFormat,
    is_rw: bool | None,
    expected_releases: int,
) -> None:
    events = []
    loader = _make_loader(monkeypatch, events=events, load_format=load_format)
    empty_cache = MagicMock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    releases_at_post_load = []
    releases_at_pool_commit = []
    weights = {"weight": object()}

    def populate_model(
        _model: _TinyModel, loaded_weights: dict[str, object], _mapper: object
    ) -> None:
        assert loaded_weights["weight"] is weights["weight"]
        empty_cache.assert_not_called()
        events.append("weights_populated")

    def record_cache_state(_model: _TinyModel) -> None:
        if load_format == LoadFormat.AUTO:
            assert "weight_session_closed" in events
        releases_at_post_load.append(empty_cache.call_count)

    monkeypatch.setattr(_TinyModel, "load_weights", populate_model)
    monkeypatch.setattr(_TinyModel, "post_load_weights", record_cache_state)
    monkeypatch.setattr(_TinyModel, "cache_derived_state", record_cache_state)
    if load_format == LoadFormat.AUTO:
        weight_loader = HfWeightLoader(checkpoint_io_policy="rank_striped_read_ahead")
        checkpoint_loader = HfCheckpointLoader(
            weight_loader=weight_loader, weight_mapper=MagicMock()
        )

        @contextmanager
        def open_weight_session(
            checkpoint_dir: str, **_kwargs: object
        ) -> Iterator[dict[str, object]]:
            assert checkpoint_dir == "/ckpt"
            empty_cache.assert_not_called()
            yield weights
            assert "weights_populated" in events
            empty_cache.assert_not_called()
            events.append("weight_session_closed")

        monkeypatch.setattr(weight_loader, "open_weight_session", open_weight_session)
        monkeypatch.setattr(
            checkpoint_loader,
            "load_weights",
            MagicMock(side_effect=AssertionError("AUTO must use the rank-striped weight session")),
        )
    else:
        checkpoint_loader = MagicMock(name="checkpoint_loader")
        checkpoint_loader.checkpoint_format = "HF"
        checkpoint_loader.load_weights.return_value = weights
        backend = _build_gms_backend(is_rw=is_rw, events=events)
        backend.finalize_write.side_effect = lambda _model: releases_at_pool_commit.append(
            empty_cache.call_count
        )
        _install_gms_backend(monkeypatch, backend)

    loader.load("/ckpt", checkpoint_loader)

    early_releases = int(load_format != LoadFormat.GMS)
    assert releases_at_post_load == [early_releases]
    assert releases_at_pool_commit == ([1] if is_rw else [])
    assert empty_cache.call_count == expected_releases


def test_gms_artifact_identity_failure_remains_fatal(monkeypatch):
    loader = _make_loader(monkeypatch, events=[])
    artifact_error = ValueError(
        "Checkpoint manifests do not support nested symlinked directories: /ckpt/shards"
    )
    monkeypatch.setattr(
        model_loader_mod.ArtifactIdentity,
        "from_checkpoint",
        MagicMock(side_effect=artifact_error),
    )
    source_identity_factory = MagicMock()
    monkeypatch.setattr(
        model_loader_mod.SourceIdentity,
        "from_model_config",
        source_identity_factory,
    )
    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "MX"

    with pytest.raises(ValueError, match="nested symlinked directories"):
        loader.load("/ckpt", checkpoint_loader)

    source_identity_factory.assert_not_called()


@pytest.mark.parametrize(
    "is_rw, expected_events",
    [
        pytest.param(
            True,
            [
                "pool_enter",
                "_apply",
                "to",
                "load_weights",
                "post_load_weights",
                "pool_exit",
            ],
            id="rw",
        ),
        pytest.param(
            False,
            ["setup_aliases", "materialize", "cache_derived_state"],
            id="ro",
        ),
    ],
)
def test_gms_load_branch(monkeypatch, is_rw, expected_events):
    """Verify ``ModelLoader.load`` dispatches correctly per GMS lock mode.

    Cases:
        rw: the writer opens the GMS pool BEFORE meta-tensor materialization
            and ``model.to('cuda')``, runs the entire model bring-up
            (``_apply`` for meta materialization, ``to('cuda')``, weight
            load, ``post_load_weights``) inside the pool, then commits via
            ``finalize_write`` once the scope exits.
        ro: the reader runs ``setup_aliases`` to wire module aliases, checks
            identity compatibility, materializes weights via zero-copy mapping,
            then refreshes derived state from real tensors.
    """
    events = []
    loader = _make_loader(monkeypatch, events=events)
    backend = _build_gms_backend(is_rw=is_rw, events=events)
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"
    if is_rw:
        # RW path: the checkpoint loader's returned weights flow into the
        # standard model.load_weights mapping pipeline.
        checkpoint_loader.load_weights.return_value = {"weight": MagicMock()}

    model, _ = loader.load("/ckpt", checkpoint_loader)

    assert loader._gms_backend is backend
    assert events == expected_events
    if is_rw:
        # RW: load weights, run them through the mapper, then commit
        # everything that landed in the GMS pool for RO consumers.
        # ``model=model`` is passed for symmetry with the LoadFormat.AUTO
        # path (see model_loader.py); HF ignores it, MX uses it for direct
        # P2P writes when MX+GMS composition eventually lands.
        # ``source_identity`` is included so format-specific loaders can
        # publish the same compatibility fingerprint the RO path validates.
        checkpoint_loader.load_weights.assert_called_once_with(
            "/ckpt",
            mapping=loader.mapping,
            model=model,
            source_identity=_gms_load_source_identity(),
        )
        model_hooks.call_load_weights.assert_called_once()
        backend.move_untracked_params.assert_called_once_with(model)
        backend.finalize_write.assert_called_once_with(model)
        # The writer's weight mapper reaches `ModelLoader` for `reload()`.
        assert loader.weight_mapper is checkpoint_loader.get_initialized_weight_mapper.return_value
    else:
        # RO: setup_aliases() must run before the GMS materialize step so
        # module aliases are wired up before zero-copy mapping.
        checkpoint_loader.load_weights.assert_not_called()
        model_hooks.call_load_weights.assert_not_called()
        backend.materialize_module.assert_called_once_with(model)
        # Readers map weights without a weight mapper.
        assert loader.weight_mapper is None


@pytest.mark.parametrize(
    ("is_rw", "include_draft", "collective", "world_size"),
    [
        pytest.param(True, False, False, 1, id="writer"),
        pytest.param(True, True, False, 2, id="writer-with-draft"),
        pytest.param(True, True, True, 2, id="collective-writer-with-draft"),
        pytest.param(True, True, True, 1, id="single-rank-collective-writer"),
        pytest.param(False, False, False, 1, id="reader"),
    ],
)
def test_gms_checkpoint_policy_records_only_writer_disk_load(
    monkeypatch: pytest.MonkeyPatch,
    is_rw: bool,
    include_draft: bool,
    collective: bool,
    world_size: int,
) -> None:
    """Preserve the writer's observed policy across a draft load; readers stay unknown."""
    events = []
    spec_config = _spec_config_needing_draft_weights() if include_draft else None
    loader = _make_loader(monkeypatch, events=events, spec_config=spec_config)
    loader.mapping.world_size = world_size
    if collective:
        config = loader._load_and_validate_config.return_value

        def resolve_target(*_args: object) -> SimpleNamespace:
            loader._needs_load_agreement = True
            return config

        loader._load_and_validate_config.side_effect = resolve_target
        monkeypatch.setattr(
            _TinyModel, "finalize_collective_load", lambda self: None, raising=False
        )
        monkeypatch.setattr(
            Distributed, "get", lambda _: SimpleNamespace(allgather=lambda msg: [msg] * world_size)
        )
    backend = _build_gms_backend(is_rw=is_rw, events=events)
    _install_gms_backend(monkeypatch, backend)
    checkpoint_loader = model_loader_mod.construct_checkpoint_loader(
        None, "HF", load_format=LoadFormat.GMS, checkpoint_io_policy="auto"
    )
    weight_loader = checkpoint_loader.weight_loader
    assert isinstance(weight_loader, HfWeightLoader)
    expected = {
        "requested": "auto",
        "selected": "native",
        "activated": False,
        "effective": "native",
        "fallback_reason": weight_loader.last_checkpoint_io_status.fallback_reason,
    }
    assert "load_format='auto'" in expected["fallback_reason"]
    model = memory_init.AutoModelForCausalLM.from_config.return_value
    if include_draft:
        model.draft_config = None
        model.load_draft_weights = MagicMock()
    if not is_rw:
        # A reader must not publish a previous disk load's status.
        weight_loader._last_checkpoint_io_status.effective = "native"

    def read_native(checkpoint_dir: str, *_args: object, **_kwargs: object) -> dict[str, object]:
        """Stub storage access while observing the real loader's status reset.

        Args:
            checkpoint_dir: Target or draft checkpoint path.
            *_args: Unused native-reader positional arguments.
            **_kwargs: Unused native-reader keyword arguments.

        Returns:
            Nonempty weights for the tiny model's materialization stub.
        """
        if checkpoint_dir == "/draft":
            assert loader.startup_metadata["checkpoint_io_policy"] == expected
            assert weight_loader.last_checkpoint_io_status.effective == "none"
        return {"weight": object()}

    native_read = MagicMock(side_effect=read_native)
    monkeypatch.setattr(weight_loader, "_load_weights_native", native_read)
    monkeypatch.setattr(checkpoint_loader, "get_initialized_weight_mapper", MagicMock())
    released_dirs = []
    monkeypatch.setattr(
        model_loader_mod,
        "_release_checkpoint_page_cache",
        lambda dirs: released_dirs.append(list(dirs)) or 2.5,
    )

    loader.load("/ckpt", checkpoint_loader)

    assert loader.startup_metadata["checkpoint_io_policy"] == (expected if is_rw else None)
    paths = [call.args[0] for call in native_read.call_args_list]
    assert paths == (["/ckpt", "/draft"] if include_draft else ["/ckpt"] if is_rw else [])
    for call in native_read.call_args_list:
        if collective and world_size > 1:
            assert call.kwargs["_allow_prefetch"] is False
        else:
            assert "_allow_prefetch" not in call.kwargs
    # The page-cache release gets exactly the directories read from disk.
    assert released_dirs == [paths]
    assert loader.metrics["checkpoint_page_cache_release_seconds"] == 2.5
    if is_rw:
        backend.finalize_write.assert_called_once_with(model)
    else:
        backend.materialize_module.assert_called_once_with(model)


def test_gms_ro_materializes_between_alias_setup_and_cache_state(monkeypatch):
    events = []
    loader = _make_loader(monkeypatch, events=events)
    backend = _build_gms_backend(is_rw=False, events=events)
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    # The STRICT pre-materialize identity gate runs between alias setup and
    # materialization; record it to pin the ordering without exercising the
    # comparison logic, which is covered in test_source_identity.py.
    monkeypatch.setattr(
        gms_loading,
        "check_gms_source_identity",
        lambda *_args, **_kwargs: events.append("check_source_identity"),
    )

    loader.load("/ckpt", checkpoint_loader)

    assert events == [
        "setup_aliases",
        "check_source_identity",
        "materialize",
        "cache_derived_state",
    ]
    assert "post_load_weights" not in events
    checkpoint_loader.load_weights.assert_not_called()
    backend.materialize_module.assert_called_once()


def test_gms_ro_does_not_retransform_materialized_slice_weights(monkeypatch):
    events = []
    loader = _make_loader(monkeypatch, events=events)
    backend = _build_gms_backend(is_rw=False, events=events)
    _install_gms_backend(monkeypatch, backend)

    class _AlreadyTransformedProjection(nn.Module):
        def __init__(self):
            super().__init__()
            self._weights_transformed = False
            self.cache_rebuilt = False

        def cache_derived_state(self):
            if not self._weights_transformed:
                raise AssertionError("GMS read-only weights must not be transformed again")
            self.cache_rebuilt = True

    model = memory_init.AutoModelForCausalLM.from_config.return_value
    model.projection = _AlreadyTransformedProjection()
    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    loaded_model, _ = loader.load("/ckpt", checkpoint_loader)

    assert loaded_model is model
    assert model.projection.cache_rebuilt
    assert model.projection._weights_transformed


def test_gms_ro_marks_moe_backend_behind_removed_wrapper_transformed(monkeypatch):
    """RO materialization marks routed-expert owners transformed without transforming them.

    The RW writer already transformed the expert bytes in the pool. A MoE
    backend behind the `_weights_removed` `ConfigurableMoE` wrapper never loads
    on the RO path, so only its guard declared before any load lets
    `model_hooks.mark_weights_transformed` mark it, and the load must leave its
    weights untransformed.
    """
    events = []
    loader = _make_loader(monkeypatch, events=events)
    backend = _build_gms_backend(is_rw=False, events=events)
    _install_gms_backend(monkeypatch, backend)

    # `__new__`: the guard is a class-level declaration and needs no kernels or
    # weights; set only the EPLB state that qualification reads and the
    # quantization method that the derived-state walk calls.
    experts = TrtllmCutlassUnquantizedImpl.__new__(TrtllmCutlassUnquantizedImpl)
    nn.Module.__init__(experts)
    experts.layer_load_balancer = None
    experts.quant_method = MagicMock(name="quant_method")
    experts.transform_weights = MagicMock(name="transform_weights")
    wrapper = ConfigurableMoE.__new__(ConfigurableMoE)
    nn.Module.__init__(wrapper)
    wrapper.layer_load_balancer = None
    wrapper._weights_removed = True
    wrapper.backend = experts
    model = memory_init.AutoModelForCausalLM.from_config.return_value
    model.experts = wrapper
    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    loaded_model, _ = loader.load("/ckpt", checkpoint_loader)

    assert loaded_model is model
    backend.materialize_module.assert_called_once_with(model)
    assert experts._weights_transformed is True
    assert wrapper._weights_transformed is False
    experts.quant_method.cache_derived_state.assert_called_once_with(experts)
    experts.transform_weights.assert_not_called()


def test_gms_rw_post_load_runs_inside_pool_before_finalize(monkeypatch):
    """Every step that may allocate or rebind tensors must run inside the GMS pool.

    The widened ``mem_pool_scope`` covers meta-tensor materialization,
    ``model.to('cuda')``, weight load, draft weight load, and the
    post-load hooks. Only ``finalize_write`` runs after the pool closes,
    so the committed layout reflects the post-post_load model. Asserts the
    exact ordering so a future refactor cannot silently re-narrow the scope.
    """
    events = []
    # The spec config adds a separate draft checkpoint, so the writer also
    # loads draft weights inside the pool.
    loader = _make_loader(
        monkeypatch,
        events=events,
        spec_config=_spec_config_needing_draft_weights(),
    )
    backend = _build_gms_backend(is_rw=True, events=events)

    backend.move_untracked_params.side_effect = lambda _model: events.append(
        "move_untracked_params"
    )
    backend.finalize_write.side_effect = lambda _model: events.append("finalize_write")
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"
    checkpoint_loader.load_weights.return_value = {"weight": MagicMock()}

    model, _ = loader.load("/ckpt", checkpoint_loader)

    assert events == [
        "pool_enter",
        "_apply",
        "to",
        "load_weights",
        "load_draft_weights",
        "post_load_weights",
        "move_untracked_params",
        "pool_exit",
        "finalize_write",
    ]

    # Belt-and-braces: inside the events list, every "interesting" step
    # must sit between pool_enter and pool_exit, with finalize_write the
    # only thing strictly after.
    enter_idx = events.index("pool_enter")
    exit_idx = events.index("pool_exit")
    finalize_idx = events.index("finalize_write")
    assert finalize_idx > exit_idx, "finalize_write must follow pool exit"
    for inside in (
        "_apply",
        "to",
        "load_weights",
        "load_draft_weights",
        "post_load_weights",
        "move_untracked_params",
    ):
        idx = events.index(inside)
        assert enter_idx < idx < exit_idx, (
            f"{inside!r} (idx={idx}) must run inside the pool (enter={enter_idx}, exit={exit_idx})"
        )

    # The HF draft read gets only the mapping, and the draft weights go
    # through the draft mapper built from the target mapper.
    checkpoint_loader.load_weights.assert_called_with("/draft", mapping=loader.mapping)
    checkpoint_loader.get_initialized_draft_weight_mapper.assert_called_once_with(
        model, checkpoint_loader.get_initialized_weight_mapper.return_value
    )
    model_hooks.call_load_weights.assert_called_with(
        model.load_draft_weights,
        checkpoint_loader.load_weights.return_value,
        checkpoint_loader.get_initialized_draft_weight_mapper.return_value,
    )


def test_gms_rw_loader_preload_skips_mapping_pipeline(monkeypatch):
    """RW + empty ``weights`` + ``is_weights_preloaded()=True`` is legitimate.

    Mirrors the MX P2P preload scenario, where the checkpoint loader
    writes weights directly into model parameters and signals the
    preloaded state. ``ModelLoader`` must skip the standard mapping
    pipeline and still commit the populated pool for RO peers.
    """
    events = []
    loader = _make_loader(monkeypatch, events=events)
    backend = _build_gms_backend(is_rw=True, events=events)
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(spec=MXCheckpointLoader, name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "MX"
    checkpoint_loader.load_weights.return_value = {}
    checkpoint_loader.is_weights_preloaded.return_value = True
    checkpoint_loader.is_post_transform_weights_preloaded.return_value = False

    model, _ = loader.load("/ckpt", checkpoint_loader)

    model_hooks.call_load_weights.assert_not_called()
    assert loader.weight_mapper is None
    backend.move_untracked_params.assert_called_once_with(model)
    backend.finalize_write.assert_called_once_with(model)


def test_gms_rw_mx_post_transform_preload_uses_staged_path(monkeypatch):
    """GMS writers that receive post-transform MX bytes must not transform again."""
    events = []
    loader = _make_loader(monkeypatch, events=events)
    monkeypatch.setattr(
        mx_loading,
        "MX_POST_TRANSFORM_PROFILE_REGISTRY",
        _tiny_profile_registry(),
    )
    backend = _build_gms_backend(is_rw=True, events=events)
    backend.move_untracked_params.side_effect = lambda _model: events.append(
        "move_untracked_params"
    )
    backend.finalize_write.side_effect = lambda _model: events.append("finalize_write")
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = _PostTransformMxLoader()
    checkpoint_loader.publish_as_source.side_effect = lambda *_a, **_kw: events.append(
        "publish_as_source"
    )

    model, _ = loader.load("/ckpt", checkpoint_loader)

    assert events == [
        "pool_enter",
        "_apply",
        "to",
        "setup_aliases",
        "setup_aliases",
        "cache_derived_state",
        "move_untracked_params",
        "publish_as_source",
        "pool_exit",
        "finalize_write",
    ]
    assert "post_load_weights" not in events
    assert model._weights_transformed is True
    _args, kwargs = checkpoint_loader.load_weights.call_args
    assert kwargs["allow_post_transform_weights"] is True
    assert callable(kwargs["prepare_post_transform_receiver"])
    source_identity = _gms_load_source_identity()
    assert source_identity.transform_abi_id == LLAMA_POST_TRANSFORM_LAYOUT_ABI_V1
    model_hooks.call_load_weights.assert_not_called()
    checkpoint_loader.publish_as_source.assert_called_once_with(
        model, source_identity=source_identity
    )
    backend.finalize_write.assert_called_once_with(model)


def test_gms_rw_no_load_and_no_preload_raises(monkeypatch):
    """RW + empty ``weights`` from a loader that did not preload them is a bug.

    Without weights and without a loader-driven preload, the model is
    not populated. Committing it to GMS would expose an uninitialized
    layout to RO peers, so ``ModelLoader`` must raise.
    """
    events = []
    loader = _make_loader(monkeypatch, events=events)
    backend = _build_gms_backend(is_rw=True, events=events)
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"
    checkpoint_loader.load_weights.return_value = {}

    with pytest.raises(RuntimeError, match="Refusing to commit an unpopulated model"):
        loader.load("/ckpt", checkpoint_loader)

    # Pool was opened, but nothing must be committed.
    backend.finalize_write.assert_not_called()
    backend.cleanup.assert_called_once()
    assert loader._gms_backend is None


def test_gms_rw_exception_during_weight_mapping_cleans_up(monkeypatch):
    """A writer error after pool population must release the GMS session."""
    events = []
    loader = _make_loader(monkeypatch, events=events)
    model_hooks.call_load_weights.side_effect = RuntimeError("mapping failed")
    backend = _build_gms_backend(is_rw=True, events=events)
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"
    checkpoint_loader.load_weights.return_value = {"weight": MagicMock()}

    with pytest.raises(RuntimeError, match="mapping failed"):
        loader.load("/ckpt", checkpoint_loader)

    backend.cleanup.assert_called_once()
    backend.finalize_write.assert_not_called()
    assert loader._gms_backend is None


def test_gms_ro_with_spec_config_materializes_full_model_tree(monkeypatch):
    """RO materialization receives the root model, including draft_model."""
    events = []
    loader = _make_loader(
        monkeypatch,
        events=events,
        spec_config=_spec_config_needing_draft_weights(),
    )
    backend = _build_gms_backend(is_rw=False, events=events)
    _install_gms_backend(monkeypatch, backend)

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    model, _ = loader.load("/ckpt", checkpoint_loader)

    assert hasattr(model, "draft_model")
    backend.materialize_module.assert_called_once_with(model)
    checkpoint_loader.load_weights.assert_not_called()


def test_gms_connect_failure_raises(monkeypatch):
    events = []
    loader = _make_loader(monkeypatch, events=events)

    backend = MagicMock()
    backend.connect.return_value = False
    monkeypatch.setattr(memory_mod, "GMSBackend", MagicMock(return_value=backend))

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    with pytest.raises(RuntimeError, match="Failed to connect to GMS"):
        loader.load("/ckpt", checkpoint_loader)


def test_gms_unexpected_lock_state_raises(monkeypatch):
    """``is_rw`` must be True or False after a successful connect.

    A None value indicates an adapter bug or protocol violation; the
    loader should fail loudly rather than silently take the RO path.
    """
    events = []
    loader = _make_loader(monkeypatch, events=events)

    backend = MagicMock()
    backend.connect.return_value = True
    backend.is_rw = None  # Adapter bug: connected but lock state unset.
    monkeypatch.setattr(memory_mod, "GMSBackend", MagicMock(return_value=backend))

    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    with pytest.raises(RuntimeError, match="lock state is unset"):
        loader.load("/ckpt", checkpoint_loader)

    # Neither branch should have run; nothing was written to the model.
    backend.mem_pool_scope.assert_not_called()
    backend.finalize_write.assert_not_called()
    backend.materialize_module.assert_not_called()
    checkpoint_loader.load_weights.assert_not_called()


def test_gms_rejects_localized_weights_before_model_init(monkeypatch):
    events = []
    loader = _make_loader(monkeypatch, events=events)
    loader._load_and_validate_config.return_value = SimpleNamespace(
        mapping=SimpleNamespace(),
        locality_domain_policy=LocalityDomainPolicy(enabled=True),
    )
    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    with pytest.raises(
        ValueError,
        match="LoadFormat.GMS is incompatible with locality domain localized weights",
    ):
        loader.load("/ckpt", checkpoint_loader)

    memory_init.AutoModelForCausalLM.from_config.assert_not_called()
    checkpoint_loader.load_weights.assert_not_called()


def test_gms_rejects_megamoe_ugpu_layout_before_model_init(monkeypatch):
    events = []
    loader = _make_loader(monkeypatch, events=events)
    monkeypatch.setenv("MEGAMOE_UGPU_LAYOUT", "n_split")
    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    with pytest.raises(ValueError, match="LoadFormat.GMS is incompatible with MEGAMOE_UGPU_LAYOUT"):
        loader.load("/ckpt", checkpoint_loader)

    memory_init.AutoModelForCausalLM.from_config.assert_not_called()
    checkpoint_loader.load_weights.assert_not_called()


@pytest.mark.parametrize("layout", ["expert_half", "n_split"])
def test_sleep_rejects_megamoe_ugpu_layout_before_model_init(monkeypatch, layout):
    events = []
    loader = _make_loader(monkeypatch, events=events)
    loader.llm_args.load_format = LoadFormat.AUTO
    loader.model_weights_memory_tag = ExecutorMemoryType.MODEL_WEIGHTS_MAIN
    monkeypatch.setenv("MEGAMOE_UGPU_LAYOUT", layout)
    checkpoint_loader = MagicMock(name="checkpoint_loader")
    checkpoint_loader.checkpoint_format = "HF"

    with pytest.raises(ValueError, match="MEGAMOE_UGPU_LAYOUT is incompatible with sleep_config"):
        loader.load("/ckpt", checkpoint_loader)

    memory_init.AutoModelForCausalLM.from_config.assert_not_called()
    checkpoint_loader.load_weights.assert_not_called()


def test_release_localized_moe_weights_visits_every_module():
    released = []

    class Localized(nn.Module):
        def release_ugpu_localized_weights(self):
            released.append(self)

    first, second = Localized(), Localized()
    model = nn.Sequential(first, nn.Linear(2, 2), nn.Sequential(second))
    model_loader_mod.release_localized_moe_weights(model)
    assert released == [first, second]


class _LocalizedSpy(nn.Module):
    """Stands in for a MegaMoE backend whose expert bank was moved into driver mappings."""

    def __init__(self, released, error=None):
        super().__init__()
        self._released = released
        self._error = error

    def release_ugpu_localized_weights(self):
        self._released.append(self)
        if self._error is not None:
            raise self._error


def test_release_localized_moe_weights_continues_after_a_failure():
    released = []
    failing = _LocalizedSpy(released, RuntimeError("unmap failed"))
    later = _LocalizedSpy(released)
    with pytest.raises(RuntimeError, match="unmap failed"):
        model_loader_mod.release_localized_moe_weights(nn.Sequential(failing, later))
    assert released == [failing, later]


def test_load_releases_localized_weights_when_a_step_after_construction_fails(monkeypatch):
    loader = _make_loader(monkeypatch, events=[])
    released = []
    localized = _LocalizedSpy(released)
    model = nn.Sequential(localized)

    def timed_load(checkpoint_dir, checkpoint_loader):
        loader._model_in_load = model
        return model, None

    def interrupted(_dirs):
        raise KeyboardInterrupt

    monkeypatch.setattr(loader, "_timed_load", timed_load)
    monkeypatch.setattr(model_loader_mod, "_release_checkpoint_page_cache", interrupted)
    with pytest.raises(KeyboardInterrupt):
        loader.load("/ckpt", MagicMock(name="checkpoint_loader"))
    assert released == [localized]
    assert loader._model_in_load is None


def test_load_keeps_the_load_error_when_the_release_also_fails(monkeypatch):
    loader = _make_loader(monkeypatch, events=[])
    released = []
    localized = _LocalizedSpy(released, RuntimeError("unmap failed"))

    def timed_load(checkpoint_dir, checkpoint_loader):
        loader._model_in_load = nn.Sequential(localized)
        raise ValueError("manifest step failed")

    monkeypatch.setattr(loader, "_timed_load", timed_load)
    with pytest.raises(ValueError, match="manifest step failed"):
        loader.load("/ckpt", MagicMock(name="checkpoint_loader"))
    assert released == [localized]
    assert loader._model_in_load is None


@pytest.mark.parametrize("distributed_failure", [True, False])
def test_model_construction_retries_only_non_distributed_errors(
    monkeypatch: pytest.MonkeyPatch, distributed_failure: bool
) -> None:
    """A distributed failure must not restart collectives through regular init."""
    loader = _make_loader(monkeypatch, events=[])
    failure = (
        RuntimeInitError("NCCL bootstrap failed")
        if distributed_failure
        else RuntimeError("meta init failed")
    )
    regular_init = ValueError("regular init reached")
    construct = memory_init.AutoModelForCausalLM.from_config
    construct.side_effect = [failure, regular_init]
    expected = failure if distributed_failure else regular_init
    with pytest.raises(type(expected)) as raised:
        loader.load("/ckpt", MagicMock())
    assert raised.value is expected
    assert construct.call_count == (1 if distributed_failure else 2)


def test_unique_id_failure_does_not_retry_model_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Root bootstrap errors must not restart collectives after peers have failed."""
    loader = _make_loader(monkeypatch, events=[])
    failure = TypeError("unique ID creation failed")
    core = SimpleNamespace(get_unique_id=MagicMock(side_effect=failure))
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "nccl.core", core)
    ep_mpi_comm = MagicMock()
    ep_mpi_comm.bcast.return_value = None
    construct = memory_init.AutoModelForCausalLM.from_config
    construct.side_effect = lambda config: _broadcast_ep_unique_id(
        SimpleNamespace(moe_ep_rank=0), ep_mpi_comm
    )
    with pytest.raises(RuntimeInitError) as raised:
        loader.load("/ckpt", MagicMock())
    assert raised.value.__cause__ is failure
    construct.assert_called_once()
    core.get_unique_id.assert_called_once()
    ep_mpi_comm.bcast.assert_called_once_with(None, root=0)
