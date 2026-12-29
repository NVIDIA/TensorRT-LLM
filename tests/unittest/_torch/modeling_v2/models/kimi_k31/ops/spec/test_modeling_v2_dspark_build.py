# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's DSpark build (``build_dspark_drafter``): the worker class that it selects from the drafter's Helix
mapping. The drafter and the workers are stand-ins that keep what they were built with. The target tests of the
helix8 and tep targets cover the rest of the build."""

import types

import pytest

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_build

# Stand-in drafters and workers on CPU: no GPU runs it.
pytestmark = pytest.mark.cpu_only

_VOCAB = 163840


class _Built:
    """Stands for the drafter or a worker: keeps its constructor arguments and what the build sets on it."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.mask_token_id = kwargs.get("mask_token_id")

    def set_draft_model(self, draft_model):
        self.draft_model = draft_model

    def set_target_model(self, target_model):
        self.target_model = target_model


class _Worker(_Built):
    pass


class _HelixWorker(_Built):
    pass


@pytest.mark.parametrize(
    "helix, helix_worker_cls, expected",
    [
        (None, _HelixWorker, _Worker),
        ("helix", _HelixWorker, _HelixWorker),
        ("helix", None, _Worker),
    ],
    ids=["no-helix", "helix", "helix-one-worker"],
)
def test_the_worker_follows_the_helix_mapping(monkeypatch, helix, helix_worker_cls, expected):
    monkeypatch.setattr(dspark_build, "K31DSparkDraftModel", _Built)
    monkeypatch.setattr(dspark_build, "dspark_checkpoint_config", lambda checkpoint: {})
    monkeypatch.setattr(dspark_build, "dspark_sliding_window", lambda raw: 2048)
    draft_config = object()
    target = types.SimpleNamespace(epilogue=[], logits_processor=object())
    model_config = types.SimpleNamespace(
        mapping=types.SimpleNamespace(mapping_for_full_rows=lambda: "full rows"),
        pretrained_config=types.SimpleNamespace(vocab_size=_VOCAB),
    )
    spec_config = types.SimpleNamespace(
        speculative_model="/models/DSpark",
        max_draft_len=5,
        mask_token_id=_VOCAB - 1,
        _allow_separate_draft_kv_cache=True,
    )
    monkeypatch.setattr(dspark_build, "should_use_separate_draft_kv_cache", lambda spec: False)
    drafter, worker = dspark_build.build_dspark_drafter(
        target,
        model_config,
        spec_config,
        make_draft_config=lambda model_config, spec: draft_config,
        worker_cls=_Worker,
        context_kv_only=False,
        helix_mapping=lambda config: helix,
        helix_worker_cls=helix_worker_cls,
    )
    assert type(worker) is expected
    assert drafter.kwargs["helix_mapping"] == helix
    assert worker.args == (spec_config, "full rows", False)
    assert spec_config._allow_separate_draft_kv_cache is False
    assert (target.draft_config, target.draft_model, target.spec_worker) == (
        draft_config,
        drafter,
        worker,
    )
    assert target.epilogue == [drafter, worker]
