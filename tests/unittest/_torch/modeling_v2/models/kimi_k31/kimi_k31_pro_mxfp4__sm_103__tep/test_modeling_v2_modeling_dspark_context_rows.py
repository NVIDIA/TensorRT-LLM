# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep target's DSpark build (``K31ForCausalLM._build_dspark``), on a model built without its constructor.

A disaggregated context server with ``TRTLLM_K31_DSPARK_CONTEXT_ROWS=1`` builds the family's GQA DSpark drafter,
context only, and ``K31DSparkContextRowsWorker``. Its context is then one ``[K | V]`` row per token and layer, which a
generation server on the general or the Helix target reads. Every other server, and a context server without the
setting, builds the engine's GQA drafter and ``K31DSparkWorker``.

The build tests use stand-in drafters and workers that keep what they were built with. They check which ones the
target builds, with which arguments, and what it leaves on the speculative config. They run on CPU.

The store test runs the real ``K31DSparkContextRowsWorker`` on one GPU, built without its constructor, over a tiny
family drafter with fixed weights. It stores two prompts and compares the draft pages with the drafter's own rows.
"""

import types

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_config import (
    ENV_DSPARK_CONTEXT_ROWS,
)

#: The build tests: stand-in drafters and workers on CPU.
_CPU = pytest.mark.cpu_only
#: The store test: the real worker and drafter on one GPU.
_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the tep target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep import (  # noqa: E402
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_build  # noqa: E402

_ROLE_ENV = "TRTLLM_DISAGG_ROLE"
_WINDOW = 2048
_BUILT = (
    "K31GqaDSparkForCausalLM",
    "K31DSparkWorker",
    "K31DSparkContextRowsWorker",
)


class _Built:
    """Stands for a drafter or a worker: keeps its constructor arguments and what the build sets on it."""

    block_size = 5

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def set_draft_model(self, draft_model):
        self.draft_model = draft_model

    def set_target_model(self, target_model):
        self.target_model = target_model


def _spec_config():
    mode = types.SimpleNamespace(
        use_one_engine=lambda: True,
        is_dflash=lambda: False,
        is_dspark=lambda: True,
        is_sa=lambda: False,
    )
    return types.SimpleNamespace(
        spec_dec_mode=mode,
        speculative_model="/models/DSpark",
        max_draft_len=5,
        mask_token_id=163839,
        attention_backend="TRTLLM",
        draft_is_embedded_in_target=False,
        _use_shared_kv_cache=False,
        _allow_separate_draft_kv_cache=True,
    )


def _build(monkeypatch, role, setting):
    """``_build_dspark`` under ``role`` (None: an aggregated server) and ``setting`` (None: unset): the model, the
    speculative config and the drafter config it was given."""
    for name, value in ((_ROLE_ENV, role), (ENV_DSPARK_CONTEXT_ROWS, setting)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    for name in _BUILT:
        monkeypatch.setattr(modeling, name, type(name, (_Built,), {}))
    # The family's drafter is built in the shared build (``build_dspark_drafter``).
    monkeypatch.setattr(
        dspark_build, "K31DSparkDraftModel", type("K31DSparkDraftModel", (_Built,), {})
    )
    draft_config = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(kv_cache_quant_algo="FP8")
    )
    monkeypatch.setattr(modeling, "dflash2_draft_config", lambda model_config, spec: draft_config)
    monkeypatch.setattr(
        dspark_build,
        "dspark_checkpoint_config",
        lambda checkpoint: {"sliding_window": _WINDOW, "checkpoint": checkpoint},
    )
    monkeypatch.setattr(dspark_build, "dspark_sliding_window", lambda raw: raw["sliding_window"])
    model = modeling.K31ForCausalLM.__new__(modeling.K31ForCausalLM)
    model.epilogue = []
    model.logits_processor = object()
    model_config = types.SimpleNamespace(
        mapping=types.SimpleNamespace(mapping_for_full_rows=lambda: "full rows")
    )
    spec_config = _spec_config()
    model._build_dspark(model_config, spec_config)
    return model, spec_config, draft_config


def _names(model):
    return type(model.draft_model).__name__, type(model.spec_worker).__name__


# Every spelling of the context role that the runtime accepts (``normalize_disagg_role``).
@_CPU
@pytest.mark.parametrize("role", ["context", "CONTEXT", "ctx0"])
def test_a_context_server_with_the_setting_builds_the_family_drafter(monkeypatch, role):
    model, spec_config, draft_config = _build(monkeypatch, role, "1")
    assert _names(model) == ("K31DSparkDraftModel", "K31DSparkContextRowsWorker")
    drafter, worker = model.draft_model, model.spec_worker
    assert drafter.args == (draft_config,)
    assert drafter.kwargs == dict(
        max_draft_len=5,
        window=_WINDOW,
        mask_token_id=163839,
        context_kv_only=True,
        helix_mapping=None,
    )
    # The rows live in the KV cache manager's unified draft cache: no separate draft KV cache, and the drafter's
    # config keeps the KV dtype the target gave it.
    assert spec_config._allow_separate_draft_kv_cache is False
    assert model.use_separate_draft_kv_cache is False
    assert worker.args == (spec_config, "full rows", False)
    assert draft_config.quant_config.kv_cache_quant_algo == "FP8"
    assert model.draft_config is draft_config
    assert drafter.logits_processor is model.logits_processor
    assert (worker.draft_model, worker.target_model) == (drafter, model)
    assert model.epilogue == [drafter, worker]


@_CPU
@pytest.mark.parametrize(
    "role, setting",
    [
        ("context", None),
        ("context", "0"),
        ("generation", "1"),
        ("gen0", "1"),
        (None, "1"),
    ],
    ids=[
        "context-unset",
        "context-off",
        "generation-set",
        "gen0-set",
        "aggregated-set",
    ],
)
def test_every_other_server_builds_the_gqa_drafter(monkeypatch, role, setting):
    model, spec_config, draft_config = _build(monkeypatch, role, setting)
    assert _names(model) == ("K31GqaDSparkForCausalLM", "K31DSparkWorker")
    drafter, worker = model.draft_model, model.spec_worker
    assert drafter.args == (draft_config,)
    assert drafter.kwargs == dict(dflash_attention_backend="TRTLLM", spec_mask_token_id=163839)
    # The engine's GQA drafter keeps its separate draft KV cache and unquantized KV.
    assert spec_config._allow_separate_draft_kv_cache is True
    assert model.use_separate_draft_kv_cache is True
    assert worker.args == (spec_config, "full rows", True)
    assert draft_config.quant_config.kv_cache_quant_algo is None
    assert model.epilogue == [drafter, worker]


@_CPU
def test_a_drafter_without_a_config_is_refused(monkeypatch):
    monkeypatch.setenv(_ROLE_ENV, "context")
    monkeypatch.setenv(ENV_DSPARK_CONTEXT_ROWS, "1")
    monkeypatch.setattr(dspark_build, "dspark_checkpoint_config", lambda checkpoint: None)
    model = modeling.K31ForCausalLM.__new__(modeling.K31ForCausalLM)
    with pytest.raises(ValueError, match="'/models/DSpark' has no readable config.json"):
        model._build_dspark(types.SimpleNamespace(), _spec_config())


# The store test: a tiny family drafter (2 layers, 2 KV heads of 16 lanes) with a 16-token window, on 8-token pages.
_HIDDEN, _CAPTURES, _LAYERS, _HEADS, _KV_HEADS, _HEAD_DIM = 64, 3, 2, 4, 2, 16
_STORE_WINDOW, _PAGE = 16, 8
_ROW = 2 * _KV_HEADS * _HEAD_DIM
_NUM_PAGES = 8
# Request id -> (prompt length, the draft page of each of its token pages; -1: none).
_PROMPTS = {7: (40, [-1, -1, -1, 5, 2]), 9: (10, [0, 6])}


class _DraftPages:
    """The KV cache manager's draft pages, as the context store reads them."""

    has_standalone_draft_cache = True
    tokens_per_block = _PAGE

    def __init__(self):
        self.kv_cache_map = {rid: types.SimpleNamespace(is_active=True) for rid in _PROMPTS}
        self.pools = torch.zeros(
            _LAYERS, _NUM_PAGES, 1, 1, _PAGE, _ROW, dtype=torch.bfloat16, device="cuda"
        )

    def get_draft_history(self, request_id):
        return None

    def get_draft_block_indices(self, request_ids, histories):
        return [_PROMPTS[rid][1] for rid in request_ids]

    def get_draft_buffers(self, layer_idx, kv_layout):
        assert kv_layout == "HND"
        return self.pools[layer_idx]


def _family_drafter():
    """The family's drafter, context only, with fixed weights on the GPU."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
        K31DSparkDraftModel,
    )

    config = types.SimpleNamespace(
        hidden_size=_HIDDEN,
        num_attention_heads=_HEADS,
        num_key_value_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        num_hidden_layers=_LAYERS,
        intermediate_size=128,
        vocab_size=1000,
        rms_norm_eps=1e-6,
        torch_dtype=torch.bfloat16,
        rope_theta=10000.0,
        max_position_embeddings=4096,
    )
    with torch.device("cuda"):
        drafter = K31DSparkDraftModel(
            ModelConfig(pretrained_config=config),
            max_draft_len=5,
            window=_STORE_WINDOW,
            mask_token_id=999,
            context_kv_only=True,
            helix_mapping=None,
        )
    g = torch.Generator().manual_seed(0)

    def weight(*shape):
        return (torch.randn(*shape, generator=g) * 0.1).bfloat16()

    weights = {
        "fc.weight": weight(_HIDDEN, _CAPTURES * _HIDDEN),
        "hidden_norm.weight": 1 + weight(_HIDDEN),
    }
    for i in range(_LAYERS):
        weights[f"layers.{i}.self_attn.k_proj.weight"] = weight(_KV_HEADS * _HEAD_DIM, _HIDDEN)
        weights[f"layers.{i}.self_attn.v_proj.weight"] = weight(_KV_HEADS * _HEAD_DIM, _HIDDEN)
        weights[f"layers.{i}.self_attn.k_norm.weight"] = 1 + weight(_HEAD_DIM)
    drafter.load_weights(weights)
    return drafter, weights


@_GPU
@torch.no_grad()  # As the model forward runs.
def test_the_context_rows_worker_stores_the_family_rows():
    """The real worker stores the last window positions of each prompt as one ``[K | V]`` row per token and layer.

    Each row is the drafter's own row at that absolute position. Its V half is ``v_proj`` of the projected capture.
    No other page slot is written, and the draft histories end at the prompt ends.
    """
    drafter, weights = _family_drafter()
    # The context-only drafter has no query projection, MLP or final norm, so it cannot draft.
    for layer in drafter.model.layers:
        assert layer.self_attn.q_proj is None and layer.self_attn.o_proj is None
        assert layer.mlp is None
    assert drafter.model.norm is None

    worker = object.__new__(modeling.K31DSparkContextRowsWorker)
    worker._draft_page_histories = {}
    worker._draft_page_views = None
    worker._draft_page_update = None
    manager = _DraftPages()
    lengths = [length for length, _ in _PROMPTS.values()]
    total = sum(lengths)
    g = torch.Generator(device="cuda").manual_seed(1)
    captured = torch.randn(
        total, _CAPTURES * _HIDDEN, generator=g, device="cuda", dtype=torch.bfloat16
    )
    positions = np.concatenate([np.arange(length) for length in lengths])
    spec_metadata = types.SimpleNamespace(
        request_ids=list(_PROMPTS),
        host_position_ids=positions,
        get_hidden_states=lambda n: captured[:n],
    )
    attn_metadata = types.SimpleNamespace(
        num_ctx_tokens=total,
        num_contexts=len(_PROMPTS),
        _seq_lens=torch.tensor(lengths),
        kv_cache_manager=manager,
        kv_cache_params=None,
    )
    assert worker._context_only_server(drafter, attn_metadata)

    worker._store_prefill_context(
        drafter, spec_metadata, attn_metadata, torch.from_numpy(positions).cuda(), total
    )
    torch.cuda.synchronize()

    # The drafter's own rows of every stored position, computed in one batch as the store computes them.
    stored, rows, page, offset = [], [], [], []
    row_base = 0
    for length, pages in _PROMPTS.values():
        tail = np.arange(max(0, length - _STORE_WINDOW), length)
        stored.append(tail)
        rows.append(row_base + tail)
        page.extend(pages[p // _PAGE] for p in tail)
        row_base += length
    stored = torch.from_numpy(np.concatenate(stored)).cuda()
    rows = torch.from_numpy(np.concatenate(rows)).cuda()
    page = torch.tensor(page)
    offset = stored.cpu() % _PAGE
    projected = drafter.project_target_hidden(captured.index_select(0, rows))
    expected, _ = drafter.precompute_context_kv(projected, stored)
    for layer in range(_LAYERS):
        got = manager.pools[layer, page, 0, 0, offset]
        assert torch.equal(got, expected[:, layer, 0])
        v_proj = weights[f"layers.{layer}.self_attn.v_proj.weight"].cuda()
        torch.testing.assert_close(
            got[:, _KV_HEADS * _HEAD_DIM :].float(),
            (projected @ v_proj.T).float(),
            atol=2e-2,
            rtol=2e-2,
        )
    written = torch.zeros(_NUM_PAGES, _PAGE, dtype=torch.bool)
    written[page, offset] = True
    assert not manager.pools[:, :, 0, 0][:, written.logical_not().cuda()].any()
    update = worker._draft_page_update
    assert update.request_ids == tuple(_PROMPTS)
    assert update.values_host.tolist() == [
        [min(_STORE_WINDOW, length), length] for length in lengths
    ]
