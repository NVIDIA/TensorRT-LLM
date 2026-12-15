# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A checkpoint load deferred past a KernelBuilder rehearsal ends where a direct load does."""

import ast
import functools
import pathlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.kernel_builder import KernelBuilder
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.models.modeling_llama import LlamaForCausalLM
from tensorrt_llm._torch.pyexecutor.model_loader import (
    ModelLoader,
    _ModuleTree,
    fill_rehearsal_values,
    rehearses_on_dummy_weights,
)
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import LoadFormat, TorchLlmArgs
from tensorrt_llm.mapping import Mapping

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        torch_dtype="bfloat16",
    )
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("llama")
    transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    return str(path)


def _load(checkpoint, defer_checkpoint):
    loader = ModelLoader(
        llm_args=TorchLlmArgs(model=checkpoint),
        mapping=Mapping(),
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=128,
        max_seq_len=128,
    )
    model, _ = loader.load(checkpoint, HfCheckpointLoader(), defer_checkpoint=defer_checkpoint)
    return loader, model


def _state(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _forward_logits(model, input_ids):
    num_tokens = input_ids.numel()
    metadata = TrtllmAttentionMetadata(
        max_num_requests=1,
        max_num_tokens=num_tokens,
        mapping=model.model_config.mapping,
        num_contexts=1,
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        request_ids=[0],
    )
    metadata.max_seq_len = num_tokens
    metadata.prepare()
    position_ids = torch.arange(num_tokens, dtype=torch.int64, device=input_ids.device).unsqueeze(0)
    with torch.inference_mode():
        return model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            attn_metadata=metadata,
            return_context_logits=True,
        ).clone()


@cuda
def test_a_deferred_load_matches_a_direct_one(checkpoint, monkeypatch):
    monkeypatch.setattr(KernelBuilder, "_instance", KernelBuilder(enabled=True, rehearse=True))
    monkeypatch.setattr(LlamaForCausalLM, "rehearses_on_dummy_weights", True)
    input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    _, direct = _load(checkpoint, defer_checkpoint=False)
    expected = _state(direct)
    expected_logits = _forward_logits(direct, input_ids)
    del direct

    loader, model = _load(checkpoint, defer_checkpoint=True)
    assert loader.has_deferred_checkpoint
    rehearsal = _state(model)
    # The model holds dummy weights until the checkpoint loads.
    assert any(not torch.equal(rehearsal[name], expected[name]) for name in expected)
    # Run a forward on the dummy weights as the rehearsal does, before loading the checkpoint,
    # so forward-populated caches or buffers on reused parameter storage are exercised too.
    rehearsal_logits = _forward_logits(model, input_ids)
    assert not torch.allclose(rehearsal_logits, expected_logits)
    loader.load_deferred_checkpoint(model)
    assert not loader.has_deferred_checkpoint
    loaded = _state(model)
    assert loaded.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(loaded[name], tensor), name
    loaded_logits = _forward_logits(model, input_ids)
    torch.testing.assert_close(loaded_logits, expected_logits)


# Each case changes one condition of the deferral from a state that defers.
_DEFER_CONDITIONS = {
    "defers": {},
    "rehearsal_off": {"rehearse": False},
    "not_declared": {"declared": False},
    "dummy_load_format": {"load_format": LoadFormat.DUMMY},
    "mx_checkpoint": {"checkpoint_format": CheckpointFormat.MX},
    "weights_memory_tag": {"model_weights_memory_tag": "model_weights"},
    "moe_load_balancer": {"moe_load_balancer": object()},
    "megamoe_layout": {"megamoe_layout": "die_local"},
    "no_weight_reload": {"supports_weight_reload": False},
    "regular_checkpoint_loading": {"_requires_regular_checkpoint_loading": True},
    "dflash_drafter": {"spec_dec_mode": SpeculativeDecodingMode.DFLASH},
    "dspark_drafter": {"spec_dec_mode": SpeculativeDecodingMode.DSPARK},
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("condition", list(_DEFER_CONDITIONS))
def test_the_checkpoint_load_defers_only_where_every_condition_holds(monkeypatch, condition):
    change = _DEFER_CONDITIONS[condition]
    rehearse = change.get("rehearse", True)
    monkeypatch.setattr(KernelBuilder, "_instance", KernelBuilder(enabled=True, rehearse=rehearse))
    monkeypatch.setenv("MEGAMOE_UGPU_LAYOUT", change.get("megamoe_layout", "none"))
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model.model_config = SimpleNamespace(modeling_v2_target=None)
    model.rehearses_on_dummy_weights = change.get("declared", True)
    for name in ("supports_weight_reload", "_requires_regular_checkpoint_loading"):
        if name in change:
            setattr(model[0], name, change[name])
    mode = change.get("spec_dec_mode")
    loader = SimpleNamespace(
        llm_args=SimpleNamespace(load_format=change.get("load_format", LoadFormat.AUTO)),
        model_weights_memory_tag=change.get("model_weights_memory_tag"),
        spec_config=None if mode is None else SimpleNamespace(spec_dec_mode=mode),
    )
    checkpoint_loader = SimpleNamespace(
        checkpoint_format=change.get("checkpoint_format", CheckpointFormat.HF)
    )
    defers = ModelLoader._can_defer_checkpoint(
        loader, model, checkpoint_loader, change.get("moe_load_balancer")
    )
    assert defers == (condition == "defers")


@pytest.mark.cpu_only
def test_the_rehearsal_queues_the_flashinfer_modules_of_the_m3_targets(monkeypatch):
    from tensorrt_llm._torch import flashinfer_utils
    from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as sampler_ops

    if not flashinfer_utils.IS_FLASHINFER_AVAILABLE:
        pytest.skip("flashinfer is not installed")
    import flashinfer.sampling

    queued = []
    monkeypatch.setattr(
        flashinfer_utils,
        "queue_flashinfer_module_build",
        lambda name, gen_spec: queued.append((name, gen_spec)),
    )
    models = pathlib.Path(flashinfer_utils.__file__).parent / "modeling_v2" / "models"
    for target in ("tp4", "tp8"):
        path = models / "minimax_m3" / f"minimax_m3_nvfp4__sm_103__{target}" / "modeling.py"
        (names,) = [
            ast.literal_eval(node.value)
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) == "flashinfer_modules_to_prebuild"
        ]
        queued.clear()
        flashinfer_utils.queue_flashinfer_module_builds(names)
        # Each listed module is queued with the function that the worker process imports by name.
        assert [name for name, _ in queued] == list(names), target
        for name, gen_spec in queued:
            assert gen_spec.__name__ == flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES[name][1]
    # A module that this FlashInfer does not describe and an unknown name are left to their first
    # use; a repeated name is queued once.
    monkeypatch.setitem(
        flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES, "missing", ("flashinfer.jit", "gen_none")
    )
    queued.clear()
    flashinfer_utils.queue_flashinfer_module_builds(["missing", "unknown", "sampling", "sampling"])
    assert [name for name, _ in queued] == ["sampling"]
    # The sampler queues the spec of the module that flashinfer's own get_sampling_module loads.
    queued.clear()
    sampler_ops.queue_sampling_module_build()
    assert queued == [("sampling", flashinfer.sampling.gen_sampling_module)]


@pytest.mark.cpu_only
def test_a_modeling_v2_target_rehearses_where_its_own_class_declares_it():
    class V1Model:
        rehearses_on_dummy_weights = True

    class Undeclared:
        pass

    class OnTheV1Model(V1Model):
        pass

    class Declaring(V1Model):
        rehearses_on_dummy_weights = True

    def model(cls, modeling_v2_target=None):
        instance = cls()
        instance.model_config = SimpleNamespace(modeling_v2_target=modeling_v2_target)
        return instance

    assert rehearses_on_dummy_weights(model(V1Model))
    assert not rehearses_on_dummy_weights(model(Undeclared))
    assert not rehearses_on_dummy_weights(Undeclared())  # A model without a model_config.
    # A Modeling V2 target built on a V1 model class does not take that class's declaration.
    assert not rehearses_on_dummy_weights(model(OnTheV1Model, OnTheV1Model))
    assert rehearses_on_dummy_weights(model(Declaring, Declaring))


@pytest.mark.cpu_only
@pytest.mark.parametrize("deferred", [False, True], ids=["direct", "deferred"])
def test_the_weight_loading_phase_completes_when_the_checkpoint_loads(
    monkeypatch, tmp_path, deferred
):
    """The ``model_weight_loading`` completion event (``TRTLLM_STARTUP_EVENT_DIR``) of a
    deferred load waits for its checkpoint, not for the dummy weights."""
    from tensorrt_llm._startup import _StartupTimer
    from tensorrt_llm._torch.pyexecutor import model_engine

    class Loader:
        has_deferred_checkpoint = False

        def load(self, *, checkpoint_dir, checkpoint_loader, defer_checkpoint):
            self.has_deferred_checkpoint = defer_checkpoint
            return torch.nn.Linear(1, 1), None

        def load_deferred_checkpoint(self, model):
            self.has_deferred_checkpoint = False

    monkeypatch.setenv("TRTLLM_STARTUP_EVENT_DIR", str(tmp_path))
    monkeypatch.setattr(model_engine, "create_model_loader", lambda *args, **kwargs: Loader())
    engine = model_engine.ModelEngine.__new__(model_engine.ModelEngine)
    engine._cleanup_done = True  # Nothing for the finalizer to release.
    engine.llm_args = engine.spec_config = None
    engine.mapping = Mapping()
    engine.max_num_tokens = engine.max_seq_len = 128
    event = tmp_path / "model_weight_loading.rank-0.done"
    with _StartupTimer("executor_creation") as timer:
        engine._load_model(
            model_path="model",
            model=None,
            checkpoint_loader=None,
            model_weights_memory_tag=None,
            model_weights_restore_mode=None,
            startup_timer=timer,
            defer_checkpoint=deferred,
        )
        assert engine.has_deferred_checkpoint == deferred
        assert event.exists() != deferred
        if deferred:
            for refit_step in (
                "unwrap_compiled_model_for_refit",
                "restore_compiled_model_after_refit",
                "invalidate_multimodal_encoder_cache",
            ):
                monkeypatch.setattr(engine, refit_step, lambda *args: None)
            engine.load_deferred_checkpoint()
            assert event.exists()


@pytest.mark.cpu_only
@pytest.mark.parametrize("modules", [("sampling", "trtllm_utils"), ()], ids=["listed", "none"])
def test_a_rehearsal_queues_the_listed_flashinfer_modules_before_its_forwards(monkeypatch, modules):
    from tensorrt_llm._torch import flashinfer_utils
    from tensorrt_llm._torch.pyexecutor import rehearsal

    monkeypatch.setattr(KernelBuilder, "_instance", KernelBuilder(enabled=True, rehearse=True))
    events = []
    monkeypatch.setattr(
        flashinfer_utils,
        "queue_flashinfer_module_builds",
        lambda names: events.append(("queued", tuple(names), KernelBuilder.get().rehearsing())),
    )
    monkeypatch.setattr(rehearsal, "get_spec_resource_manager", lambda engine: None)

    class Creator:
        """A KV cache creator whose managers the rehearsal builds and tears down."""

        _kv_cache_config = SimpleNamespace(model_copy=lambda deep, update: None)

        def prepare_rehearsal(self):
            events.append(("sized",))

        def build_managers(self, resources, estimating_kv_cache):
            events.append(("managers", estimating_kv_cache))

    engine = SimpleNamespace(
        model=SimpleNamespace(flashinfer_modules_to_prebuild=modules),
        rehearse=lambda resources: events.append(("forwards", KernelBuilder.get().rehearsing())),
    )
    rehearsal.Rehearsal().rehearse(engine, Creator())
    queued = [("queued", modules, True)] if modules else []
    assert events == queued + [("sized",), ("managers", True), ("forwards", True)]


@pytest.mark.cpu_only
@pytest.mark.parametrize("kv_cache", [False, True], ids=["no_kv_cache", "kv_cache"])
def test_a_rehearsal_queues_the_prewarms_kernels_without_a_forward(monkeypatch, kv_cache):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import warmup

    queued = []
    monkeypatch.setattr(warmup, "queue_sampling_module_build", lambda: queued.append("sampling"))
    monkeypatch.setattr(
        warmup,
        "_queue_minimax_m3_msa_indexer_builds",
        lambda runner, manager: queued.append(("msa_indexer", manager)),
    )
    manager = object() if kv_cache else None
    resources = SimpleNamespace(get_resource_manager=lambda _: manager)
    # No KV cache manager, or no context warmups: the rehearsal runs no forward, as the
    # warmup's early returns do. The MSA indexer's prewarm needs the KV cache manager.
    runner = SimpleNamespace(
        _context_warmups_supported=False,
        mapping=SimpleNamespace(cp_size=1),
        _graphs=SimpleNamespace(rehearsed=False),
    )
    warmup.DecoderWarmup.rehearse(runner, resources)
    assert queued == ["sampling"] + ([("msa_indexer", manager)] if kv_cache else [])
    # The decode graphs' warmup-only pass then runs as after a rehearsal.
    assert runner._graphs.rehearsed


@pytest.mark.cpu_only
def test_the_rehearsal_leaves_the_msa_indexer_prewarm_to_load_its_variants(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import msa_indexer
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import warmup

    # The rehearsal calls the function under the prewarm's cache.
    assert callable(msa_indexer.prewarm_split_proxy_variants.__wrapped__)
    runs = []
    prewarm = functools.lru_cache(maxsize=None)(lambda *args: runs.append(args))
    args = (torch.float8_e4m3fn, 8, 64)
    hooks = SimpleNamespace(sparse_attention=None)
    monkeypatch.setattr(msa_indexer, "prewarm_split_proxy_variants", prewarm)
    monkeypatch.setattr(warmup, "_minimax_m3_msa_indexer_prewarm_args", lambda *_: args)
    monkeypatch.setattr(warmup, "runtime_hooks_of", lambda _: hooks)
    warmup._queue_minimax_m3_msa_indexer_builds(SimpleNamespace(model=None), None)
    prewarm(*args)
    prewarm(*args)
    # The rehearsal's run queues the builds; the warmup's first call still runs, to load them.
    assert runs == [args, args]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "warmup_configs, max_batch_size, expected",
    [
        ([(512, 0), (4, 1)], 64, [(512, 0), (4, 1), (512, 1)]),
        # Generation only, or no generation batch (a context-only cache, guided decoding, PP).
        ([(256, 64)], 64, [(256, 64)]),
        ([(512, 0)], 64, [(512, 0)]),
        # One request per step: no step has both kinds of rows.
        ([(512, 0), (4, 1)], 1, [(512, 0), (4, 1)]),
    ],
    ids=["mixed", "generation_only", "no_generation", "batch_size_1"],
)
def test_the_rehearsal_adds_a_mixed_batch_where_it_has_both_kinds_of_batch(
    warmup_configs, max_batch_size, expected
):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import _rehearsal_configs

    config = SimpleNamespace(
        max_batch_size=max_batch_size, max_seq_len=1 << 20, max_total_draft_tokens=3
    )
    assert _rehearsal_configs(SimpleNamespace(_config=config), warmup_configs) == expected


@pytest.mark.cpu_only
def test_the_module_tree_and_its_parameters_go_back_as_created():
    root = torch.nn.Module()
    root.draft = torch.nn.Module()
    root.draft.embed_tokens = None  # an attribute, not a submodule
    root.draft.lm_head = torch.nn.Linear(2, 4)
    root.embed_tokens = torch.nn.Embedding(4, 2)
    root.cache = None  # built by a forward
    root.a, root.b, root.c, root.d = (torch.nn.Linear(4, 2) for _ in range(4))
    root.b.weight = root.a.weight  # one parameter in two slots
    kept = root.c.weight
    created = {name: getattr(root, name).weight.data_ptr() for name in "ad"}
    created_bias = root.c.bias.data_ptr()
    tree = _ModuleTree(root)
    # Tying the draft to the target moves the name to the submodules.
    root.draft.embed_tokens = root.embed_tokens
    root.draft.lm_head = None
    root.cache = torch.zeros(3)
    # Post-load processing releases one parameter, replaces another with a new layout, and
    # frees the memory of a third in place.
    root.a.weight.data = root.a.weight.data.new_empty(0)
    root.c.bias = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16))
    root.d.weight.untyped_storage().resize_(0)
    tree.restore()
    tree.restore_parameters()
    assert root.draft.embed_tokens is None and "embed_tokens" not in root.draft._modules
    assert isinstance(root.draft.lm_head, torch.nn.Linear)
    assert root.cache is None
    assert root.a.weight.shape == (2, 4) and root.b.weight is root.a.weight
    assert root.c.bias.shape == (2,) and root.c.bias.dtype == torch.float32
    assert root.c.weight is kept
    # The checkpoint loads into the memory the parameters were created in, unless that memory
    # was released.
    assert root.a.weight.data_ptr() == created["a"] and root.c.bias.data_ptr() == created_bias
    assert root.d.weight.shape == (2, 4) and root.d.weight.untyped_storage().nbytes() == 32


@pytest.mark.cpu_only
def test_rehearsal_values_are_bounded_and_indices_zero():
    floats = torch.full((64,), float("nan"), dtype=torch.bfloat16)
    fp8 = torch.empty(64, dtype=torch.float8_e4m3fn)
    index = torch.full((64,), -7, dtype=torch.int32)
    fill_rehearsal_values([floats, fp8, index])
    assert floats.abs().max().item() <= 1e-3
    assert fp8.float().abs().max().item() <= 3.0
    assert torch.equal(index, torch.zeros_like(index))
