# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A checkpoint load deferred past a KernelBuilder rehearsal ends where a direct load does."""

import ast
import pathlib
import threading
import time

import pytest
import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.kernel_builder import KernelBuilder
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.models.modeling_llama import LlamaForCausalLM
from tensorrt_llm._torch.pyexecutor.model_loader import (
    DummyCheckpoint,
    ModelLoader,
    _ModuleTree,
    fill_rehearsal_values,
    loads_dummy_checkpoint,
    rehearses_on_dummy_weights,
    runner_rehearses,
)
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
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


def _kernel_builder(monkeypatch, rehearse, declared=True):
    monkeypatch.setattr(KernelBuilder, "_instance", KernelBuilder(enabled=True, rehearse=rehearse))
    monkeypatch.setattr(LlamaForCausalLM, "rehearses_on_dummy_weights", declared)


@cuda
def test_a_deferred_load_matches_a_direct_one(checkpoint, monkeypatch):
    _kernel_builder(monkeypatch, rehearse=True)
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


@cuda
def test_no_deferral_with_the_rehearsal_off(checkpoint, monkeypatch):
    _kernel_builder(monkeypatch, rehearse=False)
    loader, _ = _load(checkpoint, defer_checkpoint=True)
    assert not loader.has_deferred_checkpoint


@cuda
def test_no_deferral_for_a_model_that_does_not_rehearse_on_dummy_weights(checkpoint, monkeypatch):
    _kernel_builder(monkeypatch, rehearse=True, declared=False)
    loader, _ = _load(checkpoint, defer_checkpoint=True)
    assert not loader.has_deferred_checkpoint


@cuda
def test_no_deferral_where_a_module_cannot_reload_its_weights(checkpoint, monkeypatch):
    _kernel_builder(monkeypatch, rehearse=True)
    monkeypatch.setattr(LlamaForCausalLM, "supports_weight_reload", False, raising=False)
    loader, _ = _load(checkpoint, defer_checkpoint=True)
    assert not loader.has_deferred_checkpoint


def _record_load_builds(monkeypatch, modules):
    """List what a load queues beside its checkpoint read (``_start_load_builds``)
    and whether the builds are held open when the checkpoint is read."""
    from tensorrt_llm._torch import flashinfer_utils

    monkeypatch.setattr(LlamaForCausalLM, "flashinfer_modules_to_prebuild", modules)
    events = []
    monkeypatch.setattr(
        flashinfer_utils,
        "queue_flashinfer_module_builds",
        lambda names: events.append(("queued", tuple(names), KernelBuilder.get().rehearsing())),
    )
    read = ModelLoader._load_checkpoint_weights

    def checkpoint_read(self, *args, **kwargs):
        events.append(("checkpoint", self.has_load_builds))
        return read(self, *args, **kwargs)

    monkeypatch.setattr(ModelLoader, "_load_checkpoint_weights", checkpoint_read)
    return events


@cuda
def test_a_model_that_does_not_rehearse_builds_its_flashinfer_modules_while_it_loads(
    checkpoint, monkeypatch
):
    _kernel_builder(monkeypatch, rehearse=True, declared=False)
    events = _record_load_builds(monkeypatch, ("sampling", "trtllm_utils"))
    loader, _ = _load(checkpoint, defer_checkpoint=True)
    assert not loader.has_deferred_checkpoint
    # Queued in a rehearsal before the checkpoint is read, and held open beside the read.
    assert events == [("queued", ("sampling", "trtllm_utils"), True), ("checkpoint", True)]
    assert loader.has_load_builds
    loader.join_load_builds()
    assert not loader.has_load_builds


@cuda
@pytest.mark.parametrize(
    "defer, rehearse, declared, modules",
    [
        (False, True, False, ("sampling",)),
        (True, False, False, ("sampling",)),
        (True, True, False, ()),
        (True, True, True, ("sampling",)),
    ],
    ids=["not_deferring", "rehearsal_off", "no_modules", "rehearses_on_dummy_weights"],
)
def test_no_builds_beside_the_checkpoint_load(
    checkpoint, monkeypatch, defer, rehearse, declared, modules
):
    _kernel_builder(monkeypatch, rehearse=rehearse, declared=declared)
    events = _record_load_builds(monkeypatch, modules)
    loader, _ = _load(checkpoint, defer_checkpoint=defer)
    assert not loader.has_load_builds
    # A model that rehearses on dummy weights defers its checkpoint instead.
    assert loader.has_deferred_checkpoint == declared
    assert ("queued", modules, True) not in events


@pytest.mark.cpu_only
def test_flashinfer_describes_every_module_a_model_can_prebuild(monkeypatch):
    from tensorrt_llm._torch import flashinfer_utils

    if not flashinfer_utils.IS_FLASHINFER_AVAILABLE:
        pytest.skip("flashinfer is not installed")
    queued = []
    monkeypatch.setattr(
        flashinfer_utils,
        "queue_flashinfer_module_build",
        lambda name, gen_spec: queued.append((name, gen_spec)),
    )
    names = list(flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES)
    flashinfer_utils.queue_flashinfer_module_builds(names)
    assert [name for name, _ in queued] == names
    for name, gen_spec in queued:
        module, function = flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES[name]
        # A function the worker process imports by name.
        assert callable(gen_spec) and gen_spec.__name__ == function, name
    # A module this FlashInfer does not describe and an unknown name are left to their first
    # use; a repeated name is queued once.
    monkeypatch.setitem(
        flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES, "missing", ("flashinfer.jit", "gen_none")
    )
    queued.clear()
    flashinfer_utils.queue_flashinfer_module_builds(["missing", "unknown", "sampling", "sampling"])
    assert [name for name, _ in queued] == ["sampling"]


def _listed_flashinfer_modules():
    """Every ``flashinfer_modules_to_prebuild`` class attribute in the model packages."""
    from tensorrt_llm._torch import flashinfer_utils

    torch_root = pathlib.Path(flashinfer_utils.__file__).parent
    paths = sorted((torch_root / "modeling_v2" / "models").rglob("modeling.py"))
    paths += sorted((torch_root / "models").glob("*.py"))
    listed = {}
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if not isinstance(node, ast.ClassDef):
                continue
            for statement in node.body:
                if (
                    isinstance(statement, ast.Assign)
                    and any(
                        isinstance(target, ast.Name)
                        and target.id == "flashinfer_modules_to_prebuild"
                        for target in statement.targets
                    )
                    and isinstance(statement.value, ast.Tuple)
                ):
                    listed[node.name] = tuple(
                        element.value
                        for element in statement.value.elts
                        if isinstance(element, ast.Constant)
                    )
    return listed


@pytest.mark.cpu_only
def test_every_model_lists_known_flashinfer_modules():
    from tensorrt_llm._torch import flashinfer_utils

    listed = _listed_flashinfer_modules()
    assert {"ModelingV2MiniMaxM3Nvfp4Sm103Tp4", "ModelingV2MiniMaxM3Nvfp4Sm103Tp8"} <= set(listed)
    for class_name, names in listed.items():
        assert names, class_name
        unknown = set(names) - set(flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES)
        assert not unknown, f"{class_name} lists unknown modules {sorted(unknown)}"


@pytest.mark.cpu_only
def test_only_a_decoder_runner_with_context_warmups_rehearses():
    from types import SimpleNamespace

    def model(**config):
        config = {"is_generation": True, "is_encoder_decoder": False, **config}
        return SimpleNamespace(model_config=SimpleNamespace(**config))

    def args(**flags):
        return SimpleNamespace(**{"mm_encoder_only": False, "encode_only": False, **flags})

    assert runner_rehearses(model(), args())
    # Encoder-decoder: no context warmups. Pooling, encode-only, multimodal encoder: no decoder.
    assert not runner_rehearses(model(is_encoder_decoder=True), args())
    assert not runner_rehearses(model(is_generation=False), args())
    assert not runner_rehearses(model(), args(encode_only=True))
    assert not runner_rehearses(model(), args(mm_encoder_only=True))


@pytest.mark.cpu_only
def test_a_modeling_v2_target_rehearses_where_its_own_class_declares_it():
    from types import SimpleNamespace

    class V1Model:
        rehearses_on_dummy_weights = True
        loads_dummy_checkpoint = True

    class Undeclared:
        pass

    class OnTheV1Model(V1Model):
        pass

    class Declaring(V1Model):
        rehearses_on_dummy_weights = True

    class DeclaringBoth(V1Model):
        rehearses_on_dummy_weights = True
        loads_dummy_checkpoint = True

    def model(cls, modeling_v2_target=None):
        instance = cls()
        instance.model_config = SimpleNamespace(modeling_v2_target=modeling_v2_target)
        return instance

    assert rehearses_on_dummy_weights(model(V1Model))
    assert loads_dummy_checkpoint(model(V1Model))
    assert not rehearses_on_dummy_weights(model(Undeclared))
    assert not loads_dummy_checkpoint(model(Undeclared))
    # A Modeling V2 target built on a V1 model class does not take that class's declarations.
    assert not rehearses_on_dummy_weights(model(OnTheV1Model, OnTheV1Model))
    assert not loads_dummy_checkpoint(model(OnTheV1Model, OnTheV1Model))
    assert rehearses_on_dummy_weights(model(Declaring, Declaring))
    assert not loads_dummy_checkpoint(model(Declaring, Declaring))
    assert loads_dummy_checkpoint(model(DeclaringBoth, DeclaringBoth))


@pytest.mark.cpu_only
def test_a_dummy_checkpoint_reads_the_headers_and_gives_rehearsal_values(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    # Stored values a forward would not run on: rehearsal values must take their place.
    safetensors_torch.save_file(
        {
            "w": torch.full((4, 6), 7.0, dtype=torch.bfloat16),
            "i": torch.full((3,), -7, dtype=torch.int32),
        },
        str(tmp_path / "model-00001-of-00002.safetensors"),
    )
    safetensors_torch.save_file(
        {"q": torch.full((4, 6), 448.0).to(torch.float8_e4m3fn)},
        str(tmp_path / "model-00002-of-00002.safetensors"),
    )
    # A sharded checkpoint's consolidated copy is not among the files a load reads.
    safetensors_torch.save_file({"all": torch.zeros(2)}, str(tmp_path / "consolidated.safetensors"))
    checkpoint = DummyCheckpoint(str(tmp_path), torch.device("cpu"))
    assert sorted(checkpoint) == ["i", "q", "w"] and len(checkpoint) == 3
    assert checkpoint["w"].get_shape() == [4, 6]
    # Indexed as a lazy SafeTensors slice: a tensor of the indexed shape.
    rows = checkpoint["w"][1:3]
    assert rows.shape == (2, 6) and rows.dtype == torch.bfloat16
    assert rows.abs().max().item() <= 1e-3
    columns = checkpoint["q"][:, 2:5]
    assert columns.shape == (4, 3) and columns.dtype == torch.float8_e4m3fn
    assert columns.float().abs().max().item() <= 3.0
    assert torch.equal(checkpoint["i"][...], torch.zeros(3, dtype=torch.int32))
    with pytest.raises(ValueError):
        DummyCheckpoint(str(tmp_path / "missing"), torch.device("cpu"))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "world_size, admitted, read",
    [(2, True, ["b", "d"]), (8, True, []), (2, False, [])],
    ids=["one_node", "two_nodes", "does_not_fit"],
)
def test_a_rehearsal_reads_its_ranks_share_of_the_checkpoint_into_the_page_cache(
    monkeypatch, tmp_path, world_size, admitted, read
):
    from tensorrt_llm._torch.pyexecutor import model_loader

    # A sharded checkpoint's consolidated copy is not among the files a load reads.
    for name in ("a", "b", "c", "consolidated", "d"):
        (tmp_path / f"{name}.safetensors").write_bytes(b"\0" * 8)
    populated, all_read = [], threading.Event()

    def populate(file_name, window_bytes, on_window):
        populated.append(pathlib.Path(file_name).stem)
        if len(populated) == len(read):
            all_read.set()
        return 8

    monkeypatch.setattr(model_loader, "populate_file_pages", populate)
    monkeypatch.setattr(model_loader, "memory_admission", lambda size, available: (admitted, 0))
    # Rank 1 of a model on one node of four GPUs, or on two nodes.
    mapping = Mapping(world_size=world_size, rank=1, gpus_per_node=4, tp_size=world_size)
    prefetch = model_loader._CheckpointPrefetch.start(str(tmp_path), mapping)
    assert (prefetch is not None) == bool(read)
    if prefetch is not None:
        assert all_read.wait(timeout=60)
        prefetch.stop()
    assert populated == read


@pytest.mark.cpu_only
def test_the_checkpoint_reads_end_when_the_checkpoint_has_loaded(monkeypatch, tmp_path):
    from tensorrt_llm._torch.pyexecutor import model_loader

    (tmp_path / "model.safetensors").write_bytes(b"\0" * 8)
    reading, windows = threading.Event(), []

    def populate(file_name, window_bytes, on_window):
        # A file that takes minutes to read; each window ends with on_window.
        for _ in range(600_000):
            windows.append(window_bytes)
            reading.set()
            on_window(window_bytes)
            time.sleep(0.0001)
        return len(windows) * window_bytes

    monkeypatch.setattr(model_loader, "populate_file_pages", populate)
    monkeypatch.setattr(model_loader, "memory_admission", lambda size, available: (True, 0))
    prefetch = model_loader._CheckpointPrefetch.start(str(tmp_path), Mapping())
    assert prefetch is not None and reading.wait(timeout=60)
    prefetch.stop()
    # The stop ends the read at the window in flight, not at the end of the file.
    assert len(windows) < 600_000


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
    from types import SimpleNamespace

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
    from types import SimpleNamespace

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
    runner = SimpleNamespace(_context_warmups_supported=False, mapping=SimpleNamespace(cp_size=1))
    warmup.DecoderWarmup.rehearse(runner, resources)
    assert queued == ["sampling"] + ([("msa_indexer", manager)] if kv_cache else [])


@pytest.mark.cpu_only
def test_the_rehearsal_leaves_the_msa_indexer_prewarm_to_load_its_variants(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import msa_indexer

    runs = []
    monkeypatch.setattr(msa_indexer, "_run_split_proxy_variants", lambda *args: runs.append(args))
    msa_indexer.prewarm_split_proxy_variants.cache_clear()
    args = (torch.float8_e4m3fn, 8, 64)
    try:
        msa_indexer.queue_split_proxy_variant_builds(*args)
        msa_indexer.prewarm_split_proxy_variants(*args)
        msa_indexer.prewarm_split_proxy_variants(*args)
    finally:
        msa_indexer.prewarm_split_proxy_variants.cache_clear()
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
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import _rehearsal_configs

    config = SimpleNamespace(
        max_batch_size=max_batch_size, max_seq_len=1 << 20, max_total_draft_tokens=3
    )
    assert _rehearsal_configs(SimpleNamespace(_config=config), warmup_configs) == expected


@pytest.mark.cpu_only
def test_the_rehearsal_builds_the_sampling_module_the_sampler_loads(monkeypatch):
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
    sampler_ops.queue_sampling_module_build()
    # The spec whose module flashinfer's own get_sampling_module builds and loads.
    assert queued == [("sampling", flashinfer.sampling.gen_sampling_module)]


@pytest.mark.cpu_only
def test_the_module_tree_goes_back_as_created():
    draft = torch.nn.Module()
    draft.embed_tokens = None  # an attribute, not a submodule
    draft.lm_head = torch.nn.Linear(2, 4)
    root = torch.nn.Module()
    root.draft = draft
    root.embed_tokens = torch.nn.Embedding(4, 2)
    root.cache = None  # built by a forward
    tree = _ModuleTree(root)
    # Tying the draft to the target moves the name to the submodules.
    draft.embed_tokens = root.embed_tokens
    draft.lm_head = None
    root.cache = torch.zeros(3)
    tree.restore()
    assert draft.embed_tokens is None and "embed_tokens" not in draft._modules
    assert isinstance(draft.lm_head, torch.nn.Linear)
    assert root.cache is None


@pytest.mark.cpu_only
def test_parameters_go_back_to_their_layouts_as_created():
    root = torch.nn.Module()
    root.a, root.b, root.c = torch.nn.Linear(4, 2), torch.nn.Linear(4, 2), torch.nn.Linear(4, 2)
    root.d = torch.nn.Linear(4, 2)
    root.b.weight = root.a.weight  # one parameter in two slots
    kept = root.c.weight
    created = {name: getattr(root, name).weight.data_ptr() for name in "ad"}
    created_bias = root.c.bias.data_ptr()
    tree = _ModuleTree(root)
    # Post-load processing releases one parameter, replaces another with a new layout, and
    # frees the memory of a third in place.
    root.a.weight.data = root.a.weight.data.new_empty(0)
    root.c.bias = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16))
    root.d.weight.untyped_storage().resize_(0)
    tree.restore()
    tree.restore_parameters()
    assert root.a.weight.shape == (2, 4) and root.b.weight is root.a.weight
    assert root.c.bias.shape == (2,) and root.c.bias.dtype == torch.float32
    assert root.c.weight is kept
    # The checkpoint loads into the memory the parameters were created in, unless that memory
    # was released.
    assert root.a.weight.data_ptr() == created["a"] and root.c.bias.data_ptr() == created_bias
    assert root.d.weight.shape == (2, 4) and root.d.weight.untyped_storage().nbytes() == 32


@cuda
def test_rehearsal_values_are_bounded_and_indices_zero():
    floats = torch.full((64,), float("nan"), device="cuda", dtype=torch.bfloat16)
    fp8 = torch.empty(64, device="cuda", dtype=torch.float8_e4m3fn)
    index = torch.full((64,), -7, device="cuda", dtype=torch.int32)
    fill_rehearsal_values([floats, fp8, index])
    assert floats.abs().max().item() <= 1e-3
    assert fp8.float().abs().max().item() <= 3.0
    assert torch.equal(index, torch.zeros_like(index))
