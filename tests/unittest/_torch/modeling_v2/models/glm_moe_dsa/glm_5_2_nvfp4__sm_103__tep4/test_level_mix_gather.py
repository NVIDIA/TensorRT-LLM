# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix on the GLM-5.2 sm_103 tep4 target: a low-precision GPU cache level read where it is.

The target runs on the engine's DSA attention metadata and on its own subclass of the DSA family's KV
cache manager (`cache_manager.Glm52Sm103Tep4CacheManager`), and reads KV with its own kernels: a pool
tensor plus global row indices. With a level method named in `kv_cache_compression_config` the manager
has two GPU cache levels and the target takes, after top-k, the rows the DSA family's gather reader
prepares (`models/glm_moe_dsa/level_mix.py`). What this pins, on the REAL manager class and a REAL
attention metadata, with blocks moved to the low level by the first N / last N method:

* the declaration: the target's class is ON while a Modeling V2 target is selected; the DSA family's
  class, the family base class and a subclass of the target's class are not (inactive, one reason);
* every row the target's sparse MLA kernels receive, generation rows and context rows over a reused
  prefix: the bytes written for a block in level 0, the decode of the stored record for a block in
  the low level; and the operands are what those kernels take (one contiguous 16-byte aligned pool
  of 576-byte rows, int32 rows with a valid prefix and a -1 tail);
* the indexer's keys of both levels: the generation scorer runs once per level with that level's key
  view and page table and every position is scored from the level its block is in; the prefill key
  gather returns every token's key and scale;
* the class the engine builds for the target's model: with nothing configured the class main resolves
  (`DSACacheManagerV2` itself, or the V1 `DSACacheManager`: no error, no "model-declared" line), with a
  level method on V2 the target's class, taken in the creator's one place;
* `direct` asked: the reader of this class offers the default connection alone and takes it;
* the lossless `raw` format (by name): the same calls, every row and key is the bytes written;
* a block in no level raises before anything is read; nothing configured: no reader, no state.

Nothing here runs an sm_103 kernel: the module under test imports none, so this runs on any GPU of
the SM100 family. The kernels themselves are covered by the target's own op tests and by the
real-model run (tokens against the switch-off run of the same target).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# The level-mix test helpers of the KV cache directory (real managers, known bytes in pages).
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "pyexecutor" / "kv_cache"))

import test_level_mix_capacity as helpers  # noqa: E402

import tensorrt_llm  # noqa: E402, F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (  # noqa: E402
    DSACacheManager,
    DSACacheManagerV2,
)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa import level_mix as glm_level_mix  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4 import (  # noqa: E402, E501
    cache_manager as target_cache_manager,
)
from tensorrt_llm._torch.pyexecutor import _util as util_mod  # noqa: E402
from tensorrt_llm._torch.pyexecutor._util import (  # noqa: E402
    create_kv_cache_compression_manager,
    model_declared_kv_cache_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read, level_mix_switch  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import (  # noqa: E402
    LevelMixFacts,
    LevelMixSettings,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (  # noqa: E402
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import get_level_mix_reader  # noqa: E402
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (  # noqa: E402
    DEFAULT_RUNTIME_HOOKS,
    runtime_hooks_of,
)
from tensorrt_llm._utils import is_sm_100f  # noqa: E402
from tensorrt_llm.bindings import DataType  # noqa: E402
from tensorrt_llm.llmapi.llm_args import (  # noqa: E402
    DeepSeekSparseAttentionConfig,
    KvCacheConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping  # noqa: E402
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig  # noqa: E402

TargetManager = target_cache_manager.Glm52Sm103Tep4CacheManager
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="a CUDA GPU of the SM100 family is required",
)
BLOCK, LATENT, LAYERS = helpers.BLOCK, helpers.LATENT, helpers.LAYERS
INDEX_BYTES = helpers.INDEX_BYTES
KEY_BYTES = 128
TOPK = 256
FIRST_N = LAST_N = 64
METHOD = {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
SHARES = {"gpu_lo_fraction": 0.5}
VARIABLES = (
    level_mix_switch.LEVEL_MIX_ENV,
    level_mix_read.LEVEL_MIX_READ_ENV,
    level_mix_read.LEVEL_MIX_CHECK_ENV,
    level_mix_read.POOL_SCRATCH_ENV,
    wiring.LOW_FRACTION_ENV,
    wiring.TRACE_ENV,
    wiring.SHORT_SEQ_MHA_ENV,
)


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variables and gives back what a configuration exported."""
    for name in VARIABLES:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


class _Unwired(TargetManager):
    """A subclass of the target's class: another target's manager that says nothing itself."""


def _facts(kv_cache_config=None, compression=None, modeling_v2_target=True):
    return LevelMixFacts(
        kv_cache_config=kv_cache_config or SimpleNamespace(dtype="auto"),
        kv_dtype=DataType.FP8,
        attn_backend="TRTLLM",
        modeling_v2_target=modeling_v2_target,
        compression_config=compression,
    )


# ---- the declaration (no GPU) -------------------------------------------------------------------


def test_the_target_declares_its_reader_in_one_place():
    """`level_mix_modeling_v2_reader = "gather"` in the body of the class the target declares: with it
    a level method that needs a low GPU level runs while a Modeling V2 target is selected; without it
    (the DSA family's class, the family base, a subclass that inherits only) the method is inactive
    with the general reason. Nothing else is in the class."""

    def runs(cls, mode="first_last_n", **facts):
        effective = wiring.effective_level_mix(LevelMixSettings(mode=mode), cls, _facts(**facts))
        return effective.mode, effective.low_format, " ".join(effective.reasons)

    assert TargetManager.__dict__[glm_level_mix.READER_DECLARATION] == "gather"
    own = {name for name in vars(TargetManager) if not name.startswith("_")}
    assert own == {glm_level_mix.READER_DECLARATION}
    base = glm_level_mix.GlmMoeDsaLevelMixCacheManager
    assert {name for name in vars(base) if not name.startswith("_")} == {"attach_level_mix_reader"}
    assert issubclass(TargetManager, base) and issubclass(base, DSACacheManagerV2)

    assert runs(TargetManager) == ("first_last_n", "fp8rope", "")
    assert runs(TargetManager, modeling_v2_target=False) == ("first_last_n", "fp8rope", "")
    # Its formats are the DSA family's (the list is that family's to change): the records first, read
    # through the default connection; the connections the manager's reader offers are narrowed at attach.
    formats = TargetManager.level_mix_low_formats(_facts())
    assert formats == DSACacheManagerV2.level_mix_low_formats(_facts())
    assert formats[0].name == "fp8rope" and "convert" in formats[0].readers
    for cls in (DSACacheManagerV2, base, _Unwired):
        assert glm_level_mix.READER_DECLARATION not in vars(cls)
        mode, low_format, why = runs(cls)
        assert (mode, low_format) == ("offload", None), cls.__name__
        assert "a Modeling V2 target was selected" in why
        # A mode without a low GPU level is not narrowed: the family's pages below the GPU.
        assert runs(cls, "cold_page")[:2] == ("cold_page", "fp8rope")
        # The same classes without a Modeling V2 target: the DSA family's own answer.
        assert runs(cls, modeling_v2_target=False) == ("first_last_n", "fp8rope", "")
    # Which class the level path builds: the one a model CLASS names, when the resolved class is a
    # superclass of it; else the resolved class (a model class that names none; the V1 manager).
    names = type("Names", (), {"level_mix_kv_cache_manager_cls": TargetManager})()
    assert wiring.level_path_manager_cls(names, DSACacheManagerV2) is TargetManager
    assert wiring.level_path_manager_cls(names, TargetManager) is TargetManager
    assert wiring.level_path_manager_cls(names, DSACacheManager) is DSACacheManager
    assert wiring.level_path_manager_cls(names, _Unwired) is _Unwired
    instance_only = SimpleNamespace(level_mix_kv_cache_manager_cls=TargetManager)
    for model in (SimpleNamespace(), instance_only):
        assert wiring.level_path_manager_cls(model, DSACacheManagerV2) is DSACacheManagerV2


def test_the_targets_routes_are_gated_in_its_source():
    """The forward of `modeling.py` runs sm_103 kernels and cannot run here; its source is read as
    text: the model class names the manager class of the level path (and declares nothing to the
    engine, as on main), and every route that forms pool rows from the block table is behind the
    two-level state (the selection goes to `_level_mix_rows` instead)."""
    source = (Path(target_cache_manager.__file__).parent / "modeling.py").read_text()
    assert "\n    level_mix_kv_cache_manager_cls = Glm52Sm103Tep4CacheManager\n" in source
    assert "runtime_hooks" not in source and "RuntimeHooks" not in source
    assert source.count("_level_mix.level_mix_state(md)") >= 7
    # The dense-causal context attention (and its non-absorbed form) declines.
    assert '"level_mix"\n            if _level_mix.level_mix_state(md) is not None' in source
    # Both targets' slots_of return the request-local selection first.
    assert source.count("if level_mix is not None:\n                    # The request-local selection") == 2
    # The MTP layer's selected-rows plan is not taken.
    assert "if level_mix is None and ctx_rope is not None and core._rows_sel is not None:" in source
    # The decode and the prefill kernel read the pool the gather returns.
    assert "pool, slots = self._level_mix_rows(slots, True)" in source
    assert "kv_rows, slots = core._level_mix_rows(slots, False)" in source
    # The two indexer hooks.
    assert "_level_mix.decode_logits(" in source and "_level_mix.context_keys(" in source


# ---- the class the engine builds for the target's model ------------------------------------------


def _target_model():
    """An instance of the target's REAL model class without its constructor (which loads weights and
    builds the sm_103 kernels): the creator reads the model's class, its `model_config`, its modules."""
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4 import (
        modeling as target_modeling,
    )

    ModelingV2Glm52Nvfp4Sm103Tep4 = target_modeling.ModelingV2Glm52Nvfp4Sm103Tep4

    model = object.__new__(ModelingV2Glm52Nvfp4Sm103Tep4)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"], num_hidden_layers=LAYERS
        ),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_head_dim=KEY_BYTES, index_topk=TOPK
        ),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        is_generation=True,
        modeling_v2_target=ModelingV2Glm52Nvfp4Sm103Tep4,
    )
    return model


def _creator(kv_cache_config, compression=None):
    """`KvCacheCreator` as its constructor leaves it for the target's model: main's own resolution of
    the manager class (nothing of it is patched) and the level-mix start-up still to run. The
    constructor itself needs a whole engine; what is set here is what the resolution, the start-up
    and `_create_kv_cache_manager` (up to its call of main's factory) read."""
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=kv_cache_config,
        kv_cache_compression_config=compression,
    )
    model = _target_model()
    engine = SimpleNamespace(
        model=model,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        spec_config=None,
        attn_runtime_features=SimpleNamespace(chunked_prefill=False),
    )
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = args
    creator._model_engine = engine
    creator._mapping = engine.mapping
    creator._kv_cache_config = args.kv_cache_config
    creator._sparse_attention_config = model.model_config.sparse_attention_config
    creator._speculative_config = None
    creator._draft_config = None
    creator._cache_transceiver_config = None
    creator._is_disagg = False
    creator._max_beam_width = 1
    creator._tokens_per_block = BLOCK
    creator._max_seq_len = 1024
    creator._max_batch_size = 2
    creator._max_num_tokens = 8192
    creator._kv_connector_manager = None
    creator._execution_stream = None
    creator._disable_overlap_scheduler = True
    creator._skip_est = True
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    # The constructor's statements about the levels and the manager class, in its order.
    creator._old_config_route = creator._old_configuration_route(args, engine)
    creator._level_method_declarations = None
    creator._level_mix_start_up_due = True
    level_mix_switch.apply_level_mix_config(None, reset=True)
    creator._kv_cache_manager_cls = creator._get_model_kv_cache_manager_cls()
    creator._is_kv_cache_manager_v2 = issubclass(creator._kv_cache_manager_cls, KVCacheManagerV2)
    creator._level_mix_effective = None
    return creator


def _built_class(creator, monkeypatch):
    """The class `KvCacheCreator._create_kv_cache_manager` hands main's factory."""
    handed = []
    monkeypatch.setattr(
        util_mod, "_create_kv_cache_manager", lambda **options: handed.append(options)
    )
    creator._create_kv_cache_manager()
    assert len(handed) == 1
    return handed[0]["kv_cache_manager_cls"]


@pytest.fixture
def info(monkeypatch):
    """The engine's once-only info lines."""
    lines = []
    monkeypatch.setattr(util_mod.logger, "info_once", lambda msg, key: lines.append(msg))
    return lines


@pytest.mark.parametrize("use_v2", [True, False], ids=["v2", "v1"])
def test_nothing_configured_the_engine_builds_the_class_main_resolves(use_v2, info, monkeypatch):
    """Main's model class of this target declares nothing to the engine. So with nothing configured
    the class built for its KV cache is the class main resolves: `DSACacheManagerV2` itself (not a
    subclass, and no "model-declared" line) or, for `use_kv_cache_manager_v2=False`, the V1
    `DSACacheManager` (a class declared through the runtime hooks made the engine refuse that
    deployment at start-up: "... is not a subclass of DSACacheManager")."""
    resolved = DSACacheManagerV2 if use_v2 else DSACacheManager
    creator = _creator(KvCacheConfig(max_tokens=16384, use_kv_cache_manager_v2=use_v2))
    model = creator._model_engine.model
    assert runtime_hooks_of(model) is DEFAULT_RUNTIME_HOOKS
    # Main's function with either class main resolves for the DSA family.
    assert model_declared_kv_cache_manager_cls(model, DSACacheManager) is DSACacheManager
    assert model_declared_kv_cache_manager_cls(model, DSACacheManagerV2) is DSACacheManagerV2
    assert creator._kv_cache_manager_cls is resolved
    creator._declare_level_mix_once()
    assert not level_mix_switch.level_mix_enabled() and creator._level_mix_effective is None
    assert creator._kv_cache_manager_cls is resolved and creator._level_path_manager_cls is None
    assert _built_class(creator, monkeypatch) is resolved
    assert not [line for line in info if "model-declared" in line]


@needs_gpu
def test_a_level_method_builds_the_targets_class(info, monkeypatch):
    """With a level method on a V2 deployment the creator's level path takes, in its one place, the
    class the target's model class names: the mode is decided for that class (so without the reason
    "a Modeling V2 target was selected"), and it is the class handed to main's factory. Main's
    model-declared seam is not used. When the level path is not taken after all, the class is main's."""
    kv_cache_config = KvCacheConfig(
        max_tokens=16384, enable_block_reuse=True, host_cache_size=0, level_mix=SHARES
    )
    creator = _creator(kv_cache_config, METHOD)
    assert creator._kv_cache_manager_cls is DSACacheManagerV2  # the constructor: main's resolution
    creator._declare_level_mix_once()
    effective = creator._level_mix_effective
    assert (effective.mode, effective.low_format) == ("first_last_n", "fp8rope")
    assert not effective.reasons
    assert creator._kv_cache_manager_cls is TargetManager
    assert creator._level_path_manager_cls is TargetManager
    assert _built_class(creator, monkeypatch) is TargetManager
    assert not [line for line in info if "model-declared" in line]

    # No cache levels after all (what an old configuration of main that keeps main's own code
    # answers): the class is main's, and main's is built.
    again = _creator(kv_cache_config, METHOD)
    monkeypatch.setattr(again, "_export_effective_for", lambda facts: None)
    again._declare_level_mix_once()
    assert again._level_mix_effective is None
    assert again._kv_cache_manager_cls is DSACacheManagerV2
    assert again._level_path_manager_cls is None
    assert _built_class(again, monkeypatch) is DSACacheManagerV2


# ---- real managers ------------------------------------------------------------------------------


def _engine():
    """What main's factory reads of the model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(pretrained_config=None, quant_config=None)
        ),
    )


def _build(
    cls=TargetManager, compression=METHOD, level_mix=SHARES, modeling_v2_target=True, **options
):
    """The manager as the executor builds it for `kv_cache_compression_config=<a level method>` on a
    deployment that selected a Modeling V2 target (`KvCacheCreator`): the method object of main's
    factory, the level layout derived from its class and the user's shares and exported, the mode this
    manager class runs decided from the deployment facts, the family's codec provider on the method
    object, the manager built with it, and main's bind of the method to the manager. Returns the manager and
    the method object (None with nothing configured)."""
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            max_tokens=16384, enable_block_reuse=True, host_cache_size=0, level_mix=level_mix
        ),
        kv_cache_compression_config=compression,
    )
    kv_cache_config = args.kv_cache_config
    config = args.kv_cache_compression_config
    declared = None
    if config is not None:
        declared = create_kv_cache_compression_manager(
            config, model_engine=_engine(), kv_cache_config=kv_cache_config
        )
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=declared)
    method = None
    if level_mix_switch.level_mix_enabled():
        facts = _facts(kv_cache_config, config, modeling_v2_target)
        effective = wiring.export_effective_level_mix(kv_cache_config, cls, facts, method=declared)
    if config is not None:
        method = create_kv_cache_compression_manager(
            config, model_engine=_engine(), kv_cache_config=kv_cache_config
        )
        if level_mix_switch.level_mix_enabled():
            method.codec_provider = cls.create_level_mix_codec_provider(
                effective.low_format, _engine(), kv_cache_config
            )
    manager = cls(**helpers._options(kv_cache_config=kv_cache_config, cold_page_codec_provider=method,
                                     **options))  # fmt: skip
    if method is not None and manager._level_mix_mover is not None:
        method.bind_kv_cache_managers(manager)  # create_py_executor_resources
    return manager, method


def _metadata(manager, request, new_tokens, cached, contexts):
    """A real DSA attention metadata of one step of `request`, prepared (the engine's flags of an
    MLA model with block reuse: a context step may have a cached prefix)."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=KEY_BYTES, index_topk=TOPK)
    metadata = DSAtrtllmAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=max(new_tokens, 2),
        kv_cache_manager=manager,
        sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
        runtime_features=AttentionRuntimeFeatures(cache_reuse=True),
        enable_context_mla_with_cached_kv=True,
        seq_lens=torch.tensor([new_tokens], dtype=torch.int),
        num_contexts=contexts,
        request_ids=[int(request.py_request_id)],
        prompt_lens=[request.prompt_len],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
    )
    metadata.prepare()
    return metadata


def _selection(generator, windows):
    """`[rows, TOPK]` int32: row `r` selects distinct positions below `windows[r]`, a valid prefix
    followed by -1 (what the indexer's top-k writes)."""
    topk = torch.full((len(windows), TOPK), -1, dtype=torch.int32)
    for row, window in enumerate(windows):
        count = min(TOPK - 16, window)
        topk[row, :count] = torch.randperm(window, generator=generator)[:count].to(torch.int32)
    return topk.cuda()


def _expected_latent(pages, request_id, table1, layer, blocks):
    """The latent rows of the request's first `blocks` blocks as attention must read them: the bytes
    written for a block in level 0, the decode of its stored record for a block in the low level."""
    rows = []
    for block in range(blocks):
        latent = pages.written[request_id, block][layer][0]
        if table1[0, block] >= 0:
            latent = codec.decode_records(codec.encode_records(latent, pages.tables), pages.tables)
        rows.append(latent)
    return torch.cat(rows)


def _check_rows(pool, rows, positions, expected):
    """What the target's sparse MLA kernels are given for a selection, against the expected bytes.
    Returns the number of selected rows."""
    selected = positions >= 0
    # The kernels' operand contracts (`cute_dsl_sparse_mla_decode`, `cute_dsl_sparse_mla_prefill`).
    assert pool.is_contiguous() and pool.dtype == torch.float8_e4m3fn
    assert pool.data_ptr() % 16 == 0 and pool.numel() % LATENT == 0
    assert rows.dtype == torch.int32 and rows.is_contiguous() and rows.shape == positions.shape
    assert rows.data_ptr() % 16 == 0
    pool_rows = pool.numel() // LATENT
    # The kernels read each row's valid prefix positionally: a row index there, -1 after it.
    assert bool((rows[selected] >= 0).all()) and bool((rows[selected] < pool_rows).all())
    assert bool((rows[~selected] == -1).all())
    read = pool.view(torch.uint8).reshape(-1, LATENT)[rows.long().clamp(min=0)]
    wanted = expected[positions.long().clamp(min=0)]
    assert torch.equal(read[selected], wanted[selected])
    return int(selected.sum())


def _key_checksums(view, table, kv_len, columns):
    """`[sequences, columns]` fp32: per KV position a checksum of the key bytes and the scale bytes a
    paged scorer would read through `view` (`[pages, tokens, 1, 132]`) and `table` (`[sequences,
    blocks]`); positions at or past `kv_len` are 0."""
    out = torch.zeros((table.shape[0], columns), dtype=torch.float32, device=view.device)
    for row in range(table.shape[0]):
        for block in range(-(-kv_len // BLOCK)):
            page = view[int(table[row, block])].reshape(-1).to(torch.float32)
            keys = page[: BLOCK * KEY_BYTES].view(BLOCK, KEY_BYTES).sum(1)
            scales = page[BLOCK * KEY_BYTES :].view(BLOCK, INDEX_BYTES - KEY_BYTES).sum(1)
            out[row, block * BLOCK : (block + 1) * BLOCK] = keys + 1000.0 * scales
    out[:, kv_len:] = 0
    return out


def _expected_checksums(pages, request_id, layer, kv_len, columns):
    out = torch.zeros(columns, dtype=torch.float32, device="cuda")
    for block in range(-(-kv_len // BLOCK)):
        page = pages.written[request_id, block][layer][1].reshape(-1).to(torch.float32)
        keys = page[: BLOCK * KEY_BYTES].view(BLOCK, KEY_BYTES).sum(1)
        scales = page[BLOCK * KEY_BYTES :].view(BLOCK, INDEX_BYTES - KEY_BYTES).sum(1)
        out[block * BLOCK : (block + 1) * BLOCK] = keys + 1000.0 * scales
    out[kv_len:] = 0
    return out


class _World:
    """The target's real manager class with a level method by configuration and one request whose
    middle blocks the method moved to the low GPU level; the request is at its first generation step."""

    PROMPT_BLOCKS = 12

    def __init__(self, seed=1, **build):
        self.generator = torch.Generator().manual_seed(seed)
        self.manager, self.method = _build(**build)
        self.reader = get_level_mix_reader(self.manager)
        self.pages = helpers._Pages(self.manager, 20261400 + seed)
        self.prompt = list(range(1000, 1000 + self.PROMPT_BLOCKS * BLOCK))
        self.first = helpers._request(1, self.prompt)
        self.prefill(self.first, 1)
        self.finish_context_step(self.first)
        helpers._start_generation(self.first)
        assert self.manager.try_allocate_generation(self.first)
        self.pages.write_new_blocks(1)
        torch.cuda.synchronize()

    def prefill(self, request, request_id, share_from=None):
        """One executor pass of a one-chunk prefill up to its forward: the scheduler's allocation, the
        method's step begin, then the bytes the forward writes into the new level-0 pages."""
        helpers._prefill_chunk(self.manager, request, request.prompt_len)
        self.batch = helpers._context_batch([request])
        self.method.prepare_resources(self.batch)  # resource_manager.prepare_resources
        self.pages.write_new_blocks(request_id, share_from=share_from)

    def finish_context_step(self, request):
        """The end of that pass: the manager commits, then the method's step end moves the blocks."""
        request.move_to_next_context_chunk()
        self.manager.update_context_resources(self.batch)
        self.method.update_resources(self.batch)  # resource_manager.update_resources
        torch.cuda.synchronize()

    def close(self):
        # The manager's shutdown closes its level-mix runtime only while the process switch is on.
        self.manager.shutdown()


@pytest.fixture
def world():
    state = _World()
    yield state
    state.close()


@needs_gpu
def test_the_manager_is_built_with_a_low_gpu_level_and_the_gather_reader(world):
    manager, reader = world.manager, world.reader
    assert type(manager) is TargetManager and manager.impl.read_in_place_level == 1
    rules = manager._level_mix_rules
    assert (rules["manager"], rules["mode"], rules["low_format"]) == (
        "Glm52Sm103Tep4CacheManager", "first_last_n", "fp8rope",
    )  # fmt: skip
    assert rules["levels"] == ["gpu.hi", "gpu.lo"] and rules["reasons"] == []
    assert type(reader) is level_mix_read.LevelMixRead and reader is manager.level_mix_reader
    assert reader.kind == "gather" == TargetManager.level_mix_modeling_v2_reader
    # The target's kernels take one pool tensor: the default connection alone.
    assert reader.connections == frozenset({"convert"})
    assert (reader.requested_read_mode, reader.read_mode) == ("convert", "convert")
    assert not reader.pool_scratch_wanted and not reader.pool_scratch_fits(1)
    # The method moved the blocks outside the first N / last N of the prompt.
    _, table1 = world.pages.check([1], world.PROMPT_BLOCKS)
    in_low = [block for block in range(world.PROMPT_BLOCKS) if table1[0, block] >= 0]
    assert in_low == list(range(FIRST_N // BLOCK, world.PROMPT_BLOCKS - LAST_N // BLOCK))
    state = manager._level_mix_mover.state()
    assert state["pages_moved"] == len(in_low) and state["read_kind"] == "gather"


@needs_gpu
def test_generation_rows_are_read_from_the_level_of_their_block(world):
    """One generation step: for every layer the rows the decode kernel is given, byte for byte."""
    manager, pages = world.manager, world.pages
    cached = world.first.max_beam_num_tokens - 1
    metadata = _metadata(manager, world.first, 1, cached, 0)
    state = glm_level_mix.level_mix_state(metadata)
    assert state is not None and state.reader is world.reader and state.mode == "convert"
    blocks = int(manager.kv_cache_map[1].num_blocks)
    _, table1 = pages.check([1], blocks)
    total = [0, 0]
    for layer in range(LAYERS):
        positions = _selection(world.generator, [cached])
        pool, rows = glm_level_mix.selected_rows(state, metadata, layer, positions, True)
        torch.cuda.synchronize()
        assert pool is metadata.nvfp4_mla_fp8_scratch
        expected = _expected_latent(pages, 1, table1, layer, blocks)
        count = _check_rows(pool, rows, positions, expected)
        in_low = torch.from_numpy(table1[0] >= 0).cuda()[positions.long().clamp(min=0) // BLOCK]
        in_low = in_low & (positions >= 0)
        total[1] += int(in_low.sum())
        total[0] += count - int(in_low.sum())
    assert min(total) > 0
    counts = world.reader.read_counts()
    assert (counts["level0_rows"], counts["level1_rows"]) == tuple(total)
    assert world.reader.read_taken() == "convert"
    mover = manager._level_mix_mover.state()
    assert (mover["read_kind"], mover["read_requested"], mover["read_taken"]) == (
        "gather", "convert", "convert",
    )  # fmt: skip
    # Nothing was pulled back to level 0 in order to be read.
    _, after = pages.check([1], blocks)
    assert np.array_equal(after, table1)


@needs_gpu
def test_generation_keys_are_scored_from_the_level_of_their_block(world):
    """The indexer of a generation step: the scorer is called once per level, with that level's key
    view and page table, and every position's score comes from the level its block is in."""
    manager, pages = world.manager, world.pages
    cached = world.first.max_beam_num_tokens - 1
    kv_len = cached + 1
    metadata = _metadata(manager, world.first, 1, cached, 0)
    state = glm_level_mix.level_mix_state(metadata)
    blocks = int(manager.kv_cache_map[1].num_blocks)
    _, table1 = pages.check([1], blocks)
    columns = blocks * BLOCK
    low_pool = world.reader.pool_bytes()
    low_span = (low_pool.data_ptr(), low_pool.data_ptr() + low_pool.numel())
    for layer in range(LAYERS):
        arena = torch.empty((1, columns), dtype=torch.float32, device="cuda")
        calls = []

        def run_logits(view, table, arena=arena, calls=calls):
            calls.append(low_span[0] <= view.data_ptr() < low_span[1])
            assert tuple(view.shape[1:]) == (BLOCK, 1, INDEX_BYTES) and table.shape[0] == 1
            # The scorer's result is a view of a shared buffer: the next call overwrites it.
            arena.copy_(_key_checksums(view, table, kv_len, columns))
            return arena

        key_pool = manager.get_indexer_k_cache_buffers(layer)
        page_table = metadata.indexer_k_cache_block_offsets[0:1]
        logits = glm_level_mix.decode_logits(
            state, metadata, layer, run_logits, key_pool, page_table
        )
        torch.cuda.synchronize()
        # One pass through the low level's view, then one through level 0's; the result is the buffer.
        assert calls == [True, False] and logits is arena
        # The new token's block is written at level 0 by this step's forward; compare the cached part.
        expected = _expected_checksums(pages, 1, layer, cached, columns)
        assert torch.equal(logits[0, :cached], expected[:cached])
        # A scorer that read the low level's blocks through level 0's table would have scored page 0.
        wrong = _key_checksums(key_pool, page_table, kv_len, columns)
        in_low = torch.from_numpy(table1[0] >= 0).cuda().repeat_interleave(BLOCK)[:cached]
        assert not torch.equal(wrong[0, :cached][in_low], expected[:cached][in_low])


@needs_gpu
def test_a_prefill_over_a_reused_prefix_reads_both_levels(world):
    """A second request continues the first one's prompt: its prefill reuses the committed blocks where
    they are (level 0 and the low level). The context rows' selection and the prefill key gather read
    every token from the level its block is in."""
    manager, pages = world.manager, world.pages
    new_blocks = 4
    second = helpers._request(2, world.prompt + list(range(7000, 7000 + new_blocks * BLOCK)))
    world.prefill(second, 2, share_from=1)
    cached, new_tokens = second.context_current_position, second.context_chunk_size
    assert cached > 0 and cached + new_tokens == second.prompt_len
    blocks = second.prompt_len // BLOCK
    _, table1 = pages.check([2], blocks)
    reused_low = [block for block in range(blocks) if table1[0, block] >= 0]
    assert reused_low and max(reused_low) < cached // BLOCK
    metadata = _metadata(manager, second, new_tokens, cached, 1)
    state = glm_level_mix.level_mix_state(metadata)
    assert state is not None and state.ctx_has_level1
    assert not metadata.skip_indexer_for_ctx_reqs
    low_rows = 0
    for layer in range(LAYERS):
        # Row i is the i-th new token: it attends the cached prefix and the new tokens up to itself.
        positions = _selection(world.generator, [cached + i + 1 for i in range(new_tokens)])
        pool, rows = glm_level_mix.selected_rows(state, metadata, layer, positions, False)
        torch.cuda.synchronize()
        assert pool is metadata.nvfp4_mla_context_fp8_scratch
        expected = _expected_latent(pages, 2, table1, layer, blocks)
        _check_rows(pool, rows, positions, expected)
        in_low = torch.from_numpy(table1[0] >= 0).cuda()[positions.long().clamp(min=0) // BLOCK]
        low_rows += int((in_low & (positions >= 0)).sum())

        # The prefill indexer's keys of every KV token of the request, in two chunks.
        key_pool = manager.get_indexer_k_cache_buffers(layer)
        total = cached + new_tokens
        keys, scales = [], []
        for start, count in ((0, 200), (200, total - 200)):
            chunk_keys, chunk_scales = glm_level_mix.context_keys(
                state, metadata, layer, torch.ops.trtllm.indexer_k_cache_gather_op, key_pool,
                start, count, KEY_BYTES,
            )  # fmt: skip
            assert chunk_keys.dtype == torch.float8_e4m3fn and chunk_scales.shape == (count, 1)
            keys.append(chunk_keys.view(torch.uint8))
            scales.append(chunk_scales.view(torch.uint8).reshape(count, 4))
        keys, scales = torch.cat(keys), torch.cat(scales)
        for block in range(blocks):
            page = pages.written[2, block][layer][1].reshape(-1)
            span = slice(block * BLOCK, (block + 1) * BLOCK)
            assert torch.equal(keys[span].reshape(-1), page[: BLOCK * KEY_BYTES]), (layer, block)
            assert torch.equal(scales[span].reshape(-1), page[BLOCK * KEY_BYTES :]), (layer, block)
    assert low_rows > 0
    assert world.reader.read_counts()["context_level1_rows"] > 0
    manager.free_resources(second)


@needs_gpu
def test_a_block_in_no_level_is_refused_before_anything_is_read(world, monkeypatch):
    manager = world.manager
    cached = world.first.max_beam_num_tokens - 1
    real = world.reader.page_tables

    def with_a_hole(request_ids, num_blocks, layer_group_id=None):
        level0, level1 = real(request_ids, num_blocks, layer_group_id)
        level0[0, 0] = -1  # block 0 is in level 0 (the kept head): now it is in no level
        return level0, level1

    monkeypatch.setattr(world.reader, "page_tables", with_a_hole)
    with pytest.raises(RuntimeError, match="Level-mix read: block 0 of request 1"):
        _metadata(manager, world.first, 1, cached, 0)
    monkeypatch.setattr(world.reader, "page_tables", real)
    assert glm_level_mix.level_mix_state(_metadata(manager, world.first, 1, cached, 0)) is not None


@needs_gpu
def test_direct_asked_takes_the_default_connection(monkeypatch):
    """`TRTLLM_KV_LEVEL_MIX_READ=direct`: the reader of the target's class does not offer it (its
    kernels take one pool tensor) and reads through the default connection, byte for byte."""
    monkeypatch.setenv(level_mix_read.LEVEL_MIX_READ_ENV, "direct")
    world = _World(seed=2)
    try:
        reader = world.reader
        assert reader.connections == frozenset({"convert"})
        assert (reader.requested_read_mode, reader.read_mode) == ("direct", "convert")
        assert not reader.pool_scratch_wanted
        cached = world.first.max_beam_num_tokens - 1
        metadata = _metadata(world.manager, world.first, 1, cached, 0)
        state = glm_level_mix.level_mix_state(metadata)
        assert state.mode == "convert" and not state.key_views
        blocks = int(world.manager.kv_cache_map[1].num_blocks)
        _, table1 = world.pages.check([1], blocks)
        positions = _selection(world.generator, [cached])
        pool, rows = glm_level_mix.selected_rows(state, metadata, 0, positions, True)
        torch.cuda.synchronize()
        _check_rows(pool, rows, positions, _expected_latent(world.pages, 1, table1, 0, blocks))
        mover = world.manager._level_mix_mover.state()
        assert (mover["read_kind"], mover["read_requested"], mover["read_taken"]) == (
            "gather", "direct", "convert",
        )  # fmt: skip
    finally:
        world.close()


@needs_gpu
def test_the_lossless_format_is_read_through_the_same_gather():
    """`level_mix: {low_format: raw}` (the DSA family's lossless pages, by name): the low GPU level
    holds the level-0 bytes of a block and the family's reader of it is of kind gather with the
    default connection alone. The target takes the same calls: every row its decode kernel is given
    and every key its scorer is shown, from either level, is the bytes written."""
    world = _World(seed=3, level_mix=dict(SHARES, low_format="raw"))
    try:
        manager, pages, reader = world.manager, world.pages, world.reader
        rules = manager._level_mix_rules
        assert (rules["manager"], rules["mode"], rules["low_format"], rules["reasons"]) == (
            "Glm52Sm103Tep4CacheManager", "first_last_n", "raw", [],
        )  # fmt: skip
        assert isinstance(reader, level_mix_read.LevelMixRead)
        assert reader.kind == "gather" and reader.connections == frozenset({"convert"})
        cached = world.first.max_beam_num_tokens - 1
        metadata = _metadata(manager, world.first, 1, cached, 0)
        state = glm_level_mix.level_mix_state(metadata)
        assert state is not None and state.raw_rows and state.mode == "convert"
        blocks = int(manager.kv_cache_map[1].num_blocks)
        _, table1 = reader.page_tables([1], blocks)
        in_low = [block for block in range(world.PROMPT_BLOCKS) if table1[0, block] >= 0]
        assert in_low == list(range(FIRST_N // BLOCK, world.PROMPT_BLOCKS - LAST_N // BLOCK))
        columns = blocks * BLOCK
        for layer in range(LAYERS):
            positions = _selection(world.generator, [cached])
            pool, rows = glm_level_mix.selected_rows(state, metadata, layer, positions, True)
            torch.cuda.synchronize()
            written = torch.cat([pages.written[1, block][layer][0] for block in range(blocks)])
            _check_rows(pool, rows, positions, written)

            arena = torch.empty((1, columns), dtype=torch.float32, device="cuda")

            def run_logits(view, table, arena=arena):
                arena.copy_(_key_checksums(view, table, cached + 1, columns))
                return arena

            logits = glm_level_mix.decode_logits(
                state, metadata, layer, run_logits,
                manager.get_indexer_k_cache_buffers(layer), metadata.indexer_k_cache_block_offsets[0:1],
            )  # fmt: skip
            torch.cuda.synchronize()
            expected = _expected_checksums(pages, 1, layer, cached, columns)
            assert torch.equal(logits[0, :cached], expected[:cached])
        counts = reader.read_counts()
        assert counts["level0_rows"] > 0 and counts["level1_rows"] > 0
        _, after = reader.page_tables([1], blocks)
        assert np.array_equal(after, table1)
    finally:
        world.close()


@needs_gpu
def test_an_unwired_class_is_built_with_its_method_inactive():
    """A Modeling V2 target whose manager class has not declared a reader: built, never refused, with
    one GPU level and no reader; its metadata has no two-level state."""
    manager, _ = _build(cls=_Unwired)
    try:
        rules = manager._level_mix_rules
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == (
            "first_last_n", "offload", None,
        )  # fmt: skip
        assert any("a Modeling V2 target was selected" in reason for reason in rules["reasons"])
        assert manager.impl.read_in_place_level is None and get_level_mix_reader(manager) is None
        assert not hasattr(manager, "level_mix_reader")
        request = helpers._request(1, list(range(1000, 1000 + 4 * BLOCK)))
        helpers._prefill_chunk(manager, request, request.prompt_len)
        metadata = _metadata(manager, request, request.prompt_len, 0, 1)
        assert glm_level_mix.level_mix_state(metadata) is None
    finally:
        manager.shutdown()


@needs_gpu
def test_nothing_configured_has_no_reader():
    """The target's class with nothing configured is the DSA family's manager: one GPU level, no level
    table, no reader object, no two-level state on a metadata."""
    manager, method = _build(compression=None, level_mix=None)
    try:
        assert method is None
        assert type(manager) is TargetManager
        assert manager._level_mix is None and manager._level_mix_mover is None
        assert not manager.impl.has_level_table and manager.impl.read_in_place_level is None
        assert not hasattr(manager, "level_mix_reader") and get_level_mix_reader(manager) is None
        request = helpers._request(1, list(range(1000, 1000 + 4 * BLOCK)))
        helpers._prefill_chunk(manager, request, request.prompt_len)
        metadata = _metadata(manager, request, request.prompt_len, 0, 1)
        assert getattr(metadata, "level_mix", None) is None
        assert glm_level_mix.level_mix_state(metadata) is None
    finally:
        manager.shutdown()
