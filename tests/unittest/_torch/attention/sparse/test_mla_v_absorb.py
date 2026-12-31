# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell MLA decode projections, scheduler inputs and paged cache writes."""

import builtins
import math
import weakref
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm import _utils
from tensorrt_llm._torch.attention import mla as mla_module
from tensorrt_llm._torch.attention import mla_rope_hadamard
from tensorrt_llm._torch.attention.backends.sparse.dsa import DSATrtllmAttention, kernels
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.attention.backends.sparse.dsa.module import (
    DSAHooks,
    forward_dsa_proj,
    forward_sparse_attn,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSABackendForwardArgs
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.attention.kernels.blackwell.mla import rope_quant_append
from tensorrt_llm._torch.attention.kernels.blackwell.mla.rope_quant_append import (
    DecodeOptions,
    RopeInputs,
    RopeQuantAppendRunner,
    bmm_fp8_q,
    is_uniform_decode,
    resolve_rope_inputs,
)
from tensorrt_llm._torch.attention.kernels.blackwell.mla.v_absorb import (
    DeferredSplit,
    VAbsorbRunner,
)
from tensorrt_llm._torch.attention.mla import MLA

_FP8 = torch.float8_e4m3fn
_ENABLE = "TRTLLM_ENABLE_BLACKWELL_MLA_DECODE_OPT"
_DISABLE_BMM = "TRTLLM_DISABLE_FUSED_Q_FP8_QUANT"
_HADAMARD = "TRTLLM_MLA_ROPE_HADAMARD"


@pytest.fixture(autouse=True)
def _clear_options(monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in (_DISABLE_BMM, _HADAMARD, "TRTLLM_ENABLE_PDL"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv(_ENABLE, "1")
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.setenv("TRTLLM_DSA_INDEXER_BF16", "0")
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.delenv("FORCE_ATTENTION_KERNEL_DETERMINISTIC", raising=False)


@pytest.fixture
def blackwell() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires SM100 or SM103")
    if divmod(_utils.get_sm_version(), 10) != torch.cuda.get_device_capability():
        pytest.skip("The compiler target differs from the worker architecture")
    return torch.device("cuda", torch.cuda.current_device())


def _layer(mqa: object, heads: int = 64) -> MLA:
    """Exercise MLA methods with isolated absorption weights and no checkpoint."""
    mla = MLA.__new__(MLA)
    torch.nn.Module.__init__(mla)
    vars(mla).update(
        layer_idx=0,
        num_hidden_layers=1,
        mqa=mqa,
        mapping=SimpleNamespace(cp_size=1),
        num_heads_tp=heads,
        num_heads_tp_cp=heads,
        kv_cache_dtype="fp8",
        kv_lora_rank=512,
        qk_head_dim=192,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        _helix_v_up_before_exchange=False,
        apply_rotary_emb=False,
        aux_stream=None,
        ln_events=(None, None),
        sparse_params=getattr(mqa, "sparse_params", None),
        quant_config=None,
        out_scale=None,
        _locality_domain_k_b_proj_trans_shards=None,
        _locality_domain_v_b_proj_shards=None,
    )
    return mla


@pytest.fixture
def cpu_case(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MLA, SimpleNamespace, torch.Tensor, torch.Tensor]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(mla_rope_hadamard, "mla_rope_hadamard_enabled", lambda: False)
    monkeypatch.setattr(_utils, "get_sm_version", lambda: 103)
    monkeypatch.setattr(mla_module, "get_sm_version", lambda: 103)
    # Exercise the device layout checks with CPU storage.
    monkeypatch.setattr(rope_quant_append, "_is_cuda_tensor", lambda x: isinstance(x, torch.Tensor))
    monkeypatch.setattr(mla_module, "_is_cute_dsl_fp8_bmm_available", lambda sm: True)
    idx = Indexer.__new__(Indexer)
    torch.nn.Module.__init__(idx)
    idx.layer_idx, idx.use_fp4, idx.compress_ratio = 0, False, 1
    mqa = DSATrtllmAttention.__new__(DSATrtllmAttention)
    vars(mqa).update(
        indexer=idx,
        has_fp8_kv_cache=True,
        has_fp4_kv_cache=False,
        is_mla_enable=True,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sparse_params=SimpleNamespace(enable_kv_cache_offload=False),
        kv_scale_orig_quant=torch.ones(1),
        rope_append=True,
        rope_params=SimpleNamespace(duplicate_data=True),
        q_scaling=1.0,
        rotary_cos_sin=torch.empty(128, 128),
        _ensure_rope_table_size=lambda _: None,
        get_local_layer_idx=lambda _: 0,
    )
    mla = _layer(mqa)
    cache = torch.empty(8, 64, 1, 132, dtype=torch.uint8)
    md = SimpleNamespace(
        num_contexts=0,
        num_tokens=8,
        num_seqs=8,
        num_generations=8,
        beam_width=1,
        max_seq_len=128,
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=64,
            get_indexer_k_cache_buffers=lambda _: cache,
            get_primary_pool_page_index_params=lambda _: (1, 0),
        ),
        slot_mapping_fp8=torch.arange(257),
        slot_mapping_scale=torch.arange(257),
        kv_lens_cuda_runtime=torch.ones(257, dtype=torch.int32),
        _ensure_pool_view_cached=lambda _: None,
        _cached_pool_view=torch.empty(257 * 64, 576, dtype=torch.uint8),
        _cached_block_table_gen=torch.arange(8, dtype=torch.int32)[:, None],
    )
    q = torch.empty(8, 64, 192, dtype=torch.bfloat16)
    return mla, md, q, q.new_empty(8, 576)


@pytest.mark.cpu_only
def test_lazy_decode_imports(monkeypatch: pytest.MonkeyPatch, cpu_case: tuple) -> None:
    mla, *_ = cpu_case
    original = builtins.__import__

    def guarded_import(name: str, globals=None, locals=None, fromlist=(), level=0):
        blocked = {"rope_quant_append", "v_absorb", "cutlass"}
        if blocked.intersection(name.split(".")) or blocked.intersection(fromlist or ()):
            pytest.fail(f"Unexpected decode import: {name}")
        return original(name, globals, locals, fromlist, level)

    for enable, cuda, sm in (
        ("0", True, 103),
        ("1", False, 100),
        ("1", True, 90),
        ("1", True, 107),
    ):
        with monkeypatch.context() as guard:
            guard.setenv(_ENABLE, enable)
            guard.setattr(torch.cuda, "is_available", lambda: cuda)
            guard.setattr(mla_module, "get_sm_version", lambda: sm)
            guard.setattr(builtins, "__import__", guarded_import)
            mla._init_blackwell_decode_opt()
            assert mla._decode_options is None


@pytest.mark.cpu_only
def test_decode_defaults(monkeypatch: pytest.MonkeyPatch, cpu_case: tuple) -> None:
    mla, md, q, latent = cpu_case
    monkeypatch.delenv(_ENABLE)
    mla._init_blackwell_decode_opt()
    assert mla._decode_options is None
    monkeypatch.setenv(_ENABLE, "1")
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    for sm, worker in ((100, 107), (107, 100), (103, 100), (100, 100), (103, 103)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: divmod(worker, 10))
        monkeypatch.setattr(mla_module, "get_sm_version", lambda: sm)
        monkeypatch.setattr(_utils, "get_sm_version", lambda: sm)
        mla._init_blackwell_decode_opt()
        if sm != worker:
            assert mla._decode_options is None
        else:
            assert mla._decode_options[:5] == (VAbsorbRunner, True, True, True, True)
    with monkeypatch.context() as guard:
        guard.setenv("CUTE_DSL_ARCH", "sm_100a")
        mla._init_blackwell_decode_opt()
        assert mla._decode_options is None
    for flag in ("FORCE_DETERMINISTIC", "FORCE_ATTENTION_KERNEL_DETERMINISTIC"):
        with monkeypatch.context() as guard:
            guard.setenv(flag, "1")
            mla._init_blackwell_decode_opt()
            assert mla._decode_options is None
            assert (
                mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs())
                is None
            )
    with monkeypatch.context() as guard:
        guard.setenv("TRTLLM_ENABLE_PDL", "0")
        mla._init_blackwell_decode_opt()
        assert mla._decode_options[:5] == (VAbsorbRunner, True, True, True, False)
    for key in ("rope_params", "q_scaling"):
        with monkeypatch.context() as guard:
            guard.setattr(mla.mqa, key, None)
            mla._init_blackwell_decode_opt()
            assert not mla._decode_options.rope_quant
            if key == "rope_params":
                assert resolve_rope_inputs(mla, md, q, latent) is None
    for obj, key, value in (
        (mla, "layer_idx", 1),
        (mla, "layer_idx", None),
        (mla, "mqa", None),
        (mla.mapping, "cp_size", 2),
        (mla.mqa.sparse_params, "enable_kv_cache_offload", True),
        (torch.cuda, "is_available", lambda: False),
        (mla, "apply_rotary_emb", True),
        (mla, "kv_cache_dtype", "fp8_ds_mla"),
        (mla, "kv_lora_rank", 256),
        (mla.mqa, "has_fp4_kv_cache", True),
        (mla.mqa.indexer, "use_fp4", True),
        (mla.mqa, "kv_scale_orig_quant", torch.tensor([2.0])),
        (mla.mqa, "kv_scale_orig_quant", None),
    ):
        with monkeypatch.context() as guard:
            guard.setattr(obj, key, value)
            mla._init_blackwell_decode_opt()
            assert mla._decode_options is None
    mla._init_blackwell_decode_opt()
    for key, value in (
        ("num_contexts", 1),
        ("num_tokens", 7),
        ("num_generations", 3),
        ("num_generations", None),
        ("num_generations", 0),
        ("kv_cache_manager", None),
        ("beam_width", 2),
        ("in_mtp_draft_loop", True),
        ("has_mixed_precision_high_rows", True),
        ("is_spec_dec_tree", True),
        ("is_spec_dec_dynamic_tree", True),
        ("is_ragged_verify", True),
        ("sparse_offload_state", object()),
    ):
        with monkeypatch.context() as guard:
            guard.setattr(md, key, value, raising=False)
            assert not is_uniform_decode(md, q)
            assert mla._decode_options.for_generation(mla, md, q, latent) == (None, None, None)
            assert (
                mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs())
                is None
            )


@pytest.mark.cpu_only
def test_post_load_weights_refreshes_decode_options(cpu_case: tuple) -> None:
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    mla, *_ = cpu_case
    with MetaInitMode():
        mla.k_b_proj_trans = torch.empty(1)
        assert mla.k_b_proj_trans.is_meta and not mla.mqa.kv_scale_orig_quant.is_meta
        mla._init_blackwell_decode_opt()
        assert mla._decode_options is None
        mla.mqa.kv_scale_orig_quant = torch.empty(1)
        assert mla.mqa.kv_scale_orig_quant.is_meta
        mla._init_blackwell_decode_opt()
        assert mla._decode_options is None

    mla.k_b_proj_trans = torch.empty(1, dtype=torch.bfloat16)
    mla._weights_transformed = True
    mla.num_context_heads = mla.num_heads_tp
    mla.mqa.kv_scale_orig_quant = torch.ones(1)
    mla.post_load_weights()
    assert mla._decode_options.rope_quant
    assert not mla._decode_options.bmm1_scale.is_meta
    backing = weakref.ref(mla._blackwell_decode_scales)
    mla.mqa.q_scaling = 2.0
    mla.post_load_weights()
    assert mla._blackwell_decode_scales is backing()
    assert mla._decode_options.bmm1_scale[0].item() == pytest.approx(0.5 / math.sqrt(192))
    mla.mqa.kv_scale_orig_quant.fill_(2)
    mla.post_load_weights()
    assert mla._decode_options is None


@pytest.mark.cpu_only
def test_decode_writer_binding(monkeypatch: pytest.MonkeyPatch, cpu_case: tuple) -> None:
    mla, md, q, latent = cpu_case
    mqa = mla.mqa
    assert mqa.supports_mla_decode_append()
    mla._init_blackwell_decode_opt()
    options = mla._decode_options
    assert options.bmm_fp8_q and options.rope_quant
    args = DSABackendForwardArgs()
    step = mqa.indexer.prepare_decode_step(mla, md, q, latent, args)
    assert step is not None and step.rope is not None
    args.folded_q = (torch.empty(8, 64, 576, dtype=torch.uint8), step.rope)

    other = DSATrtllmAttention.__new__(DSATrtllmAttention)
    monkeypatch.setattr(mqa, "mla_rope_generation", other.mla_rope_generation)
    assert not mqa.supports_mla_decode_append()
    md.mla_prepare_scheduler_buffers = Mock()
    for sparse_args in (None, args):
        assert options.for_generation(mla, md, q, latent, sparse_args) == (
            None,
            None,
            VAbsorbRunner,
        )
    md.mla_prepare_scheduler_buffers.assert_not_called()
    step = mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs())
    assert step is not None and step.rope is None


@pytest.mark.cpu_only
def test_custom_writer_receives_bf16(monkeypatch: pytest.MonkeyPatch, cpu_case: tuple) -> None:
    mla, md, q, latent = cpu_case
    writer = Mock()

    class CustomWriter(TrtllmAttention):
        def mla_rope_generation(self, *args: object, **kwargs: object) -> None:
            writer(*args, **kwargs)

    custom = CustomWriter.__new__(CustomWriter)
    vars(custom).update(vars(mla.mqa))
    mla.mqa = custom
    assert not custom.supports_mla_decode_append()
    mla._init_blackwell_decode_opt()
    assert mla._decode_options[:4] == (VAbsorbRunner, False, False, True)
    mla.k_b_proj_trans = q.new_empty(1, 1, 1)
    mla.v_b_proj = q.new_empty(1, 1, 1)
    mla._bmm_bf16_out = Mock(side_effect=lambda a, b, bt, out, shards: out.fill_(7))
    mla._attn_forward_gen = Mock(return_value=q.new_empty(8, 64 * 512))
    maybe_run = Mock(return_value=True)
    monkeypatch.setattr(VAbsorbRunner, "maybe_run", maybe_run)
    mla.forward_absorption_generation(
        q, latent[:, :512], latent[:, 512:], md, q.new_empty(8, 64 * 128), latent_cache=latent
    )
    writer.assert_called_once()
    fused_q, q_pe = writer.call_args.args[:2]
    assert fused_q.dtype == torch.bfloat16 and (fused_q[..., :512] == 7).all()
    assert q_pe.data_ptr() == q[..., 128:].data_ptr()
    assert "quant_scale_qkv" not in writer.call_args.kwargs
    maybe_run.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8_kv", [False, True])
def test_post_load_fp8_v_skips_absorb(
    monkeypatch: pytest.MonkeyPatch, cpu_case: tuple, fp8_kv: bool
) -> None:
    mla, md, q, latent = cpu_case
    mla._weights_transformed = True
    mla.num_context_heads = mla.num_heads_tp
    mla.kv_cache_dtype = "fp8" if fp8_kv else "bfloat16"
    mla.mqa.has_fp8_kv_cache = fp8_kv
    mla.k_b_proj_trans = q.new_empty(1, 1, 1)
    mla.v_b_proj = torch.empty(1, dtype=_FP8)
    mla.v_b_proj_dequant = q.new_empty(1)
    mla.use_cute_dsl_blockscaling_bmm = True
    mla.v_b_proj_scale = None
    mla.post_load_weights()
    assert mla._decode_options is None or mla._decode_options.v_absorb is None
    mla.v_b_proj_scale = torch.ones(1)
    mla.post_load_weights()
    if fp8_kv:
        assert mla._decode_options[:4] == (None, True, True, True)
    else:
        assert mla._decode_options is None

    maybe_run = Mock(return_value=False)
    v_bmm = Mock()
    monkeypatch.setattr(VAbsorbRunner, "maybe_run", maybe_run)
    monkeypatch.setattr(mla_module, "fp8_block_scaling_bmm_out", v_bmm)
    monkeypatch.setattr(rope_quant_append, "bmm_fp8_q", Mock(return_value=True))
    writer = Mock()
    monkeypatch.setattr(TrtllmAttention, "mla_rope_generation", writer)
    mla._bmm_bf16_out = Mock()
    mla._attn_forward_gen = Mock(return_value=q.new_empty(8, 64 * 512))
    mla.forward_absorption_generation(
        q, latent[:, :512], latent[:, 512:], md, q.new_empty(8, 64 * 128), latent_cache=latent
    )
    writer.assert_called_once()
    assert ("quant_scale_qkv" in writer.call_args.kwargs) == fp8_kv
    maybe_run.assert_not_called()
    v_bmm.assert_called_once()
    assert v_bmm.call_args.args[1] is mla.v_b_proj
    assert v_bmm.call_args.args[-1] is True
    mla.v_b_proj = mla.v_b_proj_dequant
    mla.post_load_weights()
    assert mla._decode_options is None or mla._decode_options.v_absorb is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "bmm,rope,tokens",
    [(False, False, 8), (True, False, 8), (False, True, 8)]
    + [(True, True, n) for n in (7, 8, 256, 257)],
)
def test_fold_gate(
    monkeypatch: pytest.MonkeyPatch, cpu_case: tuple, bmm: bool, rope: bool, tokens: int
) -> None:
    mla, md, q, latent = cpu_case
    monkeypatch.setenv(_DISABLE_BMM, str(int(not bmm)))
    # A later model changes the environment after the native process latch.
    monkeypatch.setattr(mla_rope_hadamard, "mla_rope_hadamard_enabled", lambda: not rope)
    monkeypatch.setenv(_HADAMARD, str(int(rope)))
    mla._init_blackwell_decode_opt()
    assert mla._decode_options.v_absorb is VAbsorbRunner and mla._decode_options.dsa_prep
    assert mla._decode_options.bmm_fp8_q == bmm
    assert mla._decode_options.rope_quant == rope
    md.num_tokens = md.num_seqs = md.num_generations = tokens
    md._cached_block_table_gen = torch.arange(tokens, dtype=torch.int32)[:, None]
    step = mla.mqa.indexer.prepare_decode_step(
        mla,
        md,
        q.new_empty(tokens, 64, 192),
        latent.new_empty(tokens, 576),
        DSABackendForwardArgs(),
    )
    assert step is not None
    assert (step.rope is not None) == (rope and 8 <= tokens <= 256)


@pytest.mark.cpu_only
def test_alignment_and_fallback(monkeypatch: pytest.MonkeyPatch, cpu_case: tuple) -> None:
    mla, md, q, latent = cpu_case
    mla._init_blackwell_decode_opt()
    assert (
        mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs()) is not None
    )
    assert not is_uniform_decode(SimpleNamespace(), q)
    assert not is_uniform_decode(Mock(), q)
    for manager in (
        SimpleNamespace(),
        SimpleNamespace(tokens_per_block=64),
        Mock(tokens_per_block=64),
    ):
        with monkeypatch.context() as guard:
            guard.setattr(md, "kv_cache_manager", manager)
            assert resolve_rope_inputs(mla, md, q, latent) is None
            assert (
                mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs())
                is None
            )
    with monkeypatch.context() as guard:
        manager = SimpleNamespace(
            tokens_per_block=64,
            kv_cache_pool_pointers=torch.zeros(1, 2, 2, dtype=torch.int64),
            kv_cache_pool_mapping=torch.tensor([[0, 0]]),
        )
        guard.setattr(md, "kv_cache_manager", manager)
        md.kv_cache_block_offsets = torch.zeros(1, 8, 2, 2, dtype=torch.int32)
        assert resolve_rope_inputs(mla, md, q, latent) is None
    for name in ("_cached_pool_view", "_cached_block_table_gen", "kv_lens_cuda_runtime"):
        with monkeypatch.context() as guard:
            guard.delattr(md, name)
            assert resolve_rope_inputs(mla, md, q, latent) is None
    for params in (None, (0, 0), (1, 1)):
        with monkeypatch.context() as guard:
            guard.setattr(
                md.kv_cache_manager, "get_primary_pool_page_index_params", Mock(return_value=params)
            )
            assert resolve_rope_inputs(mla, md, q, latent) is None
    assert resolve_rope_inputs(mla, md, q[..., :-1].contiguous(), latent) is None
    assert not mla.mqa.indexer._decode_prep_applies(q, None)
    with monkeypatch.context() as guard:
        guard.setenv("NVIDIA_TF32_OVERRIDE", "0")
        assert not mla.mqa.indexer._supports_decode_prep()
    for key in ("_deterministic_projection", "use_fp4", "_indexer_bf16"):
        with monkeypatch.context() as guard:
            guard.setattr(mla.mqa.indexer, key, True, raising=False)
            assert (
                mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs())
                is None
            )
    for name in ("slot_mapping_fp8", "slot_mapping_scale"):
        with monkeypatch.context() as guard:
            guard.setattr(md, name, torch.arange(16)[::2])
            assert (
                mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs())
                is None
            )
    storage = torch.empty(2 * 8449, dtype=torch.uint8)
    for stride, offset in ((8449, 0), (8448, 1), (8432, 0)):
        cache = storage.as_strided((2, 64, 1, 132), (stride, 132, 132, 1), offset)
        md.kv_cache_manager.get_indexer_k_cache_buffers = Mock(return_value=cache)
        assert (
            mla.mqa.indexer.prepare_decode_step(mla, md, q, latent, DSABackendForwardArgs()) is None
        )
    bad = latent.new_empty(latent.numel() + 1)[1:].view_as(latent)
    assert resolve_rope_inputs(mla, md, q, bad) is None
    out = torch.empty(8, 64, 576, dtype=torch.uint8)
    assert not bmm_fp8_q(mla, q, out)
    assert not VAbsorbRunner.maybe_run(mla, q, latent)
    mla.k_b_proj_trans = mla.v_b_proj = None
    assert not bmm_fp8_q(mla, q, out)
    assert not VAbsorbRunner.maybe_run(mla, q, latent)
    mla.k_b_proj_trans = torch.empty(64, 512, 128, dtype=_FP8)
    assert not bmm_fp8_q(mla, q, out)
    mla.k_b_proj_trans_dequant = None
    assert not bmm_fp8_q(mla, q, out)
    mla.k_b_proj_trans = q.new_empty(64 * 512 * 128 + 1)[1:].view(64, 512, 128)
    assert not bmm_fp8_q(mla, q, out)
    mla.v_b_proj = mla.k_b_proj_trans.view(64, 128, 512)
    mla.v_b_proj_scale = None
    assert not VAbsorbRunner.maybe_run(mla, q.new_empty(8, 64, 128), q.new_empty(8, 64, 512))


@pytest.mark.cpu_only
def test_scheduler_prefix_fallback(monkeypatch: pytest.MonkeyPatch, cpu_case: tuple) -> None:
    mla, md, q, latent = cpu_case
    mla._init_blackwell_decode_opt()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    prefixes = (torch.arange(9), torch.arange(9) * 2)
    md.mla_prepare_scheduler_buffers = Mock(return_value=prefixes)
    _, rope, _ = mla._decode_options.for_generation(mla, md, q, latent)
    assert rope.cu_seqlens is prefixes
    md.mla_prepare_scheduler_buffers.assert_called_once_with(64)


@pytest.mark.cpu_only
@pytest.mark.parametrize("full_step", [False, True])
def test_piecewise_projection(cpu_case: tuple, full_step: bool) -> None:
    mla, md, q, _ = cpu_case
    idx = Mock(spec=Indexer)
    idx.pre_indexer_proj.return_value = [q] * 5
    mla.mqa.indexer = idx
    mla._decode_options = SimpleNamespace(dsa_prep=True)
    mla.q_lora_rank = 128
    mla.kv_a_proj_with_mqa = lambda _: q.new_empty(8, 128 + 576)
    mla._q_a_layernorm_maybe_fused = lambda x, return_norm_out: (x, x)
    mla.kv_a_layernorm = lambda x: x
    mla.q_b_proj = lambda _: q
    mla.short_seq_mha_threshold = 0
    result = forward_dsa_proj(
        mla, torch.arange(8), q, md, decode_args=DSABackendForwardArgs() if full_step else None
    )
    assert len(result) == 9
    assert idx.prepare_decode_step.call_count == int(full_step)
    assert ("prep_step" in idx.pre_indexer_proj.call_args.kwargs) == full_step


@pytest.mark.cpu_only
def test_vector_alignment() -> None:
    x = _rope_case(torch.device("cpu"), 64, 4, 64)
    out = torch.empty(8, 64, 576, dtype=torch.uint8)
    for pe in (torch.empty(8, 64, 65, dtype=torch.bfloat16)[..., :64], x.q[..., 1:65]):
        with pytest.raises(ValueError, match="16-byte"):
            RopeQuantAppendRunner.run(
                None, pe, x.latent, x.cos_sin, x.kv_lens, x.block_table, out, x.pool, 4, 64, 2, 1
            )
    weight = torch.empty(128 * 512 + 1, dtype=torch.bfloat16)[1:].view(1, 128, 512)
    with pytest.raises(ValueError, match="16-byte"):
        VAbsorbRunner.run(weight.new_empty(1, 1, 128), weight, weight.new_empty(1, 1, 512))


@pytest.mark.parametrize(
    "heads,splits,rows,fp8",
    [
        (heads, splits, rows, fp8)
        for heads, splits, rows in [
            (128, 2, 8),
            (64, 4, 4),
            (48, 6, 3),
            (96, 8, 3),
            (128, 9, 1),
            (64, 12, 2),
        ]
        for fp8 in (False, True)
    ]
    + [(96, 12, 8, False)],
)
def test_v_absorb(blackwell: torch.device, heads: int, splits: int, rows: int, fp8: bool) -> None:
    """Compare projected latents and split reduction, including poisoned empty slots."""
    gen = torch.Generator(device=blackwell).manual_seed(74)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=blackwell, generator=gen)

    w = rand(heads, 128, 512).to(_FP8 if fp8 else torch.bfloat16)
    scale = rand(heads, 1, 4).abs() / 16 if fp8 else None
    ref_w = w.float()
    if scale is not None:
        ref_w = (ref_w * scale.repeat_interleave(128, dim=-1)).bfloat16().float()
    out = torch.empty(rows, heads, 128, device=blackwell, dtype=torch.bfloat16)
    x = rand(rows, heads, 512).bfloat16()
    VAbsorbRunner.run(out, w, x, w_scale=scale)
    ref = torch.einsum("rhk,hvk->rhv", x.float(), ref_w)
    torch.testing.assert_close(out.float(), ref, rtol=0.005, atol=0.001)

    slots = 64 if heads == 64 else 128
    parts = rand(rows, splits, slots, 512).bfloat16()
    lse = rand(rows, splits, slots)
    lse[::2, -1] = -torch.inf
    parts[::2, -1] = torch.nan
    lse[0, :, 0] = -torch.inf
    split = DeferredSplit(parts, lse)
    VAbsorbRunner.run(out, w, split, w_scale=scale)
    if (heads, splits, rows, fp8) in ((96, 12, 8, False), (128, 4, 8, True), (64, 4, 4, False)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            VAbsorbRunner.run(out, w, split, w_scale=scale)
        parts[:, 0].neg_()
        out.fill_(torch.nan)
        graph.replay()
    weights = torch.softmax(lse[:, :, :heads] * 0.6931471805599453, dim=1).nan_to_num()
    merged = (weights[..., None] * parts[:, :, :heads].float().nan_to_num()).sum(1)
    # TF32 GEMMs truncate the merged FP32 latent before projection on some shapes.
    ref = torch.einsum("rhk,hvk->rhv", merged.double(), ref_w.double()).float()
    torch.testing.assert_close(out.float(), ref, rtol=0.005, atol=0.002)
    assert torch.count_nonzero(out[0, 0]) == 0


@pytest.mark.parametrize("rows", [96, 97])
def test_v_absorb_boundary(blackwell: torch.device, rows: int) -> None:
    mla = _layer(SimpleNamespace())
    mla._decode_options = SimpleNamespace(pdl=True)
    x = torch.randn(rows, 64, 512, device=blackwell, dtype=torch.bfloat16)
    mla.v_b_proj = torch.randn(64, 128, 512, device=blackwell, dtype=x.dtype)
    out = x.new_full((rows, 64, 128), torch.nan)
    assert VAbsorbRunner.maybe_run(mla, out, x) == (rows == 96)
    if rows == 96:
        ref = torch.bmm(x.transpose(0, 1), mla.v_b_proj.transpose(1, 2)).transpose(0, 1)
        torch.testing.assert_close(out, ref)
    else:
        assert out.isnan().all()
    for bad in (x[:-1], x.half(), x.transpose(0, 1)):
        assert not VAbsorbRunner.maybe_run(mla, out, bad)


def _rope_case(device: torch.device, heads: int, n: int, page: int) -> RopeInputs:
    """Use nonconsecutive pages, a padded table, and a page crossing in MTP3."""
    gen = torch.Generator(device=device).manual_seed(317)
    q = torch.randn(2 * n, heads, 192, device=device, generator=gen).bfloat16()
    latent = torch.randn(2 * n, 576, device=device, generator=gen).bfloat16()
    angles = torch.randn(2 * page, 32, device=device, generator=gen)
    table = torch.tensor([[2, 0, -1], [3, 1, -1]], device=device, dtype=torch.int32)[:, :2]
    return RopeInputs(
        q,
        latent,
        torch.stack((angles.cos(), angles.sin()), dim=-1).flatten(1).repeat(1, 2),
        table.new_tensor([page + 2, 2 * page - 1]),
        table,
        torch.full((8 * page, 576), 17, dtype=torch.uint8, device=device),
        n,
        page,
        2,
        1,
    )


def _run_rope(
    x: RopeInputs,
    fused: torch.Tensor | None,
    out: torch.Tensor,
    folded: bool = False,
    counter: torch.Tensor | None = None,
) -> None:
    RopeQuantAppendRunner.run(
        fused,
        x.q[..., 128:],
        x.latent,
        x.cos_sin,
        x.kv_lens,
        x.block_table,
        out,
        x.pool,
        x.n,
        x.tokens_per_block,
        x.block_scale,
        x.block_offset,
        rope_done=folded,
        scheduler_counter=counter,
    )


def _rope_reference(x: RopeInputs) -> tuple[torch.Tensor, torch.Tensor]:
    req = torch.arange(x.q.shape[0], device=x.q.device) // x.n
    pos = x.kv_lens[req] - x.n + torch.arange(x.q.shape[0], device=x.q.device) % x.n
    valid = pos >= 0
    pos = pos.clamp_min(0)
    c, s = x.cos_sin[pos, :64].reshape(-1, 1, 32, 2).unbind(-1)

    def rotate(t: torch.Tensor) -> torch.Tensor:
        u, v = t.float().unflatten(-1, (32, 2)).unbind(-1)
        a = torch.addcmul(-(s * v), c, u)
        b = torch.addcmul(c * v, s, u)
        return torch.stack((a, b), dim=-1).flatten(-2).bfloat16()

    page = x.tokens_per_block
    blocks = x.block_table[req, pos // page].long()
    rows = (blocks * x.block_scale + x.block_offset) * page + pos % page
    cache = x.pool.view(torch.uint8).clone()
    kv = torch.cat((x.latent[:, :512], rotate(x.latent[:, None, 512:])[:, 0]), dim=-1)
    append = valid & (blocks >= 0)
    cache[rows[append]] = kv[append].clamp(-448, 448).to(_FP8).view(torch.uint8)
    qr = rotate(x.q[..., 128:]).clamp(-448, 448).to(_FP8).view(torch.uint8)
    qr[~valid] = 0
    return qr, cache


@pytest.mark.parametrize("heads,n,page", [(48, 1, 32), (128, 4, 64)])
def test_rope_quant_append(
    blackwell: torch.device, heads: int, n: int, page: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _rope_case(blackwell, heads, n, page)
    fused = torch.randn(2 * n, heads, 576, dtype=torch.bfloat16, device=blackwell)
    limits = fused.new_tensor([-512, -448, 448, 512])
    fused[..., :4] = limits
    x.latent[:, :4] = limits
    qr, cache = _rope_reference(x)
    expected = torch.cat((fused[..., :512].clamp(-448, 448).to(_FP8).view(torch.uint8), qr), dim=-1)
    counter = torch.empty(1, device=blackwell, dtype=torch.uint32)
    if page == 64:
        # Two one-page requests use different tables with ambiguous unit strides.
        key = (blackwell, heads, page, True, False, True, True)
        RopeQuantAppendRunner.cache.pop(key, None)
        for stride, block in ((1, 0), (1, 2), (2, 1)):
            table = x.block_table.new_tensor([[block] * stride])[:, :1]
            single = x._replace(
                q=x.q[:1],
                latent=x.latent[:1],
                kv_lens=x.kv_lens.new_tensor([1]),
                block_table=table,
                n=1,
                pool=torch.full_like(cache, 17),
            )
            assert table.stride() == (stride, 1)
            qr_single, cache_single = _rope_reference(single)
            out = torch.full_like(expected[:1], 255)
            _run_rope(single, None, out, counter=counter)
            assert torch.equal(single.pool, cache_single)
            assert torch.equal(out[..., 512:], qr_single)
    for invalid in (counter.cpu(), counter.view(torch.int32), counter.view(())):
        with pytest.raises(ValueError, match="uint32"):
            _run_rope(x, None, expected, folded=True, counter=invalid)
    zero = Mock(wraps=counter.zero_)
    monkeypatch.setattr(counter, "zero_", zero)
    for direct, folded in [(False, False), (True, False), (False, True), (True, True)]:
        out = torch.full_like(expected, 255)
        if direct:
            out[..., :512].copy_(expected[..., :512])
        if folded:
            out[..., 512:].copy_(qr)
        x.pool.fill_(17)
        counter.fill_(17)
        zero.reset_mock()
        _run_rope(x, None if direct else fused, out, folded, counter)
        assert counter.item() == 0
        assert zero.call_count == int(direct and folded)
        assert torch.equal(out, expected)
        assert torch.equal(x.pool, torch.full_like(cache, 17) if folded else cache)


def test_padded_rope_graph(blackwell: torch.device) -> None:
    x = _rope_case(blackwell, 64, 4, 64)
    fused = torch.randn(8, 64, 576, dtype=torch.bfloat16, device=blackwell)
    out = torch.empty_like(fused, dtype=torch.uint8)

    counter = torch.empty(1, device=blackwell, dtype=torch.uint32)
    _run_rope(x, fused, out)
    _run_rope(x, fused, out, counter=counter)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_rope(x, fused, out, counter=counter)
    counter.fill_(17)
    x.kv_lens[0] = 1
    x.block_table[1, 1] = -1
    x.pool.fill_(17)
    out.fill_(255)
    qr, cache = _rope_reference(x)
    graph.replay()
    assert counter.item() == 0
    assert torch.equal(out[..., 512:], qr)
    assert torch.equal(out[..., :512], fused[..., :512].to(_FP8).view(torch.uint8))
    assert torch.equal(x.pool, cache)


def _make_indexer(
    blackwell: torch.device,
    heads: int,
    positions: int,
    *,
    neox: bool,
    hidden_size: int = 1024,
) -> Indexer:
    from tensorrt_llm._torch.attention.backends.interface import RopeParams
    from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAParams

    with torch.device(blackwell):
        idx = Indexer(
            quant_config=None,
            pos_embd_params=SimpleNamespace(rope=RopeParams(dim=64, max_positions=positions)),
            mla_params=SimpleNamespace(
                hidden_size=hidden_size, q_lora_rank=128, qk_rope_head_dim=64
            ),
            skip_create_weights_in_init=True,
            sparse_params=DSAParams(
                index_n_heads=heads,
                index_head_dim=128,
                index_topk=2048,
                indexer_rope_interleave=not neox,
            ),
            dtype=torch.bfloat16,
        )
    _init_indexer_weights(idx, blackwell, hidden_size)
    return idx


def _init_indexer_weights(idx: Indexer, blackwell: torch.device, hidden_size: int = 1024) -> None:
    heads = idx.n_heads
    idx.to(blackwell)
    idx.wq_b = torch.nn.Linear(128, heads * 128, bias=False, dtype=torch.bfloat16, device=blackwell)
    gen = torch.Generator(device=blackwell).manual_seed(485)
    with torch.no_grad():
        idx.wq_b.weight.normal_(mean=0, std=0.1, generator=gen)
        idx.k_norm.weight.uniform_(0.5, 1.5, generator=gen)
        idx.k_norm.bias.uniform_(-0.25, 0.25, generator=gen)
    # Exactly representable dot products isolate the FP8, normalization and RoPE contracts
    # from the TF32 split-K accumulation order.
    idx._fused_wk_wp_weight = (
        torch.randint(-8, 9, (128 + heads, hidden_size), device=blackwell, generator=gen).float()
        / 128
    )


@pytest.mark.parametrize("neox,folded", [(True, False), (False, True)])
@torch.inference_mode()
def test_fused_indexer_projection(
    blackwell: torch.device, monkeypatch: pytest.MonkeyPatch, neox: bool, folded: bool
) -> None:
    tokens, heads, page = 8, 32, 64
    hidden_size = 7168 if folded else 1024
    idx = _make_indexer(blackwell, heads, 128, neox=neox, hidden_size=hidden_size)
    # The first column is exact in TF32 and differs from its BF16 rounding.
    idx._fused_wk_wp_weight[:, 0] = 513 / 8192
    gen = torch.Generator(device=blackwell).manual_seed(485)
    hidden = torch.randint(-8, 9, (tokens, hidden_size), device=blackwell, generator=gen).bfloat16()
    qr = torch.randn(tokens, 128, generator=gen, device=blackwell).bfloat16()
    pos = torch.arange(19, 19 + tokens, device=blackwell, dtype=torch.long)
    rope = _rope_case(blackwell, 64, 4, page)
    qr_ref, pool_ref = _rope_reference(rope)
    cache = torch.full((2, page + 4, 1, 132), 17, dtype=torch.uint8, device=blackwell)
    manager = SimpleNamespace(
        tokens_per_block=page,
        get_indexer_k_cache_buffers=lambda _: cache[:, :page],
        get_primary_pool_page_index_params=lambda _: (2, 1),
    )
    slot = torch.arange(tokens, device=blackwell)
    base = (slot % 2) * (page * 132)
    md = SimpleNamespace(
        num_contexts=0,
        beam_width=1,
        num_generations=2,
        num_tokens=tokens,
        num_seqs=2,
        kv_cache_manager=manager,
        slot_mapping_fp8=base + 128 * slot,
        slot_mapping_scale=base + page * 128 + 4 * slot,
        max_seq_len=128,
        _cached_pool_view=rope.pool,
        _cached_block_table_gen=rope.block_table,
        _ensure_pool_view_cached=lambda _: None,
        kv_lens_cuda_runtime=rope.kv_lens,
    )
    mqa = SimpleNamespace(
        indexer=idx,
        has_fp8_kv_cache=True,
        supports_mla_rope_mixing=lambda: True,
        supports_mla_decode_append=lambda: True,
        rotary_cos_sin=rope.cos_sin,
        _ensure_rope_table_size=lambda _: None,
        get_local_layer_idx=lambda _: 0,
    )
    mqa.rope_append = True
    mqa.rope_params = SimpleNamespace(duplicate_data=True)
    mqa.kv_scale_orig_quant = torch.ones(1, device=blackwell)
    mqa.q_scaling = 1.0
    mla = _layer(mqa)
    mla._init_blackwell_decode_opt()
    mla._decode_options = mla._decode_options._replace(rope_quant=folded)
    args = DSABackendForwardArgs()
    step = idx.prepare_decode_step(mla, md, rope.q, rope.latent, args)
    assert step is not None and (step.rope is not None) == folded
    assert idx._decode_prep_applies(hidden, pos)
    ref = idx.pre_indexer_proj(qr, hidden, pos)
    got = idx.pre_indexer_proj(qr, hidden, pos, prep_step=step)
    for actual, expected in zip(got, ref, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert args.key_cached
    if folded:
        assert torch.equal(args.folded_q[0][..., 512:], qr_ref)
        assert torch.equal(rope.pool, pool_ref)
    else:
        assert args.folded_q is None

    def expected_cache(k: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        expected = torch.full_like(cache, 17)
        flat = expected.view(2, -1)
        for i in range(tokens):
            flat[i % 2, i * 128 : (i + 1) * 128] = k[i].flatten().view(torch.uint8)
            off = page * 128 + 4 * i
            flat[i % 2, off : off + 4] = scale[i].reshape(-1).view(torch.uint8)
        return expected

    # Different payloads distinguish a fused append from an accidental redundant scatter.
    initial = expected_cache(ref[1], ref[2])
    assert torch.equal(cache, initial)
    sentinel = torch.full_like(ref[1].view(torch.uint8), 42).view(_FP8)
    scale = torch.full_like(ref[2], 3.25)
    updated = expected_cache(sentinel, scale)
    # A subsequent ordinary projection on this metadata must write its own key.
    idx._update_k_cache(sentinel, scale, md)
    assert torch.equal(cache, updated)

    padded = torch.nn.functional.pad(hidden, (0, 1))[:, :-1]
    with monkeypatch.context() as guard:
        guard.setattr(kernels, "_indexer_prep_kernel", None)
        guard.setattr(kernels, "_wkwp_splitk_kernel", None)
        fallback = idx.pre_indexer_proj(qr, padded, pos, prep_step=step)
    assert not args.key_cached and args.folded_q is None
    for actual, expected in zip(fallback, ref, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    idx._update_k_cache(sentinel, scale, md)
    assert torch.equal(cache, updated)
    assert not idx._decode_prep_applies(hidden, torch.arange(2 * tokens, device=blackwell)[::2])
    recovered = idx.pre_indexer_proj(qr, hidden, pos, prep_step=step)
    assert torch.equal(cache, initial)
    assert args.key_cached
    assert torch.equal(recovered[1].view(torch.uint8), ref[1].view(torch.uint8))
    if folded:
        rope.kv_lens[0] = 1
        rope.block_table[1, 1] = -1
        rope.pool.fill_(17)
        qr_ref, pool_ref = _rope_reference(rope)
        pos[:3] = -1
        cache.fill_(17)
        idx.pre_indexer_proj(qr, hidden, pos, prep_step=step)
        assert torch.equal(args.folded_q[0][..., 512:], qr_ref)
        assert torch.equal(rope.pool, pool_ref)
        flat = cache.view(2, -1)
        assert (flat[:, : 3 * 128] == 17).all()
        assert (flat[:, page * 128 : page * 128 + 3 * 4] == 17).all()
    idx._deterministic_projection = True
    assert not idx._decode_prep_applies(hidden, pos)


@pytest.mark.parametrize("rows", [64, 65])
def test_bmm_fp8_q(blackwell: torch.device, rows: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLBf16BlackwellBmmFp8OutRunner,
    )

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    launches = []
    forward = CuteDSLBf16BlackwellBmmFp8OutRunner.forward

    def record(
        runner: CuteDSLBf16BlackwellBmmFp8OutRunner, inputs: list[torch.Tensor], tactic: tuple | int
    ) -> None:
        launches.append((runner, tactic))
        forward(runner, inputs, tactic)

    monkeypatch.setattr(CuteDSLBf16BlackwellBmmFp8OutRunner, "forward", record)
    heads = 48
    gen = torch.Generator(device=blackwell).manual_seed(48)
    q = torch.randn(rows, heads, 192, generator=gen, device=blackwell).bfloat16()
    w = torch.randn(heads, 512, 128, generator=gen, device=blackwell).bfloat16()
    out = torch.full((rows, heads, 576), 17, device=blackwell, dtype=torch.uint8)
    a = q[..., :128].transpose(0, 1)
    mla = _layer(SimpleNamespace(), heads)
    mla.k_b_proj_trans = w
    with tuner.capture():
        assert bmm_fp8_q(mla, q, out)
    runner, tactic = launches.pop()
    assert tactic == ((False, (64, 128), (1, 1)) if rows == 64 else -1)
    ref = torch.bmm(a, w.transpose(1, 2), out_dtype=torch.float32).transpose(0, 1)
    assert (out[..., 512:] == 17).all()
    torch.testing.assert_close(out.view(_FP8)[..., :512].float(), ref, rtol=0.063, atol=0.002)
    agreement = (out[..., :512] == ref.to(_FP8).view(torch.uint8)).float().mean()
    assert agreement > 0.999
    if rows == 64:
        # Short prefill uses the same strides and the default fallback.
        c = out.view(_FP8)[..., :512].transpose(0, 1)
        torch.ops.trtllm.cute_dsl_bf16_bmm_fp8out_blackwell(a, w, c)
        assert launches.pop()[1] == -1
        cache = tuner.profiling_cache
        key = cache.get_cache_key(
            "trtllm::cute_dsl_bf16_bmm_fp8out_blackwell::gemm",
            runner,
            (a.shape, w.shape, c.shape),
            runner.tuning_config,
        )
        cached = (False, (128, 128), (1, 1))
        cache[key] = (0, cached, 1.0)
        assert bmm_fp8_q(mla, q, out)
        assert launches.pop()[1] == cached
        with tuner.replay(((runner, -1),)):
            assert bmm_fp8_q(mla, q, out)
        assert launches.pop()[1] == -1


@pytest.fixture
def generation(
    blackwell: torch.device, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[tuple]:
    """Stock generation backend, nonzero layer offset, and a real two-layer FP8 pool."""
    import tensorrt_llm
    from tensorrt_llm._torch.attention.backends.interface import (
        MLAParams,
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSACacheManager, DSACacheManagerV2
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm._utils import str_dtype_to_binding, torch_dtype_to_str
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
    n, sparse, rows = request.param
    heads, page = 64, 32
    # Exercise sparse selection beyond TopK and cross a page boundary for MTP3.
    history = [(2051 if sparse else 31) + i for i in range(rows // n)]
    ids = list(range(len(history)))
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    cache_cls, backend_cls = KVCacheManager, TrtllmAttention
    sparse_kwargs, cache_kwargs = {}, {}
    if sparse:
        cache_cls = DSACacheManagerV2 if sparse == "v2" else DSACacheManager
        backend_cls = DSATrtllmAttention
        if sparse == "v2":
            cache_kwargs.update(layer_mask=[True, True], vocab_size=128)
        config = DeepSeekSparseAttentionConfig(
            index_n_heads=64,
            index_head_dim=128,
            index_topk=2048,
            skip_indexer_for_short_seqs=False,
            enable_heuristic_topk=sparse == "gvr",
            use_self_sampling_topk=True,
            use_cute_dsl_paged_mqa_logits=False,
        )
        sparse_kwargs["sparse_attention_config"] = config
        cache_kwargs["model_config"] = ModelConfig(
            mapping=mapping,
            sparse_attention_config=config,
            pretrained_config=SimpleNamespace(rms_norm_eps=1e-6),
        )
    # V2 needs room to resume each generation request.
    reserve = len(ids) if sparse == "v2" else 1
    pages = sum(math.ceil((length + n) / page) for length in history) + reserve
    manager = cache_cls(
        KvCacheConfig(max_tokens=pages * page, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
        num_layers=2,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=page,
        max_seq_len=2176 if sparse else 128,
        max_batch_size=len(ids),
        mapping=mapping,
        dtype=str_dtype_to_binding(torch_dtype_to_str(_FP8)),
        **sparse_kwargs,
        **cache_kwargs,
    )
    try:
        requests = manager.add_dummy_requests(ids, token_nums=[x + n for x in history], is_gen=True)
        assert requests is not None
        md = backend_cls.Metadata(
            seq_lens=torch.full((len(ids),), n, dtype=torch.int32),
            request_ids=ids,
            max_num_requests=len(ids),
            num_contexts=0,
            prompt_lens=history,
            max_num_tokens=rows,
            kv_cache_manager=manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=history),
            mapping=mapping,
            enable_flash_mla=False,
            **sparse_kwargs,
        )
        md.prepare()
        mqa = backend_cls(
            layer_idx=1,
            num_heads=heads,
            head_dim=576,
            num_kv_heads=1,
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8.value),
            q_scaling=0.90625,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gptj,
                rope=RopeParams(dim=64, max_positions=2176 if sparse else 128, duplicate_data=True),
                is_neox=False,
            ),
            mla_params=MLAParams(
                q_lora_rank=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                qk_nope_head_dim=128,
                v_head_dim=128,
                predicted_tokens_per_seq=1,
                hidden_size=1024,
            ),
            **sparse_kwargs,
            **({"dtype": torch.bfloat16} if sparse else {}),
        )
        if sparse == "gvr":
            assert isinstance(mqa, DSATrtllmAttention)
            assert mqa.indexer is not None and mqa.indexer._use_self_sampling_topk
        x = _rope_case(blackwell, heads, (rows + 1) // 2, 64)
        mqa.rotary_cos_sin = x.cos_sin.repeat(17 if sparse else 1, 1)
        mla = _layer(mqa, heads)
        mla.layer_idx = 1
        mla.num_hidden_layers = 2
        mla.mapping = mapping
        mla.use_cute_dsl_bf16_bmm = False
        mla.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
        gen = torch.Generator(device=blackwell).manual_seed(341)
        mla.k_b_proj_trans = (
            torch.randn(heads, 512, 128, device=blackwell, generator=gen).mul_(0.06).bfloat16()
        )
        mla.v_b_proj = (
            torch.randn(heads, 128, 512, device=blackwell, generator=gen).mul_(0.04).bfloat16()
        )
        mla.v_b_proj_scale = None
        pool = manager.get_unique_primary_pool().view(torch.uint8)
        pool.copy_(
            torch.randn(pool.shape, device=blackwell, generator=gen).to(_FP8).view(torch.uint8)
        )
        del pool
        yield mla, md, x.q[:rows], x.latent[:rows]
        if sparse:
            md._cached_pool_view = None
        for req in requests:
            manager.free_resources(req)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("generation", [(1, None, 8), (4, None, 8), (1, "radix", 8)], indirect=True)
@torch.inference_mode()
def test_stock_rope_buffers(generation: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare all six FMHA inputs before the scheduler can mutate its counter."""
    mla, md, q, latent = generation
    pool = md.kv_cache_manager.get_unique_primary_pool().view(torch.uint8)
    assert not mla_rope_hadamard.mla_rope_hadamard_enabled()
    monkeypatch.setenv(_HADAMARD, "1")
    mla._init_blackwell_decode_opt()
    options = mla._decode_options
    assert options is not None and options.rope_quant
    inputs = resolve_rope_inputs(mla, md, q, latent)
    assert inputs is not None
    fused = torch.randn(8, 64, 576, dtype=q.dtype, device=q.device)
    fused[..., :4] = fused.new_tensor([-512, -448, 448, 512])
    latent[:, :4] = fused[0, 0, :4]
    expected = torch.empty_like(fused, dtype=torch.uint8)
    cu_q = torch.empty(md.num_seqs + 1, device=q.device, dtype=torch.int32)
    cu_kv = torch.empty_like(cu_q)
    counter = torch.full((1,), 17, device=q.device, dtype=torch.uint32)
    bmm1 = torch.empty_like(options.bmm1_scale)
    bmm2 = torch.empty_like(options.bmm2_scale)
    initial = pool.clone()
    mla.mqa.mla_rope_generation(
        fused, q[..., 128:], latent, md, cu_q, cu_kv, counter, bmm1, bmm2, expected
    )
    reference = pool.clone()
    assert not torch.equal(initial, reference)
    if md.num_seqs == 2:
        manager = md.kv_cache_manager
        pointers = manager.kv_cache_pool_pointers
        hybrid = torch.stack((pointers, torch.zeros_like(pointers)), dim=-1)
        monkeypatch.setattr(manager, "kv_cache_pool_pointers", hybrid)
        assert resolve_rope_inputs(mla, md, q, latent) is None
        pool.copy_(initial)
        mla.mqa.mla_rope_generation(
            fused, q[..., 128:], latent, md, cu_q, cu_kv, counter, bmm1, bmm2, expected
        )
        assert torch.equal(pool, reference)
    pool.copy_(initial)
    actual = torch.full_like(expected, 255)
    actual_counter = torch.full_like(counter, 17)
    _run_rope(inputs, fused, actual, counter=actual_counter)
    assert torch.equal(pool, reference)
    assert torch.equal(expected, actual)
    q_rows, kv_rows = md.mla_prepare_scheduler_buffers(64)
    for got, ref in (
        (q_rows, cu_q),
        (kv_rows, cu_kv),
        (actual_counter, counter),
        (options.bmm1_scale, bmm1),
        (options.bmm2_scale, bmm2),
    ):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def _check_registered_dispatch(
    mla: MLA,
    eager: object,
    graph_md: object,
    pos: torch.Tensor,
    hidden: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.dsa import custom_ops
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    mla.layer_idx_str = "1"
    mla.sparse_attn_hooks = DSAHooks()
    out = hidden.new_empty((hidden.shape[0], 64 * 128))

    def dispatch() -> None:
        mla._forward_custom_op(hidden, pos, [out], None)

    md = eager
    prep = Mock(wraps=kernels.fused_indexer_prep)
    with monkeypatch.context() as guard:
        guard.setattr(mla_module, "_extract_mla_extra_attrs", lambda _: (md, mla))
        guard.setattr(custom_ops, "_extract_extra_attrs", lambda _: (md, mla))
        guard.setattr(kernels, "fused_indexer_prep", prep)
        dispatch()
        prep.assert_called_once()
        prep.reset_mock()
        with enable_breakable_cuda_graph():
            dispatch()
        with guard.context() as compiling:
            compiling.setattr(torch.compiler, "is_compiling", lambda: True)
            dispatch()
        md = graph_md
        dispatch()
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            dispatch()
        prep.assert_not_called()


@pytest.mark.parametrize(
    "features,generation",
    [
        ("v", (1, None, 8)),
        ("bmm", (1, None, 8)),
        ("rope", (1, None, 8)),
        ("dequant", (4, None, 8)),
        ("dequant", (1, None, 32)),
        ("dequant", (1, None, 33)),
        ("fp8_v", (1, None, 32)),
        ("fp8_v", (1, None, 33)),
        ("all", (1, "radix", 8)),
        ("all", (1, "gvr", 8)),
        ("folded", (1, "v2", 8)),
    ],
    indirect=["generation"],
)
@torch.inference_mode()
def test_generation_graph(
    generation: tuple, monkeypatch: pytest.MonkeyPatch, features: str
) -> None:
    """Capture real trtllm-gen attention and replay with new Q and latent data."""
    mla, md, q, latent = generation
    pool = md.kv_cache_manager.get_unique_primary_pool().view(torch.uint8)
    initial = pool.clone()
    mla._init_blackwell_decode_opt()
    defaults = mla._decode_options
    assert defaults is not None
    assert defaults.v_absorb is VAbsorbRunner and defaults.bmm_fp8_q and defaults.rope_quant
    idx = getattr(mla.mqa, "indexer", None)
    gvr = None
    if idx is not None:
        _init_indexer_weights(idx, q.device)
        if idx._use_self_sampling_topk:
            from tensorrt_llm._torch.kernels.blackwell import top_k

            gvr = Mock(wraps=top_k.selfsampling_topk_run_varlen)
            monkeypatch.setattr(top_k, "selfsampling_topk_run_varlen", gvr)
    if features in ("dequant", "fp8_v"):
        mla.use_cute_dsl_blockscaling_bmm = features == "fp8_v"
        mla.k_b_proj_trans_scale = torch.ones(64, 4, 1, device=q.device)
        mla.k_b_proj_trans = mla.k_b_proj_trans.to(_FP8)
        mla.k_b_proj_trans_dequant = mla.k_b_proj_trans.bfloat16()
        mla.v_b_proj_scale = torch.full((64, 1, 4), 77 / 256, device=q.device)
        mla.v_b_proj = (mla.v_b_proj * 4).to(_FP8)
        mla.v_b_proj_dequant = (mla.v_b_proj.float() * (77 / 256)).bfloat16()
        # Only the live FP8 representation changes during resmoothing.
        mla.v_b_proj_scale.fill_(0.3125)
    use_v = features in ("v", "all", "dequant", "fp8_v")
    use_rope = features in ("rope", "all", "folded") or (features == "dequant" and q.shape[0] == 8)
    fast = DecodeOptions(
        v_absorb=VAbsorbRunner if use_v else None,
        bmm_fp8_q=features in ("bmm", "all") or (features == "dequant" and use_rope),
        rope_quant=use_rope,
        dsa_prep=idx is not None,
        pdl=defaults.pdl,
        bmm1_scale=defaults.bmm1_scale if use_rope else None,
        bmm2_scale=defaults.bmm2_scale if use_rope else None,
    )
    index_cache = (
        md.kv_cache_manager.get_indexer_k_cache_buffers(mla.layer_idx) if idx is not None else None
    )
    n = q.shape[0] // md.num_seqs
    eager = md
    md = eager.create_cuda_graph_metadata(md.num_seqs, max_draft_tokens=n - 1)
    md.prepare()
    pos = (md.kv_lens_cuda_runtime[:, None].long() - n + torch.arange(n, device=q.device)).flatten()
    gen = torch.Generator(device=q.device).manual_seed(581)
    index_initial = hidden = qr = None
    if index_cache is not None:
        index_initial = torch.empty_like(index_cache).view(index_cache.size(0), -1)
        keys = index_initial[:, : 32 * 128]
        keys.copy_(
            torch.randn(keys.shape, device=q.device, generator=gen).to(_FP8).view(torch.uint8)
        )
        index_initial[:, 32 * 128 :].view(torch.float32).fill_(1)
        index_initial = index_initial.view_as(index_cache)
        index_cache.copy_(index_initial)
        hidden = torch.randint(-8, 9, (8, 1024), device=q.device, generator=gen).bfloat16()
        qr = torch.randn(8, 128, device=q.device, dtype=q.dtype, generator=gen)
        mla.q_lora_rank = 128
        mla.short_seq_mha_threshold = 0
        mla.kv_a_proj_with_mqa = lambda _: torch.cat((qr, latent), dim=-1)
        mla.kv_a_layernorm = lambda x: x
        mla._q_a_layernorm_maybe_fused = lambda x, return_norm_out: (x, x)
        mla.q_b_proj = lambda _: q

    rope_call = Mock(wraps=RopeQuantAppendRunner.run)
    bmm_call = Mock(wraps=torch.ops.trtllm.cute_dsl_bf16_bmm_fp8out_blackwell)
    v_call = Mock(wraps=VAbsorbRunner.run)
    monkeypatch.setattr(RopeQuantAppendRunner, "run", rope_call)
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_bf16_bmm_fp8out_blackwell", bmm_call)
    monkeypatch.setattr(VAbsorbRunner, "run", v_call)

    selected = None
    if idx is not None:
        select = idx.forward_from_projected

        def capture_selection(*args, **kwargs) -> torch.Tensor:
            nonlocal selected
            selected = select(*args, **kwargs)
            return selected

        monkeypatch.setattr(idx, "forward_from_projected", capture_selection)
        if features == "all" and gvr is None:
            assert hidden is not None
            _check_registered_dispatch(mla, eager, md, pos, hidden, monkeypatch)

    def run(options: DecodeOptions | None) -> torch.Tensor:
        mla._decode_options = options
        out = q.new_empty(q.shape[0], 64 * 128)
        if idx is not None:
            md._invalidate_pool_view_cache()
            forward_sparse_attn(mla, pos, hidden, md, [out])
            return out
        return mla.forward_absorption_generation(
            q, latent[:, :512], latent[:, 512:], md, out, position_ids=pos, latent_cache=latent
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            run(None)
            run(fast)
    torch.cuda.current_stream().wait_stream(stream)
    for call in (rope_call, bmm_call, v_call):
        call.reset_mock()
    if gvr is not None:
        gvr.reset_mock()
    md._invalidate_mla_scheduler_buffers()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(fast)
    if gvr is not None:
        gvr.assert_called_once()
    graph_selection = selected
    assert v_call.call_count == int(use_v and mla.v_b_proj.dtype == torch.bfloat16)
    assert bmm_call.call_count == int(fast.bmm_fp8_q)
    assert rope_call.call_count == int(use_rope)
    if use_rope:
        assert rope_call.call_args.kwargs["rope_done"] == fast.dsa_prep
        assert rope_call.call_args.kwargs["scheduler_counter"] is not None
        assert not md._mla_scheduler_buffers_valid
    direct = fast.bmm_fp8_q
    if features == "rope":
        backing = weakref.ref(mla._blackwell_decode_scales)
        ptrs = (fast.bmm1_scale.data_ptr(), fast.bmm2_scale.data_ptr())
        del defaults, fast
        mla._decode_options = None
        mla._weights_transformed = True
        mla.num_context_heads = mla.num_heads_tp
        mla.post_load_weights()
        assert backing() is mla._blackwell_decode_scales
        opts = mla._decode_options
        assert (opts.bmm1_scale.data_ptr(), opts.bmm2_scale.data_ptr()) == ptrs
    for iteration in range(3):
        if iteration:
            md.kv_lens_cuda_runtime.sub_(1)
            pos.sub_(1)
            md.on_update_kv_lens()
        q.normal_(generator=gen)
        latent.normal_(generator=gen)
        pool.copy_(initial)
        if index_cache is not None:
            assert index_initial is not None and hidden is not None and qr is not None
            hidden.random_(-8, 9, generator=gen)
            qr.normal_(generator=gen)
            index_cache.copy_(index_initial)
        ref = run(None)
        cache_ref = pool.clone()
        index_ref = index_cache.clone() if index_cache is not None else None
        pool.copy_(initial)
        if index_cache is not None:
            index_cache.copy_(index_initial)
        graph.replay()
        assert torch.equal(pool, cache_ref)
        if index_cache is not None:
            assert index_ref is not None and torch.equal(index_cache, index_ref)
            assert selected is not None and graph_selection is not None
            assert torch.equal(graph_selection.sort(dim=-1).values, selected.sort(dim=-1).values)
        assert torch.isfinite(actual).all() and torch.count_nonzero(actual)
        if direct or idx is not None:
            # Direct BMM rounds FP32 once. Sparse TopK can return the same set
            # in different orders, changing the FP8 attention reductions.
            error = torch.linalg.vector_norm((actual.float() - ref.float()), dim=1)
            norm = torch.linalg.vector_norm(ref.float(), dim=1)
            tolerance = 0.05 if direct else 0.025
            assert (error / norm < tolerance).all()
            assert (
                torch.nn.functional.cosine_similarity(actual.float(), ref.float()) > 0.999
            ).all()
        else:
            torch.testing.assert_close(actual, ref, rtol=0.01, atol=0.002)
