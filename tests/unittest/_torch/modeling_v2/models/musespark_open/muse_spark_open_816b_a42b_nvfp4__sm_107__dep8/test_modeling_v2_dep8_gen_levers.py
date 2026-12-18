# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen levers (``gen_levers``): parsing, the a2a envelope switch, construct-time K1a gating.

GPU-free: the K1a installer is replaced by a recorder; its own tests are
``test_modeling_v2_dep8_global_verify_split_kv.py``.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    layers,
    modeling,
)

ENV = gen_levers.ENV


def _dflash_config(draft_len=7):
    mode = SimpleNamespace(name="DFLASH")
    return SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=mode, max_draft_len=draft_len))


def test_unset_or_empty_names_no_lever():
    assert gen_levers.requested({}) == ()
    assert gen_levers.requested({ENV: ""}) == ()
    assert gen_levers.requested({ENV: " , "}) == ()


def test_names_come_back_in_install_order_without_duplicates():
    env = {ENV: " A2A_verify_256 , global_verify_split_kv,a2a_verify_256"}
    assert gen_levers.requested(env) == ("global_verify_split_kv", "a2a_verify_256")
    assert gen_levers.enabled("a2a_verify_256", env) and gen_levers.enabled(
        "global_verify_split_kv", env
    )


def test_an_unknown_lever_raises():
    with pytest.raises(ValueError, match="not gen levers"):
        gen_levers.requested({ENV: "global_verify_split_kv,k1b"})
    with pytest.raises(ValueError, match="does not exist"):
        gen_levers.enabled("k1b", {})


def test_the_a2a_envelope_is_128_tokens_per_rank_unless_named():
    assert gen_levers.a2a_round_max(256, {}) == 128
    assert gen_levers.a2a_round_max(64, {}) == 64
    assert gen_levers.a2a_round_max(256, {ENV: "a2a_verify_256"}) == 256
    assert gen_levers.a2a_round_max(256, {ENV: "global_verify_split_kv"}) == 128


def test_the_gen_levers_are_no_fast_path_and_in_no_composition():
    for name in gen_levers.LEVERS:
        assert name not in dispatch.FAST_PATH_NAMES
        for paths in modeling.TARGET_PATHS.values():
            assert name not in paths.served
    assert "global_verify_split_kv" not in {name for name, _ in layers.CONSTRUCT_INSTALLERS}
    assert "swa_tc_decode" not in {name for name, _ in layers.CONSTRUCT_INSTALLERS}


def test_construct_with_no_lever_installs_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(layers, "install_global_verify_split_kv", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(layers, "install_swa_tc_decode", lambda *a, **k: calls.append(a))
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, {}) == ()
    assert (
        gen_levers.construct_gen_levers(
            object(), _dflash_config(), dispatch.NO_PATHS, {ENV: "a2a_verify_256"}
        )
        == ()
    )
    assert calls == []


def test_construct_installs_k1a_on_dflash7_only(monkeypatch):
    calls = []
    monkeypatch.setattr(
        layers,
        "install_global_verify_split_kv",
        lambda model, plan, **kw: calls.append((model, plan)),
    )
    text = object()
    env = {ENV: "global_verify_split_kv"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == (
        "global_verify_split_kv",
    )
    assert calls == [(text, dispatch.NO_PATHS)]
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(text, config, dispatch.NO_PATHS, env)
    assert len(calls) == 1


def test_construct_installs_swa_tc_decode_on_dflash7_only(monkeypatch):
    """swa_tc_decode: installed at construction after global_verify_split_kv, DFlash with 7 drafts only (its kernel
    takes 8 query rows per request)."""
    calls = []
    monkeypatch.setattr(
        layers, "install_global_verify_split_kv", lambda model, plan, **kw: calls.append("global")
    )
    monkeypatch.setattr(
        layers, "install_swa_tc_decode", lambda model, plan, **kw: calls.append((model, plan, kw))
    )
    assert (
        gen_levers.LEVERS.index("swa_tc_decode")
        == gen_levers.LEVERS.index("global_verify_split_kv") + 1
    )
    text = object()
    env = {ENV: "swa_tc_decode,global_verify_split_kv"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == (
        "global_verify_split_kv",
        "swa_tc_decode",
    )
    assert calls == ["global", (text, dispatch.NO_PATHS, {})]
    env = {ENV: "swa_tc_decode", gen_levers.SWA_TC_MAX_REQUESTS_ENV: "40"}
    gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env)
    assert calls[-1] == (text, dispatch.NO_PATHS, {"max_requests": 40})
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="swa_tc_decode needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(text, config, dispatch.NO_PATHS, {ENV: "swa_tc_decode"})
    assert len(calls) == 3


def test_swa_tc_params_default_parse_and_refuse():
    key = gen_levers.SWA_TC_MAX_REQUESTS_ENV
    on = {ENV: "swa_tc_decode"}
    assert gen_levers.swa_tc_params({}) == gen_levers.swa_tc_params(on) == {"max_requests": None}
    assert gen_levers.swa_tc_params({**on, key: " 36 "}) == {"max_requests": 36}
    for bad, match in (("21", "22..40"), ("41", "22..40"), ("x", "not an integer")):
        with pytest.raises(ValueError, match=match):
            gen_levers.swa_tc_params({**on, key: bad})
    with pytest.raises(ValueError, match="without the gen lever swa_tc_decode"):
        gen_levers.swa_tc_params({ENV: "global_verify_split_kv", key: "36"})


def test_install_swa_tc_decode_refuses_a_range_past_the_measured_batches():
    for most in (21, 41):
        with pytest.raises(ValueError, match=f"max_requests {most} outside 22..40"):
            layers.install_swa_tc_decode(
                SimpleNamespace(layers=[]), dispatch.NO_PATHS, max_requests=most
            )


def test_the_verify_census_lines_name_their_lever():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_verify_split_kv import (  # noqa: E501
        attention as verify,
    )

    assert (
        verify.CENSUS.lever == "global_verify_split_kv" and verify.CENSUS.layer == "a global layer"
    )
    census = verify.VerifyCensus(every=2, lever="swa_tc_decode", layer="a sliding-window layer")
    census.record(SimpleNamespace(launched=True, fallback=None))
    census.record(SimpleNamespace(launched=False, fallback="another window"))
    assert census.line("t") == (
        f"{dispatch.TAG} dep8 swa_tc_decode engagement on this rank (t): calls=2 launched=1 "
        "engaged_frac=0.5000 not_called=0 fallbacks=another window:1"
    )
    assert verify.VerifyCensus().line("t") == (
        f"{dispatch.TAG} dep8 global_verify_split_kv engagement on this rank "
        "(t): calls=0 launched=0 engaged_frac=0.0000 not_called=0 fallbacks=-"
    )


def test_construct_installs_the_inplace_drafter_arena_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(
        _dflash,
        "set_window_arena_inplace",
        lambda op, runway, source: calls.append((op, runway, source)),
    )
    env = {ENV: "drafter_arena_inplace"}
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == (
        "drafter_arena_inplace",
    )
    assert len(calls) == 1
    op, runway, source = calls[0]
    assert runway == gen_levers.ARENA_RUNWAY == 256 and "drafter_arena_inplace" in source
    assert type(op).__name__ == "ArenaRelocate"
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert len(calls) == 1


def test_the_engine_hook_is_off_until_installed():
    from tensorrt_llm._torch.speculative import dflash as _dflash

    saved = _dflash._WINDOW_ARENA_INPLACE
    try:
        _dflash._WINDOW_ARENA_INPLACE = None
        assert _dflash.window_arena_inplace() is None
        _dflash.set_window_arena_inplace(lambda *a: None, 3, "t")
        assert _dflash.window_arena_inplace().runway == 3
        with pytest.raises(ValueError, match="runway"):
            _dflash.set_window_arena_inplace(lambda *a: None, 0, "t")
    finally:
        _dflash._WINDOW_ARENA_INPLACE = saved


def test_verify_params_default_parse_and_refuse():
    assert gen_levers.verify_params({}) == {"min_requests": None, "ring": None}
    on = {ENV: "global_verify_split_kv"}
    assert gen_levers.verify_params(
        {**on, gen_levers.MIN_REQUESTS_ENV: "2", gen_levers.RING_ENV: " 20 "}
    ) == {"min_requests": 2, "ring": 20}
    for bad, match in (
        ({gen_levers.MIN_REQUESTS_ENV: "1"}, "needs >= 2"),
        ({gen_levers.RING_ENV: "18"}, "multiple of 4"),
        ({gen_levers.RING_ENV: "x"}, "not an integer"),
    ):
        with pytest.raises(ValueError, match=match):
            gen_levers.verify_params({**on, **bad})
    with pytest.raises(ValueError, match="without the gen lever"):
        gen_levers.verify_params({ENV: "a2a_verify_256", gen_levers.MIN_REQUESTS_ENV: "2"})


def test_construct_passes_min_requests_and_ring(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
        multi_request_split_kv as mr,
    )

    calls, rings = [], []
    monkeypatch.setattr(
        layers, "install_global_verify_split_kv", lambda model, plan, **kw: calls.append(kw)
    )
    monkeypatch.setattr(mr, "configure", lambda sm107_stages=None: rings.append(sm107_stages))
    env = {
        ENV: "global_verify_split_kv",
        gen_levers.MIN_REQUESTS_ENV: "2",
        gen_levers.RING_ENV: "20",
    }
    gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env)
    assert calls == [{"min_requests": 2}] and rings == [20]
    gen_levers.construct_gen_levers(
        object(), _dflash_config(), dispatch.NO_PATHS, {ENV: "global_verify_split_kv"}
    )
    assert calls[-1] == {} and rings == [20], (
        "unset parameters keep the module defaults (no configure call)"
    )


def test_prep_rows_sets_the_switch_on_every_prep_module_and_refuses_without_one():
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        VERIFY_ROW_KERNEL_MIN_ROWS,
    )

    with_op = [SimpleNamespace(self_attn=SimpleNamespace(_d8_prep=object())) for _ in range(3)]
    without = SimpleNamespace(self_attn=SimpleNamespace(_d8_prep=None))
    text = SimpleNamespace(layers=with_op + [without])
    env = {ENV: "prep_rows"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == (
        "prep_rows",
    )
    assert [layer.self_attn._d8_prep_min_rows for layer in with_op] == [
        VERIFY_ROW_KERNEL_MIN_ROWS
    ] * 3
    assert not hasattr(without.self_attn, "_d8_prep_min_rows")
    with pytest.raises(ValueError, match="no attention module runs preattn_prep"):
        gen_levers.construct_gen_levers(
            SimpleNamespace(layers=[without]), _dflash_config(), dispatch.NO_PATHS, env
        )


def test_route_fused_sets_both_switches_and_refuses_a_foreign_method():
    def moe(routing):
        return SimpleNamespace(
            feed_forward=SimpleNamespace(experts=SimpleNamespace(routing_method=routing))
        )

    methods = [
        SimpleNamespace(_full_routing_all_batches=False, _full_routing_torch_order=False)
        for _ in range(2)
    ]
    text = SimpleNamespace(layers=[moe(m) for m in methods] + [SimpleNamespace(feed_forward=None)])
    env = {ENV: "route_fused"}
    assert gen_levers.construct_gen_levers(text, _dflash_config(), dispatch.NO_PATHS, env) == (
        "route_fused",
    )
    assert all(m._full_routing_all_batches and m._full_routing_torch_order for m in methods)
    with pytest.raises(ValueError, match="no fused large-batch switches"):
        gen_levers.construct_gen_levers(
            SimpleNamespace(layers=[moe(object())]), _dflash_config(), dispatch.NO_PATHS, env
        )
    with pytest.raises(ValueError, match="no MoE routing method"):
        gen_levers.construct_gen_levers(
            SimpleNamespace(layers=[]), _dflash_config(), dispatch.NO_PATHS, env
        )


def test_drafter_conv_fused_replaces_the_module_function_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.models import modeling_dflash as md

    original = md.dflash2_grouped_conv
    monkeypatch.setattr(md, "dflash2_grouped_conv", original)
    env = {ENV: "drafter_conv_fused"}
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert md.dflash2_grouped_conv is original
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == (
        "drafter_conv_fused",
    )
    fused = md.dflash2_grouped_conv
    assert fused is not original and fused._d8_original is original
    gen_levers.construct_gen_levers(
        object(), _dflash_config(), dispatch.NO_PATHS, env
    )  # idempotent
    assert md.dflash2_grouped_conv._d8_original is original


def test_drafter_topk_fused_installs_the_hook_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(_dflash, "set_draft_topk", lambda fn, source: calls.append((fn, source)))
    env = {ENV: "drafter_topk_fused"}
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert calls == []
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == (
        "drafter_topk_fused",
    )
    assert len(calls) == 1 and "drafter_topk_fused" in calls[0][1]


def test_drafter_logit_fold_installs_the_hook_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(
        _dflash, "set_draft_logit_fold", lambda fn, source: calls.append((fn, source))
    )
    env = {ENV: "drafter_logit_fold"}
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert calls == []
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == (
        "drafter_logit_fold",
    )
    assert len(calls) == 1 and "drafter_logit_fold" in calls[0][1]
    fold = calls[0][0]
    # a drafter without a transform is never folded (the built-in top-k ranks its BF16 logits); no table is built
    assert fold(None, 16, SimpleNamespace(logit_multiplier=1.0, logit_softcap=None)) is None


def test_drafter_topk_v2_rides_on_drafter_logit_fold(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(
        _dflash, "set_draft_logit_fold", lambda fn, source: calls.append((fn, source))
    )
    with pytest.raises(ValueError, match="drafter_topk_v2 needs drafter_logit_fold"):
        gen_levers.construct_gen_levers(
            object(), _dflash_config(), dispatch.NO_PATHS, {ENV: "drafter_topk_v2"}
        )
    assert calls == []
    env = {ENV: "drafter_topk_v2,drafter_logit_fold"}
    installed = gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env)
    assert installed == ("drafter_logit_fold", "drafter_topk_v2")
    assert len(calls) == 1 and "drafter_logit_fold" in calls[0][1]
    # a drafter without a transform is never folded, with or without v2; no table is built
    assert calls[0][0](None, 16, SimpleNamespace(logit_multiplier=1.0, logit_softcap=None)) is None


def test_drafter_logit_fold_prebuilds_its_table_at_post_load(monkeypatch):
    """The table is built eagerly at the post-load walk (before any capture), once; a call the fold
    then declines says why (one INFO line per reason) and builds nothing again."""
    import torch

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec import (  # noqa: E501
        vocab_topk,
    )
    from tensorrt_llm._torch.speculative import dflash as _dflash

    built = []
    monkeypatch.setattr(
        vocab_topk,
        "transform_table",
        lambda transform, device: built.append(torch.device(device)) or torch.zeros(65536),
    )
    calls = []
    monkeypatch.setattr(_dflash, "set_draft_logit_fold", lambda fn, source: calls.append(fn))
    infos = []
    monkeypatch.setattr(gen_levers.logger, "info", lambda text, *a, **k: infos.append(text))
    gen_levers.construct_gen_levers(
        object(), _dflash_config(), dispatch.NO_PATHS, {ENV: "drafter_logit_fold"}
    )
    fold = calls[-1]
    assert gen_levers._LOGIT_FOLD is fold
    draft = SimpleNamespace(
        logit_multiplier=1.0, logit_softcap=20.0, apply_draft_logit_transform=lambda x: x
    )
    assert fold.prebuild(draft, "cpu") is True and built == [torch.device("cpu")]
    assert fold.prebuild(draft, "cpu") is False and len(built) == 1  # idempotent
    assert fold.prebuild(SimpleNamespace(logit_multiplier=1.0, logit_softcap=None), "cpu") is False
    # the fold finds the prebuilt table (no second build); CPU logits are declined with the reason logged once
    logits = torch.zeros(2, 7, 64, dtype=torch.bfloat16)
    assert fold(logits, 16, draft) is None and fold(logits, 16, draft) is None
    assert len(built) == 1
    assert sum("declined a call" in t and "contiguous CUDA BF16" in t for t in infos) == 1
    # the post-load hook: no drafter -> nothing; the lever list reports the build once
    shell = SimpleNamespace(llm=SimpleNamespace(draft_model=None))
    assert gen_levers.prebuild_drafter_logit_fold(shell) is False


def test_the_fold_model_survives_the_worker_module_setattr(monkeypatch):
    """Root cause: DFlashWorker is an nn.Module; assigning the drafter (a Module) to
    ``self._fold_draft_model`` filed it under ``_modules`` while the class attribute ``_fold_draft_model = None``
    shadowed it, so the fold was never called. The worker now stores it with object.__setattr__."""
    import torch
    import torch.nn as nn

    from tensorrt_llm._torch.speculative import dflash as _dflash

    worker = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    nn.Module.__init__(worker)
    drafter = nn.Linear(2, 2)
    nn.Module.__setattr__(
        worker, "_fold_draft_model", drafter
    )  # the old assignment: shadowed by the class None
    assert worker._fold_draft_model is None
    del worker._modules["_fold_draft_model"]
    calls = []
    monkeypatch.setattr(
        _dflash,
        "_DRAFT_LOGIT_FOLD",
        lambda logits, k, model: calls.append((tuple(logits.shape), k, model))
        or (
            torch.zeros(*logits.shape[:-1], k),
            torch.zeros(*logits.shape[:-1], k, dtype=torch.long),
        ),
    )
    object.__setattr__(worker, "_fold_draft_model", drafter)  # the fixed assignment
    assert worker._fold_draft_model is drafter and "_fold_draft_model" not in worker._modules
    logits = torch.zeros(2, 7, 64, dtype=torch.bfloat16)
    ids, unary, block = worker._dflash2_global_top_k(logits, None, top_k=16, full_vocab=64)
    assert (
        calls == [((2, 7, 64), 16, drafter)]
        and block.dtype == torch.float32
        and ids.shape == (2, 7, 16)
    )
    assert worker._fold_draft_model is None  # consumed: one fold per step


def test_drafter_ctx_hoist_turns_the_hoist_on_on_dflash7_only(monkeypatch):
    from tensorrt_llm._torch.speculative import dflash as _dflash

    calls = []
    monkeypatch.setattr(_dflash, "set_draft_ctx_hoist", lambda source: calls.append(source))
    env = {ENV: "drafter_ctx_hoist"}
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.construct_gen_levers(object(), config, dispatch.NO_PATHS, env)
    assert calls == []
    assert gen_levers.construct_gen_levers(object(), _dflash_config(), dispatch.NO_PATHS, env) == (
        "drafter_ctx_hoist",
    )
    assert len(calls) == 1 and "drafter_ctx_hoist" in calls[0]


# --- softcap_fused --------------------------------------------------------------------------------------


def _isolate_processor_class(monkeypatch):
    """Snapshot what install_softcap_fused changes on the built-in processor class (restored after the test)."""
    from tensorrt_llm._torch.models import modeling_musespark_open as _mso

    cls = _mso.MuseSparkOpenLogitsProcessor
    monkeypatch.setattr(cls, "forward", cls.forward)
    monkeypatch.setattr(cls, "_d8_softcap_fused", False, raising=False)
    return cls


def test_softcap_fused_needs_dflash7(monkeypatch):
    _isolate_processor_class(monkeypatch)
    with pytest.raises(ValueError, match="softcap_fused needs DFlash"):
        gen_levers.install_softcap_fused(SimpleNamespace(spec_config=None))
    with pytest.raises(ValueError, match="softcap_fused needs DFlash"):
        gen_levers.install_softcap_fused(_dflash_config(draft_len=5))


def test_softcap_fused_patches_the_class_once_and_spares_reclassed_processors(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.head import (  # noqa: E501
        Dep8LogitsProcessor,
    )

    cls = _isolate_processor_class(monkeypatch)
    builtin = cls.forward
    gen_levers.install_softcap_fused(_dflash_config())
    patched = cls.forward
    assert patched is not builtin and patched._d8_original is builtin
    gen_levers.install_softcap_fused(_dflash_config())
    assert cls.forward is patched  # idempotent
    import torch

    # A re-classed processor (no op of its own) reaches this class's forward explicitly: the lever hands it the
    # built-in.
    proc = Dep8LogitsProcessor.__new__(Dep8LogitsProcessor)
    proc.logit_multiplier, proc.soft_cap = 1.0, 30.0
    out = Dep8LogitsProcessor.forward(
        proc, torch.ones(2, 4, dtype=torch.bfloat16), lambda h: h, None, True
    )
    assert out.dtype == torch.float32


def test_softcap_fused_calls_the_head_never_its_s8_logits_path(monkeypatch):
    """With the vocab-parallel head (dep8_vocab_parallel, raw BF16 out) the patched forward calls the head
    itself, as the built-in processor does, never the S8 head's ``logits`` path (certified at 8..32 rows only)."""
    import torch

    import tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.softcap as _sc  # noqa: E501
    from tensorrt_llm._torch.models import modeling_musespark_open as _mso

    _isolate_processor_class(monkeypatch)
    calls, seen = [], []

    class Head:
        dep8_vocab_parallel = True

        def __call__(self, h):
            calls.append("call")
            return h

        def logits(self, *a, **k):
            raise AssertionError("the S8 vocab-parallel logits path must not be taken")

    monkeypatch.setattr(
        _sc, "softcap", lambda x, m, c: seen.append((tuple(x.shape), m, c)) or x.float()
    )
    gen_levers.install_softcap_fused(_dflash_config())
    out = _mso.MuseSparkOpenLogitsProcessor(1.0, 30.0)(
        torch.ones(3, 5, dtype=torch.bfloat16), Head(), None, True
    )
    assert calls == ["call"] and seen == [((3, 5), 1.0, 30.0)] and out.dtype == torch.float32


def test_construct_installs_softcap_fused(monkeypatch):
    seen = []
    monkeypatch.setattr(gen_levers, "install_softcap_fused", lambda cfg: seen.append(cfg))
    cfg = _dflash_config()
    assert gen_levers.construct_gen_levers(object(), cfg, None, {ENV: "softcap_fused"}) == (
        "softcap_fused",
    )
    assert seen == [cfg]


#: Every DFlash (dflash7) verify step's logits rows: the target's 8 x B and the drafter's 7 x B, B = 2..32.
SOFTCAP_VERIFY_ROWS = sorted({8 * b for b in range(2, 33)} | {7 * b for b in range(2, 33)})


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="the softcap op is a Triton kernel"
)
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("rows", SOFTCAP_VERIFY_ROWS)
@pytest.mark.parametrize(
    "multiplier,soft_cap", [(0.0625, 30.0), (1.0, 50.0), (0.17677669529663687, 20.0)]
)
@pytest.mark.parametrize("context_logits", [True, False])
def test_softcap_fused_is_bitwise_the_builtin_processor(
    monkeypatch, rows, multiplier, soft_cap, context_logits, graph
):
    """Bitwise the built-in processor at every verify row count, both constant sets and the checkpoint's, both row
    selections (context logits: every row; else each sequence's last), eager and replayed from a CUDA graph."""
    import torch

    from tensorrt_llm._torch.models import modeling_musespark_open as _mso

    _isolate_processor_class(monkeypatch)
    torch.manual_seed(rows)
    vocab, hidden = 202048, 64
    lm_head = torch.nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        lm_head.weight.normal_(0, 1.0)  # logits spread over the soft cap's whole range
    proc = _mso.MuseSparkOpenLogitsProcessor(multiplier, soft_cap)
    hidden_states = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
    md = (
        None
        if context_logits
        else SimpleNamespace(
            seq_lens_cuda=torch.full(
                (rows // 7 or 1,), 7 if rows >= 7 else rows, device="cuda", dtype=torch.int32
            )
        )
    )
    with torch.no_grad():
        ref = proc(hidden_states, lm_head, md, context_logits)
        gen_levers.install_softcap_fused(_dflash_config())
        if graph:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                proc(hidden_states, lm_head, md, context_logits)
            torch.cuda.current_stream().wait_stream(side)
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                out = proc(hidden_states, lm_head, md, context_logits)
            captured.replay()
            torch.cuda.synchronize()
        else:
            out = proc(hidden_states, lm_head, md, context_logits)
    assert out.dtype == torch.float32 and out.shape == ref.shape
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))


def test_sm103_expert_stack_installs_both_paths_on_sm103_only(monkeypatch):
    """The gen role's form of expert_tactics + a2a_stack on GB300 (the ctx role keeps its
    tactics)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        weights,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
        table,
    )

    assert "sm103_expert_stack" in gen_levers.LEVERS
    assert {"expert_tactics", "a2a_stack"} <= set(modeling.SM103_EXCLUDED_PATHS)
    calls = []
    monkeypatch.setattr(
        weights, "install_expert_tactics", lambda shell, plan: calls.append("expert_tactics")
    )
    monkeypatch.setattr(weights, "install_a2a_stack", lambda shell, plan: calls.append("a2a_stack"))
    shell = SimpleNamespace(
        llm=SimpleNamespace(model=SimpleNamespace(layers=[])),
        _plan=SimpleNamespace(paths=frozenset({"a2a_decode"})),
    )
    monkeypatch.setattr(table, "device_sm", lambda: 107)
    with pytest.raises(ValueError, match="sm103 form"):
        gen_levers.install_sm103_expert_stack(shell)
    monkeypatch.setattr(table, "device_sm", lambda: 103)
    with pytest.raises(ValueError, match="a2a_decode"):
        gen_levers.install_sm103_expert_stack(
            SimpleNamespace(llm=shell.llm, _plan=SimpleNamespace(paths=frozenset()))
        )
    assert calls == []
    assert gen_levers.install_sm103_expert_stack(shell) is True
    assert calls == ["expert_tactics", "a2a_stack"]
    assert gen_levers.load_gen_levers(shell, {ENV: "sm103_expert_stack"}) == ("sm103_expert_stack",)


def test_a2a_dispatch_tok_switches_every_stack_protocol(monkeypatch):
    """The lever sets StackProtocol.token_grid on every MoE communication object's a2a_stack protocol
    (idempotent), refuses (agreed) when no layer carries the protocol, and installs at load right after
    sm103_expert_stack (which installs the protocol)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_stack import (  # noqa: E501
        StackProtocol,
    )

    assert "a2a_dispatch_tok" in gen_levers.LEVERS
    assert (
        gen_levers.LEVERS.index("a2a_dispatch_tok")
        == gen_levers.LEVERS.index("sm103_expert_stack") + 1
    )
    monkeypatch.setattr(gen_levers, "_weights_mapping", lambda shell: None)
    monkeypatch.setattr(dispatch, "agreed_refusal", lambda mapping, reason: reason)
    stacks = [object.__new__(StackProtocol) for _ in range(3)]
    for p in stacks:
        p.token_grid = False

    def shell_with(protocol_lists):
        layers_ = [
            SimpleNamespace(
                feed_forward=SimpleNamespace(
                    experts=SimpleNamespace(
                        comm=None if pl is None else SimpleNamespace(_d8_protocols=pl)
                    )
                )
            )
            for pl in protocol_lists
        ]
        return SimpleNamespace(llm=SimpleNamespace(model=SimpleNamespace(layers=layers_)))

    with pytest.raises(ValueError, match="needs the a2a_stack protocol"):
        gen_levers.install_a2a_dispatch_tok(shell_with([None, (object(),)]))
    shell = shell_with([(stacks[0], object()), None, (stacks[1],), (stacks[2],)])
    assert gen_levers.install_a2a_dispatch_tok(shell) is True
    assert all(p.token_grid for p in stacks)
    assert gen_levers.install_a2a_dispatch_tok(shell) is False
    assert gen_levers.load_gen_levers(shell, {ENV: "a2a_dispatch_tok"}) == ()


def test_a2a_dispatch_lean_switches_every_token_grid_stack_protocol(monkeypatch):
    """Lean dispatch: the lever sets StackProtocol.lean on every a2a_stack protocol (idempotent), refuses (agreed)
    when no layer carries the protocol or one is not on the token grid (a2a_dispatch_tok first), and installs at load
    right after a2a_dispatch_tok."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_stack import (  # noqa: E501
        StackProtocol,
    )

    assert (
        gen_levers.LEVERS.index("a2a_dispatch_lean")
        == gen_levers.LEVERS.index("a2a_dispatch_tok") + 1
    )
    monkeypatch.setattr(gen_levers, "_weights_mapping", lambda shell: None)
    monkeypatch.setattr(dispatch, "agreed_refusal", lambda mapping, reason: reason)
    stacks = [object.__new__(StackProtocol) for _ in range(3)]
    for p in stacks:
        p.token_grid, p.lean = False, False

    def shell_with(protocol_lists):
        layers_ = [
            SimpleNamespace(
                feed_forward=SimpleNamespace(
                    experts=SimpleNamespace(
                        comm=None if pl is None else SimpleNamespace(_d8_protocols=pl)
                    )
                )
            )
            for pl in protocol_lists
        ]
        return SimpleNamespace(llm=SimpleNamespace(model=SimpleNamespace(layers=layers_)))

    with pytest.raises(ValueError, match="needs every a2a_stack protocol on the token grid"):
        gen_levers.install_a2a_dispatch_lean(shell_with([None, (object(),)]))
    shell = shell_with([(stacks[0], object()), None, (stacks[1],), (stacks[2],)])
    with pytest.raises(ValueError, match="needs every a2a_stack protocol on the token grid"):
        gen_levers.install_a2a_dispatch_lean(shell)
    assert not any(p.lean for p in stacks), "a refused install switches nothing"
    assert gen_levers.load_gen_levers(shell, {ENV: "a2a_dispatch_tok,a2a_dispatch_lean"}) == (
        "a2a_dispatch_tok",
        "a2a_dispatch_lean",
    )
    assert all(p.token_grid and p.lean for p in stacks)
    assert gen_levers.install_a2a_dispatch_lean(shell) is False
    assert gen_levers.load_gen_levers(shell, {ENV: "a2a_dispatch_tok,a2a_dispatch_lean"}) == ()


def test_step_folds_check_at_load_and_install_at_post(monkeypatch):
    """verify_fold / path_walk_tail refuse a non-dflash7 deployment at either stage, do nothing at
    "load" on dflash7, and at "post" need the worker (and, for path_walk_tail, a DFlash 2 selector), then hand both to
    step_fold.install with the levers named; an installed lever is not reported again."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        step_fold,
    )

    assert (
        gen_levers.LEVERS.index("verify_fold")
        == gen_levers.LEVERS.index("drafter_window_attention") + 1
    )
    assert gen_levers.LEVERS.index("path_walk_tail") == gen_levers.LEVERS.index("verify_fold") + 1
    calls = []

    def fake_install(worker, **kw):
        calls.append(kw)
        changed = False
        for name, attr in (
            ("path_walk_tail", "_fold_path_walk_tail"),
            ("verify_fold", "_fold_verify"),
        ):
            if kw.get(name) and not getattr(worker, attr, False):
                setattr(worker, attr, True)
                changed = True
        return changed

    monkeypatch.setattr(step_fold, "install", fake_install)
    draft = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=16))

    def shell(config, worker="new", draft=draft):
        worker = SimpleNamespace(max_draft_len=7) if worker == "new" else worker
        return SimpleNamespace(
            llm=SimpleNamespace(model_config=config, spec_worker=worker, draft_model=draft)
        )

    both = ("verify_fold", "path_walk_tail")
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        for stage in ("load", "post"):
            with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
                gen_levers.install_step_folds(shell(config), both, stage)
    assert gen_levers.install_step_folds(shell(_dflash_config()), both, "load") == ()
    assert gen_levers.install_step_folds(shell(_dflash_config()), ("prep_rows",), "post") == ()
    with pytest.raises(ValueError, match="candidate selector"):
        gen_levers.install_step_folds(
            shell(_dflash_config(), draft=SimpleNamespace(candidate_selector=None)),
            ("path_walk_tail",),
            "post",
        )
    with pytest.raises(ValueError, match="needs the DFlash worker"):
        gen_levers.install_step_folds(
            shell(_dflash_config(), worker=None), ("verify_fold",), "post"
        )
    assert calls == []
    # verify_fold alone needs no selector
    assert gen_levers.install_step_folds(
        shell(_dflash_config(), draft=SimpleNamespace(candidate_selector=None)),
        ("verify_fold",),
        "post",
    ) == ("verify_fold",)
    sh = shell(_dflash_config())
    assert gen_levers.install_step_folds(sh, both, "post") == both
    assert calls[-1] == dict(
        path_walk_tail=True,
        verify_fold=True,
        store_fold=False,
        tep_package=gen_levers.TEP_PACKAGE,
        top_k=16,
        positions=7,
    )
    assert gen_levers.LEVERS.index("store_fold") == gen_levers.LEVERS.index("path_walk_tail") + 1
    assert gen_levers.install_step_folds(sh, both, "post") == ()
    assert (
        gen_levers.load_gen_levers(
            shell(_dflash_config()), {ENV: "path_walk_tail,verify_fold"}, stage="load"
        )
        == ()
    )
    assert (
        gen_levers.load_gen_levers(
            shell(_dflash_config()), {ENV: "path_walk_tail,verify_fold"}, stage="post"
        )
        == both
    )


def test_store_fold_is_gated_until_validated(monkeypatch):
    """store_fold's length kernel gained the dummy-slot emptying and is skipped (one WARNING; verify_fold
    stays) unless STORE_FOLD_VALIDATED_ENV is "1"."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        step_fold,
    )

    calls = []
    monkeypatch.setattr(step_fold, "install", lambda worker, **kw: calls.append(kw) or True)
    warnings = []
    monkeypatch.setattr(
        gen_levers.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg))
    )

    def shell():
        llm = SimpleNamespace(
            model_config=_dflash_config(),
            spec_worker=SimpleNamespace(max_draft_len=7),
            draft_model=SimpleNamespace(candidate_selector=None),
        )
        return SimpleNamespace(llm=llm)

    names = ("verify_fold", "store_fold")
    assert gen_levers.install_step_folds(shell(), names, "post", {}) == ("verify_fold",)
    assert calls[-1]["verify_fold"] is True and calls[-1]["store_fold"] is False
    assert len(warnings) == 1 and gen_levers.STORE_FOLD_VALIDATED_ENV in warnings[0]
    assert (
        gen_levers.install_step_folds(shell(), names, "load", {}) == () and len(warnings) == 1
    )  # "post" only
    n = len(calls)
    assert (
        gen_levers.install_step_folds(shell(), ("store_fold",), "post", {}) == ()
        and len(calls) == n
    )
    validated = {gen_levers.STORE_FOLD_VALIDATED_ENV: "1"}
    assert gen_levers.install_step_folds(shell(), names, "post", validated) == names
    assert calls[-1]["store_fold"] is True and len(warnings) == 2


def test_aligned_mode_notes_are_log_only(monkeypatch):
    """The aligned speculative mode (TRTLLM drafter, rejection sampling): the dense-arena and
    greedy-only levers are named inert in one WARNING; nothing else changes."""
    warnings = []
    monkeypatch.setattr(
        gen_levers.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg))
    )
    names = (
        "drafter_arena_inplace",
        "verify_fold",
        "store_fold",
        "path_walk_tail",
        "drafter_topk_fused",
        "drafter_logit_fold",
        "drafter_ctx_hoist",
    )
    vanilla = SimpleNamespace(attention_backend="VANILLA", use_rejection_sampling=False)
    assert gen_levers.aligned_mode_notes(vanilla, names) == () and warnings == []
    assert gen_levers.aligned_mode_notes(None, names) == () and warnings == []
    trtllm = SimpleNamespace(attention_backend="TRTLLM", use_rejection_sampling=False)
    assert gen_levers.aligned_mode_notes(trtllm, names) == (
        "drafter_arena_inplace",
        "verify_fold",
        "store_fold",
    )
    rs = SimpleNamespace(attention_backend="VANILLA", use_rejection_sampling=True)
    assert gen_levers.aligned_mode_notes(rs, names) == (
        "verify_fold",
        "store_fold",
        "path_walk_tail",
    )
    aligned = SimpleNamespace(attention_backend="TRTLLM", use_rejection_sampling=True)
    assert gen_levers.aligned_mode_notes(aligned, names) == names[:4]
    assert len(warnings) == 3
