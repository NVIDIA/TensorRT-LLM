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

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn

mamba2_mixer_mod = pytest.importorskip("tensorrt_llm._torch.modules.mamba.mamba2_mixer")
if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.mamba.mamba2_mixer import Mamba2Mixer
else:
    Mamba2Mixer = mamba2_mixer_mod.Mamba2Mixer


def test_mamba2_mixer_post_load_weights_caches_derived_state():
    mixer = Mamba2Mixer.__new__(Mamba2Mixer)
    nn.Module.__init__(mixer)
    mixer.norm = SimpleNamespace(is_nvfp4=False)
    mixer.A = torch.tensor([1.0, 2.0])
    mixer.dt_bias = torch.tensor([3.0, 4.0])
    mixer.D = torch.tensor([5.0, 6.0])
    mixer.head_dim = 2
    mixer.d_state = 3

    mixer.post_load_weights()

    assert mixer._A_expanded.shape == (2, 2, 3)
    assert mixer._dt_bias_expanded.shape == (2, 2)
    assert mixer._D_expanded.shape == (2, 2)
    assert not hasattr(mixer, "_weights_transformed")


@pytest.mark.cpu_only
@pytest.mark.parametrize("force_dynamic", [False, True])
def test_mamba2_mixer_try_attach_nvfp4_scale_respects_dynamic_quantization(
    force_dynamic: bool,
) -> None:
    mixer = Mamba2Mixer.__new__(Mamba2Mixer)
    nn.Module.__init__(mixer)
    scale = torch.tensor([2.0], dtype=torch.float32)
    mixer.norm = SimpleNamespace(is_nvfp4=True, nvfp4_scale=None)
    mixer.out_proj = SimpleNamespace(
        has_nvfp4_activation_quantization=True,
        force_dynamic_quantization=force_dynamic,
        input_scale=scale,
        pre_quant_scale=None,
        requires_unquantized_activation=False,
    )

    mixer._try_attach_nvfp4_scale()

    if force_dynamic:
        assert mixer.norm.is_nvfp4 is False
        assert mixer.norm.nvfp4_scale is None
    else:
        assert mixer.norm.is_nvfp4 is True
        assert mixer.norm.nvfp4_scale is scale


@pytest.mark.cpu_only
@pytest.mark.parametrize("layer_type", ["M", "E"])
@pytest.mark.parametrize("force_dynamic", [False, True])
def test_nemotron_h_layer_try_attach_nvfp4_scale_respects_dynamic_quantization(
    layer_type: str, force_dynamic: bool
) -> None:
    from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHLayer

    layer = NemotronHLayer.__new__(NemotronHLayer)
    nn.Module.__init__(layer)
    scale = torch.tensor([3.0], dtype=torch.float32)
    linear = SimpleNamespace(
        has_nvfp4_activation_quantization=True,
        force_dynamic_quantization=force_dynamic,
        input_scale=scale,
        pre_quant_scale=None,
        requires_unquantized_activation=False,
    )
    layer.layer_type = layer_type
    layer.is_moe_layer = layer_type == "E"
    layer.norm = SimpleNamespace(
        is_nvfp4=True,
        nvfp4_scale=None,
        return_hp_output=layer_type == "E",
    )
    if layer_type == "M":
        layer.mixer = SimpleNamespace(in_proj=linear)
    else:
        layer.mixer = SimpleNamespace(shared_experts=SimpleNamespace(up_proj=linear))

    layer._try_attach_nvfp4_scale()

    if force_dynamic:
        assert layer.norm.is_nvfp4 is False
        assert layer.norm.return_hp_output is False
        assert layer.norm.nvfp4_scale is None
    else:
        assert layer.norm.is_nvfp4 is True
        assert layer.norm.nvfp4_scale is scale
        assert layer.norm.return_hp_output is (layer_type == "E")


# Non-MTP decode through flashinfer: 16 heads x 64, 2 groups x 128, so the x/B/C
# column views of zxbcdt start 128-byte aligned.
_BATCH, _SLOTS = 8, 20
_HEADS, _HEAD_DIM, _GROUPS, _D_STATE, _D_CONV = 16, 64, 2, 128, 4
_D_INNER = _HEADS * _HEAD_DIM
_CONV_DIM = _D_INNER + 2 * _GROUPS * _D_STATE
_D_IN_PROJ = _D_INNER + _CONV_DIM + _HEADS
# zxbcdt is a column slice of a wider buffer: (buffer row width, first column).
_LAYOUTS = {
    "aligned": (_D_IN_PROJ + 64, 0),  # padded rows, 5280-byte stride
    "misaligned_pointer": (_D_IN_PROJ + 64, 8),  # x/B/C start 16 bytes off
    "misaligned_stride": (_D_IN_PROJ + 4, 0),  # 5160-byte stride (not 16x)
}


def _make_decode_mixer() -> Mamba2Mixer:
    with torch.device("cuda"):
        mixer = Mamba2Mixer(
            d_model=256,
            d_state=_D_STATE,
            d_conv=_D_CONV,
            nheads=_HEADS,
            n_groups=_GROUPS,
            head_dim=_HEAD_DIM,
            chunk_size=128,
            layer_idx=0,
            dtype=torch.bfloat16,
        )
    gen = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for p in (mixer.conv1d.weight, mixer.conv1d.bias, mixer.D, mixer.dt_bias):
            p.copy_(torch.randn(p.shape, generator=gen, device="cuda") * 0.5)
        mixer.A.copy_(-0.5 - torch.rand(mixer.A.shape, generator=gen, device="cuda"))
    mixer.post_load_weights()
    assert mixer._use_flashinfer
    return mixer


def _column_ptrs(zxbcdt: torch.Tensor) -> list[int]:
    """Row-0 pointers of the x, B and C columns of zxbcdt."""
    cols = (_D_INNER, 2 * _D_INNER, 2 * _D_INNER + _GROUPS * _D_STATE)
    return [zxbcdt[0, col].data_ptr() for col in cols]


def _run_decode(
    mixer: Mamba2Mixer,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    entry: str = "forward_core",
    batch: int = _BATCH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run one decode step on fresh inputs (same values for every layout).

    Returns the output, the whole SSM state, zxbcdt and the x/B/C tensors that
    the state update got.
    """
    width, first = _LAYOUTS[layout]
    gen = torch.Generator(device="cuda").manual_seed(1)
    values = torch.randn(batch, _D_IN_PROJ, generator=gen, device="cuda")
    conv_state = torch.randn(_SLOTS, _CONV_DIM, _D_CONV - 1, generator=gen, device="cuda")
    ssm_state = torch.randn(_SLOTS, _HEADS, _HEAD_DIM, _D_STATE, generator=gen, device="cuda")
    slots = torch.randperm(_SLOTS, generator=gen, device="cuda")[:batch].int()
    zxbcdt = torch.zeros(batch, width, dtype=torch.bfloat16, device="cuda")
    zxbcdt = zxbcdt[:, first : first + _D_IN_PROJ]
    zxbcdt.copy_(values)
    conv_state = conv_state.to(torch.bfloat16)
    ssm_state = ssm_state.to(torch.bfloat16)
    out = torch.zeros(batch, _D_INNER, dtype=torch.bfloat16, device="cuda")

    from tensorrt_llm._torch.modules.mamba.replay_metadata import Mamba2VerifyMode

    layer_cache = SimpleNamespace(
        conv=conv_state,
        temporal=ssm_state,
        mamba2_verify_mode=Mamba2VerifyMode.INTERMEDIATE,
    )
    metadata = SimpleNamespace(
        num_contexts=0,
        seq_lens=torch.ones(batch, dtype=torch.int32),
        num_ctx_tokens=0,
        num_tokens=batch,
        kv_cache_manager=SimpleNamespace(
            mamba_layer_cache=lambda layer_idx: layer_cache,
            is_speculative=lambda: False,
            intermediate_state_indices=None,
        ),
        mamba_metadata=SimpleNamespace(state_indices=slots),
    )
    seen: list[tuple[torch.Tensor, ...]] = []
    state_update = mixer.selective_state_update_func

    def spy(
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        seen.append((x, B, C))
        return state_update(state, x, dt, A, B, C, D, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(mixer, "selective_state_update_func", spy)
        if entry == "custom_op":
            # The boundary op that torch.compile and breakable CUDA graphs use.
            m.setattr(
                mamba2_mixer_mod,
                "_extract_mamba2_extra_attrs",
                lambda layer_idx: (metadata, mixer, None),
            )
            torch.ops.trtllm.mamba2_custom_op_inplace(zxbcdt, mixer.layer_idx_str, out)
        else:
            mixer.forward_core(zxbcdt, metadata, metadata.mamba_metadata, None, out)
    torch.cuda.synchronize()
    assert len(seen) == 1
    return out, ssm_state, zxbcdt, seen[0]


def _run_decode_with_copies(
    mixer: Mamba2Mixer, monkeypatch: pytest.MonkeyPatch, batch: int = _BATCH
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference: the aligned layout with the x/B/C copies forced."""
    with monkeypatch.context() as m:
        m.setattr(mamba2_mixer_mod, "_flashinfer_row_views_ok", lambda *tensors: False)
        out, ssm_state, _, xbc = _run_decode(mixer, monkeypatch, "aligned", batch=batch)
    assert all(t.is_contiguous() for t in xbc)
    return out, ssm_state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("entry", ["forward_core", "custom_op"])
def test_mamba2_decode_passes_aligned_strided_views(
    entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixer = _make_decode_mixer()
    out, ssm_state, zxbcdt, xbc = _run_decode(mixer, monkeypatch, "aligned", entry)
    # The state update reads x/B/C in place, through the padded row stride.
    assert [t.data_ptr() for t in xbc] == _column_ptrs(zxbcdt)
    assert all(t.stride(0) == zxbcdt.stride(0) == _D_IN_PROJ + 64 for t in xbc)

    ref_out, ref_ssm_state = _run_decode_with_copies(mixer, monkeypatch)
    assert torch.equal(out, ref_out)
    assert torch.equal(ssm_state, ref_ssm_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "layout,batch",
    [
        ("misaligned_pointer", _BATCH),
        ("misaligned_stride", _BATCH),
        ("misaligned_pointer", 1),
    ],
)
def test_mamba2_decode_copies_misaligned_views(
    layout: str, batch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixer = _make_decode_mixer()
    out, ssm_state, zxbcdt, xbc = _run_decode(mixer, monkeypatch, layout, batch=batch)
    # The state update gets fresh aligned contiguous copies, even for singleton batch=1.
    assert all(t.is_contiguous() for t in xbc)
    assert all(t.data_ptr() % 16 == 0 for t in xbc)
    assert not {t.data_ptr() for t in xbc} & set(_column_ptrs(zxbcdt))

    ref_out, ref_ssm_state = _run_decode_with_copies(mixer, monkeypatch, batch=batch)
    assert torch.equal(out, ref_out)
    assert torch.equal(ssm_state, ref_ssm_state)


@pytest.mark.cpu_only
def test_mamba2_mixer_preresolves_flashinfer_ssd_behind_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "Stream", object)
    monkeypatch.setenv("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "1")

    def _build_mixer() -> Mamba2Mixer:
        return Mamba2Mixer(
            d_model=64,
            d_state=16,
            d_conv=4,
            nheads=4,
            n_groups=1,
            head_dim=16,
            chunk_size=16,
            layer_idx=0,
            dtype=torch.bfloat16,
        )

    def _fail_env() -> bool:
        raise AssertionError("resolve_flashinfer_ssd_env must not run")

    # Non-SM100 skips env resolution even when TRTLLM_USE_MAMBA_FI_SSD=1.
    monkeypatch.setenv("TRTLLM_USE_MAMBA_FI_SSD", "1")
    monkeypatch.setattr(mamba2_mixer_mod, "is_sm_100f", lambda: False)
    monkeypatch.setattr(mamba2_mixer_mod, "resolve_flashinfer_ssd_env", _fail_env)
    non_sm100_mixer = _build_mixer()
    assert non_sm100_mixer._use_flashinfer_ssd is False

    # SM100 uses the real resolver and honors both TRTLLM_USE_MAMBA_FI_SSD=0 and =1.
    from tensorrt_llm._torch.modules.mamba.ssd_combined import resolve_flashinfer_ssd_env

    monkeypatch.setattr(mamba2_mixer_mod, "is_sm_100f", lambda: True)
    monkeypatch.setattr(mamba2_mixer_mod, "resolve_flashinfer_ssd_env", resolve_flashinfer_ssd_env)
    monkeypatch.setenv("TRTLLM_USE_MAMBA_FI_SSD", "0")
    sm100_off_mixer = _build_mixer()
    assert sm100_off_mixer._use_flashinfer_ssd is False

    monkeypatch.setenv("TRTLLM_USE_MAMBA_FI_SSD", "1")
    sm100_on_mixer = _build_mixer()
    assert sm100_on_mixer._use_flashinfer_ssd is True

    captured: list[bool | None] = []
    monkeypatch.setattr(mamba2_mixer_mod, "resolve_flashinfer_ssd_env", _fail_env)
    monkeypatch.setattr(mamba2_mixer_mod, "causal_conv1d_fn", lambda *a, **kw: None)
    monkeypatch.setattr(
        mamba2_mixer_mod,
        "mamba_chunk_scan_combined",
        lambda *a, **kw: (
            captured.append(kw.get("use_flashinfer_ssd")),
            torch.zeros(1, 4, 16, 16, dtype=torch.float32),
        )[1],
    )

    conv_states = torch.zeros(2, sm100_on_mixer.tp_conv_dim, 3, dtype=torch.bfloat16)
    ssm_states = torch.zeros(2, 4, 16, 16, dtype=torch.float32)
    layer_cache = SimpleNamespace(conv=conv_states, temporal=ssm_states)
    kv_mgr = SimpleNamespace(mamba_layer_cache=lambda _idx: layer_cache)
    mamba_meta = SimpleNamespace(
        state_indices=torch.tensor([0], dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
        seq_idx=torch.zeros(1, 2, dtype=torch.int32),
        has_initial_states=torch.tensor([False]),
        use_initial_states=False,
        chunk_indices=None,
        chunk_offsets=None,
    )
    attn_meta = SimpleNamespace(
        num_contexts=1,
        seq_lens=torch.tensor([2], dtype=torch.int32),
        num_ctx_tokens=2,
        num_tokens=2,
        kv_cache_manager=kv_mgr,
    )
    d_in_proj = sm100_on_mixer.tp_d_inner + sm100_on_mixer.tp_conv_dim + sm100_on_mixer.tp_nheads
    zxbcdt = torch.zeros(2, d_in_proj, dtype=torch.bfloat16)
    out = torch.empty(2, sm100_on_mixer.tp_d_inner, dtype=torch.bfloat16)

    sm100_off_mixer.forward_core(zxbcdt, attn_meta, mamba_meta, None, out)
    sm100_on_mixer.forward_core(zxbcdt, attn_meta, mamba_meta, None, out)
    assert captured == [False, True]


@pytest.mark.cpu_only
def test_ssd_combined_selector_honors_explicit_use_flashinfer_ssd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.modules.mamba import ssd_combined as ssd_mod

    routes: list[str] = []

    def _fail() -> bool:
        raise AssertionError("hardware/env resolver must not run when use_flashinfer_ssd is set")

    monkeypatch.setattr(ssd_mod, "is_sm_100f", _fail)
    monkeypatch.setattr(ssd_mod, "resolve_flashinfer_ssd_env", _fail)
    monkeypatch.setattr(
        ssd_mod,
        "_mamba_chunk_scan_flashinfer_fwd",
        lambda *a, **kw: (routes.append("flashinfer"), torch.zeros(1))[1],
    )
    monkeypatch.setattr(
        ssd_mod,
        "_mamba_chunk_scan_combined_fwd",
        lambda *a, **kw: (routes.append("triton"), (torch.zeros(1),) * 5)[1],
    )

    # Supported tile shape: chunk_size=128, dstate=128, headdim=64.
    x_ok = torch.zeros(1, 16, 4, 64, dtype=torch.bfloat16)
    dt = torch.zeros(1, 16, 4, dtype=torch.float32)
    A = torch.zeros(4, dtype=torch.float32)
    B_ok = torch.zeros(1, 16, 1, 128, dtype=torch.bfloat16)
    C_ok = torch.zeros(1, 16, 1, 128, dtype=torch.bfloat16)

    ssd_mod.mamba_chunk_scan_combined(x_ok, dt, A, B_ok, C_ok, 128, use_flashinfer_ssd=False)
    ssd_mod.mamba_chunk_scan_combined(x_ok, dt, A, B_ok, C_ok, 128, use_flashinfer_ssd=True)
    ssd_mod.mamba_chunk_scan_combined(x_ok, dt, A, B_ok, C_ok, 128, z=x_ok, use_flashinfer_ssd=True)
    # Unsupported shape (headdim=32) falls back to Triton even when use_flashinfer_ssd=True.
    x_bad = torch.zeros(1, 16, 4, 32, dtype=torch.bfloat16)
    ssd_mod.mamba_chunk_scan_combined(x_bad, dt, A, B_ok, C_ok, 128, use_flashinfer_ssd=True)

    assert routes == ["triton", "flashinfer", "triton", "triton"]


@pytest.mark.cpu_only
def test_mamba2_mixer_verify_forwards_delta_softplus_and_rejects_tree_rounding_before_conv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.modules.mamba.replay_metadata import Mamba2VerifyMode

    monkeypatch.setattr(torch.cuda, "Stream", object)
    monkeypatch.setenv("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "1")
    monkeypatch.setattr(mamba2_mixer_mod, "is_sm_100f", lambda: False)

    mixer = Mamba2Mixer(
        d_model=64,
        d_state=16,
        d_conv=4,
        nheads=4,
        n_groups=1,
        head_dim=16,
        chunk_size=16,
        delta_softplus=False,
        layer_idx=0,
        dtype=torch.bfloat16,
    )
    mixer.post_load_weights()

    captured_verify: list[dict[str, object]] = []
    conv_calls: list[int] = []
    monkeypatch.setattr(
        mamba2_mixer_mod,
        "causal_conv1d_update_triton",
        lambda x, *a, **kw: (conv_calls.append(1), x)[1],
    )
    monkeypatch.setattr(
        mamba2_mixer_mod,
        "verify_selective_state_update",
        lambda *a, **kw: captured_verify.append(kw),
    )

    conv_states = torch.zeros(2, mixer.tp_conv_dim, 3, dtype=torch.bfloat16)
    ssm_states = torch.zeros(2, 4, 16, 16, dtype=torch.float32)
    inter_conv = torch.zeros(2, 2, mixer.tp_conv_dim, 3, dtype=torch.bfloat16)
    inter_ssm = torch.zeros(2, 2, 4, 16, 16, dtype=torch.float32)
    layer_cache = SimpleNamespace(
        conv=conv_states,
        temporal=ssm_states,
        intermediate_conv_window=inter_conv,
        intermediate_ssm=inter_ssm,
        mamba2_verify_mode=Mamba2VerifyMode.INTERMEDIATE,
        mamba_ssm_rand_seed=torch.tensor([5, 20], dtype=torch.int64),
    )
    kv_mgr = SimpleNamespace(
        mamba_layer_cache=lambda _idx: layer_cache,
        is_speculative=lambda: True,
        intermediate_state_indices=torch.tensor([0, 1], dtype=torch.int32),
    )
    mamba_meta = SimpleNamespace(state_indices=torch.tensor([0], dtype=torch.int32))
    attn_meta = SimpleNamespace(
        num_contexts=0,
        seq_lens=torch.tensor([2], dtype=torch.int32),
        num_ctx_tokens=0,
        num_tokens=2,
        kv_cache_manager=kv_mgr,
    )
    spec_meta = SimpleNamespace(runtime_draft_len=1, is_spec_dec_dynamic_tree=False)
    d_in_proj = mixer.tp_d_inner + mixer.tp_conv_dim + mixer.tp_nheads
    zxbcdt = torch.zeros(2, d_in_proj, dtype=torch.bfloat16)
    out = torch.empty(2, mixer.tp_d_inner, dtype=torch.bfloat16)

    # 1. Mixer forwards delta_softplus=False through verify_selective_state_update.
    mixer.forward_core(zxbcdt, attn_meta, mamba_meta, spec_meta, out)
    assert len(captured_verify) == 1
    assert captured_verify[0]["dt_softplus"] is False

    # 2. Dynamic-tree + stochastic rounding fails before conv1d mutates conv_states.
    conv_calls.clear()
    mixer._stochastic_rounding_for_flashinfer = True
    tree_spec = SimpleNamespace(
        runtime_draft_len=1,
        is_spec_dec_dynamic_tree=True,
        retrieve_next_token=torch.zeros(1, 2, dtype=torch.int32),
        retrieve_next_sibling=torch.zeros(1, 2, dtype=torch.int32),
    )
    with pytest.raises(NotImplementedError, match="stochastic rounding"):
        mixer.forward_core(zxbcdt, attn_meta, mamba_meta, tree_spec, out)
    assert conv_calls == []


@pytest.mark.cpu_only
def test_verify_selective_state_update_routes_verify_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.modules.mamba import selective_state_update as ssu_mod
    from tensorrt_llm._torch.modules.mamba.replay_metadata import Mamba2VerifyMode

    calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        ssu_mod,
        "replay_selective_state_update",
        lambda *a, **kw: calls.append(("replay", kw)),
    )
    monkeypatch.setattr(
        ssu_mod,
        "selective_state_update_mtp_ssm_cache_trtllm",
        lambda *a, **kw: calls.append(("mtp_custom_op", kw)),
    )
    monkeypatch.setattr(
        ssu_mod,
        "selective_state_update",
        lambda *a, **kw: calls.append(("native", kw)),
    )

    def fake_default_ssu(*args: object, **kwargs: object) -> None:
        calls.append(("default", kwargs))

    t = torch.zeros(1)
    state_batch_indices = torch.tensor([1, 2], dtype=torch.int32)
    replay_batch_indices = torch.tensor([3, 4], dtype=torch.int32)
    intermediate_state_indices = torch.tensor([5, 6], dtype=torch.int32)
    replay_n_writes = torch.tensor([2, 1], dtype=torch.int32)
    replay_work_items = torch.tensor([7, 8], dtype=torch.int32)
    layer_cache = SimpleNamespace(
        old_x=t,
        old_B=t,
        old_dt=t,
        old_dA_cumsum=t,
        cache_buf_idx=t,
        prev_num_accepted_tokens=t,
    )
    base_kwargs = dict(
        dt_bias=t,
        dt_softplus=True,
        state_batch_indices=state_batch_indices,
        out=t,
        selective_state_update_func=fake_default_ssu,
        intermediate_states_buffer=t,
        cache_steps=3,
        intermediate_state_indices=intermediate_state_indices,
    )

    # 1. REPLAY mode uses replay kernel and increments persistent int64 Philox seed buffer.
    seed = torch.tensor([5, 20], dtype=torch.int64)
    ssu_mod.verify_selective_state_update(
        Mamba2VerifyMode.REPLAY,
        t,
        t,
        t,
        t,
        t,
        t,
        t,
        use_stochastic_rounding=True,
        rand_seed=seed,
        philox_rounds=10,
        layer_cache=layer_cache,
        replay_batch_indices=replay_batch_indices,
        replay_n_writes=replay_n_writes,
        replay_work_items=replay_work_items,
        **base_kwargs,
    )
    assert seed.tolist() == [6, 21]
    assert calls[-1][0] == "replay"
    assert calls[-1][1]["state_batch_indices"] is state_batch_indices
    assert calls[-1][1]["replay_batch_indices"] is replay_batch_indices
    assert calls[-1][1]["n_writes"] is replay_n_writes
    assert calls[-1][1]["replay_work_items"] is replay_work_items
    replay_seed = calls[-1][1]["rand_seed"]
    assert isinstance(replay_seed, torch.Tensor)
    assert replay_seed.shape == (1,) and replay_seed.dtype == torch.int64
    assert replay_seed.data_ptr() == seed.data_ptr() and replay_seed.item() == 6

    # 2. INTERMEDIATE with MTP custom op (no stochastic rounding).
    ssu_mod.verify_selective_state_update(
        Mamba2VerifyMode.INTERMEDIATE,
        t,
        t,
        t,
        t,
        t,
        t,
        t,
        use_mtp_custom_op=True,
        **base_kwargs,
    )
    assert calls[-1][0] == "mtp_custom_op"
    assert calls[-1][1]["disable_state_update"] is True
    assert calls[-1][1]["state_batch_indices"] is state_batch_indices
    assert calls[-1][1]["intermediate_state_indices"] is intermediate_state_indices

    # 3. INTERMEDIATE dynamic tree routes to native Triton with retrieve_parent_token.
    parent_tok = torch.tensor([[0, 0, 1]], dtype=torch.int32)
    ssu_mod.verify_selective_state_update(
        Mamba2VerifyMode.INTERMEDIATE,
        t,
        t,
        t,
        t,
        t,
        t,
        t,
        is_dyn_tree=True,
        retrieve_parent_token=parent_tok,
        **{**base_kwargs, "dt_softplus": False},
    )
    assert calls[-1][0] == "native"
    assert calls[-1][1]["retrieve_parent_token"] is parent_tok
    assert calls[-1][1]["dt_softplus"] is False
    assert calls[-1][1]["disable_state_update"] is True
    assert calls[-1][1]["state_batch_indices"] is state_batch_indices
    assert calls[-1][1]["intermediate_state_indices"] is intermediate_state_indices

    # Invalid mode/flag combinations fail before advancing the Philox seed or invoking kernels.
    calls_before_errors = len(calls)
    with pytest.raises(ValueError, match="retrieve_parent_token"):
        ssu_mod.verify_selective_state_update(
            Mamba2VerifyMode.INTERMEDIATE,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            is_dyn_tree=True,
            retrieve_parent_token=None,
            **base_kwargs,
        )
    with pytest.raises(NotImplementedError, match="stochastic rounding"):
        ssu_mod.verify_selective_state_update(
            Mamba2VerifyMode.INTERMEDIATE,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            is_dyn_tree=True,
            use_stochastic_rounding=True,
            rand_seed=seed,
            retrieve_parent_token=parent_tok,
            **base_kwargs,
        )
    with pytest.raises(NotImplementedError, match="replay"):
        ssu_mod.verify_selective_state_update(
            Mamba2VerifyMode.REPLAY,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            is_dyn_tree=True,
            retrieve_parent_token=parent_tok,
            layer_cache=layer_cache,
            replay_batch_indices=replay_batch_indices,
            replay_n_writes=replay_n_writes,
            replay_work_items=replay_work_items,
            **base_kwargs,
        )
    with pytest.raises(ValueError, match="intermediate_states_buffer"):
        ssu_mod.verify_selective_state_update(
            Mamba2VerifyMode.INTERMEDIATE,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            use_stochastic_rounding=True,
            rand_seed=seed,
            **{**base_kwargs, "intermediate_states_buffer": None},
        )
    assert len(calls) == calls_before_errors
    assert seed.tolist() == [6, 21]

    # 4. INTERMEDIATE linear default uses selective_state_update_func with rounding off and on.
    ssu_mod.verify_selective_state_update(
        Mamba2VerifyMode.INTERMEDIATE,
        t,
        t,
        t,
        t,
        t,
        t,
        t,
        use_mtp_custom_op=False,
        use_stochastic_rounding=False,
        **base_kwargs,
    )
    assert calls[-1][0] == "default"
    assert calls[-1][1]["disable_state_update"] is True
    assert calls[-1][1]["state_batch_indices"] is state_batch_indices
    assert calls[-1][1]["intermediate_state_indices"] is intermediate_state_indices
    assert "rand_seed" not in calls[-1][1]

    ssu_mod.verify_selective_state_update(
        Mamba2VerifyMode.INTERMEDIATE,
        t,
        t,
        t,
        t,
        t,
        t,
        t,
        use_mtp_custom_op=True,
        use_stochastic_rounding=True,
        rand_seed=seed,
        **{**base_kwargs, "dt_softplus": False},
    )
    assert seed.tolist() == [7, 22]
    assert calls[-1][0] == "default"
    assert calls[-1][1]["disable_state_update"] is True
    assert calls[-1][1]["state_batch_indices"] is state_batch_indices
    assert calls[-1][1]["intermediate_state_indices"] is intermediate_state_indices
    assert calls[-1][1]["rand_seed"].item() == 7
    assert calls[-1][1]["dt_softplus"] is False
