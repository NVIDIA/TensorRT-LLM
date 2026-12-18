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
    mixer: Mamba2Mixer, monkeypatch: pytest.MonkeyPatch, layout: str, entry: str = "forward_core"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run one decode step on fresh inputs (same values for every layout).

    Returns the output, the whole SSM state, zxbcdt and the x/B/C tensors that
    the state update got.
    """
    width, first = _LAYOUTS[layout]
    gen = torch.Generator(device="cuda").manual_seed(1)
    values = torch.randn(_BATCH, _D_IN_PROJ, generator=gen, device="cuda")
    conv_state = torch.randn(_SLOTS, _CONV_DIM, _D_CONV - 1, generator=gen, device="cuda")
    ssm_state = torch.randn(_SLOTS, _HEADS, _HEAD_DIM, _D_STATE, generator=gen, device="cuda")
    slots = torch.randperm(_SLOTS, generator=gen, device="cuda")[:_BATCH].int()
    zxbcdt = torch.zeros(_BATCH, width, dtype=torch.bfloat16, device="cuda")
    zxbcdt = zxbcdt[:, first : first + _D_IN_PROJ]
    zxbcdt.copy_(values)
    conv_state = conv_state.to(torch.bfloat16)
    ssm_state = ssm_state.to(torch.bfloat16)
    out = torch.zeros(_BATCH, _D_INNER, dtype=torch.bfloat16, device="cuda")

    from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2VerifyMode

    layer_cache = SimpleNamespace(
        conv=conv_state,
        temporal=ssm_state,
        mamba2_verify_mode=Mamba2VerifyMode.INTERMEDIATE,
    )
    metadata = SimpleNamespace(
        num_contexts=0,
        seq_lens=torch.ones(_BATCH, dtype=torch.int32),
        num_ctx_tokens=0,
        num_tokens=_BATCH,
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
    mixer: Mamba2Mixer, monkeypatch: pytest.MonkeyPatch
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference: the aligned layout with the x/B/C copies forced."""
    with monkeypatch.context() as m:
        m.setattr(mamba2_mixer_mod, "_flashinfer_row_views_ok", lambda *tensors: False)
        out, ssm_state, _, xbc = _run_decode(mixer, monkeypatch, "aligned")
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
@pytest.mark.parametrize("layout", ["misaligned_pointer", "misaligned_stride"])
def test_mamba2_decode_copies_misaligned_views(
    layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixer = _make_decode_mixer()
    out, ssm_state, zxbcdt, xbc = _run_decode(mixer, monkeypatch, layout)
    # The state update gets contiguous copies, not the views.
    assert all(t.is_contiguous() for t in xbc)
    assert not {t.data_ptr() for t in xbc} & set(_column_ptrs(zxbcdt))

    ref_out, ref_ssm_state = _run_decode_with_copies(mixer, monkeypatch)
    assert torch.equal(out, ref_out)
    assert torch.equal(ssm_state, ref_ssm_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("backend", "mb1_draft_len", "use_mtp_custom_op"),
    [
        pytest.param("native", 2, False, id="fixed_mtp2-native"),
        pytest.param("native", 1, False, id="shortened_draft1-native"),
        pytest.param("native", 0, False, id="shortened_draft0-native"),
        pytest.param("flashinfer", 2, False, id="fixed_mtp2-flashinfer"),
        pytest.param("flashinfer", 1, False, id="shortened_draft1-flashinfer"),
        pytest.param("flashinfer", 0, False, id="shortened_draft0-flashinfer"),
        pytest.param("native", 1, True, id="shortened_draft1-custom_op_fallback"),
    ],
)
def test_mamba2_speculative_verify_banked_shortened_draft(
    backend: str,
    mb1_draft_len: int,
    use_mtp_custom_op: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shortened dynamic draft verify on PP bank 1 must not overwrite pending bank 0 states."""
    mixer = _make_decode_mixer()
    mixer._use_mtp_custom_op = use_mtp_custom_op
    ssu_impl = (
        mamba2_mixer_mod.selective_state_update_native
        if backend == "native"
        else mamba2_mixer_mod.selective_state_update_fi
    )
    seen_cache_steps: list[int] = []
    custom_op_calls: list[int] = []

    def spy_ssu(*args: object, **kwargs: object) -> object:
        if "cache_steps" in kwargs:
            seen_cache_steps.append(int(kwargs["cache_steps"]))
        return ssu_impl(*args, **kwargs)

    monkeypatch.setattr(mixer, "selective_state_update_func", spy_ssu)
    if use_mtp_custom_op:
        custom_op_impl = mamba2_mixer_mod.selective_state_update_mtp_ssm_cache_trtllm

        def spy_custom_op(*args: object, **kwargs: object) -> object:
            custom_op_calls.append(int(args[8]))
            return custom_op_impl(*args, **kwargs)

        monkeypatch.setattr(
            mamba2_mixer_mod, "selective_state_update_mtp_ssm_cache_trtllm", spy_custom_op
        )

    max_batch, storage_steps, num_banks = 2, 3, 2
    slots = 6
    gen = torch.Generator(device="cuda").manual_seed(11)
    conv_state = torch.randn(
        slots, _CONV_DIM, _D_CONV - 1, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    ssm_state = torch.randn(
        slots, _HEADS, _HEAD_DIM, _D_STATE, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    intermediate_conv = torch.full(
        (max_batch * num_banks, storage_steps, _CONV_DIM, _D_CONV - 1),
        -7.0,
        device="cuda",
        dtype=torch.bfloat16,
    )
    intermediate_ssm = torch.full(
        (max_batch * num_banks, storage_steps, _HEADS, _HEAD_DIM, _D_STATE),
        -9.0,
        device="cuda",
        dtype=torch.bfloat16,
    )
    bank_indices = torch.arange(max_batch, dtype=torch.int32, device="cuda")

    def run_verify(
        bank_id: int,
        req_slots: list[int],
        runtime_draft_len: int,
        zxbcdt: torch.Tensor,
        *,
        conv: torch.Tensor = conv_state,
        ssm: torch.Tensor = ssm_state,
        inter_ssm: torch.Tensor = intermediate_ssm,
        inter_conv: torch.Tensor = intermediate_conv,
    ) -> torch.Tensor:
        width = runtime_draft_len + 1
        bank_indices.copy_(
            torch.arange(
                bank_id * max_batch, (bank_id + 1) * max_batch, dtype=torch.int32, device="cuda"
            )
        )
        from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2VerifyMode

        cur_cache = SimpleNamespace(
            conv=conv,
            temporal=ssm,
            mamba2_verify_mode=Mamba2VerifyMode.INTERMEDIATE,
            intermediate_conv_window=inter_conv,
            intermediate_ssm=inter_ssm,
        )
        metadata = SimpleNamespace(
            num_contexts=0,
            seq_lens=torch.full((max_batch,), width, dtype=torch.int32),
            num_ctx_tokens=0,
            num_tokens=max_batch * width,
            kv_cache_manager=SimpleNamespace(
                mamba_layer_cache=lambda layer_idx: cur_cache,
                is_speculative=lambda: True,
                get_replay_state_update_metadata=lambda: None,
                intermediate_state_indices=bank_indices,
            ),
            mamba_metadata=SimpleNamespace(
                state_indices=torch.tensor(req_slots, dtype=torch.int32, device="cuda")
            ),
        )
        spec_metadata = SimpleNamespace(
            runtime_draft_len=runtime_draft_len, is_spec_dec_dynamic_tree=False
        )
        out = torch.empty(max_batch * width, _D_INNER, dtype=torch.bfloat16, device="cuda")
        mixer.forward_core(zxbcdt, metadata, metadata.mamba_metadata, spec_metadata, out)
        torch.cuda.synchronize()
        return out

    # Microbatch 0: full MTP2 (width=3) writes bank 0 (rows 0..1, steps 0..2).
    zxbcdt_mb0 = torch.randn(
        max_batch * 3, _D_IN_PROJ, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    run_verify(0, [0, 1], 2, zxbcdt_mb0)
    before_ssm = intermediate_ssm.clone()
    before_conv = intermediate_conv.clone()
    assert not torch.equal(before_ssm[:max_batch], torch.full_like(before_ssm[:max_batch], -9.0))

    # Microbatch 1: fixed MTP2 (width=3), shortened draft1 (width=2), or width-1 (draft0).
    mb1_width = mb1_draft_len + 1
    zxbcdt_mb1 = torch.randn(
        max_batch * mb1_width, _D_IN_PROJ, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    mb1_init_conv = conv_state.clone()
    mb1_init_ssm = ssm_state.clone()
    out_mb1 = run_verify(1, [2, 3], mb1_draft_len, zxbcdt_mb1.clone())

    # Pending bank 0 states must stay bitwise intact after bank 1 runs.
    assert torch.equal(intermediate_ssm[:max_batch], before_ssm[:max_batch])
    assert torch.equal(intermediate_conv[:max_batch], before_conv[:max_batch])

    if mb1_draft_len == 0:
        # Width-1 decode has no draft tokens to reject: it updates slots [2, 3] in place
        # without touching bank 0 or bank 1 scratch buffers or slots [0, 1].
        assert seen_cache_steps == [storage_steps]
        assert torch.equal(intermediate_ssm, before_ssm)
        assert torch.equal(intermediate_conv, before_conv)
        assert torch.equal(ssm_state[:2], mb1_init_ssm[:2])
        assert torch.equal(conv_state[:2], mb1_init_conv[:2])
        assert not torch.equal(ssm_state[2:4], mb1_init_ssm[2:4])
        assert not torch.equal(conv_state[2:4], mb1_init_conv[2:4])

        # Matches standalone non-speculative single-token decode on slots [2, 3].
        from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2VerifyMode

        ref_conv = mb1_init_conv.clone()
        ref_ssm = mb1_init_ssm.clone()
        ref_cache = SimpleNamespace(
            conv=ref_conv,
            temporal=ref_ssm,
            mamba2_verify_mode=Mamba2VerifyMode.INTERMEDIATE,
        )
        ref_meta = SimpleNamespace(
            num_contexts=0,
            seq_lens=torch.ones(max_batch, dtype=torch.int32),
            num_ctx_tokens=0,
            num_tokens=max_batch,
            kv_cache_manager=SimpleNamespace(
                mamba_layer_cache=lambda layer_idx: ref_cache,
                is_speculative=lambda: False,
                intermediate_state_indices=None,
            ),
            mamba_metadata=SimpleNamespace(
                state_indices=torch.tensor([2, 3], dtype=torch.int32, device="cuda")
            ),
        )
        ref_out = torch.empty(max_batch, _D_INNER, dtype=torch.bfloat16, device="cuda")
        mixer.forward_core(zxbcdt_mb1.clone(), ref_meta, ref_meta.mamba_metadata, None, ref_out)
        torch.cuda.synchronize()
        assert torch.equal(out_mb1, ref_out)
        assert torch.equal(ssm_state, ref_ssm)
        assert torch.equal(conv_state, ref_conv)
        return

    if use_mtp_custom_op:
        # Full-width microbatch 0 uses the custom op; shortened microbatch 1 falls back to ssu_func.
        assert custom_op_calls == [storage_steps]
        assert seen_cache_steps == [storage_steps]
    else:
        assert seen_cache_steps == [storage_steps, storage_steps]
    # Only steps [0, mb1_width) of bank 1 may change.
    changed_ssm = (intermediate_ssm != before_ssm).flatten(2).any(dim=2)
    changed_conv = (intermediate_conv != before_conv).flatten(2).any(dim=2)
    expected_changed = {
        (row, step) for row in range(max_batch, max_batch * 2) for step in range(mb1_width)
    }
    assert {tuple(x) for x in changed_ssm.nonzero().tolist()} == expected_changed
    assert {tuple(x) for x in changed_conv.nonzero().tolist()} == expected_changed

    # Bank 1's written states and output match a standalone single-bank verify on bank 0.
    ref_ssm = torch.full_like(intermediate_ssm, -9.0)
    ref_conv = torch.full_like(intermediate_conv, -7.0)
    ref_out = run_verify(
        0,
        [2, 3],
        mb1_draft_len,
        zxbcdt_mb1.clone(),
        conv=mb1_init_conv,
        ssm=mb1_init_ssm,
        inter_ssm=ref_ssm,
        inter_conv=ref_conv,
    )
    assert torch.equal(out_mb1, ref_out)
    assert torch.equal(
        intermediate_ssm[max_batch : max_batch * 2, :mb1_width], ref_ssm[:max_batch, :mb1_width]
    )
    assert torch.equal(
        intermediate_conv[max_batch : max_batch * 2, :mb1_width], ref_conv[:max_batch, :mb1_width]
    )
    if use_mtp_custom_op:
        assert custom_op_calls == [storage_steps]
        assert seen_cache_steps == [storage_steps, storage_steps]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mamba2_mtp_custom_op_falls_back_when_intermediate_exceeds_int32_numel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-width custom op must fall back when banked scratch numel exceeds int32."""
    mixer = _make_decode_mixer()
    mixer._use_mtp_custom_op = True
    width = 3
    max_batch, slots = 2, 4
    gen = torch.Generator(device="cuda").manual_seed(23)
    conv_state = torch.randn(
        slots, _CONV_DIM, _D_CONV - 1, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    ssm_state = torch.randn(
        slots, _HEADS, _HEAD_DIM, _D_STATE, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    # Zero-stride expanded view simulates >2^31-1 elements without allocating GiBs on GPU.
    base_ssm = torch.zeros(
        (1, width, _HEADS, _HEAD_DIM, _D_STATE), device="cuda", dtype=torch.bfloat16
    )
    huge_rows = (torch.iinfo(torch.int32).max // base_ssm.numel()) + 2
    huge_inter_ssm = base_ssm.expand(huge_rows, width, _HEADS, _HEAD_DIM, _D_STATE)
    assert huge_inter_ssm.numel() > torch.iinfo(torch.int32).max
    inter_conv = torch.zeros(
        (max_batch, width, _CONV_DIM, _D_CONV - 1), device="cuda", dtype=torch.bfloat16
    )

    custom_op_called = False
    ssu_called = False

    def fail_custom_op(*args: object, **kwargs: object) -> object:
        nonlocal custom_op_called
        custom_op_called = True
        raise AssertionError("custom op must not run when intermediate_ssm numel > int32 max")

    def fake_ssu(*args: object, **kwargs: object) -> object:
        nonlocal ssu_called
        ssu_called = True
        return kwargs["out"]

    monkeypatch.setattr(
        mamba2_mixer_mod, "selective_state_update_mtp_ssm_cache_trtllm", fail_custom_op
    )
    monkeypatch.setattr(mixer, "selective_state_update_func", fake_ssu)

    from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2VerifyMode

    cur_cache = SimpleNamespace(
        conv=conv_state,
        temporal=ssm_state,
        mamba2_verify_mode=Mamba2VerifyMode.INTERMEDIATE,
        intermediate_conv_window=inter_conv,
        intermediate_ssm=huge_inter_ssm,
    )
    metadata = SimpleNamespace(
        num_contexts=0,
        seq_lens=torch.full((max_batch,), width, dtype=torch.int32),
        num_ctx_tokens=0,
        num_tokens=max_batch * width,
        kv_cache_manager=SimpleNamespace(
            mamba_layer_cache=lambda layer_idx: cur_cache,
            is_speculative=lambda: True,
            get_replay_state_update_metadata=lambda: None,
            intermediate_state_indices=torch.arange(max_batch, dtype=torch.int32, device="cuda"),
        ),
        mamba_metadata=SimpleNamespace(
            state_indices=torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        ),
    )
    spec_metadata = SimpleNamespace(runtime_draft_len=width - 1, is_spec_dec_dynamic_tree=False)
    zxbcdt = torch.randn(
        max_batch * width, _D_IN_PROJ, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    out = torch.empty(max_batch * width, _D_INNER, dtype=torch.bfloat16, device="cuda")
    mixer.forward_core(zxbcdt, metadata, metadata.mamba_metadata, spec_metadata, out)
    torch.cuda.synchronize()
    assert not custom_op_called
    assert ssu_called
