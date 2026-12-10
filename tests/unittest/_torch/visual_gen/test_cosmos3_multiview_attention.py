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
"""Cosmos3 multiview decomposed attention (CPU; the CUDA kernel tests skip without a GPU).

The plan's same-view and cross-view passes are checked against a dense
``[N_gen, N_captions + N_gen]`` mask built independently from the reference multiview mask
rule: a generation query reads, within its sample, the
caption of its own camera; a sensor (target) query reads every sensor key of its own camera
and the sensor keys of other cameras whose capture-time offset lies in the cross-view window
(with a 1e-4 tolerance on both bounds, float32 capture times); a sensor query reads its own
camera's control keys; a control query reads its own camera's control keys, and its own
camera's sensor keys when ``control_attends_sensor``.
"""

import itertools
import math
import types

import pytest
import torch
import torch.nn.functional as F
from feature_parity_test_utils import RELAXED, assert_feature_parity

from tensorrt_llm._torch.visual_gen.attention.backends.parallel import UlyssesAttention
from tensorrt_llm._torch.visual_gen.attention.backends.utils import create_attention
from tensorrt_llm._torch.visual_gen.config import create_attention_metadata_state
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    CROSS_VIEW_WINDOW_EPS,
    LSE_BACKEND_LAYOUTS,
    AttentionWithLse,
    Cosmos3MultiviewAttentionPlan,
    attention_with_lse,
    backend_attention_with_lse,
    build_multiview_attention_plan,
    cross_view_frame_window,
    flatten_per_view_captions,
    merge_attention_outputs,
    multiview_attention,
    multiview_attention_local_heads,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
    camera_major_frames,
    multiview_latent_shape,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    Cosmos3VFMTransformer,
    compute_mrope_position_ids_vision,
    multiview_attention_kernel,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import AttentionConfig

pytestmark = [pytest.mark.cosmos3]

SECONDS_PER_FRAME = 4 / 30  # temporal compression 4 at 30 fps
WINDOW = (-0.4, 0.0)
# The dense references' own window tolerance, so that they do not follow a change of the
# production constant (pinned by test_cross_view_window_eps_is_pinned).
_WINDOW_EPS = 1e-4


# ---------------------------------------------------------------------------
# Dense reference
# ---------------------------------------------------------------------------


def _dense_mask(
    *,
    num_views,
    frames,
    patches,
    num_controls,
    caption_lens,
    seconds_per_frame=SECONDS_PER_FRAME,
    bounds=WINDOW,
    control_attends_sensor=True,
):
    """``[N_gen, N_captions + N_gen]`` bool from per-token fields and the pair rule."""
    view, frame, control = [], [], []
    for item in range(num_controls + 1):
        for v in range(num_views):
            for f in range(frames):
                view += [v] * patches
                frame += [f] * patches
                control += [item < num_controls] * patches
    q_view = torch.tensor(view)
    q_frame = torch.tensor(frame)
    q_control = torch.tensor(control)
    q_time = q_frame.to(torch.float32) * seconds_per_frame

    caption_view = torch.cat(
        [torch.full((length,), v, dtype=torch.long) for v, length in enumerate(caption_lens)]
    )
    num_captions = caption_view.numel()
    k_view = torch.cat([caption_view, q_view])
    k_control = torch.cat([torch.zeros(num_captions, dtype=torch.bool), q_control])
    k_und = torch.cat(
        [torch.ones(num_captions, dtype=torch.bool), torch.zeros(q_view.numel(), dtype=torch.bool)]
    )
    k_time = torch.cat([torch.zeros(num_captions), q_time])

    same_view = q_view[:, None] == k_view[None, :]
    qc = q_control[:, None]
    kc = k_control[None, :]
    ku = k_und[None, :]
    offset = k_time[None, :] - q_time[:, None]
    lower = torch.tensor(bounds[0] - _WINDOW_EPS, dtype=torch.float32)
    upper = torch.tensor(bounds[1] + _WINDOW_EPS, dtype=torch.float32)
    in_window = (offset >= lower) & (offset <= upper)

    gen_to_und = ku & same_view
    sensor_to_sensor = ~qc & ~kc & ~ku & (same_view | in_window)
    sensor_to_control = ~qc & kc & same_view
    control_to_control = qc & kc & same_view
    control_to_sensor = control_attends_sensor & qc & ~kc & ~ku & same_view
    return (
        gen_to_und | sensor_to_sensor | sensor_to_control | control_to_control | control_to_sensor
    )


@pytest.mark.cpu_only
def test_cross_view_window_eps_is_pinned():
    assert CROSS_VIEW_WINDOW_EPS == _WINDOW_EPS


def _plan(device=torch.device("cpu"), **layout):
    return build_multiview_attention_plan(
        num_views=layout["num_views"],
        frames_per_view=layout["frames"],
        tokens_per_frame=layout["patches"],
        num_control_items=layout["num_controls"],
        caption_lens=layout["caption_lens"],
        seconds_per_frame=layout.get("seconds_per_frame", SECONDS_PER_FRAME),
        cross_view_window_bounds=layout.get("bounds", WINDOW),
        control_attends_sensor=layout.get("control_attends_sensor", True),
        device=device,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("control_attends_sensor", [True, False])
def test_plan_is_checked_on_the_host_before_it_is_copied_to_the_device(control_attends_sensor):
    # A meta tensor cannot be read back, so a plan built for the meta device proves the
    # coverage checks run on the host indices and nothing is copied back from the device.
    layout = dict(
        num_views=3,
        frames=4,
        patches=2,
        num_controls=1,
        caption_lens=[3, 2, 4],
        control_attends_sensor=control_attends_sensor,
    )
    host = _plan(**layout)
    meta = _plan(device=torch.device("meta"), **layout)
    assert len(meta.same_view_groups) == len(host.same_view_groups)
    assert len(meta.cross_view_groups) == len(host.cross_view_groups) > 0
    for got, want in zip(meta.groups, host.groups):
        assert got.query_index.device.type == "meta" and got.key_index.device.type == "meta"
        assert got.query_index.shape == want.query_index.shape
        assert got.key_index.shape == want.key_index.shape


def _gathered_key_rows(plan):
    """Key (and value) rows gathered by one forward of the plan, over all calls."""
    return sum(group.key_index.numel() for group in plan.groups)


def _plan_mask(plan):
    """Key sets of the plan as a dense bool mask, failing on a repeated key or query.

    Every query must be in exactly one same-view block and at most one cross-view block, and
    no key may reach a query through both passes (the log-sum-exp merge would count it twice).
    """
    num_keys = plan.num_caption_tokens + plan.num_gen_tokens
    mask = torch.zeros(plan.num_gen_tokens, num_keys, dtype=torch.bool)
    for groups, lowest, highest in (
        (plan.same_view_groups, 1, 1),
        (plan.cross_view_groups, 0, 1),
    ):
        seen = torch.zeros(plan.num_gen_tokens, dtype=torch.long)
        for group in groups:
            for queries, keys in zip(group.query_index, group.key_index, strict=True):
                assert keys.unique().numel() == keys.numel(), "a key is read twice"
                # index_add_ counts a query repeated within one block once per repeat.
                flat = queries.flatten().to(device="cpu", dtype=torch.long)
                seen.index_add_(0, flat, torch.ones_like(flat))
                assert not mask[queries[:, None], keys[None, :]].any(), "a key is in both passes"
                mask[queries[:, None], keys[None, :]] = True
        assert bool((seen >= lowest).all() and (seen <= highest).all()), "query coverage"
    return mask


_LAYOUTS = [
    dict(num_views=3, frames=6, patches=2, num_controls=1, caption_lens=(3, 5, 4)),
    dict(num_views=3, frames=16, patches=1, num_controls=1, caption_lens=(2, 2, 7)),
    dict(num_views=2, frames=5, patches=3, num_controls=0, caption_lens=(1, 4)),
    dict(num_views=3, frames=1, patches=2, num_controls=2, caption_lens=(3, 1, 2)),
    dict(num_views=4, frames=4, patches=1, num_controls=1, caption_lens=(1, 2, 3, 4)),
    dict(num_views=1, frames=4, patches=2, num_controls=1, caption_lens=(5,)),
    dict(
        num_views=3,
        frames=6,
        patches=2,
        num_controls=1,
        caption_lens=(3, 5, 4),
        control_attends_sensor=False,
    ),
    # Seven cameras.
    dict(num_views=7, frames=6, patches=2, num_controls=1, caption_lens=(3, 1, 4, 1, 5, 2, 6)),
    # A padded grid: a 3 x 5 latent (odd rows like 720p's 45) padded to 2 x 3 patches.
    dict(num_views=3, frames=6, patches=2 * 3, num_controls=1, caption_lens=(3, 5, 4)),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_key_sets_equal_the_dense_reference_mask(layout):
    plan = _plan(**layout)
    expected = _dense_mask(**layout)
    actual = _plan_mask(plan)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def _attend_fp64(q, k, v):
    """Unmasked attention in float64 with its LSE, written independently of the module."""
    groups = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(groups, dim=2).double()
    v = v.repeat_interleave(groups, dim=2).double()
    scores = torch.einsum("bqhd,bkhd->bhqk", q.double(), k) / math.sqrt(q.shape[-1])
    lse = scores.logsumexp(dim=-1)  # [B, H, Nq]
    out = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v)
    return out.to(q.dtype), lse.transpose(1, 2)


def _random_qkv(num_gen, num_captions, heads=4, kv_heads=2, dim=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(1, num_gen, heads, dim, generator=gen)
    k = torch.randn(1, num_gen, kv_heads, dim, generator=gen)
    v = torch.randn(1, num_gen, kv_heads, dim, generator=gen)
    kc = torch.randn(1, num_captions, kv_heads, dim, generator=gen)
    vc = torch.randn(1, num_captions, kv_heads, dim, generator=gen)
    return q, k, v, kc, vc


def _dense_attention(q, k, v, kc, vc, mask):
    """Masked attention over ``[captions | gen]`` in float64, ``[1, N_gen, H*D]``."""
    keys = torch.cat([kc, k], dim=1)[0].double()
    values = torch.cat([vc, v], dim=1)[0].double()
    groups = q.shape[2] // keys.shape[1]
    keys = keys.repeat_interleave(groups, dim=1)
    values = values.repeat_interleave(groups, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q[0].double(), keys) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask[None], float("-inf"))
    out = torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), values)
    return out.flatten(1).unsqueeze(0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_outputs_equal_dense_masked_attention(layout):
    """The merged passes in float64 equal float64 masked attention to rounding."""
    plan = _plan(**layout)
    q, k, v, kc, vc = (
        x.double() for x in _random_qkv(plan.num_gen_tokens, plan.num_caption_tokens)
    )
    out = multiview_attention(q, k, v, kc, vc, plan, _attend_fp64)
    expected = _dense_attention(q, k, v, kc, vc, _dense_mask(**layout))
    torch.testing.assert_close(out, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_default_kernel_float32_matches_the_float64_dense_reference(layout):
    """The module's own LSE attention + merge in float32 vs float64 masked attention."""
    plan = _plan(**layout)
    q, k, v, kc, vc = _random_qkv(plan.num_gen_tokens, plan.num_caption_tokens, seed=5)
    out = multiview_attention(q, k, v, kc, vc, plan)
    assert out.dtype == torch.float32 and out.shape == (1, plan.num_gen_tokens, 4 * 8)
    expected = _dense_attention(q, k, v, kc, vc, _dense_mask(**layout))
    torch.testing.assert_close(out.double(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu_only
def test_attention_with_lse_matches_sdpa_and_logsumexp():
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(2, 5, 4, 8, generator=gen)
    k = torch.randn(2, 7, 2, 8, generator=gen)
    v = torch.randn(2, 7, 2, 8, generator=gen)
    out, lse = attention_with_lse(q, k, v)
    k_rep, v_rep = k.repeat_interleave(2, dim=2), v.repeat_interleave(2, dim=2)
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_rep.transpose(1, 2), v_rep.transpose(1, 2)
    ).transpose(1, 2)
    scores = torch.einsum("bqhd,bkhd->bqhk", q, k_rep) / math.sqrt(8)
    assert out.shape == (2, 5, 4, 8) and lse.shape == (2, 5, 4)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, scores.logsumexp(dim=-1), atol=1e-5, rtol=1e-5)


@pytest.mark.cpu_only
def test_merge_of_two_key_sets_equals_attention_over_their_union():
    gen = torch.Generator().manual_seed(2)
    q = torch.randn(1, 6, 2, 4, generator=gen, dtype=torch.float64)
    k = torch.randn(1, 9, 2, 4, generator=gen, dtype=torch.float64)
    v = torch.randn(1, 9, 2, 4, generator=gen, dtype=torch.float64)
    out_a, lse_a = attention_with_lse(q, k[:, :4], v[:, :4])
    out_b, lse_b = attention_with_lse(q, k[:, 4:], v[:, 4:])
    union, _ = attention_with_lse(q, k, v)
    torch.testing.assert_close(
        merge_attention_outputs(out_a, lse_a, out_b, lse_b), union, atol=1e-12, rtol=1e-12
    )


@pytest.mark.cpu_only
def test_splitting_cross_view_calls_does_not_change_the_output():
    layout = dict(num_views=3, frames=6, patches=2, num_controls=1, caption_lens=(3, 5, 4))
    whole = _plan(**layout)
    split = build_multiview_attention_plan(
        num_views=3,
        frames_per_view=6,
        tokens_per_frame=2,
        num_control_items=1,
        caption_lens=(3, 5, 4),
        seconds_per_frame=SECONDS_PER_FRAME,
        cross_view_window_bounds=WINDOW,
        control_attends_sensor=True,
        device=torch.device("cpu"),
        max_keys_per_call=1,  # one block per call
    )
    assert len(split.cross_view_groups) == 3 * 6 > len(whole.cross_view_groups)
    assert all(group.query_index.shape[0] == 1 for group in split.cross_view_groups)
    assert torch.equal(_plan_mask(split), _plan_mask(whole))
    q, k, v, kc, vc = (x.double() for x in _random_qkv(whole.num_gen_tokens, 12, seed=4))
    torch.testing.assert_close(
        multiview_attention(q, k, v, kc, vc, split, _attend_fp64),
        multiview_attention(q, k, v, kc, vc, whole, _attend_fp64),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("frames", [16, 64])
@pytest.mark.parametrize("control_attends_sensor", [True, False])
def test_gathered_key_rows_grow_linearly_with_the_sequence(frames, control_attends_sensor):
    """No query block carries its camera's whole key set more than once.

    Same view gathers every generation token and caption once (twice for the control tokens
    when ``control_attends_sensor`` is off); cross view gathers, per target frame, the other
    cameras' frames in the window (at most 4 frames of the released policy). A plan that
    repeated a camera's control+target keys per frame would gather ~F times more.
    """
    views, patches, controls = 3, 390, 1
    plan = build_multiview_attention_plan(
        num_views=views,
        frames_per_view=frames,
        tokens_per_frame=patches,
        num_control_items=controls,
        caption_lens=(200, 180, 220),
        seconds_per_frame=SECONDS_PER_FRAME,
        cross_view_window_bounds=WINDOW,
        control_attends_sensor=control_attends_sensor,
        device=torch.device("cpu"),
    )
    num_gen = plan.num_gen_tokens
    num_target = num_gen // (controls + 1)
    window_frames = 4
    bound = (
        num_gen
        + plan.num_caption_tokens * (1 if control_attends_sensor else 2)
        + (0 if control_attends_sensor else num_gen - num_target)
        + (views - 1) * window_frames * num_target
    )
    assert _gathered_key_rows(plan) <= bound
    assert _gathered_key_rows(plan) <= 6 * (num_gen + plan.num_caption_tokens)
    # Largest single gather: one camera's same-view keys or one cross-view call.
    largest = max(group.key_index.numel() for group in plan.groups)
    assert largest <= num_gen + max(plan.caption_lens)


# ---------------------------------------------------------------------------
# CUDA kernels vs the float64 reference
# ---------------------------------------------------------------------------

# Checkpoint attention geometry: 32 query heads, 8 key/value heads, head_dim 128.
_HEADS, _KV_HEADS, _HEAD_DIM = 32, 8, 128

# Inputs are rounded to the kernel dtype first and the float64 reference is computed from the
# rounded values, so the tolerance covers only the kernel's own arithmetic and the rounding of
# its output. bfloat16 (8-bit significand, unit roundoff 2^-8 ~ 3.9e-3): the flash kernel rounds
# the softmax probabilities to bfloat16 before the PV product, ~a few ulp -> 2e-2. float16
# (11-bit significand, unit roundoff 2^-11 ~ 4.9e-4) -> 5e-3. The LSE is accumulated in float32
# from exactly representable products; 1e-2 absolute is loose for it but far below the O(1)
# shift a wrong scale or a wrong key/value head mapping produces. float32 (memory-efficient
# kernel, float32 accumulation): 1e-5.
_CUDA_TOLERANCES = {
    torch.bfloat16: dict(out=dict(atol=2e-2, rtol=2e-2), lse=dict(atol=1e-2, rtol=1e-3)),
    torch.float16: dict(out=dict(atol=5e-3, rtol=5e-3), lse=dict(atol=1e-2, rtol=1e-3)),
    torch.float32: dict(out=dict(atol=1e-5, rtol=1e-5), lse=dict(atol=1e-5, rtol=1e-5)),
}

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@_needs_cuda
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16-flash", "fp16-flash", "fp32-efficient"],
)
def test_cuda_attention_with_lse_matches_the_float64_reference(dtype):
    """CUDA ``attention_with_lse`` output and LSE, GQA 32/8 heads, head_dim 128, Nq != Nk.

    bfloat16/float16 take the ATen flash kernel, float32 the memory-efficient kernel (whose
    LSE query axis is padded; Nq = 45 is not a multiple of its 32-row tile). Queries are
    scaled up so the softmax is peaked and a wrong ``1/sqrt(D)`` scale moves the output.
    """
    gen = torch.Generator().manual_seed(11)
    batch, num_q, num_k = 2, 45, 77
    q = 2.0 * torch.randn(batch, num_q, _HEADS, _HEAD_DIM, generator=gen)
    k = torch.randn(batch, num_k, _KV_HEADS, _HEAD_DIM, generator=gen)
    v = torch.randn(batch, num_k, _KV_HEADS, _HEAD_DIM, generator=gen)
    q, k, v = (x.to(dtype) for x in (q, k, v))

    out, lse = attention_with_lse(*(x.cuda() for x in (q, k, v)))
    assert out.is_cuda and out.dtype == dtype and out.shape == (batch, num_q, _HEADS, _HEAD_DIM)
    assert lse.shape == (batch, num_q, _HEADS)

    expected_out, expected_lse = _attend_fp64(q.double(), k.double(), v.double())
    tol = _CUDA_TOLERANCES[dtype]
    torch.testing.assert_close(out.cpu().double(), expected_out, **tol["out"])
    torch.testing.assert_close(lse.cpu().double(), expected_lse, **tol["lse"])


_CUDA_LAYOUTS = [
    # 6 frames > the 4-frame window: frames 4 and 5 lose the earliest cross-view frames.
    dict(num_views=3, frames=6, patches=2, num_controls=1, caption_lens=(3, 5, 4)),
    dict(
        num_views=3,
        frames=6,
        patches=2,
        num_controls=1,
        caption_lens=(3, 5, 4),
        control_attends_sensor=False,
    ),
    dict(num_views=3, frames=16, patches=1, num_controls=1, caption_lens=(2, 2, 7)),
    dict(num_views=7, frames=6, patches=2, num_controls=1, caption_lens=(3, 1, 4, 1, 5, 2, 6)),
    dict(num_views=3, frames=6, patches=2 * 3, num_controls=1, caption_lens=(3, 5, 4)),
]


@_needs_cuda
@pytest.mark.parametrize("layout", _CUDA_LAYOUTS)
def test_cuda_bf16_multiview_attention_matches_the_float64_dense_reference(layout):
    """Full CUDA bfloat16 same-view + cross-view passes and LSE merge vs dense masked float64."""
    plan = _plan(device=torch.device("cuda"), **layout)
    q, k, v, kc, vc = (
        x.to(torch.bfloat16)
        for x in _random_qkv(
            plan.num_gen_tokens,
            plan.num_caption_tokens,
            heads=_HEADS,
            kv_heads=_KV_HEADS,
            dim=_HEAD_DIM,
            seed=7,
        )
    )
    q = q * 2  # exact in bfloat16; peaks the softmax as above

    out = multiview_attention(*(x.cuda() for x in (q, k, v, kc, vc)), plan)
    assert out.is_cuda and out.dtype == torch.bfloat16
    assert out.shape == (1, plan.num_gen_tokens, _HEADS * _HEAD_DIM)

    expected = _dense_attention(q, k, v, kc, vc, _dense_mask(**layout))
    torch.testing.assert_close(
        out.cpu().double(), expected, **_CUDA_TOLERANCES[torch.bfloat16]["out"]
    )


# ---------------------------------------------------------------------------
# Temporal-window boundaries
# ---------------------------------------------------------------------------


def _reference_window(frames, seconds_per_frame, bounds):
    """``[F_query, F_key]`` bool by the pair rule (dense; test sizes only)."""
    times = torch.arange(frames, dtype=torch.float32) * seconds_per_frame
    offsets = times[None, :] - times[:, None]
    lower = torch.tensor(bounds[0] - _WINDOW_EPS, dtype=torch.float32)
    upper = torch.tensor(bounds[1] + _WINDOW_EPS, dtype=torch.float32)
    return (offsets >= lower) & (offsets <= upper)


def _window(frames, seconds_per_frame, bounds):
    """:func:`cross_view_frame_window` ranges expanded to a ``[F_query, F_key]`` bool."""
    ranges = cross_view_frame_window(frames, seconds_per_frame, bounds)
    assert len(ranges) == frames
    window = torch.zeros(frames, frames, dtype=torch.bool)
    for query, (first, end) in enumerate(ranges):
        assert 0 <= first <= end <= frames, (query, first, end)
        window[query, first:end] = True
    return window


_WINDOW_FRAMES = (1, 2, 3, 4, 5, 16, 61, 64, 251)
_WINDOW_CASES = [
    (SECONDS_PER_FRAME, (-0.4, 0.0)),  # released policy
    (SECONDS_PER_FRAME, (-0.3998, 0.0)),  # just short of three frames beyond the tolerance
    (SECONDS_PER_FRAME, (-0.39995, 0.0)),  # within the tolerance of three frames
    (SECONDS_PER_FRAME, (-4 / 30, 4 / 30)),  # both bounds exactly on a frame
    (SECONDS_PER_FRAME, (-4 / 30 - 1e-4, 4 / 30 + 1e-4)),  # bounds exactly at +-eps past a frame
    (SECONDS_PER_FRAME, (0.0, 0.0)),  # only the query frame
    (SECONDS_PER_FRAME, (0.2, 0.5)),  # future-only, excludes the query frame
    (SECONDS_PER_FRAME, (-0.05, -0.02)),  # between frames: empty
    (SECONDS_PER_FRAME, (-1e9, 1e9)),  # every frame
    (1 / 30, (-0.4, 0.0)),
    (0.1, (-0.3, 0.3)),  # 0.1 is inexact in float32
    (4 / 24, (-0.5, 0.0)),
    (1e-5, (-3e-4, 0.0)),  # frames closer than the tolerance
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("seconds_per_frame,bounds", _WINDOW_CASES)
@pytest.mark.parametrize("frames", _WINDOW_FRAMES)
def test_window_ranges_equal_the_dense_pair_rule(frames, seconds_per_frame, bounds):
    expected = _reference_window(frames, seconds_per_frame, bounds)
    assert torch.equal(_window(frames, seconds_per_frame, bounds), expected)


@pytest.mark.cpu_only
def test_window_ranges_of_a_long_clip_are_the_query_frame_and_three_before():
    ranges = cross_view_frame_window(1024, SECONDS_PER_FRAME, WINDOW)
    assert ranges[0] == (0, 1) and ranges[-1] == (1020, 1024)
    assert all(end - first == min(query, 3) + 1 for query, (first, end) in enumerate(ranges))


def _reference_plan_cross_view(layout, max_keys_per_call=None):
    """Cross-view gathers by the dense-window construction (key frames from mask rows)."""
    views, frames, patches = layout["num_views"], layout["frames"], layout["patches"]
    num_controls = layout["num_controls"]
    item_len = views * frames * patches
    num_gen = (num_controls + 1) * item_len
    num_captions = sum(layout["caption_lens"])
    window = _reference_window(
        frames,
        layout.get("seconds_per_frame", SECONDS_PER_FRAME),
        layout.get("bounds", WINDOW),
    )

    def span(view, first, last):
        start = num_controls * item_len + (view * frames + first) * patches
        return torch.arange(start, start + (last - first) * patches, dtype=torch.long)

    blocks = {}
    for view in range(views):
        for frame in range(frames):
            key_frames = window[frame].nonzero(as_tuple=True)[0].tolist()
            spans = [
                span(other, key_frame, key_frame + 1)
                for other in range(views)
                if other != view
                for key_frame in key_frames
            ]
            if not spans:
                continue
            keys = torch.cat(spans) + num_captions
            query_list, key_list = blocks.setdefault(keys.numel(), ([], []))
            query_list.append(span(view, frame, frame + 1))
            key_list.append(keys)
    max_keys = num_gen if max_keys_per_call is None else max_keys_per_call
    groups = []
    for num_keys, (query_list, key_list) in blocks.items():
        per_call = max(1, max_keys // num_keys)
        for first in range(0, len(query_list), per_call):
            groups.append(
                (
                    torch.stack(query_list[first : first + per_call]),
                    torch.stack(key_list[first : first + per_call]),
                )
            )
    return groups


_PLAN_WINDOW_LAYOUTS = _LAYOUTS + [
    dict(
        num_views=3,
        frames=16,
        patches=2,
        num_controls=1,
        caption_lens=(2, 3, 4),
        bounds=(-4 / 30, 4 / 30),
    ),
    dict(
        num_views=2,
        frames=7,
        patches=1,
        num_controls=1,
        caption_lens=(1, 1),
        bounds=(-0.05, -0.02),
    ),
    dict(num_views=3, frames=61, patches=1, num_controls=1, caption_lens=(1, 1, 1)),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("max_keys_per_call", [None, 7])
@pytest.mark.parametrize("layout", _PLAN_WINDOW_LAYOUTS)
def test_plan_cross_view_gathers_equal_the_dense_window_construction(layout, max_keys_per_call):
    plan = build_multiview_attention_plan(
        num_views=layout["num_views"],
        frames_per_view=layout["frames"],
        tokens_per_frame=layout["patches"],
        num_control_items=layout["num_controls"],
        caption_lens=layout["caption_lens"],
        seconds_per_frame=layout.get("seconds_per_frame", SECONDS_PER_FRAME),
        cross_view_window_bounds=layout.get("bounds", WINDOW),
        control_attends_sensor=layout.get("control_attends_sensor", True),
        device=torch.device("cpu"),
        max_keys_per_call=max_keys_per_call,
    )
    expected = _reference_plan_cross_view(layout, max_keys_per_call)
    assert len(plan.cross_view_groups) == len(expected)
    for group, (queries, keys) in zip(plan.cross_view_groups, expected):
        assert group.query_index.dtype == queries.dtype and group.key_index.dtype == keys.dtype
        assert torch.equal(group.query_index, queries)
        assert torch.equal(group.key_index, keys)


@pytest.mark.cpu_only
def test_window_of_the_released_policy_is_the_query_frame_and_three_before():
    window = _window(16, SECONDS_PER_FRAME, WINDOW)
    for query, key in itertools.product(range(16), range(16)):
        assert bool(window[query, key]) == (query - 3 <= key <= query), (query, key)


@pytest.mark.cpu_only
def test_window_boundary_offsets():
    window = _window(16, SECONDS_PER_FRAME, WINDOW)
    # Exactly 0.4 s earlier (3 frames) is inside; 4 frames is outside.
    assert window[3, 0] and window[10, 7]
    assert not window[4, 0] and not window[10, 6]
    # Frame 0 is an ordinary key: no first-frame widening.
    assert window[0, 0] and window[2, 0] and not window[5, 0]
    # Past-only: no later frame.
    assert not window[0, 1] and not window[7, 8]


@pytest.mark.cpu_only
def test_window_tolerance_admits_keys_rounding_just_past_a_bound():
    # 3 frames of 0.1333.. s land at 0.4 s +- float32 rounding; a bound of exactly 0.4 s
    # must still admit them, and a bound just short of 3 frames by more than 1e-4 must not.
    assert _window(4, SECONDS_PER_FRAME, (-0.4, 0.0))[3, 0]
    assert not _window(4, SECONDS_PER_FRAME, (-0.3998, 0.0))[3, 0]
    assert _window(4, SECONDS_PER_FRAME, (-0.39995, 0.0))[3, 0]


@pytest.mark.cpu_only
def test_cross_view_keys_follow_the_window_at_the_token_level():
    layout = dict(num_views=3, frames=6, patches=1, num_controls=1, caption_lens=(1, 1, 1))
    mask = _plan_mask(_plan(**layout))
    captions, frames = 3, 6
    item = 3 * frames

    def gen(item_index, view, frame):
        return item_index * item + view * frames + frame

    query = gen(1, 0, 4)  # target, camera 0, frame 4
    for other, key_frame in itertools.product((1, 2), range(frames)):
        expected = 1 <= key_frame <= 4
        assert bool(mask[query, captions + gen(1, other, key_frame)]) == expected
        # Other cameras' controls are never read.
        assert not mask[query, captions + gen(0, other, key_frame)]
    # Own camera: every frame of control and target; own caption only.
    assert all(mask[query, captions + gen(i, 0, f)] for i in (0, 1) for f in range(frames))
    assert mask[query, :captions].tolist() == [True, False, False]
    # A control query reads no other camera.
    control_query = gen(0, 1, 2)
    assert not any(
        mask[control_query, captions + gen(i, w, f)]
        for i in (0, 1)
        for w in (0, 2)
        for f in range(frames)
    )


@pytest.mark.cpu_only
def test_single_camera_plan_is_full_attention_over_caption_control_and_target():
    plan = _plan(num_views=1, frames=4, patches=2, num_controls=1, caption_lens=(5,))
    assert torch.equal(_plan_mask(plan), torch.ones(16, 21, dtype=torch.bool))
    # One same-view call, no cross-view pass; same key order as the single-camera transfer
    # path: [caption | control | target].
    assert plan.cross_view_groups == ()
    (group,) = plan.same_view_groups
    assert torch.equal(group.query_index, torch.arange(16)[None])
    assert torch.equal(group.key_index, torch.arange(21)[None])


# ---------------------------------------------------------------------------
# Reordering cameras
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_reordering_cameras_permutes_the_key_sets():
    lens = (3, 5, 4)
    order = (2, 0, 1)
    layout = dict(num_views=3, frames=4, patches=2, num_controls=1)
    base = _plan_mask(_plan(caption_lens=lens, **layout))
    moved = _plan_mask(_plan(caption_lens=tuple(lens[i] for i in order), **layout))

    block = 4 * 2  # tokens of one camera in one item
    perm_gen = torch.tensor(
        [
            index
            for item in range(2)
            for view in order
            for index in range((item * 3 + view) * block, (item * 3 + view + 1) * block)
        ]
    )
    starts = [0, 3, 8]
    caption_perm = torch.cat([torch.arange(starts[v], starts[v] + lens[v]) for v in order])
    perm_keys = torch.cat([caption_perm, perm_gen + 12])
    assert torch.equal(moved, base[perm_gen][:, perm_keys])


# ---------------------------------------------------------------------------
# Validation and helpers
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(caption_lens=(3, 4)), "one caption per camera"),
        (dict(caption_lens=(3, 0, 4)), "non-empty caption"),
        (dict(frames=0), "must be positive"),
        (dict(num_controls=-1), "num_control_items"),
    ],
)
def test_invalid_layout_raises(overrides, match):
    layout = dict(num_views=3, frames=2, patches=1, num_controls=1, caption_lens=(3, 4, 5))
    layout.update(overrides)
    with pytest.raises(ValueError, match=match):
        _plan(**layout)


@pytest.mark.cpu_only
def test_flatten_per_view_captions_keeps_real_tokens_in_camera_order():
    rows = torch.arange(3 * 4).view(3, 4, 1)
    flat = flatten_per_view_captions(rows, [2, 4, 1])
    assert flat.shape == (1, 7, 1)
    assert flat.flatten().tolist() == [0, 1, 4, 5, 6, 7, 8]


# ---------------------------------------------------------------------------
# Ulysses: N ranks simulated in one process
# ---------------------------------------------------------------------------


def _a2a_sequence_to_heads(shards):
    """``all_to_all_4d(scatter_dim=2, gather_dim=1)`` over the ranks' ``[1, L, H, D]`` shards."""
    world = len(shards)
    return [torch.cat([s.chunk(world, dim=2)[r] for s in shards], dim=1) for r in range(world)]


def _a2a_heads_to_sequence(parts):
    """``all_to_all_4d(scatter_dim=1, gather_dim=2)`` over the ranks' ``[1, P*L, H/P, D]``."""
    world = len(parts)
    return [torch.cat([p.chunk(world, dim=1)[r] for p in parts], dim=2) for r in range(world)]


def _simulated_ulysses_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    plan: Cosmos3MultiviewAttentionPlan,
    world_size: int,
    pad_seed: int | None = None,
    caption_rank_shift: int = 0,
    attend: AttentionWithLse = attention_with_lse,
) -> torch.Tensor:
    """Pad -> shard -> all-to-all -> per-rank heads -> inverse all-to-all -> gather -> unpad.

    Padding rows get random values (``pad_seed``), so a padding row read as a key would
    change the output. A nonzero ``caption_rank_shift`` makes rank ``r`` use the caption
    K/V heads of rank ``(r + shift) % P``, a deliberate sharding bug for negative controls.
    """
    num_gen = q.shape[1]
    pad = -num_gen % world_size
    gen = torch.Generator().manual_seed(0 if pad_seed is None else pad_seed)

    def padded(x):
        rows = torch.randn(1, pad, *x.shape[2:], generator=gen, dtype=x.dtype).to(x.device)
        return torch.cat([x, rows], dim=1)

    shards = [padded(x).chunk(world_size, dim=1) for x in (q, k, v)]
    full = [_a2a_sequence_to_heads(list(s)) for s in shards]
    outs = [
        multiview_attention_local_heads(
            full[0][rank],
            full[1][rank],
            full[2][rank],
            kc,
            vc,
            plan,
            # The rank only selects the caption K/V head block.
            rank=(rank + caption_rank_shift) % world_size,
            world_size=world_size,
            attend=attend,
        )
        for rank in range(world_size)
    ]
    for out in outs:
        assert out.shape[1] == num_gen + pad
        assert torch.count_nonzero(out[:, num_gen:]) == 0, "padding rows must stay zero"
    local = _a2a_heads_to_sequence(outs)
    return torch.cat(local, dim=1)[:, :num_gen].flatten(-2)


_ULYSSES_LAYOUTS = [
    # 72 tokens: no padding for 2, 4 and 8 ranks.
    dict(num_views=3, frames=6, patches=2, num_controls=1, caption_lens=(3, 5, 4)),
    # 30 tokens: padded for 4 and 8 ranks.
    dict(num_views=3, frames=5, patches=1, num_controls=1, caption_lens=(2, 6, 3)),
    dict(
        num_views=3,
        frames=5,
        patches=1,
        num_controls=1,
        caption_lens=(2, 6, 3),
        control_attends_sensor=False,
    ),
]
# Simulated Ulysses ranks of the round-trip tests.
_ULYSSES_WORLD_SIZES = (2, 4, 8)


# The round trip compares sharded and unsharded attention in float64 on CPU, where only
# the summation order differs; 1e-12 leaves wide headroom over float64 rounding. The
# negative control below checks that a wrong caption head block exceeds this tolerance.
_ULYSSES_CPU_RTOL = 1e-12
_ULYSSES_CPU_ATOL = 1e-12


def _ulysses_inputs(layout):
    """32 query / 8 KV heads as in the checkpoint, in float64."""
    plan = _plan(**layout)
    qkv = _random_qkv(
        plan.num_gen_tokens, plan.num_caption_tokens, heads=32, kv_heads=8, dim=4, seed=11
    )
    return plan, tuple(t.double() for t in qkv)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", _ULYSSES_WORLD_SIZES)
@pytest.mark.parametrize("layout", _ULYSSES_LAYOUTS)
def test_ulysses_round_trip_equals_unsharded_attention(layout, world_size) -> None:
    """Sharded attention equals unsharded attention up to float64 rounding on CPU.

    Parity of the real multi-GPU Ulysses path with single-GPU is covered, within the
    multi-GPU test's tolerance, by the multi-GPU Ulysses test.
    """
    plan, (q, k, v, kc, vc) = _ulysses_inputs(layout)
    expected = multiview_attention(q, k, v, kc, vc, plan)
    actual = _simulated_ulysses_attention(q, k, v, kc, vc, plan, world_size, pad_seed=3)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=_ULYSSES_CPU_RTOL, atol=_ULYSSES_CPU_ATOL)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", _ULYSSES_WORLD_SIZES)
@pytest.mark.parametrize("layout", _ULYSSES_LAYOUTS)
def test_ulysses_round_trip_tolerance_catches_a_wrong_caption_head_block(
    layout, world_size
) -> None:
    """Negative control: caption K/V heads of the wrong rank fail the round-trip tolerance."""
    plan, (q, k, v, kc, vc) = _ulysses_inputs(layout)
    expected = multiview_attention(q, k, v, kc, vc, plan)
    actual = _simulated_ulysses_attention(
        q, k, v, kc, vc, plan, world_size, pad_seed=3, caption_rank_shift=1
    )
    assert actual.shape == expected.shape
    # Finite, so the mismatch below is the wrong heads and not a NaN or Inf.
    assert torch.isfinite(actual).all()
    with pytest.raises(AssertionError, match="Tensor-likes are not close"):
        torch.testing.assert_close(actual, expected, rtol=_ULYSSES_CPU_RTOL, atol=_ULYSSES_CPU_ATOL)


@pytest.mark.cpu_only
def test_ulysses_padding_case_is_exercised() -> None:
    """The Ulysses layouts x world sizes include padded and unpadded sequences."""
    padded = [
        _plan(**layout).num_gen_tokens % world_size != 0
        for layout in _ULYSSES_LAYOUTS
        for world_size in _ULYSSES_WORLD_SIZES
    ]
    assert any(padded) and not all(padded)


@pytest.mark.cpu_only
def test_ulysses_local_heads_rejects_head_sliced_captions() -> None:
    plan = _plan(**_ULYSSES_LAYOUTS[0])
    q, k, v, kc, vc = _random_qkv(plan.num_gen_tokens, plan.num_caption_tokens, heads=8, kv_heads=4)
    with pytest.raises(ValueError, match="all 8 key/value heads"):
        multiview_attention_local_heads(
            q[:, :, :4], k[:, :, :2], v[:, :, :2], kc, vc, plan, rank=0, world_size=4
        )


@pytest.mark.cpu_only
def test_ulysses_local_heads_rejects_a_short_sequence() -> None:
    plan = _plan(**_ULYSSES_LAYOUTS[0])
    q, k, v, kc, vc = _random_qkv(plan.num_gen_tokens, plan.num_caption_tokens)
    with pytest.raises(ValueError, match="at least 72"):
        multiview_attention_local_heads(
            q[:, :-1], k[:, :-1], v[:, :-1], kc, vc, plan, rank=0, world_size=1
        )


# ---------------------------------------------------------------------------
# The configured attention backend
# ---------------------------------------------------------------------------


class _Fp64LseBackend:
    """Stand-in backend: float64 reference attention, LSE in ``lse_layout`` order; counts calls."""

    def __init__(self, lse_layout, returns_lse=True):
        self.lse_layout = lse_layout
        self.returns_lse = returns_lse
        self.calls = 0

    def support_lse(self):
        return self.returns_lse

    def forward_with_lse(self, q, k, v, **kwargs):
        self.calls += 1
        out, lse = _attend_fp64(q, k, v)  # lse [B, Nq, H]
        return out, (lse.transpose(1, 2).contiguous() if self.lse_layout == "BHS" else lse)


_NO_RECIPE = types.SimpleNamespace(quant_attention_config=None, sparse_attention_config=None)

_BACKEND_LAYOUTS = [
    dict(num_views=1, frames=4, patches=2, num_controls=1, caption_lens=(5,)),
    dict(num_views=3, frames=6, patches=2, num_controls=1, caption_lens=(3, 5, 4)),
    dict(
        num_views=3,
        frames=6,
        patches=2,
        num_controls=1,
        caption_lens=(3, 5, 4),
        control_attends_sensor=False,
    ),
]


@pytest.mark.cpu_only
def test_lse_backend_table_lists_the_supported_backends():
    # The backend tests below are parametrized over this table; pin its backends so that a
    # dropped backend fails here instead of silently removing its test cases.
    assert set(LSE_BACKEND_LAYOUTS) == {"FA4", "FLASHINFER", "CUDNN"}


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend_name", sorted(LSE_BACKEND_LAYOUTS))
@pytest.mark.parametrize("layout", _BACKEND_LAYOUTS)
def test_lse_backend_kernel_runs_every_pass_on_the_backend(backend_name, layout):
    """Each pass is one ``forward_with_lse`` call; either LSE axis order merges exactly."""
    plan = _plan(**layout)
    q, k, v, kc, vc = (
        x.double() for x in _random_qkv(plan.num_gen_tokens, plan.num_caption_tokens, seed=8)
    )
    backend = _Fp64LseBackend(LSE_BACKEND_LAYOUTS[backend_name])
    attend = multiview_attention_kernel(backend_name, backend, _NO_RECIPE)
    assert attend is not attention_with_lse
    out = multiview_attention(q, k, v, kc, vc, plan, attend)
    assert backend.calls == len(plan.groups)
    # Same float64 kernel through the adapter as without it: equal to the last bit.
    assert torch.equal(out, multiview_attention(q, k, v, kc, vc, plan, _attend_fp64))


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend_name", ["VANILLA", "TRTLLM", "CUTEDSL"])
def test_backends_without_lse_keep_the_default_kernel(backend_name):
    # CUTEDSL returns an LSE, but the passes are not validated on it.
    assert backend_name not in LSE_BACKEND_LAYOUTS
    assert multiview_attention_kernel(backend_name, object(), _NO_RECIPE) is attention_with_lse


@pytest.mark.cpu_only
# TRTLLM is unit-tested here directly; inside the model it is resolved to VANILLA first.
@pytest.mark.parametrize(
    "backend_name, warns", [("VANILLA", False), ("TRTLLM", True), ("CUTEDSL", True)]
)
def test_default_kernel_fallback_warns_once_unless_vanilla(monkeypatch, backend_name, warns):
    """A configured backend replaced by ATen SDPA is reported once; VANILLA is the default."""
    messages = []
    monkeypatch.setattr(logger, "_appeared_keys", set())
    monkeypatch.setattr(logger, "log", lambda severity, *msg: messages.append(" ".join(msg)))
    for _ in range(2):
        assert multiview_attention_kernel(backend_name, object(), _NO_RECIPE) is attention_with_lse
    if not warns:
        assert messages == []
        return
    assert len(messages) == 1
    assert backend_name in messages[0]
    assert all(name in messages[0] for name in LSE_BACKEND_LAYOUTS)
    assert "two or more cameras" in messages[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "recipe",
    [
        types.SimpleNamespace(quant_attention_config=object(), sparse_attention_config=None),
        types.SimpleNamespace(quant_attention_config=None, sparse_attention_config=object()),
    ],
    ids=["quantized", "sparse"],
)
def test_quantized_or_sparse_recipes_keep_the_default_kernel(recipe):
    backend = _Fp64LseBackend("BHS")
    assert multiview_attention_kernel("FA4", backend, recipe) is attention_with_lse
    assert backend.calls == 0


@pytest.mark.cpu_only
def test_ulysses_kernel_calls_the_inner_backend():
    """Under Ulysses the passes run on the backend built for the rank's heads."""
    inner = _Fp64LseBackend("BHS")
    wrapper = UlyssesAttention.__new__(UlyssesAttention)
    wrapper.inner_backend = inner
    attend = multiview_attention_kernel("CUDNN", wrapper, _NO_RECIPE)
    q, k, v = (x.double() for x in _random_qkv(6, 0)[:3])
    out, lse = attend(q, k, v)
    assert inner.calls == 1 and out.shape == q.shape and lse.shape == q.shape[:3]


@pytest.mark.cpu_only
def test_backend_attention_with_lse_rejects_a_backend_without_lse_or_a_bad_layout():
    with pytest.raises(ValueError, match="does not return the LSE"):
        backend_attention_with_lse(_Fp64LseBackend("BHS", returns_lse=False), "BHS")
    with pytest.raises(ValueError, match="unknown LSE layout"):
        backend_attention_with_lse(_Fp64LseBackend("BHS"), "HBS")


def _nhd_qkv(num_queries, heads, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return tuple(
        torch.randn(2, num_queries, heads, 8, generator=generator, dtype=torch.float64)
        for _ in range(3)
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("declared", ["BHS", "BSH"])
@pytest.mark.parametrize("returned", ["BHS", "BSH"])
def test_backend_lse_layout_is_read_from_its_shape(declared, returned):
    """With ``Nq != H`` the LSE shape decides the axis order, whatever the table declares."""
    q, k, v = _nhd_qkv(num_queries=6, heads=4)
    attend = backend_attention_with_lse(_Fp64LseBackend(returned), declared)
    out, lse = attend(q, k, v)
    ref_out, ref_lse = _attend_fp64(q, k, v)
    assert lse.shape == (2, 6, 4)
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["BHS", "BSH"])
def test_backend_lse_layout_with_as_many_queries_as_heads_follows_the_table(layout):
    """With ``Nq == H`` both orders have the same shape; the declared layout is used."""
    q, k, v = _nhd_qkv(num_queries=4, heads=4, seed=1)
    attend = backend_attention_with_lse(_Fp64LseBackend(layout), layout)
    _, lse = attend(q, k, v)
    _, ref_lse = _attend_fp64(q, k, v)
    assert torch.equal(lse, ref_lse)
    # The square LSE is not symmetric, so reading it in the other order would differ.
    assert not torch.equal(ref_lse, ref_lse.transpose(1, 2))


@pytest.mark.cpu_only
def test_cudnn_lse_with_as_many_queries_as_heads_is_transposed():
    """CuDNNAttention.forward_with_lse returns ``[B, H, Nq]``; the table must transpose it."""
    q, k, v = _nhd_qkv(num_queries=4, heads=4, seed=2)
    backend = _Fp64LseBackend("BHS")  # returns [B, H, Nq] like CuDNNAttention
    _, lse = backend_attention_with_lse(backend, LSE_BACKEND_LAYOUTS["CUDNN"])(q, k, v)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * q.shape[-1] ** -0.5
    expected = scores.logsumexp(dim=-1).transpose(1, 2)  # [B, Nq, H]
    torch.testing.assert_close(lse, expected, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(expected, expected.transpose(1, 2))


class _BadLseBackend(_Fp64LseBackend):
    def forward_with_lse(self, q, k, v, **kwargs):
        out, lse = super().forward_with_lse(q, k, v, **kwargs)
        return out, lse.unsqueeze(-1)


@pytest.mark.cpu_only
def test_backend_lse_of_another_shape_is_a_runtime_error():
    q, k, v = _nhd_qkv(num_queries=6, heads=4)
    attend = backend_attention_with_lse(_BadLseBackend("BSH"), "BSH")
    with pytest.raises(RuntimeError, match=r"LSE of shape \[2, 6, 4, 1\]"):
        attend(q, k, v)


def _require_lse_backend(name):
    """Skip on GPU architectures that backend ``name`` (of ``LSE_BACKEND_LAYOUTS``) does not
    support; fail when a backend CI provides cannot be used."""
    sm = get_sm_version()
    if name == "FA4":
        if sm < 90:
            pytest.skip(f"FA4 needs SM90 or newer, got SM{sm}")
        from tensorrt_llm._torch.visual_gen.attention.backends import flash_attn4

        if flash_attn4._flash_attn_fwd is None:
            error = flash_attn4._flash_attn_fwd_import_error
            pytest.fail(f"FlashAttention 4 is not importable: {error}")
    elif name == "CUDNN":
        from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import CuDNNAttention

        try:
            CuDNNAttention.check_library_feature(None)
        except RuntimeError as error:
            pytest.fail(f"cuDNN library too old for the attention backend: {error}")


def _configured_backend(name, heads=_HEADS, kv_heads=_KV_HEADS):
    """``(kernel, calls)``: the multiview kernel the transformer selects for VisualGen backend
    ``name`` (bfloat16, head_dim 128), and the Q shapes of its ``forward_with_lse`` calls.

    Unsupported GPU architectures skip; a backend CI provides that cannot be imported fails.
    """
    _require_lse_backend(name)
    config = AttentionConfig(backend=name)
    backend = create_attention(
        backend=name,
        layer_idx=0,
        num_heads=heads,
        head_dim=_HEAD_DIM,
        num_kv_heads=kv_heads,
        dtype=torch.bfloat16,
        attention_config=config,
        attention_metadata_state=create_attention_metadata_state(),
    )
    calls = []
    forward_with_lse = backend.forward_with_lse

    def counted_forward_with_lse(*args, **kwargs):
        calls.append(args[0].shape)
        return forward_with_lse(*args, **kwargs)

    backend.forward_with_lse = counted_forward_with_lse
    kernel = multiview_attention_kernel(name, backend, config)
    assert kernel is not attention_with_lse
    return kernel, calls


# The configured backends are flash-style kernels like the ATen flash kernel of
# ``attention_with_lse`` (bfloat16 probabilities into the PV product, float32 accumulation and
# LSE), so they take its bfloat16 tolerances above against the float64 reference.
_BF16_TOLERANCES = _CUDA_TOLERANCES[torch.bfloat16]


@_needs_cuda
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("backend_name", sorted(LSE_BACKEND_LAYOUTS))
def test_cuda_backend_kernel_output_and_natural_log_lse(backend_name, batch):
    """One call: output and ``[B, Nq, H]`` natural-log LSE vs the float64 reference.

    A log2 LSE would be off by a factor ln 2 (O(1) here), an LSE in the wrong axis order would
    fail the shape check or put every head's value on the wrong row. ``batch`` 1 and 3 are
    the same-view and stacked cross-view call shapes. FlashInfer runs batch 3 as a batched
    prefill; batch 1 is a single prefill on GPUs other than SM10x, a batched prefill on SM10x.
    """
    attend, calls = _configured_backend(backend_name)
    gen = torch.Generator().manual_seed(12)
    q = 2.0 * torch.randn(batch, 45, _HEADS, _HEAD_DIM, generator=gen)
    k = torch.randn(batch, 77, _KV_HEADS, _HEAD_DIM, generator=gen)
    v = torch.randn(batch, 77, _KV_HEADS, _HEAD_DIM, generator=gen)
    q, k, v = (x.to(torch.bfloat16) for x in (q, k, v))

    out, lse = attend(*(x.cuda() for x in (q, k, v)))
    assert len(calls) == 1
    assert out.shape == (batch, 45, _HEADS, _HEAD_DIM) and lse.shape == (batch, 45, _HEADS)
    assert lse.dtype == torch.float32
    expected_out, expected_lse = _attend_fp64(q.double(), k.double(), v.double())
    torch.testing.assert_close(out.cpu().double(), expected_out, **_BF16_TOLERANCES["out"])
    torch.testing.assert_close(lse.cpu().double(), expected_lse, **_BF16_TOLERANCES["lse"])


def _bf16_checkpoint_qkv(plan, seed):
    q, k, v, kc, vc = (
        x.to(torch.bfloat16)
        for x in _random_qkv(
            plan.num_gen_tokens,
            plan.num_caption_tokens,
            heads=_HEADS,
            kv_heads=_KV_HEADS,
            dim=_HEAD_DIM,
            seed=seed,
        )
    )
    return q * 2, k, v, kc, vc  # exact in bfloat16; peaks the softmax


@_needs_cuda
@pytest.mark.parametrize("layout", _BACKEND_LAYOUTS)
@pytest.mark.parametrize("backend_name", sorted(LSE_BACKEND_LAYOUTS))
def test_cuda_backend_multiview_attention_matches_the_float64_dense_reference(backend_name, layout):
    """Same-view + cross-view passes on the configured backend, merged, vs dense float64."""
    attend, calls = _configured_backend(backend_name)
    plan = _plan(device=torch.device("cuda"), **layout)
    q, k, v, kc, vc = _bf16_checkpoint_qkv(plan, seed=9)

    out = multiview_attention(*(x.cuda() for x in (q, k, v, kc, vc)), plan, attend)
    assert len(calls) == len(plan.groups)
    assert out.dtype == torch.bfloat16
    assert out.shape == (1, plan.num_gen_tokens, _HEADS * _HEAD_DIM)
    expected = _dense_attention(q, k, v, kc, vc, _dense_mask(**layout))
    torch.testing.assert_close(out.cpu().double(), expected, **_BF16_TOLERANCES["out"])


@_needs_cuda
@pytest.mark.parametrize(
    "layout", [_ULYSSES_LAYOUTS[0], _ULYSSES_LAYOUTS[2]], ids=["72-tokens", "30-tokens-cas-off"]
)
@pytest.mark.parametrize("backend_name", sorted(LSE_BACKEND_LAYOUTS))
def test_cuda_backend_ulysses_local_heads_match_the_float64_dense_reference(backend_name, layout):
    """Two simulated Ulysses ranks on one GPU, each on a backend built for 16/4 local heads,
    reading its own block of the replicated caption K/V heads."""
    world_size = 2
    attend, calls = _configured_backend(
        backend_name, heads=_HEADS // world_size, kv_heads=_KV_HEADS // world_size
    )
    plan = _plan(device=torch.device("cuda"), **layout)
    q, k, v, kc, vc = _bf16_checkpoint_qkv(plan, seed=10)

    out = _simulated_ulysses_attention(
        *(x.cuda() for x in (q, k, v, kc, vc)), plan, world_size, pad_seed=3, attend=attend
    )
    assert len(calls) == world_size * len(plan.groups)
    assert all(shape[2] == _HEADS // world_size for shape in calls)
    expected = _dense_attention(q, k, v, kc, vc, _dense_mask(**layout))
    torch.testing.assert_close(out.cpu().double(), expected, **_BF16_TOLERANCES["out"])


@_needs_cuda
def test_torch_compile_multiview_attention_matches_eager():
    """The decomposed multiview attention (default kernel) under torch.compile vs eager."""
    from torch._dynamo.utils import counters

    plan = _plan(device=torch.device("cuda"), **_BACKEND_LAYOUTS[1])
    args = [x.cuda() for x in _bf16_checkpoint_qkv(plan, seed=11)]
    eager = multiview_attention(*args, plan, attention_with_lse)

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(multiview_attention, dynamic=None, fullgraph=False)
    out = compiled(*args, plan, attention_with_lse)
    assert counters["stats"]["unique_graphs"] > 0, "torch.compile compiled no graph"
    assert_feature_parity(out, eager, RELAXED, msg="compiled multiview attention vs eager")


@pytest.mark.cpu_only
def test_camera_major_frames_expand_per_camera_indexes():
    assert camera_major_frames([0], 3, 48) == [0, 16, 32]
    assert camera_major_frames([0], 1, 16) == [0]
    assert camera_major_frames([], 3, 48) == []
    assert camera_major_frames([0, 20], 3, 48) == [0, 16, 32]
    with pytest.raises(ValueError, match="do not split"):
        camera_major_frames([0], 3, 47)


# ---------------------------------------------------------------------------
# mRoPE of camera-major grids
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fps,frame_positions",
    [
        (None, [7.0, 8.0]),
        # (frame / (30 / 4)) * (24 / 4) + offset: a spacing of 0.8 between latent frames.
        (30.0, [7.0, 7.8]),
    ],
)
def test_temporal_positions_wrap_per_camera(fps, frame_positions):
    common = dict(
        temporal_offset=7,
        fps=fps,
        base_fps=24.0,
        temporal_compression_factor=4,
        enable_fps_modulation=fps is not None,
    )
    wrapped, _ = compute_mrope_position_ids_vision(6, 2, 3, temporal_position_period=2, **common)
    single, _ = compute_mrope_position_ids_vision(2, 2, 3, **common)
    # Every camera's frames take the single-camera positions.
    assert torch.equal(wrapped, single.repeat(1, 3))
    frames = wrapped[0].view(6, 6)[:, 0]
    torch.testing.assert_close(frames, torch.tensor(frame_positions * 3, dtype=frames.dtype))


def _rope_owner():
    """The attributes ``Cosmos3VFMTransformer._compute_multiview_rope_freqs`` reads; the rotary
    embedding returns the position ids, so the result is the positions themselves."""
    return types.SimpleNamespace(
        unified_3d_mrope_temporal_modality_margin=2,
        base_fps=24.0,
        temporal_compression_factor=4,
        enable_fps_modulation=True,
        language_model=types.SimpleNamespace(
            rotary_emb=lambda x, position_ids: (position_ids.float(), position_ids.float())
        ),
    )


@pytest.mark.cpu_only
def test_multiview_rope_uses_the_host_caption_lengths():
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    rope = Cosmos3VFMTransformer._compute_multiview_rope_freqs
    args = (2, 4, 1, 2, 30.0, torch.device("cpu"), torch.float32)
    expected = rope(_rope_owner(), mask, *args, num_vision_items=1)
    # An all-zero mask would give zero-length captions: the given host lengths are used.
    zeros = torch.zeros_like(mask)
    host = rope(_rope_owner(), zeros, *args, num_vision_items=1, caption_lens=[3, 2])
    for got, want in zip((*host[0], *host[1]), (*expected[0], *expected[1])):
        assert torch.equal(got, want)
    with pytest.raises(ValueError, match="one caption length per camera"):
        rope(_rope_owner(), mask, *args, num_vision_items=1, caption_lens=[3])


class _StopAfterRope(Exception):
    pass


@pytest.mark.cpu_only
def test_caption_cache_hands_its_host_caption_lengths_to_the_rope():
    # The multi-camera text cache reads the caption lengths on the host once and passes them to
    # the rotary table, which then does not read them from the device mask again.
    seen = []

    def rope(*args, **kwargs):
        seen.append(kwargs.get("caption_lens"))
        raise _StopAfterRope

    owner = types.SimpleNamespace(
        multiview_attention=types.SimpleNamespace(), _compute_multiview_rope_freqs=rope
    )
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    with pytest.raises(_StopAfterRope):
        Cosmos3VFMTransformer._cache_multiview_text(
            owner,
            torch.zeros_like(mask),
            mask,
            num_views=2,
            T=4,
            Hp=1,
            Wp=2,
            fps=30.0,
            num_control_items=0,
            share_vision_temporal_positions=True,
            hidden_states=torch.zeros(1, 1),
            offload_context=None,
            timestep=torch.zeros(1),
        )
    assert seen == [[3, 2]]


@pytest.mark.cpu_only
@pytest.mark.parametrize("fps", [None, 30.0])
def test_no_period_keeps_the_positions(fps):
    kwargs = dict(
        temporal_offset=3,
        fps=fps,
        base_fps=24.0,
        temporal_compression_factor=4,
        enable_fps_modulation=fps is not None,
    )
    default, offset = compute_mrope_position_ids_vision(5, 2, 2, **kwargs)
    explicit, explicit_offset = compute_mrope_position_ids_vision(
        5, 2, 2, temporal_position_period=None, **kwargs
    )
    assert torch.equal(default, explicit) and offset == explicit_offset
    frames = default[0].view(5, 4)[:, 0]
    if fps is None:
        assert frames.tolist() == [3, 4, 5, 6, 7]
    else:
        # (frame / (30 / 4)) * (24 / 4) + offset
        torch.testing.assert_close(frames, torch.arange(5.0) / 7.5 * 6.0 + 3)


# ---------------------------------------------------------------------------
# Token counts and padded latent grids of the released rig sizes
# ---------------------------------------------------------------------------

_PATCH = 2


def _patcher(channels):
    """The transformer's patchify/unpatchify state: patch size and latent channels."""
    patcher = types.SimpleNamespace(latent_patch_size=_PATCH, latent_channel_size=channels)
    patcher._pad_to_patch_size = types.MethodType(Cosmos3VFMTransformer._pad_to_patch_size, patcher)
    return patcher


def _reference_pack(latent):
    """Reference patchify of one ``[C, T, H, W]`` latent (cosmos3_vfm_network.py:629-661):
    zero-pad bottom/right to whole patches, then ``cthpwq -> thwpqc``."""
    channels, frames, height, width = latent.shape
    padded_h = (height + _PATCH - 1) // _PATCH * _PATCH
    padded_w = (width + _PATCH - 1) // _PATCH * _PATCH
    padded = torch.zeros(channels, frames, padded_h, padded_w, dtype=latent.dtype)
    padded[:, :, :height, :width] = latent
    patches = padded.reshape(
        channels, frames, padded_h // _PATCH, _PATCH, padded_w // _PATCH, _PATCH
    )
    return torch.einsum("cthpwq->thwpqc", patches).reshape(-1, _PATCH * _PATCH * channels)


def _reference_unpack(tokens, shape):
    """Reference unpatchify (cosmos3_vfm_network.py:684-726): ``thwpqc -> cthpwq`` on the
    padded grid, then keep the top-left ``H x W``."""
    channels, frames, height, width = shape
    grid_h = (height + _PATCH - 1) // _PATCH
    grid_w = (width + _PATCH - 1) // _PATCH
    patches = tokens.reshape(frames, grid_h, grid_w, _PATCH, _PATCH, channels)
    latent = torch.einsum("thwpqc->cthpwq", patches).reshape(
        channels, frames, grid_h * _PATCH, grid_w * _PATCH
    )
    return latent[:, :, :height, :width]


# Latent H x W of the 720p buckets with an odd side (16:9, 9:16, 4:3, 3:4) and of 480p 16:9.
@pytest.mark.cpu_only
@pytest.mark.parametrize("height,width", [(45, 80), (80, 45), (52, 69), (69, 52), (30, 52)])
def test_patchify_pads_and_unpatchify_crops_like_the_reference(height, width):
    channels, frames = 3, 2
    gen = torch.Generator().manual_seed(3)
    latent = torch.randn(channels, frames, height, width, generator=gen)
    patcher = _patcher(channels)
    tokens = Cosmos3VFMTransformer.patchify(patcher, latent[None], frames, height, width)[0]
    reference = _reference_pack(latent)
    assert torch.equal(tokens, reference)
    grid_h, grid_w = -(-height // _PATCH), -(-width // _PATCH)
    assert tokens.shape == (frames * grid_h * grid_w, _PATCH * _PATCH * channels)
    # Every value a pad row or column contributes is zero, and no latent value is dropped.
    assert int((tokens != 0).sum()) == latent.numel()
    out = Cosmos3VFMTransformer.unpatchify(patcher, tokens[None], frames, height, width)[0]
    assert torch.equal(out, latent)
    # A prediction on the padded grid (nonzero pad values) is cropped to the top-left.
    prediction = torch.randn(tokens.shape, generator=gen)
    cropped = Cosmos3VFMTransformer.unpatchify(patcher, prediction[None], frames, height, width)
    assert torch.equal(cropped[0], _reference_unpack(prediction, latent.shape))


# (views, height, width, tokens per latent frame, target tokens) at 61 frames (16 latent
# frames); transfer packs a control and a target item per camera, so a sample has twice the
# target tokens. 720p 16:9 has 45 latent rows, padded to 23 patch rows.
_RIG_TOKEN_COUNTS = [
    (1, 480, 832, 390, 6_240),
    (3, 480, 832, 390, 18_720),
    (7, 480, 832, 390, 43_680),
    (11, 480, 832, 390, 68_640),
    (1, 720, 1280, 920, 14_720),
    (3, 720, 1280, 920, 44_160),
    (7, 720, 1280, 920, 103_040),
    (11, 720, 1280, 920, 161_920),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("views,height,width,per_frame,target", _RIG_TOKEN_COUNTS)
def test_token_counts_and_linear_gathers_of_the_rig_sizes(views, height, width, per_frame, target):
    _, latent_frames, latent_h, latent_w = multiview_latent_shape(views, 61, height, width)
    grid_h, grid_w, _, _ = _patcher(48)._pad_to_patch_size(latent_h, latent_w)
    assert grid_h * grid_w == per_frame
    plan = build_multiview_attention_plan(
        num_views=views,
        frames_per_view=latent_frames // views,
        tokens_per_frame=grid_h * grid_w,
        num_control_items=1,
        caption_lens=(300,) * views,
        seconds_per_frame=SECONDS_PER_FRAME,
        cross_view_window_bounds=WINDOW,
        control_attends_sensor=True,
        device=torch.device("cpu"),
    )
    assert plan.num_gen_tokens == 2 * target
    # Same view gathers every generation token and caption once; cross view gathers, per
    # target frame, at most 4 frames of every other camera. No call gathers more key rows than
    # the sample's generation tokens plus one caption.
    bound = plan.num_gen_tokens + plan.num_caption_tokens + (views - 1) * 4 * target
    assert _gathered_key_rows(plan) <= bound
    largest = max(group.key_index.numel() for group in plan.groups)
    assert largest <= plan.num_gen_tokens + max(plan.caption_lens)
