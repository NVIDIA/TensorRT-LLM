# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Media projections of a sequence-sharded H3 transformer on the rows a rank owns.

Under sequence sharding a rank owns ``padded_len / P`` rows of the packed sequence. It projects
in only the media rows it owns, and projects its normed rows out before the all-gather instead
of after it. These tests run every rank's forward in one process with the partition arithmetic
of the real ``H3SequenceSharder``. Only the all-gather is emulated, by concatenating what the
ranks hand to it.

The reference is the forward of the same model on one rank, which runs the full-sequence
statements. One row of a GEMM result does not depend, mathematically, on the other rows of the
call, but a BLAS may round it differently in a smaller call. Of the rows a rank hands to the
first block, the ones it copies or zeroes are compared bit for bit with that rank's shard of the
one-rank rows, and so is every row of a rank that repeats the full-sequence call. The rows a
rank projects in a call of its own, and the outputs, are compared within that rounding.
"""

import contextlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    rank_local_projections,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    transformer as h3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3PaddingDelivery,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.sequence_sharder import (
    H3SequenceSharder,
    shard_dit_inputs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig

_TAGS = {"video": 0, "text": 1, "audio": 2}

# No blocks and no refiner layers: the tests put one recording block between embed and unembed.
_TINY_CONFIG: dict[str, object] = {
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "hidden_size": 12,
    "num_layers": 0,
    "num_refiner_layers": 0,
    "ffn_dim": 16,
    "in_channels": 2,
    "audio_in_channels": 3,
    "patch_size": (1, 1, 1),
    "text_dim": 5,
    "freq_dim": 8,
    "time_embed_hidden_dim": 12,
    "time_embed_dim": 6,
    "rope_freq_dim": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
}
# The projection widths of the released checkpoint: 96 and 32 media channels, 5376 hidden.
_RELEASED_WIDTHS: dict[str, object] = {
    "num_attention_heads": 56,
    "attention_head_dim": 96,
    "hidden_size": 5376,
    "in_channels": 96,
    "audio_in_channels": 32,
}

# (text, audio, video) rows. At 2, 4 and 8 ranks: 24 rows need no padding; 21 rows get 1, 3
# and 3 zero rows; 9 rows at 8 ranks leave one rank with text only and three with zeros only,
# the first of which starts past the sequence end by less than its row count.
_ROWS = {"whole": (5, 3, 16), "padded": (5, 3, 13), "short": (2, 2, 5)}
_CONDITION_ROWS = 2
_PROJECTIONS = ("proj_in", "audio_proj_in", "proj_out", "audio_proj_out")

# The FP32 rounding of one output value of a 12-term GEMM.
_OUTPUT_ROUNDING = {"rtol": 1e-5, "atol": 1e-5}
# An embedded media row is an FP32 GEMM row cast to BF16. Two FP32 roundings of one value cast
# to the same BF16 value or to neighbours, which are at most 2**-7 of the value apart; the
# absolute part is the FP32 rounding itself, for a value near zero.
_EMBED_ROUNDING = {"rtol": 2.0**-7, "atol": 1e-5}


def _model_config(**overrides: object) -> DiffusionModelConfig:
    return DiffusionModelConfig(
        pretrained_config=SimpleNamespace(**(_TINY_CONFIG | overrides)),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="VANILLA"),
    )


def _build_model(device: str, **overrides: object) -> h3.MiniMaxH3Transformer3DModel:
    """A transformer on one rank; the same values on every device, drawn on the CPU."""
    model = h3.MiniMaxH3Transformer3DModel(_model_config(**overrides)).to(device).eval()
    generator = torch.Generator(device="cpu").manual_seed(7)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1.0)
            else:
                values = torch.randn(parameter.shape, dtype=torch.float32, generator=generator)
                parameter.copy_((values * 0.02).to(parameter.dtype))
    return model


def _case(
    model: h3.MiniMaxH3Transformer3DModel,
    kind: str,
    rows: tuple[int, int, int],
    device: str,
    *,
    condition_rows: int = _CONDITION_ROWS,
) -> SimpleNamespace:
    """Forward inputs for one packed layout, with the request layout cached.

    ``t2va``: text, audio, video. ``fl2va``: text, conditioning video, audio, video.
    ``general``: text, video, audio, which neither contiguous layout describes.
    """
    n_text, n_audio, n_video = rows
    n_cond = condition_rows if kind == "fl2va" else 0
    order = {
        "t2va": (("text", n_text), ("audio", n_audio), ("video", n_video)),
        "fl2va": (
            ("text", n_text),
            ("video", n_cond),
            ("audio", n_audio),
            ("video", n_video - n_cond),
        ),
        "general": (("text", n_text), ("video", n_video), ("audio", n_audio)),
    }[kind]
    tags: list[int] = []
    indices: dict[str, list[int]] = {"text": [], "audio": [], "video": []}
    for source, count in order:
        indices[source] += range(len(tags), len(tags) + count)
        tags += [_TAGS[source]] * count
    sequence_length = len(tags)
    config = model.config
    generator = torch.Generator(device="cpu").manual_seed(11)
    row = torch.arange(sequence_length)
    inputs = {
        "hidden_states": torch.randn(
            1, n_video, config.in_channels * math.prod(config.patch_size), generator=generator
        ),
        "audio_hidden_states": torch.randn(
            1, n_audio, config.audio_in_channels, generator=generator
        ),
        "encoder_hidden_states": torch.randn(1, n_text, config.text_dim, generator=generator),
        "timestep": torch.tensor([1.0]),
        "conditioning_timesteps": torch.tensor([0.0, 0.75]),
        "timestep_indices": row % 2,
        "token_tags": torch.tensor(tags),
        "position_ids": torch.stack((row, row % 3, row % 5), dim=1),
        "video_indices": torch.tensor(indices["video"], dtype=torch.int64),
        "audio_indices": torch.tensor(indices["audio"], dtype=torch.int64),
        "text_indices": torch.tensor(indices["text"], dtype=torch.int64),
    }
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
    with torch.no_grad():
        static_context = model.prepare_static_context(
            inputs["encoder_hidden_states"], inputs["position_ids"]
        )
    layout_info = model.attach_layout_info(
        static_context,
        token_tags=inputs["token_tags"],
        video_indices=inputs["video_indices"],
        audio_indices=inputs["audio_indices"],
        text_indices=inputs["text_indices"],
        num_condition_video_rows=n_cond,
    )
    return SimpleNamespace(
        sequence_length=sequence_length,
        n_audio=n_audio,
        n_video=n_video,
        text_embeds=static_context.text_embeds,
        layout_info=layout_info,
        inputs=inputs
        | {"encoder_hidden_states": None, "position_ids": None, "static_context": static_context},
    )


def _mapping(size: int, rank: int) -> SimpleNamespace:
    return SimpleNamespace(
        seq_size=size, seq_rank=rank, seq_group=lambda: object(), ulysses_size=size
    )


@pytest.mark.cpu_only
def test_token_tp_sharder_keeps_padded_h3_attention_rows_and_mask() -> None:
    """The CE plan and H3's packed metadata must agree on their padded row count."""
    seq_len, tp_size, row_align = 130, 2, 64
    for rank in range(tp_size):
        begun = []
        checked = []
        tp = SimpleNamespace(
            tp_size=tp_size,
            tp_rank=rank,
            group=object(),
            row_align=row_align,
            begin=lambda batch, rows: begun.append((batch, rows)),
            check_shape_agreement=lambda batch, rows: checked.append((batch, rows)),
        )
        sharder = H3SequenceSharder(None, num_attention_heads=2, token_tp=tp)
        sharder.begin(1, seq_len)
        assert checked == [(1, seq_len)]
        assert begun == [(1, 256)]
        assert sharder.local_row_range(seq_len) == (rank * 128, (rank + 1) * 128)
        hidden = torch.randn(1, seq_len, 4)
        tags = torch.zeros(seq_len, dtype=torch.int32)
        result = shard_dit_inputs(
            hidden,
            torch.zeros(seq_len, dtype=torch.int32),
            torch.zeros(seq_len, dtype=torch.int32),
            tags,
            (torch.ones(seq_len, 4), torch.zeros(seq_len, 4)),
            sharder,
            H3PaddingDelivery.MASK,
            False,
        )
        local, _, _, rotary, mask, _, padded_tags = result
        assert local.shape == (1, 128, 4)
        assert rotary[0].shape == rotary[1].shape == (256, 4)
        assert mask.shape == (1, 256)
        assert mask[0, :seq_len].all() and not mask[0, seq_len:].any()
        assert padded_tags.shape == (256,)
        sharder.begin(1, seq_len)
        assert checked == [(1, seq_len)]
        sharder.begin_request()
        sharder.begin(1, seq_len)
        assert checked == [(1, seq_len), (1, seq_len)]
        with pytest.raises(NotImplementedError, match="batch_size=1"):
            sharder.begin(2, seq_len)
        assert checked[-1] == (2, seq_len)


class _RankSharder(H3SequenceSharder):
    """One rank of the real sharder; the all-gather returns what the test collected."""

    def __init__(self, size: int, rank: int, parts: list[torch.Tensor] | None) -> None:
        super().__init__(_mapping(size, rank), num_attention_heads=size)
        self.parts = parts
        self.sent: torch.Tensor | None = None
        self.hidden_state_shards = 0

    def shard(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        if tensor.ndim == 3:
            self.hidden_state_shards += 1
        return super().shard(tensor, dim)

    def gather(self, tensor: torch.Tensor, dim: int, *, unpad_to: int) -> torch.Tensor:
        tensor = tensor.contiguous()
        self.sent = tensor
        # First pass: nobody else's part is known yet, and the result is not looked at.
        parts = self.parts if self.parts is not None else [tensor] * self.size
        assert torch.equal(parts[self.rank], tensor)
        return torch.cat(parts, dim=dim).narrow(dim, 0, unpad_to)


class _RecordingBlock(nn.Module):
    """Stands in for the blocks: records its input, returns the rows it was given to return."""

    def __init__(self, output: torch.Tensor | None) -> None:
        super().__init__()
        self.output = output
        self.hidden_states: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        del args, kwargs
        self.hidden_states = hidden_states
        return hidden_states if self.output is None else self.output


@dataclass
class _Run:
    """One forward: the rows the first block got, what went to the gather, the outputs."""

    block_input: torch.Tensor
    video: torch.Tensor
    audio: torch.Tensor
    sent: torch.Tensor | None = None
    hidden_state_shards: int = 0
    # Per projection, the rows of the input of every call.
    projected: dict[str, list[int]] | None = None


def _padded_length(sequence_length: int, size: int) -> int:
    return -(-sequence_length // size) * size


@contextlib.contextmanager
def _projection_calls(model: nn.Module) -> Iterator[dict[str, list[int]]]:
    """The rows of every input the four media projections get meanwhile."""
    calls: dict[str, list[int]] = {name: [] for name in _PROJECTIONS}
    handles = [
        getattr(model, name).register_forward_pre_hook(
            lambda module, args, seen=calls[name]: seen.append(args[0].shape[1])
        )
        for name in _PROJECTIONS
    ]
    try:
        yield calls
    finally:
        for handle in handles:
            handle.remove()


def _block_rows(model: nn.Module, case: SimpleNamespace, size: int) -> torch.Tensor:
    """What the blocks return for the whole padded sequence: the same for every forward."""
    generator = torch.Generator(device="cpu").manual_seed(23)
    shape = (1, _padded_length(case.sequence_length, size), model.config.hidden_size)
    device = case.inputs["token_tags"].device
    return torch.randn(shape, generator=generator).to(torch.bfloat16).to(device)


def _one_rank_forward(
    model: h3.MiniMaxH3Transformer3DModel, case: SimpleNamespace, block_rows: torch.Tensor
) -> _Run:
    """The reference: one rank runs the full-sequence statements and nothing of the local code."""
    assert model.sharder.size == 1
    home_blocks = model.transformer_blocks
    block = _RecordingBlock(block_rows[:, : case.sequence_length])
    model.transformer_blocks = nn.ModuleList([block])
    unreachable = AssertionError("rank-local code ran on one rank")
    try:
        with (
            patch.object(h3, "embed_local_rows", side_effect=unreachable),
            patch.object(h3, "can_unembed_local_rows", side_effect=unreachable),
            patch.object(h3, "unembed_local_rows", side_effect=unreachable),
            torch.inference_mode(),
        ):
            output = model(**case.inputs)
    finally:
        model.transformer_blocks = home_blocks
    return _Run(block_input=block.hidden_states, video=output.sample, audio=output.audio_sample)


def _run_ranks(
    model: h3.MiniMaxH3Transformer3DModel,
    inputs: dict[str, object],
    size: int,
    block_rows: torch.Tensor,
) -> list[_Run]:
    """Every rank's forward.

    Two passes: the first collects what each rank hands to the all-gather, the second gives
    every rank the concatenation of those tensors, as ``dist.all_gather`` and ``torch.cat`` do.
    """
    home_sharder, home_blocks = model.sharder, model.transformer_blocks
    parts = None
    runs: list[_Run] = []
    try:
        for _ in range(2):
            runs = []
            for rank in range(size):
                sharder = _RankSharder(size, rank, parts)
                block = _RecordingBlock(block_rows.chunk(size, dim=1)[rank])
                model.sharder = sharder
                model.transformer_blocks = nn.ModuleList([block])
                with _projection_calls(model) as projected, torch.inference_mode():
                    output = model(**inputs)
                runs.append(
                    _Run(
                        block_input=block.hidden_states,
                        video=output.sample,
                        audio=output.audio_sample,
                        sent=sharder.sent,
                        hidden_state_shards=sharder.hidden_state_shards,
                        projected=projected,
                    )
                )
            parts = [run.sent for run in runs]
    finally:
        model.sharder, model.transformer_blocks = home_sharder, home_blocks
    return runs


def _assert_paths(
    runs: list[_Run],
    model: nn.Module,
    case: SimpleNamespace,
    *,
    embed_local: bool,
    unembed_local: bool,
) -> None:
    """Which code ran.

    The full-sequence path projects all media rows on every rank, shards the packed sequence
    and gathers hidden states. A local half handles the rows of its rank only: every media row
    is projected in by one rank, and the heads take a rank's rows before the gather.
    """
    heads = model.config.in_channels * math.prod(model.config.patch_size)
    heads += model.config.audio_in_channels
    media_rows = {"proj_in": case.n_video, "audio_proj_in": case.n_audio}
    rows = _padded_length(case.sequence_length, len(runs)) // len(runs)
    projected_in = dict.fromkeys(media_rows, 0)
    for run in runs:
        assert run.hidden_state_shards == (0 if embed_local else 1)
        for name in media_rows:
            projected_in[name] += sum(run.projected[name])
            if not embed_local:
                assert run.projected[name] == [media_rows[name]]
        if embed_local:
            assert sum(sum(run.projected[name]) for name in media_rows) <= rows
        if unembed_local:
            assert run.sent.shape[-1] == heads and run.sent.dtype == torch.float32
            for name in ("proj_out", "audio_proj_out"):
                assert run.projected[name] == [rows]
        else:
            assert run.sent.shape[-1] == model.config.hidden_size
            assert run.sent.dtype == torch.bfloat16
        assert run.sent.shape[1] == rows
    if embed_local:
        assert projected_in == media_rows


def _assert_ranks_match_one_rank(
    model: h3.MiniMaxH3Transformer3DModel,
    case: SimpleNamespace,
    size: int,
    *,
    embed_local: bool = True,
    unembed_local: bool = True,
    outputs: dict[str, float] = _OUTPUT_ROUNDING,
) -> None:
    """Every rank of ``size`` against the one-rank forward of the same model.

    The blocks return the same rows in every forward, so the output heads see equal hidden
    states whichever code built the rows of the first block.
    """
    block_rows = _block_rows(model, case, size)
    reference = _one_rank_forward(model, case, block_rows)
    runs = _run_ranks(model, case.inputs, size, block_rows)

    _assert_paths(runs, model, case, embed_local=embed_local, unembed_local=unembed_local)
    pad = block_rows.shape[1] - case.sequence_length
    padded_rows = F.pad(reference.block_input, (0, 0, 0, pad))
    cached_text = case.text_embeds.untyped_storage().data_ptr()
    # The rows a rank projects in a call of its own: the media rows, when it embeds locally.
    own_call = torch.zeros(block_rows.shape[1], dtype=torch.bool, device=block_rows.device)
    if embed_local:
        own_call[: case.sequence_length] = case.inputs["token_tags"] != _TAGS["text"]
    differing = values = 0
    for rank, run in enumerate(runs):
        # The partition comes from shard, so that the rows a rank built are not checked
        # against the range it built them from.
        sharder = H3SequenceSharder(_mapping(size, rank), num_attention_heads=size)
        expected = sharder.shard(padded_rows, dim=1)
        positions = torch.arange(block_rows.shape[1], device=block_rows.device)
        appended = sharder.shard(positions, dim=0) >= case.sequence_length
        projected = sharder.shard(own_call, dim=0)
        assert run.block_input.dtype == expected.dtype and run.block_input.is_contiguous()
        assert torch.equal(run.block_input[:, ~projected], expected[:, ~projected])
        torch.testing.assert_close(
            run.block_input[:, projected].float(),
            expected[:, projected].float(),
            **_EMBED_ROUNDING,
        )
        differing += int((run.block_input[:, projected] != expected[:, projected]).sum())
        values += run.block_input[:, projected].numel()
        assert not run.block_input[:, appended].any()
        # The blocks own their input: it is never a view of the request-static text embeddings.
        assert run.block_input.untyped_storage().data_ptr() != cached_text
        for actual, wanted in ((run.video, reference.video), (run.audio, reference.audio)):
            assert actual.dtype == torch.float32 and actual.is_contiguous()
            torch.testing.assert_close(actual, wanted, **outputs)
    # Another rounding changes only a value that lies next to a BF16 rounding boundary, so a
    # few of them. An error in every projected value shows here even within one BF16 step.
    assert 10 * differing <= values, (differing, values)


def _raised(
    model: h3.MiniMaxH3Transformer3DModel, inputs: dict[str, object], size: int
) -> list[tuple[type, str] | None]:
    """What the forward of every rank of ``size`` raises (None: nothing), one rank at a time."""
    home_sharder, home_blocks = model.sharder, model.transformer_blocks
    raised: list[tuple[type, str] | None] = []
    try:
        for rank in range(size):
            model.sharder = _RankSharder(size, rank, None)
            model.transformer_blocks = nn.ModuleList([_RecordingBlock(None)])
            try:
                with torch.inference_mode():
                    model(**inputs)
            except (RuntimeError, IndexError, ValueError) as error:
                raised.append((type(error), str(error)))
            else:
                raised.append(None)
    finally:
        model.sharder, model.transformer_blocks = home_sharder, home_blocks
    return raised


@pytest.mark.cpu_only
@pytest.mark.parametrize("delivery", [H3PaddingDelivery.MASK, H3PaddingDelivery.HOST_PREFIX])
def test_shard_dit_inputs_returns_local_hidden_states_and_the_same_metadata(
    delivery: H3PaddingDelivery,
) -> None:
    size, sequence_length = 4, 21
    generator = torch.Generator().manual_seed(3)
    hidden = torch.randn(2, sequence_length, 4, generator=generator)
    arguments = (
        torch.arange(sequence_length, dtype=torch.int32),
        torch.arange(sequence_length) % 2,
        torch.arange(sequence_length) % 3,
        (
            torch.randn(sequence_length, 6, generator=generator),
            torch.randn(sequence_length, 6, generator=generator),
        ),
    )
    facts = {
        "has_existing_padding": False,
        "valid_seq_len_if_padded": None,
        "has_interior_padding": False,
    }
    pad = _padded_length(sequence_length, size) - sequence_length
    for rank in range(size):
        sharder = H3SequenceSharder(_mapping(size, rank), num_attention_heads=size)
        whole = shard_dit_inputs(hidden, *arguments, sharder, delivery, True, **facts)
        start, stop = sharder.local_row_range(sequence_length)
        assert torch.equal(whole[0], F.pad(hidden, (0, 0, 0, pad))[:, start:stop])

        local_rows = whole[0].clone()
        local = shard_dit_inputs(
            local_rows,
            *arguments,
            sharder,
            delivery,
            True,
            hidden_states_are_local=True,
            **facts,
        )

        assert local[0] is local_rows
        # AdaLN indices, timestep indices, RoPE cos and sin, the padded token tags.
        for actual, expected in zip(
            (*local[1:3], *local[3], local[6]), (*whole[1:3], *whole[3], whole[6]), strict=True
        ):
            assert actual.dtype == expected.dtype and torch.equal(actual, expected)
        assert local[5] == whole[5]
        assert (local[4] is None) == (whole[4] is None)
        if whole[4] is not None:
            assert torch.equal(local[4], whole[4])
        assert local[6].shape == (sequence_length + pad,)

        for wrong in (local_rows[:, :-1], torch.cat((local_rows, local_rows[:, :1]), dim=1)):
            with pytest.raises(ValueError, match="Rank-local H3 hidden states"):
                shard_dit_inputs(
                    wrong,
                    *arguments,
                    sharder,
                    delivery,
                    True,
                    hidden_states_are_local=True,
                    **facts,
                )


@pytest.mark.cpu_only
def test_local_rows_and_outputs_match_the_one_rank_forward() -> None:
    """Text, audio, video on eight ranks, at a length that needs no appended rows."""
    model = _build_model("cpu")
    case = _case(model, "t2va", _ROWS["whole"], "cpu")
    assert case.layout_info.pack_kind == "t2va"

    _assert_ranks_match_one_rank(model, case, 8)


@pytest.mark.cpu_only
def test_local_embed_writes_every_run_into_place() -> None:
    """A rank's rows are one tensor filled run by run. A ``torch.cat`` of one tensor per run
    would copy all rows of a rank that holds several runs (the first one, always) once more.

    The tensor starts as uninitialized memory, here as NaN: a row that no run and no zero
    fill wrote would not compare equal to the one-rank row.
    """
    model = _build_model("cpu")
    embed, new_empty = h3.embed_local_rows, torch.Tensor.new_empty

    def nan_for_new_empty(tensor: torch.Tensor, *size: object, **kwargs: object) -> torch.Tensor:
        empty = new_empty(tensor, *size, **kwargs)
        return empty.fill_(float("nan")) if empty.is_floating_point() else empty

    def embed_in_place(*args: object) -> torch.Tensor | None:
        with (
            patch.object(torch, "cat", side_effect=AssertionError("torch.cat in the embed")),
            patch.object(torch.Tensor, "new_empty", nan_for_new_empty),
        ):
            return embed(*args)

    # Four runs with appended rows on 2, 4 and 8 ranks, and the length at which a rank starts
    # past the sequence end by less than its row count.
    with patch.object(h3, "embed_local_rows", embed_in_place):
        for rows, sizes in (("padded", (2, 4, 8)), ("short", (8,))):
            case = _case(model, "fl2va", _ROWS[rows], "cpu")
            assert case.layout_info.pack_kind == "fl2va"
            for size in sizes:
                _assert_ranks_match_one_rank(model, case, size)


@pytest.mark.cpu_only
def test_general_layout_keeps_the_full_sequence_embed_and_unembeds_locally() -> None:
    """Without a contiguous layout the rows are packed as on one rank; the heads are local."""
    model = _build_model("cpu")
    case = _case(model, "general", _ROWS["padded"], "cpu")
    assert case.layout_info.pack_kind is None

    _assert_ranks_match_one_rank(model, case, 4, embed_local=False)


class _RowSetDependentProjection(nn.Module):
    """Stands in for a dynamically quantized projection.

    Its result for one row depends on every row of the call (a per-tensor scale), so
    projecting a subset of the rows gives other values, not other rounding.
    """

    has_any_quant = True
    has_nvfp4 = False

    def __init__(self, projection: nn.Module) -> None:
        super().__init__()
        self.weight = projection.weight
        self.bias = projection.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias) * (1.0 + x.abs().amax())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("quantized", "embed_local", "unembed_local"),
    [("proj_in", False, True), ("audio_proj_out", True, False)],
)
def test_quantized_projection_keeps_the_full_sequence_path_of_its_half(
    quantized: str, embed_local: bool, unembed_local: bool
) -> None:
    model = _build_model("cpu")
    setattr(model, quantized, _RowSetDependentProjection(getattr(model, quantized)))
    case = _case(model, "fl2va", _ROWS["padded"], "cpu")
    assert case.layout_info.pack_kind == "fl2va"

    _assert_ranks_match_one_rank(
        model, case, 4, embed_local=embed_local, unembed_local=unembed_local
    )


@pytest.mark.cpu_only
def test_malformed_call_fails_on_every_rank_like_the_one_rank_forward() -> None:
    """A rank builds its own rows from the inputs it holds rows of. A malformed input would
    then raise on some ranks only, and the others would wait for them in the first exchange.
    Such a call takes the full-sequence code and fails on every rank as it does on one."""
    model = _build_model("cpu")
    case = _case(model, "fl2va", _ROWS["padded"], "cpu")
    assert case.layout_info.pack_kind == "fl2va"
    inputs = case.inputs | {"hidden_states": case.inputs["hidden_states"][:, :-1]}

    (expected,) = _raised(model, inputs, 1)
    assert expected is not None
    for size in (2, 4, 8):
        assert _raised(model, inputs, size) == [expected] * size


class _Reports:
    """Stands in for ``logger.info_once``: which rank reported which half taking all rows.

    Messages of other code that runs in the forward are not this file's business.
    """

    def __init__(self, model: h3.MiniMaxH3Transformer3DModel) -> None:
        self.model = model
        self.seen: list[tuple[int, str, tuple[str, ...]]] = []

    def __call__(self, *message: str, key: object) -> None:
        if isinstance(key, tuple) and key[:1] == ("h3_rank_local_projections",):
            self.seen.append((self.model.sharder.rank, " ".join(message), key))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("quantized", "half", "reason"),
    [
        ("audio_proj_in", "embed", "an input projection is quantized"),
        ("proj_out", "unembed", "an output head is quantized"),
    ],
)
def test_full_sequence_half_is_reported_by_the_first_rank(
    quantized: str, half: str, reason: str
) -> None:
    """A half that takes all rows on every rank says so once per reason, from one rank."""
    model = _build_model("cpu")
    setattr(model, quantized, _RowSetDependentProjection(getattr(model, quantized)))
    case = _case(model, "t2va", _ROWS["padded"], "cpu")
    reports = _Reports(model)

    with patch.object(rank_local_projections.logger, "info_once", side_effect=reports):
        assert _raised(model, case.inputs, 4) == [None] * 4

    message = f"MiniMax-H3 {half}s the whole sequence on every rank: {reason}."
    assert reports.seen == [(0, message, ("h3_rank_local_projections", half, reason))]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_released_projection_widths_on_cuda() -> None:
    """The projections of the released checkpoint, 96 / 32 -> 5376 -> 96 / 32, on a long
    sequence: cuBLAS may take another kernel for a rank's row count, which no CPU case shows.

    The embedded media rows stay within one BF16 step of the one-rank rows. The outputs are
    bounded by the rounding of an FP32 GEMM of 5376 terms, also when the build runs it as a
    TF32 product.
    """
    model = _build_model("cuda", **_RELEASED_WIDTHS)
    # One 256-row block of video rows for each of the 148 SMs of the GPU; with the text and
    # audio rows the sequence gets two appended rows on eight ranks.
    case = _case(model, "fl2va", (100, 250, 148 * 256), "cuda", condition_rows=4 * 256)
    assert case.layout_info.pack_kind == "fl2va"
    assert _padded_length(case.sequence_length, 8) - case.sequence_length == 2

    _assert_ranks_match_one_rank(model, case, 8, outputs={"rtol": 0.0, "atol": 5e-4})
