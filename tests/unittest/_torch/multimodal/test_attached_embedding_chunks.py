# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Precomputed image embeddings larger than one prefill chunk, on Qwen3-VL-2B."""

import json
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from utils.llm_data import llm_models_root

from tensorrt_llm import MultimodalEncoder
from tensorrt_llm._torch.pyexecutor.engine.multimodal import resolve_mm_encoder_token_budget
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.inputs import default_multimodal_input_loader
from tensorrt_llm.inputs.registry import create_input_processor
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm import LLM, RequestOutput, SamplingParams

_MODEL_DIR = llm_models_root() / "Qwen3" / "Qwen3-VL-2B-Instruct"
_TEST_DATA = llm_models_root() / "multimodals" / "test_data"
_CHUNK_TOKENS = 1024
_IMAGE_TOKEN_ID = 151655
# Earliest tied step seen across engines (B200: step 4 of "Describe the image in detail.").
_MIN_MATCHED_TOKENS = 4
# Bound on a tied token's score across outputs. B200 flips differed by at most 0.133.
_TIE_SCORE_TOLERANCE = 0.25
# One max_seq_len gives every engine the same decode CUDA graphs.
_COMMON = dict(model=_MODEL_DIR, trust_remote_code=True, max_batch_size=4, max_seq_len=16384)


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Images of about 4K and 8K embedding rows."""
    out_dir = tmp_path_factory.mktemp("images")
    sources = {
        "large": ("seashore.png", (2048, 2048)),
        "larger": ("seashore.png", (4096, 2048)),
    }
    paths = {}
    for name, (source, size) in sources.items():
        paths[name] = str(out_dir / f"{name}.png")
        Image.open(_TEST_DATA / source).convert("RGB").resize(size).save(paths[name])
    return paths


@pytest.fixture(scope="module")
def engines() -> Generator[tuple[LLM, LLM, MultimodalEncoder], None, None]:
    """An unchunked LLM, a chunked LLM with block reuse, and an encoder."""
    with (
        LLM(
            **_COMMON,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.2),
            max_num_tokens=16384,
        ) as llm,
        LLM(
            **_COMMON,
            kv_cache_config=KvCacheConfig(enable_block_reuse=True, free_gpu_memory_fraction=0.2),
            enable_chunked_prefill=True,
            max_num_tokens=_CHUNK_TOKENS,
        ) as chunked_llm,
        MultimodalEncoder(model=_MODEL_DIR, max_batch_size=1) as encoder,
    ):
        yield llm, chunked_llm, encoder


def _generate(llm: LLM, inputs: dict, params: SamplingParams, **kwargs: str) -> RequestOutput:
    """Generate for one prompt."""
    output = llm.generate(inputs, params, **kwargs)
    assert isinstance(output, RequestOutput)
    return output


def _assert_same_tokens(output: RequestOutput, reference: RequestOutput) -> None:
    """Token ids match, but a bf16 step (0.125) may flip a tied top-2 pair after the floor.

    The flipped pair must be tied in both outputs, with each token scoring alike in both,
    and both outputs must run to the same length past the flip.
    """
    got, want = output.outputs[0].token_ids, reference.outputs[0].token_ids
    step = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if step is None:
        assert got == want
        return
    flipped = {got[step], want[step]}

    def tied_scores(out: RequestOutput) -> dict[int, float] | None:
        by_token = out.outputs[0].logprobs[step]
        assert isinstance(by_token, dict)
        top = sorted(by_token.items(), key=lambda kv: -kv[1].logprob)[:2]
        scores = {token: logprob.logprob for token, logprob in top}
        tied = set(scores) == flipped and max(scores.values()) - min(scores.values()) <= 0.125
        return scores if tied else None

    got_scores, want_scores = tied_scores(output), tied_scores(reference)
    tied = (
        got_scores is not None
        and want_scores is not None
        and all(abs(got_scores[t] - want_scores[t]) <= _TIE_SCORE_TOLERANCE for t in flipped)
    )
    assert step >= _MIN_MATCHED_TOKENS and tied, (step, got, want, got_scores, want_scores)
    assert len(got) == len(want) > step + 1, (step, got, want)


def _fake_output(flip_token: int, scores: dict[int, float], suffix_len: int = 1) -> SimpleNamespace:
    """Four tokens, then ``flip_token`` with top-2 scores at that step, then ``suffix_len`` more."""
    logprobs = [{}] * 4 + [{token: SimpleNamespace(logprob=lp) for token, lp in scores.items()}]
    token_ids = [1, 2, 3, 4, flip_token] + [9] * suffix_len
    return SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=token_ids, logprobs=logprobs + [{}] * suffix_len)]
    )


@pytest.mark.parametrize(
    ("got_scores", "want_scores", "accepted"),
    [
        ({323: -0.6933, 11: -0.6933}, {323: -0.6683, 11: -0.7183}, True),
        # Tied in both, but the pair scores differently across outputs.
        ({323: -0.70, 11: -0.71}, {323: -2.31, 11: -2.30}, False),
    ],
)
def test_tied_flip_needs_alike_scores(
    got_scores: dict[int, float], want_scores: dict[int, float], accepted: bool
) -> None:
    output, reference = _fake_output(11, got_scores), _fake_output(323, want_scores)
    if accepted:
        _assert_same_tokens(output, reference)
    else:
        with pytest.raises(AssertionError):
            _assert_same_tokens(output, reference)


@pytest.mark.parametrize(("got_suffix", "want_suffix"), [(0, 27), (0, 0)])
def test_tied_flip_needs_the_full_output(got_suffix: int, want_suffix: int) -> None:
    """A tied flip is no pass for an output cut short at it."""
    scores = {323: -0.6933, 11: -0.6933}
    output = _fake_output(11, scores, got_suffix)
    reference = _fake_output(323, scores, want_suffix)
    with pytest.raises(AssertionError):
        _assert_same_tokens(output, reference)


def _load_inputs(llm: LLM, prompt: str, images: list[str]) -> dict:
    model_type = json.loads((Path(llm._hf_model_dir) / "config.json").read_text())["model_type"]
    (inputs,) = default_multimodal_input_loader(
        tokenizer=llm.tokenizer,
        model_dir=llm._hf_model_dir,
        model_type=model_type,
        modality="multiple_image" if len(images) > 1 else "image",
        prompts=[prompt],
        media=[images] if len(images) > 1 else images,
        image_data_format="pt",
    )
    return inputs


def _attached_inputs(
    encoder: MultimodalEncoder, raw_inputs: dict, images: list[str], device: str
) -> dict:
    """The raw request with the encoder's outputs attached in place of its images."""
    (output,) = encoder.generate([raw_inputs])
    assert output.disaggregated_params is not None
    handles = output.disaggregated_params.multimodal_embedding_handles
    image_processor = AutoProcessor.from_pretrained(_MODEL_DIR).image_processor
    grids = image_processor(images=[Image.open(image) for image in images], return_tensors="pt")[
        "image_grid_thw"
    ].tolist()
    assert len(handles) == len(grids)
    attachments = [
        {
            # A tensor received over CUDA IPC cannot be shared again, so attach a copy.
            "mm_embeddings": SharedTensorContainer.from_dict(handle)
            .get_local_view()
            .to(device, copy=True),
            "image_grid_thw": grid,
        }
        for handle, grid in zip(handles, grids)
    ]
    return {"prompt": raw_inputs["prompt"], "multi_modal_embeddings": {"image": attachments}}


def _old_attachment_bound_rows() -> int:
    """Rows the encoder-output budget held when attachments stayed resident whole."""
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase

    processor = create_input_processor(str(_MODEL_DIR), AutoTokenizer.from_pretrained(_MODEL_DIR))
    assert isinstance(processor, Qwen3VLInputProcessorBase)
    atomic = max(processor.get_mm_max_tokens_per_item().values())
    return processor.get_max_mm_encoder_output_embeddings(
        resolve_mm_encoder_token_budget(_CHUNK_TOKENS, atomic)
    )


@pytest.mark.threadleak(enabled=False)
def test_chunked_long_attachment_matches_raw_image(
    engines: tuple[LLM, LLM, MultimodalEncoder], images: dict[str, str]
) -> None:
    llm, chunked_llm, encoder = engines
    params = SamplingParams(max_tokens=32, logprobs=2)
    media = [images["large"]]
    # The first attached request prefills cold, consuming every sliced row.
    # The second prompt shares the image but not the text after it, so it
    # reuses the KV cache the first one's chunks wrote. Reuse perturbs the
    # numerics, so the chunked reference is the raw image on the same engine,
    # run after the attached request so its blocks cannot warm it.
    for index, prompt in enumerate(
        ("Describe the image in detail.", "What colors are in this picture?")
    ):
        raw_inputs = _load_inputs(llm, prompt, media)
        # A host attachment reaches the GPU one chunk's rows at a time.
        inputs = _attached_inputs(encoder, raw_inputs, media, "cpu")
        rows = inputs["multi_modal_embeddings"]["image"][0]["mm_embeddings"].shape[0]
        assert rows > 3 * _CHUNK_TOKENS
        expected = _generate(llm, raw_inputs, params)
        _assert_same_tokens(_generate(llm, inputs, params), expected)
        output = _generate(chunked_llm, inputs, params)
        chunked_expected = _generate(chunked_llm, raw_inputs, params)
        _assert_same_tokens(output, chunked_expected)
        image_positions = [
            position
            for position, token in enumerate(expected.prompt_token_ids)
            if token == _IMAGE_TOKEN_ID
        ]
        assert len(image_positions) == rows
        if index == 0:
            assert output.cached_tokens < image_positions[0]
        else:
            assert output.cached_tokens > image_positions[-1]


@pytest.mark.threadleak(enabled=False)
def test_sequences_above_the_old_attachment_bound_are_served(
    engines: tuple[LLM, LLM, MultimodalEncoder], images: dict[str, str]
) -> None:
    _, chunked_llm, encoder = engines
    prompt = "Describe the image."
    raw_inputs = _load_inputs(chunked_llm, prompt, [images["larger"]])
    inputs = _attached_inputs(encoder, raw_inputs, [images["larger"]], "cuda")
    rows = inputs["multi_modal_embeddings"]["image"][0]["mm_embeddings"].shape[0]
    num_sequences = 3
    assert num_sequences * rows > _old_attachment_bound_rows()

    output = _generate(
        chunked_llm, inputs, SamplingParams(max_tokens=8, n=num_sequences, temperature=1.0, seed=0)
    )

    assert len(output.outputs) == num_sequences
    assert all(sequence.token_ids for sequence in output.outputs)


@pytest.mark.threadleak(enabled=False)
def test_chunked_attachment_without_item_scheduling(
    engines: tuple[LLM, LLM, MultimodalEncoder], images: dict[str, str]
) -> None:
    """A prefill-only worker (no MM encoder, so no item scheduler) slices too."""
    _, chunked_llm, encoder = engines
    media = [images["large"]]
    params = SamplingParams(max_tokens=32, logprobs=2)
    raw_inputs = _load_inputs(chunked_llm, "Describe the image in detail.", media)
    inputs = _attached_inputs(encoder, raw_inputs, media, "cpu")
    # Same chunk boundaries; the salt keeps blocks cached by earlier tests out.
    expected = _generate(chunked_llm, inputs, params, cache_salt="no-item-scheduler-reference")

    with LLM(
        **_COMMON,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.1),
        enable_chunked_prefill=True,
        max_num_tokens=_CHUNK_TOKENS,
        disable_mm_encoder=True,
    ) as prefill_llm:
        output = _generate(prefill_llm, inputs, params)

    _assert_same_tokens(output, expected)
