# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A six-layer Inkling 2 model with random weights, stepped on one GPU through the engine's own
request and KV cache objects.

The geometry (`SMALL_TEXT`) keeps every kind of layer the release has, at small sizes: five
sliding layers with a 64-token window and a global one (layer 5), NVFP4 experts in layers 0-3
and MXFP8 in 4-5, one 6-layer attention-residual block; its vision tower (`SMALL_VISION`) has two
layers over the release's 40-pixel tiles, and its image placeholder is token `IMAGE_ID`.
`checkpoint_layout` and `vision_layout` name the checkpoint tensors of a geometry;
`random_checkpoint` and `random_vision_checkpoint` fill them with values of the magnitudes a
trained checkpoint has, so that a forward stays finite.

`SmallModel` builds the target's shell at TP1/EP1 on the current GPU, loads such a checkpoint
through the target's own `load_weights`, and keeps an `Inkling2KVCacheManager` beside it, with
block reuse if asked. `prefill` computes a prompt in the chunks given and `decode` one given
token, each through an `LlmRequest`, the manager's context and generation calls and
`TrtllmAttentionMetadata`, in the order the executor makes them without the overlap scheduler. A
prompt with images comes with their tiles (`images`), which each chunk hands the shell as the
executor would: the request's payload with its rows before and in the chunk, and the chunk's
placeholder rows. Nothing is sampled: the caller gives the tokens.

`assert_logits_agree` compares the logits of the same tokens computed through steps of other
sizes, which round differently, by statistics that rounding barely moves (`logit_statistics`).

The GPU test modules share the sm_103 gate (`REQUIRES_SM103`), the vocabulary size (`VOCAB`) and a
module-scoped model (`model_fixture`).
"""

from __future__ import annotations

import itertools
import json
import os
import tempfile
from types import SimpleNamespace
from typing import Callable, Iterator, Optional, Sequence

import pytest
import torch
from _inkling2_checkpoint import (
    BF16,
    SMALL_TEXT,
    SMALL_VISION,
    random_checkpoint,
    random_vision_checkpoint,
    small_quant_config,
)

from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.configs import Inkling2Config
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.inkling2.config import InklingDims
from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.inkling2.inputs import image_grid, image_tiles
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import SamplingConfig
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig
from tensorrt_llm.mapping import Mapping

WINDOW = SMALL_TEXT["sliding_window_size"]
TOKENS_PER_BLOCK = 32
MAX_SEQ_LEN = 1024
MAX_BATCH_SIZE = 4
MAX_NUM_TOKENS = 2048
#: The small vocabulary's image placeholder (the release's is 200054).
IMAGE_ID = 989
#: Bounds on `logit_statistics` for the same tokens computed through steps of other sizes. Measured
#: over three random models, chunked prefills give a mean difference of at most 0.73 and an
#: agreement of at least 0.89; chunked prefills that lose their convolution windows or KV pages
#: between chunks give at least 3.6 and at most 0.48 (`test_chunked_prefill.py`).
MAX_MEAN_DIFFERENCE = 2.0
MIN_AGREEMENT = 0.75
#: The unpadded vocabulary: the logits' columns the tests compare.
VOCAB = SMALL_TEXT["unpadded_vocab_size"]
#: The target's kernels are certified on sm_103 only.
REQUIRES_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="the target's kernels are certified on sm_103 only",
)


def logit_statistics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    """The mean absolute difference of two `[tokens, vocab]` logits, and the share of tokens whose
    most likely next token agrees.

    A step's size picks the GEMM, MoE and attention tiles, so tokens computed through steps of
    other sizes round differently. With random weights, a random router and NVFP4 activations, a
    rounding difference can send a token to another expert or across an FP4 step, and then the
    logits of that token, and of the tokens that read it, move by far more than the rounding.
    These two statistics barely move for a few such tokens.
    """
    mean = (actual - expected).abs().mean().item()
    agreement = (actual.argmax(dim=1) == expected.argmax(dim=1)).float().mean().item()
    return mean, agreement


def assert_logits_agree(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Fail unless the same tokens computed through steps of other sizes agree to rounding:
    `logit_statistics` within `MAX_MEAN_DIFFERENCE` and `MIN_AGREEMENT`."""
    mean, agreement = logit_statistics(actual, expected)
    assert mean <= MAX_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"
    assert agreement >= MIN_AGREEMENT, f"most likely tokens agree for {agreement:.1%}"


def random_images(sizes: Sequence[tuple[int, int]], seed: int) -> dict:
    """Random images of the given (height, width) pixels, as the input processor's payload."""
    g = torch.Generator().manual_seed(seed)
    tiles, grids = [], []
    for height, width in sizes:
        rgb = torch.randint(0, 256, (3, height, width), generator=g, dtype=torch.uint8)
        tiles.append(image_tiles(rgb))
        grids.append([1, *image_grid(height, width)])
    return {
        "pixel_values": torch.cat(tiles).cuda(),
        "image_grid_thw": torch.tensor(grids, dtype=torch.int64),
    }


def placeholder_runs(prompt: Sequence[int]) -> list[tuple[int, int]]:
    """The `(start, length)` of each run of `IMAGE_ID` in the prompt: one run per image."""
    runs: list[tuple[int, int]] = []
    for position, token in enumerate(prompt):
        if token != IMAGE_ID:
            continue
        if runs and sum(runs[-1]) == position:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((position, 1))
    return runs


def small_config(directory: str) -> Inkling2Config:
    """The small geometry's config, as loaded from a checkpoint in `directory`."""
    config = Inkling2Config(
        text_config=dict(SMALL_TEXT), vision_config=dict(SMALL_VISION), image_token_id=IMAGE_ID
    )
    config._name_or_path = directory
    config.torch_dtype = BF16
    return config


def small_manager(
    config: Inkling2Config,
    mapping: Mapping,
    block_reuse: bool = False,
    *,
    disable_overlap_scheduler: bool = True,
    is_disagg: bool = False,
) -> cache.Inkling2KVCacheManager:
    """The target's KV cache manager for the small geometry, built as the engine builds it: the
    attention layers' geometry and their windows. With `block_reuse`, a request's prompt is saved
    for reuse up to its end, the convolution windows with it. The engine also tells the manager
    whether the overlap scheduler runs and whether the server is disaggregated."""
    dims = InklingDims.from_config(config.text_config)
    windows = [MAX_SEQ_LEN if dims.is_global(layer) else WINDOW for layer in range(dims.num_layers)]
    return cache.Inkling2KVCacheManager(
        KvCacheConfig(
            max_tokens=MAX_BATCH_SIZE * MAX_SEQ_LEN,
            max_attention_window=windows,
            enable_block_reuse=block_reuse,
            mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
            enable_swa_scratch_reuse=False,
            host_cache_size=0,
        ),
        CacheTypeCpp.SELF,
        num_layers=dims.num_layers,
        num_kv_heads=dims.num_kv_heads,
        head_dim=dims.head_dim,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        mapping=mapping,
        dtype=DataType.BF16,
        vocab_size=dims.vocab_size,
        pretrained_config=config,
        disable_overlap_scheduler=disable_overlap_scheduler,
        is_disagg=is_disagg,
    )


class SmallModel:
    """The target's shell on the small geometry at TP1/EP1, its KV cache manager, and requests
    stepped through them; see the module docstring. Close it (or use it as a context manager) to
    shut the manager down."""

    _request_ids = itertools.count(1)

    def __init__(self, seed: int = 0, block_reuse: bool = False):
        self._dir = tempfile.TemporaryDirectory(prefix="inkling2-small-")
        with open(os.path.join(self._dir.name, "hf_quant_config.json"), "w") as f:
            json.dump(small_quant_config(), f)
        config = small_config(self._dir.name)
        self.config = config
        self.mapping = Mapping(world_size=1, tp_size=1, rank=0, moe_ep_size=1, moe_tp_size=1)
        self.model_config = ModelConfig(
            pretrained_config=config, mapping=self.mapping, max_num_tokens=MAX_NUM_TOKENS
        )
        with torch.device("cuda"):
            self.model = modeling.ModelingV2Inkling2SmallNvfp4Sm103Tep4(self.model_config)
        self.dims = self.model.model.dims
        self.vision_dims = self.model.model.vision_dims
        self.model.load_weights(
            {
                **random_checkpoint(self.dims, seed),
                **random_vision_checkpoint(self.vision_dims, seed),
            }
        )
        self.model.post_load_weights()
        self.model.eval()
        self.manager = small_manager(config, self.mapping, block_reuse)

    def __enter__(self) -> "SmallModel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        torch.cuda.synchronize()
        self.manager.shutdown()
        self._dir.cleanup()

    # ------------------------------------------------------------------ requests

    def new_request(
        self,
        prompt: Sequence[int],
        max_new_tokens: int = 16,
        image_hashes: Optional[Sequence[Sequence[int]]] = None,
    ) -> LlmRequest:
        """A request for `prompt`. `image_hashes` holds the content hash of each image of the
        prompt, in order, as the input processor gives it (8 int32). Block reuse keys an image's
        placeholders by its hash."""
        multimodal = {}
        if image_hashes is not None:
            runs = placeholder_runs(prompt)
            assert len(runs) == len(image_hashes), (runs, len(image_hashes))
            multimodal = dict(
                multimodal_hashes=[list(image_hash) for image_hash in image_hashes],
                multimodal_positions=[start for start, _ in runs],
                multimodal_lengths=[length for _, length in runs],
            )
        return LlmRequest(
            request_id=next(self._request_ids),
            max_new_tokens=max_new_tokens,
            input_tokens=list(prompt),
            sampling_config=SamplingConfig(beam_width=1, top_k=1, temperature=0.0),
            is_streaming=False,
            end_id=None,
            exclude_input_from_output=True,
            **multimodal,
        )

    def conv_slot(self, request: LlmRequest) -> int:
        """The convolution-window slot the request holds."""
        (slot,) = self.manager.state_slots([request.py_request_id])
        return slot

    def release(self, request: LlmRequest) -> None:
        torch.cuda.synchronize()
        self.manager.free_resources(request)

    @torch.inference_mode()
    def prefill(
        self,
        request: LlmRequest,
        chunks: Sequence[int],
        between_chunks: Optional[Callable[[LlmRequest], None]] = None,
        images: Optional[dict] = None,
    ) -> torch.Tensor:
        """Compute the request's prompt in chunks of the given sizes; the logits `[P, vocab]` fp32
        of every prompt token it computes. With block reuse, the request starts after the prefix
        the manager reuses (`request.context_current_position`), and the chunks cover the rest of
        the prompt. `between_chunks` runs after every chunk but the last. `images` is the input
        processor's payload for the prompt's `IMAGE_ID` placeholders (`pixel_values` on the device,
        `image_grid_thw` on the host)."""
        prompt = request.get_tokens(0)
        if request.context_current_position == 0:
            # As the executor's scheduler pass, before the first chunk.
            self.manager.prepare_expect_snapshot_points([request])
            request.context_chunk_size = chunks[0]
            admitted = self.manager.prepare_context(request)
            assert admitted, "the manager refused the request"
        reused = request.context_current_position
        assert reused + sum(chunks) == len(prompt), (reused, chunks, len(prompt))
        placeholders = [i for i, token in enumerate(prompt) if token == IMAGE_ID]
        logits = []
        for n in chunks:
            begin = request.context_current_position
            batch = ScheduledRequests()
            if begin + n == len(prompt):
                batch.context_requests_last_chunk = [request]
            else:
                batch.context_requests_chunking = [request]
            request.context_chunk_size = n
            resized = self.manager.resize_context(request, n)
            assert resized, "no KV cache capacity for the chunk"
            self.manager.prepare_resources(batch)
            mm = self._multimodal_kwargs(images, placeholders, begin, n)
            logits.append(
                self._forward([request], [prompt[begin : begin + n]], [begin], True, **mm)
            )
            request.move_to_next_context_chunk()
            if request.context_remaining_length == 0:
                request.state = LlmRequestState.GENERATION_IN_PROGRESS
            self.manager.update_context_resources(batch)
            if between_chunks is not None and request.context_remaining_length > 0:
                between_chunks(request)
        return torch.cat(logits)

    @torch.inference_mode()
    def decode(self, requests: Sequence[LlmRequest], tokens: Sequence[int]) -> torch.Tensor:
        """Consume one given token per request; the next token's logits `[R, vocab]` fp32."""
        past = self.begin_decode(requests, tokens)
        md = self.metadata(requests, [1] * len(requests), past, is_context=False)
        ids, positions = self.inputs([[t] for t in tokens], past)
        logits = self.model.forward(md, input_ids=ids, position_ids=positions)
        self.end_decode(requests, past)
        return logits.float()

    def begin_decode(self, requests: Sequence[LlmRequest], tokens: Sequence[int]) -> list[int]:
        """The cache side of a decode step before its forward: each request takes its token and
        the room for it. Returns each request's cached tokens."""
        past = []
        for request, token in zip(requests, tokens):
            past.append(request.max_beam_num_tokens)
            request.add_new_token(token, 0)
            allocated = self.manager.try_allocate_generation(request)
            assert allocated, "no KV cache capacity"
        self.manager.prepare_resources(self._generation_batch(requests))
        return past

    def end_decode(self, requests: Sequence[LlmRequest], past: Sequence[int]) -> None:
        """The cache side of a decode step after its forward: the step's tokens become history."""
        self.manager.update_resources(self._generation_batch(requests))
        for request, consumed in zip(requests, past):
            kv_cache = self.manager.kv_cache_map[request.py_request_id]
            recorded = kv_cache.resize(None, consumed + 1)
            assert recorded, "the manager did not record the token"

    def metadata(
        self,
        requests: Sequence[LlmRequest],
        lengths: Sequence[int],
        past: Sequence[int],
        is_context: bool,
        md: Optional[TrtllmAttentionMetadata] = None,
    ) -> TrtllmAttentionMetadata:
        """The step's attention metadata, prepared. A CUDA graph's metadata (`md`) is refilled in
        place, as the engine refills it before a replay."""
        fields = dict(
            num_contexts=len(requests) if is_context else 0,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(past)),
            seq_lens=torch.tensor(list(lengths), dtype=torch.int),
            request_ids=[r.py_request_id for r in requests],
            prompt_lens=[n if is_context else r.prompt_len for r, n in zip(requests, lengths)],
        )
        if md is None:
            md = TrtllmAttentionMetadata(
                max_num_requests=MAX_BATCH_SIZE,
                max_num_tokens=MAX_NUM_TOKENS,
                kv_cache_manager=self.manager,
                runtime_features=AttentionRuntimeFeatures(),
                **fields,
            )
        else:
            for name, value in fields.items():
                setattr(md, name, value)
        md.prepare()
        return md

    @staticmethod
    def inputs(tokens: Sequence[Sequence[int]], past: Sequence[int]):
        """The step's token ids `[T]` and positions `[1, T]` (int32, on the GPU)."""
        ids = torch.tensor([t for row in tokens for t in row], dtype=torch.int, device="cuda")
        positions = torch.tensor(
            [p + j for p, row in zip(past, tokens) for j in range(len(row))],
            dtype=torch.int,
            device="cuda",
        ).view(1, -1)
        return ids, positions

    @staticmethod
    def _multimodal_kwargs(images, placeholders, begin: int, n: int) -> dict:
        """What the executor hands the shell for one request's chunk `[begin, begin + n)`."""
        if images is None:
            return {}
        rows = [p - begin for p in placeholders if begin <= p < begin + n]
        if not rows:
            return {}
        runtime = SimpleNamespace(
            num_cached_mm_tokens=sum(p < begin for p in placeholders),
            num_mm_tokens_in_chunk=len(rows),
            total_embeds_in_request=len(placeholders),
        )
        params = SimpleNamespace(multimodal_data={"image": images}, multimodal_runtime=runtime)
        return dict(
            multimodal_params=[params],
            mm_token_indices=torch.tensor(rows, dtype=torch.int64, device="cuda"),
        )

    @staticmethod
    def _generation_batch(requests: Sequence[LlmRequest]) -> ScheduledRequests:
        batch = ScheduledRequests()
        batch.generation_requests = list(requests)
        return batch

    def _forward(self, requests, tokens, past, is_context: bool, **multimodal) -> torch.Tensor:
        md = self.metadata(requests, [len(t) for t in tokens], past, is_context)
        ids, positions = self.inputs(tokens, past)
        logits = self.model.forward(
            md,
            input_ids=ids,
            position_ids=positions,
            return_context_logits=is_context,
            **multimodal,
        )
        return logits.float()


def model_fixture(seed: int = 0):
    """A module-scoped fixture with one `SmallModel`, for a test module to assign to `model`."""

    @pytest.fixture(scope="module")
    def model() -> Iterator[SmallModel]:
        with SmallModel(seed=seed) as m:
            yield m

    return model
