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
"""The Cosmos3 Sim rollout on two GPUs.

Under Ulysses-2 it equals the single-rank rollout: two ranks build the same model
(same seed), run the same clean passes and one denoising forward through the K/V
cache with the sequence sharded between them, and every rank's gathered output must
match what one rank computes alone.

With the VAE on the second GPU, one process generates on GPU 0, decodes each
finished chunk on GPU 1 and returns the video of the latents it generated. The
decoder it puts there, WinoVae, gives on GPU 1 the frames it gives on GPU 0 while
GPU 0 stays the process's current device.

A request whose setup fails on one rank alone (out of memory while preparing its latents,
building its action rows, sizing the K/V pool on first use, allocating the pool,
opening the K/V cache, or writing the prompt's K/V) fails on every rank, and the next
request is served: no rank is left waiting in a collective of the other.
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from ._worker_pool import run_distributed

WORLD = 2

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} GPUs",
)


def _single_gpu_test_module(file_name: str, module_name: str):
    """A test module of the parent directory, loaded once per rank for its helpers."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = Path(__file__).resolve().parent.parent / file_name
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sim_helpers():
    """The single-GPU Sim transformer test module: model builder, cache, rollout."""
    return _single_gpu_test_module("test_cosmos3_sim_transformer.py", "sim_transformer_test")


def _wino_vae_helpers():
    """The single-GPU WinoVae chunk-decode test module: tiny model, latents, clip decode."""
    return _single_gpu_test_module("test_wino_vae_stream_decode.py", "wino_vae_stream_test")


def _ulysses_mapping(rank, world_size):
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

    return VisualGenMapping(world_size=world_size, rank=rank, ulysses_size=world_size)


def _rollouts(helpers, model, action_stream):
    first = helpers.frames(5, seed=3)
    second = helpers.frames(2, seed=4)
    chunking = [(0, 1), (1, 3), (3, 5)] if action_stream else [(0, 1), (1, 4), (4, 5)]
    return helpers.two_pass_rollout(model, chunking, first, second, action_stream)


def _null_action_values(helpers, model, num_frames):
    """Per layer, whether a clean pass of ``num_frames`` frames with null actions left
    zero V in every action row of the cache and V in the other rows."""
    tokens_per_frame = helpers.A + (helpers.H // 2) * (helpers.W // 2)
    latents, actions = helpers.frames(num_frames, seed=5)
    cache = helpers.make_cache(model)
    try:
        helpers.open_with_prompt(model, cache)
        with torch.inference_mode():
            model.forward_causal(
                latents,
                None,
                kv_cache=cache,
                first_frame=1,
                text_len=helpers.TEXT_LEN,
                action_hidden=helpers.action_tokens(model, actions),
                clean_pass=True,
                null_actions=True,
                fps=24.0,
            )
        torch.cuda.synchronize()
        action = torch.arange(num_frames * tokens_per_frame, device=latents.device)
        action = action % tokens_per_frame < helpers.A
        return [
            (v[action].abs().max().item() == 0.0, v[~action].abs().max().item() > 0.0)
            for _, v in helpers.chunk_kv(cache, model, num_frames)
        ]
    finally:
        cache.shutdown()


def _rollout_worker(rank, world_size, action_stream):
    helpers = _sim_helpers()
    reference = _rollouts(helpers, helpers.build_model("TRTLLM"), action_stream)
    sharded_model = helpers.build_model("TRTLLM", mapping=_ulysses_mapping(rank, world_size))
    out = _rollouts(helpers, sharded_model, action_stream)
    assert out.shape == reference.shape, f"rank {rank} video shape"
    helpers.assert_same_model_output(out, reference, label=f"rank {rank} video")
    if not action_stream:
        # Two frames: one whole frame on each rank. Three: the second frame's action
        # rows are on rank 0 and its vision tokens are split between the ranks.
        for num_frames in (2, 3):
            zeroed = _null_action_values(helpers, sharded_model, num_frames)
            assert all(null and kept for null, kept in zeroed), (
                f"rank {rank}, {num_frames} frames: (null V zeroed, other V kept) per layer "
                f"{zeroed}"
            )


@pytest.mark.parametrize("action_stream", [True, False], ids=["actions", "no_action_stream"])
def test_sim_rollout_under_ulysses_matches_one_rank(action_stream):
    """Without an action stream every chunk's action rows are null, on whichever rank
    holds them: the cache of each rank, which takes its heads of every row from both
    ranks, has zero V in exactly those rows."""
    run_distributed(WORLD, _rollout_worker, action_stream, preload=("tensorrt_llm",))


SETUP_FAILURES = [
    "generic preparation",
    "action rows",
    "pool sizing",
    "pool construction",
    "cache open",
    "prompt write",
    "prompt commit",
]


def _setup_failure_worker(rank, world_size, where):
    from tensorrt_llm._torch.visual_gen.models.cosmos3 import pipeline_sim

    helpers = _sim_helpers()
    model = helpers.build_model("TRTLLM", mapping=_ulysses_mapping(rank, world_size))
    expected, _, _ = helpers.rollout(model, 5, seed=21)
    pipe = helpers.make_sim_pipeline(model)
    # Served without warmup: the first request sizes the pool, a collective.
    pipe._pool_tokens, pipe._pool_settled, pipe._kv_fraction = None, False, 0.05
    pipe._setup_cuda_graphs()
    failures = []

    def fail_once_on_rank_1(call, *, after=False):
        """``call`` raising once on rank 1: instead of running, or with ``after`` once
        it has run."""

        def failing(*args, **kwargs):
            fails = rank == 1 and not failures
            if fails:
                failures.append(where)
            if fails and not after:
                raise MemoryError("injected out of memory")
            result = call(*args, **kwargs)
            if fails:
                raise MemoryError("injected out of memory")
            return result

        return failing

    def fail_cache(method, **how):
        """The pipeline's cache builder, with ``method`` of the cache it returns failing."""
        build = pipe._kv_cache_manager

        def build_and_fail():
            cache = build()
            bound = getattr(type(cache), method).__get__(cache)
            setattr(cache, method, fail_once_on_rank_1(bound, **how))
            return cache

        return patch.object(pipe, "_kv_cache_manager", build_and_fail)

    preparation = None
    with contextlib.ExitStack() as patches:
        if where == "generic preparation":
            preparation = fail_once_on_rank_1(lambda prepared: prepared)
        elif where == "action rows":
            patches.enter_context(
                patch.object(
                    pipe, "_sim_action_hidden", fail_once_on_rank_1(pipe._sim_action_hidden)
                )
            )
        elif where == "pool sizing":
            # The free-memory query of the first request's pool sizing.
            patches.enter_context(
                patch.object(
                    torch.cuda, "mem_get_info", fail_once_on_rank_1(torch.cuda.mem_get_info)
                )
            )
        elif where == "pool construction":
            # The ranks have agreed on the pool size; one fails to allocate it.
            class FailingOnce(pipeline_sim.BlockCausalKVCacheManager):
                def __init__(self, *args, **kwargs):
                    if rank == 1 and not failures:
                        failures.append(where)
                        raise MemoryError("injected out of memory")
                    super().__init__(*args, **kwargs)

            patches.enter_context(
                patch.object(pipeline_sim, "BlockCausalKVCacheManager", FailingOnce)
            )
        elif where == "cache open":
            patches.enter_context(fail_cache("open"))
        elif where == "prompt write":
            # The prompt tower has run on every rank; one fails once it has its K/V.
            patches.enter_context(
                patch.object(
                    model,
                    "write_prompt_kv",
                    fail_once_on_rank_1(model.write_prompt_kv, after=True),
                )
            )
        else:
            assert where == "prompt commit"
            patches.enter_context(fail_cache("commit", after=True))
        try:
            # Checked without pytest.raises: a rank reports an AssertionError to the test,
            # and not the BaseException pytest raises when nothing was raised.
            try:
                helpers.run_request(pipe, 5, seed=21, generic_preparation=preparation)
            except MemoryError as error:
                message = str(error)
            else:
                raise AssertionError(f"rank {rank}: the request did not fail")
            assert failures == ([where] if rank == 1 else []), failures
            assert (
                message == "injected out of memory"
                if rank == 1
                else message.startswith("[rank 1] injected out of memory")
            ), message
            assert pipe._kv_cache is None or not pipe._kv_cache.is_open
            out, _, _ = helpers.run_request(pipe, 5, seed=21)
        finally:
            helpers.release_pool(pipe)
    helpers.assert_same_model_output(out, expected, label=f"rank {rank}, next request")


@pytest.mark.parametrize("where", SETUP_FAILURES)
def test_setup_failure_on_one_rank_fails_the_request_on_every_rank(where):
    # The ranks agree on a setup failure with CPU tensors, so the group carries both.
    run_distributed(
        WORLD,
        _setup_failure_worker,
        where,
        dist_backend="cuda:nccl,cpu:gloo",
        preload=("tensorrt_llm",),
    )


def _decode_worker(rank, world_size):
    helpers = _sim_helpers()
    helpers.assert_rollout_decodes_its_chunks(helpers.build_model("TRTLLM"), decode_device="cuda:1")


def test_sim_rollout_decodes_on_the_second_gpu():
    """One rank generates on GPU 0 and decodes on GPU 1."""
    run_distributed(1, _decode_worker, preload=("tensorrt_llm",))


def _wino_vae_worker(rank, world_size):
    wino = _wino_vae_helpers()
    steps = [1, 2, 2, 1]
    latents = wino._latents(sum(steps))
    current = torch.cuda.current_device()
    vae = wino._model(identity_post_quant=True)
    stream = torch.cuda.Stream(device=torch.device("cuda:1"))
    second_vae = wino._model(identity_post_quant=True).to(stream.device)
    # The rollout's decoders have the latent statistics folded in, each on its own GPU.
    z_dim = vae.config.z_dim
    mean = torch.linspace(-0.5, 0.5, z_dim)
    std = torch.linspace(0.8, 1.2, z_dim)
    vae.fold_latent_affine(mean, std)
    second_vae.fold_latent_affine(mean, std)
    torch.cuda.synchronize(stream.device)
    assert vae.latent_affine_folded and second_vae.latent_affine_folded
    with torch.inference_mode():
        expected = wino._stream(vae, latents, steps)
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            decoded = wino._stream(second_vae, latents.to(stream.device), steps)
            stream.synchronize()
            assert torch.cuda.current_device() == stream.device.index
        assert torch.cuda.current_device() == current
        repeated = wino._stream(vae, latents, steps)
    assert decoded.device == stream.device
    rel = wino._rel_l2(decoded.to(expected.device), expected)
    assert rel < wino.REL_L2_TOL, f"rel_l2={rel:.3e}"
    assert torch.equal(repeated, expected)


def test_wino_vae_decodes_on_the_second_gpu():
    """Two WinoVae instances of the same random weights, the latent statistics folded
    into both, decode one clip chunk by chunk:
    one on GPU 0, the process's current device, the other on GPU 1 the way the rollout's
    chunk decoder calls it (GPU 1 current for the call only, on a stream of GPU 1, the
    latents copied over). The frames agree within the rounding bound, the current device
    is where the caller left it during and after the clip, and GPU 0's instance then
    decodes the clip again bit for bit."""
    run_distributed(1, _wino_vae_worker, preload=("tensorrt_llm",))
