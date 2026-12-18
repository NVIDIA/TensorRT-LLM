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
"""End-to-end tests for the mooncake-store KV connector against a live pool.

The unit tests drive the connector's own APIs. These drive a model: a real
engine publishes its KV cache into a real Mooncake pool, a second engine
replays it, and the generated tokens have to agree. That covers the seams no
narrower test reaches, namely the KV cache layout a `KVCacheManagerV2` actually
reports, per-rank namespacing under tensor parallelism, the key space attention
DP owners share, the draft layers a one-model drafter keeps in the target pool on
a disaggregated context server, and the scheduler interaction when a request is
preempted while the connector is still reading its pages.

One master and pool serve the whole module and nothing else on the machine.
Each test gets a key namespace of its own; see `mooncake_pool`.
"""

import contextlib
import glob
import json
import math
import os
import socket
import uuid
from types import SimpleNamespace

import pytest
from test_common.mooncake_utils import running_master_on_free_ports

from tensorrt_llm import LLM, DisaggregatedParams, SamplingParams
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
    parse_size,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.ledger import (
    read_segments,
    segments_dir,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.master import (
    POOL_MANIFEST_NAME,
    provision_pool,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.page_codec import KvCachePageCodec
from tensorrt_llm.llmapi import RequestError
from tensorrt_llm.llmapi.llm_args import (
    AttentionDpConfig,
    CacheTransceiverConfig,
    ColdPageQuantizationCompressionConfig,
    Eagle3DecodingConfig,
    KvCacheConfig,
    KvCacheConnectorConfig,
    MooncakeStoreConfig,
)

from ..conftest import is_sm_100f, llm_models_root
from .test_llm_api_connector import E2E_MIN_TOKEN_AGREEMENT

#: The NVFP4 cold-page kernels are built for the SM100 family only.
skip_no_nvfp4_cold_pages = pytest.mark.skipif(
    not is_sm_100f(), reason="NVFP4 cold-page kernels need an SM100-family GPU"
)

MODEL_PATH = "Qwen3/Qwen3-0.6B"
#: What the fixture lends the pool. Small enough to pass the node budget check
#: wherever this runs.
SEGMENT_SIZE = "2GiB"

# Long enough to cover several KV blocks. A prefix shorter than one block is
# never published, which would leave the reuse assertions vacuous.
PROMPT = (
    "Nvidia Corporation is an American technology company headquartered in Santa Clara, "
    "California. Founded in 1993 by Jensen Huang, Chris Malachowsky, and Curtis Priem, it "
    "develops graphics processing units (GPUs), system on a chips (SoCs), and application "
    "programming interfaces (APIs) for data science, high-performance computing, and mobile "
    "and automotive applications. It is also a dominant supplier of artificial intelligence "
    "hardware and software. Tell me about the company."
)


def _common_prefix(left, right) -> int:
    count = 0
    for left_id, right_id in zip(left, right):
        if left_id != right_id:
            break
        count += 1
    return count


def assert_tokens_agree(reference, replayed, *, context: str) -> None:
    """Require a long common prefix rather than exact equality.

    Reusing cached KV skips prefill for the matched blocks, which changes the
    attention reduction order, so greedy decoding can split on a near-tie in
    the last tokens even when the restored K/V are bit-identical. Wrong or
    misaddressed KV instead diverges early and degenerates, so a prefix floor
    stays meaningful without making the test a coin flip. Same convention as
    `test_llm_api_connector.test_connector_e2e_persistent_cache`.
    """
    assert len(replayed) == len(reference), (
        f"{context}: generation length changed, {len(reference)} tokens against {len(replayed)}."
    )

    common = _common_prefix(reference, replayed)
    floor = math.floor(len(reference) * E2E_MIN_TOKEN_AGREEMENT)
    assert common >= floor, (
        f"{context}: diverged at token {common} of {len(reference)}, below the "
        f"{floor}-token floor, so the KV the engine read was wrong rather than "
        "merely numerically different.\n"
        f"  reference ids: {list(reference)}\n"
        f"  replayed ids:  {list(replayed)}"
    )


@contextlib.contextmanager
def pool_capacity(config_path: str, segment_size):
    """Lend the pool named by `config_path` a segment for the body's duration.

    The engines lend nothing, so this is the pool's whole capacity and every
    object lands here. An engine's own segment would go when the engine does,
    making cross-engine reuse depend on where the pool placed its objects.

    Closed before its master goes down, so the segment is unmounted rather
    than abandoned.
    """
    from mooncake.store import MooncakeDistributedStore

    config = MooncakeStoreConnectorConfig.from_file(config_path)
    store = MooncakeDistributedStore()
    status = store.setup(
        socket.gethostbyname(socket.gethostname()),
        config.metadata_server,
        parse_size(segment_size, strict_units=True),
        config.local_buffer_size,
        config.protocol,
        config.device_name,
        config.master_server_address,
    )
    if status != 0:
        raise RuntimeError(
            f"the test fixture could not lend the pool a segment: "
            f"MooncakeDistributedStore.setup failed with status {status} "
            f"(master={config.master_server_address!r})"
        )
    try:
        yield
    finally:
        store.close()


def _set_client_settings(config_path: str, **settings) -> None:
    """Rewrite keys of the rendered client config, renaming into place."""
    with open(config_path) as handle:
        config = json.load(handle)
    config.update(settings)
    staging = f"{config_path}.partial"
    with open(staging, "w") as handle:
        json.dump(config, handle, indent=2)
    os.replace(staging, config_path)


def _set_namespace(config_path: str, namespace: str) -> None:
    """Point the rendered client config at `namespace`."""
    _set_client_settings(config_path, namespace=namespace)


@pytest.fixture(scope="module")
def _mooncake_pool_for_module(tmp_path_factory):
    """One master, one rendered client config and one lent segment.

    The `LLM` API does not provision a pool itself, only `trtllm-serve` calls
    `maybe_provision_pool`, so the test does it. That also exports
    `MOONCAKE_CONFIG_PATH`, which is how a worker process finds the pool.

    The engines lend nothing; this fixture holds the pool's only segment. See
    `pool_capacity`.

    Host staging rather than the zero-copy default, because registering device
    memory with the transfer engine needs GPUDirect support this node may not
    have. `tests/unittest/_torch/pyexecutor/connectors/mooncake_store/test_mooncake_store_real_pool.py`
    covers the two paths' equivalence.
    """
    root = tmp_path_factory.mktemp("mooncake")
    master_dir = root / "master"
    client_dir = root / "client"
    master_dir.mkdir()
    client_dir.mkdir()

    with running_master_on_free_ports(str(master_dir), protocol="tcp"):
        store_config = MooncakeStoreConfig(
            pool=f"file://{master_dir / POOL_MANIFEST_NAME}",
            model_key=MODEL_PATH,
            segment_size=0,
            stage_through_host=True,
            run_dir=str(client_dir),
        )
        with provision_pool(store_config, run_dir=str(client_dir)) as config_path:
            with pool_capacity(config_path, SEGMENT_SIZE):
                yield SimpleNamespace(
                    config=store_config,
                    run_dir=str(client_dir),
                    config_path=config_path,
                )


@pytest.fixture
def mooncake_pool(_mooncake_pool_for_module, request):
    """The module's pool, under a key namespace of this test's own.

    Not a pool per test: a worker process can outlive the test it was spawned
    for and still resolve the `MOONCAKE_CONFIG_PATH` it was born with, by
    which time a per-test master has stopped accepting connections. One master
    per module keeps every path a worker might hold pointing at a live pool.

    Keys begin with `<namespace>/<model key>`, so the namespace is what keeps
    the tests apart. Rewritten in the shared config rather than rendered per
    test, so a worker reading the path late still gets the current test's. The
    random suffix gives each invocation its own namespace so in-session retries
    (`pytest --reruns`) never collide with pages a failed attempt published.
    """
    _set_namespace(
        _mooncake_pool_for_module.config_path, f"trtllm-{request.node.name}-{uuid.uuid4().hex[:8]}"
    )
    yield _mooncake_pool_for_module


def llm_kwargs(pool, **overrides) -> dict:
    """Engine settings shared by the tests here.

    `use_kv_cache_manager_v2` is not optional: the connector implements the V2
    worker contract (`register_kv_cache_layout`) and none of the V1 pool
    accessors, so a run that silently fell back to V1 would not reach it.
    """
    kwargs = dict(
        model=f"{llm_models_root()}/{MODEL_PATH}",
        backend="pytorch",
        kv_connector_config=KvCacheConnectorConfig(
            connector="mooncake-store", mooncake_store=pool.config
        ),
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.2, use_kv_cache_manager_v2=True),
    )
    kwargs.update(overrides)
    return kwargs


@pytest.fixture
def matched_token_counts(monkeypatch):
    """Every answer the leader gave about how much of a prompt the pool held.

    Only usable when the executor runs in this process, since a spawned
    worker's leader would not see the patch.
    """
    counts = []
    original = MooncakeStoreConnectorScheduler.get_num_new_matched_tokens

    def recording(self, request, num_computed_tokens):
        result = original(self, request, num_computed_tokens)
        counts.append(result[0])
        return result

    monkeypatch.setattr(MooncakeStoreConnectorScheduler, "get_num_new_matched_tokens", recording)
    return counts


@pytest.fixture
def connector_answers(monkeypatch):
    """Every answer the leader gave, as (matched tokens, whether asynchronous).

    Only usable when the executor runs in this process, like
    `matched_token_counts`.
    """
    answers = []
    original = MooncakeStoreConnectorScheduler.get_num_new_matched_tokens

    def recording(self, request, num_computed_tokens):
        result = original(self, request, num_computed_tokens)
        answers.append(tuple(result))
        return result

    monkeypatch.setattr(MooncakeStoreConnectorScheduler, "get_num_new_matched_tokens", recording)
    return answers


@pytest.fixture
def single_process_worker(monkeypatch):
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    yield


@pytest.mark.threadleak(enabled=False)
def test_mooncake_e2e_cross_engine_prefix_reuse(
    single_process_worker, mooncake_pool, matched_token_counts
):
    """A second engine replays a prefix the first one published.

    The first run must match nothing, or the pool was dirty and the comparison
    proves nothing. The second must match something, or the token agreement
    would hold just as well with the connector switched off.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)

    cold = LLM(**llm_kwargs(mooncake_pool))
    try:
        cold_output = cold.generate([PROMPT], sampling_params)
    finally:
        cold.shutdown()
    cold_token_ids = list(cold_output[0].outputs[0].token_ids)

    assert matched_token_counts and not any(matched_token_counts), (
        f"The first run already found tokens in the pool (matched counts "
        f"{matched_token_counts}), so it was not a cold start and the reuse "
        "comparison below is meaningless."
    )
    matched_token_counts.clear()

    warm = LLM(**llm_kwargs(mooncake_pool))
    try:
        warm_output = warm.generate([PROMPT], sampling_params)
    finally:
        warm.shutdown()
    warm_token_ids = list(warm_output[0].outputs[0].token_ids)

    assert matched_token_counts and max(matched_token_counts) > 0, (
        f"The second engine read nothing back from the pool (matched counts "
        f"{matched_token_counts}), so it recomputed the prefix and this test "
        "would pass with the connector disabled."
    )

    assert_tokens_agree(cold_token_ids, warm_token_ids, context="Cross-engine prefix reuse")


@pytest.fixture
def codec_calls(monkeypatch):
    """How many pages the engine encoded into and decoded out of the pool.

    Only usable when the executor runs in this process.
    """
    calls = {"encode": 0, "decode": 0}
    original_encode, original_decode = KvCachePageCodec.encode, KvCachePageCodec.decode

    def encode(self, layer_group_id, base, slots, pages, stream):
        calls["encode"] += len(pages)
        return original_encode(self, layer_group_id, base, slots, pages, stream)

    def decode(self, layer_group_id, base, pages, slots, stream):
        calls["decode"] += len(pages)
        return original_decode(self, layer_group_id, base, pages, slots, stream)

    monkeypatch.setattr(KvCachePageCodec, "encode", encode)
    monkeypatch.setattr(KvCachePageCodec, "decode", decode)
    return calls


@pytest.fixture
def lossless_page_codec(monkeypatch):
    """Send pages through the codec path with the cache's lossless default codec.

    A cache without compression keeps raw pages in the pool; naming its default
    codec makes the connector encode and decode through it instead, so a
    replay exercises everything around the codec with no numerical change.
    Only usable when the executor runs in this process.
    """
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    monkeypatch.setattr(
        KVCacheManagerV2,
        "cold_page_encoding_fingerprint",
        property(lambda self: None if self.is_estimating_kv_cache else "lossless-default"),
    )


@pytest.mark.threadleak(enabled=False)
def test_mooncake_e2e_cross_engine_prefix_reuse_through_the_page_codec(
    single_process_worker, mooncake_pool, matched_token_counts, codec_calls, lossless_page_codec
):
    """A prefix stored and replayed through the page codec reproduces the reference run.

    The codec here is lossless, so any disagreement is the connector's: the
    staging layout, the page indices it hands the codec, or the ordering of
    the decode against the forward pass.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)

    cold = LLM(**llm_kwargs(mooncake_pool))
    try:
        cold_output = cold.generate([PROMPT], sampling_params)
    finally:
        cold.shutdown()
    assert codec_calls["encode"] > 0, "The engine published no page through the codec."
    assert matched_token_counts and not any(matched_token_counts), (
        f"The first run was not a cold start (matched counts {matched_token_counts})."
    )
    matched_token_counts.clear()

    warm = LLM(**llm_kwargs(mooncake_pool))
    try:
        warm_output = warm.generate([PROMPT], sampling_params)
    finally:
        warm.shutdown()
    assert matched_token_counts and max(matched_token_counts) > 0, (
        "The second engine read nothing back from the pool."
    )
    assert codec_calls["decode"] > 0, "The pages read back were not decoded by the codec."

    assert_tokens_agree(
        list(cold_output[0].outputs[0].token_ids),
        list(warm_output[0].outputs[0].token_ids),
        context="Cross-engine prefix reuse through the page codec",
    )


@pytest.mark.parametrize(
    "quant", [pytest.param("nvfp4", marks=skip_no_nvfp4_cold_pages), "turboquant"]
)
@pytest.mark.threadleak(enabled=False)
def test_mooncake_e2e_cross_engine_prefix_reuse_with_compressed_cold_pages(
    single_process_worker, mooncake_pool, matched_token_counts, codec_calls, quant
):
    """With cold-page compression, the pool holds the encoded pages and they replay.

    The first engine must encode what it publishes and the second must decode
    what it reads, or compression never reached the pool. Both formats are
    lossy, so a replay is not held to the uncompressed run's tokens; the
    lossless test above covers the connector's correctness. Two engines
    replaying the same stored pages must agree with each other, since they
    decode the same bytes.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)
    kwargs = llm_kwargs(
        mooncake_pool,
        kv_cache_compression_config=ColdPageQuantizationCompressionConfig(quant=quant),
    )

    cold = LLM(**kwargs)
    try:
        cold.generate([PROMPT], sampling_params)
    finally:
        cold.shutdown()
    assert codec_calls["encode"] > 0, "The engine published no page through the cold-page codec."
    assert matched_token_counts and not any(matched_token_counts), (
        f"The first run was not a cold start (matched counts {matched_token_counts})."
    )

    replays = []
    for _ in range(2):
        matched_token_counts.clear()
        decoded_before = codec_calls["decode"]
        warm = LLM(**kwargs)
        try:
            replays.append(list(warm.generate([PROMPT], sampling_params)[0].outputs[0].token_ids))
        finally:
            warm.shutdown()
        assert matched_token_counts and max(matched_token_counts) > 0, (
            "A replaying engine read nothing back from the pool."
        )
        assert codec_calls["decode"] > decoded_before, (
            "The pages read back were not decoded by the cold-page codec."
        )

    assert replays[0] == replays[1], (
        f"Two engines decoding the same stored {quant} pages generated different tokens: "
        f"{replays[0]} against {replays[1]}."
    )


@pytest.mark.threadleak(enabled=False)
def test_mooncake_e2e_async_load_matches_sync_tokens(
    single_process_worker, mooncake_pool, connector_answers
):
    """A prefix loaded on background threads replays like one loaded in the iteration.

    The cold engine computes and publishes the prompt synchronously. The warm
    engine reads the same pool with `async_load` and two load threads, so the
    request is parked while a load thread fills its pages through that thread's
    own staging slots, and only rejoins the batch once they landed. Pages reported before they
    landed, or scattered into the wrong slots, diverge early.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)

    cold = LLM(**llm_kwargs(mooncake_pool))
    try:
        cold_output = cold.generate([PROMPT], sampling_params)
    finally:
        cold.shutdown()
    assert connector_answers and not any(tokens for tokens, _ in connector_answers), (
        f"The first run already found tokens in the pool (answers {connector_answers}), "
        "so it was not a cold start and the comparison below is meaningless."
    )
    connector_answers.clear()

    # The module's tests share this config, so it is restored whatever happens.
    _set_client_settings(mooncake_pool.config_path, async_load=True, async_load_workers=2)
    try:
        warm = LLM(**llm_kwargs(mooncake_pool))
        try:
            warm_output = warm.generate([PROMPT], sampling_params)
        finally:
            warm.shutdown()
    finally:
        _set_client_settings(mooncake_pool.config_path, async_load=False, async_load_workers=1)

    hits = [(tokens, asynchronous) for tokens, asynchronous in connector_answers if tokens]
    assert hits, (
        f"The second engine read nothing back from the pool (answers {connector_answers}), "
        "so it recomputed the prefix and this test would pass with the connector disabled."
    )
    assert all(asynchronous for _, asynchronous in hits), (
        f"The second engine offered a prefix synchronously (answers {connector_answers}), "
        "so async_load did not reach its scheduler adapter."
    )

    assert_tokens_agree(
        list(cold_output[0].outputs[0].token_ids),
        list(warm_output[0].outputs[0].token_ids),
        context="Prefix reuse through asynchronous loads",
    )


@pytest.mark.skip_less_device(2)
@pytest.mark.threadleak(enabled=False)
def test_mooncake_e2e_prefix_reuse_across_tensor_parallel_ranks(mooncake_pool):
    """Save and reuse at TP 2, where each rank owns a shard of every page.

    Three things only break above one rank. Keys are namespaced per rank, so a
    shard written under the wrong name is never found again. The save thread
    starts on device 0 and has to adopt the rank's device, or every rank but
    zero fails its copies. And a prefix only counts when every rank's shard is
    present, so a lookup that asked about one rank alone would hand out pages
    the others never saved.

    The leader runs in a spawned process here, so its matched-token answers are
    not observable. What is observable is that both ranks joined the pool and
    that the replayed tokens agree, and a rank whose saves failed reports the
    error on the next connector call rather than silently writing nothing.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)
    kwargs = llm_kwargs(mooncake_pool, tensor_parallel_size=2)

    cold = LLM(**kwargs)
    try:
        cold_output = cold.generate([PROMPT], sampling_params)
    finally:
        cold.shutdown()

    segments = read_segments(mooncake_pool.run_dir)
    assert {record.rank for record in segments} == {0, 1}, (
        "Both ranks should have joined the pool, but the ledger records ranks "
        f"{sorted(record.rank for record in segments)}. A rank that never opened a "
        "store handle stores no shard, and every prefix it is asked about reads as "
        "a miss."
    )

    warm = LLM(**kwargs)
    try:
        warm_output = warm.generate([PROMPT], sampling_params)
    finally:
        warm.shutdown()

    assert_tokens_agree(
        list(cold_output[0].outputs[0].token_ids),
        list(warm_output[0].outputs[0].token_ids),
        context="Prefix reuse at TP 2",
    )


def _segment_record_stamps(run_dir: str) -> dict:
    """Each segment record under `run_dir`, with the inode and time it was last written."""
    stamps = {}
    for path in glob.glob(os.path.join(segments_dir(run_dir), "*.json")):
        with contextlib.suppress(FileNotFoundError):
            info = os.stat(path)
            stamps[path] = (info.st_ino, info.st_mtime_ns)
    return stamps


def _records_since(run_dir: str, stamps: dict) -> set:
    """(rank, role) of each segment record new or rewritten since `stamps` was taken.

    Not a count of records: a record is named by host and pid, and the test
    session reuses MPI worker processes across engines, so an engine can
    rewrite an earlier engine's record instead of adding one. A rewrite renames
    a new file into place, which changes the inode.
    """
    records = set()
    for path, stamp in _segment_record_stamps(run_dir).items():
        if stamps.get(path) != stamp:
            with open(path) as handle:
                record = json.load(handle)
            records.add((int(record["rank"]), str(record["role"])))
    return records


def _ranks_recorded_since(run_dir: str, stamps: dict) -> set:
    """Ranks whose segment record is new or rewritten since `stamps` was taken."""
    return {rank for rank, _ in _records_since(run_dir, stamps)}


def _owner_rows(stats, owner: int) -> list:
    """One attention-DP owner's iteration statistics.

    Under attention DP rank 0 reports one row per owner, each tagged with
    `attentionDpRank` and carrying that owner's batch counters.
    """
    return [entry for entry in stats if entry.get("attentionDpRank", 0) == owner]


def _rank0_rows(stats) -> list:
    """Rank 0's iteration statistics; connector and KV cache counters ride on these only."""
    return _owner_rows(stats, 0)


def _connector_cached_tokens(stats) -> int:
    """Prompt tokens rank 0's connector served, summed over iteration statistics."""
    return sum(entry.get("iterConnectorCachedTokens", 0) for entry in _rank0_rows(stats))


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("disable_overlap_scheduler", [False, True])
@pytest.mark.skip_less_device(2)
def test_mooncake_e2e_prefix_reuse_on_attention_dp_consumers(
    mooncake_pool: SimpleNamespace, disable_overlap_scheduler: bool
) -> None:
    """Attention-DP consumers reuse full-head pages from a single-rank producer.

    Both layouts key pages as attention shard 0 of 1. The warm engine starts
    with empty GPU caches and serves four copies with one request per owner
    at a time. Rank 0 must load pages from the pool and preserve generation.
    The consumer role avoids unsupported aggregated attention-DP publication.
    Cross-owner publication is separately covered by the real-pool unit tests.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)
    cold = LLM(**llm_kwargs(mooncake_pool))
    try:
        cold_output = cold.generate([PROMPT], sampling_params)
    finally:
        cold.shutdown()
    cold_token_ids = list(cold_output[0].outputs[0].token_ids)

    records_before = _segment_record_stamps(mooncake_pool.run_dir)
    # Workers read their role from the rendered client config that
    # `MOONCAKE_CONFIG_PATH` names, which takes precedence over `llm_args`.
    with open(mooncake_pool.config_path) as handle:
        rendered_role = json.load(handle).get("role", "both")
    _set_client_settings(mooncake_pool.config_path, role="consumer")
    try:
        warm = LLM(
            **llm_kwargs(
                mooncake_pool,
                tensor_parallel_size=2,
                enable_attention_dp=True,
                max_batch_size=1,
                disable_overlap_scheduler=disable_overlap_scheduler,
                enable_iter_perf_stats=True,
                iter_stats_max_iterations=-1,
                kv_connector_config=KvCacheConnectorConfig(
                    connector="mooncake-store",
                    mooncake_store=mooncake_pool.config.model_copy(update={"role": "consumer"}),
                ),
            )
        )
        try:
            warm_outputs = warm.generate([PROMPT] * 4, sampling_params)
            warm_stats = warm.get_stats(timeout=30)
        finally:
            warm.shutdown()
    finally:
        _set_client_settings(mooncake_pool.config_path, role=rendered_role)
    joined = _records_since(mooncake_pool.run_dir, records_before)
    assert joined == {(0, "consumer"), (1, "consumer")}, (
        f"Expected both attention-DP ranks as consumers, got {sorted(joined)}."
    )
    assert warm_stats, "The warm engine returned no iteration statistics to assert on."
    assert _connector_cached_tokens(warm_stats) > 0, (
        "Rank 0 recomputed the prefix instead of reading the producer's full-head pages."
    )
    for index, output in enumerate(warm_outputs):
        assert_tokens_agree(
            cold_token_ids,
            list(output.outputs[0].token_ids),
            context=f"Copy {index} replayed under attention DP",
        )


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skip_less_device(2)
def test_mooncake_e2e_work_aware_routing_under_attention_dp(mooncake_pool: SimpleNamespace) -> None:
    """Serve attention-DP requests through the work-aware router.

    PyExecutor hands every attention-DP fetch to the router together with the
    ranks pop_requests planned, so this is the path that breaks when the router
    and the executor disagree on that contract. The router is built only when the
    connector reports shares_prefixes_across_ranks, which a mooncake_store consumer
    does: it loads, and saving nothing, it runs no host-tier chain (the unit test
    test_work_aware_routing_follows_the_worker_through_the_manager pins that
    decision, which this test cannot observe). Four copies of one prompt go
    to an engine with one request slot per owner: every copy must finish with the
    tokens of the first, and each owner must have prefilled one, so the router
    placed requests on both owners rather than stalling or crashing the fetch.
    The pool starts empty and the consumer role prevents unsupported aggregated
    ADP writes; this exercises routing and prefill, not a pool-hit speedup.
    """
    sampling_params = SamplingParams(max_tokens=32, ignore_eos=True)
    records_before = _segment_record_stamps(mooncake_pool.run_dir)
    # Workers read their role from the rendered client config that
    # `MOONCAKE_CONFIG_PATH` names, which takes precedence over `llm_args`.
    with open(mooncake_pool.config_path) as handle:
        rendered_role = json.load(handle).get("role", "both")
    _set_client_settings(mooncake_pool.config_path, role="consumer")
    try:
        llm = LLM(
            **llm_kwargs(
                mooncake_pool,
                tensor_parallel_size=2,
                enable_attention_dp=True,
                kv_connector_config=KvCacheConnectorConfig(
                    connector="mooncake-store",
                    mooncake_store=mooncake_pool.config.model_copy(update={"role": "consumer"}),
                ),
                attention_dp_config=AttentionDpConfig(enable_work_aware_routing=True),
                max_batch_size=1,
                enable_iter_perf_stats=True,
                # Keep every iteration rather than the most recent 1000.
                iter_stats_max_iterations=-1,
            )
        )
        try:
            outputs = llm.generate([PROMPT] * 4, sampling_params)
            stats = llm.get_stats(timeout=30)
        finally:
            llm.shutdown()
    finally:
        _set_client_settings(mooncake_pool.config_path, role=rendered_role)
    joined = _records_since(mooncake_pool.run_dir, records_before)
    assert joined == {(0, "consumer"), (1, "consumer")}, (
        f"Expected both attention-DP ranks as consumers, got {sorted(joined)}."
    )

    token_ids = [list(output.outputs[0].token_ids) for output in outputs]
    for index, replayed in enumerate(token_ids[1:], start=1):
        assert_tokens_agree(
            token_ids[0], replayed, context=f"Copy {index} routed by the work-aware router"
        )
    for owner in (0, 1):
        context_tokens = sum(
            entry.get("inflightBatchingStats", {}).get("numCtxTokens", 0)
            for entry in _owner_rows(stats, owner)
        )
        assert context_tokens > 0, (
            f"Owner {owner} prefilled nothing, so the work-aware router did not "
            "place a copy on every owner."
        )


@pytest.mark.threadleak(enabled=False)
def test_mooncake_e2e_chunked_prefill_survives_a_small_cache(mooncake_pool):
    """Chunked prefill against a cache too small to hold every request.

    This is the preemption path the connector complicates: a victim's pages may
    still be under an outstanding save, so `preempt_request` declines and parks
    the request until the save drains. Get that wrong and the run either stalls,
    or frees pages the connector is still reading and stores KV that belongs to
    a different request.

    The reference run differs only in cache size and the connector, so the
    chunking is the same on both sides.

    Unlike its neighbours this one leaves the worker in its own process. The
    iteration statistics it asserts on reach the caller over RPC, and an
    in-process worker has no RPC server to answer, so they come back empty.

    The bound on context tokens is what makes this more than a liveness check.
    Chunks partition a prompt, so each prompt token is prefilled once when
    nothing is preempted, and a victim that recomputes adds another pass over
    the same tokens. Saves are write-through, so a resumed victim should find
    its prefix in the pool and load it instead, which is what keeps the count
    near one pass and is the behaviour this bound confirms.
    """
    # Distinct prefixes, so the requests compete for cache rather than sharing
    # pages. A page is only reclaimed when a generating request cannot get one,
    # so the pressure has to come from decode growth rather than prompt length:
    # these six fit at admission and outgrow the cache while generating.
    prompts = [f"{index}. {PROMPT} " * 2 for index in range(6)]
    sampling_params = SamplingParams(max_tokens=256, ignore_eos=True)
    # `max_seq_len` bounds the warmup allocation, which would otherwise size
    # itself against this model's 40k position limit and dwarf the cache below.
    # `max_batch_size` has to exceed the number of prompts, or the scheduler
    # limits concurrency before the cache does and nothing is ever preempted.
    engine = dict(
        enable_chunked_prefill=True,
        max_num_tokens=256,
        max_batch_size=8,
        max_seq_len=1024,
    )

    reference = LLM(
        **llm_kwargs(
            mooncake_pool,
            kv_connector_config=None,
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.3, use_kv_cache_manager_v2=True
            ),
            **engine,
        )
    )
    try:
        reference_outputs = reference.generate(prompts, sampling_params)
    finally:
        reference.shutdown()

    segments_before = len(read_segments(mooncake_pool.run_dir))
    llm = LLM(
        **llm_kwargs(
            mooncake_pool,
            enable_iter_perf_stats=True,
            # Keep every iteration rather than the most recent 1000, so the
            # sums below cover the whole run.
            iter_stats_max_iterations=-1,
            # Bounds a V2 cache, which max_tokens does not; 256MiB is roughly 2300 tokens.
            kv_cache_config=KvCacheConfig(
                max_gpu_total_bytes=256 << 20, use_kv_cache_manager_v2=True
            ),
            **engine,
        )
    )
    try:
        outputs = llm.generate(prompts, sampling_params)
        stats = llm.get_stats(timeout=30)
    finally:
        llm.shutdown()

    # Every sum below is over this list, so an empty one would make them all
    # read zero and report that as a scheduler result.
    assert stats, "The engine returned no iteration statistics to assert on."

    # The assertions below are about the scheduler, so a connector that did
    # nothing would satisfy them. This run's own rank reaching the ledger is
    # the evidence that the pool was in the loop, counted against a reading
    # from before the engine started because the ledger outlives one test.
    assert len(read_segments(mooncake_pool.run_dir)) > segments_before, (
        "This run's rank recorded nothing, so the connector never opened the store "
        "and no save was ever in flight for a preemption to wait on."
    )

    for index, (reference_output, output) in enumerate(zip(reference_outputs, outputs)):
        assert_tokens_agree(
            list(reference_output.outputs[0].token_ids),
            list(output.outputs[0].token_ids),
            context=f"Request {index} under preemption",
        )

    inflight = [entry.get("inflightBatchingStats", {}) for entry in stats]
    paused = sum(entry.get("numPausedRequests", 0) for entry in inflight)
    assert paused > 0, (
        f"No request was ever paused across {len(stats)} iterations, so the "
        "cache was not small enough to reach the preemption path and this test "
        "exercised nothing."
    )

    prompt_tokens = sum(len(output.prompt_token_ids) for output in reference_outputs)
    context_tokens = sum(entry.get("numCtxTokens", 0) for entry in inflight)
    # One recompute per request is expected; a loop of them is not.
    budget = 3 * prompt_tokens
    assert context_tokens <= budget, (
        f"The engine prefilled {context_tokens} context tokens for {prompt_tokens} "
        f"prompt tokens, past the {budget}-token budget. Requests are being "
        "preempted and recomputed repeatedly rather than making progress."
    )


#: Target and one-model draft checkpoints under `LLM_MODELS_ROOT`, per drafter:
#: the pair the single-GPU disaggregated EAGLE3 test serves.
SPECULATIVE_PREFILL_MODELS = {
    "eagle3": ("Qwen3/Qwen3-8B", "Qwen3/qwen3_8b_eagle3"),
}


# Two 8B engines, a context and a generation server, share the device.
@pytest.mark.skip_less_device_memory(80000)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("drafter", ["eagle3"])
def test_mooncake_e2e_speculative_prefill_reuse(
    single_process_worker, mooncake_pool, matched_token_counts, drafter
):
    """A disaggregated context server with a one-model draft replays a prefix it stored.

    One-model EAGLE3 keeps its draft layers in the target KV cache, so a page
    the pool serves carries draft KV as well, keyed by the prompt token the
    draft reads past each block. The draft token a context pass hands to the
    generation server is computed from that draft KV: were the draft layers
    missing from the layout registered with the connector, or keyed without
    their lookahead, the warm engine's drafts would degenerate rather than tie.
    So the first token and the first draft token of every prompt must agree
    between a cold and a warm context engine, and so must the generation the
    generation server continues from each.

    Chunked prefill below the prompt length exercises the KV slots one-model
    speculation allocates past every chunk, which must not be published before
    a pass computes them. A request that is not context-only is refused at
    admission, and the engine keeps serving afterwards.

    Both engines run in this process, so the generation server pulls each
    context request's KV and the context engine shuts down with nothing in
    flight. The generation server keeps no local prefix between the passes, so
    each continuation reads only the KV its own context pass handed over. The
    pool keys these pages under the module's model key, inside a namespace of
    this test's own.
    """
    target, draft = SPECULATIVE_PREFILL_MODELS[drafter]

    def engine(*, context: bool) -> dict:
        """One engine's settings; each gets a speculative config of its own to resolve."""
        settings = dict(
            model=f"{llm_models_root()}/{target}",
            speculative_config=Eagle3DecodingConfig(
                max_draft_len=3, speculative_model=f"{llm_models_root()}/{draft}"
            ),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
            max_batch_size=4,
            # Bounds the warmup allocation, which would otherwise size itself
            # against the checkpoint's position limit.
            max_seq_len=1024,
        )
        if context:
            # Two blocks per chunk, shorter than every prompt.
            settings.update(enable_chunked_prefill=True, max_num_tokens=64)
            return llm_kwargs(mooncake_pool, **settings)
        # The cold and warm passes share this engine and its prompts. With local
        # block reuse it would keep the cold pass's prefix pages, and the
        # receiver would skip those on the warm pass, so the warm continuation
        # could read the cold prefix rather than the one the warm context
        # engine restored from the pool.
        return llm_kwargs(
            mooncake_pool,
            kv_connector_config=None,
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.2,
                use_kv_cache_manager_v2=True,
                enable_block_reuse=False,
            ),
            **settings,
        )

    # Distinct from their first token, so no prompt reuses another's blocks.
    prompts = [f"{index}. {PROMPT}" for index in range(3)]
    generation_tokens = 16

    def serve(context, generation):
        """Prefill on `context`, continue on `generation`, and return what each produced.

        Each pass gets sampling parameters of its own: `LLM.generate_async`
        sets a context-only request's `max_tokens` to one in place, and a GEN
        request sharing that object would finish on its transferred first
        token without decoding past the restored KV.
        """
        context_outputs = context.generate(
            prompts,
            SamplingParams(max_tokens=1, ignore_eos=True),
            disaggregated_params=[
                DisaggregatedParams(request_type="context_only") for _ in prompts
            ],
        )
        handoffs = []
        for output in context_outputs:
            params = output.disaggregated_params
            assert params is not None and params.request_type == "context_only"
            assert params.first_gen_tokens, "The context pass handed over no first token."
            assert params.draft_tokens, (
                "The context pass handed over no draft tokens, so the draft layers "
                "never ran and this test cannot see the draft KV it is about."
            )
            handoffs.append((list(params.first_gen_tokens), list(params.draft_tokens)))
            params.request_type = "generation_only"
        generation_outputs = generation.generate(
            prompts,
            SamplingParams(max_tokens=generation_tokens, ignore_eos=True),
            disaggregated_params=[output.disaggregated_params for output in context_outputs],
        )
        generations = [list(output.outputs[0].token_ids) for output in generation_outputs]
        for index, tokens in enumerate(generations):
            assert len(tokens) == generation_tokens, (
                f"Prompt {index}: the generation server produced {len(tokens)} tokens, "
                f"not {generation_tokens}, so it did not decode past the restored KV."
            )
        return handoffs, generations

    generation = LLM(**engine(context=False))
    try:
        cold = LLM(**engine(context=True))
        try:
            cold_handoffs, cold_generations = serve(cold, generation)
        finally:
            cold.shutdown()

        assert matched_token_counts and not any(matched_token_counts), (
            f"The cold context engine already found tokens in the pool (matched "
            f"counts {matched_token_counts}), so the comparison below is meaningless."
        )
        matched_token_counts.clear()

        warm = LLM(**engine(context=True))
        try:
            with pytest.raises(RequestError, match="context-only"):
                warm.generate([PROMPT], SamplingParams(max_tokens=4))
            warm_handoffs, warm_generations = serve(warm, generation)
        finally:
            warm.shutdown()
    finally:
        generation.shutdown()

    assert matched_token_counts and max(matched_token_counts) > 0, (
        f"The warm context engine read nothing back from the pool (matched counts "
        f"{matched_token_counts}), so it recomputed every prefix and this test "
        "would pass with the connector disabled."
    )
    for index, (cold_handoff, warm_handoff) in enumerate(zip(cold_handoffs, warm_handoffs)):
        (cold_first, cold_drafts), (warm_first, warm_drafts) = cold_handoff, warm_handoff
        assert warm_first == cold_first, (
            f"Prompt {index}: the first token changed from {cold_first} to {warm_first} "
            "once the prefix came from the pool."
        )
        assert warm_drafts[0] == cold_drafts[0], (
            f"Prompt {index}: the first draft token changed from {cold_drafts} to "
            f"{warm_drafts} once the prefix came from the pool, so the draft read "
            "draft KV that was missing or belonged to other tokens."
        )
    for index, (cold_tokens, warm_tokens) in enumerate(zip(cold_generations, warm_generations)):
        assert_tokens_agree(
            cold_tokens, warm_tokens, context=f"Prompt {index} continued after a warm prefill"
        )
