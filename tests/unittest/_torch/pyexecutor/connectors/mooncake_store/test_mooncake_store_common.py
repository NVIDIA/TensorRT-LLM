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
"""Unit tests for the Mooncake store pieces every deployment shares.

Covers how a block of tokens becomes a store key, how the JSON config is read,
the address a rank registers its segment under, and the pinned host slots
pages pass through where GPUDirect RDMA is unavailable.

Runs without a Mooncake installation: the store handle is replaced by an
in-process fake that records what it was handed.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import config as config_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import master as master_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation as validation_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    DEFAULT_STAGING_BUFFER_BYTES,
    MooncakeStoreConnectorConfig,
    StoreRole,
    local_address,
    parse_size,
    split_address,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import (
    BlockHashChain,
    KeyNamespace,
    ReuseScope,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.master import PoolManifest
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.staging import (
    HostStagingPool,
    describe_batch_for_get,
    plan_slot_geometry,
    stage_batch_for_put,
    unstage_batch_after_get,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.validation import (
    NODE_BUDGET_RESERVE_BYTES,
    validate_node_budget,
    validate_staging_allocation,
)
from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4

#: Device addresses the staging tests gather from and scatter back to. Never
#: dereferenced: the copies are recorded rather than issued.
PAGE_ADDRESSES = [0xA000, 0xB000]
PAGE_SIZES = [64, 128]
PAGE_BYTES = sum(PAGE_SIZES)


# ---- fixtures and fakes ----


class FakeStore:
    """Records buffer registrations, nothing more.

    Staging only ever asks the store to register its host buffer; the transfer
    calls belong to the connector.
    """

    def __init__(self, register_status=0, unregister_status=0):
        self.registered = []
        self.unregistered = []
        self._register_status = register_status
        self._unregister_status = unregister_status

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return self._register_status

    def unregister_buffer(self, address):
        self.unregistered.append(address)
        return self._unregister_status


@pytest.fixture
def store_config(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "test-model",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    return path


@pytest.fixture
def staged_copies(monkeypatch):
    """Record the copies staging would issue, instead of running them."""
    copies = []
    monkeypatch.setattr(
        staging_module,
        "_memcpy_async",
        lambda dst, src, size, kind, stream: copies.append((int(dst), int(src), int(size))),
    )
    return copies


def make_pool(*, slot_bytes=PAGE_BYTES, num_slots=4, store=None):
    return HostStagingPool(
        slot_bytes=slot_bytes,
        num_slots=num_slots,
        store=store if store is not None else FakeStore(),
        label="save",
    )


# ---- keys ----


def test_hash_chain_is_deterministic_and_prefix_sensitive():
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    first = list(BlockHashChain(TOKENS_PER_BLOCK).extend(tokens))
    second = list(BlockHashChain(TOKENS_PER_BLOCK).extend(tokens))
    assert first == second

    # Changing a token in block 0 must change every hash after it, which is what
    # makes a key safe to share: a hit implies the whole prefix matched.
    altered = list(tokens)
    altered[0] += 1
    changed = list(BlockHashChain(TOKENS_PER_BLOCK).extend(altered))
    assert all(a != b for a, b in zip(first, changed))


def test_hash_chain_ignores_partial_trailing_block():
    full = list(range(2 * TOKENS_PER_BLOCK))
    chain = BlockHashChain(TOKENS_PER_BLOCK)
    assert len(chain.extend(full)) == 2
    assert len(chain.extend(full + [99])) == 2


def test_hash_chain_extends_incrementally():
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    incremental = BlockHashChain(TOKENS_PER_BLOCK)
    for end in range(0, len(tokens) + 1, TOKENS_PER_BLOCK):
        incremental.extend(tokens[:end])
    assert list(incremental.hashes) == list(BlockHashChain(TOKENS_PER_BLOCK).extend(tokens))


def test_hash_chain_separates_cache_salts():
    tokens = list(range(TOKENS_PER_BLOCK))
    unsalted = BlockHashChain(TOKENS_PER_BLOCK).extend(tokens)
    salted = BlockHashChain(TOKENS_PER_BLOCK, scope=ReuseScope(cache_salt="tenant-a")).extend(
        tokens
    )
    other = BlockHashChain(TOKENS_PER_BLOCK, scope=ReuseScope(cache_salt="tenant-b")).extend(tokens)
    assert unsalted[0] != salted[0] != other[0]
    assert salted[0] != other[0]


def test_reuse_scope_distinguishes_absent_empty_and_zero_salts():
    """Salt equality is exact: no salt, an empty salt and "0" are three scopes."""
    seeds = {
        ReuseScope().seed(),
        ReuseScope(cache_salt="").seed(),
        ReuseScope(cache_salt="0").seed(),
        ReuseScope(cache_salt="\x00").seed(),
    }
    assert len(seeds) == 4


def test_reuse_scope_fields_cannot_be_confused_for_one_another():
    """A scope's seed reads its fields apart, however their bytes line up.

    The parts are length-prefixed for this reason: concatenating them raw would
    let a salt spell out an adapter id, or one media digest spell out two.
    """
    seeds = {
        ReuseScope(cache_salt="a").seed(),
        ReuseScope(multimodal_digests=(b"a",)).seed(),
        ReuseScope(multimodal_digests=(b"ab",)).seed(),
        ReuseScope(multimodal_digests=(b"a", b"b")).seed(),
        ReuseScope(cache_salt="a", multimodal_digests=(b"b",)).seed(),
        ReuseScope(cache_salt="ab").seed(),
    }
    assert len(seeds) == 6


def test_hash_chain_rejects_shrinking_token_list():
    chain = BlockHashChain(TOKENS_PER_BLOCK)
    chain.extend(list(range(2 * TOKENS_PER_BLOCK)))
    with pytest.raises(ValueError, match="shrank"):
        chain.extend(list(range(TOKENS_PER_BLOCK)))


def _reference_chain(scope: ReuseScope, tokens, tokens_per_block: int):
    """A frozen copy of the per-token encoding stored keys were first written with.

    Each block is blake2b-128 over its parent and its tokens as signed 8-byte
    little-endian ids, starting from the scope's seed. Kept here, rather than
    read from the module, so that a change to how the chain encodes tokens
    cannot also change what it is checked against.
    """

    def digest(*parts: bytes) -> bytes:
        hasher = hashlib.blake2b(digest_size=16)
        for part in parts:
            hasher.update(part)
        return hasher.digest()

    parent = scope.seed()
    hashes = []
    for start in range(0, len(tokens) - tokens_per_block + 1, tokens_per_block):
        block = tokens[start : start + tokens_per_block]
        parent = digest(parent, b"".join(int(t).to_bytes(8, "little", signed=True) for t in block))
        hashes.append(parent)
    return hashes


@pytest.mark.parametrize(
    "scope",
    [
        ReuseScope(),
        ReuseScope(cache_salt="tenant-a"),
        ReuseScope(multimodal_digests=(b"\x01" * 32,)),
    ],
    ids=["unscoped", "cache_salt", "multimodal"],
)
def test_hash_chain_keeps_the_stored_key_encoding(scope):
    """Pages already in a pool stay addressable however the chain encodes tokens.

    The token list covers both ends of int64 and -1, and is fed in pieces that
    end mid-block, so incremental extension is checked against the same
    reference as a single pass.
    """
    tokens = [7, -1, 2**63 - 1, -(2**63), 0, 151_000] * 5 + list(range(23))
    expected = _reference_chain(scope, tokens, TOKENS_PER_BLOCK)
    assert len(expected) == len(tokens) // TOKENS_PER_BLOCK

    chain = BlockHashChain(TOKENS_PER_BLOCK, scope=scope)
    for end in (5, 6, 17, len(tokens)):
        chain.extend(tokens[:end])
    assert list(chain.hashes) == expected
    # Extending again with no new block leaves the chain as it is.
    assert list(chain.extend(tuple(tokens))) == expected
    # A tuple encodes like a list; a fresh chain makes it encode every block.
    from_tuple = BlockHashChain(TOKENS_PER_BLOCK, scope=scope)
    assert list(from_tuple.extend(tuple(tokens))) == expected


def test_hash_chain_golden_digest():
    """Pinned keys, captured from the per-token encoding before it was replaced.

    A change here changes every key a deployment has stored, so pages written
    by an older build stop being found. Regenerating these from the code under
    test would prove nothing.
    """
    assert [h.hex() for h in BlockHashChain(4).extend(list(range(8)))] == [
        "2e8c598e5152642e1a12a2345cedf3e3",
        "4c62122a866d675f3f436e12723d692a",
    ]
    salted = BlockHashChain(2, scope=ReuseScope(cache_salt="tenant-a"))
    assert [h.hex() for h in salted.extend([-1, 2**63 - 1, -(2**63), 0])] == [
        "4308a783baf926ba62be9f96df5db867",
        "3205a431e8c69e7077da3e22ce5b56da",
    ]
    multimodal = BlockHashChain(3, scope=ReuseScope(multimodal_digests=(b"\x01" * 32,)))
    assert [h.hex() for h in multimodal.extend([151_000, 7, -5, 2**40, 0, 1, 99])] == [
        "9e3d925110ea5d2fc057a7874a546f11",
        "29d8726fadccb94fc9beacdde9042f0a",
    ]


@pytest.mark.parametrize("token", [2**63, -(2**63) - 1], ids=["above", "below"])
def test_hash_chain_rejects_tokens_outside_int64(token):
    """A token id no 8-byte key can encode is refused, and leaves the chain as it was."""
    chain = BlockHashChain(TOKENS_PER_BLOCK)
    chain.extend(list(range(TOKENS_PER_BLOCK)))
    before = list(chain.hashes)
    tokens = list(range(TOKENS_PER_BLOCK)) + [0] * (TOKENS_PER_BLOCK - 1) + [token]
    with pytest.raises(OverflowError):
        chain.extend(tokens)
    assert list(chain.hashes) == before


@pytest.mark.parametrize("lookahead", [1, TOKENS_PER_BLOCK + 1])
def test_hash_chain_requires_lookahead_and_matches_incremental_extension(lookahead):
    """A block is hashed once the draft's lookahead past it is in the prompt too."""
    tokens = list(range(4 * TOKENS_PER_BLOCK + lookahead))
    chain = BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=lookahead)
    assert chain.prompt_lookahead == lookahead
    assert list(chain.extend(tokens[: TOKENS_PER_BLOCK + lookahead - 1])) == []
    assert len(chain.extend(tokens[: TOKENS_PER_BLOCK + lookahead])) == 1
    for end in range(TOKENS_PER_BLOCK + lookahead + 1, len(tokens) + 1):
        chain.extend(tokens[:end])
    assert len(chain.hashes) == 4
    one_shot = BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=lookahead).extend(tokens)
    assert list(chain.hashes) == list(one_shot)

    # The last lookahead token of block 0 is part of its identity; the token
    # after it is not.
    covered = list(tokens)
    covered[TOKENS_PER_BLOCK + lookahead - 1] += 1000
    assert (
        chain.hashes[0]
        != BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=lookahead).extend(covered)[0]
    )
    beyond = list(tokens)
    beyond[TOKENS_PER_BLOCK + lookahead] += 1000
    assert (
        chain.hashes[0]
        == BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=lookahead).extend(beyond)[0]
    )


def test_hash_chain_rejects_negative_lookahead():
    with pytest.raises(ValueError, match="prompt_lookahead"):
        BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=-1)


def test_hash_chain_lookahead_separates_keys():
    """Servers whose drafts read different lookaheads never share a page.

    Nor does a speculative server share one with a server without a draft, and
    the request scope still separates keys under a lookahead.
    """
    tokens = list(range(3 * TOKENS_PER_BLOCK))
    first_blocks = {
        BlockHashChain(TOKENS_PER_BLOCK, prompt_lookahead=lookahead).extend(tokens)[0]
        for lookahead in (0, 1, 2)
    }
    assert len(first_blocks) == 3

    scopes = [
        ReuseScope(),
        ReuseScope(cache_salt="tenant-a"),
        ReuseScope(cache_salt="tenant-b"),
        ReuseScope(multimodal_digests=(b"\x01" * 32,)),
        ReuseScope(multimodal_digests=(b"\x02" * 32,)),
    ]
    scoped = {
        BlockHashChain(TOKENS_PER_BLOCK, scope=scope, prompt_lookahead=1).extend(tokens)[0]
        for scope in scopes
    }
    assert len(scoped) == len(scopes)


def _hand_built_chain(lookahead, cache_salt, multimodal_digests, tokens, tokens_per_block):
    """Expected key bytes, built from the specification rather than from `ReuseScope`.

    The seed is blake2b-128 over the length-framed, presence-tagged salt and
    the multimodal digests. A non-zero lookahead re-digests it with
    `b"prompt-lookahead"` and the lookahead as 8 little-endian bytes. Each block
    is then blake2b-128 over its parent and its tokens plus the lookahead tokens
    after it, as signed 8-byte little-endian ids, at a one-block stride.
    """

    def digest(*parts: bytes) -> bytes:
        hasher = hashlib.blake2b(digest_size=16)
        for part in parts:
            hasher.update(part)
        return hasher.digest()

    salt_bytes = b"\x00" if cache_salt is None else b"\x01" + cache_salt.encode("utf-8")
    framed = b"".join(
        len(part).to_bytes(4, "little") + part for part in (salt_bytes, *multimodal_digests)
    )
    parent = digest(framed)
    if lookahead:
        parent = digest(parent, b"prompt-lookahead", lookahead.to_bytes(8, "little"))
    hashes = []
    for start in range(0, len(tokens) - lookahead - tokens_per_block + 1, tokens_per_block):
        window = tokens[start : start + tokens_per_block + lookahead]
        parent = digest(parent, b"".join(t.to_bytes(8, "little", signed=True) for t in window))
        hashes.append(parent)
    return hashes


@pytest.mark.parametrize(
    "lookahead, cache_salt, multimodal_digests",
    [
        (0, None, ()),
        (0, "tenant-a", ()),
        (0, None, (b"\x01" * 32,)),
        (1, None, ()),
        (3, None, ()),
        (1, "tenant-a", ()),
        (3, None, (b"\x01" * 32,)),
    ],
    ids=[
        "no_lookahead",
        "no_lookahead_salted",
        "no_lookahead_multimodal",
        "lookahead_1",
        "lookahead_3",
        "lookahead_1_salted",
        "lookahead_3_multimodal",
    ],
)
def test_hash_chain_key_bytes_follow_the_framed_scope_and_lookahead(
    lookahead, cache_salt, multimodal_digests
):
    """Pins the bytes of every stored key, with and without a draft lookahead.

    Lookahead 0 pins the keys pools already hold. The token list covers both
    ends of int64 and -1, and is fed in pieces that end mid-block.
    """
    tokens = [7, -1, 2**63 - 1, -(2**63), 0, 151_000] * 5 + list(range(23))
    expected = _hand_built_chain(
        lookahead, cache_salt, multimodal_digests, tokens, TOKENS_PER_BLOCK
    )
    assert len(expected) == (len(tokens) - lookahead) // TOKENS_PER_BLOCK

    scope = ReuseScope(cache_salt=cache_salt, multimodal_digests=multimodal_digests)
    chain = BlockHashChain(TOKENS_PER_BLOCK, scope=scope, prompt_lookahead=lookahead)
    for end in (5, 6, 17, len(tokens)):
        chain.extend(tokens[:end])
    assert list(chain.hashes) == expected
    one_shot = BlockHashChain(TOKENS_PER_BLOCK, scope=scope, prompt_lookahead=lookahead)
    assert list(one_shot.extend(tuple(tokens))) == expected


def test_key_namespace_separates_every_dimension():
    base = dict(
        namespace="trtllm",
        model_key="m",
        rank=0,
        world_size=2,
        layer_group_id=0,
        tokens_per_block=32,
        bytes_per_page=1024,
    )
    block_hash = b"\x01" * 16
    reference = KeyNamespace(**base).key(block_hash)
    for field, value in [
        ("namespace", "other"),
        ("model_key", "n"),
        ("rank", 1),
        ("world_size", 4),
        ("layer_group_id", 1),
        ("tokens_per_block", 64),
        ("bytes_per_page", 2048),
    ]:
        assert KeyNamespace(**{**base, field: value}).key(block_hash) != reference


def test_key_namespace_group_ignores_rank_and_layer_group():
    """Every page a hit on a block needs shares one eviction group."""
    base = dict(
        namespace="trtllm",
        model_key="m",
        rank=0,
        world_size=2,
        layer_group_id=0,
        tokens_per_block=4,
        bytes_per_page=64,
    )
    block = b"\x01" * 16
    group = KeyNamespace(**base).group(block)

    for field, value in [
        ("rank", 1),
        ("layer_group_id", 3),
        ("tokens_per_block", 8),
        ("bytes_per_page", 128),
    ]:
        assert KeyNamespace(**{**base, field: value}).group(block) == group
    for field, value in [("world_size", 4), ("namespace", "other"), ("model_key", "n")]:
        assert KeyNamespace(**{**base, field: value}).group(block) != group
    assert KeyNamespace(**base).group(b"\x02" * 16) != group
    # The key still names one shard's page.
    assert KeyNamespace(**base).key(block) != KeyNamespace(**{**base, "rank": 1}).key(block)
    assert group == f"trtllm/m/k2/w2/{block.hex()}"


# ---- config ----


def make_llm_args(*, run_dir=None) -> SimpleNamespace:
    """Only the parts of the worker config that config resolution reads."""
    return SimpleNamespace(
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store",
            mooncake_store=SimpleNamespace(run_dir=run_dir),
        )
    )


def resolve_config(run_dir=None) -> MooncakeStoreConnectorConfig:
    """The client config a rank resolves, given what its worker config said."""
    return MooncakeStoreConnectorConfig.resolve(make_llm_args(run_dir=run_dir))


def set_pool_setting(store_config, **settings):
    """Rewrite the rendered client config, as a differently configured server would."""
    raw = json.loads(store_config.read_text())
    raw.update(settings)
    store_config.write_text(json.dumps(raw))


def test_config_reads_sizes_and_staging_from_the_json(store_config):
    """Sizes arrive as unit strings, and staging is off until the JSON asks."""
    config = resolve_config()
    assert config.global_segment_size == 1024**3
    assert config.local_buffer_size == 256 * 1024**2
    assert config.role is StoreRole.BOTH
    assert config.resolve_model_key("/models/ignored") == "test-model"
    assert config.stage_through_host is False

    raw = json.loads(store_config.read_text())
    raw["stage_through_host"] = True
    store_config.write_text(json.dumps(raw))

    config = resolve_config()
    assert config.stage_through_host is True


@pytest.mark.parametrize(
    "role, loads, saves",
    [
        ("both", True, True),
        ("producer", False, True),
        ("consumer", True, False),
        ("capacity", False, False),
    ],
)
def test_config_role_comes_from_the_json(store_config, role, loads, saves):
    """Each server's own config says what it does with the pool.

    There is no environment override: the rendered config carries whatever
    `mooncake_store.role` said, so a second way to set it could only disagree
    with the first.
    """
    set_pool_setting(store_config, role=role)
    config = resolve_config()

    assert config.role is StoreRole(role)
    assert (config.role.loads, config.role.saves) == (loads, saves)
    assert config.capacity_only is (not loads and not saves)


def test_config_rejects_a_role_it_does_not_have(store_config):
    raw = json.loads(store_config.read_text())
    raw["role"] = "donor"
    store_config.write_text(json.dumps(raw))

    with pytest.raises(ValueError, match="not one of"):
        resolve_config()


def test_config_needs_a_pool_described_somewhere(monkeypatch):
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(ValueError, match="MOONCAKE_CONFIG_PATH"):
        resolve_config()


def test_config_falls_back_to_the_run_directory(tmp_path, monkeypatch):
    # A rank an external launcher started was already running when its leader
    # provisioned the pool, so it never inherited the exported path and reads
    # the rendered config out of the run directory its own config names.
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    (tmp_path / "mooncake.json").write_text(
        json.dumps({"master_server_address": "10.0.0.1:50051", "global_segment_size": "8GiB"})
    )

    config = resolve_config(run_dir=str(tmp_path))

    assert config.master_server_address == "10.0.0.1:50051"
    assert config.global_segment_size == 8 * 1024**3


def test_config_run_directory_without_a_rendered_config_still_asks(tmp_path, monkeypatch):
    # An empty run directory means no leader provisioned anything, which is a
    # missing pool rather than a default one.
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(ValueError, match="MOONCAKE_CONFIG_PATH"):
        resolve_config(run_dir=str(tmp_path))


def test_config_env_var_wins_over_the_run_directory(tmp_path, monkeypatch):
    # An externally managed pool stays reachable, since the run directory is
    # only consulted when nothing was passed in.
    named = tmp_path / "external.json"
    named.write_text(json.dumps({"master_server_address": "external:50051"}))
    (tmp_path / "mooncake.json").write_text(
        json.dumps({"master_server_address": "provisioned:50051"})
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(named))

    assert resolve_config(run_dir=str(tmp_path)).master_server_address == "external:50051"


@pytest.mark.parametrize("named", [{}, {"metadata_server": ""}], ids=["omitted", "empty"])
def test_config_metadata_server_falls_back_to_the_handshake(tmp_path, monkeypatch, named):
    # No metadata service means Mooncake's peer-to-peer handshake. An empty
    # connstring is not one of the forms setup accepts, so leaving the field
    # out of a hand-written config must not reach it.
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps({"master_server_address": "127.0.0.1:50051", **named}))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    assert resolve_config().metadata_server == "P2PHANDSHAKE"


def test_config_requires_an_explicit_model_key(store_config, tmp_path, monkeypatch):
    # A default derived from the path would let org-a/model and org-b/model
    # agree on a namespace while disagreeing on what the pages mean.
    path = tmp_path / "no_model_key.json"
    path.write_text(json.dumps({"master_server_address": "127.0.0.1:50051"}))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    config = resolve_config()
    with pytest.raises(ValueError, match="needs a model key"):
        config.resolve_model_key("/models/MiniMax-M3/")


# ---- pool eviction and diagnostics settings ----


def test_config_eviction_settings_default_off_and_read_the_json(store_config):
    config = resolve_config()
    assert config.soft_pin_ttl_ms is None
    assert config.group_blocks is False

    set_pool_setting(store_config, soft_pin_ttl_ms=86400000, group_blocks=True)
    config = resolve_config()
    assert config.soft_pin_ttl_ms == 86400000
    assert config.group_blocks is True

    # An explicit null is the same as leaving the TTL out.
    set_pool_setting(store_config, soft_pin_ttl_ms=None)
    assert resolve_config().soft_pin_ttl_ms is None


@pytest.mark.parametrize("ttl", [0, -1])
def test_config_rejects_a_soft_pin_ttl_that_is_not_positive(store_config, ttl):
    set_pool_setting(store_config, soft_pin_ttl_ms=ttl)
    with pytest.raises(ValueError, match="soft_pin_ttl_ms"):
        resolve_config()


@pytest.mark.parametrize(
    "name",
    ["group_blocks", "stage_through_host", "async_load", "host_tier_chain", "exclusive_pool"],
)
@pytest.mark.parametrize("value", ["yes", "false", 1])
def test_config_boolean_settings_must_be_json_booleans(store_config, name, value):
    """`bool("false")` is True, so anything but a JSON boolean is refused."""
    set_pool_setting(store_config, **{name: value})
    with pytest.raises(ValueError, match=name):
        resolve_config()


@pytest.mark.parametrize("name", ["async_load_workers", "soft_pin_ttl_ms"])
@pytest.mark.parametrize("value", [True, 2.7, "2"])
def test_config_integer_settings_must_be_json_integers(store_config, name, value):
    """`int(true)` is 1 and `int(2.7)` is 2, so anything but a JSON integer is refused."""
    set_pool_setting(store_config, **{name: value})
    with pytest.raises(ValueError, match=name):
        resolve_config()


@pytest.mark.parametrize("value", [True, "30"])
def test_config_stats_interval_must_be_a_json_number(store_config, value):
    set_pool_setting(store_config, stats_interval=value)
    with pytest.raises(ValueError, match="stats_interval"):
        resolve_config()


def test_config_numeric_settings_accept_json_numbers(store_config):
    set_pool_setting(store_config, async_load_workers=2, soft_pin_ttl_ms=5, stats_interval=0.5)
    config = resolve_config()
    assert (config.async_load_workers, config.soft_pin_ttl_ms, config.stats_interval) == (2, 5, 0.5)


def test_config_stats_interval_defaults_off_and_reads_the_json(store_config):
    assert resolve_config().stats_interval is None

    set_pool_setting(store_config, stats_interval=30)
    assert resolve_config().stats_interval == 30.0

    set_pool_setting(store_config, stats_interval=None)
    assert resolve_config().stats_interval is None


@pytest.mark.parametrize("interval", [0, -1, float("inf")])
def test_config_rejects_a_stats_interval_that_is_not_a_positive_number(store_config, interval):
    set_pool_setting(store_config, stats_interval=interval)
    with pytest.raises(ValueError, match="stats_interval"):
        resolve_config()


def test_config_has_no_environment_override_for_eviction_settings(store_config, monkeypatch):
    """The source branch read these from the environment; this connector reads the JSON only."""
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_SOFT_PIN_TTL_MS", "86400000")
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_GROUP_BLOCKS", "1")
    monkeypatch.setenv("TRTLLM_MOONCAKE_HOLE_STATS", "1")
    monkeypatch.setenv("TLLM_M3_LOAD_PHASE_TIMING", "1")
    monkeypatch.setenv("TLLM_MOONCAKE_LOAD_PHASE_TIMING", "1")

    config = resolve_config()

    assert config.soft_pin_ttl_ms is None
    assert config.group_blocks is False
    assert config.stats_interval is None


# ---- host-tier chain settings ----


def test_config_chain_settings_default_off_and_read_the_json(store_config):
    """A launcher that renders the client config itself can turn the chain on there."""
    config = resolve_config()
    assert (config.host_tier_chain, config.exclusive_pool) == (False, False)
    assert config.exclusive_delete_delay_s == 12.0

    set_pool_setting(
        store_config, host_tier_chain=True, exclusive_pool=True, exclusive_delete_delay_s=3
    )
    config = resolve_config()
    assert (config.host_tier_chain, config.exclusive_pool) == (True, True)
    assert config.exclusive_delete_delay_s == 3.0

    # An explicit null is the same as leaving the delay out.
    set_pool_setting(store_config, exclusive_delete_delay_s=None)
    assert resolve_config().exclusive_delete_delay_s == 12.0


def test_config_refuses_an_exclusive_pool_without_the_chain(store_config):
    set_pool_setting(store_config, exclusive_pool=True)
    with pytest.raises(ValueError, match="exclusive_pool needs host_tier_chain"):
        resolve_config()


@pytest.mark.parametrize("delay", [0, -1, float("inf"), True, "3"])
def test_config_rejects_a_delete_delay_that_is_not_a_positive_number(store_config, delay):
    set_pool_setting(
        store_config, host_tier_chain=True, exclusive_pool=True, exclusive_delete_delay_s=delay
    )
    with pytest.raises(ValueError, match="exclusive_delete_delay_s"):
        resolve_config()


def test_config_async_load_defaults_off_and_reads_the_json(store_config):
    assert resolve_config().async_load is False
    set_pool_setting(store_config, async_load=True)
    assert resolve_config().async_load is True
    # `bool("false")` is True, so only a JSON boolean is read.
    set_pool_setting(store_config, async_load="false")
    with pytest.raises(ValueError, match="async_load"):
        resolve_config()


def test_config_async_load_workers_defaults_to_one_and_rejects_zero(store_config):
    assert resolve_config().async_load_workers == 1
    set_pool_setting(store_config, async_load_workers=3)
    assert resolve_config().async_load_workers == 3
    set_pool_setting(store_config, async_load_workers=0)
    with pytest.raises(ValueError, match="async_load_workers"):
        resolve_config()


def test_config_staging_buffer_bytes_defaults_and_parses_binary_units(store_config):
    """A config without the key, such as vLLM's, stages what an unset field asks."""
    default = MooncakeStoreConfig.model_fields["staging_buffer_bytes"].default
    assert resolve_config().staging_buffer_bytes == DEFAULT_STAGING_BUFFER_BYTES
    assert DEFAULT_STAGING_BUFFER_BYTES == parse_size(default, strict_units=True)

    set_pool_setting(store_config, staging_buffer_bytes="512MiB")
    assert resolve_config().staging_buffer_bytes == 512 * 1024**2

    set_pool_setting(store_config, staging_buffer_bytes="512MB")
    with pytest.raises(ValueError, match="ambiguous unit"):
        resolve_config()
    set_pool_setting(store_config, staging_buffer_bytes=0)
    with pytest.raises(ValueError, match="staging_buffer_bytes"):
        resolve_config()


_GIB = 1 << 30


def _budget_config(**overrides) -> MooncakeStoreConnectorConfig:
    settings = dict(
        master_server_address="10.0.0.7:50051",
        global_segment_size=4 * _GIB,
        stage_through_host=True,
        staging_buffer_bytes=_GIB,
    )
    settings.update(overrides)
    return MooncakeStoreConnectorConfig(**settings)


def _assert_node_claim(config, *, ranks, claimed):
    """`claimed` bytes fit exactly, and one byte less fails with the remedy text."""
    validate_node_budget(
        config, ranks_on_node=ranks, available_bytes=claimed + NODE_BUDGET_RESERVE_BYTES
    )
    with pytest.raises(ValueError, match="cannot afford") as excinfo:
        validate_node_budget(
            config, ranks_on_node=ranks, available_bytes=claimed + NODE_BUDGET_RESERVE_BYTES - 1
        )
    return str(excinfo.value)


def test_validate_node_budget_counts_staging_once_per_direction():
    """Each direction a role drives pins `staging_buffer_bytes` per rank, and no more."""
    # Two ranks, each lending 4 GiB and staging 1 GiB for loads and 1 GiB for saves.
    message = _assert_node_claim(_budget_config(), ranks=2, claimed=2 * 4 * _GIB + 2 * 2 * _GIB)
    assert "lower staging_buffer_bytes" in message
    # The load threads split the load direction's budget rather than adding to it.
    _assert_node_claim(
        _budget_config(async_load=True, async_load_workers=4),
        ranks=2,
        claimed=2 * 4 * _GIB + 2 * 2 * _GIB,
    )
    _assert_node_claim(
        _budget_config(role=StoreRole.CONSUMER), ranks=2, claimed=2 * 4 * _GIB + 2 * _GIB
    )
    _assert_node_claim(
        _budget_config(staging_buffer_bytes=512 * 1024**2), ranks=1, claimed=4 * _GIB + _GIB
    )
    # A capacity role transfers nothing, so it stages nothing either.
    _assert_node_claim(_budget_config(role=StoreRole.CAPACITY), ranks=2, claimed=2 * 4 * _GIB)
    message = _assert_node_claim(
        _budget_config(stage_through_host=False), ranks=2, claimed=2 * 4 * _GIB
    )
    assert "staging_buffer_bytes" not in message


def test_validate_staging_allocation_counts_pools_raised_to_one_page():
    """An 8 MiB budget over eight load workers with 4 MiB pages pins 32 MiB, not 8."""
    mib = 1024**2
    pinned, configured, segment = 8 * 4 * mib, 8 * mib, 16 * mib
    fits = 2 * (segment + pinned) + NODE_BUDGET_RESERVE_BYTES
    # Within what the node check counted: nothing more to check.
    validate_staging_allocation(
        configured, configured, segment_bytes=segment, ranks_on_node=1, available_bytes=0
    )
    # Nothing measured at startup: nothing to check against.
    validate_staging_allocation(
        pinned, configured, segment_bytes=segment, ranks_on_node=2, available_bytes=None
    )
    validate_staging_allocation(
        pinned, configured, segment_bytes=segment, ranks_on_node=2, available_bytes=fits
    )
    with pytest.raises(ValueError, match="at least one whole page"):
        validate_staging_allocation(
            pinned, configured, segment_bytes=segment, ranks_on_node=2, available_bytes=fits - 1
        )


def test_validate_staging_allocation_decides_the_same_in_any_rank_order(monkeypatch):
    """Ranks measure the startup figure, so one rank pinning first does not refuse the next."""
    mib = 1024**2
    pinned, configured = 32 * mib, 8 * mib
    startup = 2 * pinned + NODE_BUDGET_RESERVE_BYTES + 16 * mib
    # A fresh reading after the first rank pinned would see 32 MiB less.
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: startup - pinned)
    for _rank in range(2):
        validate_staging_allocation(
            pinned, configured, segment_bytes=0, ranks_on_node=2, available_bytes=startup
        )


def test_validate_node_budget_returns_the_figure_it_measured():
    gib = 1024**3
    config = SimpleNamespace(
        global_segment_size=gib,
        stage_through_host=False,
        role=SimpleNamespace(loads=True, saves=True),
        staging_buffer_bytes=0,
    )
    available = 2 * gib + NODE_BUDGET_RESERVE_BYTES
    assert validate_node_budget(config, ranks_on_node=2, available_bytes=available) == available
    # Claiming nothing yet, a role that transfers KV is still measured: a cold-page
    # codec found once the layout is known is checked against this figure.
    config.global_segment_size = 0
    assert validate_node_budget(config, ranks_on_node=2, available_bytes=available) == available
    # A role that neither lends memory nor transfers KV has nothing to measure.
    config.role = SimpleNamespace(loads=False, saves=False)
    assert validate_node_budget(config, ranks_on_node=2, available_bytes=available) is None


class _NodeComm:
    """A local communicator whose allgather adds the other ranks' (reading, segment) pairs."""

    def __init__(self, peers):
        self.peers = peers
        self.calls = 0

    def allgather(self, value):
        self.calls += 1
        return [value, *self.peers]


@pytest.mark.parametrize(
    "own, peers, expected",
    [
        # A peer read after another rank mounted: every rank uses the smallest figure.
        (300, [200], 200),
        # This rank read late: it still agrees with the rest.
        (200, [300], 200),
        # A rank that could not read makes every rank skip the check.
        (300, [None], None),
        (None, [300], None),
    ],
    ids=["peer_lower", "own_lower", "peer_unknown", "own_unknown"],
)
def test_node_budget_decides_from_one_figure_per_node(monkeypatch, own, peers, expected):
    """Every rank on a node decides from the same reading, taken before any mounts."""
    import tensorrt_llm._utils as utils_module

    comm = _NodeComm([(peer, 0) for peer in peers])
    monkeypatch.setattr(utils_module, "local_mpi_comm", lambda: comm)
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: own)
    assert validation_module._node_reading(2, 0) == (expected, 0)
    assert comm.calls == 1


def test_a_rank_whose_memory_read_fails_still_joins_the_node_exchange(monkeypatch):
    """A failed read counts as unknown, so the peers in the allreduce are not stranded."""
    import tensorrt_llm._utils as utils_module

    comm = _NodeComm([(300, 0)])
    monkeypatch.setattr(utils_module, "local_mpi_comm", lambda: comm)

    def unreadable():
        raise MemoryError("no room to read")

    monkeypatch.setattr(validation_module, "_available_host_memory", unreadable)
    assert validation_module._node_reading(2, 0) == (None, 0)
    assert comm.calls == 1
    # A rank alone has no peers to strand, so its error stands.
    with pytest.raises(MemoryError):
        validation_module._node_reading(1, 0)

    # An interruption still joins the exchange, then propagates.
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(validation_module, "_available_host_memory", interrupted)
    with pytest.raises(KeyboardInterrupt):
        validation_module._node_reading(2, 0)
    assert comm.calls == 2


def test_a_rank_that_claims_nothing_still_joins_the_node_exchange(monkeypatch):
    """A peer on the node that claims memory waits in the read, so this rank joins it too."""
    joined = []
    monkeypatch.setattr(
        validation_module,
        "_node_reading",
        lambda ranks, segment: joined.append(ranks) or (1 << 40, segment),
    )
    config = SimpleNamespace(
        global_segment_size=0,
        stage_through_host=False,
        role=SimpleNamespace(loads=False, saves=False),
        staging_buffer_bytes=0,
    )
    assert validate_node_budget(config, ranks_on_node=2) is None
    assert joined == [2]


def test_node_budget_on_a_single_rank_does_not_exchange(monkeypatch):
    import tensorrt_llm._utils as utils_module

    def no_comm():
        raise AssertionError("a single rank must not join a collective")

    monkeypatch.setattr(utils_module, "local_mpi_comm", no_comm)
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: 123)
    assert validation_module._node_reading(1, 5) == (123, 5)


def test_node_budget_uses_the_agreed_figure(monkeypatch):
    """A rank whose own reading would pass still refuses when the node figure does not fit."""
    gib = 1024**3
    config = SimpleNamespace(
        global_segment_size=gib,
        stage_through_host=False,
        role=SimpleNamespace(loads=True, saves=True),
        staging_buffer_bytes=0,
    )
    monkeypatch.setattr(
        validation_module,
        "_node_reading",
        lambda ranks, segment: (gib + NODE_BUDGET_RESERVE_BYTES, ranks * segment),
    )
    monkeypatch.setattr(
        validation_module, "_available_host_memory", lambda: 8 * gib + NODE_BUDGET_RESERVE_BYTES
    )
    with pytest.raises(ValueError):
        validate_node_budget(config, ranks_on_node=2)


def test_node_budget_claims_the_segments_the_ranks_really_lend(monkeypatch):
    """A rank that lends nothing and a peer that lends reach one verdict on the real total."""
    import tensorrt_llm._utils as utils_module

    gib = 1024**3
    available = 3 * gib + NODE_BUDGET_RESERVE_BYTES
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: available)

    def budget(own, peer):
        comm = _NodeComm([(available, peer * gib)])
        monkeypatch.setattr(utils_module, "local_mpi_comm", lambda: comm)
        config = SimpleNamespace(
            global_segment_size=own * gib,
            stage_through_host=False,
            role=SimpleNamespace(loads=True, saves=True),
            staging_buffer_bytes=0,
        )
        return validate_node_budget(config, ranks_on_node=2)

    # 0 + 2 GiB fits in 3 GiB on both ranks, which ranks x own size would get wrong.
    assert budget(0, 2) == available
    assert budget(2, 0) == available
    # 0 + 4 GiB does not, and both ranks name the same total.
    for own, peer in ((0, 4), (4, 0)):
        with pytest.raises(ValueError, match="would lend 4.0 GiB"):
            budget(own, peer)


def test_client_config_renders_the_async_and_staging_settings(tmp_path):
    rendered, config = _rendered_client_config(
        tmp_path, async_load=True, async_load_workers=3, staging_buffer_bytes="256MiB"
    )
    assert rendered["async_load"] is True
    assert rendered["async_load_workers"] == 3
    # Resolved to a byte count, as the segment size is.
    assert rendered["staging_buffer_bytes"] == 256 * 1024**2
    assert config.async_load is True
    assert config.async_load_workers == 3
    assert config.staging_buffer_bytes == 256 * 1024**2

    rendered, config = _rendered_client_config(tmp_path)
    assert rendered["async_load"] is False
    assert rendered["async_load_workers"] == 1
    assert rendered["staging_buffer_bytes"] == DEFAULT_STAGING_BUFFER_BYTES
    assert config.async_load is False
    assert config.staging_buffer_bytes == DEFAULT_STAGING_BUFFER_BYTES


def _rendered_client_config(tmp_path, **settings):
    """What `provision_pool` writes for a block with `settings`, and that file read back."""
    pool = MooncakeStoreConfig(pool="h:1", model_key="m", **settings)
    rendered = master_module._client_config(pool, PoolManifest(master_server_address="h:1"), "")
    path = tmp_path / "rendered.json"
    path.write_text(json.dumps(rendered))
    return rendered, MooncakeStoreConnectorConfig.from_file(str(path))


def test_client_config_renders_eviction_and_stats_settings(tmp_path):
    rendered, config = _rendered_client_config(
        tmp_path, soft_pin_ttl_ms=86400000, group_blocks=True, stats_interval=30
    )
    assert rendered["soft_pin_ttl_ms"] == 86400000
    assert rendered["group_blocks"] is True
    assert rendered["stats_interval"] == 30
    assert config.soft_pin_ttl_ms == 86400000
    assert config.group_blocks is True
    assert config.stats_interval == 30.0

    rendered, config = _rendered_client_config(tmp_path)
    assert "soft_pin_ttl_ms" not in rendered
    assert "stats_interval" not in rendered
    assert rendered["group_blocks"] is False
    assert config.soft_pin_ttl_ms is None
    assert config.group_blocks is False
    assert config.stats_interval is None


def test_client_config_renders_egm_load_settings(tmp_path):
    rendered, config = _rendered_client_config(tmp_path, egm_load_streams=4, egm_direct_batch=32)
    assert (rendered["egm_load_streams"], rendered["egm_direct_batch"]) == (4, 32)
    assert (config.egm_load_streams, config.egm_direct_batch) == (4, 32)

    rendered, config = _rendered_client_config(tmp_path)
    assert "egm_direct_batch" not in rendered
    assert (config.egm_load_streams, config.egm_direct_batch) == (2, None)
    for invalid in (dict(egm_load_streams=0), dict(egm_direct_batch=0)):
        with pytest.raises(ValidationError):
            MooncakeStoreConfig(pool="h:1", model_key="m", **invalid)


def test_client_config_renders_the_chain_settings(tmp_path):
    rendered, config = _rendered_client_config(
        tmp_path, host_tier_chain=True, exclusive_pool=True, exclusive_delete_delay_s=3
    )
    assert rendered["host_tier_chain"] is True
    assert rendered["exclusive_pool"] is True
    assert rendered["exclusive_delete_delay_s"] == 3.0
    assert (config.host_tier_chain, config.exclusive_pool) == (True, True)
    assert config.exclusive_delete_delay_s == 3.0

    rendered, config = _rendered_client_config(tmp_path)
    assert (rendered["host_tier_chain"], rendered["exclusive_pool"]) == (False, False)
    assert (config.host_tier_chain, config.exclusive_pool) == (False, False)
    assert config.exclusive_delete_delay_s == 12.0


# The connector itself, the registry preset that selects it, and the startup
# gates on parallelism and index-V caching land with the KV cache manager V2
# support they depend on.


# ---- the address this host is known by ----


class FakeRoutes:
    """A routing table: which local address each destination is reached from.

    Stands in for `socket.socket`, since what an address is derived from is a
    property of the host the test runs on and single-node CI cannot tell a
    loopback answer from a routable one.
    """

    def __init__(self, routes):
        self.routes = routes
        self.asked = []

    def __call__(self, family, kind):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def connect(self, endpoint):
        self.asked.append(endpoint)
        if endpoint[0] not in self.routes:
            raise OSError("ENETUNREACH")

    def getsockname(self):
        return (self.routes[self.asked[-1][0]], 45678)


@pytest.fixture
def routes(monkeypatch):
    """Install a routing table, and report what was asked of it."""

    def install(**by_destination):
        table = FakeRoutes(by_destination)
        monkeypatch.setattr(config_module.socket, "socket", table)
        return table

    return install


def test_local_address_comes_from_the_route_to_the_master(routes):
    """What peers dial has to be an address reachable from the pool."""
    table = routes(**{"10.0.0.7": "10.0.0.42"})

    assert local_address("10.0.0.7:50051") == "10.0.0.42"
    assert table.asked == [("10.0.0.7", 50051)]


def test_local_address_skips_a_loopback_route(monkeypatch, routes):
    """The host's own name resolving to 127.0.1.1 is Ubuntu's default.

    Registering a segment under it leaves a multi-node pool unreachable while
    a single-node run keeps working, so a loopback answer is never taken while
    any other is available.
    """
    routes(**{"10.0.0.7": "127.0.1.1", "192.0.2.1": "10.0.0.42"})

    assert local_address("10.0.0.7:50051") == "10.0.0.42"


def test_local_address_falls_back_to_the_route_off_this_host(routes):
    """The master publishing its own address has no peer to measure against."""
    table = routes(**{"192.0.2.1": "10.0.0.42"})

    assert local_address() == "10.0.0.42"
    assert [host for host, _port in table.asked] == ["192.0.2.1"]


@pytest.mark.parametrize("master", ["10.0.0.7:50051", "not-host-port", None])
def test_local_address_falls_back_to_the_hostname_with_no_route_at_all(monkeypatch, routes, master):
    """A single host with no route out, which every CPU-only test is."""
    routes()
    monkeypatch.setattr(config_module.socket, "gethostbyname", lambda _name: "127.0.1.1")

    assert local_address(master) == "127.0.1.1"


@pytest.mark.parametrize(
    "address, expected",
    [
        ("10.0.0.7:50051", ("10.0.0.7", 50051)),
        ("[fe80::1]:50051", ("fe80::1", 50051)),
        ("file:///shared/pool.json", None),
        ("10.0.0.7", None),
        ("10.0.0.7:fifty", None),
    ],
)
def test_split_address(address, expected):
    assert split_address(address) == expected


# ---- host staging ----


@pytest.mark.parametrize(
    "page_bytes,batch,budget,expected_slots",
    [
        (1024, 64, 1 << 20, 64),  # budget is ample: the full batch stages
        (1024, 64, 8 * 1024, 8),  # budget binds before the batch does
        (1024, 8, 1 << 20, 8),  # batch binds before the budget does
        (1024, 64, 1024, 1),  # exactly one page fits
        (1024, 64, 1, 1),  # below one page, raised to one rather than refused
    ],
)
def test_plan_slot_geometry(page_bytes, batch, budget, expected_slots):
    slot_bytes, num_slots = plan_slot_geometry(page_bytes, batch, budget)
    # A slot always holds a whole page: the budget bounds the count, not the width.
    assert slot_bytes == page_bytes
    assert num_slots == expected_slots


@pytest.mark.parametrize("bad", [(0, 8, 1024), (-1, 8, 1024), (1024, 0, 1024)])
def test_plan_slot_geometry_rejects_degenerate_inputs(bad):
    with pytest.raises(ValueError):
        plan_slot_geometry(*bad)


def test_plan_slot_geometry_needs_the_configured_budget():
    """The budget is `staging_buffer_bytes` or a load thread's share, never a default."""
    with pytest.raises(TypeError):
        # pyrefly: ignore [missing-argument]
        plan_slot_geometry(1024, 8)


def test_staging_pool_registers_its_whole_buffer_once():
    """One registration covering every slot, since the store addresses bytes."""
    store = FakeStore()
    pool = make_pool(slot_bytes=256, num_slots=4, store=store)

    assert pool.slot_bytes == 256
    assert pool.num_slots == 4
    assert store.registered == [(pool.slot_address(0), 256 * 4)]


def test_staging_pool_refuses_to_start_when_registration_fails():
    # Host memory that cannot be registered is the one failure staging exists to
    # rule out, so it has to be loud rather than fall back to the pools.
    with pytest.raises(RuntimeError, match="register_buffer failed"):
        make_pool(store=FakeStore(register_status=-1))


def test_staging_pool_close_unregisters_before_the_buffer_goes():
    store = FakeStore()
    pool = make_pool(slot_bytes=256, num_slots=4, store=store)
    base = pool.slot_address(0)

    pool.close()
    pool.close()

    assert store.unregistered == [base]


def test_staging_pool_close_keeps_the_buffer_when_unregistration_fails():
    store = FakeStore(unregister_status=-1)
    pool = make_pool(slot_bytes=256, num_slots=4, store=store)

    with pytest.raises(RuntimeError, match="unregister_buffer failed"):
        pool.close()

    assert pool._buffer is not None


def test_staging_pool_slots_are_contiguous_and_bounds_checked():
    pool = make_pool(slot_bytes=256, num_slots=4)
    base = pool.slot_address(0)

    assert [pool.slot_address(i) for i in range(4)] == [base + 256 * i for i in range(4)]
    with pytest.raises(IndexError):
        pool.slot_address(4)
    with pytest.raises(IndexError):
        pool.slot_address(-1)


def test_staging_pool_gather_concatenates_regions_in_region_order(staged_copies):
    """The slot layout is what the zero-copy path would have written."""
    pool = make_pool(num_slots=4)
    slot = pool.slot_address(1)

    address, total = pool.gather(1, PAGE_ADDRESSES, PAGE_SIZES, stream=0)

    assert (address, total) == (slot, PAGE_BYTES)
    assert staged_copies == [
        (slot, PAGE_ADDRESSES[0], PAGE_SIZES[0]),
        (slot + PAGE_SIZES[0], PAGE_ADDRESSES[1], PAGE_SIZES[1]),
    ]


def test_staging_pool_scatter_is_the_inverse_of_gather(staged_copies):
    pool = make_pool(num_slots=4)
    slot = pool.slot_address(1)

    pool.scatter(1, PAGE_ADDRESSES, PAGE_SIZES, stream=0)

    # Same split in the same order, with source and destination swapped.
    assert staged_copies == [
        (PAGE_ADDRESSES[0], slot, PAGE_SIZES[0]),
        (PAGE_ADDRESSES[1], slot + PAGE_SIZES[0], PAGE_SIZES[1]),
    ]


@pytest.mark.parametrize("operation", ["gather", "scatter", "reserve"])
def test_staging_pool_rejects_a_page_wider_than_a_slot(staged_copies, operation):
    # The pool is sized from the layout's largest page, so an overflow means the
    # layout changed after registration rather than a bad argument.
    pool = make_pool(slot_bytes=PAGE_BYTES - 1)

    with pytest.raises(ValueError, match="does not fit"):
        if operation == "reserve":
            pool.reserve(PAGE_BYTES)
        else:
            getattr(pool, operation)(0, PAGE_ADDRESSES, PAGE_SIZES, stream=0)


def test_stage_batch_for_put_hands_the_store_one_buffer_per_page(staged_copies):
    pool = make_pool(num_slots=4)
    addresses, sizes = stage_batch_for_put(
        pool, [PAGE_ADDRESSES, PAGE_ADDRESSES], [PAGE_SIZES, PAGE_SIZES], stream=0
    )

    # Two regions per page collapse into the one slot the store reads.
    assert addresses == [[pool.slot_address(0)], [pool.slot_address(1)]]
    assert sizes == [[PAGE_BYTES], [PAGE_BYTES]]
    assert len(staged_copies) == 4


def test_describe_batch_for_get_points_at_slots_without_copying(staged_copies):
    """Nothing to gather in this direction: the slots are the destination."""
    pool = make_pool(num_slots=4)

    addresses, sizes = describe_batch_for_get(pool, [PAGE_SIZES, PAGE_SIZES])

    assert addresses == [[pool.slot_address(0)], [pool.slot_address(1)]]
    assert sizes == [[PAGE_BYTES], [PAGE_BYTES]]
    assert staged_copies == []


@pytest.mark.parametrize("helper", ["put", "get"])
def test_batch_helpers_reject_a_batch_wider_than_the_pool(staged_copies, helper):
    pool = make_pool(num_slots=1)
    batch_sizes = [PAGE_SIZES, PAGE_SIZES]

    with pytest.raises(ValueError, match="exceeds 1 staging slots"):
        if helper == "put":
            stage_batch_for_put(pool, [PAGE_ADDRESSES, PAGE_ADDRESSES], batch_sizes, stream=0)
        else:
            describe_batch_for_get(pool, batch_sizes)


def test_unstage_batch_after_get_scatters_every_page_by_default(staged_copies):
    pool = make_pool(num_slots=4)
    pages = [[0xA000, 0xB000], [0xC000, 0xD000]]

    unstage_batch_after_get(pool, pages, [PAGE_SIZES, PAGE_SIZES], stream=0)

    assert [copy[0] for copy in staged_copies] == [0xA000, 0xB000, 0xC000, 0xD000]


def test_unstage_batch_after_get_leaves_the_pages_not_asked_for_alone(staged_copies):
    """A page whose read failed keeps its device bytes rather than slot garbage."""
    pool = make_pool(num_slots=4)
    pages = [[0xA000, 0xB000], [0xC000, 0xD000]]

    unstage_batch_after_get(pool, pages, [PAGE_SIZES, PAGE_SIZES], stream=0, only=[1])

    assert [copy[0] for copy in staged_copies] == [0xC000, 0xD000]
