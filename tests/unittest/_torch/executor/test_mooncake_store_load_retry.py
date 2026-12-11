# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load retry on transient store errors (TRTLLM_MOONCAKE_STORE_LOAD_RETRY_S).

A batch_get that fails on pages the pool still holds (the master answered too slowly) is retried until the
deadline; a page the pool no longer holds fails at once; off by default, where any failure fails the load as before.
CPU only, on the in-process fake store.
"""

import pytest
from test_mooncake_store_connector import (  # noqa: F401 (fixtures)
    fake_store,
    make_layout,
    make_worker,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    PageTransfer,
    RequestTransfers,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.delenv(worker_module.LOAD_RETRY_S_ENV, raising=False)
    monkeypatch.setattr(worker_module.time, "sleep", lambda _s: None)


def hashes_for(n):
    return [bytes([7, i % 256, i // 256]) * 5 + b"\x00" for i in range(n)]


def transfers(hashes):
    return RequestTransfers(
        request_id=1,
        pages=[
            PageTransfer(layer_group_id=0, page_index=i, block_hash=h) for i, h in enumerate(hashes)
        ],
    )


def flaky_gets(fake_store, failures, raise_exc=False):  # noqa: F811
    """The first `failures` batch_get calls fail (error codes, or an exception), later ones behave normally."""
    real = fake_store.batch_get_into_multi_buffers
    state = {"n": 0}

    def get(keys, addresses, sizes):
        state["n"] += 1
        if state["n"] <= failures:
            if raise_exc:
                raise RuntimeError("RPC_TIMEOUT")
            return [-1 for _ in keys]
        return real(keys, addresses, sizes)

    fake_store.batch_get_into_multi_buffers = get
    return state


def setup(worker, fake_store, n=4):  # noqa: F811
    hashes = hashes_for(n)
    fake_store.objects.update(worker._namespaces[0].key(h) for h in hashes)
    return hashes


def test_off_by_default_a_failed_get_fails_the_load(store_config, fake_store):  # noqa: F811
    with make_worker(fake_store, layout=make_layout()) as worker:
        assert worker._load_retry_s == 0
        hashes = setup(worker, fake_store)
        flaky_gets(fake_store, 1)
        with pytest.raises(RuntimeError, match="failed to load"):
            worker._load_pages([transfers(hashes)], None, 0)


def test_transient_error_codes_are_retried_until_the_pages_land(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    monkeypatch.setenv(worker_module.LOAD_RETRY_S_ENV, "45")
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = setup(worker, fake_store)
        state = flaky_gets(fake_store, 3)
        fake_store.exist_calls.clear()
        loaded = worker._load_pages([transfers(hashes)], None, 0)
        assert loaded > 0 and state["n"] == 4
        assert worker._load_retries == 3 and worker._load_retried_batches == 1
        assert (
            len(fake_store.exist_calls) == 3
        )  # each failed try re-probes (re-granting the lease) before retrying


def test_an_exception_from_the_client_is_retried_too(store_config, fake_store, monkeypatch):  # noqa: F811
    monkeypatch.setenv(worker_module.LOAD_RETRY_S_ENV, "45")
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = setup(worker, fake_store)
        state = flaky_gets(fake_store, 2, raise_exc=True)
        assert worker._load_pages([transfers(hashes)], None, 0) > 0 and state["n"] == 3


def test_a_page_gone_from_the_pool_fails_at_once(store_config, fake_store, monkeypatch):  # noqa: F811
    monkeypatch.setenv(worker_module.LOAD_RETRY_S_ENV, "45")
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = setup(worker, fake_store)
        fake_store.objects.discard(worker._namespaces[0].key(hashes[2]))
        state = flaky_gets(fake_store, 0)
        with pytest.raises(RuntimeError, match="definite miss"):
            worker._load_pages([transfers(hashes)], None, 0)
        assert state["n"] == 1 and worker._load_retries == 0


def test_a_failed_probe_keeps_retrying_and_the_deadline_fails_the_load(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    monkeypatch.setenv(worker_module.LOAD_RETRY_S_ENV, "2")
    clock = {"t": 1000.0}
    monkeypatch.setattr(worker_module.time, "monotonic", lambda: clock["t"])

    def sleep(seconds):
        clock["t"] += max(seconds, 0.25)

    monkeypatch.setattr(worker_module.time, "sleep", sleep)
    with make_worker(fake_store, layout=make_layout()) as worker:
        hashes = setup(worker, fake_store)
        flaky_gets(fake_store, 10**6)

        def busy(_keys):
            raise RuntimeError("RPC_TIMEOUT")

        fake_store.batch_is_exist = busy
        with pytest.raises(RuntimeError, match="failed to load"):
            worker._load_pages([transfers(hashes)], None, 0)
        assert worker._load_retries >= 2
