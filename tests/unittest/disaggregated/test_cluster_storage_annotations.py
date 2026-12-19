# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
from typing import Optional, get_type_hints

import pytest

from tensorrt_llm.serve.cluster_storage import (
    ClusterStorage,
    Etcd3ClusterStorage,
    HttpClusterStorageClient,
    HttpClusterStorageServer,
)

pytestmark = pytest.mark.cpu_only


def test_cluster_storage_get_return_annotations_allow_none() -> None:
    for cls in (
        ClusterStorage,
        HttpClusterStorageServer,
        HttpClusterStorageClient,
        Etcd3ClusterStorage,
    ):
        hints = get_type_hints(inspect.unwrap(cls.get))
        assert hints["return"] == Optional[str], (
            f"{cls.__name__}.get return annotation should be Optional[str], got {hints['return']}"
        )


def test_http_cluster_storage_server_get_missing_returns_none() -> None:
    storage = HttpClusterStorageServer("127.0.0.1", "0")
    assert asyncio.run(storage.get("missing-key")) is None
