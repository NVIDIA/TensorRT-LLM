# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store config, opening the Mooncake SDK, provider segments, and the blob package's layering.

The SDK is a fake module put into ``sys.modules`` and listed by a fake installed distribution,
the master probe and the route probe are replaced, and the InfiniBand sysfs tree is a temporary
directory, so nothing here needs a network or a GPU.
"""

from __future__ import annotations

import ast
import os
import pathlib
import re
import sys
import types

import pytest
import yaml
from fake_mooncake import FakeMooncakeStore

import tensorrt_llm._torch.disaggregation.blob as blob_package
from tensorrt_llm._torch.disaggregation.blob import mooncake_setup
from tensorrt_llm._torch.disaggregation.blob.config import BlobConfig
from tensorrt_llm._torch.disaggregation.blob.mooncake_setup import (
    SDK_DISTRIBUTION,
    UNMOUNT_GRACE_S,
    MooncakeConfig,
    StoreSegment,
    load_store_config,
    open_sdk,
)

pytestmark = pytest.mark.cpu_only

MASTER = "10.0.0.1:50051"
ROUTED_ADDRESS = "10.0.0.7"


def store_config(protocol: str = "tcp", **mooncake) -> dict:
    return {
        "blob": {"key_prefix": "t", "rows_per_batch": 4},
        "mooncake": {
            "master_server_address": MASTER,
            "protocol": protocol,
            **mooncake,
        },
    }


class Sdk:
    """The fake ``mooncake.store`` module's state: every store it built, and the masters probed."""

    def __init__(self) -> None:
        self.stores: list[FakeMooncakeStore] = []
        self.masters: list[str] = []
        self.setup_answer = 0

    def build(self) -> FakeMooncakeStore:
        store = FakeMooncakeStore()
        store.setup_answer = self.setup_answer
        self.stores.append(store)
        return store


def install_sdk_build(
    site: pathlib.Path, module: types.ModuleType, version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Makes ``module`` a file of SDK_DISTRIBUTION at ``version`` installed in ``site``, as pip
    would, ahead of every other installed build."""
    info = site / f"{SDK_DISTRIBUTION.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    metadata = f"Metadata-Version: 2.1\nName: {SDK_DISTRIBUTION}\nVersion: {version}\n"
    (info / "METADATA").write_text(metadata)
    (info / "RECORD").write_text("mooncake/store.so,,\n")
    module_file = site / "mooncake" / "store.so"
    module_file.parent.mkdir()
    module_file.touch()  # a distribution lists only the files that exist
    module.__file__ = str(module_file)
    monkeypatch.syspath_prepend(str(site))


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Sdk:
    sdk = Sdk()
    package = types.ModuleType("mooncake")
    package.__path__ = []
    module = types.ModuleType("mooncake.store")
    module.MooncakeDistributedStore = sdk.build
    package.store = module
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.store", module)
    install_sdk_build(tmp_path / "site", module, mooncake_setup.SDK_VERSION, monkeypatch)
    monkeypatch.setattr(mooncake_setup, "_wait_for_master", sdk.masters.append)
    monkeypatch.setattr(mooncake_setup, "_local_address", lambda master: ROUTED_ADDRESS)
    monkeypatch.setattr(mooncake_setup, "IB_SYSFS_ROOT", str(tmp_path / "no-infiniband"))
    for name in ("MC_TCP_PROTO", "MC_STORE_LOCAL_HOT_CACHE_SIZE", "MC_USE_TENT", "MC_USE_TEV1"):
        monkeypatch.delenv(name, raising=False)
    return sdk


def ib_device(
    root: pathlib.Path, name: str, link_layer: str, state: str, rate: str, interface: str = ""
) -> None:
    port = root / name / "ports" / "1"
    port.mkdir(parents=True)
    (port / "link_layer").write_text(f"{link_layer}\n")
    (port / "state").write_text(f"{state}\n")
    (port / "rate").write_text(f"{rate}\n")
    if interface:
        (root / name / "device" / "net" / interface).mkdir(parents=True)


# Store config.


def test_store_config_refuses_missing_and_unknown_sections_and_keys() -> None:
    config = store_config()
    del config["mooncake"]["master_server_address"]
    with pytest.raises(ValueError, match="'mooncake'.*master_server_address"):
        load_store_config(config)
    with pytest.raises(ValueError, match="unknown sections"):
        load_store_config({**store_config(), "mooncake_store": {}})
    with pytest.raises(ValueError, match="'mooncake' is a required mapping"):
        load_store_config({"blob": {}})


BAD_VALUES = {
    "blob.rows_per_bach=4": ("blob", "rows_per_bach", 4),  # an unknown key
    "mooncake.devce_name=mlx5_0": ("mooncake", "devce_name", "mlx5_0"),
    "mooncake.protocol=rdmaa": ("mooncake", "protocol", "rdmaa"),
    "mooncake.global_segment_size=True": ("mooncake", "global_segment_size", True),
    "blob.rows_per_batch=64.0": ("blob", "rows_per_batch", 64.0),
    "blob.bytes_per_batch=1.28e8": ("blob", "bytes_per_batch", 1.28e8),
    "blob.key_prefix=7": ("blob", "key_prefix", 7),
    "blob.workers=2.5": ("blob", "workers", 2.5),
    "blob.workers=True": ("blob", "workers", True),
    "mooncake.global_segment_size=1.0": ("mooncake", "global_segment_size", 1.0),
    "mooncake.local_buffer_size=-1": ("mooncake", "local_buffer_size", -1),
    "mooncake.master_server_address=5": ("mooncake", "master_server_address", 5),
    "mooncake.device_name=None": ("mooncake", "device_name", None),
    "mooncake.rpc_timeout_ms=0": ("mooncake", "rpc_timeout_ms", 0),
}


@pytest.mark.parametrize("case", BAD_VALUES)
def test_unknown_keys_and_values_of_the_wrong_type_are_rejected(case: str) -> None:
    section, name, value = BAD_VALUES[case]
    config = store_config()
    config[section][name] = value
    with pytest.raises(ValueError, match=f"section '{section}'.*{name}"):
        load_store_config(config)


@pytest.mark.parametrize("driver", ["native", "python", "auto", "anything"])
def test_a_driver_key_is_ignored_with_a_warning(
    driver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older store configs name a store driver; nothing reads it, so it is dropped, not refused."""
    warnings: list[str] = []
    monkeypatch.setattr(mooncake_setup.logger, "warning", warnings.append)
    config = store_config(driver=driver)
    _, mooncake = load_store_config(config)
    assert mooncake == MooncakeConfig(MASTER, protocol="tcp")
    (warning,) = warnings
    assert "section 'mooncake'" in warning and "'driver'" in warning
    assert config["mooncake"]["driver"] == driver  # the caller's mapping is left alone


def test_store_config_reads_a_yaml_file_and_names_it_in_errors(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "store.yaml"
    path.write_text(yaml.safe_dump(store_config()))
    blob, mooncake = load_store_config(path)
    assert blob == BlobConfig(key_prefix="t", rows_per_batch=4)
    assert mooncake == MooncakeConfig(MASTER, protocol="tcp")
    path.write_text(yaml.safe_dump({**store_config(), "blob": {"workers": 2.5}}))
    with pytest.raises(
        ValueError, match=f"store config {re.escape(str(path))}, section 'blob': .*workers"
    ):
        load_store_config(path)


# Opening the SDK.


def test_open_passes_setup_arguments_in_order(
    sdk: Sdk, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sysfs = tmp_path / "infiniband"
    ib_device(sysfs, "mlx5_0", "InfiniBand", "4: ACTIVE", "400 Gb/sec (4X NDR)")
    ib_device(sysfs, "mlx5_1", "InfiniBand", "4: ACTIVE", "400 Gb/sec (4X NDR)")
    monkeypatch.setattr(mooncake_setup, "IB_SYSFS_ROOT", str(sysfs))
    for name in ("MC_RPC_TIMEOUT_MS", "MC_RPC_CONNECT_TIMEOUT_MS"):
        monkeypatch.setenv(name, "1")  # records the value to restore: open_sdk sets them
    monkeypatch.delenv("MC_HANDSHAKE_MAX_LENGTH", raising=False)  # set only where unset
    _, mooncake = load_store_config(store_config("rdma"))
    open_sdk(mooncake)
    assert os.environ["MC_RPC_TIMEOUT_MS"] == "10000"
    assert os.environ["MC_RPC_CONNECT_TIMEOUT_MS"] == "5000"
    assert os.environ["MC_HANDSHAKE_MAX_LENGTH"] == str(64 << 20)
    (store,) = sdk.stores
    (setup,) = store.calls_to("setup")
    assert setup.args == (
        ROUTED_ADDRESS,  # local_hostname: where the route to the master leaves from
        "P2PHANDSHAKE",  # metadata_server
        0,  # global_segment_size
        0,  # local_buffer_size
        "rdma",  # protocol
        "mlx5_0,mlx5_1",  # device_name: the fastest active InfiniBand ports
        MASTER,  # master_server_address
    )
    assert setup.kwargs == {}
    assert sdk.masters == [MASTER]

    open_sdk(MooncakeConfig(MASTER, 1 << 30, "tcp", "eth9", "10.9.9.9", "etcd://m:2379", 0))
    assert sdk.stores[1].calls_to("setup")[0].args == (
        "10.9.9.9",
        "etcd://m:2379",
        1 << 30,
        0,
        "tcp",
        "eth9",
        MASTER,
    )


def test_device_detection_picks_the_fastest_active_ib_ports(tmp_path: pathlib.Path) -> None:
    ib_device(tmp_path, "mlx5_0", "InfiniBand", "4: ACTIVE", "400 Gb/sec (4X NDR)")
    ib_device(tmp_path, "mlx5_1", "InfiniBand", "4: ACTIVE", "200 Gb/sec (4X HDR)")
    ib_device(tmp_path, "mlx5_2", "Ethernet", "4: ACTIVE", "400 Gb/sec (4X NDR)")
    ib_device(tmp_path, "mlx5_3", "InfiniBand", "1: DOWN", "400 Gb/sec (4X NDR)")
    ib_device(tmp_path, "mlx5_4", "InfiniBand", "4: ACTIVE", "400 Gb/sec (4X NDR)")
    assert mooncake_setup.fastest_active_rdma_devices(str(tmp_path)) == ["mlx5_0", "mlx5_4"]
    assert mooncake_setup.fastest_active_rdma_devices(str(tmp_path / "missing")) == []


@pytest.mark.parametrize(
    "front_end, upper", [("eth0", ""), ("ens1f0np0", "bond0")], ids=["plain", "bonded"]
)
def test_device_detection_on_a_roce_host_takes_its_fastest_rails_off_the_default_route(
    tmp_path: pathlib.Path, front_end: str, upper: str
) -> None:
    """A GB300 node without InfiniBand: four active RoCE rail functions, their physical ports
    down, and a front-end RoCE port at the same rate carrying the default route, through its own
    interface or a bond stacked on it. Detection takes the rails."""
    sysfs = tmp_path / "infiniband"
    rails = [f"rdma_vf_rail{rail}" for rail in range(4)]
    for rail, name in enumerate(rails):
        ib_device(sysfs, name, "Ethernet", "4: ACTIVE", "200 Gb/sec (2X NDR)", interface=name)
        ib_device(sysfs, f"rdma_rail{rail}", "Ethernet", "1: DOWN", "200 Gb/sec (2X NDR)")
    ib_device(sysfs, "mlx5_8", "Ethernet", "4: ACTIVE", "200 Gb/sec (4X HDR)", interface=front_end)
    if upper:
        (sysfs / "mlx5_8" / "device" / "net" / front_end / f"upper_{upper}").mkdir()
    ib_device(sysfs, "mlx5_17", "Ethernet", "1: DOWN", "200 Gb/sec (4X HDR)", interface="eth1")
    routes = tmp_path / "route"
    routes.write_text(
        "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\n"
        f"{upper or front_end}\t00000000\t0101000A\t0003\t0\t0\t0\t00000000\n"
        f"{upper or front_end}\t0000000A\t00000000\t0001\t0\t0\t0\t00FFFFFF\n"
    )
    assert mooncake_setup.fastest_active_rdma_devices(str(sysfs), str(routes)) == rails


def test_missing_sdk_reports_install_and_shadow_hint(sdk: Sdk, monkeypatch) -> None:
    shadow = types.ModuleType("mooncake")
    shadow.__file__ = "/opt/nixl/lib/python3/site-packages/mooncake/__init__.py"
    monkeypatch.setitem(sys.modules, "mooncake", shadow)
    monkeypatch.setitem(sys.modules, "mooncake.store", None)
    with pytest.raises(ImportError) as missing:
        open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    message = str(missing.value)
    assert "mooncake-transfer-engine-cuda13==0.3.13" in message
    assert "/opt/nixl/" in message and "shadows" in message


def test_tcp_legacy_framing_is_refused(sdk: Sdk, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MC_TCP_PROTO", "1")
    with pytest.raises(ValueError, match="MC_TCP_PROTO"):
        open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    assert sdk.stores == []
    open_sdk(MooncakeConfig(MASTER, 0, "rdma", device_name="mlx5_0"))  # RDMA does not frame
    assert len(sdk.stores) == 1


def test_local_hot_cache_is_refused(sdk: Sdk, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MC_STORE_LOCAL_HOT_CACHE_SIZE", "64")
    with pytest.raises(ValueError, match="MC_STORE_LOCAL_HOT_CACHE_SIZE"):
        open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    assert sdk.stores == []
    monkeypatch.setenv("MC_STORE_LOCAL_HOT_CACHE_SIZE", "0")  # off
    open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    assert len(sdk.stores) == 1


@pytest.mark.parametrize("name", ["MC_USE_TENT", "MC_USE_TEV1"])
def test_the_newer_transfer_engine_is_refused(
    sdk: Sdk, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "")  # any value selects it
    with pytest.raises(ValueError, match=name):
        open_sdk(MooncakeConfig(MASTER, 0, "rdma", device_name="mlx5_0"))
    assert sdk.stores == []


@pytest.mark.parametrize("build", ["older_version", "source_tree"])
def test_an_sdk_other_than_a_pinned_build_of_0_3_13_is_refused(
    sdk: Sdk, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, build: str
) -> None:
    """``open_sdk`` refuses it before any client is built: the access-end rules were read from
    0.3.13."""
    module = sys.modules["mooncake.store"]
    if build == "older_version":
        install_sdk_build(tmp_path / "older", module, "0.3.12", monkeypatch)
        found = f"{SDK_DISTRIBUTION}==0.3.12"
    else:
        module.__file__ = str(tmp_path / "Mooncake" / "build" / "mooncake" / "store.so")
        found = "no pinned distribution"
    with pytest.raises(ImportError, match=f"comes from {re.escape(found)}; .* 0.3.13 of"):
        open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    assert sdk.stores == []


def test_setup_failure_closes_the_half_open_client(sdk: Sdk) -> None:
    sdk.setup_answer = -1
    with pytest.raises(RuntimeError, match="setup failed with -1"):
        open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    (store,) = sdk.stores
    assert len(store.calls_to("close")) == 1


# Store segments.


class Clock:
    """``time`` as ``mooncake_setup`` sees it: ``sleep`` moves ``monotonic`` on."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_a_store_segment_is_freed_13_s_after_its_unmount_began(
    sdk: Sdk, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr(mooncake_setup, "time", clock)
    store = open_sdk(MooncakeConfig(MASTER, 0, "rdma", device_name="mlx5_0"))
    segment = StoreSegment.mount(store, 1 << 30, "rdma")
    (mount,) = store.calls_to("allocate_and_mount_segment")
    assert mount.args == (1 << 30, "rdma", "*")
    segment.begin_unmount()
    (unmount,) = store.calls_to("unmount_and_free_segment")
    assert unmount.args == (segment.segment_ids, UNMOUNT_GRACE_S)
    clock.now += 5.0  # the executor's own shutdown
    segment.wait_until_freed()
    assert clock.slept == [8.0]  # 13 s after begin_unmount, 5 of them spent stopping the executor
    assert store.calls_to("close") == []  # closing would free the memory at once


def test_an_unmount_the_master_refuses_still_waits(
    sdk: Sdk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mooncake unmounts each segment of a mount on its own and answers the first one's error, so
    others may be unmounting: their readers get the same 13 s."""
    clock = Clock()
    monkeypatch.setattr(mooncake_setup, "time", clock)
    store = open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    store.unmount_answer = -900
    segment = StoreSegment.mount(store, 1 << 30, "tcp")
    errors: list[str] = []
    monkeypatch.setattr(mooncake_setup.logger, "error", errors.append)
    segment.begin_unmount()
    segment.wait_until_freed()
    assert clock.slept == [13.0]
    assert errors == [
        "mooncake: the master refused to unmount the segment (code -900); waiting anyway"
    ]


def test_a_mount_the_master_refuses_raises(sdk: Sdk) -> None:
    store = open_sdk(MooncakeConfig(MASTER, 0, "tcp"))
    store.mount_answer = -1
    with pytest.raises(RuntimeError, match="mounting 1024 bytes of host memory failed with -1"):
        StoreSegment.mount(store, 1024, "tcp")


# Layering.


BLOB_PACKAGE = blob_package.__name__
DISAGGREGATION = BLOB_PACKAGE.rsplit(".", 1)[0]
THIRD_PARTY_ALLOWED = {"yaml"}


def _imports(path: pathlib.Path) -> list[tuple[str, str | None]]:
    """Every module ``path`` imports, absolute, with the function it is imported in (or None)."""
    found: list[tuple[str, str | None]] = []

    class Visitor(ast.NodeVisitor):
        function: str | None = None

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            outer, self.function = self.function, node.name
            self.generic_visit(node)
            self.function = outer

        def visit_Import(self, node: ast.Import) -> None:
            found.extend((alias.name, self.function) for alias in node.names)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            module = node.module or ""
            if node.level:  # relative to the blob package
                anchor = BLOB_PACKAGE.rsplit(".", node.level - 1)[0]
                module = f"{anchor}.{module}" if module else anchor
            found.append((module, self.function))

    Visitor().visit(ast.parse(path.read_text()))
    return found


def test_blob_modules_import_only_their_layer() -> None:
    """No blob module imports torch, the executor or a store SDK at import time: the store tier
    and ``trtllm-serve mooncake_provider`` import them before anything else is up."""
    root = pathlib.Path(blob_package.__file__).parent
    modules = {path.stem: _imports(path) for path in sorted(root.glob("*.py"))}
    assert {"config", "keys", "mooncake_setup"} <= set(modules)
    sdk_imports = []
    for name, imports in modules.items():
        for module, function in imports:
            top = module.split(".")[0]
            where = f"blob/{name}.py imports {module}"
            if top == "mooncake":
                sdk_imports.append((name, function))
                continue
            assert top != "torch" and not module.startswith("tensorrt_llm._torch.pyexecutor"), where
            if top == "tensorrt_llm":
                assert module == "tensorrt_llm.logger" or module.startswith(DISAGGREGATION), where
            else:
                assert top in sys.stdlib_module_names or top in THIRD_PARTY_ALLOWED, where
    assert sdk_imports == [("mooncake_setup", "open_sdk")]

    def package_imports(name: str) -> set[str]:
        return {m for m, _ in modules[name] if m.startswith(BLOB_PACKAGE + ".")}

    assert package_imports("mooncake_setup") == {f"{BLOB_PACKAGE}.config"}
    assert package_imports("config") == {f"{BLOB_PACKAGE}.keys"}
    for module, _ in modules["keys"]:
        assert module.split(".")[0] in sys.stdlib_module_names, "keys"
