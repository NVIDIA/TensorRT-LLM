# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import warnings
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from tensorrt_llm._torch.distributed import initialization, pg_utils


@pytest.fixture
def visual_mapping_module() -> ModuleType:
    from tensorrt_llm._torch.visual_gen import mapping

    return mapping


@pytest.fixture
def process_group_init(
    monkeypatch: pytest.MonkeyPatch,
    visual_mapping_module: ModuleType,
    fresh_nccl_backend: None,
) -> Mock:
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda **kwargs: torch.device("cuda")
    )
    initialize = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    return initialize


@pytest.fixture(params=[True, False], ids=["lazy-options", "eager-options"])
def lazy_init_supported(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    fresh_nccl_backend: None,
) -> bool:
    fields = ["_timeout", "lazy_init"] if request.param else ["_timeout"]
    monkeypatch.setattr(dist.ProcessGroupNCCL, "Options", lambda: Mock(spec_set=fields))
    return request.param


@pytest.fixture
def mesh_startup(
    monkeypatch: pytest.MonkeyPatch,
    process_group_init: Mock,
    visual_mapping_module: ModuleType,
) -> tuple[Mock, Mock, Mock, Mock]:
    from torch.distributed import device_mesh

    topology = visual_mapping_module.DeviceMeshTopologyImpl
    monkeypatch.setattr(topology, "device_mesh", None)
    monkeypatch.setattr(topology, "_memoize_mesh_dims", topology._memoize_mesh_dims)
    current_device = Mock(return_value=0)
    initialized = Mock(return_value=False)

    def select_device(index: int) -> None:
        current_device.return_value = index
        initialized.return_value = True

    set_device = Mock(side_effect=select_device)
    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    monkeypatch.setattr(torch.cuda, "is_initialized", initialized)
    monkeypatch.setattr(device_mesh, "is_initialized", lambda: True)
    monkeypatch.setattr(device_mesh, "get_world_size", lambda: int(os.environ["WORLD_SIZE"]))
    monkeypatch.setattr(device_mesh, "get_rank", lambda: int(os.environ["RANK"]))
    monkeypatch.setattr(device_mesh, "get_backend", lambda: dist.Backend.UNDEFINED)
    monkeypatch.setattr(device_mesh, "_get_default_group", Mock())
    create_groups = Mock(side_effect=RuntimeError("mesh group creation boundary"))
    monkeypatch.setattr(device_mesh.DeviceMesh, "_init_process_groups", create_groups)
    return current_device, set_device, initialized, create_groups


@pytest.mark.cpu_only
class TestProcessGroupInitialization:
    @pytest.mark.parametrize("assigned", [False, True])
    def test_mesh_selects_only_cold_launcher_device(
        self,
        monkeypatch: pytest.MonkeyPatch,
        process_group_init: Mock,
        mesh_startup: tuple[Mock, Mock, Mock, Mock],
        assigned: bool,
        visual_mapping_module: ModuleType,
    ) -> None:
        current_device, set_device, initialized, create_groups = mesh_startup
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("WORLD_SIZE", "3")
        initialized.return_value = assigned

        with pytest.raises(RuntimeError, match="mesh group creation boundary"):
            visual_mapping_module.VisualGenMapping(world_size=3, rank=1, tp_size=3).build_mesh()

        expected = torch.device("cuda", 0 if assigned else 1)
        assert process_group_init.call_args.kwargs.get("device_id") == (
            expected if assigned else None
        )
        assert getattr(
            process_group_init.call_args.kwargs["pg_options"], "lazy_init", False
        ) is hasattr(dist.ProcessGroupNCCL.Options(), "lazy_init")
        assert current_device.return_value == expected.index
        create_groups.assert_called_once()
        if assigned:
            set_device.assert_not_called()
        else:
            current_device.assert_not_called()
            set_device.assert_called_once_with(1)

    @pytest.mark.parametrize(("mesh_size", "launch_world_size"), [(3, 4), (2, 3)])
    def test_cold_mesh_preserves_topology_validation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        process_group_init: Mock,
        mesh_startup: tuple[Mock, Mock, Mock, Mock],
        visual_mapping_module: ModuleType,
        mesh_size: int,
        launch_world_size: int,
    ) -> None:
        current_device, set_device, _, create_groups = mesh_startup
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.setenv("RANK", "2")
        monkeypatch.setenv("WORLD_SIZE", str(launch_world_size))
        current_device.return_value = 1
        mapping = visual_mapping_module.VisualGenMapping(
            world_size=mesh_size, rank=1, cfg_size=mesh_size
        )

        if launch_world_size == 3:
            with pytest.raises(RuntimeError, match="3 ranks and 2 cuda devices"):
                mapping.build_mesh()
            set_device.assert_not_called()
            create_groups.assert_not_called()
        else:
            with pytest.raises(RuntimeError, match="mesh group creation boundary"):
                mapping.build_mesh()
            set_device.assert_called_once_with(0)
            assert current_device.return_value == 0
            create_groups.assert_called_once()
        current_device.assert_not_called()
        process_group_init.assert_called_once()
        assert process_group_init.call_args.kwargs.get("device_id") is None
        assert getattr(
            process_group_init.call_args.kwargs["pg_options"], "lazy_init", False
        ) is hasattr(dist.ProcessGroupNCCL.Options(), "lazy_init")

    @pytest.mark.parametrize(
        ("backend", "lazy_init_supported"),
        [
            ("cuda:nccl,cpu:gloo", True),
            (dist.Backend.UNDEFINED, True),
            ("cuda:nccl,cpu:gloo", False),
        ],
        ids=["explicit-lazy-options", "automatic-lazy-options", "explicit-eager-options"],
        indirect=["lazy_init_supported"],
    )
    def test_implicit_binding_uses_selected_device(
        self, process_group_init: Mock, backend: str, lazy_init_supported: bool
    ) -> None:
        timeout = timedelta(seconds=180)
        initialization.init_torch_distributed(
            backend=backend, rank=1, world_size=2, timeout=timeout
        )

        arguments = process_group_init.call_args.kwargs
        assert arguments["device_id"] == torch.device("cuda", 1)
        assert getattr(arguments["pg_options"], "lazy_init", False) is lazy_init_supported
        assert arguments["pg_options"]._timeout == arguments["timeout"] == timeout

    @pytest.mark.parametrize("selector", ["0", "1"])
    def test_cached_creator_not_environment_decides_options(
        self, monkeypatch: pytest.MonkeyPatch, process_group_init: Mock, selector: str
    ) -> None:
        monkeypatch.setenv("TORCH_DIST_USE_NCCL2", selector)
        dist.BackendConfig("nccl")
        monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "1" if selector == "0" else "0")

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("default", RuntimeWarning)
            for _attempt in range(2):
                initialization.init_torch_distributed(backend="nccl", rank=1, world_size=2)

        notices = [entry for entry in recorded if "PyTorch NCCL2" in str(entry.message)]
        assert len(notices) == (1 if selector == "1" else 0)
        if notices:
            assert "pytorch/pytorch#201791" in str(notices[0].message)
            assert "TORCH_DIST_USE_NCCL2=0" in str(notices[0].message)
        assert process_group_init.call_count == 2

        arguments = process_group_init.call_args.kwargs
        if selector == "1":
            assert arguments["device_id"] == torch.device("cuda", 1)
            assert getattr(arguments["pg_options"], "lazy_init", False) is hasattr(
                dist.ProcessGroupNCCL.Options(), "lazy_init"
            )
        else:
            assert arguments["device_id"] is None
            assert "pg_options" not in arguments

    @pytest.mark.parametrize("parent_device", [None, torch.device("cuda", 1)])
    def test_subgroup_uses_parent_binding_before_current_context(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fresh_nccl_backend: None,
        tmp_path: Path,
        parent_device: torch.device | None,
        lazy_init_supported: bool,
    ) -> None:
        monkeypatch.setattr(
            torch.accelerator, "current_accelerator", lambda **kwargs: torch.device("cuda")
        )
        monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        dist.init_process_group(
            "gloo",
            rank=0,
            world_size=1,
            store=dist.FileStore(str(tmp_path / "store"), 1),
            device_id=parent_device,
        )
        try:
            create_group = Mock()
            monkeypatch.setattr(dist, "new_group", create_group)

            pg_utils.new_process_group([0], backend="nccl", use_local_synchronization=True)

            arguments = create_group.call_args.kwargs
            assert arguments["ranks"] == [0]
            assert arguments["use_local_synchronization"]
            assert getattr(arguments["pg_options"], "lazy_init", False) is lazy_init_supported
            assert arguments["pg_options"]._timeout == dist.distributed_c10d._get_default_timeout(
                "nccl"
            )
            if parent_device is None:
                assert arguments["device_id"] == torch.device("cuda", 0)
            else:
                assert "device_id" not in arguments
            with monkeypatch.context() as mesh_context:
                parent = Mock(bound_device_id=parent_device)
                parent_backend: Any = parent._get_backend.return_value
                parent_backend.supports_splitting = True
                parent_backend.options = Mock(lazy_init=True) if lazy_init_supported else object()
                mesh_context.setattr(dist, "group", Mock(WORLD=parent))
                mesh_context.setattr(dist, "get_backend", lambda group=None: "nccl")
                mesh_context.setattr(dist, "get_backend_config", lambda: "cuda:nccl,cpu:gloo")
                mesh_context.setattr(dist, "get_world_size", lambda: 2)
                mesh_options = pg_utils.device_mesh_backend_options((1, 2))
                if parent_device is not None and not lazy_init_supported:
                    assert mesh_options == {}
                else:
                    overrides = mesh_options["backend_override"]
                    assert set(overrides) == {0}
                    backend_spec, options = overrides[0]
                    assert backend_spec == "cuda:nccl,cpu:gloo"
                    assert getattr(options, "lazy_init", False) is lazy_init_supported
        finally:
            dist.destroy_process_group()


def _cuda_group_worker(rank: int, store_path: str, mode: str) -> None:
    lazy_init_supported = hasattr(dist.ProcessGroupNCCL.Options(), "lazy_init")
    device = torch.device("cuda", 1 - rank)
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(device)
    initialization.init_torch_distributed(
        backend="gloo" if mode == "gloo-parent" else "cuda:nccl2,cpu:gloo",
        rank=rank,
        world_size=2,
        store=dist.FileStore(store_path, 2),
        **({"device_id": device} if mode in ("eager", "gloo-parent") else {}),
    )
    try:
        mesh_groups = []
        vae_groups = []
        if mode in ("assigned", "eager"):
            from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl
            from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

            mapping = VisualGenMapping(world_size=2, rank=rank, tp_size=2, parallel_vae_size=2)
            mapping.build_mesh()
            mesh = DeviceMeshTopologyImpl.device_mesh
            assert mapping.tp_group_pg == dist.group.WORLD
            flat = pg_utils.flatten_device_mesh(mesh["cfg", "cp"], mesh_dim_name="flat")
            mesh_groups = [mesh["cfg"].get_group(), mesh["cp"].get_group(), flat.get_group()]
            from tensorrt_llm.mapping import Mapping

            DeviceMeshTopologyImpl.device_mesh = None
            expert_mapping = Mapping(world_size=2, rank=rank, tp_size=1, cp_size=2, moe_ep_size=2)
            expert_mapping.build_mesh()
            assert expert_mapping.cp_group_pg == dist.group.WORLD
            assert expert_mapping.moe_ep_group_pg == dist.group.WORLD
            mesh_groups.extend([expert_mapping.tp_group_pg, expert_mapping.moe_tp_group_pg])
            vae_groups = [mapping.vae_group, *mapping.vae_adj_groups]
            assert len(vae_groups) == 2 and vae_groups[0] is not vae_groups[1]
            for group in vae_groups:
                assert isinstance(group, dist.ProcessGroup)
                assert dist.get_process_group_ranks(group) == [0, 1]
            for group in [*mesh_groups, *vae_groups]:
                assert isinstance(group, dist.ProcessGroup)
                backend: Any = group._get_backend(device)
                assert group.bound_device_id == backend.bound_device_id == device
                assert getattr(backend.options, "lazy_init", False) == (
                    lazy_init_supported and mode == "assigned"
                )
                assert backend.supports_splitting == (not lazy_init_supported or mode == "eager")
        world = dist.group.WORLD
        assert torch.cuda.current_device() == device.index
        if mode != "gloo-parent":
            backend = world._get_backend(device)
            assert world.bound_device_id == backend.bound_device_id == device
            assert getattr(backend.options, "lazy_init", False) == (
                lazy_init_supported and mode != "eager"
            )

        if mode == "gloo-parent":
            child = pg_utils.new_process_group([0, 1], backend="nccl2")
            from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import (
                WarmupPlacementController,
            )
            from tensorrt_llm.llmapi.llm_args import MoeWarmupPlacementConfig

            controller = WarmupPlacementController(
                MoeWarmupPlacementConfig(start_step=0, interval_steps=1), ep_rank=rank, ep_size=2
            )
            exchange: Any = controller._make_exchange_group()._get_backend(device)
            assert exchange.bound_device_id == device
            assert exchange.options.config.min_ctas == 1
            assert exchange.options.config.max_ctas == 2
        else:
            with torch.cuda.device(1 - device.index):
                child = pg_utils.new_process_group([0, 1], backend="nccl2")
        assert isinstance(child, dist.ProcessGroup)
        child_backend: Any = child._get_backend(device)
        assert child.bound_device_id == child_backend.bound_device_id == device
        assert getattr(child_backend.options, "lazy_init", False) == (
            lazy_init_supported and mode != "eager"
        )
        singleton = pg_utils.new_process_group([0], backend="nccl2")

        world_tensor = torch.full((8,), rank + 1, device="cpu" if mode == "gloo-parent" else device)
        dist.all_reduce(world_tensor, group=world)
        assert torch.all(world_tensor == 3).item()
        child_tensor = torch.full((8,), rank + 1, device=device)
        dist.all_reduce(child_tensor, group=child)
        assert torch.all(child_tensor == 3).item()
        for group in mesh_groups:
            tensor = torch.ones(8, device=device)
            dist.all_reduce(tensor, group=group)
            assert torch.all(tensor == 1).item()
        for group in vae_groups:
            tensor = torch.ones(8, device=device)
            dist.all_reduce(tensor, group=group)
            assert torch.all(tensor == 2).item()
        if rank == 0:
            tensor = torch.ones(8, device=device)
            dist.all_reduce(tensor, group=singleton)
            assert torch.all(tensor == 1).item()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu2
@pytest.mark.parametrize("mode", ["assigned", "eager", "gloo-parent"])
def test_nccl_groups_bind_before_first_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "1" if mode == "gloo-parent" else "0")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.delenv("TORCH_DISTRIBUTED_DEBUG", raising=False)
    multiprocessing.spawn(
        _cuda_group_worker,
        args=(str(tmp_path / "store"), mode),
        nprocs=2,
        join=True,
    )
