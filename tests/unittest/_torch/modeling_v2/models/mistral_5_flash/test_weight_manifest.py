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
"""CPU unit tests for Mistral 5 Flash weight manifest coverage and loader."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tensorrt_llm._torch.configs.mistral_5_flash import (
    Mistral5FlashConfig,
    Mistral5FlashVisionConfig,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.decoder import Mistral5FlashDecoder
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default import (
    weights as W,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.weights import (
    VISION_WEIGHT_PREFIXES,
    build_checkpoint_manifest,
    load_mistral_5_flash_checkpoint,
    load_mistral_5_flash_weights,
    validate_checkpoint_keys,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.vision import (
    Mistral5FlashVisionFrontend,
    required_vision_weight_keys,
)
from tensorrt_llm.mapping import Mapping


def _full_config() -> Mistral5FlashConfig:
    return Mistral5FlashConfig(vision_config=Mistral5FlashVisionConfig())


@pytest.mark.cpu_only
def test_full_manifest_counts_77432_keys_and_validates_modes() -> None:
    cfg = _full_config()
    full_manifest = build_checkpoint_manifest(cfg, include_vision=True, include_mtp=True)
    decoder_manifest = build_checkpoint_manifest(cfg, include_vision=False, include_mtp=True)
    vision_keys = required_vision_weight_keys(
        cfg.vision_config.num_hidden_layers, adapter_bias=cfg.vision_config.adapter_bias
    )

    assert len(vision_keys) == 276
    assert len(decoder_manifest) == 77156
    assert len(full_manifest) == 77432
    assert set(decoder_manifest.keys()).isdisjoint(vision_keys)
    assert set(full_manifest.keys()) == set(decoder_manifest.keys()) | vision_keys

    consumed_vlm, skipped_vlm = validate_checkpoint_keys(
        cfg, set(full_manifest.keys()), disable_mm_encoder=False, require_mtp=True
    )
    assert len(consumed_vlm) == 77156
    assert len(skipped_vlm) == 0

    consumed_no_mm, skipped_no_mm = validate_checkpoint_keys(
        cfg, set(full_manifest.keys()), disable_mm_encoder=True, require_mtp=True
    )
    assert len(consumed_no_mm) == 77156
    assert len(skipped_no_mm) == 276
    assert skipped_no_mm == vision_keys

    # Missing key raises ValueError.
    missing_one = set(full_manifest.keys()) - {"output.weight"}
    with pytest.raises(ValueError, match="missing=1"):
        validate_checkpoint_keys(cfg, missing_one, disable_mm_encoder=False, require_mtp=True)

    # Unexpected extra key raises ValueError.
    extra_one = set(full_manifest.keys()) | {"layers.6.unexpected.weight"}
    with pytest.raises(ValueError, match="extra=1"):
        validate_checkpoint_keys(cfg, extra_one, disable_mm_encoder=False, require_mtp=True)


@pytest.mark.cpu_only
def test_real_safetensors_catalog_matches_manifest_100_percent() -> None:
    metadata_dir = os.environ.get("MISTRAL_5_FLASH_METADATA_DIR")
    if not metadata_dir:
        pytest.skip(
            "Set MISTRAL_5_FLASH_METADATA_DIR to verify against safetensors_tensor_catalog.json."
        )
    catalog_path = Path(metadata_dir) / "safetensors_tensor_catalog.json"
    assert catalog_path.is_file()
    raw = json.loads(catalog_path.read_text())
    tensors = raw["tensors"] if "tensors" in raw else raw

    cfg = _full_config()
    manifest = build_checkpoint_manifest(cfg, include_vision=True, include_mtp=True)

    assert len(tensors) == 77432
    assert set(tensors.keys()) == set(manifest.keys())

    mismatches = []
    for key, spec in manifest.items():
        actual = tensors[key]
        if tuple(actual["shape"]) != spec.shape or actual["dtype"] != spec.dtype:
            mismatches.append((key, spec, actual))
    assert not mismatches, f"Manifest shape/dtype mismatches: {mismatches[:5]}"


@pytest.mark.cpu_only
def test_load_weights_end_to_end_tiny_model_cpu() -> None:
    """Exercise GDP transpose, FP32 casts, TP/EP slicing, and MXFP4 expert packing on CPU."""
    pattern = (
        "M-*EME"  # 4 folded blocks: linear_attention, mlp, shortcut_moe_attn, shortcut_moe_gdp
    )
    cfg = Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        hybrid_layer_pattern=pattern,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=16,
        gdp_key_head_dim=32,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=16,
        index_n_heads=2,
        index_head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        mtp_num_hidden_layers=1,
        num_nextn_predict_layers=3,
        mtp_depth=3,
        vision_config=None,
    )
    mapping = Mapping(
        world_size=2,
        rank=1,
        gpus_per_node=2,
        tp_size=2,
        pp_size=1,
        moe_ep_size=2,
        moe_tp_size=1,
    )
    from tensorrt_llm.functional import AllReduceStrategy

    model_config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=object(),
        disable_mm_encoder=False,
        allreduce_strategy=AllReduceStrategy.NCCL,
    )
    decoder = Mistral5FlashDecoder(model_config)
    lm_head = SimpleNamespace(weight=nn.Parameter(torch.empty(32, 32, dtype=torch.bfloat16)))
    causal_lm = SimpleNamespace(model=decoder, lm_head=lm_head, model_config=model_config)

    manifest = build_checkpoint_manifest(cfg, include_vision=False, include_mtp=True)
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    synthetic_weights: dict[str, torch.Tensor] = {}
    torch.manual_seed(0)
    for key, spec in manifest.items():
        dt = dtype_map[spec.dtype]
        if dt == torch.uint8:
            synthetic_weights[key] = torch.randint(0, 255, spec.shape, dtype=torch.uint8)
        else:
            synthetic_weights[key] = torch.randn(spec.shape, dtype=dt)

    packed_calls: list[dict] = []

    def _mock_pack(w1_u8, w1_scale_u8, w2_u8, w2_scale_u8, *, tp_rank=0, tp_size=1, device=None):
        entry = {
            "w1_shape": tuple(w1_u8.shape),
            "w1_scale_shape": tuple(w1_scale_u8.shape),
            "w2_shape": tuple(w2_u8.shape),
            "w2_scale_shape": tuple(w2_scale_u8.shape),
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "dtypes": (w1_u8.dtype, w1_scale_u8.dtype, w2_u8.dtype, w2_scale_u8.dtype),
        }
        packed_calls.append(entry)
        return entry

    load_mistral_5_flash_weights(causal_lm, synthetic_weights, pack_experts_fn=_mock_pack)

    # 2 MoE backbone blocks + 1 MTP layer = 3 packed expert calls, 2 local EP experts each.
    assert len(packed_calls) == 3
    for call in packed_calls:
        assert call["w1_shape"] == (2, 64, 16)
        assert call["w1_scale_shape"] == (2, 64, 1)
        assert call["w2_shape"] == (2, 32, 32)
        assert call["w2_scale_shape"] == (2, 32, 2)
        assert call["dtypes"] == (torch.uint8, torch.uint8, torch.uint8, torch.uint8)
        assert call["tp_rank"] == 0 and call["tp_size"] == 1

    # Verify BF16 decay and wide-residual logits were cast to FP32.
    assert decoder.w["l0_gdp_a_log"].dtype == torch.float32
    assert decoder.w["l0_gdp_dt_bias"].dtype == torch.float32
    assert decoder.w["l0_res_read"].dtype == torch.float32
    assert decoder.w["readout"].dtype == torch.float32
    assert torch.allclose(
        decoder.w["l0_gdp_a_log"],
        synthetic_weights["layers.0.attention.decay.A_log"][2:4].float(),
    )
    assert torch.equal(
        lm_head.weight,
        synthetic_weights["output.weight"][32:64],
    )


def _tiny_vlm_config() -> Mistral5FlashConfig:
    """Tiny config covering all 4 folded block types, MTP, MXFP4 MoE-TP=2, and Pixtral vision."""
    return Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        hybrid_layer_pattern="M-*EME",
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=16,
        gdp_key_head_dim=32,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=16,
        index_n_heads=2,
        index_head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=64,
        mtp_num_hidden_layers=1,
        num_nextn_predict_layers=3,
        mtp_depth=3,
        vision_config=Mistral5FlashVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=8,
            patch_size=14,
            spatial_merge_size=2,
            image_size=28,
            adapter_bias=True,
        ),
    )


def _make_synthetic_weights(
    cfg: Mistral5FlashConfig, *, seed: int = 123
) -> dict[str, torch.Tensor]:
    manifest = build_checkpoint_manifest(
        cfg, include_vision=cfg.vision_config is not None, include_mtp=True
    )
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weights: dict[str, torch.Tensor] = {}
    for key in sorted(manifest):
        spec = manifest[key]
        dt = dtype_map[spec.dtype]
        if dt == torch.uint8:
            weights[key] = torch.randint(0, 256, spec.shape, dtype=torch.uint8, generator=gen)
        else:
            weights[key] = torch.randn(spec.shape, dtype=dt, generator=gen)
    return weights


def _make_tiny_vlm_shell(cfg: Mistral5FlashConfig, mapping: Mapping) -> SimpleNamespace:
    from tensorrt_llm.functional import AllReduceStrategy

    model_config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=object(),
        disable_mm_encoder=False,
        allreduce_strategy=AllReduceStrategy.NCCL,
    )
    decoder = Mistral5FlashDecoder(model_config)
    local_vocab = (
        cfg.vocab_size if mapping.enable_attention_dp else cfg.vocab_size // mapping.tp_size
    )
    lm_head = SimpleNamespace(
        weight=nn.Parameter(torch.empty(local_vocab, cfg.hidden_size, dtype=torch.bfloat16))
    )
    causal_lm = SimpleNamespace(model=decoder, lm_head=lm_head, model_config=model_config)
    mm_encoders = nn.ModuleDict(
        {"vision": Mistral5FlashVisionFrontend(cfg.vision_config, dtype=torch.bfloat16)}
        if cfg.vision_config is not None
        else {}
    )
    return SimpleNamespace(llm=causal_lm, mm_encoders=mm_encoders)


def _write_sharded_checkpoint(
    weights: dict[str, torch.Tensor],
    directory: Path,
    *,
    with_index: bool = True,
) -> list[str]:
    """Write weights across 3 shards: decoder layers split across shards 1-2, vision in shard 3."""
    shard_names = [
        "consolidated-00001-of-00003.safetensors",
        "consolidated-00002-of-00003.safetensors",
        "consolidated-00003-of-00003.safetensors",
    ]
    buckets: dict[str, dict[str, torch.Tensor]] = {name: {} for name in shard_names}
    weight_map: dict[str, str] = {}
    decoder_keys = sorted(k for k in weights if not k.startswith(VISION_WEIGHT_PREFIXES))
    vision_keys = sorted(k for k in weights if k.startswith(VISION_WEIGHT_PREFIXES))

    # Alternate decoder keys across shards 1 and 2 so layers and expert tensors span shards.
    for idx, key in enumerate(decoder_keys):
        shard = shard_names[idx % 2]
        buckets[shard][key] = weights[key]
        weight_map[key] = shard
    for key in vision_keys:
        shard = shard_names[2]
        buckets[shard][key] = weights[key]
        weight_map[key] = shard

    for name in shard_names:
        save_file(buckets[name], str(directory / name))
    if with_index:
        (directory / "consolidated.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
    return shard_names


def _make_layout_mapping(layout: str, rank: int) -> Mapping:
    if layout == "tp2":
        return Mapping(
            world_size=2,
            rank=rank,
            gpus_per_node=2,
            tp_size=2,
            pp_size=1,
            moe_ep_size=1,
            moe_tp_size=2,
        )
    if layout == "tep2":
        return Mapping(
            world_size=2,
            rank=rank,
            gpus_per_node=2,
            tp_size=2,
            pp_size=1,
            moe_ep_size=2,
            moe_tp_size=1,
        )
    if layout == "dep2":
        return Mapping(
            world_size=2,
            rank=rank,
            gpus_per_node=2,
            tp_size=2,
            pp_size=1,
            moe_ep_size=2,
            moe_tp_size=1,
            enable_attention_dp=True,
        )
    raise ValueError(f"Unknown layout: {layout}")


@pytest.mark.cpu_only
def test_local_shard_comm_selection_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_local_shard_comm` returns the node-local MPI communicator only when multi-rank MPI
    matches the model mapping and the local communicator spans more than one rank."""
    import tensorrt_llm._utils as tllm_utils

    cases = [
        (None, False, 4, 4, False, False),
        (1, False, 1, 1, False, False),
        (4, True, 4, 4, False, False),
        (4, False, 2, 2, False, False),
        (4, False, 4, 4, True, False),
        (4, False, 4, 1, False, False),
        (4, False, 4, 4, False, True),
    ]
    for world_size, mpi_is_disabled, mpi_world, local_size, comm_raises, expect_comm in cases:
        fake_comm = SimpleNamespace(Get_size=lambda n=local_size: n)

        def _get_comm(raises: bool = comm_raises, comm: object = fake_comm) -> object:
            if raises:
                raise RuntimeError("no local comm")
            return comm

        monkeypatch.setattr(tllm_utils, "mpi_disabled", lambda d=mpi_is_disabled: d)
        monkeypatch.setattr(tllm_utils, "mpi_world_size", lambda w=mpi_world: w)
        monkeypatch.setattr(tllm_utils, "local_mpi_comm", _get_comm)
        mapping = None if world_size is None else SimpleNamespace(world_size=world_size)
        decoder = SimpleNamespace(model_config=SimpleNamespace(mapping=mapping))
        got = W._local_shard_comm(decoder)
        assert (got is fake_comm) if expect_comm else (got is None)


@pytest.mark.cpu_only
def test_warm_shard_stripes_cover_file_without_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-rank warm stripes partition `[0, size)` contiguously and `_warm_shard` seeks to each
    rank's stripe start and reads across chunks (including short reads) with no gaps or overlap."""
    for size, local_size in [
        (0, 4),
        (17, 4),
        (1 << 20, 4),
        ((3 << 20) + 12345, 4),
        ((7 << 20) + 7, 1),
    ]:
        cursor = 0
        for r in range(local_size):
            start, end = W._warm_shard_stripe(size, r, local_size)
            assert start == cursor
            assert start <= end <= size
            if 0 < start < size:
                assert start % W._WARM_STRIPE_ALIGN == 0
            if 0 < end < size:
                assert end % W._WARM_STRIPE_ALIGN == 0
            cursor = end
        assert cursor == size

    size, local_size = (3 << 20) + 12345, 4
    ranges = [W._warm_shard_stripe(size, r, local_size) for r in range(local_size)]
    path = tmp_path / "shard.bin"
    with path.open("wb") as f:
        f.truncate(size)

    real_open, real_close, real_lseek, real_readv = os.open, os.close, os.lseek, os.readv
    chunk_bytes = 256 << 10
    short_read_bytes = 100_000
    monkeypatch.setattr(W, "_WARM_CHUNK_BYTES", chunk_bytes)

    target_fds: dict[int, int] = {}
    current_rank = 0
    seeks: dict[int, list[tuple[int, int]]] = {r: [] for r in range(local_size)}
    reads: dict[int, list[tuple[int, int]]] = {r: [] for r in range(local_size)}
    requested: dict[int, list[int]] = {r: [] for r in range(local_size)}
    short_read_injected = False

    def _open(p, flags, *a, **kw):
        fd = real_open(p, flags, *a, **kw)
        if Path(p) == path:
            target_fds[fd] = 0
        return fd

    def _close(fd):
        target_fds.pop(fd, None)
        return real_close(fd)

    def _lseek(fd, offset, whence):
        pos = real_lseek(fd, offset, whence)
        if fd in target_fds:
            target_fds[fd] = pos
            seeks[current_rank].append((offset, whence))
        return pos

    def _readv(fd, buffers):
        nonlocal short_read_injected
        if fd not in target_fds:
            return real_readv(fd, buffers)
        pos = target_fds[fd]
        requested[current_rank].append(sum(len(b) for b in buffers))
        buf = buffers[0]
        if not short_read_injected and current_rank == 1 and len(buf) > short_read_bytes:
            n = real_readv(fd, [buf[:short_read_bytes]])
            short_read_injected = True
        else:
            n = real_readv(fd, buffers)
        target_fds[fd] = pos + n
        reads[current_rank].append((pos, pos + n))
        return n

    monkeypatch.setattr(W.os, "open", _open)
    monkeypatch.setattr(W.os, "close", _close)
    monkeypatch.setattr(W.os, "lseek", _lseek)
    monkeypatch.setattr(W.os, "readv", _readv)

    for r in range(local_size):
        current_rank = r
        W._warm_shard(path, r, local_size)

    all_spans: list[tuple[int, int]] = []
    for r, (start, end) in enumerate(ranges):
        assert seeks[r] == [(start, os.SEEK_SET)]
        assert reads[r][0][0] == start
        assert reads[r][-1][1] == end
        assert requested[r] == [min(chunk_bytes, end - s) for s, _ in reads[r]]
        all_spans.extend(reads[r])
    assert short_read_injected

    all_spans.sort()
    read_cursor = 0
    for s, e in all_spans:
        assert s == read_cursor and s < e
        read_cursor = e
    assert read_cursor == size

    W._warm_shard(tmp_path / "missing.safetensors", 0, local_size)
    assert not target_fds


@pytest.mark.cpu_only
def test_streamed_load_coordinates_local_ranks_on_shard_union(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a node-local communicator, every rank iterates the union of local shards, warms
    its stripe before the barrier, opens each needed shard once, synchronizes via allgather,
    and only local rank 0 drops page cache afterwards."""
    cfg = _tiny_vlm_config()
    weights = _make_synthetic_weights(cfg)
    shard_names = _write_sharded_checkpoint(weights, tmp_path, with_index=True)
    assert len(shard_names) == 3

    events: list[tuple[int, str, str]] = []

    class _FakeLocalComm:
        def __init__(self, rank: int, size: int, extra_names: list[str]) -> None:
            self._rank = rank
            self._size = size
            self._extra_names = extra_names

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return self._size

        def allgather(self, payload):
            if isinstance(payload, list):
                return [list(payload), list(self._extra_names)]
            events.append((self._rank, "sync", ""))
            return [payload, None]

        def Barrier(self) -> None:
            events.append((self._rank, "barrier", ""))

    extra_shard = "consolidated-99999-of-99999.safetensors"
    real_open = W.safe_open
    for local_rank in (0, 1):
        events.clear()
        comm = _FakeLocalComm(local_rank, 2, shard_names + [extra_shard])
        monkeypatch.setattr(W, "_local_shard_comm", lambda _decoder, c=comm: c)
        monkeypatch.setattr(
            W,
            "_warm_shard",
            lambda path, r, s, lr=local_rank: events.append((lr, f"warm:{r}/{s}", path.name)),
        )
        monkeypatch.setattr(
            W,
            "safe_open",
            lambda path, *a, lr=local_rank, ro=real_open, **kw: (
                events.append((lr, "open", Path(path).name)),
                ro(path, *a, **kw),
            )[1],
        )
        monkeypatch.setattr(
            W,
            "_drop_page_cache",
            lambda path, lr=local_rank: events.append((lr, "drop", path.name)),
        )

        model = _make_tiny_vlm_shell(cfg, _make_layout_mapping("tp2", local_rank))
        load_mistral_5_flash_checkpoint(model, tmp_path)

        first_warm = next(i for i, e in enumerate(events) if e[1].startswith("warm:"))
        assert events[:first_warm] == [(local_rank, "sync", "")]
        loop_events = events[first_warm:]
        expected: list[tuple[int, str, str]] = []
        for name in sorted(shard_names + [extra_shard]):
            expected.append((local_rank, f"warm:{local_rank}/2", name))
            expected.append((local_rank, "barrier", ""))
            if name != extra_shard:
                expected.append((local_rank, "open", name))
            expected.append((local_rank, "sync", ""))
            if local_rank == 0:
                expected.append((local_rank, "drop", name))
        assert loop_events == expected
        # Vision shard is opened exactly once (no double read).
        assert loop_events.count((local_rank, "open", shard_names[2])) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail_stage", ["preflight", "shard"])
def test_streamed_load_propagates_rank_failure_without_deadlock(
    fail_stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure on one local rank during preflight or shard reading reaches the collective
    error sync so healthy sibling ranks exit instead of blocking."""
    cfg = _tiny_vlm_config()
    weights = _make_synthetic_weights(cfg)
    shard_names = _write_sharded_checkpoint(weights, tmp_path, with_index=True)
    fail_shard = shard_names[0]

    local_size = 2
    barrier = threading.Barrier(local_size, timeout=5.0)
    stop = threading.Event()
    slots: list[object] = [None] * local_size

    class _SharedLocalComm:
        def __init__(self, rank: int) -> None:
            self._rank = rank

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return local_size

        def Barrier(self) -> None:
            barrier.wait()

        def allgather(self, payload):
            slots[self._rank] = payload
            barrier.wait()
            gathered = list(slots)
            barrier.wait()
            return gathered

    comms = [_SharedLocalComm(r) for r in range(local_size)]
    tls = threading.local()
    warmed = [False] * local_size
    dropped: list[tuple[int, str]] = []
    drop_lock = threading.Lock()
    real_validate = W.validate_checkpoint_keys
    real_open = W.safe_open

    def _validate(*args, **kwargs):
        if stop.is_set():
            raise RuntimeError("test aborted")
        if fail_stage == "preflight" and getattr(tls, "rank", None) == 1:
            raise OSError("simulated preflight error")
        return real_validate(*args, **kwargs)

    def _warm(path: Path, r: int, _s: int) -> None:
        if stop.is_set():
            raise RuntimeError("test aborted")
        if Path(path).name == fail_shard:
            warmed[r] = True

    def _open(path, *args, **kwargs):
        if stop.is_set():
            raise RuntimeError("test aborted")
        if (
            fail_stage == "shard"
            and getattr(tls, "rank", None) == 1
            and Path(path).name == fail_shard
            and warmed[1]
        ):
            raise OSError("simulated shard read error")
        return real_open(path, *args, **kwargs)

    def _drop(path: Path) -> None:
        with drop_lock:
            dropped.append((tls.rank, Path(path).name))

    monkeypatch.setattr(W, "_local_shard_comm", lambda dec: comms[dec.model_config.mapping.rank])
    monkeypatch.setattr(W, "validate_checkpoint_keys", _validate)
    monkeypatch.setattr(W, "_warm_shard", _warm)
    monkeypatch.setattr(W, "safe_open", _open)
    monkeypatch.setattr(W, "_drop_page_cache", _drop)

    raised: list[BaseException | None] = [None] * local_size

    def _worker(rank: int) -> None:
        tls.rank = rank
        model = _make_tiny_vlm_shell(cfg, _make_layout_mapping("tp2", rank))
        try:
            load_mistral_5_flash_checkpoint(model, tmp_path)
        except BaseException as exc:  # noqa: BLE001
            raised[rank] = exc

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(local_size)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), f"worker thread deadlocked during {fail_stage} failure"
    finally:
        stop.set()
        barrier.abort()
        for t in threads:
            if t.is_alive():
                t.join(timeout=5.0)
            assert not t.is_alive()

    expected_msg, expected_context, expected_dropped = {
        "preflight": ("simulated preflight error", "checkpoint preflight", []),
        "shard": ("simulated shard read error", f"loading shard {fail_shard}", [(0, fail_shard)]),
    }[fail_stage]

    assert isinstance(raised[1], OSError)
    assert expected_msg in str(raised[1])
    assert isinstance(raised[0], RuntimeError)
    assert f"Local rank 1 failed during {expected_context}" in str(raised[0])
    assert f"OSError: {expected_msg}" in str(raised[0])
    assert dropped == expected_dropped


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["tp2", "tep2", "dep2"])
@pytest.mark.parametrize("rank", [0, 1])
def test_streamed_checkpoint_matches_dict_loader_bit_for_bit(
    layout: str, rank: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamed shard loading matches dict-backed loading bit-for-bit across tp2, tep2, and dep2
    when layers span shards and vision keys reside in the final shard."""
    cfg = _tiny_vlm_config()
    weights = _make_synthetic_weights(cfg)
    shard_names = _write_sharded_checkpoint(weights, tmp_path, with_index=True)

    mapping = _make_layout_mapping(layout, rank)
    ref_model = _make_tiny_vlm_shell(cfg, mapping)
    stream_model = _make_tiny_vlm_shell(cfg, mapping)

    # Reference dict load.
    vision_dict = {k: v for k, v in weights.items() if k.startswith(VISION_WEIGHT_PREFIXES)}
    ref_model.mm_encoders["vision"].load_weights(vision_dict)
    load_mistral_5_flash_weights(ref_model.llm, weights)

    # Streamed checkpoint load (single-rank mode, track opens and drops).
    opened: list[str] = []
    dropped: list[str] = []
    real_open = W.safe_open
    monkeypatch.setattr(W, "_local_shard_comm", lambda _decoder: None)
    monkeypatch.setattr(
        W,
        "safe_open",
        lambda path, *a, ro=real_open, **kw: (
            opened.append(Path(path).name),
            ro(path, *a, **kw),
        )[1],
    )
    monkeypatch.setattr(W, "_drop_page_cache", lambda path: dropped.append(Path(path).name))

    load_mistral_5_flash_checkpoint(stream_model, tmp_path)

    # Every shard is opened and dropped exactly once (including the vision shard).
    assert opened == sorted(shard_names)
    assert dropped == sorted(shard_names)

    # Bit-for-bit equality on lm_head, every decoder parameter, every packed expert tensor, and vision.
    assert torch.equal(stream_model.llm.lm_head.weight, ref_model.llm.lm_head.weight)

    ref_dec = ref_model.llm.model
    stream_dec = stream_model.llm.model
    assert set(stream_dec.w.keys()) == set(ref_dec.w.keys())
    for name in sorted(ref_dec.w):
        got, ref = stream_dec.w[name], ref_dec.w[name]
        assert got.dtype == ref.dtype, f"dtype mismatch for {name}: {got.dtype} vs {ref.dtype}"
        assert torch.equal(got, ref), f"tensor mismatch for {name}"

    assert set(stream_dec.packed_experts.keys()) == set(ref_dec.packed_experts.keys())
    for prefix in sorted(ref_dec.packed_experts):
        got_exp = stream_dec.packed_experts[prefix]
        ref_exp = ref_dec.packed_experts[prefix]
        assert torch.equal(got_exp.w1_weight, ref_exp.w1_weight), f"{prefix} w1_weight mismatch"
        assert torch.equal(got_exp.w1_scale_mma, ref_exp.w1_scale_mma), (
            f"{prefix} w1_scale_mma mismatch"
        )
        assert torch.equal(got_exp.w2_weight, ref_exp.w2_weight), f"{prefix} w2_weight mismatch"
        assert torch.equal(got_exp.w2_scale_mma, ref_exp.w2_scale_mma), (
            f"{prefix} w2_scale_mma mismatch"
        )
        assert torch.equal(got_exp.alpha, ref_exp.alpha), f"{prefix} alpha mismatch"
        assert got_exp.num_local_experts == ref_exp.num_local_experts
        assert got_exp.hidden_size == ref_exp.hidden_size
        assert got_exp.intermediate_size_local == ref_exp.intermediate_size_local
        assert got_exp.intermediate_size_full == ref_exp.intermediate_size_full
        assert got_exp.hidden_size_padded == ref_exp.hidden_size_padded
        assert got_exp.intermediate_size_padded == ref_exp.intermediate_size_padded
        assert got_exp.tp_rank == ref_exp.tp_rank
        assert got_exp.tp_size == ref_exp.tp_size

    ref_vis = ref_model.mm_encoders["vision"].w
    stream_vis = stream_model.mm_encoders["vision"].w
    assert set(stream_vis.keys()) == set(ref_vis.keys())
    for name in sorted(ref_vis):
        assert stream_vis[name].dtype == ref_vis[name].dtype
        assert torch.equal(stream_vis[name], ref_vis[name]), f"vision mismatch for {name}"


@pytest.mark.cpu_only
def test_streamed_checkpoint_without_index_and_custom_pack_fn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`checkpoint_shards` discovers shards without an index file and `load_mistral_5_flash_checkpoint`
    supports custom `pack_experts_fn` passthrough matching `load_mistral_5_flash_weights`."""
    cfg = _tiny_vlm_config()
    weights = _make_synthetic_weights(cfg, seed=7)
    _write_sharded_checkpoint(weights, tmp_path, with_index=False)

    mapping = _make_layout_mapping("tp2", rank=1)
    model = _make_tiny_vlm_shell(cfg, mapping)
    monkeypatch.setattr(W, "_local_shard_comm", lambda _decoder: None)

    packed_calls: list[tuple[tuple[int, ...], int, int]] = []

    def _custom_pack(w1, w1_sf, w2, w2_sf, *, tp_rank=0, tp_size=1, device=None):
        del w1_sf, w2, w2_sf, device
        packed_calls.append((tuple(w1.shape), tp_rank, tp_size))
        return {"w1": w1.clone()}

    load_mistral_5_flash_checkpoint(model, tmp_path, pack_experts_fn=_custom_pack)

    # 2 MoE backbone blocks + 1 MTP layer, all 4 experts on tp2 (ep=1) passed unsharded to custom fn.
    assert len(packed_calls) == 3
    for shape, tp_rank, tp_size in packed_calls:
        assert shape == (4, 128, 32)
        assert (tp_rank, tp_size) == (1, 2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("inject_failure", [True, False])
def test_streamed_load_multi_node_global_preflight_sync(
    inject_failure: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a 2-node x 2-rank layout, global preflight sync propagates a node-1 preflight failure
    to node-0 ranks without deadlocking, and allows healthy multi-node loads to complete."""
    cfg = _tiny_vlm_config()
    weights = _make_synthetic_weights(cfg)
    _write_sharded_checkpoint(weights, tmp_path, with_index=True)

    num_nodes = 2
    local_size = 2
    world_size = num_nodes * local_size

    class _BarrierComm:
        def __init__(self, size: int) -> None:
            self._size = size
            self._barrier = threading.Barrier(size, timeout=5.0)
            self._slots: list[object] = [None] * size

        def view(self, rank: int):
            parent = self

            class _RankView:
                def Get_rank(self) -> int:
                    return rank

                def Get_size(self) -> int:
                    return parent._size

                def Barrier(self) -> None:
                    parent._barrier.wait()

                def allgather(self, payload):
                    parent._slots[rank] = payload
                    parent._barrier.wait()
                    gathered = list(parent._slots)
                    parent._barrier.wait()
                    return gathered

            return _RankView()

        def abort(self) -> None:
            self._barrier.abort()

    node_comms = [_BarrierComm(local_size) for _ in range(num_nodes)]
    global_comm = _BarrierComm(world_size)
    local_views = [node_comms[r // local_size].view(r % local_size) for r in range(world_size)]
    global_views = [global_comm.view(r) for r in range(world_size)]

    stop = threading.Event()
    tls = threading.local()
    opened_by_rank: dict[int, list[str]] = {r: [] for r in range(world_size)}
    open_lock = threading.Lock()
    real_validate = W.validate_checkpoint_keys
    real_open = W.safe_open

    def _validate(*args, **kwargs):
        if stop.is_set():
            raise RuntimeError("test aborted")
        if inject_failure and getattr(tls, "global_rank", None) == 3:
            raise OSError("missing shard on node 1")
        return real_validate(*args, **kwargs)

    def _open(path, *args, **kwargs):
        if stop.is_set():
            raise RuntimeError("test aborted")
        with open_lock:
            opened_by_rank[tls.global_rank].append(Path(path).name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(
        W, "_local_shard_comm", lambda dec: local_views[dec.model_config.mapping.rank]
    )
    monkeypatch.setattr(
        W, "_global_shard_comm", lambda dec: global_views[dec.model_config.mapping.rank]
    )
    monkeypatch.setattr(W, "validate_checkpoint_keys", _validate)
    monkeypatch.setattr(W, "_warm_shard", lambda *_a, **_kw: None)
    monkeypatch.setattr(W, "safe_open", _open)
    monkeypatch.setattr(W, "_drop_page_cache", lambda *_a, **_kw: None)

    raised: list[BaseException | None] = [None] * world_size

    def _worker(global_rank: int) -> None:
        tls.global_rank = global_rank
        mapping = Mapping(
            world_size=world_size,
            rank=global_rank,
            gpus_per_node=local_size,
            tp_size=world_size,
            moe_tp_size=world_size,
            moe_ep_size=1,
            enable_attention_dp=False,
        )
        model = _make_tiny_vlm_shell(cfg, mapping)
        try:
            load_mistral_5_flash_checkpoint(model, tmp_path)
        except BaseException as exc:  # noqa: BLE001
            raised[global_rank] = exc

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "multi-node worker thread deadlocked during preflight sync"
    finally:
        stop.set()
        global_comm.abort()
        for nc in node_comms:
            nc.abort()
        for t in threads:
            if t.is_alive():
                t.join(timeout=5.0)
            assert not t.is_alive()

    if inject_failure:
        assert isinstance(raised[3], OSError)
        assert "missing shard on node 1" in str(raised[3])
        for healthy_rank in (0, 1, 2):
            assert isinstance(raised[healthy_rank], RuntimeError)
            assert "Global rank 3 failed during checkpoint preflight" in str(raised[healthy_rank])
            assert "OSError: missing shard on node 1" in str(raised[healthy_rank])
        # No rank on node 0 or node 1 proceeds to open any shard after preflight failure.
        for r in range(world_size):
            assert opened_by_rank[r] == []
    else:
        assert raised == [None] * world_size
        for r in range(world_size):
            assert len(opened_by_rank[r]) > 0


@pytest.mark.cpu_only
def test_global_shard_comm_falls_back_to_torch_distributed_when_mpi_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When MPI is disabled, _global_shard_comm uses torch.distributed if initialized."""
    import tensorrt_llm._utils as tllm_utils

    decoder = SimpleNamespace(model_config=SimpleNamespace(mapping=SimpleNamespace(world_size=8)))
    monkeypatch.setattr(tllm_utils, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 5)

    comm = W._global_shard_comm(decoder)
    assert isinstance(comm, W._TorchDistGlobalComm)
    assert comm.Get_size() == 8
    assert comm.Get_rank() == 5
