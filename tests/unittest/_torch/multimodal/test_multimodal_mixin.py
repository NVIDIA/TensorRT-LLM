# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import weakref
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import tensorrt_llm._torch.models.modeling_multimodal_mixin as mixin_module
import tensorrt_llm._torch.models.multimodal_encoder_data_parallel as dp_module
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    MultimodalEncoderContractError,
    MultimodalModelMixin,
    _assemble_multimodal_encoder_embeddings,
    _reorder_embeds_by_manifest,
    make_multimodal_encoder_model_config,
)
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.pyexecutor.model_loader import (
    ModelLoader,
    _validate_multimodal_encoder_parallelism,
)
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.llmapi.llm_args import MultimodalConfig
from tensorrt_llm.mapping import Mapping


def make_embedding(
    num_embeddings: int = 100, hidden_size: int = 16, device: str = "cpu"
) -> Embedding:
    torch.manual_seed(0)
    emb = Embedding(num_embeddings=num_embeddings, embedding_dim=hidden_size)
    emb.weight.data.normal_(mean=0.0, std=0.02)
    return emb.to(device)


class DummyMultimodalModel(MultimodalModelMixin):
    def __init__(self, embedding: Embedding, mm_token_ids: torch.Tensor):
        self.model_config = ModelConfig()
        self.embedding = embedding
        self._mm_token_ids = mm_token_ids

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        return self._mm_token_ids

    @property
    def text_embedding_layer(self) -> Embedding:
        return self.embedding

    @property
    def embedding_dim(self) -> int:
        return self.embedding.embedding_dim

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.embedding.weight.dtype

    def encode_multimodal_inputs(self, multimodal_params):
        raise AssertionError("Tests use cached multimodal embeddings and should not encode.")


class TensorEncoderMultimodalModel(DummyMultimodalModel):
    def __init__(
        self,
        embedding: Embedding,
        mm_token_ids: torch.Tensor,
        mm_embeds: torch.Tensor,
    ):
        super().__init__(embedding, mm_token_ids)
        self.mm_embeds = mm_embeds

    def encode_multimodal_inputs(self, multimodal_params, **encoder_kwargs) -> torch.Tensor:
        return self.mm_embeds


class NoEmbeddingMetadataMultimodalModel(DummyMultimodalModel):
    supports_encoder_cache = True

    @property
    def embedding_dim(self) -> int:
        raise NotImplementedError

    @property
    def embedding_dtype(self) -> torch.dtype:
        raise NotImplementedError


class CountingEncoderMultimodalModel(DummyMultimodalModel):
    supports_encoder_cache = True

    def __init__(
        self,
        embedding: Embedding,
        mm_token_ids: torch.Tensor,
        *,
        encoder_cache_max_bytes: int = 0,
    ):
        super().__init__(embedding, mm_token_ids)
        self.model_config = ModelConfig(
            multimodal_config=MultimodalConfig(encoder_cache_max_bytes=encoder_cache_max_bytes)
        )
        self.encode_calls = 0
        self._initialize_multimodal_encoder_cache(encoder_cache_max_bytes)

    def encode_multimodal_inputs(self, multimodal_params, **encoder_kwargs) -> torch.Tensor:
        self.encode_calls += 1
        total_rows = 0
        for param in multimodal_params:
            # Residuals built by the partial-cache path carry `multimodal_embedding_lengths`
            # but no `multimodal_runtime`; fall through to the metadata in that case.
            if param.multimodal_runtime is not None:
                total_rows += param.multimodal_runtime.total_embeds_in_request
            else:
                total_rows += sum(param.get_item_layout()[1])
        return torch.full(
            (total_rows, self.embedding.embedding_dim),
            float(self.encode_calls),
            dtype=torch.float32,
        )


class DataParallelEncoderMultimodalModel(DummyMultimodalModel):
    supports_mm_encoder_data_parallel = True

    def __init__(self, rank: int, *, enable_attention_dp: bool = False):
        embedding = make_embedding(num_embeddings=8, hidden_size=2)
        super().__init__(embedding, torch.tensor([7]))
        self.model_config = ModelConfig(
            mapping=Mapping(
                world_size=2,
                rank=rank,
                tp_size=2,
                enable_attention_dp=enable_attention_dp,
            ),
            multimodal_config=MultimodalConfig(
                encoder_data_parallel_size=2,
                encoder_cache_max_bytes=0,
            ),
        )
        make_multimodal_encoder_model_config(self.model_config)
        self.peer_output = None
        self.encoded_item_ids = []

    def encode_multimodal_inputs(self, multimodal_params, **encoder_kwargs) -> torch.Tensor:
        embeddings = []
        for param in multimodal_params:
            metadata = param.item_metadata
            lengths = metadata.output_embedding_lengths
            item_ids = []
            for modality, index in metadata.item_refs:
                payload = param.multimodal_data[modality]
                field = "input_features" if modality == "audio" else "pixel_values"
                item_ids.append(float(payload[field][index].flatten()[0]))
            self.encoded_item_ids.extend(int(item_id) for item_id in item_ids)
            for item_id, length in zip(item_ids, lengths, strict=True):
                embeddings.append(torch.full((length, 2), float(item_id)))
        return torch.cat(embeddings, dim=0)

    def _allgather_encoder_dp_output(
        self, tensor: torch.Tensor, row_counts: list[int]
    ) -> torch.Tensor:
        assert self.peer_output is not None
        outputs = (
            [tensor, self.peer_output]
            if self.model_config.mapping.tp_rank == 0
            else [self.peer_output, tensor]
        )
        assert [output.shape[0] for output in outputs] == row_counts
        return torch.cat(outputs)

    def _exchange_encoder_status(self, values: Sequence[int]) -> list[list[int]]:
        return _status_rows_with_ok_peer(self.model_config.mapping.tp_rank, values)


def _status_rows_with_ok_peer(tp_rank: int, values: Sequence[int]) -> list[list[int]]:
    """A TP2 status exchange where the peer rank reports success."""
    rows = [[0] * len(values) for _ in range(2)]
    rows[tp_rank] = list(values)
    return rows


def make_cached_multimodal_param(mm_embeds: torch.Tensor) -> MultimodalParams:
    return MultimodalParams(multimodal_data={"multimodal_embedding": mm_embeds})


def make_raw_multimodal_param() -> MultimodalParams:
    return MultimodalParams(multimodal_data={"image": {"pixel_values": torch.empty(1)}})


def make_runtime(total_embeds: int) -> MultimodalRuntimeData:
    return MultimodalRuntimeData(
        embed_mask_cumsum=torch.arange(1, total_embeds + 1, dtype=torch.int64),
        past_seen_token_num=0,
        chunk_end_pos=total_embeds,
    )


def make_keyed_multimodal_param(
    *,
    item_hashes: list[list[int]] | None = None,
    embedding_lengths: list[int] | None = None,
    kwargs_hash: str | None = "kwargs-a",
    local_embedding: torch.Tensor | None = None,
) -> MultimodalParams:
    if item_hashes is None:
        item_hashes = [[1, 2, 3, 4, 5, 6, 7, 8]]
    if embedding_lengths is None:
        embedding_lengths = [2]
    n_items = len(embedding_lengths)

    # Pattern-A image data so the mixin's default `build_multimodal_encoder_input` can
    # slice this param (dim-0 `pixel_values [B, C, H, W]` parallel to a per-item
    # `image_sizes` list).
    mm_data = {
        "image": {
            "pixel_values": torch.arange(n_items * 3 * 2 * 2, dtype=torch.float32).reshape(
                n_items, 3, 2, 2
            ),
            "image_sizes": [[2, 2]] * n_items,
        },
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            [("image", i) for i in range(len(embedding_lengths))],
            output_embedding_lengths=embedding_lengths,
        ),
        "mm_processor_kwargs_hash": kwargs_hash,
    }
    if local_embedding is not None:
        mm_data["multimodal_embedding"] = local_embedding

    return MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=item_hashes,
            multimodal_positions=[0] * len(item_hashes),
            multimodal_lengths=embedding_lengths,
        ),
        multimodal_data=mm_data,
        multimodal_runtime=make_runtime(sum(embedding_lengths)),
    )


def make_encoder_dp_param() -> MultimodalParams:
    return MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.tensor([10.0, 20.0, 30.0]).reshape(3, 1, 1, 1),
                "image_sizes": [[1, 1], [1, 1], [1, 1]],
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", 0), ("image", 1), ("image", 2)],
                encoder_token_lengths=[4, 1, 3],
                output_embedding_lengths=[4, 1, 3],
            ),
        }
    )


def make_encoder_dp_param_with_input_costs() -> MultimodalParams:
    param = make_encoder_dp_param()
    param.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
        item_refs=[("image", 0), ("image", 1), ("image", 2)],
        encoder_token_lengths=[1, 100, 1],
        output_embedding_lengths=[4, 1, 3],
    )
    return param


@pytest.mark.parametrize("frozen", [False, True], ids=["unfrozen", "frozen"])
@pytest.mark.parametrize("world_size,rank", [(2, 1), (4, 3)])
@pytest.mark.cpu_only
def test_make_multimodal_encoder_model_config_replicates_encoder_mapping(world_size, rank, frozen):
    model_config = ModelConfig(
        mapping=Mapping(world_size=world_size, rank=rank, tp_size=world_size),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=world_size),
    )
    # Configs from ModelConfig.from_pretrained are frozen.
    model_config._frozen = frozen

    encoder_config = make_multimodal_encoder_model_config(model_config)

    assert encoder_config is not model_config
    assert encoder_config._frozen == frozen
    assert encoder_config.extra_attrs is model_config.extra_attrs
    assert model_config._mm_encoder_parallel_layout.mapping is encoder_config.mapping
    other_worker = replace(model_config, disable_mm_encoder=True)
    other_worker.extra_attrs = model_config.extra_attrs
    assert other_worker._mm_encoder_parallel_layout is None
    assert model_config.mapping.tp_size == world_size
    assert encoder_config.mapping.tp_size == 1
    assert encoder_config.mapping.pp_size == world_size
    assert encoder_config.mapping.rank == rank
    assert encoder_config.mapping.local_rank == model_config.mapping.local_rank


@pytest.mark.cpu_only
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("enable_attention_dp", [False, True])
def test_default_encoder_config_preserves_mapping(pp_size, enable_attention_dp):
    model_config = ModelConfig(
        mapping=Mapping(
            world_size=2 * pp_size,
            rank=0,
            tp_size=2,
            pp_size=pp_size,
            enable_attention_dp=enable_attention_dp,
        ),
        multimodal_config=MultimodalConfig(),
    )

    encoder_config = make_multimodal_encoder_model_config(model_config)

    assert encoder_config.mapping.tp_size == model_config.mapping.tp_size
    assert encoder_config.mapping.pp_size == model_config.mapping.pp_size
    assert encoder_config.mapping.enable_attention_dp == enable_attention_dp


@pytest.mark.cpu_only
@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize("encoder_dp", [1, 2, 4])
def test_explicit_encoder_mapping_is_independent_of_llm_attention_dp(attention_dp, encoder_dp):
    model_config = ModelConfig(
        mapping=Mapping(world_size=4, rank=3, tp_size=4, enable_attention_dp=attention_dp),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=encoder_dp),
    )
    encoder_config = make_multimodal_encoder_model_config(model_config)
    assert encoder_config.mapping.tp_size == 4 // encoder_dp
    assert encoder_config.mapping.tp_group == list(range(4 - 4 // encoder_dp, 4))
    assert not encoder_config.mapping.enable_attention_dp
    assert model_config.mapping.enable_attention_dp == attention_dp
    assert model_config.mapping.tp_size == 4


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "attention_dp,encoder_dp,tp_size,distributes_items,collective",
    [
        (False, None, 4, False, False),
        (True, None, 4, False, False),
        (False, 1, 4, False, False),
        (True, 1, 4, False, True),
        (False, 2, 2, True, False),
        (True, 2, 2, True, True),
        (False, 4, 1, True, False),
        (True, 4, 1, False, False),
    ],
)
def test_encoder_parallel_layout_is_resolved_once_from_config(
    attention_dp, encoder_dp, tp_size, distributes_items, collective
):
    model = DummyMultimodalModel(make_embedding(), torch.tensor([7]))
    model.model_config = ModelConfig(
        mapping=Mapping(world_size=4, rank=3, tp_size=4, enable_attention_dp=attention_dp),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=encoder_dp),
    )

    make_multimodal_encoder_model_config(model.model_config)
    layout = model._encoder_parallel_layout

    assert model._encoder_parallel_layout is layout
    assert layout.tp_size == tp_size
    assert layout.dp_size == (encoder_dp or 1)
    assert layout.dp_rank == 3 // tp_size
    assert layout.distributes_items == distributes_items
    assert layout.collective == collective
    if encoder_dp is None:
        assert layout.mapping is model.model_config.mapping
    else:
        assert layout.mapping.tp_group == list(range(4 - tp_size, 4))


@pytest.mark.cpu_only
def test_unset_encoder_dp_runs_local_encoder_without_config_lookup(monkeypatch):
    class Model(TensorEncoderMultimodalModel):
        supports_mm_encoder_data_parallel = True

    model = Model(make_embedding(), torch.tensor([7]), torch.ones(2, 2))
    model.model_config = ModelConfig(multimodal_config=MultimodalConfig())

    def unexpected_lookup(_):
        pytest.fail("A local encoder call read the replica layout or model config")

    for name in ("model_config", "_encoder_parallel_layout"):
        monkeypatch.setattr(Model, name, property(unexpected_lookup), raising=False)

    params = [make_keyed_multimodal_param()]
    assert model._run_multimodal_encoder(params) is model.mm_embeds
    (item,) = model.forward_multimodal_encoder_items([(params[0], [2], "image")])
    torch.testing.assert_close(item, model.mm_embeds)


@pytest.mark.cpu_only
def test_encoder_data_parallel_partitions_items_and_restores_order():
    param = make_encoder_dp_param()
    rank_zero_model = DataParallelEncoderMultimodalModel(rank=0)
    rank_zero_model.peer_output = torch.tensor([20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)

    output = rank_zero_model._run_multimodal_encoder([param])

    assert rank_zero_model.encoded_item_ids == [10]
    expected = torch.tensor([10.0] * 4 + [20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)
    torch.testing.assert_close(output, expected)


@pytest.mark.cpu_only
def test_item_scheduled_encoder_uses_data_parallel_execution():
    param = make_encoder_dp_param()
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.peer_output = torch.tensor([20.0]).unsqueeze(1).repeat(1, 2)

    encoder_inputs = model.prepare_multimodal_encoder_inputs([(param, 1), (param, 2)])
    outputs = model.forward_multimodal_encoder_items(encoder_inputs)

    assert model.encoded_item_ids == [30]
    item_metadata = encoder_inputs[0][0].multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert item_metadata.item_refs == (("image", 0), ("image", 1))
    assert item_metadata.encoder_token_lengths == (1, 3)
    assert [output.shape[0] for output in outputs] == [1, 3]
    expected = torch.tensor([20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)
    torch.testing.assert_close(torch.cat(outputs), expected)


@pytest.mark.cpu_only
def test_encoder_dp_uses_the_model_item_slicer() -> None:
    param = make_encoder_dp_param_with_input_costs()
    param.multimodal_data["image"]["custom_tiles"] = param.multimodal_data["image"].pop(
        "pixel_values"
    )
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.peer_output = torch.tensor([10.0] * 4 + [30.0] * 3).unsqueeze(1).repeat(1, 2)

    def slice_tiles(
        source: MultimodalParams,
        indices: Sequence[int],
        modality: str | None = None,
    ) -> MultimodalParams:
        assert modality == "image"
        return MultimodalParams(
            multimodal_data={
                "image": {
                    "pixel_values": source.multimodal_data["image"]["custom_tiles"][list(indices)]
                },
            }
        )

    with patch.object(model, "build_multimodal_encoder_input", side_effect=slice_tiles):
        output = model._run_multimodal_encoder([param])

    assert model.encoded_item_ids == [20]
    expected = torch.tensor([10.0] * 4 + [20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)
    torch.testing.assert_close(output, expected)


def make_interleaved_encoder_dp_param() -> MultimodalParams:
    metadata = MultimodalItemMetadata(
        item_refs=[("image", 1), ("audio", 0), ("image", 0)],
        encoder_token_lengths=[1, 100, 1],
        output_embedding_lengths=[4, 1, 3],
        input_partitions={
            "image": {"pixel_values": MultimodalItemPartition()},
            "audio": {"input_features": MultimodalItemPartition()},
        },
    )
    return MultimodalParams(
        multimodal_data={
            "image": {"pixel_values": torch.tensor([30.0, 10.0]).reshape(2, 1, 1, 1)},
            "audio": {"input_features": torch.tensor([20.0]).reshape(1, 1, 1)},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
        }
    )


@pytest.mark.cpu_only
def test_encoder_dp_uses_modality_local_indices_in_prompt_order() -> None:
    param = make_interleaved_encoder_dp_param()
    metadata = param.item_metadata
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.peer_output = torch.tensor([10.0] * 4 + [30.0] * 3).unsqueeze(1).repeat(1, 2)

    output = model._run_multimodal_encoder([param])

    assert model.encoded_item_ids == [20]
    assert param.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] is metadata
    expected = torch.tensor([10.0] * 4 + [20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)
    torch.testing.assert_close(output, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [0, 1])
def test_item_scheduled_encoder_dp_gathers_all_modality_runs_once(rank):
    model = DataParallelEncoderMultimodalModel(rank=rank)
    param = make_interleaved_encoder_dp_param()
    image_rows = [10.0] * 4 + [30.0] * 3
    peer_rows = image_rows if rank == 0 else [20.0]
    model.peer_output = torch.tensor(peer_rows).unsqueeze(1).repeat(1, 2)
    encoder_inputs = model.prepare_multimodal_encoder_inputs([(param, i) for i in range(3)])

    with (
        patch.object(
            model, "encode_multimodal_inputs", wraps=model.encode_multimodal_inputs
        ) as encode,
        patch.object(
            model, "_exchange_encoder_status", wraps=model._exchange_encoder_status
        ) as vote,
        patch.object(
            model, "_allgather_encoder_dp_output", wraps=model._allgather_encoder_dp_output
        ) as gather,
    ):
        outputs = model.forward_multimodal_encoder_items(encoder_inputs)

    # The two image runs on rank 1 reach its local hook together.
    assert model.encoded_item_ids == ([20] if rank == 0 else [10, 30])
    encode.assert_called_once()
    vote.assert_called_once_with([dp_module.EncoderDpStatus.OK])
    assert gather.call_count == 1
    assert gather.call_args.args[1] == [1, 7]
    torch.testing.assert_close(
        outputs, [torch.full((size, 2), value) for size, value in [(4, 10.0), (1, 20.0), (3, 30.0)]]
    )


@pytest.mark.cpu_only
def test_item_scheduled_encoder_dp_stops_before_output_gather_on_replica_peer_error():
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.model_config = ModelConfig(
        mapping=Mapping(world_size=4, rank=2, tp_size=4),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=2),
    )
    make_multimodal_encoder_model_config(model.model_config)
    param = make_interleaved_encoder_dp_param()
    encoder_inputs = model.prepare_multimodal_encoder_inputs([(param, i) for i in range(3)])

    with (
        patch.object(
            model, "_exchange_encoder_status", side_effect=[[[0]] * 4, [[0], [0], [0], [1]]]
        ) as vote,
        patch.object(model, "_allgather_encoder_dp_output") as gather,
    ):
        with pytest.raises(MultimodalEncoderContractError, match=r"rank\(s\) \[3\]"):
            model.forward_multimodal_encoder_items(encoder_inputs)

    assert model.encoded_item_ids == [10, 30]
    assert [call.args[0] for call in vote.call_args_list] == [[0], [0]]
    gather.assert_not_called()


@pytest.mark.cpu_only
def test_encoder_dp_keeps_requests_atomic_without_encoder_token_lengths() -> None:
    param = make_encoder_dp_param()
    param.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
        [("image", 0), ("image", 1), ("image", 2)],
        output_embedding_lengths=[4, 1, 3],
    )
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.peer_output = torch.empty(0, 2)

    output = model._run_multimodal_encoder([param])

    assert model.encoded_item_ids == [10, 20, 30]
    expected = torch.tensor([10.0] * 4 + [20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)
    torch.testing.assert_close(output, expected)


@pytest.mark.cpu_only
def test_encoder_dp_rejects_requests_without_output_lengths() -> None:
    param = make_encoder_dp_param()
    del param.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.peer_output = torch.empty(0, 2)

    # Without output lengths a rank cannot know its share, so it must not
    # quietly encode the whole batch.
    with pytest.raises(MultimodalEncoderContractError, match="output_embedding_lengths"):
        model._run_multimodal_encoder([param])
    assert model.encoded_item_ids == []


@pytest.mark.cpu_only
def test_encoder_data_parallel_uses_physical_input_token_costs():
    param = make_encoder_dp_param_with_input_costs()
    model = DataParallelEncoderMultimodalModel(rank=0)
    model.peer_output = torch.tensor([10.0] * 4 + [30.0] * 3).unsqueeze(1).repeat(1, 2)

    output = model._run_multimodal_encoder([param])

    assert model.encoded_item_ids == [20]
    expected = torch.tensor([10.0] * 4 + [20.0] + [30.0] * 3).unsqueeze(1).repeat(1, 2)
    torch.testing.assert_close(output, expected)


@pytest.mark.cpu_only
def test_attention_data_parallel_encodes_only_local_requests_without_collective():
    model = DataParallelEncoderMultimodalModel(rank=1, enable_attention_dp=True)
    param = make_encoder_dp_param()

    output = model._run_multimodal_encoder([param])

    assert model.encoded_item_ids == [10, 20, 30]
    assert output.shape == (8, 2)


class _SharedEncoderTpModel(torch.nn.Module, MultimodalModelMixin):
    """TP2 with attention DP and encoder TP over both ranks, seen from rank 1."""

    supports_mm_encoder_data_parallel = True

    def __init__(self, num_tokens: int, dim: int, device: str):
        torch.nn.Module.__init__(self)
        self.model_config = ModelConfig(
            mapping=Mapping(world_size=2, rank=1, tp_size=2, enable_attention_dp=True),
            multimodal_config=MultimodalConfig(
                encoder_data_parallel_size=1, encoder_cache_max_bytes=0
            ),
        )
        make_multimodal_encoder_model_config(self.model_config)
        self.num_tokens, self.dim, self.out_device = num_tokens, dim, device
        # Keep only keys and ids: holding the params would keep their buffers alive.
        self.encoded_keys: list[set[str]] = []
        self.encoded_ids: list[int] = []
        self.outputs: list[weakref.ref] = []

    def _exchange_encoder_status(self, values: Sequence[int]) -> list[list[int]]:
        return _status_rows_with_ok_peer(self.model_config.mapping.tp_rank, values)

    def encode_multimodal_inputs(self, multimodal_params, **encoder_kwargs) -> torch.Tensor:
        self.encoded_keys.extend(set(param.multimodal_data) for param in multimodal_params)
        self.encoded_ids.extend(id(param) for param in multimodal_params)
        output = torch.empty(self.num_tokens, self.dim, device=self.out_device)
        self.outputs.append(weakref.ref(output))
        return output


def _shared_encoder_tp_input(num_tokens: int, dim: int, device: str) -> list:
    data = {
        "image": {"pixel_values": torch.zeros(num_tokens, dim, device=device)},
        # Full-prompt LLM data that the encoder does not read.
        "mrope_config": {"mrope_position_ids": torch.zeros(3, 1, 4096, device=device)},
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            [("image", 0)], output_embedding_lengths=[num_tokens]
        ),
    }
    return [(MultimodalParams(multimodal_data=data), [num_tokens], "image")]


class _SameBatchOnEveryRank:
    """Object allgather where the peer owner sent the same batch as this rank."""

    @staticmethod
    def get(mapping):
        return SimpleNamespace(tp_allgather=lambda obj, **kwargs: [obj, obj])


@pytest.mark.cpu_only
def test_shared_encoder_tp_sends_only_encoder_data_and_owner_uses_local_inputs():
    model = _SharedEncoderTpModel(num_tokens=4, dim=2, device="cpu")
    encoder_inputs = _shared_encoder_tp_input(num_tokens=4, dim=2, device="cpu")

    with patch.object(dp_module, "Distributed", _SameBatchOnEveryRank):
        outputs = model.forward_multimodal_encoder_items(encoder_inputs)

    # Owner 0 (the peer) sends only the encoder's data; owner 1 (this rank)
    # encodes its own local params.
    assert model.encoded_keys[0] == {"image", MULTIMODAL_ENCODER_ITEM_METADATA_KEY}
    assert model.encoded_ids[1] == id(encoder_inputs[0][0])
    assert [output.shape for output in outputs] == [(4, 2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_shared_encoder_tp_frees_each_owner_before_the_next():
    num_tokens, dim = 1024, 2048  # 8 MiB fp32 payload and output per owner
    payload_bytes = num_tokens * dim * 4
    model = _SharedEncoderTpModel(num_tokens, dim, device="cuda")
    encoder_inputs = _shared_encoder_tp_input(num_tokens, dim, device="cuda")
    gathered: list[weakref.ref] = []
    sent_elements = []
    alive_at_gather: list[list[bool]] = []

    def allgather(payload, mapping, dim=0, sizes=None):
        # Like NCCL, allocate the full receive buffer on every rank.
        sent_elements.append((payload.dtype, sum(sizes)))
        alive_at_gather.append([ref() is not None for ref in gathered + model.outputs])
        output = torch.empty(sum(sizes), dtype=payload.dtype, device="cuda")
        gathered.append(weakref.ref(output))
        return output

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with (
        patch.object(dp_module, "Distributed", _SameBatchOnEveryRank),
        patch.object(dp_module, "allgather", allgather),
    ):
        model.forward_multimodal_encoder_items(encoder_inputs)
    torch.cuda.synchronize()

    # Owner 0's payload and output are gone before owner 1 (this rank) sends.
    assert alive_at_gather == [[], [False, False]]
    # One packed byte buffer per owner. The full-prompt MRoPE positions are not sent.
    assert sent_elements == [(torch.uint8, payload_bytes)] * 2
    # One owner at a time: the sender's packed and received copies, or a
    # received payload and its output, never two owners at once.
    assert torch.cuda.max_memory_allocated() - base <= 2 * payload_bytes + (1 << 20)


class _OwnerTaggedEncoderModel(_SharedEncoderTpModel):
    """Shared encoder TP over ``tp_size`` ranks. Each output row holds its owner's tag.

    The input of the owner tagged ``bad_tag`` breaks the output contract with one extra row.
    """

    def __init__(self, tp_size=2, rank=1, device="cpu", bad_tag=None):
        super().__init__(num_tokens=2, dim=2, device=device)
        self.model_config = ModelConfig(
            mapping=Mapping(
                world_size=tp_size, rank=rank, tp_size=tp_size, enable_attention_dp=True
            ),
            multimodal_config=MultimodalConfig(
                encoder_data_parallel_size=1, encoder_cache_max_bytes=0
            ),
        )
        make_multimodal_encoder_model_config(self.model_config)
        self.bad_tag = bad_tag
        self.encoded_tags: list[list[int]] = []
        self.status_exchanges = 0

    def _exchange_encoder_status(self, values):
        self.status_exchanges += 1
        rows = [[0] * len(values) for _ in range(self.model_config.mapping.tp_size)]
        rows[self.model_config.mapping.tp_rank] = list(values)
        return rows

    def encode_multimodal_inputs(self, multimodal_params, **encoder_kwargs):
        tags = [int(p.multimodal_data["image"]["pixel_values"][0, 0]) for p in multimodal_params]
        self.encoded_tags.append(tags)
        extra = int(self.bad_tag in tags)
        embeddings = [torch.full((self.num_tokens, self.dim), float(tag)) for tag in tags]
        return torch.cat(embeddings + [torch.zeros(extra, self.dim)]).to(self.out_device)


def _owner_tagged_input(tag: float, device: str = "cpu", extra_dtype: bool = False) -> list:
    image = {"pixel_values": torch.full((2, 2), tag, device=device)}
    if extra_dtype:
        image["image_grid_thw"] = torch.ones(1, 3, dtype=torch.int64, device=device)
    data = {
        "image": image,
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            [("image", 0)], encoder_token_lengths=[4], output_embedding_lengths=[2]
        ),
    }
    return [(MultimodalParams(multimodal_data=data), [2], "image")]


class _EveryRankSendsATaggedBatch:
    """Object allgather where every rank sent this rank's batch, tagged with its rank."""

    @staticmethod
    def get(mapping):
        def tp_allgather(obj, **kwargs):
            leaves, *rest = obj
            return [
                (
                    [
                        torch.full_like(leaf, rank) if isinstance(leaf, torch.Tensor) else leaf
                        for leaf in leaves
                    ],
                    *rest,
                )
                for rank in range(mapping.tp_size)
            ]

        return SimpleNamespace(tp_allgather=tp_allgather)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "max_tokens,encoded_tags", [(None, [[0], [1]]), (8, [[0, 1]])], ids=["alone", "grouped"]
)
def test_shared_encoder_tp_groups_owners_that_fit_one_encoder_step(max_tokens, encoded_tags):
    model = _OwnerTaggedEncoderModel()

    with patch.object(dp_module, "Distributed", _EveryRankSendsATaggedBatch):
        outputs = model._forward_multimodal_encoder_items(
            _owner_tagged_input(1.0), max_tokens=max_tokens, max_items=2
        )

    # Each owner costs 4 tokens and 1 item, so both fit 8 tokens and 2 items.
    assert model.encoded_tags == encoded_tags
    torch.testing.assert_close(outputs, [torch.ones(2, 2)])


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad_tag", [0, 1], ids=["peer_input_fails", "own_input_fails"])
def test_shared_encoder_tp_group_error_fails_only_the_bad_owner(bad_tag):
    model = _OwnerTaggedEncoderModel(bad_tag=bad_tag)

    with patch.object(dp_module, "Distributed", _EveryRankSendsATaggedBatch):
        if bad_tag == 1:
            with pytest.raises(MultimodalEncoderContractError, match="does not match"):
                model._forward_multimodal_encoder_items(
                    _owner_tagged_input(1.0), max_tokens=8, max_items=2
                )
        else:
            outputs = model._forward_multimodal_encoder_items(
                _owner_tagged_input(1.0), max_tokens=8, max_items=2
            )
            torch.testing.assert_close(outputs, [torch.ones(2, 2)])

    # The group fails, so every rank encodes each owner alone.
    assert model.encoded_tags == [[0, 1], [0], [1]]


class _OutputTrackingEncoderModel(_OwnerTaggedEncoderModel):
    """Records, at each encoder call, which earlier encoder outputs are still alive."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.output_refs: list[weakref.ref] = []
        self.alive_at_encode: list[list[bool]] = []

    def encode_multimodal_inputs(self, multimodal_params, **encoder_kwargs):
        self.alive_at_encode.append([ref() is not None for ref in self.output_refs])
        output = super().encode_multimodal_inputs(multimodal_params, **encoder_kwargs)
        self.output_refs.append(weakref.ref(output))
        return output


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad_tag", [None, 1], ids=["success", "own_input_fails"])
def test_shared_encoder_tp_frees_each_group_before_the_next(bad_tag):
    # TP4 seen from rank 1. Groups [0, 1] and [2, 3]: each owner costs 4 tokens and 1 item.
    model = _OutputTrackingEncoderModel(tp_size=4, rank=1, bad_tag=bad_tag)

    with patch.object(dp_module, "Distributed", _EveryRankSendsATaggedBatch):
        if bad_tag is None:
            outputs = model._forward_multimodal_encoder_items(
                _owner_tagged_input(1.0), max_tokens=8, max_items=2
            )
            assert model.encoded_tags == [[0, 1], [2, 3]]
            torch.testing.assert_close(outputs, [torch.ones(2, 2)])
            assert outputs[0].untyped_storage().nbytes() == outputs[0].nbytes
        else:
            with pytest.raises(MultimodalEncoderContractError, match="does not match"):
                model._forward_multimodal_encoder_items(
                    _owner_tagged_input(1.0), max_tokens=8, max_items=2
                )
            # Group [0, 1] fails and is encoded again one owner at a time.
            assert model.encoded_tags == [[0, 1], [0], [1], [2, 3]]
    # Nothing from group [0, 1] is alive when group [2, 3] is encoded: not its
    # output (success), and not the saved error's frames (failure).
    assert not any(model.alive_at_encode[-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "max_tokens,status_exchanges,allgathers",
    [(None, 8 * 2, 8), (32, 2, 1)],
    ids=["one_owner_per_group", "one_group"],
)
def test_shared_encoder_tp_collectives_per_step(max_tokens, status_exchanges, allgathers):
    # TP8 with attention DP, seen from rank 3. Every owner has 2 CUDA dtypes.
    model = _OwnerTaggedEncoderModel(tp_size=8, rank=3, device="cuda")
    object_gathers = []
    sent = []

    def allgather(payload, mapping, dim=0, sizes=None):
        sent.append((payload.dtype, sizes))
        # Zeros: the peers' tags read as 0.
        return torch.zeros(sum(sizes), dtype=payload.dtype, device="cuda")

    class _Gather(_EveryRankSendsATaggedBatch):
        @staticmethod
        def get(mapping):
            gather = _EveryRankSendsATaggedBatch.get(mapping).tp_allgather
            return SimpleNamespace(tp_allgather=lambda obj: object_gathers.append(1) or gather(obj))

    with (
        patch.object(dp_module, "Distributed", _Gather),
        patch.object(dp_module, "allgather", allgather),
    ):
        model._forward_multimodal_encoder_items(
            _owner_tagged_input(3.0, "cuda", extra_dtype=True), max_tokens=max_tokens, max_items=8
        )

    # Per group one pack status and one encoder status; the batch status
    # goes with the one object gather. One packed byte allgather per group.
    assert model.status_exchanges == status_exchanges
    assert len(object_gathers) == 1
    assert len(sent) == allgathers
    assert {dtype for dtype, _ in sent} == {torch.uint8}


@pytest.mark.cpu_only
@pytest.mark.parametrize("size", [1, 2, 4])
@pytest.mark.parametrize("disabled", [False, True])
def test_encoder_data_parallel_checks_model_opt_in_before_construction(size, disabled):
    config = ModelConfig(
        mapping=Mapping(world_size=4, tp_size=4),
        disable_mm_encoder=disabled,
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=size),
    )
    with (
        patch.object(AutoModelForCausalLM, "_resolve_class", return_value=DummyMultimodalModel),
        patch.object(ModelLoader, "_load_and_validate_config", return_value=config),
        patch.object(AutoModelForCausalLM, "from_config") as constructor,
    ):
        with pytest.raises(NotImplementedError, match="DummyMultimodalModel.*does not support"):
            object.__new__(ModelLoader).load("unused", None)
        constructor.assert_not_called()


@pytest.mark.cpu_only
def test_default_encoder_does_not_require_parallel_integration():
    config = ModelConfig(multimodal_config=MultimodalConfig())
    with patch.object(AutoModelForCausalLM, "_resolve_class") as resolve:
        _validate_multimodal_encoder_parallelism(config)
    resolve.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("size", [None, 2])
def test_standalone_encoder_uses_its_replica_mapping(size):
    mapping = Mapping(world_size=2, tp_size=2, rank=1, enable_attention_dp=True)
    config = ModelConfig(
        pretrained_config=SimpleNamespace(architectures=["TestVisionModel"]),
        mm_encoder_only=True,
        mapping=mapping,
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=size),
    )
    tower = MagicMock()
    with patch(
        "tensorrt_llm._torch.models.modeling_auto.get_registered_vision_encoder",
        return_value=(tower, None),
    ):
        AutoModelForCausalLM.from_config(config)
    encoder_mapping = tower.call_args.args[0].mapping
    if size is None:
        assert encoder_mapping is mapping
    else:
        assert encoder_mapping.tp_size == 1
        assert encoder_mapping.tp_rank == 0
        assert not encoder_mapping.enable_attention_dp


@pytest.mark.cpu_only
def test_standalone_encoder_checks_ulysses_support_before_construction():
    config = ModelConfig(
        pretrained_config=SimpleNamespace(architectures=["TestVisionModel"]),
        mm_encoder_only=True,
        mapping=Mapping(world_size=2, cp_size=2, cp_config={"cp_type": "ULYSSES"}),
        multimodal_config=MultimodalConfig(),
    )
    tower = MagicMock(spec=torch.nn.Module)
    with patch(
        "tensorrt_llm._torch.models.modeling_auto.get_registered_vision_encoder",
        return_value=(tower, None),
    ):
        with pytest.raises(ValueError, match="does not support Ulysses context parallelism"):
            AutoModelForCausalLM.from_config(config)
        tower.assert_not_called()

        tower.supports_cp_ulysses = True
        assert AutoModelForCausalLM.from_config(config) is tower.return_value
        tower.assert_called_once_with(config, None)


@pytest.mark.cpu_only
def test_encoder_dp_does_not_revalidate_nested_text_submodels():
    config = ModelConfig(multimodal_config=MultimodalConfig(encoder_data_parallel_size=2))
    with (
        patch.object(AutoModelForCausalLM, "_resolve_class", return_value=DummyMultimodalModel),
        patch.object(DummyMultimodalModel, "__init__", return_value=None) as constructor,
    ):
        AutoModelForCausalLM.from_config(config)
        constructor.assert_called_once_with(config)


def test_reorder_modality_grouped_embeddings_restores_prompt_order():
    params = [
        MultimodalParams(
            multimodal_data={
                "image": {"pixel_values": torch.empty(2, 1)},
                "video": {"pixel_values_videos": torch.empty(3, 1)},
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("video", 0), ("image", 0)],
                    output_embedding_lengths=[3, 2],
                ),
            },
        )
    ]
    image_embeddings = torch.full((2, 1), 10.0)
    video_embeddings = torch.full((3, 1), 20.0)

    output = _reorder_embeds_by_manifest(
        [p.get_item_layout() for p in params],
        {"image": image_embeddings, "video": video_embeddings},
    )

    expected = torch.tensor([[20.0], [20.0], [20.0], [10.0], [10.0]])
    torch.testing.assert_close(output, expected)


@pytest.mark.cpu_only
def test_registered_multimodal_breakable_cuda_graph_support() -> None:
    from _torch.helpers import check_breakable_prefill_startup, make_stand_in_multimodal_model

    from tensorrt_llm._torch.models._arch_index import MODEL_ARCH_TO_MODULE
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import (
        DecoderModelForCausalLM,
        get_registered_model_class,
    )

    # A decoder without an architecture registration of its own is given as its class.
    expected_decoders = {
        "Cosmos3EdgeForConditionalGeneration": "Cosmos3EdgeForCausalLM",
        "Cosmos3ForConditionalGeneration": "Qwen3ForCausalLM",
        "Exaone4_5_ForConditionalGeneration": "Exaone4ForCausalLM",
        "Gemma4ForConditionalGeneration": "Gemma4ForCausalLM",
        "Gemma4UnifiedForConditionalGeneration": "Gemma4ForCausalLM",
        "MuseSparkForConditionalGeneration": MuseSparkOpenForCausalLM,
        "NemotronH_Nano_Omni_Reasoning_V3": "NemotronHForCausalLM",
        "NemotronH_Nano_VL_V2": "NemotronHForCausalLM",
        "NemotronH_Omni_Reasoning_V3": "NemotronHForCausalLM",
        "Qwen2VLForConditionalGeneration": "Qwen2ForCausalLM",
        "Qwen2_5_VLForConditionalGeneration": "Qwen2ForCausalLM",
        "Qwen3VLForConditionalGeneration": "Qwen3ForCausalLM",
        "Qwen3VLMoeForConditionalGeneration": "Qwen3MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration": "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration": "Qwen3_5MoeForCausalLM",
    }
    supported_architectures = set()
    for arch in MODEL_ARCH_TO_MODULE:
        model = get_registered_model_class(arch)
        assert model is not None, arch
        if not issubclass(model, MultimodalModelMixin):
            continue
        if arch not in expected_decoders:
            wrapper = make_stand_in_multimodal_model(
                model, DecoderModelForCausalLM, torch.nn.Identity()
            )
            with pytest.raises(ValueError, match=f"does not support {model.__name__}"):
                check_breakable_prefill_startup(wrapper)
            continue
        decoder = expected_decoders[arch]
        if isinstance(decoder, str):
            decoder = get_registered_model_class(decoder)
        assert decoder is not None, arch
        wrapper = make_stand_in_multimodal_model(model, decoder, torch.nn.Identity())
        check_breakable_prefill_startup(wrapper)
        supported_architectures.add(arch)

    assert supported_architectures == expected_decoders.keys()


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_prepared_embeds", [False, True])
def test_breakable_inputs_embed_through_text_embedding_hook(use_prepared_embeds):
    # The model exposes its embedding only through the mixin hook: no `llm.model.embed_tokens`.
    embedding = make_embedding(num_embeddings=16, hidden_size=4)
    model = DummyMultimodalModel(embedding, torch.tensor([15]))
    input_ids = torch.tensor([1, 2, 3])
    expected_embeds = embedding(input_ids)
    metadata = object()
    inputs = {
        "input_ids": None if use_prepared_embeds else input_ids,
        "inputs_embeds": expected_embeds if use_prepared_embeds else None,
        "attn_metadata": metadata,
    }
    if use_prepared_embeds:
        embedding.register_forward_pre_hook(
            lambda module, args: pytest.fail("prepared embeddings must bypass token lookup")
        )

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    assert not hasattr(model, "llm")
    assert prepared is not inputs
    assert prepared["input_ids"] is None
    assert prepared["attn_metadata"] is metadata
    torch.testing.assert_close(prepared["inputs_embeds"], expected_embeds, atol=0, rtol=0)
    if use_prepared_embeds:
        assert prepared["inputs_embeds"] is expected_embeds
    else:
        assert inputs["input_ids"] is input_ids
        assert inputs["inputs_embeds"] is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mrope_config",
    [
        None,
        {},
        {
            "mrope_rotary_cos_sin": torch.randn(1, 20),
            "mrope_position_deltas": torch.tensor([[2]], dtype=torch.int32),
        },
    ],
)
def test_breakable_inputs_leave_mrope_config_to_the_model(mrope_config):
    # Model-specific inputs such as MRoPE are prepared by the model's override of the hook.
    model = DummyMultimodalModel(make_embedding(), torch.tensor([99]))
    inputs = {"inputs_embeds": torch.randn(3, 4), "mrope_config": mrope_config}

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    assert prepared["mrope_config"] is mrope_config


class ExtraForwardKwargsMultimodalModel(DummyMultimodalModel):
    def get_language_model_extra_forward_kwargs(self, **kwargs):
        return {"orig_input_ids": None, "deepstack_embeds": []}


def _media_step_forward_kwargs(model: MultimodalModelMixin, **forward_kwargs) -> dict:
    """Language-model arguments for a three-token context step with media fused into the embeddings."""
    inputs_embeds = torch.zeros(3, model.embedding_dim)
    return model.get_language_model_forward_kwargs(
        attn_metadata=SimpleNamespace(num_contexts=1, num_generations=0),
        input_ids=None,
        raw_input_ids=torch.tensor([1, 99, 2]),
        position_ids=None,
        inputs_embeds=inputs_embeds,
        mm_inputs=mixin_module.PreparedLlmInputs(input_ids=None, inputs_embeds=inputs_embeds),
        return_context_logits=False,
        **forward_kwargs,
    )


@pytest.mark.cpu_only
def test_language_model_forward_kwargs_carry_speculative_decoding_and_lora_arguments():
    # Every wrapper's language model gets what a one-engine drafter and LoRA read; a wrapper that
    # dropped one would silently lose part of drafting.
    model = DummyMultimodalModel(make_embedding(), torch.tensor([99]))
    spec_metadata, resource_manager, lora_params = object(), object(), {"adapter": 1}

    kwargs = _media_step_forward_kwargs(
        model,
        spec_metadata=spec_metadata,
        resource_manager=resource_manager,
        lora_params=lora_params,
    )

    assert kwargs["spec_metadata"] is spec_metadata
    assert kwargs["resource_manager"] is resource_manager
    assert kwargs["lora_params"] is lora_params
    # The fused embeddings replace `input_ids`, so the drafter reads the prompt from `orig_input_ids`.
    assert kwargs["input_ids"] is None
    assert kwargs["orig_input_ids"].tolist() == [1, 99, 2]


@pytest.mark.cpu_only
@pytest.mark.parametrize("forward_kwargs", [{}, {"lora_params": None}], ids=["absent", "none"])
def test_language_model_forward_kwargs_omit_lora_params_without_lora(forward_kwargs):
    # The engine passes `lora_params` only while LoRA is active.
    model = DummyMultimodalModel(make_embedding(), torch.tensor([99]))

    kwargs = _media_step_forward_kwargs(model, **forward_kwargs)

    assert "lora_params" not in kwargs
    assert kwargs["spec_metadata"] is None
    assert kwargs["resource_manager"] is None


@pytest.mark.cpu_only
def test_language_model_extra_forward_kwargs_replace_the_defaults():
    model = ExtraForwardKwargsMultimodalModel(make_embedding(), torch.tensor([99]))

    kwargs = _media_step_forward_kwargs(model, spec_metadata=object())

    assert kwargs["orig_input_ids"] is None
    assert kwargs["deepstack_embeds"] == []


@pytest.mark.cpu_only
def test_forward_passes_speculative_decoding_and_lora_arguments_to_the_language_model():
    model = DummyMultimodalModel(make_embedding(), torch.tensor([99]))
    llm = model.llm = MagicMock()
    spec_metadata, resource_manager, lora_params = object(), object(), {"adapter": 1}
    input_ids = torch.tensor([1, 2, 3])

    model.forward(
        attn_metadata=SimpleNamespace(num_contexts=0, num_generations=3),
        input_ids=input_ids,
        position_ids=torch.arange(3),
        spec_metadata=spec_metadata,
        resource_manager=resource_manager,
        lora_params=lora_params,
    )

    kwargs = llm.forward.call_args.kwargs
    assert kwargs["spec_metadata"] is spec_metadata
    assert kwargs["resource_manager"] is resource_manager
    assert kwargs["lora_params"] is lora_params
    assert kwargs["input_ids"] is input_ids
    assert kwargs["orig_input_ids"] is input_ids


@pytest.mark.cpu_only
def test_forward_passes_on_the_callers_orig_input_ids_without_input_ids():
    # A caller that fuses the embeddings itself gives the prompt's token IDs as `orig_input_ids`.
    model = DummyMultimodalModel(make_embedding(), torch.tensor([99]))
    llm = model.llm = MagicMock()
    orig_input_ids = torch.tensor([1, 99, 2])

    model.forward(
        attn_metadata=SimpleNamespace(num_contexts=1, num_generations=0),
        position_ids=torch.arange(3),
        inputs_embeds=torch.zeros(3, model.embedding_dim),
        orig_input_ids=orig_input_ids,
    )

    kwargs = llm.forward.call_args.kwargs
    assert kwargs["input_ids"] is None
    assert kwargs["orig_input_ids"] is orig_input_ids


@pytest.mark.cpu_only
def test_cast_multimodal_encoder_dtype_keeps_meta_tensors_meta():
    module = torch.nn.Linear(4, 4, device="meta")

    MultimodalModelMixin._cast_multimodal_encoder_dtype(module, torch.float16)

    assert module.weight.device.type == "meta"
    assert module.weight.dtype == torch.float16
    assert module.bias.device.type == "meta"
    assert module.bias.dtype == torch.float16


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_prepare_multimodal_inputs_forwards_precomputed_indices(device):
    hidden = 8
    mm_token_id = 7
    emb = make_embedding(num_embeddings=40, hidden_size=hidden, device=device)
    model = DummyMultimodalModel(
        emb,
        torch.tensor([mm_token_id], dtype=torch.long, device=device),
    )

    input_ids = torch.tensor([0, mm_token_id, 1, mm_token_id, 2], dtype=torch.long, device=device)
    text_idx = torch.tensor([0, 2, 3, 4], dtype=torch.long, device=device)
    mm_idx = torch.tensor([1], dtype=torch.long, device=device)
    mm_emb = torch.randn(mm_idx.shape[0], hidden, device=device)

    out = model.prepare_multimodal_inputs(
        input_ids=input_ids,
        positions=None,
        multimodal_params=[make_cached_multimodal_param(mm_emb)],
        num_context_requests=1,
        text_token_indices=text_idx,
        mm_token_indices=mm_idx,
    )

    assert out.input_ids is None
    assert out.inputs_embeds is not None
    assert out.inputs_embeds.shape == (input_ids.numel(), hidden)
    torch.testing.assert_close(
        out.inputs_embeds[mm_idx],
        mm_emb.to(dtype=out.inputs_embeds.dtype, device=out.inputs_embeds.device),
    )
    torch.testing.assert_close(out.inputs_embeds[text_idx], emb(input_ids[text_idx]))


def _test_prepare_multimodal_inputs_accepts_tensor_encoder_output(device):
    hidden = 8
    mm_token_id = 7
    emb = make_embedding(num_embeddings=40, hidden_size=hidden, device=device)

    input_ids = torch.tensor([0, mm_token_id, 1], dtype=torch.long, device=device)
    text_idx = torch.tensor([0, 2], dtype=torch.long, device=device)
    mm_idx = torch.tensor([1], dtype=torch.long, device=device)
    mm_emb = torch.randn(mm_idx.shape[0], hidden, device=device)
    model = TensorEncoderMultimodalModel(
        emb,
        torch.tensor([mm_token_id], dtype=torch.long, device=device),
        mm_emb,
    )

    out = model.prepare_multimodal_inputs(
        input_ids=input_ids,
        positions=None,
        multimodal_params=[make_raw_multimodal_param()],
        num_context_requests=1,
        text_token_indices=text_idx,
        mm_token_indices=mm_idx,
    )

    assert out.input_ids is None
    assert out.inputs_embeds is not None
    torch.testing.assert_close(
        out.inputs_embeds[mm_idx],
        mm_emb.to(dtype=out.inputs_embeds.dtype, device=out.inputs_embeds.device),
    )
    torch.testing.assert_close(out.inputs_embeds[text_idx], emb(input_ids[text_idx]))


@pytest.mark.cpu_only
def test_prepare_multimodal_inputs_accepts_tensor_encoder_output_cpu():
    _test_prepare_multimodal_inputs_accepts_tensor_encoder_output("cpu")


def test_prepare_multimodal_inputs_accepts_tensor_encoder_output_cuda():
    _test_prepare_multimodal_inputs_accepts_tensor_encoder_output("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_declared_qwen_fields_reuse_host_costs_for_device_grids():
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLModelBase
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
    )

    class QwenModel(DummyMultimodalModel):
        get_multimodal_item_partitions = Qwen3VLModelBase.get_multimodal_item_partitions

    pixels = torch.arange(10, device="cuda").reshape(5, 2)
    grids = torch.tensor([[1, 1, 2], [1, 1, 3]], device="cuda")
    param = MultimodalParams(
        multimodal_data={
            "image": {"pixel_values": pixels, "image_grid_thw": grids},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 1), ("image", 0)], [3, 2], [3, 2]
            ),
        }
    )
    model = QwenModel(make_embedding(hidden_size=1), torch.tensor([0]))

    with patch.object(
        torch.Tensor, "tolist", side_effect=AssertionError("Device grids must not be read back")
    ):
        selected = model.build_multimodal_encoder_input(param, [1, 0])

    torch.testing.assert_close(
        selected.multimodal_data["image"]["pixel_values"], torch.cat([pixels[2:], pixels[:2]])
    )
    torch.testing.assert_close(selected.multimodal_data["image"]["image_grid_thw"], grids[[1, 0]])


def test_encoder_cache_first_request_writes_per_item_entries():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    param = make_keyed_multimodal_param(
        item_hashes=[[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]],
        embedding_lengths=[2, 1],
    )

    embeddings = model._get_or_encode_multimodal_embeddings([param])

    assert model.encode_calls == 1
    assert embeddings.shape == (3, 4)
    assert len(model._multimodal_encoder_cache) == 2


def test_encoder_cache_requires_model_opt_in():
    model = DummyMultimodalModel(make_embedding(hidden_size=4), torch.tensor([7]))
    model.model_config = ModelConfig(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096)
    )

    assert not model.encoder_cache_active


def test_explicit_cache_initialization_creates_cache_without_persistent_reuse():
    model = DummyMultimodalModel(make_embedding(hidden_size=4), torch.tensor([7]))
    model.model_config = ModelConfig(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096)
    )

    cache = model._initialize_multimodal_encoder_cache(1024)

    assert cache is not None
    assert cache.max_bytes == 1024
    assert model._multimodal_encoder_cache is cache


def test_explicit_cache_capacity_can_exceed_persistent_reuse_capacity():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
    )
    model.model_config = ModelConfig(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=1024)
    )

    cache = model._initialize_multimodal_encoder_cache(2048)

    assert cache is not None
    assert cache.max_bytes == 2048
    assert model._multimodal_encoder_cache is cache


def test_cache_reinitialization_requires_same_capacity():
    model = DummyMultimodalModel(make_embedding(hidden_size=4), torch.tensor([7]))
    model.model_config = ModelConfig(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096)
    )
    cache = model._initialize_multimodal_encoder_cache(1024)

    assert model._initialize_multimodal_encoder_cache(1024) is cache
    with pytest.raises(ValueError, match="cannot reinitialize"):
        model._initialize_multimodal_encoder_cache(2048)
    assert model._multimodal_encoder_cache is cache


def test_encoder_cache_creation_logs_embedding_row_capacity():
    with patch("tensorrt_llm._torch.models.modeling_multimodal_mixin.logger.info") as info:
        CountingEncoderMultimodalModel(
            make_embedding(hidden_size=4),
            torch.tensor([7]),
            encoder_cache_max_bytes=4096,
        )

    messages = [" ".join(map(str, call.args)) for call in info.call_args_list]
    assert any(
        "mm_encoder_cache: created with max_bytes=4096, max_embedding_rows=256, "
        "embedding_dim=4, embedding_dtype=torch.float32" in message
        for message in messages
    )


def test_encoder_cache_creation_logs_byte_capacity_without_embedding_metadata():
    model = NoEmbeddingMetadataMultimodalModel(make_embedding(), torch.tensor([7]))
    model.model_config = ModelConfig(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=4096)
    )

    with patch("tensorrt_llm._torch.models.modeling_multimodal_mixin.logger.info") as info:
        model._initialize_multimodal_encoder_cache(4096)

    messages = [" ".join(map(str, call.args)) for call in info.call_args_list]
    assert any(
        "mm_encoder_cache: created with max_bytes=4096, embedding row capacity unavailable "
        "because the model does not implement "
        "embedding_dim and embedding_dtype." in message
        for message in messages
    )


@pytest.mark.cpu_only
def test_encoder_cache_repeated_item_across_requests_skips_encoder():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    first = make_keyed_multimodal_param()
    second = make_keyed_multimodal_param()
    model._encoder_forward_context = MagicMock()

    first_embeddings = model._get_or_encode_multimodal_embeddings([first])
    second_embeddings = model._get_or_encode_multimodal_embeddings([second])

    assert model.encode_calls == 1
    model._encoder_forward_context.assert_called_once_with()
    model._encoder_forward_context.return_value.__enter__.assert_called_once_with()
    model._encoder_forward_context.return_value.__exit__.assert_called_once()
    torch.testing.assert_close(second_embeddings, first_embeddings)


def test_encoder_cache_full_hit_does_not_rewrite_entries():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    model._get_or_encode_multimodal_embeddings([make_keyed_multimodal_param()])
    cache = model._multimodal_encoder_cache
    assert cache is not None

    with patch.object(cache, "put", wraps=cache.put) as put:
        model._get_or_encode_multimodal_embeddings([make_keyed_multimodal_param()])

    assert model.encode_calls == 1
    put.assert_not_called()


def test_encoder_cache_repeated_chunk_does_not_rewrite_entries():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    param = make_keyed_multimodal_param()
    first_embeddings = model._get_or_encode_multimodal_embeddings([param])
    cache = model._multimodal_encoder_cache
    assert cache is not None
    assert model.encode_calls == 1

    with patch.object(cache, "put", wraps=cache.put) as put:
        second_embeddings = model._get_or_encode_multimodal_embeddings([param])

    # We should not have called the multimodal encoder forward a second time.
    assert model.encode_calls == 1
    torch.testing.assert_close(second_embeddings, first_embeddings)
    put.assert_not_called()
    assert cache.stats().replacements == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("peer_layout", ["tensor", "pieces", "raw"])
def test_chunk_embeddings_mix_with_full_request_embeddings(peer_layout):
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4), torch.tensor([7]), encoder_cache_max_bytes=4096
    )
    full_output = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    chunk = make_cached_multimodal_param(full_output[2:4])
    chunk.multimodal_data["multimodal_embedding_is_chunk"] = True
    chunk.multimodal_runtime = MultimodalRuntimeData(
        embed_mask_cumsum=torch.tensor([0, 1, 2, 2, 3, 4, 5]),
        past_seen_token_num=4,
        chunk_end_pos=6,
    )
    peer_output = full_output + 100
    peer = make_keyed_multimodal_param(
        embedding_lengths=[5],
        local_embedding=peer_output if peer_layout != "raw" else None,
    )
    if peer_layout == "pieces":
        peer.multimodal_data["multimodal_embedding"] = list(peer_output.split([2, 3]))
    peer.multimodal_runtime = MultimodalRuntimeData(
        embed_mask_cumsum=torch.arange(1, 6), past_seen_token_num=1, chunk_end_pos=3
    )

    input_ids = torch.tensor([7, 7, 0, 7, 7])
    with patch("torch.cat", wraps=torch.cat) as join:
        prepared = model.prepare_multimodal_inputs(
            input_ids=input_ids,
            positions=None,
            multimodal_params=[chunk, peer],
            num_context_requests=2,
            text_token_indices=torch.tensor([2]),
            mm_token_indices=torch.tensor([0, 1, 3, 4]),
        )

    expected_peer = torch.ones(2, 4) if peer_layout == "raw" else peer_output[1:3]
    torch.testing.assert_close(prepared.inputs_embeds[:2], full_output[2:4])
    torch.testing.assert_close(prepared.inputs_embeds[3:], expected_peer)
    torch.testing.assert_close(prepared.inputs_embeds[2:3], model.embedding(input_ids[2:3]))
    # Neither a legacy list of pieces nor the batch join may copy full future
    # chunks. The chunk payload's nonzero cached prefix is not applied twice.
    assert all(sum(tensor.shape[0] for tensor in call.args[0]) <= 4 for call in join.call_args_list)
    assert model.encode_calls == int(peer_layout == "raw")
    attached_peer = peer.multimodal_data["multimodal_embedding"]
    peer_rows = (
        sum(tensor.shape[0] for tensor in attached_peer)
        if isinstance(attached_peer, list)
        else attached_peer.shape[0]
    )
    assert peer_rows == 5  # Retained for subsequent chunks, not replaced by a slice.
    if peer_layout == "raw":
        assert model._multimodal_encoder_cache.current_bytes == 5 * 4 * 4


@pytest.mark.cpu_only
@pytest.mark.parametrize("text_only_chunk", [False, True])
def test_chunk_embeddings_preserve_qwen3_deepstack_layout(text_only_chunk):
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLModelBase

    # Exercise the real shared prepare flow and Qwen3 split/scatter hooks,
    # without constructing a vision encoder or loading model weights.
    model = Qwen3VLModelBase.__new__(Qwen3VLModelBase)
    torch.nn.Module.__init__(model)
    model.llm = SimpleNamespace(model=SimpleNamespace(embed_tokens=make_embedding(hidden_size=4)))
    model.mm_encoder = torch.nn.Identity()
    model._mm_token_ids = torch.tensor([7])
    model.use_deepstack = True
    model.deepstack_num_level = 2
    model.deepstack_input_embeds = torch.empty(2, 5, 4)
    full_output = torch.arange(60, dtype=torch.float32).reshape(5, 12)
    runtime = MultimodalRuntimeData(
        embed_mask_cumsum=torch.tensor([1, 2, 3, 3, 4, 5]),
        past_seen_token_num=3 if text_only_chunk else 1,
        chunk_end_pos=4 if text_only_chunk else 3,
    )
    start = runtime.num_cached_mm_tokens
    end = start + runtime.num_mm_tokens_in_chunk
    chunk = make_cached_multimodal_param(full_output[start:end])
    chunk.multimodal_data["multimodal_embedding_is_chunk"] = True
    peer = make_cached_multimodal_param(full_output + 100)
    chunk.multimodal_runtime = peer.multimodal_runtime = runtime
    input_ids = torch.tensor([0, 1] if text_only_chunk else [7, 0, 7, 7, 7])
    mm_indices = torch.tensor([] if text_only_chunk else [0, 2, 3, 4], dtype=torch.long)
    text_indices = torch.tensor([0, 1] if text_only_chunk else [1])

    prepared = model.prepare_multimodal_inputs(
        input_ids=input_ids,
        positions=None,
        multimodal_params=[chunk, peer],
        num_context_requests=2,
        text_token_indices=text_indices,
        mm_token_indices=mm_indices,
    )

    if text_only_chunk:
        assert prepared.input_ids is input_ids
        assert prepared.inputs_embeds is None
        assert not prepared.extra_embeds
    else:
        expected = torch.cat([full_output[start:end], (full_output + 100)[start:end]])
        primary, *extra = expected.split(4, dim=1)
        torch.testing.assert_close(prepared.inputs_embeds[mm_indices], primary)
        assert len(prepared.extra_embeds) == 2
        for actual, expected_level in zip(prepared.extra_embeds, extra, strict=True):
            torch.testing.assert_close(actual[mm_indices], expected_level)
            assert torch.count_nonzero(actual[text_indices]) == 0


def test_encoder_cache_mixed_attached_and_uncached_requests():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    local_embedding = torch.full((2, 4), 99.0)
    attached = make_keyed_multimodal_param(local_embedding=local_embedding)
    uncached = make_keyed_multimodal_param(
        item_hashes=[[9] * 8],
    )

    embeddings = model._get_or_encode_multimodal_embeddings([attached, uncached])

    assert model.encode_calls == 1
    # Since we set `local_embedding` to be `99.0` above, if we had actually called
    # `model.encode_multimodal_inputs` on it, we would have had `1.0` as the value instead for the
    # first request's embeddings.
    torch.testing.assert_close(embeddings[:2], local_embedding)
    # For the 2nd request, it should be equal to the `model.encode_calls` above.
    torch.testing.assert_close(embeddings[2:], torch.ones((2, 4)))
    cache = model._multimodal_encoder_cache
    assert cache is not None
    assert len(cache) == 1


def test_encoder_cache_partial_hit_encodes_miss_and_interleaves():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    first = make_keyed_multimodal_param()
    partial = make_keyed_multimodal_param(
        item_hashes=[
            [1, 2, 3, 4, 5, 6, 7, 8],
            [9, 9, 9, 9, 9, 9, 9, 9],
        ],
        embedding_lengths=[2, 2],
    )

    model._get_or_encode_multimodal_embeddings([first])
    with patch("tensorrt_llm._torch.models.modeling_multimodal_mixin.logger.debug") as debug:
        embeddings = model._get_or_encode_multimodal_embeddings([partial])

    # Encoder ran twice: once for the initial miss item, once for the residual containing
    # only the second request's novel item. Assembled tensor puts the cached hit before
    # the freshly encoded miss in item-index order.
    assert model.encode_calls == 2
    torch.testing.assert_close(embeddings[:2], torch.full((2, 4), 1.0))
    torch.testing.assert_close(embeddings[2:], torch.full((2, 4), 2.0))
    assert len(model._multimodal_encoder_cache) == 2
    messages = [" ".join(map(str, call.args)) for call in debug.call_args_list]
    assert any(
        "mm_encoder_cache: partial-hit encode total_items=2 hit_items=1 encoded_items=1" in msg
        for msg in messages
    )


def test_encoder_cache_partial_hit_batches_encoder_across_partial_params():
    # Two partial-hit params in the same batch must share a single encoder call so
    # launch overhead scales with iterations, not with partial-hit count.
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    shared = [1, 1, 1, 1, 1, 1, 1, 1]
    seed = make_keyed_multimodal_param(item_hashes=[shared, [2] * 8], embedding_lengths=[2, 2])
    partial_a = make_keyed_multimodal_param(item_hashes=[shared, [3] * 8], embedding_lengths=[2, 2])
    partial_b = make_keyed_multimodal_param(
        item_hashes=[[2] * 8, [4] * 8], embedding_lengths=[2, 2]
    )

    model._get_or_encode_multimodal_embeddings([seed])
    encode_calls_before = model.encode_calls
    model._get_or_encode_multimodal_embeddings([partial_a, partial_b])

    # Single batched encoder call for both partial residuals.
    assert model.encode_calls == encode_calls_before + 1
    # Both new miss items (`[3]*8` and `[4]*8`) written to cache alongside the two
    # already-cached seed items.
    assert len(model._multimodal_encoder_cache) == 4


@pytest.mark.cpu_only
def test_encoder_dp_partial_cache_keeps_gathered_miss_views():
    model = DataParallelEncoderMultimodalModel(rank=0)
    cache = model._initialize_multimodal_encoder_cache(4096)
    assert cache is not None
    param = make_keyed_multimodal_param(
        item_hashes=[[1] * 8, [2] * 8, [3] * 8],
        embedding_lengths=[2, 2, 2],
    )
    keys = model._encoder_cache_keys(param)
    assert keys is not None
    assert cache.put(keys[1], torch.full((2, 2), 100.0))
    # Both misses stay atomic for placement because costs are unavailable.
    gathered = torch.tensor([0.0, 0.0, 24.0, 24.0]).unsqueeze(1).repeat(1, 2)
    with (
        patch.object(model, "_allgather_encoder_dp_output", return_value=gathered),
        patch.object(
            mixin_module,
            "_assemble_multimodal_encoder_embeddings",
            wraps=_assemble_multimodal_encoder_embeddings,
        ) as assemble,
        patch("torch.cat", wraps=torch.cat) as concatenate,
    ):
        embeddings = model._get_or_encode_multimodal_embeddings([param])

    torch.testing.assert_close(
        embeddings,
        torch.tensor([0.0, 0.0, 100.0, 100.0, 24.0, 24.0]).unsqueeze(1).repeat(1, 2),
    )
    assemble.assert_called_once()
    pieces = assemble.call_args.args[0]
    first, hit, last = (pieces[i] for i in range(3))
    gathered_ptr = gathered.untyped_storage().data_ptr()
    assert first.untyped_storage().data_ptr() == last.untyped_storage().data_ptr() == gathered_ptr
    assert last.storage_offset() - first.storage_offset() == 4
    assert embeddings.untyped_storage().data_ptr() != gathered_ptr
    assert embeddings.untyped_storage().nbytes() == 6 * 2 * embeddings.element_size()
    # The other cat is this model's local encode. There is no DP reorder copy.
    assert concatenate.call_count == 2
    for key, view in zip(keys, [first, hit, last], strict=True):
        cached = cache.get(key)
        assert cached is not None
        assert cached.untyped_storage().data_ptr() != gathered_ptr
        assert cached.untyped_storage().nbytes() == 2 * 2 * view.element_size()


def test_encoder_cache_logs_rejected_oversized_write():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=16,
    )
    param = make_keyed_multimodal_param(embedding_lengths=[2])

    with patch("tensorrt_llm._torch.models.modeling_multimodal_mixin.logger.debug") as debug:
        model._get_or_encode_multimodal_embeddings([param])

    cache = model._multimodal_encoder_cache
    assert cache is not None
    assert len(cache) == 0
    assert cache.stats().rejected_insertions == 1
    messages = [" ".join(map(str, call.args)) for call in debug.call_args_list]
    assert any("mm_encoder_cache: wrote 0 item entries, rejected=1" in msg for msg in messages)


def test_encoder_cache_mm_processor_kwargs_do_not_collide():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    first = make_keyed_multimodal_param(kwargs_hash="kwargs-a")
    second = make_keyed_multimodal_param(kwargs_hash="kwargs-b")

    first_embeddings = model._get_or_encode_multimodal_embeddings([first])
    second_embeddings = model._get_or_encode_multimodal_embeddings([second])

    assert model.encode_calls == 2
    assert not torch.equal(first_embeddings, second_embeddings)


def test_disabled_encoder_cache_preserves_current_behavior():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=0,
    )

    model._get_or_encode_multimodal_embeddings([make_keyed_multimodal_param()])
    model._get_or_encode_multimodal_embeddings([make_keyed_multimodal_param()])

    assert model.encode_calls == 2
    assert model._multimodal_encoder_cache is None


@pytest.mark.parametrize(
    "param",
    [
        MultimodalParams(
            multimodal_data={
                "image": {"pixel_values": torch.empty(1)},
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("image", 0)], output_embedding_lengths=[2]
                ),
                "mm_processor_kwargs_hash": "kwargs-a",
            },
            multimodal_runtime=make_runtime(2),
        ),
        make_keyed_multimodal_param(kwargs_hash=None),
    ],
    ids=["missing_hashes", "unserializable_kwargs"],
)
def test_unkeyable_requests_skip_persistent_encoder_cache(param):
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )

    model._get_or_encode_multimodal_embeddings([param])

    assert model.encode_calls == 1
    assert len(model._multimodal_encoder_cache) == 0


def test_request_local_multimodal_embedding_wins_over_encoder_cache():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    model._get_or_encode_multimodal_embeddings([make_keyed_multimodal_param()])
    local_embedding = torch.full((2, 4), 99.0)
    chunk_param = make_keyed_multimodal_param(local_embedding=local_embedding)
    cache = model._multimodal_encoder_cache
    assert cache is not None

    with patch.object(cache, "put", wraps=cache.put) as put:
        embeddings = model._get_or_encode_multimodal_embeddings([chunk_param])

    assert model.encode_calls == 1
    torch.testing.assert_close(embeddings, local_embedding)
    put.assert_not_called()
    assert cache.stats().replacements == 0


def test_partition_encoder_cache_dispatches_by_hit_outcome():
    model = CountingEncoderMultimodalModel(
        make_embedding(hidden_size=4),
        torch.tensor([7]),
        encoder_cache_max_bytes=4096,
    )
    seeded = make_keyed_multimodal_param(item_hashes=[[1] * 8, [2] * 8], embedding_lengths=[2, 2])
    model._get_or_encode_multimodal_embeddings([seeded])
    cache = model._multimodal_encoder_cache

    full_hit = make_keyed_multimodal_param(item_hashes=[[1] * 8, [2] * 8], embedding_lengths=[2, 2])
    part = model.partition_encoder_cache(full_hit, cache)
    assert part.is_full_hit and not part.is_full_miss and part.miss_indices == []

    full_miss = make_keyed_multimodal_param(
        item_hashes=[[8] * 8, [9] * 8], embedding_lengths=[2, 2]
    )
    part = model.partition_encoder_cache(full_miss, cache)
    assert part.is_full_miss and not part.is_full_hit and part.hits == {}

    partial = make_keyed_multimodal_param(item_hashes=[[1] * 8, [3] * 8], embedding_lengths=[2, 2])
    part = model.partition_encoder_cache(partial, cache)
    assert not part.is_full_hit and not part.is_full_miss
    assert list(part.hits) == [0] and part.miss_indices == [1]


def test_assemble_full_embedding_preserves_item_order():
    per_item = {
        0: torch.tensor([[0.0]]),
        1: torch.tensor([[1.0], [1.5]]),
        2: torch.tensor([[2.0]]),
    }
    torch.testing.assert_close(
        _assemble_multimodal_encoder_embeddings(per_item, 3),
        torch.tensor([[0.0], [1.0], [1.5], [2.0]]),
    )
    # Even a single item is copied into request-owned storage. The sources here
    # are cache entries, which `TensorLRUCache.get` returns as aliases of
    # cache-owned tensors; handing one straight to a request would leave the two
    # sharing storage and the cache's byte accounting short by an entry it can
    # no longer actually free. A detached view would be a new tensor over the
    # same storage, so compare storage rather than tensor identity.
    single = per_item[1]
    assembled = _assemble_multimodal_encoder_embeddings({0: single}, 1)
    assert assembled.untyped_storage().data_ptr() != single.untyped_storage().data_ptr()
    torch.testing.assert_close(assembled, single)


def test_assemble_full_embedding_rejects_incompatible_items():
    with pytest.raises(ValueError, match="matching output shape, dtype, and device"):
        _assemble_multimodal_encoder_embeddings({0: torch.ones(1, 2), 1: torch.ones(1, 3)}, 2)


def test_build_multimodal_encoder_input_slices_packed_grid_thw():
    # Qwen3-VL-style layout: `pixel_values` is a single packed tensor sized by the
    # cumulative patch counts declared in `image_grid_thw`. `second_per_grid_ts`
    # stands in for any per-item sibling field that must stay in sync with the
    # sliced items; `per_request_scalar` stands in for non-per-item siblings that
    # must pass through unchanged.
    grids = torch.tensor([[1, 1, 2], [1, 1, 3], [1, 1, 1]])  # 2 + 3 + 1 patches
    pixels = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    per_item_meta = torch.tensor([0.1, 0.2, 0.3])
    param = MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=[[i] * 8 for i in range(3)],
            multimodal_positions=[0, 0, 0],
            multimodal_lengths=[2, 3, 1],
        ),
        multimodal_data={
            "image": {
                "pixel_values": pixels,
                "image_grid_thw": grids,
                "second_per_grid_ts": per_item_meta,
                "per_item_list": ["a", "b", "c"],
                "per_request_scalar": torch.tensor(42.0),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0), ("image", 1), ("image", 2)], output_embedding_lengths=[2, 3, 1]
            ),
            "mm_processor_kwargs_hash": "kw",
        },
    )
    model = DummyMultimodalModel(make_embedding(hidden_size=1), torch.tensor([0]))

    residual = model.build_multimodal_encoder_input(param, [2, 0])

    # Item 2 spans rows [5], item 0 spans rows [0, 1]; residual concatenates them in
    # the requested item order and slices every parallel sibling the same way.
    residual_image = residual.multimodal_data["image"]
    torch.testing.assert_close(
        residual_image["pixel_values"], torch.cat([pixels[5:6], pixels[0:2]], dim=0)
    )
    torch.testing.assert_close(residual_image["image_grid_thw"], grids[[2, 0]])
    torch.testing.assert_close(residual_image["second_per_grid_ts"], per_item_meta[[2, 0]])
    assert residual_image["per_item_list"] == ["c", "a"]
    torch.testing.assert_close(residual_image["per_request_scalar"], torch.tensor(42.0))


def test_build_multimodal_encoder_input_stacked_crops_padding_to_miss_max_size():
    # `pixel_values` is padded to request-wide 5x5 but item 0's true size is (3, 4)
    # and item 1's is (5, 5). Slicing to just item 0 must crop `pixel_values` down to
    # (3, 4) so Mistral 3's `batch_pixel_values` (which re-pads to
    # `max(image_sizes)`) doesn't apply a negative pad amount.
    pixels = torch.arange(2 * 3 * 5 * 5, dtype=torch.float32).reshape(2, 3, 5, 5)
    param = MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=[[i] * 8 for i in range(2)],
            multimodal_positions=[0, 0],
            multimodal_lengths=[1, 1],
        ),
        multimodal_data={
            "image": {
                "pixel_values": pixels,
                "image_sizes": [[3, 4], [5, 5]],
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0), ("image", 1)], output_embedding_lengths=[1, 1]
            ),
            "mm_processor_kwargs_hash": "kw",
        },
    )
    model = DummyMultimodalModel(make_embedding(hidden_size=1), torch.tensor([0]))

    residual = model.build_multimodal_encoder_input(param, [0])

    residual_image = residual.multimodal_data["image"]
    assert residual_image["image_sizes"] == [[3, 4]]
    assert residual_image["pixel_values"].shape == (1, 3, 3, 4)
    # Cropped tensor preserves item 0's top-left (H=0..3, W=0..4) window.
    torch.testing.assert_close(residual_image["pixel_values"], pixels[0:1, :, :3, :4])


def test_build_multimodal_encoder_input_slices_audio_input_features():
    # Whisper / Gemma4-audio layout: `input_features [B, mel, T]` stacked on
    # dim 0, with an optional per-item mask that sibling-slices automatically.
    # Two clips: item 0 and item 1 -- slice to [1, 0] to also confirm item order
    # is preserved.
    features = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    param = MultimodalParams(
        multimodal_input=MultimodalInput(
            multimodal_hashes=[[i] * 8 for i in range(2)],
            multimodal_positions=[0, 0],
            multimodal_lengths=[1, 1],
        ),
        multimodal_data={
            "audio": {
                "input_features": features,
                "input_features_mask": mask,
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("audio", 0), ("audio", 1)], output_embedding_lengths=[1, 1]
            ),
            "mm_processor_kwargs_hash": "kw",
        },
    )
    model = DummyMultimodalModel(make_embedding(hidden_size=1), torch.tensor([0]))

    residual = model.build_multimodal_encoder_input(param, [1, 0])

    residual_audio = residual.multimodal_data["audio"]
    torch.testing.assert_close(residual_audio["input_features"], features[[1, 0]])
    # Per-item mask is caught by the generic sibling-slice pass.
    torch.testing.assert_close(residual_audio["input_features_mask"], mask[[1, 0]])


@pytest.mark.parametrize(
    "mm_data, expected_match",
    [
        # `_encoder_cache_modality` returns None -> single-modality guard fires.
        ({}, "cannot infer the modality"),
        # Modality present but layout is neither pattern A (image_sizes) nor pattern B
        # (grid_thw); default has nothing to dispatch on.
        ({"image": {"pixel_values": torch.zeros(2)}}, "cannot slice image layout"),
        ({"image": {"pixel_values": torch.zeros(2, 6)}}, "cannot slice image layout"),
        # Audio modality but no `input_features`; default falls through.
        ({"audio": {"nonsense": torch.zeros(2)}}, "cannot slice audio layout"),
    ],
    ids=[
        "no_modality",
        "unhandled_image_layout",
        "unknown_image_item_count",
        "unhandled_audio_layout",
    ],
)
def test_build_multimodal_encoder_input_unhandled_layout_raises(mm_data, expected_match):
    param = MultimodalParams(multimodal_data=mm_data)
    model = DummyMultimodalModel(make_embedding(hidden_size=1), torch.tensor([0]))
    with pytest.raises(NotImplementedError, match=expected_match):
        model.build_multimodal_encoder_input(param, [0])
