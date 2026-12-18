# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict, UserDict, defaultdict
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor, InputProcessor
from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class Processor(InputProcessor):
    uses_mrope = True

    config = SimpleNamespace(max_position_embeddings=16)

    def __init__(self) -> None:
        pass

    def check_mrope_positions(self, *args):
        from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2VLInputProcessorBase

        return Qwen2VLInputProcessorBase.check_mrope_positions(self, *args)

    def get_mm_token_ids(self):
        return torch.tensor([91, 92])

    def __call__(self, *args, **kwargs):
        raise AssertionError("input processor must not run")


class PlainRopeProcessor(Processor):
    uses_mrope = False


class MediaProcessor(PlainRopeProcessor):
    """Processes a request's own media, which gets no cache identity."""

    def __call__(self, *args, **kwargs):
        return [1, 91, 2], {"multimodal_data": {"image": {"pixel_values": torch.zeros(1)}}}


class NoItemsProcessor(PlainRopeProcessor):
    """Returns multimodal data without items for a text prompt, as EXAONE 4.5 does."""

    def get_vocab_size(self):
        return 100

    def get_mm_special_token_ids(self):
        return None

    def __call__(self, *args, **kwargs):
        return [1, 2, 3], {"multimodal_data": {}}


class VocabProcessor(Processor):
    """Reports no media token IDs; media tokens are at or above the vocabulary size."""

    def get_mm_token_ids(self):
        return None

    def get_vocab_size(self):
        return 100


class Submitted(Exception):
    pass


class Executor:
    """Records each request that reaches executor submission, then stops it."""

    def __init__(self):
        self.requests = []

    def is_shutdown(self):
        return False

    def shutdown(self):
        pass

    def generate_async(self, prompt_token_ids, **kwargs):
        self.requests.append({"prompt_token_ids": prompt_token_ids, **kwargs})
        raise Submitted


@pytest.fixture
def llm():
    llm = BaseLLM.__new__(BaseLLM)
    llm.input_processor = Processor()
    llm.args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(enable_block_reuse=True), disable_mm_encoder=False
    )
    llm._is_encoder_decoder_model = lambda: False
    llm._encode_only = False
    llm._executor = Executor()
    llm._prepare_sampling_params = lambda sampling_params=None: sampling_params or SamplingParams()
    llm._check_arguments = lambda *args, **kwargs: None
    return llm


def submit(llm, inputs, disagg, max_tokens=4):
    """Run generate_async up to the executor and return the multimodal params it got."""
    vars(llm.args).setdefault("mm_encoder_only", False)
    vars(llm.args).setdefault("return_perf_metrics", False)
    with pytest.raises(Submitted):
        llm.generate_async(
            inputs, SamplingParams(max_tokens=max_tokens), disaggregated_params=disagg
        )
    return llm._executor.requests[-1]["multimodal_params"]


def params(prompt_len=3):
    return DisaggregatedParams(
        request_type="generation_only",
        mrope_position_ids_handle=SharedTensorContainer.from_tensor_bytes(
            torch.arange(prompt_len).expand(3, 1, prompt_len)
        ).dump_to_dict(),
        mrope_position_deltas_handle=SharedTensorContainer.from_tensor_bytes(
            torch.tensor([[0]], dtype=torch.int32)
        ).dump_to_dict(),
    )


def table_params(positions, delta):
    """Generation-only parameters with byte handles for a 4-token prompt."""
    return DisaggregatedParams(
        request_type="generation_only",
        mrope_position_ids_handle=SharedTensorContainer.from_tensor_bytes(
            torch.tensor(positions).expand(3, 1, 4)
        ).dump_to_dict(),
        mrope_position_deltas_handle=SharedTensorContainer.from_tensor_bytes(
            torch.tensor([[delta]], dtype=torch.int32)
        ).dump_to_dict(),
    )


def worker_max_tokens(llm, prompt, table, mapping=None, kv_cache_manager=None):
    """Enqueue the last submitted request on a worker with ``table`` rotary entries."""
    from unittest.mock import Mock

    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.executor.request import GenerationRequest

    submitted = llm._executor.requests[-1]
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.max_seq_len = llm.args.max_seq_len
    if mapping is not None:
        worker.mapping = mapping
    # The engine sizes its table from the text config, which model_kwargs can
    # resize. The outer value stays the checkpoint's and must not be read.
    config = SimpleNamespace(
        max_position_embeddings=Processor.config.max_position_embeddings,
        text_config=SimpleNamespace(max_position_embeddings=table),
    )
    model = SimpleNamespace(model_config=SimpleNamespace(pretrained_config=config))
    worker.engine = SimpleNamespace(
        is_generation_model=True,
        kv_cache_transceiver=object(),
        kv_cache_manager=kv_cache_manager,
        model_engine=SimpleNamespace(model=model, original_max_total_draft_tokens=0),
        enqueue_request=Mock(return_value=1),
    )
    worker._enqueue_request(
        GenerationRequest(
            prompt,
            sampling_params=submitted["sampling_params"],
            disaggregated_params=submitted["disaggregated_params"],
            multimodal_params=submitted["multimodal_params"],
        ).set_id(1)
    )
    return worker.engine.enqueue_request.call_args.args[0].max_tokens


@pytest.mark.parametrize("missing", ["mrope_position_ids_handle", "mrope_position_deltas_handle"])
def test_missing_mrope_fails_loudly(llm, missing):
    # With plain RoPE too: a request that sends one handle must send both.
    disagg = params()
    setattr(disagg, missing, None)
    with pytest.raises(ValueError, match=missing):
        llm._preprocess(
            {"prompt_token_ids": [1, 91, 2], "multi_modal_data": None},
            SamplingParams(max_tokens=4),
            disagg,
        )


def test_cuda_ipc_mrope_is_rejected(llm):
    disagg = params()
    disagg.mrope_position_ids_handle = {"method_key": 1}
    with pytest.raises(ValueError, match="mrope_position_ids_handle.*method_key"):
        submit(llm, {"prompt_token_ids": [1, 91, 2]}, disagg)


def test_incomplete_byte_mrope_is_rejected(llm):
    disagg = params()
    del disagg.mrope_position_deltas_handle["data"]
    with pytest.raises(ValueError, match="mrope_position_deltas_handle.*data"):
        llm._preprocess({"prompt_token_ids": [1, 91, 2]}, SamplingParams(max_tokens=4), disagg)


@pytest.mark.parametrize(
    "prompt, name, mutate, error",
    [
        ([1, 91, 2], "mrope_position_ids_handle", {"tensor_size": [3, 1, 4]}, "shape"),
        ([1, 91, 2], "mrope_position_deltas_handle", {"tensor_size": [2]}, "shape"),
        ([1, 91, 2], "mrope_position_ids_handle", {"dtype": "torch.float32"}, "integers"),
        ([1, 91, 2], "mrope_position_ids_handle", {"dtype": "torch.int32"}, "of 36 bytes"),
        ([1, 91, 2], "mrope_position_ids_handle", lambda data: data + "AAAA", "of 72 bytes"),
        ([1, 91, 2], "mrope_position_ids_handle", lambda data: "*" + data[1:], "of 72 bytes"),
        ([1, 2, 3], "mrope_position_ids_handle", lambda data: data + "AAAA", "of 72 bytes"),
    ],
    ids=["ids-shape", "delta-shape", "float", "dtype-size", "too-long", "not-base64", "text-only"],
)
def test_malformed_byte_mrope_is_rejected_before_decoding(llm, prompt, name, mutate, error):
    disagg = params()
    handle = getattr(disagg, name)
    if callable(mutate):
        handle["data"] = mutate(handle["data"])
    else:
        handle.update(mutate)
    with pytest.raises(ValueError, match=f"{name}.*{error}"):
        llm._preprocess({"prompt_token_ids": prompt}, SamplingParams(max_tokens=4), disagg)


def test_media_tokens_above_vocab_are_detected(llm):
    llm.input_processor = VocabProcessor()
    disagg = DisaggregatedParams(request_type="generation_only")
    with pytest.raises(ValueError, match="requires portable mRoPE"):
        submit(llm, {"prompt_token_ids": torch.tensor([1, 101, 2])}, disagg)
    assert submit(llm, {"prompt_token_ids": [1, 2, 99]}, disagg) is None


class NoFlagProcessor:
    """A processor that does not say whether it uses mRoPE, like a text model's."""

    def get_mm_token_ids(self):
        return torch.tensor([91, 92])


@pytest.mark.parametrize(
    "processor, required",
    [(Processor, True), (PlainRopeProcessor, False), (NoFlagProcessor, False)],
    ids=["mrope", "plain-rope", "no-flag"],
)
def test_input_processor_decides_if_mrope_is_required(llm, processor, required):
    llm.input_processor = processor()
    # The config is not read: only the processor flag counts.
    llm.input_processor.config = SimpleNamespace(rope_scaling={"mrope_section": [1, 1, 1]})
    llm.args = SimpleNamespace(kv_cache_config=SimpleNamespace(enable_block_reuse=False))
    request = (
        {"prompt_token_ids": [1, 91, 2]},
        DisaggregatedParams(request_type="generation_only"),
    )
    if required:
        with pytest.raises(ValueError, match="requires portable mRoPE"):
            submit(llm, *request)
    else:
        assert submit(llm, *request) is None


def test_every_mrope_model_has_a_processor_that_says_so():
    """A model reads mRoPE state exactly when its input processor sets uses_mrope."""
    from importlib import import_module

    from tensorrt_llm._torch.models._arch_index import (
        MULTIMODAL_MODEL_TYPE_TO_MODULE,
        is_builtin_zoo_module,
    )
    from tensorrt_llm.inputs.registry import INPUT_PROCESSOR_REGISTRY

    for module in sorted(set(MULTIMODAL_MODEL_TYPE_TO_MODULE.values())):
        import_module(f"tensorrt_llm._torch.models.{module}")
    reads, declares = set(), set()
    for model, processor in INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type.items():
        if not is_builtin_zoo_module(model.__module__):
            continue
        # The engine moves these paths to the GPU; mRoPE models list the position IDs.
        paths = getattr(model, "multimodal_data_device_paths", None)
        if isinstance(paths, property):
            paths = paths.fget(None)
        if "mrope_config.mrope_position_ids" in (paths or ()):
            reads.add(model.__name__)
        if getattr(processor, "uses_mrope", False):
            declares.add(model.__name__)
            # So the frontend can check the handed-over positions.
            assert callable(getattr(processor, "check_mrope_positions", None)), processor
    assert declares == reads
    assert {"Qwen2VLModel", "Qwen2_5_VLModel", "Qwen3VLModel", "Qwen3_5VLModel"} <= declares
    # EXAONE 4.5 reuses the Qwen2-VL processor but has plain RoPE.
    assert "Exaone4_5_ForConditionalGeneration" not in declares


def test_text_only_does_not_require_mrope(llm):
    # A context worker processed a literal media placeholder as ordinary text.
    from unittest.mock import Mock

    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2VLInputProcessorBase

    llm.input_processor = Mock(spec=Qwen2VLInputProcessorBase, uses_mrope=True)
    llm.input_processor.get_mm_token_ids.side_effect = AssertionError("scan of known text")
    llm._configure_bart_decoder_prefix = lambda params: None
    ctx = DisaggregatedParams(request_type="context_only")
    ctx_input = PreprocessedInputs(prompt_token_ids=[1, 91, 2])
    assert submit(llm, ctx_input, ctx) is None
    ctx_reply = llm._executor.requests[-1]["disaggregated_params"]
    assert ctx.multimodal_positions is None
    assert ctx_reply.multimodal_positions == ctx_reply.multimodal_lengths == []
    assert submit(llm, ctx_input, replace(ctx_reply, request_type="generation_only")) is None


def test_generation_first_decides_from_carried_media(llm):
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.inputs.multimodal import MultimodalParams

    # No context state is relayed under generation_first, so text with a
    # literal placeholder arrives as token IDs without spans.
    gen_first = DisaggregatedParams(
        request_type="generation_only", schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )
    assert submit(llm, [1, 91, 2], gen_first) is None
    # Relayed context_first IDs without spans may hold an older worker's media.
    with pytest.raises(ValueError, match="portable mRoPE"):
        submit(llm, [1, 91, 2], DisaggregatedParams(request_type="generation_only"))
    # Media this worker processed without an identity names this worker.
    llm.input_processor = PlainRopeProcessor()
    data = {"image": {"pixel_values": torch.zeros(1)}}
    media = PreprocessedInputs([1, 91, 2], MultimodalParams(multimodal_data=data))
    with pytest.raises(ValueError, match="which this worker could not compute"):
        submit(llm, media, gen_first)
    # Prepared decode inputs carry only the mRoPE state of their media.
    state = {
        "mrope_position_ids": torch.arange(3).expand(3, 1, 3),
        "mrope_position_deltas": torch.tensor([[0]], dtype=torch.int32),
    }
    prepared = MultimodalParams(multimodal_data={"mrope_config": state})
    with pytest.raises(ValueError, match="KV reuse requires cache identity"):
        submit(llm, PreprocessedInputs([1, 91, 2], prepared), gen_first)


def test_text_request_with_empty_media_needs_no_cache_identity(llm):
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

    llm.input_processor = NoItemsProcessor()
    llm.args.multimodal_config = None
    request = {"prompt": "text", "multi_modal_data": {}, "multi_modal_embeddings": None}
    for style in DisaggScheduleStyle:
        disagg = DisaggregatedParams(request_type="generation_only", schedule_style=style)
        assert submit(llm, request, disagg) is None
        assert llm._executor.requests[-1]["cache_salt"] is None


def test_normalize_media_before_dispatch(llm, monkeypatch) -> None:
    from tensorrt_llm.inputs.multimodal import MultimodalParams

    class AttachedProcessor(NoItemsProcessor):
        def attach_multimodal_embeddings(self, inputs, items, sampling_params):
            assert "multi_modal_data" not in inputs
            assert list(items) == ["image"] and isinstance(items["image"], list)
            return [1, 91, 2], {"multimodal_data": {"multimodal_embedding": items["image"]}}

    monkeypatch.setattr(MultimodalParams, "to_handle", lambda self, element: None)
    llm.input_processor = AttachedProcessor()
    llm.args.multimodal_config = None
    image = torch.ones(1, 4)
    data = UserDict(image=[], audio=None)
    embeddings = {"image": (image,), "video": None}
    request = {"prompt": "text", "multi_modal_data": data, "multi_modal_embeddings": embeddings}
    for inputs in (request, llm.preprocess(request)):
        mm = submit(llm, inputs, None)
        assert mm.multimodal_data["multimodal_embedding"][0] is image
        assert llm._executor.requests[-1]["prompt_token_ids"] == [1, 91, 2]
    assert data == {"image": [], "audio": None}
    assert embeddings == {"image": (image,), "video": None}
    with pytest.raises(ValueError, match="at the same time"):
        llm.preprocess({**request, "multi_modal_data": {"image": [image]}})
    for field in ("multi_modal_data", "multi_modal_embeddings"):
        with pytest.raises(ValueError, match=field):
            llm.preprocess({"prompt": "text", field: [image]})
    gen = DisaggregatedParams(request_type="generation_only")
    with pytest.raises(ValueError, match="flat sequence"):
        submit(llm, {"prompt_token_ids": [[1, 2]], "multi_modal_data": {}}, gen)


@pytest.mark.parametrize(
    "data",
    [None, {}, {"mrope_config": {}}, {"video": []}],
    ids=["none", "empty", "mrope", "empty-video"],
)
def test_placeholder_in_a_text_request_is_text(llm, monkeypatch, data):
    from tensorrt_llm.inputs.multimodal import MultimodalParams

    state = {"mrope_position_ids": torch.zeros(3, 1, 3), "mrope_position_deltas": torch.zeros(1, 1)}

    class LiteralProcessor(NoItemsProcessor):
        def __call__(self, inputs, sampling_params):
            if (inputs.get("multi_modal_data") or {}).get("image"):
                image = {"pixel_values": torch.zeros(1)}
                return [1, 91, 2], {
                    "multimodal_data": {"image": image, "mrope_config": dict(state)}
                }
            # Token 91 is a media placeholder typed as text. For a request
            # without media a processor returns no data, empty data, or
            # mRoPE state without vision spans.
            if data is None:
                return [1, 91, 2], None
            result = dict(data)
            if "mrope_config" in result:
                result["mrope_config"] = dict(state)
            return [1, 91, 2], {"multimodal_data": result}

    # A context worker marks text only for a multimodal input processor.
    BaseMultimodalInputProcessor.register(LiteralProcessor)
    monkeypatch.setattr(MultimodalParams, "to_handle", lambda self, element: None)
    llm.input_processor = LiteralProcessor()
    llm.args.multimodal_config = None
    llm._configure_bart_decoder_prefix = lambda params: None
    gen = DisaggregatedParams(request_type="generation_only")

    def relayed(request):
        """The context worker's reply, with the mRoPE handles it exports for mRoPE state."""
        sent = submit(llm, request, DisaggregatedParams(request_type="context_only"))
        handles = params() if sent is not None and "mrope_config" in sent.multimodal_data else gen
        return replace(
            llm._executor.requests[-1]["disaggregated_params"],
            request_type="generation_only",
            mrope_position_ids_handle=handles.mrope_position_ids_handle,
            mrope_position_deltas_handle=handles.mrope_position_deltas_handle,
        )

    # Only the request says that it brings no media. That holds when it is
    # submitted directly, prepared first, or relayed by the context worker.
    for media in (
        {},
        {"multi_modal_data": None},
        {"prompt_token_ids": None, "multi_modal_data": {}},
        {"multi_modal_data": {}},
        {"multi_modal_data": {"image": None, "video": []}},
        {"multi_modal_embeddings": {"video": (), "image": torch.empty(0, 4)}},
    ):
        request = {"prompt": "text", **media}
        reply = relayed(request)
        assert reply.multimodal_positions == []
        for inputs, disagg in (
            (request, gen),
            (llm.preprocess(request, None, gen), gen),
            ([1, 91, 2], reply),
        ):
            submit(llm, inputs, disagg)
            assert llm._executor.requests[-1]["cache_salt"] is None
    if data and "mrope_config" in data:
        # Padding gives a text prompt a position delta: with the last token
        # padded, the positions end at 1 and the delta is -1.
        ids = SharedTensorContainer.from_tensor_bytes(torch.tensor([0, 1, 1]).expand(3, 1, 3))
        delta = SharedTensorContainer.from_tensor_bytes(torch.tensor([[-1]], dtype=torch.int32))
        padded = replace(
            reply,
            mrope_position_ids_handle=ids.dump_to_dict(),
            mrope_position_deltas_handle=delta.dump_to_dict(),
        )
        # Inputs prepared from the relay hold the state it restored; the
        # reply's empty span list still says that the prompt is text.
        for inputs in ([1, 91, 2], llm.preprocess([1, 91, 2], None, padded)):
            submit(llm, inputs, padded)
            assert llm._executor.requests[-1]["cache_salt"] is None
    # A request with media still needs an identity in each form.
    request = {"prompt": "text", "multi_modal_data": {"image": [torch.zeros(1)]}}
    reply = relayed(request)
    assert reply.multimodal_positions is None
    for send in (
        lambda: submit(llm, request, gen),
        lambda: llm.preprocess(request, None, gen),
        lambda: submit(llm, [1, 91, 2], reply),
    ):
        with pytest.raises(ValueError, match="KV reuse requires cache identity"):
            send()


class TokenIds(list):
    """A list subclass accepted by TokensPrompt."""


@pytest.mark.parametrize("style", ["context_first", "generation_first"])
@pytest.mark.parametrize(
    "id_list, media_dict", [(list, dict), (list, OrderedDict), (TokenIds, dict)]
)
def test_token_ids_without_media_items_are_bare_token_ids(llm, style, id_list, media_dict):
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

    class MergingProcessor(NoItemsProcessor):
        """Decodes and encodes token IDs again: the text pieces 64, 65 come back as 70.

        With mRoPE any prompt gets position state.
        """

        uses_mrope = True
        calls = 0

        def __call__(self, inputs, sampling_params):
            type(self).calls += 1
            ids = [70] if inputs["prompt_token_ids"] == [64, 65] else inputs["prompt_token_ids"]
            state = {
                "mrope_position_ids": torch.arange(len(ids)).expand(3, 1, len(ids)),
                "mrope_position_deltas": torch.zeros(1, 1, dtype=torch.int32),
            }
            return list(ids), {"multimodal_data": {"mrope_config": state}}

    # A context worker marks text only for a multimodal input processor.
    BaseMultimodalInputProcessor.register(MergingProcessor)
    llm.input_processor = MergingProcessor()
    llm.args.multimodal_config = None
    llm._configure_bart_decoder_prefix = lambda params: None
    gen = DisaggregatedParams(
        request_type="generation_only", schedule_style=DisaggScheduleStyle[style.upper()]
    )

    def served(inputs, disagg, ids):
        """The executor gets the caller's IDs: no mRoPE state, no identity, no private salt."""
        assert submit(llm, inputs, disagg) is None
        sent = llm._executor.requests[-1]
        assert sent["prompt_token_ids"] == ids and sent["cache_salt"] is None
        return sent["disaggregated_params"]

    # A dict without items next to token IDs is no multi_modal_data: the IDs
    # are used as given, directly, prepared and through a context worker.
    for ids in (id_list([64, 65]), id_list([1, 2, 3])):
        for empty in (media_dict(image=None), media_dict()):
            request = {"prompt_token_ids": ids, "multi_modal_data": empty}
            served(request, gen, ids)
            served(llm.preprocess(request, None, gen), gen, ids)
            reply = served(request, replace(gen, request_type="context_only"), ids)
            assert reply.multimodal_positions == [] == reply.multimodal_lengths
            reply = replace(
                reply, request_type="generation_only", first_gen_tokens=[3], ctx_request_id=1
            )
            for inputs in (ids, request, llm.preprocess(request, None, reply)):
                served(inputs, reply, ids)
    assert MergingProcessor.calls == 0

    # An image still goes through the processor, which supplies no cache identity here.
    request = {
        "prompt_token_ids": id_list([64, 65]),
        "multi_modal_data": media_dict(image=[torch.zeros(1)]),
    }
    with pytest.raises(ValueError, match="KV reuse requires cache identity"):
        submit(llm, request, gen)
    with pytest.raises(ValueError, match="KV reuse requires cache identity"):
        llm.preprocess(request, None, gen)
    assert MergingProcessor.calls == 2


@pytest.mark.parametrize(
    "empty", [{}, OrderedDict(), defaultdict(list)], ids=["dict", "ordered", "default"]
)
def test_media_handoff_with_an_empty_mapping_restores_the_context_state(llm, empty):
    from dataclasses import asdict

    from tensorrt_llm.inputs.multimodal import MultimodalInput

    class EmptyDictProcessor(Processor):
        """Returns no multimodal state for a mapping without items, as Qwen-VL does."""

        def __call__(self, inputs, sampling_params):
            return list(inputs["prompt_token_ids"]), None

    # A context worker's result for an image prompt: the expanded IDs, the
    # media identity, and mRoPE positions with a delta of -1.
    ids = [1, 91, 2, 91]
    identity = MultimodalInput.from_components(
        [[1, 2, 3, 4, 5, 6, 7, 8]], [1], [2], ["image-id"], [0, 2], [1, 3], [1, 1]
    )
    reply = replace(table_params([0, 1, 1, 2], -1), multimodal_input=asdict(identity))
    state = {
        "mrope_position_ids": reply.mrope_position_ids_handle,
        "mrope_position_deltas": reply.mrope_position_deltas_handle,
    }
    llm.input_processor = EmptyDictProcessor()
    llm.args.multimodal_config = None
    forms = (
        {"prompt_token_ids": ids},
        {"prompt_token_ids": ids, "multi_modal_data": empty},
        {"prompt_token_ids": ids, "multi_modal_data": empty, "multi_modal_embeddings": {}},
    )
    # Both forms enqueue the same state, without the image, with KV reuse on and off.
    for reuse in (True, False):
        llm.args.kv_cache_config.enable_block_reuse = reuse
        for request in forms:
            for inputs in (request, llm.preprocess(request, None, reply)):
                mm = submit(llm, inputs, reply)
                assert llm._executor.requests[-1]["prompt_token_ids"] == ids
                assert mm.multimodal_input == identity
                assert mm.multimodal_data == {"mrope_config": state}
    # Without the identity both are refused: a mapping without items does not say "text".
    llm.args.kv_cache_config.enable_block_reuse = True
    unkeyed = replace(reply, multimodal_input=None)
    for request in forms:
        for inputs in (request, llm.preprocess(request, None, unkeyed)):
            with pytest.raises(
                ValueError, match="KV reuse requires cache identity from the context"
            ):
                submit(llm, inputs, unkeyed)


def test_media_without_cache_identity_gets_private_salt(llm):
    from tensorrt_llm.conversation_params import ConversationParams
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalInput,
        MultimodalItemMetadata,
        MultimodalParams,
    )
    from tensorrt_llm.scheduling_params import SchedulingParams

    def submitted(identity):
        data = {"image": {"pixel_values": torch.zeros(1)}}
        if identity is not None:
            data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata([("image", 0)])
        inputs = PreprocessedInputs(
            prompt_token_ids=[1, 91, 2],
            multimodal_params=MultimodalParams(multimodal_input=identity, multimodal_data=data),
        )
        vars(llm.args).update(mm_encoder_only=False, return_perf_metrics=False)
        with pytest.raises(Submitted):
            llm.generate_async(
                inputs,
                SamplingParams(max_tokens=4),
                cache_salt="tenant",
                conversation_params=ConversationParams(conversation_id="c"),
                scheduling_params=SchedulingParams(subagent_affinity_id="p"),
            )
        return llm._executor.requests[-1]

    first, second = submitted(None), submitted(None)
    assert "tenant" != first["cache_salt"] != second["cache_salt"]
    # No later turn can match a private salt: keep no conversation state.
    assert first["conversation_params"] is None
    assert first["scheduling_params"].subagent_affinity_id is None
    identity = MultimodalInput.from_components([[1] * 8], [1], [1])
    kept = submitted(identity)
    assert kept["cache_salt"] == "tenant"
    assert kept["conversation_params"].conversation_id == "c"
    assert kept["scheduling_params"].subagent_affinity_id == "p"


def test_text_only_native_mistral_reaches_generation_executor(llm):
    from tensorrt_llm._torch.models.modeling_mistral import MistralNativeInputProcessor

    processor = MistralNativeInputProcessor.__new__(MistralNativeInputProcessor)
    processor._config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(vocab_size=100))
    llm.input_processor = processor
    assert submit(llm, [1, 2], DisaggregatedParams(request_type="generation_only")) is None


def test_long_compressed_prompt_fits_rotary_table(llm):
    # The model can fit a long prompt compressed into a few rotary positions.
    llm.args.kv_cache_config.enable_block_reuse = False
    size = 32
    disagg = DisaggregatedParams(
        request_type="generation_only",
        mrope_position_ids_handle=SharedTensorContainer.from_tensor_bytes(
            torch.zeros(3, 1, size, dtype=torch.long)
        ).dump_to_dict(),
        mrope_position_deltas_handle=SharedTensorContainer.from_tensor_bytes(
            torch.tensor([[1 - size]], dtype=torch.int32)
        ).dump_to_dict(),
    )
    mm = submit(llm, [1] * size, disagg)
    assert mm is not None


@pytest.mark.parametrize(
    "check_positions",
    [None, BaseMultimodalInputProcessor.check_mrope_positions],
    ids=["missing-hook", "base-hook"],
)
def test_mrope_processor_requires_position_validation(llm, check_positions):
    class UncheckedProcessor(Processor):
        check_mrope_positions = check_positions

    llm.input_processor = UncheckedProcessor()
    with pytest.raises(ValueError, match="check_mrope_positions"):
        llm._preprocess({"prompt_token_ids": [1, 91, 2]}, SamplingParams(max_tokens=4), params())


def test_context_prompts_keep_mrope_state_separate(llm, monkeypatch):
    positions = torch.tensor([0, 1, 1, 2]).expand(3, 1, 4)
    deltas = torch.tensor([[-1]])

    def processor(*args, **kwargs):
        return [1, 91, 91, 2], {
            "multimodal_data": {
                "mrope_config": {"mrope_position_ids": positions, "mrope_position_deltas": deltas}
            }
        }

    monkeypatch.setattr(
        "tensorrt_llm.llmapi.llm.create_input_processor_with_hash",
        lambda *args, **kwargs: processor,
    )
    llm.args = SimpleNamespace(multimodal_config=None, disable_mm_encoder=False)
    disagg = DisaggregatedParams(request_type="context_only")
    _, _, mm, _ = llm._preprocess(
        {"prompt_token_ids": [1, 91, 2], "multi_modal_data": {"image": [object()]}},
        SamplingParams(max_tokens=4),
        disagg,
    )
    _, _, text_mm, _ = llm._preprocess(
        {"prompt_token_ids": [1, 2, 3, 4]}, SamplingParams(max_tokens=4), disagg
    )
    mm.to_tensor("multimodal_data")
    torch.testing.assert_close(mm.multimodal_data["mrope_config"]["mrope_position_ids"], positions)
    assert text_mm is None
    assert disagg.mrope_position_ids_handle is None
    assert disagg.mrope_position_deltas_handle is None


def test_generation_only_preserves_multimodal_cache_identity(llm):
    from dataclasses import asdict

    from tensorrt_llm.inputs.multimodal import MultimodalInput

    identity = MultimodalInput.from_components(
        [[1, 2, 3, 4, 5, 6, 7, 8]], [1], [2], ["image-id"], [0, 2], [1, 3], [1, 1]
    )
    disagg = replace(
        params(4), multimodal_input=asdict(identity), multimodal_hashes=identity.multimodal_hashes
    )
    mm = submit(llm, {"prompt_token_ids": [1, 91, 2, 91], "multi_modal_data": None}, disagg)
    assert mm.multimodal_input == identity
    mm.to_tensor("multimodal_data")
    assert mm.multimodal_data["mrope_config"]["mrope_position_deltas"].item() == 0
    submitted = llm._executor.requests[-1]["disaggregated_params"]
    for field in (
        "multimodal_input",
        "multimodal_hashes",
        "mrope_position_ids_handle",
        "mrope_position_deltas_handle",
    ):
        assert getattr(submitted, field) is None
        assert getattr(disagg, field) is not None


def test_plain_rope_model_does_not_require_mrope(llm):
    from tensorrt_llm.inputs.multimodal import MultimodalInput

    identity = MultimodalInput.from_components([[1] * 8], [1], [2])
    llm.input_processor = PlainRopeProcessor()
    disagg = DisaggregatedParams(request_type="generation_only", multimodal_input=identity)
    mm = submit(llm, [1, 91, 91, 2], disagg)
    assert mm.multimodal_input == identity
    assert "mrope_config" not in mm.multimodal_data


def test_generation_only_cache_reuse_requires_multimodal_identity(llm):
    llm.args = SimpleNamespace(kv_cache_config=SimpleNamespace(enable_block_reuse=True))
    request = {"prompt_token_ids": [1, 91, 2], "multi_modal_data": None}
    with pytest.raises(ValueError, match="KV reuse requires cache identity") as error:
        submit(llm, request, params())
    # The error names the setting that serves the request without an identity.
    assert "kv_cache_config.enable_block_reuse=False" in str(error.value)
    llm.args = SimpleNamespace(kv_cache_config=SimpleNamespace(enable_block_reuse=False))
    assert submit(llm, request, params()).multimodal_input is None


@pytest.mark.parametrize(
    "hash_count, lengths, error",
    [
        (2, [2, 2, 1], "match in size"),
        (1, [2, 2], "same length"),
        (0, [2, 2], "at least one digest"),
        (2, [2, 0], "positive"),
    ],
)
def test_identity_spans_must_pair_up(hash_count: int, lengths: list[int], error: str) -> None:
    from tensorrt_llm.inputs.multimodal import MultimodalInput

    identity = MultimodalInput.from_components([[1] * 8, [2] * 8], [0, 2], [2, 2])
    del identity.multimodal_hashes[hash_count:]
    identity.multimodal_lengths[:] = lengths
    with pytest.raises(ValueError, match=error):
        identity.validate_for_prompt(4)


@pytest.mark.parametrize(
    "update, error",
    [
        ({"multimodal_hashes": [[1] * 7]}, "eight int32"),
        ({"multimodal_hashes": [[2**31] + [1] * 7]}, "eight int32"),
        ({"multimodal_positions": [3]}, "exceed the prompt"),
        ({"multimodal_run_positions": [1, 4]}, "exceed the prompt"),
    ],
    ids=["hash-width", "hash-int32", "span", "run"],
)
def test_invalid_multimodal_identity_is_rejected(llm, update, error):
    from dataclasses import asdict

    from tensorrt_llm.inputs.multimodal import MultimodalInput

    identity = MultimodalInput.from_components(
        [[1, 2, 3, 4, 5, 6, 7, 8]], [1], [2], ["image-id"], [0, 2], [1, 3], [1, 1]
    )
    with pytest.raises(ValueError, match=error):
        disagg = replace(params(4), multimodal_input={**asdict(identity), **update})
        llm._preprocess({"prompt_token_ids": [1, 91, 2, 91]}, SamplingParams(max_tokens=4), disagg)


@pytest.mark.parametrize(
    "positions, lengths, runs, error",
    [
        pytest.param([3, 3], [2, 2], (), "overlap", id="duplicate"),
        pytest.param([1, 2], [4, 1], (), "overlap", id="nested"),
        pytest.param([3, 1], [2, 2], (), None, id="reversed-adjacent"),
        pytest.param([1, 2], [1, 0], (), "positive", id="empty"),
        pytest.param([1, 4], [2, 1], ([0, 2, 3], [1, 4, 4], [1, 1, 1]), "overlap", id="last-run"),
        pytest.param([2, 1], [1, 2], ([0, 1, 3], [2, 1, 4], [1, 1, 1]), None, id="gap"),
    ],
)
def test_generation_only_item_overlap(llm, positions, lengths, runs, error) -> None:
    from tensorrt_llm.inputs.multimodal import MultimodalInput

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        identity = MultimodalInput.from_components(
            [[1] * 8, [2] * 8], positions, lengths, None, *runs
        )
        disagg = replace(params(5), multimodal_input=identity)
        assert submit(llm, [1, 91, 92, 91, 91], disagg).multimodal_input == identity
    if error:
        assert not llm._executor.requests


@pytest.mark.parametrize(
    "positions, delta, error",
    [
        ([0, 1, 1, 2], -1, None),
        ([-1, 0, 0, 1], -2, "Qwen mRoPE positions exceed"),
        ([0, 1, 1, 2], -100, "inconsistent"),
    ],
    ids=["valid", "negative", "delta"],
)
def test_mrope_positions_must_fit_the_rotary_table(llm, positions, delta, error):
    # A negative position or a delta that does not follow the positions fails
    # the request here. The worker bounds the upper end by its own table.
    llm.input_processor = Processor()
    llm.args.kv_cache_config.enable_block_reuse = False
    disagg = table_params(positions, delta)
    request = {"prompt_token_ids": [1, 91, 91, 2]}
    if error is None:
        mm = submit(llm, request, disagg)
        assert mm.multimodal_data["mrope_config"]["mrope_position_ids"] is (
            disagg.mrope_position_ids_handle
        )
        return
    with pytest.raises(ValueError, match=error):
        submit(llm, request, disagg)
    assert llm._executor.requests == []


def test_native_handoff_is_bounded_by_the_workers_rotary_table(llm):
    # model_kwargs can widen the rotary table of both engines to 32 entries,
    # while the input processor reloads the checkpoint's 16. The worker bounds
    # the handoff by its own table.
    from tensorrt_llm.executor.utils import RequestError

    llm.args.max_seq_len = 64
    llm.args.kv_cache_config.enable_block_reuse = False
    prompt = [1, 91, 91, 2]

    def handoff(last, max_tokens):
        disagg = replace(table_params([0, 1, 1, last], last - 3), disagg_request_id=1)
        submit(llm, {"prompt_token_ids": prompt}, disagg, max_tokens=max_tokens)
        return worker_max_tokens(llm, prompt, table=32)

    # Decode forwards positions 17 through 31, the end of the worker's table.
    assert handoff(16, None) == 16
    for max_tokens in (None, 1):
        with pytest.raises(RequestError, match="mRoPE decode positions exceed"):
            handoff(32, max_tokens)


def test_native_handoff_is_bounded_by_the_workers_sequence_length(llm):
    # A Helix worker holds up to max_seq_len tokens on each rank with the V1
    # KV cache manager and in total with KVCacheManagerV2. The engine picks
    # the manager, so the worker bounds the prompt, not the frontend.
    from unittest.mock import Mock

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.executor.utils import RequestError, context_length_exceeded_message
    from tensorrt_llm.mapping import Mapping

    llm.args.max_seq_len = 128
    llm.args.kv_cache_config.enable_block_reuse = False
    prompt = [1] + [91] * 158 + [2]
    helix = Mapping(world_size=2, cp_size=2, cp_config={"cp_type": "HELIX"})

    def handoff(kv_cache_manager):
        disagg = replace(params(len(prompt)), disagg_request_id=1)
        submit(llm, {"prompt_token_ids": prompt}, disagg, max_tokens=1)
        return worker_max_tokens(
            llm, prompt, table=256, mapping=helix, kv_cache_manager=Mock(spec=kv_cache_manager)
        )

    # Two ranks budget 80 prompt tokens each of their 128.
    assert handoff(KVCacheManager) == 1
    with pytest.raises(RequestError) as error:
        handoff(KVCacheManagerV2)
    assert str(error.value) == context_length_exceeded_message(128, 160)


@pytest.mark.parametrize("entry", ["generate_async", "preprocess"])
def test_rejected_generation_only_media_is_not_exported(llm, monkeypatch, entry):
    # Under generation_first this worker processes the request's media and
    # exports it for the executor. A request the checks reject is not
    # exported: nothing would consume or release the export.
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.inputs.multimodal import MultimodalParams

    exported, released = [], []
    monkeypatch.setattr(MultimodalParams, "to_handle", lambda self, element: exported.append(self))
    monkeypatch.setattr(
        MultimodalParams, "_detach_handles", lambda self: released.append(self) or []
    )
    llm.input_processor = MediaProcessor()
    disagg = DisaggregatedParams(
        request_type="generation_only", schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )

    def run():
        inputs = "describe"
        if entry == "preprocess":
            # As trtllm-serve does for chat: preprocess, then submit.
            inputs = llm.preprocess(inputs, SamplingParams(max_tokens=4), disagg)
        return submit(llm, inputs, disagg)

    with pytest.raises(ValueError, match="KV reuse requires cache identity"):
        run()
    assert exported == [] and llm._executor.requests == []
    # An accepted request hands its one export to the executor.
    llm.args.kv_cache_config.enable_block_reuse = False
    submitted = run()
    assert len(exported) == 1 and submitted is exported[0]
    # Inputs prepared without the request's parameters are rejected at
    # submission, and generate_async() releases the exports they carry.
    llm.args.kv_cache_config.enable_block_reuse = True
    prepared = llm.preprocess("describe")
    with pytest.raises(ValueError, match="KV reuse requires cache identity"):
        submit(llm, prepared, disagg)
    assert exported[-1] is prepared.multimodal_params and released == [exported[-1]]


@pytest.mark.parametrize("path", ["llm_api", "grpc"])
def test_long_video_generation_stops_at_rotary_table(llm, path):
    # A long video's source-clock positions leave a positive delta. Its
    # default budget passes the table; decoding stops at the table's end.
    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2VLInputProcessorBase
    from tensorrt_llm.grpc.openengine.bindings import generation_pb2, kv_pb2
    from tensorrt_llm.grpc.openengine.preparation import (
        _DECODE_PREPARATION_KEY,
        _decode_preparation,
        _prepared_decode_from_request,
    )

    processor = object.__new__(Qwen2VLInputProcessorBase)
    processor._config = SimpleNamespace(
        model_type="qwen2_vl",
        max_position_embeddings=16,
        to_dict=lambda: {"model_type": "qwen2_vl"},
    )
    processor._processor = None
    llm.input_processor = processor
    llm.args.max_seq_len = 32
    llm.args.kv_cache_config.enable_block_reuse = False
    prompt, positions, delta = [1, 91, 91, 2], [0, 1, 1, 9], 6
    disagg = DisaggregatedParams(request_type="generation_only", disagg_request_id=1)
    if path == "llm_api":
        inputs = {"prompt_token_ids": prompt}
        disagg = replace(table_params(positions, delta), disagg_request_id=1)
    else:
        request = generation_pb2.GenerateRequest(request_id="1", model="qwen")
        request.token_ids.ids.extend(prompt)
        state = processor.export_decode_state(
            {
                "mrope_config": {
                    "mrope_position_ids": torch.tensor(positions).expand(3, 1, 4),
                    "mrope_position_deltas": torch.tensor([[delta]]),
                }
            }
        )
        payload = _decode_preparation(request, llm, {"prompt_token_ids": prompt, "state": state})
        session = kv_pb2.KvSessionRef(session_id="1")
        session.attributes_struct.update({_DECODE_PREPARATION_KEY: payload})
        request.kv.session.CopyFrom(session)
        inputs = _prepared_decode_from_request(request, llm)
    submit(llm, inputs, disagg, max_tokens=None)
    # Decode forwards positions 10 through 15, the end of the 16-position table.
    assert worker_max_tokens(llm, prompt, table=16) == 7


@pytest.mark.parametrize(
    "processor, disagg, error",
    [
        (Processor, params, "pass disaggregated_params to LLM.preprocess"),
        (PlainRopeProcessor, None, "KV reuse requires cache identity"),
    ],
    ids=["mrope", "identity"],
)
def test_prepared_inputs_without_handoff_state_are_not_submitted(llm, processor, disagg, error):
    # preprocess() without disaggregated parameters, then a generation-only submission.
    llm.input_processor = processor()
    llm.args = SimpleNamespace(kv_cache_config=SimpleNamespace(enable_block_reuse=True))
    prepared = llm.preprocess({"prompt_token_ids": [1, 91, 2]})
    assert prepared.multimodal_params is None
    disagg = disagg() if disagg else DisaggregatedParams(request_type="generation_only")
    with pytest.raises(ValueError, match=error):
        submit(llm, prepared, disagg)
    assert llm._executor.requests == []


def test_prepared_inputs_with_handoff_state_are_submitted(llm):
    from dataclasses import asdict

    from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams

    identity = MultimodalInput.from_components(
        [[1, 2, 3, 4, 5, 6, 7, 8]], [1], [2], ["image-id"], [0, 2], [1, 3], [1, 1]
    )
    llm.input_processor = Processor()
    llm.args = SimpleNamespace(kv_cache_config=SimpleNamespace(enable_block_reuse=True))
    request = {"prompt_token_ids": [1, 91, 2, 91]}
    sampling_params = SamplingParams(max_tokens=4)
    # As trtllm-serve does: preprocess with the request's parameters, then submit.
    with pytest.raises(ValueError, match="positions exceed"):
        llm.preprocess(request, sampling_params, table_params([-1, 0, 0, 1], -2))
    disagg = replace(table_params([0, 1, 1, 2], -1), multimodal_input=asdict(identity))
    prepared = llm.preprocess(request, sampling_params, disagg)
    assert submit(llm, prepared, disagg) is prepared.multimodal_params
    # Local state with no handles, like the gRPC prepared-decode path.
    local = MultimodalParams(
        multimodal_input=identity,
        multimodal_data={
            "mrope_config": {
                "mrope_position_ids": torch.tensor([0, 1, 1, 2]).expand(3, 1, 4),
                "mrope_position_deltas": torch.tensor([[-1]], dtype=torch.int32),
            }
        },
    )
    prepared = PreprocessedInputs(prompt_token_ids=[1, 91, 2, 91], multimodal_params=local)
    assert submit(llm, prepared, DisaggregatedParams(request_type="generation_only")) is local
    identity.multimodal_hashes[0].pop()
    with pytest.raises(ValueError, match="eight int32"):
        submit(llm, prepared, DisaggregatedParams(request_type="generation_only"))
