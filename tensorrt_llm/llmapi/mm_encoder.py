# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import collections
import copy
from pathlib import Path
from typing import (Any, Deque, Dict, List, Literal, Mapping, Optional,
                    Sequence, Tuple, Union, cast)

from tqdm import tqdm

from tensorrt_llm._utils import nvtx_range_debug
from tensorrt_llm.inputs import create_input_processor, prompt_inputs
from tensorrt_llm.inputs.data import PromptInputs
from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.registry import (MULTIMODAL_PLACEHOLDER_REGISTRY,
                                          BaseMultimodalInputProcessor,
                                          validate_media_representations)
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams

from .._torch.disaggregation.encoder_output import (release_encoder_exports,
                                                    release_encoder_result,
                                                    take_encoder_exports)
from .._torch.shared_tensor import SharedTensorContainer
from ..executor.mpi_session import external_mpi_comm_available
from .llm import BaseLLM, RequestOutput, _TorchLLM
from .llm_args import TorchLlmArgs
from .utils import set_api_status

# Items `encode_media` keeps in flight.
_MAX_ITEMS_IN_FLIGHT = 8

# HF processor text options that change the prompt's token ids. Attaching the
# rows tokenizes the LLM's prompt without them, so encode_media refuses them.
_TEXT_OPTIONS = frozenset({
    "add_special_tokens", "is_split_into_words", "max_length",
    "pad_to_multiple_of", "padding", "padding_side",
    "return_overflowing_tokens", "stride", "text_pair", "text_pair_target",
    "text_target", "truncation"
})


class MultimodalEncoder(_TorchLLM):
    """MultimodalEncoder class is the main class for running a multimodal encoder model using PyTorch backend."""

    def __init__(self,
                 model: Union[str, Path],
                 trust_remote_code: bool = False,
                 tensor_parallel_size: int = 1,
                 dtype: Literal["auto", "float16", "float32",
                                "bfloat16"] = "auto",
                 **kwargs: Any) -> None:

        # Set higher default max_num_tokens for multimodal encoder (16384 vs 8192 default)
        # Vision encoders can handle more tokens than text-only models
        # TODO: Make this adaptive based on model-specific max_mm_token_length (see _test_llm_multimodal_general)
        if 'max_num_tokens' not in kwargs or kwargs['max_num_tokens'] is None:
            kwargs['max_num_tokens'] = 16384
        # Set before argument validation, which maps TLLM_MULTIMODAL_DISAGGREGATED
        # onto disable_mm_encoder for every other worker.
        kwargs['mm_encoder_only'] = True

        super().__init__(model,
                         trust_remote_code=trust_remote_code,
                         tensor_parallel_size=tensor_parallel_size,
                         dtype=dtype,
                         **kwargs)

    def _build_model(self):
        if self._is_remote_engine_frontend:
            raise ValueError(
                "MultimodalEncoder is not supported with TLLM_ENGINE_ENDPOINT.")
        BaseLLM._build_model(self)
        # Tokenizer loading should be after calling model_loader(), since model_loader() may download the model from HF hub.
        # It should also be before bindings ExecutorConfig, which may depend on tokenizer info.
        self._tokenizer = self._try_load_tokenizer()

        # Multimodal special handling:
        # 1. Default load_tokenizer may fail because MM has different tokenizer configuration. Hence we initialize it inside input processor
        # 2. May need to modify model weights for MM (e.g., resize vocab embedding). We must do such operation via input processor's __init__
        checkpoint_format = getattr(self.args, "checkpoint_format", None)
        trust_remote_code = self.args.trust_remote_code
        input_processor_kwargs = {}
        video_pruning_rate = self.args.multimodal_config.video_pruning_rate
        if video_pruning_rate is not None:
            input_processor_kwargs["video_pruning_rate"] = video_pruning_rate
        if self.args.multimodal_config.vision_gpu_normalize:
            input_processor_kwargs["vision_gpu_normalize"] = True
        self.input_processor = create_input_processor(
            self._hf_model_dir,
            self.tokenizer,
            checkpoint_format,
            trust_remote_code=trust_remote_code,
            **input_processor_kwargs)
        self._tokenizer = self.input_processor.tokenizer
        # Every exported item is stamped with it: read the checkpoint now, not
        # on a serving event loop when the first request arrives.
        getattr(self.input_processor, "encoder_identity", None)

        assert isinstance(self.args, TorchLlmArgs)
        self.args.mm_encoder_only = True

        self._executor = self._executor_cls.create(
            model_world_size=self.args.parallel_config.world_size,
            mpi_session=self.mpi_session,
            reuse_mpi_comm=external_mpi_comm_available(
                self.args.parallel_config.world_size),
            is_llm_executor=True,
            hf_model_dir=self._hf_model_dir,
            tokenizer=self.tokenizer,
            llm_args=self.args)

    def _validate_mm_args_for_torch_backend(self, kwargs: dict) -> None:
        """Validate that users don't pass LLM-specific arguments when using MultimodalEncoder (PyTorch)."""
        if kwargs.get("encode_only") is True:
            raise ValueError(
                "MultimodalEncoder does not support encode_only=True. "
                "It uses mm_encoder_only execution internally.")

    def _validate_args_for_torch_backend(self, kwargs: dict) -> None:
        """Run multimodal validation inside the tracked constructor boundary."""
        self._validate_mm_args_for_torch_backend(kwargs)
        super()._validate_args_for_torch_backend(kwargs)

    def generate(
        self,
        inputs: Union[PromptInputs, Sequence[PromptInputs]],
        use_tqdm: bool = True,
    ) -> Union[RequestOutput, List[RequestOutput]]:
        """Generate output for the given prompts in the synchronous mode.
        Synchronous generation accepts either single prompt or batched prompts.

        Args:
            inputs (tensorrt_llm.inputs.data.PromptInputs, Sequence[tensorrt_llm.inputs.data.PromptInputs]): The prompt text or token ids.
                It can be single prompt or batched prompts.
        Returns:
            Union[tensorrt_llm.llmapi.RequestOutput, List[tensorrt_llm.llmapi.RequestOutput]]: The output data of the completion request to the LLM.
        """
        unbatched = not isinstance(inputs, list)
        if not unbatched:
            if isinstance(inputs[0], int):
                unbatched = True

        if unbatched:
            inputs = [inputs]

        inputs = [prompt_inputs(i) for i in inputs]

        futures = []
        for request_inputs in inputs:
            future = self.generate_async(request_inputs)
            futures.append(future)

        for future in tqdm(futures,
                           desc="Processed requests",
                           dynamic_ncols=True,
                           disable=not use_tqdm):
            future.result()

        if unbatched:
            futures = futures[0]

        return futures

    @set_api_status("prototype")
    def encode_media(
        self,
        multi_modal_data: Mapping[str, Sequence[Any]],
        mm_processor_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Encode images and videos once, to caption them later with an LLM.

        Each item is encoded as its own request, so the result does not
        depend on any later prompt. Pass the result as `multi_modal_embeddings`
        of an LLM request. Its prompt holds one placeholder per item, in the
        same order per modality, as for `multi_modal_data`:

            embeddings = encoder.encode_media({"video": [video]})
            llm.generate({"prompt": prompt, "multi_modal_embeddings": embeddings})

        Each item carries `encoder_identity` when the checkpoint's vision
        weights are in local safetensors files. The LLM then rejects an item
        from another checkpoint's vision encoder. Keep the rows and metadata
        of an item together: the LLM cannot tell when they come from
        different items.

        Args:
            multi_modal_data (Mapping[str, Sequence[Any]]): Media per modality,
                as `multi_modal_data` of a request takes them, for example
                `{"video": [VideoData, ...], "image": [PIL.Image, ...]}`.
            mm_processor_kwargs (Dict[str, Any], optional): Processor options
                applied to every item, as in a request, except text options.
                Defaults to None.

        Returns:
            Dict[str, List[Dict[str, Any]]]: Per modality, one dict per item in
            input order. It holds the encoder rows as a CPU tensor under
            `mm_embeddings`, and the metadata the LLM places them by, such as
            `video_grid_thw` and the video timing. It also holds
            `encoder_identity` when the checkpoint has one.

        The encoder's worker must run in another process, as it does by
        default: this process opens the rows the worker exports.

        Raises:
            ValueError: For a model whose processor does not export verified
                item metadata. Qwen2.5-VL, Qwen3-VL and Qwen3.5 export it.
                Also with `video_pruning_rate` set, with the encoder worker in
                this process, for mixed float and byte media within one
                modality, and for processor options that change token ids,
                such as `truncation` or `max_length`.
        """
        # Only base multimodal processors set the flags checked below.
        processor = cast(BaseMultimodalInputProcessor, self.input_processor)
        if not (getattr(processor, "support_mm_disagg", False)
                and getattr(processor, "exports_attachable_metadata", False)):
            raise ValueError(
                f"encode_media does not support {type(processor).__name__}")
        if self.args.multimodal_config.video_pruning_rate is not None:
            # Pruned rows no longer follow the grid the LLM places them by.
            raise ValueError("encode_media does not support video_pruning_rate")
        from ..executor.worker import GenerationExecutorWorker
        if isinstance(self._executor, GenerationExecutorWorker):
            # CUDA cannot open an IPC export in the process that made it.
            raise ValueError(
                "encode_media needs the encoder worker in another process; "
                "unset TLLM_WORKER_USE_SINGLE_PROCESS")
        model_type = resolve_top_level_model_type(processor.config)
        media = {
            modality: list(items)
            for modality, items in multi_modal_data.items()
        }
        # One request with every item would check each modality's items together.
        for modality, items in media.items():
            validate_media_representations(modality, items)
        given = dict(mm_processor_kwargs or {})
        text_options = sorted(key for scope in (given, given.get("text_kwargs"),
                                                given.get("common_kwargs"))
                              if isinstance(scope, Mapping) for key in scope
                              if key in _TEXT_OPTIONS)
        if text_options:
            raise ValueError(
                "encode_media does not take text options "
                f"({', '.join(text_options)}): the LLM that the items are "
                "attached to tokenizes its prompt without them")
        options = processor.item_processor_kwargs(media, mm_processor_kwargs)
        # Built before any item is encoded, so bad options fail first.
        queued: List[Tuple[str, Dict[str, Any]]] = []
        for modality, items in media.items():
            placeholder = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(
                model_type, modality)
            for item, kwargs in zip(items, options[modality], strict=True):
                inputs = {
                    "prompt": placeholder,
                    "multi_modal_data": {
                        modality: [item]
                    },
                }
                if kwargs:
                    inputs["mm_processor_kwargs"] = kwargs
                queued.append((modality, inputs))

        embeddings: Dict[str, List[Dict[str, Any]]] = {
            modality: []
            for modality in media
        }
        # Items are preprocessed on this thread. A few in flight keep the
        # encoder busy; the bound keeps it from holding every item's rows.
        window = max(1, min(self.args.max_batch_size, _MAX_ITEMS_IN_FLIGHT))
        pending: Deque[Tuple[str, RequestOutput]] = collections.deque()

        def take_oldest() -> None:
            # The output stays pending, so released on failure, until its
            # exports are taken.
            modality, output = pending[0]
            embeddings[modality].append(_take_embedding_item(output.result()))
            pending.popleft()

        try:
            for modality, inputs in queued:
                pending.append((modality, self.generate_async(inputs)))
                if len(pending) >= window:
                    take_oldest()
            while pending:
                take_oldest()
            return embeddings
        finally:
            # After a failure, end the items still in flight and release their
            # exports, also those of a request that failed after its response
            # attached them.
            for _, output in pending:
                try:
                    output.abort()
                except Exception as error:
                    logger.debug(
                        f"Failed to abort an encode_media item: {error}")
            for _, output in pending:
                try:
                    output.result()
                except Exception as error:
                    logger.debug(
                        f"An aborted encode_media item ended with: {error}")
                release_encoder_result(output)

    @nvtx_range_debug("MM_encoder.generate_async",
                      color="green",
                      category="VisionEncoder")
    def generate_async(
        self,
        inputs: PromptInputs,
        sampling_params: Optional[SamplingParams] = None,
    ) -> RequestOutput:
        """Generate output for the given multimodal request in the asynchronous mode.
        Asynchronous generation accepts single multimodal request only.

        Returns:
            Future that resolves to tensorrt_llm.llmapi.RequestOutput containing mm_embeddings
        """
        result = super().generate_async(inputs, sampling_params)
        # TODO: possible postprocess the result for disaggregated serving
        return result


def _take_embedding_item(output: RequestOutput) -> Dict[str, Any]:
    """Copy the one item of an encoder output to the host and release its exports."""
    embeddings, mrope = take_encoder_exports(output.disaggregated_params)
    unopened = [
        *embeddings, *(handle for handle in mrope if handle is not None)
    ]
    try:
        if len(embeddings) != 1:
            raise RuntimeError(
                f"The encoder returned {len(embeddings)} embeddings for one item"
            )
        metadata = embeddings[0].get("metadata")
        if metadata is None:
            raise RuntimeError(
                "The encoder returned an embedding without metadata")
        # Opening an export consumes it; until then it is released below.
        view = SharedTensorContainer.from_dict(unopened[0]).get_local_view()
        unopened.pop(0)
        rows = view.to("cpu", copy=True)
    finally:
        release_encoder_exports(unopened)
    return {"mm_embeddings": rows, **copy.deepcopy(metadata)}
