# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import io
# pickle is not secure, but but this whole file is a wrapper to make it
# possible to mitigate the primary risk of code injection via pickle.
import pickle  # nosec B403
import re
from collections.abc import Callable
from functools import partial

# This is an example class (white list) to showcase how to guard serialization with approved classes.
# If a class is needed routinely it should be added into the whitelist. If it is only needed in a single instance
# the class can be added at runtime using register_approved_class.
BASE_EXAMPLE_CLASSES = {
    "builtins": [
        "Exception", "ValueError", "NotImplementedError", "AttributeError",
        "AssertionError", "RuntimeError"
    ],  # each Exception Error class needs to be added explicitly
    "collections": ["OrderedDict"],
    "datetime": ["timedelta"],
    "pathlib": ["PosixPath"],
    "llmapi.run_llm_with_postproc": ["perform_faked_oai_postprocess"
                                     ],  # only used in tests
    ### starting import of torch models classes. They are used in test_llm_multi_gpu.py.
    "tensorrt_llm._torch.model_config": ["MoeLoadBalancerConfig"],
    "tensorrt_llm._torch.models.modeling_bert":
    ["BertForSequenceClassification"],
    "tensorrt_llm._torch.models.modeling_clip": ["CLIPVisionModel"],
    "tensorrt_llm._torch.models.modeling_deepseekv3": ["DeepseekV3ForCausalLM"],
    "tensorrt_llm._torch.models.modeling_gemma3": ["Gemma3ForCausalLM"],
    "tensorrt_llm._torch.models.modeling_hyperclovax": ["HCXVisionForCausalLM"],
    "tensorrt_llm._torch.models.modeling_llama": [
        "Eagle3LlamaForCausalLM",
        "LlamaForCausalLM",
        "Llama4ForCausalLM",
        "Llama4ForConditionalGeneration",
    ],
    "tensorrt_llm._torch.models.modeling_llava_next": ["LlavaNextModel"],
    "tensorrt_llm._torch.models.modeling_mistral": ["MistralForCausalLM"],
    "tensorrt_llm._torch.models.modeling_mixtral": ["MixtralForCausalLM"],
    "tensorrt_llm._torch.models.modeling_mllama":
    ["MllamaForConditionalGeneration"],
    "tensorrt_llm._torch.models.modeling_nemotron": ["NemotronForCausalLM"],
    "tensorrt_llm._torch.models.modeling_nemotron_h": ["NemotronHForCausalLM"],
    "tensorrt_llm._torch.models.modeling_nemotron_nas":
    ["NemotronNASForCausalLM"],
    "tensorrt_llm._torch.models.modeling_qwen":
    ["Qwen2ForCausalLM", "Qwen2ForProcessRewardModel", "Qwen2ForRewardModel"],
    "tensorrt_llm._torch.models.modeling_qwen2vl":
    ["Qwen2VLModel", "Qwen2_5_VLModel"],
    "tensorrt_llm._torch.models.modeling_qwen3": ["Qwen3ForCausalLM"],
    "tensorrt_llm._torch.models.modeling_qwen3_moe": ["Qwen3MoeForCausalLM"],
    "tensorrt_llm._torch.models.modeling_qwen_moe": ["Qwen2MoeForCausalLM"],
    "tensorrt_llm._torch.models.modeling_siglip": ["SiglipVisionModel"],
    "tensorrt_llm._torch.models.modeling_vila": ["VilaModel"],
    "tensorrt_llm._torch.models.modeling_gpt_oss": ["GptOssForCausalLM"],
    "tensorrt_llm._torch.pyexecutor.config": ["PyTorchConfig", "LoadFormat"],
    "tensorrt_llm._torch.pyexecutor.llm_request":
    ["LogitsStorage", "PyResult", "LlmResult", "LlmResponse", "LogProbStorage"],
    "tensorrt_llm._torch.speculative.mtp": ["MTPConfig"],
    "tensorrt_llm._torch.speculative.interface": ["SpeculativeDecodingMode"],
    ### ending import of torch models classes
    "tensorrt_llm.bindings.executor": [
        "CacheTransceiverConfig", "CapacitySchedulerPolicy",
        "ContextPhaseParams", "ContextChunkingPolicy", "DynamicBatchConfig",
        "Response", "Result", "FinishReason", "KvCacheConfig",
        "KvCacheTransferMode", "KvCacheRetentionConfig",
        "KvCacheRetentionConfig.TokenRangeRetentionConfig", "PeftCacheConfig",
        "SchedulerConfig"
    ],
    "tensorrt_llm.checkpoint_format": ["CheckpointFormat"],
    "tensorrt_llm.disaggregated_params": ["DisaggregatedParams"],
    "tensorrt_llm.inputs.multimodal": ["MultimodalInput"],
    "tensorrt_llm.executor.logprobs": ["Logprob", "LogProbsResult"],
    "tensorrt_llm.executor.mpi_session": ["RemoteTask", "RemoteWorkerDeath"],
    # Historical paths retained for backward-compatible restricted unpickling.
    "tensorrt_llm.executor.postproc_worker":
    ["PostprocWorker.Input", "PostprocWorker.Output"],
    "tensorrt_llm.executor.request": [
        "CancellingRequest", "GenerationRequest", "LoRARequest", "PostprocArgs",
        "PostprocParams", "PromptAdapterRequest"
    ],
    "tensorrt_llm.executor.result": [
        "CompletionOutput", "DetokenizedGenerationResultBase",
        "GenerationResult", "GenerationResultBase", "IterationResult"
    ],
    "tensorrt_llm.executor.utils": [
        "ErrorResponse", "PostprocWorkerConfig", "ResponseWrapper",
        "WorkerCommIpcAddrs"
    ],
    "tensorrt_llm.executor.worker": ["GenerationExecutorWorker", "worker_main"],
    "tensorrt_llm.llmapi.engine_client.postproc_worker":
    ["PostprocWorker.Input", "PostprocWorker.Output"],
    "tensorrt_llm.llmapi.engine_client.result": [
        "CompletionOutput", "DetokenizedGenerationResultBase",
        "GenerationResult", "GenerationResultBase", "IterationResult"
    ],
    "tensorrt_llm.llmapi.llm_args": [
        "_ParallelConfig", "CalibConfig", "CapacitySchedulerPolicy",
        "CheckpointIOPolicy", "KvCacheConfig", "SchedulerConfig", "LoadFormat",
        "DynamicBatchConfig", "MoeLoadBalancerConfig",
        "MoePerLayerDynamicLoadBalancerConfig", "MoeWarmupPlacementConfig",
        "MoeAdaptiveLoadBalancerConfig"
    ],
    "tensorrt_llm.llmapi.mpi_session": ["RemoteTask", "RemoteWorkerDeath"],
    "tensorrt_llm.llmapi.tokenizer": ["TransformersTokenizer"],
    "tensorrt_llm._torch.peft.lora.config": ["LoraConfig"],
    "tensorrt_llm.mapping": ["Mapping"],
    "tensorrt_llm.models.modeling_utils":
    ["QuantConfig", "SpeculativeDecodingMode"],
    "tensorrt_llm.sampling_params":
    ["SamplingParams", "GuidedDecodingParams", "GreedyDecodingParams"],
    "tensorrt_llm.serve.postprocess_handlers": [
        "chat_response_post_processor", "chat_stream_post_processor",
        "completion_stream_post_processor",
        "completion_response_post_processor", "CompletionPostprocArgs",
        "ChatPostprocArgs"
    ],
    "torch._utils": ["_rebuild_tensor_v2"],
    "torch.storage": ["_load_from_bytes"],
}

# Resolve approved globals written before these modules moved so the current
# reader accepts both pre-move and current spellings (one-way reader
# compatibility; live IPC peers must run the same TensorRT-LLM version).
_LEGACY_MODULES = {
    "tensorrt_llm.executor.postproc_worker":
    "tensorrt_llm.llmapi.engine_client.postproc_worker",
    "tensorrt_llm.executor.result": "tensorrt_llm.llmapi.engine_client.result",
    "tensorrt_llm.llmapi.mpi_session": "tensorrt_llm.executor.mpi_session",
}


def _register_class(dict, obj):
    name = getattr(obj, '__qualname__', None)
    if name is None:
        name = obj.__name__
    whichmodule: Callable[[object, str], str] = getattr(pickle, "whichmodule")
    module = whichmodule(obj, name)
    if module not in dict.keys():
        dict[module] = []
    dict[module].append(name)


def register_approved_class(obj):
    _register_class(BASE_EXAMPLE_CLASSES, obj)


class Unpickler(pickle.Unpickler):

    def __init__(self,
                 *args,
                 approved_imports=None,
                 approved_module_patterns=None,
                 disallowed_imports=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.approved_imports = (
            {} if approved_imports is None else approved_imports
        )
        self.approved_module_patterns = approved_module_patterns or []
        self.disallowed_imports = disallowed_imports or {}

    # only import approved classes, this is the security boundary.
    def find_class(self, module, name):
        resolved_module = _LEGACY_MODULES.get(module, module)
        # Check blocklist first — always reject disallowed imports across both
        # legacy and relocated module paths.
        if name in self.disallowed_imports.get(
                module, []) or name in self.disallowed_imports.get(
                    resolved_module, []):
            raise ValueError(f"Import {module} | {name} is not allowed")
        for legacy_mod, current_mod in _LEGACY_MODULES.items():
            if current_mod == resolved_module and name in self.disallowed_imports.get(
                    legacy_mod, []):
                raise ValueError(f"Import {module} | {name} is not allowed")

        # Check exact match in approved_imports
        if name in self.approved_imports.get(module, []):
            return super().find_class(resolved_module, name)

        # Check regex pattern match in approved_module_patterns across both
        # legacy and relocated module paths.
        for pattern in self.approved_module_patterns:
            if re.match(pattern, module) or re.match(pattern, resolved_module):
                return super().find_class(resolved_module, name)

        # If this is triggered when it shouldn't be, then the module
        # and class should be added to the approved_imports. If the class
        # is being used as part of a routine scenario, then it should be added
        # to the appropriate base classes above.
        raise ValueError(f"Import {module} | {name} is not allowed")


# these are taken from the pickle module to allow for this to be a drop in replacement
# source: https://github.com/python/cpython/blob/3.13/Lib/pickle.py
# dump and dumps are just aliases because the serucity controls are on the deserialization
# side. However they are included here so that in the future if a more secure serialization
# soliton is identified, it can be added with less impact to the rest of the application.
dump = partial(pickle.dump, protocol=pickle.HIGHEST_PROTOCOL)  # nosec B301
dumps = partial(pickle.dumps, protocol=pickle.HIGHEST_PROTOCOL)  # nosec B301


def load(file,
         *,
         fix_imports=True,
         encoding="ASCII",
         errors="strict",
         buffers=None,
         approved_imports=None,
         approved_module_patterns=None,
         disallowed_imports=None):
    return Unpickler(file,
                     fix_imports=fix_imports,
                     buffers=buffers,
                     encoding=encoding,
                     errors=errors,
                     approved_imports=approved_imports,
                     approved_module_patterns=approved_module_patterns,
                     disallowed_imports=disallowed_imports).load()


def loads(s,
          /,
          *,
          fix_imports=True,
          encoding="ASCII",
          errors="strict",
          buffers=None,
          approved_imports=None,
          approved_module_patterns=None,
          disallowed_imports=None):
    if isinstance(s, str):
        raise TypeError("Can't load pickle from unicode string")
    file = io.BytesIO(s)
    return Unpickler(file,
                     fix_imports=fix_imports,
                     buffers=buffers,
                     encoding=encoding,
                     errors=errors,
                     approved_imports=approved_imports,
                     approved_module_patterns=approved_module_patterns,
                     disallowed_imports=disallowed_imports).load()
