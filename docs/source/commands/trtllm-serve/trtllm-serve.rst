.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

trtllm-serve
============

About
-----

The ``trtllm-serve`` command starts an OpenAI compatible server that supports the following endpoints:

- ``/v1/models``
- ``/v1/completions``
- ``/v1/chat/completions``

For information about the inference endpoints, refer to the `OpenAI API Reference <https://platform.openai.com/docs/api-reference>`__.

The server also supports the following endpoints:

- ``/health``
- ``/metrics``
- ``/version``
- ``/start_profile`` (prototype)
- ``/stop_profile`` (prototype)
- ``/v1/chat/completions/render`` and ``/v1/completions/render`` (prototype, enabled with ``TRTLLM_ENABLE_RENDER_ENDPOINTS=1``)
- ``/memory_report`` (prototype; served in the memory monitor's full mode, ``TLLM_MEM_MONITOR=1`` or ``memory_monitor_config.mode: full``, when ``TRTLLM_RUNTIME_CONTROL_API_KEY`` is set and there is a single serving frontend, with requests signed like the runtime-control endpoints and without needing sleep mode; returns every rank's GPU memory report, see :doc:`../../features/memory-monitor` and :doc:`../../features/sleep-wakeup`)

The ``metrics`` endpoint provides runtime-iteration statistics such as GPU memory use and inflight-batching details. The ``start_profile`` and ``stop_profile`` endpoints control iteration-scoped profiling of the backend engine; see :ref:`runtime-profiling-endpoints` below. The render endpoints return the prompt token ids that the server would use for a request, without running the model; see :doc:`render-endpoints`.

For encoder-only models (BERT-style classifiers, reward models, text-embedding models), the ``trtllm-serve embeddings`` subcommand starts a server that exposes an OpenAI-compatible ``/v1/embeddings`` endpoint with native dynamic batching. See :doc:`Embeddings <../../features/embeddings>` for details.

For reranker models, the ``trtllm-serve rerank`` subcommand exposes ``/rerank``, ``/v1/rerank``, and Cohere-compatible ``/v2/rerank`` endpoints. See :doc:`Reranking <../../features/reranking>` for details.

Starting a Server
-----------------

The following abbreviated command syntax shows the commonly used arguments to start a server:

.. code-block:: bash

   trtllm-serve <model> [--tp_size <tp> --pp_size <pp> --ep_size <ep> --host <host> --port <port>]

For the full syntax and argument descriptions, refer to :ref:`syntax`.

.. _tool-parser-selection:

Tool-call Parser Selection
~~~~~~~~~~~~~~~~~~~~~~~~~~

Select ``--tool_parser`` to match the tool-call syntax specified by the checkpoint's
chat template. Models from different families can share a parser when they emit
the same format.

The ``qwen3_coder`` parser handles the following function/parameter format, shared
by Qwen3-Coder, Nemotron 3 Nano, Nemotron 3 Super, Nemotron 3 Ultra, and
Nemotron 3.5 Super VL:

.. code-block:: text

   <tool_call>
   <function=get_weather>
   <parameter=city>
   Taipei
   </parameter>
   </function>
   </tool_call>

The official chat templates specify this syntax and use it to serialize previous
assistant tool calls:

* `Qwen3-Coder <https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/chat_template.jinja>`__
* `Nemotron 3 Nano <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/chat_template.jinja>`__
* `Nemotron 3 Super <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/blob/main/chat_template.jinja>`__
* `Nemotron 3 Ultra <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4/blob/main/chat_template.jinja>`__
* `Nemotron 3.5 Super VL <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/main/chat_template.jinja>`__

Among these Nemotron models, ``--tool_parser auto`` selects ``qwen3_coder`` only
for Nemotron 3.5 Super VL (``nemotron_h_omni``). For Nemotron 3 Nano, Super, and
Ultra (``nemotron_h``), specify ``--tool_parser qwen3_coder`` explicitly.

The module ``tensorrt_llm/serve/parsers/tool/qwen3_coder_parser.py`` implements this
shared format. ``--reasoning_parser`` separately controls reasoning extraction;
``nemotron-v3`` and ``nano-v3`` are aliases for the same Nemotron reasoning parser.

Multiple HTTP Frontends
-----------------------

At high concurrency a single serving process is host-bound: one asyncio event loop parses every request and writes every streamed chunk, and queuing on that loop rather than GPU time starts to dominate first-token latency. ``trtllm-serve`` therefore runs **8 HTTP frontend processes** against one executor by default (``--num_serve_frontends``, beta). The launcher process owns the engine; the other frontends attach to it and share the serving port via ``SO_REUSEPORT``, so clients still see a single URL.

.. note::

   * Pass ``--num_serve_frontends 1`` (or set ``num_serve_frontends: 1`` in the ``--config`` YAML) to run a single frontend.
   * The default applies to the OpenAI HTTP server on the default executor path on a fixed port. With ``--port 0`` / ``--report_addr``, ``orchestrator_type`` (``rpc`` / ``ray``), ``enable_resource_governor``, ``--enable_sleep_mode`` or ``--enable_checkpoint_mode`` it falls back to one frontend and logs why; an explicit ``--num_serve_frontends`` greater than 1 fails instead. ``--grpc`` also keeps one frontend unless ``--num_serve_frontends`` is given (only ``--grpc-protocol openengine`` supports more).
   * Each request is handled entirely by the frontend that accepted its connection. Server-wide state lives in the launcher: the other frontends forward ``/metrics``, ``/kv_cache_events``, profiling and the Anthropic batches API to it, and ``/prometheus/metrics`` covers every frontend. Per-process state is not shared: the stateful Responses API store (``store`` / ``previous_response_id``) is disabled, ``/health`` checks the frontend that answered as well as shared startup readiness when affinity is enabled, and each frontend writes its own per-request perf metrics file.
   * Attached HTTP frontends accept requests only after the launcher answers ``/health`` (any HTTP status, so authentication middleware does not block startup), and exit if the launcher exits first. ``TLLM_FRONTEND_READY_TIMEOUT`` (300 seconds by default) bounds each launcher-owned wait for the attached frontends to initialize and, with frontend affinity enabled, for all their ports to listen. With affinity enabled, ``/health`` does not report 200 on any frontend until this wait completes, for static disaggregated configurations as well as disaggregated-cluster registration. It does not impose a separate deadline on an attached frontend waiting for the launcher. After startup, an attached frontend shuts down if the launcher's ``/health`` fails three consecutive checks after it has once returned 200.
   * During serving, forwarding has a 120-second timeout. A forwarding timeout returns HTTP 504 with ``x-should-retry: false``, but the request may still execute; this is not cancellation or an exactly-once guarantee. Clients that ignore the header or retry manually can repeat an operation. A late ``/kv_cache_events`` or ``/metrics`` call can consume data without delivering it to the caller.
   * ``SO_REUSEPORT`` would also let a second server of the same user join the port and take part of its traffic, so the launcher refuses a port that another server already uses.
   * Every extra frontend is a full Python process that imports TensorRT LLM and loads the tokenizer, so budget host memory accordingly.

.. _bounding-the-graceful-stop:

Bounding the Graceful Stop
--------------------------

A server can still have request handlers running when it is told to stop, for example when a benchmark client leaves while its last requests are in flight. By default the OpenAI HTTP server waits for every one of them. The prototype setting ``serve_graceful_shutdown_timeout_s: N`` in the ``--config`` YAML bounds that wait: after a shutdown signal, the server waits at most ``N`` seconds for running request handlers (uvicorn's ``timeout_graceful_shutdown``), then cancels them and shuts down as usual. It is off by default.

.. note::

   * It applies to the LLM, embedding and multimodal-encoder servers of ``trtllm-serve``, in every frontend process.
   * The gRPC servers (``--grpc``) and the VisualGen server do not use it, and the disaggregated router keeps its own ``--request_timeout`` for the requests it forwards.

Inference Endpoints
-------------------

After you start the server, you can send inference requests through completions API, Chat API and Responses API, which are compatible with corresponding OpenAI APIs. We use `TinyLlama-1.1B-Chat-v1.0 <https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0>`_ for examples in the following sections.

Request Body Limit
~~~~~~~~~~~~~~~~~~

The HTTP servers of ``trtllm-serve`` apply a request body limit. The limit covers the inference servers of every role, VisualGen, multimodal encoder and embedding servers included, and the disaggregated frontend. A body whose ``Content-Length`` is over the limit gets HTTP 413 before the server passes any of it on. A body sent in chunks is counted as the server reads it. Once the count passes the limit, the server answers 413 and discards the rest of the body. Middleware given with ``--middleware`` runs before the limit, so one that reads the body reads all of it. A route that does not use its body, such as ``/health``, never reads it, so the body is not counted. The refusal is an OpenAI error with type ``RequestTooLargeError``, or an Anthropic ``request_too_large`` error under ``/v1/messages``. The disaggregated frontend relays a server's refusal in the same form. A refusal after a streamed response has started ends the stream instead. The stream then ends with an Anthropic ``request_too_large`` error event, or a Responses ``error`` event with code ``request_too_large``. A streamed Responses request also gets HTTP 200 when the refusal comes while the frontend reads the relayed stream. That error event can then be the first event. A refusal that comes before the relayed stream starts, such as the context server's, is an HTTP 413. ``/v1/decisions`` and ``/v1/systemone`` keep their own 32 MiB limit and error formats.

The request body limit follows the per-request embeddings limits: ``TRTLLM_MM_EMBEDS_MAX_BYTES`` for image and video embeddings, and ``TRTLLM_PROMPT_EMBEDS_MAX_BYTES`` when the server accepts prompt embeddings. It is 3/2 of these limits, which covers their base64 encoding, plus 64 MiB for the rest of the request. With the default limits, the request body limit is 448 MiB, or 472 MiB with ``--enable_prompt_embeds``. Raising an embeddings limit raises the request body limit with it, and lowering one lowers it. A VisualGen server's limit is a fixed 448 MiB, which admits its largest image edit request. Text, inline media, media uploads and JSON escapes (such as ``\/`` in base64) can take more than these allowances. Such a request can be refused even within the embeddings and media limits. The disaggregated frontend refuses prompt embeddings, so it counts only ``TRTLLM_MM_EMBEDS_MAX_BYTES``, read from its own environment. Set the same limits on the frontend and on every context and generation server. Generation servers also receive the prompt token IDs and the context handoff. These additions can take a request close to the limit over it after the context phase. The disaggregated coordinator limits bodies to 16 MiB and refuses with a MessagePack error body.

The request body limit bounds one request, not the memory of many concurrent large requests. Deployments that take requests from untrusted clients should limit concurrent connections, for example in a reverse proxy in front of the server.

Chat API
~~~~~~~~

You can query Chat API with any http clients, a typical example is OpenAI Python client:

.. literalinclude:: ../../../../examples/serve/openai_chat_client.py
    :language: python
    :linenos:

Another example uses ``curl``:

.. literalinclude:: ../../../../examples/serve/curl_chat_client.sh
    :language: bash
    :linenos:

Completions API
~~~~~~~~~~~~~~~

You can query Completions API with any http clients, a typical example is OpenAI Python client:

.. literalinclude:: ../../../../examples/serve/openai_completion_client.py
    :language: python
    :linenos:

Another example uses ``curl``:

.. literalinclude:: ../../../../examples/serve/curl_completion_client.sh
    :language: bash
    :linenos:

Responses API
~~~~~~~~~~~~~~~

You can query Responses API with any http clients, a typical example is OpenAI Python client:

.. literalinclude:: ../../../../examples/serve/openai_responses_client.py
    :language: python
    :linenos:

Another example uses ``curl``:

.. literalinclude:: ../../../../examples/serve/curl_responses_client.sh
    :language: bash
    :linenos:

Precomputed Prompt Embeddings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A server started with ``--enable_prompt_embeds`` accepts precomputed input embeddings in place of prompt tokens, on decoder models that support ``prompt_embeds`` in ``LLM.generate`` (see :doc:`Prompt Embeddings <../../features/prompt-embeds>`). A payload is the base64 encoding of ``torch.save`` applied to one ``[num_tokens, hidden_size]`` float16, bfloat16 or float32 tensor whose rows equal the output of the model's input embedding module. The server never unpickles a payload: it accepts only an uncompressed, little-endian ``torch.save`` archive of one tensor, builds the tensor from its checked fields, and limits the decoded bytes of one request to ``TRTLLM_PROMPT_EMBEDS_MAX_BYTES`` (default 16 MiB, read when the server starts). The frontend process that receives a request parses its JSON body and decodes the payload, which competes with that frontend's other streams for the Python GIL: at the default 8 frontends a 16 MiB payload keeps the frontend's event loop responsive, while 64 MiB stalls it for over 100 ms about twice per request and adds about 40 ms to the p99 inter-token latency of every stream. With ``--num_serve_frontends 1``, keep the limit at 8 MiB or less. ``torch.save`` of a slice or view writes its whole underlying storage, and the request is charged for all of it; send ``embeds.contiguous().clone()``. Embedding positions are scheduled as token id 0, so they count toward repetition, presence and frequency penalties. Enable the flag only for trusted clients.

The Completions API takes ``prompt_embeds`` as one payload or a list of payloads. Each payload is a whole prompt, and these prompts are served before any ``prompt`` entries of the same request; an empty ``prompt`` (``""``) counts as none. The server adds no special tokens (such as BOS) to a payload, so include their rows if the model needs them. ``echo`` and ``truncate_prompt_tokens`` are not supported with ``prompt_embeds``:

.. code-block:: python

    import base64, io, torch

    buf = io.BytesIO()
    torch.save(embeds, buf)  # [num_tokens, hidden_size]
    client.completions.create(model=model, prompt=None, max_tokens=32,
                              extra_body={"prompt_embeds": base64.b64encode(buf.getvalue()).decode()})

The Chat API takes a ``prompt_embeds`` content part. The chat template renders the message as usual and the part's rows take the place where the part appears; text parts of the same message are joined with newlines, as they are without embeddings. Text after a part is tokenized as it reads mid-prompt, while text before a part is tokenized on its own, so a template that ends that text with a space (``[INST] `` in Mistral and Llama 2 templates) gives the space its own token before the part's rows, as vLLM does:

.. code-block:: json

    {"role": "user", "content": [
        {"type": "text", "text": "Summarize:"},
        {"type": "prompt_embeds", "prompt_embeds": {"data": "{embeddings_base64}"}}
    ]}

The part also accepts the payload at the top level, ``{"type": "prompt_embeds", "data": "{embeddings_base64}"}``, as vLLM's chat API sends it.

Chat requests with ``prompt_embeds`` parts cannot also carry multimodal parts, ``prompt_token_ids``, ``truncate_prompt_tokens``, ``echo`` or ``mm_processor_kwargs``, and all parts of one request must share one dtype. Parts are refused on harmony (gpt-oss) models, on models whose chat renderer returns token ids, and on models that process prompts through their own input processor rather than the text tokenizer (vision-language and natively multimodal checkpoints); send those embeddings to ``/v1/completions``. The render endpoints and ``/v1/responses`` do not accept ``prompt_embeds``, and disaggregated serving refuses it on both APIs.


More openai compatible examples can be found in the `compatibility examples <https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/serve/compatibility>`_ directory.

Multimodal Serving
~~~~~~~~~~~~~~~~~~

For multimodal models, you need to create a configuration file and start the server with additional options due to the following limitations:

* TRT-LLM multimodal is currently not compatible with ``kv_cache_reuse``
* Multimodal models require ``chat_template``, so only the Chat API and the Responses API are supported

To set up multimodal models:

First, create a configuration file:

.. code-block:: bash

   cat >./config.yml<<EOF
   kv_cache_config:
       enable_block_reuse: false
   EOF

Then, start the server with the configuration file:

.. code-block:: bash

   trtllm-serve Qwen/Qwen2-VL-7B-Instruct \
       --config ./config.yml

For Cosmos3 Reasoner text, image and video requests, see the `Cosmos3 Reasoner serving examples <https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/models/core/cosmos3>`_. Start with ``trtllm-serve <model>`` without VisualGen flags. For static-FP8 Nano and Super checkpoints, include the root ``hf_quant_config.json`` alongside the checkpoint weights.

Multimodal Chat API
~~~~~~~~~~~~~~~~~~~

You can query the Chat Completions API with any HTTP client. A typical example uses the OpenAI Python client:

.. literalinclude:: ../../../../examples/serve/openai_chat_client_for_multimodal.py
    :language: python
    :linenos:

Another example uses ``curl``:

.. literalinclude:: ../../../../examples/serve/curl_chat_client_for_multimodal.sh
    :language: bash
    :linenos:

Multimodal Responses API
~~~~~~~~~~~~~~~~~~~~~~~~

The Responses API takes an image as an ``input_image`` content part whose ``image_url`` is the image URL or a base64 data URL:

.. code-block:: json

   {"role": "user", "content": [
       {"type": "input_text", "text": "What's in this image?"},
       {"type": "input_image", "image_url": "data:image/jpeg;base64,{image_base64}"}
   ]}

Images referenced by ``file_id`` and ``input_file`` content are not supported; a request that carries them is rejected with a 400 error.

The ``image_embeds`` and ``video_embeds`` parts described below are accepted in Responses input as well, unchanged.

Multimodal Modality Coverage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TRT-LLM multimodal supports the following modalities and data types (depending on the model):

**Text**

* No type specified:

  .. code-block:: json

     {"role": "user", "content": "What's the capital of South Korea?"}

* Explicit "text" type:

  .. code-block:: json

     {"role": "user", "content": [{"type": "text", "text": "What's the capital of South Korea?"}]}

**Image**

* Using "image_url" with URL:

  .. code-block:: json

     {"role": "user", "content": [
         {"type": "text", "text": "What's in this image?"},
         {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
     ]}

* Using "image_url" with base64-encoded data:

  .. code-block:: json

     {"role": "user", "content": [
         {"type": "text", "text": "What's in this image?"},
         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,{image_base64}"}}
     ]}

.. note::
   Media URLs may be ``http(s)`` URLs or base64 ``data:`` URLs. A ``file://``
   URI or a bare filesystem path is read from the server's own filesystem, so it
   is refused unless the server is started with
   ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR=<directory>``; then only regular files whose
   resolved path is inside that directory are read. This applies to
   ``image_url``, ``video_url`` and ``audio_url`` parts. A deployment whose
   clients send local paths today must set the variable to the directory
   that holds those files. VisualGen references sent with ``format='path'``
   follow the same variable.

.. note::
   To convert images to base64-encoded format, use the utility function
   :func:`tensorrt_llm.utils.load_base64_image`. Refer to the
   `load_base64_image utility <https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/utils/load_base64_image.py>`__
   for implementation details.

**Image embeddings**

It is also possible to directly provide the image embeddings to use by the multimodal
model.

* Using "image_embeds" with base64-encoded data:

  .. code-block:: json

     {"role": "user", "content": [
         {"type": "text", "text": "What's in this image?"},
         {"type": "image_embeds", "image_embeds": {"data": "{image_embeddings_base64}", "image_grid_thw": [1, 68, 120]}}
     ]}

.. note::
   The contents of `image_embeddings_base64` can be generated by base64-encoding
   the result of serializing a tensor via `torch.save`.
   `image_grid_thw` is the image's grid `[1, h, w]` from the model's image
   processor (here a 1920x1080 image for Qwen3-VL). Models that use mRoPE, such as
   Qwen2.5-VL and Qwen3-VL, need it; LLaVA-NeXT ignores it. For Qwen2.5-VL and
   Qwen3-VL, an image handle from a TRT-LLM standalone encoder already has this
   grid as `metadata["image_grid_thw"]`.

**Video**

* Using "video_url":

  .. code-block:: json

     {"role": "user", "content": [
         {"type": "text", "text": "What's in this video?"},
         {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
     ]}

**Video embeddings**

Qwen2.5-VL, Qwen3-VL and Qwen3.5 also take precomputed video embeddings, with
the video's grid and timing.

* Using "video_embeds" with base64-encoded data (Qwen3-VL timing):

  .. code-block:: json

     {"role": "user", "content": [
         {"type": "text", "text": "What happens in this video?"},
         {"type": "video_embeds", "video_embeds": {"data": "{video_embeddings_base64}", "video_grid_thw": [4, 34, 60], "fps": 2.0, "frames_indices": [0, 1, 2, 3, 4, 5, 6, 7]}}
     ]}

* The same part for Qwen2.5-VL, which takes ``second_per_grid_ts`` instead:

  .. code-block:: json

     {"type": "video_embeds", "video_embeds": {"data": "{video_embeddings_base64}", "video_grid_thw": [4, 34, 60], "second_per_grid_ts": 1.0}}

.. note::
   `data` is a base64 `torch.save` float tensor of shape `[rows, width]`, and
   `video_grid_thw` is the video's grid `[t, h, w]` from the model's video
   processor. `width` is the text model's `hidden_size` for Qwen2.5-VL and
   Qwen3.5; for Qwen3-VL it is `hidden_size * (1 + len(deepstack_visual_indexes))`,
   with the deepstack levels after the main embedding, as the TRT-LLM vision
   encoder emits them. Image embeddings use the same width. Qwen3-VL and
   Qwen3.5 take either `video_timestamps` (one per temporal patch) or `fps`
   with `frames_indices`, where `fps` is the source frame rate the indices
   count in; Qwen2.5-VL takes only `second_per_grid_ts`. Other keys are
   rejected, and a key sent as `null` counts as absent.

.. note::
   The embedding parts of one request share a byte limit,
   ``TRTLLM_MM_EMBEDS_MAX_BYTES`` (default 256 MiB). Every server built on
   ``OpenAIServer`` reads it at startup, embedding servers included, so a
   bad value stops the launch. The standalone VisualGen server ignores it and
   keeps its 448 MiB request body limit. The ``trtllm-serve
   disaggregated`` frontend reads it at startup to set its HTTP request body
   limit. The ``--grpc`` servers do not read it. Like
   ``TRTLLM_PROMPT_EMBEDS_MAX_BYTES``, it counts
   decoded bytes. The server checks the base64 length, less an allowance for
   line breaks, before it decodes anything. Then it counts each decoded
   payload again. The limit applies to ``image_embeds`` and ``video_embeds``
   alike. It counts every embeddings part of the request, resent conversation
   history included. Each part counts as at least 64 KiB, so the default
   limit admits at most 4,096 embeddings parts per request. For scale, take
   15 seconds of video at 4 fps on a Qwen3.5 model with hidden size 5120.
   Assume the ``[4, 34, 60]`` grid of the example above for each 8 frames.
   That is 510 rows per temporal patch, or 15,300 bfloat16 rows: 149 MiB
   decoded and 199 MiB of base64. The default admits one such clip per
   request.
   Unlike ``prompt_embeds``, these parts need no server flag. Only the byte
   limit and the value bound below apply to them, and neither makes them
   safe from untrusted clients. Image and video embeddings take float16,
   bfloat16 or float32 tensors; cast float64 embeddings before sending them.
   Tensors holding NaN, Inf or values outside +-1024 are rejected. The bound
   catches malformed input. On a model
   served in float16, rows crafted within the bound can still overflow. The
   server then fails that request with a non-finite logits error, and the
   other requests continue. Completions and non-streaming chat return the
   error; a streamed chat request ends without an error event.
   GLM-5.3-Flash-NVFP4 with MTP is an exception when the server logs that
   the glm5_next tp4 target does not run the deployment: the overflow also
   reaches the other prompts prefilled in the same step, so those requests
   fail too. Under one-model speculative decoding, the server checks the
   final hidden states instead of the logits. It does not see an overflow
   that starts later, in the LM head or in a final norm or collapse (for
   example in DeepSeek-V4, Qwen4-Exp and Step3.7). Such a request can return
   incorrect text without an error. To refuse embeddings parts from
   untrusted clients, drop them at a gateway, or set
   ``TRTLLM_MM_EMBEDS_MAX_BYTES=1`` on every server of the deployment, which
   refuses every embeddings part with a 400.
   It also lowers the request body limit (`Request Body Limit`_) to 64 MiB,
   or 88 MiB with ``--enable_prompt_embeds``. Without prompt embeddings, a
   request with more than about 48 MiB of inline media then gets a 413.
   VisualGen servers keep 448 MiB.

**Audio**

* Using "audio_url":

  .. code-block:: json

     {"role": "user", "content": [
         {"type": "text", "text": "What's in this audio?"},
         {"type": "audio_url", "audio_url": {"url": "https://example.com/audio.mp3"}}
     ]}



Visual Generation Serving
~~~~~~~~~~~~~~~~~~~~~~~~~

``trtllm-serve`` supports diffusion-based visual generation models (FLUX.1, FLUX.2, Wan2.1, Wan2.2) for image and video generation. When a diffusion model directory is provided (detected by the presence of ``model_index.json``), the server automatically launches in visual generation mode with dedicated endpoints.

.. note::
   VisualGen is in **beta** stage. APIs, supported models, and optimization options are actively evolving and may change in future releases.

.. code-block:: bash

   # Video generation (Wan)
   trtllm-serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
       --visual_gen_args config.yml

   # Image generation (FLUX)
   trtllm-serve black-forest-labs/FLUX.2-dev \
       --visual_gen_args config.yml

   # Video generation (Cosmos3 hybrid checkpoint)
   trtllm-serve nvidia/Cosmos3-Nano \
       --enable_visual_gen

For checkpoints that support both LLM and Visual Generation, such as Cosmos3, pass ``--enable_visual_gen`` to select the VisualGen runtime when ``--visual_gen_args`` is not specified. The ``--visual_gen_args`` flag accepts a YAML file that configures quantization, parallelism, and TeaCache. Available visual generation endpoints include ``/v1/images/generations``, ``/v1/videos``, ``/v1/videos/sync`` (with ``/v1/videos/generations`` kept as a deprecated alias), and video management APIs.

For full details, see the :doc:`../../models/visual-generation.md` feature documentation. Example client scripts are available in the `examples/visual_gen/serve/ <https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/visual_gen/serve>`_ directory.

Render Endpoints
----------------

The render endpoints accept the same request body as ``/v1/chat/completions`` and ``/v1/completions`` and return the
prompt token ids that a ``trtllm-serve`` server would build from it, including its chat template, tool and reasoning
handling, and tokenization. They do not run the model. The response is a *rendered request*: the ``token_ids`` plus
the original request body.

Typical uses:

- **Routing.** A KV-cache-aware router or gateway, such as Dynamo's endpoint picker, calls a render endpoint to get
  exactly the token ids the server will see. It hashes them to find the server with the longest cached prefix, then
  forwards the original request to that server.
- **Skipping rendering on the server.** A client can send the ids to a server's chat or completions endpoint, so the
  server does not apply the chat template and tokenize again.

The render endpoints are a prototype and are not registered with ``trtllm-serve`` by default. Set
``TRTLLM_ENABLE_RENDER_ENDPOINTS=1`` to register them on a ``trtllm-serve`` server, or run the standalone, CPU-only
``trtllm-render`` next to your servers. See :doc:`render-endpoints` for the response format and for how to send a
rendered request to the chat and completions endpoints.

Multi-node Serving with Slurm
-----------------------------

You can deploy `DeepSeek-V3 <https://huggingface.co/deepseek-ai/DeepSeek-V3>`_ model across two nodes with Slurm and ``trtllm-serve``

.. code-block:: bash

    echo -e "enable_attention_dp: true\npytorch_backend_config:\n  enable_overlap_scheduler: true" > config.yml

    srun -N 2 -w [NODES] \
        --output=benchmark_2node.log \
        --ntasks 16 --ntasks-per-node=8 \
        --mpi=pmix --gres=gpu:8 \
        --container-image=<CONTAINER_IMG> \
        --container-mounts=/workspace:/workspace \
        --container-workdir /workspace \
        bash -c "trtllm-llmapi-launch trtllm-serve deepseek-ai/DeepSeek-V3 --max_batch_size 161 --max_num_tokens 1160 --tp_size 16 --ep_size 4 --kv_cache_free_gpu_memory_fraction 0.95 --config ./config.yml"

See `the source code <https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/llmapi/trtllm-llmapi-launch>`_ of ``trtllm-llmapi-launch`` for more details.

Metrics Endpoint
----------------

.. note::

   The metrics endpoint is in beta. Some fields, such as CPU memory usage, are not yet available.

   Enabling ``enable_iter_perf_stats`` in the PyTorch backend can slightly impact performance, depending on the serving configuration. Setting ``iter_perf_stats_interval: N`` builds the statistics only every N iterations, which reduces this overhead.

The ``/metrics`` endpoint provides runtime iteration statistics such as GPU memory usage and KV cache details.
``gpuMemUsage`` reports device-wide GPU memory in use (total minus free), refreshed at most once every 2 seconds, so it can lag the row's iteration by up to 2 seconds and may miss brief memory spikes that start and end between reads.

For the default PyTorch backend, iteration statistics logging is enabled by setting the ``enable_iter_perf_stats`` field in a YAML file:

.. code-block:: yaml

   # extra_llm_config.yaml
   enable_iter_perf_stats: true

Start the server and specify the ``--config`` argument with the path to the YAML file:

.. code-block:: bash

   trtllm-serve "TinyLlama/TinyLlama-1.1B-Chat-v1.0" --config config.yaml

After sending at least one inference request to the server, you can fetch runtime iteration statistics by polling the ``/metrics`` endpoint.
Since the statistics are stored in an internal queue and removed once retrieved, it's recommended to poll the endpoint shortly after each request and store the results if needed.
Each statistic is returned to only one caller, so poll the endpoint from a single client: when several clients poll at once, one of them may receive an empty list.

.. code-block:: bash

   curl -X GET http://localhost:8000/metrics

Example output:

.. code-block:: json

    [
        {
            "gpuMemUsage": 76665782272,
            "iter": 154,
            "iterLatencyMS": 7.00688362121582,
            "kvCacheStats": {
                "allocNewBlocks": 3126,
                "allocTotalBlocks": 3126,
                "cacheHitRate": 0.00128,
                "freeNumBlocks": 101253,
                "maxNumBlocks": 101256,
                "missedBlocks": 3121,
                "reusedBlocks": 4,
                "tokensPerBlock": 32,
                "usedNumBlocks": 3
            },
            "numActiveRequests": 1
            ...
        }
    ]

Queue statistics
~~~~~~~~~~~~~~~~

``numQueuedRequests`` and the ``numQueued*`` fields of ``inflightBatchingStats``
report the requests that the row's iteration did not schedule:

- ``numQueuedContextRequests`` and ``numQueuedCtxTokens``: requests with prompt
  tokens still to prefill, and the number of those tokens. A request that is not
  admitted yet counts its whole prompt; an admitted request counts its remaining
  context tokens.
- ``numQueuedGenRequests`` and ``numQueuedGenKvTokens``: generation-only requests
  of disaggregated serving that have not started generating, and their context
  lengths in tokens.
- ``numQueuedRequests``: ``numQueuedContextRequests + numQueuedGenRequests``.

The counts cover the request queue, the waiting queue that holds requests until
they are admitted, and admitted requests that are not scheduled yet. Each request
is counted once. Cancelled requests and the requests that the iteration scheduled
or paused are not counted.

Records without a forward pass
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A row with ``"isQueueSnapshot": true`` belongs to a record that the engine took
without running a forward pass. It reports the queues at that time; its
``iterLatencyMS`` and step timings are ``0`` and are not measurements. Rows of
measured iterations do not have the key. There are two kinds of such records:

- Idle heartbeat: while the engine has no work, it exports one record per second.
  A heartbeat that has not been retrieved is replaced by the next one.
- Queue snapshot: when an iteration schedules nothing while requests are queued,
  the engine exports the queued counts. An unchanged snapshot is exported at most
  once per second.

``gpuMemUsage`` in such a record repeats the value that the engine read last, at
startup or for its latest measured iteration. The engine does not query the
device for these records, so the value stays the same until the next measured
iteration.

The record that the engine exports at startup, before any request, also has
``iterLatencyMS`` ``0`` and is not marked.

The Prometheus collector applies a marked row like any other row;
``iteration_latency_seconds``, for example, becomes ``0``.

Attention-DP statistics
~~~~~~~~~~~~~~~~~~~~~~~

With attention data parallelism enabled, ``attentionDpRank`` identifies the rank
that produced each row's scheduled-work and KV-cache measurements. KV snapshots
are captured with the corresponding iteration and include that rank's capacity,
occupancy, allocation and reuse counters, and cache hit rate. An idle rank can
retain cached blocks even when it schedules no requests. If a rank did not
measure KV statistics for an iteration, its JSON row has ``kvCacheStats: null``;
absence does not mean an empty cache. ``TLLM_METRICS_ALL_RANKS`` is not required for this
attention-DP fanout.

Each row's queued counts are those of its rank. Requests in the request queue and
the waiting queue are not assigned to a rank yet; rank 0's row reports them
together with rank 0's own admitted requests. The other rows report the requests
assigned to their rank that are not scheduled yet. The rows of one record share
``iter`` and ``timestamp``, and the sum of their queued counts is the backlog of
the whole engine. An idle heartbeat has one row per rank. A queue snapshot has
rows only for the ranks with scheduled or queued work. ``isQueueSnapshot`` and the
timings are rank 0's and are the same on every row of a record.

The shared Prometheus collector uses ``dp_rank`` on KV-cache and rank-local
inflight-batching metrics. It takes the rank from ``attentionDpRank``, falls back
to ``rank`` for all-rank statistics, and uses ``"0"`` for rows without either
field. These metric families also have ``dp_rank="0"`` in single-rank serving.
Request metrics and configuration-info metrics retain their existing labels.

KV gauges retain each rank's last measurement until another measured snapshot
arrives. Used-block counts, utilization, and cache-hit rate can remain stale
throughout periods without fresh snapshots, including idle periods. Zero
scheduled requests alone does not imply a missing KV measurement.

Cumulative reused/missed-block counters keep independent baselines per rank
across absent snapshots. Rows must arrive in producer order for each rank; interleaving
different ranks is supported. A decrease in a rank's cumulative counter emits a
warning and updates the baseline without incrementing the counter. This does not
make stale or reordered rows safe. Repeated cumulative values add no work.
Per-iteration delta counters are incremented directly and must be delivered once
per iteration.

Top-level request counts, queue, memory, iteration latency, batch configuration,
average decoded tokens, and speculative-decoding measurements remain owned by
rank 0 in the collector. They are not sums of rank-local measurements:
``num_requests_waiting`` is rank 0's ``numQueuedRequests``, the requests not
assigned to a rank yet plus rank 0's own backlog, without the backlog of the
other ranks. The separate ``kvCacheIterationStats`` deltas retain their producer
ownership and are attached only to rank 0 by attention-DP fanout.

When updating dashboards, retain ``dp_rank`` to inspect individual ranks or
aggregate it explicitly. Used/free block counts can be summed across ranks;
the maximum utilization identifies the fullest rank. Do not sum utilization or
cache-hit ratios, or multiply rank-0-owned metrics by the number of ranks.

Speculative decoding counters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``trtllm_spec_decode_num_drafts_total`` counts request verification rounds that
contain draft tokens. Together with ``trtllm_spec_decode_num_accepted_tokens_total``,
it gives a round-weighted acceptance length, including the final target-model
token. Use identical selectors for both counters and evaluate the ratio only
when the verification-round rate is positive:

.. code-block:: text

   (
     1 + sum(rate(trtllm_spec_decode_num_accepted_tokens_total[5m]))
       / sum(rate(trtllm_spec_decode_num_drafts_total[5m]))
   )
   and (sum(rate(trtllm_spec_decode_num_drafts_total[5m])) > 0)

The draft-token, accepted-token, and verification-round counter series appear
on the first non-null rank-0 ``specDecodingStats`` report. An empty or zero-count
report initializes all three at zero, so an interval containing only rejected
drafts has a zero accepted-token numerator and acceptance length 1. Deployments
that never report speculative statistics do not expose these counter series.

With attention DP, the Prometheus collector updates these three counters from
rank 0's speculative statistics. The totals and the acceptance-length ratio
therefore describe rank 0's requests.

.. _runtime-profiling-endpoints:

Runtime Profiling Endpoints
---------------------------

.. note::

   The ``/start_profile`` and ``/stop_profile`` endpoints are **prototype** and only apply to the default PyTorch backend (``PyExecutor``). APIs, parameters, and behaviour may change in future releases.

The server exposes two HTTP endpoints that control iteration-scoped profiling of the backend engine at runtime, without restarting ``trtllm-serve`` and without setting ``TLLM_PROFILE_START_STOP`` / ``TLLM_TORCH_PROFILE_TRACE``. Under TP/PP > 1, both endpoints broadcast the window to every rank, so each rank writes its own chrome trace (distinguished by a ``rank-<N>`` suffix in the filename) and all ranks profile the same iterations in lockstep.

POST /start_profile
~~~~~~~~~~~~~~~~~~~

Start a profile window. All fields in the JSON body are optional.

.. list-table::
   :header-rows: 1
   :widths: 18 15 50

   * - Field
     - Type
     - Description
   * - ``output_dir``
     - string
     - Directory where chrome traces are written. Defaults to ``$TLLM_TORCH_PROFILER_DIR`` if set, otherwise a temporary directory. One trace file per rank is written as ``trtllm-trace-<profile_id>-rank-<N>.json``; ``<profile_id>`` is a timestamp + short uuid so successive cycles don't collide.
       Without runtime-control request signing, an explicit path requires a nonempty ``TLLM_TORCH_PROFILER_DIR``, must be written under ``TLLM_TORCH_PROFILER_DIR`` or its real path, and must resolve within it (relative paths resolve from ``TLLM_TORCH_PROFILER_DIR``; the server forwards the configured-root spelling so each rank resolves ``TLLM_TORCH_PROFILER_DIR`` through its own mounts). Signed requests may specify any server-side path (signed relative paths resolve from the worker's current working directory).
   * - ``num_steps``
     - int
     - Number of engine iterations to capture. When set, the engine stops the window automatically and you do not need to call ``/stop_profile``. When omitted, profiling runs until ``/stop_profile`` is called.
   * - ``start_step``
     - int (default ``0``)
     - Iterations to skip after the call before profiling starts. Use to exclude warmup-like transients from the capture.
   * - ``activities``
     - list of string
     - Non-empty subset of ``["CPU", "GPU", "CUDA", "MEM", "CUDA_PROFILER"]`` (case-insensitive, default ``["CPU", "GPU"]``). ``MEM`` enables memory profiling and defaults to ``CPU`` and ``GPU`` when no torch activity is selected. When ``["CUDA_PROFILER"]`` is specified by itself, ``torch.profiler`` is not started and only ``cudaProfilerStart`` / ``cudaProfilerStop`` are called — this composes cleanly with ``nsys profile -c cudaProfilerApi``.
   * - ``with_stack``
     - bool (default ``false``)
     - Record source stack traces.
   * - ``record_shapes``
     - bool (default ``true``)
     - Record operator input shapes.
   * - ``profile_memory``
     - bool (default ``false``)
     - Track tensor memory allocations.
   * - ``profile_prefix``
     - string (optional)
     - Prefix prepended to each trace filename (``<profile_prefix>-trtllm-trace-<profile_id>-rank-<N>.json``). Must be non-empty without path separators (``/``, ``\``), ``..``, or NUL bytes, and the trace basename must fit within 240 UTF-8 bytes.

Response: ``200`` with ``{"message": "Profiling started"}`` on success. Invalid parameters or an unsigned request with an explicit ``output_dir`` outside the configured root (or without a configured root) return ``400``. ``409`` with ``{"success": false, "message": ...}`` if a profile window is already active or pending (the backend does not silently queue a second window). ``501`` when the frontend or executor explicitly rejects profiling as unsupported (for example, an external ``trtllm.engine.v1`` gRPC frontend), ``504`` if waiting for the worker acknowledgment times out, and ``500`` on other backend failures.

POST /stop_profile
~~~~~~~~~~~~~~~~~~

Stop an in-progress or pending profile window. Takes no body. When stopping an active ``torch.profiler`` window, the call blocks until ``export_chrome_trace()`` finishes on the backend thread so the chrome trace is on disk when ``200`` returns (cancelling a pending window before ``start_step`` or stopping a ``CUDA_PROFILER``-only window also returns ``200`` without writing a chrome trace). Call this only if ``/start_profile`` was invoked without ``num_steps``; otherwise the window self-terminates.

Response: ``200`` with ``{"message": "Profiling stopped"}`` on success. Returns ``400`` with ``{"error": ...}`` on invalid request, ``501`` when the frontend or executor explicitly rejects profiling as unsupported (for example, an external ``trtllm.engine.v1`` gRPC frontend), ``504`` with ``{"error": ...}`` if the profile window does not finish before the stop timeout (the trace may still be written), and ``500`` with ``{"error": ...}`` on backend or trace export failures.

Example
~~~~~~~

.. code-block:: bash

   # Start a 30-iteration window on a server launched with TLLM_TORCH_PROFILER_DIR=/tmp/traces.
   curl -s -X POST http://127.0.0.1:8000/start_profile \
       -H "Content-Type: application/json" \
       -d '{"num_steps": 30}'

   # ... drive load via /v1/completions or /v1/chat/completions ...

   # If you started the window without num_steps, stop it:
   curl -s -X POST http://127.0.0.1:8000/stop_profile

   # Inspect the resulting chrome traces.
   ls /tmp/traces/
   # trtllm-trace-1778480665-7993d824-rank-0.json
   # trtllm-trace-1778480665-7993d824-rank-1.json   (TP=2)

Open the trace files in `ui.perfetto.dev <https://ui.perfetto.dev/>`_ or ``chrome://tracing``. Each captured iteration is wrapped in a ``step[EXTEND bs=N toks=M]`` or ``step[DECODE bs=N]`` user-annotation scope.

With the overlap scheduler enabled, sampling for an iteration runs after the previous batch is updated, so it cannot share the forward scope. That region is emitted as a separate ``step[...] sample`` scope. Only the bare ``step[...]`` labels mark iteration boundaries; ignore the ``sample``-suffixed ones when counting iterations.

For a full benchmarking + profiling workflow (including multi-cycle capture under steady-state load), see :doc:`run-benchmark-with-trtllm-serve`.

.. _configuring-with-yaml-files:

Configuring with YAML Files and ``--set``
------------------------------------------

Pass a YAML file with ``--config``. Explicit CLI flags override conflicting
YAML values; otherwise, YAML values override the defaults.

.. include:: ../../_includes/note_sections.rst
   :start-after: .. start-note-config-flag-alias
   :end-before: .. end-note-config-flag-alias

The file configures
`tensorrt_llm.llmapi.LlmArgs <https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs>`_.
For example, set a top-level field as follows:

.. code-block:: yaml

   max_batch_size: 8

Use YAML mappings for nested fields:

.. code-block:: yaml

   moe_config:
       backend: CUTLASS

Use repeatable ``--set PATH=YAML_VALUE`` options to override individual fields.
Paths use exact, case-sensitive ``LlmArgs`` field names and dots for nesting:

.. code-block:: bash

   trtllm-serve MODEL \
       --config base.yaml \
       --video_pruning_rate 0.4 \
       --set multimodal_config.video_pruning_rate=0.6 \
       --set 'cuda_graph_config.batch_sizes=[1, 2, 4]'

Precedence is fixed, regardless of command-line order:

.. code-block:: text

   LlmArgs defaults < --config < dedicated CLI flags < --set

Values use YAML syntax and support ``null``, booleans, finite numbers, strings,
lists, and string-keyed mappings. Quote arguments containing spaces or shell
characters. An assignment replaces exactly the addressed value; assigning a
mapping or list replaces it entirely. The last duplicate path wins, while
conflicting parent and child paths are rejected.

``--set`` supports public, YAML-serializable fields in ``TorchLlmArgs``, with
the following exceptions:

* ``model`` and ``backend``: use ``MODEL`` and ``--backend``.
* ``telemetry_config``: use ``--telemetry`` or ``--no-telemetry``.
* ``env_overrides`` and ``internal_request_auth_key``: use the YAML file.
* ``allow_request_chat_template``: use ``--allow_request_chat_template``.
* ``disagg_cluster``: use ``--disagg_cluster_uri`` or the YAML file.
* ``batched_logits_processor``, ``checkpoint_loader``, ``mpi_session``,
  ``ray_placement_config.placement_groups``,
  ``speculative_config.drafter``, and
  ``speculative_config.resource_manager``: use the Python LLM API.

Assigning a whole parent mapping does not bypass these exclusions; a mapping
that contains one of the excluded descendant paths is rejected.

``--set`` is available only for normal LLM serving. It is unavailable for
VisualGen and the ``embeddings``, ``mm_embedding_serve``, ``disaggregated``,
and ``disaggregated_mpi_worker`` subcommands. Server-only YAML keys, list
indexes, escaped dots, and Hydra/OmegaConf interpolation are also unsupported.
Replace an enclosing mapping to set free-form keys that cannot be expressed as
a path.

Do not pass secrets through ``--set`` because arguments may appear in shell
history, process listings, or logs. Eligible configuration fields may also be
included in usage telemetry; use ``--no-telemetry`` to opt out. See
:doc:`../../developer-guide/telemetry`.

Editor Validation of YAML Files
-------------------------------

In VS Code, install `YAML by Red Hat <https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml>`_
and add this comment to a serving config to enable validation, completion, and hover documentation:

.. code-block:: yaml

   # yaml-language-server: $schema=https://nvidia.github.io/TensorRT-LLM/latest/_static/schemas/trtllm-serve-config.schema.json
   max_batch_size: 8

Other YAML language-server clients can use the same schema. The editor downloads
the schema; it does not need a local TensorRT-LLM installation or a running server.
Replace ``latest`` with the docs version matching your installation, once that
release publishes schemas. Existing releases are not retroactively updated.

Use ``trtllm-serve-disagg-config.schema.json`` for ``disaggregated --config`` and
``trtllm-serve-visual-gen-config.schema.json`` for ``--visual_gen_args``, in the same
schema directory. These describe YAML files, not CLI flags or ``--set`` assignments.

View or download the JSON schemas for this documentation version:

* `Serving schema <../../_static/schemas/trtllm-serve-config.schema.json>`_
* `Disaggregated serving schema <../../_static/schemas/trtllm-serve-disagg-config.schema.json>`_
* `VisualGen schema <../../_static/schemas/trtllm-serve-visual-gen-config.schema.json>`_

To save a schema, right-click its link and select **Save link as**.

Schemas check field names, nested structure, types, and declarative constraints.
Runtime checks still determine model/GPU compatibility, file existence, and
cross-field validity. Custom Python validators, free-form mappings, and the
deprecated ``decoding_config`` have limited static validation; live Python
objects are not configurable in YAML.

For offline use, set ``$schema`` to a local JSON file (an absolute path or a path
relative to your YAML file):

* Source checkouts include the schemas in ``tensorrt_llm/schemas/``; no build is needed to use them.
* Release containers expose them at ``/app/tensorrt_llm/schemas/``. The editor must be
  attached to the container, or otherwise able to access those files.
* Wheels include the same schemas. To locate them without importing TensorRT-LLM:

.. code-block:: bash

   python3 -c 'from importlib.metadata import distribution; print(distribution("tensorrt_llm").locate_file("tensorrt_llm/schemas"))'

When changing configuration definitions or bumping the package version in
``tensorrt_llm/version.py``, regenerate and commit the snapshots using a
TensorRT-LLM build and dependencies matching the checkout. Each schema's ``$id``
and ``title`` include the package version.

.. code-block:: bash

   python3 scripts/generate_trtllm_serve_schemas.py
   python3 scripts/generate_trtllm_serve_schemas.py --check

The CPU schema tests reject stale snapshots. Wheel and HTML docs builds publish
the checked-in files without importing configuration classes. ``--output-dir``
can be used to generate a separate local preview.

.. _syntax:

Syntax
------

This syntax section lists all command line arguments for ``trtllm-serve``'s subcommands. Some of the arguments are accompanied with a stability tag indicating their development status. Refer to our `API Reference <https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html>`__ for details

.. click:: tensorrt_llm.commands.serve:main
   :prog: trtllm-serve
   :nested: full

Besides the above examples, `trtllm-serve` is also used as an entrypoint for performance benchmarking.
Please refer to `Performance Benchmarking with `trtllm-serve` <https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/commands/trtllm-serve/trtllm-serve-bench.md>` for more details.
