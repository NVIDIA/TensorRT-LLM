Model Recipes
================

.. _preconfigured-recipes:

Preconfigured Recipes
---------------------

.. _recipe-selector:

Recipe selector
^^^^^^^^^^^^^^^

.. trtllm_config_selector::

.. note::

   These configs are for aggregated (in-flight batched) serving where prefill and decode run on the same GPU. For disaggregated serving setups, see the model-specific deployment guides below.

.. include:: ../_includes/note_sections.rst
   :start-after: .. start-note-traffic-patterns
   :end-before: .. end-note-traffic-patterns

Model-Specific Deployment Guides
---------------------------------

The deployment guides below provide more detailed instructions for serving specific models with TensorRT LLM.

For Beam NVFP4 on four GB300 GPUs, follow the :doc:`Beam deployment guide <deployment-guide-for-beam-on-trtllm>`
to set the checkpoint paths. Save the FP8 scales beside the DFlash2 YAML.

* :download:`BF16 KV baseline <../../../examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml>`
* :download:`DFlash2 with FP8 KV <../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated.yaml>`
* :download:`DFlash2 with FP8 KV, CUDA graphs and overlap <../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml>`
* :download:`Calibrated FP8 KV scales <../../../examples/configs/curated/beam-1.0-nvfp4-dflash2-kv-scales.json>`

.. toctree::
   :maxdepth: 1
   :name: Deployment Guides

   deployment-guide-for-beam-on-trtllm.md
   deployment-guide-for-nemotron-3-on-trtllm.md
   deployment-guide-for-gpt-oss-on-trtllm.md
   deployment-guide-for-musespark-open-on-trtllm.md
   deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md
   deployment-guide-for-qwen3-on-trtllm.md
   deployment-guide-for-qwen3.8-qwen3.5-on-trtllm.md
   deployment-guide-for-qwen4-35b-a3b-qwen3.8-flash-next-on-trtllm.md
   deployment-guide-for-kimi-k3-on-trtllm.md
   deployment-guide-for-kimi-k3.1-pro-on-trtllm.md
   deployment-guide-for-glm-5-on-trtllm.md
   deployment-guide-for-glm-5.3-flash-on-trtllm.md
   deployment-guide-for-minimax-m3-on-trtllm.md
   deployment-guide-for-mistral-large-4-on-trtllm.md
   deployment-guide-for-inkling-2-small-on-trtllm.md
