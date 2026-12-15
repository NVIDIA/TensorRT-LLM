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

.. trtllm_config_selector::
   :deployments-only:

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
