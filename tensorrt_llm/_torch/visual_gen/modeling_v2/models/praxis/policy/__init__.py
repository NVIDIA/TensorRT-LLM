# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side policy layer of Praxis-1: rigs, context stream, episodes, window assembly and the sampler.

It holds no model code. Its modules import numpy and torch, and the episode module also TRT-LLM's
``maybe_pin_memory``. A pipeline builds one
:class:`~.episode.PraxisPolicy` from the checkpoint layout (:class:`~.settings.PolicyLayout`) and its
injected video encoder, text encoder and DiT velocity, and runs each request inside
:meth:`~.episode.PraxisEpisode.call`.

Keep this module free of imports: callers import the submodules they use.
"""
