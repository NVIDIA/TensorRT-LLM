# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""The decode MoE call of a DEP rank as one target-owned sequence (``dep_decode_moe``).

Under attention data parallelism each rank's MoE call holds that rank's own rows (its own
requests). The built-in call (``MuseSparkOpenMoE.forward`` with a communication strategy,
``ExternalCommMoEScheduler``) normalizes the pooled rows to BF16 and quantizes them in a
second kernel (its fused norm + NVFP4 kernel stands down whenever a communication strategy
exists), rounds the routing weights to BF16, dispatches, runs the experts, finalizes in FP32,
casts to BF16, and the combine copies the BF16 rows into its workspace before the peers read
them.

``DepDecodeMoE`` (a mixin in front of the MoE's class) runs a taken call instead as:

1. the router GEMM and the built-in routing method on the rank's own rows;
2. the expert placement's static slot route: with a load balancer
   (``moe_config.load_balancer``, static), ``layer_load_balancer.route(ids,
   offset_by_ep_rank=True)``, which maps every expert id to one of its slots (a copy chosen
   round-robin, offset by this rank; ``placement.ExpertPlacement.route`` is its host
   reference); without one the ids are the slots (the contiguous blocks);
3. the pool projection, then the pre-expert RMSNorm fused with the NVFP4 quantization in one
   kernel, linear block scales (``dep_expert_quant``: the kernel the built-in runs without a
   communication strategy), else the built-in norm and the experts' own ``quantize_input``;
4. the layer's one-sided all-to-all (``NVLinkOneSided.dispatch``) of the NVFP4 rows, block
   scales, slots and FP32 routing weights;
5. the built-in experts (``backend.run_moe``, unfinalized) over the rank's slot window on the
   received rows; with ``dep_cute_experts`` the CuTe DSL grouped GEMMs at tile 128 on the
   layer's weight tensors (``cute_experts.py``), handed the FP32 routing weights directly;
6. the built-in per-expert post-norm finalize, rounded to BF16 at its store: with
   ``dep_finalize_into_combine`` into the one-sided combine's payload region of this rank's
   workspace (``finalize_into``), so the combine runs with ``payload_in_workspace`` and stages
   nothing; else into a fresh BF16 tensor the combine stages;
7. the combine, then the built-in unpool. With the push combine (``push_combine.py``, off in
   this build) steps 6-7 are the finalize storing each partial into its home rank's
   push region and the combine reducing from local memory, same bits (that module's docstring).

With ``dep_router_overlap`` steps 1-2 run on a side stream (``DepMoeConfig.router_stream``)
while step 3 runs on the layer's stream: the side stream waits for the layer's stream before the
router reads the hidden states, and the layer's stream waits for the side stream before the
dispatch reads the slots and the weights. The kernels and their inputs are the same, so the
values are the same bits; only the two chains' launches interleave.

Any call the sequence does not take (``DepMoeCall.takes``) is the class behind: the built-in
call. The ranks of a call share one transport and the two paths put different payloads on it
(FP32 routing weights here, BF16 in the built-in call), so the decision reads only facts
every rank of the call shares: the gathered ``all_rank_num_tokens``, the plan (agreed over the
TP group at construction), the layer's comm, its expert format, its load balancer and its
chunking. A rank whose rows differ from its gathered count raises instead of declining alone.

Numerics against the built-in DEP call: steps 1-2 are bitwise (the same routing and the same
slot route); step 3 is the TEP rank's arithmetic (FP32 norm result quantized directly) instead
of the BF16 norm output quantized again; the routing weights cross the transport in FP32; step
5 is the built-in expert op, or under ``dep_cute_experts`` the CuTe op, whose rows are its bits;
step 6 is the built-in finalize bit for bit, rounded to BF16 at its store; step 7 is the
built-in combine. Lossless-numeric, on only through ``MUSESPARK_OPEN_DEP_FAST_PATHS``
(``dispatch.KNOB_ONLY``).

Ownership of the combine payload region (``dep_finalize_into_combine``): ``finalize_into``'s
docstring.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, List, Optional, Tuple

import torch

#: The name of the built-in MoE class the mixin goes in front of.
BUILTIN_MOE = "MuseSparkOpenMoE"


@dataclasses.dataclass
class DepMoeConfig:
    """What the mixin runs, fixed at construction from the plan; ``probe`` is for the bench.

    ``probe(name)`` is called at each phase boundary of a taken call when set (None in
    serving). ``router_stream`` is the side stream the router runs on under
    ``dep_router_overlap`` (None: the router runs on the layer's stream, before the pool).
    ``finalize_skip_pad`` (``dep_finalize_skip_pad``): the finalize into the combine payload
    leaves the padding rows unwritten (``finalize_pad.py``). ``router_feed``
    (``dep_router_feed``): the router reads the FP32 copy of its input that the layer's
    post-attention residual join wrote (``router_feed.py``) instead of casting it.
    ``cute_experts`` (``dep_cute_experts``): the layers that hold an op
    (``cute_experts.DepCuteExperts``, set after the weights load) run step 5 on it.
    """

    expert_quant: bool = True
    finalize_into_combine: bool = True
    probe: Optional[Callable[[str], None]] = None
    router_stream: Optional[torch.cuda.Stream] = None
    finalize_skip_pad: bool = False
    router_feed: bool = False
    cute_experts: bool = False


@dataclasses.dataclass(frozen=True)
class DepMoeCall:
    """A call the sequence takes: the per-rank token counts and the rows the experts see."""

    all_rank_num_tokens: Tuple[int, ...]
    rows: int

    @staticmethod
    def takes(moe, hidden_states, attn_metadata, args, kwargs) -> Optional["DepMoeCall"]:
        """The call, or None for one the class behind runs (see the module docstring).

        Raises:
            RuntimeError: when a call the counts select has a hidden-state shape that does not
                match this rank's gathered count: declining here alone would split the ranks.
        """
        config: Optional[DepMoeConfig] = getattr(moe, "_dep", None)
        if config is None or args or kwargs:
            return None
        if torch.compiler.is_compiling():
            return None
        experts = moe.experts
        counts = getattr(attn_metadata, "all_rank_num_tokens", None)
        mapping = moe.mapping
        if counts is None or len(counts) != mapping.tp_size or min(counts) <= 0:
            return None
        counts = tuple(int(count) for count in counts)
        if not is_one_sided(getattr(experts, "comm", None)):
            return None
        if not nvfp4_experts(experts):
            return None
        if not static_placement(experts):
            return None
        chunks = getattr(experts, "calculate_num_chunks", None)
        if chunks is not None and chunks(list(counts)) > 1:
            return None
        local = counts[mapping.tp_rank]
        if hidden_states.ndim != 2 or hidden_states.shape[0] != local:
            raise RuntimeError(
                f"[musespark_open dep] decode MoE call: rank {mapping.tp_rank} holds "
                f"{tuple(hidden_states.shape)} hidden states but its gathered count is {local} "
                f"(all_rank_num_tokens {list(counts)}); the ranks of one call must run one path"
            )
        return DepMoeCall(counts, len(counts) * max(counts))


def is_one_sided(comm) -> bool:
    """Whether ``comm`` is the one-sided all-to-all (``NVLinkOneSided``)."""
    if comm is None:
        return False
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    return isinstance(comm, NVLinkOneSided)


def nvfp4_experts(experts) -> bool:
    """Whether the layer's experts are NVFP4 (the BF16 layers 0 and 61 are not)."""
    backend = getattr(experts, "backend", experts)
    return bool(getattr(backend, "has_nvfp4", False))


def static_placement(experts) -> bool:
    """Whether the layer's slots are static: no load balancer, or one that never moves an
    expert (``layer_updates_per_iter`` 0). A dynamic balancer needs the scheduler's stage
    hooks around every call, which this sequence does not drive."""
    balancer = getattr(experts, "layer_load_balancer", None)
    return balancer is None or bool(balancer.is_static_routing())


def route_slots(experts, expert_ids: torch.Tensor) -> torch.Tensor:
    """The global slot of every ``(token, k)`` expert id (step 2 of the module docstring)."""
    balancer = getattr(experts, "layer_load_balancer", None)
    if balancer is None:
        return expert_ids
    return balancer.route(expert_ids, offset_by_ep_rank=True)


def _probe(config: DepMoeConfig, name: str) -> None:
    if config.probe is not None:
        config.probe(name)


def quantize_expert_input(moe, pooled: torch.Tensor, fused: bool):
    """``(fp4 [rows, 2048] uint8, block scales [rows, 256] uint8)`` with linear block scales.

    ``fused``: the pre-expert RMSNorm and the NVFP4 quantization in one kernel, the kernel the
    built-in ``prepare_expert_input`` launches without a communication strategy; else the
    built-in norm (BF16) and the experts' ``quantize_input`` (the built-in DEP call).
    """
    backend = getattr(moe.experts, "backend", moe.experts)
    rows = pooled.shape[0]
    if fused:
        from flashinfer.norm import rmsnorm_fp4quant

        scale = backend.fc31_input_scale
        if moe._pre_expert_quant_gain is None:
            # Serving weights are loaded before the first warmup forward.
            moe._pre_expert_quant_gain = (moe.pre_expert_norm.weight.float() + 1).to(pooled.dtype)
        fp4, sf = rmsnorm_fp4quant(
            pooled,
            moe._pre_expert_quant_gain,
            eps=moe.pre_expert_norm.variance_epsilon,
            global_scale=scale.reshape(1),
            block_size=16,
            scale_format="e4m3",
            is_sf_swizzled_layout=False,
        )
        return fp4.view(torch.uint8).reshape(rows, -1), sf.view(torch.uint8).reshape(rows, -1)
    fp4, sf = backend.quantize_input(moe.pre_expert_norm(pooled))
    return fp4.view(torch.uint8).reshape(rows, -1), sf.view(torch.uint8).reshape(rows, -1)


def run_experts(moe, call: DepMoeCall, x, x_sf, slots, weights):
    """The built-in expert op on the received rows, unfinalized: ``(gemm2_output,
    expanded_idx_to_permuted_idx)``.

    The run context is the scheduler's (``_build_run_context``), with the routing weights in
    the backend's own routing-scale dtype; the finalize reads the FP32 copy. Under
    ``dep_cute_experts`` a layer holding an op runs it on the FP32 weights instead (the same
    contract; the op only sorts the weights with the slots).
    """
    config: Optional[DepMoeConfig] = getattr(moe, "_dep", None)
    if config is not None and config.cute_experts:
        op = getattr(moe, "_dep_cute_experts", None)
        if op is not None:
            return op(x, x_sf, slots, weights)
    experts = moe.experts
    backend = experts.backend
    scales_dtype = backend.input_requirement.routing_scales_dtype
    ctx = experts.scheduler._build_run_context(
        x=x,
        x_sf=x_sf,
        token_selected_slots=slots,
        token_final_scales=weights if scales_dtype is None else weights.to(scales_dtype),
        router_logits=None,
        do_finalize=False,
        output_dtype=torch.bfloat16,
        all_rank_num_tokens=list(call.all_rank_num_tokens),
        lora_params=None,
    )
    outputs = backend.run_moe(ctx, workspace=None)
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 3:
        raise RuntimeError(
            "[musespark_open dep] the expert op returned "
            f"{type(outputs).__name__} for do_finalize=False, not the unfinalized triple"
        )
    gemm2_output, _kernel_weights, expanded_idx_to_permuted_idx = outputs
    return gemm2_output, expanded_idx_to_permuted_idx


class _SparseFinalizeInto:
    """The built-in sparse-slot finalize launch, storing BF16 into ``out``; with ``skip_pad``
    its padding rows are left unwritten (``finalize_pad.launch``)."""

    def __init__(self, builtin, out: torch.Tensor, skip_pad: bool = False) -> None:
        self.builtin = builtin
        self.out = out
        self.skip_pad = skip_pad
        self.used = False

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        # ``out_dtype`` is the caller's request (``finalize_into`` asks for BF16); the store
        # goes to ``out``, whose dtype is the combine payload's.
        del out_dtype
        import triton

        out = self.out
        if tuple(out.shape) != (num_tokens, hidden_size) or out.stride(0) != hidden_size:
            raise RuntimeError(
                f"dep_finalize_into_combine: payload {tuple(out.shape)} for {num_tokens} x "
                f"{hidden_size}"
            )
        if self.skip_pad:
            from . import finalize_pad as _finalize_pad

            _finalize_pad.launch(
                self.builtin,
                out,
                gemm2_output,
                expanded_idx_to_permuted_idx,
                routing_weights,
                norm_weight,
                eps,
                num_tokens=num_tokens,
                top_k=top_k,
                hidden_size=hidden_size,
            )
            self.used = True
            return out
        self.builtin._post_expert_norm_combine_sparse_kernel[(num_tokens,)](
            out,
            gemm2_output,
            expanded_idx_to_permuted_idx.reshape(-1),
            routing_weights.reshape(-1),
            norm_weight,
            gemm2_output.stride(0),
            gemm2_output.shape[0],
            eps,
            TOP_K=top_k,
            HIDDEN=hidden_size,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            num_warps=self.builtin._SPARSE_FINALIZE_NUM_WARPS,
        )
        self.used = True
        return out


def finalize_into(
    moe,
    gemm2_output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    routing_weights: torch.Tensor,
    rows: int,
    out: torch.Tensor,
    skip_pad: bool = False,
) -> torch.Tensor:
    """``out.copy_(moe.finalize(..., out_dtype=torch.bfloat16))``, the sparse-slot kernel
    storing straight into ``out`` (with ``skip_pad``: every row but the padding rows, which no
    reader reads; ``finalize_pad.py``).

    ``moe.finalize`` runs as built, asked for BF16 (the FP32 sum rounded once at the kernel's
    store, bitwise its FP32 output cast to BF16), with the built-in sparse-slot launch swapped
    for this call only, so the built-in finalize's own dispatch decides which kernel runs.
    The finalize runs over the dispatched rows (``ep_size`` times the largest per-rank
    count). When it picks the sparse-slot kernel (``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` at
    ``_SPARSE_FINALIZE_MIN_TOKENS`` rows or more) the store lands in ``out``; when it picks
    its tile kernel (without that switch) its BF16 output is copied into ``out``, a launch
    without the programmatic-launch attribute like the finalize itself.

    Ownership of ``out`` when it is the one-sided combine's payload region of this rank
    (``NVLinkOneSided.get_combine_payload_tensor_in_workspace``; kernel lines in
    ``cpp/tensorrt_llm/kernels/moe/communication/moeAlltoAllKernels.cu``):

    * producer: this finalize, on this rank's stream; readers: the peers' combine kernels
      (``moeA2ACombineKernel`` pulls every rank's payload region) and this rank's own.
    * publication: the finalize launch carries no programmatic-launch attribute, so the
      combine launched after it on the same stream starts its dependent work only after the
      finalize completed; the combine synchronizes on its grid dependency before it stores
      its readiness flag (``st.relaxed.sys``), and a peer reads the region only after polling
      that flag and issuing ``fence.acquire.sys``.
    * reuse: the region is written again only by the next MoE call's finalize, which follows
      that call's dispatch on this stream; that dispatch completes only after every peer's
      dispatch kernel published its counts here, and a peer's dispatch runs after that
      peer's previous combine, the last reader of this region. The pull combine triggers the
      next launch only at its end, after its last read.
    * the counted-write push combine (``moeA2ACftCombinePushKernel``, chosen at or below
      ``TRTLLM_MOE_A2A_CFT_MAX_BATCH_FOR_COMBINE`` tokens per rank, 128 by default: decode
      calls of up to 16 requests per rank at 8 rows each): this rank's own push kernel reads
      the region after its grid dependency, i.e. after the finalize completed, and writes
      the peers' receive regions, never this one; the next finalize waits for the push
      kernel's completion.
    * disjoint regions: the dispatch payloads never overlap the reserved combine region
      (``NVLinkOneSided._check_dispatch_region``).
    * reset: none; the payload region carries no flag.
    """
    from tensorrt_llm._torch.models import modeling_musespark_open as builtin

    launch = _SparseFinalizeInto(builtin, out, skip_pad)
    builtin_launch = builtin._sparse_post_expert_norm_combine
    builtin._sparse_post_expert_norm_combine = launch
    try:
        combined = moe.finalize(
            gemm2_output,
            expanded_idx_to_permuted_idx,
            routing_weights,
            rows,
            out_dtype=torch.bfloat16,
        )
    finally:
        builtin._sparse_post_expert_norm_combine = builtin_launch
    if launch.used and combined is out:
        return out
    out.copy_(combined)
    return out


from . import dpd_router_fused as _router_fused  # off in this build (dpd_router_fused.ENABLED)


def route(moe, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Steps 1-2 of the module docstring: ``(slots int32, FP32 routing weights)``."""
    experts = moe.experts
    routing = experts.routing_method
    with moe.nvtx("router"):
        logits = None
        config: Optional[DepMoeConfig] = getattr(moe, "_dep", None)
        if config is not None and config.router_feed:
            from . import router_feed as _router_feed

            logits = _router_feed.router_logits(moe, hidden_states)
        if logits is None and _router_fused.enabled():
            logits = _router_fused.router_logits(moe, hidden_states)
        if logits is None:
            logits = moe.router_logits(hidden_states)
        ids, weights = routing.apply(logits)
        routing.clear_routing_memo()
        slots = route_slots(experts, ids.to(torch.int32))
        weights = weights.to(torch.float32)
    return slots, weights


def pool_and_quantize(moe, hidden_states: torch.Tensor, config: DepMoeConfig):
    """Step 3 of the module docstring: the pooled rows as NVFP4 values and block scales."""
    with moe.nvtx("pool"):
        pooled = moe.pooler(hidden_states)
        return quantize_expert_input(moe, pooled, config.expert_quant)


def route_beside_pool(moe, hidden_states: torch.Tensor, config: DepMoeConfig):
    """Steps 1-3 with the router on ``config.router_stream`` beside the pool on this stream:
    ``(slots, weights, fp4, block scales)``, the same values as ``route`` then
    ``pool_and_quantize``.

    Ordering: the side stream waits for this stream before it reads ``hidden_states``; this
    stream waits for the side stream before it returns, so every later reader of the slots and
    weights (the dispatch) runs after the router chain. Outside a CUDA-graph capture the
    caching allocator is told of the cross-stream uses (``record_stream``): ``hidden_states``
    read on the side stream, the slots and weights made there and read here.

    Under ``dep_router_feed`` the router reads the FP32 feed, a tensor this stream allocated,
    on the side stream. ``feed`` holds it until this stream has waited for the side stream:
    inside a capture (no ``record_stream``) a block freed earlier could be handed to the pool or
    the quantization on this stream while the router GEMM still reads it.
    """
    side = config.router_stream
    main = torch.cuda.current_stream(hidden_states.device)
    feed = None
    if config.router_feed:
        from . import router_feed as _router_feed

        feed = _router_feed.pending(moe, hidden_states)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        slots, weights = route(moe, hidden_states)
    fp4, sf = pool_and_quantize(moe, hidden_states, config)
    main.wait_stream(side)
    del feed
    if not torch.cuda.is_current_stream_capturing():
        hidden_states.record_stream(side)
        slots.record_stream(main)
        weights.record_stream(main)
    return slots, weights, fp4, sf


def decode_moe(moe, hidden_states: torch.Tensor, call: DepMoeCall) -> torch.Tensor:
    """One taken decode MoE call (the module docstring's sequence)."""
    config: DepMoeConfig = moe._dep
    experts = moe.experts
    comm = experts.comm
    counts = list(call.all_rank_num_tokens)
    t_max = max(counts)
    from . import push_combine as _push_combine

    push = _push_combine.region_for(comm, t_max, moe.expert_hidden_size)
    if push is not None:
        _push_combine.begin(push, t_max)
    _probe(config, "start")
    if config.router_stream is not None:
        slots, weights, fp4, sf = route_beside_pool(moe, hidden_states, config)
        _probe(config, "routing")
        _probe(config, "quant")
    else:
        slots, weights = route(moe, hidden_states)
        _probe(config, "routing")
        fp4, sf = pool_and_quantize(moe, hidden_states, config)
        _probe(config, "quant")
    with moe.nvtx("experts"):
        x_r, sf_r, slots_r, w_r = comm.dispatch(
            hidden_states=fp4,
            hidden_states_sf=sf,
            token_selected_slots=slots,
            token_final_scales=weights,
            all_rank_num_tokens=counts,
            use_dp_padding=False,
        )
    try:
        _probe(config, "dispatch")
        with moe.nvtx("experts"):
            gemm2_output, permuted = run_experts(moe, call, x_r, sf_r, slots_r, w_r)
        _probe(config, "experts")
        with moe.nvtx("finalize"):
            if push is not None:
                payload = None
                push.finalize(moe, gemm2_output, permuted, w_r, call.rows, t_max)
            elif config.finalize_into_combine:
                payload = comm.get_combine_payload_tensor_in_workspace(
                    t_max, moe.expert_hidden_size, torch.bfloat16
                )
                finalize_into(
                    moe,
                    gemm2_output,
                    permuted,
                    w_r,
                    call.rows,
                    payload.view(call.rows, moe.expert_hidden_size),
                    config.finalize_skip_pad,
                )
            else:
                payload = moe.finalize(
                    gemm2_output, permuted, w_r, call.rows, out_dtype=torch.bfloat16
                )
        _probe(config, "finalize")
        with moe.nvtx("all_reduce"):
            if push is not None:
                # The dispatch's round state ends here, as the built-in combine ends it.
                combined = push.combine(counts[moe.mapping.tp_rank], t_max)
                comm.reset_state()
            else:
                _push_combine.note_barrier_call(comm, t_max)
                prior = comm.payload_in_workspace
                comm.payload_in_workspace = bool(config.finalize_into_combine)
                try:
                    combined = comm.combine(payload, all_rank_max_num_tokens=t_max)
                finally:
                    comm.payload_in_workspace = prior
        _probe(config, "combine")
    except BaseException:
        comm.reset_state()
        raise
    with moe.nvtx("unpool"):
        out = moe._replicated_projection(moe.unpooler, combined, moe._unpool_gather_workspace)
    _probe(config, "unpool")
    return out


class DepDecodeMoE:
    """``MuseSparkOpenMoE`` mixin: a taken call of this target runs ``decode_moe``."""

    _dep: Optional[DepMoeConfig] = None

    def forward(self, hidden_states, attn_metadata, *args, **kwargs):
        call = DepMoeCall.takes(self, hidden_states, attn_metadata, args, kwargs)
        if call is None:
            from . import push_combine as _push_combine

            if _push_combine.enabled():
                counts = getattr(attn_metadata, "all_rank_num_tokens", None)
                t_max = max(int(c) for c in counts) if counts else None
                _push_combine.note_barrier_call(getattr(self.experts, "comm", None), t_max)
            return super().forward(hidden_states, attn_metadata, *args, **kwargs)
        return decode_moe(self, hidden_states, call)


_CLASSES: dict = {}


def _with_mixin(base: type) -> type:
    """``base`` with ``DepDecodeMoE`` in front, one class per base."""
    if issubclass(base, DepDecodeMoE):
        return base
    if base not in _CLASSES:
        _CLASSES[base] = type(
            "DepDecodeMoEOver" + base.__name__, (DepDecodeMoE, base), {"__module__": __name__}
        )
    return _CLASSES[base]


def check(model) -> None:
    """Refuse a model whose MoE is not the built-in ``MuseSparkOpenMoE`` on every layer.

    Raises:
        ValueError: naming the layers that carry another class.
    """
    wrong = [
        layer.layer_idx
        for layer in model.layers
        if not any(cls.__name__ == BUILTIN_MOE for cls in type(layer.feed_forward).__mro__)
    ]
    if wrong:
        raise ValueError(
            f"[musespark_open dep] dep_decode_moe re-classes the built-in MoE; layers {wrong} "
            "carry another class"
        )


def install(model, config: DepMoeConfig) -> List[int]:
    """Re-class every layer's MoE with the mixin in front of its class; returns the layers.

    Raises:
        ValueError: as ``check``.
    """
    check(model)
    changed = []
    for layer in model.layers:
        moe = layer.feed_forward
        mixed = _with_mixin(type(moe))
        if type(moe) is not mixed:
            moe.__class__ = mixed
        moe._dep = config
        changed.append(layer.layer_idx)
    return changed
