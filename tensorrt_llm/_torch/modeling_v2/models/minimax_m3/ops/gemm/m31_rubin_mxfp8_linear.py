# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py@0d95ec46cc
# MV2-EXCEPTION(kernel): CuteDSLMXFP8RubinLinear with the MiniMax-M3.1 launch forms the fork point carried and the
# fork point's split-K numerics. ``forward`` is main's (tactic parsing, locality-domain output, raster fallback,
# cache) plus the fork point's ``zeroed_output`` / ``pdl_prestage`` / ``pdl_early_release`` handling; the kernel is
# kernels/gemm/m31_rubin_dense_gemm_pdl. The shared runner stays main's.
"""SM107 MXFP8 x MXFP8 -> bf16 linear for the MiniMax-M3.1 targets (``m31_rubin_mxfp8``).

Against the shared CuteDSLMXFP8RubinLinear it adds three keyword launch forms and keeps one numerics choice:

* ``zeroed_output``: a contiguous bf16 [m, n] buffer the GEMM writes into, holding zeros at launch. With split-K the
  K slices reduce-add into it, so no zero-fill is launched; the result is that buffer.
* ``pdl_prestage`` (base swap-AB tactics only): the kernel launches as a programmatic dependent of the previous
  kernel on the stream and loads the weight (its A operand) and scale factors of the first ``pdl_prestage`` stages
  before it waits for that kernel.
* ``pdl_early_release`` (with ``pdl_prestage``): the kernel releases its programmatic dependents right after its own
  wait instead of at its exit.
* Split-K reduce-adds BF16 partials in place (``split_k_fp32_partials = False``), the order the M3.1 split-K routes
  were measured and checked with, instead of the shared runner's FP32 partial planes and reduction kernel.

The class exists only where the CuTe DSL does (``runner_class`` returns None otherwise).
"""

from __future__ import annotations

from typing import List, Optional

import torch

_CLASS: list = []


def runner_class():
    """M31RubinMXFP8Linear, or None when TRT-LLM's CuTe DSL SM107 runner is unavailable. Built once."""
    if not _CLASS:
        _CLASS.append(_build())
    return _CLASS[0]


def _build():
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as _ops

    base = getattr(_ops, "CuteDSLMXFP8RubinLinear", None)
    if base is None:
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.rubin.dense_blockscaled_gemm_persistent import (
        Sm107BlockScaledPersistentDenseGemmMixedClustersKernel,
    )
    from tensorrt_llm.logger import logger

    from ...kernels.gemm.m31_rubin_dense_gemm_pdl import (
        M31Sm107BlockScaledPersistentDenseGemmKernel,
    )

    _launchable_raster_order = _ops._launchable_raster_order
    get_max_activate_clusters = _ops.get_max_activate_clusters
    pad_up = _ops.pad_up

    class M31RubinMXFP8Linear(base):
        """CuteDSLMXFP8RubinLinear with ``zeroed_output`` / ``pdl_prestage`` / ``pdl_early_release`` and in-place
        BF16 split-K (see the module docstring)."""

        kernel_cache = dict()
        kernel_class = M31Sm107BlockScaledPersistentDenseGemmKernel
        split_k_fp32_partials = False

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic,
            bias: Optional[torch.Tensor] = None,
            **kwargs,
        ) -> torch.Tensor:
            """
            Performs a dense block-scaled GEMM using CuTe DSL on SM107.

            Args:
                inputs (List[torch.Tensor]):
                    inputs[0]: Input tensor of shape (m, k).
                    inputs[1]: Weight tensor of shape (n, k).
                    inputs[2]: Input scale tensor in R128c4 layout.
                    inputs[3]: Weight scale tensor in R128c4 layout.
                    inputs[4]: Alpha scaling factor. dtype: float32.
                tactic: Tiling and cluster strategy:
                    base: ("base", mma_tiler_mnk, mma_inst_shape,
                    cluster_shape, swap_ab, use_prefetch, scheduler_mode,
                    raster_order, split_k)
                    mixed: ("mixed_clusters", mma_tiler_mnk,
                    mma_inst_shape, preferred_cluster_shape,
                    fallback_cluster_shape, swap_ab, use_prefetch,
                    scheduler_mode, raster_order)
                bias: Optional per-N bias [N]. Added post-GEMM for the
                    non-inplace path.

            Returns:
                torch.Tensor: Output tensor of shape (m, n), dtype: bf16.
            """
            sf_vec_size = self.sf_vec_size
            split_k = 1
            swizzle_size = 1

            if isinstance(tactic, tuple) and len(tactic) > 0 and isinstance(tactic[0], str):
                kernel_variant = tactic[0]
                if kernel_variant == "mixed_clusters":
                    if len(tactic) not in {7, 8, 9, 10}:
                        raise ValueError(
                            "CuteDSL SM107 mixed-cluster tactics must use "
                            "Boolean use_prefetch with optional scheduler "
                            "mode, raster order and swizzle size"
                        )
                    (
                        _,
                        mma_tiler_mnk,
                        mma_inst_shape,
                        preferred_cluster_shape_mn,
                        cluster_shape_mn,
                        swap_ab,
                        use_prefetch,
                        *tuning_options,
                    ) = tactic
                    scheduler_mode = "static"
                    if len(tuning_options) == 0:
                        raster_order = "m"
                    elif len(tuning_options) == 1:
                        # Accept both prior length-8 schemas: raster-only
                        # and scheduler-only.
                        if tuning_options[0] in self.mixed_scheduler_mode_candidates:
                            scheduler_mode = tuning_options[0]
                            raster_order = "m"
                        else:
                            raster_order = tuning_options[0]
                    elif len(tuning_options) == 2:
                        scheduler_mode, raster_order = tuning_options
                    else:
                        scheduler_mode, raster_order, swizzle_size = tuning_options
                else:
                    if len(tactic) not in {6, 7, 8, 9, 10}:
                        raise ValueError(
                            "CuteDSL SM107 base tactics must use Boolean "
                            "use_prefetch with an optional scheduler mode "
                            "and raster order, followed by split_k and "
                            "swizzle size"
                        )
                    (
                        _,
                        mma_tiler_mnk,
                        mma_inst_shape,
                        cluster_shape_mn,
                        swap_ab,
                        use_prefetch,
                        *tuning_options,
                    ) = tactic
                    preferred_cluster_shape_mn = None
                    scheduler_mode = "static"
                    raster_order = "m"
                    if len(tuning_options) >= 1:
                        scheduler_mode = tuning_options[0]
                    if len(tuning_options) >= 2:
                        raster_order = tuning_options[1]
                    if len(tuning_options) >= 3:
                        split_k = tuning_options[2]
                    if len(tuning_options) == 4:
                        swizzle_size = tuning_options[3]
            elif isinstance(tactic, tuple) and len(tactic) == 5:
                kernel_variant = "base"
                (mma_tiler_mnk, mma_inst_shape, cluster_shape_mn, swap_ab, use_prefetch) = tactic
                raster_order = "m"
                scheduler_mode = "static"
                preferred_cluster_shape_mn = None
            else:
                # fallback to default tactic
                kernel_variant = "base"
                mma_tiler_mnk = (128, 128, self.mma_tiler_k)
                mma_inst_shape = (128, 128, self.mma_inst_shape_k)
                cluster_shape_mn = (1, 1)
                swap_ab = False
                use_prefetch = False
                raster_order = "m"
                scheduler_mode = "static"
                preferred_cluster_shape_mn = None

            if not isinstance(use_prefetch, bool):
                raise ValueError("CuteDSL SM107 use_prefetch must be Boolean")
            if not isinstance(split_k, int) or isinstance(split_k, bool) or split_k < 1:
                raise ValueError(
                    f"CuteDSL SM107 split_k must be a positive integer, got {split_k!r}"
                )
            if (
                not isinstance(swizzle_size, int)
                or isinstance(swizzle_size, bool)
                or swizzle_size < 1
            ):
                raise ValueError(
                    f"CuteDSL SM107 swizzle_size must be a positive integer, got {swizzle_size!r}"
                )
            if raster_order not in {"m", "n"}:
                raise ValueError(
                    f"CuteDSL SM107 raster_order must be 'm' or 'n', got {raster_order!r}"
                )
            if (
                kernel_variant == "mixed_clusters"
                and scheduler_mode not in self.mixed_scheduler_mode_candidates
            ):
                raise ValueError(
                    f"Unsupported CuteDSL SM107 mixed-cluster scheduler mode {scheduler_mode!r}"
                )
            if (
                kernel_variant == "mixed_clusters"
                and scheduler_mode == "clc_dynamic"
                and raster_order != "m"
            ):
                raise ValueError(
                    "CuteDSL SM107 mixed-cluster CLC scheduling only supports raster_order='m'"
                )
            if scheduler_mode not in {"static", "clc_dynamic"}:
                raise ValueError(f"Unsupported CuteDSL SM107 scheduler mode {scheduler_mode!r}")

            assert len(inputs) == 5 or len(inputs) == 6
            if len(inputs) == 5:
                a_tensor, b_tensor, a_sf_tensor, b_sf_tensor, alpha_tensor = inputs
                output_tensor = None
            else:
                a_tensor, b_tensor, a_sf_tensor, b_sf_tensor, alpha_tensor, output_tensor = inputs

            m, k, n = a_tensor.shape[0], a_tensor.shape[1], b_tensor.shape[0]

            # A cached profile can cover larger M than its tuning sample.
            # Keep the workspace bound valid for the actual invocation.
            if self._exceeds_split_k_workspace(m, n, split_k):
                split_k = 1

            partition_id = kwargs.get("partition_id", -1)
            # A caller-owned output is a locality-domain half GEMM, except on
            # runners that opt into plain in-place output without a partition.
            locality_domain_half_gemm = output_tensor is not None and (
                partition_id >= 0 or not self.__class__.allow_unpartitioned_output
            )
            zeroed_output = kwargs.get("zeroed_output")
            pdl_prestage = kwargs.get("pdl_prestage")
            if pdl_prestage is not None and (
                not isinstance(pdl_prestage, int)
                or isinstance(pdl_prestage, bool)
                or pdl_prestage < 0
                or kernel_variant != "base"
                or not swap_ab
            ):
                raise ValueError(
                    f"pdl_prestage needs a non-negative int on the base "
                    f"swap_ab kernel (the weight is its A operand), got "
                    f"{pdl_prestage!r}"
                )
            pdl_early_release = kwargs.get("pdl_early_release", False)
            if not isinstance(pdl_early_release, bool) or (
                pdl_early_release and pdl_prestage is None
            ):
                raise ValueError(
                    f"pdl_early_release needs a bool and pdl_prestage, got "
                    f"{pdl_early_release!r} (pdl_prestage={pdl_prestage!r})"
                )
            if zeroed_output is not None:
                if output_tensor is not None or self.to_userbuffers:
                    raise ValueError("zeroed_output excludes output_tensor and UserBuffers")
                if (
                    zeroed_output.shape != (m, n)
                    or zeroed_output.dtype != self.output_dtype
                    or not zeroed_output.is_contiguous()
                    or zeroed_output.data_ptr() % 16 != 0
                ):
                    raise ValueError(
                        f"zeroed_output must be a contiguous 16-byte-aligned "
                        f"{self.output_dtype} [{m}, {n}] tensor, got "
                        f"{zeroed_output.dtype} {tuple(zeroed_output.shape)}"
                    )
            if locality_domain_half_gemm:
                if partition_id < 0 or partition_id >= 2:
                    raise ValueError("partition_id must be 0 or 1 when output_tensor is provided.")
                assert output_tensor is not None
                assert output_tensor.dim() == 2
                assert output_tensor.dtype == self.output_dtype
                assert output_tensor.shape[0] == m and output_tensor.shape[1] == n * 2, (
                    f"[locality domain] output_tensor.shape={output_tensor.shape}, m={m}, n={n}"
                )
                # Point c directly into shared buffer at column offset.
                # Kernel writes with strided layout (row stride = full width).
                c_tensor = output_tensor[:, partition_id * n : (partition_id + 1) * n]
            elif zeroed_output is not None:
                c_tensor = zeroed_output
            elif output_tensor is not None:
                if output_tensor.dim() != 2:
                    raise ValueError("output_tensor must be 2-D")
                if output_tensor.dtype != self.output_dtype:
                    raise ValueError(
                        f"output_tensor must have dtype {self.output_dtype}, "
                        f"got {output_tensor.dtype}"
                    )
                if output_tensor.shape != (m, n):
                    raise ValueError(
                        f"output_tensor must have shape {(m, n)}, got {tuple(output_tensor.shape)}"
                    )
                if not output_tensor.is_contiguous():
                    raise ValueError("output_tensor must be contiguous")
                c_tensor = output_tensor
            else:
                # Allocate output tensor from UserBuffers or regular CUDA memory
                if self.to_userbuffers:
                    c_tensor = torch.ops.trtllm.create_userbuffers_tensor([m, n], self.output_dtype)
                else:
                    c_tensor = torch.empty(*(m, n), dtype=self.output_dtype, device="cuda")

            if swap_ab:
                c_tensor = c_tensor.permute(1, 0)
            fp32_partials = self.split_k_fp32_partials and split_k > 1
            if fp32_partials:
                if output_tensor is not None or self.to_userbuffers:
                    raise ValueError("FP32 split-K partials require a standalone output")
                partials = torch.empty((split_k, m, n), dtype=torch.float32, device=a_tensor.device)
                kernel_c_tensor = partials
                kernel_c_dtype = cutlass.Float32
            else:
                kernel_c_tensor = c_tensor
                kernel_c_dtype = cutlass.BFloat16
            if split_k > 1 and not fp32_partials and zeroed_output is None:
                # Split-K uses TMA reduce-add stores, so every invocation
                # and CUDA-graph replay must begin from a zeroed output
                # (a caller's zeroed_output already is).
                c_tensor.zero_()

            real_k = k * self.packed_k_multiplier
            sf_m = pad_up(m, 128)
            sf_k = pad_up(real_k // sf_vec_size, 4)
            sf_n = pad_up(n, 128)

            # Scale factors already use CuTe DSL's physical R128c4 layout.
            # Only flatten their storage here; no memory copy is required.
            expected_a_sf_size = sf_m * sf_k
            expected_b_sf_size = sf_n * sf_k

            if a_sf_tensor.numel() != expected_a_sf_size:
                raise ValueError(
                    f"CuteDSL: act scale factor size mismatch. "
                    f"Expected {expected_a_sf_size} (sf_m={sf_m} * sf_k={sf_k}), "
                    f"got {a_sf_tensor.numel()} for shape M={m}, K={real_k}"
                )
            if b_sf_tensor.numel() != expected_b_sf_size:
                raise ValueError(
                    f"CuteDSL: weight scale factor size mismatch. "
                    f"Expected {expected_b_sf_size} (sf_n={sf_n} * sf_k={sf_k}), "
                    f"got {b_sf_tensor.numel()} for shape N={n}, K={real_k}"
                )
            if alpha_tensor.numel() != 1:
                raise ValueError(
                    f"CuteDSL: alpha size mismatch. Expected 1, got {alpha_tensor.numel()}"
                )

            # Reshape to CuteDSL's expected format (just a view, no copy)
            a_sf_tensor = a_sf_tensor.reshape(sf_m * sf_k)
            b_sf_tensor = b_sf_tensor.reshape(sf_n * sf_k)

            a_ptr = self.make_cute_dsl_global_pointer(a_tensor, self.a_dtype, self.ab_assumed_align)
            b_ptr = self.make_cute_dsl_global_pointer(b_tensor, self.b_dtype, self.ab_assumed_align)
            a_sf_ptr = self.make_cute_dsl_global_pointer(
                a_sf_tensor, self.sf_dtype, self.sf_assumed_align
            )
            b_sf_ptr = self.make_cute_dsl_global_pointer(
                b_sf_tensor, self.sf_dtype, self.sf_assumed_align
            )
            c_ptr = self.make_cute_dsl_global_pointer(kernel_c_tensor, kernel_c_dtype, 16)

            # get stream
            torch_stream = torch.cuda.current_stream()
            stream = cuda.CUstream(torch_stream.cuda_stream)

            # c_ld is the C leading dimension. locality domain writes into a half-width
            # view of a full-width output buffer, so both ROW_MAJOR and
            # COL_MAJOR layouts need the full output width as their stride.
            c_ld_key = output_tensor.shape[1] if locality_domain_half_gemm else 0
            c_ld_val = cutlass.Int64(c_ld_key)

            if swap_ab:
                kernel_m = n
                kernel_n = m
                kernel_sf_m = sf_n
                kernel_sf_n = sf_m

                kernel_a_tensor = b_tensor
                kernel_a_sf_tensor = b_sf_tensor
                kernel_b_tensor = a_tensor
                kernel_b_sf_tensor = a_sf_tensor
                kernel_a_ptr = b_ptr
                kernel_a_sf_ptr = b_sf_ptr
                kernel_b_ptr = a_ptr
                kernel_b_sf_ptr = a_sf_ptr
            else:
                kernel_m = m
                kernel_n = n
                kernel_sf_m = sf_m
                kernel_sf_n = sf_n

                kernel_a_tensor = a_tensor
                kernel_a_sf_tensor = a_sf_tensor
                kernel_b_tensor = b_tensor
                kernel_b_sf_tensor = b_sf_tensor
                kernel_a_ptr = a_ptr
                kernel_a_sf_ptr = a_sf_ptr
                kernel_b_ptr = b_ptr
                kernel_b_sf_ptr = b_sf_ptr

            if kernel_variant == "base":
                launch_raster_order = _launchable_raster_order(
                    scheduler_mode,
                    raster_order,
                    kernel_m,
                    kernel_n,
                    split_k,
                    mma_tiler_mnk[:2],
                    mma_inst_shape[0] == 256,
                    cluster_shape_mn,
                )
                if launch_raster_order != raster_order:
                    logger.debug(
                        f"CuteDSL SM107: CLC raster-N exceeds the grid-Z "
                        f"limit for M={kernel_m}, N={kernel_n}, "
                        f"split_k={split_k}; using raster-M."
                    )
                    raster_order = launch_raster_order

            # The wrapper entry points declare m/n/k, all scale-tile
            # counts (sf_m/sf_n/sf_k) and c_ld as dynamic cutlass.Int64
            # runtime arguments, so the compiled artifact is independent
            # of ALL problem shapes: cache tactic-only, matching the
            # Blackwell NVFP4 and SM107 BF16 runners. Keying on
            # sf_m // 128 previously caused one spurious ~1.3s
            # cute.compile per NEW ceil(M/128) bucket per GEMM family at
            # serving time (multi-second iteration stalls with variable
            # ISL, amplified across attention-DP ranks via MoE A2A
            # spin-waits); keying on n/k/sf_n/sf_k/c_ld multiplied cold
            # autotuning compiles across weight families sharing a
            # tactic. Per-shape tactic validity is still enforced by
            # can_implement at tactic-selection time.
            max_active_clusters = get_max_activate_clusters(
                cluster_shape_mn[0] * cluster_shape_mn[1]
            )
            max_active_preferred_clusters = None
            if kernel_variant == "mixed_clusters":
                max_active_preferred_clusters = get_max_activate_clusters(
                    preferred_cluster_shape_mn[0] * preferred_cluster_shape_mn[1]
                )
            cache_key = (
                kernel_variant,
                sf_vec_size,
                mma_tiler_mnk,
                mma_inst_shape,
                preferred_cluster_shape_mn,
                cluster_shape_mn,
                swap_ab,
                use_prefetch,
                raster_order,
                scheduler_mode,
                split_k,
                swizzle_size,
                fp32_partials,
                locality_domain_half_gemm,
                self.use_tvm_ffi,
                max_active_preferred_clusters,
                max_active_clusters,
                pdl_prestage,
                pdl_early_release,
            )
            alpha_cute_tensor = cute.runtime.from_dlpack(alpha_tensor)

            # get stream
            torch_stream = torch.cuda.current_stream()
            stream = cuda.CUstream(torch_stream.cuda_stream)

            if cache_key not in self.__class__.kernel_cache:
                if self.use_tvm_ffi:
                    a_ptr = self.make_cute_dsl_global_pointer(
                        a_tensor, self.a_dtype, self.ab_assumed_align
                    )
                    b_ptr = self.make_cute_dsl_global_pointer(
                        b_tensor, self.b_dtype, self.ab_assumed_align
                    )
                    a_sf_ptr = self.make_cute_dsl_global_pointer(
                        a_sf_tensor, self.sf_dtype, self.sf_assumed_align
                    )
                    b_sf_ptr = self.make_cute_dsl_global_pointer(
                        b_sf_tensor, self.sf_dtype, self.sf_assumed_align
                    )
                    c_ptr = self.make_cute_dsl_global_pointer(kernel_c_tensor, kernel_c_dtype, 16)
                    alpha_cute_tensor = cute.runtime.from_dlpack(alpha_tensor)
                    # make faked stream
                    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

                    if swap_ab:
                        kernel_a_ptr = b_ptr
                        kernel_a_sf_ptr = b_sf_ptr
                        kernel_b_ptr = a_ptr
                        kernel_b_sf_ptr = a_sf_ptr
                    else:
                        kernel_a_ptr = a_ptr
                        kernel_a_sf_ptr = a_sf_ptr
                        kernel_b_ptr = b_ptr
                        kernel_b_sf_ptr = b_sf_ptr

                scheduler_types = {
                    "static": cutlass.utils.StaticPersistentTileScheduler,
                    "clc_dynamic": cutlass.utils.ClcDynamicPersistentTileScheduler,
                }
                scheduler_type = scheduler_types[scheduler_mode]

                # The SM107 kernels take mma_inst_shape and mma_tiler as 3-tuples.
                if kernel_variant == "mixed_clusters":
                    gemm = Sm107BlockScaledPersistentDenseGemmMixedClustersKernel(
                        sf_vec_size,
                        mma_inst_shape,
                        mma_tiler_mnk,
                        preferred_cluster_shape_mn,
                        cluster_shape_mn,
                        None if use_prefetch else 0,
                        swizzle_size=swizzle_size,
                        raster_order=raster_order,
                        scheduler_type=scheduler_type,
                    )
                else:
                    gemm = self.__class__.kernel_class(
                        sf_vec_size,
                        mma_inst_shape,
                        mma_tiler_mnk,
                        cluster_shape_mn,
                        None if use_prefetch else 0,
                        swizzle_size=swizzle_size,
                        raster_order=raster_order,
                        scheduler_type=scheduler_type,
                        split_k=split_k,
                        split_k_partials=fp32_partials,
                        use_pdl=pdl_prestage is not None,
                        pdl_prestage=pdl_prestage or 0,
                        pdl_early_release=pdl_early_release,
                    )
                # Note: when tvm_ffi fake stream is used, at least one parameter should be tensor type,
                # so we make alpha as the cute.Tensor type in the jit func.
                compile_args = [
                    kernel_m,
                    kernel_n,
                    real_k,
                    kernel_sf_m // 128,
                    kernel_sf_n // 128,
                    sf_k // 4,
                    1,  # batch
                    kernel_a_ptr,
                    kernel_b_ptr,
                    kernel_a_sf_ptr,
                    kernel_b_sf_ptr,
                    c_ptr,
                    alpha_cute_tensor,
                ]
                if kernel_variant == "mixed_clusters":
                    compile_args.extend(
                        [c_ld_val, max_active_preferred_clusters, max_active_clusters]
                    )
                else:
                    compile_args.extend([c_ld_val, max_active_clusters])
                compile_args.extend([stream, swap_ab])

                compile_kwargs = {
                    "options": "--opt-level 2 --enable-tvm-ffi"
                    if self.use_tvm_ffi
                    else "--opt-level 2",
                }

                compiled_gemm = cute.compile(gemm.wrapper, *compile_args, **compile_kwargs)

                self.__class__.kernel_cache[cache_key] = compiled_gemm
            else:
                compiled_gemm = self.__class__.kernel_cache[cache_key]

            # Launch gemm kernel via wrapper interface
            if self.use_tvm_ffi:
                launch_args = [
                    kernel_m,
                    kernel_n,
                    real_k,
                    kernel_sf_m // 128,
                    kernel_sf_n // 128,
                    sf_k // 4,
                    kernel_a_tensor.data_ptr(),
                    kernel_b_tensor.data_ptr(),
                    kernel_a_sf_tensor.data_ptr(),
                    kernel_b_sf_tensor.data_ptr(),
                    kernel_c_tensor.data_ptr(),
                    alpha_tensor,
                    c_ld_key,
                ]
                compiled_gemm(*launch_args)
            else:
                launch_args = [
                    kernel_m,
                    kernel_n,
                    real_k,
                    kernel_sf_m // 128,
                    kernel_sf_n // 128,
                    sf_k // 4,
                    kernel_a_ptr,
                    kernel_b_ptr,
                    kernel_a_sf_ptr,
                    kernel_b_sf_ptr,
                    c_ptr,
                    alpha_cute_tensor,
                    c_ld_val,
                ]
                launch_args.append(stream)
                compiled_gemm(*launch_args)

            if swap_ab:
                c_tensor = c_tensor.permute(1, 0)
            if fp32_partials:
                self._reduce_split_k_partials(partials, c_tensor, split_k)

            if output_tensor is None:
                if bias is not None:
                    if bias.ndim != 1 or bias.shape[0] != c_tensor.shape[-1]:
                        raise ValueError(
                            f"bias must be a 1-D tensor of shape [N]={c_tensor.shape[-1]}, "
                            f"got shape {tuple(bias.shape)}"
                        )
                    c_tensor.add_(bias)
                return c_tensor
            elif locality_domain_half_gemm:
                # c already written via stride — no copy needed
                return
            else:
                return

    return M31RubinMXFP8Linear
