# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""MiniMax-H3 spatial tiling with lossless batching and distribution of decoder tiles.

Single-rank decoding preserves Diffusers' exact per-clip temporal chunking, spatial overlap
geometry, and blending. Distributed decoding (``parallel_vae_size > 1``) shards all temporal
and spatial tiles globally across ranks in deterministic 2-wave overlapped compute/AllGather
execution with CUDA-Graph captured ViT decoder batches and single-pass tile-box-major
vectorized Triton spatial+temporal stitching.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLMiniMaxH3

from tensorrt_llm.logger import logger

from ..ops.vae_u8 import (
    cleanup_vae_attention_caches,
    h3_vae_stitch_boxes,
    h3_vae_stitch_boxes_to_uint8,
    vae_attention_backend_name,
    vae_fast_decode_context,
    vae_rmsnorm_mode_name,
)

# Share of the memory available at decode time that the tiles of one decoder call may occupy.
TILE_DECODE_MEMORY_FRACTION = 0.75
_VAE_STITCH_LUT_CACHE_MAX = 16
_VAE_CG_CACHE_MAX = 16


def available_device_bytes(device: torch.device) -> int:
    """Memory a decoder call can grow into: free on the device plus idle blocks the allocator holds."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _plan_distributed_waves(slots: int, max_wave: int) -> tuple[int, ...]:
    """Pure deterministic partition of per-rank ``slots`` into waves.

    For MiniMax-H3 768x1344x124 on 8 GPUs (196 tiles -> ``slots=25``, ``max_wave=25``), this
    yields the Asymmetric Single-Wave plan ``(25,)``:
      - Ranks 1..7 execute one single ``B=25`` CUDA graph (eliminating low-occupancy ``B=4`` tail
        wave overhead and compute/AllGather SM contention for ~10.6 ms Video VAE speedup).
      - Rank 0 (audio owner) receives the ``25 - (8*25 - 196) = 21`` tiles in one single ``B=21``
        CUDA graph, finishing ~35.5 ms ahead of Ranks 1..7 and running the ~17.3 ms fused FP32
        Audio VAE 100% hidden inside its contention-free lead window.
      - Larger videos with ``slots > max_wave`` fall back to overlapped body + tail waves.
    """
    if slots <= 0:
        return ()
    max_wave = max(1, int(max_wave))
    if slots <= max_wave:
        return (slots,)
    if slots <= 4 or max_wave <= 1:
        waves: list[int] = []
        rem = slots
        while rem > 0:
            w = min(max_wave, rem)
            waves.append(w)
            rem -= w
        return tuple(waves)
    tail = min(max_wave, max(2, min(4, slots // 6)))
    rem = slots - tail
    if rem <= 0:
        return (slots,)
    n_body = (rem + max_wave - 1) // max_wave
    base, extra = divmod(rem, n_body)
    body = [base + (1 if i < extra else 0) for i in range(n_body)]
    return tuple(body + [tail])


def _assign_distributed_tiles(
    total_tiles: int,
    world_size: int,
    wave_plan: tuple[int, ...],
    audio_owner_rank: int | None = None,
) -> tuple[list[list[int]], list[tuple[int, int]], bool]:
    """Assign each global tile ``g`` to ``(owner_rank, slot)`` deterministically across all ranks.

    When ``audio_owner_rank`` is set and all ``total_tiles`` fit without increasing ``slots``:
      - Single-wave ``(25,)`` (``196`` tiles, ``8`` ranks, ``spare = 4``): ``audio_owner_rank``
        receives ``slots - spare = 21`` tiles while the other 7 ranks receive ``25`` tiles,
        giving ``audio_owner_rank`` a ~35.5 ms contention-free lead window for Audio VAE.
      - Multi-wave ``(21, 4)``: ``audio_owner_rank`` receives body-wave tiles only and zero
        tail-wave tiles.
    """
    slots = sum(wave_plan)
    if len(wave_plan) >= 2:
        body_slots = slots - wave_plan[-1]
        use_asym = (
            audio_owner_rank is not None
            and 0 <= audio_owner_rank < world_size
            and total_tiles <= (world_size - 1) * slots + body_slots
        )
    else:
        spare = world_size * slots - total_tiles
        use_asym = (
            audio_owner_rank is not None
            and 0 <= audio_owner_rank < world_size
            and 0 < spare < slots
        )
        body_slots = (slots - spare) if use_asym else slots
    owner_tiles: list[list[int]] = [[] for _ in range(world_size)]
    tile_owner_slot: list[tuple[int, int]] = [(0, 0)] * total_tiles
    g = 0
    for s in range(body_slots):
        for r in range(world_size):
            if g < total_tiles:
                owner_tiles[r].append(g)
                tile_owner_slot[g] = (r, s)
                g += 1
    tail_ranks = [r for r in range(world_size) if not (use_asym and r == audio_owner_rank)]
    for s in range(body_slots, slots):
        for r in tail_ranks:
            if g < total_tiles:
                owner_tiles[r].append(g)
                tile_owner_slot[g] = (r, s)
                g += 1
    assert g == total_tiles, f"Assigned {g} tiles, expected {total_tiles}"
    return owner_tiles, tile_owner_slot, use_asym


def _extract_kept_frames(
    raw: torch.Tensor, kept_ranges: tuple[tuple[int, int], ...]
) -> torch.Tensor:
    """Keep only non-pre-padding pixel frames from each decoded tile ``[B, C, T_clip, H, W]``."""
    if len(kept_ranges) == 1:
        s0, e0 = kept_ranges[0]
        return raw[:, :, s0:e0].contiguous()
    return torch.cat([raw[:, :, s:e] for s, e in kept_ranges], dim=2).contiguous()


@dataclass
class AudioOverlapState:
    """Result state recorded during one overlapped distributed Video/Audio VAE decode."""

    wave_event_recorded: bool = False


class TiledAutoencoderKLMiniMaxH3U8(AutoencoderKLMiniMaxH3):
    """Decode spatial tiles in batches on one rank, or distributed over a process group.

    Single rank (no group, a group of one, or fewer tiles than ranks): equal-size tiles are
    decoded several per decoder call. The ViT decoder treats batch entries independently
    (per-sample attention, per-token norms and projections), so the values match the
    reference loop over tiles. The tiles per call are bounded by
    ``max_tiles_per_decoder_call`` and, once ``calibrate_tile_decode_memory`` has measured one
    tile, by the memory available when the call is made.

    Distributed: every group member decodes the same latents; all temporal and spatial tiles
    are sharded globally across the group, executed in deterministic 2-wave CUDA-graphed
    batches overlapped with async ``all_gather_single`` over kept frames only, and
    reconstructed in a single tile-box-major vectorized Triton stitch pass. Each rank retains
    the complete output. Encoding retains the reference implementation and RNG behavior.
    """

    tile_parallel_group: dist.ProcessGroup | None = None
    # Decoder activations grow linearly with the tiles per call; this bounds them
    # independently of the free memory (used by the single-rank per-clip path).
    max_tiles_per_decoder_call: int = 16
    # Deterministic wave batch bound for the global overlapped distributed decoder path
    # (21 tiles -> M=37,737 -> 148=2x74 2CTA pairs = 100% GB200 wave fill; ~2.5 GiB activations).
    distributed_max_tiles_per_wave: int = 25
    # Peak decoder bytes per latent element of a tile, from calibrate_tile_decode_memory.
    _decode_bytes_per_latent: float | None = None
    _audio_owner_group_rank: int | None = None
    _audio_wave_done_event: torch.cuda.Event | None = None
    _audio_overlap_state: AudioOverlapState | None = None
    _uint8_pixel_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    @contextmanager
    def uint8_output_context(
        self,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> Iterator[None]:
        """Fuse tile stitching directly into ``[B, T, H, W, 3]`` uint8 when distributed."""
        prev = self._uint8_pixel_norm
        self._uint8_pixel_norm = (pixel_mean, pixel_std)
        try:
            yield
        finally:
            self._uint8_pixel_norm = prev

    @contextmanager
    def audio_overlap_context(
        self,
        owner_group_rank: int,
        wave_done_event: torch.cuda.Event | None,
    ) -> Iterator[AudioOverlapState]:
        """Coordinate asymmetric Video VAE body-wave completion with Audio VAE overlap."""
        state = AudioOverlapState()
        prev_owner = self._audio_owner_group_rank
        prev_event = self._audio_wave_done_event
        prev_state = self._audio_overlap_state
        self._audio_owner_group_rank = owner_group_rank
        self._audio_wave_done_event = wave_done_event
        self._audio_overlap_state = state
        try:
            yield state
        finally:
            self._audio_owner_group_rank = prev_owner
            self._audio_wave_done_event = prev_event
            self._audio_overlap_state = prev_state

    def cleanup(self) -> None:
        """Release private Video VAE CUDA graphs, pool handles, capture stream, and stitch LUTs."""
        cg_cache = getattr(self, "_vae_cg_cache", None)
        if cg_cache is not None:
            cg_cache.clear()
        self._vae_cg_pool = None
        self._vae_cg_stream = None
        lut_cache = getattr(self, "_vae_stitch_box_lut_cache", None)
        if lut_cache is not None:
            lut_cache.clear()
        cleanup_vae_attention_caches()

    def configure_parallel(self, group: dist.ProcessGroup | None = None) -> None:
        """Enable tile parallelism using the loaded VAE's spatial geometry."""
        if group is None:
            self.tile_parallel_group = None
            return
        for size, overlap in (
            (self.tile_sample_min_height, self.tile_sample_min_overlap_height),
            (self.tile_sample_min_width, self.tile_sample_min_overlap_width),
        ):
            if size <= 0 or overlap <= 0 or overlap >= size:
                raise ValueError("VAE tile overlap must be positive and smaller than tile size.")
            if size % self.spatial_compression_ratio or overlap % self.spatial_compression_ratio:
                raise ValueError("VAE tile geometry must align to the spatial compression ratio.")
        self.use_tiling = True
        self.tile_parallel_group = group

    @torch.inference_mode()
    def calibrate_tile_decode_memory(self) -> None:
        """Measure the decoder's peak memory for one tile of this VAE's tile geometry.

        Decodes one zero tile of ``tile_sample_min_height x tile_sample_min_width`` pixels over
        one temporal clip under the fp16 autocast the pipeline decodes with, and keeps the peak
        bytes per latent element, input included. The decoder runs eagerly here, before any
        ``torch.compile``, so the figure is an upper bound for the compiled decoder. Resets the
        device's peak-memory statistics, so call it once after loading rather than while a
        request is being accounted. Without calibration only ``max_tiles_per_decoder_call``
        bounds a batch. Does nothing off the GPU.
        """
        device = next(self.decoder.parameters()).device
        if device.type != "cuda":
            return
        ratio = self.spatial_compression_ratio
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        tile = torch.zeros(
            (
                1,
                self.config.latent_channels,
                self.tokens_chunk_size + self.token_overlap,
                self.tile_sample_min_height // ratio,
                self.tile_sample_min_width // ratio,
            ),
            device=device,
        )
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            self.decoder(self.post_quant_conv(tile))
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - allocated
        self._decode_bytes_per_latent = peak / tile.numel()
        logger.info(
            f"MiniMax-H3 VAE decode: one {tuple(tile.shape[2:])} latent tile peaks at "
            f"{peak / 2**20:.0f} MiB, {available_device_bytes(device) / 2**30:.1f} GiB available "
            f"at load; up to {self.max_tiles_per_decoder_call} tiles per call."
        )

    def _tiles_per_decoder_call(self, tile: torch.Tensor, remaining: int) -> int:
        """Tiles for the next decoder call: the upper bound, cut to what the available memory holds.

        The count varies with the available memory and on the last chunk, so the decoder's
        batch dimension is dynamic; the compiled decoder blocks must not pin it. The fraction
        of the memory left unused covers the gathered output tiles of the distributed path.
        """
        count = min(self.max_tiles_per_decoder_call, remaining)
        if self._decode_bytes_per_latent and tile.device.type == "cuda":
            per_tile = self._decode_bytes_per_latent * tile.numel()
            budget = available_device_bytes(tile.device) * TILE_DECODE_MEMORY_FRACTION
            count = min(count, int(budget // per_tile))
        return max(1, count)

    def _group_tiles_per_decoder_call(
        self, tile: torch.Tensor, remaining: int, group: dist.ProcessGroup
    ) -> int:
        """The smallest ``_tiles_per_decoder_call`` over the group, so every rank gathers equal batches."""
        count = torch.tensor(self._tiles_per_decoder_call(tile, remaining), device=tile.device)
        dist.all_reduce(count, op=dist.ReduceOp.MIN, group=group)
        return int(count.item())

    def _tile_geometry(
        self, z: torch.Tensor
    ) -> tuple[list[tuple[int, int, int, int]], int, list[int], list[int]]:
        """Latent tile boxes (y, h, x, w) in row-major order, the column count and the overlaps."""
        ratio = self.spatial_compression_ratio
        height, width = z.shape[-2] * ratio, z.shape[-1] * ratio
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(
            width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            (y // ratio, h // ratio, x // ratio, w // ratio)
            for y, h in zip(y_starts, y_lengths)
            for x, w in zip(x_starts, x_lengths)
        ]
        return tiles, len(x_starts), y_overlaps, x_overlaps

    def _decoder_graph_key(
        self,
        batch_tiles: int,
        channels: int,
        t_clip_lat: int,
        h_lat: int,
        w_lat: int,
        dtype: torch.dtype,
        device: torch.device,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
        kept_ranges: tuple[tuple[int, int], ...],
    ) -> tuple | None:
        first_param = next(self.decoder.parameters(), None)
        if first_param is None or first_param.device != device:
            return None
        blocks = getattr(self.decoder, "transformer_blocks", None)
        first_block_id = id(blocks[0]) if blocks and len(blocks) > 0 else 0
        return (
            batch_tiles,
            channels,
            t_clip_lat,
            h_lat,
            w_lat,
            dtype,
            device,
            autocast_enabled,
            autocast_dtype,
            kept_ranges,
            int(first_param.data_ptr()),
            first_block_id,
            vae_attention_backend_name(),
            vae_rmsnorm_mode_name(),
        )

    def _ensure_decoder_graphs_captured(
        self,
        needed_batch_sizes: list[int],
        channels: int,
        t_clip_lat: int,
        h_lat: int,
        w_lat: int,
        dtype: torch.dtype,
        device: torch.device,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
        kept_ranges: tuple[tuple[int, int], ...],
    ) -> None:
        """Warm up and capture missing Video VAE decoder CUDA graphs before async NCCL waves."""
        if (
            device.type != "cuda"
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or not needed_batch_sizes
        ):
            return

        cache = getattr(self, "_vae_cg_cache", None)
        if cache is None:
            cache = {}
            self._vae_cg_cache = cache

        missing: list[tuple[int, tuple]] = []
        for b_sz in needed_batch_sizes:
            key = self._decoder_graph_key(
                b_sz,
                channels,
                t_clip_lat,
                h_lat,
                w_lat,
                dtype,
                device,
                autocast_enabled,
                autocast_dtype,
                kept_ranges,
            )
            if key is not None and key not in cache:
                missing.append((b_sz, key))
        if not missing:
            return

        if len(cache) + len(missing) > _VAE_CG_CACHE_MAX:
            cache.clear()

        pool = getattr(self, "_vae_cg_pool", None)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._vae_cg_pool = pool

        capture_stream = getattr(self, "_vae_cg_stream", None)
        if capture_stream is None or capture_stream.device != device:
            capture_stream = torch.cuda.Stream(device=device)
            self._vae_cg_stream = capture_stream

        # Ensure all streams are idle during one-time warmup graph capture.
        torch.cuda.synchronize(device)

        ac_dtype = autocast_dtype if autocast_dtype is not None else torch.float16
        for b_sz, key in missing:
            try:
                static_in = torch.zeros(
                    (b_sz, channels, t_clip_lat, h_lat, w_lat),
                    dtype=dtype,
                    device=device,
                )
                with (
                    torch.inference_mode(),
                    torch.cuda.stream(capture_stream),
                    torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=autocast_enabled),
                    vae_fast_decode_context(True),
                ):
                    for _ in range(2):
                        _extract_kept_frames(
                            self.decoder(self.post_quant_conv(static_in)), kept_ranges
                        )
                capture_stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with (
                    torch.inference_mode(),
                    torch.cuda.graph(graph, pool=pool, stream=capture_stream),
                    torch.autocast(device_type="cuda", dtype=ac_dtype, enabled=autocast_enabled),
                    vae_fast_decode_context(True),
                ):
                    static_out = _extract_kept_frames(
                        self.decoder(self.post_quant_conv(static_in)), kept_ranges
                    )
                capture_stream.synchronize()
                cache[key] = (graph, static_in, static_out)
                logger.info(
                    f"MiniMax-H3 Video VAE: captured CUDA graph for wave batch={b_sz} "
                    f"latent={tuple(static_in.shape)} -> kept={tuple(static_out.shape)}."
                )
            except Exception as exc:
                logger.warning(
                    f"MiniMax-H3 Video VAE CUDA graph capture failed for batch={b_sz} ({exc}); "
                    "falling back to eager/compiled wave execution."
                )
                cache[key] = False

    def _run_decoder_wave(
        self,
        batch_z: torch.Tensor,
        kept_ranges: tuple[tuple[int, int], ...],
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Decode one wave of tiles via cached CUDA Graph (falling back to direct call)."""
        cache = getattr(self, "_vae_cg_cache", None)
        if cache:
            key = self._decoder_graph_key(
                int(batch_z.shape[0]),
                int(batch_z.shape[1]),
                int(batch_z.shape[2]),
                int(batch_z.shape[3]),
                int(batch_z.shape[4]),
                batch_z.dtype,
                batch_z.device,
                autocast_enabled,
                autocast_dtype,
                kept_ranges,
            )
            entry = cache.get(key) if key is not None else None
            if entry and entry is not False:
                graph, static_in, static_out = entry
                static_in.copy_(batch_z)
                graph.replay()
                return static_out
        with vae_fast_decode_context(True):
            return _extract_kept_frames(self.decoder(self.post_quant_conv(batch_z)), kept_ranges)

    def _get_stitch_box_luts(
        self,
        *,
        height: int,
        width: int,
        tile_h: int,
        tile_w: int,
        y_starts: list[int],
        y_overlaps: list[int],
        x_starts: list[int],
        x_overlaps: list[int],
        num_chunks: int,
        pad_tokens: int,
        z_frames_padded: int,
        l_main: int,
        l_ov: int,
        world_size: int,
        wave_plan: tuple[int, ...],
        audio_owner_rank: int | None,
        tile_owner_slot: list[tuple[int, int]],
        device: torch.device,
    ):
        """Build and cache tile-box descriptors, temporal LUTs, and flat tile indices on ``device``."""
        cache = getattr(self, "_vae_stitch_box_lut_cache", None)
        if cache is None:
            cache = {}
            self._vae_stitch_box_lut_cache = cache

        key = (
            height,
            width,
            tile_h,
            tile_w,
            tuple(y_starts),
            tuple(y_overlaps),
            tuple(x_starts),
            tuple(x_overlaps),
            num_chunks,
            pad_tokens,
            z_frames_padded,
            l_main,
            l_ov,
            world_size,
            wave_plan,
            audio_owner_rank,
            device,
        )
        entry = cache.get(key)
        if entry is not None:
            return entry

        rows = len(y_starts)
        cols = len(x_starts)
        num_spatial = rows * cols
        total_tiles = num_chunks * num_spatial

        slot_to_wave: list[tuple[int, int, int]] = []
        ss = 0
        for w_slots in wave_plan:
            for s_off in range(w_slots):
                slot_to_wave.append((ss, w_slots, s_off))
            ss += w_slots

        tile_lut_host = [0] * total_tiles
        for g in range(total_tiles):
            owner_rank, slot = tile_owner_slot[g]
            w_ss, w_slots, s_off = slot_to_wave[slot]
            tile_lut_host[g] = w_ss * world_size + owner_rank * w_slots + s_off

        # Disjoint spatial output box descriptors (length num_spatial = rows * cols)
        box_y0: list[int] = []
        box_h: list[int] = []
        box_x0: list[int] = []
        box_w: list[int] = []
        box_y_ov: list[int] = []
        box_top_sp: list[int] = []
        box_x_ov: list[int] = []
        box_left_sp: list[int] = []
        for i in range(rows):
            y0 = y_starts[i]
            bh = (y_starts[i + 1] if i < rows - 1 else height) - y0
            y_ov_top = min(tile_h, y_overlaps[i - 1]) if i > 0 else 0
            for j in range(cols):
                x0 = x_starts[j]
                bw = (x_starts[j + 1] if j < cols - 1 else width) - x0
                x_ov_left = min(tile_w, x_overlaps[j - 1]) if j > 0 else 0
                box_y0.append(y0)
                box_h.append(bh)
                box_x0.append(x0)
                box_w.append(bw)
                box_y_ov.append(y_ov_top)
                box_top_sp.append((i - 1) * cols + j if i > 0 else -1)
                box_x_ov.append(x_ov_left)
                box_left_sp.append(i * cols + (j - 1) if j > 0 else -1)
        max_box_h = max(box_h)
        max_box_w = max(box_w)

        # Temporal LUTs
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        tokens_chunk_size = self.tokens_chunk_size
        frame_overlap = self.frame_overlap

        t_out_raw = num_chunks * l_main + (l_ov if token_drop > 0 else 0)
        if pad_tokens > 0:
            intra_tail = self.config.clip_length % temporal_ratio
            num_before = z_frames_padded - pad_tokens
            pad_frames = sum(
                intra_tail
                if intra_tail and (num_before + k) % tokens_chunk_size == 0
                else temporal_ratio
                for k in range(pad_tokens)
            )
            t_out = t_out_raw - pad_frames
        else:
            t_out = t_out_raw

        t_cb = [0] * t_out
        t_fb = [0] * t_out
        t_ca = [-1] * t_out
        t_fa = [0] * t_out
        t_w = [1.0] * t_out
        for t in range(t_out):
            c_idx, r = divmod(t, l_main)
            if c_idx < num_chunks:
                t_cb[t] = c_idx
                t_fb[t] = r
                if token_drop > 0 and c_idx > 0 and r < frame_overlap:
                    ov_len = min(l_ov, l_main, frame_overlap)
                    if r < ov_len:
                        t_ca[t] = c_idx - 1
                        t_fa[t] = l_main + r
                        t_w[t] = r / ov_len
            else:
                t_cb[t] = num_chunks - 1
                t_fb[t] = l_main + r

        def _i32(vals: list[int]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.int32, device=device)

        def _f32(vals: list[float]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.float32, device=device)

        entry = (
            _i32(tile_lut_host),
            (
                _i32(box_y0),
                _i32(box_h),
                _i32(box_x0),
                _i32(box_w),
                _i32(box_y_ov),
                _i32(box_top_sp),
                _i32(box_x_ov),
                _i32(box_left_sp),
            ),
            (_i32(t_cb), _i32(t_fb), _i32(t_ca), _i32(t_fa), _f32(t_w)),
            max_box_h,
            max_box_w,
        )
        if len(cache) >= _VAE_STITCH_LUT_CACHE_MAX:
            cache.clear()
        cache[key] = entry
        return entry

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        """Use exact stock single-rank decode when unparallelized; global overlapped decode when distributed."""
        group = self.tile_parallel_group
        if not self.use_tiling or group is None or dist.get_world_size(group) <= 1:
            return super()._decode(z)
        return self._decode_distributed_global(z, group)

    def _decode_distributed_global(self, z: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        """Global temporal+spatial sharding, CUDA-graphed 2-wave overlap, and coalesced box stitch."""
        overlap_state = self._audio_overlap_state
        if overlap_state is not None:
            overlap_state.wave_event_recorded = False
        if z.device.type != "cuda":
            return super()._decode(z)

        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio
        frame_pre_padding = self.frame_pre_padding
        token_overlap = self.token_overlap

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if num_chunks <= 0:
            return super()._decode(z)

        z_work = (
            torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
            if pad_tokens > 0
            else z
        )

        ratio = self.spatial_compression_ratio
        height, width = z_work.shape[-2] * ratio, z_work.shape[-1] * ratio
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(
            width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            (y // ratio, h // ratio, x // ratio, w // ratio)
            for y, h in zip(y_starts, y_lengths)
            for x, w in zip(x_starts, x_lengths)
        ]
        num_spatial = len(tiles)
        total_tiles = num_chunks * num_spatial
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)

        tile_shapes = {(h_l, w_l) for _, h_l, _, w_l in tiles}
        t_clip_lat = tokens_chunk_size + token_overlap
        t_clip_pix = t_clip_lat * temporal_ratio
        if (
            len(tile_shapes) != 1
            or total_tiles < world_size
            or z_work.shape[2] < (num_chunks - 1) * tokens_chunk_size + t_clip_lat
        ):
            return super()._decode(z)

        r0 = (frame_pre_padding, min(chunk_num_frames, t_clip_pix))
        l_main = r0[1] - r0[0]
        if token_drop > 0:
            r1 = (chunk_num_frames + frame_pre_padding, min(2 * chunk_num_frames, t_clip_pix))
            l_ov = r1[1] - r1[0]
            kept_ranges: tuple[tuple[int, int], ...] = (r0, r1)
        else:
            l_ov = 0
            kept_ranges = (r0,)
        if l_main <= 0 or (token_drop > 0 and l_ov <= 0):
            return super()._decode(z)

        h_lat, w_lat = next(iter(tile_shapes))
        batch, c_lat = int(z_work.shape[0]), int(z_work.shape[1])
        slots = (total_tiles + world_size - 1) // world_size

        # Pure deterministic wave plan agreed identically across all ranks (zero collectives).
        max_wave = min(self.distributed_max_tiles_per_wave, slots)
        wave_plan = _plan_distributed_waves(slots, max_wave)

        audio_owner_rank = self._audio_owner_group_rank
        owner_tiles, tile_owner_slot, use_asym = _assign_distributed_tiles(
            total_tiles, world_size, wave_plan, audio_owner_rank
        )
        effective_audio_owner = audio_owner_rank if use_asym else None
        own_indices = owner_tiles[rank]

        wave_spans: list[tuple[int, int]] = []
        ss = 0
        for w_slots in wave_plan:
            wave_spans.append((ss, w_slots))
            ss += w_slots

        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None

        # Pre-capture any missing CUDA graphs BEFORE launching any async NCCL collectives.
        needed_batch_sizes = sorted(
            {
                len(own_indices[s : s + w]) * batch
                for s, w in wave_spans
                if len(own_indices[s : s + w]) > 0
            }
        )
        self._ensure_decoder_graphs_captured(
            needed_batch_sizes,
            c_lat,
            t_clip_lat,
            h_lat,
            w_lat,
            z_work.dtype,
            z_work.device,
            autocast_enabled,
            autocast_dtype,
            kept_ranges,
        )

        gathered_flat: torch.Tensor | None = None
        pending_comms: list[tuple[dist.Work, torch.Tensor]] = []
        c_out = t_kept = tile_h = tile_w = 0
        out_dtype: torch.dtype | None = None
        audio_wave_event = self._audio_wave_done_event
        all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)

        for wave_idx, (slot_start, w_slots) in enumerate(wave_spans):
            wave_own = own_indices[slot_start : slot_start + w_slots]
            n_local = len(wave_own)
            local_kept: torch.Tensor | None = None
            if n_local > 0:
                chunk_tensors = []
                for g in wave_own:
                    c_idx, sp_idx = divmod(g, num_spatial)
                    t0 = c_idx * tokens_chunk_size
                    y0, h0, x0, w0 = tiles[sp_idx]
                    chunk_tensors.append(
                        z_work[:, :, t0 : t0 + t_clip_lat, y0 : y0 + h0, x0 : x0 + w0]
                    )
                batch_z = torch.cat(chunk_tensors, dim=0)
                local_kept = self._run_decoder_wave(
                    batch_z, kept_ranges, autocast_enabled, autocast_dtype
                )
                if gathered_flat is None:
                    _, c_out, t_kept, tile_h, tile_w = local_kept.shape
                    out_dtype = local_kept.dtype
                    gathered_flat = torch.empty(
                        (world_size * slots, batch, c_out, t_kept, tile_h, tile_w),
                        dtype=out_dtype,
                        device=z_work.device,
                    )

            assert gathered_flat is not None and out_dtype is not None
            send_buf = torch.empty(
                (w_slots, batch, c_out, t_kept, tile_h, tile_w),
                dtype=out_dtype,
                device=z_work.device,
            )
            if n_local > 0:
                assert local_kept is not None
                send_buf[:n_local].copy_(
                    local_kept.view(n_local, batch, c_out, t_kept, tile_h, tile_w)
                )
            if n_local < w_slots:
                send_buf[n_local:].zero_()

            out_w = gathered_flat[
                slot_start * world_size : (slot_start + w_slots) * world_size
            ].view(world_size, w_slots, batch, c_out, t_kept, tile_h, tile_w)
            work = all_gather_single(out_w, send_buf, group=group, async_op=True)
            pending_comms.append((work, send_buf))

            # On the audio-owner rank, mark the exact end of body compute so Audio VAE can start
            # cleanly on audio_stream during the tail wave with zero Video/Audio SM contention.
            if (
                effective_audio_owner is not None
                and rank == effective_audio_owner
                and audio_wave_event is not None
                and (
                    (len(wave_spans) == 1 and wave_idx == 0)
                    or (len(wave_spans) >= 2 and wave_idx == len(wave_spans) - 2)
                )
            ):
                audio_wave_event.record(torch.cuda.current_stream(z_work.device))
                if overlap_state is not None:
                    overlap_state.wave_event_recorded = True

        # Stream-order all async AllGathers ahead of the single-pass coalesced box stitch.
        for work, _ in pending_comms:
            work.wait()
        pending_comms.clear()

        assert gathered_flat is not None
        tile_lut, box_luts, t_luts, max_box_h, max_box_w = self._get_stitch_box_luts(
            height=height,
            width=width,
            tile_h=tile_h,
            tile_w=tile_w,
            y_starts=y_starts,
            y_overlaps=y_overlaps,
            x_starts=x_starts,
            x_overlaps=x_overlaps,
            num_chunks=num_chunks,
            pad_tokens=pad_tokens,
            z_frames_padded=int(z_work.shape[2]),
            l_main=l_main,
            l_ov=l_ov,
            world_size=world_size,
            wave_plan=wave_plan,
            audio_owner_rank=effective_audio_owner,
            tile_owner_slot=tile_owner_slot,
            device=z_work.device,
        )
        pixel_norm = self._uint8_pixel_norm
        if pixel_norm is not None and h3_vae_stitch_boxes_to_uint8.can_use(
            gathered_flat, tile_lut, box_luts, t_luts
        ):
            return h3_vae_stitch_boxes_to_uint8(
                gathered_flat,
                tile_lut,
                box_luts,
                t_luts,
                height,
                width,
                max_box_h,
                max_box_w,
                pixel_norm[0],
                pixel_norm[1],
            )
        if h3_vae_stitch_boxes.can_use(gathered_flat, tile_lut, box_luts, t_luts):
            return h3_vae_stitch_boxes(
                gathered_flat,
                tile_lut,
                box_luts,
                t_luts,
                height,
                width,
                max_box_h,
                max_box_w,
            )
        return h3_vae_stitch_boxes.reference(
            gathered_flat,
            tile_lut,
            box_luts,
            t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
        )

    def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_tiling:
            return super()._decode_clip(z)
        tiles, columns, y_overlaps, x_overlaps = self._tile_geometry(z)
        group = self.tile_parallel_group
        world_size = 1 if group is None else dist.get_world_size(group)
        if world_size == 1 or len(tiles) < world_size:
            decoded = self._decode_tiles_batched(z, tiles)
        else:
            decoded = self._decode_tiles_distributed(z, tiles, group)
        rows = [decoded[i : i + columns] for i in range(0, len(tiles), columns)]
        return self._stitch_tiles(rows, y_overlaps, x_overlaps)

    def _decode_tiles_batched(
        self, z: torch.Tensor, tiles: list[tuple[int, int, int, int]]
    ) -> list[torch.Tensor]:
        """Decode every tile on this rank, equal-size tiles several per decoder call.

        Unequal tiles, which the splitter does not produce, get one call each.
        """
        latents = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles]
        if len({tuple(t.shape) for t in latents}) != 1:
            return [self.decoder(self.post_quant_conv(t)) for t in latents]
        batch = z.shape[0]
        decoded: list[torch.Tensor] = []
        start = 0
        while start < len(latents):
            count = self._tiles_per_decoder_call(latents[0], len(latents) - start)
            chunk = torch.cat(latents[start : start + count], dim=0)
            decoded.extend(self.decoder(self.post_quant_conv(chunk)).split(batch, dim=0))
            start += count
        return decoded

    def _decode_tiles_distributed(
        self,
        z: torch.Tensor,
        tiles: list[tuple[int, int, int, int]],
        group: dist.ProcessGroup,
    ) -> list[torch.Tensor]:
        """Decode every ``world_size``-th tile on this rank in batches and gather each batch.

        Tile ``i`` belongs to rank ``i % world_size``. Ranks decode their tiles ``count`` at a
        time, with ``count`` agreed over the group once per clip, and gather after every batch,
        so the temporary communication storage is ``world_size * count`` tiles. A rank whose
        tiles run out before the others sends zeros and keeps joining the gathers, so
        non-divisible tile counts cannot hang.
        """
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        # _split_tiles gives equal-sized tiles, including the final row/column.
        own = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles[rank::world_size]]
        waves = (len(tiles) + world_size - 1) // world_size
        count = self._group_tiles_per_decoder_call(own[0], waves, group)
        batch = z.shape[0]
        decoded_tiles: list[torch.Tensor] = [z.new_empty(0)] * len(tiles)
        for start in range(0, waves, count):
            chunk = own[start : start + count]
            if chunk:
                local = self.decoder(self.post_quant_conv(torch.cat(chunk, dim=0))).contiguous()
            else:
                # Every rank owns at least waves - 1 tiles, so only a last batch can be empty
                # and the previous batch has set local's tile geometry.
                local = local[:0]
            pad = (min(count, waves - start) - len(chunk)) * batch
            if pad:
                local = torch.cat([local, local.new_zeros((pad, *local.shape[1:]))], dim=0)
            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local, group=group)
            for offset, received in enumerate(gathered):
                for wave, tile in enumerate(received.split(batch, dim=0), start=start):
                    index = wave * world_size + offset
                    if index < len(tiles):
                        decoded_tiles[index] = tile
        return decoded_tiles
