# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GPU tests of the cache-levels record codec.

The cold page it writes is read back with the real NVFP4 MLA gather ops in record layout and compared, byte for byte,
with a dequantization written here in numpy without any table or code of the codec.
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as lm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

# GLM-5.2: 78 layers + 1 MTP layer hold the 576-wide latent; 21 full-indexer layers + the MTP layer hold an indexer
# key of 132 bytes per token; 64 tokens per block.
GLM_LAYERS = tuple(range(79))
GLM_INDEX_LAYERS = (0, 1, 2) + tuple(range(6, 75, 4)) + (78,)
GLM_TOKENS = 64
INDEX_BYTES = 132

# ---- independent reference (numpy, arithmetic; shares nothing with the codec) ------------------------------------

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e4m3_to_float(code: np.ndarray) -> np.ndarray:
    code = code.astype(np.int64)
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    magnitude = np.where(
        exponent == 0, mantissa / 512.0, (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    )
    return np.where(code & 0x80, -magnitude, magnitude)


def float_to_e4m3(value: np.ndarray) -> np.ndarray:
    """Nearest E4M3 byte, ties to the even mantissa, saturating at 448; keeps the sign of zero."""
    value = np.asarray(value, dtype=np.float64)
    magnitude = np.abs(value)
    code = np.zeros(value.shape, dtype=np.int64)
    small = magnitude < 2.0**-6
    code[small] = np.rint(magnitude[small] * 512.0).astype(np.int64)
    mantissa, exponent = np.frexp(
        magnitude[~small]
    )  # magnitude = mantissa * 2**exponent, mantissa in [0.5, 1)
    field = np.rint((mantissa * 2.0 - 1.0) * 8.0).astype(np.int64)
    code[~small] = np.minimum(((exponent.astype(np.int64) + 6) << 3) + field, 0x7E)
    return (code | (np.signbit(value).astype(np.int64) << 7)).astype(np.uint8)


def reference_dequantize(records: np.ndarray) -> np.ndarray:
    """``[..., 352]`` fp8rope records -> ``[..., 576]`` FP8 bytes, as the documented record layout says."""
    out = np.empty(records.shape[:-1] + (576,), dtype=np.uint8)
    for block in range(32):
        packed = records[..., 8 * block : 8 * block + 8]
        nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(packed.shape[:-1] + (16,))
        values = np.where(nibbles & 8, -E2M1[nibbles & 7], E2M1[nibbles & 7])
        scale = e4m3_to_float(records[..., 320 + 8 * (block % 4) + block // 4])
        out[..., 16 * block : 16 * block + 16] = float_to_e4m3(values * scale[..., None])
    out[..., 512:] = records[..., 256:320]
    return out


def reference_encode(latent: np.ndarray) -> np.ndarray:
    """``[rows, 576]`` FP8 bytes -> ``[rows, 352]`` records: scale = E4M3(max|x| / 6), value = nearest E2M1."""
    out = np.empty((latent.shape[0], 352), dtype=np.uint8)
    magnitudes = E2M1.astype(np.float32)
    parity = (np.arange(8) % 2).astype(np.int8)
    for start in range(0, latent.shape[0], 2048):
        chunk = latent[start : start + 2048]
        rows = chunk.shape[0]
        nope = e4m3_to_float(chunk[:, :512]).astype(np.float32).reshape(rows, 32, 16)
        scale_code = float_to_e4m3(np.abs(nope).max(axis=-1) / np.float32(6.0))
        scale = e4m3_to_float(scale_code).astype(np.float32)[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(scale > 0, np.abs(nope / scale), np.float32(0.0))
        distance = np.abs(ratio[..., None] - magnitudes)
        nearest = distance.min(axis=-1, keepdims=True)
        # Of two equally near magnitudes take the even code.
        code = np.where(distance == nearest, parity, np.int8(9)).argmin(axis=-1)
        code = (code | ((nope < 0).astype(np.int64) << 3)).reshape(rows, 256, 2)
        record = out[start : start + 2048]
        record[:, :256] = code[:, :, 0] | (code[:, :, 1] << 4)
        record[:, 256:320] = chunk[:, 512:]
        for block in range(32):
            record[:, 320 + 8 * (block % 4) + block // 4] = scale_code[:, block]
    return out


def random_latent_rows(rows: int, rng: np.random.Generator) -> np.ndarray:
    """``[rows, 576]`` FP8 bytes: NoPE blocks spanning the whole E4M3 range, any byte in the RoPE part."""
    block_scale = np.exp2(rng.uniform(-11.0, 7.5, size=(rows, 32, 1)))
    latent = np.empty((rows, 576), dtype=np.uint8)
    latent[:, :512] = float_to_e4m3(rng.standard_normal((rows, 32, 16)) * block_scale).reshape(
        rows, 512
    )
    # Raw codes: every byte except the two NaN encodings 0x7F and 0xFF.
    raw = rng.integers(0, 254, size=(rows // 8, 512), dtype=np.uint8)
    latent[: rows // 8, :512] = raw + (raw >= 127)
    corner = rows // 8
    latent[corner, :512] = 0x00  # zeros
    latent[corner + 1, :512] = 0x80  # negative zeros
    latent[corner + 2, :512] = 0x7E  # 448, the largest value
    latent[corner + 3, :512] = 0xFE  # -448
    latent[corner + 4, :512] = 0x01  # the smallest subnormal: the block scale rounds to 0
    latent[corner + 5, :512] = 0x00
    latent[corner + 5, 0:512:16] = 0xFE  # one large value per block
    latent[:, 512:] = rng.integers(0, 256, size=(rows, 64), dtype=np.uint8)
    return latent


# ---- helpers ----------------------------------------------------------------------------------------------------


def make_pools(slots, layers, index_layers, tokens, seed, index_slot_padding=0):
    rng = np.random.default_rng(seed)
    key = random_latent_rows(slots * len(layers) * tokens, rng).reshape(slots, -1)
    index = rng.integers(
        0,
        256,
        size=(slots, len(index_layers) * tokens * INDEX_BYTES + index_slot_padding),
        dtype=np.uint8,
    )
    return torch.from_numpy(key).cuda(), torch.from_numpy(index).cuda()


def make_lifecycle(key_pool, index_pool, layers, index_layers, tokens, key_order=None):
    """A stand-in for the native ResolvedHotLifecycle; ``key_order[i]`` is the layer stored i-th in the key slot."""
    key_bytes, index_bytes = tokens * 576, tokens * INDEX_BYTES
    key_order = list(layers) if key_order is None else list(key_order)

    def hot(pool, offset, nbytes):
        return SimpleNamespace(
            raw_base=pool.data_ptr() + offset, raw_slot_bytes=pool.shape[1], raw_bytes=nbytes
        )

    out = {}
    for layer in layers:
        out[layer] = {"key": hot(key_pool, key_order.index(layer) * key_bytes, key_bytes)}
        if layer in index_layers:
            out[layer]["index_key"] = hot(
                index_pool, index_layers.index(layer) * index_bytes, index_bytes
            )
    return SimpleNamespace(life_cycle_id=0, layers=out)


def pairs(dst, src):
    return np.ascontiguousarray(np.stack([dst, src], axis=1).astype(np.int32))


def run_codec(provider, state, cold_base, dst, src, stream, encode):
    index = pairs(dst, src)
    call = provider.encode_cold_pages if encode else provider.decode_cold_pages
    call(state, 0, cold_base, index.ctypes.data, len(dst), stream.cuda_stream)
    stream.synchronize()


def gather_rows(cold_base, rows: np.ndarray, num_pool_rows: int) -> np.ndarray:
    """Read record rows with the decode gather op; returns ``[len(rows), 576]`` FP8 bytes."""
    pointers = torch.tensor([[[cold_base, 0], [0, 0]]], dtype=torch.int64)
    mapping = torch.zeros((1, 2), dtype=torch.int32)
    global_indices = torch.from_numpy(rows.astype(np.int32)).cuda().view(-1, 64)
    out = torch.zeros((global_indices.shape[0], 64, 576), dtype=torch.uint8, device="cuda")
    out = out.view(torch.float8_e4m3fn)
    compact = torch.full_like(global_indices, -7)
    torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
        pointers,
        mapping,
        global_indices,
        out,
        compact,
        torch.ones(1, dtype=torch.float32, device="cuda"),
        0,
        lm.RECORD_RESIDUAL_DIM,
        num_pool_rows,
    )
    torch.cuda.synchronize()
    expected_compact = torch.arange(global_indices.numel(), dtype=torch.int32, device="cuda")
    assert torch.equal(compact.view(-1), expected_compact), "the gather dropped a row"
    return out.view(torch.uint8).view(-1, 576).cpu().numpy()


def all_rows(layout, cold_pages, layers, tokens) -> np.ndarray:
    """Row index of every (page, layer, token), in that order."""
    return np.array(
        [
            layout.row_index(page, layer, token)
            for page in cold_pages
            for layer in layers
            for token in range(tokens)
        ],
        dtype=np.int64,
    )


def check_error_bound(original: np.ndarray, restored: np.ndarray) -> float:
    """Each block's error stays within what its scale allows; returns the signal-to-noise ratio in dB."""
    x = e4m3_to_float(original[..., :512]).reshape(-1, 32, 16)
    y = e4m3_to_float(restored[..., :512]).reshape(-1, 32, 16)
    scale = e4m3_to_float(float_to_e4m3(np.abs(x).max(axis=-1) / 6.0))[..., None]
    # 1.5 scales: half the widest E2M1 gap (4 to 6), or the clip of the largest value, plus the E4M3 rounding of
    # the result. 3 * 2^-9: a subnormal scale is off by up to half a step, which clips the largest value by that
    # much; a block whose scale rounds to 0 reads back as zeros and holds nothing larger.
    bound = 1.5 * scale + 3.0 * 2.0**-9
    assert np.all(np.abs(x - y) <= bound), (
        "a value is further from the original than its block scale allows"
    )
    return float(10 * np.log10((x**2).sum() / ((x - y) ** 2).sum()))


def glm_setup(slots, seed=0):
    key_pool, index_pool = make_pools(slots, GLM_LAYERS, GLM_INDEX_LAYERS, GLM_TOKENS, seed)
    provider = lm.CacheLevelsRecordCodecProvider()
    state = lm._CodecState(layer_ids=GLM_LAYERS, tokens_per_block=GLM_TOKENS)
    lifecycle = make_lifecycle(key_pool, index_pool, GLM_LAYERS, GLM_INDEX_LAYERS, GLM_TOKENS)
    provider.configure(state, [lifecycle])
    return provider, state, key_pool, index_pool


# ---- tests ------------------------------------------------------------------------------------------------------


def test_glm52_page_layout() -> None:
    provider, state, key_pool, index_pool = glm_setup(slots=1)
    layout = state.layouts[0]
    assert len(GLM_INDEX_LAYERS) == 22
    assert layout.key_layer_ids == GLM_LAYERS
    assert layout.used_bytes == 79 * 64 * 352 + 22 * 64 * 132 == 1_965_568
    assert layout.cold_page_bytes == 1_965_568 and layout.cold_page_bytes % 352 == 0
    assert layout.cold_page_bytes % 16 == 0 and layout.rows_per_page == 5584
    # One run of 79 contiguous key buffers, one run of 22 contiguous indexer buffers.
    assert [(r.hot_bytes, r.cold_offset, r.cold_bytes) for r in layout.key_regions] == [
        (79 * 64 * 576, 0, 79 * 64 * 352)
    ]
    assert [(r.hot_bytes, r.cold_offset, r.cold_bytes) for r in layout.other_regions] == [
        (22 * 64 * 132, 1_779_712, 185_856)
    ]
    assert layout.other_buffers[0] == (0, "index_key", 1_779_712, 8448)
    assert layout.other_buffers[-1] == (78, "index_key", 1_779_712 + 21 * 8448, 8448)
    assert layout.row_index(3, 41, 5) == 3 * 5584 + 41 * 64 + 5


def test_glm52_encode_gather_decode() -> None:
    slots, cold_pages = 6, 8
    provider, state, key_pool, index_pool = glm_setup(slots)
    layout = state.layouts[0]
    original_key = key_pool.cpu().numpy().reshape(slots, 79, 64, 576)
    original_index = index_pool.cpu().numpy()
    cold = torch.full((cold_pages, layout.cold_page_bytes), 0xA5, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()

    hot_src, cold_dst = [0, 3, 4, 1], [5, 0, 7, 2]
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    blob = cold.cpu().numpy()
    # Timing of a second, identical call (tables and views exist by now); informative only.
    started = time.perf_counter()
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    encode_ms = (time.perf_counter() - started) * 1e3 / len(cold_dst)
    assert np.array_equal(cold.cpu().numpy(), blob)
    assert np.all(blob[[1, 3, 4, 6]] == 0xA5), "encode wrote a cold page it was not given"
    assert np.array_equal(key_pool.cpu().numpy().reshape(original_key.shape), original_key)

    # The records are the ones an independent encoder writes for the same pages.
    records = blob[cold_dst, : 79 * 64 * 352].reshape(4, 79, 64, 352)
    expected_records = reference_encode(original_key[hot_src].reshape(-1, 576)).reshape(
        records.shape
    )
    assert np.array_equal(records, expected_records)
    # (c) cold side: the indexer keys follow the records, unchanged.
    assert np.array_equal(blob[cold_dst, 79 * 64 * 352 :], original_index[hot_src])

    # (a) the decode gather reads every record of the four pages where they lie.
    expected = reference_dequantize(records)
    rows = all_rows(layout, cold_dst, GLM_LAYERS, GLM_TOKENS)
    assert rows.max() < cold_pages * layout.rows_per_page
    gathered = gather_rows(cold.data_ptr(), rows, cold_pages * layout.rows_per_page)
    gathered = gathered.reshape(expected.shape)
    assert np.array_equal(gathered[..., 512:], original_key[hot_src][..., 512:]), "RoPE not exact"
    assert np.array_equal(gathered, expected)
    snr = check_error_bound(original_key[hot_src], gathered)
    print(
        f"GLM-5.2 geometry: 4 pages, {rows.size} rows gathered; NoPE SNR vs FP8 original {snr:.1f} dB"
    )

    # (b) decode into two other hot slots; the slots that were not named keep their bytes.
    hot_dst, cold_src = [5, 2], [7, 0]
    run_codec(provider, state, cold.data_ptr(), hot_dst, cold_src, stream, encode=False)
    started = time.perf_counter()  # a second, identical call, as for the encode timing
    run_codec(provider, state, cold.data_ptr(), hot_dst, cold_src, stream, encode=False)
    decode_ms = (time.perf_counter() - started) * 1e3 / len(hot_dst)
    print(f"codec time per GLM-5.2 page: encode {encode_ms:.1f} ms, decode {decode_ms:.1f} ms")
    restored_key = key_pool.cpu().numpy().reshape(original_key.shape)
    restored_index = index_pool.cpu().numpy()
    source_of = {7: 4, 0: 3}  # cold page -> the hot slot it was encoded from
    for dst, cold_page in zip(hot_dst, cold_src):
        src = source_of[cold_page]
        assert np.array_equal(restored_key[dst], expected[cold_dst.index(cold_page)])
        assert np.array_equal(restored_key[dst][..., 512:], original_key[src][..., 512:])
        assert np.array_equal(restored_index[dst], original_index[src])  # (c) hot side
    for untouched in (0, 1, 3, 4):
        assert np.array_equal(restored_key[untouched], original_key[untouched])
        assert np.array_equal(restored_index[untouched], original_index[untouched])
    assert np.array_equal(cold.cpu().numpy(), blob), "decode changed the cold pages"

    # A decoded page encoded again (level 1 -> level 0 -> level 1) is quantized a second time. Its RoPE and indexer
    # bytes are the same; how many NoPE records come out identical is reported, not required.
    run_codec(provider, state, cold.data_ptr(), [1], [5], stream, encode=True)
    again = cold[1].cpu().numpy()
    assert np.array_equal(again[79 * 64 * 352 :], blob[7][79 * 64 * 352 :])
    first_pass = blob[7][: 79 * 64 * 352].reshape(-1, 352)
    second_pass = again[: 79 * 64 * 352].reshape(-1, 352)
    assert np.array_equal(second_pass[:, 256:320], first_pass[:, 256:320])
    same = float(np.mean(np.all(second_pass == first_pass, axis=1)))
    twice = reference_dequantize(second_pass)
    changed = float(
        np.mean(twice[:, :512] != expected[cold_dst.index(7)].reshape(-1, 576)[:, :512])
    )
    print(
        f"encode(decode(page)): {same:.1%} of {first_pass.shape[0]} records identical; "
        f"{changed:.2%} of NoPE values read back differently after the second pass"
    )


@pytest.mark.parametrize("layer", [0, 41, 78])
def test_glm52_context_gather(layer: int) -> None:
    """The prefill gather takes the page table itself, with the page stride in rows."""
    slots, cold_pages = 5, 6
    provider, state, key_pool, index_pool = glm_setup(slots, seed=1)
    layout = state.layouts[0]
    cold = torch.zeros((cold_pages, layout.cold_page_bytes), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    hot_src, cold_dst = [0, 1, 2, 3, 4], [4, 0, 5, 2, 1]
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    records = cold.cpu().numpy()[:, : 79 * 64 * 352].reshape(cold_pages, 79, 64, 352)
    expected = reference_dequantize(records[:, layer])  # [cold page, token, 576]

    # Request 0 holds blocks at cold pages 4, 0, 5 (170 tokens); request 1 at 2, 1 (128 tokens).
    block_table = torch.tensor([[4, 0, 5], [2, 1, -1]], dtype=torch.int32, device="cuda")
    lengths = [170, 128]
    cu_kv_lengths = torch.tensor([0, 170, 298], dtype=torch.int64, device="cuda")
    rng = np.random.default_rng(7)
    topk = 48
    query_requests = np.array([0, 0, 1, 1, 0], dtype=np.int32)
    local = np.stack(
        [rng.choice(lengths[request], size=topk, replace=False) for request in query_requests]
    ).astype(np.int32)
    local_topk = torch.from_numpy(local).cuda()
    out = torch.zeros((298, 1, 576), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    compact = torch.full_like(local_topk, -7)
    torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather(
        torch.tensor([[[cold.data_ptr(), 0], [0, 0]]], dtype=torch.int64),
        torch.zeros((1, 2), dtype=torch.int32),
        local_topk,
        torch.from_numpy(query_requests).cuda(),
        block_table,
        cu_kv_lengths,
        out,
        compact,
        torch.ones(1, dtype=torch.float32, device="cuda"),
        0,
        298,
        GLM_TOKENS,
        layout.rows_per_page,  # page stride, in rows
        layout.key_layer_ids.index(layer),  # layer position inside the page
        lm.RECORD_RESIDUAL_DIM,
        cold_pages * layout.rows_per_page,
    )
    torch.cuda.synchronize()
    compact = compact.cpu().numpy()
    out = out.view(torch.uint8).view(298, 576).cpu().numpy()
    assert compact.min() >= 0, "the context gather dropped a selected token"
    table = block_table.cpu().numpy()
    for query, request in enumerate(query_requests):
        for column in range(topk):
            token = int(local[query, column])
            page = table[request, token // GLM_TOKENS]
            assert np.array_equal(out[compact[query, column]], expected[page, token % GLM_TOKENS])


def test_padding_split_runs_and_slot_padding() -> None:
    """A page that needs padding, key buffers stored out of layer order (three runs), a padded indexer slot."""
    layers, index_layers, tokens, slots, cold_pages = (0, 1, 2), (1,), 4, 5, 4
    key_pool, index_pool = make_pools(slots, layers, index_layers, tokens, 3, index_slot_padding=72)
    provider = lm.CacheLevelsRecordCodecProvider()
    state = lm._CodecState(layer_ids=layers, tokens_per_block=tokens)
    lifecycle = make_lifecycle(
        key_pool, index_pool, layers, index_layers, tokens, key_order=(2, 1, 0)
    )
    provider.configure(state, [lifecycle])
    layout = state.layouts[0]
    assert len(layout.key_regions) == 3 and layout.used_bytes == 3 * 4 * 352 + 528 == 4752
    assert layout.cold_page_bytes == 4928 and layout.rows_per_page == 14

    original_key = (
        key_pool.cpu().numpy().reshape(slots, 3, tokens, 576)[:, ::-1]
    )  # [slot, layer, token]
    original_index = index_pool.cpu().numpy()
    cold = torch.full((cold_pages, 4928), 0xA5, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    hot_src, cold_dst = [4, 0], [1, 3]
    run_codec(provider, state, cold.data_ptr(), cold_dst, hot_src, stream, encode=True)
    blob = cold.cpu().numpy()
    records = blob[cold_dst, :4224].reshape(2, 3, tokens, 352)
    assert np.array_equal(
        records, reference_encode(original_key[hot_src].reshape(-1, 576)).reshape(records.shape)
    )
    assert np.array_equal(blob[cold_dst, 4224:4752], original_index[hot_src, :528])
    assert np.all(blob[cold_dst, 4752:] == 0) and np.all(blob[[0, 2]] == 0xA5)

    # Gather 64 rows per page: the 12 real ones and, to fill the op's row, repeats of the first.
    expected = reference_dequantize(records)
    rows = all_rows(layout, cold_dst, layers, tokens).reshape(2, 12)
    padded = np.concatenate([rows, np.repeat(rows[:, :1], 52, axis=1)], axis=1).reshape(-1)
    gathered = gather_rows(cold.data_ptr(), padded, cold_pages * 14).reshape(2, 64, 576)[:, :12]
    assert np.array_equal(gathered.reshape(expected.shape), expected)

    run_codec(provider, state, cold.data_ptr(), [2, 1], [3, 1], stream, encode=False)
    restored_key = key_pool.cpu().numpy().reshape(slots, 3, tokens, 576)[:, ::-1]
    restored_index = index_pool.cpu().numpy()
    assert np.array_equal(restored_key[2], expected[1]) and np.array_equal(
        restored_key[1], expected[0]
    )
    assert np.array_equal(restored_index[2, :528], original_index[0, :528])
    assert np.array_equal(restored_index[1, :528], original_index[4, :528])
    # The bytes of the indexer slot past the buffer are not the codec's to write.
    assert np.array_equal(restored_index[:, 528:], original_index[:, 528:])
    for untouched in (0, 3, 4):
        assert np.array_equal(restored_key[untouched], original_key[untouched])


def test_page_beyond_4_gib() -> None:
    """A cold page whose byte offset from the pool base does not fit 32 bits is written and gathered correctly."""
    cold_pages = 2200  # 2200 * 1,965,568 B = 4.03 GiB
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 7 << 30:
        pytest.skip("needs 7 GiB of free GPU memory")
    provider, state, key_pool, index_pool = glm_setup(slots=2, seed=5)
    layout = state.layouts[0]
    assert (cold_pages - 1) * layout.cold_page_bytes > 1 << 32
    cold = torch.zeros((cold_pages, layout.cold_page_bytes), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    original_key = key_pool.cpu().numpy().reshape(2, 79, 64, 576)
    run_codec(provider, state, cold.data_ptr(), [cold_pages - 1, 3], [1, 0], stream, encode=True)
    records = cold[cold_pages - 1, : 79 * 64 * 352].cpu().numpy().reshape(79, 64, 352)
    assert np.array_equal(
        records, reference_encode(original_key[1].reshape(-1, 576)).reshape(79, 64, 352)
    )
    assert int(cold[4 : cold_pages - 1].max()) == 0 and int(cold[:3].max()) == 0
    expected = reference_dequantize(records)
    rows = all_rows(layout, [cold_pages - 1], GLM_LAYERS, GLM_TOKENS)
    assert rows.max() < 2**31
    gathered = gather_rows(cold.data_ptr(), rows, cold_pages * layout.rows_per_page)
    assert np.array_equal(gathered.reshape(expected.shape), expected)
    run_codec(provider, state, cold.data_ptr(), [0], [cold_pages - 1], stream, encode=False)
    assert np.array_equal(key_pool[0].cpu().numpy().reshape(79, 64, 576), expected)


def test_codec_ownership_rules() -> None:
    """Which life cycles the provider takes; everything else keeps the lossless default (None or not owned)."""
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, BufferConfig

    tokens = 8
    latent = lambda: BufferConfig(role="key", size=tokens * 576)  # noqa: E731
    index = lambda: BufferConfig(role="index_key", size=tokens * INDEX_BYTES)  # noqa: E731

    def config(layers):
        return SimpleNamespace(tokens_per_block=tokens, layers=layers)

    def owned(layers, dtype=DataType.FP8, **kwargs):
        provider = lm.CacheLevelsRecordCodecProvider()
        codec = provider.create_cold_page_codec(config(layers), runtime_dtype=dtype, **kwargs)
        return codec, (provider.states[-1].layer_ids if provider.states else None)

    glm_like = [
        AttentionLayerConfig(layer_id=0, buffers=[latent(), index()]),
        AttentionLayerConfig(layer_id=1, buffers=[latent()]),
    ]
    codec, layer_ids = owned(glm_like)
    assert codec is not None and layer_ids == (0, 1)
    assert owned(glm_like, dtype=DataType.BF16) == (None, None)
    assert owned(glm_like, dtype=DataType.NVFP4) == (None, None)
    assert owned(glm_like, is_draft=True) == (None, None)
    # A dense K/V layer in the same life cycle: the life cycle is not taken.
    dense = AttentionLayerConfig(
        layer_id=2,
        buffers=[BufferConfig(role="key", size=4096), BufferConfig(role="value", size=4096)],
    )
    assert owned(glm_like + [dense]) == (None, None)
    # The same layer in a life cycle of its own (a sliding window): only the latent life cycle is taken.
    windowed = AttentionLayerConfig(
        layer_id=2,
        buffers=[BufferConfig(role="key", size=4096), BufferConfig(role="value", size=4096)],
        sliding_window_size=16,
        num_sink_tokens=0,
    )
    codec, layer_ids = owned(glm_like + [windowed])
    assert codec is not None and layer_ids == (0, 1)
