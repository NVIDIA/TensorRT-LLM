# Visual Generation Examples

See [the VisualGen doc](https://nvidia.github.io/TensorRT-LLM/models/visual-generation.html)
for feature details.

## Layout

| Path | Purpose |
|---|---|
| [`quickstart_example.py`](quickstart_example.py) | Minimal VisualGen API example |
| [`models/`](models/) | Per-model example scripts |
| [`configs/`](configs/) | Shared `VisualGenArgs` YAMLs (used by `--visual_gen_args` and `trtllm-serve`) |
| [`serve/`](serve/) | `trtllm-serve` usage, benchmarking, and clients |

## Usage

```bash
python quickstart_example.py
python models/ltx23.py
python models/ltx23_retake.py --input /path/to/retake_input.mp4
python models/glm_image.py

# With engine config (quant, parallelism, etc.)
# Omit --visual_gen_args and its YAML path to use default settings.
python models/wan_t2v.py --visual_gen_args configs/wan2.2-t2v-fp4-1gpu.yaml
python models/wan_i2v.py --visual_gen_args configs/wan2.2-i2v-fp4-1gpu.yaml --image /path/to/image.png
python models/ltx2.py --visual_gen_args configs/ltx2-1gpu.yaml
# FP8 blockwise config: configs/minimax-h3-fp8-blockwise-1gpu.yaml.
# 2-GPU DiT tensor parallelism config: configs/minimax-h3-bf16-tp2.yaml.
# 2-GPU Ulysses config: configs/minimax-h3-bf16-2gpu.yaml.
python models/minimax_h3.py --model <approved-checkpoint> --visual_gen_args configs/minimax-h3-bf16-1gpu.yaml
# FastH3 8-Step V2 VSA on Blackwell:
python models/fasth3.py --visual_gen_args configs/fasth3-bf16-trtllm-vsa-1gpu.yaml
python models/flux1.py --visual_gen_args configs/flux1-dev-fp4-1gpu.yaml
python models/flux2.py --visual_gen_args configs/flux2-dev-fp4-1gpu.yaml
python models/flux3.py --visual_gen_args configs/flux3-fp4-1gpu.yaml
python models/cosmos3/cosmos3.py --visual_gen_args configs/cosmos3-nano-1gpu.yaml --prompt "A robot arm picks fruit in a grocery store"
python models/qwen_image.py --visual_gen_args configs/qwen-image-fp8-1gpu.yaml
python models/qwen_image_layered.py --visual_gen_args configs/qwen-image-layered-1gpu.yaml --image /path/to/image.png
python models/qwen_image_layered.py --visual_gen_args configs/qwen-image-layered-fp8-1gpu.yaml --image /path/to/image.png
python models/qwen_image_edit.py --visual_gen_args configs/qwen-image-edit-2511-fp8-1gpu.yaml --image /path/to/source.png --prompt "Make the image look like a watercolor painting"
python models/hunyuan_t2v.py --visual_gen_args configs/hunyuan-t2v-fp8-1gpu.yaml
```

The published [MiniMax-H3 checkpoint license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) restricts use by territory; obtain legal approval before downloading or running the weights.

Install deps from the repo root: `pip install -r requirements-dev.txt`.

Output: `.png` for image models; `.mp4` for video models when FFmpeg is installed (otherwise `.avi`).

### LongLive 2.0 text-to-video sessions

Stream a video chunk at a time with LongLive 2.0 5B on one GPU.

```bash
python models/longlive2.py --num-frames 61 --output longlive2.mp4
```

The engine downloads the official merged BF16 checkpoint by default. It downloads
the Wan 2.2 TI2V-5B tokenizer, text encoder, and VAE on first use.
See the [checkpoint revision constants](../../tensorrt_llm/_torch/visual_gen/modeling_v2/models/longlive/checkpoint.py).
Pass `--model` to use a local directory that contains the original `model_bf16.pt` file.
Create the bundle without a Diffusers `model_index.json` or `modular_model_index.json`.
For offline deployment, include the `tokenizer/`, `text_encoder/`, and `vae/`
directories from the `WAN_COMPONENTS_REVISION` snapshot in that directory.

For complete-clip HTTP requests, start
`trtllm-serve Efficient-Large-Model/LongLive-2.0-5B --enable_visual_gen`.
Use the existing [video generation endpoint](serve/README.md).
The reported denoise time includes per-chunk VAE decoding and pixel conversion.

The session produces up to 29 video frames in the first chunk and up to 32 in
each subsequent chunk. It accepts one prompt and generates up to 509 video frames.
Each chunk uses four denoising steps.

### MiniMax-H3 reference-to-video-and-audio

Ref2VA loads `transformer_ref/`; FL2VA and text-only generation use `transformer/`.
Use the converted checkpoint containing both partitions and the shared encoders/VAEs:

```bash
python models/minimax_h3.py --model <approved-checkpoint> \
  --visual_gen_args configs/minimax-h3-ref2va-bf16-1gpu.yaml \
  --image subject.png --audio voice.wav \
  --prompt 'The person in <Picture 1> speaks with the voice in <Audio 1>.' \
  --output_path ref2va.mp4
```

Repeat `--image`, `--video`, or `--audio` for multiple
references (up to 9 images, 3 videos, 3 audio clips, 12 total). Audio alone is not
supported. Video references include their soundtrack when present. Media files
retain their frame/sample rates; PyAV decodes video/audio, and torchaudio is needed
only when audio must be resampled to 32 kHz. References default to images, then
videos, then audio, preserving each list's order. Set `--reference_order video:0
image:0` to change cross-modality order; include every reference exactly once.

The Python API uses existing `MediaRef` slots with role `reference`,
`VisualGenArgs.pipeline_config={"workflow": "ref2va"}`, and optional
`VisualGenParams.extra_params={"reference_order": ["video:0", "image:0"]}`.
The BF16 Ref2VA example uses eager execution and TRTLLM normalization and SwiGLU kernels.
Ref2VA references condition content rather than anchoring the first/last frame;
the default output canvas is 768×1344 regardless of reference dimensions.

### MiniMax-H3 and FastH3 limits

- **Ulysses attention**: MiniMax-H3 with Ulysses supports `VANILLA`, `FA4`, unquantized `FLASHINFER`, `TRTLLM` without a quantized recipe or `skip_softmax`, and `CUTEDSL` with DeCo-Attention (`algorithm: deco_attention`); other recipes are rejected at load.
- **TRTLLM sparse routes**: A per-tensor FP8 recipe runs routed calls unquantized; use a block-scaled Sage recipe (`algorithm: sage_attention`) to quantize Q/K/V. `TRTLLM` attention on MiniMax-H3 is restricted to SM100 and SM103.
- **FastH3**: Supports text-to-video only on one GPU with VSA (`TRTLLM` by default, or `CUTEDSL` on Blackwell up to 4096 tiles) using the checkpoint's `fastvideo_inference.json` schedule.
