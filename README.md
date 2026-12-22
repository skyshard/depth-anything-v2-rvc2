# Depth Anything V2 Small on an OAK (RVC2 / Myriad X)

[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) Small (ViT-S, 24.8 M parameters, Apache-2.0) running on the
Myriad X of an OAK-D / OAK-D Lite, beside on-device stereo depth. The weights are the original
ones, unchanged and not fine-tuned. Only the graph is rebuilt, so the RVC2's compiler maps it onto
hardware that can run it.

Luxonis lists this model for RVC4 (OAK4) only. Exported directly for RVC2, it compiles, but it runs
far too slowly and then crashes the device.

| Blob (in Releases) | Input | Alone | Beside stereo (7 shaves) | One frame, host→OAK→host |
|---|---|---|---|---|
| `dam_182x238_erf_u8bgr_*sh.blob` | 238×182 BGR888p | 5.3 fps | 5.4 fps, stereo stays at 15 fps | 191 ms |
| `dam_252x336_erf_u8bgr_*sh.blob` | 336×252 BGR888p | 2.3 fps | 2.4 fps, stereo stays at 15 fps | 423 ms |

Measured on an OAK-D Lite over USB with DepthAI 3.13. The stereo is the ROBOTICS preset at 640×400,
15 fps. The model uses 56–77 MB of the 333 MB of DDR available to the pipeline. On 14 indoor photos
the OAK's output has a correlation of ≥ 0.997 with the original PyTorch model's (median 1.0; median
difference 0.3–0.4% of the output's range, fp16). Both run at the same input size: this measures the
port, not what the small input loses against the original's 518×518.

The output is relative inverse depth ("disparity", larger = nearer), 1×H×W, like the original
model's. Scale and shift are unknown per frame, so fit them to something metric, for example the
stereo depth or a known floor plane.

## Why the straight export fails, and the fix

The Myriad X has two kinds of compute: the neural compute engine (NCE), which runs convolutions, and
16 SHAVE vector cores, which run everything else. In a ViT, every Linear acts on a token sequence
`[1, N, C]`. OpenVINO 2022.1's compiler turns each of these into a Gemm, which runs on the SHAVEs.
Timings for one ViT-S layer at 222 tokens:

| One layer, 222 tokens | Linear as Gemm (SHAVEs) | Linear as 1×1 conv (NCE) |
|---|---|---|
| MLP (fc1, GELU, fc2) | 86 ms | 5 ms |
| Attention (qkv, softmax, out) | 52 ms | 12 ms |

The whole model exported straight from the original crashed the device
(`RTEMS_FATAL_SOURCE_INVALID_HEAP_FREE`). `export.py` rebuilds it with the same weights:

- The tokens stay in the layout `[1, 384, 1, N]` (channels first) from the patch embedding on.
- Every Linear (q, k, v, out, fc1, fc2) is a 1×1 `Conv2d` with the Linear's weights.
- LayerNorm is taken over the channel dim, with its weight and bias shaped `(1, C, 1, 1)`.
- The 6 heads are reshapes of the channel axis, `(6, 64, N)`. Attention is two MatMuls and a softmax.
- The position embedding is interpolated once for the chosen input size and stored as a constant.
  The original interpolates it bicubically in every forward pass.
- Layers 3, 6, 9 and 12 go through the final LayerNorm and drop the CLS token. They then enter the
  original DPT neck and head as `[1, 384, H/14, W/14]` maps.
- The attention is plain eager math: opset 12, which these compilers need, has no fused attention op.
- The tokens (patches + CLS) are padded to a multiple of 32, and the pad keys are masked out of the
  softmax, so the result is exact. The two attention MatMuls run on the SHAVEs, and their kernels
  want aligned sizes. At 182×238 there are 222 tokens:

  | Tokens | 222 | 228 | 232 | 240 | **224** | 256 |
  |---|---|---|---|---|---|---|
  | fps | 3.90 | 3.98 | 4.63 | 4.92 | **5.12** | 4.73 |

- The ONNX is not run through onnxsim. It folds GELU's ×0.5 into the next conv, and then Model
  Optimizer no longer recognises the GELU, so it runs 4 separate ops instead of its own `Gelu`
  (3.61 → 3.90 fps).

On the CPU the rebuild matches the original to within 2e-5 of the output's peak.

Where the time goes at 182×238 (6 SHAVEs). Each figure is what the frame saved when that part was
removed; those variants are for timing only and give wrong outputs.

| Part | Straight rebuild | With GELU fused and 224 tokens |
|---|---|---|
| Attention MatMuls, softmax, transposes | 111 ms | 58 ms |
| GELU | 29 ms | fused |
| DPT neck and head | 25 ms | 37 ms |
| LayerNorm statistics | 13 ms | not re-measured |
| Frame | 277 ms | 195 ms |

What didn't help:
- Laying the tokens out as a 2-D grid for the 1×1 convs: 14×16, 7×32 and 4×56 were all slower.
- Six 2-D matmuls in place of one batched matmul.
- Transposing k instead of the attention matrix.
- The Myriad's built-in MVN for LayerNorm: it can't normalise over channels alone.
- Computing the head's last 3×3 conv at half resolution is 9% faster, but it softens edges (11%
  median worst-pixel error), so it isn't used.
- One fused q/k/v conv (384→1152) and a split: slower (5.7 vs 5.9 fps alone, 7 shaves).
- Folding the attention's ×1/8 into q's weights: no change; Model Optimizer already folds it.
- Scores computed as kᵀq with the softmax over the keys, so the attention matrix needs no
  transpose: no change.

GELU: the exact erf form costs nothing extra on the device. The tanh approximation is 0.4% off, and
`x·sigmoid(1.702x)` is 25% off. Use `--gelu erf`, the default.

### Camera input: don't use Model Optimizer's `--mean_values/--scale_values`

The usual way to feed an OAK camera's U8 frames straight to a blob is to pass the normalisation to
Model Optimizer. Here that gives garbage, with correlations down to −0.9. Model Optimizer folds the
1/58 scale into the 14×14 patch conv's weights, which pushes **49% of them below fp16's smallest
normal number (6.1e-5)**. The Myriad flushes such subnormal values to zero.

`export.py --u8bgr` does the normalisation inside the model instead, followed by a clamp to ±8.
The clamp is a no-op, but nothing linear folds through it, so the patch weights keep their original
size. It also swaps BGR to RGB by permuting the patch conv's input channels, which is exact. The
blob then takes DepthAI's `BGR888p` frames directly.

## Use

```python
import depthai as dai  # 3.x
p = dai.Pipeline()
cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
nn = p.create(dai.node.NeuralNetwork)
nn.setBlobPath("dam_182x238_erf_u8bgr_6sh.blob")
cam.requestOutput((238, 182), type=dai.ImgFrame.Type.BGR888p).link(nn.input)
q = nn.out.createOutputQueue()
p.start()
disparity = q.get().getFirstTensor().reshape(182, 238)  # relative inverse depth
```

`demo.py` shows camera | depth live: `uv run demo.py blobs/dam_182x238_erf_u8bgr_6sh.blob`.

Blobs are compiled for 6 or 7 SHAVEs. StereoDepth leaves 7 free, and an 8-shave blob won't load
beside it.

## Build it yourself

Needs [uv](https://docs.astral.sh/uv/) and podman (or docker, by editing `compile.sh`). On Apple
silicon the x86 container runs under Rosetta. Compiling takes about a second per model.

```sh
uv run export.py --size 182x238 --u8bgr --check 'images/*.jpg'   # -> dam_182x238_erf_u8bgr.onnx
./compile.sh dam_182x238_erf_u8bgr.onnx 6                        # -> blobs/dam_182x238_erf_u8bgr_6sh.blob
uv run check.py blobs/dam_182x238_erf_u8bgr_6sh.blob dam_182x238_erf_u8bgr.onnx 'images/*.jpg'
uv run bench.py blobs/dam_182x238_erf_u8bgr_6sh.blob [--with-stereo]
```

- **Size:** any height and width that are multiples of 14. The time grows faster than the token
  count, because attention is quadratic.
- **`--check`:** compares the rebuild with the original Hugging Face model on your images.
- **Without `--u8bgr`:** the ONNX and the blob take FP16, ImageNet-normalised RGB.

How `compile.sh` builds the blob:

- **The container:** OpenVINO **2022.1**, the last release with the MYRIAD plugin, on x86 Ubuntu
  20.04. The pip wheel `openvino==2022.1.0` has no MYRIAD plugin, and neither do the macOS builds, so
  the container uses the Linux dev archive (`l_openvino_toolkit_dev_ubuntu20_p_2022.1.0.643`), which
  has `compile_tool`.
- **The steps:** it runs Model Optimizer to an FP16 IR, then `compile_tool -d MYRIAD`. This is what
  Luxonis' blobconverter does, but it runs locally.
- **`MYRIAD_ENABLE_MX_BOOT NO`:** this setting lets `compile_tool` run with no device attached.
  Without it, it fails with "MYRIAD device is not opened".

## Notes

- The OAK's output differs most from the CPU's (worst pixel 10–14% of range) on dark,
  low-contrast photos. Correlation stays ≥ 0.9988 on those 14 photos. On 9 frames from a small
  robot's camera, often looking at walls and floors, it went down to 0.986 (median difference
  0.5–3.3% of range), the worst on a bright, washed-out frame.
- That error is the Myriad's arithmetic, not fp16 as such: the same model in fp16 on a CPU stays
  at ≥ 0.9996 on those frames. Comparing every layer on the device, each step loses 5–10× what
  fp16 rounding would: the patch embedding is 0.6% off, the first LayerNorm doubles that, and the
  softmax magnifies it (scores in blocks 1–4 reach 60–350). None of these changed it: padding
  with copies of the CLS token or not padding at all; scaling LayerNorm's centred values by a
  power of two before squaring; and LayerNorm's means as 1×1 convs, which was 3× worse.
- More threads (`setNumInferenceThreads(2)`) don't help: one inference already takes all the
  SHAVEs it was compiled for.
- The same rewrite (Linear → 1×1 conv on `[1, C, 1, N]` tokens) should help other ViTs on RVC2.

## License and credit

Apache-2.0, see `LICENSE` and `NOTICE`. The weights are Depth Anything V2 Small's (Apache-2.0),
loaded from [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).
Depth Anything V2's Base, Large and Giant models are CC-BY-NC-4.0 and are not used here.

```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}
```
