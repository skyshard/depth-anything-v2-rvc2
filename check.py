# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["depthai==3.13.0", "numpy<2.3", "onnxruntime", "pillow"]
# ///
"""Does the blob on the OAK give what the ONNX gives on the CPU? Images through both.

    uv run check.py blobs/X.blob X.onnx 'images/*.jpg' [--save]

The CPU gets the image resized to the model's size, ImageNet-normalised RGB, planar (as Depth
Anything's processor does), or raw BGR for a *_u8bgr.onnx. The OAK gets the same, or for a U8 blob the resized image as U8 BGR
planar, as a camera would send it. Prints per image the worst and median |OAK - CPU| relative to
the CPU output's range, and their correlation. --save writes check_<image>.png (CPU | OAK).
"""
import argparse, glob, os
import numpy as np
import depthai as dai
import onnxruntime as ort
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument("blob"); ap.add_argument("onnx"); ap.add_argument("images"); ap.add_argument("--save", action="store_true")
a = ap.parse_args()
sess = ort.InferenceSession(a.onnx); inp = sess.get_inputs()[0]; _, _, H, W = inp.shape
blob = dai.OpenVINO.Blob(a.blob); iname, itensor = next(iter(blob.networkInputs.items()))
u8 = itensor.dataType == dai.TensorInfo.DataType.U8F
p = dai.Pipeline(); nn = p.create(dai.node.NeuralNetwork); nn.setBlob(blob); nn.setNumInferenceThreads(1)
qi = nn.input.createInputQueue(); qo = nn.out.createOutputQueue()
p.start()
fs = sorted(glob.glob(a.images))
if not fs: raise SystemExit(f"no images match {a.images!r}")
for f in fs:
    rgb = np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BICUBIC))
    x = ((rgb / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32).transpose(2, 0, 1)[None]
    xc = np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) if inp.name == "bgr" else x
    cpu = sess.run(None, {inp.name: xc})[0].reshape(H, W)
    if u8:
        m = dai.ImgFrame(); m.setType(dai.ImgFrame.Type.BGR888p); m.setWidth(W); m.setHeight(H)
        m.setData(np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1)).ravel())
    else:
        m = dai.NNData(); m.addTensor(iname, x.astype(np.float16))
    qi.send(m)
    oak = np.array(qo.get().getFirstTensor(), np.float32).reshape(H, W)
    rng = max(cpu.max() - cpu.min(), 1e-9); name = os.path.splitext(os.path.basename(f))[0]
    print(f"{name}  worst |oak-cpu| {np.abs(oak - cpu).max() / rng * 100:5.2f}% of range, "
          f"median {np.median(np.abs(oak - cpu)) / rng * 100:5.2f}%, corr {np.corrcoef(oak.ravel(), cpu.ravel())[0, 1]:.5f}")
    if a.save:
        sc = lambda z: ((z - z.min()) / (z.max() - z.min() + 1e-9) * 255).astype(np.uint8)
        Image.fromarray(np.hstack([sc(cpu), sc(oak)])).save(f"check_{name}.png")
p.stop()
