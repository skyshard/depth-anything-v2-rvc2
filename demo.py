# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["depthai==3.13.0", "numpy<2.3", "opencv-python"]
# ///
"""Live Depth Anything V2 Small on an OAK (RVC2): colour camera -> blob on the device -> window.

    uv run demo.py blobs/dam_182x238_erf_u8bgr_6sh.blob [--save demo.png]

Takes a U8 BGR blob (compile.sh's default): the camera's BGR888p frames go to the model with no
host round trip. Shows camera | depth side by side (brighter = nearer; relative inverse depth,
scaled per frame) and the model's fps. --save writes one frame after 5 s and exits (no window).
"""
import argparse, time
import cv2
import numpy as np
import depthai as dai

ap = argparse.ArgumentParser(); ap.add_argument("blob"); ap.add_argument("--save")
a = ap.parse_args()
blob = dai.OpenVINO.Blob(a.blob)
itensor = next(iter(blob.networkInputs.values()))
if itensor.dataType != dai.TensorInfo.DataType.U8F: raise SystemExit("demo.py needs a U8 blob: export.py --u8bgr, then compile.sh")
W, H = itensor.dims[0], itensor.dims[1]

p = dai.Pipeline()
cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
rgb = cam.requestOutput((W, H), type=dai.ImgFrame.Type.BGR888p, fps=10)
nn = p.create(dai.node.NeuralNetwork); nn.setBlob(blob); nn.setNumInferenceThreads(1)
nn.input.setBlocking(False); nn.input.setMaxSize(1)
rgb.link(nn.input)
q_nn = nn.out.createOutputQueue(maxSize=2, blocking=False)
q_pass = nn.passthrough.createOutputQueue(maxSize=2, blocking=False)
p.start()
t0 = time.monotonic(); n = 0
while p.isRunning():
    out = q_nn.get(); pas = q_pass.get(); n += 1
    # The two queues drop frames independently, so pair them by sequence number (the NN's output
    # carries its input frame's).
    while out.getSequenceNum() != pas.getSequenceNum():
        if out.getSequenceNum() < pas.getSequenceNum(): out = q_nn.get()
        else: pas = q_pass.get()
    frame = pas.getCvFrame()
    d = np.array(out.getFirstTensor(), np.float32).reshape(H, W)
    d = cv2.applyColorMap(((d - d.min()) / (d.max() - d.min() + 1e-6) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    view = np.hstack([frame, d])
    fps = n / (time.monotonic() - t0)
    if a.save:
        if time.monotonic() - t0 > 5:
            cv2.imwrite(a.save, cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)); print(f"{a.save}, {fps:.2f} fps"); break
        continue
    cv2.putText(view, f"{fps:.1f} fps", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imshow("Depth Anything V2 Small on RVC2", cv2.resize(view, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR))
    if cv2.waitKey(1) == ord("q"): break
p.stop()
