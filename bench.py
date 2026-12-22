# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["depthai==3.13.0", "numpy<2.3"]
# ///
"""Time an RVC2 blob on an OAK: input frames from the host, as fast as the OAK takes them.

    uv run bench.py blobs/X.blob [--seconds 20] [--threads 1] [--with-stereo [--stereo-pp 1,1]]

Prints the input/output tensors, fps (frames out per second with the pipeline kept full), the time
for one frame from the host through the OAK and back with nothing else queued, chip temperature and
memory. --with-stereo also runs StereoDepth (ROBOTICS preset, 640x400 at 15 fps) on the left/right
cameras, to see the model's speed beside it.
"""
import argparse, statistics, time
import numpy as np
import depthai as dai

ap = argparse.ArgumentParser()
ap.add_argument("blob"); ap.add_argument("--seconds", type=float, default=20)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--with-stereo", action="store_true")
ap.add_argument("--stereo-pp", help="SHAVES,SLICES for StereoDepth.setPostProcessingHardwareResources (1,1 frees 2 SHAVEs)")
a = ap.parse_args()

blob = dai.OpenVINO.Blob(a.blob)
print("inputs", {k: (list(v.dims), str(v.dataType)) for k, v in blob.networkInputs.items()},
      "| outputs", {k: list(v.dims) for k, v in blob.networkOutputs.items()},
      f"| shaves {blob.numShaves}, CMX slices {blob.numSlices}")
iname, itensor = next(iter(blob.networkInputs.items()))
W, H = itensor.dims[0], itensor.dims[1]
if itensor.dataType == dai.TensorInfo.DataType.U8F:
    x = np.random.randint(0, 256, 3 * H * W, np.uint8)
    def frame():
        m = dai.ImgFrame(); m.setType(dai.ImgFrame.Type.BGR888p); m.setWidth(W); m.setHeight(H)
        m.setData(x); return m
else:
    x = (np.random.rand(1, 3, H, W).astype(np.float16) - 0.5)
    def frame():
        m = dai.NNData(); m.addTensor(iname, x); return m

p = dai.Pipeline()
nn = p.create(dai.node.NeuralNetwork); nn.setBlob(blob); nn.setNumInferenceThreads(a.threads)
nn.input.setBlocking(True); nn.input.setMaxSize(4)
q_in = nn.input.createInputQueue(maxSize=4, blocking=True)
q_out = nn.out.createOutputQueue(maxSize=8, blocking=False)
if a.with_stereo:
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    st = p.create(dai.node.StereoDepth).build(left.requestOutput((640, 400), fps=15), right.requestOutput((640, 400), fps=15),
                                              presetMode=dai.node.StereoDepth.PresetMode.ROBOTICS)
    if a.stereo_pp: st.setPostProcessingHardwareResources(*map(int, a.stereo_pp.split(",")))
    # The loop below turns once per inference (q_in blocks), as slowly as 2.4 fps at 252x336, so
    # this queue must hold a whole loop's worth of 15 fps depth frames. With maxSize=4 it dropped the
    # excess on the host and capped the count at 4 x model fps (9.6 fps at 2.4 fps).
    Q_DEPTH = 64
    q_depth = st.depth.createOutputQueue(maxSize=Q_DEPTH, blocking=False)
log = p.create(dai.node.SystemLogger); log.setRate(1.0); q_sys = log.out.createOutputQueue(maxSize=4, blocking=False)

p.start()
t0 = time.monotonic(); got = 0; depth_ts = []; temps = []; mem = None; t_first = None; depth_full = False
while time.monotonic() - t0 < a.seconds + 3:
    q_in.send(frame())
    for o in q_out.tryGetAll():
        got += 1
        if time.monotonic() - t0 > 3 and t_first is None: t_first = time.monotonic(); n_first = got
    if a.with_stereo:
        d = q_depth.tryGetAll()
        if t_first is not None:  # after the 3 s warmup, like the model's fps
            depth_ts += [m.getTimestampDevice().total_seconds() for m in d]; depth_full |= len(d) >= Q_DEPTH
    s = q_sys.tryGet()
    if s: temps.append(s.chipTemperature.average); mem = (s.ddrMemoryUsage.used / 2**20, s.ddrMemoryUsage.total / 2**20)
if t_first is None: raise SystemExit("no output from the OAK")
el = time.monotonic() - t_first; fps = (got - n_first) / el
# Stereo rate from the frames' own device timestamps, so neither the warmup nor when the host
# happened to drain the queue enters it.
stereo_fps = (len(depth_ts) - 1) / (depth_ts[-1] - depth_ts[0]) if len(depth_ts) > 1 else 0.0
if depth_full: print(f"warning: the depth queue filled ({Q_DEPTH}); the stereo fps is a lower bound")
last = time.monotonic()  # let the queued frames come out, then time single frames, one in flight
while time.monotonic() - last < 2:
    if q_out.tryGetAll(): last = time.monotonic()
    time.sleep(0.05)
lat = []
for _ in range(5):
    t = time.monotonic(); q_in.send(frame()); q_out.get(); lat.append((time.monotonic() - t) * 1000)
print(f"{fps:.2f} fps over {el:.0f} s, one frame host->OAK->host {statistics.median(lat):.0f} ms"
      + (f", stereo {stereo_fps:.1f} fps" if a.with_stereo else "")
      + (f", chip {max(temps):.0f} C" if temps else "") + (f", DDR {mem[0]:.0f}/{mem[1]:.0f} MB" if mem else ""))
p.stop()
