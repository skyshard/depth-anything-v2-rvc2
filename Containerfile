# OpenVINO 2022.1 (the last release with the MYRIAD plugin that DepthAI blobs use) on x86 Ubuntu 20.04.
# The pip wheel openvino 2022.1.0 has no MYRIAD plugin, and neither do the macOS builds; the Linux
# dev archive has compile_tool and the MYRIAD plugin. Runs under Rosetta/QEMU on Apple silicon.
FROM docker.io/library/ubuntu:20.04
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl libusb-1.0-0 python3-pip >/dev/null \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install -q --upgrade "pip<24" \
 && python3 -m pip install -q "openvino-dev[onnx]==2022.1.0" "numpy<1.24" "protobuf<4"
RUN curl -fsSL -o /tmp/ov.tgz https://storage.openvinotoolkit.org/repositories/openvino/packages/2022.1/l_openvino_toolkit_dev_ubuntu20_p_2022.1.0.643.tgz \
 && echo "6ac15b03f98bf75cebd50d57372407f84aff2136718450ddba5aef76c0c69d40  /tmp/ov.tgz" | sha256sum -c - \
 && mkdir -p /opt/ov && tar xzf /tmp/ov.tgz -C /opt/ov --strip-components=2 && rm /tmp/ov.tgz
ENV LD_LIBRARY_PATH=/opt/ov/runtime/lib/intel64:/opt/ov/runtime/3rdparty/tbb/lib
