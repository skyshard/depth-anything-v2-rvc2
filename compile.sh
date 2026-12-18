#!/bin/bash
# ONNX -> RVC2 (Myriad X) blob, locally, the way Luxonis' blobconverter does it: OpenVINO 2022.1's
# Model Optimizer (FP16 IR), then its compile_tool for MYRIAD, in an x86 Ubuntu 20.04 container.
#
#   ./compile.sh dam_182x238_erf_u8bgr.onnx [SHAVES]    -> blobs/dam_182x238_erf_u8bgr_<SHAVES>sh.blob
#
# SHAVES: 6 by default. Stereo depth on the OAK leaves 7 free, the most a model beside it can use.
# A *_u8bgr.onnx (export.py --u8bgr) gets a U8 input: the camera's BGR888p frames as they come.
# Any other ONNX keeps an FP16 input.
#
# MYRIAD_ENABLE_MX_BOOT NO is what lets compile_tool run with no OAK attached; without it, it fails
# with "MYRIAD device is not opened".
set -e
cd "$(dirname "$0")"
onnx=$1; shaves=${2:-6}; stem=$(basename "${onnx%.onnx}")
[ -f "$onnx" ] || { echo "usage: $0 MODEL.onnx [SHAVES]"; exit 1; }
case $stem in *_u8bgr) ip=U8 ;; *) ip=FP16 ;; esac
image=localhost/ov2022.1-myriad
podman image exists $image || podman build --platform linux/amd64 -t $image -f Containerfile .
mkdir -p blobs
podman run --rm --platform linux/amd64 --memory 3g -v "$PWD":/w -w /w $image bash -c "
  set -e
  mo --input_model '/w/$onnx' --data_type FP16 --output_dir /tmp/ir --model_name m | tail -2
  printf 'MYRIAD_NUMBER_OF_SHAVES $shaves\nMYRIAD_NUMBER_OF_CMX_SLICES $shaves\nMYRIAD_ENABLE_MX_BOOT NO\n' > /tmp/vpu.conf
  /opt/ov/tools/compile_tool/compile_tool -m /tmp/ir/m.xml -d MYRIAD -ip $ip -op FP16 -c /tmp/vpu.conf -o '/w/blobs/${stem}_${shaves}sh.blob' | tail -1
"
ls -l "blobs/${stem}_${shaves}sh.blob"
