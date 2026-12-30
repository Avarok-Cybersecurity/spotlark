#!/usr/bin/env bash
# Everything the measurements need, inside $WORK: data, models, environments, the Rust binary.
set -euo pipefail
: "${WORK:?set WORK}"
here=$(cd "$(dirname "$0")" && pwd)
sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg libgl1 libclang-dev pkg-config libavutil-dev libavcodec-dev \
  libavformat-dev libavfilter-dev libavdevice-dev libswscale-dev libswresample-dev
"$here/setup.sh" cpu torch ort ov ul ulx tools
mkdir -p "$WORK/models" "$WORK/data" "$WORK/coco"
curl -fsSL -o "$WORK/coco/val2017.zip" http://images.cocodataset.org/zips/val2017.zip
unzip -q "$WORK/coco/val2017.zip" -d "$WORK/coco"
rm "$WORK/coco/val2017.zip"
"$WORK/venv/tools/bin/python" "$here/data.py" "$WORK/coco/val2017" "$WORK/data"
"$WORK/venv/tools/bin/python" "$here/export_model.py" "$WORK/models/dfine-n.onnx"
TORCHINDUCTOR_FREEZING=1 TORCHINDUCTOR_CPP_DYNAMIC_THREADS=1 \
  "$WORK/venv/torch/bin/python" "$here/export_aot.py" "$WORK/models/dfine-n.pt2"
(cd "$WORK/models"
 py="$WORK/venv/ulx/bin/python"
 "$py" -c 'from ultralytics import YOLO; YOLO("yolo26n.pt").export(format="onnx", nms=False)'
 mv yolo26n.onnx yolo26n-e2e.onnx
 "$py" -c 'from ultralytics import YOLO; YOLO("yolo26n.pt").export(format="onnx"); YOLO("yolo26n.pt").export(format="openvino")')
(cd "$here/rs" && cargo build --release --locked)
cp "$here/rs/target/release/usls-bench" "$WORK/usls-bench"
sha256sum "$WORK"/models/*.* 2>/dev/null | tee "$WORK/freeze/models.txt" || true
ls -l "$WORK/usls-bench" "$WORK/models" "$WORK/data"
