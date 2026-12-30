# Method

- Same network everywhere: D-FINE-N, weights `ustc-community/dfine-nano-coco` at a fixed revision, exported once
  to ONNX. PyTorch runs the weights themselves; ONNX Runtime, OpenVINO and usls read the ONNX file.
- `ul`, `ul-onnx`, `ul-ov`: the ultralytics package with YOLO26n, the smallest model it offers. That is a
  **different network** from D-FINE-N with a different accuracy, so these rows are not the same work and never
  count as a speed-up of it. `raw-yolo` is that network's end-to-end export run by plain
  ONNX Runtime, to show how much time the package itself adds.
- Each cell is the median of 5 processes, cells interleaved, on GitHub-hosted runners.
- `cold`: process start to first result, files already in the page cache. `cold-disk`: page cache dropped first.
- `steady`: one image at a time; median per image after 10 warm-up images. For ultralytics the stages are its own
  `speed` figures and "decode" is everything else in the call. usls times its stages together, so prepare and
  model are repeated alone and "after" is the difference.
- `folder`: 200 COCO val2017 images. `photos`: 20 synthetic 12-megapixel JPEGs. `video`: 200 frames of 1080p H.264.
  Whole process is `wall_ms`, the loop alone `loop_s`.
- `+par`: one single-threaded inference per core. `+dct`: JPEG decoded at quarter size. `ov-tput`: OpenVINO's
  asynchronous queue. `b8`: batch of 8.
- Threads: each of PyTorch, ONNX Runtime and usls gets the faster of half and all logical cores, by trial.
- Torch is the CPU wheel in the timing jobs; the `default-install` job uses plain PyPI.
- usls loads the same ONNX Runtime library as the Python cells.
