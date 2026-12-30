# spotlark

A benchmark of object detection on ordinary processors: one network, D-FINE-N, with the same weights in PyTorch,
ONNX Runtime, OpenVINO and the Rust library usls, and beside them the ultralytics package with its own network.

There is no library here yet, and nothing to install. The numbers will follow in `bench/results/` once the
measurements have run. `bench/README.md` describes the method, `docs/MODELS.md` the model and its terms.
