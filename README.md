# spotlark

A benchmark of object detection on ordinary processors: one network, D-FINE-N, with the same weights in PyTorch,
ONNX Runtime, OpenVINO and the Rust library usls, and beside them the ultralytics package with its own network.

There is no library here yet, and nothing to install. The numbers are in `bench/RESULTS.md`, the raw data in
`bench/results/`. `bench/README.md` describes the method and its limits, `docs/MODELS.md` the model and its terms.
