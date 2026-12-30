# Results

Made by `bench/table.py` from run 52667987911. Medians of 5 processes.
Rows with YOLO26n are a different network with a different accuracy: not the same work as the others.

## Accuracy, COCO val2017

| Engine | mAP 50-95 | mAP 50 |
|---|---|---|
| ONNX Runtime | 42.8 | 60.3 |
| OpenVINO | 42.8 | 60.3 |
| PyTorch (transformers) | 42.8 | 60.3 |
| PyTorch, compiled ahead | 42.8 | 60.3 |
| usls (Rust) | 42.8 | 60.3 |
| ultralytics, YOLO26n | 40.2 | 55.8 |

## x86_64: INTEL(R) XEON(R) PLATINUM 8573C, 4 logical cores

| Engine | Cold start, ms | Same, empty disk cache, ms | Per image, ms | 200 images, s | 20 photos of 12 MP, s | 200 frames, s | Peak memory, MB |
|---|---|---|---|---|---|---|---|
| ONNX Runtime | 446 | 790 | 68 | 14.0 | 3.7 | 14.8 | 183 |
| ONNX Runtime, one image per core |  |  |  | 9.8 | 2.0 | 10.2 |  |
| same, reduced JPEG decode |  |  |  |  | 1.8 |  |  |
| OpenVINO | 1046 | 1640 | 41 |  |  |  | 247 |
| OpenVINO, cached | 508 | 1045 |  |  |  |  |  |
| OpenVINO, queue |  |  |  | 7.8 | 2.6 | 8.2 |  |
| PyTorch (transformers) | 3966 | 6172 | 115 | 28.0 |  | 28.5 | 506 |
| PyTorch, compiled ahead | 2410 | 3836 | 53 | 13.8 | 5.9 | 13.9 | 436 |
| usls (Rust) | 360 | 727 | 69 | 14.0 | 3.1 | 15.6 | 194 |
| usls, one image per core |  |  |  | 10.1 |  |  |  |
| YOLO26n in plain ONNX Runtime | 254 | 560 | 34 |  |  |  | 163 |
| same, one image per core |  |  |  | 5.4 | 1.4 | 5.8 |  |
| same, reduced JPEG decode |  |  |  |  | 1.2 |  |  |
| ultralytics, YOLO26n | 1438 | 2589 | 33 | 10.1 | 5.6 | 9.4 | 488 |
| same, batch 8 |  |  |  | 10.9 |  |  |  |
| ultralytics, YOLO26n as ONNX | 1378 | 2596 | 34 | 10.0 | 5.6 | 10.1 | 460 |
| ultralytics, YOLO26n as OpenVINO | 1604 |  | 33 | 9.4 |  | 9.7 | 507 |

| Per image, ms | Decode | Prepare | Model | After |
|---|---|---|---|---|
| ONNX Runtime | 2.6 | 2.0 | 63.4 | 0.1 |
| OpenVINO | 2.5 | 1.7 | 36.7 | 0.1 |
| PyTorch (transformers) | 2.8 | 2.0 | 109.8 | 0.1 |
| PyTorch, compiled ahead | 2.8 | 1.9 | 48.1 | 0.1 |
| usls (Rust) | 2.2 | 1.5 | 65.2 | 0.1 |
| YOLO26n in plain ONNX Runtime | 2.5 | 1.4 | 29.4 | 0.1 |
| ultralytics, YOLO26n | 2.9 | 0.7 | 28.3 | 0.7 |
| ultralytics, YOLO26n as ONNX | 3.0 | 0.9 | 29.3 | 1.0 |
| ultralytics, YOLO26n as OpenVINO | 2.9 | 1.5 | 27.0 | 1.0 |

## aarch64: Neoverse-V3, 4 logical cores

| Engine | Cold start, ms | Same, empty disk cache, ms | Per image, ms | 200 images, s | 20 photos of 12 MP, s | 200 frames, s | Peak memory, MB |
|---|---|---|---|---|---|---|---|
| ONNX Runtime | 293 | 427 | 63 | 12.9 | 2.9 | 13.1 | 173 |
| ONNX Runtime, one image per core |  |  |  | 10.5 | 1.7 | 10.7 |  |
| same, reduced JPEG decode |  |  |  |  | 1.5 |  |  |
| PyTorch (transformers) | 2280 | 3365 | 80 | 18.8 |  | 18.8 | 547 |
| PyTorch, compiled ahead | 1377 | 2002 | 64 | 14.3 | 4.3 | 14.5 | 442 |
| usls (Rust) | 245 | 398 | 66 | 13.3 | 2.2 | 14.5 | 192 |
| usls, one image per core |  |  |  | 10.8 |  |  |  |
| YOLO26n in plain ONNX Runtime | 176 | 290 | 46 |  |  |  | 160 |
| same, one image per core |  |  |  | 8.0 | 1.3 | 8.2 |  |
| same, reduced JPEG decode |  |  |  |  | 1.1 |  |  |
| ultralytics, YOLO26n | 869 | 1451 | 82 | 18.3 | 4.7 | 16.0 | 499 |
| same, batch 8 |  |  |  | 22.3 |  |  |  |
| ultralytics, YOLO26n as ONNX | 857 | 1435 | 48 | 11.2 | 4.0 | 11.5 | 481 |

| Per image, ms | Decode | Prepare | Model | After |
|---|---|---|---|---|
| ONNX Runtime | 2.0 | 1.1 | 59.3 | 0.0 |
| PyTorch (transformers) | 2.1 | 0.7 | 77.5 | 0.0 |
| PyTorch, compiled ahead | 2.0 | 0.7 | 60.6 | 0.0 |
| usls (Rust) | 1.7 | 4.3 | 60.1 | 0.0 |
| YOLO26n in plain ONNX Runtime | 2.0 | 0.7 | 43.4 | 0.0 |
| ultralytics, YOLO26n | 2.2 | 0.3 | 79.5 | 0.4 |
| ultralytics, YOLO26n as ONNX | 2.3 | 1.4 | 42.8 | 0.9 |

## Installed size, MB

| Environment | Torch from | x86_64 | aarch64 |
|---|---|---|---|
| ONNX Runtime | not installed | 326 | 228 |
| OpenVINO | not installed | 423 | 253 |
| PyTorch (transformers) | CPU index | 1457 | 1217 |
| ultralytics, YOLO26n | CPU index | 1386 | 1073 |
| ultralytics, YOLO26n | plain PyPI | 6062 | 5967 |
