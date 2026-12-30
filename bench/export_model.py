"""D-FINE-N safetensors -> one ONNX file that every engine reads.

Inputs: images (1,3,640,640) RGB 0..1, orig_target_sizes (1,2) as [w, h].
Outputs: labels, boxes (x1 y1 x2 y2), scores: the 300 best class/query pairs.
"""
import sys

import torch

from dfine import load

out = sys.argv[1]
model = load()
images = torch.rand(1, 3, 640, 640)
sizes = torch.tensor([[640.0, 640.0]])
torch.onnx.export(
    model, (images, sizes), out, dynamo=True, external_data=False,
    input_names=["images", "orig_target_sizes"], output_names=["labels", "boxes", "scores"],
)
