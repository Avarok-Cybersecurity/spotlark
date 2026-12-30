"""The PyTorch form of the model: weights at a fixed revision, plus the top-300 step."""
import torch
from transformers import DFineForObjectDetection

REPO = "ustc-community/dfine-nano-coco"
REVISION = "066438d3d8f0da137a37b38fdf3368fd4afceced"
QUERIES = 300


class Detector(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images, sizes):
        out = self.net(pixel_values=images)
        scores, flat = torch.topk(out.logits.sigmoid().flatten(1), QUERIES)
        classes = out.logits.shape[-1]
        labels = flat % classes
        rows = (flat // classes).unsqueeze(-1).expand(-1, -1, 4)
        cx, cy, w, h = out.pred_boxes.gather(1, rows).unbind(-1)
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
        return labels, boxes * sizes.repeat(1, 2).unsqueeze(1), scores


def load():
    net = DFineForObjectDetection.from_pretrained(REPO, revision=REVISION, use_safetensors=True)
    return Detector(net).eval()
