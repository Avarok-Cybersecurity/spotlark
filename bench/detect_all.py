"""Every detection of one engine over a folder, as rows: image, class, score, x1, y1, x2, y2."""
import json
import os
import sys

from child import files
from engines import ENGINES

engine, model, folder = sys.argv[1:4]
net, rows = ENGINES[engine](model, os.cpu_count()), []


def add(path, boxes, scores, labels):
    image = int(os.path.splitext(os.path.basename(path))[0])
    for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        rows.append([image, int(label), score, *box])


if engine == "ul":
    for r in net(folder, stream=True, conf=0.001, iou=0.7, max_det=300):
        add(r.path, r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
else:
    for path in files(folder):
        add(path, *net.after(net.infer(net.prepare(net.decode(path))), 0.001))
print(json.dumps(rows))
