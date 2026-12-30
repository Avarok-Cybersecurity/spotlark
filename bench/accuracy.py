"""COCO val2017 mAP of what each engine really returns: accuracy.py <engine> <images> <annotations> <out>."""
import json
import os
import subprocess
import sys

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

WORK = os.environ["WORK"]
HERE = os.path.dirname(os.path.abspath(__file__))
engine, images, annotations, out = sys.argv[1:5]
if engine == "usls":
    cmd = [f"{WORK}/usls-bench", engine, "json", f"{WORK}/models/dfine-n.onnx", str(os.cpu_count()), images]
else:
    env, model = ("ul", "yolo26n.pt") if engine == "ul" else (engine, "dfine-n.onnx")
    if engine == "torch-aot":
        env, model = "torch", "dfine-n.pt2"
    cmd = [f"{WORK}/venv/{env}/bin/python", f"{HERE}/detect_all.py", engine, f"{WORK}/models/{model}", images]
rows = json.loads(subprocess.check_output(cmd, text=True).splitlines()[-1])
truth = COCO(annotations)
classes = sorted(truth.getCatIds())
found = truth.loadRes([
    {"image_id": int(i), "category_id": classes[int(c)], "score": s, "bbox": [x1, y1, x2 - x1, y2 - y1]}
    for i, c, s, x1, y1, x2, y2 in rows])
score = COCOeval(truth, found, "bbox")
score.evaluate()
score.accumulate()
score.summarize()
with open(out, "a") as f:
    f.write(json.dumps({"engine": engine, "mode": "accuracy", "images": len(truth.getImgIds()),
                        "map_50_95": round(score.stats[0], 4), "map_50": round(score.stats[1], 4),
                        "run": os.environ["GITHUB_RUN_ID"]}) + "\n")
