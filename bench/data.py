"""Test data, made on the runner and never committed.

data/images: the first 200 pictures of COCO val2017; data/photos: 20 mosaics of 12 megapixels
(4032x3024, quality 92) tiled from val2017; data/clip.mp4: 200 frames of 1080p H.264, a camera
moving over one mosaic; data/one.jpg: one picture.
"""
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

val, out = sys.argv[1:3]
paths = sorted(glob.glob(f"{val}/*.jpg"))
os.makedirs(f"{out}/images")
os.makedirs(f"{out}/photos")
for path in paths[:200]:
    shutil.copy(path, f"{out}/images/")
shutil.copy(paths[0], f"{out}/one.jpg")
wide = [p for p in paths[200:] if cv2.imread(p).shape[:2] == (480, 640)]
cells = 7 * 7
for n in range(20):
    tiles = [cv2.imread(wide[i % len(wide)]) for i in range(n * cells, (n + 1) * cells)]
    rows = [np.hstack(tiles[r * 7:r * 7 + 7]) for r in range(7)]
    photo = np.vstack(rows)[:3024, :4032]
    cv2.imwrite(f"{out}/photos/{n:02}.jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
subprocess.run(
    ["ffmpeg", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-i", f"{out}/photos/00.jpg",
     "-vf", "crop=1920:1080:x='n*8':y='n*4'", "-frames:v", "200", "-c:v", "libx264", "-crf", "23",
     "-pix_fmt", "yuv420p", f"{out}/clip.mp4"], check=True)
