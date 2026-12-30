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
- `torch`: the network as its publisher shows it, through transformers. `torch-aot`: the same weights compiled
  ahead of time by PyTorch (AOTInductor), PyTorch's quickest form for a processor; it needs torch alone.
- `+par`: one single-threaded inference per core. `+dct`: JPEG decoded at quarter size. `ov-tput`: OpenVINO's
  asynchronous queue. `b8`: batch of 8.
- Threads: each of PyTorch, ONNX Runtime and usls gets the faster of half and all logical cores, by trial.
- Torch is the CPU wheel in the timing jobs; the `default-install` job uses plain PyPI.
- usls loads the same ONNX Runtime library as the Python cells.

# Running it again, or with one more engine

- Start it with `gh workflow run measure.yml -f reps=5`. Versions are pinned in `requirements.txt` and `rs/Cargo.lock`;
  the versions really installed are stored beside each result.
- A Python engine: add a section to `requirements.txt`, a class in `engines.py` (`setup`, `infer`), its name in
  `CELLS` in `run.py`, and the environment name in `prepare.sh`.
- Any other program: it takes `<engine> <mode> <model> <threads> <source>`, prints `@loaded` and `@first`, and ends
  with one JSON line, as `rs/src/main.rs` does. Give it a branch in `command()` in `run.py`.
- Compare engines only within one run: hosted runners differ from day to day.

# Running it again, or with one more engine

- Start it with `gh workflow run measure.yml -f reps=5`. Versions are pinned in `requirements.txt` and
  `rs/Cargo.lock`; the versions really installed are stored beside each result.
- A Python engine: add a section to `requirements.txt`, a class in `engines.py` (`setup`, `infer`), its name in
  `CELLS` in `run.py`, and the environment name in `prepare.sh`.
- Any other program: it takes `<engine> <mode> <model> <threads> <source>`, prints `@loaded` and `@first`, and ends
  with one JSON line, as `rs/src/main.rs` does. Give it a branch in `command()` in `run.py`.
- Compare engines only within one run: hosted runners differ from day to day.

# Results and what they do not prove

`RESULTS.md` is rendered by `python3 bench/table.py bench/results/<run> bench/RESULTS.md`; the raw lines, with every
repetition and the installed versions, are in `results/`.

- Two machines on one day. x86 and Arm are different processors; compare inside one table only. No GPU, Mac or Windows.
- YOLO26n outside its package uses its other output head (no overlap step); its accuracy was not measured that way.
- The 12-megapixel photos are mosaics and the video is a camera moving over one: they time the work, not accuracy.
- The effect of the reduced JPEG decode on accuracy was not measured. usls has no parallel cell for photos or video.
- usls and the Python cells load the same ONNX Runtime, so their difference is everything around the network.
- The OpenVINO rows are x86 only: on the Arm runner it could not compile this network.
