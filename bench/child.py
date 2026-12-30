"""One measured process: child.py <engine> <mode> <model> <threads> <source>.

Prints "@name" marks, which the parent timestamps, and one JSON line at the end.
"""
import glob
import json
import os
import statistics
import sys

from engines import CONF, ENGINES, clock, mark

WARMUP = 10


def files(folder):
    return sorted(glob.glob(os.path.join(folder, "*.jpg")))


def frames(cv2, path):
    capture = cv2.VideoCapture(path)
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def ordered(work, items, workers):
    """Runs work over items on a thread pool, in order, with a bounded queue."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        for item in items:
            waiting.append(pool.submit(work, item))
            if len(waiting) > 2 * workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def run_queue(engine, items, decode):
    """OpenVINO's own asynchronous queue; preparation runs on helper threads."""
    import openvino.properties as props
    jobs = engine.compiled.get_property(props.optimal_number_of_infer_requests)
    queue, results = engine.ov.AsyncInferQueue(engine.compiled, jobs), {}

    def done(request, index):
        raw = [request.get_output_tensor(i).data for i in range(3)]
        results[index] = engine.after(raw)

    queue.set_callback(done)
    prepared = ordered(lambda x: engine.prepare(decode(x)), items, os.cpu_count())
    for index, inputs in enumerate(prepared):
        queue.start_async(list(inputs), index)
    queue.wait_all()
    return [results[i] for i in sorted(results)]


def main():
    name, mode, model, threads, source = sys.argv[1:6]
    base, _, variant = name.partition("+")
    parallel, reduce = "par" in variant, "dct" in variant
    engine = ENGINES[base](model, 1 if parallel else int(threads))
    mark("loaded")
    is_ul = base.startswith("ul")
    if not is_ul:
        engine.reduce = reduce

    def one(image):
        return engine.after(engine.infer(engine.prepare(image)))

    if mode == "cold":
        count = len(engine(source)[0].boxes) if is_ul else len(one(engine.decode(source))[0])
        mark("first")
        print(json.dumps({"boxes": count}))
        return
    if mode == "steady":
        print(json.dumps(steady(engine, files(source), is_ul)))
        return
    start, boxes, items = clock(), 0, 0
    if is_ul:
        batch = {"batch": 8} if variant == "b8" else {}
        results = (len(r.boxes) for r in engine(source, stream=True, **batch))
    else:
        video = mode == "video"
        inputs = frames(engine.cv2, source) if video else files(source)
        decode = (lambda x: x) if video else engine.decode
        if base == "ov-tput":
            done = run_queue(engine, inputs, decode)
        elif parallel:
            done = ordered(lambda x: one(decode(x)), inputs, os.cpu_count())
        else:
            done = (one(decode(x)) for x in inputs)
        results = (len(r[0]) for r in done)
    for found in results:
        boxes += found
        items += 1
    print(json.dumps({"loop_s": clock() - start, "items": items, "boxes": boxes, "conf": CONF}))


def steady(engine, paths, is_ul):
    rows = []
    for path in paths:
        t0 = clock()
        if is_ul:
            speed = engine(path)[0].speed
            total = (clock() - t0) * 1e3
            inner = [speed["preprocess"], speed["inference"], speed["postprocess"]]
            rows.append([total - sum(inner), *inner, total])
            continue
        image = engine.decode(path)
        t1 = clock()
        inputs = engine.prepare(image)
        t2 = clock()
        raw = engine.infer(inputs)
        t3 = clock()
        engine.after(raw)
        t4 = clock()
        rows.append([(b - a) * 1e3 for a, b in ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t0, t4))])
    names = ["decode_ms", "prepare_ms", "model_ms", "after_ms", "total_ms"]
    return {n: statistics.median(c) for n, c in zip(names, zip(*rows[WARMUP:]))}


if __name__ == "__main__":
    main()
