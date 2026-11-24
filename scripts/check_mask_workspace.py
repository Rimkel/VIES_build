"""Real regression for the new Qt-free mask operation API, including fusion."""

from pathlib import Path
import json, os, time, traceback, fcntl, shutil
import numpy as np, cv2
from vies.backend.config import Config
from vies.backend.media import inspect_media
from vies.backend.masks import MaskStore
from vies.backend.mask_worker import execute

cfg = Config()
root = cfg.root / ".runtime/refactor/mask-tests"
root.mkdir(parents=True, exist_ok=True)
source = root / "input"
source.mkdir(exist_ok=True)
for path in (cfg.root / ".runtime/function-tests/input").glob("*.png"):
    shutil.copy2(path, source / path.name)
store = MaskStore(inspect_media(source, config=cfg), cfg)
store.prepare()
report = {"status": "running", "checks": []}
start = time.monotonic()


def emit(kind, **payload):
    if kind == "progress" and payload.get("progress") is None:
        print(payload.get("message"), flush=True)


def run(operation, index, **params):
    path = store.request(operation, index, **params)
    data = json.loads(path.read_text())
    indices = execute(data, emit)
    store.apply_result(data["output"], indices, annotate=operation != "propagate")
    return indices


try:
    with (cfg.runtime_dir.parent / "gpu.lock").open("a") as lock:
        print("Waiting for GPU lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        run("click", 0, object=1, clicks=[{"x": 64.0, "y": 64.0, "positive": True}])
        assert store.read(0).any()
        report["checks"].append("f-BRS positive click")
        run(
            "click",
            0,
            object=1,
            clicks=[
                {"x": 64.0, "y": 64.0, "positive": True},
                {"x": 4.0, "y": 4.0, "positive": False},
            ],
        )
        assert store.read(0).any()
        report["checks"].append("f-BRS negative click replay")
        run(
            "scribble",
            2,
            strokes=[
                {"points": [[58, 62], [68, 62]], "object": 1, "size": 7},
                {"points": [[3, 4], [10, 4]], "object": 0, "size": 4},
            ],
        )
        assert store.read(2).shape == (128, 128)
        report["checks"].append("S2M foreground/background scribbles")
        store.write(4, store.read(0))
        store.checkpoint(range(store.count))
        run("propagate", 0)
        assert all(store.read(i).shape == (128, 128) for i in range(5))
        assert all(store.read(i).max() <= 3 for i in range(5))
        report["checks"].append(
            "MiVOS bidirectional propagation + fusion across three anchors"
        )
        assert store.undo()
        report["checks"].append("Full propagation undo")
    report["status"] = "PASS"
except Exception:
    report["status"] = "FAIL"
    report["error"] = traceback.format_exc()
    traceback.print_exc()
report["seconds"] = round(time.monotonic() - start, 2)
report["mask_path"] = str(store.path)
(root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
if report["status"] != "PASS":
    raise SystemExit(1)
