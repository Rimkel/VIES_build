"""Real-weight regression for untouched pixels and repeated optimization steps."""

from pathlib import Path
import json, time
import cv2, numpy as np, yaml
from vies.backend.config import Config
from vies.backend.contracts import JobRequest, Step, OutputSpec
from vies.backend.service import BackendService, TERMINAL

cfg = Config()
base = (
    cfg.root
    / ".runtime/refactor"
    / ("inference-edges-" + time.strftime("%Y%m%d-%H%M%S"))
)
base.mkdir(exist_ok=True)
data = cfg.data
data["project_root"] = str(cfg.root)
data["runtime"]["cache_dir"] = str(base / "jobs")
data["runtime"]["outputs_dir"] = str(base / "outputs")
config_path = base / "config.yaml"
config_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
cfg = Config(config_path)
frames = base / "frames"
masks = base / "masks"
frames.mkdir(exist_ok=True)
masks.mkdir(exist_ok=True)
rng = np.random.default_rng(53)
for i in range(3):
    frame = rng.integers(0, 256, (128, 192, 3), dtype=np.uint8)
    mask = np.zeros((128, 192), np.uint8)
    mask[45:75, 70:100] = 255
    cv2.imwrite(str(frames / f"{i:08d}.png"), frame)
    cv2.imwrite(str(masks / f"{i:08d}.png"), mask)
service = BackendService(cfg)
report = []
for mid in ["dstt", "fuseformer", "e2fgvi", "aiod"]:
    if mid == "aiod":
        source = frames
        steps = [Step("aiod", {"iterations": 3, "samples": 100}) for _ in range(2)]
    else:
        source = frames
        steps = [Step(mid, {"mask_dilation": 0}, mask_path=str(masks))]
    request = JobRequest(
        str(source),
        steps,
        OutputSpec(path=str(base / (mid + "-output")), format="png"),
        device="cuda:1",
    )
    job = service.submit_job(request)
    while service.jobs[job]["status"] not in TERMINAL:
        time.sleep(0.25)
    record = service.jobs[job]
    assert record["status"] == "completed", record.get("error", record)
    if mid != "aiod":
        for i in range(3):
            original = cv2.imread(str(frames / f"{i:08d}.png"))
            result = cv2.imread(str(base / (mid + "-output") / f"{i:08d}.png"))
            mask = cv2.imread(str(masks / f"{i:08d}.png"), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(original[mask == 0], result[mask == 0]), (
                mid + " changed unmasked pixels"
            )
    report.append(
        {"method": mid, "status": "PASS", "job": job, "output": record["output"]}
    )
    print(report[-1], flush=True)
service.close()
(base / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
