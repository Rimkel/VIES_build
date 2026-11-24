"""Reproducible real-weight inference checks, isolated from desktop job history."""

import argparse, json, time, sys
from pathlib import Path
import cv2, numpy as np, yaml
from vies.backend.config import Config
from vies.backend.contracts import JobRequest, Step, OutputSpec
from vies.backend.service import BackendService, TERMINAL

VARIANTS = [
    "dstt",
    "fuseformer",
    "e2fgvi",
    "fastdvdnet",
    "rife",
    'rife:{"rate":4}',
    'rife:{"rate":8}',
    'rife:{"uhd":true}',
    "realviformer",
    "remaster",
    "vcgan",
    "globalflow",
    "fgst",
    'fgst:{"variant":"GoPro"}',
    "hdr",
    'hdr:{"variant":"细节版"}',
    'hdr:{"variant":"艺术版"}',
    "ldmvfi",
    'ldmvfi:{"rate":4}',
    'ldmvfi:{"rate":8}',
    'ldmvfi:{"sampler":"DDIM","steps":20}',
    "aiod",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", help="method_id 或 method_id:{参数JSON}")
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--device", help="默认读取 app.yaml 的 runtime.device")
    args = parser.parse_args()
    original = Config()
    base = original.root / ".runtime/model-checks" / time.strftime("%Y%m%d-%H%M%S")
    base.mkdir(parents=True)
    data = original.data
    data["project_root"] = str(original.root)
    data["runtime"]["cache_dir"] = str(base / "jobs")
    data["runtime"]["outputs_dir"] = str(base / "outputs")
    path = base / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    cfg = Config(path)
    frames, masks, pair = [base / name for name in ("input", "masks", "pair")]
    for folder in (frames, masks, pair):
        folder.mkdir()
    samples = sorted((cfg.root / "data/inpainting/frames").glob("*.jpg"))[:5]
    if len(samples) < 5:
        raise RuntimeError("回归测试需要 data/inpainting/frames 中的五张示例图像")
    for i, file in enumerate(samples):
        image = cv2.resize(cv2.imread(str(file)), (128, 128))
        mask = np.zeros((128, 128), np.uint8)
        mask[45:65, 50:70] = 255
        cv2.imwrite(str(frames / f"{i:08d}.png"), image)
        cv2.imwrite(str(masks / f"{i:08d}.png"), mask)
        if i < 2:
            cv2.imwrite(str(pair / f"{i:08d}.png"), image)
    service = BackendService(
        cfg,
        lambda e: (
            print(
                e.type, e.payload.get("message", e.payload.get("error", "")), flush=True
            )
            if e.type != "progress"
            else None
        ),
    )
    methods = args.methods or (VARIANTS if args.all_variants else list(cfg.methods))
    summary = []
    try:
        for case in methods:
            mid = case.split(":", 1)[0]
            params = json.loads(case.split(":", 1)[1]) if ":" in case else {}
            source = pair if mid in ("rife", "ldmvfi") else frames
            if mid == "remaster":
                params.setdefault("min_size", 128)
            if mid in ("fastdvdnet", "realviformer"):
                params.setdefault("chunk_size", 5)
            request = JobRequest(
                str(source),
                [
                    Step(
                        mid,
                        params,
                        mask_path=(
                            str(masks)
                            if cfg.methods[mid].get("requires_mask")
                            else None
                        ),
                    )
                ],
                OutputSpec(format="png"),
                device=args.device or cfg.data["runtime"]["device"],
            )
            start = time.monotonic()
            job = service.submit_job(request)
            while service.jobs[job]["status"] not in TERMINAL:
                time.sleep(0.2)
            record = service.jobs[job]
            summary.append(
                {
                    "case": case,
                    "id": job,
                    "status": record["status"],
                    "seconds": round(time.monotonic() - start, 2),
                    "error": record.get("error"),
                    "directory": record["directory"],
                }
            )
            (base / "report.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2)
            )
            print("RESULT", summary[-1], flush=True)
    finally:
        service.close(cancel=True)
        service.wait_closed(10)
    print("Report:", base / "report.json")
    return int(any(s["status"] != "completed" for s in summary))


if __name__ == "__main__":
    sys.exit(main())
