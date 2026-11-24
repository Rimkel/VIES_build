"""Owned job process: JSON events on stdout, inference logs in the job folder."""

import contextlib
import json
import os
import signal
import sys
import traceback
from pathlib import Path
from dataclasses import asdict, replace

from .contracts import JobRequest, RunContext
from .config import Config
from .media import (
    inspect_media,
    decode_media,
    validate_sequence,
    validate_masks,
    export_sequence,
)


def execute(request, job_dir, emit):
    cfg = Config(request.config_path)
    cfg.validate_steps(request.steps)
    if not request.device:
        request.device = cfg.data["runtime"]["device"]
    cfg.validate_device(request.device, request.steps)
    info = inspect_media(request.source, request.fps, cfg)
    emit("stage", stage="decode", message="正在读取素材", progress=None)
    context = RunContext(job_dir, request.device, emit)
    sequence = decode_media(info, job_dir / "decoded", cfg, context.progress)
    if request.audio_source:
        sequence = replace(sequence, audio_source=request.audio_source)
    emit(
        "decoded",
        count=sequence.count,
        fps=sequence.fps,
        width=sequence.width,
        height=sequence.height,
        duration=sequence.duration,
    )
    enabled = [step for step in request.steps if step.enabled]
    if enabled:
        import torch

        torch.set_num_threads(cfg.data["runtime"].get("threads", 4))
        if request.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("当前环境没有可用 CUDA，请检查显卡和 vies 环境")
        for index, step in enumerate(enabled):
            spec = cfg.methods[step.method_id]
            if spec.get("requires_mask"):
                validate_masks(step.mask_path, sequence, request.source)
            if sequence.bit_depth > 8 and not spec.get("accepts_hdr"):
                raise ValueError(
                    f'{spec["name"]} 仅接受 8 位输入；16 位图像可直接导出保存'
                )
            emit(
                "stage",
                stage="processing",
                step=index + 1,
                total=len(enabled),
                method_id=step.method_id,
                message=spec["name"],
                progress=None,
            )
            output = job_dir / f"step-{index + 1:02d}-{step.method_id}"
            output.mkdir()
            result = cfg.adapter(step.method_id)(
                sequence,
                output,
                cfg.paths(step.method_id),
                cfg.params(step.method_id, step.params),
                context,
                mask_path=step.mask_path,
                method_id=step.method_id,
            )
            sequence = validate_sequence(result, result.count)
            torch.cuda.empty_cache()
    emit("stage", stage="encode", message="正在导出并验证文件", progress=None)
    result = export_sequence(sequence, request.output, cfg)
    payload = {
        "output": result.path,
        "media": result.to_dict(),
        "sequence": str(sequence.path),
        "bit_depth": sequence.bit_depth,
        "steps": [asdict(step) for step in enabled],
        "sdr_preview": sequence.bit_depth == 16 and request.output.format == "mp4",
    }
    (job_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    emit("completed", **payload)
    return payload


def main():
    path = Path(sys.argv[1]).resolve()
    request = JobRequest.from_dict(json.loads(path.read_text(encoding="utf-8")))
    job_dir = path.parent
    cfg = Config(request.config_path)
    if not request.device:
        request.device = cfg.data["runtime"]["device"]
    cfg.validate_device(request.device, request.steps)
    if request.device.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = request.device.split(":", 1)[1]
        request.device = "cuda:0"
    os.environ.setdefault("CUDA_PATH", sys.prefix)
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    stream = sys.stdout

    def emit(kind, **data):
        stream.write(
            json.dumps({"type": kind, "payload": data}, ensure_ascii=False, default=str)
            + "\n"
        )
        stream.flush()

    def cancelled(_signum, _frame):
        raise KeyboardInterrupt("任务已取消")

    signal.signal(signal.SIGTERM, cancelled)
    try:
        import fcntl

        lock_path = Config(request.config_path).runtime_dir.parent / "gpu.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            emit("stage", stage="waiting", message="等待推理资源", progress=None)
            fcntl.flock(lock, fcntl.LOCK_EX)
            with (job_dir / "model.log").open(
                "a", buffering=1, encoding="utf-8"
            ) as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    execute(request, job_dir, emit)
    except KeyboardInterrupt:
        emit("cancelled", message="已取消")
        sys.exit(130)
    except Exception as exc:
        with (job_dir / "model.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        emit("failed", error=str(exc), log=str(job_dir / "model.log"))
        sys.exit(1)


if __name__ == "__main__":
    main()
