"""Qt-free process queue with immutable requests and durable job history."""

from copy import deepcopy
from pathlib import Path
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import yaml

from .config import Config, PROJECT_ROOT
from .contracts import JobRequest, JobEvent
from .media import inspect_media

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex[:8] + ".tmp")
    try:
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _process_identity(pid):
    try:
        # Start ticks distinguish a surviving service from a reused process ID.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


class BackendService:
    def __init__(self, config=None, on_event=None):
        self.config = config or Config()
        self.on_event = on_event or (lambda event: None)
        self.jobs = {}
        self._queue = queue.Queue()
        self._lock = threading.RLock()
        self._process = None
        self._active = None
        self._closed = False
        self._owner = {
            "pid": os.getpid(),
            "start": _process_identity(os.getpid()),
            "id": uuid.uuid4().hex,
        }
        self.config.runtime_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.config.runtime_dir.glob("*/state.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if (
                    not isinstance(record, dict)
                    or "id" not in record
                    or "status" not in record
                ):
                    continue
                owner = record.get("owner", {})
                alive = (
                    owner.get("start")
                    and _process_identity(owner.get("pid")) == owner["start"]
                )
                if record["status"] not in TERMINAL and not alive:
                    record.update(
                        status="interrupted", message="上次会话已结束，可重试任务"
                    )
                    atomic_json(path, record)
                self.jobs[record["id"]] = record
            except (OSError, ValueError, KeyError):
                continue
        self._thread = threading.Thread(
            target=self._dispatch, name="vies-job-queue", daemon=True
        )
        self._thread.start()

    def list_methods(self):
        return self.config.list_methods()

    def inspect_media(self, path, fps=None):
        return inspect_media(path, fps, self.config)

    def snapshot(self):
        with self._lock:
            # A CLI queue and desktop queue may coexist; don't mark another
            # living service's tasks interrupted or cancel its process blindly.
            for job_id, record in list(self.jobs.items()):
                if (
                    record.get("owner") != self._owner
                    and record["status"] not in TERMINAL
                ):
                    try:
                        self.jobs[job_id] = json.loads(
                            (Path(record["directory"]) / "state.json").read_text()
                        )
                    except (OSError, ValueError):
                        pass
            return deepcopy(list(self.jobs.values()))

    def busy(self):
        return any(record["status"] not in TERMINAL for record in self.snapshot())

    def submit_job(self, request):
        with self._lock:
            if self._closed:
                raise RuntimeError("任务队列已关闭")
        request = JobRequest.from_dict(request.to_dict())
        cfg = Config(request.config_path) if request.config_path else self.config
        cfg.validate_steps(request.steps)
        if not request.device:
            request.device = cfg.data["runtime"]["device"]
        cfg.validate_device(request.device, request.steps)
        info = inspect_media(request.source, request.fps, cfg)
        request.source = info.path
        request.fps = info.fps
        if request.audio_source:
            request.audio_source = str(
                Path(request.audio_source).expanduser().resolve()
            )
            if not inspect_media(request.audio_source, config=cfg).has_audio:
                raise ValueError("指定的音轨来源不包含声音")
        for step in request.steps:
            if step.enabled:
                step.params = cfg.params(step.method_id, step.params)
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", request.device):
            raise ValueError("设备应为 cpu 或 cuda:显卡序号")
        if request.device == "cuda":
            request.device = "cuda:0"
        if request.output.format not in ("mp4", "png", "tiff"):
            raise ValueError("不支持的输出格式")
        if (
            isinstance(request.output.crf, bool)
            or not isinstance(request.output.crf, int)
            or not 0 <= request.output.crf <= 51
        ):
            raise ValueError("CRF 必须为 0 到 51 的整数")
        if request.output.preset not in ("ultrafast", "fast", "medium", "slow"):
            raise ValueError("不支持的编码速度")
        if not isinstance(request.output.keep_audio, bool):
            raise ValueError("保留声音必须为开关值")
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        if not request.output.path:
            base = cfg.resolve(cfg.data["runtime"]["outputs_dir"])
            request.output.path = str(
                base
                / (
                    Path(request.source).stem
                    + "-"
                    + job_id
                    + (".mp4" if request.output.format == "mp4" else "")
                )
            )
        else:
            output = Path(request.output.path).expanduser().resolve()
            if request.output.format == "mp4":
                if not output.suffix:
                    output = output.with_suffix(".mp4")
                elif output.suffix.lower() != ".mp4":
                    raise ValueError("MP4 视频的输出文件名必须以 .mp4 结尾")
            request.output.path = str(output)
        if Path(request.output.path).exists():
            raise FileExistsError("输出路径已存在，请选择新名称")
        with self._lock:
            if any(
                record["output"] == request.output.path
                and record["status"] not in TERMINAL
                for record in self.jobs.values()
            ):
                raise ValueError("已有任务正在使用该输出路径，请选择新名称")
        directory = self.config.runtime_dir / job_id
        directory.mkdir()
        try:
            frozen = deepcopy(cfg.data)
            frozen["project_root"] = str(cfg.root)
            (directory / "config.yaml").write_text(
                yaml.safe_dump(frozen, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            request.config_path = str(directory / "config.yaml")
            for index, step in enumerate(request.steps):
                if step.enabled and step.mask_path:
                    source = Path(step.mask_path).expanduser().resolve()
                    destination = directory / f"mask-{index}"
                    shutil.copytree(source, destination)
                    step.mask_path = str(destination)
            atomic_json(directory / "request.json", request.to_dict())
            record = {
                "id": job_id,
                "status": "queued",
                "message": "等待处理",
                "progress": None,
                "source": request.source,
                "output": request.output.path,
                "created": time.time(),
                "directory": str(directory),
                "request": request.to_dict(),
                "owner": self._owner,
            }
            with self._lock:
                if self._closed:
                    raise RuntimeError("任务队列已关闭")
                self.jobs[job_id] = record
                self._persist(record)
                self._notify(JobEvent(job_id, "queued", deepcopy(record)))
                self._queue.put(job_id)
        except BaseException:
            with self._lock:
                self.jobs.pop(job_id, None)
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return job_id

    def _notify(self, event):
        try:
            self.on_event(event)
        except Exception:
            pass  # An observer must never kill the queue.

    def _persist(self, record):
        atomic_json(Path(record["directory"]) / "state.json", record)

    def _event(self, job_id, kind, payload):
        with self._lock:
            record = self.jobs[job_id]
            if record["status"] == "cancelled":
                return
            if kind == "stage":
                record["status"] = payload.get("stage", "running")
            if kind in TERMINAL:
                record["status"] = kind
            record.update(payload)
            record["updated"] = time.time()
            if kind == "completed":
                record.update(progress=1.0, message="处理完成")
            elif kind == "failed":
                record.update(progress=None, message=payload.get("error", "任务失败"))
            self._persist(record)
        self._notify(JobEvent(job_id, kind, payload))

    def _dispatch(self):
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            errors = process = None
            try:
                with self._lock:
                    record = self.jobs[job_id]
                    if record["status"] == "cancelled":
                        continue
                    directory = Path(record["directory"])
                    self._active = job_id
                    env = os.environ.copy()
                    env["PYTHONPATH"] = (
                        str(PROJECT_ROOT / "src")
                        + os.pathsep
                        + env.get("PYTHONPATH", "")
                    )
                    torch_lib = (
                        Path(sys.prefix)
                        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/torch/lib"
                    )
                    env["LD_LIBRARY_PATH"] = os.pathsep.join(
                        [
                            str(Path(sys.prefix) / "lib"),
                            str(torch_lib),
                            env.get("LD_LIBRARY_PATH", ""),
                        ]
                    )
                    env.setdefault(
                        "OMP_NUM_THREADS",
                        str(self.config.data["runtime"].get("threads", 4)),
                    )
                    errors = (directory / "worker.log").open("a", encoding="utf-8")
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "vies.backend.worker",
                            str(directory / "request.json"),
                        ],
                        cwd=directory,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=errors,
                        text=True,
                        bufsize=1,
                        start_new_session=True,
                    )
                    self._process = process
                    record["worker_pid"] = process.pid
                    self._persist(record)
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                        if not isinstance(event.get("payload"), dict):
                            raise ValueError("Malformed worker event")
                        self._event(job_id, event["type"], event["payload"])
                    except (ValueError, KeyError, AttributeError):
                        errors.write(line)
                        errors.flush()
                code = process.wait()
                if self.jobs[job_id]["status"] not in TERMINAL:
                    self._event(
                        job_id,
                        "failed",
                        {
                            "error": f'推理进程异常退出（{code}），详见 {directory / "worker.log"}'
                        },
                    )
            except Exception as exc:
                if process and process.poll() is None:
                    self._terminate(process)
                self._event(job_id, "failed", {"error": str(exc)})
            finally:
                if process and process.stdout:
                    process.stdout.close()
                if errors:
                    errors.close()
                with self._lock:
                    self._process = None
                    self._active = None

    @staticmethod
    def _terminate(process):
        """Signal only the process group created for this queue's worker."""
        members = {}
        for path in Path("/proc").iterdir():
            if not path.name.isdigit():
                continue
            try:
                fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) == process.pid:
                    members[int(path.name)] = fields[19]
            except (OSError, IndexError, ValueError):
                continue
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

        def finish():
            # A child may ignore TERM after the Python worker has already
            # exited. Track original process identities before escalating.
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                alive = any(
                    _process_identity(pid) == identity
                    for pid, identity in members.items()
                )
                if not alive:
                    break
                time.sleep(0.1)
            if any(
                _process_identity(pid) == identity for pid, identity in members.items()
            ):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

        threading.Thread(target=finish, name="vies-cancel", daemon=True).start()

    def cancel_job(self, job_id):
        with self._lock:
            record = self.jobs[job_id]
            if record["status"] in TERMINAL:
                return
            if record.get("owner") != self._owner:
                raise ValueError("此任务由另一个 VIES 会话运行，请在原会话中取消")
            record.update(status="cancelled", message="已取消", progress=None)
            self._persist(record)
            process = self._process if self._active == job_id else None
            if process and process.poll() is None:
                self._terminate(process)
        self._notify(JobEvent(job_id, "cancelled", {"message": "已取消"}))

    def retry_job(self, job_id):
        with self._lock:
            record = self.jobs[job_id]
            if record["status"] not in TERMINAL:
                raise ValueError("任务尚未结束")
            request = JobRequest.from_dict(record["request"])
            request.output.path = ""
        return self.submit_job(request)

    def close(self, cancel=False):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if cancel:
            for record in self.snapshot():
                if record.get("owner") == self._owner:
                    self.cancel_job(record["id"])
        self._queue.put(None)

    def wait_closed(self, timeout=None):
        """For CLI/tests; never call synchronously from a GUI event handler."""
        self._thread.join(timeout)
        return not self._thread.is_alive()
