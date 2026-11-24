"""CPU-only mask persistence and undo; GPU models run in mask_worker processes."""

from pathlib import Path
from dataclasses import replace
from collections import deque
from copy import deepcopy
import hashlib, json, shutil, uuid
import numpy as np
import cv2
from .config import Config
from .media import decode_media, inspect_media
from .contracts import MediaInfo
from vies.methods.common import image_paths


def _write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


class MaskStore:
    def __init__(self, info, config=None):
        self.config = config or Config()
        self.info = info
        source = Path(info.path).resolve()
        stat = source.stat()
        fingerprint = f"{source}:{stat.st_mtime_ns}:{stat.st_size}:{info.fps}:{info.width}:{info.height}"
        key = hashlib.sha256(fingerprint.encode()).hexdigest()[:20]
        self.root = self.config.runtime_dir.parent / "masks" / key
        self.root.mkdir(parents=True, exist_ok=True)
        self.frames = self.root / "frames"
        self.path = self.root / "masks"
        self.path.mkdir(exist_ok=True)
        self.annotations = set()
        self.clicks = {}
        self.scribbles = {}
        self._undo = deque(maxlen=20)
        self.ready = False
        meta = self.path / "mask.json"
        if meta.exists():
            data = json.loads(meta.read_text())
            self.annotations = set(data.get("annotations", []))
            self.clicks = data.get("clicks", {})
            self.scribbles = data.get("scribbles", {})
        self.count = info.frame_count
        self._cached_index = -1
        self._cached_mask = None

    def prepare(self, progress=None):
        if not self.frames.exists():
            stage = self.root / ("frames-" + uuid.uuid4().hex[:8])
            try:
                sequence = decode_media(self.info, stage, self.config, progress)
                stage.rename(self.frames)
            except BaseException:
                shutil.rmtree(stage, ignore_errors=True)
                raise
        files = image_paths(self.frames)
        self.count = len(files)
        self.info = replace(self.info, frame_count=self.count, frame_count_exact=True)
        self.annotations = {i for i in self.annotations if 0 <= i < self.count}
        blank = np.zeros((self.info.height, self.info.width), np.uint8)
        for i in range(self.count):
            file = self.path / f"{i:08d}.png"
            if not file.exists() and not cv2.imwrite(str(file), blank):
                raise OSError("无法写入掩码缓存")
        self.ready = True
        self.save_metadata()
        return self

    def metadata(self):
        return {
            "version": 1,
            "source": self.info.path,
            "width": self.info.width,
            "height": self.info.height,
            "count": self.count,
            "fps": self.info.fps,
            "objects": self.config.data["segmentation"].get("objects", 3),
            "annotations": sorted(self.annotations),
            "clicks": self.clicks,
            "scribbles": self.scribbles,
        }

    def save_metadata(self):
        _write_json(self.path / "mask.json", self.metadata())

    def read(self, index):
        if not 0 <= index < self.count:
            raise IndexError("掩码帧索引越界")
        if self._cached_index != index:
            mask = cv2.imread(str(self.path / f"{index:08d}.png"), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((self.info.height, self.info.width), np.uint8)
            self._cached_index = index
            self._cached_mask = mask
        return self._cached_mask.copy()

    def write(self, index, mask, annotate=True):
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.shape != (self.info.height, self.info.width):
            raise ValueError("掩码尺寸与源画面不一致")
        if mask.max(initial=0) > self.config.data["segmentation"].get("objects", 3):
            raise ValueError("掩码目标编号超出范围")
        temporary = self.path / f".{index:08d}-{uuid.uuid4().hex}.png"
        try:
            if not cv2.imwrite(str(temporary), mask):
                raise OSError("掩码保存失败")
            temporary.replace(self.path / f"{index:08d}.png")
        finally:
            temporary.unlink(missing_ok=True)
        self._cached_index = index
        self._cached_mask = mask
        if annotate:
            self.annotations.add(index)
        self.save_metadata()

    def checkpoint(self, indices):
        folder = self.root / "undo" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        for index in indices:
            shutil.copy2(self.path / f"{index:08d}.png", folder / f"{index:08d}.png")
        if len(self._undo) == self._undo.maxlen:
            shutil.rmtree(self._undo[0][0], ignore_errors=True)
        self._undo.append((folder, deepcopy(self.metadata())))

    def undo(self):
        if not self._undo:
            return False
        folder, data = self._undo.pop()
        for file in folder.glob("*.png"):
            shutil.copy2(file, self.path / file.name)
        shutil.rmtree(folder, ignore_errors=True)
        self.annotations = set(data["annotations"])
        self.clicks = data["clicks"]
        self.scribbles = data["scribbles"]
        self._cached_index = -1
        self.save_metadata()
        return True

    def reset(self, index):
        self.checkpoint([index])
        self.write(
            index,
            np.zeros((self.info.height, self.info.width), np.uint8),
            annotate=False,
        )
        self.annotations.discard(index)
        for key in list(self.clicks):
            if key.startswith(f"{index}:"):
                del self.clicks[key]
        self.scribbles.pop(str(index), None)
        self.save_metadata()

    def import_masks(self, path, progress=None, cancelled=None):
        files = image_paths(path)
        if len(files) != self.count:
            raise ValueError(f"掩码为 {len(files)} 帧，素材实际为 {self.count} 帧")
        metadata = Path(path) / "mask.json"
        data = {}
        if metadata.exists():
            data = json.loads(metadata.read_text())
            if (
                data.get("source")
                and Path(data["source"]).resolve() != Path(self.info.path).resolve()
            ):
                raise ValueError("这组掩码绑定了其他素材")
        stage = self.root / ("import-" + uuid.uuid4().hex)
        stage.mkdir()
        annotations = set()
        try:
            for index, file in enumerate(files):
                if cancelled and cancelled():
                    raise InterruptedError("已取消掩码导入")
                mask = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (self.info.height, self.info.width):
                    raise ValueError(f"掩码尺寸不匹配：{file.name}")
                if mask.max(initial=0) > self.config.data["segmentation"].get(
                    "objects", 3
                ):
                    mask = (mask > 0).astype(np.uint8)
                if mask.any():
                    annotations.add(index)
                if not cv2.imwrite(str(stage / f"{index:08d}.png"), mask):
                    raise OSError("掩码导入写入失败")
                if progress:
                    progress((index + 1) / self.count, "正在导入掩码")
            if cancelled and cancelled():
                raise InterruptedError("已取消掩码导入")
            self.checkpoint(range(self.count))
            if cancelled and cancelled():
                raise InterruptedError("已取消掩码导入")
            self.annotations = {
                int(i)
                for i in data.get("annotations", annotations)
                if 0 <= int(i) < self.count
            }
            self.clicks = {}
            self.scribbles = {}
            _write_json(stage / "mask.json", self.metadata())
            old = self.root / ("previous-" + uuid.uuid4().hex)
            self.path.rename(old)
            try:
                stage.rename(self.path)
            except BaseException:
                old.rename(self.path)
                raise
            shutil.rmtree(old, ignore_errors=True)
            self._cached_index = -1
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def apply_result(self, folder, indices, annotate=True):
        for i in indices:
            mask = cv2.imread(str(Path(folder) / f"{i:08d}.png"), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError("掩码推理没有生成完整结果")
            self.write(i, mask, annotate=annotate)

    def has_masks(self):
        return bool(self.annotations)

    def request(self, operation, index, **params):
        if not self.ready:
            raise ValueError("素材尚未完成准备")
        directory = self.root / "operations" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        data = {
            "operation": operation,
            "frame": index,
            "source": str(self.frames),
            "masks": str(self.path),
            "output": str(directory / "output"),
            "width": self.info.width,
            "height": self.info.height,
            "count": self.count,
            "objects": self.config.data["segmentation"].get("objects", 3),
            "annotations": sorted(self.annotations),
            "device": self.config.data["runtime"]["device"],
            "lock": str(self.config.runtime_dir.parent / "gpu.lock"),
            "weights": {
                key: str(self.config.resolve(value))
                for key, value in self.config.data["segmentation"][
                    "model_paths"
                ].items()
            },
            "resolution": self.config.data["segmentation"].get("propagation_size", 480),
            **params,
        }
        _write_json(directory / "request.json", data)
        return directory / "request.json"
