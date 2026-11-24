"""Qt-free public contracts shared by desktop, CLI and method adapters."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable
import time


@dataclass
class MediaInfo:
    path: str
    kind: str
    width: int
    height: int
    fps: str
    duration: float
    frame_count: int
    has_audio: bool = False
    rotation: int = 0
    vfr: bool = False
    audio_codec: str = ""
    start_time: float = 0.0
    audio_start: float = 0.0
    warnings: list[str] = field(default_factory=list)
    bit_depth: int = 8
    audio_source: str | None = None
    frame_count_exact: bool = False
    video_stream_index: int = 0
    audio_stream_index: int | None = None

    @property
    def rate(self):
        from fractions import Fraction

        return float(Fraction(self.fps))

    def to_dict(self):
        return asdict(self)


@dataclass
class Step:
    method_id: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    mask_path: str | None = None


@dataclass
class OutputSpec:
    path: str = ""
    format: str = "mp4"
    keep_audio: bool = True
    crf: int = 18
    preset: str = "medium"


@dataclass
class JobRequest:
    source: str
    steps: list[Step]
    output: OutputSpec = field(default_factory=OutputSpec)
    fps: str | None = None
    device: str | None = None
    config_path: str | None = None
    audio_source: str | None = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["steps"] = [
            Step(**s) if isinstance(s, dict) else s for s in data.get("steps", [])
        ]
        output = data.get("output", {})
        data["output"] = OutputSpec(**output) if isinstance(output, dict) else output
        return cls(**data)


@dataclass
class FrameSequence:
    path: Path
    fps: str
    duration: float
    width: int
    height: int
    count: int
    audio_source: str | None = None
    bit_depth: int = 8


@dataclass
class RunContext:
    job_dir: Path
    device: str
    emit: Callable

    def progress(self, current, total, message=""):
        self.emit(
            "progress",
            progress=max(0.0, min(1.0, current / max(1, total))),
            message=message,
        )


@dataclass
class JobEvent:
    job_id: str
    type: str
    payload: dict = field(default_factory=dict)
    time: float = field(default_factory=time.time)

    def to_dict(self):
        return asdict(self)
