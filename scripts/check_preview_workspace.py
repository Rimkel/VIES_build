"""Reproducible desktop preview/audio/rotation regression; no models required."""

import os, time, json, shutil
from pathlib import Path
import cv2, numpy as np
from PyQt5.QtWidgets import QApplication
from vies.backend.config import Config
from vies.backend.media import inspect_media, decode_media, run_ffmpeg
from vies.frontend.preview import PreviewWidget

cfg = Config()
folder = cfg.root / ".runtime/refactor/preview-tests"
folder.mkdir(parents=True, exist_ok=True)
run_ffmpeg(
    [
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30000/1001",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "3.003",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-c:a",
        "aac",
        "-shortest",
        "-y",
        folder / "audio.mp4",
    ],
    cfg,
)
run_ffmpeg(
    [
        "-display_rotation:v:0",
        "90",
        "-i",
        folder / "audio.mp4",
        "-c",
        "copy",
        "-y",
        folder / "rotated.mp4",
    ],
    cfg,
)
app = QApplication([])
widget = PreviewWidget(cfg)
widget.resize(1100, 760)
widget.show()
widget.player.setVolume(0)
errors = []
notes = []
widget.error.connect(errors.append)
widget.status.connect(notes.append)


def spin(seconds):
    t = time.monotonic()
    while time.monotonic() - t < seconds:
        app.processEvents()
        time.sleep(0.01)


try:
    widget.set_source(inspect_media(folder / "audio.mp4", config=cfg))
    spin(1.0)
    assert not widget.canvas.original.isNull(), errors
    deadline = time.monotonic() + 10
    while not widget._audio_ok and time.monotonic() < deadline:
        spin(0.1)
    assert widget._audio_ok, notes
    widget.toggle_play()
    start = time.monotonic()
    samples = []
    for _ in range(12):
        spin(0.1)
        samples.append(
            {
                "wall_ms": round((time.monotonic() - start) * 1000),
                "audio_ms": widget.player.position(),
            }
        )
    widget.pause()
    max_error = max(abs(x["wall_ms"] - x["audio_ms"]) for x in samples)
    assert max_error < 100, (max_error, samples)
    widget.seek(0.5)
    spin(0.3)
    assert widget._current_frame == 14
    widget.set_result(inspect_media(folder / "audio.mp4", config=cfg))
    spin(0.3)
    assert not widget.canvas.result.isNull()
    state = widget.view_state()
    widget.seek(0)
    widget.restore_view_state(state)
    assert abs(widget.position - 0.5) < 0.001
    widget.grab().save(str(folder / "playback.png"))
    rotated = inspect_media(folder / "rotated.mp4", config=cfg)
    widget.set_source(rotated)
    widget.set_result(None)
    spin(0.7)
    assert (widget.canvas.original.width(), widget.canvas.original.height()) == (
        720,
        1280,
    )
    frames = folder / "rotated-frames"
    if frames.exists():
        shutil.rmtree(frames)
    decode_media(rotated, frames, cfg)
    reference = cv2.cvtColor(
        cv2.imread(str(frames / "00000000.png")), cv2.COLOR_BGR2RGB
    )
    image = widget.canvas.original
    ptr = image.bits()
    ptr.setsize(image.byteCount())
    array = (
        np.frombuffer(ptr, np.uint8)
        .reshape(image.height(), image.bytesPerLine())[:, : image.width() * 3]
        .reshape(image.height(), image.width(), 3)
    )
    mae = float(np.abs(reference.astype(float) - array.astype(float)).mean())
    assert mae < 3, mae
    report = {
        "status": "PASS",
        "audio_max_clock_error_ms": max_error,
        "audio_samples": samples,
        "seek_frame": 14,
        "rotation": rotated.rotation,
        "rotation_mae": mae,
        "errors": errors,
        "notes": notes,
    }
    (folder / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
finally:
    widget.shutdown()
    widget.close()
