"""Timestamp-based preview must reach a VFR video's entire presentation range."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from dataclasses import replace
import math
import time
import av
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtTest import QTest
from vies.backend.config import Config
from vies.backend.media import inspect_media, run_ffmpeg
from vies.frontend.decoding import FrameDecoder
from vies.frontend.preview import PreviewWidget


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def vfr(tmp_path_factory):
    root = tmp_path_factory.mktemp("preview vfr")
    path = root / "稀疏前半段.mkv"
    cfg = Config()
    # Drop two out of three frames in the first half, preserving their PTS.
    # The stream advertises 30 fps but only has 30 encoded frames over 1.5 s.
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x96:rate=30",
            "-t",
            "1.5",
            "-vf",
            "select='if(lt(t,0.75),not(mod(n,3)),1)'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            str(path),
        ],
        cfg,
    )
    info = inspect_media(path, config=cfg, count_frames=True)
    assert info.frame_count == 30
    assert info.duration == pytest.approx(1.5)
    assert info.rate == 30
    return cfg, info


def until(predicate, timeout=5):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= end:
            raise AssertionError("Preview decoder did not finish")
        QTest.qWait(10)


def pixels(image):
    data = image.bits()
    data.setsize(image.byteCount())
    return (
        np.frombuffer(data, np.uint8)
        .reshape(image.height(), image.bytesPerLine())[:, : image.width() * 3]
        .reshape(image.height(), image.width(), 3)
        .copy()
    )


def reference_at(info, seconds):
    """Independent linear decode by PTS, without the preview cache/seek code."""
    selected = None
    with av.open(info.path) as container:
        for frame in container.decode(video=0):
            if frame.time > seconds + 0.0001:
                break
            selected = frame.to_ndarray(format="rgb24")
    assert selected is not None
    return selected


def test_same_decoder_reaches_distinct_late_vfr_frames(qt_app, vfr):
    _, info = vfr
    decoder = FrameDecoder(cache_mb=8)
    ready = {}
    errors = []
    decoder.ready.connect(
        lambda token, image, stamp: ready.__setitem__(token, (image, stamp))
    )
    decoder.failed.connect(lambda token, message: errors.append(message))
    try:
        for token, seconds in enumerate([1.0, 1.4, 1.0], 1):
            decoder.request(info, seconds, token)
            until(lambda: token in ready or bool(errors))
            assert not errors
            np.testing.assert_array_equal(
                pixels(ready[token][0]), reference_at(info, seconds)
            )
        assert ready[2][1] > 1.3
        assert not np.array_equal(pixels(ready[1][0]), pixels(ready[2][0]))
        np.testing.assert_array_equal(pixels(ready[1][0]), pixels(ready[3][0]))
    finally:
        decoder.shutdown()


def test_video_frame_control_and_steps_follow_full_timeline(qt_app, vfr):
    cfg, info = vfr
    preview = PreviewWidget(cfg)
    errors = []
    preview.error.connect(errors.append)
    try:
        preview.set_source(info)
        assert preview.frame_spin.maximum() == 45
        assert preview.info.frame_count == 30  # Keep encoded-frame metadata intact.
        preview.seek(1.0)
        until(lambda: not preview.canvas.original.isNull())
        preview.seek(1.4)
        until(
            lambda: preview._current_frame == 42
            and not preview.canvas.original.isNull()
        )
        until(
            lambda: np.array_equal(
                pixels(preview.canvas.original), reference_at(info, 1.4)
            )
        )
        assert preview.frame_spin.value() == 43
        preview.step(1)
        assert preview.position == pytest.approx(43 / 30)
        preview.step(1)
        assert preview.position == pytest.approx(44 / 30)
        assert preview.frame_spin.value() == preview.frame_spin.maximum()
        preview.step(1)
        assert preview.position == pytest.approx(44 / 30)
        preview.frame_spin.setValue(43)
        assert preview.position == pytest.approx(1.4)
        preview.seek(1.41)
        preview.step(-1)
        assert preview.position == pytest.approx(41 / 30)
        assert not errors
    finally:
        preview.shutdown()


def test_sequence_ticks_still_use_real_frame_count(qt_app, vfr, tmp_path):
    import cv2

    cfg, video = vfr
    source = tmp_path / "held-last-frame"
    source.mkdir()
    for index, value in enumerate([20, 110, 240]):
        cv2.imwrite(
            str(source / f"{index:08d}.png"), np.full((32, 48, 3), value, np.uint8)
        )
    # An interpolated sequence may hold its final image beyond its last timestamp.
    info = replace(inspect_media(source, fps="30", config=cfg), duration=0.2)
    preview = PreviewWidget(cfg)
    try:
        preview.set_source(info)
        assert preview.frame_spin.maximum() == 3
        preview.seek(0.19)
        until(lambda: not preview.canvas.original.isNull())
        assert preview.position == pytest.approx(2 / 30)
        until(lambda: pixels(preview.canvas.original).mean() == 240)
        preview.step(1)
        assert preview.frame_spin.value() == 3
    finally:
        preview.shutdown()
