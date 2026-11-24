"""Workbench integration: real Qt widgets, durable workspace and video export."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from copy import deepcopy
from pathlib import Path
import time
import pytest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtTest import QTest
from PyQt5.QtCore import Qt
from vies.backend.config import Config
from vies.backend.media import inspect_media, run_ffmpeg
from vies.frontend.window import MainWindow
from vies.frontend.forms import MethodPicker
from vies.frontend.theme import apply_theme


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    cfg = Config()
    cfg.data = deepcopy(cfg.data)
    cfg.methods = cfg.data["methods"]
    cfg.data["runtime"].update(
        cache_dir=str(tmp_path / "jobs"), outputs_dir=str(tmp_path / "outputs")
    )
    monkeypatch.setattr(MainWindow, "_restore_autosave", lambda self: None)
    monkeypatch.setattr(MainWindow, "_autosave", lambda self: None)
    monkeypatch.setattr(
        MainWindow, "_read_json", staticmethod(lambda path, fallback: fallback)
    )
    w = MainWindow(cfg)
    w.show()
    w.test_errors = []
    w._show_error = w.test_errors.append
    yield w
    w.service.close(cancel=True)
    w._submitting = False
    w.close()
    QTest.qWait(100)
    assert not w.test_errors, w.test_errors


def until(predicate, seconds=20):
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > seconds:
            raise AssertionError("Qt operation timed out")
        QTest.qWait(30)


def sequence(path, count=5):
    import cv2, numpy as np

    path.mkdir()
    for i in range(count):
        im = np.zeros((64, 96, 3), np.uint8)
        im[:, :, i % 3] = 70 + i * 30
        cv2.imwrite(str(path / f"{i:08d}.png"), im)
    return path


def test_parameters_order_and_workspace_roundtrip(window, tmp_path):
    source = sequence(tmp_path / "图像序列")
    info = inspect_media(source, config=window.config)
    window._add_asset(info, thumbnail=window._thumbnail(info))
    window.add_step("fastdvdnet")
    window.params_form.widgets["noise_sigma"].setValue(37.5)
    window.add_step("rife")
    window.params_form.widgets["rate"].setCurrentIndex(2)
    window.move_step(-1)
    assert [s.method_id for s in window.steps()] == ["rife", "fastdvdnet"]
    assert window.steps()[0].params["rate"] == 8
    assert window.steps()[1].params["noise_sigma"] == 37.5
    window.step_list.item(1).setCheckState(Qt.Unchecked)
    window.preview.restore_view_state(
        {"preview": {"position": 0.08, "zoom": 1.5, "volume": 42}}
    )
    snapshot = window.workspace_data()
    window.restore_workspace(snapshot)
    assert window.preview.view_state()["preview"]["zoom"] == 1.5
    assert window.preview.view_state()["preview"]["position"] == pytest.approx(0.08)
    assert window.preview.view_state()["preview"]["volume"] == 42
    assert window.steps()[0].params["rate"] == 8
    assert window.steps()[1].enabled is False
    assert window.assets[window.active_asset]["info"].path == str(source)
    window.step_list.setCurrentRow(1)
    window._reset_parameters()
    assert window.steps()[1].params["noise_sigma"] == 25.0
    window.sequence_fps.setValue(29.97)
    assert window.assets[window.active_asset]["info"].fps == "29.97"


def test_new_method_uses_config_without_ui_branch(window):
    spec = {
        "name": "测试转换",
        "category": "测试分类",
        "description": "配置注册的方法",
        "adapter": "unused:unused",
        "model_path": "test.pth",
        "params": {
            "amount": {
                "type": "float",
                "label": "幅度",
                "default": 0.4,
                "min": 0.0,
                "max": 1.0,
            },
            "quality": {
                "type": "choice",
                "label": "质量",
                "default": "fine",
                "choices": ["fast", "fine"],
            },
            "enabled_feature": {"type": "bool", "label": "选项", "default": True},
        },
    }
    window.config.methods["extension"] = spec
    window.methods["extension"] = deepcopy(spec)
    window.add_step("extension")
    assert window.params_form.values() == {
        "amount": 0.4,
        "quality": "fine",
        "enabled_feature": True,
    }
    window.params_form.widgets["amount"].setValue(0.7)
    assert window.steps()[-1].params["amount"] == 0.7
    picker = MethodPicker(window.methods, window)
    picker.search.setText("测试转换")
    visible = []
    for i in range(picker.tree.topLevelItemCount()):
        category = picker.tree.topLevelItem(i)
        if category.isHidden():
            continue
        visible.extend(
            category.child(j).data(0, Qt.UserRole)
            for j in range(category.childCount())
            if not category.child(j).isHidden()
        )
    assert visible == ["extension"]
    picker.deleteLater()


def test_masks_follow_selected_source(window, tmp_path, monkeypatch):
    monkeypatch.setattr(window.preview, "set_mask_path", lambda path: None)
    a = inspect_media(sequence(tmp_path / "a"), config=window.config)
    b = inspect_media(sequence(tmp_path / "b"), config=window.config)
    aid = window._add_asset(a)
    window.add_step("dstt")
    mask_path = str(tmp_path / "a_masks")
    window._mask_ready(mask_path)
    bid = window._add_asset(b)
    assert window.steps()[0].mask_path is None
    window.asset_list.setCurrentItem(window._asset_item(aid))
    assert window.steps()[0].mask_path == mask_path
    window.asset_list.setCurrentItem(window._asset_item(bid))
    assert window.steps()[0].mask_path is None


def test_small_window_keeps_submit_and_queue_visible(window):
    for width, height in [(1280, 800), (1100, 720)]:
        window.resize(width, height)
        QTest.qWait(50)
        assert not window.start_button.visibleRegion().isEmpty()
        assert not window.retry_button.visibleRegion().isEmpty()
        assert (
            window.start_button.mapTo(
                window, window.start_button.rect().bottomRight()
            ).y()
            < window.height()
        )
        assert window.output_summary.isVisible()


def test_gui_import_export_audio_result_and_reuse(window, tmp_path):
    source = tmp_path / "有声音的视频.mp4"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30000/1001",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1.001",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-n",
            source,
        ],
        window.config,
    )
    window.import_path(source)
    until(lambda: len(window.assets) == 1)
    info = window.assets[window.active_asset]["info"]
    assert info.has_audio and info.fps == "30000/1001"
    output = tmp_path / "导出结果.mp4"
    window.output_path.setText(str(output))
    window.submit_job()
    until(
        lambda: bool(window.service.snapshot())
        and all(
            r["status"] in ("completed", "failed", "cancelled")
            for r in window.service.snapshot()
        ),
        seconds=30,
    )
    records = window.service.snapshot()
    assert records[-1]["status"] == "completed", records[-1]
    until(lambda: any(a["role"] == "result" for a in window.assets.values()))
    result = inspect_media(output, config=window.config, count_frames=True)
    assert result.has_audio and result.frame_count == 30
    assert abs(result.duration - info.duration) < 0.1
    window._select_job(records[-1]["id"])
    window.show_selected_result()
    until(lambda: window.assets[window.active_asset]["role"] == "result")
    assert not window.preview.tabs.isTabEnabled(1)
    window.use_result_as_source()
    assert window.assets[window.active_asset]["role"] == "source"
    assert window.preview.tabs.isTabEnabled(1)
    assert window.assets[window.active_asset]["info"].path == str(output)
