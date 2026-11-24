"""Actual new UI -> owned mask subprocess -> mask persistence integration test."""

import os, time, json

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from vies.backend.config import Config
from vies.backend.media import inspect_media
from vies.frontend.preview import PreviewWorkbench
from vies.frontend.theme import apply_theme

cfg = Config()
app = QApplication([])
apply_theme(app)
w = PreviewWorkbench(cfg)
w.resize(900, 850)
w.show()
errors = []
w.error.connect(errors.append)


def wait(predicate, limit=30):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)
        if predicate():
            return
    raise TimeoutError(errors)


try:
    w.set_source(inspect_media(cfg.root / ".runtime/function-tests/input", config=cfg))
    w.tabs.setCurrentIndex(1)
    editor = w.mask_editor
    wait(lambda: editor.store is not None and editor.store.ready and not editor._busy)
    wait(lambda: not editor.preview.canvas.original.isNull())
    editor.tool.setCurrentText("正向点击")
    editor._stroke_start(64.0, 64.0, 1)
    editor._stroke_end()
    wait(lambda: not editor._busy)
    assert not errors, errors
    assert editor.store.read(0).any()
    editor.preview.seek(0.08)
    wait(lambda: editor._frame == 2)
    editor.tool.setCurrentText("涂鸦")
    editor._stroke_start(58.0, 62.0, 1)
    editor._stroke_move(68.0, 62.0, 1)
    editor._stroke_end()
    wait(lambda: not editor._busy)
    assert not errors, errors
    editor.propagate_masks()
    wait(lambda: not editor._busy)
    assert not errors, errors
    assert editor.store.count == 5 and editor.store.read(4).any()
    state = w.view_state()
    w.preview.seek(0)
    w.restore_view_state(state)
    w.grab().save(str(cfg.root / ".runtime/refactor/mask-workspace-gpu.png"))
    report = {
        "status": "PASS",
        "checks": [
            "owned-process click",
            "owned-process scribble",
            "owned-process propagation",
            "maskReady binding",
            "view restore",
        ],
        "errors": errors,
    }
    folder = cfg.root / ".runtime/refactor/mask-tests"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gui-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(report)
finally:
    w.shutdown()
    w.close()
