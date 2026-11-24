"""Mask persistence must preserve source identity, dimensions and every frame."""

from pathlib import Path
import json
import cv2
import numpy as np
import pytest
from vies.backend.config import Config
from vies.backend.media import inspect_media
from vies.backend.masks import MaskStore


@pytest.fixture
def store(tmp_path):
    source = tmp_path / "素材"
    source.mkdir()
    for i in range(5):
        cv2.imwrite(
            str(source / f"frame{i+1}.png"), np.full((32, 48, 3), i * 20, np.uint8)
        )
    config = Config()
    config.data["runtime"]["cache_dir"] = str(tmp_path / "cache/jobs")
    result = MaskStore(inspect_media(source, fps="30000/1001", config=config), config)
    result.prepare()
    return result


def test_complete_sequence_and_metadata(store):
    assert len(list(store.path.glob("*.png"))) == 5
    data = json.loads((store.path / "mask.json").read_text())
    assert data["count"] == 5 and data["width"] == 48 and data["height"] == 32
    assert data["source"] == store.info.path and data["fps"] == "30000/1001"
    assert not store.has_masks()


def test_multiframe_undo_restores_labels_and_annotations(store):
    store.checkpoint([0])
    mask = store.read(0)
    mask[4:12, 8:20] = 2
    store.write(0, mask)
    assert store.annotations == {0} and store.read(0).max() == 2
    store.checkpoint(range(store.count))
    for i in range(store.count):
        store.write(i, mask, annotate=False)
    assert store.undo() and store.read(4).sum() == 0 and store.read(0).max() == 2
    assert store.undo() and not store.has_masks() and store.read(0).sum() == 0


def test_import_rejects_wrong_source_and_dimensions(store, tmp_path):
    other = tmp_path / "wrong"
    other.mkdir()
    for i in range(5):
        cv2.imwrite(str(other / f"{i:08d}.png"), np.zeros((32, 48), np.uint8))
    (other / "mask.json").write_text(
        json.dumps({"source": str(tmp_path / "different.mp4")})
    )
    with pytest.raises(ValueError, match="其他素材"):
        store.import_masks(other)
    (other / "mask.json").unlink()
    cv2.imwrite(str(other / "00000001.png"), np.zeros((31, 48), np.uint8))
    with pytest.raises(ValueError, match="尺寸"):
        store.import_masks(other)
    assert not store.has_masks()


def test_binary_import_normalizes_and_preserves_all_frames(store, tmp_path):
    masks = tmp_path / "binary"
    masks.mkdir()
    for i in range(5):
        image = np.zeros((32, 48), np.uint8)
        image[4:9, 5:12] = 255
        cv2.imwrite(str(masks / f"{i:08d}.png"), image)
    store.import_masks(masks)
    assert store.annotations == set(range(5))
    assert all(store.read(i).max() == 1 for i in range(5))
    store.reset(2)
    assert 2 not in store.annotations and store.read(2).sum() == 0
    assert store.undo() and store.read(2).max() == 1


def test_click_distance_maps_match_squared_euclidean_distance():
    from vies.methods.segmentation.mivos.fbrs.utils.cython import get_dist_maps

    points = np.array([[1, 2], [-1, -1], [3, 4], [-1, -1]], np.float32)
    result = get_dist_maps(points, 5, 6, 2.0)
    rows, cols = np.mgrid[:5, :6]
    np.testing.assert_allclose(
        result[0], ((rows - 1) / 2.0) ** 2 + ((cols - 2) / 2.0) ** 2
    )
    np.testing.assert_allclose(
        result[1], ((rows - 3) / 2.0) ** 2 + ((cols - 4) / 2.0) ** 2
    )
    empty = get_dist_maps(np.full((2, 2), -1, np.float32), 5, 6, 2.0)
    assert np.all(empty == 1e6)
