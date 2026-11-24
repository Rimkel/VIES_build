"""Small inference utilities, independent of the desktop UI."""

from pathlib import Path
import re


def image_paths(folder):
    def key(p):
        return [
            int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.name)
        ]

    files = sorted(
        (
            p
            for p in Path(folder).iterdir()
            if p.is_file()
            and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        ),
        key=key,
    )
    if not files:
        raise ValueError(f"没有可读取的图像：{folder}")
    return files


def write_rgb(path, image):
    import cv2
    import numpy as np

    image = np.asarray(image)
    if image.dtype not in (np.uint8, np.uint16):
        image = np.clip(image, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise IOError(f"写入图像失败：{path}")


def load_weights(path):
    import torch

    return torch.load(str(path), map_location="cpu")
