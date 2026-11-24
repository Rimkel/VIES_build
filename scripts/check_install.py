"""Read-only installation check. No weight or code downloads."""

import importlib, json, subprocess, sys
from vies.backend.config import Config
from vies.backend.media import binary


def main():
    cfg = Config()
    errors = []
    for module in [
        "torch",
        "torchvision",
        "PyQt5.QtWidgets",
        "av",
        "cv2",
        "cupy",
        "mmcv.ops",
        "cvxopt",
        "scipy",
        "omegaconf",
        "easydict",
    ]:
        try:
            loaded = importlib.import_module(module)
            print("OK", module, getattr(loaded, "__version__", ""))
        except Exception as exc:
            errors.append(f"{module}: {exc}")
    for name in ("ffmpeg", "ffprobe"):
        try:
            result = subprocess.run(
                [binary(name, cfg), "-version"],
                check=True,
                capture_output=True,
                text=True,
            )
            print("OK", result.stdout.splitlines()[0])
        except Exception as exc:
            errors.append(str(exc))
    for mid in cfg.methods:
        try:
            cfg.paths(mid)
            print("OK", mid, "权重完整")
        except Exception as exc:
            errors.append(str(exc))
    for key, path in cfg.data["segmentation"]["model_paths"].items():
        if not cfg.resolve(path).is_file():
            errors.append(f"掩码 {key} 缺少权重 {path}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    import torch

    print("CUDA available:", torch.cuda.is_available())
    return 0


if __name__ == "__main__":
    sys.exit(main())
