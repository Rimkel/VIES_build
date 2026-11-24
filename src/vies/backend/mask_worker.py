"""Short-lived GPU mask operation; owns no GUI objects and releases all CUDA state."""

from pathlib import Path
import contextlib, json, os, sys, traceback


def execute(data, emit):
    import cv2, numpy as np, torch
    from vies.methods.common import image_paths
    from vies.methods.segmentation.mivos.interact.interactive_utils import (
        images_to_torch,
    )
    from vies.methods.segmentation.mivos.util.tensor_util import pad_divide_by
    from vies.methods.segmentation.mivos.model.aggregate import aggregate_wbg

    device = "cuda:0" if data["device"].startswith("cuda") else "cpu"
    torch.set_num_threads(4)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("掩码模型需要可用的 CUDA 环境")
    files = image_paths(data["source"])
    index = data["frame"]
    width, height = data["width"], data["height"]
    objects = data["objects"]
    scale = min(1.0, data["resolution"] / min(width, height))
    w = max(16, round(width * scale))
    h = max(16, round(height * scale))

    def image(i):
        bgr = cv2.imread(str(files[i]))
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h))

    def mask(i):
        return cv2.resize(
            cv2.imread(str(Path(data["masks"]) / f"{i:08d}.png"), cv2.IMREAD_GRAYSCALE),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        )

    def save(i, value):
        value = cv2.resize(
            np.asarray(value, dtype=np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        if not cv2.imwrite(str(out / f"{i:08d}.png"), value):
            raise OSError("掩码结果写入失败")

    out = Path(data["output"])
    out.mkdir(exist_ok=False)
    weights = data["weights"]
    op = data["operation"]
    for path in weights.values():
        if not Path(path).is_file():
            raise FileNotFoundError(f"缺少掩码权重：{path}")
    if op == "click":
        from vies.methods.segmentation.mivos.interact.fbrs_controller import (
            FBRSController,
        )

        emit("progress", message="加载点击分割模型", progress=None)
        controller = FBRSController(weights["click"], device=device)
        tensor = images_to_torch(image(index)[None], device="cpu")[:, 0]
        tensor, pad = pad_divide_by(tensor, 16)
        result = None
        # f-BRS optimizes feature scales after several clicks; gradients are required.
        with torch.enable_grad():
            for i, point in enumerate(data["clicks"]):
                result = controller.interact(
                    tensor,
                    point["x"] * w / width + pad[0],
                    point["y"] * h / height + pad[2],
                    point["positive"],
                )
                emit(
                    "progress",
                    message="细化目标边界",
                    progress=(i + 1) / len(data["clicks"]),
                )
        selected = (
            result.detach()
            .cpu()
            .numpy()
            .reshape(tensor.shape[-2:])[pad[2] : pad[2] + h, pad[0] : pad[0] + w]
            > 0.5
        )
        current = mask(index)
        current[current == data["object"]] = 0
        current[selected] = data["object"]
        save(index, current)
        return [index]
    if op == "scribble":
        from vies.methods.segmentation.mivos.model.s2m.s2m_network import (
            deeplabv3plus_resnet50,
        )
        from vies.methods.segmentation.mivos.interact.s2m_controller import (
            S2MController,
        )

        emit("progress", message="加载涂鸦分割模型", progress=None)
        net = deeplabv3plus_resnet50(pretrained_backbone=False).to(device).eval()
        net.load_state_dict(
            torch.load(weights["scribble"], map_location="cpu"), strict=True
        )
        controller = S2MController(net, objects, 255, device=device)
        tensor = images_to_torch(image(index)[None], device="cpu")[:, 0]
        tensor, pad = pad_divide_by(tensor, 16)
        previous = torch.from_numpy(mask(index).astype(np.int64))[None]
        previous, _ = pad_divide_by(previous, 16)
        scribbles = np.full((h, w), 255, np.uint8)
        for stroke in data["strokes"]:
            points = [
                (
                    min(w - 1, max(0, round(p[0] * w / width))),
                    min(h - 1, max(0, round(p[1] * h / height))),
                )
                for p in stroke["points"]
            ]
            thickness = max(1, round(stroke.get("size", 3) * w / width))
            label = int(stroke["object"])
            for point in points:
                cv2.circle(scribbles, point, max(1, thickness // 2), label, -1)
            for a, b in zip(points, points[1:]):
                cv2.line(scribbles, a, b, label, thickness)
        with torch.no_grad():
            prob = controller.interact(tensor, previous, scribbles)
            result = (
                aggregate_wbg(prob, keep_bg=True, hard=True).argmax(0)[0].cpu().numpy()
            )
        save(index, result[pad[2] : pad[2] + h, pad[0] : pad[0] + w])
        return [index]
    if op == "propagate":
        from vies.methods.segmentation.mivos.model.propagation.prop_net import (
            PropagationNetwork,
        )
        from vies.methods.segmentation.mivos.model.fusion_net import FusionNet
        from vies.methods.segmentation.mivos.inference_core import InferenceCore

        anchors = sorted(set(data["annotations"]))
        if not anchors:
            raise ValueError("请先在至少一帧上标记目标")
        emit("progress", message="加载传播与融合模型", progress=None)
        prop = PropagationNetwork().to(device).eval()
        prop.load_state_dict(
            torch.load(weights["propagation"], map_location="cpu"), strict=True
        )
        fusion = FusionNet().to(device).eval()
        fusion.load_state_dict(
            torch.load(weights["fusion"], map_location="cpu"), strict=True
        )
        frames = np.stack([image(i) for i in range(len(files))])
        tensor = images_to_torch(frames, device="cpu")
        del frames
        processor = InferenceCore(
            prop, fusion, tensor, objects, mem_profile=3, mem_freq=5, device=device
        )
        total = max(1, len(anchors) * len(files))
        completed = 0

        def step():
            nonlocal completed
            completed += 1
            emit(
                "progress",
                message="双向传播并融合标注",
                progress=min(0.99, completed / total),
            )

        with torch.no_grad():
            for anchor in anchors:
                label = torch.from_numpy(mask(anchor).astype(np.int64))
                onehot = torch.stack(
                    [(label == obj).float() for obj in range(objects + 1)]
                )[:, None]
                result = processor.interact(onehot, anchor, step_cb=step)
        for i, value in enumerate(result):
            save(i, value)
        emit("progress", message="传播完成", progress=1.0)
        return list(range(len(files)))
    raise ValueError("未知掩码操作")


def main():
    request = Path(sys.argv[1])
    data = json.loads(request.read_text())
    stream = sys.stdout
    if data.get("device", "").startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = data["device"].split(":", 1)[1]
    os.environ.setdefault("CUDA_PATH", sys.prefix)

    def emit(kind, **payload):
        stream.write(
            json.dumps({"type": kind, "payload": payload}, ensure_ascii=False) + "\n"
        )
        stream.flush()

    try:
        if data["operation"] == "prepare":
            from .config import Config
            from .contracts import MediaInfo
            from .masks import MaskStore

            store = MaskStore(MediaInfo(**data["media"]), Config(data["config"]))
            store.prepare(
                lambda current, total, message: emit(
                    "progress", progress=current / max(1, total), message=message
                )
            )
            emit("completed", count=store.count, root=str(store.root))
            return
        import fcntl

        with Path(data["lock"]).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("视频处理正在使用推理资源，请稍后编辑智能掩码")
            with (request.parent / "model.log").open(
                "a", buffering=1
            ) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                indices = execute(data, emit)
        emit("completed", output=data["output"], indices=indices)
    except Exception as exc:
        with (request.parent / "model.log").open("a") as log:
            traceback.print_exc(file=log)
        emit("failed", error=str(exc), log=str(request.parent / "model.log"))
        sys.exit(1)


if __name__ == "__main__":
    main()
