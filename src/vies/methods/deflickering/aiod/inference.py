"""AIOD's per-video optimization is part of inference, not offline training."""

from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import json, random
import numpy as np
import torch
import cv2
from easydict import EasyDict
from .src.preprocess_optical_flow import preprocess
from .src.stage1_neural_atlas import main as optimize_atlas
from .src.models.network_filter import UNet
from .src.models.network_local import TransformNet
from .src.models.utils import tensor2img, load_image, InputPadder
from ...common import image_paths, load_weights


def run(seq, out, paths, params, ctx):
    if seq.count > params["max_frames"]:
        raise ValueError(
            f'AIOD 当前设置最多 {params["max_frames"]} 帧；输入 {seq.count} 帧。请调整高级参数或先裁剪素材。'
        )
    if min(seq.width, seq.height) // params["downsample"] < 8:
        raise ValueError("AIOD 降采样后的短边至少需要 8 像素")
    torch.manual_seed(2023)
    np.random.seed(2023)
    random.seed(2023)
    work = ctx.job_dir / (out.name + "-work")
    source = work / "frames"
    source.mkdir(parents=True)
    for f in image_paths(seq.path):
        (source / f.name).symlink_to(f.resolve())
    ctx.emit("progress", progress=None, message="AIOD 计算光流")
    preprocess(
        SimpleNamespace(
            vid_path=source, max_long_edge=2000, flow_path=str(paths["flow_path"])
        )
    )
    architecture = json.loads(
        (Path(__file__).parent / "src/config/config_flow_100.json").read_text()
    )
    architecture.update(
        iters_num=params["iterations"],
        samples_batch=params["samples"],
        maximum_number_of_frames=params["max_frames"],
    )
    stage = work / "atlas"
    with torch.enable_grad():
        optimize_atlas(
            architecture,
            SimpleNamespace(
                vid_path=str(source),
                down=params["downsample"],
                results_dir=str(stage),
                progress=ctx.progress,
            ),
        )
    torch.cuda.empty_cache()
    filter_net = (
        UNet(in_channels=6, out_channels=3, init_features=32).to(ctx.device).eval()
    )
    filter_net.load_state_dict(load_weights(paths["model_path"]))
    local_net = (
        TransformNet(
            EasyDict(nf=32, norm="IN", model="TransformNet", blocks=5),
            nc_in=12,
            nc_out=3,
        )
        .to(ctx.device)
        .eval()
    )
    local_net.load_state_dict(load_weights(paths["refinement_path"]))
    styles = image_paths(stage / "output")
    contents = image_paths(source)
    if len(styles) != len(contents):
        raise RuntimeError("AIOD 优化阶段未生成完整序列")
    previous = previous_prediction = None
    with torch.no_grad():
        for i, (content, style) in enumerate(zip(contents, styles)):
            content, size = load_image(str(content), device=ctx.device, resize=False)
            style, _ = load_image(
                str(style), size=size, device=ctx.device, resize=False
            )
            padder = InputPadder(content.shape)
            content, style = padder.pad(content, style)
            prediction = filter_net(torch.cat([content, style], 1))
            if i:
                residual, _ = local_net(
                    torch.cat(
                        [prediction, previous, prediction, previous_prediction], 1
                    ),
                    None,
                )
                result = prediction + residual
            else:
                result = prediction
            previous = result
            previous_prediction = prediction
            # Remove padding in image coordinates before export.
            image = tensor2img(padder.unpad(result))
            image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
            from .src.models.utils import save_img

            save_img(image, str(out / f"{i:08d}.png"))
            ctx.progress(i + 1, len(contents), "AIOD 时序细化")
    return replace(seq, path=out)
