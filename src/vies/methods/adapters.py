"""Small inference-only adapters. All inputs, parameters and weights are explicit.

Adapters never read application state or import Qt. Each runs in an isolated job
process, allowing CUDA memory to be reclaimed fully between tasks.
"""

from dataclasses import replace
from functools import lru_cache
from fractions import Fraction
import importlib
import numpy as np
from .common import image_paths, write_rgb, load_weights


def _rgb(file):
    import cv2

    im = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"无法读取图片：{file}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _tensor(images, device):
    import torch

    return (
        torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2).copy())
        .float()
        .to(device)
        / 255
    )


def _save(tensor, path):
    write_rgb(path, tensor.detach().clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255)


def inpaint(seq, out, paths, params, ctx, mask_path=None, method_id=None):
    import torch, cv2

    files = image_paths(seq.path)
    masks = image_paths(mask_path)
    if len(masks) != len(files):
        raise ValueError(f"掩码数量 {len(masks)} 与输入帧数 {len(files)} 不一致")
    modules = {
        "dstt": "dstt.model.DSTT",
        "fuseformer": "fuseformer.model.fuseformer",
        "e2fgvi": "e2fgvi.model.e2fgvi_hq",
    }
    module = importlib.import_module("vies.methods.inpainting." + modules[method_id])
    net = module.InpaintGenerator().to(ctx.device).eval()
    state = load_weights(paths["model_path"])
    net.load_state_dict(state["netG"] if method_id == "dstt" else state)
    width, height = (seq.width, seq.height) if method_id == "e2fgvi" else (432, 240)

    @lru_cache(maxsize=64)
    def read(index):
        frame = cv2.resize(_rgb(files[index]), (width, height))
        mask = cv2.imread(str(masks[index]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (seq.height, seq.width):
            raise ValueError(f"掩码尺寸不匹配：{masks[index].name}")
        mask = (mask > 0).astype(np.uint8)
        if params["mask_dilation"]:
            mask = cv2.dilate(
                mask,
                cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                iterations=params["mask_dilation"],
            )
        work_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return frame, work_mask, mask

    stride = params["neighbor_stride"]
    completed = set()
    # Keep only one temporal window on the GPU; intermediate blends live on disk.
    with torch.no_grad():
        for center in range(0, len(files), stride):
            neighbors = list(
                range(max(0, center - stride), min(len(files), center + stride + 1))
            )
            refs = [
                i
                for i in range(0, len(files), params["ref_step"])
                if i not in neighbors
            ]
            refs = sorted(
                sorted(refs, key=lambda i: abs(i - center))[: params["max_refs"]]
            )
            selected = [read(i) for i in neighbors + refs]
            imgs = _tensor([x[0] for x in selected], ctx.device).unsqueeze(0) * 2 - 1
            mask = (
                torch.from_numpy(np.stack([x[1] for x in selected]))
                .float()
                .to(ctx.device)[None, :, None]
            )
            masked = imgs * (1 - mask)
            if method_id == "e2fgvi":
                ph = (-height) % 60
                pw = (-width) % 108
                # Reflection by concatenation supports padding larger than tiny inputs.
                while masked.shape[-2] < height + ph:
                    masked = torch.cat([masked, masked.flip(-2)], -2)
                while masked.shape[-1] < width + pw:
                    masked = torch.cat([masked, masked.flip(-1)], -1)
                pred, _ = net(masked[..., : height + ph, : width + pw], len(neighbors))
                pred = pred[..., :height, :width]
            else:
                pred = net(masked)
            predictions = ((pred + 1) / 2).clamp(0, 1).cpu().permute(
                0, 2, 3, 1
            ).numpy() * 255
            for j, index in enumerate(neighbors):
                _, _, mask_np = read(index)
                # Composite at source resolution so pixels outside the dilated
                # repair region never pass through the network's resize step.
                original = _rgb(files[index])
                prediction = cv2.resize(predictions[j], (seq.width, seq.height))
                original_mask = mask_np[..., None]
                blend = prediction * original_mask + original * (1 - original_mask)
                dest = out / f"{index:08d}.png"
                if index in completed:
                    blend = 0.5 * blend + 0.5 * _rgb(dest)
                write_rgb(dest, blend)
                completed.add(index)
            ctx.progress(min(center + stride, len(files)), len(files), "修复画面")
    return replace(seq, path=out)


def denoise(seq, out, paths, params, ctx, **_):
    import torch
    from .denoising.fastdvdnet.core.models import FastDVDnet
    from .denoising.fastdvdnet.core.fastdvdnet import denoise_seq_fastdvdnet

    net = FastDVDnet(num_input_frames=5).to(ctx.device).eval()
    net.load_state_dict(
        {
            k.removeprefix("module."): v
            for k, v in load_weights(paths["model_path"]).items()
        }
    )
    files = image_paths(seq.path)
    chunk = params["chunk_size"]
    noise = torch.tensor([params["noise_sigma"] / 255], device=ctx.device)
    with torch.no_grad():
        for start in range(0, len(files), chunk):
            stop = min(len(files), start + chunk)
            left = max(0, start - 2)
            right = min(len(files), stop + 2)
            images = [_rgb(f) for f in files[left:right]]
            while len(images) < 5:
                images.append(images[-1])
            result = denoise_seq_fastdvdnet(_tensor(images, ctx.device), noise, 5, net)
            for i in range(start, stop):
                _save(result[i - left], out / f"{i:08d}.png")
            ctx.progress(stop, len(files), "视频去噪")
    return replace(seq, path=out)


def rife(seq, out, paths, params, ctx, **_):
    import torch
    import torch.nn.functional as F
    from .interpolation.rife.model.IFNet_HDv3 import IFNet

    net = IFNet().to(ctx.device).eval()
    net.load_state_dict(
        {
            k.removeprefix("module."): v
            for k, v in load_weights(paths["model_path"]).items()
        }
    )
    files = image_paths(seq.path)
    rate = params["rate"]
    scale = 0.5 if params["uhd"] else 1.0
    pad = int(32 / scale)
    ph = (-seq.height) % pad
    pw = (-seq.width) % pad

    def read(file):
        return F.pad(_tensor([_rgb(file)], ctx.device), (0, pw, 0, ph))

    def between(a, b, n):
        mid = net(torch.cat([a, b], 1), [4 / scale, 2 / scale, 1 / scale])[2][2]
        return (
            between(a, mid, n // 2) + [mid] + between(mid, b, n // 2)
            if n > 1
            else [mid]
        )

    with torch.no_grad():
        a = read(files[0])
        index = 0
        for i in range(1, len(files)):
            b = read(files[i])
            for frame in [a, *between(a, b, rate // 2)]:
                _save(frame[0, :, : seq.height, : seq.width], out / f"{index:08d}.png")
                index += 1
            a = b
            ctx.progress(i, len(files) - 1, "生成中间帧")
        _save(a[0, :, : seq.height, : seq.width], out / f"{index:08d}.png")
    return replace(
        seq,
        path=out,
        fps=str(Fraction(seq.fps) * rate),
        count=(seq.count - 1) * rate + 1,
    )


def super_resolution(seq, out, paths, params, ctx, **_):
    import torch
    import torch.nn.functional as F
    from .super_resolution.realviformer.archs.realviformer_arch import RealViformer

    net = (
        RealViformer(
            num_feat=48,
            num_blocks=[2, 3, 4, 1],
            spynet_path=None,
            heads=[1, 2, 4],
            ffn_expansion_factor=2.66,
            merge_head=2,
            bias=False,
            LayerNorm_type="BiasFree",
            ch_compress=True,
            squeeze_factor=[4, 4, 4],
            masked=True,
        )
        .to(ctx.device)
        .eval()
    )
    state = load_weights(paths["model_path"])["params"]
    # Serialized attention cache from training is regenerated for each input size.
    state.pop("attn_merge.attn.masktemp", None)
    net.load_state_dict(state, strict=True)
    files = image_paths(seq.path)
    chunk = params["chunk_size"]
    ph = (-seq.height) % 4
    pw = (-seq.width) % 4
    with torch.no_grad():
        for start in range(0, len(files), chunk):
            images = _tensor(
                [_rgb(f) for f in files[start : start + chunk]], ctx.device
            )
            if ph or pw:
                images = F.pad(images, (pw, 0, ph, 0), mode="reflect")
            result = net(images.unsqueeze(0))[0, ..., ph * 4 :, pw * 4 :]
            for j, frame in enumerate(result):
                _save(frame, out / f"{start+j:08d}.png")
            ctx.progress(start + len(result), len(files), "四倍超分辨率")
    return replace(seq, path=out, width=seq.width * 4, height=seq.height * 4)


def remaster(seq, out, paths, params, ctx, **_):
    import torch, cv2
    from .restoration.remaster.model.remasternet import NetworkR
    from .restoration.remaster.utils import convertRGB2LABTensor, convertLAB2RGB

    net = NetworkR().to(ctx.device).eval()
    net.load_state_dict(load_weights(paths["model_path"])["modelR"])
    scale = params["min_size"] / min(seq.width, seq.height)
    size = (
        max(16, round(seq.width * scale / 16) * 16),
        max(16, round(seq.height * scale / 16) * 16),
    )
    files = image_paths(seq.path)
    with torch.no_grad():
        for start in range(0, len(files), 5):
            samples = [
                convertRGB2LABTensor(cv2.resize(_rgb(f), size))
                for f in files[start : start + 5]
            ]
            inp = torch.stack([s[0] for s in samples], dim=1)[None].to(ctx.device)
            result = net(inp)[0].cpu()
            for j, (_, ab) in enumerate(samples):
                lab = torch.cat([result[:, j], ab], 0).permute(1, 2, 0).numpy()
                rgb = convertLAB2RGB(lab) * 255
                write_rgb(
                    out / f"{start+j:08d}.png", cv2.resize(rgb, (seq.width, seq.height))
                )
            ctx.progress(start + len(samples), len(files), "修复细节")
    return replace(seq, path=out)


def colorize(seq, out, paths, params, ctx, **_):
    import torch, cv2
    from types import SimpleNamespace
    from .colorization.vcgan.networks import network, pwcnet

    opt = SimpleNamespace(
        in_channels=1,
        start_channels=32,
        out_channels=3,
        pad="reflect",
        activ_g="lrelu",
        activ_d="lrelu",
        norm="in",
        init_type="normal",
        init_gain=0.02,
    )
    net = network.SecondStageNet(opt).to(ctx.device).eval()
    net.load_state_dict(load_weights(paths["model_path"]))
    flow = pwcnet.PWCNet().to(ctx.device).eval()
    flow.load_state_dict(load_weights(paths["flow_path"]))
    files = image_paths(seq.path)
    last_img = last_out = None
    with torch.no_grad():
        for i, file in enumerate(files):
            gray = cv2.resize(cv2.imread(str(file), cv2.IMREAD_GRAYSCALE), (832, 448))
            inp = (
                torch.from_numpy(np.repeat(gray[None, None], 3, axis=1).copy())
                .float()
                .to(ctx.device)
            )
            inp = (inp - 128) / 128
            if i:
                motion = pwcnet.PWCEstimate(flow, inp, last_img)
                previous = pwcnet.PWCNetBackward((last_out + 1) / 2, motion) * 2 - 1
            else:
                previous = inp
            result = net(inp, previous)
            last_img = inp
            last_out = result
            # The published generator emits RGB values.
            rgb = (result[0].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
            write_rgb(out / f"{i:08d}.png", cv2.resize(rgb, (seq.width, seq.height)))
            ctx.progress(i + 1, len(files), "自动上色")
    return replace(seq, path=out)


def stabilize(seq, out, paths, params, ctx, **_):
    import torch
    from .stabilization.globalflow.GlobalFlowNets.GlobalPWCNets import getGlobalPWCModel
    from .stabilization.globalflow.Stabilizers.ComposedStabilizer import (
        ComposedStabilizer,
    )

    net = (
        getGlobalPWCModel(
            {
                "warp": False,
                "cfs": {"6": 0, "5": 1, "4": 2, "3": 3, "2": 4},
                "compression": "DCT",
            },
            str(paths["model_path"]),
        )
        .to(ctx.device)
        .eval()
    )
    files = image_paths(seq.path)
    frames = np.stack([_rgb(f) for f in files])
    with torch.no_grad():
        runner = ComposedStabilizer(
            frames,
            net,
            stabilizers=["GNetAffine", "MSPhotometric"],
            crop=params["crop"],
        )
        for i in range(len(files)):
            write_rgb(out / f"{i:08d}.png", runner.getStabilizedFrame(i))
            ctx.progress(i + 1, len(files), "平滑相机运动")
    return replace(seq, path=out)


def hdr(seq, out, paths, params, ctx, **_):
    import torch, cv2
    from .hdr.hdrtvdm.method.network import TriSegNet

    key = {"快速版": "model_path", "细节版": "detail_path", "艺术版": "art_path"}[
        params["variant"]
    ]
    net = TriSegNet().to(ctx.device).eval()
    net.load_state_dict(load_weights(paths[key]))
    files = image_paths(seq.path)
    with torch.no_grad():
        for i, file in enumerate(files):
            result = net(_tensor([_rgb(file)], ctx.device))[0]
            rgb = (
                (result.clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 65535)
                .round()
                .astype(np.uint16)
            )
            if not cv2.imwrite(str(out / f"{i:08d}.png"), rgb[..., ::-1]):
                raise OSError("16 位图像写入失败")
            ctx.progress(i + 1, len(files), "映射动态范围")
    return replace(seq, path=out, bit_depth=16)


def deblur(seq, out, paths, params, ctx, **kwargs):
    from .deblurring.fgst.inference import run

    return run(seq, out, paths, params, ctx)


def ldmvfi(seq, out, paths, params, ctx, **kwargs):
    from .interpolation.ldmvfi.inference import run

    return run(seq, out, paths, params, ctx)


def deflicker(seq, out, paths, params, ctx, **kwargs):
    from .deflickering.aiod.inference import run

    return run(seq, out, paths, params, ctx)
