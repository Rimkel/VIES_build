from pathlib import Path
from dataclasses import replace
from fractions import Fraction
from functools import partial
import math, random
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from .ldm.util import instantiate_from_config
from .ldm.models.diffusion.ddim import DDIMSampler
from ...adapters import _tensor, _rgb, write_rgb
from ...common import image_paths, load_weights


def run(seq, out, paths, params, ctx):
    torch.manual_seed(params["seed"])
    np.random.seed(params["seed"])
    random.seed(params["seed"])
    model = instantiate_from_config(
        OmegaConf.load(Path(__file__).with_name("architecture.yaml"))
    )
    model.load_state_dict(load_weights(paths["model_path"])["state_dict"], strict=True)
    model = model.to(ctx.device).eval()
    sample = (
        partial(DDIMSampler(model).sample, S=params["steps"], eta=1.0, verbose=False)
        if params["sampler"] == "DDIM"
        else partial(model.sample_ddpm, return_intermediates=False, verbose=False)
    )

    def midpoint(left, right):
        a = _tensor([left], ctx.device) * 2 - 1
        b = _tensor([right], ctx.device) * 2 - 1
        h, w = a.shape[-2:]
        pad = (0, (-w) % 256, 0, (-h) % 256)
        xc = {
            "prev_frame": F.pad(a, pad, mode="replicate"),
            "next_frame": F.pad(b, pad, mode="replicate"),
        }
        with model.ema_scope():
            c, prev, next_ = model.get_learned_conditioning(xc)
            result = sample(
                conditioning=c,
                batch_size=c.shape[0],
                shape=(model.channels, c.shape[2], c.shape[3]),
            )
            if isinstance(result, tuple):
                result = result[0]
            result = model.decode_first_stage(result, xc, prev, next_)[0, :, :h, :w]
        return (
            ((result.clamp(-1, 1) + 1) * 127.5)
            .round()
            .cpu()
            .permute(1, 2, 0)
            .numpy()
            .astype(np.uint8)
        )

    def subdivide(a, b, depth):
        if not depth:
            return [a]
        middle = midpoint(a, b)
        return subdivide(a, middle, depth - 1) + subdivide(middle, b, depth - 1)

    files = image_paths(seq.path)
    rate = params["rate"]
    index = 0
    with torch.no_grad():
        a = _rgb(files[0])
        for i in range(1, len(files)):
            b = _rgb(files[i])
            for frame in subdivide(a, b, int(math.log2(rate))):
                write_rgb(out / f"{index:08d}.png", frame)
                index += 1
            a = b
            ctx.progress(i, len(files) - 1, "扩散插帧")
        write_rgb(out / f"{index:08d}.png", a)
    return replace(
        seq,
        path=out,
        fps=str(Fraction(seq.fps) * rate),
        count=(seq.count - 1) * rate + 1,
    )
