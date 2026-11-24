from dataclasses import replace
import torch
from .network import FGST
from ...adapters import _tensor, _rgb, _save
from ...common import image_paths, load_weights


def run(seq, out, paths, params, ctx):
    net = FGST(dim=32, spynet_pretrained=None, patch_test=False).to(ctx.device).eval()
    key = "model_path" if params["variant"] == "DVD" else "gopro_path"
    state = load_weights(paths[key])
    state = state.get("state_dict", state)
    net.load_state_dict(
        {
            k.removeprefix("generator."): v
            for k, v in state.items()
            if k != "step_counter"
        },
        strict=True,
    )
    files = image_paths(seq.path)
    window = params["window"]
    radius = window // 2
    with torch.no_grad():
        for center in range(len(files)):
            indices = [
                max(0, min(len(files) - 1, i))
                for i in range(center - radius, center + radius + 1)
            ]
            inp = _tensor([_rgb(files[i]) for i in indices], ctx.device)[None]
            result = net(inp)[0, radius]
            _save(result, out / f"{center:08d}.png")
            ctx.progress(center + 1, len(files), "消除运动模糊")
    return replace(seq, path=out)
