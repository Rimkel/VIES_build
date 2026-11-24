import numpy as np
# set gpu
from vies.methods.deflickering.aiod.src.models.stage_1.raft_wrapper import RAFTWrapper

from tqdm import tqdm

def preprocess(args):
    files = sorted(args.vid_path.glob('*.*g'))
    vid_name = args.vid_path.name
    vid_root = args.vid_path.parent
    out_flow_dir = vid_root / f'{vid_name}_flow'
    out_flow_dir.mkdir(exist_ok=True)
    raft_wrapper = RAFTWrapper(
        model_path=args.flow_path, max_long_edge=args.max_long_edge)
    for i, file1 in enumerate(tqdm(files,desc='computing flow')):
        if i < len(files) - 1:
            file2 = files[i + 1]
            fn1 = file1.name
            fn2 = file2.name
            out_flow12_fn = out_flow_dir / f'{fn1}_{fn2}.npy'
            out_flow21_fn = out_flow_dir / f'{fn2}_{fn1}.npy'

            overwrite=False
            if not out_flow12_fn.exists() and not out_flow21_fn.exists() or overwrite:
                im1, im2 = raft_wrapper.load_images(str(file1), str(file2))
                flow12 = raft_wrapper.compute_flow(im1, im2)
                flow21 = raft_wrapper.compute_flow(im2, im1)
                np.save(out_flow12_fn, flow12)
                np.save(out_flow21_fn, flow21)


