"""Render the optimized atlas. Training diagnostics and comparison movies omitted."""
from pathlib import Path
import numpy as np
import torch
import cv2

def evaluate_model_single(model_F_atlas,resx,resy,number_of_frames,model_F_mapping1,video_frames,
                          results_folder,iteration,mask_frames,optimizer_all,writer,vid_name,
                          derivative_amount,uv_mapping_scale,optical_flows,optical_flows_mask,
                          device,save_checkpoint=False,show_atlas_alpha=False):
    output=Path(results_folder)/'output';output.mkdir(parents=True,exist_ok=True)
    larger=max(resx,resy)
    ys,xs=torch.where(torch.ones(resy,resx)>0)
    with torch.no_grad():
        for frame in range(number_of_frames):
            image=np.zeros((resy,resx,3),np.float32)
            for start in range(0,len(ys),100000):
                y=ys[start:start+100000];x=xs[start:start+100000]
                yn=y[:,None]/(larger/2)-1;xn=x[:,None]/(larger/2)-1
                coords=torch.cat([xn,yn,(frame/(number_of_frames/2.)-1)*torch.ones_like(yn)],1).to(device)
                uv=model_F_mapping1(coords)
                rgb=(model_F_atlas(uv*.5+.5)+1)*.5
                image[y.numpy(),x.numpy()]=rgb.cpu().numpy()
            cv2.imwrite(str(output/f'{frame:08d}.png'),np.clip(image[...,::-1]*255,0,255).astype(np.uint8))
