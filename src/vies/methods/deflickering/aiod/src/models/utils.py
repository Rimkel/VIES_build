import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

def tensor2img(img_t):

    img = img_t[0].detach().to("cpu").numpy()
    img = np.transpose(img, (1, 2, 0))

    return img

def save_img(img, filename):

    print("Save %s" %filename)

    if img.ndim == 3:
        img = img[:, :, ::-1] ### RGB to BGR
    
    ## clip to [0, 1]
    img = np.clip(img, 0, 1)

    ## quantize to [0, 255]
    img = np.uint8(img * 255.0)

    cv2.imwrite(filename, img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

def load_image(path, size=None, device=None, resize=True):
    img = Image.open(path)
    img = np.array(img) / 255.

    # if img is single channel, expand it
    if len(img.shape) == 2:
        img = np.expand_dims(img, axis=2)
        img = np.concatenate((img, img, img), axis=2)
    else:
        img = img[...,:3]

    if size is not None:
        img = cv2.resize(img, size, cv2.INTER_LINEAR)
    
    orig_h, orig_w = img.shape[:2]
    
    if resize:
        h = orig_h//32*32
        w = orig_w//32*32
        # img = img[:h,:w]
        img = cv2.resize(img, (w, h), cv2.INTER_LINEAR) 
    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device, dtype=torch.float)

    org_size = (orig_w, orig_h) 
    return img, org_size

class InputPadder:
    """ Pads images such that dimensions are divisible by 32 """
    def __init__(self, dims, mode='other'):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht // 32) + 1) * 32 - self.ht) % 32
        pad_wd = (((self.wd // 32) + 1) * 32 - self.wd) % 32
        if mode == 'sintel':
            self._pad = [pad_wd//2, pad_wd - pad_wd//2, pad_ht//2, pad_ht - pad_ht//2]
        elif mode == 'kitti400':
            self._pad = [0, 0, 0, 400 - self.ht]
        else:
            self._pad = [pad_wd//2, pad_wd - pad_wd//2, 0, pad_ht]

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode='replicate') for x in inputs]

    def unpad(self,x):
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht-self._pad[3], self._pad[0], wd-self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3]]
