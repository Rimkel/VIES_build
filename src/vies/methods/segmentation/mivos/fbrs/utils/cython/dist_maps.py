"""Inference distance maps using NumPy instead of a runtime Cython build.

The trained f-BRS network receives the same squared Euclidean distance to the
nearest positive/negative click. Only one H×W temporary is used per click.
"""
import numpy as np


def get_dist_maps(points, height, width, norm_delimeter):
    points=np.asarray(points,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)%2:raise ValueError('Expected paired positive/negative click coordinates')
    if norm_delimeter<=0:raise ValueError('Distance normalization must be positive')
    result=np.full((2,height,width),1e6,dtype=np.float32)
    rows=np.arange(height,dtype=np.float32)[:,None];cols=np.arange(width,dtype=np.float32)[None,:]
    half=len(points)//2
    for group in range(2):
        for point in points[group*half:(group+1)*half]:
            if np.any(point<0):continue
            # Upstream Cython rounds nonnegative pixel coordinates with C round.
            row,column=np.floor(point+.5).astype(np.int64)
            if row>=height or column>=width:continue
            distances=((rows-row)/norm_delimeter)**2+((cols-column)/norm_delimeter)**2
            np.minimum(result[group],distances,out=result[group])
    return result
