import numpy as np
from skimage.metrics import structural_similarity

def measure(x,y):
    if x.shape!=y.shape or x.dtype!=np.uint8 or y.dtype!=np.uint8: raise ValueError('Expected matching uint8 images')
    mse=float(np.mean((x.astype(float)-y.astype(float))**2))
    return {'MSE':mse,'PSNR':float(10*np.log10(255**2/mse)) if mse else float('inf'),'SSIM':float(structural_similarity(x,y,data_range=255))}
