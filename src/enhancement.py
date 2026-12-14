import cv2
import numpy as np

def histogram_equalization(x):
    return cv2.equalizeHist(x)

def clahe(x, clip=2, tile=8):
    """Clip limit and number of tiles along each axis."""
    return cv2.createCLAHE(clipLimit=clip,tileGridSize=(tile,tile)).apply(x)

def gamma_correction(x, gamma=.8):
    """Gamma below one brightens; above one darkens."""
    return np.rint(255*(x.astype(float)/255)**gamma).astype(np.uint8)

def unsharp_masking(x, sigma=1.5, amount=1):
    """Gaussian standard deviation and detail gain."""
    f=x.astype(np.float32)
    return np.rint(np.clip(f+amount*(f-cv2.GaussianBlur(f,(0,0),sigma)),0,255)).astype(np.uint8)

def wiener_filtering(x, size=3, noise=50):
    """Local adaptive Wiener denoising; noise is variance in intensity units."""
    f=x.astype(np.float32)
    mean=cv2.blur(f,(size,size)); var=np.maximum(cv2.blur(f*f,(size,size))-mean*mean,0)
    gain=np.maximum(var-noise,0)/np.maximum(var,1e-8)
    return np.rint(np.clip(mean+gain*(f-mean),0,255)).astype(np.uint8)
