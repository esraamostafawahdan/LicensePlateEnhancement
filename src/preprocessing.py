import cv2

def grayscale(image):
    """BT.601 luminance approximation: 0.299 R + 0.587 G + 0.114 B."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
