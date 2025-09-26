import cv2
import numpy as np

def translate(img, tx, ty):
    """Shift the image by tx, ty pixels."""
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))


def rotate(img, angle, scale=1.0):
    """Rotate image around its center."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(img, M, (w, h))


def scale(img, fx, fy):
    """Scale the image by fx, fy."""
    return cv2.resize(img, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)
