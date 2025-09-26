import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


# -----------------------------
# Color Conversions
# -----------------------------
def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """Convert RGB to Grayscale manually."""
    if len(img.shape) == 3:  # RGB
        gray = np.dot(img[..., :3], [0.299, 0.587, 0.114])
        return gray.astype(np.uint8)
    return img


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert Grayscale to RGB."""
    if len(img.shape) == 2:  # Gray
        return np.stack((img,)*3, axis=-1)
    return img


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """Convert RGB to HSV manually."""
    img = img.astype("float") / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]

    cmax = np.max(img, axis=2)
    cmin = np.min(img, axis=2)
    diff = cmax - cmin

    h = np.zeros_like(cmax)

    # Hue calculation
    mask = diff != 0
    r_mask = (cmax == r) & mask
    g_mask = (cmax == g) & mask
    b_mask = (cmax == b) & mask

    h[r_mask] = (60 * ((g[r_mask] - b[r_mask]) / diff[r_mask]) + 360) % 360
    h[g_mask] = (60 * ((b[g_mask] - r[g_mask]) / diff[g_mask]) + 120) % 360
    h[b_mask] = (60 * ((r[b_mask] - g[b_mask]) / diff[b_mask]) + 240) % 360

    # Saturation
    s = np.zeros_like(cmax)
    s[cmax != 0] = (diff[cmax != 0] / cmax[cmax != 0]) * 100

    # Value
    v = cmax * 100

    hsv = np.stack([h, s, v], axis=-1)
    return hsv.astype(np.float32)


# -----------------------------
# Contrast & Brightness
# -----------------------------
def adjust_contrast_brightness(img: np.ndarray, alpha: float = 1.0, beta: int = 0) -> np.ndarray:
    """
    Adjust contrast and brightness.
    new_img = alpha * img + beta
    """
    new_img = np.clip(alpha * img + beta, 0, 255)
    return new_img.astype(np.uint8)


# -----------------------------
# Histogram
# -----------------------------
def plot_histogram(img: np.ndarray, title="Histogram"):
    """Show histogram of an image."""
    if len(img.shape) == 3:
        colors = ("r", "g", "b")
        for i, col in enumerate(colors):
            plt.hist(img[..., i].ravel(), 256, [0, 256], color=col, alpha=0.5)
    else:
        plt.hist(img.ravel(), 256, [0, 256], color="black")

    plt.title(title)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()


# -----------------------------
# Gaussian Filter
# -----------------------------
def apply_gaussian_filter(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian blur with adjustable sigma."""
    return gaussian_filter(img, sigma=sigma)


# -----------------------------
# Bilateral Filter (Manual)
# -----------------------------
def apply_bilateral_filter(img: np.ndarray, diameter=5, sigma_color=75, sigma_space=75) -> np.ndarray:
    """
    Apply a simple bilateral filter (slower than OpenCV).
    """
    if len(img.shape) == 3:
        img = rgb_to_gray(img)  

    padded_img = np.pad(img, diameter // 2, mode="reflect")
    filtered_img = np.zeros_like(img, dtype=np.float32)

    half_d = diameter // 2
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded_img[i:i+diameter, j:j+diameter]

            # Gaussian in space
            x, y = np.meshgrid(np.arange(diameter) - half_d, np.arange(diameter) - half_d)
            spatial = np.exp(-(x**2 + y**2) / (2 * sigma_space**2))

            # Gaussian in intensity
            intensity = np.exp(-((region - img[i, j])**2) / (2 * sigma_color**2))

            weights = spatial * intensity
            weights /= np.sum(weights)

            filtered_img[i, j] = np.sum(region * weights)

    return np.clip(filtered_img, 0, 255).astype(np.uint8)
