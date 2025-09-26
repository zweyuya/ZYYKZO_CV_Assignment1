import numpy as np
import cv2
import matplotlib.pyplot as plt


# -----------------------------
# Step 1: Canny Edge Detection
# -----------------------------
def gaussian_kernel(size=5, sigma=1):
    """Generate a Gaussian kernel."""
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def convolve(img, kernel):
    """Apply convolution between an image and a kernel."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    out = np.zeros_like(img, dtype=np.float32)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i+kh, j:j+kw]
            out[i, j] = np.sum(region * kernel)

    return out


def sobel_filters(img):
    """Apply Sobel filters to get gradient magnitude and direction."""
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    Ky = np.array([[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]], dtype=np.float32)

    Ix = convolve(img, Kx)
    Iy = convolve(img, Ky)

    G = np.hypot(Ix, Iy)
    G = G / G.max() * 255
    theta = np.arctan2(Iy, Ix)

    return (G, theta)


def non_max_suppression(G, theta):
    """Thin edges by suppressing non-maximum values."""
    M, N = G.shape
    Z = np.zeros((M, N), dtype=np.float32)
    angle = theta * 180. / np.pi
    angle[angle < 0] += 180

    for i in range(1, M-1):
        for j in range(1, N-1):
            q, r = 255, 255

            # Angle 0
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q, r = G[i, j+1], G[i, j-1]
            # Angle 45
            elif 22.5 <= angle[i, j] < 67.5:
                q, r = G[i+1, j-1], G[i-1, j+1]
            # Angle 90
            elif 67.5 <= angle[i, j] < 112.5:
                q, r = G[i+1, j], G[i-1, j]
            # Angle 135
            elif 112.5 <= angle[i, j] < 157.5:
                q, r = G[i-1, j-1], G[i+1, j+1]

            if (G[i, j] >= q) and (G[i, j] >= r):
                Z[i, j] = G[i, j]
            else:
                Z[i, j] = 0

    return Z


def threshold(img, low, high):
    """Double threshold and edge tracking."""
    res = np.zeros_like(img, dtype=np.uint8)

    strong = 255
    weak = 50

    strong_i, strong_j = np.where(img >= high)
    weak_i, weak_j = np.where((img >= low) & (img < high))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    # Hysteresis
    M, N = img.shape
    for i in range(1, M-1):
        for j in range(1, N-1):
            if res[i, j] == weak:
                if ((res[i+1, j-1] == strong) or (res[i+1, j] == strong) or (res[i+1, j+1] == strong)
                    or (res[i, j-1] == strong) or (res[i, j+1] == strong)
                    or (res[i-1, j-1] == strong) or (res[i-1, j] == strong) or (res[i-1, j+1] == strong)):
                    res[i, j] = strong
                else:
                    res[i, j] = 0

    return res


def canny_edge_detection(img, low=50, high=150):
    """Complete Canny pipeline (manual)."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Gaussian blur
    kernel = gaussian_kernel(5, 1.4)
    smoothed = convolve(img, kernel)

    # 2. Sobel filters
    G, theta = sobel_filters(smoothed)

    # 3. Non-maximum suppression
    nms = non_max_suppression(G, theta)

    # 4. Double threshold + hysteresis
    res = threshold(nms, low, high)

    return res


# -----------------------------
# Step 2: Hough Line Transform
# -----------------------------
def hough_transform(edge_img, theta_res=1, rho_res=1, threshold=100):
    """Manual Hough Transform for line detection."""
    h, w = edge_img.shape
    diag_len = int(np.sqrt(h**2 + w**2))  # max possible rho
    rhos = np.arange(-diag_len, diag_len, rho_res)
    thetas = np.deg2rad(np.arange(0, 180, theta_res))

    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.uint64)
    y_idxs, x_idxs = np.nonzero(edge_img)  # edge points

    for i in range(len(x_idxs)):
        x, y = x_idxs[i], y_idxs[i]
        for t_idx, theta in enumerate(thetas):
            rho = int(x * np.cos(theta) + y * np.sin(theta))
            rho_idx = np.argmin(np.abs(rhos - rho))
            accumulator[rho_idx, t_idx] += 1

    # Extract lines above threshold
    lines = []
    for r_idx in range(len(rhos)):
        for t_idx in range(len(thetas)):
            if accumulator[r_idx, t_idx] > threshold:
                rho = rhos[r_idx]
                theta = thetas[t_idx]
                lines.append((rho, theta))

    return lines, accumulator, rhos, thetas


def draw_hough_lines(img, lines):
    """Draw lines from Hough Transform results."""
    out = img.copy()
    if len(out.shape) == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    for rho, theta in lines:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))
        cv2.line(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return out
