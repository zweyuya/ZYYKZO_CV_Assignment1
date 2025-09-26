import cv2
import numpy as np

def detect_and_match(img1, img2):
    """Detect keypoints and match between two images."""
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(3000)
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(d1, d2), key=lambda x: x.distance)
    return k1, k2, matches[:200]  # best matches


def compute_homography(k1, k2, matches):
    """Compute homography matrix using matched keypoints."""
    src_pts = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return H


def stitch_images(img1, img2):
    """Stitch two images into a panorama."""
    k1, k2, matches = detect_and_match(img1, img2)
    H = compute_homography(k1, k2, matches)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # Warp img1 into img2 space
    warped_img1 = cv2.warpPerspective(img1, H, (w1 + w2, max(h1, h2)))
    warped_img1[0:h2, 0:w2] = img2

    return warped_img1
