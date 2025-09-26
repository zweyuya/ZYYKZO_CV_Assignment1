import cv2
import numpy as np

def load_obj(filename):
    """Load OBJ file vertices and faces."""
    vertices = []
    faces = []

    with open(filename, "r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                vertices.append([float(x) for x in parts[1:4]])
            elif line.startswith("f "):
                parts = line.strip().split()
                face = [int(x.split("/")[0]) - 1 for x in parts[1:]]
                faces.append(face)

    return np.array(vertices), faces


def project_points(vertices, rvec, tvec, K):
    """Project 3D points into 2D image plane."""
    dist = np.zeros((4,1))  # assume no distortion
    pts, _ = cv2.projectPoints(vertices, rvec, tvec, K, dist)
    return np.int32(pts).reshape(-1, 2)


def draw_obj(img, vertices, faces, rvec, tvec, K):
    """Draw OBJ model on image."""
    pts = project_points(vertices, rvec, tvec, K)

    for face in faces:
        face_pts = pts[face]
        cv2.polylines(img, [face_pts], isClosed=True, color=(0,255,0), thickness=2)

    return img
