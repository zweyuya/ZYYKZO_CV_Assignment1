import os
import cv2
import glob
import numpy as np
from src import image_filters, panorama, transforms, calibration, ar

# ==========================
# Helpers
# ==========================
def ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def nothing(x):  # trackbar callback
    pass

# ==========================
# Webcam: Colour modes + Contrast/Brightness sliders (live only)
# ==========================
def webcam_color_and_adjust():
    """Live webcam with colour mode switching and contrast/brightness sliders."""
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Webcam Colour & Adjust")

    cv2.createTrackbar("Contrast", "Webcam Colour & Adjust", 10, 30, nothing)   # 0.1–3.0
    cv2.createTrackbar("Brightness", "Webcam Colour & Adjust", 50, 100, nothing)  # -50..+50 (offset)

    print("Press 'g' (Gray), 'h' (HSV), 'b' (BGR). Press 'q' to quit.")
    mode = 'bgr'

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        alpha_val = cv2.getTrackbarPos("Contrast", "Webcam Colour & Adjust") / 10.0
        beta_val  = cv2.getTrackbarPos("Brightness", "Webcam Colour & Adjust") - 50
        adjusted = image_filters.adjust_contrast_brightness(frame, alpha_val, beta_val)

        if mode == 'gray':
            display = cv2.cvtColor(adjusted, cv2.COLOR_BGR2GRAY)
        elif mode == 'hsv':
            display = cv2.cvtColor(adjusted, cv2.COLOR_BGR2HSV)
        else:
            display = adjusted

        cv2.imshow("Webcam Colour & Adjust", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('g'):
            mode = 'gray'
        elif key == ord('h'):
            mode = 'hsv'
        elif key == ord('b'):
            mode = 'bgr'
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ==========================
# Webcam Filters (teacher-required: live only)
# ==========================
def webcam_gaussian(sigma=3):
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit webcam")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        blurred = cv2.GaussianBlur(frame, (0, 0), sigma)
        cv2.imshow("Gaussian Blur", blurred)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

def webcam_bilateral(d=9, sigma_color=75, sigma_space=75):
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit webcam")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        filtered = cv2.bilateralFilter(frame, d, sigma_color, sigma_space)
        cv2.imshow("Bilateral Filter", filtered)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

def webcam_canny(th1=100, th2=200):
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit webcam")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, th1, th2)
        cv2.imshow("Canny Edge Detection", edges)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

def webcam_hough(th1=100, th2=200):
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit webcam")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, th1, th2)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=50, maxLineGap=10)
        vis = frame.copy()
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imshow("Hough Line Detection", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

# ==========================
# Panorama (two images; your panorama.py handles the stitching)
# ==========================
def run_panorama_prompt():
    p1 = "CV Lab Works/CV Assignment 1/data/img1.jpg"
    p2 = "CV Lab Works/CV Assignment 1/data/img2.jpg"
    img1 = cv2.imread(p1)
    img2 = cv2.imread(p2)
    if img1 is None or img2 is None:
        print("Could not load one of the images.")
        return
    pano = panorama.stitch_images(img1, img2)
    if pano is None:
        print("Panorama creation failed.")
        return
    cv2.imshow("Panorama", pano)
    cv2.waitKey(0)
    cv2.destroyAllWindows()  

# ==========================
# Image transforms (translation / rotation / scale)
# ==========================
def run_transforms_prompt():
    p = input("Enter image path (e.g., data/test.jpg): ").strip()
    if not os.path.exists(p):
        print("Image path does not exist.")
        return
    img = cv2.imread(p)

    try:
        tx = int(input("Translate tx (pixels, e.g., 100): "))
        ty = int(input("Translate ty (pixels, e.g., 50): "))
        angle = float(input("Rotate angle (degrees, e.g., 45): "))
        sfx = float(input("Scale fx (e.g., 0.8): "))
        sfy = float(input("Scale fy (e.g., 0.8): "))
    except Exception:
        print("Invalid numeric input.")
        return

    t = transforms.translate(img, tx, ty)
    r = transforms.rotate(img, angle)
    s = transforms.scale(img, sfx, sfy)

    cv2.imshow("Original", img)
    cv2.imshow("Translated", t)
    cv2.imshow("Rotated", r)
    cv2.imshow("Scaled", s)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ==========================
# Camera Calibration (chessboard folder)
# ==========================
def run_calibration_prompt():
    folder = input("Path to chessboard images folder (e.g., CV Lab Works/CV Assignment 1/data/calibration/*.jpg): ").strip()
    if "*" not in folder:
        # Allow passing directory only
        if os.path.isdir(folder):
            folder = os.path.join(folder, "*.jpg")
    files = glob.glob(folder)
    if not files:
        print("No images found. Provide a glob pattern like data/calibration/*.jpg")
        return

    try:
        cols = int(input("Chessboard columns (inner corners), default 9: ") or 9)
        rows = int(input("Chessboard rows (inner corners), default 6: ") or 6)
        square = float(input("Square size in real units (e.g., 0.024): ") or 1.0)
    except Exception:
        print("Invalid inputs.")
        return

    ret, K, dist, rvecs, tvecs = calibration.calibrate_camera(
        chessboard_size=(cols, rows),
        square_size=square,
        img_folder=folder
    )
    ensure_dir("data/")
    np.savez("data/cam_params.npz", K=K, dist=dist)
    print("Calibration done.")
    print("Camera matrix K:\n", K)
    print("Distortion coefficients:\n", dist)
    print("Saved to data/cam_params.npz")

# ==========================
# Augmented Reality with TREX on ArUco marker (webcam)
# ==========================
def run_ar_aruco():
    # Load camera intrinsics
    K = None; dist = None
    if os.path.exists("data/cam_params.npz"):
        z = np.load("data/cam_params.npz")
        K, dist = z["K"], z["dist"]
        print("Loaded intrinsics from data/cam_params.npz")
    else:
        # Fallback (not ideal; please calibrate!)
        print("Warning: cam_params.npz not found. Using fallback intrinsics.")
        K = np.array([[800, 0, 320],
                      [0, 800, 240],
                      [0,   0,   1]], dtype=np.float32)
        dist = np.zeros((5, 1), dtype=np.float32)

    # Check aruco availability
    if not hasattr(cv2, "aruco"):
        print("cv2.aruco not available. Install opencv-contrib-python.")
        return

    # Load model
    obj_path = "CV Lab Works/CV Assignment 1/data/trex_model.obj"
    if not os.path.exists(obj_path):
        print(f"OBJ not found at {obj_path}")
        return
    vertices, faces = ar.load_obj(obj_path)

    # Marker + webcam
    cap = cv2.VideoCapture(0)
    dict_name = cv2.aruco.DICT_4X4_50
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_name)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # Physical marker size (meters). Adjust to your printed A4 marker size:
    marker_length_m = float(input("Marker side length in meters (e.g., 0.06): ") or 0.06)

    print("AR running. Show the ArUco marker to the camera. Press 'q' to quit.")
    scale = float(input("TREX scale (e.g., 50): ") or 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        corners, ids, _ = detector.detectMarkers(frame)
        if ids is not None and len(ids) > 0:
            # Estimate pose
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, marker_length_m, K, dist
            )
            for rvec, tvec in zip(rvecs, tvecs):
                # Draw axis for reference (optional)
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, marker_length_m * 0.5)

                # Draw the OBJ
                frame = ar.draw_obj(frame, vertices * scale, faces, rvec, tvec, K)

            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        cv2.imshow("AR — TREX on ArUco", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# ==========================
# Main Menu
# ==========================
def main():
    while True:
        print("\n==== Image Processing Menu ====")
        print("1. Webcam Colour Modes + Contrast/Brightness sliders")
        print("2. Webcam Gaussian Filter")
        print("3. Webcam Bilateral Filter")
        print("4. Webcam Canny Edge Detection")
        print("5. Webcam Hough Line Detection")
        print("6. Create Panorama (two images)")
        print("7. Image Transforms (translate, rotate, scale)")
        print("8. Calibrate Camera (chessboard images)")
        print("9. Augmented Reality (TREX .OBJ on ArUco marker)")
        print("0. Exit")

        choice = input("Select option: ").strip()

        if choice == "1":
            webcam_color_and_adjust()
        elif choice == "2":
            try:
                sigma = float(input("Sigma for Gaussian (e.g., 2.0): ") or 2.0)
            except Exception:
                sigma = 2.0
            webcam_gaussian(sigma)
        elif choice == "3":
            try:
                d  = int(input("Diameter (odd, e.g., 9): ") or 9)
                sc = int(input("sigmaColor (e.g., 75): ") or 75)
                ss = int(input("sigmaSpace (e.g., 75): ") or 75)
            except Exception:
                d, sc, ss = 9, 75, 75
            webcam_bilateral(d, sc, ss)
        elif choice == "4":
            try:
                th1 = int(input("Canny threshold1 (e.g., 100): ") or 100)
                th2 = int(input("Canny threshold2 (e.g., 200): ") or 200)
            except Exception:
                th1, th2 = 100, 200
            webcam_canny(th1, th2)
        elif choice == "5":
            webcam_hough()
        elif choice == "6":
            run_panorama_prompt()
        elif choice == "7":
            run_transforms_prompt()
        elif choice == "8":
            run_calibration_prompt()
        elif choice == "9":
            run_ar_aruco()
        elif choice == "0":
            print("Exiting...")
            break
        else:
            print("Invalid choice, try again!")

if __name__ == "__main__":
    main()
