# Computer Vision: Assignment 1

This repository contains Assignment 1 of Computer Vision course which implements various image processing functions such as color conversion, contrast/brightness adjustments, displaying image histogram, Gaussian and Bilerater filters with changeable parameters, canny edge detection, line detection using Hough Transform, panorama creation among two images, camera calibration, and augmented reality showing the 3D version of TREX model. 

## Installation and Set Up Instructions

First of all, download the assignment folder "CV Assignment 1" which contains the essential files for app implementation. The structure of the folder is shown below. 

```bash
data/
    A4_ArUco_Marker.png
    A4_Chessboard_9x6.png
    img1.jpg
    img2.jpg
    trex_model.obj

src/
    _pycache_
    ar.py
    calibration.py
    edge_detection.py
    image_filters.py
    panorama.py
    transforms.py

app.py
README.md
```

### Set up Virtual Environment 

Call a new terminal/powershell in the project folder and prompt the code given below to set up the virtual environment.

```bash
.venv\Scripts\activate
```

### Then run the app by entering the following prompt. 

```bash
python app.py
```

If it does not work, try this way: 

```bash
python3 app.py
```
## App Usage Manual

After running the app, the menu containing ten selections will be given out to the user. The user can choose the desired image processing by clicking on the numbers indicated at the front of each selection. However, the choice (0) will exit the user from the app. 

### 1. Webcam Colour Modes + Contrast/Brightness sliders

In this process, when the user enter (1), the app will direct the user with a live webcam, giving permission to change color modes between RGB ↔ grey ↔ HSV. To see the filter changes press 'g' (for Gray), 'h' (for HSV), and 'b' (for BGR). To quit the webcam, press 'q'.

Moreover, the sliders given at the bottom of the webcam can be adjusted for contrast and brightness as per preference of the user.

### 2. Webcam Gaussian Filter

In this process, the user can change the blurred effect of the Gaussian filter by typing the sigma value for Gaussian such as '2.0'. After typing, the webcam will pop up with the filter in use.  

Press 'q' to quit. 

### 3. Webcam Bilateral Filter

Similarly, the user can also type the desired diameter value (eg. 9), sigma Color and Space values (eg. 75). Then the webcam will be shwon with the filter in use. 

Press 'q' to quit. 

### 4. Webcam Canny Edge Detection 

In canny edge detection, the user will be asked to type the canny threshold1 and threshold2 values (eg. 100, 200) and the webcam will be shown with the filter in use. 

Press 'q' to quit. 

### 5. Webcam Hough Line Detection

In the hough line detection, when the webcam is set up, the filter will detect the hough lines on the scene, appeared on the image. 

Press 'q' to quit. 

### 6. Create Panorama (two images)

In creating the panorama, the user will be shown the panorama effect of the two images. To see it, the user will need to give the path of the images correctly and see the panorama effect afterwards.   

### 7. Image Transforms (translate, rotate, scale)

To see the transformation of the image, the user will have to give the path of the image saved and the image file name. Then, the app will ask the user to give the translate tx and ty pixels (Translation), rotate angle (Rotation), and scale fx and fy values. Then the images will be shown in order for the transformations.

### 8. Calibrate Camera (chessboard images)

In this process, take multiple photos of the chessboard from different angles and it will automatically put them in data/calibration/ folder.  


### 9. Augmented Reality (TREX .OBJ on ArUco marker)

Calibrate first, print the A4_ArUco_Marker.png, then show it to your webcam. And the T-Rex will appear on top.

Press 'q' to quit.

## Conclusion

This is the end of the app manual. By the end of this assignment, multiple coding skills to develop the app using various image processing techniques have been gained. 




