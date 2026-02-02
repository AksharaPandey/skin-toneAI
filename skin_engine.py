import cv2
import numpy as np

# Load the built-in OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def analyze_skin(image):
    # Convert to grayscale for detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        return None, "No face detected"

    # Get the first face detected (x, y, width, height)
    (x, y, w, h) = faces[0]

    # Pick a sample region from the forehead (top-middle of face box)
    forehead_x = x + int(w/2)
    forehead_y = y + int(h/5)
    
    # Extract 20x20 pixel skin region
    skin_region = image[forehead_y-10:forehead_y+10, forehead_x-10:forehead_x+10]
    
    if skin_region.size == 0:
        return None, "Detection Error"

    # Calculate Average BGR Color
    avg_bgr = np.mean(skin_region, axis=(0, 1))

    # Determine Tone using Brightness (V in HSV)
    avg_color_img = np.uint8([[avg_bgr]])
    hsv_color = cv2.cvtColor(avg_color_img, cv2.COLOR_BGR2HSV)[0][0]
    avg_v = hsv_color[2]

    if avg_v > 180: tone = "Very Fair (Type I/II)"
    elif avg_v > 100: tone = "Medium/Tan (Type III/IV)"
    else: tone = "Deep (Type V/VI)"

    return avg_bgr, tone