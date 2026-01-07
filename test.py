import cv2

# --- Load Image ---
image = cv2.imread('p5.png', cv2.IMREAD_COLOR)
if image is None:
    print("Image not found or unreadable!")
    exit(1)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# --- Blob Detector Setup (Tweak parameters as needed) ---
params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 10
params.maxArea = 200
params.filterByCircularity = True
params.minCircularity = 0.5
params.filterByColor = True
params.blobColor = 255

detector = cv2.SimpleBlobDetector_create(params)
keypoints = detector.detect(gray)
print("Blobs detected:", len(keypoints))

# --- Visualize and Number Blobs ---
img_kp = image.copy()
for idx, kp in enumerate(keypoints):
    x, y = int(kp.pt[0]), int(kp.pt[1])
    # Draw a circle around each dot
    cv2.circle(img_kp, (x, y), int(kp.size // 2 + 4), (0, 0, 255), 2)
    # Add blob index number for debugging
    cv2.putText(img_kp, str(idx+1), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

# --- Save Resulting Image for Review ---
cv2.imwrite('keypoint_debug.jpg', img_kp)
print("Dot debug image saved as 'keypoint_debug.jpg'.")
