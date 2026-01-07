import cv2
import numpy as np
from sklearn.cluster import KMeans

BRAILLE_6DOT_TO_CHAR = {
    '100000': 'a', '101000': 'b', '110000': 'c', '110100': 'd', '100100': 'e',
    '111000': 'f', '111100': 'g', '101100': 'h', '011000': 'i', '011100': 'j',
    '100010': 'k', '101010': 'l', '110010': 'm', '110110': 'n', '100110': 'o',
    '111010': 'p', '111110': 'q', '101110': 'r', '011010': 's', '011110': 't',
    '100011': 'u', '101011': 'v', '011101': 'w', '110011': 'x', '110111': 'y', '100111': 'z',
    '000000': ' ',  # space
}

def braille_int_to_binstr(intval):
    return bin(int(intval))[2:].zfill(6)

def best_braille_clusters(coords, k):
    # Use KMeans and then sort cluster centers
    if len(coords) < k:
        # Not enough dots
        return None
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(coords.reshape(-1, 1))
    centers = kmeans.cluster_centers_.flatten()
    sorted_centers = np.sort(centers)
    return sorted_centers

def braille_image_to_english(image_path, num_rows=None, num_cols=None, vis_filename="braille_debug.png"):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        print(f"Image '{image_path}' could not be loaded.")
        return None

    # --- Preprocessing ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # --- Blob Detection ---
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True; params.minArea = 10; params.maxArea = 500
    params.filterByCircularity = True; params.minCircularity = 0.3
    params.filterByColor = True; params.blobColor = 255
    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(blur)
    print("Detected dots:", len(keypoints))
    if len(keypoints) < 6:
        print("Not enough dots for valid Braille!")
        return ""

    coords = np.array([kp.pt for kp in keypoints])  # [N, 2] (x, y)

    # --- User specifies grid size ---
    # If not provided, guess from number of points, assuming a rectangular layout
    if num_rows is None or num_cols is None:
        # Try all factorizations, pick the closest to square
        N = len(coords)
        best = min([(r, N//r) for r in range(1, N+1) if N%r == 0],
                   key=lambda rc: abs(rc[0]-rc[1]))
        num_rows, num_cols = best
        print(f"Guessed grid: {num_rows} rows, {num_cols} cols")

    # --- Cluster centers for rows and columns ---
    row_centers = best_braille_clusters(coords[:, 1], num_rows)
    col_centers = best_braille_clusters(coords[:, 0], num_cols)
    if row_centers is None or col_centers is None:
        print("Could not cluster enough lines/columns.")
        return ""

    # --- Assign each dot to the closest row center and col center ---
    dot_grid = -np.ones((num_rows, num_cols), dtype=int)
    for idx, (x, y) in enumerate(coords):
        row = np.argmin(np.abs(row_centers - y))
        col = np.argmin(np.abs(col_centers - x))
        dot_grid[row, col] = 1

    # --- Visualize detection (green numbers, red circles) ---
    vis = image.copy()
    for idx, (x, y) in enumerate(coords):
        cv2.circle(vis, (int(x), int(y)), 13, (0,0,255), 2)
        cv2.putText(vis, f"{idx+1}", (int(x)+3, int(y)-3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.imwrite(vis_filename, vis)
    print(f"Saved visualization to {vis_filename}")

    # --- Build Braille cells from "dot_grid" ---
    cells = []
    for row in range(0, num_rows, 3):
        if row+2 >= num_rows: continue
        for col in range(0, num_cols, 2):
            if col+1 >= num_cols: continue
            bits = []
            # Braille order: (col,row)  0,0; 0,1; 0,2; 1,0; 1,1; 1,2
            bits.append(int(dot_grid[row+0, col+0] == 1))
            bits.append(int(dot_grid[row+1, col+0] == 1))
            bits.append(int(dot_grid[row+2, col+0] == 1))
            bits.append(int(dot_grid[row+0, col+1] == 1))
            bits.append(int(dot_grid[row+1, col+1] == 1))
            bits.append(int(dot_grid[row+2, col+1] == 1))
            binstr = ''.join(str(b) for b in bits)
            cells.append(binstr)

    # --- Map to English ---
    english_chars = [BRAILLE_6DOT_TO_CHAR.get(c, '?') for c in cells]
    english_text = ''.join(english_chars)
    print("DECODED ENGLISH:", english_text)
    print("BINARY STRINGS:", cells)
    return english_text

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python braille_ocr.py image [num_rows] [num_cols]")
        exit(1)
    imgf = sys.argv[1]
    num_rows = int(sys.argv[2]) if len(sys.argv) > 2 else None
    num_cols = int(sys.argv[3]) if len(sys.argv) > 3 else None
    text = braille_image_to_english(imgf, num_rows, num_cols)
    print("RESULT:", text)
