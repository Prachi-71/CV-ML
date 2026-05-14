import cv2
import numpy as np

# Load video & background image
VIDEO_PATH = r"C:\Users\Hp\OneDrive\Desktop\EE655\denis_walk_ed3c1f13-10cb-4e92-b1c7-829f34264771.mp4"
BG_PATH = r"C:\Users\Hp\OneDrive\Desktop\EE655\bg.png"
OUT_PATH = r"C:\Users\Hp\OneDrive\Desktop\EE655\output.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {frame_w}x{frame_h} {fps:.1f} fps {total_frames} frames")

# Read every frame into memory (small video 68 frames)
frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()

# Compute the AVERAGE FRAME (background model)
frames_array = np.array(frames, dtype=np.float32) 
average_frame = np.mean(frames_array, axis=0) 
average_frame_u8 = average_frame.astype(np.uint8)
print("Average frame computed.")

# Loads & resize the new background
new_bg = cv2.imread(BG_PATH)
new_bg = cv2.resize(new_bg, (frame_w, frame_h))

# Process each frame: subtract, abs, Otsu, morphology, composite
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_PATH, fourcc, fps, (frame_w, frame_h))
mask_samples = [] # save a few masks for the PDF report

for i, frame in enumerate(frames):
    # Frame Difference (Frame - Average Frame)
    diff = cv2.absdiff(frame, average_frame_u8)

    # Convert to grayscale for thresholding
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Otsu's algorithm : automatically finds the optimal threshold that separates foreground from background noise.
    _, fg_mask = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological post-processing : Dilate slightly to bridge small gaps inside the person silhouette, then close remaining holes.
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    
    fg_mask = cv2.dilate(fg_mask, kernel_dilate, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)

    # Keeps only the largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)
    if num_labels > 1:
        # label 0 is background: find biggest foreground blob
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        fg_mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Soft-edge blending
    fg_mask_blur = cv2.GaussianBlur(fg_mask, (7,7), 0)
    alpha = fg_mask_blur.astype(np.float32) / 255.0
    alpha3 = np.stack([alpha, alpha, alpha], axis=2)

    # Composite person over new background
    composite = (frame.astype(np.float32) * alpha3 + new_bg.astype(np.float32) * (1 - alpha3))
    composite = np.clip(composite, 0, 255).astype(np.uint8)
    writer.write(composite)

    # Save sample frames for the report (frames 10, 30, 50)
    if i in (10, 30, 50):
        mask_samples.append((i, frame, fg_mask, composite))

writer.release()
print(f"Output video saved ({OUT_PATH})")
