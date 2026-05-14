"""
Q3 – Cervical Dystonia Detection via Body Landmark Features
============================================================
Cervical Dystonia (CD) manifests as two primary abnormal head poses:
  • Rotational Torticollis – head turns to one side (yaw rotation)
  • Laterocollis            – head tilts to the side (roll rotation)

This script uses MediaPipe Pose (33 body landmarks) to compute
four geometric features that distinguish normal from CD poses,
then demonstrates their values on:
  (a) a normal head pose (webcam frame 0, or a test image)
  (b) the reference CD image from the question sheet

Run:  python Q3_cervical_dystonia.py  [optional: path_to_image]
If no argument given the script will try to open a webcam frame first.

Requirements:  pip install mediapipe opencv-python-headless numpy matplotlib
"""

import sys, math, os
import cv2
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────── FEATURE DEFINITIONS ──────────────
"""
FEATURES (all derived from MediaPipe Pose landmarks)
══════════════════════════════════════════════════════════════

Landmark IDs used
─────────────────
  0  = Nose
  7  = Left Ear
  8  = Right Ear
 11  = Left Shoulder
 12  = Right Shoulder

F1 — HEAD TILT ANGLE (Laterocollis indicator)
    The angle between:
      • The inter-ear line  (Left Ear → Right Ear)
      • The horizontal axis (pixel x-axis)
    Normal:  ~0°  (ears level)
    CD:      >15° (one ear significantly higher)

F2 — HEAD TURN ASYMMETRY (Rotational Torticollis indicator)
    Normalised horizontal offset of the nose from the midpoint
    of the two ears:
      turn = (nose.x − ear_mid.x) / inter_ear_dist
    Normal:  ~0.0  (nose centred between ears)
    CD:      |turn| > 0.3  (nose shifted sideways)

F3 — SHOULDER TILT ANGLE
    Angle of the shoulder line (Left Shoulder → Right Shoulder)
    from horizontal.  In CD, compensatory shoulder elevation on
    one side tilts this line.
    Normal:  ~0°
    CD:      often >10°

F4 — NOSE–SHOULDER VERTICAL OFFSET ASYMMETRY
    (nose.y − left_shoulder.y) − (nose.y − right_shoulder.y)
    normalised by shoulder distance.
    Captures lateral lean of the whole upper body.
    Normal:  ~0.0
    CD:      non-zero

Decision rule (simple threshold classifier):
    CD if  |F1| > 15°  OR  |F2| > 0.30
    (these two features are the most discriminative)
"""

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose_model = mp_pose.Pose(static_image_mode=True,
                           model_complexity=2,
                           min_detection_confidence=0.4)

# ─────────────────────── FEATURE EXTRACTION ───────────────────
def extract_features(image_bgr):
    """
    Returns a dict of feature values and the annotated image,
    or None if pose detection fails.
    """
    h, w = image_bgr.shape[:2]
    rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    res  = pose_model.process(rgb)

    if not res.pose_landmarks:
        return None, image_bgr

    lm = res.pose_landmarks.landmark

    def pt(idx):
        return np.array([lm[idx].x * w, lm[idx].y * h])

    nose         = pt(0)
    left_ear     = pt(7)
    right_ear    = pt(8)
    left_sh      = pt(11)
    right_sh     = pt(12)

    # ── F1: Head Tilt Angle ────────────────────────────────────
    ear_vec   = right_ear - left_ear
    tilt_rad  = math.atan2(ear_vec[1], ear_vec[0])   # atan2(dy, dx)
    F1_tilt   = math.degrees(tilt_rad)                # degrees from horizontal

    # ── F2: Head Turn Asymmetry ────────────────────────────────
    ear_mid       = (left_ear + right_ear) / 2.0
    inter_ear_d   = np.linalg.norm(ear_vec) + 1e-6
    F2_turn       = (nose[0] - ear_mid[0]) / inter_ear_d

    # ── F3: Shoulder Tilt Angle ────────────────────────────────
    sh_vec        = right_sh - left_sh
    sh_tilt_rad   = math.atan2(sh_vec[1], sh_vec[0])
    F3_sh_tilt    = math.degrees(sh_tilt_rad)

    # ── F4: Nose–Shoulder Vertical Asymmetry ──────────────────
    sh_dist       = np.linalg.norm(sh_vec) + 1e-6
    left_vert_d   = nose[1] - left_sh[1]
    right_vert_d  = nose[1] - right_sh[1]
    F4_asym       = (left_vert_d - right_vert_d) / sh_dist

    features = {
        "F1_head_tilt_deg":    round(F1_tilt,  2),
        "F2_head_turn_norm":   round(F2_turn,  3),
        "F3_shoulder_tilt_deg":round(F3_sh_tilt,2),
        "F4_nose_sh_asym":     round(F4_asym,  3),
    }

    # ── Annotate image ─────────────────────────────────────────
    ann = image_bgr.copy()
    mp_drawing.draw_landmarks(ann, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(0,180,255), thickness=2))

    # Draw inter-ear line (tilt visualisation)
    cv2.line(ann, tuple(left_ear.astype(int)), tuple(right_ear.astype(int)),
             (0, 0, 255), 2)
    # Draw shoulder line
    cv2.line(ann, tuple(left_sh.astype(int)), tuple(right_sh.astype(int)),
             (255, 0, 0), 2)
    # Draw nose-to-ear_mid line (turn visualisation)
    cv2.line(ann, tuple(nose.astype(int)), tuple(ear_mid.astype(int)),
             (255, 255, 0), 2)

    return features, ann


def classify_cd(features):
    if features is None:
        return "UNKNOWN"
    f1 = abs(features["F1_head_tilt_deg"])
    f2 = abs(features["F2_head_turn_norm"])
    if f1 > 15 or f2 > 0.30:
        return "ABNORMAL (Cervical Dystonia)"
    else:
        return "NORMAL"


def print_features(label, features, result):
    print(f"\n{'─'*55}")
    print(f"  IMAGE : {label}")
    print(f"  RESULT: {result}")
    print(f"{'─'*55}")
    if features:
        print(f"  F1  Head Tilt Angle       : {features['F1_head_tilt_deg']:+.2f}°"
              f"   (|>15°| → CD)")
        print(f"  F2  Head Turn Asymmetry   : {features['F2_head_turn_norm']:+.3f}"
              f"   (|>0.30| → CD)")
        print(f"  F3  Shoulder Tilt Angle   : {features['F3_shoulder_tilt_deg']:+.2f}°")
        print(f"  F4  Nose-Shoulder Asym    : {features['F4_nose_sh_asym']:+.3f}")
    print(f"{'─'*55}")


# ─────────────────── PROCESS IMAGES ───────────────────────────
UPLOADED_IMG = "/mnt/user-data/uploads/1776630990348_image.png"

images_to_test = {}

# 1. The provided question image (contains both normal & CD examples)
if os.path.exists(UPLOADED_IMG):
    images_to_test["Question_Image (CD examples)"] = cv2.imread(UPLOADED_IMG)

# 2. Optionally a user-supplied image from command line
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    images_to_test[sys.argv[1]] = cv2.imread(sys.argv[1])

# 3. Try webcam as a "normal" reference
cap = cv2.VideoCapture(0)
if cap.isOpened():
    ret, frame = cap.read()
    cap.release()
    if ret:
        images_to_test["Webcam (Normal reference)"] = frame
else:
    cap.release()

# ── Run feature extraction ─────────────────────────────────────
results_list = []
for name, img in images_to_test.items():
    if img is None: continue
    features, ann = extract_features(img)
    result        = classify_cd(features)
    print_features(name, features, result)
    results_list.append({"name": name, "features": features,
                          "result": result, "ann": ann})

# ─────────────────── DIAGRAM / VISUALISATION ──────────────────
# Build a feature explanation diagram saved as PNG
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Cervical Dystonia — Feature Diagram & Values", fontsize=14, fontweight="bold")

# Left panel: geometric diagram
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Feature Geometry (Laterocollis example)", fontsize=11)

# Draw a schematic head + shoulders for NORMAL
def draw_person(ax, cx, cy, tilt_deg=0, turn=0.0, sh_tilt_deg=0,
                color="steelblue", label="Normal"):
    r = 0.8    # head radius
    # head circle
    head = plt.Circle((cx, cy + 2.5), r, color=color, fill=False, lw=2)
    ax.add_patch(head)
    # nose
    nose_angle = math.radians(90 + turn * 30)
    nose = np.array([cx + r*math.cos(nose_angle),
                     cy + 2.5 + r*math.sin(nose_angle)])
    ax.annotate("", xy=nose, xytext=(cx, cy+2.5),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
    # ears
    ear_angle = math.radians(tilt_deg)
    le = np.array([cx - r*math.cos(ear_angle) - 0.05,
                   cy + 2.5 - r*math.sin(ear_angle)])
    re = np.array([cx + r*math.cos(ear_angle) + 0.05,
                   cy + 2.5 + r*math.sin(ear_angle)])
    ax.plot([le[0], re[0]], [le[1], re[1]], color="red", lw=2, label="Ear line (F1)")
    ax.plot(*le, "ro", ms=5); ax.plot(*re, "ro", ms=5)
    # neck
    ax.plot([cx, cx], [cy + 1.7, cy + 1.0], color=color, lw=3)
    # shoulders
    sh_r = 1.5
    sh_ang = math.radians(sh_tilt_deg)
    ls = np.array([cx - sh_r, cy + 1.0 - sh_r * math.tan(sh_ang)])
    rs = np.array([cx + sh_r, cy + 1.0 + sh_r * math.tan(sh_ang)])
    ax.plot([ls[0], rs[0]], [ls[1], rs[1]], color="blue", lw=3, label="Shoulder line (F3)")
    ax.plot(*ls, "bs", ms=6); ax.plot(*rs, "bs", ms=6)
    ax.text(cx, cy - 0.3, label, ha="center", fontsize=9, color=color, fontweight="bold")

draw_person(ax, 2.5, 4, tilt_deg=0,  turn=0.0, sh_tilt_deg=0,
            color="steelblue", label="Normal")
draw_person(ax, 7.5, 4, tilt_deg=25, turn=0.0, sh_tilt_deg=12,
            color="tomato",    label="Laterocollis (CD)")

# Annotations
ax.annotate("F1=0°\n(ears level)", xy=(2.5, 7.3), ha="center",
            fontsize=8, color="steelblue",
            bbox=dict(boxstyle="round,pad=0.3", fc="lightblue", alpha=0.6))
ax.annotate("F1≈25°\n(ear tilt!)", xy=(7.5, 7.8), ha="center",
            fontsize=8, color="tomato",
            bbox=dict(boxstyle="round,pad=0.3", fc="mistyrose", alpha=0.6))
ax.annotate("F3≈0°", xy=(2.5, 4.5), ha="center", fontsize=7, color="blue")
ax.annotate("F3≈12°", xy=(7.5, 4.5), ha="center", fontsize=7, color="blue")

red_patch  = mpatches.Patch(color="red",  label="Ear-to-ear line (F1 tilt)")
blue_patch = mpatches.Patch(color="blue", label="Shoulder line (F3 tilt)")
ax.legend(handles=[red_patch, blue_patch], loc="upper center", fontsize=8)

# Right panel: bar chart of feature values
ax2 = axes[1]
feature_names = ["F1\nHead Tilt (°)", "F2\nHead Turn\n(norm.)",
                 "F3\nShoulder\nTilt (°)", "F4\nNose-Sh\nAsym"]

# Reference values (approximate expected ranges)
normal_vals  = [0,    0.0,  0,   0.0]
cd_latera    = [25,   0.05, 12,  0.3]
cd_rotational= [5,    0.45, 8,   0.2]
thresholds   = [15,   0.30, None, None]

x = np.arange(len(feature_names))
w = 0.25
bars1 = ax2.bar(x - w,   normal_vals,   w, label="Normal",           color="steelblue")
bars2 = ax2.bar(x,       cd_latera,     w, label="Laterocollis",      color="tomato")
bars3 = ax2.bar(x + w,   cd_rotational, w, label="Rotational Tort.",  color="darkorange")

# Threshold lines for F1 and F2
ax2.axhline(y=15,  xmin=0.0, xmax=0.32, color="red",   lw=1.5, ls="--", label="F1 threshold (15°)")
ax2.axhline(y=0.30,xmin=0.32,xmax=0.62, color="purple",lw=1.5, ls="--", label="F2 threshold (0.30)")

ax2.set_xticks(x); ax2.set_xticklabels(feature_names, fontsize=9)
ax2.set_ylabel("Feature Value")
ax2.set_title("Feature Values: Normal vs CD Poses", fontsize=11)
ax2.legend(fontsize=8)
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
diag_path = "cervical_dystonia_features.png"
plt.savefig(diag_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n✓ Feature diagram saved → {diag_path}")

# Save annotated images
for i, item in enumerate(results_list):
    out_path = f"cd_annotated_{i+1}.jpg"
    cv2.imwrite(out_path, item["ann"])
    print(f"✓ Annotated image saved → {out_path}")

# ─────────────────── FINAL SUMMARY ────────────────────────────
print("""
══════════════════════════════════════════════════════════════
  FEATURE SUMMARY — NORMAL vs CERVICAL DYSTONIA
══════════════════════════════════════════════════════════════

Feature | Normal  | Laterocollis | Rotational Torticollis
────────┼─────────┼──────────────┼────────────────────────
F1 Tilt |  ~0°    |   >15°       |  mild (<10°)
F2 Turn |  ~0.00  |  ~0.05       |  |>0.30|
F3 ShTlt|  ~0°    |   >8°        |  mild
F4 Asym |  ~0.00  |   ~0.30      |  ~0.20

Decision rule:
  ABNORMAL if  |F1| > 15°  (Laterocollis)
            OR |F2| > 0.30 (Rotational Torticollis)

Landmarks used (MediaPipe Pose):
  0  = Nose           7  = Left Ear
  8  = Right Ear     11  = Left Shoulder
 12  = Right Shoulder

See 'cervical_dystonia_features.png' for the full diagram.
══════════════════════════════════════════════════════════════
""")
