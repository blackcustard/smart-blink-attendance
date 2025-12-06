# main.py - Blink attendance using baseline CNN (model = baseline.pth)
import cv2
import mediapipe as mp
import time
import csv
import os
import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np

# ---------- CONFIG ----------
USER_NAME = "Karman Singh"
USER_CLASS = "D2411 G1"
ATTENDANCE_FILE = "attendance.csv"
MODEL_PATH = "baseline.pth"   # <- ensure this file exists in same folder
CONSEC_FRAMES = 2             # how many consecutive closed frames count as closed
BLINK_COOLDOWN = 3.0          # seconds between marking attendance
DEVICE = torch.device("cpu")
# ------------------------------

# Eye landmark indices (same as used during collection/training)
LEFT_EYE_IDX = [33,160,158,133,153,144]
RIGHT_EYE_IDX = [263,387,385,362,380,373]

mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# ---- TinyCNN definition (must match train_cnn.py) ----
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*8*8, 64),
            nn.ReLU(),
            nn.Linear(64,2)
        )
    def forward(self, x):
        return self.net(x)

# ---- helpers ----
def euclid(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

def crop_eye(frame, lm, idxs, w, h, margin=6):
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in idxs]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x1, x2 = max(0, min(xs)-margin), min(w, max(xs)+margin)
    y1, y2 = max(0, min(ys)-margin), min(h, max(ys)+margin)
    if y2 <= y1 or x2 <= x1:
        return None
    crop = frame[y1:y2, x1:x2]
    return crop

def preprocess_eye(img):
    # Same preprocessing used during training
    transform = T.Compose([
        T.ToPILImage(),
        T.Grayscale(),
        T.Resize((32,32)),
        T.ToTensor()
    ])
    return transform(img).unsqueeze(0)  # (1,1,32,32)

def mark_attendance(name, cls):
    file_exists = os.path.exists(ATTENDANCE_FILE)
    with open(ATTENDANCE_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Class", "Timestamp"])
        writer.writerow([name, cls, time.strftime("%Y-%m-%d %H:%M:%S")])
    print(f"[ATTENDANCE] Marked for {name} at {time.strftime('%Y-%m-%d %H:%M:%S')}")

# ---- load model ----
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Train and place baseline.pth in this folder.")

model = TinyCNN().to(DEVICE)
state = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state)
model.eval()

# ImageNet-like softmax classifier mapping:
# Note: training used ImageFolder with subfolders "closed" and "open".
# ImageFolder sorts labels alphabetically, so 'closed' -> class 0, 'open' -> class 1.
# We'll treat open_prob = softmax(output)[1]
softmax = nn.Softmax(dim=1)

# ---- main loop ----
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

closed_counter = 0
was_closed = False
last_mark_time = 0.0

with mp_face.FaceMesh(refine_landmarks=True, max_num_faces=1,
                      min_detection_confidence=0.5, min_tracking_confidence=0.5) as face:
    print("Running. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face.process(rgb)
        left_open_prob = None
        right_open_prob = None

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark

            left_crop = crop_eye(frame, lm, LEFT_EYE_IDX, w, h)
            right_crop = crop_eye(frame, lm, RIGHT_EYE_IDX, w, h)

            # run model on both eyes (if available)
            with torch.no_grad():
                probs = []
                for crop in (left_crop, right_crop):
                    if crop is None or crop.size == 0:
                        probs.append(None)
                    else:
                        try:
                            inp = preprocess_eye(crop).to(DEVICE)
                            out = model(inp)  # (1,2)
                            p = softmax(out.cpu())[0].numpy()  # [p_closed, p_open]
                            probs.append(float(p[1]))  # open prob
                        except Exception as e:
                            probs.append(None)

                left_open_prob, right_open_prob = probs

            # draw small thumbnails for debugging
            if left_crop is not None:
                lc = cv2.resize(left_crop, (80,40))
                frame[10:10+40, 10:10+80] = lc
                cv2.putText(frame, f"L:{left_open_prob:.2f}" if left_open_prob is not None else "L:N/A",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            if right_crop is not None:
                rc = cv2.resize(right_crop, (80,40))
                frame[10:10+40, 100:100+80] = rc
                cv2.putText(frame, f"R:{right_open_prob:.2f}" if right_open_prob is not None else "R:N/A",
                            (100, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            # decide closed/open based on average open prob (ignore None)
            probs_list = [p for p in (left_open_prob, right_open_prob) if p is not None]
            if len(probs_list) == 0:
                is_open = None
            else:
                avg_open = sum(probs_list) / len(probs_list)
                # threshold 0.5 → open if avg_open >= 0.5
                is_open = (avg_open >= 0.5)

            # blink state machine:
            # if eye is closed -> increment closed_counter
            # if eye becomes open and closed_counter >= CONSEC_FRAMES -> we count a blink
            if is_open is False:
                closed_counter += 1
            elif is_open is True:
                if closed_counter >= CONSEC_FRAMES:
                    # blink detected
                    if time.time() - last_mark_time > BLINK_COOLDOWN:
                        mark_attendance(USER_NAME, USER_CLASS)
                        last_mark_time = time.time()
                closed_counter = 0
            else:
                # is_open is None (no reliable crop)
                closed_counter = 0

            # status text
            status = "Watching"
            if is_open is None:
                status = "No face"
            elif is_open:
                status = "Eyes open"
            else:
                status = "Eyes closed"

            cv2.putText(frame, f"{USER_NAME} | {USER_CLASS}", (10, h-50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"Status: {status}", (10, h-80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        else:
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        cv2.imshow("Blink Attendance (baseline CNN)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
