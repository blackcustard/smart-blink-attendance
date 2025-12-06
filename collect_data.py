import cv2
import mediapipe as mp
import os
import time

SAVE_DIR = "eye_dataset"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(f"{SAVE_DIR}/open", exist_ok=True)
os.makedirs(f"{SAVE_DIR}/closed", exist_ok=True)

mp_face = mp.solutions.face_mesh

def crop_eye(frame, lm, idxs, w, h):
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in idxs]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    margin = 10
    return frame[max(0, y1-margin):y2+margin, max(0, x1-margin):x2+margin]

LEFT = [33,160,158,133,153,144]
RIGHT = [263,387,385,362,380,373]

cap = cv2.VideoCapture(0)
with mp_face.FaceMesh(refine_landmarks=True, max_num_faces=1) as face:
    print("Press 'o' to save OPEN eyes, 'c' for CLOSED. Press q to quit.")
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face.process(rgb)

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            left_eye = crop_eye(frame, lm, LEFT, w, h)
            right_eye = crop_eye(frame, lm, RIGHT, w, h)

            # show preview
            if left_eye.size != 0:
                cv2.imshow("Left Eye", left_eye)
            if right_eye.size != 0:
                cv2.imshow("Right Eye", right_eye)

        cv2.imshow("Frame", frame)
        key = cv2.waitKey(1) & 0xff

        if key == ord("o"):
            cv2.imwrite(f"{SAVE_DIR}/open/{time.time()}.jpg", left_eye)
            cv2.imwrite(f"{SAVE_DIR}/open/{time.time()}.jpg", right_eye)

        if key == ord("c"):
            cv2.imwrite(f"{SAVE_DIR}/closed/{time.time()}.jpg", left_eye)
            cv2.imwrite(f"{SAVE_DIR}/closed/{time.time()}.jpg", right_eye)

        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
