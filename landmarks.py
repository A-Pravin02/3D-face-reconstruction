import cv2
import dlib
import numpy as np
import torch

PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

_detector  = None
_predictor = None

def _load_dlib():
    global _detector, _predictor
    if _detector is None:
        print("[dlib] Loading face detector ...")
        _detector  = dlib.get_frontal_face_detector()
        _predictor = dlib.shape_predictor(PREDICTOR_PATH)
        print("[dlib] Ready.")

def detect_landmarks(img_bgr, normalize=True):
    
    _load_dlib()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dets = _detector(gray, 1)
    if not dets:
        return None, None

    det   = max(dets, key=lambda d: d.width() * d.height())
    shape = _predictor(gray, det)
    pts   = np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)  # (68,2)

    if normalize:
        h, w = img_bgr.shape[:2]
        pts[:, 0] =  (pts[:, 0] - w / 2) / (w / 2)
        pts[:, 1] = -(pts[:, 1] - h / 2) / (h / 2)   # flip Y → OpenGL convention

    return torch.tensor(pts), det


def draw_landmarks(img_bgr, lmks_norm, color=(0, 255, 0), radius=2):
   
    h, w = img_bgr.shape[:2]
    for (x, y) in lmks_norm.numpy():
        px = int((x  + 1) / 2 * w)
        py = int((-y + 1) / 2 * h)
        cv2.circle(img_bgr, (px, py), radius, color, -1)
    return img_bgr
