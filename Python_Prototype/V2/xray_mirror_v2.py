from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
skull = cv2.imread(str(ROOT / 'skull.png'), cv2.IMREAD_UNCHANGED)
if skull is None or skull.shape[2] != 4:
    raise RuntimeError('skull.png missing. Keep it beside this script.')

detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if detector.empty():
    raise RuntimeError('Face detector unavailable')
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('Cannot open webcam')
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
mode, fullscreen, previous, missed = 0, False, None, 0

def overlay_rgba(background, rgba, x, y, width, height):
    if width <= 0 or height <= 0:
        return
    resized = cv2.resize(rgba, (width, height), interpolation=cv2.INTER_AREA)
    H, W = background.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, W), min(y + height, H)
    if x1 <= x0 or y1 <= y0:
        return
    roi = background[y0:y1, x0:x1]
    piece = resized[y0-y:y1-y, x0-x:x1-x]
    alpha = piece[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = (piece[:, :, :3] * alpha + roi * (1-alpha)).astype(np.uint8)

cv2.namedWindow('X-Ray Mirror V2', cv2.WINDOW_NORMAL)
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(75,75))
        if len(faces):
            x,y,w,h = max(faces, key=lambda f: f[2]*f[3])
            current = np.array([x,y,w,h], dtype=float)
            previous = current if previous is None else 0.30*current + 0.70*previous
            missed = 0
        else:
            missed += 1
            if missed > 8:
                previous = None
        output = frame.copy() if mode != 2 else np.zeros_like(frame)
        if previous is not None:
            x,y,w,h = previous.astype(int)
            if mode in (0,2):
                # Scale image to the detected face; 2D frontal approximation
                sw, sh = int(w*1.23), int(h*1.48)
                sx = x + w//2 - sw//2
                sy = y + h//2 - sh//2
                overlay_rgba(output, skull, sx, sy, sw, sh)
            else:
                cv2.rectangle(output,(x,y),(x+w,y+h),(0,255,120),2)
        cv2.putText(output,'X-RAY MIRROR V2  |  X: mode  F: fullscreen  Q: quit',
                    (12,30),cv2.FONT_HERSHEY_SIMPLEX,0.57,(0,255,255),2)
        cv2.imshow('X-Ray Mirror V2', output)
        key = cv2.waitKey(1) & 0xff
        if key == ord('q') or key == 27:
            break
        if key == ord('x'):
            mode = (mode+1)%3
        if key == ord('f'):
            fullscreen = not fullscreen
            cv2.setWindowProperty('X-Ray Mirror V2',cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
finally:
    cap.release()
    cv2.destroyAllWindows()
