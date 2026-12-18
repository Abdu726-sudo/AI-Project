import cv2
import numpy as np

# X-Ray Mirror V3: experimental hand silhouette effect.
# Uses color segmentation, NOT anatomical joint tracking.
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('Cannot open webcam. Check Windows camera permissions.')

show_xray = True
black_background = False
fullscreen = False
window = 'X-Ray Mirror V3 - Hand Silhouette'
cv2.namedWindow(window, cv2.WINDOW_NORMAL)

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        # Approximate skin-color segmentation; results vary by lighting and skin tone.
        mask = cv2.inRange(ycrcb, (0, 125, 75), (255, 180, 135))
        mask = cv2.medianBlur(mask, 7)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        output = np.zeros_like(frame) if black_background else frame.copy()
        if show_xray:
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
                area = cv2.contourArea(contour)
                if area < 3500:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                # Skip huge regions such as walls / face close to camera.
                if w * h > frame.shape[0] * frame.shape[1] * 0.65:
                    continue
                cv2.drawContours(output, [contour], -1, (180, 245, 245), 2)
                filled = np.zeros_like(frame)
                cv2.drawContours(filled, [contour], -1, (140, 220, 230), -1)
                output = cv2.addWeighted(output, 1.0, filled, 0.22, 0)
        cv2.putText(output, 'V3: HAND SILHOUETTE (NOT BONE TRACKING)', (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(output, 'X: Effect  B: Background  F: Fullscreen  Q: Quit', (15, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        cv2.imshow(window, output)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('x'):
            show_xray = not show_xray
        elif key == ord('b'):
            black_background = not black_background
        elif key == ord('f'):
            fullscreen = not fullscreen
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
