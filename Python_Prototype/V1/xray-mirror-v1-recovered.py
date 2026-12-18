import cv2
import numpy as np

# =====================================
# AI X-RAY MIRROR PROJECT
# Python 3.14 | OpenCV | NumPy
# =====================================

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Face detector not loaded!")

# Start webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam not found!")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

xray_mode = True
dark_mode = False

def draw_skull(frame, x, y, w, h):
    """Draw an X-ray-style skull on detected face."""

    overlay = frame.copy()

    cx = x + w // 2

    # Colors (BGR)
    bone = (210, 240, 245)
    dark = (10, 15, 20)
    outline = (100, 180, 190)

    # Main skull
    cv2.ellipse(
        overlay,
        (cx, y + int(h * 0.43)),
        (int(w * 0.47), int(h * 0.54)),
        0, 0, 360,
        bone, -1
    )

    # Jaw
    cv2.ellipse(
        overlay,
        (cx, y + int(h * 0.73)),
        (int(w * 0.34), int(h * 0.28)),
        0, 0, 180,
        bone, -1
    )

    # Eye sockets
    for eye_x in (
        x + int(w * 0.31),
        x + int(w * 0.69)
    ):
        cv2.ellipse(
            overlay,
            (eye_x, y + int(h * 0.43)),
            (int(w * 0.15), int(h * 0.13)),
            0, 0, 360,
            dark, -1
        )

    # Nose
    nose = np.array([
        [cx, y + int(h * 0.52)],
        [cx - int(w * 0.09), y + int(h * 0.68)],
        [cx + int(w * 0.09), y + int(h * 0.68)]
    ], dtype=np.int32)

    cv2.fillConvexPoly(overlay, nose, dark)

    # Teeth
    left = x + int(w * 0.27)
    right = x + int(w * 0.73)
    teeth_y = y + int(h * 0.80)

    cv2.line(
        overlay,
        (left, teeth_y),
        (right, teeth_y),
        dark, 2
    )

    for i in range(9):
        tx = left + (right - left) * i // 8

        cv2.line(
            overlay,
            (tx, teeth_y - 7),
            (tx, teeth_y + 12),
            dark, 2
        )

    # Skull outline
    cv2.ellipse(
        overlay,
        (cx, y + int(h * 0.43)),
        (int(w * 0.47), int(h * 0.54)),
        0, 0, 360,
        outline, 2
    )

    # Transparent X-ray effect
    cv2.addWeighted(
        overlay, 0.85,
        frame, 0.15,
        0, frame
    )

print("AI X-Ray Mirror Started!")
print("Press X = Toggle X-Ray")
print("Press B = Toggle Background")
print("Press Q = Quit")

# Main loop
while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read camera frame")
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    # Background mode
    if dark_mode:
        display = np.zeros_like(frame)
    else:
        display = frame.copy()

    # Draw skull on faces
    for (x, y, w, h) in faces:

        if xray_mode:
            draw_skull(display, x, y, w, h)
        else:
            cv2.rectangle(
                display,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    # Project title
    cv2.putText(
        display,
        "AI X-RAY MIRROR",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    # Controls
    cv2.putText(
        display,
        "X: X-Ray | B: Background | Q: Quit",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI X-Ray Mirror", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("x"):
        xray_mode = not xray_mode

    elif key == ord("b"):
        dark_mode = not dark_mode

# Cleanup
camera.release()
cv2.destroyAllWindows()
