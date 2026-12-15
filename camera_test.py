
import cv2
import time

print("OpenCV version:", cv2.__version__)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open camera")
    raise SystemExit

print("Camera opened successfully")

time.sleep(2)

for i in range(30):
    ret, frame = cap.read()

    if ret and frame is not None:
        print(
            f"Frame {i}: "
            f"Min={frame.min()}, "
            f"Max={frame.max()}, "
            f"Mean={frame.mean():.2f}"
        )

        cv2.imshow("Python Camera Test", frame)
    else:
        print("Frame read failed")

    if cv2.waitKey(100) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
