
import cv2
import time

for index in range(5):
    print(f"\nTesting Camera Index: {index}")

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Camera cannot open")
        cap.release()
        continue

    success = False

    for _ in range(10):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            success = True
            break
        time.sleep(0.2)

    if success:
        print(f"SUCCESS: Camera Index {index}")
        print("Resolution:", frame.shape[1], "x", frame.shape[0])

        cv2.imshow(f"Camera Index {index}", frame)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
    else:
        print(f"FAILED: Index {index} opened but no image")

    cap.release()

cv2.destroyAllWindows()
print("\nCamera test finished.")
