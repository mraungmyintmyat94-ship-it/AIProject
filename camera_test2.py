
import cv2
import time

print("OpenCV:", cv2.__version__)

backends = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("ANY", cv2.CAP_ANY),
]

for backend_name, backend in backends:
    for index in range(6):
        print(f"\nTesting Camera Index={index}, Backend={backend_name}")

        cap = cv2.VideoCapture(index, backend)

        if not cap.isOpened():
            print("  Cannot open")
            cap.release()
            continue

        print("  Opened:", cap.getBackendName())

        # Try common camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # Try MJPG format
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        time.sleep(1)

        for i in range(5):
            ret, frame = cap.read()

            if ret and frame is not None:
                print(
                    f"  Frame {i}: "
                    f"Shape={frame.shape}, "
                    f"Min={frame.min()}, "
                    f"Max={frame.max()}, "
                    f"Mean={frame.mean():.2f}"
                )
            else:
                print(f"  Frame {i}: FAILED")

        cap.release()
        time.sleep(0.5)

print("\nCamera testing completed.")
