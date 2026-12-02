"""Do camera index va do phan giai thuc. Chay: python scripts/probe_cameras.py"""
import cv2

BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}
for name, api in BACKENDS.items():
    print(f"=== Backend {name} ===")
    for idx in range(6):
        cap = cv2.VideoCapture(idx, api)
        if not cap.isOpened():
            print(f"  index {idx}: khong mo duoc")
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        ok, frame = False, None
        for _ in range(10):
            ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  index {idx}: OK {w}x{h}, luu anh: {cv2.imwrite(f'probe_{name}_{idx}.jpg', frame)}")
        else:
            print(f"  index {idx}: khong doc duoc frame")
        cap.release()
print("Xong.")
