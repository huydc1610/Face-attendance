import cv2, time, os

SRC = 0  # webcam; khi dùng RTSP thì đổi sang chuỗi RTSP
SAVE_EVERY = 10
SAVE_DIR = "frames"
os.makedirs(SAVE_DIR, exist_ok=True)

def open_stream(src):
    # Với webcam không cần CAP_FFMPEG
    cap = cv2.VideoCapture(src) if not isinstance(src, str) else cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("Không mở được nguồn video.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap

def main():
    cap = open_stream(SRC)
    t0, n, i = time.time(), 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Mất frame, thử đọc lại..."); time.sleep(0.02); continue
        n += 1; i += 1

        # hiển thị
        cv2.imshow("Preview (q=quit)", frame)

        # lưu mỗi N frame
        if i % SAVE_EVERY == 0:
            # đặt tên theo số khung hoặc timestamp để khỏi đè file
            path = os.path.join(SAVE_DIR, f"frame_{i:06d}.jpg")
            cv2.imwrite(path, frame)

        # in FPS mỗi 2s
        if time.time() - t0 >= 2:
            print(f"FPS ~ {n/2:.1f}")
            t0 = time.time(); n = 0

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

