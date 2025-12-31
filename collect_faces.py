import cv2, os, time, face_recognition

# CHỌN NGUỒN VIDEO:
SRC = 0                      # webcam; nếu dùng RTSP thì thay bằng chuỗi "rtsp://user:pass@ip:554/path"
USE_FFMPEG = isinstance(SRC, str)

# CHỌN NGƯỜI ĐANG THU:
PERSON_DIR = r"D:\FPT\4rd_semester\CPV301\Project\attendance\attendance\data\known_faces\HE191676_HoangPhuc"  # đổi mỗi khi thu người khác
os.makedirs(PERSON_DIR, exist_ok=True)

# CHẾ ĐỘ LƯU ẢNH:
AUTO_SAVE = True      # True: tự lưu liên tục mỗi khi thấy mặt; False: nhấn phím 's' mới lưu
MIN_SIZE = 80         # bỏ qua mặt quá nhỏ (<80 px)

def open_stream(src):
    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if USE_FFMPEG else cv2.VideoCapture(src)
    if not cap.isOpened(): raise RuntimeError("Không mở được camera/RTSP.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap

def main():
    cap = open_stream(SRC)
    saved = 0
    last_save = 0.0
    period = 0.3  # nếu AUTO_SAVE, tối đa 1 ảnh mỗi 0.3s (tránh lưu quá nhiều)

    while True:
        ok, bgr = cap.read()
        if not ok:
            print("Mất frame, chờ chút..."); time.sleep(0.05); continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (0,0), fx=0.5, fy=0.5)
        boxes = face_recognition.face_locations(small, model="hog")

        # vẽ khung và cắt
        for (t, r, b, l) in boxes:
            T,R,B,L = t*2, r*2, b*2, l*2
            cv2.rectangle(bgr, (L,T), (R,B), (0,255,0), 2)
            face = bgr[T:B, L:R]
            if face.size and (B-T) >= MIN_SIZE and (R-L) >= MIN_SIZE:
                want_save = False
                if AUTO_SAVE and (time.time() - last_save >= period):
                    want_save = True
                # nếu AUTO_SAVE=False, người dùng bấm 's' để lưu — xử lý phía dưới

                if want_save:
                    path = os.path.join(PERSON_DIR, f"{int(time.time()*1000)}.jpg")
                    cv2.imwrite(path, face); saved += 1; last_save = time.time()

        cv2.putText(bgr, f"Saved: {saved}", (10,25), 0, 0.8, (0,255,0), 2)
        cv2.putText(bgr, "Press q=quit, s=save (manual)", (10,50), 0, 0.6, (255,255,255), 2)
        cv2.imshow("Collect faces", bgr)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('s') and boxes:
            # lưu thủ công mặt đầu tiên nếu đủ lớn
            t, r, b, l = boxes[0]
            T,R,B,L = t*2, r*2, b*2, l*2
            face = bgr[T:B, L:R]
            if face.size and (B-T) >= MIN_SIZE and (R-L) >= MIN_SIZE:
                path = os.path.join(PERSON_DIR, f"{int(time.time()*1000)}.jpg")
                cv2.imwrite(path, face); saved += 1

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
