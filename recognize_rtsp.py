import os, cv2, time, pickle, face_recognition
import numpy as np
import pandas as pd
from datetime import datetime

# dùng đúng thư mục giống 2 file kia
ENC_PATH = r"D:\FPT\4rd_semester\CPV301\Project\attendance\attendance\encodings\encodings.pkl"
LOG_PATH = r"D:\FPT\4rd_semester\CPV301\Project\attendance\attendance\logs\attendance.csv"

SRC = 0  # hoặc RTSP
THRESH = 0.45
COOLDOWN_SEC = 30

def open_stream(src):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("Không mở được camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap

def append_log(mssv, name):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame([{"MSSV": mssv, "Name": name, "Time": now}])
    header = not os.path.exists(LOG_PATH)
    df.to_csv(LOG_PATH, mode="a", header=header, index=False)
    print(f"[LOG] {mssv} - {name} @ {now}")

def main():
    # ====== load đúng pkl ======
    with open(ENC_PATH, "rb") as f:
        db = pickle.load(f)
    known_encs = db["encodings"]
    known_ids  = db["ids"]
    known_names= db["names"]
    print("Loaded from:", ENC_PATH)
    print("People in DB:", set(known_names))

    cap = open_stream(SRC)
    last_seen = {}

    while True:
        ok, bgr = cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (0,0), fx=0.5, fy=0.5)
        boxes = face_recognition.face_locations(small, model="hog")
        vecs  = face_recognition.face_encodings(small, boxes)

        for (t,r,b,l), v in zip(boxes, vecs):
            dists = face_recognition.face_distance(known_encs, v)
            name, mssv = "Unknown", "Unknown"
            if len(dists):
                j = int(np.argmin(dists))
                if dists[j] <= THRESH:
                    name = known_names[j]
                    mssv  = known_ids[j]

            T,R,B,L = t*2, r*2, b*2, l*2
            color = (0,255,0) if name != "Unknown" else (0,0,255)
            cv2.rectangle(bgr, (L,T), (R,B), color, 2)
            cv2.putText(bgr, f"{name} ({mssv})", (L, T-8), 0, 0.7, color, 2)

            if mssv != "Unknown":
                now = time.time()
                if mssv not in last_seen or (now - last_seen[mssv]) > COOLDOWN_SEC:
                    append_log(mssv, name)
                    last_seen[mssv] = now

        cv2.imshow("Attendance - press q", bgr)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
