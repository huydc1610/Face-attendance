import os, pickle, cv2, face_recognition
from imutils import paths

DATA_DIR = r"D:\FPT\4rd_semester\CPV301\Project\attendance\attendance\data\known_faces"
OUT_PATH = r"D:\FPT\4rd_semester\CPV301\Project\attendance\attendance\encodings\encodings.pkl"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

def parse_label(dirname):
    parts = dirname.split("_", 1)
    mssv = parts[0]
    name = parts[1].replace("-", " ") if len(parts) > 1 else mssv
    return mssv, name

def main():
    encs, ids, names = [], [], []
    person_dirs = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    if not person_dirs:
        raise RuntimeError("Không tìm thấy thư mục người trong data/known_faces/. Hãy chạy collect_faces trước.")

    for d in person_dirs:
        person_path = os.path.join(DATA_DIR, d)
        mssv, name = parse_label(d)
        for img_path in paths.list_images(person_path):
            bgr = cv2.imread(img_path)
            if bgr is None: 
                print("Bỏ qua ảnh lỗi:", img_path); 
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            vecs = face_recognition.face_encodings(rgb, boxes)
            for v in vecs:
                encs.append(v); ids.append(mssv); names.append(name)

    with open(OUT_PATH, "wb") as f:
        pickle.dump({"encodings": encs, "ids": ids, "names": names}, f)
    print(f"Saved {len(encs)} encodings to {OUT_PATH}")

if __name__ == "__main__":
    main()
