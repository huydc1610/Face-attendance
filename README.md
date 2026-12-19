# Face Attendance

A face-recognition attendance system for a classroom: it collects face images for each student, turns them into encodings, then watches a camera feed and appends a timestamped row to a CSV the first time it recognizes someone.

Recognition uses the `face_recognition` library (dlib underneath) with HOG-based detection, which runs comfortably on a CPU without a GPU.

> **Please read [Limitations & privacy](#limitations--privacy) before using this on real people.** Face encodings are biometric data, and they don't belong in a git repository.

<!-- TODO(Mashiro): add a demo screenshot with faces blurred, or a diagram of the three-stage pipeline. Don't use a real class photo here. -->

## Features

- Guided face collection that auto-saves a cropped face a few times a second, skipping crops that are too small to be useful
- Encoding builder that walks a folder per student and produces a single `encodings.pkl`, taking the student ID and name from the folder name
- Live recognition with a green box and name for known students, red for unknown faces
- Attendance logging to `logs/attendance.csv` with student ID, name, and timestamp
- A 30-second cooldown per student, so standing in front of the camera doesn't produce dozens of rows
- A separate capture utility for checking a camera feed, saving every Nth frame and reporting approximate FPS

## How it works

The system is three scripts you run in order, plus a diagnostic tool.

1. **Collect** (`collect_faces.py`). The program detects faces on a half-resolution copy of each frame for speed, scales the boxes back up, and saves crops of at least 80×80 pixels into one student's folder. It saves automatically every 0.3 seconds, and `s` forces a manual save.
2. **Encode** (`build_encodings.py`). For every image in every student folder, the script locates faces with HOG and computes a 128-dimension encoding. It writes the encodings alongside parallel lists of student IDs and names into `encodings/encodings.pkl`.
3. **Recognize** (`recognize_rtsp.py`). Each frame is downscaled by half, faces are located and encoded, and every encoding is compared against the whole known set. The nearest neighbour wins, but only if its distance is at or below the threshold of 0.45; otherwise the face stays "Unknown". A recognized student gets logged once, then ignored for 30 seconds.

`rtsp_capture.py` doesn't take part in attendance. It's there to confirm a camera works and to gather sample frames.

## Model & data

There's no training in the usual sense. Detection is dlib's HOG detector, and the encodings come from dlib's pretrained face-recognition network, so the only "model" this project builds is the gallery of known encodings. Adding a student means collecting images and rebuilding that gallery, not retraining anything.

Student folders follow the pattern `<student_id>_<name-with-dashes>` under `data/known_faces/`, and `build_encodings.py` parses the ID and display name back out of the folder name.

<!-- TODO(Mashiro): how many students and how many images per student did you test with? Also whether the images came from a webcam or the classroom camera. Don't name anyone or include student IDs. -->

## Evaluation

<!-- TODO(Mashiro): recognition rate, false accepts, and false rejects from your course report if you measured them, plus the conditions (distance from camera, lighting, masks, glasses). How you picked the 0.45 threshold is worth a sentence too — it's stricter than the library's 0.6 default, and reviewers notice choices like that. -->

No evaluation results are recorded in the repository yet.

## Limitations & privacy

### Privacy

Face encodings are biometric identifiers. Unlike a password, a student can't change their face if the data leaks, and an encoding can be matched against other photos of the same person. Attendance logs add another layer, since they reveal where someone was and when.

- **Keep `data/`, `encodings/`, `logs/`, and `frames/` out of git entirely.** Add them to `.gitignore` before the first commit, not after. If they've already been committed, deleting them in a new commit isn't enough, because the old commits still contain them — the history needs rewriting, or the repository needs to start fresh.
- **Get consent** from everyone you enroll, and tell them what you're storing, where it lives, and how long you'll keep it. Offer a non-biometric way to check in for anyone who declines.
- **Delete on request, and delete on schedule.** Removing a student means removing their images, rebuilding the encodings, and clearing their rows from the log.
- Store the gallery and logs somewhere access-controlled and encrypted at rest, not in a shared folder. Keep camera credentials in environment variables rather than in source code.
- Check your university's rules and Vietnam's personal data protection requirements before running this beyond a coursework demo.

### Technical limitations

- **The recognizer currently reads the local webcam, not an RTSP camera.** `recognize_rtsp.py` sets `SRC = 0` and opens it without the FFmpeg backend, despite the filename. `collect_faces.py` and `rtsp_capture.py` do switch to FFmpeg when `SRC` is a string, so the recognizer needs the same treatment before it can use a classroom IP camera.
- HOG detection is fast on CPU but struggles with profile views, poor lighting, occlusion, and small faces at the back of a room. Downscaling frames by half makes distant faces harder still.
- There's no liveness check, so a printed photo or a phone screen may be enough to check someone else in.
- Matching is a linear scan over every known encoding on every frame. That's fine for a class, and it won't scale to a whole university.
- Identity comes from folder names, and the CSV is append-only with no session or course concept, so separating one class meeting from the next is left to whoever reads the file.
- The cooldown lives in memory, which means restarting the program lets it log everyone again.

## Tech stack

Python · face_recognition (dlib) · OpenCV · NumPy · pandas · imutils

## Installation

```bash
git clone https://github.com/huydc1610/Face-attendance.git
cd Face-attendance
pip install face_recognition opencv-python numpy pandas imutils
```

I'm listing the packages explicitly because `requirements.txt` isn't accurate yet: it contains `face_recognition` and `cv2-python`, and `cv2-python` isn't the OpenCV distribution (that's `opencv-python`), while NumPy, pandas, and imutils are missing.

<!-- TODO(Mashiro): fix requirements.txt, then replace the command above with pip install -r requirements.txt. Note your Python version too, since dlib wheels are picky about it on Windows. -->

Installing `face_recognition` pulls in dlib, which may need a C++ toolchain and CMake if no prebuilt wheel matches your Python version.

Two scripts also need paths set before they'll run, which the next section covers.

## Configuration

Settings are constants at the top of each script; there's no config file yet.

| Script | Setting | What it does |
|---|---|---|
| `collect_faces.py` | `PERSON_DIR` | Destination folder for the student you're enrolling. **This is currently left blank with a comment, so the script won't even parse until you fill it in.** |
| `collect_faces.py` | `SRC`, `MIN_SIZE`, `AUTO_SAVE` | Camera index or stream URL, minimum face size in pixels, automatic saving on or off |
| `build_encodings.py` | `DATA_DIR`, `OUT_PATH` | Currently hardcoded absolute Windows paths; point them at `data/known_faces` and `encodings/encodings.pkl` |
| `recognize_rtsp.py` | `SRC`, `THRESH`, `COOLDOWN_SEC` | Camera source, match threshold (0.45), seconds before the same student can be logged again (30) |
| `rtsp_capture.py` | `SRC`, `SAVE_EVERY`, `SAVE_DIR` | Camera source, save every Nth frame, output folder |

If you point `SRC` at an IP camera, read the URL from an environment variable instead of pasting it into the script. RTSP URLs usually contain the camera's username and password, and a committed credential stays in git history even after you remove it.

## Usage

Enroll one student at a time, editing `PERSON_DIR` for each:

```bash
python collect_faces.py      # q to quit, s to save manually
```

Then build the gallery and start recognition:

```bash
python build_encodings.py
python recognize_rtsp.py     # q to quit
```

Attendance lands in `logs/attendance.csv` with `MSSV`, `Name`, and `Time` columns. To sanity-check a camera first:

```bash
python rtsp_capture.py
```

## Project structure

```
.
├── collect_faces.py     # Capture face crops for one student
├── build_encodings.py   # Build encodings/encodings.pkl from data/known_faces/
├── recognize_rtsp.py    # Live recognition and CSV attendance logging
├── rtsp_capture.py      # Camera check: preview, sample frames, FPS
├── requirements.txt
├── data/                # Face images — keep out of git
├── encodings/           # Biometric encodings — keep out of git
└── logs/                # Attendance CSV — keep out of git
```

## Status & roadmap

This was built as a university computer-vision project, and the three-stage pipeline works with a webcam. It isn't yet something you'd deploy in a real classroom, mostly for the privacy and liveness reasons above.

- [ ] Add a `.gitignore` for `data/`, `encodings/`, `logs/`, and `frames/`, and purge anything already committed
- [ ] Move paths and camera URLs into a config file or environment variables
- [ ] Fix `requirements.txt`
- [ ] Make the recognizer actually open RTSP streams through FFmpeg, with reconnection when the stream drops
- [ ] Record evaluation results: recognition rate, false accepts, false rejects
- [ ] Add a liveness check and per-session attendance records

<!-- TODO(Mashiro): trim this to what you really plan to do. The first item isn't optional if the repo ever goes public. -->
