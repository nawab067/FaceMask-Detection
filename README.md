# AI-Based Face Mask Detection & Smart Attendance Management System

An upgraded Computer Vision & Smart Attendance application built on top of an existing TensorFlow/Keras CNN face mask classifier (`mask_model.h5`), combined with OpenCV YuNet + SFace face recognition, non-blocking `pyttsx3` voice alerts, CSV attendance tracking, and a multi-page Streamlit dashboard.

## Features

- **Preserved Mask Classification Model (`mask_model.h5`)**
  - Uses the existing `150x150` RGB binary CNN (`with_mask` / `without_mask`, `sigmoid`, `binary_crossentropy`) without retraining or overwriting existing weights.
  - Detects faces first (OpenCV YuNet DNN with Haar Cascade fallback) and classifies **each cropped face ROI** rather than the full frame.
- **Real-Time Webcam Detection**
  - Red bounding box for `WITH MASK` and Green bounding box for `WITHOUT MASK`, with prediction confidence.
  - Start/Stop camera controls and clean webcam release on stop or page change.
- **Non-Blocking Voice Alert (`pyttsx3`)**
  - Announces `"Please remove your mask to mark your attendance."` with a configurable cooldown to avoid continuous repetition.
- **Face Recognition & Student Registration**
  - Separate from the mask CNN using OpenCV `FaceDetectorYN` (YuNet) and `FaceRecognizerSF` (SFace) 128-D embeddings.
  - Register students with multiple unmasked face photos (webcam capture or image upload), reject masked registration samples, and identify `"Unknown Person"` cleanly.
- **Automatic Daily Attendance (`attendance/attendance.csv`)**
  - Never marks attendance while a mask is worn or for an unknown person.
  - Automatically marks `Present` with date and check-in time once per student per day.
  - Supports `Present` and `Not Marked` statuses, search, date filtering, and CSV export.
- **Multi-Page Streamlit Dashboard**
  - **Dashboard**: KPIs, daily breakdown, check-in trends, and recent records.
  - **Live Detection**: Real-time camera feed, mask status, student identity, and attendance status.
  - **Student Management**: Register students, capture face samples, view and delete records.
  - **Attendance Records**: Search by ID/name, filter by date/status, and download CSV.
  - **Model Information**: Architecture summary, loading status, saved accuracy/loss graphs, and non-destructive validation evaluation.

## Project Structure

```text
FaceMask-Detection/
├── app.py                  # Streamlit multi-page UI
├── mask_detection.py       # Face ROI detection + TensorFlow mask CNN inference
├── face_recognition.py     # OpenCV YuNet + SFace 128-D embedding recognition
├── student_manager.py      # Student registration, face samples, and embeddings JSON
├── attendance_manager.py   # Daily attendance CSV management & dashboard analytics
├── voice_alert.py          # Non-blocking pyttsx3 TTS speaker with cooldown
├── main.py                 # Original standalone script (preserved)
├── mask_model.h5           # Existing trained CNN model (preserved)
├── accuracy_graph.jpg      # Existing training accuracy curve (preserved)
├── loss_graph.jpg          # Existing training loss curve (preserved)
├── models/                 # YuNet & SFace ONNX models (plus fallback model location)
├── data/                   # Training dataset (with_mask / without_mask)
├── students/               # Registered student images, metadata, and embeddings
├── attendance/             # attendance.csv and unknown visitor logs
├── assets/                 # Optional saved charts/assets
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Running the Application

Using `uv` (recommended):

```powershell
uv run streamlit run app.py
```

Or using the project virtual environment directly:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.
