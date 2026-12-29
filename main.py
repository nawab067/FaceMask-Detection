"""
main.py
Streamlit Frontend for AI-Based Face Mask Detection & Smart Attendance Management System.
Run with: uv run streamlit run main.py
"""

import html
import os
import time
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from attendance_manager import AttendanceManager, STATUS_NOT_MARKED, STATUS_PRESENT
from face_recognition import FaceRecognition
from mask_detection import (
    DATA_DIR,
    GREEN_BOX,
    MaskDetector,
    RED_BOX,
    find_graph_paths,
    find_model_path,
    load_saved_history,
    train_new_model,
)
from qr_manager import QRManager
from student_manager import StudentManager
from voice_alert import ALERT_MESSAGE, VoiceAlert

st.set_page_config(
    page_title="Smart Attendance AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
    /* Deep midnight gradient background */
    .stApp {
        background: radial-gradient(circle at top right, #16233B 0%, #0B1120 48%, #070B14 100%);
        color: #F1F5F9;
    }

    /* Clean spacing */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #090F1E 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.14);
    }

    .brand-box {
        background: linear-gradient(135deg, rgba(6, 182, 212, 0.16), rgba(99, 102, 241, 0.18));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1rem 1.05rem;
        margin-bottom: 1rem;
    }
    .brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }

    /* Page header banner */
    .page-hero {
        background: linear-gradient(120deg, rgba(19, 28, 49, 0.95), rgba(30, 41, 59, 0.75));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-left: 5px solid #06B6D4;
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.25rem;
    }
    .page-hero h1 {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
    }
    .page-hero p {
        font-size: 0.92rem;
        color: #94A3B8;
        margin: 0;
    }

    /* Stat KPI cards */
    .stat-card {
        background: rgba(19, 28, 49, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid var(--accent, #06B6D4);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
    }
    .stat-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0.25rem 0;
        line-height: 1.15;
    }
    .stat-sub {
        font-size: 0.78rem;
        color: #CBD5E1;
        opacity: 0.8;
    }

    /* Primary gradient buttons */
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background: linear-gradient(135deg, #06B6D4 0%, #3B82F6 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 14px rgba(6, 182, 212, 0.3);
    }
    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover {
        filter: brightness(1.08);
    }
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        font-weight: 600;
    }

    /* Sidebar status pills */
    .status-pill {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.48rem 0.75rem;
        margin-bottom: 0.45rem;
        font-size: 0.84rem;
    }
    .pill-ok { color: #10B981; font-weight: 700; }
    .pill-warn { color: #F59E0B; font-weight: 700; }
    .pill-bad { color: #EF4444; font-weight: 700; }

    /* Styled bordered containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(19, 28, 49, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
    }
</style>
"""


def render_page_header(title, subtitle):
    """Show a clean styled hero banner at the top of each page."""
    st.markdown(
        f"""
        <div class="page-hero">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label, value, subtitle="", accent="#06B6D4"):
    """Show a modern KPI card with a colored accent border."""
    st.markdown(
        f"""
        <div class="stat-card" style="--accent: {accent};">
            <div class="stat-label">{html.escape(str(label))}</div>
            <div class="stat-value">{html.escape(str(value))}</div>
            <div class="stat-sub">{html.escape(str(subtitle))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_pill(label, status_text, state="ok"):
    """Show a compact system status row in the sidebar."""
    cls = {"ok": "pill-ok", "warn": "pill-warn", "bad": "pill-bad"}.get(state, "pill-ok")
    st.sidebar.markdown(
        f"""
        <div class="status-pill">
            <span>{html.escape(label)}</span>
            <span class="{cls}">{html.escape(str(status_text))}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def init_models():
    """Load TensorFlow mask model and OpenCV face recognition models once."""
    MaskDetector.load()
    FaceRecognition.load()
    return True


def release_camera():
    """Release any previously opened webcam stored in session state."""
    old_cap = st.session_state.pop("active_cap", None)
    if old_cap is not None:
        try:
            old_cap.release()
            time.sleep(0.15)
        except Exception:
            pass


def open_camera(camera_index):
    """Open webcam safely on Windows after releasing any older camera handle."""
    release_camera()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        st.session_state["active_cap"] = cap
    return cap


def draw_box_and_label(frame, box, color, top_text, bottom_text=""):
    """Draw a bounding box and readable labels on the OpenCV frame."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    y_top = max(25, y - 10)
    cv2.putText(frame, top_text, (x, y_top), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if bottom_text:
        y_bottom = min(frame.shape[0] - 10, y + h + 25)
        cv2.putText(frame, bottom_text, (x, y_bottom), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# ---------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------
def show_dashboard():
    render_page_header(
        "Smart Attendance Dashboard",
        "Real-time overview of registered students, daily attendance, and unknown visitor alerts.",
    )

    date_col, _ = st.columns([1.2, 2.8])
    with date_col:
        selected_date = st.date_input("Viewing Date", value=datetime.now().date())
    date_str = selected_date.strftime("%Y-%m-%d")

    total_students = StudentManager.get_total_students()
    stats = AttendanceManager.get_stats(total_students, target_date=date_str)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_stat_card("Registered Students", stats["total_registered"], "Enrolled with face & QR", "#06B6D4")
    with col2:
        render_stat_card("Present Today", stats["total_present"], f"Not Marked: {stats['total_not_marked']}", "#10B981")
    with col3:
        render_stat_card("Unknown Persons", stats["total_unknown"], f"Sightings on {date_str}", "#F59E0B")
    with col4:
        render_stat_card("Attendance Rate", f"{stats['attendance_percentage']}%", f"Summary for {date_str}", "#6366F1")

    st.write("")
    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.subheader("Daily Attendance Breakdown")
            chart_df = pd.DataFrame(
                {"Count": [stats["total_present"], stats["total_not_marked"], stats["total_unknown"]]},
                index=["Present", "Not Marked", "Unknown Persons"],
            )
            st.bar_chart(chart_df, color="#06B6D4")

    with c2:
        with st.container(border=True):
            st.subheader("Attendance Trend by Date")
            all_df = stats["all_records"]
            if not all_df.empty:
                present_df = all_df[all_df["Attendance Status"] == STATUS_PRESENT]
                trend = present_df.groupby("Date")["Student ID"].nunique()
                if not trend.empty:
                    st.line_chart(trend, color="#10B981")
                else:
                    st.info("No Present records yet.")
            else:
                st.info("No attendance records saved yet.")

    with st.container(border=True):
        st.subheader("Recent Attendance Records")
        if stats["recent_records"].empty:
            st.info("No attendance records available yet.")
        else:
            st.dataframe(stats["recent_records"], width="stretch", hide_index=True)


# ---------------------------------------------------------
# Page 2: Live Detection
# ---------------------------------------------------------
def show_live_detection():
    render_page_header(
        "Live Face Mask Detection & Attendance",
        "Detect masks in real time, trigger voice alerts, verify student identity, and mark daily attendance.",
    )

    if not MaskDetector.is_loaded():
        st.error(f"Mask model not loaded: {MaskDetector.error_message}")
        return

    if "camera_on" not in st.session_state:
        st.session_state["camera_on"] = False
    if "scanned_qr_id" not in st.session_state:
        st.session_state["scanned_qr_id"] = None
    if "scanned_card_path" not in st.session_state:
        st.session_state["scanned_card_path"] = None

    with st.container(border=True):
        mode = st.radio(
            "Verification Mode",
            ["Face Recognition Only", "QR Code + Face Verification"],
            horizontal=True,
            on_change=release_camera,
        )

        b1, b2, b3, b4 = st.columns([1.2, 1.2, 1, 1.2])
        if b1.button("Start Camera", type="primary", disabled=st.session_state["camera_on"], width="stretch"):
            st.session_state["camera_on"] = True
            st.rerun()

        if b2.button("Stop Camera", disabled=not st.session_state["camera_on"], width="stretch"):
            st.session_state["camera_on"] = False
            release_camera()
            st.rerun()

        cam_index = b3.selectbox("Camera Index", [0, 1, 2], index=0)
        use_voice = b4.checkbox("Enable Voice Alert", value=True)

        if mode == "QR Code + Face Verification":
            q1, q2 = st.columns([2.5, 1])
            with q1:
                qr_upload = st.file_uploader(
                    "Optional: Upload a Student QR Code image instead of holding it to the webcam",
                    type=["png", "jpg", "jpeg"],
                    key="qr_upload_live",
                )
                if qr_upload is not None:
                    qr_bytes = np.frombuffer(qr_upload.read(), np.uint8)
                    qr_img = cv2.imdecode(qr_bytes, cv2.IMREAD_COLOR)
                    qr_data, _ = QRManager.scan_qr(qr_img)
                    if qr_data and qr_data.get("student_id"):
                        st.session_state["scanned_qr_id"] = qr_data["student_id"]
                        qr_student = StudentManager.get_student(qr_data["student_id"])
                        if qr_student:
                            d = qr_student["details"]
                            photo = StudentManager.get_image_path(d["image_paths"][0]) if d.get("image_paths") else None
                            st.session_state["scanned_card_path"] = QRManager.save_scanned_card(d, photo_path=photo)
                    else:
                        st.warning("Could not read a QR code from the uploaded image.")
            with q2:
                st.write("")
                st.write("")
                if st.button("Reset Scanned QR", width="stretch"):
                    st.session_state["scanned_qr_id"] = None
                    st.session_state["scanned_card_path"] = None
                    st.rerun()

    video_col, status_col = st.columns([1.6, 1.0])
    with video_col:
        with st.container(border=True):
            st.subheader("Camera Feed")
            video_box = st.empty()

    with status_col:
        with st.container(border=True):
            st.subheader("Live Status")
            qr_box = st.empty()
            mask_box = st.empty()
            voice_box = st.empty()
            student_box = st.empty()
            attendance_box = st.empty()
            card_box = st.empty()

    if not st.session_state["camera_on"]:
        if mode == "QR Code + Face Verification" and st.session_state["scanned_qr_id"]:
            qr_student = StudentManager.get_student(st.session_state["scanned_qr_id"])
            if qr_student:
                d = qr_student["details"]
                _, today_msg = QRManager.get_today_attendance_status(d["student_id"])
                qr_box.info(f"QR Loaded: {d['name']} (ID: {d['student_id']}) | {today_msg}")
            card_path = st.session_state.get("scanned_card_path")
            if card_path and os.path.exists(card_path):
                card_box.image(card_path, caption="Saved Student PNG Card", width="stretch")
                with open(card_path, "rb") as card_file:
                    st.download_button(
                        "Download PNG Card (Save to Mobile)",
                        data=card_file.read(),
                        file_name=os.path.basename(card_path),
                        mime="image/png",
                        type="primary",
                    )
        video_box.info("Click **Start Camera** to open the webcam.")
        return

    known_students = StudentManager.get_embeddings()
    cap = open_camera(cam_index)

    if not cap.isOpened():
        st.session_state["camera_on"] = False
        release_camera()
        video_box.error(f"Cannot open webcam {cam_index}. Make sure no other app is using it.")
        return

    marked_today_cache = {}
    last_ui = {}

    def update_box(box_widget, key, level, text):
        if last_ui.get(key) == (level, text):
            return
        last_ui[key] = (level, text)
        if level == "empty":
            box_widget.empty()
        elif level == "success":
            box_widget.success(text)
        elif level == "warning":
            box_widget.warning(text)
        elif level == "error":
            box_widget.error(text)
        else:
            box_widget.info(text)

    try:
        while st.session_state.get("camera_on", False):
            ret, frame = cap.read()
            if not ret or frame is None:
                video_box.error("Failed to read frame from webcam.")
                st.session_state["camera_on"] = False
                break

            qr_student = None
            if mode == "QR Code + Face Verification":
                qr_data, qr_points = QRManager.scan_qr(frame)
                if qr_data and qr_data.get("student_id"):
                    scanned_id = qr_data["student_id"]
                    is_new_scan = (st.session_state.get("scanned_qr_id") != scanned_id)
                    st.session_state["scanned_qr_id"] = scanned_id
                    QRManager.draw_qr_box(frame, qr_points, f"QR: {scanned_id}")

                    if is_new_scan:
                        found = StudentManager.get_student(scanned_id)
                        if found:
                            d = found["details"]
                            photo = StudentManager.get_image_path(d["image_paths"][0]) if d.get("image_paths") else None
                            saved_card = QRManager.save_scanned_card(d, photo_path=photo)
                            st.session_state["scanned_card_path"] = saved_card
                            card_box.image(saved_card, caption=f"Saved PNG Card: {os.path.basename(saved_card)}", width="stretch")

                active_qr_id = st.session_state.get("scanned_qr_id")
                existing_card = st.session_state.get("scanned_card_path")
                if existing_card and os.path.exists(existing_card) and last_ui.get("card_shown") != existing_card:
                    card_box.image(existing_card, caption=f"Student Card PNG: {os.path.basename(existing_card)}", width="stretch")
                    last_ui["card_shown"] = existing_card

                if active_qr_id:
                    qr_student = StudentManager.get_student(active_qr_id)
                    if qr_student:
                        d = qr_student["details"]
                        is_yes, today_status = QRManager.get_today_attendance_status(d["student_id"])
                        update_box(
                            qr_box,
                            "qr",
                            "success" if is_yes else "info",
                            f"Step 1 (QR Record): {d['name']} (ID: {d['student_id']}) | {today_status}",
                        )
                    else:
                        update_box(qr_box, "qr", "error", f"Unknown QR Code ID: {active_qr_id}")
                else:
                    update_box(qr_box, "qr", "info", "Step 1: Show Student QR Code to the camera")
            else:
                update_box(qr_box, "qr", "empty", "")
                if last_ui.get("card_shown") is not None:
                    card_box.empty()
                    last_ui["card_shown"] = None

            predictions = MaskDetector.predict_frame(frame)

            if not predictions:
                update_box(mask_box, "mask", "info", "Mask Detection: No face detected")
                update_box(voice_box, "voice", "empty", "")
                update_box(student_box, "student", "info", "Student: -")
                update_box(attendance_box, "att", "info", "Attendance Status: Waiting for face")
            else:
                any_masked = False
                first_result = predictions[0]
                first_student_text = "-"
                first_att_msg = ""
                first_att_type = "info"

                for i, pred in enumerate(predictions):
                    box = pred["box"]
                    conf_pct = pred["confidence"] * 100
                    top_label = f"{pred['label']} ({conf_pct:.1f}%)"

                    if pred["has_mask"]:
                        any_masked = True
                        draw_box_and_label(frame, box, RED_BOX, top_label, "Remove mask")
                        if i == 0:
                            first_student_text = "Blocked until mask is removed"
                            first_att_msg = ALERT_MESSAGE
                            first_att_type = "error"
                    elif mode == "QR Code + Face Verification":
                        if qr_student is None:
                            draw_box_and_label(frame, box, GREEN_BOX, top_label, "Scan QR first")
                            if i == 0:
                                first_student_text = "Waiting for valid Student QR Code"
                                first_att_msg = "Step 1 needed: Please scan your QR Code first."
                                first_att_type = "info"
                        else:
                            d = qr_student["details"]
                            emb = FaceRecognition.get_embedding(frame, face_data=pred["face_data"])
                            verified, sim = FaceRecognition.verify_student(emb, qr_student["embeddings"])

                            if verified:
                                sid, sname = d["student_id"], d["name"]
                                id_label = f"VERIFIED: {sname} ({sid})"
                                if sid not in marked_today_cache:
                                    att_res = AttendanceManager.mark_attendance(sid, sname)
                                    marked_today_cache[sid] = att_res
                                    saved_card = QRManager.sync_student_card(
                                        d, students_folder=StudentManager.students_folder
                                    )
                                    st.session_state["scanned_card_path"] = saved_card
                                    card_box.image(saved_card, caption=f"Saved PNG Card: {os.path.basename(saved_card)}", width="stretch")
                                att_res = marked_today_cache[sid]
                                draw_box_and_label(frame, box, GREEN_BOX, top_label, id_label)
                                if i == 0:
                                    first_student_text = f"Step 2 Verified: {sname} (ID: {sid}) | Match: {sim * 100:.1f}%"
                                    first_att_msg = att_res["message"]
                                    first_att_type = "success"
                            else:
                                id_label = f"Face Mismatch (Not {d['name']})"
                                AttendanceManager.record_unknown_person(cooldown_seconds=8)
                                draw_box_and_label(frame, box, (0, 165, 255), top_label, id_label)
                                if i == 0:
                                    first_student_text = f"Mismatch (Match: {sim * 100:.1f}%)"
                                    first_att_msg = (
                                        f"Verification Failed: Face does not match QR ({d['name']}). Attendance Not Marked."
                                    )
                                    first_att_type = "warning"
                    else:
                        student_id, student_name, sim = None, "Unknown Person", 0.0
                        if FaceRecognition.is_loaded() and known_students:
                            emb = FaceRecognition.get_embedding(frame, face_data=pred["face_data"])
                            student_id, student_name, sim = FaceRecognition.recognize_face(emb, known_students)

                        if student_id is not None:
                            id_label = f"{student_name} ({student_id})"
                            if student_id not in marked_today_cache:
                                marked_today_cache[student_id] = AttendanceManager.mark_attendance(student_id, student_name)
                                matched_student = StudentManager.get_student(student_id)
                                if matched_student:
                                    QRManager.sync_student_card(
                                        matched_student["details"],
                                        students_folder=StudentManager.students_folder,
                                    )
                            att_res = marked_today_cache[student_id]
                            if i == 0:
                                first_student_text = f"{student_name} (ID: {student_id}) | Match: {sim * 100:.1f}%"
                                first_att_msg = att_res["message"]
                                first_att_type = "success"
                        else:
                            id_label = "Unknown Person"
                            AttendanceManager.record_unknown_person(cooldown_seconds=8)
                            if i == 0:
                                first_student_text = "Unknown Person"
                                first_att_msg = "Unknown Person - Attendance Not Marked"
                                first_att_type = "warning"

                        draw_box_and_label(frame, box, GREEN_BOX, top_label, id_label)

                if any_masked:
                    cv2.putText(frame, ALERT_MESSAGE, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, RED_BOX, 2)
                    update_box(voice_box, "voice", "warning", ALERT_MESSAGE)
                    if use_voice:
                        VoiceAlert.speak(ALERT_MESSAGE)
                else:
                    update_box(voice_box, "voice", "empty", "")

                first_conf = first_result["confidence"] * 100
                if first_result["has_mask"]:
                    update_box(mask_box, "mask", "error", f"Mask Detection: {first_result['label']} ({first_conf:.1f}%)")
                else:
                    update_box(mask_box, "mask", "success", f"Mask Detection: {first_result['label']} ({first_conf:.1f}%)")

                update_box(student_box, "student", "info", f"Student Info: {first_student_text}")
                update_box(attendance_box, "att", first_att_type, f"Attendance: {first_att_msg}")

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_box.image(rgb_frame, channels="RGB", width="stretch")
            time.sleep(0.05)
    finally:
        release_camera()


# ---------------------------------------------------------
# Page 3: Student Management
# ---------------------------------------------------------
def capture_photos_from_camera(camera_index, count):
    """Capture one or more photos from the selected webcam safely."""
    cap = open_camera(camera_index)
    if not cap.isOpened():
        st.error("Could not open camera.")
        return []

    photos = []
    try:
        for _ in range(5):
            cap.read()
        for _ in range(count):
            ret, frame = cap.read()
            if ret and frame is not None:
                photos.append(frame)
            if count > 1:
                time.sleep(0.3)
    finally:
        release_camera()
    return photos


def show_student_management():
    render_page_header(
        "Student Management",
        "Register students with unmasked face photos, generate QR codes, and manage enrolled profiles.",
    )

    if "sample_photos" not in st.session_state:
        st.session_state["sample_photos"] = []

    tab1, tab2 = st.tabs(["Register Student", "Registered Students"])

    with tab1:
        left, right = st.columns([1.05, 1.15])

        with left:
            with st.container(border=True):
                st.subheader("Student Information")
                student_id = st.text_input("Student ID", placeholder="e.g. 101")
                student_name = st.text_input("Student Name", placeholder="e.g. Ali Raza")
                overwrite = st.checkbox("Replace existing student if ID already exists")

                cam_idx = st.selectbox("Select Camera", [0, 1, 2], index=0, key="student_cam")
                c1, c2, c3 = st.columns(3)

                if c1.button("Capture 1", width="stretch"):
                    new_photos = capture_photos_from_camera(cam_idx, 1)
                    if new_photos:
                        st.session_state["sample_photos"].extend(new_photos)
                        st.success("Captured 1 photo.")

                if c2.button("Capture 5", type="primary", width="stretch"):
                    new_photos = capture_photos_from_camera(cam_idx, 5)
                    if new_photos:
                        st.session_state["sample_photos"].extend(new_photos)
                        st.success(f"Captured {len(new_photos)} photos.")

                if c3.button("Clear", width="stretch"):
                    st.session_state["sample_photos"] = []
                    st.rerun()

                uploaded = st.file_uploader(
                    "Or upload unmasked face images (JPG/PNG)",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )

                if st.button("Register Student", type="primary", width="stretch"):
                    all_images = list(st.session_state["sample_photos"])
                    if uploaded:
                        for file in uploaded:
                            file_bytes = np.frombuffer(file.read(), np.uint8)
                            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                            if img is not None:
                                all_images.append(img)

                    ok, message = StudentManager.register_student(
                        student_id=student_id,
                        name=student_name,
                        images=all_images,
                        overwrite=overwrite,
                    )
                    if ok:
                        st.session_state["sample_photos"] = []
                        st.session_state["last_qr_student"] = {
                            "id": student_id.strip(),
                            "name": student_name.strip(),
                            "qr_path": StudentManager.ensure_qr_code(student_id),
                        }
                        st.success(message)
                    else:
                        st.error(message)

        with right:
            with st.container(border=True):
                samples = st.session_state["sample_photos"]
                st.subheader(f"Captured Face Samples ({len(samples)})")
                if not samples:
                    st.info("Capture 3 to 5 clear unmasked photos or upload images on the left.")
                else:
                    cols = st.columns(3)
                    for idx, img in enumerate(samples[:9]):
                        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        cols[idx % 3].image(rgb, caption=f"Photo {idx + 1}", width="stretch")

                last_qr = st.session_state.get("last_qr_student")
                if last_qr and last_qr.get("qr_path") and os.path.exists(last_qr["qr_path"]):
                    st.divider()
                    st.subheader("Generated Student QR Code")
                    st.image(last_qr["qr_path"], caption=f"QR Code for {last_qr['name']} ({last_qr['id']})", width=220)
                    st_info = StudentManager.get_student(last_qr["id"])
                    if st_info and st_info["details"].get("card_url"):
                        st.caption(f"Supabase PNG URL: {st_info['details']['card_url']}")
                    with open(last_qr["qr_path"], "rb") as qr_file:
                        st.download_button(
                            label="Download QR Code",
                            data=qr_file.read(),
                            file_name=f"qr_{last_qr['id']}.png",
                            mime="image/png",
                            type="primary",
                        )

    with tab2:
        students = StudentManager.get_all_students()
        head_col, sync_col = st.columns([3, 1.3])
        head_col.subheader(f"Registered Students ({len(students)})")

        if QRManager.is_supabase_configured():
            if sync_col.button("Sync QR Cards to Supabase", type="primary", width="stretch"):
                for s in students:
                    StudentManager.ensure_qr_code(s["student_id"], force_refresh=True)
                st.success("Uploaded Student Card PNGs and updated QR codes with Supabase public URLs!")
                st.rerun()
        else:
            st.info(
                "Supabase Storage is not configured yet. Fill `SUPABASE_URL`, `SUPABASE_KEY`, and `SUPABASE_BUCKET` "
                "in `.env` so mobile QR scans open the Student Card PNG from your public Supabase bucket."
            )

        if not students:
            st.info("No students registered yet.")
        else:
            for student in students:
                qr_path = StudentManager.ensure_qr_code(student["student_id"])
                with st.container(border=True):
                    col_img, col_qr, col_txt, col_btn = st.columns([1, 1, 2.5, 1.2])
                    with col_img:
                        if student["image_paths"]:
                            img_path = StudentManager.get_image_path(student["image_paths"][0])
                            if os.path.exists(img_path):
                                st.image(img_path, width=90, caption="Face")
                    with col_qr:
                        if qr_path and os.path.exists(qr_path):
                            st.image(qr_path, width=95, caption="QR Code")
                    with col_txt:
                        _, today_status = QRManager.get_today_attendance_status(student["student_id"])
                        st.write(f"**{student['name']}** (`{student['student_id']}`)")
                        st.caption(f"Face Samples: {student['sample_count']} | Registered: {student['registered_at']}")
                        st.caption(today_status)
                        if student.get("card_url"):
                            st.caption(f"Supabase PNG: {student['card_url']}")
                    with col_btn:
                        if qr_path and os.path.exists(qr_path):
                            with open(qr_path, "rb") as qr_file:
                                st.download_button(
                                    "Download QR",
                                    data=qr_file.read(),
                                    file_name=f"qr_{student['student_id']}.png",
                                    mime="image/png",
                                    key=f"qr_{student['student_id']}",
                                    width="stretch",
                                )
                        if st.button("Delete", key=f"delete_{student['student_id']}", width="stretch"):
                            ok, msg = StudentManager.delete_student(student["student_id"])
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)


# ---------------------------------------------------------
# Page 4: Attendance Records
# ---------------------------------------------------------
def show_attendance_records():
    render_page_header(
        "Attendance Records",
        "Search by student name or ID, filter by date or status, and export records to CSV.",
    )

    full_df = AttendanceManager.get_records()
    dates = sorted(set(full_df["Date"].tolist()) | {datetime.now().strftime("%Y-%m-%d")}, reverse=True)
    dates = [d for d in dates if d]

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        search_text = c1.text_input("Search by Student Name or ID", placeholder="Enter name or ID...")
        selected_date = c2.selectbox("Filter by Date", ["All Dates"] + dates)
        status_filter = c3.selectbox("Filter by Status", ["All", STATUS_PRESENT, STATUS_NOT_MARKED])

        show_not_marked = st.checkbox(
            "Include registered students with 'Not Marked' status for selected date",
            disabled=(selected_date == "All Dates"),
        )

    date_value = None if selected_date == "All Dates" else selected_date
    students = StudentManager.get_all_students()

    filtered_df = AttendanceManager.filter_records(
        search_text=search_text,
        target_date=date_value,
        status=status_filter,
        students=students,
        show_not_marked=show_not_marked,
    )

    m1, m2, m3 = st.columns(3)
    present_cnt = int((filtered_df["Attendance Status"] == STATUS_PRESENT).sum()) if not filtered_df.empty else 0
    not_marked_cnt = int((filtered_df["Attendance Status"] == STATUS_NOT_MARKED).sum()) if not filtered_df.empty else 0
    with m1:
        render_stat_card("Matching Records", len(filtered_df), "Filtered rows", "#06B6D4")
    with m2:
        render_stat_card("Present", present_cnt, "Checked in", "#10B981")
    with m3:
        render_stat_card("Not Marked", not_marked_cnt, "Pending", "#F59E0B")

    st.write("")
    with st.container(border=True):
        if filtered_df.empty:
            st.info("No matching attendance records found.")
        else:
            st.dataframe(filtered_df, width="stretch", hide_index=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Attendance CSV",
            data=csv_bytes,
            file_name="attendance.csv",
            mime="text/csv",
            type="primary",
        )


def _run_training_with_progress(epochs, overwrite):
    """Run CNN training with a live Streamlit epoch progress bar."""
    progress_bar = st.progress(0, text="Starting training...")
    status_text = st.empty()

    def on_epoch_done(current_epoch, total_epochs, logs):
        progress_bar.progress(current_epoch / total_epochs, text=f"Epoch {current_epoch}/{total_epochs}")
        acc = logs.get("accuracy", 0.0) * 100
        val_acc = logs.get("val_accuracy", 0.0) * 100
        status_text.write(
            f"Epoch {current_epoch}/{total_epochs} — Train Acc: {acc:.2f}% | Val Acc: {val_acc:.2f}%"
        )

    try:
        train_new_model(epochs=epochs, overwrite=overwrite, progress_callback=on_epoch_done)
        init_models.clear()
        MaskDetector.load()
        st.success("Model trained and saved successfully!")
        st.rerun()
    except Exception as e:
        st.error(f"Training failed: {e}")


# ---------------------------------------------------------
# Page 5: Model Information
# ---------------------------------------------------------
def show_model_info():
    render_page_header(
        "Model Information",
        "Preserved TensorFlow/Keras CNN mask classifier metrics, architecture, and training curves.",
    )

    model_path = find_model_path()
    size_text = f"{os.path.getsize(model_path) / (1024 * 1024):.1f} MB" if os.path.exists(model_path) else "N/A"

    c1, c2, c3 = st.columns(3)
    with c1:
        render_stat_card(
            "Mask Model Status",
            "Loaded" if MaskDetector.is_loaded() else "Not Found",
            os.path.basename(model_path),
            "#10B981" if MaskDetector.is_loaded() else "#EF4444",
        )
    with c2:
        render_stat_card(
            "Face Recognition",
            "Ready" if FaceRecognition.is_loaded() else "Not Ready",
            "YuNet + SFace 128-D",
            "#06B6D4" if FaceRecognition.is_loaded() else "#EF4444",
        )
    with c3:
        render_stat_card("Model File Size", size_text, "Preserved weights", "#6366F1")

    st.write("")
    with st.container(border=True):
        st.subheader("CNN Configuration")
        st.write(f"- **Model File:** `{model_path}`")
        st.write("- **Image Size:** `150 x 150` RGB")
        st.write("- **Classes:** `with_mask`, `without_mask`")
        st.write("- **Activation / Loss:** `sigmoid` / `binary_crossentropy`")

        if MaskDetector.is_loaded():
            with st.expander("View CNN Architecture Summary"):
                st.code(MaskDetector.get_summary_text(), language="text")

    history = load_saved_history()
    if history:
        with st.container(border=True):
            st.subheader("Saved Training Accuracy & Loss")
            m1, m2 = st.columns(2)
            with m1:
                render_stat_card("Final Train Accuracy", f"{history['accuracy'][-1] * 100:.2f}%", "Training split", "#10B981")
            if "val_accuracy" in history:
                with m2:
                    render_stat_card("Final Val Accuracy", f"{history['val_accuracy'][-1] * 100:.2f}%", "Validation split", "#06B6D4")

    if MaskDetector.is_loaded() and os.path.exists(DATA_DIR):
        if st.button("Check Validation Accuracy on Dataset (No Retraining)", type="primary"):
            with st.spinner("Evaluating existing model..."):
                metrics = MaskDetector.evaluate_on_dataset()
            if metrics:
                st.success(
                    f"Validation Accuracy: {metrics['val_accuracy'] * 100:.2f}% | "
                    f"Validation Loss: {metrics['val_loss']:.4f}"
                )

    acc_graph, loss_graph = find_graph_paths()
    if acc_graph or loss_graph:
        with st.container(border=True):
            st.subheader("Training Curves")
            g1, g2 = st.columns(2)
            if acc_graph:
                g1.image(acc_graph, caption="Accuracy Graph", width="stretch")
            if loss_graph:
                g2.image(loss_graph, caption="Loss Graph", width="stretch")

    if not os.path.exists(model_path):
        with st.container(border=True):
            st.warning("`mask_model.h5` is missing. Train the CNN model using the `data/` folder below.")
            epochs = st.slider("Epochs", 5, 30, 15)
            if st.button("Train Model", type="primary"):
                _run_training_with_progress(epochs=epochs, overwrite=False)
    else:
        with st.expander("Retrain Model (Optional)"):
            st.info("An existing `mask_model.h5` is already loaded. Only retrain if you want to replace it.")
            confirm_retrain = st.checkbox("Yes, overwrite existing mask_model.h5")
            retrain_epochs = st.slider("Epochs", 5, 30, 15, key="retrain_epochs")
            if st.button("Retrain Model", disabled=not confirm_retrain):
                _run_training_with_progress(epochs=retrain_epochs, overwrite=True)


# ---------------------------------------------------------
# Page 3: Photo Mask Detection (Uploaded Image)
# ---------------------------------------------------------
def show_photo_mask_detection():
    render_page_header(
        "Photo Mask Detection",
        "Upload any photo to detect faces and check whether each person is wearing a mask or not.",
    )

    if not MaskDetector.is_loaded():
        st.error(f"Mask model not loaded: {MaskDetector.error_message}")
        return

    with st.container(border=True):
        uploaded_photo = st.file_uploader(
            "Upload a photo (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="photo_mask_uploader",
        )

    if uploaded_photo is None:
        st.info("Upload an image above to detect faces and classify **WITH MASK** or **WITHOUT MASK**.")
        return

    file_bytes = np.frombuffer(uploaded_photo.read(), np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not read the uploaded image. Please try another JPG or PNG file.")
        return

    annotated_bgr = image_bgr.copy()
    predictions = MaskDetector.predict_frame(image_bgr)
    known_students = StudentManager.get_embeddings()

    with_mask_count = sum(1 for p in predictions if p["has_mask"])
    without_mask_count = len(predictions) - with_mask_count

    c1, c2, c3 = st.columns(3)
    with c1:
        render_stat_card("Faces Detected", len(predictions), "Total faces found", "#06B6D4")
    with c2:
        render_stat_card("With Mask", with_mask_count, "Wearing a face mask", "#EF4444")
    with c3:
        render_stat_card("Without Mask", without_mask_count, "No mask detected", "#10B981")

    face_summaries = []
    for idx, pred in enumerate(predictions, start=1):
        box = pred["box"]
        conf_pct = pred["confidence"] * 100
        top_label = f"{pred['label']} ({conf_pct:.1f}%)"

        if pred["has_mask"]:
            draw_box_and_label(annotated_bgr, box, RED_BOX, top_label)
            face_summaries.append((idx, True, conf_pct, "Wearing Mask"))
        else:
            identity_text = "No Mask"
            if FaceRecognition.is_loaded() and known_students:
                emb = FaceRecognition.get_embedding(image_bgr, face_data=pred["face_data"])
                sid, sname, _ = FaceRecognition.recognize_face(emb, known_students)
                identity_text = f"{sname} ({sid})" if sid else "Unknown Person"
            draw_box_and_label(annotated_bgr, box, GREEN_BOX, top_label, identity_text)
            face_summaries.append((idx, False, conf_pct, identity_text))

    st.write("")
    col_orig, col_res = st.columns(2)
    with col_orig:
        with st.container(border=True):
            st.subheader("Original Photo")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")

    with col_res:
        with st.container(border=True):
            st.subheader("Detection Result")
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")

            ok_encode, png_buf = cv2.imencode(".png", annotated_bgr)
            if ok_encode:
                st.download_button(
                    label="Download Result Image (PNG)",
                    data=png_buf.tobytes(),
                    file_name="mask_detection_result.png",
                    mime="image/png",
                    type="primary",
                )

    with st.container(border=True):
        st.subheader("Per-Face Classification Details")
        if not face_summaries:
            st.warning("No face was detected in this photo. Try a clearer, front-facing image.")
        else:
            for idx, has_mask, conf_pct, detail in face_summaries:
                if has_mask:
                    st.error(f"Face #{idx}: **WITH MASK** ({conf_pct:.1f}% confidence) — {detail}")
                else:
                    st.success(f"Face #{idx}: **WITHOUT MASK** ({conf_pct:.1f}% confidence) — {detail}")


def show_mobile_card_page(student_id):
    """Display a clean Download button when opened via ?card= link."""
    render_page_header("Student ID Card", "Download your verified PNG student card below.")

    found = StudentManager.get_student(student_id)
    if not found:
        st.error(f"No registered student found for ID: {student_id}")
        if st.button("Open Full Dashboard"):
            st.query_params.clear()
            st.rerun()
        return

    d = found["details"]
    photo = StudentManager.get_image_path(d["image_paths"][0]) if d.get("image_paths") else None

    today = datetime.now().strftime("%Y-%m-%d")
    df = AttendanceManager.get_records()
    today_row = df[
        (df["Student ID"] == d["student_id"])
        & (df["Date"] == today)
        & (df["Attendance Status"] == STATUS_PRESENT)
    ]
    if not today_row.empty:
        status_label = f"Status: Present ({today_row.iloc[0]['Check-in Time']})"
    else:
        status_label = f"Status: Not Marked ({today})"

    card_path = QRManager.save_scanned_card(d, photo_path=photo, status_text=status_label)
    st.image(card_path, caption=f"{d['name']} ({d['student_id']})", width="stretch")
    with open(card_path, "rb") as card_file:
        downloaded = st.download_button(
            label="Download Student Card PNG",
            data=card_file.read(),
            file_name=f"student_{d['student_id']}.png",
            mime="image/png",
            type="primary",
            width="stretch",
        )
    if downloaded:
        st.success(f"Student data PNG saved successfully ({d['name']} - {d['student_id']})!")


# ---------------------------------------------------------
# Main App & Sidebar Navigation
# ---------------------------------------------------------
def main():
    st.markdown(APP_CSS, unsafe_allow_html=True)
    init_models()

    if "card" in st.query_params:
        show_mobile_card_page(st.query_params["card"])
        return

    st.sidebar.markdown(
        """
        <div class="brand-box">
            <div class="brand-title">🛡️ Smart Attendance AI</div>
            <div class="brand-sub">Mask Detection • Face & QR Verification</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Live Detection",
            "Photo Mask Detection",
            "Student Management",
            "Attendance Records",
            "Model Information",
        ],
        label_visibility="collapsed",
    )

    if page != "Live Detection" and st.session_state.get("camera_on", False):
        st.session_state["camera_on"] = False
        release_camera()

    st.sidebar.divider()
    st.sidebar.caption("SYSTEM STATUS")
    render_sidebar_pill(
        "Mask Model",
        "Ready" if MaskDetector.is_loaded() else "Missing",
        "ok" if MaskDetector.is_loaded() else "bad",
    )
    render_sidebar_pill(
        "Face Recognition",
        "Ready" if FaceRecognition.is_loaded() else "Missing",
        "ok" if FaceRecognition.is_loaded() else "bad",
    )
    render_sidebar_pill(
        "Supabase Cloud",
        "Connected" if QRManager.is_supabase_configured() else "Not Set",
        "ok" if QRManager.is_supabase_configured() else "warn",
    )
    render_sidebar_pill("Students", StudentManager.get_total_students(), "ok")

    if page == "Dashboard":
        show_dashboard()
    elif page == "Live Detection":
        show_live_detection()
    elif page == "Photo Mask Detection":
        show_photo_mask_detection()
    elif page == "Student Management":
        show_student_management()
    elif page == "Attendance Records":
        show_attendance_records()
    elif page == "Model Information":
        show_model_info()


if __name__ == "__main__":
    main()
