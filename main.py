"""
app.py
Streamlit Frontend for AI-Based Face Mask Detection & Smart Attendance Management System.
Run with: streamlit run app.py
"""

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
from student_manager import StudentManager
from voice_alert import ALERT_MESSAGE, VoiceAlert

st.set_page_config(
    page_title="Face Mask & Smart Attendance System",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_mask_detector():
    return MaskDetector()


@st.cache_resource
def load_face_recognizer():
    return FaceRecognition()


@st.cache_resource
def load_voice_alert():
    return VoiceAlert(cooldown_seconds=6)


def open_camera(camera_index):
    """Open webcam safely on Windows (with standard fallback)."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def draw_box_and_label(frame, box, color, top_text, bottom_text=""):
    """Draw a bounding box and readable labels on the OpenCV frame."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Top label (Mask status + confidence)
    y_top = max(25, y - 10)
    cv2.putText(frame, top_text, (x, y_top), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Bottom label (Student Name / ID or Unknown Person)
    if bottom_text:
        y_bottom = min(frame.shape[0] - 10, y + h + 25)
        cv2.putText(frame, bottom_text, (x, y_bottom), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# ---------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------
def show_dashboard(student_manager, attendance_manager):
    st.title("Smart Attendance Dashboard")
    st.write("Overview of registered students, daily attendance, and unknown visitor detections.")

    selected_date = st.date_input("Select Date", value=datetime.now().date())
    date_str = selected_date.strftime("%Y-%m-%d")

    total_students = student_manager.get_total_students()
    stats = attendance_manager.get_stats(total_students, target_date=date_str)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Registered Students", stats["total_registered"])
    col2.metric("Total Present Students", stats["total_present"])
    col3.metric("Total Unknown Persons", stats["total_unknown"])
    col4.metric("Attendance Percentage", f"{stats['attendance_percentage']}%")

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Daily Attendance Breakdown")
        chart_df = pd.DataFrame({
            "Count": [stats["total_present"], stats["total_not_marked"], stats["total_unknown"]]
        }, index=["Present", "Not Marked", "Unknown Persons"])
        st.bar_chart(chart_df)

    with c2:
        st.subheader("Live Attendance Trend")
        all_df = stats["all_records"]
        if not all_df.empty:
            present_df = all_df[all_df["Attendance Status"] == STATUS_PRESENT]
            trend = present_df.groupby("Date")["Student ID"].nunique()
            if not trend.empty:
                st.line_chart(trend)
            else:
                st.info("No Present records yet.")
        else:
            st.info("No attendance records saved yet.")

    st.subheader("Recent Attendance Records")
    if stats["recent_records"].empty:
        st.info("No attendance records available yet.")
    else:
        st.dataframe(stats["recent_records"], width="stretch", hide_index=True)



def show_live_detection(mask_detector, face_recognizer, student_manager, attendance_manager, voice_alert):
    st.title("Live Face Mask Detection & Attendance")
    st.write("Start the webcam to detect face masks, play voice reminders, recognize students, and mark attendance.")

    if not mask_detector.is_loaded():
        st.error(f"Mask model not loaded: {mask_detector.error_message}")
        return

    if "camera_on" not in st.session_state:
        st.session_state["camera_on"] = False

    b1, b2, b3, b4 = st.columns([1, 1, 1, 1])
    if b1.button("Start Camera", type="primary", disabled=st.session_state["camera_on"], width="stretch"):
        st.session_state["camera_on"] = True
        st.rerun()

    if b2.button("Stop Camera", disabled=not st.session_state["camera_on"], width="stretch"):
        st.session_state["camera_on"] = False
        st.rerun()

    cam_index = b3.selectbox("Camera Index", [0, 1, 2], index=0)
    use_voice = b4.checkbox("Enable Voice Alert", value=True)

    video_col, status_col = st.columns([1.6, 1.0])
    video_box = video_col.empty()

    with status_col:
        mask_box = st.empty()
        voice_box = st.empty()
        student_box = st.empty()
        attendance_box = st.empty()

    if not st.session_state["camera_on"]:
        video_box.info("Click **Start Camera** to open the webcam.")
        return

    known_students = student_manager.get_embeddings()
    cap = open_camera(cam_index)

    if not cap.isOpened():
        st.session_state["camera_on"] = False
        video_box.error(f"Cannot open webcam {cam_index}. Make sure no other app is using it.")
        return

    try:
        while st.session_state.get("camera_on", False):
            ret, frame = cap.read()
            if not ret or frame is None:
                video_box.error("Failed to read frame from webcam.")
                st.session_state["camera_on"] = False
                break

            predictions = mask_detector.predict_frame(frame)

            if not predictions:
                mask_box.info("Mask Detection: No face detected")
                voice_box.empty()
                student_box.info("Student: -")
                attendance_box.info("Attendance Status: Waiting for face")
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
                    else:
                        # No mask -> recognize student with separate face recognition module
                        student_id, student_name, sim = None, "Unknown Person", 0.0
                        if face_recognizer.is_loaded():
                            emb = face_recognizer.get_embedding(frame, face_data=pred["face_data"])
                            student_id, student_name, sim = face_recognizer.recognize_face(emb, known_students)

                        if student_id is not None:
                            id_label = f"{student_name} ({student_id})"
                            att_res = attendance_manager.mark_attendance(student_id, student_name)
                            if i == 0:
                                first_student_text = f"{student_name} (ID: {student_id}) | Match: {sim * 100:.1f}%"
                                first_att_msg = att_res["message"]
                                first_att_type = "success"
                        else:
                            id_label = "Unknown Person"
                            attendance_manager.record_unknown_person(cooldown_seconds=8)
                            if i == 0:
                                first_student_text = "Unknown Person"
                                first_att_msg = "Unknown Person - Attendance Not Marked"
                                first_att_type = "warning"

                        draw_box_and_label(frame, box, GREEN_BOX, top_label, id_label)

                # Show warning text & speak alert if anyone is wearing a mask
                if any_masked:
                    cv2.putText(frame, ALERT_MESSAGE, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, RED_BOX, 2)
                    voice_box.warning(ALERT_MESSAGE)
                    if use_voice:
                        voice_alert.speak(ALERT_MESSAGE)
                else:
                    voice_box.empty()

                # Update right-side info panels
                first_conf = first_result["confidence"] * 100
                if first_result["has_mask"]:
                    mask_box.error(f"Mask Detection: {first_result['label']} ({first_conf:.1f}%)")
                else:
                    mask_box.success(f"Mask Detection: {first_result['label']} ({first_conf:.1f}%)")

                student_box.info(f"Student Info: {first_student_text}")

                if first_att_type == "success":
                    attendance_box.success(f"Attendance: {first_att_msg}")
                elif first_att_type == "warning":
                    attendance_box.warning(f"Attendance: {first_att_msg}")
                elif first_att_type == "error":
                    attendance_box.error(f"Attendance: {first_att_msg}")
                else:
                    attendance_box.info(f"Attendance: {first_att_msg}")

            # Convert BGR to RGB for Streamlit display
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_box.image(rgb_frame, channels="RGB", width="stretch")
            time.sleep(0.03)
    finally:
        # Always release webcam when stopped or switching pages
        cap.release()


# ---------------------------------------------------------
# Page 3: Student Management
# ---------------------------------------------------------
def show_student_management(mask_detector, face_recognizer, student_manager):
    st.title("Student Management")
    st.write("Register students with unmasked face photos and manage saved student records.")

    if "sample_photos" not in st.session_state:
        st.session_state["sample_photos"] = []

    tab1, tab2 = st.tabs(["Register Student", "Registered Students"])

    with tab1:
        left, right = st.columns(2)

        with left:
            student_id = st.text_input("Student ID", placeholder="e.g. 101")
            student_name = st.text_input("Student Name", placeholder="e.g. Ali Raza")
            overwrite = st.checkbox("Replace existing student if ID already exists")

            cam_idx = st.selectbox("Select Camera", [0, 1, 2], index=0, key="student_cam")
            c1, c2, c3 = st.columns(3)

            if c1.button("Capture 1 Photo", width="stretch"):
                cap = open_camera(cam_idx)
                if not cap.isOpened():
                    st.error("Could not open camera.")
                else:
                    try:
                        for _ in range(5):
                            cap.read()
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            st.session_state["sample_photos"].append(frame)
                            st.success("Captured 1 photo.")
                    finally:
                        cap.release()

            if c2.button("Capture 5 Photos", type="primary", width="stretch"):
                cap = open_camera(cam_idx)
                if not cap.isOpened():
                    st.error("Could not open camera.")
                else:
                    try:
                        for _ in range(5):
                            cap.read()
                        for _ in range(5):
                            ret, frame = cap.read()
                            if ret and frame is not None:
                                st.session_state["sample_photos"].append(frame)
                            time.sleep(0.3)
                        st.success("Captured 5 photos.")
                    finally:
                        cap.release()

            if c3.button("Clear Photos", width="stretch"):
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

                ok, message = student_manager.register_student(
                    student_id=student_id,
                    name=student_name,
                    images=all_images,
                    face_recognizer=face_recognizer,
                    mask_detector=mask_detector,
                    overwrite=overwrite,
                )
                if ok:
                    st.session_state["sample_photos"] = []
                    st.success(message)
                else:
                    st.error(message)

        with right:
            samples = st.session_state["sample_photos"]
            st.subheader(f"Captured Photos ({len(samples)})")
            if not samples:
                st.info("Capture 3 to 5 clear unmasked photos or upload images on the left.")
            else:
                cols = st.columns(3)
                for idx, img in enumerate(samples[:9]):
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    cols[idx % 3].image(rgb, caption=f"Photo {idx + 1}", width="stretch")

    with tab2:
        students = student_manager.get_all_students()
        st.subheader(f"Registered Students ({len(students)})")

        if not students:
            st.info("No students registered yet.")
        else:
            for student in students:
                with st.container(border=True):
                    col_img, col_txt, col_btn = st.columns([1, 3, 1])
                    with col_img:
                        if student["image_paths"]:
                            img_path = student_manager.get_image_path(student["image_paths"][0])
                            if os.path.exists(img_path):
                                st.image(img_path, width=90)
                    with col_txt:
                        st.write(f"**{student['name']}** (ID: `{student['student_id']}`)")
                        st.caption(f"Face Samples: {student['sample_count']} | Registered: {student['registered_at']}")
                    with col_btn:
                        if st.button("Delete", key=f"delete_{student['student_id']}", width="stretch"):
                            ok, msg = student_manager.delete_student(student["student_id"])
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)


# ---------------------------------------------------------
# Page 4: Attendance Records
# ---------------------------------------------------------
def show_attendance_records(student_manager, attendance_manager):
    st.title("Attendance Records")
    st.write("Search by student name or ID, filter by date, and export attendance to CSV.")

    full_df = attendance_manager.get_records()
    dates = sorted(set(full_df["Date"].tolist()) | {datetime.now().strftime("%Y-%m-%d")}, reverse=True)
    dates = [d for d in dates if d]

    c1, c2, c3 = st.columns([2, 1, 1])
    search_text = c1.text_input("Search by Student Name or ID", placeholder="Enter name or ID...")
    selected_date = c2.selectbox("Filter by Date", ["All Dates"] + dates)
    status_filter = c3.selectbox("Filter by Status", ["All", STATUS_PRESENT, STATUS_NOT_MARKED])

    show_not_marked = st.checkbox(
        "Include registered students with 'Not Marked' status for selected date",
        disabled=(selected_date == "All Dates"),
    )

    date_value = None if selected_date == "All Dates" else selected_date
    students = student_manager.get_all_students()

    filtered_df = attendance_manager.filter_records(
        search_text=search_text,
        target_date=date_value,
        status=status_filter,
        students=students,
        show_not_marked=show_not_marked,
    )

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
        load_mask_detector.clear()
        st.success("Model trained and saved successfully!")
        st.rerun()
    except Exception as e:
        st.error(f"Training failed: {e}")


# ---------------------------------------------------------
# Page 5: Model Information
# ---------------------------------------------------------
def show_model_info(mask_detector, face_recognizer):
    st.title("Model Information")
    st.write("Details about the preserved TensorFlow CNN mask model and training curves.")

    model_path = find_model_path()
    c1, c2, c3 = st.columns(3)
    c1.metric("Mask Model Status", "Loaded" if mask_detector.is_loaded() else "Not Found")
    c2.metric("Face Recognition", "Ready" if face_recognizer.is_loaded() else "Not Ready")
    size_text = f"{os.path.getsize(model_path) / (1024 * 1024):.1f} MB" if os.path.exists(model_path) else "N/A"
    c3.metric("Model File Size", size_text)

    st.subheader("Model Details")
    st.write(f"- **Model File:** `{model_path}`")
    st.write("- **Image Size:** `150 x 150` RGB")
    st.write("- **Classes:** `with_mask`, `without_mask`")
    st.write("- **Activation / Loss:** `sigmoid` / `binary_crossentropy`")

    if mask_detector.is_loaded():
        with st.expander("View CNN Architecture Summary"):
            st.code(mask_detector.get_summary_text(), language="text")

    history = load_saved_history()
    if history:
        st.subheader("Saved Training Accuracy & Loss")
        m1, m2 = st.columns(2)
        m1.metric("Final Training Accuracy", f"{history['accuracy'][-1] * 100:.2f}%")
        if "val_accuracy" in history:
            m2.metric("Final Validation Accuracy", f"{history['val_accuracy'][-1] * 100:.2f}%")

    if mask_detector.is_loaded() and os.path.exists(DATA_DIR):
        if st.button("Check Validation Accuracy on Dataset (No Retraining)"):
            with st.spinner("Evaluating existing model..."):
                metrics = mask_detector.evaluate_on_dataset()
            if metrics:
                st.success(
                    f"Validation Accuracy: {metrics['val_accuracy'] * 100:.2f}% | "
                    f"Validation Loss: {metrics['val_loss']:.4f}"
                )

    acc_graph, loss_graph = find_graph_paths()
    if acc_graph or loss_graph:
        st.subheader("Training Graphs")
        g1, g2 = st.columns(2)
        if acc_graph:
            g1.image(acc_graph, caption="Accuracy Graph", width="stretch")
        if loss_graph:
            g2.image(loss_graph, caption="Loss Graph", width="stretch")

    # Train if missing, or allow optional confirmed retraining
    if not os.path.exists(model_path):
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
# Main App & Sidebar Navigation
# ---------------------------------------------------------
def main():
    mask_detector = load_mask_detector()
    face_recognizer = load_face_recognizer()
    voice_alert = load_voice_alert()
    student_manager = StudentManager()
    attendance_manager = AttendanceManager()

    st.sidebar.title("Smart Attendance AI")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Live Detection",
            "Student Management",
            "Attendance Records",
            "Model Information",
        ],
    )

    # Stop camera automatically if user switches to another page
    if page != "Live Detection" and st.session_state.get("camera_on", False):
        st.session_state["camera_on"] = False

    st.sidebar.divider()
    st.sidebar.write("Mask Model:", "Ready" if mask_detector.is_loaded() else "Missing")
    st.sidebar.write("Face Recognition:", "Ready" if face_recognizer.is_loaded() else "Missing")
    st.sidebar.write("Registered Students:", student_manager.get_total_students())

    if page == "Dashboard":
        show_dashboard(student_manager, attendance_manager)
    elif page == "Live Detection":
        show_live_detection(mask_detector, face_recognizer, student_manager, attendance_manager, voice_alert)
    elif page == "Student Management":
        show_student_management(mask_detector, face_recognizer, student_manager)
    elif page == "Attendance Records":
        show_attendance_records(student_manager, attendance_manager)
    elif page == "Model Information":
        show_model_info(mask_detector, face_recognizer)



if __name__ == "__main__":
    main()
