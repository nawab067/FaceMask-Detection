"""
student_manager.py
Saves student details, unmasked face photos, and face embeddings inside the students/ folder.
"""

import json
import os
import shutil
from datetime import datetime
import cv2
import numpy as np

from face_recognition import FaceRecognition
from mask_detection import MaskDetector
from qr_manager import QRManager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class StudentManager:
    students_folder = os.path.join(BASE_DIR, "students")

    @staticmethod
    def _get_files():
        # Make sure students/ folder and JSON files exist
        os.makedirs(StudentManager.students_folder, exist_ok=True)
        info_file = os.path.join(StudentManager.students_folder, "students.json")
        emb_file = os.path.join(StudentManager.students_folder, "embeddings.json")

        if not os.path.exists(info_file):
            StudentManager._write_json(info_file, {})
        if not os.path.exists(emb_file):
            StudentManager._write_json(emb_file, {})
        return info_file, emb_file

    @staticmethod
    def _read_json(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @staticmethod
    def _write_json(path, data):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def _clean_folder_name(student_id):
        # Keep only letters, numbers, - and _ for safe folder names
        cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in student_id.strip())
        return cleaned or "student"

    @staticmethod
    def get_all_students():
        info_file, _ = StudentManager._get_files()
        data = StudentManager._read_json(info_file)
        students = list(data.values())
        students.sort(key=lambda item: item["student_id"])
        return students

    @staticmethod
    def get_total_students():
        info_file, _ = StudentManager._get_files()
        return len(StudentManager._read_json(info_file))

    @staticmethod
    def get_embeddings():
        # Return each student's name and saved face embeddings
        info_file, emb_file = StudentManager._get_files()
        students = StudentManager._read_json(info_file)
        embeddings = StudentManager._read_json(emb_file)

        known = {}
        for student_id, details in students.items():
            vectors = [np.array(v, dtype=np.float32) for v in embeddings.get(student_id, [])]
            if vectors:
                known[student_id] = {"name": details["name"], "embeddings": vectors}
        return known

    @staticmethod
    def get_image_path(relative_path):
        return os.path.join(StudentManager.students_folder, relative_path)

    @staticmethod
    def get_student(student_id):
        """Retrieve one student's profile and saved face embeddings by Student ID."""
        clean_id = str(student_id).strip()
        info_file, emb_file = StudentManager._get_files()
        students = StudentManager._read_json(info_file)

        matched_key = clean_id if clean_id in students else None
        if matched_key is None:
            for sid in students:
                if StudentManager._clean_folder_name(sid) == clean_id:
                    matched_key = sid
                    break
        if matched_key is None:
            return None

        embeddings = StudentManager._read_json(emb_file)
        vectors = [np.array(v, dtype=np.float32) for v in embeddings.get(matched_key, [])]
        return {
            "details": students[matched_key],
            "embeddings": vectors,
        }

    @staticmethod
    def ensure_qr_code(student_id, force_refresh=False):
        """Return the plain Student QR Code path, syncing with Supabase Storage if configured."""
        clean_id = str(student_id).strip()
        info_file, _ = StudentManager._get_files()
        students = StudentManager._read_json(info_file)
        if clean_id not in students:
            return None

        student = students[clean_id]
        qr_rel = student.get("qr_path")
        if not force_refresh and qr_rel and student.get("qr_version") == 8:
            qr_full = StudentManager.get_image_path(qr_rel)
            if os.path.exists(qr_full):
                return qr_full

        folder_name = student.get("folder_name", StudentManager._clean_folder_name(clean_id))
        qr_rel = os.path.join(folder_name, "qr_code.png")
        qr_full = StudentManager.get_image_path(qr_rel)

        qr_url = ""
        if QRManager.is_supabase_configured():
            first_photo = None
            if student.get("image_paths"):
                candidate = StudentManager.get_image_path(student["image_paths"][0])
                if os.path.exists(candidate):
                    first_photo = candidate
            expected_url = QRManager.get_supabase_card_url(clean_id)
            student["card_url"] = expected_url
            card_path = QRManager.save_scanned_card(student, photo_path=first_photo)
            ok_up, url_or_err = QRManager.upload_card_to_supabase(clean_id, card_path)
            if ok_up:
                qr_url = url_or_err
                student["card_url"] = qr_url

        QRManager.generate_qr(student, qr_full, qr_url=qr_url)

        student["qr_path"] = qr_rel
        student["qr_version"] = 8
        students[clean_id] = student
        StudentManager._write_json(info_file, students)
        return qr_full

    @staticmethod
    def register_student(student_id, name, images, overwrite=False):
        student_id = student_id.strip()
        name = name.strip()

        if not student_id:
            return False, "Please enter a Student ID."
        if not name:
            return False, "Please enter a Student Name."
        if not images:
            return False, "Please capture or upload at least one unmasked face image."
        if not FaceRecognition.is_loaded():
            return False, FaceRecognition.error_message or "Face recognition model is not loaded."

        info_file, emb_file = StudentManager._get_files()
        students = StudentManager._read_json(info_file)
        embeddings = StudentManager._read_json(emb_file)

        if student_id in students and not overwrite:
            return False, f"Student ID '{student_id}' already exists."

        folder_name = StudentManager._clean_folder_name(student_id)
        person_folder = os.path.join(StudentManager.students_folder, folder_name)
        if overwrite and os.path.exists(person_folder):
            shutil.rmtree(person_folder, ignore_errors=True)
        os.makedirs(person_folder, exist_ok=True)

        saved_vectors = []
        saved_photos = []
        masked_skipped = 0
        no_face_skipped = 0

        for img in images:
            if img is None or img.size == 0:
                continue

            # Reject photos if the student is wearing a mask
            if MaskDetector.is_loaded():
                preds = MaskDetector.predict_frame(img)
                if not preds:
                    no_face_skipped += 1
                    continue
                if preds[0]["has_mask"]:
                    masked_skipped += 1
                    continue
                face_data = preds[0]["face_data"]
            else:
                face_data = FaceRecognition.detect_largest_face(img)
                if face_data is None:
                    no_face_skipped += 1
                    continue

            vector = FaceRecognition.get_embedding(img, face_data=face_data)
            if vector is None:
                no_face_skipped += 1
                continue

            photo_name = f"sample_{len(saved_photos) + 1}.jpg"
            cv2.imwrite(os.path.join(person_folder, photo_name), img)
            saved_photos.append(os.path.join(folder_name, photo_name))
            saved_vectors.append(vector.tolist())

        if not saved_vectors:
            shutil.rmtree(person_folder, ignore_errors=True)
            reason = "No valid unmasked face was found."
            if masked_skipped > 0:
                reason += f" ({masked_skipped} photo(s) had a mask on.)"
            elif no_face_skipped > 0:
                reason += f" ({no_face_skipped} photo(s) had no clear face.)"
            return False, reason

        qr_rel_path = os.path.join(folder_name, "qr_code.png")
        student_record = {
            "student_id": student_id,
            "name": name,
            "folder_name": folder_name,
            "sample_count": len(saved_vectors),
            "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_paths": saved_photos,
            "qr_path": qr_rel_path,
            "qr_version": 8,
            "card_url": "",
        }

        qr_url = ""
        upload_note = ""
        if QRManager.is_supabase_configured():
            first_photo = StudentManager.get_image_path(saved_photos[0])
            student_record["card_url"] = QRManager.get_supabase_card_url(student_id)
            card_path = QRManager.save_scanned_card(student_record, photo_path=first_photo)
            ok_up, url_or_err = QRManager.upload_card_to_supabase(student_id, card_path)
            if ok_up:
                qr_url = url_or_err
                student_record["card_url"] = qr_url
                upload_note = " & uploaded card PNG to Supabase"
            else:
                student_record["card_url"] = ""
                upload_note = f" (Supabase upload skipped: {url_or_err})"

        QRManager.generate_qr(
            student_record,
            os.path.join(StudentManager.students_folder, qr_rel_path),
            qr_url=qr_url,
        )

        students[student_id] = student_record
        embeddings[student_id] = saved_vectors

        StudentManager._write_json(info_file, students)
        StudentManager._write_json(emb_file, embeddings)
        return True, f"Registered {name} ({student_id}) with {len(saved_vectors)} face sample(s){upload_note}."

    @staticmethod
    def delete_student(student_id):
        student_id = student_id.strip()
        info_file, emb_file = StudentManager._get_files()
        students = StudentManager._read_json(info_file)
        embeddings = StudentManager._read_json(emb_file)

        if student_id not in students:
            return False, f"Student ID '{student_id}' not found."

        folder_name = students[student_id].get("folder_name", StudentManager._clean_folder_name(student_id))
        person_folder = os.path.join(StudentManager.students_folder, folder_name)
        if os.path.exists(person_folder):
            shutil.rmtree(person_folder, ignore_errors=True)

        students.pop(student_id, None)
        embeddings.pop(student_id, None)

        StudentManager._write_json(info_file, students)
        StudentManager._write_json(emb_file, embeddings)
        return True, f"Deleted student '{student_id}'."
