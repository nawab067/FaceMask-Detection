"""
student_manager.py
Handles registering students, saving unmasked face photos, storing embeddings, and deleting records.
"""

import json
import os
import shutil
from datetime import datetime
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STUDENTS_DIR = os.path.join(BASE_DIR, "students")


class StudentManager:
    def __init__(self, students_dir=DEFAULT_STUDENTS_DIR):
        self.students_dir = students_dir
        self.metadata_file = os.path.join(self.students_dir, "students.json")
        self.embeddings_file = os.path.join(self.students_dir, "embeddings.json")

        os.makedirs(self.students_dir, exist_ok=True)
        if not os.path.exists(self.metadata_file):
            self._save_json(self.metadata_file, {})
        if not os.path.exists(self.embeddings_file):
            self._save_json(self.embeddings_file, {})

    def _load_json(self, path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_json(self, path, data):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _safe_folder_name(self, student_id):
        """Replace unsafe characters so student_id can be used as a folder name."""
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in student_id.strip())
        return safe or "student"

    def get_all_students(self):
        """Return a list of all registered student dictionaries."""
        data = self._load_json(self.metadata_file)
        students = list(data.values())
        students.sort(key=lambda s: s["student_id"])
        return students

    def get_total_students(self):
        return len(self._load_json(self.metadata_file))

    def get_embeddings(self):
        """Return {student_id: {'name': str, 'embeddings': [np.array, ...]}}."""
        metadata = self._load_json(self.metadata_file)
        raw_embeddings = self._load_json(self.embeddings_file)

        known_students = {}
        for student_id, info in metadata.items():
            vectors = [np.array(v, dtype=np.float32) for v in raw_embeddings.get(student_id, [])]
            if vectors:
                known_students[student_id] = {
                    "name": info["name"],
                    "embeddings": vectors,
                }
        return known_students

    def get_image_path(self, relative_path):
        """Convert stored relative path into full file path."""
        return os.path.join(self.students_dir, relative_path)

    def register_student(self, student_id, name, images, face_recognizer, mask_detector=None, overwrite=False):
        """Save unmasked face photos and embeddings for a student."""
        student_id = student_id.strip()
        name = name.strip()

        if not student_id:
            return False, "Please enter a Student ID."
        if not name:
            return False, "Please enter a Student Name."
        if not images:
            return False, "Please capture or upload at least one unmasked face image."
        if not face_recognizer.is_loaded():
            return False, face_recognizer.error_message or "Face recognition model is not loaded."

        metadata = self._load_json(self.metadata_file)
        embeddings_data = self._load_json(self.embeddings_file)

        if student_id in metadata and not overwrite:
            return False, f"Student ID '{student_id}' already exists."

        folder_name = self._safe_folder_name(student_id)
        student_folder = os.path.join(self.students_dir, folder_name)
        if overwrite and os.path.exists(student_folder):
            shutil.rmtree(student_folder, ignore_errors=True)
        os.makedirs(student_folder, exist_ok=True)

        saved_embeddings = []
        saved_images = []
        masked_count = 0
        no_face_count = 0

        for img in images:
            if img is None or img.size == 0:
                continue

            # Reject images where the student is still wearing a mask
            if mask_detector is not None and mask_detector.is_loaded():
                preds = mask_detector.predict_frame(img)
                if not preds:
                    no_face_count += 1
                    continue
                if preds[0]["has_mask"]:
                    masked_count += 1
                    continue
                face_data = preds[0]["face_data"]
            else:
                face_data = face_recognizer.detect_largest_face(img)
                if face_data is None:
                    no_face_count += 1
                    continue

            embedding = face_recognizer.get_embedding(img, face_data=face_data)
            if embedding is None:
                no_face_count += 1
                continue

            filename = f"sample_{len(saved_images) + 1}.jpg"
            full_path = os.path.join(student_folder, filename)
            cv2.imwrite(full_path, img)

            saved_images.append(os.path.join(folder_name, filename))
            saved_embeddings.append(embedding.tolist())

        if not saved_embeddings:
            shutil.rmtree(student_folder, ignore_errors=True)
            msg = "No valid unmasked face was found."
            if masked_count > 0:
                msg += f" ({masked_count} photo(s) had a mask on.)"
            elif no_face_count > 0:
                msg += f" ({no_face_count} photo(s) had no clear face.)"
            return False, msg

        metadata[student_id] = {
            "student_id": student_id,
            "name": name,
            "folder_name": folder_name,
            "sample_count": len(saved_embeddings),
            "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_paths": saved_images,
        }
        embeddings_data[student_id] = saved_embeddings

        self._save_json(self.metadata_file, metadata)
        self._save_json(self.embeddings_file, embeddings_data)

        return True, f"Registered {name} ({student_id}) with {len(saved_embeddings)} face sample(s)."

    def delete_student(self, student_id):
        """Delete a student's images, metadata, and face embeddings."""
        student_id = student_id.strip()
        metadata = self._load_json(self.metadata_file)
        embeddings_data = self._load_json(self.embeddings_file)

        if student_id not in metadata:
            return False, f"Student ID '{student_id}' not found."

        folder_name = metadata[student_id].get("folder_name", self._safe_folder_name(student_id))
        student_folder = os.path.join(self.students_dir, folder_name)
        if os.path.exists(student_folder):
            shutil.rmtree(student_folder, ignore_errors=True)

        metadata.pop(student_id, None)
        embeddings_data.pop(student_id, None)

        self._save_json(self.metadata_file, metadata)
        self._save_json(self.embeddings_file, embeddings_data)
        return True, f"Deleted student '{student_id}'."
