"""
face_recognition.py
Separate face recognition module using OpenCV YuNet (detector) and SFace (128-D embeddings).
"""

import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")


class FaceRecognition:
    def __init__(self, threshold=0.40):
        self.threshold = threshold
        self.detector = None
        self.recognizer = None
        self.error_message = ""
        self._load_models()

    def _load_models(self):
        """Load YuNet and SFace ONNX models from models/ folder."""
        if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
            self.error_message = "YuNet or SFace model file missing in models/ folder."
            return

        try:
            self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.65, 0.3, 5000)
            self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        except Exception as e:
            self.error_message = f"Could not load face recognition models: {e}"
            self.detector = None
            self.recognizer = None

    def is_loaded(self):
        return self.detector is not None and self.recognizer is not None

    def detect_largest_face(self, image):
        """Detect the main face in a BGR image."""
        if not self.is_loaded() or image is None:
            return None

        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return None

        # Pick largest face by width * height
        return max(faces, key=lambda f: f[2] * f[3])

    def get_embedding(self, image, face_data=None):
        """Extract a normalized 128-D face embedding from an unmasked face."""
        if not self.is_loaded() or image is None:
            return None

        if face_data is None:
            face_data = self.detect_largest_face(image)
        if face_data is None:
            return None

        try:
            aligned = self.recognizer.alignCrop(image, face_data)
            embedding = self.recognizer.feature(aligned).reshape(-1)
            norm = np.linalg.norm(embedding)
            if norm == 0:
                return None
            return embedding / norm
        except Exception:
            return None

    def recognize_face(self, embedding, known_students, threshold=None):
        """
        Compare a face embedding against all registered students.
        Returns (student_id, student_name, similarity_score).
        If no student matches above threshold, returns (None, "Unknown Person", best_score).
        """
        if embedding is None or not known_students:
            return None, "Unknown Person", 0.0

        cutoff = self.threshold if threshold is None else threshold
        best_id = None
        best_name = "Unknown Person"
        best_score = -1.0

        for student_id, info in known_students.items():
            student_name = info["name"]
            for saved_emb in info["embeddings"]:
                score = float(np.dot(embedding, saved_emb))
                if score > best_score:
                    best_score = score
                    best_id = student_id
                    best_name = student_name

        best_score = max(0.0, best_score)
        if best_id is not None and best_score >= cutoff:
            return best_id, best_name, best_score

        return None, "Unknown Person", best_score
