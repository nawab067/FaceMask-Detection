"""
face_recognition.py
Identifies unmasked faces using OpenCV YuNet (face detector) and SFace (face embeddings).
Kept separate from the TensorFlow mask classification model.
"""

import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")


class FaceRecognition:
    threshold = 0.40  # Minimum similarity score to accept a match
    detector = None
    recognizer = None
    error_message = ""

    @staticmethod
    def load():
        # Load face detector and face recognition ONNX models
        if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
            FaceRecognition.error_message = "Missing YuNet or SFace model inside models/ folder."
            return False

        try:
            FaceRecognition.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.65, 0.3, 5000)
            FaceRecognition.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
            FaceRecognition.error_message = ""
            return True
        except Exception as error:
            FaceRecognition.error_message = f"Could not load face recognition models: {error}"
            FaceRecognition.detector = None
            FaceRecognition.recognizer = None
            return False

    @staticmethod
    def is_loaded():
        return FaceRecognition.detector is not None and FaceRecognition.recognizer is not None

    @staticmethod
    def detect_largest_face(image):
        # Find the biggest face in the image
        if not FaceRecognition.is_loaded() or image is None:
            return None

        height, width = image.shape[:2]
        FaceRecognition.detector.setInputSize((width, height))
        _, faces = FaceRecognition.detector.detect(image)

        if faces is None or len(faces) == 0:
            return None
        return max(faces, key=lambda face: face[2] * face[3])

    @staticmethod
    def get_embedding(image, face_data=None):
        # Convert a face into 128 numbers (embedding) that describe the person's face
        if not FaceRecognition.is_loaded() or image is None:
            return None

        if face_data is None:
            face_data = FaceRecognition.detect_largest_face(image)
        if face_data is None:
            return None

        try:
            aligned_face = FaceRecognition.recognizer.alignCrop(image, face_data)
            vector = FaceRecognition.recognizer.feature(aligned_face).reshape(-1)
            length = np.linalg.norm(vector)
            if length == 0:
                return None
            return vector / length
        except Exception:
            return None

    @staticmethod
    def recognize_face(embedding, known_students):
        # Compare the live face embedding with all saved students
        if embedding is None or not known_students:
            return None, "Unknown Person", 0.0

        best_id = None
        best_name = "Unknown Person"
        best_score = 0.0

        for student_id, info in known_students.items():
            for saved_embedding in info["embeddings"]:
                # Cosine similarity between two normalized vectors
                score = float(np.dot(embedding, saved_embedding))
                if score > best_score:
                    best_score = score
                    best_id = student_id
                    best_name = info["name"]

        if best_id is not None and best_score >= FaceRecognition.threshold:
            return best_id, best_name, best_score

        return None, "Unknown Person", best_score

    @staticmethod
    def verify_student(embedding, saved_embeddings):
        """Verify if a live face matches one specific student's saved embeddings (2nd-step check)."""
        if embedding is None or not saved_embeddings:
            return False, 0.0

        best_score = 0.0
        for saved_emb in saved_embeddings:
            score = float(np.dot(embedding, saved_emb))
            if score > best_score:
                best_score = score

        is_match = best_score >= FaceRecognition.threshold
        return is_match, best_score
