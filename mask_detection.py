"""
mask_detection.py
Loads the existing TensorFlow mask_model.h5 CNN and classifies detected face regions.
"""

import json
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")

IMAGE_SIZE = (150, 150)

# BGR colors used by OpenCV: Red for WITH MASK, Green for WITHOUT MASK
RED_BOX = (0, 0, 255)
GREEN_BOX = (0, 255, 0)


def find_model_path():
    """Find mask_model.h5 in models/ or the project root without overwriting it."""
    path1 = os.path.join(MODELS_DIR, "mask_model.h5")
    path2 = os.path.join(BASE_DIR, "mask_model.h5")
    if os.path.exists(path1):
        return path1
    if os.path.exists(path2):
        return path2
    return path1


def find_graph_paths():
    """Find saved accuracy and loss graph images if they exist."""
    acc = os.path.join(ASSETS_DIR, "accuracy_graph.jpg")
    if not os.path.exists(acc):
        acc = os.path.join(BASE_DIR, "accuracy_graph.jpg")

    loss = os.path.join(ASSETS_DIR, "loss_graph.jpg")
    if not os.path.exists(loss):
        loss = os.path.join(BASE_DIR, "loss_graph.jpg")

    return (
        acc if os.path.exists(acc) else None,
        loss if os.path.exists(loss) else None,
    )


def load_saved_history():
    """Load training accuracy/loss JSON if available."""
    if not os.path.exists(HISTORY_PATH):
        return None
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def train_new_model(epochs=15, overwrite=False, progress_callback=None):
    """Train the CNN using data/ and save mask_model.h5, history JSON, and graphs."""
    save_path = find_model_path()
    if os.path.exists(save_path) and not overwrite:
        raise FileExistsError("mask_model.h5 already exists! Enable overwrite to retrain.")

    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
    )

    train_data = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=32,
        class_mode="binary",
        subset="training",
    )

    val_data = datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=32,
        class_mode="binary",
        subset="validation",
    )

    # Same CNN architecture as main.py
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = []
    if progress_callback is not None:
        class ProgressCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress_callback(epoch + 1, epochs, logs or {})

        callbacks.append(ProgressCallback())

    history = model.fit(train_data, epochs=epochs, validation_data=val_data, callbacks=callbacks)
    model.save(save_path)

    # Save training history so Model Information page can display exact numbers
    history_data = {}
    for key, values in history.history.items():
        history_data[key] = [float(v) for v in values]
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=2)

    # Save accuracy and loss graphs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.legend()
    plt.title("Accuracy Graph")
    plt.savefig(os.path.join(ASSETS_DIR, "accuracy_graph.jpg"))
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.legend()
    plt.title("Loss Graph")
    plt.savefig(os.path.join(ASSETS_DIR, "loss_graph.jpg"))
    plt.close()

    return history_data


class MaskDetector:
    def __init__(self):
        self.model_path = find_model_path()
        self.model = None
        self.error_message = ""
        self.yunet = None
        self.haar = None

        self._load_face_detector()
        self._load_cnn_model()

    def _load_face_detector(self):
        """Use OpenCV YuNet face detector (works well with masks) or Haar Cascade fallback."""
        if os.path.exists(YUNET_PATH) and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.65, 0.3, 5000)
            except Exception:
                self.yunet = None

        haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(haar_path):
            self.haar = cv2.CascadeClassifier(haar_path)

    def _load_cnn_model(self):
        """Load the existing trained mask_model.h5 file."""
        if not os.path.exists(self.model_path):
            self.error_message = "mask_model.h5 not found."
            return

        try:
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        except Exception as e:
            self.error_message = f"Error loading model: {e}"
            self.model = None

    def is_loaded(self):
        return self.model is not None

    def detect_faces(self, frame):
        """Find face bounding boxes in a frame. Returns a list of (box, yunet_face_data)."""
        height, width = frame.shape[:2]
        faces_list = []

        if self.yunet is not None:
            self.yunet.setInputSize((width, height))
            _, detected = self.yunet.detect(frame)
            if detected is not None:
                for face in detected:
                    x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    x = max(0, x)
                    y = max(0, y)
                    w = min(width - x, w)
                    h = min(height - y, h)
                    if w >= 20 and h >= 20:
                        faces_list.append(((x, y, w, h), face))
        elif self.haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self.haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(45, 45))
            for (x, y, w, h) in rects:
                faces_list.append(((int(x), int(y), int(w), int(h)), None))

        # Put largest face first
        faces_list.sort(key=lambda item: item[0][2] * item[0][3], reverse=True)
        return faces_list

    def predict_frame(self, frame):
        """Detect faces and run the mask CNN on each cropped face region."""
        if self.model is None or frame is None:
            return []

        faces = self.detect_faces(frame)
        results = []
        height, width = frame.shape[:2]

        for box, face_data in faces:
            x, y, w, h = box

            # Add 10% padding around face for better mask classification
            pad_x = int(w * 0.1)
            pad_y = int(h * 0.1)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(width, x + w + pad_x)
            y2 = min(height, y + h + pad_y)

            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            # Convert OpenCV BGR to RGB because Keras ImageDataGenerator trained on RGB
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
            face_input = (face_resized / 255.0).reshape(1, 150, 150, 3)

            score = float(self.model.predict(face_input, verbose=0)[0][0])

            # Class 0 = with_mask (score <= 0.5), Class 1 = without_mask (score > 0.5)
            if score > 0.5:
                label = "WITHOUT MASK"
                confidence = score
                has_mask = False
            else:
                label = "WITH MASK"
                confidence = 1.0 - score
                has_mask = True

            results.append({
                "box": box,
                "label": label,
                "confidence": confidence,
                "has_mask": has_mask,
                "face_data": face_data,
            })

        return results

    def evaluate_on_dataset(self):
        """Evaluate the loaded model on the validation split without retraining."""
        if self.model is None or not os.path.exists(DATA_DIR):
            return None

        datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
        val_data = datagen.flow_from_directory(
            DATA_DIR,
            target_size=IMAGE_SIZE,
            batch_size=32,
            class_mode="binary",
            subset="validation",
            shuffle=False,
        )
        steps = min(len(val_data), 25)
        loss, acc = self.model.evaluate(val_data, steps=steps, verbose=0)
        return {"val_loss": float(loss), "val_accuracy": float(acc)}

    def get_summary_text(self):
        """Return model architecture summary as plain text."""
        if self.model is None:
            return ""
        lines = []
        self.model.summary(print_fn=lines.append)
        return "\n".join(lines)
