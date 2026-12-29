"""
mask_detection.py
Loads the TensorFlow mask_model.h5 CNN and classifies each detected face region.
"""

import json
import os
import cv2
import matplotlib
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")
IMAGE_SIZE = (150, 150)

# OpenCV uses BGR colors: Red = With Mask, Green = Without Mask
RED_BOX = (0, 0, 255)
GREEN_BOX = (0, 255, 0)


def find_model_path():
    # Check models/mask_model.h5 first, then root mask_model.h5
    in_models = os.path.join(MODELS_DIR, "mask_model.h5")
    in_root = os.path.join(BASE_DIR, "mask_model.h5")
    if os.path.exists(in_models):
        return in_models
    if os.path.exists(in_root):
        return in_root
    return in_models


def find_graph_paths():
    # Locate saved accuracy and loss curve images
    acc = os.path.join(ASSETS_DIR, "accuracy_graph.jpg")
    if not os.path.exists(acc):
        acc = os.path.join(BASE_DIR, "accuracy_graph.jpg")

    loss = os.path.join(ASSETS_DIR, "loss_graph.jpg")
    if not os.path.exists(loss):
        loss = os.path.join(BASE_DIR, "loss_graph.jpg")

    return (acc if os.path.exists(acc) else None, loss if os.path.exists(loss) else None)


def load_saved_history():
    # Load saved accuracy/loss values from training_history.json if present
    if not os.path.exists(HISTORY_PATH):
        return None
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_training_plots(history_dict):
    # Save accuracy and loss charts into assets/
    plt.figure()
    plt.plot(history_dict["accuracy"], label="Train Accuracy")
    plt.plot(history_dict["val_accuracy"], label="Validation Accuracy")
    plt.legend()
    plt.title("Accuracy Graph")
    plt.savefig(os.path.join(ASSETS_DIR, "accuracy_graph.jpg"))
    plt.close()

    plt.figure()
    plt.plot(history_dict["loss"], label="Train Loss")
    plt.plot(history_dict["val_loss"], label="Validation Loss")
    plt.legend()
    plt.title("Loss Graph")
    plt.savefig(os.path.join(ASSETS_DIR, "loss_graph.jpg"))
    plt.close()


def train_new_model(epochs=15, overwrite=False, progress_callback=None):
    # Train the 150x150 binary CNN on data/ only when needed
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
        DATA_DIR, target_size=IMAGE_SIZE, batch_size=32, class_mode="binary", subset="training"
    )
    val_data = datagen.flow_from_directory(
        DATA_DIR, target_size=IMAGE_SIZE, batch_size=32, class_mode="binary", subset="validation"
    )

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
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    callbacks = []
    if progress_callback is not None:
        class EpochWatcher(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress_callback(epoch + 1, epochs, logs or {})

        callbacks.append(EpochWatcher())

    history = model.fit(train_data, epochs=epochs, validation_data=val_data, callbacks=callbacks)
    model.save(save_path)

    history_data = {key: [float(v) for v in vals] for key, vals in history.history.items()}
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=2)

    _save_training_plots(history_data)
    return history_data


class MaskDetector:
    model_path = find_model_path()
    model = None
    error_message = ""
    yunet = None
    haar = None

    @staticmethod
    def load():
        # Load face detector (YuNet + Haar fallback) and existing mask_model.h5
        MaskDetector.model_path = find_model_path()
        MaskDetector.error_message = ""

        if os.path.exists(YUNET_PATH) and hasattr(cv2, "FaceDetectorYN"):
            try:
                MaskDetector.yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.65, 0.3, 5000)
            except Exception:
                MaskDetector.yunet = None

        haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(haar_path):
            MaskDetector.haar = cv2.CascadeClassifier(haar_path)

        if not os.path.exists(MaskDetector.model_path):
            MaskDetector.error_message = "mask_model.h5 not found."
            MaskDetector.model = None
            return False

        try:
            MaskDetector.model = tf.keras.models.load_model(MaskDetector.model_path, compile=False)
            MaskDetector.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
            return True
        except Exception as error:
            MaskDetector.error_message = f"Error loading model: {error}"
            MaskDetector.model = None
            return False

    @staticmethod
    def is_loaded():
        return MaskDetector.model is not None

    @staticmethod
    def detect_faces(frame):
        # Find face bounding boxes in the camera frame
        height, width = frame.shape[:2]
        found_faces = []

        if MaskDetector.yunet is not None:
            MaskDetector.yunet.setInputSize((width, height))
            _, detected = MaskDetector.yunet.detect(frame)
            if detected is not None:
                for face in detected:
                    x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    x, y = max(0, x), max(0, y)
                    w, h = min(width - x, w), min(height - y, h)
                    if w >= 20 and h >= 20:
                        found_faces.append(((x, y, w, h), face))
        elif MaskDetector.haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for (x, y, w, h) in MaskDetector.haar.detectMultiScale(gray, 1.15, 5, minSize=(45, 45)):
                found_faces.append(((int(x), int(y), int(w), int(h)), None))

        found_faces.sort(key=lambda item: item[0][2] * item[0][3], reverse=True)
        return found_faces

    @staticmethod
    def predict_frame(frame):
        # Crop each detected face and classify it with mask_model.h5
        if MaskDetector.model is None or frame is None:
            return []

        results = []
        height, width = frame.shape[:2]

        for box, face_data in MaskDetector.detect_faces(frame):
            x, y, w, h = box
            pad_x, pad_y = int(w * 0.1), int(h * 0.1)

            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(width, x + w + pad_x), min(height, y + h + pad_y)
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            # Convert BGR (OpenCV) to RGB (Keras training format) and normalize to 0..1
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
            face_input = (face_resized.astype("float32") / 255.0).reshape(1, 150, 150, 3)

            score = float(MaskDetector.model(face_input, training=False).numpy()[0][0])

            # Output > 0.5 means without_mask, <= 0.5 means with_mask
            if score > 0.5:
                label, confidence, has_mask = "WITHOUT MASK", score, False
            else:
                label, confidence, has_mask = "WITH MASK", 1.0 - score, True

            results.append({
                "box": box,
                "label": label,
                "confidence": confidence,
                "has_mask": has_mask,
                "face_data": face_data,
            })

        return results

    @staticmethod
    def evaluate_on_dataset():
        # Check model accuracy on the validation split without retraining
        if MaskDetector.model is None or not os.path.exists(DATA_DIR):
            return None

        datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
        val_data = datagen.flow_from_directory(
            DATA_DIR, target_size=IMAGE_SIZE, batch_size=32, class_mode="binary", subset="validation", shuffle=False
        )
        loss, acc = MaskDetector.model.evaluate(val_data, steps=min(len(val_data), 25), verbose=0)
        return {"val_loss": float(loss), "val_accuracy": float(acc)}

    @staticmethod
    def get_summary_text():
        if MaskDetector.model is None:
            return ""
        lines = []
        MaskDetector.model.summary(print_fn=lines.append)
        return "\n".join(lines)
