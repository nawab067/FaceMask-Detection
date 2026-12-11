"""
train_model.py
Simple standalone script to train the mask detection CNN from the terminal.
Run with: uv run python train_model.py
"""

import os
from mask_detection import find_model_path, train_new_model

if __name__ == "__main__":
    model_path = find_model_path()
    overwrite = False

    if os.path.exists(model_path):
        answer = input(f"Model already exists at {model_path}. Overwrite? (y/n): ").strip().lower()
        if answer != "y":
            print("Keeping existing model.")
            raise SystemExit(0)
        overwrite = True

    print("Starting CNN training on data/ ...")
    history = train_new_model(epochs=15, overwrite=overwrite)
    print("Training complete!")
    print(f"Saved model to: {model_path}")
    print(f"Final Train Accuracy: {history['accuracy'][-1] * 100:.2f}%")
    print(f"Final Validation Accuracy: {history['val_accuracy'][-1] * 100:.2f}%")
