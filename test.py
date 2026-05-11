import time
import numpy as np
import tensorflow as tf
import cv2
import os
import json


def load_class_names(base_dir):
    """Load class mapping from class_indices.json, or fallback to alphabetical."""
    json_path = os.path.join(base_dir, 'class_indices.json')
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            class_indices = json.load(f)
            # Invert dictionary to map index -> class_name and uppercase
            return {v: k.upper() for k, v in class_indices.items()}
    # Fallback to default alphabetical order from ImageDataGenerator
    return {0: 'PAPER', 1: 'PLASTIC'}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model.h5')

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please run train.py first.")
        return

    print("Loading model... this might take a moment.")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")

    class_names = load_class_names(base_dir)

    # --- Camera setup ---
    cap = cv2.VideoCapture(1)

    # Reduce V4L2 buffer to 1 frame to prevent VIDIOC_QBUF overflow
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("Error: Could not open webcam at index 1. Trying index 0...")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print("Error: Could not open any webcam.")
            return

    print(f"Camera backend: {cap.getBackendName()}")
    print(f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    print("\n--- Real-time Detection Started ---")
    print("Press 'Q' in the window to quit\n")

    last_inference_time = 0
    inference_interval = 1.0  # seconds
    predicted_label = "Waiting..."
    confidence = 0.0

    while True:
        ret, frame = cap.read()

        # Soft retry on frame failure instead of crashing
        if not ret:
            print("Warning: Failed to capture frame, retrying...")
            time.sleep(0.1)
            continue

        current_time = time.time()

        # --- Inference block ---
        if current_time - last_inference_time >= inference_interval:

            # Drain stale frames from the V4L2 buffer that piled up
            # during the previous model.predict() call (non-blocking grab)
            for _ in range(4):
                cap.grab()

            # Now read one fresh frame for inference
            ret, fresh_frame = cap.read()
            if not ret:
                print("Warning: Could not grab fresh frame for inference, skipping.")
                last_inference_time = current_time
            else:
                frame = fresh_frame  # use the fresh frame for display too

                # Preprocess for model
                img_resized = cv2.resize(frame, (224, 224))

                # OpenCV captures BGR; model trained on RGB via ImageDataGenerator
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

                # Normalize to [0, 1] matching rescale=1./255 in ImageDataGenerator
                img_normalized = img_rgb / 255.0

                # Add batch dimension: (1, 224, 224, 3)
                img_expanded = np.expand_dims(img_normalized, axis=0)

                # Run inference
                predictions = model.predict(img_expanded, verbose=0)
                predicted_class_idx = np.argmax(predictions[0])
                confidence = predictions[0][predicted_class_idx]
                predicted_label = class_names.get(predicted_class_idx, "UNKNOWN")

                print(f"[{predicted_label}] - {confidence * 100:.1f}% confidence")

            last_inference_time = current_time

        # --- Overlay label on frame ---
        display_text = f"[{predicted_label}] {confidence * 100:.1f}%"
        cv2.putText(
            frame,
            display_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("Waste Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
