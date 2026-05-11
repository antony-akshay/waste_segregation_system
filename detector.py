import os
import cv2
import time
import numpy as np
import tensorflow as tf
import json

def load_class_names(base_dir):
    json_path = os.path.join(base_dir, 'class_indices.json')
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            class_indices = json.load(f)
            return {v: k.upper() for k, v in class_indices.items()}
    return {0: 'PAPER', 1: 'PLASTIC'}

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model.h5')

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}.")
        return

    print("Loading model... this might take a moment.")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")

    class_names = load_class_names(base_dir)

    cap = cv2.VideoCapture(2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("--- Real-time Detection Started ---")
    print("Press Q in the window to quit")
    print("-" * 35)

    last_inference_time = 0
    inference_interval = 1.0
    label = "Detecting..."
    confidence_text = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        current_time = time.time()

        if current_time - last_inference_time >= inference_interval:
            img_resized = cv2.resize(frame, (224, 224))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_normalized = img_rgb / 255.0
            img_expanded = np.expand_dims(img_normalized, axis=0)

            predictions = model.predict(img_expanded, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]
            label = class_names.get(predicted_class_idx, "UNKNOWN")
            confidence_text = f"{confidence * 100:.1f}%"

            print(f"  Detected: {label} ({confidence_text})")
            last_inference_time = current_time

        # Draw label on frame
        display_text = f"{label} - {confidence_text}"
        cv2.rectangle(frame, (0, 0), (400, 50), (0, 0, 0), -1)
        cv2.putText(frame, display_text, (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("Detector - Press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera released. Goodbye!")

if __name__ == "__main__":
    main()
