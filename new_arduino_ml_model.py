import cv2
import time
import numpy as np
import tensorflow as tf
import os
import json
import serial

SERIAL_PORT = "/dev/ttyACM0"
BAUD_RATE = 9600

CONFIDENCE_LIMIT = 0.85
SEND_COOLDOWN = 2.5   # seconds between sending detections
METAL_IGNORE_TIME = 2.5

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
        print(f"Error: Model not found at {model_path}")
        return

    print("Connecting to Arduino...")
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
    time.sleep(2)
    print("Arduino connected.")

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded.")

    class_names = load_class_names(base_dir)

    cap = cv2.VideoCapture(2)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("--- Real-time Detection Started ---")
    print("Press Q to quit")

    last_inference_time = 0
    inference_interval = 1.0

    last_send_time = 0
    ignore_until = 0

    # For display
    predicted_label = "..."
    confidence = 0.0

    while True:
        # read Arduino messages
        if ser.in_waiting:
            msg = ser.readline().decode(errors="ignore").strip()

            if msg:
                print("Arduino:", msg)

            if msg == "METAL_DETECTED":
                ignore_until = time.time() + METAL_IGNORE_TIME
                print("Metal detected, skipping ML send temporarily.")

        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to capture frame.")
            break

        current_time = time.time()

        if current_time - last_inference_time >= inference_interval:
            last_inference_time = current_time

            img_resized = cv2.resize(frame, (224, 224))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_normalized = img_rgb / 255.0
            img_expanded = np.expand_dims(img_normalized, axis=0)

            predictions = model.predict(img_expanded, verbose=0)

            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]
            predicted_label = class_names.get(predicted_class_idx, "UNKNOWN")

            print(f"[{predicted_label}] - {confidence * 100:.1f}% confidence")

            if current_time < ignore_until:
                print("Skipped because metal was detected.")
            elif confidence >= CONFIDENCE_LIMIT and current_time - last_send_time >= SEND_COOLDOWN:
                if predicted_label == "PAPER":
                    ser.write(b"PAPER\n")
                    print("Sent to Arduino: PAPER")
                    last_send_time = current_time

                elif predicted_label == "PLASTIC":
                    ser.write(b"PLASTIC\n")
                    print("Sent to Arduino: PLASTIC")
                    last_send_time = current_time

        # ---------------- GUI DRAWING ---------------- #

        h, w, _ = frame.shape

        # Center box
        start_point = (int(w * 0.25), int(h * 0.25))
        end_point = (int(w * 0.75), int(h * 0.75))

        # Color by class
        if predicted_label == "PAPER":
            color = (255, 0, 0)  # Blue
        elif predicted_label == "PLASTIC":
            color = (0, 255, 0)  # Green
        else:
            color = (0, 0, 255)  # Red

        # Draw rectangle
        cv2.rectangle(frame, start_point, end_point, color, 2)

        # Label text
        label_text = f"{predicted_label}: {confidence*100:.1f}%"

        # Background for text (for readability)
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame,
                      (start_point[0], start_point[1] - text_h - 10),
                      (start_point[0] + text_w, start_point[1]),
                      color, -1)

        # Put text
        cv2.putText(frame, label_text,
                    (start_point[0], start_point[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # -------------------------------------------- #

        cv2.imshow("Detector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    ser.close()

if __name__ == "__main__":
    main()