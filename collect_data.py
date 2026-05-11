import cv2
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    plastic_dir = os.path.join(base_dir, "data", "plastic")
    paper_dir = os.path.join(base_dir, "data", "paper")

    os.makedirs(plastic_dir, exist_ok=True)
    os.makedirs(paper_dir, exist_ok=True)

    # Initialize counts based on existing files
    plastic_count = len([f for f in os.listdir(plastic_dir) if f.endswith('.jpg')])
    paper_count = len([f for f in os.listdir(paper_dir) if f.endswith('.jpg')])

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("--- Data Collection Started ---")
    print("Press 'P' to save a PLASTIC image")
    print("Press 'A' to save a PAPER image")
    print("Press 'Q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Display counts on the frame for convenience
        cv2.putText(frame, f"Plastic: {plastic_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Paper: {paper_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Data Collection", frame)

        # Wait for key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('p') or key == ord('P'):
            filename = os.path.join(plastic_dir, f"plastic_{plastic_count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")
            plastic_count += 1
        elif key == ord('a') or key == ord('A'):
            filename = os.path.join(paper_dir, f"paper_{paper_count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")
            paper_count += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
