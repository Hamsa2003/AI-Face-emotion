import cv2
from deepface import DeepFace
import csv
from datetime import datetime

# Open camera
cap = cv2.VideoCapture(0)

# Create CSV file (append mode)
file = open("emotion_log.csv", mode="a", newline="")
writer = csv.writer(file)

# Write header only once (optional)
writer.writerow(["Time", "Dominant Emotion", "Confidence"])

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        # Analyze emotion
        analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        emotions = analysis[0]['emotion']
        dominant_emotion = analysis[0]['dominant_emotion']
        confidence = emotions[dominant_emotion]

        # Save to CSV
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([now, dominant_emotion, round(confidence, 2)])

        # Draw rectangle
        h, w, _ = frame.shape
        box_w, box_h = 260, 300
        x = w // 2 - box_w // 2
        y = h // 2 - box_h // 2

        cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (255, 255, 255), 2)

        # Show dominant emotion
        cv2.putText(frame, f"{dominant_emotion} ({confidence:.1f}%)",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        # Show all emotion scores
        start_y = 90
        for emotion, score in emotions.items():
            text = f"{emotion}: {score:.1f}%"
            cv2.putText(frame, text,
                        (50, start_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1)
            start_y += 20

    except Exception as e:
        print("Error:", e)

    cv2.imshow("AI FACE EMOTION HUD", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
file.close()