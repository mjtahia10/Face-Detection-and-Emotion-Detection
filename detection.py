import cv2
# Load cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_smile.xml'
)

# Emotion colors
emotion_colours = {
    "Happy": (0, 255, 0),
    "Sad": (255, 0, 0),
    "Neutral": (200, 200, 200)
}

# Camera
cap = cv2.VideoCapture(0)
prev_faces = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for i, (x, y, w, h) in enumerate(faces):
        roi_gray = gray[y:y+h, x:x+w]

        smiles = smile_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.8,
            minNeighbors=20
        )

        emotion = "Neutral"

        if len(smiles) > 0:
            emotion = "Happy"
        elif i < len(prev_faces):
            px, py, pw, ph = prev_faces[i]
            movement = abs(x - px) + abs(y - py)
            if movement < 5:
                emotion = "Sad"

        color = emotion_colours[emotion]

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    prev_faces = faces

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
