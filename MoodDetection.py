import cv2

# Load Haar cascade models
face_cascade = cv2.CascadeClassifier(r"E:\~Projects\Mood Detection\haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(r"E:\~Projects\Mood Detection\haarcascade_eye.xml")
smile_cascade = cv2.CascadeClassifier(r"E:\~Projects\Mood Detection\haarcascade_smile.xml")

# Start webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:

        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # ROI (Region of Interest)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detect eyes
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)

        # Detect smile
        smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 20)

        # Draw eye rectangles
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex,ey), (ex+ew, ey+eh), (255,0,0), 2)

        # Draw smile rectangles
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color, (sx,sy), (sx+sw, sy+sh), (0,255,255), 2)

        # Mood detection logic
        mood = "Neutral"

        if len(eyes) == 0:
            mood = "Not looking"

        elif len(smiles) > 0:
            mood = "Happy"

        else:
            mood = "Neutral"

        # Display mood text
        cv2.putText(frame, mood, (x, y-10),
                    cv2.FONT_HERSHEY_COMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Smart Mood Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()