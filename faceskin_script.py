import cv2

# Open a video file or capture from webcam
video_source = "C:/sem5/DL PROJECT/Real-TIme-Skin-Type-Detection-main/assets/face.mp4"  # Replace with 0 for webcam
cap = cv2.VideoCapture(video_source)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return faces
import numpy as np
from tensorflow.keras.models import load_model

# Load your pre-trained skin type classification model
model = load_model("C:/sem5/DL PROJECT/Real-TIme-Skin-Type-Detection-main/skin_type_classifier.h5")

def classify_skin_type(face_image):
    # Preprocess the face image for the model
    face_image = cv2.resize(face_image, (224, 224))  # Adjust size as per your model
    face_image = np.expand_dims(face_image, axis=0) / 255.0  # Normalize
    prediction = model.predict(face_image)
    return np.argmax(prediction)  # Assuming the model outputs class probabilities
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    faces = detect_face(frame)
    for (x, y, w, h) in faces:
        face_image = frame[y:y+h, x:x+w]
        skin_type = classify_skin_type(face_image)

        # Draw rectangle around the face and put skin type label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'Skin Type: {skin_type}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow('Video', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
