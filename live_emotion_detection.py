import cv2
import numpy as np
import tensorflow as tf


model = tf.keras.models.load_model(
    "models/emotion_model.keras"
)

class_names = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: webcam could not be opened.")
    raise SystemExit


while True:
    success, frame = camera.read()

    if not success:
        print("Error: could not capture frame.")
        break

    gray_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for x, y, width, height in faces:
        face_image = gray_frame[
            y:y + height,
            x:x + width
        ]

        resized_face = cv2.resize(
            face_image,
            (48, 48)
        )

        normalized_face = resized_face / 255.0

        model_input = normalized_face.reshape(
            1, 48, 48, 1
        )

        prediction = model.predict(
            model_input,
            verbose=0
        )

        emotion_index = np.argmax(
            prediction[0]
        )

        emotion = class_names[
            emotion_index
        ]

        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Live Emotion Detection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()