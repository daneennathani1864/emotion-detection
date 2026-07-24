import cv2
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: webcam could not be opened.")
    raise SystemExit

print("Webcam started. Press q to close.")

while True:
    success, frame = camera.read()
    

    if not success:
        print("Error: could not capture a frame.")
        break
    
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_detector.detectMultiScale(
    gray_frame,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(60, 60)
)
#face section
    for x, y, width, height in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2
        )

        face_image = gray_frame[
            y:y + height,
            x:x + width
        ]
        resized_face = cv2.resize(
        face_image,
        (42, 42)
        )
        normalized_face = resized_face / 255.0
        #batxch.height,width,channels
        model_input = normalized_face.reshape(1, 48, 48, 1)
        cv2.imshow("Cropped Face", resized_face)

    cv2.imshow("Webcam Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()