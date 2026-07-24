import cv2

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

    cv2.imshow("Webcam Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()