import cv2
import dlib
import numpy as np
import time

# Initialize dlib's face detector and shape predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Start video capture
cap = cv2.VideoCapture(0)

# FPS measurement variables
prev_time = 0

def get_lip_opening(landmarks):
    upper_lip_indices = [62, 63, 64]
    lower_lip_indices = [66, 67, 65]
    vertical_distances = []

    for u, l in zip(upper_lip_indices, lower_lip_indices):
        upper_y = landmarks.part(u).y
        lower_y = landmarks.part(l).y
        vertical_distances.append(abs(lower_y - upper_y))

    return np.mean(vertical_distances)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to RGB for dlib detector (ensure dtype is uint8)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces on RGB frame
    faces = detector(rgb_frame)

    for face in faces:
        # Predict landmarks on RGB frame
        landmarks = predictor(rgb_frame, face)

        # Draw lips landmarks
        for n in range(48, 68):
            x = landmarks.part(n).x
            y = landmarks.part(n).y
            cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)

        lip_opening = get_lip_opening(landmarks)
        speaking_threshold = 8

        if lip_opening > speaking_threshold:
            text, color = "Speaking", (0, 255, 0)
        else:
            text, color = "Silent", (0, 0, 255)

        # Draw face rectangle
        cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), (255, 0, 0), 2)

        # Show status text
        cv2.putText(frame, f"{text} ({lip_opening:.1f}px)", (face.left(), face.top() - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # Display FPS on screen
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Dlib Lip Movement Detection with FPS (RGB)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()