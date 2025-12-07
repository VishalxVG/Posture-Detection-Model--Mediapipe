import cv2
import mediapipe as mp
import numpy as np
import time

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Set webcam resolution (example: 1280x720)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# --- VARIABLES ---
target_ratio = None  # Stores the perfect ratio (Neck / Shoulders)
status = "Waiting..."
color = (255, 0, 0)  # Blue

# Timer Variables
bad_posture_start_time = None
trigger_duration = 5  # Seconds before alert triggers
is_slouching = False  # Actual alert state


def calculate_distance(point1, point2):
    return np.sqrt((point2[0] - point1[0]) ** 2 + (point2[1] - point1[1]) ** 2)


with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Get frame dimensions for drawing
        h, w, _ = image.shape

        try:
            landmarks = results.pose_landmarks.landmark

            # --- 1. GET COORDINATES ---
            nose = [
                landmarks[mp_pose.PoseLandmark.NOSE.value].x,
                landmarks[mp_pose.PoseLandmark.NOSE.value].y,
            ]

            left_shoulder = [
                landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y,
            ]

            right_shoulder = [
                landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y,
            ]

            # Midpoint of shoulders
            shoulder_midpoint = [
                (left_shoulder[0] + right_shoulder[0]) / 2,
                (left_shoulder[1] + right_shoulder[1]) / 2,
            ]

            # --- 2. CALCULATE RATIO (Normalization) ---
            # A: Distance of neck (Vertical-ish)
            neck_dist = calculate_distance(nose, shoulder_midpoint)

            # B: Distance of shoulders (Horizontal)
            shoulder_width = calculate_distance(left_shoulder, right_shoulder)

            # C: The Ratio (This is depth-independent!)
            current_ratio = neck_dist / shoulder_width

            # --- 3. POSTURE LOGIC ---
            if target_ratio is None:
                status = "Press 'C' to Calibrate"
                color = (255, 165, 0)  # Orange
            else:
                # Define thresholds
                slouch_threshold = target_ratio * 0.90
                over_extend_threshold = target_ratio * 1.40

                # Check for Bad Posture (Either too low OR too high)
                if (
                    current_ratio < slouch_threshold
                    or current_ratio > over_extend_threshold
                ):
                    # --- Determine specific error message ---
                    if current_ratio < slouch_threshold:
                        error_message = "SLOUCHING!"
                    else:
                        error_message = "HEAD TOO HIGH!"

                    # --- TIMER LOGIC ---
                    if bad_posture_start_time is None:
                        bad_posture_start_time = time.time()

                    elapsed_time = time.time() - bad_posture_start_time

                    if elapsed_time > trigger_duration:
                        status = error_message
                        color = (0, 0, 255)  # Red
                        is_slouching = True
                    else:
                        remaining = int(trigger_duration - elapsed_time) + 1
                        status = f"Warning ({remaining})..."
                        color = (0, 255, 255)  # Yellow
                        is_slouching = False

                else:
                    # Good Posture (Inside the Goldilocks Zone)
                    bad_posture_start_time = None
                    is_slouching = False
                    status = "Good Posture"
                    color = (0, 255, 0)  # Green

            # --- DRAWING ---
            cv2.putText(
                image,
                status,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                3,
                cv2.LINE_AA,
            )

            # Draw lines
            start_point = tuple(np.multiply(nose, [w, h]).astype(int))
            end_point = tuple(np.multiply(shoulder_midpoint, [w, h]).astype(int))
            sh_left = tuple(np.multiply(left_shoulder, [w, h]).astype(int))
            sh_right = tuple(np.multiply(right_shoulder, [w, h]).astype(int))

            # Draw Neck Line
            cv2.line(image, start_point, end_point, color, 4)
            # Draw Shoulder Line (for visualization of the ratio base)
            cv2.line(image, sh_left, sh_right, (255, 255, 255), 2)

        except:
            pass

        cv2.imshow("Smart Posture Corrector", image)

        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            break

        if key == ord("c"):
            # Save the current Ratio as the benchmark
            target_ratio = current_ratio
            print(f"Calibrated! Target Ratio: {target_ratio:.2f}")
            # Reset timer on calibration
            bad_posture_start_time = None

    cap.release()
    cv2.destroyAllWindows()
