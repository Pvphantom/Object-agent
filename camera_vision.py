import cv2
import mediapipe as mp
import time
import numpy as np
from datetime import datetime
from mediapipe import solutions

# --- CONFIGURATION ---
FRAME_BUFFER = 15      # Smoothing buffer (frames)
CAPTURE_DURATION = 60  # How many frames to measure during calibration (approx 2 sec)

# --- SETUP ---
mp_pose = solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = solutions.drawing_utils
cap = cv2.VideoCapture(0)

cv2.namedWindow("SMART FATIGUE TRACKER", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("SMART FATIGUE TRACKER", cv2.WND_PROP_TOPMOST, 1)
cv2.startWindowThread()

# Variables
state = "CALIBRATION" # Can be CALIBRATION or MONITORING
calib_stage = 0       # 0=Straight, 1=Slouch, 2=Sleep
calib_data = []       # Stores the frames during capturing
capture_counter = 0

# Calculated Thresholds (Will be overwritten by calibration)
slouch_thresh = 0.0
sleep_thresh = 0.0

# Monitoring Variables
current_status = "ACTIVE"
pending_status = "ACTIVE"
status_frame_count = 0
last_printed_status = ""

# Calibration Storage
val_straight = 0.0
val_slouch = 0.0
val_sleep = 0.0

def log_status(status):
    global last_printed_status
    if status != last_printed_status:
        now = datetime.now().strftime("%H:%M:%S")
        print(f"[{now}] STATUS: {status}")
        last_printed_status = status

print("--- SMART FATIGUE TRACKER ---")
print("Follow the on-screen prompts to calibrate.")

while True:
    cv2.namedWindow("SMART FATIGUE TRACKER", cv2.WINDOW_NORMAL)
    ret, frame = cap.read()
    if not ret: break
    
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    neck_dist = 0.0
    valid_frame = False

    # --- 1. GET DATA ---
    if results.pose_landmarks:
        valid_frame = True
        landmarks = results.pose_landmarks.landmark
        
        # Calculate Vertical Neck Compression
        nose_y = landmarks[mp_pose.PoseLandmark.NOSE].y
        l_shldr_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y
        r_shldr_y = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y
        avg_shldr_y = (l_shldr_y + r_shldr_y) / 2
        
        # Higher number = Nose is higher above shoulders
        neck_dist = avg_shldr_y - nose_y
        
        # Draw Skeleton
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # --- 2. LOGIC CONTROLLER ---
    
    if state == "CALIBRATION":
        # Draw Overlay Box
        cv2.rectangle(frame, (20, 20), (w-20, 200), (0,0,0), -1)
        
        if valid_frame:
            cv2.putText(frame, f"Current Dist: {neck_dist:.3f}", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if capture_counter > 0:
            # === RECORDING PHASE ===
            if valid_frame:
                calib_data.append(neck_dist)
            capture_counter -= 1
            
            # Progress Bar
            progress = int((1 - (capture_counter / CAPTURE_DURATION)) * (w-80))
            cv2.rectangle(frame, (40, 140), (40+progress, 150), (0, 255, 0), -1)
            cv2.putText(frame, "MEASURING... STAY STILL", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if capture_counter == 0:
                # Finished capturing this stage
                avg_val = sum(calib_data) / len(calib_data)
                
                if calib_stage == 0:
                    val_straight = avg_val
                    calib_stage = 1
                    print(f"Captured STRAIGHT: {val_straight:.3f}")
                elif calib_stage == 1:
                    val_slouch = avg_val
                    calib_stage = 2
                    print(f"Captured SLOUCH: {val_slouch:.3f}")
                elif calib_stage == 2:
                    val_sleep = avg_val
                    # DONE! Calculate Thresholds
                    # Threshold is the midpoint between the two poses
                    slouch_thresh = (val_straight + val_slouch) / 2
                    sleep_thresh = (val_slouch + val_sleep) / 2
                    
                    state = "MONITORING"
                    print(f"--- CALIBRATION COMPLETE ---")
                    print(f"Slouch Threshold: {slouch_thresh:.3f}")
                    print(f"Sleep Threshold: {sleep_thresh:.3f}")

        else:
            # === WAITING PHASE ===
            msg = ""
            if calib_stage == 0:
                msg = "STEP 1: SIT STRAIGHT"
            elif calib_stage == 1:
                msg = "STEP 2: SLOUCH NATURALLY"
            elif calib_stage == 2:
                msg = "STEP 3: DROOP HEAD (SLEEP)"
            
            cv2.putText(frame, msg, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, "Press SPACE to Capture", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            # Check for Key Press
            key = cv2.waitKey(1)
            if key == 32: # Spacebar
                calib_data = [] # Reset buffer
                capture_counter = CAPTURE_DURATION

    elif state == "MONITORING":
        # --- NORMAL MONITORING MODE ---
        instant_status = "ACTIVE"
        color = (0, 255, 0)
        
        if valid_frame:
            if neck_dist < sleep_thresh:
                instant_status = "SLEEPING"
            elif neck_dist < slouch_thresh:
                instant_status = "SLOUCHING"
            else:
                instant_status = "ACTIVE"

            # Smoothing Logic
            if instant_status == pending_status:
                status_frame_count += 1
            else:
                status_frame_count = 0
                pending_status = instant_status
            
            if status_frame_count > FRAME_BUFFER:
                current_status = pending_status

            log_status(current_status)

            # Draw UI
            if current_status == "SLEEPING": color = (0, 0, 255)
            elif current_status == "SLOUCHING": color = (0, 165, 255)
            
            cv2.putText(frame, f"STATUS: {current_status}", (20, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            
            # Debug Stats
            cv2.putText(frame, f"Dist: {neck_dist:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(frame, f"Thresh Slouch: {slouch_thresh:.3f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(frame, f"Thresh Sleep: {sleep_thresh:.3f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Global Quit
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()