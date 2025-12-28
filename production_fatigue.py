import cv2
import mediapipe as mp
import time
from datetime import datetime
from mediapipe import solutions

# --- CONFIGURATION ---
# Camera Index: 0 worked for your debug script, so we stick with 0.
CAMERA_INDEX = 0 

# Sensitivity
FRAME_BUFFER = 15      # How many frames to hold a pose before status changes
CAPTURE_DURATION = 60  # Calibration measurement duration (approx 2 sec)

# --- SETUP ---
mp_pose = solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.2, min_tracking_confidence=0.2)
mp_drawing = solutions.drawing_utils

# Force Window Creation
cv2.namedWindow("FATIGUE TRACKER", cv2.WINDOW_NORMAL)
cv2.startWindowThread()

cap = cv2.VideoCapture(CAMERA_INDEX)

# Variables
state = "CALIBRATION" 
calib_stage = 0       # 0=Straight, 1=Slouch, 2=Sleep
calib_data = []       
capture_counter = 0

# Thresholds (Defaults, will be overwritten)
slouch_thresh = 0.20
sleep_thresh = 0.10

# Monitoring State
current_status = "ACTIVE"
pending_status = "ACTIVE"
status_frame_count = 0
last_printed_status = ""

# Storage for Calibration
val_straight = 0.0
val_slouch = 0.0
val_sleep = 0.0
warmup_frames = 10 # Skip first few frames to let camera adjust light

def log_status(status):
    global last_printed_status
    if status != last_printed_status:
        now = datetime.now().strftime("%H:%M:%S")
        print(f"[{now}] STATUS CHANGE: {status}")
        last_printed_status = status

print("--- SYSTEM READY ---")
print("Waiting for camera warm-up...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ignoring empty camera frame.")
        continue
    
    # 1. Warmup (Prevents black/dark start)
    if warmup_frames > 0:
        warmup_frames -= 1
        cv2.putText(frame, "WARMING UP CAMERA...", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("FATIGUE TRACKER", frame)
        cv2.waitKey(1)
        continue

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    neck_dist = 0.0
    valid_frame = False

    # --- 2. DATA EXTRACTION ---
    if results.pose_landmarks:
        valid_frame = True
        landmarks = results.pose_landmarks.landmark
        
        # Calculate Vertical Neck Compression
        nose_y = landmarks[mp_pose.PoseLandmark.NOSE].y
        l_shldr_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y
        r_shldr_y = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y
        avg_shldr_y = (l_shldr_y + r_shldr_y) / 2
        
        # Metric: Distance from Nose to Shoulder Line
        neck_dist = avg_shldr_y - nose_y
        
        # Draw the Skeleton
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # --- 3. LOGIC CONTROLLER ---
    
    if state == "CALIBRATION":
        # Draw Instruction Box (Semi-transparent black is hard in pure CV2, so we use solid)
        cv2.rectangle(frame, (0, 0), (w, 150), (50, 50, 50), -1)
        
        if capture_counter > 0:
            # === RECORDING ===
            if valid_frame:
                calib_data.append(neck_dist)
            capture_counter -= 1
            
            # Progress Bar
            bar_width = int((1 - (capture_counter / CAPTURE_DURATION)) * (w - 100))
            cv2.rectangle(frame, (50, 100), (50 + bar_width, 120), (0, 255, 0), -1)
            cv2.putText(frame, "HOLD STILL - MEASURING...", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if capture_counter == 0:
                # Calculate Average
                if len(calib_data) > 0:
                    avg_val = sum(calib_data) / len(calib_data)
                else:
                    avg_val = 0.2 # Fallback if no person found
                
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
                    # DONE! Set Thresholds
                    slouch_thresh = (val_straight + val_slouch) / 2
                    sleep_thresh = (val_slouch + val_sleep) / 2
                    
                    state = "MONITORING"
                    print(f"--- CALIBRATION COMPLETE ---")
                    print(f"Slouch Threshold: {slouch_thresh:.3f}")
                    print(f"Sleep Threshold: {sleep_thresh:.3f}")

        else:
            # === WAITING FOR USER ===
            msg = ""
            if calib_stage == 0: msg = "1. SIT STRAIGHT & Press SPACE"
            elif calib_stage == 1: msg = "2. SLOUCH & Press SPACE"
            elif calib_stage == 2: msg = "3. DROOP HEAD (SLEEP) & Press SPACE"
            
            cv2.putText(frame, msg, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Show live metric to ensure tracking works
            if valid_frame:
                cv2.putText(frame, f"Live Dist: {neck_dist:.3f}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            else:
                cv2.putText(frame, "NO BODY DETECTED", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            key = cv2.waitKey(1)
            if key == 32: # Spacebar
                calib_data = []
                capture_counter = CAPTURE_DURATION

    elif state == "MONITORING":
        # --- ACTIVE MODE ---
        if valid_frame:
            # Decide Status
            instant_status = "ACTIVE"
            if neck_dist < sleep_thresh:
                instant_status = "SLEEPING"
            elif neck_dist < slouch_thresh:
                instant_status = "SLOUCHING"
            
            # Smoothing (Buffer)
            if instant_status == pending_status:
                status_frame_count += 1
            else:
                status_frame_count = 0
                pending_status = instant_status
            
            if status_frame_count > FRAME_BUFFER:
                current_status = pending_status

            log_status(current_status)

            # Draw Status
            color = (0, 255, 0)
            if current_status == "SLEEPING": color = (0, 0, 255)
            elif current_status == "SLOUCHING": color = (0, 165, 255)
            
            cv2.putText(frame, f"STATUS: {current_status}", (20, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    # Show Window
    cv2.imshow("FATIGUE TRACKER", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()