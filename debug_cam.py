import cv2

# Try index 0 (Webcam)
cap = cv2.VideoCapture(0)

# FORCE window settings for Mac
cv2.namedWindow("DEBUG MODE", cv2.WINDOW_NORMAL)
cv2.startWindowThread()

print("Attempting to read camera...")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("❌ Error: Camera connected, but sending no data.")
        break

    # 1. Force a big white text overlay
    # If you see this text but black background -> Camera is broken/blocked
    # If you see NOTHING (gray screen) -> Window system is broken
    cv2.putText(frame, "TESTING 123", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
    
    # 2. Draw a Red Box
    cv2.rectangle(frame, (100, 100), (300, 300), (0, 0, 255), 5)

    cv2.imshow("DEBUG MODE", frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()