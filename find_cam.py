import cv2

print("--- SEARCHING FOR CAMERAS ---")

# Check first 5 slots
for index in range(5):
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ Camera found at Index {index}!")
            cv2.imshow(f"CAMERA INDEX {index}", frame)
            cv2.waitKey(2000) # Show for 2 seconds
            cv2.destroyAllWindows()
        else:
            print(f"❌ Index {index} opens but returns no image.")
    cap.release()