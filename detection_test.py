import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
camera = cv2.VideoCapture(0)

print("Hayat Engine: Activating camera stream...")
print("Click on the camera window and press 'q' to exit.")

while camera.isOpened():
   
    success, frame = camera.read()
    
    if success:
        
        detection_results = model(frame, stream=True)
        
        for result in detection_results:
            annotated_frame = result.plot()
            cv2.imshow("Hayat Engine - Live Detection", annotated_frame)
            
        cv2.imshow("Hayat Engine - Live Detection", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        print("Error: Unable to read from camera source.")
        break

camera.release()
cv2.destroyAllWindows()
print("Camera stream closed safely.")