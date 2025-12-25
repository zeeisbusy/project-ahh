import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

cap = cv2.VideoCapture(0)
cv2.namedWindow("Object Detector", cv2.WINDOW_NORMAL)

cross_count = 0
last_side = None
frame_count = 0
last_results = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, channels = frame.shape
    line_x = width // 2
    frame_count += 1

    # Run detection every 3 frames
    if frame_count % 3 == 0:
        last_results = model(frame, verbose=False)

    # Draw from last results every frame
    if last_results is not None:
        for box in last_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            cls = int(box.cls[0])
            label = model.names[cls]

            # Detects persons only
            if label == 'person':
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Ensures full crossing is counted
                box_center_x = (x1 + x2) // 2

                if box_center_x < line_x:
                    current_side = 'left'
                else:
                    current_side = 'right'

                if last_side is not None and current_side != last_side:
                    cross_count += 1

                last_side = current_side

    # Display cross count
    cv2.putText(frame, f'Cross Count: {cross_count}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Create vertical line
    cv2.line(frame, (frame.shape[1] // 2, 0),
             (frame.shape[1] // 2, frame.shape[0]), (255, 0, 0), 2)

    # Display the frame
    cv2.imshow("Object Detector", frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
