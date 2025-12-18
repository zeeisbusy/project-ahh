import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

cap = cv2.VideoCapture(0)
cv2.namedWindow("Object Detector", cv2.WINDOW_NORMAL)

cross_count = 0
was_crossing = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, channels = frame.shape
    line_x = width // 2
    results = model(frame, verbose=False)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        cls = int(box.cls[0])
        label = model.names[cls]

        if label == 'person':
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Detects crossing
            is_crossing = x1 < line_x < x2
            if is_crossing and not was_crossing:
                cross_count += 1
            was_crossing = is_crossing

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
