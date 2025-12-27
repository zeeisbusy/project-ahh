import cv2
import numpy as np
from ultralytics import YOLO
import collections

# Color Detection


def get_dominant_color(image, k=2):
    """Find dominant color in an image using k-means clustering."""
    small = cv2.resize(image, (30, 30))
    pixels = small.reshape((-1, 3))
    pixels = np.float32(pixels)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    counts = collections.Counter(labels.flatten())
    dominant_center = centers[max(counts, key=counts.get)]

    return tuple(map(int, dominant_center))


def get_color_name(rgb_tuple):
    """Map RGB tuple to the closest color name."""
    colors = {
        "Red": (255, 0, 0), "Green": (0, 128, 0), "Blue": (0, 0, 255),
        "Yellow": (255, 255, 0), "Orange": (255, 165, 0), "Purple": (128, 0, 128),
        "Pink": (255, 192, 203), "Brown": (165, 42, 42), "Black": (0, 0, 0),
        "Gray": (128, 128, 128), "White": (255, 255, 255),
    }

    min_distance = float('inf')
    closest_color = "Unknown"

    for color_name, color_rgb in colors.items():
        distance = np.sqrt(
            sum([(c1 - c2) ** 2 for c1, c2 in zip(rgb_tuple, color_rgb)]))
        if distance < min_distance:
            min_distance = distance
            closest_color = color_name

    return closest_color


# Initialize YOLO model
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

cv2.namedWindow("Object Detector", cv2.WINDOW_NORMAL)

# Store variables
cross_count = 0
last_side = None
frame_count = 0
last_detection = []

# Main Loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame for consistent processing
    target_width = 640
    scale = target_width / frame.shape[1]
    target_height = int(frame.shape[0] * scale)
    frame = cv2.resize(frame, (target_width, target_height))

    height, width, channels = frame.shape
    line_x = width // 2

    frame_count += 1

    # Run detection every 3 frames
    if frame_count % 3 == 0:
        last_detection = []
        results = model(frame, stream=True, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                # Only process persons
                if label == 'person' and conf > 0.5:
                    # Get dominant color
                    roi = frame[y1:y2, x1:x2]
                    dominant_color = get_dominant_color(roi)
                    color_name = get_color_name(dominant_color)

                    # Track crossing
                    box_center_x = (x1 + x2) // 2
                    if box_center_x < line_x:
                        current_side = 'left'
                    else:
                        current_side = 'right'

                    if last_side is not None and current_side != last_side:
                        cross_count += 1

                    last_side = current_side

                    # Store detection
                    display_label = f"{label} ({color_name})"
                    last_detection.append(
                        (x1, y1, x2, y2, display_label, dominant_color))

    # Draw detections
    for x1, y1, x2, y2, display_label, dominant_color in last_detection:
        box_color = (dominant_color[2], dominant_color[1],
                     dominant_color[0])  # BGR format
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(frame, display_label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    # Draw UI
    cv2.line(frame, (line_x, 0), (line_x, height), (255, 0, 0), 2)
    cv2.putText(frame, f"Cross Count: {cross_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Object Detector", frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
