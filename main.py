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

# Calibration variables
calibration_frames = 150
heatmap = None
line_y = None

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

    # Initialize heatmap for calibration
    if heatmap is None:
        heatmap = np.zeros((height, width), dtype=np.float32)

    frame_count += 1

    # Phase 1: Calibration
    if frame_count <= calibration_frames:
        results = model(frame, stream=True, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                # Only consider persons
                if label == 'person' and conf > 0.5:
                    # Add to heatmap
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    cv2.circle(heatmap, (center_x, center_y), 30, 1, -1)

                    # Draw box during calibration
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Show calibration progress
        progress = int((frame_count / calibration_frames) * 100)
        cv2.putText(frame, f"Calibrating... {progress}%", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Show heatmap overlay
        heatmap_visual = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_visual = heatmap_visual.astype(np.uint8)
        heatmap_visual = cv2.applyColorMap(heatmap_visual, cv2.COLORMAP_JET)
        frame = cv2.addWeighted(frame, 0.7, heatmap_visual, 0.3, 0)

    # Calculate line position after calibration
    elif line_y is None:
        row_sums = np.sum(heatmap, axis=1)
        line_y = int(np.argmax(row_sums))
        print(f"Line Y: {line_y}")

    # Phase 2: Counting
    else:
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
                        if roi.size > 0:
                            dominant_color = get_dominant_color(roi)
                            color_name = get_color_name(dominant_color)
                        else:
                            dominant_color = (0, 0, 0)
                            color_name = "Unknown"

                        # Track crossing
                        box_center_x = (x1 + x2) // 2
                        box_center_y = (y1 + y2) // 2

                        # Use x poition as simple ID
                        person_id = box_center_x // 50

                        if box_center_x < line_y:
                            current_side = 'above'
                        else:
                            current_side = 'below'

                        if person_id in last_side and last_side[person_id] != current_side:
                            cross_count += 1

                        last_side[person_id] = current_side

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

        # Draw horizontal line
        cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 2)
        cv2.putText(frame, f"Cross Count: {cross_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Object Detector", frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
