import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans
import collections

def get_dominant_color(image, k=3):
    """
    Menemukan warna dominan dalam sebuah gambar menggunakan K-Means clustering.
    """
    # Ubah gambar menjadi array piksel
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)

    # Terapkan K-Means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    # Hitung frekuensi setiap cluster
    counts = collections.Counter(labels.flatten())
    
    # Temukan cluster yang paling dominan
    dominant_center = centers[max(counts, key=counts.get)]

    return tuple(map(int, dominant_center))

def get_color_name(rgb_tuple):
    """
    Memetakan nilai RGB ke nama warna yang paling mendekati.
    """
    colors = {
        "Merah": (255, 0, 0), "Hijau": (0, 128, 0), "Biru": (0, 0, 255),
        "Kuning": (255, 255, 0), "Oranye": (255, 165, 0), "Ungu": (128, 0, 128),
        "Pink": (255, 192, 203), "Cokelat": (165, 42, 42), "Hitam": (0, 0, 0),
        "Abu-abu": (128, 128, 128), "Putih": (255, 255, 255),
    }
    min_distance = float('inf')
    closest_color = "Tidak diketahui"
    for color_name, color_rgb in colors.items():
        distance = np.sqrt(sum([(c1 - c2) ** 2 for c1, c2 in zip(rgb_tuple, color_rgb)]))
        if distance < min_distance:
            min_distance = distance
            closest_color = color_name
    return closest_color

# --- Inisialisasi ---
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Tidak dapat membuka kamera.")
    exit()

# --- Variabel untuk Optimisasi ---
frame_counter = 0
last_detections = []

# Loop utama
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- OPTIMISASI 1: Ubah Ukuran Frame ---
    target_width = 640
    scale = target_width / frame.shape[1]
    target_height = int(frame.shape[0] * scale)
    frame = cv2.resize(frame, (target_width, target_height))

    frame_counter += 1
    # --- OPTIMISASI 2: Proses Setiap 3 Frame ---
    if frame_counter % 3 == 0:
        last_detections = []  # Kosongkan deteksi lama
        results = model(frame, stream=True, verbose=False)

        for r in results:
            for box in r.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                roi = frame[y1:y2, x1:x2]
                if roi.size > 0:
                    dominant_color_rgb = get_dominant_color(roi)
                    color_name = get_color_name(dominant_color_rgb)
                    label = f"{class_name}: {color_name}"
                    
                    # Simpan hasil deteksi untuk ditampilkan di setiap frame
                    last_detections.append(((x1, y1, x2, y2), label))

    # --- Tampilkan hasil deteksi terakhir di SETIAP frame ---
    # Ini membuat kotak tidak berkedip meskipun analisis hanya berjalan setiap 3 frame
    for (x1, y1, x2, y2), label in last_detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Identifikasi Objek dan Warna (Optimized)', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
