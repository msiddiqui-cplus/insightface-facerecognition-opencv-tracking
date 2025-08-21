import os
import cv2
import time
import numpy as np
import random
from datetime import datetime
from pathlib import Path
from PIL import Image
import pickle
import insightface
from insightface.app import FaceAnalysis

# ======================
# Config
# ======================
DATASET_DIR = "dataset"  # known faces
ATTENDANCE_DIR = "attendance_logs"
SCREENSHOTS_DIR = "evaluation_screenshots"  # New directory for screenshots
THRESHOLD = 0.4  # Cosine similarity threshold (higher means stricter, 0.3-0.6 typical for InsightFace)
COOLDOWN_SECONDS = 60  # Time before the same person can be logged again

# InsightFace configuration
INSIGHTFACE_MODEL = "buffalo_l"  # Options: buffalo_l, buffalo_m, buffalo_s, antelopev2
INSIGHTFACE_PROVIDERS = ["CPUExecutionProvider"]  # Force CPU for stability

# Screenshot configuration
TOTAL_SCREENSHOTS = 25
MIN_INTERVAL = 5  # Minimum seconds between screenshots
MAX_INTERVAL = 15  # Maximum seconds between screenshots

# ======================
# Face Engine (InsightFace Only)
# ======================
print(f"[INFO] Initializing InsightFace with model: {INSIGHTFACE_MODEL}")
try:
    app = FaceAnalysis(name=INSIGHTFACE_MODEL, providers=INSIGHTFACE_PROVIDERS)
    app.prepare(ctx_id=-1, det_size=(640, 640))  # Use CPU (-1)
    print("[INFO] InsightFace initialized successfully")
except Exception as e:
    print(f"[ERROR] Failed to initialize InsightFace: {e}")
    exit(1)

# Cache for known face embeddings
EMBEDDINGS_CACHE_FILE = "known_faces_insightface_only_embeddings.pkl"


def extract_insightface_embedding(face_array):
    try:
        if face_array.dtype != np.uint8:
            face_array = face_array.astype(np.uint8)
        if len(face_array.shape) != 3 or face_array.shape[2] != 3:
            return None
        faces = app.get(face_array)
        if len(faces) > 0:
            return faces[0].embedding
        else:
            return None
    except Exception as e:
        print(f"[DEBUG] InsightFace embedding extraction failed: {e}")
        return None


def preprocess_image(image_path):
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    try:
        faces = app.get(img)
        if len(faces) > 0:
            return faces[0].embedding
    except Exception as e:
        print(f"[DEBUG] Error processing {image_path}: {e}")
    return None


def load_known_faces():
    cache_path = Path(EMBEDDINGS_CACHE_FILE)
    dataset_path = Path(DATASET_DIR)

    use_cache = False
    if cache_path.exists() and dataset_path.exists():
        cache_time = cache_path.stat().st_mtime
        dataset_time = max(
            [f.stat().st_mtime for f in dataset_path.rglob("*.*") if f.is_file()],
            default=0,
        )
        use_cache = cache_time > dataset_time

    if use_cache:
        try:
            with open(cache_path, "rb") as f:
                known_faces = pickle.load(f)
            print(f"[INFO] Loaded {len(known_faces)} cached face embeddings")
            return known_faces
        except Exception as e:
            print(f"[WARNING] Failed to load cache: {e}")

    print("[INFO] Generating face embeddings using InsightFace...")
    known_faces = []
    for person_dir in Path(DATASET_DIR).iterdir():
        if person_dir.is_dir():
            embeddings = []
            for img_file in person_dir.glob("*.*"):
                if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                    emb = preprocess_image(img_file)
                    if emb is not None:
                        embeddings.append(emb)
            if embeddings:
                mean_emb = np.mean(embeddings, axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                known_faces.append((person_dir.name, mean_emb))
    try:
        with open(cache_path, "wb") as f:
            pickle.dump(known_faces, f)
    except Exception as e:
        print(f"[WARNING] Failed to save cache: {e}")
    return known_faces


def cosine_similarity(emb1, emb2):
    emb1_norm = emb1 / np.linalg.norm(emb1)
    emb2_norm = emb2 / np.linalg.norm(emb2)
    return np.dot(emb1_norm, emb2_norm)


def log_attendance(name, frame, box):
    date_folder = Path(ATTENDANCE_DIR) / datetime.now().strftime("%Y-%m-%d")
    date_folder.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = map(int, box)
    face_crop = frame[y1:y2, x1:x2]
    timestamp = datetime.now().strftime("%H-%M-%S")
    filename = date_folder / f"{name}_{timestamp}.jpg"
    cv2.imwrite(str(filename), face_crop)
    print(f"[LOG] Attendance saved for {name} at {timestamp}")


def save_screenshot_with_predictions(frame, predictions, screenshot_count):
    screenshots_folder = Path(SCREENSHOTS_DIR)
    screenshots_folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        screenshots_folder / f"insightface-only-{timestamp}-{screenshot_count:02d}.jpg"
    )
    screenshot_frame = frame.copy()
    if predictions:
        y_offset = 30
        for pred in predictions:
            cv2.putText(
                screenshot_frame,
                pred,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y_offset += 30
    else:
        cv2.putText(
            screenshot_frame,
            "No faces detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(filename), screenshot_frame)
    print(f"[SCREENSHOT] Saved screenshot {screenshot_count}/25: {filename.name}")


def generate_screenshot_schedule(total_time_seconds):
    screenshot_times = []
    current_time = random.uniform(MIN_INTERVAL, MAX_INTERVAL)
    for i in range(TOTAL_SCREENSHOTS):
        if current_time >= total_time_seconds:
            break
        screenshot_times.append(current_time)
        current_time += random.uniform(MIN_INTERVAL, MAX_INTERVAL)
    return sorted(screenshot_times)


def recognize():
    print(f"[INFO] Using InsightFace model: {INSIGHTFACE_MODEL}")
    print(f"[INFO] Cosine similarity threshold: {THRESHOLD}")

    known_faces = load_known_faces()
    if not known_faces:
        print("[ERROR] No known faces found in dataset.")
        return

    last_seen = {}
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open camera")
        return

    screenshot_count = 0
    start_time = time.time()
    screenshot_times = generate_screenshot_schedule(600)
    next_screenshot_idx = 0

    print(f"[INFO] Will take {len(screenshot_times)} screenshots at random intervals")
    print("[INFO] Press 'q' to quit")

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            current_time = time.time() - start_time
            frame_predictions = []

            try:
                faces = app.get(frame)
                for face in faces:
                    box = face.bbox.astype(int)
                    x1, y1, x2, y2 = box
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    emb = face.embedding
                    if emb is not None:
                        best_name = "Unknown"
                        best_similarity = -1
                        for name, known_emb in known_faces:
                            similarity = cosine_similarity(emb, known_emb)
                            if similarity > best_similarity:
                                best_similarity = similarity
                                best_name = name
                        if best_similarity > THRESHOLD:
                            now = time.time()
                            if (
                                best_name not in last_seen
                                or now - last_seen[best_name] > COOLDOWN_SECONDS
                            ):
                                log_attendance(best_name, frame, [x1, y1, x2, y2])
                                last_seen[best_name] = now
                            color = (0, 255, 0)
                        else:
                            color = (0, 0, 255)
                            best_name = "Unknown"
                        frame_predictions.append(
                            f"{best_name} (sim: {best_similarity:.3f})"
                        )
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame,
                            f"{best_name} ({best_similarity:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                        )
            except Exception as e:
                print(f"[DEBUG] Face detection/recognition failed: {e}")

            if (
                next_screenshot_idx < len(screenshot_times)
                and current_time >= screenshot_times[next_screenshot_idx]
                and screenshot_count < TOTAL_SCREENSHOTS
            ):
                screenshot_count += 1
                save_screenshot_with_predictions(
                    frame, frame_predictions, screenshot_count
                )
                next_screenshot_idx += 1

            cv2.putText(
                frame,
                f"Screenshots: {screenshot_count}/{TOTAL_SCREENSHOTS}",
                (10, frame.shape[0] - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"InsightFace: {INSIGHTFACE_MODEL}",
                (10, frame.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                f"Threshold: {THRESHOLD} | Frame: {frame_count}",
                (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            # Always show window
            cv2.imshow("Smart Attendance - InsightFace", frame)

            # Quit key
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[INFO] Session ended. Total screenshots taken: {screenshot_count}")
    print(f"[INFO] Total frames processed: {frame_count}")


if __name__ == "__main__":
    print(f"[INFO] InsightFace version: {insightface.__version__}")
    recognize()
