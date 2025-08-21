import os
import cv2
import time
import numpy as np
import random
from datetime import datetime
from pathlib import Path
import pickle
import insightface
from insightface.app import FaceAnalysis
import threading
from collections import deque

# ======================
# Config
# ======================
DATASET_DIR = "dataset"
ATTENDANCE_DIR = "attendance_logs"
SCREENSHOTS_DIR = "evaluation_screenshots"
PERSON_VIDEOS_DIR = "person_videos"
THRESHOLD = 0.3  # Lowered threshold
COOLDOWN_SECONDS = 60

# Video recording configuration
RECORD_BUFFER_SECONDS = 5
RECORD_AFTER_SECONDS = 3
VIDEO_FPS = 20
VIDEO_CODEC = "mp4v"
MAX_VIDEO_DURATION = 300

# InsightFace configuration
INSIGHTFACE_MODEL = "buffalo_l"
INSIGHTFACE_PROVIDERS = ["CPUExecutionProvider"]

# Simple tracking configuration (no OpenCV trackers)
MIN_FACE_SIZE = 25
DISTANCE_THRESHOLD = 80  # Pixel distance for same person
MAX_FRAMES_LOST = 15

# Screenshot configuration
TOTAL_SCREENSHOTS = 25
MIN_INTERVAL = 5
MAX_INTERVAL = 15

# Debug
DEBUG_MODE = True

# ======================
# Initialize InsightFace
# ======================
print(f"[INFO] Initializing InsightFace with model: {INSIGHTFACE_MODEL}")
try:
    app = FaceAnalysis(name=INSIGHTFACE_MODEL, providers=INSIGHTFACE_PROVIDERS)
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print("[INFO] InsightFace initialized successfully")
except Exception as e:
    print(f"[ERROR] Failed to initialize InsightFace: {e}")
    exit(1)


# ======================
# Simple Track Class (No OpenCV Tracker)
# ======================
class SimpleTrack:
    def __init__(self, track_id, bbox, embedding):
        self.track_id = track_id
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.center = self._get_center(bbox)
        self.embeddings = [embedding]
        self.identities = []
        self.confidence_history = []
        self.stable_identity = None
        self.stable_confidence = 0.0
        self.last_seen_time = time.time()
        self.first_seen_time = time.time()
        self.last_attendance_time = 0
        self.frames_lost = 0
        self.recognition_count = 0

    def _get_center(self, bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def update(self, bbox, embedding, identity, confidence):
        """Update track with new detection"""
        self.bbox = bbox
        self.center = self._get_center(bbox)
        self.last_seen_time = time.time()
        self.frames_lost = 0
        self.recognition_count += 1

        # Add recognition data
        self.embeddings.append(embedding)
        self.identities.append((identity, confidence))
        self.confidence_history.append(confidence)

        # Keep only recent history
        if len(self.embeddings) > 10:
            self.embeddings = self.embeddings[-10:]
            self.identities = self.identities[-10:]
            self.confidence_history = self.confidence_history[-10:]

        self._update_stable_identity()

        if DEBUG_MODE:
            print(
                f"[TRACK {self.track_id}] Update #{self.recognition_count}: {identity} (conf: {confidence:.4f})"
            )

    def distance_to(self, bbox):
        """Calculate distance to another bounding box center"""
        other_center = self._get_center(bbox)
        return np.sqrt(
            (self.center[0] - other_center[0]) ** 2
            + (self.center[1] - other_center[1]) ** 2
        )

    def increment_lost_frames(self):
        """Increment lost frames counter"""
        self.frames_lost += 1

    def is_lost(self):
        """Check if track should be considered lost"""
        return (
            self.frames_lost > MAX_FRAMES_LOST or time.time() - self.last_seen_time > 30
        )

    def _update_stable_identity(self):
        """Determine stable identity based on recent predictions"""
        if len(self.identities) < 2:  # Need at least 2 observations
            return

        # Count votes for each identity
        identity_votes = {}
        for identity, confidence in self.identities[-5:]:  # Last 5 predictions
            if identity != "Unknown":
                if identity not in identity_votes:
                    identity_votes[identity] = []
                identity_votes[identity].append(confidence)

        if not identity_votes:
            self.stable_identity = None
            return

        # Find identity with highest average confidence
        best_identity = None
        best_avg_confidence = 0

        for identity, confidences in identity_votes.items():
            avg_confidence = np.mean(confidences)
            if avg_confidence > best_avg_confidence and avg_confidence > THRESHOLD:
                best_identity = identity
                best_avg_confidence = avg_confidence

        old_identity = self.stable_identity
        self.stable_identity = best_identity
        self.stable_confidence = best_avg_confidence

        if old_identity != best_identity and best_identity and DEBUG_MODE:
            print(
                f"[TRACK {self.track_id}] 🎯 Stable identity confirmed: {best_identity} (conf: {best_avg_confidence:.4f})"
            )


class VideoRecorder:
    def __init__(self, person_name, track_id):
        self.person_name = person_name
        self.track_id = track_id
        self.frames_buffer = deque(maxlen=int(VIDEO_FPS * RECORD_BUFFER_SECONDS))
        self.is_recording = False
        self.last_detection_time = time.time()
        self.start_time = time.time()
        self.video_writer = None
        self.video_path = None
        self.lock = threading.Lock()

    def add_frame(self, frame, detected=False):
        with self.lock:
            if detected:
                self.last_detection_time = time.time()

                if not self.is_recording:
                    self._start_recording(frame)

                if self.is_recording and self.video_writer:
                    self.video_writer.write(frame)
            else:
                self.frames_buffer.append(frame.copy())

                if self.is_recording:
                    time_since_detection = time.time() - self.last_detection_time
                    if time_since_detection <= RECORD_AFTER_SECONDS:
                        if self.video_writer:
                            self.video_writer.write(frame)
                    else:
                        self._stop_recording()

    def _start_recording(self, current_frame):
        if self.is_recording:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = f"{self.person_name}_track{self.track_id}_{timestamp}.mp4"

        person_dir = Path(PERSON_VIDEOS_DIR) / self.person_name
        person_dir.mkdir(parents=True, exist_ok=True)

        self.video_path = person_dir / video_filename

        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        frame_height, frame_width = current_frame.shape[:2]
        self.video_writer = cv2.VideoWriter(
            str(self.video_path), fourcc, VIDEO_FPS, (frame_width, frame_height)
        )

        if not self.video_writer.isOpened():
            print(f"[ERROR] Could not open video writer for {self.video_path}")
            return

        self.is_recording = True
        print(
            f"[VIDEO] 🎬 Started recording for {self.person_name} (Track {self.track_id})"
        )

        # Write buffered frames
        for buffered_frame in self.frames_buffer:
            self.video_writer.write(buffered_frame)

        self.video_writer.write(current_frame)

    def _stop_recording(self):
        if not self.is_recording:
            return

        self.is_recording = False

        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        if self.video_path and self.video_path.exists():
            file_size = self.video_path.stat().st_size
            duration = time.time() - self.start_time

            if file_size > 1000:
                print(
                    f"[VIDEO] ✅ Saved: {self.video_path.name} ({duration:.1f}s, {file_size/1024:.1f}KB)"
                )
            else:
                self.video_path.unlink()
                print(f"[VIDEO] ❌ Removed empty file")

    def force_stop(self):
        with self.lock:
            self._stop_recording()

    def should_timeout(self):
        return (time.time() - self.start_time) > MAX_VIDEO_DURATION


# ======================
# Global Variables
# ======================
tracks = {}
video_recorders = {}
next_track_id = 1
last_attendances = {}  # Track last attendance time per person
EMBEDDINGS_CACHE_FILE = "known_faces_simplified_embeddings.pkl"


# ======================
# Utility Functions
# ======================
def find_closest_track(bbox, embedding):
    """Find the closest existing track or return None"""
    bbox_center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

    closest_track = None
    min_distance = float("inf")

    for track_id, track in tracks.items():
        distance = np.sqrt(
            (track.center[0] - bbox_center[0]) ** 2
            + (track.center[1] - bbox_center[1]) ** 2
        )

        if distance < DISTANCE_THRESHOLD and distance < min_distance:
            min_distance = distance
            closest_track = track

    return closest_track


def cleanup_old_tracks():
    """Clean up lost tracks"""
    tracks_to_remove = []

    for track_id, track in tracks.items():
        if track.is_lost():
            tracks_to_remove.append(track_id)

    for track_id in tracks_to_remove:
        # Stop video recording
        if track_id in video_recorders:
            video_recorders[track_id].force_stop()
            del video_recorders[track_id]

        track = tracks[track_id]
        identity = track.stable_identity or "Unknown"

        if DEBUG_MODE:
            print(
                f"[CLEANUP] 🗑️ Removed track {track_id} ({identity}, {track.recognition_count} recognitions)"
            )

        del tracks[track_id]


def manage_video_recording(track_id, person_name, frame, detected=True):
    """Manage video recording for a person"""
    if person_name == "Unknown":
        return

    if track_id not in video_recorders:
        video_recorders[track_id] = VideoRecorder(person_name, track_id)

    video_recorders[track_id].add_frame(frame, detected)

    if video_recorders[track_id].should_timeout():
        video_recorders[track_id].force_stop()
        video_recorders[track_id] = VideoRecorder(person_name, track_id)


def preprocess_image(image_path):
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    try:
        faces = app.get(img)
        if len(faces) > 0:
            return faces[0].embedding
    except Exception as e:
        if DEBUG_MODE:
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
            processed_count = 0

            for img_file in person_dir.glob("*.*"):
                if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                    processed_count += 1
                    emb = preprocess_image(img_file)
                    if emb is not None:
                        embeddings.append(emb)

            if embeddings:
                mean_emb = np.mean(embeddings, axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                known_faces.append((person_dir.name, mean_emb))

                print(
                    f"[DATASET] {person_dir.name}: {len(embeddings)}/{processed_count} images processed successfully"
                )

    try:
        with open(cache_path, "wb") as f:
            pickle.dump(known_faces, f)
    except Exception as e:
        print(f"[WARNING] Failed to save cache: {e}")

    print(f"[INFO] Loaded {len(known_faces)} known faces")
    return known_faces


def cosine_similarity(emb1, emb2):
    emb1_norm = emb1 / np.linalg.norm(emb1)
    emb2_norm = emb2 / np.linalg.norm(emb2)
    return np.dot(emb1_norm, emb2_norm)


def recognize_face(embedding, known_faces):
    """Recognize a face from its embedding"""
    best_name = "Unknown"
    best_similarity = -1
    similarities = []

    for name, known_emb in known_faces:
        similarity = cosine_similarity(embedding, known_emb)
        similarities.append((name, similarity))

        if similarity > best_similarity:
            best_similarity = similarity
            best_name = name

    if DEBUG_MODE:
        sim_str = ", ".join([f"{name}:{sim:.3f}" for name, sim in similarities])
        print(
            f"[RECOGNITION] Similarities: {sim_str} | Best: {best_name} ({best_similarity:.3f})"
        )

    if best_similarity > THRESHOLD:
        return best_name, best_similarity
    else:
        return "Unknown", best_similarity


def log_attendance(name, frame, box, track_id):
    """Log attendance"""
    # Check cooldown
    current_time = time.time()
    if name in last_attendances:
        if current_time - last_attendances[name] < COOLDOWN_SECONDS:
            return  # Still in cooldown

    last_attendances[name] = current_time

    date_folder = Path(ATTENDANCE_DIR) / datetime.now().strftime("%Y-%m-%d")
    date_folder.mkdir(parents=True, exist_ok=True)

    x1, y1, x2, y2 = map(int, box)
    face_crop = frame[y1:y2, x1:x2]
    timestamp = datetime.now().strftime("%H-%M-%S")
    filename = date_folder / f"{name}_track{track_id}_{timestamp}.jpg"
    cv2.imwrite(str(filename), face_crop)
    print(f"[ATTENDANCE] ✅ {name} logged at {timestamp} (Track {track_id})")


def save_screenshot_with_predictions(frame, predictions, screenshot_count):
    screenshots_folder = Path(SCREENSHOTS_DIR)
    screenshots_folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        screenshots_folder / f"simplified-system-{timestamp}-{screenshot_count:02d}.jpg"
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
    global next_track_id

    print(f"\n[INFO] 🚀 Simplified Attendance System (No OpenCV Trackers)")
    print(f"[INFO] Threshold: {THRESHOLD}")
    print(f"[INFO] Debug Mode: {DEBUG_MODE}")

    known_faces = load_known_faces()
    if not known_faces:
        print("[ERROR] No known faces found in dataset.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open camera")
        return

    screenshot_count = 0
    start_time = time.time()
    screenshot_times = generate_screenshot_schedule(600)
    next_screenshot_idx = 0
    frame_count = 0
    last_cleanup_time = time.time()
    detection_count = 0
    recognition_count = 0

    print(f"[INFO] System ready! Known faces: {[name for name, _ in known_faces]}")
    print(f"[INFO] Press 'q' to quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            current_time = time.time() - start_time
            frame_predictions = []

            # Cleanup every 15 seconds
            if current_time - last_cleanup_time > 15:
                cleanup_old_tracks()
                last_cleanup_time = current_time

            # Add frames to video buffers
            for recorder in video_recorders.values():
                recorder.add_frame(frame, detected=False)

            # Increment lost frames for all tracks
            for track in tracks.values():
                track.increment_lost_frames()

            try:
                # Detect faces
                faces = app.get(frame)

                if len(faces) > 0:
                    detection_count += 1
                    if DEBUG_MODE and detection_count % 10 == 1:
                        print(
                            f"[DETECTION] Frame {frame_count}: {len(faces)} face(s) detected"
                        )

                for face in faces:
                    box = face.bbox.astype(int)
                    x1, y1, x2, y2 = box

                    # Filter small faces
                    if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
                        continue

                    # Ensure coordinates are within frame
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    bbox = (x1, y1, x2, y2)
                    embedding = face.embedding

                    # Recognize face
                    recognition_count += 1
                    identity, confidence = recognize_face(embedding, known_faces)

                    # Find existing track or create new one
                    existing_track = find_closest_track(bbox, embedding)

                    if existing_track:
                        # Update existing track
                        existing_track.update(bbox, embedding, identity, confidence)
                        track_id = existing_track.track_id

                        # Use stable identity if available
                        display_name = existing_track.stable_identity or identity
                        display_confidence = (
                            existing_track.stable_confidence or confidence
                        )

                        if existing_track.stable_identity:
                            # Log attendance
                            log_attendance(display_name, frame, bbox, track_id)

                            # Manage video recording
                            manage_video_recording(
                                track_id, display_name, frame, detected=True
                            )

                            color = (0, 255, 0)  # Green for recognized
                        else:
                            color = (0, 165, 255)  # Orange for processing
                    else:
                        # Create new track
                        track_id = next_track_id
                        next_track_id += 1

                        new_track = SimpleTrack(track_id, bbox, embedding)
                        new_track.update(bbox, embedding, identity, confidence)
                        tracks[track_id] = new_track

                        display_name = identity
                        display_confidence = confidence
                        color = (0, 255, 255)  # Yellow for new

                        if DEBUG_MODE:
                            print(
                                f"[TRACK] ➕ New track {track_id} for {identity} (conf: {confidence:.4f})"
                            )

                    if display_name == "Unknown":
                        color = (0, 0, 255)  # Red for unknown

                    # Draw visualization
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Enhanced label
                    if existing_track:
                        recognitions = existing_track.recognition_count
                        label = f"T{track_id}: {display_name} ({display_confidence:.3f}) [{recognitions}]"
                    else:
                        label = f"T{track_id}: {display_name} ({display_confidence:.3f}) [NEW]"

                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

                    frame_predictions.append(
                        f"Track {track_id}: {display_name} (conf: {display_confidence:.3f})"
                    )

            except Exception as e:
                print(f"[ERROR] Processing failed: {e}")

            # Screenshots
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

            # Status display
            status_y = frame.shape[0] - 120
            cv2.putText(
                frame,
                f"Screenshots: {screenshot_count}/{TOTAL_SCREENSHOTS}",
                (10, status_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Simplified System | Threshold: {THRESHOLD}",
                (10, status_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                f"Tracks: {len(tracks)} | Detections: {detection_count} | Recognitions: {recognition_count}",
                (10, status_y + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                f"Recording: {len(video_recorders)} videos",
                (10, status_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                f"Frame: {frame_count} | Known: {len(known_faces)}",
                (10, status_y + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow("Simplified Attendance System", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    finally:
        # Stop all recordings
        print("[INFO] Stopping all video recordings...")
        for track_id, recorder in video_recorders.items():
            recorder.force_stop()

        cap.release()
        cv2.destroyAllWindows()

    print(f"\n[INFO] 📊 SESSION SUMMARY:")
    print(f"  Total frames processed: {frame_count}")
    print(f"  Frames with detections: {detection_count}")
    print(f"  Detection rate: {(detection_count/frame_count)*100:.1f}%")
    print(f"  Total recognitions: {recognition_count}")
    print(f"  Screenshots taken: {screenshot_count}")
    print(f"  Unique tracks created: {next_track_id - 1}")
    print(f"  Videos saved in: {PERSON_VIDEOS_DIR}")


if __name__ == "__main__":
    print(f"[INFO] 🚀 Simplified Attendance System")
    print(f"[INFO] InsightFace version: {insightface.__version__}")
    print(f"[INFO] OpenCV version: {cv2.__version__}")
    print(f"[INFO] Using distance-based tracking (no OpenCV trackers)")
    recognize()
