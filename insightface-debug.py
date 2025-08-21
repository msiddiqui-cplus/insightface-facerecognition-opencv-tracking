import cv2
import numpy as np
import pickle
import insightface
from insightface.app import FaceAnalysis
from pathlib import Path

# Config
DATASET_DIR = "dataset"
THRESHOLD = 0.4
EMBEDDINGS_CACHE_FILE = "known_faces_insightface_opencv_embeddings.pkl"

# Initialize InsightFace
print("[INFO] Initializing InsightFace...")
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
print("[INFO] InsightFace initialized successfully")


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


def load_known_faces_debug():
    print(f"\n[DEBUG] Loading dataset from: {DATASET_DIR}")
    dataset_path = Path(DATASET_DIR)

    if not dataset_path.exists():
        print(f"[ERROR] Dataset directory {DATASET_DIR} does not exist!")
        return []

    print("[INFO] Generating face embeddings using InsightFace...")
    known_faces = []

    for person_dir in dataset_path.iterdir():
        if person_dir.is_dir():
            print(f"\n[DEBUG] Processing person: {person_dir.name}")
            embeddings = []
            image_count = 0

            for img_file in person_dir.glob("*.*"):
                if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                    image_count += 1
                    print(f"  Processing: {img_file.name}")
                    emb = preprocess_image(img_file)
                    if emb is not None:
                        embeddings.append(emb)
                        print(f"    ✅ Embedding extracted successfully")
                    else:
                        print(f"    ❌ Failed to extract embedding")

            print(
                f"  Total images: {image_count}, Successful embeddings: {len(embeddings)}"
            )

            if embeddings:
                mean_emb = np.mean(embeddings, axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                known_faces.append((person_dir.name, mean_emb))
                print(f"  ✅ Created averaged embedding for {person_dir.name}")
            else:
                print(f"  ❌ No valid embeddings for {person_dir.name}")

    print(f"\n[INFO] Total persons loaded: {len(known_faces)}")
    for name, _ in known_faces:
        print(f"  - {name}")

    return known_faces


def cosine_similarity(emb1, emb2):
    emb1_norm = emb1 / np.linalg.norm(emb1)
    emb2_norm = emb2 / np.linalg.norm(emb2)
    return np.dot(emb1_norm, emb2_norm)


def recognize_face_debug(embedding, known_faces):
    """Recognize a face from its embedding with detailed debug info"""
    print(f"\n[DEBUG] Recognition attempt:")
    print(f"  Input embedding shape: {embedding.shape}")

    best_name = "Unknown"
    best_similarity = -1
    all_similarities = []

    for name, known_emb in known_faces:
        similarity = cosine_similarity(embedding, known_emb)
        all_similarities.append((name, similarity))
        print(f"  {name}: similarity = {similarity:.4f}")

        if similarity > best_similarity:
            best_similarity = similarity
            best_name = name

    print(f"  Best match: {best_name} (similarity: {best_similarity:.4f})")
    print(f"  Threshold: {THRESHOLD}")

    if best_similarity > THRESHOLD:
        print(f"  ✅ RECOGNIZED as {best_name}")
        return best_name, best_similarity
    else:
        print(f"  ❌ NOT RECOGNIZED (below threshold)")
        return "Unknown", best_similarity


def main():
    # Load known faces
    known_faces = load_known_faces_debug()

    if not known_faces:
        print("[ERROR] No known faces found! Check your dataset.")
        return

    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open camera")
        return

    print(f"\n[INFO] Starting debug recognition...")
    print(f"[INFO] Press 'q' to quit, 'r' to force recognition attempt")

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            key = cv2.waitKey(1) & 0xFF

            # Detect faces
            faces = app.get(frame)

            # Draw all detected faces
            for i, face in enumerate(faces):
                box = face.bbox.astype(int)
                x1, y1, x2, y2 = box

                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Get embedding and recognize
                embedding = face.embedding
                identity, confidence = recognize_face_debug(embedding, known_faces)

                # Color based on recognition
                if identity != "Unknown":
                    color = (0, 255, 0)  # Green for recognized
                    text = f"{identity}: {confidence:.3f}"
                else:
                    color = (0, 0, 255)  # Red for unknown
                    text = f"Unknown: {confidence:.3f}"

                cv2.putText(
                    frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                )

            # Add status
            status_text = f"Faces: {len(faces)} | Frame: {frame_count}"
            cv2.putText(
                frame,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                "Press 'q' to quit, 'r' to force recognition",
                (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Debug Face Recognition", frame)

            # Force recognition on 'r' key
            if key == ord("r") and len(faces) > 0:
                print(
                    f"\n[MANUAL] Force recognition triggered - {len(faces)} face(s) detected"
                )
                for i, face in enumerate(faces):
                    print(f"\n--- Face {i+1} ---")
                    embedding = face.embedding
                    identity, confidence = recognize_face_debug(embedding, known_faces)

            if key == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Test interrupted")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
