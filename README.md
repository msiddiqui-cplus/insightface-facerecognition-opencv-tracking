# InsightFace Attendance System with Video Recording

A comprehensive real-time face recognition attendance system that detects, recognizes, and tracks individuals while automatically recording personalized video compilations.

## 🚀 Features

Real-time Face Detection & Recognition using InsightFace buffalo_l model
Multi-person Tracking with custom distance-based algorithm
Automated Attendance Logging with timestamps and cooldown periods
Individual Video Recording - Creates separate video files for each detected person
Pre/Post Recording Buffer - Captures 5 seconds before detection + 3 seconds after
Automated Screenshot Capture - Collects evaluation screenshots at random intervals
Comprehensive Debug Output - Real-time similarity scores and system metrics
Robust Error Handling - Automatic cleanup and recovery mechanisms

## 📋 Requirements
System Requirements

Python 3.8+
Webcam or USB camera
4GB+ RAM recommended
CPU with good performance (GPU optional)

Python Dependencies
```bash
pip install opencv-python
pip install insightface
pip install numpy
pip install pillow
pip install onnxruntime
```
## 🏗️ Installation

Clone or download the project files
```
bash
git clone <repository-url>
cd insightface-attendance-system
```

### Create virtual environment (recommended)
```
bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Install dependencies
```
bash
pip install -r requirements.txt
```
### Create dataset directory structure
```
bash
mkdir dataset
mkdir dataset/person1
mkdir dataset/person2
```
(Add more persons as needed)

## 📂 Dataset Setup
Directory Structure
```
dataset/
├── marriam/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   ├── photo3.jpg
│   └── photo4.jpg

├── john_doe/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── img3.jpg
└── jane_smith/
    ├── face1.jpg
    ├── face2.jpg
    └── face3.jpg
```
## Dataset Guidelines

- 5-10 photos per person (minimum 3 recommended)
- High quality images with clear, well-lit faces
- Different angles and expressions for better recognition
- Supported formats: .jpg, .jpeg, .png, .bmp
- Face size: Should be clearly visible (not too small/far)
- Single face per image preferred

## 🚀 Usage
### Basic Usage
```
bash
python simplified_working_attendance.py
```
### Debug Mode
The system runs in debug mode by default, showing:
- Real-time similarity scores
- Track creation and updates
- Video recording notifications
- Recognition attempts

## ⚙️ Configuration
Key Parameters (in the script: isightface+bytetrack.py)
### Recognition settings
THRESHOLD = 0.3                    # Recognition confidence threshold (0.2-0.5)
COOLDOWN_SECONDS = 60             # Time between attendance logs for same person

### Video recording settings
RECORD_BUFFER_SECONDS = 5         # Pre-detection recording time
RECORD_AFTER_SECONDS = 3          # Post-detection recording time
VIDEO_FPS = 20                    # Output video frame rate
MAX_VIDEO_DURATION = 300          # Maximum single video length (5 minutes)

### Tracking settings
DISTANCE_THRESHOLD = 80           # Pixel distance for track association
MAX_FRAMES_LOST = 15             # Frames before considering track lost
MIN_FACE_SIZE = 25               # Minimum face size for detection


## 📁 Output Structure
```
project/
├── attendance_logs/              # Daily attendance records
│   └── 2025-08-21/
│       ├── marriam_track1_15-30-22.jpg
│       └── john_doe_track2_15-31-15.jpg
├── person_videos/               # Individual video recordings
│   ├── marriam/
│   │   ├── marriam_track1_20250821_153022.mp4
│   │   └── marriam_track3_20250821_154155.mp4
│   └── john_doe/
│       └── john_doe_track2_20250821_153145.mp4
├── evaluation_screenshots/      # System performance captures
│   ├── simplified-system-20250821_153150-01.jpg
│   └── simplified-system-20250821_153200-02.jpg
└── known_faces_simplified_embeddings.pkl  # Cached face embeddings
```




## 📊 Performance Metrics
The system provides real-time metrics:

Detection Rate: Percentage of frames with face detections
Recognition Count: Total number of recognition attempts
Active Tracks: Currently maintained person tracks
Video Recordings: Number of active video recordings

## Typical Performance

Detection Rate: 0.5-2% (normal for attendance scenario)
Recognition Accuracy: 85-95% (with proper dataset)
Processing Speed: 15-30 FPS (depending on hardware)

🔧 Troubleshooting
Common Issues
1. No Faces Detected

Check camera connection and permissions
Ensure good lighting conditions
Move closer to camera
Check if face is clearly visible

2. Poor Recognition Accuracy

Add more training images to dataset
Ensure training images are high quality
Lower recognition threshold: THRESHOLD = 0.25
Check similarity scores in debug output

3. No Videos Being Created

Ensure recognition is working (check console output)
Verify person_videos/ directory permissions
Check available disk space
Look for video recording notifications in console

4. System Running Slowly

### 🔬 Technical Details
Face Recognition Pipeline

Detection: InsightFace buffalo_l model detects faces and extracts 512D embeddings
Matching: Cosine similarity comparison with known face embeddings
Tracking: Distance-based algorithm associates detections across frames
Consensus: Multiple recognition attempts build confidence in identity

Distance-Based Tracking Algorithm
python# Track association based on pixel distance
distance = sqrt((x1-x2)^2 + (y1-y2)^2)
if distance < DISTANCE_THRESHOLD:
    # Associate with existing track
else:
    # Create new track
