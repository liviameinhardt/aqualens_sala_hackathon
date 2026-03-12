# AquaLens AI

AquaLens AI is a desktop application for analyzing underwater video footage to detect and count fish. It uses a two-phase pipeline combining fast OpenCV heuristics with a custom-trained YOLO model for accurate fish detection and segmentation.

## Features

- **Video Import**: Drag-and-drop or file dialog support for video files (MP4, AVI, MKV, MOV, WMV, FLV)
- **Two-Phase Analysis Pipeline**:
  - **Phase 1 (Fast Scan)**: OpenCV-based blob detection and edge analysis to quickly identify frames with high fish density
  - **Phase 2 (Ranking)**: Frames are ranked by a combined fish suspicion score
  - **Phase 3 (YOLO Inference)**: Top candidate frames are processed with YOLOv26s-seg for accurate fish detection and segmentation
  - **Phase 4 (Decision)**: Final results showing detected fish with bounding boxes and segmentation masks
- **ROI Calibration**: Draw exclusion polygons to ignore specific areas (e.g., bubbles, equipment, PVC pipes)
- **Live Preview**: Real-time chart and video preview during scanning
- **Inference Gallery**: Scrollable grid showing all YOLO-annotated frames with detection statistics
- **Dark Theme UI**: Modern, cross-platform interface built with PySide6

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`:
  - PySide6 >= 6.6
  - opencv-python-headless >= 4.9
  - ultralytics >= 8.1
  - numpy >= 1.26
  - pyqtgraph >= 0.13

## Installation

1. Clone or download this repository

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the application:
```bash
python main.py
```

### Workflow

1. **Import Video**: Drag a video file onto the drop zone or click the browse button
2. **Configure Settings** (optional):
   - Adjust the analysis FPS (frames per second to sample)
   - Set the number of top-N candidate frames to analyze
   - Select the YOLO model
3. **Set ROI** (optional): Click "ROI Calibration" to draw an exclusion polygon for areas to ignore
4. **Scan**: Click "Scan" to run the fast OpenCV analysis
5. **Review**: View the best frame candidate and density plot
6. **Inference**: Click "Inference" to run YOLO detection on the top candidates
7. **Results**: Browse the inference gallery showing all annotated frames with fish counts

## Project Structure

```
aqualens/
├── main.py              # Application entry point
├── ui_main.py           # PySide6 UI components and main window
├── worker.py            # Background threads for scan and inference
├── analysis.py          # OpenCV fish detection heuristics (blob + edge)
├── sam3_yolo_train.ipynb # YOLO model training notebook
├── requirements.txt     # Python dependencies
└── yolov26s             # Custom-trained YOLO model weights
```

## Methodology

### Phase 1: Fast Frame Filtering (OpenCV)

The application samples video frames at the configured FPS and applies lightweight heuristics to identify frames likely containing fish:

#### Blob Detection
Uses OpenCV's `SimpleBlobDetector` with parameters tuned for fish-like shapes:
- **Area filter**: 200 - 30,000 pixels (filters tiny particles and large noise)
- **Circularity**: 0.1 - 0.9 (excludes perfectly round bubbles)
- **Convexity**: ≥ 0.3 (fish have moderately convex shapes)
- **Inertia ratio**: ≥ 0.1 (allows elongated shapes typical of fish)

#### Edge Density Analysis
Uses Canny edge detection (thresholds: 50, 150) to measure the ratio of edge pixels in the frame. Frames with more fish tend to have higher edge density.

#### Combined Score
The final frame score combines both metrics:
```
score = blob_count × 1.0 + edge_density × 100.0
```

### Phase 2: Ranking

All sampled frames are sorted by their fish suspicion score in descending order. The top-N candidates (default: 20) are selected for YOLO inference.

### Phase 3: YOLO Inference

The top candidate frames are processed through a custom-trained YOLOv26s segmentation model. This model detects:
- **Fish** (class 0) - with instance segmentation masks
- **PVC Pipes** (class 1) - equipment markers commonly found in BRUV footage

#### Model Training Pipeline

The YOLO model was trained using the following workflow (see `sam3_yolo_train.ipynb`):

1. **Zero-Shot Auto-Labeling with SAM 3**
   - Meta's Segment Anything Model 3 (SAM 3) was used for automatic dataset annotation
   - Text prompts: `"silver fish"`, `"white PVC pipe"`
   - Confidence threshold: 0.125

2. **Post-Processing**
   - **Fish NMS**: 75% IoU threshold to merge overlapping fish detections
   - **Pipe Selection**: Only the highest-confidence pipe detection is kept
   - **Pipe-Fish Filtering**: Fish detections with >20% overlap with pipes are removed

3. **Training Configuration**
   - Model: YOLOv26s-seg (segmentation variant)
   - Epochs: 100
   - Image size: 644×644
   - Optimizer: MuSGD (momentum-based SGD optimized for YOLO26)
   - Batch size: 16

### Phase 4: Results

The frame with the highest fish count from YOLO inference is highlighted as the "best" frame. All annotated frames are displayed in a scrollable gallery with:
- Segmentation masks overlaid on fish
- Detection count per frame
- OpenCV scan score for reference
- Rank indicator


