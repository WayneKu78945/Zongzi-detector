[Zongzi-classifier_README.md](https://github.com/user-attachments/files/37012352/Zongzi-classifier_README.md)
# Zongzi Classifier

A computer vision project for detecting **Zongzi (粽子)**, a traditional rice dumpling, in images and videos using a trained **YOLOv8x** object detection model.

The project demonstrates YOLO-format bounding-box annotation, deep learning-based object detection, and deployment of a trained PyTorch checkpoint for inference.

## Features

- Detect Zongzi and localize them with bounding boxes.
- Display the predicted class name, confidence score, and bounding-box coordinates.
- Process individual images, image folders, video files, and live webcam input.
- Save annotated images or videos for visual inspection.
- Configure the confidence threshold, input image size, and CPU or GPU inference device.

## Model and Data

| Item | Description |
| --- | --- |
| Model | YOLOv8x |
| Task | Single-class object detection |
| Checkpoint | `yolo8x default best.pt` |
| Weight storage | Git Large File Storage (Git LFS), approximately 130 MB |
| Annotation file | `data.txt` |
| Available annotations | 242 bounding-box annotation rows, all class ID 0 |

The annotations follow the YOLO bounding-box format:

```text
class_id x_center y_center width height
```

Coordinates are normalized relative to image dimensions. The inference script reads class names directly from the trained checkpoint rather than hard-coding them.

Although the repository is named Zongzi Classifier, the task uses object detection: it predicts the location of each detected object, rather than assigning a single class to an entire image.

## Getting Started

### 1. Clone the repository and download the model

Install Git LFS first, then run:

```bash
git lfs install
git clone https://github.com/WayneKu78945/Zongzi-classifier.git
cd Zongzi-classifier
git lfs pull
```

Ensure that `yolo8x default best.pt` is the full binary checkpoint rather than a small Git LFS pointer file.

### 2. Install dependencies

Use a Python environment supported by Ultralytics:

```bash
python -m pip install ultralytics
```

For GPU inference, use a CUDA-compatible PyTorch installation and drivers.

### 3. Run inference

Detect objects in an image:

```bash
python predict.py image.jpg
```

Process an image folder:

```bash
python predict.py images/
```

Analyze a video:

```bash
python predict.py video.mp4
```

Use the default webcam and display results:

```bash
python predict.py 0 --show --no-save
```

Press Ctrl+C in the terminal to stop webcam inference.

Customize inference settings:

```bash
python predict.py image.jpg --conf 0.5 --imgsz 640 --device cpu
```

Use a GPU (if available):

```bash
python predict.py image.jpg --device 0
```

The script automatically locates the repository's checkpoint relative to the script file. A different trusted YOLO detection checkpoint can be supplied using `--weights`.

## Output

The terminal reports the number of detections per processed image or video frame, predicted class names, confidence scores, and pixel-space bounding-box coordinates (`x1, y1, x2, y2`).

Annotated images and videos are saved by default under `runs/detect/predict/`. Subsequent runs may use incremented folder names such as `predict2`. Use `--no-save` to disable output saving or `--show` to open a local display window.

The total detection count across video frames is not a count of unique physical objects.

## Project Structure

```text
Zongzi-classifier/
├── .gitattributes             # Git LFS configuration
├── data.txt                   # YOLO-format bounding-box annotations
├── yolo8x default best.pt     # Trained model checkpoint
├── predict.py                 # Detection inference script
└── README.md
```

## Technologies

- Python
- Ultralytics YOLOv8x
- PyTorch
- Computer vision and object detection
- Git LFS

## Current Status

The repository contains the trained model and annotation data, together with an inference script. The complete training images, dataset configuration, and measured evaluation results are not included, so the model's training cannot be fully reproduced from this repository alone.
