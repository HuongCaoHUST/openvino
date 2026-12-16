# YOLOv8 OpenVINO C++

YOLOv8 inference using OpenVINO (C++) and OpenCV.

## Requirements

- OpenVINO Runtime
- OpenCV
- CMake >= 3.15, C++17 compiler

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
./build/yolo_ov yolov8n.onnx test.jpg [CPU|GPU|AUTO] [conf_thres] [nms_thres] [output]
```

- Argument 1: model path (`.onnx` or converted `.xml`)
- Argument 2: input image
- Argument 3 (optional): device, defaults to `CPU`
- Argument 4 (optional): confidence threshold in `[0, 1]`, defaults to `0.25`
- Argument 5 (optional): NMS threshold in `[0, 1]`, defaults to `0.45`
- Argument 6 (optional): output image path, defaults to `result.jpg`

Example:

```bash
./build/yolo_ov yolov8n.onnx test.jpg CPU 0.3 0.5 out.jpg
```

Class names are loaded from `labels.txt` (80 COCO classes, one per line) in the working directory.
