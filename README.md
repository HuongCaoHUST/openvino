# YOLOv8 OpenVINO C++

YOLOv8 inference using OpenVINO (C++) and OpenCV.

## Requirements

- OpenVINO Runtime (see below for local archive setup)
- OpenCV
- CMake >= 3.15, C++17 compiler

## OpenVINO archive setup (Linux)

Download the OpenVINO C++ archive from:

https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.5.1/linux

Extract it into this directory:

```bash
tar -xzf openvino_toolkit_ubuntu22_2026.5.1.*_x86_64.tgz
```

Load the OpenVINO environment in every new terminal:

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
```

Build the project against the extracted archive:

```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Verify the binary links the archive runtime instead of the system one:

```bash
ldd build/yolo_ov | grep -i openvino
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
./build/yolo_ov yolov8n.onnx test.jpg [CPU|GPU|AUTO] [conf_thres] [nms_thres] [output]
```

With an exported YOLOv8 OpenVINO model:

```bash
./build/yolo_ov yolov8n_openvino_model/yolov8n.xml test.jpg CPU 0.25 0.45 result.jpg
```

- Argument 1: model path (`.onnx` or `.xml` from `yolov8n_openvino_model/`; pass the `.xml` file, not the directory)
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

## GStreamer element

The plugin in `gst-yolov8/` is based on the GStreamer `gst-template` (`GstBaseTransform`).

### Build

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
meson setup gst-yolov8/build gst-yolov8
meson compile -C gst-yolov8/build
```

### Inspect

```bash
GST_PLUGIN_PATH=$(pwd)/gst-yolov8/build/src /usr/bin/gst-inspect-1.0 yolov8
```

Use `/usr/bin/gst-inspect-1.0` and `/usr/bin/gst-launch-1.0` if a different GStreamer version is earlier in `PATH`.

### Run

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
GST_PLUGIN_PATH=$(pwd)/gst-yolov8/build/src /usr/bin/gst-launch-1.0 \
  filesrc location=test.jpg ! jpegdec ! videoconvert ! video/x-raw,format=BGR \
  ! yolov8 model-path=yolov8n_openvino_model/yolov8n.xml labels-path=labels.txt device=CPU \
  ! videoconvert ! jpegenc ! filesink location=gst_result.jpg
```

Element properties: `model-path`, `device`, `labels-path`, `conf-thres`, `nms-thres`, `draw`.

### Video example

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
GST_PLUGIN_PATH=$(pwd)/gst-yolov8/build/src /usr/bin/gst-launch-1.0 \
  filesrc location=004.mp4 ! qtdemux name=demux demux.video_0 ! h264parse ! avdec_h264 \
  ! videoconvert ! video/x-raw,format=BGR \
  ! yolov8 model-path=yolov8n_openvino_model/yolov8n.xml labels-path=labels.txt device=CPU \
  ! videoconvert ! video/x-raw,format=I420 \
  ! x264enc speed-preset=veryfast bitrate=8000 \
  ! h264parse ! mp4mux ! filesink location=004_out.mp4
```

To view the result directly on Wayland with FPS shown in the top-left corner:

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
GST_PLUGIN_PATH=$(pwd)/gst-yolov8/build/src /usr/bin/gst-launch-1.0 \
  filesrc location=004.mp4 ! qtdemux name=demux demux.video_0 ! h264parse ! avdec_h264 \
  ! videoconvert ! video/x-raw,format=BGR \
  ! yolov8 model-path=yolov8n_openvino_model/yolov8n.xml labels-path=labels.txt device=CPU conf-thres=0.25 nms-thres=0.45 draw=true show-fps=true \
  ! videoconvert ! waylandsink sync=false
```

For a live camera on Wayland, replace the source with `v4l2src device=/dev/video0` and add `! videoconvert ! video/x-raw,format=BGR` before `yolov8`.

The `yolov8` element also accepts `show-fps=false` to hide the FPS overlay.
