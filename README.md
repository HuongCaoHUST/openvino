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

## Quick run script

Run with default settings (Wayland output, CPU, `sync=true`, FPS overlay + OC-SORT tracking + 5-second stats on `004.mp4`):

```bash
./run_pipeline
```

Optionally pass another video file:

```bash
./run_pipeline bench/004_720p.mp4
```

`run_pipeline` auto-detects OpenVINO from `/opt/intel/openvino_2025.2.0/setupvars.sh`, an extracted `openvino_toolkit_*/setupvars.sh` in the project, or `/opt/intel/openvino_*/setupvars.sh`. To force a specific installation:

```bash
OPENVINO_SETUP=/opt/intel/openvino_2025.2.0/setupvars.sh ./run_pipeline
```

On Raspberry Pi 4B, `run_pipeline` and `run_pipeline_yolo26` automatically use the V4L2 hardware H.264 decoder (`v4l2h264dec`, `/dev/video10`) when available, falling back to software `avdec_h264`. To force a decoder:

```bash
H264_DECODER=v4l2h264dec ./run_pipeline
H264_DECODER=avdec_h264 ./run_pipeline
H264_DECODER=v4l2h264dec ./run_pipeline_yolo26
H264_DECODER=avdec_h264 ./run_pipeline_yolo26
```

The `yolov8` and `yolo26` elements accept `NV12`, `I420`, `NV21`, `YV12` and `BGR`. On the Pi hardware path the decoder output goes directly into the element (no `videoconvert` before the element): preprocessing converts YUV to normalized RGB directly into the model input tensor, and box/text/FPS overlays are drawn directly on the YUV planes. Only the display conversion after the element remains.

Run the same pipeline with the YOLO26 NMS-free element:

```bash
./run_pipeline_yolo26
./run_pipeline_yolo26 bench/004_720p.mp4
```
### GstShark debug

Run with GstShark tracing enabled (writes CTF trace files and a readable trace log under `gstshark_logs/<timestamp>/`):

```bash
./run_gstshark
./run_gstshark bench/004_720p.mp4
```

Or use the environment toggle with `run_pipeline`:

```bash
GSTSHARK=1 ./run_pipeline
```

Default tracers: `cpuusage;proctime;framerate;interlatency;scheduletime;queuelevel`. Override them if needed, for example:

```bash
GST_TRACERS="cpuusage;proctime;framerate" ./run_gstshark
```

Outputs in `gstshark_logs/<timestamp>/`:
- `datastream`, `metadata`: CTF files for GstShark tools / `babeltrace` / `gstshark-plot`.
- `gst_trace.log`: human-readable GStreamer tracer log (`proctime`, `cpuusage`, `framerate`, ...).
- The element's own `AI real / AI compensated / Display` stats are still printed to stdout.

### Visualize GstShark logs

Use `gstshark_view.py` to parse `gst_trace.log` into terminal summary tables and PNG charts:

```bash
python3 gstshark_view.py                                  # latest log under gstshark_logs/
python3 gstshark_view.py gstshark_logs/<timestamp>        # specific log folder
python3 gstshark_view.py gstshark_logs/<timestamp> -o out # custom output folder
```

Generated files in `<log dir>/visualization/`:
- `dashboard.png`: overview of proctime, CPU, framerate, interlatency
- `proctime.png`, `proctime_timeline.png`
- `framerate.png`, `cpuusage.png`
- `interlatency.png`, `scheduletime.png`
- `summary.txt`: text summary tables (avg/median/p95/max)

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

Element properties: `model-path`, `device`, `labels-path`, `conf-thres`, `nms-thres`, `draw`, `show-fps`, `async-infer`, `track`, `infer-interval`, `show-stats`.

Supported input/output formats (in-place): `NV12`, `I420`, `NV21`, `YV12`, `BGR`. On Raspberry Pi, pipe `v4l2h264dec` directly into `yolov8` without an upstream `videoconvert` to avoid the YUV→BGR→RGB round trip; keep `videoconvert` only before the sink if needed.

With `async-infer=true`, inference runs in a worker thread on the latest frame while frames pass through immediately; if inference is slower than the source (for example `device=CPU`), the video still renders at the source FPS (30 FPS) and bounding boxes update at the inference rate. Default is `async-infer=false` (synchronous, useful for benchmarks).

With `track=true`, a lightweight OC-SORT tracker (7-state Kalman filter + observation-centric momentum/recovery) keeps track IDs and predictively interpolates boxes between inference results. With `infer-interval=N` (async mode), inference runs every N frames (e.g., `infer-interval=8` simulates ~4 FPS inference at 30 FPS video). With `show-stats=true`, the element prints every 5 seconds:

```text
AI real: 22.4 fps | AI compensated: 30.0 fps | Display: 30.0 fps
```

- `AI real`: actual completed inference results per second.
- `AI compensated`: display frames per second that have tracker-output boxes (including interpolated/coasted boxes).
- `Display`: video frames per second through the element.

Measured on CPU full HD (`004.mp4`, `async-infer=true`, `track=true`, `sync=true`): AI real ~22.4 FPS, AI compensated ~30.0 FPS, Display ~30.0 FPS. Simulating 3–4 FPS with `infer-interval=8`: AI real ~3.8 FPS, AI compensated ~30.0 FPS, Display ~30.0 FPS. Tracked boxes are drawn in green with `#ID` labels.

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
  ! yolov8 model-path=yolov8n_openvino_model/yolov8n.xml labels-path=labels.txt device=GPU conf-thres=0.25 nms-thres=0.45 draw=true show-fps=true async-infer=true \
  ! videoconvert ! waylandsink sync=true
```

For a live camera on Wayland, replace the source with `v4l2src device=/dev/video0` and add `! videoconvert ! video/x-raw,format=BGR` before `yolov8`.

The `yolov8` element also accepts `show-fps=false` to hide the FPS overlay.

### CPU/GPU and sync notes

#### Device (`device=CPU|GPU|AUTO`)

Measured on this machine with `004.mp4` (1920x1080, 30 FPS, 510 frames):

| Device | Inference time | Pipeline throughput | Notes |
|---|---:|---:|---|
| `CPU` | ~41–44 ms/frame | ~19 FPS | Works, but slower than the 30 FPS source |
| `GPU` | ~21–23 ms/frame | ~39 FPS | Intel integrated GPU; fast enough for real time |
| `AUTO` | ~51–55 ms/frame | — | Slower than CPU on this machine; prefer explicit `GPU` |

Recommendation: use `device=GPU` for real-time video. If GPU is unavailable, use `CPU` with `sync=false` or lower the model input size / skip frames.

#### Sink sync flag (`waylandsink sync=true|false`)

- `sync=true`: the sink waits for each frame's PTS to match the pipeline clock. Playback keeps the original duration (30 FPS source → ~17 s), and frames are displayed at the source rate. If processing is slower than real time, late frames can be dropped (`waylandsink` default `max-lateness` is 5 ms), causing stutter. Use with `device=GPU` for smooth real-time viewing.
- `sync=false`: the sink does not wait for the clock and displays frames as fast as the pipeline produces them. Its duration can be shorter than the source (e.g. ~13 s for GPU, ~27 s for CPU), and the FPS overlay shows maximum processing throughput. Use for benchmarking, recording, or CPU preview.
- `sync=false` does not itself drop frames; it removes clock pacing/backpressure. `sync=true` may drop frames only when the pipeline cannot keep up with the source timestamps.
- The FPS overlay is a smoothed (EMA) measure of the processing rate inside `yolov8`, so with `sync=true` it is capped near the source FPS, while `sync=false` reports the actual processing throughput.

### Resolution benchmark

Generated resized versions of `004.mp4` are in `bench/` (all 30 FPS, 510 frames, ~17 s). Measured with `device=GPU`, `waylandsink`/`fakesink sync=false`, single run per file (includes pipeline/model startup):

| Video | Resolution | Model | Time | Throughput |
|---|---|---:|---:|---:|
| `bench/004_240p.mp4` | 426×240 | YOLOv8n | 8053 ms | ~63.3 FPS |
| `bench/004_240p.mp4` | 426×240 | YOLO26n | 8728 ms | ~58.4 FPS |
| `bench/004_360p.mp4` | 640×360 | YOLOv8n | 7988 ms | ~63.8 FPS |
| `bench/004_360p.mp4` | 640×360 | YOLO26n | 8379 ms | ~60.9 FPS |
| `bench/004_480p.mp4` | 854×480 | YOLOv8n | 8458 ms | ~60.3 FPS |
| `bench/004_480p.mp4` | 854×480 | YOLO26n | 9066 ms | ~56.3 FPS |
| `bench/004_720p.mp4` | 1280×720 | YOLOv8n | 8419 ms | ~60.6 FPS |
| `bench/004_720p.mp4` | 1280×720 | YOLO26n | 9328 ms | ~54.7 FPS |
| `bench/004_1080p.mp4` | 1920×1080 | YOLOv8n | 9446 ms | ~54.0 FPS |
| `bench/004_1080p.mp4` | 1920×1080 | YOLO26n | 10337 ms | ~49.3 FPS |

Resolution has a small effect on throughput because inference on the fixed 640×640 model input dominates; even 1080p runs well above the 30 FPS source rate.

## YOLO26 GStreamer element (NMS-free)

YOLO26 uses an end-to-end head (`end2end=true` by default), so its OpenVINO export outputs
`[1, 300, 6]` rows of `[x1, y1, x2, y2, conf, class_id]` already selected by top-k.
There is no NMS step and no `nms-thres` property; the element only filters by `conf-thres`.

Export a YOLO26 model to OpenVINO:

```bash
python3 -c "from ultralytics import YOLO; YOLO('yolo26n.pt').export(format='openvino', imgsz=640, end2end=True)"
```

This creates `yolo26n_openvino_model/yolo26n.xml` (and `yolo26n_openvino_model/metadata.yaml`
with `end2end: true`).

### Build

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
meson setup gst-yolo26/build gst-yolo26
meson compile -C gst-yolo26/build
```

### Inspect

```bash
GST_PLUGIN_PATH=$(pwd)/gst-yolo26/build/src /usr/bin/gst-inspect-1.0 yolo26
```

### Run

Quick script (Wayland, CPU, `sync=true`, FPS overlay + OC-SORT tracking + 5-second stats on `004.mp4`):

```bash
./run_pipeline_yolo26
./run_pipeline_yolo26 bench/004_720p.mp4
```

Image test:

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
GST_PLUGIN_PATH=$(pwd)/gst-yolo26/build/src /usr/bin/gst-launch-1.0 \
  filesrc location=test.jpg ! jpegdec ! videoconvert ! video/x-raw,format=BGR \
  ! yolo26 model-path=yolo26n_openvino_model/yolo26n.xml labels-path=labels.txt device=CPU \
  ! videoconvert ! jpegenc ! filesink location=gst_yolo26_result.jpg
```

Video with async inference + OC-SORT tracking:

```bash
source openvino_toolkit_ubuntu22_2026.5.1.*/setupvars.sh
GST_PLUGIN_PATH=$(pwd)/gst-yolo26/build/src /usr/bin/gst-launch-1.0 \
  filesrc location=004.mp4 ! qtdemux name=demux demux.video_0 ! h264parse ! avdec_h264 \
  ! videoconvert ! video/x-raw,format=BGR \
  ! yolo26 model-path=yolo26n_openvino_model/yolo26n.xml labels-path=labels.txt device=GPU \
    conf-thres=0.25 draw=true show-fps=true async-infer=true track=true show-stats=true \
  ! videoconvert ! waylandsink sync=true
```

Element properties: `model-path`, `device`, `labels-path`, `conf-thres`, `draw`, `show-fps`,
`async-infer`, `track`, `infer-interval`, `show-stats`. The element also accepts models
exported with `end2end=false` as a fallback, but the NMS-free `end2end=true` export is the
intended/default path for YOLO26.

Supported in-place formats: `NV12`, `I420`, `NV21`, `YV12`, `BGR`. On Raspberry Pi,
`run_pipeline_yolo26` uses `v4l2h264dec` and pipes its `NV12/I420` output directly into
`yolo26` without an upstream `videoconvert`; YUV→RGB preprocessing and overlay drawing are
done directly from the YUV planes.
