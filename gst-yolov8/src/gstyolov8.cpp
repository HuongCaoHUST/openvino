#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <gst/gst.h>
#include <gst/base/base.h>
#include <gst/video/video.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gstyolov8.h"
#include "ocsort_tracker.hpp"

class AsyncInferWorker {
public:
    struct Result {
        std::vector<Detection> detections;
        double timestamp = 0.0;
        uint64_t sequence = 0;
    };

    explicit AsyncInferWorker(YoloDetector* detector) : detector_(detector) {}

    ~AsyncInferWorker() {
        stop();
    }

    void start() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (running_) {
            return;
        }
        running_ = true;
        thread_ = std::thread(&AsyncInferWorker::run, this);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!running_) {
                return;
            }
            running_ = false;
            has_pending_ = false;
        }
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        latest_ = Result{};
        fetched_sequence_ = 0;
        pending_ = cv::Mat();
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        has_pending_ = false;
        pending_ = cv::Mat();
        latest_ = Result{};
        fetched_sequence_ = 0;
    }

    void submit(const cv::Mat& frame, double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_) {
            return;
        }
        pending_ = frame.clone();
        pending_timestamp_ = timestamp;
        has_pending_ = true;
        cv_.notify_one();
    }

    bool fetchLatest(Result& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (latest_.sequence == 0 || latest_.sequence == fetched_sequence_) {
            return false;
        }
        out = latest_;
        fetched_sequence_ = latest_.sequence;
        return true;
    }

    std::vector<Detection> detections() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return latest_.detections;
    }

    uint64_t completedCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return completed_count_;
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (running_) {
            cv_.wait(lock, [this] { return !running_ || has_pending_; });
            if (!running_) {
                break;
            }
            cv::Mat frame = std::move(pending_);
            const double timestamp = pending_timestamp_;
            has_pending_ = false;
            pending_ = cv::Mat();
            lock.unlock();

            std::vector<Detection> result;
            try {
                result = detector_->detect(frame);
            } catch (const std::exception&) {
                result.clear();
            }

            lock.lock();
            if (!running_) {
                break;
            }
            latest_.detections = std::move(result);
            latest_.timestamp = timestamp;
            completed_count_ += 1;
            latest_.sequence = completed_count_;
        }
    }

    YoloDetector* detector_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;
    bool running_ = false;
    bool has_pending_ = false;
    cv::Mat pending_;
    double pending_timestamp_ = 0.0;
    Result latest_;
    uint64_t completed_count_ = 0;
    uint64_t fetched_sequence_ = 0;
};

GST_DEBUG_CATEGORY_STATIC(gst_yolov8_debug);
#define GST_CAT_DEFAULT gst_yolov8_debug

enum {
    PROP_0,
    PROP_MODEL_PATH,
    PROP_DEVICE,
    PROP_LABELS_PATH,
    PROP_CONF_THRES,
    PROP_NMS_THRES,
    PROP_DRAW,
    PROP_SHOW_FPS,
    PROP_ASYNC_INFER,
    PROP_TRACK,
    PROP_INFER_INTERVAL,
    PROP_SHOW_STATS,
};

static GstStaticPadTemplate sink_template = GST_STATIC_PAD_TEMPLATE(
    "sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS("video/x-raw, format=BGR, width=[1, MAX], height=[1, MAX]"));

static GstStaticPadTemplate src_template = GST_STATIC_PAD_TEMPLATE(
    "src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS("video/x-raw, format=BGR, width=[1, MAX], height=[1, MAX]"));

#define gst_yolov8_parent_class parent_class
G_DEFINE_TYPE(GstYolov8, gst_yolov8, GST_TYPE_BASE_TRANSFORM);

GST_ELEMENT_REGISTER_DEFINE(yolov8, "yolov8", GST_RANK_NONE, GST_TYPE_YOLOV8);

static void gst_yolov8_set_property(GObject* object,
                                    guint prop_id,
                                    const GValue* value,
                                    GParamSpec* pspec);
static void gst_yolov8_get_property(GObject* object,
                                    guint prop_id,
                                    GValue* value,
                                    GParamSpec* pspec);
static void gst_yolov8_finalize(GObject* object);
static gboolean gst_yolov8_start(GstBaseTransform* base);
static gboolean gst_yolov8_stop(GstBaseTransform* base);
static gboolean gst_yolov8_set_caps(GstBaseTransform* base,
                                    GstCaps* incaps,
                                    GstCaps* outcaps);
static GstFlowReturn gst_yolov8_transform_ip(GstBaseTransform* base, GstBuffer* buf);

static void gst_yolov8_class_init(GstYolov8Class* klass) {
    GObjectClass* gobject_class = G_OBJECT_CLASS(klass);
    GstElementClass* gstelement_class = GST_ELEMENT_CLASS(klass);
    GstBaseTransformClass* gstbasetransform_class = GST_BASE_TRANSFORM_CLASS(klass);

    gobject_class->set_property = gst_yolov8_set_property;
    gobject_class->get_property = gst_yolov8_get_property;
    gobject_class->finalize = gst_yolov8_finalize;

    g_object_class_install_property(
        gobject_class,
        PROP_MODEL_PATH,
        g_param_spec_string(
            "model-path",
            "Model path",
            "Path to the YOLOv8 OpenVINO XML model",
            "yolov8n_openvino_model/yolov8n.xml",
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_DEVICE,
        g_param_spec_string(
            "device",
            "Device",
            "OpenVINO inference device (CPU, GPU, AUTO)",
            "CPU",
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_LABELS_PATH,
        g_param_spec_string(
            "labels-path",
            "Labels path",
            "Path to the class labels file",
            "labels.txt",
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_CONF_THRES,
        g_param_spec_float(
            "conf-thres",
            "Confidence threshold",
            "Minimum confidence threshold",
            0.0f,
            1.0f,
            0.25f,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_NMS_THRES,
        g_param_spec_float(
            "nms-thres",
            "NMS threshold",
            "Non-maximum suppression threshold",
            0.0f,
            1.0f,
            0.45f,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_DRAW,
        g_param_spec_boolean(
            "draw",
            "Draw",
            "Draw detected bounding boxes on frames",
            TRUE,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_SHOW_FPS,
        g_param_spec_boolean(
            "show-fps",
            "Show FPS",
            "Draw the current processing FPS in the top-left corner",
            TRUE,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_ASYNC_INFER,
        g_param_spec_boolean(
            "async-infer",
            "Async inference",
            "Run inference on the latest frame in a worker thread so preview keeps source FPS",
            FALSE,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_TRACK,
        g_param_spec_boolean(
            "track",
            "Track",
            "Track detections with OC-SORT and interpolate boxes between detections",
            FALSE,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_INFER_INTERVAL,
        g_param_spec_int(
            "infer-interval",
            "Inference interval",
            "Run inference every N frames when async-infer is enabled",
            1,
            1000,
            1,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));
    g_object_class_install_property(
        gobject_class,
        PROP_SHOW_STATS,
        g_param_spec_boolean(
            "show-stats",
            "Show stats",
            "Print 5-second AI real/compensated/display FPS statistics",
            TRUE,
            static_cast<GParamFlags>(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS)));

    gst_element_class_set_details_simple(
        gstelement_class,
        "YOLOv8 OpenVINO detector",
        "Filter/Video",
        "Runs YOLOv8 inference on video frames using OpenVINO",
        "OpenVINO Course");

    gst_element_class_add_pad_template(gstelement_class,
                                       gst_static_pad_template_get(&src_template));
    gst_element_class_add_pad_template(gstelement_class,
                                       gst_static_pad_template_get(&sink_template));

    gstbasetransform_class->start = GST_DEBUG_FUNCPTR(gst_yolov8_start);
    gstbasetransform_class->stop = GST_DEBUG_FUNCPTR(gst_yolov8_stop);
    gstbasetransform_class->set_caps = GST_DEBUG_FUNCPTR(gst_yolov8_set_caps);
    gstbasetransform_class->transform_ip = GST_DEBUG_FUNCPTR(gst_yolov8_transform_ip);

    GST_DEBUG_CATEGORY_INIT(gst_yolov8_debug, "yolov8", 0, "YOLOv8 OpenVINO detector");
}

static void gst_yolov8_init(GstYolov8* self) {
    self->model_path = g_strdup("yolov8n_openvino_model/yolov8n.xml");
    self->device = g_strdup("CPU");
    self->labels_path = g_strdup("labels.txt");
    self->conf_thres = 0.25f;
    self->nms_thres = 0.45f;
    self->draw = TRUE;
    self->show_fps = TRUE;
    self->async_infer = FALSE;
    self->track = FALSE;
    self->infer_interval = 1;
    self->show_stats = TRUE;
    gst_video_info_init(&self->info);
    self->detector = nullptr;
    self->worker = nullptr;
    self->tracker = nullptr;
    self->last_frame_us = 0;
    self->fps = 0.0;
    self->has_last_frame = FALSE;
    self->last_timestamp = -1.0;
    self->fallback_time = 0.0;
    self->frame_count = 0;
    self->stats_window_start_us = 0;
    self->stats_display_frames = 0;
    self->stats_compensated_frames = 0;
    self->stats_real_ai_frames = 0;
    self->last_worker_completed = 0;

    gst_base_transform_set_in_place(GST_BASE_TRANSFORM(self), TRUE);
}

static void gst_yolov8_finalize(GObject* object) {
    GstYolov8* self = GST_YOLOV8(object);
    delete self->worker;
    self->worker = nullptr;
    delete self->tracker;
    self->tracker = nullptr;
    delete self->detector;
    self->detector = nullptr;
    g_free(self->model_path);
    g_free(self->device);
    g_free(self->labels_path);
    G_OBJECT_CLASS(gst_yolov8_parent_class)->finalize(object);
}

static void gst_yolov8_set_property(GObject* object,
                                    guint prop_id,
                                    const GValue* value,
                                    GParamSpec* pspec) {
    GstYolov8* self = GST_YOLOV8(object);

    switch (prop_id) {
        case PROP_MODEL_PATH:
            g_free(self->model_path);
            self->model_path = g_value_dup_string(value);
            break;
        case PROP_DEVICE:
            g_free(self->device);
            self->device = g_value_dup_string(value);
            break;
        case PROP_LABELS_PATH:
            g_free(self->labels_path);
            self->labels_path = g_value_dup_string(value);
            break;
        case PROP_CONF_THRES:
            self->conf_thres = g_value_get_float(value);
            break;
        case PROP_NMS_THRES:
            self->nms_thres = g_value_get_float(value);
            break;
        case PROP_DRAW:
            self->draw = g_value_get_boolean(value);
            break;
        case PROP_SHOW_FPS:
            self->show_fps = g_value_get_boolean(value);
            break;
        case PROP_ASYNC_INFER:
            self->async_infer = g_value_get_boolean(value);
            break;
        case PROP_TRACK:
            self->track = g_value_get_boolean(value);
            break;
        case PROP_INFER_INTERVAL:
            self->infer_interval = g_value_get_int(value);
            break;
        case PROP_SHOW_STATS:
            self->show_stats = g_value_get_boolean(value);
            break;
        default:
            G_OBJECT_WARN_INVALID_PROPERTY_ID(object, prop_id, pspec);
            break;
    }
}

static void gst_yolov8_get_property(GObject* object,
                                    guint prop_id,
                                    GValue* value,
                                    GParamSpec* pspec) {
    GstYolov8* self = GST_YOLOV8(object);

    switch (prop_id) {
        case PROP_MODEL_PATH:
            g_value_set_string(value, self->model_path);
            break;
        case PROP_DEVICE:
            g_value_set_string(value, self->device);
            break;
        case PROP_LABELS_PATH:
            g_value_set_string(value, self->labels_path);
            break;
        case PROP_CONF_THRES:
            g_value_set_float(value, self->conf_thres);
            break;
        case PROP_NMS_THRES:
            g_value_set_float(value, self->nms_thres);
            break;
        case PROP_DRAW:
            g_value_set_boolean(value, self->draw);
            break;
        case PROP_SHOW_FPS:
            g_value_set_boolean(value, self->show_fps);
            break;
        case PROP_ASYNC_INFER:
            g_value_set_boolean(value, self->async_infer);
            break;
        case PROP_TRACK:
            g_value_set_boolean(value, self->track);
            break;
        case PROP_INFER_INTERVAL:
            g_value_set_int(value, self->infer_interval);
            break;
        case PROP_SHOW_STATS:
            g_value_set_boolean(value, self->show_stats);
            break;
        default:
            G_OBJECT_WARN_INVALID_PROPERTY_ID(object, prop_id, pspec);
            break;
    }
}

static gboolean gst_yolov8_start(GstBaseTransform* base) {
    GstYolov8* self = GST_YOLOV8(base);

    delete self->worker;
    self->worker = nullptr;
    delete self->tracker;
    self->tracker = nullptr;
    delete self->detector;
    self->detector = nullptr;

    if (self->model_path == nullptr || self->model_path[0] == '\0') {
        GST_ERROR_OBJECT(self, "model-path must be set");
        return FALSE;
    }
    if (self->device == nullptr || self->device[0] == '\0') {
        GST_ERROR_OBJECT(self, "device must be set");
        return FALSE;
    }
    if (self->labels_path == nullptr || self->labels_path[0] == '\0') {
        GST_ERROR_OBJECT(self, "labels-path must be set");
        return FALSE;
    }

    try {
        self->detector = new YoloDetector(self->model_path,
                                          self->device,
                                          self->labels_path,
                                          self->conf_thres,
                                          self->nms_thres);
    } catch (const std::exception& e) {
        GST_ERROR_OBJECT(self, "Failed to initialize detector: %s", e.what());
        return FALSE;
    }

    self->last_frame_us = 0;
    self->fps = 0.0;
    self->has_last_frame = FALSE;
    self->last_timestamp = -1.0;
    self->fallback_time = 0.0;
    self->frame_count = 0;
    self->stats_window_start_us = 0;
    self->stats_display_frames = 0;
    self->stats_compensated_frames = 0;
    self->stats_real_ai_frames = 0;
    self->last_worker_completed = 0;

    if (self->track) {
        self->tracker = new OcSortTracker();
    }
    if (self->async_infer) {
        self->worker = new AsyncInferWorker(self->detector);
        self->worker->start();
    }

    GST_DEBUG_OBJECT(self, "Loaded model %s on %s", self->model_path, self->device);
    return TRUE;
}

static gboolean gst_yolov8_stop(GstBaseTransform* base) {
    GstYolov8* self = GST_YOLOV8(base);
    delete self->worker;
    self->worker = nullptr;
    delete self->tracker;
    self->tracker = nullptr;
    delete self->detector;
    self->detector = nullptr;
    return TRUE;
}

static gboolean gst_yolov8_set_caps(GstBaseTransform* base,
                                    GstCaps* incaps,
                                    GstCaps* outcaps) {
    GstYolov8* self = GST_YOLOV8(base);
    (void)outcaps;
    if (!gst_video_info_from_caps(&self->info, incaps)) {
        GST_ERROR_OBJECT(self, "Failed to parse input caps");
        return FALSE;
    }
    if (self->tracker != nullptr) {
        self->tracker->reset();
    }
    if (self->worker != nullptr) {
        self->worker->reset();
        self->last_worker_completed = self->worker->completedCount();
    }
    self->last_timestamp = -1.0;
    self->fallback_time = 0.0;
    return TRUE;
}

static GstFlowReturn gst_yolov8_transform_ip(GstBaseTransform* base, GstBuffer* buf) {
    GstYolov8* self = GST_YOLOV8(base);
    if (self->detector == nullptr) {
        GST_ERROR_OBJECT(self, "Detector is not initialized");
        return GST_FLOW_ERROR;
    }

    GstVideoFrame frame;
    if (!gst_video_frame_map(&frame, &self->info, buf, GST_MAP_READWRITE)) {
        GST_ERROR_OBJECT(self, "Failed to map video frame");
        return GST_FLOW_ERROR;
    }

    cv::Mat image(static_cast<int>(GST_VIDEO_FRAME_HEIGHT(&frame)),
                  static_cast<int>(GST_VIDEO_FRAME_WIDTH(&frame)),
                  CV_8UC3,
                  GST_VIDEO_FRAME_PLANE_DATA(&frame, 0),
                  static_cast<size_t>(GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0)));

    double timestamp = 0.0;
    const GstClockTime pts = GST_BUFFER_PTS(buf);
    if (GST_CLOCK_TIME_IS_VALID(pts)) {
        timestamp = static_cast<double>(pts) / static_cast<double>(GST_SECOND);
    } else {
        const gint fps_n = GST_VIDEO_INFO_FPS_N(&self->info);
        const gint fps_d = GST_VIDEO_INFO_FPS_D(&self->info);
        const double fps = (fps_n > 0 && fps_d > 0) ? static_cast<double>(fps_n) / fps_d : 30.0;
        timestamp = self->fallback_time;
        self->fallback_time += 1.0 / fps;
    }

    if (self->last_timestamp >= 0.0 && timestamp + 0.25 < self->last_timestamp) {
        if (self->tracker != nullptr) {
            self->tracker->reset();
        }
        if (self->worker != nullptr) {
            self->worker->reset();
            self->last_worker_completed = self->worker->completedCount();
        }
    }
    self->last_timestamp = timestamp;
    self->frame_count += 1;
    self->stats_display_frames += 1;

    std::vector<Detection> detections;
    std::vector<TrackedObject> tracked;

    if (self->worker != nullptr) {
        const gint interval = std::max(1, self->infer_interval);
        if (self->frame_count % static_cast<guint64>(interval) == 0) {
            self->worker->submit(image, timestamp);
        }

        AsyncInferWorker::Result latest;
        if (self->worker->fetchLatest(latest) && self->tracker != nullptr) {
            self->tracker->update(latest.detections, latest.timestamp);
        }

        const uint64_t completed = self->worker->completedCount();
        if (completed >= self->last_worker_completed) {
            self->stats_real_ai_frames += completed - self->last_worker_completed;
        }
        self->last_worker_completed = completed;

        if (self->tracker != nullptr) {
            tracked = self->tracker->predict(timestamp);
        } else {
            detections = self->worker->detections();
        }
    } else {
        try {
            detections = self->detector->detect(image);
        } catch (const std::exception& e) {
            GST_ERROR_OBJECT(self, "Inference failed: %s", e.what());
            gst_video_frame_unmap(&frame);
            return GST_FLOW_ERROR;
        }
        self->stats_real_ai_frames += 1;
        if (self->tracker != nullptr) {
            self->tracker->update(detections, timestamp);
            tracked = self->tracker->predict(timestamp);
        }
    }

    if (self->tracker != nullptr && !tracked.empty()) {
        self->stats_compensated_frames += 1;
    }

    const gint64 now_us = g_get_monotonic_time();
    if (self->has_last_frame && now_us > self->last_frame_us) {
        const gdouble dt = (now_us - self->last_frame_us) / 1e6;
        if (dt > 0.0) {
            const gdouble inst_fps = 1.0 / dt;
            self->fps = self->fps > 0.0 ? self->fps * 0.9 + inst_fps * 0.1 : inst_fps;
        }
    }
    self->last_frame_us = now_us;
    self->has_last_frame = TRUE;

    if (self->draw) {
        if (self->tracker != nullptr) {
            for (const TrackedObject& object : tracked) {
                cv::Rect box(cvRound(object.box.x),
                             cvRound(object.box.y),
                             cvRound(object.box.width),
                             cvRound(object.box.height));
                box &= cv::Rect(0, 0, image.cols, image.rows);
                if (box.area() <= 0) {
                    continue;
                }
                const cv::Scalar color(0, 255, 0);
                const std::string label = self->detector->labelFor(object.class_id) + " #" +
                                          std::to_string(object.track_id) + " " +
                                          cv::format("%.2f", object.conf);
                cv::rectangle(image, box, color, 2);
                cv::putText(image, label, {box.x, std::max(box.y - 5, 10)},
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
            }
        } else {
            for (const Detection& det : detections) {
                const std::string label = self->detector->labelFor(det.class_id) + " " +
                                          cv::format("%.2f", det.conf);
                cv::rectangle(image, det.box, {0, 255, 0}, 2);
                cv::putText(image, label, {det.box.x, std::max(det.box.y - 5, 10)},
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 0}, 2);
            }
        }
    }

    if (self->show_fps) {
        const std::string fps_text = cv::format("FPS: %.1f", self->fps);
        int baseline = 0;
        const cv::Size text_size =
            cv::getTextSize(fps_text, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
        cv::rectangle(image,
                      {10, 10},
                      {10 + text_size.width + 12, 10 + text_size.height + 12},
                      {0, 0, 0},
                      cv::FILLED);
        cv::putText(image,
                    fps_text,
                    {16, 10 + text_size.height + 6},
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.7,
                    {0, 255, 255},
                    2);
    }

    if (self->show_stats) {
        if (self->stats_window_start_us == 0) {
            self->stats_window_start_us = now_us;
        }
        const double elapsed = (now_us - self->stats_window_start_us) / 1e6;
        if (elapsed >= 5.0) {
            std::printf("AI real: %.1f fps | AI compensated: %.1f fps | Display: %.1f fps\n",
                        self->stats_real_ai_frames / elapsed,
                        self->stats_compensated_frames / elapsed,
                        self->stats_display_frames / elapsed);
            std::fflush(stdout);
            self->stats_window_start_us = now_us;
            self->stats_display_frames = 0;
            self->stats_compensated_frames = 0;
            self->stats_real_ai_frames = 0;
        }
    }

    gst_video_frame_unmap(&frame);
    return GST_FLOW_OK;
}

static gboolean plugin_init(GstPlugin* plugin) {
    return GST_ELEMENT_REGISTER(yolov8, plugin);
}

GST_PLUGIN_DEFINE(GST_VERSION_MAJOR,
                  GST_VERSION_MINOR,
                  yolov8,
                  "YOLOv8 OpenVINO inference element",
                  plugin_init,
                  PACKAGE_VERSION,
                  GST_LICENSE,
                  GST_PACKAGE_NAME,
                  GST_PACKAGE_ORIGIN)
