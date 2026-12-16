#ifndef __GST_YOLOV8_H__
#define __GST_YOLOV8_H__

#include <gst/gst.h>
#include <gst/base/gstbasetransform.h>
#include <gst/video/video.h>

#include "yolo_detector.hpp"

class AsyncInferWorker;

G_BEGIN_DECLS

#define GST_TYPE_YOLOV8 (gst_yolov8_get_type())
G_DECLARE_FINAL_TYPE(GstYolov8, gst_yolov8, GST, YOLOV8, GstBaseTransform)

struct _GstYolov8 {
    GstBaseTransform element;

    gchar* model_path;
    gchar* device;
    gchar* labels_path;
    gfloat conf_thres;
    gfloat nms_thres;
    gboolean draw;
    gboolean show_fps;
    gboolean async_infer;

    GstVideoInfo info;
    YoloDetector* detector;
    AsyncInferWorker* worker;
    gint64 last_frame_us;
    gdouble fps;
    gboolean has_last_frame;
};

G_END_DECLS

#endif
