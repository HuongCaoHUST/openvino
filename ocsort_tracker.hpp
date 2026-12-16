#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <vector>

#include "yolo_detector.hpp"

struct TrackedObject {
    int track_id;
    int class_id;
    float conf;
    cv::Rect2f box;
    bool coasting;
};

class OcSortTracker {
public:
    OcSortTracker(float iou_threshold = 0.3f,
                  float inertia = 0.2f,
                  double max_age = 1.0,
                  int min_hits = 2);
    ~OcSortTracker();

    OcSortTracker(const OcSortTracker&) = delete;
    OcSortTracker& operator=(const OcSortTracker&) = delete;

    void reset();
    std::vector<TrackedObject> update(const std::vector<Detection>& detections, double timestamp);
    std::vector<TrackedObject> predict(double timestamp) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
