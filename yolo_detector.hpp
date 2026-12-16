#pragma once

#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>

#include <memory>
#include <string>
#include <vector>

struct Detection {
    int class_id;
    float conf;
    cv::Rect box;
};

class YoloDetector {
public:
    YoloDetector(const std::string& model_path,
                 const std::string& device,
                 const std::string& labels_path,
                 float conf_thres,
                 float nms_thres);

    std::vector<Detection> detect(const cv::Mat& bgr);
    std::string labelFor(int class_id) const;

private:
    static cv::Mat letterbox(const cv::Mat& src, int size, float& scale, int& pad_x, int& pad_y);

    ov::Core core_;
    std::shared_ptr<ov::Model> model_;
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
    ov::Shape in_shape_;
    int in_h_;
    int in_w_;
    float conf_thres_;
    float nms_thres_;
    std::vector<std::string> labels_;
};
