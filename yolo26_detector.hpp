#pragma once

#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>

#include <memory>
#include <string>
#include <vector>

#include "yolo_detector.hpp"

class Yolo26Detector {
public:
    Yolo26Detector(const std::string& model_path,
                   const std::string& device,
                   const std::string& labels_path,
                   float conf_thres,
                   float nms_thres = 0.45f);

    std::vector<Detection> detect(const cv::Mat& bgr);
    std::string labelFor(int class_id) const;

private:
    void preprocess(const cv::Mat& bgr, float& scale, int& pad_x, int& pad_y);
    std::vector<Detection> parseEnd2End(const ov::Tensor& output,
                                        const cv::Mat& bgr,
                                        float scale,
                                        int pad_x,
                                        int pad_y);
    std::vector<Detection> parseRaw(const ov::Tensor& output,
                                    const cv::Mat& bgr,
                                    float scale,
                                    int pad_x,
                                    int pad_y);

    ov::Core core_;
    std::shared_ptr<ov::Model> model_;
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
    ov::Shape in_shape_;
    ov::Tensor input_tensor_;
    cv::Mat letterboxed_;
    int in_h_;
    int in_w_;
    float conf_thres_;
    float nms_thres_;
    std::vector<std::string> labels_;
    std::vector<cv::Rect> boxes_;
    std::vector<float> confs_;
    std::vector<int> class_ids_;
    std::vector<int> keep_;
};
