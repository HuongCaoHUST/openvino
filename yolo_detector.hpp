#pragma once

#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Detection {
    int class_id;
    float conf;
    cv::Rect box;
};

enum class YoloPixelFormat {
    BGR,
    NV12,
    NV21,
    I420,
    YV12,
};

struct YoloFrame {
    YoloPixelFormat format = YoloPixelFormat::BGR;
    const uint8_t* data[3] = {nullptr, nullptr, nullptr};
    size_t stride[3] = {0, 0, 0};
    int width = 0;
    int height = 0;
    bool bt709 = false;
    bool full_range = false;
};

class YoloDetector {
public:
    YoloDetector(const std::string& model_path,
                 const std::string& device,
                 const std::string& labels_path,
                 float conf_thres,
                 float nms_thres);

    std::vector<Detection> detect(const cv::Mat& bgr);
    std::vector<Detection> detect(const YoloFrame& frame);
    std::string labelFor(int class_id) const;

private:
    void preprocessBgr(const YoloFrame& frame, float& scale, int& pad_x, int& pad_y);
    void preprocessYuv(const YoloFrame& frame, float& scale, int& pad_x, int& pad_y);
    void ensureYuvLuts(bool bt709, bool full_range);

    ov::Core core_;
    std::shared_ptr<ov::Model> model_;
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
    ov::Shape in_shape_;
    ov::Tensor input_tensor_;
    cv::Mat letterboxed_;
    cv::Mat resized_y_;
    cv::Mat resized_uv_;
    cv::Mat resized_u_;
    cv::Mat resized_v_;
    int in_h_;
    int in_w_;
    int last_yuv_width_ = 0;
    int last_yuv_height_ = 0;
    int yuv_lut_matrix_ = -1;
    bool yuv_lut_full_range_ = false;
    std::array<float, 256> y_lut_{};
    std::array<float, 256> rv_lut_{};
    std::array<float, 256> gu_lut_{};
    std::array<float, 256> gv_lut_{};
    std::array<float, 256> bu_lut_{};
    float conf_thres_;
    float nms_thres_;
    std::vector<std::string> labels_;
    std::vector<cv::Rect> boxes_;
    std::vector<float> confs_;
    std::vector<int> class_ids_;
    std::vector<int> keep_;
};
