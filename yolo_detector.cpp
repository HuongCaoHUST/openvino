#include "yolo_detector.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {

std::vector<std::string> loadLabels(const std::string& path) {
    std::vector<std::string> labels;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            labels.push_back(line);
        }
    }
    return labels;
}

}

YoloDetector::YoloDetector(const std::string& model_path,
                           const std::string& device,
                           const std::string& labels_path,
                           float conf_thres,
                           float nms_thres)
    : model_(core_.read_model(model_path)),
      compiled_(core_.compile_model(
          model_, device, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY))),
      request_(compiled_.create_infer_request()),
      in_shape_(compiled_.input().get_shape()),
      in_h_(0),
      in_w_(0),
      conf_thres_(conf_thres),
      nms_thres_(nms_thres),
      labels_(loadLabels(labels_path)) {
    if (in_shape_.size() != 4) {
        throw std::runtime_error("Expected a 4D model input");
    }
    in_h_ = static_cast<int>(in_shape_[2]);
    in_w_ = static_cast<int>(in_shape_[3]);
    if (in_h_ != in_w_) {
        throw std::runtime_error("Model input is not square; please adjust the letterbox");
    }
    if (labels_.empty()) {
        throw std::runtime_error("Failed to load labels file: " + labels_path);
    }
}

cv::Mat YoloDetector::letterbox(const cv::Mat& src,
                                int size,
                                float& scale,
                                int& pad_x,
                                int& pad_y) {
    scale = std::min(size / static_cast<float>(src.cols), size / static_cast<float>(src.rows));
    const int nw = static_cast<int>(std::round(src.cols * scale));
    const int nh = static_cast<int>(std::round(src.rows * scale));
    pad_x = (size - nw) / 2;
    pad_y = (size - nh) / 2;

    cv::Mat resized;
    cv::resize(src, resized, {nw, nh});
    cv::Mat out(size, size, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(pad_x, pad_y, nw, nh)));
    return out;
}

std::vector<Detection> YoloDetector::detect(const cv::Mat& bgr) {
    if (bgr.empty()) {
        return {};
    }

    float scale;
    int pad_x, pad_y;
    cv::Mat lb = letterbox(bgr, in_w_, scale, pad_x, pad_y);
    cv::Mat blob = cv::dnn::blobFromImage(
        lb, 1.0 / 255.0, cv::Size(in_w_, in_h_), cv::Scalar(), true, false);

    ov::Tensor input_tensor(ov::element::f32, in_shape_, blob.ptr<float>());
    request_.set_input_tensor(input_tensor);
    request_.infer();

    ov::Tensor output = request_.get_output_tensor();
    const ov::Shape out_shape = output.get_shape();
    if (out_shape.size() != 3) {
        throw std::runtime_error("Expected a 3D model output");
    }

    const int channels = static_cast<int>(out_shape[1]);
    const int num_boxes = static_cast<int>(out_shape[2]);
    const int num_classes = channels - 4;
    if (num_classes <= 0) {
        throw std::runtime_error("Invalid model output shape");
    }

    cv::Mat raw(channels, num_boxes, CV_32F, output.data<float>());
    cv::Mat pred = raw.t();

    std::vector<cv::Rect> boxes;
    std::vector<float> confs;
    std::vector<int> class_ids;

    for (int i = 0; i < num_boxes; ++i) {
        const float* row = pred.ptr<float>(i);
        cv::Mat scores(1, num_classes, CV_32F, const_cast<float*>(row + 4));
        cv::Point cls;
        double maxv;
        cv::minMaxLoc(scores, nullptr, &maxv, nullptr, &cls);
        if (maxv < conf_thres_) {
            continue;
        }

        const float cx = row[0];
        const float cy = row[1];
        const float w = row[2];
        const float h = row[3];
        const float x1 = (cx - w / 2 - pad_x) / scale;
        const float y1 = (cy - h / 2 - pad_y) / scale;
        const float bw = w / scale;
        const float bh = h / scale;

        cv::Rect box(cvRound(x1), cvRound(y1), cvRound(bw), cvRound(bh));
        box &= cv::Rect(0, 0, bgr.cols, bgr.rows);
        if (box.area() <= 0) {
            continue;
        }

        boxes.push_back(box);
        confs.push_back(static_cast<float>(maxv));
        class_ids.push_back(cls.x);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, confs, conf_thres_, nms_thres_, keep);

    std::vector<Detection> results;
    results.reserve(keep.size());
    for (int idx : keep) {
        results.push_back({class_ids[idx], confs[idx], boxes[idx]});
    }
    return results;
}

std::string YoloDetector::labelFor(int class_id) const {
    if (class_id >= 0 && class_id < static_cast<int>(labels_.size())) {
        return labels_[class_id];
    }
    return std::to_string(class_id);
}
