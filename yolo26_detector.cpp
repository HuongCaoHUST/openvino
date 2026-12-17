#include "yolo26_detector.hpp"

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

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

}

Yolo26Detector::Yolo26Detector(const std::string& model_path,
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
    if (in_shape_[1] != 3) {
        throw std::runtime_error("Expected a 3-channel model input");
    }
    in_h_ = static_cast<int>(in_shape_[2]);
    in_w_ = static_cast<int>(in_shape_[3]);
    if (in_h_ != in_w_) {
        throw std::runtime_error("Model input is not square; please adjust the letterbox");
    }
    if (labels_.empty()) {
        throw std::runtime_error("Failed to load labels file: " + labels_path);
    }
    letterboxed_ = cv::Mat(in_h_, in_w_, CV_8UC3);
    input_tensor_ = ov::Tensor(ov::element::f32, in_shape_);
}

void Yolo26Detector::ensureYuvLuts(bool bt709, bool full_range) {
    const int matrix = bt709 ? 1 : 0;
    if (matrix == yuv_lut_matrix_ && full_range == yuv_lut_full_range_) {
        return;
    }
    yuv_lut_matrix_ = matrix;
    yuv_lut_full_range_ = full_range;

    const float kr = bt709 ? 0.2126f : 0.299f;
    const float kb = bt709 ? 0.0722f : 0.114f;
    const float kg = 1.0f - kr - kb;

    const float y_scale = full_range ? (1.0f / 255.0f) : (1.0f / 219.0f);
    const float y_offset = full_range ? 0.0f : 16.0f;
    const float c_scale = full_range ? (1.0f / 255.0f) : (1.0f / 224.0f);

    const float rv = 2.0f * (1.0f - kr) * c_scale;
    const float gu = -2.0f * kb * (1.0f - kb) / kg * c_scale;
    const float gv = -2.0f * kr * (1.0f - kr) / kg * c_scale;
    const float bu = 2.0f * (1.0f - kb) * c_scale;

    for (int i = 0; i < 256; ++i) {
        y_lut_[i] = (static_cast<float>(i) - y_offset) * y_scale;
        const float c = static_cast<float>(i) - 128.0f;
        rv_lut_[i] = c * rv;
        gu_lut_[i] = c * gu;
        gv_lut_[i] = c * gv;
        bu_lut_[i] = c * bu;
    }
}

void Yolo26Detector::preprocessBgr(const YoloFrame& frame,
                                   float& scale,
                                   int& pad_x,
                                   int& pad_y) {
    cv::Mat bgr(frame.height,
                frame.width,
                CV_8UC3,
                const_cast<uint8_t*>(frame.data[0]),
                frame.stride[0]);

    scale = std::min(in_w_ / static_cast<float>(frame.width),
                     in_h_ / static_cast<float>(frame.height));
    const int nw = static_cast<int>(std::round(frame.width * scale));
    const int nh = static_cast<int>(std::round(frame.height * scale));
    pad_x = (in_w_ - nw) / 2;
    pad_y = (in_h_ - nh) / 2;

    letterboxed_.setTo(cv::Scalar(114, 114, 114));
    const cv::Rect roi(pad_x, pad_y, nw, nh);
    if (frame.width == nw && frame.height == nh) {
        bgr.copyTo(letterboxed_(roi));
    } else {
        cv::resize(bgr, letterboxed_(roi), {nw, nh});
    }

    constexpr float kNorm = 1.0f / 255.0f;
    const size_t plane = static_cast<size_t>(in_h_) * in_w_;
    float* dst = input_tensor_.data<float>();
    float* dst_r = dst;
    float* dst_g = dst + plane;
    float* dst_b = dst + 2 * plane;

    for (int y = 0; y < in_h_; ++y) {
        const uchar* src_row = letterboxed_.ptr<uchar>(y);
        float* row_r = dst_r + static_cast<size_t>(y) * in_w_;
        float* row_g = dst_g + static_cast<size_t>(y) * in_w_;
        float* row_b = dst_b + static_cast<size_t>(y) * in_w_;
        for (int x = 0; x < in_w_; ++x) {
            const uchar* px = src_row + x * 3;
            row_r[x] = px[2] * kNorm;
            row_g[x] = px[1] * kNorm;
            row_b[x] = px[0] * kNorm;
        }
    }
}

void Yolo26Detector::preprocessYuv(const YoloFrame& frame,
                                   float& scale,
                                   int& pad_x,
                                   int& pad_y) {
    const bool semi_planar =
        frame.format == YoloPixelFormat::NV12 || frame.format == YoloPixelFormat::NV21;
    const bool swap_uv =
        frame.format == YoloPixelFormat::NV21 || frame.format == YoloPixelFormat::YV12;

    scale = std::min(in_w_ / static_cast<float>(frame.width),
                     in_h_ / static_cast<float>(frame.height));
    const int nw = static_cast<int>(std::round(frame.width * scale));
    const int nh = static_cast<int>(std::round(frame.height * scale));
    pad_x = (in_w_ - nw) / 2;
    pad_y = (in_h_ - nh) / 2;

    cv::Mat src_y(frame.height,
                  frame.width,
                  CV_8UC1,
                  const_cast<uint8_t*>(frame.data[0]),
                  frame.stride[0]);
    cv::resize(src_y, resized_y_, {nw, nh}, 0, 0, cv::INTER_LINEAR);

    const int src_cw = (frame.width + 1) / 2;
    const int src_ch = (frame.height + 1) / 2;
    const int dst_cw = (nw + 1) / 2;
    const int dst_ch = (nh + 1) / 2;

    if (semi_planar) {
        cv::Mat src_uv(src_ch,
                       src_cw,
                       CV_8UC2,
                       const_cast<uint8_t*>(frame.data[1]),
                       frame.stride[1]);
        cv::resize(src_uv, resized_uv_, {dst_cw, dst_ch}, 0, 0, cv::INTER_LINEAR);
    } else {
        const uint8_t* u_data = swap_uv ? frame.data[2] : frame.data[1];
        const uint8_t* v_data = swap_uv ? frame.data[1] : frame.data[2];
        const size_t u_stride = swap_uv ? frame.stride[2] : frame.stride[1];
        const size_t v_stride = swap_uv ? frame.stride[1] : frame.stride[2];
        cv::Mat src_u(src_ch,
                      src_cw,
                      CV_8UC1,
                      const_cast<uint8_t*>(u_data),
                      u_stride);
        cv::Mat src_v(src_ch,
                      src_cw,
                      CV_8UC1,
                      const_cast<uint8_t*>(v_data),
                      v_stride);
        cv::resize(src_u, resized_u_, {dst_cw, dst_ch}, 0, 0, cv::INTER_LINEAR);
        cv::resize(src_v, resized_v_, {dst_cw, dst_ch}, 0, 0, cv::INTER_LINEAR);
    }

    ensureYuvLuts(frame.bt709, frame.full_range);

    const size_t plane = static_cast<size_t>(in_h_) * in_w_;
    float* dst = input_tensor_.data<float>();
    float* dst_r = dst;
    float* dst_g = dst + plane;
    float* dst_b = dst + 2 * plane;

    constexpr float kPadNorm = 114.0f / 255.0f;
    if (frame.width != last_yuv_width_ || frame.height != last_yuv_height_) {
        std::fill(dst, dst + 3 * plane, kPadNorm);
        last_yuv_width_ = frame.width;
        last_yuv_height_ = frame.height;
    }

    for (int y = 0; y < nh; ++y) {
        const uchar* y_row = resized_y_.ptr<uchar>(y);
        const uchar* uv_row = semi_planar ? resized_uv_.ptr<uchar>(y >> 1) : nullptr;
        const uchar* u_row = semi_planar ? nullptr : resized_u_.ptr<uchar>(y >> 1);
        const uchar* v_row = semi_planar ? nullptr : resized_v_.ptr<uchar>(y >> 1);

        const size_t dy = static_cast<size_t>(pad_y + y);
        float* row_r = dst_r + dy * in_w_ + pad_x;
        float* row_g = dst_g + dy * in_w_ + pad_x;
        float* row_b = dst_b + dy * in_w_ + pad_x;

        for (int x = 0; x < nw; ++x) {
            const int Y = y_row[x];
            int U;
            int V;
            if (semi_planar) {
                const int idx = (x >> 1) * 2;
                U = uv_row[idx + (swap_uv ? 1 : 0)];
                V = uv_row[idx + (swap_uv ? 0 : 1)];
            } else {
                const int cx = x >> 1;
                U = u_row[cx];
                V = v_row[cx];
            }

            const float yv = y_lut_[Y];
            row_r[x] = clamp01(yv + rv_lut_[V]);
            row_g[x] = clamp01(yv + gu_lut_[U] + gv_lut_[V]);
            row_b[x] = clamp01(yv + bu_lut_[U]);
        }
    }
}

std::vector<Detection> Yolo26Detector::parseEnd2End(const ov::Tensor& output,
                                                    int frame_width,
                                                    int frame_height,
                                                    float scale,
                                                    int pad_x,
                                                    int pad_y) {
    const ov::Shape out_shape = output.get_shape();
    const int num_classes = static_cast<int>(labels_.size());
    const float* out = output.data<float>();

    size_t rows = 0;
    if (out_shape.size() == 2) {
        rows = out_shape[0];
    } else if (out_shape.size() == 3) {
        if (out_shape[0] != 1) {
            throw std::runtime_error("Expected batch size 1 for YOLO26 end2end output");
        }
        rows = out_shape[1];
    } else {
        throw std::runtime_error("Unexpected YOLO26 end2end output rank");
    }

    std::vector<Detection> results;
    results.reserve(std::min<size_t>(rows, 300));

    for (size_t i = 0; i < rows; ++i) {
        const float* row = out + i * 6;
        const float x1 = row[0];
        const float y1 = row[1];
        const float x2 = row[2];
        const float y2 = row[3];
        const float conf = row[4];
        const int class_id = static_cast<int>(std::lround(row[5]));

        if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2) ||
            !std::isfinite(conf) || !std::isfinite(row[5])) {
            continue;
        }
        if (conf < conf_thres_) {
            continue;
        }
        if (class_id < 0 || class_id >= num_classes) {
            continue;
        }

        // YOLO26 end2end output is already top-k selected and NMS-free.
        // Boxes are [x1, y1, x2, y2] in letterboxed model-input coordinates.
        const float bx1 = (x1 - pad_x) / scale;
        const float by1 = (y1 - pad_y) / scale;
        const float bx2 = (x2 - pad_x) / scale;
        const float by2 = (y2 - pad_y) / scale;

        cv::Rect box(cvRound(bx1),
                     cvRound(by1),
                     cvRound(bx2 - bx1),
                     cvRound(by2 - by1));
        box &= cv::Rect(0, 0, frame_width, frame_height);
        if (box.area() <= 0) {
            continue;
        }
        results.push_back({class_id, conf, box});
    }

    return results;
}

std::vector<Detection> Yolo26Detector::parseRaw(const ov::Tensor& output,
                                                int frame_width,
                                                int frame_height,
                                                float scale,
                                                int pad_x,
                                                int pad_y) {
    const ov::Shape out_shape = output.get_shape();
    if (out_shape.size() != 3) {
        throw std::runtime_error("Expected a 3D raw model output");
    }

    const int channels = static_cast<int>(out_shape[1]);
    const int num_boxes = static_cast<int>(out_shape[2]);
    const int num_classes = channels - 4;
    if (num_classes <= 0) {
        throw std::runtime_error("Invalid model output shape");
    }

    const float* out = output.data<float>();
    const float* cx_ptr = out;
    const float* cy_ptr = out + num_boxes;
    const float* w_ptr = out + 2 * num_boxes;
    const float* h_ptr = out + 3 * num_boxes;
    const float* scores_base = out + 4 * num_boxes;

    boxes_.clear();
    confs_.clear();
    class_ids_.clear();

    for (int i = 0; i < num_boxes; ++i) {
        int best_class = -1;
        float best_conf = conf_thres_;
        const float* score = scores_base + i;
        for (int c = 0; c < num_classes; ++c, score += num_boxes) {
            if (*score >= best_conf) {
                best_conf = *score;
                best_class = c;
            }
        }
        if (best_class < 0) {
            continue;
        }

        const float cx = cx_ptr[i];
        const float cy = cy_ptr[i];
        const float w = w_ptr[i];
        const float h = h_ptr[i];
        const float x1 = (cx - w / 2 - pad_x) / scale;
        const float y1 = (cy - h / 2 - pad_y) / scale;
        const float bw = w / scale;
        const float bh = h / scale;

        cv::Rect box(cvRound(x1), cvRound(y1), cvRound(bw), cvRound(bh));
        box &= cv::Rect(0, 0, frame_width, frame_height);
        if (box.area() <= 0) {
            continue;
        }

        boxes_.push_back(box);
        confs_.push_back(best_conf);
        class_ids_.push_back(best_class);
    }

    keep_.clear();
    cv::dnn::NMSBoxes(boxes_, confs_, conf_thres_, nms_thres_, keep_);

    std::vector<Detection> results;
    results.reserve(keep_.size());
    for (int idx : keep_) {
        results.push_back({class_ids_[idx], confs_[idx], boxes_[idx]});
    }
    return results;
}

std::vector<Detection> Yolo26Detector::detect(const cv::Mat& bgr) {
    if (bgr.empty()) {
        return {};
    }
    if (bgr.type() != CV_8UC3) {
        throw std::runtime_error("Expected CV_8UC3 BGR input");
    }
    YoloFrame frame;
    frame.format = YoloPixelFormat::BGR;
    frame.data[0] = bgr.data;
    frame.stride[0] = bgr.step;
    frame.width = bgr.cols;
    frame.height = bgr.rows;
    return detect(frame);
}

std::vector<Detection> Yolo26Detector::detect(const YoloFrame& frame) {
    if (frame.width <= 0 || frame.height <= 0 || frame.data[0] == nullptr) {
        return {};
    }

    float scale;
    int pad_x, pad_y;
    if (frame.format == YoloPixelFormat::BGR) {
        preprocessBgr(frame, scale, pad_x, pad_y);
    } else {
        preprocessYuv(frame, scale, pad_x, pad_y);
    }

    request_.set_input_tensor(input_tensor_);
    request_.infer();

    ov::Tensor output = request_.get_output_tensor();
    const ov::Shape out_shape = output.get_shape();

    // YOLO26 default (end2end=true) export: [1, 300, 6] = [x1, y1, x2, y2, conf, class].
    if ((out_shape.size() == 3 && out_shape[2] == 6) ||
        (out_shape.size() == 2 && out_shape[1] == 6)) {
        return parseEnd2End(output, frame.width, frame.height, scale, pad_x, pad_y);
    }

    // Fallback for a model exported with end2end=false (raw [1, 4+nc, N] output).
    return parseRaw(output, frame.width, frame.height, scale, pad_x, pad_y);
}

std::string Yolo26Detector::labelFor(int class_id) const {
    if (class_id >= 0 && class_id < static_cast<int>(labels_.size())) {
        return labels_[class_id];
    }
    return std::to_string(class_id);
}
