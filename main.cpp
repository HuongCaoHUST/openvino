#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<std::string> loadLabels(const std::string& path) {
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

struct Detection {
    int class_id;
    float conf;
    cv::Rect box;
};

static cv::Mat letterbox(const cv::Mat& src, int size, float& scale, int& pad_x, int& pad_y) {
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

static bool parseFloat(const std::string& text, float& value) {
    try {
        size_t pos = 0;
        const float parsed = std::stof(text, &pos);
        if (pos != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.xml|onnx> <image> [device] [conf_thres] [nms_thres] [output]\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string image_path = argv[2];
    const std::string device = argc > 3 ? argv[3] : "CPU";
    float conf_thres = 0.25f;
    float nms_thres = 0.45f;
    const std::string output_path = argc > 6 ? argv[6] : "result.jpg";

    if (argc > 4 && (!parseFloat(argv[4], conf_thres) || conf_thres < 0.0f || conf_thres > 1.0f)) {
        std::cerr << "Invalid conf_thres (expected a number in [0, 1])\n";
        return 1;
    }
    if (argc > 5 && (!parseFloat(argv[5], nms_thres) || nms_thres < 0.0f || nms_thres > 1.0f)) {
        std::cerr << "Invalid nms_thres (expected a number in [0, 1])\n";
        return 1;
    }

    const std::vector<std::string> labels = loadLabels("labels.txt");
    if (labels.empty()) {
        std::cerr << "Failed to load labels.txt\n";
        return 1;
    }

    ov::Core core;
    std::shared_ptr<ov::Model> model = core.read_model(model_path);
    ov::CompiledModel compiled = core.compile_model(
        model, device, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    ov::InferRequest request = compiled.create_infer_request();

    const ov::Shape in_shape = compiled.input().get_shape();
    const int in_h = static_cast<int>(in_shape[2]);
    const int in_w = static_cast<int>(in_shape[3]);
    if (in_h != in_w) {
        std::cerr << "Model input is not square; please adjust the letterbox.\n";
        return 1;
    }

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << image_path << "\n";
        return 1;
    }

    float scale;
    int pad_x, pad_y;
    cv::Mat lb = letterbox(img, in_w, scale, pad_x, pad_y);
    cv::Mat blob = cv::dnn::blobFromImage(
        lb, 1.0 / 255.0, cv::Size(in_w, in_h), cv::Scalar(), true, false);

    ov::Tensor input_tensor(ov::element::f32, in_shape, blob.ptr<float>());
    request.set_input_tensor(input_tensor);

    const auto t0 = cv::getTickCount();
    request.infer();
    const double ms = (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency();
    std::cout << "Inference: " << ms << " ms\n";

    ov::Tensor output = request.get_output_tensor();
    const ov::Shape out_shape = output.get_shape();
    const int channels = static_cast<int>(out_shape[1]);
    const int num_boxes = static_cast<int>(out_shape[2]);
    const int num_classes = channels - 4;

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
        if (maxv < conf_thres) {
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
        box &= cv::Rect(0, 0, img.cols, img.rows);
        if (box.area() <= 0) {
            continue;
        }

        boxes.push_back(box);
        confs.push_back(static_cast<float>(maxv));
        class_ids.push_back(cls.x);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, confs, conf_thres, nms_thres, keep);

    for (int idx : keep) {
        const cv::Rect& b = boxes[idx];
        const std::string class_name = class_ids[idx] < static_cast<int>(labels.size())
                                           ? labels[class_ids[idx]]
                                           : std::to_string(class_ids[idx]);
        const std::string label = class_name + " " + cv::format("%.2f", confs[idx]);
        cv::rectangle(img, b, {0, 255, 0}, 2);
        cv::putText(img, label, {b.x, std::max(b.y - 5, 10)}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    {0, 255, 0}, 2);
        std::cout << label << "  [" << b.x << "," << b.y << "," << b.width << "," << b.height
                  << "]\n";
    }

    cv::imwrite(output_path, img);
    std::cout << "Saved " << output_path << " (" << keep.size() << " objects)\n";
    return 0;
}
