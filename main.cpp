#include "yolo_detector.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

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

    std::unique_ptr<YoloDetector> detector;
    try {
        detector = std::make_unique<YoloDetector>(
            model_path, device, "labels.txt", conf_thres, nms_thres);
    } catch (const std::exception& e) {
        std::cerr << "Failed to initialize detector: " << e.what() << "\n";
        return 1;
    }

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << image_path << "\n";
        return 1;
    }

    const auto t0 = cv::getTickCount();
    std::vector<Detection> detections;
    try {
        detections = detector->detect(img);
    } catch (const std::exception& e) {
        std::cerr << "Inference failed: " << e.what() << "\n";
        return 1;
    }
    const double ms = (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency();
    std::cout << "Inference: " << ms << " ms\n";

    for (const Detection& det : detections) {
        const std::string label =
            detector->labelFor(det.class_id) + " " + cv::format("%.2f", det.conf);
        cv::rectangle(img, det.box, {0, 255, 0}, 2);
        cv::putText(img, label, {det.box.x, std::max(det.box.y - 5, 10)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 0}, 2);
        std::cout << label << "  [" << det.box.x << "," << det.box.y << "," << det.box.width
                  << "," << det.box.height << "]\n";
    }

    cv::imwrite(output_path, img);
    std::cout << "Saved " << output_path << " (" << detections.size() << " objects)\n";
    return 0;
}
