#include <torch/torch.h>
#include <torch/script.h>

#include <opencv2/opencv.hpp>

#include "yolo/yolo_infer.h"
#include <fmt/format.h>

int main() {
    const std::string model_path = "yoloe-26l-seg.torchscript";
    auto yolo_infer = yolo::YoloInfer(model_path);

    cv::Mat image = cv::imread("626.jpg");
    std::vector<yolo::Detection> detections;

    for (int i = 0; i < 10; i++) {
        yolo_infer.predict(image, detections);

        for (const auto& detection : detections) {
            cv::rectangle(image, cv::Point2i(detection.x1, detection.y1), cv::Point2i(detection.x2, detection.y2),
                          cv::Scalar(0, 255, 0), 2);
        }
        std::string image_path = fmt::format("test_{}.jpg", i);

        cv::imwrite(image_path.c_str(), image);
    }
    return 0;
}