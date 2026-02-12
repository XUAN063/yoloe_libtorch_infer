#ifndef YOLO_YOLO_INFER_H_
#define YOLO_YOLO_INFER_H_

#include <torch/torch.h>
#include <torch/script.h>

#include <opencv2/opencv.hpp>

#include <string>

namespace yolo {

struct Detection {
    int class_id = 0.0;
    float score = 0.0;
    float x1 = 0.0;
    float y1 = 0.0;
    float x2 = 0.0;
    float y2 = 0.0;
};

class YoloInfer {
public:
    explicit YoloInfer() = default;
    explicit YoloInfer(const std::string& model_path) : m_torch_model_path(model_path) { loadModel(); }

    int predict(const cv::Mat& src_image, std::vector<Detection>& out_detections);

private:
    int loadModel();

    int preProcess(const cv::Mat& src_image, torch::Tensor& out_tensor);

    int postProcess(const torch::Tensor& src_tensor, std::vector<Detection>& out_detections);

private:
    std::string m_torch_model_path;
    torch::Device m_device{torch::kCUDA};
    torch::jit::script::Module m_yolo_model;

    float m_conf_thresold{0.25};

    float m_image_scale{0.0};
    float m_image_pad_w{0.0};
    float m_image_pad_h{0.0};

    int m_image_height{640};
    int m_image_width{640};
};

} // namespace yolo

#endif // YOLO_YOLO_INFER_H_