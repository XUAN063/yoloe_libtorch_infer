#include "yolo/yolo_infer.h"

#include "common/utils.h"

#include <fmt/format.h>

namespace yolo {

int YoloInfer::preProcess(const cv::Mat& src_image, torch::Tensor& out_tensor) {
    cv::Mat resized_image;

    auto [scale, pad_h, pad_w] = utils::letterbox(src_image, resized_image, {m_image_height, m_image_width});

    this->m_image_scale = scale;
    this->m_image_pad_h = pad_h;
    this->m_image_pad_w = pad_w;

    out_tensor =
        torch::from_blob(resized_image.data, {resized_image.rows, resized_image.cols, 3}, torch::kByte).to(m_device);

    out_tensor = out_tensor.toType(torch::kHalf).div(255);
    out_tensor = out_tensor.permute({2, 0, 1});
    out_tensor = out_tensor.unsqueeze(0);

    return 0;
}

int YoloInfer::postProcess(const torch::Tensor& src_tensor, std::vector<Detection>& out_detections) {
    auto result = src_tensor.squeeze(0);
    auto scores = result.select(1, 4);
    auto scores_mask = scores > m_conf_thresold;
    auto scores_indices = torch::nonzero(scores_mask).squeeze();
    auto result_masked = result.index_select(0, scores_indices);

    auto accessor = result_masked.accessor<float, 2>();
    for (long i = 0; i < accessor.size(0); ++i) {
        float x1 = accessor[i][0];
        float y1 = accessor[i][1];
        float x2 = accessor[i][2];
        float y2 = accessor[i][3];

        x1 -= m_image_pad_w;
        y1 -= m_image_pad_h;
        x1 /= m_image_scale;
        y1 /= m_image_scale;
        x2 -= m_image_pad_w;
        y2 -= m_image_pad_h;
        x2 /= m_image_scale;
        y2 /= m_image_scale;

        float score = accessor[i][4];
        int class_id = static_cast<int>(accessor[i][5]);

        out_detections.emplace_back(Detection{class_id, score, x1, y1, x2, y2});
    }
    return 0;
}

int YoloInfer::loadModel() {
    try {
        m_yolo_model = torch::jit::load(m_torch_model_path, m_device);
    } catch (const std::exception& ex) {
        fmt::println("Cannot load torch script model. model_path: {}", m_torch_model_path);
        return -1;
    }
    m_yolo_model.eval();
    fmt::print("Load torch script model successful. ");
    return 0;
}

int YoloInfer::predict(const cv::Mat& src_image, std::vector<Detection>& out_detections) {
    torch::Tensor image_tensor;
    preProcess(src_image, image_tensor);

    std::vector<torch::jit::IValue> inputs{image_tensor};

    auto time_start = std::chrono::steady_clock::now();

    auto output = m_yolo_model.forward(inputs).toTuple()->elements()[0].toTensor().cpu();

    auto time_end = std::chrono::steady_clock::now();
    auto time_cost = std::chrono::duration_cast<std::chrono::microseconds>(time_end - time_start).count();
    fmt::println("Yoloe detected done. time_cost: {} ms", time_cost / 1000.0);

    postProcess(output, out_detections);
    return 0;
}

} // namespace yolo