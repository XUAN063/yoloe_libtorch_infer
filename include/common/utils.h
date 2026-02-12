#ifndef COMMON_UTILS_H_
#define COMMON_UTILS_H_

#include <opencv2/opencv.hpp>

namespace utils {

float generate_scale(const cv::Mat& image, const std::vector<int>& target_size);

std::tuple<float, float, float> letterbox(const cv::Mat& input_image, cv::Mat& output_image, const std::vector<int>& target_size);

} // namespace utils

#endif // COMMON_UTILS_H_