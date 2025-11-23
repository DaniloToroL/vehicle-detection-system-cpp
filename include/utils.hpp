#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

cv::Point2f calculate_centroid(const std::vector<float>& bbox);
cv::Scalar get_color_for_class(int class_id);
void draw_text_with_background(cv::Mat& frame, const std::string& text,
                               const cv::Point& position, double font_scale = 0.6,
                               int thickness = 2, const cv::Scalar& text_color = cv::Scalar(255, 255, 255),
                               const cv::Scalar& bg_color = cv::Scalar(0, 0, 0));

