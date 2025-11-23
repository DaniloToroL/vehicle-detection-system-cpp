#include "../include/utils.hpp"

cv::Point2f calculate_centroid(const std::vector<float>& bbox) {
    float cx = (bbox[0] + bbox[2]) / 2.0f;
    float cy = (bbox[1] + bbox[3]) / 2.0f;
    return cv::Point2f(cx, cy);
}

cv::Scalar get_color_for_class(int class_id) {
    // BGR colors
    switch (class_id) {
        case 0: return cv::Scalar(255, 0, 0);      // person - blue
        case 2: return cv::Scalar(0, 255, 0);      // car - green
        case 3: return cv::Scalar(0, 255, 255);    // motorcycle - yellow
        case 5: return cv::Scalar(0, 0, 255);      // bus - red
        case 7: return cv::Scalar(255, 0, 255);    // truck - magenta
        default: return cv::Scalar(200, 200, 200); // gray
    }
}

void draw_text_with_background(cv::Mat& frame, const std::string& text,
                               const cv::Point& position, double font_scale,
                               int thickness, const cv::Scalar& text_color,
                               const cv::Scalar& bg_color) {
    int font = cv::FONT_HERSHEY_SIMPLEX;
    
    // Get text size
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(text, font, font_scale, thickness, &baseline);
    
    int x = position.x;
    int y = position.y;
    
    // Draw background rectangle
    cv::rectangle(frame,
                  cv::Point(x, y - text_size.height - baseline),
                  cv::Point(x + text_size.width, y + baseline),
                  bg_color,
                  -1);
    
    // Draw text
    cv::putText(frame, text, position, font, font_scale, text_color, thickness);
}

