#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include "config.hpp"

#if defined(ONNXRUNTIME_FOUND) && !defined(USE_OPENCV_DNN)
#include <onnxruntime_cxx_api.h>
#define USE_ONNX_RUNTIME
#else
#define USE_OPENCV_DNN
#endif

struct Detection {
    std::vector<float> bbox;  // [x1, y1, x2, y2]
    float confidence;
    int class_id;
    std::string class_name;
};

class ObjectDetector {
public:
    ObjectDetector(const AppConfig& config);
    ~ObjectDetector();
    
    std::vector<Detection> detect(const cv::Mat& frame);
    
private:
    AppConfig config_;
    
    // Postprocessing function (used by both ONNX and OpenCV DNN)
    std::vector<Detection> postprocess(const std::vector<float>& output, 
                                       const cv::Size& original_size);
    
#ifdef USE_ONNX_RUNTIME
    Ort::Env env_;
    Ort::Session* session_ = nullptr;
    Ort::MemoryInfo memory_info_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
    std::vector<int64_t> input_shape_;
    std::vector<std::string> class_names_;
    
    cv::Mat preprocess(const cv::Mat& frame);
#else
    // Fallback: OpenCV DNN
    cv::dnn::Net net_;
#endif
};

