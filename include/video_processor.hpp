#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include "config.hpp"
#include "detector.hpp"
#include "tracker.hpp"
#include "line_counter.hpp"

class VideoProcessor {
public:
    VideoProcessor(const AppConfig& config);
    ~VideoProcessor();
    
    void process_video(const std::string& input_path = "", 
                      const std::string& output_path = "");
    
private:
    AppConfig config_;
    std::unique_ptr<ObjectDetector> detector_;
    std::unique_ptr<ObjectTracker> tracker_;
    std::unique_ptr<LineCounter> line_counter_;
    
    cv::Mat visualize(const cv::Mat& frame, 
                     const std::vector<TrackedObject>& tracked_objects,
                     const std::vector<Detection>& raw_detections = {});
    void print_statistics();
};

