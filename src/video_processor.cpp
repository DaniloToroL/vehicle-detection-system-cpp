#include "../include/video_processor.hpp"
#include "../include/utils.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <algorithm>
#include <cctype>

VideoProcessor::VideoProcessor(const AppConfig& config) : config_(config) {
    detector_ = std::make_unique<ObjectDetector>(config);
    tracker_ = std::make_unique<ObjectTracker>(config);
    line_counter_ = std::make_unique<LineCounter>(config);
}

VideoProcessor::~VideoProcessor() = default;

cv::Mat VideoProcessor::visualize(const cv::Mat& frame,
                                 const std::vector<TrackedObject>& tracked_objects,
                                 const std::vector<Detection>& raw_detections) {
    cv::Mat annotated = frame.clone();
    
    // Draw counting line
    cv::Scalar line_color(config_.visualization.line_color[0],
                         config_.visualization.line_color[1],
                         config_.visualization.line_color[2]);
    int x1 = config_.line.coordinates[0];
    int y1 = config_.line.coordinates[1];
    int x2 = config_.line.coordinates[2];
    int y2 = config_.line.coordinates[3];
    
    // Ensure line coordinates are within frame bounds
    int frame_width = annotated.cols;
    int frame_height = annotated.rows;
    x1 = std::max(0, std::min(x1, frame_width - 1));
    y1 = std::max(0, std::min(y1, frame_height - 1));
    x2 = std::max(0, std::min(x2, frame_width - 1));
    y2 = std::max(0, std::min(y2, frame_height - 1));
    
    // Draw line with thicker line for visibility
    cv::line(annotated, cv::Point(x1, y1), cv::Point(x2, y2),
            line_color, std::max(2, config_.visualization.line_thickness));
    
    
    // Draw tracked objects (preferred) or raw detections if no tracked objects
    if (!tracked_objects.empty()) {
        // Draw tracked objects
        for (const auto& obj : tracked_objects) {
            cv::Scalar color = get_color_for_class(obj.class_id);
            
            // Draw bounding box - ensure coordinates are valid
            int bx1 = static_cast<int>(std::max(0.0f, obj.bbox[0]));
            int by1 = static_cast<int>(std::max(0.0f, obj.bbox[1]));
            int bx2 = static_cast<int>(std::min(static_cast<float>(annotated.cols), obj.bbox[2]));
            int by2 = static_cast<int>(std::min(static_cast<float>(annotated.rows), obj.bbox[3]));
            
            // Only draw if box is valid
            if (bx2 > bx1 && by2 > by1) {
                cv::rectangle(annotated, cv::Point(bx1, by1), cv::Point(bx2, by2),
                             color, std::max(2, config_.visualization.box_thickness));
            
                // Draw label
                std::ostringstream label;
                std::string class_name_upper = obj.class_name;
                std::transform(class_name_upper.begin(), class_name_upper.end(),
                             class_name_upper.begin(), ::toupper);
                label << class_name_upper << " #" << obj.track_id;
                
                cv::Scalar text_color(config_.visualization.text_color[0],
                                     config_.visualization.text_color[1],
                                     config_.visualization.text_color[2]);
                draw_text_with_background(annotated, label.str(),
                                         cv::Point(bx1, by1 - 5),
                                         0.7, 2, text_color, color);
            }
        }
    } else if (!raw_detections.empty()) {
        // Draw raw detections if no tracked objects (for debugging)
        for (const auto& det : raw_detections) {
            cv::Scalar color = get_color_for_class(det.class_id);
            
            // Draw bounding box - ensure coordinates are valid
            int bx1 = static_cast<int>(std::max(0.0f, det.bbox[0]));
            int by1 = static_cast<int>(std::max(0.0f, det.bbox[1]));
            int bx2 = static_cast<int>(std::min(static_cast<float>(annotated.cols), det.bbox[2]));
            int by2 = static_cast<int>(std::min(static_cast<float>(annotated.rows), det.bbox[3]));
            
            // Only draw if box is valid
            if (bx2 > bx1 && by2 > by1) {
                cv::rectangle(annotated, cv::Point(bx1, by1), cv::Point(bx2, by2),
                             color, std::max(2, config_.visualization.box_thickness));
            
                // Draw label
                std::ostringstream label;
                std::string class_name_upper = det.class_name;
                std::transform(class_name_upper.begin(), class_name_upper.end(),
                             class_name_upper.begin(), ::toupper);
                label << class_name_upper << " " << std::fixed << std::setprecision(2) << det.confidence;
                
                cv::Scalar text_color(config_.visualization.text_color[0],
                                     config_.visualization.text_color[1],
                                     config_.visualization.text_color[2]);
                draw_text_with_background(annotated, label.str(),
                                         cv::Point(bx1, by1 - 5),
                                         0.7, 2, text_color, color);
            }
        }
    }
    
    // Draw statistics panel
    auto stats = line_counter_->get_statistics();
    int total_vehicles = tracker_->get_total_vehicle_count();
    
    int y_offset = 30;
    
    // Total vehicles detected
    std::ostringstream total_text;
    total_text << "Total Vehicles: " << total_vehicles;
    draw_text_with_background(annotated, total_text.str(),
                             cv::Point(10, y_offset),
                             0.8, 2, cv::Scalar(255, 255, 255),
                             cv::Scalar(0, 128, 0));
    y_offset += 40;
    
    // Line crossing statistics
    for (const auto& [key, value] : stats) {
        if (key == "total") continue;
        
        std::ostringstream text;
        std::string key_capitalized = key;
        if (!key_capitalized.empty()) {
            key_capitalized[0] = std::toupper(key_capitalized[0]);
        }
        text << "Crossed " << key_capitalized << ": " << value;
        draw_text_with_background(annotated, text.str(),
                                 cv::Point(10, y_offset),
                                 0.7, 2);
        y_offset += 30;
    }
    
    return annotated;
}

void VideoProcessor::print_statistics() {
}

void VideoProcessor::process_video(const std::string& input_path,
                                  const std::string& output_path) {
    std::string in_path = input_path.empty() ? config_.video.input_path : input_path;
    std::string out_path = output_path.empty() ? config_.video.output_path : output_path;
    
    
    cv::VideoCapture cap(in_path);
    if (!cap.isOpened()) {
        throw std::runtime_error("Could not open video: " + in_path);
    }
    
    // Get video properties
    int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
    int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    
    
    // Initialize video writer if saving output
    cv::VideoWriter writer;
    if (config_.video.save_output) {
        int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        writer.open(out_path, fourcc, fps, cv::Size(width, height));
        if (!writer.isOpened()) {
        }
    }
    
    // Process frames
    int frame_count = 0;
    int frames_written = 0;
    cv::Mat frame;
    
    
    while (cap.read(frame)) {
        if (frame.empty()) break;
        
        frame_count++;
        
        // Run detection
        auto detections = detector_->detect(frame);
        
        // Update tracker
        auto tracked_objects = tracker_->update(detections, frame);
        
        // Update line counter
        line_counter_->update(tracked_objects);
        
        // Visualize - pass both detections and tracked objects for debugging
        cv::Mat annotated_frame = visualize(frame, tracked_objects, detections);
        
        // Write frame if saving
        if (writer.isOpened()) {
            writer.write(annotated_frame);
            frames_written++;
        }
        
        // Show display if enabled
        if (config_.video.show_display) {
            cv::imshow("Vehicle Detection", annotated_frame);
            int key = cv::waitKey(1) & 0xFF;
            if (key == 'q') {
                cv::destroyAllWindows();
                config_.video.show_display = false;
            }
        }
        
    }
    
    // Cleanup - release writer first to ensure file is closed
    if (writer.isOpened()) {
        writer.release();
    }
    cap.release();
    if (config_.video.show_display) {
        cv::destroyAllWindows();
    }
    
    
    // Print statistics
    print_statistics();
}

