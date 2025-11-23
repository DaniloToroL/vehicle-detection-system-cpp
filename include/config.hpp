#pragma once

#include <string>
#include <vector>
#include <memory>

struct ModelConfig {
    std::string name = "yolo11n.onnx";
    float confidence_threshold = 0.5f;
    float iou_threshold = 0.45f;
    std::vector<int> classes = {2, 3, 5, 7, 0};
    std::string device = "cpu";
};

struct TrackerConfig {
    int max_age = 30;
    int n_init = 3;
    float max_iou_distance = 0.7f;
};

struct LineConfig {
    std::vector<int> coordinates = {0, 500, 1280, 500};
    std::string direction = "vertical";
};

struct VideoConfig {
    std::string input_path = "samples/traffic.mp4";
    std::string output_path = "output/result.mp4";
    bool show_display = true;
    bool save_output = true;
    int fps = 30;
    std::vector<int> resolution = {1280, 720};
};

struct VisualizationConfig {
    std::vector<int> line_color = {0, 0, 255};
    int line_thickness = 2;
    std::vector<int> text_color = {255, 255, 255};
    float text_scale = 0.8f;
    int box_thickness = 2;
};

struct AppConfig {
    ModelConfig model;
    TrackerConfig tracker;
    LineConfig line;
    VideoConfig video;
    VisualizationConfig visualization;

    static AppConfig load(const std::string& config_path = "config/config.yaml");
};

