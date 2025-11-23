#include "../include/config.hpp"
#include <yaml-cpp/yaml.h>
#include <fstream>
#include <iostream>

AppConfig AppConfig::load(const std::string& config_path) {
    AppConfig config;
    
    std::ifstream file(config_path);
    if (!file.good()) {
        std::cerr << "Warning: Config file " << config_path << " not found. Using defaults." << std::endl;
        return config;
    }
    
    try {
        YAML::Node yaml_config = YAML::LoadFile(config_path);
        
        // Model config
        if (yaml_config["model"]) {
            auto model_node = yaml_config["model"];
            if (model_node["name"]) config.model.name = model_node["name"].as<std::string>();
            if (model_node["confidence_threshold"]) config.model.confidence_threshold = model_node["confidence_threshold"].as<float>();
            if (model_node["iou_threshold"]) config.model.iou_threshold = model_node["iou_threshold"].as<float>();
            if (model_node["classes"]) config.model.classes = model_node["classes"].as<std::vector<int>>();
            if (model_node["device"]) config.model.device = model_node["device"].as<std::string>();
        }
        
        // Tracker config
        if (yaml_config["tracker"]) {
            auto tracker_node = yaml_config["tracker"];
            if (tracker_node["max_age"]) config.tracker.max_age = tracker_node["max_age"].as<int>();
            if (tracker_node["n_init"]) config.tracker.n_init = tracker_node["n_init"].as<int>();
            if (tracker_node["max_iou_distance"]) config.tracker.max_iou_distance = tracker_node["max_iou_distance"].as<float>();
        }
        
        // Line config
        if (yaml_config["line"]) {
            auto line_node = yaml_config["line"];
            if (line_node["coordinates"]) config.line.coordinates = line_node["coordinates"].as<std::vector<int>>();
            if (line_node["direction"]) config.line.direction = line_node["direction"].as<std::string>();
        }
        
        // Video config
        if (yaml_config["video"]) {
            auto video_node = yaml_config["video"];
            if (video_node["input_path"]) config.video.input_path = video_node["input_path"].as<std::string>();
            if (video_node["output_path"]) config.video.output_path = video_node["output_path"].as<std::string>();
            if (video_node["show_display"]) config.video.show_display = video_node["show_display"].as<bool>();
            if (video_node["save_output"]) config.video.save_output = video_node["save_output"].as<bool>();
            if (video_node["fps"]) config.video.fps = video_node["fps"].as<int>();
            if (video_node["resolution"]) config.video.resolution = video_node["resolution"].as<std::vector<int>>();
        }
        
        // Visualization config
        if (yaml_config["visualization"]) {
            auto vis_node = yaml_config["visualization"];
            if (vis_node["line_color"]) config.visualization.line_color = vis_node["line_color"].as<std::vector<int>>();
            if (vis_node["line_thickness"]) config.visualization.line_thickness = vis_node["line_thickness"].as<int>();
            if (vis_node["text_color"]) config.visualization.text_color = vis_node["text_color"].as<std::vector<int>>();
            if (vis_node["text_scale"]) config.visualization.text_scale = vis_node["text_scale"].as<float>();
            if (vis_node["box_thickness"]) config.visualization.box_thickness = vis_node["box_thickness"].as<int>();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << ". Using defaults." << std::endl;
    }
    
    return config;
}

