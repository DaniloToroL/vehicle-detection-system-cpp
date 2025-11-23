#include <iostream>
#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#else
#include <cstdlib>
#include <sys/types.h>
#endif
#include "../include/config.hpp"
#include "../include/video_processor.hpp"

void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n"
              << "Options:\n"
              << "  -i, --input PATH       Path to input video file\n"
              << "  -o, --output PATH      Path to output video file\n"
              << "  -c, --config PATH      Path to configuration file (default: config/config.yaml)\n"
              << "  --line COORDS          Counting line coordinates as \"x1,y1,x2,y2\" (e.g., \"100,300,500,300\")\n"
              << "  --no-display           Disable real-time display\n"
              << "  --no-save              Do not save output video\n"
              << "  -h, --help             Show this help message\n"
              << std::endl;
}

std::vector<std::string> parse_line_coordinates(const std::string& line_str) {
    std::vector<std::string> coords;
    std::stringstream ss(line_str);
    std::string item;
    
    while (std::getline(ss, item, ',')) {
        coords.push_back(item);
    }
    
    return coords;
}

int main(int argc, char* argv[]) {
    
    // Parse command line arguments
    std::string config_path = "config/config.yaml";
    std::string input_path;
    std::string output_path;
    std::string line_coords;
    bool show_display = true;
    bool save_output = true;
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-i" || arg == "--input") {
            if (i + 1 < argc) {
                input_path = argv[++i];
            } else {
                std::cerr << "Error: --input requires a path argument" << std::endl;
                return 1;
            }
        } else if (arg == "-o" || arg == "--output") {
            if (i + 1 < argc) {
                output_path = argv[++i];
            } else {
                std::cerr << "Error: --output requires a path argument" << std::endl;
                return 1;
            }
        } else if (arg == "-c" || arg == "--config") {
            if (i + 1 < argc) {
                config_path = argv[++i];
            } else {
                std::cerr << "Error: --config requires a path argument" << std::endl;
                return 1;
            }
        } else if (arg == "--line") {
            if (i + 1 < argc) {
                line_coords = argv[++i];
            } else {
                std::cerr << "Error: --line requires coordinates argument" << std::endl;
                return 1;
            }
        } else if (arg == "--no-display") {
            show_display = false;
        } else if (arg == "--no-save") {
            save_output = false;
        }
    }
    
    // Load configuration
    AppConfig app_config = AppConfig::load(config_path);
    
    // Override config with CLI arguments
    if (!input_path.empty()) {
        app_config.video.input_path = input_path;
    }
    if (!output_path.empty()) {
        app_config.video.output_path = output_path;
    }
    if (!line_coords.empty()) {
        auto coords = parse_line_coordinates(line_coords);
        if (coords.size() != 4) {
            std::cerr << "Error: Line must have exactly 4 coordinates" << std::endl;
            return 1;
        }
        app_config.line.coordinates.clear();
        for (const auto& coord : coords) {
            try {
                app_config.line.coordinates.push_back(std::stoi(coord));
            } catch (const std::exception& e) {
                std::cerr << "Error parsing line coordinates: " << e.what() << std::endl;
                return 1;
            }
        }
    }
    app_config.video.show_display = show_display;
    app_config.video.save_output = save_output;
    
    // Validate input file exists
    std::ifstream file_check(app_config.video.input_path);
    if (!file_check.good()) {
        std::cerr << "Error: Input file not found: " << app_config.video.input_path << std::endl;
        std::cerr << "\nPlease provide a valid input video using --input option." << std::endl;
        return 1;
    }
    file_check.close();
    
    // Create output directory if needed
    if (app_config.video.save_output) {
        std::string out_path = app_config.video.output_path;
        size_t last_slash = out_path.find_last_of("/\\");
        if (last_slash != std::string::npos) {
            std::string dir_path = out_path.substr(0, last_slash);
            // Create directory recursively
            #ifdef _WIN32
            // Create parent directories recursively on Windows
            std::string path = dir_path;
            std::string current_path;
            for (size_t i = 0; i < path.length(); i++) {
                if (path[i] == '/' || path[i] == '\\') {
                    if (!current_path.empty()) {
                        _mkdir(current_path.c_str());
                    }
                    current_path += path[i];
                } else {
                    current_path += path[i];
                }
            }
            // Create final directory
            if (!current_path.empty()) {
                _mkdir(current_path.c_str());
            }
            #else
            // Create parent directories recursively on Unix
            std::string cmd = "mkdir -p \"" + dir_path + "\"";
            system(cmd.c_str());
            #endif
        }
    }
    
    // Process video
    try {
        VideoProcessor processor(app_config);
        processor.process_video();
    } catch (const std::exception& e) {
        std::cerr << "\n\nError during processing: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}

