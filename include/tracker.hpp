#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <set>
#include <memory>
#include "detector.hpp"
#include "config.hpp"

struct TrackedObject {
    int track_id;
    std::vector<float> bbox;  // [x1, y1, x2, y2]
    float confidence;
    int class_id;
    std::string class_name;
    cv::Point2f centroid;
};

class ObjectTracker {
public:
    ObjectTracker(const AppConfig& config);
    ~ObjectTracker();
    
    std::vector<TrackedObject> update(const std::vector<Detection>& detections, const cv::Mat& frame);
    std::vector<cv::Point2f> get_trajectory(int track_id) const;
    int get_total_vehicle_count() const;
    
private:
    AppConfig config_;
    
    struct Track {
        int id;
        std::vector<float> bbox;
        cv::Point2f centroid;
        int age;
        int hits;
        int time_since_update;
        int class_id;
        std::string class_name;
        float confidence;
        std::vector<cv::Point2f> trajectory;
        
        cv::Point2f velocity; // Add this: (dx, dy) per frame

        // Class voting mechanism to maintain consistent labels
        std::map<int, int> class_votes;  // class_id -> vote count
        int stable_class_id;  // The stable class ID after voting
        std::string stable_class_name;
        int class_update_threshold;  // Number of votes needed to change class
    };
    
    std::vector<Track> tracks_;
    int next_id_;
    
    float calculate_iou(const std::vector<float>& bbox1, const std::vector<float>& bbox2);
    cv::Point2f calculate_centroid(const std::vector<float>& bbox);
    void update_tracks(const std::vector<Detection>& detections);
    void predict();

    // Add these helper declarations
    void update_track_data(size_t track_idx, const Detection& det);
    void create_new_track(const Detection& det);
};

