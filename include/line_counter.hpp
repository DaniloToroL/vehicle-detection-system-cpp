#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <set>
#include <string>
#include "tracker.hpp"
#include "config.hpp"

struct CrossingEvent {
    int track_id;
    std::string timestamp;
    std::string direction;  // "up", "down", "left", "right"
    std::string class_name;
    cv::Point2f centroid;
};

class LineCounter {
public:
    LineCounter(const AppConfig& config);
    
    void update(const std::vector<TrackedObject>& tracked_objects);
    std::map<std::string, int> get_statistics() const;
    int get_total_count() const;
    void reset();
    
    std::vector<CrossingEvent> crossing_events;
    
private:
    AppConfig config_;
    cv::Point2f line_start_;
    cv::Point2f line_end_;
    
    std::map<int, cv::Point2f> previous_positions_;
    std::set<int> crossed_ids_;
    
    int count_up_ = 0;
    int count_down_ = 0;
    int count_left_ = 0;
    int count_right_ = 0;
    
    bool line_intersection(const cv::Point2f& p1, const cv::Point2f& p2,
                          const cv::Point2f& line_start, const cv::Point2f& line_end) const;
    std::string determine_direction(const cv::Point2f& prev_pos, 
                                    const cv::Point2f& current_pos) const;
    void record_crossing(int track_id, const std::string& direction,
                        const std::string& class_name, const cv::Point2f& centroid);
};

