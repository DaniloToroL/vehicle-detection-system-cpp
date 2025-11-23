#include "../include/line_counter.hpp"
#include <ctime>
#include <sstream>
#include <iomanip>
#include <iostream>

LineCounter::LineCounter(const AppConfig& config) : config_(config) {
    if (config.line.coordinates.size() >= 4) {
        line_start_ = cv::Point2f(config.line.coordinates[0], config.line.coordinates[1]);
        line_end_ = cv::Point2f(config.line.coordinates[2], config.line.coordinates[3]);
    } else {
        line_start_ = cv::Point2f(0, 500);
        line_end_ = cv::Point2f(1280, 500);
    }
    
}

bool LineCounter::line_intersection(const cv::Point2f& p1, const cv::Point2f& p2,
                                   const cv::Point2f& line_start, const cv::Point2f& line_end) const {
    // Check if line segment p1-p2 intersects with line segment line_start-line_end
    // Using cross product method
    
    auto ccw = [](const cv::Point2f& A, const cv::Point2f& B, const cv::Point2f& C) -> bool {
        return (C.y - A.y) * (B.x - A.x) > (B.y - A.y) * (C.x - A.x);
    };
    
    bool cond1 = ccw(p1, line_start, line_end) != ccw(p2, line_start, line_end);
    bool cond2 = ccw(p1, p2, line_start) != ccw(p1, p2, line_end);
    
    return cond1 && cond2;
}

std::string LineCounter::determine_direction(const cv::Point2f& prev_pos,
                                            const cv::Point2f& current_pos) const {
    if (config_.line.direction == "vertical") {
        // For vertical lines, check if moving up or down
        if (current_pos.y < prev_pos.y) {
            return "up";
        } else {
            return "down";
        }
    } else {
        // For horizontal lines, check if moving left or right
        if (current_pos.x < prev_pos.x) {
            return "left";
        } else {
            return "right";
        }
    }
}

void LineCounter::record_crossing(int track_id, const std::string& direction,
                                 const std::string& class_name, const cv::Point2f& centroid) {
    // Get current timestamp
    auto now = std::time(nullptr);
    auto tm = *std::localtime(&now);
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
    std::string timestamp = oss.str();
    
    CrossingEvent event{
        track_id,
        timestamp,
        direction,
        class_name,
        centroid
    };
    
    crossing_events.push_back(event);
    
    // Update counters
    if (direction == "up") {
        count_up_++;
    } else if (direction == "down") {
        count_down_++;
    } else if (direction == "left") {
        count_left_++;
    } else if (direction == "right") {
        count_right_++;
    }
    
}

void LineCounter::update(const std::vector<TrackedObject>& tracked_objects) {
    for (const auto& obj : tracked_objects) {
        int track_id = obj.track_id;
        cv::Point2f current_pos = obj.centroid;
        
        // If we have a previous position, check for crossing
        if (previous_positions_.find(track_id) != previous_positions_.end()) {
            cv::Point2f prev_pos = previous_positions_[track_id];
            
            // Check if the trajectory crosses the line
            if (line_intersection(prev_pos, current_pos, line_start_, line_end_)) {
                // Only count if this ID hasn't crossed yet
                if (crossed_ids_.find(track_id) == crossed_ids_.end()) {
                    std::string direction = determine_direction(prev_pos, current_pos);
                    record_crossing(track_id, direction, obj.class_name, current_pos);
                    crossed_ids_.insert(track_id);
                }
            }
        }
        
        // Update previous position
        previous_positions_[track_id] = current_pos;
    }
}

std::map<std::string, int> LineCounter::get_statistics() const {
    return {
        {"total", get_total_count()},
        {"up", count_up_},
        {"down", count_down_},
        {"left", count_left_},
        {"right", count_right_}
    };
}

int LineCounter::get_total_count() const {
    return count_up_ + count_down_ + count_left_ + count_right_;
}

void LineCounter::reset() {
    previous_positions_.clear();
    crossed_ids_.clear();
    crossing_events.clear();
    count_up_ = 0;
    count_down_ = 0;
    count_left_ = 0;
    count_right_ = 0;
}

