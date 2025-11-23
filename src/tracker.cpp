#include "../include/tracker.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>

// COCO class names mapping
static std::string get_class_name(int class_id) {
    static const std::map<int, std::string> class_names = {
        {0, "person"}, {1, "bicycle"}, {2, "car"}, {3, "motorcycle"},
        {5, "bus"}, {7, "truck"}
    };
    auto it = class_names.find(class_id);
    return (it != class_names.end()) ? it->second : "unknown";
}

ObjectTracker::ObjectTracker(const AppConfig& config) 
    : config_(config), next_id_(1) {
}

ObjectTracker::~ObjectTracker() = default;

cv::Point2f ObjectTracker::calculate_centroid(const std::vector<float>& bbox) {
    float cx = (bbox[0] + bbox[2]) / 2.0f;
    float cy = (bbox[1] + bbox[3]) / 2.0f;
    return cv::Point2f(cx, cy);
}

float ObjectTracker::calculate_iou(const std::vector<float>& bbox1, const std::vector<float>& bbox2) {
    float x1 = std::max(bbox1[0], bbox2[0]);
    float y1 = std::max(bbox1[1], bbox2[1]);
    float x2 = std::min(bbox1[2], bbox2[2]);
    float y2 = std::min(bbox1[3], bbox2[3]);
    
    if (x2 < x1 || y2 < y1) return 0.0f;
    
    float intersection = (x2 - x1) * (y2 - y1);
    float area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1]);
    float area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1]);
    float union_area = area1 + area2 - intersection;
    
    return (union_area > 0) ? (intersection / union_area) : 0.0f;
}

void ObjectTracker::predict() {
    // Simple prediction: assume objects continue moving
    // In a full implementation, you'd use Kalman filter here
    for (auto& track : tracks_) {
        track.time_since_update++;
    }
}

void ObjectTracker::update_tracks(const std::vector<Detection>& detections) {
    // Predict current positions
    predict();
    
    // Calculate cost matrix (IOU distances)
    std::vector<std::vector<float>> cost_matrix(tracks_.size(), 
                                                  std::vector<float>(detections.size(), 0.0f));
    
    for (size_t i = 0; i < tracks_.size(); i++) {
        for (size_t j = 0; j < detections.size(); j++) {
            float iou = calculate_iou(tracks_[i].bbox, detections[j].bbox);
            cost_matrix[i][j] = 1.0f - iou;  // Convert to distance
        }
    }
    
    // Simple Hungarian algorithm (greedy matching for simplicity)
    std::vector<bool> matched_detections(detections.size(), false);
    std::vector<bool> matched_tracks(tracks_.size(), false);
    
    // Match tracks to detections
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (matched_tracks[i]) continue;
        
        float best_iou = 0.0f;
        int best_detection = -1;
        
        for (size_t j = 0; j < detections.size(); j++) {
            if (matched_detections[j]) continue;
            
            float iou = 1.0f - cost_matrix[i][j];
            if (iou > best_iou && iou > (1.0f - config_.tracker.max_iou_distance)) {
                best_iou = iou;
                best_detection = j;
            }
        }
        
        if (best_detection >= 0) {
            // Update track
            tracks_[i].bbox = detections[best_detection].bbox;
            tracks_[i].centroid = calculate_centroid(detections[best_detection].bbox);
            tracks_[i].confidence = detections[best_detection].confidence;
            tracks_[i].time_since_update = 0;
            tracks_[i].hits++;
            
            // Update class using voting mechanism
            int detected_class = detections[best_detection].class_id;
            tracks_[i].class_votes[detected_class]++;
            
            // Update stable class if we have enough votes and it's different
            // Require at least 3 votes and majority (60%+) to change class
            int total_votes = 0;
            for (const auto& [cls, votes] : tracks_[i].class_votes) {
                total_votes += votes;
            }
            
            // Find the class with most votes
            int best_class = tracks_[i].stable_class_id;
            int max_votes = 0;
            for (const auto& [cls, votes] : tracks_[i].class_votes) {
                if (votes > max_votes) {
                    max_votes = votes;
                    best_class = cls;
                }
            }
            
            // Only update class if:
            // 1. We have at least 3 detections (hits >= 3)
            // 2. The new class has at least 60% of votes
            // 3. The new class is different from current
            if (tracks_[i].hits >= 3 && 
                max_votes >= static_cast<int>(total_votes * 0.6) &&
                best_class != tracks_[i].stable_class_id) {
                tracks_[i].stable_class_id = best_class;
                tracks_[i].stable_class_name = get_class_name(best_class);
            }
            
            // If track is new (hits < 3), use the most recent detection
            if (tracks_[i].hits < 3) {
                tracks_[i].stable_class_id = detected_class;
                tracks_[i].stable_class_name = detections[best_detection].class_name;
            }
            
            // Use stable class for display
            tracks_[i].class_id = tracks_[i].stable_class_id;
            tracks_[i].class_name = tracks_[i].stable_class_name;
            
            // Add to trajectory
            tracks_[i].trajectory.push_back(tracks_[i].centroid);
            if (tracks_[i].trajectory.size() > 30) {
                tracks_[i].trajectory.erase(tracks_[i].trajectory.begin());
            }
            
            matched_tracks[i] = true;
            matched_detections[best_detection] = true;
        }
    }
    
    // Create new tracks for unmatched detections
    for (size_t j = 0; j < detections.size(); j++) {
        if (!matched_detections[j]) {
            Track new_track;
            new_track.id = next_id_++;
            new_track.bbox = detections[j].bbox;
            new_track.centroid = calculate_centroid(detections[j].bbox);
            new_track.confidence = detections[j].confidence;
            new_track.class_id = detections[j].class_id;
            new_track.class_name = detections[j].class_name;
            new_track.age = 0;
            new_track.hits = 1;
            new_track.time_since_update = 0;
            new_track.trajectory.push_back(new_track.centroid);
            
            // Initialize class voting
            new_track.stable_class_id = detections[j].class_id;
            new_track.stable_class_name = detections[j].class_name;
            new_track.class_votes[detections[j].class_id] = 1;
            new_track.class_update_threshold = 3;
            
            tracks_.push_back(new_track);
        }
    }
    
    // Remove old tracks
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
            [this](const Track& track) {
                return (track.time_since_update > config_.tracker.max_age) ||
                       (track.hits < config_.tracker.n_init && track.time_since_update > 0);
            }),
        tracks_.end()
    );
}

std::vector<TrackedObject> ObjectTracker::update(const std::vector<Detection>& detections, 
                                                 const cv::Mat& frame) {
    update_tracks(detections);
    
    std::vector<TrackedObject> tracked_objects;
    
    for (const auto& track : tracks_) {
        // Only return confirmed tracks
        if (track.hits >= config_.tracker.n_init && track.time_since_update == 0) {
            tracked_objects.push_back(TrackedObject{
                track.id,
                track.bbox,
                track.confidence,
                track.class_id,
                track.class_name,
                track.centroid
            });
        }
    }
    
    return tracked_objects;
}

std::vector<cv::Point2f> ObjectTracker::get_trajectory(int track_id) const {
    for (const auto& track : tracks_) {
        if (track.id == track_id) {
            return track.trajectory;
        }
    }
    return {};
}

int ObjectTracker::get_total_vehicle_count() const {
    std::set<int> unique_ids;
    for (const auto& track : tracks_) {
        if (track.hits >= config_.tracker.n_init) {
            unique_ids.insert(track.id);
        }
    }
    return unique_ids.size();
}

