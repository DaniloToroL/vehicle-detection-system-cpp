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
    for (auto& track : tracks_) {
        track.time_since_update++;
        
        // Apply velocity to the bounding box (Simple Motion Model)
        // Only predict if we have a valid velocity (after at least 2 frames)
        if (track.age > 1) {
            track.bbox[0] += track.velocity.x; // x1
            track.bbox[1] += track.velocity.y; // y1
            track.bbox[2] += track.velocity.x; // x2
            track.bbox[3] += track.velocity.y; // y2
            
            // Update centroid
            track.centroid.x += track.velocity.x;
            track.centroid.y += track.velocity.y;
        }
    }
}

void ObjectTracker::update_tracks(const std::vector<Detection>& detections) {
    // 1. Predict with Velocity Decay
    // Decay prevents the box from "flying away" if the object stops or slows down
    for (auto& track : tracks_) {
        track.time_since_update++;
        if (track.age > 1) {
            // Apply velocity
            track.bbox[0] += track.velocity.x;
            track.bbox[1] += track.velocity.y;
            track.bbox[2] += track.velocity.x;
            track.bbox[3] += track.velocity.y;
            track.centroid.x += track.velocity.x;
            track.centroid.y += track.velocity.y;
            
            // Decay velocity (friction) to stabilize prediction
            track.velocity.x *= 0.9f;
            track.velocity.y *= 0.9f;
        }
    }
    
    // Pre-calculate areas
    std::vector<float> det_areas;
    for (const auto& det : detections) {
        float w = det.bbox[2] - det.bbox[0];
        float h = det.bbox[3] - det.bbox[1];
        det_areas.push_back(w * h);
    }

    // --- Helper: Containment Score ---
    auto get_containment = [](const std::vector<float>& box1, const std::vector<float>& box2) {
        float x1 = std::max(box1[0], box2[0]);
        float y1 = std::max(box1[1], box2[1]);
        float x2 = std::min(box1[2], box2[2]);
        float y2 = std::min(box1[3], box2[3]);
        if (x2 < x1 || y2 < y1) return 0.0f;
        float intersection = (x2 - x1) * (y2 - y1);
        float area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
        float area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);
        float min_area = std::min(area1, area2);
        return (min_area > 0) ? (intersection / min_area) : 0.0f;
    };

    // --- Helper: Relaxed Size Check ---
    auto is_size_compatible = [](float area1, float area2) {
        // Relaxed limits: Allow 0.3x to 3.0x change
        // This fixes the #2 -> #22 switch by tolerating detection jitter
        float ratio = area1 / area2;
        return ratio > 0.3f && ratio < 3.3f;
    };

    std::vector<bool> matched_detections(detections.size(), false);
    std::vector<bool> matched_tracks(tracks_.size(), false);
    
    // =================================================================
    // STAGE 1: Scoring Matrix (IOU + Containment)
    // =================================================================
    std::vector<std::vector<float>> scores(tracks_.size(), std::vector<float>(detections.size(), 0.0f));
    
    for (size_t i = 0; i < tracks_.size(); i++) {
        float track_w = tracks_[i].bbox[2] - tracks_[i].bbox[0];
        float track_h = tracks_[i].bbox[3] - tracks_[i].bbox[1];
        float track_area = track_w * track_h;
                          
        for (size_t j = 0; j < detections.size(); j++) {
            float iou = calculate_iou(tracks_[i].bbox, detections[j].bbox);
            float containment = get_containment(tracks_[i].bbox, detections[j].bbox);
            
            bool size_ok = is_size_compatible(track_area, det_areas[j]);
            
            // Scoring Logic:
            if (size_ok) {
                // Normal match: IOU is king
                scores[i][j] = iou;
            } else if (containment > 0.8f) {
                // Special match: Cabin inside Truck (Size mismatch allowed here)
                scores[i][j] = 0.5f + (containment * 0.4f);
            } else {
                // Invalid match: Size mismatch and no containment
                scores[i][j] = 0.0f;
            }
        }
    }

    // Greedy Matching
    for (size_t i = 0; i < tracks_.size(); i++) {
        float best_score = 0.0f;
        int best_detection = -1;
        
        for (size_t j = 0; j < detections.size(); j++) {
            if (matched_detections[j]) continue;
            // Threshold 0.25 (slightly lower to catch fast movers)
            if (scores[i][j] > best_score && scores[i][j] > 0.25f) {
                best_score = scores[i][j];
                best_detection = j;
            }
        }
        
        if (best_detection >= 0) {
            update_track_data(i, detections[best_detection]);
            matched_tracks[i] = true;
            matched_detections[best_detection] = true;
        }
    }
    
    // =================================================================
    // STAGE 2: Distance Fallback (The Rescue)
    // =================================================================
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (matched_tracks[i]) continue;
        
        float track_w = tracks_[i].bbox[2] - tracks_[i].bbox[0];
        float track_h = tracks_[i].bbox[3] - tracks_[i].bbox[1];
        float track_area = track_w * track_h;
        // Large search radius (2.5x) to catch fast cars
        float search_radius = std::max(track_w, track_h) * 2.5f;
        
        float best_dist = std::numeric_limits<float>::max();
        int best_detection = -1;
        
        for (size_t j = 0; j < detections.size(); j++) {
            if (matched_detections[j]) continue;
            
            // Check size compatibility (using relaxed limits)
            if (!is_size_compatible(track_area, det_areas[j])) continue;

            cv::Point2f det_center = calculate_centroid(detections[j].bbox);
            float dist = std::sqrt(std::pow(det_center.x - tracks_[i].centroid.x, 2) + 
                                 std::pow(det_center.y - tracks_[i].centroid.y, 2));
                                 
            if (dist < best_dist && dist < search_radius) {
                best_dist = dist;
                best_detection = j;
            }
        }
        
        if (best_detection >= 0) {
            update_track_data(i, detections[best_detection]);
            matched_tracks[i] = true;
            matched_detections[best_detection] = true;
        }
    }
    
    // Create new tracks
    for (size_t j = 0; j < detections.size(); j++) {
        if (!matched_detections[j]) {
            create_new_track(detections[j]);
        }
    }
    
    // Cleanup
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
        [this](const Track& track) {
            return (track.time_since_update > config_.tracker.max_age);
        }), tracks_.end());
}

void ObjectTracker::update_track_data(size_t track_idx, const Detection& det) {
    // 1. Velocity Calculation (from previous step)
    cv::Point2f new_centroid = calculate_centroid(det.bbox);
    float alpha = 0.7f; // Smoothing factor
    float dx = new_centroid.x - tracks_[track_idx].centroid.x;
    float dy = new_centroid.y - tracks_[track_idx].centroid.y;
    
    if (tracks_[track_idx].age > 0) {
        tracks_[track_idx].velocity.x = alpha * dx + (1.0f - alpha) * tracks_[track_idx].velocity.x;
        tracks_[track_idx].velocity.y = alpha * dy + (1.0f - alpha) * tracks_[track_idx].velocity.y;
    } else {
        tracks_[track_idx].velocity = cv::Point2f(dx, dy);
    }

    // 2. Standard Updates
    tracks_[track_idx].bbox = det.bbox;
    tracks_[track_idx].centroid = new_centroid;
    tracks_[track_idx].confidence = det.confidence;
    tracks_[track_idx].time_since_update = 0;
    tracks_[track_idx].hits++;
    tracks_[track_idx].age++;
    
    // 3. Class Voting Logic
    tracks_[track_idx].class_votes[det.class_id]++;
    
    int total_votes = 0;
    for (const auto& [cls, votes] : tracks_[track_idx].class_votes) total_votes += votes;
    
    int best_class = tracks_[track_idx].stable_class_id;
    int max_votes = 0;
    for (const auto& [cls, votes] : tracks_[track_idx].class_votes) {
        if (votes > max_votes) {
            max_votes = votes;
            best_class = cls;
        }
    }
    
    if (tracks_[track_idx].hits >= 3 && 
        max_votes >= static_cast<int>(total_votes * 0.6) &&
        best_class != tracks_[track_idx].stable_class_id) {
        tracks_[track_idx].stable_class_id = best_class;
        // You'll need to re-fetch the class name string here or store it in the map
    }
    
    // Update display class
    tracks_[track_idx].class_id = tracks_[track_idx].stable_class_id;
    
    tracks_[track_idx].trajectory.push_back(tracks_[track_idx].centroid);
    if (tracks_[track_idx].trajectory.size() > 30) {
        tracks_[track_idx].trajectory.erase(tracks_[track_idx].trajectory.begin());
    }
}

void ObjectTracker::create_new_track(const Detection& det) {
    Track new_track;
    new_track.id = next_id_++;
    new_track.bbox = det.bbox;
    new_track.centroid = calculate_centroid(det.bbox);
    new_track.confidence = det.confidence;
    new_track.class_id = det.class_id;
    new_track.class_name = det.class_name;
    new_track.age = 0;
    new_track.hits = 1;
    new_track.time_since_update = 0;
    new_track.trajectory.push_back(new_track.centroid);
    new_track.velocity = cv::Point2f(0, 0); // Initialize velocity
    
    new_track.stable_class_id = det.class_id;
    new_track.stable_class_name = det.class_name;
    new_track.class_votes[det.class_id] = 1;
    new_track.class_update_threshold = 3;
    
    tracks_.push_back(new_track);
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

