#include "../include/detector.hpp"
#include <opencv2/dnn.hpp>
#include <iostream>
#include <algorithm>
#include <cmath>

#ifdef USE_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

// COCO class names (all 80 classes)
static const std::vector<std::string> COCO_CLASS_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
};

ObjectDetector::ObjectDetector(const AppConfig& config) : config_(config) {
#ifdef USE_ONNX_RUNTIME
    try {
        env_ = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "VehicleDetection");
        
        Ort::SessionOptions session_options;
        
        // Set device (CPU or CUDA)
        if (config.model.device == "cuda") {
            OrtCUDAProviderOptions cuda_options{};
            session_options.AppendExecutionProvider_CUDA(cuda_options);
        }
        
        // Load model
        session_ = new Ort::Session(env_, config.model.name.c_str(), session_options);
        
        // Get input/output info
        Ort::AllocatorWithDefaultOptions allocator;
        size_t num_input_nodes = session_->GetInputCount();
        size_t num_output_nodes = session_->GetOutputCount();
        
        // Get input shape
        auto input_info = session_->GetInputTypeInfo(0);
        auto input_tensor_info = input_info.GetTensorTypeAndShapeInfo();
        input_shape_ = input_tensor_info.GetShape();
        
        // Get input/output names
        for (size_t i = 0; i < num_input_nodes; i++) {
            auto name = session_->GetInputNameAllocated(i, allocator);
            input_names_.push_back(name.get());
        }
        for (size_t i = 0; i < num_output_nodes; i++) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(name.get());
        }
        
        memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
    } catch (const std::exception& e) {
        std::cerr << "Error loading ONNX model: " << e.what() << std::endl;
        throw;
    }
#else
    // Fallback: Use OpenCV DNN
    try {
        net_ = cv::dnn::readNetFromONNX(config.model.name);
        if (config.model.device == "cuda") {
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
        } else {
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error loading model with OpenCV DNN: " << e.what() << std::endl;
        throw;
    }
#endif
}

ObjectDetector::~ObjectDetector() {
#ifdef USE_ONNX_RUNTIME
    if (session_) {
        delete session_;
    }
#endif
}

// Postprocessing function (used by both ONNX and OpenCV DNN)
std::vector<Detection> ObjectDetector::postprocess(const std::vector<float>& output,
    const cv::Size& original_size) {
        std::vector<Detection> detections;

        int num_classes = 80;
        int num_features = 4 + num_classes;
        int num_detections = output.size() / num_features;

        // 1. COLLECT ALL CANDIDATE BOXES
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> class_ids; // Keep track, but we will override later

        for (int i = 0; i < num_detections; i++) {
        int offset = i * num_features;

        // ... (Keep existing coordinate calculation logic) ...
        float raw_x = output[offset + 0];
        float raw_y = output[offset + 1];
        float raw_w = output[offset + 2];
        float raw_h = output[offset + 3];

        float scale_x = static_cast<float>(original_size.width) / 640.0f;
        float scale_y = static_cast<float>(original_size.height) / 640.0f;

        float center_x = raw_x * scale_x;
        float center_y = raw_y * scale_y;
        float width = raw_w * scale_x;
        float height = raw_h * scale_y;

        // ... (Keep existing score logic) ...
        int best_class = 0;
        float best_score = output[offset + 4];
        for (int j = 1; j < num_classes; j++) {
        float score = output[offset + 4 + j];
        if (score > best_score) {
        best_score = score;
        best_class = j;
        }
        }

        if (best_score < config_.model.confidence_threshold) continue;

        // CRITICAL CHANGE 1: IGNORE CLASS FILTERING
        // Since we want to detect EVERYTHING that looks like a vehicle,
        // we accept it regardless of the specific class ID, as long as it's a vehicle type.
        // (You can still filter by specific COCO IDs if you want to avoid 'bench' or 'bird')
        bool is_vehicle = false;
        // Standard COCO vehicle classes: 2=car, 3=motorcycle, 5=bus, 7=truck
        if (best_class == 2 || best_class == 3 || best_class == 5 || best_class == 7) {
        is_vehicle = true;
        }
        if (!is_vehicle) continue;

        // Convert to rect
        int x1 = static_cast<int>(center_x - width / 2.0f);
        int y1 = static_cast<int>(center_y - height / 2.0f);
        int w = static_cast<int>(width);
        int h = static_cast<int>(height);

        boxes.push_back(cv::Rect(x1, y1, w, h));
        scores.push_back(best_score);
        class_ids.push_back(best_class);
        }

        // 2. STANDARD NMS (Removes high overlaps)
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, scores, 0.0f, config_.model.iou_threshold, indices);

        std::vector<Detection> temp_detections;
        for (int idx : indices) {
        Detection det;
        det.bbox = {
        static_cast<float>(boxes[idx].x),
        static_cast<float>(boxes[idx].y),
        static_cast<float>(boxes[idx].x + boxes[idx].width),
        static_cast<float>(boxes[idx].y + boxes[idx].height)
        };
        det.confidence = scores[idx];

        // CRITICAL CHANGE 2: FORCE SINGLE CLASS
        // We set everything to class 0 ("Vehicle")
        // This stops the tracker from creating new IDs if the model flickers between Truck/Car
        det.class_id = 0; 
        det.class_name = "vehicle"; 

        temp_detections.push_back(det);
        }

        // 3. CONTAINMENT FILTER (Removes boxes inside other boxes)
        // This fixes the "Truck Bed vs Truck Cab" issue
        std::vector<bool> keep(temp_detections.size(), true);

        for (size_t i = 0; i < temp_detections.size(); i++) {
        if (!keep[i]) continue;

        for (size_t j = 0; j < temp_detections.size(); j++) {
        if (i == j || !keep[j]) continue;

        // Calculate intersection area
        float ix1 = std::max(temp_detections[i].bbox[0], temp_detections[j].bbox[0]);
        float iy1 = std::max(temp_detections[i].bbox[1], temp_detections[j].bbox[1]);
        float ix2 = std::min(temp_detections[i].bbox[2], temp_detections[j].bbox[2]);
        float iy2 = std::min(temp_detections[i].bbox[3], temp_detections[j].bbox[3]);

        float iw = std::max(0.0f, ix2 - ix1);
        float ih = std::max(0.0f, iy2 - iy1);
        float intersection = iw * ih;

        float area_i = (temp_detections[i].bbox[2] - temp_detections[i].bbox[0]) * (temp_detections[i].bbox[3] - temp_detections[i].bbox[1]);

        // Check if Box I is mostly inside Box J (e.g., > 85% covered)
        if (area_i > 0 && (intersection / area_i) > 0.85f) {
        // Box I is inside Box J. 
        // Usually we keep the larger one (J), so we remove I.
        // UNLESS Box I has significantly higher confidence? 
        // For tracking, geometry (larger box) is usually better.
        keep[i] = false; 
        break;
        }
        }
        }

        // Final collection
        for (size_t i = 0; i < temp_detections.size(); i++) {
        if (keep[i]) {
        detections.push_back(temp_detections[i]);
        }
        }

    return detections;
}
#ifdef USE_ONNX_RUNTIME
cv::Mat ObjectDetector::preprocess(const cv::Mat& frame) {
    // YOLO typically expects 640x640 input
    int input_size = 640;
    cv::Mat resized, blob;
    cv::resize(frame, resized, cv::Size(input_size, input_size));
    resized.convertTo(blob, CV_32F, 1.0 / 255.0);
    return blob;
}
#endif

std::vector<Detection> ObjectDetector::detect(const cv::Mat& frame) {
#ifdef USE_ONNX_RUNTIME
    try {
        // Preprocess
        cv::Mat preprocessed = preprocess(frame);
        
        // Create input tensor
        std::vector<float> input_data;
        input_data.assign((float*)preprocessed.data, 
                         (float*)preprocessed.data + preprocessed.total() * preprocessed.channels());
        
        // Prepare input shape [1, 3, 640, 640]
        std::vector<int64_t> input_shape = {1, 3, 640, 640};
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, input_data.data(), input_data.size(),
            input_shape.data(), input_shape.size());
        
        // Run inference
        auto output_tensors = session_->Run(Ort::RunOptions{nullptr},
                                           input_names_.data(), &input_tensor, 1,
                                           output_names_.data(), output_names_.size());
        
        // Get output
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
        
        size_t output_size = 1;
        for (auto dim : output_shape) {
            output_size *= dim;
        }
        
        
        std::vector<float> output(output_data, output_data + output_size);
        
        // Postprocess
        return postprocess(output, frame.size());
        
    } catch (const std::exception& e) {
        return {};
    }
#else
    // Fallback: OpenCV DNN
    try {
        cv::Mat blob;
        cv::dnn::blobFromImage(frame, blob, 1.0/255.0, cv::Size(640, 640), cv::Scalar(), true, false);
        net_.setInput(blob);
        std::vector<cv::Mat> outputs;
        net_.forward(outputs, net_.getUnconnectedOutLayersNames());
        
        if (outputs.empty()) {
            return {};
        }
        
        // YOLOv11 output format: [1, 8400, 84] or [1, 84, 8400]
        cv::Mat output = outputs[0];
        
        
        // Handle different output formats
        std::vector<float> output_vec;
        
        if (output.dims == 3) {
            // Shape is [1, 84, 8400] or [1, 8400, 84]
            int dim1 = output.size[1];
            int dim2 = output.size[2];
            
            if (dim1 == 84 && dim2 == 8400) {
                // Format: [1, 84, 8400] - transpose to [8400, 84]
                // Access as: output[0][feature][detection]
                output_vec.resize(8400 * 84);
                for (int det = 0; det < 8400; det++) {
                    for (int feat = 0; feat < 84; feat++) {
                        // Access: output.at<float>(0, feat, det)
                        float* ptr = output.ptr<float>(0, feat);
                        output_vec[det * 84 + feat] = ptr[det];
                    }
                }
            } else if (dim1 == 8400 && dim2 == 84) {
                // Format: [1, 8400, 84] - already in correct format
                output_vec.assign((float*)output.data, (float*)output.data + output.total());
            } else {
                // Unknown format, try flattening
                output = output.reshape(1, 1);
                output_vec.assign((float*)output.data, (float*)output.data + output.total());
            }
        } else {
            // Flatten output for processing
            output = output.reshape(1, 1);
            output_vec.assign((float*)output.data, (float*)output.data + output.total());
        }
        
        // Use the same postprocessing as ONNX
        return postprocess(output_vec, frame.size());
        
    } catch (const std::exception& e) {
        return {};
    }
#endif
}

