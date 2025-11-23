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
    
    // YOLOv11 output format: After processing, data is [8400, 84] where:
    // - Each row is one detection: [x, y, w, h, class0_score, class1_score, ..., class79_score]
    // - x, y, w, h are normalized [0, 1]
    // - 8400 = number of detections (anchor points)
    // - 84 = 4 (bbox) + 80 (class scores)
    
    int num_classes = 80;
    int num_features = 4 + num_classes;  // 84
    int num_detections = output.size() / num_features;  // Calculate from size
    
    // Debug counters (removed prints for performance)
    static int total_checked = 0;
    static int passed_conf = 0;
    static int passed_class = 0;
    
    for (int i = 0; i < num_detections; i++) {
        total_checked++;
        
        // Access data: detection i, feature j is at output[i * num_features + j]
        int offset = i * num_features;
        
        // Get raw bbox values
        float raw_x = output[offset + 0];
        float raw_y = output[offset + 1];
        float raw_w = output[offset + 2];
        float raw_h = output[offset + 3];
        
        // YOLOv11 outputs coordinates relative to 640x640 input
        // Scale to original image size
        float scale_x = static_cast<float>(original_size.width) / 640.0f;
        float scale_y = static_cast<float>(original_size.height) / 640.0f;
        
        float center_x = raw_x * scale_x;
        float center_y = raw_y * scale_y;
        float width = raw_w * scale_x;
        float height = raw_h * scale_y;
        
        // Get class scores (starting at offset + 4)
        int best_class = 0;
        float best_score = output[offset + 4];
        for (int j = 1; j < num_classes; j++) {
            float score = output[offset + 4 + j];
            if (score > best_score) {
                best_score = score;
                best_class = j;
            }
        }
        
        
        // Confidence is the class score itself in YOLOv11
        float conf = best_score;
        if (conf < config_.model.confidence_threshold) continue;
        passed_conf++;
        
        // Check if class is in filter list
        bool class_allowed = false;
        for (int c : config_.model.classes) {
            if (c == best_class) {
                class_allowed = true;
                break;
            }
        }
        if (!class_allowed) continue;
        passed_class++;
        
        // Convert from center format to corner format
        float x1 = center_x - width / 2.0f;
        float y1 = center_y - height / 2.0f;
        float x2 = center_x + width / 2.0f;
        float y2 = center_y + height / 2.0f;
        
        // Clamp to image bounds
        x1 = std::max(0.0f, std::min(x1, static_cast<float>(original_size.width - 1)));
        y1 = std::max(0.0f, std::min(y1, static_cast<float>(original_size.height - 1)));
        x2 = std::max(1.0f, std::min(x2, static_cast<float>(original_size.width)));
        y2 = std::max(1.0f, std::min(y2, static_cast<float>(original_size.height)));
        
        // Skip invalid boxes (must have positive area)
        if (x2 <= x1 || y2 <= y1 || width <= 0 || height <= 0) {
            continue;
        }
        
        // Skip boxes that are too small (less than 10x10 pixels)
        if (width < 10.0f || height < 10.0f) {
            continue;
        }
        
        std::string class_name = (best_class >= 0 && static_cast<size_t>(best_class) < COCO_CLASS_NAMES.size()) 
            ? COCO_CLASS_NAMES[best_class] : "unknown";
        
        detections.push_back(Detection{
            {x1, y1, x2, y2},
            conf,
            best_class,
            class_name
        });
    }
    
    // Reset debug counters
    static int frame_count = 0;
    frame_count++;
    if (frame_count % 30 == 0) {
        total_checked = passed_conf = passed_class = 0;
    }
    
    // Apply Non-Maximum Suppression (NMS) to remove overlapping detections
    if (detections.size() > 1) {
        std::vector<int> indices;
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        
        for (const auto& det : detections) {
            int x1 = static_cast<int>(det.bbox[0]);
            int y1 = static_cast<int>(det.bbox[1]);
            int x2 = static_cast<int>(det.bbox[2]);
            int y2 = static_cast<int>(det.bbox[3]);
            int w = x2 - x1;
            int h = y2 - y1;
            
            // Ensure valid box dimensions
            if (w > 0 && h > 0) {
                boxes.push_back(cv::Rect(x1, y1, w, h));
                scores.push_back(det.confidence);
            }
        }
        
        if (boxes.size() > 0) {
            cv::dnn::NMSBoxes(boxes, scores, 0.0f,  // Use 0.0 for score threshold (already filtered)
                              config_.model.iou_threshold, indices);
            
            std::vector<Detection> nms_detections;
            for (int idx : indices) {
                if (idx >= 0 && idx < static_cast<int>(detections.size())) {
                    nms_detections.push_back(detections[idx]);
                }
            }
            
            return nms_detections;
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

