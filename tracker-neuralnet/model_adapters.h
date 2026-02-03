#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "opencv_contrib.h"
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#ifdef HAVE_OPENCV_CUDA
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#endif

namespace neuralnet_tracker_ns
{

// Inline sigmoid function - avoids function call overhead (~180 calls/sec)
// Fast path for extreme values avoids exp() computation
inline float sigmoid(float x)
{
    if (x < -5.f) [[unlikely]] return 0.f;
    if (x > 5.f) [[unlikely]] return 1.f;
    return 1.f / (1.f + std::exp(-x));
}

class Localizer
{
public:
    Localizer(Ort::MemoryInfo& allocator_info, Ort::Session&& session,
              bool use_gpu = false);
    ~Localizer();

    // Returns bounding wrt image coordinate of the input image
    // The preceeding float is the score for being a face normalized to [0,1].
    std::pair<float, cv::Rect2f> run(const cv::Mat& frame);

    double last_inference_time_millis() const;
    bool is_using_io_binding() const { return use_io_binding_; }
    bool is_using_gpu_preprocessing() const {
#ifdef HAVE_OPENCV_CUDA
        return use_gpu_preprocessing_;
#else
        return false;
#endif
    }

    // Model input dimensions (public for warmup)
    static constexpr int INPUT_IMG_WIDTH = 288;
    static constexpr int INPUT_IMG_HEIGHT = 224;

private:
    Ort::Session session_{ nullptr };
    // Inputs / outputs
    cv::Mat scaled_frame_{}, input_mat_{};
    Ort::Value input_val_{ nullptr }, output_val_{ nullptr };
    std::array<float, 5> results_;
    double last_inference_time_ = 0;

    // IO Binding support (GPU path)
    bool use_io_binding_ = false;
    std::unique_ptr<Ort::IoBinding> io_binding_;
    Ort::Allocator* cuda_allocator_ = nullptr;
    void* gpu_input_buffer_ = nullptr;
    void* gpu_output_buffer_ = nullptr;
    Ort::Value gpu_input_{nullptr};
    Ort::Value gpu_output_{nullptr};
    // Pinned memory for faster H2D/D2H transfers
    float* pinned_input_ = nullptr;
    float* pinned_output_ = nullptr;

#ifdef HAVE_OPENCV_CUDA
    // GPU preprocessing buffers
    bool use_gpu_preprocessing_ = false;
    cv::cuda::GpuMat gpu_frame_;      // Uploaded input frame (u8)
    cv::cuda::GpuMat gpu_scaled_;     // Resized frame (u8, 288×224)
    cv::cuda::GpuMat gpu_float_;      // Normalized float (f32, 288×224)
    cv::cuda::Stream cuda_stream_;    // Async operations stream
#endif
};

class PoseEstimator
{
public:
    struct Face
    {
        cv::Quatf rotation;
        cv::Matx33f rotaxis_cov_tril; // Lower triangular factor of Cholesky decomposition
        cv::Rect2f box;
        cv::Point2f center;
        float size;
        cv::Matx33f center_size_cov_tril; // Lower triangular factor of Cholesky decomposition
    };

    PoseEstimator(Ort::MemoryInfo& allocator_info, Ort::Session&& session,
                  bool use_gpu = false);
    ~PoseEstimator();
    /** Inference
     *
     * Coordinates are defined wrt. the image space of the input `frame`.
     * X goes right, Z (depth) into the image, Y points down (like pixel coordinates values increase from top to bottom)
     *
     * @param need_debug_output If true, populates input_mat_ for last_network_input() preview.
     *                          Set to false to skip GPU→CPU download when preview not needed.
     */
    std::optional<Face> run(const cv::Mat& frame, const cv::Rect& box, bool need_debug_output = false);
    // Returns an image compatible with the 'frame' image for displaying.
    cv::Mat last_network_input() const;
    double last_inference_time_millis() const;
    bool has_uncertainty() const { return has_uncertainty_; }
    bool is_using_io_binding() const { return use_io_binding_; }
    bool is_using_gpu_preprocessing() const {
#ifdef HAVE_OPENCV_CUDA
        return use_gpu_preprocessing_;
#else
        return false;
#endif
    }

private:
    std::string get_network_input_name(size_t i) const;
    std::string get_network_output_name(size_t i) const;
    int64_t model_version_ = 0;        // Queried meta data from the ONNX file
    Ort::Session session_{ nullptr };  // ONNX's runtime context for running the model
    mutable Ort::Allocator allocator_; // Memory allocator for tensors
    // Inputs
    cv::Mat cropped_buffer_{};               // Pre-allocated buffer for ROI extraction
    cv::Mat scaled_frame_{}, input_mat_{};   // Input. One is the original crop, the other is rescaled (?)
    std::vector<Ort::Value> input_val_;      // Tensors to put into the model
    std::vector<std::string> input_names_;   // Refers to the names in the onnx model.
    std::vector<const char*> input_c_names_; // Refers to the C names in the onnx model.
    // Outputs
    cv::Vec<float, 3> output_coord_{}; // 2d Coordinate and head size output.
    cv::Vec<float, 4> output_quat_{};  //  Quaternion output
    cv::Vec<float, 4> output_box_{};   // Bounding box output
    cv::Matx33f output_rotaxis_scales_tril_{}; // Lower triangular matrix of LLT factorization of covariance of rotation vector as offset from output quaternion
    cv::Matx33f output_coord_scales_tril_{};  // Lower triangular factor
    cv::Vec3f output_coord_scales_std_{};     // Depending on the model, alternatively a 3d vector with standard deviations.
    std::vector<Ort::Value> output_val_;      // Tensors to put the model outputs in.
    std::vector<std::string> output_names_;   // Refers to the names in the onnx model.
    std::vector<const char*> output_c_names_; // Refers to the C names in the onnx model.
    // More bookkeeping
    double last_inference_time_ = 0;
    bool has_uncertainty_ = false;
    bool pos_scale_uncertainty_is_matrix_ = false;

    // Cached preview buffer (avoids per-frame allocation when debug preview enabled)
    mutable cv::Mat cached_network_input_;

    // IO Binding support (GPU path)
    bool use_io_binding_ = false;
    std::unique_ptr<Ort::IoBinding> io_binding_;
    Ort::Allocator* cuda_allocator_ = nullptr;
    void* gpu_input_buffer_ = nullptr;
    Ort::Value gpu_input_{nullptr};
    // Pinned memory for faster H2D transfers
    float* pinned_input_ = nullptr;

#ifdef HAVE_OPENCV_CUDA
    // GPU preprocessing buffers
    bool use_gpu_preprocessing_ = false;
    cv::cuda::GpuMat gpu_frame_;      // Uploaded input frame (u8)
    cv::cuda::GpuMat gpu_scaled_;     // Resized frame (u8, model size)
    cv::cuda::GpuMat gpu_float_;      // Normalized float (f32, model size)
    cv::cuda::Stream cuda_stream_;    // Async operations stream
#endif
};

// Finds the intensity where x percent of pixels have less intensity than that.
int find_input_intensity_quantile(const cv::Mat& frame, float percentage);

// Adjust brightness levels to full range and scales the value range to [-0.5, 0.5]
void normalize_brightness(const cv::Mat& frame, cv::Mat& out);

} // namespace neuralnet_tracker_ns
