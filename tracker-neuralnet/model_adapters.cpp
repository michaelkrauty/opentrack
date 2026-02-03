#include "model_adapters.h"

#include "compat/timer.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/quaternion.hpp>
#include <opencv2/imgproc.hpp>

#ifdef HAVE_CUDA_TOOLKIT
#include <cuda_runtime.h>
#endif

#if defined(HAVE_OPENCV_CUDA) && defined(HAVE_CUDA_TOOLKIT)
#include <opencv2/core/cuda_stream_accessor.hpp>
#endif

#include <QDebug>

namespace neuralnet_tracker_ns
{

float sigmoid(float x)
{
    // Fast path: avoid exp() for extreme values where result is ~0 or ~1
    // sigmoid(-5) ≈ 0.0067, sigmoid(5) ≈ 0.9933
    if (x < -5.f) return 0.f;
    if (x > 5.f) return 1.f;
    return 1.f / (1.f + std::exp(-x));
}

// Defined in ftnoir_tracker_neuralnet.cpp
// Normally we wouldn't need it here. However ... see below.
cv::Quatf image_to_world(cv::Quatf q);

cv::Quatf world_to_image(cv::Quatf q)
{
    // It's its own inverse.
    return image_to_world(q);
}

cv::Rect2f unnormalize(const cv::Rect2f& r, int h, int w)
{
    auto unnorm = [](float x) -> float { return 0.5 * (x + 1); };
    auto tl = r.tl();
    auto br = r.br();
    auto x0 = unnorm(tl.x) * w;
    auto y0 = unnorm(tl.y) * h;
    auto x1 = unnorm(br.x) * w;
    auto y1 = unnorm(br.y) * h;
    return { x0, y0, x1 - x0, y1 - y0 };
}

// Returns width and height of the input tensor, or throws.
// Expects the model to take one tensor as input that must
// have the shape B x C x H x W, where B=C=1.
cv::Size get_input_image_shape(const Ort::Session& session)
{
    if (session.GetInputCount() < 1)
        throw std::invalid_argument("Model must take at least one input tensor");
    const std::vector<std::int64_t> shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4)
        throw std::invalid_argument("Model takes the input tensor in the wrong shape");
    return { static_cast<int>(shape[3]), static_cast<int>(shape[2]) };
}

Ort::Value create_tensor(const Ort::TypeInfo& info, Ort::Allocator& alloc)
{
    const auto shape = info.GetTensorTypeAndShapeInfo().GetShape();
    auto t = Ort::Value::CreateTensor<float>(alloc, shape.data(), shape.size());
    memset(t.GetTensorMutableData<float>(), 0, sizeof(float) * info.GetTensorTypeAndShapeInfo().GetElementCount());
    return t;
}

int find_input_intensity_quantile(const cv::Mat& frame, float percentage)
{
    const int channels[] = { 0 };
    const int hist_size[] = { 256 };
    float range[] = { 0, 256 };
    const float* ranges[] = { range };
    cv::Mat hist;
    cv::calcHist(&frame, 1, channels, cv::Mat(), hist, 1, hist_size, ranges, true, false);
    int gray_level = 0;
    const int num_pixels_quantile = frame.total() * percentage * 0.01f;
    int num_pixels_accum = 0;
    for (int i = 0; i < hist_size[0]; ++i)
    {
        num_pixels_accum += hist.at<float>(i);
        if (num_pixels_accum > num_pixels_quantile)
        {
            gray_level = i;
            break;
        }
    }
    return gray_level;
}

// Automatic brightness adjustment. Scales brightness to lie between -.5 and 0.5, roughly.
void normalize_brightness(const cv::Mat& frame, cv::Mat& out)
{
    const float pct = 90;

    const int brightness = find_input_intensity_quantile(frame, pct);

    const double alpha = brightness < 127 ? (pct / 100.f * 0.5f / std::max(5, brightness)) : 1. / 255;
    const double beta = -0.5;

    frame.convertTo(out, CV_32F, alpha, beta);
}

Localizer::Localizer(Ort::MemoryInfo& allocator_info, Ort::Session&& session, bool use_gpu)
    : session_{ std::move(session) }, scaled_frame_(INPUT_IMG_HEIGHT, INPUT_IMG_WIDTH, CV_8U), input_mat_(INPUT_IMG_HEIGHT, INPUT_IMG_WIDTH, CV_32F)
{
    // Only works when input_mat does not reallocated memory ...which it should not.
    // Non-owning memory reference to input_mat?
    // Note: shape = (bach x channels x h x w)
    const std::int64_t input_shape[4] = { 1, 1, INPUT_IMG_HEIGHT, INPUT_IMG_WIDTH };
    input_val_ = Ort::Value::CreateTensor<float>(allocator_info, input_mat_.ptr<float>(0), input_mat_.total(), input_shape, 4);

    const std::int64_t output_shape[2] = { 1, 5 };
    output_val_ = Ort::Value::CreateTensor<float>(allocator_info, results_.data(), results_.size(), output_shape, 2);

#ifdef HAVE_CUDA_TOOLKIT
    if (use_gpu) {
        try {
            Ort::MemoryInfo cuda_mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
            cuda_allocator_ = new Ort::Allocator(session_, cuda_mem);

            // Allocate pinned (page-locked) host memory for faster H2D/D2H transfers
            size_t input_bytes = input_mat_.total() * sizeof(float);
            size_t output_bytes = results_.size() * sizeof(float);
            cudaError_t err1 = cudaHostAlloc(&pinned_input_, input_bytes, cudaHostAllocDefault);
            cudaError_t err2 = cudaHostAlloc(&pinned_output_, output_bytes, cudaHostAllocDefault);
            if (err1 != cudaSuccess || err2 != cudaSuccess) {
                qDebug() << "tracker/neuralnet: Localizer pinned memory allocation failed, using regular memory";
                if (pinned_input_) { cudaFreeHost(pinned_input_); pinned_input_ = nullptr; }
                if (pinned_output_) { cudaFreeHost(pinned_output_); pinned_output_ = nullptr; }
            }

            // Allocate GPU input buffer
            gpu_input_buffer_ = cuda_allocator_->Alloc(input_bytes);
            gpu_input_ = Ort::Value::CreateTensor<float>(
                cuda_mem, static_cast<float*>(gpu_input_buffer_),
                input_mat_.total(), input_shape, 4);

            // Allocate GPU output buffer
            gpu_output_buffer_ = cuda_allocator_->Alloc(output_bytes);
            gpu_output_ = Ort::Value::CreateTensor<float>(
                cuda_mem, static_cast<float*>(gpu_output_buffer_),
                results_.size(), output_shape, 2);

            // Create IO binding
            io_binding_ = std::make_unique<Ort::IoBinding>(session_);
            io_binding_->BindInput("x", gpu_input_);
            io_binding_->BindOutput("logit_box", gpu_output_);

            use_io_binding_ = true;
            qDebug() << "tracker/neuralnet: Localizer IO Binding enabled"
                     << (pinned_input_ ? "(pinned memory)" : "(regular memory)");

#ifdef HAVE_OPENCV_CUDA
            // Initialize GPU preprocessing (requires IO binding to be active)
            try {
                gpu_scaled_.create(INPUT_IMG_HEIGHT, INPUT_IMG_WIDTH, CV_8UC1);
                gpu_float_.create(INPUT_IMG_HEIGHT, INPUT_IMG_WIDTH, CV_32FC1);
                use_gpu_preprocessing_ = true;
                qDebug() << "tracker/neuralnet: Localizer GPU preprocessing enabled";
            } catch (const cv::Exception& e) {
                qDebug() << "tracker/neuralnet: Localizer GPU preprocessing failed:" << e.what();
                use_gpu_preprocessing_ = false;
            }
#endif
        } catch (const Ort::Exception& e) {
            qDebug() << "tracker/neuralnet: Localizer IO Binding failed:" << e.what();
            use_io_binding_ = false;
        }
    }
#else
    (void)use_gpu;
#endif
}

Localizer::~Localizer()
{
#ifdef HAVE_CUDA_TOOLKIT
    if (pinned_input_)
        cudaFreeHost(pinned_input_);
    if (pinned_output_)
        cudaFreeHost(pinned_output_);
    if (cuda_allocator_) {
        if (gpu_input_buffer_)
            cuda_allocator_->Free(gpu_input_buffer_);
        if (gpu_output_buffer_)
            cuda_allocator_->Free(gpu_output_buffer_);
        delete cuda_allocator_;
    }
#endif
}

std::pair<float, cv::Rect2f> Localizer::run(const cv::Mat& frame)
{
    Timer t;
    t.start();

#if defined(HAVE_OPENCV_CUDA) && defined(HAVE_CUDA_TOOLKIT)
    if (use_gpu_preprocessing_ && use_io_binding_ && io_binding_) {
        // === GPU PREPROCESSING PATH ===
        // Upload frame to GPU
        gpu_frame_.upload(frame, cuda_stream_);

        // Resize on GPU (much faster than CPU for large images)
        // Note: cv::cuda::resize doesn't support INTER_AREA, use INTER_LINEAR
        cv::cuda::resize(gpu_frame_, gpu_scaled_,
                         {INPUT_IMG_WIDTH, INPUT_IMG_HEIGHT},
                         0, 0, cv::INTER_LINEAR, cuda_stream_);

        // Convert to float and normalize: out = in * (1/255) - 0.5
        gpu_scaled_.convertTo(gpu_float_, CV_32FC1, 1.0/255.0, -0.5, cuda_stream_);

        // Get the underlying CUDA stream for async operations
        cudaStream_t stream = cv::cuda::StreamAccessor::getStream(cuda_stream_);

        // Async D2D copy to ONNX Runtime GPU input buffer (queued on same stream)
        // No explicit sync needed - copy executes after preceding OpenCV ops
        if (gpu_float_.isContinuous()) {
            cudaMemcpyAsync(gpu_input_buffer_, gpu_float_.data,
                            input_mat_.total() * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        } else {
            // GpuMat has padding - use 2D async copy to handle stride
            cudaMemcpy2DAsync(gpu_input_buffer_, gpu_float_.cols * sizeof(float),
                              gpu_float_.data, gpu_float_.step,
                              gpu_float_.cols * sizeof(float), gpu_float_.rows,
                              cudaMemcpyDeviceToDevice, stream);
        }

        // Sync stream before ORT inference (ORT uses its own internal stream)
        cudaStreamSynchronize(stream);

        // Run inference with IO binding
        session_.Run(Ort::RunOptions{nullptr}, *io_binding_);

        // Async D2H copy output (ORT syncs internally before returning)
        size_t output_bytes = results_.size() * sizeof(float);
        if (pinned_output_) {
            cudaMemcpyAsync(pinned_output_, gpu_output_buffer_, output_bytes,
                            cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            memcpy(results_.data(), pinned_output_, output_bytes);
        } else {
            cudaMemcpy(results_.data(), gpu_output_buffer_, output_bytes, cudaMemcpyDeviceToHost);
        }
    } else
#endif
    {
        // === CPU PREPROCESSING PATH ===
        auto p = input_mat_.ptr(0);
        cv::resize(frame, scaled_frame_, {INPUT_IMG_WIDTH, INPUT_IMG_HEIGHT}, 0, 0, cv::INTER_AREA);
        scaled_frame_.convertTo(input_mat_, CV_32F, 1./255., -0.5);
        assert(input_mat_.ptr(0) == p);
        assert(!input_mat_.empty() && input_mat_.isContinuous());

#ifdef HAVE_CUDA_TOOLKIT
        if (use_io_binding_ && io_binding_) {
            // CPU preprocessing + GPU inference via IO binding
            size_t input_bytes = input_mat_.total() * sizeof(float);
            size_t output_bytes = results_.size() * sizeof(float);

            if (pinned_input_) {
                memcpy(pinned_input_, input_mat_.ptr<float>(0), input_bytes);
                cudaMemcpy(gpu_input_buffer_, pinned_input_, input_bytes, cudaMemcpyHostToDevice);
            } else {
                cudaMemcpy(gpu_input_buffer_, input_mat_.ptr<float>(0), input_bytes, cudaMemcpyHostToDevice);
            }

            session_.Run(Ort::RunOptions{nullptr}, *io_binding_);

            if (pinned_output_) {
                cudaMemcpy(pinned_output_, gpu_output_buffer_, output_bytes, cudaMemcpyDeviceToHost);
                memcpy(results_.data(), pinned_output_, output_bytes);
            } else {
                cudaMemcpy(results_.data(), gpu_output_buffer_, output_bytes, cudaMemcpyDeviceToHost);
            }
        } else
#endif
        {
            // Pure CPU path
            const char* input_names[] = {"x"};
            const char* output_names[] = {"logit_box"};
            session_.Run(Ort::RunOptions{nullptr}, input_names, &input_val_, 1,
                         output_names, &output_val_, 1);
        }
    }

    last_inference_time_ = t.elapsed_ms();

    const cv::Rect2f roi = unnormalize(
        cv::Rect2f{
            results_[1], results_[2],
            results_[3] - results_[1], // Width
            results_[4] - results_[2]  // Height
        },
        frame.rows, frame.cols);
    const float score = sigmoid(results_[0]);

    return { score, roi };
}

double Localizer::last_inference_time_millis() const
{
    return last_inference_time_;
}

std::string PoseEstimator::get_network_input_name(size_t i) const
{
#if ORT_API_VERSION >= 12
    return std::string(&*session_.GetInputNameAllocated(i, allocator_));
#else
    return std::string(session_.GetInputName(i, allocator_));
#endif
}

std::string PoseEstimator::get_network_output_name(size_t i) const
{
#if ORT_API_VERSION >= 12
    return std::string(&*session_.GetOutputNameAllocated(i, allocator_));
#else
    return std::string(session_.GetOutputName(i, allocator_));
#endif
}

PoseEstimator::PoseEstimator(Ort::MemoryInfo& allocator_info, Ort::Session&& session, bool use_gpu)
    : model_version_{ session.GetModelMetadata().GetVersion() }, session_{ std::move(session) }, allocator_{ session_, allocator_info }
{
    using namespace std::literals::string_literals;

    if (session_.GetOutputCount() < 2)
        throw std::runtime_error("Invalid Model: must have at least two outputs");

    // WARNING: Messy model compatibility issues!
    // When reading the initial model release, it did not have the version field set.
    // Reading it here will result in some unspecified value. It's probably UB due to
    // reading uninitialized memory. But there is little choice.
    // Now, detection of this old version is messy ... we have to guess based on the
    // number we get. Getting an uninitialized value matching a valid version is unlikely.
    // But the real problem is that this line must be updated whenever we want to bump the
    // version number!!
    if (model_version_ <= 0 || model_version_ > 4)
        model_version_ = 1;

    const cv::Size input_image_shape = get_input_image_shape(session_);
    const std::int64_t input_shape[4] = { 1, 1, input_image_shape.height, input_image_shape.width };

    scaled_frame_ = cv::Mat(input_image_shape, CV_8U, cv::Scalar(0));
    input_mat_ = cv::Mat(input_image_shape, CV_32F, cv::Scalar(0.f));

    {
        input_val_.push_back(Ort::Value::CreateTensor<float>(allocator_info, input_mat_.ptr<float>(0), input_mat_.total(), input_shape, 4));
    }

    struct TensorSpec
    {
        std::vector<int64_t> shape;
        float* buffer = nullptr;
        size_t element_count = 0;
        bool available = false;
    };

    std::unordered_map<std::string, TensorSpec> understood_outputs = {
        { "pos_size", TensorSpec{ { 1, 3 }, &output_coord_[0], output_coord_.rows } },
        { "quat", TensorSpec{ { 1, 4 }, &output_quat_[0], output_quat_.rows } },
        { "box", TensorSpec{ { 1, 4 }, &output_box_[0], output_box_.rows } },
        { "rotaxis_scales_tril", TensorSpec{ { 1, 3, 3 }, output_rotaxis_scales_tril_.val, 9 } },
        { "rotaxis_std", TensorSpec{ { 1, 3, 3 }, output_rotaxis_scales_tril_.val, 9 } }, // TODO: Delete when old models aren't used any more
        { "pos_size_std", TensorSpec{ { 1, 3 }, output_coord_scales_std_.val, output_coord_scales_std_.rows } },
        { "pos_size_scales", TensorSpec{ { 1, 3 }, output_coord_scales_std_.val, output_coord_scales_std_.rows } },
        { "pos_size_scales_tril", TensorSpec{ { 1, 3, 3 }, output_coord_scales_tril_.val, 9 } }
    };

    qDebug() << "Pose model inputs (" << session_.GetInputCount() << ")";
    qDebug() << "Pose model outputs (" << session_.GetOutputCount() << "):";
    output_names_.resize(session_.GetOutputCount());
    output_c_names_.resize(session_.GetOutputCount());
    for (size_t i = 0; i < session_.GetOutputCount(); ++i)
    {
        const std::string name = get_network_output_name(i);
        const auto& output_info = session_.GetOutputTypeInfo(i);
        const auto& onnx_tensor_spec = output_info.GetTensorTypeAndShapeInfo();
        auto my_tensor_spec_it = understood_outputs.find(name);

        qDebug() << "\t" << name.c_str() << " (" << onnx_tensor_spec.GetShape() << ") dtype: " << onnx_tensor_spec.GetElementType() << " "
                 << (my_tensor_spec_it != understood_outputs.end() ? "ok" : "unknown");

        if (my_tensor_spec_it != understood_outputs.end())
        {
            TensorSpec& t = my_tensor_spec_it->second;
            if (onnx_tensor_spec.GetShape() != t.shape || onnx_tensor_spec.GetElementType() != Ort::TypeToTensorType<float>::type)
                throw std::runtime_error("Invalid output tensor spec for "s + name);
            output_val_.push_back(Ort::Value::CreateTensor<float>(allocator_info, t.buffer, t.element_count, t.shape.data(), t.shape.size()));
            t.available = true;
        }
        else
        {
            // Create tensor regardless and ignore output
            output_val_.push_back(create_tensor(output_info, allocator_));
        }
        output_names_[i] = name;
        output_c_names_[i] = output_names_[i].c_str();
    }

    has_uncertainty_ = understood_outputs.at("rotaxis_scales_tril").available || understood_outputs.at("rotaxis_std").available;
    has_uncertainty_ &= understood_outputs.at("pos_size_std").available || understood_outputs.at("pos_size_scales").available
                        || understood_outputs.at("pos_size_scales_tril").available;
    pos_scale_uncertainty_is_matrix_ = understood_outputs.at("pos_size_scales_tril").available;

    input_names_.resize(session_.GetInputCount());
    input_c_names_.resize(session_.GetInputCount());
    for (size_t i = 0; i < session_.GetInputCount(); ++i)
    {
        input_names_[i] = get_network_input_name(i);
        input_c_names_[i] = input_names_[i].c_str();
    }

    assert(input_names_.size() == input_val_.size());
    assert(output_names_.size() == output_val_.size());

#ifdef HAVE_CUDA_TOOLKIT
    if (use_gpu) {
        try {
            Ort::MemoryInfo cuda_mem("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
            cuda_allocator_ = new Ort::Allocator(session_, cuda_mem);

            // Allocate pinned (page-locked) host memory for faster H2D transfers
            size_t input_bytes = input_mat_.total() * sizeof(float);
            cudaError_t err = cudaHostAlloc(&pinned_input_, input_bytes, cudaHostAllocDefault);
            if (err != cudaSuccess) {
                qDebug() << "tracker/neuralnet: PoseEstimator pinned memory allocation failed";
                pinned_input_ = nullptr;
            }

            // Allocate GPU input buffer
            gpu_input_buffer_ = cuda_allocator_->Alloc(input_bytes);
            gpu_input_ = Ort::Value::CreateTensor<float>(
                cuda_mem, static_cast<float*>(gpu_input_buffer_),
                input_mat_.total(), input_shape, 4);

            // Create IO binding - bind input only, let outputs be allocated by ORT
            io_binding_ = std::make_unique<Ort::IoBinding>(session_);
            io_binding_->BindInput(input_c_names_[0], gpu_input_);
            // Bind outputs to CUDA memory (ORT allocates them)
            for (const auto& name : output_c_names_)
                io_binding_->BindOutput(name, cuda_mem);

            use_io_binding_ = true;
            qDebug() << "tracker/neuralnet: PoseEstimator IO Binding enabled"
                     << (pinned_input_ ? "(pinned memory)" : "(regular memory)");

#ifdef HAVE_OPENCV_CUDA
            // Initialize GPU preprocessing (requires IO binding to be active)
            try {
                const cv::Size input_size = get_input_image_shape(session_);
                gpu_scaled_.create(input_size, CV_8UC1);
                gpu_float_.create(input_size, CV_32FC1);
                use_gpu_preprocessing_ = true;
                qDebug() << "tracker/neuralnet: PoseEstimator GPU preprocessing enabled";
            } catch (const cv::Exception& e) {
                qDebug() << "tracker/neuralnet: PoseEstimator GPU preprocessing failed:" << e.what();
                use_gpu_preprocessing_ = false;
            }
#endif
        } catch (const Ort::Exception& e) {
            qDebug() << "tracker/neuralnet: PoseEstimator IO Binding failed:" << e.what();
            use_io_binding_ = false;
        }
    }
#else
    (void)use_gpu;
#endif
}

PoseEstimator::~PoseEstimator()
{
#ifdef HAVE_CUDA_TOOLKIT
    if (pinned_input_)
        cudaFreeHost(pinned_input_);
    if (cuda_allocator_) {
        if (gpu_input_buffer_)
            cuda_allocator_->Free(gpu_input_buffer_);
        delete cuda_allocator_;
    }
#endif
}

std::optional<PoseEstimator::Face> PoseEstimator::run(const cv::Mat& frame, const cv::Rect& box, [[maybe_unused]] bool need_debug_output)
{
    const int patch_size = std::max(box.width, box.height) * 1.05;
    const cv::Point2f patch_center = { std::clamp<float>(box.x + 0.5f * box.width, 0.f, frame.cols),
                                       std::clamp<float>(box.y + 0.5f * box.height, 0.f, frame.rows) };

    Timer t;
    t.start();

    bool gpu_preprocessing_used = false;

#if defined(HAVE_OPENCV_CUDA) && defined(HAVE_CUDA_TOOLKIT)
    if (use_gpu_preprocessing_ && use_io_binding_ && io_binding_) {
        // === GPU PREPROCESSING PATH ===
        // Extract ROI on CPU first - much smaller upload than full frame
        // (e.g., ~200x200 patch vs 1920x1200 full frame = ~50x less data)
        cv::getRectSubPix(frame, {patch_size, patch_size}, patch_center, cropped_buffer_);

        // Validate extraction succeeded
        if (cropped_buffer_.rows == patch_size && cropped_buffer_.cols == patch_size) {
            try {
                // Upload only the small ROI patch to GPU
                gpu_frame_.upload(cropped_buffer_, cuda_stream_);

                // Resize to model input size on GPU
                // Note: cv::cuda::resize doesn't support INTER_AREA, use INTER_LINEAR
                cv::cuda::resize(gpu_frame_, gpu_scaled_, scaled_frame_.size(), 0, 0, cv::INTER_LINEAR, cuda_stream_);

                // Convert to float and normalize: out = in * (1/255) - 0.5
                // Note: Using simplified normalization instead of histogram-based
                // This is faster and works well in most lighting conditions
                gpu_scaled_.convertTo(gpu_float_, CV_32FC1, 1.0/255.0, -0.5, cuda_stream_);

                // Get the underlying CUDA stream for async operations
                cudaStream_t stream = cv::cuda::StreamAccessor::getStream(cuda_stream_);

                // Async D2D copy to ONNX Runtime GPU input buffer (queued on same stream)
                // No explicit sync needed - copy executes after preceding OpenCV ops
                if (gpu_float_.isContinuous()) {
                    cudaMemcpyAsync(gpu_input_buffer_, gpu_float_.data,
                                    input_mat_.total() * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream);
                } else {
                    // GpuMat has padding - use 2D async copy to handle stride
                    cudaMemcpy2DAsync(gpu_input_buffer_, gpu_float_.cols * sizeof(float),
                                      gpu_float_.data, gpu_float_.step,
                                      gpu_float_.cols * sizeof(float), gpu_float_.rows,
                                      cudaMemcpyDeviceToDevice, stream);
                }

                // Download to CPU only if preview/debug display is needed
                // Queue async on same stream, will complete after D2D copy
                if (need_debug_output) {
                    gpu_float_.download(input_mat_, cuda_stream_);
                }

                // Sync stream before ORT inference (ORT uses its own internal stream)
                cudaStreamSynchronize(stream);

                gpu_preprocessing_used = true;
            } catch (const cv::Exception& e) {
                // Fall through to CPU path
                qDebug() << "tracker/neuralnet: GPU preprocessing failed, using CPU:" << e.what();
            }
        }
    }
#endif

    if (!gpu_preprocessing_used) {
        // === CPU PREPROCESSING PATH ===
        cv::getRectSubPix(frame, {patch_size, patch_size}, patch_center, cropped_buffer_);

        // Will get failure if patch_center is outside image boundaries
        if (cropped_buffer_.rows != patch_size || cropped_buffer_.cols != patch_size)
            return {};

        [[maybe_unused]] auto* p = input_mat_.ptr(0);
        cv::resize(cropped_buffer_, scaled_frame_, scaled_frame_.size(), 0, 0, cv::INTER_AREA);
        // Use simple linear normalization to match GPU path (1/255, -0.5)
        // This is faster than histogram-based normalize_brightness() and
        // provides consistent behavior between CPU and GPU preprocessing
        scaled_frame_.convertTo(input_mat_, CV_32F, 1.0/255.0, -0.5);
        assert(input_mat_.ptr(0) == p);
        assert(!input_mat_.empty() && input_mat_.isContinuous());

#ifdef HAVE_CUDA_TOOLKIT
        if (use_io_binding_ && io_binding_) {
            // CPU preprocessing + GPU inference via IO binding
            size_t input_bytes = input_mat_.total() * sizeof(float);
            if (pinned_input_) {
                memcpy(pinned_input_, input_mat_.ptr<float>(0), input_bytes);
                cudaMemcpy(gpu_input_buffer_, pinned_input_, input_bytes, cudaMemcpyHostToDevice);
            } else {
                cudaMemcpy(gpu_input_buffer_, input_mat_.ptr<float>(0), input_bytes, cudaMemcpyHostToDevice);
            }
        }
#endif
    }

    try
    {
#ifdef HAVE_CUDA_TOOLKIT
        if (use_io_binding_ && io_binding_) {
            // Run with binding
            session_.Run(Ort::RunOptions{nullptr}, *io_binding_);

            // Async D2H copy outputs - queue all copies, sync once at end
            // ORT syncs internally before returning, so outputs are ready in GPU memory
            auto outputs = io_binding_->GetOutputValues();
            for (size_t i = 0; i < output_names_.size() && i < outputs.size(); ++i) {
                const auto& name = output_names_[i];
                const float* gpu_data = outputs[i].GetTensorData<float>();
                auto shape = outputs[i].GetTensorTypeAndShapeInfo().GetShape();
                size_t count = 1;
                for (auto s : shape) count *= s;

                // Use default stream (0) for D2H - async copies batched together
                if (name == "pos_size") {
                    cudaMemcpyAsync(&output_coord_[0], gpu_data, count * sizeof(float), cudaMemcpyDeviceToHost, 0);
                } else if (name == "quat") {
                    cudaMemcpyAsync(&output_quat_[0], gpu_data, count * sizeof(float), cudaMemcpyDeviceToHost, 0);
                } else if (name == "box") {
                    cudaMemcpyAsync(&output_box_[0], gpu_data, count * sizeof(float), cudaMemcpyDeviceToHost, 0);
                } else if (name == "rotaxis_scales_tril" || name == "rotaxis_std") {
                    cudaMemcpyAsync(output_rotaxis_scales_tril_.val, gpu_data, count * sizeof(float), cudaMemcpyDeviceToHost, 0);
                } else if (name == "pos_size_std" || name == "pos_size_scales") {
                    cudaMemcpyAsync(output_coord_scales_std_.val, gpu_data, count * sizeof(float), cudaMemcpyDeviceToHost, 0);
                } else if (name == "pos_size_scales_tril") {
                    cudaMemcpyAsync(output_coord_scales_tril_.val, gpu_data, count * sizeof(float), cudaMemcpyDeviceToHost, 0);
                }
            }
            // Single sync after all D2H copies are queued
            cudaStreamSynchronize(0);
        } else
#endif
        {
            session_.Run(Ort::RunOptions{nullptr}, input_c_names_.data(), input_val_.data(), input_val_.size(),
                         output_c_names_.data(), output_val_.data(), output_val_.size());
        }
    }
    catch (const Ort::Exception& e)
    {
        qDebug() << "Failed to run the model: " << e.what();
        return {};
    }

    last_inference_time_ = t.elapsed_ms();

    // Perform coordinate transformation.
    // From patch-local normalized in [-1,1] to
    // frame unnormalized pixel.

    cv::Matx33f center_size_cov_tril = {};
    if (has_uncertainty_)
    {
        if (pos_scale_uncertainty_is_matrix_)
        {
            center_size_cov_tril = output_coord_scales_tril_;
        }
        else
        {
            center_size_cov_tril(0, 0) = output_coord_scales_std_[0];
            center_size_cov_tril(1, 1) = output_coord_scales_std_[1];
            center_size_cov_tril(2, 2) = output_coord_scales_std_[2];
        }
        center_size_cov_tril *= patch_size * 0.5f;
    }

    const cv::Point2f center = patch_center + (0.5f * patch_size) * cv::Point2f{ output_coord_[0], output_coord_[1] };
    const float size = patch_size * 0.5f * output_coord_[2];

    // Following Eigen which uses quat components in the order w, x, y, z.
    // As does OpenCV
    cv::Quatf rotation = { output_quat_[3], output_quat_[0], output_quat_[1], output_quat_[2] };

    // Should be lower triangular. If not maybe something is wrong with memory layout ... or the model.
    assert(output_rotaxis_scales_tril_(0, 1) == 0);
    assert(output_rotaxis_scales_tril_(0, 2) == 0);
    assert(output_rotaxis_scales_tril_(1, 2) == 0);
    assert(center_size_cov_tril(0, 1) == 0);
    assert(center_size_cov_tril(0, 2) == 0);
    assert(center_size_cov_tril(1, 2) == 0);

    cv::Matx33f rotaxis_scales_tril = output_rotaxis_scales_tril_;

    if (model_version_ < 2)
    {
        // Due to a change in coordinate conventions
        rotation = world_to_image(rotation);
    }

    const cv::Rect2f outbox = { patch_center.x + (0.5f * patch_size) * output_box_[0], patch_center.y + (0.5f * patch_size) * output_box_[1],
                                0.5f * patch_size * (output_box_[2] - output_box_[0]), 0.5f * patch_size * (output_box_[3] - output_box_[1]) };

    return std::optional<Face>({ rotation, rotaxis_scales_tril, outbox, center, size, center_size_cov_tril });
}

cv::Mat PoseEstimator::last_network_input() const
{
    assert(!input_mat_.empty());

    // Reuse cached buffer if size matches to avoid per-frame allocation
    if (cached_network_input_.size() != input_mat_.size() ||
        cached_network_input_.type() != CV_8UC3)
    {
        cached_network_input_.create(input_mat_.size(), CV_8UC3);
    }

    cv::Mat temp;
    input_mat_.convertTo(temp, CV_8U, 255., 127.);
    cv::cvtColor(temp, cached_network_input_, cv::COLOR_GRAY2RGB);
    return cached_network_input_;
}

double PoseEstimator::last_inference_time_millis() const
{
    return last_inference_time_;
}

} // namespace neuralnet_tracker_ns
