/* Copyright (c) 2021 Michael Welter <michael@welter-4d.de>
 *
 * Permission to use, copy, modify, and/or distribute this software for any
 * purpose with or without fee is hereby granted, provided that the above
 * copyright notice and this permission notice appear in all copies.
 */

#pragma once

#include "deadzone_filter.h"
#include "model_adapters.h"
#include "preview.h"
#include "ui_neuralnet-trackercontrols.h"

#include "api/plugin-api.hpp"
#include "compat/timer.hpp"
#include "cv/affine.hpp"
#include "cv/translation-calibrator.hpp"
#include "cv/video-widget.hpp"
#include "options/options.hpp"
#include "video/camera.hpp"

#include <QDialog>
#include <QHBoxLayout>
#include <QMutex>
#include <QObject>
#include <QThread>
#include <QTimer>

#include <array>
#include <cinttypes>
#include <memory>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace neuralnet_tracker_ns
{

using namespace options;

enum fps_choices
{
    fps_default = 0,
    fps_30 = 1,
    fps_60 = 2,
    fps_75 = 3,
    fps_125 = 4,
    fps_200 = 5,
    fps_50 = 6,
    fps_100 = 7,
    fps_120 = 8,
    fps_300 = 9,
    fps_250 = 10,
    fps_90 = 11,
    fps_MAX,
};

struct resolution_tuple
{
    int width;
    int height;
};

static const std::array<resolution_tuple, 10> resolution_choices = { {
    { 320, 240 },
    { 640, 480 },
    { 800, 600 },
    { 1024, 768 },
    { 1280, 720 },
    { 1920, 1080 },
    { 1920, 1200 },
    { 2560, 1440 },
    { 3840, 2160 },
    { 0, 0 },
} };

struct Settings : opts
{
    value<int> offset_fwd{ b, "offset-fwd", 200 }, // Millimeters
        offset_up{ b, "offset-up", 0 }, offset_right{ b, "offset-right", 0 };
    value<QString> camera_name{ b, "camera-name", "" };
    value<int> fov{ b, "field-of-view", 56 };
    value<fps_choices> force_fps{ b, "force-fps", fps_default };
    value<bool> show_network_input{ b, "show-network-input", false };
    value<double> roi_filter_alpha{ b, "roi-filter-alpha", 1. };
    value<double> roi_zoom{ b, "roi-zoom", 1. };
    value<bool> use_mjpeg{ b, "use-mjpeg", false };
    value<int> num_threads{ b, "num-threads", 1 };
    value<int> resolution{ b, "force-resolution", 0 };
    value<double> deadzone_size{ b, "deadzone-size", 1. };
    value<double> deadzone_hardness{ b, "deadzone-hardness", 1.5 };
    value<QString> posenet_file{ b, "posenet-file", "head-pose-0.4-big-int8.onnx" };
    value<bool> internal_filter_enabled{ b, "internal-filter-enabled", true };
    value<bool> kalman_enabled{ b, "kalman-enabled", true };
    value<double> max_velocity{ b, "max-velocity", 3000. };  // mm/s (3 m/s)
    value<bool> use_gpu{ b, "use-gpu", true };  // Use GPU acceleration (CUDA or TensorRT)
    value<bool> use_tensorrt{ b, "use-tensorrt", true };  // Prefer TensorRT over CUDA when available
    Settings();
};

struct CamIntrinsics
{
    float focal_length_w;
    float focal_length_h;
    float fov_w;
    float fov_h;
    // Precomputed reciprocals for faster image_to_world() - multiplication vs division
    float inv_focal_length_w;
    float inv_focal_length_h;
};

// Rejection reason enum - avoids QString formatting in hot path
enum class RejectionReason { None, VelocityLimit, StatisticalOutlier };

struct DebugStats
{
    float localizer_conf = 0.f;
    cv::Size localizer_size = {0, 0};
    cv::Size tracking_roi_size = {0, 0};
    float last_iou = 0.f;
    QString state = "Offline";
    float kalman_velocity = 0.f;     // Current velocity estimate (mm/s)
    float kalman_innovation = 0.f;   // Last measurement residual (mm)
    QString backend = "CPU";         // Execution backend: "TensorRT", "CUDA", or "CPU"
    float frame_age_ms = 0.f;        // Time since frame dequeued
    float total_latency_ms = 0.f;    // Dequeue to pose output
    // Rejection tracking - format string in UI thread, not tracking thread
    RejectionReason last_rejection = RejectionReason::None;
    float rejection_value = 0.f;     // Velocity (mm/s) or sigma value
};

struct KalmanState
{
    cv::Vec3f pos = {0, 0, 0};       // Position (mm)
    cv::Vec3f vel = {0, 0, 0};       // Velocity (mm/s)
    cv::Matx33f pos_cov = cv::Matx33f::eye() * 10000.f;  // Position covariance
    cv::Matx33f vel_cov = cv::Matx33f::eye() * 1000.f;   // Velocity covariance
    bool initialized = false;
    // Pre-allocated temporaries for full Kalman update path (avoid per-frame allocation)
    cv::Matx33f tmp_S{};       // Innovation covariance
    cv::Matx33f tmp_S_inv{};   // Inverse of S
    cv::Matx33f tmp_K{};       // Kalman gain
};

class NeuralNetTracker : protected virtual QThread, public ITracker
{
    // Q_OBJECT
public:
    NeuralNetTracker();
    ~NeuralNetTracker() override;
    module_status start_tracker(QFrame* frame) override;
    void data(double* data) override;
    void run() override;
    Affine pose();
    std::tuple<cv::Size, double, double> stats() const;
    DebugStats debug_stats() const;

    QMutex camera_mtx_;
    std::unique_ptr<video::impl::camera> camera_;

private:
    bool detect();
    bool open_camera();
    void set_intrinsics();
    cv::Mat prepare_input_image(const video::frame& frame);
    static void maybe_load_onnxruntime_dynamically();
    bool load_and_initialize_model();
    void draw_gizmos(const std::optional<PoseEstimator::Face>& face, const Affine& pose);
    void update_fps(double dt);
    // Secretly applies filtering while computing the pose in 3d space.
    QuatPose compute_filtered_pose(const PoseEstimator::Face& face);
    // Compute the pose in 3d space taking the network outputs
    QuatPose transform_to_world_pose(const cv::Quatf& face_rotation, const cv::Point2f& face_xy, const float face_size) const;
    QString get_posenet_filename() const;
    // Kalman filter for physical plausibility checking
    void kalman_predict(float dt);
    bool kalman_validate_and_update(const cv::Vec3f& measured_pos, float dt, float confidence);

    Settings settings_;

    // CAUTION: destruction order matters here. The env and allocator must
    // live longer than the ORT sessions. It looked like they were reference
    // counted but apparently they are not.
    Ort::MemoryInfo allocator_info_{ nullptr };
    Ort::Env env_{ nullptr };
    std::optional<Localizer> localizer_;
    std::optional<PoseEstimator> poseestimator_;

    CamIntrinsics intrinsics_{};
    // Cached intrinsics parameters to avoid recomputation every frame
    int cached_intrinsics_width_ = 0;
    int cached_intrinsics_height_ = 0;
    int cached_intrinsics_fov_ = 0;
    cv::Mat grayscale_;
    std::array<cv::Mat, 2> downsized_original_images_ = {}; // Image pyramid
    std::optional<cv::Rect2f> last_localizer_roi_;
    std::optional<cv::Rect2f> last_roi_;
    static constexpr float HEAD_SIZE_MM = 200.f; // In the vertical. Approximately.

    mutable QMutex stats_mtx_;
    double fps_ = 0;
    double inference_time_ = 0;
    cv::Size resolution_ = {};
    mutable DebugStats debug_stats_;

    static constexpr double RC = .25;
    int num_threads_ = 1;
    bool is_visible_ = true;
    bool using_gpu_ = false;  // Whether CUDA acceleration is active
    int frames_since_localizer_ = 0;  // Counter for periodic localizer re-check

    QMutex mtx_ = {}; // Protects the pose
    std::optional<QuatPose> last_pose_ = {};
    Affine last_pose_affine_ = {};
    KalmanState kalman_state_;

    Preview preview_;
    std::unique_ptr<cv_video_widget> video_widget_;
    std::unique_ptr<QHBoxLayout> layout_;
};

class NeuralNetDialog : public ITrackerDialog
{
    Q_OBJECT
public:
    NeuralNetDialog();
    void register_tracker(ITracker* x) override;
    void unregister_tracker() override;

    bool embeddable() noexcept override;
    void set_buttons_visible(bool x) override;

private:
    void make_fps_combobox();
    void make_resolution_combobox();

    Ui::Form ui_;
    Settings settings_;
    // Calibration code mostly taken from point tracker
    QTimer calib_timer_;
    TranslationCalibrator trans_calib_;
    QMutex calibrator_mutex_;
    QTimer tracker_status_poll_timer_;
    NeuralNetTracker* tracker_ = nullptr;

private Q_SLOTS:
    void save() override;
    void reload() override;
    void doOK();
    void doCancel();
    void camera_settings();
    void update_camera_settings_state(const QString& name);
    void startstop_trans_calib(bool start);
    void trans_calib_step();
    void status_poll();
    void onSelectPoseNetFile();
};

class NeuralNetMetadata : public Metadata
{
    Q_OBJECT
    QString name() override { return QString("NeuralNet Tracker"); }
    QIcon icon() override { return QIcon(":/images/neuralnet.png"); }
};

} // namespace neuralnet_tracker_ns

namespace neuralnet_tracker_tests
{

void run();

}

using neuralnet_tracker_ns::NeuralNetDialog;
using neuralnet_tracker_ns::NeuralNetMetadata;
using neuralnet_tracker_ns::NeuralNetTracker;
