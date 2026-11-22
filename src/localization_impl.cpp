#include "localization_impl.hpp"
#include "utils.hpp"

#include <utility>

namespace apex {
    namespace {
        VisualEstimatorImpl& impl(VisualEstimator::Initializer* c) { return static_cast<VisualEstimatorImpl&>(*c); }
        VisualEstimatorImpl& impl(VisualEstimator* e) { return static_cast<VisualEstimatorImpl&>(*e); }
    }

    LocalGraph::Parameter LocalGraph::param;
    GlobalGraph::Parameter GlobalGraph::param;

    VisualEstimatorImpl& instance() {
        static VisualEstimatorImpl s;
        return s;
    }

    void VisualEstimatorImpl::process(const Frame& frame) {
        if (const int req = reset_request.exchange(0, std::memory_order_acquire)) {
            local.reset(req == 2); // 2 = also zero the odometry pose
            if (GlobalGraph* g = GlobalGraph::try_get()) g->request_reset();
        }

        GlobalGraph* const map = GlobalGraph::try_get(); // absent unless relocalization was asked for

        Trajectory corr;
        if (map && map->take_correction(corr)) {
            local.apply_correction(corr); // ride the corrected map
            relocalized(corr);
        }

        Embedding emb;
        encoder(frame, emb); // encoder once per frame

        TrackingResult r = local.track(decoder, std::move(emb), frame.id);
        if (map && r.keyframe) map->submit(std::move(*r.keyframe));

        trajectory_changed(r.sliding_window); // fires every frame, so a skipped one still advances the caller
        if (r.status == TrackingStatus::Skipped) frame_skipped(frame.id);
        else if (r.status == TrackingStatus::Lost) odometry_lost(frame.id);

        if (!r.sliding_window.pose.empty()) {
            const Pose& p = r.sliding_window.pose.back();
            trace("frame {}: ({:.2f}, {:.2f})", frame.id, p.translation().x(), p.translation().y());
        }
    }

    void VisualEstimator::process(const Frame& frame) {
        impl(this).local.submit(frame);
    }

    void VisualEstimator::full_reset(bool reset_pose) {
        impl(this).reset_request.store(reset_pose ? 2 : 1, std::memory_order_release);
    }

    // Events

    void VisualEstimator::on_trajectory_changed(std::function<void(const Trajectory&)> cb) {
        impl(this).trajectory_changed.add(std::move(cb));
    }
    void VisualEstimator::on_frame_skipped(std::function<void(uint32_t)> cb) {
        impl(this).frame_skipped.add(std::move(cb));
    }
    void VisualEstimator::on_odometry_lost(std::function<void(uint32_t)> cb) {
        impl(this).odometry_lost.add(std::move(cb));
    }
    void VisualEstimator::on_relocalized(std::function<void(const Trajectory&)> cb) {
        impl(this).relocalized.add(std::move(cb));
    }
    void VisualEstimator::on_keyframe_added(std::function<void(uint32_t, const Pose&)> cb) {
        impl(this).keyframe_added.add(std::move(cb));
    }
    void VisualEstimator::on_keyframe_evicted(std::function<void(uint32_t)> cb) {
        impl(this).keyframe_evicted.add(std::move(cb));
    }

    // Initializer [required]

    VisualEstimator::Initializer& VisualEstimator::Initializer::scene_encoder(const char* param, const char* bin) {
        impl(this).encoder.create(param, bin);
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::pose_decoder(const char* param, const char* bin,
        const char* primitives) {
        impl(this).decoder.create(param, bin, primitives);
        return *this;
    }

    // Initializer [features]

    VisualEstimator::Initializer& VisualEstimator::Initializer::relocalization(bool enable) noexcept {
        if (enable) impl(this).global.create(OptionalNode<GlobalGraph>::Owner<VisualEstimator::Initializer>{});
        return *this;
    }

    VisualEstimator::Initializer& VisualEstimator::Initializer::debug(bool enable) noexcept {
        if (enable) impl(this).tracer.create(OptionalNode<DebugTracer>::Owner<VisualEstimator::Initializer>{});
        return *this;
    }

    // Initializer [local_graph_parameters]

    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_free_poses(int poses) noexcept {
        LocalGraph::param.free_poses = poses;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_anchor_poses(int poses) noexcept {
        LocalGraph::param.anchor_poses = poses;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_min_edge_similarity(float value) noexcept {
        LocalGraph::param.min_edge_similarity = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_optimizer_damping(float value) noexcept {
        LocalGraph::param.optimizer_damping = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_max_optimizer_iterations(int value) noexcept {
        LocalGraph::param.max_optimizer_iterations = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_optimizer_tolerance(float value) noexcept {
        LocalGraph::param.optimizer_tolerance = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::local_graph_variance_floor(float value) noexcept {
        LocalGraph::param.variance_floor = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::new_landmark_max_similarity(float value) noexcept {
        LocalGraph::param.new_landmark_max_similarity = value;
        return *this;
    }

    // Initializer [global_graph_parameters]

    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_max_landmarks(int landmarks) noexcept {
        GlobalGraph::param.max_landmarks = landmarks;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_min_loop_similarity(float value) noexcept {
        GlobalGraph::param.min_loop_similarity = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_min_loop_gap(int frames) noexcept {
        GlobalGraph::param.min_loop_gap = frames;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_odometry_weight(float value) noexcept {
        GlobalGraph::param.odometry_weight = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_gap_weight(float value) noexcept {
        GlobalGraph::param.gap_weight = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_optimizer_damping(float value) noexcept {
        GlobalGraph::param.optimizer_damping = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_max_optimizer_iterations(int value) noexcept {
        GlobalGraph::param.max_optimizer_iterations = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_optimizer_tolerance(float value) noexcept {
        GlobalGraph::param.optimizer_tolerance = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_variance_floor(float value) noexcept {
        GlobalGraph::param.variance_floor = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_max_loop_weight(float value) noexcept {
        GlobalGraph::param.max_loop_weight = value;
        return *this;
    }
    VisualEstimator::Initializer& VisualEstimator::Initializer::global_graph_min_loop_confirmations(int observations) noexcept {
        GlobalGraph::param.min_loop_confirmations = observations;
        return *this;
    }

    VisualEstimator& VisualEstimator::Initializer::initialize() {
        VisualEstimatorImpl& s = impl(this);
        validate(s.encoder, s.decoder);
        LocalGraph::validate();

        if (GlobalGraph* global = GlobalGraph::try_get()) {
            GlobalGraph::validate();
            global->start_worker(s.decoder,
                [&s](uint32_t id, const Pose& pose) { s.keyframe_added(id, pose); },
                [&s](uint32_t id) { s.keyframe_evicted(id); });
        }
        s.local.start_worker([&s](const Frame& frame) { s.process(frame); });
        return s;
    }

    VisualEstimator::Initializer& create_estimator() { return instance(); }
} // namespace apex
