#pragma once

#include "apex/localization.hpp"
#include "inference.hpp"
#include "types.hpp"

#include <Eigen/Core>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace apex {
    // Sliding-window SE(2) pose-graph odometry, running on thread 2
    class LocalGraph {
    public:
        struct Parameter {
            int free_poses = 5; // the free variables of the window solve, re-estimated every step
            int anchor_poses = 5; // frozen poses behind them (and how far back a new frame links)
            int max_optimizer_iterations = 10; // upper bound; the solve stops early once it converges
            float optimizer_tolerance = 1e-5f; // stop when the update's norm falls below this
            float optimizer_damping = 1e-3f; // Levenberg-Marquardt diagonal damping
            float min_edge_similarity = 0.85f; // two frames are linked only if they look this alike
            float variance_floor = 1e-3f; // keeps cos/var finite and bounds the edge weight range
            float new_landmark_max_similarity = 0.65f; // a frame is new ground while its best match to the map stays below this
        };
    private:
        struct Node {
            Embedding embedding;
            Pose pose;
            uint32_t id;
        };
        struct Edge {
            Eigen::Vector3f measurement;
            Eigen::Vector3f information; // diagonal: cos / (var + floor)
            int from;
            int to;
        };
    public:
        ~LocalGraph();

        // Reject unusable parameters
        static void validate();

        // Reserve what the window needs, then start the worker; `on_frame` is the pipeline it runs per frame
        void start_worker(std::function<void(const Frame&)> on_frame);

        // Hand the worker the next frame. Single slot: only the latest waits, never a backlog
        void submit(Frame f);

        // Track one frame: extend the window, optimize, and create a keyframe when the frame is new
        // ground or a revisit (a revisit that never becomes a keyframe would silently disable loop closure)
        TrackingResult track(const PoseDecoder& decoder, Embedding embedding, uint32_t id);

        // Re-anchor the live window onto a global correction (thread 3 -> thread 2), against what this
        // graph believes now: a stale copy of that belief would compound a rotation on each closure
        void apply_correction(const Trajectory& keyframes);

        // Drop the window and start over (thread 2). Keeps running on the map from the last pose; when
        // reset_pose is set the next frame re-anchors at identity instead
        void reset(bool reset_pose);

        bool empty() const { return nodes.empty(); }
    private:
        void worker_loop(); // the thread-2 body: wait for a frame, run the pipeline, repeat
        void optimize(); // joint Gauss-Newton, node 0 held as the gauge
        void slide_window(); // advance the window: drop the oldest frame and its edges
        Trajectory snapshot() const; // deep copy of the window's poses, safe to hand across threads
    public:
        static Parameter param;
    private:
        // [graph]
        std::deque<Node> nodes;
        std::vector<Edge> edges;
        int lost_patience = 0; // consecutive frames that linked to nothing; at free_poses the track is lost
        std::optional<Pose> pending_anchor; // pose the first node after a reset adopts (else identity)
        bool resume_gap = false; // set on lost; the next new landmark carries the gap (soft odometry edge)

        // [map]
        //
        // descriptors polled from thread 3; versioned, so an unchanged map costs one atomic
        // load, and copied rather than shared, since the decision needs only the 128-D descriptors
        std::vector<PlaceDescriptor> map;
        uint32_t map_version = 0;

        // [landmark]
        //
        // the previous landmark: a correction is applied at it, so keep its id to find it
        // and its pose refreshed while it is still in the window
        Pose last_kf_pose = Pose::Identity();
        uint32_t last_kf_id = 0;
        bool has_last_kf = false;
        Eigen::Matrix3f kf_S = Eigen::Matrix3f::Zero(); // covariance accumulated since that landmark

        // [worker]
        //
        // thread 2 and its single-slot handoff: main submits, the worker takes the latest
        std::function<void(const Frame&)> on_frame;
        std::thread thread;
        std::mutex mtx;
        std::condition_variable cv;
        std::optional<Frame> pending;
        bool stop = false;
    };
} // namespace apex
