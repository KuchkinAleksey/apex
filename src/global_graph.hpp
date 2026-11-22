#pragma once

#include "inference.hpp"
#include "types.hpp"
#include "utils.hpp"

#include <Eigen/Core>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace apex {
    // Global keyframe pose-graph, running on thread 3 (optional: created only if relocalization is on)
    class GlobalGraph : public OptionalNode<GlobalGraph> {
    public:
        struct Parameter {
            int max_landmarks = 256; // constant-size landmark set; over capacity the most redundant one is evicted
            float min_loop_similarity = 0.85f; // min appearance similarity for a loop candidate (the local graph applies it)
            int min_loop_gap = 50; // min distance to a loop candidate, in frames
            float odometry_weight = 50.0f; // stiffness of a keyframe-to-keyframe odometry edge (the base scale for loops)
            float gap_weight = 0.1f; // stiffness of the edge across a lost-recovery gap; low, so a loop closure can stretch it
            float variance_floor = 1e-3f; // keeps 1/var finite
            int max_optimizer_iterations = 30; // upper bound; the solve stops early once it converges
            float optimizer_tolerance = 1e-6f; // stop when the update's norm falls below this
            float optimizer_damping = 1e-3f; // Levenberg-Marquardt diagonal damping
            float max_loop_weight = 4.0f; // a loop edge may be at most this many times stiffer than an odometry edge
            int min_loop_confirmations = 5; // observations a closure needs before it counts at full weight
        };
    private:
        struct Node {
            Embedding embedding;
            Eigen::Vector3f pose;      // graph estimate (x, z, theta), what the optimizer moves
            Eigen::Vector3f pose_odom; // thread 2's own belief when it created this keyframe
            Eigen::Vector3f rel;       // odometry measurement from the previous node
            uint32_t id;               // frame id (min_loop_gap is measured in frames)
        };
        struct Edge {
            Eigen::Vector3f measurement;
            Eigen::Vector3f information;
            int from;
            int to;
            float quality = 0.f;   // loop edges only: how good the observation behind it was
            int confirmations = 1; // loop edges only: observations of this pair so far
        };
        struct Message { // thread 2 -> thread 3: a keyframe to integrate, or a request to clear the map
            Keyframe kf;
            bool reset = false;
        };
    public:
        ~GlobalGraph();

        // Reject unusable parameters
        static void validate();

        // Reserve the whole map, then start thread 3; the decoder is shared with thread 2 (extractors are independent)
        void start_worker(const PoseDecoder& model,
            std::function<void(uint32_t, const Pose&)> on_added_cb,
            std::function<void(uint32_t)> on_evicted_cb);

        // Hand thread 3 the next keyframe (queued, never dropped)
        void submit(Keyframe kf);

        // Clear the whole map. Queued like a keyframe, so it is ordered with submit(): keyframes sent
        // after this survive, keyframes sent before are wiped
        void request_reset();

        // Thread 2 polls the corrected keyframe poses; true if a fresh correction arrived. Poses only,
        // never a precomputed anchor: a stale one would re-apply itself and compound on each closure
        bool take_correction(Trajectory& out);

        // The map's pooled descriptors for thread 2's keyframe decision. Versioned, so an unchanged map
        // costs one atomic load; a copy, not shared state, to stay immune to races
        bool map_descriptors(std::vector<PlaceDescriptor>& out, uint32_t& version) const;
    private:
        void worker_loop();                  // the thread-3 body: wait for a keyframe, integrate, repeat
        void integrate(Keyframe kf);         // a landmark, or evidence about one
        void add_landmark(Keyframe& kf);     // a new node and its odometry edge
        bool close_from(const Keyframe& kf); // fold a revisit into an edge between existing nodes
        void offer(Edge e);                  // keep the best observation of a pair, never blend
        bool has_loop(int a, int b) const;
        int most_redundant() const;          // the keyframe another one already covers best
        void marginalize(int m);             // chain its two odometry edges into one, drop the node
        void enforce_capacity();             // marginalize until the map fits
        void publish_descriptors();          // refresh the snapshot thread 2 polls
        void do_reset();                     // clear the graph and publish an empty snapshot
        void optimize();                     // re-solve the graph after new evidence
        void publish();
    public:
        static Parameter param;
    private:
        // [graph]
        std::vector<Node> nodes;
        std::vector<Edge> odom;  // keyframe-to-keyframe odometry
        std::vector<Edge> loops; // loop closures
        // sim_sum[i] = node i's total cosine to every other node, maintained incrementally so an
        // eviction never re-sweeps the map (the embedding half of the redundancy score)
        std::vector<float> sim_sum;

        const PoseDecoder* decoder = nullptr; // borrowed from thread 2; decodes loop edges

        // [events]
        std::function<void(uint32_t, const Pose&)> on_added;
        std::function<void(uint32_t)> on_evicted;

        // [worker]
        //
        // thread 3 and its inbox: thread 2 submits keyframes, the worker integrates them
        std::thread thread;
        std::mutex mtx;
        std::condition_variable cv;
        std::deque<Message> inbox;
        bool stop = false;

        // [correction]
        //
        // thread 3 -> thread 2 handoff of corrected keyframe poses
        std::mutex corr_mtx;
        std::atomic<bool> corr_ready{ false };
        Trajectory corr;

        // [descriptors]
        //
        // thread 3 -> thread 2 snapshot of the map's descriptors for the keyframe decision
        mutable std::mutex desc_mtx;
        std::vector<PlaceDescriptor> desc;
        std::atomic<uint32_t> desc_version{ 0 };
    };
} // namespace apex
