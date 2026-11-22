#include "local_graph.hpp"
#include "global_graph.hpp"
#include "se2.hpp"
#include "utils.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace apex {
    LocalGraph::~LocalGraph() {
        { std::scoped_lock lk(mtx); stop = true; }
        cv.notify_one();
        if (thread.joinable()) thread.join();
    }

    void LocalGraph::validate() {
        if (param.free_poses < 1)
            throw error("local_graph: free_poses {} must be >= 1 (the window needs a free variable)",
                param.free_poses);
        if (param.anchor_poses < 0)
            throw error("local_graph: anchor_poses {} must be >= 0", param.anchor_poses);
        if (param.max_optimizer_iterations < 1)
            throw error("local_graph: max_optimizer_iterations {} must be >= 1", param.max_optimizer_iterations);
        if (param.optimizer_tolerance <= 0.f)
            throw error("local_graph: optimizer_tolerance {} must be > 0", param.optimizer_tolerance);
        if (param.optimizer_damping < 0.f)
            throw error("local_graph: optimizer_damping {} must be >= 0", param.optimizer_damping);
        if (param.min_edge_similarity <= 0.f || param.min_edge_similarity >= 1.f)
            throw error("local_graph: min_edge_similarity {} must be in (0, 1)", param.min_edge_similarity);
        if (param.new_landmark_max_similarity <= 0.f || param.new_landmark_max_similarity >= 1.f)
            throw error("local_graph: new_landmark_max_similarity {} must be in (0, 1)",
                param.new_landmark_max_similarity);
        if (param.variance_floor <= 0.f || param.variance_floor > 1e-2f)
            throw error("local_graph: variance_floor {} must be in (0, 1e-2] for the chosen motion primitives",
                param.variance_floor);
    }

    void LocalGraph::start_worker(std::function<void(const Frame&)> on_frame_cb) {
        edges.reserve(static_cast<size_t>(param.free_poses + param.anchor_poses) * param.anchor_poses);
        map.reserve(static_cast<size_t>(GlobalGraph::param.max_landmarks));

        on_frame = std::move(on_frame_cb);
        thread = std::thread([this] { worker_loop(); });
    }

    void LocalGraph::submit(Frame f) {
        {
            std::scoped_lock lk(mtx);
            pending.emplace(std::move(f));
        }
        cv.notify_one();
    }

    void LocalGraph::worker_loop() {
        for (;;) {
            std::optional<Frame> f;
            {
                std::unique_lock lk(mtx);
                cv.wait(lk, [this] { return stop || pending.has_value(); });
                if (stop) return;
                f.emplace(std::move(*pending));
                pending.reset();
            }
            on_frame(*f);
        }
    }

    TrackingResult LocalGraph::track(const PoseDecoder& decoder, Embedding embedding, uint32_t id) {
        if (GlobalGraph* global = GlobalGraph::try_get()) // no global graph -> no map, no keyframes
            global->map_descriptors(map, map_version);

        TrackingResult out;

        if (nodes.empty()) { // first frame (or first after a reset) anchors the trajectory
            const Pose anchor = pending_anchor.value_or(Pose::Identity());
            pending_anchor.reset();
            nodes.push_back({ std::move(embedding), anchor, id });
        }
        else {
            // ---- decode the new frame against the last `anchor_poses` frames, keeping only real matches
            const int prev_n = static_cast<int>(nodes.size());
            const int begin = std::max(0, prev_n - param.anchor_poses);
            const int cur = prev_n; // index the new node will take

            int seed_from = -1; // newest frame that produced an edge
            Eigen::Vector3f seed_z = Eigen::Vector3f::Zero();
            Eigen::Matrix3f seed_S = Eigen::Matrix3f::Identity();
            std::vector<Edge> fresh;
            for (int i = begin; i < prev_n; ++i) {
                const float cos = similarity(nodes[i].embedding.pooled, embedding.pooled);
                if (cos <= param.min_edge_similarity) continue;

                MotionDistribution m;
                decoder(nodes[i].embedding, embedding, m);

                Edge e;
                e.from = i;
                e.to = cur;
                e.measurement = m.mean;
                // cos / (var + floor): the variance says how sure the network was, the cosine how much
                // the two frames have in common at all. The floor also bounds the weight at 1/floor,
                // so one confident edge cannot outvote the rest and collapse the window into a chain.
                for (int k = 0; k < 3; ++k)
                    e.information[k] = cos / (m.var[k] + param.variance_floor);
                fresh.push_back(e);

                if (i > seed_from) {
                    seed_from = i;
                    seed_z = m.mean;
                    seed_S = Eigen::Vector3f(m.var.cwiseMax(0.f) +
                        Eigen::Vector3f::Constant(param.variance_floor)).asDiagonal();
                }
            }

            if (seed_from < 0) {
                // The frame links to none of the anchors, so its pose is unconstrained. Tolerate a
                // few (a glare, a blur); once a whole free window has failed in a row we are lost.
                if (++lost_patience < param.free_poses) {
                    out.status = TrackingStatus::Skipped;
                    out.sliding_window = snapshot(); // unchanged, but report it so the caller advances
                    return out;
                }
                // Lost: drop the stale window and resume a fresh one from the last known pose. The map
                // keeps growing from where we were; the missed motion is a small hole a later loop
                // closure repairs. last_kf_* is kept, so the new segment still chains onto the map.
                const Pose resume = nodes.back().pose;
                nodes.clear();
                edges.clear();
                nodes.push_back({ std::move(embedding), resume, id });
                lost_patience = 0;
                resume_gap = true; // the real motion across the gap is unknown; soften the next edge
                out.status = TrackingStatus::Lost;
                trace("local: odometry lost at frame {} -- resuming from ({:.2f}, {:.2f})",
                    id, resume.translation().x(), resume.translation().y());
            }
            else {
                lost_patience = 0;
                const Pose seed = se2::to_pose(se2::compose(se2::to_vec(nodes[seed_from].pose), seed_z));
                nodes.push_back({ std::move(embedding), seed, id });
                edges.insert(edges.end(), fresh.begin(), fresh.end());

                optimize();

                // The dense chain since the last landmark, carried as one marginalized edge. Information
                // lives in its measurement's frame, so the running covariance must be transported by the
                // SE(2) adjoint before the step's own is added.
                const Eigen::Matrix3f Ad = se2::adjoint(se2::inverse(seed_z));
                kf_S = Ad * kf_S * Ad.transpose() + seed_S;

                // The last landmark keeps being re-estimated while it is in the window, so refresh our
                // copy: the pose it was created with would measure against a frame we no longer believe in.
                if (has_last_kf)
                    for (const Node& n : nodes)
                        if (n.id == last_kf_id) { last_kf_pose = n.pose; break; }

                slide_window();
            }
        }

        out.sliding_window = snapshot();

        // Two maxima over two different sets, because the questions differ. Novelty asks "does the map
        // already cover this?" over the whole map; revisit asks "have I been here before?" over only
        // the points old enough to count, and that age filter must come first: one global maximum
        // age-checked afterwards can never fire, since the closest match is nearly always a keyframe
        // from seconds ago covering the stretch still being traveled.
        const Node& newest = nodes.back();
        const int gap = GlobalGraph::param.min_loop_gap;
        const uint32_t horizon = id > static_cast<uint32_t>(gap)
            ? id - static_cast<uint32_t>(gap) : 0u;

        float best_any = -1.f;
        float best_old = -1.f;
        uint32_t best_old_id = 0;
        for (const PlaceDescriptor& mp : map) {
            const float c = similarity(mp.pooled, newest.embedding.pooled);
            best_any = std::max(best_any, c);
            if (mp.id < horizon && c > best_old) { best_old = c; best_old_id = mp.id; }
        }

        // Two thresholds on one signal, with a deliberate dead zone between them: novel enough to map,
        // familiar enough to close on, or neither. No distance rule, so a turn earns more landmarks
        // than a straight -- which is where they are needed.
        const bool new_ground = map.empty() || best_any < param.new_landmark_max_similarity;
        const bool revisit = best_old > GlobalGraph::param.min_loop_similarity;

        if (new_ground || revisit) {
            const Pose& cur = newest.pose;

            Keyframe kf;
            kf.id = newest.id;
            kf.in_map = new_ground;
            kf.matched_id = best_old_id;
            kf.pose = cur;
            kf.rel_from_prev = has_last_kf ? Pose(last_kf_pose.inverse() * cur) : Pose::Identity();
            // Carried for a global graph that weights its odometry by the accumulated chain; this one
            // uses a fixed stiffness instead (GlobalGraph::add_landmark).
            kf.information = has_last_kf && kf_S.determinant() > 0.f
                ? Eigen::Matrix3f(kf_S.inverse())
                : Eigen::Matrix3f(Eigen::Vector3f(1e3f, 1e3f, 1e3f).asDiagonal());
            kf.after_gap = new_ground && resume_gap; // only a mapped landmark carries an odometry edge
            kf.embedding = newest.embedding; // copy: the node keeps decoding against it
            out.keyframe = std::move(kf);

            if (new_ground) { // a landmark starts a fresh chain
                last_kf_pose = cur;
                last_kf_id = newest.id;
                has_last_kf = true;
                kf_S.setZero();
                resume_gap = false; // consumed by this first post-recovery landmark
            }
            else {
                // Evidence, not a milestone: the chain keeps running to the next landmark, so the map
                // gains no boundary wherever we happened to recognize something.
                trace("local: revisit at frame {} -> landmark {} (cos {:.3f})", id, best_old_id, best_old);
            }
        }
        return out;
    }

    // Joint Gauss-Newton over the free tail. The frozen frames behind it still pull through their
    // edges: a free pose out of their reach would be moved on less evidence than first placed it.
    void LocalGraph::optimize() {
        const int N = static_cast<int>(nodes.size());
        if (N < 2 || edges.empty()) return;
        const int first_free = std::max(1, N - param.free_poses); // everything older is an anchor
        const int dim = 3 * (N - first_free);
        if (dim <= 0) return;
        const ScopedTrace timed = trace_scope("local: optimize");
        const auto blk = [first_free](int i) { return 3 * (i - first_free); };
        const auto is_free = [first_free](int i) { return i >= first_free; };

        std::vector<Eigen::Vector3f> x(N);
        for (int i = 0; i < N; ++i) x[i] = se2::to_vec(nodes[i].pose);

        for (int iter = 0; iter < param.max_optimizer_iterations; ++iter) {
            Eigen::MatrixXf H = Eigen::MatrixXf::Zero(dim, dim);
            Eigen::VectorXf g = Eigen::VectorXf::Zero(dim);

            for (const Edge& e : edges) {
                if (!is_free(e.from) && !is_free(e.to)) continue; // both frozen: nothing to solve

                Eigen::Vector3f r;
                Eigen::Matrix3f A;
                Eigen::Matrix3f B;
                se2::residual(x[e.from], x[e.to], e.measurement, r, A, B);
                const Eigen::Matrix3f Om = e.information.asDiagonal();

                if (is_free(e.from)) {
                    const int a = blk(e.from);
                    H.block<3, 3>(a, a).noalias() += A.transpose() * Om * A;
                    g.segment<3>(a).noalias() += A.transpose() * Om * r;
                }
                if (is_free(e.to)) {
                    const int b = blk(e.to);
                    H.block<3, 3>(b, b).noalias() += B.transpose() * Om * B;
                    g.segment<3>(b).noalias() += B.transpose() * Om * r;
                }
                if (is_free(e.from) && is_free(e.to)) { // an edge between two free frames
                    const int a = blk(e.from);
                    const int b = blk(e.to);
                    H.block<3, 3>(a, b).noalias() += A.transpose() * Om * B;
                    H.block<3, 3>(b, a).noalias() += B.transpose() * Om * A;
                }
            }
            H.diagonal().array() += param.optimizer_damping; // Levenberg-Marquardt
            const Eigen::VectorXf dx = H.ldlt().solve(-g);
            if (!dx.allFinite()) break;
            for (int i = first_free; i < N; ++i) {
                x[i] += dx.segment<3>(blk(i));
                x[i][2] = se2::wrap(x[i][2]);
            }
            if (dx.norm() < param.optimizer_tolerance) break;
        }

        for (int i = first_free; i < N; ++i) nodes[i].pose = se2::to_pose(x[i]);
    }

    void LocalGraph::slide_window() {
        const int keep = param.free_poses + param.anchor_poses;
        while (static_cast<int>(nodes.size()) > keep) {
            nodes.pop_front();
            edges.erase(std::remove_if(edges.begin(), edges.end(),
                [](const Edge& e) { return e.from == 0; }),
                edges.end());
            for (Edge& e : edges) {
                --e.from;
                --e.to;
            }
        }
    }

    // Search from the back: our landmark is the newest one, and the graph lists them in order.
    void LocalGraph::apply_correction(const Trajectory& keyframes) {
        if (!has_last_kf) return;
        for (size_t i = keyframes.id.size(); i-- > 0; ) {
            if (keyframes.id[i] != last_kf_id) continue;
            const Pose delta = keyframes.pose[i] * last_kf_pose.inverse();
            for (Node& n : nodes) n.pose = delta * n.pose;
            last_kf_pose = keyframes.pose[i]; // now in the corrected frame
            trace("local: re-anchored on landmark {} -- moved {:.3f} m",
                last_kf_id, delta.translation().norm());
            return;
        }
        // Thread 3 has not integrated our newest landmark yet, or evicted it. Another landmark's
        // delta would measure against a frame we never placed, so leave the window and re-anchor next.
        trace("local: correction carries no pose for landmark {} -- window left where it is", last_kf_id);
    }

    // Forget the window and the last landmark, so the next frame starts a fresh chain. The map cache is
    // cleared too; the global graph is reset separately and will republish an empty one.
    void LocalGraph::reset(bool reset_pose) {
        const Pose resume = nodes.empty() ? Pose::Identity() : nodes.back().pose;
        nodes.clear();
        edges.clear();
        map.clear();
        lost_patience = 0;
        resume_gap = false;
        has_last_kf = false;
        last_kf_pose = Pose::Identity();
        last_kf_id = 0;
        kf_S.setZero();
        pending_anchor = reset_pose ? Pose::Identity() : resume;
    }

    Trajectory LocalGraph::snapshot() const {
        Trajectory t;
        t.id.reserve(nodes.size());
        t.pose.reserve(nodes.size());
        for (const Node& n : nodes) {
            t.id.push_back(n.id);
            t.pose.push_back(n.pose);
        }
        return t;
    }
} // namespace apex
