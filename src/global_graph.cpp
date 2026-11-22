#include "global_graph.hpp"
#include "se2.hpp"
#include "utils.hpp"

#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

namespace apex {
    namespace {
        constexpr float kDeg2Rad = std::numbers::pi_v<float> / 180.f;
    }

    GlobalGraph::~GlobalGraph() {
        { std::scoped_lock lk(mtx); stop = true; }
        cv.notify_one();
        if (thread.joinable()) thread.join();
    }

    void GlobalGraph::validate() {
        if (param.max_landmarks < 1)
            throw error("global_graph: max_landmarks {} must be >= 1", param.max_landmarks);
        if (param.min_loop_similarity <= 0.f || param.min_loop_similarity >= 1.f)
            throw error("global_graph: min_loop_similarity {} must be in (0, 1)", param.min_loop_similarity);
        if (param.min_loop_gap < 0)
            throw error("global_graph: min_loop_gap {} must be >= 0", param.min_loop_gap);
        if (param.odometry_weight <= 0.f)
            throw error("global_graph: odometry_weight {} must be > 0", param.odometry_weight);
        if (param.gap_weight <= 0.f)
            throw error("global_graph: gap_weight {} must be > 0 (a recovery-gap edge stays soft, not free)",
                param.gap_weight);
        if (param.max_optimizer_iterations < 1)
            throw error("global_graph: max_optimizer_iterations {} must be >= 1", param.max_optimizer_iterations);
        if (param.optimizer_tolerance <= 0.f)
            throw error("global_graph: optimizer_tolerance {} must be > 0", param.optimizer_tolerance);
        if (param.optimizer_damping < 0.f)
            throw error("global_graph: optimizer_damping {} must be >= 0", param.optimizer_damping);
        if (param.max_loop_weight < 1.f)
            throw error("global_graph: max_loop_weight {} must be >= 1 (a loop is at least as stiff as odometry)",
                param.max_loop_weight);
        if (param.min_loop_confirmations < 1)
            throw error("global_graph: min_loop_confirmations {} must be >= 1", param.min_loop_confirmations);
        if (param.variance_floor <= 0.f || param.variance_floor > 1e-2f)
            throw error("global_graph: variance_floor {} must be in (0, 1e-2] for the chosen motion primitives",
                param.variance_floor);
    }

    void GlobalGraph::start_worker(const PoseDecoder& model,
        std::function<void(uint32_t, const Pose&)> on_added_cb,
        std::function<void(uint32_t)> on_evicted_cb) {
        // The map never outgrows this, so take it once rather than growing into it: an eviction is
        // already a copy, and a reallocation on top of one is work paid on every closure.
        nodes.reserve(param.max_landmarks);
        odom.reserve(param.max_landmarks);
        loops.reserve(param.max_landmarks);
        desc.reserve(param.max_landmarks);
        sim_sum.reserve(param.max_landmarks);

        decoder = &model;
        on_added = std::move(on_added_cb);
        on_evicted = std::move(on_evicted_cb);
        thread = std::thread([this] { worker_loop(); });
    }

    void GlobalGraph::submit(Keyframe kf) {
        { std::scoped_lock lk(mtx); inbox.push_back({ std::move(kf), false }); }
        cv.notify_one();
    }

    void GlobalGraph::request_reset() {
        { std::scoped_lock lk(mtx); inbox.push_back({ Keyframe{}, true }); }
        cv.notify_one();
    }

    bool GlobalGraph::take_correction(Trajectory& out) {
        if (!corr_ready.load(std::memory_order_acquire)) return false; // cheap per-frame check
        std::scoped_lock lk(corr_mtx);
        out = std::move(corr);
        corr_ready.store(false, std::memory_order_release);
        return true;
    }

    void GlobalGraph::worker_loop() {
        for (;;) {
            Message msg;
            {
                std::unique_lock lk(mtx);
                cv.wait(lk, [this] { return stop || !inbox.empty(); });
                if (stop) return; // shut down without firing more callbacks
                msg = std::move(inbox.front());
                inbox.pop_front();
            }
            if (msg.reset) do_reset(); // no lock held while we work
            else integrate(std::move(msg.kf));
        }
    }

    void GlobalGraph::integrate(Keyframe kf) {
        if (kf.in_map) {
            add_landmark(kf);
            enforce_capacity(); // the map is constant-size
            publish_descriptors();
            return;
        }
        // A revisit adds no node and no database entry, only one constraint between landmarks that
        // already exist. A new closure always republishes: thread 2 re-anchors on events, not on a
        // distance threshold, so even a small correction is worth handing over.
        if (close_from(kf)) {
            optimize();
            publish();
        }
    }

    void GlobalGraph::add_landmark(Keyframe& kf) {
        Node n;
        n.id = kf.id;
        n.rel = se2::to_vec(kf.rel_from_prev);
        n.pose_odom = se2::to_vec(kf.pose); // thread 2's belief, for the anchor
        n.embedding = std::move(kf.embedding);
        if (nodes.empty())
            n.pose = n.pose_odom; // anchor the graph in thread 2's frame
        else
            n.pose = se2::to_vec(se2::to_pose(nodes.back().pose) * kf.rel_from_prev);
        nodes.push_back(std::move(n));

        // Fold the new node into the appearance accumulator: its cosine to each existing node raises
        // that node's total and builds its own. This is the only place the pairwise cosines are computed.
        const ncnn::Mat& fresh = nodes.back().embedding.pooled;
        float total = 0.f;
        for (size_t j = 0; j + 1 < nodes.size(); ++j) {
            const float c = similarity(fresh, nodes[j].embedding.pooled);
            sim_sum[j] += c;
            total += c;
        }
        sim_sum.push_back(total);

        const int i = static_cast<int>(nodes.size()) - 1;
        if (i > 0) {
            // A fixed stiffness rather than the decoder variance: the variance is the spread of the
            // expansion over the primitives, a good relative weight but not an error covariance, and as
            // an absolute weight it leaves the chain too soft in yaw.
            // A recovery gap hides motion the tracker never saw, so its measurement (~0) is a guess;
            // a low weight lets a later loop closure stretch the gap out rather than pin it shut.
            const float stiffness = kf.after_gap ? param.gap_weight : param.odometry_weight;
            Edge e;
            e.from = i - 1;
            e.to = i;
            e.measurement = nodes[i].rel;
            e.information = Eigen::Vector3f(stiffness, stiffness, stiffness / (kDeg2Rad * kDeg2Rad));
            odom.push_back(e);
        }
        if (on_added) on_added(kf.id, kf.pose); // thread 2's pose when the keyframe was created
        if (i > 0) {
            const Eigen::Vector3f& w = odom.back().information;
            trace("global: landmark {} (map {}/{})  odom info x{:.3g} z{:.3g} yaw{:.3g}",
                kf.id, nodes.size(), param.max_landmarks, w[0], w[1], w[2]);
        } else {
            trace("global: landmark {} (map {}/{})", kf.id, nodes.size(), param.max_landmarks);
        }
    }

    // Fold a revisit into the graph without growing it. The frame recognized landmark M, and thread 2
    // knows where it sits relative to the newest landmark L, so the two compose into one constraint
    // between nodes that already exist:  z(L -> M) = rel(L -> frame) (+) decode(frame -> M).
    bool GlobalGraph::close_from(const Keyframe& kf) {
        const int N = static_cast<int>(nodes.size());
        if (N < 2) return false;

        int m = -1;
        for (int c = 0; c < N; ++c)
            if (nodes[c].id == kf.matched_id) { m = c; break; }
        if (m < 0) {
            // Thread 2 matched a snapshot; the landmark was evicted before we got here.
            trace("global:   match to landmark {} lost -- evicted before it arrived", kf.matched_id);
            return false;
        }
        if (m == N - 1) return false; // it is the newest landmark: no loop
        const int L = N - 1;

        MotionDistribution m1; // both ways; keep the surer direction
        MotionDistribution m2;
        (*decoder)(kf.embedding, nodes[m].embedding, m1); // frame -> M
        (*decoder)(nodes[m].embedding, kf.embedding, m2); // M -> frame
        const bool forward = m1.var.sum() <= m2.var.sum();
        const Eigen::Vector3f z_fm = forward ? m1.mean : se2::inverse(m2.mean);
        const Eigen::Vector3f var = (forward ? m1.var : m2.var).cwiseMax(0.f);

        const Eigen::Vector3f rel = se2::to_vec(kf.rel_from_prev); // L -> frame

        Edge e;
        e.from = L;
        e.to = m;
        e.measurement = se2::compose(rel, z_fm);
        // On the same scale as the odometry it argues with: a weak match or an unsure decode is
        // admitted weakly, but no loop edge outranks the chain by orders of magnitude.
        const float cos = similarity(kf.embedding, nodes[m].embedding);
        const Eigen::Vector3f odominfo(param.odometry_weight, param.odometry_weight,
            param.odometry_weight / (kDeg2Rad * kDeg2Rad));
        for (int k = 0; k < 3; ++k)
            e.information[k] = param.odometry_weight * cos / (var[k] + param.variance_floor);
        e.information = e.information.cwiseMin(odominfo * param.max_loop_weight);

        e.quality = cos / (1.f + var.sum()); // only a better observation may replace the edge

        const bool fresh = !has_loop(L, m);
        offer(std::move(e));
        trace("global: {} landmark {} <-> {} from frame {} (cos {:.3f})",
            fresh ? "LOOP" : "considered", nodes[L].id, nodes[m].id, kf.id, cos);
        return fresh;
    }

    // One edge per pair: it carries the best observation of the pair and counts every look at it,
    // so a closure seen repeatedly earns full weight and a single sighting stays weak.
    void GlobalGraph::offer(Edge e) {
        for (Edge& o : loops) {
            const bool same = (o.from == e.from && o.to == e.to);
            const bool flip = (o.from == e.to && o.to == e.from);
            if (!same && !flip) continue;

            const Eigen::Vector3f z = flip ? se2::inverse(e.measurement) : e.measurement;
            const float offset = se2::compose(se2::inverse(o.measurement), z).head<2>().norm();
            ++o.confirmations;
            if (e.quality > o.quality) { // a better observation replaces the measurement
                o.measurement = z;
                o.information = e.information;
                o.quality = e.quality;
            }
            trace("global:   confirmed -- {} looks (this one off by {:.2f} m)", o.confirmations, offset);
            return;
        }
        loops.push_back(std::move(e));
    }

    bool GlobalGraph::has_loop(int a, int b) const {
        return std::any_of(loops.begin(), loops.end(), [&](const Edge& e) {
            return (e.from == a && e.to == b) || (e.from == b && e.to == a);
        });
    }

    bool GlobalGraph::map_descriptors(std::vector<PlaceDescriptor>& out, uint32_t& version) const {
        const uint32_t v = desc_version.load(std::memory_order_acquire);
        if (v == version) return false; // unchanged: one atomic load, no lock
        std::scoped_lock lk(desc_mtx);
        out = desc; // ncnn::Mat copy = refcount bump
        version = v;
        return true;
    }

    void GlobalGraph::publish_descriptors() {
        std::vector<PlaceDescriptor> snap;
        snap.reserve(nodes.size());
        for (const Node& n : nodes) snap.push_back({ n.embedding.pooled, n.id });
        {
            std::scoped_lock lk(desc_mtx);
            desc.swap(snap);
        }
        desc_version.fetch_add(1, std::memory_order_release);
    }

    // Forget the whole map. The empty snapshot bumps the version, so thread 2 polls a cleared map on its
    // next frame. Any keyframes still queued behind this message rebuild the map from here.
    void GlobalGraph::do_reset() {
        nodes.clear();
        odom.clear();
        loops.clear();
        sim_sum.clear();
        publish_descriptors();
        trace("global: map reset");
    }

    // score(m) = appearance overlap / geometric importance. Cosine alone mistakes visual aliasing for
    // space and evicts a lone keyframe on a generic straight; dividing by importance -- span to the two
    // neighbors plus turn, with lambda from the map's own mean span per mean turn, so nothing metric
    // is hard-coded -- protects it. Only the endpoints are pinned; a loop-bearing node is not, since
    // marginalize slides its closure one hop rather than losing it.
    int GlobalGraph::most_redundant() const {
        const int N = static_cast<int>(nodes.size());
        if (N < 3) return -1;

        const auto span = [&](int m) {
            return (nodes[m].pose.head<2>() - nodes[m - 1].pose.head<2>()).norm()
                 + (nodes[m + 1].pose.head<2>() - nodes[m].pose.head<2>()).norm();
        };
        const auto turn = [&](int m) {
            const Eigen::Vector2f a = nodes[m].pose.head<2>() - nodes[m - 1].pose.head<2>();
            const Eigen::Vector2f b = nodes[m + 1].pose.head<2>() - nodes[m].pose.head<2>();
            return std::abs(std::atan2(a.x() * b.y() - a.y() * b.x(), a.dot(b)));
        };

        double sum_span = 0.0, sum_turn = 0.0; // for the adaptive span-per-turn balance
        for (int m = 1; m < N - 1; ++m) { sum_span += span(m); sum_turn += turn(m); }
        const float lambda = sum_turn > 1e-6 ? static_cast<float>(sum_span / sum_turn) : 0.f;

        int worst = -1;
        float worst_score = -1.f;
        for (int m = 1; m < N - 1; ++m) {
            const float importance = span(m) + lambda * turn(m);
            const float score = sim_sum[m] / std::max(importance, 1e-3f);
            if (score > worst_score) { worst_score = score; worst = m; }
        }
        return worst;
    }

    // Removing a degree-2 chain node is exactly the Schur complement for it, which reduces to chaining
    // its two odometry edges -- with the SE(2) adjoint, since information lives in the measurement's
    // own frame (the Jacobians of the (x, z, theta) parameterization are off by ~1e-2). Eviction
    // therefore costs the view, not the trajectory.
    void GlobalGraph::marginalize(int m) {
        // Slide each loop edge one hop onto m-1 rather than losing it, kept as a single edge and not
        // the fill-in clique a full elimination would create across m's neighbors.
        const Eigen::Vector3f u = odom[m - 1].measurement; // m-1 -> m
        std::vector<Edge> kept_loops;
        kept_loops.reserve(loops.size());
        for (Edge& e : loops) {
            if (e.from == m) { e.measurement = se2::compose(u, e.measurement); e.from = m - 1; }
            else if (e.to == m) { e.measurement = se2::compose(e.measurement, se2::inverse(u)); e.to = m - 1; }
            if (e.from != e.to) kept_loops.push_back(e); // a loop folded onto its own neighbor is empty
        }
        loops.swap(kept_loops);

        const Edge& e1 = odom[m - 1];
        const Edge& e2 = odom[m];
        const Eigen::Matrix3f Ad = se2::adjoint(se2::inverse(e2.measurement));
        const Eigen::Matrix3f S1 = e1.information.cwiseInverse().asDiagonal();
        const Eigen::Matrix3f S2 = e2.information.cwiseInverse().asDiagonal();
        const Eigen::Matrix3f S = Ad * S1 * Ad.transpose() + S2;

        Edge merged;
        merged.from = m - 1;
        merged.to = m + 1;
        merged.measurement = se2::compose(e1.measurement, e2.measurement);
        merged.information = S.inverse().diagonal().cwiseMax(1e-9f); // keep the diagonal form

        const uint32_t gone = nodes[m].id;

        // Subtract the leaving node from every survivor's total (one O(N) pass), then drop its entry
        // so sim_sum stays parallel to nodes.
        const ncnn::Mat& leaving = nodes[m].embedding.pooled;
        for (int j = 0; j < static_cast<int>(nodes.size()); ++j)
            if (j != m) sim_sum[j] -= similarity(leaving, nodes[j].embedding.pooled);
        sim_sum.erase(sim_sum.begin() + m);

        odom[m - 1] = merged;
        odom.erase(odom.begin() + m);
        nodes.erase(nodes.begin() + m);
        auto reindex = [m](Edge& e) { if (e.from > m) --e.from; if (e.to > m) --e.to; };
        for (Edge& e : odom) reindex(e);
        for (Edge& e : loops) reindex(e);

        if (on_evicted) on_evicted(gone);
        trace("global: evicted keyframe {} (covered by another view)", gone);
    }

    void GlobalGraph::enforce_capacity() {
        while (static_cast<int>(nodes.size()) > param.max_landmarks) {
            const int m = most_redundant();
            if (m < 0) {
                trace("global: over capacity but every keyframe is pinned ({} nodes)", nodes.size());
                return;
            }
            marginalize(m);
        }
    }

    // Sparse Gauss-Newton over all keyframe poses, node 0 gauge-fixed, so the loop error is spread
    // over the whole graph rather than absorbed at the seam.
    void GlobalGraph::optimize() {
        const int N = static_cast<int>(nodes.size());
        if (N < 2 || loops.empty()) return; // a pure chain is already consistent
        const ScopedTrace timed = trace_scope("global: optimize");
        const int dim = 3 * N;
        const bool tracing = DebugTracer::try_get() != nullptr; // the chi2 report below is trace-only

        // chi2 of one group of edges at the current poses, plus the worst single residual in it
        auto score = [&](const std::vector<Edge>& edges, float& worst_t, float& worst_r) {
            double sum = 0.0;
            worst_t = worst_r = 0.f;
            for (const Edge& e : edges) {
                Eigen::Vector3f r;
                Eigen::Matrix3f A;
                Eigen::Matrix3f B;
                se2::residual(nodes[e.from].pose, nodes[e.to].pose, e.measurement, r, A, B);
                sum += static_cast<double>(r.dot(e.information.cwiseProduct(r)));
                worst_t = std::max(worst_t, r.head<2>().norm());
                worst_r = std::max(worst_r, std::abs(r[2]) / kDeg2Rad);
            }
            return sum;
        };

        if (tracing) {
            float ot0;
            float orr0;
            float lt0;
            float lr0;
            const double odom0 = score(odom, ot0, orr0);
            const double loop0 = score(loops, lt0, lr0);
            trace("global: optimize before  nodes {} odom {} loops {} | odom chi2 {:.1f} "
                "(worst {:.2f} m, {:.2f} deg) | loop chi2 {:.1f} (worst {:.2f} m, {:.2f} deg)",
                N, odom.size(), loops.size(), odom0, ot0, orr0, loop0, lt0, lr0);
        }

        // Assemble/solve in double: the gauge prior spans ~9 orders of magnitude, which float cannot
        // condition. Residuals/Jacobians stay float and are cast on the way in.
        for (int iter = 0; iter < param.max_optimizer_iterations; ++iter) {
            std::vector<Eigen::Triplet<double>> trips;
            trips.reserve(static_cast<size_t>(36 * (odom.size() + loops.size())) + dim + 8);
            Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);

            auto add = [&](int r, int c, const Eigen::Matrix3f& blk) {
                for (int a = 0; a < 3; ++a)
                    for (int d = 0; d < 3; ++d)
                        if (blk(a, d) != 0.f)
                            trips.emplace_back(r + a, c + d, static_cast<double>(blk(a, d)));
            };

            auto accumulate = [&](const Edge& e, bool is_loop) {
                Eigen::Vector3f r;
                Eigen::Matrix3f A;
                Eigen::Matrix3f B;
                se2::residual(nodes[e.from].pose, nodes[e.to].pose, e.measurement, r, A, B);
                Eigen::Vector3f info = e.information;
                if (is_loop) { // trust it as far as it is corroborated
                    const float w = std::min(e.confirmations, param.min_loop_confirmations)
                        / static_cast<float>(param.min_loop_confirmations);
                    info *= w;
                }
                const Eigen::Matrix3f Om = info.asDiagonal();
                const Eigen::Matrix3f AtO = A.transpose() * Om;
                const Eigen::Matrix3f BtO = B.transpose() * Om;
                add(3 * e.from, 3 * e.from, AtO * A);
                add(3 * e.from, 3 * e.to, AtO * B);
                add(3 * e.to, 3 * e.from, BtO * A);
                add(3 * e.to, 3 * e.to, BtO * B);
                b.segment<3>(3 * e.from) += (AtO * r).cast<double>();
                b.segment<3>(3 * e.to) += (BtO * r).cast<double>();
            };

            for (const Edge& e : odom) accumulate(e, false);
            for (const Edge& e : loops) accumulate(e, true);

            for (int a = 0; a < 3; ++a) trips.emplace_back(a, a, 1e9); // gauge: fix node 0
            for (int i = 0; i < dim; ++i) trips.emplace_back(i, i, static_cast<double>(param.optimizer_damping));

            Eigen::SparseMatrix<double> H(dim, dim);
            H.setFromTriplets(trips.begin(), trips.end()); // duplicates are summed
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(H);
            if (solver.info() != Eigen::Success) break;
            const Eigen::VectorXd dx = solver.solve(-b);
            if (solver.info() != Eigen::Success || !dx.allFinite()) break;

            for (int i = 0; i < N; ++i) {
                nodes[i].pose += dx.segment<3>(3 * i).cast<float>();
                nodes[i].pose[2] = se2::wrap(nodes[i].pose[2]);
            }
            if (dx.norm() < param.optimizer_tolerance) break;
        }

        if (!tracing) return;

        float ot1;
        float orr1;
        float lt1;
        float lr1;
        const double odom1 = score(odom, ot1, orr1);
        const double loop1 = score(loops, lt1, lr1);
        trace("global: optimize after   odom chi2 {:.1f} -> (worst {:.2f} m, {:.2f} deg) | "
            "loop chi2 {:.1f} -> (worst {:.2f} m, {:.2f} deg)",
            odom1, ot1, orr1, loop1, lt1, lr1);

        for (size_t k = 0; k < loops.size(); ++k) {
            const Edge& e = loops[k];
            Eigen::Vector3f r;
            Eigen::Matrix3f A;
            Eigen::Matrix3f B;
            se2::residual(nodes[e.from].pose, nodes[e.to].pose, e.measurement, r, A, B);
            trace("global:   loop[{}] kf{} <-> kf{}  residual {:.2f} m {:.2f} deg  confirmations {}",
                k, nodes[e.from].id, nodes[e.to].id, r.head<2>().norm(),
                std::abs(r[2]) / kDeg2Rad, e.confirmations);
        }
    }

    void GlobalGraph::publish() {
        // Residuals are all relative, so a graph that slid bodily into absurd coordinates still reports
        // a healthy chi2. Check the absolute magnitude before handing it to thread 2.
        float worst = 0.f;
        int worst_i = 0;
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i)
            if (nodes[i].pose.head<2>().norm() > worst) {
                worst = nodes[i].pose.head<2>().norm();
                worst_i = i;
            }
        if (worst > 1e4f || !std::isfinite(worst)) {
            trace("global: graph pose out of range -- kf{} at |{:.3e}| m; not publishing",
                nodes[worst_i].id, worst);
            return;
        }

        Trajectory c;
        c.id.reserve(nodes.size());
        c.pose.reserve(nodes.size());
        for (const Node& n : nodes) { // every keyframe, not just the recent end
            c.id.push_back(n.id);
            c.pose.push_back(se2::to_pose(n.pose));
        }
        {
            std::scoped_lock lk(corr_mtx);
            corr = std::move(c);
        }
        corr_ready.store(true, std::memory_order_release);
    }
} // namespace apex
