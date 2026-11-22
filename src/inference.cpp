#include "inference.hpp"
#include "utils.hpp"

#include <ncnn/cpu.h>
#include <ncnn/gpu.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#if !defined(APEX_BACKEND_CPU) && !defined(APEX_BACKEND_GPU)
#define APEX_BACKEND_CPU
#endif
#ifndef APEX_CPU_THREADS
#define APEX_CPU_THREADS -1
#endif
#ifndef APEX_GPU_DEVICE
#define APEX_GPU_DEVICE -1
#endif
#ifndef APEX_BLOCKTIME
#define APEX_BLOCKTIME 20
#endif

namespace apex {
    namespace {
        ncnn::Mat blob_shape(ncnn::Net& net, const char* name) {
            for (const ncnn::Blob& b : net.blobs())
                if (b.name == name) return b.shape;
            return ncnn::Mat();
        }

        int shape_total(const ncnn::Mat& s) {
            if (s.dims == 1) return s.w;
            if (s.dims == 2) return s.w * s.h;
            if (s.dims == 3) return s.w * s.h * s.c;
            return 0;
        }

#if defined(APEX_BACKEND_GPU)
        // The instance is already up (GpuContext); just resolve the index. Throws if it is out of range.
        int resolve_device(int device) {
            if (device < 0) return ncnn::get_default_gpu_index();
            if (device >= ncnn::get_gpu_count())
                throw error("inference: GPU device {} out of range ({} available)", device, ncnn::get_gpu_count());
            return device;
        }
#else
        int resolve_threads(int n) {
            if (n > 0) return n;
            return std::max(1, ncnn::get_cpu_count() - 2); // leave a core for main and the other worker
        }
#endif

        void load_primitives(const char* path, MotionPrimitives& table) {
            std::ifstream in(path);
            if (!in)
                throw error("inference: could not find {}", path);

            std::vector<std::array<float, 3>> rows;
            for (std::string line; std::getline(in, line); ) {
                const auto start = line.find_first_not_of(" \t\r\n");
                if (start == std::string::npos || line[start] == '#') continue;
                std::replace(line.begin(), line.end(), ',', ' ');
                std::istringstream ss(line);
                float dx;
                float dz;
                float dyaw;
                if (ss >> dx >> dz >> dyaw) rows.push_back({ dx, dz, dyaw });
            }
            if (rows.empty())
                throw error("inference: no motion primitives in {} - expected lines of \"dx dz dyaw\"", path);

            constexpr float deg2rad = std::numbers::pi_v<float> / 180.0f;
            table.resize(static_cast<int>(rows.size()), 3);
            for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
                table(i, 0) = rows[i][0];
                table(i, 1) = rows[i][1];
                // Negated: training measures yaw about KITTI's +y, which points down, so a positive
                // value is a right turn, whereas Rotation2Df is counter-clockwise in (x, z). Raw values
                // would move the position right while the heading turns left, mirroring the trajectory.
                table(i, 2) = -rows[i][2] * deg2rad;
            }
        }
    } // namespace

    GpuContext::GpuContext() {
#if defined(APEX_BACKEND_GPU)
        if (ncnn::create_gpu_instance() != 0 || ncnn::get_gpu_count() == 0)
            throw error("inference: GPU requested but no Vulkan device is available");
#endif
    }

    GpuContext::~GpuContext() {
#if defined(APEX_BACKEND_GPU)
        ncnn::destroy_gpu_instance();
#endif
    }

    void Model::load(const char* param, const char* bin) {
        if (!std::filesystem::exists(param))
            throw error("inference: could not find {}", param);
        if (!std::filesystem::exists(bin))
            throw error("inference: could not find {}", bin);
        net.opt.blob_allocator = &blob_pool; // reuse memory across frames instead of malloc/free per forward
        net.opt.workspace_allocator = &workspace_pool;
#if defined(APEX_BACKEND_GPU)
        net.opt.use_vulkan_compute = true;
        net.set_vulkan_device(resolve_device(APEX_GPU_DEVICE));
#else
        ncnn::set_omp_dynamic(0); // fixed pool: no per-frame create/destroy churn
        net.opt.num_threads = resolve_threads(APEX_CPU_THREADS);
        net.opt.openmp_blocktime = APEX_BLOCKTIME;
#endif
        if (net.load_param(param) != 0)
            throw error("inference: failed to load {}", param);
        if (net.load_model(bin) != 0)
            throw error("inference: failed to load {}", bin);
    }

    void SceneEncoder::create(const char* param, const char* bin) {
        load(param, bin);
        const ncnn::Mat in = blob_shape(net, "in0");
        const ncnn::Mat out = blob_shape(net, "out1");
        input_width = in.w;
        input_height = in.h;
        spatial_width = out.w;
        spatial_height = out.h;
        spatial_depth = out.c;
    }

    void SceneEncoder::operator()(const Frame& frame, Embedding& out) const {
        ncnn::Mat in = ncnn::Mat::from_pixels_resize(
            frame.data.get(), ncnn::Mat::PIXEL_GRAY,
            frame.width, frame.height, input_width, input_height);
        const float mean[1] = { 0.0f };
        const float norm[1] = { 1.0f / 255.0f };
        in.substract_mean_normalize(mean, norm);

        ncnn::Extractor ex = net.create_extractor();
        ex.input("in0", in);
        ex.extract("out0", out.pooled);
        ex.extract("out1", out.spatial);
    }

    void PoseDecoder::create(const char* param, const char* bin, const char* primitives) {
        load(param, bin);
        load_primitives(primitives, pattern);
        const ncnn::Mat in = blob_shape(net, "in0");
        input_width = in.w;
        input_height = in.h;
        input_depth = in.c;
        logit_count = shape_total(blob_shape(net, "out0"));
    }

    void PoseDecoder::operator()(const Embedding& prev, const Embedding& curr,
        MotionDistribution& out) const {
        ncnn::Extractor ex = net.create_extractor();
        ex.input("in0", prev.spatial);
        ex.input("in1", curr.spatial);
        ncnn::Mat logits;
        ex.extract("out0", logits);

        const int k = static_cast<int>(pattern.rows());
        const float* z = static_cast<const float*>(logits.data);
        float m = z[0];
        for (int i = 1; i < k; ++i) m = std::max(m, z[i]);

        Eigen::Vector3f mean = Eigen::Vector3f::Zero();
        Eigen::Vector3f sq = Eigen::Vector3f::Zero();
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float p = std::exp(z[i] - m); // softmax over the K primitives
            sum += p;
            const Eigen::Vector3f row = pattern.row(i).transpose();
            mean += p * row;
            sq += p * row.cwiseProduct(row);
        }
        out.mean = mean / sum;
        out.var = (sq / sum - out.mean.cwiseProduct(out.mean)).cwiseMax(0.f);
    }

    void validate(const SceneEncoder& e, const PoseDecoder& d) {
        if (e.input_width <= 0 || e.input_height <= 0)
            throw error("inference: encoder input has no static shape");
        if (e.spatial_width <= 0 || e.spatial_height <= 0 || e.spatial_depth <= 0)
            throw error("inference: encoder output has no static shape");
        if (d.input_width <= 0 || d.input_height <= 0 || d.input_depth <= 0)
            throw error("inference: decoder input has no static shape");
        if (e.spatial_width != d.input_width || e.spatial_height != d.input_height ||
            e.spatial_depth != d.input_depth)
            throw error("inference: encoder output {}x{}x{} != decoder input {}x{}x{}",
                e.spatial_width, e.spatial_height, e.spatial_depth,
                d.input_width, d.input_height, d.input_depth);

        const int primitives = static_cast<int>(d.pattern.rows());
        if (d.logit_count <= 0)
            throw error("inference: decoder output has no static shape");
        if (d.logit_count != primitives)
            throw error("inference: decoder outputs {} logits but {} motion primitives are loaded",
                d.logit_count, primitives);
    }

    float similarity(const ncnn::Mat& a, const ncnn::Mat& b) {
        const float* pa = static_cast<const float*>(a.data);
        const float* pb = static_cast<const float*>(b.data);
        if (!pa || !pb) return 0.0f;
        const int n = static_cast<int>(std::min(a.total(), b.total()));
        float dot = 0.0f;
        for (int i = 0; i < n; ++i) dot += pa[i] * pb[i];
        return std::clamp(dot, 0.0f, 1.0f);
    }

    float similarity(const Embedding& a, const Embedding& b) {
        return similarity(a.pooled, b.pooled);
    }
} // namespace apex
