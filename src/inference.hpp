#pragma once

#include "apex/localization.hpp"
#include "types.hpp"

#include <ncnn/allocator.h>
#include <ncnn/net.h>

namespace apex {
    class GpuContext : Sealed {
    public:
        GpuContext();
        ~GpuContext();
    };

    class Model : Sealed {
    protected:
        void load(const char* param, const char* bin);
    protected:
        ncnn::PoolAllocator blob_pool;
        ncnn::PoolAllocator workspace_pool;
        ncnn::Net net;
    };

    class SceneEncoder;
    class PoseDecoder;
    void validate(const SceneEncoder& encoder, const PoseDecoder& decoder);

    class SceneEncoder : Model {
    public:
        void create(const char* param, const char* bin);
        void operator()(const Frame& frame, Embedding& out) const;
    private:
        int input_width = 0;
        int input_height = 0;
        int spatial_width = 0;
        int spatial_height = 0;
        int spatial_depth = 0;
        friend void validate(const SceneEncoder&, const PoseDecoder&);
    };

    class PoseDecoder : Model {
    public:
        void create(const char* param, const char* bin, const char* primitives);
        void operator()(const Embedding& prev, const Embedding& curr, MotionDistribution& out) const;
    private:
        MotionPrimitives pattern;
        int input_width = 0;
        int input_height = 0;
        int input_depth = 0;
        int logit_count = 0;
        friend void validate(const SceneEncoder&, const PoseDecoder&);
    };

    float similarity(const ncnn::Mat& a, const ncnn::Mat& b);
    float similarity(const Embedding& a, const Embedding& b);
} // namespace apex
