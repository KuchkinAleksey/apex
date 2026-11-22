#pragma once

#include <chrono>
#include <format>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace apex {
    template<class... Args>
    class Event {
    public:
        void add(std::function<void(Args...)> cb) { subscribers.push_back(std::move(cb)); }
        void operator()(Args... args) const {
            for (const auto& cb : subscribers) cb(args...);
        }
    private:
        std::vector<std::function<void(Args...)>> subscribers;
    };

    template<class Derived>
    class OptionalNode {
    public:
        static Derived* try_get() { return instance; }

        template<class T>
        class Owner {
            friend T;
            Owner() = default;
        };

        template<class T>
        void create(Owner<T>) { instance = static_cast<Derived*>(this); }

    protected:
        ~OptionalNode() {
            if (instance == static_cast<Derived*>(this)) instance = nullptr;
        }

    private:
        static inline Derived* instance = nullptr;
    };

    class DebugTracer : public OptionalNode<DebugTracer> {
    public:
        template<class... A> friend void trace(std::format_string<A...>, A&&...);
        friend class ScopedTrace;
    private:
        using clock = std::chrono::steady_clock;

        void print(std::string_view msg) {
            thread_local clock::time_point prev = clock::now();
            const clock::time_point now = clock::now();
            const double dt = std::chrono::duration<double>(now - prev).count();
            prev = now;

            const auto wall = std::chrono::floor<std::chrono::milliseconds>(
                std::chrono::system_clock::now());
            std::scoped_lock lock(mutex);
            std::cout << std::format("{:%H:%M:%S} +{:.3f} {}\n",
                std::chrono::zoned_time{ std::chrono::current_zone(), wall }, dt, msg);
            std::cout.flush();
        }
    private:
        std::mutex mutex;
    };

    template<class... A>
    void trace(std::format_string<A...> fmt, A&&... args) {
        if (auto* tracer = DebugTracer::try_get())
            tracer->print(std::format(fmt, std::forward<A>(args)...));
    }

    class ScopedTrace {
    public:
        ScopedTrace(const ScopedTrace&) = delete;
        ScopedTrace& operator=(const ScopedTrace&) = delete;

        ~ScopedTrace() {
            if (!tracer) return;
            const double ms = std::chrono::duration<double, std::milli>(
                DebugTracer::clock::now() - begin).count();
            tracer->print(std::format("{} took {:.3f} ms", name, ms));
        }
    private:
        friend ScopedTrace trace_scope(std::string_view);

        explicit ScopedTrace(std::string_view scope)
            : name(scope)
            , tracer(DebugTracer::try_get())
            , begin(tracer ? DebugTracer::clock::now()
                : DebugTracer::clock::time_point{}) {
        }
    private:
        std::string_view name;
        DebugTracer* tracer;
        DebugTracer::clock::time_point begin;
    };

    inline ScopedTrace trace_scope(std::string_view scope) { return ScopedTrace(scope); }

    template<class... A>
    std::runtime_error error(std::format_string<A...> fmt, A&&... args) {
        return std::runtime_error{ std::format(fmt, std::forward<A>(args)...) };
    }
} // namespace apex
