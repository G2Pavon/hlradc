#pragma once

// A function run on a thread of its own, scoped by its owner (milestone 39 step 2.6): the one way a run overlaps a stage
// with the bake. Task<T>(fn) starts fn() at once; get() waits for it and returns its value, or rethrows what it threw;
// the destructor waits for it. Nothing is shared but what fn captures: the owner passes const inputs that outlive the
// task and takes what fn returns. No queue and no condition variable: one std::jthread, its result read after the join.
//
// fn's loops (parallel_for, parallel_ranges) are background work (BackgroundWork): their pool threads leave them
// whenever another thread's loop waits for helpers, so the task never delays the thread its owner waits on. Which
// thread runs a block never matters (ParallelFor.h), so a task's result is the result of fn() on the calling thread.

#include <parallel/ParallelFor.h>

#include <exception>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>

namespace hlradc::parallel {

template <class T>
class Task {
    static_assert(!std::is_void_v<T> && !std::is_reference_v<T>, "a task returns a value");

public:
    /// No function: valid() is false.
    Task() noexcept = default;

    /// Starts fn() on a thread of its own.
    template <class Fn>
        requires std::is_invocable_r_v<T, Fn&>
    explicit Task(Fn fn) : state_(std::make_unique<State>()) {
        thread_ = std::jthread([state = state_.get(), fn = std::move(fn)]() mutable {
            const BackgroundWork background;
            try {
                state->value.emplace(fn());
            } catch (...) {
                state->error = std::current_exception();
            }
        });
    }

    Task(const Task&) = delete;
    Task& operator=(const Task&) = delete;
    Task(Task&& other) noexcept = default;
    /// Waits for this task's function first, then takes the other's.
    Task& operator=(Task&& other) noexcept {
        if (this != &other) {
            wait();
            thread_ = std::move(other.thread_);
            state_ = std::move(other.state_);
        }
        return *this;
    }
    ~Task() { wait(); }

    /// Whether the task holds a function whose value get() has not taken.
    [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    /// Waits for the function and returns its value, or rethrows what it threw. Once (valid() is false after it).
    [[nodiscard]] T get() {
        wait();
        const std::unique_ptr<State> state = std::move(state_);
        if (state->error) std::rethrow_exception(state->error);
        return std::move(*state->value);
    }

private:
    struct State {
        std::optional<T> value;
        std::exception_ptr error;
    };

    void wait() noexcept {
        if (thread_.joinable()) thread_.join();
    }

    std::unique_ptr<State> state_;  ///< Before thread_: the thread is joined (wait(), the destructor) before it dies.
    std::jthread thread_;
};

}  // namespace hlradc::parallel
