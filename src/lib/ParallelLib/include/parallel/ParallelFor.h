#pragma once

// A deterministic parallel loop for the CPU stages of scene building, the cascade layout, the fit and
// the baker's host work (milestone 11, section 4.2). Its own library since milestone 22
// (ParallelLib, Tier 2): no project dependency, one pool per process.
//
// parallel_for(count, threads, fn) calls fn(i) exactly once for every i in [0, count), on up to
// `threads` threads (the calling thread is one of them). Items are handed out in blocks of
// `block_size` consecutive indices from a shared counter, so uneven items (faces of very different
// sizes) balance, but WHICH thread runs an item never matters if the caller keeps the rule:
//
//   * fn(i) writes only outputs that belong to item i (its own slot, its own luxel range), and
//     reads nothing another item writes;
//   * variable-size results are per-item containers concatenated in index order afterwards;
//   * no floating-point accumulation across items.
//
// Then the result is bitwise identical for every thread count and every schedule; the tests of
// each parallel stage compare 1 thread with many. Errors follow the same rule: each item keeps its
// own, and the caller reports the one of the lowest index (what the sequential loop met first).
//
// fn should not throw (the library reports errors as values). An exception that escapes fn anyway
// (in practice std::bad_alloc) is survivable: the loop hands out no further blocks, waits for every
// thread inside it, and rethrows ONE of the exceptions on the calling thread (which one is unspecified
// when several items throw). Items of blocks that had not started are then never run.
//
// The threads come from one persistent pool of the process (milestone 20 step 1.2; the calling
// thread is always one of a loop's threads, so a loop needs no pool thread to finish): starting up to
// 15 threads per call cost 1,100-1,400 thread creations per bake, and a stage's thread_local scratch
// died with them. Several threads may run loops at once and a loop may start loops (the pool's idle
// threads join whichever loop still has room); a pool thread never waits for work that is not running.
// A thread may declare its loops background work (BackgroundWork: the lightmap fit beside the bake):
// pool threads then leave them between two blocks whenever another thread's loop waits for helpers,
// and come back afterwards. Which thread runs a block never mattered, so results do not change.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>

namespace hlradc::parallel {

/// The thread count a stage uses for `requested`: 0 means every hardware thread (at least 1).
[[nodiscard]] inline unsigned resolve_threads(unsigned requested) noexcept {
    if (requested != 0) return requested;
    const unsigned hardware = std::thread::hardware_concurrency();
    return hardware != 0 ? hardware : 1u;
}

namespace detail {
/// Runs work(context, false) on the calling thread and work(context, true) on up to `helpers` threads
/// of the process's pool at the same time; returns when the caller's call and every helper that
/// started have returned (a helper that had not started by then never does). `work` returns false
/// once nothing is left to do; a helper may return true earlier, with work left (helper_should_leave:
/// the pool may send it or another helper back), the caller may not.
void run_with_helpers(unsigned helpers, bool (*work)(void*, bool), void* context);
/// Whether the calling pool thread, helping a background loop, should return from it now: a loop
/// that is not background work is waiting for helpers.
[[nodiscard]] bool helper_should_leave() noexcept;
}  // namespace detail

/// While one lives, the loops the calling thread starts are background work (and those started inside
/// them): they give their pool threads up to every other thread's loops. For work that must not delay
/// the thread the user waits for.
class BackgroundWork {
public:
    BackgroundWork() noexcept;
    BackgroundWork(const BackgroundWork&) = delete;
    BackgroundWork& operator=(const BackgroundWork&) = delete;
    BackgroundWork(BackgroundWork&&) = delete;
    BackgroundWork& operator=(BackgroundWork&&) = delete;
    ~BackgroundWork();

private:
    bool before_;
};

/// fn(i) for every i in [0, count), on up to resolve_threads(threads) threads, in blocks of `block_size`.
template <typename Fn>
void parallel_for(std::size_t count, unsigned threads, Fn&& fn, std::size_t block_size = 1) {
    if (count == 0) return;
    block_size = std::max<std::size_t>(block_size, 1);
    const std::size_t blocks = (count + block_size - 1) / block_size;
    const auto workers = static_cast<std::size_t>(std::min<std::size_t>(resolve_threads(threads), blocks));
    if (workers <= 1) {
        for (std::size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::mutex failure_mutex;
    std::exception_ptr failure;
    auto work = [&](bool helper) {
        // Nothing may leave this lambda by an exception: the pool's threads have no handler, and the
        // caller's unwinding would free the loop's state under the helpers still inside it.
        try {
            for (;;) {
                // A helper leaves with blocks left when told to; the caller and the other helpers go on.
                if (helper && next.load(std::memory_order_relaxed) < blocks && detail::helper_should_leave()) return true;
                const std::size_t block = next.fetch_add(1, std::memory_order_relaxed);
                if (block >= blocks) return false;
                const std::size_t end = std::min(count, (block + 1) * block_size);
                for (std::size_t i = block * block_size; i < end; ++i) fn(i);
            }
        } catch (...) {
            next.store(blocks, std::memory_order_relaxed);  // no thread takes another block
            const std::lock_guard lock(failure_mutex);
            if (!failure) failure = std::current_exception();
            return false;
        }
    };
    detail::run_with_helpers(static_cast<unsigned>(workers - 1),
                             [](void* context, bool helper) { return (*static_cast<decltype(work)*>(context))(helper); }, &work);
    if (failure) std::rethrow_exception(failure);
}

/// fn(first, last) for consecutive ranges [first, last) of at most `chunk` indices covering
/// [0, count), on up to resolve_threads(threads) threads: parallel_for over the ranges, for loops
/// whose items are too small to hand out one by one. The same rule: a range writes only what belongs
/// to its own indices.
template <typename Fn>
void parallel_ranges(std::size_t count, unsigned threads, Fn&& fn, std::size_t chunk = 16384) {
    chunk = std::max<std::size_t>(chunk, 1);
    parallel_for((count + chunk - 1) / chunk, threads, [&](std::size_t c) { fn(c * chunk, std::min(count, (c + 1) * chunk)); });
}

}  // namespace hlradc::parallel
