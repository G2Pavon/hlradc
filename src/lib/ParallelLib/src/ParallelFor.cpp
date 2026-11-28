#include <parallel/ParallelFor.h>

#include <condition_variable>
#include <mutex>
#include <vector>

namespace hlradc::parallel {
namespace detail {
namespace {

/// The calling thread's loops are background work (BackgroundWork), or it is a pool thread helping one.
thread_local bool t_background = false;

/// Loops that are not background work and still have room for helpers.
std::atomic<unsigned> g_urgent_waiting{0};

/// One loop looking for helpers: `slots` pool threads may still join it, `active` are inside it.
struct Loop {
    bool (*work)(void*, bool);
    void* context;
    unsigned slots;
    bool background;
    unsigned active{0};
};

/// The process's helper threads (hardware threads - 1: a loop's caller is its first thread). They
/// sleep until a loop has room, join it (loops that are not background work first), and return to
/// the queue when its work() returns.
class Pool {
public:
    Pool() {
        const unsigned hardware = std::thread::hardware_concurrency();
        const unsigned count = hardware > 1 ? hardware - 1 : 0;
        threads_.reserve(count);
        for (unsigned t = 0; t < count; ++t) threads_.emplace_back([this] { serve(); });
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    Pool(Pool&&) = delete;
    Pool& operator=(Pool&&) = delete;
    ~Pool() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    void run(unsigned helpers, bool (*work)(void*, bool), void* context) {
        helpers = std::min<unsigned>(helpers, static_cast<unsigned>(threads_.size()));
        if (helpers == 0) {
            work(context, false);
            return;
        }
        Loop loop{work, context, helpers, t_background};
        {
            const std::lock_guard lock(mutex_);
            loops_.push_back(&loop);
            if (!loop.background) g_urgent_waiting.fetch_add(1, std::memory_order_relaxed);
        }
        for (unsigned h = 0; h < helpers; ++h) wake_.notify_one();
        work(context, false);
        std::unique_lock lock(mutex_);
        close(loop);
        std::erase(loops_, &loop);
        done_.wait(lock, [&loop] { return loop.active == 0; });
    }

private:
    /// Nobody joins `loop` any more (mutex held).
    static void close(Loop& loop) {
        if (loop.slots > 0 && !loop.background) g_urgent_waiting.fetch_sub(1, std::memory_order_relaxed);
        loop.slots = 0;
    }

    void serve() {
        std::unique_lock lock(mutex_);
        for (;;) {
            Loop* loop = nullptr;
            for (Loop* candidate : loops_) {
                if (candidate->slots == 0) continue;
                if (loop == nullptr || (loop->background && !candidate->background)) loop = candidate;
                if (!loop->background) break;
            }
            if (loop == nullptr) {
                if (stopping_) return;
                wake_.wait(lock);
                continue;
            }
            if (--loop->slots == 0 && !loop->background) g_urgent_waiting.fetch_sub(1, std::memory_order_relaxed);
            ++loop->active;
            lock.unlock();
            t_background = loop->background;
            const bool left_early = loop->work(loop->context, true);
            t_background = false;
            lock.lock();
            // A helper that left a loop with work left (helper_should_leave) gives its place back, if
            // the loop is still looking for helpers (its caller is still inside it).
            if (left_early && std::find(loops_.begin(), loops_.end(), loop) != loops_.end()) {
                if (loop->slots++ == 0 && !loop->background) g_urgent_waiting.fetch_add(1, std::memory_order_relaxed);
            }
            if (--loop->active == 0) done_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;  ///< A loop has room (or the pool stops).
    std::condition_variable done_;  ///< A loop's last helper has left it.
    std::vector<Loop*> loops_;        ///< Loops whose caller is still inside them, oldest first.
    bool stopping_{false};
    std::vector<std::thread> threads_;
};

}  // namespace

void run_with_helpers(unsigned helpers, bool (*work)(void*, bool), void* context) {
    static Pool pool;
    pool.run(helpers, work, context);
}

bool helper_should_leave() noexcept { return t_background && g_urgent_waiting.load(std::memory_order_relaxed) > 0; }

}  // namespace detail

BackgroundWork::BackgroundWork() noexcept : before_(detail::t_background) { detail::t_background = true; }
BackgroundWork::~BackgroundWork() { detail::t_background = before_; }

}  // namespace hlradc::parallel
