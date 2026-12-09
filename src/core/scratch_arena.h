#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// =============================================================================
// Unified Device ScratchArena (Kuiper separation-logic discipline)
// =============================================================================
// Mutually exclusive transient device workspaces (FMM State, LET-FMM Workspace,
// PointTree + TidalTrees, HashCellList, Particles permutation scratch) share a
// single backing buffer so peak transient VRAM is max_i(size_i) rather than
// sum_i(size_i), with strict 0-ULP identity and zero per-step allocation churn.
//
// Safety guarantees:
//   1. Non-overlap (Kuiper invariant): ScopedGuard asserts that no other owner
//      holds the arena simultaneously; any accidental overlap aborts with both
//      owner names.
//   2. Zero dangling pointers on growth: if a first-call allocation exceeds the
//      current slab, an overflow slab is appended (keeping earlier slabs alive
//      until end()), and end() consolidates into a single slab of high_water
//      bytes so all subsequent calls run with 0 cudaMallocs.
//   3. All allocations are 256-byte aligned for coalesced GPU loads/stores.
// =============================================================================
class ScratchArena {
public:
    using ByteView = Kokkos::View<unsigned char*>;

    static constexpr size_t ALIGN = 256;

    static ScratchArena& global() {
        static ScratchArena* inst = nullptr;
        if (!inst) {
            inst = new ScratchArena();
            Kokkos::push_finalize_hook([] {
                if (inst) {
                    inst->release();
                    delete inst;
                    inst = nullptr;
                }
            });
        }
        return *inst;
    }

    void begin(const char* owner) {
        if (active_owner_ != nullptr) {
            std::fprintf(stderr, "SCRATCH_ARENA OVERLAP ERROR: '%s' tried to acquire arena while held by '%s'\n",
                         owner ? owner : "?", active_owner_);
            std::fflush(stderr);
            std::abort();
        }
        active_owner_ = owner ? owner : "unnamed";
        cur_slab_ = 0;
        cur_off_ = 0;
        cur_total_ = 0;
    }

    void end(const char* owner) {
        if (active_owner_ == nullptr) {
            std::fprintf(stderr, "SCRATCH_ARENA ERROR: '%s' called end() without active guard\n", owner ? owner : "?");
            std::fflush(stderr);
            std::abort();
        }
        if (cur_total_ > high_water_) high_water_ = cur_total_;
        active_owner_ = nullptr;
        // Consolidate overflow slabs once the scope finishes so peak VRAM stays at max(consumer_i)
        if (slabs_.size() > 1) {
            Kokkos::fence("ScratchArena::consolidate");
            slabs_.clear();
            const size_t cap = align_up(high_water_ + high_water_ / 16);
            slabs_.emplace_back(Kokkos::view_alloc(Kokkos::WithoutInitializing, "scratch_arena"), cap);
        }
        cur_slab_ = 0;
        cur_off_ = 0;
        cur_total_ = 0;
    }

    void* alloc_bytes(size_t bytes) {
        if (active_owner_ == nullptr) {
            std::fprintf(stderr, "SCRATCH_ARENA ERROR: alloc_bytes(%zu) called outside ScopedGuard\n", bytes);
            std::fflush(stderr);
            std::abort();
        }
        const size_t need = align_up(bytes == 0 ? 1 : bytes);
        cur_total_ += need;
        if (slabs_.empty()) {
            const size_t cap = std::max(need, align_up(high_water_));
            slabs_.emplace_back(Kokkos::view_alloc(Kokkos::WithoutInitializing, "scratch_arena"), cap);
            cur_slab_ = 0;
            cur_off_ = 0;
        }
        if (cur_off_ + need > slabs_[cur_slab_].extent(0)) {
            // Advance to a pre-existing slab if any, otherwise append a new slab (never invalidates existing views!)
            bool found = false;
            for (size_t s = cur_slab_ + 1; s < slabs_.size(); s++) {
                if (slabs_[s].extent(0) >= need) {
                    cur_slab_ = s;
                    cur_off_ = 0;
                    found = true;
                    break;
                }
            }
            if (!found) {
                const size_t cap = std::max(need, slabs_.back().extent(0) / 2);
                slabs_.emplace_back(Kokkos::view_alloc(Kokkos::WithoutInitializing, "scratch_arena_ovf"), align_up(cap));
                cur_slab_ = slabs_.size() - 1;
                cur_off_ = 0;
            }
        }
        unsigned char* ptr = slabs_[cur_slab_].data() + cur_off_;
        cur_off_ += need;
        return static_cast<void*>(ptr);
    }

    template <class T>
    Kokkos::View<T*> view_1d(size_t n) {
        if (n == 0) return Kokkos::View<T*>();
        T* p = static_cast<T*>(alloc_bytes(n * sizeof(T)));
        return Kokkos::View<T*>(p, n);
    }

    template <class T>
    Kokkos::View<T**, Kokkos::LayoutRight> view_2d(size_t n0, size_t n1) {
        if (n0 == 0 || n1 == 0) return Kokkos::View<T**, Kokkos::LayoutRight>();
        T* p = static_cast<T*>(alloc_bytes(n0 * n1 * sizeof(T)));
        return Kokkos::View<T**, Kokkos::LayoutRight>(p, n0, n1);
    }

    template <class T, size_t N1>
    Kokkos::View<T*[N1], Kokkos::LayoutRight> view_2d_fixed(size_t n0) {
        if (n0 == 0) return Kokkos::View<T*[N1], Kokkos::LayoutRight>();
        T* p = static_cast<T*>(alloc_bytes(n0 * N1 * sizeof(T)));
        return Kokkos::View<T*[N1], Kokkos::LayoutRight>(p, n0);
    }

    // Default-layout View<T*[N1]> (e.g. Kokkos::View<double*[4]> in fmm.cpp)
    template <class T, size_t N1>
    Kokkos::View<T*[N1]> view_2d_fixed_default(size_t n0) {
        if (n0 == 0) return Kokkos::View<T*[N1]>();
        T* p = static_cast<T*>(alloc_bytes(n0 * N1 * sizeof(T)));
        return Kokkos::View<T*[N1]>(p, n0);
    }

    bool active() const { return active_owner_ != nullptr; }
    size_t high_water_bytes() const { return high_water_; }

    struct Mark { size_t slab = 0, off = 0, total = 0; };
    Mark mark() const { return {cur_slab_, cur_off_, cur_total_}; }
    void rewind(Mark m) {
        if (active_owner_ != nullptr && cur_slab_ == m.slab) {
            if (cur_total_ > high_water_) high_water_ = cur_total_;
            cur_off_ = m.off;
            cur_total_ = m.total;
        }
    }

    void release() {
        slabs_.clear();
        active_owner_ = nullptr;
        cur_slab_ = 0;
        cur_off_ = 0;
        cur_total_ = 0;
        high_water_ = 0;
    }

    struct ScopedGuard {
        ScratchArena& arena;
        const char* owner;
        ScopedGuard(ScratchArena& a, const char* o) : arena(a), owner(o) { arena.begin(owner); }
        ~ScopedGuard() { arena.end(owner); }
        ScopedGuard(const ScopedGuard&) = delete;
        ScopedGuard& operator=(const ScopedGuard&) = delete;
    };

private:
    static size_t align_up(size_t x) { return (x + ALIGN - 1) & ~(ALIGN - 1); }

    std::vector<ByteView> slabs_;
    const char* active_owner_ = nullptr;
    size_t cur_slab_ = 0;
    size_t cur_off_ = 0;
    size_t cur_total_ = 0;
    size_t high_water_ = 0;
};
