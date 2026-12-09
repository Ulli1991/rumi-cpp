#pragma once
#include "n2_sinkset.h"

// Generic tiled direct-summation driver for all pairwise kernels (forces, gradient correction, time steps).
//
// A kernel is an "interaction" struct K that supplies:
//   static constexpr int NSRC;   doubles per source particle kept in team scratch
//   static constexpr int NS;     summed outputs (forces, jerks, ...), accumulated with tile-blocked Kahan
//   static constexpr int NM;     minimised outputs (time steps)
//   struct Sink { ... };         per-sink data held in registers
//   Sink sink(int i) const;
//   void source(int j, double* s) const;                                   fill NSRC doubles
//   void pair(const Sink&, int i, const double* s, int j, double* sum, double* mn) const;   (float* sum, mn: SUM_F32)
//   void finish(int i, const Sink&, const double* sum, const double* mn) const;
// for sinks [i0, i0 + ni) against sources [j0, j0 + nj). pair() must leave sum and mn unchanged for an
// excluded pair (self pair, partner in the same subsystem), preferably without branching (see pair_weight).
//
// Accuracy: per sink, plain sums over blocks of N2_KAHAN_BLOCK sources, Kahan summation of the block sums
// (error grows over one block, ~1e-15 relative, instead of per pair). finish() receives sum - compensation.
//
// Occupancy: with few sinks (multi-GPU slices, mid HHS levels) one team per TILE_SIZE sinks leaves most of
// the GPU idle. The source range is then split into chunks over extra teams; the partial sums are combined
// in chunk order in a second kernel, so results do not depend on scheduling. Host backends never split. The chunk
// count follows the whole sink set (n2_sinkset.h), so one rank's slice of a large set can still leave SMs idle; such
// launches put P = 2 or 4 threads on each sink (run_tiled), which leaves every sum bit-identical.

#include "constants.h"
#include "small_for.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <type_traits>

constexpr int N2_KAHAN_BLOCK = 128;

// 0 for an excluded pair: the same particle, or both members of one subsystem
KOKKOS_INLINE_FUNCTION bool pair_weight(int i, int j, int sid_i, int sid_j) {
    return (i != j) & !((sid_i >= 0) & (sid_j == sid_i));
}

// Integer (and single-precision) source data in a double slot of the source tile, as raw bits: an int read back from
// a double-valued slot costs a 64-bit conversion per pair (F2I.F64 at half the FP64 rate on A100), a bit move is free
KOKKOS_INLINE_FUNCTION double n2_pack(int lo, int hi = 0) {
    return Kokkos::bit_cast<double>((unsigned long long)(unsigned)lo | ((unsigned long long)(unsigned)hi << 32));
}
KOKKOS_INLINE_FUNCTION double n2_pack(int lo, float hi) { return n2_pack(lo, Kokkos::bit_cast<int>(hi)); }
KOKKOS_INLINE_FUNCTION double n2_pack(float lo, float hi) { return n2_pack(Kokkos::bit_cast<int>(lo), Kokkos::bit_cast<int>(hi)); }
KOKKOS_INLINE_FUNCTION int n2_lo(double d) { return (int)(unsigned)Kokkos::bit_cast<unsigned long long>(d); }
KOKKOS_INLINE_FUNCTION int n2_hi(double d) { return (int)(unsigned)(Kokkos::bit_cast<unsigned long long>(d) >> 32); }
KOKKOS_INLINE_FUNCTION float n2_lo_f(double d) { return Kokkos::bit_cast<float>(n2_lo(d)); }
KOKKOS_INLINE_FUNCTION float n2_hi_f(double d) { return Kokkos::bit_cast<float>(n2_hi(d)); }

namespace n2_detail {
inline Kokkos::View<double*>& partial_buffer() {
    static Kokkos::View<double*> buf("n2_partials", 0);
    static bool hook = (Kokkos::push_finalize_hook([] { buf = Kokkos::View<double*>(); }), true);
    (void)hook;
    return buf;
}

// Number of source chunks: about 8 teams per compute unit, chunks of at least 4 tiles (ni: the whole set's sinks)
inline int chunk_count(int ni, int nj, int TS) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    const int target_teams = std::max(1, Kokkos::DefaultExecutionSpace().concurrency() / (2 * TS));
    int iblocks = (ni + TS - 1) / TS;
    int n = (target_teams + iblocks - 1) / iblocks;
    n = std::min(n, std::max(1, nj / (4 * TS)));
    return std::max(1, std::min(n, 64));
#else
    (void)ni; (void)nj; (void)TS;
    return 1;
#endif
}
}  // namespace n2_detail

// Pair counts up to this run on the host where it can access device memory (NBODY_SMALL_N2, default 4096)
inline long long n2_host_max() {
    static const long long v = std::getenv("NBODY_SMALL_N2") ? std::atoll(std::getenv("NBODY_SMALL_N2")) : 4096;
    return v;
}

// fmin / fmax with the C semantics (a NaN operand yields the other) as inline compares: on the host the libm calls are not
// inlined without -ffinite-math-only and cost ~6 % of a step in the time-step kernel
template <class T> KOKKOS_INLINE_FUNCTION T n2_fmin(T a, T b) { return (b < a || a != a) ? b : a; }
template <class T> KOKKOS_INLINE_FUNCTION T n2_fmax(T a, T b) { return (b > a || a != a) ? b : a; }

// Kernels with SUM_F32 = true take float sums and minima in pair(): the driver adds the sums up over 32 sources at a
// time and folds each partial sum into the fp64 block sum (Sapporo, Gaburov et al. 2009), independent of where a source
// range starts; minima run in fp32 over one call
template <class K, class = void> struct sum_f32 : std::false_type {};
template <class K> struct sum_f32<K, std::void_t<decltype(K::SUM_F32)>> : std::bool_constant<K::SUM_F32> {};

// pair() of sink i with n staged sources (NSRC doubles each) whose first index is jbase
template <class K>
KOKKOS_INLINE_FUNCTION void n2_pairs(const K& k, const typename K::Sink& s, int i, const double* src, int jbase, int n,
                                     double* blk, double* mn) {
    if constexpr (sum_f32<K>::value) {
        float mf[K::NM > 0 ? K::NM : 1];
        for (int a = 0; a < K::NM; a++) mf[a] = (float)mn[a];
        for (int c = 0; c < n; c += 32) {
            float fb[K::NS > 0 ? K::NS : 1];
            for (int a = 0; a < K::NS; a++) fb[a] = 0.0f;
            const int e = n < c + 32 ? n : c + 32;
            for (int jt = c; jt < e; jt++) k.pair(s, i, src + (size_t)jt * K::NSRC, jbase + jt, fb, mf);
            for (int a = 0; a < K::NS; a++) blk[a] += (double)fb[a];
        }
        for (int a = 0; a < K::NM; a++) mn[a] = n2_fmin(mn[a], (double)mf[a]);
    } else {
        for (int jt = 0; jt < n; jt++) k.pair(s, i, src + (size_t)jt * K::NSRC, jbase + jt, blk, mn);
    }
}

// pair() of sink i with n staged SoA sources (tile[f * GROUP + b0 + jt], compile-time GROUP stride -> constant LDS offsets!)
template <int NSRC, int GROUP, class K>
KOKKOS_INLINE_FUNCTION void n2_pairs_soa(const K& k, const typename K::Sink& s, int i, const double* __restrict__ tp,
                                         int b0, int jbase, int n, double* blk, double* mn) {
    constexpr int NSRC_A = NSRC > 0 ? NSRC : 1;
    if constexpr (sum_f32<K>::value) {
        float mf[K::NM > 0 ? K::NM : 1];
        for (int a = 0; a < K::NM; a++) mf[a] = (float)mn[a];
        for (int c = 0; c < n; c += 32) {
            float fb[K::NS > 0 ? K::NS : 1];
            for (int a = 0; a < K::NS; a++) fb[a] = 0.0f;
            const int e = n < c + 32 ? n : c + 32;
            for (int jt = c; jt < e; jt++) {
                double sr[NSRC_A];
                const int idx = b0 + jt;
                for (int f = 0; f < NSRC; f++) sr[f] = tp[f * GROUP + idx];
                k.pair(s, i, sr, jbase + jt, fb, mf);
            }
            for (int a = 0; a < K::NS; a++) blk[a] += (double)fb[a];
        }
        for (int a = 0; a < K::NM; a++) mn[a] = n2_fmin(mn[a], (double)mf[a]);
    } else {
        for (int jt = 0; jt < n; jt++) {
            double sr[NSRC_A];
            const int idx = b0 + jt;
            for (int f = 0; f < NSRC; f++) sr[f] = tp[f * GROUP + idx];
            k.pair(s, i, sr, jbase + jt, blk, mn);
        }
    }
}

namespace n2_detail {
// One team: TS / R threads, TS / (R P) sinks, P threads per sink. Sources are staged in SoA LDS layout
// (tile[f * GROUP + u], compile-time GROUP stride) to eliminate LDS store bank conflicts and enable 1-cycle
// warp-broadcast reads. Each sink accumulates plain sums over TS sources and Kahan-adds tile sums in exact
// tile order -> strict 0-ULP bit-identical for every (P, R).
template <int TS, int P, int R, class K>
void run_tiled(const char* name, int i0, int ni, int j0, int nj, const K& k) {
    constexpr int NS = K::NS, NM = K::NM, NSRC = K::NSRC;
    constexpr int NSa = NS > 0 ? NS : 1, NMa = NM > 0 ? NM : 1, NSRC_A = NSRC > 0 ? NSRC : 1;
    constexpr int TT = TS / R;                // threads per team
    constexpr int S = TT / P;                 // sinks per team
    constexpr int GROUP = P * TS;             // sources staged per step
    static_assert(TS % R == 0 && TT % P == 0, "team shape");
    static_assert((P == 1 && R == 1) || TS >= N2_KAHAN_BLOCK, "P, R > 1 need tiles that are whole Kahan blocks");
    using team_policy = Kokkos::TeamPolicy<>;
    using member_type = typename team_policy::member_type;
    using scratch_space = Kokkos::DefaultExecutionSpace::scratch_memory_space;
    constexpr int XCH = P > 1 ? (P - 1) * S * (NS + NM) : 0;   // tile sums / minima handed to the first thread
    const size_t scratch = (size_t)std::max(GROUP * NSRC, XCH) * sizeof(double);
    const int iblocks = (ni + S - 1) / S;
    const int nchunk = nj > 0 ? n2_detail::chunk_count(n2_detail::set_size(ni), nj, TS) : 1;
    const int chunk = nchunk > 1 ? ((nj + nchunk - 1) / nchunk + TS - 1) / TS * TS : nj;
    const int nc = nchunk > 1 ? (nj + chunk - 1) / chunk : 1;
    constexpr int STRIDE = 2 * NS + NM;   // per sink and chunk: sums, compensations, minima

    double* part = nullptr;
    if (nc > 1) {
        auto& buf = n2_detail::partial_buffer();
        size_t need = (size_t)nc * ni * STRIDE;
        if (buf.extent(0) < need) Kokkos::realloc(buf, need);
        part = buf.data();
    }

    Kokkos::parallel_for(name,
        team_policy(iblocks * nc, TT).set_scratch_size(0, Kokkos::PerTeam(scratch)),
        KOKKOS_LAMBDA(const member_type& team) {
            const int q = team.league_rank() / iblocks;          // source chunk
            const int ib = team.league_rank() - q * iblocks;
            const int t = team.team_rank();
            const int p = P > 1 ? t / S : 0;                     // tile of the group taken by this thread
            const int ii = ib * S + (P > 1 ? t - p * S : t);
            const int i = i0 + ii;
            const bool active = ii < ni;
            const int c0 = j0 + q * chunk, c1 = Kokkos::min(j0 + nj, c0 + chunk);
            Kokkos::View<double*, scratch_space, Kokkos::MemoryUnmanaged> tile(team.team_scratch(0),
                                                                               scratch / sizeof(double));
            double* __restrict__ tp = tile.data();

            typename K::Sink s{};
            if (active) s = k.sink(i);
            double sum[NSa], comp[NSa], blk[NSa], mn[NMa];
            for (int a = 0; a < NSa; a++) sum[a] = comp[a] = blk[a] = 0.0;
            for (int a = 0; a < NMa; a++) mn[a] = 1e30;
            int in_block = 0;
            (void)in_block;

            for (int g0 = c0; g0 < c1; g0 += GROUP) {
                const int ng = Kokkos::min(GROUP, c1 - g0);
                if (TS >= 64) {
                    for (int u = t; u < ng; u += TT) {
                        double tmp[NSRC_A];
                        k.source(g0 + u, tmp);
                        for (int f = 0; f < NSRC; f++) tp[f * GROUP + u] = tmp[f];
                    }
                } else {
                    for (int u = t; u < ng; u += TT) k.source(g0 + u, tp + (size_t)u * NSRC);
                }
                team.team_barrier();
                const int b0 = p * TS, n = Kokkos::min(TS, ng - b0);   // this thread's tile of the group
                if (active && n > 0) {
                    if (TS >= 64) {
                        n2_pairs_soa<NSRC, GROUP>(k, s, i, tp, b0, g0 + b0, n, blk, mn);
                    } else {
                        n2_pairs(k, s, i, tp + (size_t)b0 * NSRC, g0 + b0, n, blk, mn);
                    }
                    if (P == 1) {   // not constexpr-if: nvcc extended lambdas cannot first-capture there
                        in_block += n;
                        if (in_block >= N2_KAHAN_BLOCK || g0 + n >= c1) {
                            for (int a = 0; a < NS; a++) { kahan_add(sum[a], comp[a], blk[a]); blk[a] = 0.0; }
                            in_block = 0;
                        }
                    }
                }
                team.team_barrier();
                if (P > 1) {
                    const int ntile = (ng + TS - 1) / TS;        // tiles in this group (the last may be partial)
                    if (p > 0 && active && p < ntile) {
                        double* o = tp + ((size_t)(p - 1) * S + (t - p * S)) * (NS + NM);
                        for (int a = 0; a < NS; a++) o[a] = blk[a];
                        for (int a = 0; a < NM; a++) o[NS + a] = mn[a];
                    }
                    team.team_barrier();
                    if (p == 0 && active) {
                        for (int a = 0; a < NS; a++) { kahan_add(sum[a], comp[a], blk[a]); blk[a] = 0.0; }
                        for (int r = 1; r < ntile; r++) {
                            const double* o = tp + ((size_t)(r - 1) * S + t) * (NS + NM);
                            for (int a = 0; a < NS; a++) kahan_add(sum[a], comp[a], o[a]);
                            for (int a = 0; a < NM; a++) mn[a] = Kokkos::fmin(mn[a], o[NS + a]);
                        }
                    }
                    if (p > 0) for (int a = 0; a < NS; a++) blk[a] = 0.0;
                    team.team_barrier();
                }
            }
            if (!active || p > 0) return;
            if (nc == 1) {
                double out[NSa];
                for (int a = 0; a < NS; a++) out[a] = sum[a] - comp[a];
                k.finish(i, s, out, mn);
            } else {
                double* pq = part + ((size_t)q * ni + ii) * STRIDE;
                for (int a = 0; a < NS; a++) { pq[a] = sum[a]; pq[NS + a] = comp[a]; }
                for (int a = 0; a < NM; a++) pq[2 * NS + a] = mn[a];
            }
        });

    if (nc > 1) {
        Kokkos::parallel_for("n2_reduce_chunks", ni, KOKKOS_LAMBDA(int ii) {
            const int i = i0 + ii;
            double sum[NSa], comp[NSa], mn[NMa];
            for (int a = 0; a < NSa; a++) sum[a] = comp[a] = 0.0;
            for (int a = 0; a < NMa; a++) mn[a] = 1e30;
            for (int q = 0; q < nc; q++) {
                const double* pq = part + ((size_t)q * ni + ii) * STRIDE;
                for (int a = 0; a < NS; a++) {
                    kahan_add(sum[a], comp[a], pq[a]);
                    kahan_add(sum[a], comp[a], -pq[NS + a]);   // a chunk's value is its sum minus its compensation
                }
                for (int a = 0; a < NM; a++) mn[a] = Kokkos::fmin(mn[a], pq[2 * NS + a]);
            }
            double out[NSa];
            for (int a = 0; a < NS; a++) out[a] = sum[a] - comp[a];
            k.finish(i, k.sink(i), out, mn);
        });
    }
}

// Team shape (P threads per sink, team of TS / R threads) of run_tiled. Results do not depend on it.
// NBODY_N2_P = 1, 2, 4 and NBODY_N2_R = 1, 2 force the shape (where it is instantiated and fits).
template <class K, class = void> struct fill_only : std::false_type {};
template <class K> struct fill_only<K, std::void_t<decltype(K::FILL_ONLY)>> : std::bool_constant<K::FILL_ONLY> {};

struct TeamShape { int P, R; };
inline TeamShape team_shape(long long teams, int TS, int nsrc, int ns_nm, bool fill_only_kernel) {
    static const int fp = std::getenv("NBODY_N2_P") ? std::atoi(std::getenv("NBODY_N2_P")) : 0;
    static const int fr = std::getenv("NBODY_N2_R") ? std::atoi(std::getenv("NBODY_N2_R")) : 0;
    if (ns_nm == 0) return {1, 1};   // append-only kernels (NgbK, EdgeK) keep one thread per sink
    auto fits = [&](int P) { return (size_t)P * TS * nsrc * sizeof(double) <= 45 * 1024; };   // CUDA: 47088 bytes usable of 48 KB
    TeamShape t;
    const double sms = Kokkos::DefaultExecutionSpace().concurrency() / 2048.0;
    if (fill_only_kernel) {
        t = {(teams < 1.5 * sms && fits(2)) ? 2 : 1, TS >= 256 ? 2 : 1};
    } else {
        t = {fits(4) ? 4 : fits(2) ? 2 : 1, 1};
    }
    if ((fp == 1 || fp == 2 || fp == 4) && fits(fp)) t.P = fp;
    if (fr == 1 || fr == 2) t.R = fr;
    return t;
}

template <int TS, class K>
void run_tiled_p(const char* name, int i0, int ni, int j0, int nj, const K& k) {
    const int nchunk = nj > 0 ? chunk_count(set_size(ni), nj, TS) : 1;
    const int chunk = nchunk > 1 ? ((nj + nchunk - 1) / nchunk + TS - 1) / TS * TS : nj;
    const int nc = nchunk > 1 ? (nj + chunk - 1) / chunk : 1;
    const long long teams = (long long)((ni + TS - 1) / TS) * nc;
    const TeamShape t = team_shape(teams, TS, K::NSRC, K::NS + K::NM, fill_only<K>::value);
    if constexpr (fill_only<K>::value) {   // instantiated shapes: (P, R) = (1, 1), (1, 2), (2, 2)
        if (t.R == 1) run_tiled<TS, 1, 1>(name, i0, ni, j0, nj, k);
        else if (t.P >= 2) run_tiled<TS, 2, 2>(name, i0, ni, j0, nj, k);
        else run_tiled<TS, 1, 2>(name, i0, ni, j0, nj, k);
    } else {                               // (1, 1), (2, 1), (4, 1)
        if (t.P == 4) run_tiled<TS, 4, 1>(name, i0, ni, j0, nj, k);
        else if (t.P == 2) run_tiled<TS, 2, 1>(name, i0, ni, j0, nj, k);
        else run_tiled<TS, 1, 1>(name, i0, ni, j0, nj, k);
    }
}
}  // namespace n2_detail

namespace n2_detail {
inline Kokkos::View<double*>& source_buffer() {
    static Kokkos::View<double*> buf("n2_sources", 0);
    static bool hook = (Kokkos::push_finalize_hook([] { buf = Kokkos::View<double*>(); }), true);
    (void)hook;
    return buf;
}

// Host backends: the sources are packed once per call, then one thread per sink takes them in order, one pair per
// n2_pairs call and Kahan blocks of N2_KAHAN_BLOCK, as run_tiled<1, 1, 1> (bit-identical) without its per-pair repacking
// of the source and two team barriers per source
template <class K>
void run_host_packed(const char* name, int i0, int ni, int j0, int nj, const K& k) {
    constexpr int NSRC = K::NSRC > 0 ? K::NSRC : 1, NSa = K::NS > 0 ? K::NS : 1, NMa = K::NM > 0 ? K::NM : 1;
    auto& buf = source_buffer();
    if (buf.extent(0) < (size_t)nj * NSRC) Kokkos::realloc(buf, (size_t)nj * NSRC);
    double* src = buf.data();
    Kokkos::parallel_for("n2_pack_sources", nj, KOKKOS_LAMBDA(int jj) { k.source(j0 + jj, src + (size_t)jj * NSRC); });
    Kokkos::parallel_for(name, ni, KOKKOS_LAMBDA(int ii) {
        const int i = i0 + ii;
        typename K::Sink s = k.sink(i);
        double sum[NSa], comp[NSa], blk[NSa], mn[NMa];
        for (int a = 0; a < NSa; a++) sum[a] = comp[a] = blk[a] = 0.0;
        for (int a = 0; a < NMa; a++) mn[a] = 1e30;
        int in_block = 0;
        for (int jj = 0; jj < nj; jj++) {
            n2_pairs(k, s, i, src + (size_t)jj * NSRC, j0 + jj, 1, blk, mn);
            if (++in_block >= N2_KAHAN_BLOCK || jj == nj - 1) {
                for (int a = 0; a < K::NS; a++) { kahan_add(sum[a], comp[a], blk[a]); blk[a] = 0.0; }
                in_block = 0;
            }
        }
        double out[NSa];
        for (int a = 0; a < K::NS; a++) out[a] = sum[a] - comp[a];
        k.finish(i, s, out, mn);
    });
}
}  // namespace n2_detail

template <class K>
void run_n2(const char* name, int i0, int ni, int j0, int nj, const K& k) {
    if (ni <= 0) return;
    // Tiny set where the host reads device memory, or a host subtree (host_exec.h): host loops, same accumulation as
    // the kernel
    const bool on_host = host_exec() ||
        (kHostAccessibleDevice && (long long)n2_detail::set_size(ni) * nj <= n2_host_max());
    {
        if (on_host) {
            constexpr int NSa = K::NS > 0 ? K::NS : 1, NMa = K::NM > 0 ? K::NM : 1;
            if (!host_exec()) Kokkos::fence("n2_driver.h:160");
            double src[K::NSRC > 0 ? K::NSRC : 1];
            for (int ii = 0; ii < ni; ii++) {
                const int i = i0 + ii;
                typename K::Sink s = k.sink(i);
                double sum[NSa], comp[NSa], blk[NSa], mn[NMa];
                for (int a = 0; a < NSa; a++) sum[a] = comp[a] = blk[a] = 0.0;
                for (int a = 0; a < NMa; a++) mn[a] = 1e30;
                int in_block = 0;
                for (int jj = 0; jj < nj; jj++) {
                    k.source(j0 + jj, src);
                    n2_pairs(k, s, i, src, j0 + jj, 1, blk, mn);
                    if (++in_block >= N2_KAHAN_BLOCK || jj == nj - 1) {
                        for (int a = 0; a < K::NS; a++) { kahan_add(sum[a], comp[a], blk[a]); blk[a] = 0.0; }
                        in_block = 0;
                    }
                }
                double out[NSa];
                for (int a = 0; a < K::NS; a++) out[a] = sum[a] - comp[a];
                k.finish(i, s, out, mn);
            }
            return;
        }
    }
    // 256-thread tiles once the sinks alone fill the GPU (+5-10 % at 0.25-0.5M in tools/hip_bench), 128 otherwise,
    // where the source split matters more
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    static const int big_tile_min = std::getenv("NBODY_TILE256_MIN") ? std::atoi(std::getenv("NBODY_TILE256_MIN")) : 131072;
    if (n2_detail::set_size(ni) >= big_tile_min) { n2_detail::run_tiled_p<256>(name, i0, ni, j0, nj, k); return; }
    n2_detail::run_tiled_p<TILE_SIZE>(name, i0, ni, j0, nj, k);
#else
    // run_host_packed (5d91e1f) changes the FMA contraction of the pair expressions against the tree search of dt_tree.h
    // (1-3 ulp in dt, ctest tree_dt_*: the tree search must be bit-identical), so the host path stays run_tiled<1, 1, 1>
    n2_detail::run_tiled<TILE_SIZE, 1, 1>(name, i0, ni, j0, nj, k);
#endif
}
