#include "small_for.h"
#include "lean_sync.h"
#include "integrator_internal.h"
#include "forces.h"
#include "constants.h"
#include "mpi_comm.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
#include "diagnostics.h"
#include "stellar_cache.h"
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef ENABLE_COLLISIONAL
// NBODY_SLOW0_STATS (diagnostics, AUDIT G row 1a): sets of <= 4 particles in which every particle is fast, so the
// recursion halves the pivot without a slow set. Per (size, distinct subsystems, singles): how often, and in how many
// of them every particle (pert_all) or at least one (pert_any) had a step >= the pivot before subsystem_timesteps
// (shared + perturbation step), i.e. the subsystem step drove the set down. Printed by rank 0 at the end of the run.
namespace {
struct Slow0Stats {
    bool on = std::getenv("NBODY_SLOW0_STATS") != nullptr;
    Kokkos::View<double*> dt_pre{"slow0_dt_pre", 0};   // by particle id: dt_adapt before subsystem_timesteps
    struct Row { long long calls = 0, pert_all = 0, pert_any = 0; };
    std::map<std::tuple<int, int, int>, Row> rows;
    // Pairs of two singles: bound or not, semi-major axis bins (AU), distinct pairs (by pid)
    long long pair_unbound = 0;
    std::map<int, long long> pair_abin;   // upper edge in AU -> calls
    std::set<std::pair<int, int>> pair_ids;
    std::map<int, long long> pair_rbin;   // separation / r_ngb bin -> calls
    void print() const {
        if (!on || MPIComm::rank() != 0) return;
        std::printf("SLOW0_STATS: size subsystems singles | calls pert_all pert_any%s\n", rows.empty() ? " (none)" : "");
        for (const auto& kv : rows)
            std::printf("SLOW0_STATS: %d %d %d | %lld %lld %lld\n", std::get<0>(kv.first), std::get<1>(kv.first),
                        std::get<2>(kv.first), kv.second.calls, kv.second.pert_all, kv.second.pert_any);
        std::printf("SLOW0_PAIRS: two-single sets: distinct pairs %zu, unbound calls %lld\n", pair_ids.size(), pair_unbound);
        for (const auto& kv : pair_abin) std::printf("SLOW0_PAIRS: bound a < %d AU: %lld calls\n", kv.first, kv.second);
        for (const auto& kv : pair_rbin) std::printf("SLOW0_PAIRS: separation < %d r_ngb: %lld calls\n", kv.first, kv.second);
        std::fflush(stdout);
    }
    void record_pre(const Particles& p, int start, int count) {
        if (!on || count <= 0) return;
        auto pid = p.particle_id;
        int maxpid = 0;
        Kokkos::parallel_reduce("slow0_maxpid", count, KOKKOS_LAMBDA(int ii, int& m) {
            if (pid(start + ii) > m) m = pid(start + ii);
        }, Kokkos::Max<int>(maxpid));
        if ((int)dt_pre.extent(0) <= maxpid) Kokkos::resize(dt_pre, 2 * (maxpid + 1));
        auto pre = dt_pre;
        auto dt = p.dt_adapt;
        Kokkos::parallel_for("slow0_pre", count, KOKKOS_LAMBDA(int ii) { pre(pid(start + ii)) = dt(start + ii); });
    }
    void record_set(const Particles& p, int start, int count, double pivot, double G) {
        if (!on || count > 4) return;
        auto r = Kokkos::make_pair(start, start + count);
        auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.particle_id, r));
        auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.subsystem_id, r));
        std::set<int> subs;
        int singles = 0, slow_pre = 0;
        for (int k = 0; k < count; k++) {
            if (hs(k) >= 0) subs.insert(hs(k)); else singles++;
            if (hp(k) < (int)dt_pre.extent(0)) {
                double v = 0;
                Kokkos::deep_copy(v, Kokkos::subview(dt_pre, hp(k)));
                if (v >= pivot) slow_pre++;
            }
        }
        if (count == 2 && singles == 2) {
            auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.x, r));
            auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.y, r));
            auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.z, r));
            auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.vx, r));
            auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.vy, r));
            auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.vz, r));
            auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.mass, r));
            const double dx = hx(1) - hx(0), dy = hy(1) - hy(0), dz = hz(1) - hz(0);
            const double dvx = hvx(1) - hvx(0), dvy = hvy(1) - hvy(0), dvz = hvz(1) - hvz(0);
            const double rr = std::sqrt(dx * dx + dy * dy + dz * dz), v2 = dvx * dvx + dvy * dvy + dvz * dvz;
            const double mu = G * (hm(0) + hm(1));
            const double beta = 2.0 * mu / rr - v2;   // 1 / a * mu
            pair_ids.insert({std::min(hp(0), hp(1)), std::max(hp(0), hp(1))});
            const int rb[] = {1, 2, 5, 10, 100, 1000000};
            for (int e : rb) if (rr < e * g_collisional.r_ngb) { pair_rbin[e]++; break; }
            if (!(beta > 0.0)) pair_unbound++;
            else {
                const double a_au = mu / beta / AU_TO_PC;
                const int ab[] = {206, 500, 1000, 2000, 5000, 1000000000};
                for (int e : ab) if (a_au < e) { pair_abin[e]++; break; }
            }
        }
        Row& row = rows[std::make_tuple(count, (int)subs.size(), singles)];
        row.calls++;
        if (slow_pre == count) row.pert_all++;
        if (slow_pre > 0) row.pert_any++;
    }
};
Slow0Stats& slow0() {
    static Slow0Stats* s = nullptr;
    if (!s) {
        s = new Slow0Stats();
        Kokkos::push_finalize_hook([] { s->print(); delete s; s = nullptr; });
    }
    return *s;
}
}  // namespace

void slow0_record_pre(const Particles& p, int start, int count) { slow0().record_pre(p, start, count); }
void slow0_record_set(const Particles& p, int start, int count, double pivot, double G) {
    slow0().record_set(p, start, count, pivot, G);
}
#endif

#ifdef ENABLE_COLLISIONAL
// NBODY_CHECK_SUBSYS=1: every subsystem this call owns must be advanced exactly once, over the full dt, by
// one of the paths (secular binary, secular triple, LogH).
bool SubsysAdvanceCheck::enabled() {
    static const bool e = [] { const char* v = std::getenv("NBODY_CHECK_SUBSYS"); return v && v[0] && v[0] != '0'; }();
    return e;
}
void SubsysAdvanceCheck::begin(int n_active, double dt_) {
    on = enabled();
    if (!on) return;
    dt = dt_;
    owned.clear();
    n_adv.assign(n_active, 0);
    t_adv.assign(n_active, 0.0);
    path.assign(n_active, "none");
}
void SubsysAdvanceCheck::verify(int start, int count) const {
    if (!on) return;
    // GBS lands on the end time to a relative 1e-4 (NBODY_GBS_TTOL); anything further off is a partial advance
    const double tol = 1e-3 * std::fabs(dt);
    for (int s : owned) {
        if (n_adv[s] == 1 && std::fabs(t_adv[s] - dt) <= tol) continue;
        const auto& sub = g_subsystem_mgr.active[s];
        std::fprintf(stderr,
            "NBODY_CHECK_SUBSYS: subsystem %d (n_bodies=%d, type=%d, is_secular=%d, pids", s, sub.n_bodies,
            (int)sub.type, (int)sub.is_secular);
        for (int pid : sub.particle_ids) std::fprintf(stderr, " %d", pid);
        std::fprintf(stderr, ") advanced %d times over %.6e of dt=%.6e (last path: %s) in range [%d,%d)\n",
                     n_adv[s], t_adv[s], dt, path[s], start, start + count);
        std::fflush(stderr);
        std::abort();
    }
}

void hhs_debug_dt_logs(const Particles& p, int start, int count, int depth, double pivot_dt, double G) {
        // NBODY_DUMP_DT=n (debug): pid, dt_adapt, grad_mag, ax of the set after the time-step criteria, first n calls
        {
            static int dump_calls = 0;
            static const int dump_max = std::getenv("NBODY_DUMP_DT") ? std::atoi(std::getenv("NBODY_DUMP_DT")) : 0;
            if (dump_max > 0 && dump_calls < dump_max && MPIComm::rank() == 0) {
                auto r = Kokkos::make_pair(start, start + count);
                auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.particle_id, r));
                auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.dt_adapt, r));
                auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.grad_mag, r));
                auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p.ax, r));
                char fn[64]; std::snprintf(fn, sizeof fn, "dtdump_%05d.txt", dump_calls);
                if (FILE* f = std::fopen(fn, "w")) {
                    for (int k = 0; k < count; k++) std::fprintf(f, "%d %a %a %a\n", hp(k), hd(k), hg(k), ha(k));
                    std::fclose(f);
                }
            }
            if (dump_calls < dump_max) dump_calls++;   // no int overflow on a stalled step
        }
        // NBODY_DEEP_LOG=d (debug), at depth 0: every particle with dt below the depth-d pivot and its 4 nearest
        // neighbours (pid, mass, subsystem id, separation, relative speed): the pairs that set the level-0 steps
        {
            static const int deep_log0 = std::getenv("NBODY_DEEP_LOG") ? std::atoi(std::getenv("NBODY_DEEP_LOG")) : 0;
            if (deep_log0 > 0 && depth == 0 && MPIComm::rank() == 0) {
                const double thr = pivot_dt / std::ldexp(1.0, deep_log0);
                auto r = Kokkos::make_pair(start, start + count);
                auto cp = [&](auto v) { return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, r)); };
                auto hd = cp(p.dt_adapt);
                std::vector<int> low;
                for (int k = 0; k < count && low.size() < 10; k++) if (hd(k) < thr) low.push_back(k);
                if (!low.empty()) {
                    auto hp = cp(p.particle_id); auto hm = cp(p.mass);
                    auto hx = cp(p.x); auto hy = cp(p.y); auto hz = cp(p.z);
                    auto hvx = cp(p.vx); auto hvy = cp(p.vy); auto hvz = cp(p.vz);
#ifdef ENABLE_COLLISIONAL
                    auto hs = cp(p.subsystem_id);
#endif
                    for (int k : low) {
                        std::vector<std::pair<double, int>> nb;
                        for (int j = 0; j < count; j++) {
                            if (j == k) continue;
                            const double dx = hx(j) - hx(k), dy = hy(j) - hy(k), dz = hz(j) - hz(k);
                            nb.push_back({dx*dx + dy*dy + dz*dz, j});
                        }
                        std::partial_sort(nb.begin(), nb.begin() + std::min<size_t>(4, nb.size()), nb.end());
                        int sk = -1;
#ifdef ENABLE_COLLISIONAL
                        sk = hs(k);
#endif
                        std::printf("DEEP0 pid %d m %.4g dt %.3e Myr sid %d:", hp(k), hm(k), hd(k) * TIME_UNIT_MYR, sk);
                        for (size_t q = 0; q < std::min<size_t>(4, nb.size()); q++) {
                            const int j = nb[q].second;
                            const double ux = hvx(j) - hvx(k), uy = hvy(j) - hvy(k), uz = hvz(j) - hvz(k);
                            int sj = -1;
#ifdef ENABLE_COLLISIONAL
                            sj = hs(j);
#endif
                            std::printf(" | pid %d m %.4g sid %d dt %.3e r %.3e v %.3e", hp(j), hm(j), sj,
                                        hd(j) * TIME_UNIT_MYR, std::sqrt(nb[q].first), std::sqrt(ux*ux + uy*uy + uz*uz));
                        }
                        std::printf("\n");
                    }
                    std::fflush(stdout);
                }
            }
        }
        // NBODY_DEEP_LOG=d (debug): the first 4 sets at each depth >= d (count <= 32): members with mass, dt, subsystem
        // id, and every pair's separation, relative speed and two-body energy (what keeps the set this deep)
        {
            static const int deep_log = std::getenv("NBODY_DEEP_LOG") ? std::atoi(std::getenv("NBODY_DEEP_LOG")) : 0;
            static int deep_seen[64] = {};
            if (deep_log > 0 && depth >= deep_log && depth < 64 && count <= 32 && deep_seen[depth] < 4 &&
                MPIComm::rank() == 0) {
                deep_seen[depth]++;
                auto r = Kokkos::make_pair(start, start + count);
                auto cp = [&](auto v) { return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, r)); };
                auto hp = cp(p.particle_id); auto hd = cp(p.dt_adapt); auto hm = cp(p.mass); auto hl = cp(p.dt_level0);
                auto hx = cp(p.x); auto hy = cp(p.y); auto hz = cp(p.z);
                auto hvx = cp(p.vx); auto hvy = cp(p.vy); auto hvz = cp(p.vz);
#ifdef ENABLE_COLLISIONAL
                auto hs = cp(p.subsystem_id);
#endif
                std::printf("DEEP depth %d pivot %.3e Myr count %d\n", depth, pivot_dt * TIME_UNIT_MYR, count);
                for (int k = 0; k < count; k++) {
                    int sid = -1;
#ifdef ENABLE_COLLISIONAL
                    sid = hs(k);
#endif
                    std::printf("DEEP   pid %d m %.4g dt %.3e dt_level0 %.3e Myr sid %d x %.9e %.9e %.9e\n", hp(k), hm(k),
                                hd(k) * TIME_UNIT_MYR, hl(k) * TIME_UNIT_MYR, sid, hx(k), hy(k), hz(k));
                }
                for (int a = 0; a < count; a++)
                    for (int c = a + 1; c < count; c++) {
                        const double dx = hx(c) - hx(a), dy = hy(c) - hy(a), dz = hz(c) - hz(a);
                        const double ux = hvx(c) - hvx(a), uy = hvy(c) - hvy(a), uz = hvz(c) - hvz(a);
                        const double rr = std::sqrt(dx*dx + dy*dy + dz*dz), vv = std::sqrt(ux*ux + uy*uy + uz*uz);
                        const double eps = 0.5 * vv * vv - G * (hm(a) + hm(c)) / rr;
                        std::printf("DEEP   pair %d-%d r %.3e pc v %.3e km/s eps %.3e a %.3e pc\n", hp(a), hp(c), rr, vv,
                                    eps, eps < 0.0 ? -G * (hm(a) + hm(c)) / (2.0 * eps) : 0.0);
                    }
                std::fflush(stdout);
            }
        }
}
#endif

// NBODY_ELEDGER=1 (debug, one rank, no MPI distribution): an energy ledger of the HHS recursion. A call integrates
// only the Hamiltonian of its own set [start, start + count) (everything outside acts through the parent's kicks), so
// E_set(after) + books(after) - E_set(before) - books(before) is the integration error made inside the call; minus
// the errors of its child calls, the error made at its own level (its slow/fast split, kicks, subsystem coupling).
// After the root call the step's error and the calls with the largest own errors (depth, set size, pivot, ids of
// sets of up to 32) are printed as ELEDGER lines, in units of |E0| (E_REF). Costs O(count^2) per call: replays only.
namespace {
struct EnergyLedger {
    // type: the branch the call took (NBODY_ELEDGER call types; set by hhs_fsi_recursive_impl through ledger_type)
    struct Frame { double child = 0.0; bool valid = true; int type = 0; };
    struct Rec { int depth = 0, n = 0; double pivot = 0.0, own = 0.0, total = 0.0; std::vector<int> pids; };
    std::vector<Frame> stack;
    std::vector<Rec> top;   // largest |own| first
    double root = 0.0, sum_own = 0.0, eref = 0.0;
    int calls = 0;
    // budget diagnostics: own errors and subsystem-advance residues per depth (frame depth), per-class internal
    // energy changes of the advances, book deltas made inside the advances
    static constexpr int MD = 40;
    double depth_own[MD] = {}, depth_adv[MD] = {};
    int depth_calls[MD] = {};
    double adv_unattr = 0.0;   // advances whose subsystem list changed (not attributed per class)
    // own errors per call type (0 other/early return, 1 min-dt FSI, 2 all slow, 3 all fast, 4 slow + fast
    // (FROST Algorithm 3), 5 one subsystem, 6 HHS_CC, 7 host subtree) and |own| per depth (signed sums cancel)
    static constexpr int NT = 8;
    double type_own[NT] = {}, type_abs[NT] = {}, depth_abs[MD] = {};
    int type_calls[NT] = {};
    double fmm_d0_own = 0.0, fmm_d0_abs = 0.0;
    int fmm_d0_calls = 0;
    // classes: 0 sec2 nonPN, 1 sec2 PN, 2 sec3, 3 LogH n2 nonPN, 4 LogH n3 nonPN, 5 LogH n4+ nonPN, 6 LogH PN (any n)
    static constexpr int NC = 7;
    double cls_dE[NC] = {}, cls_abs[NC] = {};
    long long cls_n[NC] = {};
    double bk_gw = 0.0, bk_pn = 0.0, bk_sd = 0.0, bk_merge = 0.0, bk_other = 0.0;
    // subsystem advances (advance_subsystems_in_range): change of the members' internal energy (T + U among the
    // members of each subsystem) minus the books' change, summed; the subsystems with the largest internal change
    double adv_unbooked = 0.0;
    struct SubRec { double dE = 0.0; int type = -1, n = 0; bool secular = false; std::vector<int> pids; };
    std::vector<SubRec> sub_top;
    void note_sub(SubRec r) {
        if (sub_top.size() >= 8 && std::fabs(r.dE) <= std::fabs(sub_top.back().dE)) return;
        sub_top.insert(std::upper_bound(sub_top.begin(), sub_top.end(), r, [](const SubRec& a, const SubRec& b) {
                           return std::fabs(a.dE) > std::fabs(b.dE); }), std::move(r));
        if (sub_top.size() > 8) sub_top.pop_back();
    }
    void note(Rec r) {
        sum_own += r.own;
        if (top.size() >= 12 && std::fabs(r.own) <= std::fabs(top.back().own)) return;
        top.insert(std::upper_bound(top.begin(), top.end(), r, [](const Rec& a, const Rec& b) {
                       return std::fabs(a.own) > std::fabs(b.own); }), std::move(r));
        if (top.size() > 12) top.pop_back();
    }
};
EnergyLedger g_ledger;

}  // namespace

void ledger_type(int t) { if (!g_ledger.stack.empty()) g_ledger.stack.back().type = t; }
bool ledger_has_active_frame() { return !g_ledger.stack.empty(); }

namespace {
// ---- FSI time-step experiments (debug; both unset: no-op, bit-identical) ------------------------------------------
// NBODY_DT_SCALE=<class>:<f>[,<class>:<f>...]: the final time step of the particles of a class (after every criterion
// and the subsystem adjustments, at every depth) times f, i.e. all criteria of that class with eta x f: attribution of
// the FSI error by intervention. Classes: all, bh (stellar type 14), sub (subsystem members), single (neither),
// deep<L> / shallow<L> (step below / at or above dt_max / 2^L before the scaling).
// NBODY_DT_ATTR=1 (one rank): at depth 0, which criterion set each particle's step (pair free-fall, pair fly-by,
// tidal sampling, gradient / v-a, subsystem adjustment, other) per level and class; DTATTR lines. The pair and
// tidal-sampling steps are recomputed in fp64 over all pairs (O(N^2) once per step).
struct DtScaleRule { int cls = 0; int lvl = 0; double f = 1.0; };   // cls: 0 all 1 bh 2 sub 3 single 4 deep 5 shallow
const std::vector<DtScaleRule>& dt_scale_rules() {
    static const std::vector<DtScaleRule> rules = [] {
        std::vector<DtScaleRule> r;
        const char* e = std::getenv("NBODY_DT_SCALE");
        if (!e || !*e) return r;
        std::string s(e);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t c = s.find(',', pos);
            std::string tok = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            pos = c == std::string::npos ? s.size() : c + 1;
            const size_t k = tok.find(':');
            if (k == std::string::npos) continue;
            const std::string name = tok.substr(0, k);
            DtScaleRule q;
            q.f = std::atof(tok.c_str() + k + 1);
            if (name == "all") q.cls = 0;
            else if (name == "bh") q.cls = 1;
            else if (name == "sub") q.cls = 2;
            else if (name == "single") q.cls = 3;
            else if (name.rfind("deep", 0) == 0) { q.cls = 4; q.lvl = std::atoi(name.c_str() + 4); }
            else if (name.rfind("shallow", 0) == 0) { q.cls = 5; q.lvl = std::atoi(name.c_str() + 7); }
            else { std::fprintf(stderr, "NBODY_DT_SCALE: unknown class %s\n", name.c_str()); std::abort(); }
            if (!(q.f > 0.0)) { std::fprintf(stderr, "NBODY_DT_SCALE: factor of %s\n", name.c_str()); std::abort(); }
            r.push_back(q);
            if (MPIComm::rank() == 0) std::printf("NBODY_DT_SCALE rule %s x %g\n", name.c_str(), q.f);
        }
        return r;
    }();
    return rules;
}
bool dt_attr_on() { static const bool on = std::getenv("NBODY_DT_ATTR") != nullptr; return on; }
}  // namespace

double g_dt_root = 0.0;   // pivot of the depth-0 call (dt_max) of the current step

void dt_scale_apply(Particles& p, int start, int count) {
    const auto& rules = dt_scale_rules();
    if (rules.empty() || count <= 0) return;
    auto dt_f = raw(p.dt_adapt);
    auto sid = raw(p.subsystem_id);
    auto st = raw(p.stellar_type);
    const bool coll = p.collisional;
    const double root = g_dt_root;
    for (const auto& q : rules) {
        const int cls = q.cls;
        const double f = q.f, thr = root > 0.0 ? std::ldexp(root, -q.lvl) : 0.0;
        small_for("dt_scale", count, KOKKOS_LAMBDA(int ii) {
            const int i = start + ii;
            const bool bh = coll && st(i) == 14, sub = coll && sid(i) >= 0;
            bool in = false;
            switch (cls) {
                case 0: in = true; break;
                case 1: in = bh; break;
                case 2: in = sub; break;
                case 3: in = !bh && !sub; break;
                case 4: in = dt_f(i) < thr; break;
                default: in = dt_f(i) >= thr; break;
            }
            if (in) dt_f(i) *= f;
        });
    }
}

// NBODY_DT_ATTR snapshots of dt_adapt at depth 0: after the pair kernels (kern) and before the subsystem adjustments
Kokkos::View<double*> g_dta_kern, g_dta_pre;
void dt_attr_snap(Particles& p, int start, int count, Kokkos::View<double*>& dst) {
    if (!dt_attr_on() || MPIComm::size() > 1 || host_exec()) return;
    static bool hook = (Kokkos::push_finalize_hook([] { g_dta_kern = {}; g_dta_pre = {}; }), true);
    (void)hook;
    if ((int)dst.extent(0) < start + count) dst = Kokkos::View<double*>("dt_attr_snap", p.N);
    Kokkos::deep_copy(Kokkos::subview(dst, Kokkos::make_pair(start, start + count)),
                      Kokkos::subview(p.dt_adapt, Kokkos::make_pair(start, start + count)));
}
void dt_attr_report(Particles& p, int start, int count, double G, double soft2) {
#ifdef ENABLE_COLLISIONAL
    if (!dt_attr_on() || MPIComm::size() > 1 || host_exec() || count <= 1) return;
    const int e = start + count;
    PairVelocities pv = pair_velocities(p, start, e);
    const double eff = g_collisional.eta_ff, efb = g_collisional.eta_fb;
    Kokkos::View<double*> mff("dta_ff", count), mfb("dta_fb", count), mtd("dta_td", count);
    Kokkos::View<int*> jff("dta_jff", count), jfb("dta_jfb", count);   // partner of the ff / fb minimum
    auto x = p.x, y = p.y, z = p.z, m = p.mass;
    auto sid = p.subsystem_id;
    RawView vx{pv.x}, vy{pv.y}, vz{pv.z};
    const bool has_k = pv.k != nullptr;
    RawView kk{pv.k}, kf{pv.kf};
    Kokkos::parallel_for("dt_attr_pairs", count, KOKKOS_LAMBDA(int ii) {
        const int i = start + ii;
        double bff = 1e300, bfb = 1e300, btd = 1e300;
        int aff = -1, afb = -1;
        const int si = sid(i);
        for (int j = start; j < e; j++) {
            if (j == i || (si >= 0 && sid(j) == si)) continue;
            const double dx = x(j) - x(i), dy = y(j) - y(i), dz = z(j) - z(i);
            const double dvx = vx(j) - vx(i), dvy = vy(j) - vy(i), dvz = vz(j) - vz(i);
            const double r2 = dx * dx + dy * dy + dz * dz + soft2;
            const double ir = 1.0 / Kokkos::sqrt(r2);
            double tff, tfb;
            symmetrized_timestep(r2, ir, dx, dy, dz, dvx, dvy, dvz, G, m(i) + m(j), eff, efb, tff, tfb);
            if (eff * tff < bff) { bff = eff * tff; aff = j; }
            if (efb * tfb < bfb) { bfb = efb * tfb; afb = j; }
            if (has_k)
                btd = Kokkos::fmin(btd, Kokkos::fmax(Kokkos::fmin(kk(i) / m(j), kk(j) / m(i)) * r2 * Kokkos::sqrt(r2),
                                                     Kokkos::fmax(kf(i), kf(j))));
        }
        mff(ii) = bff; mfb(ii) = bfb; mtd(ii) = btd; jff(ii) = aff; jfb(ii) = afb;
    });
    auto cp = [&](auto v) { return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v); };
    auto r = Kokkos::make_pair(start, e);
    auto hff = cp(mff), hfb = cp(mfb), htd = cp(mtd);
    auto hk = cp(Kokkos::subview(g_dta_kern, r)), hp = cp(Kokkos::subview(g_dta_pre, r)), hf = cp(Kokkos::subview(p.dt_adapt, r));
    auto hs = cp(Kokkos::subview(p.subsystem_id, r)), ht = cp(Kokkos::subview(p.stellar_type, r));
    // criteria: 0 ff, 1 fb, 2 tidal sampling, 3 gradient / v-a, 4 subsystem adjustment, 5 other (kernel step not
    // matched, e.g. tree path or jerk); classes 0 bh, 1 subsystem member, 2 single
    constexpr int NL = 48, NCR = 6;
    static long long cnt[NL][NCR][3];
    std::memset(cnt, 0, sizeof cnt);
    const double root = g_dt_root > 0.0 ? g_dt_root : 1.0;
    for (int k = 0; k < count; k++) {
        const double df = hf(k);
        int lvl = df >= root ? 0 : (int)std::ceil(std::log2(root / df) - 1e-12);
        lvl = std::min(std::max(lvl, 0), NL - 1);
        const int cl = ht(k) == 14 ? 0 : hs(k) >= 0 ? 1 : 2;
        int cr;
        if (df < hp(k) * (1.0 - 1e-12)) cr = 4;
        else if (hp(k) < hk(k) * (1.0 - 1e-12)) cr = 3;
        else {
            const double d = hk(k), c[3] = {hff(k), hfb(k), htd(k)};
            int b = 0;
            for (int q = 1; q < 3; q++) if (c[q] < c[b]) b = q;
            cr = std::fabs(c[b] - d) <= 1e-4 * d ? b : 5;
        }
        cnt[lvl][cr][cl]++;
    }
    // Subsystems above LOGH_MAX_BODIES (MSTAR groups): the member with the shortest step, the criterion, and the
    // partner of its ff / fb minimum (pid, its subsystem, separation, relative speed, masses)
#ifdef ENABLE_COLLISIONAL
    {
        auto hjff = cp(jff), hjfb = cp(jfb);
        auto hx = cp(Kokkos::subview(p.x, r)), hy = cp(Kokkos::subview(p.y, r)), hz = cp(Kokkos::subview(p.z, r));
        auto hvx = cp(Kokkos::subview(p.vx, r)), hvy = cp(Kokkos::subview(p.vy, r)), hvz = cp(Kokkos::subview(p.vz, r));
        auto hm = cp(Kokkos::subview(p.mass, r));
        auto hpid = cp(Kokkos::subview(p.particle_id, r));
        std::map<int, int> nmem, kmin;
        for (int k = 0; k < count; k++) {
            if (hs(k) < 0) continue;
            nmem[hs(k)]++;
            auto it = kmin.find(hs(k));
            if (it == kmin.end() || hp(k) < hp(it->second)) kmin[hs(k)] = k;
        }
        for (const auto& [s_id, k] : kmin) {
            if (nmem[s_id] <= LOGH_MAX_BODIES) continue;
            const bool usefb = hfb(k) < hff(k);
            const int j = (usefb ? hjfb(k) : hjff(k)) - start;
            double rr = 0, vv = 0;
            if (j >= 0 && j < count) {
                const double dx = hx(j) - hx(k), dy = hy(j) - hy(k), dz = hz(j) - hz(k);
                const double ux = hvx(j) - hvx(k), uy = hvy(j) - hvy(k), uz = hvz(j) - hvz(k);
                rr = std::sqrt(dx * dx + dy * dy + dz * dz); vv = std::sqrt(ux * ux + uy * uy + uz * uz);
            }
            std::printf("DTGRP step %d sid %d n %d dt_final %.3e dt_pre %.3e dt_kern %.3e ff %.3e fb %.3e tid %.3e "
                        "member pid %d m %.3g partner pid %d sid %d m %.3g r %.3e pc v %.3e km/s\n",
                        g_step_in_progress, s_id, nmem[s_id], hf(k) * TIME_UNIT_MYR, hp(k) * TIME_UNIT_MYR,
                        hk(k) * TIME_UNIT_MYR, hff(k) * TIME_UNIT_MYR, hfb(k) * TIME_UNIT_MYR, htd(k) * TIME_UNIT_MYR,
                        hpid(k), hm(k), j >= 0 && j < count ? hpid(j) : -1, j >= 0 && j < count ? hs(j) : -9,
                        j >= 0 && j < count ? hm(j) : 0.0, rr, vv);
        }
    }
#endif
    static const char* cn[NCR] = {"ff", "fb", "tid", "grad", "subadj", "other"};
    for (int l = 0; l < NL; l++) {
        long long n = 0;
        for (int c = 0; c < NCR; c++) n += cnt[l][c][0] + cnt[l][c][1] + cnt[l][c][2];
        if (n == 0) continue;
        std::printf("DTATTR step %d L%d n %lld (bh/sub/single):", g_step_in_progress, l, n);
        for (int c = 0; c < NCR; c++) std::printf(" %s %lld/%lld/%lld", cn[c], cnt[l][c][0], cnt[l][c][1], cnt[l][c][2]);
        std::printf("\n");
    }
    std::fflush(stdout);
#else
    (void)p; (void)start; (void)count; (void)G; (void)soft2;
#endif
}

// KE + PE of the particles [s, s + n) among themselves
double set_energy(const Particles& p, int s, int n, double G) {
    if (n <= 0) return 0.0;
    auto x = p.x, y = p.y, z = p.z, vx = p.vx, vy = p.vy, vz = p.vz, m = p.mass;
    const int e = s + n;
    if (host_exec()) {   // host subtree: device-typed views over host memory (raw pointers, as host_exec.h)
        const double *hx = x.data(), *hy = y.data(), *hz = z.data(), *hvx = vx.data(), *hvy = vy.data(),
                     *hvz = vz.data(), *hm = m.data();
        double tot = 0.0;
        for (int i = s; i < e; i++) {
            double t = 0.5 * hm[i] * (hvx[i] * hvx[i] + hvy[i] * hvy[i] + hvz[i] * hvz[i]);
            for (int j = i + 1; j < e; j++) {
                const double dx = hx[j] - hx[i], dy = hy[j] - hy[i], dz = hz[j] - hz[i];
                t -= G * hm[i] * hm[j] / std::sqrt(dx * dx + dy * dy + dz * dz);
            }
            tot += t;
        }
        return tot;
    }
    double tot = 0.0;
    Kokkos::parallel_reduce("ledger_energy", Kokkos::RangePolicy<>(s, e), KOKKOS_LAMBDA(int i, double& acc) {
        double t = 0.5 * m(i) * (vx(i) * vx(i) + vy(i) * vy(i) + vz(i) * vz(i));
        for (int j = i + 1; j < e; j++) {
            const double dx = x(j) - x(i), dy = y(j) - y(i), dz = z(j) - z(i);
            t -= G * m(i) * m(j) / Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
        }
        acc += t;
    }, tot);
    return tot;
}

#ifdef ENABLE_COLLISIONAL
namespace {
// T + U among the members of each subsystem fully inside [start, start + count), by subsystem position in active
std::vector<double> member_energies(const Particles& p, int start, int count, double G, std::vector<char>* pn_flag = nullptr) {
    const auto& subs = g_subsystem_mgr.active;
    std::vector<double> out(subs.size(), std::nan(""));
    g_subsystem_mgr.rebuild_pid_to_idx(p);
    const auto& p2i = g_subsystem_mgr.pid_to_idx();
    const int e = start + count;
    std::vector<double> hx, hy, hz, hvx, hvy, hvz, hm;
    auto get = [&](const auto& v, std::vector<double>& dst) {
        dst.resize(count);
        if (host_exec()) { std::copy(v.data() + start, v.data() + e, dst.begin()); return; }
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(start, e)));
        std::copy(h.data(), h.data() + count, dst.begin());
    };
    get(p.x, hx); get(p.y, hy); get(p.z, hz); get(p.vx, hvx); get(p.vy, hvy); get(p.vz, hvz); get(p.mass, hm);
    for (size_t s = 0; s < subs.size(); s++) {
        const int nb = (int)subs[s].particle_ids.size();   // MSTAR subsystems: more than LOGH_MAX_BODIES
        std::vector<int> idx(nb);
        bool in = nb >= 2;
        for (int b = 0; b < nb && in; b++) {
            const int pid = subs[s].particle_ids[b];
            const int i = (pid >= 0 && pid < (int)p2i.size()) ? p2i[pid] : -1;
            in = i >= start && i < e;
            idx[b] = i - start;
        }
        if (!in) continue;
        if (pn_flag) {
            if (pn_flag->size() != subs.size()) pn_flag->assign(subs.size(), 0);
            const bool pn_on = g_collisional.pn_order > 0 && g_collisional.c_code > 0.0;
            for (int b = 0; b < nb && pn_on; b++)
                if (g_collisional.pn_body(hm[idx[b]], StellarPropsCache::get().type_of(p, subs[s].particle_ids[b])))
                    (*pn_flag)[s] = 1;
        }
        double E = 0.0;
        for (int b = 0; b < nb; b++) {
            const int i = idx[b];
            E += 0.5 * hm[i] * (hvx[i] * hvx[i] + hvy[i] * hvy[i] + hvz[i] * hvz[i]);
            for (int c = b + 1; c < nb; c++) {
                const int j = idx[c];
                const double dx = hx[j] - hx[i], dy = hy[j] - hy[i], dz = hz[j] - hz[i];
                E -= G * hm[i] * hm[j] / std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
        out[s] = E;
    }
    return out;
}
}  // namespace

void ledger_advance_subsystems_in_range(Particles& p, int start, int count, double G, double dt) {
    const std::vector<Subsystem> before_subs = g_subsystem_mgr.active;
    std::vector<char> pnf(before_subs.size(), 0);
    const std::vector<double> e0 = member_energies(p, start, count, G, &pnf);
    const double b0 = g_energy_books.total_sink();
    const EnergyBookkeeping bk0 = g_energy_books;
    advance_subsystems_in_range_impl(p, start, count, G, dt);
    const double db = g_energy_books.total_sink() - b0;
    {
        const double er0 = g_ledger.eref > 0.0 ? g_ledger.eref : 1.0;
        const auto& b1 = g_energy_books;
        g_ledger.bk_gw += (b1.E_gw - bk0.E_gw) / er0; g_ledger.bk_pn += (b1.E_pn - bk0.E_pn) / er0;
        g_ledger.bk_sd += (b1.E_sd - bk0.E_sd) / er0; g_ledger.bk_merge += (b1.E_merge - bk0.E_merge) / er0;
        g_ledger.bk_other += ((b1.E_escape - bk0.E_escape) + (b1.E_sse - bk0.E_sse) + (b1.E_tidal - bk0.E_tidal)) / er0;
    }
    const double eref = g_ledger.eref > 0.0 ? g_ledger.eref : 1.0;
    // the same subsystems after the advance (by member list; the advance may reclassify, not regroup)
    const std::vector<double> e1 = member_energies(p, start, count, G);
    double dsum = 0.0;
    bool all = g_subsystem_mgr.active.size() == before_subs.size();
    for (size_t s = 0; s < before_subs.size() && all; s++) {
        if (std::isnan(e0[s])) continue;
        if (g_subsystem_mgr.active[s].particle_ids != before_subs[s].particle_ids || std::isnan(e1[s])) { all = false; break; }
        const double d = (e1[s] - e0[s]) / eref;
        dsum += d;
        EnergyLedger::SubRec r;
        r.dE = d; r.type = (int)before_subs[s].type; r.n = before_subs[s].n_bodies; r.secular = before_subs[s].is_secular;
        r.pids = before_subs[s].particle_ids;
        {
            const auto& sa = g_subsystem_mgr.active[s];   // classification after the advance (re-evaluated in it)
            const int nb = sa.n_bodies;
            int c;
            if (sa.is_secular && nb == 2) c = pnf[s] ? 1 : 0;
            else if (sa.is_secular && sa.type == SubsystemType::TRIPLE_STABLE) c = 2;
            else if (pnf[s]) c = 6;
            else c = nb == 2 ? 3 : nb == 3 ? 4 : 5;
            g_ledger.cls_dE[c] += d; g_ledger.cls_abs[c] += std::fabs(d); g_ledger.cls_n[c]++;
        }
        g_ledger.note_sub(std::move(r));
    }
    {
        const int dd = std::min((int)g_ledger.stack.size() - 1, EnergyLedger::MD - 1);
        if (all) g_ledger.depth_adv[std::max(dd, 0)] += dsum + db / eref;
        else g_ledger.adv_unattr += db / eref;
    }
    if (all) {
        g_ledger.adv_unbooked += dsum + db / eref;
    }
}
#endif

int hhs_fsi_recursive_ledger(
    Particles& p,
    DistributedParticles* dp,
    int start, int count,
    double pivot_dt,
    double G, double soft2,
    double dt_min, double eta,
    bool dt_valid,
    bool global_tree_available,
    int depth) {
#ifdef ENABLE_COLLISIONAL
    auto books = [] { return g_energy_books.total_sink(); };
    const double eref_run = g_collisional.e_ref;
#else
    auto books = [] { return 0.0; };
    const double eref_run = 0.0;
#endif
    const double e0 = set_energy(p, start, count, G) + books();
    if (g_ledger.stack.empty()) g_ledger.eref = eref_run > 0.0 ? eref_run : std::fabs(e0);   // |E0|, else |E| of the root set
    const double eref = g_ledger.eref > 0.0 ? g_ledger.eref : 1.0;
    g_ledger.stack.push_back({});
    const int k = hhs_fsi_recursive_impl(p, dp, start, count, pivot_dt, G, soft2, dt_min, eta, dt_valid,
                                         global_tree_available, depth);
    EnergyLedger::Frame fr = g_ledger.stack.back();
    g_ledger.stack.pop_back();
    g_ledger.calls++;
    const double dE = (set_energy(p, start, count - k, G) + books() - e0) / eref;
    if (k == 0 && fr.valid) {
        EnergyLedger::Rec r;
        r.depth = depth; r.n = count; r.pivot = pivot_dt * TIME_UNIT_MYR; r.total = dE; r.own = dE - fr.child;
        {
            const int dd = std::min((int)g_ledger.stack.size(), EnergyLedger::MD - 1);   // frame depth (root 0)
            g_ledger.depth_own[dd] += r.own; g_ledger.depth_calls[dd]++;
            g_ledger.depth_abs[dd] += std::fabs(r.own);
            const int t = std::min(std::max(fr.type, 0), EnergyLedger::NT - 1);
            g_ledger.type_own[t] += r.own; g_ledger.type_abs[t] += std::fabs(r.own); g_ledger.type_calls[t]++;
            if (use_fmm && fmm_hhs_mode >= 1 && (depth == 0 || fmm_hhs_mode >= 3) && count >= fmm_threshold) {
                g_ledger.fmm_d0_own += r.own;
                g_ledger.fmm_d0_abs += std::fabs(r.own);
                g_ledger.fmm_d0_calls++;
            }
        }
#ifdef ENABLE_COLLISIONAL
        if (count <= 32) {
            if (host_exec()) {
                r.pids.assign(p.particle_id.data() + start, p.particle_id.data() + start + count);
            } else {
                auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                              Kokkos::subview(p.particle_id, Kokkos::make_pair(start, start + count)));
                r.pids.assign(hp.data(), hp.data() + count);
            }
        }
#endif
        g_ledger.note(std::move(r));
    }
    if (!g_ledger.stack.empty()) {
        g_ledger.stack.back().child += dE;
        if (k != 0 || !fr.valid) g_ledger.stack.back().valid = false;
    } else {
        std::printf("ELEDGER root dE/E0 %.6e (sum of own errors %.6e, %d calls%s)\n", dE, g_ledger.sum_own,
                    g_ledger.calls, fr.valid && k == 0 ? "" : ", merger inside: not attributed");
        for (const auto& r : g_ledger.top) {
            std::printf("ELEDGER own %.6e total %.6e depth %d n %d pivot %.3e Myr pids", r.own, r.total, r.depth, r.n,
                        r.pivot);
            for (int pid : r.pids) std::printf(" %d", pid);
            std::printf("\n");
        }
        std::printf("ELEDGER depth (own error incl. subsystem residue made there | subsystem residue | calls):");
        for (int d = 0; d < EnergyLedger::MD; d++)
            if (g_ledger.depth_calls[d] > 0 || g_ledger.depth_adv[d] != 0.0)
                std::printf(" d%d %.4e %.4e %d", d, g_ledger.depth_own[d], g_ledger.depth_adv[d], g_ledger.depth_calls[d]);
        std::printf(" unattr_adv_books %.4e\n", g_ledger.adv_unattr);
        std::printf("ELEDGER depth_abs (sum |own| per depth):");
        for (int d = 0; d < EnergyLedger::MD; d++)
            if (g_ledger.depth_calls[d] > 0) std::printf(" d%d %.4e", d, g_ledger.depth_abs[d]);
        std::printf("\n");
        {
            static const char* tn[EnergyLedger::NT] = {"other", "mindt", "allslow", "allfast", "mixed", "onesub", "cc", "hostsub"};
            std::printf("ELEDGER types (sum own | sum |own| | calls):");
            for (int t = 0; t < EnergyLedger::NT; t++)
                std::printf(" %s %.4e %.4e %d", tn[t], g_ledger.type_own[t], g_ledger.type_abs[t], g_ledger.type_calls[t]);
            std::printf("\n");
            if (g_ledger.fmm_d0_calls > 0)
                std::printf("ELEDGER fmm_d0 (mode %d, sum own | sum |own| | calls): %.4e %.4e %d\n",
                            fmm_hhs_mode, g_ledger.fmm_d0_own, g_ledger.fmm_d0_abs, g_ledger.fmm_d0_calls);
        }
        std::printf("ELEDGER classes (sum dE_int | sum |dE_int| | n): sec2 %.4e %.4e %lld  sec2pn %.4e %.4e %lld  sec3 %.4e %.4e %lld"
                    "  logh2 %.4e %.4e %lld  logh3 %.4e %.4e %lld  logh4p %.4e %.4e %lld  loghpn %.4e %.4e %lld\n",
                    g_ledger.cls_dE[0], g_ledger.cls_abs[0], g_ledger.cls_n[0], g_ledger.cls_dE[1], g_ledger.cls_abs[1],
                    g_ledger.cls_n[1], g_ledger.cls_dE[2], g_ledger.cls_abs[2], g_ledger.cls_n[2], g_ledger.cls_dE[3],
                    g_ledger.cls_abs[3], g_ledger.cls_n[3], g_ledger.cls_dE[4], g_ledger.cls_abs[4], g_ledger.cls_n[4],
                    g_ledger.cls_dE[5], g_ledger.cls_abs[5], g_ledger.cls_n[5], g_ledger.cls_dE[6], g_ledger.cls_abs[6],
                    g_ledger.cls_n[6]);
        std::printf("ELEDGER books in advances: gw %.4e pn %.4e sd %.4e merge %.4e other %.4e\n", g_ledger.bk_gw,
                    g_ledger.bk_pn, g_ledger.bk_sd, g_ledger.bk_merge, g_ledger.bk_other);
        std::printf("ELEDGER subsystem advances: members' energy change + books change %.6e (types: 0 binary, 1 fly-by, "
                    "2 stable triple, 3 unstable triple, 4 multiple)\n", g_ledger.adv_unbooked);
#ifdef ENABLE_COLLISIONAL
        {
            const double er = g_ledger.eref > 0.0 ? g_ledger.eref : 1.0;
            std::printf("ELEDGER path residues: secular binaries %.6e (%d calls; PN ones %.6e)  secular triples %.6e (%d calls)\n",
                        g_led_sec2 / er, g_led_n_sec2, g_led_sec2_pn / er, g_led_sec3 / er, g_led_n_sec3);
            g_led_sec2 = g_led_sec2_pn = g_led_sec3 = 0.0;
            g_led_n_sec2 = g_led_n_sec3 = 0;
        }
#endif
        for (const auto& r : g_ledger.sub_top) {
            std::printf("ELEDGER sub dE_int %.6e type %d n %d secular %d pids", r.dE, r.type, r.n, (int)r.secular);
            for (int pid : r.pids) std::printf(" %d", pid);
            std::printf("\n");
        }
        std::fflush(stdout);
        g_ledger = EnergyLedger{};
    }
    return k;
}
