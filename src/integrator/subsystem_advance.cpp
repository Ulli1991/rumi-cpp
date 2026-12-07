#include "small_for.h"
#include "lean_sync.h"
#include "integrator_internal.h"
#include "constants.h"
#include "mpi_comm.h"
#include "profiling.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
#include "logh_batch.h"
#include "post_newtonian.h"
#include "secular.h"
#include "secular_triple_step.h"
#include "mergers.h"
#include "diagnostics.h"
#include "kepler.h"
#include "stellar_cache.h"
#include "device_staging.h"
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Energy booked as E_gw by the secular path for binaries without PN terms (round-off of the Kepler drift; diagnostic)
double g_sec_nonpn_gw = 0.0;

#ifdef ENABLE_COLLISIONAL
// Collisions decided inside the LogH integrations of the current advance_subsystems_in_range call
static std::vector<SubsystemCollision> g_pending_collisions;

void SubsystemPhaseTimes::report_and_reset() {
    static const char* name[N] = {"mirror", "map+select", "secular", "sec_triple", "logh_prep", "logh_pack",
                                  "logh_run", "logh_unpack", "logh_post", "pack_xfer", "run_xfer", "integ",
                                  "crit", "work", "unpack_xfer", "det_ngb", "det_pairs", "det_flags",
                                  "dt_wait", "dt_subsys", "dt_merge"};
    static const char* cname[NC] = {"calls", "w/subs", "elig", "secular", "logh"};
    std::printf("  Subsystem phases [s]:");
    for (int i = 0; i < N; i++) std::printf(" %s=%.3f", name[i], t[i]);
    std::printf("\n  %-6s", "Depth");
    for (int c = 0; c < NC; c++) std::printf(" %8s", cname[c]);
    for (int i = 0; i < N; i++) std::printf(" %11s", name[i]);
    std::printf("\n");
    for (int d = 0; d < MAXD; d++) {
        if (calls[d] == 0) continue;
        std::printf("  d%-5d %8lld", d, calls[d]);
        for (int c = 1; c < NC; c++) std::printf(" %8lld", cnt[d][c]);
        for (int i = 0; i < N; i++) std::printf(" %11.4f", td[d][i]);
        std::printf("\n");
    }
    *this = SubsystemPhaseTimes();
}
SubsystemPhaseTimes g_subsys_phase;

// Host copy of x, y, z, vx, vy, vz, mass of the member particles of the subsystems one subsystem advance owns,
// all inside [start, start + count). The host columns span the range (access as col[f](idx - start)), but only the
// member slots are transferred: one gather into a packed device buffer and one transfer per direction (before
// 2026-10-17 the whole range went both ways). Nothing reads or writes another slot of the columns. Buffers persist.
// The "mirror" phase time is mostly the wait for the FSI kernels still queued when the first copy fences (50k
// cluster, 10 % binaries: 0.45 s per step with the whole range and with the members only)
namespace {
struct RangeMirror {
    enum { X, Y, Z, VX, VY, VZ, M, NF };
    using HostCol = Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    int start = 0, count = 0;
    HostCol col[NF];
    std::vector<int> members;   // global indices of the member slots, ascending
    static Kokkos::View<double*, Kokkos::HostSpace>& hbuf() {
        static Kokkos::View<double*, Kokkos::HostSpace> b("range_mirror_host", 0);
        static bool hook = (Kokkos::push_finalize_hook([] { b = Kokkos::View<double*, Kokkos::HostSpace>(); }), true);
        (void)hook;
        return b;
    }
    static DeviceStaging& staging() { return DeviceStaging::get<7>(); }   // a host twin in a host subtree
    // nf = 6: positions and velocities, 7: also masses
    void pull(Particles& p, int nf) {
        if constexpr (kHostAccessibleDevice) {
            if (!host_exec()) Kokkos::DefaultExecutionSpace().fence("range_mirror_pull");
            (void)nf;
            return;
        }
        DeviceStaging& st = staging();
        const int n = (int)members.size();
        auto d_idx = raw(st.d_idx);
        auto o = raw(st.d_buf);
        RawView x{p.x.data()}, y{p.y.data()}, z{p.z.data()}, vx{p.vx.data()}, vy{p.vy.data()}, vz{p.vz.data()},
            m{p.mass.data()};
        small_for("range_mirror_pack", n, KOKKOS_LAMBDA(int k) {
            const int i = d_idx(k);
            o(k) = x(i); o(n + k) = y(i); o(2 * n + k) = z(i);
            o(3 * n + k) = vx(i); o(4 * n + k) = vy(i); o(5 * n + k) = vz(i);
            if (nf > 6) o(6 * n + k) = m(i);
        });
        st.download_buf((size_t)nf * n);
        for (int f = 0; f < nf; f++) {
            const double* src = st.h_buf.data() + (size_t)f * n;
            for (int k = 0; k < n; k++) col[f](members[k] - start) = src[k];
        }
    }
    void push(Particles& p) {   // positions and velocities
        if constexpr (kHostAccessibleDevice) {
            (void)p;
            return;
        }
        DeviceStaging& st = staging();
        const int n = (int)members.size();
        for (int f = 0; f < 6; f++) {
            double* dst = st.h_buf.data() + (size_t)f * n;
            for (int k = 0; k < n; k++) dst[k] = col[f](members[k] - start);
        }
        st.upload_buf((size_t)6 * n);
        auto d_idx = raw(st.d_idx);
        auto o = raw(st.d_buf);
        RawView x{p.x.data()}, y{p.y.data()}, z{p.z.data()}, vx{p.vx.data()}, vy{p.vy.data()}, vz{p.vz.data()};
        small_for("range_mirror_unpack", n, KOKKOS_LAMBDA(int k) {
            const int i = d_idx(k);
            x(i) = o(k); y(i) = o(n + k); z(i) = o(2 * n + k);
            vx(i) = o(3 * n + k); vy(i) = o(4 * n + k); vz(i) = o(5 * n + k);
        });
    }
    // member_slots: global indices in [s, s + n) (any order, repeats allowed)
    RangeMirror(Particles& p, int s, int n, std::vector<int> member_slots)
        : start(s), count(n), members(std::move(member_slots)) {
        if constexpr (kHostAccessibleDevice) {
            if (!host_exec()) Kokkos::DefaultExecutionSpace().fence("range_mirror_init");
            col[X] = HostCol(p.x.data() + s, n);
            col[Y] = HostCol(p.y.data() + s, n);
            col[Z] = HostCol(p.z.data() + s, n);
            col[VX] = HostCol(p.vx.data() + s, n);
            col[VY] = HostCol(p.vy.data() + s, n);
            col[VZ] = HostCol(p.vz.data() + s, n);
            col[M] = HostCol(p.mass.data() + s, n);
            return;
        }
        std::sort(members.begin(), members.end());
        members.erase(std::unique(members.begin(), members.end()), members.end());
        if ((int)hbuf().extent(0) < NF * n) Kokkos::realloc(Kokkos::WithoutInitializing, hbuf(), NF * n);
        for (int f = 0; f < NF; f++) col[f] = HostCol(hbuf().data() + (size_t)f * n, n);
        const int nm = (int)members.size();
        DeviceStaging& st = staging();
        st.reserve(nm, NF);
        std::copy(members.begin(), members.end(), st.h_idx.data());
        st.upload_idx(nm);
        pull(p, NF);
    }
};

}  // namespace

// NBODY_ELEDGER: per-path booking residues (members' T + U change from the states + the path's own booking),
// summed over a step, code units; printed and reset with the ELEDGER lines
double g_led_sec2 = 0.0, g_led_sec2_pn = 0.0, g_led_sec3 = 0.0;
int g_led_n_sec2 = 0, g_led_n_sec3 = 0;
static inline double pair_energy(double m1, const double* r1, const double* v1, double m2, const double* r2,
                                 const double* v2, double G) {
    const double dx = r2[0] - r1[0], dy = r2[1] - r1[1], dz = r2[2] - r1[2];
    return 0.5 * m1 * (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) +
           0.5 * m2 * (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]) - G * m1 * m2 / std::sqrt(dx * dx + dy * dy + dz * dz);
}
void advance_subsystems_in_range_impl(Particles& p, int start, int count,
                                       double G, double dt) {
    PhaseClock phase_clock;
    if (!p.collisional || g_subsystem_mgr.active.empty()) return;
    NvtxScope nvtx_subsys("SUBSYS");
    g_subsys_phase.calls[std::min(g_profiler.cur_depth, SubsystemPhaseTimes::MAXD - 1)]++;

    // Rebuild pid→idx mapping: partition_by_pivot() reorders particles,
    // making the mapping from detect_from_pairs() stale.
    g_subsystem_mgr.rebuild_pid_to_idx(p);

    // Find which subsystems have ALL members in [start, start+count)
    const auto& pid_to_idx = g_subsystem_mgr.pid_to_idx();

    // Filter: only subsystems fully contained in [start, start+count)
    std::vector<int> eligible;
    int end = start + count;
    auto rng = Kokkos::pair<int,int>(start, end);
    for (int s = 0; s < (int)g_subsystem_mgr.active.size(); s++) {
        const auto& sub = g_subsystem_mgr.active[s];
        bool all_in = true;
        for (int pid : sub.particle_ids) {
            int idx = (pid < (int)pid_to_idx.size()) ? pid_to_idx[pid] : -1;
            if (idx < start || idx >= end) { all_in = false; break; }
        }
        if (all_in) eligible.push_back(s);
    }

    if (eligible.empty()) {
        g_subsys_phase.add(SubsystemPhaseTimes::MAP, phase_clock.lap());
        return;
    }
    g_subsys_phase.count(SubsystemPhaseTimes::C_WORK, 1);
    g_subsys_phase.count(SubsystemPhaseTimes::C_ELIG, (long long)eligible.size());
    g_subsys_phase.add(SubsystemPhaseTimes::MAP, phase_clock.lap());

    // Host copy of the members' particle data; all accessed indices are members in [start, start+count),
    // access as h_x(idx - start). Changes go back with mirror.push(p).
    std::vector<int> member_slots;
    for (int s : eligible)
        for (int pid : g_subsystem_mgr.active[s].particle_ids) member_slots.push_back(pid_to_idx[pid]);
    RangeMirror mirror(p, start, count, std::move(member_slots));
    g_subsys_phase.add(SubsystemPhaseTimes::MIRROR, phase_clock.lap());
    auto h_x = mirror.col[RangeMirror::X], h_y = mirror.col[RangeMirror::Y], h_z = mirror.col[RangeMirror::Z];
    auto h_vx = mirror.col[RangeMirror::VX], h_vy = mirror.col[RangeMirror::VY], h_vz = mirror.col[RangeMirror::VZ];
    auto h_m = mirror.col[RangeMirror::M];

    // Re-evaluate secular/LogH classification from current orbital state.
    // Subsystems persist across steps, so the detection-time is_secular may be stale.
    {

        int n_orb_secular = g_collisional.n_orb_secular;

        for (int s : eligible) {
            auto& sub = g_subsystem_mgr.active[s];

            if (sub.n_bodies == 2) {
                int idx_i = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[0]);
                int idx_j = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[1]);
                if (idx_i < 0 || idx_j < 0) continue;

                double rx = h_x(idx_j - start) - h_x(idx_i - start);
                double ry = h_y(idx_j - start) - h_y(idx_i - start);
                double rz = h_z(idx_j - start) - h_z(idx_i - start);
                double vx = h_vx(idx_j - start) - h_vx(idx_i - start);
                double vy = h_vy(idx_j - start) - h_vy(idx_i - start);
                double vz = h_vz(idx_j - start) - h_vz(idx_i - start);
                double r2 = rx*rx + ry*ry + rz*rz;
                double v2 = vx*vx + vy*vy + vz*vz;
                double r_mag = std::sqrt(r2);
                double mu = G * (h_m(idx_i - start) + h_m(idx_j - start));
                double E_orb = 0.5 * v2 - mu / r_mag;
                // Without PN the pair is a Kepler problem at any orbit count (collisional_config.h kepler_2body_pair)
                StellarPropsCache& kwc = StellarPropsCache::get();
                const bool kep2 = g_collisional.kepler_2body_pair(h_m(idx_i - start), kwc.type_of(p, sub.particle_ids[0]),
                                                                  h_m(idx_j - start), kwc.type_of(p, sub.particle_ids[1]));

                // Update orbital elements
                sub.orb.E_orb = E_orb;
                if (E_orb < 0.0) {
                    double a = -mu / (2.0 * E_orb);
                    double L2 = (ry*vz-rz*vy)*(ry*vz-rz*vy) +
                                (rz*vx-rx*vz)*(rz*vx-rx*vz) +
                                (rx*vy-ry*vx)*(rx*vy-ry*vx);
                    double e2 = 1.0 - L2 / (mu * a);
                    sub.orb.a = a;
                    sub.orb.e = (e2 > 0.0) ? std::sqrt(e2) : 0.0;
                    sub.orb.period = 2.0 * M_PI * std::sqrt(a * a * a / mu);
                    sub.n_orb_per_dt = (int)(dt / sub.orb.period);
                    sub.is_secular = (sub.n_orb_per_dt >= n_orb_secular) || kep2;

                    // Transition: was FLYBY but now bound → BINARY
                    if (sub.type == SubsystemType::FLYBY) sub.type = SubsystemType::BINARY;
                } else {
                    sub.orb.a = -mu / (2.0 * E_orb);  // hyperbolic
                    sub.is_secular = kep2;            // the universal-variable drift covers unbound orbits

                    // Transition: was BINARY but now unbound → FLYBY
                    if (sub.type == SubsystemType::BINARY) sub.type = SubsystemType::FLYBY;
                }

            } else if (sub.n_bodies == 3 && sub.inner_binary_id >= 0 && sub.outer_companion_pid >= 0) {
                // Recheck stability for triples with known hierarchy
                int inner_i = sub.inner_binary_id;
                int outer_pid = sub.outer_companion_pid;
                int inner_j = -1;
                for (int pid : sub.particle_ids) {
                    if (pid != inner_i && pid != outer_pid) { inner_j = pid; break; }
                }
                if (inner_j < 0) continue;

                int idx_i = (inner_i < (int)pid_to_idx.size()) ? pid_to_idx[inner_i] : -1;
                int idx_j = (inner_j < (int)pid_to_idx.size()) ? pid_to_idx[inner_j] : -1;
                int idx_o = (outer_pid < (int)pid_to_idx.size()) ? pid_to_idx[outer_pid] : -1;
                if (idx_i < 0 || idx_j < 0 || idx_o < 0) continue;

                double m1 = h_m(idx_i - start), m2 = h_m(idx_j - start), m3 = h_m(idx_o - start);
                double mu_in = G * (m1 + m2);

                // Inner binary elements
                double r_in[3] = {h_x(idx_j - start)-h_x(idx_i - start), h_y(idx_j - start)-h_y(idx_i - start), h_z(idx_j - start)-h_z(idx_i - start)};
                double v_in[3] = {h_vx(idx_j - start)-h_vx(idx_i - start), h_vy(idx_j - start)-h_vy(idx_i - start), h_vz(idx_j - start)-h_vz(idx_i - start)};
                auto oe_in = cartesian_to_elements(r_in, v_in, mu_in);

                if (oe_in.a > 0) {
                    sub.orb.a = oe_in.a;
                    sub.orb.e = oe_in.e;

                    // Outer orbit relative to inner COM
                    double M_in = m1 + m2;
                    double cx  = (m1*h_x(idx_i - start)  + m2*h_x(idx_j - start))  / M_in;
                    double cy  = (m1*h_y(idx_i - start)  + m2*h_y(idx_j - start))  / M_in;
                    double cz  = (m1*h_z(idx_i - start)  + m2*h_z(idx_j - start))  / M_in;
                    double cvx = (m1*h_vx(idx_i - start) + m2*h_vx(idx_j - start)) / M_in;
                    double cvy = (m1*h_vy(idx_i - start) + m2*h_vy(idx_j - start)) / M_in;
                    double cvz = (m1*h_vz(idx_i - start) + m2*h_vz(idx_j - start)) / M_in;
                    double r_out[3] = {h_x(idx_o - start)-cx, h_y(idx_o - start)-cy, h_z(idx_o - start)-cz};
                    double v_out[3] = {h_vx(idx_o - start)-cvx, h_vy(idx_o - start)-cvy, h_vz(idx_o - start)-cvz};
                    auto oe_out = cartesian_to_elements(r_out, v_out, G * (M_in + m3));

                    if (oe_out.a > 0) {
                        bool stable = SubsystemManager::mardling_stability(
                            oe_in.a, oe_out.a, oe_out.e, m1, m2, m3,
                            SubsystemManager::mutual_inclination(r_in, v_in, r_out, v_out));
                        sub.type = stable ? SubsystemType::TRIPLE_STABLE : SubsystemType::TRIPLE_UNSTABLE;

                        if (stable) {
                            double P_in = 2.0 * M_PI * std::sqrt(oe_in.a*oe_in.a*oe_in.a / mu_in);
                            sub.n_orb_per_dt = (int)(dt / P_in);
                            sub.is_secular = g_collisional.secular_triples && sub.n_orb_per_dt >= n_orb_secular;
                        } else {
                            sub.is_secular = false;
                        }
                    } else {
                        sub.type = SubsystemType::TRIPLE_UNSTABLE;
                        sub.is_secular = false;
                    }
                } else {
                    sub.type = SubsystemType::TRIPLE_UNSTABLE;
                    sub.is_secular = false;
                }
            }
        }
    }

    // Partition eligible subsystems into secular binaries, secular triples, and LogH (every rank advances all of
    // them: the replicas stay identical without an exchange)
    std::vector<int> secular_idx, secular_triple_idx, logh_idx;
    SubsysAdvanceCheck adv_check;
    adv_check.begin((int)g_subsystem_mgr.active.size(), dt);
    // Orbit-averaged paths cannot resolve a collision: a secular binary (or a secular triple's inner binary) whose
    // osculating pericentre lies inside its collision distance (FROST-CLUSTERS I App. B3 candidate), or a subsystem
    // with a massless placeholder member, goes to the regularised integration, which decides it at the pericentre
    std::vector<char> to_logh(g_subsystem_mgr.active.size(), 0);
    if (g_collisional.c_code > 0.0) {
        std::vector<int> sec_rows;   // member indices of secular candidates, two per subsystem
        std::vector<int> sec_subs;
        std::vector<int> sec_pids;   // their particle ids
        for (int s : eligible) {
            const auto& sub = g_subsystem_mgr.active[s];
            for (int pid : sub.particle_ids) {
                const int i = g_subsystem_mgr.safe_pid_to_idx(pid);
                if (i >= 0 && h_m(i - start) <= 0.0) to_logh[s] = 1;
            }
            if (to_logh[s] || !sub.is_secular) continue;
            int pa = -1, pb = -1;
            if (sub.n_bodies == 2) { pa = sub.particle_ids[0]; pb = sub.particle_ids[1]; }
            else if (sub.n_bodies == 3 && sub.inner_binary_id >= 0 && sub.outer_companion_pid >= 0) {
                pa = sub.inner_binary_id;
                for (int pid : sub.particle_ids)
                    if (pid != sub.inner_binary_id && pid != sub.outer_companion_pid) pb = pid;
            }
            const int ia = pa >= 0 ? g_subsystem_mgr.safe_pid_to_idx(pa) : -1;
            const int ib = pb >= 0 ? g_subsystem_mgr.safe_pid_to_idx(pb) : -1;
            if (ia < 0 || ib < 0) continue;
            sec_subs.push_back(s);
            sec_rows.push_back(ia);
            sec_rows.push_back(ib);
            sec_pids.push_back(pa);
            sec_pids.push_back(pb);
        }
        if (!sec_subs.empty()) {
            // Stellar types and radii of those members from the host cache by particle id (stellar_cache.h): the
            // device gather it replaced cost ~40 us + 0.25 us per binary per call (0.4-0.6 s per step at 200k)
            StellarPropsCache& props = StellarPropsCache::get();
            props.ensure(p);
            bool all = true;
            for (int pid : sec_pids) all = all && props.has(pid);
            if (!all) { props.invalidate(); props.ensure(p); }
            if (StellarPropsCache::check_enabled()) props.verify(p, sec_rows, sec_pids, "secular candidates");
            auto kw_of = [&](int row) { return props.type_of(sec_pids[row]); };
            auto rad_of = [&](int row) { return props.radius_of(sec_pids[row]); };
            constexpr double R_sun_to_pc = 2.254e-8;   // as mergers.cpp
            for (size_t q = 0; q < sec_subs.size(); q++) {
                const int ia = sec_rows[2 * q] - start, ib = sec_rows[2 * q + 1] - start;
                double r[3] = {h_x(ib) - h_x(ia), h_y(ib) - h_y(ia), h_z(ib) - h_z(ia)};
                double v[3] = {h_vx(ib) - h_vx(ia), h_vy(ib) - h_vy(ia), h_vz(ib) - h_vz(ia)};
                double rp = 0.0;
                const double tau = kepler_time_to_pericentre(r, v, G * (h_m(ia) + h_m(ib)), &rp);
                const double r_now = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                MergerType ct;
                const int qa = 2 * (int)q, qb = qa + 1;
                const double rc = collision_distance(kw_of(qa), h_m(ia), rad_of(qa) * R_sun_to_pc, kw_of(qb), h_m(ib),
                                                     rad_of(qb) * R_sun_to_pc, G, g_collisional.c_code, ct);
                // A candidate goes to LogH when its pericentre falls in this interval (or it is inside r_coll now);
                // otherwise the exact drift cannot reach the collision distance before the interval ends (a pair
                // with >= 1 orbit per step always has its pericentre inside: unchanged for the secular binaries).
                // The margin covers the O(|1 - e|) of the near-parabolic pericentre time
                if (rp < rc && (tau <= dt * (1.0 + 1e-5) || r_now < rc)) to_logh[sec_subs[q]] = 1;
                // A PN binary whose pericentre is too relativistic for the Newtonian write-back of the secular step
                // (secular_pn_peri_shift, CASES.md C19) goes to LogH as well
                const double mA = h_m(ia), mB = h_m(ib);
                if (g_subsystem_mgr.active[sec_subs[q]].n_bodies == 2 &&
                    (g_collisional.pn_body(mA, kw_of(qa)) || g_collisional.pn_body(mB, kw_of(qb))) &&
                    secular_pn_peri_shift(r, v, G * (mA + mB), mA * mB / ((mA + mB) * (mA + mB)), g_collisional.c_code,
                                          g_collisional.pn_order) > SECULAR_PN_PERI_SHIFT_MAX) {
                    if (!to_logh[sec_subs[q]]) g_subsystem_mgr.step_secular_peri_logh++;
                    to_logh[sec_subs[q]] = 1;
                }
            }
        }
    }
    for (int k = 0; k < (int)eligible.size(); k++) {
        const int s = eligible[k];
        adv_check.own(s);
        const auto& sub = g_subsystem_mgr.active[s];
        if (subsys_advance_count(sub.particle_ids, dt, sub.orb.a, sub.orb.e, (int)sub.type)) {
            constexpr double R_sun_to_pc = 2.254e-8;   // as mergers.cpp
            auto& sc = StellarPropsCache::get();   // the members as RUMI++ has them, and its contact distance
            std::vector<int> kw; std::vector<double> m, R;
            for (int pid : sub.particle_ids) {
                const int ii = g_subsystem_mgr.safe_pid_to_idx(pid);
                kw.push_back(sc.type_of(p, pid)); R.push_back(sc.radius_of(pid)); m.push_back(ii >= 0 ? h_m(ii - start) : -1.0);
                std::printf("SUBSYS_ADVANCE_LIMIT member pid %d m %.6g Msun kw %d R %.6g Rsun\n", pid, m.back(), kw.back(), R.back());
            }
            if (sub.n_bodies == 2) {
                MergerType mt;
                const double rc = collision_distance(kw[0], m[0], R[0] * R_sun_to_pc, kw[1], m[1], R[1] * R_sun_to_pc, G,
                                                     g_collisional.c_code, mt);
                std::printf("SUBSYS_ADVANCE_LIMIT pericentre %.6e pc = %.4g Rsun, contact distance %.6e pc = %.4g Rsun\n",
                            sub.orb.a * (1 - sub.orb.e), sub.orb.a * (1 - sub.orb.e) / R_sun_to_pc, rc, rc / R_sun_to_pc);
            }
            std::fflush(stdout);
            std::abort();
        }
        if (to_logh[s]) {
            logh_idx.push_back(s);
        } else if (sub.is_secular && sub.n_bodies == 2) {
            secular_idx.push_back(s);
        } else if (sub.is_secular && sub.type == SubsystemType::TRIPLE_STABLE) {
            secular_triple_idx.push_back(s);
        } else {
            logh_idx.push_back(s);
        }
    }

    g_subsys_phase.add(SubsystemPhaseTimes::MAP, phase_clock.lap());
    g_subsys_phase.count(SubsystemPhaseTimes::C_SEC, (long long)secular_idx.size());


    // --- Secular binaries: evolve on host ---
    if (!secular_idx.empty()) {
        // Binaries are independent (disjoint members): evolve them on all host threads. The GW energy is
        // summed afterwards in a fixed order, so every MPI rank books the same value.
        const int n_sec = (int)secular_idx.size();
        std::vector<double> dE_gw(n_sec, 0.0);
        std::vector<double> sec_res(n_sec, 0.0);   // NBODY_ELEDGER, SUBSYS_ERR_TOL: booking residue per binary
        std::vector<double> sec_pre(14 * (size_t)n_sec, 0.0);   // SUBSYS_ERR_TOL: m x y z vx vy vz of both members before
        std::vector<char> sec_pn(n_sec, 0);
        std::vector<char> evolved(n_sec, 0);
        std::vector<int> substeps(n_sec, 0);
        std::vector<EnergyBookkeeping> sec_books(n_sec);  // P/L the secular evolution moves (PN, GW)
        std::vector<int> sec_kw(2 * (size_t)n_sec);         // members' stellar types (looked up before the threads)
        for (int k = 0; k < n_sec; k++) {
            const auto& sub = g_subsystem_mgr.active[secular_idx[k]];
            sec_kw[2 * k] = StellarPropsCache::get().type_of(p, sub.particle_ids[0]);
            sec_kw[2 * k + 1] = StellarPropsCache::get().type_of(p, sub.particle_ids[1]);
        }
        auto evolve = [&](int k) {
            const auto& sub = g_subsystem_mgr.active[secular_idx[k]];
            int idx0 = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[0]);
            int idx1 = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[1]);
            if (idx0 < 0 || idx1 < 0) return;

            double p1[3] = {h_x(idx0 - start), h_y(idx0 - start), h_z(idx0 - start)};
            double v1[3] = {h_vx(idx0 - start), h_vy(idx0 - start), h_vz(idx0 - start)};
            double p2[3] = {h_x(idx1 - start), h_y(idx1 - start), h_z(idx1 - start)};
            double v2[3] = {h_vx(idx1 - start), h_vy(idx1 - start), h_vz(idx1 - start)};

            evolved[k] = 1;

            // PN terms only for BH binaries (CollisionalConfig::pn_body), as in LogH and Rantala et al. (2023): stellar binaries
            // are a Kepler drift. With PN on, a tight stellar binary took thousands of 1PN-precession sub-steps
            // per evolution (5-7 ms secular calls at depths 3-6 of the 200k cluster)
            double m1_sec = h_m(idx0 - start), m2_sec = h_m(idx1 - start);
            double mu_sec = G * (m1_sec + m2_sec);
            const bool pn_binary = g_collisional.pn_body(m1_sec, sec_kw[2 * k]) ||
                                   g_collisional.pn_body(m2_sec, sec_kw[2 * k + 1]);
            sec_pn[k] = pn_binary;
            const int pn_b = pn_binary ? g_collisional.pn_order : 0;

            // GW energy bookkeeping (PN evolution only): energy radiated = E_orb_before - E_orb_after, from the
            // states (any sign of the orbital energy: 043190d-C19 booked it from a > 0 only, so an orbit written back
            // unbound left its whole change unbooked). Without PN the drift conserves E_orb exactly; booking its
            // round-off as "GW" energy hid the drift's error from the energy check
            auto e_orb = [&](const double* q1, const double* w1, const double* q2, const double* w2) {
                const double dr[3] = {q2[0]-q1[0], q2[1]-q1[1], q2[2]-q1[2]}, dv[3] = {w2[0]-w1[0], w2[1]-w1[1], w2[2]-w1[2]};
                const double mred = m1_sec * m2_sec / (m1_sec + m2_sec);
                return mred * (0.5 * (dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2])
                               - mu_sec / std::sqrt(dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]));
            };
            const double eorb_pre = pn_b ? e_orb(p1, v1, p2, v2) : 0.0;

            static const bool led_sec = std::getenv("NBODY_ELEDGER") != nullptr;
            const bool err_log = g_collisional.subsys_err_tol > 0.0 && g_collisional.e_ref > 0.0;
            const double e_sec0 = (led_sec || err_log) ? pair_energy(m1_sec, p1, v1, m2_sec, p2, v2, G) : 0.0;
            if (err_log) {
                double* q = &sec_pre[14 * k];
                q[0] = m1_sec; q[7] = m2_sec;
                for (int c = 0; c < 3; c++) { q[1 + c] = p1[c]; q[4 + c] = v1[c]; q[8 + c] = p2[c]; q[11 + c] = v2[c]; }
            }
            substeps[k] = integrate_secular_binary(p1, v1, m1_sec, p2, v2, m2_sec, G, g_collisional.c_code, pn_b, dt);
            if (substeps[k] < 0) {   // PN write-back not possible (C19): unchanged, integrated by LogH below
                substeps[k] = 0;
                evolved[k] = 0;
                return;
            }

            if (pn_b) dE_gw[k] = eorb_pre - e_orb(p1, v1, p2, v2);
            if (led_sec || err_log) sec_res[k] = pair_energy(m1_sec, p1, v1, m2_sec, p2, v2, G) - e_sec0 + dE_gw[k];

            // P and L moved by the evolution (Kepler motion and the CoM drift conserve both)
            {
                double r1o[3] = {h_x(idx0 - start), h_y(idx0 - start), h_z(idx0 - start)};
                double v1o[3] = {h_vx(idx0 - start), h_vy(idx0 - start), h_vz(idx0 - start)};
                double r2o[3] = {h_x(idx1 - start), h_y(idx1 - start), h_z(idx1 - start)};
                double v2o[3] = {h_vx(idx1 - start), h_vy(idx1 - start), h_vz(idx1 - start)};
                sec_books[k].sink_PL(m1_sec, r1o, v1o);
                sec_books[k].sink_PL(m2_sec, r2o, v2o);
                sec_books[k].sink_PL(m1_sec, p1, v1, -1.0);
                sec_books[k].sink_PL(m2_sec, p2, v2, -1.0);
            }

            // Write back to host mirrors
            h_x(idx0 - start) = p1[0]; h_y(idx0 - start) = p1[1]; h_z(idx0 - start) = p1[2];
            h_vx(idx0 - start) = v1[0]; h_vy(idx0 - start) = v1[1]; h_vz(idx0 - start) = v1[2];
            h_x(idx1 - start) = p2[0]; h_y(idx1 - start) = p2[1]; h_z(idx1 - start) = p2[2];
            h_vx(idx1 - start) = v2[0]; h_vy(idx1 - start) = v2[1]; h_vz(idx1 - start) = v2[2];
        };
        // With replicated MPI (`!MPIComm::domain_local_mode()`), partition secular batches (`>= 8`)
        // across all `n_ranks` MPI processes so each rank's OpenMP threads evolve only `1 / n_ranks` of the
        // binaries, then `MPI_Allgatherv` the trivially copyable per-binary results (0-ulp identical to 1 rank!).
        // Within each rank, batches `< 8` run serially on 1 core to avoid OpenMP fork/join overhead at deep levels.
        struct SecMpiPod {
            double p1[3], v1[3], p2[3], v2[3];
            double dE_gw, sec_res;
            double P_sink[3], L_sink[3];
            int substeps;
            char evolved, sec_pn;
        };
        int k_beg = 0, k_end = n_sec;
#ifdef USE_MPI
        const int sec_nr = (MPIComm::is_distributed() && !MPIComm::domain_local_mode() && !host_exec() &&
                            n_sec >= 8 && g_collisional.subsys_err_tol <= 0.0) ? MPIComm::size() : 1;
        const int sec_rk = sec_nr > 1 ? MPIComm::rank() : 0;
        auto sec_slice = [&](int r) { return (int)((long long)r * n_sec / sec_nr); };
        if (sec_nr > 1) { k_beg = sec_slice(sec_rk); k_end = sec_slice(sec_rk + 1); }
#endif
        const int k_cnt = k_end - k_beg;
        if (k_cnt > 0 && k_cnt < 8) {
            for (int k = k_beg; k < k_end; k++) evolve(k);
        } else if (k_cnt >= 8) {
            Kokkos::parallel_for("secular_binaries",
                Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(k_beg, k_end),
                evolve);
            Kokkos::DefaultHostExecutionSpace().fence();
        }
#ifdef USE_MPI
        if (sec_nr > 1) {
            std::vector<SecMpiPod> sec_pod(n_sec);
            for (int k = k_beg; k < k_end; k++) {
                SecMpiPod& q = sec_pod[k];
                const auto& sub = g_subsystem_mgr.active[secular_idx[k]];
                const int idx0 = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[0]);
                const int idx1 = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[1]);
                if (idx0 >= 0 && idx1 >= 0 && evolved[k]) {
                    q.p1[0] = h_x(idx0 - start);  q.p1[1] = h_y(idx0 - start);  q.p1[2] = h_z(idx0 - start);
                    q.v1[0] = h_vx(idx0 - start); q.v1[1] = h_vy(idx0 - start); q.v1[2] = h_vz(idx0 - start);
                    q.p2[0] = h_x(idx1 - start);  q.p2[1] = h_y(idx1 - start);  q.p2[2] = h_z(idx1 - start);
                    q.v2[0] = h_vx(idx1 - start); q.v2[1] = h_vy(idx1 - start); q.v2[2] = h_vz(idx1 - start);
                }
                q.dE_gw = dE_gw[k];
                q.sec_res = sec_res[k];
                for (int c = 0; c < 3; c++) { q.P_sink[c] = sec_books[k].P_sink[c]; q.L_sink[c] = sec_books[k].L_sink[c]; }
                q.substeps = substeps[k];
                q.evolved = evolved[k];
                q.sec_pn = sec_pn[k];
            }
            std::vector<int> cnt(sec_nr), dsp(sec_nr);
            for (int r = 0; r < sec_nr; r++) {
                dsp[r] = sec_slice(r) * (int)sizeof(SecMpiPod);
                cnt[r] = (sec_slice(r + 1) - sec_slice(r)) * (int)sizeof(SecMpiPod);
            }
            g_profiler.mpi_start();
            MPI_CHECK(MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sec_pod.data(), cnt.data(), dsp.data(),
                                     MPI_BYTE, MPIComm::comm()));
            g_profiler.mpi_stop(8.0 * n_sec * 16);
            for (int k = 0; k < n_sec; k++) {
                if (k >= k_beg && k < k_end) continue;
                const SecMpiPod& q = sec_pod[k];
                evolved[k] = q.evolved;
                sec_pn[k] = q.sec_pn;
                substeps[k] = q.substeps;
                dE_gw[k] = q.dE_gw;
                sec_res[k] = q.sec_res;
                for (int c = 0; c < 3; c++) { sec_books[k].P_sink[c] = q.P_sink[c]; sec_books[k].L_sink[c] = q.L_sink[c]; }
                if (q.evolved) {
                    const auto& sub = g_subsystem_mgr.active[secular_idx[k]];
                    const int idx0 = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[0]);
                    const int idx1 = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[1]);
                    if (idx0 >= 0 && idx1 >= 0) {
                        h_x(idx0 - start) = q.p1[0];  h_y(idx0 - start) = q.p1[1];  h_z(idx0 - start) = q.p1[2];
                        h_vx(idx0 - start) = q.v1[0]; h_vy(idx0 - start) = q.v1[1]; h_vz(idx0 - start) = q.v1[2];
                        h_x(idx1 - start) = q.p2[0];  h_y(idx1 - start) = q.p2[1];  h_z(idx1 - start) = q.p2[2];
                        h_vx(idx1 - start) = q.v2[0]; h_vy(idx1 - start) = q.v2[1]; h_vz(idx1 - start) = q.v2[2];
                    }
                }
            }
        }
#endif
        if (g_collisional.subsys_err_tol > 0.0 && g_collisional.e_ref > 0.0 && MPIComm::rank() == 0)
            for (int k = 0; k < n_sec; k++)
                if (evolved[k] && std::fabs(sec_res[k]) > g_collisional.subsys_err_tol * g_collisional.e_ref &&
                    subsys_err_first(g_subsystem_mgr.active[secular_idx[k]].particle_ids)) {
                    const auto& sub = g_subsystem_mgr.active[secular_idx[k]];
                    const double* q = &sec_pre[14 * k];
                    auto& sc = StellarPropsCache::get();
                    const int k0 = sc.type_of(p, sub.particle_ids[0]), k1 = sc.type_of(p, sub.particle_ids[1]);
                    std::printf("SUBSYS_ERR step %d secular%s dE/E0 %.3e type %d n 2 dt %.3e a %.4e e %.5f m %.4g %.4g pids %d %d "
                                "state [%.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %.17g] [%.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %.17g]\n",
                                g_step_in_progress, sec_pn[k] ? "_pn" : "", sec_res[k] / g_collisional.e_ref, (int)sub.type,
                                dt * TIME_UNIT_MYR, sub.orb.a, sub.orb.e, q[0], q[7], sub.particle_ids[0], sub.particle_ids[1],
                                q[0], q[1], q[2], q[3], q[4], q[5], q[6], k0, k0 >= 0 ? sc.radius_of(sub.particle_ids[0]) : 0.0,
                                q[7], q[8], q[9], q[10], q[11], q[12], q[13], k1, k1 >= 0 ? sc.radius_of(sub.particle_ids[1]) : 0.0);
                }
        for (int k = 0; k < n_sec; k++) {
            if (evolved[k]) { g_led_sec2 += sec_res[k]; if (sec_pn[k]) g_led_sec2_pn += sec_res[k]; g_led_n_sec2++; }
            g_energy_books.E_gw += dE_gw[k];
            if (!sec_pn[k]) g_sec_nonpn_gw += dE_gw[k];   // NBODY_EATTR: the part booked for non-PN binaries
            for (int c = 0; c < 3; c++) {
                g_energy_books.P_sink[c] += sec_books[k].P_sink[c];
                g_energy_books.L_sink[c] += sec_books[k].L_sink[c];
            }
            g_subsystem_mgr.step_secular_evolved += evolved[k];
            if (evolved[k]) adv_check.advanced(secular_idx[k], dt, "secular binary");
            g_subsystem_mgr.step_secular_substeps += substeps[k];
            const auto& sk = g_subsystem_mgr.active[secular_idx[k]];
            if (evolved[k] &&
                (sk.orb.E_orb >= 0.0 || sk.n_orb_per_dt < g_collisional.n_orb_secular))
                g_subsystem_mgr.step_kepler2++;
        }

        // Pairs the secular write-back refused (integrate_secular_binary -1, members unchanged) go to LogH
        for (int k = 0; k < n_sec; k++)
            if (!evolved[k] && g_subsystem_mgr.safe_pid_to_idx(g_subsystem_mgr.active[secular_idx[k]].particle_ids[0]) >= 0 &&
                g_subsystem_mgr.safe_pid_to_idx(g_subsystem_mgr.active[secular_idx[k]].particle_ids[1]) >= 0) {
                logh_idx.push_back(secular_idx[k]);
                g_subsystem_mgr.step_secular_peri_logh++;
            }

        // Copy modified host subviews back to device
        mirror.push(p);

        // Clear aux_vel for secular subsystems (not used by secular path;
        // if subsystem transitions back to LogH, false triggers fresh init)
        for (int s : secular_idx) {
            auto& dst = g_subsystem_mgr.active[s];
            dst.has_aux_vel = false;
        }
    }

    g_subsys_phase.add(SubsystemPhaseTimes::SECULAR, phase_clock.lap());

    // --- Secular triples: Kozai-Lidov + GW dissipation ---
    struct LedTri { int i0, i1, i2; double e0, booked; };
    std::vector<LedTri> led_tri_pending;
    if (!secular_triple_idx.empty()) {
        for (int s : secular_triple_idx) {
            g_subsystem_mgr.step_secular_triples++;
            const auto& sub = g_subsystem_mgr.active[s];
            // A triple this path cannot evolve goes to LogH: skipping it would leave its members frozen for the
            // whole step (the FSI drifts no subsystem members)
            if (sub.n_bodies != 3 || sub.inner_binary_id < 0 || sub.outer_companion_pid < 0) {
                logh_idx.push_back(s);
                continue;
            }

            // Inner binary and outer companion from the classification (particle_ids are sorted by id, so
            // their order says nothing about the hierarchy)
            int inner_j = -1;
            for (int pid : sub.particle_ids)
                if (pid != sub.inner_binary_id && pid != sub.outer_companion_pid) inner_j = pid;
            int idx0 = g_subsystem_mgr.safe_pid_to_idx(sub.inner_binary_id);
            int idx1 = inner_j >= 0 ? g_subsystem_mgr.safe_pid_to_idx(inner_j) : -1;
            int idx2 = g_subsystem_mgr.safe_pid_to_idx(sub.outer_companion_pid);
            if (idx0 < 0 || idx1 < 0 || idx2 < 0) {
                logh_idx.push_back(s);
                continue;
            }

            double TM[3], TX[3][3], TV[3][3];
            const int tidx[3] = {idx0 - start, idx1 - start, idx2 - start};
            for (int b = 0; b < 3; b++) {
                const int i = tidx[b];
                TM[b] = h_m(i);
                TX[b][0] = h_x(i); TX[b][1] = h_y(i); TX[b][2] = h_z(i);
                TV[b][0] = h_vx(i); TV[b][1] = h_vy(i); TV[b][2] = h_vz(i);
            }
            static const bool led_tri = std::getenv("NBODY_ELEDGER") != nullptr;
            auto tri_energy = [&]() {   // T + U of the three members in the particle arrays
                double E = 0.0;
                for (int b = 0; b < 3; b++) {
                    const int i = tidx[b];
                    E += 0.5 * h_m(i) * (h_vx(i) * h_vx(i) + h_vy(i) * h_vy(i) + h_vz(i) * h_vz(i));
                    for (int c = b + 1; c < 3; c++) {
                        const int j = tidx[c];
                        const double dx = h_x(j) - h_x(i), dy = h_y(j) - h_y(i), dz = h_z(j) - h_z(i);
                        E -= G * h_m(i) * h_m(j) / std::sqrt(dx * dx + dy * dy + dz * dz);
                    }
                }
                return E;
            };
            const double E_tri0 = tri_energy();
            double tri_pre[21];   // SUBSYS_ERR_TOL: m x y z vx vy vz of the three members before the step
            for (int b = 0; b < 3; b++) {
                double* q = tri_pre + 7 * b;
                q[0] = TM[b]; q[1] = TX[b][0]; q[2] = TX[b][1]; q[3] = TX[b][2]; q[4] = TV[b][0]; q[5] = TV[b][1]; q[6] = TV[b][2];
            }
            const double m1 = TM[0], m2 = TM[1], m3 = TM[2];
            const int pn_tri = g_collisional.pn_body(m1, StellarPropsCache::get().type_of(p, sub.inner_binary_id)) ||
                               g_collisional.pn_body(m2, StellarPropsCache::get().type_of(p, inner_j))
                                   ? g_collisional.pn_order : 0;
            const int tpids[3] = {sub.inner_binary_id, inner_j, sub.outer_companion_pid};
            const SecularTripleStep st = secular_triple_step(TM, TX, TV, tpids, dt, G, g_collisional.c_code, pn_tri);
            if (!st.hierarchical) {   // no longer hierarchical: integrate it directly
                logh_idx.push_back(s);
                continue;
            }
            printf("  [SEC_TRI] pid=%d,%d,%d  a_in=%.4e  e_in=%.6f  a_out=%.4e  cos_i=%.4f  dt=%.4e\n",
                   sub.inner_binary_id, inner_j, sub.outer_companion_pid, st.a_in, st.e_in, st.a_out, st.cos_i, dt);
            adv_check.advanced(s, dt, "secular triple");
            if (st.booked_gw != 0.0) g_energy_books.E_gw += st.booked_gw;   // GW energy of the inner binary's inspiral
            for (int c = 0; c < 3; c++) g_energy_books.L_sink[c] -= st.dL_gw[c];   // and its angular momentum
            if (led_tri) led_tri_pending.push_back({idx0, idx1, idx2, E_tri0, st.booked_gw});
            g_subsystem_mgr.step_sec_triple_unfixed += st.unfixed;
            for (int b = 0; b < 3; b++) {
                const int i = tidx[b];
                h_x(i) = TX[b][0]; h_y(i) = TX[b][1]; h_z(i) = TX[b][2];
                h_vx(i) = TV[b][0]; h_vy(i) = TV[b][1]; h_vz(i) = TV[b][2];
            }
            {
                const double res = tri_energy() - (E_tri0 - st.booked_gw);   // what is left after the fix (round-off)
                if (g_collisional.subsys_err_tol > 0.0 && g_collisional.e_ref > 0.0 && MPIComm::rank() == 0 &&
                    std::fabs(res) > g_collisional.subsys_err_tol * g_collisional.e_ref && subsys_err_first(sub.particle_ids)) {
                    std::printf("SUBSYS_ERR step %d secular_triple dE/E0 %.3e type %d n 3 dt %.3e a %.4e e %.5f m %.4g %.4g %.4g "
                                "pids %d %d %d state", g_step_in_progress, res / g_collisional.e_ref, (int)sub.type,
                                dt * TIME_UNIT_MYR, st.a_in, st.e_in, m1, m2, m3, sub.inner_binary_id, inner_j,
                                sub.outer_companion_pid);
                    auto& sc = StellarPropsCache::get();
                    for (int b = 0; b < 3; b++) {
                        const int kw = sc.type_of(p, tpids[b]);
                        std::printf(" [%.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %.17g]", tri_pre[7 * b], tri_pre[7 * b + 1],
                                    tri_pre[7 * b + 2], tri_pre[7 * b + 3], tri_pre[7 * b + 4], tri_pre[7 * b + 5],
                                    tri_pre[7 * b + 6], kw, kw >= 0 ? sc.radius_of(tpids[b]) : 0.0);
                    }
                    std::printf("\n");
                }
            }
        }

        mirror.push(p);

        for (int s : secular_triple_idx) {
            auto& dst = g_subsystem_mgr.active[s];
            dst.has_aux_vel = false;
        }
    }

    g_subsys_phase.add(SubsystemPhaseTimes::SEC_TRIPLE, phase_clock.lap());

    for (const auto& t : led_tri_pending) {   // NBODY_ELEDGER: secular triples' residues
        const int ii[3] = {t.i0 - start, t.i1 - start, t.i2 - start};
        double E = 0.0;
        for (int b = 0; b < 3; b++) {
            const int i = ii[b];
            E += 0.5 * h_m(i) * (h_vx(i) * h_vx(i) + h_vy(i) * h_vy(i) + h_vz(i) * h_vz(i));
            for (int c = b + 1; c < 3; c++) {
                const int j = ii[c];
                const double dx = h_x(j) - h_x(i), dy = h_y(j) - h_y(i), dz = h_z(j) - h_z(i);
                E -= G * h_m(i) * h_m(j) / std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
        g_led_sec3 += E - t.e0 + t.booked;
        g_led_n_sec3++;
    }
    // --- LogH subsystems: batch integrate with per-subsystem restart (Rantala et al. 2023, §3.19) ---
    if (!logh_idx.empty()) {
        // Most expensive first (longest-processing-time order), so a long integration does not start last
        // while the other host threads idle: cost ~ N^2 x orbits per step
        auto cost = [&](int s) {
            const auto& sub = g_subsystem_mgr.active[s];
            double n_orb = sub.orb.period > 0.0 ? dt / sub.orb.period : 1.0;
            return (double)sub.n_bodies * sub.n_bodies * (1.0 + n_orb);
        };
        std::stable_sort(logh_idx.begin(), logh_idx.end(), [&](int a, int b) { return cost(a) > cost(b); });
        SubsystemManager logh_mgr;
        for (int s : logh_idx) {
            logh_mgr.active.push_back(g_subsystem_mgr.active[s]);
        }
        logh_mgr.rebuild_pid_to_idx(p);

        const int n_sub = (int)logh_mgr.active.size();
        const double eta_restart = g_collisional.eta_restart;
        constexpr int MAX_SUBDIV = 8;  // max 2^8 = 256 sub-steps

        // Save pre-integration state for subsystem members (needed for restart)
        // Reuse host mirrors from top of function (already up-to-date after secular evolution)
        struct SavedBody { double x, y, z, vx, vy, vz, m; };
        std::vector<std::vector<SavedBody>> saved_bodies(n_sub);
        std::vector<Subsystem> saved_subs(logh_mgr.active.begin(), logh_mgr.active.end());
        for (int si = 0; si < n_sub; si++) {
            const auto& sub = logh_mgr.active[si];
            saved_bodies[si].resize(sub.n_bodies);
            for (int b = 0; b < sub.n_bodies; b++) {
                int idx = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[b]);
                if (idx < 0) continue;
                saved_bodies[si][b] = {h_x(idx - start), h_y(idx - start), h_z(idx - start),
                                       h_vx(idx - start), h_vy(idx - start), h_vz(idx - start), h_m(idx - start)};
            }
        }

        // Initial batch integration
        g_subsys_phase.count(SubsystemPhaseTimes::C_LOGH, n_sub);
        g_subsys_phase.take_batch_prof();
        g_subsys_phase.add(SubsystemPhaseTimes::LOGH_PREP, phase_clock.lap());
        // The members are in the host mirror (up to date after the secular paths): pack from it, and write the
        // results into it as well as to the device, so no further copy of the range is needed
        HostSource mirror_src;
        mirror_src.start = start;
        mirror_src.count = count;
        mirror_src.x = h_x.data(); mirror_src.y = h_y.data(); mirror_src.z = h_z.data();
        mirror_src.vx = h_vx.data(); mirror_src.vy = h_vy.data(); mirror_src.vz = h_vz.data();
        mirror_src.m = h_m.data();
        g_logh_batch.pack(logh_mgr, p, G, dt, &mirror_src);
        g_subsys_phase.add(SubsystemPhaseTimes::LOGH_PACK, phase_clock.lap());
        logh_integrate_batch_gpu(g_logh_batch, G, g_collisional.eta_gbs);
        g_subsys_phase.add(SubsystemPhaseTimes::LOGH_RUN, phase_clock.lap());

        // Check per-subsystem energy errors and non-converged (step-limit) integrations
        std::vector<int> failed;
        for (int si = 0; si < n_sub; si++) {
            double dE = g_logh_batch.energy_error[si];
            const bool conv = g_logh_batch.converged[si] != 0;
            if (!conv || (eta_restart > 0 && (dE > eta_restart || std::isnan(dE)))) {
                failed.push_back(si);
            }
        }
        const bool any_retry = !failed.empty();

        // SDAR: book the physical energy change of the slow-down (sum of kappa jumps, Wang+2020 Eq. 24) of the
        // accepted integrations; failed ones are booked from the accepted retry below. sd_J[si]: booked jump
        std::vector<double> sd_J(n_sub, 0.0);
        // MSTAR subsystems (docs/MSTAR.md): pn_J[si] the Newtonian T + U change by the PN forces (the module's PN work
        // ledger; accepted call or the sum over the accepted retry)
        std::vector<double> pn_J(n_sub, 0.0), ext_J(n_sub, 0.0);   // ext_J: work of the outside tide (NBODY_MSTAR_TIDE)
        std::vector<char> mst_J(n_sub, 0);
        {   // also the jumps of secular inner binaries (CASES.md C20), which do not need SDAR
            std::vector<char> is_failed(n_sub, 0);
            for (int si : failed) is_failed[si] = 1;
            for (int si = 0; si < n_sub; si++)
                if (!is_failed[si]) sd_J[si] = g_logh_batch.sd_jump[si];
            for (int si = 0; si < n_sub; si++) {
                mst_J[si] = si < (int)g_logh_batch.mstar_used.size() && g_logh_batch.mstar_used[si];
                if (!is_failed[si] && mst_J[si]) { pn_J[si] = g_logh_batch.pn_dE[si]; ext_J[si] = g_logh_batch.ext_dE[si]; }
            }
            g_subsystem_mgr.step_mstar += g_logh_batch.stat_mstar;
            g_subsystem_mgr.step_mstar_dev += g_logh_batch.stat_mstar_dev;
            g_subsystem_mgr.step_mstar_gbs += g_logh_batch.stat_mstar_gbs;
            g_subsystem_mgr.step_mstar_nmax = std::max(g_subsystem_mgr.step_mstar_nmax, g_logh_batch.stat_mstar_nmax);
            g_subsystem_mgr.step_sdar_calls += g_logh_batch.stat_sd_calls;
            g_subsystem_mgr.step_sdar_kappa_max = std::max(g_subsystem_mgr.step_sdar_kappa_max,
                                                           g_logh_batch.stat_sd_kappa_max);
            g_subsystem_mgr.step_sec_inner += g_logh_batch.stat_sec_inner;
            g_subsystem_mgr.step_irk += g_logh_batch.stat_irk;
            g_subsystem_mgr.step_irk_fb += g_logh_batch.stat_irk_fb;
        }

        // Collisions decided inside the accepted integrations (FROST-CLUSTERS I App. B3); failed ones are taken from
        // the accepted retry below. coll_J[si]: their internal energy change (sum of dE_int)
        std::vector<std::vector<SubsystemCollision>> sub_colls(n_sub);
        std::vector<double> coll_J(n_sub, 0.0);
        {
            std::vector<char> is_failed(n_sub, 0);
            for (int si : failed) is_failed[si] = 1;
            for (int si = 0; si < n_sub; si++)
                if (!is_failed[si]) { sub_colls[si] = g_logh_batch.collisions[si]; coll_J[si] = g_logh_batch.coll_dE[si]; }
            g_subsystem_mgr.step_peri_landings += g_logh_batch.stat_peri_landings;
            g_subsystem_mgr.step_peri_misses += g_logh_batch.stat_peri_misses;
        }

        // Unpack all results (passed get final state; failed get best-effort temporarily)
        g_logh_batch.unpack(logh_mgr, p, &mirror_src);
        g_subsys_phase.add(SubsystemPhaseTimes::LOGH_UNPACK, phase_clock.lap());
        g_subsys_phase.take_batch_prof();

        // Accumulate LogH stats into step-level counters (failed items' dE / cap_hit are updated after retry)
        g_subsystem_mgr.step_logh_calls += n_sub;
        for (int si = 0; si < n_sub; si++) adv_check.advanced(logh_idx[si], g_logh_batch.t_reached[si], "LogH");
        g_subsystem_mgr.step_logh_gbs_total += g_logh_batch.stat_total_gbs;
        {
            std::vector<char> is_failed(n_sub, 0);
            for (int si : failed) is_failed[si] = 1;
            for (int si = 0; si < n_sub; si++) {
                if (is_failed[si]) continue;
                const double dE = g_logh_batch.energy_error[si];
                if (dE > g_subsystem_mgr.step_logh_worst_dE) g_subsystem_mgr.step_logh_worst_dE = dE;
                if (dE < g_subsystem_mgr.step_logh_best_dE)  g_subsystem_mgr.step_logh_best_dE  = dE;
            }
        }
        g_subsystem_mgr.step_logh_cap_hit += g_logh_batch.stat_cap_hit;

        // Retry failed subsystems with subdivided timestep (Rantala et al. 2023, §3.19)
        if (!failed.empty()) {
            g_subsystem_mgr.step_logh_restarts += (int)failed.size();
            std::printf("  LogH restart: %d/%d subs exceeded eta_restart=%.1e\n",
                        (int)failed.size(), n_sub, eta_restart);

            // A failed attempt with a collision changed its members' masses: those go back to the device too
            // (mirror.push moves x and v only). Without a collision the masses stay as the attempt left them, as
            // before (bitwise the same runs)
            std::vector<char> mass_dirty(n_sub, 0);
            for (int si : failed) mass_dirty[si] = !g_logh_batch.collisions[si].empty();
            auto push_masses = [&]() {
                std::vector<int> idx;
                std::vector<double> m;
                for (int si : failed)
                    for (int b = 0; b < saved_subs[si].n_bodies && mass_dirty[si]; b++) {
                        const int i = g_subsystem_mgr.safe_pid_to_idx(saved_subs[si].particle_ids[b]);
                        if (i >= 0) { idx.push_back(i); m.push_back(saved_bodies[si][b].m); }
                    }
                if (idx.empty()) return;
                DeviceStaging& st = DeviceStaging::get<5>();
                st.reserve((int)idx.size(), 1);
                std::copy(idx.begin(), idx.end(), st.h_idx.data());
                std::copy(m.begin(), m.end(), st.h_buf.data());
                st.upload_idx((int)idx.size());
                st.upload_buf(idx.size());
                auto d_idx = raw(st.d_idx);
                auto d_buf = raw(st.d_buf);
                auto pm = raw(p.mass);
                small_for("restore_masses", (int)idx.size(), KOKKOS_LAMBDA(int k) { pm(d_idx(k)) = d_buf(k); });
            };
            // Helper: restore failed subsystems' particle state from saved copy
            // Refresh host mirrors from device (LogH modified positions), then overwrite failed members
            auto restore_failed = [&]() {
                mirror.pull(p, 6);
                for (int si : failed) {
                    const auto& sub = saved_subs[si];
                    for (int b = 0; b < sub.n_bodies; b++) {
                        int idx = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[b]);
                        if (idx < 0) continue;
                        h_x(idx - start)  = saved_bodies[si][b].x;
                        h_y(idx - start)  = saved_bodies[si][b].y;
                        h_z(idx - start)  = saved_bodies[si][b].z;
                        h_vx(idx - start) = saved_bodies[si][b].vx;
                        h_vy(idx - start) = saved_bodies[si][b].vy;
                        h_vz(idx - start) = saved_bodies[si][b].vz;
                        if (mass_dirty[si]) h_m(idx - start) = saved_bodies[si][b].m;
                    }
                    logh_mgr.active[si] = saved_subs[si];
                }
                mirror.push(p);
                push_masses();
                for (int si : failed) mass_dirty[si] = 0;
            };

            restore_failed();

            // Subdivision retry loop: 2, 4, 8, ... sub-steps
            for (int subdiv = 1; subdiv <= MAX_SUBDIV; subdiv++) {
                int n_steps = 1 << subdiv;
                double dt_sub = dt / n_steps;

                SubsystemManager retry_mgr;
                for (int si : failed) retry_mgr.active.push_back(logh_mgr.active[si]);
                retry_mgr.rebuild_pid_to_idx(p);

                bool all_passed = true;
                double worst_dE = 0;
                const bool last_try = (subdiv == MAX_SUBDIV);
                std::vector<double> t_sum(failed.size(), 0.0), j_sum(failed.size(), 0.0), c_sum(failed.size(), 0.0);
                std::vector<double> p_sum(failed.size(), 0.0), x_sum(failed.size(), 0.0);   // MSTAR PN / tide work
                std::vector<std::vector<SubsystemCollision>> c_list(failed.size());

                for (int step = 0; step < n_steps; step++) {
                    SubsystemBatch retry_batch;
                    retry_batch.pack(retry_mgr, p, G, dt_sub);
                    logh_integrate_batch_gpu(retry_batch, G, g_collisional.eta_gbs);

                    for (int r = 0; r < (int)retry_mgr.active.size(); r++) {
                        double dE = retry_batch.energy_error[r];
                        const bool conv = retry_batch.converged[r] != 0;
                        if (!conv || (eta_restart > 0 && dE > eta_restart) || std::isnan(dE)) all_passed = false;
                        worst_dE = std::max(worst_dE, (!conv || std::isnan(dE)) ? 1e30 : dE);
                    }

                    retry_batch.unpack(retry_mgr, p);
                    for (size_t r = 0; r < failed.size(); r++) {
                        t_sum[r] += retry_batch.t_reached[r];
                        j_sum[r] += retry_batch.sd_jump[r];
                        c_sum[r] += retry_batch.coll_dE[r];
                        if (r < retry_batch.pn_dE.size()) p_sum[r] += retry_batch.pn_dE[r];
                        if (r < retry_batch.ext_dE.size()) x_sum[r] += retry_batch.ext_dE[r];
                        for (const auto& c : retry_batch.collisions[r]) c_list[r].push_back(c);
                        if (!retry_batch.collisions[r].empty()) mass_dirty[failed[r]] = 1;
                    }
                    g_subsystem_mgr.step_peri_landings += retry_batch.stat_peri_landings;
                    g_subsystem_mgr.step_irk += retry_batch.stat_irk;
                    g_subsystem_mgr.step_irk_fb += retry_batch.stat_irk_fb;
                    g_subsystem_mgr.step_peri_misses += retry_batch.stat_peri_misses;
                    g_subsystem_mgr.step_mstar += retry_batch.stat_mstar;
                    g_subsystem_mgr.step_mstar_dev += retry_batch.stat_mstar_dev;
                    g_subsystem_mgr.step_mstar_gbs += retry_batch.stat_mstar_gbs;

                    // No point continuing if a sub-step failed, except on the last try: there the result stands,
                    // and stopping early would leave the members short of dt (frozen for the rest of the step)
                    if (!all_passed && !last_try) break;
                }
                if (all_passed || last_try) {
                    if (worst_dE > g_subsystem_mgr.step_logh_worst_dE)
                        g_subsystem_mgr.step_logh_worst_dE = worst_dE;
                    if (worst_dE < g_subsystem_mgr.step_logh_best_dE)
                        g_subsystem_mgr.step_logh_best_dE = worst_dE;
                    for (size_t r = 0; r < failed.size(); r++) {
                        adv_check.set_time(logh_idx[failed[r]], t_sum[r]);
                        sd_J[failed[r]] = j_sum[r];
                        coll_J[failed[r]] = c_sum[r];
                        pn_J[failed[r]] = p_sum[r];
                        ext_J[failed[r]] = x_sum[r];
                        sub_colls[failed[r]] = c_list[r];
                    }
                }

                if (all_passed) {
                    std::printf("  LogH restart: OK with %d sub-steps (worst dE=%.2e)\n",
                                n_steps, worst_dE);
                    g_subsystem_mgr.step_logh_restart_ok += (int)failed.size();
                    // Copy final persistent state back to logh_mgr
                    for (size_t r = 0; r < failed.size(); r++)
                        logh_mgr.active[failed[r]] = retry_mgr.active[r];
                    failed.clear();
                    break;
                }

                std::printf("  LogH restart: %d sub-steps failed (worst dE=%.2e)\n",
                            n_steps, worst_dE);

                if (!last_try) {
                    restore_failed();
                } else {   // keep the persistent state (aux velocities, scales) consistent with the members
                    for (size_t r = 0; r < failed.size(); r++) logh_mgr.active[failed[r]] = retry_mgr.active[r];
                }
            }

            if (!failed.empty())
                std::printf("  LogH restart: GAVE UP after %d subdivisions\n", MAX_SUBDIV);
        }

        // Physical energy is the conserved quantity only up to the slow-down: E_now + E_sd = E_0 + integration error
        for (int si = 0; si < n_sub; si++) g_energy_books.E_sd -= sd_J[si];

        // PN-active subsystems: the global diagnostics are Newtonian, so book the change of the members'
        // Newtonian energy, momentum and angular momentum over this advance (Newtonian LogH conserves
        // them; what changed is the PN dynamics, plus GBS error at its tolerance)
        const bool pn_on = g_collisional.pn_order > 0 && g_collisional.c_code > 0.0;
        // SUBSYS_ERR_TOL = x: one SUBSYS_ERR line per subsystem advance whose unbooked energy change (integration
        // error) exceeds x |E0|, with the members' state before the advance (Msun, pc, km/s; scripts/subsys_cases.py
        // reruns it in isolation). PN subsystems book their whole change (E_pn), so they cannot show up in dE/E;
        // the secular paths log the same way (secular binaries incl. Kepler drifts, secular triples)
        const double subsys_log = g_collisional.subsys_err_tol;
        auto log_subsys = [&](const Subsystem& sub, int nb, const char* kind, double d, int si) {
            if (subsys_log <= 0.0 || g_collisional.e_ref <= 0.0 || MPIComm::rank() != 0 ||
                std::fabs(d) <= subsys_log * g_collisional.e_ref) return;
            if (std::strcmp(kind, "unbooked-irk") != 0 && !subsys_err_first(sub.particle_ids)) return;   // Gauss-IRK A/B: every call logged
            std::string msg;
            char buf[96];
            std::snprintf(buf, sizeof(buf), "SUBSYS_ERR step %d %s dE/E0 %.3e type %d n %d dt %.3e a %.4e e %.5f m",
                          g_step_in_progress, kind, d / g_collisional.e_ref, (int)sub.type, nb, dt * TIME_UNIT_MYR,
                          sub.orb.a, sub.orb.e);
            msg = buf;
            for (int b = 0; b < nb; b++) {
                std::snprintf(buf, sizeof(buf), " %.4g", saved_bodies[si][b].m);
                msg += buf;
            }
            msg += " pids";
            for (int b = 0; b < nb; b++) {
                std::snprintf(buf, sizeof(buf), " %d", sub.particle_ids[b]);
                msg += buf;
            }
            msg += " state";
            for (int b = 0; b < nb; b++) {
                const auto& q = saved_bodies[si][b];
                char sb[200];
                auto& sc = StellarPropsCache::get();
                const int kw = sc.type_of(p, sub.particle_ids[b]);
                std::snprintf(sb, sizeof(sb), " [%.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %.17g]", q.m, q.x, q.y, q.z,
                              q.vx, q.vy, q.vz, kw, kw >= 0 ? sc.radius_of(sub.particle_ids[b]) : 0.0);
                msg += sb;
            }
            std::printf("%s\n", msg.c_str());
        };
        if (pn_on || g_eattr.on || subsys_log > 0.0) {
            if (any_retry) mirror.pull(p, 7);   // otherwise the unpack wrote the results (and masses) into the mirror
            for (int si = 0; si < n_sub; si++) {
                const auto& sub = saved_subs[si];
                int nb = sub.n_bodies;
                std::vector<int> idx(nb);   // MSTAR subsystems have more than LOGH_MAX_BODIES members
                bool pn_active = false, ok = true;
                for (int b = 0; b < nb; b++) {
                    idx[b] = g_subsystem_mgr.safe_pid_to_idx(sub.particle_ids[b]);
                    if (idx[b] < 0) { ok = false; break; }
                    if (g_collisional.pn_body(saved_bodies[si][b].m, StellarPropsCache::get().type_of(p, sub.particle_ids[b])))
                        pn_active = true;
                }
                pn_active = pn_active && pn_on;
                if (!ok || (!pn_active && !g_eattr.on && subsys_log <= 0.0)) continue;
                double E_pre = 0.0, E_post = 0.0;
                for (int b = 0; b < nb; b++) {
                    const auto& s0 = saved_bodies[si][b];
                    int i = idx[b] - start;
                    const double m0 = s0.m, m = h_m(i);   // before / after (a collision in the call changes them)
                    double r0[3] = {s0.x, s0.y, s0.z}, v0[3] = {s0.vx, s0.vy, s0.vz};
                    double r1[3] = {h_x(i), h_y(i), h_z(i)}, v1[3] = {h_vx(i), h_vy(i), h_vz(i)};
                    E_pre  += 0.5 * m0 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]);
                    E_post += 0.5 * m * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]);
                    if (pn_active) {
                        g_energy_books.sink_PL(m0, r0, v0);
                        g_energy_books.sink_PL(m, r1, v1, -1.0);
                    }
                    for (int c = b + 1; c < nb; c++) {
                        const auto& s1 = saved_bodies[si][c];
                        int j = idx[c] - start;
                        E_pre  -= G * m0 * s1.m / std::sqrt((s0.x-s1.x)*(s0.x-s1.x) + (s0.y-s1.y)*(s0.y-s1.y) + (s0.z-s1.z)*(s0.z-s1.z));
                        if (m > 0.0 && h_m(j) > 0.0)
                            E_post -= G * m * h_m(j) / std::sqrt((h_x(i)-h_x(j))*(h_x(i)-h_x(j)) + (h_y(i)-h_y(j))*(h_y(i)-h_y(j)) +
                                                                 (h_z(i)-h_z(j))*(h_z(i)-h_z(j)));
                    }
                }
                // Collisions in the call: their energy change coll_J goes to E_merge (finalize_subsystem_collision),
                // their P and L to the P / L books just made here (PN), so the collision books leave them out
                if (pn_active && mst_J[si]) {
                    // MSTAR: only the PN work goes to E_pn; the rest is integration error, left unbooked and logged
                    g_energy_books.E_pn -= pn_J[si];
                    for (auto& c : sub_colls[si]) c.pl_booked = true;
                    const double d = E_post - E_pre - coll_J[si] - pn_J[si] - ext_J[si];
                    log_subsys(sub, nb, "unbooked-mstar", d, si);
                    g_eattr.logh += d; g_eattr.logh_abs += std::fabs(d); g_eattr.n_logh++;
                } else if (pn_active) {
                    g_energy_books.E_pn += E_pre - E_post + coll_J[si] + sd_J[si];   // slow-down jumps: E_sd
                    for (auto& c : sub_colls[si]) c.pl_booked = true;
                } else {
                    // unbooked part (MSTAR with NBODY_MSTAR_TIDE: minus the tide's work, an exchange with the outside
                    // bodies' potential that the global T + U contains)
                    const double d = E_post - E_pre - sd_J[si] - coll_J[si] - ext_J[si];
                    // Gauss-IRK integrations (CASES.md C21) logged as unbooked-irk (a retried one: as its retry left it)
                    const bool irk = !any_retry && si < (int)g_logh_batch.irk_used.size() && g_logh_batch.irk_used[si];
                    log_subsys(sub, nb, irk ? "unbooked-irk" : mst_J[si] ? "unbooked-mstar" : "unbooked", d, si);
                    g_eattr.logh += d; g_eattr.logh_abs += std::fabs(d); g_eattr.n_logh++;
                    if (std::fabs(d) > std::fabs(g_eattr.worst)) {
                        g_eattr.worst = d; g_eattr.worst_n = nb; g_eattr.worst_type = (int)sub.type;
                        g_eattr.worst_pid0 = sub.particle_ids[0]; g_eattr.worst_pid1 = sub.particle_ids[1];
                        g_eattr.worst_a = sub.orb.a; g_eattr.worst_e = sub.orb.e; g_eattr.worst_dt = dt;
                        for (int b = 0; b < 4; b++) g_eattr.worst_m[b] = b < nb ? saved_bodies[si][b].m : 0.0;
                    }
                }
            }
        }

        for (int si = 0; si < n_sub; si++)
            for (const auto& c : sub_colls[si]) g_pending_collisions.push_back(c);

        // Propagate persistent state back from logh_mgr to g_subsystem_mgr
        // (B is always recomputed fresh — only aux_vel and scales need persistence)
        for (int i = 0; i < n_sub; i++) {
            auto& dst = g_subsystem_mgr.active[logh_idx[i]];
            const auto& src = logh_mgr.active[i];
            dst.has_aux_vel = src.has_aux_vel;
            if (src.has_aux_vel) {
                std::memcpy(dst.aux_vel_phys, src.aux_vel_phys,
                            LOGH_MAX_BODIES * 3 * sizeof(double));
            }
            dst.V_scale = src.V_scale;
            dst.R_scale = src.R_scale;
            dst.T_scale = src.T_scale;
            dst.E_scale = src.E_scale;
            dst.scales_set = src.scales_set;
        }
        g_subsys_phase.add(SubsystemPhaseTimes::LOGH_RETRY, phase_clock.lap());
        g_logh_prof = LoghBatchProf();   // retry batches are inside logh_post
    }
    adv_check.verify(start, count);

    // Collisions decided inside the subsystem integrations: books, remnant physics, placeholders
    std::vector<SubsystemCollision> colls = std::move(g_pending_collisions);
    g_pending_collisions.clear();
    if (!colls.empty()) {
        static const int merge_check = []() {
            const char* e = std::getenv("NBODY_MERGE_CHECK");
            return (e && e[0]) ? std::max(1, std::atoi(e)) : (e ? 1 : 0);
        }();
        double e_chk0 = 0.0;
        // Note: during LogH, the colliding pair was already merged to mass M = m_keep + m_gone at its CoM inside
        // LogH (booking nothing yet; c.dE_int = E_sub_after - E_sub_before), and finalize_subsystem_collision now
        // books -c.dE_int - dU_ext PLUS applies & books the remnant mass loss (m_rem - M) and GW recoil kick.
        // Thus across finalize_subsystem_collision itself, Δ(E_full + books) equals (-c.dE_int - dU_ext), whereas
        // across the whole advance + finalize, E_full + books is conserved to the GBS + quadrupole tolerance!
        g_subsystem_mgr.rebuild_pid_to_idx(p);
        for (const auto& c : colls) {
            const int f_idx[2] = {g_subsystem_mgr.safe_pid_to_idx(c.pid_keep),
                                  g_subsystem_mgr.safe_pid_to_idx(c.pid_gone)};
            if (merge_check == 1)
                e_chk0 = compute_pair_focus_energy_for_merge_check(p, f_idx, 2, G, 0.0) + g_energy_books.total_sink();
            else if (merge_check >= 2)
                e_chk0 = compute_full_system_energy_for_merge_check(p, G, 0.0) + g_energy_books.total_sink();
            const double em0 = g_energy_books.E_merge;
            finalize_subsystem_collision(c, p, g_subsystem_mgr, g_energy_books, G, g_collisional.c_code);
            if (merge_check && MPIComm::rank() == 0) {
                const double e_chk1 = ((merge_check == 1)
                    ? compute_pair_focus_energy_for_merge_check(p, f_idx, 2, G, 0.0)
                    : compute_full_system_energy_for_merge_check(p, G, 0.0)) + g_energy_books.total_sink();
                // Subtract the (-c.dE_int - dU_ext) part that happened during LogH before `e_chk0` was sampled,
                // leaving the exact remnant-physics & external-potential booking residual (must be 0 to roundoff!):
                const double d_rem_balance = (e_chk1 - e_chk0) + c.dE_int;
                std::printf("SUBSYS_MERGE_CHECK depth %d pids %d %d type %d m %.4g+%.4g->%.4g dE_rem+dU_ext %.6e dE_int %.6e dE_merge %.9e\n",
                            g_profiler.cur_depth, c.pid_keep, c.pid_gone, (int)c.type, c.m_keep, c.m_gone,
                            collision_remnant_mass(c.type, c.kw_keep, c.m_keep, c.kw_gone, c.m_gone),
                            d_rem_balance, c.dE_int, g_energy_books.E_merge - em0);
            } else if (merge_check == 1) {
                compute_pair_focus_energy_for_merge_check(p, f_idx, 2, G, 0.0);
            } else if (merge_check >= 2) {
                compute_full_system_energy_for_merge_check(p, G, 0.0);
            }
        }
        g_subsystem_mgr.step_subsys_collisions += (int)colls.size();
        g_subsystem_mgr.update_particle_flags(p);
    }

    // INTEGER_POSITIONS: the drift takes positions from the integer coordinates, but the subsystem integrators
    // (LogH / SDAR, Kepler, secular) wrote the double positions of the members they advanced. Their integer
    // coordinates follow those positions here; otherwise a member's next field drift restarted from the position it
    // had before the advance (200k, 10 % binaries: |dE/E| 2e-7 against 1.4e-11 with double positions)
    if (use_integer_positions) {
        g_subsystem_mgr.rebuild_pid_to_idx(p);
        std::vector<int> idx;
        for (int s : eligible) {
            if (s >= (int)g_subsystem_mgr.active.size()) continue;
            for (int pid : g_subsystem_mgr.active[s].particle_ids) {
                const int i = g_subsystem_mgr.safe_pid_to_idx(pid);
                if (i >= 0) idx.push_back(i);
            }
        }
        if (!idx.empty()) {
            DeviceStaging& st = DeviceStaging::get<6>();
            st.reserve((int)idx.size(), 1);
            std::copy(idx.begin(), idx.end(), st.h_idx.data());
            st.upload_idx((int)idx.size());
            auto d_idx = raw(st.d_idx);
            auto px = raw(p.x), py = raw(p.y), pz = raw(p.z);
            auto pix = raw(p.ix), piy = raw(p.iy), piz = raw(p.iz);
            const double inv = int_pos_inv_scale;
            xfor("int_pos_sync", (int)idx.size(), KOKKOS_LAMBDA(int k) {
                const int i = d_idx(k);
                pix(i) = llrint(px(i) * inv);
                piy(i) = llrint(py(i) * inv);
                piz(i) = llrint(pz(i) * inv);
            });
        }
    }
}
#endif

// NBODY_ELEDGER: the subsystem advances with their members' energy change against the books (see EnergyLedger)
void advance_subsystems_in_range(Particles& p, int start, int count, double G, double dt) {
#ifdef ENABLE_COLLISIONAL
    static const bool ledger_on = std::getenv("NBODY_ELEDGER") != nullptr;
    if (!ledger_on || !p.collisional || g_subsystem_mgr.active.empty() || MPIComm::size() > 1 ||
        !ledger_has_active_frame()) {
        advance_subsystems_in_range_impl(p, start, count, G, dt);
        return;
    }
    ledger_advance_subsystems_in_range(p, start, count, G, dt);
#else
    (void)p; (void)start; (void)count; (void)G; (void)dt;
#endif
}
