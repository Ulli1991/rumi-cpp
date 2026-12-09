#include "small_for.h"
#include "n2_sinkset.h"
#include "integrator_internal.h"
#include "forces.h"
#include "constants.h"
#include "mpi_comm.h"
#include "profiling.h"
#include "tree.h"
#include "fmm.h"
#include "fmm_let.h"
#include "domain_particles.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "post_newtonian_core.h"
#include "stellar_cache.h"
#include "subsystem.h"
#include "cm_tide.h"
#endif
#include <Kokkos_Core.hpp>
#include <cmath>
#include <vector>

// TILE_SIZE defined in constants.h

// =============================================================================
// Distributed force + timestep computation for between-step updates
// Each rank computes for its slice [my_start, my_count) from ALL N particles
// Then allgather both accelerations and timestep values
// Uses tiled GPU kernel with shared memory for efficiency
// =============================================================================
namespace {
void apply_va_timestep_clamp(Particles& p, int i0, int ni, double eta) {
    if (ni <= 0) return;
    double eta_va = eta;
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) eta_va = g_collisional.eta_va;
#endif
    if (!(eta_va > 0.0)) return;
    const bool coll = p.collisional;
    RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
    RawView pvx{p.vx.data()}, pvy{p.vy.data()}, pvz{p.vz.data()};
    RawView pdt{p.dt_adapt.data()};
    small_for("acc_dt_va_clamp", ni, KOKKOS_LAMBDA(int ii) {
        const int i = i0 + ii;
        const double a2 = pax(i) * pax(i) + pay(i) * pay(i) + paz(i) * paz(i);
        const double v2 = pvx(i) * pvx(i) + pvy(i) * pvy(i) + pvz(i) * pvz(i);
        if (coll) {
            const double a_mag = Kokkos::sqrt(a2), v_mag = Kokkos::sqrt(v2);
            if (a_mag > EPS && v_mag > EPS) pdt(i) = Kokkos::fmin(pdt(i), eta_va * v_mag / a_mag);
        } else if (a2 > 0.0) {
            pdt(i) = Kokkos::fmin(pdt(i), eta_va * Kokkos::sqrt((v2 + EPS) / a2));
        }
    });
}
}  // namespace

void compute_global_acceleration_and_timestep(Particles& p, double G, double soft2, double eta) {
    const int N = p.N;
    if (N <= 0) return;
    if (use_fmm && N >= fmm_threshold) {
        double eta_j = 0.0;
#ifdef ENABLE_COLLISIONAL
        if (p.collisional) eta_j = g_collisional.eta_jerk;
#endif
        if (compute_timestep_min_only(p, 0, N, G, soft2, eta, -1, -1, eta_j > 0.0)) {
            if (eta_j > 0.0) fmm_self_acceleration_and_jerk(p, 0, N, G, soft2, false, eta_j);
            else             fmm_self_acceleration_range(p, 0, N, G, soft2);
            apply_va_timestep_clamp(p, 0, N, eta);
            return;
        }
    }
    compute_acceleration_and_timestep(p, G, soft2, eta);
}

void compute_acceleration_and_timestep_distributed(DistributedParticles& dp,
                                                 double G, double soft2, double eta) {
#ifdef USE_MPI
    if (MPIComm::size() == 1) {
        compute_global_acceleration_and_timestep(dp.local, G, soft2, eta);
        return;
    }

    const int N = dp.N_total;
    const int my_start = dp.my_start;
    const int my_count = dp.my_count;

    if (use_fmm && N >= fmm_threshold) {
        double eta_j = 0.0;
#ifdef ENABLE_COLLISIONAL
        if (dp.local.collisional) eta_j = g_collisional.eta_jerk;
#endif
        if (compute_timestep_min_only_distributed(dp, 0, N, G, soft2, eta, eta_j > 0.0)) {
            if (eta_j > 0.0) fmm_self_acceleration_and_jerk_distributed(dp, 0, N, G, soft2, false, eta_j);
            else             fmm_self_acceleration_distributed(dp, 0, N, G, soft2);
            apply_va_timestep_clamp(dp.local, 0, N, eta);
            Kokkos::fence();
            return;
        }
    }

    if (my_count == 0) {
        dp.allgather_dt_acc_subset(0, N);
        return;
    }

    n2_detail::SinkSetScope n2_set(N);
    acceleration_and_timestep_range(dp.local, my_start, my_count, 0, N, G, soft2, eta);
    Kokkos::fence("integrator.cpp:104");

    // Accelerations and time steps in one collective
    dp.allgather_dt_acc_subset(0, N);
#else
    compute_global_acceleration_and_timestep(dp.local, G, soft2, eta);
#endif
}


// Debug: check for duplicate positions in the global tail of the particle array
// Uses FULL array copy (not subview) to match diagnostic's copy method
// Helper: drift positions for [start, start+count)
// Not static - also used by distributed FSI
void drift(Particles& p, int start, int count, double dt) {
    RawView px{p.x.data()}, py{p.y.data()}, pz{p.z.data()};
    RawView pvx{p.vx.data()}, pvy{p.vy.data()}, pvz{p.vz.data()};
    if (use_integer_positions) {
        auto pix = raw(p.ix); auto piy = raw(p.iy); auto piz = raw(p.iz);
        double scale = int_pos_scale;
        double inv_scale = int_pos_inv_scale;
        small_for("drift_int", count, KOKKOS_LAMBDA(int ii) {
            int i = start + ii;
            pix(i) += llrint(pvx(i) * dt * inv_scale);
            piy(i) += llrint(pvy(i) * dt * inv_scale);
            piz(i) += llrint(pvz(i) * dt * inv_scale);
            px(i) = (double)pix(i) * scale;
            py(i) = (double)piy(i) * scale;
            pz(i) = (double)piz(i) * scale;
        });
    } else {
        small_for("drift", count, KOKKOS_LAMBDA(int ii) {
            int i = start + ii;
            px(i) += pvx(i) * dt;
            py(i) += pvy(i) * dt;
            pz(i) += pvz(i) * dt;
        });
    }
    // No fence - next operation will handle dependency
}


void drift_field_only(Particles& p, int start, int count, double dt) {
#ifdef ENABLE_COLLISIONAL
    if (!p.collisional) {
        drift(p, start, count, dt);
        return;
    }
    RawView px{p.x.data()}, py{p.y.data()}, pz{p.z.data()};
    RawView pvx{p.vx.data()}, pvy{p.vy.data()}, pvz{p.vz.data()};
    auto p_sid = raw(p.subsystem_id);
    if (use_integer_positions) {
        auto pix = raw(p.ix); auto piy = raw(p.iy); auto piz = raw(p.iz);
        double scale = int_pos_scale;
        double inv_scale = int_pos_inv_scale;
        small_for("drift_field_int", count, KOKKOS_LAMBDA(int ii) {
            int i = start + ii;
            if (p_sid(i) >= 0) return;  // skip subsystem members
            pix(i) += llrint(pvx(i) * dt * inv_scale);
            piy(i) += llrint(pvy(i) * dt * inv_scale);
            piz(i) += llrint(pvz(i) * dt * inv_scale);
            px(i) = (double)pix(i) * scale;
            py(i) = (double)piy(i) * scale;
            pz(i) = (double)piz(i) * scale;
        });
    } else {
        small_for("drift_field", count, KOKKOS_LAMBDA(int ii) {
            int i = start + ii;
            if (p_sid(i) >= 0) return;  // skip subsystem members
            px(i) += pvx(i) * dt;
            py(i) += pvy(i) * dt;
            pz(i) += pvz(i) * dt;
        });
    }
#else
    drift(p, start, count, dt);
#endif
}

namespace {
uint64_t g_fmm_rot_call = 0;

FmmParams make_fmm_params(Particles& p, double G, double soft2) {
    FmmParams prm;
    prm.p = fmm_order;
    prm.p_grad = fmm_grad_order;
    prm.theta = fmm_theta;
    prm.n_leaf = fmm_n_leaf;
    prm.grid_rotations = fmm_grid_rotations;
    if (fmm_grid_rotations > 0) prm.seed = 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL * (++g_fmm_rot_call);
    prm.kernel = (g_softening.spline && soft2 > 0.0) ? 2 : 0;
    prm.eps = prm.kernel == 2 ? std::sqrt(soft2) : 0.0;
    prm.G = G;
    prm.min_far_sep = std::max(prm.min_far_sep, fmm_min_far_sep);
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        double sub_sep = 1.05 * g_subsystem_mgr.max_member_separation(p);
#ifdef USE_MPI
        if (MPIComm::domain_local_mode() && MPIComm::is_distributed()) {
            double glob_sep = sub_sep;
            MPI_Allreduce(&sub_sep, &glob_sep, 1, MPI_DOUBLE, MPI_MAX, MPIComm::comm());
            sub_sep = glob_sep;
        }
#endif
        prm.min_far_sep = std::max(prm.min_far_sep, sub_sep);
    }
#else
    (void)p;
#endif
    return prm;
}

Kokkos::View<int*> fmm_sid_view(Particles& p) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) return p.subsystem_id;
#else
    (void)p;
#endif
    return Kokkos::View<int*>();
}

void fmm_self_acceleration(Particles& p, const Kokkos::View<double*>& x, const Kokkos::View<double*>& y,
                           const Kokkos::View<double*>& z, int start, int count, double G, double soft2) {
    const FmmParams prm = make_fmm_params(p, G, soft2);
    fmm_accelerations(x, y, z, p.mass, fmm_sid_view(p), start, count, prm, p.ax, p.ay, p.az);
}
}  // namespace

void fmm_potential_range(const Particles& p, int start, int count, double G, double soft2,
                         Kokkos::View<double*> phi, int sink_i0, int sink_n) {
    if (count <= 0) return;
    FmmParams prm;
    prm.p = fmm_order;
    prm.theta = fmm_theta;
    prm.n_leaf = fmm_n_leaf;
    prm.grid_rotations = fmm_grid_rotations;
    prm.seed = 0x9e3779b97f4a7c15ULL;   // fixed seed: potential U(x) is a pure state function & 0-ulp rank-invariant
    prm.kernel = (g_softening.spline && soft2 > 0.0) ? 2 : 0;
    prm.eps = prm.kernel == 2 ? std::sqrt(soft2) : 0.0;
    prm.G = G;
    prm.min_far_sep = std::max(prm.min_far_sep, fmm_min_far_sep);
    fmm_potential(p.x, p.y, p.z, p.mass, start, count, prm, phi, nullptr, sink_i0, sink_n);
}

void fmm_potential_mbar_range(const Particles& p, const Kokkos::View<double*>& mbar, int start, int count, double G,
                              Kokkos::View<double*> phi, int sink_i0, int sink_n) {
    if (count <= 0) return;
    FmmParams prm;
    prm.p = fmm_order;
    prm.theta = fmm_theta;
    prm.n_leaf = fmm_n_leaf;
    prm.grid_rotations = 0;
    prm.seed = 0x9e3779b97f4a7c15ULL;
    prm.kernel = 0;
    prm.eps = 0.0;
    prm.G = G;
    prm.min_far_sep = std::max(prm.min_far_sep, fmm_min_far_sep);
    fmm_potential(p.x, p.y, p.z, mbar, start, count, prm, phi, nullptr, sink_i0, sink_n);
}

void fmm_self_acceleration_range(Particles& p, int start, int count, double G, double soft2) {
    fmm_self_acceleration(p, p.x, p.y, p.z, start, count, G, soft2);
}

void fmm_self_acceleration_and_grad_mag(Particles& p, int start, int count, double G, double soft2) {
    if (count <= 0) return;
    const FmmParams prm = make_fmm_params(p, G, soft2);
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), start, count, prm,
                                   GRAD_COEFF, p.ax, p.ay, p.az,
                                   p.scratch1, p.scratch2, p.scratch3, -1);
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
        RawView gm{p.grad_mag.data()};
        small_for("fmm_grad_mag_only", count, KOKKOS_LAMBDA(int ii) {
            const int i = start + ii;
            const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
            gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
        });
    }
#endif
}

void fmm_self_acceleration_and_grad_mag_distributed(DistributedParticles& dp, int start, int count,
                                                    double G, double soft2) {
    if (count <= 0) return;
    Particles& p = dp.local;
    const FmmParams prm = make_fmm_params(p, G, soft2);
    int slice_start = start, slice_count = count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    auto sync_pass1 = [&]() {
        if (use_nonblocking_mpi) {
            dp.iallgather_accelerations_subset(start, count, 0);
            dp.wait_and_unpack_accelerations(start, count, 0);
        } else {
            dp.allgather_accelerations_subset(start, count);
        }
    };
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), start, count, prm,
                                   GRAD_COEFF, p.ax, p.ay, p.az,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   {}, {}, {}, slice_start, slice_count, sync_pass1);
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        if (slice_count > 0) {
            RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
            RawView gm{p.grad_mag.data()};
            small_for("fmm_grad_mag_only_dist", slice_count, KOKKOS_LAMBDA(int ii) {
                const int i = slice_start + ii;
                const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
                gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
            });
            Kokkos::fence();
        }
        const int f[1] = {4};
        dp.allgather_fields(&start, &count, 1, f, 1);
    }
#endif
}

void fmm_self_acceleration_and_jerk(Particles& p, int start, int count, double G, double soft2,
                                    bool want_grad_mag, double eta_jerk) {
    if (count <= 0) return;
    const FmmParams prm = make_fmm_params(p, G, soft2);
    Kokkos::View<double*> empty_v;
    fmm_accelerations_grad_and_jerk(p.x, p.y, p.z, p.mass, fmm_sid_view(p),
                                    p.vx, p.vy, p.vz, start, count, prm, GRAD_COEFF,
                                    p.ax, p.ay, p.az,
                                    want_grad_mag ? p.scratch1 : empty_v,
                                    want_grad_mag ? p.scratch2 : empty_v,
                                    want_grad_mag ? p.scratch3 : empty_v,
                                    p.scratch4, p.scratch5, p.scratch6);
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
        RawView jx{p.scratch4.data()}, jy{p.scratch5.data()}, jz{p.scratch6.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
        RawView gm{p.grad_mag.data()}, pdt{p.dt_adapt.data()};
        small_for("fmm_jerk_dt_clamp", count, KOKKOS_LAMBDA(int ii) {
            const int i = start + ii;
            if (want_grad_mag) {
                const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
                gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
            }
            if (eta_jerk > 0.0) {
                const double a_mag = Kokkos::sqrt(ax(i) * ax(i) + ay(i) * ay(i) + az(i) * az(i));
                const double j_mag = Kokkos::sqrt(jx(i) * jx(i) + jy(i) * jy(i) + jz(i) * jz(i));
                if (j_mag > EPS && a_mag > EPS) pdt(i) = Kokkos::fmin(pdt(i), eta_jerk * a_mag / j_mag);
            }
        });
    }
#else
    (void)want_grad_mag; (void)eta_jerk;
#endif
}

void fmm_self_acceleration_and_jerk_distributed(DistributedParticles& dp, int start, int count, double G, double soft2,
                                                bool want_grad_mag, double eta_jerk) {
    if (count <= 0) return;
    Particles& p = dp.local;
    const FmmParams prm = make_fmm_params(p, G, soft2);
    int slice_start = start, slice_count = count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    auto sync_pass1 = [&]() {
        if (use_nonblocking_mpi) {
            dp.iallgather_accelerations_subset(start, count, 0);
            dp.wait_and_unpack_accelerations(start, count, 0);
        } else {
            dp.allgather_accelerations_subset(start, count);
        }
    };
    Kokkos::View<double*> empty_v;
    fmm_accelerations_grad_and_jerk(p.x, p.y, p.z, p.mass, fmm_sid_view(p),
                                    p.vx, p.vy, p.vz, start, count, prm, GRAD_COEFF,
                                    p.ax, p.ay, p.az,
                                    want_grad_mag ? p.scratch1 : empty_v,
                                    want_grad_mag ? p.scratch2 : empty_v,
                                    want_grad_mag ? p.scratch3 : empty_v,
                                    p.scratch4, p.scratch5, p.scratch6,
                                    nullptr, slice_start, slice_count,
                                    want_grad_mag ? std::function<void()>(sync_pass1) : std::function<void()>());
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        if (slice_count > 0) {
            RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
            RawView jx{p.scratch4.data()}, jy{p.scratch5.data()}, jz{p.scratch6.data()};
            RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
            RawView gm{p.grad_mag.data()}, pdt{p.dt_adapt.data()};
            small_for("fmm_jerk_dt_clamp_dist", slice_count, KOKKOS_LAMBDA(int ii) {
                const int i = slice_start + ii;
                if (want_grad_mag) {
                    const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
                    gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
                }
                if (eta_jerk > 0.0) {
                    const double a_mag = Kokkos::sqrt(ax(i) * ax(i) + ay(i) * ay(i) + az(i) * az(i));
                    const double j_mag = Kokkos::sqrt(jx(i) * jx(i) + jy(i) * jy(i) + jz(i) * jz(i));
                    if (j_mag > EPS && a_mag > EPS) pdt(i) = Kokkos::fmin(pdt(i), eta_jerk * a_mag / j_mag);
                }
            });
            Kokkos::fence();
        }
        if (want_grad_mag) {
            // ax..az were already allgathered inside sync_pass1; now sync grad_mag + updated dt_adapt
            const int f[1] = {4};
            dp.allgather_fields(&start, &count, 1, f, 1);
            dp.allgather_timestep_subset(start, count);
        } else {
            // Sync both dt_adapt and ax..az in one collective!
            dp.allgather_dt_acc_subset(start, count);
        }
        return;
    }
#else
    (void)want_grad_mag; (void)eta_jerk;
#endif
    if (!want_grad_mag) sync_pass1();
}

void fmm_self_acceleration_distributed(DistributedParticles& dp, int start, int count, double G, double soft2) {
    if (count <= 0) return;
    Particles& p = dp.local;
    const FmmParams prm = make_fmm_params(p, G, soft2);
    int slice_start = start, slice_count = count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    fmm_accelerations(p.x, p.y, p.z, p.mass, fmm_sid_view(p), start, count, prm,
                      p.ax, p.ay, p.az, nullptr, slice_start, slice_count);
    Kokkos::fence();
    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(start, count, 0);
        dp.wait_and_unpack_accelerations(start, count, 0);
    } else {
        dp.allgather_accelerations_subset(start, count);
    }
}

void fmm_self_acceleration_and_gradient_distributed(DistributedParticles& dp, int start, int count,
                                                    double G, double soft2, double dt) {
    if (count <= 0) return;
    Particles& p = dp.local;
    const FmmParams prm = make_fmm_params(p, G, soft2);
    int slice_start = start, slice_count = count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    auto sync_pass1 = [&]() {
        if (use_nonblocking_mpi) {
            dp.iallgather_accelerations_subset(start, count, 0);
            dp.wait_and_unpack_accelerations(start, count, 0);
        } else {
            dp.allgather_accelerations_subset(start, count);
        }
    };
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), start, count, prm,
                                   dt * dt * GRAD_COEFF, p.ax, p.ay, p.az,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   {}, {}, {}, slice_start, slice_count, sync_pass1);
    if (slice_count > 0) {
        RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
        RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
        const double inv_dt2 = 1.0 / (dt * dt);
        small_for("fmm_grad_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
            pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
            if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
        });
#else
        small_for("fmm_grad_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
        });
#endif
        Kokkos::fence();
    }
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        const int f[4] = {1, 2, 3, 4};
        dp.allgather_fields(&start, &count, 1, f, 4);
        return;
    }
#endif
    dp.allgather_accelerations_subset(start, count);
}

void fmm_cross_acceleration(Particles& p, int slow_start, int slow_count, int fast_count, double G, double soft2) {
    if (slow_count <= 0 || fast_count <= 0) return;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cross_split = slow_count;
    fmm_accelerations(p.x, p.y, p.z, p.mass, fmm_sid_view(p), slow_start, slow_count + fast_count,
                      prm, p.ax, p.ay, p.az);
}

void fmm_cross_acceleration_distributed(DistributedParticles& dp, int slow_start, int slow_count, int fast_count,
                                        double G, double soft2) {
    if (slow_count <= 0 || fast_count <= 0) return;
    Particles& p = dp.local;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cross_split = slow_count;
    const int tot = slow_count + fast_count;
    int slice_start = slow_start, slice_count = tot;
    dp.get_force_slice(slow_start, tot, slice_start, slice_count);
    fmm_accelerations(p.x, p.y, p.z, p.mass, fmm_sid_view(p), slow_start, tot,
                      prm, p.ax, p.ay, p.az, nullptr, slice_start, slice_count);
    Kokkos::fence();
    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(slow_start, tot, 0);
        dp.wait_and_unpack_accelerations(slow_start, tot, 0);
    } else {
        dp.allgather_accelerations_subset(slow_start, tot);
    }
}

void fmm_cross_acceleration_and_gradient(Particles& p, int slow_start, int slow_count, int fast_count,
                                         double G, double soft2, double dt) {
    if (slow_count <= 0 || fast_count <= 0) return;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cross_split = slow_count;
    const int tot = slow_count + fast_count;
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), slow_start, tot,
                                   prm, dt * dt * GRAD_COEFF, p.ax, p.ay, p.az,
                                   p.scratch1, p.scratch2, p.scratch3, -1);
    RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
    RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
    RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
    const double inv_dt2 = 1.0 / (dt * dt);
    small_for("fmm_cross_grad_apply", tot, KOKKOS_LAMBDA(int ii) {
        const int i = slow_start + ii;
        const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
        pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
        if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
    });
#else
    small_for("fmm_cross_grad_apply", tot, KOKKOS_LAMBDA(int ii) {
        const int i = slow_start + ii;
        pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
    });
#endif
}

void fmm_cross_acceleration_and_gradient_distributed(DistributedParticles& dp, int slow_start, int slow_count,
                                                     int fast_count, double G, double soft2, double dt) {
    if (slow_count <= 0 || fast_count <= 0) return;
    Particles& p = dp.local;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cross_split = slow_count;
    const int tot = slow_count + fast_count;
    int slice_start = slow_start, slice_count = tot;
    dp.get_force_slice(slow_start, tot, slice_start, slice_count);
    auto sync_pass1 = [&]() {
        if (use_nonblocking_mpi) {
            dp.iallgather_accelerations_subset(slow_start, tot, 0);
            dp.wait_and_unpack_accelerations(slow_start, tot, 0);
        } else {
            dp.allgather_accelerations_subset(slow_start, tot);
        }
    };
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), slow_start, tot,
                                   prm, dt * dt * GRAD_COEFF, p.ax, p.ay, p.az,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   {}, {}, {}, slice_start, slice_count, sync_pass1);
    if (slice_count > 0) {
        RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
        RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
        const double inv_dt2 = 1.0 / (dt * dt);
        small_for("fmm_cross_grad_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
            pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
            if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
        });
#else
        small_for("fmm_cross_grad_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
        });
#endif
        Kokkos::fence();
    }
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        const int f[4] = {1, 2, 3, 4};
        dp.allgather_fields(&slow_start, &tot, 1, f, 4);
        return;
    }
#endif
    dp.allgather_accelerations_subset(slow_start, tot);
}

void fmm_cross_gradient_from_snapshot(Particles& p, int slow_start, int slow_count, int fast_count,
                                      const Kokkos::View<double*>& snap_ax, const Kokkos::View<double*>& snap_ay,
                                      const Kokkos::View<double*>& snap_az, double G, double soft2, double dt) {
    if (slow_count <= 0 || fast_count <= 0) return;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cross_split = slow_count;
    const int tot = slow_count + fast_count;
    // Pass 1 writes S<->F cross accelerations into scratch4..6 (leaving p.ax..az untouched!), while Pass 2 contracts
    // the bipartite Jacobian against snap_ax..az into scratch1..3.
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), slow_start, tot,
                                   prm, dt * dt * GRAD_COEFF, p.scratch4, p.scratch5, p.scratch6,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   snap_ax, snap_ay, snap_az);
    RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
    RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
    RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
    const double inv_dt2 = 1.0 / (dt * dt);
    small_for("fmm_cross_snap_apply", tot, KOKKOS_LAMBDA(int ii) {
        const int i = slow_start + ii;
        const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
        pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
        if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
    });
#else
    small_for("fmm_cross_snap_apply", tot, KOKKOS_LAMBDA(int ii) {
        const int i = slow_start + ii;
        pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
    });
#endif
}

void fmm_cross_gradient_from_snapshot_distributed(DistributedParticles& dp, int slow_start, int slow_count,
                                                  int fast_count, const Kokkos::View<double*>& snap_ax,
                                                  const Kokkos::View<double*>& snap_ay,
                                                  const Kokkos::View<double*>& snap_az,
                                                  double G, double soft2, double dt) {
    if (slow_count <= 0 || fast_count <= 0) return;
    Particles& p = dp.local;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cross_split = slow_count;
    const int tot = slow_count + fast_count;
    int slice_start = slow_start, slice_count = tot;
    dp.get_force_slice(slow_start, tot, slice_start, slice_count);
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), slow_start, tot,
                                   prm, dt * dt * GRAD_COEFF, p.scratch4, p.scratch5, p.scratch6,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   snap_ax, snap_ay, snap_az, slice_start, slice_count);
    if (slice_count > 0) {
        RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
        RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
        const double inv_dt2 = 1.0 / (dt * dt);
        small_for("fmm_cross_snap_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
            pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
            if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
        });
#else
        small_for("fmm_cross_snap_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
        });
#endif
        Kokkos::fence();
    }
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        const int f[4] = {1, 2, 3, 4};
        dp.allgather_fields(&slow_start, &tot, 1, f, 4);
        return;
    }
#endif
    dp.allgather_accelerations_subset(slow_start, tot);
}

void fmm_cc_inter_acceleration(Particles& p, int fast_start, int fast_count, const int* cid, double G, double soft2) {
    if (fast_count <= 0) return;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cid = cid;
    prm.accumulate_ax = true;
    fmm_accelerations(p.x, p.y, p.z, p.mass, fmm_sid_view(p), fast_start, fast_count,
                      prm, p.ax, p.ay, p.az);
}

void fmm_cc_inter_acceleration_distributed(DistributedParticles& dp, int fast_start, int fast_count, const int* cid,
                                           double G, double soft2) {
    if (fast_count <= 0) return;
    Particles& p = dp.local;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cid = cid;
    prm.accumulate_ax = true;
    int slice_start = fast_start, slice_count = fast_count;
    dp.get_force_slice(fast_start, fast_count, slice_start, slice_count);
    fmm_accelerations(p.x, p.y, p.z, p.mass, fmm_sid_view(p), fast_start, fast_count,
                      prm, p.ax, p.ay, p.az, nullptr, slice_start, slice_count);
    Kokkos::fence();
    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(fast_start, fast_count, 0);
        dp.wait_and_unpack_accelerations(fast_start, fast_count, 0);
    } else {
        dp.allgather_accelerations_subset(fast_start, fast_count);
    }
}

void fmm_cc_inter_gradient_from_snapshot(Particles& p, int fast_start, int fast_count, const int* cid,
                                         const Kokkos::View<double*>& snap_ax, const Kokkos::View<double*>& snap_ay,
                                         const Kokkos::View<double*>& snap_az, double G, double soft2, double dt) {
    if (fast_count <= 0) return;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cid = cid;
    // Pass 1 writes inter-component accelerations into scratch4..6 (leaving p.ax..az untouched), while Pass 2
    // contracts the cid-excluded Jacobian against snap_ax..az into scratch1..3 (matching GradCidK).
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), fast_start, fast_count,
                                   prm, dt * dt * GRAD_COEFF, p.scratch4, p.scratch5, p.scratch6,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   snap_ax, snap_ay, snap_az);
    RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
    RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
    small_for("fmm_cc_inter_snap_apply", fast_count, KOKKOS_LAMBDA(int ii) {
        const int i = fast_start + ii;
        pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
    });
}

void fmm_cc_inter_gradient_from_snapshot_distributed(DistributedParticles& dp, int fast_start, int fast_count,
                                                     const int* cid, const Kokkos::View<double*>& snap_ax,
                                                     const Kokkos::View<double*>& snap_ay,
                                                     const Kokkos::View<double*>& snap_az,
                                                     double G, double soft2, double dt) {
    if (fast_count <= 0) return;
    Particles& p = dp.local;
    FmmParams prm = make_fmm_params(p, G, soft2);
    prm.cid = cid;
    int slice_start = fast_start, slice_count = fast_count;
    dp.get_force_slice(fast_start, fast_count, slice_start, slice_count);
    fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), fast_start, fast_count,
                                   prm, dt * dt * GRAD_COEFF, p.scratch4, p.scratch5, p.scratch6,
                                   p.scratch1, p.scratch2, p.scratch3, -1, nullptr,
                                   snap_ax, snap_ay, snap_az, slice_start, slice_count);
    if (slice_count > 0) {
        RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
        small_for("fmm_cc_inter_snap_apply_dist", slice_count, KOKKOS_LAMBDA(int ii) {
            const int i = slice_start + ii;
            pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
        });
        Kokkos::fence();
    }
    dp.allgather_accelerations_subset(fast_start, fast_count);
}

void fsi_step(Particles& p, int start, int count,
              double G, double soft2, double dt, bool forces_valid,
              bool force_direct_n2) {
    g_subset_hist.record(SubsetHistogram::FSI_STEP, count);
    bool tree_mode = !force_direct_n2 && (use_tree && count >= tree_threshold);
    bool fmm_mode = !force_direct_n2 && (use_fmm && count >= fmm_threshold);
    bool tree_built = false;
#ifdef ENABLE_COLLISIONAL
    cm_tide::KickSrcScope cmt_src(start, count, dt, G);   // self kicks: the set is its own source
#endif

    // U kick (dt/6)
    if (forces_valid) {
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (fmm_mode) {
        g_profiler.start();
        fmm_self_acceleration(p, p.x, p.y, p.z, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (tree_mode) {
        g_profiler.start();
        g_octree.n_leaf = tree_n_leaf;
        g_octree.grad_dipole = tree_grad_dipole;
        g_octree.n_group = tree_n_group;
        g_octree.build(p, start, count, tree_theta);
        tree_self_acceleration(p, g_octree, start, count, G, soft2);
        tree_momentum_correction(p, start, count);
        tree_built = true;
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else {
        g_profiler.start();
        self_acceleration(p, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE, (long long)count * count);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // H_S (dt/2) then T' drift (dt/2) — Rantala et al. 2023, Algorithm 1 ordering
    g_profiler.start();
#ifdef ENABLE_COLLISIONAL
    if (p.collisional && !g_subsystem_mgr.active.empty()) {
        advance_subsystems_in_range(p, start, count, G, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
        g_profiler.start();
        drift_field_only(p, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else
#endif
    {
        drift(p, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // U-tilde kick (2dt/3)
    if (fmm_mode) {
        // Conservative geometric-center FMM + Rantala et al. (2021) exact analytical FSI gradient on one frozen tree
        // (fmm-fsi-lean Theorem 5): a_tilde_i = a_i + (dt^2 / 24) (1/m_i) d/dx_i (1/2 sum_j m_j |a_j|^2).
        g_profiler.start();
        const FmmParams prm = make_fmm_params(p, G, soft2);
        fmm_accelerations_and_gradient(p.x, p.y, p.z, p.mass, fmm_sid_view(p), start, count, prm,
                                       dt * dt * GRAD_COEFF, p.ax, p.ay, p.az,
                                       p.scratch1, p.scratch2, p.scratch3);
        RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
        RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
        const double inv_dt2 = 1.0 / (dt * dt);
        small_for("fmm_grad_apply", count, KOKKOS_LAMBDA(int ii) {
            const int i = start + ii;
            const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
            pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
            if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
        });
#else
        small_for("fmm_grad_apply", count, KOKKOS_LAMBDA(int ii) {
            const int i = start + ii;
            pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
        });
#endif
        g_profiler.stop(StepProfiler::SELF_GRAD);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (tree_mode) {
        g_profiler.start();
        if (!tree_built) {
            g_octree.n_leaf = tree_n_leaf;
            g_octree.grad_dipole = tree_grad_dipole;
            g_octree.n_group = tree_n_group;
            g_octree.build(p, start, count, tree_theta);
            tree_built = true;
        } else {
            g_octree.refresh_positions(p);
        }
        tree_self_acceleration(p, g_octree, start, count, G, soft2);
        tree_momentum_correction(p, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        g_octree.compute_cell_accelerations(p);   // FSI gradient term, as in fsi_step_distributed
        tree_self_gradient_correction(p, g_octree, G, soft2, dt);
        tree_momentum_correction(p, start, count);
        g_profiler.stop(StepProfiler::SELF_GRAD);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else {
        g_profiler.start();
        self_acceleration(p, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE, (long long)count * count);
        g_profiler.start();
        self_gradient_correction(p, start, count, G, soft2, dt);
        g_profiler.stop(StepProfiler::SELF_GRAD, (long long)count * count);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // H_S (dt/2) then T' drift (dt/2) — Rantala et al. 2023, Algorithm 1 ordering
    g_profiler.start();
#ifdef ENABLE_COLLISIONAL
    if (p.collisional && !g_subsystem_mgr.active.empty()) {
        advance_subsystems_in_range(p, start, count, G, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
        g_profiler.start();
        drift_field_only(p, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else
#endif
    {
        drift(p, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // U kick (dt/6)
    if (fmm_mode) {
        g_profiler.start();
        fmm_self_acceleration(p, p.x, p.y, p.z, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (tree_mode) {
        g_profiler.start();
        g_octree.refresh_positions(p);
        tree_self_acceleration(p, g_octree, start, count, G, soft2);
        tree_momentum_correction(p, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else {
        g_profiler.start();
        self_acceleration(p, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE, (long long)count * count);
        g_profiler.start();
        force_err_inject(p, start, count, count);
        kick_velocities(p, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }
}

#ifdef ENABLE_COLLISIONAL
// NBODY_MSTAR_TIDE (docs/MSTAR.md): the members of an MSTAR subsystem with every member in [start, start + count)
// get the mass-weighted mean of their (outside) accelerations instead of their own: v_i += (a_mean - a_i) dt after
// the kick (momentum exact); the tidal remainder acts inside MSTAR, continuously
static void mstar_com_kicks(Particles& p, int start, int count, double dt) {
    const bool check_pn_spin = g_collisional.mstar && g_collisional.c_code > 0.0 && (g_collisional.pn_order & PN_SPIN) != 0;
    std::vector<double> hm;
    StellarPropsCache* props = nullptr;
    if (check_pn_spin) {
        props = &StellarPropsCache::get();
        props->ensure(p);
        hm.resize(p.N);
        if (host_exec() || kHostAccessibleDevice) {
            if (!host_exec()) Kokkos::DefaultExecutionSpace().fence("mstar_com_kicks_mass");
            std::copy(p.mass.data(), p.mass.data() + p.N, hm.begin());
        } else {
            auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);
            std::copy(h.data(), h.data() + p.N, hm.begin());
        }
    }
    std::vector<int> off{0}, idx;
    for (const auto& sub : g_subsystem_mgr.active) {
        bool multi_pn_spin = false;
        if (check_pn_spin && sub.n_bodies >= 3) {
            int n_pn = 0;
            for (int pid : sub.particle_ids) {
                const int i = g_subsystem_mgr.safe_pid_to_idx(pid);
                if (i < 0 || i >= p.N || !(hm[i] > 0.0)) continue;
                const int kw = props->type_of(p, pid);
                if (g_collisional.pn_body(hm[i], kw) && ++n_pn >= 2) { multi_pn_spin = true; break; }
            }
        }
        if (!g_collisional.mstar_group(sub.n_bodies, LOGH_MAX_BODIES, multi_pn_spin)) continue;
        bool in = true;
        const size_t o = idx.size();
        for (int pid : sub.particle_ids) {
            const int i = g_subsystem_mgr.safe_pid_to_idx(pid);
            if (i < start || i >= start + count) { in = false; break; }
            idx.push_back(i);
        }
        if (!in) { idx.resize(o); continue; }
        off.push_back((int)idx.size());
    }
    const int ng = (int)off.size() - 1;
    if (ng <= 0) return;
    Kokkos::View<int*, Kokkos::HostSpace> hi(idx.data(), idx.size()), ho(off.data(), off.size());
    auto di = Kokkos::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace::memory_space(), hi);
    auto dof = Kokkos::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace::memory_space(), ho);
    RawView pvx{p.vx.data()}, pvy{p.vy.data()}, pvz{p.vz.data()};
    RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
    RawView cvx{p.cvx.data()}, cvy{p.cvy.data()}, cvz{p.cvz.data()};
    RawView pm{p.mass.data()};
    Kokkos::parallel_for("mstar_com_kicks", ng, KOKKOS_LAMBDA(int g) {
        double M = 0, a[3] = {0, 0, 0};
        for (int q = dof(g); q < dof(g + 1); q++) {
            const int i = di(q);
            M += pm(i); a[0] += pm(i) * pax(i); a[1] += pm(i) * pay(i); a[2] += pm(i) * paz(i);
        }
        if (!(M > 0)) return;
        for (int c = 0; c < 3; c++) a[c] /= M;
        for (int q = dof(g); q < dof(g + 1); q++) {
            const int i = di(q);
            kahan_add(pvx(i), cvx(i), (a[0] - pax(i)) * dt);
            kahan_add(pvy(i), cvy(i), (a[1] - pay(i)) * dt);
            kahan_add(pvz(i), cvz(i), (a[2] - paz(i)) * dt);
        }
    });
}
#endif

// Kick velocities using pre-computed accelerations
void kick_velocities(Particles& p, int start, int count, double dt) {
    RawView pvx{p.vx.data()}, pvy{p.vy.data()}, pvz{p.vz.data()};
    RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
    RawView cvx{p.cvx.data()}, cvy{p.cvy.data()}, cvz{p.cvz.data()};
#ifdef ENABLE_COLLISIONAL
    // NBODY_CM_TIDE (cm_tide.h, CASES.md C24): unresolved binaries get c.o.m. kicks and the orbit-averaged tide
    const bool cmt = !use_integer_positions && cm_tide::enabled() && cm_tide::pre(p, start, count, dt);
#endif

    // Compensated: a plain v += a dt rounds at ~eps|v| per kick and sets the energy floor
    small_for("kick", count, KOKKOS_LAMBDA(int ii) {
        int i = start + ii;
        kahan_add(pvx(i), cvx(i), pax(i) * dt);
        kahan_add(pvy(i), cvy(i), pay(i) * dt);
        kahan_add(pvz(i), cvz(i), paz(i) * dt);
    });
#ifdef ENABLE_COLLISIONAL
    if (cmt) cm_tide::post(p, dt);
    if (g_collisional.mstar_tide) mstar_com_kicks(p, start, count, dt);
#endif
}

// =============================================================================
// Distributed FSI step using scatter-compute-gather
// All ranks execute identical code; only force computation is distributed
// Uses fused force+kick kernels to reduce kernel launches and memory traffic
//
// tree_prebuilt: if true, g_octree is already built for [start, count) —
//   skip first tree build (reuse from timestep computation or previous call)
// global_tree_subset: -1 = build own tree (default), 0 or 1 = use global tree
//   with subset monopoles (0=slow, 1=fast). No MPI allreduce needed.
// =============================================================================
void fsi_step_distributed(DistributedParticles& dp, int start, int count,
                          double G, double soft2, double dt,
                          bool forces_valid,
                          bool tree_prebuilt,
                          int global_tree_subset,
                          bool force_direct_n2) {
    if (count <= 0) return;
#ifdef ENABLE_COLLISIONAL
    cm_tide::KickSrcScope cmt_src(start, count, dt, G);   // self kicks: the set is its own source
#endif

    // Global tree mode: use subset monopoles from the once-built global tree
    if (global_tree_subset >= 0) {
        long long self_pairs = (long long)count * count;

        // Step 1: force + kick (dt/6)
        if (forces_valid) {
            g_profiler.start();
            force_err_inject(dp.local, start, count, count);
            kick_velocities(dp.local, start, count, dt * FSI_KICK);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        } else {
            g_profiler.start();
            tree_global_self_acceleration(dp.local, g_octree, global_tree_subset, G, soft2);
            tree_momentum_correction(dp.local, start, count);
            g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
            g_profiler.start();
            force_err_inject(dp.local, start, count, count);
            kick_velocities(dp.local, start, count, dt * FSI_KICK);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }

        // H_S (dt/2) then T' drift (dt/2) — Rantala et al. 2023, Algorithm 1 ordering
        g_profiler.start();
#ifdef ENABLE_COLLISIONAL
        if (dp.local.collisional && !g_subsystem_mgr.active.empty()) {
            advance_subsystems_in_range(dp.local, start, count, G, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
            g_profiler.start();
            drift_field_only(dp.local, start, count, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        } else
#endif
        {
            drift(dp.local, start, count, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }

        // Refresh positions in global tree after drift
        g_profiler.start();
        g_octree.refresh_positions(dp.local);
        g_profiler.stop(StepProfiler::TREE_MAINT);

        // Step 3: force + gradient + kick (2dt/3)
        g_profiler.start();
        tree_global_self_acceleration(dp.local, g_octree, global_tree_subset, G, soft2);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        g_octree.compute_dual_cell_accelerations(dp.local);
        tree_global_self_gradient_correction(dp.local, g_octree, global_tree_subset, G, soft2, dt);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_GRAD, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);

        // H_S (dt/2) then T' drift (dt/2) — Rantala et al. 2023, Algorithm 1 ordering
        g_profiler.start();
#ifdef ENABLE_COLLISIONAL
        if (dp.local.collisional && !g_subsystem_mgr.active.empty()) {
            advance_subsystems_in_range(dp.local, start, count, G, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
            g_profiler.start();
            drift_field_only(dp.local, start, count, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        } else
#endif
        {
            drift(dp.local, start, count, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }

        // Refresh positions in global tree after drift
        g_profiler.start();
        g_octree.refresh_positions(dp.local);
        g_profiler.stop(StepProfiler::TREE_MAINT);

        // Step 5: force + kick (dt/6)
        g_profiler.start();
        tree_global_self_acceleration(dp.local, g_octree, global_tree_subset, G, soft2);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);

        return;
    }

    bool tree_mode = !force_direct_n2 && (use_tree && count >= tree_threshold);
    bool fmm_mode = !force_direct_n2 && (use_fmm && count >= fmm_threshold);
    long long self_pairs = fmm_mode ? 0LL : (long long)count * count;

    // Sync packed positions for vectorized kernel loads
    g_profiler.start();
    dp.local.pack_pos_range(start, count);
    g_profiler.stop(StepProfiler::PACK_DATA);

    // U kick (dt/6) - force then kick (separate, matching FROST)
    if (forces_valid) {
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (fmm_mode) {
        g_profiler.start();
        fmm_self_acceleration_distributed(dp, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (tree_mode) {
        g_profiler.start();
        if (!tree_prebuilt) {
            g_octree.n_leaf = tree_n_leaf;
            g_octree.grad_dipole = tree_grad_dipole;
            g_octree.n_group = tree_n_group;
            g_octree.build(dp.local, start, count, tree_theta);
            tree_prebuilt = true;
        }
        int my_g_off, my_g_cnt;
        get_tree_group_range(g_octree, my_g_off, my_g_cnt);
        zero_accelerations(dp.local, start, count);
        tree_self_acceleration(dp.local, g_octree, start, count, G, soft2, my_g_off, my_g_cnt);
        dp.allreduce_accelerations_subset(start, count);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else {
        g_profiler.start();
        self_acceleration_distributed(dp, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // H_S (dt/2) then T' drift (dt/2) — Rantala et al. 2023, Algorithm 1 ordering
    g_profiler.start();
#ifdef ENABLE_COLLISIONAL
    if (dp.local.collisional && !g_subsystem_mgr.active.empty()) {
        advance_subsystems_in_range(dp.local, start, count, G, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
        g_profiler.start();
        drift_field_only(dp.local, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else
#endif
    {
        drift(dp.local, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // Re-sync packed positions after drift
    g_profiler.start();
    dp.local.pack_pos_range(start, count);
    g_profiler.stop(StepProfiler::PACK_DATA);

    // U-tilde kick (2dt/3) with gradient correction
    if (fmm_mode) {
        g_profiler.start();
        fmm_self_acceleration_and_gradient_distributed(dp, start, count, G, soft2, dt);
        g_profiler.stop(StepProfiler::SELF_GRAD);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (tree_mode) {
        // Tree mode: force + gradient correction + kick
        // Refresh positions (O(N)) instead of rebuilding tree (O(N log N))
        g_profiler.start();
        if (!tree_prebuilt) {
            g_octree.n_leaf = tree_n_leaf;
            g_octree.grad_dipole = tree_grad_dipole;
            g_octree.n_group = tree_n_group;
            g_octree.build(dp.local, start, count, tree_theta);
            tree_prebuilt = true;
        } else {
            g_octree.refresh_positions(dp.local);
        }
        int my_g_off, my_g_cnt;
        get_tree_group_range(g_octree, my_g_off, my_g_cnt);
        zero_accelerations(dp.local, start, count);
        tree_self_acceleration(dp.local, g_octree, start, count, G, soft2, my_g_off, my_g_cnt);
        dp.allreduce_accelerations_subset(start, count);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        // Gradient correction via tree: all ranks compute (not distributed)
        // Forces must be correct (allreduced) before gradient computation
        g_profiler.start();
        g_octree.compute_cell_accelerations(dp.local);
        tree_self_gradient_correction(dp.local, g_octree, G, soft2, dt);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_GRAD, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else {
        // Separate: force → allgather → gradient correction → allgather → kick
        g_profiler.start();
        self_acceleration_distributed(dp, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        self_gradient_correction_distributed(dp, start, count, G, soft2, dt);
        g_profiler.stop(StepProfiler::SELF_GRAD, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // H_S (dt/2) then T' drift (dt/2) — Rantala et al. 2023, Algorithm 1 ordering
    g_profiler.start();
#ifdef ENABLE_COLLISIONAL
    if (dp.local.collisional && !g_subsystem_mgr.active.empty()) {
        advance_subsystems_in_range(dp.local, start, count, G, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
        g_profiler.start();
        drift_field_only(dp.local, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else
#endif
    {
        drift(dp.local, start, count, dt * FSI_DRIFT);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // Re-sync packed positions after drift
    g_profiler.start();
    dp.local.pack_pos_range(start, count);
    g_profiler.stop(StepProfiler::PACK_DATA);

    // U kick (dt/6) - force then kick
    if (fmm_mode) {
        g_profiler.start();
        fmm_self_acceleration_distributed(dp, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else if (tree_mode) {
        g_profiler.start();
        g_octree.refresh_positions(dp.local);
        int my_g_off, my_g_cnt;
        get_tree_group_range(g_octree, my_g_off, my_g_cnt);
        zero_accelerations(dp.local, start, count);
        tree_self_acceleration(dp.local, g_octree, start, count, G, soft2, my_g_off, my_g_cnt);
        dp.allreduce_accelerations_subset(start, count);
        tree_momentum_correction(dp.local, start, count);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    } else {
        g_profiler.start();
        self_acceleration_distributed(dp, start, count, G, soft2);
        g_profiler.stop(StepProfiler::SELF_FORCE, self_pairs);
        g_profiler.start();
        force_err_inject(dp.local, start, count, count);
        kick_velocities(dp.local, start, count, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }
}

// =============================================================================
// Phase 3 Domain-Decomposed 4th-Order Symplectic FSI Step over LET-FMM
// Memory footprint per rank: strictly O(N_total / R + N_LET) — zero global arrays!
// Preserves 100% subsystem C.O.M. co-location and Rantala (2023) Algorithm 1 H_S -> T' ordering.
// =============================================================================
void fsi_step_domain_let_subset(DomainParticles& dom, int start_loc, int count_loc,
                                double G, double soft2, double dt, bool forces_valid) {
    struct ScopedDomLocal {
        bool prev;
        ScopedDomLocal() : prev(MPIComm::domain_local_mode()) { MPIComm::set_domain_local_mode(true); }
        ~ScopedDomLocal() { MPIComm::set_domain_local_mode(prev); }
    } dom_local_guard_;
    Particles& p = dom.local;
    const int n_loc = std::max(0, count_loc);
    const FmmParams prm0 = make_fmm_params(p, G, soft2);

    // 1. Opening U kick (dt / 6) — collective LET-FMM even if a rank temporarily has n_loc == 0
    if (!forces_valid) {
        g_profiler.start();
        fmm_let_subset_accelerations(dom, start_loc, n_loc, prm0);
        g_profiler.stop(StepProfiler::SELF_FORCE);
    }
    if (n_loc > 0) {
        g_profiler.start();
        kick_velocities(p, start_loc, n_loc, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // 2. First half-drift: local co-located subsystems H_S (dt / 2) + field drift T' (dt / 2)
    if (n_loc > 0) {
        g_profiler.start();
#ifdef ENABLE_COLLISIONAL
        if (p.collisional && !g_subsystem_mgr.active.empty()) {
            advance_subsystems_in_range(p, start_loc, n_loc, G, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
            g_profiler.start();
            drift_field_only(p, start_loc, n_loc, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        } else
#endif
        {
            drift(p, start_loc, n_loc, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }
    }
    dom.update_rank_boxes();

    // 3. Midpoint modified U' kick (2 dt / 3): Pass-1 LET-FMM acceleration + Pass-2 analytical Rantala FSI gradient
    const FmmParams prm1 = make_fmm_params(p, G, soft2);
    g_profiler.start();
    fmm_let_subset_accelerations_and_gradient(dom, start_loc, n_loc, prm1, dt * dt * GRAD_COEFF,
                                              p.scratch1, p.scratch2, p.scratch3);
    if (n_loc > 0) {
        RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
        RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
        RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
        const double inv_dt2 = 1.0 / (dt * dt);
        small_for("let_grad_apply", n_loc, KOKKOS_LAMBDA(int ii) {
            const int i = start_loc + ii;
            const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
            pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
            if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
        });
#else
        small_for("let_grad_apply", n_loc, KOKKOS_LAMBDA(int ii) {
            const int i = start_loc + ii;
            pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
        });
#endif
    }
    g_profiler.stop(StepProfiler::SELF_GRAD);
    if (n_loc > 0) {
        g_profiler.start();
        kick_velocities(p, start_loc, n_loc, dt * FSI_MOD_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // 4. Second half-drift: H_S (dt / 2) + T' (dt / 2)
    if (n_loc > 0) {
        g_profiler.start();
#ifdef ENABLE_COLLISIONAL
        if (p.collisional && !g_subsystem_mgr.active.empty()) {
            advance_subsystems_in_range(p, start_loc, n_loc, G, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::SUBSYSTEM_INTEG);
            g_profiler.start();
            drift_field_only(p, start_loc, n_loc, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        } else
#endif
        {
            drift(p, start_loc, n_loc, dt * FSI_DRIFT);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }
        p.pack_pos_range(start_loc, n_loc);
    }
    dom.update_rank_boxes();

    // 5. Closing U kick (dt / 6) — leaves p.ax..az valid for the next step's `forces_valid = true`!
    const FmmParams prm2 = make_fmm_params(p, G, soft2);
    g_profiler.start();
    fmm_let_subset_accelerations(dom, start_loc, n_loc, prm2);
    g_profiler.stop(StepProfiler::SELF_FORCE);
    if (n_loc > 0) {
        g_profiler.start();
        kick_velocities(p, start_loc, n_loc, dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }
}

void fsi_step_domain_let(DomainParticles& dom, double G, double soft2, double dt, bool forces_valid) {
    fsi_step_domain_let_subset(dom, 0, dom.N_owned, G, soft2, dt, forces_valid);
}

double compute_domain_let_total_energy(DomainParticles& dom, double G, double soft2, double* ke_out, double* pe_out) {
    const int n_owned = dom.N_owned;
    double loc_ke = 0.0;
    if (n_owned > 0) {
        auto pm = dom.local.mass;
        auto pvx = dom.local.vx, pvy = dom.local.vy, pvz = dom.local.vz;
        Kokkos::parallel_reduce("dom_let_ke", n_owned, KOKKOS_LAMBDA(int i, double& s) {
            const double vx = pvx(i), vy = pvy(i), vz = pvz(i);
            s += 0.5 * pm(i) * (vx * vx + vy * vy + vz * vz);
        }, loc_ke);
    }
    double glob_ke = loc_ke;
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        MPI_CHECK(MPI_Allreduce(&loc_ke, &glob_ke, 1, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
    }
#endif
    FmmParams prm = make_fmm_params(dom.local, G, soft2);
    prm.grid_rotations = 0;
    const double glob_pe = fmm_let_total_potential_energy(dom, prm);
    if (ke_out) *ke_out = glob_ke;
    if (pe_out) *pe_out = glob_pe;
    double E_tot = glob_ke + glob_pe;
#ifdef ENABLE_COLLISIONAL
    if (dom.local.collisional && g_collisional.enabled) {
        double loc_sink = g_energy_books.total_sink();
        double glob_sink = loc_sink;
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            MPI_CHECK(MPI_Allreduce(&loc_sink, &glob_sink, 1, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
        }
#endif
        E_tot += glob_sink;
    }
#endif
    return E_tot;
}
