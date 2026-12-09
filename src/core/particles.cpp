#include "particles.h"
#include "host_exec.h"
#include "lean_sync.h"
#include <cstdlib>
#include <cstring>

bool g_particles_int_pos = false;

void Particles::ensure_int_pos() {
    const size_t cap = x.extent(0);
    if (cap == 0 || ix.extent(0) >= cap) return;
    ix = Kokkos::View<int64_t*>("ix", cap);
    iy = Kokkos::View<int64_t*>("iy", cap);
    iz = Kokkos::View<int64_t*>("iz", cap);
}

void Particles::allocate(int n, bool collisional_mode) {
    N = n;
    layout_dirty_lo = 0; layout_dirty_hi = INT_MAX; removed_pid_log.clear();
    collisional = collisional_mode;
    x  = Kokkos::View<double*>("x",  n);
    y  = Kokkos::View<double*>("y",  n);
    z  = Kokkos::View<double*>("z",  n);
    vx = Kokkos::View<double*>("vx", n);
    vy = Kokkos::View<double*>("vy", n);
    vz = Kokkos::View<double*>("vz", n);
    cvx = Kokkos::View<double*>("cvx", n);
    cvy = Kokkos::View<double*>("cvy", n);
    cvz = Kokkos::View<double*>("cvz", n);
    ax = Kokkos::View<double*>("ax", n);
    ay = Kokkos::View<double*>("ay", n);
    az = Kokkos::View<double*>("az", n);
    mass     = Kokkos::View<double*>("mass", n);
    dt_adapt = Kokkos::View<double*>("dt_adapt", n);
    level      = Kokkos::View<int*>("level", n);
    orig_index = Kokkos::View<int*>("orig_index", n);
    if (g_particles_int_pos) {
        ix = Kokkos::View<int64_t*>("ix", n);
        iy = Kokkos::View<int64_t*>("iy", n);
        iz = Kokkos::View<int64_t*>("iz", n);
    } else {
        ix = iy = iz = Kokkos::View<int64_t*>();
    }

    // Initialize orig_index on host then copy
    {
        auto h = Kokkos::create_mirror_view(orig_index);
        for (int i = 0; i < n; i++) h(i) = i;
        dcopy(orig_index, h);
    }

    level_start.clear();
    level_count.clear();
    n_levels = 0;

    scratch1  = Kokkos::View<double*>("s1", n);
    scratch2  = Kokkos::View<double*>("s2", n);
    scratch3  = Kokkos::View<double*>("s3", n);
    scratch4  = Kokkos::View<double*>("s4", n);
    scratch5  = Kokkos::View<double*>("s5", n);
    scratch6  = Kokkos::View<double*>("s6", n);
    scratch_i  = Kokkos::View<int*>("si", n);
    scratch_i2 = Kokkos::View<int*>("si2", n);
    scratch_i3 = Kokkos::View<int*>("si3", n);

    // Collisional fields (only allocated when needed)
    if (collisional_mode) {
        particle_id   = Kokkos::View<int*>("particle_id", n);
        subsystem_id  = Kokkos::View<int*>("subsystem_id", n);
        stellar_type  = Kokkos::View<int*>("stellar_type", n);
        m_zams        = Kokkos::View<double*>("m_zams", n);
        stellar_age   = Kokkos::View<double*>("stellar_age", n);
        stellar_radius = Kokkos::View<double*>("stellar_radius", n);
        luminosity    = Kokkos::View<double*>("luminosity", n);
        core_mass     = Kokkos::View<double*>("core_mass", n);
        spin_vec      = Kokkos::View<double*[3], Kokkos::LayoutRight>("spin_vec", n);
        spin_mag      = Kokkos::View<double*>("spin_mag", n);
        dt_level0     = Kokkos::View<double*>("dt_level0", n);
        grad_mag      = Kokkos::View<double*>("grad_mag", n);

        // Initialize particle_id = 0..N-1
        auto pid = particle_id;
        Kokkos::parallel_for("init_pid", n, KOKKOS_LAMBDA(int i) { pid(i) = i; });

        // Initialize subsystem_id = -1 (all field particles)
        auto sid = subsystem_id;
        Kokkos::parallel_for("init_sid", n, KOKKOS_LAMBDA(int i) { sid(i) = -1; });
    }
}

void Particles::deallocate() {
    // Kokkos Views are reference-counted; reassigning releases memory
    x = y = z = Kokkos::View<double*>();
    vx = vy = vz = Kokkos::View<double*>();
    cvx = cvy = cvz = Kokkos::View<double*>();
    ax = ay = az = Kokkos::View<double*>();
    mass = dt_adapt = Kokkos::View<double*>();
    level = orig_index = Kokkos::View<int*>();
    scratch1 = scratch2 = scratch3 = Kokkos::View<double*>();
    scratch4 = scratch5 = scratch6 = Kokkos::View<double*>();
    scratch_i = scratch_i2 = scratch_i3 = Kokkos::View<int*>();
    ix = iy = iz = Kokkos::View<int64_t*>();
    d_level_dts = Kokkos::View<double*>();

    // Collisional fields
    particle_id = Kokkos::View<int*>();
    subsystem_id = Kokkos::View<int*>();
    stellar_type = Kokkos::View<int*>();
    m_zams = stellar_age = stellar_radius = luminosity = core_mass = Kokkos::View<double*>();
    spin_vec = Kokkos::View<double*[3], Kokkos::LayoutRight>();
    spin_mag = dt_level0 = grad_mag = Kokkos::View<double*>();

    level_start.clear();
    level_count.clear();
    N = 0; n_levels = 0;
    collisional = false;
}

void Particles::apply_permutation(int start, int count) {
    if (count <= 1) return;
    mark_layout_dirty(start, start + count);
    auto perm = raw(scratch_i);
    auto px = raw(x), py = raw(y), pz = raw(z), pvx = raw(vx), pvy = raw(vy), pvz = raw(vz);
    auto pax = raw(ax), pay = raw(ay), paz = raw(az), pmass = raw(mass), pdt = raw(dt_adapt);
    auto porig = raw(orig_index), plevel = raw(level);
    auto pcx = raw(cvx), pcy = raw(cvy), pcz = raw(cvz);
    auto t1 = raw(scratch1), t2 = raw(scratch2), t3 = raw(scratch3);
    auto t4 = raw(scratch4), t5 = raw(scratch5), t6 = raw(scratch6);
    auto ti1 = raw(scratch_i2), ti2 = raw(scratch_i3);

    // Batch 1: positions, velocities, orig_index, level (6 doubles + 2 ints)
    xfor("gather_all", count, KOKKOS_LAMBDA(int ii) {
        const int src = perm(ii);
        t1(ii) = px(src);  t2(ii) = py(src);  t3(ii) = pz(src);
        t4(ii) = pvx(src); t5(ii) = pvy(src); t6(ii) = pvz(src);
        ti1(ii) = porig(src); ti2(ii) = plevel(src);
    });
    xfor("copy_all", count, KOKKOS_LAMBDA(int ii) {
        const int dst = start + ii;
        px(dst) = t1(ii);  py(dst) = t2(ii);  pz(dst) = t3(ii);
        pvx(dst) = t4(ii); pvy(dst) = t5(ii); pvz(dst) = t6(ii);
        porig(dst) = ti1(ii); plevel(dst) = ti2(ii);
    });

    // Batch 2: accelerations, mass, dt_adapt, cvx (6 doubles)
    xfor("gather_all2", count, KOKKOS_LAMBDA(int ii) {
        const int src = perm(ii);
        t1(ii) = pax(src); t2(ii) = pay(src); t3(ii) = paz(src);
        t4(ii) = pmass(src); t5(ii) = pdt(src); t6(ii) = pcx(src);
    });
    xfor("copy_all2", count, KOKKOS_LAMBDA(int ii) {
        const int dst = start + ii;
        pax(dst) = t1(ii); pay(dst) = t2(ii); paz(dst) = t3(ii);
        pmass(dst) = t4(ii); pdt(dst) = t5(ii); pcx(dst) = t6(ii);
    });

    // Batch 3: cvy, cvz + optional integer positions (bit-cast lossless into 8-byte double scratch!)
    const bool do_int = has_int_pos();
    auto pix = raw(ix), piy = raw(iy), piz = raw(iz);
    xfor("gather_comp", count, KOKKOS_LAMBDA(int ii) {
        const int src = perm(ii);
        t1(ii) = pcy(src); t2(ii) = pcz(src);
        if (do_int) {
            t3(ii) = Kokkos::bit_cast<double>(pix(src));
            t4(ii) = Kokkos::bit_cast<double>(piy(src));
            t5(ii) = Kokkos::bit_cast<double>(piz(src));
        }
    });
    xfor("copy_comp", count, KOKKOS_LAMBDA(int ii) {
        const int dst = start + ii;
        pcy(dst) = t1(ii); pcz(dst) = t2(ii);
        if (do_int) {
            pix(dst) = Kokkos::bit_cast<int64_t>(t3(ii));
            piy(dst) = Kokkos::bit_cast<int64_t>(t4(ii));
            piz(dst) = Kokkos::bit_cast<int64_t>(t5(ii));
        }
    });

    if (!collisional) return;
    auto ppid = raw(particle_id), psid = raw(subsystem_id), pstype = raw(stellar_type);
    auto pmzams = raw(m_zams), psage = raw(stellar_age), psrad = raw(stellar_radius), plum = raw(luminosity);
    auto pcmass = raw(core_mass), psmag = raw(spin_mag), pdtl0 = raw(dt_level0), pgmag = raw(grad_mag);
    auto pspin = raw(spin_vec);

    // Collisional Batch A: m_zams..spin_mag (6 doubles) + pid, sid (2 ints)
    xfor("gather_coll", count, KOKKOS_LAMBDA(int ii) {
        const int src = perm(ii);
        ti1(ii) = ppid(src); ti2(ii) = psid(src);
        t1(ii) = pmzams(src); t2(ii) = psage(src); t3(ii) = psrad(src);
        t4(ii) = plum(src);   t5(ii) = pcmass(src); t6(ii) = psmag(src);
    });
    xfor("copy_coll", count, KOKKOS_LAMBDA(int ii) {
        const int dst = start + ii;
        ppid(dst) = ti1(ii); psid(dst) = ti2(ii);
        pmzams(dst) = t1(ii); psage(dst) = t2(ii); psrad(dst) = t3(ii);
        plum(dst) = t4(ii);   pcmass(dst) = t5(ii); psmag(dst) = t6(ii);
    });

    // Collisional Batch B: dt_level0, grad_mag, spin_vec (5 doubles) + stellar_type (1 int)
    xfor("gather_coll2", count, KOKKOS_LAMBDA(int ii) {
        const int src = perm(ii);
        ti1(ii) = pstype(src);
        t1(ii) = pdtl0(src); t2(ii) = pgmag(src);
        t3(ii) = pspin(src, 0); t4(ii) = pspin(src, 1); t5(ii) = pspin(src, 2);
    });
    xfor("copy_coll2", count, KOKKOS_LAMBDA(int ii) {
        const int dst = start + ii;
        pstype(dst) = ti1(ii);
        pdtl0(dst) = t1(ii); pgmag(dst) = t2(ii);
        pspin(dst, 0) = t3(ii); pspin(dst, 1) = t4(ii); pspin(dst, 2) = t5(ii);
    });
}

int Particles::compact_remove_zero_mass(int from, int to) {
    // Copy mass to host to find which particles to keep
    auto h_m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mass);
    int N_old = N;
    if (to < 0 || to > N) to = N;

    // Build keep list (indices of particles with mass > 0)
    std::vector<int> keep;
    keep.reserve(N);
    for (int i = 0; i < N; i++) {
        if (i < from || i >= to || h_m(i) > 0.0) keep.push_back(i);
    }
    int N_new = (int)keep.size();
    int n_removed = N_old - N_new;
    if (n_removed == 0) return 0;
    mark_layout_dirty(from, N_old);
    if (collisional) {
        auto h_pid_old = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particle_id);
        for (int i = from; i < to; i++)
            if (h_m(i) <= 0.0) removed_pid_log.push_back(h_pid_old(i));
    }

    // Mirror all fields to host
    auto h_x  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
    auto h_y  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
    auto h_z  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), z);
    auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vx);
    auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vy);
    auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vz);
    auto h_ax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ax);
    auto h_ay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ay);
    auto h_az = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), az);
    auto h_dt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dt_adapt);
    auto h_lev = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), level);
    auto h_orig = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), orig_index);
    auto h_cvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cvx);
    auto h_cvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cvy);
    auto h_cvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cvz);

    // Compact in-place on host mirrors
    for (int j = 0; j < N_new; j++) {
        int src = keep[j];
        if (src == j) continue;
        h_x(j) = h_x(src); h_y(j) = h_y(src); h_z(j) = h_z(src);
        h_vx(j) = h_vx(src); h_vy(j) = h_vy(src); h_vz(j) = h_vz(src);
        h_ax(j) = h_ax(src); h_ay(j) = h_ay(src); h_az(j) = h_az(src);
        h_m(j) = h_m(src); h_dt(j) = h_dt(src);
        h_lev(j) = h_lev(src); h_orig(j) = h_orig(src);
        h_cvx(j) = h_cvx(src); h_cvy(j) = h_cvy(src); h_cvz(j) = h_cvz(src);
    }
    dcopy(cvx, h_cvx); dcopy(cvy, h_cvy); dcopy(cvz, h_cvz);

    // Copy back to device
    dcopy(x, h_x); dcopy(y, h_y); dcopy(z, h_z);
    dcopy(vx, h_vx); dcopy(vy, h_vy); dcopy(vz, h_vz);
    dcopy(ax, h_ax); dcopy(ay, h_ay); dcopy(az, h_az);
    dcopy(mass, h_m); dcopy(dt_adapt, h_dt);
    dcopy(level, h_lev); dcopy(orig_index, h_orig);
    if (has_int_pos()) {
        auto h_ix = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ix);
        auto h_iy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), iy);
        auto h_iz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), iz);
        for (int j = 0; j < N_new; j++) {
            int src = keep[j];
            if (src == j) continue;
            h_ix(j) = h_ix(src); h_iy(j) = h_iy(src); h_iz(j) = h_iz(src);
        }
        dcopy(ix, h_ix); dcopy(iy, h_iy); dcopy(iz, h_iz);
    }

    // Collisional fields
    if (collisional) {
        auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particle_id);
        auto h_sid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), subsystem_id);
        auto h_stype = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), stellar_type);
        auto h_mzams = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m_zams);
        auto h_sage = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), stellar_age);
        auto h_srad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), stellar_radius);
        auto h_lum = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), luminosity);
        auto h_cmass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), core_mass);
        auto h_spin = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), spin_vec);
        auto h_smag = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), spin_mag);
        auto h_dtl0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dt_level0);
        auto h_gmag = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), grad_mag);

        for (int j = 0; j < N_new; j++) {
            int src = keep[j];
            if (src == j) continue;
            h_pid(j) = h_pid(src); h_sid(j) = h_sid(src);
            h_stype(j) = h_stype(src);
            h_mzams(j) = h_mzams(src); h_sage(j) = h_sage(src);
            h_srad(j) = h_srad(src); h_lum(j) = h_lum(src);
            h_cmass(j) = h_cmass(src);
            h_spin(j, 0) = h_spin(src, 0);
            h_spin(j, 1) = h_spin(src, 1);
            h_spin(j, 2) = h_spin(src, 2);
            h_smag(j) = h_smag(src);
            h_dtl0(j) = h_dtl0(src); h_gmag(j) = h_gmag(src);
        }

        dcopy(particle_id, h_pid);
        dcopy(subsystem_id, h_sid);
        dcopy(stellar_type, h_stype);
        dcopy(m_zams, h_mzams);
        dcopy(stellar_age, h_sage);
        dcopy(stellar_radius, h_srad);
        dcopy(luminosity, h_lum);
        dcopy(core_mass, h_cmass);
        dcopy(spin_vec, h_spin);
        dcopy(spin_mag, h_smag);
        dcopy(dt_level0, h_dtl0);
        dcopy(grad_mag, h_gmag);
    }

    N = N_new;
    return n_removed;
}

void Particles::partition_by_level() {
    if (N == 0 || n_levels == 0) return;
    const unsigned long long version0 = layout_version;
    mark_layout_dirty(0, N);  // reorders every slot

    // Resize level_count / level_start on host
    level_count.assign(n_levels, 0);
    level_start.assign(n_levels, 0);

    // Step 1: Count particles per level and compute prefix sums
    // Use prefix scans per level for deterministic counting
    auto p_level = level;

    level_start[0] = 0;
    for (int l = 0; l < n_levels; l++) {
        int count_l = 0;
        Kokkos::parallel_reduce("count_level", N,
            KOKKOS_LAMBDA(int i, int& sum) {
                if (p_level(i) == l) sum += 1;
            }, count_l);
        level_count[l] = count_l;
        if (l > 0) level_start[l] = level_start[l-1] + level_count[l-1];
    }

    // Step 2: Build permutation DETERMINISTICALLY using prefix scans
    // (atomics would be non-deterministic across MPI ranks on different GPUs)
    auto perm = scratch_i;  // reuse scratch for permutation
    for (int l = 0; l < n_levels; l++) {
        int l_start = level_start[l];
        Kokkos::parallel_scan("level_perm_scan", N,
            KOKKOS_LAMBDA(int i, int& partial_sum, bool is_final) {
                int is_level = (p_level(i) == l) ? 1 : 0;
                if (is_final && is_level) {
                    perm(l_start + partial_sum) = i;
                }
                partial_sum += is_level;
            });
    }
    // Identity permutation: the gathers below copy every field onto itself, so the layout keeps its version and
    // order-dependent sums of the state (the energy check's potential energy, main.cpp) stay valid
    {
        int moved = 0;
        Kokkos::parallel_reduce("level_perm_moved", N,
            KOKKOS_LAMBDA(int i, int& c) { c += perm(i) != i ? 1 : 0; }, moved);
        if (moved == 0) layout_version = version0;
    }


    // Step 3: Apply permutation (reuses apply_permutation using scratch1..6 only)
    const unsigned long long version_saved = layout_version;
    apply_permutation(0, N);
    if (version_saved == version0) layout_version = version0;
}

void Particles::zero_kick_compensation(int start, int count) {
    if (count < 0) count = N - start;
    auto c0 = cvx; auto c1 = cvy; auto c2 = cvz;
    Kokkos::parallel_for("zero_kick_comp", count, KOKKOS_LAMBDA(int ii) {
        c0(start + ii) = 0.0; c1(start + ii) = 0.0; c2(start + ii) = 0.0;
    });
}
