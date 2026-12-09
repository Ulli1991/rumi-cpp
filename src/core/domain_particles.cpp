#include "domain_particles.h"
#ifdef USE_HDF5
#include "h5_util.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace {

constexpr int MORTON_AXIS_BITS = 21;
constexpr uint64_t MORTON_AXIS_MAX = (1ULL << MORTON_AXIS_BITS) - 1ULL;

inline uint64_t spread_bits_21(uint64_t v) noexcept {
    v &= MORTON_AXIS_MAX;
    v = (v | (v << 32)) & 0x001f00000000ffffULL;
    v = (v | (v << 16)) & 0x001f0000ff0000ffULL;
    v = (v | (v << 8))  & 0x100f00f00f00f00fULL;
    v = (v | (v << 4))  & 0x10c30c30c30c30c3ULL;
    v = (v | (v << 2))  & 0x1249249249249249ULL;
    return v;
}

inline uint64_t quantize_axis(double coord, double lo, double inv_span) noexcept {
    const double u = (coord - lo) * inv_span * static_cast<double>(1ULL << MORTON_AXIS_BITS);
    if (!(u > 0.0)) return 0ULL;
    if (u >= static_cast<double>(MORTON_AXIS_MAX)) return MORTON_AXIS_MAX;
    return static_cast<uint64_t>(u);
}

struct SubsysComAccum {
    int sid = -1;
    double m = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
};

struct WeightedSample {
    MortonKey128 key{};
    double weight = 0.0;
};

struct MigratedParticle {
    MortonKey128 key{};
    double x = 0.0, y = 0.0, z = 0.0;
    int64_t ix = 0, iy = 0, iz = 0;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    double cvx = 0.0, cvy = 0.0, cvz = 0.0;
    double ax = 0.0, ay = 0.0, az = 0.0;
    double mass = 0.0, dt_adapt = 0.0;
    int level = 0, orig_index = 0;
    int particle_id = 0, subsystem_id = -1, stellar_type = 1;
    double m_zams = 0.0, stellar_age = 0.0, stellar_radius = 0.0, luminosity = 0.0, core_mass = 0.0;
    double spin[3] = {0.0, 0.0, 0.0};
    double spin_mag = 0.0, dt_level0 = 0.0, grad_mag = 0.0;
};

struct HaloParticle {
    double x = 0.0, y = 0.0, z = 0.0;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    double mass = 0.0;
    int orig_index = 0;
    int particle_id = 0;
    int subsystem_id = -1;
};

// Snapshot owned particles [0, n_owned) onto host POD records
std::vector<MigratedParticle> pack_owned_to_host(const Particles& p, int n_owned) {
    std::vector<MigratedParticle> out(n_owned);
    if (n_owned <= 0) return out;
    auto sub = [&](auto v) {
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(0, n_owned)));
    };
    auto hx = sub(p.x), hy = sub(p.y), hz = sub(p.z);
    const bool has_ip = p.has_int_pos();
    Kokkos::View<int64_t*, Kokkos::HostSpace> hix, hiy, hiz;
    if (has_ip) { hix = sub(p.ix); hiy = sub(p.iy); hiz = sub(p.iz); }
    auto hvx = sub(p.vx), hvy = sub(p.vy), hvz = sub(p.vz);
    auto hcvx = sub(p.cvx), hcvy = sub(p.cvy), hcvz = sub(p.cvz);
    auto hax = sub(p.ax), hay = sub(p.ay), haz = sub(p.az);
    auto hm = sub(p.mass), hdt = sub(p.dt_adapt);
    auto hlev = sub(p.level), horig = sub(p.orig_index);
    for (int i = 0; i < n_owned; i++) {
        auto& q = out[i];
        q.x = hx(i); q.y = hy(i); q.z = hz(i);
        if (has_ip) { q.ix = hix(i); q.iy = hiy(i); q.iz = hiz(i); }
        else { q.ix = 0; q.iy = 0; q.iz = 0; }
        q.vx = hvx(i); q.vy = hvy(i); q.vz = hvz(i);
        q.cvx = hcvx(i); q.cvy = hcvy(i); q.cvz = hcvz(i);
        q.ax = hax(i); q.ay = hay(i); q.az = haz(i);
        q.mass = hm(i); q.dt_adapt = hdt(i);
        q.level = hlev(i); q.orig_index = horig(i);
    }
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        auto hpid = sub(p.particle_id), hsid = sub(p.subsystem_id), hkw = sub(p.stellar_type);
        auto hmz = sub(p.m_zams), hage = sub(p.stellar_age), hrad = sub(p.stellar_radius);
        auto hlum = sub(p.luminosity), hcore = sub(p.core_mass);
        auto hsm = sub(p.spin_mag), hdt0 = sub(p.dt_level0), hgm = sub(p.grad_mag);
        auto hsp = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), Kokkos::subview(p.spin_vec, Kokkos::make_pair(0, n_owned), Kokkos::ALL));
        for (int i = 0; i < n_owned; i++) {
            auto& q = out[i];
            q.particle_id = hpid(i); q.subsystem_id = hsid(i); q.stellar_type = hkw(i);
            q.m_zams = hmz(i); q.stellar_age = hage(i); q.stellar_radius = hrad(i);
            q.luminosity = hlum(i); q.core_mass = hcore(i);
            q.spin[0] = hsp(i, 0); q.spin[1] = hsp(i, 1); q.spin[2] = hsp(i, 2);
            q.spin_mag = hsm(i); q.dt_level0 = hdt0(i); q.grad_mag = hgm(i);
        }
    }
#endif
    return out;
}

void unpack_owned_from_host(Particles& p, int& cap_io, const std::vector<MigratedParticle>& rec, bool collisional) {
    const int n = static_cast<int>(rec.size());
    const int need = std::max(1, n);
    if (cap_io < need || p.collisional != collisional || static_cast<int>(p.x.extent(0)) < need) {
        p.allocate(need, collisional);
        cap_io = need;
    }
    p.N = n;
    if (n == 0) return;

    auto sub = [&](auto v) { return Kokkos::subview(v, Kokkos::make_pair(0, n)); };
    auto hx = Kokkos::create_mirror_view(sub(p.x)), hy = Kokkos::create_mirror_view(sub(p.y)), hz = Kokkos::create_mirror_view(sub(p.z));
    const bool has_ip = p.has_int_pos();
    decltype(Kokkos::create_mirror_view(sub(p.ix))) hix, hiy, hiz;
    if (has_ip) {
        hix = Kokkos::create_mirror_view(sub(p.ix));
        hiy = Kokkos::create_mirror_view(sub(p.iy));
        hiz = Kokkos::create_mirror_view(sub(p.iz));
    }
    auto hvx = Kokkos::create_mirror_view(sub(p.vx)), hvy = Kokkos::create_mirror_view(sub(p.vy)), hvz = Kokkos::create_mirror_view(sub(p.vz));
    auto hcvx = Kokkos::create_mirror_view(sub(p.cvx)), hcvy = Kokkos::create_mirror_view(sub(p.cvy)), hcvz = Kokkos::create_mirror_view(sub(p.cvz));
    auto hax = Kokkos::create_mirror_view(sub(p.ax)), hay = Kokkos::create_mirror_view(sub(p.ay)), haz = Kokkos::create_mirror_view(sub(p.az));
    auto hm = Kokkos::create_mirror_view(sub(p.mass)), hdt = Kokkos::create_mirror_view(sub(p.dt_adapt));
    auto hlev = Kokkos::create_mirror_view(sub(p.level)), horig = Kokkos::create_mirror_view(sub(p.orig_index));

    for (int i = 0; i < n; i++) {
        const auto& q = rec[i];
        hx(i) = q.x; hy(i) = q.y; hz(i) = q.z;
        if (has_ip) { hix(i) = q.ix; hiy(i) = q.iy; hiz(i) = q.iz; }
        hvx(i) = q.vx; hvy(i) = q.vy; hvz(i) = q.vz;
        hcvx(i) = q.cvx; hcvy(i) = q.cvy; hcvz(i) = q.cvz;
        hax(i) = q.ax; hay(i) = q.ay; haz(i) = q.az;
        hm(i) = q.mass; hdt(i) = q.dt_adapt;
        hlev(i) = q.level; horig(i) = q.orig_index;
    }
    Kokkos::deep_copy(sub(p.x), hx); Kokkos::deep_copy(sub(p.y), hy); Kokkos::deep_copy(sub(p.z), hz);
    if (has_ip) { Kokkos::deep_copy(sub(p.ix), hix); Kokkos::deep_copy(sub(p.iy), hiy); Kokkos::deep_copy(sub(p.iz), hiz); }
    Kokkos::deep_copy(sub(p.vx), hvx); Kokkos::deep_copy(sub(p.vy), hvy); Kokkos::deep_copy(sub(p.vz), hvz);
    Kokkos::deep_copy(sub(p.cvx), hcvx); Kokkos::deep_copy(sub(p.cvy), hcvy); Kokkos::deep_copy(sub(p.cvz), hcvz);
    Kokkos::deep_copy(sub(p.ax), hax); Kokkos::deep_copy(sub(p.ay), hay); Kokkos::deep_copy(sub(p.az), haz);
    Kokkos::deep_copy(sub(p.mass), hm); Kokkos::deep_copy(sub(p.dt_adapt), hdt);
    Kokkos::deep_copy(sub(p.level), hlev); Kokkos::deep_copy(sub(p.orig_index), horig);

#ifdef ENABLE_COLLISIONAL
    if (collisional) {
        auto hpid = Kokkos::create_mirror_view(sub(p.particle_id));
        auto hsid = Kokkos::create_mirror_view(sub(p.subsystem_id));
        auto hkw = Kokkos::create_mirror_view(sub(p.stellar_type));
        auto hmz = Kokkos::create_mirror_view(sub(p.m_zams));
        auto hage = Kokkos::create_mirror_view(sub(p.stellar_age));
        auto hrad = Kokkos::create_mirror_view(sub(p.stellar_radius));
        auto hlum = Kokkos::create_mirror_view(sub(p.luminosity));
        auto hcore = Kokkos::create_mirror_view(sub(p.core_mass));
        auto hsm = Kokkos::create_mirror_view(sub(p.spin_mag));
        auto hdt0 = Kokkos::create_mirror_view(sub(p.dt_level0));
        auto hgm = Kokkos::create_mirror_view(sub(p.grad_mag));
        auto sp_sub = Kokkos::subview(p.spin_vec, Kokkos::make_pair(0, n), Kokkos::ALL);
        auto hsp = Kokkos::create_mirror_view(sp_sub);
        for (int i = 0; i < n; i++) {
            const auto& q = rec[i];
            hpid(i) = q.particle_id; hsid(i) = q.subsystem_id; hkw(i) = q.stellar_type;
            hmz(i) = q.m_zams; hage(i) = q.stellar_age; hrad(i) = q.stellar_radius;
            hlum(i) = q.luminosity; hcore(i) = q.core_mass;
            hsp(i, 0) = q.spin[0]; hsp(i, 1) = q.spin[1]; hsp(i, 2) = q.spin[2];
            hsm(i) = q.spin_mag; hdt0(i) = q.dt_level0; hgm(i) = q.grad_mag;
        }
        Kokkos::deep_copy(sub(p.particle_id), hpid);
        Kokkos::deep_copy(sub(p.subsystem_id), hsid);
        Kokkos::deep_copy(sub(p.stellar_type), hkw);
        Kokkos::deep_copy(sub(p.m_zams), hmz);
        Kokkos::deep_copy(sub(p.stellar_age), hage);
        Kokkos::deep_copy(sub(p.stellar_radius), hrad);
        Kokkos::deep_copy(sub(p.luminosity), hlum);
        Kokkos::deep_copy(sub(p.core_mass), hcore);
        Kokkos::deep_copy(sp_sub, hsp);
        Kokkos::deep_copy(sub(p.spin_mag), hsm);
        Kokkos::deep_copy(sub(p.dt_level0), hdt0);
        Kokkos::deep_copy(sub(p.grad_mag), hgm);
    }
#endif
    p.pack_pos_range(0, n);
    p.pack_vel_range(0, n);
    p.layout_dirty_lo = 0;
    p.layout_dirty_hi = INT_MAX;
    p.layout_version++;
}

}  // namespace

uint64_t morton_encode_3d(double x, double y, double z, const double lo[3], double inv_span) noexcept {
    const uint64_t qx = quantize_axis(x, lo[0], inv_span);
    const uint64_t qy = quantize_axis(y, lo[1], inv_span);
    const uint64_t qz = quantize_axis(z, lo[2], inv_span);
    return spread_bits_21(qx) | (spread_bits_21(qy) << 1) | (spread_bits_21(qz) << 2);
}

double point_aabb_dist2(double x, double y, double z, const RankAABB& b) noexcept {
    if (b.count <= 0) return std::numeric_limits<double>::infinity();
    const double p[3] = {x, y, z};
    double d2 = 0.0;
    for (int k = 0; k < 3; k++) {
        double d = 0.0;
        if (p[k] < b.lo[k]) d = b.lo[k] - p[k];
        else if (p[k] > b.hi[k]) d = p[k] - b.hi[k];
        d2 += d * d;
    }
    return d2;
}

double aabb_aabb_dist2(const RankAABB& a, const RankAABB& b) noexcept {
    if (a.count <= 0 || b.count <= 0) return std::numeric_limits<double>::infinity();
    double d2 = 0.0;
    for (int k = 0; k < 3; k++) {
        double d = 0.0;
        if (a.hi[k] < b.lo[k]) d = b.lo[k] - a.hi[k];
        else if (b.hi[k] < a.lo[k]) d = a.lo[k] - b.hi[k];
        d2 += d * d;
    }
    return d2;
}

int DomainParticles::owner_rank(const MortonKey128& key) const noexcept {
    const int n_ranks = static_cast<int>(splitters.size()) - 1;
    if (n_ranks <= 1) return 0;
    auto it = std::upper_bound(splitters.begin() + 1, splitters.begin() + n_ranks, key);
    return static_cast<int>(it - (splitters.begin() + 1));
}

void DomainParticles::assign_local(const Particles& src) {
    const auto rec = pack_owned_to_host(src, src.N);
    unpack_owned_from_host(local, local_capacity, rec, src.collisional);
    N_owned = src.N;
    N_halo = 0;
    halo_source_rank.clear();
    int64_t nloc64 = N_owned;
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        MPI_CHECK(MPI_Allreduce(&nloc64, &N_total, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    } else
#endif
    {
        N_total = nloc64;
    }
    update_rank_boxes();
}

void DomainParticles::update_rank_boxes() {
    RankAABB my_box{};
    my_box.count = N_owned;
    if (N_owned > 0) {
        auto sub = [&](auto v) {
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(0, N_owned)));
        };
        auto hx = sub(local.x), hy = sub(local.y), hz = sub(local.z);
        my_box.lo[0] = my_box.hi[0] = hx(0);
        my_box.lo[1] = my_box.hi[1] = hy(0);
        my_box.lo[2] = my_box.hi[2] = hz(0);
        for (int i = 1; i < N_owned; i++) {
            my_box.lo[0] = std::min(my_box.lo[0], hx(i)); my_box.hi[0] = std::max(my_box.hi[0], hx(i));
            my_box.lo[1] = std::min(my_box.lo[1], hy(i)); my_box.hi[1] = std::max(my_box.hi[1], hy(i));
            my_box.lo[2] = std::min(my_box.lo[2], hz(i)); my_box.hi[2] = std::max(my_box.hi[2], hz(i));
        }
    }
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        const int R = MPIComm::size();
        rank_boxes.resize(R);
        MPI_CHECK(MPI_Allgather(&my_box, static_cast<int>(sizeof(RankAABB)), MPI_BYTE,
                                rank_boxes.data(), static_cast<int>(sizeof(RankAABB)), MPI_BYTE, MPIComm::comm()));
        return;
    }
#endif
    rank_boxes.assign(1, my_box);
}

void DomainParticles::rebalance(const double* weights) {
    clear_halo();
    const bool coll = local.collisional;
    std::vector<MigratedParticle> owned = pack_owned_to_host(local, N_owned);

    int64_t nloc64 = N_owned;
#ifdef USE_MPI
    const int R = MPIComm::is_distributed() ? MPIComm::size() : 1;
    const int my_rank = MPIComm::is_distributed() ? MPIComm::rank() : 0;
    if (R > 1) {
        MPI_CHECK(MPI_Allreduce(&nloc64, &N_total, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    } else
#else
    const int R = 1;
    const int my_rank = 0;
#endif
    {
        N_total = nloc64;
    }

    splitters.assign(R + 1, MortonKey128{0ULL, 0ULL});
    splitters[R] = MortonKey128{std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max()};
    if (N_total <= 0) {
        update_rank_boxes();
        return;
    }

    // 1. Global domain bounding box
    double loc_lo[3] = {std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
    double loc_hi[3] = {std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest()};
    for (const auto& q : owned) {
        loc_lo[0] = std::min(loc_lo[0], q.x); loc_hi[0] = std::max(loc_hi[0], q.x);
        loc_lo[1] = std::min(loc_lo[1], q.y); loc_hi[1] = std::max(loc_hi[1], q.y);
        loc_lo[2] = std::min(loc_lo[2], q.z); loc_hi[2] = std::max(loc_hi[2], q.z);
    }
    double glo_lo[3] = {loc_lo[0], loc_lo[1], loc_lo[2]};
    double glo_hi[3] = {loc_hi[0], loc_hi[1], loc_hi[2]};
#ifdef USE_MPI
    if (R > 1) {
        MPI_CHECK(MPI_Allreduce(loc_lo, glo_lo, 3, MPI_DOUBLE, MPI_MIN, MPIComm::comm()));
        MPI_CHECK(MPI_Allreduce(loc_hi, glo_hi, 3, MPI_DOUBLE, MPI_MAX, MPIComm::comm()));
    }
#endif
    for (int d = 0; d < 3; d++) domain_lo[d] = glo_lo[d];
    const double raw_span = std::max({glo_hi[0] - glo_lo[0], glo_hi[1] - glo_lo[1], glo_hi[2] - glo_lo[2]});
    domain_span = raw_span * (1.0 + 1e-9) + 1e-300;
    const double inv_span = 1.0 / domain_span;

    // 2. Global subsystem C.O.M. accumulation (guarantees 100% co-location of binaries/triples across MPI ranks)
    std::unordered_map<int, std::array<double, 4>> sub_com;
    if (coll) {
        for (const auto& q : owned) {
            if (q.subsystem_id >= 0) {
                const double w = q.mass > 0.0 ? q.mass : 1.0;
                auto& s = sub_com[q.subsystem_id];
                s[0] += w;
                s[1] += w * q.x;
                s[2] += w * q.y;
                s[3] += w * q.z;
            }
        }
#ifdef USE_MPI
        if (R > 1) {
            std::vector<SubsysComAccum> loc_sub;
            loc_sub.reserve(sub_com.size());
            for (const auto& kv : sub_com) {
                loc_sub.push_back(SubsysComAccum{kv.first, kv.second[0], kv.second[1], kv.second[2], kv.second[3]});
            }
            const int n_loc_sub = static_cast<int>(loc_sub.size());
            std::vector<int> counts(R, 0), displs(R, 0);
            MPI_CHECK(MPI_Allgather(&n_loc_sub, 1, MPI_INT, counts.data(), 1, MPI_INT, MPIComm::comm()));
            int tot_sub = 0;
            for (int r = 0; r < R; r++) {
                displs[r] = tot_sub * static_cast<int>(sizeof(SubsysComAccum));
                counts[r] *= static_cast<int>(sizeof(SubsysComAccum));
                tot_sub += counts[r] / static_cast<int>(sizeof(SubsysComAccum));
            }
            if (tot_sub > 0) {
                std::vector<SubsysComAccum> all_sub(tot_sub);
                MPI_CHECK(MPI_Allgatherv(loc_sub.data(), n_loc_sub * static_cast<int>(sizeof(SubsysComAccum)), MPI_BYTE,
                                         all_sub.data(), counts.data(), displs.data(), MPI_BYTE, MPIComm::comm()));
                sub_com.clear();
                for (const auto& e : all_sub) {
                    auto& s = sub_com[e.sid];
                    s[0] += e.m; s[1] += e.mx; s[2] += e.my; s[3] += e.mz;
                }
            }
        }
#endif
    }

    // 3. Assign 128-bit Morton keys (subsystem members share identical (morton(c.o.m.), sid))
    std::vector<double> w_owned(N_owned, 1.0);
    if (weights) {
        for (int i = 0; i < N_owned; i++) w_owned[i] = std::max(1e-30, weights[i]);
    }
    for (int i = 0; i < N_owned; i++) {
        auto& q = owned[i];
        if (coll && q.subsystem_id >= 0) {
            const auto& sc = sub_com[q.subsystem_id];
            const double inv_m = sc[0] > 0.0 ? (1.0 / sc[0]) : 1.0;
            q.key.hi = morton_encode_3d(sc[1] * inv_m, sc[2] * inv_m, sc[3] * inv_m, domain_lo, inv_span);
            q.key.lo = static_cast<uint64_t>(static_cast<uint32_t>(q.subsystem_id));
        } else {
            q.key.hi = morton_encode_3d(q.x, q.y, q.z, domain_lo, inv_span);
            const uint64_t uid = coll ? static_cast<uint32_t>(q.particle_id) : static_cast<uint32_t>(q.orig_index);
            q.key.lo = (1ULL << 62) | (static_cast<uint64_t>(static_cast<uint32_t>(my_rank)) << 32) | uid;
        }
    }

    // Sort local particles (carrying weights) in Morton order
    std::vector<int> ord(N_owned);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (!(owned[a].key == owned[b].key)) return owned[a].key < owned[b].key;
        return coll ? (owned[a].particle_id < owned[b].particle_id) : (owned[a].orig_index < owned[b].orig_index);
    });
    {
        std::vector<MigratedParticle> sorted_owned(N_owned);
        std::vector<double> sorted_w(N_owned);
        for (int i = 0; i < N_owned; i++) {
            sorted_owned[i] = owned[ord[i]];
            sorted_w[i] = w_owned[ord[i]];
        }
        owned.swap(sorted_owned);
        w_owned.swap(sorted_w);
    }

#ifdef USE_MPI
    if (R > 1) {
        // 4. Distributed weighted sample sort to pick R - 1 balanced splitters
        // Collapse identical keys (subsystem members) into single weighted super-items so splitters never cut equal keys
        std::vector<WeightedSample> groups;
        groups.reserve(N_owned);
        for (int i = 0; i < N_owned; i++) {
            if (!groups.empty() && groups.back().key == owned[i].key) groups.back().weight += w_owned[i];
            else groups.push_back(WeightedSample{owned[i].key, w_owned[i]});
        }
        const int S_max = std::max(64, 16 * R);
        std::vector<WeightedSample> loc_samples;
        if (static_cast<int>(groups.size()) <= S_max) {
            loc_samples = groups;
        } else {
            loc_samples.resize(S_max);
            double tot_w = 0.0;
            for (const auto& g : groups) tot_w += g.weight;
            const double bucket_w = tot_w / S_max;
            int idx = 0;
            double acc = 0.0;
            for (int s = 0; s < S_max; s++) {
                const double target = (s + 0.5) * bucket_w;
                while (idx + 1 < static_cast<int>(groups.size()) && acc + groups[idx].weight < target) {
                    acc += groups[idx].weight;
                    idx++;
                }
                loc_samples[s] = WeightedSample{groups[idx].key, bucket_w};
            }
        }

        const int n_loc_s = static_cast<int>(loc_samples.size());
        std::vector<int> scnt(R, 0), sdisp(R, 0);
        MPI_CHECK(MPI_Allgather(&n_loc_s, 1, MPI_INT, scnt.data(), 1, MPI_INT, MPIComm::comm()));
        int tot_s = 0;
        for (int r = 0; r < R; r++) {
            sdisp[r] = tot_s * static_cast<int>(sizeof(WeightedSample));
            scnt[r] *= static_cast<int>(sizeof(WeightedSample));
            tot_s += scnt[r] / static_cast<int>(sizeof(WeightedSample));
        }
        std::vector<WeightedSample> all_s(tot_s);
        if (tot_s > 0) {
            MPI_CHECK(MPI_Allgatherv(loc_samples.data(), n_loc_s * static_cast<int>(sizeof(WeightedSample)), MPI_BYTE,
                                     all_s.data(), scnt.data(), sdisp.data(), MPI_BYTE, MPIComm::comm()));
        }
        std::sort(all_s.begin(), all_s.end(), [](const WeightedSample& a, const WeightedSample& b) { return a.key < b.key; });
        // Merge equal keys across ranks (split subsystems)
        std::vector<WeightedSample> merged_s;
        merged_s.reserve(all_s.size());
        for (const auto& s : all_s) {
            if (!merged_s.empty() && merged_s.back().key == s.key) merged_s.back().weight += s.weight;
            else merged_s.push_back(s);
        }
        double total_sample_w = 0.0;
        for (const auto& s : merged_s) total_sample_w += s.weight;
        int cur = 0;
        double cum_w = 0.0;
        for (int r = 1; r < R; r++) {
            const double target_w = (static_cast<double>(r) / R) * total_sample_w;
            while (cur + 1 < static_cast<int>(merged_s.size()) && cum_w + merged_s[cur].weight < target_w) {
                cum_w += merged_s[cur].weight;
                cur++;
            }
            // Choose next distinct key so rank r starts cleanly at a key boundary
            const int split_idx = std::min(cur + 1, static_cast<int>(merged_s.size()) - 1);
            splitters[r] = merged_s.empty() ? MortonKey128{0ULL, 0ULL} : merged_s[split_idx].key;
            if (splitters[r] < splitters[r - 1]) splitters[r] = splitters[r - 1];
        }

        // 5. Route owned particles across ranks via MPI_Alltoallv
        std::vector<int> send_cnt(R, 0), recv_cnt(R, 0);
        std::vector<int> dest(N_owned, 0);
        for (int i = 0; i < N_owned; i++) {
            dest[i] = owner_rank(owned[i].key);
            send_cnt[dest[i]]++;
        }
        MPI_CHECK(MPI_Alltoall(send_cnt.data(), 1, MPI_INT, recv_cnt.data(), 1, MPI_INT, MPIComm::comm()));

        std::vector<int> s_off(R, 0), r_off(R, 0), s_bytes(R, 0), r_bytes(R, 0), s_disp_b(R, 0), r_disp_b(R, 0);
        int tot_recv = 0;
        for (int r = 0; r < R; r++) {
            if (r > 0) s_off[r] = s_off[r - 1] + send_cnt[r - 1];
            r_off[r] = tot_recv;
            tot_recv += recv_cnt[r];
            s_bytes[r] = send_cnt[r] * static_cast<int>(sizeof(MigratedParticle));
            r_bytes[r] = recv_cnt[r] * static_cast<int>(sizeof(MigratedParticle));
            s_disp_b[r] = s_off[r] * static_cast<int>(sizeof(MigratedParticle));
            r_disp_b[r] = r_off[r] * static_cast<int>(sizeof(MigratedParticle));
        }
        std::vector<MigratedParticle> send_buf(N_owned);
        std::vector<int> cursor = s_off;
        for (int i = 0; i < N_owned; i++) send_buf[cursor[dest[i]]++] = owned[i];

        std::vector<MigratedParticle> recv_buf(tot_recv);
        MPI_CHECK(MPI_Alltoallv(send_buf.data(), s_bytes.data(), s_disp_b.data(), MPI_BYTE,
                                recv_buf.data(), r_bytes.data(), r_disp_b.data(), MPI_BYTE, MPIComm::comm()));
        std::sort(recv_buf.begin(), recv_buf.end(), [&](const MigratedParticle& a, const MigratedParticle& b) {
            if (!(a.key == b.key)) return a.key < b.key;
            return coll ? (a.particle_id < b.particle_id) : (a.orig_index < b.orig_index);
        });
        owned.swap(recv_buf);
    }
#endif

    N_owned = static_cast<int>(owned.size());
    unpack_owned_from_host(local, local_capacity, owned, coll);
    update_rank_boxes();
}

int DomainParticles::exchange_halo(double r_cut) {
    clear_halo();
    if (r_cut < 0.0) return 0;
#ifdef USE_MPI
    if (!MPIComm::is_distributed()) return 0;
    const int R = MPIComm::size();
    const int my_rank = MPIComm::rank();
    if (static_cast<int>(rank_boxes.size()) != R) update_rank_boxes();

    const double r_cut2 = r_cut * r_cut;
    const RankAABB& my_box = rank_boxes[my_rank];

    // Symmetric candidate neighbor filter: aabb_aabb_dist2(my_box, rank_boxes[r]) == aabb_aabb_dist2(rank_boxes[r], my_box)
    std::vector<int> ngb_ranks;
    for (int r = 0; r < R; r++) {
        if (r == my_rank) continue;
        if (aabb_aabb_dist2(my_box, rank_boxes[r]) <= r_cut2) ngb_ranks.push_back(r);
    }
    if (ngb_ranks.empty()) return 0;

    auto sub = [&](auto v) {
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(0, N_owned)));
    };
    auto hx = sub(local.x), hy = sub(local.y), hz = sub(local.z);
    auto hvx = sub(local.vx), hvy = sub(local.vy), hvz = sub(local.vz);
    auto hm = sub(local.mass);
    auto horig = sub(local.orig_index);
#ifdef ENABLE_COLLISIONAL
    Kokkos::View<int*, Kokkos::HostSpace> hpid, hsid;
    if (local.collisional && N_owned > 0) {
        hpid = sub(local.particle_id);
        hsid = sub(local.subsystem_id);
    }
#endif

    const size_t K = ngb_ranks.size();
    std::vector<std::vector<HaloParticle>> send_lists(K);
    std::vector<int> send_cnt(K, 0), recv_cnt(K, 0);
    for (size_t k = 0; k < K; k++) {
        const RankAABB& rb = rank_boxes[ngb_ranks[k]];
        auto& lst = send_lists[k];
        for (int i = 0; i < N_owned; i++) {
            if (point_aabb_dist2(hx(i), hy(i), hz(i), rb) <= r_cut2) {
                HaloParticle hp{};
                hp.x = hx(i); hp.y = hy(i); hp.z = hz(i);
                hp.vx = hvx(i); hp.vy = hvy(i); hp.vz = hvz(i);
                hp.mass = hm(i);
                hp.orig_index = horig(i);
#ifdef ENABLE_COLLISIONAL
                if (local.collisional) {
                    hp.particle_id = hpid(i);
                    hp.subsystem_id = hsid(i);
                }
#endif
                lst.push_back(hp);
            }
        }
        send_cnt[k] = static_cast<int>(lst.size());
    }

    std::vector<MPI_Request> reqs;
    reqs.reserve(2 * K);
    for (size_t k = 0; k < K; k++) {
        MPI_Request r1, r2;
        MPI_CHECK(MPI_Irecv(&recv_cnt[k], 1, MPI_INT, ngb_ranks[k], 410, MPIComm::comm(), &r1));
        MPI_CHECK(MPI_Isend(&send_cnt[k], 1, MPI_INT, ngb_ranks[k], 410, MPIComm::comm(), &r2));
        reqs.push_back(r1);
        reqs.push_back(r2);
    }
    MPI_CHECK(MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE));

    int tot_halo = 0;
    std::vector<int> r_off(K, 0);
    for (size_t k = 0; k < K; k++) {
        r_off[k] = tot_halo;
        tot_halo += recv_cnt[k];
    }
    std::vector<HaloParticle> recv_halo(tot_halo);
    reqs.clear();
    for (size_t k = 0; k < K; k++) {
        if (recv_cnt[k] > 0) {
            MPI_Request rq;
            MPI_CHECK(MPI_Irecv(recv_halo.data() + r_off[k],
                                recv_cnt[k] * static_cast<int>(sizeof(HaloParticle)), MPI_BYTE,
                                ngb_ranks[k], 411, MPIComm::comm(), &rq));
            reqs.push_back(rq);
        }
        if (send_cnt[k] > 0) {
            MPI_Request sq;
            MPI_CHECK(MPI_Isend(send_lists[k].data(),
                                send_cnt[k] * static_cast<int>(sizeof(HaloParticle)), MPI_BYTE,
                                ngb_ranks[k], 411, MPIComm::comm(), &sq));
            reqs.push_back(sq);
        }
    }
    if (!reqs.empty()) MPI_CHECK(MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE));
    if (tot_halo == 0) return 0;

    // Grow `local` capacity if needed while preserving [0, N_owned) owned particle state
    const int needed = N_owned + tot_halo;
    if (local_capacity < needed || static_cast<int>(local.x.extent(0)) < needed) {
        const auto saved_owned = pack_owned_to_host(local, N_owned);
        const int new_cap = std::max(needed, local_capacity * 3 / 2);
        local.allocate(new_cap, local.collisional);
        local_capacity = new_cap;
        unpack_owned_from_host(local, local_capacity, saved_owned, local.collisional);
        local.N = N_owned;
    }

    auto hrange = Kokkos::make_pair(N_owned, N_owned + tot_halo);
    auto dx = Kokkos::subview(local.x, hrange), dy = Kokkos::subview(local.y, hrange), dz = Kokkos::subview(local.z, hrange);
    auto dvx = Kokkos::subview(local.vx, hrange), dvy = Kokkos::subview(local.vy, hrange), dvz = Kokkos::subview(local.vz, hrange);
    auto dm = Kokkos::subview(local.mass, hrange);
    auto dorig = Kokkos::subview(local.orig_index, hrange);
    auto mx = Kokkos::create_mirror_view(dx), my = Kokkos::create_mirror_view(dy), mz = Kokkos::create_mirror_view(dz);
    auto mvx = Kokkos::create_mirror_view(dvx), mvy = Kokkos::create_mirror_view(dvy), mvz = Kokkos::create_mirror_view(dvz);
    auto mm = Kokkos::create_mirror_view(dm);
    auto morig = Kokkos::create_mirror_view(dorig);
    for (int i = 0; i < tot_halo; i++) {
        mx(i) = recv_halo[i].x; my(i) = recv_halo[i].y; mz(i) = recv_halo[i].z;
        mvx(i) = recv_halo[i].vx; mvy(i) = recv_halo[i].vy; mvz(i) = recv_halo[i].vz;
        mm(i) = recv_halo[i].mass;
        morig(i) = recv_halo[i].orig_index;
    }
    Kokkos::deep_copy(dx, mx); Kokkos::deep_copy(dy, my); Kokkos::deep_copy(dz, mz);
    Kokkos::deep_copy(dvx, mvx); Kokkos::deep_copy(dvy, mvy); Kokkos::deep_copy(dvz, mvz);
    Kokkos::deep_copy(dm, mm);
    Kokkos::deep_copy(dorig, morig);
#ifdef ENABLE_COLLISIONAL
    if (local.collisional) {
        auto dpid = Kokkos::subview(local.particle_id, hrange);
        auto dsid = Kokkos::subview(local.subsystem_id, hrange);
        auto mpid = Kokkos::create_mirror_view(dpid);
        auto msid = Kokkos::create_mirror_view(dsid);
        for (int i = 0; i < tot_halo; i++) {
            mpid(i) = recv_halo[i].particle_id;
            msid(i) = recv_halo[i].subsystem_id;
        }
        Kokkos::deep_copy(dpid, mpid);
        Kokkos::deep_copy(dsid, msid);
    }
#endif
    local.pack_pos_range(N_owned, tot_halo);
    local.pack_vel_range(N_owned, tot_halo);
    local.N = N_owned;

    N_halo = tot_halo;
    halo_source_rank.resize(tot_halo);
    for (size_t k = 0; k < K; k++) {
        for (int j = 0; j < recv_cnt[k]; j++) halo_source_rank[r_off[k] + j] = ngb_ranks[k];
    }
    return N_halo;
#else
    return 0;
#endif
}

#ifdef USE_HDF5
int DomainParticles::load_hdf5_striped(const std::string& path, bool collisional_mode, bool auto_rebalance) {
    clear_halo();
    const int R = MPIComm::is_distributed() ? MPIComm::size() : 1;
    const int my_rank = MPIComm::is_distributed() ? MPIComm::rank() : 0;

    hid_t fapl = H5P_DEFAULT, dxpl = H5P_DEFAULT;
#if defined(USE_MPI) && defined(H5_HAVE_PARALLEL)
    h5::Handle fapl_h, dxpl_h;
    if (R > 1) {
        fapl_h = h5::Handle(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
        H5Pset_fapl_mpio(fapl_h, MPIComm::comm(), MPI_INFO_NULL);
        dxpl_h = h5::Handle(H5Pcreate(H5P_DATASET_XFER), H5Pclose);
        H5Pset_dxpl_mpio(dxpl_h, H5FD_MPIO_COLLECTIVE);
        fapl = fapl_h;
        dxpl = dxpl_h;
    }
#endif
    hid_t raw_f = H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
    if (raw_f < 0) return 1;
    h5::Handle f(raw_f, H5Fclose);

    h5::Handle grp;
    hid_t loc = f;
    if (h5::exists(f, "PartType4")) { grp = h5::open_group(f, "PartType4"); loc = grp; }
    else if (h5::exists(f, "PartType1")) { grp = h5::open_group(f, "PartType1"); loc = grp; }
    else if (h5::exists(f, "PartType0")) { grp = h5::open_group(f, "PartType0"); loc = grp; }

    size_t ncol_pos = 0;
    const size_t n_tot = h5::dataset_rows(loc, "Coordinates", &ncol_pos);
    if (ncol_pos != 3) h5::fail("Coordinates dataset must be N x 3");

    const size_t file_off = (static_cast<size_t>(my_rank) * n_tot) / static_cast<size_t>(R);
    const size_t file_end = (static_cast<size_t>(my_rank + 1) * n_tot) / static_cast<size_t>(R);
    const size_t file_cnt = file_end - file_off;

    std::vector<double> coords, vels, masses;
    h5::read_hyperslab(loc, "Coordinates", file_off, file_cnt, coords, dxpl);
    h5::read_hyperslab(loc, "Velocities", file_off, file_cnt, vels, dxpl);
    h5::read_hyperslab(loc, "Masses", file_off, file_cnt, masses, dxpl);

    std::vector<int64_t> pids64;
    if (h5::exists(loc, "ParticleIDs")) {
        h5::read_hyperslab(loc, "ParticleIDs", file_off, file_cnt, pids64, dxpl);
    }
    std::vector<int> sids, kws;
    std::vector<double> rads;
    if (collisional_mode) {
        if (h5::exists(loc, "SubsystemID")) h5::read_hyperslab(loc, "SubsystemID", file_off, file_cnt, sids, dxpl);
        if (h5::exists(loc, "StellarType")) h5::read_hyperslab(loc, "StellarType", file_off, file_cnt, kws, dxpl);
        if (h5::exists(loc, "StellarRadius")) h5::read_hyperslab(loc, "StellarRadius", file_off, file_cnt, rads, dxpl);
    }

    std::vector<MigratedParticle> rec(file_cnt);
    for (size_t i = 0; i < file_cnt; i++) {
        auto& q = rec[i];
        q.x = coords[3 * i + 0]; q.y = coords[3 * i + 1]; q.z = coords[3 * i + 2];
        q.vx = vels[3 * i + 0];  q.vy = vels[3 * i + 1];  q.vz = vels[3 * i + 2];
        q.mass = masses[i];
        const int gid = !pids64.empty() ? static_cast<int>(pids64[i]) : static_cast<int>(file_off + i);
        q.orig_index = gid;
        q.particle_id = gid;
        q.subsystem_id = !sids.empty() ? sids[i] : -1;
        q.stellar_type = !kws.empty() ? kws[i] : 1;
        q.stellar_radius = !rads.empty() ? rads[i] : 0.0;
        q.m_zams = q.mass;
    }

    N_owned = static_cast<int>(file_cnt);
    N_total = static_cast<int64_t>(n_tot);
    unpack_owned_from_host(local, local_capacity, rec, collisional_mode);
    if (auto_rebalance) rebalance();
    else update_rank_boxes();
    return 0;
}

void DomainParticles::write_hdf5_striped(const std::string& path, double time_code) const {
    const int R = MPIComm::is_distributed() ? MPIComm::size() : 1;
    const int my_rank = MPIComm::is_distributed() ? MPIComm::rank() : 0;
    const bool coll = local.collisional;

    std::vector<int> counts(R, N_owned);
#ifdef USE_MPI
    if (R > 1) {
        MPI_CHECK(MPI_Allgather(&N_owned, 1, MPI_INT, counts.data(), 1, MPI_INT, MPIComm::comm()));
    }
#endif
    std::vector<size_t> offsets(R, 0);
    size_t tot_rows = 0;
    for (int r = 0; r < R; r++) {
        offsets[r] = tot_rows;
        tot_rows += static_cast<size_t>(counts[r]);
    }

    const auto owned = pack_owned_to_host(local, N_owned);
    std::vector<double> coords(3 * static_cast<size_t>(N_owned)), vels(3 * static_cast<size_t>(N_owned));
    std::vector<double> masses(N_owned), rads(coll ? N_owned : 0);
    std::vector<int64_t> pids(N_owned);
    std::vector<int> sids(coll ? N_owned : 0), kws(coll ? N_owned : 0);
    for (int i = 0; i < N_owned; i++) {
        coords[3 * i + 0] = owned[i].x; coords[3 * i + 1] = owned[i].y; coords[3 * i + 2] = owned[i].z;
        vels[3 * i + 0] = owned[i].vx;  vels[3 * i + 1] = owned[i].vy;  vels[3 * i + 2] = owned[i].vz;
        masses[i] = owned[i].mass;
        pids[i] = coll ? static_cast<int64_t>(owned[i].particle_id) : static_cast<int64_t>(owned[i].orig_index);
        if (coll) {
            sids[i] = owned[i].subsystem_id;
            kws[i] = owned[i].stellar_type;
            rads[i] = owned[i].stellar_radius;
        }
    }

#if defined(USE_MPI) && defined(H5_HAVE_PARALLEL)
    if (R > 1) {
        h5::Handle fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
        H5Pset_fapl_mpio(fapl, MPIComm::comm(), MPI_INFO_NULL);
        h5::Handle dxpl(H5Pcreate(H5P_DATASET_XFER), H5Pclose);
        H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_COLLECTIVE);
        hid_t raw_f = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
        if (raw_f < 0) h5::fail("cannot parallel-create " + path);
        h5::Handle f(raw_f, H5Fclose);
        auto hdr = h5::create_group(f, "Header");
        h5::attr(hdr, "Time", time_code);
        h5::attr(hdr, "NumPart_Total", std::vector<long long>{0, 0, 0, 0, static_cast<long long>(tot_rows), 0});
        auto g4 = h5::create_group(f, "PartType4");
        h5::create_dataset<double>(g4, "Coordinates", tot_rows, 3);
        h5::create_dataset<double>(g4, "Velocities", tot_rows, 3);
        h5::create_dataset<double>(g4, "Masses", tot_rows, 0);
        h5::create_dataset<int64_t>(g4, "ParticleIDs", tot_rows, 0);
        if (coll) {
            h5::create_dataset<int>(g4, "SubsystemID", tot_rows, 0);
            h5::create_dataset<int>(g4, "StellarType", tot_rows, 0);
            h5::create_dataset<double>(g4, "StellarRadius", tot_rows, 0);
        }
        const size_t my_off = offsets[my_rank], my_cnt = static_cast<size_t>(N_owned);
        h5::write_hyperslab<double>(g4, "Coordinates", my_off, my_cnt, coords.data(), 3, dxpl);
        h5::write_hyperslab<double>(g4, "Velocities", my_off, my_cnt, vels.data(), 3, dxpl);
        h5::write_hyperslab<double>(g4, "Masses", my_off, my_cnt, masses.data(), 0, dxpl);
        h5::write_hyperslab<int64_t>(g4, "ParticleIDs", my_off, my_cnt, pids.data(), 0, dxpl);
        if (coll) {
            h5::write_hyperslab<int>(g4, "SubsystemID", my_off, my_cnt, sids.data(), 0, dxpl);
            h5::write_hyperslab<int>(g4, "StellarType", my_off, my_cnt, kws.data(), 0, dxpl);
            h5::write_hyperslab<double>(g4, "StellarRadius", my_off, my_cnt, rads.data(), 0, dxpl);
        }
        return;
    }
#endif

    // Serial HDF5 fallback (single-rank or multi-rank streaming into hyperslabs with O(max_r N_r) RAM on rank 0)
    if (my_rank == 0) {
        auto f = h5::create_file(path);
        auto hdr = h5::create_group(f, "Header");
        h5::attr(hdr, "Time", time_code);
        h5::attr(hdr, "NumPart_Total", std::vector<long long>{0, 0, 0, 0, static_cast<long long>(tot_rows), 0});
        auto g4 = h5::create_group(f, "PartType4");
        h5::create_dataset<double>(g4, "Coordinates", tot_rows, 3);
        h5::create_dataset<double>(g4, "Velocities", tot_rows, 3);
        h5::create_dataset<double>(g4, "Masses", tot_rows, 0);
        h5::create_dataset<int64_t>(g4, "ParticleIDs", tot_rows, 0);
        if (coll) {
            h5::create_dataset<int>(g4, "SubsystemID", tot_rows, 0);
            h5::create_dataset<int>(g4, "StellarType", tot_rows, 0);
            h5::create_dataset<double>(g4, "StellarRadius", tot_rows, 0);
        }
        auto write_slice = [&](size_t off, size_t cnt, const double* c_p, const double* v_p, const double* m_p,
                               const int64_t* id_p, const int* sid_p, const int* kw_p, const double* r_p) {
            if (cnt == 0) return;
            h5::write_hyperslab<double>(g4, "Coordinates", off, cnt, c_p, 3);
            h5::write_hyperslab<double>(g4, "Velocities", off, cnt, v_p, 3);
            h5::write_hyperslab<double>(g4, "Masses", off, cnt, m_p, 0);
            h5::write_hyperslab<int64_t>(g4, "ParticleIDs", off, cnt, id_p, 0);
            if (coll) {
                h5::write_hyperslab<int>(g4, "SubsystemID", off, cnt, sid_p, 0);
                h5::write_hyperslab<int>(g4, "StellarType", off, cnt, kw_p, 0);
                h5::write_hyperslab<double>(g4, "StellarRadius", off, cnt, r_p, 0);
            }
        };
        write_slice(offsets[0], static_cast<size_t>(N_owned), coords.data(), vels.data(), masses.data(),
                    pids.data(), coll ? sids.data() : nullptr, coll ? kws.data() : nullptr, coll ? rads.data() : nullptr);
#ifdef USE_MPI
        std::vector<double> rc, rv, rm, rr;
        std::vector<int64_t> rpid;
        std::vector<int> rsid, rkw;
        for (int r = 1; r < R; r++) {
            const int cnt = counts[r];
            if (cnt <= 0) continue;
            rc.resize(3 * static_cast<size_t>(cnt)); rv.resize(3 * static_cast<size_t>(cnt));
            rm.resize(cnt); rpid.resize(cnt);
            MPI_CHECK(MPI_Recv(rc.data(), 3 * cnt, MPI_DOUBLE, r, 420, MPIComm::comm(), MPI_STATUS_IGNORE));
            MPI_CHECK(MPI_Recv(rv.data(), 3 * cnt, MPI_DOUBLE, r, 421, MPIComm::comm(), MPI_STATUS_IGNORE));
            MPI_CHECK(MPI_Recv(rm.data(), cnt, MPI_DOUBLE, r, 422, MPIComm::comm(), MPI_STATUS_IGNORE));
            MPI_CHECK(MPI_Recv(rpid.data(), cnt, MPI_INT64_T, r, 423, MPIComm::comm(), MPI_STATUS_IGNORE));
            if (coll) {
                rsid.resize(cnt); rkw.resize(cnt); rr.resize(cnt);
                MPI_CHECK(MPI_Recv(rsid.data(), cnt, MPI_INT, r, 424, MPIComm::comm(), MPI_STATUS_IGNORE));
                MPI_CHECK(MPI_Recv(rkw.data(), cnt, MPI_INT, r, 425, MPIComm::comm(), MPI_STATUS_IGNORE));
                MPI_CHECK(MPI_Recv(rr.data(), cnt, MPI_DOUBLE, r, 426, MPIComm::comm(), MPI_STATUS_IGNORE));
            }
            write_slice(offsets[r], static_cast<size_t>(cnt), rc.data(), rv.data(), rm.data(), rpid.data(),
                        coll ? rsid.data() : nullptr, coll ? rkw.data() : nullptr, coll ? rr.data() : nullptr);
        }
#endif
    }
#ifdef USE_MPI
    else if (N_owned > 0) {
        MPI_CHECK(MPI_Send(coords.data(), 3 * N_owned, MPI_DOUBLE, 0, 420, MPIComm::comm()));
        MPI_CHECK(MPI_Send(vels.data(), 3 * N_owned, MPI_DOUBLE, 0, 421, MPIComm::comm()));
        MPI_CHECK(MPI_Send(masses.data(), N_owned, MPI_DOUBLE, 0, 422, MPIComm::comm()));
        MPI_CHECK(MPI_Send(pids.data(), N_owned, MPI_INT64_T, 0, 423, MPIComm::comm()));
        if (coll) {
            MPI_CHECK(MPI_Send(sids.data(), N_owned, MPI_INT, 0, 424, MPIComm::comm()));
            MPI_CHECK(MPI_Send(kws.data(), N_owned, MPI_INT, 0, 425, MPIComm::comm()));
            MPI_CHECK(MPI_Send(rads.data(), N_owned, MPI_DOUBLE, 0, 426, MPIComm::comm()));
        }
    }
    if (R > 1) MPIComm::barrier();
#endif
}
#endif  // USE_HDF5

void DomainParticles::deallocate() {
    local.deallocate();
    N_owned = 0;
    N_halo = 0;
    local_capacity = 0;
    N_total = 0;
    splitters.clear();
    rank_boxes.clear();
    halo_source_rank.clear();
}
