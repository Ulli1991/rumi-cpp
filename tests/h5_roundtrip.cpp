// Snapshot round trip & HDF5 IC test helper (CTests snapshot_roundtrip, snapshot_cluster_header, hdf5_ic_roundtrip):
//   h5-roundtrip <snapshot.hdf5> <restart.h5>
//       Checks clean GADGET-4/GIZMO HDF5 hierarchy (/Header, /Units, /Parameters, /Diagnostics, /PartType4..5)
//       and bitwise equality of every particle field against restart.h5.
//   h5-roundtrip --make-scaled-ic <src_snap.hdf5> <dst_ic.hdf5> <L_fac> <M_fac> <V_fac>
//       Writes an HDF5 IC in scaled CGS units (UnitLength *= L_fac, Coordinates /= L_fac, etc.).
//   h5-roundtrip --make-masstable-ic <dst_ic.hdf5>
//       Writes a GADGET-style multi-PartType HDF5 IC using Header/MassTable without Masses or StellarType datasets.
#include "h5_util.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int make_scaled_ic(const std::string& src_path, const std::string& dst_path,
                   double L_fac, double M_fac, double V_fac) {
    auto src = h5::open_file(src_path);
    auto dst = h5::create_file(dst_path);

    auto sH = h5::open_group(src, "Header");
    auto dH = h5::create_group(dst, "Header");
    h5::attr(dH, "Time", h5::get_double(sH, "Time"));
    h5::attr(dH, "BoxSize", h5::get_double(sH, "BoxSize") / L_fac);
    h5::attr(dH, "MassTable", std::vector<double>(6, 0.0));
    h5::attr(dH, "Dimensionless", 0);

    auto sU = h5::open_group(src, "Units");
    auto dU = h5::create_group(dst, "Units");
    const double L_new = h5::get_double(sU, "UnitLength_in_cm") * L_fac;
    const double M_new = h5::get_double(sU, "UnitMass_in_g") * M_fac;
    const double V_new = h5::get_double(sU, "UnitVelocity_in_cm_per_s") * V_fac;
    h5::attr(dU, "UnitLength_in_cm", L_new);
    h5::attr(dU, "UnitMass_in_g", M_new);
    h5::attr(dU, "UnitVelocity_in_cm_per_s", V_new);
    h5::attr(dU, "UnitTime_in_s", L_new / V_new);
    h5::attr(dU, "Dimensionless", 0);

    for (int t = 0; t < 6; t++) {
        const std::string gname = "PartType" + std::to_string(t);
        if (!h5::exists(src, gname)) continue;
        auto sG = h5::open_group(src, gname);
        auto dG = h5::create_group(dst, gname);
        std::vector<double> c, v, m;
        std::vector<uint64_t> ids;
        const size_t n = h5::read(sG, "Coordinates", c);
        h5::read(sG, "Velocities", v);
        h5::read(sG, "Masses", m);
        h5::read(sG, "ParticleIDs", ids);
        for (double& x : c) x /= L_fac;
        for (double& u : v) u /= V_fac;
        for (double& w : m) w /= M_fac;
        h5::write(dG, "Coordinates", c, 3);
        h5::write(dG, "Velocities", v, 3);
        h5::write(dG, "Masses", m);
        h5::write(dG, "ParticleIDs", ids);
        if (h5::exists(sG, "StellarType")) {
            std::vector<int> st; h5::read(sG, "StellarType", st); h5::write(dG, "StellarType", st);
        }
        for (const char* col : {"StellarRadius", "Luminosity", "CoreMass", "ZAMSMass", "StellarAge"}) {
            if (h5::exists(sG, col)) {
                std::vector<double> d; h5::read(sG, col, d); h5::write(dG, col, d);
            }
        }
        if (h5::exists(sG, "Spin")) {
            std::vector<double> sp; h5::read(sG, "Spin", sp); h5::write(dG, "Spin", sp, 3);
        }
    }
    return 0;
}

int make_masstable_ic(const std::string& dst_path) {
    auto dst = h5::create_file(dst_path);
    auto H = h5::create_group(dst, "Header");
    std::vector<long long> npart = {0, 2, 0, 0, 0, 2};
    std::vector<double> mtab = {0.0, 1.5, 0.0, 0.0, 0.0, 20.0};
    h5::attr(H, "NumPart_ThisFile", npart);
    h5::attr(H, "NumPart_Total", npart);
    h5::attr(H, "MassTable", mtab);
    h5::attr(H, "Time", 0.0);
    h5::attr(H, "Dimensionless", 0);

    // GADGET-2 style unit attributes directly on /Header (pc, M_sun, km/s)
    h5::attr(H, "UnitLength_in_cm", 3.08567758e18);
    h5::attr(H, "UnitMass_in_g", 1.9884099e33);
    h5::attr(H, "UnitVelocity_in_cm_per_s", 1e5);

    {
        auto g1 = h5::create_group(dst, "PartType1");
        std::vector<double> c = {-0.2, 0.0, 0.0,  0.2, 0.0, 0.0};
        std::vector<double> v = {0.0, -0.1, 0.0,  0.0, 0.1, 0.0};
        std::vector<uint64_t> ids = {10, 11};
        h5::write(g1, "Coordinates", c, 3);
        h5::write(g1, "Velocities", v, 3);
        h5::write(g1, "ParticleIDs", ids);
    }
    {
        auto g5 = h5::create_group(dst, "PartType5");
        std::vector<double> c = {-1e-3, 0.0, 0.0,  1e-3, 0.0, 0.0};
        std::vector<double> v = {0.0, -5.0, 0.0,   0.0, 5.0, 0.0};
        std::vector<uint64_t> ids = {0, 1};
        h5::write(g5, "Coordinates", c, 3);
        h5::write(g5, "Velocities", v, 3);
        h5::write(g5, "ParticleIDs", ids);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 7 && std::strcmp(argv[1], "--make-scaled-ic") == 0) {
            return make_scaled_ic(argv[2], argv[3], std::atof(argv[4]), std::atof(argv[5]), std::atof(argv[6]));
        }
        if (argc == 3 && std::strcmp(argv[1], "--make-masstable-ic") == 0) {
            return make_masstable_ic(argv[2]);
        }
        if (argc != 3) {
            std::fprintf(stderr, "usage: %s snapshot.hdf5 restart.h5\n", argv[0]);
            return 2;
        }

        auto snap = h5::open_file(argv[1]);
        auto rst = h5::open_file(argv[2]);
        auto rp = h5::open_group(rst, "particles");
        const long long N = h5::get_int(rp, "N");
        const bool coll = h5::get_int(rp, "collisional") != 0;
        std::vector<double> x, y, z, vx, vy, vz, m, rad, lum, cm, mz, age, spin;
        std::vector<int> pid, st, orig;
        h5::read(rp, "x", x); h5::read(rp, "y", y); h5::read(rp, "z", z);
        h5::read(rp, "vx", vx); h5::read(rp, "vy", vy); h5::read(rp, "vz", vz); h5::read(rp, "mass", m);
        h5::read(rp, "orig_index", orig);
        if (coll) {
            h5::read(rp, "particle_id", pid); h5::read(rp, "stellar_type", st);
            h5::read(rp, "stellar_radius", rad); h5::read(rp, "luminosity", lum);
            h5::read(rp, "core_mass", cm); h5::read(rp, "m_zams", mz);
            h5::read(rp, "stellar_age", age); h5::read(rp, "spin_vec", spin);
        }
        std::unordered_map<long long, long long> row;
        for (long long i = 0; i < N; i++) row[coll ? pid[i] : orig[i]] = i;

        int bad = 0;
        for (const char* g : {"Header", "Units", "Parameters", "Diagnostics"})
            if (!h5::exists(snap, g)) { std::printf("missing group %s\n", g); bad++; }
        if (bad > 0) return 1;

        auto H = h5::open_group(snap, "Header");
        auto U = h5::open_group(snap, "Units");
        auto Prm = h5::open_group(snap, "Parameters");
        auto D = h5::open_group(snap, "Diagnostics");

        // Clean GADGET-4/GIZMO /Header check
        if (h5::get_string(H, "Code") != "RUMI++") { std::printf("Header/Code != RUMI++\n"); bad++; }
        for (const char* forbidden : {"config_json", "E_kin", "Cluster_MassTotal"})
            if (h5::has_attr(H, forbidden)) { std::printf("non-GADGET attr %s found in /Header\n", forbidden); bad++; }

        for (const char* a : {"UnitLength_in_cm", "UnitMass_in_g", "UnitVelocity_in_cm_per_s", "UnitTime_in_s",
                              "UnitDensity_in_cgs", "UnitEnergy_in_cgs", "UnitSystem", "G_code", "Dimensionless"})
            if (!h5::has_attr(U, a)) { std::printf("Units lacks %s\n", a); bad++; }

        for (const char* a : {"config_json", "Step", "SnapshotIndex", "Softening", "Integrator", "Collisional"})
            if (!h5::has_attr(Prm, a)) { std::printf("Parameters lacks %s\n", a); bad++; }

        for (const char* a : {"E_kin", "E_pot", "E_total", "E_total_initial", "dE_rel", "dE_rel_max"})
            if (!h5::has_attr(D, a)) { std::printf("Diagnostics lacks %s\n", a); bad++; }

        long long seen = 0;
        const double t_snap = h5::get_double(H, "Time"), t_rst = h5::get_double(rst, "time");
        if (std::memcmp(&t_snap, &t_rst, sizeof(double)) != 0) { std::printf("time differs\n"); bad++; }
        for (int t : {0, 1, 2, 3, 4, 5}) {
            const std::string g = "PartType" + std::to_string(t);
            if (!h5::exists(snap, g)) continue;
            auto P = h5::open_group(snap, g);
            std::vector<double> c, v, mm, r, ll, cc, zz, aa, s;
            std::vector<uint64_t> ids;
            std::vector<int> sst;
            const size_t n = h5::read(P, "Coordinates", c);
            h5::read(P, "Velocities", v); h5::read(P, "Masses", mm); h5::read(P, "ParticleIDs", ids);
            if (coll) {
                h5::read(P, "StellarType", sst); h5::read(P, "StellarRadius", r);
                h5::read(P, "Luminosity", ll); h5::read(P, "CoreMass", cc);
                h5::read(P, "ZAMSMass", zz); h5::read(P, "StellarAge", aa);
                h5::read(P, "Spin", s);
            }
            for (size_t k = 0; k < n; k++) {
                auto it = row.find((long long)ids[k]);
                if (it == row.end()) { if (bad++ < 5) std::printf("id %llu not in the restart file\n", (unsigned long long)ids[k]); continue; }
                const long long i = it->second;
                const double a[7] = {c[3 * k], c[3 * k + 1], c[3 * k + 2], v[3 * k], v[3 * k + 1], v[3 * k + 2], mm[k]};
                const double b[7] = {x[i], y[i], z[i], vx[i], vy[i], vz[i], m[i]};
                bool same = std::memcmp(a, b, sizeof a) == 0;
                if (coll) {
                    same &= sst[k] == st[i] &&
                            std::memcmp(&r[k], &rad[i], sizeof(double)) == 0 &&
                            std::memcmp(&ll[k], &lum[i], sizeof(double)) == 0 &&
                            std::memcmp(&cc[k], &cm[i], sizeof(double)) == 0 &&
                            std::memcmp(&zz[k], &mz[i], sizeof(double)) == 0 &&
                            std::memcmp(&aa[k], &age[i], sizeof(double)) == 0 &&
                            std::memcmp(&s[3 * k], &spin[3 * i], 3 * sizeof(double)) == 0;
                    same &= (t == 5) == (st[i] == 14);
                }
                if (!same && bad++ < 5) std::printf("particle %llu differs\n", (unsigned long long)ids[k]);
            }
            seen += (long long)n;
        }
        if (seen != N) { std::printf("snapshot holds %lld of %lld particles\n", seen, N); bad++; }
        auto np = h5::get_doubles(H, "MassTable");
        if (np.size() != 6) { std::printf("MassTable has %zu entries\n", np.size()); bad++; }

        // Optional LUNA /cells + /units groups (when SNAPSHOT_LUNA_CELLS = true)
        if (h5::exists(snap, "cells")) {
            if (!h5::exists(snap, "units")) { std::printf("cells present without lowercase units\n"); bad++; }
            auto C = h5::open_group(snap, "cells");
            for (const char* a : {"time", "step", "gamma", "spatial_dimension", "Lx", "dx", "Nx_global", "Ly", "dy",
                                  "Ny_global", "Lz", "dz", "Nz_global", "x_start", "y_start", "z_start"})
                if (!h5::has_attr(C, a)) { std::printf("cells lacks attribute %s\n", a); bad++; }
            for (const char* d : {"density", "velocity_x", "velocity_y", "velocity_z", "pressure", "internal_energy"})
                if (!h5::exists(C, d)) { std::printf("cells lacks dataset %s\n", d); bad++; }
        }

        // Emit Diagnostics, Diagnostics/Cluster, and Diagnostics/Tidal attributes for snapshot_cluster_header
        if (h5::has_attr(D, "E_tidal")) {
            std::printf("header E_tidal");
            for (double v : h5::get_doubles(D, "E_tidal")) std::printf(" %.17g", v);
            std::printf("\n");
        }
        if (h5::exists(D, "Cluster")) {
            auto DC = h5::open_group(D, "Cluster");
            for (const char* a : {"MassTotal", "DensityCentre", "CoreRadius", "CoreDensity", "Sigma1D",
                                  "LagrangianRadii", "NBinaries", "NBinariesHard", "EBinaries"}) {
                if (!h5::has_attr(DC, a)) continue;
                std::printf("header Cluster_%s", a);
                for (double v : h5::get_doubles(DC, a)) std::printf(" %.17g", v);
                std::printf("\n");
            }
        }
        if (h5::exists(D, "Tidal")) {
            auto DT = h5::open_group(D, "Tidal");
            for (const char* a : {"RefPosition", "RefVelocity", "JacobiRadius"}) {
                if (!h5::has_attr(DT, a)) continue;
                std::printf("header Tidal_%s", a);
                for (double v : h5::get_doubles(DT, a)) std::printf(" %.17g", v);
                std::printf("\n");
            }
        }
        std::printf("round trip: %lld particles compared, %d mismatches\n", seen, bad);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
