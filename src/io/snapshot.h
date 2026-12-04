#pragma once
// Clean single-file GADGET-4 / GIZMO HDF5 science snapshots.
//
// Default path:
//   <SNAPSHOT_DIR>/<SNAPSHOT_BASE>_NNN.hdf5                  (e.g. snapshot_000.hdf5)
// Legacy LUNA hydro layout (SNAPSHOT_LUNA_CELLS = true):
//   <SNAPSHOT_DIR>/snapdir_NNN/<SNAPSHOT_BASE>_NNN.0.hdf5    (+ /cells 1x1x1 placeholder and /units)
//
// HDF5 group hierarchy:
//   /Header               Standard GADGET-4 / GIZMO attributes only: NumPart_ThisFile[6], NumPart_Total[6],
//                         NumPart_Total_HighWord[6], MassTable[6], Time, Redshift, BoxSize, NumFilesPerSnapshot,
//                         Omega0, OmegaLambda, HubbleParam, Flag_DoublePrecision, Code ("RUMI++"), CodeVersion,
//                         G, Dimensionless.
//   /Units                UnitLength_in_cm, UnitMass_in_g, UnitVelocity_in_cm_per_s, UnitTime_in_s,
//                         UnitDensity_in_cgs, UnitEnergy_in_cgs, UnitSystem, G_code, Dimensionless, plus
//                         stellar property unit metadata.
//   /Parameters           config_json, Step, SnapshotIndex, Softening, Integrator, Collisional, Time_Myr (if physical).
//   /Diagnostics          E_kin, E_pot, E_total, E_total_initial, dE_rel, dE_rel_max, collisional energy/momentum
//                         ledger (E_escape, E_gw, E_merge, E_sse, E_pn, E_sd, E_tidal, P_sink[3], L_sink[3]),
//                         subgroups /Diagnostics/Cluster (SNAPSHOT_CLUSTER_DIAG) and /Diagnostics/Tidal (TIDAL_FIELD).
//   /PartType4, /PartType5
//                         PartType4: stars / general N-body particles; PartType5: black holes (kw = 14).
//                         Coordinates [n,3], Velocities [n,3], Masses [n], ParticleIDs [n] (uint64),
//                         optional Potential [n], TimeStep [n], TimeBin [n]; collisional runs also StellarType [n],
//                         StellarRadius [n] (R_sun), Luminosity [n] (L_sun), CoreMass [n] (M_sun),
//                         ZAMSMass [n] (M_sun), StellarAge [n] (Myr), Spin [n,3] (dimensionless chi),
//                         SubsystemID [n], BinaryPartnerID [n] (int64).

#include "particles.h"
#include "diagnostics.h"
#include "cluster_diag.h"
#include <string>

struct SnapshotOptions {
    std::string dir = ".";          // SNAPSHOT_DIR
    std::string base = "snapshot";  // SNAPSHOT_BASE
    bool potential = true;          // SNAPSHOT_POTENTIAL: O(N^2) potential of every particle
    bool luna_cells = false;        // SNAPSHOT_LUNA_CELLS: legacy snapdir_NNN/*.0.hdf5 + /cells + /units
};

struct SnapshotMeta {
    double t = 0.0;                 // code time (TU)
    int step = 0;
    int index = 0;                  // NNN
    double G = 0.0, soft2 = 0.0;
    std::string integrator = "hhs";
    DiagnosticState diag{}, diag0{};
    std::string config_json;
    bool has_cluster = false;       // SNAPSHOT_CLUSTER_DIAG: cluster structure in /Diagnostics/Cluster
    ClusterDiag cluster{};
};

// Write one snapshot (one rank; through <file>.partial and a rename). Returns the path.
std::string write_snapshot(const SnapshotOptions& opt, const Particles& p, const SnapshotMeta& m);
