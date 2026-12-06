#pragma once

#include "particles.h"
#include <Kokkos_Core.hpp>
#include <vector>
#include <cstdio>
#include <string>

#ifdef USE_MPI
#include <mpi.h>

// MPI error checking macro — wraps any MPI call, aborts on failure
#define MPI_CHECK(call) do { \
    int _mpi_err = (call); \
    if (_mpi_err != MPI_SUCCESS) { \
        char _mpi_msg[MPI_MAX_ERROR_STRING]; int _mpi_len; \
        MPI_Error_string(_mpi_err, _mpi_msg, &_mpi_len); \
        std::fprintf(stderr, "MPI error at %s:%d: %s\n", __FILE__, __LINE__, _mpi_msg); \
        MPI_Abort(MPI_COMM_WORLD, _mpi_err); \
    } \
} while(0)
#endif

// =============================================================================
// GPU-aware MPI runtime detection
// =============================================================================
// Automatically queries CUDA/ROCm MPI buffer support at runtime (OpenMPI MPIX_Query_*_support
// or NBODY_GPU_AWARE_MPI=0/1 override), falling back cleanly to pinned host staging.
// =============================================================================
// Check if we're on a GPU backend
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
#define HAVE_GPU_BACKEND 1
#else
#define HAVE_GPU_BACKEND 0
#endif

bool gpu_aware_mpi_enabled();

// MPI_TRANSPORT of the per-particle allgathers (mpi_comm.cpp allgather_fields): host = pack on the device, stage
// through pinned host memory; nccl = ncclAllGather on the Kokkos stream (USE_NCCL builds). Default (auto): nccl
// where built in, else host.
enum class MpiTransport { Host, Nccl };
extern MpiTransport mpi_transport;
// Parse MPI_TRANSPORT ("auto", "host", "nccl"); falls back to host for one the build lacks
MpiTransport parse_mpi_transport(const std::string& s);

// =============================================================================
// MPI Communication Module for Multi-GPU N-Body
//
// Architecture: Scatter-compute-gather paradigm (matching FROST paper)
//
// All ranks maintain a REPLICATED copy of ALL particles. The HHS recursion
// (partitioning, drifts, kicks) runs identically on all ranks, keeping them
// synchronized WITHOUT explicit communication.
//
// Only force computation is distributed: each rank computes forces for
// particles [my_start, my_start + my_count), then Allgather accelerations.
//
// This gives O(N) communication per force computation instead of O(N * 2^L)
// for ghost-exchange approaches.
// =============================================================================

// MPI wrapper that compiles with or without MPI
namespace MPIComm {

// Initialize MPI (no-op if MPI not enabled)
void init(int* argc, char*** argv);

// Finalize MPI
void finalize();

#ifdef USE_MPI
// The communicator of every RUMI++ collective (MPI_COMM_WORLD unless attach() set another)
MPI_Comm comm();
// Node-shared sub-communicator (MPI_COMM_TYPE_SHARED) of comm()
MPI_Comm node_comm();
// Library use: run on comm (the host initialised MPI and owns the communicator); rank and size are comm's
void attach(MPI_Comm comm);
#endif

// Get rank and size
int rank();
int size();
int shm_rank();
int shm_size();
bool all_same_node();
bool shm_enabled();

// Barrier
void barrier();

// Element-wise min, max and sum over the ranks (profiler report)
void reduce_min_max_sum(const double* in, double* mn, double* mx, double* sum, int n);

// Check if MPI is active (compiled with MPI and size > 1)
bool is_distributed();

// Scoped / global toggle for rank-local disjoint particle subsets (DOMAIN_DECOMP),
// disabling replicated-particle intra-node shared-memory subsystem work-stealing collectives.
bool domain_local_mode();
void set_domain_local_mode(bool v);

} // namespace MPIComm

// =============================================================================
// Distributed Particles Manager
// =============================================================================
struct DistributedParticles {
    // ALL particles, replicated on every rank
    Particles local;

    // This rank's responsibility for force computation
    // Rank r computes forces for particles [my_start, my_start + my_count)
    int my_start = 0;
    int my_count = 0;

    // Number of particles (same on all ranks in replicated mode)
    int N_local = 0;

    // Total particles (same as N_local in replicated mode)
    int N_total = 0;

    // Pre-allocated MPI communication buffers (packed [ax,ay,az] interleaved)
    // Avoids cudaMalloc/cudaFree per allgather call
    Kokkos::View<double*> mpi_acc_send_buf;  // size: 3 * max_per_rank (slot 0)
    Kokkos::View<double*> mpi_acc_recv_buf;  // size: 3 * N_total     (slot 0)

    // Pre-allocated per-rank count/displacement arrays for MPI_Allgatherv
    // Avoids heap allocation on every allgather call
    std::vector<int> mpi_counts;        // size: n_ranks
    std::vector<int> mpi_displs;        // size: n_ranks

    // Pinned host staging buffers of allgather_fields (grown on demand)
    using PinnedView = Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>;
    PinnedView host_send_pinned, host_recv_pinned;

    // Persistent host-staged buffers (reused across calls, avoids per-call allocation)
    std::vector<double> host_send_dt, host_recv_dt;  // timestep staging

#ifdef USE_MPI
    // MPI-3/MPI-4 intra-node shared-memory gather window (allocated once, resized on demand)
    MPI_Comm shm_gather_comm_ = MPI_COMM_NULL;
    MPI_Win shm_gather_win_ = MPI_WIN_NULL;
    double* shm_gather_buf_ = nullptr;
    size_t shm_gather_cap_ = 0;
    int shm_gather_phase_ = 0;
    void free_shm_gather();
    void ensure_shm_gather(size_t need_doubles);
    ~DistributedParticles() { free_shm_gather(); }
    DistributedParticles() = default;
    DistributedParticles(const DistributedParticles&) = delete;
    DistributedParticles& operator=(DistributedParticles&& o) noexcept {
        if (this != &o) {
            free_shm_gather();
            local = std::move(o.local);
            my_start = o.my_start; my_count = o.my_count;
            N_local = o.N_local; N_total = o.N_total;
            mpi_acc_send_buf = std::move(o.mpi_acc_send_buf);
            mpi_acc_recv_buf = std::move(o.mpi_acc_recv_buf);
            mpi_counts = std::move(o.mpi_counts);
            mpi_displs = std::move(o.mpi_displs);
            host_send_pinned = std::move(o.host_send_pinned);
            host_recv_pinned = std::move(o.host_recv_pinned);
            host_send_dt = std::move(o.host_send_dt);
            host_recv_dt = std::move(o.host_recv_dt);
            shm_gather_comm_ = o.shm_gather_comm_; o.shm_gather_comm_ = MPI_COMM_NULL;
            shm_gather_win_ = o.shm_gather_win_; o.shm_gather_win_ = MPI_WIN_NULL;
            shm_gather_buf_ = o.shm_gather_buf_; o.shm_gather_buf_ = nullptr;
            shm_gather_cap_ = o.shm_gather_cap_; o.shm_gather_cap_ = 0;
            shm_gather_phase_ = o.shm_gather_phase_; o.shm_gather_phase_ = 0;
        }
        return *this;
    }
#endif

    // Initialize distributed particles from a global particle set
    // Only rank 0 should have the full particle set initially
    // After this, ALL ranks have ALL particles (replicated)
    void distribute_initial(Particles& global_particles);

    // Recompute N_total and this rank's force slice after local.N changed (merger or escaper removal;
    // every rank removes the same particles from its replica)
    void sync_count();

    // Hash the replicated state (N, positions, velocities, masses; ids and spins in collisional
    // mode) and compare across ranks. Returns false, after printing the step, if any rank differs.
    bool replicas_agree(int step) const;

    // Allgather accelerations after distributed force computation
    // Each rank has computed accelerations for [my_start, my_start + my_count)
    // After this call, all ranks have full acceleration array
    void allgather_accelerations();

    // Allgather accelerations for a SUBSET of particles [start, start+count)
    // Packs ax/ay/az into a single MPI message (3x fewer MPI calls)
    void allgather_accelerations_subset(int start, int count);

    // MPI_NON_BLOCKING pair: the gather is blocking with the host and NCCL transports (allgather_accelerations_subset),
    // the wait a no-op
    void iallgather_accelerations_subset(int start, int count, int slot);
    void wait_and_unpack_accelerations(int start, int count, int slot);

    // One MPI_Allgatherv of nf fields (0 = dt_adapt, 1 = ax, 2 = ay, 3 = az, 4 = grad_mag; nf <= 4) over the force slices of one or
    // two segments [seg_start[s], seg_start[s] + seg_count[s]) (nseg <= 2). Transport: mpi_transport.
    void allgather_fields(const int* seg_start, const int* seg_count, int nseg, const int* fields, int nf);

    // dt_adapt and ax, ay, az of [start, start+count) in one collective (collisional time step)
    void allgather_dt_acc_subset(int start, int count);

    // ax, ay, az of two ranges (slow and fast sets of a cross force or gradient) in one collective
    void allgather_accelerations_two(int start0, int count0, int start1, int count1);

    // Allgather adaptive timesteps after distributed computation
    void allgather_timestep();

    // Allgather adaptive timesteps for a SUBSET of particles [start, start+count)
    void allgather_timestep_subset(int start, int count);

    // Gather particle data from all ranks to rank 0
    // In replicated mode, just returns local (all ranks have all data)
    void gather_to_root(Particles& global_particles);

    // Compute the slice of particles [start, start+count) that this rank
    // is responsible for in distributed force computation
    void get_force_slice(int start, int count, int& slice_start, int& slice_count) const;

    // =========================================================================
    // Allreduce for ring topology and tree-distributed force computation
    // Ring: partial forces from j-chunks → allreduce(SUM)
    // Tree: each rank processes a subset of tree groups → allreduce(SUM)
    // =========================================================================

    // Allreduce accelerations in-place for particles [start, start+count)
    // Packs ax/ay/az, calls MPI_Allreduce(MPI_IN_PLACE, MPI_SUM), unpacks
    void allreduce_accelerations_subset(int start, int count);

    // Allreduce timesteps in-place for particles [start, start+count)
    // Uses MPI_Allreduce(MPI_IN_PLACE, MPI_MIN) since timestep = min over j-interactions
    void allreduce_timestep_subset(int start, int count);
};

// =============================================================================
// MPI data types and tags
// =============================================================================
#ifdef USE_MPI

// Message tags
enum MPITags {
    TAG_PARTICLE_COUNT = 100,
    TAG_PARTICLE_DATA = 101,
};

#endif // USE_MPI
