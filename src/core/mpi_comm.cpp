#include "mpi_comm.h"
#include "profiling.h"
#include "constants.h"
#ifdef USE_MPI
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#endif
#ifdef USE_NCCL
#if defined(KOKKOS_ENABLE_HIP) && __has_include(<rccl/rccl.h>)
#include <rccl/rccl.h>
#else
#include <nccl.h>
#endif
#endif
#include "small_for.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <numeric>

bool gpu_aware_mpi_enabled() {
#if defined(USE_MPI) && (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL))
    static const bool ok = [] {
        if (const char* e = std::getenv("NBODY_GPU_AWARE_MPI")) return std::atoi(e) != 0;
#if defined(MPI_VERSION) && MPI_VERSION >= 4 && defined(MPI_INFO_ENV)
        int init = 0, fin = 0;
        MPI_Initialized(&init);
        MPI_Finalized(&fin);
        if (init && !fin) {
            char val[256] = {};
            int len = (int)sizeof(val), flag = 0;
            MPI_Info_get_string(MPI_INFO_ENV, "mpi_memory_alloc_kinds", &len, val, &flag);
            if (flag) {
#if defined(KOKKOS_ENABLE_CUDA)
                if (std::strstr(val, "cuda")) return true;
#elif defined(KOKKOS_ENABLE_HIP)
                if (std::strstr(val, "rocm")) return true;
#elif defined(KOKKOS_ENABLE_SYCL)
                if (std::strstr(val, "ze") || std::strstr(val, "sycl")) return true;
#endif
            }
        }
#endif
#if defined(MPIX_CUDA_AWARE_SUPPORT) && defined(KOKKOS_ENABLE_CUDA)
        return MPIX_Query_cuda_support() == 1;
#elif defined(MPIX_ROCM_AWARE_SUPPORT) && defined(KOKKOS_ENABLE_HIP)
        return MPIX_Query_rocm_support() == 1;
#else
        return false;
#endif
    }();
    return ok;
#else
    return false;
#endif
}

// =============================================================================
// MPIComm namespace implementation
// =============================================================================

namespace MPIComm {

static int s_rank = 0;
static int s_size = 1;
static int s_shm_rank = 0;
static int s_shm_size = 1;
static bool s_all_same_node = true;
#ifdef USE_MPI
static MPI_Comm s_comm = MPI_COMM_WORLD;
static MPI_Comm s_node_comm = MPI_COMM_NULL;

static void free_node_comm() {
    if (s_node_comm != MPI_COMM_NULL) {
        int init = 0, fin = 0;
        MPI_Initialized(&init);
        MPI_Finalized(&fin);
        if (init && !fin) MPI_Comm_free(&s_node_comm);
        s_node_comm = MPI_COMM_NULL;
    }
    s_shm_rank = 0;
    s_shm_size = 1;
    s_all_same_node = (s_size <= 1);
}

static void refresh_node_comm() {
    free_node_comm();
    if (s_comm == MPI_COMM_NULL || s_size <= 1) {
        s_shm_rank = 0;
        s_shm_size = 1;
        s_all_same_node = true;
        return;
    }
    MPI_CHECK(MPI_Comm_split_type(s_comm, MPI_COMM_TYPE_SHARED, s_rank, MPI_INFO_NULL, &s_node_comm));
    MPI_CHECK(MPI_Comm_rank(s_node_comm, &s_shm_rank));
    MPI_CHECK(MPI_Comm_size(s_node_comm, &s_shm_size));
    s_all_same_node = (s_shm_size == s_size);
}

MPI_Comm comm() { return s_comm; }
MPI_Comm node_comm() { return s_node_comm != MPI_COMM_NULL ? s_node_comm : s_comm; }
void attach(MPI_Comm c) {
    s_comm = c;
    if (s_comm != MPI_COMM_NULL) {
        MPI_CHECK(MPI_Comm_rank(s_comm, &s_rank));
        MPI_CHECK(MPI_Comm_size(s_comm, &s_size));
    } else {
        s_rank = 0;
        s_size = 1;
    }
    refresh_node_comm();
}
#endif

void init(int* argc, char*** argv) {
#ifdef USE_MPI
    int provided;
    MPI_CHECK(MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided));
    MPI_CHECK(MPI_Comm_rank(MPIComm::comm(), &s_rank));
    MPI_CHECK(MPI_Comm_size(MPIComm::comm(), &s_size));
    refresh_node_comm();

    if (s_rank == 0) {
        std::printf("MPI initialized: %d ranks (%s)\n", s_size,
                    s_all_same_node ? "shared-memory node" : "multi-node");
    }
#else
    (void)argc; (void)argv;
    s_rank = 0;
    s_size = 1;
    s_shm_rank = 0;
    s_shm_size = 1;
    s_all_same_node = true;
#endif
}

void finalize() {
#ifdef USE_MPI
    free_node_comm();
    MPI_CHECK(MPI_Finalize());
#endif
}

int rank() { return s_rank; }
int size() { return s_size; }
int shm_rank() { return s_shm_rank; }
int shm_size() { return s_shm_size; }
bool all_same_node() { return s_all_same_node; }
bool shm_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NBODY_MPI_SHM");
        return !e || std::atoi(e) != 0;
    }();
    return on;
}

void barrier() {
#ifdef USE_MPI
    MPI_CHECK(MPI_Barrier(MPIComm::comm()));
#endif
}

void reduce_min_max_sum(const double* in, double* mn, double* mx, double* sum, int n) {
#ifdef USE_MPI
    MPI_CHECK(MPI_Allreduce(in, mn, n, MPI_DOUBLE, MPI_MIN, MPIComm::comm()));
    MPI_CHECK(MPI_Allreduce(in, mx, n, MPI_DOUBLE, MPI_MAX, MPIComm::comm()));
    MPI_CHECK(MPI_Allreduce(in, sum, n, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
#else
    for (int i = 0; i < n; i++) mn[i] = mx[i] = sum[i] = in[i];
#endif
}

bool is_distributed() {
#ifdef USE_MPI
    return s_size > 1;
#else
    return false;
#endif
}

static bool s_domain_local_mode = false;
bool domain_local_mode() { return s_domain_local_mode; }
void set_domain_local_mode(bool v) { s_domain_local_mode = v; }

} // namespace MPIComm

// =============================================================================
// DistributedParticles implementation
// =============================================================================

void DistributedParticles::distribute_initial(Particles& global_particles) {
#ifdef USE_MPI
    int my_rank = MPIComm::rank();
    int n_ranks = MPIComm::size();

    if (n_ranks == 1) {
        // Single rank: just copy
        local = global_particles;
        N_local = local.N;
        N_total = N_local;
        my_start = 0;
        my_count = N_local;
        return;
    }

    // =========================================================================
    // Replicated particles approach (scatter-compute-gather)
    // All ranks get ALL particles. Each rank computes forces for a slice.
    // =========================================================================

    // Step 1: Rank 0 broadcasts total count
    if (my_rank == 0) {
        N_total = global_particles.N;
    }
    MPI_CHECK(MPI_Bcast(&N_total, 1, MPI_INT, 0, MPIComm::comm()));

    // Step 2: Compute force computation responsibility for each rank
    int base_count = N_total / n_ranks;
    int remainder = N_total % n_ranks;

    my_start = 0;
    for (int r = 0; r < my_rank; r++) {
        my_start += base_count + (r < remainder ? 1 : 0);
    }
    my_count = base_count + (my_rank < remainder ? 1 : 0);

    // N_local = N_total because all ranks have all particles
    N_local = N_total;

    // Step 3: Broadcast collisional flag before allocating (rank 0 set it in init)
    int coll_flag = (my_rank == 0) ? (int)global_particles.collisional : 0;
    MPI_CHECK(MPI_Bcast(&coll_flag, 1, MPI_INT, 0, MPIComm::comm()));

    // Step 4: Allocate local particles (full size on all ranks)
    local.allocate(N_total, (bool)coll_flag);

    // Step 4: Broadcast ALL particles from rank 0 to all ranks
    // Pack 11 double fields into 1 broadcast, 2 int fields into 1, 3 int64 fields into 1
    {
        constexpr int N_DBL_FIELDS = 11;  // x,y,z,vx,vy,vz,ax,ay,az,mass,dt
        constexpr int N_INT_FIELDS = 2;   // level, orig_index
        constexpr int N_I64_FIELDS = 3;   // ix, iy, iz

        std::vector<double> dbl_buf(N_DBL_FIELDS * (size_t)N_total);
        std::vector<int> int_buf(N_INT_FIELDS * (size_t)N_total);
        std::vector<int64_t> i64_buf(N_I64_FIELDS * (size_t)N_total);

        Particles& src = (my_rank == 0) ? global_particles : local;

        // Rank 0: copy from device to packed host buffers
        if (my_rank == 0) {
            auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.x);
            auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.y);
            auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.z);
            auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.vx);
            auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.vy);
            auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.vz);
            auto h_ax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.ax);
            auto h_ay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.ay);
            auto h_az = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.az);
            auto h_mass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.mass);
            auto h_dt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.dt_adapt);
            auto h_level = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.level);
            auto h_orig = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.orig_index);
            const bool has_ip = src.has_int_pos();
            Kokkos::View<int64_t*, Kokkos::HostSpace> h_ix, h_iy, h_iz;
            if (has_ip) {
                h_ix = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.ix);
                h_iy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.iy);
                h_iz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.iz);
            }
            for (int i = 0; i < N_total; i++) {
                double* dp = &dbl_buf[i * N_DBL_FIELDS];
                dp[0]=h_x(i); dp[1]=h_y(i); dp[2]=h_z(i);
                dp[3]=h_vx(i); dp[4]=h_vy(i); dp[5]=h_vz(i);
                dp[6]=h_ax(i); dp[7]=h_ay(i); dp[8]=h_az(i);
                dp[9]=h_mass(i); dp[10]=h_dt(i);
                int_buf[i*N_INT_FIELDS+0] = h_level(i);
                int_buf[i*N_INT_FIELDS+1] = h_orig(i);
                i64_buf[i*N_I64_FIELDS+0] = has_ip ? h_ix(i) : 0;
                i64_buf[i*N_I64_FIELDS+1] = has_ip ? h_iy(i) : 0;
                i64_buf[i*N_I64_FIELDS+2] = has_ip ? h_iz(i) : 0;
            }
        }

        // 3 broadcasts instead of 16
        MPI_CHECK(MPI_Bcast(dbl_buf.data(), N_DBL_FIELDS * N_total, MPI_DOUBLE, 0, MPIComm::comm()));
        MPI_CHECK(MPI_Bcast(int_buf.data(), N_INT_FIELDS * N_total, MPI_INT, 0, MPIComm::comm()));
        int has_ip_flag = (MPIComm::rank() == 0 && src.has_int_pos()) ? 1 : 0;
        MPI_CHECK(MPI_Bcast(&has_ip_flag, 1, MPI_INT, 0, MPIComm::comm()));
        if (has_ip_flag) {
            MPI_CHECK(MPI_Bcast(i64_buf.data(), N_I64_FIELDS * N_total, MPI_INT64_T, 0, MPIComm::comm()));
            local.ensure_int_pos();
        }

        // Unpack into per-field host mirrors and copy to device
        auto h_x = Kokkos::create_mirror_view(local.x);
        auto h_y = Kokkos::create_mirror_view(local.y);
        auto h_z = Kokkos::create_mirror_view(local.z);
        auto h_vx = Kokkos::create_mirror_view(local.vx);
        auto h_vy = Kokkos::create_mirror_view(local.vy);
        auto h_vz = Kokkos::create_mirror_view(local.vz);
        auto h_ax = Kokkos::create_mirror_view(local.ax);
        auto h_ay = Kokkos::create_mirror_view(local.ay);
        auto h_az = Kokkos::create_mirror_view(local.az);
        auto h_mass = Kokkos::create_mirror_view(local.mass);
        auto h_dt = Kokkos::create_mirror_view(local.dt_adapt);
        auto h_level = Kokkos::create_mirror_view(local.level);
        auto h_orig = Kokkos::create_mirror_view(local.orig_index);
        decltype(Kokkos::create_mirror_view(local.ix)) h_ix, h_iy, h_iz;
        if (has_ip_flag) {
            h_ix = Kokkos::create_mirror_view(local.ix);
            h_iy = Kokkos::create_mirror_view(local.iy);
            h_iz = Kokkos::create_mirror_view(local.iz);
        }
        for (int i = 0; i < N_total; i++) {
            const double* dp = &dbl_buf[i * N_DBL_FIELDS];
            h_x(i)=dp[0]; h_y(i)=dp[1]; h_z(i)=dp[2];
            h_vx(i)=dp[3]; h_vy(i)=dp[4]; h_vz(i)=dp[5];
            h_ax(i)=dp[6]; h_ay(i)=dp[7]; h_az(i)=dp[8];
            h_mass(i)=dp[9]; h_dt(i)=dp[10];
            h_level(i) = int_buf[i*N_INT_FIELDS+0];
            h_orig(i) = int_buf[i*N_INT_FIELDS+1];
            if (has_ip_flag) {
                h_ix(i) = i64_buf[i*N_I64_FIELDS+0];
                h_iy(i) = i64_buf[i*N_I64_FIELDS+1];
                h_iz(i) = i64_buf[i*N_I64_FIELDS+2];
            }
        }
        Kokkos::deep_copy(local.x, h_x);
        Kokkos::deep_copy(local.y, h_y);
        Kokkos::deep_copy(local.z, h_z);
        Kokkos::deep_copy(local.vx, h_vx);
        Kokkos::deep_copy(local.vy, h_vy);
        Kokkos::deep_copy(local.vz, h_vz);
        local.zero_kick_compensation();   // received velocities carry no local compensation
        Kokkos::deep_copy(local.ax, h_ax);
        Kokkos::deep_copy(local.ay, h_ay);
        Kokkos::deep_copy(local.az, h_az);
        Kokkos::deep_copy(local.mass, h_mass);
        Kokkos::deep_copy(local.dt_adapt, h_dt);
        Kokkos::deep_copy(local.level, h_level);
        Kokkos::deep_copy(local.orig_index, h_orig);
        if (has_ip_flag) {
            Kokkos::deep_copy(local.ix, h_ix);
            Kokkos::deep_copy(local.iy, h_iy);
            Kokkos::deep_copy(local.iz, h_iz);
        }
    }

    // Broadcast collisional fields if enabled (packed: 9 doubles + 3 ints → 2 broadcasts)
    if (local.collisional) {
        constexpr int N_COLL_DBL = 9;  // mzams, sage, srad, lum, cmass, smag, spin_vec[3]
        constexpr int N_COLL_INT = 3;  // pid, sid, stype

        std::vector<double> coll_dbl(N_COLL_DBL * (size_t)N_total);
        std::vector<int> coll_int(N_COLL_INT * (size_t)N_total);

        Particles& src = (my_rank == 0) ? global_particles : local;
        if (my_rank == 0) {
            auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.particle_id);
            auto h_sid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.subsystem_id);
            auto h_stype = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.stellar_type);
            auto h_mzams = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.m_zams);
            auto h_sage = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.stellar_age);
            auto h_srad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.stellar_radius);
            auto h_lum = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.luminosity);
            auto h_cmass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.core_mass);
            auto h_smag = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.spin_mag);
            auto h_spin = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), src.spin_vec);
            for (int i = 0; i < N_total; i++) {
                double* dp = &coll_dbl[i * N_COLL_DBL];
                dp[0]=h_mzams(i); dp[1]=h_sage(i); dp[2]=h_srad(i);
                dp[3]=h_lum(i); dp[4]=h_cmass(i); dp[5]=h_smag(i);
                dp[6]=h_spin(i, 0); dp[7]=h_spin(i, 1); dp[8]=h_spin(i, 2);
                int* ip = &coll_int[i * N_COLL_INT];
                ip[0]=h_pid(i); ip[1]=h_sid(i); ip[2]=h_stype(i);
            }
        }

        MPI_CHECK(MPI_Bcast(coll_dbl.data(), N_COLL_DBL * N_total, MPI_DOUBLE, 0, MPIComm::comm()));
        MPI_CHECK(MPI_Bcast(coll_int.data(), N_COLL_INT * N_total, MPI_INT, 0, MPIComm::comm()));

        auto h_pid = Kokkos::create_mirror_view(local.particle_id);
        auto h_sid = Kokkos::create_mirror_view(local.subsystem_id);
        auto h_stype = Kokkos::create_mirror_view(local.stellar_type);
        auto h_mzams = Kokkos::create_mirror_view(local.m_zams);
        auto h_sage = Kokkos::create_mirror_view(local.stellar_age);
        auto h_srad = Kokkos::create_mirror_view(local.stellar_radius);
        auto h_lum = Kokkos::create_mirror_view(local.luminosity);
        auto h_cmass = Kokkos::create_mirror_view(local.core_mass);
        auto h_smag = Kokkos::create_mirror_view(local.spin_mag);
        auto h_spin = Kokkos::create_mirror_view(local.spin_vec);
        for (int i = 0; i < N_total; i++) {
            const double* dp = &coll_dbl[i * N_COLL_DBL];
            h_mzams(i)=dp[0]; h_sage(i)=dp[1]; h_srad(i)=dp[2];
            h_lum(i)=dp[3]; h_cmass(i)=dp[4]; h_smag(i)=dp[5];
            h_spin(i, 0)=dp[6]; h_spin(i, 1)=dp[7]; h_spin(i, 2)=dp[8];
            const int* ip = &coll_int[i * N_COLL_INT];
            h_pid(i)=ip[0]; h_sid(i)=ip[1]; h_stype(i)=ip[2];
        }
        Kokkos::deep_copy(local.particle_id, h_pid);
        Kokkos::deep_copy(local.subsystem_id, h_sid);
        Kokkos::deep_copy(local.stellar_type, h_stype);
        Kokkos::deep_copy(local.m_zams, h_mzams);
        Kokkos::deep_copy(local.stellar_age, h_sage);
        Kokkos::deep_copy(local.stellar_radius, h_srad);
        Kokkos::deep_copy(local.luminosity, h_lum);
        Kokkos::deep_copy(local.core_mass, h_cmass);
        Kokkos::deep_copy(local.spin_mag, h_smag);
        Kokkos::deep_copy(local.spin_vec, h_spin);
    }

    // Pre-allocate MPI communication buffers to avoid cudaMalloc per allgather
    int max_per_rank = (N_total + n_ranks - 1) / n_ranks;
    mpi_acc_send_buf = Kokkos::View<double*>("mpi_acc_send", 3 * max_per_rank);
    mpi_acc_recv_buf = Kokkos::View<double*>("mpi_acc_recv", 3 * N_total);

    // Pre-allocate count/displacement vectors to avoid heap allocs per allgather
    mpi_counts.resize(n_ranks);
    mpi_displs.resize(n_ranks);

    if (my_rank == 0) {
        std::printf("Replicated particles: %d total, rank 0 computes forces for [%d, %d)\n",
                    N_total, my_start, my_start + my_count);
        std::printf("  MPI topology: i-partitioned (allgatherv)\n");
        const bool use_shm_print = MPIComm::all_same_node() && MPIComm::shm_enabled() && mpi_transport != MpiTransport::Nccl;
        std::printf("  MPI transport of the allgathers: %s\n",
                    mpi_transport == MpiTransport::Nccl ? "NCCL/RCCL"
                    : use_shm_print                     ? "MPI-3 shared memory (zero-copy)"
                    : !HAVE_GPU_BACKEND                 ? "host memory"
                                                        : "staged through pinned host memory");
    }

    // Pre-allocate persistent host-staged buffers
    host_send_dt.resize(max_per_rank + 1);
    host_recv_dt.resize(N_total);

    // MPI_Barrier removed: MPI_Bcast is already synchronizing
#else
    // Non-MPI: just use global particles directly
    local = global_particles;
    N_local = local.N;
    N_total = N_local;
    my_start = 0;
    my_count = N_local;
#endif
}

void DistributedParticles::sync_count() {
    N_total = local.N;
    N_local = N_total;
#ifdef USE_MPI
    int n_ranks = MPIComm::size();
    int my_rank = MPIComm::rank();
    int base_count = N_total / n_ranks;
    int remainder = N_total % n_ranks;
    my_start = 0;
    for (int r = 0; r < my_rank; r++) my_start += base_count + (r < remainder ? 1 : 0);
    my_count = base_count + (my_rank < remainder ? 1 : 0);
#else
    my_start = 0;
    my_count = N_total;
#endif
}

namespace {
// FNV-1a over raw bytes: bitwise-identical replicas give identical hashes
struct Fnv1a {
    uint64_t h = 1469598103934665603ULL;
    void add(const void* data, size_t n) {
        auto* b = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    template <class View> void add_view(const View& v, int n) {
        auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
        add(h_v.data(), sizeof(typename View::value_type) * (size_t)n * (v.rank() > 1 ? v.extent(1) : 1));
    }
};
}  // namespace

bool DistributedParticles::replicas_agree(int step) const {
#ifdef USE_MPI
    if (MPIComm::size() == 1) return true;
    Fnv1a f;
    f.add(&local.N, sizeof(local.N));
    f.add_view(local.x, local.N); f.add_view(local.y, local.N); f.add_view(local.z, local.N);
    f.add_view(local.vx, local.N); f.add_view(local.vy, local.N); f.add_view(local.vz, local.N);
    f.add_view(local.mass, local.N);
    if (local.collisional) { f.add_view(local.particle_id, local.N); f.add_view(local.spin_vec, local.N); }
    unsigned long long mine = f.h, lo = 0, hi = 0;
    MPI_CHECK(MPI_Allreduce(&mine, &lo, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPIComm::comm()));
    MPI_CHECK(MPI_Allreduce(&mine, &hi, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPIComm::comm()));
    if (lo == hi) return true;
    if (MPIComm::rank() == 0)
        std::printf("REPLICA MISMATCH at step %d: ranks hold different particle states\n", step);
    return false;
#else
    (void)step;
    return true;
#endif
}

void DistributedParticles::get_force_slice(int start, int count, int& slice_start, int& slice_count) const {
#ifdef USE_MPI
    int n_ranks = MPIComm::size();
    int my_rank = MPIComm::rank();

    if (n_ranks == 1) {
        slice_start = start;
        slice_count = count;
        return;
    }

    // Distribute [start, start+count) evenly among ranks
    int base = count / n_ranks;
    int remainder = count % n_ranks;

    slice_start = start;
    for (int r = 0; r < my_rank; r++) {
        slice_start += base + (r < remainder ? 1 : 0);
    }
    slice_count = base + (my_rank < remainder ? 1 : 0);

    // Clamp to valid range
    if (slice_start >= start + count) {
        slice_start = start + count;
        slice_count = 0;
    } else if (slice_start + slice_count > start + count) {
        slice_count = start + count - slice_start;
    }
#else
    slice_start = start;
    slice_count = count;
#endif
}

// =============================================================================
// Allgather of per-particle fields over sink slices (AUDIT G rows 4, 5)
// =============================================================================
// Every rank holds, for each segment s (one or two index ranges [start_s, start_s + count_s)), the values of nf fields
// (dt_adapt and/or ax, ay, az) of its slice of the segment (get_force_slice). One MPI_Allgatherv moves all of them:
// rank r sends its slice of segment 0 then of segment 1, nf interleaved doubles per particle, so two segments or
// dt + acc need one collective instead of two. The bytes that arrive are the computed values, so the result is
// bit-identical to separate gathers.
// Transport (MPI_TRANSPORT): "host" packs on the device, copies the send block to pinned host memory, gathers host
// buffers and copies the result back; "nccl" pads every rank's block to the largest and runs ncclAllGather on the
// Kokkos stream (USE_NCCL builds). Device buffers handed to a GPU-aware MPI (the deleted "device" transport) were
// 3-30x slower than host staging on raven (Open MPI 5.0.10 without coll/ucc or hcoll falls back to generic p2p
// algorithms; f24a76b: 3488 vs 1028 us); NCCL is fastest. Host builds gather in place.
MpiTransport mpi_transport = MpiTransport::Host;

MpiTransport parse_mpi_transport(const std::string& s) {
#ifdef USE_NCCL
    const bool nccl = true;
#else
    const bool nccl = false;
#endif
    if (s == "nccl" || (s == "auto" && nccl)) {
        if (nccl) return MpiTransport::Nccl;
        if (MPIComm::rank() == 0) std::fprintf(stderr, "MPI_TRANSPORT = nccl: not built with USE_NCCL, using host\n");
        return MpiTransport::Host;
    }
    if (s != "host" && s != "auto" && MPIComm::rank() == 0) {
        std::fprintf(stderr, "MPI_TRANSPORT = %s unknown, using host\n", s.c_str());
    }
    return MpiTransport::Host;
}

#if defined(USE_MPI) && defined(USE_NCCL)
// One NCCL/RCCL communicator over MPI_COMM_WORLD, created at the first gather (after Kokkos chose the device).
// Returns nullptr if initialization fails (e.g. isolated ROCR_VISIBLE_DEVICES on single-node Slurm), allowing
// graceful fallback to MPI-3 shared-memory / host transport without aborting the run!
static ncclComm_t nccl_comm() {
    static ncclComm_t comm = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        ncclUniqueId id{};
        ncclResult_t rc = ncclSuccess;
        if (MPIComm::rank() == 0) rc = ncclGetUniqueId(&id);
        int ok_loc = (rc == ncclSuccess) ? 1 : 0, ok_all = 0;
        MPI_CHECK(MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_MIN, MPIComm::comm()));
        if (ok_all) {
            MPI_CHECK(MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, MPIComm::comm()));
            rc = ncclCommInitRank(&comm, MPIComm::size(), id, MPIComm::rank());
            ok_loc = (rc == ncclSuccess && comm != nullptr) ? 1 : 0;
            MPI_CHECK(MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_MIN, MPIComm::comm()));
        }
        if (!ok_all) {
            if (comm) { ncclCommDestroy(comm); comm = nullptr; }
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "WARNING: ncclCommInitRank unavailable; falling back to MPI_TRANSPORT = host/shm\n");
            mpi_transport = MpiTransport::Host;
            return nullptr;
        }
        Kokkos::push_finalize_hook([] { if (comm) { ncclCommDestroy(comm); comm = nullptr; } });
    }
    return comm;
}
#endif

namespace {
// Owner rank of index ii of a segment of c particles split as get_force_slice does, and the slice start
KOKKOS_INLINE_FUNCTION void slice_owner(int c, int n, int ii, int& r, int& off) {
    const int base = c / n, rem = c % n;
    if (ii < rem * (base + 1)) { r = ii / (base + 1); off = ii - r * (base + 1); }
    else { r = rem + (ii - rem * (base + 1)) / base; off = ii - (r * base + rem); }
}
KOKKOS_INLINE_FUNCTION int slice_begin(int c, int n, int r) { const int b = c / n, m = c % n; return r * b + (r < m ? r : m); }
KOKKOS_INLINE_FUNCTION int slice_len(int c, int n, int r) { return c / n + (r < c % n ? 1 : 0); }
}  // namespace

#ifdef USE_MPI
void DistributedParticles::free_shm_gather() {
    if (shm_gather_win_ != MPI_WIN_NULL) {
        int init = 0, fin = 0;
        MPI_Initialized(&init);
        MPI_Finalized(&fin);
        if (init && !fin) {
            MPI_Win_unlock_all(shm_gather_win_);
            MPI_Win_free(&shm_gather_win_);
        }
    }
    shm_gather_win_ = MPI_WIN_NULL;
    shm_gather_comm_ = MPI_COMM_NULL;
    shm_gather_buf_ = nullptr;
    shm_gather_cap_ = 0;
    shm_gather_phase_ = 0;
}

void DistributedParticles::ensure_shm_gather(size_t need_doubles) {
    const size_t dbl_cap = 2 * need_doubles;
    MPI_Comm nc = MPIComm::node_comm();
    if (shm_gather_win_ != MPI_WIN_NULL && shm_gather_comm_ == nc && dbl_cap <= shm_gather_cap_) return;
    free_shm_gather();
    shm_gather_comm_ = nc;
    MPI_Info info = MPI_INFO_NULL;
    MPI_CHECK(MPI_Info_create(&info));
    MPI_CHECK(MPI_Info_set(info, "alloc_shared_noncontig", "false"));
#if defined(MPI_VERSION) && MPI_VERSION >= 4
    MPI_CHECK(MPI_Info_set(info, "mpi_assert_memory_alloc_kinds", "system"));
#endif
    void* base = nullptr;
    const MPI_Aint bytes = MPIComm::shm_rank() == 0 ? (MPI_Aint)(dbl_cap * sizeof(double)) : 0;
    MPI_CHECK(MPI_Win_allocate_shared(bytes, (int)sizeof(double), info, nc, &base, &shm_gather_win_));
    MPI_CHECK(MPI_Info_free(&info));
    if (MPIComm::shm_rank() > 0) {
        MPI_Aint sz0 = 0;
        int disp0 = 0;
        MPI_CHECK(MPI_Win_shared_query(shm_gather_win_, 0, &sz0, &disp0, &base));
    }
    shm_gather_buf_ = static_cast<double*>(base);
    MPI_CHECK(MPI_Win_lock_all(MPI_MODE_NOCHECK, shm_gather_win_));
    shm_gather_cap_ = dbl_cap;
    shm_gather_phase_ = 0;
}
#endif

void DistributedParticles::allgather_fields(const int* seg_start, const int* seg_count, int nseg, const int* fields,
                                            int nf) {
#ifdef USE_MPI
    const int n_ranks = MPIComm::size();
    if (n_ranks == 1) return;
    const int s0 = seg_start[0], c0 = seg_count[0];
    const int s1 = nseg > 1 ? seg_start[1] : 0, c1 = nseg > 1 ? seg_count[1] : 0;
    const int total = c0 + c1;
    if (total == 0) return;
    const int me = MPIComm::rank();

    for (int r = 0; r < n_ranks; r++) {
        mpi_counts[r] = nf * (slice_len(c0, n_ranks, r) + slice_len(c1, n_ranks, r));
        mpi_displs[r] = r == 0 ? 0 : mpi_displs[r - 1] + mpi_counts[r - 1];
    }
    const int n_send = mpi_counts[me], n_recv = nf * total;
    bool nccl = mpi_transport == MpiTransport::Nccl;
#if defined(USE_MPI) && defined(USE_NCCL)
    if (nccl && (!MPIComm::all_same_node() || !MPIComm::shm_enabled() || !kHostAccessibleDevice)) {
        if (!nccl_comm()) nccl = false;
    } else if (nccl && MPIComm::all_same_node() && MPIComm::shm_enabled() && kHostAccessibleDevice) {
        // On unified-memory APU nodes (MI300A), intra-node MPI-3 shared memory is direct zero-copy HBM!
        nccl = false;
    }
#endif
    const bool use_shm = !nccl && MPIComm::all_same_node() && MPIComm::shm_enabled();

    // fields: 0 = dt_adapt, 1 = ax, 2 = ay, 3 = az, 4 = grad_mag
    Kokkos::View<double*> F[5] = {local.dt_adapt, local.ax, local.ay, local.az, local.grad_mag};
    RawView f0{F[fields[0]].data()}, f1{nf > 1 ? F[fields[1]].data() : nullptr},
        f2{nf > 2 ? F[fields[2]].data() : nullptr}, f3{nf > 3 ? F[fields[3]].data() : nullptr};
    const int b0 = s0 + slice_begin(c0, n_ranks, me), l0 = slice_len(c0, n_ranks, me);
    const int b1 = s1 + slice_begin(c1, n_ranks, me);
    const int nmine = n_send / nf;
    const int nr = n_ranks;

    if (use_shm) {
        ensure_shm_gather((size_t)std::max(n_recv, 1));
        double* const cur_buf = shm_gather_buf_ + (shm_gather_phase_ ? (shm_gather_cap_ / 2) : 0);
        shm_gather_phase_ ^= 1;
        double* const my_shm = cur_buf + mpi_displs[me];
        if constexpr (kHostAccessibleDevice) {
            RawView shm_out{my_shm};
            Kokkos::parallel_for("gather_pack_shm", nmine, KOKKOS_LAMBDA(int k) {
                const int i = k < l0 ? b0 + k : b1 + (k - l0);
                double* o = &shm_out(nf * k);
                o[0] = f0(i);
                if (nf > 1) o[1] = f1(i);
                if (nf > 2) o[2] = f2(i);
                if (nf > 3) o[3] = f3(i);
            });
            Kokkos::fence();
            g_profiler.mpi_start();
            MPI_CHECK(MPI_Win_sync(shm_gather_win_));
            MPI_CHECK(MPI_Barrier(MPIComm::node_comm()));
            MPI_CHECK(MPI_Win_sync(shm_gather_win_));
            g_profiler.mpi_stop(8.0 * (n_send + n_recv));
            RawView shm_in{cur_buf};
            Kokkos::parallel_for("gather_unpack_shm", total, KOKKOS_LAMBDA(int k) {
                const int s = k < c0 ? 0 : 1;
                const int ii = s == 0 ? k : k - c0;
                int r, off;
                slice_owner(s == 0 ? c0 : c1, nr, ii, r, off);
                if (r == me) return;  // own slice is already in place on this rank's HBM/memory
                int pos = nf * (slice_begin(c0, nr, r) + slice_begin(c1, nr, r));
                if (s == 1) pos += nf * slice_len(c0, nr, r);
                pos += nf * off;
                const int i = (s == 0 ? s0 : s1) + ii;
                const double* q = &shm_in(pos);
                f0(i) = q[0];
                if (nf > 1) f1(i) = q[1];
                if (nf > 2) f2(i) = q[2];
                if (nf > 3) f3(i) = q[3];
            });
            Kokkos::fence();
            return;
        } else {
            if ((int)mpi_acc_send_buf.extent(0) < n_send) Kokkos::realloc(mpi_acc_send_buf, n_send);
            if ((int)mpi_acc_recv_buf.extent(0) < n_recv) Kokkos::realloc(mpi_acc_recv_buf, n_recv);
            RawView send{mpi_acc_send_buf.data()}, recv{mpi_acc_recv_buf.data()};
            Kokkos::parallel_for("gather_pack", nmine, KOKKOS_LAMBDA(int k) {
                const int i = k < l0 ? b0 + k : b1 + (k - l0);
                double* o = &send(nf * k);
                o[0] = f0(i);
                if (nf > 1) o[1] = f1(i);
                if (nf > 2) o[2] = f2(i);
                if (nf > 3) o[3] = f3(i);
            });
            using HostUnmgd = Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
            if (n_send > 0) {
                HostUnmgd shm_own(my_shm, (size_t)n_send);
                Kokkos::deep_copy(shm_own, Kokkos::subview(mpi_acc_send_buf, Kokkos::make_pair(0, n_send)));
            } else {
                Kokkos::fence();
            }
            g_profiler.mpi_start();
            MPI_CHECK(MPI_Win_sync(shm_gather_win_));
            MPI_CHECK(MPI_Barrier(MPIComm::node_comm()));
            MPI_CHECK(MPI_Win_sync(shm_gather_win_));
            g_profiler.mpi_stop(8.0 * (n_send + n_recv));
            HostUnmgd shm_all(cur_buf, (size_t)n_recv);
            Kokkos::deep_copy(Kokkos::subview(mpi_acc_recv_buf, Kokkos::make_pair(0, n_recv)), shm_all);
            Kokkos::parallel_for("gather_unpack", total, KOKKOS_LAMBDA(int k) {
                const int s = k < c0 ? 0 : 1;
                const int ii = s == 0 ? k : k - c0;
                int r, off;
                slice_owner(s == 0 ? c0 : c1, nr, ii, r, off);
                if (r == me) return;  // own slice is already in place on this rank's HBM/memory
                int pos = nf * (slice_begin(c0, nr, r) + slice_begin(c1, nr, r));
                if (s == 1) pos += nf * slice_len(c0, nr, r);
                pos += nf * off;
                const int i = (s == 0 ? s0 : s1) + ii;
                const double* q = &recv(pos);
                f0(i) = q[0];
                if (nf > 1) f1(i) = q[1];
                if (nf > 2) f2(i) = q[2];
                if (nf > 3) f3(i) = q[3];
            });
            Kokkos::fence();
            return;
        }
    }

    // NCCL gathers equal blocks: every rank's block padded to the largest (one particle more at most per segment)
    const int blk = nccl ? *std::max_element(mpi_counts.begin(), mpi_counts.end()) : 0;
    const int n_send_buf = nccl ? blk : n_send, n_recv_buf = nccl ? blk * n_ranks : n_recv;
    if ((int)mpi_acc_send_buf.extent(0) < n_send_buf) Kokkos::realloc(mpi_acc_send_buf, n_send_buf);
    if ((int)mpi_acc_recv_buf.extent(0) < n_recv_buf) Kokkos::realloc(mpi_acc_recv_buf, n_recv_buf);

    RawView send{mpi_acc_send_buf.data()}, recv{mpi_acc_recv_buf.data()};
    Kokkos::parallel_for("gather_pack", nmine, KOKKOS_LAMBDA(int k) {
        const int i = k < l0 ? b0 + k : b1 + (k - l0);
        double* o = &send(nf * k);
        o[0] = f0(i);
        if (nf > 1) o[1] = f1(i);
        if (nf > 2) o[2] = f2(i);
        if (nf > 3) o[3] = f3(i);
    });

    const bool stage = HAVE_GPU_BACKEND;   // host transport of a GPU build (host builds gather in place)
    if (nccl) {
#ifdef USE_NCCL
        // same stream as the pack and unpack kernels: no fence needed around it
        g_profiler.mpi_start();
#if defined(KOKKOS_ENABLE_HIP)
        auto stream = Kokkos::DefaultExecutionSpace().hip_stream();
#else
        auto stream = Kokkos::DefaultExecutionSpace().cuda_stream();
#endif
        if (ncclAllGather(mpi_acc_send_buf.data(), mpi_acc_recv_buf.data(), blk, ncclDouble, nccl_comm(),
                          stream) != ncclSuccess) {
            std::fprintf(stderr, "ncclAllGather failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        g_profiler.mpi_stop(8.0 * (n_send_buf + n_recv_buf));   // bytes sent + received by this rank
#endif
    } else if (stage) {
        if ((int)host_send_pinned.extent(0) < n_send) host_send_pinned = PinnedView("mpi_send_pinned", n_send);
        if ((int)host_recv_pinned.extent(0) < n_recv) host_recv_pinned = PinnedView("mpi_recv_pinned", n_recv);
        Kokkos::deep_copy(Kokkos::subview(host_send_pinned, Kokkos::make_pair(0, n_send)),
                          Kokkos::subview(mpi_acc_send_buf, Kokkos::make_pair(0, n_send)));
        g_profiler.mpi_start();
        MPI_CHECK(MPI_Allgatherv(host_send_pinned.data(), n_send, MPI_DOUBLE, host_recv_pinned.data(),
                                 mpi_counts.data(), mpi_displs.data(), MPI_DOUBLE, MPIComm::comm()));
        g_profiler.mpi_stop(8.0 * (n_send_buf + n_recv_buf));   // bytes sent + received by this rank
        Kokkos::deep_copy(Kokkos::subview(mpi_acc_recv_buf, Kokkos::make_pair(0, n_recv)),
                          Kokkos::subview(host_recv_pinned, Kokkos::make_pair(0, n_recv)));
    } else {
        Kokkos::fence();
        g_profiler.mpi_start();
        MPI_CHECK(MPI_Allgatherv(mpi_acc_send_buf.data(), n_send, MPI_DOUBLE, mpi_acc_recv_buf.data(),
                                 mpi_counts.data(), mpi_displs.data(), MPI_DOUBLE, MPIComm::comm()));
        g_profiler.mpi_stop(8.0 * (n_send_buf + n_recv_buf));   // bytes sent + received by this rank
    }

    Kokkos::parallel_for("gather_unpack", total, KOKKOS_LAMBDA(int k) {
        const int s = k < c0 ? 0 : 1;
        const int ii = s == 0 ? k : k - c0;
        int r, off;
        slice_owner(s == 0 ? c0 : c1, nr, ii, r, off);
        // rank r's block: nf x (slices of both segments of the ranks before r), then its segment-0 slice
        int pos = blk > 0 ? r * blk : nf * (slice_begin(c0, nr, r) + slice_begin(c1, nr, r));
        if (s == 1) pos += nf * slice_len(c0, nr, r);
        pos += nf * off;
        const int i = (s == 0 ? s0 : s1) + ii;
        const double* q = &recv(pos);
        f0(i) = q[0];
        if (nf > 1) f1(i) = q[1];
        if (nf > 2) f2(i) = q[2];
        if (nf > 3) f3(i) = q[3];
    });
    if (!nccl) Kokkos::fence();
#else
    (void)seg_start; (void)seg_count; (void)nseg; (void)fields; (void)nf;
#endif
}

void DistributedParticles::allgather_accelerations() {
    allgather_accelerations_subset(0, N_total);
}

void DistributedParticles::allgather_accelerations_subset(int start, int count) {
    const int f[3] = {1, 2, 3};
    allgather_fields(&start, &count, 1, f, 3);
}

void DistributedParticles::allgather_dt_acc_subset(int start, int count) {
    const int f[4] = {0, 1, 2, 3};
    allgather_fields(&start, &count, 1, f, 4);
}

void DistributedParticles::allgather_accelerations_two(int start0, int count0, int start1, int count1) {
    const int st[2] = {start0, start1}, ct[2] = {count0, count1}, f[3] = {1, 2, 3};
    allgather_fields(st, ct, 2, f, 3);
}

// MPI_NON_BLOCKING: the gathers of both sets are blocking (the device-buffer MPI_Iallgatherv went with
// MPI_TRANSPORT = device, f24a76b); wait_and_unpack_accelerations has nothing left to do
void DistributedParticles::iallgather_accelerations_subset(int start, int count, int slot) {
    (void)slot;
    allgather_accelerations_subset(start, count);
}

void DistributedParticles::wait_and_unpack_accelerations(int start, int count, int slot) {
    (void)start; (void)count; (void)slot;
}

void DistributedParticles::allgather_timestep() {
    allgather_timestep_subset(0, N_total);
}

void DistributedParticles::allgather_timestep_subset(int start, int count) {
    const int f[1] = {0};
    allgather_fields(&start, &count, 1, f, 1);
}

void DistributedParticles::gather_to_root(Particles& global_particles) {
    // In replicated mode, all ranks have all particles
    global_particles = local;
}

// Allreduce used by ring topology and tree-distributed force computation
void DistributedParticles::allreduce_accelerations_subset(int start, int count) {
#ifdef USE_MPI
    if (MPIComm::size() == 1 || count == 0) return;

    Kokkos::fence("mpi_comm.cpp:695");

    if (gpu_aware_mpi_enabled()) {
        // GPU-aware: pack ax/ay/az into buffer, allreduce in-place, unpack
        auto buf = mpi_acc_recv_buf;  // reuse recv buffer (size: 3 * N_total)
        auto lax = local.ax; auto lay = local.ay; auto laz = local.az;
        int st = start;

        Kokkos::parallel_for("pack_allreduce", count, KOKKOS_LAMBDA(int ii) {
            int i = st + ii;
            buf(3*ii)   = lax(i);
            buf(3*ii+1) = lay(i);
            buf(3*ii+2) = laz(i);
        });
        Kokkos::fence("mpi_comm.cpp:709");

        g_profiler.mpi_start();
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, buf.data(), 3 * count, MPI_DOUBLE,
                      MPI_SUM, MPIComm::comm()));
        g_profiler.mpi_stop(16.0 * 3 * count);   // bytes sent + received by this rank

        Kokkos::parallel_for("unpack_allreduce", count, KOKKOS_LAMBDA(int ii) {
            int i = st + ii;
            lax(i) = buf(3*ii);
            lay(i) = buf(3*ii+1);
            laz(i) = buf(3*ii+2);
        });
        Kokkos::fence("mpi_comm.cpp:722");
    } else {
        // Host-staged: copy to host, allreduce, copy back
        std::vector<double> buf(3 * count);
        auto h_ax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            Kokkos::subview(local.ax, Kokkos::make_pair(start, start + count)));
        auto h_ay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            Kokkos::subview(local.ay, Kokkos::make_pair(start, start + count)));
        auto h_az = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            Kokkos::subview(local.az, Kokkos::make_pair(start, start + count)));

        for (int i = 0; i < count; i++) {
            buf[3*i]   = h_ax(i);
            buf[3*i+1] = h_ay(i);
            buf[3*i+2] = h_az(i);
        }

        g_profiler.mpi_start();
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, buf.data(), 3 * count, MPI_DOUBLE,
                      MPI_SUM, MPIComm::comm()));
        g_profiler.mpi_stop(16.0 * 3 * count);   // bytes sent + received by this rank

        for (int i = 0; i < count; i++) {
            h_ax(i) = buf[3*i];
            h_ay(i) = buf[3*i+1];
            h_az(i) = buf[3*i+2];
        }

        Kokkos::deep_copy(Kokkos::subview(local.ax, Kokkos::make_pair(start, start + count)), h_ax);
        Kokkos::deep_copy(Kokkos::subview(local.ay, Kokkos::make_pair(start, start + count)), h_ay);
        Kokkos::deep_copy(Kokkos::subview(local.az, Kokkos::make_pair(start, start + count)), h_az);
    }

#endif // USE_MPI
}

void DistributedParticles::allreduce_timestep_subset(int start, int count) {
#ifdef USE_MPI
    if (MPIComm::size() == 1 || count == 0) return;

    Kokkos::fence("mpi_comm.cpp:763");

    if (gpu_aware_mpi_enabled()) {
        // GPU-aware: allreduce dt_adapt in-place via a contiguous buffer
        auto buf = Kokkos::subview(mpi_acc_recv_buf, Kokkos::make_pair(0, count));
        auto dt_f = local.dt_adapt;
        int st = start;

        Kokkos::parallel_for("pack_dt_allreduce", count, KOKKOS_LAMBDA(int ii) {
            buf(ii) = dt_f(st + ii);
        });
        Kokkos::fence("mpi_comm.cpp:775");

        g_profiler.mpi_start();
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, buf.data(), count, MPI_DOUBLE,
                      MPI_MIN, MPIComm::comm()));
        g_profiler.mpi_stop(16.0 * count);   // bytes sent + received by this rank

        Kokkos::parallel_for("unpack_dt_allreduce", count, KOKKOS_LAMBDA(int ii) {
            dt_f(st + ii) = buf(ii);
        });
        Kokkos::fence("mpi_comm.cpp:785");
    } else {
        // Host-staged
        auto h_dt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            Kokkos::subview(local.dt_adapt, Kokkos::make_pair(start, start + count)));

        std::vector<double> buf(count);
        for (int i = 0; i < count; i++) buf[i] = h_dt(i);

        g_profiler.mpi_start();
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, buf.data(), count, MPI_DOUBLE,
                      MPI_MIN, MPIComm::comm()));
        g_profiler.mpi_stop(16.0 * count);   // bytes sent + received by this rank

        for (int i = 0; i < count; i++) h_dt(i) = buf[i];
        Kokkos::deep_copy(Kokkos::subview(local.dt_adapt, Kokkos::make_pair(start, start + count)), h_dt);
    }

#endif // USE_MPI
}

// end allreduce functions
