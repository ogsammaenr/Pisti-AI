// ============================================================================
// Pişti AI — Zero-Download C++17 OpenCL GPU (+ OpenMP CPU) Max-Power DMC Trainer
// ============================================================================
//
// High-capacity 3-hidden-layer DouZero-style Deep Monte-Carlo Q(s, a) Network:
//   40 -> 256 -> 128 -> 64 -> 1  (SiLU hidden layers + Linear output head, 51,713 params)
//
// 0 MB external downloads! Uses the NVIDIA OpenCL runtime already installed
// with your NVIDIA GPU driver (`libOpenCL.so.1`) via dlopen, running:
//   1) Parallel Self-Play + TD(lambda) return generation directly in GPU VRAM
//   2) Rolling VRAM Replay Buffer (auto-sized safely to GPU MAX_MEM_ALLOC_SIZE)
//   3) Tiled 16x16 GEMM Forward / Backward + Clipped AdamW entirely on GPU
//   4) Fixed-set Exact-MC Validation RMSE on GPU
//   5) Duplicate 101-pt Arena Evaluation (DMC vs 2-Ply Bayesian Expectiminimax) on GPU
//   6) Automatic Best-Checkpoint Saving + OpenMP CPU fallback (`--backend cpu`)
//
// Compile (Linux, ~2 seconds, 0 MB download):
//   g++ -std=c++17 -O3 -march=native -fopenmp pisti_dmc_opencl.cpp -ldl -o pisti_dmc_opencl
//
// Run (1.2M hands on NVIDIA GPU — default):
//   ./pisti_dmc_opencl --rounds 12 --hands-per-round 100000 --out dmc-weights-max.json
//
// Run (2.0M hands on NVIDIA GPU):
//   ./pisti_dmc_opencl --rounds 16 --hands-per-round 125000 --epochs 4 --batch 4096 --out dmc-weights-2m.json
//
// Self-test (numerical finite-difference gradient check):
//   ./pisti_dmc_opencl --self-test
//
// Apply to web app:
//   cd .. && npm run apply:dmc-weights -- native-trainer/dmc-weights-max.json --pairs=60 --write
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// 0. Network Architecture Constants (v2 Max-Power: 40 -> 256 -> 128 -> 64 -> 1)
// ============================================================================

static constexpr int IN_DIM = 40;
static constexpr int H1_DIM = 256;
static constexpr int H2_DIM = 128;
static constexpr int H3_DIM = 64;
static constexpr float MAX_Q = 28.0f;
static constexpr int STEPS_PER_HAND = 36;  // 6 deals x 6 multi-card plies (nv >= 2)

static constexpr size_t W1_SZ = static_cast<size_t>(H1_DIM) * IN_DIM;  // 10,240
static constexpr size_t B1_SZ = static_cast<size_t>(H1_DIM);           // 256
static constexpr size_t W2_SZ = static_cast<size_t>(H2_DIM) * H1_DIM;  // 32,768
static constexpr size_t B2_SZ = static_cast<size_t>(H2_DIM);           // 128
static constexpr size_t W3_SZ = static_cast<size_t>(H3_DIM) * H2_DIM;  // 8,192
static constexpr size_t B3_SZ = static_cast<size_t>(H3_DIM);           // 64
static constexpr size_t W4_SZ = static_cast<size_t>(H3_DIM);           // 64
static constexpr size_t B4_SZ = 1;                                     // 1

static constexpr int EMPTY_CARD = 52;
static constexpr int EMPTY_RANK = 13;
static constexpr int RANK_ACE = 0;
static constexpr int RANK_JACK = 10;
static constexpr int DIAMOND_10_ID = 35;
static constexpr int CLUB_2_ID = 40;

// CMA-ES-tuned DEFAULT_BASE_EVAL_WEIGHTS from src/ai/evaluator.ts
static constexpr float W_JACK_HOLD = 3.1268f;
static constexpr float W_OPP_JACK = 2.7030f;
static constexpr float W_OPP_PISTI = 0.5074f;
static constexpr float W_OWN_PISTI = 0.2452f;
static constexpr float W_OPP_SINGLE = 0.4407f;
static constexpr float W_OPP_MULTI = 1.1290f;
static constexpr float W_OWN_MULTI = 0.3769f;
static constexpr float W_CARD_STEP = 0.1680f;
static constexpr float W_PILE_BONUS = 0.3331f;
static constexpr float W_LAST_CAP = 0.2920f;
static constexpr float W_DEAD_CARD = 0.3144f;

// ============================================================================
// 1. Minimal Khronos OpenCL 1.2 C API Declarations (No CL/cl.h needed!)
// ============================================================================

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint cl_bool;
typedef cl_uint cl_device_info;
typedef cl_uint cl_program_build_info;
typedef intptr_t cl_context_properties;

typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_context* cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem* cl_mem;
typedef struct _cl_program* cl_program;
typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_event* cl_event;

static constexpr cl_int CL_SUCCESS = 0;
static constexpr cl_bool CL_TRUE = 1;
static constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
static constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
static constexpr cl_device_info CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
static constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
static constexpr cl_device_info CL_DEVICE_NAME = 0x102B;
static constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ULL << 0);
static constexpr cl_mem_flags CL_MEM_WRITE_ONLY = (1ULL << 1);
static constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ULL << 2);
static constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1ULL << 5);
static constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;

struct OpenCLApi {
  void* lib = nullptr;

  cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
  cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
  cl_int (*clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;
  cl_context (*clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                void (*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
  cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
  cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
  cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
  cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*,
                           void (*)(cl_program, void*), void*) = nullptr;
  cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
  cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
  cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
  cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                   const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
  cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*,
                                cl_uint, const cl_event*, cl_event*) = nullptr;
  cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*,
                                 cl_uint, const cl_event*, cl_event*) = nullptr;
  cl_int (*clFinish)(cl_command_queue) = nullptr;
  cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
  cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
  cl_int (*clReleaseProgram)(cl_program) = nullptr;
  cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
  cl_int (*clReleaseContext)(cl_context) = nullptr;

  std::string loaded_lib_name;

  bool load_from(const char* name) {
    unload();
    lib = dlopen(name, RTLD_LAZY);
    if (!lib) return false;

#define LOAD_SYM(fn) \
  fn = reinterpret_cast<decltype(fn)>(dlsym(lib, #fn)); \
  if (!fn) { unload(); return false; }

    LOAD_SYM(clGetPlatformIDs);
    LOAD_SYM(clGetDeviceIDs);
    LOAD_SYM(clGetDeviceInfo);
    LOAD_SYM(clCreateContext);
    LOAD_SYM(clCreateCommandQueue);
    LOAD_SYM(clCreateBuffer);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueNDRangeKernel);
    LOAD_SYM(clEnqueueReadBuffer);
    LOAD_SYM(clEnqueueWriteBuffer);
    LOAD_SYM(clFinish);
    LOAD_SYM(clReleaseMemObject);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clReleaseCommandQueue);
    LOAD_SYM(clReleaseContext);
#undef LOAD_SYM
    loaded_lib_name = name;
    return true;
  }

  void unload() {
    if (lib) {
      dlclose(lib);
      lib = nullptr;
    }
    loaded_lib_name.clear();
  }

  ~OpenCLApi() {
    unload();
  }
};

// ============================================================================
// 2. Embedded OpenCL C 1.2 Kernels (Self-Play + GEMM Train + Adam + Arena)
// ============================================================================

static const char* kOpenCLKernelPart1 = R"CL(
#define IN_DIM 40
#define H1_DIM 256
#define H2_DIM 128
#define H3_DIM 64
#define MAX_Q 28.0f
#define STEPS_PER_HAND 36

#define EMPTY_CARD 52
#define EMPTY_RANK 13
#define RANK_ACE 0
#define RANK_JACK 10
#define DIAMOND_10_ID 35
#define CLUB_2_ID 40

#define W_JACK_HOLD 3.1268f
#define W_OPP_JACK 2.7030f
#define W_OPP_PISTI 0.5074f
#define W_OWN_PISTI 0.2452f
#define W_OPP_SINGLE 0.4407f
#define W_OPP_MULTI 1.1290f
#define W_OWN_MULTI 0.3769f
#define W_CARD_STEP 0.1680f
#define W_PILE_BONUS 0.3331f
#define W_LAST_CAP 0.2920f
#define W_DEAD_CARD 0.3144f

inline uint rng_next(__private uint* s) {
  uint a = (*s) + 0x6D2B79F5u;
  *s = a;
  uint t = (a ^ (a >> 15)) * (1u | a);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return t ^ (t >> 14);
}

inline float rng_f(__private uint* s) {
  return (float)(rng_next(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float silu_fn(float x) {
  if (x >= 0.0f) {
    return x / (1.0f + exp(-x));
  }
  float ex = exp(x);
  return (x * ex) / (1.0f + ex);
}

inline float silu_deriv(float x) {
  float sig;
  if (x >= 0.0f) {
    sig = 1.0f / (1.0f + exp(-x));
  } else {
    float ex = exp(x);
    sig = ex / (1.0f + ex);
  }
  return sig * (1.0f + x * (1.0f - sig));
}

inline int card_rank(int c) {
  return (c >= 0 && c < 52) ? (c % 13) : EMPTY_RANK;
}

inline float card_pts(int c) {
  if (c < 0 || c >= 52) return 0.0f;
  if (c == DIAMOND_10_ID) return 3.0f;
  if (c == CLUB_2_ID) return 2.0f;
  int r = c % 13;
  return (r == RANK_ACE || r == RANK_JACK) ? 1.0f : 0.0f;
}

inline float normal_cdf(float z) {
  return 0.5f * (1.0f + erf(z * 0.7071067811865475f));
}

inline float compute_match_win_prob(
    float my_score, float opp_score, int target_score,
    int rem_deck, int rem_plays, int is_exact_end) {
  const float HAND_AVG_PTS = 15.5f;
  const float HAND_DIFF_SD = 16.5f;
  float lead = my_score - opp_score;

  if (is_exact_end) {
    if (target_score == 0) return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    float tf = (float)target_score;
    if (my_score >= tf || opp_score >= tf) {
      return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    }
    float min_d = fmin(tf - my_score, tf - opp_score);
    float fh = fmax(0.65f, min_d / HAND_AVG_PTS + 0.35f);
    return normal_cdf(lead / (HAND_DIFF_SD * sqrt(fh)));
  }

  float rem_frac = clamp((float)(rem_deck + rem_plays) / 48.0f, 0.02f, 1.0f);
  float sigma_h = fmax(1.8f, HAND_DIFF_SD * sqrt(rem_frac));
  if (target_score == 0) return normal_cdf(lead / sigma_h);

  float tf = (float)target_score;
  float er = rem_frac * 14.5f;
  float dist = fmin(tf - (my_score + er), tf - (opp_score + er));
  float p_fin = normal_cdf(-dist / fmax(2.2f, sigma_h * 0.7f));
  float eq_fin = normal_cdf(lead / sigma_h);
  float eh = fmax(0.65f, fmax(0.0f, dist) / HAND_AVG_PTS + 0.35f);
  float sigma_c = sqrt(sigma_h * sigma_h + eh * HAND_DIFF_SD * HAND_DIFF_SD);
  float eq_cont = normal_cdf(lead / sigma_c);
  return p_fin * eq_fin + (1.0f - p_fin) * eq_cont;
}

inline float prob_at_least_one(float pool, float targets, int draws) {
  if (targets <= 0.0f || draws <= 0 || pool <= 0.0f) return 0.0f;
  if ((float)draws >= pool || targets > pool - (float)draws) return 1.0f;
  float pz = 1.0f;
  for (int i = 0; i < draws; i++) {
    pz *= fmax(0.0f, pool - targets - (float)i) / fmax(1.0f, pool - (float)i);
  }
  return clamp(1.0f - pz, 0.0f, 1.0f);
}

inline float prob_at_least_one_weighted(
    const __private int* unseen, const __private float* bw, int rank, int draws) {
  if (rank < 0 || rank >= 13 || draws <= 0 || unseen[rank] <= 0) return 0.0f;
  int nt = 0;
  float wt = 0.0f;
  for (int r = 0; r < 13; r++) {
    nt += unseen[r];
    wt += (float)unseen[r] * bw[r];
  }
  if (nt <= 0) return 0.0f;
  if (draws >= nt || unseen[rank] > nt - draws) return 1.0f;
  float wbar = fmax(1e-6f, wt / (float)nt);
  float teff = fmin((float)nt, (float)unseen[rank] * (bw[rank] / wbar));
  return prob_at_least_one((float)nt, teff, draws);
}

inline float forward_dmc_net(
    const __private float* x,
    const __global float* W1, const __global float* b1,
    const __global float* W2, const __global float* b2,
    const __global float* W3, const __global float* b3,
    const __global float* W4, const __global float* b4) {
  float h1[H1_DIM];
  float h2[H2_DIM];

  for (int i = 0; i < H1_DIM; i++) {
    float s = b1[i];
    int off = i * IN_DIM;
    for (int j = 0; j < IN_DIM; j++) s += W1[off + j] * x[j];
    h1[i] = silu_fn(s);
  }
  for (int i = 0; i < H2_DIM; i++) {
    float s = b2[i];
    int off = i * H1_DIM;
    for (int j = 0; j < H1_DIM; j++) s += W2[off + j] * h1[j];
    h2[i] = silu_fn(s);
  }
  float z = b4[0];
  for (int i = 0; i < H3_DIM; i++) {
    float s = b3[i];
    int off = i * H2_DIM;
    for (int j = 0; j < H2_DIM; j++) s += W3[off + j] * h2[j];
    z += W4[i] * silu_fn(s);
  }
  return clamp(z, -MAX_Q, MAX_Q);
}

inline void build_action_features(
    int rem_deck, const __private int* hand, int my_hsize, int opp_hsize, int slot,
    float my_kpts, float opp_kpts, float my_mscore, float opp_mscore, int target_score,
    int my_cnt, int opp_cnt, int last_cap_rel,
    int pile_len, int pile_top, float pile_vpts, int pile_init,
    const __private int* unseen, const __private float* bw,
    int d10_unseen, int c2_unseen, __private float* x) {
  int c = hand[slot];
  int cr = card_rank(c);
  float cp = card_pts(c);
  float vis_pile_pts = pile_vpts + (pile_init ? 0.75f : 0.0f);

  int hp = (pile_len > 0) ? 1 : 0;
  int im = (hp && cr == pile_top) ? 1 : 0;
  int ij = (cr == RANK_JACK) ? 1 : 0;
  int ic = (hp && (im || ij)) ? 1 : 0;
  int is1 = (pile_len == 1) ? 1 : 0;
  int ijp = (is1 && im && ij) ? 1 : 0;
  int inp = (is1 && im && !ij) ? 1 : 0;
  float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);
  float imm_pts = ic ? (vis_pile_pts + cp + pb) : 0.0f;
  int imm_cnt = ic ? (pile_len + 1) : 0;

  int eff_draws = (opp_hsize > 0) ? opp_hsize : 4;
  float post_mp = 0.0f, post_jp = 0.0f, pisti_risk = 0.0f;
  if (!ic) {
    if (opp_hsize > 0) {
      post_mp = prob_at_least_one_weighted(unseen, bw, cr, eff_draws);
      post_jp = prob_at_least_one_weighted(unseen, bw, RANK_JACK, eff_draws);
    } else {
      int up = 0;
      for (int r = 0; r < 13; r++) up += unseen[r];
      float pool = fmax(4.0f, (float)up);
      post_mp = prob_at_least_one(pool, (float)unseen[cr], 4);
      post_jp = prob_at_least_one(pool, (float)unseen[RANK_JACK], 4);
    }
    if (pile_len == 0) pisti_risk = post_mp;
  }

  int total_j = 0, same_r = 0, rem_pair = 0;
  int rem_rc[13];
  for (int r = 0; r < 13; r++) rem_rc[r] = 0;
  for (int i = 0; i < 4; i++) {
    int ci = hand[i];
    if (ci >= EMPTY_CARD) continue;
    int ri = card_rank(ci);
    if (ri == RANK_JACK) total_j++;
    if (ri == cr) same_r++;
    if (i != slot && ri != RANK_JACK) {
      rem_rc[ri]++;
      if (rem_rc[ri] >= 2) rem_pair = 1;
    }
  }
  int rem_j = total_j - ij;

  float cur_wp = compute_match_win_prob(
      my_mscore + my_kpts, opp_mscore + opp_kpts, target_score,
      rem_deck, my_hsize + opp_hsize, 0);

  x[0] = clamp((float)rem_deck / 40.0f, 0.0f, 1.0f);
  x[1] = (float)my_hsize / 4.0f;
  x[2] = (float)opp_hsize / 4.0f;
  x[3] = clamp((my_kpts - opp_kpts) / 25.0f, -1.0f, 1.0f);
  x[4] = clamp((my_mscore - opp_mscore) / 60.0f, -1.0f, 1.0f);
  x[5] = clamp((float)(my_cnt - opp_cnt) / 26.0f, -1.0f, 1.0f);
  x[6] = clamp((float)(27 - my_cnt) / 27.0f, 0.0f, 1.0f);
  x[7] = clamp((float)(27 - opp_cnt) / 27.0f, 0.0f, 1.0f);
  x[8] = (my_cnt >= 27) ? 1.0f : 0.0f;
  x[9] = (opp_cnt >= 27) ? 1.0f : 0.0f;
  x[10] = (last_cap_rel == 0) ? 1.0f : ((last_cap_rel == 1) ? -1.0f : 0.0f);
  x[11] = clamp(cur_wp * 2.0f - 1.0f, -1.0f, 1.0f);
  x[12] = (pile_len == 0) ? 1.0f : 0.0f;
  x[13] = (pile_len == 1) ? 1.0f : 0.0f;
  x[14] = fmin(1.0f, (float)pile_len / 10.0f);
  x[15] = fmin(1.0f, vis_pile_pts / 8.0f);
  x[16] = pile_init ? 1.0f : 0.0f;
  x[17] = clamp((float)unseen[RANK_JACK] / 4.0f, 0.0f, 1.0f);
  x[18] = clamp((float)unseen[RANK_ACE] / 4.0f, 0.0f, 1.0f);
  x[19] = d10_unseen ? 1.0f : 0.0f;
  x[20] = c2_unseen ? 1.0f : 0.0f;
  x[21] = 0.0f;
  x[22] = inp ? 1.0f : 0.0f;
  x[23] = ijp ? 1.0f : 0.0f;
  x[24] = (ic && !inp && !ijp && !ij) ? 1.0f : 0.0f;
  x[25] = (ic && !ijp && ij) ? 1.0f : 0.0f;
  x[26] = (!ic && pile_len == 0) ? 1.0f : 0.0f;
  x[27] = (!ic && pile_len > 0) ? 1.0f : 0.0f;
  x[28] = fmin(1.0f, imm_pts / 15.0f);
  x[29] = fmin(1.0f, (float)imm_cnt / 10.0f);
  x[30] = ij ? 1.0f : 0.0f;
  x[31] = cp / 3.0f;
  x[32] = clamp((float)unseen[cr] / 3.0f, 0.0f, 1.0f);
  x[33] = (unseen[cr] == 0) ? 1.0f : 0.0f;
  x[34] = clamp(pisti_risk, 0.0f, 1.0f);
  x[35] = clamp(post_mp, 0.0f, 1.0f);
  x[36] = clamp(post_jp, 0.0f, 1.0f);
  x[37] = fmin(1.0f, (float)rem_j / 2.0f);
  x[38] = (float)rem_pair;
  x[39] = (same_r >= 2 && !ij) ? 1.0f : 0.0f;
}

inline float eval_leaf_2ply(
    float my_pts, float opp_pts, int my_cnt, int opp_cnt,
    int pile_len, float pile_vpts, int pile_init, int top_rank, int last_cap,
    int next_is_opp, const __private int* my_rem_hand, int my_rem_cnt, int opp_rem_cnt,
    int rem_deck, int target_score, float my_mbase, float opp_mbase, int use_equity,
    const __private int* unseen, int unseen_pool, const __private float* bw) {
  if (rem_deck == 0 && my_rem_cnt == 0 && opp_rem_cnt == 0) {
    float rpts = pile_vpts + (pile_init ? 0.75f : 0.0f);
    float mp = my_pts + ((pile_len > 0 && last_cap == 0) ? rpts : 0.0f);
    float op = opp_pts + ((pile_len > 0 && last_cap == 1) ? rpts : 0.0f);
    int mc = my_cnt + ((pile_len > 0 && last_cap == 0) ? pile_len : 0);
    int oc = opp_cnt + ((pile_len > 0 && last_cap == 1) ? pile_len : 0);
    if (mc > oc) mp += 3.0f;
    else if (oc > mc) op += 3.0f;
    float rd = mp - op;
    if (!use_equity) return rd;
    float eq = compute_match_win_prob(my_mbase + mp, opp_mbase + op, target_score, 0, 0, 1);
    return (eq - 0.5f) * 64.0f + 0.35f * rd;
  }

  float base_diff = my_pts - opp_pts;
  float score = base_diff;
  if (my_cnt >= 27) score += 3.0f;
  else if (opp_cnt >= 27) score -= 3.0f;
  else score += clamp((float)(my_cnt - opp_cnt) * W_CARD_STEP, -2.6f, 2.6f);

  if (pile_len > 0 && top_rank < 13) {
    float ppts = pile_vpts + (pile_init ? 0.75f : 0.0f);
    float pbon = (float)pile_len * W_PILE_BONUS;
    int nh = next_is_opp ? opp_rem_cnt : my_rem_cnt;
    int ed = (nh > 0) ? nh : 4;
    float pool = fmax((float)ed, (float)unseen_pool);
    float mp, jp;
    if (next_is_opp && nh > 0) {
      mp = prob_at_least_one_weighted(unseen, bw, top_rank, ed);
      jp = prob_at_least_one_weighted(unseen, bw, RANK_JACK, ed);
    } else {
      mp = prob_at_least_one(pool, (float)unseen[top_rank], ed);
      jp = prob_at_least_one(pool, (float)unseen[RANK_JACK], ed);
    }
    if (pile_len == 1) {
      float pv = (top_rank == RANK_JACK) ? 20.0f : 10.0f;
      float ep = mp * pv;
      float et = fmin(1.0f, mp + jp) * (ppts + 0.36f);
      if (next_is_opp) score -= ep * W_OPP_PISTI + et * W_OPP_SINGLE;
      else score += ep * W_OWN_PISTI + et * W_OWN_MULTI;
    } else {
      float tp = fmin(1.0f, mp + jp * 0.85f);
      if (next_is_opp) score -= tp * (ppts + pbon) * W_OPP_MULTI;
      else score += tp * (ppts + pbon) * W_OWN_MULTI;
    }
  }

  for (int i = 0; i < 4; i++) {
    int c = my_rem_hand[i];
    if (c >= EMPTY_CARD) continue;
    int r = card_rank(c);
    if (r == RANK_JACK) score += W_JACK_HOLD;
    else if (unseen[r] == 0) score += W_DEAD_CARD;
  }

  float opp_ej = ((float)unseen[RANK_JACK] / fmax(1.0f, (float)unseen_pool)) * (float)opp_rem_cnt;
  score -= opp_ej * W_OPP_JACK;
  if (last_cap == 0) score += W_LAST_CAP;
  else if (last_cap == 1) score -= W_LAST_CAP;

  if (!use_equity) return score;
  float eh = score - base_diff;
  float eq = compute_match_win_prob(
      my_mbase + my_pts + 0.5f * eh, opp_mbase + opp_pts - 0.5f * eh,
      target_score, rem_deck, my_rem_cnt + opp_rem_cnt, 0);
  return (eq - 0.5f) * 64.0f + 0.35f * score;
}

inline int choose_2ply_bayesian_move(
    const __private int* hand, int my_hsize, int opp_hsize,
    int pile_len, int pile_top, float pile_vpts, int pile_init,
    float my_kpts, float opp_kpts, int my_cnt, int opp_cnt, int last_cap_rel,
    int rem_deck, int target_score, float my_mbase, float opp_mbase, int use_equity,
    const __private int* unseen, int unseen_pool, const __private float* bw) {
  int best_slot = -1;
  float best_sc = -1e30f;

  for (int slot = 0; slot < 4; slot++) {
    int c = hand[slot];
    if (c >= EMPTY_CARD) continue;
    int cr = card_rank(c);
    float cp = card_pts(c);

    int hp = (pile_len > 0) ? 1 : 0;
    int im = (hp && cr == pile_top) ? 1 : 0;
    int ij = (cr == RANK_JACK) ? 1 : 0;
    int ic = (hp && (im || ij)) ? 1 : 0;
    int is1 = (pile_len == 1) ? 1 : 0;
    float pb = (is1 && im) ? (ij ? 20.0f : 10.0f) : 0.0f;

    float gain_pts = ic ? (pile_vpts + (pile_init ? 0.75f : 0.0f) + cp + pb) : 0.0f;
    float p1_mp = my_kpts + gain_pts;
    int p1_mc = my_cnt + (ic ? (pile_len + 1) : 0);
    int p1_len = ic ? 0 : (pile_len + 1);
    float p1_vp = ic ? 0.0f : (pile_vpts + cp);
    int p1_in = ic ? 0 : pile_init;
    int p1_top = ic ? EMPTY_RANK : cr;
    int p1_lc = ic ? 0 : last_cap_rel;

    int rem_hand[4];
    for (int k = 0; k < 4; k++) rem_hand[k] = (k == slot) ? EMPTY_CARD : hand[k];

    float p_m = 0.0f, p_j = 0.0f, p_miss = 1.0f;
    if (opp_hsize > 0 && p1_len > 0 && p1_top < 13) {
      p_m = prob_at_least_one_weighted(unseen, bw, p1_top, opp_hsize);
      float pj_raw = prob_at_least_one_weighted(unseen, bw, RANK_JACK, opp_hsize);
      p_j = (p1_top != RANK_JACK) ? (1.0f - p_m) * pj_raw : 0.0f;
      p_miss = fmax(0.0f, 1.0f - p_m - p_j);
    }

    int opp_rem = (opp_hsize > 0) ? (opp_hsize - 1) : 0;
    int next_is_opp = (opp_hsize == 0) ? 1 : 0;
    float p1_exp = p1_vp + (p1_in ? 0.75f : 0.0f);
    float exp_val = 0.0f;

    if (p_m > 1e-4f) {
      float m_cp = (p1_top == RANK_ACE || p1_top == RANK_JACK) ? 1.0f : 0.0f;
      float m_pb = (p1_len == 1) ? ((p1_top == RANK_JACK) ? 20.0f : 10.0f) : 0.0f;
      exp_val += p_m * eval_leaf_2ply(
          p1_mp, opp_kpts + p1_exp + m_cp + m_pb, p1_mc, opp_cnt + p1_len + 1,
          0, 0.0f, 0, EMPTY_RANK, 1, next_is_opp, rem_hand, my_hsize - 1, opp_rem,
          rem_deck, target_score, my_mbase, opp_mbase, use_equity, unseen, unseen_pool, bw);
    }
    if (p_j > 1e-4f) {
      exp_val += p_j * eval_leaf_2ply(
          p1_mp, opp_kpts + p1_exp + 1.0f, p1_mc, opp_cnt + p1_len + 1,
          0, 0.0f, 0, EMPTY_RANK, 1, next_is_opp, rem_hand, my_hsize - 1, opp_rem,
          rem_deck, target_score, my_mbase, opp_mbase, use_equity, unseen, unseen_pool, bw);
    }
    if (p_miss > 1e-4f) {
      int b2_len = (opp_hsize > 0) ? (p1_len + 1) : p1_len;
      int b2_top = (opp_hsize > 0) ? ((p1_top == 5) ? 7 : 5) : p1_top;
      exp_val += p_miss * eval_leaf_2ply(
          p1_mp, opp_kpts, p1_mc, opp_cnt,
          b2_len, p1_vp, p1_in, b2_top, p1_lc, next_is_opp, rem_hand, my_hsize - 1, opp_rem,
          rem_deck, target_score, my_mbase, opp_mbase, use_equity, unseen, unseen_pool, bw);
    }

    if (best_slot < 0 || exp_val > best_sc) {
      best_sc = exp_val;
      best_slot = slot;
    }
  }
  return best_slot;
}

inline void update_bayesian_belief(
    __private float* bw_opp, int lb, int tb, float vb, int ic, int ij, int ijp) {
  if (lb <= 0 || tb >= 13) return;
  if (!ic) {
    if (lb == 1) {
      if (tb == RANK_JACK) {
        bw_opp[RANK_JACK] = clamp(bw_opp[RANK_JACK] * 0.02f, 0.015f, 1.0f);
      } else {
        bw_opp[tb] = clamp(bw_opp[tb] * 0.03f, 0.015f, 1.0f);
        float jm = (vb >= 3.0f) ? 0.18f : ((vb >= 2.0f) ? 0.28f : ((vb >= 1.0f) ? 0.65f : 0.88f));
        bw_opp[RANK_JACK] = clamp(bw_opp[RANK_JACK] * jm, 0.015f, 1.0f);
      }
    } else {
      bw_opp[tb] = clamp(bw_opp[tb] * ((lb >= 4 || vb >= 2.0f) ? 0.04f : 0.09f), 0.015f, 1.0f);
      if (tb != RANK_JACK) {
        float jm = (vb >= 3.0f || lb >= 6) ? 0.10f
                 : ((vb >= 2.0f || lb >= 4) ? 0.22f
                 : ((vb >= 1.0f || lb >= 3) ? 0.48f : 0.82f));
        bw_opp[RANK_JACK] = clamp(bw_opp[RANK_JACK] * jm, 0.015f, 1.0f);
      }
    }
  } else if (ij && !ijp && tb != RANK_JACK) {
    bw_opp[tb] = clamp(bw_opp[tb] * 0.08f, 0.015f, 1.0f);
  }
}
)CL";

static const char* kOpenCLKernelPart2 = R"CL(
// ----------------------------------------------------------------------------
// Kernel 1: Parallel GPU Self-Play + TD(lambda) Return Generation
// Writes 36 transitions/hand directly into GPU VRAM replay ring buffer!
// ----------------------------------------------------------------------------
__kernel void selfplay_dmc_kernel(
    const __global float* W1, const __global float* b1,
    const __global float* W2, const __global float* b2,
    const __global float* W3, const __global float* b3,
    const __global float* W4, const __global float* b4,
    int num_hands,
    uint seed_base,
    float epsilon,
    float td_lambda,
    int use_bootstrap,
    ulong write_offset_samples,
    ulong replay_capacity_samples,
    __global float* out_X,
    __global float* out_y) {
  int h = get_global_id(0);
  if (h >= num_hands) return;

  uint rng = seed_base + (uint)h * 137u + 19u;
  int deck[52];
  for (int i = 0; i < 52; i++) deck[i] = i;
  for (int i = 51; i > 0; i--) {
    int j = (int)(rng_next(&rng) % (uint)(i + 1));
    int tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
  }

  int init_hr[3];
  float init_hpts = 0.0f;
  for (int i = 0; i < 3; i++) {
    init_hr[i] = card_rank(deck[i]);
    init_hpts += card_pts(deck[i]);
  }
  int init_tr = card_rank(deck[3]);
  float init_tp = card_pts(deck[3]);

  int pile_len = 4, pile_top = init_tr;
  float pile_apts = init_hpts + init_tp, pile_vpts = init_tp;
  int init_cap = 0, init_capturer = -1, last_cap = -1;
  float hand_pts[2] = {0.0f, 0.0f};
  int hand_cnt[2] = {0, 0};

  int seen[2][13];
  uchar seen_card[2][52];
  for (int p = 0; p < 2; p++) {
    for (int r = 0; r < 13; r++) seen[p][r] = 0;
    for (int c = 0; c < 52; c++) seen_card[p][c] = 0;
  }
  seen[0][init_tr] = 1; seen[1][init_tr] = 1;
  seen_card[0][deck[3]] = 1; seen_card[1][deck[3]] = 1;

  // Compact per-hand metadata (only 324 bytes/thread!)
  uchar ep_p[STEPS_PER_HAND];
  float ep_d[STEPS_PER_HAND];
  float ep_v[STEPS_PER_HAND];
  int ep_len = 0;

  ulong hand_base_sample = write_offset_samples + (ulong)h * (ulong)STEPS_PER_HAND;

  int actor = h & 1;
  int dc = 4;
  for (int deal = 0; deal < 6; deal++) {
    int hands[2][4];
    float bw[2][13];
    for (int p = 0; p < 2; p++) {
      for (int k = 0; k < 4; k++) {
        int c = deck[dc++];
        hands[p][k] = c;
        seen[p][card_rank(c)]++;
        seen_card[p][c] = 1;
      }
      for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
    }
    int rem_deck = 52 - dc;

    for (int ply = 0; ply < 8; ply++) {
      int opp = 1 - actor;
      int ah = 4 - (ply / 2);
      int oh = 4 - ((ply + 1) / 2);

      int un[13];
      int up = 0;
      for (int r = 0; r < 13; r++) {
        int u = 4 - seen[actor][r];
        un[r] = (u > 0) ? u : 0;
        up += un[r];
      }
      float okpts = (init_cap && init_capturer == opp)
          ? (hand_pts[opp] - init_hpts + 0.75f) : hand_pts[opp];
      int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);
      int d10u = seen_card[actor][DIAMOND_10_ID] ? 0 : 1;
      int c2u = seen_card[actor][CLUB_2_ID] ? 0 : 1;

      int valid_slots[4];
      int nv = 0;
      int best_slot = -1;
      float best_val = -1e30f;
      float feat[IN_DIM];

      if (use_bootstrap) {
        for (int s = 0; s < 4; s++) {
          if (hands[actor][s] < EMPTY_CARD) valid_slots[nv++] = s;
        }
        best_slot = (nv == 1) ? valid_slots[0]
            : choose_2ply_bayesian_move(
                  hands[actor], ah, oh, pile_len, pile_top, pile_vpts, !init_cap,
                  hand_pts[actor], okpts, hand_cnt[actor], hand_cnt[opp], lcr,
                  rem_deck, 0, 0.0f, 0.0f, 0, un, up, bw[actor]);
        best_val = 0.0f;
      } else {
        for (int s = 0; s < 4; s++) {
          if (hands[actor][s] >= EMPTY_CARD) continue;
          valid_slots[nv++] = s;
          build_action_features(
              rem_deck, hands[actor], ah, oh, s,
              hand_pts[actor], okpts, 0.0f, 0.0f, 0,
              hand_cnt[actor], hand_cnt[opp], lcr,
              pile_len, pile_top, pile_vpts, !init_cap,
              un, bw[actor], d10u, c2u, feat);
          float qv = forward_dmc_net(feat, W1, b1, W2, b2, W3, b3, W4, b4);
          if (best_slot < 0 || qv > best_val) {
            best_val = qv;
            best_slot = s;
          }
        }
      }

      int chosen = best_slot;
      if (nv > 1 && epsilon > 0.0f && rng_f(&rng) < epsilon) {
        chosen = valid_slots[rng_next(&rng) % (uint)nv];
      }

      if (nv >= 2 && ep_len < STEPS_PER_HAND) {
        build_action_features(
            rem_deck, hands[actor], ah, oh, chosen,
            hand_pts[actor], okpts, 0.0f, 0.0f, 0,
            hand_cnt[actor], hand_cnt[opp], lcr,
            pile_len, pile_top, pile_vpts, !init_cap,
            un, bw[actor], d10u, c2u, feat);

        ulong dst_sample = (hand_base_sample + (ulong)ep_len) % replay_capacity_samples;
        ulong dst_x_off = dst_sample * (ulong)IN_DIM;
        for (int j = 0; j < IN_DIM; j++) out_X[dst_x_off + (ulong)j] = feat[j];

        ep_p[ep_len] = (uchar)actor;
        ep_d[ep_len] = hand_pts[actor] - okpts;
        ep_v[ep_len] = best_val;
        ep_len++;
      }

      int pc = hands[actor][chosen];
      int pr = card_rank(pc);
      float pp = card_pts(pc);
      hands[actor][chosen] = EMPTY_CARD;
      seen[opp][pr]++;
      seen_card[opp][pc] = 1;

      int tb = pile_top, lb = pile_len;
      float vb = pile_vpts;
      int hp = (lb > 0) ? 1 : 0;
      int im = (hp && pr == tb) ? 1 : 0;
      int ij = (pr == RANK_JACK) ? 1 : 0;
      int ic = (hp && (im || ij)) ? 1 : 0;
      int is1 = (lb == 1) ? 1 : 0;
      int ijp = (is1 && im && ij) ? 1 : 0;
      int inp = (is1 && im && !ij) ? 1 : 0;
      float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);

      update_bayesian_belief(bw[opp], lb, tb, vb, ic, ij, ijp);

      if (ic) {
        if (!init_cap) {
          for (int k = 0; k < 3; k++) {
            seen[actor][init_hr[k]]++;
            seen_card[actor][deck[k]] = 1;
          }
          init_cap = 1;
          init_capturer = actor;
        }
        hand_pts[actor] += pile_apts + pp + pb;
        hand_cnt[actor] += lb + 1;
        last_cap = actor;
        pile_len = 0; pile_apts = 0.0f; pile_vpts = 0.0f; pile_top = EMPTY_RANK;
      } else {
        pile_len = lb + 1; pile_apts += pp; pile_vpts += pp; pile_top = pr;
      }
      actor = opp;
    }
  }

  if (pile_len > 0 && last_cap >= 0) {
    hand_pts[last_cap] += pile_apts;
    hand_cnt[last_cap] += pile_len;
  }
  if (hand_cnt[0] > hand_cnt[1]) hand_pts[0] += 3.0f;
  else if (hand_cnt[1] > hand_cnt[0]) hand_pts[1] += 3.0f;

  float final_diff0 = hand_pts[0] - hand_pts[1];
  float lam = use_bootstrap ? 1.0f : clamp(td_lambda, 0.0f, 1.0f);

  // Backward TD(lambda) per player (exact MC when lam == 1.0)
  float next_d[2];
  next_d[0] = final_diff0;
  next_d[1] = -final_diff0;
  float next_g[2] = {0.0f, 0.0f};
  float next_v[2] = {0.0f, 0.0f};
  int has_next[2] = {0, 0};

  for (int i = ep_len - 1; i >= 0; i--) {
    int p = (int)ep_p[i];
    float g;
    if (!has_next[p]) {
      g = next_d[p] - ep_d[i];
    } else {
      g = (next_d[p] - ep_d[i]) + (1.0f - lam) * next_v[p] + lam * next_g[p];
    }
    next_d[p] = ep_d[i];
    next_g[p] = g;
    next_v[p] = ep_v[i];
    has_next[p] = 1;

    ulong dst_sample = (hand_base_sample + (ulong)i) % replay_capacity_samples;
    out_y[dst_sample] = clamp(g, -26.0f, 26.0f);
  }
}

// ----------------------------------------------------------------------------
// Kernel 2: Gather shuffled mini-batch into contiguous [B, 40] and [B]
// ----------------------------------------------------------------------------
__kernel void gather_batch_kernel(
    const __global float* replay_X,
    const __global float* replay_y,
    const __global uint* perm,
    ulong perm_offset,
    int B,
    __global float* batch_X,
    __global float* batch_y) {
  int row = get_global_id(0);
  if (row >= B) return;
  uint idx = perm[perm_offset + (ulong)row];
  ulong src = (ulong)idx * (ulong)IN_DIM;
  ulong dst = (ulong)row * (ulong)IN_DIM;
  for (int j = 0; j < IN_DIM; j++) {
    batch_X[dst + (ulong)j] = replay_X[src + (ulong)j];
  }
  batch_y[row] = replay_y[idx];
}

// ----------------------------------------------------------------------------
// Kernel 3: Tiled 16x16 Linear + Bias + SiLU Forward: Z = A * W^T + b, H = silu(Z)
// A: [B, K], W: [N, K], b: [N] -> Z_out: [B, N], H_out: [B, N]
// ----------------------------------------------------------------------------
__kernel void linear_silu_fwd(
    const __global float* A,
    const __global float* W,
    const __global float* b,
    __global float* Z_out,
    __global float* H_out,
    int B, int K, int N) {
  __local float As[16][17];
  __local float Ws[16][17];

  int lx = get_local_id(0);
  int ly = get_local_id(1);
  int tile_n = get_group_id(0) * 16;
  int tile_b = get_group_id(1) * 16;
  int col = tile_n + lx;
  int row = tile_b + ly;

  float acc = 0.0f;
  for (int t = 0; t < K; t += 16) {
    As[ly][lx] = (tile_b + ly < B && t + lx < K) ? A[(tile_b + ly) * K + (t + lx)] : 0.0f;
    Ws[ly][lx] = (tile_n + ly < N && t + lx < K) ? W[(tile_n + ly) * K + (t + lx)] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < 16; k++) {
      acc += As[ly][k] * Ws[lx][k];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (row < B && col < N) {
    float z = acc + b[col];
    Z_out[row * N + col] = z;
    H_out[row * N + col] = silu_fn(z);
  }
}

// ----------------------------------------------------------------------------
// Kernel 4: Output Head Forward + MSE/Huber Loss Gradient + dZ3 Backward
// ----------------------------------------------------------------------------
__kernel void head_fwd_bwd(
    const __global float* H3,
    const __global float* Z3,
    const __global float* W4,
    const __global float* b4,
    const __global float* Y,
    int B,
    float invB,
    float huber_delta,
    __global float* dOut_buf,
    __global float* dZ3_out) {
  int row = get_global_id(0);
  if (row >= B) return;

  int off = row * H3_DIM;
  float pred = b4[0];
  for (int j = 0; j < H3_DIM; j++) {
    pred += W4[j] * H3[off + j];
  }
  float diff = pred - Y[row];
  float dL = (huber_delta > 0.0f && fabs(diff) > huber_delta)
      ? ((diff > 0.0f) ? huber_delta : -huber_delta)
      : diff;
  float dOut = dL * invB;
  dOut_buf[row] = dOut;

  for (int j = 0; j < H3_DIM; j++) {
    dZ3_out[off + j] = dOut * W4[j] * silu_deriv(Z3[off + j]);
  }
}

// ----------------------------------------------------------------------------
// Kernel 5: Deterministic Workgroup Reduction for gW4[64] and gb4[1]
// Launch: global = (H3_DIM + 1) * 256, local = 256
// ----------------------------------------------------------------------------
__kernel void reduce_head_grad(
    const __global float* H3,
    const __global float* dOut_buf,
    int B,
    __global float* gW4,
    __global float* gb4) {
  __local float lsum[256];
  int gid = get_group_id(0);
  int lid = get_local_id(0);
  float acc = 0.0f;

  if (gid < H3_DIM) {
    for (int r = lid; r < B; r += 256) {
      acc += dOut_buf[r] * H3[r * H3_DIM + gid];
    }
  } else {
    for (int r = lid; r < B; r += 256) {
      acc += dOut_buf[r];
    }
  }

  lsum[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) {
    if (lid < s) lsum[lid] += lsum[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) {
    if (gid < H3_DIM) gW4[gid] = lsum[0];
    else gb4[0] = lsum[0];
  }
}

// ----------------------------------------------------------------------------
// Kernel 6: Tiled 16x16 Weight Gradient gW[N, K] = dZ^T * A
// dZ: [B, N], A: [B, K] -> gW: [N, K]
// ----------------------------------------------------------------------------
__kernel void linear_grad_w(
    const __global float* dZ,
    const __global float* A,
    __global float* gW,
    int B, int N, int K) {
  __local float dZs[16][17];
  __local float As[16][17];

  int lx = get_local_id(0);
  int ly = get_local_id(1);
  int tile_k = get_group_id(0) * 16;
  int tile_n = get_group_id(1) * 16;
  int col = tile_k + lx;
  int row = tile_n + ly;

  float acc = 0.0f;
  for (int t = 0; t < B; t += 16) {
    dZs[ly][lx] = (t + ly < B && tile_n + lx < N) ? dZ[(t + ly) * N + (tile_n + lx)] : 0.0f;
    As[ly][lx]  = (t + ly < B && tile_k + lx < K) ? A[(t + ly) * K + (tile_k + lx)]  : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = 0; b < 16; b++) {
      acc += dZs[b][ly] * As[b][lx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (row < N && col < K) {
    gW[row * K + col] = acc;
  }
}

// ----------------------------------------------------------------------------
// Kernel 7: Deterministic Workgroup Reduction for Bias Gradient gb[N]
// Launch: global = N * 256, local = 256
// ----------------------------------------------------------------------------
__kernel void reduce_bias_grad(
    const __global float* dZ,
    int B, int N,
    __global float* gb) {
  __local float lsum[256];
  int col = get_group_id(0);
  int lid = get_local_id(0);
  float acc = 0.0f;
  for (int r = lid; r < B; r += 256) {
    acc += dZ[r * N + col];
  }
  lsum[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) {
    if (lid < s) lsum[lid] += lsum[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) gb[col] = lsum[0];
}

// ----------------------------------------------------------------------------
// Kernel 8: Tiled 16x16 Input Gradient + SiLU Derivative
// dZ_prev[B, K] = (dZ_next[B, N] * W[N, K]) * silu'(Z_prev[B, K])
// ----------------------------------------------------------------------------
__kernel void linear_silu_bwd_dx(
    const __global float* dZ_next,
    const __global float* W,
    const __global float* Z_prev,
    __global float* dZ_prev,
    int B, int N, int K) {
  __local float dZs[16][17];
  __local float Ws[16][17];

  int lx = get_local_id(0);
  int ly = get_local_id(1);
  int tile_k = get_group_id(0) * 16;
  int tile_b = get_group_id(1) * 16;
  int col = tile_k + lx;
  int row = tile_b + ly;

  float acc = 0.0f;
  for (int t = 0; t < N; t += 16) {
    dZs[ly][lx] = (tile_b + ly < B && t + lx < N) ? dZ_next[(tile_b + ly) * N + (t + lx)] : 0.0f;
    Ws[ly][lx]  = (t + ly < N && tile_k + lx < K) ? W[(t + ly) * K + (tile_k + lx)]       : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n = 0; n < 16; n++) {
      acc += dZs[ly][n] * Ws[n][lx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (row < B && col < K) {
    int idx = row * K + col;
    dZ_prev[idx] = acc * silu_deriv(Z_prev[idx]);
  }
}

// ----------------------------------------------------------------------------
// Kernel 9: Clipped AdamW Parameter Update directly in GPU VRAM
// ----------------------------------------------------------------------------
__kernel void adam_update(
    __global float* param,
    const __global float* grad,
    __global float* m,
    __global float* v,
    int count,
    float lr,
    float wd,
    float b1c,
    float b2c) {
  int i = get_global_id(0);
  if (i >= count) return;
  float g = clamp(grad[i], -5.0f, 5.0f);
  if (wd > 0.0f) g += wd * param[i];
  float mi = 0.9f * m[i] + 0.1f * g;
  float vi = 0.999f * v[i] + 0.001f * g * g;
  m[i] = mi;
  v[i] = vi;
  param[i] -= (lr * (mi / b1c)) / (sqrt(vi / b2c) + 1e-8f);
}

// ----------------------------------------------------------------------------
// Kernel 10: Validation MSE Partial Sum Reduction on GPU
// Launch: global = num_groups * 256, local = 256
// ----------------------------------------------------------------------------
__kernel void eval_mse_head(
    const __global float* H3,
    const __global float* W4,
    const __global float* b4,
    const __global float* Y,
    int B,
    __global float* partial_sq) {
  __local float lsum[256];
  int gid = get_global_id(0);
  int gsz = get_global_size(0);
  int lid = get_local_id(0);
  float acc = 0.0f;

  for (int r = gid; r < B; r += gsz) {
    int off = r * H3_DIM;
    float z = b4[0];
    for (int j = 0; j < H3_DIM; j++) z += W4[j] * H3[off + j];
    float pred = clamp(z, -MAX_Q, MAX_Q);
    float e = pred - Y[r];
    acc += e * e;
  }

  lsum[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) {
    if (lid < s) lsum[lid] += lsum[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) partial_sq[get_group_id(0)] = lsum[0];
}

// ----------------------------------------------------------------------------
// Kernel 11: GPU 101-pt Duplicate Match Arena (DMC + Equity vs 2-Ply Bayesian)
// Launch: global = 2 * num_pairs (seat 0 and seat 1 with identical decks!)
// ----------------------------------------------------------------------------
__kernel void arena_eval_kernel(
    const __global float* W1, const __global float* b1,
    const __global float* W2, const __global float* b2,
    const __global float* W3, const __global float* b3,
    const __global float* W4, const __global float* b4,
    int num_pairs,
    uint seed_base,
    int target_score,
    __global float* out_diff,
    __global int* out_win) {
  int gid = get_global_id(0);
  if (gid >= 2 * num_pairs) return;

  int dmc_seat = gid / num_pairs;
  int pair_idx = gid % num_pairs;
  uint pair_seed = seed_base + (uint)pair_idx * 43u;

  float match_score[2] = {0.0f, 0.0f};
  int hand_starter = (int)(pair_seed & 1u);

  for (int hi = 0; hi < 24; hi++) {
    if (target_score > 0) {
      float tf = (float)target_score;
      if ((match_score[0] >= tf || match_score[1] >= tf) && match_score[0] != match_score[1]) {
        break;
      }
    } else if (hi >= 1) {
      break;
    }

    uint drng = pair_seed * 131u + (uint)hi * 1009u + 17u;
    int deck[52];
    for (int i = 0; i < 52; i++) deck[i] = i;
    for (int i = 51; i > 0; i--) {
      int j = (int)(rng_next(&drng) % (uint)(i + 1));
      int tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
    }

    int init_hr[3];
    float init_hpts = 0.0f;
    for (int i = 0; i < 3; i++) {
      init_hr[i] = card_rank(deck[i]);
      init_hpts += card_pts(deck[i]);
    }
    int init_tr = card_rank(deck[3]);
    float init_tp = card_pts(deck[3]);

    int pile_len = 4, pile_top = init_tr;
    float pile_apts = init_hpts + init_tp, pile_vpts = init_tp;
    int init_cap = 0, init_capturer = -1, last_cap = -1;
    float hand_pts[2] = {0.0f, 0.0f};
    int hand_cnt[2] = {0, 0};

    int seen[2][13];
    uchar seen_card[2][52];
    for (int p = 0; p < 2; p++) {
      for (int r = 0; r < 13; r++) seen[p][r] = 0;
      for (int c = 0; c < 52; c++) seen_card[p][c] = 0;
    }
    seen[0][init_tr] = 1; seen[1][init_tr] = 1;
    seen_card[0][deck[3]] = 1; seen_card[1][deck[3]] = 1;

    int actor = hand_starter;
    int dc = 4;

    for (int deal = 0; deal < 6; deal++) {
      int hands[2][4];
      float bw[2][13];
      for (int p = 0; p < 2; p++) {
        for (int k = 0; k < 4; k++) {
          int c = deck[dc++];
          hands[p][k] = c;
          seen[p][card_rank(c)]++;
          seen_card[p][c] = 1;
        }
        for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
      }
      int rem_deck = 52 - dc;

      for (int ply = 0; ply < 8; ply++) {
        int opp = 1 - actor;
        int ah = 4 - (ply / 2);
        int oh = 4 - ((ply + 1) / 2);

        int un[13];
        int up = 0;
        for (int r = 0; r < 13; r++) {
          int u = 4 - seen[actor][r];
          un[r] = (u > 0) ? u : 0;
          up += un[r];
        }
        float okpts = (init_cap && init_capturer == opp)
            ? (hand_pts[opp] - init_hpts + 0.75f) : hand_pts[opp];
        int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);
        int chosen = -1;

        if (actor == dmc_seat) {
          int d10u = seen_card[actor][DIAMOND_10_ID] ? 0 : 1;
          int c2u = seen_card[actor][CLUB_2_ID] ? 0 : 1;
          float best_sc = -1e30f;
          float feat[IN_DIM];
          float base_hdiff = hand_pts[actor] - okpts;

          for (int s = 0; s < 4; s++) {
            if (hands[actor][s] >= EMPTY_CARD) continue;
            build_action_features(
                rem_deck, hands[actor], ah, oh, s,
                hand_pts[actor], okpts, match_score[actor], match_score[opp], target_score,
                hand_cnt[actor], hand_cnt[opp], lcr,
                pile_len, pile_top, pile_vpts, !init_cap,
                un, bw[actor], d10u, c2u, feat);
            float q_rem = forward_dmc_net(feat, W1, b1, W2, b2, W3, b3, W4, b4);
            float proj_diff = base_hdiff + q_rem;
            float wp = compute_match_win_prob(
                match_score[actor] + hand_pts[actor] + 0.5f * q_rem,
                match_score[opp] + okpts - 0.5f * q_rem,
                target_score, rem_deck, (ah - 1) + oh, 0);
            float sc = (wp - 0.5f) * 64.0f + 0.35f * proj_diff;
            if (chosen < 0 || sc > best_sc) {
              best_sc = sc;
              chosen = s;
            }
          }
        } else {
          chosen = choose_2ply_bayesian_move(
              hands[actor], ah, oh, pile_len, pile_top, pile_vpts, !init_cap,
              hand_pts[actor], okpts, hand_cnt[actor], hand_cnt[opp], lcr,
              rem_deck, target_score, match_score[actor], match_score[opp], 1,
              un, up, bw[actor]);
        }

        int pc = hands[actor][chosen];
        int pr = card_rank(pc);
        float pp = card_pts(pc);
        hands[actor][chosen] = EMPTY_CARD;
        seen[opp][pr]++;
        seen_card[opp][pc] = 1;

        int tb = pile_top, lb = pile_len;
        float vb = pile_vpts;
        int hp = (lb > 0) ? 1 : 0;
        int im = (hp && pr == tb) ? 1 : 0;
        int ij = (pr == RANK_JACK) ? 1 : 0;
        int ic = (hp && (im || ij)) ? 1 : 0;
        int is1 = (lb == 1) ? 1 : 0;
        int ijp = (is1 && im && ij) ? 1 : 0;
        int inp = (is1 && im && !ij) ? 1 : 0;
        float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);

        update_bayesian_belief(bw[opp], lb, tb, vb, ic, ij, ijp);

        if (ic) {
          if (!init_cap) {
            for (int k = 0; k < 3; k++) {
              seen[actor][init_hr[k]]++;
              seen_card[actor][deck[k]] = 1;
            }
            init_cap = 1;
            init_capturer = actor;
          }
          hand_pts[actor] += pile_apts + pp + pb;
          hand_cnt[actor] += lb + 1;
          last_cap = actor;
          pile_len = 0; pile_apts = 0.0f; pile_vpts = 0.0f; pile_top = EMPTY_RANK;
        } else {
          pile_len = lb + 1; pile_apts += pp; pile_vpts += pp; pile_top = pr;
        }
        actor = opp;
      }
    }

    if (pile_len > 0 && last_cap >= 0) {
      hand_pts[last_cap] += pile_apts;
      hand_cnt[last_cap] += pile_len;
    }
    if (hand_cnt[0] > hand_cnt[1]) hand_pts[0] += 3.0f;
    else if (hand_cnt[1] > hand_cnt[0]) hand_pts[1] += 3.0f;

    match_score[0] += hand_pts[0];
    match_score[1] += hand_pts[1];
    hand_starter = 1 - hand_starter;
  }

  float diff = match_score[dmc_seat] - match_score[1 - dmc_seat];
  out_diff[gid] = diff;
  out_win[gid] = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? 0 : 2);
}
)CL";

// ============================================================================
// 3. Host Math & Network Weights Container + JSON Writer
// ============================================================================

inline uint32_t host_rng_next(uint32_t* s) {
  uint32_t a = (*s) + 0x6D2B79F5u;
  *s = a;
  uint32_t t = (a ^ (a >> 15)) * (1u | a);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return t ^ (t >> 14);
}

inline float host_rng_f(uint32_t* s) {
  return static_cast<float>(host_rng_next(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float host_silu(float x) {
  if (x >= 0.0f) return x / (1.0f + std::exp(-x));
  float ex = std::exp(x);
  return (x * ex) / (1.0f + ex);
}

inline float host_silu_deriv(float x) {
  float sig = (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x)))
                          : (std::exp(x) / (1.0f + std::exp(x)));
  return sig * (1.0f + x * (1.0f - sig));
}

inline float host_clampf(float x, float lo, float hi) {
  return std::max(lo, std::min(hi, x));
}

inline int host_card_rank(int c) { return (c >= 0 && c < 52) ? (c % 13) : EMPTY_RANK; }

inline float host_card_pts(int c) {
  if (c < 0 || c >= 52) return 0.0f;
  if (c == DIAMOND_10_ID) return 3.0f;
  if (c == CLUB_2_ID) return 2.0f;
  int r = c % 13;
  return (r == RANK_ACE || r == RANK_JACK) ? 1.0f : 0.0f;
}

inline float host_normal_cdf(float z) {
  return 0.5f * (1.0f + std::erf(z * 0.7071067811865475f));
}

inline float host_match_win_prob(
    float my_score, float opp_score, int target_score,
    int rem_deck, int rem_plays, bool is_exact_end) {
  const float HAND_AVG_PTS = 15.5f;
  const float HAND_DIFF_SD = 16.5f;
  float lead = my_score - opp_score;
  if (is_exact_end) {
    if (target_score == 0) return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    float tf = static_cast<float>(target_score);
    if (my_score >= tf || opp_score >= tf) return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    float min_d = std::min(tf - my_score, tf - opp_score);
    float fh = std::max(0.65f, min_d / HAND_AVG_PTS + 0.35f);
    return host_normal_cdf(lead / (HAND_DIFF_SD * std::sqrt(fh)));
  }
  float rem_frac = host_clampf(static_cast<float>(rem_deck + rem_plays) / 48.0f, 0.02f, 1.0f);
  float sigma_h = std::max(1.8f, HAND_DIFF_SD * std::sqrt(rem_frac));
  if (target_score == 0) return host_normal_cdf(lead / sigma_h);
  float tf = static_cast<float>(target_score);
  float er = rem_frac * 14.5f;
  float dist = std::min(tf - (my_score + er), tf - (opp_score + er));
  float p_fin = host_normal_cdf(-dist / std::max(2.2f, sigma_h * 0.7f));
  float eq_fin = host_normal_cdf(lead / sigma_h);
  float eh = std::max(0.65f, std::max(0.0f, dist) / HAND_AVG_PTS + 0.35f);
  float sigma_c = std::sqrt(sigma_h * sigma_h + eh * HAND_DIFF_SD * HAND_DIFF_SD);
  float eq_cont = host_normal_cdf(lead / sigma_c);
  return p_fin * eq_fin + (1.0f - p_fin) * eq_cont;
}

inline float host_prob_at_least_one(float pool, float targets, int draws) {
  if (targets <= 0.0f || draws <= 0 || pool <= 0.0f) return 0.0f;
  if (static_cast<float>(draws) >= pool || targets > pool - static_cast<float>(draws)) return 1.0f;
  float pz = 1.0f;
  for (int i = 0; i < draws; i++) {
    pz *= std::max(0.0f, pool - targets - i) / std::max(1.0f, pool - i);
  }
  return host_clampf(1.0f - pz, 0.0f, 1.0f);
}

inline float host_prob_at_least_one_weighted(const int* unseen, const float* bw, int rank, int draws) {
  if (rank < 0 || rank >= 13 || draws <= 0 || unseen[rank] <= 0) return 0.0f;
  int nt = 0;
  float wt = 0.0f;
  for (int r = 0; r < 13; r++) {
    nt += unseen[r];
    wt += static_cast<float>(unseen[r]) * bw[r];
  }
  if (nt <= 0) return 0.0f;
  if (draws >= nt || unseen[rank] > nt - draws) return 1.0f;
  float wbar = std::max(1e-6f, wt / static_cast<float>(nt));
  float teff = std::min(static_cast<float>(nt), static_cast<float>(unseen[rank]) * (bw[rank] / wbar));
  return host_prob_at_least_one(static_cast<float>(nt), teff, draws);
}

struct DmcWeights {
  std::vector<float> w1, b1, w2, b2, w3, b3, w4, b4;

  void init_random(uint32_t seed) {
    w1.resize(W1_SZ); b1.assign(B1_SZ, 0.0f);
    w2.resize(W2_SZ); b2.assign(B2_SZ, 0.0f);
    w3.resize(W3_SZ); b3.assign(B3_SZ, 0.0f);
    w4.resize(W4_SZ); b4.assign(B4_SZ, 0.0f);

    // He / Kaiming uniform init for SiLU hidden layers + small head init
    auto fill_u = [&](std::vector<float>& v, float scale) {
      for (auto& x : v) x = (host_rng_f(&seed) * 2.0f - 1.0f) * scale;
    };
    fill_u(w1, std::sqrt(6.0f / static_cast<float>(IN_DIM + H1_DIM)));
    fill_u(w2, std::sqrt(6.0f / static_cast<float>(H1_DIM + H2_DIM)));
    fill_u(w3, std::sqrt(6.0f / static_cast<float>(H2_DIM + H3_DIM)));
    fill_u(w4, std::sqrt(2.0f / static_cast<float>(H3_DIM)) * 0.25f);
  }

  float predict(const float* x, bool clamp_out = true) const {
    float h1[H1_DIM], h2[H2_DIM];
    for (int i = 0; i < H1_DIM; i++) {
      float s = b1[i];
      const float* row = &w1[static_cast<size_t>(i) * IN_DIM];
      for (int j = 0; j < IN_DIM; j++) s += row[j] * x[j];
      h1[i] = host_silu(s);
    }
    for (int i = 0; i < H2_DIM; i++) {
      float s = b2[i];
      const float* row = &w2[static_cast<size_t>(i) * H1_DIM];
      for (int j = 0; j < H1_DIM; j++) s += row[j] * h1[j];
      h2[i] = host_silu(s);
    }
    float z = b4[0];
    for (int i = 0; i < H3_DIM; i++) {
      float s = b3[i];
      const float* row = &w3[static_cast<size_t>(i) * H2_DIM];
      for (int j = 0; j < H2_DIM; j++) s += row[j] * h2[j];
      z += w4[i] * host_silu(s);
    }
    return clamp_out ? host_clampf(z, -MAX_Q, MAX_Q) : z;
  }

  void save_json(const std::string& path, long long hands, size_t transitions,
                 double val_rmse, double arena_wr) const {
    auto write_arr = [](std::ofstream& os, const std::vector<float>& a) {
      os << "[";
      for (size_t i = 0; i < a.size(); i++) {
        if (i > 0) os << ", ";
        os << std::fixed << std::setprecision(5) << a[i];
      }
      os << "]";
    };
    std::ofstream ofs(path);
    ofs << "{\n"
        << "  \"version\": 2,\n"
        << "  \"inDim\": " << IN_DIM << ",\n"
        << "  \"h1Dim\": " << H1_DIM << ",\n"
        << "  \"h2Dim\": " << H2_DIM << ",\n"
        << "  \"h3Dim\": " << H3_DIM << ",\n"
        << "  \"activation\": \"silu\",\n"
        << "  \"outputMode\": \"linear\",\n"
        << "  \"maxQ\": " << static_cast<int>(MAX_Q) << ",\n"
        << "  \"trainedHands\": " << hands << ",\n"
        << "  \"trainedTransitions\": " << transitions << ",\n"
        << "  \"validationRmse\": " << std::fixed << std::setprecision(4) << val_rmse << ",\n"
        << "  \"arenaWinRate\": " << std::fixed << std::setprecision(4) << arena_wr << ",\n"
        << "  \"w1\": "; write_arr(ofs, w1); ofs << ",\n"
        << "  \"b1\": "; write_arr(ofs, b1); ofs << ",\n"
        << "  \"w2\": "; write_arr(ofs, w2); ofs << ",\n"
        << "  \"b2\": "; write_arr(ofs, b2); ofs << ",\n"
        << "  \"w3\": "; write_arr(ofs, w3); ofs << ",\n"
        << "  \"b3\": "; write_arr(ofs, b3); ofs << ",\n"
        << "  \"w4\": "; write_arr(ofs, w4); ofs << ",\n"
        << "  \"b4\": " << std::setprecision(5) << b4[0] << "\n"
        << "}\n";
  }
};

// ============================================================================
// 4. OpenCL GPU Trainer Engine (100% VRAM Self-Play + Train + Val + Arena)
// ============================================================================

struct OpenCLDmcTrainer {
  OpenCLApi api;
  cl_device_id device = nullptr;
  cl_context ctx = nullptr;
  cl_command_queue queue = nullptr;
  cl_program prog = nullptr;

  cl_kernel k_selfplay = nullptr;
  cl_kernel k_gather = nullptr;
  cl_kernel k_fwd = nullptr;
  cl_kernel k_head_fb = nullptr;
  cl_kernel k_red_head = nullptr;
  cl_kernel k_grad_w = nullptr;
  cl_kernel k_red_b = nullptr;
  cl_kernel k_bwd_dx = nullptr;
  cl_kernel k_adam = nullptr;
  cl_kernel k_eval_mse = nullptr;
  cl_kernel k_arena = nullptr;

  // Model weights + gradients + Adam moments on GPU
  cl_mem d_w1 = nullptr, d_b1 = nullptr, d_w2 = nullptr, d_b2 = nullptr;
  cl_mem d_w3 = nullptr, d_b3 = nullptr, d_w4 = nullptr, d_b4 = nullptr;
  cl_mem g_w1 = nullptr, g_b1 = nullptr, g_w2 = nullptr, g_b2 = nullptr;
  cl_mem g_w3 = nullptr, g_b3 = nullptr, g_w4 = nullptr, g_b4 = nullptr;
  cl_mem m_w1 = nullptr, m_b1 = nullptr, m_w2 = nullptr, m_b2 = nullptr;
  cl_mem m_w3 = nullptr, m_b3 = nullptr, m_w4 = nullptr, m_b4 = nullptr;
  cl_mem v_w1 = nullptr, v_b1 = nullptr, v_w2 = nullptr, v_b2 = nullptr;
  cl_mem v_w3 = nullptr, v_b3 = nullptr, v_w4 = nullptr, v_b4 = nullptr;

  // Replay buffer, validation buffer, perm, and batch activation scratch buffers
  cl_mem d_rep_X = nullptr, d_rep_y = nullptr, d_perm = nullptr;
  cl_mem d_val_X = nullptr, d_val_y = nullptr, d_partial_sq = nullptr;
  cl_mem d_bX = nullptr, d_bY = nullptr;
  cl_mem d_Z1 = nullptr, d_H1 = nullptr, d_Z2 = nullptr, d_H2 = nullptr, d_Z3 = nullptr, d_H3 = nullptr;
  cl_mem d_dOut = nullptr, d_dZ3 = nullptr, d_dZ2 = nullptr, d_dZ1 = nullptr;

  std::string device_name;
  cl_uint compute_units = 0;
  cl_ulong global_mem_bytes = 0;
  cl_ulong max_alloc_bytes = 0;

  size_t replay_cap_samples = 0;
  size_t val_samples = 0;
  int max_batch = 4096;
  int adam_step = 0;

  std::string last_error;

  bool init_device() {
    const char* candidates[] = {
        "libOpenCL.so.1",
        "libOpenCL.so",
        "/usr/lib/x86_64-linux-gnu/libOpenCL.so.1",
        "/usr/lib/libOpenCL.so.1",
        "/usr/lib64/libOpenCL.so.1",
        "libnvidia-opencl.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-opencl.so.1",
        "/usr/lib/libnvidia-opencl.so.1",
        "/usr/lib64/libnvidia-opencl.so.1",
    };

    bool any_lib_loaded = false;
    std::ostringstream diag;
    for (const char* name : candidates) {
      if (!api.load_from(name)) continue;
      any_lib_loaded = true;
      cl_uint nplats = 0;
      cl_int pe = api.clGetPlatformIDs(0, nullptr, &nplats);
      if (pe != CL_SUCCESS || nplats == 0) {
        diag << name << " (0 platform, err=" << pe << "); ";
        api.unload();
        continue;
      }
      std::vector<cl_platform_id> plats(nplats);
      api.clGetPlatformIDs(nplats, plats.data(), nullptr);
      for (auto plat : plats) {
        cl_uint ndevs = 0;
        if (api.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndevs) == CL_SUCCESS && ndevs > 0) {
          std::vector<cl_device_id> devs(ndevs);
          api.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, ndevs, devs.data(), nullptr);
          device = devs[0];
          break;
        }
      }
      if (device) break;
      diag << name << " (" << nplats << " platform, 0 GPU); ";
      api.unload();
    }

    if (!device) {
      void* cuda_probe = dlopen("libcuda.so.1", RTLD_LAZY);
      bool has_cuda_drv = (cuda_probe != nullptr);
      if (cuda_probe) dlclose(cuda_probe);
      void* nvocl_probe = dlopen("libnvidia-opencl.so.1", RTLD_LAZY);
      bool has_nvocl = (nvocl_probe != nullptr);
      if (nvocl_probe) dlclose(nvocl_probe);

      std::ostringstream msg;
      if (!any_lib_loaded) {
        msg << "libOpenCL.so.1 yüklenemedi";
      } else {
        msg << "OpenCL GPU bulunamadı [" << diag.str() << "]";
      }
      msg << " | libnvidia-opencl.so.1=" << (has_nvocl ? "VAR" : "YOK")
          << " | libcuda.so.1=" << (has_cuda_drv ? "VAR" : "YOK");
      last_error = msg.str();
      return false;
    }

    char name_buf[256] = {};
    api.clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name_buf), name_buf, nullptr);
    device_name = name_buf;
    api.clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, nullptr);
    api.clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem_bytes), &global_mem_bytes, nullptr);
    api.clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc_bytes), &max_alloc_bytes, nullptr);

    cl_int err = 0;
    ctx = api.clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || !ctx) return false;
    queue = api.clCreateCommandQueue(ctx, device, 0, &err);
    if (err != CL_SUCCESS || !queue) return false;

    const char* srcs[2] = {kOpenCLKernelPart1, kOpenCLKernelPart2};
    size_t lens[2] = {std::strlen(kOpenCLKernelPart1), std::strlen(kOpenCLKernelPart2)};
    prog = api.clCreateProgramWithSource(ctx, 2, srcs, lens, &err);
    if (err != CL_SUCCESS || !prog) return false;

    // Exact IEEE-754 float math (no -cl-fast-relaxed-math so Adam & exp() stay 100% stable!)
    err = api.clBuildProgram(prog, 1, &device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
      size_t log_sz = 0;
      api.clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
      std::string log(log_sz, '\0');
      api.clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
      std::cerr << "[OpenCL Build Error]\n" << log << "\n";
      return false;
    }

    auto mk_k = [&](const char* name) -> cl_kernel {
      cl_int ke = 0;
      cl_kernel k = api.clCreateKernel(prog, name, &ke);
      if (ke != CL_SUCCESS || !k) {
        std::cerr << "[OpenCL] Kernel yüklenemedi: " << name << " (err=" << ke << ")\n";
        return nullptr;
      }
      return k;
    };

    k_selfplay = mk_k("selfplay_dmc_kernel");
    k_gather = mk_k("gather_batch_kernel");
    k_fwd = mk_k("linear_silu_fwd");
    k_head_fb = mk_k("head_fwd_bwd");
    k_red_head = mk_k("reduce_head_grad");
    k_grad_w = mk_k("linear_grad_w");
    k_red_b = mk_k("reduce_bias_grad");
    k_bwd_dx = mk_k("linear_silu_bwd_dx");
    k_adam = mk_k("adam_update");
    k_eval_mse = mk_k("eval_mse_head");
    k_arena = mk_k("arena_eval_kernel");

    return k_selfplay && k_gather && k_fwd && k_head_fb && k_red_head &&
           k_grad_w && k_red_b && k_bwd_dx && k_adam && k_eval_mse && k_arena;
  }

  size_t max_safe_replay_hands() const {
    // Respect CL_DEVICE_MAX_MEM_ALLOC_SIZE (often VRAM/4 on NVIDIA) and 40% of total VRAM!
    size_t lim_alloc = static_cast<size_t>(static_cast<double>(max_alloc_bytes) * 0.78);
    size_t lim_total = static_cast<size_t>(static_cast<double>(global_mem_bytes) * 0.42);
    size_t max_x_bytes = std::min(lim_alloc, lim_total);
    size_t bytes_per_hand = static_cast<size_t>(STEPS_PER_HAND) * IN_DIM * sizeof(float);  // 5,760 B/hand
    return std::max<size_t>(20000, max_x_bytes / bytes_per_hand);
  }

  bool allocate_buffers(const DmcWeights& init_w, size_t rep_hands, size_t val_hands, int batch_sz) {
    replay_cap_samples = rep_hands * static_cast<size_t>(STEPS_PER_HAND);
    val_samples = val_hands * static_cast<size_t>(STEPS_PER_HAND);
    max_batch = batch_sz;

    cl_int err = 0;
    auto mk_rw = [&](size_t bytes) -> cl_mem {
      cl_mem b = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &err);
      if (err != CL_SUCCESS || !b) {
        std::cerr << "[OpenCL] clCreateBuffer başarısız (" << (bytes / (1024 * 1024))
                  << " MB, err=" << err << ")\n";
        return nullptr;
      }
      return b;
    };
    auto mk_zero = [&](size_t count) -> cl_mem {
      std::vector<float> z(count, 0.0f);
      cl_mem b = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                    count * sizeof(float), z.data(), &err);
      return (err == CL_SUCCESS) ? b : nullptr;
    };
    auto mk_init = [&](const std::vector<float>& vec) -> cl_mem {
      cl_mem b = api.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                    vec.size() * sizeof(float),
                                    const_cast<float*>(vec.data()), &err);
      return (err == CL_SUCCESS) ? b : nullptr;
    };

    d_w1 = mk_init(init_w.w1); d_b1 = mk_init(init_w.b1);
    d_w2 = mk_init(init_w.w2); d_b2 = mk_init(init_w.b2);
    d_w3 = mk_init(init_w.w3); d_b3 = mk_init(init_w.b3);
    d_w4 = mk_init(init_w.w4); d_b4 = mk_init(init_w.b4);

    g_w1 = mk_zero(W1_SZ); g_b1 = mk_zero(B1_SZ);
    g_w2 = mk_zero(W2_SZ); g_b2 = mk_zero(B2_SZ);
    g_w3 = mk_zero(W3_SZ); g_b3 = mk_zero(B3_SZ);
    g_w4 = mk_zero(W4_SZ); g_b4 = mk_zero(B4_SZ);

    m_w1 = mk_zero(W1_SZ); m_b1 = mk_zero(B1_SZ);
    m_w2 = mk_zero(W2_SZ); m_b2 = mk_zero(B2_SZ);
    m_w3 = mk_zero(W3_SZ); m_b3 = mk_zero(B3_SZ);
    m_w4 = mk_zero(W4_SZ); m_b4 = mk_zero(B4_SZ);

    v_w1 = mk_zero(W1_SZ); v_b1 = mk_zero(B1_SZ);
    v_w2 = mk_zero(W2_SZ); v_b2 = mk_zero(B2_SZ);
    v_w3 = mk_zero(W3_SZ); v_b3 = mk_zero(B3_SZ);
    v_w4 = mk_zero(W4_SZ); v_b4 = mk_zero(B4_SZ);

    d_rep_X = mk_rw(replay_cap_samples * IN_DIM * sizeof(float));
    d_rep_y = mk_rw(replay_cap_samples * sizeof(float));
    d_perm  = mk_rw(std::max(replay_cap_samples, static_cast<size_t>(max_batch)) * sizeof(uint32_t));

    d_val_X = mk_rw(val_samples * IN_DIM * sizeof(float));
    d_val_y = mk_rw(val_samples * sizeof(float));
    d_partial_sq = mk_rw(256 * sizeof(float));

    size_t B = static_cast<size_t>(max_batch);
    d_bX = mk_rw(B * IN_DIM * sizeof(float));
    d_bY = mk_rw(B * sizeof(float));
    d_Z1 = mk_rw(B * H1_DIM * sizeof(float));
    d_H1 = mk_rw(B * H1_DIM * sizeof(float));
    d_Z2 = mk_rw(B * H2_DIM * sizeof(float));
    d_H2 = mk_rw(B * H2_DIM * sizeof(float));
    d_Z3 = mk_rw(B * H3_DIM * sizeof(float));
    d_H3 = mk_rw(B * H3_DIM * sizeof(float));
    d_dOut = mk_rw(B * sizeof(float));
    d_dZ3 = mk_rw(B * H3_DIM * sizeof(float));
    d_dZ2 = mk_rw(B * H2_DIM * sizeof(float));
    d_dZ1 = mk_rw(B * H1_DIM * sizeof(float));

    return d_w1 && d_b1 && d_w2 && d_b2 && d_w3 && d_b3 && d_w4 && d_b4 &&
           g_w1 && g_b1 && g_w2 && g_b2 && g_w3 && g_b3 && g_w4 && g_b4 &&
           m_w1 && m_b1 && m_w2 && m_b2 && m_w3 && m_b3 && m_w4 && m_b4 &&
           v_w1 && v_b1 && v_w2 && v_b2 && v_w3 && v_b3 && v_w4 && v_b4 &&
           d_rep_X && d_rep_y && d_perm && d_val_X && d_val_y && d_partial_sq &&
           d_bX && d_bY && d_Z1 && d_H1 && d_Z2 && d_H2 && d_Z3 && d_H3 &&
           d_dOut && d_dZ3 && d_dZ2 && d_dZ1;
  }

  bool run_selfplay_to_buffer(
      int num_hands, uint32_t seed_base, float eps, float td_lambda, int use_bootstrap,
      cl_ulong write_off, cl_ulong cap_samples, cl_mem target_X, cl_mem target_y) {
    // Launch in <= 16,384-hand waves so desktop GPU watchdog never triggers while saturating all SMs
    const int WAVE = 16384;
    for (int done = 0; done < num_hands; done += WAVE) {
      int cur = std::min(WAVE, num_hands - done);
      cl_int nh = cur, ub = use_bootstrap;
      cl_uint sb = seed_base + static_cast<cl_uint>(done) * 137u;
      cl_ulong cur_off = (write_off + static_cast<cl_ulong>(done) * static_cast<cl_ulong>(STEPS_PER_HAND)) % cap_samples;
      api.clSetKernelArg(k_selfplay, 0, sizeof(cl_mem), &d_w1);
      api.clSetKernelArg(k_selfplay, 1, sizeof(cl_mem), &d_b1);
      api.clSetKernelArg(k_selfplay, 2, sizeof(cl_mem), &d_w2);
      api.clSetKernelArg(k_selfplay, 3, sizeof(cl_mem), &d_b2);
      api.clSetKernelArg(k_selfplay, 4, sizeof(cl_mem), &d_w3);
      api.clSetKernelArg(k_selfplay, 5, sizeof(cl_mem), &d_b3);
      api.clSetKernelArg(k_selfplay, 6, sizeof(cl_mem), &d_w4);
      api.clSetKernelArg(k_selfplay, 7, sizeof(cl_mem), &d_b4);
      api.clSetKernelArg(k_selfplay, 8, sizeof(cl_int), &nh);
      api.clSetKernelArg(k_selfplay, 9, sizeof(cl_uint), &sb);
      api.clSetKernelArg(k_selfplay, 10, sizeof(float), &eps);
      api.clSetKernelArg(k_selfplay, 11, sizeof(float), &td_lambda);
      api.clSetKernelArg(k_selfplay, 12, sizeof(cl_int), &ub);
      api.clSetKernelArg(k_selfplay, 13, sizeof(cl_ulong), &cur_off);
      api.clSetKernelArg(k_selfplay, 14, sizeof(cl_ulong), &cap_samples);
      api.clSetKernelArg(k_selfplay, 15, sizeof(cl_mem), &target_X);
      api.clSetKernelArg(k_selfplay, 16, sizeof(cl_mem), &target_y);

      size_t gws = static_cast<size_t>(cur);
      cl_int err = api.clEnqueueNDRangeKernel(queue, k_selfplay, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr);
      if (err != CL_SUCCESS) return false;
      if (api.clFinish(queue) != CL_SUCCESS) return false;
    }
    return true;
  }

  static size_t round_up(size_t v, size_t m) { return ((v + m - 1) / m) * m; }

  bool enqueue_linear_fwd(cl_mem A, cl_mem W, cl_mem b, cl_mem Z, cl_mem H, int B, int K, int N) {
    cl_int cB = B, cK = K, cN = N;
    api.clSetKernelArg(k_fwd, 0, sizeof(cl_mem), &A);
    api.clSetKernelArg(k_fwd, 1, sizeof(cl_mem), &W);
    api.clSetKernelArg(k_fwd, 2, sizeof(cl_mem), &b);
    api.clSetKernelArg(k_fwd, 3, sizeof(cl_mem), &Z);
    api.clSetKernelArg(k_fwd, 4, sizeof(cl_mem), &H);
    api.clSetKernelArg(k_fwd, 5, sizeof(cl_int), &cB);
    api.clSetKernelArg(k_fwd, 6, sizeof(cl_int), &cK);
    api.clSetKernelArg(k_fwd, 7, sizeof(cl_int), &cN);
    size_t gws[2] = {round_up(static_cast<size_t>(N), 16), round_up(static_cast<size_t>(B), 16)};
    size_t lws[2] = {16, 16};
    return api.clEnqueueNDRangeKernel(queue, k_fwd, 2, nullptr, gws, lws, 0, nullptr, nullptr) == CL_SUCCESS;
  }

  bool enqueue_grad_w(cl_mem dZ, cl_mem A, cl_mem gW, int B, int N, int K) {
    cl_int cB = B, cN = N, cK = K;
    api.clSetKernelArg(k_grad_w, 0, sizeof(cl_mem), &dZ);
    api.clSetKernelArg(k_grad_w, 1, sizeof(cl_mem), &A);
    api.clSetKernelArg(k_grad_w, 2, sizeof(cl_mem), &gW);
    api.clSetKernelArg(k_grad_w, 3, sizeof(cl_int), &cB);
    api.clSetKernelArg(k_grad_w, 4, sizeof(cl_int), &cN);
    api.clSetKernelArg(k_grad_w, 5, sizeof(cl_int), &cK);
    size_t gws[2] = {round_up(static_cast<size_t>(K), 16), round_up(static_cast<size_t>(N), 16)};
    size_t lws[2] = {16, 16};
    return api.clEnqueueNDRangeKernel(queue, k_grad_w, 2, nullptr, gws, lws, 0, nullptr, nullptr) == CL_SUCCESS;
  }

  bool enqueue_red_b(cl_mem dZ, int B, int N, cl_mem gb) {
    cl_int cB = B, cN = N;
    api.clSetKernelArg(k_red_b, 0, sizeof(cl_mem), &dZ);
    api.clSetKernelArg(k_red_b, 1, sizeof(cl_int), &cB);
    api.clSetKernelArg(k_red_b, 2, sizeof(cl_int), &cN);
    api.clSetKernelArg(k_red_b, 3, sizeof(cl_mem), &gb);
    size_t gws = static_cast<size_t>(N) * 256;
    size_t lws = 256;
    return api.clEnqueueNDRangeKernel(queue, k_red_b, 1, nullptr, &gws, &lws, 0, nullptr, nullptr) == CL_SUCCESS;
  }

  bool enqueue_bwd_dx(cl_mem dZ_next, cl_mem W, cl_mem Z_prev, cl_mem dZ_prev, int B, int N, int K) {
    cl_int cB = B, cN = N, cK = K;
    api.clSetKernelArg(k_bwd_dx, 0, sizeof(cl_mem), &dZ_next);
    api.clSetKernelArg(k_bwd_dx, 1, sizeof(cl_mem), &W);
    api.clSetKernelArg(k_bwd_dx, 2, sizeof(cl_mem), &Z_prev);
    api.clSetKernelArg(k_bwd_dx, 3, sizeof(cl_mem), &dZ_prev);
    api.clSetKernelArg(k_bwd_dx, 4, sizeof(cl_int), &cB);
    api.clSetKernelArg(k_bwd_dx, 5, sizeof(cl_int), &cN);
    api.clSetKernelArg(k_bwd_dx, 6, sizeof(cl_int), &cK);
    size_t gws[2] = {round_up(static_cast<size_t>(K), 16), round_up(static_cast<size_t>(B), 16)};
    size_t lws[2] = {16, 16};
    return api.clEnqueueNDRangeKernel(queue, k_bwd_dx, 2, nullptr, gws, lws, 0, nullptr, nullptr) == CL_SUCCESS;
  }

  bool enqueue_adam(cl_mem p, cl_mem g, cl_mem m, cl_mem v, int cnt, float lr, float wd, float b1c, float b2c) {
    cl_int cCnt = cnt;
    api.clSetKernelArg(k_adam, 0, sizeof(cl_mem), &p);
    api.clSetKernelArg(k_adam, 1, sizeof(cl_mem), &g);
    api.clSetKernelArg(k_adam, 2, sizeof(cl_mem), &m);
    api.clSetKernelArg(k_adam, 3, sizeof(cl_mem), &v);
    api.clSetKernelArg(k_adam, 4, sizeof(cl_int), &cCnt);
    api.clSetKernelArg(k_adam, 5, sizeof(float), &lr);
    api.clSetKernelArg(k_adam, 6, sizeof(float), &wd);
    api.clSetKernelArg(k_adam, 7, sizeof(float), &b1c);
    api.clSetKernelArg(k_adam, 8, sizeof(float), &b2c);
    size_t gws = static_cast<size_t>(cnt);
    return api.clEnqueueNDRangeKernel(queue, k_adam, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr) == CL_SUCCESS;
  }

  bool train_epoch_gpu(const std::vector<uint32_t>& perm, int batch_size, float lr, float wd, float huber) {
    size_t total = perm.size();
    cl_int err = api.clEnqueueWriteBuffer(queue, d_perm, CL_TRUE, 0, total * sizeof(uint32_t),
                                          perm.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) return false;

    for (size_t off = 0; off < total; off += static_cast<size_t>(batch_size)) {
      int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(batch_size), total - off));
      adam_step++;
      float invB = 1.0f / static_cast<float>(B);
      float b1c = static_cast<float>(1.0 - std::pow(0.9, adam_step));
      float b2c = static_cast<float>(1.0 - std::pow(0.999, adam_step));

      // 1. Gather mini-batch into contiguous [B, 40] / [B]
      cl_ulong cOff = static_cast<cl_ulong>(off);
      cl_int cB = B;
      api.clSetKernelArg(k_gather, 0, sizeof(cl_mem), &d_rep_X);
      api.clSetKernelArg(k_gather, 1, sizeof(cl_mem), &d_rep_y);
      api.clSetKernelArg(k_gather, 2, sizeof(cl_mem), &d_perm);
      api.clSetKernelArg(k_gather, 3, sizeof(cl_ulong), &cOff);
      api.clSetKernelArg(k_gather, 4, sizeof(cl_int), &cB);
      api.clSetKernelArg(k_gather, 5, sizeof(cl_mem), &d_bX);
      api.clSetKernelArg(k_gather, 6, sizeof(cl_mem), &d_bY);
      size_t g1 = static_cast<size_t>(B);
      if (api.clEnqueueNDRangeKernel(queue, k_gather, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr) != CL_SUCCESS)
        return false;

      // 2. Forward L1 -> L2 -> L3
      if (!enqueue_linear_fwd(d_bX, d_w1, d_b1, d_Z1, d_H1, B, IN_DIM, H1_DIM)) return false;
      if (!enqueue_linear_fwd(d_H1, d_w2, d_b2, d_Z2, d_H2, B, H1_DIM, H2_DIM)) return false;
      if (!enqueue_linear_fwd(d_H2, d_w3, d_b3, d_Z3, d_H3, B, H2_DIM, H3_DIM)) return false;

      // 3. Output Head Forward + Loss Grad + dZ3
      api.clSetKernelArg(k_head_fb, 0, sizeof(cl_mem), &d_H3);
      api.clSetKernelArg(k_head_fb, 1, sizeof(cl_mem), &d_Z3);
      api.clSetKernelArg(k_head_fb, 2, sizeof(cl_mem), &d_w4);
      api.clSetKernelArg(k_head_fb, 3, sizeof(cl_mem), &d_b4);
      api.clSetKernelArg(k_head_fb, 4, sizeof(cl_mem), &d_bY);
      api.clSetKernelArg(k_head_fb, 5, sizeof(cl_int), &cB);
      api.clSetKernelArg(k_head_fb, 6, sizeof(float), &invB);
      api.clSetKernelArg(k_head_fb, 7, sizeof(float), &huber);
      api.clSetKernelArg(k_head_fb, 8, sizeof(cl_mem), &d_dOut);
      api.clSetKernelArg(k_head_fb, 9, sizeof(cl_mem), &d_dZ3);
      if (api.clEnqueueNDRangeKernel(queue, k_head_fb, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr) != CL_SUCCESS)
        return false;

      // 4. Reduce Head Gradients gW4, gb4
      api.clSetKernelArg(k_red_head, 0, sizeof(cl_mem), &d_H3);
      api.clSetKernelArg(k_red_head, 1, sizeof(cl_mem), &d_dOut);
      api.clSetKernelArg(k_red_head, 2, sizeof(cl_int), &cB);
      api.clSetKernelArg(k_red_head, 3, sizeof(cl_mem), &g_w4);
      api.clSetKernelArg(k_red_head, 4, sizeof(cl_mem), &g_b4);
      size_t g_rh = static_cast<size_t>(H3_DIM + 1) * 256;
      size_t l_rh = 256;
      if (api.clEnqueueNDRangeKernel(queue, k_red_head, 1, nullptr, &g_rh, &l_rh, 0, nullptr, nullptr) != CL_SUCCESS)
        return false;

      // 5. Backward L3 -> L2 -> L1
      if (!enqueue_grad_w(d_dZ3, d_H2, g_w3, B, H3_DIM, H2_DIM)) return false;
      if (!enqueue_red_b(d_dZ3, B, H3_DIM, g_b3)) return false;
      if (!enqueue_bwd_dx(d_dZ3, d_w3, d_Z2, d_dZ2, B, H3_DIM, H2_DIM)) return false;

      if (!enqueue_grad_w(d_dZ2, d_H1, g_w2, B, H2_DIM, H1_DIM)) return false;
      if (!enqueue_red_b(d_dZ2, B, H2_DIM, g_b2)) return false;
      if (!enqueue_bwd_dx(d_dZ2, d_w2, d_Z1, d_dZ1, B, H2_DIM, H1_DIM)) return false;

      if (!enqueue_grad_w(d_dZ1, d_bX, g_w1, B, H1_DIM, IN_DIM)) return false;
      if (!enqueue_red_b(d_dZ1, B, H1_DIM, g_b1)) return false;

      // 6. Clipped AdamW Updates (weight decay only on W, not biases)
      if (!enqueue_adam(d_w1, g_w1, m_w1, v_w1, static_cast<int>(W1_SZ), lr, wd, b1c, b2c)) return false;
      if (!enqueue_adam(d_b1, g_b1, m_b1, v_b1, static_cast<int>(B1_SZ), lr, 0.0f, b1c, b2c)) return false;
      if (!enqueue_adam(d_w2, g_w2, m_w2, v_w2, static_cast<int>(W2_SZ), lr, wd, b1c, b2c)) return false;
      if (!enqueue_adam(d_b2, g_b2, m_b2, v_b2, static_cast<int>(B2_SZ), lr, 0.0f, b1c, b2c)) return false;
      if (!enqueue_adam(d_w3, g_w3, m_w3, v_w3, static_cast<int>(W3_SZ), lr, wd, b1c, b2c)) return false;
      if (!enqueue_adam(d_b3, g_b3, m_b3, v_b3, static_cast<int>(B3_SZ), lr, 0.0f, b1c, b2c)) return false;
      if (!enqueue_adam(d_w4, g_w4, m_w4, v_w4, static_cast<int>(W4_SZ), lr, wd, b1c, b2c)) return false;
      if (!enqueue_adam(d_b4, g_b4, m_b4, v_b4, static_cast<int>(B4_SZ), lr, 0.0f, b1c, b2c)) return false;
    }

    return api.clFinish(queue) == CL_SUCCESS;
  }

  double eval_val_rmse_gpu() {
    // Prepare identity permutation [0..val_samples-1] once in chunks via gather_batch
    double sq_sum = 0.0;
    std::vector<uint32_t> chunk_perm(static_cast<size_t>(max_batch));
    std::vector<float> partial(256, 0.0f);

    for (size_t off = 0; off < val_samples; off += static_cast<size_t>(max_batch)) {
      int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_batch), val_samples - off));
      for (int i = 0; i < B; i++) chunk_perm[static_cast<size_t>(i)] = static_cast<uint32_t>(off + static_cast<size_t>(i));
      api.clEnqueueWriteBuffer(queue, d_perm, CL_TRUE, 0, static_cast<size_t>(B) * sizeof(uint32_t),
                               chunk_perm.data(), 0, nullptr, nullptr);

      cl_ulong zero_off = 0;
      cl_int cB = B;
      api.clSetKernelArg(k_gather, 0, sizeof(cl_mem), &d_val_X);
      api.clSetKernelArg(k_gather, 1, sizeof(cl_mem), &d_val_y);
      api.clSetKernelArg(k_gather, 2, sizeof(cl_mem), &d_perm);
      api.clSetKernelArg(k_gather, 3, sizeof(cl_ulong), &zero_off);
      api.clSetKernelArg(k_gather, 4, sizeof(cl_int), &cB);
      api.clSetKernelArg(k_gather, 5, sizeof(cl_mem), &d_bX);
      api.clSetKernelArg(k_gather, 6, sizeof(cl_mem), &d_bY);
      size_t g1 = static_cast<size_t>(B);
      api.clEnqueueNDRangeKernel(queue, k_gather, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr);

      enqueue_linear_fwd(d_bX, d_w1, d_b1, d_Z1, d_H1, B, IN_DIM, H1_DIM);
      enqueue_linear_fwd(d_H1, d_w2, d_b2, d_Z2, d_H2, B, H1_DIM, H2_DIM);
      enqueue_linear_fwd(d_H2, d_w3, d_b3, d_Z3, d_H3, B, H2_DIM, H3_DIM);

      int ng = std::min(256, (B + 255) / 256);
      api.clSetKernelArg(k_eval_mse, 0, sizeof(cl_mem), &d_H3);
      api.clSetKernelArg(k_eval_mse, 1, sizeof(cl_mem), &d_w4);
      api.clSetKernelArg(k_eval_mse, 2, sizeof(cl_mem), &d_b4);
      api.clSetKernelArg(k_eval_mse, 3, sizeof(cl_mem), &d_bY);
      api.clSetKernelArg(k_eval_mse, 4, sizeof(cl_int), &cB);
      api.clSetKernelArg(k_eval_mse, 5, sizeof(cl_mem), &d_partial_sq);
      size_t g_em = static_cast<size_t>(ng) * 256;
      size_t l_em = 256;
      api.clEnqueueNDRangeKernel(queue, k_eval_mse, 1, nullptr, &g_em, &l_em, 0, nullptr, nullptr);
      api.clEnqueueReadBuffer(queue, d_partial_sq, CL_TRUE, 0, static_cast<size_t>(ng) * sizeof(float),
                              partial.data(), 0, nullptr, nullptr);
      for (int i = 0; i < ng; i++) sq_sum += static_cast<double>(partial[static_cast<size_t>(i)]);
    }
    return std::sqrt(sq_sum / std::max(1.0, static_cast<double>(val_samples)));
  }

  bool eval_arena_gpu(int num_pairs, uint32_t seed_base, int target_score,
                      double& out_wr, double& out_avg_diff) {
    size_t tot = static_cast<size_t>(2 * num_pairs);
    cl_int err = 0;
    cl_mem b_diff = api.clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, tot * sizeof(float), nullptr, &err);
    cl_mem b_win  = api.clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, tot * sizeof(int), nullptr, &err);
    if (!b_diff || !b_win) {
      if (b_diff) api.clReleaseMemObject(b_diff);
      if (b_win) api.clReleaseMemObject(b_win);
      return false;
    }

    cl_int cPairs = num_pairs, cTarget = target_score;
    cl_uint cSeed = seed_base;
    api.clSetKernelArg(k_arena, 0, sizeof(cl_mem), &d_w1);
    api.clSetKernelArg(k_arena, 1, sizeof(cl_mem), &d_b1);
    api.clSetKernelArg(k_arena, 2, sizeof(cl_mem), &d_w2);
    api.clSetKernelArg(k_arena, 3, sizeof(cl_mem), &d_b2);
    api.clSetKernelArg(k_arena, 4, sizeof(cl_mem), &d_w3);
    api.clSetKernelArg(k_arena, 5, sizeof(cl_mem), &d_b3);
    api.clSetKernelArg(k_arena, 6, sizeof(cl_mem), &d_w4);
    api.clSetKernelArg(k_arena, 7, sizeof(cl_mem), &d_b4);
    api.clSetKernelArg(k_arena, 8, sizeof(cl_int), &cPairs);
    api.clSetKernelArg(k_arena, 9, sizeof(cl_uint), &cSeed);
    api.clSetKernelArg(k_arena, 10, sizeof(cl_int), &cTarget);
    api.clSetKernelArg(k_arena, 11, sizeof(cl_mem), &b_diff);
    api.clSetKernelArg(k_arena, 12, sizeof(cl_mem), &b_win);

    size_t gws = tot;
    err = api.clEnqueueNDRangeKernel(queue, k_arena, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr);
    std::vector<float> diffs(tot);
    std::vector<int> wins(tot);
    if (err == CL_SUCCESS) {
      api.clEnqueueReadBuffer(queue, b_diff, CL_TRUE, 0, tot * sizeof(float), diffs.data(), 0, nullptr, nullptr);
      api.clEnqueueReadBuffer(queue, b_win, CL_TRUE, 0, tot * sizeof(int), wins.data(), 0, nullptr, nullptr);
      api.clFinish(queue);
    }
    api.clReleaseMemObject(b_diff);
    api.clReleaseMemObject(b_win);
    if (err != CL_SUCCESS) return false;

    double wsum = 0.0, dsum = 0.0;
    for (size_t i = 0; i < tot; i++) {
      wsum += (wins[i] == 1 ? 1.0 : (wins[i] == 2 ? 0.5 : 0.0));
      dsum += static_cast<double>(diffs[i]);
    }
    out_wr = wsum / static_cast<double>(tot);
    out_avg_diff = dsum / static_cast<double>(tot);
    return true;
  }

  void download_weights(DmcWeights& out) {
    out.w1.resize(W1_SZ); out.b1.resize(B1_SZ);
    out.w2.resize(W2_SZ); out.b2.resize(B2_SZ);
    out.w3.resize(W3_SZ); out.b3.resize(B3_SZ);
    out.w4.resize(W4_SZ); out.b4.resize(B4_SZ);
    api.clEnqueueReadBuffer(queue, d_w1, CL_TRUE, 0, W1_SZ * sizeof(float), out.w1.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_b1, CL_TRUE, 0, B1_SZ * sizeof(float), out.b1.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_w2, CL_TRUE, 0, W2_SZ * sizeof(float), out.w2.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_b2, CL_TRUE, 0, B2_SZ * sizeof(float), out.b2.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_w3, CL_TRUE, 0, W3_SZ * sizeof(float), out.w3.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_b3, CL_TRUE, 0, B3_SZ * sizeof(float), out.b3.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_w4, CL_TRUE, 0, W4_SZ * sizeof(float), out.w4.data(), 0, nullptr, nullptr);
    api.clEnqueueReadBuffer(queue, d_b4, CL_TRUE, 0, B4_SZ * sizeof(float), out.b4.data(), 0, nullptr, nullptr);
    api.clFinish(queue);
  }

  ~OpenCLDmcTrainer() {
    auto rel = [&](cl_mem& m) { if (m) { api.clReleaseMemObject(m); m = nullptr; } };
    rel(d_w1); rel(d_b1); rel(d_w2); rel(d_b2); rel(d_w3); rel(d_b3); rel(d_w4); rel(d_b4);
    rel(g_w1); rel(g_b1); rel(g_w2); rel(g_b2); rel(g_w3); rel(g_b3); rel(g_w4); rel(g_b4);
    rel(m_w1); rel(m_b1); rel(m_w2); rel(m_b2); rel(m_w3); rel(m_b3); rel(m_w4); rel(m_b4);
    rel(v_w1); rel(v_b1); rel(v_w2); rel(v_b2); rel(v_w3); rel(v_b3); rel(v_w4); rel(v_b4);
    rel(d_rep_X); rel(d_rep_y); rel(d_perm); rel(d_val_X); rel(d_val_y); rel(d_partial_sq);
    rel(d_bX); rel(d_bY); rel(d_Z1); rel(d_H1); rel(d_Z2); rel(d_H2); rel(d_Z3); rel(d_H3);
    rel(d_dOut); rel(d_dZ3); rel(d_dZ2); rel(d_dZ1);

    auto rel_k = [&](cl_kernel& k) { if (k) { api.clReleaseKernel(k); k = nullptr; } };
    rel_k(k_selfplay); rel_k(k_gather); rel_k(k_fwd); rel_k(k_head_fb); rel_k(k_red_head);
    rel_k(k_grad_w); rel_k(k_red_b); rel_k(k_bwd_dx); rel_k(k_adam); rel_k(k_eval_mse); rel_k(k_arena);
    if (prog) api.clReleaseProgram(prog);
    if (queue) api.clReleaseCommandQueue(queue);
    if (ctx) api.clReleaseContext(ctx);
  }
};

// ============================================================================
// 5. Exact OpenMP CPU Fallback Backend (+ Numerical Gradient Self-Test!)
// ============================================================================

namespace cpu_backend {

inline void build_features_cpu(
    int rem_deck, const int* hand, int my_hsize, int opp_hsize, int slot,
    float my_kpts, float opp_kpts, float my_mscore, float opp_mscore, int target_score,
    int my_cnt, int opp_cnt, int last_cap_rel,
    int pile_len, int pile_top, float pile_vpts, bool pile_init,
    const int* unseen, const float* bw, bool d10_unseen, bool c2_unseen, float* x) {
  int c = hand[slot];
  int cr = host_card_rank(c);
  float cp = host_card_pts(c);
  float vis_pile_pts = pile_vpts + (pile_init ? 0.75f : 0.0f);

  bool hp = pile_len > 0;
  bool im = hp && cr == pile_top;
  bool ij = cr == RANK_JACK;
  bool ic = hp && (im || ij);
  bool is1 = pile_len == 1;
  bool ijp = is1 && im && ij;
  bool inp = is1 && im && !ij;
  float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);
  float imm_pts = ic ? (vis_pile_pts + cp + pb) : 0.0f;
  int imm_cnt = ic ? (pile_len + 1) : 0;

  int eff_draws = (opp_hsize > 0) ? opp_hsize : 4;
  float post_mp = 0.0f, post_jp = 0.0f, pisti_risk = 0.0f;
  if (!ic) {
    if (opp_hsize > 0) {
      post_mp = host_prob_at_least_one_weighted(unseen, bw, cr, eff_draws);
      post_jp = host_prob_at_least_one_weighted(unseen, bw, RANK_JACK, eff_draws);
    } else {
      int up = 0;
      for (int r = 0; r < 13; r++) up += unseen[r];
      float pool = std::max(4.0f, static_cast<float>(up));
      post_mp = host_prob_at_least_one(pool, static_cast<float>(unseen[cr]), 4);
      post_jp = host_prob_at_least_one(pool, static_cast<float>(unseen[RANK_JACK]), 4);
    }
    if (pile_len == 0) pisti_risk = post_mp;
  }

  int total_j = 0, same_r = 0, rem_pair = 0;
  int rem_rc[13] = {};
  for (int i = 0; i < 4; i++) {
    int ci = hand[i];
    if (ci >= EMPTY_CARD) continue;
    int ri = host_card_rank(ci);
    if (ri == RANK_JACK) total_j++;
    if (ri == cr) same_r++;
    if (i != slot && ri != RANK_JACK) {
      if (++rem_rc[ri] >= 2) rem_pair = 1;
    }
  }
  int rem_j = total_j - (ij ? 1 : 0);

  float cur_wp = host_match_win_prob(
      my_mscore + my_kpts, opp_mscore + opp_kpts, target_score, rem_deck, my_hsize + opp_hsize, false);

  x[0] = host_clampf(rem_deck / 40.0f, 0.0f, 1.0f);
  x[1] = my_hsize / 4.0f;
  x[2] = opp_hsize / 4.0f;
  x[3] = host_clampf((my_kpts - opp_kpts) / 25.0f, -1.0f, 1.0f);
  x[4] = host_clampf((my_mscore - opp_mscore) / 60.0f, -1.0f, 1.0f);
  x[5] = host_clampf((my_cnt - opp_cnt) / 26.0f, -1.0f, 1.0f);
  x[6] = host_clampf((27 - my_cnt) / 27.0f, 0.0f, 1.0f);
  x[7] = host_clampf((27 - opp_cnt) / 27.0f, 0.0f, 1.0f);
  x[8] = (my_cnt >= 27) ? 1.0f : 0.0f;
  x[9] = (opp_cnt >= 27) ? 1.0f : 0.0f;
  x[10] = (last_cap_rel == 0) ? 1.0f : ((last_cap_rel == 1) ? -1.0f : 0.0f);
  x[11] = host_clampf(cur_wp * 2.0f - 1.0f, -1.0f, 1.0f);
  x[12] = (pile_len == 0) ? 1.0f : 0.0f;
  x[13] = (pile_len == 1) ? 1.0f : 0.0f;
  x[14] = std::min(1.0f, pile_len / 10.0f);
  x[15] = std::min(1.0f, vis_pile_pts / 8.0f);
  x[16] = pile_init ? 1.0f : 0.0f;
  x[17] = host_clampf(unseen[RANK_JACK] / 4.0f, 0.0f, 1.0f);
  x[18] = host_clampf(unseen[RANK_ACE] / 4.0f, 0.0f, 1.0f);
  x[19] = d10_unseen ? 1.0f : 0.0f;
  x[20] = c2_unseen ? 1.0f : 0.0f;
  x[21] = 0.0f;
  x[22] = inp ? 1.0f : 0.0f;
  x[23] = ijp ? 1.0f : 0.0f;
  x[24] = (ic && !inp && !ijp && !ij) ? 1.0f : 0.0f;
  x[25] = (ic && !ijp && ij) ? 1.0f : 0.0f;
  x[26] = (!ic && pile_len == 0) ? 1.0f : 0.0f;
  x[27] = (!ic && pile_len > 0) ? 1.0f : 0.0f;
  x[28] = std::min(1.0f, imm_pts / 15.0f);
  x[29] = std::min(1.0f, imm_cnt / 10.0f);
  x[30] = ij ? 1.0f : 0.0f;
  x[31] = cp / 3.0f;
  x[32] = host_clampf(unseen[cr] / 3.0f, 0.0f, 1.0f);
  x[33] = (unseen[cr] == 0) ? 1.0f : 0.0f;
  x[34] = host_clampf(pisti_risk, 0.0f, 1.0f);
  x[35] = host_clampf(post_mp, 0.0f, 1.0f);
  x[36] = host_clampf(post_jp, 0.0f, 1.0f);
  x[37] = std::min(1.0f, rem_j / 2.0f);
  x[38] = static_cast<float>(rem_pair);
  x[39] = (same_r >= 2 && !ij) ? 1.0f : 0.0f;
}

inline float eval_leaf_2ply_cpu(
    float my_pts, float opp_pts, int my_cnt, int opp_cnt,
    int pile_len, float pile_vpts, bool pile_init, int top_rank, int last_cap,
    bool next_is_opp, const int* my_rem_hand, int my_rem_cnt, int opp_rem_cnt,
    int rem_deck, int target_score, float my_mbase, float opp_mbase, bool use_equity,
    const int* unseen, int unseen_pool, const float* bw) {
  if (rem_deck == 0 && my_rem_cnt == 0 && opp_rem_cnt == 0) {
    float rpts = pile_vpts + (pile_init ? 0.75f : 0.0f);
    float mp = my_pts + ((pile_len > 0 && last_cap == 0) ? rpts : 0.0f);
    float op = opp_pts + ((pile_len > 0 && last_cap == 1) ? rpts : 0.0f);
    int mc = my_cnt + ((pile_len > 0 && last_cap == 0) ? pile_len : 0);
    int oc = opp_cnt + ((pile_len > 0 && last_cap == 1) ? pile_len : 0);
    if (mc > oc) mp += 3.0f;
    else if (oc > mc) op += 3.0f;
    float rd = mp - op;
    if (!use_equity) return rd;
    float eq = host_match_win_prob(my_mbase + mp, opp_mbase + op, target_score, 0, 0, true);
    return (eq - 0.5f) * 64.0f + 0.35f * rd;
  }

  float base_diff = my_pts - opp_pts;
  float score = base_diff;
  if (my_cnt >= 27) score += 3.0f;
  else if (opp_cnt >= 27) score -= 3.0f;
  else score += host_clampf((my_cnt - opp_cnt) * W_CARD_STEP, -2.6f, 2.6f);

  if (pile_len > 0 && top_rank < 13) {
    float ppts = pile_vpts + (pile_init ? 0.75f : 0.0f);
    float pbon = pile_len * W_PILE_BONUS;
    int nh = next_is_opp ? opp_rem_cnt : my_rem_cnt;
    int ed = (nh > 0) ? nh : 4;
    float pool = std::max(static_cast<float>(ed), static_cast<float>(unseen_pool));
    float mp = (next_is_opp && nh > 0) ? host_prob_at_least_one_weighted(unseen, bw, top_rank, ed)
                                       : host_prob_at_least_one(pool, static_cast<float>(unseen[top_rank]), ed);
    float jp = (next_is_opp && nh > 0) ? host_prob_at_least_one_weighted(unseen, bw, RANK_JACK, ed)
                                       : host_prob_at_least_one(pool, static_cast<float>(unseen[RANK_JACK]), ed);
    if (pile_len == 1) {
      float pv = (top_rank == RANK_JACK) ? 20.0f : 10.0f;
      float ep = mp * pv;
      float et = std::min(1.0f, mp + jp) * (ppts + 0.36f);
      if (next_is_opp) score -= ep * W_OPP_PISTI + et * W_OPP_SINGLE;
      else score += ep * W_OWN_PISTI + et * W_OWN_MULTI;
    } else {
      float tp = std::min(1.0f, mp + jp * 0.85f);
      if (next_is_opp) score -= tp * (ppts + pbon) * W_OPP_MULTI;
      else score += tp * (ppts + pbon) * W_OWN_MULTI;
    }
  }

  for (int i = 0; i < 4; i++) {
    int c = my_rem_hand[i];
    if (c >= EMPTY_CARD) continue;
    int r = host_card_rank(c);
    if (r == RANK_JACK) score += W_JACK_HOLD;
    else if (unseen[r] == 0) score += W_DEAD_CARD;
  }

  float opp_ej = (static_cast<float>(unseen[RANK_JACK]) / std::max(1, unseen_pool)) * opp_rem_cnt;
  score -= opp_ej * W_OPP_JACK;
  if (last_cap == 0) score += W_LAST_CAP;
  else if (last_cap == 1) score -= W_LAST_CAP;

  if (!use_equity) return score;
  float eh = score - base_diff;
  float eq = host_match_win_prob(
      my_mbase + my_pts + 0.5f * eh, opp_mbase + opp_pts - 0.5f * eh,
      target_score, rem_deck, my_rem_cnt + opp_rem_cnt, false);
  return (eq - 0.5f) * 64.0f + 0.35f * score;
}

inline int choose_2ply_cpu(
    const int* hand, int my_hsize, int opp_hsize,
    int pile_len, int pile_top, float pile_vpts, bool pile_init,
    float my_kpts, float opp_kpts, int my_cnt, int opp_cnt, int last_cap_rel,
    int rem_deck, int target_score, float my_mbase, float opp_mbase, bool use_equity,
    const int* unseen, int unseen_pool, const float* bw) {
  int best_slot = -1;
  float best_sc = -1e30f;
  for (int slot = 0; slot < 4; slot++) {
    int c = hand[slot];
    if (c >= EMPTY_CARD) continue;
    int cr = host_card_rank(c);
    float cp = host_card_pts(c);
    bool hp = pile_len > 0, im = hp && cr == pile_top, ij = cr == RANK_JACK, ic = hp && (im || ij);
    bool is1 = pile_len == 1;
    float pb = (is1 && im) ? (ij ? 20.0f : 10.0f) : 0.0f;

    float gain_pts = ic ? (pile_vpts + (pile_init ? 0.75f : 0.0f) + cp + pb) : 0.0f;
    float p1_mp = my_kpts + gain_pts;
    int p1_mc = my_cnt + (ic ? (pile_len + 1) : 0);
    int p1_len = ic ? 0 : (pile_len + 1);
    float p1_vp = ic ? 0.0f : (pile_vpts + cp);
    bool p1_in = ic ? false : pile_init;
    int p1_top = ic ? EMPTY_RANK : cr;
    int p1_lc = ic ? 0 : last_cap_rel;

    int rem_hand[4];
    for (int k = 0; k < 4; k++) rem_hand[k] = (k == slot) ? EMPTY_CARD : hand[k];

    float p_m = 0.0f, p_j = 0.0f, p_miss = 1.0f;
    if (opp_hsize > 0 && p1_len > 0 && p1_top < 13) {
      p_m = host_prob_at_least_one_weighted(unseen, bw, p1_top, opp_hsize);
      float pj_raw = host_prob_at_least_one_weighted(unseen, bw, RANK_JACK, opp_hsize);
      p_j = (p1_top != RANK_JACK) ? (1.0f - p_m) * pj_raw : 0.0f;
      p_miss = std::max(0.0f, 1.0f - p_m - p_j);
    }

    int opp_rem = std::max(0, opp_hsize - 1);
    bool next_is_opp = (opp_hsize == 0);
    float p1_exp = p1_vp + (p1_in ? 0.75f : 0.0f);
    float exp_val = 0.0f;

    if (p_m > 1e-4f) {
      float m_cp = (p1_top == RANK_ACE || p1_top == RANK_JACK) ? 1.0f : 0.0f;
      float m_pb = (p1_len == 1) ? ((p1_top == RANK_JACK) ? 20.0f : 10.0f) : 0.0f;
      exp_val += p_m * eval_leaf_2ply_cpu(
          p1_mp, opp_kpts + p1_exp + m_cp + m_pb, p1_mc, opp_cnt + p1_len + 1,
          0, 0.0f, false, EMPTY_RANK, 1, next_is_opp, rem_hand, my_hsize - 1, opp_rem,
          rem_deck, target_score, my_mbase, opp_mbase, use_equity, unseen, unseen_pool, bw);
    }
    if (p_j > 1e-4f) {
      exp_val += p_j * eval_leaf_2ply_cpu(
          p1_mp, opp_kpts + p1_exp + 1.0f, p1_mc, opp_cnt + p1_len + 1,
          0, 0.0f, false, EMPTY_RANK, 1, next_is_opp, rem_hand, my_hsize - 1, opp_rem,
          rem_deck, target_score, my_mbase, opp_mbase, use_equity, unseen, unseen_pool, bw);
    }
    if (p_miss > 1e-4f) {
      int b2_len = (opp_hsize > 0) ? (p1_len + 1) : p1_len;
      int b2_top = (opp_hsize > 0) ? ((p1_top == 5) ? 7 : 5) : p1_top;
      exp_val += p_miss * eval_leaf_2ply_cpu(
          p1_mp, opp_kpts, p1_mc, opp_cnt,
          b2_len, p1_vp, p1_in, b2_top, p1_lc, next_is_opp, rem_hand, my_hsize - 1, opp_rem,
          rem_deck, target_score, my_mbase, opp_mbase, use_equity, unseen, unseen_pool, bw);
    }
    if (best_slot < 0 || exp_val > best_sc) { best_sc = exp_val; best_slot = slot; }
  }
  return best_slot;
}

inline void update_belief_cpu(float* bw_opp, int lb, int tb, float vb, bool ic, bool ij, bool ijp) {
  if (lb <= 0 || tb >= 13) return;
  if (!ic) {
    if (lb == 1) {
      if (tb == RANK_JACK) bw_opp[RANK_JACK] = host_clampf(bw_opp[RANK_JACK] * 0.02f, 0.015f, 1.0f);
      else {
        bw_opp[tb] = host_clampf(bw_opp[tb] * 0.03f, 0.015f, 1.0f);
        float jm = (vb >= 3.0f) ? 0.18f : ((vb >= 2.0f) ? 0.28f : ((vb >= 1.0f) ? 0.65f : 0.88f));
        bw_opp[RANK_JACK] = host_clampf(bw_opp[RANK_JACK] * jm, 0.015f, 1.0f);
      }
    } else {
      bw_opp[tb] = host_clampf(bw_opp[tb] * ((lb >= 4 || vb >= 2.0f) ? 0.04f : 0.09f), 0.015f, 1.0f);
      if (tb != RANK_JACK) {
        float jm = (vb >= 3.0f || lb >= 6) ? 0.10f : ((vb >= 2.0f || lb >= 4) ? 0.22f : ((vb >= 1.0f || lb >= 3) ? 0.48f : 0.82f));
        bw_opp[RANK_JACK] = host_clampf(bw_opp[RANK_JACK] * jm, 0.015f, 1.0f);
      }
    }
  } else if (ij && !ijp && tb != RANK_JACK) {
    bw_opp[tb] = host_clampf(bw_opp[tb] * 0.08f, 0.015f, 1.0f);
  }
}

struct CpuDmcTrainer {
  DmcWeights w;
  std::vector<float> mw1, vw1, mb1, vb1, mw2, vw2, mb2, vb2, mw3, vw3, mb3, vb3, mw4, vw4, mb4, vb4;
  std::vector<float> rep_X, rep_y, val_X, val_y;
  size_t rep_cap = 0;
  int adam_step = 0;

  void init(const DmcWeights& init_w, size_t rep_hands, size_t val_hands) {
    w = init_w;
    mw1.assign(W1_SZ, 0.0f); vw1.assign(W1_SZ, 0.0f);
    mb1.assign(B1_SZ, 0.0f); vb1.assign(B1_SZ, 0.0f);
    mw2.assign(W2_SZ, 0.0f); vw2.assign(W2_SZ, 0.0f);
    mb2.assign(B2_SZ, 0.0f); vb2.assign(B2_SZ, 0.0f);
    mw3.assign(W3_SZ, 0.0f); vw3.assign(W3_SZ, 0.0f);
    mb3.assign(B3_SZ, 0.0f); vb3.assign(B3_SZ, 0.0f);
    mw4.assign(W4_SZ, 0.0f); vw4.assign(W4_SZ, 0.0f);
    mb4.assign(B4_SZ, 0.0f); vb4.assign(B4_SZ, 0.0f);
    rep_cap = rep_hands * static_cast<size_t>(STEPS_PER_HAND);
    rep_X.resize(rep_cap * IN_DIM);
    rep_y.resize(rep_cap);
    val_X.resize(val_hands * static_cast<size_t>(STEPS_PER_HAND) * IN_DIM);
    val_y.resize(val_hands * static_cast<size_t>(STEPS_PER_HAND));
  }

  void run_selfplay(int num_hands, uint32_t seed_base, float eps, float td_lambda, bool use_bootstrap,
                    size_t write_off, size_t cap, std::vector<float>& out_X, std::vector<float>& out_y) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < num_hands; h++) {
      uint32_t rng = seed_base + static_cast<uint32_t>(h) * 137u + 19u;
      int deck[52];
      for (int i = 0; i < 52; i++) deck[i] = i;
      for (int i = 51; i > 0; i--) {
        int j = static_cast<int>(host_rng_next(&rng) % static_cast<uint32_t>(i + 1));
        std::swap(deck[i], deck[j]);
      }
      int init_hr[3];
      float init_hpts = 0.0f;
      for (int i = 0; i < 3; i++) { init_hr[i] = host_card_rank(deck[i]); init_hpts += host_card_pts(deck[i]); }
      int init_tr = host_card_rank(deck[3]);
      float init_tp = host_card_pts(deck[3]);

      int pile_len = 4, pile_top = init_tr;
      float pile_apts = init_hpts + init_tp, pile_vpts = init_tp;
      bool init_cap = false;
      int init_capturer = -1, last_cap = -1;
      float hand_pts[2] = {0.0f, 0.0f};
      int hand_cnt[2] = {0, 0};
      int seen[2][13] = {};
      bool seen_card[2][52] = {};
      seen[0][init_tr] = 1; seen[1][init_tr] = 1;
      seen_card[0][deck[3]] = true; seen_card[1][deck[3]] = true;

      uint8_t ep_p[STEPS_PER_HAND];
      float ep_d[STEPS_PER_HAND];
      float ep_v[STEPS_PER_HAND];
      int ep_len = 0;
      size_t hand_base = write_off + static_cast<size_t>(h) * STEPS_PER_HAND;

      int actor = h & 1, dc = 4;
      for (int deal = 0; deal < 6; deal++) {
        int hands[2][4];
        float bw[2][13];
        for (int p = 0; p < 2; p++) {
          for (int k = 0; k < 4; k++) {
            int c = deck[dc++];
            hands[p][k] = c;
            seen[p][host_card_rank(c)]++;
            seen_card[p][c] = true;
          }
          for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
        }
        int rem_deck = 52 - dc;
        for (int ply = 0; ply < 8; ply++) {
          int opp = 1 - actor;
          int ah = 4 - (ply / 2), oh = 4 - ((ply + 1) / 2);
          int un[13], up = 0;
          for (int r = 0; r < 13; r++) { un[r] = std::max(0, 4 - seen[actor][r]); up += un[r]; }
          float okpts = (init_cap && init_capturer == opp) ? (hand_pts[opp] - init_hpts + 0.75f) : hand_pts[opp];
          int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);
          bool d10u = !seen_card[actor][DIAMOND_10_ID];
          bool c2u = !seen_card[actor][CLUB_2_ID];

          int valid_slots[4], nv = 0, best_slot = -1;
          float best_val = -1e30f, feat[IN_DIM];

          if (use_bootstrap) {
            for (int s = 0; s < 4; s++) if (hands[actor][s] < EMPTY_CARD) valid_slots[nv++] = s;
            best_slot = (nv == 1) ? valid_slots[0]
                : choose_2ply_cpu(hands[actor], ah, oh, pile_len, pile_top, pile_vpts, !init_cap,
                                  hand_pts[actor], okpts, hand_cnt[actor], hand_cnt[opp], lcr,
                                  rem_deck, 0, 0.0f, 0.0f, false, un, up, bw[actor]);
            best_val = 0.0f;
          } else {
            for (int s = 0; s < 4; s++) {
              if (hands[actor][s] >= EMPTY_CARD) continue;
              valid_slots[nv++] = s;
              build_features_cpu(rem_deck, hands[actor], ah, oh, s, hand_pts[actor], okpts,
                                 0.0f, 0.0f, 0, hand_cnt[actor], hand_cnt[opp], lcr,
                                 pile_len, pile_top, pile_vpts, !init_cap, un, bw[actor], d10u, c2u, feat);
              float qv = w.predict(feat, true);
              if (best_slot < 0 || qv > best_val) { best_val = qv; best_slot = s; }
            }
          }

          int chosen = best_slot;
          if (nv > 1 && eps > 0.0f && host_rng_f(&rng) < eps) {
            chosen = valid_slots[host_rng_next(&rng) % static_cast<uint32_t>(nv)];
          }
          if (nv >= 2 && ep_len < STEPS_PER_HAND) {
            build_features_cpu(rem_deck, hands[actor], ah, oh, chosen, hand_pts[actor], okpts,
                               0.0f, 0.0f, 0, hand_cnt[actor], hand_cnt[opp], lcr,
                               pile_len, pile_top, pile_vpts, !init_cap, un, bw[actor], d10u, c2u, feat);
            size_t dst = (hand_base + static_cast<size_t>(ep_len)) % cap;
            std::memcpy(&out_X[dst * IN_DIM], feat, IN_DIM * sizeof(float));
            ep_p[ep_len] = static_cast<uint8_t>(actor);
            ep_d[ep_len] = hand_pts[actor] - okpts;
            ep_v[ep_len] = best_val;
            ep_len++;
          }

          int pc = hands[actor][chosen], pr = host_card_rank(pc);
          float pp = host_card_pts(pc);
          hands[actor][chosen] = EMPTY_CARD;
          seen[opp][pr]++;
          seen_card[opp][pc] = true;

          int tb = pile_top, lb = pile_len;
          float vb = pile_vpts;
          bool hp = lb > 0, im = hp && pr == tb, ij = pr == RANK_JACK, ic = hp && (im || ij);
          bool is1 = lb == 1, ijp = is1 && im && ij, inp = is1 && im && !ij;
          float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);

          update_belief_cpu(bw[opp], lb, tb, vb, ic, ij, ijp);
          if (ic) {
            if (!init_cap) {
              for (int k = 0; k < 3; k++) { seen[actor][init_hr[k]]++; seen_card[actor][deck[k]] = true; }
              init_cap = true; init_capturer = actor;
            }
            hand_pts[actor] += pile_apts + pp + pb;
            hand_cnt[actor] += lb + 1;
            last_cap = actor;
            pile_len = 0; pile_apts = 0.0f; pile_vpts = 0.0f; pile_top = EMPTY_RANK;
          } else {
            pile_len = lb + 1; pile_apts += pp; pile_vpts += pp; pile_top = pr;
          }
          actor = opp;
        }
      }
      if (pile_len > 0 && last_cap >= 0) { hand_pts[last_cap] += pile_apts; hand_cnt[last_cap] += pile_len; }
      if (hand_cnt[0] > hand_cnt[1]) hand_pts[0] += 3.0f;
      else if (hand_cnt[1] > hand_cnt[0]) hand_pts[1] += 3.0f;

      float final_diff0 = hand_pts[0] - hand_pts[1];
      float lam = use_bootstrap ? 1.0f : host_clampf(td_lambda, 0.0f, 1.0f);
      float next_d[2] = {final_diff0, -final_diff0}, next_g[2] = {0.0f, 0.0f}, next_v[2] = {0.0f, 0.0f};
      bool has_next[2] = {false, false};
      for (int i = ep_len - 1; i >= 0; i--) {
        int p = ep_p[i];
        float g = !has_next[p] ? (next_d[p] - ep_d[i])
                               : ((next_d[p] - ep_d[i]) + (1.0f - lam) * next_v[p] + lam * next_g[p]);
        next_d[p] = ep_d[i]; next_g[p] = g; next_v[p] = ep_v[i]; has_next[p] = true;
        size_t dst = (hand_base + static_cast<size_t>(i)) % cap;
        out_y[dst] = host_clampf(g, -26.0f, 26.0f);
      }
    }
  }

  void compute_batch_grads(
      const float* X, const float* Y, const uint32_t* perm, size_t off, int B, float huber,
      std::vector<float>& gw1, std::vector<float>& gb1,
      std::vector<float>& gw2, std::vector<float>& gb2,
      std::vector<float>& gw3, std::vector<float>& gb3,
      std::vector<float>& gw4, std::vector<float>& gb4) const {
    gw1.assign(W1_SZ, 0.0f); gb1.assign(B1_SZ, 0.0f);
    gw2.assign(W2_SZ, 0.0f); gb2.assign(B2_SZ, 0.0f);
    gw3.assign(W3_SZ, 0.0f); gb3.assign(B3_SZ, 0.0f);
    gw4.assign(W4_SZ, 0.0f); gb4.assign(B4_SZ, 0.0f);

    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    std::vector<std::vector<float>> tw1(nt, std::vector<float>(W1_SZ, 0.0f));
    std::vector<std::vector<float>> tb1(nt, std::vector<float>(B1_SZ, 0.0f));
    std::vector<std::vector<float>> tw2(nt, std::vector<float>(W2_SZ, 0.0f));
    std::vector<std::vector<float>> tb2(nt, std::vector<float>(B2_SZ, 0.0f));
    std::vector<std::vector<float>> tw3(nt, std::vector<float>(W3_SZ, 0.0f));
    std::vector<std::vector<float>> tb3(nt, std::vector<float>(B3_SZ, 0.0f));
    std::vector<std::vector<float>> tw4(nt, std::vector<float>(W4_SZ, 0.0f));
    std::vector<float> tb4(nt, 0.0f);

    const float invB = 1.0f / static_cast<float>(B);

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      float z1[H1_DIM], h1[H1_DIM], z2[H2_DIM], h2[H2_DIM], z3[H3_DIM], h3[H3_DIM];
      float dz3[H3_DIM], dz2[H2_DIM], dz1[H1_DIM];

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int r = 0; r < B; r++) {
        size_t idx = perm ? static_cast<size_t>(perm[off + static_cast<size_t>(r)]) : (off + static_cast<size_t>(r));
        const float* x = &X[idx * IN_DIM];

        for (int i = 0; i < H1_DIM; i++) {
          float s = w.b1[i];
          const float* row = &w.w1[static_cast<size_t>(i) * IN_DIM];
          for (int j = 0; j < IN_DIM; j++) s += row[j] * x[j];
          z1[i] = s; h1[i] = host_silu(s);
        }
        for (int i = 0; i < H2_DIM; i++) {
          float s = w.b2[i];
          const float* row = &w.w2[static_cast<size_t>(i) * H1_DIM];
          for (int j = 0; j < H1_DIM; j++) s += row[j] * h1[j];
          z2[i] = s; h2[i] = host_silu(s);
        }
        float pred = w.b4[0];
        for (int i = 0; i < H3_DIM; i++) {
          float s = w.b3[i];
          const float* row = &w.w3[static_cast<size_t>(i) * H2_DIM];
          for (int j = 0; j < H2_DIM; j++) s += row[j] * h2[j];
          z3[i] = s; h3[i] = host_silu(s);
          pred += w.w4[i] * h3[i];
        }

        float diff = pred - Y[idx];
        float dL = (huber > 0.0f && std::fabs(diff) > huber) ? ((diff > 0.0f) ? huber : -huber) : diff;
        float dOut = dL * invB;

        tb4[tid] += dOut;
        for (int i = 0; i < H3_DIM; i++) {
          tw4[tid][i] += dOut * h3[i];
          dz3[i] = dOut * w.w4[i] * host_silu_deriv(z3[i]);
        }

        std::fill(std::begin(dz2), std::end(dz2), 0.0f);
        for (int i = 0; i < H3_DIM; i++) {
          float d3i = dz3[i];
          tb3[tid][i] += d3i;
          size_t roff = static_cast<size_t>(i) * H2_DIM;
          for (int j = 0; j < H2_DIM; j++) {
            tw3[tid][roff + j] += d3i * h2[j];
            dz2[j] += d3i * w.w3[roff + j];
          }
        }
        for (int j = 0; j < H2_DIM; j++) dz2[j] *= host_silu_deriv(z2[j]);

        std::fill(std::begin(dz1), std::end(dz1), 0.0f);
        for (int i = 0; i < H2_DIM; i++) {
          float d2i = dz2[i];
          tb2[tid][i] += d2i;
          size_t roff = static_cast<size_t>(i) * H1_DIM;
          for (int j = 0; j < H1_DIM; j++) {
            tw2[tid][roff + j] += d2i * h1[j];
            dz1[j] += d2i * w.w2[roff + j];
          }
        }
        for (int j = 0; j < H1_DIM; j++) dz1[j] *= host_silu_deriv(z1[j]);

        for (int i = 0; i < H1_DIM; i++) {
          float d1i = dz1[i];
          tb1[tid][i] += d1i;
          size_t roff = static_cast<size_t>(i) * IN_DIM;
          for (int j = 0; j < IN_DIM; j++) tw1[tid][roff + j] += d1i * x[j];
        }
      }
    }

    for (int t = 0; t < nt; t++) {
      for (size_t i = 0; i < W1_SZ; i++) gw1[i] += tw1[t][i];
      for (size_t i = 0; i < B1_SZ; i++) gb1[i] += tb1[t][i];
      for (size_t i = 0; i < W2_SZ; i++) gw2[i] += tw2[t][i];
      for (size_t i = 0; i < B2_SZ; i++) gb2[i] += tb2[t][i];
      for (size_t i = 0; i < W3_SZ; i++) gw3[i] += tw3[t][i];
      for (size_t i = 0; i < B3_SZ; i++) gb3[i] += tb3[t][i];
      for (size_t i = 0; i < W4_SZ; i++) gw4[i] += tw4[t][i];
      gb4[0] += tb4[t];
    }
  }

  void train_epoch(const std::vector<uint32_t>& perm, int batch_size, float lr, float wd, float huber) {
    std::vector<float> gw1, gb1, gw2, gb2, gw3, gb3, gw4, gb4;
    auto adam = [](std::vector<float>& p, const std::vector<float>& g,
                   std::vector<float>& m, std::vector<float>& v,
                   float lrv, float wdv, float b1c, float b2c) {
      for (size_t i = 0; i < p.size(); i++) {
        float gi = host_clampf(g[i], -5.0f, 5.0f) + wdv * p[i];
        m[i] = 0.9f * m[i] + 0.1f * gi;
        v[i] = 0.999f * v[i] + 0.001f * gi * gi;
        p[i] -= (lrv * (m[i] / b1c)) / (std::sqrt(v[i] / b2c) + 1e-8f);
      }
    };

    for (size_t off = 0; off < perm.size(); off += static_cast<size_t>(batch_size)) {
      int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(batch_size), perm.size() - off));
      adam_step++;
      float b1c = static_cast<float>(1.0 - std::pow(0.9, adam_step));
      float b2c = static_cast<float>(1.0 - std::pow(0.999, adam_step));

      compute_batch_grads(rep_X.data(), rep_y.data(), perm.data(), off, B, huber,
                          gw1, gb1, gw2, gb2, gw3, gb3, gw4, gb4);

      adam(w.w1, gw1, mw1, vw1, lr, wd, b1c, b2c);
      adam(w.b1, gb1, mb1, vb1, lr, 0.0f, b1c, b2c);
      adam(w.w2, gw2, mw2, vw2, lr, wd, b1c, b2c);
      adam(w.b2, gb2, mb2, vb2, lr, 0.0f, b1c, b2c);
      adam(w.w3, gw3, mw3, vw3, lr, wd, b1c, b2c);
      adam(w.b3, gb3, mb3, vb3, lr, 0.0f, b1c, b2c);
      adam(w.w4, gw4, mw4, vw4, lr, wd, b1c, b2c);
      adam(w.b4, gb4, mb4, vb4, lr, 0.0f, b1c, b2c);
    }
  }

  double eval_val_rmse() const {
    double sum = 0.0;
    size_t n = val_y.size();
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : sum) schedule(static)
#endif
    for (size_t i = 0; i < n; i++) {
      double e = static_cast<double>(w.predict(&val_X[i * IN_DIM], true)) - static_cast<double>(val_y[i]);
      sum += e * e;
    }
    return std::sqrt(sum / std::max(1.0, static_cast<double>(n)));
  }

  void eval_arena(int num_pairs, uint32_t seed_base, int target_score, double& out_wr, double& out_diff) const {
    int tot = 2 * num_pairs;
    double wsum = 0.0, dsum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : wsum, dsum) schedule(static)
#endif
    for (int gid = 0; gid < tot; gid++) {
      int dmc_seat = gid / num_pairs;
      int pair_idx = gid % num_pairs;
      uint32_t pair_seed = seed_base + static_cast<uint32_t>(pair_idx) * 43u;
      float match_score[2] = {0.0f, 0.0f};
      int hand_starter = static_cast<int>(pair_seed & 1u);

      for (int hi = 0; hi < 24; hi++) {
        if (target_score > 0) {
          float tf = static_cast<float>(target_score);
          if ((match_score[0] >= tf || match_score[1] >= tf) && match_score[0] != match_score[1]) break;
        } else if (hi >= 1) break;

        uint32_t drng = pair_seed * 131u + static_cast<uint32_t>(hi) * 1009u + 17u;
        int deck[52];
        for (int i = 0; i < 52; i++) deck[i] = i;
        for (int i = 51; i > 0; i--) {
          int j = static_cast<int>(host_rng_next(&drng) % static_cast<uint32_t>(i + 1));
          std::swap(deck[i], deck[j]);
        }
        int init_hr[3];
        float init_hpts = 0.0f;
        for (int i = 0; i < 3; i++) { init_hr[i] = host_card_rank(deck[i]); init_hpts += host_card_pts(deck[i]); }
        int init_tr = host_card_rank(deck[3]);
        float init_tp = host_card_pts(deck[3]);
        int pile_len = 4, pile_top = init_tr;
        float pile_apts = init_hpts + init_tp, pile_vpts = init_tp;
        bool init_cap = false;
        int init_capturer = -1, last_cap = -1;
        float hand_pts[2] = {0.0f, 0.0f};
        int hand_cnt[2] = {0, 0};
        int seen[2][13] = {};
        bool seen_card[2][52] = {};
        seen[0][init_tr] = 1; seen[1][init_tr] = 1;
        seen_card[0][deck[3]] = true; seen_card[1][deck[3]] = true;

        int actor = hand_starter, dc = 4;
        for (int deal = 0; deal < 6; deal++) {
          int hands[2][4];
          float bw[2][13];
          for (int p = 0; p < 2; p++) {
            for (int k = 0; k < 4; k++) {
              int c = deck[dc++];
              hands[p][k] = c;
              seen[p][host_card_rank(c)]++;
              seen_card[p][c] = true;
            }
            for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
          }
          int rem_deck = 52 - dc;
          for (int ply = 0; ply < 8; ply++) {
            int opp = 1 - actor;
            int ah = 4 - (ply / 2), oh = 4 - ((ply + 1) / 2);
            int un[13], up = 0;
            for (int r = 0; r < 13; r++) { un[r] = std::max(0, 4 - seen[actor][r]); up += un[r]; }
            float okpts = (init_cap && init_capturer == opp) ? (hand_pts[opp] - init_hpts + 0.75f) : hand_pts[opp];
            int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);
            int chosen = -1;

            if (actor == dmc_seat) {
              bool d10u = !seen_card[actor][DIAMOND_10_ID], c2u = !seen_card[actor][CLUB_2_ID];
              float best_sc = -1e30f, feat[IN_DIM];
              float base_hdiff = hand_pts[actor] - okpts;
              for (int s = 0; s < 4; s++) {
                if (hands[actor][s] >= EMPTY_CARD) continue;
                build_features_cpu(rem_deck, hands[actor], ah, oh, s, hand_pts[actor], okpts,
                                   match_score[actor], match_score[opp], target_score,
                                   hand_cnt[actor], hand_cnt[opp], lcr,
                                   pile_len, pile_top, pile_vpts, !init_cap, un, bw[actor], d10u, c2u, feat);
                float q_rem = w.predict(feat, true);
                float wp = host_match_win_prob(
                    match_score[actor] + hand_pts[actor] + 0.5f * q_rem,
                    match_score[opp] + okpts - 0.5f * q_rem,
                    target_score, rem_deck, (ah - 1) + oh, false);
                float sc = (wp - 0.5f) * 64.0f + 0.35f * (base_hdiff + q_rem);
                if (chosen < 0 || sc > best_sc) { best_sc = sc; chosen = s; }
              }
            } else {
              chosen = choose_2ply_cpu(hands[actor], ah, oh, pile_len, pile_top, pile_vpts, !init_cap,
                                       hand_pts[actor], okpts, hand_cnt[actor], hand_cnt[opp], lcr,
                                       rem_deck, target_score, match_score[actor], match_score[opp], true,
                                       un, up, bw[actor]);
            }

            int pc = hands[actor][chosen], pr = host_card_rank(pc);
            float pp = host_card_pts(pc);
            hands[actor][chosen] = EMPTY_CARD;
            seen[opp][pr]++;
            seen_card[opp][pc] = true;

            int tb = pile_top, lb = pile_len;
            float vb = pile_vpts;
            bool hp = lb > 0, im = hp && pr == tb, ij = pr == RANK_JACK, ic = hp && (im || ij);
            bool is1 = lb == 1, ijp = is1 && im && ij, inp = is1 && im && !ij;
            float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);
            update_belief_cpu(bw[opp], lb, tb, vb, ic, ij, ijp);
            if (ic) {
              if (!init_cap) {
                for (int k = 0; k < 3; k++) { seen[actor][init_hr[k]]++; seen_card[actor][deck[k]] = true; }
                init_cap = true; init_capturer = actor;
              }
              hand_pts[actor] += pile_apts + pp + pb;
              hand_cnt[actor] += lb + 1;
              last_cap = actor;
              pile_len = 0; pile_apts = 0.0f; pile_vpts = 0.0f; pile_top = EMPTY_RANK;
            } else {
              pile_len = lb + 1; pile_apts += pp; pile_vpts += pp; pile_top = pr;
            }
            actor = opp;
          }
        }
        if (pile_len > 0 && last_cap >= 0) { hand_pts[last_cap] += pile_apts; hand_cnt[last_cap] += pile_len; }
        if (hand_cnt[0] > hand_cnt[1]) hand_pts[0] += 3.0f;
        else if (hand_cnt[1] > hand_cnt[0]) hand_pts[1] += 3.0f;
        match_score[0] += hand_pts[0];
        match_score[1] += hand_pts[1];
        hand_starter = 1 - hand_starter;
      }
      float diff = match_score[dmc_seat] - match_score[1 - dmc_seat];
      wsum += (diff > 0.0f) ? 1.0 : ((diff < 0.0f) ? 0.0 : 0.5);
      dsum += static_cast<double>(diff);
    }
    out_wr = wsum / static_cast<double>(tot);
    out_diff = dsum / static_cast<double>(tot);
  }
};

static int run_gradient_self_test() {
  std::cout << "=== Gradient & Math Self-Test (40 -> 256 -> 128 -> 64 -> 1 SiLU/Linear) ===\n";
  CpuDmcTrainer tr;
  DmcWeights init_w;
  init_w.init_random(12345u);
  tr.w = init_w;

  const int B = 32;  // Non-trivial batch covering multiple 16x16 GEMM tiles!
  uint32_t rng = 99991u;
  std::vector<float> X(B * IN_DIM), Y(B);
  for (auto& v : X) v = host_rng_f(&rng) * 2.0f - 1.0f;
  for (auto& v : Y) v = (host_rng_f(&rng) * 2.0f - 1.0f) * 12.0f;

  // Compute numerical finite-difference loss in exact float64 (avoids float32 cancellation in lp - lm)
  auto silu_d = [](double x) -> double {
    if (x >= 0.0) return x / (1.0 + std::exp(-x));
    double ex = std::exp(x);
    return (x * ex) / (1.0 + ex);
  };
  std::vector<double> dw1(init_w.w1.begin(), init_w.w1.end());
  std::vector<double> db1(init_w.b1.begin(), init_w.b1.end());
  std::vector<double> dw2(init_w.w2.begin(), init_w.w2.end());
  std::vector<double> db2(init_w.b2.begin(), init_w.b2.end());
  std::vector<double> dw3(init_w.w3.begin(), init_w.w3.end());
  std::vector<double> db3(init_w.b3.begin(), init_w.b3.end());
  std::vector<double> dw4(init_w.w4.begin(), init_w.w4.end());
  std::vector<double> db4(init_w.b4.begin(), init_w.b4.end());

  auto loss_fn_f64 = [&]() -> double {
    double s = 0.0;
    double h1[H1_DIM], h2[H2_DIM];
    for (int r = 0; r < B; r++) {
      const float* xr = &X[static_cast<size_t>(r) * IN_DIM];
      for (int i = 0; i < H1_DIM; i++) {
        double acc = db1[i];
        size_t off = static_cast<size_t>(i) * IN_DIM;
        for (int j = 0; j < IN_DIM; j++) acc += dw1[off + j] * static_cast<double>(xr[j]);
        h1[i] = silu_d(acc);
      }
      for (int i = 0; i < H2_DIM; i++) {
        double acc = db2[i];
        size_t off = static_cast<size_t>(i) * H1_DIM;
        for (int j = 0; j < H1_DIM; j++) acc += dw2[off + j] * h1[j];
        h2[i] = silu_d(acc);
      }
      double z = db4[0];
      for (int i = 0; i < H3_DIM; i++) {
        double acc = db3[i];
        size_t off = static_cast<size_t>(i) * H2_DIM;
        for (int j = 0; j < H2_DIM; j++) acc += dw3[off + j] * h2[j];
        z += dw4[i] * silu_d(acc);
      }
      double d = z - static_cast<double>(Y[r]);
      s += 0.5 * d * d;
    }
    return s / static_cast<double>(B);
  };

  std::vector<float> gw1, gb1, gw2, gb2, gw3, gb3, gw4, gb4;
  tr.compute_batch_grads(X.data(), Y.data(), nullptr, 0, B, 0.0f, gw1, gb1, gw2, gb2, gw3, gb3, gw4, gb4);

  auto check_vec = [&](const char* name, std::vector<double>& dvec, const std::vector<float>& analytic) -> bool {
    const double eps = 1e-5;
    double max_rel = 0.0;
    int checks = std::min<int>(8, static_cast<int>(dvec.size()));
    for (int k = 0; k < checks; k++) {
      size_t idx = (static_cast<size_t>(k) * dvec.size()) / static_cast<size_t>(checks);
      double orig = dvec[idx];
      dvec[idx] = orig + eps;
      double lp = loss_fn_f64();
      dvec[idx] = orig - eps;
      double lm = loss_fn_f64();
      dvec[idx] = orig;
      double num = (lp - lm) / (2.0 * eps);
      double ana = static_cast<double>(analytic[idx]);
      double rel = std::fabs(num - ana) / std::max(1e-3, std::fabs(num) + std::fabs(ana));
      max_rel = std::max(max_rel, rel);
    }
    std::printf("  [CPU vs f64 FD] %-4s max rel err = %.6f %s\n", name, max_rel, (max_rel < 1e-3 ? "[OK]" : "[FAIL]"));
    return max_rel < 1e-3;
  };

  bool ok = true;
  ok &= check_vec("w1", dw1, gw1);
  ok &= check_vec("b1", db1, gb1);
  ok &= check_vec("w2", dw2, gw2);
  ok &= check_vec("b2", db2, gb2);
  ok &= check_vec("w3", dw3, gw3);
  ok &= check_vec("b3", db3, gb3);
  ok &= check_vec("w4", dw4, gw4);
  ok &= check_vec("b4", db4, gb4);

  // Bonus: Also verify OpenCL GPU tiled GEMM forward/backward kernels vs CPU if GPU exists!
  OpenCLDmcTrainer gpu;
  if (gpu.init_device()) {
    std::cout << "\n=== OpenCL GPU Kernel Parity Check (" << gpu.device_name << ") ===\n";
    if (!gpu.allocate_buffers(init_w, 100, 100, B)) {
      std::cerr << "  [FAIL] GPU buffer allocation failed.\n";
      return 1;
    }
    gpu.api.clEnqueueWriteBuffer(gpu.queue, gpu.d_bX, CL_TRUE, 0, X.size() * sizeof(float), X.data(), 0, nullptr, nullptr);
    gpu.api.clEnqueueWriteBuffer(gpu.queue, gpu.d_bY, CL_TRUE, 0, Y.size() * sizeof(float), Y.data(), 0, nullptr, nullptr);

    cl_int cB = B;
    float invB = 1.0f / static_cast<float>(B);
    float zero_huber = 0.0f;
    size_t g1 = static_cast<size_t>(B);
    size_t g_rh = static_cast<size_t>(H3_DIM + 1) * 256;
    size_t l_rh = 256;

    bool gok = true;
    gok &= gpu.enqueue_linear_fwd(gpu.d_bX, gpu.d_w1, gpu.d_b1, gpu.d_Z1, gpu.d_H1, B, IN_DIM, H1_DIM);
    gok &= gpu.enqueue_linear_fwd(gpu.d_H1, gpu.d_w2, gpu.d_b2, gpu.d_Z2, gpu.d_H2, B, H1_DIM, H2_DIM);
    gok &= gpu.enqueue_linear_fwd(gpu.d_H2, gpu.d_w3, gpu.d_b3, gpu.d_Z3, gpu.d_H3, B, H2_DIM, H3_DIM);

    gpu.api.clSetKernelArg(gpu.k_head_fb, 0, sizeof(cl_mem), &gpu.d_H3);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 1, sizeof(cl_mem), &gpu.d_Z3);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 2, sizeof(cl_mem), &gpu.d_w4);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 3, sizeof(cl_mem), &gpu.d_b4);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 4, sizeof(cl_mem), &gpu.d_bY);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 5, sizeof(cl_int), &cB);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 6, sizeof(float), &invB);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 7, sizeof(float), &zero_huber);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 8, sizeof(cl_mem), &gpu.d_dOut);
    gpu.api.clSetKernelArg(gpu.k_head_fb, 9, sizeof(cl_mem), &gpu.d_dZ3);
    gok &= (gpu.api.clEnqueueNDRangeKernel(gpu.queue, gpu.k_head_fb, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr) == CL_SUCCESS);

    gpu.api.clSetKernelArg(gpu.k_red_head, 0, sizeof(cl_mem), &gpu.d_H3);
    gpu.api.clSetKernelArg(gpu.k_red_head, 1, sizeof(cl_mem), &gpu.d_dOut);
    gpu.api.clSetKernelArg(gpu.k_red_head, 2, sizeof(cl_int), &cB);
    gpu.api.clSetKernelArg(gpu.k_red_head, 3, sizeof(cl_mem), &gpu.g_w4);
    gpu.api.clSetKernelArg(gpu.k_red_head, 4, sizeof(cl_mem), &gpu.g_b4);
    gok &= (gpu.api.clEnqueueNDRangeKernel(gpu.queue, gpu.k_red_head, 1, nullptr, &g_rh, &l_rh, 0, nullptr, nullptr) == CL_SUCCESS);

    gok &= gpu.enqueue_grad_w(gpu.d_dZ3, gpu.d_H2, gpu.g_w3, B, H3_DIM, H2_DIM);
    gok &= gpu.enqueue_red_b(gpu.d_dZ3, B, H3_DIM, gpu.g_b3);
    gok &= gpu.enqueue_bwd_dx(gpu.d_dZ3, gpu.d_w3, gpu.d_Z2, gpu.d_dZ2, B, H3_DIM, H2_DIM);

    gok &= gpu.enqueue_grad_w(gpu.d_dZ2, gpu.d_H1, gpu.g_w2, B, H2_DIM, H1_DIM);
    gok &= gpu.enqueue_red_b(gpu.d_dZ2, B, H2_DIM, gpu.g_b2);
    gok &= gpu.enqueue_bwd_dx(gpu.d_dZ2, gpu.d_w2, gpu.d_Z1, gpu.d_dZ1, B, H2_DIM, H1_DIM);

    gok &= gpu.enqueue_grad_w(gpu.d_dZ1, gpu.d_bX, gpu.g_w1, B, H1_DIM, IN_DIM);
    gok &= gpu.enqueue_red_b(gpu.d_dZ1, B, H1_DIM, gpu.g_b1);
    gok &= (gpu.api.clFinish(gpu.queue) == CL_SUCCESS);

    auto cmp_gpu = [&](const char* name, cl_mem gbuf, const std::vector<float>& cpu_g) -> bool {
      std::vector<float> gg(cpu_g.size());
      gpu.api.clEnqueueReadBuffer(gpu.queue, gbuf, CL_TRUE, 0, gg.size() * sizeof(float), gg.data(), 0, nullptr, nullptr);
      double max_abs = 0.0;
      for (size_t i = 0; i < gg.size(); i++) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(gg[i]) - static_cast<double>(cpu_g[i])));
      }
      std::printf("  [GPU vs CPU]    %-4s max abs err = %.7f %s\n", name, max_abs, (max_abs < 1e-4 ? "[OK]" : "[FAIL]"));
      return max_abs < 1e-4;
    };

    ok &= gok;
    ok &= cmp_gpu("gW1", gpu.g_w1, gw1);
    ok &= cmp_gpu("gb1", gpu.g_b1, gb1);
    ok &= cmp_gpu("gW2", gpu.g_w2, gw2);
    ok &= cmp_gpu("gb2", gpu.g_b2, gb2);
    ok &= cmp_gpu("gW3", gpu.g_w3, gw3);
    ok &= cmp_gpu("gb3", gpu.g_b3, gb3);
    ok &= cmp_gpu("gW4", gpu.g_w4, gw4);
    ok &= cmp_gpu("gb4", gpu.g_b4, gb4);
  } else {
    std::cout << "\n=== OpenCL GPU Bulunamadı ===\n  Sebep: " << gpu.last_error << "\n";
  }
  return ok ? 0 : 1;
}

}  // namespace cpu_backend

// ============================================================================
// 6. Main Driver
// ============================================================================

int main(int argc, char** argv) {
  std::string backend = "opencl";
  int rounds = 12;
  int hands_per_round = 100000;
  int replay_hands_arg = 0;  // 0 = auto (safe VRAM cap, up to 200k hands)
  int val_hands = 16000;
  int arena_pairs = 512;     // 1024 duplicate 101-pt matches/round
  int epochs = 4;
  int batch_size = 4096;
  float base_lr = 0.0012f;
  float wd = 1e-4f;
  float eps_start = 0.25f;
  float eps_end = 0.02f;
  float td_lambda = 0.85f;
  float huber = 0.0f;  // 0 = pure MSE (unbiased expected value!)
  uint32_t seed = 20261226u;
  std::string out_path = "dmc-weights-max.json";
  bool self_test = false;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nv = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--backend") backend = nv();
    else if (a == "--rounds") rounds = std::max(1, std::atoi(nv().c_str()));
    else if (a == "--hands-per-round") hands_per_round = std::max(100, std::atoi(nv().c_str()));
    else if (a == "--replay-hands") replay_hands_arg = std::max(0, std::atoi(nv().c_str()));
    else if (a == "--val-hands") val_hands = std::max(100, std::atoi(nv().c_str()));
    else if (a == "--arena-pairs") arena_pairs = std::max(4, std::atoi(nv().c_str()));
    else if (a == "--epochs") epochs = std::max(1, std::atoi(nv().c_str()));
    else if (a == "--batch") batch_size = std::max(32, std::atoi(nv().c_str()));
    else if (a == "--lr") base_lr = static_cast<float>(std::atof(nv().c_str()));
    else if (a == "--wd") wd = static_cast<float>(std::atof(nv().c_str()));
    else if (a == "--eps-start") eps_start = static_cast<float>(std::atof(nv().c_str()));
    else if (a == "--eps-end") eps_end = static_cast<float>(std::atof(nv().c_str()));
    else if (a == "--td-lambda") td_lambda = static_cast<float>(std::atof(nv().c_str()));
    else if (a == "--huber") huber = static_cast<float>(std::atof(nv().c_str()));
    else if (a == "--seed") seed = static_cast<uint32_t>(std::strtoul(nv().c_str(), nullptr, 10));
    else if (a == "--out") out_path = nv();
    else if (a == "--self-test") self_test = true;
  }

  if (self_test) {
    return cpu_backend::run_gradient_self_test();
  }

  OpenCLDmcTrainer gpu;
  bool use_gpu = false;
  if (backend == "opencl" || backend == "auto") {
    use_gpu = gpu.init_device();
    if (!use_gpu && backend == "opencl") {
      std::cerr << "[!] OpenCL GPU başlatılamadı (" << gpu.last_error << "); OpenMP CPU moduna düşülüyor...\n";
    }
  }

  size_t desired_replay_hands = (replay_hands_arg > 0)
      ? static_cast<size_t>(replay_hands_arg)
      : std::min<size_t>(static_cast<size_t>(rounds) * static_cast<size_t>(hands_per_round), 200000);
  desired_replay_hands = std::max<size_t>(desired_replay_hands, static_cast<size_t>(hands_per_round));

  if (use_gpu) {
    size_t safe_max = gpu.max_safe_replay_hands();
    if (desired_replay_hands > safe_max) {
      std::cout << "[OpenCL] VRAM/MaxAlloc sınırına göre Replay Buffer "
                << safe_max << " ele (" << (safe_max * STEPS_PER_HAND) << " örnek) ayarlandı.\n";
      desired_replay_hands = safe_max;
      if (static_cast<size_t>(hands_per_round) > safe_max) {
        hands_per_round = static_cast<int>(safe_max);
        std::cout << "[OpenCL] hands-per-round VRAM sınırına göre " << hands_per_round << " yapıldı.\n";
      }
    }
  }

  int cpu_threads = 1;
#ifdef _OPENMP
  cpu_threads = omp_get_max_threads();
#endif

  std::string dev_desc = use_gpu
      ? ("OpenCL GPU: " + gpu.device_name + " (" + std::to_string(gpu.compute_units) + " CU, " +
         std::to_string(gpu.global_mem_bytes / (1024ULL * 1024ULL)) + " MB VRAM)")
      : ("OpenMP CPU (" + std::to_string(cpu_threads) + " thread)");

  std::cout << "==========================================================================\n";
  std::cout << " Pişti AI — Max-Power DMC Q(s, a) OpenCL GPU Eğiticisi (0 MB İndirme)\n";
  std::cout << "==========================================================================\n";
  std::cout << " Mimari         : " << IN_DIM << " -> " << H1_DIM << " -> " << H2_DIM
            << " -> " << H3_DIM << " -> 1 (SiLU + Lineer Çıkış, 51.713 param)\n";
  std::cout << " Cihaz          : " << dev_desc << "\n";
  std::cout << " Toplam Eğitim  : " << rounds << " tur x " << hands_per_round << " el = "
            << (static_cast<long long>(rounds) * hands_per_round) << " el ("
            << (static_cast<long long>(rounds) * hands_per_round * STEPS_PER_HAND) << " örnek)\n";
  std::cout << " Replay Buffer  : " << desired_replay_hands << " el ("
            << (desired_replay_hands * STEPS_PER_HAND) << " örnek VRAM'de)\n";
  std::cout << " Hiperparam     : ε=" << eps_start << "->" << eps_end
            << " | TD(λ)=" << td_lambda
            << " | Loss=" << (huber > 0.0f ? ("Huber(" + std::to_string(huber) + ")") : "MSE")
            << " | Epoch/Tur=" << epochs << " | Batch=" << batch_size << "\n";
  std::cout << " Doğrulama      : Sabit " << val_hands << " el (Saf MC RMSE) + "
            << (arena_pairs * 2) << " maç Arena (vs 2-Ply Bayesian)\n";
  std::cout << "==========================================================================\n";

  DmcWeights init_w;
  init_w.init_random(seed);

  cpu_backend::CpuDmcTrainer cpu;
  if (use_gpu) {
    if (!gpu.allocate_buffers(init_w, desired_replay_hands, static_cast<size_t>(val_hands), batch_size)) {
      std::cerr << "[!] GPU bellek tahsisi başarısız! --replay-hands değerini küçültün veya --backend cpu kullanın.\n";
      return 1;
    }
  } else {
    cpu.init(init_w, desired_replay_hands, static_cast<size_t>(val_hands));
  }

  // Generate FIXED exact-MC (lambda=1.0, eps=0.0) validation benchmark from strong 2-ply play
  auto tv0 = std::chrono::steady_clock::now();
  if (use_gpu) {
    if (!gpu.run_selfplay_to_buffer(val_hands, seed + 9900001u, 0.0f, 1.0f, 1,
                                    0, static_cast<cl_ulong>(val_hands) * STEPS_PER_HAND,
                                    gpu.d_val_X, gpu.d_val_y)) {
      std::cerr << "[OpenCL Error] Validation kümesi üretilemedi!\n";
      return 1;
    }
  } else {
    cpu.run_selfplay(val_hands, seed + 9900001u, 0.0f, 1.0f, true,
                     0, static_cast<size_t>(val_hands) * STEPS_PER_HAND, cpu.val_X, cpu.val_y);
  }
  double val_gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
  std::printf("Sabit doğrulama kümesi hazır (%.2fs, %d el, saf MC hedefi).\n", val_gen_s, val_hands);
  std::fflush(stdout);

  size_t replay_cap = desired_replay_hands * static_cast<size_t>(STEPS_PER_HAND);
  size_t replay_write_cursor = 0;
  size_t replay_active_size = 0;
  uint32_t shuf_rng = seed ^ 0x51A7F31Du;

  long long total_hands = 0;
  size_t total_transitions = 0;
  int total_epochs = rounds * epochs;
  int global_epoch = 0;

  DmcWeights best_weights = init_w;
  double best_arena_wr = -1.0;
  double best_arena_diff = -1e9;
  double best_val_rmse = 1e9;
  int best_round = 0;

  auto t_start = std::chrono::steady_clock::now();

  for (int r = 1; r <= rounds; r++) {
    // Smooth cosine annealing of epsilon across all rounds: eps_start -> eps_end
    float frac = (rounds <= 1) ? 1.0f : static_cast<float>(r - 1) / static_cast<float>(rounds - 1);
    float eps = eps_end + 0.5f * (eps_start - eps_end) * (1.0f + std::cos(3.1415926535f * frac));
    bool is_bootstrap = (r == 1);
    uint32_t round_seed = seed + static_cast<uint32_t>(r) * 500009u;

    // 1. Self-play directly into GPU/CPU Replay Ring Buffer
    auto tsp0 = std::chrono::steady_clock::now();
    if (use_gpu) {
      if (!gpu.run_selfplay_to_buffer(hands_per_round, round_seed, eps, td_lambda, is_bootstrap ? 1 : 0,
                                      static_cast<cl_ulong>(replay_write_cursor),
                                      static_cast<cl_ulong>(replay_cap),
                                      gpu.d_rep_X, gpu.d_rep_y)) {
        std::cerr << "[OpenCL Error] Self-play kernel başarısız!\n";
        return 1;
      }
    } else {
      cpu.run_selfplay(hands_per_round, round_seed, eps, td_lambda, is_bootstrap,
                       replay_write_cursor, replay_cap, cpu.rep_X, cpu.rep_y);
    }
    double sp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsp0).count();

    size_t added = static_cast<size_t>(hands_per_round) * STEPS_PER_HAND;
    replay_write_cursor = (replay_write_cursor + added) % replay_cap;
    replay_active_size = std::min(replay_cap, replay_active_size + added);
    total_hands += hands_per_round;
    total_transitions += added;

    // 2. Train `epochs` passes over the active Replay Buffer with single-piece global Cosine LR
    auto ttr0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> perm(replay_active_size);
    std::iota(perm.begin(), perm.end(), 0u);

    for (int ep = 1; ep <= epochs; ep++) {
      for (size_t i = perm.size() - 1; i > 0; i--) {
        size_t j = host_rng_next(&shuf_rng) % (i + 1);
        std::swap(perm[i], perm[j]);
      }
      double progress = static_cast<double>(global_epoch) / std::max(1, total_epochs - 1);
      float lr = static_cast<float>(base_lr * (0.08 + 0.92 * 0.5 * (1.0 + std::cos(3.14159265358979 * progress))));
      global_epoch++;

      if (use_gpu) {
        if (!gpu.train_epoch_gpu(perm, batch_size, lr, wd, huber)) {
          std::cerr << "[OpenCL Error] Eğitim kernel başarısız!\n";
          return 1;
        }
      } else {
        cpu.train_epoch(perm, batch_size, lr, wd, huber);
      }
    }
    double tr_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ttr0).count();

    // 3. Evaluate Fixed Validation RMSE + Duplicate 101-pt Arena vs 2-Ply Bayesian
    auto tev0 = std::chrono::steady_clock::now();
    double val_rmse = use_gpu ? gpu.eval_val_rmse_gpu() : cpu.eval_val_rmse();
    double arena_wr = 0.0, arena_diff = 0.0;
    if (use_gpu) {
      if (!gpu.eval_arena_gpu(arena_pairs, 7777001u, 101, arena_wr, arena_diff)) {
        std::cerr << "[OpenCL Error] Arena kernel başarısız!\n";
        return 1;
      }
    } else {
      cpu.eval_arena(arena_pairs, 7777001u, 101, arena_wr, arena_diff);
    }
    double ev_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tev0).count();
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Track Best Checkpoint by Arena WR (tie-break by Avg Match Diff)
    bool is_best = (arena_wr > best_arena_wr + 1e-4) ||
                   (std::fabs(arena_wr - best_arena_wr) <= 1e-4 && arena_diff > best_arena_diff);
    if (is_best) {
      best_arena_wr = arena_wr;
      best_arena_diff = arena_diff;
      best_val_rmse = val_rmse;
      best_round = r;
      if (use_gpu) gpu.download_weights(best_weights);
      else best_weights = cpu.w;
      best_weights.save_json(out_path, total_hands, total_transitions, best_val_rmse, best_arena_wr);
    }

    std::printf(
        "Tur %02d/%02d (%5.1fs | SP %.1fs + Tr %.1fs + Ev %.1fs) | ε=%.3f | Replay=%zu | "
        "Val RMSE=%.3f | Arena vs 2-Ply=%%%.1f (%+.2f)%s\n",
        r, rounds, tot_s, sp_s, tr_s, ev_s, eps, replay_active_size,
        val_rmse, arena_wr * 100.0, arena_diff, is_best ? " ★ BEST" : "");
    std::fflush(stdout);
  }

  std::cout << "\n==========================================================================\n";
  std::printf(" ✓ En iyi model Tur %d/%d kaydedildi: %s\n", best_round, rounds, out_path.c_str());
  std::printf("   Sabit Val RMSE: %.4f | Arena vs 2-Ply: %%%.2f (Ort. Fark %+.2f)\n",
              best_val_rmse, best_arena_wr * 100.0, best_arena_diff);
  std::cout << " Ana projede doğrulayıp uygulamak için:\n";
  std::cout << "   cd .. && npm run apply:dmc-weights -- native-trainer/" << out_path << " --pairs=60 --write\n";
  std::cout << "==========================================================================\n";
  return 0;
}
