// ============================================================================
// Pişti AI — Zero-Download OpenCL GPU (RTX 3050) + OpenMP CPU CMA-ES Trainer
// ============================================================================
//
// Zero external dependencies (0 MB download!). Uses the NVIDIA OpenCL runtime
// already shipped with your NVIDIA Linux driver (`libOpenCL.so.1`) via dlopen,
// with automatic OpenMP multi-core CPU fallback (`--backend cpu`).
//
// Compile (Linux with g++):
//   g++ -O3 -march=native -fopenmp pisti_opencl_cmaes.cpp -ldl -o pisti_opencl_cmaes
//
// Run on NVIDIA RTX 3050 (OpenCL GPU — default):
//   ./pisti_opencl_cmaes --gens 50 --pop 16 --matches-per-opp 256 --holdout-pairs 2048
//
// Run on CPU (all cores via OpenMP):
//   ./pisti_opencl_cmaes --backend cpu --gens 30 --pop 14 --matches-per-opp 128 --holdout-pairs 1024
// ============================================================================

#include <algorithm>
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
// 1. Minimal Khronos OpenCL 1.2 C API Declarations (No CL/cl.h required!)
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
static constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFFULL;
static constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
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

  bool load() {
    const char* candidates[] = {"libOpenCL.so.1", "libOpenCL.so", "libnvidia-opencl.so.1"};
    for (const char* name : candidates) {
      lib = dlopen(name, RTLD_LAZY);
      if (lib) break;
    }
    if (!lib) return false;

#define LOAD_SYM(fn) \
  fn = reinterpret_cast<decltype(fn)>(dlsym(lib, #fn)); \
  if (!fn) return false;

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
    return true;
  }

  ~OpenCLApi() {
    if (lib) dlclose(lib);
  }
};

// ============================================================================
// 2. Embedded OpenCL C 1.2 Kernel (1 GPU Thread = 1 Full 101-pt Pişti Match!)
// ============================================================================

static const char* kOpenCLKernelSource = R"CL(
#define EMPTY_CARD 52
#define EMPTY_RANK 13
#define RANK_ACE 0
#define RANK_JACK 10
#define DIAMOND_10_ID 35
#define CLUB_2_ID 40

inline uint rng_next(__private uint* state) {
  uint a = (*state) + 0x6D2B79F5u;
  *state = a;
  uint t = (a ^ (a >> 15)) * (1u | a);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return t ^ (t >> 14);
}

inline float rng_float(__private uint* state) {
  return (float)(rng_next(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline int card_rank(int c) {
  return (c >= 0 && c < 52) ? (c % 13) : EMPTY_RANK;
}

inline float card_points(int c) {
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
    float my_score,
    float opp_score,
    int target_score,
    int remaining_deck_cards,
    int remaining_hand_plays,
    int is_exact_hand_end) {
  const float HAND_AVG_PTS = 15.5f;
  const float HAND_DIFF_SD = 16.5f;
  float lead = my_score - opp_score;

  if (is_exact_hand_end) {
    if (target_score == 0) {
      return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    }
    float tf = (float)target_score;
    if (my_score >= tf || opp_score >= tf) {
      return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    }
    float d_me = tf - my_score;
    float d_opp = tf - opp_score;
    float min_d = fmin(d_me, d_opp);
    float future_hands = fmax(0.65f, min_d / HAND_AVG_PTS + 0.35f);
    float sigma_match = HAND_DIFF_SD * sqrt(future_hands);
    return normal_cdf(lead / sigma_match);
  }

  float rem_frac = clamp((float)(remaining_deck_cards + remaining_hand_plays) / 48.0f, 0.02f, 1.0f);
  float sigma_in_hand = fmax(1.8f, HAND_DIFF_SD * sqrt(rem_frac));

  if (target_score == 0) {
    return normal_cdf(lead / sigma_in_hand);
  }

  float tf = (float)target_score;
  float exp_rem = rem_frac * 14.5f;
  float dist_to_finish = fmin(tf - (my_score + exp_rem), tf - (opp_score + exp_rem));
  float p_finish = normal_cdf(-dist_to_finish / fmax(2.2f, sigma_in_hand * 0.7f));
  float eq_finish = normal_cdf(lead / sigma_in_hand);

  float extra_hands = fmax(0.65f, fmax(0.0f, dist_to_finish) / HAND_AVG_PTS + 0.35f);
  float sigma_cont = sqrt(sigma_in_hand * sigma_in_hand + extra_hands * HAND_DIFF_SD * HAND_DIFF_SD);
  float eq_cont = normal_cdf(lead / sigma_cont);
  return p_finish * eq_finish + (1.0f - p_finish) * eq_cont;
}

inline float prob_at_least_one(float pool_size, float targets, int draws) {
  if (targets <= 0.0f || draws <= 0 || pool_size <= 0.0f) return 0.0f;
  if ((float)draws >= pool_size) return 1.0f;
  if (targets > pool_size - (float)draws) return 1.0f;
  float p_zero = 1.0f;
  for (int i = 0; i < draws; i++) {
    float num = fmax(0.0f, pool_size - targets - (float)i);
    float den = fmax(1.0f, pool_size - (float)i);
    p_zero *= num / den;
  }
  return clamp(1.0f - p_zero, 0.0f, 1.0f);
}

inline float prob_at_least_one_weighted(
    const __private int* unseen_by_rank,
    const __private float* bayesian_w,
    int target_rank,
    int draws) {
  if (target_rank < 0 || target_rank >= 13 || draws <= 0) return 0.0f;
  int t_cnt = unseen_by_rank[target_rank];
  if (t_cnt <= 0) return 0.0f;

  int n_total = 0;
  float w_total = 0.0f;
  for (int r = 0; r < 13; r++) {
    int c = unseen_by_rank[r];
    n_total += c;
    w_total += (float)c * bayesian_w[r];
  }
  if (n_total <= 0) return 0.0f;
  if (draws >= n_total || t_cnt > n_total - draws) return 1.0f;

  float w_bar = fmax(1e-6f, w_total / (float)n_total);
  float t_eff = fmin((float)n_total, (float)t_cnt * (bayesian_w[target_rank] / w_bar));
  return prob_at_least_one((float)n_total, t_eff, draws);
}

typedef struct {
  float a;
  float jackHoldBonus;
  float oppJackPenalty;
  float oppPistiPenalty;
  float ownPistiOpportunity;
  float oppSingleTakePenalty;
  float oppMultiTakePenalty;
  float ownMultiTakeBonus;
  float cardCountStep;
  float cardMajorityCap;
  float pileCardBonus;
  float lastCapturerBonus;
  float deadCardBonus;
  float pairTrapBonus;
  float pointCardHoldBonus;
  float expectimaxRiskShift;
} AggrProfile;

inline AggrProfile build_profile(const __private float* bw, float eff_aggr) {
  float a = (clamp(eff_aggr, 0.0f, 100.0f) - 50.0f) / 50.0f;
  float jack_d = fmin(1.1f, bw[0] * 0.76f);
  float opp_pisti_d = fmin(0.44f, bw[2] * 0.48f);
  float dead_d = fmin(0.22f, bw[10] * 0.63f);

  AggrProfile p;
  p.a = a;
  p.jackHoldBonus = fmax(0.10f, bw[0] - a * jack_d);
  p.oppJackPenalty = fmax(0.10f, bw[1]);
  p.oppPistiPenalty = fmax(0.20f, bw[2] - a * opp_pisti_d);
  p.ownPistiOpportunity = fmax(0.15f, bw[3] + (a >= 0.0f ? a * 0.42f : a * fmin(0.20f, bw[3] * 0.40f)));
  p.oppSingleTakePenalty = fmax(0.15f, bw[4] - a * 0.15f);
  p.oppMultiTakePenalty = fmax(0.15f, bw[5] - a * 0.14f);
  p.ownMultiTakeBonus = fmax(0.10f, bw[6] + a * 0.22f);
  p.cardCountStep = fmax(0.04f, bw[7] + (a >= 0.0f ? a * 0.10f : a * fmin(0.06f, bw[7] * 0.45f)));
  p.cardMajorityCap = 2.6f + a * 0.55f;
  p.pileCardBonus = fmax(0.04f, bw[8] + a * 0.09f);
  p.lastCapturerBonus = fmax(0.03f, bw[9] + (a >= 0.0f ? a * 0.50f : a * fmin(0.10f, bw[9] * 0.65f)));
  p.deadCardBonus = fmax(0.05f, bw[10] - a * dead_d);
  p.pairTrapBonus = (a > 0.0f) ? a * 0.45f : 0.0f;
  p.pointCardHoldBonus = (a > 0.0f) ? a * 0.32f : 0.0f;
  p.expectimaxRiskShift = a * 0.24f;
  return p;
}

inline float compute_eff_aggr(
    float base_aggr,
    float my_match,
    float opp_match,
    float my_hand_pts,
    float opp_hand_pts,
    int target_score) {
  float my_proj = my_match + my_hand_pts;
  float opp_proj = opp_match + opp_hand_pts;
  float deficit = opp_proj - my_proj;
  if (deficit <= 0.0f) return clamp(base_aggr, 0.0f, 100.0f);

  float raw_boost;
  if (target_score == 0) {
    raw_boost = deficit * 1.5f;
  } else {
    float opp_dist = fmax(0.0f, (float)target_score - opp_proj);
    float urgency = (opp_dist <= 30.0f) ? (1.0f + ((30.0f - opp_dist) / 30.0f) * 0.45f) : 1.0f;
    raw_boost = deficit * 0.85f * urgency;
  }
  float boost = clamp(round(raw_boost), 0.0f, 35.0f);
  return clamp(base_aggr + boost, 0.0f, 100.0f);
}

inline float evaluate_leaf(
    float my_pts,
    float opp_pts,
    int my_cnt,
    int opp_cnt,
    int pile_len,
    float pile_vis_pts,
    int pile_is_init,
    int top_rank,
    int last_cap,
    int next_is_opp,
    const __private int* my_hand,
    int skip_slot,
    int my_rem_count,
    int opp_rem_count,
    int remaining_deck,
    int is_exact_end,
    int target_score,
    float jack_pisti_pts,
    float my_match_base,
    float opp_match_base,
    const __private int* unseen_by_rank,
    int unseen_pool,
    const __private float* bayesian_w,
    int use_counting,
    int use_bayesian,
    int use_equity,
    AggrProfile prof) {
  if (is_exact_end) {
    float m_pts = my_pts;
    float o_pts = opp_pts;
    int m_cnt = my_cnt;
    int o_cnt = opp_cnt;
    if (pile_len > 0 && last_cap != -1) {
      float rem_pts = pile_vis_pts + (pile_is_init ? 0.75f : 0.0f);
      if (last_cap == 0) {
        m_pts += rem_pts;
        m_cnt += pile_len;
      } else {
        o_pts += rem_pts;
        o_cnt += pile_len;
      }
    }
    if (m_cnt > o_cnt) m_pts += 3.0f;
    else if (o_cnt > m_cnt) o_pts += 3.0f;
    float raw_diff = m_pts - o_pts;
    if (!use_equity) return raw_diff;
    float eq = compute_match_win_prob(
        my_match_base + m_pts, opp_match_base + o_pts, target_score, 0, 0, 1);
    return (eq - 0.5f) * 64.0f + 0.35f * raw_diff;
  }

  float base_diff = my_pts - opp_pts;
  float score = base_diff;

  if (my_cnt >= 27) score += 3.0f;
  else if (opp_cnt >= 27) score -= 3.0f;
  else {
    score += clamp((float)(my_cnt - opp_cnt) * prof.cardCountStep, -prof.cardMajorityCap, prof.cardMajorityCap);
  }

  if (pile_len > 0 && top_rank < 13) {
    float pile_pts = pile_vis_pts + (pile_is_init ? 0.75f : 0.0f);
    float pile_bonus = (float)pile_len * prof.pileCardBonus;
    int next_hand = next_is_opp ? opp_rem_count : my_rem_count;
    int eff_draws = (next_hand > 0) ? next_hand : 4;

    float match_prob;
    float jack_prob;
    if (use_counting) {
      if (next_is_opp && next_hand > 0 && use_bayesian) {
        match_prob = prob_at_least_one_weighted(unseen_by_rank, bayesian_w, top_rank, eff_draws);
        jack_prob = prob_at_least_one_weighted(unseen_by_rank, bayesian_w, RANK_JACK, eff_draws);
      } else {
        float pool = fmax((float)eff_draws, (float)unseen_pool);
        match_prob = prob_at_least_one(pool, (float)unseen_by_rank[top_rank], eff_draws);
        jack_prob = prob_at_least_one(pool, (float)unseen_by_rank[RANK_JACK], eff_draws);
      }
    } else {
      match_prob = fmin(0.65f, (3.0f / 44.0f) * (float)eff_draws);
      jack_prob = fmin(0.65f, (4.0f / 44.0f) * (float)eff_draws);
    }

    if (pile_len == 1) {
      float pval = (top_rank == RANK_JACK) ? jack_pisti_pts : 10.0f;
      float exp_pisti = match_prob * pval;
      float exp_take = fmin(1.0f, match_prob + jack_prob) * (pile_pts + 0.36f);
      if (next_is_opp) {
        score -= exp_pisti * prof.oppPistiPenalty + exp_take * prof.oppSingleTakePenalty;
      } else {
        score += exp_pisti * prof.ownPistiOpportunity + exp_take * prof.ownMultiTakeBonus;
      }
    } else {
      float take_prob = fmin(1.0f, match_prob + jack_prob * 0.85f);
      float p_val = pile_pts + pile_bonus;
      if (next_is_opp) score -= take_prob * p_val * prof.oppMultiTakePenalty;
      else score += take_prob * p_val * prof.ownMultiTakeBonus;
    }
  }

  // Hand quality for remaining cards
  int has_pair = 0;
  for (int i = 0; i < 4; i++) {
    if (i == skip_slot) continue;
    int c = my_hand[i];
    if (c >= EMPTY_CARD) continue;
    int r = card_rank(c);
    if (r == RANK_JACK) {
      score += prof.jackHoldBonus;
    } else {
      if (use_counting && unseen_by_rank[r] == 0) score += prof.deadCardBonus;
      if (prof.pointCardHoldBonus > 0.0f) {
        float pts = card_points(c);
        if (pts > 0.0f) score += pts * prof.pointCardHoldBonus;
      }
      if (prof.pairTrapBonus > 0.0f && !has_pair) {
        for (int j = i + 1; j < 4; j++) {
          if (j == skip_slot) continue;
          int c2 = my_hand[j];
          if (c2 < EMPTY_CARD && card_rank(c2) == r) {
            has_pair = 1;
            break;
          }
        }
      }
    }
  }
  if (has_pair) score += prof.pairTrapBonus;

  float opp_exp_jacks = use_counting
      ? ((float)unseen_by_rank[RANK_JACK] / fmax(1.0f, (float)unseen_pool)) * (float)opp_rem_count
      : (4.0f / 44.0f) * (float)opp_rem_count;
  score -= opp_exp_jacks * prof.oppJackPenalty;

  if (last_cap == 0) score += prof.lastCapturerBonus;
  else if (last_cap == 1) score -= prof.lastCapturerBonus;

  if (!use_equity) return score;

  float extra_h = score - base_diff;
  float eq = compute_match_win_prob(
      my_match_base + my_pts + 0.5f * extra_h,
      opp_match_base + opp_pts - 0.5f * extra_h,
      target_score,
      remaining_deck,
      my_rem_count + opp_rem_count,
      0);
  return (eq - 0.5f) * 64.0f + 0.35f * score;
}

inline int choose_action_2ply(
    const __private int* my_hand,
    int my_hand_size,
    int opp_hand_size,
    int pile_len,
    int pile_top_rank,
    float pile_vis_pts,
    int pile_is_init,
    float my_known_pts,
    float opp_known_pts,
    int my_cnt,
    int opp_cnt,
    int last_cap_rel,
    int remaining_deck,
    int is_final_deal,
    int target_score,
    float jack_pisti_pts,
    float my_match_base,
    float opp_match_base,
    const __private int* unseen_by_rank,
    int unseen_pool,
    const __private float* bayesian_w,
    const __private float* base_w,
    float base_aggr,
    int mode,
    __private uint* rng) {
  int use_counting = (mode >= 1) ? 1 : 0;
  int use_bayesian = (mode >= 2) ? 1 : 0;
  int use_equity = (mode >= 1) ? 1 : 0;
  int is_beginner = (mode == 0) ? 1 : 0;

  float eff_aggr = compute_eff_aggr(
      base_aggr, my_match_base, opp_match_base, my_known_pts, opp_known_pts, target_score);
  AggrProfile prof = build_profile(base_w, eff_aggr);

  int best_slot = -1;
  float best_score = -1e30f;

  int my_rem_count = (my_hand_size > 0) ? (my_hand_size - 1) : 0;
  int opp_rem_after = (opp_hand_size > 0) ? (opp_hand_size - 1) : 0;
  int is_exact_end = (is_final_deal && my_rem_count == 0 && opp_rem_after == 0) ? 1 : 0;
  int next_is_opp = (opp_hand_size == 0) ? 1 : 0;

  for (int slot = 0; slot < 4; slot++) {
    int c = my_hand[slot];
    if (c >= EMPTY_CARD) continue;
    int cr = card_rank(c);
    float cp = card_points(c);

    int has_pile = (pile_len > 0) ? 1 : 0;
    int is_match = (has_pile && cr == pile_top_rank) ? 1 : 0;
    int is_jack = (cr == RANK_JACK) ? 1 : 0;
    int is_cap = (has_pile && (is_match || is_jack)) ? 1 : 0;
    int is_single = (pile_len == 1) ? 1 : 0;
    int is_jp = (is_single && is_match && is_jack && jack_pisti_pts > 0.0f) ? 1 : 0;
    int is_np = (is_single && is_match && !is_jack) ? 1 : 0;
    float p_bonus = is_jp ? jack_pisti_pts : (is_np ? 10.0f : 0.0f);

    float p1_my_pts = my_known_pts;
    int p1_my_cnt = my_cnt;
    int p1_pile_len;
    float p1_pile_vpts;
    int p1_pile_init;
    int p1_top_rank;
    int p1_last_cap = last_cap_rel;

    if (is_cap) {
      p1_my_pts += pile_vis_pts + (pile_is_init ? 0.75f : 0.0f) + cp + p_bonus;
      p1_my_cnt += pile_len + 1;
      p1_pile_len = 0;
      p1_pile_vpts = 0.0f;
      p1_pile_init = 0;
      p1_top_rank = EMPTY_RANK;
      p1_last_cap = 0;
    } else {
      p1_pile_len = pile_len + 1;
      p1_pile_vpts = pile_vis_pts + cp;
      p1_pile_init = pile_is_init;
      p1_top_rank = cr;
    }

    // Ply 2: Opponent 3-branch chance node
    float p_match = 0.0f;
    float p_jack_only = 0.0f;
    float p_miss = 1.0f;

    if (opp_hand_size > 0 && p1_pile_len > 0 && p1_top_rank < 13) {
      float pm_raw, pj_raw;
      if (use_counting) {
        if (use_bayesian) {
          pm_raw = prob_at_least_one_weighted(unseen_by_rank, bayesian_w, p1_top_rank, opp_hand_size);
          pj_raw = prob_at_least_one_weighted(unseen_by_rank, bayesian_w, RANK_JACK, opp_hand_size);
        } else {
          float pool = fmax((float)opp_hand_size, (float)unseen_pool);
          pm_raw = prob_at_least_one(pool, (float)unseen_by_rank[p1_top_rank], opp_hand_size);
          pj_raw = prob_at_least_one(pool, (float)unseen_by_rank[RANK_JACK], opp_hand_size);
        }
      } else {
        pm_raw = fmin(0.65f, (3.0f / 44.0f) * (float)opp_hand_size);
        pj_raw = fmin(0.65f, (4.0f / 44.0f) * (float)opp_hand_size);
      }
      p_match = pm_raw;
      p_jack_only = (p1_top_rank != RANK_JACK) ? (1.0f - p_match) * pj_raw : 0.0f;
      p_miss = fmax(0.0f, 1.0f - p_match - p_jack_only);
    }

    float expected = 0.0f;
    float best_b = -1e30f;
    float worst_b = 1e30f;
    int active_branches = 0;

    float p1_pile_exp = p1_pile_vpts + (p1_pile_init ? 0.75f : 0.0f);

    if (p_match > 0.001f) {
      float m_c_pts = (p1_top_rank == RANK_ACE || p1_top_rank == RANK_JACK) ? 1.0f : 0.0f;
      float opp_pb = (p1_pile_len == 1) ? ((p1_top_rank == RANK_JACK) ? jack_pisti_pts : 10.0f) : 0.0f;
      float v = evaluate_leaf(
          p1_my_pts, opp_known_pts + p1_pile_exp + m_c_pts + opp_pb,
          p1_my_cnt, opp_cnt + p1_pile_len + 1,
          0, 0.0f, 0, EMPTY_RANK, 1, next_is_opp,
          my_hand, slot, my_rem_count, opp_rem_after,
          remaining_deck, is_exact_end, target_score, jack_pisti_pts,
          my_match_base, opp_match_base, unseen_by_rank, unseen_pool, bayesian_w,
          use_counting, use_bayesian, use_equity, prof);
      expected += p_match * v;
      if (v > best_b) best_b = v;
      if (v < worst_b) worst_b = v;
      active_branches++;
    }

    if (p_jack_only > 0.001f) {
      float v = evaluate_leaf(
          p1_my_pts, opp_known_pts + p1_pile_exp + 1.0f,
          p1_my_cnt, opp_cnt + p1_pile_len + 1,
          0, 0.0f, 0, EMPTY_RANK, 1, next_is_opp,
          my_hand, slot, my_rem_count, opp_rem_after,
          remaining_deck, is_exact_end, target_score, jack_pisti_pts,
          my_match_base, opp_match_base, unseen_by_rank, unseen_pool, bayesian_w,
          use_counting, use_bayesian, use_equity, prof);
      expected += p_jack_only * v;
      if (v > best_b) best_b = v;
      if (v < worst_b) worst_b = v;
      active_branches++;
    }

    if (p_miss > 0.001f) {
      int b2_len = (opp_hand_size > 0) ? (p1_pile_len + 1) : p1_pile_len;
      int b2_top = (opp_hand_size > 0) ? ((p1_top_rank == 5) ? 7 : 5) : p1_top_rank;
      float v = evaluate_leaf(
          p1_my_pts, opp_known_pts,
          p1_my_cnt, opp_cnt,
          b2_len, p1_pile_vpts, p1_pile_init, b2_top, p1_last_cap, next_is_opp,
          my_hand, slot, my_rem_count, opp_rem_after,
          remaining_deck, is_exact_end, target_score, jack_pisti_pts,
          my_match_base, opp_match_base, unseen_by_rank, unseen_pool, bayesian_w,
          use_counting, use_bayesian, use_equity, prof);
      expected += p_miss * v;
      if (v > best_b) best_b = v;
      if (v < worst_b) worst_b = v;
      active_branches++;
    }

    float sc = expected;
    if (active_branches > 1 && fabs(prof.expectimaxRiskShift) > 0.001f) {
      if (prof.expectimaxRiskShift > 0.0f) sc = expected + prof.expectimaxRiskShift * (best_b - expected);
      else sc = expected - (-prof.expectimaxRiskShift) * (expected - worst_b);
    }

    // Root style bias
    int is_any_pisti = (is_np || is_jp) ? 1 : 0;
    if (is_any_pisti) {
      if (prof.a > 0.0f) sc += prof.a * 0.45f;
    } else if (is_cap) {
      if (is_jack && my_hand_size >= 2) {
        if (pile_len <= 3 && pile_vis_pts <= 1.0f) sc += prof.a * 0.95f;
        else sc += prof.a * 0.35f;
      } else if (prof.a > 0.0f) {
        sc += prof.a * 0.25f;
      }
    }

    if (is_beginner && !is_any_pisti) {
      sc += (rng_float(rng) - 0.5f) * 3.4f;
    }

    if (best_slot < 0 || sc > best_score) {
      best_score = sc;
      best_slot = slot;
    }
  }
  return (best_slot >= 0) ? best_slot : 0;
}

__kernel void simulate_pisti_batch(
    __global const float* cand_weights,
    __global const float* opp_weights,
    int K,
    int cur_pairs,
    uint seed_base,
    int opp_mode,
    float opp_aggr,
    int target_score,
    float jack_pisti_pts,
    __global float* out_diff,
    __global int* out_win) {
  int gid = (int)get_global_id(0);
  int half_b = K * cur_pairs;
  int total_b = 2 * half_b;
  if (gid >= total_b) return;

  int cand_seat = (gid < half_b) ? 0 : 1;
  int rem = (gid < half_b) ? gid : (gid - half_b);
  int cand_idx = rem / cur_pairs;
  int pair_idx = rem % cur_pairs;
  uint match_seed = seed_base + (uint)pair_idx * 37u;

  float pw[2][11];
  float paggr[2];
  int pmode[2];
  for (int i = 0; i < 11; i++) {
    pw[cand_seat][i] = cand_weights[cand_idx * 11 + i];
    pw[1 - cand_seat][i] = opp_weights[i];
  }
  paggr[cand_seat] = 50.0f;
  paggr[1 - cand_seat] = opp_aggr;
  pmode[cand_seat] = 2;
  pmode[1 - cand_seat] = opp_mode;

  float match_score[2] = {0.0f, 0.0f};
  int starter = (int)(match_seed & 1u);
  uint move_rng = match_seed ^ 0x5F3759DFu;

  for (int hand_idx = 0; hand_idx < 24; hand_idx++) {
    // Deterministic Fisher-Yates shuffle (exact CRN across candidates & seats!)
    int deck[52];
    for (int i = 0; i < 52; i++) deck[i] = i;
    uint deck_rng = match_seed * 131u + (uint)hand_idx * 1009u + 17u;
    for (int i = 51; i > 0; i--) {
      int j = (int)(rng_next(&deck_rng) % (uint)(i + 1));
      int tmp = deck[i];
      deck[i] = deck[j];
      deck[j] = tmp;
    }

    int init_hidden_ranks[3];
    float init_hidden_pts = 0.0f;
    for (int i = 0; i < 3; i++) {
      init_hidden_ranks[i] = card_rank(deck[i]);
      init_hidden_pts += card_points(deck[i]);
    }
    int init_top_rank = card_rank(deck[3]);
    float init_top_pts = card_points(deck[3]);

    int pile_len = 4;
    int pile_top_rank = init_top_rank;
    float pile_actual_pts = init_hidden_pts + init_top_pts;
    float pile_vis_pts = init_top_pts;
    int init_captured = 0;
    int init_capturer = -1;

    float hand_pts[2] = {0.0f, 0.0f};
    int hand_cnt[2] = {0, 0};
    int last_cap = -1;

    int seen[2][13];
    for (int p = 0; p < 2; p++) {
      for (int r = 0; r < 13; r++) seen[p][r] = 0;
      seen[p][init_top_rank] = 1;
    }

    int actor = starter;
    int dc = 4;

    for (int deal = 0; deal < 6; deal++) {
      int hands[2][4];
      float bw[2][13];
      for (int p = 0; p < 2; p++) {
        for (int k = 0; k < 4; k++) {
          int card = deck[dc++];
          hands[p][k] = card;
          seen[p][card_rank(card)]++;
        }
        for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
      }

      int rem_deck = 52 - dc;
      int is_final_deal = (rem_deck == 0) ? 1 : 0;

      for (int ply = 0; ply < 8; ply++) {
        int opp = 1 - actor;
        int actor_hsize = 4 - (ply / 2);
        int opp_hsize = 4 - ((ply + 1) / 2);

        int unseen[13];
        int unseen_pool = 0;
        for (int r = 0; r < 13; r++) {
          int u = 4 - seen[actor][r];
          if (u < 0) u = 0;
          unseen[r] = u;
          unseen_pool += u;
        }

        float opp_known_pts = (init_captured && init_capturer == opp)
            ? (hand_pts[opp] - init_hidden_pts + 0.75f)
            : hand_pts[opp];
        int last_cap_rel = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);

        int chosen_slot = choose_action_2ply(
            hands[actor], actor_hsize, opp_hsize,
            pile_len, pile_top_rank, pile_vis_pts, !init_captured,
            hand_pts[actor], opp_known_pts,
            hand_cnt[actor], hand_cnt[opp], last_cap_rel,
            rem_deck, is_final_deal, target_score, jack_pisti_pts,
            match_score[actor], match_score[opp],
            unseen, unseen_pool, bw[actor],
            pw[actor], paggr[actor], pmode[actor], &move_rng);

        int played_card = hands[actor][chosen_slot];
        int played_rank = card_rank(played_card);
        float played_pts = card_points(played_card);
        hands[actor][chosen_slot] = EMPTY_CARD;
        seen[opp][played_rank]++;

        int top_before = pile_top_rank;
        int len_before = pile_len;
        float vpts_before = pile_vis_pts;

        int has_p = (len_before > 0) ? 1 : 0;
        int is_m = (has_p && played_rank == top_before) ? 1 : 0;
        int is_j = (played_rank == RANK_JACK) ? 1 : 0;
        int is_cap = (has_p && (is_m || is_j)) ? 1 : 0;
        int is_single = (len_before == 1) ? 1 : 0;
        int is_jp = (is_single && is_m && is_j && jack_pisti_pts > 0.0f) ? 1 : 0;
        int is_np = (is_single && is_m && !is_j) ? 1 : 0;
        float p_bonus = is_jp ? jack_pisti_pts : (is_np ? 10.0f : 0.0f);

        // Update opponent's Bayesian belief about actor's remaining hand
        if (has_p && top_before < 13) {
          if (!is_cap) {
            if (is_single) {
              if (top_before == RANK_JACK) {
                bw[opp][RANK_JACK] = clamp(bw[opp][RANK_JACK] * (jack_pisti_pts > 0.0f ? 0.02f : 0.12f), 0.015f, 1.0f);
              } else {
                bw[opp][top_before] = clamp(bw[opp][top_before] * 0.03f, 0.015f, 1.0f);
                float jm = (vpts_before >= 3.0f) ? 0.18f : ((vpts_before >= 2.0f) ? 0.28f : ((vpts_before >= 1.0f) ? 0.65f : 0.88f));
                bw[opp][RANK_JACK] = clamp(bw[opp][RANK_JACK] * jm, 0.015f, 1.0f);
              }
            } else {
              float tm = (len_before >= 4 || vpts_before >= 2.0f) ? 0.04f : 0.09f;
              bw[opp][top_before] = clamp(bw[opp][top_before] * tm, 0.015f, 1.0f);
              if (top_before != RANK_JACK) {
                float jm = (vpts_before >= 3.0f || len_before >= 6) ? 0.10f :
                           ((vpts_before >= 2.0f || len_before >= 4) ? 0.22f :
                           ((vpts_before >= 1.0f || len_before >= 3) ? 0.48f : 0.82f));
                bw[opp][RANK_JACK] = clamp(bw[opp][RANK_JACK] * jm, 0.015f, 1.0f);
              }
            }
          } else if (is_j && !is_jp && top_before != RANK_JACK) {
            bw[opp][top_before] = clamp(bw[opp][top_before] * 0.08f, 0.015f, 1.0f);
          }
        }

        if (is_cap) {
          if (!init_captured) {
            for (int k = 0; k < 3; k++) seen[actor][init_hidden_ranks[k]]++;
            init_captured = 1;
            init_capturer = actor;
          }
          hand_pts[actor] += pile_actual_pts + played_pts + p_bonus;
          hand_cnt[actor] += len_before + 1;
          last_cap = actor;
          pile_len = 0;
          pile_actual_pts = 0.0f;
          pile_vis_pts = 0.0f;
          pile_top_rank = EMPTY_RANK;
        } else {
          pile_len = len_before + 1;
          pile_actual_pts += played_pts;
          pile_vis_pts += played_pts;
          pile_top_rank = played_rank;
        }

        actor = opp;
      }
    }

    if (pile_len > 0 && last_cap >= 0) {
      hand_pts[last_cap] += pile_actual_pts;
      hand_cnt[last_cap] += pile_len;
    }
    if (hand_cnt[0] > hand_cnt[1]) hand_pts[0] += 3.0f;
    else if (hand_cnt[1] > hand_cnt[0]) hand_pts[1] += 3.0f;

    match_score[0] += hand_pts[0];
    match_score[1] += hand_pts[1];
    starter = 1 - starter;

    if (target_score == 0) break;
    float tf = (float)target_score;
    if ((match_score[0] >= tf || match_score[1] >= tf) && match_score[0] != match_score[1]) {
      break;
    }
  }

  float diff = match_score[cand_seat] - match_score[1 - cand_seat];
  out_diff[gid] = diff;
  out_win[gid] = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? 0 : 2);
}
)CL";

// ============================================================================
// 3. CPU OpenMP Mirror (Identical Logic for `--backend cpu` Fallback)
// ============================================================================

namespace cpu_sim {

static constexpr int EMPTY_CARD = 52;
static constexpr int EMPTY_RANK = 13;
static constexpr int RANK_ACE = 0;
static constexpr int RANK_JACK = 10;
static constexpr int DIAMOND_10_ID = 35;
static constexpr int CLUB_2_ID = 40;

inline uint32_t rng_next(uint32_t* state) {
  uint32_t a = (*state) + 0x6D2B79F5u;
  *state = a;
  uint32_t t = (a ^ (a >> 15)) * (1u | a);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return t ^ (t >> 14);
}

inline float rng_float(uint32_t* state) {
  return static_cast<float>(rng_next(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline int card_rank(int c) { return (c >= 0 && c < 52) ? (c % 13) : EMPTY_RANK; }

inline float card_points(int c) {
  if (c < 0 || c >= 52) return 0.0f;
  if (c == DIAMOND_10_ID) return 3.0f;
  if (c == CLUB_2_ID) return 2.0f;
  int r = c % 13;
  return (r == RANK_ACE || r == RANK_JACK) ? 1.0f : 0.0f;
}

inline float clampf(float x, float lo, float hi) { return std::max(lo, std::min(hi, x)); }

inline float normal_cdf(float z) { return 0.5f * (1.0f + std::erf(z * 0.7071067811865475f)); }

inline float compute_match_win_prob(float my_score, float opp_score, int target_score,
                                    int remaining_deck_cards, int remaining_hand_plays,
                                    bool is_exact_hand_end) {
  const float HAND_AVG_PTS = 15.5f;
  const float HAND_DIFF_SD = 16.5f;
  float lead = my_score - opp_score;

  if (is_exact_hand_end) {
    if (target_score == 0) return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    float tf = static_cast<float>(target_score);
    if (my_score >= tf || opp_score >= tf) return (lead > 0.0f) ? 1.0f : ((lead < 0.0f) ? 0.0f : 0.5f);
    float min_d = std::min(tf - my_score, tf - opp_score);
    float future_hands = std::max(0.65f, min_d / HAND_AVG_PTS + 0.35f);
    return normal_cdf(lead / (HAND_DIFF_SD * std::sqrt(future_hands)));
  }

  float rem_frac = clampf(static_cast<float>(remaining_deck_cards + remaining_hand_plays) / 48.0f, 0.02f, 1.0f);
  float sigma_in_hand = std::max(1.8f, HAND_DIFF_SD * std::sqrt(rem_frac));
  if (target_score == 0) return normal_cdf(lead / sigma_in_hand);

  float tf = static_cast<float>(target_score);
  float exp_rem = rem_frac * 14.5f;
  float dist_to_finish = std::min(tf - (my_score + exp_rem), tf - (opp_score + exp_rem));
  float p_finish = normal_cdf(-dist_to_finish / std::max(2.2f, sigma_in_hand * 0.7f));
  float eq_finish = normal_cdf(lead / sigma_in_hand);
  float extra_hands = std::max(0.65f, std::max(0.0f, dist_to_finish) / HAND_AVG_PTS + 0.35f);
  float sigma_cont = std::sqrt(sigma_in_hand * sigma_in_hand + extra_hands * HAND_DIFF_SD * HAND_DIFF_SD);
  return p_finish * eq_finish + (1.0f - p_finish) * normal_cdf(lead / sigma_cont);
}

inline float prob_at_least_one(float pool_size, float targets, int draws) {
  if (targets <= 0.0f || draws <= 0 || pool_size <= 0.0f) return 0.0f;
  if (static_cast<float>(draws) >= pool_size || targets > pool_size - static_cast<float>(draws)) return 1.0f;
  float p_zero = 1.0f;
  for (int i = 0; i < draws; i++) {
    p_zero *= std::max(0.0f, pool_size - targets - i) / std::max(1.0f, pool_size - i);
  }
  return clampf(1.0f - p_zero, 0.0f, 1.0f);
}

inline float prob_at_least_one_weighted(const int* unseen, const float* bw, int rank, int draws) {
  if (rank < 0 || rank >= 13 || draws <= 0 || unseen[rank] <= 0) return 0.0f;
  int n_total = 0;
  float w_total = 0.0f;
  for (int r = 0; r < 13; r++) {
    n_total += unseen[r];
    w_total += unseen[r] * bw[r];
  }
  if (n_total <= 0) return 0.0f;
  if (draws >= n_total || unseen[rank] > n_total - draws) return 1.0f;
  float w_bar = std::max(1e-6f, w_total / n_total);
  float t_eff = std::min(static_cast<float>(n_total), unseen[rank] * (bw[rank] / w_bar));
  return prob_at_least_one(static_cast<float>(n_total), t_eff, draws);
}

struct AggrProfile {
  float a, jackHoldBonus, oppJackPenalty, oppPistiPenalty, ownPistiOpportunity;
  float oppSingleTakePenalty, oppMultiTakePenalty, ownMultiTakeBonus;
  float cardCountStep, cardMajorityCap, pileCardBonus, lastCapturerBonus;
  float deadCardBonus, pairTrapBonus, pointCardHoldBonus, expectimaxRiskShift;
};

inline AggrProfile build_profile(const float* bw, float eff_aggr) {
  float a = (clampf(eff_aggr, 0.0f, 100.0f) - 50.0f) / 50.0f;
  AggrProfile p;
  p.a = a;
  p.jackHoldBonus = std::max(0.10f, bw[0] - a * std::min(1.1f, bw[0] * 0.76f));
  p.oppJackPenalty = std::max(0.10f, bw[1]);
  p.oppPistiPenalty = std::max(0.20f, bw[2] - a * std::min(0.44f, bw[2] * 0.48f));
  p.ownPistiOpportunity = std::max(0.15f, bw[3] + (a >= 0.0f ? a * 0.42f : a * std::min(0.20f, bw[3] * 0.40f)));
  p.oppSingleTakePenalty = std::max(0.15f, bw[4] - a * 0.15f);
  p.oppMultiTakePenalty = std::max(0.15f, bw[5] - a * 0.14f);
  p.ownMultiTakeBonus = std::max(0.10f, bw[6] + a * 0.22f);
  p.cardCountStep = std::max(0.04f, bw[7] + (a >= 0.0f ? a * 0.10f : a * std::min(0.06f, bw[7] * 0.45f)));
  p.cardMajorityCap = 2.6f + a * 0.55f;
  p.pileCardBonus = std::max(0.04f, bw[8] + a * 0.09f);
  p.lastCapturerBonus = std::max(0.03f, bw[9] + (a >= 0.0f ? a * 0.50f : a * std::min(0.10f, bw[9] * 0.65f)));
  p.deadCardBonus = std::max(0.05f, bw[10] - a * std::min(0.22f, bw[10] * 0.63f));
  p.pairTrapBonus = (a > 0.0f) ? a * 0.45f : 0.0f;
  p.pointCardHoldBonus = (a > 0.0f) ? a * 0.32f : 0.0f;
  p.expectimaxRiskShift = a * 0.24f;
  return p;
}

inline float compute_eff_aggr(float base_aggr, float my_m, float opp_m, float my_h, float opp_h, int target) {
  float deficit = (opp_m + opp_h) - (my_m + my_h);
  if (deficit <= 0.0f) return clampf(base_aggr, 0.0f, 100.0f);
  float raw_boost = (target == 0)
      ? deficit * 1.5f
      : deficit * 0.85f * ((std::max(0.0f, target - (opp_m + opp_h)) <= 30.0f)
          ? (1.0f + ((30.0f - std::max(0.0f, target - (opp_m + opp_h))) / 30.0f) * 0.45f)
          : 1.0f);
  return clampf(base_aggr + clampf(std::round(raw_boost), 0.0f, 35.0f), 0.0f, 100.0f);
}

inline float evaluate_leaf(
    float my_pts, float opp_pts, int my_cnt, int opp_cnt,
    int pile_len, float pile_vis_pts, bool pile_is_init, int top_rank, int last_cap,
    bool next_is_opp, const int* my_hand, int skip_slot, int my_rem, int opp_rem,
    int rem_deck, bool is_exact_end, int target, float jp_pts,
    float my_mbase, float opp_mbase, const int* unseen, int unseen_pool, const float* bw,
    bool use_cnt, bool use_bayes, bool use_eq, const AggrProfile& prof) {
  if (is_exact_end) {
    float mp = my_pts, op = opp_pts;
    int mc = my_cnt, oc = opp_cnt;
    if (pile_len > 0 && last_cap != -1) {
      float rp = pile_vis_pts + (pile_is_init ? 0.75f : 0.0f);
      if (last_cap == 0) { mp += rp; mc += pile_len; }
      else { op += rp; oc += pile_len; }
    }
    if (mc > oc) mp += 3.0f;
    else if (oc > mc) op += 3.0f;
    float rd = mp - op;
    if (!use_eq) return rd;
    return (compute_match_win_prob(my_mbase + mp, opp_mbase + op, target, 0, 0, true) - 0.5f) * 64.0f + 0.35f * rd;
  }

  float base_diff = my_pts - opp_pts;
  float score = base_diff;
  if (my_cnt >= 27) score += 3.0f;
  else if (opp_cnt >= 27) score -= 3.0f;
  else score += clampf((my_cnt - opp_cnt) * prof.cardCountStep, -prof.cardMajorityCap, prof.cardMajorityCap);

  if (pile_len > 0 && top_rank < 13) {
    float ppts = pile_vis_pts + (pile_is_init ? 0.75f : 0.0f);
    float pbon = pile_len * prof.pileCardBonus;
    int nh = next_is_opp ? opp_rem : my_rem;
    int ed = (nh > 0) ? nh : 4;
    float mp, jp;
    if (use_cnt) {
      if (next_is_opp && nh > 0 && use_bayes) {
        mp = prob_at_least_one_weighted(unseen, bw, top_rank, ed);
        jp = prob_at_least_one_weighted(unseen, bw, RANK_JACK, ed);
      } else {
        float pool = std::max(static_cast<float>(ed), static_cast<float>(unseen_pool));
        mp = prob_at_least_one(pool, static_cast<float>(unseen[top_rank]), ed);
        jp = prob_at_least_one(pool, static_cast<float>(unseen[RANK_JACK]), ed);
      }
    } else {
      mp = std::min(0.65f, (3.0f / 44.0f) * ed);
      jp = std::min(0.65f, (4.0f / 44.0f) * ed);
    }

    if (pile_len == 1) {
      float pv = (top_rank == RANK_JACK) ? jp_pts : 10.0f;
      float ep = mp * pv;
      float et = std::min(1.0f, mp + jp) * (ppts + 0.36f);
      if (next_is_opp) score -= ep * prof.oppPistiPenalty + et * prof.oppSingleTakePenalty;
      else score += ep * prof.ownPistiOpportunity + et * prof.ownMultiTakeBonus;
    } else {
      float tp = std::min(1.0f, mp + jp * 0.85f);
      float pv = ppts + pbon;
      if (next_is_opp) score -= tp * pv * prof.oppMultiTakePenalty;
      else score += tp * pv * prof.ownMultiTakeBonus;
    }
  }

  bool has_pair = false;
  for (int i = 0; i < 4; i++) {
    if (i == skip_slot) continue;
    int c = my_hand[i];
    if (c >= EMPTY_CARD) continue;
    int r = card_rank(c);
    if (r == RANK_JACK) score += prof.jackHoldBonus;
    else {
      if (use_cnt && unseen[r] == 0) score += prof.deadCardBonus;
      if (prof.pointCardHoldBonus > 0.0f) score += card_points(c) * prof.pointCardHoldBonus;
      if (prof.pairTrapBonus > 0.0f && !has_pair) {
        for (int j = i + 1; j < 4; j++) {
          if (j != skip_slot && my_hand[j] < EMPTY_CARD && card_rank(my_hand[j]) == r) {
            has_pair = true;
            break;
          }
        }
      }
    }
  }
  if (has_pair) score += prof.pairTrapBonus;

  float opp_ej = use_cnt ? (static_cast<float>(unseen[RANK_JACK]) / std::max(1, unseen_pool)) * opp_rem : (4.0f / 44.0f) * opp_rem;
  score -= opp_ej * prof.oppJackPenalty;
  if (last_cap == 0) score += prof.lastCapturerBonus;
  else if (last_cap == 1) score -= prof.lastCapturerBonus;

  if (!use_eq) return score;
  float eh = score - base_diff;
  float eq = compute_match_win_prob(my_mbase + my_pts + 0.5f * eh, opp_mbase + opp_pts - 0.5f * eh,
                                    target, rem_deck, my_rem + opp_rem, false);
  return (eq - 0.5f) * 64.0f + 0.35f * score;
}

inline int choose_action_2ply(
    const int* my_hand, int my_hsize, int opp_hsize,
    int pile_len, int pile_top, float pile_vpts, bool pile_init,
    float my_kpts, float opp_kpts, int my_cnt, int opp_cnt, int last_cap_rel,
    int rem_deck, bool is_final, int target, float jp_pts,
    float my_mb, float opp_mb, const int* unseen, int unseen_pool, const float* bw,
    const float* base_w, float base_aggr, int mode, uint32_t* rng) {
  bool use_cnt = mode >= 1, use_bayes = mode >= 2, use_eq = mode >= 1, is_beg = mode == 0;
  AggrProfile prof = build_profile(base_w, compute_eff_aggr(base_aggr, my_mb, opp_mb, my_kpts, opp_kpts, target));

  int best_slot = -1;
  float best_score = -1e30f;
  int my_rem = std::max(0, my_hsize - 1);
  int opp_rem = std::max(0, opp_hsize - 1);
  bool is_exact = is_final && my_rem == 0 && opp_rem == 0;
  bool next_is_opp = (opp_hsize == 0);

  for (int slot = 0; slot < 4; slot++) {
    int c = my_hand[slot];
    if (c >= EMPTY_CARD) continue;
    int cr = card_rank(c);
    float cp = card_points(c);

    bool hp = pile_len > 0;
    bool im = hp && cr == pile_top;
    bool ij = cr == RANK_JACK;
    bool ic = hp && (im || ij);
    bool is1 = pile_len == 1;
    bool ijp = is1 && im && ij && jp_pts > 0.0f;
    bool inp = is1 && im && !ij;
    float pb = ijp ? jp_pts : (inp ? 10.0f : 0.0f);

    float p1_mp = my_kpts;
    int p1_mc = my_cnt, p1_len, p1_top, p1_lc = last_cap_rel;
    float p1_vpts;
    bool p1_init;
    if (ic) {
      p1_mp += pile_vpts + (pile_init ? 0.75f : 0.0f) + cp + pb;
      p1_mc += pile_len + 1;
      p1_len = 0; p1_vpts = 0.0f; p1_init = false; p1_top = EMPTY_RANK; p1_lc = 0;
    } else {
      p1_len = pile_len + 1; p1_vpts = pile_vpts + cp; p1_init = pile_init; p1_top = cr;
    }

    float pm = 0.0f, pjo = 0.0f, pms = 1.0f;
    if (opp_hsize > 0 && p1_len > 0 && p1_top < 13) {
      float pmr, pjr;
      if (use_cnt) {
        if (use_bayes) {
          pmr = prob_at_least_one_weighted(unseen, bw, p1_top, opp_hsize);
          pjr = prob_at_least_one_weighted(unseen, bw, RANK_JACK, opp_hsize);
        } else {
          float pool = std::max(static_cast<float>(opp_hsize), static_cast<float>(unseen_pool));
          pmr = prob_at_least_one(pool, static_cast<float>(unseen[p1_top]), opp_hsize);
          pjr = prob_at_least_one(pool, static_cast<float>(unseen[RANK_JACK]), opp_hsize);
        }
      } else {
        pmr = std::min(0.65f, (3.0f / 44.0f) * opp_hsize);
        pjr = std::min(0.65f, (4.0f / 44.0f) * opp_hsize);
      }
      pm = pmr;
      pjo = (p1_top != RANK_JACK) ? (1.0f - pm) * pjr : 0.0f;
      pms = std::max(0.0f, 1.0f - pm - pjo);
    }

    float exp_s = 0.0f, bb = -1e30f, wb = 1e30f;
    int nb = 0;
    float p1_exp = p1_vpts + (p1_init ? 0.75f : 0.0f);

    if (pm > 0.001f) {
      float mcp = (p1_top == RANK_ACE || p1_top == RANK_JACK) ? 1.0f : 0.0f;
      float opb = (p1_len == 1) ? ((p1_top == RANK_JACK) ? jp_pts : 10.0f) : 0.0f;
      float v = evaluate_leaf(p1_mp, opp_kpts + p1_exp + mcp + opb, p1_mc, opp_cnt + p1_len + 1,
                              0, 0.0f, false, EMPTY_RANK, 1, next_is_opp, my_hand, slot, my_rem, opp_rem,
                              rem_deck, is_exact, target, jp_pts, my_mb, opp_mb, unseen, unseen_pool, bw,
                              use_cnt, use_bayes, use_eq, prof);
      exp_s += pm * v; bb = std::max(bb, v); wb = std::min(wb, v); nb++;
    }
    if (pjo > 0.001f) {
      float v = evaluate_leaf(p1_mp, opp_kpts + p1_exp + 1.0f, p1_mc, opp_cnt + p1_len + 1,
                              0, 0.0f, false, EMPTY_RANK, 1, next_is_opp, my_hand, slot, my_rem, opp_rem,
                              rem_deck, is_exact, target, jp_pts, my_mb, opp_mb, unseen, unseen_pool, bw,
                              use_cnt, use_bayes, use_eq, prof);
      exp_s += pjo * v; bb = std::max(bb, v); wb = std::min(wb, v); nb++;
    }
    if (pms > 0.001f) {
      int b2l = (opp_hsize > 0) ? (p1_len + 1) : p1_len;
      int b2t = (opp_hsize > 0) ? ((p1_top == 5) ? 7 : 5) : p1_top;
      float v = evaluate_leaf(p1_mp, opp_kpts, p1_mc, opp_cnt, b2l, p1_vpts, p1_init, b2t, p1_lc,
                              next_is_opp, my_hand, slot, my_rem, opp_rem, rem_deck, is_exact, target, jp_pts,
                              my_mb, opp_mb, unseen, unseen_pool, bw, use_cnt, use_bayes, use_eq, prof);
      exp_s += pms * v; bb = std::max(bb, v); wb = std::min(wb, v); nb++;
    }

    float sc = exp_s;
    if (nb > 1 && std::fabs(prof.expectimaxRiskShift) > 0.001f) {
      sc = (prof.expectimaxRiskShift > 0.0f)
          ? exp_s + prof.expectimaxRiskShift * (bb - exp_s)
          : exp_s - (-prof.expectimaxRiskShift) * (exp_s - wb);
    }

    bool any_p = inp || ijp;
    if (any_p) { if (prof.a > 0.0f) sc += prof.a * 0.45f; }
    else if (ic) {
      if (ij && my_hsize >= 2) sc += (pile_len <= 3 && pile_vpts <= 1.0f) ? prof.a * 0.95f : prof.a * 0.35f;
      else if (prof.a > 0.0f) sc += prof.a * 0.25f;
    }
    if (is_beg && !any_p) sc += (rng_float(rng) - 0.5f) * 3.4f;

    if (best_slot < 0 || sc > best_score) { best_score = sc; best_slot = slot; }
  }
  return (best_slot >= 0) ? best_slot : 0;
}

void run_batch_cpu(
    const float* cand_weights, const float* opp_weights,
    int K, int cur_pairs, uint32_t seed_base,
    int opp_mode, float opp_aggr, int target_score, float jack_pisti_pts,
    float* out_diff, int* out_win) {
  int half_b = K * cur_pairs;
  int total_b = 2 * half_b;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int gid = 0; gid < total_b; gid++) {
    int cand_seat = (gid < half_b) ? 0 : 1;
    int rem = (gid < half_b) ? gid : (gid - half_b);
    int cand_idx = rem / cur_pairs;
    int pair_idx = rem % cur_pairs;
    uint32_t match_seed = seed_base + static_cast<uint32_t>(pair_idx) * 37u;

    float pw[2][11];
    float paggr[2];
    int pmode[2];
    for (int i = 0; i < 11; i++) {
      pw[cand_seat][i] = cand_weights[cand_idx * 11 + i];
      pw[1 - cand_seat][i] = opp_weights[i];
    }
    paggr[cand_seat] = 50.0f;
    paggr[1 - cand_seat] = opp_aggr;
    pmode[cand_seat] = 2;
    pmode[1 - cand_seat] = opp_mode;

    float match_score[2] = {0.0f, 0.0f};
    int starter = static_cast<int>(match_seed & 1u);
    uint32_t move_rng = match_seed ^ 0x5F3759DFu;

    for (int hand_idx = 0; hand_idx < 24; hand_idx++) {
      int deck[52];
      for (int i = 0; i < 52; i++) deck[i] = i;
      uint32_t deck_rng = match_seed * 131u + static_cast<uint32_t>(hand_idx) * 1009u + 17u;
      for (int i = 51; i > 0; i--) {
        int j = static_cast<int>(rng_next(&deck_rng) % static_cast<uint32_t>(i + 1));
        std::swap(deck[i], deck[j]);
      }

      int init_hr[3];
      float init_hpts = 0.0f;
      for (int i = 0; i < 3; i++) {
        init_hr[i] = card_rank(deck[i]);
        init_hpts += card_points(deck[i]);
      }
      int init_tr = card_rank(deck[3]);
      float init_tp = card_points(deck[3]);

      int pile_len = 4, pile_top = init_tr;
      float pile_apts = init_hpts + init_tp, pile_vpts = init_tp;
      bool init_cap = false;
      int init_capturer = -1, last_cap = -1;
      float hand_pts[2] = {0.0f, 0.0f};
      int hand_cnt[2] = {0, 0};

      int seen[2][13] = {};
      seen[0][init_tr] = 1;
      seen[1][init_tr] = 1;

      int actor = starter, dc = 4;
      for (int deal = 0; deal < 6; deal++) {
        int hands[2][4];
        float bw[2][13];
        for (int p = 0; p < 2; p++) {
          for (int k = 0; k < 4; k++) {
            int c = deck[dc++];
            hands[p][k] = c;
            seen[p][card_rank(c)]++;
          }
          for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
        }
        int rem_deck = 52 - dc;
        bool is_final = (rem_deck == 0);

        for (int ply = 0; ply < 8; ply++) {
          int opp = 1 - actor;
          int ah = 4 - (ply / 2), oh = 4 - ((ply + 1) / 2);
          int unseen[13], upool = 0;
          for (int r = 0; r < 13; r++) {
            int u = std::max(0, 4 - seen[actor][r]);
            unseen[r] = u;
            upool += u;
          }
          float okpts = (init_cap && init_capturer == opp) ? (hand_pts[opp] - init_hpts + 0.75f) : hand_pts[opp];
          int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);

          int slot = choose_action_2ply(hands[actor], ah, oh, pile_len, pile_top, pile_vpts, !init_cap,
                                        hand_pts[actor], okpts, hand_cnt[actor], hand_cnt[opp], lcr,
                                        rem_deck, is_final, target_score, jack_pisti_pts,
                                        match_score[actor], match_score[opp], unseen, upool, bw[actor],
                                        pw[actor], paggr[actor], pmode[actor], &move_rng);

          int pc = hands[actor][slot], pr = card_rank(pc);
          float pp = card_points(pc);
          hands[actor][slot] = EMPTY_CARD;
          seen[opp][pr]++;

          int tb = pile_top, lb = pile_len;
          float vb = pile_vpts;
          bool hp = lb > 0, im = hp && pr == tb, ij = pr == RANK_JACK, ic = hp && (im || ij);
          bool is1 = lb == 1, ijp = is1 && im && ij && jack_pisti_pts > 0.0f, inp = is1 && im && !ij;
          float pb = ijp ? jack_pisti_pts : (inp ? 10.0f : 0.0f);

          if (hp && tb < 13) {
            if (!ic) {
              if (is1) {
                if (tb == RANK_JACK) bw[opp][RANK_JACK] = clampf(bw[opp][RANK_JACK] * (jack_pisti_pts > 0.0f ? 0.02f : 0.12f), 0.015f, 1.0f);
                else {
                  bw[opp][tb] = clampf(bw[opp][tb] * 0.03f, 0.015f, 1.0f);
                  float jm = (vb >= 3.0f) ? 0.18f : ((vb >= 2.0f) ? 0.28f : ((vb >= 1.0f) ? 0.65f : 0.88f));
                  bw[opp][RANK_JACK] = clampf(bw[opp][RANK_JACK] * jm, 0.015f, 1.0f);
                }
              } else {
                bw[opp][tb] = clampf(bw[opp][tb] * ((lb >= 4 || vb >= 2.0f) ? 0.04f : 0.09f), 0.015f, 1.0f);
                if (tb != RANK_JACK) {
                  float jm = (vb >= 3.0f || lb >= 6) ? 0.10f : ((vb >= 2.0f || lb >= 4) ? 0.22f : ((vb >= 1.0f || lb >= 3) ? 0.48f : 0.82f));
                  bw[opp][RANK_JACK] = clampf(bw[opp][RANK_JACK] * jm, 0.015f, 1.0f);
                }
              }
            } else if (ij && !ijp && tb != RANK_JACK) {
              bw[opp][tb] = clampf(bw[opp][tb] * 0.08f, 0.015f, 1.0f);
            }
          }

          if (ic) {
            if (!init_cap) {
              for (int k = 0; k < 3; k++) seen[actor][init_hr[k]]++;
              init_cap = true;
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
      starter = 1 - starter;
      if (target_score == 0) break;
      float tf = static_cast<float>(target_score);
      if ((match_score[0] >= tf || match_score[1] >= tf) && match_score[0] != match_score[1]) break;
    }

    float diff = match_score[cand_seat] - match_score[1 - cand_seat];
    out_diff[gid] = diff;
    out_win[gid] = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? 0 : 2);
  }
}

}  // namespace cpu_sim

// ============================================================================
// 4. OpenCL GPU Runner Wrapper
// ============================================================================

struct OpenCLRunner {
  OpenCLApi api;
  cl_device_id device = nullptr;
  cl_context ctx = nullptr;
  cl_command_queue queue = nullptr;
  cl_program prog = nullptr;
  cl_kernel kernel = nullptr;
  std::string device_name;
  cl_uint compute_units = 0;

  bool init() {
    if (!api.load()) return false;

    cl_uint num_plats = 0;
    if (api.clGetPlatformIDs(0, nullptr, &num_plats) != CL_SUCCESS || num_plats == 0) return false;
    std::vector<cl_platform_id> plats(num_plats);
    api.clGetPlatformIDs(num_plats, plats.data(), nullptr);

    // Search all platforms for a GPU device first (prefers NVIDIA RTX 3050 over CPU ICDs)
    for (auto plat : plats) {
      cl_uint num_devs = 0;
      if (api.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devs) == CL_SUCCESS && num_devs > 0) {
        std::vector<cl_device_id> devs(num_devs);
        api.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, num_devs, devs.data(), nullptr);
        device = devs[0];
        break;
      }
    }
    if (!device) return false;

    char name_buf[256] = {};
    api.clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name_buf), name_buf, nullptr);
    device_name = name_buf;
    api.clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, nullptr);

    cl_int err = 0;
    ctx = api.clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || !ctx) return false;

    queue = api.clCreateCommandQueue(ctx, device, 0, &err);
    if (err != CL_SUCCESS || !queue) return false;

    const char* src = kOpenCLKernelSource;
    size_t len = std::strlen(src);
    prog = api.clCreateProgramWithSource(ctx, 1, &src, &len, &err);
    if (err != CL_SUCCESS || !prog) return false;

    err = api.clBuildProgram(prog, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
      size_t log_sz = 0;
      api.clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
      std::string log(log_sz, '\0');
      api.clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
      std::cerr << "[OpenCL Build Error]\n" << log << "\n";
      return false;
    }

    kernel = api.clCreateKernel(prog, "simulate_pisti_batch", &err);
    return (err == CL_SUCCESS && kernel != nullptr);
  }

  bool run_batch(
      const std::vector<float>& cand_weights,
      const std::vector<float>& opp_weights,
      int K, int cur_pairs, uint32_t seed_base,
      int opp_mode, float opp_aggr, int target_score, float jack_pisti_pts,
      std::vector<float>& out_diff, std::vector<int>& out_win) {
    size_t total_b = static_cast<size_t>(2) * static_cast<size_t>(K) * static_cast<size_t>(cur_pairs);
    out_diff.resize(total_b);
    out_win.resize(total_b);

    cl_int err = 0;
    cl_mem buf_cw = api.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       cand_weights.size() * sizeof(float),
                                       const_cast<float*>(cand_weights.data()), &err);
    if (err != CL_SUCCESS) return false;
    cl_mem buf_ow = api.clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       opp_weights.size() * sizeof(float),
                                       const_cast<float*>(opp_weights.data()), &err);
    if (err != CL_SUCCESS) { api.clReleaseMemObject(buf_cw); return false; }
    cl_mem buf_diff = api.clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, total_b * sizeof(float), nullptr, &err);
    if (err != CL_SUCCESS) { api.clReleaseMemObject(buf_cw); api.clReleaseMemObject(buf_ow); return false; }
    cl_mem buf_win = api.clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, total_b * sizeof(int), nullptr, &err);
    if (err != CL_SUCCESS) {
      api.clReleaseMemObject(buf_cw); api.clReleaseMemObject(buf_ow); api.clReleaseMemObject(buf_diff);
      return false;
    }

    cl_int cK = K, cPairs = cur_pairs, cMode = opp_mode, cTarget = target_score;
    cl_uint cSeed = seed_base;
    api.clSetKernelArg(kernel, 0, sizeof(cl_mem), &buf_cw);
    api.clSetKernelArg(kernel, 1, sizeof(cl_mem), &buf_ow);
    api.clSetKernelArg(kernel, 2, sizeof(cl_int), &cK);
    api.clSetKernelArg(kernel, 3, sizeof(cl_int), &cPairs);
    api.clSetKernelArg(kernel, 4, sizeof(cl_uint), &cSeed);
    api.clSetKernelArg(kernel, 5, sizeof(cl_int), &cMode);
    api.clSetKernelArg(kernel, 6, sizeof(float), &opp_aggr);
    api.clSetKernelArg(kernel, 7, sizeof(cl_int), &cTarget);
    api.clSetKernelArg(kernel, 8, sizeof(float), &jack_pisti_pts);
    api.clSetKernelArg(kernel, 9, sizeof(cl_mem), &buf_diff);
    api.clSetKernelArg(kernel, 10, sizeof(cl_mem), &buf_win);

    size_t gws = total_b;
    err = api.clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
      api.clEnqueueReadBuffer(queue, buf_diff, CL_TRUE, 0, total_b * sizeof(float), out_diff.data(), 0, nullptr, nullptr);
      api.clEnqueueReadBuffer(queue, buf_win, CL_TRUE, 0, total_b * sizeof(int), out_win.data(), 0, nullptr, nullptr);
      api.clFinish(queue);
    }

    api.clReleaseMemObject(buf_cw);
    api.clReleaseMemObject(buf_ow);
    api.clReleaseMemObject(buf_diff);
    api.clReleaseMemObject(buf_win);
    return err == CL_SUCCESS;
  }

  ~OpenCLRunner() {
    if (kernel) api.clReleaseKernel(kernel);
    if (prog) api.clReleaseProgram(prog);
    if (queue) api.clReleaseCommandQueue(queue);
    if (ctx) api.clReleaseContext(ctx);
  }
};

// ============================================================================
// 5. Hansen CMA-ES Optimizer (11-Dim Exact Jacobi Eigendecomposition)
// ============================================================================

struct ParamSpec {
  const char* name;
  double lo;
  double hi;
  double def;
};

static constexpr int DIM = 11;
static constexpr ParamSpec PARAMS[DIM] = {
    {"jackHoldBonus", 0.30, 3.20, 1.45},
    {"oppJackPenalty", 0.30, 3.00, 1.35},
    {"oppPistiPenalty", 0.35, 1.80, 0.92},
    {"ownPistiOpportunity", 0.15, 1.50, 0.55},
    {"oppSingleTakePenalty", 0.20, 1.40, 0.65},
    {"oppMultiTakePenalty", 0.20, 1.50, 0.70},
    {"ownMultiTakeBonus", 0.10, 1.30, 0.45},
    {"cardCountStep", 0.04, 0.35, 0.14},
    {"pileCardBonus", 0.04, 0.45, 0.18},
    {"lastCapturerBonus", 0.02, 0.90, 0.15},
    {"deadCardBonus", 0.05, 1.20, 0.35},
};

struct CmaEs {
  int lam, mu, gen = 0;
  double sigma, mu_eff, cc, cs, c1, cmu, damps, chi_n;
  std::vector<double> mean, weights, pc, ps, D;
  std::vector<std::vector<double>> C, B, inv_sqrt_C;
  uint32_t rng_state;

  CmaEs(const std::vector<double>& init_mean, double init_sigma, int pop, uint32_t seed)
      : lam(pop), mu(pop / 2), sigma(init_sigma), mean(init_mean), rng_state(seed) {
    weights.resize(mu);
    double sw = 0.0;
    for (int i = 0; i < mu; i++) {
      weights[i] = std::log(mu + 0.5) - std::log(i + 1.0);
      sw += weights[i];
    }
    double sw2 = 0.0;
    for (int i = 0; i < mu; i++) {
      weights[i] /= sw;
      sw2 += weights[i] * weights[i];
    }
    mu_eff = 1.0 / sw2;
    double n = DIM;
    cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n);
    cs = (mu_eff + 2.0) / (n + mu_eff + 5.0);
    c1 = 2.0 / ((n + 1.3) * (n + 1.3) + mu_eff);
    cmu = std::min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) * (n + 2.0) + mu_eff));
    damps = 1.0 + 2.0 * std::max(0.0, std::sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + cs;
    chi_n = std::sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));

    pc.assign(DIM, 0.0);
    ps.assign(DIM, 0.0);
    D.assign(DIM, 1.0);
    C.assign(DIM, std::vector<double>(DIM, 0.0));
    B.assign(DIM, std::vector<double>(DIM, 0.0));
    inv_sqrt_C.assign(DIM, std::vector<double>(DIM, 0.0));
    for (int i = 0; i < DIM; i++) {
      C[i][i] = B[i][i] = inv_sqrt_C[i][i] = 1.0;
    }
  }

  double randn() {
    double u1 = std::max(1e-12, static_cast<double>(cpu_sim::rng_float(&rng_state)));
    double u2 = static_cast<double>(cpu_sim::rng_float(&rng_state));
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }

  std::vector<std::vector<double>> ask() {
    std::vector<std::vector<double>> out(lam, std::vector<double>(DIM));
    for (int k = 0; k < lam; k++) {
      double z[DIM];
      for (int i = 0; i < DIM; i++) z[i] = randn();
      for (int i = 0; i < DIM; i++) {
        double s = 0.0;
        for (int j = 0; j < DIM; j++) s += B[i][j] * D[j] * z[j];
        out[k][i] = std::max(0.0, std::min(1.0, mean[i] + sigma * s));
      }
    }
    return out;
  }

  void jacobi_eigen() {
    auto A = C;
    for (int i = 0; i < DIM; i++)
      for (int j = 0; j < DIM; j++) B[i][j] = (i == j) ? 1.0 : 0.0;

    for (int iter = 0; iter < 80 * DIM * DIM; iter++) {
      int p = 0, q = 1;
      double maxv = 0.0;
      for (int i = 0; i < DIM; i++) {
        for (int j = i + 1; j < DIM; j++) {
          double v = std::fabs(A[i][j]);
          if (v > maxv) { maxv = v; p = i; q = j; }
        }
      }
      if (maxv < 1e-12) break;
      double app = A[p][p], aqq = A[q][q], apq = A[p][q];
      double tau = (aqq - app) / (2.0 * apq);
      double t = (tau >= 0.0) ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                              : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
      double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
      A[p][p] = app - t * apq;
      A[q][q] = aqq + t * apq;
      A[p][q] = A[q][p] = 0.0;
      for (int k = 0; k < DIM; k++) {
        if (k == p || k == q) continue;
        double akp = A[k][p], akq = A[k][q];
        A[k][p] = A[p][k] = c * akp - s * akq;
        A[k][q] = A[q][k] = s * akp + c * akq;
      }
      for (int k = 0; k < DIM; k++) {
        double bkp = B[k][p], bkq = B[k][q];
        B[k][p] = c * bkp - s * bkq;
        B[k][q] = s * bkp + c * bkq;
      }
    }
    for (int i = 0; i < DIM; i++) D[i] = std::sqrt(std::max(1e-12, A[i][i]));
    for (int i = 0; i < DIM; i++) {
      for (int j = 0; j <= i; j++) {
        double s = 0.0;
        for (int k = 0; k < DIM; k++) s += (B[i][k] * B[j][k]) / D[k];
        inv_sqrt_C[i][j] = inv_sqrt_C[j][i] = s;
      }
    }
  }

  void tell(const std::vector<std::vector<double>>& cands, const std::vector<double>& fits) {
    gen++;
    std::vector<int> idx(lam);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return fits[a] > fits[b]; });

    auto old_mean = mean;
    std::fill(mean.begin(), mean.end(), 0.0);
    for (int k = 0; k < mu; k++)
      for (int i = 0; i < DIM; i++) mean[i] += weights[k] * cands[idx[k]][i];
    for (int i = 0; i < DIM; i++) mean[i] = std::max(0.0, std::min(1.0, mean[i]));

    double yw[DIM];
    for (int i = 0; i < DIM; i++) yw[i] = (mean[i] - old_mean[i]) / std::max(1e-12, sigma);

    double cs_c = std::sqrt(cs * (2.0 - cs) * mu_eff);
    double ps_norm2 = 0.0;
    for (int i = 0; i < DIM; i++) {
      double s = 0.0;
      for (int j = 0; j < DIM; j++) s += inv_sqrt_C[i][j] * yw[j];
      ps[i] = (1.0 - cs) * ps[i] + cs_c * s;
      ps_norm2 += ps[i] * ps[i];
    }
    double ps_norm = std::sqrt(ps_norm2);
    double hsig = (ps_norm / std::sqrt(1.0 - std::pow(1.0 - cs, 2 * gen)) < (1.4 + 2.0 / (DIM + 1.0)) * chi_n) ? 1.0 : 0.0;

    double cc_c = hsig * std::sqrt(cc * (2.0 - cc) * mu_eff);
    for (int i = 0; i < DIM; i++) pc[i] = (1.0 - cc) * pc[i] + cc_c * yw[i];

    double c1a = c1 * (1.0 - (1.0 - hsig * hsig) * cc * (2.0 - cc));
    for (int i = 0; i < DIM; i++) {
      for (int j = 0; j <= i; j++) {
        double rmu = 0.0;
        for (int k = 0; k < mu; k++) {
          double yi = (cands[idx[k]][i] - old_mean[i]) / std::max(1e-12, sigma);
          double yj = (cands[idx[k]][j] - old_mean[j]) / std::max(1e-12, sigma);
          rmu += weights[k] * yi * yj;
        }
        double val = (1.0 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rmu;
        C[i][j] = C[j][i] = val;
      }
    }
    double exp_arg = std::max(-1.0, std::min(1.0, (cs / damps) * (ps_norm / chi_n - 1.0)));
    sigma = std::max(0.012, std::min(0.45, sigma * std::exp(exp_arg)));
    jacobi_eigen();
  }
};

// ============================================================================
// 6. Main League CMA-ES + Holdout Driver
// ============================================================================

struct LeagueOpp {
  std::string name;
  int mode;
  float aggr;
  double weight;
  int pairs;
  std::vector<float> weights;
};

static std::vector<float> norm_to_phys(const std::vector<double>& u) {
  std::vector<float> w(DIM);
  for (int i = 0; i < DIM; i++) {
    double c = std::max(0.0, std::min(1.0, u[i]));
    w[i] = static_cast<float>(PARAMS[i].lo + c * (PARAMS[i].hi - PARAMS[i].lo));
  }
  return w;
}

static std::string weights_to_json(const std::vector<float>& w) {
  std::ostringstream oss;
  oss << "{\n";
  for (int i = 0; i < DIM; i++) {
    oss << "    \"" << PARAMS[i].name << "\": " << std::fixed << std::setprecision(4) << w[i]
        << (i + 1 < DIM ? ",\n" : "\n");
  }
  oss << "  }";
  return oss.str();
}

static double compute_elo(double wr) {
  double p = std::max(0.005, std::min(0.995, wr));
  return -400.0 * std::log10(1.0 / p - 1.0);
}

int main(int argc, char** argv) {
  std::string backend = "opencl";
  int gens = 50;
  int pop = 16;
  int matches_per_opp = 256;
  int holdout_pairs = 2048;
  int target_score = 101;
  int max_batch = 32768;
  double init_sigma = 0.18;
  std::string out_path = "cmaes-opencl-result.json";

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next_val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--backend") backend = next_val();
    else if (a == "--gens") gens = std::atoi(next_val().c_str());
    else if (a == "--pop") pop = std::atoi(next_val().c_str());
    else if (a == "--matches-per-opp") matches_per_opp = std::atoi(next_val().c_str());
    else if (a == "--holdout-pairs") holdout_pairs = std::atoi(next_val().c_str());
    else if (a == "--target-score") target_score = std::atoi(next_val().c_str());
    else if (a == "--max-batch") max_batch = std::atoi(next_val().c_str());
    else if (a == "--sigma") init_sigma = std::atof(next_val().c_str());
    else if (a == "--out") out_path = next_val();
  }

  OpenCLRunner ocl;
  bool use_gpu = false;
  if (backend == "opencl" || backend == "auto") {
    use_gpu = ocl.init();
    if (!use_gpu && backend == "opencl") {
      std::cerr << "[!] OpenCL GPU başlatılamadı; OpenMP CPU moduna düşülüyor...\n";
    }
  }

  int cpu_threads = 1;
#ifdef _OPENMP
  cpu_threads = omp_get_max_threads();
#endif

  std::string device_desc = use_gpu
      ? ("OpenCL GPU: " + ocl.device_name + " (" + std::to_string(ocl.compute_units) + " CU)")
      : ("OpenMP CPU (" + std::to_string(cpu_threads) + " thread)");

  std::cout << "==========================================================================\n";
  std::cout << " Pişti AI — Zero-Download OpenCL GPU / OpenMP CPU CMA-ES Optimizatörü\n";
  std::cout << "==========================================================================\n";
  std::cout << " Cihaz          : " << device_desc << "\n";
  std::cout << " Nesil / Pop    : " << gens << " nesil x " << pop << " aday\n";
  std::cout << " Aday Başına    : " << (matches_per_opp * 2 * 4) << " eşleştirilmiş " << target_score << "'lik maç / nesil\n";
  std::cout << " Holdout Testi  : " << (holdout_pairs * 2) << " bağımsız görülmemiş maç\n";
  std::cout << "==========================================================================\n";

  std::vector<float> base_w(DIM);
  std::vector<double> init_u(DIM);
  for (int i = 0; i < DIM; i++) {
    base_w[i] = static_cast<float>(PARAMS[i].def);
    init_u[i] = (PARAMS[i].def - PARAMS[i].lo) / (PARAMS[i].hi - PARAMS[i].lo);
  }
  auto champ_w = base_w;

  CmaEs opt(init_u, init_sigma, pop, 20261225u);

  auto eval_pop = [&](const std::vector<std::vector<float>>& cands,
                      const std::vector<LeagueOpp>& league,
                      uint32_t seed_base,
                      std::vector<double>& out_fit,
                      std::vector<double>& out_wr,
                      std::vector<double>& out_avg_diff) {
    int K = static_cast<int>(cands.size());
    std::vector<float> flat_cw(K * DIM);
    for (int k = 0; k < K; k++)
      for (int d = 0; d < DIM; d++) flat_cw[k * DIM + d] = cands[k][d];

    out_fit.assign(K, 0.0);
    std::vector<double> tot_wins(K, 0.0), tot_diff(K, 0.0);
    double tot_matches = 0.0, tot_w = 0.0;

    std::vector<float> buf_diff;
    std::vector<int> buf_win;

    for (size_t oi = 0; oi < league.size(); oi++) {
      const auto& opp = league[oi];
      int chunk_pairs = std::max(1, max_batch / std::max(1, K * 2));
      std::vector<double> ow(K, 0.0), od(K, 0.0);
      int done = 0;

      while (done < opp.pairs) {
        int cp = std::min(chunk_pairs, opp.pairs - done);
        uint32_t sb = seed_base + static_cast<uint32_t>(oi) * 100003u + static_cast<uint32_t>(done) * 37u;
        size_t total_b = static_cast<size_t>(2) * K * cp;
        buf_diff.resize(total_b);
        buf_win.resize(total_b);

        if (use_gpu) {
          if (!ocl.run_batch(flat_cw, opp.weights, K, cp, sb, opp.mode, opp.aggr, target_score, 20.0f, buf_diff, buf_win)) {
            std::cerr << "[OpenCL Error] Kernel yürütme başarısız!\n";
            std::exit(1);
          }
        } else {
          cpu_sim::run_batch_cpu(flat_cw.data(), opp.weights.data(), K, cp, sb,
                                 opp.mode, opp.aggr, target_score, 20.0f, buf_diff.data(), buf_win.data());
        }

        int half_b = K * cp;
        for (int k = 0; k < K; k++) {
          for (int p = 0; p < cp; p++) {
            int i0 = k * cp + p;
            int i1 = half_b + i0;
            ow[k] += (buf_win[i0] == 1 ? 1.0 : (buf_win[i0] == 2 ? 0.5 : 0.0));
            ow[k] += (buf_win[i1] == 1 ? 1.0 : (buf_win[i1] == 2 ? 0.5 : 0.0));
            od[k] += static_cast<double>(buf_diff[i0]) + static_cast<double>(buf_diff[i1]);
          }
        }
        done += cp;
      }

      double om = opp.pairs * 2.0;
      for (int k = 0; k < K; k++) {
        double wr = ow[k] / om;
        double ad = od[k] / om;
        out_fit[k] += opp.weight * (wr + 0.16 * std::tanh(ad / 22.0));
        tot_wins[k] += ow[k];
        tot_diff[k] += od[k];
      }
      tot_matches += om;
      tot_w += opp.weight;
    }

    out_wr.resize(K);
    out_avg_diff.resize(K);
    for (int k = 0; k < K; k++) {
      out_fit[k] /= std::max(1e-9, tot_w);
      out_wr[k] = tot_wins[k] / std::max(1.0, tot_matches);
      out_avg_diff[k] = tot_diff[k] / std::max(1.0, tot_matches);
    }
  };

  auto t_start = std::chrono::steady_clock::now();
  double best_margin = -1e9;
  std::vector<double> best_u = init_u;

  for (int g = 1; g <= gens; g++) {
    auto t_g = std::chrono::steady_clock::now();
    auto samples_u = opt.ask();

    std::vector<std::vector<float>> eval_cands;
    eval_cands.push_back(base_w);
    for (const auto& u : samples_u) eval_cands.push_back(norm_to_phys(u));

    std::vector<LeagueOpp> league = {
        {"champion-bayesian-50", 2, 50.0f, 0.45, matches_per_opp, champ_w},
        {"human-aggressive-85", 1, 85.0f, 0.20, matches_per_opp, base_w},
        {"human-passive-15", 1, 15.0f, 0.20, matches_per_opp, base_w},
        {"human-noisy-beginner", 0, 50.0f, 0.15, std::max(16, matches_per_opp / 2), base_w},
    };

    std::vector<double> fits, wrs, diffs;
    eval_pop(eval_cands, league, 100000u + static_cast<uint32_t>(g) * 1000003u, fits, wrs, diffs);

    double base_fit = fits[0];
    std::vector<double> c_fits(fits.begin() + 1, fits.end());
    opt.tell(samples_u, c_fits);

    int bi = 0;
    for (int i = 1; i < pop; i++) if (c_fits[i] > c_fits[bi]) bi = i;
    double margin = c_fits[bi] - base_fit;
    if (margin > best_margin) { best_margin = margin; best_u = samples_u[bi]; }
    if (g % 8 == 0) champ_w = norm_to_phys(opt.mean);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_g).count();
    long long gen_matches = 0;
    for (const auto& o : league) gen_matches += static_cast<long long>(o.pairs) * 2 * (pop + 1);
    double mps = gen_matches / std::max(1e-6, dt);

    std::printf("Nesil %02d/%d (%5.2fs | %7.0f maç/sn) | σ=%.3f | Taban=%.4f | En İyi=%.4f (%+.4f) | Lig WR=%%%.1f\n",
                g, gens, dt, mps, opt.sigma, base_fit, c_fits[bi], margin, wrs[bi + 1] * 100.0);
    std::fflush(stdout);
  }

  // Independent Out-of-Sample Holdout Validation
  std::cout << "\n=== Bağımsız Holdout Doğrulaması (" << (holdout_pairs * 2) << " görülmemiş "
            << target_score << "'lik maç) ===\n";

  auto mean_w = norm_to_phys(opt.mean);
  auto best_w = norm_to_phys(best_u);
  std::vector<LeagueOpp> h2h = {{"baseline-h2h", 2, 50.0f, 1.0, holdout_pairs, base_w}};
  std::vector<double> hf, hwr, hdiff;
  eval_pop({mean_w, best_w}, h2h, 987654321u, hf, hwr, hdiff);

  double se = std::sqrt(0.25 / (holdout_pairs * 2.0));
  const char* labels[2] = {"CMA-ES Mean", "CMA-ES Best"};
  for (int i = 0; i < 2; i++) {
    std::printf("  %s vs Taban: WR=%%%.2f | Ort. Fark=%+.2f | Elo=%+.1f | z=%+.2f\n",
                labels[i], hwr[i] * 100.0, hdiff[i], compute_elo(hwr[i]), (hwr[i] - 0.5) / se);
  }

  int win_idx = (hwr[0] >= hwr[1]) ? 0 : 1;
  auto winner_w = (win_idx == 0) ? mean_w : best_w;
  std::string winner_label = labels[win_idx];

  std::vector<LeagueOpp> human_holdout = {
      {"human-aggressive-85", 1, 85.0f, 0.34, holdout_pairs / 2, base_w},
      {"human-passive-15", 1, 15.0f, 0.33, holdout_pairs / 2, base_w},
      {"human-noisy-beginner", 0, 50.0f, 0.33, holdout_pairs / 2, base_w},
  };
  std::vector<double> lf, lwr, ldiff;
  eval_pop({base_w, winner_w}, human_holdout, 112233445u, lf, lwr, ldiff);

  std::cout << "\n=== İnsan Arketip Ligi Holdout Karşılaştırması ===\n";
  std::printf("  Taban Ağırlıklar      : WR=%%%.2f | Ort. Fark=%+.2f\n", lwr[0] * 100.0, ldiff[0]);
  std::printf("  Optimize (%s): WR=%%%.2f | Ort. Fark=%+.2f\n", winner_label.c_str(), lwr[1] * 100.0, ldiff[1]);

  double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  std::ofstream ofs(out_path);
  ofs << "{\n"
      << "  \"backend\": \"" << (use_gpu ? "opencl-gpu" : "openmp-cpu") << "\",\n"
      << "  \"device\": \"" << device_desc << "\",\n"
      << "  \"elapsedSeconds\": " << std::fixed << std::setprecision(2) << elapsed << ",\n"
      << "  \"winnerLabel\": \"" << winner_label << "\",\n"
      << "  \"baselineWeights\": " << weights_to_json(base_w) << ",\n"
      << "  \"meanCandidateWeights\": " << weights_to_json(mean_w) << ",\n"
      << "  \"bestOverallWeights\": " << weights_to_json(best_w) << ",\n"
      << "  \"winnerWeights\": " << weights_to_json(winner_w) << ",\n"
      << "  \"holdoutHeadToHead\": {\n"
      << "    \"totalMatches\": " << (holdout_pairs * 2) << ",\n"
      << "    \"winRate\": " << std::setprecision(4) << hwr[win_idx] << ",\n"
      << "    \"avgPointDiff\": " << std::setprecision(3) << hdiff[win_idx] << ",\n"
      << "    \"elo\": " << std::setprecision(1) << compute_elo(hwr[win_idx]) << ",\n"
      << "    \"zScore\": " << std::setprecision(2) << ((hwr[win_idx] - 0.5) / se) << "\n"
      << "  },\n"
      << "  \"holdoutHumanLeague\": {\n"
      << "    \"baselineWinRate\": " << std::setprecision(4) << lwr[0] << ",\n"
      << "    \"baselineAvgDiff\": " << std::setprecision(3) << ldiff[0] << ",\n"
      << "    \"winnerWinRate\": " << std::setprecision(4) << lwr[1] << ",\n"
      << "    \"winnerAvgDiff\": " << std::setprecision(3) << ldiff[1] << "\n"
      << "  }\n"
      << "}\n";
  ofs.close();

  std::cout << "\nToplam süre: " << std::fixed << std::setprecision(1) << elapsed
            << "s · Rapor kaydedildi: " << out_path << "\n";
  std::cout << "\nKazanan Ağırlıklar:\n" << weights_to_json(winner_w) << "\n";
  std::cout << "\nProje motorunda doğrulayıp uygulamak için:\n"
            << "  npm run apply:cuda-weights -- native-trainer/" << out_path << " --write\n";
  return 0;
}
