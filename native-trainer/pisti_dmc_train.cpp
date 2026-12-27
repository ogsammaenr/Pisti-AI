// ============================================================================
// Pişti AI — Zero-Download Native C++17 + OpenMP Iterative DMC Q(s, a) Trainer
// ============================================================================
//
// DouZero-style iterative self-play Deep Monte-Carlo trainer for the 40 -> 64 -> 32 -> 1
// Action-Value Q(s, a) network matching `src/ai/dmc.ts` 1:1.
//
// Runs multi-round iterative ε-greedy self-play (each round plays hands using the
// improving Q-network itself + pure full-hand Monte-Carlo returns G_mc!) across all
// CPU threads — 0 MB external dependencies!
//
// Compile (Linux with g++):
//   g++ -std=c++17 -O3 -march=native -fopenmp pisti_dmc_train.cpp -o pisti_dmc_train
//
// Run (5 iterative rounds x 60,000 hands = 300,000 hands in ~45 seconds on 12 threads!):
//   ./pisti_dmc_train --rounds 5 --hands-per-round 60000 --epochs 12 --out dmc-weights.json
//
// Apply directly into the TypeScript web engine:
//   cd .. && npm run apply:dmc-weights -- native-trainer/dmc-weights.json --write
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int IN_DIM = 40;
static constexpr int H1_DIM = 64;
static constexpr int H2_DIM = 32;
static constexpr float MAX_Q = 28.0f;

static constexpr int EMPTY_CARD = 52;
static constexpr int EMPTY_RANK = 13;
static constexpr int RANK_ACE = 0;
static constexpr int RANK_JACK = 10;
static constexpr int DIAMOND_10_ID = 35;
static constexpr int CLUB_2_ID = 40;

inline uint32_t rng_next(uint32_t* s) {
  uint32_t a = (*s) + 0x6D2B79F5u;
  *s = a;
  uint32_t t = (a ^ (a >> 15)) * (1u | a);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return t ^ (t >> 14);
}

inline float rng_f(uint32_t* s) {
  return static_cast<float>(rng_next(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline int card_rank(int c) { return (c >= 0 && c < 52) ? (c % 13) : EMPTY_RANK; }

inline float card_pts(int c) {
  if (c < 0 || c >= 52) return 0.0f;
  if (c == DIAMOND_10_ID) return 3.0f;
  if (c == CLUB_2_ID) return 2.0f;
  int r = c % 13;
  return (r == RANK_ACE || r == RANK_JACK) ? 1.0f : 0.0f;
}

inline float clampf(float x, float lo, float hi) { return std::max(lo, std::min(hi, x)); }

inline float normal_cdf(float z) { return 0.5f * (1.0f + std::erf(z * 0.7071067811865475f)); }

inline float prob_at_least_one(float pool, float targets, int draws) {
  if (targets <= 0.0f || draws <= 0 || pool <= 0.0f) return 0.0f;
  if (static_cast<float>(draws) >= pool || targets > pool - static_cast<float>(draws)) return 1.0f;
  float pz = 1.0f;
  for (int i = 0; i < draws; i++) {
    pz *= std::max(0.0f, pool - targets - i) / std::max(1.0f, pool - i);
  }
  return clampf(1.0f - pz, 0.0f, 1.0f);
}

inline float prob_at_least_one_weighted(const int* unseen, const float* bw, int rank, int draws) {
  if (rank < 0 || rank >= 13 || draws <= 0 || unseen[rank] <= 0) return 0.0f;
  int nt = 0;
  float wt = 0.0f;
  for (int r = 0; r < 13; r++) { nt += unseen[r]; wt += unseen[r] * bw[r]; }
  if (nt <= 0) return 0.0f;
  if (draws >= nt || unseen[rank] > nt - draws) return 1.0f;
  float wbar = std::max(1e-6f, wt / nt);
  float teff = std::min(static_cast<float>(nt), unseen[rank] * (bw[rank] / wbar));
  return prob_at_least_one(static_cast<float>(nt), teff, draws);
}

struct Sample {
  std::array<float, IN_DIM> x;
  float y;
};

struct alignas(64) GradBuf {
  float gw1[H1_DIM * IN_DIM];
  float gb1[H1_DIM];
  float gw2[H2_DIM * H1_DIM];
  float gb2[H2_DIM];
  float gw3[H2_DIM];
  float gb3;

  void zero() {
    std::fill(std::begin(gw1), std::end(gw1), 0.0f);
    std::fill(std::begin(gb1), std::end(gb1), 0.0f);
    std::fill(std::begin(gw2), std::end(gw2), 0.0f);
    std::fill(std::begin(gb2), std::end(gb2), 0.0f);
    std::fill(std::begin(gw3), std::end(gw3), 0.0f);
    gb3 = 0.0f;
  }
};

struct DmcNet {
  std::vector<float> w1, b1, w2, b2, w3;
  float b3 = 0.0f;
  std::vector<double> mw1, vw1, mb1, vb1, mw2, vw2, mb2, vb2, mw3, vw3;
  double mb3 = 0.0, vb3 = 0.0;
  int step = 0;

  explicit DmcNet(uint32_t seed)
      : w1(H1_DIM * IN_DIM), b1(H1_DIM, 0.0f), w2(H2_DIM * H1_DIM), b2(H2_DIM, 0.0f), w3(H2_DIM),
        mw1(H1_DIM * IN_DIM, 0.0), vw1(H1_DIM * IN_DIM, 0.0), mb1(H1_DIM, 0.0), vb1(H1_DIM, 0.0),
        mw2(H2_DIM * H1_DIM, 0.0), vw2(H2_DIM * H1_DIM, 0.0), mb2(H2_DIM, 0.0), vb2(H2_DIM, 0.0),
        mw3(H2_DIM, 0.0), vw3(H2_DIM, 0.0) {
    float x1 = std::sqrt(2.0f / (IN_DIM + H1_DIM));
    for (auto& v : w1) v = (rng_f(&seed) * 2.0f - 1.0f) * x1;
    float x2 = std::sqrt(2.0f / (H1_DIM + H2_DIM));
    for (auto& v : w2) v = (rng_f(&seed) * 2.0f - 1.0f) * x2;
    float x3 = std::sqrt(2.0f / (H2_DIM + 1)) * 0.25f;
    for (auto& v : w3) v = (rng_f(&seed) * 2.0f - 1.0f) * x3;
  }

  float predict(const std::array<float, IN_DIM>& x) const {
    float h1[H1_DIM], h2[H2_DIM];
    for (int i = 0; i < H1_DIM; i++) {
      float s = b1[i];
      const float* row = &w1[i * IN_DIM];
      for (int j = 0; j < IN_DIM; j++) s += row[j] * x[j];
      h1[i] = std::tanh(s);
    }
    for (int i = 0; i < H2_DIM; i++) {
      float s = b2[i];
      const float* row = &w2[i * H1_DIM];
      for (int j = 0; j < H1_DIM; j++) s += row[j] * h1[j];
      h2[i] = std::tanh(s);
    }
    float z = b3;
    for (int i = 0; i < H2_DIM; i++) z += w3[i] * h2[i];
    return MAX_Q * std::tanh(z);
  }

  double eval_rmse(const std::vector<Sample>& data) const {
    double sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : sum) schedule(static)
#endif
    for (size_t i = 0; i < data.size(); i++) {
      double e = static_cast<double>(predict(data[i].x)) - static_cast<double>(data[i].y);
      sum += e * e;
    }
    return std::sqrt(sum / std::max(1.0, static_cast<double>(data.size())));
  }

  void train_epoch(const std::vector<Sample>& data, size_t batch_size, double lr, double wd) {
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    std::vector<GradBuf> tgrads(static_cast<size_t>(nthreads));
    const size_t total = data.size();
    const float HUBER = 6.0f;
    const int base_step = step;
    const int num_batches = static_cast<int>((total + batch_size - 1) / batch_size);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      GradBuf& g = tgrads[static_cast<size_t>(tid)];
      float h1[H1_DIM], h2[H2_DIM], d2[H2_DIM], d1[H1_DIM];
      int cur_step = base_step;

      for (size_t start = 0; start < total; start += batch_size) {
        cur_step++;
        const size_t count = std::min(batch_size, total - start);
        const float invB = 1.0f / static_cast<float>(count);
        const size_t my_lo = start + (count * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
        const size_t my_hi = start + (count * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);

        g.zero();
        for (size_t idx = my_lo; idx < my_hi; idx++) {
          const auto& x = data[idx].x;
          for (int i = 0; i < H1_DIM; i++) {
            float s = b1[i];
            const float* row = &w1[i * IN_DIM];
            for (int j = 0; j < IN_DIM; j++) s += row[j] * x[j];
            h1[i] = std::tanh(s);
          }
          for (int i = 0; i < H2_DIM; i++) {
            float s = b2[i];
            const float* row = &w2[i * H1_DIM];
            for (int j = 0; j < H1_DIM; j++) s += row[j] * h1[j];
            h2[i] = std::tanh(s);
          }
          float z = b3;
          for (int i = 0; i < H2_DIM; i++) z += w3[i] * h2[i];
          float thZ = std::tanh(z);
          float pred = MAX_Q * thZ;
          float diff = pred - data[idx].y;
          float dL = (std::fabs(diff) <= HUBER) ? diff : (diff > 0.0f ? HUBER : -HUBER);
          float dZ = dL * MAX_Q * (1.0f - thZ * thZ) * invB;

          g.gb3 += dZ;
          for (int i = 0; i < H2_DIM; i++) {
            g.gw3[i] += dZ * h2[i];
            d2[i] = dZ * w3[i] * (1.0f - h2[i] * h2[i]);
          }
          std::fill(std::begin(d1), std::end(d1), 0.0f);
          for (int i = 0; i < H2_DIM; i++) {
            g.gb2[i] += d2[i];
            const float d2i = d2[i];
            const int off = i * H1_DIM;
            float* gw2_row = &g.gw2[off];
            const float* w2_row = &w2[off];
            for (int j = 0; j < H1_DIM; j++) {
              gw2_row[j] += d2i * h1[j];
              d1[j] += d2i * w2_row[j];
            }
          }
          for (int i = 0; i < H1_DIM; i++) {
            const float g1 = d1[i] * (1.0f - h1[i] * h1[i]);
            g.gb1[i] += g1;
            float* gw1_row = &g.gw1[i * IN_DIM];
            for (int j = 0; j < IN_DIM; j++) gw1_row[j] += g1 * x[j];
          }
        }

#ifdef _OPENMP
#pragma omp barrier
#endif
        const double b1c = 1.0 - std::pow(0.9, cur_step);
        const double b2c = 1.0 - std::pow(0.999, cur_step);

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for (int i = 0; i < H1_DIM * IN_DIM; i++) {
          double gi = 0.0;
          for (int t = 0; t < nthreads; t++) gi += static_cast<double>(tgrads[t].gw1[i]);
          gi += wd * static_cast<double>(w1[i]);
          mw1[i] = 0.9 * mw1[i] + 0.1 * gi;
          vw1[i] = 0.999 * vw1[i] + 0.001 * gi * gi;
          w1[i] = static_cast<float>(static_cast<double>(w1[i]) -
                                     (lr * (mw1[i] / b1c)) / (std::sqrt(vw1[i] / b2c) + 1e-8));
        }

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
        for (int i = 0; i < H2_DIM * H1_DIM; i++) {
          double gi = 0.0;
          for (int t = 0; t < nthreads; t++) gi += static_cast<double>(tgrads[t].gw2[i]);
          gi += wd * static_cast<double>(w2[i]);
          mw2[i] = 0.9 * mw2[i] + 0.1 * gi;
          vw2[i] = 0.999 * vw2[i] + 0.001 * gi * gi;
          w2[i] = static_cast<float>(static_cast<double>(w2[i]) -
                                     (lr * (mw2[i] / b1c)) / (std::sqrt(vw2[i] / b2c) + 1e-8));
        }

#ifdef _OPENMP
#pragma omp single nowait
#endif
        {
          for (int i = 0; i < H1_DIM; i++) {
            double gi = 0.0;
            for (int t = 0; t < nthreads; t++) gi += static_cast<double>(tgrads[t].gb1[i]);
            mb1[i] = 0.9 * mb1[i] + 0.1 * gi;
            vb1[i] = 0.999 * vb1[i] + 0.001 * gi * gi;
            b1[i] = static_cast<float>(static_cast<double>(b1[i]) -
                                       (lr * (mb1[i] / b1c)) / (std::sqrt(vb1[i] / b2c) + 1e-8));
          }
          for (int i = 0; i < H2_DIM; i++) {
            double gi = 0.0;
            for (int t = 0; t < nthreads; t++) gi += static_cast<double>(tgrads[t].gb2[i]);
            mb2[i] = 0.9 * mb2[i] + 0.1 * gi;
            vb2[i] = 0.999 * vb2[i] + 0.001 * gi * gi;
            b2[i] = static_cast<float>(static_cast<double>(b2[i]) -
                                       (lr * (mb2[i] / b1c)) / (std::sqrt(vb2[i] / b2c) + 1e-8));
          }
          for (int i = 0; i < H2_DIM; i++) {
            double gi = 0.0;
            for (int t = 0; t < nthreads; t++) gi += static_cast<double>(tgrads[t].gw3[i]);
            gi += wd * static_cast<double>(w3[i]);
            mw3[i] = 0.9 * mw3[i] + 0.1 * gi;
            vw3[i] = 0.999 * vw3[i] + 0.001 * gi * gi;
            w3[i] = static_cast<float>(static_cast<double>(w3[i]) -
                                       (lr * (mw3[i] / b1c)) / (std::sqrt(vw3[i] / b2c) + 1e-8));
          }
          double gb3_sum = 0.0;
          for (int t = 0; t < nthreads; t++) gb3_sum += static_cast<double>(tgrads[t].gb3);
          mb3 = 0.9 * mb3 + 0.1 * gb3_sum;
          vb3 = 0.999 * vb3 + 0.001 * gb3_sum * gb3_sum;
          b3 = static_cast<float>(static_cast<double>(b3) -
                                  (lr * (mb3 / b1c)) / (std::sqrt(vb3 / b2c) + 1e-8));
        }

#ifdef _OPENMP
#pragma omp barrier
#endif
      }
    }
    step = base_step + num_batches;
  }

  void save_json(const std::string& path, int hands, size_t transitions, double val_rmse) const {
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
        << "  \"version\": 1,\n"
        << "  \"inDim\": " << IN_DIM << ",\n"
        << "  \"h1Dim\": " << H1_DIM << ",\n"
        << "  \"h2Dim\": " << H2_DIM << ",\n"
        << "  \"maxQ\": " << MAX_Q << ",\n"
        << "  \"trainedHands\": " << hands << ",\n"
        << "  \"trainedTransitions\": " << transitions << ",\n"
        << "  \"validationRmse\": " << std::fixed << std::setprecision(4) << val_rmse << ",\n"
        << "  \"w1\": "; write_arr(ofs, w1); ofs << ",\n"
        << "  \"b1\": "; write_arr(ofs, b1); ofs << ",\n"
        << "  \"w2\": "; write_arr(ofs, w2); ofs << ",\n"
        << "  \"b2\": "; write_arr(ofs, b2); ofs << ",\n"
        << "  \"w3\": "; write_arr(ofs, w3); ofs << ",\n"
        << "  \"b3\": " << std::setprecision(5) << b3 << "\n"
        << "}\n";
  }
};

inline std::array<float, IN_DIM> build_action_features(
    int rem_deck, const int* hand, int my_hsize, int opp_hsize, int slot,
    float my_kpts, float opp_kpts, int my_cnt, int opp_cnt, int last_cap_rel,
    int pile_len, int pile_top, float pile_vpts, bool pile_init,
    const int* unseen, const float* bw, bool d10_unseen, bool c2_unseen) {
  std::array<float, IN_DIM> x{};
  int c = hand[slot];
  int cr = card_rank(c);
  float cp = card_pts(c);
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
      post_mp = prob_at_least_one_weighted(unseen, bw, cr, eff_draws);
      post_jp = prob_at_least_one_weighted(unseen, bw, RANK_JACK, eff_draws);
    } else {
      int up = 0;
      for (int r = 0; r < 13; r++) up += unseen[r];
      float pool = std::max(4.0f, static_cast<float>(up));
      post_mp = prob_at_least_one(pool, static_cast<float>(unseen[cr]), 4);
      post_jp = prob_at_least_one(pool, static_cast<float>(unseen[RANK_JACK]), 4);
    }
    if (pile_len == 0) pisti_risk = post_mp;
  }

  int total_j = 0, same_r = 0, rem_pair = 0;
  int rem_rc[13] = {};
  for (int i = 0; i < 4; i++) {
    int ci = hand[i];
    if (ci >= EMPTY_CARD) continue;
    int ri = card_rank(ci);
    if (ri == RANK_JACK) total_j++;
    if (ri == cr) same_r++;
    if (i != slot && ri != RANK_JACK) {
      if (++rem_rc[ri] >= 2) rem_pair = 1;
    }
  }
  int rem_j = total_j - (ij ? 1 : 0);

  float rem_frac = clampf((rem_deck + my_hsize + opp_hsize) / 48.0f, 0.02f, 1.0f);
  float cur_wp = normal_cdf((my_kpts - opp_kpts) / std::max(1.8f, 16.5f * std::sqrt(rem_frac)));

  x[0] = clampf(rem_deck / 40.0f, 0.0f, 1.0f);
  x[1] = my_hsize / 4.0f;
  x[2] = opp_hsize / 4.0f;
  x[3] = clampf((my_kpts - opp_kpts) / 25.0f, -1.0f, 1.0f);
  x[4] = 0.0f;
  x[5] = clampf((my_cnt - opp_cnt) / 26.0f, -1.0f, 1.0f);
  x[6] = clampf((27 - my_cnt) / 27.0f, 0.0f, 1.0f);
  x[7] = clampf((27 - opp_cnt) / 27.0f, 0.0f, 1.0f);
  x[8] = (my_cnt >= 27) ? 1.0f : 0.0f;
  x[9] = (opp_cnt >= 27) ? 1.0f : 0.0f;
  x[10] = (last_cap_rel == 0) ? 1.0f : ((last_cap_rel == 1) ? -1.0f : 0.0f);
  x[11] = clampf(cur_wp * 2.0f - 1.0f, -1.0f, 1.0f);
  x[12] = (pile_len == 0) ? 1.0f : 0.0f;
  x[13] = (pile_len == 1) ? 1.0f : 0.0f;
  x[14] = std::min(1.0f, pile_len / 10.0f);
  x[15] = std::min(1.0f, vis_pile_pts / 8.0f);
  x[16] = pile_init ? 1.0f : 0.0f;
  x[17] = clampf(unseen[RANK_JACK] / 4.0f, 0.0f, 1.0f);
  x[18] = clampf(unseen[RANK_ACE] / 4.0f, 0.0f, 1.0f);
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
  x[32] = clampf(unseen[cr] / 3.0f, 0.0f, 1.0f);
  x[33] = (unseen[cr] == 0) ? 1.0f : 0.0f;
  x[34] = clampf(pisti_risk, 0.0f, 1.0f);
  x[35] = clampf(post_mp, 0.0f, 1.0f);
  x[36] = clampf(post_jp, 0.0f, 1.0f);
  x[37] = std::min(1.0f, rem_j / 2.0f);
  x[38] = static_cast<float>(rem_pair);
  x[39] = (same_r >= 2 && !ij) ? 1.0f : 0.0f;
  return x;
}

static std::vector<Sample> generate_selfplay_round(
    const DmcNet* net, int num_hands, uint32_t seed_base, float epsilon, bool use_heuristic_bootstrap) {
  int nthreads = 1;
#ifdef _OPENMP
  nthreads = omp_get_max_threads();
#endif
  std::vector<std::vector<Sample>> buckets(nthreads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int h = 0; h < num_hands; h++) {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    uint32_t rng = seed_base + static_cast<uint32_t>(h) * 137u;
    int deck[52];
    for (int i = 0; i < 52; i++) deck[i] = i;
    for (int i = 51; i > 0; i--) {
      int j = static_cast<int>(rng_next(&rng) % static_cast<uint32_t>(i + 1));
      std::swap(deck[i], deck[j]);
    }

    int init_hr[3];
    float init_hpts = 0.0f;
    for (int i = 0; i < 3; i++) { init_hr[i] = card_rank(deck[i]); init_hpts += card_pts(deck[i]); }
    int init_tr = card_rank(deck[3]);
    float init_tp = card_pts(deck[3]);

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

    struct EpStep { int p; float cur_diff; std::array<float, IN_DIM> x; };
    std::vector<EpStep> ep;
    ep.reserve(48);

    int actor = h & 1, dc = 4;
    for (int deal = 0; deal < 6; deal++) {
      int hands[2][4];
      float bw[2][13];
      for (int p = 0; p < 2; p++) {
        for (int k = 0; k < 4; k++) {
          int c = deck[dc++];
          hands[p][k] = c;
          seen[p][card_rank(c)]++;
          seen_card[p][c] = true;
        }
        for (int r = 0; r < 13; r++) bw[p][r] = 1.0f;
      }
      int rem_deck = 52 - dc;

      for (int ply = 0; ply < 8; ply++) {
        int opp = 1 - actor;
        int ah = 4 - (ply / 2), oh = 4 - ((ply + 1) / 2);
        int un[13];
        for (int r = 0; r < 13; r++) un[r] = std::max(0, 4 - seen[actor][r]);
        float okpts = (init_cap && init_capturer == opp) ? (hand_pts[opp] - init_hpts + 0.75f) : hand_pts[opp];
        int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);
        bool d10u = !seen_card[actor][DIAMOND_10_ID];
        bool c2u = !seen_card[actor][CLUB_2_ID];

        int valid_slots[4], nv = 0;
        std::array<float, IN_DIM> cand_feats[4];
        int best_slot = -1;
        double best_val = -1e30;

        for (int s = 0; s < 4; s++) {
          if (hands[actor][s] >= EMPTY_CARD) continue;
          valid_slots[nv++] = s;
          cand_feats[s] = build_action_features(
              rem_deck, hands[actor], ah, oh, s, hand_pts[actor], okpts,
              hand_cnt[actor], hand_cnt[opp], lcr, pile_len, pile_top, pile_vpts,
              !init_cap, un, bw[actor], d10u, c2u);

          double qv;
          if (use_heuristic_bootstrap || !net) {
            // Strong round-0 bootstrap policy
            qv = cand_feats[s][22] * 12.0 + cand_feats[s][23] * 22.0 + cand_feats[s][28] * 12.0
                 + cand_feats[s][24] * 2.5 + cand_feats[s][25] * (pile_len >= 4 ? 2.0 : -1.5)
                 - cand_feats[s][34] * 8.0 - cand_feats[s][30] * (pile_len == 0 ? 12.0 : 1.8)
                 - cand_feats[s][31] * (cand_feats[s][26] + cand_feats[s][27]) * 3.0
                 + cand_feats[s][33] * cand_feats[s][26] * 1.5;
          } else {
            qv = net->predict(cand_feats[s]);
          }
          if (best_slot < 0 || qv > best_val) { best_val = qv; best_slot = s; }
        }

        int chosen = best_slot;
        if (nv > 1 && rng_f(&rng) < epsilon) {
          chosen = valid_slots[rng_next(&rng) % static_cast<uint32_t>(nv)];
        }
        if (nv >= 2) {
          ep.push_back({actor, hand_pts[actor] - okpts, cand_feats[chosen]});
        }

        int pc = hands[actor][chosen], pr = card_rank(pc);
        float pp = card_pts(pc);
        hands[actor][chosen] = EMPTY_CARD;
        seen[opp][pr]++;
        seen_card[opp][pc] = true;

        int tb = pile_top, lb = pile_len;
        float vb = pile_vpts;
        bool hp = lb > 0, im = hp && pr == tb, ij = pr == RANK_JACK, ic = hp && (im || ij);
        bool is1 = lb == 1, ijp = is1 && im && ij, inp = is1 && im && !ij;
        float pb = ijp ? 20.0f : (inp ? 10.0f : 0.0f);

        if (hp && tb < 13) {
          if (!ic) {
            if (is1) {
              if (tb == RANK_JACK) bw[opp][RANK_JACK] = clampf(bw[opp][RANK_JACK] * 0.02f, 0.015f, 1.0f);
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
            for (int k = 0; k < 3; k++) {
              seen[actor][init_hr[k]]++;
              seen_card[actor][deck[k]] = true;
            }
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

    float final_diff0 = hand_pts[0] - hand_pts[1];
    auto& out = buckets[tid];
    for (const auto& st : ep) {
      float my_final = (st.p == 0) ? final_diff0 : -final_diff0;
      float g_mc = clampf(my_final - st.cur_diff, -26.0f, 26.0f);
      out.push_back({st.x, g_mc});
    }
  }

  size_t tot = 0;
  for (const auto& b : buckets) tot += b.size();
  std::vector<Sample> all;
  all.reserve(tot);
  for (auto& b : buckets) all.insert(all.end(), b.begin(), b.end());
  return all;
}

int main(int argc, char** argv) {
  int rounds = 5;
  int hands_per_round = 60000;
  int val_hands = 10000;
  int epochs = 10;
  int batch_size = 1024;
  std::string out_path = "dmc-weights.json";

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nv = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--rounds") rounds = std::atoi(nv().c_str());
    else if (a == "--hands-per-round") hands_per_round = std::atoi(nv().c_str());
    else if (a == "--val-hands") val_hands = std::atoi(nv().c_str());
    else if (a == "--epochs") epochs = std::atoi(nv().c_str());
    else if (a == "--batch") batch_size = std::atoi(nv().c_str());
    else if (a == "--out") out_path = nv();
  }

  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  std::cout << "=== Pişti AI: Native C++17 OpenMP Iterative DMC Q(s, a) Eğiticisi ===\n";
  std::cout << "Thread: " << threads << " | Tur: " << rounds << " x " << hands_per_round
            << " el | Epoch/Tur: " << epochs << " | Batch: " << batch_size << "\n";

  auto t0 = std::chrono::steady_clock::now();
  DmcNet net(20261226u);
  uint32_t shuf_rng = 771122u;
  int total_hands = 0;
  size_t total_transitions = 0;
  double last_val_rmse = 0.0;

  for (int r = 1; r <= rounds; r++) {
    float eps = (r == 1) ? 0.25f : std::max(0.08f, 0.22f - 0.03f * (r - 1));
    auto tsp0 = std::chrono::steady_clock::now();
    auto train_data = generate_selfplay_round(&net, hands_per_round, 500000u * r, eps, r == 1);
    auto val_data = generate_selfplay_round(&net, val_hands, 9900000u + r * 10007u, 0.05f, r == 1);
    double sp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsp0).count();
    total_hands += hands_per_round;
    total_transitions += train_data.size();

    auto ttr0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ep++) {
      for (size_t i = train_data.size() - 1; i > 0; i--) {
        size_t j = rng_next(&shuf_rng) % (i + 1);
        std::swap(train_data[i], train_data[j]);
      }
      double lr = (0.0014 / std::sqrt(static_cast<double>(r))) *
                  (0.15 + 0.85 * 0.5 * (1.0 + std::cos(3.14159265358979 * (ep - 1) / epochs)));
      net.train_epoch(train_data, static_cast<size_t>(batch_size), lr, 1e-4);
    }
    double tr_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ttr0).count();
    last_val_rmse = net.eval_rmse(val_data);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Tur %d/%d (%.1fs | SP %.1fs + Eğitim %.1fs) | ε=%.2f | Örnek=%zu | Val RMSE=%.3f\n",
                r, rounds, dt, sp_sec, tr_sec, eps, train_data.size(), last_val_rmse);
    std::fflush(stdout);
  }

  net.save_json(out_path, total_hands, total_transitions, last_val_rmse);
  std::cout << "\n✓ DMC ağırlıkları kaydedildi: " << out_path << "\n";
  std::cout << "Projeye uygulamak için:\n  npm run apply:dmc-weights -- native-trainer/" << out_path << " --write\n";
  return 0;
}
