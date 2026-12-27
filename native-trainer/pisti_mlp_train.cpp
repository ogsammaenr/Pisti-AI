// ============================================================================
// Pişti AI — Zero-Download Native C++17 + OpenMP Tiny Residual MLP Trainer
// ============================================================================
//
// Generates 100,000 – 2,000,000+ self-play Pişti hands across all CPU threads,
// extracts the exact 24 features matching `src/ai/mlpValue.ts`, and trains a
// 24 -> 32 -> 16 -> 1 Residual Value Network using Mini-Batch Adam + Huber Loss
// + Cosine LR Decay + strict Train/Validation MSE tracking.
//
// Compile (Linux with g++, 0 MB download):
//   g++ -std=c++17 -O3 -march=native -fopenmp pisti_mlp_train.cpp -o pisti_mlp_train
//
// Run (500,000 hands ~25 seconds on 12 threads!):
//   ./pisti_mlp_train --hands 500000 --val-hands 20000 --epochs 25 --out mlp-weights.json
//
// Then apply directly into the TypeScript web engine:
//   cd .. && npm run apply:mlp-weights -- native-trainer/mlp-weights.json --write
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

static constexpr int IN_DIM = 24;
static constexpr int H1_DIM = 32;
static constexpr int H2_DIM = 16;
static constexpr float MAX_RESIDUAL = 6.0f;

static constexpr int EMPTY_CARD = 52;
static constexpr int EMPTY_RANK = 13;
static constexpr int RANK_ACE = 0;
static constexpr int RANK_JACK = 10;
static constexpr int DIAMOND_10_ID = 35;
static constexpr int CLUB_2_ID = 40;

// Current CMA-ES-tuned DEFAULT_BASE_EVAL_WEIGHTS from src/ai/evaluator.ts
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

inline float prob_at_least_one(float pool, float targets, int draws) {
  if (targets <= 0.0f || draws <= 0 || pool <= 0.0f) return 0.0f;
  if (static_cast<float>(draws) >= pool || targets > pool - static_cast<float>(draws)) return 1.0f;
  float pz = 1.0f;
  for (int i = 0; i < draws; i++) {
    pz *= std::max(0.0f, pool - targets - i) / std::max(1.0f, pool - i);
  }
  return clampf(1.0f - pz, 0.0f, 1.0f);
}

struct Sample {
  std::array<float, IN_DIM> x;
  float y;
};

struct SnapshotRec {
  int p;
  std::array<float, IN_DIM> x;
  float linear_extra;
  float cur_diff;
};

inline float eval_linear_extra(
    const int* my_hand, int my_hsize, int opp_hsize,
    int my_cnt, int opp_cnt, int pile_len, float pile_vpts, bool pile_init,
    int pile_top, int last_cap_rel, bool next_is_opp,
    const int* unseen, int unseen_pool, float& out_mp, float& out_jp) {
  float extra = 0.0f;
  if (my_cnt >= 27) extra += 3.0f;
  else if (opp_cnt >= 27) extra -= 3.0f;
  else extra += clampf((my_cnt - opp_cnt) * W_CARD_STEP, -2.6f, 2.6f);

  out_mp = 0.0f;
  out_jp = 0.0f;
  if (pile_len > 0 && pile_top < 13) {
    float ppts = pile_vpts + (pile_init ? 0.75f : 0.0f);
    float pbon = pile_len * W_PILE_BONUS;
    int nh = next_is_opp ? opp_hsize : my_hsize;
    int ed = (nh > 0) ? nh : 4;
    float pool = std::max(static_cast<float>(ed), static_cast<float>(unseen_pool));
    float mp = prob_at_least_one(pool, static_cast<float>(unseen[pile_top]), ed);
    float jp = prob_at_least_one(pool, static_cast<float>(unseen[RANK_JACK]), ed);
    out_mp = mp;
    out_jp = jp;

    if (pile_len == 1) {
      float pv = (pile_top == RANK_JACK) ? 20.0f : 10.0f;
      float ep = mp * pv;
      float et = std::min(1.0f, mp + jp) * (ppts + 0.36f);
      if (next_is_opp) extra -= ep * W_OPP_PISTI + et * W_OPP_SINGLE;
      else extra += ep * W_OWN_PISTI + et * W_OWN_MULTI;
    } else {
      float tp = std::min(1.0f, mp + jp * 0.85f);
      if (next_is_opp) extra -= tp * (ppts + pbon) * W_OPP_MULTI;
      else extra += tp * (ppts + pbon) * W_OWN_MULTI;
    }
  }

  for (int i = 0; i < 4; i++) {
    int c = my_hand[i];
    if (c >= EMPTY_CARD) continue;
    int r = card_rank(c);
    if (r == RANK_JACK) extra += W_JACK_HOLD;
    else if (unseen[r] == 0) extra += W_DEAD_CARD;
  }

  float opp_ej = (static_cast<float>(unseen[RANK_JACK]) / std::max(1, unseen_pool)) * opp_hsize;
  extra -= opp_ej * W_OPP_JACK;
  if (last_cap_rel == 0) extra += W_LAST_CAP;
  else if (last_cap_rel == 1) extra -= W_LAST_CAP;
  return extra;
}

inline std::array<float, IN_DIM> extract_features(
    int rem_deck, const int* my_hand, int my_hsize, int opp_hsize,
    int my_cnt, int opp_cnt, int last_cap_rel,
    int pile_len, float pile_vpts, bool pile_init, bool next_is_opp,
    float mp, float jp, const int* unseen) {
  std::array<float, IN_DIM> x{};
  float ppts = (pile_len > 0) ? (pile_vpts + (pile_init ? 0.75f : 0.0f)) : 0.0f;

  int my_jacks = 0, my_dead = 0, has_pair = 0;
  float my_nj_pts = 0.0f;
  for (int i = 0; i < 4; i++) {
    int c = my_hand[i];
    if (c >= EMPTY_CARD) continue;
    int r = card_rank(c);
    if (r == RANK_JACK) my_jacks++;
    else {
      if (unseen[r] == 0) my_dead++;
      my_nj_pts += card_pts(c);
      if (!has_pair) {
        for (int j = i + 1; j < 4; j++) {
          if (my_hand[j] < EMPTY_CARD && card_rank(my_hand[j]) == r) {
            has_pair = 1;
            break;
          }
        }
      }
    }
  }

  x[0] = clampf(rem_deck / 40.0f, 0.0f, 1.0f);
  x[1] = my_hsize / 4.0f;
  x[2] = opp_hsize / 4.0f;
  x[3] = clampf((my_cnt - opp_cnt) / 26.0f, -1.0f, 1.0f);
  x[4] = clampf((27 - my_cnt) / 27.0f, 0.0f, 1.0f);
  x[5] = clampf((27 - opp_cnt) / 27.0f, 0.0f, 1.0f);
  x[6] = (my_cnt >= 27) ? 1.0f : 0.0f;
  x[7] = (opp_cnt >= 27) ? 1.0f : 0.0f;
  x[8] = (last_cap_rel == 0) ? 1.0f : ((last_cap_rel == 1) ? -1.0f : 0.0f);
  x[9] = std::min(1.0f, pile_len / 10.0f);
  x[10] = (pile_len == 1) ? 1.0f : 0.0f;
  x[11] = std::min(1.0f, ppts / 8.0f);
  x[12] = pile_init ? 1.0f : 0.0f;
  x[13] = next_is_opp ? 1.0f : -1.0f;
  x[14] = clampf(mp, 0.0f, 1.0f);
  x[15] = clampf(jp, 0.0f, 1.0f);
  x[16] = clampf(unseen[RANK_JACK] / 4.0f, 0.0f, 1.0f);
  x[17] = clampf(unseen[RANK_ACE] / 4.0f, 0.0f, 1.0f);
  x[18] = clampf(unseen[9] / 4.0f, 0.0f, 1.0f);  // Rank '10'
  x[19] = clampf(unseen[1] / 4.0f, 0.0f, 1.0f);  // Rank '2'
  x[20] = std::min(1.0f, my_jacks / 2.0f);
  x[21] = my_dead / 4.0f;
  x[22] = std::min(1.0f, my_nj_pts / 5.0f);
  x[23] = static_cast<float>(has_pair);
  return x;
}

inline int choose_fast_2ply_move(
    const int* hand, int my_hsize, int opp_hsize,
    int pile_len, int pile_top, float pile_vpts, bool pile_init,
    int my_cnt, int opp_cnt, int last_cap_rel,
    const int* unseen, int unseen_pool) {
  int best_slot = -1;
  float best_sc = -1e30f;

  for (int slot = 0; slot < 4; slot++) {
    int c = hand[slot];
    if (c >= EMPTY_CARD) continue;
    int cr = card_rank(c);
    float cp = card_pts(c);

    bool hp = pile_len > 0;
    bool im = hp && cr == pile_top;
    bool ij = cr == RANK_JACK;
    bool ic = hp && (im || ij);
    bool is1 = pile_len == 1;
    float pb = (is1 && im) ? (ij ? 20.0f : 10.0f) : 0.0f;

    float imm = ic ? (pile_vpts + (pile_init ? 0.75f : 0.0f) + cp + pb) : 0.0f;
    int n_mc = ic ? (my_cnt + pile_len + 1) : my_cnt;
    int n_len = ic ? 0 : (pile_len + 1);
    float n_vpts = ic ? 0.0f : (pile_vpts + cp);
    bool n_init = ic ? false : pile_init;
    int n_top = ic ? EMPTY_RANK : cr;
    int n_lc = ic ? 0 : last_cap_rel;

    int rem_hand[4];
    for (int k = 0; k < 4; k++) rem_hand[k] = (k == slot) ? EMPTY_CARD : hand[k];

    float mp = 0.0f, jp = 0.0f;
    float extra = eval_linear_extra(
        rem_hand, my_hsize - 1, opp_hsize, n_mc, opp_cnt, n_len, n_vpts, n_init,
        n_top, n_lc, true, unseen, unseen_pool, mp, jp);
    float sc = imm + extra;
    if (best_slot < 0 || sc > best_sc) { best_sc = sc; best_slot = slot; }
  }
  return (best_slot >= 0) ? best_slot : 0;
}

static std::vector<Sample> generate_hands_parallel(int num_hands, uint32_t seed_base) {
  int nthreads = 1;
#ifdef _OPENMP
  nthreads = omp_get_max_threads();
#endif
  std::vector<std::vector<Sample>> thread_samples(nthreads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int h = 0; h < num_hands; h++) {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    uint32_t rng = seed_base + static_cast<uint32_t>(h) * 131u;
    int deck[52];
    for (int i = 0; i < 52; i++) deck[i] = i;
    for (int i = 51; i > 0; i--) {
      int j = static_cast<int>(rng_next(&rng) % static_cast<uint32_t>(i + 1));
      std::swap(deck[i], deck[j]);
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
    bool init_cap = false;
    int init_capturer = -1, last_cap = -1;
    float hand_pts[2] = {0.0f, 0.0f};
    int hand_cnt[2] = {0, 0};

    int seen[2][13] = {};
    seen[0][init_tr] = 1;
    seen[1][init_tr] = 1;

    int actor = h & 1;
    int dc = 4;
    std::vector<SnapshotRec> pending;
    pending.reserve(20);

    for (int deal = 0; deal < 6; deal++) {
      int hands[2][4];
      for (int p = 0; p < 2; p++) {
        for (int k = 0; k < 4; k++) {
          int c = deck[dc++];
          hands[p][k] = c;
          seen[p][card_rank(c)]++;
        }
      }
      int rem_deck = 52 - dc;

      for (int ply = 0; ply < 8; ply++) {
        int opp = 1 - actor;
        int ah = 4 - (ply / 2), oh = 4 - ((ply + 1) / 2);

        // Capture snapshots at mid-deal and deal-start (before final deal)
        if ((deal > 0 && ply == 0) || (rem_deck > 0 && ply == 4)) {
          for (int p = 0; p < 2; p++) {
            int po = 1 - p;
            int ph = (p == actor) ? ah : oh;
            int poh = (p == actor) ? oh : ah;
            int un[13], up = 0;
            for (int r = 0; r < 13; r++) {
              int u = std::max(0, 4 - seen[p][r]);
              un[r] = u;
              up += u;
            }
            int lcr = (last_cap == p) ? 0 : ((last_cap == po) ? 1 : -1);
            bool nio = (actor != p);
            float mp = 0.0f, jp = 0.0f;
            float lin_ex = eval_linear_extra(
                hands[p], ph, poh, hand_cnt[p], hand_cnt[po], pile_len, pile_vpts,
                !init_cap, pile_top, lcr, nio, un, up, mp, jp);
            auto feat = extract_features(
                rem_deck, hands[p], ph, poh, hand_cnt[p], hand_cnt[po], lcr,
                pile_len, pile_vpts, !init_cap, nio, mp, jp, un);
            float o_known = (init_cap && init_capturer == po) ? (hand_pts[po] - init_hpts + 0.75f) : hand_pts[po];
            pending.push_back({p, feat, lin_ex, hand_pts[p] - o_known});
          }
        }

        int un[13], up = 0;
        for (int r = 0; r < 13; r++) {
          int u = std::max(0, 4 - seen[actor][r]);
          un[r] = u;
          up += u;
        }
        int lcr = (last_cap == actor) ? 0 : ((last_cap == opp) ? 1 : -1);
        int slot = choose_fast_2ply_move(
            hands[actor], ah, oh, pile_len, pile_top, pile_vpts, !init_cap,
            hand_cnt[actor], hand_cnt[opp], lcr, un, up);

        int pc = hands[actor][slot], pr = card_rank(pc);
        float pp = card_pts(pc);
        hands[actor][slot] = EMPTY_CARD;
        seen[opp][pr]++;

        bool hp = pile_len > 0;
        bool im = hp && pr == pile_top;
        bool ij = pr == RANK_JACK;
        bool ic = hp && (im || ij);
        float pb = (pile_len == 1 && im) ? (ij ? 20.0f : 10.0f) : 0.0f;

        if (ic) {
          if (!init_cap) {
            for (int k = 0; k < 3; k++) seen[actor][init_hr[k]]++;
            init_cap = true;
            init_capturer = actor;
          }
          hand_pts[actor] += pile_apts + pp + pb;
          hand_cnt[actor] += pile_len + 1;
          last_cap = actor;
          pile_len = 0; pile_apts = 0.0f; pile_vpts = 0.0f; pile_top = EMPTY_RANK;
        } else {
          pile_len++; pile_apts += pp; pile_vpts += pp; pile_top = pr;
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
    auto& out_vec = thread_samples[tid];
    for (const auto& s : pending) {
      float my_final = (s.p == 0) ? final_diff0 : -final_diff0;
      float swing = my_final - s.cur_diff;
      float residual = clampf(swing - s.linear_extra, -18.0f, 18.0f);
      out_vec.push_back({s.x, residual});
    }
  }

  size_t total = 0;
  for (const auto& v : thread_samples) total += v.size();
  std::vector<Sample> all;
  all.reserve(total);
  for (auto& v : thread_samples) {
    all.insert(all.end(), v.begin(), v.end());
  }
  return all;
}

struct MlpModel {
  std::vector<double> w1, b1, w2, b2, w3;
  double b3 = 0.0;
  std::vector<double> mw1, vw1, mb1, vb1, mw2, vw2, mb2, vb2, mw3, vw3;
  double mb3 = 0.0, vb3 = 0.0;
  int step = 0;

  explicit MlpModel(uint32_t seed)
      : w1(H1_DIM * IN_DIM), b1(H1_DIM, 0.0), w2(H2_DIM * H1_DIM), b2(H2_DIM, 0.0), w3(H2_DIM),
        mw1(H1_DIM * IN_DIM, 0.0), vw1(H1_DIM * IN_DIM, 0.0), mb1(H1_DIM, 0.0), vb1(H1_DIM, 0.0),
        mw2(H2_DIM * H1_DIM, 0.0), vw2(H2_DIM * H1_DIM, 0.0), mb2(H2_DIM, 0.0), vb2(H2_DIM, 0.0),
        mw3(H2_DIM, 0.0), vw3(H2_DIM, 0.0) {
    double x1 = std::sqrt(2.0 / (IN_DIM + H1_DIM));
    for (auto& v : w1) v = (rng_f(&seed) * 2.0 - 1.0) * x1;
    double x2 = std::sqrt(2.0 / (H1_DIM + H2_DIM));
    for (auto& v : w2) v = (rng_f(&seed) * 2.0 - 1.0) * x2;
    for (auto& v : w3) v = (rng_f(&seed) * 2.0 - 1.0) * 0.05;
  }

  double predict(const std::array<float, IN_DIM>& x) const {
    double h1[H1_DIM], h2[H2_DIM];
    for (int i = 0; i < H1_DIM; i++) {
      double s = b1[i];
      int off = i * IN_DIM;
      for (int j = 0; j < IN_DIM; j++) s += w1[off + j] * x[j];
      h1[i] = std::tanh(s);
    }
    for (int i = 0; i < H2_DIM; i++) {
      double s = b2[i];
      int off = i * H1_DIM;
      for (int j = 0; j < H1_DIM; j++) s += w2[off + j] * h1[j];
      h2[i] = std::tanh(s);
    }
    double z = b3;
    for (int i = 0; i < H2_DIM; i++) z += w3[i] * h2[i];
    return MAX_RESIDUAL * std::tanh(z);
  }

  std::pair<double, double> eval_mse(const std::vector<Sample>& data) const {
    double base_sum = 0.0, mlp_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : base_sum, mlp_sum)
#endif
    for (size_t i = 0; i < data.size(); i++) {
      double y = data[i].y;
      base_sum += y * y;
      double err = predict(data[i].x) - y;
      mlp_sum += err * err;
    }
    double n = std::max(1.0, static_cast<double>(data.size()));
    return {base_sum / n, mlp_sum / n};
  }

  void train_batch(const std::vector<Sample>& data, size_t start, size_t count, double lr, double wd) {
    std::vector<double> gw1(w1.size(), 0.0), gb1(b1.size(), 0.0);
    std::vector<double> gw2(w2.size(), 0.0), gb2(b2.size(), 0.0);
    std::vector<double> gw3(w3.size(), 0.0);
    double gb3 = 0.0;
    double invB = 1.0 / static_cast<double>(count);
    const double HUBER = 5.0;

    double h1[H1_DIM], h2[H2_DIM], d2[H2_DIM], d1[H1_DIM];
    for (size_t idx = start; idx < start + count; idx++) {
      const auto& x = data[idx].x;
      for (int i = 0; i < H1_DIM; i++) {
        double s = b1[i];
        int off = i * IN_DIM;
        for (int j = 0; j < IN_DIM; j++) s += w1[off + j] * x[j];
        h1[i] = std::tanh(s);
      }
      for (int i = 0; i < H2_DIM; i++) {
        double s = b2[i];
        int off = i * H1_DIM;
        for (int j = 0; j < H1_DIM; j++) s += w2[off + j] * h1[j];
        h2[i] = std::tanh(s);
      }
      double z = b3;
      for (int i = 0; i < H2_DIM; i++) z += w3[i] * h2[i];
      double thZ = std::tanh(z);
      double pred = MAX_RESIDUAL * thZ;
      double diff = pred - data[idx].y;
      double dL = (std::fabs(diff) <= HUBER) ? diff : (diff > 0 ? HUBER : -HUBER);
      double dZ = dL * MAX_RESIDUAL * (1.0 - thZ * thZ) * invB;

      gb3 += dZ;
      for (int i = 0; i < H2_DIM; i++) {
        gw3[i] += dZ * h2[i];
        d2[i] = dZ * w3[i] * (1.0 - h2[i] * h2[i]);
      }
      std::fill(std::begin(d1), std::end(d1), 0.0);
      for (int i = 0; i < H2_DIM; i++) {
        gb2[i] += d2[i];
        int off = i * H1_DIM;
        for (int j = 0; j < H1_DIM; j++) {
          gw2[off + j] += d2[i] * h1[j];
          d1[j] += d2[i] * w2[off + j];
        }
      }
      for (int i = 0; i < H1_DIM; i++) {
        double g1 = d1[i] * (1.0 - h1[i] * h1[i]);
        gb1[i] += g1;
        int off = i * IN_DIM;
        for (int j = 0; j < IN_DIM; j++) gw1[off + j] += g1 * x[j];
      }
    }

    step++;
    double b1c = 1.0 - std::pow(0.9, step);
    double b2c = 1.0 - std::pow(0.999, step);
    auto adam = [&](std::vector<double>& p, const std::vector<double>& g,
                    std::vector<double>& m, std::vector<double>& v, double decay) {
      for (size_t i = 0; i < p.size(); i++) {
        double gi = g[i] + decay * p[i];
        m[i] = 0.9 * m[i] + 0.1 * gi;
        v[i] = 0.999 * v[i] + 0.001 * gi * gi;
        p[i] -= (lr * (m[i] / b1c)) / (std::sqrt(v[i] / b2c) + 1e-8);
      }
    };
    adam(w1, gw1, mw1, vw1, wd);
    adam(b1, gb1, mb1, vb1, 0.0);
    adam(w2, gw2, mw2, vw2, wd);
    adam(b2, gb2, mb2, vb2, 0.0);
    adam(w3, gw3, mw3, vw3, wd);
    mb3 = 0.9 * mb3 + 0.1 * gb3;
    vb3 = 0.999 * vb3 + 0.001 * gb3 * gb3;
    b3 -= (lr * (mb3 / b1c)) / (std::sqrt(vb3 / b2c) + 1e-8);
  }

  void save_json(const std::string& path, int trained_hands, double red_pct, double blend) const {
    auto write_arr = [](std::ofstream& os, const std::vector<double>& a) {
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
        << "  \"maxResidual\": " << MAX_RESIDUAL << ",\n"
        << "  \"blendWeight\": " << std::fixed << std::setprecision(2) << blend << ",\n"
        << "  \"trainedHands\": " << trained_hands << ",\n"
        << "  \"validationMseReductionPct\": " << std::setprecision(2) << red_pct << ",\n"
        << "  \"w1\": "; write_arr(ofs, w1); ofs << ",\n"
        << "  \"b1\": "; write_arr(ofs, b1); ofs << ",\n"
        << "  \"w2\": "; write_arr(ofs, w2); ofs << ",\n"
        << "  \"b2\": "; write_arr(ofs, b2); ofs << ",\n"
        << "  \"w3\": "; write_arr(ofs, w3); ofs << ",\n"
        << "  \"b3\": " << std::setprecision(5) << b3 << "\n"
        << "}\n";
  }
};

int main(int argc, char** argv) {
  int train_hands = 300000;
  int val_hands = 15000;
  int epochs = 25;
  int batch_size = 512;
  double blend = 0.65;
  std::string out_path = "mlp-weights.json";

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nv = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--hands") train_hands = std::atoi(nv().c_str());
    else if (a == "--val-hands") val_hands = std::atoi(nv().c_str());
    else if (a == "--epochs") epochs = std::atoi(nv().c_str());
    else if (a == "--batch") batch_size = std::atoi(nv().c_str());
    else if (a == "--blend") blend = std::atof(nv().c_str());
    else if (a == "--out") out_path = nv();
  }

  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  std::cout << "=== Pişti AI: C++17 OpenMP Tiny Residual MLP (24->32->16->1) Eğitimi ===\n";
  std::cout << "Thread: " << threads << " | Eğitim: " << train_hands << " el | Doğrulama: " << val_hands << " el\n";

  auto t0 = std::chrono::steady_clock::now();
  auto train_data = generate_hands_parallel(train_hands, 100001u);
  auto val_data = generate_hands_parallel(val_hands, 9000001u);
  double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("Veri üretildi: %zu eğitim + %zu doğrulama pozisyonu (%.2fs)\n",
              train_data.size(), val_data.size(), gen_s);

  MlpModel model(20261225u);
  MlpModel best_model = model;
  auto [base_mse, init_mse] = model.eval_mse(val_data);
  double best_mse = init_mse;
  double best_red = 0.0;
  std::printf("Başlangıç Val MSE: Taban=%.4f | MLP=%.4f\n", base_mse, init_mse);

  uint32_t shuf_rng = 424242u;
  for (int ep = 1; ep <= epochs; ep++) {
    for (size_t i = train_data.size() - 1; i > 0; i--) {
      size_t j = rng_next(&shuf_rng) % (i + 1);
      std::swap(train_data[i], train_data[j]);
    }
    double lr = 0.0006 * (0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.14159265358979 * (ep - 1) / epochs)));
    for (size_t i = 0; i < train_data.size(); i += static_cast<size_t>(batch_size)) {
      size_t cnt = std::min(static_cast<size_t>(batch_size), train_data.size() - i);
      model.train_batch(train_data, i, cnt, lr, 3e-3);
    }
    auto [bm, mm] = model.eval_mse(val_data);
    double red = ((bm - mm) / bm) * 100.0;
    if (mm < best_mse) {
      best_mse = mm;
      best_red = red;
      best_model = model;
    }
    if (ep == 1 || ep % 5 == 0 || ep == epochs) {
      std::printf("Epoch %02d/%d | lr=%.4f | Val MSE=%.4f (Taban %.4f, İyileşme %+.2f%%)\n",
                  ep, epochs, lr, mm, bm, red);
    }
  }

  best_model.save_json(out_path, train_hands, best_red, blend);
  double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("\n✓ Tamamlandı (%.1fs) · En iyi Val MSE iyileşmesi: %+.2f%% · Kaydedildi: %s\n",
              total_s, best_red, out_path.c_str());
  std::cout << "Projeye uygulamak için:\n  npm run apply:mlp-weights -- native-trainer/" << out_path << " --write\n";
  return 0;
}
