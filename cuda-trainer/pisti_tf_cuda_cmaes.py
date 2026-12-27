#!/usr/bin/env python3
"""
Pişti AI — TensorFlow CUDA-Accelerated League Self-Play + CMA-ES Optimizer
==========================================================================

1:1 TensorFlow 2.x (GPU/CUDA) vectorized implementation of the Pişti engine,
Bayesian opponent hand deduction, Match Equity win-probability model, 2-ply
Expectiminimax lookahead, dynamic score-pressure aggression, and Hansen CMA-ES.

Uses ONLY `tensorflow` + `numpy` (bundled with TF) + Python standard library.
No PyTorch required!

Example usage in your existing TensorFlow GPU venv:
  python pisti_tf_cuda_cmaes.py --gens 40 --pop 16 --matches-per-opp 128 --holdout-pairs 1024
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# Silence noisy TF C++ info logs before importing tensorflow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

# =============================================================================
# 1. Parameter Space (1:1 match with src/ai/evaluator.ts BaseEvalWeights)
# =============================================================================

PARAM_SPECS: List[Tuple[str, float, float, float]] = [
    ("jackHoldBonus", 0.30, 3.20, 1.45),
    ("oppJackPenalty", 0.30, 3.00, 1.35),
    ("oppPistiPenalty", 0.35, 1.80, 0.92),
    ("ownPistiOpportunity", 0.15, 1.50, 0.55),
    ("oppSingleTakePenalty", 0.20, 1.40, 0.65),
    ("oppMultiTakePenalty", 0.20, 1.50, 0.70),
    ("ownMultiTakeBonus", 0.10, 1.30, 0.45),
    ("cardCountStep", 0.04, 0.35, 0.14),
    ("pileCardBonus", 0.04, 0.45, 0.18),
    ("lastCapturerBonus", 0.02, 0.90, 0.15),
    ("deadCardBonus", 0.05, 1.20, 0.35),
]

PARAM_NAMES = [p[0] for p in PARAM_SPECS]
DIM = len(PARAM_SPECS)

EMPTY_CARD = 52
EMPTY_RANK = 13
RANK_ACE = 0
RANK_JACK = 10
DIAMOND_10_ID = 2 * 13 + 9  # 35 (+3 pts)
CLUB_2_ID = 3 * 13 + 1      # 40 (+2 pts)
SQRT2 = math.sqrt(2.0)


def default_weights_dict() -> Dict[str, float]:
    return {name: default for name, _, _, default in PARAM_SPECS}


def weights_dict_to_np(w: Dict[str, float]) -> np.ndarray:
    return np.array([w[name] for name in PARAM_NAMES], dtype=np.float32)


def weights_to_normalized(w: Dict[str, float]) -> np.ndarray:
    vals = [
        max(0.0, min(1.0, (w[name] - lo) / (hi - lo)))
        for name, lo, hi, _ in PARAM_SPECS
    ]
    return np.array(vals, dtype=np.float64)


def normalized_to_weights_dict(u: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for i, (name, lo, hi, _) in enumerate(PARAM_SPECS):
        clamped = max(0.0, min(1.0, float(u[i])))
        out[name] = round(lo + clamped * (hi - lo), 4)
    return out


def normalized_batch_to_weights_np(u_batch: np.ndarray) -> np.ndarray:
    lo = np.array([p[1] for p in PARAM_SPECS], dtype=np.float32)
    hi = np.array([p[2] for p in PARAM_SPECS], dtype=np.float32)
    u_clamped = np.clip(u_batch.astype(np.float32), 0.0, 1.0)
    return lo + u_clamped * (hi - lo)


# =============================================================================
# 2. Vectorized TensorFlow Math Helpers
# =============================================================================

def normal_cdf(z: tf.Tensor) -> tf.Tensor:
    return 0.5 * (1.0 + tf.math.erf(z / SQRT2))


def compute_match_win_prob(
    my_score: tf.Tensor,
    opp_score: tf.Tensor,
    target_score: int,
    remaining_deck_cards: int,
    remaining_hand_plays: tf.Tensor,
    is_exact_hand_end: bool,
) -> tf.Tensor:
    """Exact 1:1 TF mirror of computeMatchWinProbability() in src/ai/evaluator.ts."""
    HAND_AVG_PTS = 15.5
    HAND_DIFF_SD = 16.5
    lead = my_score - opp_score

    if is_exact_hand_end:
        if target_score == 0:
            return tf.where(lead > 0.0, 1.0, tf.where(lead < 0.0, 0.0, 0.5))

        t_f = float(target_score)
        reached = (my_score >= t_f) | (opp_score >= t_f)
        exact_res = tf.where(lead > 0.0, 1.0, tf.where(lead < 0.0, 0.0, 0.5))

        d_me = tf.maximum(0.0, t_f - my_score)
        d_opp = tf.maximum(0.0, t_f - opp_score)
        min_d = tf.minimum(d_me, d_opp)
        future_hands = tf.maximum(0.65, min_d / HAND_AVG_PTS + 0.35)
        sigma_match = HAND_DIFF_SD * tf.sqrt(future_hands)
        cont_res = normal_cdf(lead / sigma_match)
        return tf.where(reached, exact_res, cont_res)

    rem_frac = tf.clip_by_value(
        (float(remaining_deck_cards) + remaining_hand_plays) / 48.0, 0.02, 1.0
    )
    sigma_in_hand = tf.maximum(1.8, HAND_DIFF_SD * tf.sqrt(rem_frac))

    if target_score == 0:
        return normal_cdf(lead / sigma_in_hand)

    t_f = float(target_score)
    expected_rem_each = rem_frac * 14.5
    proj_my_end = my_score + expected_rem_each
    proj_opp_end = opp_score + expected_rem_each
    dist_to_finish = tf.minimum(t_f - proj_my_end, t_f - proj_opp_end)

    p_finish = normal_cdf(-dist_to_finish / tf.maximum(2.2, sigma_in_hand * 0.7))
    eq_finish = normal_cdf(lead / sigma_in_hand)

    extra_hands = tf.maximum(0.65, tf.maximum(0.0, dist_to_finish) / HAND_AVG_PTS + 0.35)
    sigma_continue = tf.sqrt(
        sigma_in_hand * sigma_in_hand + extra_hands * (HAND_DIFF_SD * HAND_DIFF_SD)
    )
    eq_continue = normal_cdf(lead / sigma_continue)

    return p_finish * eq_finish + (1.0 - p_finish) * eq_continue


def prob_at_least_one_tf(
    pool_size: tf.Tensor,
    targets: tf.Tensor,
    draws: tf.Tensor,
) -> tf.Tensor:
    """Exact hypergeometric P(X >= 1) for draws in {0..4}, branchless for TF GPU."""
    pool = tf.maximum(1.0, tf.cast(pool_size, tf.float32))
    t = tf.maximum(0.0, tf.cast(targets, tf.float32))
    d = tf.cast(draws, tf.float32)

    prob_zero = tf.ones_like(t)
    for i in range(4):
        active = float(i) < d
        numer = tf.maximum(0.0, pool - t - float(i))
        denom = tf.maximum(1.0, pool - float(i))
        prob_zero = prob_zero * tf.where(active, numer / denom, tf.ones_like(t))

    prob = tf.clip_by_value(1.0 - prob_zero, 0.0, 1.0)
    prob = tf.where((t <= 0.0) | (d <= 0.0), tf.zeros_like(prob), prob)
    prob = tf.where((t > 0.0) & (d >= pool), tf.ones_like(prob), prob)
    return prob


def prob_at_least_one_weighted_tf(
    unseen_by_rank: tf.Tensor,  # [B, 13]
    bayesian_w: tf.Tensor,      # [B, 13]
    target_rank: tf.Tensor,     # [B, ...] int32 in 0..13
    draws: tf.Tensor,           # [B, ...] float32/int32 in 0..4
) -> tf.Tensor:
    """Fast GPU Bayesian posterior P(opp holds >= 1 of target_rank)."""
    B = tf.shape(unseen_by_rank)[0]
    orig_shape = tf.shape(target_rank)
    flat_rank = tf.reshape(target_rank, [B, -1])
    safe_rank = tf.clip_by_value(flat_rank, 0, 12)
    is_valid_rank = flat_rank < 13

    n_total = tf.maximum(1.0, tf.reduce_sum(unseen_by_rank, axis=1, keepdims=True))  # [B, 1]
    w_total = tf.maximum(
        1e-6, tf.reduce_sum(unseen_by_rank * bayesian_w, axis=1, keepdims=True)
    )
    w_bar = w_total / n_total

    t_cnt = tf.gather(unseen_by_rank, safe_rank, batch_dims=1)
    t_w = tf.gather(bayesian_w, safe_rank, batch_dims=1)

    t_eff = tf.minimum(n_total, t_cnt * (t_w / tf.maximum(1e-6, w_bar)))
    flat_draws = tf.cast(tf.reshape(draws, [B, -1]), tf.float32)

    pigeonhole = (t_cnt > 0.0) & (t_cnt > (n_total - flat_draws))
    prob = prob_at_least_one_tf(tf.broadcast_to(n_total, tf.shape(t_eff)), t_eff, flat_draws)
    prob = tf.where(pigeonhole, tf.ones_like(prob), prob)
    prob = tf.where(is_valid_rank & (t_cnt > 0.0), prob, tf.zeros_like(prob))
    return tf.reshape(prob, orig_shape)


# =============================================================================
# 3. Vectorized TensorFlow CUDA Pişti Engine + 2-Ply Bayesian Expectiminimax
# =============================================================================

class TfCudaPistiSimulator:
    def __init__(self, target_score: int = 101, jack_pisti_points: int = 20):
        self.target_score = int(target_score)
        self.jack_pisti_points = float(jack_pisti_points)

        ranks = [c % 13 for c in range(52)] + [EMPTY_RANK]
        pts = []
        for c in range(52):
            r = c % 13
            if c == DIAMOND_10_ID:
                pts.append(3.0)
            elif c == CLUB_2_ID:
                pts.append(2.0)
            elif r == RANK_ACE or r == RANK_JACK:
                pts.append(1.0)
            else:
                pts.append(0.0)
        pts.append(0.0)

        self.card_rank = tf.constant(ranks, dtype=tf.int32)
        self.card_points = tf.constant(pts, dtype=tf.float32)

    def _build_profile_tensors(
        self, base_w: tf.Tensor, eff_aggr: tf.Tensor
    ) -> Dict[str, tf.Tensor]:
        a = (tf.clip_by_value(eff_aggr, 0.0, 100.0) - 50.0) / 50.0

        w_jack = base_w[:, 0]
        w_opp_jack = base_w[:, 1]
        w_opp_pisti = base_w[:, 2]
        w_own_pisti = base_w[:, 3]
        w_opp_single = base_w[:, 4]
        w_opp_multi = base_w[:, 5]
        w_own_multi = base_w[:, 6]
        w_card_step = base_w[:, 7]
        w_pile_bonus = base_w[:, 8]
        w_last_cap = base_w[:, 9]
        w_dead = base_w[:, 10]

        jack_delta = tf.minimum(1.1, w_jack * 0.76)
        opp_pisti_delta = tf.minimum(0.44, w_opp_pisti * 0.48)
        dead_delta = tf.minimum(0.22, w_dead * 0.63)

        own_pisti_neg = tf.minimum(0.20, w_own_pisti * 0.40)
        card_step_neg = tf.minimum(0.06, w_card_step * 0.45)
        last_cap_neg = tf.minimum(0.10, w_last_cap * 0.65)

        return {
            "a": a,
            "jackHoldBonus": tf.maximum(0.10, w_jack - a * jack_delta),
            "oppJackPenalty": tf.maximum(0.10, w_opp_jack),
            "oppPistiPenalty": tf.maximum(0.20, w_opp_pisti - a * opp_pisti_delta),
            "ownPistiOpportunity": tf.maximum(
                0.15, w_own_pisti + tf.where(a >= 0.0, a * 0.42, a * own_pisti_neg)
            ),
            "oppSingleTakePenalty": tf.maximum(0.15, w_opp_single - a * 0.15),
            "oppMultiTakePenalty": tf.maximum(0.15, w_opp_multi - a * 0.14),
            "ownMultiTakeBonus": tf.maximum(0.10, w_own_multi + a * 0.22),
            "cardCountStep": tf.maximum(
                0.04, w_card_step + tf.where(a >= 0.0, a * 0.10, a * card_step_neg)
            ),
            "cardMajorityCap": 2.6 + a * 0.55,
            "pileCardBonus": tf.maximum(0.04, w_pile_bonus + a * 0.09),
            "lastCapturerBonus": tf.maximum(
                0.03, w_last_cap + tf.where(a >= 0.0, a * 0.50, a * last_cap_neg)
            ),
            "deadCardBonus": tf.maximum(0.05, w_dead - a * dead_delta),
            "pairTrapBonus": tf.maximum(0.0, a) * 0.45,
            "pointCardHoldBonus": tf.maximum(0.0, a) * 0.32,
            "expectimaxRiskShift": a * 0.24,
        }

    def _compute_effective_aggression(
        self,
        base_aggr: tf.Tensor,
        my_match_score: tf.Tensor,
        opp_match_score: tf.Tensor,
        my_known_hand_pts: tf.Tensor,
        opp_known_hand_pts: tf.Tensor,
    ) -> tf.Tensor:
        my_proj = my_match_score + my_known_hand_pts
        opp_proj = opp_match_score + opp_known_hand_pts
        deficit = tf.maximum(0.0, opp_proj - my_proj)

        if self.target_score == 0:
            raw_boost = deficit * 1.5
        else:
            opp_dist = tf.maximum(0.0, float(self.target_score) - opp_proj)
            urgency = tf.where(
                opp_dist <= 30.0,
                1.0 + ((30.0 - opp_dist) / 30.0) * 0.45,
                tf.ones_like(opp_dist),
            )
            raw_boost = deficit * 0.85 * urgency

        boost = tf.where(
            deficit > 0.0,
            tf.clip_by_value(tf.round(raw_boost), 0.0, 35.0),
            tf.zeros_like(deficit),
        )
        return tf.clip_by_value(base_aggr + boost, 0.0, 100.0)

    def _evaluate_leaf_states(
        self,
        my_pts: tf.Tensor,           # [B, 4, 3]
        opp_pts: tf.Tensor,          # [B, 4, 3]
        my_cnt: tf.Tensor,           # [B, 4, 3] int32
        opp_cnt: tf.Tensor,          # [B, 4, 3] int32
        pile_len: tf.Tensor,         # [B, 4, 3] int32
        pile_vis_pts: tf.Tensor,     # [B, 4, 3]
        pile_is_init: tf.Tensor,     # [B, 4, 3] bool
        top_rank: tf.Tensor,         # [B, 4, 3] int32
        last_cap: tf.Tensor,         # [B, 4, 3] int32 (-1, 0, 1)
        next_is_opp: bool,
        my_rem_cards: tf.Tensor,     # [B, 4, 4] int32
        my_rem_count: int,
        opp_rem_count: int,
        remaining_deck: int,
        is_exact_end: bool,
        my_match_base: tf.Tensor,    # [B]
        opp_match_base: tf.Tensor,   # [B]
        unseen_by_rank: tf.Tensor,   # [B, 13]
        bayesian_w: tf.Tensor,       # [B, 13]
        use_counting: tf.Tensor,     # [B] bool
        use_bayesian: tf.Tensor,     # [B] bool
        use_equity: tf.Tensor,       # [B] bool
        prof: Dict[str, tf.Tensor],
    ) -> tf.Tensor:
        def b3(x: tf.Tensor) -> tf.Tensor:
            return tf.reshape(x, [-1, 1, 1])

        if is_exact_end:
            rem_pts = pile_vis_pts + tf.where(pile_is_init, 0.75, 0.0)
            m_pts = my_pts + tf.where((pile_len > 0) & tf.equal(last_cap, 0), rem_pts, 0.0)
            o_pts = opp_pts + tf.where((pile_len > 0) & tf.equal(last_cap, 1), rem_pts, 0.0)
            m_cnt = my_cnt + tf.where((pile_len > 0) & tf.equal(last_cap, 0), pile_len, 0)
            o_cnt = opp_cnt + tf.where((pile_len > 0) & tf.equal(last_cap, 1), pile_len, 0)
            m_pts = m_pts + tf.where(m_cnt > o_cnt, 3.0, 0.0)
            o_pts = o_pts + tf.where(o_cnt > m_cnt, 3.0, 0.0)
            raw_diff = m_pts - o_pts
            eq = compute_match_win_prob(
                b3(my_match_base) + m_pts,
                b3(opp_match_base) + o_pts,
                self.target_score,
                0,
                tf.zeros_like(raw_diff),
                is_exact_hand_end=True,
            )
            eq_score = (eq - 0.5) * 64.0 + 0.35 * raw_diff
            return tf.where(b3(use_equity), eq_score, raw_diff)

        B = tf.shape(unseen_by_rank)[0]
        base_diff = my_pts - opp_pts
        score = base_diff

        # Card majority progress (+3 for >= 27)
        cnt_diff = tf.cast(my_cnt - opp_cnt, tf.float32)
        cap = b3(prof["cardMajorityCap"])
        prog = tf.clip_by_value(cnt_diff * b3(prof["cardCountStep"]), -cap, cap)
        maj = tf.where(
            my_cnt >= 27,
            3.0,
            tf.where(opp_cnt >= 27, -3.0, prog),
        )
        score = score + maj

        # Table pile valuation
        has_pile = pile_len > 0
        pile_pts = pile_vis_pts + tf.where(pile_is_init, 0.75, 0.0)
        pile_card_bonus = tf.cast(pile_len, tf.float32) * b3(prof["pileCardBonus"])

        next_hand_size = opp_rem_count if next_is_opp else my_rem_count
        eff_draws_val = float(next_hand_size if next_hand_size > 0 else 4)
        eff_draws_3 = tf.fill(tf.shape(pile_len), eff_draws_val)

        unseen_pool = tf.maximum(1.0, tf.reduce_sum(unseen_by_rank, axis=1))  # [B]
        eff_pool_3 = tf.maximum(eff_draws_3, b3(unseen_pool))

        safe_top = tf.clip_by_value(top_rank, 0, 12)
        flat_top = tf.reshape(safe_top, [B, 12])
        unseen_matches = tf.reshape(
            tf.gather(unseen_by_rank, flat_top, batch_dims=1), tf.shape(top_rank)
        )
        unseen_matches = tf.where(top_rank < 13, unseen_matches, 0.0)
        unseen_jacks = tf.broadcast_to(b3(unseen_by_rank[:, RANK_JACK]), tf.shape(top_rank))

        match_prob_u = prob_at_least_one_tf(eff_pool_3, unseen_matches, eff_draws_3)
        jack_prob_u = prob_at_least_one_tf(eff_pool_3, unseen_jacks, eff_draws_3)

        if next_is_opp and next_hand_size > 0:
            match_prob_b = prob_at_least_one_weighted_tf(
                unseen_by_rank, bayesian_w, top_rank, eff_draws_3
            )
            jack_prob_b = prob_at_least_one_weighted_tf(
                unseen_by_rank, bayesian_w, tf.fill(tf.shape(top_rank), RANK_JACK), eff_draws_3
            )
            match_prob_c = tf.where(b3(use_bayesian), match_prob_b, match_prob_u)
            jack_prob_c = tf.where(b3(use_bayesian), jack_prob_b, jack_prob_u)
        else:
            match_prob_c = match_prob_u
            jack_prob_c = jack_prob_u

        naive_match = tf.minimum(0.65, (3.0 / 44.0) * eff_draws_3)
        naive_jack = tf.minimum(0.65, (4.0 / 44.0) * eff_draws_3)
        match_prob = tf.where(b3(use_counting), match_prob_c, naive_match)
        jack_prob = tf.where(b3(use_counting), jack_prob_c, naive_jack)

        pisti_val = tf.where(tf.equal(top_rank, RANK_JACK), self.jack_pisti_points, 10.0)
        exp_pisti = match_prob * pisti_val
        exp_single_take = tf.minimum(1.0, match_prob + jack_prob) * (pile_pts + 0.36)

        take_prob = tf.minimum(1.0, match_prob + jack_prob * 0.85)
        pile_val = pile_pts + pile_card_bonus

        if next_is_opp:
            single_delta = -(
                exp_pisti * b3(prof["oppPistiPenalty"])
                + exp_single_take * b3(prof["oppSingleTakePenalty"])
            )
            multi_delta = -(take_prob * pile_val * b3(prof["oppMultiTakePenalty"]))
        else:
            single_delta = (
                exp_pisti * b3(prof["ownPistiOpportunity"])
                + exp_single_take * b3(prof["ownMultiTakeBonus"])
            )
            multi_delta = take_prob * pile_val * b3(prof["ownMultiTakeBonus"])

        table_delta = tf.where(
            has_pile, tf.where(tf.equal(pile_len, 1), single_delta, multi_delta), 0.0
        )
        score = score + table_delta

        # Hand quality bonus for remaining cards [B, 4, 4]
        rem_valid = my_rem_cards < EMPTY_CARD
        rem_ranks = tf.gather(self.card_rank, my_rem_cards)
        rem_pts = tf.gather(self.card_points, my_rem_cards)
        is_rem_jack = rem_valid & tf.equal(rem_ranks, RANK_JACK)
        is_rem_nonjack = rem_valid & tf.not_equal(rem_ranks, RANK_JACK)

        safe_rem = tf.reshape(tf.clip_by_value(rem_ranks, 0, 12), [B, 16])
        rem_unseen = tf.reshape(
            tf.gather(unseen_by_rank, safe_rem, batch_dims=1), [B, 4, 4]
        )
        is_dead = is_rem_nonjack & (rem_unseen <= 0.0) & tf.reshape(use_counting, [B, 1, 1])

        hand_bonus = (
            tf.reduce_sum(tf.cast(is_rem_jack, tf.float32), axis=2)
            * tf.reshape(prof["jackHoldBonus"], [B, 1])
            + tf.reduce_sum(tf.cast(is_dead, tf.float32), axis=2)
            * tf.reshape(prof["deadCardBonus"], [B, 1])
            + tf.reduce_sum(rem_pts * tf.cast(is_rem_nonjack, tf.float32), axis=2)
            * tf.reshape(prof["pointCardHoldBonus"], [B, 1])
        )  # [B, 4]

        pair_count = tf.zeros([B, 4], dtype=tf.float32)
        for c1 in range(4):
            for c2 in range(c1 + 1, 4):
                same = (
                    is_rem_nonjack[:, :, c1]
                    & is_rem_nonjack[:, :, c2]
                    & tf.equal(rem_ranks[:, :, c1], rem_ranks[:, :, c2])
                )
                pair_count = pair_count + tf.cast(same, tf.float32)
        hand_bonus = hand_bonus + tf.cast(pair_count > 0.0, tf.float32) * tf.reshape(
            prof["pairTrapBonus"], [B, 1]
        )

        opp_exp_jacks = tf.where(
            use_counting,
            (unseen_by_rank[:, RANK_JACK] / unseen_pool) * float(opp_rem_count),
            (4.0 / 44.0) * float(opp_rem_count),
        )
        opp_jack_pen = opp_exp_jacks * prof["oppJackPenalty"]

        score = score + tf.expand_dims(hand_bonus, axis=2) - b3(opp_jack_pen)

        lc_delta = tf.where(
            tf.equal(last_cap, 0),
            b3(prof["lastCapturerBonus"]),
            tf.where(tf.equal(last_cap, 1), -b3(prof["lastCapturerBonus"]), 0.0),
        )
        score = score + lc_delta

        extra_h = score - base_diff
        rem_plays = tf.fill(tf.shape(score), float(my_rem_count + opp_rem_count))
        eq = compute_match_win_prob(
            b3(my_match_base) + my_pts + 0.5 * extra_h,
            b3(opp_match_base) + opp_pts - 0.5 * extra_h,
            self.target_score,
            remaining_deck,
            rem_plays,
            is_exact_hand_end=False,
        )
        eq_score = (eq - 0.5) * 64.0 + 0.35 * score
        return tf.where(b3(use_equity), eq_score, score)

    def _choose_actions(
        self,
        my_hand: tf.Tensor,          # [B, 4]
        my_hand_size: int,
        opp_hand_size: int,
        pile_len: tf.Tensor,         # [B]
        pile_top_rank: tf.Tensor,    # [B]
        pile_vis_pts: tf.Tensor,     # [B]
        pile_is_init: tf.Tensor,     # [B]
        my_known_pts: tf.Tensor,     # [B]
        opp_known_pts: tf.Tensor,    # [B]
        my_cnt: tf.Tensor,           # [B]
        opp_cnt: tf.Tensor,          # [B]
        last_cap_rel: tf.Tensor,     # [B]
        remaining_deck: int,
        is_final_deal: bool,
        my_match_base: tf.Tensor,    # [B]
        opp_match_base: tf.Tensor,   # [B]
        unseen_by_rank: tf.Tensor,   # [B, 13]
        bayesian_w: tf.Tensor,       # [B, 13]
        base_w: tf.Tensor,           # [B, 11]
        base_aggr: tf.Tensor,        # [B]
        mode: tf.Tensor,             # [B] 0=beginner, 1=intermediate, 2=hard/bayesian
        noise_seed: tf.Tensor,       # [2] int32
    ) -> tf.Tensor:
        B = tf.shape(my_hand)[0]
        use_counting = mode >= 1
        use_bayesian = mode >= 2
        use_equity = mode >= 1
        is_beginner = tf.equal(mode, 0)

        eff_aggr = self._compute_effective_aggression(
            base_aggr, my_match_base, opp_match_base, my_known_pts, opp_known_pts
        )
        prof = self._build_profile_tensors(base_w, eff_aggr)

        # ---- PLY 1: Simulate all 4 candidate moves [B, 4] ----
        valid_slot = my_hand < EMPTY_CARD
        c_rank = tf.gather(self.card_rank, my_hand)
        c_pts = tf.gather(self.card_points, my_hand)

        p_len = tf.broadcast_to(tf.expand_dims(pile_len, 1), [B, 4])
        p_top = tf.broadcast_to(tf.expand_dims(pile_top_rank, 1), [B, 4])
        p_vpts = tf.broadcast_to(tf.expand_dims(pile_vis_pts, 1), [B, 4])
        p_init = tf.broadcast_to(tf.expand_dims(pile_is_init, 1), [B, 4])

        has_pile = p_len > 0
        is_match = has_pile & tf.equal(c_rank, p_top)
        is_jack = tf.equal(c_rank, RANK_JACK)
        is_capture = has_pile & (is_match | is_jack)
        is_single = tf.equal(p_len, 1)
        is_jack_pisti = is_single & is_match & is_jack & (self.jack_pisti_points > 0.0)
        is_norm_pisti = is_single & is_match & (~is_jack)
        pisti_bonus = tf.where(
            is_jack_pisti,
            self.jack_pisti_points,
            tf.where(is_norm_pisti, 10.0, 0.0),
        )

        pile_exp_pts = p_vpts + tf.where(p_init, 0.75, 0.0)
        gain_pts = tf.where(is_capture, pile_exp_pts + c_pts + pisti_bonus, 0.0)
        gain_cnt = tf.where(is_capture, p_len + 1, 0)

        p1_my_pts = tf.expand_dims(my_known_pts, 1) + gain_pts
        p1_opp_pts = tf.broadcast_to(tf.expand_dims(opp_known_pts, 1), [B, 4])
        p1_my_cnt = tf.expand_dims(my_cnt, 1) + gain_cnt
        p1_opp_cnt = tf.broadcast_to(tf.expand_dims(opp_cnt, 1), [B, 4])
        p1_pile_len = tf.where(is_capture, 0, p_len + 1)
        p1_pile_vpts = tf.where(is_capture, 0.0, p_vpts + c_pts)
        p1_pile_init = tf.where(is_capture, False, p_init)
        p1_top_rank = tf.where(is_capture, EMPTY_RANK, c_rank)
        p1_last_cap = tf.where(
            is_capture, 0, tf.broadcast_to(tf.expand_dims(last_cap_rel, 1), [B, 4])
        )

        # Remaining hand cards after playing slot i: [B, 4, 4]
        diag_mask = tf.eye(4, dtype=tf.bool)  # [4, 4]
        my_rem_cards = tf.where(
            tf.expand_dims(diag_mask, 0),
            EMPTY_CARD,
            tf.broadcast_to(tf.expand_dims(my_hand, 1), [B, 4, 4]),
        )
        my_rem_count = max(0, my_hand_size - 1)

        # ---- PLY 2: Opponent 3-Branch Chance Node [B, 4, 3] ----
        opp_has_cards = opp_hand_size > 0
        opp_draws = tf.fill([B, 4], float(opp_hand_size))
        unseen_pool = tf.maximum(1.0, tf.reduce_sum(unseen_by_rank, axis=1, keepdims=True))
        eff_pool = tf.maximum(opp_draws, unseen_pool)

        safe_p1_top = tf.clip_by_value(p1_top_rank, 0, 12)
        unseen_m = tf.gather(unseen_by_rank, safe_p1_top, batch_dims=1)
        unseen_m = tf.where(p1_top_rank < 13, unseen_m, 0.0)
        unseen_j = tf.broadcast_to(tf.expand_dims(unseen_by_rank[:, RANK_JACK], 1), [B, 4])

        p_match_u = prob_at_least_one_tf(eff_pool, unseen_m, opp_draws)
        p_jack_u = prob_at_least_one_tf(eff_pool, unseen_j, opp_draws)

        p_match_b = prob_at_least_one_weighted_tf(
            unseen_by_rank, bayesian_w, p1_top_rank, opp_draws
        )
        p_jack_b = prob_at_least_one_weighted_tf(
            unseen_by_rank, bayesian_w, tf.fill([B, 4], RANK_JACK), opp_draws
        )

        use_b_2 = tf.expand_dims(use_bayesian, 1)
        p_match_c = tf.where(use_b_2, p_match_b, p_match_u)
        p_jack_c = tf.where(use_b_2, p_jack_b, p_jack_u)

        naive_m = tf.minimum(0.65, (3.0 / 44.0) * opp_draws)
        naive_j = tf.minimum(0.65, (4.0 / 44.0) * opp_draws)
        p_match_raw = tf.where(tf.expand_dims(use_counting, 1), p_match_c, naive_m)
        p_jack_raw = tf.where(tf.expand_dims(use_counting, 1), p_jack_c, naive_j)

        p1_has_pile = p1_pile_len > 0
        if opp_has_cards:
            p_match = tf.where(p1_has_pile, p_match_raw, 0.0)
            p_jack_only = tf.where(
                p1_has_pile & tf.not_equal(p1_top_rank, RANK_JACK),
                (1.0 - p_match) * p_jack_raw,
                0.0,
            )
            p_miss = tf.maximum(0.0, 1.0 - p_match - p_jack_only)
        else:
            p_match = tf.zeros([B, 4], dtype=tf.float32)
            p_jack_only = tf.zeros([B, 4], dtype=tf.float32)
            p_miss = tf.ones([B, 4], dtype=tf.float32)

        p1_pile_exp = p1_pile_vpts + tf.where(p1_pile_init, 0.75, 0.0)
        opp_match_card_pts = tf.where(
            tf.equal(p1_top_rank, RANK_ACE) | tf.equal(p1_top_rank, RANK_JACK), 1.0, 0.0
        )
        opp_pisti_bonus = tf.where(
            tf.equal(p1_pile_len, 1),
            tf.where(tf.equal(p1_top_rank, RANK_JACK), self.jack_pisti_points, 10.0),
            0.0,
        )

        # Branch 0: Opp matches
        b0_opp_pts = p1_opp_pts + p1_pile_exp + opp_match_card_pts + opp_pisti_bonus
        b0_opp_cnt = p1_opp_cnt + p1_pile_len + 1
        b0_pile_len = tf.zeros_like(p1_pile_len)
        b0_pile_vpts = tf.zeros_like(p1_pile_vpts)
        b0_pile_init = tf.zeros_like(p1_pile_init)
        b0_top_rank = tf.fill([B, 4], EMPTY_RANK)
        b0_last_cap = tf.ones_like(p1_last_cap)

        # Branch 1: Opp plays Jack
        b1_opp_pts = p1_opp_pts + p1_pile_exp + 1.0
        b1_opp_cnt = p1_opp_cnt + p1_pile_len + 1
        b1_pile_len = tf.zeros_like(p1_pile_len)
        b1_pile_vpts = tf.zeros_like(p1_pile_vpts)
        b1_pile_init = tf.zeros_like(p1_pile_init)
        b1_top_rank = tf.fill([B, 4], EMPTY_RANK)
        b1_last_cap = tf.ones_like(p1_last_cap)

        # Branch 2: Opp misses / drops neutral card (or no-op if opp_hand_size == 0)
        b2_opp_pts = p1_opp_pts
        b2_opp_cnt = p1_opp_cnt
        if opp_has_cards:
            b2_pile_len = p1_pile_len + 1
            b2_top_rank = tf.where(tf.equal(p1_top_rank, 5), 7, 5)
        else:
            b2_pile_len = p1_pile_len
            b2_top_rank = p1_top_rank
        b2_pile_vpts = p1_pile_vpts
        b2_pile_init = p1_pile_init
        b2_last_cap = p1_last_cap

        st_my_pts = tf.broadcast_to(tf.expand_dims(p1_my_pts, 2), [B, 4, 3])
        st_opp_pts = tf.stack([b0_opp_pts, b1_opp_pts, b2_opp_pts], axis=2)
        st_my_cnt = tf.broadcast_to(tf.expand_dims(p1_my_cnt, 2), [B, 4, 3])
        st_opp_cnt = tf.stack([b0_opp_cnt, b1_opp_cnt, b2_opp_cnt], axis=2)
        st_pile_len = tf.stack([b0_pile_len, b1_pile_len, b2_pile_len], axis=2)
        st_pile_vpts = tf.stack([b0_pile_vpts, b1_pile_vpts, b2_pile_vpts], axis=2)
        st_pile_init = tf.stack([b0_pile_init, b1_pile_init, b2_pile_init], axis=2)
        st_top_rank = tf.stack([b0_top_rank, b1_top_rank, b2_top_rank], axis=2)
        st_last_cap = tf.stack([b0_last_cap, b1_last_cap, b2_last_cap], axis=2)

        opp_rem_after = max(0, opp_hand_size - 1)
        is_exact_end = is_final_deal and (my_rem_count == 0) and (opp_rem_after == 0)
        next_turn_is_opp = not opp_has_cards

        branch_vals = self._evaluate_leaf_states(
            my_pts=st_my_pts,
            opp_pts=st_opp_pts,
            my_cnt=st_my_cnt,
            opp_cnt=st_opp_cnt,
            pile_len=st_pile_len,
            pile_vis_pts=st_pile_vpts,
            pile_is_init=st_pile_init,
            top_rank=st_top_rank,
            last_cap=st_last_cap,
            next_is_opp=next_turn_is_opp,
            my_rem_cards=my_rem_cards,
            my_rem_count=my_rem_count,
            opp_rem_count=opp_rem_after,
            remaining_deck=remaining_deck,
            is_exact_end=is_exact_end,
            my_match_base=my_match_base,
            opp_match_base=opp_match_base,
            unseen_by_rank=unseen_by_rank,
            bayesian_w=bayesian_w,
            use_counting=use_counting,
            use_bayesian=use_bayesian,
            use_equity=use_equity,
            prof=prof,
        )

        probs = tf.stack([p_match, p_jack_only, p_miss], axis=2)
        expected = tf.reduce_sum(probs * branch_vals, axis=2)

        active_b = probs > 0.001
        best_b = tf.reduce_max(tf.where(active_b, branch_vals, -1e9), axis=2)
        worst_b = tf.reduce_min(tf.where(active_b, branch_vals, 1e9), axis=2)
        shift = tf.expand_dims(prof["expectimaxRiskShift"], 1)
        multi_branch = tf.reduce_sum(tf.cast(active_b, tf.int32), axis=2) > 1
        shifted = tf.where(
            shift > 0.0,
            expected + shift * (best_b - expected),
            expected - (-shift) * (expected - worst_b),
        )
        cand_scores = tf.where(multi_branch, shifted, expected)

        # Root style bias
        a = tf.expand_dims(prof["a"], 1)
        is_any_pisti = is_norm_pisti | is_jack_pisti
        if my_hand_size >= 2:
            is_small_jack_cap = (
                is_capture & (~is_any_pisti) & is_jack & (p_len <= 3) & (p_vpts <= 1.0)
            )
            jack_cap_bias = tf.where(
                is_small_jack_cap,
                a * 0.95,
                tf.where(is_capture & is_jack, a * 0.35, tf.where(is_capture, tf.maximum(0.0, a) * 0.25, 0.0)),
            )
        else:
            jack_cap_bias = tf.where(is_capture, tf.maximum(0.0, a) * 0.25, 0.0)

        root_bias = tf.where(is_any_pisti, tf.maximum(0.0, a) * 0.45, jack_cap_bias)
        cand_scores = cand_scores + root_bias

        # Beginner stochastic error on non-Pişti moves
        noise = (tf.random.stateless_uniform([B, 4], seed=noise_seed, dtype=tf.float32) - 0.5) * 3.4
        apply_noise = tf.expand_dims(is_beginner, 1) & (~is_any_pisti)
        cand_scores = cand_scores + tf.where(apply_noise, noise, 0.0)

        cand_scores = tf.where(valid_slot, cand_scores, -1e9)
        return tf.argmax(cand_scores, axis=1, output_type=tf.int32)

    @tf.function(reduce_retracing=True)
    def _simulate_single_hand_compiled(
        self,
        decks: tf.Tensor,                 # [B, 52] int32
        hand_starter: tf.Tensor,          # [B] int32
        match_scores: tf.Tensor,          # [B, 2] float32
        weights_per_player: tf.Tensor,    # [B, 2, 11] float32
        base_aggr_per_player: tf.Tensor,  # [B, 2] float32
        mode_per_player: tf.Tensor,       # [B, 2] int32
        noise_seed_base: tf.Tensor,       # int32 scalar
    ) -> tf.Tensor:
        """
        Compiled CUDA graph executing 1 complete 48-ply Pişti hand for all B matches in lockstep.
        Returns `hand_pts` [B, 2] (including remaining table cards + 27+ card majority bonus).
        """
        B = tf.shape(decks)[0]

        init_hidden = decks[:, 0:3]
        init_hidden_ranks = tf.gather(self.card_rank, init_hidden)  # [B, 3]
        init_hidden_pts = tf.reduce_sum(tf.gather(self.card_points, init_hidden), axis=1)
        init_top_card = decks[:, 3]
        init_top_rank = tf.gather(self.card_rank, init_top_card)
        init_top_pts = tf.gather(self.card_points, init_top_card)

        pile_len = tf.fill([B], 4)
        pile_top_rank = init_top_rank
        pile_actual_pts = init_hidden_pts + init_top_pts
        pile_vis_pts = init_top_pts
        init_captured = tf.zeros([B], dtype=tf.bool)
        init_capturer = tf.fill([B], -1)

        hand_pts = tf.zeros([B, 2], dtype=tf.float32)
        hand_cnt = tf.zeros([B, 2], dtype=tf.int32)
        last_cap = tf.fill([B], -1)

        # Both players see initial 4th face-up table card
        init_top_oh = tf.one_hot(init_top_rank, depth=13, dtype=tf.float32)
        seen_by_rank = tf.stack([init_top_oh, init_top_oh], axis=1)  # [B, 2, 13]

        current_actor = hand_starter
        jack_mask_13 = tf.one_hot(tf.fill([B], RANK_JACK), depth=13, dtype=tf.bool)

        for deal_idx in range(6):
            dc = 4 + deal_idx * 8
            h0 = decks[:, dc : dc + 4]
            h1 = decks[:, dc + 4 : dc + 8]
            hands = tf.stack([h0, h1], axis=1)  # [B, 2, 4]
            bayesian_w = tf.ones([B, 2, 13], dtype=tf.float32)

            # Each player legally sees their own newly dealt 4 cards
            s0 = seen_by_rank[:, 0, :] + tf.reduce_sum(
                tf.one_hot(tf.gather(self.card_rank, h0), depth=13, dtype=tf.float32), axis=1
            )
            s1 = seen_by_rank[:, 1, :] + tf.reduce_sum(
                tf.one_hot(tf.gather(self.card_rank, h1), depth=13, dtype=tf.float32), axis=1
            )
            seen_by_rank = tf.stack([s0, s1], axis=1)

            rem_deck = 52 - (dc + 8)
            is_final_deal = rem_deck == 0

            for ply in range(8):
                # Deterministic remaining hand sizes in lockstep:
                # ply 0: (4,4), ply 1: (4,3), ply 2: (3,3), ..., ply 7: (1,0)
                actor_hsize = 4 - (ply // 2)
                opp_hsize = 4 - ((ply + 1) // 2)

                actor = current_actor
                opp = 1 - actor
                is_p0 = tf.equal(actor, 0)
                is_p0_2 = tf.expand_dims(is_p0, 1)

                actor_hand = tf.gather(hands, actor, batch_dims=1)
                actor_true_pts = tf.gather(hand_pts, actor, batch_dims=1)
                opp_true_pts = tf.gather(hand_pts, opp, batch_dims=1)
                opp_took_init = init_captured & tf.equal(init_capturer, opp)
                opp_known_pts = tf.where(
                    opp_took_init, opp_true_pts - init_hidden_pts + 0.75, opp_true_pts
                )

                actor_cnt = tf.gather(hand_cnt, actor, batch_dims=1)
                opp_cnt = tf.gather(hand_cnt, opp, batch_dims=1)
                last_cap_rel = tf.where(
                    tf.equal(last_cap, actor),
                    0,
                    tf.where(tf.equal(last_cap, opp), 1, -1),
                )

                actor_seen = tf.gather(seen_by_rank, actor, batch_dims=1)
                actor_unseen = tf.maximum(0.0, 4.0 - actor_seen)
                actor_bw = tf.gather(bayesian_w, actor, batch_dims=1)

                actor_w = tf.gather(weights_per_player, actor, batch_dims=1)
                actor_aggr = tf.gather(base_aggr_per_player, actor, batch_dims=1)
                actor_mode = tf.gather(mode_per_player, actor, batch_dims=1)
                actor_mbase = tf.gather(match_scores, actor, batch_dims=1)
                opp_mbase = tf.gather(match_scores, opp, batch_dims=1)

                n_seed = tf.stack([noise_seed_base, tf.cast(deal_idx * 16 + ply + 1, tf.int32)])
                chosen_slot = self._choose_actions(
                    my_hand=actor_hand,
                    my_hand_size=actor_hsize,
                    opp_hand_size=opp_hsize,
                    pile_len=pile_len,
                    pile_top_rank=pile_top_rank,
                    pile_vis_pts=pile_vis_pts,
                    pile_is_init=~init_captured,
                    my_known_pts=actor_true_pts,
                    opp_known_pts=opp_known_pts,
                    my_cnt=actor_cnt,
                    opp_cnt=opp_cnt,
                    last_cap_rel=last_cap_rel,
                    remaining_deck=rem_deck,
                    is_final_deal=is_final_deal,
                    my_match_base=actor_mbase,
                    opp_match_base=opp_mbase,
                    unseen_by_rank=actor_unseen,
                    bayesian_w=actor_bw,
                    base_w=actor_w,
                    base_aggr=actor_aggr,
                    mode=actor_mode,
                    noise_seed=n_seed,
                )

                played_card = tf.gather(actor_hand, chosen_slot, batch_dims=1)
                played_rank = tf.gather(self.card_rank, played_card)
                played_pts = tf.gather(self.card_points, played_card)

                # Remove played card from actor's hand functionally
                slot_mask = tf.one_hot(chosen_slot, depth=4, dtype=tf.bool)
                new_actor_hand = tf.where(slot_mask, EMPTY_CARD, actor_hand)
                hands = tf.stack(
                    [
                        tf.where(is_p0_2, new_actor_hand, hands[:, 0, :]),
                        tf.where(is_p0_2, hands[:, 1, :], new_actor_hand),
                    ],
                    axis=1,
                )

                # Opponent legally sees the played card
                played_oh = tf.one_hot(played_rank, depth=13, dtype=tf.float32)
                seen_p0 = seen_by_rank[:, 0, :] + tf.where(is_p0_2, 0.0, played_oh)
                seen_p1 = seen_by_rank[:, 1, :] + tf.where(is_p0_2, played_oh, 0.0)
                seen_by_rank = tf.stack([seen_p0, seen_p1], axis=1)

                # Evaluate capture / Pişti
                top_before = pile_top_rank
                len_before = pile_len
                vpts_before = pile_vis_pts

                has_p = len_before > 0
                is_m = has_p & tf.equal(played_rank, top_before)
                is_j = tf.equal(played_rank, RANK_JACK)
                is_cap = has_p & (is_m | is_j)
                is_single = tf.equal(len_before, 1)
                is_jp = is_single & is_m & is_j & (self.jack_pisti_points > 0.0)
                is_np = is_single & is_m & (~is_j)
                p_bonus = tf.where(
                    is_jp, self.jack_pisti_points, tf.where(is_np, 10.0, 0.0)
                )

                # Update opponent's Bayesian belief about actor's remaining hand
                opp_bw = tf.gather(bayesian_w, opp, batch_dims=1)
                valid_top = has_p & (top_before < 13)
                passed = valid_top & (~is_cap)
                single_pass = passed & is_single
                multi_pass = passed & (~is_single)

                top_mult = tf.ones([B], dtype=tf.float32)
                top_mult = tf.where(
                    single_pass & tf.equal(top_before, RANK_JACK),
                    0.02 if self.jack_pisti_points > 0.0 else 0.12,
                    top_mult,
                )
                top_mult = tf.where(
                    single_pass & tf.not_equal(top_before, RANK_JACK), 0.03, top_mult
                )
                top_mult = tf.where(
                    multi_pass,
                    tf.where((len_before >= 4) | (vpts_before >= 2.0), 0.04, 0.09),
                    top_mult,
                )
                jack_instead = (
                    valid_top & is_cap & is_j & (~is_jp) & tf.not_equal(top_before, RANK_JACK)
                )
                top_mult = tf.where(jack_instead, 0.08, top_mult)

                safe_top_b = tf.clip_by_value(top_before, 0, 12)
                top_mask_13 = tf.one_hot(safe_top_b, depth=13, dtype=tf.bool)
                opp_bw = tf.where(
                    top_mask_13,
                    tf.clip_by_value(opp_bw * tf.expand_dims(top_mult, 1), 0.015, 1.0),
                    opp_bw,
                )

                j_pass_nonj = passed & tf.not_equal(top_before, RANK_JACK)
                j_single_m = tf.where(
                    vpts_before >= 3.0,
                    0.18,
                    tf.where(
                        vpts_before >= 2.0,
                        0.28,
                        tf.where(vpts_before >= 1.0, 0.65, 0.88),
                    ),
                )
                j_multi_m = tf.where(
                    (vpts_before >= 3.0) | (len_before >= 6),
                    0.10,
                    tf.where(
                        (vpts_before >= 2.0) | (len_before >= 4),
                        0.22,
                        tf.where((vpts_before >= 1.0) | (len_before >= 3), 0.48, 0.82),
                    ),
                )
                j_mult = tf.where(
                    j_pass_nonj, tf.where(is_single, j_single_m, j_multi_m), 1.0
                )
                opp_bw = tf.where(
                    jack_mask_13,
                    tf.clip_by_value(opp_bw * tf.expand_dims(j_mult, 1), 0.015, 1.0),
                    opp_bw,
                )
                # Write updated opp_bw back to `opp` (when is_p0=True, opp is 1!)
                bayesian_w = tf.stack(
                    [
                        tf.where(is_p0_2, bayesian_w[:, 0, :], opp_bw),
                        tf.where(is_p0_2, opp_bw, bayesian_w[:, 1, :]),
                    ],
                    axis=1,
                )

                # Reveal initial 3 hidden cards ONLY to the first capturer
                first_cap = is_cap & (~init_captured)
                hidden_oh_sum = tf.reduce_sum(
                    tf.one_hot(init_hidden_ranks, depth=13, dtype=tf.float32), axis=1
                )
                fc_mask_p0 = tf.expand_dims(first_cap & is_p0, 1)
                fc_mask_p1 = tf.expand_dims(first_cap & (~is_p0), 1)
                seen_by_rank = tf.stack(
                    [
                        seen_by_rank[:, 0, :] + tf.where(fc_mask_p0, hidden_oh_sum, 0.0),
                        seen_by_rank[:, 1, :] + tf.where(fc_mask_p1, hidden_oh_sum, 0.0),
                    ],
                    axis=1,
                )
                init_captured = init_captured | first_cap
                init_capturer = tf.where(first_cap, actor, init_capturer)

                cap_pts_gain = tf.where(is_cap, pile_actual_pts + played_pts + p_bonus, 0.0)
                cap_cnt_gain = tf.where(is_cap, len_before + 1, 0)

                hand_pts = tf.stack(
                    [
                        hand_pts[:, 0] + tf.where(is_p0, cap_pts_gain, 0.0),
                        hand_pts[:, 1] + tf.where(is_p0, 0.0, cap_pts_gain),
                    ],
                    axis=1,
                )
                hand_cnt = tf.stack(
                    [
                        hand_cnt[:, 0] + tf.where(is_p0, cap_cnt_gain, 0),
                        hand_cnt[:, 1] + tf.where(is_p0, 0, cap_cnt_gain),
                    ],
                    axis=1,
                )
                last_cap = tf.where(is_cap, actor, last_cap)

                pile_len = tf.where(is_cap, 0, len_before + 1)
                pile_actual_pts = tf.where(is_cap, 0.0, pile_actual_pts + played_pts)
                pile_vis_pts = tf.where(is_cap, 0.0, vpts_before + played_pts)
                pile_top_rank = tf.where(is_cap, EMPTY_RANK, played_rank)

                current_actor = opp

        # End of Hand Scoring: leftover table cards + 27+ card majority (+3)
        rem_to_p0 = (pile_len > 0) & tf.equal(last_cap, 0)
        rem_to_p1 = (pile_len > 0) & tf.equal(last_cap, 1)
        p0_pts = hand_pts[:, 0] + tf.where(rem_to_p0, pile_actual_pts, 0.0)
        p1_pts = hand_pts[:, 1] + tf.where(rem_to_p1, pile_actual_pts, 0.0)
        p0_cnt = hand_cnt[:, 0] + tf.where(rem_to_p0, pile_len, 0)
        p1_cnt = hand_cnt[:, 1] + tf.where(rem_to_p1, pile_len, 0)

        p0_pts = p0_pts + tf.where(p0_cnt > p1_cnt, 3.0, 0.0)
        p1_pts = p1_pts + tf.where(p1_cnt > p0_cnt, 3.0, 0.0)
        return tf.stack([p0_pts, p1_pts], axis=1)

    def simulate_matches_batch(
        self,
        weights_per_player: tf.Tensor,    # [B, 2, 11]
        base_aggr_per_player: tf.Tensor,  # [B, 2]
        mode_per_player: tf.Tensor,       # [B, 2]
        deck_seeds_unique: np.ndarray,    # [M]
        max_hands: int = 24,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = int(weights_per_player.shape[0])
        M = int(deck_seeds_unique.shape[0])
        assert B % M == 0, f"B={B} must be divisible by M={M}"
        repeats = B // M

        match_scores = tf.zeros([B, 2], dtype=tf.float32)
        match_done = tf.zeros([B], dtype=tf.bool)
        match_winner = tf.fill([B], 2)

        starter_np = np.tile((deck_seeds_unique % 2).astype(np.int32), repeats)
        hand_starter = tf.constant(starter_np, dtype=tf.int32)
        base_seed_int = int(deck_seeds_unique[0]) & 0x3FFFFFFF

        for hand_idx in range(max_hands):
            if bool(tf.reduce_all(match_done).numpy()):
                break

            # CRN: generate M deterministic decks and tile to B
            deck_seed = tf.constant([base_seed_int, hand_idx * 1009 + 17], dtype=tf.int32)
            unique_decks = tf.argsort(
                tf.random.stateless_uniform([M, 52], seed=deck_seed, dtype=tf.float32),
                axis=1,
            )
            decks = tf.tile(unique_decks, [repeats, 1])

            hand_pts = self._simulate_single_hand_compiled(
                decks=decks,
                hand_starter=hand_starter,
                match_scores=match_scores,
                weights_per_player=weights_per_player,
                base_aggr_per_player=base_aggr_per_player,
                mode_per_player=mode_per_player,
                noise_seed_base=tf.constant(base_seed_int + hand_idx * 97, dtype=tf.int32),
            )

            active_mask = ~match_done
            match_scores = tf.where(
                tf.expand_dims(active_mask, 1), match_scores + hand_pts, match_scores
            )

            if self.target_score == 0:
                newly_done = active_mask
            else:
                t_f = float(self.target_score)
                reached = (match_scores[:, 0] >= t_f) | (match_scores[:, 1] >= t_f)
                not_tied = tf.not_equal(match_scores[:, 0], match_scores[:, 1])
                newly_done = active_mask & reached & not_tied

            win_code = tf.where(
                match_scores[:, 0] > match_scores[:, 1],
                0,
                tf.where(match_scores[:, 1] > match_scores[:, 0], 1, 2),
            )
            match_winner = tf.where(newly_done, win_code, match_winner)
            match_done = match_done | newly_done
            hand_starter = 1 - hand_starter

        still_open = ~match_done
        win_code = tf.where(
            match_scores[:, 0] > match_scores[:, 1],
            0,
            tf.where(match_scores[:, 1] > match_scores[:, 0], 1, 2),
        )
        match_winner = tf.where(still_open, win_code, match_winner)
        return match_scores.numpy(), match_winner.numpy()


# =============================================================================
# 4. Hansen CMA-ES Optimizer (NumPy Float64 Exact Eigendecomposition)
# =============================================================================

class NumpyCmaEs:
    def __init__(
        self,
        initial_mean: np.ndarray,
        initial_sigma: float = 0.18,
        population_size: int = 16,
        seed: int = 20261225,
    ):
        self.dim = int(initial_mean.size)
        self.mean = initial_mean.astype(np.float64).copy()
        self.sigma = float(initial_sigma)
        self.lam = int(population_size)
        self.mu = self.lam // 2
        self.generation = 0
        self.rng = np.random.default_rng(seed)

        n = self.dim
        raw_w = np.array(
            [math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)],
            dtype=np.float64,
        )
        self.weights = raw_w / raw_w.sum()
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.damps = (
            1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        )
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = np.zeros(n, dtype=np.float64)
        self.ps = np.zeros(n, dtype=np.float64)
        self.C = np.eye(n, dtype=np.float64)
        self.B = np.eye(n, dtype=np.float64)
        self.D = np.ones(n, dtype=np.float64)
        self.inv_sqrt_C = np.eye(n, dtype=np.float64)

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.lam, self.dim))
        step = (z * self.D[None, :]) @ self.B.T
        x = self.mean[None, :] + self.sigma * step
        return np.clip(x, 0.0, 1.0)

    def tell(self, candidates: np.ndarray, fitnesses: List[float]) -> None:
        self.generation += 1
        order = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
        top_x = candidates[order[: self.mu]]

        old_mean = self.mean.copy()
        self.mean = np.clip(np.sum(self.weights[:, None] * top_x, axis=0), 0.0, 1.0)
        yw = (self.mean - old_mean) / max(1e-12, self.sigma)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(
            self.cs * (2.0 - self.cs) * self.mu_eff
        ) * (self.inv_sqrt_C @ yw)
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = (
            1.0
            if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.generation))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
            else 0.0
        )

        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(
            self.cc * (2.0 - self.cc) * self.mu_eff
        ) * yw

        y_top = (top_x - old_mean[None, :]) / max(1e-12, self.sigma)
        rank_mu = (y_top.T * self.weights[None, :]) @ y_top
        c1a = self.c1 * (1.0 - (1.0 - hsig * hsig) * self.cc * (2.0 - self.cc))
        self.C = (
            (1.0 - c1a - self.cmu) * self.C
            + self.c1 * np.outer(self.pc, self.pc)
            + self.cmu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)

        exp_arg = max(-1.0, min(1.0, (self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)))
        self.sigma = max(0.012, min(0.45, self.sigma * math.exp(exp_arg)))

        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(1e-12, eigvals)
        self.B = eigvecs
        self.D = np.sqrt(eigvals)
        self.inv_sqrt_C = self.B @ np.diag(1.0 / self.D) @ self.B.T


# =============================================================================
# 5. League Evaluation & Holdout Runner
# =============================================================================

@dataclass
class LeagueOpponent:
    name: str
    mode: int
    aggression: float
    weight: float
    pairs: int
    weights_np: np.ndarray


def evaluate_population_against_league(
    sim: TfCudaPistiSimulator,
    cand_weights_np: np.ndarray,  # [K, 11]
    league: List[LeagueOpponent],
    gen_seed_base: int,
    max_batch: int,
) -> Tuple[List[float], List[float], List[float]]:
    K = int(cand_weights_np.shape[0])
    weighted_fit = np.zeros(K, dtype=np.float64)
    total_w = sum(opp.weight for opp in league)
    total_wins = np.zeros(K, dtype=np.float64)
    total_matches = np.zeros(K, dtype=np.float64)
    total_diff = np.zeros(K, dtype=np.float64)

    for o_idx, opp in enumerate(league):
        chunk_pairs = max(1, max_batch // max(1, K * 2))
        opp_wins = np.zeros(K, dtype=np.float64)
        opp_diff = np.zeros(K, dtype=np.float64)
        opp_total = opp.pairs * 2

        done_pairs = 0
        while done_pairs < opp.pairs:
            cur_pairs = min(chunk_pairs, opp.pairs - done_pairs)
            seeds = np.arange(
                gen_seed_base + o_idx * 100003 + done_pairs * 37,
                gen_seed_base + o_idx * 100003 + (done_pairs + cur_pairs) * 37,
                37,
                dtype=np.int64,
            )
            half = K * cur_pairs
            B = 2 * half

            w_pair = np.zeros((B, 2, DIM), dtype=np.float32)
            a_pair = np.zeros((B, 2), dtype=np.float32)
            m_pair = np.zeros((B, 2), dtype=np.int32)

            cand_exp = np.repeat(cand_weights_np, cur_pairs, axis=0)
            opp_exp = np.broadcast_to(opp.weights_np[None, :], (half, DIM))

            # Seat 0 = candidate, Seat 1 = opponent
            w_pair[:half, 0, :] = cand_exp
            w_pair[:half, 1, :] = opp_exp
            a_pair[:half, 0] = 50.0
            a_pair[:half, 1] = opp.aggression
            m_pair[:half, 0] = 2
            m_pair[:half, 1] = opp.mode

            # Seat 1 = candidate, Seat 0 = opponent
            w_pair[half:, 1, :] = cand_exp
            w_pair[half:, 0, :] = opp_exp
            a_pair[half:, 1] = 50.0
            a_pair[half:, 0] = opp.aggression
            m_pair[half:, 1] = 2
            m_pair[half:, 0] = opp.mode

            scores, winner = sim.simulate_matches_batch(
                weights_per_player=tf.constant(w_pair, dtype=tf.float32),
                base_aggr_per_player=tf.constant(a_pair, dtype=tf.float32),
                mode_per_player=tf.constant(m_pair, dtype=tf.int32),
                deck_seeds_unique=seeds,
            )

            w0 = winner[:half].reshape(K, cur_pairs)
            w1 = winner[half:].reshape(K, cur_pairs)
            s0 = (scores[:half, 0] - scores[:half, 1]).reshape(K, cur_pairs)
            s1 = (scores[half:, 1] - scores[half:, 0]).reshape(K, cur_pairs)

            cand_w0 = (w0 == 0).astype(np.float64) + 0.5 * (w0 == 2).astype(np.float64)
            cand_w1 = (w1 == 1).astype(np.float64) + 0.5 * (w1 == 2).astype(np.float64)

            opp_wins += cand_w0.sum(axis=1) + cand_w1.sum(axis=1)
            opp_diff += s0.sum(axis=1) + s1.sum(axis=1)
            done_pairs += cur_pairs

        wr = opp_wins / opp_total
        avg_d = opp_diff / opp_total
        opp_fit = wr + 0.16 * np.tanh(avg_d / 22.0)

        weighted_fit += opp.weight * opp_fit
        total_wins += opp_wins
        total_matches += opp_total
        total_diff += opp_diff

    fitnesses = (weighted_fit / max(1e-9, total_w)).tolist()
    win_rates = (total_wins / np.maximum(1.0, total_matches)).tolist()
    avg_diffs = (total_diff / np.maximum(1.0, total_matches)).tolist()
    return fitnesses, win_rates, avg_diffs


def compute_elo(wr: float) -> float:
    p = max(0.005, min(0.995, wr))
    return round(-400.0 * math.log10(1.0 / p - 1.0), 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pişti AI — TensorFlow CUDA League Self-Play + CMA-ES Optimizer"
    )
    parser.add_argument("--gens", type=int, default=40)
    parser.add_argument("--pop", type=int, default=16)
    parser.add_argument("--matches-per-opp", type=int, default=128)
    parser.add_argument("--holdout-pairs", type=int, default=1024)
    parser.add_argument("--target-score", type=int, default=101, choices=[0, 51, 101, 151])
    parser.add_argument("--max-batch", type=int, default=16384)
    parser.add_argument("--sigma", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--out", default="cmaes-cuda-result.json")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    device_desc = f"CUDA GPU ({len(gpus)} cihaz: {gpus[0].name})" if gpus else "CPU (GPU bulunamadı!)"
    print("=" * 74)
    print(" Pişti AI — TensorFlow CUDA League Self-Play + CMA-ES Optimizatörü")
    print("=" * 74)
    print(f" TensorFlow     : {tf.__version__}")
    print(f" Cihaz          : {device_desc}")
    print(f" Nesil / Pop    : {args.gens} nesil x {args.pop} aday")
    print(f" Aday Başına    : {args.matches_per_opp * 2 * 4:,} eşleştirilmiş {args.target_score}'lik maç / nesil")
    print(f" Holdout Testi  : {args.holdout_pairs * 2:,} bağımsız eşleştirilmiş maç")
    print("=" * 74)
    if not gpus:
        print(
            " [!] Uyarı: TensorFlow CUDA GPU algılamadı (CPU üzerinde çalışacak).\n"
            "     Not: Native Windows'ta TF 2.11+ GPU desteklemez (WSL2 veya TF <= 2.10 gerekir)."
        )

    sim = TfCudaPistiSimulator(target_score=args.target_score, jack_pisti_points=20)
    base_dict = default_weights_dict()
    base_np = weights_dict_to_np(base_dict)
    champion_np = base_np.copy()

    opt = NumpyCmaEs(
        initial_mean=weights_to_normalized(base_dict),
        initial_sigma=args.sigma,
        population_size=args.pop,
        seed=args.seed,
    )

    t_start = time.perf_counter()
    best_margin = -1e9
    best_cand_u = weights_to_normalized(base_dict)
    gen_logs = []

    print("İlk CUDA grafiği derleniyor (1. nesil 5-15 sn sürebilir, sonrakiler çok hızlıdır)...")

    for gen in range(1, args.gens + 1):
        t_gen = time.perf_counter()
        cand_u = opt.ask()
        cand_w = normalized_batch_to_weights_np(cand_u)
        eval_batch = np.concatenate([base_np[None, :], cand_w], axis=0)

        league = [
            LeagueOpponent("champion-bayesian-50", 2, 50.0, 0.45, args.matches_per_opp, champion_np),
            LeagueOpponent("human-aggressive-85", 1, 85.0, 0.20, args.matches_per_opp, base_np),
            LeagueOpponent("human-passive-15", 1, 15.0, 0.20, args.matches_per_opp, base_np),
            LeagueOpponent("human-noisy-beginner", 0, 50.0, 0.15, max(16, args.matches_per_opp // 2), base_np),
        ]

        fitnesses, win_rates, _ = evaluate_population_against_league(
            sim=sim,
            cand_weights_np=eval_batch,
            league=league,
            gen_seed_base=100000 + gen * 1000003,
            max_batch=args.max_batch,
        )

        base_fit = fitnesses[0]
        cand_fits = fitnesses[1:]
        cand_wrs = win_rates[1:]

        opt.tell(cand_u, cand_fits)

        best_idx = max(range(len(cand_fits)), key=lambda i: cand_fits[i])
        margin = cand_fits[best_idx] - base_fit
        if margin > best_margin:
            best_margin = margin
            best_cand_u = cand_u[best_idx].copy()

        if gen % 8 == 0:
            champion_np = normalized_batch_to_weights_np(opt.mean[None, :])[0]

        dt = time.perf_counter() - t_gen
        total_gen_matches = (args.pop + 1) * sum(o.pairs * 2 for o in league)
        mps = total_gen_matches / max(1e-6, dt)
        gen_logs.append(
            {
                "gen": gen,
                "sigma": round(opt.sigma, 4),
                "baselineFitness": round(base_fit, 5),
                "bestFitness": round(cand_fits[best_idx], 5),
                "marginOverBase": round(margin, 5),
                "bestWinRatePct": round(cand_wrs[best_idx] * 100.0, 2),
                "matchesPerSec": round(mps, 1),
            }
        )
        print(
            f"Nesil {gen:02d}/{args.gens} ({dt:5.2f}s | {mps:6.0f} maç/sn) | "
            f"σ={opt.sigma:.3f} | Taban={base_fit:.4f} | En İyi={cand_fits[best_idx]:.4f} "
            f"({margin:+.4f}) | Lig WR=%{cand_wrs[best_idx] * 100:.1f}"
        )

    # Independent Out-of-Sample Holdout Validation
    print(f"\n=== Bağımsız Holdout Doğrulaması ({args.holdout_pairs * 2:,} görülmemiş 101'lik maç) ===")
    mean_dict = normalized_to_weights_dict(opt.mean)
    best_dict = normalized_to_weights_dict(best_cand_u)
    mean_np = weights_dict_to_np(mean_dict)
    best_np = weights_dict_to_np(best_dict)

    h2h_opp = [LeagueOpponent("baseline-h2h", 2, 50.0, 1.0, args.holdout_pairs, base_np)]
    _, h2h_wrs, h2h_diffs = evaluate_population_against_league(
        sim=sim,
        cand_weights_np=np.stack([mean_np, best_np], axis=0),
        league=h2h_opp,
        gen_seed_base=987654321,
        max_batch=args.max_batch,
    )

    total_h = args.holdout_pairs * 2
    se = math.sqrt(0.25 / total_h)
    for label, wr, diff in [
        ("CMA-ES Mean", h2h_wrs[0], h2h_diffs[0]),
        ("CMA-ES Best", h2h_wrs[1], h2h_diffs[1]),
    ]:
        z = (wr - 0.5) / se
        print(
            f"  {label} vs Taban: WR=%{wr * 100:.2f} | Ort. Fark={diff:+.2f} | "
            f"Elo={compute_elo(wr):+.1f} | z={z:+.2f}"
        )

    if h2h_wrs[0] >= h2h_wrs[1]:
        winner_label, winner_dict, winner_np, winner_wr, winner_diff = (
            "CMA-ES Mean", mean_dict, mean_np, h2h_wrs[0], h2h_diffs[0]
        )
    else:
        winner_label, winner_dict, winner_np, winner_wr, winner_diff = (
            "CMA-ES Best", best_dict, best_np, h2h_wrs[1], h2h_diffs[1]
        )

    human_league_holdout = [
        LeagueOpponent("human-aggressive-85", 1, 85.0, 0.34, args.holdout_pairs // 2, base_np),
        LeagueOpponent("human-passive-15", 1, 15.0, 0.33, args.holdout_pairs // 2, base_np),
        LeagueOpponent("human-noisy-beginner", 0, 50.0, 0.33, args.holdout_pairs // 2, base_np),
    ]
    _, l_wrs, l_diffs = evaluate_population_against_league(
        sim=sim,
        cand_weights_np=np.stack([base_np, winner_np], axis=0),
        league=human_league_holdout,
        gen_seed_base=112233445,
        max_batch=args.max_batch,
    )
    print("\n=== İnsan Arketip Ligi Holdout Karşılaştırması ===")
    print(f"  Taban Ağırlıklar      : WR=%{l_wrs[0] * 100:.2f} | Ort. Fark={l_diffs[0]:+.2f}")
    print(f"  Optimize ({winner_label}): WR=%{l_wrs[1] * 100:.2f} | Ort. Fark={l_diffs[1]:+.2f}")

    elapsed = time.perf_counter() - t_start
    report = {
        "backend": f"tensorflow-{tf.__version__}",
        "device": device_desc,
        "elapsedSeconds": round(elapsed, 2),
        "config": vars(args),
        "baselineWeights": base_dict,
        "meanCandidateWeights": mean_dict,
        "bestOverallWeights": best_dict,
        "winnerLabel": winner_label,
        "winnerWeights": winner_dict,
        "holdoutHeadToHead": {
            "totalMatches": total_h,
            "winRate": round(winner_wr, 4),
            "avgPointDiff": round(winner_diff, 3),
            "elo": compute_elo(winner_wr),
            "zScore": round((winner_wr - 0.5) / se, 2),
        },
        "holdoutHumanLeague": {
            "baselineWinRate": round(l_wrs[0], 4),
            "baselineAvgDiff": round(l_diffs[0], 3),
            "winnerWinRate": round(l_wrs[1], 4),
            "winnerAvgDiff": round(l_diffs[1], 3),
        },
        "generations": gen_logs,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nToplam süre: {elapsed:.1f}s · Rapor kaydedildi: {out_path.resolve()}")
    print("\nKazanan Ağırlıklar:")
    print(json.dumps(winner_dict, indent=2))
    print("\nProje motorunda doğrulayıp uygulamak için:")
    print(f"  npm run apply:cuda-weights -- {out_path} --write")


if __name__ == "__main__":
    main()
