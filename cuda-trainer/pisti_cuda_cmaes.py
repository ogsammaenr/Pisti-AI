#!/usr/bin/env python3
"""
Pişti AI — CUDA-Accelerated League Self-Play + CMA-ES Weight Optimizer
======================================================================

Vectorized 1:1 PyTorch CUDA implementation of the Pişti engine, Bayesian
opponent hand deduction, Match Equity win-probability model, 2-ply
Expectiminimax lookahead, dynamic score-pressure aggression, and Hansen CMA-ES.

Designed to run OUTSIDE Docker directly on a host NVIDIA GPU (CUDA cores),
simulating thousands of full 101-point matches simultaneously in parallel.

Example usage on host with CUDA GPU:
  python pisti_cuda_cmaes.py --gens 50 --pop 16 --matches-per-opp 256 --holdout-pairs 2048
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch

# =============================================================================
# 1. Parameter Space (1:1 match with src/ai/evaluator.ts BaseEvalWeights)
# =============================================================================

PARAM_SPECS: List[Tuple[str, float, float, float]] = [
    # (key, min, max, default)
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

# Card encoding: card_id in 0..51, empty slot = 52
# suit = card_id // 13 (0=spades, 1=hearts, 2=diamonds, 3=clubs)
# rank = card_id % 13  (0=A, 1=2, ..., 9=10, 10=J, 11=Q, 12=K; empty=13)
EMPTY_CARD = 52
EMPTY_RANK = 13
RANK_ACE = 0
RANK_JACK = 10
DIAMOND_10_ID = 2 * 13 + 9  # 35 (+3 pts)
CLUB_2_ID = 3 * 13 + 1      # 40 (+2 pts)


def default_weights_dict() -> Dict[str, float]:
    return {name: default for name, _, _, default in PARAM_SPECS}


def weights_dict_to_tensor(w: Dict[str, float], device: torch.device) -> torch.Tensor:
    return torch.tensor([w[name] for name in PARAM_NAMES], dtype=torch.float32, device=device)


def weights_to_normalized(w: Dict[str, float]) -> torch.Tensor:
    vals = []
    for name, lo, hi, _ in PARAM_SPECS:
        vals.append(max(0.0, min(1.0, (w[name] - lo) / (hi - lo))))
    return torch.tensor(vals, dtype=torch.float64)


def normalized_to_weights_dict(u: torch.Tensor) -> Dict[str, float]:
    u_cpu = u.detach().cpu().tolist()
    out: Dict[str, float] = {}
    for i, (name, lo, hi, _) in enumerate(PARAM_SPECS):
        clamped = max(0.0, min(1.0, float(u_cpu[i])))
        out[name] = round(lo + clamped * (hi - lo), 4)
    return out


def normalized_batch_to_weights_tensor(
    u_batch: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Convert [K, DIM] normalized [0,1] tensor -> [K, DIM] physical weight tensor on device."""
    lo = torch.tensor([p[1] for p in PARAM_SPECS], dtype=torch.float32, device=device)
    hi = torch.tensor([p[2] for p in PARAM_SPECS], dtype=torch.float32, device=device)
    u_clamped = u_batch.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    return lo + u_clamped * (hi - lo)


# =============================================================================
# 2. Vectorized Math Helpers (Normal CDF, Match Equity, Bayesian Probs)
# =============================================================================

SQRT2 = math.sqrt(2.0)


def normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / SQRT2))


def compute_match_win_prob(
    my_score: torch.Tensor,
    opp_score: torch.Tensor,
    target_score: int,
    remaining_deck_cards: int,
    remaining_hand_plays: torch.Tensor,
    is_exact_hand_end: bool,
) -> torch.Tensor:
    """
    Exact 1:1 vectorized mirror of computeMatchWinProbability() in src/ai/evaluator.ts.
    Supports arbitrary broadcasted tensor shapes ([B, 4, 3], [B, 4], [B], etc.).
    """
    HAND_AVG_PTS = 15.5
    HAND_DIFF_SD = 16.5
    lead = my_score - opp_score

    if is_exact_hand_end:
        if target_score == 0:
            return torch.where(lead > 0, 1.0, torch.where(lead < 0, 0.0, 0.5))

        reached = (my_score >= target_score) | (opp_score >= target_score)
        exact_res = torch.where(lead > 0, 1.0, torch.where(lead < 0, 0.0, 0.5))

        d_me = (target_score - my_score).clamp(min=0.0)
        d_opp = (target_score - opp_score).clamp(min=0.0)
        min_d = torch.minimum(d_me, d_opp)
        future_hands = (min_d / HAND_AVG_PTS + 0.35).clamp(min=0.65)
        sigma_match = HAND_DIFF_SD * torch.sqrt(future_hands)
        cont_res = normal_cdf(lead / sigma_match)
        return torch.where(reached, exact_res, cont_res)

    rem_frac = ((remaining_deck_cards + remaining_hand_plays) / 48.0).clamp(0.02, 1.0)
    sigma_in_hand = (HAND_DIFF_SD * torch.sqrt(rem_frac)).clamp(min=1.8)

    if target_score == 0:
        return normal_cdf(lead / sigma_in_hand)

    expected_rem_each = rem_frac * 14.5
    proj_my_end = my_score + expected_rem_each
    proj_opp_end = opp_score + expected_rem_each
    dist_to_finish = torch.minimum(target_score - proj_my_end, target_score - proj_opp_end)

    p_finish = normal_cdf(-dist_to_finish / (sigma_in_hand * 0.7).clamp(min=2.2))
    eq_finish = normal_cdf(lead / sigma_in_hand)

    extra_hands = (dist_to_finish.clamp(min=0.0) / HAND_AVG_PTS + 0.35).clamp(min=0.65)
    sigma_continue = torch.sqrt(
        sigma_in_hand * sigma_in_hand + extra_hands * (HAND_DIFF_SD * HAND_DIFF_SD)
    )
    eq_continue = normal_cdf(lead / sigma_continue)

    return p_finish * eq_finish + (1.0 - p_finish) * eq_continue


def prob_at_least_one_gpu(
    pool_size: torch.Tensor,
    targets: torch.Tensor,
    draws: torch.Tensor,
) -> torch.Tensor:
    """
    Exact hypergeometric P(X >= 1) for draws in {0, 1, 2, 3, 4} (fully branchless on CUDA).
    """
    pool = pool_size.clamp(min=1.0)
    t = targets.clamp(min=0.0)
    prob_zero = torch.ones_like(t)
    for i in range(4):
        active = i < draws
        numer = (pool - t - i).clamp(min=0.0)
        denom = (pool - i).clamp(min=1.0)
        factor = torch.where(active, numer / denom, torch.ones_like(t))
        prob_zero = prob_zero * factor
    prob = (1.0 - prob_zero).clamp(0.0, 1.0)
    prob = torch.where((t <= 0.0) | (draws <= 0), torch.zeros_like(prob), prob)
    prob = torch.where((t > 0.0) & (draws >= pool), torch.ones_like(prob), prob)
    return prob


def prob_at_least_one_weighted_gpu(
    unseen_by_rank: torch.Tensor,  # [B, 13]
    bayesian_w: torch.Tensor,      # [B, 13]
    target_rank: torch.Tensor,     # [B, ...] in 0..13 (13 = dummy)
    draws: torch.Tensor,           # [B, ...] int/float in 0..4
) -> torch.Tensor:
    """
    Fast GPU Bayesian posterior P(opp holds >= 1 of target_rank) matching probAtLeastOneWeighted().
    Reduces identically to exact hypergeometric when bayesian_w == 1.0 everywhere.
    """
    B = unseen_by_rank.shape[0]
    orig_shape = target_rank.shape
    flat_rank = target_rank.reshape(B, -1)
    safe_rank = flat_rank.clamp(0, 12)
    is_valid_rank = flat_rank < 13

    # Total unseen pool count and weighted mass
    n_total = unseen_by_rank.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
    w_total = (unseen_by_rank * bayesian_w).sum(dim=1, keepdim=True).clamp(min=1e-6)  # [B, 1]
    w_bar = w_total / n_total  # [B, 1]

    t_cnt = torch.gather(unseen_by_rank, 1, safe_rank)  # [B, K]
    t_w = torch.gather(bayesian_w, 1, safe_rank)        # [B, K]

    # Effective weighted target count (exact t_cnt when all weights == 1.0)
    t_eff = (t_cnt * (t_w / w_bar.clamp(min=1e-6))).clamp(max=n_total)
    flat_draws = draws.reshape(B, -1).to(torch.float32)

    # Exact pigeonhole override (even if weight is low, if t_cnt > n_total - draws -> prob = 1)
    pigeonhole = (t_cnt > 0.0) & (t_cnt > (n_total - flat_draws))
    prob = prob_at_least_one_gpu(n_total.expand_as(t_eff), t_eff, flat_draws)
    prob = torch.where(pigeonhole, torch.ones_like(prob), prob)
    prob = torch.where(is_valid_rank & (t_cnt > 0.0), prob, torch.zeros_like(prob))
    return prob.reshape(orig_shape)


# =============================================================================
# 3. Vectorized CUDA Pişti Engine + 2-Ply Bayesian Expectiminimax
# =============================================================================

class CudaPistiBatchSimulator:
    def __init__(self, device: torch.device, jack_pisti_points: int = 20):
        self.device = device
        self.jack_pisti_points = float(jack_pisti_points)

        # Precompute card rank & point tables on device (index 52 = empty slot)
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

        self.card_rank = torch.tensor(ranks, dtype=torch.long, device=device)      # [53]
        self.card_points = torch.tensor(pts, dtype=torch.float32, device=device)   # [53]

    def _build_profile_tensors(
        self,
        base_w: torch.Tensor,          # [B, 11]
        eff_aggr: torch.Tensor,        # [B] in 0..100
    ) -> Dict[str, torch.Tensor]:
        """Exact 1:1 vectorized mirror of buildAggressionProfile() in src/ai/evaluator.ts."""
        a = (eff_aggr.clamp(0.0, 100.0) - 50.0) / 50.0  # [B] in [-1, +1]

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

        jack_delta = torch.minimum(torch.full_like(w_jack, 1.1), w_jack * 0.76)
        opp_pisti_delta = torch.minimum(torch.full_like(w_opp_pisti, 0.44), w_opp_pisti * 0.48)
        dead_delta = torch.minimum(torch.full_like(w_dead, 0.22), w_dead * 0.63)

        own_pisti_neg = torch.minimum(torch.full_like(w_own_pisti, 0.20), w_own_pisti * 0.40)
        card_step_neg = torch.minimum(torch.full_like(w_card_step, 0.06), w_card_step * 0.45)
        last_cap_neg = torch.minimum(torch.full_like(w_last_cap, 0.10), w_last_cap * 0.65)

        return {
            "a": a,
            "jackHoldBonus": (w_jack - a * jack_delta).clamp(min=0.10),
            "oppJackPenalty": w_opp_jack.clamp(min=0.10),
            "oppPistiPenalty": (w_opp_pisti - a * opp_pisti_delta).clamp(min=0.20),
            "ownPistiOpportunity": (
                w_own_pisti + torch.where(a >= 0, a * 0.42, a * own_pisti_neg)
            ).clamp(min=0.15),
            "oppSingleTakePenalty": (w_opp_single - a * 0.15).clamp(min=0.15),
            "oppMultiTakePenalty": (w_opp_multi - a * 0.14).clamp(min=0.15),
            "ownMultiTakeBonus": (w_own_multi + a * 0.22).clamp(min=0.10),
            "cardCountStep": (
                w_card_step + torch.where(a >= 0, a * 0.10, a * card_step_neg)
            ).clamp(min=0.04),
            "cardMajorityCap": 2.6 + a * 0.55,
            "pileCardBonus": (w_pile_bonus + a * 0.09).clamp(min=0.04),
            "lastCapturerBonus": (
                w_last_cap + torch.where(a >= 0, a * 0.50, a * last_cap_neg)
            ).clamp(min=0.03),
            "deadCardBonus": (w_dead - a * dead_delta).clamp(min=0.05),
            "pairTrapBonus": (a.clamp(min=0.0)) * 0.45,
            "pointCardHoldBonus": (a.clamp(min=0.0)) * 0.32,
            "expectimaxRiskShift": a * 0.24,
        }

    def _compute_effective_aggression(
        self,
        base_aggr: torch.Tensor,          # [B]
        my_match_score: torch.Tensor,     # [B]
        opp_match_score: torch.Tensor,    # [B]
        my_known_hand_pts: torch.Tensor,  # [B]
        opp_known_hand_pts: torch.Tensor, # [B]
        target_score: int,
    ) -> torch.Tensor:
        """Exact 1:1 mirror of computeEffectiveAggression() in src/ai/evaluator.ts."""
        my_proj = my_match_score + my_known_hand_pts
        opp_proj = opp_match_score + opp_known_hand_pts
        deficit = (opp_proj - my_proj).clamp(min=0.0)

        if target_score == 0:
            raw_boost = deficit * 1.5
        else:
            opp_dist = (target_score - opp_proj).clamp(min=0.0)
            urgency = torch.where(
                opp_dist <= 30.0,
                1.0 + ((30.0 - opp_dist) / 30.0) * 0.45,
                torch.ones_like(opp_dist),
            )
            raw_boost = deficit * 0.85 * urgency

        boost = torch.where(deficit > 0.0, raw_boost.round().clamp(0.0, 35.0), torch.zeros_like(deficit))
        return (base_aggr + boost).clamp(0.0, 100.0)

    def _evaluate_leaf_states(
        self,
        my_pts: torch.Tensor,             # [B, 4, 3]
        opp_pts: torch.Tensor,            # [B, 4, 3]
        my_cnt: torch.Tensor,             # [B, 4, 3]
        opp_cnt: torch.Tensor,            # [B, 4, 3]
        pile_len: torch.Tensor,           # [B, 4, 3]
        pile_vis_pts: torch.Tensor,       # [B, 4, 3]
        pile_is_init: torch.Tensor,       # [B, 4, 3] bool
        top_rank: torch.Tensor,           # [B, 4, 3] 0..13
        last_cap: torch.Tensor,           # [B, 4, 3] -1, 0, 1 (0=me, 1=opp)
        next_is_opp: bool,
        my_rem_cards: torch.Tensor,       # [B, 4, 4] card IDs (52 = empty)
        my_rem_count: torch.Tensor,       # [B] int
        opp_rem_count: torch.Tensor,      # [B] int
        remaining_deck: int,
        is_final_deal: bool,
        target_score: int,
        my_match_base: torch.Tensor,      # [B]
        opp_match_base: torch.Tensor,     # [B]
        unseen_by_rank: torch.Tensor,     # [B, 13]
        bayesian_w: torch.Tensor,         # [B, 13]
        use_counting: torch.Tensor,       # [B] bool
        use_bayesian: torch.Tensor,       # [B] bool
        use_equity: torch.Tensor,         # [B] bool
        prof: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Fully vectorized leaf evaluator over [B, 4, 3] outcomes (matching evaluateSimState in evaluator.ts).
        """
        # Broadcast helper: [B] -> [B, 1, 1]
        def b3(x: torch.Tensor) -> torch.Tensor:
            return x.view(-1, 1, 1)

        # Check exact terminal (final deal & both hands empty)
        hands_empty = (my_rem_count == 0) & (opp_rem_count == 0)  # [B]
        is_exact_end = is_final_deal and bool(hands_empty.all().item())

        if is_exact_end:
            rem_pts = pile_vis_pts + torch.where(pile_is_init, 0.75, 0.0)
            m_pts = my_pts + torch.where((pile_len > 0) & (last_cap == 0), rem_pts, 0.0)
            o_pts = opp_pts + torch.where((pile_len > 0) & (last_cap == 1), rem_pts, 0.0)
            m_cnt = my_cnt + torch.where((pile_len > 0) & (last_cap == 0), pile_len, 0)
            o_cnt = opp_cnt + torch.where((pile_len > 0) & (last_cap == 1), pile_len, 0)
            m_pts = m_pts + torch.where(m_cnt > o_cnt, 3.0, 0.0)
            o_pts = o_pts + torch.where(o_cnt > m_cnt, 3.0, 0.0)
            raw_diff = m_pts - o_pts
            eq = compute_match_win_prob(
                b3(my_match_base) + m_pts,
                b3(opp_match_base) + o_pts,
                target_score,
                0,
                torch.zeros_like(raw_diff),
                is_exact_hand_end=True,
            )
            eq_score = (eq - 0.5) * 64.0 + 0.35 * raw_diff
            return torch.where(b3(use_equity), eq_score, raw_diff)

        base_diff = my_pts - opp_pts
        score = base_diff.clone()

        # Card majority progress (+3 for >= 27 cards)
        cnt_diff = (my_cnt - opp_cnt).to(torch.float32)
        cap = b3(prof["cardMajorityCap"])
        prog = (cnt_diff * b3(prof["cardCountStep"])).clamp(min=-cap, max=cap)
        maj = torch.where(
            my_cnt >= 27,
            torch.full_like(score, 3.0),
            torch.where(opp_cnt >= 27, torch.full_like(score, -3.0), prog),
        )
        score = score + maj

        # Table pile valuation
        has_pile = pile_len > 0
        pile_pts = pile_vis_pts + torch.where(pile_is_init, 0.75, 0.0)
        pile_card_bonus = pile_len.to(torch.float32) * b3(prof["pileCardBonus"])

        next_hand_size = opp_rem_count if next_is_opp else my_rem_count  # [B]
        eff_draws = torch.where(next_hand_size > 0, next_hand_size, torch.full_like(next_hand_size, 4))  # [B]
        eff_draws_3 = b3(eff_draws).expand_as(pile_len)

        unseen_pool = unseen_by_rank.sum(dim=1).clamp(min=1.0)  # [B]
        eff_pool_3 = torch.maximum(eff_draws_3.to(torch.float32), b3(unseen_pool))

        # Gather unseen match count for top_rank
        safe_top = top_rank.clamp(0, 12)
        flat_top = safe_top.reshape(unseen_by_rank.shape[0], -1)
        unseen_matches = torch.gather(unseen_by_rank, 1, flat_top).reshape_as(top_rank)
        unseen_matches = torch.where(top_rank < 13, unseen_matches, torch.zeros_like(unseen_matches))
        unseen_jacks = b3(unseen_by_rank[:, RANK_JACK]).expand_as(top_rank)

        match_prob_u = prob_at_least_one_gpu(eff_pool_3, unseen_matches, eff_draws_3)
        jack_prob_u = prob_at_least_one_gpu(eff_pool_3, unseen_jacks, eff_draws_3)

        if next_is_opp:
            # Use Bayesian weights ONLY when opponent still has cards in current deal
            use_b_now = b3(use_bayesian & (next_hand_size > 0))
            match_prob_b = prob_at_least_one_weighted_gpu(
                unseen_by_rank, bayesian_w, top_rank, eff_draws_3
            )
            jack_rank_t = torch.full_like(top_rank, RANK_JACK)
            jack_prob_b = prob_at_least_one_weighted_gpu(
                unseen_by_rank, bayesian_w, jack_rank_t, eff_draws_3
            )
            match_prob_c = torch.where(use_b_now, match_prob_b, match_prob_u)
            jack_prob_c = torch.where(use_b_now, jack_prob_b, jack_prob_u)
        else:
            match_prob_c = match_prob_u
            jack_prob_c = jack_prob_u

        # Beginner naive probabilities (no card counting)
        naive_match = ((3.0 / 44.0) * eff_draws_3.to(torch.float32)).clamp(max=0.65)
        naive_jack = ((4.0 / 44.0) * eff_draws_3.to(torch.float32)).clamp(max=0.65)
        match_prob = torch.where(b3(use_counting), match_prob_c, naive_match)
        jack_prob = torch.where(b3(use_counting), jack_prob_c, naive_jack)

        # Single card on table -> Pişti exposure
        pisti_val = torch.where(
            top_rank == RANK_JACK,
            torch.full_like(score, self.jack_pisti_points),
            torch.full_like(score, 10.0),
        )
        exp_pisti = match_prob * pisti_val
        exp_single_take = (match_prob + jack_prob).clamp(max=1.0) * (pile_pts + 0.36)

        # Multi-card pile
        take_prob = (match_prob + jack_prob * 0.85).clamp(max=1.0)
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

        table_delta = torch.where(
            has_pile,
            torch.where(pile_len == 1, single_delta, multi_delta),
            torch.zeros_like(score),
        )
        score = score + table_delta

        # Hand quality bonus for remaining cards in my_rem_cards [B, 4, 4]
        rem_valid = my_rem_cards < EMPTY_CARD  # [B, 4, 4]
        rem_ranks = self.card_rank[my_rem_cards]  # [B, 4, 4]
        rem_pts = self.card_points[my_rem_cards]  # [B, 4, 4]
        is_rem_jack = rem_valid & (rem_ranks == RANK_JACK)
        is_rem_nonjack = rem_valid & (rem_ranks != RANK_JACK)

        # Unseen count for each remaining card's rank
        B = unseen_by_rank.shape[0]
        safe_rem_ranks = rem_ranks.clamp(0, 12).reshape(B, 16)
        rem_unseen = torch.gather(unseen_by_rank, 1, safe_rem_ranks).reshape(B, 4, 4)
        is_dead = is_rem_nonjack & (rem_unseen <= 0.0) & use_counting.view(B, 1, 1)

        hand_bonus = (
            is_rem_jack.sum(dim=2).to(torch.float32) * prof["jackHoldBonus"].view(B, 1)
            + is_dead.sum(dim=2).to(torch.float32) * prof["deadCardBonus"].view(B, 1)
            + (rem_pts * is_rem_nonjack.to(torch.float32)).sum(dim=2)
            * prof["pointCardHoldBonus"].view(B, 1)
        )  # [B, 4]

        # Pair trap bonus (holding 2+ of same non-Jack rank)
        pair_bonus = torch.zeros((B, 4), dtype=torch.float32, device=self.device)
        for c1 in range(4):
            for c2 in range(c1 + 1, 4):
                same = (
                    is_rem_nonjack[:, :, c1]
                    & is_rem_nonjack[:, :, c2]
                    & (rem_ranks[:, :, c1] == rem_ranks[:, :, c2])
                )
                pair_bonus = pair_bonus + same.to(torch.float32)
        hand_bonus = hand_bonus + (pair_bonus > 0).to(torch.float32) * prof["pairTrapBonus"].view(B, 1)

        # Expected opponent Jack penalty for remaining opponent hand
        opp_exp_jacks = torch.where(
            use_counting,
            (unseen_by_rank[:, RANK_JACK] / unseen_pool) * opp_rem_count.to(torch.float32),
            (4.0 / 44.0) * opp_rem_count.to(torch.float32),
        )  # [B]
        opp_jack_pen = opp_exp_jacks * prof["oppJackPenalty"]  # [B]

        score = score + hand_bonus.unsqueeze(2) - b3(opp_jack_pen)

        # Last capturer bonus
        lc_delta = torch.where(
            last_cap == 0,
            b3(prof["lastCapturerBonus"]),
            torch.where(last_cap == 1, -b3(prof["lastCapturerBonus"]), torch.zeros_like(score)),
        )
        score = score + lc_delta

        # Match Equity transformation
        extra_h = score - base_diff
        rem_plays = b3((my_rem_count + opp_rem_count).to(torch.float32)).expand_as(score)
        eq = compute_match_win_prob(
            b3(my_match_base) + my_pts + 0.5 * extra_h,
            b3(opp_match_base) + opp_pts - 0.5 * extra_h,
            target_score,
            remaining_deck,
            rem_plays,
            is_exact_hand_end=False,
        )
        eq_score = (eq - 0.5) * 64.0 + 0.35 * score
        return torch.where(b3(use_equity), eq_score, score)

    def _choose_actions(
        self,
        my_hand: torch.Tensor,            # [B, 4]
        my_hand_size: torch.Tensor,       # [B]
        opp_hand_size: torch.Tensor,      # [B]
        pile_len: torch.Tensor,           # [B]
        pile_top_rank: torch.Tensor,      # [B]
        pile_vis_pts: torch.Tensor,       # [B]
        pile_is_init: torch.Tensor,       # [B] bool
        my_known_pts: torch.Tensor,       # [B]
        opp_known_pts: torch.Tensor,      # [B]
        my_cnt: torch.Tensor,             # [B]
        opp_cnt: torch.Tensor,            # [B]
        last_cap_rel: torch.Tensor,       # [B] -1, 0 (me), 1 (opp)
        remaining_deck: int,
        is_final_deal: bool,
        target_score: int,
        my_match_base: torch.Tensor,      # [B]
        opp_match_base: torch.Tensor,     # [B]
        unseen_by_rank: torch.Tensor,     # [B, 13]
        bayesian_w: torch.Tensor,         # [B, 13]
        base_w: torch.Tensor,             # [B, 11]
        base_aggr: torch.Tensor,          # [B]
        mode: torch.Tensor,               # [B] 0=beginner, 1=intermediate, 2=hard(bayesian)
        rng_gen: torch.Generator,
    ) -> torch.Tensor:
        """
        Choose best card slot in {0, 1, 2, 3} for all B games simultaneously via
        vectorized 2-ply Expectiminimax + Bayesian + Match Equity.
        """
        B = my_hand.shape[0]
        use_counting = mode >= 1
        use_bayesian = mode >= 2
        use_equity = mode >= 1
        is_beginner = mode == 0

        eff_aggr = self._compute_effective_aggression(
            base_aggr, my_match_base, opp_match_base, my_known_pts, opp_known_pts, target_score
        )
        prof = self._build_profile_tensors(base_w, eff_aggr)

        # ---- PLY 1: Simulate all 4 candidate moves [B, 4] ----
        valid_slot = my_hand < EMPTY_CARD  # [B, 4]
        c_rank = self.card_rank[my_hand]   # [B, 4]
        c_pts = self.card_points[my_hand]  # [B, 4]

        p_len = pile_len.unsqueeze(1).expand(B, 4)
        p_top = pile_top_rank.unsqueeze(1).expand(B, 4)
        p_vpts = pile_vis_pts.unsqueeze(1).expand(B, 4)
        p_init = pile_is_init.unsqueeze(1).expand(B, 4)

        has_pile = p_len > 0
        is_match = has_pile & (c_rank == p_top)
        is_jack = c_rank == RANK_JACK
        is_capture = has_pile & (is_match | is_jack)
        is_single = p_len == 1
        is_jack_pisti = is_single & is_match & is_jack & (self.jack_pisti_points > 0)
        is_norm_pisti = is_single & is_match & (~is_jack)
        pisti_bonus = torch.where(
            is_jack_pisti,
            torch.full_like(c_pts, self.jack_pisti_points),
            torch.where(is_norm_pisti, torch.full_like(c_pts, 10.0), torch.zeros_like(c_pts)),
        )

        # Expected points captured on Ply 1 (using legal 0.75 expected pts for unknown initial 3 cards)
        pile_exp_pts = p_vpts + torch.where(p_init, 0.75, 0.0)
        gain_pts = torch.where(is_capture, pile_exp_pts + c_pts + pisti_bonus, torch.zeros_like(c_pts))
        gain_cnt = torch.where(is_capture, p_len + 1, torch.zeros_like(p_len))

        p1_my_pts = my_known_pts.unsqueeze(1) + gain_pts
        p1_opp_pts = opp_known_pts.unsqueeze(1).expand(B, 4)
        p1_my_cnt = my_cnt.unsqueeze(1) + gain_cnt
        p1_opp_cnt = opp_cnt.unsqueeze(1).expand(B, 4)
        p1_pile_len = torch.where(is_capture, torch.zeros_like(p_len), p_len + 1)
        p1_pile_vpts = torch.where(is_capture, torch.zeros_like(p_vpts), p_vpts + c_pts)
        p1_pile_init = torch.where(is_capture, torch.zeros_like(p_init), p_init)
        p1_top_rank = torch.where(is_capture, torch.full_like(p_top, EMPTY_RANK), c_rank)
        p1_last_cap = torch.where(is_capture, torch.zeros_like(p_len), last_cap_rel.unsqueeze(1).expand(B, 4))

        # Remaining hand cards after playing slot i: [B, 4, 4]
        my_rem_cards = my_hand.unsqueeze(1).expand(B, 4, 4).clone()
        diag_idx = torch.arange(4, device=self.device)
        my_rem_cards[:, diag_idx, diag_idx] = EMPTY_CARD
        my_rem_count = (my_hand_size - 1).clamp(min=0)  # [B]

        # ---- PLY 2: Opponent 3-Branch Chance Node [B, 4, 3] ----
        # Branch 0: Opponent matches p1_top_rank (Pişti / Jack-Pişti / Capture)
        # Branch 1: Opponent captures with Jack (when p1_top_rank != Jack)
        # Branch 2: Opponent misses (or table was empty -> drops neutral 0-pt card)
        opp_has_cards = opp_hand_size > 0  # [B]
        opp_draws = opp_hand_size.unsqueeze(1).expand(B, 4)  # [B, 4]
        unseen_pool = unseen_by_rank.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
        eff_pool = torch.maximum(opp_draws.to(torch.float32), unseen_pool)

        safe_p1_top = p1_top_rank.clamp(0, 12)
        unseen_m = torch.gather(unseen_by_rank, 1, safe_p1_top)
        unseen_m = torch.where(p1_top_rank < 13, unseen_m, torch.zeros_like(unseen_m))
        unseen_j = unseen_by_rank[:, RANK_JACK].unsqueeze(1).expand(B, 4)

        p_match_u = prob_at_least_one_gpu(eff_pool, unseen_m, opp_draws)
        p_jack_u = prob_at_least_one_gpu(eff_pool, unseen_j, opp_draws)

        p_match_b = prob_at_least_one_weighted_gpu(unseen_by_rank, bayesian_w, p1_top_rank, opp_draws)
        p_jack_b = prob_at_least_one_weighted_gpu(
            unseen_by_rank, bayesian_w, torch.full_like(p1_top_rank, RANK_JACK), opp_draws
        )

        use_b_2 = use_bayesian.unsqueeze(1)
        p_match_c = torch.where(use_b_2, p_match_b, p_match_u)
        p_jack_c = torch.where(use_b_2, p_jack_b, p_jack_u)

        naive_m = ((3.0 / 44.0) * opp_draws.to(torch.float32)).clamp(max=0.65)
        naive_j = ((4.0 / 44.0) * opp_draws.to(torch.float32)).clamp(max=0.65)
        p_match_raw = torch.where(use_counting.unsqueeze(1), p_match_c, naive_m)
        p_jack_raw = torch.where(use_counting.unsqueeze(1), p_jack_c, naive_j)

        p1_has_pile = p1_pile_len > 0
        p_match = torch.where(p1_has_pile & opp_has_cards.unsqueeze(1), p_match_raw, torch.zeros_like(p_match_raw))
        p_jack_only = torch.where(
            p1_has_pile & (p1_top_rank != RANK_JACK) & opp_has_cards.unsqueeze(1),
            (1.0 - p_match) * p_jack_raw,
            torch.zeros_like(p_jack_raw),
        )
        p_miss = (1.0 - p_match - p_jack_only).clamp(min=0.0)

        # Compute post-Ply-2 states for all 3 branches [B, 4, 3]
        p1_pile_exp = p1_pile_vpts + torch.where(p1_pile_init, 0.75, 0.0)
        opp_match_card_pts = torch.where(
            (p1_top_rank == RANK_ACE) | (p1_top_rank == RANK_JACK),
            torch.ones_like(p1_pile_exp),
            torch.zeros_like(p1_pile_exp),
        )
        opp_pisti_bonus = torch.where(
            p1_pile_len == 1,
            torch.where(
                p1_top_rank == RANK_JACK,
                torch.full_like(p1_pile_exp, self.jack_pisti_points),
                torch.full_like(p1_pile_exp, 10.0),
            ),
            torch.zeros_like(p1_pile_exp),
        )

        # Branch 0: Opp matches
        b0_opp_pts = p1_opp_pts + p1_pile_exp + opp_match_card_pts + opp_pisti_bonus
        b0_opp_cnt = p1_opp_cnt + p1_pile_len + 1
        b0_pile_len = torch.zeros_like(p1_pile_len)
        b0_pile_vpts = torch.zeros_like(p1_pile_vpts)
        b0_pile_init = torch.zeros_like(p1_pile_init)
        b0_top_rank = torch.full_like(p1_top_rank, EMPTY_RANK)
        b0_last_cap = torch.ones_like(p1_last_cap)

        # Branch 1: Opp plays Jack
        b1_opp_pts = p1_opp_pts + p1_pile_exp + 1.0
        b1_opp_cnt = p1_opp_cnt + p1_pile_len + 1
        b1_pile_len = torch.zeros_like(p1_pile_len)
        b1_pile_vpts = torch.zeros_like(p1_pile_vpts)
        b1_pile_init = torch.zeros_like(p1_pile_init)
        b1_top_rank = torch.full_like(p1_top_rank, EMPTY_RANK)
        b1_last_cap = torch.ones_like(p1_last_cap)

        # Branch 2: Opp drops non-matching neutral card (rank 6 or 5 if top is 6)
        # If opp has 0 cards left, state stays unchanged!
        opp_acts = opp_has_cards.unsqueeze(1)
        b2_opp_pts = p1_opp_pts
        b2_opp_cnt = p1_opp_cnt
        b2_pile_len = torch.where(opp_acts, p1_pile_len + 1, p1_pile_len)
        b2_pile_vpts = p1_pile_vpts
        b2_pile_init = p1_pile_init
        neutral_rank = torch.where(p1_top_rank == 5, torch.full_like(p1_top_rank, 7), torch.full_like(p1_top_rank, 5))
        b2_top_rank = torch.where(opp_acts, neutral_rank, p1_top_rank)
        b2_last_cap = p1_last_cap

        st_my_pts = p1_my_pts.unsqueeze(2).expand(B, 4, 3)
        st_opp_pts = torch.stack([b0_opp_pts, b1_opp_pts, b2_opp_pts], dim=2)
        st_my_cnt = p1_my_cnt.unsqueeze(2).expand(B, 4, 3)
        st_opp_cnt = torch.stack([b0_opp_cnt, b1_opp_cnt, b2_opp_cnt], dim=2)
        st_pile_len = torch.stack([b0_pile_len, b1_pile_len, b2_pile_len], dim=2)
        st_pile_vpts = torch.stack([b0_pile_vpts, b1_pile_vpts, b2_pile_vpts], dim=2)
        st_pile_init = torch.stack([b0_pile_init, b1_pile_init, b2_pile_init], dim=2)
        st_top_rank = torch.stack([b0_top_rank, b1_top_rank, b2_top_rank], dim=2)
        st_last_cap = torch.stack([b0_last_cap, b1_last_cap, b2_last_cap], dim=2)

        opp_rem_after = (opp_hand_size - 1).clamp(min=0)
        # On plies 0..6 opp acts on Ply 2 -> next turn is ours (next_is_opp=False).
        # On ply 7 opp has 0 cards left in this deal -> opp leads next deal (next_is_opp=True).
        next_turn_is_opp = bool((opp_hand_size == 0).all().item())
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
            is_final_deal=is_final_deal,
            target_score=target_score,
            my_match_base=my_match_base,
            opp_match_base=opp_match_base,
            unseen_by_rank=unseen_by_rank,
            bayesian_w=bayesian_w,
            use_counting=use_counting,
            use_bayesian=use_bayesian,
            use_equity=use_equity,
            prof=prof,
        )  # [B, 4, 3]

        probs = torch.stack([p_match, p_jack_only, p_miss], dim=2)  # [B, 4, 3]
        expected = (probs * branch_vals).sum(dim=2)  # [B, 4]

        # Risk-attitude shift across active chance branches (mirrors Expectiminimax in search.ts)
        active_b = probs > 0.001
        best_b = torch.where(active_b, branch_vals, torch.full_like(branch_vals, -1e9)).max(dim=2).values
        worst_b = torch.where(active_b, branch_vals, torch.full_like(branch_vals, 1e9)).min(dim=2).values
        shift = prof["expectimaxRiskShift"].unsqueeze(1)  # [B, 1]
        multi_branch = active_b.sum(dim=2) > 1
        shifted = torch.where(
            shift > 0.0,
            expected + shift * (best_b - expected),
            expected - (-shift) * (expected - worst_b),
        )
        cand_scores = torch.where(multi_branch, shifted, expected)

        # Root style bias (mirrors computeRootStyleBias in search.ts)
        a = prof["a"].unsqueeze(1)
        is_any_pisti = is_norm_pisti | is_jack_pisti
        is_small_jack_cap = (
            is_capture
            & (~is_any_pisti)
            & is_jack
            & (my_hand_size.unsqueeze(1) >= 2)
            & (p_len <= 3)
            & (p_vpts <= 1.0)
        )
        root_bias = torch.where(
            is_any_pisti,
            a.clamp(min=0.0) * 0.45,
            torch.where(
                is_small_jack_cap,
                a * 0.95,
                torch.where(
                    is_capture & is_jack & (my_hand_size.unsqueeze(1) >= 2),
                    a * 0.35,
                    torch.where(is_capture, a.clamp(min=0.0) * 0.25, torch.zeros_like(cand_scores)),
                ),
            ),
        )
        cand_scores = cand_scores + root_bias

        # Beginner stochastic error on non-Pişti moves (matches search.ts Beginner)
        if bool(is_beginner.any().item()):
            noise = (torch.rand((B, 4), generator=rng_gen, device=self.device) - 0.5) * 3.4
            apply_noise = is_beginner.unsqueeze(1) & (~is_any_pisti)
            cand_scores = cand_scores + torch.where(apply_noise, noise, torch.zeros_like(noise))

        # Mask empty slots & pick argmax
        cand_scores = torch.where(valid_slot, cand_scores, torch.full_like(cand_scores, -1e9))
        return cand_scores.argmax(dim=1)  # [B]

    @torch.no_grad()
    def simulate_matches_batch(
        self,
        weights_per_player: torch.Tensor,  # [B, 2, 11]
        base_aggr_per_player: torch.Tensor,  # [B, 2]
        mode_per_player: torch.Tensor,     # [B, 2] (0=beginner, 1=intermediate, 2=hard/bayesian)
        deck_seeds_unique: torch.Tensor,   # [M] unique match seeds (B must be divisible by M)
        target_score: int = 101,
        max_hands: int = 24,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Simulate B full Pişti matches in lockstep on CUDA.
        `deck_seeds_unique` of length M is tiled across B (CRN: identical decks across groups!).
        Returns (match_scores [B, 2], winner [B] in {0,1,2=draw}, hands_played [B]).
        """
        B = weights_per_player.shape[0]
        M = deck_seeds_unique.shape[0]
        assert B % M == 0, f"Batch B={B} must be a multiple of unique deck count M={M}"
        repeats = B // M

        device = self.device
        match_scores = torch.zeros((B, 2), dtype=torch.float32, device=device)
        match_done = torch.zeros(B, dtype=torch.bool, device=device)
        match_winner = torch.full((B,), 2, dtype=torch.long, device=device)
        hands_played = torch.zeros(B, dtype=torch.long, device=device)

        # Deterministic starting player per unique seed
        hand_starter = (deck_seeds_unique % 2).repeat(repeats).to(device=device, dtype=torch.long)

        rng_gen = torch.Generator(device=device)
        rng_gen.manual_seed(int(deck_seeds_unique[0].item()) ^ 0x5F3759DF)

        batch_idx = torch.arange(B, device=device)

        for hand_idx in range(max_hands):
            if bool(match_done.all().item()):
                break

            # Generate M deterministic decks for this hand & tile to B (exact CRN across candidates!)
            deck_gen = torch.Generator(device=device)
            deck_gen.manual_seed(int(deck_seeds_unique[0].item()) * 131 + hand_idx * 1009 + 17)
            unique_decks = torch.argsort(
                torch.rand((M, 52), generator=deck_gen, device=device), dim=1
            )  # [M, 52]
            decks = unique_decks.repeat(repeats, 1)  # [B, 52]

            # Initial 4 table cards (0..2 hidden, 3 face-up)
            init_hidden = decks[:, 0:3]  # [B, 3]
            init_hidden_ranks = self.card_rank[init_hidden]  # [B, 3]
            init_hidden_pts = self.card_points[init_hidden].sum(dim=1)  # [B]
            init_top_card = decks[:, 3]  # [B]
            init_top_rank = self.card_rank[init_top_card]  # [B]
            init_top_pts = self.card_points[init_top_card]  # [B]

            pile_len = torch.full((B,), 4, dtype=torch.long, device=device)
            pile_top_rank = init_top_rank.clone()
            pile_actual_pts = init_hidden_pts + init_top_pts
            pile_vis_pts = init_top_pts.clone()
            init_captured = torch.zeros(B, dtype=torch.bool, device=device)
            init_capturer = torch.full((B,), -1, dtype=torch.long, device=device)

            hand_pts = torch.zeros((B, 2), dtype=torch.float32, device=device)
            hand_cnt = torch.zeros((B, 2), dtype=torch.long, device=device)
            last_cap = torch.full((B,), -1, dtype=torch.long, device=device)

            seen_by_rank = torch.zeros((B, 2, 13), dtype=torch.float32, device=device)
            # Both players see initial face-up 4th table card
            ones_b = torch.ones((B, 1), dtype=torch.float32, device=device)
            seen_by_rank[:, 0, :].scatter_add_(1, init_top_rank.unsqueeze(1), ones_b)
            seen_by_rank[:, 1, :].scatter_add_(1, init_top_rank.unsqueeze(1), ones_b)

            hands = torch.full((B, 2, 4), EMPTY_CARD, dtype=torch.long, device=device)
            hand_sizes = torch.zeros((B, 2), dtype=torch.long, device=device)
            bayesian_w = torch.ones((B, 2, 13), dtype=torch.float32, device=device)

            deck_cursor = 4
            current_actor = hand_starter.clone()

            # 6 deals x 8 plies = 48 plies in exact lockstep!
            for deal_idx in range(6):
                # Deal 4 cards to player 0 and 4 cards to player 1
                hands[:, 0, :] = decks[:, deck_cursor : deck_cursor + 4]
                hands[:, 1, :] = decks[:, deck_cursor + 4 : deck_cursor + 8]
                deck_cursor += 8
                hand_sizes.fill_(4)
                bayesian_w.fill_(1.0)

                # Each player legally sees their own newly dealt 4 cards
                ones_4 = torch.ones((B, 4), dtype=torch.float32, device=device)
                seen_by_rank[:, 0, :].scatter_add_(1, self.card_rank[hands[:, 0, :]], ones_4)
                seen_by_rank[:, 1, :].scatter_add_(1, self.card_rank[hands[:, 1, :]], ones_4)

                rem_deck = 52 - deck_cursor
                is_final_deal = rem_deck == 0

                for _ply in range(8):
                    actor = current_actor
                    opp = 1 - actor

                    # Gather actor-perspective tensors
                    actor_hand = hands[batch_idx, actor, :]  # [B, 4]
                    actor_hsize = hand_sizes[batch_idx, actor]  # [B]
                    opp_hsize = hand_sizes[batch_idx, opp]  # [B]

                    actor_true_pts = hand_pts[batch_idx, actor]
                    opp_true_pts = hand_pts[batch_idx, opp]
                    # Strictly hide initial 3 hidden card points from non-capturer
                    opp_took_init = init_captured & (init_capturer == opp)
                    opp_known_pts = torch.where(
                        opp_took_init, opp_true_pts - init_hidden_pts + 0.75, opp_true_pts
                    )

                    actor_cnt = hand_cnt[batch_idx, actor]
                    opp_cnt = hand_cnt[batch_idx, opp]
                    last_cap_rel = torch.where(
                        last_cap == actor,
                        torch.zeros_like(last_cap),
                        torch.where(last_cap == opp, torch.ones_like(last_cap), torch.full_like(last_cap, -1)),
                    )

                    actor_seen = seen_by_rank[batch_idx, actor, :]  # [B, 13]
                    actor_unseen = (4.0 - actor_seen).clamp(min=0.0)
                    actor_bw = bayesian_w[batch_idx, actor, :]  # [B, 13]

                    actor_w = weights_per_player[batch_idx, actor, :]  # [B, 11]
                    actor_aggr = base_aggr_per_player[batch_idx, actor]  # [B]
                    actor_mode = mode_per_player[batch_idx, actor]  # [B]
                    actor_mbase = match_scores[batch_idx, actor]
                    opp_mbase = match_scores[batch_idx, opp]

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
                        target_score=target_score,
                        my_match_base=actor_mbase,
                        opp_match_base=opp_mbase,
                        unseen_by_rank=actor_unseen,
                        bayesian_w=actor_bw,
                        base_w=actor_w,
                        base_aggr=actor_aggr,
                        mode=actor_mode,
                        rng_gen=rng_gen,
                    )

                    played_card = actor_hand[batch_idx, chosen_slot]  # [B]
                    played_rank = self.card_rank[played_card]
                    played_pts = self.card_points[played_card]

                    # Remove played card from actor's hand
                    hands[batch_idx, actor, chosen_slot] = EMPTY_CARD
                    hand_sizes[batch_idx, actor] -= 1

                    # Opponent legally sees the played card
                    opp_seen_slice = seen_by_rank[batch_idx, opp, :]
                    opp_seen_slice.scatter_add_(1, played_rank.unsqueeze(1), ones_b)
                    seen_by_rank[batch_idx, opp, :] = opp_seen_slice

                    # Evaluate capture / Pişti
                    top_before = pile_top_rank
                    len_before = pile_len
                    vpts_before = pile_vis_pts

                    has_p = len_before > 0
                    is_m = has_p & (played_rank == top_before)
                    is_j = played_rank == RANK_JACK
                    is_cap = has_p & (is_m | is_j)
                    is_single = len_before == 1
                    is_jp = is_single & is_m & is_j & (self.jack_pisti_points > 0)
                    is_np = is_single & is_m & (~is_j)
                    p_bonus = torch.where(
                        is_jp,
                        torch.full_like(played_pts, self.jack_pisti_points),
                        torch.where(is_np, torch.full_like(played_pts, 10.0), torch.zeros_like(played_pts)),
                    )

                    # Update opponent's Bayesian belief about `actor`'s remaining hand
                    opp_bw = bayesian_w[batch_idx, opp, :].clone()  # [B, 13]
                    safe_top_b = top_before.clamp(0, 12).unsqueeze(1)
                    valid_top = has_p & (top_before < 13)

                    # Case 1: Actor passed on capture
                    passed = valid_top & (~is_cap)
                    single_pass = passed & is_single
                    multi_pass = passed & (~is_single)

                    # Rank multiplier on top_before
                    top_mult = torch.ones(B, dtype=torch.float32, device=device)
                    top_mult = torch.where(
                        single_pass & (top_before == RANK_JACK),
                        torch.full_like(top_mult, 0.02 if self.jack_pisti_points > 0 else 0.12),
                        top_mult,
                    )
                    top_mult = torch.where(
                        single_pass & (top_before != RANK_JACK),
                        torch.full_like(top_mult, 0.03),
                        top_mult,
                    )
                    top_mult = torch.where(
                        multi_pass,
                        torch.where(
                            (len_before >= 4) | (vpts_before >= 2.0),
                            torch.full_like(top_mult, 0.04),
                            torch.full_like(top_mult, 0.09),
                        ),
                        top_mult,
                    )
                    # Case 3: Actor spent Jack instead of matching non-Jack top_before
                    jack_instead = valid_top & is_cap & is_j & (~is_jp) & (top_before != RANK_JACK)
                    top_mult = torch.where(jack_instead, torch.full_like(top_mult, 0.08), top_mult)

                    cur_top_w = torch.gather(opp_bw, 1, safe_top_b).squeeze(1)
                    opp_bw.scatter_(1, safe_top_b, (cur_top_w * top_mult).clamp(0.015, 1.0).unsqueeze(1))

                    # Jack multiplier when actor passed on non-Jack pile
                    j_pass_nonj = passed & (top_before != RANK_JACK)
                    j_mult = torch.ones(B, dtype=torch.float32, device=device)
                    j_single_m = torch.where(
                        vpts_before >= 3.0,
                        0.18,
                        torch.where(vpts_before >= 2.0, 0.28, torch.where(vpts_before >= 1.0, 0.65, 0.88)),
                    )
                    j_multi_m = torch.where(
                        (vpts_before >= 3.0) | (len_before >= 6),
                        0.10,
                        torch.where(
                            (vpts_before >= 2.0) | (len_before >= 4),
                            0.22,
                            torch.where((vpts_before >= 1.0) | (len_before >= 3), 0.48, 0.82),
                        ),
                    )
                    j_mult = torch.where(
                        j_pass_nonj,
                        torch.where(is_single, j_single_m, j_multi_m),
                        j_mult,
                    )
                    opp_bw[:, RANK_JACK] = (opp_bw[:, RANK_JACK] * j_mult).clamp(0.015, 1.0)
                    bayesian_w[batch_idx, opp, :] = opp_bw

                    # Apply capture / non-capture to true table & player piles
                    first_cap = is_cap & (~init_captured)
                    if bool(first_cap.any().item()):
                        # Reveal the 3 hidden cards ONLY to the capturing player's seen_by_rank!
                        fc_idx = batch_idx[first_cap]
                        fc_actor = actor[first_cap]
                        fc_ranks = init_hidden_ranks[first_cap]  # [K, 3]
                        ones_3 = torch.ones((fc_idx.shape[0], 3), dtype=torch.float32, device=device)
                        actor_seen_fc = seen_by_rank[fc_idx, fc_actor, :]
                        actor_seen_fc.scatter_add_(1, fc_ranks, ones_3)
                        seen_by_rank[fc_idx, fc_actor, :] = actor_seen_fc
                        init_captured = init_captured | first_cap
                        init_capturer = torch.where(first_cap, actor, init_capturer)

                    cap_pts_gain = torch.where(is_cap, pile_actual_pts + played_pts + p_bonus, torch.zeros_like(played_pts))
                    cap_cnt_gain = torch.where(is_cap, len_before + 1, torch.zeros_like(len_before))

                    hand_pts[batch_idx, actor] += cap_pts_gain
                    hand_cnt[batch_idx, actor] += cap_cnt_gain
                    last_cap = torch.where(is_cap, actor, last_cap)

                    pile_len = torch.where(is_cap, torch.zeros_like(len_before), len_before + 1)
                    pile_actual_pts = torch.where(is_cap, torch.zeros_like(pile_actual_pts), pile_actual_pts + played_pts)
                    pile_vis_pts = torch.where(is_cap, torch.zeros_like(vpts_before), vpts_before + played_pts)
                    pile_top_rank = torch.where(is_cap, torch.full_like(top_before, EMPTY_RANK), played_rank)

                    current_actor = opp

            # ---- End of Hand Scoring (award leftover table cards + 27+ card majority) ----
            has_rem = (pile_len > 0) & (last_cap >= 0)
            if bool(has_rem.any().item()):
                r_idx = batch_idx[has_rem]
                r_lc = last_cap[has_rem]
                hand_pts[r_idx, r_lc] += pile_actual_pts[has_rem]
                hand_cnt[r_idx, r_lc] += pile_len[has_rem]

            hand_pts[:, 0] += torch.where(hand_cnt[:, 0] > hand_cnt[:, 1], 3.0, 0.0)
            hand_pts[:, 1] += torch.where(hand_cnt[:, 1] > hand_cnt[:, 0], 3.0, 0.0)

            active_mask = ~match_done
            match_scores = torch.where(active_mask.unsqueeze(1), match_scores + hand_pts, match_scores)
            hands_played = hands_played + active_mask.to(torch.long)

            if target_score == 0:
                newly_done = active_mask
            else:
                reached = (match_scores[:, 0] >= target_score) | (match_scores[:, 1] >= target_score)
                not_tied = match_scores[:, 0] != match_scores[:, 1]
                newly_done = active_mask & reached & not_tied

            win_code = torch.where(
                match_scores[:, 0] > match_scores[:, 1],
                torch.zeros(B, dtype=torch.long, device=device),
                torch.where(
                    match_scores[:, 1] > match_scores[:, 0],
                    torch.ones(B, dtype=torch.long, device=device),
                    torch.full((B,), 2, dtype=torch.long, device=device),
                ),
            )
            match_winner = torch.where(newly_done, win_code, match_winner)
            match_done = match_done | newly_done
            hand_starter = 1 - hand_starter

        # Finalize any unfinished match (rare extreme tie) by score comparison
        still_open = ~match_done
        if bool(still_open.any().item()):
            win_code = torch.where(
                match_scores[:, 0] > match_scores[:, 1],
                torch.zeros(B, dtype=torch.long, device=device),
                torch.where(
                    match_scores[:, 1] > match_scores[:, 0],
                    torch.ones(B, dtype=torch.long, device=device),
                    torch.full((B,), 2, dtype=torch.long, device=device),
                ),
            )
            match_winner = torch.where(still_open, win_code, match_winner)

        return match_scores, match_winner, hands_played


# =============================================================================
# 4. Hansen CMA-ES Optimizer (PyTorch Float64 Exact Eigendecomposition)
# =============================================================================

class TorchCmaEs:
    def __init__(
        self,
        initial_mean: torch.Tensor,
        initial_sigma: float = 0.20,
        population_size: int = 16,
        seed: int = 20261225,
    ):
        self.dim = initial_mean.numel()
        self.mean = initial_mean.to(dtype=torch.float64).clone()
        self.sigma = float(initial_sigma)
        self.lam = int(population_size)
        self.mu = self.lam // 2
        self.generation = 0

        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(seed)

        n = self.dim
        raw_w = torch.tensor(
            [math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)],
            dtype=torch.float64,
        )
        self.weights = raw_w / raw_w.sum()
        self.mu_eff = float(1.0 / (self.weights.pow(2).sum().item()))

        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = torch.zeros(n, dtype=torch.float64)
        self.ps = torch.zeros(n, dtype=torch.float64)
        self.C = torch.eye(n, dtype=torch.float64)
        self.B = torch.eye(n, dtype=torch.float64)
        self.D = torch.ones(n, dtype=torch.float64)
        self.inv_sqrt_C = torch.eye(n, dtype=torch.float64)

    def ask(self) -> torch.Tensor:
        """Returns [lam, dim] clamped candidates in [0, 1]."""
        z = torch.randn((self.lam, self.dim), generator=self.rng, dtype=torch.float64)
        step = (z * self.D.unsqueeze(0)) @ self.B.T
        x = self.mean.unsqueeze(0) + self.sigma * step
        return x.clamp(0.0, 1.0)

    def tell(self, candidates: torch.Tensor, fitnesses: List[float]) -> None:
        self.generation += 1
        order = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
        top_x = candidates[order[: self.mu]]  # [mu, dim]

        old_mean = self.mean.clone()
        self.mean = (self.weights.unsqueeze(1) * top_x).sum(dim=0).clamp(0.0, 1.0)
        yw = (self.mean - old_mean) / max(1e-12, self.sigma)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * (
            self.inv_sqrt_C @ yw
        )
        ps_norm = float(torch.linalg.norm(self.ps).item())
        hsig = (
            1.0
            if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.generation))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
            else 0.0
        )

        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(
            self.cc * (2.0 - self.cc) * self.mu_eff
        ) * yw

        y_top = (top_x - old_mean.unsqueeze(0)) / max(1e-12, self.sigma)  # [mu, dim]
        rank_mu = (y_top.T * self.weights.unsqueeze(0)) @ y_top
        c1a = self.c1 * (1.0 - (1.0 - hsig * hsig) * self.cc * (2.0 - self.cc))
        self.C = (
            (1.0 - c1a - self.cmu) * self.C
            + self.c1 * torch.outer(self.pc, self.pc)
            + self.cmu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)

        exp_arg = max(-1.0, min(1.0, (self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)))
        self.sigma = max(0.012, min(0.45, self.sigma * math.exp(exp_arg)))

        eigvals, eigvecs = torch.linalg.eigh(self.C)
        eigvals = eigvals.clamp(min=1e-12)
        self.B = eigvecs
        self.D = torch.sqrt(eigvals)
        self.inv_sqrt_C = self.B @ torch.diag(1.0 / self.D) @ self.B.T


# =============================================================================
# 5. League Evaluation & Holdout Runner
# =============================================================================

@dataclass
class LeagueOpponent:
    name: str
    mode: int           # 0=beginner, 1=intermediate, 2=hard/bayesian
    aggression: float
    weight: float
    pairs: int
    weights_tensor: torch.Tensor


def evaluate_population_against_league(
    sim: CudaPistiBatchSimulator,
    cand_weights_batch: torch.Tensor,  # [K, 11] on device
    league: List[LeagueOpponent],
    gen_seed_base: int,
    target_score: int,
    max_batch: int,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Evaluate all K candidates (index 0 = baseline anchor, 1..K-1 = CMA-ES candidates)
    against every LeagueOpponent using identical CRN duplicate decks (seat 0 + seat 1).
    """
    K = cand_weights_batch.shape[0]
    device = sim.device

    weighted_fit = torch.zeros(K, dtype=torch.float64, device="cpu")
    total_w = sum(opp.weight for opp in league)
    total_wins = torch.zeros(K, dtype=torch.float64, device="cpu")
    total_matches = torch.zeros(K, dtype=torch.float64, device="cpu")
    total_diff = torch.zeros(K, dtype=torch.float64, device="cpu")

    for o_idx, opp in enumerate(league):
        # Process opp.pairs in chunks so B = K * chunk_pairs * 2 <= max_batch
        chunk_pairs = max(1, max_batch // max(1, K * 2))
        opp_wins = torch.zeros(K, dtype=torch.float64, device="cpu")
        opp_diff = torch.zeros(K, dtype=torch.float64, device="cpu")
        opp_total = opp.pairs * 2

        done_pairs = 0
        while done_pairs < opp.pairs:
            cur_pairs = min(chunk_pairs, opp.pairs - done_pairs)
            seeds = torch.arange(
                gen_seed_base + o_idx * 100003 + done_pairs * 37,
                gen_seed_base + o_idx * 100003 + (done_pairs + cur_pairs) * 37,
                37,
                dtype=torch.long,
            )
            # Duplicate seats: first half candidate=seat0, second half candidate=seat1
            # Layout: [2 seats, K candidates, cur_pairs] -> flattened B = 2 * K * cur_pairs
            B = 2 * K * cur_pairs
            w_pair = torch.zeros((B, 2, DIM), dtype=torch.float32, device=device)
            a_pair = torch.zeros((B, 2), dtype=torch.float32, device=device)
            m_pair = torch.zeros((B, 2), dtype=torch.long, device=device)

            cand_exp = cand_weights_batch.unsqueeze(1).expand(K, cur_pairs, DIM).reshape(K * cur_pairs, DIM)
            opp_exp = opp.weights_tensor.view(1, DIM).expand(K * cur_pairs, DIM)

            half = K * cur_pairs
            # Seat 0 = candidate, Seat 1 = opponent
            w_pair[:half, 0, :] = cand_exp
            w_pair[:half, 1, :] = opp_exp
            a_pair[:half, 0] = 50.0
            a_pair[:half, 1] = opp.aggression
            m_pair[:half, 0] = 2
            m_pair[:half, 1] = opp.mode

            # Seat 1 = candidate, Seat 0 = opponent (exact same decks!)
            w_pair[half:, 1, :] = cand_exp
            w_pair[half:, 0, :] = opp_exp
            a_pair[half:, 1] = 50.0
            a_pair[half:, 0] = opp.aggression
            m_pair[half:, 1] = 2
            m_pair[half:, 0] = opp.mode

            scores, winner, _ = sim.simulate_matches_batch(
                weights_per_player=w_pair,
                base_aggr_per_player=a_pair,
                mode_per_player=m_pair,
                deck_seeds_unique=seeds,
                target_score=target_score,
            )

            # Collect candidate scores & wins for seat0 and seat1
            w0 = winner[:half].view(K, cur_pairs)
            w1 = winner[half:].view(K, cur_pairs)
            s0 = (scores[:half, 0] - scores[:half, 1]).view(K, cur_pairs)
            s1 = (scores[half:, 1] - scores[half:, 0]).view(K, cur_pairs)

            cand_w0 = (w0 == 0).to(torch.float32) + 0.5 * (w0 == 2).to(torch.float32)
            cand_w1 = (w1 == 1).to(torch.float32) + 0.5 * (w1 == 2).to(torch.float32)

            opp_wins += (cand_w0.sum(dim=1) + cand_w1.sum(dim=1)).cpu().to(torch.float64)
            opp_diff += (s0.sum(dim=1) + s1.sum(dim=1)).cpu().to(torch.float64)
            done_pairs += cur_pairs

        wr = opp_wins / opp_total
        avg_d = opp_diff / opp_total
        opp_fit = wr + 0.16 * torch.tanh(avg_d / 22.0)

        weighted_fit += opp.weight * opp_fit
        total_wins += opp_wins
        total_matches += opp_total
        total_diff += opp_diff

    fitnesses = (weighted_fit / max(1e-9, total_w)).tolist()
    win_rates = (total_wins / total_matches.clamp(min=1.0)).tolist()
    avg_diffs = (total_diff / total_matches.clamp(min=1.0)).tolist()
    return fitnesses, win_rates, avg_diffs


def compute_elo(wr: float) -> float:
    p = max(0.005, min(0.995, wr))
    return round(-400.0 * math.log10(1.0 / p - 1.0), 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pişti AI — CUDA-Accelerated League Self-Play + CMA-ES Optimizer"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gens", type=int, default=40, help="Number of CMA-ES generations (default: 40)")
    parser.add_argument("--pop", type=int, default=16, help="Population size per generation (default: 16)")
    parser.add_argument(
        "--matches-per-opp",
        type=int,
        default=128,
        help="Duplicate pairs per opponent per candidate per gen (128 pairs = 256 matches/opp; 4 opps = 1024 matches/cand)",
    )
    parser.add_argument(
        "--holdout-pairs",
        type=int,
        default=1024,
        help="Independent holdout duplicate pairs (1024 pairs = 2048 unseen 101-pt matches)",
    )
    parser.add_argument("--target-score", type=int, default=101, choices=[0, 51, 101, 151])
    parser.add_argument("--max-batch", type=int, default=16384, help="Max simultaneous GPU matches per kernel wave")
    parser.add_argument("--sigma", type=float, default=0.18, help="Initial CMA-ES step size")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--out", default="cmaes-cuda-result.json", help="Output JSON report path")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 74)
    print(" Pişti AI — CUDA League Self-Play + CMA-ES Optimizatörü")
    print("=" * 74)
    print(f" Cihaz          : {device} ({gpu_name})")
    print(f" Nesil / Pop    : {args.gens} nesil x {args.pop} aday")
    print(f" Aday Başına    : {args.matches_per_opp * 2 * 4:,} eşleştirilmiş {args.target_score}'lik maç / nesil")
    print(f" Toplam Eğitim  : ~{args.gens * (args.pop + 1) * args.matches_per_opp * 2 * 4:,} tam maç")
    print(f" Holdout Testi  : {args.holdout_pairs * 2:,} bağımsız eşleştirilmiş maç")
    print("=" * 74)

    sim = CudaPistiBatchSimulator(device=device, jack_pisti_points=20)
    base_dict = default_weights_dict()
    base_tensor = weights_dict_to_tensor(base_dict, device)
    champion_tensor = base_tensor.clone()

    opt = TorchCmaEs(
        initial_mean=weights_to_normalized(base_dict),
        initial_sigma=args.sigma,
        population_size=args.pop,
        seed=args.seed,
    )

    t_start = time.perf_counter()
    best_margin = -1e9
    best_cand_u = weights_to_normalized(base_dict)
    gen_logs = []

    for gen in range(1, args.gens + 1):
        t_gen = time.perf_counter()
        cand_u = opt.ask()  # [pop, DIM]
        cand_w = normalized_batch_to_weights_tensor(cand_u, device)  # [pop, DIM]
        eval_batch = torch.cat([base_tensor.unsqueeze(0), cand_w], dim=0)  # [pop+1, DIM]

        league = [
            LeagueOpponent("champion-bayesian-50", 2, 50.0, 0.45, args.matches_per_opp, champion_tensor),
            LeagueOpponent("human-aggressive-85", 1, 85.0, 0.20, args.matches_per_opp, base_tensor),
            LeagueOpponent("human-passive-15", 1, 15.0, 0.20, args.matches_per_opp, base_tensor),
            LeagueOpponent("human-noisy-beginner", 0, 50.0, 0.15, max(16, args.matches_per_opp // 2), base_tensor),
        ]

        fitnesses, win_rates, avg_diffs = evaluate_population_against_league(
            sim=sim,
            cand_weights_batch=eval_batch,
            league=league,
            gen_seed_base=100000 + gen * 1000003,
            target_score=args.target_score,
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
            best_cand_u = cand_u[best_idx].clone()

        if gen % 8 == 0:
            champion_tensor = normalized_batch_to_weights_tensor(opt.mean.unsqueeze(0), device).squeeze(0)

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

    # =========================================================================
    # Independent Out-of-Sample Holdout Validation
    # =========================================================================
    print(f"\n=== Bağımsız Holdout Doğrulaması ({args.holdout_pairs * 2:,} görülmemiş 101'lik maç) ===")
    mean_dict = normalized_to_weights_dict(opt.mean)
    best_dict = normalized_to_weights_dict(best_cand_u)
    mean_tensor = weights_dict_to_tensor(mean_dict, device)
    best_tensor = weights_dict_to_tensor(best_dict, device)

    h2h_opp = [LeagueOpponent("baseline-h2h", 2, 50.0, 1.0, args.holdout_pairs, base_tensor)]
    _, h2h_wrs, h2h_diffs = evaluate_population_against_league(
        sim=sim,
        cand_weights_batch=torch.stack([mean_tensor, best_tensor], dim=0),
        league=h2h_opp,
        gen_seed_base=987654321,
        target_score=args.target_score,
        max_batch=args.max_batch,
    )

    total_h = args.holdout_pairs * 2
    se = math.sqrt(0.25 / total_h)
    for label, wr, diff in [("CMA-ES Mean", h2h_wrs[0], h2h_diffs[0]), ("CMA-ES Best", h2h_wrs[1], h2h_diffs[1])]:
        z = (wr - 0.5) / se
        print(
            f"  {label} vs Taban: WR=%{wr * 100:.2f} | Ort. Fark={diff:+.2f} | "
            f"Elo={compute_elo(wr):+.1f} | z={z:+.2f}"
        )

    if h2h_wrs[0] >= h2h_wrs[1]:
        winner_label, winner_dict, winner_tensor, winner_wr, winner_diff = (
            "CMA-ES Mean", mean_dict, mean_tensor, h2h_wrs[0], h2h_diffs[0]
        )
    else:
        winner_label, winner_dict, winner_tensor, winner_wr, winner_diff = (
            "CMA-ES Best", best_dict, best_tensor, h2h_wrs[1], h2h_diffs[1]
        )

    # Human League Holdout
    human_league_holdout = [
        LeagueOpponent("human-aggressive-85", 1, 85.0, 0.34, args.holdout_pairs // 2, base_tensor),
        LeagueOpponent("human-passive-15", 1, 15.0, 0.33, args.holdout_pairs // 2, base_tensor),
        LeagueOpponent("human-noisy-beginner", 0, 50.0, 0.33, args.holdout_pairs // 2, base_tensor),
    ]
    _, l_wrs, l_diffs = evaluate_population_against_league(
        sim=sim,
        cand_weights_batch=torch.stack([base_tensor, winner_tensor], dim=0),
        league=human_league_holdout,
        gen_seed_base=112233445,
        target_score=args.target_score,
        max_batch=args.max_batch,
    )
    print("\n=== İnsan Arketip Ligi Holdout Karşılaştırması ===")
    print(f"  Taban Ağırlıklar      : WR=%{l_wrs[0] * 100:.2f} | Ort. Fark={l_diffs[0]:+.2f}")
    print(f"  Optimize ({winner_label}): WR=%{l_wrs[1] * 100:.2f} | Ort. Fark={l_diffs[1]:+.2f}")

    elapsed = time.perf_counter() - t_start
    report = {
        "device": f"{device} ({gpu_name})",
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
    print("\nKazanan Ağırlıklar (src/ai/evaluator.ts -> DEFAULT_BASE_EVAL_WEIGHTS):")
    print(json.dumps(winner_dict, indent=2))
    print("\nProje motorunda doğrulayıp uygulamak için:")
    print(f"  npm run apply:cuda-weights -- {out_path}")


if __name__ == "__main__":
    main()
