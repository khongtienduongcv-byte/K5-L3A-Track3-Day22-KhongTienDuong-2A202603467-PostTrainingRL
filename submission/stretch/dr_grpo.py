"""Bonus S4: Dr. GRPO objective and sequence-level importance sampling (GSPO-style).

Hand-worked comparison on toy batch:
  rewards = [1.0, 0.0, 0.0, 1.0], G = 4
  - Standard GRPO divides (r - mean) by sample std (~0.5774 + 1e-4) -> +/-0.8659
  - Dr. GRPO removes std division (eliminates difficulty bias) -> A_i = r_i - mean = [+0.5, -0.5, -0.5, +0.5]
  - Per-token losses [[-1.0], [1.0, 1.0, 1.0]], mask [[1], [1, 1, 1]], max_len = 4:
    * GRPO: ( (-1.0)/1 + (3.0)/3 ) / 2 = 0.0 (shorter sequence has 3x per-token weight)
    * DAPO: (-1.0 + 3.0) / 4 = 0.5 (average over active tokens)
    * Dr. GRPO: (-1.0 + 3.0) / (2 * 4) = 0.25 (fixed denominator N * max_len removes length bias)

Sequence-level importance sampling:
  Given token log-ratios d_t = log(pi_new(y_t)/pi_old(y_t)) on active tokens (mask=1):
    seq_ratio = exp(mean(d_t))   (geometric mean of token ratios)
    loss_seq = -min(seq_ratio * adv, clamp(seq_ratio, 1 - eps_low, 1 + eps_high) * adv)
"""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute unscaled group-centered advantages A_i = r_i - mean(group)."""
    if not isinstance(rewards, list) or any(type(r) not in (int, float) or not math.isfinite(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards)")
    out: list[float] = []
    for i in range(0, len(rewards), G):
        grp = [float(r) for r in rewards[i:i + G]]
        mu = sum(grp) / G
        out.extend(r - mu for r in grp)
    return out


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate masked token losses using fixed denominator len(per_token) * max_len."""
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask length mismatch")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags):
            raise ValueError("row length mismatch")
        for loss, flag in zip(losses, flags):
            if flag not in (0, 1) or type(flag) is not int:
                raise ValueError("mask must contain int 0 or 1")
            if flag == 1:
                total += float(loss)
    return float(total / (len(per_token) * max_len))


def sequence_is_loss(token_log_ratios: list[float], mask: list[int], adv: float,
                     eps_low: float = 0.2, eps_high: float = 0.28) -> float:
    """Compute clipped surrogate loss using sequence-level geometric-mean importance ratio."""
    if len(token_log_ratios) != len(mask):
        raise ValueError("token_log_ratios and mask length mismatch")
    active = [float(d) for d, m in zip(token_log_ratios, mask) if m == 1]
    if not active:
        return 0.0
    seq_ratio = math.exp(sum(active) / len(active))
    clipped = min(max(seq_ratio, 1.0 - eps_low), 1.0 + eps_high)
    return float(-min(seq_ratio * float(adv), clipped * float(adv)))
