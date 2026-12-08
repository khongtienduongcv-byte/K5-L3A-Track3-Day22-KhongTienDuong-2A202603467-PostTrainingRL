"""Hand-worked unit tests for Bonus S4 (Dr. GRPO & sequence-level IS)."""

import math
import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss, sequence_is_loss


def test_dr_grpo_hand_worked_advantages_vs_grpo():
    rewards = [1.0, 0.0, 0.0, 1.0]
    grpo_adv, _ = group_advantages(rewards, G=4)
    dr_adv = dr_grpo_advantages(rewards, G=4)
    assert dr_adv == [0.5, -0.5, -0.5, 0.5]
    # Standard GRPO amplifies the signal by 1 / sample_std (~1.73x)
    assert grpo_adv[0] > dr_adv[0]


def test_dr_grpo_hand_worked_loss_vs_grpo_and_dapo():
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    # Fixed denominator N * max_len = 2 * 4 = 8 -> (-1 + 3) / 8 = 0.25
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_sequence_level_is_hand_worked():
    # Token ratios [1.0, 1.44] -> geometric mean = sqrt(1.44) = 1.2
    log_ratios = [math.log(1.0), math.log(1.44), math.log(99.0)]
    mask = [1, 1, 0]  # 3rd token masked out
    # With adv = +1.0 and eps_high = 0.28, seq_ratio = 1.2 <= 1.28 -> not clipped -> loss = -1.2
    assert sequence_is_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.2)
    # With eps_high = 0.10, seq_ratio = 1.2 clipped to 1.1 -> loss = -1.1
    assert sequence_is_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.10) == pytest.approx(-1.1)
    # Negative advantage with ratio 0.70 < 1 - 0.2 = 0.80 -> clipped to 0.8 -> -min(-0.7, -0.8) = +0.8
    assert sequence_is_loss([math.log(0.70)], [1], adv=-1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(0.8)
