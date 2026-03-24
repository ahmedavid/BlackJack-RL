"""Evaluation utilities for trained RL blackjack agents.

Provides greedy policy evaluation, policy table extraction,
and comparison against known basic strategy.
"""

import numpy as np
from typing import Optional

from config import ACTIONS, ACTION_NAMES, CountingConfig, RuleConfig
from environment.blackjack_env import BlackjackEnv, state_to_key
from agents.base_agent import BaseAgent


# Reference basic strategy (6-deck, S17, no surrender, no DAS)
# Format: BASIC_STRATEGY_HARD[player_sum][dealer_upcard] = action
# Dealer upcard: index 0 = card value 2, index 9 = card value 11 (Ace)
# Simplified from standard charts — H=hit, S=stand, D=double(else hit), Ds=double(else stand)

# Action codes for reference
H, S, D, Ds = 1, 0, 2, 2  # D and Ds both map to double action index

BASIC_STRATEGY_HARD = {
    #         2   3   4   5   6   7   8   9  10   A
    5:       [H,  H,  H,  H,  H,  H,  H,  H,  H,  H],
    6:       [H,  H,  H,  H,  H,  H,  H,  H,  H,  H],
    7:       [H,  H,  H,  H,  H,  H,  H,  H,  H,  H],
    8:       [H,  H,  H,  H,  H,  H,  H,  H,  H,  H],
    9:       [H,  D,  D,  D,  D,  H,  H,  H,  H,  H],
    10:      [D,  D,  D,  D,  D,  D,  D,  D,  H,  H],
    11:      [D,  D,  D,  D,  D,  D,  D,  D,  D,  D],
    12:      [H,  H,  S,  S,  S,  H,  H,  H,  H,  H],
    13:      [S,  S,  S,  S,  S,  H,  H,  H,  H,  H],
    14:      [S,  S,  S,  S,  S,  H,  H,  H,  H,  H],
    15:      [S,  S,  S,  S,  S,  H,  H,  H,  H,  H],
    16:      [S,  S,  S,  S,  S,  H,  H,  H,  H,  H],
    17:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
    18:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
    19:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
    20:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
    21:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
}

BASIC_STRATEGY_SOFT = {
    #         2   3   4   5   6   7   8   9  10   A
    13:      [H,  H,  H,  D,  D,  H,  H,  H,  H,  H],
    14:      [H,  H,  H,  D,  D,  H,  H,  H,  H,  H],
    15:      [H,  H,  D,  D,  D,  H,  H,  H,  H,  H],
    16:      [H,  H,  D,  D,  D,  H,  H,  H,  H,  H],
    17:      [H,  D,  D,  D,  D,  H,  H,  H,  H,  H],
    18:      [Ds, Ds, Ds, Ds, Ds, S,  S,  H,  H,  H],
    19:      [S,  S,  S,  S,  Ds, S,  S,  S,  S,  S],
    20:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
    21:      [S,  S,  S,  S,  S,  S,  S,  S,  S,  S],
}


def _dealer_upcard_index(upcard_value: int) -> int:
    """Convert dealer upcard value (1-10) to table index (0-9). Ace=1 -> index 9."""
    if upcard_value == 1:
        return 9  # Ace is last column
    return upcard_value - 2


def extract_policy_tables(agent: BaseAgent) -> dict:
    """Extract the learned policy as human-readable tables.

    Returns dict with:
        'hard': 2D array [player_sum 5-21] x [dealer 2-A] of action indices
        'soft': 2D array [player_sum 13-21] x [dealer 2-A] of action indices
    """
    hard_table = np.full((17, 10), -1, dtype=int)  # rows: 5-21, cols: 2-A
    soft_table = np.full((9, 10), -1, dtype=int)    # rows: 13-21, cols: 2-A

    dealer_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]  # 1=Ace

    for i, psum in enumerate(range(5, 22)):
        for j, dv in enumerate(dealer_values):
            # Hard hand (no usable ace)
            key = (psum, dv, False, 0)  # pair_value=0 for non-pair
            actions = [a for (s, a) in agent.Q if s == key]
            if actions:
                hard_table[i, j] = agent.greedy_action(key, actions)

    for i, psum in enumerate(range(13, 22)):
        for j, dv in enumerate(dealer_values):
            # Soft hand (usable ace)
            key = (psum, dv, True, 0)  # pair_value=0 for non-pair
            actions = [a for (s, a) in agent.Q if s == key]
            if actions:
                soft_table[i, j] = agent.greedy_action(key, actions)

    return {"hard": hard_table, "soft": soft_table}


def compare_to_basic_strategy(agent: BaseAgent) -> dict:
    """Compare the agent's learned policy to reference basic strategy.

    Returns dict with:
        'hard_agreement': float (0-1)
        'soft_agreement': float (0-1)
        'total_agreement': float (0-1)
        'hard_differences': list of (player_sum, dealer_upcard, learned, reference)
        'soft_differences': list of (player_sum, dealer_upcard, learned, reference)
    """
    hard_match, hard_total = 0, 0
    soft_match, soft_total = 0, 0
    hard_diffs = []
    soft_diffs = []

    dealer_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]

    # Hard hands
    for psum in range(5, 22):
        if psum not in BASIC_STRATEGY_HARD:
            continue
        for j, dv in enumerate(dealer_values):
            key = (psum, dv, False, 0)  # non-pair
            actions = [a for (s, a) in agent.Q if s == key]
            if not actions:
                continue

            learned = agent.greedy_action(key, actions)
            reference = BASIC_STRATEGY_HARD[psum][j]

            # For doubles: if agent picks hit/stand instead of double,
            # consider hit as a match (double isn't always available)
            hard_total += 1
            if learned == reference:
                hard_match += 1
            elif reference == D and learned == H:
                hard_match += 1  # double or hit — hit is acceptable fallback
            else:
                hard_diffs.append((psum, dv, ACTION_NAMES.get(learned, '?'),
                                   ACTION_NAMES.get(reference, '?')))

    # Soft hands
    for psum in range(13, 22):
        if psum not in BASIC_STRATEGY_SOFT:
            continue
        for j, dv in enumerate(dealer_values):
            key = (psum, dv, True, 0)  # non-pair
            actions = [a for (s, a) in agent.Q if s == key]
            if not actions:
                continue

            learned = agent.greedy_action(key, actions)
            reference = BASIC_STRATEGY_SOFT[psum][j]

            soft_total += 1
            if learned == reference:
                soft_match += 1
            elif reference == D and learned in (H, S):
                soft_match += 1
            else:
                soft_diffs.append((psum, dv, ACTION_NAMES.get(learned, '?'),
                                   ACTION_NAMES.get(reference, '?')))

    return {
        "hard_agreement": hard_match / max(hard_total, 1),
        "soft_agreement": soft_match / max(soft_total, 1),
        "total_agreement": (hard_match + soft_match) / max(hard_total + soft_total, 1),
        "hard_differences": hard_diffs,
        "soft_differences": soft_diffs,
    }


def format_policy_table(table: np.ndarray, row_labels: list,
                        col_labels: list) -> str:
    """Format a policy table as a readable ASCII string."""
    action_chars = {0: 'S', 1: 'H', 2: 'D', 3: 'P', 4: 'R', -1: '?'}
    lines = []

    # Header
    header = "     " + "  ".join(f"{c:>3}" for c in col_labels)
    lines.append(header)
    lines.append("-" * len(header))

    for i, label in enumerate(row_labels):
        row_str = f"{label:>4} |"
        for j in range(table.shape[1]):
            char = action_chars.get(table[i, j], '?')
            row_str += f"  {char:>2}"
        lines.append(row_str)

    return "\n".join(lines)
