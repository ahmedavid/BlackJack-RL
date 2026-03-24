"""Central configuration for the BlackJack RL project.

Defines all hyperparameters, rule configurations, and scenario presets.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class RuleConfig:
    """Blackjack game rules configuration."""
    num_decks: int = 6
    dealer_hits_soft_17: bool = False
    surrender_allowed: bool = False
    double_after_split: bool = False
    blackjack_payout: float = 1.5
    min_cards_before_reshuffle: int = 52  # reshuffle when shoe drops below this

    def __str__(self) -> str:
        flags = []
        if self.dealer_hits_soft_17:
            flags.append("DH17")
        if self.surrender_allowed:
            flags.append("SUR")
        if self.double_after_split:
            flags.append("DAS")
        return f"{self.num_decks}D " + (" ".join(flags) if flags else "default")


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    num_episodes: int = 5_000_000
    eval_interval: int = 100_000
    eval_episodes: int = 100_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_episodes: int = 3_000_000
    learning_rate: float = 0.01       # alpha for TD methods
    discount_factor: float = 1.0       # gamma — undiscounted episodic task


@dataclass
class CountingConfig:
    """Card counting configuration."""
    use_counting: bool = False
    true_count_min: int = -5
    true_count_max: int = 15
    bet_unit: float = 1.0
    bet_spread: float = 12.0  # max bet = spread * unit


# Action indices used throughout the project
ACTIONS = {
    "stand": 0,
    "hit": 1,
    "double": 2,
    "split": 3,
    "surrender": 4,
}

ACTION_NAMES = {v: k for k, v in ACTIONS.items()}

# Predefined scenario rule configs
SCENARIOS = {
    "basic": RuleConfig(),
    "dealer_hits_soft17": RuleConfig(dealer_hits_soft_17=True),
    "surrender": RuleConfig(surrender_allowed=True),
    "double_after_split": RuleConfig(double_after_split=True),
}
