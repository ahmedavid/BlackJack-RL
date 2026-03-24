"""On-policy TD(0) SARSA agent.

Update rule:
    Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a))
where a' is the action actually selected (epsilon-greedy) in s'.
"""

from typing import List

from agents.base_agent import BaseAgent
from config import TrainingConfig

import numpy as np


class SARSAAgent(BaseAgent):
    """Tabular SARSA (on-policy TD control)."""

    def __init__(self, config: TrainingConfig, rng: np.random.Generator = None):
        super().__init__(config, rng)

    def update(self, state_key: tuple, action: int, reward: float,
               next_state_key: tuple, next_action: int, done: bool) -> None:
        """Single-step SARSA update.

        Args:
            state_key: Current state.
            action: Action taken.
            reward: Reward received.
            next_state_key: Next state.
            next_action: Action selected in next state (epsilon-greedy).
            done: Whether the episode ended.
        """
        sa = (state_key, action)
        alpha = self.config.learning_rate
        gamma = self.config.discount_factor

        if done:
            target = reward
        else:
            target = reward + gamma * self.Q[(next_state_key, next_action)]

        self.Q[sa] += alpha * (target - self.Q[sa])

    def end_episode(self) -> None:
        """Call at the end of each episode to update the episode counter."""
        self.episode_count += 1
