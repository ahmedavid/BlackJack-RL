"""Off-policy TD(0) Q-Learning agent.

Update rule:
    Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
For terminal transitions:
    Q(s,a) += alpha * (r - Q(s,a))
"""

from typing import List

from agents.base_agent import BaseAgent
from config import TrainingConfig

import numpy as np


class QLearningAgent(BaseAgent):
    """Tabular Q-Learning (off-policy TD control)."""

    def __init__(self, config: TrainingConfig, rng: np.random.Generator = None):
        super().__init__(config, rng)

    def update(self, state_key: tuple, action: int, reward: float,
               next_state_key: tuple, done: bool,
               next_available_actions: List[int]) -> None:
        """Single-step Q-learning update.

        Args:
            state_key: Current state.
            action: Action taken.
            reward: Reward received.
            next_state_key: Next state (ignored if done).
            done: Whether the episode ended.
            next_available_actions: Valid actions in next state.
        """
        sa = (state_key, action)
        alpha = self.config.learning_rate
        gamma = self.config.discount_factor

        if done:
            target = reward
        else:
            # Max over next actions
            if next_available_actions:
                max_q = max(self.Q[(next_state_key, a)]
                            for a in next_available_actions)
            else:
                max_q = 0.0
            target = reward + gamma * max_q

        self.Q[sa] += alpha * (target - self.Q[sa])

    def end_episode(self) -> None:
        """Call at the end of each episode to update the episode counter."""
        self.episode_count += 1
