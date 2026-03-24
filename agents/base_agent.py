"""Abstract base class for all RL agents.

Provides a shared Q-table, epsilon-greedy action selection,
and save/load functionality. Concrete agents implement update().
"""

import pickle
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List

import numpy as np

from config import TrainingConfig


class BaseAgent(ABC):
    """Base RL agent with tabular Q-values and epsilon-greedy exploration.

    The Q-table maps (state_key, action) -> estimated value.
    Epsilon decays linearly from epsilon_start to epsilon_end.
    """

    def __init__(self, config: TrainingConfig, rng: np.random.Generator = None):
        self.config = config
        self.rng = rng or np.random.default_rng()
        self.Q = defaultdict(float)
        self.episode_count = 0

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @property
    def epsilon(self) -> float:
        """Current exploration rate (linear decay)."""
        progress = min(self.episode_count / max(self.config.epsilon_decay_episodes, 1), 1.0)
        return self.config.epsilon_start + progress * (
            self.config.epsilon_end - self.config.epsilon_start
        )

    def select_action(self, state_key: tuple, available_actions: List[int]) -> int:
        """Epsilon-greedy action selection."""
        if not available_actions:
            return 0  # stand as fallback

        if self.rng.random() < self.epsilon:
            return self.rng.choice(available_actions)
        return self.greedy_action(state_key, available_actions)

    def greedy_action(self, state_key: tuple, available_actions: List[int]) -> int:
        """Select the action with the highest Q-value (ties broken randomly)."""
        if not available_actions:
            return 0

        q_values = [self.Q[(state_key, a)] for a in available_actions]
        max_q = max(q_values)
        # Break ties randomly
        best_actions = [a for a, q in zip(available_actions, q_values) if q == max_q]
        return self.rng.choice(best_actions)

    @abstractmethod
    def update(self, *args, **kwargs) -> None:
        """Algorithm-specific Q-value update."""
        pass

    def get_policy(self, available_actions_fn=None) -> dict:
        """Extract the greedy policy from the Q-table.

        Returns a dict mapping state_key -> best_action.
        """
        # Collect all states
        states = set()
        for (state_key, action) in self.Q:
            states.add(state_key)

        policy = {}
        for state_key in states:
            # Find all actions seen for this state
            actions = [a for (s, a) in self.Q if s == state_key]
            if actions:
                policy[state_key] = self.greedy_action(state_key, actions)
        return policy

    def save(self, filepath: str) -> None:
        """Save the Q-table and episode count to a file."""
        data = {
            "Q": dict(self.Q),
            "episode_count": self.episode_count,
            "config": self.config,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)

    def load(self, filepath: str) -> None:
        """Load a Q-table from a file."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.Q = defaultdict(float, data["Q"])
        self.episode_count = data.get("episode_count", 0)
