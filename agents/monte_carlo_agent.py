"""First-visit Monte Carlo control agent with epsilon-greedy exploration.

Collects complete episode trajectories, then updates Q-values for
the first visit to each (state, action) pair using incremental mean.

Since gamma=1.0 and only the terminal step has nonzero reward,
every state-action pair in the episode receives the same return G.
"""

from collections import defaultdict
from typing import List, Tuple

from agents.base_agent import BaseAgent
from config import TrainingConfig

import numpy as np


class MonteCarloAgent(BaseAgent):
    """First-visit MC control with incremental mean updates."""

    def __init__(self, config: TrainingConfig, rng: np.random.Generator = None):
        super().__init__(config, rng)
        self.returns_count = defaultdict(int)  # N(s, a) for incremental mean

    def update(self, episode: List[Tuple[tuple, int, float]]) -> None:
        """Update Q-values from a complete episode trajectory.

        Args:
            episode: List of (state_key, action, reward) tuples.
                     The final tuple contains the terminal reward;
                     all others have reward=0.
        """
        if not episode:
            return

        # Compute return G (same for all steps since gamma=1 and
        # only terminal reward is nonzero)
        G = sum(r for _, _, r in episode)

        # First-visit: track which (s, a) pairs we've already updated
        visited = set()
        for state_key, action, _ in episode:
            sa = (state_key, action)
            if sa in visited:
                continue
            visited.add(sa)

            # Incremental mean update
            self.returns_count[sa] += 1
            n = self.returns_count[sa]
            self.Q[sa] += (G - self.Q[sa]) / n

        self.episode_count += 1
