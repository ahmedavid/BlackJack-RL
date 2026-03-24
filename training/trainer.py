"""Training orchestration for RL blackjack agents.

Handles the episode loop for both Monte Carlo (trajectory-based)
and TD (step-by-step) agents, with periodic greedy evaluation.
"""

import os
import time
import logging
from typing import Optional

import numpy as np

from config import TrainingConfig, CountingConfig, RuleConfig
from environment.blackjack_env import BlackjackEnv, state_to_key
from agents.base_agent import BaseAgent
from agents.monte_carlo_agent import MonteCarloAgent
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent


class Trainer:
    """Trains an RL agent on the Blackjack environment.

    Supports Monte Carlo (collect trajectory, batch update) and
    TD methods (Q-Learning, SARSA with per-step updates).
    Periodically evaluates the greedy policy and logs progress.
    """

    def __init__(self, agent: BaseAgent, env: BlackjackEnv,
                 count_system=None, counting_config: CountingConfig = None):
        self.agent = agent
        self.env = env
        self.count_system = count_system
        self.counting_config = counting_config

    def train(self, num_episodes: int, eval_interval: int,
              eval_episodes: int, log_dir: str) -> dict:
        """Run the full training loop.

        Args:
            num_episodes: Total training episodes.
            eval_interval: Evaluate every N episodes.
            eval_episodes: Episodes per evaluation run.
            log_dir: Directory for log files.

        Returns:
            Dict with training metrics:
                - eval_results: list of (episode, avg_reward, win_rate)
                - training_rewards: sampled episode rewards
        """
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{self.agent.name}.log")

        # Set up file logger
        logger = logging.getLogger(f"{log_dir}/{self.agent.name}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter(
            '[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
        ))
        logger.addHandler(fh)

        logger.info(f"Training started: agent={self.agent.name}")
        logger.info(f"Config: episodes={num_episodes}, "
                     f"epsilon={self.agent.config.epsilon_start}->"
                     f"{self.agent.config.epsilon_end}, "
                     f"lr={self.agent.config.learning_rate}")

        eval_results = []
        training_rewards = []
        start_time = time.time()

        for ep in range(1, num_episodes + 1):
            reward = self._run_episode()
            training_rewards.append(reward)

            # Periodic evaluation
            if ep % eval_interval == 0:
                avg_reward, win_rate = self._evaluate(eval_episodes)
                eval_results.append((ep, avg_reward, win_rate))
                elapsed = time.time() - start_time
                logger.info(
                    f"Episode {ep:>8d}: avg_reward={avg_reward:+.4f}, "
                    f"win_rate={win_rate:.3f}, epsilon={self.agent.epsilon:.4f}, "
                    f"Q_size={len(self.agent.Q)}, elapsed={elapsed:.0f}s"
                )
                print(
                    f"  [{self.agent.name}] ep={ep:>8d}  "
                    f"reward={avg_reward:+.4f}  win={win_rate:.3f}  "
                    f"eps={self.agent.epsilon:.3f}"
                )

        # Final evaluation
        avg_reward, win_rate = self._evaluate(eval_episodes)
        eval_results.append((num_episodes, avg_reward, win_rate))
        total_time = time.time() - start_time
        logger.info(
            f"Training complete. Final: avg_reward={avg_reward:+.4f}, "
            f"win_rate={win_rate:.3f}, total_time={total_time:.0f}s"
        )

        return {
            "eval_results": eval_results,
            "training_rewards": training_rewards,
        }

    def _run_episode(self) -> float:
        """Run a single training episode. Returns the episode reward."""
        # Reset count system on shoe reshuffle
        if self.count_system and self.env.shoe.needs_reshuffle(
                self.env.config.min_cards_before_reshuffle):
            self.count_system.reset() if not hasattr(self.count_system, 'total_aces') \
                else self.count_system.reset(self.env.config.num_decks)

        # Determine bet
        bet = 1.0
        if self.count_system and self.counting_config:
            decks_rem = self.env.shoe.decks_remaining
            bet = self.count_system.get_bet(
                decks_rem,
                self.counting_config.bet_unit,
                self.counting_config.bet_spread,
            )

        # Deal
        cards_before = len(self.env.shoe.dealt_cards)
        state, done = self.env.reset(bet=bet)

        # Observe newly dealt cards for counting
        if self.count_system:
            for card in self.env.shoe.dealt_cards[cards_before:]:
                self.count_system.observe_card(card)

        if done:
            # Natural blackjack or dealer blackjack — no decisions to make
            reward = self._get_terminal_reward(state)
            if isinstance(self.agent, MonteCarloAgent):
                self.agent.update([])  # empty episode, just increment count
            else:
                self.agent.end_episode()
            return reward

        # Agent-specific episode logic
        if isinstance(self.agent, MonteCarloAgent):
            return self._run_mc_episode(state)
        elif isinstance(self.agent, QLearningAgent):
            return self._run_qlearning_episode(state)
        elif isinstance(self.agent, SARSAAgent):
            return self._run_sarsa_episode(state)

    def _get_state_key(self, state: dict) -> tuple:
        """Build Q-table key from state, optionally including count info."""
        tc_bin = None
        ace_bin = None
        if self.count_system and self.counting_config:
            decks_rem = self.env.shoe.decks_remaining
            tc_bin = self.count_system.get_true_count_bin(
                decks_rem,
                self.counting_config.true_count_min,
                self.counting_config.true_count_max,
            )
            if hasattr(self.count_system, 'get_ace_richness_bin'):
                ace_bin = self.count_system.get_ace_richness_bin(decks_rem)
        return state_to_key(state, tc_bin, ace_bin)

    def _get_terminal_reward(self, state: dict) -> float:
        """Get the reward when the episode ended at reset (naturals)."""
        # The reward was already returned by env.reset via the done flag,
        # but we need to reconstruct it. Actually we should track it.
        # Let's re-derive: check env state after a natural
        player_bj = self.env.current_hand.is_blackjack
        dealer_bj = self.env.dealer_hand.is_blackjack
        bet = self.env.current_hand.bet
        if player_bj and dealer_bj:
            return 0.0
        elif player_bj:
            return bet * self.env.config.blackjack_payout
        else:
            return -bet

    def _observe_new_cards(self, cards_before: int) -> None:
        """Observe any newly dealt cards for counting."""
        if self.count_system:
            for card in self.env.shoe.dealt_cards[cards_before:]:
                self.count_system.observe_card(card)

    def _run_mc_episode(self, state: dict) -> float:
        """Monte Carlo: collect full trajectory, then batch update."""
        trajectory = []
        done = False

        while not done:
            state_key = self._get_state_key(state)
            available = self.env.get_available_actions()
            action = self.agent.select_action(state_key, available)

            cards_before = len(self.env.shoe.dealt_cards)
            next_state, reward, done, info = self.env.step(action)
            self._observe_new_cards(cards_before)

            trajectory.append((state_key, action, reward))
            state = next_state

        self.agent.update(trajectory)
        return sum(r for _, _, r in trajectory)

    def _run_qlearning_episode(self, state: dict) -> float:
        """Q-Learning: per-step off-policy update."""
        total_reward = 0.0
        done = False

        while not done:
            state_key = self._get_state_key(state)
            available = self.env.get_available_actions()
            action = self.agent.select_action(state_key, available)

            cards_before = len(self.env.shoe.dealt_cards)
            next_state, reward, done, info = self.env.step(action)
            self._observe_new_cards(cards_before)

            next_key = self._get_state_key(next_state)
            next_available = self.env.get_available_actions()

            self.agent.update(state_key, action, reward,
                              next_key, done, next_available)

            state = next_state
            total_reward += reward

        self.agent.end_episode()
        return total_reward

    def _run_sarsa_episode(self, state: dict) -> float:
        """SARSA: per-step on-policy update."""
        total_reward = 0.0
        done = False

        state_key = self._get_state_key(state)
        available = self.env.get_available_actions()
        action = self.agent.select_action(state_key, available)

        while not done:
            cards_before = len(self.env.shoe.dealt_cards)
            next_state, reward, done, info = self.env.step(action)
            self._observe_new_cards(cards_before)

            next_key = self._get_state_key(next_state)
            next_available = self.env.get_available_actions()

            if done:
                next_action = 0  # doesn't matter, won't be used
            else:
                next_action = self.agent.select_action(next_key, next_available)

            self.agent.update(state_key, action, reward,
                              next_key, next_action, done)

            state_key = next_key
            action = next_action
            total_reward += reward

        self.agent.end_episode()
        return total_reward

    def _evaluate(self, num_episodes: int) -> tuple:
        """Run greedy evaluation (epsilon=0).

        Returns (avg_reward, win_rate).
        """
        total_reward = 0.0
        wins = 0

        for _ in range(num_episodes):
            # Use same counting state (don't reset mid-eval)
            bet = 1.0
            if self.count_system and self.counting_config:
                if self.env.shoe.needs_reshuffle(
                        self.env.config.min_cards_before_reshuffle):
                    self.count_system.reset() if not hasattr(
                        self.count_system, 'total_aces') \
                        else self.count_system.reset(self.env.config.num_decks)
                decks_rem = self.env.shoe.decks_remaining
                bet = self.count_system.get_bet(
                    decks_rem,
                    self.counting_config.bet_unit,
                    self.counting_config.bet_spread,
                )

            cards_before = len(self.env.shoe.dealt_cards)
            state, done = self.env.reset(bet=bet)
            if self.count_system:
                for card in self.env.shoe.dealt_cards[cards_before:]:
                    self.count_system.observe_card(card)

            episode_reward = 0.0
            if done:
                episode_reward = self._get_terminal_reward(state)
            else:
                while not done:
                    state_key = self._get_state_key(state)
                    available = self.env.get_available_actions()
                    action = self.agent.greedy_action(state_key, available)

                    cards_before = len(self.env.shoe.dealt_cards)
                    state, reward, done, info = self.env.step(action)
                    self._observe_new_cards(cards_before)
                    episode_reward += reward

            total_reward += episode_reward
            if episode_reward > 0:
                wins += 1

        avg = total_reward / num_episodes
        win_rate = wins / num_episodes
        return avg, win_rate
